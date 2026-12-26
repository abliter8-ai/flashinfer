# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, parity, end-to-end top-k, and CUDA graph tests for GLM-5.4 unpooled DSA indexing."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer import glm_unpooled
from b12x.attention.dsa_indexer.reference import (
    paged_decode_logits_reference,
    unpack_index_k_cache_reference,
)
from b12x.preparation import PreparationSession, PreparedCall

from .conftest import require_b12x


def _glm54_inv_freq(
    device: torch.device, *, rope_theta: float = 8_000_000.0, rope_dim: int = 64
) -> torch.Tensor:
    return 1.0 / (
        rope_theta
        ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )


def _reference_mrope_cos_sin(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    position_axes: int,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror GlmLoopRotaryEmbedding.forward and recomposition_frequencies."""
    if position_axes == 1:
        pos = position_ids.reshape(-1).float()
        freqs = pos[:, None] * inv_freq[None, :].float()
        return freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)

    assert position_ids.shape[0] == 3
    freqs = position_ids[:, :, None].float() * inv_freq[None, None, :].float()
    cos_all = freqs.cos()
    sin_all = freqs.sin()
    axes = torch.tensor(
        glm_unpooled.compute_mrope_axes(mrope_section),
        dtype=torch.long,
        device=position_ids.device,
    )
    gather_idx = axes.view(1, 1, -1).expand(1, position_ids.shape[1], -1)
    cos = cos_all.gather(0, gather_idx).squeeze(0).to(torch.bfloat16)
    sin = sin_all.gather(0, gather_idx).squeeze(0).to(torch.bfloat16)
    return cos, sin


def _reference_apply_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Mirror apply_rotary_pos_emb_interleave on the leading 64 channels."""
    rope_dim = cos.shape[-1] * 2
    x_rot, x_pass = torch.split(x, [rope_dim, x.shape[-1] - rope_dim], dim=-1)
    if x.ndim == 3:
        cos_b = cos.unsqueeze(1)
        sin_b = sin.unsqueeze(1)
    else:
        cos_b = cos
        sin_b = sin
    x1, x2 = x_rot[..., 0::2], x_rot[..., 1::2]
    rot = torch.cat((x1 * cos_b - x2 * sin_b, x2 * cos_b + x1 * sin_b), dim=-1)
    return torch.cat((rot, x_pass), dim=-1)


def _reference_normalized_hadamard(x: torch.Tensor) -> torch.Tensor:
    """Mirror normalized_hadamard from GlmLoopIndexer."""
    width = x.shape[-1]
    values = x.float()
    stride = 1
    while stride < width:
        pairs = values.reshape(*x.shape[:-1], -1, 2, stride)
        left, right = pairs.unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return (values * (width**-0.5)).to(x.dtype)


def _reference_fp8_quant(
    x_bf16: torch.Tensor, *, power_of_two_scale: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    val = x_bf16.float()
    absmax = val.abs().amax(dim=-1).clamp_min(1e-4)
    if power_of_two_scale:
        scale = torch.exp2(torch.ceil(torch.log2(absmax / 448.0)))
        quant = (val / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        scale = (absmax.double() / 448.0).float()
        inv_scale = (1.0 / scale.double()).float()
        quant = (
            (val * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        )
    return quant, scale


def _reference_key_transform(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    *,
    position_ids: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    eps: float,
    apply_mrope: bool,
    position_axes: int,
    hadamard: bool,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> torch.Tensor:
    normed = F.layer_norm(
        k.float(), (k.shape[-1],), norm_weight.float(), norm_bias.float(), eps
    ).to(torch.bfloat16)
    out = normed
    if apply_mrope:
        assert position_ids is not None and inv_freq is not None
        cos, sin = _reference_mrope_cos_sin(
            position_ids,
            inv_freq,
            position_axes=position_axes,
            mrope_section=mrope_section,
        )
        out = _reference_apply_interleaved_rope(out, cos, sin)
    if hadamard:
        out = _reference_normalized_hadamard(out)
    return out


def _reference_query_transform(
    q: torch.Tensor,
    *,
    position_ids: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    apply_mrope: bool,
    position_axes: int,
    hadamard: bool,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
) -> torch.Tensor:
    out = q
    if apply_mrope:
        assert position_ids is not None and inv_freq is not None
        cos, sin = _reference_mrope_cos_sin(
            position_ids,
            inv_freq,
            position_axes=position_axes,
            mrope_section=mrope_section,
        )
        out = _reference_apply_interleaved_rope(out, cos, sin)
    if hadamard:
        out = _reference_normalized_hadamard(out)
    return out


def _make_multimodal_positions(tokens: int, device: torch.device) -> torch.Tensor:
    """Build 3D positions combining text spans (T=H=W) and 2D vision grids."""
    t_pos = torch.arange(tokens, dtype=torch.int64, device=device)
    h_pos = t_pos.clone()
    w_pos = t_pos.clone()
    # Mark middle slice as a 2D vision grid with distinct temporal/height/width coordinates.
    vis_start = tokens // 4
    vis_end = min(tokens, vis_start + max(4, tokens // 2))
    vis_len = vis_end - vis_start
    if vis_len > 0:
        grid_w = max(2, int(math.isqrt(vis_len)))
        idx = torch.arange(vis_len, dtype=torch.int64, device=device)
        t_pos[vis_start:vis_end] = vis_start + (idx // (grid_w * grid_w))
        h_pos[vis_start:vis_end] = vis_start + ((idx // grid_w) % grid_w)
        w_pos[vis_start:vis_end] = vis_start + (idx % grid_w)
    return torch.stack((t_pos, h_pos, w_pos), dim=0).contiguous()


def _assert_fp8_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_mismatch_fraction: float = 0.002,
) -> None:
    """Compare FP8 tensors allowing rare isolated 1-ULP boundary rounding differences."""
    act_u8 = actual.view(torch.uint8)
    exp_u8 = expected.view(torch.uint8)
    mismatches = act_u8 != exp_u8
    count = int(mismatches.sum().item())
    if count == 0:
        return
    limit = max(4, int(actual.numel() * max_mismatch_fraction))
    assert count <= limit, f"FP8 mismatch count {count} exceeds limit {limit}"
    act_f = actual.float()[mismatches]
    exp_f = expected.float()[mismatches]
    ulp = (act_u8[mismatches].int() - exp_u8[mismatches].int()).abs()
    assert bool(((ulp <= 1) | ((act_f - exp_f).abs() <= 1.0 / 256.0)).all()), (
        f"non-adjacent FP8 mismatch: max_ulp={int(ulp.max().item())}, "
        f"max_diff={float((act_f - exp_f).abs().max().item())}"
    )


def test_glm_unpooled_export_and_axes_mask():
    assert "glm_unpooled" in dsa_indexer.META.entry_points
    assert "glm_unpooled" in dsa_indexer.__all__
    assert dsa_indexer.glm_unpooled is glm_unpooled

    expected_axes = (
        0,
        1,
        2,
        0,
        1,
        2,
        0,
        1,
        2,
        0,
        1,
        2,
        0,
        1,
        2,
        0,
        1,
        2,
        0,
        1,
        2,
        0,
        1,
        2,
        1,
        1,
        2,
        1,
        1,
        2,
        2,
        2,
    )
    assert glm_unpooled.compute_mrope_axes((8, 12, 12)) == expected_axes
    mask = glm_unpooled.pack_mrope_axes_mask((8, 12, 12))
    assert mask == glm_unpooled.GLM54_MROPE_AXES_MASK
    assert mask == 0xA965924924924924
    for pair, axis in enumerate(expected_axes):
        assert ((mask >> (2 * pair)) & 0x3) == axis

    with pytest.raises(ValueError, match="mode"):
        glm_unpooled.UnpooledQuery(mode="invalid")
    with pytest.raises(ValueError, match="head_dim"):
        glm_unpooled.UnpooledQuery(mode="write_keys", head_dim=64)
    with pytest.raises(ValueError, match="position_axes"):
        glm_unpooled.UnpooledQuery(mode="write_keys", position_axes=2)
    with pytest.raises(TypeError, match="hadamard"):
        glm_unpooled.UnpooledQuery(mode="write_keys", hadamard=1)
    with pytest.raises(ValueError, match="invalid axis 3"):
        glm_unpooled.UnpooledQuery(mode="write_keys", position_axes=3, axes_mask=0x3)
    with pytest.raises(ValueError, match="either mrope_section or axes_mask"):
        glm_unpooled.plan_write_keys("cpu", mrope_section=(8, 12, 12), axes_mask=mask)


@torch.no_grad()
def test_specialization_bounds_compile_two_cubins_across_runtime_shapes(monkeypatch):
    device = require_b12x()
    glm_unpooled.compile_unpooled.cache_clear()
    compiled_payloads: list[dict[str, object]] = []
    orig_fn = glm_unpooled.compile_unpooled._function

    def _counting_compile(payload, ordinal):
        compiled_payloads.append(dict(payload))
        return orig_fn(payload, ordinal)

    monkeypatch.setattr(glm_unpooled.compile_unpooled, "_function", _counting_compile)

    key_plan = glm_unpooled.plan_write_keys(device)
    query_plan = glm_unpooled.plan_prepare_queries(device)
    # A second pair of plans for the same GLM-5.4 geometry must hit the same 2 cubins.
    key_plan_2 = glm_unpooled.plan_write_keys(
        device, mrope_section=(8, 12, 12), norm_dtype=torch.float32
    )
    query_plan_2 = glm_unpooled.plan_prepare_queries(
        device, axes_mask=glm_unpooled.GLM54_MROPE_AXES_MASK
    )

    k_ex = torch.randn((1, 128), dtype=torch.bfloat16, device=device)
    nw = torch.ones((128,), dtype=torch.float32, device=device)
    nb = torch.zeros((128,), dtype=torch.float32, device=device)
    cache_ex = torch.zeros((2, 64, 132), dtype=torch.uint8, device=device)
    slots_ex = torch.zeros((1,), dtype=torch.int64, device=device)
    pos_ex = torch.zeros((3, 1), dtype=torch.int64, device=device)
    inv_freq = _glm54_inv_freq(device)
    q_ex = torch.randn((1, 32, 128), dtype=torch.bfloat16, device=device)
    w_ex = torch.randn((1, 32), dtype=torch.float32, device=device)
    q_fp8_ex = torch.empty((1, 32, 128), dtype=torch.float8_e4m3fn, device=device)
    q_sc_ex = torch.empty((1, 32), dtype=torch.float32, device=device)
    w_out_ex = torch.empty((1, 32), dtype=torch.float32, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        session.prepare(
            (
                key_plan.request(
                    name="glm54_write_keys",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k_ex,
                            nw,
                            nb,
                            cache_ex,
                            slots_ex,
                            position_ids=pos_ex,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                query_plan.request(
                    name="glm54_prepare_queries",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.prepare_queries(
                            q_ex,
                            w_ex,
                            q_fp8_ex,
                            q_sc_ex,
                            w_out_ex,
                            position_ids=pos_ex,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                key_plan_2.request(
                    name="glm54_write_keys_layer2",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k_ex,
                            nw,
                            nb,
                            cache_ex,
                            slots_ex,
                            position_ids=pos_ex,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                query_plan_2.request(
                    name="glm54_prepare_queries_layer2",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.prepare_queries(
                            q_ex,
                            w_ex,
                            q_fp8_ex,
                            q_sc_ex,
                            w_out_ex,
                            position_ids=pos_ex,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
            )
        )
        session.freeze()

        # Verify distinct runtime token counts, head counts, strides, eps,
        # slot capacities, and inv_freq schedules all reuse the exact same two cubins.
        for tokens, heads, page_pad, eps, theta in (
            (1, 32, 0, 1e-6, 8_000_000.0),
            (7, 4, 16, 1e-5, 1_000_000.0),
            (16, 17, 32, 1e-6, 10_000.0),
            (65, 32, 0, 1e-6, 8_000_000.0),
            (130, 1, 16, 2e-6, 500_000.0),
        ):
            # Strided k slice simulating a fused projection output.
            fused = torch.randn((tokens, 256), dtype=torch.bfloat16, device=device)
            k = fused[:, 128:256]
            num_pages = (tokens + 63) // 64 + 2
            raw_cache = torch.zeros(
                (num_pages, 64 * 132 + page_pad), dtype=torch.uint8, device=device
            )
            cache = raw_cache[:, : 64 * 132].view(num_pages, 64, 132)
            slots = torch.arange(tokens, dtype=torch.int64, device=device)
            pos = _make_multimodal_positions(tokens, device)
            freq = _glm54_inv_freq(device, rope_theta=theta)

            glm_unpooled.write_unpooled_keys(
                k,
                nw,
                nb,
                cache,
                slots,
                position_ids=pos,
                inv_freq=freq,
                eps=eps,
                slot_capacity=num_pages * 64 - 7,
                plan=key_plan,
            )

            q = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, device=device)
            w = torch.randn((tokens, heads), dtype=torch.float32, device=device)
            q_fp8 = torch.empty(
                (tokens, heads, 128), dtype=torch.float8_e4m3fn, device=device
            )
            q_sc = torch.empty((tokens, heads), dtype=torch.float32, device=device)
            w_out = torch.empty((tokens, heads), dtype=torch.float32, device=device)

            glm_unpooled.prepare_unpooled_queries(
                q,
                w,
                q_fp8,
                q_sc,
                w_out,
                position_ids=pos,
                inv_freq=freq,
                plan=query_plan,
            )

            torch.cuda.synchronize(device)
            ref_q = _reference_query_transform(
                q,
                position_ids=pos,
                inv_freq=freq,
                apply_mrope=True,
                position_axes=3,
                hadamard=True,
            )
            exp_q_fp8, exp_q_sc = _reference_fp8_quant(ref_q, power_of_two_scale=True)
            _assert_fp8_close(q_fp8, exp_q_fp8)
            torch.testing.assert_close(q_sc, exp_q_sc, rtol=0, atol=0)
            expected_norm = float((heads * 128) ** -0.5)
            torch.testing.assert_close(
                w_out, w * exp_q_sc * expected_norm, rtol=1e-6, atol=1e-7
            )

        # Exactly 2 cubins (1 key-write + 1 query-prep) were compiled across all
        # layers and runtime shapes, and both layer plans share the same program keys.
        assert len(compiled_payloads) == 2
        assert {p["mode"] for p in compiled_payloads} == {
            "write_keys",
            "prepare_queries",
        }
        all_programs = (
            key_plan._prepared.programs
            | query_plan._prepared.programs
            | key_plan_2._prepared.programs
            | query_plan_2._prepared.programs
        )
        assert len(all_programs) == 2
        assert key_plan._prepared.programs == key_plan_2._prepared.programs
        assert query_plan._prepared.programs == query_plan_2._prepared.programs


@pytest.mark.parametrize(
    ("apply_mrope", "position_axes"),
    [(True, 3), (True, 1), (False, 1)],
    ids=["mrope3d", "mrope1d", "no_mrope"],
)
@pytest.mark.parametrize("hadamard", [True, False])
@pytest.mark.parametrize("power_of_two_scale", [True, False])
@torch.no_grad()
def test_write_unpooled_keys_parity(
    apply_mrope: bool,
    position_axes: int,
    hadamard: bool,
    power_of_two_scale: bool,
):
    device = require_b12x()
    torch.manual_seed(17)
    tokens = 73
    num_pages = 4
    k = torch.randn((tokens, 128), dtype=torch.bfloat16, device=device)
    k[0].zero_()
    k[1].fill_(1e-7)
    k[2, 0] = 448.0
    norm_weight = torch.randn((128,), dtype=torch.float32, device=device) * 0.5 + 1.0
    norm_bias = torch.randn((128,), dtype=torch.float32, device=device) * 0.1
    inv_freq = _glm54_inv_freq(device)
    if position_axes == 3:
        position_ids = _make_multimodal_positions(tokens, device)
        position_ids[:, -1] = torch.tensor(
            [1_000_000, 1_000_003, 1_000_007], dtype=torch.int64, device=device
        )
    else:
        position_ids = torch.arange(tokens, dtype=torch.int64, device=device).unsqueeze(
            0
        )
        position_ids[0, -1] = 1_048_575

    slots = torch.randperm(num_pages * 64, device=device)[:tokens].to(torch.int64)
    cache = torch.zeros((num_pages, 64, 132), dtype=torch.uint8, device=device)

    plan = glm_unpooled.plan_write_keys(
        device,
        hadamard=hadamard,
        apply_mrope=apply_mrope,
        position_axes=position_axes,
        power_of_two_scale=power_of_two_scale,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="keys",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k,
                            norm_weight,
                            norm_bias,
                            cache,
                            slots,
                            position_ids=position_ids if apply_mrope else None,
                            inv_freq=inv_freq if apply_mrope else None,
                        )
                    ),
                ),
            )
        )
        cache.zero_()
        glm_unpooled.write_unpooled_keys(
            k,
            norm_weight,
            norm_bias,
            cache,
            slots,
            position_ids=position_ids if apply_mrope else None,
            inv_freq=inv_freq if apply_mrope else None,
            eps=1e-6,
            plan=plan,
        )
        torch.cuda.synchronize(device)

    ref_k = _reference_key_transform(
        k,
        norm_weight,
        norm_bias,
        position_ids=position_ids if apply_mrope else None,
        inv_freq=inv_freq if apply_mrope else None,
        eps=1e-6,
        apply_mrope=apply_mrope,
        position_axes=position_axes,
        hadamard=hadamard,
    )
    exp_q, exp_scale = _reference_fp8_quant(
        ref_k, power_of_two_scale=power_of_two_scale
    )

    flat = cache.view(num_pages, -1)
    got_q = flat[:, : 64 * 128].view(num_pages, 64, 128).view(torch.float8_e4m3fn)
    got_s = flat[:, 64 * 128 :].contiguous().view(torch.float32).view(num_pages, 64)
    pages = slots // 64
    offsets = slots % 64
    selected_q = got_q[pages, offsets]
    selected_s = got_s[pages, offsets]
    if power_of_two_scale:
        torch.testing.assert_close(selected_s, exp_scale, rtol=0, atol=0)
    else:
        torch.testing.assert_close(selected_s, exp_scale, rtol=1e-6, atol=1e-7)
    _assert_fp8_close(selected_q, exp_q)


@pytest.mark.parametrize(
    ("apply_mrope", "position_axes"),
    [(True, 3), (True, 1), (False, 1)],
    ids=["mrope3d", "mrope1d", "no_mrope"],
)
@pytest.mark.parametrize("hadamard", [True, False])
@pytest.mark.parametrize("power_of_two_scale", [True, False])
@pytest.mark.parametrize("inplace", [False, True])
@torch.no_grad()
def test_prepare_unpooled_queries_parity(
    apply_mrope: bool,
    position_axes: int,
    hadamard: bool,
    power_of_two_scale: bool,
    inplace: bool,
):
    device = require_b12x()
    torch.manual_seed(29)
    tokens, num_heads = 19, 32
    q = torch.randn((tokens, num_heads, 128), dtype=torch.bfloat16, device=device)
    q[0, 0].zero_()
    q[0, 1].fill_(1e-7)
    weights_init = torch.randn((tokens, num_heads), dtype=torch.float32, device=device)
    weights = weights_init.clone()
    q_fp8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    q_scales = torch.empty((tokens, num_heads), dtype=torch.float32, device=device)
    weights_out = None if inplace else torch.empty_like(weights)
    inv_freq = _glm54_inv_freq(device)
    if not apply_mrope:
        position_ids = None
    elif position_axes == 3:
        position_ids = _make_multimodal_positions(tokens, device)
    else:
        # Exercise rank-1 position_ids for 1D text mode.
        position_ids = torch.arange(tokens, dtype=torch.int64, device=device) + 1024

    plan = glm_unpooled.plan_prepare_queries(
        device,
        hadamard=hadamard,
        apply_mrope=apply_mrope,
        position_axes=position_axes,
        power_of_two_scale=power_of_two_scale,
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="queries",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.prepare_queries(
                            q,
                            weights,
                            q_fp8,
                            q_scales,
                            weights_out,
                            position_ids=position_ids,
                            inv_freq=inv_freq if apply_mrope else None,
                        )
                    ),
                ),
            )
        )
        weights.copy_(weights_init)
        glm_unpooled.prepare_unpooled_queries(
            q,
            weights,
            q_fp8,
            q_scales,
            weights_out,
            position_ids=position_ids,
            inv_freq=inv_freq if apply_mrope else None,
            plan=plan,
        )
        torch.cuda.synchronize(device)

    ref_q = _reference_query_transform(
        q,
        position_ids=position_ids,
        inv_freq=inv_freq if apply_mrope else None,
        apply_mrope=apply_mrope,
        position_axes=position_axes,
        hadamard=hadamard,
    )
    exp_fp8, exp_scales = _reference_fp8_quant(
        ref_q, power_of_two_scale=power_of_two_scale
    )
    _assert_fp8_close(q_fp8, exp_fp8)
    if power_of_two_scale:
        torch.testing.assert_close(q_scales, exp_scales, rtol=0, atol=0)
    else:
        torch.testing.assert_close(q_scales, exp_scales, rtol=1e-6, atol=1e-7)

    got_weights = weights if inplace else weights_out
    assert got_weights is not None
    # For 32 heads x 128 head_dim, (32 * 128)**-0.5 == 1/64 exactly.
    torch.testing.assert_close(
        got_weights, weights_init * exp_scales * (1.0 / 64.0), rtol=1e-6, atol=1e-7
    )
    if not inplace:
        assert torch.equal(weights, weights_init)


@torch.no_grad()
def test_inactive_and_oob_slots_perform_zero_writes():
    device = require_b12x()
    torch.manual_seed(41)
    num_pages = 3
    slot_capacity = 2 * 64 + 10  # 138 valid slots; tail of page 2 is out of range.
    sentinel = 0xA5
    cache = torch.full((num_pages, 64, 132), sentinel, dtype=torch.uint8, device=device)
    initial = cache.clone()

    tokens = 12
    k = torch.randn((tokens, 128), dtype=torch.bfloat16, device=device)
    norm_weight = torch.ones((128,), dtype=torch.float32, device=device)
    norm_bias = torch.zeros((128,), dtype=torch.float32, device=device)
    position_ids = _make_multimodal_positions(tokens, device)
    inv_freq = _glm54_inv_freq(device)
    slots = torch.tensor(
        [0, -1, 63, -42, 64, slot_capacity, slot_capacity + 5, 137, -1, 10, 191, 5],
        dtype=torch.int64,
        device=device,
    )
    # Poison inactive rows to verify they are completely skipped.
    inactive = (slots < 0) | (slots >= slot_capacity)
    k[inactive] = float("nan")
    position_ids[:, inactive] = -1

    plan = glm_unpooled.plan_write_keys(device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="keys",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k,
                            norm_weight,
                            norm_bias,
                            cache,
                            slots,
                            position_ids=position_ids,
                            inv_freq=inv_freq,
                            slot_capacity=slot_capacity,
                        )
                    ),
                ),
            )
        )
        cache.copy_(initial)
        glm_unpooled.write_unpooled_keys(
            k,
            norm_weight,
            norm_bias,
            cache,
            slots,
            position_ids=position_ids,
            inv_freq=inv_freq,
            slot_capacity=slot_capacity,
            plan=plan,
        )
        torch.cuda.synchronize(device)

    written_slots = set(int(s) for s in slots[~inactive].tolist())
    flat = cache.view(num_pages, -1)
    init_flat = initial.view(num_pages, -1)
    for page in range(num_pages):
        for offset in range(64):
            slot = page * 64 + offset
            k_slice = flat[page, offset * 128 : (offset + 1) * 128]
            s_slice = flat[page, 8192 + offset * 4 : 8192 + (offset + 1) * 4]
            if slot in written_slots:
                assert not torch.equal(
                    k_slice, init_flat[page, offset * 128 : (offset + 1) * 128]
                )
            else:
                assert torch.equal(
                    k_slice, init_flat[page, offset * 128 : (offset + 1) * 128]
                )
                assert torch.equal(
                    s_slice,
                    init_flat[page, 8192 + offset * 4 : 8192 + (offset + 1) * 4],
                )


@pytest.mark.parametrize("mode", ["decode", "prefill"])
@pytest.mark.parametrize("power_of_two_scale", [True, False])
@torch.no_grad()
def test_end_to_end_glm54_indexer_decode_and_prefill(
    mode: str, power_of_two_scale: bool
):
    """Verify key-write + query-prep feeding b12x.attention.dsa_indexer against GlmLoopIndexer."""
    device = require_b12x()
    torch.manual_seed(123 if mode == "decode" else 456)

    num_heads = 32
    head_dim = 128
    page_size = 64
    topk = 2048
    seq_len = 4096  # 64 pages, > topk so selection is non-trivial.
    num_pages = seq_len // page_size + 4

    inv_freq = _glm54_inv_freq(device, rope_theta=8_000_000.0)
    norm_weight = (
        torch.randn((head_dim,), dtype=torch.float32, device=device) * 0.25 + 1.0
    )
    norm_bias = torch.randn((head_dim,), dtype=torch.float32, device=device) * 0.1

    # Structured low-rank + noise keys/queries so top-k scores have realistic margin.
    latent = torch.randn((seq_len, 16), dtype=torch.float32, device=device)
    k_basis = torch.randn((16, head_dim), dtype=torch.float32, device=device) * 0.6
    k_raw = (
        latent @ k_basis + 0.5 * torch.randn((seq_len, head_dim), device=device)
    ).to(torch.bfloat16)
    k_pos = _make_multimodal_positions(seq_len, device)

    # Shuffled physical page assignment for the sequence.
    page_order = torch.randperm(num_pages, dtype=torch.int32, device=device)[
        : seq_len // page_size
    ]
    logical_positions = torch.arange(seq_len, dtype=torch.int64, device=device)
    slot_mapping = page_order[logical_positions // page_size].to(
        torch.int64
    ) * page_size + (logical_positions % page_size)

    index_k_cache = torch.zeros(
        (num_pages, page_size, head_dim + 4), dtype=torch.uint8, device=device
    )

    if mode == "decode":
        q_rows = 4
        q_latent = torch.randn((q_rows, 16), dtype=torch.float32, device=device)
        q_raw = (
            torch.einsum(
                "mr,hd->mhd",
                q_latent,
                k_basis.mean(dim=0, keepdim=True).expand(num_heads, head_dim),
            )
            + 0.4
            * torch.einsum(
                "mr,rh,rd->mhd",
                q_latent,
                torch.randn((16, num_heads), device=device),
                k_basis,
            )
            + 0.3 * torch.randn((q_rows, num_heads, head_dim), device=device)
        ).to(torch.bfloat16)
        q_weights = (
            torch.rand((q_rows, num_heads), dtype=torch.float32, device=device) + 0.2
        )
        q_pos = _make_multimodal_positions(q_rows, device) + seq_len
        cache_lengths = torch.tensor(
            [seq_len, seq_len - 17, 2560, 2200], dtype=torch.int32, device=device
        )
        page_table = page_order.unsqueeze(0).expand(q_rows, -1).contiguous()
    else:
        q_rows = 64
        q_start = seq_len - q_rows
        q_latent = latent[q_start:] + 0.2 * torch.randn((q_rows, 16), device=device)
        q_raw = (
            0.5
            * torch.einsum(
                "mr,rh,rd->mhd",
                q_latent,
                torch.randn((16, num_heads), device=device),
                k_basis,
            )
            + 0.3 * torch.randn((q_rows, num_heads, head_dim), device=device)
        ).to(torch.bfloat16)
        q_weights = (
            torch.rand((q_rows, num_heads), dtype=torch.float32, device=device) + 0.2
        )
        q_pos = k_pos[:, q_start:].contiguous()
        cache_lengths = torch.arange(
            q_start + 1, seq_len + 1, dtype=torch.int32, device=device
        )
        page_table = page_order.unsqueeze(0).expand(q_rows, -1)

    q_fp8 = torch.empty(
        (q_rows, num_heads, head_dim), dtype=torch.float8_e4m3fn, device=device
    )
    q_scales = torch.empty((q_rows, num_heads), dtype=torch.float32, device=device)
    scaled_weights = torch.empty(
        (q_rows, num_heads), dtype=torch.float32, device=device
    )
    out_indices = torch.empty((q_rows, topk), dtype=torch.int32, device=device)
    out_scores = torch.empty((q_rows, topk), dtype=torch.float32, device=device)
    flat_cache = index_k_cache.view(num_pages, -1)

    key_plan = glm_unpooled.plan_write_keys(
        device, power_of_two_scale=power_of_two_scale
    )
    query_plan = glm_unpooled.plan_prepare_queries(
        device, power_of_two_scale=power_of_two_scale
    )
    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=q_rows,
        max_page_table_width=page_table.shape[1],
        topk=topk,
        mode=mode,
    )
    invocation = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=scaled_weights,
        index_k_cache=flat_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        active_width=None,
        output_indices=out_indices,
        output_scores=out_scores,
    )
    idx_plan = dsa_indexer.plan(caps, invocation=invocation)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:

        def _prepare_idx(state):
            specs = state.layout.scratch_specs()
            sc = [torch.zeros(s.shape, dtype=s.dtype, device=device) for s in specs]
            rt = state.bind(
                scratch=sc,
                real_page_table=page_table,
                cache_seqlens_int32=cache_lengths,
                active_width=None,
                expected_num_q_heads=num_heads,
                shared_page_table=(mode == "prefill"),
                output_physical_slots=False,
            )
            return PreparedCall(
                run=lambda: state.run(
                    rt,
                    q_fp8=q_fp8,
                    query_weights=scaled_weights,
                    index_k_cache=flat_cache,
                    output_indices=out_indices,
                    output_scores=out_scores,
                ),
                owners=tuple(sc),
            )

        session.prepare(
            (
                key_plan.request(
                    name="keys",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k_raw,
                            norm_weight,
                            norm_bias,
                            index_k_cache,
                            slot_mapping,
                            position_ids=k_pos,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                query_plan.request(
                    name="queries",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.prepare_queries(
                            q_raw,
                            q_weights,
                            q_fp8,
                            q_scales,
                            scaled_weights,
                            position_ids=q_pos,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                idx_plan.request(name="dsa_indexer", prepare_call=_prepare_idx),
            )
        )
        specs = dsa_indexer.scratch_specs(idx_plan, device=q_fp8.device)
        scratch = [torch.zeros(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = dsa_indexer.bind(
            idx_plan,
            scratch=scratch,
            q_fp8=q_fp8,
            query_weights=scaled_weights,
            index_k_cache=flat_cache,
            page_table=page_table,
            cache_lengths=cache_lengths,
            active_width=None,
            output_indices=out_indices,
            output_scores=out_scores,
        )

        glm_unpooled.write_unpooled_keys(
            k_raw,
            norm_weight,
            norm_bias,
            index_k_cache,
            slot_mapping,
            position_ids=k_pos,
            inv_freq=inv_freq,
            plan=key_plan,
        )
        glm_unpooled.prepare_unpooled_queries(
            q_raw,
            q_weights,
            q_fp8,
            q_scales,
            scaled_weights,
            position_ids=q_pos,
            inv_freq=inv_freq,
            plan=query_plan,
        )
        dsa_indexer.run(binding)
        torch.cuda.synchronize(device)

    # 1. Exact check against b12x's FP8 paged logits reference.
    fp8_ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=scaled_weights,
        index_k_cache=flat_cache,
        real_page_table=page_table,
        query_row_to_batch=torch.arange(q_rows, dtype=torch.int32, device=device),
        seqlens_per_query=cache_lengths,
        page_size=page_size,
    )
    fp8_ref_top_vals, _ = fp8_ref_logits.topk(topk, dim=-1)
    got_sorted_vals, _ = out_scores.sort(dim=-1, descending=True)
    torch.testing.assert_close(got_sorted_vals, fp8_ref_top_vals, rtol=1e-2, atol=1e-2)

    # 2. Full-precision GlmLoopIndexer reference comparison (BF16/FP32 unquantized).
    ref_k_bf16 = _reference_key_transform(
        k_raw,
        norm_weight,
        norm_bias,
        position_ids=k_pos,
        inv_freq=inv_freq,
        eps=1e-6,
        apply_mrope=True,
        position_axes=3,
        hadamard=True,
    )
    ref_q_bf16 = _reference_query_transform(
        q_raw,
        position_ids=q_pos,
        inv_freq=inv_freq,
        apply_mrope=True,
        position_axes=3,
        hadamard=True,
    )
    # Mirror GlmLoopIndexer.forward:
    # scores = relu(q @ k^T * head_dim**-0.5)
    # index_scores = sum_h (weights * n_heads**-0.5) * scores
    raw_dots = torch.einsum("mhd,nd->mhn", ref_q_bf16.float(), ref_k_bf16.float())
    scores = F.relu(raw_dots * (head_dim**-0.5))
    ref_weights = q_weights.float() * (num_heads**-0.5)
    ref_index_scores = torch.einsum("mh,mhn->mn", ref_weights, scores)
    token_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    causal_valid = token_idx < cache_lengths.unsqueeze(1)
    ref_index_scores = ref_index_scores.masked_fill(~causal_valid, float("-inf"))

    # Verify exact scale match between FP8 logits and GlmLoopIndexer FP32 scores.
    valid_fp8 = fp8_ref_logits[causal_valid]
    valid_ref = ref_index_scores[causal_valid]
    cos_sim = F.cosine_similarity(valid_fp8.unsqueeze(0), valid_ref.unsqueeze(0)).item()
    assert cos_sim > 0.995, f"score cosine similarity too low: {cos_sim:.6f}"
    # Verify no missing sqrt(head_dim) or sqrt(n_heads) scale factor.
    ratio = (valid_fp8.abs().mean() / valid_ref.abs().mean().clamp_min(1e-6)).item()
    assert 0.95 <= ratio <= 1.05, f"score magnitude ratio drifted from 1.0: {ratio:.4f}"

    # Verify top-k recall/overlap against GlmLoopIndexer.
    ref_topk_idx = ref_index_scores.topk(topk, dim=-1).indices
    recalls = []
    for row in range(q_rows):
        got_set = set(out_indices[row].tolist())
        ref_set = set(ref_topk_idx[row].tolist())
        recalls.append(len(got_set & ref_set) / topk)
    mean_recall = sum(recalls) / len(recalls)
    assert mean_recall >= 0.95, f"{mode} top-k recall {mean_recall:.4f} < 0.95"


@torch.no_grad()
def test_bf16_norm_weights_2d_cache_and_validation_guards():
    device = require_b12x()
    torch.manual_seed(91)
    tokens, num_heads, num_pages = 15, 32, 2
    k = torch.randn((tokens, 128), dtype=torch.bfloat16, device=device)
    nw = (torch.randn((128,), dtype=torch.float32, device=device) * 0.3 + 1.0).to(
        torch.bfloat16
    )
    nb = (torch.randn((128,), dtype=torch.float32, device=device) * 0.1).to(
        torch.bfloat16
    )
    # Exercise 2D cache shape (num_pages, 64 * 132).
    cache_2d = torch.zeros((num_pages, 64 * 132), dtype=torch.uint8, device=device)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    pos = _make_multimodal_positions(tokens, device)
    inv_freq = _glm54_inv_freq(device)

    key_plan = glm_unpooled.plan_write_keys(device, norm_dtype=torch.bfloat16)
    query_plan = glm_unpooled.plan_prepare_queries(device)

    q = torch.randn((tokens, num_heads, 128), dtype=torch.bfloat16, device=device)
    w_buf = torch.randn((tokens, num_heads + 4), dtype=torch.float32, device=device)
    w_in = w_buf[:, :num_heads]
    w_overlap = w_buf[:, 2 : num_heads + 2]
    w_out = torch.empty((tokens, num_heads), dtype=torch.float32, device=device)
    q_fp8 = torch.empty(
        (tokens, num_heads, 128), dtype=torch.float8_e4m3fn, device=device
    )
    q_scales = torch.empty((tokens, num_heads), dtype=torch.float32, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0, prime=False
    ) as session:
        session.prepare(
            (
                key_plan.request(
                    name="bf16_keys",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k,
                            nw,
                            nb,
                            cache_2d,
                            slots,
                            position_ids=pos,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                query_plan.request(
                    name="custom_scale_queries",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.prepare_queries(
                            q,
                            w_in,
                            q_fp8,
                            q_scales,
                            w_out,
                            position_ids=pos,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
            )
        )
        glm_unpooled.write_unpooled_keys(
            k,
            nw,
            nb,
            cache_2d,
            slots,
            position_ids=pos,
            inv_freq=inv_freq,
            plan=key_plan,
        )
        custom_scale = 0.25
        glm_unpooled.prepare_unpooled_queries(
            q,
            w_in,
            q_fp8,
            q_scales,
            w_out,
            position_ids=pos,
            inv_freq=inv_freq,
            weight_scale=custom_scale,
            plan=query_plan,
        )
        torch.cuda.synchronize(device)

        ref_k = _reference_key_transform(
            k,
            nw,
            nb,
            position_ids=pos,
            inv_freq=inv_freq,
            eps=1e-6,
            apply_mrope=True,
            position_axes=3,
            hadamard=True,
        )
        exp_k_fp8, exp_k_sc = _reference_fp8_quant(ref_k, power_of_two_scale=True)
        got_k_fp8 = (
            cache_2d[:, : 64 * 128]
            .view(num_pages, 64, 128)
            .view(torch.float8_e4m3fn)[0, :tokens]
        )
        got_k_sc = (
            cache_2d[:, 64 * 128 :]
            .contiguous()
            .view(torch.float32)
            .view(num_pages, 64)[0, :tokens]
        )
        torch.testing.assert_close(got_k_sc, exp_k_sc, rtol=0, atol=0)
        _assert_fp8_close(got_k_fp8, exp_k_fp8)
        torch.testing.assert_close(
            w_out, w_in * q_scales * custom_scale, rtol=1e-6, atol=1e-7
        )

        # Partial overlap between weights and weights_out must be rejected.
        with pytest.raises(ValueError, match="partially overlap"):
            glm_unpooled.prepare_unpooled_queries(
                q,
                w_in,
                q_fp8,
                q_scales,
                w_overlap,
                position_ids=pos,
                inv_freq=inv_freq,
                plan=query_plan,
            )


@pytest.mark.parametrize("compile_workers", [0, 2])
@torch.no_grad()
def test_cuda_graph_capture_replay_and_torch_compile(compile_workers: int):
    device = require_b12x()
    torch.manual_seed(77)
    tokens, num_heads, num_pages = 37, 32, 3
    k = torch.randn((tokens, 128), dtype=torch.bfloat16, device=device)
    norm_weight = torch.randn((128,), dtype=torch.float32, device=device) * 0.3 + 1.0
    norm_bias = torch.randn((128,), dtype=torch.float32, device=device) * 0.1
    index_k_cache = torch.zeros((num_pages, 64, 132), dtype=torch.uint8, device=device)
    slot_mapping = torch.arange(tokens, dtype=torch.int64, device=device)
    slot_mapping[3::5] = -1
    position_ids = _make_multimodal_positions(tokens, device)
    inv_freq = _glm54_inv_freq(device)

    q = torch.randn((tokens, num_heads, 128), dtype=torch.bfloat16, device=device)
    weights = torch.randn((tokens, num_heads), dtype=torch.float32, device=device)
    q_fp8 = torch.empty(
        (tokens, num_heads, 128), dtype=torch.float8_e4m3fn, device=device
    )
    q_scales = torch.empty((tokens, num_heads), dtype=torch.float32, device=device)
    weights_out = torch.empty((tokens, num_heads), dtype=torch.float32, device=device)

    key_plan = glm_unpooled.plan_write_keys(device)
    query_plan = glm_unpooled.plan_prepare_queries(device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=compile_workers, prime=False
    ) as session:
        session.prepare(
            (
                key_plan.request(
                    name="keys",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.write_keys(
                            k,
                            norm_weight,
                            norm_bias,
                            index_k_cache,
                            slot_mapping,
                            position_ids=position_ids,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
                query_plan.request(
                    name="queries",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.prepare_queries(
                            q,
                            weights,
                            q_fp8,
                            q_scales,
                            weights_out,
                            position_ids=position_ids,
                            inv_freq=inv_freq,
                        )
                    ),
                ),
            )
        )

        def step():
            glm_unpooled.write_unpooled_keys(
                k,
                norm_weight,
                norm_bias,
                index_k_cache,
                slot_mapping,
                position_ids=position_ids,
                inv_freq=inv_freq,
                plan=key_plan,
            )
            glm_unpooled.prepare_unpooled_queries(
                q,
                weights,
                q_fp8,
                q_scales,
                weights_out,
                position_ids=position_ids,
                inv_freq=inv_freq,
                plan=query_plan,
            )

        compiled = torch.compile(step, fullgraph=True, dynamic=False)
        compiled()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            for step_idx in range(3):
                k.normal_()
                q.normal_()
                weights.normal_()
                position_ids.copy_(
                    _make_multimodal_positions(tokens, device) + step_idx * 17
                )
                index_k_cache.zero_()
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                graph.replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                for field in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert before[field] == after[field]

                ref_q = _reference_query_transform(
                    q,
                    position_ids=position_ids,
                    inv_freq=inv_freq,
                    apply_mrope=True,
                    position_axes=3,
                    hadamard=True,
                )
                exp_q_fp8, exp_q_sc = _reference_fp8_quant(
                    ref_q, power_of_two_scale=True
                )
                _assert_fp8_close(q_fp8, exp_q_fp8)
                torch.testing.assert_close(q_scales, exp_q_sc, rtol=0, atol=0)
                torch.testing.assert_close(
                    weights_out, weights * exp_q_sc * (1.0 / 64.0), rtol=0, atol=0
                )

                # Verify active key rows dequantized from cache match reference.
                unpacked = unpack_index_k_cache_reference(
                    index_k_cache.view(num_pages, -1), num_tokens=num_pages * 64
                )
                ref_k = _reference_key_transform(
                    k,
                    norm_weight,
                    norm_bias,
                    position_ids=position_ids,
                    inv_freq=inv_freq,
                    eps=1e-6,
                    apply_mrope=True,
                    position_axes=3,
                    hadamard=True,
                )
                exp_k_fp8, exp_k_sc = _reference_fp8_quant(
                    ref_k, power_of_two_scale=True
                )
                active = slot_mapping >= 0
                active_slots = slot_mapping[active]
                exp_k_dequant = exp_k_fp8[active].float() * exp_k_sc[active].unsqueeze(
                    1
                )
                torch.testing.assert_close(
                    unpacked[active_slots], exp_k_dequant, rtol=1e-2, atol=1e-2
                )
        finally:
            graph.reset()
