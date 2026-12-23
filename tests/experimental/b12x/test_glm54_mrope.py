# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and GPU parity tests for GLM-5.4 interleaved 3D MRoPE in b12x."""

from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.mrope import (
    DEFAULT_MROPE_SECTION,
    DEFAULT_ROPE_DIM,
    DEFAULT_ROPE_THETA,
    MRoPEQuery,
    PreparedMRoPE,
    _mrope_qk_kernel,
    _validate_mrope_aliasing,
    apply_interleaved_mrope_qk,
    compute_inv_freq,
    compute_mrope_axes,
    pack_mrope_axes_mask,
    plan_mrope,
    run_mrope,
)
from b12x._lib.compile_plan import forbid_lowering
from b12x.preparation import PreparationSession, PreparedCall


def _get_hf_apply_rotary_pos_emb_interleave():
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
        apply_rotary_pos_emb_interleave,
    )

    return apply_rotary_pos_emb_interleave


def _reference_glm54_rotary_cos_sin(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    dtype: torch.dtype,
    mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match GlmLoopRotaryEmbedding.forward on flat [tokens], [1, tokens], or [3, tokens]."""
    if position_ids.ndim == 1:
        pos_3d = position_ids.view(1, 1, -1).expand(3, 1, -1)
    elif position_ids.ndim == 2 and position_ids.shape[0] == 1:
        pos_3d = position_ids.view(1, 1, -1).expand(3, 1, -1)
    elif position_ids.ndim == 2 and position_ids.shape[0] == 3:
        pos_3d = position_ids.unsqueeze(1)
    else:
        raise ValueError(f"unexpected position_ids shape {tuple(position_ids.shape)}")

    freqs = pos_3d[..., None].float() * inv_freq.to(
        device=position_ids.device, dtype=torch.float32
    )
    cos = freqs.cos()
    sin = freqs.sin()

    axes = torch.tensor(
        compute_mrope_axes(mrope_section),
        dtype=torch.long,
        device=position_ids.device,
    )
    gather_idx = axes.view(1, 1, 1, -1).expand(1, *cos.shape[1:])
    cos_thw = cos.gather(0, gather_idx).squeeze(0)
    sin_thw = sin.gather(0, gather_idx).squeeze(0)
    cos_full = torch.cat((cos_thw, cos_thw), dim=-1).to(dtype=dtype)
    sin_full = torch.cat((sin_thw, sin_thw), dim=-1).to(dtype=dtype)
    return cos_full, sin_full


def _reference_glm54_mrope_qk(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
    mrope_interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference MRoPE using GlmLoopRotaryEmbedding + apply_rotary_pos_emb_interleave."""
    cos, sin = _reference_glm54_rotary_cos_sin(
        position_ids, inv_freq, q_rot.dtype, mrope_section=mrope_section
    )
    q_4d = q_rot.unsqueeze(0) if q_rot.ndim == 3 else q_rot.unsqueeze(0).unsqueeze(2)
    if k_rot is None:
        k_4d = q_4d[:, :, :1, :]
    elif k_rot.ndim == 3:
        k_4d = k_rot.unsqueeze(0)
    else:
        k_4d = k_rot.unsqueeze(0).unsqueeze(2)

    if mrope_interleaved:
        apply_fn = _get_hf_apply_rotary_pos_emb_interleave()
        q_ref, k_ref = apply_fn(q_4d, k_4d, cos, sin, unsqueeze_dim=2)
    else:
        half = cos.shape[-1] // 2
        c = cos[..., :half].unsqueeze(2)
        s = sin[..., :half].unsqueeze(2)
        q1, q2 = q_4d[..., :half], q_4d[..., half:]
        k1, k2 = k_4d[..., :half], k_4d[..., half:]
        q_ref = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1)
        k_ref = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1)

    q_out = q_ref.squeeze(0) if q_rot.ndim == 3 else q_ref.squeeze(0).squeeze(1)
    if k_rot is None:
        return q_out, None
    k_out = k_ref.squeeze(0) if k_rot.ndim == 3 else k_ref.squeeze(0).squeeze(1)
    return q_out, k_out


def _make_multimodal_positions(
    num_tokens: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.int64,
    base_offset: int = 0,
) -> torch.Tensor:
    """Build realistic 3D [3, tokens] positions mixing text, image grid, and video grid."""
    t_pos = torch.empty(num_tokens, dtype=dtype, device=device)
    h_pos = torch.empty(num_tokens, dtype=dtype, device=device)
    w_pos = torch.empty(num_tokens, dtype=dtype, device=device)
    cursor = base_offset
    idx = 0
    # Text prefix.
    text_prefix = min(num_tokens, max(1, num_tokens // 4))
    for i in range(text_prefix):
        t_pos[idx] = cursor
        h_pos[idx] = cursor
        w_pos[idx] = cursor
        cursor += 1
        idx += 1
    # 2D image grid with distinct H and W coordinates.
    grid_h, grid_w = 8, 8
    img_tokens = min(num_tokens - idx, max(0, num_tokens // 3))
    for i in range(img_tokens):
        t_pos[idx] = cursor
        h_pos[idx] = cursor + (i // grid_w) % grid_h
        w_pos[idx] = cursor + (i % grid_w)
        idx += 1
    if img_tokens > 0:
        cursor += max(grid_h, grid_w)
    # 3D video grid spanning multiple temporal frames and spatial coordinates.
    frame_h, frame_w = 4, 4
    frame_area = frame_h * frame_w
    while idx < num_tokens:
        local = idx - text_prefix - img_tokens
        frame = local // frame_area
        rem = local % frame_area
        t_pos[idx] = cursor + frame * 2
        h_pos[idx] = cursor + (rem // frame_w)
        w_pos[idx] = cursor + (rem % frame_w)
        idx += 1
    return torch.stack((t_pos, h_pos, w_pos), dim=0)


def _require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda", torch.cuda.current_device())


def test_compute_mrope_axes_and_pack_mask_glm54():
    axes = compute_mrope_axes((8, 12, 12))
    expected_head = (0, 1, 2) * 8
    # After pair 23, remaining counts are [0, 4, 4]; starting at pair % 3 gives:
    # pair 24->1, 25->1, 26->2, 27->1, 28->1, 29->2, 30->2, 31->2.
    expected_tail = (1, 1, 2, 1, 1, 2, 2, 2)
    assert axes == expected_head + expected_tail
    assert len(axes) == 32
    assert axes.count(0) == 8
    assert axes.count(1) == 12
    assert axes.count(2) == 12

    mask = pack_mrope_axes_mask((8, 12, 12))
    assert mask == 0xA965924924924924
    assert mask.bit_length() == 64
    decoded = tuple((mask >> (2 * p)) & 3 for p in range(32))
    assert decoded == axes

    # Verify 128-dim packing (64 pairs -> 128 bits) and small 8-dim section.
    for section in ((1, 1, 2), (11, 11, 10), (16, 24, 24)):
        sec_axes = compute_mrope_axes(section)
        sec_mask = pack_mrope_axes_mask(section)
        assert (
            tuple((sec_mask >> (2 * p)) & 3 for p in range(len(sec_axes))) == sec_axes
        )

    with pytest.raises(ValueError):
        compute_mrope_axes((8, 12))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_mrope_axes((0, 0, 0))
    with pytest.raises(ValueError):
        compute_mrope_axes((-1, 16, 17))
    with pytest.raises(ValueError):
        pack_mrope_axes_mask((32, 32, 32))


def test_compute_inv_freq_matches_glm54_reference():
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA)
    expected = 1.0 / (
        8_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0)
    )
    assert inv_freq.dtype == torch.float32
    assert inv_freq.shape == (32,)
    torch.testing.assert_close(inv_freq, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("num_tokens", (1, 7, 128, 4096))
@pytest.mark.parametrize("num_q_heads", (8, 16, 32, 64))
@pytest.mark.parametrize("position_mode", ("3d", "1d_2d", "1d_flat"))
def test_glm54_mrope_exact_parity_grid(
    num_tokens: int, num_q_heads: int, position_mode: str
):
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    q = torch.randn(num_tokens, num_q_heads, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(num_tokens, 1, 64, device=device, dtype=torch.bfloat16)

    if position_mode == "3d":
        pos = _make_multimodal_positions(num_tokens, device=device)
    elif position_mode == "1d_2d":
        pos = torch.arange(num_tokens, dtype=torch.int64, device=device).unsqueeze(0)
    else:
        pos = torch.arange(num_tokens, dtype=torch.int64, device=device)

    q_ref, k_ref = _reference_glm54_mrope_qk(q, k, pos, inv_freq)

    q_inplace = q.clone()
    k_inplace = k.clone()
    q_res, k_res = apply_interleaved_mrope_qk(q_inplace, k_inplace, pos, inv_freq)
    assert q_res is q_inplace
    assert k_res is k_inplace
    torch.testing.assert_close(q_res, q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_res, k_ref, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("num_tokens", (1, 7, 128, 4096))
@pytest.mark.parametrize("num_q_heads", (8, 16, 32, 64))
def test_glm54_mrope_noncontiguous_mla_and_indexer_slices(
    num_tokens: int, num_q_heads: int
):
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    pos = _make_multimodal_positions(num_tokens, device=device, base_offset=17)

    # MLA query slice: q[..., 192:] inside [tokens, heads, 256] and kv[..., 512:] inside [tokens, 576].
    q_mla_full = torch.randn(
        num_tokens, num_q_heads, 256, device=device, dtype=torch.bfloat16
    )
    kv_mla_full = torch.randn(num_tokens, 576, device=device, dtype=torch.bfloat16)
    q_mla_pass_orig = q_mla_full[..., :192].clone()
    kv_mla_pass_orig = kv_mla_full[..., :512].clone()
    q_ref, k_ref = _reference_glm54_mrope_qk(
        q_mla_full[..., 192:], kv_mla_full[..., 512:], pos, inv_freq
    )

    q_rot_view = q_mla_full[..., 192:]
    k_rot_view = kv_mla_full[..., 512:]
    assert not q_rot_view.is_contiguous()
    assert k_rot_view.stride(0) == 576
    if num_tokens > 1:
        assert not k_rot_view.is_contiguous()
    q_out, k_out = apply_interleaved_mrope_qk(q_rot_view, k_rot_view, pos, inv_freq)
    assert q_out.data_ptr() == q_rot_view.data_ptr()
    assert k_out is not None and k_out.data_ptr() == k_rot_view.data_ptr()
    torch.testing.assert_close(
        q_mla_full[..., :192], q_mla_pass_orig, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        kv_mla_full[..., :512], kv_mla_pass_orig, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(q_mla_full[..., 192:], q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(kv_mla_full[..., 512:], k_ref, atol=0.0, rtol=0.0)

    # Indexer query slice: q[..., :64] inside [tokens, 32, 128] and k[..., :64] inside [tokens, 128].
    q_idx_full = torch.randn(num_tokens, 32, 128, device=device, dtype=torch.bfloat16)
    k_idx_full = torch.randn(num_tokens, 128, device=device, dtype=torch.bfloat16)
    q_idx_pass_orig = q_idx_full[..., 64:].clone()
    k_idx_pass_orig = k_idx_full[..., 64:].clone()
    q_idx_ref, k_idx_ref = _reference_glm54_mrope_qk(
        q_idx_full[..., :64], k_idx_full[..., :64], pos, inv_freq
    )

    apply_interleaved_mrope_qk(
        q_idx_full[..., :64], k_idx_full[..., :64], pos, inv_freq
    )
    torch.testing.assert_close(
        q_idx_full[..., 64:], q_idx_pass_orig, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        k_idx_full[..., 64:], k_idx_pass_orig, atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(q_idx_full[..., :64], q_idx_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_idx_full[..., :64], k_idx_ref, atol=0.0, rtol=0.0)


def test_glm54_mrope_k_rot_modes_and_out_of_place():
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    tokens = 19
    pos = _make_multimodal_positions(tokens, device=device)
    q = torch.randn(tokens, 16, 64, device=device, dtype=torch.bfloat16)

    # k_rot=None, in-place and out-of-place.
    q_ref_only, _ = _reference_glm54_mrope_qk(q, None, pos, inv_freq)
    q_out_buf = torch.empty_like(q)
    q_orig = q.clone()
    q_res, k_res = apply_interleaved_mrope_qk(q, None, pos, inv_freq, q_out=q_out_buf)
    assert q_res is q_out_buf
    assert k_res is None
    torch.testing.assert_close(q, q_orig, atol=0.0, rtol=0.0)
    torch.testing.assert_close(q_out_buf, q_ref_only, atol=0.0, rtol=0.0)

    # k_rot as [tokens, 1, 64] and [tokens, 64], out-of-place into strided targets.
    for k_shape in ((tokens, 1, 64), (tokens, 64), (tokens, 4, 64)):
        k = torch.randn(k_shape, device=device, dtype=torch.bfloat16)
        k_orig = k.clone()
        q_ref, k_ref = _reference_glm54_mrope_qk(q, k, pos, inv_freq)
        q_dst = torch.empty_like(q)
        k_dst = torch.empty_like(k)
        q_res, k_res = apply_interleaved_mrope_qk(
            q, k, pos, inv_freq, q_out=q_dst, k_out=k_dst
        )
        assert q_res is q_dst
        assert k_res is k_dst
        torch.testing.assert_close(q, q_orig, atol=0.0, rtol=0.0)
        torch.testing.assert_close(k, k_orig, atol=0.0, rtol=0.0)
        torch.testing.assert_close(q_dst, q_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(k_dst, k_ref, atol=0.0, rtol=0.0)


def test_glm54_mrope_large_positions_up_to_1m():
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    tokens = 256
    # Span positions up to 1,048,576 across all three axes.
    pos_t = torch.linspace(0, 1_048_576, tokens, device=device).to(torch.int64)
    pos_h = torch.linspace(524_288, 1_048_576, tokens, device=device).to(torch.int64)
    pos_w = torch.linspace(1_000_000, 1_048_576, tokens, device=device).to(torch.int64)
    pos_3d = torch.stack((pos_t, pos_h, pos_w), dim=0)
    pos_3d[:, -1] = 1_048_576

    for dtype in (torch.bfloat16, torch.float32):
        q = torch.randn(tokens, 16, 64, device=device, dtype=dtype)
        k = torch.randn(tokens, 1, 64, device=device, dtype=dtype)
        q_ref, k_ref = _reference_glm54_mrope_qk(q, k, pos_3d, inv_freq)
        q_out, k_out = apply_interleaved_mrope_qk(
            q.clone(), k.clone(), pos_3d, inv_freq
        )
        if dtype == torch.bfloat16:
            torch.testing.assert_close(q_out, q_ref, atol=0.0, rtol=0.0)
            torch.testing.assert_close(k_out, k_ref, atol=0.0, rtol=0.0)
        else:
            torch.testing.assert_close(q_out, q_ref, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(k_out, k_ref, atol=1e-6, rtol=1e-6)


def test_glm54_mrope_inactive_negative_positions():
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    tokens = 16
    q = torch.randn(tokens, 8, 64, device=device, dtype=torch.bfloat16)
    k = torch.randn(tokens, 64, device=device, dtype=torch.bfloat16)

    # 3D: mark rows 0, 5, 11, 15 inactive via negative positions on different axes.
    pos_3d = _make_multimodal_positions(tokens, device=device)
    pos_3d[:, 0] = -1
    pos_3d[0, 5] = -1
    pos_3d[1, 11] = -7
    pos_3d[2, 15] = -100
    inactive_mask = (pos_3d < 0).any(dim=0)
    active_mask = ~inactive_mask

    q_in = q.clone()
    k_in = k.clone()
    apply_interleaved_mrope_qk(q_in, k_in, pos_3d, inv_freq)
    assert torch.isfinite(q_in).all()
    assert torch.isfinite(k_in).all()
    # Inactive rows remain completely untouched.
    torch.testing.assert_close(
        q_in[inactive_mask], q[inactive_mask], atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        k_in[inactive_mask], k[inactive_mask], atol=0.0, rtol=0.0
    )
    # Active rows match reference bit-for-bit.
    q_ref, k_ref = _reference_glm54_mrope_qk(
        q[active_mask], k[active_mask], pos_3d[:, active_mask], inv_freq
    )
    torch.testing.assert_close(q_in[active_mask], q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_in[active_mask], k_ref, atol=0.0, rtol=0.0)

    # Out-of-place with sentinel output buffer: inactive rows preserve sentinel values.
    q_sentinel = torch.full_like(q, 3.5)
    k_sentinel = torch.full_like(k, -2.25)
    apply_interleaved_mrope_qk(
        q, k, pos_3d, inv_freq, q_out=q_sentinel, k_out=k_sentinel
    )
    torch.testing.assert_close(
        q_sentinel[inactive_mask],
        torch.full_like(q[inactive_mask], 3.5),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(
        k_sentinel[inactive_mask],
        torch.full_like(k[inactive_mask], -2.25),
        atol=0.0,
        rtol=0.0,
    )
    torch.testing.assert_close(q_sentinel[active_mask], q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_sentinel[active_mask], k_ref, atol=0.0, rtol=0.0)

    # 1D negative positions.
    pos_1d = torch.arange(tokens, dtype=torch.int64, device=device)
    pos_1d[3] = -1
    pos_1d[9] = -42
    q_1d = q.clone()
    apply_interleaved_mrope_qk(q_1d, None, pos_1d, inv_freq)
    torch.testing.assert_close(q_1d[3], q[3], atol=0.0, rtol=0.0)
    torch.testing.assert_close(q_1d[9], q[9], atol=0.0, rtol=0.0)
    active_1d = pos_1d >= 0
    q_ref_1d, _ = _reference_glm54_mrope_qk(
        q[active_1d], None, pos_1d[active_1d], inv_freq
    )
    torch.testing.assert_close(q_1d[active_1d], q_ref_1d, atol=0.0, rtol=0.0)


def test_glm54_mrope_half_split_and_alternate_rope_dims():
    device = _require_cuda()
    tokens = 23
    pos = _make_multimodal_positions(tokens, device=device)

    # Half-split (mrope_interleaved=False) with rope_dim=64.
    inv64 = compute_inv_freq(64, DEFAULT_ROPE_THETA, device=device)
    q64 = torch.randn(tokens, 8, 64, device=device, dtype=torch.bfloat16)
    k64 = torch.randn(tokens, 1, 64, device=device, dtype=torch.bfloat16)
    q_ref, k_ref = _reference_glm54_mrope_qk(
        q64, k64, pos, inv64, mrope_interleaved=False
    )
    q_out, k_out = apply_interleaved_mrope_qk(
        q64.clone(), k64.clone(), pos, inv64, mrope_interleaved=False
    )
    torch.testing.assert_close(q_out, q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_out, k_ref, atol=0.0, rtol=0.0)

    # rope_dim=128 (exercises 128-bit AXES_MASK splitting) and rope_dim=8.
    for rope_dim, section in ((128, (16, 24, 24)), (8, (1, 1, 2))):
        inv = compute_inv_freq(rope_dim, DEFAULT_ROPE_THETA, device=device)
        q = torch.randn(tokens, 8, rope_dim, device=device, dtype=torch.bfloat16)
        k = torch.randn(tokens, 1, rope_dim, device=device, dtype=torch.bfloat16)
        q_ref, k_ref = _reference_glm54_mrope_qk(
            q, k, pos, inv, mrope_section=section, mrope_interleaved=True
        )
        q_out, k_out = apply_interleaved_mrope_qk(
            q.clone(), k.clone(), pos, inv, mrope_section=section
        )
        torch.testing.assert_close(q_out, q_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(k_out, k_ref, atol=0.0, rtol=0.0)

    # FP16 and int32 positions.
    q16 = torch.randn(tokens, 8, 64, device=device, dtype=torch.float16)
    k16 = torch.randn(tokens, 1, 64, device=device, dtype=torch.float16)
    pos_i32 = pos.to(torch.int32)
    q16_ref, k16_ref = _reference_glm54_mrope_qk(q16, k16, pos_i32, inv64)
    q16_out, k16_out = apply_interleaved_mrope_qk(
        q16.clone(), k16.clone(), pos_i32, inv64
    )
    torch.testing.assert_close(q16_out, q16_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k16_out, k16_ref, atol=0.0, rtol=0.0)


def test_glm54_mrope_specialization_count_exactly_two_cubins():
    """Verify GLM-5.4 BF16 compiles only 2 cubins (3D [8, 12, 12] and 1D)."""
    device = _require_cuda()
    dev_idx = device.index
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)

    # Clear this kernel's per-device JIT cache to count GLM-5.4 specializations cleanly.
    cache_entry = _mrope_qk_kernel.device_caches.get(dev_idx)
    if cache_entry is not None:
        cache_entry[0].clear()

    # Sweep diverse runtime token counts, head counts, strided slices, k_rot modes,
    # unaligned position slices, and in-place/out-of-place buffers.
    for num_tokens in (1, 7, 128, 4096):
        pos_3d_buf = _make_multimodal_positions(num_tokens + 2, device=device)
        pos_3d = pos_3d_buf[:, 1 : 1 + num_tokens]  # Non-16B-aligned start offset.
        pos_1d_2d = torch.arange(
            num_tokens, dtype=torch.int64, device=device
        ).unsqueeze(0)
        pos_1d_flat = torch.arange(num_tokens, dtype=torch.int64, device=device)
        for num_q_heads in (8, 16, 32, 64):
            q_mla = torch.randn(
                num_tokens, num_q_heads, 256, device=device, dtype=torch.bfloat16
            )
            kv_mla = torch.randn(num_tokens, 576, device=device, dtype=torch.bfloat16)
            apply_interleaved_mrope_qk(
                q_mla[..., 192:], kv_mla[..., 512:], pos_3d, inv_freq
            )
            apply_interleaved_mrope_qk(q_mla[..., 192:], None, pos_1d_2d, inv_freq)
            q_dst = torch.empty(
                num_tokens, num_q_heads, 64, device=device, dtype=torch.bfloat16
            )
            k_3d = torch.randn(num_tokens, 1, 64, device=device, dtype=torch.bfloat16)
            apply_interleaved_mrope_qk(
                q_mla[..., 192:], k_3d, pos_1d_flat, inv_freq, q_out=q_dst
            )

    cubin_count = len(_mrope_qk_kernel.device_caches[dev_idx][0])
    assert cubin_count == 2, (
        f"expected exactly 2 GLM-5.4 cubins (3D + 1D), got {cubin_count}"
    )


def test_glm54_mrope_preparation_session_and_cuda_graph():
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)

    plan_3d = plan_mrope(
        device=device,
        rope_dim=64,
        position_axes=3,
        mrope_section=(8, 12, 12),
        mrope_interleaved=True,
        dtype=torch.bfloat16,
        position_dtype=torch.int64,
    )
    plan_1d = plan_mrope(
        device=device,
        rope_dim=64,
        position_axes=1,
        mrope_interleaved=True,
        dtype=torch.bfloat16,
        position_dtype=torch.int64,
    )
    assert isinstance(plan_3d.query, MRoPEQuery)
    assert plan_1d.query.mrope_section == (0, 0, 0)

    q_prime = torch.randn(4, 8, 64, device=device, dtype=torch.bfloat16)
    k_prime = torch.randn(4, 1, 64, device=device, dtype=torch.bfloat16)
    pos_3d_prime = _make_multimodal_positions(4, device=device)
    pos_1d_prime = torch.arange(4, dtype=torch.int64, device=device).unsqueeze(0)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan_3d.request(
                    name="mrope_3d",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(q_prime, k_prime, pos_3d_prime, inv_freq)
                    ),
                ),
                plan_1d.request(
                    name="mrope_1d",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(q_prime, None, pos_1d_prime, inv_freq)
                    ),
                ),
            )
        )

        assert isinstance(plan_3d._prepared.state, PreparedMRoPE)
        assert isinstance(plan_1d._prepared.state, PreparedMRoPE)

        # Prepared plans run across arbitrary runtime shapes without recompiling or allocating.
        for tokens, q_heads in ((1, 64), (7, 32), (128, 16)):
            q_buf = torch.randn(
                tokens, q_heads, 256, device=device, dtype=torch.bfloat16
            )
            kv_buf = torch.randn(tokens, 576, device=device, dtype=torch.bfloat16)
            pos_3d = _make_multimodal_positions(tokens, device=device)
            q_ref, k_ref = _reference_glm54_mrope_qk(
                q_buf[..., 192:], kv_buf[..., 512:], pos_3d, inv_freq
            )
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_allocated(device)
            with forbid_lowering():
                run_mrope(
                    plan_3d, q_buf[..., 192:], kv_buf[..., 512:], pos_3d, inv_freq
                )
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == alloc_before
            torch.testing.assert_close(q_buf[..., 192:], q_ref, atol=0.0, rtol=0.0)
            torch.testing.assert_close(kv_buf[..., 512:], k_ref, atol=0.0, rtol=0.0)

            q_1d = torch.randn(tokens, q_heads, 64, device=device, dtype=torch.bfloat16)
            pos_1d = torch.arange(tokens, dtype=torch.int64, device=device).unsqueeze(0)
            q_ref_1d, _ = _reference_glm54_mrope_qk(q_1d, None, pos_1d, inv_freq)
            torch.cuda.synchronize(device)
            alloc_before = torch.cuda.memory_allocated(device)
            with forbid_lowering():
                run_mrope(plan_1d, q_1d, None, pos_1d, inv_freq)
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == alloc_before
            torch.testing.assert_close(q_1d, q_ref_1d, atol=0.0, rtol=0.0)

        # CUDA graph capture and replay for both prepared plan and direct entry point.
        tokens = 32
        q_graph_in = torch.randn(tokens, 16, 256, device=device, dtype=torch.bfloat16)
        k_graph_in = torch.randn(tokens, 576, device=device, dtype=torch.bfloat16)
        q_graph_out = torch.empty(tokens, 16, 64, device=device, dtype=torch.bfloat16)
        k_graph_out = torch.empty(tokens, 64, device=device, dtype=torch.bfloat16)
        pos_graph = _make_multimodal_positions(tokens, device=device)

        q_direct_in = torch.randn(tokens, 32, 128, device=device, dtype=torch.bfloat16)
        q_direct_out = torch.empty(tokens, 32, 64, device=device, dtype=torch.bfloat16)

        # Warm up on a non-default stream before capture.
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            run_mrope(
                plan_3d,
                q_graph_in[..., 192:],
                k_graph_in[..., 512:],
                pos_graph,
                inv_freq,
                q_out=q_graph_out,
                k_out=k_graph_out,
            )
            apply_interleaved_mrope_qk(
                q_direct_in[..., :64],
                None,
                pos_graph,
                inv_freq,
                q_out=q_direct_out,
            )
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run_mrope(
                plan_3d,
                q_graph_in[..., 192:],
                k_graph_in[..., 512:],
                pos_graph,
                inv_freq,
                q_out=q_graph_out,
                k_out=k_graph_out,
            )
            apply_interleaved_mrope_qk(
                q_direct_in[..., :64],
                None,
                pos_graph,
                inv_freq,
                q_out=q_direct_out,
            )

        # Replay twice with fresh inputs and updated positions.
        for offset in (0, 500_000):
            q_graph_in.copy_(torch.randn_like(q_graph_in))
            k_graph_in.copy_(torch.randn_like(k_graph_in))
            q_direct_in.copy_(torch.randn_like(q_direct_in))
            pos_graph.copy_(
                _make_multimodal_positions(tokens, device=device, base_offset=offset)
            )
            graph.replay()
            torch.cuda.synchronize(device)

            q_ref, k_ref = _reference_glm54_mrope_qk(
                q_graph_in[..., 192:], k_graph_in[..., 512:], pos_graph, inv_freq
            )
            q_dir_ref, _ = _reference_glm54_mrope_qk(
                q_direct_in[..., :64], None, pos_graph, inv_freq
            )
            torch.testing.assert_close(q_graph_out, q_ref, atol=0.0, rtol=0.0)
            torch.testing.assert_close(k_graph_out, k_ref, atol=0.0, rtol=0.0)
            torch.testing.assert_close(q_direct_out, q_dir_ref, atol=0.0, rtol=0.0)


def test_glm54_mrope_torch_compile_fullgraph():
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)

    plan_3d = plan_mrope(
        device=device,
        rope_dim=64,
        position_axes=3,
        mrope_section=(8, 12, 12),
        dtype=torch.bfloat16,
        position_dtype=torch.int64,
    )

    q_prime = torch.randn(4, 8, 64, device=device, dtype=torch.bfloat16)
    pos_prime = _make_multimodal_positions(4, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan_3d.request(
                    name="mrope_3d_compile",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(q_prime, None, pos_prime, inv_freq)
                    ),
                ),
            )
        )

        @torch.compile(fullgraph=True)
        def compiled_inplace_direct(q_full, kv_full, pos, freq):
            apply_interleaved_mrope_qk(q_full[..., 192:], kv_full[..., 512:], pos, freq)
            return q_full, kv_full

        @torch.compile(fullgraph=True)
        def compiled_out_of_place_prepared(q_full, pos, freq, q_dst):
            run_mrope(plan_3d, q_full[..., :64], None, pos, freq, q_out=q_dst)
            return q_dst

        tokens = 32
        pos = _make_multimodal_positions(tokens, device=device, base_offset=42)
        q_mla = torch.randn(tokens, 16, 256, device=device, dtype=torch.bfloat16)
        kv_mla = torch.randn(tokens, 576, device=device, dtype=torch.bfloat16)
        q_pass_orig = q_mla[..., :192].clone()
        kv_pass_orig = kv_mla[..., :512].clone()
        q_ref, k_ref = _reference_glm54_mrope_qk(
            q_mla[..., 192:], kv_mla[..., 512:], pos, inv_freq
        )

        q_out_full, kv_out_full = compiled_inplace_direct(q_mla, kv_mla, pos, inv_freq)
        torch.testing.assert_close(
            q_out_full[..., :192], q_pass_orig, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            kv_out_full[..., :512], kv_pass_orig, atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(q_out_full[..., 192:], q_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(kv_out_full[..., 512:], k_ref, atol=0.0, rtol=0.0)

        q_idx = torch.randn(tokens, 32, 128, device=device, dtype=torch.bfloat16)
        q_idx_ref, _ = _reference_glm54_mrope_qk(q_idx[..., :64], None, pos, inv_freq)
        q_dst = torch.empty(tokens, 32, 64, device=device, dtype=torch.bfloat16)
        q_compiled = compiled_out_of_place_prepared(q_idx, pos, inv_freq, q_dst)
        torch.testing.assert_close(q_compiled, q_idx_ref, atol=0.0, rtol=0.0)


def test_glm54_mrope_indexer_hadamard_equivalence():
    """Confirm in-place slice rotation followed by Hadamard matches GlmLoopIndexer."""
    device = _require_cuda()
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    tokens = 64
    pos = _make_multimodal_positions(tokens, device=device, base_offset=100)

    def normalized_hadamard(hidden_states: torch.Tensor) -> torch.Tensor:
        width = hidden_states.shape[-1]
        values = hidden_states.float()
        stride = 1
        while stride < width:
            pairs = values.reshape(*hidden_states.shape[:-1], -1, 2, stride)
            left, right = pairs.unbind(-2)
            values = torch.stack((left + right, left - right), dim=-2).reshape_as(
                hidden_states
            )
            stride *= 2
        return (values * width**-0.5).to(hidden_states.dtype)

    q = torch.randn(tokens, 32, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(tokens, 128, device=device, dtype=torch.bfloat16)

    q_rot_ref, k_rot_ref = _reference_glm54_mrope_qk(
        q[..., :64], k[..., :64], pos, inv_freq
    )
    q_had_ref = normalized_hadamard(torch.cat((q_rot_ref, q[..., 64:]), dim=-1))
    k_had_ref = normalized_hadamard(torch.cat((k_rot_ref, k[..., 64:]), dim=-1))

    q_inplace = q.clone()
    k_inplace = k.clone()
    apply_interleaved_mrope_qk(q_inplace[..., :64], k_inplace[..., :64], pos, inv_freq)
    q_had = normalized_hadamard(q_inplace)
    k_had = normalized_hadamard(k_inplace)

    torch.testing.assert_close(q_had, q_had_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_had, k_had_ref, atol=0.0, rtol=0.0)


def test_glm54_mrope_aliasing_validation_cpu():
    """Verify exact in-place and disjoint strided/fused-QKV slices pass while overlaps fail."""
    tokens, q_heads, k_heads, rope_dim = 8, 16, 4, 64
    pos = torch.arange(tokens, dtype=torch.int64)
    inv_freq = compute_inv_freq(rope_dim, DEFAULT_ROPE_THETA)

    # Exact in-place (same object and distinct identical view) and separate buffers.
    q_buf = torch.empty(tokens, q_heads, 192, dtype=torch.bfloat16)
    k_buf = torch.empty(tokens, k_heads, 192, dtype=torch.bfloat16)
    _validate_mrope_aliasing(
        q_buf[..., 64:128], q_buf[..., 64:128], None, None, pos, inv_freq
    )
    _validate_mrope_aliasing(
        q_buf[..., 64:128],
        q_buf[..., 64:128].view_as(q_buf[..., 64:128]),
        k_buf[..., 64:128],
        k_buf[..., 64:128],
        pos,
        inv_freq,
    )
    # Disjoint feature slices in the same backing buffer.
    _validate_mrope_aliasing(
        q_buf[..., 0:64], q_buf[..., 64:128], None, None, pos, inv_freq
    )
    # Fused QKV buffer with interleaved Q and K heads per token (3D and 2D K).
    qkv = torch.empty(tokens, q_heads + k_heads, 256, dtype=torch.bfloat16)
    _validate_mrope_aliasing(
        qkv[:, :q_heads, 192:256],
        qkv[:, :q_heads, 192:256],
        qkv[:, q_heads:, 192:256],
        qkv[:, q_heads:, 192:256],
        pos,
        inv_freq,
    )
    qkv_flat = torch.empty(tokens, q_heads * 256 + 576, dtype=torch.bfloat16)
    q_from_flat = qkv_flat[:, : q_heads * 256].view(tokens, q_heads, 256)[..., 192:]
    k_from_flat = qkv_flat[:, q_heads * 256 :][..., 512:]
    _validate_mrope_aliasing(
        q_from_flat, q_from_flat, k_from_flat, k_from_flat, pos, inv_freq
    )
    # Head-major transposed disjoint slices.
    hm = torch.empty(q_heads, tokens, 128, dtype=torch.bfloat16).transpose(0, 1)
    _validate_mrope_aliasing(hm[..., :64], hm[..., 64:128], None, None, pos, inv_freq)
    # Zero tokens is a no-op.
    empty_q = torch.empty(0, q_heads, rope_dim, dtype=torch.bfloat16)
    _validate_mrope_aliasing(empty_q, empty_q, None, None, pos[:0], inv_freq)

    # Partial overlap in feature dimension (q_rot vs q_out, k_rot vs k_out).
    with pytest.raises(ValueError, match="q_rot and q_out"):
        _validate_mrope_aliasing(
            q_buf[..., 64:128], q_buf[..., 65:129], None, None, pos, inv_freq
        )
    with pytest.raises(ValueError, match="k_rot and k_out"):
        _validate_mrope_aliasing(
            q_buf[..., :64],
            q_buf[..., :64],
            k_buf[..., 64:128],
            k_buf[..., 65:129],
            pos,
            inv_freq,
        )

    # Partial overlap in head and token dimensions.
    with pytest.raises(ValueError, match="q_rot and q_out"):
        _validate_mrope_aliasing(
            q_buf[:, 0:8, :64], q_buf[:, 4:12, :64], None, None, pos, inv_freq
        )
    with pytest.raises(ValueError, match="q_rot and q_out"):
        _validate_mrope_aliasing(
            q_buf[0:4, :, :64], q_buf[2:6, :, :64], None, None, pos[:4], inv_freq
        )

    # Cross Q/K overlaps (including exact overlap across Q and K CTAs).
    with pytest.raises(ValueError, match="q_out and k_rot"):
        _validate_mrope_aliasing(
            qkv[:, :q_heads, :64],
            qkv[:, 2 : 2 + q_heads, 192:256],
            qkv[:, q_heads:, 192:256],
            torch.empty(tokens, k_heads, 64, dtype=torch.bfloat16),
            pos,
            inv_freq,
        )
    with pytest.raises(ValueError, match="k_out and q_rot"):
        _validate_mrope_aliasing(
            qkv[:, :q_heads, 192:256],
            torch.empty(tokens, q_heads, 64, dtype=torch.bfloat16),
            qkv[:, q_heads:, :64],
            qkv[:, :k_heads, 192:256],
            pos,
            inv_freq,
        )
    with pytest.raises(ValueError, match="q_out and k_out"):
        shared_dst = torch.empty(tokens, k_heads, 64, dtype=torch.bfloat16)
        _validate_mrope_aliasing(
            q_buf[:, :k_heads, :64],
            shared_dst,
            k_buf[:, :k_heads, :64],
            shared_dst,
            pos,
            inv_freq,
        )
    with pytest.raises(ValueError, match="q_out and k_rot"):
        _validate_mrope_aliasing(
            q_buf[:, :k_heads, :64],
            q_buf[:, :k_heads, :64],
            q_buf[:, :k_heads, :64],
            q_buf[:, :k_heads, :64],
            pos,
            inv_freq,
        )

    # Self-overlapping output views (broadcast / overlapping strides).
    with pytest.raises(ValueError, match="self-overlap"):
        _validate_mrope_aliasing(
            q_buf[..., :64],
            torch.empty(1, q_heads, 64, dtype=torch.bfloat16).expand(
                tokens, q_heads, 64
            ),
            None,
            None,
            pos,
            inv_freq,
        )
    with pytest.raises(ValueError, match="self-overlap"):
        _validate_mrope_aliasing(
            q_buf[..., :64],
            torch.empty(tokens, 1, 64, dtype=torch.bfloat16).expand(
                tokens, q_heads, 64
            ),
            None,
            None,
            pos,
            inv_freq,
        )

    # Output overlapping inv_freq.
    fp32_buf = torch.empty(tokens, 1, 64, dtype=torch.float32)
    with pytest.raises(ValueError, match="inv_freq"):
        _validate_mrope_aliasing(
            torch.empty(tokens, 1, 64, dtype=torch.float32),
            fp32_buf,
            None,
            None,
            pos,
            fp32_buf[0, 0, :32],
        )


def test_glm54_mrope_aliasing_guards_and_fused_qkv_cuda():
    """Verify CUDA dispatch rejects partial overlap and executes fused-QKV slices cleanly."""
    device = _require_cuda()
    tokens, q_heads, k_heads = 16, 8, 2
    inv_freq = compute_inv_freq(DEFAULT_ROPE_DIM, DEFAULT_ROPE_THETA, device=device)
    pos = _make_multimodal_positions(tokens, device=device)

    buf = torch.randn(tokens, q_heads, 192, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="q_rot and q_out"):
        apply_interleaved_mrope_qk(
            buf[..., 64:128], None, pos, inv_freq, q_out=buf[..., 65:129]
        )

    qkv = torch.randn(
        tokens, q_heads + k_heads, 256, device=device, dtype=torch.bfloat16
    )
    q_ref, k_ref = _reference_glm54_mrope_qk(
        qkv[:, :q_heads, 192:256], qkv[:, q_heads:, 192:256], pos, inv_freq
    )
    q_pass = qkv[:, :, :192].clone()
    apply_interleaved_mrope_qk(
        qkv[:, :q_heads, 192:256], qkv[:, q_heads:, 192:256], pos, inv_freq
    )
    torch.testing.assert_close(qkv[:, :, :192], q_pass, atol=0.0, rtol=0.0)
    torch.testing.assert_close(qkv[:, :q_heads, 192:256], q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(qkv[:, q_heads:, 192:256], k_ref, atol=0.0, rtol=0.0)
