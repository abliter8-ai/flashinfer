# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests and SM120 GPU parity tests for SwiGLUOAI and ReLU2 in nvfp4_decode_tc."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import replace
import pickle

import pytest
import torch

from b12x._lib.intrinsics.reference import (
    _fp4_encode_nibbles,
    _fp4_quantize_values,
    swizzle_block_scale,
)
from b12x._lib.quant.csf_blocks import BlockStorageLayout
from b12x.moe import fused_moe
from b12x.moe._shared.kernels import nvfp4_decode_tc as tc_mod
from b12x.moe._shared.kernels.activations import (
    SWIGLUOAI_DEFAULT_ALPHA,
    SWIGLUOAI_DEFAULT_BETA,
    SWIGLUOAI_DEFAULT_LIMIT,
    SWIGLUOAI_UNINTERLEAVE,
    moe_activation_w1_rows,
)
from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    Nvfp4DecodeTcFc1,
    _Nvfp4DecodeTcBundle,
    compile_nvfp4_decode_tc,
    launch_nvfp4_decode_tc,
    nvfp4_decode_tc_scratch_nbytes,
    nvfp4_decode_tc_supported,
)
from b12x.moe.fused_moe._preparation import (
    Nvfp4DecodeTcDirectPoolInvocation,
    _CsfPlaneSnapshot,
    _CsfValidationCacheEntry,
)
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    _csf_inline_eligible,
    _nvfp4_decode_tc_query_supported,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    plan_compile_jobs,
    require_prepared,
)
from b12x._lib.runtime_control import kernel_resolution_guard

from ..conftest import require_b12x
from .test_nvfp4_decode_tc import (
    _FP4_DEQUANT_LUT,
    _cos,
    _inject_csf_exception_regimes,
)


def _make_zero_exception_csf_storage(
    rows: int, columns: int, num_experts: int
) -> torch.Tensor:
    layout = BlockStorageLayout(rows, columns, num_experts, "nvfp4", group_records=True)
    buf = torch.zeros(layout.source_records, dtype=torch.uint8)
    buf[:8].view(torch.int64).fill_(layout.source_records)
    return buf


def _make_nvfp4_weights_for_activation(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
    *,
    activation: str,
    seed: int = 17,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w1_rows = moe_activation_w1_rows(activation, intermediate_size)
    w1_fp4 = torch.randint(
        0,
        256,
        (num_experts, w1_rows, hidden_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w2_fp4 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        dtype=torch.uint8,
        device=device,
        generator=gen,
    )
    w1_s = swizzle_block_scale(
        torch.empty(
            (num_experts, w1_rows, hidden_size // 16),
            dtype=torch.float32,
            device=device,
        )
        .uniform_(0.25, 1.5, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    w2_s = swizzle_block_scale(
        torch.empty(
            (num_experts, hidden_size, intermediate_size // 16),
            dtype=torch.float32,
            device=device,
        )
        .uniform_(0.25, 1.5, generator=gen)
        .to(torch.float8_e4m3fn)
    )
    a1_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    a2_gs = torch.full((num_experts,), 1.0, dtype=torch.float32, device=device)
    w1_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    w2_alpha = torch.full((num_experts,), 0.125, dtype=torch.float32, device=device)
    return w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs


def _independent_nvfp4_moe_oracle_activation(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_fp4: torch.Tensor,
    w1_s: torch.Tensor,
    w1_alpha: torch.Tensor,
    a1_gs: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_s: torch.Tensor,
    w2_alpha: torch.Tensor,
    a2_gs: torch.Tensor,
    *,
    activation: str,
    w13_layout: str = "w13",
    swiglu_limit: float | None = None,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> torch.Tensor:
    """Independent pure-PyTorch FP32 oracle for silu, swigluoai_uninterleave, and relu2."""
    device = x.device
    lut = torch.tensor(_FP4_DEQUANT_LUT, dtype=torch.float32, device=device)

    def _unswizzle_sf(s: torch.Tensor) -> torch.Tensor:
        b, r, c = s.shape
        return (
            s.view(b, r // 128, c // 4, 32, 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .contiguous()
            .view(b, r, c)
        )

    def _dequant(fp4_u8: torch.Tensor, sf_e4m3: torch.Tensor) -> torch.Tensor:
        lo = lut[(fp4_u8 & 0xF).long()]
        hi = lut[((fp4_u8 >> 4) & 0xF).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(*fp4_u8.shape[:-1], -1)
        sf = sf_e4m3.view(torch.float8_e4m3fn).float()
        return (vals.view(*sf.shape, 16) * sf.unsqueeze(-1)).reshape(vals.shape)

    def _quant_exact(t: torch.Tensor, gs: float) -> tuple[torch.Tensor, torch.Tensor]:
        tf = t.float().view(*t.shape[:-1], -1, 16)
        amax = tf.abs().amax(dim=-1, keepdim=True)
        scale = (amax * gs / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        qscale = scale.float()
        valid = (qscale != 0) & (gs != 0.0)
        vscale = torch.where(valid, qscale / gs, torch.ones_like(qscale))
        scaled = torch.where(valid, tf / vscale, torch.zeros_like(tf))
        qvals = _fp4_quantize_values(scaled).view(*t.shape)
        nibs = _fp4_encode_nibbles(qvals).view(*t.shape[:-1], -1, 2)
        packed = (nibs[..., 0] | (nibs[..., 1] << 4)).to(torch.uint8)
        return packed, scale.view(torch.uint8).squeeze(-1)

    m, k = x.shape
    inter = int(w2_fp4.shape[2]) * 2
    w1_dq = _dequant(w1_fp4, _unswizzle_sf(w1_s))
    w2_dq = _dequant(w2_fp4, _unswizzle_sf(w2_s))
    out = torch.zeros((m, k), dtype=torch.float32, device=device)

    lim = (
        SWIGLUOAI_DEFAULT_LIMIT
        if (activation == SWIGLUOAI_UNINTERLEAVE and swiglu_limit is None)
        else swiglu_limit
    )
    alpha_val = (
        SWIGLUOAI_DEFAULT_ALPHA
        if (activation == SWIGLUOAI_UNINTERLEAVE and swiglu_alpha is None)
        else (1.0 if swiglu_alpha is None else float(swiglu_alpha))
    )
    beta_val = (
        SWIGLUOAI_DEFAULT_BETA
        if (activation == SWIGLUOAI_UNINTERLEAVE and swiglu_beta is None)
        else (0.0 if swiglu_beta is None else float(swiglu_beta))
    )

    for ti in range(m):
        for ki in range(topk_ids.shape[1]):
            eid = int(topk_ids[ti, ki].item())
            if eid < 0:
                continue
            a_fp4, a_sf = _quant_exact(x[ti].float(), float(a1_gs[eid].item()))
            a_dq = _dequant(a_fp4, a_sf)
            y1 = (w1_dq[eid] @ a_dq) * float(w1_alpha[eid].item())
            if activation == "relu2":
                r = torch.clamp(y1, min=0.0)
                act = (r * r).to(torch.bfloat16).float()
            else:
                if w13_layout == "w13":
                    up, gt = y1[:inter], y1[inter:]
                else:
                    gt, up = y1[:inter], y1[inter:]
                if lim is not None:
                    gt = gt.clamp(max=float(lim))
                    up = up.clamp(min=-float(lim), max=float(lim))
                if activation == SWIGLUOAI_UNINTERLEAVE:
                    act = (
                        (gt * torch.sigmoid(alpha_val * gt) * (up + beta_val))
                        .to(torch.bfloat16)
                        .float()
                    )
                else:
                    act = (torch.nn.functional.silu(gt) * up).to(torch.bfloat16).float()
            ifp4, isf = _quant_exact(act, float(a2_gs[eid].item()))
            i_dq = _dequant(ifp4, isf)
            out[ti] += (
                (w2_dq[eid] @ i_dq)
                * float(w2_alpha[eid].item())
                * float(topk_weights[ti, ki].item())
            )
    return out.to(torch.bfloat16)


def _base_moe_query(
    *, activation: str, w13_layout: str, csf_inline_scales: bool = False
):
    return MoeDecodeQuery(
        quant_mode="nvfp4",
        quant_modes=("nvfp4",),
        source_format="modelopt_nvfp4",
        activation=activation,
        io_dtype="bfloat16",
        num_experts=64,
        hidden_size=2048,
        intermediate_size=512,
        top_k=8,
        num_tokens=6,
        routed_rows=48,
        route_num_experts=64,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=7.0 if activation == SWIGLUOAI_UNINTERLEAVE else None,
        swiglu_alpha=1.702 if activation == SWIGLUOAI_UNINTERLEAVE else None,
        swiglu_beta=1.0 if activation == SWIGLUOAI_UNINTERLEAVE else None,
        w13_layout=w13_layout,
        weight_layouts=(w13_layout,),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe="nvfp4",
        controls=FrozenMapping({}),
        csf_inline_scales=csf_inline_scales,
        csf_inline_scales_versioned=csf_inline_scales,
    )


def test_nvfp4_decode_tc_supported_swigluoai_and_relu2_contracts() -> None:
    """CPU contract checks for silu, swigluoai_uninterleave, and relu2 support gates."""
    common = dict(k=2048, inter=512, m=4, top_k=8)

    # SwiGLUOAI defaults and custom parameters across both w13 and w31 layouts.
    for layout in ("w13", "w31"):
        assert nvfp4_decode_tc_supported(
            **common, activation=SWIGLUOAI_UNINTERLEAVE, w13_layout=layout
        )
        assert nvfp4_decode_tc_supported(
            **common,
            activation=SWIGLUOAI_UNINTERLEAVE,
            w13_layout=layout,
            swiglu_limit=5.5,
            swiglu_alpha=1.25,
            swiglu_beta=0.5,
        )
    # Explicit finite large limit on SwiGLUOAI must be preserved (not turned into default 7.0).
    assert nvfp4_decode_tc_supported(
        **common,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w31",
        swiglu_limit=1.0e30,
    )
    # SwiGLUOAI rejects post-SiLU clamping, non-boolean flags, and invalid alpha/beta/limit values.
    assert not nvfp4_decode_tc_supported(
        **common,
        activation=SWIGLUOAI_UNINTERLEAVE,
        swiglu_clamp_after_silu=True,
    )
    assert not nvfp4_decode_tc_supported(
        **common,
        activation="silu",
        swiglu_clamp_after_silu="False",
    )
    for bad in (
        {"swiglu_limit": 0.0},
        {"swiglu_limit": -2.0},
        {"swiglu_limit": float("nan")},
        {"swiglu_limit": float("inf")},
        {"swiglu_alpha": float("nan")},
        {"swiglu_alpha": True},
        {"swiglu_beta": float("inf")},
        {"swiglu_beta": False},
    ):
        assert not nvfp4_decode_tc_supported(
            **common, activation=SWIGLUOAI_UNINTERLEAVE, **bad
        )

    # Ungated ReLU2 accepts w13 and rejects w31 or gated SwiGLU parameters.
    assert nvfp4_decode_tc_supported(**common, activation="relu2", w13_layout="w13")
    assert nvfp4_decode_tc_supported(
        **common,
        activation="relu2",
        w13_layout="w13",
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
    )
    assert not nvfp4_decode_tc_supported(**common, activation="relu2", w13_layout="w31")
    assert not nvfp4_decode_tc_supported(**common, activation="relu2", swiglu_limit=7.0)
    assert not nvfp4_decode_tc_supported(
        **common, activation="relu2", swiglu_clamp_after_silu=True
    )
    assert not nvfp4_decode_tc_supported(
        **common, activation="relu2", swiglu_alpha=1.702
    )
    assert not nvfp4_decode_tc_supported(**common, activation="relu2", swiglu_beta=1.0)

    # SiLU regression and unsupported activations stay fail-closed.
    assert nvfp4_decode_tc_supported(
        **common, activation="silu", w13_layout="w31", swiglu_limit=7.0
    )
    assert nvfp4_decode_tc_supported(
        **common,
        activation="silu",
        swiglu_limit=7.0,
        swiglu_clamp_after_silu=True,
    )
    assert not nvfp4_decode_tc_supported(
        **common, activation="silu", swiglu_alpha=1.702
    )
    assert not nvfp4_decode_tc_supported(**common, activation="silu", swiglu_beta=1.0)
    for unsupported in ("situ", "geglu", "gelu"):
        assert not nvfp4_decode_tc_supported(**common, activation=unsupported)


def test_nvfp4_decode_tc_fc1_init_layout_and_csf_rows() -> None:
    """Verify Nvfp4DecodeTcFc1 geometry, SMEM sizing, and CSF layout rows per activation."""
    fc1_silu = Nvfp4DecodeTcFc1(
        2048,
        512,
        32,
        num_experts=8,
        activation="silu",
        w13_layout="w13",
        csf_inline_scales=True,
    )
    assert fc1_silu.is_gated is True
    assert fc1_silu.is_swigluoai is False
    assert fc1_silu.w13_rows == 1024
    assert fc1_silu.red_stride == 256
    assert fc1_silu.up_row_offset == 0
    assert fc1_silu.gt_row_offset == 512
    assert fc1_silu.csf13_rows == 1024

    fc1_oai = Nvfp4DecodeTcFc1(
        3072,
        1536,
        48,
        num_experts=16,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w31",
        csf_inline_scales=True,
    )
    assert fc1_oai.is_gated is True
    assert fc1_oai.is_swigluoai is True
    assert fc1_oai.w13_rows == 3072
    assert fc1_oai.up_row_offset == 1536
    assert fc1_oai.gt_row_offset == 0
    assert fc1_oai.has_limit is True
    assert fc1_oai.limit_val == SWIGLUOAI_DEFAULT_LIMIT
    assert fc1_oai.swiglu_alpha == SWIGLUOAI_DEFAULT_ALPHA
    assert fc1_oai.swiglu_beta == SWIGLUOAI_DEFAULT_BETA
    assert fc1_oai.csf13_rows == 3072

    fc1_oai_custom = Nvfp4DecodeTcFc1(
        512,
        256,
        16,
        num_experts=4,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w13",
        swiglu_limit=4.5,
        swiglu_alpha=1.25,
        swiglu_beta=0.75,
    )
    assert fc1_oai_custom.threads == 64  # scalar epilogue path (< 128)
    assert fc1_oai_custom.limit_val == 4.5
    assert fc1_oai_custom.swiglu_alpha == 1.25
    assert fc1_oai_custom.swiglu_beta == 0.75

    fc1_oai_unclamped = Nvfp4DecodeTcFc1(
        512,
        256,
        16,
        num_experts=4,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w31",
        swiglu_limit=1.0e30,
    )
    assert fc1_oai_unclamped.has_limit is True
    assert fc1_oai_unclamped.limit_val == 1.0e30
    with pytest.raises(TypeError, match="swiglu_clamp_after_silu must be a boolean"):
        Nvfp4DecodeTcFc1(
            512,
            256,
            16,
            num_experts=4,
            activation="silu",
            swiglu_clamp_after_silu="False",
        )

    fc1_relu2_small = Nvfp4DecodeTcFc1(
        256,
        256,
        16,
        num_experts=8,
        activation="relu2",
        w13_layout="w13",
        csf_inline_scales=True,
    )
    assert fc1_relu2_small.is_gated is False
    assert fc1_relu2_small.is_swigluoai is False
    assert fc1_relu2_small.threads == 32  # scalar epilogue path (< 128)
    assert fc1_relu2_small.w13_rows == 256
    assert fc1_relu2_small.up_row_offset == 0
    assert fc1_relu2_small.gt_row_offset == 0
    assert fc1_relu2_small.red_stride == 128
    assert fc1_relu2_small.csf13_rows == 256
    expected_csf = BlockStorageLayout(256, 256 // 16, 8, "nvfp4", group_records=True)
    assert fc1_relu2_small.csf13_code_bytes == expected_csf.code_bytes

    fc1_relu2_large = Nvfp4DecodeTcFc1(
        2048,
        512,
        48,
        num_experts=16,
        activation="relu2",
        w13_layout="w13",
        csf_inline_scales=True,
    )
    assert fc1_relu2_large.threads == 256  # half-warp parallel epilogue (>= 128)
    assert fc1_relu2_large.red_stride == 128
    assert fc1_relu2_large.w13_rows == 512
    assert fc1_relu2_large.csf13_rows == 512


def test_nvfp4_decode_tc_bundle_pickle_and_launch_validation() -> None:
    """Verify bundle metadata roundtrip, fail-closed mismatches, and compact relu2 buffers."""
    bundle_oai = _Nvfp4DecodeTcBundle(
        ("g", "qa", "fc1", "fc2"),
        max_m=4,
        top_k=2,
        k=256,
        inter=128,
        num_experts=4,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w31",
        swiglu_limit=5.0,
        swiglu_alpha=1.5,
        swiglu_beta=0.5,
    )
    restored = pickle.loads(pickle.dumps(bundle_oai))
    assert restored.activation == SWIGLUOAI_UNINTERLEAVE
    assert restored.swiglu_limit == 5.0
    assert restored.swiglu_alpha == 1.5
    assert restored.swiglu_beta == 0.5

    m, k, inter, top_k, num_experts = 2, 256, 128, 2, 4
    a = torch.zeros((m, k), dtype=torch.bfloat16)
    ids = torch.zeros((m, top_k), dtype=torch.int32)
    wts = torch.ones((m, top_k), dtype=torch.float32)
    w1_relu2 = torch.zeros((num_experts, inter, k // 2), dtype=torch.uint8)
    w1s_relu2 = torch.zeros((num_experts, inter, k // 16), dtype=torch.uint8)
    w2 = torch.zeros((num_experts, k, inter // 2), dtype=torch.uint8)
    w2s = torch.zeros((num_experts, k, inter // 16), dtype=torch.uint8)
    ones = torch.ones((num_experts,), dtype=torch.float32)
    scratch = torch.zeros(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k), dtype=torch.uint8
    )
    out = torch.zeros((m, k), dtype=torch.bfloat16)

    bundle_oai_w13 = _Nvfp4DecodeTcBundle(
        ("g", "qa", "fc1", "fc2"),
        max_m=4,
        top_k=2,
        k=256,
        inter=128,
        num_experts=4,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w13",
        swiglu_limit=5.0,
        swiglu_alpha=1.5,
        swiglu_beta=0.5,
    )
    # Compiled bundle mismatches must fail closed before reaching CUDA execution.
    with pytest.raises(ValueError, match="activation"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1_relu2,
            w1s_base=w1s_relu2,
            w2_base=w2,
            w2s_base=w2s,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            activation="relu2",
            w13_layout="w13",
            compiled=bundle_oai_w13,
        )

    w1_gated = torch.zeros((num_experts, 2 * inter, k // 2), dtype=torch.uint8)
    w1s_gated = torch.zeros((num_experts, 2 * inter, k // 16), dtype=torch.uint8)
    for bad_kwargs, match in (
        ({"swiglu_alpha": 1.702}, "swiglu_alpha"),
        ({"swiglu_beta": 1.0}, "swiglu_beta"),
        ({"swiglu_limit": 7.0}, "swiglu_limit"),
    ):
        kwargs = {
            "swiglu_limit": 5.0,
            "swiglu_alpha": 1.5,
            "swiglu_beta": 0.5,
        }
        kwargs.update(bad_kwargs)
        with pytest.raises(ValueError, match=match):
            launch_nvfp4_decode_tc(
                a=a,
                topk_ids=ids,
                topk_weights=wts,
                w1_base=w1_gated,
                w1s_base=w1s_gated,
                w2_base=w2,
                w2s_base=w2s,
                w1_alphas=ones,
                w2_alphas=ones,
                a1_gscale=ones,
                a2_gscale=ones,
                scratch=scratch,
                output=out,
                num_experts=num_experts,
                inter=inter,
                activation=SWIGLUOAI_UNINTERLEAVE,
                w13_layout="w31",
                compiled=bundle_oai,
                **kwargs,
            )

    # Compact ungated relu2 weight & expanded scale buffers pass buffer validation and
    # only stop at the CUDA device check (not buffer-size rejection).
    bundle_relu2 = _Nvfp4DecodeTcBundle(
        ("g", "qa", "fc1", "fc2"),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        activation="relu2",
        w13_layout="w13",
    )
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1_relu2,
            w1s_base=w1s_relu2,
            w2_base=w2,
            w2s_base=w2s,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            activation="relu2",
            w13_layout="w13",
            compiled=bundle_relu2,
        )

    # Undersized relu2 weight buffer still fails closed.
    w1_short = torch.zeros((num_experts, inter - 1, k // 2), dtype=torch.uint8)
    with pytest.raises(ValueError, match="w1_base"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1_short,
            w1s_base=w1s_relu2,
            w2_base=w2,
            w2s_base=w2s,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            activation="relu2",
            w13_layout="w13",
            compiled=bundle_relu2,
        )

    # Ungated relu2 inline CSF validates rows=inter (NOT 2*inter).
    csf_w1s_relu2 = _make_zero_exception_csf_storage(inter, k // 16, num_experts)
    csf_w2s = _make_zero_exception_csf_storage(k, inter // 16, num_experts)
    bundle_relu2_csf = _Nvfp4DecodeTcBundle(
        ("g", "qa", "fc1", "fc2"),
        max_m=m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        ids_dtype=torch.int32,
        weights_dtype=torch.float32,
        activation="relu2",
        w13_layout="w13",
        csf_inline_scales=True,
    )
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=ids,
            topk_weights=wts,
            w1_base=w1_relu2,
            w1s_base=csf_w1s_relu2,
            w2_base=w2,
            w2s_base=csf_w2s,
            w1_alphas=ones,
            w2_alphas=ones,
            a1_gscale=ones,
            a2_gscale=ones,
            scratch=scratch,
            output=out,
            num_experts=num_experts,
            inter=inter,
            activation="relu2",
            w13_layout="w13",
            csf_inline_scales=True,
            compiled=bundle_relu2_csf,
        )


def test_nvfp4_decode_tc_compile_spec_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock b12x_compile on CPU to verify compile keys and FC1 fake strides per activation."""
    recorded: list[tuple[str, int, tuple, object, int, int]] = []

    def fake_compile(kernel, *args, compile_spec=None):
        if (
            compile_spec is not None
            and compile_spec.kernel_id == "moe.nvfp4_decode_tc.fc1"
        ):
            # args[-3] = w13_expert_stride, args[-2] = sfb13_expert_stride
            recorded.append(
                (
                    compile_spec.kernel_id,
                    compile_spec.version,
                    compile_spec.hash_key,
                    kernel,
                    int(args[-3]),
                    int(args[-2]),
                )
            )
        return (compile_spec.kernel_id, compile_spec.version, compile_spec.hash_key)

    monkeypatch.setattr(tc_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(tc_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        tc_mod, "sm120_consumer_pdl_enabled", lambda dev, default=True: True
    )
    monkeypatch.setattr(torch.cuda, "device", lambda idx: nullcontext())
    monkeypatch.setattr(tc_mod, "_COMPILED_CACHE", {})

    b_silu = compile_nvfp4_decode_tc(
        m=4,
        k=512,
        inter=256,
        top_k=2,
        num_experts=8,
        activation="silu",
        device_ordinal=0,
    )
    b_oai_def = compile_nvfp4_decode_tc(
        m=4,
        k=512,
        inter=256,
        top_k=2,
        num_experts=8,
        activation=SWIGLUOAI_UNINTERLEAVE,
        device_ordinal=0,
    )
    b_oai_custom = compile_nvfp4_decode_tc(
        m=4,
        k=512,
        inter=256,
        top_k=2,
        num_experts=8,
        activation=SWIGLUOAI_UNINTERLEAVE,
        swiglu_alpha=1.25,
        swiglu_beta=0.5,
        swiglu_limit=5.0,
        device_ordinal=0,
    )
    b_relu2 = compile_nvfp4_decode_tc(
        m=4,
        k=512,
        inter=256,
        top_k=2,
        num_experts=8,
        activation="relu2",
        device_ordinal=0,
    )

    assert len(recorded) == 4
    assert all(ver == 4 for _, ver, _, _, _, _ in recorded)
    fc1_keys = [key for _, _, key, _, _, _ in recorded]
    assert len(set(fc1_keys)) == 4
    assert b_silu.activation == "silu"
    assert b_oai_def.activation == SWIGLUOAI_UNINTERLEAVE
    assert b_oai_def.swiglu_limit == SWIGLUOAI_DEFAULT_LIMIT
    assert b_oai_def.swiglu_alpha == SWIGLUOAI_DEFAULT_ALPHA
    assert b_oai_def.swiglu_beta == SWIGLUOAI_DEFAULT_BETA
    assert b_oai_custom.swiglu_alpha == 1.25
    assert b_oai_custom.swiglu_beta == 0.5
    assert b_relu2.activation == "relu2"

    # Gated FC1 fake strides use 2*inter; ungated relu2 uses inter.
    assert recorded[0][4] == 2 * 256 * (512 // 2)
    assert recorded[1][4] == 2 * 256 * (512 // 2)
    assert recorded[3][4] == 256 * (512 // 2)
    assert recorded[3][5] == 256 * (512 // 16)


def test_fused_moe_tuning_candidates_and_defaults_for_swigluoai_and_relu2() -> None:
    """Verify TUNING exposes nvfp4_decode_tc (expanded + inline CSF) for swigluoai & relu2."""
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")

    for activation, layout in (
        (SWIGLUOAI_UNINTERLEAVE, "w31"),
        ("relu2", "w13"),
    ):
        for csf in (False, True):
            q = _base_moe_query(
                activation=activation, w13_layout=layout, csf_inline_scales=csf
            )
            assert _nvfp4_decode_tc_query_supported(q, rtx) is True
            assert _nvfp4_decode_tc_query_supported(q, gb10) is True

            choices_rtx = {c for _, c in TUNING.choices(q, rtx)}
            tc_choices = {c for c in choices_rtx if c.nvfp4_decode_tc}
            assert len(tc_choices) == (6 if csf else 3)
            assert {c.csf_inline_scales for c in tc_choices} == (
                {False, True} if csf else {False}
            )
            for cfg in tc_choices:
                TUNING.validate_config(q, cfg, rtx)
                assert TUNING.lower(q, rtx, TUNING.config_payload(cfg)) == cfg
                if csf:
                    assert _csf_inline_eligible(q, cfg) is True

            choices_gb10 = {c for _, c in TUNING.choices(q, gb10)}
            tc_choices_gb10 = {c for c in choices_gb10 if c.nvfp4_decode_tc}
            assert len(tc_choices_gb10) == (6 if csf else 3)
            for cfg in tc_choices_gb10:
                TUNING.validate_config(q, cfg, gb10)

            # Both SM120 and SM121 keep non-silu nvfp4_decode_tc opt-in by default
            # until SM121 benchmarks land.
            cfg_gb10 = TUNING.default_config(q, gb10)
            assert cfg_gb10.nvfp4_decode_tc is False
            TUNING.validate_config(q, cfg_gb10, gb10)

            cfg_rtx = TUNING.default_config(q, rtx)
            assert cfg_rtx.nvfp4_decode_tc is False

    # Existing SM121 silu default remains nvfp4_decode_tc=True.
    q_silu = _base_moe_query(activation="silu", w13_layout="w13")
    cfg_silu_gb10 = TUNING.default_config(q_silu, gb10)
    assert cfg_silu_gb10.nvfp4_decode_tc is True
    assert cfg_silu_gb10.csf_inline_scales is False
    TUNING.validate_config(q_silu, cfg_silu_gb10, gb10)

    # Ineligible relu2 + w31 or relu2 + swiglu_limit stays rejected.
    q_relu2 = _base_moe_query(activation="relu2", w13_layout="w13")
    assert (
        _nvfp4_decode_tc_query_supported(replace(q_relu2, w13_layout="w31"), rtx)
        is False
    )
    assert (
        _nvfp4_decode_tc_query_supported(replace(q_relu2, swiglu_limit=7.0), rtx)
        is False
    )


def test_relu2_online_csf_plan_weights_boundaries_cpu() -> None:
    """Verify plan_weights scale_compression='csf' accept/reject boundaries for relu2."""
    geom = fused_moe.MoEGeometry(num_experts=8, hidden_size=512, intermediate_size=256)
    csf = fused_moe.WeightPlanConstraints(scale_compression="csf")

    accepted = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geom,
        constraints=csf,
    )
    assert accepted.scale_compression == "csf"

    accepted_mx = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="relu2", io_dtype=torch.bfloat16
        ),
        geometry=geom,
        constraints=csf,
    )
    assert accepted_mx.scale_compression == "csf"

    rejected_cases = [
        (
            fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            fused_moe.ActivationSpec(
                mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
            ),
        ),
        (
            fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            fused_moe.ActivationSpec(
                mode="a4",
                nonlinearity="relu2",
                io_dtype=torch.bfloat16,
                a16_max_tokens=16,
            ),
        ),
        (
            fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            fused_moe.ActivationSpec(
                mode="a8",
                nonlinearity="relu2",
                io_dtype=torch.bfloat16,
                a16_max_tokens=16,
            ),
        ),
        (
            fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            fused_moe.ActivationSpec(
                mode="a16", nonlinearity="relu2", io_dtype=torch.bfloat16
            ),
        ),
        (
            fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            fused_moe.ActivationSpec(
                mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
            ),
        ),
    ]
    for source, activation in rejected_cases:
        with pytest.raises(ValueError, match="ungated ReLU2 NVFP4 A4"):
            fused_moe.plan_weights(
                source=source,
                activation=activation,
                geometry=geom,
                constraints=csf,
            )

    unaligned_geom = fused_moe.MoEGeometry(
        num_experts=8, hidden_size=512, intermediate_size=192
    )
    with pytest.raises(ValueError, match="128-aligned"):
        fused_moe.plan_weights(
            source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            activation=fused_moe.ActivationSpec(
                mode="a8", nonlinearity="relu2", io_dtype=torch.bfloat16
            ),
            geometry=unaligned_geom,
            constraints=csf,
        )


def test_get_weight_views_respects_w13_normalized_and_swap_helper_cpu() -> None:
    """Verify pre-normalized CSF w1_fp4 is never flipped or re-flipped at runtime."""
    from b12x.moe.fused_moe._csf_preparation import _swap_w13_fp4_halves_inplace
    from b12x.moe.fused_moe._impl import (
        _get_activation_kernel_spec,
        _get_weight_views,
    )

    num_experts, n, k = 4, 128, 256
    w1_orig = (
        torch.arange(num_experts * (2 * n) * (k // 2), dtype=torch.int64)
        .remainder(251)
        .to(torch.uint8)
        .reshape(num_experts, 2 * n, k // 2)
    )
    w1_swapped = w1_orig.clone()
    _swap_w13_fp4_halves_inplace(w1_swapped, n=n)
    assert torch.equal(w1_swapped[:, :n], w1_orig[:, n:])
    assert torch.equal(w1_swapped[:, n:], w1_orig[:, :n])

    with pytest.raises(ValueError, match="contiguous"):
        _swap_w13_fp4_halves_inplace(w1_swapped.transpose(1, 2), n=n)
    with pytest.raises(ValueError, match=r"must be \[E, 2n, K bytes\]"):
        _swap_w13_fp4_halves_inplace(w1_swapped[:, :n, :].contiguous(), n=n)

    w2 = torch.zeros((num_experts, k, n // 2), dtype=torch.uint8)
    s1_a = (
        torch.arange(num_experts * (2 * n) * (k // 16), dtype=torch.int64)
        .remainder(240)
        .to(torch.uint8)
        .reshape(num_experts, 2 * n, k // 16)
    )
    s1_b = (s1_a ^ 0x55).contiguous()
    s2 = torch.zeros((num_experts, k, n // 16), dtype=torch.uint8)
    alpha1 = torch.ones((num_experts,), dtype=torch.float32)
    alpha2 = torch.ones((num_experts,), dtype=torch.float32)
    act_spec = _get_activation_kernel_spec(SWIGLUOAI_UNINTERLEAVE, quant_mode="nvfp4")

    w1_before = w1_swapped.clone()
    s1_a_before = s1_a.clone()
    s1_b_before = s1_b.clone()
    cache: dict = {}

    # Rebinding distinct expanded scale buffers must never flip w1_fp4 or scales.
    _get_weight_views(
        w1_swapped,
        s1_a,
        w2,
        s2,
        alpha1,
        alpha2,
        n,
        k,
        activation_spec=act_spec,
        quant_mode="nvfp4",
        w13_layout="w31",
        w13_normalized=True,
        cache=cache,
    )
    _get_weight_views(
        w1_swapped,
        s1_b,
        w2,
        s2,
        alpha1,
        alpha2,
        n,
        k,
        activation_spec=act_spec,
        quant_mode="nvfp4",
        w13_layout="w31",
        w13_normalized=True,
        cache=cache,
    )
    assert torch.equal(w1_swapped, w1_before)
    assert torch.equal(s1_a, s1_a_before)
    assert torch.equal(s1_b, s1_b_before)

    # Released meta scale template with inline CSF scale_views must also succeed
    # without touching w1_fp4 or dereferencing the meta scale tensor.
    meta_s1 = torch.empty_like(s1_a, device="meta")
    meta_s2 = torch.empty_like(s2, device="meta")
    inline_s1 = torch.zeros((64,), dtype=torch.uint8)
    inline_s2 = torch.zeros((64,), dtype=torch.uint8)
    wv_inline = _get_weight_views(
        w1_swapped,
        meta_s1,
        w2,
        meta_s2,
        alpha1,
        alpha2,
        n,
        k,
        activation_spec=act_spec,
        quant_mode="nvfp4",
        w13_layout="w31",
        w13_normalized=True,
        scale_views=(inline_s1, inline_s2),
        cache=cache,
    )
    assert torch.equal(w1_swapped, w1_before)
    assert wv_inline.w1_scale_storage is inline_s1
    assert wv_inline.w2_scale_storage is inline_s2


def test_nvfp4_decode_tc_direct_pool_plan_contract_swigluoai_and_relu2() -> None:
    """Verify prepared direct-pool planning supports swigluoai_uninterleave and relu2."""
    assert fused_moe.nvfp4_decode_tc_direct_pool_supported(
        k=2048,
        inter=512,
        m=4,
        top_k=8,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout="w31",
        swiglu_alpha=1.702,
        swiglu_beta=1.0,
        swiglu_limit=7.0,
    )
    assert fused_moe.nvfp4_decode_tc_direct_pool_supported(
        k=2048,
        inter=512,
        m=4,
        top_k=8,
        activation="relu2",
        w13_layout="w13",
    )

    plan_oai = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        Nvfp4DecodeTcDirectPoolInvocation(
            max_tokens=8,
            hidden_size=2048,
            intermediate_size=512,
            top_k=8,
            num_experts=64,
            activation=SWIGLUOAI_UNINTERLEAVE,
            w13_layout="w31",
            csf_inline_scales=True,
        )
    )
    assert plan_oai.query.activation == SWIGLUOAI_UNINTERLEAVE
    assert plan_oai.query.swiglu_limit == SWIGLUOAI_DEFAULT_LIMIT
    assert plan_oai.query.swiglu_alpha == SWIGLUOAI_DEFAULT_ALPHA
    assert plan_oai.query.swiglu_beta == SWIGLUOAI_DEFAULT_BETA
    assert len(plan_compile_jobs(plan_oai, {}, None)) == 1

    plan_relu2 = fused_moe.plan_nvfp4_decode_tc_direct_pool(
        Nvfp4DecodeTcDirectPoolInvocation(
            max_tokens=8,
            hidden_size=2048,
            intermediate_size=512,
            top_k=6,
            num_experts=64,
            activation="relu2",
            w13_layout="w13",
            csf_inline_scales=True,
        )
    )
    assert plan_relu2.query.activation == "relu2"
    assert plan_relu2.query.swiglu_limit is None
    assert plan_relu2.query.swiglu_alpha is None
    assert plan_relu2.query.swiglu_beta is None

    with pytest.raises(ValueError, match="swiglu_limit"):
        fused_moe.plan_nvfp4_decode_tc_direct_pool(
            Nvfp4DecodeTcDirectPoolInvocation(
                max_tokens=4,
                hidden_size=512,
                intermediate_size=256,
                top_k=2,
                num_experts=8,
                activation="relu2",
                swiglu_limit=7.0,
            )
        )
    with pytest.raises(ValueError, match="unsupported NVFP4 decode TC direct-pool"):
        fused_moe.plan_nvfp4_decode_tc_direct_pool(
            Nvfp4DecodeTcDirectPoolInvocation(
                max_tokens=4,
                hidden_size=512,
                intermediate_size=256,
                top_k=2,
                num_experts=8,
                activation="relu2",
                w13_layout="w31",
            )
        )


def test_csf_validation_cache_distinguishes_gated_and_relu2_rows() -> None:
    """Ensure CSF validation cache key includes w1_rows so gated and relu2 never collide."""
    t = torch.zeros(16, dtype=torch.uint8)
    snap = _CsfPlaneSnapshot(
        plane=object(), storage=t, data_ptr=t.data_ptr(), version=0
    )
    gated = _CsfValidationCacheEntry(
        first=snap,
        second=snap,
        k=512,
        n=256,
        num_experts=8,
        device=torch.device("cpu"),
        w1_rows=512,
    )
    ungated = _CsfValidationCacheEntry(
        first=snap,
        second=snap,
        k=512,
        n=256,
        num_experts=8,
        device=torch.device("cpu"),
        w1_rows=256,
    )
    assert gated.matches(gated) is True
    assert gated.matches(ungated) is False


@pytest.mark.parametrize(
    "k,inter,w13_layout,csf_inline,alpha,beta,limit",
    [
        # Scalar epilogue path (k=512 -> warps=2, threads=64 < 128)
        (512, 256, "w13", False, 1.702, 1.0, 7.0),
        (512, 256, "w31", True, 1.25, 0.5, 4.5),
        # Half-warp parallel epilogue path (k=2048 -> warps=8, threads=256 >= 128)
        (2048, 512, "w31", False, 1.702, 1.0, 7.0),
        (2048, 512, "w31", True, 1.702, 1.0, 7.0),
        # Explicit large limit (>= 1e30) must stay unclamped rather than clamping at default 7.0
        (2048, 512, "w31", False, 1.702, 1.0, 1.0e30),
    ],
)
def test_nvfp4_decode_tc_swigluoai_gpu_parity(
    k: int,
    inter: int,
    w13_layout: str,
    csf_inline: bool,
    alpha: float,
    beta: float,
    limit: float,
) -> None:
    """SM120 GPU parity for swigluoai_uninterleave across scalar/half-warp epilogues & CSF."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, top_k, num_experts = 6, 4, 16
    if not nvfp4_decode_tc_supported(
        k=k,
        inter=inter,
        m=m,
        top_k=top_k,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout=w13_layout,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        swiglu_limit=limit,
        csf_inline_scales=csf_inline,
    ):
        pytest.skip("SM120+ NVFP4 decode TC swigluoai not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = (
        _make_nvfp4_weights_for_activation(
            num_experts,
            k,
            inter,
            device,
            activation=SWIGLUOAI_UNINTERLEAVE,
            seed=201 + k + inter,
        )
    )
    if limit >= 1.0e30:
        # Boost FC1 gain so gate/up activations exceed 7.0 and prove unclamped execution.
        w1_alpha = torch.full_like(w1_alpha, 0.5)
    if csf_inline:
        w1_s = _inject_csf_exception_regimes(w1_s, 2 * inter, k // 16)
        w2_s = _inject_csf_exception_regimes(w2_s, k, inter // 16)
        # Keep 32..256 UE4M3 exception rows well inside normal BF16 & FP4 dynamic range
        # while preserving all >32-exception, same-row, multi-page, and tail CSF regimes.
        w1_alpha = w1_alpha * 0.25
        w2_alpha = w2_alpha * 0.25
        from b12x._lib.quant._csf_prepare import prepare_csf_payload
        from b12x.loader._csf_source import upload_csf_planes
        from .test_nvfp4_csf import compress_fixture

        w1s_arg = prepare_csf_payload(
            upload_csf_planes(
                compress_fixture(w1_s, 2 * inter, k // 16).planes, device
            ),
            destination=0,
            rotation=0,
        ).storage
        w2s_arg = prepare_csf_payload(
            upload_csf_planes(compress_fixture(w2_s, k, inter // 16).planes, device),
            destination=0,
            rotation=0,
        ).storage
    else:
        w1s_arg = w1_s
        w2s_arg = w2_s

    torch.manual_seed(301 + k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * (
        1.5 if limit >= 1.0e30 else 0.5
    )
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    scratch = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    launch_nvfp4_decode_tc(
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w1_fp4,
        w1s_base=w1s_arg,
        w2_base=w2_fp4,
        w2s_base=w2s_arg,
        w1_alphas=w1_alpha,
        w2_alphas=w2_alpha,
        a1_gscale=a1_gs,
        a2_gscale=a2_gs,
        scratch=scratch,
        output=out,
        num_experts=num_experts,
        inter=inter,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout=w13_layout,
        swiglu_limit=limit,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        fast_math=False,
        csf_inline_scales=csf_inline,
    )
    torch.cuda.synchronize(device)

    ref = _independent_nvfp4_moe_oracle_activation(
        x,
        topk_ids,
        topk_weights,
        w1_fp4,
        w1_s,
        w1_alpha,
        a1_gs,
        w2_fp4,
        w2_s,
        w2_alpha,
        a2_gs,
        activation=SWIGLUOAI_UNINTERLEAVE,
        w13_layout=w13_layout,
        swiglu_limit=limit,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
    )
    if csf_inline:
        out_exp = torch.empty_like(out)
        launch_nvfp4_decode_tc(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_base=w1_fp4,
            w1s_base=w1_s,
            w2_base=w2_fp4,
            w2s_base=w2_s,
            w1_alphas=w1_alpha,
            w2_alphas=w2_alpha,
            a1_gscale=a1_gs,
            a2_gscale=a2_gs,
            scratch=scratch,
            output=out_exp,
            num_experts=num_experts,
            inter=inter,
            activation=SWIGLUOAI_UNINTERLEAVE,
            w13_layout=w13_layout,
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
            fast_math=False,
            csf_inline_scales=False,
        )
        torch.cuda.synchronize(device)
        assert _cos(out, out_exp) >= 0.9999
        exp_max = float(out_exp.float().abs().max().item())
        assert float((out.float() - out_exp.float()).abs().max().item()) <= max(
            0.02 * exp_max, 0.02
        )
    assert torch.isfinite(out).all()
    assert _cos(out, ref) >= 0.9995
    max_abs = float((out.float() - ref.float()).abs().max().item())
    ref_rms = float(ref.float().pow(2).mean().sqrt().item())
    ref_max = float(ref.float().abs().max().item())
    assert max_abs <= max(0.08 * ref_rms, 0.02 * ref_max, 0.05)
    if limit >= 1.0e30:
        ref_clamped = _independent_nvfp4_moe_oracle_activation(
            x,
            topk_ids,
            topk_weights,
            w1_fp4,
            w1_s,
            w1_alpha,
            a1_gs,
            w2_fp4,
            w2_s,
            w2_alpha,
            a2_gs,
            activation=SWIGLUOAI_UNINTERLEAVE,
            w13_layout=w13_layout,
            swiglu_limit=SWIGLUOAI_DEFAULT_LIMIT,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
        )
        # Ensure test inputs genuinely cross the default clamp threshold of 7.0.
        assert float((ref.float() - ref_clamped.float()).abs().max().item()) > 0.25


@pytest.mark.parametrize(
    "k,inter,csf_inline",
    [
        # Scalar epilogue path (k=256 -> warps=1, threads=32; k=512 -> warps=2, threads=64)
        (256, 128, False),
        (512, 256, True),
        # Half-warp parallel epilogue path (k=1024 -> warps=4, threads=128; k=2048 -> threads=256)
        (1024, 256, False),
        (2048, 512, True),
    ],
)
def test_nvfp4_decode_tc_relu2_gpu_parity(
    k: int,
    inter: int,
    csf_inline: bool,
) -> None:
    """SM120 GPU parity for ungated relu2 across scalar/half-warp epilogues & compact CSF."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, top_k, num_experts = 6, 4, 16
    if not nvfp4_decode_tc_supported(
        k=k,
        inter=inter,
        m=m,
        top_k=top_k,
        activation="relu2",
        w13_layout="w13",
        csf_inline_scales=csf_inline,
    ):
        pytest.skip("SM120+ NVFP4 decode TC relu2 not supported for this geometry")

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = (
        _make_nvfp4_weights_for_activation(
            num_experts,
            k,
            inter,
            device,
            activation="relu2",
            seed=401 + k + inter,
        )
    )
    assert w1_fp4.shape == (num_experts, inter, k // 2)
    assert w1_s.shape == (num_experts, inter, k // 16)
    if csf_inline:
        w1_s = _inject_csf_exception_regimes(w1_s, inter, k // 16)
        w2_s = _inject_csf_exception_regimes(w2_s, k, inter // 16)
        # ReLU^2 squares the 32..256 UE4M3 exception scales; dampen alpha so values
        # stay cleanly inside FP4 E4M3_MAX=448 and BF16 dynamic range.
        w1_alpha = w1_alpha * 0.0625
        w2_alpha = w2_alpha * 0.0625
        from b12x._lib.quant._csf_prepare import prepare_csf_payload
        from b12x.loader._csf_source import upload_csf_planes
        from .test_nvfp4_csf import compress_fixture

        w1s_arg = prepare_csf_payload(
            upload_csf_planes(compress_fixture(w1_s, inter, k // 16).planes, device),
            destination=0,
            rotation=0,
        ).storage
        w2s_arg = prepare_csf_payload(
            upload_csf_planes(compress_fixture(w2_s, k, inter // 16).planes, device),
            destination=0,
            rotation=0,
        ).storage
    else:
        w1s_arg = w1_s
        w2s_arg = w2_s

    torch.manual_seed(501 + k)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    scratch = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )
    out = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    launch_nvfp4_decode_tc(
        a=x,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w1_base=w1_fp4,
        w1s_base=w1s_arg,
        w2_base=w2_fp4,
        w2s_base=w2s_arg,
        w1_alphas=w1_alpha,
        w2_alphas=w2_alpha,
        a1_gscale=a1_gs,
        a2_gscale=a2_gs,
        scratch=scratch,
        output=out,
        num_experts=num_experts,
        inter=inter,
        activation="relu2",
        w13_layout="w13",
        fast_math=False,
        csf_inline_scales=csf_inline,
    )
    torch.cuda.synchronize(device)

    ref = _independent_nvfp4_moe_oracle_activation(
        x,
        topk_ids,
        topk_weights,
        w1_fp4,
        w1_s,
        w1_alpha,
        a1_gs,
        w2_fp4,
        w2_s,
        w2_alpha,
        a2_gs,
        activation="relu2",
        w13_layout="w13",
    )
    if csf_inline:
        out_exp = torch.empty_like(out)
        launch_nvfp4_decode_tc(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_base=w1_fp4,
            w1s_base=w1_s,
            w2_base=w2_fp4,
            w2s_base=w2_s,
            w1_alphas=w1_alpha,
            w2_alphas=w2_alpha,
            a1_gscale=a1_gs,
            a2_gscale=a2_gs,
            scratch=scratch,
            output=out_exp,
            num_experts=num_experts,
            inter=inter,
            activation="relu2",
            w13_layout="w13",
            fast_math=False,
            csf_inline_scales=False,
        )
        torch.cuda.synchronize(device)
        assert _cos(out, out_exp) >= 0.9999
        exp_max = float(out_exp.float().abs().max().item())
        assert float((out.float() - out_exp.float()).abs().max().item()) <= max(
            0.02 * exp_max, 0.02
        )
    assert torch.isfinite(out).all()
    assert _cos(out, ref) >= 0.9995
    max_abs = float((out.float() - ref.float()).abs().max().item())
    ref_rms = float(ref.float().pow(2).mean().sqrt().item())
    ref_max = float(ref.float().abs().max().item())
    assert max_abs <= max(0.08 * ref_rms, 0.02 * ref_max, 0.05)


@pytest.mark.parametrize("activation", [SWIGLUOAI_UNINTERLEAVE, "relu2"])
@pytest.mark.parametrize("csf_inline", [False, True])
def test_fused_moe_nvfp4_decode_tc_swigluoai_and_relu2_e2e_and_graph_replay(
    activation: str,
    csf_inline: bool,
) -> None:
    """End-to-end fused_moe PreparationSession parity + CUDA graph replay for swigluoai & relu2."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, top_k, num_experts = 6, 2048, 512, 6, 16
    w13_layout = "w31" if activation == SWIGLUOAI_UNINTERLEAVE else "w13"
    w1_rows = moe_activation_w1_rows(activation, inter)

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = (
        _make_nvfp4_weights_for_activation(
            num_experts,
            k,
            inter,
            device,
            activation=activation,
            seed=701 + (10 if csf_inline else 0),
        )
    )
    if csf_inline:
        w1_s = _inject_csf_exception_regimes(w1_s, w1_rows, k // 16)
        w2_s = _inject_csf_exception_regimes(w2_s, k, inter // 16)
        # Keep 32..256 UE4M3 exception rows inside normal BF16 & FP4 dynamic range
        # while preserving all >32-exception, same-row, multi-page, and tail CSF regimes.
        alpha_scale = 0.0625 if activation == "relu2" else 0.25
        w1_alpha = w1_alpha * alpha_scale
        w2_alpha = w2_alpha * alpha_scale

    act_spec = fused_moe.ActivationSpec(
        mode="a4",
        nonlinearity=activation,
        io_dtype=torch.bfloat16,
        swiglu_limit=7.0 if activation == SWIGLUOAI_UNINTERLEAVE else None,
        swiglu_alpha=1.702 if activation == SWIGLUOAI_UNINTERLEAVE else None,
        swiglu_beta=1.0 if activation == SWIGLUOAI_UNINTERLEAVE else None,
    )
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout=w13_layout),
        activation=act_spec,
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=k, intermediate_size=inter
        ),
    )
    packed_ref = fused_moe.PackedWeights(
        w13=w1_fp4.clone(),
        w2=w2_fp4.clone(),
        w13_block_scales=w1_s.clone(),
        w2_block_scales=w2_s.clone(),
        w13_global_scales=w1_alpha.clone(),
        w2_global_scales=w2_alpha.clone(),
        input_scale=a1_gs.clone(),
        intermediate_scale=a2_gs.clone(),
        immutable_input_scales=True,
    )
    exp_ref = fused_moe.prepare_weights(plan=weight_plan, weights=packed_ref)

    if csf_inline:
        from .test_nvfp4_csf import compress_fixture

        scratch_s1 = torch.empty_like(w1_s)
        scratch_s2 = torch.empty_like(w2_s)
        compressed = fused_moe.Nvfp4CsfWeights(
            packed=fused_moe.PackedWeights(
                w13=w1_fp4.clone(),
                w2=w2_fp4.clone(),
                w13_block_scales=scratch_s1,
                w2_block_scales=scratch_s2,
                w13_global_scales=w1_alpha.clone(),
                w2_global_scales=w2_alpha.clone(),
                input_scale=a1_gs.clone(),
                intermediate_scale=a2_gs.clone(),
                immutable_input_scales=True,
            ),
            w13_scales=compress_fixture(w1_s, w1_rows, k // 16),
            w2_scales=compress_fixture(w2_s, k, inter // 16),
        )
        exp_tc = fused_moe.prepare_weights(plan=weight_plan, weights=compressed)
        # Poison expanded scale scratch BEFORE session.prepare() / Launch #1 so
        # any spurious in-place normalization or expanded-scale read is caught.
        scratch_s1.view(torch.uint8).fill_(0xFF)
        scratch_s2.view(torch.uint8).fill_(0xFF)
    else:
        exp_tc = fused_moe.prepare_weights(
            plan=weight_plan,
            weights=fused_moe.PackedWeights(
                w13=w1_fp4.clone(),
                w2=w2_fp4.clone(),
                w13_block_scales=w1_s.clone(),
                w2_block_scales=w2_s.clone(),
                w13_global_scales=w1_alpha.clone(),
                w2_global_scales=w2_alpha.clone(),
                input_scale=a1_gs.clone(),
                intermediate_scale=a2_gs.clone(),
                immutable_input_scales=True,
            ),
        )

    torch.manual_seed(801)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out_ref = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_tc = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    cfg_ref = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=False,
        csf_inline_scales=False,
    )
    cfg_tc = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=csf_inline,
    )

    @contextmanager
    def _prepare_one(experts, out_buf, cfg, name):
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(max_tokens=m, top_k=top_k),
            routing=fused_moe.RoutingSpec(
                apply_router_weight_on_input=False, deterministic_output=False
            ),
            invocation=FrozenMapping({"fast_math": False}),
        )

        def _prep(state):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch.scratch_specs()
            )
            b = state.bind(
                scratch=sc,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_buf,
                fast_math=False,
            )
            return PreparedCall(
                run=lambda: state.run(b), produce=lambda: None, owners=sc
            )

        req = plan.request(name=name, prepare_call=_prep)
        leaves = getattr(plan, "children", None) or (plan,)
        session = PreparationSession(device=device, autotune=False, compile_workers=2)
        result = session.prepare(
            (req,), selected_configs={leaf: cfg for leaf in leaves}
        )
        try:
            st = require_prepared(req.plan, "moe.decode")
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in st.scratch.scratch_specs()
            )
            b = fused_moe.bind(
                req.plan,
                scratch=sc,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_buf,
                fast_math=False,
            )
            yield b, st
        finally:
            torch.cuda.synchronize(device)
            result.close()
            session.close()

    with (
        _prepare_one(exp_ref, out_ref, cfg_ref, "ref") as (b_ref, st_ref),
        _prepare_one(exp_tc, out_tc, cfg_tc, "tc") as (b_tc, st_tc),
    ):
        assert st_ref.config.nvfp4_decode_tc is False
        assert st_tc.config.nvfp4_decode_tc is True
        assert st_tc.config.csf_inline_scales is csf_inline
        fused_moe.run(binding=b_ref)
        fused_moe.run(binding=b_tc)
        torch.cuda.synchronize(device)
        if csf_inline:
            # Scratch must remain poisoned (never mutated by w31 normalization).
            assert bool((scratch_s1.view(torch.uint8) == 0xFF).all())
            assert bool((scratch_s2.view(torch.uint8) == 0xFF).all())
        assert torch.isfinite(out_tc).all()
        assert _cos(out_tc, out_ref) >= 0.999
        ref_rms = float(out_ref.float().pow(2).mean().sqrt().item())
        ref_max = float(out_ref.float().abs().max().item())
        assert float((out_tc.float() - out_ref.float()).abs().max().item()) <= max(
            0.08 * ref_rms, 0.02 * ref_max, 0.05
        )

        # CUDA Graph capture + replay with mutated input under kernel_resolution_guard.
        g = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("nvfp4_decode_tc_acts graph capture+replay"):
            with torch.cuda.graph(g):
                fused_moe.run(binding=b_tc)
            torch.cuda.synchronize(device)
            x.copy_(torch.randn_like(x) * 0.25)
            g.replay()
        fused_moe.run(binding=b_ref)
        torch.cuda.synchronize(device)
        assert _cos(out_tc, out_ref) >= 0.999
        ref_rms_2 = float(out_ref.float().pow(2).mean().sqrt().item())
        ref_max_2 = float(out_ref.float().abs().max().item())
        assert float((out_tc.float() - out_ref.float()).abs().max().item()) <= max(
            0.08 * ref_rms_2, 0.02 * ref_max_2, 0.05
        )
        del g


@pytest.mark.parametrize("activation", [SWIGLUOAI_UNINTERLEAVE, "relu2"])
@pytest.mark.parametrize("csf_inline", [False, True])
def test_nvfp4_decode_tc_direct_pool_swigluoai_and_relu2_gpu_parity(
    activation: str,
    csf_inline: bool,
) -> None:
    """Verify prepared direct-pool + non-identity slot-map execution (expanded & inline CSF)."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, top_k, num_experts = 4, 1024, 256, 4, 12
    w13_layout = "w31" if activation == SWIGLUOAI_UNINTERLEAVE else "w13"
    w1_rows = moe_activation_w1_rows(activation, inter)
    alpha = 1.5 if activation == SWIGLUOAI_UNINTERLEAVE else None
    beta = 0.5 if activation == SWIGLUOAI_UNINTERLEAVE else None
    limit = 5.5 if activation == SWIGLUOAI_UNINTERLEAVE else None

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = (
        _make_nvfp4_weights_for_activation(
            num_experts, k, inter, device, activation=activation, seed=911
        )
    )
    w1s_csf = None
    w2s_csf = None
    if csf_inline:
        w1_s = _inject_csf_exception_regimes(w1_s, w1_rows, k // 16)
        w2_s = _inject_csf_exception_regimes(w2_s, k, inter // 16)
        alpha_scale = 0.0625 if activation == "relu2" else 0.25
        w1_alpha = w1_alpha * alpha_scale
        w2_alpha = w2_alpha * alpha_scale
        from b12x._lib.quant._csf_prepare import prepare_csf_payload
        from b12x.loader._csf_source import upload_csf_planes
        from .test_nvfp4_csf import compress_fixture

        w1s_csf = prepare_csf_payload(
            upload_csf_planes(compress_fixture(w1_s, w1_rows, k // 16).planes, device),
            destination=0,
            rotation=0,
        ).storage
        w2s_csf = prepare_csf_payload(
            upload_csf_planes(compress_fixture(w2_s, k, inter // 16).planes, device),
            destination=0,
            rotation=0,
        ).storage

    def _align256(n: int) -> int:
        return (n + 255) & ~255

    w1_bytes = w1_rows * (k // 2)
    w2_bytes = k * (inter // 2)
    w1s_bytes = w1_rows * (k // 16)
    w2s_bytes = k * (inter // 16)
    off_w1 = 0
    off_w2 = _align256(off_w1 + w1_bytes)
    off_w1s = 0 if csf_inline else _align256(off_w2 + w2_bytes)
    off_w2s = 0 if csf_inline else _align256(off_w1s + w1s_bytes)
    slab_bytes = _align256((off_w2 + w2_bytes) if csf_inline else (off_w2s + w2s_bytes))

    num_slots = num_experts
    device_pool = torch.zeros((num_slots, slab_bytes), dtype=torch.uint8, device=device)
    perm = torch.arange(num_experts - 1, -1, -1, dtype=torch.int32, device=device)
    for eid in range(num_experts):
        slot = int(perm[eid].item())
        device_pool[slot, off_w1 : off_w1 + w1_bytes].copy_(w1_fp4[eid].reshape(-1))
        device_pool[slot, off_w2 : off_w2 + w2_bytes].copy_(w2_fp4[eid].reshape(-1))
        if not csf_inline:
            device_pool[slot, off_w1s : off_w1s + w1s_bytes].copy_(
                w1_s[eid].view(torch.uint8).reshape(-1)
            )
            device_pool[slot, off_w2s : off_w2s + w2s_bytes].copy_(
                w2_s[eid].view(torch.uint8).reshape(-1)
            )

    active_count = torch.tensor([num_experts], dtype=torch.int32, device=device)
    active_expert_ids = torch.arange(num_experts, dtype=torch.int32, device=device)
    gather_src_slots = perm.clone()

    torch.manual_seed(912)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_ids[0, 0] = 0
    topk_ids[0, 1] = 1
    topk_ids[0, 2] = 2
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    invocation = Nvfp4DecodeTcDirectPoolInvocation(
        max_tokens=m,
        hidden_size=k,
        intermediate_size=inter,
        top_k=top_k,
        num_experts=num_experts,
        activation=activation,
        w13_layout=w13_layout,
        swiglu_limit=limit,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        fast_math=False,
        csf_inline_scales=csf_inline,
    )
    dp_plan = fused_moe.plan_nvfp4_decode_tc_direct_pool(invocation, device=device)
    out_dp = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_op = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    scratch = torch.empty(
        nvfp4_decode_tc_scratch_nbytes(m, k, inter, top_k),
        dtype=torch.uint8,
        device=device,
    )

    session = PreparationSession(device=device, autotune=False, compile_workers=2)
    result = session.prepare(
        (
            dp_plan.request(
                name="dp-acts",
                prepare_call=lambda st: PreparedCall(
                    run=lambda: st.run(
                        a=x,
                        local_ids=topk_ids,
                        local_weights=topk_weights,
                        device_pool=device_pool,
                        active_count=active_count,
                        active_expert_ids=active_expert_ids,
                        gather_src_slots=gather_src_slots,
                        a1_gscale=a1_gs,
                        w1_alphas=w1_alpha,
                        a2_gscale=a2_gs,
                        w2_alphas=w2_alpha,
                        scratch=scratch,
                        output=out_dp,
                        slab_bytes=slab_bytes,
                        off_w1=off_w1,
                        off_w2=off_w2,
                        off_w1s=off_w1s,
                        off_w2s=off_w2s,
                        w1s_csf=w1s_csf,
                        w2s_csf=w2s_csf,
                    ),
                    produce=lambda: None,
                    owners=(),
                ),
            ),
        )
    )
    try:
        fused_moe.run_nvfp4_decode_tc_direct_pool(
            dp_plan,
            a=x,
            local_ids=topk_ids,
            local_weights=topk_weights,
            device_pool=device_pool,
            active_count=active_count,
            active_expert_ids=active_expert_ids,
            gather_src_slots=gather_src_slots,
            a1_gscale=a1_gs,
            w1_alphas=w1_alpha,
            a2_gscale=a2_gs,
            w2_alphas=w2_alpha,
            scratch=scratch,
            output=out_dp,
            slab_bytes=slab_bytes,
            off_w1=off_w1,
            off_w2=off_w2,
            off_w1s=off_w1s,
            off_w2s=off_w2s,
            w1s_csf=w1s_csf,
            w2s_csf=w2s_csf,
        )
        torch.ops.b12x.nvfp4_decode_tc_direct_pool(
            x,
            topk_ids,
            topk_weights,
            device_pool,
            active_count,
            active_expert_ids,
            gather_src_slots,
            a1_gs,
            w1_alpha,
            a2_gs,
            w2_alpha,
            scratch,
            out_op,
            num_experts,
            inter,
            slab_bytes,
            off_w1,
            off_w2,
            off_w1s,
            off_w2s,
            w13_layout,
            1.0e30 if limit is None else float(limit),
            False,
            False,
            w1s_csf,
            w2s_csf,
            False,
            activation,
            alpha,
            beta,
        )
        torch.cuda.synchronize(device)

        ref = _independent_nvfp4_moe_oracle_activation(
            x,
            topk_ids,
            topk_weights,
            w1_fp4,
            w1_s,
            w1_alpha,
            a1_gs,
            w2_fp4,
            w2_s,
            w2_alpha,
            a2_gs,
            activation=activation,
            w13_layout=w13_layout,
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
        )
        ref_rms = float(ref.float().pow(2).mean().sqrt().item())
        ref_max = float(ref.float().abs().max().item())
        for cand in (out_dp, out_op):
            assert torch.isfinite(cand).all()
            assert _cos(cand, ref) >= 0.9995
            assert float((cand.float() - ref.float()).abs().max().item()) <= max(
                0.08 * ref_rms, 0.02 * ref_max, 0.05
            )

        # CUDA Graph capture + replay for prepared direct-pool path under guard.
        g = torch.cuda.CUDAGraph()
        with kernel_resolution_guard("nvfp4_decode_tc_direct_pool_acts graph"):
            with torch.cuda.graph(g):
                fused_moe.run_nvfp4_decode_tc_direct_pool(
                    dp_plan,
                    a=x,
                    local_ids=topk_ids,
                    local_weights=topk_weights,
                    device_pool=device_pool,
                    active_count=active_count,
                    active_expert_ids=active_expert_ids,
                    gather_src_slots=gather_src_slots,
                    a1_gscale=a1_gs,
                    w1_alphas=w1_alpha,
                    a2_gscale=a2_gs,
                    w2_alphas=w2_alpha,
                    scratch=scratch,
                    output=out_dp,
                    slab_bytes=slab_bytes,
                    off_w1=off_w1,
                    off_w2=off_w2,
                    off_w1s=off_w1s,
                    off_w2s=off_w2s,
                    w1s_csf=w1s_csf,
                    w2s_csf=w2s_csf,
                    csf_scales_validated=csf_inline,
                )
            torch.cuda.synchronize(device)
            x.copy_(torch.randn_like(x) * 0.25)
            g.replay()
        torch.cuda.synchronize(device)
        ref2 = _independent_nvfp4_moe_oracle_activation(
            x,
            topk_ids,
            topk_weights,
            w1_fp4,
            w1_s,
            w1_alpha,
            a1_gs,
            w2_fp4,
            w2_s,
            w2_alpha,
            a2_gs,
            activation=activation,
            w13_layout=w13_layout,
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
        )
        ref2_rms = float(ref2.float().pow(2).mean().sqrt().item())
        ref2_max = float(ref2.float().abs().max().item())
        assert torch.isfinite(out_dp).all()
        assert _cos(out_dp, ref2) >= 0.9995
        assert float((out_dp.float() - ref2.float()).abs().max().item()) <= max(
            0.08 * ref2_rms, 0.02 * ref2_max, 0.05
        )
        del g
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


@pytest.mark.parametrize("activation", [SWIGLUOAI_UNINTERLEAVE, "relu2"])
def test_fused_moe_state_bind_csf_inline_reads_experts_activation_cpu(
    activation: str,
) -> None:
    """Regression guard: _FusedMoeState.bind reads binding.experts.activation (TPMoEFP4Binding has no .activation)."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from b12x.moe.fused_moe import _impl as impl_mod
    from b12x.moe.fused_moe import _preparation as prep_mod

    k, n, weight_e = 512, 256, 4
    w1_rows = moe_activation_w1_rows(activation, n)
    decoder = SimpleNamespace(
        first=SimpleNamespace(scales=SimpleNamespace(rows=w1_rows, columns=k // 16)),
        second=SimpleNamespace(scales=SimpleNamespace(rows=k, columns=n // 16)),
        packed_route_geometry=None,
    )
    experts_impl = SimpleNamespace(
        nvfp4_csf=decoder,
        activation=activation,
        plan=SimpleNamespace(csf_inline_scales=True),
        can_share_input=lambda input_scales_static=True: True,
    )
    experts_handle = SimpleNamespace(
        _impl=experts_impl,
        plan=SimpleNamespace(activation=SimpleNamespace(a4_prefill=None)),
    )
    a_t = torch.zeros((2, k), dtype=torch.bfloat16)
    ids_t = torch.zeros((2, 2), dtype=torch.int32)
    wts_t = torch.ones((2, 2), dtype=torch.float32)

    real_binding = impl_mod.TPMoEFP4Binding(
        a=a_t,
        experts=experts_impl,
        topk_weights=wts_t,
        topk_ids=ids_t,
        implementation="micro",
        state_E=weight_e,
        weight_E=weight_e,
        max_rows=4,
        k=k,
        n=n,
        num_topk=2,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        quant_mode="nvfp4",
    )
    assert not hasattr(real_binding, "activation")

    caps = SimpleNamespace(
        route_num_experts=0,
        max_tokens=4,
        w4a16_fast_math=False,
        output_layout="token",
    )
    fake_scratch = SimpleNamespace(caps=caps, bind=lambda **kw: real_binding)
    fake_state = SimpleNamespace(
        experts=experts_handle,
        execution_experts=None,
        scratch=fake_scratch,
        config=SimpleNamespace(
            nvfp4_decode_tc=True,
            csf_inline_scales=True,
            nvfp4_share_input=False,
        ),
        trellismx_smallm_tokens=None,
        trellismx_smallm_plan=None,
        w4a16_launches=None,
        compact_launches=None,
        nvfp4_decode_tc_launches=None,
        csf_inline_validation_cache={},
        _precision_choice=lambda choice: False,
    )

    seen_activations: list[str] = []

    def _fake_validate(
        cache, w1s, w2s, *, k, n, num_experts, device, activation="silu"
    ):
        del cache, w1s, w2s, k, n, num_experts, device
        seen_activations.append(activation)
        return True

    with (
        patch.object(
            prep_mod, "_validate_or_reuse_csf_inline_planes", side_effect=_fake_validate
        ),
        patch.object(prep_mod, "_quant_mode", return_value="nvfp4"),
    ):
        out_binding = prep_mod._FusedMoeState.bind(
            fake_state,
            a=a_t,
            topk_weights=wts_t,
            topk_ids=ids_t,
            scratch=(),
        )
    assert seen_activations == [activation]
    assert out_binding.csf_inline_scales_validated is True


def test_csf_inline_plane_validation_accepts_relu2_and_preparation_passes_activation_cpu() -> (
    None
):
    """Regression: _validate_or_reuse_csf_inline_planes uses ungated relu2 rows and every _preparation callsite passes activation."""
    import ast
    import inspect
    from unittest.mock import patch

    import b12x.moe.fused_moe._preparation as prep_mod
    from b12x.moe.fused_moe._preparation import _validate_or_reuse_csf_inline_planes

    tree = ast.parse(inspect.getsource(prep_mod))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_validate_or_reuse_csf_inline_planes"
    ]
    assert len(calls) >= 2
    for call in calls:
        assert any(kw.arg == "activation" for kw in call.keywords), (
            f"_validate_or_reuse_csf_inline_planes call at line {call.lineno} missing activation="
        )

    seen_rows: list[tuple[str, int]] = []

    def _fake_validate(
        plane, *, rows, columns, num_experts, device, name, check_header=True
    ):
        seen_rows.append((name, int(rows)))
        return plane.storage

    class _DummyPlane:
        def __init__(self, rows: int) -> None:
            self.rows = rows
            self.storage = torch.zeros((16,), dtype=torch.uint8)

    cache: list = []
    with (
        patch(
            "b12x.moe._shared.kernels.nvfp4_decode_tc._is_cuda_stream_capturing",
            return_value=False,
        ),
        patch(
            "b12x.moe._shared.kernels.nvfp4_decode_tc.validate_nvfp4_decode_tc_csf_plane",
            side_effect=_fake_validate,
        ),
    ):
        ok = _validate_or_reuse_csf_inline_planes(
            cache,
            _DummyPlane(256),
            _DummyPlane(512),
            k=512,
            n=256,
            num_experts=4,
            device=torch.device("cpu"),
            activation="relu2",
        )
    assert ok is True
    assert seen_rows == [("w1s_base", 256), ("w2s_base", 512)]


@pytest.mark.parametrize("csf_inline", [False, True])
def test_swigluoai_nvfp4_csf_w13_normalization_and_scale_rebind_gpu_parity(
    csf_inline: bool,
) -> None:
    """Verify swigluoai_uninterleave NVFP4 CSF on expanded Launch #1, inline pre-prepare poison, and rebind."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    from b12x.moe.fused_moe import _binding_ops as binding_ops
    from .test_nvfp4_csf import compress_fixture

    m, k, inter, top_k, num_experts = 4, 1024, 256, 4, 8
    w1_rows = moe_activation_w1_rows(SWIGLUOAI_UNINTERLEAVE, inter)
    alpha, beta, limit = 1.5, 0.5, 5.5

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = (
        _make_nvfp4_weights_for_activation(
            num_experts,
            k,
            inter,
            device,
            activation=SWIGLUOAI_UNINTERLEAVE,
            seed=931 + int(csf_inline),
        )
    )
    weight_plan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w31"),
        activation=fused_moe.ActivationSpec(
            mode="a4",
            nonlinearity=SWIGLUOAI_UNINTERLEAVE,
            io_dtype=torch.bfloat16,
            swiglu_limit=limit,
            swiglu_alpha=alpha,
            swiglu_beta=beta,
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=k, intermediate_size=inter
        ),
    )
    exp_ref = fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4.clone(),
            w2=w2_fp4.clone(),
            w13_block_scales=w1_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=w1_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
            input_scale=a1_gs.clone(),
            intermediate_scale=a2_gs.clone(),
            immutable_input_scales=True,
        ),
    )
    scratch_s1 = torch.empty_like(w1_s)
    scratch_s2 = torch.empty_like(w2_s)
    exp_csf = fused_moe.prepare_weights(
        plan=weight_plan,
        weights=fused_moe.Nvfp4CsfWeights(
            packed=fused_moe.PackedWeights(
                w13=w1_fp4.clone(),
                w2=w2_fp4.clone(),
                w13_block_scales=scratch_s1,
                w2_block_scales=scratch_s2,
                w13_global_scales=w1_alpha.clone(),
                w2_global_scales=w2_alpha.clone(),
                input_scale=a1_gs.clone(),
                intermediate_scale=a2_gs.clone(),
                immutable_input_scales=True,
            ),
            w13_scales=compress_fixture(w1_s, w1_rows, k // 16),
            w2_scales=compress_fixture(w2_s, k, inter // 16),
        ),
    )
    assert exp_csf._impl.w13_normalized is True
    w1_fp4_prepared = exp_csf._impl.w1_fp4.clone()
    active_shape = exp_csf._impl.nvfp4_csf.active.shape
    active_dtype = exp_csf._impl.nvfp4_csf.active.dtype
    if csf_inline:
        scratch_s1.view(torch.uint8).fill_(0xFF)
        scratch_s2.view(torch.uint8).fill_(0xFF)

    torch.manual_seed(935)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out_ref = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_csf = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    cfg_ref = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=False,
        csf_inline_scales=False,
    )
    cfg_csf = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=csf_inline,
    )

    @contextmanager
    def _prepare_one(experts, out_buf, cfg, name):
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(max_tokens=m, top_k=top_k),
            routing=fused_moe.RoutingSpec(
                apply_router_weight_on_input=False, deterministic_output=False
            ),
            invocation=FrozenMapping({"fast_math": False}),
        )

        def _prep(state):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch.scratch_specs()
            )
            b = state.bind(
                scratch=sc,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_buf,
                fast_math=False,
            )
            return PreparedCall(
                run=lambda: state.run(b), produce=lambda: None, owners=sc
            )

        req = plan.request(name=name, prepare_call=_prep)
        leaves = getattr(plan, "children", None) or (plan,)
        session = PreparationSession(device=device, autotune=False, compile_workers=2)
        result = session.prepare(
            (req,), selected_configs={leaf: cfg for leaf in leaves}
        )
        try:
            st = require_prepared(req.plan, "moe.decode")
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in st.scratch.scratch_specs()
            )
            b = fused_moe.bind(
                req.plan,
                scratch=sc,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_buf,
                fast_math=False,
            )
            yield req.plan, b, st
        finally:
            torch.cuda.synchronize(device)
            result.close()
            session.close()

    def _assert_matches(actual: torch.Tensor, expected: torch.Tensor) -> None:
        assert torch.isfinite(actual).all()
        assert _cos(actual, expected) >= 0.999
        ref_rms = float(expected.float().pow(2).mean().sqrt().item())
        ref_max = float(expected.float().abs().max().item())
        assert float((actual.float() - expected.float()).abs().max().item()) <= max(
            0.08 * ref_rms, 0.02 * ref_max, 0.05
        )

    with (
        _prepare_one(exp_ref, out_ref, cfg_ref, "ref") as (_, b_ref, _),
        _prepare_one(exp_csf, out_csf, cfg_csf, "csf") as (plan_csf, b_csf, _),
    ):
        # Launch #1: proves expanded CSF does not double-rotate scales and inline CSF
        # does not touch poisoned scratch_s1/scratch_s2.
        fused_moe.run(binding=b_ref)
        fused_moe.run(binding=b_csf)
        torch.cuda.synchronize(device)
        _assert_matches(out_csf, out_ref)
        assert torch.equal(exp_csf._impl.w1_fp4, w1_fp4_prepared)
        if csf_inline:
            assert bool((scratch_s1.view(torch.uint8) == 0xFF).all())
            assert bool((scratch_s2.view(torch.uint8) == 0xFF).all())

        # Release scale templates -> meta tensors, then invoke prepared_moe_out twice
        # with distinct freshly allocated scale buffers to prove w1_fp4 is never flipped again.
        fused_moe.release_scale_templates(exp_csf, plan_csf)
        assert exp_csf._impl.w1_blockscale.is_meta
        compiler_scratch = b_csf.compiler_scratch
        for _ in range(2):
            out_rebound = torch.empty((m, k), dtype=torch.bfloat16, device=device)
            if csf_inline:
                scale_storage = []
            else:
                rebound_s1 = torch.full_like(w1_s.view(torch.uint8), 0x7F)
                rebound_s2 = torch.full_like(w2_s.view(torch.uint8), 0x7F)
                rebound_active = torch.zeros(
                    active_shape, dtype=active_dtype, device=device
                )
                scale_storage = [rebound_s1, rebound_s2, rebound_active]
            binding_ops.prepared_moe_out(
                x,
                topk_weights,
                topk_ids,
                out_rebound,
                compiler_scratch,
                [],
                scale_storage,
                plan_csf.handle,
                b_csf.input_scales_static,
                False,
                None,
                None,
                None,
                None,
                False,
                None,
            )
            torch.cuda.synchronize(device)
            _assert_matches(out_rebound, out_ref)
            assert torch.equal(exp_csf._impl.w1_fp4, w1_fp4_prepared)


@pytest.mark.parametrize("csf_inline", [False, True])
def test_nvfp4_decode_tc_relu2_online_csf_gpu_parity(csf_inline: bool) -> None:
    """Verify relu2 online scale_compression='csf' prepare_weights + execution parity."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    m, k, inter, top_k, num_experts = 4, 1024, 256, 4, 8

    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = (
        _make_nvfp4_weights_for_activation(
            num_experts,
            k,
            inter,
            device,
            activation="relu2",
            seed=941 + int(csf_inline),
        )
    )
    geom = fused_moe.MoEGeometry(
        num_experts=num_experts, hidden_size=k, intermediate_size=inter
    )
    source = fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13")
    act = fused_moe.ActivationSpec(
        mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16
    )
    native_plan = fused_moe.plan_weights(source=source, activation=act, geometry=geom)
    csf_plan = fused_moe.plan_weights(
        source=source,
        activation=act,
        geometry=geom,
        constraints=fused_moe.WeightPlanConstraints(scale_compression="csf"),
    )

    exp_ref = fused_moe.prepare_weights(
        plan=native_plan,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4.clone(),
            w2=w2_fp4.clone(),
            w13_block_scales=w1_s.clone(),
            w2_block_scales=w2_s.clone(),
            w13_global_scales=w1_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
            input_scale=a1_gs.clone(),
            intermediate_scale=a2_gs.clone(),
            immutable_input_scales=True,
        ),
    )
    native_s1 = w1_s.clone()
    native_s2 = w2_s.clone()
    scratch_s1 = torch.empty_like(w1_s)
    scratch_s2 = torch.empty_like(w2_s)
    exp_online = fused_moe.prepare_weights(
        plan=csf_plan,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4.clone(),
            w2=w2_fp4.clone(),
            w13_block_scales=native_s1,
            w2_block_scales=native_s2,
            w13_global_scales=w1_alpha.clone(),
            w2_global_scales=w2_alpha.clone(),
            input_scale=a1_gs.clone(),
            intermediate_scale=a2_gs.clone(),
            immutable_input_scales=True,
        ),
        scale_scratch=(scratch_s1, scratch_s2),
    )
    assert exp_online.plan.scale_compression == "csf"
    assert exp_online._impl.w1_blockscale.data_ptr() == scratch_s1.data_ptr()
    assert exp_online._impl.w2_blockscale.data_ptr() == scratch_s2.data_ptr()
    owned = {
        native_s1.untyped_storage().data_ptr(),
        native_s2.untyped_storage().data_ptr(),
    }
    assert not any(
        isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() in owned
        for t in vars(exp_online._impl).values()
    )
    if csf_inline:
        scratch_s1.view(torch.uint8).fill_(0xFF)
        scratch_s2.view(torch.uint8).fill_(0xFF)

    torch.manual_seed(945)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
    topk_ids = torch.randint(
        0, num_experts, (m, top_k), dtype=torch.int32, device=device
    )
    topk_weights = torch.softmax(
        torch.randn((m, top_k), dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    out_ref = torch.empty((m, k), dtype=torch.bfloat16, device=device)
    out_online = torch.empty((m, k), dtype=torch.bfloat16, device=device)

    cfg_ref = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=False,
        csf_inline_scales=False,
    )
    cfg_online = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=None,
        dynamic_route_mode=None,
        nvfp4_decode_tc=True,
        csf_inline_scales=csf_inline,
    )

    @contextmanager
    def _prepare_one(experts, out_buf, cfg, name):
        plan = fused_moe.plan_execution(
            experts=experts,
            capacity=fused_moe.ExecutionCapacity(max_tokens=m, top_k=top_k),
            routing=fused_moe.RoutingSpec(
                apply_router_weight_on_input=False, deterministic_output=False
            ),
            invocation=FrozenMapping({"fast_math": False}),
        )

        def _prep(state):
            sc = tuple(
                torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
                for spec in state.scratch.scratch_specs()
            )
            b = state.bind(
                scratch=sc,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_buf,
                fast_math=False,
            )
            return PreparedCall(
                run=lambda: state.run(b), produce=lambda: None, owners=sc
            )

        req = plan.request(name=name, prepare_call=_prep)
        leaves = getattr(plan, "children", None) or (plan,)
        session = PreparationSession(device=device, autotune=False, compile_workers=2)
        result = session.prepare(
            (req,), selected_configs={leaf: cfg for leaf in leaves}
        )
        try:
            st = require_prepared(req.plan, "moe.decode")
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in st.scratch.scratch_specs()
            )
            b = fused_moe.bind(
                req.plan,
                scratch=sc,
                a=x,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=out_buf,
                fast_math=False,
            )
            yield b, st
        finally:
            torch.cuda.synchronize(device)
            result.close()
            session.close()

    with (
        _prepare_one(exp_ref, out_ref, cfg_ref, "ref") as (b_ref, _),
        _prepare_one(exp_online, out_online, cfg_online, "online") as (b_online, _),
    ):
        fused_moe.run(binding=b_ref)
        fused_moe.run(binding=b_online)
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_online).all()
        assert _cos(out_online, out_ref) >= 0.999
        ref_rms = float(out_ref.float().pow(2).mean().sqrt().item())
        ref_max = float(out_ref.float().abs().max().item())
        assert float((out_online.float() - out_ref.float()).abs().max().item()) <= max(
            0.08 * ref_rms, 0.02 * ref_max, 0.05
        )
        if csf_inline:
            assert bool((scratch_s1.view(torch.uint8) == 0xFF).all())
            assert bool((scratch_s2.view(torch.uint8) == 0xFF).all())
