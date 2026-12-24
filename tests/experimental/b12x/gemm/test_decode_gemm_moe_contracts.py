"""CPU contract tests for b12x decode GEMM, WO projection, KV RoPE, and compact MoE optimizations."""

from __future__ import annotations

import inspect
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DeviceIdentity, FrozenMapping

RTX = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


@pytest.mark.parametrize(
    "device,rows,out_features,source_contiguous,use_tc_gemv,expected_tile_n",
    [
        # SM120 contiguous: M<=28 any N; M=29..48 N<=5120 (tile_n=32 for 512<=N<=2560, else 16).
        (RTX, 28, 5128, True, True, 16),
        (RTX, 28, 2560, True, True, 32),
        (RTX, 29, 2560, True, True, 32),
        (RTX, 29, 2568, True, True, 16),
        (RTX, 32, 2560, True, True, 32),
        (RTX, 32, 2568, True, True, 16),
        (RTX, 33, 1024, True, True, 32),
        (RTX, 33, 1032, True, True, 32),
        (RTX, 48, 1024, True, True, 32),
        (RTX, 48, 1032, True, True, 32),
        (RTX, 48, 5128, True, False, None),
        (RTX, 49, 1024, True, False, None),
        # SM120 strided remains capped at M<=32.
        (RTX, 32, 5128, False, True, 16),
        (RTX, 32, 2560, False, True, 32),
        (RTX, 33, 5128, False, False, None),
        (RTX, 33, 1024, False, False, None),
        (RTX, 64, 5128, False, False, None),
        # SM121 (GB10): M<=28 any N; M=29..32 quantized below wide K%3072==0 / N>=12288,K>=4096; M<=32 strided; tile_n=16.
        (GB10, 28, 5128, True, True, 16),
        (GB10, 28, 2560, True, True, 16),
        (GB10, 29, 1024, True, False, None),
        (GB10, 29, 2560, True, False, None),
        (GB10, 32, 2560, True, False, None),
        (GB10, 29, 12288, True, True, 16),
        (GB10, 32, 12288, True, True, 16),
        (GB10, 33, 2560, True, False, None),
        (GB10, 48, 1024, True, False, None),
        (GB10, 32, 2560, False, True, 16),
        (GB10, 33, 2560, False, False, None),
    ],
)
def test_mxfp8_tc_gemv_default_limits_decode_width_and_strided_rows(
    device, rows, out_features, source_contiguous, use_tc_gemv, expected_tile_n
):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=rows,
        out_features=out_features,
        in_features=5120,
        padded_in_features=5120,
        source_contiguous=source_contiguous,
        autotune_effort="off",
    )
    config = TUNING.default_config(query, device)
    assert config.mode == ("a16" if use_tc_gemv else "quantized")
    assert (config.a16_backend == "tc_gemv") is use_tc_gemv
    assert config.tile_n == expected_tile_n
    TUNING.validate_config(query, config, device)
    choices = TUNING.choices(query, device)
    assert any(c == config for _, c in choices)


@pytest.mark.parametrize("device", [RTX, GB10])
@pytest.mark.parametrize("out_features", [64, 256, 504, 512, 1024, 2560, 2568, 5120])
def test_mxfp8_tc_gemv_choices_off_effort_and_sm121_tile_n(device, out_features):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    for rows in (16, 17, 24, 28, 29, 32, 48):
        for in_features in (1024, 2048, 5120):
            query = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=rows,
                out_features=out_features,
                in_features=in_features,
                padded_in_features=in_features,
                source_contiguous=True,
                autotune_effort="off",
            )
            default = TUNING.default_config(query, device)
            choices = TUNING.choices(query, device)
            assert choices
            assert any(cfg == default for _, cfg in choices)
            gb10_tc_ext = (
                device == GB10
                and 29 <= rows <= 32
                and out_features >= 2048
                and in_features >= 1536
            )
            if device == GB10 and rows >= 29 and not gb10_tc_ext:
                assert default.mode == "quantized"
            elif default.a16_backend == "tc_gemv":
                want_n32 = (
                    device == RTX
                    and rows >= 17
                    and in_features >= 2048
                    and 512 <= out_features <= 2560
                )
                assert default.tile_n == (32 if want_n32 else 16)


@pytest.mark.parametrize("sm_count", [170, 188])
@pytest.mark.parametrize("expected_m", [2048, 4096, 8192])
def test_high_sm_mxfp8_bk64_prefill_shapes_and_plan_guard(sm_count, expected_m):
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
        _use_high_sm_mxfp8_bk64_prefill,
        _validate_mxfp8_bk64_plan,
    )
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING

    device = DeviceIdentity("nvidia", (12, 0), sm_count, f"SM120-{sm_count}")
    # (5120, 8192) also exercises the k>=8192 exclusion guard in _select_default_dense_gemm_plan.
    for n, k in ((5120, 8192), (2048, 5120)):
        assert _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, sm_count)
        plan = _select_default_dense_gemm_plan(
            expected_m, n, k, sm_count, is_mxfp8=True, expected_m=expected_m
        )
        tile_k = _select_mxfp8_tile_k(expected_m, n, k, expected_m, sm_count)
        assert plan.mma_tiler_mn == (128, 128)
        assert tile_k == 64
        _validate_mxfp8_bk64_plan(tile_k, plan.mma_tiler_mn, plan.swap_ab)
        query = DenseGemmQuery(
            recipe="mxfp8",
            entry_point="gemm.blockscaled.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=expected_m,
            in_features=k,
            out_features=n,
            expected_m=expected_m,
            sm_count=sm_count,
            autotune_effort="off",
        )
        default = DENSE_TUNING.default_config(query, device)
        assert (default.tile_m, default.tile_n, default.tile_k) == (128, 128, 64)
        assert any(cfg == default for _, cfg in DENSE_TUNING.choices(query, device))

        # Low-SM (GB10, 48 SMs) stays excluded from the high-SM predicate and
        # selects BK64 on these shapes through _use_low_sm_mxfp8_large_prefill_bk64.
        assert not _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, GB10.sm_count)
        assert _select_mxfp8_tile_k(expected_m, n, k, expected_m, GB10.sm_count) == 64

    # (1792, 5120) uses (128, 128) / BK64 at expected_m >= 4096 and retains (128, 64) / BK128 below.
    want_1792_bk64 = expected_m >= 4096
    assert (
        _use_high_sm_mxfp8_bk64_prefill(expected_m, 1792, 5120, sm_count)
        is want_1792_bk64
    )
    plan_1792 = _select_default_dense_gemm_plan(
        expected_m, 1792, 5120, sm_count, is_mxfp8=True, expected_m=expected_m
    )
    assert plan_1792.mma_tiler_mn == ((128, 128) if want_1792_bk64 else (128, 64))
    assert _select_mxfp8_tile_k(expected_m, 1792, 5120, expected_m, sm_count) == (
        64 if want_1792_bk64 else 128
    )


@pytest.mark.parametrize("expected_m", [4096, 8192])
@pytest.mark.parametrize("n,k", [(3792, 4608), (3280, 4608), (4096, 4608)])
def test_low_sm_mxfp8_large_prefill_bk64_avoids_cliff(expected_m, n, k):
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
        _use_low_sm_mxfp8_large_prefill_bk64,
        _validate_mxfp8_bk64_plan,
    )
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING

    assert _use_low_sm_mxfp8_large_prefill_bk64(expected_m, n, k, GB10.sm_count)
    plan = _select_default_dense_gemm_plan(
        expected_m, n, k, GB10.sm_count, is_mxfp8=True, expected_m=expected_m
    )
    tile_k = _select_mxfp8_tile_k(expected_m, n, k, expected_m, GB10.sm_count)
    assert plan.mma_tiler_mn == (128, 128)
    assert tile_k == 64
    _validate_mxfp8_bk64_plan(tile_k, plan.mma_tiler_mn, plan.swap_ab)
    query = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.blockscaled.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=expected_m,
        in_features=k,
        out_features=n,
        expected_m=expected_m,
        sm_count=GB10.sm_count,
        autotune_effort="off",
    )
    default = DENSE_TUNING.default_config(query, GB10)
    assert (default.tile_m, default.tile_n, default.tile_k) == (128, 256, 64)
    assert default.preserve_raster is True
    assert any(cfg == default for _, cfg in DENSE_TUNING.choices(query, GB10))
    # Short-K (4608, 1536) and narrow-N (264, 4608) stay outside the BK64 rule.
    assert not _use_low_sm_mxfp8_large_prefill_bk64(
        expected_m, 4608, 1536, GB10.sm_count
    )
    assert not _use_low_sm_mxfp8_large_prefill_bk64(
        expected_m, 264, 4608, GB10.sm_count
    )


# ---------------------------------------------------------------------------
# 1. wo_projection persistent split-K flags & zero-memset execution
# ---------------------------------------------------------------------------


def test_wo_a16_splitk_flags_live_in_caller_scratch_and_zero_per_launch(monkeypatch):
    from b12x._lib.scratch_layout import align_up
    from b12x.gemm._shared.wo_mxfp8 import WOProjectionScratchCaps
    from b12x.gemm.wo_projection._preparation import (
        _A16WOScratchState,
        _PreparedWO,
        plan as wo_plan,
    )
    from b12x.gemm.wo_projection._tc_gemv import (
        wo_a16_tc_gemv_flags_bytes,
        wo_a16_tc_gemv_scratch_bytes,
        wo_a16_tc_gemv_splitk_bytes,
        wo_a16_tc_gemv_tmp_bytes,
    )
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig

    caps = WOProjectionScratchCaps(
        device="cpu",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    # Scratch holds tmp + split-K partials + 256B-aligned completion flags.
    assert wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=2) == 128 * 4
    assert wo_a16_tc_gemv_flags_bytes(2, 1024, split_k=1) == 0
    assert wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, split_k=2) == (
        wo_a16_tc_gemv_tmp_bytes(8, 2, 1024)
        + wo_a16_tc_gemv_splitk_bytes(8, 2, 1024, 2)
        + align_up(wo_a16_tc_gemv_flags_bytes(2, 1024, 2), 256)
    )

    declaration = wo_plan(
        caps,
        invocation=dict(
            operation="inv_rope",
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            positions_dtype="int64",
            cos_sin_dtype="float32",
        ),
    )
    dev = SimpleNamespace(ordinal=0, identity=RTX)
    cfg_sk2 = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    mem_sk2 = declaration._memory_requirements(cfg_sk2, dev)
    assert mem_sk2.persistent == ()
    assert mem_sk2.scratch[0].nbytes == wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, 2)

    cfg_sk1 = replace(cfg_sk2, wo_a_split_k=1)
    mem_sk1 = declaration._memory_requirements(cfg_sk1, dev)
    assert mem_sk1.persistent == ()
    assert mem_sk1.scratch[0].nbytes == wo_a16_tc_gemv_scratch_bytes(8, 2, 1024, 1)

    # _A16WOScratchState slices splitk_flags from caller scratch into binding.tmp_q.
    scratch_state = _A16WOScratchState(caps, cfg_sk2)
    storage = torch.full(
        (mem_sk2.scratch[0].nbytes,), 0xFF, dtype=torch.uint8, device="cpu"
    )
    tmp, splitk_scratch, splitk_flags, _ = scratch_state._slice_scratch(
        storage, 8, None
    )
    assert splitk_scratch is not None
    assert splitk_flags is not None
    assert splitk_flags.dtype == torch.uint32
    assert splitk_flags.numel() == 128
    assert splitk_flags.data_ptr() >= splitk_scratch.data_ptr() + splitk_scratch.nbytes

    # _PreparedWO.run and run_inv_rope zero binding.tmp_q on the active stream.
    zeroed = []
    captured = {}

    def fake_zero_u32_async(tensor, stream=None):
        zeroed.append((tensor, stream))

    monkeypatch.setattr("b12x._lib.utils.device.zero_u32_async", fake_zero_u32_async)

    def fake_wo_a(*args):
        captured["wo_a"] = args

    def fake_wo_b(*args):
        captured["wo_b"] = args

    prepared = _PreparedWO(
        _scratch_state=None,
        query=declaration.query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=fake_wo_a,
        a16_wo_b=fake_wo_b,
        a16_split_k=2,
    )
    dummy_out = torch.empty((8, 5120, 1), dtype=torch.bfloat16)
    dummy_weights = SimpleNamespace(
        wo_a=SimpleNamespace(values="wa", scale_mma="sa"),
        wo_b=SimpleNamespace(values="wb", scale_mma="sb"),
    )
    binding = SimpleNamespace(
        o="o",
        source_tgd="src",
        positions="pos",
        cos_sin_cache="cs",
        weights=dummy_weights,
        tmp=tmp,
        x_q=splitk_scratch,
        tmp_q=splitk_flags,
        output=dummy_out,
        return_3d=False,
    )
    prepared.run_inv_rope(binding, stream=1234)
    assert captured["wo_a"][7] is splitk_flags
    assert zeroed[-1] == (splitk_flags, 1234)
    prepared.run(binding, stream=5678)
    assert captured["wo_a"][7] is splitk_flags
    assert zeroed[-1] == (splitk_flags, 5678)


def test_all_tc_gemv_families_drop_process_global_flag_caches():
    from b12x.gemm.bf16_gemv import _preparation as bf16_prep, _tensor_core as bf16_tc
    from b12x.gemm.bf16_gemv._tuning import GemvConfig, GemvQuery
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv, _nvfp4_tc_gemv
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    assert not hasattr(bf16_tc, "_TC_SPLITK_BUFFERS")
    assert not hasattr(bf16_tc, "tc_splitk_buffers")
    assert not hasattr(_mxfp8_tc_gemv, "_FLAGS_CACHE")
    assert not hasattr(_mxfp8_tc_gemv, "cached_mxfp8_tc_gemv_flags")
    assert not hasattr(_nvfp4_tc_gemv, "_FLAGS_CACHE")
    assert not hasattr(_nvfp4_tc_gemv, "cached_nvfp4_tc_gemv_flags")
    assert not hasattr(wo_tc, "_WOA_FLAGS_CACHE")
    assert not hasattr(wo_tc, "cached_wo_a16_tc_gemv_flags")

    # bf16_gemv split-K declares scratch memory (not persistent memory).
    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=16,
        in_features=2048,
        out_features=128,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="bfloat16",
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=None,
    )
    decl = bf16_prep.plan(query)
    dev = SimpleNamespace(ordinal=0, identity=RTX)
    cfg = GemvConfig(backend="tc", split_k=4)
    mem = decl._memory_requirements(cfg, dev)
    assert mem.persistent == ()
    assert len(mem.scratch) == 1
    assert mem.scratch[0].name == "bf16_gemv.tc_splitk"
    assert mem.scratch[0].nbytes == bf16_tc.tc_splitk_workspace_bytes(16, 128, 4)


# ---------------------------------------------------------------------------
# 2. K % 64 == 0 (K=576 shared.down & K=160) active-K warp math & dequant
# ---------------------------------------------------------------------------


def test_mxfp8_tc_gemv_k576_uses_9_active_chunks_and_3_balanced_warps():
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        MXFP8MultiRowTCGemvKernel,
        effective_mxfp8_tc_gemv_warps,
        mxfp8_tc_gemv_active_k,
    )
    from b12x.gemm.blockscaled._preparation import _workspace_bytes
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING as BLOCKSCALED_TUNING,
        mxfp8_a16_dequant,
        mxfp8_a16_tc_gemv_splits,
    )

    assert mxfp8_tc_gemv_active_k(576, 640) == 576
    assert mxfp8_tc_gemv_active_k(160, 256) == 192
    assert mxfp8_tc_gemv_active_k(5120, 5120) == 5120

    # 9 chunks with mma_warps=4 uses 3 balanced warps instead of dropping to 2 warps on 10 padded chunks.
    assert effective_mxfp8_tc_gemv_warps(576, 1, 4) == 3
    assert effective_mxfp8_tc_gemv_warps(576, 3, 4) == 3
    assert effective_mxfp8_tc_gemv_warps(192, 1, 4) == 3

    kern = MXFP8MultiRowTCGemvKernel(
        n=5120,
        in_features=576,
        padded_k=640,
        max_m_tiles=1,
        split_k=1,
        warps=4,
    )
    assert kern.k == 640  # physical row stride preserved for K128 TMA weights
    assert kern.active_k == 576
    assert kern.chunks_per_split == 9
    assert kern.warps == 3
    assert kern.chunks_per_warp == 3

    # Default config for shared.down [5120, 576] (padded to 640) at M=8 uses tc_gemv cleanly.
    q_m8 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=576,
        padded_in_features=640,
        out_features=5120,
        output_mode="provided",
        workspace_form="provided",
    )
    default_m8 = BLOCKSCALED_TUNING.default_config(q_m8, RTX)
    assert default_m8.mode == "a16"
    assert default_m8.a16_backend == "tc_gemv"
    assert default_m8.split_k == 1
    BLOCKSCALED_TUNING.validate_config(q_m8, default_m8, RTX)

    # Small-N K=576 exposes split_k=3 cleanly (9 chunks divisible by 3).
    q_small_n = replace(q_m8, out_features=512)
    assert 3 in mxfp8_a16_tc_gemv_splits(q_small_n)
    cfg_sk3 = replace(default_m8, split_k=3, mma_warps=4)
    BLOCKSCALED_TUNING.validate_config(q_small_n, cfg_sk3, RTX)

    # At M=128 (C=16 verify), shared.down [5120, 576] unlocks mxfp8_a16_dequant without padding waste.
    q_m128 = replace(q_m8, num_tokens=128)
    cfg_a16 = BlockscaledConfig(
        mode="a16", tile_m=16, tile_n=64, tile_k=64, split_k=1, mma_warps=4
    )
    assert mxfp8_a16_dequant(q_m128, cfg_a16) is True
    assert _workspace_bytes(q_m128, cfg_a16, RTX) == 5120 * 576 * 2


# ---------------------------------------------------------------------------
# 3. bf16_gemv router split_k selection & dense GEMM evict_first=(False,)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "out_features,expected_min_ctas",
    [(384, 96), (128, 96), (32, 32)],
)
def test_bf16_gemv_router_defaults_use_split_k_on_sm120(
    out_features, expected_min_ctas
):
    from b12x.gemm.bf16_gemv._tuning import GemvQuery, TUNING as BF16_TUNING

    q = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=8,
        in_features=5120,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype="float32",
    )
    cfg = BF16_TUNING.default_config(q, RTX)
    assert cfg.backend == "tc"
    assert cfg.split_k > 1
    n_blocks = (out_features + 15) // 16
    assert n_blocks * cfg.split_k >= expected_min_ctas
    BF16_TUNING.validate_config(q, cfg, RTX)
    choices = {c for _, c in BF16_TUNING.choices(q, RTX)}
    assert cfg in choices


def test_dense_gemm_ready_small_mxfp8_disables_evict_first():
    from b12x.gemm._tuning import DenseGemmQuery, TUNING as DENSE_TUNING, knob_values

    for effort in ("default", "audit"):
        q = DenseGemmQuery(
            recipe="mxfp8",
            entry_point="gemm.mm",
            weight_storage="native",
            output_dtype="bfloat16",
            batch=1,
            max_rows=8,
            in_features=1280,
            out_features=8192,
            output_mode="provided",
            alpha_mode="unit",
            rhs_prefetch_ready=True,
            expected_m=8,
            autotune_effort=effort,
        )
        assert knob_values(q)["evict_first"] == (False,)
        assert all(not cfg.evict_first for _, cfg in DENSE_TUNING.choices(q, RTX))


# ---------------------------------------------------------------------------
# 4. MoE compact W4A8 inline CSF default, token cutover, & expert_id < 0 gating
# ---------------------------------------------------------------------------


def test_compact_w4a8_defaults_enable_inline_csf_and_bound_micro_tokens():
    from b12x.moe.fused_moe._impl import (
        _COMPACT_W4A8_MAX_TOKENS,
        _COMPACT_W4A8_MAX_TOKENS_SM121,
    )
    from b12x.moe.fused_moe._tuning import TUNING as MOE_TUNING
    from tests.experimental.b12x.moe.test_compact_w4a8_backend_race import _query

    assert 8 <= _COMPACT_W4A8_MAX_TOKENS <= 64
    assert _COMPACT_W4A8_MAX_TOKENS_SM121 == 64

    # SM120: micro through _COMPACT_W4A8_MAX_TOKENS, dynamic M16 above the
    # threshold; inline CSF enabled by default.
    sm120_tokens = (
        1,
        4,
        7,
        8,
        14,
        16,
        _COMPACT_W4A8_MAX_TOKENS,
        _COMPACT_W4A8_MAX_TOKENS + 1,
        64,
        128,
    )
    for tokens in sm120_tokens:
        cfg = MOE_TUNING.default_config(_query(tokens), RTX)
        if tokens <= _COMPACT_W4A8_MAX_TOKENS:
            assert cfg.backend == "micro"
        else:
            assert cfg.backend == "dynamic"
            assert cfg.dynamic_tile_m == 16
            assert cfg.dynamic_route_mode == "grouped"
        assert cfg.csf_inline_scales is True

    # High-density prefill amortizes expansion (routed_rows > 16 * 384).
    cfg_prefill = MOE_TUNING.default_config(_query(2048), RTX)
    assert cfg_prefill.backend == "dynamic"
    assert cfg_prefill.csf_inline_scales is False

    # SM121 (GB10 Spark): coalesced micro through _COMPACT_W4A8_MAX_TOKENS_SM121,
    # dynamic M16 above the threshold; inline CSF enabled by default.
    for tokens in (1, 4, 7, 8, 16, 24, 32, 64, 65):
        cfg = MOE_TUNING.default_config(_query(tokens), GB10)
        expected = "micro" if tokens <= _COMPACT_W4A8_MAX_TOKENS_SM121 else "dynamic"
        assert cfg.backend == expected
        assert cfg.csf_inline_scales is True
        if expected == "micro":
            assert cfg.max_active_clusters == (
                48
                if tokens == 1
                else (
                    24
                    if tokens <= 8
                    else (12 if tokens < 12 else (16 if tokens <= 48 else 24))
                )
            )
            assert cfg.micro_fc1_tile_n == 64
        else:
            assert cfg.dynamic_tile_m == 16
            assert cfg.dynamic_route_mode == "grouped"
    assert 12 in {
        cfg.max_active_clusters
        for _, cfg in MOE_TUNING.eligible_plan(_query(16), GB10).candidates
        if cfg.backend == "micro"
    }


def test_w4a8_compact_kernels_gate_negative_expert_ids_cleanly():
    from b12x.moe._shared.kernels.w4a8_compact_activation import (
        W4A8CompactMicroActivationKernel,
    )
    from b12x.moe._shared.kernels.w4a8_compact_projection import (
        W4A8CompactMicroProjectionActivationKernel,
        W4A8CompactMicroProjectionKernel,
    )
    from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel

    # Projection and activation kernels skip _run_task / activate_tile when expert < 0.
    proj_src = inspect.getsource(W4A8CompactMicroProjectionKernel.kernel)
    fused_src = inspect.getsource(
        W4A8CompactMicroProjectionActivationKernel.fused_kernel
    )
    act_src = inspect.getsource(W4A8CompactMicroActivationKernel.kernel)
    assert "expert >= Int32(0) and expert < Int32(alpha.shape[0])" in proj_src
    assert "expert >= Int32(0) and expert < Int32(alpha.shape[0])" in fused_src
    assert "expert >= Int64(0) and expert < Int64(self.num_experts)" in act_src

    # Phase 2 direct-routes kernel instantiates cleanly and has CTA-uniform skip for invalid pairs.
    phase2 = W4A8MaterializedPhase2Kernel(
        source_tile_m=1,
        deterministic_output=True,
        direct_routes=True,
        fused_topk=6,
        n64_repacked=True,
        n64_tail=True,
    )
    assert phase2.direct_routes and phase2.fused_topk == 6 and phase2.fused_groups == 2
    phase2_src = inspect.getsource(W4A8MaterializedPhase2Kernel.kernel)
    assert "if valid0 or valid1:" in phase2_src


def test_wo_quant_chunks_64():
    from b12x.gemm._shared.wo_mxfp8 import _wo_quant_chunks_per_program

    assert _wo_quant_chunks_per_program(4096, maximum=64) == 64
    assert _wo_quant_chunks_per_program(5120, maximum=64) == 32
    assert _wo_quant_chunks_per_program(512, maximum=64) == 16
    with pytest.raises(ValueError, match="chunk limit"):
        _wo_quant_chunks_per_program(5120, maximum=128)


def test_sm121_mxfp8_mma_warps_8_and_compact_search_candidates():
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    qkv_a_m6 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=6,
        in_features=5120,
        padded_in_features=5120,
        out_features=2112,
        activation_mode="auto",
    )
    default_m6 = TUNING.default_config(qkv_a_m6, GB10)
    assert default_m6.a16_backend == "tc_gemv"
    # K=5120, split_k=2 -> chunks_per_split=40 (% 16 != 0), so SM121 selects
    # mma_warps=4 (even chunks_per_warp=10) to stay on paired 256-bit v8 loads.
    assert default_m6.mma_warps == 4

    q_k4096 = replace(qkv_a_m6, in_features=4096, padded_in_features=4096)
    default_k4096 = TUNING.default_config(q_k4096, GB10)
    assert default_k4096.a16_backend == "tc_gemv"
    assert default_k4096.mma_warps == 8

    # On SM121, default effort prunes TMA A16 and quantized DenseGemm on cold-L2
    # decode shapes (1024 <= N < 16384, M <= 16, K >= 1280), while audit effort
    # keeps TMA A16 K256 reachable.
    cands_m6 = [cfg for _, cfg in TUNING.eligible_plan(qkv_a_m6, GB10).candidates]
    assert all(cfg.mode == "a16" and cfg.a16_backend == "tc_gemv" for cfg in cands_m6)
    cands_m6_audit = [
        cfg
        for _, cfg in TUNING.eligible_plan(
            replace(qkv_a_m6, autotune_effort="audit"), GB10
        ).candidates
    ]
    assert any(
        cfg.mode == "a16"
        and cfg.a16_backend == "auto"
        and cfg.tile_m == 16
        and cfg.tile_n == 64
        for cfg in cands_m6_audit
    )

    engram_m16 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=16,
        in_features=1536,
        padded_in_features=1536,
        out_features=25600,
        activation_mode="auto",
    )
    cands_engram = [cfg for _, cfg in TUNING.eligible_plan(engram_m16, GB10).candidates]
    assert any(
        cfg.mode == "quantized"
        and cfg.dense_config is not None
        and cfg.dense_config["tile_m"] == 64
        and cfg.dense_config["tile_n"] == 64
        for cfg in cands_engram
    )


def test_mxfp8_tc_gemv_evict_ptx_and_dense_split_k_underoccupied_m():
    import inspect

    from b12x.gemm._tuning import (
        DenseGemmConfig,
        DenseGemmQuery,
        TUNING as DENSE_TUNING,
    )
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
        _ld_global_nc_evict_v8_u32,
        _ld_global_nc_v4_u32_ro,
    )

    assert "ld.global.nc.L2::evict_first.v8.b32" in inspect.getsource(
        _ld_global_nc_evict_v8_u32
    )
    assert "ld.global.nc.v4.u32" in inspect.getsource(_ld_global_nc_v4_u32_ro)

    # Underoccupied 17 <= M <= tile_m (33 CTAs < 48 SMs) allows split_k_slices in (2, 4).
    underoccupied = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=24,
        in_features=5120,
        out_features=2112,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        workspace_nbytes=4 * 24 * 2112 * 4,
    )
    choices = [cfg for _, cfg in DENSE_TUNING.choices(underoccupied, GB10)]
    m64_n64_splits = {
        cfg.split_k_slices
        for cfg in choices
        if cfg.tile_m == 64 and cfg.tile_n == 64 and not cfg.swap_ab
    }
    assert m64_n64_splits == {1, 2, 4, 5, 8}

    # M > tile_m still rejects split_k_slices > 1.
    too_tall = DenseGemmConfig(
        backend="cutedsl",
        tile_m=16,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=2,
        large_m_unroll=False,
        target_occupancy=None,
    )
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(underoccupied, too_tall, GB10)

    # Saturated non-split CTA count (>= sm_count) rejects split_k_slices > 1 for M > 16.
    saturated = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=24,
        in_features=5120,
        out_features=25600,
        output_mode="provided",
        alpha_mode="unit",
        workspace_form="provided",
        workspace_nbytes=4 * 24 * 25600 * 4,
    )
    sat_split = DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=2,
        large_m_unroll=False,
        target_occupancy=None,
    )
    with pytest.raises(ValueError, match="split-K"):
        DENSE_TUNING.validate_config(saturated, sat_split, GB10)


def test_dense_gemm_decode_enables_evict_first_on_sm121_and_blockscaled_search():
    from b12x.gemm._tuning import (
        DenseGemmQuery,
        TUNING as DENSE_TUNING,
        knob_values,
    )
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING

    decode_q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=24,
        in_features=5120,
        out_features=1920,
        output_mode="provided",
        alpha_mode="unit",
        rhs_prefetch_ready=False,
    )
    assert knob_values(decode_q)["evict_first"] == (False, True)
    assert DENSE_TUNING.default_config(decode_q, GB10).evict_first is True
    assert DENSE_TUNING.default_config(decode_q, RTX).evict_first is False

    bs_q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=24,
        in_features=5120,
        padded_in_features=5120,
        out_features=25600,
        activation_mode="quantized",
    )
    quant_evict = [
        cfg
        for _, cfg in BS_TUNING.choices(bs_q, GB10)
        if cfg.mode == "quantized"
        and cfg.dense_config is not None
        and cfg.dense_config["evict_first"]
    ]
    assert quant_evict

    # Multi-M-tile GEMMs (max_rows > tile_m) reuse B/SFB across M-blocks and
    # must reject evict_first=True to avoid evicting shared weights from L2.
    multi_tile_q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=96,
        in_features=5120,
        out_features=1920,
        output_mode="provided",
        alpha_mode="unit",
        rhs_prefetch_ready=False,
    )
    from b12x.gemm._tuning import DenseGemmConfig

    bad_evict = DenseGemmConfig(
        backend="cutedsl",
        tile_m=64,
        tile_n=64,
        tile_k=128,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=False,
        target_occupancy=None,
        evict_first=True,
    )
    with pytest.raises(ValueError, match="max_rows <= tile_m"):
        DENSE_TUNING.validate_config(multi_tile_q, bad_evict, GB10)

    prefill_q = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=256,
        in_features=5120,
        out_features=1920,
        output_mode="provided",
        alpha_mode="unit",
        rhs_prefetch_ready=False,
    )
    assert knob_values(prefill_q)["evict_first"] == (False,)
    assert DENSE_TUNING.default_config(prefill_q, GB10).evict_first is False


@pytest.mark.parametrize(
    "identity,recipe,rows,out_features,in_features,expected_evict",
    [
        # GB10 (SM121, 48 SMs): single-M-tile TMA quantized projections enable evict_first.
        (GB10, "mxfp8", 40, 5120, 2560, True),
        # Multi-M-tile MXFP8 (M=96 > tile_m=64) keeps evict_first disabled.
        (GB10, "mxfp8", 96, 5120, 2560, False),
        (GB10, "nvfp4", 40, 5120, 2560, True),
        (GB10, "nvfp4", 128, 5120, 2560, True),
        (GB10, "mxfp4", 64, 5120, 2560, True),
        # SM120 / SM103: standard MXFP8 stays evict_first=False; wide-N NVFP4 enables it.
        (RTX, "mxfp8", 40, 5120, 2560, False),
        (RTX, "nvfp4", 64, 32768, 2560, True),
        (
            DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300"),
            "mxfp8",
            40,
            5120,
            2560,
            False,
        ),
        (
            DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300"),
            "nvfp4",
            64,
            32768,
            2560,
            True,
        ),
    ],
)
def test_blockscaled_default_dense_lowering_matches_dense_default_config_and_equivalence(
    identity, recipe, rows, out_features, in_features, expected_evict
):
    from b12x.gemm._tuning import TUNING as DENSE_TUNING
    from b12x.gemm.blockscaled._preparation import _dense_lowering
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        _equivalence,
        quantized_expected_m,
        quantized_query,
    )

    device = SimpleNamespace(identity=identity)
    query = BlockscaledQuery(
        recipe=recipe,
        num_tokens=rows,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
        activation_mode="quantized",
        global_scale_kind="multiplier" if recipe == "nvfp4" else "none",
    )
    inner = quantized_query(query, expected_m=quantized_expected_m(query))
    default_dense = DENSE_TUNING.default_config(inner, identity)
    cfg_default = BlockscaledConfig(mode="quantized", dense_config=None)
    cfg_explicit = BlockscaledConfig(
        mode="quantized",
        dense_config=DENSE_TUNING.config_payload(default_dense),
    )

    assert _equivalence(query, identity, cfg_default) == _equivalence(
        query, identity, cfg_explicit
    )
    lowering_default = _dense_lowering(query, cfg_default, device)
    lowering_explicit = _dense_lowering(query, cfg_explicit, device)
    assert lowering_default == lowering_explicit
    assert lowering_default.evict_first is expected_evict


@pytest.mark.parametrize(
    "identity,recipe,call_kind,max_rows,expected_m,out_features,in_features,input_dtype,source_scale_form,expected_evict",
    [
        # GB10 prequantized packed MXFP8 and tensor_fp8 apply DENSE_TUNING.default_config.
        (GB10, "mxfp8", "packed", 40, 40, 5120, 2560, "float8_e4m3fn", "compact", True),
        (
            GB10,
            "tensor_fp8",
            "packed",
            40,
            40,
            5120,
            2560,
            "float8_e4m3fn",
            "none",
            True,
        ),
        # Explicit expected_m=40 with max_rows=512 > 128 keeps evict_first disabled.
        (
            GB10,
            "mxfp8",
            "packed",
            512,
            40,
            5120,
            2560,
            "float8_e4m3fn",
            "compact",
            False,
        ),
        # Bounded dynamic (expected_m=None, max_rows=512 > 128) keeps evict_first disabled.
        (
            GB10,
            "mxfp8",
            "packed",
            512,
            None,
            5120,
            2560,
            "float8_e4m3fn",
            "compact",
            False,
        ),
        # SM120 standard prequantized MXFP8 stays False; wide-N serialized NVFP4 enables it.
        (RTX, "mxfp8", "packed", 40, 40, 5120, 2560, "float8_e4m3fn", "compact", False),
        (
            RTX,
            "nvfp4",
            "serialized",
            64,
            64,
            32768,
            2560,
            "uint8",
            "swizzled",
            True,
        ),
    ],
)
def test_fixed_blockscaled_lowering_applies_dense_default_config(
    identity,
    recipe,
    call_kind,
    max_rows,
    expected_m,
    out_features,
    in_features,
    input_dtype,
    source_scale_form,
    expected_evict,
):
    from b12x.gemm.blockscaled._preparation import _fixed_lowering
    from b12x.gemm.blockscaled._tuning import FixedBlockscaledQuery

    device = SimpleNamespace(identity=identity)
    query = FixedBlockscaledQuery(
        recipe=recipe,
        call_kind=call_kind,
        max_rows=max_rows,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
        input_dtype=input_dtype,
        output_dtype="bfloat16",
        expected_m=expected_m,
        source_scale_form=source_scale_form,
    )
    lowering, _ = _fixed_lowering(query, device)
    assert lowering.evict_first is expected_evict


@pytest.mark.parametrize(
    "identity,max_rows,expected_m,out_features,in_features",
    [
        # GB10 split-K-eligible (N=5120, K=4096) with expected_m=4 < max_rows.
        (GB10, 24, 4, 5120, 4096),
        (GB10, 512, 4, 5120, 4096),
        # SM120 split-K-eligible (N=4096, K=5120) with expected_m=4 < max_rows.
        (RTX, 24, 4, 4096, 5120),
        (RTX, 512, 4, 4096, 5120),
        (RTX, 6019, 4, 4096, 5120),
    ],
)
def test_mxfp8_expected_m_below_max_rows_clamps_split_k_across_blockscaled_and_fixed(
    identity, max_rows, expected_m, out_features, in_features
):
    """MXFP8 expected_m < max_rows on split-K shapes must produce valid lowerable defaults."""
    from b12x.gemm._tuning import TUNING as DENSE_TUNING
    from b12x.gemm.blockscaled._preparation import (
        _dense_lowering,
        _fixed_lowering,
        _quantized_workspace_slices,
    )
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        FixedBlockscaledQuery,
        quantized_expected_m,
        quantized_query,
    )

    device = SimpleNamespace(identity=identity)
    bs_q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=max_rows,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
        activation_mode="quantized",
        expected_m=expected_m,
    )
    inner = quantized_query(bs_q, expected_m=quantized_expected_m(bs_q))
    dense_cfg = DENSE_TUNING.default_config(inner, identity)
    DENSE_TUNING.validate_config(inner, dense_cfg, identity)
    assert dense_cfg.split_k_slices == 1

    cfg_default = BlockscaledConfig(mode="quantized", dense_config=None)
    cfg_explicit = BlockscaledConfig(
        mode="quantized", dense_config=DENSE_TUNING.config_payload(dense_cfg)
    )
    l_default = _dense_lowering(bs_q, cfg_default, device)
    l_explicit = _dense_lowering(bs_q, cfg_explicit, device)
    assert l_default == l_explicit
    assert l_default.policy.split_k_slices == 1
    assert _quantized_workspace_slices(bs_q, cfg_default, identity) == 1

    fixed_q = FixedBlockscaledQuery(
        recipe="mxfp8",
        call_kind="packed",
        max_rows=max_rows,
        in_features=in_features,
        padded_in_features=in_features,
        out_features=out_features,
        input_dtype="float8_e4m3fn",
        output_dtype="bfloat16",
        expected_m=expected_m,
        source_scale_form="compact",
    )
    l_fixed, _ = _fixed_lowering(fixed_q, device)
    assert l_fixed.policy.split_k_slices == 1


def test_w4a8_coalesced_fc1_min_blocks_and_split_lagged_max_tokens():
    from b12x.moe._shared.kernels.w4a8_compact_activation import (
        W4A8CompactMicroActivationKernel,
    )
    from b12x.moe._shared.kernels.w4a8_compact_projection import (
        W4A8CompactCoalescedFC1Kernel,
    )
    from b12x.norm.mhc._split_lagged import (
        SPLIT_LAGGED_MAX_TOKENS,
        split_lagged_partials_shape,
    )

    act = W4A8CompactMicroActivationKernel(960, 64, swiglu_limit=None, fast_math=True)
    assert (
        W4A8CompactCoalescedFC1Kernel(
            5120, 960, 8, 64, act, tile_n=64, pipeline_stages=2
        ).min_blocks_per_mp
        == 4
    )
    assert (
        W4A8CompactCoalescedFC1Kernel(
            5120, 960, 8, 64, act, tile_n=128, max_copy_groups=1, pipeline_stages=1
        ).min_blocks_per_mp
        == 4
    )
    assert (
        W4A8CompactCoalescedFC1Kernel(
            5120, 960, 8, 64, act, tile_n=128, max_copy_groups=2, pipeline_stages=2
        ).min_blocks_per_mp
        == 2
    )
    assert SPLIT_LAGGED_MAX_TOKENS == 4096
    assert split_lagged_partials_shape(256, 5120) == (256, 80, 32)


@pytest.mark.parametrize("device", [RTX, GB10])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5])
def test_mxfp8_narrow_m_exposes_tma_a16_candidates_under_default_effort(device, rows):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=rows,
        out_features=77440,
        in_features=4096,
        padded_in_features=4096,
        source_contiguous=True,
        autotune_effort="default",
    )
    choices = [cfg for _, cfg in TUNING.choices(query, device)]
    tma_a16 = [
        cfg for cfg in choices if cfg.mode == "a16" and cfg.a16_backend == "auto"
    ]
    assert {
        (cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.split_k, cfg.mma_warps)
        for cfg in tma_a16
    } == {
        (16, 32, 256, 1, 4),
        (16, 64, 256, 1, 4),
        (16, 128, 256, 1, 4),
    }
    # Wide-N quantized M64xN64 candidates stay gated to M >= 6.
    assert [cfg for cfg in choices if cfg.mode == "quantized"] == []

    # Effort "off" still keeps the existing tc_gemv default unchanged.
    off_query = replace(query, autotune_effort="off")
    off_default = TUNING.default_config(off_query, device)
    assert off_default.mode == "a16"
    assert off_default.a16_backend == "tc_gemv"


@pytest.mark.parametrize("device", [RTX, GB10])
def test_mxfp8_wide_n_quantized_m64_n64_gate_starts_at_m6(device):
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING

    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=6,
        out_features=77440,
        in_features=4096,
        padded_in_features=4096,
        source_contiguous=True,
        autotune_effort="default",
    )
    m6_quant = [
        cfg for _, cfg in TUNING.choices(query, device) if cfg.mode == "quantized"
    ]
    assert m6_quant
    assert all(
        cfg.dense_config is not None
        and cfg.dense_config["tile_m"] == 64
        and cfg.dense_config["tile_n"] == 64
        for cfg in m6_quant
    )


def test_sm121_mxfp8_and_nvfp4_tc_gemv_defaults_and_splits():
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledQuery,
        TUNING as BLOCKSCALED_TUNING,
        mxfp8_a16_tc_gemv_splits,
    )

    def _assert_valid_choice(q, cfg, device):
        BLOCKSCALED_TUNING.validate_config(q, cfg, device)
        assert cfg in {c for _, c in BLOCKSCALED_TUNING.choices(q, device)}

    # Wide Qwen4 MXFP8 projections unblock multi-wave DSMEM split-K (2, 4) on SM121
    # while preserving SM120 single-split behavior.
    q_qkvz_m6 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=6,
        in_features=2048,
        padded_in_features=2048,
        out_features=12288,
        output_mode="provided",
        workspace_form="provided",
    )
    assert mxfp8_a16_tc_gemv_splits(q_qkvz_m6, 16, device=RTX) == (1,)
    assert mxfp8_a16_tc_gemv_splits(q_qkvz_m6, 16, device=GB10) == (1, 2, 4)
    def_gb10_m6 = BLOCKSCALED_TUNING.default_config(q_qkvz_m6, GB10)
    assert (
        def_gb10_m6.a16_backend,
        def_gb10_m6.tile_n,
        def_gb10_m6.split_k,
        def_gb10_m6.mma_warps,
    ) == ("tc_gemv", 16, 4, 8)
    _assert_valid_choice(q_qkvz_m6, def_gb10_m6, GB10)
    def_rtx_m6 = BLOCKSCALED_TUNING.default_config(q_qkvz_m6, RTX)
    assert (
        def_rtx_m6.a16_backend,
        def_rtx_m6.tile_n,
        def_rtx_m6.split_k,
        def_rtx_m6.mma_warps,
    ) == ("tc_gemv", 16, 1, 8)

    # M=1 at K=2048, N=12288 defaults to split_k=4, warps=8 on SM121.
    q_qkvz_m1 = replace(q_qkvz_m6, num_tokens=1)
    def_gb10_m1 = BLOCKSCALED_TUNING.default_config(q_qkvz_m1, GB10)
    assert (
        def_gb10_m1.a16_backend,
        def_gb10_m1.tile_n,
        def_gb10_m1.split_k,
        def_gb10_m1.mma_warps,
    ) == ("tc_gemv", 16, 4, 8)
    _assert_valid_choice(q_qkvz_m1, def_gb10_m1, GB10)

    # K=4096 output projection [2048, 4096] defaults to split_k=4, warps=8 on SM121.
    q_oproj_m6 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=6,
        in_features=4096,
        padded_in_features=4096,
        out_features=2048,
        output_mode="provided",
        workspace_form="provided",
    )
    assert 4 in mxfp8_a16_tc_gemv_splits(q_oproj_m6, 16, device=GB10)
    assert 4 not in mxfp8_a16_tc_gemv_splits(q_oproj_m6, 16, device=RTX)
    def_oproj = BLOCKSCALED_TUNING.default_config(q_oproj_m6, GB10)
    assert (
        def_oproj.a16_backend,
        def_oproj.tile_n,
        def_oproj.split_k,
        def_oproj.mma_warps,
    ) == ("tc_gemv", 16, 4, 8)
    _assert_valid_choice(q_oproj_m6, def_oproj, GB10)

    # Vocab-scale MXFP8 widths exceed n_blocks=1024 (N=16384) and stay at split_k=1 on SM121.
    for n_vocab, k_vocab in ((77440, 4096), (248320, 2048)):
        q_mxfp8_vocab = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=6,
            in_features=k_vocab,
            padded_in_features=k_vocab,
            out_features=n_vocab,
            output_mode="provided",
            workspace_form="provided",
        )
        assert mxfp8_a16_tc_gemv_splits(q_mxfp8_vocab, 16, device=GB10) == (1,)
        def_vocab = BLOCKSCALED_TUNING.default_config(q_mxfp8_vocab, GB10)
        assert (def_vocab.a16_backend, def_vocab.split_k) == ("tc_gemv", 1)
        _assert_valid_choice(q_mxfp8_vocab, def_vocab, GB10)

    # Tight workspace cap still suppresses split_k > 1 on SM121.
    q_tight = replace(q_qkvz_m6, workspace_nbytes=0)
    assert mxfp8_a16_tc_gemv_splits(q_tight, 16, device=GB10) == (1,)

    # Wide-N NVFP4 vocab projections prefer N32/8-warp on SM121 when K % 2048 == 0.
    q_vocab_m6 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=6,
        in_features=2048,
        padded_in_features=2048,
        out_features=248320,
        activation_mode="a16",
        output_mode="provided",
        workspace_form="provided",
    )
    nv_gb10_m6 = BLOCKSCALED_TUNING.default_config(q_vocab_m6, GB10)
    assert (
        nv_gb10_m6.a16_backend,
        nv_gb10_m6.tile_n,
        nv_gb10_m6.split_k,
        nv_gb10_m6.mma_warps,
    ) == ("tc_gemv", 32, 1, 8)
    _assert_valid_choice(q_vocab_m6, nv_gb10_m6, GB10)
    nv_rtx_m6 = BLOCKSCALED_TUNING.default_config(q_vocab_m6, RTX)
    assert (
        nv_rtx_m6.a16_backend,
        nv_rtx_m6.tile_n,
        nv_rtx_m6.split_k,
        nv_rtx_m6.mma_warps,
    ) == ("tc_gemv", 64, 1, 4)

    # Wide-N NVFP4 with K % 2048 != 0 (e.g. K=5120) stays at mma_warps=4 to preserve chunk_k=256/evict_first.
    q_vocab_k5120 = replace(
        q_vocab_m6, in_features=5120, padded_in_features=5120, out_features=32320
    )
    nv_gb10_k5120 = BLOCKSCALED_TUNING.default_config(q_vocab_k5120, GB10)
    assert (nv_gb10_k5120.tile_n, nv_gb10_k5120.mma_warps) == (32, 4)
    _assert_valid_choice(q_vocab_k5120, nv_gb10_k5120, GB10)

    # At K=2048, M=16 stays at N32/4-warp on SM121; K=4096 keeps N32/8-warp through M=16.
    q_vocab_m16 = replace(q_vocab_m6, num_tokens=16)
    nv_gb10_m16 = BLOCKSCALED_TUNING.default_config(q_vocab_m16, GB10)
    assert (nv_gb10_m16.tile_n, nv_gb10_m16.mma_warps) == (32, 4)
    q_vocab_k4096_m16 = replace(
        q_vocab_m16, in_features=4096, padded_in_features=4096, out_features=151936
    )
    nv_gb10_k4096 = BLOCKSCALED_TUNING.default_config(q_vocab_k4096_m16, GB10)
    assert (nv_gb10_k4096.tile_n, nv_gb10_k4096.mma_warps) == (32, 8)


def _assert_blockscaled_contract_invariants(query, device: DeviceIdentity | None):
    from b12x.gemm.blockscaled._tuning import TUNING as BLOCKSCALED_TUNING

    cfg = BLOCKSCALED_TUNING.default_config(query, device)
    BLOCKSCALED_TUNING.validate_config(query, cfg, device)
    payload = BLOCKSCALED_TUNING.config_payload(cfg)
    BLOCKSCALED_TUNING.parameter_space(query, device).validate(payload)
    choices = [c for _, c in BLOCKSCALED_TUNING.choices(query, device)]
    assert cfg in choices
    off_query = replace(query, autotune_effort="off")
    off_cands = [
        c for _, c in BLOCKSCALED_TUNING.eligible_plan(off_query, device).candidates
    ]
    assert off_cands == [cfg]
    return cfg


def test_sm121_mxfp8_tc_gemv_keeps_tile_n16_and_avoids_redundant_splitk():
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    for m in (17, 20, 24, 28):
        for n in (512, 768, 1024, 2048, 2560):
            for k in (2048, 4096, 5120):
                q = BlockscaledQuery(
                    recipe="mxfp8",
                    num_tokens=m,
                    in_features=k,
                    padded_in_features=k,
                    out_features=n,
                    activation_mode="auto",
                )
                cfg_121 = _assert_blockscaled_contract_invariants(q, GB10)
                assert cfg_121.mode == "a16"
                assert cfg_121.a16_backend == "tc_gemv"
                assert cfg_121.tile_n == 16
                assert cfg_121.split_k == (2 if n < 768 else 1)

                # SM120 keeps tile_n=32 with split_k=4 in this regime.
                cfg_120 = _assert_blockscaled_contract_invariants(q, RTX)
                assert cfg_120.mode == "a16"
                assert cfg_120.a16_backend == "tc_gemv"
                assert cfg_120.tile_n == 32
                assert cfg_120.split_k == 4

    # Wide N > 2560 at M=17..24 retains SM121 split_k=2 on tile_n=16.
    for m in (17, 20, 24):
        for n in (4096, 8192):
            q = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=m,
                in_features=4096,
                padded_in_features=4096,
                out_features=n,
                activation_mode="auto",
            )
            cfg = _assert_blockscaled_contract_invariants(q, GB10)
            assert cfg.tile_n == 16
            assert cfg.split_k == 2

    # M <= 16 SM121 behavior stays unchanged (split_k=4 at K=4096, N>=1024).
    q_m8 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=4096,
        padded_in_features=4096,
        out_features=2560,
        activation_mode="auto",
    )
    cfg_m8 = _assert_blockscaled_contract_invariants(q_m8, GB10)
    assert cfg_m8.tile_n == 16
    assert cfg_m8.split_k == 4

    # Zero-byte caller workspace stays legal for N >= 768 on SM121 (split_k=1).
    q_ws0 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=24,
        in_features=4096,
        padded_in_features=4096,
        out_features=2560,
        activation_mode="auto",
        workspace_form="provided",
        workspace_nbytes=0,
    )
    cfg_ws0 = _assert_blockscaled_contract_invariants(q_ws0, GB10)
    assert cfg_ws0.tile_n == 16
    assert cfg_ws0.split_k == 1


def test_sm121_nvfp4_tc_gemv_skips_sm120_medium_n_splitk2():
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery

    for m in (1, 4, 8):
        for n in (4096, 5120, 6144):
            for k in (4096, 5120, 8192):
                q = BlockscaledQuery(
                    recipe="nvfp4",
                    num_tokens=m,
                    in_features=k,
                    padded_in_features=k,
                    out_features=n,
                    activation_mode="auto",
                    activation_scale_available=True,
                )
                cfg_121 = _assert_blockscaled_contract_invariants(q, GB10)
                assert cfg_121.mode == "a16"
                assert cfg_121.a16_backend == "tc_gemv"
                assert cfg_121.tile_n == 16
                assert cfg_121.split_k == 1

                # SM120 keeps split_k=2 in this medium-N GDDR7 regime.
                cfg_120 = _assert_blockscaled_contract_invariants(q, RTX)
                assert cfg_120.mode == "a16"
                assert cfg_120.a16_backend == "tc_gemv"
                assert cfg_120.tile_n == 16
                assert cfg_120.split_k == 2

    # Zero-byte caller workspace stays legal on SM121 (split_k=1).
    q_ws0 = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=4,
        in_features=5120,
        padded_in_features=5120,
        out_features=5120,
        activation_mode="a16",
        workspace_form="provided",
        workspace_nbytes=0,
    )
    cfg_ws0 = _assert_blockscaled_contract_invariants(q_ws0, GB10)
    assert cfg_ws0.tile_n == 16
    assert cfg_ws0.split_k == 1
