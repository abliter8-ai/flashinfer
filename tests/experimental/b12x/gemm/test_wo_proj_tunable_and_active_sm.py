"""CPU contract and GB10 CUDA parity/autotune tests for WO/GEMM lockout lifts and active-SM sweep."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.quant import mxfp8_rows
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import device as _device_utils
from b12x._lib.utils.device import limit_active_sm_count
from b12x.attention import relative_decode, relative_prefill
from b12x.gemm import wo_projection as wo
from b12x.gemm._shared import wo_mxfp8
from b12x.gemm._tuning import (
    TUNING as DENSE_TUNING,
    DenseGemmConfig,
    DenseGemmQuery,
)
from b12x.gemm.block_fp8_linear._tuning import (
    TUNING as BLOCK_FP8_TUNING,
    BlockFp8LinearQuery,
)
from b12x.gemm.blockscaled._tuning import (
    TUNING as BS_TUNING,
    BlockscaledQuery,
)
from b12x.gemm.wo_projection import _quant_cute as wo_quant_cute
from b12x.gemm.wo_projection._tuning import (
    TUNING as WO_TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)

from ..conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
GB10_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM120_PRO = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM120_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
SM120_64 = DeviceIdentity("nvidia", (12, 0), 64, "Synthetic SM120 64SM")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "SM120 Green Context 48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")
SM103_LOW = DeviceIdentity("nvidia", (10, 3), 48, "SM103 Green Context 48SM")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")


def _dense_query(
    m: int,
    n: int,
    k: int,
    *,
    expected_m: int | None = None,
    entry_point: str = "gemm.mm",
    workspace_form: str = "provided",
    workspace_nbytes: int | None = 32 * 1024 * 1024,
    sm_count: int | None = None,
    autotune_effort: str = "default",
) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe="mxfp8",
        entry_point=entry_point,
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=expected_m,
        workspace_form=workspace_form,
        workspace_nbytes=workspace_nbytes,
        sm_count=sm_count,
        autotune_effort=autotune_effort,
    )


def _wo_query(
    *,
    groups: int = 4,
    group_width: int = 4096,
    rank: int = 1024,
    hidden: int = 5120,
    max_tokens: int = 1024,
    operation: str = "plain",
    dynamic_tokens: bool = False,
    codegen: FrozenMapping = FrozenMapping(),
    autotune_effort: str = "default",
) -> WoProjectionQuery:
    inv_kw = (
        dict(
            heads_per_group=group_width // 512,
            nope_dim=448,
            rope_dim=64,
            cos_sin_dtype="float32",
        )
        if operation == "inv_rope"
        else {}
    )
    return WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=max_tokens,
        dynamic_tokens=dynamic_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        operation=operation,
        codegen=codegen,
        autotune_effort=autotune_effort,
        **inv_kw,
    )


# ---------------------------------------------------------------------------
# CPU-only contract tests: lifted search-space lockouts + default invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dev", [SM120_LOW, SM120_64, SM103_LOW, SimpleNamespace(sm_count=48)]
)
@pytest.mark.parametrize("m", [512, 1024, 2048, 4096])
def test_dense_low_sm_non_sm121_admits_tile_256_without_changing_defaults(dev, m):
    """Low-SM SM120/SM103 parts can race tile_n=256 while default_config stays unchanged."""
    q = _dense_query(m, 4096, 4096, expected_m=m, autotune_effort="default")
    default_cfg = DENSE_TUNING.default_config(q, dev)
    assert default_cfg.tile_n == 128
    DENSE_TUNING.validate_config(q, default_cfg, dev)

    cfg_256 = DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=True,
        target_occupancy=None,
        programmatic_serialization=False,
        evict_first=False,
        preserve_raster=True,
        prefill_variant="v15_241_dp",
    )
    DENSE_TUNING.validate_config(q, cfg_256, dev)

    off_set = {
        c for _, c in DENSE_TUNING.choices(replace(q, autotune_effort="off"), dev)
    }
    def_set = {c for _, c in DENSE_TUNING.choices(q, dev)}
    aud_set = {
        c for _, c in DENSE_TUNING.choices(replace(q, autotune_effort="audit"), dev)
    }
    assert off_set == {default_cfg}
    assert default_cfg in def_set <= aud_set
    assert any(c.tile_n == 256 for c in def_set)
    assert any(c.tile_n == 256 for c in aud_set)


def test_dense_tile_256_illegal_constraints_still_rejected():
    """Removing the low-SM gate preserves all structural legality checks on tile_n=256."""
    cfg_256 = DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=True,
        target_occupancy=None,
        programmatic_serialization=False,
        evict_first=False,
        preserve_raster=True,
        prefill_variant="v15_241_dp",
    )
    bad_cases = [
        (_dense_query(256, 4096, 4096, expected_m=256), cfg_256),
        (_dense_query(1024, 4096, 2112, expected_m=1024), cfg_256),
        (
            _dense_query(1024, 4096, 4096, expected_m=1024),
            replace(cfg_256, swap_ab=True, prefill_variant=None, preserve_raster=False),
        ),
        (
            _dense_query(1024, 4096, 4096, expected_m=1024),
            replace(
                cfg_256, split_k_slices=2, prefill_variant=None, preserve_raster=False
            ),
        ),
        (
            _dense_query(1024, 4096, 4096, expected_m=1024),
            replace(cfg_256, evict_first=True),
        ),
    ]
    for q, cfg in bad_cases:
        with pytest.raises(ValueError):
            DENSE_TUNING.validate_config(q, cfg, SM120_LOW)


@pytest.mark.parametrize("dev", [SM120_LOW, SM120_64])
@pytest.mark.parametrize("m", [512, 1024, 2048, 4096])
def test_wo_low_sm_sm120_admits_128x256_without_changing_default(dev, m):
    """Low-SM SM120 Green Contexts can race (128, 256) in WO while keeping default unchanged."""
    q = _wo_query(max_tokens=m, operation="prequantized", autotune_effort="default")
    default_cfg = WO_TUNING.default_config(q, dev)
    assert default_cfg.wo_a_mma_tiler_mn != (128, 256)
    assert default_cfg.wo_b_mma_tiler_mn != (128, 256)
    WO_TUNING.validate_config(q, default_cfg, dev)

    off_set = {c for _, c in WO_TUNING.choices(replace(q, autotune_effort="off"), dev)}
    def_set = {c for _, c in WO_TUNING.choices(q, dev)}
    aud_set = {
        c for _, c in WO_TUNING.choices(replace(q, autotune_effort="audit"), dev)
    }
    assert off_set == {default_cfg}
    assert default_cfg in def_set <= aud_set
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for c in def_set
    )


@pytest.mark.parametrize("m", [1024, 1536, 2048])
def test_wo_sm121_compact_dense_search_admits_128x256_at_m1024_and_above(m):
    """SM121 default search admits (128, 256) starting at M=1024 and promotes defaults at M>=1536."""
    q = _wo_query(max_tokens=m, operation="prequantized", autotune_effort="default")
    default_cfg = WO_TUNING.default_config(q, GB10)
    expected_tile = (128, 128) if m < 1536 else (128, 256)
    assert default_cfg.wo_a_mma_tiler_mn == expected_tile
    assert default_cfg.wo_b_mma_tiler_mn == expected_tile
    WO_TUNING.validate_config(q, default_cfg, GB10)

    off_set = {c for _, c in WO_TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in WO_TUNING.choices(q, GB10)}
    aud_set = {
        c for _, c in WO_TUNING.choices(replace(q, autotune_effort="audit"), GB10)
    }
    assert off_set == {default_cfg}
    assert default_cfg in def_set <= aud_set
    assert any(
        c.wo_a_mma_tiler_mn == (128, 128) and c.wo_b_mma_tiler_mn == (128, 128)
        for c in def_set
    )
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for c in def_set
    )


@pytest.mark.parametrize("m", [512, 768])
def test_wo_sm121_compact_dense_search_still_prunes_128x256_below_1024(m):
    """Below M=1024, SM121 default search still prunes (128, 256) while audit keeps it."""
    q = _wo_query(max_tokens=m, operation="prequantized", autotune_effort="default")
    def_set = {c for _, c in WO_TUNING.choices(q, GB10)}
    aud_set = {
        c for _, c in WO_TUNING.choices(replace(q, autotune_effort="audit"), GB10)
    }
    assert not any(
        c.wo_a_mma_tiler_mn == (128, 256) or c.wo_b_mma_tiler_mn == (128, 256)
        for c in def_set
    )
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for c in aud_set
    )


@pytest.mark.parametrize("dev", [SM120_PRO, SM120_5080, SM120_LOW])
@pytest.mark.parametrize("m", [1, 8, 16, 25, 32])
def test_wo_sm120_plain_races_a16_tc_gemv_while_keeping_mxfp8_default(dev, m):
    """SM120 plain WO decode races a16_tc_gemv while keeping default_config on mxfp8."""
    q = _wo_query(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=m,
        operation="plain",
        autotune_effort="default",
    )
    default_cfg = WO_TUNING.default_config(q, dev)
    assert default_cfg.backend == "mxfp8"
    WO_TUNING.validate_config(q, default_cfg, dev)

    off_set = {c for _, c in WO_TUNING.choices(replace(q, autotune_effort="off"), dev)}
    def_set = {c for _, c in WO_TUNING.choices(q, dev)}
    aud_set = {
        c for _, c in WO_TUNING.choices(replace(q, autotune_effort="audit"), dev)
    }
    assert off_set == {default_cfg}
    assert default_cfg in def_set <= aud_set
    assert any(c.backend == "mxfp8" for c in def_set)
    assert any(c.backend == "a16_tc_gemv" for c in def_set)
    # SM120 plain A16 search keeps compact non-DSMEM, single-split WO-B space.
    a16_choices = [c for c in def_set if c.backend == "a16_tc_gemv"]
    assert all(c.wo_b_split_k == 1 for c in a16_choices)
    assert all(c.wo_a_dsmem is None and c.wo_b_dsmem is None for c in a16_choices)
    for cand in a16_choices:
        WO_TUNING.validate_config(q, cand, dev)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=2, group_width=1024, rank=512, hidden=2048, max_tokens=16),
        dict(
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=16,
            dynamic_tokens=True,
        ),
    ],
)
def test_wo_sm120_plain_small_or_dynamic_prunes_a16_in_default_keeps_in_audit(kwargs):
    """Unpromoted small/dynamic SM120 plain WO keeps default compact and exposes A16 in audit."""
    q = _wo_query(operation="plain", autotune_effort="default", **kwargs)
    assert WO_TUNING.default_config(q, SM120_PRO).backend == "mxfp8"
    def_set = {c for _, c in WO_TUNING.choices(q, SM120_PRO)}
    aud_set = {
        c for _, c in WO_TUNING.choices(replace(q, autotune_effort="audit"), SM120_PRO)
    }
    assert all(c.backend == "mxfp8" for c in def_set)
    assert any(c.backend == "a16_tc_gemv" for c in aud_set)


@pytest.mark.parametrize("dev", [SM103, SM89, None])
def test_wo_non_sm12x_plain_never_admits_a16_tc_gemv(dev):
    """SM103, SM89, and device=None never admit a16_tc_gemv on plain WO."""
    q = _wo_query(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=8,
        operation="plain",
        autotune_effort="audit",
    )
    assert WO_TUNING.default_config(q, dev).backend == "mxfp8"
    assert all(c.backend == "mxfp8" for _, c in WO_TUNING.choices(q, dev))


# ---------------------------------------------------------------------------
# CPU-only contract tests: block_fp8_linear and blockscaled low-SM reach
# ---------------------------------------------------------------------------


def test_block_fp8_linear_and_blockscaled_low_sm_tile_256_reach_and_default_invariance():
    """block_fp8_linear (block=32) and blockscaled admit tile_n=256 on low-SM SM120/SM103 without changing defaults."""
    assert (
        BLOCK_FP8_TUNING.candidate_contract_version
        == DENSE_TUNING.candidate_contract_version
        == 57
    )

    for dev in (SM120_LOW, SM103_LOW):
        q32 = BlockFp8LinearQuery(
            max_tokens=1024,
            in_features=4096,
            out_features=4096,
            source_dtype="bfloat16",
            output_dtype="bfloat16",
            output_mode="provided",
            weight_block_size=32,
            autotune_effort="default",
        )
        def32 = BLOCK_FP8_TUNING.default_config(q32, dev)
        assert def32.tile_n == 128
        BLOCK_FP8_TUNING.validate_config(q32, def32, dev)
        def32_set = {c for _, c in BLOCK_FP8_TUNING.choices(q32, dev)}
        aud32_set = {
            c
            for _, c in BLOCK_FP8_TUNING.choices(
                replace(q32, autotune_effort="audit"), dev
            )
        }
        assert def32 in def32_set <= aud32_set
        assert any(c.tile_n == 256 for c in def32_set)
        assert any(c.tile_n == 256 for c in aud32_set)

        # weight_block_size=128 sets sfb_k_replicated=True and must still exclude tile_n=256.
        q128 = replace(q32, weight_block_size=128)
        for effort in ("off", "default", "audit"):
            choices_128 = [
                c
                for _, c in BLOCK_FP8_TUNING.choices(
                    replace(q128, autotune_effort=effort), dev
                )
            ]
            assert all(c.tile_n != 256 for c in choices_128)

        # gemm.blockscaled delegates dense_config choices to gemm._tuning.
        bq = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=1024,
            in_features=4096,
            padded_in_features=4096,
            out_features=4096,
            expected_m=1024,
            workspace_form="provided",
            workspace_nbytes=32 * 1024 * 1024,
            autotune_effort="default",
        )
        b_def = BS_TUNING.default_config(bq, dev)
        assert b_def.dense_config is None or b_def.dense_config.get("tile_n") != 256
        BS_TUNING.validate_config(bq, b_def, dev)
        b_def_set = {c for _, c in BS_TUNING.choices(bq, dev)}
        b_aud_set = {
            c for _, c in BS_TUNING.choices(replace(bq, autotune_effort="audit"), dev)
        }
        assert b_def in b_def_set <= b_aud_set
        assert any(
            c.dense_config is not None and c.dense_config.get("tile_n") == 256
            for c in b_def_set
        )
        assert any(
            c.dense_config is not None and c.dense_config.get("tile_n") == 256
            for c in b_aud_set
        )


# ---------------------------------------------------------------------------
# CPU-only active-SM sweep tests (direct get_active_sm_count & frozen capture)
# ---------------------------------------------------------------------------


def _mock_physical_sms(monkeypatch: pytest.MonkeyPatch, sms: int = 188) -> None:
    """Patch device_utils so get_active_sm_count resolves deterministic physical SMs on CPU."""
    monkeypatch.setattr(_device_utils, "get_num_sm", lambda _dev: sms)
    monkeypatch.setattr(
        _device_utils,
        "_active_green_ctx_sm_count",
        lambda _ordinal, *, stream=None: None,
    )


def test_relative_decode_and_prefill_make_plan_use_active_sm_count_cpu(monkeypatch):
    """relative_decode.plan and relative_prefill.plan record active SM count in query.sm_count."""
    _mock_physical_sms(monkeypatch, 188)

    dec_caps = relative_decode.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        is_window=False,
        commit_ring=False,
        page_or_window=64,
        window_left=-1,
        rel_extent=64,
        max_batch=8,
        max_q_per_req=1,
    )
    pre_caps = relative_prefill.Caps(
        device="cuda:0",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        page_size=64,
        rel_extent=64,
        max_batch=4,
        max_total_q=256,
    )

    assert relative_decode.plan(dec_caps).query.sm_count == 188
    assert relative_prefill.plan(pre_caps).query.sm_count == 188
    with limit_active_sm_count(40):
        assert relative_decode.plan(dec_caps).query.sm_count == 40
        assert relative_prefill.plan(pre_caps).query.sm_count == 40
    assert relative_decode.plan(dec_caps).query.sm_count == 188
    assert relative_prefill.plan(pre_caps).query.sm_count == 188

    # Green Context partition count is also honored directly via get_active_sm_count.
    monkeypatch.setattr(
        _device_utils,
        "_active_green_ctx_sm_count",
        lambda _ordinal, *, stream=None: 56,
    )
    assert relative_decode.plan(dec_caps).query.sm_count == 56
    assert relative_prefill.plan(pre_caps).query.sm_count == 56


def test_mxfp8_rows_program_cache_respects_active_sm_under_frozen_capture_cpu(
    monkeypatch,
):
    """All three mxfp8_rows factories track active SMs inside kernel_resolution_guard('capture') without cache misses."""
    observed_grids: list[int] = []
    compile_calls = 0

    def fake_compile(*_args, **_kwargs):
        nonlocal compile_calls
        compile_calls += 1

        def fake_raw(*raw_args):
            # grid_x is the penultimate positional arg (immediately before stream) in all 3 launches.
            observed_grids.append(int(raw_args[-2]))

        return fake_raw

    _mock_physical_sms(monkeypatch, 188)
    monkeypatch.setattr(mxfp8_rows, "b12x_compile", fake_compile)
    monkeypatch.setattr(mxfp8_rows, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())

    mxfp8_rows._get_compiled_mxfp8_rows_quant.cache_clear()
    mxfp8_rows._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
    mxfp8_rows._get_compiled_quantize_pack_ffn_shard.cache_clear()

    try:
        rows = 4096
        k = 4096
        src = torch.empty((rows, k), dtype=torch.bfloat16)
        vals = torch.empty((rows, k), dtype=torch.float8_e4m3fn)
        s_rows = torch.empty((rows, k // 32), dtype=torch.uint8)
        s_mma = torch.empty((rows, k // 32), dtype=torch.uint8)
        gate_up = torch.empty((rows, 2 * k), dtype=torch.bfloat16)
        top_k = 8
        total_bytes = k + k // 32 + 8 * top_k
        route_ids = torch.zeros((rows, top_k), dtype=torch.int32)
        route_weights = torch.ones((rows, top_k), dtype=torch.float32)
        out_shard = torch.empty((rows * total_bytes,), dtype=torch.uint8)

        # 1. Warm all three factories at full SM count (188) outside frozen capture.
        compile_calls = 0
        quant_fn = mxfp8_rows._get_compiled_mxfp8_rows_quant(
            k, torch.bfloat16, 8, 256, "linear", device_ordinal=0
        )
        swiglu_fn = mxfp8_rows._get_compiled_swiglu_mxfp8_rows_quant(
            k, k, 8, 128, 0.0, False, False, 1.0, 0.0, device_ordinal=0
        )
        pack_fn = mxfp8_rows._get_compiled_quantize_pack_ffn_shard(
            k, top_k, device_ordinal=0
        )
        pinned_fn = mxfp8_rows._get_compiled_mxfp8_rows_quant(
            k, torch.bfloat16, 8, 256, "linear", device_ordinal=0, sm_count=32
        )
        assert compile_calls == 4

        observed_grids.clear()
        quant_fn(src, vals, s_rows, s_mma)
        swiglu_fn(gate_up, vals, s_rows, s_mma)
        pack_fn(src, route_ids, route_weights, out_shard)
        pinned_fn(src, vals, s_rows, s_mma)
        assert observed_grids == [
            188 * mxfp8_rows._GRID_CTAS_PER_SM,
            188 * mxfp8_rows._GRID_CTAS_PER_SM,
            188 * mxfp8_rows._GRID_CTAS_PER_SM,
            32 * mxfp8_rows._GRID_CTAS_PER_SM,
        ]

        # 2. Inside kernel_resolution_guard("capture") + limit_active_sm_count(40):
        #    - Fresh @program_cache lookups MUST hit cache (zero KernelResolutionFrozenError)
        #    - Both fresh lookups and retained closures MUST cap grid_x at 40 SMs
        #    - Explicit sm_count=32 closure stays pinned at 32 SMs
        observed_grids.clear()
        with kernel_resolution_guard("capture"), limit_active_sm_count(40):
            mxfp8_rows._get_compiled_mxfp8_rows_quant(
                k, torch.bfloat16, 8, 256, "linear", device_ordinal=0
            )(src, vals, s_rows, s_mma)
            mxfp8_rows._get_compiled_swiglu_mxfp8_rows_quant(
                k, k, 8, 128, 0.0, False, False, 1.0, 0.0, device_ordinal=0
            )(gate_up, vals, s_rows, s_mma)
            mxfp8_rows._get_compiled_quantize_pack_ffn_shard(
                k, top_k, device_ordinal=0
            )(src, route_ids, route_weights, out_shard)
            quant_fn(src, vals, s_rows, s_mma)
            swiglu_fn(gate_up, vals, s_rows, s_mma)
            pack_fn(src, route_ids, route_weights, out_shard)
            pinned_fn(src, vals, s_rows, s_mma)
        assert compile_calls == 4
        assert observed_grids == [
            40 * mxfp8_rows._GRID_CTAS_PER_SM,
            40 * mxfp8_rows._GRID_CTAS_PER_SM,
            40 * mxfp8_rows._GRID_CTAS_PER_SM,
            40 * mxfp8_rows._GRID_CTAS_PER_SM,
            40 * mxfp8_rows._GRID_CTAS_PER_SM,
            40 * mxfp8_rows._GRID_CTAS_PER_SM,
            32 * mxfp8_rows._GRID_CTAS_PER_SM,
        ]

        # 3. After exiting limit_active_sm_count(40), retained closures return to 188 SMs.
        observed_grids.clear()
        quant_fn(src, vals, s_rows, s_mma)
        swiglu_fn(gate_up, vals, s_rows, s_mma)
        pack_fn(src, route_ids, route_weights, out_shard)
        assert observed_grids == [
            188 * mxfp8_rows._GRID_CTAS_PER_SM,
            188 * mxfp8_rows._GRID_CTAS_PER_SM,
            188 * mxfp8_rows._GRID_CTAS_PER_SM,
        ]
    finally:
        mxfp8_rows._get_compiled_mxfp8_rows_quant.cache_clear()
        mxfp8_rows._get_compiled_swiglu_mxfp8_rows_quant.cache_clear()
        mxfp8_rows._get_compiled_quantize_pack_ffn_shard.cache_clear()


def test_wo_mxfp8_passes_stream_to_get_active_sm_count_and_quant_cute_uses_active_sm_cpu(
    monkeypatch,
):
    """wo_mxfp8 forwards stream_int to get_active_sm_count and wo_quant_cute caps grid_x by active SMs."""
    seen_streams: list[object] = []

    def fake_green_ctx(_ordinal, *, stream=None):
        seen_streams.append(stream)
        return 44 if stream == 0xCAFE else None

    monkeypatch.setattr(_device_utils, "get_num_sm", lambda _dev: 188)
    monkeypatch.setattr(_device_utils, "_active_green_ctx_sm_count", fake_green_ctx)

    dev = torch.device("cuda", 0)
    assert not wo_mxfp8._should_use_exact_b16_wo(
        tokens=16, sm_count=int(wo_mxfp8.get_active_sm_count(dev, stream=None))
    )
    assert wo_mxfp8._should_use_exact_b16_wo(
        tokens=16, sm_count=int(wo_mxfp8.get_active_sm_count(dev, stream=0xCAFE))
    )
    assert seen_streams == [None, 0xCAFE]

    # Verify _wo_projection_inv_rope_mxfp8_fused_op forwards stream_int directly.
    recorded_calls: list[tuple[object, object]] = []
    monkeypatch.setattr(wo_mxfp8, "_cached_alpha_one", lambda _d: torch.ones(1))
    monkeypatch.setattr(
        wo_mxfp8,
        "quantize_wo_a_input_inv_rope_mxfp8",
        lambda *a, **kw: SimpleNamespace(),
    )

    def _capture_active_sm(device, *, stream=None):
        recorded_calls.append((device, stream))
        raise RuntimeError("stop-after-sm-query")

    monkeypatch.setattr(wo_mxfp8, "get_active_sm_count", _capture_active_sm)
    dummy = torch.empty((16, 4, 512), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="stop-after-sm-query"):
        wo_mxfp8._wo_projection_inv_rope_mxfp8_fused_op(
            dummy,
            torch.zeros(16, dtype=torch.int64),
            torch.zeros((16, 64), dtype=torch.float32),
            dummy,
            None,
            dummy,
            None,
            dummy,
            None,
            dummy,
            None,
            4,
            512,
            1024,
            4096,
            1,
            448,
            64,
            16,
            False,
            0xBEEF,
        )
    assert recorded_calls == [(dummy.device, 0xBEEF)]

    # Verify wo_projection._quant_cute dynamically caps grid_x under limit_active_sm_count(40).
    quant_grids: list[int] = []
    monkeypatch.setattr(
        wo_quant_cute,
        "b12x_compile",
        lambda *_a, **_kw: (lambda *raw_args: quant_grids.append(int(raw_args[-2]))),
    )
    monkeypatch.setattr(wo_quant_cute, "current_cuda_stream", lambda: 0)
    wo_quant_cute._get_compiled_wo_quant.cache_clear()
    try:
        launcher = wo_quant_cute._get_compiled_wo_quant(
            "grouped",
            2048,
            512,
            torch.bfloat16,
            True,
            512,
            448,
            64,
            torch.int64,
            torch.float32,
        )
        m_big = 2048
        src_t = SimpleNamespace(device=dev, data_ptr=lambda: 0)
        aux_t = SimpleNamespace(data_ptr=lambda: 0, numel=lambda: 64)
        launcher(src_t, aux_t, aux_t, aux_t, aux_t, aux_t, m_big)
        with kernel_resolution_guard("capture"), limit_active_sm_count(40):
            launcher(src_t, aux_t, aux_t, aux_t, aux_t, aux_t, m_big)
        assert quant_grids == [
            188 * wo_quant_cute._GRID_CTAS_PER_SM,
            40 * wo_quant_cute._GRID_CTAS_PER_SM,
        ]
    finally:
        wo_quant_cute._get_compiled_wo_quant.cache_clear()


# ---------------------------------------------------------------------------
# GPU parity, CUDAGraph replay, live autotune, and live limit_active_sm_count
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1024, 1536])
def test_wo_prefill_128x256_m1024_m1536_cuda_graph_parity_gpu(m):
    """WO Prefill128x256 at M=1024 and M=1536 matches FP32 reference with NaN-prefill under CUDAGraph."""
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability not in ((12, 0), (12, 1)):
        pytest.skip("WO Prefill128x256 GPU test requires SM120/SM121")

    groups, group_width, rank, hidden = 4, 4096, 1024, 5120
    torch.manual_seed(20261221 + m)
    src = (torch.randn((m, groups, group_width), device=device) * 0.1).bfloat16()
    w_a = (torch.randn((groups, rank, group_width), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((hidden, groups * rank), device=device) * 0.02).bfloat16()
    weights = wo_mxfp8.quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    ref_mid = torch.einsum("tgd,grd->tgr", src.float(), w_a.float()).reshape(
        m, groups * rank
    )
    ref = ref_mid @ w_b.float().T

    cfg_256 = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_b_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
        wo_a_prefill_variant="v15_241_dp",
        wo_b_prefill_variant="v15_241_dp",
    )
    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    plan = wo.plan(caps, override=cfg_256)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name=f"wo-256-m{m}",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        binding = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)

        # Warmup outside graph
        st.run(binding)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()

        # NaN-prefill + CUDAGraph capture & replay with zero allocations
        out.fill_(float("nan"))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st.run(binding)
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        alloc_before = torch.cuda.memory_allocated(device)
        g.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995


def test_wo_live_autotune_m1024_explores_128x256_and_replays_gpu(tmp_path):
    """Live PreparationSession(autotune=True) at M=1024 explores (128, 256) and replays cleanly."""
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability not in ((12, 0), (12, 1)):
        pytest.skip("WO autotune GPU test requires SM120/SM121")

    m, groups, group_width, rank, hidden = 1024, 4, 4096, 1024, 5120
    torch.manual_seed(20261222)
    src = (torch.randn((m, groups, group_width), device=device) * 0.1).bfloat16()
    w_a = (torch.randn((groups, rank, group_width), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((hidden, groups * rank), device=device) * 0.02).bfloat16()
    weights = wo_mxfp8.quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    ref_mid = torch.einsum("tgd,grd->tgr", src.float(), w_a.float()).reshape(
        m, groups * rank
    )
    ref = ref_mid @ w_b.float().T

    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    plan = wo.plan(caps)
    default_choices = [c for _, c in WO_TUNING.choices(plan.query, identity)]
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for c in default_choices
    )

    out_buf = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)

    def _prepare_call(st):
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        binding = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out_buf)
        return PreparedCall(run=lambda: st.run(binding), produce=lambda: src.copy_(src))

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=tmp_path,
        compile_workers=4,
        rounds=3,
        samples=1,
    ) as sess:
        sess.prepare(
            (
                plan.request(
                    name="wo-autotune-m1024",
                    prepare_call=_prepare_call,
                    benchmark_call=_prepare_call,
                ),
            )
        )
        st = plan.prepared.state
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        binding = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
        st.run(binding)
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st.run(binding)
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995


@pytest.mark.parametrize("m", [1, 16, 32])
def test_wo_plain_a16_tc_gemv_cuda_graph_parity_gpu(m):
    """Plain WO backend='a16_tc_gemv' matches FP32 reference with NaN-prefill under CUDAGraph."""
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability not in ((12, 0), (12, 1)):
        pytest.skip("Plain WO a16_tc_gemv GPU test requires SM120/SM121")

    groups, group_width, rank, hidden = 2, 4096, 1024, 5120
    torch.manual_seed(20261223 + m)
    src = (torch.randn((m, groups, group_width), device=device) * 0.1).bfloat16()
    w_a = (torch.randn((groups, rank, group_width), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((hidden, groups * rank), device=device) * 0.02).bfloat16()
    weights = wo_mxfp8.quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    ref_mid = torch.einsum("tgd,grd->tgr", src.float(), w_a.float()).reshape(
        m, groups * rank
    )
    ref = ref_mid @ w_b.float().T

    cfg_a16 = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=1,
        wo_a_warps=8 if m <= 8 else 4,
        wo_b_warps=8 if m <= 8 else 4,
    )
    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    plan = wo.plan(caps, override=cfg_a16)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name=f"wo-plain-a16-m{m}",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        binding = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
        st.run(binding)
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st.run(binding)
        torch.cuda.synchronize()
        out.fill_(float("nan"))
        alloc_before = torch.cuda.memory_allocated(device)
        g.replay()
        torch.cuda.synchronize()
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before
        assert torch.isfinite(out).all()
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995


def test_live_limit_active_sm_count_40_gpu():
    """Live limit_active_sm_count(40) propagates cleanly across relative_decode, relative_prefill, mxfp8_rows, and wo_mxfp8."""
    device = require_b12x()
    full_sms = torch.cuda.get_device_properties(device).multi_processor_count
    cap_sms = min(40, full_sms - 1) if full_sms > 1 else full_sms

    dec_caps = relative_decode.Caps(
        device=device,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        is_window=False,
        commit_ring=False,
        page_or_window=64,
        window_left=-1,
        rel_extent=64,
        max_batch=8,
        max_q_per_req=1,
    )
    pre_caps = relative_prefill.Caps(
        device=device,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        page_size=64,
        rel_extent=64,
        max_batch=4,
        max_total_q=256,
    )
    assert relative_decode.plan(dec_caps).query.sm_count == full_sms
    assert relative_prefill.plan(pre_caps).query.sm_count == full_sms

    # Warm all three mxfp8_rows kernels at full SM count first so the frozen-capture
    # limit_active_sm_count(cap_sms) block below proves zero KernelResolutionFrozenError.
    m, k = 64, 1024
    torch.manual_seed(20261224)
    src = (torch.randn((m, k), device=device) * 0.5).bfloat16()
    vals_full = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    s_rows_full = torch.empty((m, k // 32), dtype=torch.uint8, device=device)
    _, _, s_mma_full = wo_mxfp8.empty_mxfp8_rows_bases(
        m, k, num_groups=1, device=device, initialize_scales=True
    )
    mxfp8_rows.quantize_mxfp8_rows_cute(src, vals_full, s_rows_full, s_mma_full)

    gate_up = (torch.randn((m, 2 * k), device=device) * 0.5).bfloat16()
    vals_sg_full = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=device)
    s_rows_sg_full = torch.empty((m, k // 32), dtype=torch.uint8, device=device)
    s_mma_sg_full = torch.empty_like(s_mma_full)
    mxfp8_rows.swiglu_quantize_mxfp8_rows_cute(
        gate_up, vals_sg_full, s_rows_sg_full, s_mma_sg_full
    )

    top_k = 8
    total_bytes = k + k // 32 + 8 * top_k
    route_ids = torch.zeros((m, top_k), dtype=torch.int32, device=device)
    route_weights = torch.ones((m, top_k), dtype=torch.float32, device=device)
    out_shard_full = torch.zeros((m * total_bytes,), dtype=torch.uint8, device=device)
    mxfp8_rows.quantize_pack_ffn_shard_cute(
        src, route_ids, route_weights, out_shard_full
    )
    torch.cuda.synchronize()

    vals_cap = torch.empty_like(vals_full)
    s_rows_cap = torch.empty_like(s_rows_full)
    s_mma_cap = torch.empty_like(s_mma_full)
    vals_sg = torch.empty_like(vals_sg_full)
    s_rows_sg = torch.empty_like(s_rows_sg_full)
    s_mma_sg = torch.empty_like(s_mma_sg_full)
    out_shard_cap = torch.zeros_like(out_shard_full)

    with limit_active_sm_count(cap_sms):
        assert relative_decode.plan(dec_caps).query.sm_count == cap_sms
        assert relative_prefill.plan(pre_caps).query.sm_count == cap_sms
        with kernel_resolution_guard("capture"):
            mxfp8_rows.quantize_mxfp8_rows_cute(src, vals_cap, s_rows_cap, s_mma_cap)
            mxfp8_rows.swiglu_quantize_mxfp8_rows_cute(
                gate_up, vals_sg, s_rows_sg, s_mma_sg
            )
            mxfp8_rows.quantize_pack_ffn_shard_cute(
                src, route_ids, route_weights, out_shard_cap
            )
        torch.cuda.synchronize()

    torch.testing.assert_close(vals_cap.view(torch.uint8), vals_full.view(torch.uint8))
    torch.testing.assert_close(s_rows_cap, s_rows_full)
    torch.testing.assert_close(
        vals_sg.view(torch.uint8), vals_sg_full.view(torch.uint8)
    )
    torch.testing.assert_close(s_rows_sg, s_rows_sg_full)
    torch.testing.assert_close(out_shard_cap, out_shard_full)

    # Legacy fused inv-RoPE WO path (wo_mxfp8.py) under limit_active_sm_count(cap_sms)
    # at tokens=16 exercises the active-SM quantized-intermediate policy on GPU.
    inv_m, inv_g, inv_gw, inv_rank, inv_h = 16, 4, 512, 1024, 4096
    torch.manual_seed(20261225)
    o_inv = (torch.randn((inv_m, inv_g, 512), device=device) * 0.1).bfloat16()
    pos_inv = torch.arange(inv_m, device=device, dtype=torch.int64)
    cos_sin_inv = torch.randn((inv_m, 64), device=device, dtype=torch.float32) * 0.25
    w_a_inv = (torch.randn((inv_g, inv_rank, inv_gw), device=device) * 0.02).bfloat16()
    w_b_inv = (torch.randn((inv_h, inv_g * inv_rank), device=device) * 0.02).bfloat16()
    weights_inv = wo_mxfp8.quantize_wo_projection_weights_mxfp8_torch(w_a_inv, w_b_inv)
    with limit_active_sm_count(cap_sms):
        out_inv_cap = wo_mxfp8.wo_projection_inv_rope_mxfp8(
            o_inv,
            pos_inv,
            cos_sin_inv,
            weights_inv,
            heads_per_group=1,
            nope_dim=448,
            rope_dim=64,
        )
        torch.cuda.synchronize()
    assert torch.isfinite(out_inv_cap).all()
    out_inv_full = wo_mxfp8.wo_projection_inv_rope_mxfp8(
        o_inv,
        pos_inv,
        cos_sin_inv,
        weights_inv,
        heads_per_group=1,
        nope_dim=448,
        rope_dim=64,
    )
    torch.cuda.synchronize()
    cos_inv = torch.nn.functional.cosine_similarity(
        out_inv_cap.float().flatten(), out_inv_full.float().flatten(), dim=0
    ).item()
    assert cos_inv > 0.999
