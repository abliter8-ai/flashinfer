"""CPU contract and CUDA-graph parity tests for low-SM MXFP8 prefill defaults."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x import gemm
from b12x._lib.dense_gemm.policy import (
    _select_default_dense_gemm_plan,
    _select_mxfp8_tile_k,
    _use_low_sm_mxfp8_large_prefill_bk64,
)
from b12x.gemm.mxfp8_linear._kernel import pack_mxfp8_linear_weight
from b12x.gemm._tuning import TUNING as DENSE_TUNING
from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING
from b12x.preparation import (
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
    detect_device,
)

from ..conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


def _mxfp8_query(
    m: int,
    n: int,
    k: int,
    *,
    expected_m: int | None = None,
    batch: int = 1,
    recipe: str = "mxfp8",
    autotune_effort: str = "off",
) -> gemm.DenseGemmQuery:
    return gemm.DenseGemmQuery(
        recipe=recipe,
        entry_point="gemm.blockscaled.mm" if recipe == "mxfp8" else "gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=batch,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode="provided",
        alpha_mode="tensor" if recipe == "tensor_fp8" else "unit",
        expected_m=expected_m,
        workspace_form="provided",
        workspace_nbytes=0,
        autotune_effort=autotune_effort,
    )


def _assert_dense_contract(
    query: gemm.DenseGemmQuery,
    device: DeviceIdentity,
) -> gemm.DenseGemmConfig:
    cfg = DENSE_TUNING.default_config(query, device)
    DENSE_TUNING.validate_config(query, cfg, device)
    DENSE_TUNING.parameter_space(query, device).validate(
        DENSE_TUNING.config_payload(cfg)
    )
    for effort in ("off", "default", "audit"):
        active = replace(query, autotune_effort=effort)
        choices = {cand for _, cand in DENSE_TUNING.choices(active, device)}
        assert cfg in choices, (effort, device, query, cfg)
        if effort == "off":
            assert choices == {cfg}
    return cfg


@pytest.mark.parametrize(
    ("expected_m", "n", "k", "want_tile_n", "want_unroll", "want_raster"),
    [
        # 1024 <= expected_m < 1536: wave-tail guarded shapes (N=2048, N=8192 K<=8192) retain (128, 128);
        # well-aligned shapes (N=4096, 6144, or N=8192 K>8192) select (128, 256) unswizzled.
        (1024, 2048, 2048, 128, True, False),
        (1024, 2048, 4096, 128, True, False),
        (1024, 4096, 4096, 256, True, False),
        (1024, 6144, 2048, 256, True, False),
        (1024, 8192, 4096, 128, True, False),
        (1024, 8192, 10240, 128, True, False),
        # 1536 <= expected_m <= 2048: N < 1024 or wave-tail guarded shapes
        # (M=1536 N=1536; M=2048 N=1024/4096 K<=8192) retain (128, 128);
        # (128, 256) unswizzled otherwise.
        (1536, 1024, 2048, 256, True, False),
        (1536, 1536, 4096, 128, True, False),
        (1536, 2048, 5120, 256, True, False),
        (2048, 1024, 4096, 128, True, False),
        (2048, 1536, 4096, 256, True, False),
        (2048, 2048, 8192, 256, True, False),
        (2048, 4096, 8192, 128, True, False),
        (2048, 4096, 10240, 256, True, False),
        (2048, 5120, 12288, 256, True, False),
        # 3072 <= expected_m < 4096: (128, 128) for N < 1024; (128, 256) swizzled for N >= 1024.
        (3072, 512, 4096, 128, False, False),
        (3072, 1536, 2560, 256, True, True),
        (3072, 2048, 4096, 256, True, True),
        (3072, 2048, 6144, 256, True, True),
        (3072, 2048, 8192, 256, True, True),
        (3072, 4096, 6144, 256, True, True),
        (3072, 5120, 8192, 256, True, True),
        # expected_m >= 4096: (128, 128) for N < 1024 or 48-SM wave-tail guard; (128, 256) swizzled otherwise.
        (4096, 512, 4096, 128, False, False),
        (4096, 1024, 2048, 256, True, True),
        (4096, 1536, 4096, 256, True, True),
        (4096, 2048, 2048, 128, True, True),
        (4096, 2048, 4096, 128, False, False),
        (4096, 2048, 6144, 256, True, True),
        (4096, 2048, 8192, 256, True, True),
        (4096, 2048, 12288, 256, True, True),
        (4096, 3792, 8192, 256, True, True),
        (4096, 4096, 8192, 256, True, True),
        (4096, 4096, 16384, 256, True, True),
        (4096, 5120, 17408, 256, True, True),
        (8192, 2048, 4096, 256, True, True),
        (8192, 2048, 6144, 256, True, True),
        (8192, 2048, 8192, 256, True, True),
        (8192, 5120, 8192, 256, True, True),
    ],
)
def test_low_sm_mxfp8_prefill_bk64_defaults_and_unroll_policy(
    expected_m: int,
    n: int,
    k: int,
    want_tile_n: int,
    want_unroll: bool,
    want_raster: bool,
) -> None:
    assert _use_low_sm_mxfp8_large_prefill_bk64(expected_m, n, k, GB10.sm_count)
    q = _mxfp8_query(expected_m, n, k, expected_m=expected_m)
    cfg = _assert_dense_contract(q, GB10)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, want_tile_n, 64)
    assert cfg.large_m_unroll is want_unroll
    assert cfg.preserve_raster is want_raster

    # M-independence within a fixed expected_m regime.
    for live_m in (128, 512, expected_m):
        plan = _select_default_dense_gemm_plan(
            live_m, n, k, GB10.sm_count, is_mxfp8=True, expected_m=expected_m
        )
        assert plan.mma_tiler_mn == (128, 128)
        assert _select_mxfp8_tile_k(live_m, n, k, expected_m, GB10.sm_count) == 64


@pytest.mark.parametrize(
    ("expected_m", "n", "k", "batch", "want_tile_n", "want_tile_k"),
    [
        # Below expected_m=1024 lower bound.
        (512, 2048, 4096, 1, None, 128),
        (768, 4096, 4096, 1, None, 128),
        # Below k=2048 lower bound.
        (1024, 4096, 1024, 1, None, None),
        (4096, 4096, 1536, 1, None, None),
        (4096, 4096, 1984, 1, None, None),
        # N bounds at M=1024 (N < 2048; N=1024 promotes to 128x256, N=1792 stays wave-tail guarded) and M=2048 (N < 1024).
        (1024, 1024, 4096, 1, 256, 64),
        (1024, 1792, 4096, 1, None, 128),
        (2048, 512, 4096, 1, None, 128),
        # Narrow N < 512 at M >= 3072.
        (4096, 264, 4608, 1, None, 128),
        (4096, 384, 4096, 1, None, 128),
        # Odd N-tile count (swizzle_size=1) on all u0r0-swizzled bands: excluded from
        # (128, 128) BK64, promoted to SM121 Prefill128x256 (128, 256, 64).
        (2048, 4224, 10240, 1, 256, 64),
        (2560, 2176, 4096, 1, 256, 64),
        (2560, 2176, 7168, 1, 256, 64),
        (3072, 2176, 5120, 1, 256, 64),
        (3072, 2176, 8192, 1, 256, 64),
        (4096, 2176, 5120, 1, 256, 64),
        (8192, 2176, 5120, 1, 256, 64),
        # Deep K > 8192: excluded from (128, 128) BK64; promoted to (128, 256, 64) for
        # M >= 1024 and N >= 1024 outside wave-tail guards, BK128 otherwise.
        (2048, 4352, 10240, 1, 256, 64),
        (2048, 4096, 18432, 1, 256, 64),
        (4096, 3792, 10240, 1, 256, 64),
        (4096, 3280, 10240, 1, 256, 64),
        (4096, 1024, 10240, 1, 256, 64),
        (4096, 768, 10240, 1, None, 128),
        (1024, 4096, 12288, 1, 256, 64),
        (4096, 4096, 18432, 1, 256, 64),
        # Newly broadened bands stay excluded for grouped batch > 1.
        (4096, 1024, 4096, 4, None, None),
        (4096, 4096, 8192, 4, None, None),
    ],
)
def test_low_sm_mxfp8_prefill_bk64_excludes_unqualified_boundaries(
    expected_m: int,
    n: int,
    k: int,
    batch: int,
    want_tile_n: int | None,
    want_tile_k: int | None,
) -> None:
    assert not _use_low_sm_mxfp8_large_prefill_bk64(
        expected_m, n, k, GB10.sm_count, batch=batch
    )
    if want_tile_k is not None:
        q = _mxfp8_query(expected_m, n, k, expected_m=expected_m)
        cfg = _assert_dense_contract(q, GB10)
        if want_tile_n is not None:
            assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (
                128,
                want_tile_n,
                want_tile_k,
            )
        else:
            assert cfg.tile_n != 256
            assert cfg.tile_k == want_tile_k


@pytest.mark.parametrize("device", (SM120_170, SM120_188, SM103))
@pytest.mark.parametrize(
    ("expected_m", "n", "k", "want_tile", "want_tk"),
    [
        (1024, 2048, 4096, (64, 128), 128),
        (2048, 1536, 4096, (128, 64), 128),
        (4096, 2048, 4096, (128, 64), 128),
        (4096, 2048, 8192, (128, 64), 128),
        (4096, 4096, 8192, (128, 64), 128),
        (8192, 2048, 6144, (128, 64), 128),
    ],
)
def test_high_sm_and_sm103_defaults_remain_unchanged(
    device: DeviceIdentity,
    expected_m: int,
    n: int,
    k: int,
    want_tile: tuple[int, int],
    want_tk: int,
) -> None:
    assert not _use_low_sm_mxfp8_large_prefill_bk64(expected_m, n, k, device.sm_count)
    q = _mxfp8_query(expected_m, n, k, expected_m=expected_m)
    cfg = DENSE_TUNING.default_config(q, device)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (*want_tile, want_tk)


def test_grouped_batch_and_tensor_fp8_preserve_legacy_window_only() -> None:
    # Existing expected_m >= 4096, n >= 3072, 2048 <= k <= 6144 window stays active
    # for grouped batch > 1 and tensor_fp8 (plain_fp8=True).
    assert _use_low_sm_mxfp8_large_prefill_bk64(
        4096, 4096, 4096, GB10.sm_count, batch=4
    )
    q_legacy_grouped = _mxfp8_query(4096, 4096, 4096, expected_m=4096, batch=4)
    cfg_legacy_grouped = _assert_dense_contract(q_legacy_grouped, GB10)
    assert (
        cfg_legacy_grouped.tile_m,
        cfg_legacy_grouped.tile_n,
        cfg_legacy_grouped.tile_k,
    ) == (128, 128, 64)
    assert not cfg_legacy_grouped.large_m_unroll

    for expected_m, n, k, want_tile, want_tk in (
        (2048, 2048, 8192, (128, 128), 128),
        (4096, 2048, 6144, (64, 128), 128),
    ):
        q_grouped = _mxfp8_query(expected_m, n, k, expected_m=expected_m, batch=4)
        cfg_grouped = _assert_dense_contract(q_grouped, GB10)
        assert (cfg_grouped.tile_m, cfg_grouped.tile_n, cfg_grouped.tile_k) == (
            *want_tile,
            want_tk,
        )
        assert not cfg_grouped.large_m_unroll
    assert _use_low_sm_mxfp8_large_prefill_bk64(
        4096, 4096, 4096, GB10.sm_count, plain_fp8=True
    )
    q_legacy_tfp8 = _mxfp8_query(4096, 4096, 4096, expected_m=4096, recipe="tensor_fp8")
    cfg_legacy_tfp8 = _assert_dense_contract(q_legacy_tfp8, GB10)
    assert (cfg_legacy_tfp8.tile_m, cfg_legacy_tfp8.tile_n, cfg_legacy_tfp8.tile_k) == (
        128,
        128,
        64,
    )

    # Newly broadened single-batch MXFP8 bands do not alter tensor_fp8 defaults.
    for expected_m, n, k, want_tile, want_tk in (
        (2048, 2048, 8192, (128, 128), 128),
        (4096, 2048, 6144, (64, 128), 128),
        (4096, 4096, 8192, (128, 128), 128),
    ):
        assert not _use_low_sm_mxfp8_large_prefill_bk64(
            expected_m, n, k, GB10.sm_count, plain_fp8=True
        )
        assert (
            _select_mxfp8_tile_k(
                expected_m, n, k, expected_m, GB10.sm_count, plain_fp8=True
            )
            == want_tk
        )
        q_tfp8 = _mxfp8_query(
            expected_m, n, k, expected_m=expected_m, recipe="tensor_fp8"
        )
        cfg_tfp8 = _assert_dense_contract(q_tfp8, GB10)
        assert (cfg_tfp8.tile_m, cfg_tfp8.tile_n, cfg_tfp8.tile_k) == (
            *want_tile,
            want_tk,
        )


def test_expected_m_none_and_block_fp8_remain_unchanged_on_low_sm() -> None:
    for live_m in (1024, 4096, 8192):
        assert not _use_low_sm_mxfp8_large_prefill_bk64(None, 2048, 8192, GB10.sm_count)
        assert _select_mxfp8_tile_k(live_m, 2048, 8192, None, GB10.sm_count) == 128
        plan_bfp8 = _select_default_dense_gemm_plan(
            live_m,
            2048,
            8192,
            GB10.sm_count,
            is_mxfp8=True,
            block_fp8=True,
            expected_m=live_m,
        )
        assert plan_bfp8.mma_tiler_mn == (64, 128)


def test_default_config_membership_with_mismatched_max_rows_and_blockscaled() -> None:
    for max_rows, expected_m, n, k in (
        (128, 4096, 2048, 2048),
        (128, 4096, 2048, 8192),
        (256, 2048, 1536, 4096),
        (4096, 1024, 2048, 4096),
        (4096, 2048, 4096, 10240),
    ):
        q = _mxfp8_query(max_rows, n, k, expected_m=expected_m)
        _assert_dense_contract(q, GB10)

    for num_tokens, n, k in (
        (1024, 2048, 4096),
        (2048, 1536, 4096),
        (2048, 4096, 10240),
        (3072, 2048, 6144),
        (4096, 2048, 8192),
        (4096, 2176, 5120),
    ):
        for effort in ("off", "default", "audit"):
            bq = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=num_tokens,
                in_features=k,
                padded_in_features=k,
                out_features=n,
                expected_m=num_tokens,
                autotune_effort=effort,
            )
            bcfg = BS_TUNING.default_config(bq, GB10)
            BS_TUNING.validate_config(bq, bcfg, GB10)
            bchoices = {cand for _, cand in BS_TUNING.choices(bq, GB10)}
            assert bcfg in bchoices


@pytest.mark.parametrize(
    ("m", "n", "k", "want_tile_n", "want_unroll", "want_raster"),
    [
        (1024, 2048, 4096, 128, True, False),
        (2048, 1536, 4096, 256, True, False),
        (2048, 4096, 10240, 256, True, False),
        (3072, 2048, 6144, 256, True, True),
        (4096, 2048, 2048, 128, True, True),
        (4096, 2048, 8192, 256, True, True),
        (8192, 2048, 6144, 256, True, True),
    ],
)
def test_sm121_mxfp8_prefill_default_cudagraph_and_fp32_parity(
    m: int,
    n: int,
    k: int,
    want_tile_n: int,
    want_unroll: bool,
    want_raster: bool,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1) or identity.sm_count > 64:
        pytest.skip(
            "low-SM SM121 MXFP8 prefill default test requires SM121 sm_count <= 64"
        )

    query = _mxfp8_query(m, n, k, expected_m=m, autotune_effort="off")
    default_cfg = DENSE_TUNING.default_config(query, identity)
    assert (default_cfg.tile_m, default_cfg.tile_n, default_cfg.tile_k) == (
        128,
        want_tile_n,
        64,
    )
    assert default_cfg.large_m_unroll is want_unroll
    assert default_cfg.preserve_raster is want_raster

    gen = torch.Generator(device=device)
    gen.manual_seed(20261212 + m + n + k)
    a_vals = (torch.randn((m, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    b_vals = (torch.randn((n, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    a_scales = torch.randint(
        125, 130, (m, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    b_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    a = pack_mxfp8_linear_weight(a_vals, a_scales).weight
    b = pack_mxfp8_linear_weight(b_vals, b_scales).weight

    out_eager = torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16, device=device)
    out_graph = torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16, device=device)
    workspace = torch.empty((0,), dtype=torch.float32, device=device)

    plan = gemm.plan(query)
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="default_sm121_prefill",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            a.values.view(m, k, 1),
                            a.scale_mma,
                            b.values.view(n, k, 1),
                            b.scale_mma,
                            None,
                            out_eager,
                            workspace,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(
                            a.values,
                            a.scale_mma,
                            b.values,
                            b.scale_mma,
                            out_eager,
                            workspace,
                        ),
                    ),
                ),
            )
        )

        gemm.mm(
            (a.values.view(m, k, 1), a.scale_mma),
            (b.values.view(n, k, 1), b.scale_mma),
            out=out_eager,
            workspace=workspace,
            plan=plan,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gemm.mm(
                (a.values.view(m, k, 1), a.scale_mma),
                (b.values.view(n, k, 1), b.scale_mma),
                out=out_graph,
                workspace=workspace,
                plan=plan,
            )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_graph).all()
        torch.testing.assert_close(out_graph, out_eager, atol=0.0, rtol=0.0)

    sample_rows = torch.tensor(
        [0, 1, 63, 127, 128, m // 2, m - 2, m - 1], device=device
    )

    def _deq(values_2d: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
        rows_cnt = values_2d.shape[0]
        scale_f32 = scales_u8.view(torch.float8_e8m0fnu).to(torch.float32)
        return (
            values_2d.to(torch.float32).reshape(rows_cnt, k // 32, 32)
            * scale_f32.unsqueeze(-1)
        ).reshape(rows_cnt, k)

    a_deq = _deq(
        a.values.reshape(m, k).index_select(0, sample_rows),
        a_scales.index_select(0, sample_rows),
    )
    b_deq = _deq(b.values.reshape(n, k), b_scales)
    ref = (a_deq @ b_deq.T).to(torch.bfloat16)
    actual = out_graph.squeeze(-1).index_select(0, sample_rows)
    torch.testing.assert_close(actual, ref, atol=2.0, rtol=2e-2)


@pytest.mark.parametrize("device", (GB10, SM120_188, SM103))
@pytest.mark.parametrize(
    ("max_rows", "expected_m", "n", "k", "want_tile"),
    [
        (1536, 1536, 4224, 8256, (64, 128)),
        (2048, 2048, 4096, 1984, (64, 128)),
        (1, None, 32, 64, (16, 64)),
        (32, 32, 1024, 192, (64, 64)),
        (1, 1, 4096, 576, (16, 64)),
        (16, 16, 4096, 576, (32, 128)),
        (512, 512, 4096, 576, (64, 128)),
        (2048, 2048, 4096, 576, (128, 128)),
    ],
)
def test_k64_only_mxfp8_defaults_select_valid_bk64_tile_across_archs(
    device: DeviceIdentity,
    max_rows: int,
    expected_m: int | None,
    n: int,
    k: int,
    want_tile: tuple[int, int],
) -> None:
    q = _mxfp8_query(max_rows, n, k, expected_m=expected_m)
    q = replace(q, entry_point="gemm.mm")
    cfg = _assert_dense_contract(q, device)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (*want_tile, 64)
    assert cfg.swap_ab is False


@pytest.mark.parametrize("device", (GB10, SM120_188, SM103))
@pytest.mark.parametrize("k", (1984, 576))
@pytest.mark.parametrize("tile", ((16, 64), (32, 64)))
def test_k64_only_mxfp8_explicit_short_m_override_validates_and_is_reachable(
    device: DeviceIdentity,
    k: int,
    tile: tuple[int, int],
) -> None:
    q = replace(
        _mxfp8_query(16, 4096, k, expected_m=None),
        entry_point="gemm.mm",
        overrides={"mma_tiler_mn": tile},
    )
    cfg = _assert_dense_contract(q, device)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (*tile, 64)
    assert cfg.swap_ab is False

    # K divisible by 128 still requires a 128-row tile for MXFP8 BK64 staging.
    q_k128 = replace(
        _mxfp8_query(16, 4096, 4096, expected_m=None),
        entry_point="gemm.mm",
        overrides={"mma_tiler_mn": tile, "_tile_k_override": 64},
    )
    bad_cfg = replace(cfg, tile_k=64)
    with pytest.raises(ValueError, match="128-row tile"):
        DENSE_TUNING.validate_config(q_k128, bad_cfg, device)


def test_large_m_unroll_override_false_clears_automatic_preserve_raster() -> None:
    base = replace(
        _mxfp8_query(4096, 1024, 2048, expected_m=4096),
        entry_point="gemm.mm",
    )
    base_cfg = _assert_dense_contract(base, GB10)
    assert base_cfg.large_m_unroll is True
    assert base_cfg.preserve_raster is True

    overridden = replace(base, overrides={"_large_m_unroll_override": False})
    cfg = _assert_dense_contract(overridden, GB10)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 128, 64)
    assert cfg.large_m_unroll is False
    assert cfg.preserve_raster is False

    contradictory = replace(
        base,
        overrides={
            "_large_m_unroll_override": False,
            "_preserve_raster_override": True,
        },
    )
    bad_cfg = DENSE_TUNING.default_config(contradictory, GB10)
    with pytest.raises(ValueError, match="preserve_raster=True"):
        DENSE_TUNING.validate_config(contradictory, bad_cfg, GB10)


@pytest.mark.parametrize(
    (
        "device",
        "recipe",
        "max_rows",
        "expected_m",
        "n",
        "k",
        "want_tile",
        "want_tk",
        "want_swap",
    ),
    [
        (GB10, "mxfp8", 32, 2048, 4224, 10240, (128, 128), 128, False),
        (GB10, "mxfp8", 32, 128, 4096, 4096, (128, 64), 128, False),
        (GB10, "tensor_fp8", 32, 128, 4096, 4096, (128, 64), 128, False),
        (GB10, "block_fp8", 32, 128, 1024, 8192, (128, 128), 128, False),
        (GB10, "mxfp8", 8, None, 5121, 4096, (128, 16), 128, True),
        (GB10, "mxfp8", 256, 8, 4096, 4096, (16, 128), 128, False),
        (SM120_188, "mxfp8", 4096, 128, 4096, 8256, (32, 128), 64, False),
    ],
)
def test_effective_row_geometry_and_swapped_store_membership(
    device: DeviceIdentity,
    recipe: str,
    max_rows: int,
    expected_m: int | None,
    n: int,
    k: int,
    want_tile: tuple[int, int],
    want_tk: int,
    want_swap: bool,
) -> None:
    q = replace(
        _mxfp8_query(max_rows, n, k, expected_m=expected_m, recipe=recipe),
        entry_point="gemm.mm",
    )
    cfg = _assert_dense_contract(q, device)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (*want_tile, want_tk)
    assert cfg.swap_ab is want_swap


def test_sm121_mxfp8_k64_only_default_cudagraph_and_fp32_parity() -> None:
    from b12x._lib.intrinsics.reference import swizzle_block_scale

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.sm_count > 64:
        pytest.skip("low-SM SM121 MXFP8 K64-only default test requires sm_count <= 64")

    m, n, k = 1536, 4224, 8256
    torch.manual_seed(40801)
    a_codes = (torch.randn(m, k, device=device) * 0.25).to(torch.float8_e4m3fn)
    b_codes = (torch.randn(n, k, device=device) * 0.25).to(torch.float8_e4m3fn)
    a_scales = torch.randint(124, 130, (m, k // 32), device=device, dtype=torch.uint8)
    b_scales = torch.randint(124, 130, (n, k // 32), device=device, dtype=torch.uint8)
    a_vals = a_codes.view(m, k, 1)
    b_vals = b_codes.view(n, k, 1)
    a_sf = swizzle_block_scale(a_scales.view(torch.float8_e8m0fnu).unsqueeze(0))
    b_sf = swizzle_block_scale(b_scales.view(torch.float8_e8m0fnu).unsqueeze(0))

    out_eager = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)
    out_graph = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)
    workspace = torch.empty((0,), device=device, dtype=torch.float32)

    q = replace(_mxfp8_query(m, n, k, expected_m=m), entry_point="gemm.mm")
    plan = gemm.plan(q)
    with PreparationSession(device=device, autotune=False) as sess:
        sess.prepare(
            (
                plan.request(
                    name="k64_only_default",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            a_vals,
                            a_sf,
                            b_vals,
                            b_sf,
                            None,
                            out_eager,
                            workspace,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(
                            a_vals,
                            a_sf,
                            b_vals,
                            b_sf,
                            out_eager,
                            workspace,
                        ),
                    ),
                ),
            )
        )
        cfg = plan.selection.config
        assert (cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.swap_ab) == (
            64,
            128,
            64,
            False,
        )
        sess.freeze()

        gemm.mm(
            (a_vals, a_sf),
            (b_vals, b_sf),
            out=out_eager,
            workspace=workspace,
            plan=plan,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gemm.mm(
                (a_vals, a_sf),
                (b_vals, b_sf),
                out=out_graph,
                workspace=workspace,
                plan=plan,
            )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()
        assert torch.isfinite(out_graph).all()
        torch.testing.assert_close(out_graph, out_eager, atol=0.0, rtol=0.0)

    sample_rows = torch.tensor(
        [0, 1, 63, 127, 128, m // 2, m - 2, m - 1], device=device
    )

    def _deq(values_2d: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
        rows_cnt = values_2d.shape[0]
        scale_f32 = scales_u8.view(torch.float8_e8m0fnu).to(torch.float32)
        return (
            values_2d.to(torch.float32).reshape(rows_cnt, k // 32, 32)
            * scale_f32.unsqueeze(-1)
        ).reshape(rows_cnt, k)

    a_deq = _deq(
        a_codes.index_select(0, sample_rows),
        a_scales.index_select(0, sample_rows),
    )
    b_deq = _deq(b_codes, b_scales)
    ref = (a_deq @ b_deq.T).to(torch.bfloat16)
    actual = out_graph.squeeze(-1).index_select(0, sample_rows)
    torch.testing.assert_close(actual, ref, atol=2.0, rtol=2e-2)


def test_split_k_slices_override_clears_automatic_preserve_raster() -> None:
    """_split_k_slices_override != 1 clears automatic preserve_raster while _split_k_slices_override == 1 preserves it."""
    from b12x.gemm._preparation import _default_lowering

    base = replace(
        _mxfp8_query(128, 2048, 2048, expected_m=4096),
        entry_point="gemm.mm",
    )
    q_sk1 = replace(base, overrides={"_split_k_slices_override": 1})
    low_sk1 = _default_lowering(q_sk1, GB10)
    assert low_sk1.policy.split_k_slices == 1
    assert low_sk1.policy.preserve_raster is True
    cfg_sk1 = _assert_dense_contract(q_sk1, GB10)
    assert cfg_sk1.split_k_slices == 1

    q_sk2 = replace(base, overrides={"_split_k_slices_override": 2})
    low_sk2 = _default_lowering(q_sk2, GB10)
    assert low_sk2.policy.split_k_slices == 2
    assert low_sk2.policy.preserve_raster is False
    cfg_sk2 = _assert_dense_contract(q_sk2, GB10)
    assert cfg_sk2.split_k_slices == 2


@pytest.mark.parametrize("dev", [SM120_188, SM103])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_mxfp8_bk64_force_unroll_uses_effective_query_sm_count(
    dev: DeviceIdentity, effort: str
) -> None:
    """Effective query.sm_count governs bk64_force_unroll while keeping tile_n=256 reachable."""
    q = replace(
        _mxfp8_query(
            m=1024,
            n=4096,
            k=4096,
            expected_m=4096,
            autotune_effort=effort,
        ),
        sm_count=48,
    )
    cfg = DENSE_TUNING.default_config(q, dev)
    assert cfg.tile_n == 128
    DENSE_TUNING.validate_config(q, cfg, dev)
    choices = [c for _, c in DENSE_TUNING.choices(q, dev)]
    assert cfg in choices
    cand_256 = replace(
        cfg,
        tile_m=128,
        tile_n=256,
        tile_k=64,
        split_k_slices=1,
        programmatic_serialization=False,
        evict_first=False,
    )
    DENSE_TUNING.validate_config(q, cand_256, dev)
    if effort == "off":
        assert choices == [cfg]
    else:
        assert any(c.tile_n == 256 for c in choices)


def test_expected_m_smaller_than_max_rows_preserves_physical_row_scheduling_flags() -> (
    None
):
    """Correctness-sensitive scheduling flags cover physical max_rows even when expected_m is smaller."""
    from b12x.gemm._preparation import _default_lowering

    # M=256, expected_m=8, N=4096, K=4096 -> (16, 128, 128) spans 512 output tiles across 48 SMs;
    # single_work_tile_per_cta must be False so persistent CTAs cover every row.
    q_m256 = replace(
        _mxfp8_query(256, 4096, 4096, expected_m=8),
        entry_point="gemm.mm",
    )
    low_m256 = _default_lowering(q_m256, GB10)
    assert (low_m256.mma_tiler_mn, low_m256.tile_k) == ((16, 128), 128)
    assert low_m256.policy.single_work_tile_per_cta is False
    assert low_m256.policy.direct_one_m_tile_scheduler is False
    assert low_m256.policy.use_m1_non_tma is False
    assert low_m256.policy.split_k_slices == 1
    _assert_dense_contract(q_m256, GB10)

    # M=8, expected_m=1, N=1024, K=1984 -> (16, 64, 64) has 8 physical rows;
    # use_m1_non_tma and direct_one_m_tile_scheduler must be False so rows 1..7 are written.
    q_m8 = replace(
        _mxfp8_query(8, 1024, 1984, expected_m=1),
        entry_point="gemm.mm",
    )
    low_m8 = _default_lowering(q_m8, GB10)
    assert (low_m8.mma_tiler_mn, low_m8.tile_k) == ((16, 64), 64)
    assert low_m8.policy.direct_one_m_tile_scheduler is False
    assert low_m8.policy.use_m1_non_tma is False
    assert low_m8.policy.split_k_slices == 1
    _assert_dense_contract(q_m8, GB10)

    # Physical M=1, expected_m=1 retains the single-row non-TMA specialization.
    q_m1 = replace(
        _mxfp8_query(1, 1024, 1984, expected_m=1),
        entry_point="gemm.mm",
    )
    low_m1 = _default_lowering(q_m1, GB10)
    assert low_m1.policy.direct_one_m_tile_scheduler is True
    assert low_m1.policy.use_m1_non_tma is True


@pytest.mark.parametrize(
    ("m", "expected_m", "n", "k", "want_tile", "want_tk"),
    [
        (256, 8, 4096, 4096, (16, 128), 128),
        (8, 1, 1024, 1984, (16, 64), 64),
    ],
)
def test_sm121_mxfp8_expected_m_smaller_than_max_rows_all_row_parity(
    m: int,
    expected_m: int,
    n: int,
    k: int,
    want_tile: tuple[int, int],
    want_tk: int,
) -> None:
    """Every physical row 0..M-1 matches FP32 reference with NaN-initialized output when expected_m < max_rows."""
    from b12x._lib.intrinsics.reference import swizzle_block_scale

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.sm_count > 64:
        pytest.skip(
            "low-SM SM121 MXFP8 expected_m < max_rows test requires sm_count <= 64"
        )

    torch.manual_seed(40900 + m + expected_m)
    a_codes = (torch.randn(m, k, device=device) * 0.25).to(torch.float8_e4m3fn)
    b_codes = (torch.randn(n, k, device=device) * 0.25).to(torch.float8_e4m3fn)
    a_scales = torch.randint(124, 130, (m, k // 32), device=device, dtype=torch.uint8)
    b_scales = torch.randint(124, 130, (n, k // 32), device=device, dtype=torch.uint8)
    a_vals = a_codes.view(m, k, 1)
    b_vals = b_codes.view(n, k, 1)
    a_sf = swizzle_block_scale(a_scales.view(torch.float8_e8m0fnu).unsqueeze(0))
    b_sf = swizzle_block_scale(b_scales.view(torch.float8_e8m0fnu).unsqueeze(0))

    out_eager = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)
    out_graph = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)
    workspace = torch.empty((0,), device=device, dtype=torch.float32)

    q = replace(_mxfp8_query(m, n, k, expected_m=expected_m), entry_point="gemm.mm")
    plan = gemm.plan(q)
    with PreparationSession(device=device, autotune=False) as sess:
        sess.prepare(
            (
                plan.request(
                    name=f"mxfp8_m{m}_em{expected_m}",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            a_vals,
                            a_sf,
                            b_vals,
                            b_sf,
                            None,
                            out_eager,
                            workspace,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(a_vals, a_sf, b_vals, b_sf, out_eager, workspace),
                    ),
                ),
            )
        )
        cfg = plan.selection.config
        assert (cfg.tile_m, cfg.tile_n, cfg.tile_k, cfg.swap_ab) == (
            *want_tile,
            want_tk,
            False,
        )
        sess.freeze()

        out_eager.fill_(float("nan"))
        gemm.mm(
            (a_vals, a_sf),
            (b_vals, b_sf),
            out=out_eager,
            workspace=workspace,
            plan=plan,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_eager).all()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gemm.mm(
                (a_vals, a_sf),
                (b_vals, b_sf),
                out=out_graph,
                workspace=workspace,
                plan=plan,
            )
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()
        assert torch.isfinite(out_graph).all()
        torch.testing.assert_close(out_graph, out_eager, atol=0.0, rtol=0.0)

    def _deq(values_2d: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
        rows_cnt = values_2d.shape[0]
        scale_f32 = scales_u8.view(torch.float8_e8m0fnu).to(torch.float32)
        return (
            values_2d.to(torch.float32).reshape(rows_cnt, k // 32, 32)
            * scale_f32.unsqueeze(-1)
        ).reshape(rows_cnt, k)

    ref = (_deq(a_codes, a_scales) @ _deq(b_codes, b_scales).T).to(torch.bfloat16)
    torch.testing.assert_close(out_graph.squeeze(-1), ref, atol=2.0, rtol=2e-2)


@pytest.mark.parametrize(
    ("sm_count", "generalize_mxfp8_split_k"),
    [
        (188, True),
        (48, False),
    ],
)
@pytest.mark.parametrize(
    ("m", "want_single_work_tile", "want_split_k"),
    [
        (15, True, 4),
        (16, False, 4),
        (17, False, 1),
    ],
)
def test_split_k_candidate_boundary_m15_m16_m17_with_expected_m8(
    sm_count: int,
    generalize_mxfp8_split_k: bool,
    m: int,
    want_single_work_tile: bool,
    want_split_k: int,
) -> None:
    """Split-K eligibility follows plan_m while non-split single_work_tile_per_cta and row limits enforce physical M."""
    import cutlass

    from b12x._lib.dense_gemm.config import _dense_gemm_policy_for

    policy = _dense_gemm_policy_for(
        m=m,
        n=4096,
        k=4096,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=(16, 128),
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=128,
        expected_m=8,
        generalize_mxfp8_split_k=generalize_mxfp8_split_k,
    )
    assert policy.single_work_tile_per_cta is want_single_work_tile
    assert policy.split_k_slices == want_split_k


def test_fused_quant_a_wide_tracks_use_m1_non_tma_across_lowering_paths_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prepared fused-quant lowering derives fused_quant_a_wide from policy.use_m1_non_tma for grouped and ungrouped plans."""
    from contextlib import nullcontext

    import cutlass

    from b12x._lib.dense_gemm import preparation as dense_prep
    from b12x._lib.dense_gemm.config import _dense_gemm_policy_for

    seen_ungrouped: list[bool] = []
    seen_grouped: list[bool] = []

    monkeypatch.setattr(dense_prep.torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(
        dense_prep,
        "_get_compiled_dense_gemm_fused_quant_a",
        lambda *args: seen_ungrouped.append(bool(args[-1])) or object(),
    )
    monkeypatch.setattr(
        dense_prep,
        "_get_compiled_dense_gemm_fused_quant_a_grouped",
        lambda *args: seen_grouped.append(bool(args[-3])) or object(),
    )

    for m, expected_m, want_wide in ((8, 1, False), (1, 1, True)):
        for grouped, groups in ((False, 1), (True, 2)):
            policy = _dense_gemm_policy_for(
                m=m,
                n=1024,
                k=2048,
                l=groups,
                ab_dtype=cutlass.Float8E4M3FN,
                c_dtype=cutlass.BFloat16,
                mma_tiler_mn=(16, 64),
                cluster_shape_mn=(1, 1),
                sm_count=48,
                tile_k=128,
                expected_m=expected_m,
                generalize_mxfp8_split_k=True,
            )
            assert policy.use_m1_non_tma is want_wide
            lowering = dense_prep._DenseFusedQuantLowering(
                m=m,
                n=1024,
                k=2048,
                groups=groups,
                grouped=grouped,
                source_shape=(m, groups, 2048) if grouped else (m, 2048),
                source_strides=(groups * 2048, 2048, 1) if grouped else (2048, 1),
                b_dtype="float8_e4m3fn",
                sfb_dtype="float8_e8m0fnu",
                expected_m=expected_m,
                sm_count=48,
                mma_tiler_mn=(16, 64),
                policy=policy,
                sfb_k_replicated=False,
                b_tile_major=False,
                a_inner_span=2048,
                inv_rope=False,
                head_dim=0,
                nope_dim=0,
                rope_dim=0,
                positions_dtype="int32",
                cos_sin_dtype="float32",
                output_provided=True,
                atomic_output_precleared=False,
            )
            dense_prep._compile_dense_fused_quant_lowering.__wrapped__(
                lowering.to_dict(), 0
            )
            if grouped:
                assert seen_grouped[-1] is want_wide
            else:
                assert seen_ungrouped[-1] is want_wide


@pytest.mark.parametrize("m", [8, 1])
def test_fused_quant_a_ungrouped_and_grouped_expected_m1_all_row_parity(m: int) -> None:
    """Ungrouped and grouped fused-quant GEMMs match MXFP8 reference across all physical rows with expected_m=1."""
    from b12x._lib.dense_gemm.compile import dense_gemm_fused_quant_a_grouped
    from b12x._lib.dense_gemm.execution import dense_gemm_fused_quant_a
    from b12x.gemm._shared.wo_mxfp8 import (
        dequantize_mxfp8_rows_torch,
        quantize_mxfp8_rows_torch,
    )

    device = require_b12x()
    n, k = 1024, 2048

    def _ref(
        source_mkl: torch.Tensor, b_values: torch.Tensor, b_scale_rows: torch.Tensor
    ) -> torch.Tensor:
        a_q = quantize_mxfp8_rows_torch(source_mkl)
        a_deq = dequantize_mxfp8_rows_torch(a_q.values, a_q.scale_rows).float()
        b_deq = dequantize_mxfp8_rows_torch(b_values, b_scale_rows).float()
        return torch.einsum("mkl,nkl->mnl", a_deq, b_deq).to(torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(48100 + m)
    # Give each physical row a distinct scale so row-zero aliasing fails immediately.
    row_scales = (
        torch.arange(1, m + 1, device=device, dtype=torch.bfloat16).unsqueeze(-1) * 0.25
    )

    # 1. Ungrouped eager fused quantization
    src_u = (
        torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16)
        * row_scales
    ).contiguous()
    b_u = (
        torch.randn((n, k, 1), generator=gen, device=device, dtype=torch.bfloat16) / 32
    ).contiguous()
    b_u_q = quantize_mxfp8_rows_torch(b_u)
    out_u = torch.full((m, n, 1), float("nan"), device=device, dtype=torch.bfloat16)
    dense_gemm_fused_quant_a(
        src_u,
        b_u_q.values,
        b_u_q.scale_mma,
        out=out_u,
        mma_tiler_mn=(16, 64),
        expected_m=1,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_u).all()
    ref_u = _ref(src_u.unsqueeze(-1), b_u_q.values, b_u_q.scale_rows)
    torch.testing.assert_close(out_u, ref_u, atol=2.0, rtol=2e-2)

    # 2. Grouped fused quantization
    groups = 2
    src_g = (
        torch.randn((m, groups, k), generator=gen, device=device, dtype=torch.bfloat16)
        * row_scales.unsqueeze(1)
    ).contiguous()
    b_g = (
        torch.randn((n, k, groups), generator=gen, device=device, dtype=torch.bfloat16)
        / 32
    ).contiguous()
    b_g_q = quantize_mxfp8_rows_torch(b_g)
    out_g = torch.full(
        (groups, m, n), float("nan"), device=device, dtype=torch.bfloat16
    ).as_strided((m, n, groups), (n, 1, m * n))
    dense_gemm_fused_quant_a_grouped(
        src_g,
        b_g_q.values,
        b_g_q.scale_mma,
        groups=groups,
        out=out_g,
        mma_tiler_mn=(16, 64),
        expected_m=1,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_g).all()
    ref_g = _ref(src_g.permute(0, 2, 1), b_g_q.values, b_g_q.scale_rows)
    torch.testing.assert_close(out_g, ref_g, atol=2.0, rtol=2e-2)


def test_inferred_swap_ab_rejects_explicit_bk64_override_cpu() -> None:
    """Inferred swap_ab for unaligned N must reject an explicit _tile_k_override=64 instead of rewriting it to 128."""
    from types import SimpleNamespace

    from b12x._lib.dense_gemm import execution as dense_exec
    from b12x._lib.dense_gemm import preparation as dense_prep

    a_desc = (SimpleNamespace(shape=(32, 4096, 1), device=None), None)
    b_desc = (SimpleNamespace(shape=(5121, 4096, 1), device=None), None)
    kwargs = dict(
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        sf_vec_size=32,
        c_dtype="bfloat16",
        sm_count=48,
        mma_tiler_mn=(128, 64),
        _tile_k_override=64,
    )
    with pytest.raises(
        ValueError, match="swapped MXFP8 dense_gemm requires tile_k=128"
    ):
        dense_prep._lower_dense_gemm(a_desc, b_desc, **kwargs)
    with pytest.raises(
        ValueError, match="swapped MXFP8 dense_gemm requires tile_k=128"
    ):
        dense_exec.dense_gemm(a_desc, b_desc, **kwargs)
