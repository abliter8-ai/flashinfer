"""SM121 (GB10) BF16/FP32 GEMV tuning defaults, reachability, and GPU graph parity."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.preparation.device import detect_device
from b12x.preparation.types import require_prepared
from b12x.testing.reference.helpers import require_b12x

SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM121_NO_SM = SimpleNamespace(compute_capability=(12, 1))
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 160, "SM103")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "SM89")


def _q(
    *,
    max_rows: int,
    in_features: int,
    out_features: int,
    source_dtype: str = "bfloat16",
    weight_dtype: str = "bfloat16",
    output_dtype: str = "bfloat16",
    bias_dtype: str | None = None,
    aligned: bool = True,
    contiguous: bool = True,
    effort: str = "default",
) -> GemvQuery:
    return GemvQuery(
        source_dtype=source_dtype,
        weight_dtype=weight_dtype,
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        source_contiguous=contiguous,
        source_aligned=aligned,
        weight_contiguous=contiguous,
        weight_aligned=aligned,
        output_dtype=output_dtype,
        output_contiguous=contiguous,
        output_aligned=aligned,
        bias_dtype=bias_dtype,
        autotune_effort=effort,
    )


def _assert_contract_invariants(
    q: GemvQuery, device: DeviceIdentity | SimpleNamespace | None
) -> GemvConfig:
    cfg = TUNING.default_config(q, device)
    TUNING.validate_config(q, cfg, device)
    TUNING.parameter_space(q, device).validate(TUNING.config_payload(cfg))
    default_choices = {c for _, c in TUNING.choices(q, device)}
    off_choices = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    audit_choices = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), device)
    }
    assert cfg in default_choices
    assert off_choices == {cfg}
    assert default_choices <= audit_choices
    return cfg


def test_bf16_gemv_candidate_contract_version():
    assert TUNING.config_schema_version == 26
    assert TUNING.candidate_contract_version == 39


@pytest.mark.parametrize(
    "m,n,k,out_dtype,expected",
    [
        # <= 16 MiB FP32 weights, M <= 4 -> mixed_vector(r=4, t=256)
        (
            1,
            64,
            2048,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
        ),
        (
            1,
            256,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
        ),
        (
            2,
            64,
            512,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
        ),
        (
            4,
            384,
            5120,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
        ),
        (
            4,
            256,
            4096,
            "bfloat16",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
        ),
        # <= 16 MiB FP32 weights, M >= 5 -> mixed_vector(r=4, t=128)
        (
            8,
            256,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=128),
        ),
        (
            16,
            256,
            7168,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=128),
        ),
        (
            64,
            512,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=128),
        ),
        (
            128,
            1024,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=128),
        ),
        (
            256,
            256,
            4096,
            "bfloat16",
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=128),
        ),
        # > 16 MiB FP32 weights -> mixed_vector(r=8, t=256) to avoid L2 thrashing
        (
            1,
            2048,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=8, block_threads=256),
        ),
        (
            16,
            2048,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=8, block_threads=256),
        ),
        (
            64,
            4096,
            4096,
            "float32",
            GemvConfig(backend="mixed_vector", rows_per_tile=8, block_threads=256),
        ),
    ],
)
def test_sm121_bf16_x_fp32_defaults_to_mixed_vector(
    m: int, n: int, k: int, out_dtype: str, expected: GemvConfig
) -> None:
    q = _q(
        max_rows=m,
        in_features=k,
        out_features=n,
        source_dtype="bfloat16",
        weight_dtype="float32",
        output_dtype=out_dtype,
    )
    for dev in (SM121, SM121_NO_SM):
        assert _assert_contract_invariants(q, dev) == expected
        choices = {c for _, c in TUNING.choices(q, dev)}
        assert GemvConfig(backend="simt", rows_per_tile=8, block_threads=128) in choices

    # Non-SM121 devices and device=None stay on simt.
    for other in (SM120, SM120_LOW, SM103, SM89, None):
        assert _assert_contract_invariants(q, other).backend == "simt"


@pytest.mark.parametrize(
    "m,n,k,aligned,contiguous,src_dt",
    [
        (1, 256, 512, True, True, "bfloat16"),  # M=1, K < 1024 stays simt
        (8, 256, 256, True, True, "bfloat16"),  # K < 512 stays simt
        (8, 256, 1028, True, True, "bfloat16"),  # K % 8 != 0 stays simt
        (8, 256, 4096, False, True, "bfloat16"),  # unaligned stays simt
        (8, 256, 4096, True, False, "bfloat16"),  # non-contiguous stays simt
        (8, 256, 4096, True, True, "float32"),  # FP32xFP32 stays simt
    ],
)
def test_sm121_mixed_vector_boundary_exclusions_keep_simt(
    m: int, n: int, k: int, aligned: bool, contiguous: bool, src_dt: str
) -> None:
    q = _q(
        max_rows=m,
        in_features=k,
        out_features=n,
        source_dtype=src_dt,
        weight_dtype="float32",
        output_dtype="float32",
        aligned=aligned,
        contiguous=contiguous,
    )
    assert _assert_contract_invariants(q, SM121).backend == "simt"


@pytest.mark.parametrize(
    "m,n,k,out_dtype,expected_tile",
    [
        # 8 MiB <= weight_bytes < 32 MiB, M=17..192 -> prefill_tile=None
        (17, 1024, 4096, "bfloat16", None),
        (17, 1024, 4096, "float32", None),
        (32, 2048, 4096, "bfloat16", None),
        (32, 4096, 1024, "float32", None),
        (32, 4096, 1088, "bfloat16", None),  # K % 128 == 64
        (64, 2048, 7168, "bfloat16", None),
        (128, 3072, 4096, "bfloat16", None),
        (128, 8192, 1024, "bfloat16", None),
        (192, 2048, 5120, "bfloat16", None),
        (192, 4096, 2048, "bfloat16", None),
        # weight_bytes >= 32 MiB, N >= 4096, K % 128 == 0, M=17..256 -> tk=128
        (17, 4096, 4096, "bfloat16", (48, 64, 128, 3, 2)),
        (32, 8192, 2048, "bfloat16", (48, 64, 128, 3, 2)),
        (48, 16384, 1024, "bfloat16", (48, 64, 128, 3, 2)),
        (64, 4096, 4096, "float32", (64, 64, 128, 4, 2)),
        (128, 8192, 4096, "bfloat16", (64, 64, 128, 4, 2)),
        (128, 16384, 4096, "bfloat16", (64, 64, 128, 4, 2)),
        (192, 12288, 4096, "bfloat16", (128, 64, 128, 4, 2)),
        (256, 4096, 4096, "bfloat16", (128, 64, 128, 4, 2)),
        (256, 16384, 1024, "bfloat16", (128, 64, 128, 4, 2)),
        (256, 24576, 4096, "bfloat16", (128, 64, 128, 4, 2)),
    ],
)
def test_sm121_dense_prefill_defaults_and_torch_reachability(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    expected_tile: tuple[int, int, int, int, int] | None,
) -> None:
    q = _q(max_rows=m, in_features=k, out_features=n, output_dtype=out_dtype)
    expected = GemvConfig(backend="prefill", prefill_tile=expected_tile)
    for dev in (SM121, SM121_NO_SM):
        assert _assert_contract_invariants(q, dev) == expected
        choices = {c for _, c in TUNING.choices(q, dev)}
        assert GemvConfig(backend="torch") in choices

    # Non-SM121 devices and device=None stay on torch for N < 32768.
    for other in (SM120, SM120_LOW, SM103, SM89, None):
        assert _assert_contract_invariants(q, other) == GemvConfig(backend="torch")


@pytest.mark.parametrize(
    "m,n,k,bias_dtype",
    [
        (32, 1024, 2048, None),  # 4 MiB < 8 MiB stays torch
        (193, 2048, 4096, None),  # < 32 MiB and M > 192 stays torch
        (256, 2048, 4096, None),  # < 32 MiB and M > 192 stays torch
        (257, 4096, 4096, None),  # M > 256 stays torch
        (512, 8192, 4096, None),  # M > 256 stays torch
        (32, 512, 4096, None),  # N < 1024 stays torch
        (32, 4096, 512, None),  # K < 1024 stays torch
        (32, 4096, 4096, "bfloat16"),  # biased projection ineligible for prefill
        (128, 16384, 1088, None),  # >= 32 MiB with K % 128 != 0 stays torch
    ],
)
def test_sm121_dense_prefill_boundaries_keep_torch(
    m: int, n: int, k: int, bias_dtype: str | None
) -> None:
    q = _q(max_rows=m, in_features=k, out_features=n, bias_dtype=bias_dtype)
    assert _assert_contract_invariants(q, SM121) == GemvConfig(backend="torch")


@pytest.mark.parametrize(
    "m,n,k,out_dtype,expected_sk",
    [
        (9, 1024, 4096, "bfloat16", 1),
        (12, 1536, 4096, "bfloat16", 1),
        (16, 1024, 5120, "bfloat16", 1),
        (9, 2048, 1024, "bfloat16", 2),
        (9, 2048, 2048, "float32", 2),
        (12, 4096, 2048, "bfloat16", 2),
        (16, 4096, 4096, "bfloat16", 2),
        (16, 4096, 4096, "float32", 2),
        (12, 6144, 4096, "bfloat16", 2),
        (16, 8192, 2048, "bfloat16", 2),
        (16, 8192, 5120, "bfloat16", 2),
        (9, 8192, 4096, "float32", 2),
    ],
)
def test_sm121_m9_to_m16_wide_n_defaults_to_tc(
    m: int, n: int, k: int, out_dtype: str, expected_sk: int
) -> None:
    q = _q(max_rows=m, in_features=k, out_features=n, output_dtype=out_dtype)
    expected = GemvConfig(backend="tc", split_k=expected_sk)
    for dev in (SM121, SM121_NO_SM):
        assert _assert_contract_invariants(q, dev) == expected
        if out_dtype == "bfloat16" and n * k * 2 >= (8 << 20):
            assert GemvConfig(backend="torch") in {c for _, c in TUNING.choices(q, dev)}

    # SM120, SM103, SM89, and device=None keep pre-existing defaults (no split_k=2 for n_blocks>=96).
    if n >= 2048:
        for other in (SM120, SM120_LOW, SM103, SM89, None):
            cfg = _assert_contract_invariants(q, other)
            assert cfg != GemvConfig(backend="tc", split_k=2)


@pytest.mark.parametrize(
    "m,n,k,expected",
    [
        (9, 2048, 512, GemvConfig(backend="tc", split_k=1)),  # K < 1024 keeps sk=1
        (16, 4096, 7168, GemvConfig(backend="torch")),  # K > 5120 keeps torch
        (16, 2048, 1088, GemvConfig(backend="tc", split_k=1)),  # K % 128 != 0
        (16, 12288, 4096, GemvConfig(backend="torch")),  # N > 8192 keeps torch
    ],
)
def test_sm121_m9_to_m16_wide_n_boundaries(
    m: int, n: int, k: int, expected: GemvConfig
) -> None:
    q = _q(max_rows=m, in_features=k, out_features=n)
    assert _assert_contract_invariants(q, SM121) == expected


@pytest.mark.parametrize("n,k", [(17, 2048), (32, 1024), (64, 2048), (128, 4096)])
def test_sm121_m3_small_n_uses_rows_per_tile_1(n: int, k: int) -> None:
    q = _q(max_rows=3, in_features=k, out_features=n)
    assert _assert_contract_invariants(q, SM121) == GemvConfig(
        backend="simt", rows_per_tile=1, block_threads=128
    )
    for other in (SM120_LOW, None):
        assert _assert_contract_invariants(q, other) == GemvConfig(
            backend="simt", rows_per_tile=8, block_threads=128
        )
    for high_sm in (SM120, SM103, SM89):
        assert _assert_contract_invariants(q, high_sm).backend == "tc"


@pytest.mark.parametrize(
    "m,n,k,src_dt,w_dt,out_dt,use_bias,expected_cfg",
    [
        # mixed_vector BF16 x FP32 (<=16 MiB and >16 MiB)
        (
            4,
            256,
            4096,
            "bfloat16",
            "float32",
            "float32",
            False,
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=256),
        ),
        (
            32,
            256,
            4096,
            "bfloat16",
            "float32",
            "float32",
            False,
            GemvConfig(backend="mixed_vector", rows_per_tile=4, block_threads=128),
        ),
        (
            16,
            2048,
            4096,
            "bfloat16",
            "float32",
            "float32",
            False,
            GemvConfig(backend="mixed_vector", rows_per_tile=8, block_threads=256),
        ),
        # dense BF16 prefill (<32 MiB prefill_tile=None, including K%128==64, and >=32 MiB tk=128)
        (
            32,
            2048,
            4096,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            False,
            GemvConfig(backend="prefill", prefill_tile=None),
        ),
        (
            32,
            4096,
            1088,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            False,
            GemvConfig(backend="prefill", prefill_tile=None),
        ),
        (
            128,
            4096,
            4096,
            "bfloat16",
            "bfloat16",
            "float32",
            False,
            GemvConfig(backend="prefill", prefill_tile=(64, 64, 128, 4, 2)),
        ),
        (
            256,
            8192,
            2048,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            False,
            GemvConfig(backend="prefill", prefill_tile=(128, 64, 128, 4, 2)),
        ),
        # M=9..16 wide-N TC (sk=1 and DSMEM sk=2, with and without bias)
        (
            12,
            1024,
            4096,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            False,
            GemvConfig(backend="tc", split_k=1),
        ),
        (
            16,
            4096,
            2048,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            True,
            GemvConfig(backend="tc", split_k=2),
        ),
        (
            16,
            8192,
            4096,
            "bfloat16",
            "bfloat16",
            "float32",
            False,
            GemvConfig(backend="tc", split_k=2),
        ),
        # M=3 small-N rows_per_tile=1
        (
            3,
            64,
            2048,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            False,
            GemvConfig(backend="simt", rows_per_tile=1, block_threads=128),
        ),
    ],
)
def test_sm121_bf16_tuning_default_cuda_graph_parity(
    m: int,
    n: int,
    k: int,
    src_dt: str,
    w_dt: str,
    out_dt: str,
    use_bias: bool,
    expected_cfg: GemvConfig,
) -> None:
    device = require_b12x()
    if detect_device(device).identity.compute_capability != (12, 1):
        pytest.skip("requires SM121 GPU")

    torch.manual_seed(1210 + m + n + k)
    scale = k**-0.5
    x = (
        torch.randn((m, k), device=device, dtype=getattr(torch, src_dt)) * scale
    ).contiguous()
    w = (
        torch.randn((n, k), device=device, dtype=getattr(torch, w_dt)) * scale
    ).contiguous()
    bias = (
        (torch.randn((n,), device=device, dtype=torch.bfloat16) * 0.1).contiguous()
        if use_bias
        else None
    )
    out = torch.full((m, n), float("nan"), device=device, dtype=getattr(torch, out_dt))

    query = bf16_gemv.query_from_call(x, w, bias=bias, out=out)
    plan = bf16_gemv.plan(query)

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="sm121_tuning",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(x, w, out=out, bias=bias)
                    ),
                ),
            )
        )
        assert plan.selection.config == expected_cfg
        session.freeze()

        state = require_prepared(plan, "gemm.bf16_gemv", x.device)
        workspace = (
            torch.full(
                (state.required_workspace,), 0x5A, dtype=torch.uint8, device=device
            )
            if state.required_workspace > 0
            else None
        )
        binding = state.bind(x, w, out=out, bias=bias, workspace=workspace)

        ref = x.float() @ w.float().T
        if bias is not None:
            ref = ref + bias.float()
        ref = ref.to(out.dtype)
        rtol, atol = (2e-2, 2e-2) if out.dtype == torch.bfloat16 else (1e-3, 2e-3)

        graph = torch.cuda.CUDAGraph()
        try:
            with kernel_resolution_guard("sm121 bf16_gemv tuning replay"):
                out.fill_(float("nan"))
                binding.run()
                torch.cuda.synchronize(device)
                assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
                torch.testing.assert_close(
                    out.float(), ref.float(), rtol=rtol, atol=atol
                )

                with torch.cuda.graph(graph):
                    binding.run()
                x.neg_()
                if workspace is not None:
                    workspace.fill_(0x5A)
                out.fill_(float("nan"))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
                expected_neg = x.float() @ w.float().T
                if bias is not None:
                    expected_neg = expected_neg + bias.float()
                torch.testing.assert_close(
                    out.float(),
                    expected_neg.to(out.dtype).float(),
                    rtol=rtol,
                    atol=atol,
                )
        finally:
            graph.reset()


def test_bf16_prefill_enforces_cuda_grid_y_limit() -> None:
    from b12x.gemm.bf16_gemv._kernel import Bf16GemmKernel
    from b12x.gemm.bf16_gemv._prefill import Bf16PrefillKernel

    # At N = 65535 * 64 = 4,194,240, tile_n=64 prefill still fits CUDA grid.y <= 65535.
    q_fit = _q(
        max_rows=17,
        out_features=65535 * 64,
        in_features=1024,
        effort="default",
    )
    cfg_fit = _assert_contract_invariants(q_fit, SM121)
    assert cfg_fit == GemvConfig(backend="prefill", prefill_tile=(48, 64, 128, 3, 2))

    # At N = 65536 * 64 = 4,194,304, tile_n=64 requires n_tiles=65536 > 65535,
    # so default selection falls back to torch and candidate spaces omit illegal tiles.
    for dev in (SM121, SM120, SM103, None):
        q_over = _q(
            max_rows=17,
            out_features=65536 * 64,
            in_features=1024,
            effort="default",
        )
        cfg = _assert_contract_invariants(q_over, dev)
        assert cfg == GemvConfig(backend="torch")
        for effort in ("off", "default", "audit"):
            q_eff = replace(q_over, autotune_effort=effort)
            choices = [c for _, c in TUNING.choices(q_eff, dev)]
            assert cfg in choices
            for c in choices:
                TUNING.validate_config(q_eff, c, dev)
                assert c.backend not in ("prefill", "mma")

    q_over_off = _q(
        max_rows=17,
        out_features=65536 * 64,
        in_features=1024,
        effort="off",
    )
    with pytest.raises(ValueError, match="grid.y limit"):
        TUNING.validate_config(
            q_over_off,
            GemvConfig(backend="prefill", prefill_tile=(48, 64, 128, 3, 2)),
            SM121,
        )
    with pytest.raises(ValueError, match="grid.y limit"):
        TUNING.validate_config(
            q_over_off,
            GemvConfig(backend="prefill", prefill_tile=None),
            SM121,
        )
    # Explicit tile_n=128 router tile fits 4,194,304 (n_tiles=32768 <= 65535),
    # while N = 65536 * 128 = 8,388,608 exceeds even tile_n=128.
    TUNING.validate_config(
        q_over_off,
        GemvConfig(backend="prefill", prefill_tile=(64, 128, 64, 4, 2)),
        SM121,
    )
    q_over_128 = _q(
        max_rows=17,
        out_features=65536 * 128,
        in_features=1024,
        effort="off",
    )
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(
            q_over_128,
            GemvConfig(backend="prefill", prefill_tile=(64, 128, 64, 4, 2)),
            SM121,
        )

    # mma backend also rejects N = 65536 * 64 while allowing N = 65535 * 64.
    TUNING.validate_config(q_fit, GemvConfig(backend="mma"), SM121)
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(q_over_off, GemvConfig(backend="mma"), SM121)

    # Kernel constructors also enforce grid.y <= 65535 directly.
    with pytest.raises(ValueError, match="grid.y limit"):
        Bf16PrefillKernel(
            n=65536 * 64,
            k=1024,
            tile_m=48,
            tile_n=64,
            tile_k=128,
            m_warps=3,
            n_warps=2,
        )
    with pytest.raises(ValueError, match="grid.y limit"):
        Bf16GemmKernel(n=65536 * 64, k=1024, has_bias=False)
