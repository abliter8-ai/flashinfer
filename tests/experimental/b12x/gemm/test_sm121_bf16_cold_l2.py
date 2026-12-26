"""SM121 cold-L2 BF16 GEMV decode defaults, torch reachability, and graph parity."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import TUNING, GemvConfig, GemvQuery
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.testing.reference.helpers import require_b12x

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48SM")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")


def _q(
    *,
    max_rows: int = 4,
    in_features: int = 4096,
    out_features: int = 4096,
    output_dtype: str = "bfloat16",
    bias_dtype: str | None = None,
) -> GemvQuery:
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        output_dtype=output_dtype,
        output_contiguous=True,
        output_aligned=True,
        bias_dtype=bias_dtype,
        autotune_effort="default",
    )


def _assert_default_valid_and_reachable(
    q: GemvQuery, device: DeviceIdentity
) -> GemvConfig:
    cfg = TUNING.default_config(q, device)
    TUNING.validate_config(q, cfg, device)
    choices = {c for _, c in TUNING.choices(q, device)}
    assert cfg in choices
    off_choices = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    assert off_choices == {cfg}
    return cfg


@pytest.mark.parametrize(
    "n,k,rows",
    [
        (16384, 256, 4),
        (16384, 512, 1),
        (16384, 512, 4),
        (16384, 768, 4),
        (32768, 512, 4),
        (32768, 512, 8),
    ],
)
def test_low_sm_wide_n_short_k_keeps_128_threads(n: int, k: int, rows: int) -> None:
    for dev in (SM121, SM120_LOW):
        cfg = _assert_default_valid_and_reachable(
            _q(max_rows=rows, in_features=k, out_features=n), dev
        )
        assert cfg == GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)


@pytest.mark.parametrize(
    "n,k,rows",
    [
        (16384, 1024, 4),
        (32768, 1024, 4),
        (32320, 5120, 8),
        (151936, 4096, 4),
    ],
)
def test_low_sm_wide_n_long_k_keeps_256_threads(n: int, k: int, rows: int) -> None:
    q = _q(max_rows=rows, in_features=k, out_features=n)
    for dev in (SM121, SM120_LOW):
        cfg = _assert_default_valid_and_reachable(q, dev)
        assert cfg == GemvConfig(backend="simt", rows_per_tile=8, block_threads=256)
    cfg_120 = _assert_default_valid_and_reachable(q, SM120)
    if n * k * 2 > (128 << 20) and 4 <= rows <= 8 and n >= 64640:
        expected_120 = GemvConfig(backend="tc", split_k=1)
    elif n * k * 2 > (128 << 20) and rows == 8:
        expected_120 = GemvConfig(backend="torch")
    else:
        expected_120 = GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
    assert cfg_120 == expected_120


@pytest.mark.parametrize(
    "n,k,rows",
    [
        (1024, 4096, 6),
        (1024, 4096, 8),
        (4096, 1024, 6),
        (4096, 1536, 8),
        (2048, 4096, 6),
        (4096, 4096, 8),
    ],
)
def test_sm121_m6_to_m8_large_weight_uses_simt_256(n: int, k: int, rows: int) -> None:
    cfg = _assert_default_valid_and_reachable(
        _q(max_rows=rows, in_features=k, out_features=n), SM121
    )
    assert cfg == GemvConfig(backend="simt", rows_per_tile=8, block_threads=256)

    # Weights below 8 MiB remain on TC at M=6..8 on SM121.
    for sn, sk in ((256, 2048), (2048, 512), (1024, 2048)):
        scfg = _assert_default_valid_and_reachable(
            _q(max_rows=rows, in_features=sk, out_features=sn), SM121
        )
        assert scfg.backend == "tc"


def test_sm121_unmeasured_bands_remain_unchanged() -> None:
    # M=1..5 and 4096 < N < 16384 keep block_threads=128 on SM121.
    for n, k, rows in (
        (4096, 4096, 1),
        (4096, 4096, 4),
        (4096, 4096, 5),
        (8192, 4096, 4),
        (8192, 4096, 8),
    ):
        cfg = _assert_default_valid_and_reachable(
            _q(max_rows=rows, in_features=k, out_features=n), SM121
        )
        assert cfg == GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)

    # 129 <= N < 1024 and fp32 outputs stay on TC at M=6..8 even at >= 8 MiB.
    for n, k, rows, out_dtype in (
        (256, 16384, 6, "bfloat16"),
        (512, 8192, 8, "bfloat16"),
        (4096, 4096, 8, "float32"),
    ):
        cfg = _assert_default_valid_and_reachable(
            _q(max_rows=rows, in_features=k, out_features=n, output_dtype=out_dtype),
            SM121,
        )
        assert cfg.backend == "tc"


@pytest.mark.parametrize(
    "n,k,rows,expected_cfg",
    [
        (1024, 4096, 12, GemvConfig(backend="tc", split_k=1)),
        (1024, 4096, 16, GemvConfig(backend="tc", split_k=1)),
        (2048, 4096, 16, GemvConfig(backend="tc", split_k=2)),
        (4096, 1536, 12, GemvConfig(backend="tc", split_k=2)),
        (4096, 4096, 16, GemvConfig(backend="tc", split_k=2)),
        (4096, 7168, 16, GemvConfig(backend="torch")),
    ],
)
def test_sm121_m9_to_m16_wide_n_unprunes_torch_and_selects_tc_or_torch(
    n: int, k: int, rows: int, expected_cfg: GemvConfig
) -> None:
    q = _q(max_rows=rows, in_features=k, out_features=n)
    cfg = _assert_default_valid_and_reachable(q, SM121)
    assert cfg == expected_cfg
    choices = {c for _, c in TUNING.choices(q, SM121)}
    assert GemvConfig(backend="torch") in choices
    assert any(c.backend == "tc" for c in choices)

    # SM120 remains unchanged (torch pruned, default tc).
    cfg_120 = _assert_default_valid_and_reachable(q, SM120)
    assert cfg_120.backend == "tc"
    assert GemvConfig(backend="torch") not in {c for _, c in TUNING.choices(q, SM120)}


def test_sm121_m9_to_m16_keeps_small_or_fp32_on_tc() -> None:
    for n, k, out_dtype in (
        (256, 2048, "bfloat16"),
        (512, 4096, "bfloat16"),
        (1024, 2048, "bfloat16"),
        (2048, 512, "bfloat16"),
        (4096, 4096, "float32"),
    ):
        q = _q(max_rows=16, in_features=k, out_features=n, output_dtype=out_dtype)
        cfg = _assert_default_valid_and_reachable(q, SM121)
        assert cfg.backend == "tc"
        assert GemvConfig(backend="torch") not in {
            c for _, c in TUNING.choices(q, SM121)
        }


@pytest.mark.parametrize(
    "rows,n,k,expected_cfg",
    [
        (4, 16384, 512, GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)),
        (8, 4096, 1536, GemvConfig(backend="simt", rows_per_tile=8, block_threads=256)),
        (16, 4096, 4096, GemvConfig(backend="tc", split_k=2)),
    ],
)
def test_sm121_cold_l2_defaults_frozen_cuda_graph_parity(
    rows: int, n: int, k: int, expected_cfg: GemvConfig
) -> None:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("requires SM121 GPU")

    gen = torch.Generator(device=device).manual_seed(17 + rows + n)
    x = (
        torch.randn((rows, k), device=device, dtype=torch.bfloat16, generator=gen)
        * 0.25
    )
    x_replay = (
        torch.randn((rows, k), device=device, dtype=torch.bfloat16, generator=gen)
        * 0.25
    )
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16, generator=gen) * 0.25
    out = torch.empty((rows, n), device=device, dtype=torch.bfloat16)

    q = bf16_gemv.query_from_call(x, w, out=out)
    plan = bf16_gemv.plan(q)

    def prep(_state):
        return PreparedCall(
            run=lambda: bf16_gemv.mm(x, w, plan=plan, out=out),
            output=out,
            owners=(),
        )

    graph = torch.cuda.CUDAGraph()
    try:
        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare((plan.request(name="gemv", prepare_call=prep),))
            assert plan.prepared.selection.config == expected_cfg
            bf16_gemv.mm(x, w, plan=plan, out=out)
            torch.cuda.synchronize(device)
            with sess.capture(), kernel_resolution_guard("sm121 bf16_gemv cold-l2"):
                with torch.cuda.graph(graph):
                    bf16_gemv.mm(x, w, plan=plan, out=out)
            sess.freeze()
            x.copy_(x_replay)
            out.zero_()
            graph.replay()
            torch.cuda.synchronize(device)
    finally:
        graph.reset()

    ref = torch.matmul(x_replay.float(), w.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
