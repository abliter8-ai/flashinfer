"""CPU contract and SM120 parity/PDL/occupancy tests for DSMEM split-K."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace

from cuda.bindings import runtime as cudart
import pytest
import torch
import triton
import triton.language as tl

from b12x._lib.compiler import clear_compile_cache
from b12x._lib.program_cache import PreparationProgramCache
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    dsmem_partials_smem_bytes,
    estimate_dsmem_ctas_per_sm,
    get_active_sm_count,
    query_cluster_occupancy,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    sm120_dsmem_context_key,
    sm120_dsmem_occupancy_ok,
    sm120_dsmem_split_eligible,
    sm120_dsmem_split_enabled,
    validate_launcher_dsmem_cluster,
)
from b12x.gemm.bf16_gemv import _dual_tc as dual_tc_mod
from b12x.gemm.bf16_gemv import _tensor_core as tc_mod
from b12x.gemm.bf16_gemv._dual_tc import (
    compile_dual_tc_projection,
    dual_tc_flags_numel,
    dual_tc_scratch_numel,
)
from b12x.gemm.bf16_gemv._tensor_core import (
    compile_tc_projection,
    tc_splitk_flags_bytes,
    tc_splitk_scratch_bytes,
)
from b12x.gemm.blockscaled import _mxfp8_tc_gemv as mxfp8_tc_mod
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _mxfp8_tc_gemv_auto_dsmem,
    compile_mxfp8_tc_gemv,
    compile_mxfp8_tc_gemv_rope,
    mxfp8_tc_gemv_flags_bytes,
    mxfp8_tc_gemv_partials_bytes,
    mxfp8_tc_gemv_workspace_bytes,
)
from b12x.gemm.wo_projection import _tc_gemv as woa_tc_mod
from b12x.gemm.wo_projection._tc_gemv import (
    compile_grouped_woa_tc_gemv,
    grouped_woa_auto_dsmem,
    wo_a16_tc_gemv_flags_bytes,
    wo_a16_tc_gemv_splitk_bytes,
)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ required, found SM{major}x")
    return torch.device("cuda", torch.cuda.current_device())


def _make_mxfp8_weight(
    n: int, k: int, device: torch.device, *, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build finite E4M3 weight bytes [n, k] and F8_128x4 UE8M0 scale bytes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mag = torch.randint(0, 120, (n, k), generator=gen, dtype=torch.uint8)
    sign = torch.randint(0, 2, (n, k), generator=gen, dtype=torch.uint8) << 7
    vals = (mag | sign).to(device)
    n_tiles = (n + 127) // 128
    k_blocks4 = ((k // 32) + 3) // 4
    scales = torch.randint(
        122, 127, (n_tiles * k_blocks4 * 512,), generator=gen, dtype=torch.uint8
    ).to(device)
    return vals, scales


@triton.jit
def _pdl_timer():
    return tl.inline_asm_elementwise(
        asm="mov.u64 $0, %globaltimer;",
        constraints="=l",
        args=[],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _delayed_copy_u8(
    src_ptr,
    dst_ptr,
    n_bytes,
    DELAY_NS: tl.constexpr,
    BLOCK: tl.constexpr = 1024,
):
    # Signal dependent grid BEFORE the delay so the consumer kernel genuinely
    # overlaps in-flight with this producer and must obey griddepcontrol.wait.
    tl.extra.cuda.gdc_launch_dependents()
    started = _pdl_timer()
    now = started
    while now - started < DELAY_NS:
        now = _pdl_timer()
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_bytes
    vals = tl.load(src_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + offs, vals, mask=mask)


@triton.jit
def _dependent_copy_u8(
    src_ptr,
    dst_ptr,
    n_bytes,
    BLOCK: tl.constexpr = 1024,
):
    tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_bytes
    vals = tl.load(src_ptr + offs, mask=mask, other=0)
    tl.store(dst_ptr + offs, vals, mask=mask)


def _count_programmatic_graph_edges(graph: torch.cuda.CUDAGraph) -> int:
    status, _, _, _, count = cudart.cudaGraphGetEdges(graph.raw_cuda_graph())
    assert status == cudart.cudaError_t.cudaSuccess
    if count == 0:
        return 0
    status, _, _, data, returned = cudart.cudaGraphGetEdges(
        graph.raw_cuda_graph(), count
    )
    assert status == cudart.cudaError_t.cudaSuccess and returned == count
    return sum(
        int(edge.from_port) == 1 and int(edge.type) == 1 for edge in data[:returned]
    )


@pytest.fixture(autouse=True)
def _clear_sm_version_cache():
    from b12x._lib.intrinsics.arch import get_sm_version

    get_sm_version.cache_clear()
    yield
    get_sm_version.cache_clear()


def test_dsmem_helper_and_tc_gemv_auto_occupancy_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cluster-launch/green-ctx safety, SM120 gating, and unified occupancy ceilings."""
    for s in SM120_DSMEM_CLUSTER_SIZES:
        assert sm120_dsmem_split_eligible(s) is True
    for s in (0, 1, 3, 5, 6, 7, 16):
        assert sm120_dsmem_split_eligible(s) is False

    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "1")
    assert sm120_dsmem_split_enabled(torch.device("cpu"), num_splits=4) is False

    # Pre-SM120 blocked even with env var
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 90)
    assert sm120_dsmem_split_enabled(0, num_splits=4) is False

    # Missing CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH blocked even on SM120 + env var
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.device_cluster_launch_supported", lambda _dev: False
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _ord, stream=None: None,
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.torch.cuda.get_device_properties",
        lambda _ord: SimpleNamespace(
            major=12,
            minor=0,
            multi_processor_count=188,
            shared_memory_per_multiprocessor=102400,
            regs_per_multiprocessor=65536,
        ),
    )
    assert sm120_dsmem_cluster_feasible(0, num_splits=4) is False
    assert sm120_dsmem_split_enabled(0, num_splits=4) is False

    # Enable cluster launch attribute
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.device_cluster_launch_supported", lambda _dev: True
    )
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)

    # Both SM120 and SM121 default on for auto cluster sizes (2, 4) and off for 8.
    assert (
        sm120_dsmem_split_enabled(0, num_splits=2, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is True
    )
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is True
    )
    assert (
        sm120_dsmem_split_enabled(0, num_splits=8, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )
    assert sm120_dsmem_split_enabled(0, num_splits=8, default=True) is True
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 121)
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is True
    )
    assert (
        sm120_dsmem_split_enabled(0, num_splits=8, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    assert (
        sm120_dsmem_split_enabled(0, num_splits=8, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is True
    )
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 120)

    # Small green-context partition safety: 2-SM partition rejects sk=4/8, allows sk=2
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _ord, stream=None: 2,
    )
    assert get_active_sm_count(0) == 2
    assert sm120_dsmem_cluster_feasible(0, num_splits=2) is True
    assert sm120_dsmem_cluster_feasible(0, num_splits=4) is False
    assert sm120_dsmem_cluster_feasible(0, num_splits=8) is False
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )
    from b12x.preparation.types import CandidateResourceIneligibleError

    with pytest.raises(CandidateResourceIneligibleError, match="not supported"):
        compile_mxfp8_tc_gemv(0, 1152, 5120, 5120, 8, 4, 4, 16, use_dsmem=True)

    # 8-SM green context: sk=4 fits only <= 4 clusters (2 CTAs/SM * 8 / 4), blocking 72-block GEMV
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _ord, stream=None: 8,
    )
    assert _mxfp8_tc_gemv_auto_dsmem(0, 64, 4, 16) is True  # 4 blocks <= 4
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 4, 16) is False  # 72 blocks > 4

    # Restore full 188-SM primary context
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _ord, stream=None: None,
    )
    assert (
        sm120_dsmem_split_enabled(0, num_splits=4, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is True
    )
    assert (
        sm120_dsmem_split_enabled(0, num_splits=3, env_var="B12X_TC_GEMV_DSMEM_SPLIT")
        is False
    )

    # SMEM/register occupancy calculation matches SM120 hardware limits:
    # Heavy CTA (warps=7, regs=152, smem=28688) -> 1 CTA/SM; light CTA (warps=4, regs=56) -> 9 CTAs/SM.
    assert (
        estimate_dsmem_ctas_per_sm(
            0, threads_per_block=224, smem_bytes=28688, estimated_regs_per_thread=152
        )
        == 1
    )
    assert (
        estimate_dsmem_ctas_per_sm(
            0, threads_per_block=128, smem_bytes=2064, estimated_regs_per_thread=56
        )
        == 9
    )
    # 1 CTA/SM caps sk=4 single wave at 188 // 4 = 47 clusters (blocks 56-cluster grid)
    assert (
        sm120_dsmem_auto_enabled(
            0,
            n_blocks=56,
            split_k=4,
            warps=7,
            max_rows=32,
            n_tiles=1,
            estimated_regs_per_thread=152,
        )
        is False
    )
    assert (
        sm120_dsmem_auto_enabled(
            0,
            n_blocks=47,
            split_k=4,
            warps=7,
            max_rows=32,
            n_tiles=1,
            estimated_regs_per_thread=152,
        )
        is True
    )

    # 1. MXFP8 TC-GEMV auto occupancy gating on 188-SM RTX PRO 6000:
    # qkv_a (n=1792, n_per_cta=16 -> 112 blocks): sk=2 (112 <= 188) allowed; sk=4 (112 > 94) blocked.
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 2, 16) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 16) is False
    # shared_gate_up (n=1152, n_per_cta=16 -> 72 blocks): sk=4 (72 <= 94) allowed; sk=8 blocked.
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 4, 16, max_rows=8) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 4, 16, max_rows=32) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 8, 16) is False
    # M=64 warps=8 tightened register estimate (48 + 14*8 = 160 regs -> 1 CTA/SM -> 47 clusters max at sk=4).
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1152, 4, 16, max_rows=64, warps=8) is False
    # n_per_cta=32 (n_tiles=2): blocked in auto mode to avoid +10..14.6% regression at M=32 N=1792 sk=4.
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 32, max_rows=32, warps=4) is False
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 32, max_rows=32, warps=8) is False

    # 2. GroupedWoaTCGemvKernel auto occupancy gating:
    # g=2, r=1024 -> 128 blocks: sk=2 (128 <= 188) allowed; sk=4 (128 > 94) blocked.
    assert grouped_woa_auto_dsmem(0, 2, 1024, 4096, 8, 2, 4) is True
    assert grouped_woa_auto_dsmem(0, 2, 1024, 4096, 8, 4, 4) is False
    # g=2, r=1536 -> 192 blocks > 188: sk=2 blocked.
    assert grouped_woa_auto_dsmem(0, 2, 1536, 4096, 8, 2, 4) is False
    # g=2, r=512 -> 64 blocks <= 94: sk=4 allowed; sk=8 blocked.
    assert grouped_woa_auto_dsmem(0, 2, 512, 4096, 8, 4, 4) is True
    assert grouped_woa_auto_dsmem(0, 1, 512, 4096, 8, 8, 4) is False

    # 3. BF16 TC-GEMV auto gating: split_k == 2 or (split_k == 4 and max_rows <= 8), single cluster wave.
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    captured_tc: list[bool] = []
    monkeypatch.setattr(
        tc_mod,
        "_compile_tc_projection_cached",
        lambda _o, _m, _sk, _n, _k, _dt, _ha, _pdl, dsmem, _bd=None: captured_tc.append(
            dsmem
        ),
    )
    compile_tc_projection(0, 32, 2, 384, 5120, "float32")
    compile_tc_projection(0, 4, 4, 384, 5120, "float32")
    compile_tc_projection(0, 8, 4, 384, 5120, "float32")
    compile_tc_projection(0, 16, 4, 384, 5120, "float32")
    compile_tc_projection(0, 4, 8, 384, 5120, "float32")
    compile_tc_projection(0, 8, 4, 1536, 5120, "bfloat16")  # 96 blocks > 94 -> False
    compile_tc_projection(0, 32, 2, 2048, 5120, "bfloat16")  # 128 blocks <= 188 -> True
    compile_tc_projection(0, 16, 4, 384, 5120, "float32", use_dsmem=True)
    compile_tc_projection(0, 4, 2, 384, 5120, "float32", use_dsmem=False)
    assert captured_tc == [True, True, True, False, False, False, True, True, False]

    # 4. DualBf16TCGemvKernel auto gating:
    captured_dual: list[bool] = []
    monkeypatch.setattr(
        dual_tc_mod,
        "_compile_dual_tc_projection_cached",
        lambda _o, _m, _sk, _na, _nb, _k, _pdl, dsmem, _out_a_fp32=False: (
            captured_dual.append(dsmem)
        ),
    )
    compile_dual_tc_projection(0, 32, 2, 512, 384, 5120)
    compile_dual_tc_projection(0, 8, 4, 512, 384, 5120)
    compile_dual_tc_projection(0, 16, 4, 512, 384, 5120)
    compile_dual_tc_projection(0, 4, 8, 512, 384, 5120)
    compile_dual_tc_projection(0, 8, 4, 1536, 384, 5120)  # 120 blocks > 94 -> False
    compile_dual_tc_projection(0, 8, 2, 2560, 384, 5120)  # 184 blocks <= 188 -> True
    compile_dual_tc_projection(0, 16, 4, 512, 384, 5120, use_dsmem=True)
    assert captured_dual == [True, True, False, False, False, True, True]

    # 5. GroupedWoaTCGemvKernel compile wrapper forwarding:
    captured_woa: list[bool] = []
    monkeypatch.setattr(
        woa_tc_mod,
        "_compile_grouped_woa_tc_gemv_cached",
        lambda _o, _g, _r, _w, _m, _sk, _wp, _ir, _hd, _nd, _rd, _pd, _pdl, dsmem: (
            captured_woa.append(dsmem)
        ),
    )
    compile_grouped_woa_tc_gemv(0, 2, 1024, 4096, 8, 2, 4)
    compile_grouped_woa_tc_gemv(0, 2, 1024, 4096, 8, 4, 4)
    compile_grouped_woa_tc_gemv(0, 2, 512, 4096, 8, 4, 4)
    compile_grouped_woa_tc_gemv(0, 2, 1024, 4096, 8, 4, 4, use_dsmem=True)
    assert captured_woa == [True, False, True, True]

    # Never allow cluster size > device SM count.
    monkeypatch.setattr(
        mxfp8_tc_mod.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=4),
    )
    assert sm120_dsmem_occupancy_ok(0, 1, 4) is True
    assert sm120_dsmem_occupancy_ok(0, 1, 8) is False

    # Inside b12x no-compilation phase (reject_compile), do not trigger fallback recompile
    # when DSMEM is hardware-feasible even if grid_x > active_clusters.
    from b12x._lib import compiler
    from b12x._lib.utils import dsmem

    stub_raw = object()
    stub_launcher = SimpleNamespace(__b12x_dependencies__=(stub_raw,))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})
    monkeypatch.setattr(dsmem, "query_cluster_occupancy", lambda *_a, **_kw: (4, 32))
    assert (
        validate_launcher_dsmem_cluster(
            stub_launcher,
            grid_x=64,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            require_single_wave=True,
            ordinal=0,
        )
        is False
    )

    def reject_compile(*_a, **_kw):
        raise AssertionError("compile rejected")

    monkeypatch.setattr(compiler, "_call_cute_compile", reject_compile)
    assert (
        validate_launcher_dsmem_cluster(
            stub_launcher,
            grid_x=64,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            require_single_wave=True,
            ordinal=0,
        )
        is True
    )


def test_sm121_dsmem_auto_allows_multiwave_without_bypassing_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM121 relaxes automatic single-wave gating on full device while keeping green-ctx and explicit validation strict."""
    from b12x._lib.utils import dsmem

    stub_raw = object()
    stub_launcher = SimpleNamespace(__b12x_dependencies__=(stub_raw,))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(dsmem, "_CLUSTER_OCCUPANCY_CACHE", {})
    monkeypatch.setattr(dsmem, "query_cluster_occupancy", lambda *_a, **_kw: (4, 12))
    monkeypatch.setattr(
        dsmem.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=48),
    )
    monkeypatch.setattr(
        dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: None
    )

    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d=None: 120)
    assert sm120_dsmem_auto_requires_single_wave(0) is True

    monkeypatch.setattr(dsmem, "get_sm_version", lambda _d=None: 121)
    assert sm120_dsmem_auto_requires_single_wave(0) is False
    assert sm120_dsmem_auto_requires_single_wave(torch.device("cpu")) is True
    assert sm120_dsmem_auto_requires_single_wave("cpu") is True
    assert (
        validate_launcher_dsmem_cluster(
            stub_launcher,
            grid_x=64,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            require_single_wave=True,
            ordinal=0,
        )
        is False
    )
    assert (
        validate_launcher_dsmem_cluster(
            stub_launcher,
            grid_x=64,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            require_single_wave=sm120_dsmem_auto_requires_single_wave(0),
            ordinal=0,
        )
        is True
    )

    # Partitioned SM121 green context reverts automatic validation to single-wave.
    monkeypatch.setattr(
        dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: 8
    )
    assert sm120_dsmem_auto_requires_single_wave(0) is True
    assert (
        validate_launcher_dsmem_cluster(
            stub_launcher,
            grid_x=64,
            cluster_size=4,
            threads_per_block=128,
            dynamic_smem_bytes=2064,
            require_single_wave=sm120_dsmem_auto_requires_single_wave(0),
            ordinal=0,
        )
        is False
    )


def test_dsmem_offline_compile_worker_never_calls_cuda_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline b12x compile workers must never invoke cuda.bindings.driver."""
    import cuda.bindings.driver as cuda
    from b12x._lib import compiler
    from b12x._lib.utils import dsmem

    def _forbid(*_args, **_kwargs):
        raise AssertionError("CUDA driver API called inside offline compile worker")

    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 0)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (12, 0))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=None: SimpleNamespace(
            major=12,
            minor=0,
            multi_processor_count=188,
            shared_memory_per_multiprocessor=101376,
            regs_per_multiprocessor=65536,
        ),
    )
    monkeypatch.setattr(dsmem, "_CLUSTER_LAUNCH_CACHE", {})
    for fn in (
        "cuInit",
        "cuDeviceGet",
        "cuDeviceGetAttribute",
        "cuStreamGetGreenCtx",
        "cuGreenCtxGetDevResource",
        "cuOccupancyMaxPotentialClusterSize",
        "cuOccupancyMaxActiveClusters",
    ):
        if hasattr(cuda, fn):
            monkeypatch.setattr(cuda, fn, _forbid)

    assert dsmem.device_cluster_launch_supported(0) is True
    assert dsmem.get_active_sm_count(0) == 188
    assert dsmem.sm120_dsmem_auto_requires_single_wave(0) is True
    assert (
        dsmem.sm120_dsmem_auto_enabled(
            0,
            n_blocks=16,
            split_k=2,
            warps=4,
            max_rows=8,
            n_tiles=1,
            default=True,
        )
        is True
    )
    assert dsmem.sm120_dsmem_context_key(0, default=True) == (True, 188)
    stub = SimpleNamespace(__b12x_dependencies__=(object(),))
    assert (
        dsmem.validate_launcher_dsmem_cluster(
            stub,
            grid_x=16,
            cluster_size=2,
            threads_per_block=128,
            dynamic_smem_bytes=36864,
            require_single_wave=True,
            ordinal=0,
        )
        is True
    )

    # Even outside offline worker, CUDA_VISIBLE_DEVICES="" before CUDA init must not touch driver.
    monkeypatch.setattr(compiler, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert dsmem.device_cluster_launch_supported(0) is False
    assert dsmem.get_active_sm_count(0) == 188


def test_preparation_program_cache_isolates_dsmem_env_and_green_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Toggling DSMEM env vars or green-ctx SM count never serves stale preparation caches."""
    from b12x.gemm.bf16_gemv._preparation import compile_gemv
    from b12x.gemm.blockscaled._preparation import compile_packed

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.device_cluster_launch_supported", lambda _dev: True
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.torch.cuda.get_device_properties",
        lambda _ord: SimpleNamespace(multi_processor_count=188),
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _ord, stream=None: None,
    )
    for var in (
        "B12X_SM120_DSMEM_SPLIT",
        "B12X_TC_GEMV_DSMEM_SPLIT",
        "B12X_SM120_CONSUMER_PDL",
        "B12X_BF16_GEMV_PDL",
        "B12X_MXFP8_TC_GEMV_PDL",
        "B12X_NVFP4_TC_GEMV_PDL",
    ):
        monkeypatch.delenv(var, raising=False)

    assert sm120_dsmem_context_key(0) == (True, 188)

    cases = [
        ("bf16_gemv", compile_gemv, ({"q": 1}, {"c": 1}, 0)),
        (
            "blockscaled",
            compile_packed,
            ({"q": 1}, {"c": 1}, None, None, 0, 188, (12, 0)),
        ),
    ]
    for label, factory, args in cases:
        calls: list[object] = []

        def _stub(*_args, _calls=calls):
            tok = object()
            _calls.append(tok)
            return tok

        with monkeypatch.context() as mp:
            mp.setattr(factory, "_function", _stub)
            mp.setattr(
                "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
                lambda _ord, stream=None: None,
            )
            with PreparationProgramCache().activate():
                mp.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
                e_off = factory(*args)
                assert factory(*args) is e_off
                assert len(calls) == 1

                mp.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
                e_on_188 = factory(*args)
                assert e_on_188 is not e_off, (
                    f"{label}: stale cache after enabling DSMEM"
                )
                assert factory(*args) is e_on_188
                assert len(calls) == 2

                # Switch to an 8-SM green context -> must not serve 188-SM DSMEM preparation.
                mp.setattr(
                    "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
                    lambda _ord, stream=None: 8,
                )
                e_on_8 = factory(*args)
                assert e_on_8 is not e_on_188, (
                    f"{label}: stale cache after green-ctx SM change"
                )
                assert len(calls) == 3

                # Back to DSMEM=0 -> hits original e_off entry cleanly.
                mp.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
                assert factory(*args) is e_off
                assert len(calls) == 3


@torch.inference_mode()
def test_l2_splitk_requires_scratch_and_flags_value_error() -> None:
    """All 5 TC-GEMV launchers raise ValueError when split_k > 1, use_dsmem=False, and scratch/flags is None."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    split_k = 2
    err_match = "split_k > 1 without DSMEM requires scratch and flags buffers"

    # 1. DualBf16TCGemvKernel
    m, n_a, n_b, k = 8, 64, 64, 512
    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    wa = torch.zeros((n_a, k), dtype=torch.bfloat16, device=device)
    wb = torch.zeros((n_b, k), dtype=torch.bfloat16, device=device)
    oa = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob = torch.empty((m, n_b), dtype=torch.float32, device=device)
    sc = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, split_k), dtype=torch.float32, device=device
    )
    fl = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    dual_fn = compile_dual_tc_projection(
        ordinal, m, split_k, n_a, n_b, k, use_dsmem=False
    )
    for bad_sc, bad_fl in ((None, None), (None, fl), (sc, None)):
        with pytest.raises(ValueError, match=err_match):
            dual_fn(x, wa, wb, oa, ob, scratch=bad_sc, flags=bad_fl)

    # 2. TensorCoreGemvKernel
    tc_out = torch.empty((m, n_a), dtype=torch.float32, device=device)
    tc_sc = torch.empty(
        tc_splitk_scratch_bytes(m, n_a, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    tc_fl = torch.zeros(
        tc_splitk_flags_bytes(n_a, split_k) // 4, dtype=torch.uint32, device=device
    )
    tc_fn = compile_tc_projection(
        ordinal, m, split_k, n_a, k, "float32", use_dsmem=False
    )
    for bad_sc, bad_fl in ((None, None), (None, tc_fl), (tc_sc, None)):
        with pytest.raises(ValueError, match=err_match):
            tc_fn(x, wa, tc_out, scratch=bad_sc, flags=bad_fl)

    # 3. MXFP8MultiRowTCGemvKernel (plain + rope)
    wm, sm = _make_mxfp8_weight(128, k, device, seed=901)
    mx_out = torch.empty((m, 128), dtype=torch.bfloat16, device=device)
    mx_sc = torch.empty(
        mxfp8_tc_gemv_partials_bytes(m, 128, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    mx_fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(128, split_k) // 4, dtype=torch.uint32, device=device
    )
    mx_fn = compile_mxfp8_tc_gemv(ordinal, 128, k, k, m, split_k, 4, use_dsmem=False)
    for bad_sc, bad_fl in ((None, None), (None, mx_fl), (mx_sc, None)):
        with pytest.raises(ValueError, match=err_match):
            mx_fn(x, wm, sm, mx_out, bad_sc, bad_fl, None)

    cos_sin = torch.zeros((m, 64), dtype=torch.float32, device=device)
    mx_rope_fn = compile_mxfp8_tc_gemv_rope(
        ordinal, 128, k, k, m, split_k, 4, head_dim=128, use_dsmem=False
    )
    for bad_sc, bad_fl in ((None, None), (None, mx_fl), (mx_sc, None)):
        with pytest.raises(ValueError, match=err_match):
            mx_rope_fn(x, wm, sm, mx_out, cos_sin, bad_sc, bad_fl, None)

    # 4. GroupedWoaTCGemvKernel
    groups, rank, width = 2, 128, 512
    wo_src = torch.zeros((m, groups, width), dtype=torch.bfloat16, device=device)
    wo_w, wo_s = _make_mxfp8_weight(groups * rank, width, device, seed=902)
    wo_out = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
    wo_sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    wo_fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, split_k) // 4,
        dtype=torch.uint32,
        device=device,
    )
    wo_fn = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, m, split_k, 4, use_dsmem=False
    )
    for bad_sc, bad_fl in ((None, None), (None, wo_fl), (wo_sc, None)):
        with pytest.raises(ValueError, match=err_match):
            wo_fn(wo_src, None, None, wo_w, wo_s, wo_out, bad_sc, bad_fl, None)


@torch.inference_mode()
@pytest.mark.parametrize("split_k", [2, 4, 8])
def test_tc_gemv_dsmem_cluster_splitk_0ulp_parity(split_k: int) -> None:
    """All four TC-GEMV DSMEM cluster split-K kernels are 0-ULP bit-exact vs L2 split-K."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(1200 + split_k)

    # 1. TensorCoreGemvKernel (router N=384, K=5120, FP32 & BF16, M in {1, 8, 16})
    for m, out_dtype in ((1, "float32"), (8, "float32"), (16, "bfloat16")):
        n, k = 384, 5120
        dt = getattr(torch, out_dtype)
        x = (torch.randn((m, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        w = (torch.randn((n, k), generator=gen) * 0.2).to(
            device=device, dtype=torch.bfloat16
        )
        sc = torch.empty(
            tc_splitk_scratch_bytes(m, n, split_k) // 4,
            dtype=torch.float32,
            device=device,
        )
        fl = torch.zeros(
            tc_splitk_flags_bytes(n, split_k) // 4, dtype=torch.uint32, device=device
        )
        out_ref = torch.empty((m, n), dtype=dt, device=device)
        out_got = torch.empty((m, n), dtype=dt, device=device)
        compile_tc_projection(ordinal, m, split_k, n, k, out_dtype, use_dsmem=False)(
            x, w, out_ref, scratch=sc, flags=fl
        )
        compile_tc_projection(ordinal, m, split_k, n, k, out_dtype, use_dsmem=True)(
            x, w, out_got, scratch=None, flags=None
        )
        torch.cuda.synchronize(device)
        view_dt = torch.uint32 if dt == torch.float32 else torch.uint16
        assert torch.equal(out_got.view(view_dt), out_ref.view(view_dt))

    # 2. DualBf16TCGemvKernel
    m, n_a, n_b, k = 8, 512, 384, 5120
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_a = (torch.randn((n_a, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_b = (torch.randn((n_b, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc = torch.empty(
        dual_tc_scratch_numel(n_a, n_b, m, split_k), dtype=torch.float32, device=device
    )
    fl = torch.zeros(dual_tc_flags_numel(n_a, n_b), dtype=torch.uint32, device=device)
    oa_ref = torch.empty((m, n_a), dtype=torch.bfloat16, device=device)
    ob_ref = torch.empty((m, n_b), dtype=torch.float32, device=device)
    oa_got, ob_got = torch.empty_like(oa_ref), torch.empty_like(ob_ref)
    compile_dual_tc_projection(ordinal, m, split_k, n_a, n_b, k, use_dsmem=False)(
        x, w_a, w_b, oa_ref, ob_ref, scratch=sc, flags=fl
    )
    compile_dual_tc_projection(ordinal, m, split_k, n_a, n_b, k, use_dsmem=True)(
        x, w_a, w_b, oa_got, ob_got, scratch=None, flags=None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(oa_got.view(torch.uint16), oa_ref.view(torch.uint16))
    assert torch.equal(ob_got.view(torch.uint32), ob_ref.view(torch.uint32))

    # 3. GroupedWoaTCGemvKernel (plain + inv-RoPE)
    m, groups, rank, width = 8, 2, 1024, 4096
    src = (torch.randn((m, groups, width), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wa, sa = _make_mxfp8_weight(groups * rank, width, device, seed=1210 + split_k)
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs_cache = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, split_k) // 4,
        dtype=torch.uint32,
        device=device,
    )
    for inv_rope in (False, True):
        out_ref = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        out_got = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            split_k,
            4,
            fuse_inv_rope=inv_rope,
            use_dsmem=False,
        )(src, pos, cs_cache, wa, sa, out_ref, sc, fl, None)
        compile_grouped_woa_tc_gemv(
            ordinal,
            groups,
            rank,
            width,
            m,
            split_k,
            4,
            fuse_inv_rope=inv_rope,
            use_dsmem=True,
        )(src, pos, cs_cache, wa, sa, out_got, None, None, None)
        torch.cuda.synchronize(device)
        assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))

    # 4. MXFP8MultiRowTCGemvKernel (plain qkv_a + fused RoPE + CUDA-graph replay)
    m, n, k = 8, 2112, 5120
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wm, sm = _make_mxfp8_weight(n, k, device, seed=1220 + split_k)
    sc = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, split_k) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_got = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv(ordinal, n, k, k, m, split_k, 4, use_dsmem=False)(
        x, wm, sm, out_ref, sc, fl, None
    )
    dsmem_fn = compile_mxfp8_tc_gemv(ordinal, n, k, k, m, split_k, 4, use_dsmem=True)
    dsmem_fn(x, wm, sm, out_got, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_got.view(torch.uint16), out_ref.view(torch.uint16))

    out_graph = torch.empty_like(out_got)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dsmem_fn(x, wm, sm, out_graph, None, None, None)
    out_graph.zero_()
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    assert torch.equal(out_graph.view(torch.uint16), out_ref.view(torch.uint16))

    n_rope = 1024
    wr, sr = _make_mxfp8_weight(n_rope, k, device, seed=1230 + split_k)
    cos_sin = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    sc_r = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n_rope, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl_r = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n_rope, split_k) // 4,
        dtype=torch.uint32,
        device=device,
    )
    or_ref = torch.empty((m, n_rope), dtype=torch.bfloat16, device=device)
    or_got = torch.empty((m, n_rope), dtype=torch.bfloat16, device=device)
    compile_mxfp8_tc_gemv_rope(ordinal, n_rope, k, k, m, split_k, 4, use_dsmem=False)(
        x, wr, sr, or_ref, cos_sin, sc_r, fl_r, None
    )
    compile_mxfp8_tc_gemv_rope(ordinal, n_rope, k, k, m, split_k, 4, use_dsmem=True)(
        x, wr, sr, or_got, cos_sin, None, None, None
    )
    torch.cuda.synchronize(device)
    assert torch.equal(or_got.view(torch.uint16), or_ref.view(torch.uint16))

    # 5. MXFP8 n_per_cta=32 + combined consumer PDL & DSMEM + fail-closed missing scratch/flags
    m32, n32, k32 = 8, 1792, 5120
    x32 = (torch.randn((m32, k32), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w32, s32 = _make_mxfp8_weight(n32, k32, device, seed=1240 + split_k)
    sc32 = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m32, n32, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl32 = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n32, split_k) // 4, dtype=torch.uint32, device=device
    )
    o32_ref = torch.empty((m32, n32), dtype=torch.bfloat16, device=device)
    o32_got = torch.empty((m32, n32), dtype=torch.bfloat16, device=device)
    ref32 = compile_mxfp8_tc_gemv(
        ordinal,
        n32,
        k32,
        k32,
        m32,
        split_k,
        4,
        n_per_cta=32,
        use_pdl=False,
        use_dsmem=False,
    )
    with pytest.raises(ValueError, match="requires scratch and flags"):
        ref32(x32, w32, s32, o32_ref, None, None, None)
    ref32(x32, w32, s32, o32_ref, sc32, fl32, None)
    compile_mxfp8_tc_gemv(
        ordinal,
        n32,
        k32,
        k32,
        m32,
        split_k,
        4,
        n_per_cta=32,
        use_pdl=True,
        use_dsmem=True,
    )(x32, w32, s32, o32_got, None, None, None)
    torch.cuda.synchronize(device)
    assert torch.equal(o32_got.view(torch.uint16), o32_ref.view(torch.uint16))


@torch.inference_mode()
def test_dsmem_2byte_aligned_bf16_out_and_pdl_sass_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 2B-aligned BF16 out with DSMEM, consistent error text, and PDL+DSMEM SASS."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(1300)

    # 1. 2-byte-aligned BF16 output slice with scratch=None/flags=None on DSMEM TC-GEMV.
    m, n, k, sk = 4, 128, 1024, 2
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    wb = (torch.randn((n, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    sc = torch.empty(
        tc_splitk_scratch_bytes(m, n, sk) // 4, dtype=torch.float32, device=device
    )
    fl = torch.zeros(
        tc_splitk_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )
    out_ref = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    compile_tc_projection(
        ordinal, m, sk, n, k, "bfloat16", use_pdl=False, use_dsmem=False
    )(x, wb, out_ref, scratch=sc, flags=fl)

    backing = torch.empty(m * n + 1, dtype=torch.bfloat16, device=device)
    out_2b = backing[1:].view(m, n)
    assert out_2b.data_ptr() % 4 == 2
    compile_tc_projection(
        ordinal, m, sk, n, k, "bfloat16", use_pdl=True, use_dsmem=True
    )(x, wb, out_2b, scratch=None, flags=None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_2b.view(torch.uint16), out_ref.view(torch.uint16))

    # 2. Consistent error message on MXFP8 fused-RoPE when split_k > 1 without DSMEM.
    wr, sr = _make_mxfp8_weight(128, k, device, seed=1301)
    cs = torch.randn((m, 64), generator=gen, dtype=torch.float32).to(device)
    or_buf = torch.empty((m, 128), dtype=torch.bfloat16, device=device)
    rope_ref = compile_mxfp8_tc_gemv_rope(ordinal, 128, k, k, m, sk, 4, use_dsmem=False)
    with pytest.raises(
        ValueError, match="split_k > 1 without DSMEM requires scratch and flags buffers"
    ):
        rope_ref(x, wr, sr, or_buf, cs, None, None, None)

    # 3. SASS audit for combined use_pdl=True, use_dsmem=True across all 4 families.
    from .test_sm120_decode_pdl import _extract_em_cuda_cubins, _find_cuobjdump

    cuobjdump = _find_cuobjdump()
    if cuobjdump is None:
        return

    cache_dir = tmp_path / "dsmem_pdl_sass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(cache_dir))

    cached_fns = (
        compile_tc_projection,
        compile_dual_tc_projection,
        compile_mxfp8_tc_gemv,
        compile_mxfp8_tc_gemv_rope,
        compile_grouped_woa_tc_gemv,
    )
    clear_compile_cache()
    for fn in cached_fns:
        fn.cache_clear()
    try:
        compile_tc_projection(
            ordinal, 8, 4, 384, 5120, "float32", use_pdl=True, use_dsmem=True
        )
        compile_dual_tc_projection(
            ordinal, 8, 4, 512, 384, 5120, use_pdl=True, use_dsmem=True
        )
        compile_mxfp8_tc_gemv(
            ordinal, 2112, 5120, 5120, 8, 2, 4, use_pdl=True, use_dsmem=True
        )
        compile_mxfp8_tc_gemv_rope(
            ordinal, 1024, 5120, 5120, 8, 2, 4, use_pdl=True, use_dsmem=True
        )
        compile_grouped_woa_tc_gemv(
            ordinal,
            2,
            1024,
            4096,
            8,
            2,
            4,
            fuse_inv_rope=True,
            use_pdl=True,
            use_dsmem=True,
        )
    finally:
        clear_compile_cache()
        for fn in cached_fns:
            fn.cache_clear()

    objs = sorted(cache_dir.rglob("*.o"))
    assert len(objs) >= 5, (
        f"expected >= 5 compiled DSMEM+PDL objects, found {len(objs)}"
    )
    ldg_re = re.compile(r"\b(LDG|UTMALDG|LDGSTS)\b")
    audited = 0
    for obj in objs:
        for cubin in _extract_em_cuda_cubins(obj):
            with tempfile.NamedTemporaryFile(suffix=".cubin") as tf:
                tf.write(cubin)
                tf.flush()
                sass = subprocess.check_output([cuobjdump, "-sass", tf.name], text=True)
            for block in re.split(r"(?=Function\s*:\s*)", sass):
                m_fn = re.search(r"Function\s*:\s*(\S+)", block)
                if not m_fn:
                    continue
                audited += 1
                fname = m_fn.group(1)
                acq_seen = False
                before_acq: list[str] = []
                ldg_const: list[str] = []
                for line in block.splitlines():
                    if "ACQBULK" in line:
                        acq_seen = True
                    if ldg_re.search(line):
                        if not acq_seen:
                            before_acq.append(line.strip())
                        if "CONSTANT" in line:
                            ldg_const.append(line.strip())
                assert acq_seen, f"{fname}: missing ACQBULK in SASS"
                assert not before_acq, (
                    f"{fname}: hoisted {len(before_acq)} LDG(s) above ACQBULK: "
                    f"{before_acq[:3]}"
                )
                assert not ldg_const, (
                    f"{fname}: LDG.E.CONSTANT in PDL+DSMEM SASS: {ldg_const[:3]}"
                )
    assert audited >= 5


@torch.inference_mode()
def test_dsmem_real_green_ctx_occupancy_and_zero_scratch_bloat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify real SM120 green-ctx occupancy detection and zero L2 split-K VRAM allocation."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

    streams, _ = split_device_green_ctx_by_sm_count(device, [8])
    gstream = streams[0]

    # 1. Real CUDA driver green-context SM count and cluster occupancy query
    total_sms = int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
    assert get_active_sm_count(ordinal, stream=gstream) == 8
    assert get_active_sm_count(ordinal) == total_sms

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    fn_primary = compile_mxfp8_tc_gemv(ordinal, 1152, 5120, 5120, 8, 4, 4, 16)
    assert getattr(fn_primary, "use_dsmem", False) is True

    pot_primary, act_primary = query_cluster_occupancy(
        fn_primary.__b12x_dependencies__[0],
        grid_x=72,
        cluster_size=4,
        threads_per_block=128,
        dynamic_smem_bytes=dsmem_partials_smem_bytes(4, 8, 1),
        ordinal=ordinal,
    )
    pot_green, act_green = query_cluster_occupancy(
        fn_primary.__b12x_dependencies__[0],
        grid_x=72,
        cluster_size=4,
        threads_per_block=128,
        dynamic_smem_bytes=dsmem_partials_smem_bytes(4, 8, 1),
        ordinal=ordinal,
        stream=gstream,
    )
    assert (
        pot_primary >= 4 and act_primary >= total_sms // 4 and act_primary > act_green
    )
    assert pot_green >= 4 and act_green <= 4

    # On 8-SM green context stream, 72-block sk=4 must automatically gate to L2.
    with torch.cuda.stream(gstream):
        fn_green = compile_mxfp8_tc_gemv(ordinal, 1152, 5120, 5120, 8, 4, 4, 16)
        assert getattr(fn_green, "use_dsmem", True) is False

    # Heavy n_per_cta=32 M=32 N=1792 sk=4 automatically gates to L2 on primary stream too.
    fn_heavy = compile_mxfp8_tc_gemv(ordinal, 1792, 5120, 5120, 32, 4, 4, 32)
    assert getattr(fn_heavy, "use_dsmem", True) is False

    # 2. Preparation memory requirements: DSMEM saves 100% of L2 split-K scratch/flags VRAM
    from b12x.gemm.bf16_gemv import _preparation as bf16_prep
    from b12x.gemm.bf16_gemv._tuning import GemvConfig
    from b12x.preparation import Selection, detect_device

    detected = detect_device(device)
    gen = torch.Generator(device="cpu").manual_seed(2026)
    x_bf = (torch.randn((8, 5120), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w_bf = (torch.randn((384, 5120), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    query = bf16_prep.query_from_call(x_bf, w_bf, output_dtype=torch.float32)
    override = GemvConfig(backend="tc", split_k=4)

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    plan_l2 = bf16_prep.plan(query, override=override)
    selection = Selection(
        component_id=plan_l2.contract.component_id,
        query=query,
        config=override,
        source="override",
    )
    mem_l2 = plan_l2._memory_requirements(override, detected)
    state_l2 = plan_l2._materialize(selection, detected)
    out_l2 = state_l2.run(x_bf, w_bf)

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    plan_ds = bf16_prep.plan(query, override=override)
    mem_ds = plan_ds._memory_requirements(override, detected)
    state_ds = plan_ds._materialize(selection, detected)
    out_ds = state_ds.run(x_bf, w_bf)
    torch.cuda.synchronize(device)

    assert mem_l2.scratch_nbytes > 0 and len(mem_l2.persistent) == 0
    assert len(mem_ds.persistent) == 0 and mem_ds.scratch_nbytes == 0
    assert state_l2.required_workspace > 0
    assert state_ds.required_workspace == 0
    assert getattr(state_ds.launcher, "use_dsmem", False) is True
    assert torch.equal(out_ds.view(torch.uint32), out_l2.view(torch.uint32))

    # Also verify blockscaled MXFP8 TC-GEMV preparation saves split-K scratch & flags VRAM.
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery
    from b12x.preparation.types import _plan_scope

    bs_query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        in_features=5120,
        padded_in_features=5120,
        out_features=1152,
        activation_mode="a16",
        source_activation="identity",
        allow_bf16_atomic_reduction=True,
        activation_scale_available=False,
        global_scale_kind="none",
        source_contiguous=True,
        source_aligned=True,
        output_mode="functional",
        workspace_form="owned",
        workspace_nbytes=None,
    )
    bs_cfg = BlockscaledConfig(
        mode="a16",
        a16_backend="tc_gemv",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
    )
    bs_plan = bs_prep.plan(bs_query, override=bs_cfg)
    bs_sel = Selection(
        component_id=bs_plan.contract.component_id,
        query=bs_query,
        config=bs_cfg,
        source="override",
    )

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    bs_mem_l2 = bs_plan.memory_requirements()
    with _plan_scope(bs_plan):
        bs_state_l2 = bs_plan._materialize(bs_sel, detected)
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    bs_mem_ds = bs_plan.memory_requirements()
    with _plan_scope(bs_plan):
        bs_state_ds = bs_plan._materialize(bs_sel, detected)

    assert bs_state_l2.workspace is not None and bs_state_l2.tc_flags is None
    assert bs_state_ds.workspace is None and bs_state_ds.tc_flags is None
    assert getattr(bs_state_ds.programs["gemm"], "use_dsmem", False) is True
    assert sum(p.required_nbytes for p in bs_mem_ds.persistent) < sum(
        p.required_nbytes for p in bs_mem_l2.persistent
    )

    # Also verify wo_projection A16 TC-GEMV preparation skips split-K scratch & flags VRAM.
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection._tc_gemv import (
        wo_a16_tc_gemv_scratch_bytes,
        wo_a16_tc_gemv_tmp_bytes,
    )
    from b12x.gemm.wo_projection._tuning import WoProjectionConfig

    wo_caps = wo_prep.WOProjectionScratchCaps(
        max_tokens=8, groups=2, group_width=4096, rank=512, hidden=5120, device=device
    )
    wo_cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        wo_a_split_k=4,
        wo_a_warps=4,
        wo_b_warps=4,
        decode_tile_n=16,
    )
    wo_plan = wo_prep.plan(wo_caps, override=wo_cfg)
    wo_sel = Selection(
        component_id=wo_plan.contract.component_id,
        query=wo_plan.query,
        config=wo_cfg,
        source="override",
    )

    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    wo_mem_l2 = wo_plan._memory_requirements(wo_cfg, detected)
    wo_state_l2 = wo_plan._materialize(wo_sel, detected)
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    wo_mem_ds = wo_plan._memory_requirements(wo_cfg, detected)
    wo_state_ds = wo_plan._materialize(wo_sel, detected)

    assert wo_mem_l2.scratch_nbytes == wo_a16_tc_gemv_scratch_bytes(8, 2, 512, 4)
    assert wo_mem_ds.scratch_nbytes == wo_a16_tc_gemv_tmp_bytes(8, 2, 512)
    assert wo_mem_ds.scratch_nbytes < wo_mem_l2.scratch_nbytes
    assert len(wo_mem_l2.persistent) == 0 and len(wo_mem_ds.persistent) == 0
    assert (
        wo_state_l2._scratch_state.use_dsmem is False
        and wo_state_ds._scratch_state.use_dsmem is True
    )
    assert getattr(wo_state_ds.a16_wo_a, "use_dsmem", False) is True


@torch.inference_mode()
@pytest.mark.parametrize("split_k", [2, 4])
@pytest.mark.parametrize("fuse_inv_rope", [False, True])
def test_grouped_woa_dsmem_pdl_delayed_producer_consumer_graph(
    split_k: int, fuse_inv_rope: bool
) -> None:
    """GroupedWoaTCGemvKernel with DSMEM + PDL emits launch_dependents strictly after cluster_wait + stores + sync_threads (0/10 corruption)."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    gen = torch.Generator(device="cpu").manual_seed(
        1700 + split_k * 10 + int(fuse_inv_rope)
    )
    m, groups, rank, width = 8, 2, 512, 2048
    delay_ns = 300_000

    src_golden = (torch.randn((m, groups, width), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    src_buf = torch.empty_like(src_golden)
    wa, sa = _make_mxfp8_weight(
        groups * rank, width, device, seed=1800 + split_k * 10 + int(fuse_inv_rope)
    )
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs = torch.randn((16, 64), generator=gen, dtype=torch.float32).to(device)
    sc = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, split_k) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, split_k) // 4,
        dtype=torch.uint32,
        device=device,
    )
    out_ref = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
    out_dsmem = torch.empty_like(out_ref)
    out_probe = torch.empty_like(out_ref)

    compile_grouped_woa_tc_gemv(
        ordinal,
        groups,
        rank,
        width,
        m,
        split_k,
        4,
        fuse_inv_rope=fuse_inv_rope,
        use_pdl=False,
        use_dsmem=False,
    )(src_golden, pos, cs, wa, sa, out_ref, sc, fl, None)
    torch.cuda.synchronize(device)

    fn_woa = compile_grouped_woa_tc_gemv(
        ordinal,
        groups,
        rank,
        width,
        m,
        split_k,
        4,
        fuse_inv_rope=fuse_inv_rope,
        use_pdl=True,
        use_dsmem=True,
    )
    in_bytes = src_golden.numel() * src_golden.element_size()
    out_bytes = out_dsmem.numel() * out_dsmem.element_size()
    in_grid = (triton.cdiv(in_bytes, 1024),)
    out_grid = (triton.cdiv(out_bytes, 1024),)

    def _run_body() -> None:
        _delayed_copy_u8[in_grid](
            src_golden.view(torch.uint8).view(-1),
            src_buf.view(torch.uint8).view(-1),
            in_bytes,
            DELAY_NS=delay_ns,
            launch_pdl=True,
        )
        fn_woa(src_buf, pos, cs, wa, sa, out_dsmem, None, None, None)
        _dependent_copy_u8[out_grid](
            out_dsmem.view(torch.uint8).view(-1),
            out_probe.view(torch.uint8).view(-1),
            out_bytes,
            launch_pdl=True,
        )

    # Warmup outside capture
    src_buf.zero_()
    out_dsmem.zero_()
    out_probe.zero_()
    _run_body()
    torch.cuda.synchronize(device)
    assert torch.equal(out_dsmem.view(torch.uint16), out_ref.view(torch.uint16))
    assert torch.equal(out_probe.view(torch.uint16), out_ref.view(torch.uint16))

    # Capture CUDA graph and verify programmatic dependency edges on BOTH sides
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    try:
        with torch.cuda.graph(graph):
            _run_body()
        graph.instantiate()
        prog_edges = _count_programmatic_graph_edges(graph)
        assert prog_edges >= 2, (
            f"Expected >= 2 programmatic PDL edges around DSMEM GroupedWoa, got {prog_edges}"
        )

        # Replay 10 times with aggressive poisoning -> 0/10 corruption
        for it in range(10):
            src_buf.zero_()
            out_dsmem.zero_()
            out_probe.zero_()
            torch.cuda.synchronize(device)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(
                out_dsmem.view(torch.uint16), out_ref.view(torch.uint16)
            ), f"GroupedWoa DSMEM+PDL output corrupted at iter {it}"
            assert torch.equal(
                out_probe.view(torch.uint16), out_ref.view(torch.uint16)
            ), f"Dependent PDL consumer read stale GroupedWoa DSMEM output at iter {it}"
    finally:
        graph.reset()


def test_sm121_dsmem_multiwave_auto_gating_and_green_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SM121 allows multi-wave sk=2/4 DSMEM on full device while keeping green-ctx and safety guards."""
    from b12x.gemm.bf16_gemv._dual_tc import _dual_tc_auto_dsmem
    from b12x.gemm.bf16_gemv._tensor_core import tc_gemv_auto_dsmem

    monkeypatch.setattr("b12x._lib.utils.dsmem.get_sm_version", lambda _dev: 121)
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.device_cluster_launch_supported", lambda _dev: True
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem.torch.cuda.get_device_properties",
        lambda _ord: SimpleNamespace(
            multi_processor_count=48,
            shared_memory_per_multiprocessor=101376,
            regs_per_multiprocessor=65536,
        ),
    )
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _o, stream=None: None,
    )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    assert sm120_dsmem_auto_requires_single_wave(0) is False
    assert sm120_dsmem_auto_requires_single_wave(torch.device("cpu")) is True
    assert sm120_dsmem_auto_requires_single_wave("cpu") is True

    # Full 48-SM SM121: multi-wave sk=2 and sk=4 enabled by default across decode shapes
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 2, 16, max_rows=6) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 16, max_rows=6) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 5120, 4, 16, max_rows=6) is True
    assert grouped_woa_auto_dsmem(0, 2, 1024, 4096, 6, 2, 4) is True
    assert grouped_woa_auto_dsmem(0, 2, 1024, 4096, 6, 4, 4) is True
    assert _dual_tc_auto_dsmem(0, 6, 2, 512, 384, 5120) is True
    assert _dual_tc_auto_dsmem(0, 6, 4, 512, 384, 5120) is True
    assert tc_gemv_auto_dsmem(0, 6, 4, 32320, 5120) is True

    # Safety guards remain enforced on SM121: sk=8, n_tiles=2 (n_per_cta=32), BF16 max_rows>8 at sk=4
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 8, 16, max_rows=6) is False
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 32, max_rows=32, warps=4) is False
    assert tc_gemv_auto_dsmem(0, 16, 4, 384, 5120) is False
    assert _dual_tc_auto_dsmem(0, 16, 4, 512, 384, 5120) is False

    # Partitioned 8-SM green context on SM121 reverts to single-wave residency cap
    monkeypatch.setattr(
        "b12x._lib.utils.dsmem._stream_green_ctx_sm_count",
        lambda _o, stream=None: 8,
    )
    assert sm120_dsmem_auto_requires_single_wave(0) is True
    assert _mxfp8_tc_gemv_auto_dsmem(0, 1792, 4, 16, max_rows=6) is False
    assert _mxfp8_tc_gemv_auto_dsmem(0, 64, 4, 16, max_rows=6) is True


@torch.inference_mode()
def test_sm121_multiwave_dsmem_0ulp_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default-on multi-wave auto DSMEM selects DSMEM on SM121 and matches L2 split-K bit-for-bit."""
    device = _require_sm120()
    ordinal = int(device.index or 0)
    from b12x._lib.intrinsics.arch import get_sm_version

    if get_sm_version(ordinal) != 121:
        pytest.skip("SM121 multi-wave parity test runs on GB10 (SM121)")

    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    gen = torch.Generator(device="cpu").manual_seed(121)

    # 1. MXFP8 TC-GEMV qkv_a (N=1792 -> 112 blocks, > 24 single-wave cap on 48 SMs), sk=4
    m, n, k, sk = 6, 1792, 5120, 4
    x = (torch.randn((m, k), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    w, s = _make_mxfp8_weight(n, k, device, seed=1211)
    out_auto = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    out_l2 = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    ws = torch.empty(
        mxfp8_tc_gemv_workspace_bytes(m, n, sk) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl = torch.zeros(
        mxfp8_tc_gemv_flags_bytes(n, sk) // 4, dtype=torch.uint32, device=device
    )

    fn_auto = compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, 16)
    fn_l2 = compile_mxfp8_tc_gemv(ordinal, n, k, k, m, sk, 4, 16, use_dsmem=False)
    assert getattr(fn_auto, "use_dsmem", False) is True
    fn_auto(x, w, s, out_auto, None, None, None)
    fn_l2(x, w, s, out_l2, ws, fl, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_auto.view(torch.uint16), out_l2.view(torch.uint16))

    # 2. Grouped WoA MXFP8 (2x1024x4096 -> 128 blocks, > 48 single-wave cap on 48 SMs), sk=2
    groups, rank, width, sk_wo = 2, 1024, 4096, 2
    src = (torch.randn((m, groups, width), generator=gen) * 0.2).to(
        device=device, dtype=torch.bfloat16
    )
    pos = torch.arange(m, dtype=torch.int64, device=device)
    cs = torch.randn((32, 64), generator=gen, dtype=torch.float32).to(device)
    w_wo, s_wo = _make_mxfp8_weight(groups * rank, width, device, seed=1212)
    out_wo_auto = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
    out_wo_l2 = torch.empty((m, groups * rank), dtype=torch.bfloat16, device=device)
    ws_wo = torch.empty(
        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, sk_wo) // 4,
        dtype=torch.float32,
        device=device,
    )
    fl_wo = torch.zeros(
        wo_a16_tc_gemv_flags_bytes(groups, rank, sk_wo) // 4,
        dtype=torch.uint32,
        device=device,
    )

    fn_wo_auto = compile_grouped_woa_tc_gemv(
        ordinal, groups, rank, width, m, sk_wo, 4, fuse_inv_rope=True
    )
    fn_wo_l2 = compile_grouped_woa_tc_gemv(
        ordinal,
        groups,
        rank,
        width,
        m,
        sk_wo,
        4,
        fuse_inv_rope=True,
        use_dsmem=False,
    )
    assert getattr(fn_wo_auto, "use_dsmem", False) is True
    fn_wo_auto(src, pos, cs, w_wo, s_wo, out_wo_auto, None, None, None)
    fn_wo_l2(src, pos, cs, w_wo, s_wo, out_wo_l2, ws_wo, fl_wo, None)
    torch.cuda.synchronize(device)
    assert torch.equal(out_wo_auto.view(torch.uint16), out_wo_l2.view(torch.uint16))
