"""CPU and GPU tests for NRV2 (PRQ2) and NRV3 (PRQ3) TC-GEMV K256 pipelining and DSMEM split-K."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils import device as device_utils
from b12x._lib.utils import dsmem as dsmem_utils
from b12x._lib.utils.device import (
    limit_active_sm_count,
    track_capture_min_compute_sms,
)
from b12x.gemm.blockscaled import _nrv2_tc_gemv as nrv2_mod
from b12x.gemm.blockscaled import _nrv3_tc_gemv as nrv3_mod
from b12x.preparation.types import CandidateResourceIneligibleError

_FAMILIES = [
    pytest.param(
        nrv2_mod,
        nrv2_mod.NRV2MultiRowTCGemvKernel,
        nrv2_mod.compile_nrv2_tc_gemv,
        nrv2_mod._compile_nrv2_tc_gemv_cached,
        nrv2_mod.nrv2_tc_gemv_dsmem_single_wave_eligible,
        nrv2_mod.nrv2_tc_gemv_dynamic_smem_bytes,
        nrv2_mod.nrv2_tc_gemv_workspace_bytes,
        "gemm.blockscaled.nrv2_tc_gemv",
        7,
        (2, 4),
        id="nrv2",
    ),
    pytest.param(
        nrv3_mod,
        nrv3_mod.NRV3MultiRowTCGemvKernel,
        nrv3_mod.compile_nrv3_tc_gemv,
        nrv3_mod._compile_nrv3_tc_gemv_cached,
        nrv3_mod.nrv3_tc_gemv_dsmem_single_wave_eligible,
        nrv3_mod.nrv3_tc_gemv_dynamic_smem_bytes,
        nrv3_mod.nrv3_tc_gemv_workspace_bytes,
        "gemm.blockscaled.nrv3_tc_gemv",
        8,
        (4,),
        id="nrv3",
    ),
]

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _gpu_device() -> torch.device:
    from ..conftest import require_b12x

    return require_b12x()


def _configure_fake_sm_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    sm_version: int,
    physical_sms: int,
    green_ctx_sms: int | None = None,
    cluster_launch: bool = True,
) -> None:
    major, minor = divmod(sm_version, 10)
    monkeypatch.setattr(dsmem_utils, "get_sm_version", lambda _dev: sm_version)
    monkeypatch.setattr(
        dsmem_utils,
        "device_cluster_launch_supported",
        lambda _dev: cluster_launch,
    )
    monkeypatch.setattr(
        dsmem_utils,
        "_stream_green_ctx_sm_count",
        lambda _ord, stream=None: green_ctx_sms,
    )
    monkeypatch.setattr(
        dsmem_utils.torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(
            major=major,
            minor=minor,
            multi_processor_count=physical_sms,
            shared_memory_per_multiprocessor=102400,
            regs_per_multiprocessor=65536,
        ),
    )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)


def _install_fake_compile(monkeypatch: pytest.MonkeyPatch, mod):
    compiled_records: list[tuple[object, object]] = []

    def fake_b12x_compile(kernel_obj, *args, compile_spec=None, **kwargs):
        token = SimpleNamespace(
            kernel=kernel_obj,
            compile_spec=compile_spec,
            __b12x_programs__=(compile_spec.hash_key,),
        )
        compiled_records.append((kernel_obj, compile_spec))
        return token

    monkeypatch.setattr(mod, "b12x_compile", fake_b12x_compile)
    monkeypatch.setattr(mod.torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(mod, "current_cuda_stream", lambda: 0)
    return compiled_records


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,auto_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
def test_compile_signature_and_kernel_dsmem_contract(
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    auto_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
) -> None:
    """compile_nrv{2,3}_tc_gemv keep backward-compatible positional/keyword args and cache helpers."""
    sig = inspect.signature(compile_fn)
    params = list(sig.parameters.values())
    positional_names = [
        p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    assert positional_names == [
        "ordinal",
        "n",
        "k",
        "max_rows",
        "tile_n",
        "split_k",
        "warps_k",
        "source_contiguous",
        "group_size",
        "has_global_scale",
    ]
    assert "use_dsmem" in sig.parameters
    assert sig.parameters["use_dsmem"].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["use_dsmem"].default is False
    assert compile_fn.cache_clear == cached_fn.cache_clear
    assert compile_fn.cache_info == cached_fn.cache_info

    # Legal cluster sizes construct with disjoint dsmem_partials storage; illegal split_k fails.
    for sk in (2, 4, 8):
        k_dsmem = kernel_cls(
            n=1024,
            k=2048,
            max_m_tiles=2,
            tile_n=16,
            split_k=sk,
            warps_k=4,
            group_size=16,
            use_dsmem=True,
        )
        k_gmem = kernel_cls(
            n=1024,
            k=2048,
            max_m_tiles=2,
            tile_n=16,
            split_k=sk,
            warps_k=4,
            group_size=16,
            use_dsmem=False,
        )
        assert k_dsmem.use_dsmem is True
        assert k_gmem.use_dsmem is False
        assert k_dsmem.dynamic_smem_bytes == smem_fn(
            16, 16, 2048, sk, 4, use_dsmem=True
        )
        assert k_gmem.dynamic_smem_bytes == smem_fn(
            16, 16, 2048, sk, 4, use_dsmem=False
        )
        assert k_dsmem.dynamic_smem_bytes > k_gmem.dynamic_smem_bytes
        dsmem_storage = k_dsmem._shared_storage_cls()
        gmem_storage = k_gmem._shared_storage_cls()
        dsmem_fields = set(dsmem_storage._annotations)
        gmem_fields = set(gmem_storage._annotations)
        assert dsmem_fields == {"partials", "dsmem_partials"}
        assert gmem_fields == {"partials", "last"}
        assert dsmem_storage.size_in_bytes() == k_dsmem.dynamic_smem_bytes
        assert gmem_storage.size_in_bytes() == k_gmem.dynamic_smem_bytes

    for bad_sk in (1, 3, 6):
        with pytest.raises(ValueError, match="DSMEM cluster split-K requires split_k"):
            kernel_cls(
                n=1024,
                k=2048,
                max_m_tiles=1,
                tile_n=16,
                split_k=bad_sk,
                warps_k=4,
                use_dsmem=True,
            )


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,auto_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
def test_compile_spec_and_program_cache_separate_use_dsmem(
    monkeypatch: pytest.MonkeyPatch,
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    auto_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
) -> None:
    """Default (False/None) stays on GMEM split-K; explicit use_dsmem=True uses a distinct spec and cache entry."""
    _configure_fake_sm_env(monkeypatch, sm_version=121, physical_sms=48)
    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", lambda *a, **kw: True)
    records = _install_fake_compile(monkeypatch, mod)
    compile_fn.cache_clear()
    try:
        launcher_default = compile_fn(0, 384, 4096, 8, 16, 4, 4, True, group_size=16)
        assert launcher_default.use_dsmem is False
        assert len(records) == 2

        launcher_none = compile_fn(
            0, 384, 4096, 8, 16, 4, 4, True, group_size=16, use_dsmem=None
        )
        assert launcher_none is launcher_default
        assert len(records) == 2

        launcher_gmem = compile_fn(
            0, 384, 4096, 8, 16, 4, 4, True, group_size=16, use_dsmem=False
        )
        assert launcher_gmem is launcher_default
        assert launcher_gmem.use_dsmem is False
        assert len(records) == 2

        launcher_dsmem = compile_fn(
            0, 384, 4096, 8, 16, 4, 4, True, group_size=16, use_dsmem=True
        )
        assert launcher_dsmem.use_dsmem is True
        assert len(records) == 4
        assert launcher_dsmem is not launcher_gmem

        # Cache hit on repeat call does not recompile.
        launcher_dsmem_hit = compile_fn(
            0, 384, 4096, 8, 16, 4, 4, True, group_size=16, use_dsmem=True
        )
        assert launcher_dsmem_hit is launcher_dsmem
        assert len(records) == 4

        gmem_a32_spec, gmem_a16_spec = records[0][1], records[1][1]
        dsmem_a32_spec, dsmem_a16_spec = records[2][1], records[3][1]
        for spec in (gmem_a32_spec, gmem_a16_spec, dsmem_a32_spec, dsmem_a16_spec):
            assert spec.kernel_id == spec_name
            assert spec.version == spec_version

        assert gmem_a32_spec.json_key != dsmem_a32_spec.json_key
        assert gmem_a32_spec.hash_key != dsmem_a32_spec.hash_key
        assert gmem_a16_spec.json_key != dsmem_a16_spec.json_key
        assert gmem_a16_spec.hash_key != dsmem_a16_spec.hash_key
        assert records[0][0].use_dsmem is False
        assert records[1][0].use_dsmem is False
        assert records[2][0].use_dsmem is True
        assert records[3][0].use_dsmem is True
    finally:
        compile_fn.cache_clear()


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,eligible_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
@pytest.mark.parametrize("sm121_sms", [40, 44, 48])
def test_sm121_dsmem_single_wave_eligibility_and_green_ctx_gating(
    monkeypatch: pytest.MonkeyPatch,
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    eligible_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
    sm121_sms: int,
) -> None:
    """SM121 40/44/48 SMs bound single-wave DSMEM eligibility and honor Green Contexts."""
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    sk4_max_blocks = (sm121_sms // 4) * 2
    sk2_max_blocks = (sm121_sms // 2) * 2

    # split_k=4 is eligible for tile_n=16 within one cluster wave and ineligible above it.
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=sk4_max_blocks * 16,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is True
    )
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=(sk4_max_blocks + 1) * 16,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )

    # split_k=2 follows each kernel's allowed split set (NRV2 allows single-wave sk=2; NRV3 scopes to sk=4).
    assert eligible_fn(
        compute_capability=(12, 1),
        active_sm_count=sm121_sms,
        n=sk2_max_blocks * 16,
        k=4096,
        max_rows=8,
        tile_n=16,
        split_k=2,
        warps_k=8,
    ) is (2 in auto_splits)
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=(sk2_max_blocks + 1) * 16,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=2,
            warps_k=8,
        )
        is False
    )

    # split_k=1, split_k=8, and multi-N-tile CTAs are ineligible for single-wave DSMEM.
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=256,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=1,
            warps_k=8,
        )
        is False
    )
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=128,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=8,
            warps_k=2,
        )
        is False
    )
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=256,
            k=4096,
            max_rows=16,
            tile_n=32,
            split_k=4,
            warps_k=4,
        )
        is False
    )
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=256,
            k=4096,
            max_rows=16,
            tile_n=64,
            split_k=4,
            warps_k=2,
        )
        is False
    )

    # Kill switches disable single-wave DSMEM eligibility on SM121.
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=256,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT")
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=sm121_sms,
            n=256,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT")

    # Partitioned SM121 Green Context (24 active SMs): max_clusters_per_wave = (24 // 4) * 2 = 12 blocks (N=192).
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=24,
            n=192,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is True
    )
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=24,
            n=208,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )

    # Tiny Green Context (2 active SMs) rejects split_k=4 in both eligibility and explicit compile.
    assert eligible_fn(
        compute_capability=(12, 1),
        active_sm_count=2,
        n=32,
        k=4096,
        max_rows=8,
        tile_n=16,
        split_k=2,
        warps_k=4,
    ) is (2 in auto_splits)
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=2,
            n=48,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=2,
            warps_k=4,
        )
        is False
    )
    assert (
        eligible_fn(
            compute_capability=(12, 1),
            active_sm_count=2,
            n=32,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )
    _configure_fake_sm_env(
        monkeypatch, sm_version=121, physical_sms=sm121_sms, green_ctx_sms=2
    )
    with pytest.raises(ValueError, match="not supported"):
        compile_fn(0, 32, 4096, 8, 16, 4, 4, use_dsmem=True)


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,eligible_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
@pytest.mark.parametrize(
    "sm120_sms,sk4_max_blocks,sk2_max_blocks",
    [
        (170, 84, 170),
        (188, 94, 188),
    ],
)
def test_sm120_dsmem_single_wave_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    eligible_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
    sm120_sms: int,
    sk4_max_blocks: int,
    sk2_max_blocks: int,
) -> None:
    """SM120 170/188 SMs enforce single-wave DSMEM ceilings and reject pre-SM120."""
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    assert (
        eligible_fn(
            compute_capability=(12, 0),
            active_sm_count=sm120_sms,
            n=sk4_max_blocks * 16,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is True
    )
    assert (
        eligible_fn(
            compute_capability=(12, 0),
            active_sm_count=sm120_sms,
            n=(sk4_max_blocks + 1) * 16,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )
    assert eligible_fn(
        compute_capability=(12, 0),
        active_sm_count=sm120_sms,
        n=sk2_max_blocks * 16,
        k=4096,
        max_rows=8,
        tile_n=16,
        split_k=2,
        warps_k=8,
    ) is (2 in auto_splits)
    assert (
        eligible_fn(
            compute_capability=(12, 0),
            active_sm_count=sm120_sms,
            n=(sk2_max_blocks + 1) * 16,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=2,
            warps_k=8,
        )
        is False
    )
    assert (
        eligible_fn(
            compute_capability=(12, 0),
            active_sm_count=sm120_sms,
            n=256,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=8,
            warps_k=2,
        )
        is False
    )

    # Pre-SM120 and missing cluster launch attribute reject both eligibility and explicit DSMEM.
    assert (
        eligible_fn(
            compute_capability=(9, 0),
            active_sm_count=sm120_sms,
            n=256,
            k=4096,
            max_rows=8,
            tile_n=16,
            split_k=4,
            warps_k=4,
        )
        is False
    )
    _configure_fake_sm_env(monkeypatch, sm_version=90, physical_sms=sm120_sms)
    with pytest.raises(ValueError, match="not supported"):
        compile_fn(0, 256, 4096, 8, 16, 4, 4, use_dsmem=True)

    _configure_fake_sm_env(
        monkeypatch, sm_version=120, physical_sms=sm120_sms, cluster_launch=False
    )
    with pytest.raises(ValueError, match="not supported"):
        compile_fn(0, 256, 4096, 8, 16, 4, 4, use_dsmem=True)


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,eligible_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
def test_dsmem_default_gmem_and_explicit_validator_rejection(
    monkeypatch: pytest.MonkeyPatch,
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    eligible_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
) -> None:
    """Default compile stays on GMEM without validating DSMEM; explicit use_dsmem=True validates and raises on failure."""
    _configure_fake_sm_env(monkeypatch, sm_version=121, physical_sms=48)
    _install_fake_compile(monkeypatch, mod)
    compile_fn.cache_clear()

    validator_calls: list[dict[str, object]] = []

    def fail_validator(launcher, **kwargs):
        validator_calls.append(kwargs)
        return False

    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", fail_validator)
    try:
        default_launcher = compile_fn(0, 384, 4096, 8, 16, 4, 4)
        assert default_launcher.use_dsmem is False
        assert validator_calls == []

        with pytest.raises(CandidateResourceIneligibleError, match="cannot launch"):
            compile_fn(0, 384, 4096, 8, 16, 4, 4, use_dsmem=True)
        assert len(validator_calls) == 1
        assert validator_calls[0]["grid_x"] == 24
        assert validator_calls[0]["cluster_size"] == 4
        assert validator_calls[0]["threads_per_block"] == 128
        assert validator_calls[0]["require_single_wave"] is False
    finally:
        compile_fn.cache_clear()


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,auto_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
def test_launcher_runtime_dsmem_vs_gmem_and_min_compute_sms(
    monkeypatch: pytest.MonkeyPatch,
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    auto_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
) -> None:
    """DSMEM skips flag zeroing and records/enforces min_compute_sms; GMEM keeps scratch+flag contract."""
    _configure_fake_sm_env(monkeypatch, sm_version=121, physical_sms=48)
    _install_fake_compile(monkeypatch, mod)
    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", lambda *a, **kw: True)
    monkeypatch.setattr(mod, "cuda_stream_from_int_or_current", lambda stream: stream)

    zero_calls: list[torch.Tensor] = []
    launch_calls: list[tuple[object, tuple[object, ...]]] = []
    monkeypatch.setattr(
        mod, "zero_u32_async", lambda flags, _stream: zero_calls.append(flags)
    )
    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda target, args: launch_calls.append((target, args)),
    )
    compile_fn.cache_clear()
    try:
        n, k, split_k = 384, 2048, 4
        source = torch.zeros((4, k), dtype=torch.bfloat16)
        values = torch.zeros((n * k // 4,), dtype=torch.uint8)
        scales = torch.zeros((n * k // 128,), dtype=torch.uint8)
        output = torch.zeros((4, n), dtype=torch.bfloat16)
        workspace = torch.zeros((ws_fn(8, n, 16, split_k),), dtype=torch.uint8)

        dsmem_run = compile_fn(0, n, k, 8, 16, split_k, 4, use_dsmem=True)
        gmem_run = compile_fn(0, n, k, 8, 16, split_k, 4, use_dsmem=False)

        # 1. DSMEM succeeds with scratch=None, flags=None, skips zero_u32_async, and records min_compute_sms=split_k.
        with track_capture_min_compute_sms() as box:
            dsmem_run(source, values, scales, output, None, None, 0)
        assert box["min_compute_sms"] == split_k
        assert zero_calls == []
        assert len(launch_calls) == 1

        # 2. DSMEM with a caller-provided combined workspace still skips zero_u32_async.
        dsmem_run(source, values, scales, output, workspace, None, 0)
        assert zero_calls == []
        assert len(launch_calls) == 2

        # 3. DSMEM enforces require_min_compute_sms when active SM count < split_k.
        monkeypatch.setattr(device_utils.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(device_utils, "get_active_sm_count", lambda *_a, **_kw: 2)
        with pytest.raises(ValueError, match="requires 4 co-resident SMs"):
            dsmem_run(source, values, scales, output, None, None, 0)
        monkeypatch.setattr(device_utils, "get_active_sm_count", lambda *_a, **_kw: 48)
        with limit_active_sm_count(4, device=0):
            dsmem_run(source, values, scales, output, None, None, 0)
        assert len(launch_calls) == 3

        # 4. GMEM fallback requires scratch/workspace and zeroes flags when flags is None.
        with pytest.raises(
            ValueError, match="split_k > 1 without DSMEM requires scratch"
        ):
            gmem_run(source, values, scales, output, None, None, 0)
        with pytest.raises(ValueError, match="combined workspace"):
            gmem_run(
                source,
                values,
                scales,
                output,
                torch.zeros((64,), dtype=torch.uint8),
                None,
                0,
            )
        with track_capture_min_compute_sms() as gmem_box:
            gmem_run(source, values, scales, output, workspace, None, 0)
        assert gmem_box["min_compute_sms"] == 0
        assert len(zero_calls) == 1
        assert len(launch_calls) == 4

        # 5. Zero-row source is an early no-op for both DSMEM and GMEM launchers.
        empty_source = torch.zeros((0, k), dtype=torch.bfloat16)
        dsmem_run(empty_source, values, scales, output[:0], None, None, 0)
        gmem_run(empty_source, values, scales, output[:0], None, None, 0)
        assert len(launch_calls) == 4

        # 6. has_global_scale=True rejects missing global_scale on both paths.
        dsmem_gs = compile_fn(
            0, n, k, 8, 16, split_k, 4, has_global_scale=True, use_dsmem=True
        )
        with pytest.raises(ValueError, match="global_scale"):
            dsmem_gs(source, values, scales, output, None, None, 0, global_scale=None)
    finally:
        compile_fn.cache_clear()


@pytest.mark.parametrize(
    "mod,kernel_cls,compile_fn,cached_fn,auto_fn,smem_fn,ws_fn,spec_name,spec_version,auto_splits",
    _FAMILIES,
)
def test_k256_software_pipelining_and_bounds_clamp(
    mod,
    kernel_cls,
    compile_fn,
    cached_fn,
    auto_fn,
    smem_fn,
    ws_fn,
    spec_name,
    spec_version,
    auto_splits,
) -> None:
    """Both kernels split _issue/_compute, gate K256 pipelining to multi-chunk shapes, and clamp kb."""
    assert hasattr(kernel_cls, "_issue_k256_chunk")
    assert hasattr(kernel_cls, "_compute_k256_chunk")

    # Verify pipeline_k256 gating: enabled for large-K multi-chunk G16 shapes, disabled for <=2 chunks/warp.
    k_long = kernel_cls(
        n=4096, k=16384, max_m_tiles=1, tile_n=16, split_k=1, warps_k=8, group_size=16
    )
    k_short = kernel_cls(
        n=4096, k=4096, max_m_tiles=1, tile_n=16, split_k=1, warps_k=8, group_size=16
    )
    assert k_long.pipeline_k256 is True
    assert k_short.pipeline_k256 is False

    source_text = Path(mod.__file__).read_text()
    tree = ast.parse(source_text)
    kernel_cls_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == kernel_cls.__name__
    )
    kernel_fn_node = next(
        node
        for node in kernel_cls_node.body
        if isinstance(node, ast.FunctionDef) and node.name == "kernel"
    )
    pipelined_whiles = []
    for node in ast.walk(kernel_fn_node):
        if (
            isinstance(node, ast.While)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "next_kb"
        ):
            call_order = [
                sub.func.attr
                for sub in ast.walk(node)
                if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in ("_issue_k256_chunk", "_compute_k256_chunk")
            ]
            pipelined_whiles.append(call_order)
    assert pipelined_whiles == [["_issue_k256_chunk", "_compute_k256_chunk"]]

    # Verify _issue_k256_chunk clamps kb to kb_total - 1 before computing addresses.
    issue_fn_node = next(
        node
        for node in kernel_cls_node.body
        if isinstance(node, ast.FunctionDef) and node.name == "_issue_k256_chunk"
    )
    issue_src = ast.unparse(issue_fn_node)
    assert "cutlass.min(kb, Int32(self.kb_total - 1))" in issue_src


def _build_prq_reference_weight(
    family: str,
    group_size: int,
    n: int,
    k: int,
    device: torch.device,
    *,
    global_scale_val: float | None = None,
):
    from b12x.gemm import blockscaled

    gen = torch.Generator(device="cpu").manual_seed(700 + n + k + group_size)
    scales = (
        torch.randn((n, k // group_size), generator=gen)
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
    )
    if family == "nrv2":
        recipe = "nrv2" if group_size == 128 else f"nrv2_g{group_size}"
        seeds = torch.randint(
            0, 65536, (n, k // 8), dtype=torch.int32, generator=gen
        ).to(torch.uint16)
        words = (seeds.to(torch.int64) * 1664525 + 1013904223) & 0xFFFFFFFF
        codes = ((words[..., None] >> (4 * torch.arange(8))) & 15).reshape(n, k)
    else:
        recipe = f"nrv3_g{group_size}"
        seeds_12 = torch.randint(0, 4096, (n, k // 4), dtype=torch.int32, generator=gen)
        s = seeds_12.to(torch.int64).reshape(n, -1, 8)
        s0, s1, s2, s3, s4, s5, s6, s7 = [s[..., i] & 0xFFF for i in range(8)]
        w0 = s0 | (s1 << 12) | ((s2 & 0xFF) << 24)
        w1 = (s2 >> 8) | (s3 << 4) | (s4 << 16) | ((s5 & 0xF) << 28)
        w2 = (s5 >> 4) | (s6 << 8) | (s7 << 20)
        seeds = (
            (torch.stack((w0, w1, w2), dim=-1).reshape(n, -1) & 0xFFFFFFFF)
            .to(torch.uint32)
            .view(torch.int32)
        )
        words = (seeds_12.to(torch.int64) * 1664525 + 1013904223) & 0xFFFF
        codes = ((words[..., None] >> (4 * torch.arange(4))) & 15).reshape(n, k)

    ref_w = _E2M1_LUT[codes] * scales.float().repeat_interleave(group_size, dim=1)
    gs_t = None
    if global_scale_val is not None:
        ref_w = ref_w * float(global_scale_val)
        gs_t = torch.tensor(
            [float(global_scale_val)], dtype=torch.float32, device=device
        )

    weight = blockscaled.pack_weight(
        seeds.to(device), scales.to(device), recipe=recipe, global_scale=gs_t
    )
    return weight, ref_w.to(device)


@pytest.mark.parametrize("family", ["nrv2", "nrv3"])
@pytest.mark.parametrize(
    "group_size,m,n,k,tile_n,split_k,warps_k,source_contiguous,gs_val",
    [
        # Single-chunk & multi-chunk DSMEM sk=4 (auto-eligible single wave)
        (16, 1, 384, 4096, 16, 4, 4, True, None),
        (32, 8, 384, 8192, 16, 4, 4, True, None),
        (64, 4, 384, 4096, 16, 4, 4, True, None),
        (128, 7, 384, 4096, 16, 4, 4, True, 0.125),
        # Non-power-of-two K=5376, N % 128 != 0 (B=8 path), strided source (raw_a16), global_scale
        (16, 5, 520, 5376, 16, 4, 4, False, 0.25),
        # Explicit DSMEM sk=2 & sk=8 + pipelined K=16384 + multi-N-tile (tile_n=32, 64)
        (16, 8, 512, 16384, 16, 2, 8, True, None),
        (32, 16, 512, 4096, 32, 2, 4, True, None),
        (16, 24, 512, 4096, 64, 2, 2, True, None),
        (128, 3, 256, 4096, 16, 8, 2, True, 0.5),
        # Pure K256 pipelining (split_k=1, K=16384, M=1 and M=16)
        (16, 1, 512, 16384, 16, 1, 8, True, None),
        (32, 8, 512, 16384, 16, 1, 8, True, None),
        (128, 16, 512, 16384, 32, 1, 4, True, 0.25),
    ],
)
def test_prq_tc_gemv_gpu_0ulp_dsmem_and_pipeline_parity(
    family: str,
    group_size: int,
    m: int,
    n: int,
    k: int,
    tile_n: int,
    split_k: int,
    warps_k: int,
    source_contiguous: bool,
    gs_val: float | None,
) -> None:
    """Verify exact 0-ULP DSMEM vs GMEM parity and FP32 reference accuracy across all new paths."""
    device = _gpu_device()
    ordinal = int(device.index or 0)
    stream = torch.cuda.current_stream(device).cuda_stream

    weight, ref_w = _build_prq_reference_weight(
        family, group_size, n, k, device, global_scale_val=gs_val
    )
    gen = torch.Generator(device=device).manual_seed(900 + m + n + k)
    if source_contiguous:
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
    else:
        x_pad = torch.randn(
            (m, k + 16), dtype=torch.bfloat16, device=device, generator=gen
        )
        x = x_pad[:, 8 : 8 + k]

    ref = (x.float() @ ref_w.T).to(torch.bfloat16)

    comp_fn = (
        nrv2_mod.compile_nrv2_tc_gemv
        if family == "nrv2"
        else nrv3_mod.compile_nrv3_tc_gemv
    )
    ws_fn = (
        nrv2_mod.nrv2_tc_gemv_workspace_bytes
        if family == "nrv2"
        else nrv3_mod.nrv3_tc_gemv_workspace_bytes
    )

    gmem_fn = comp_fn(
        ordinal,
        n,
        k,
        m,
        tile_n,
        split_k,
        warps_k,
        source_contiguous,
        group_size=group_size,
        has_global_scale=gs_val is not None,
        use_dsmem=False,
    )
    ws = (
        torch.full(
            (ws_fn(m, n, tile_n, split_k),), 0xA5, dtype=torch.uint8, device=device
        )
        if split_k > 1
        else None
    )
    out_gmem = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    gmem_fn(
        x,
        weight.values,
        weight.metadata,
        out_gmem,
        ws,
        None,
        stream,
        global_scale=weight.global_scale,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_gmem).all()
    torch.testing.assert_close(out_gmem.float(), ref.float(), rtol=2e-2, atol=2e-1)

    if split_k > 1:
        dsmem_fn = comp_fn(
            ordinal,
            n,
            k,
            m,
            tile_n,
            split_k,
            warps_k,
            source_contiguous,
            group_size=group_size,
            has_global_scale=gs_val is not None,
            use_dsmem=True,
        )
        assert dsmem_fn.use_dsmem is True
        out_dsmem = torch.full(
            (m, n), float("nan"), dtype=torch.bfloat16, device=device
        )
        dsmem_fn(
            x,
            weight.values,
            weight.metadata,
            out_dsmem,
            None,
            None,
            stream,
            global_scale=weight.global_scale,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(out_dsmem, out_gmem), (
            f"Expected 0-ULP bitwise parity between DSMEM and GMEM for "
            f"{family} g{group_size} M={m} N={n} K={k} tn={tile_n} sk={split_k}"
        )


@pytest.mark.parametrize("family", ["nrv2", "nrv3"])
def test_prq_tc_gemv_gpu_dsmem_cudagraph_and_min_compute_sms(family: str) -> None:
    """Verify DSMEM CUDA-graph capture/replay with scratch=None, min_compute_sms tracking, and SM clamping."""
    device = _gpu_device()
    ordinal = int(device.index or 0)
    n, k, m, tile_n, split_k, warps_k, group_size = 384, 5376, 8, 16, 4, 4, 16

    weight, _ = _build_prq_reference_weight(
        family, group_size, n, k, device, global_scale_val=0.25
    )
    gen = torch.Generator(device=device).manual_seed(1234)
    initial = torch.randn((m, k), dtype=torch.bfloat16, device=device, generator=gen)
    source = initial.clone()
    out_dsmem = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    out_gmem = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)

    comp_fn = (
        nrv2_mod.compile_nrv2_tc_gemv
        if family == "nrv2"
        else nrv3_mod.compile_nrv3_tc_gemv
    )
    ws_fn = (
        nrv2_mod.nrv2_tc_gemv_workspace_bytes
        if family == "nrv2"
        else nrv3_mod.nrv3_tc_gemv_workspace_bytes
    )

    dsmem_fn = comp_fn(
        ordinal,
        n,
        k,
        m,
        tile_n,
        split_k,
        warps_k,
        True,
        group_size=group_size,
        has_global_scale=True,
        use_dsmem=True,
    )
    assert dsmem_fn.use_dsmem is True

    gmem_fn = comp_fn(
        ordinal,
        n,
        k,
        m,
        tile_n,
        split_k,
        warps_k,
        True,
        group_size=group_size,
        has_global_scale=True,
        use_dsmem=False,
    )
    ws = torch.full(
        (ws_fn(m, n, tile_n, split_k),), 0xFF, dtype=torch.uint8, device=device
    )

    # Warmup outside capture.
    stream = torch.cuda.current_stream(device).cuda_stream
    dsmem_fn(
        source,
        weight.values,
        weight.metadata,
        out_dsmem,
        None,
        None,
        stream,
        global_scale=weight.global_scale,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with track_capture_min_compute_sms() as capture_box:
        with torch.cuda.graph(graph):
            cap_stream = torch.cuda.current_stream(device).cuda_stream
            dsmem_fn(
                source,
                weight.values,
                weight.metadata,
                out_dsmem,
                None,
                None,
                cap_stream,
                global_scale=weight.global_scale,
            )
    assert capture_box["min_compute_sms"] == split_k

    try:
        for changed in (-initial, torch.randn_like(initial)):
            source.copy_(changed)
            out_dsmem.fill_(float("nan"))
            out_gmem.fill_(float("nan"))
            ws.fill_(0x5A)
            graph.replay()
            gmem_fn(
                source,
                weight.values,
                weight.metadata,
                out_gmem,
                ws,
                None,
                torch.cuda.current_stream(device).cuda_stream,
                global_scale=weight.global_scale,
            )
            torch.cuda.synchronize(device)
            assert torch.equal(out_dsmem, out_gmem)
    finally:
        graph.reset()

    # Active SM limit smaller than split_k must fail fast before launch.
    with limit_active_sm_count(2, device=device):
        with pytest.raises(ValueError, match="requires 4 co-resident SMs"):
            dsmem_fn(
                source,
                weight.values,
                weight.metadata,
                out_dsmem,
                None,
                None,
                torch.cuda.current_stream(device).cuda_stream,
                global_scale=weight.global_scale,
            )
