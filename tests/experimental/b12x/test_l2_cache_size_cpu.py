# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU unit tests for dynamic L2 cache sizing across b12x GEMM and CSF planners."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.utils.l2 import (
    DEFAULT_L2_CACHE_BYTES,
    DEFAULT_SM121_L2_CACHE_BYTES,
    default_l2_cache_bytes_for_capability,
    get_l2_cache_size,
    l2_working_set_threshold_bytes,
    resolve_l2_cache_bytes,
)
from b12x.preparation.types import DeviceIdentity

_MIB = 1 << 20
_L2_SKUS_MIB = (24, 32, 48, 64, 96, 128)


@dataclass(frozen=True)
class _FakeCudaDevice:
    type: str = "cuda"
    index: int | None = 0


class _FakeCudaTensor:
    """Minimal CUDA-like tensor stand-in for deviceless preparation wiring tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        *,
        stride: tuple[int, ...] | None = None,
        device: object | None = None,
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = _FakeCudaDevice() if device is None else device
        if stride is None:
            computed = []
            acc = 1
            for dim in reversed(self.shape):
                computed.append(acc)
                acc *= dim
            self._stride = tuple(reversed(computed))
        else:
            self._stride = tuple(stride)

    def stride(self, dim: int | None = None):
        if dim is None:
            return self._stride
        return self._stride[dim]

    def is_contiguous(self) -> bool:
        return True

    def numel(self) -> int:
        out = 1
        for dim in self.shape:
            out *= dim
        return out

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()


def test_l2_module_imports_without_cutlass_or_torch() -> None:
    """b12x._lib.utils.l2 must import cleanly without cutlass, cuda, or torch."""
    repo_root = Path(__file__).resolve().parents[3]
    exp_root = repo_root / "flashinfer" / "experimental"
    code = """
import builtins, sys
real_import = builtins.__import__
def blocked(name, *args, **kwargs):
    top = name.split(".")[0]
    if top in ("cutlass", "cuda", "torch"):
        raise ImportError(f"blocked {name}")
    return real_import(name, *args, **kwargs)
builtins.__import__ = blocked
from b12x._lib.utils.l2 import (
    DEFAULT_L2_CACHE_BYTES,
    DEFAULT_SM121_L2_CACHE_BYTES,
    l2_working_set_threshold_bytes,
    resolve_l2_cache_bytes,
)
assert resolve_l2_cache_bytes(compute_capability=(12, 1)) == DEFAULT_SM121_L2_CACHE_BYTES
assert resolve_l2_cache_bytes(compute_capability=(12, 0)) == DEFAULT_L2_CACHE_BYTES
assert l2_working_set_threshold_bytes(96 << 20) == 64 << 20
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env={"PYTHONPATH": f"{repo_root}:{exp_root}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("l2_mib", _L2_SKUS_MIB)
def test_get_l2_cache_size_queries_cuda_device_properties(
    monkeypatch: pytest.MonkeyPatch, l2_mib: int
) -> None:
    l2_bytes = l2_mib * _MIB
    props = SimpleNamespace(L2_cache_size=l2_bytes, major=12, minor=0)
    calls: list[int] = []

    def _fake_props(ordinal: int):
        calls.append(int(ordinal))
        return props

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert get_l2_cache_size(0) == l2_bytes
    assert get_l2_cache_size(torch.device("cuda", 0)) == l2_bytes
    assert get_l2_cache_size("cuda:0") == l2_bytes
    assert get_l2_cache_size("cuda") == l2_bytes
    assert get_l2_cache_size(None) == l2_bytes
    assert calls == [0, 0, 0, 0, 0]


@pytest.mark.parametrize("bad_l2", (0, -1))
def test_l2_cache_size_nonpositive_falls_back_by_capability(
    monkeypatch: pytest.MonkeyPatch, bad_l2: int
) -> None:
    assert (
        resolve_l2_cache_bytes(compute_capability=(12, 1), l2_cache_size=bad_l2)
        == DEFAULT_SM121_L2_CACHE_BYTES
    )
    assert (
        resolve_l2_cache_bytes(compute_capability=(12, 0), l2_cache_size=bad_l2)
        == DEFAULT_L2_CACHE_BYTES
    )
    assert (
        resolve_l2_cache_bytes(compute_capability=(10, 3), l2_cache_size=bad_l2)
        == DEFAULT_L2_CACHE_BYTES
    )
    assert resolve_l2_cache_bytes(l2_cache_size=bad_l2) == DEFAULT_L2_CACHE_BYTES

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=bad_l2, major=12, minor=1),
    )
    assert get_l2_cache_size(0) == DEFAULT_SM121_L2_CACHE_BYTES

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=bad_l2, major=12, minor=0),
    )
    assert get_l2_cache_size(0) == DEFAULT_L2_CACHE_BYTES


def test_resolve_l2_cache_bytes_deviceless_identity_does_not_probe_host_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_probe(_idx: int):
        raise AssertionError("DeviceIdentity resolution must not probe host CUDA")

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_probe)

    sm121_id = DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10")
    sm120_id = DeviceIdentity("nvidia", (12, 0), 170, "nvidia rtx 5090")
    sm103_id = DeviceIdentity("nvidia", (10, 3), 160, "nvidia b300")

    assert resolve_l2_cache_bytes(sm121_id) == 24 * _MIB
    assert resolve_l2_cache_bytes(sm120_id) == 96 * _MIB
    assert resolve_l2_cache_bytes(sm103_id) == 96 * _MIB
    assert resolve_l2_cache_bytes("cpu") == 96 * _MIB
    assert resolve_l2_cache_bytes(torch.device("cpu")) == 96 * _MIB

    for l2_mib in _L2_SKUS_MIB:
        stub = SimpleNamespace(
            compute_capability=(12, 0), sm_count=48, l2_cache_size=l2_mib * _MIB
        )
        wrapped = SimpleNamespace(identity=stub)
        assert resolve_l2_cache_bytes(stub) == l2_mib * _MIB
        assert resolve_l2_cache_bytes(wrapped) == l2_mib * _MIB


def test_l2_cache_size_validation_and_threshold_scaling() -> None:
    assert default_l2_cache_bytes_for_capability((12, 1)) == 24 * _MIB
    assert default_l2_cache_bytes_for_capability((12, 0)) == 96 * _MIB
    assert default_l2_cache_bytes_for_capability(None) == 96 * _MIB

    expected_thresholds = {
        24: 16 * _MIB,
        32: (2 * 32 * _MIB) // 3,
        48: 32 * _MIB,
        64: (2 * 64 * _MIB) // 3,
        96: 64 * _MIB,
        128: (2 * 128 * _MIB) // 3,
    }
    prev = 0
    for l2_mib in _L2_SKUS_MIB:
        thresh = l2_working_set_threshold_bytes(l2_mib * _MIB)
        assert thresh == expected_thresholds[l2_mib]
        assert thresh > prev
        prev = thresh

    with pytest.raises(TypeError, match="l2_cache_size"):
        resolve_l2_cache_bytes(l2_cache_size=True)
    with pytest.raises(ValueError, match="l2_cache_bytes"):
        l2_working_set_threshold_bytes(0)
    with pytest.raises(ValueError, match="l2_cache_bytes"):
        l2_working_set_threshold_bytes(True)


def test_prefill_128x256_evict_c_threshold_and_compile_key_distinctness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cutlass
    from b12x._lib.dense_gemm._prefill_128x256 import (
        _EVICT_C_THRESHOLD_BYTES,
        Prefill128x256Mxfp8Kernel,
        evict_c_threshold_bytes,
    )
    from b12x._lib.dense_gemm.compile import _Prefill128x256Launch
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy

    assert _EVICT_C_THRESHOLD_BYTES == 64 * _MIB
    assert evict_c_threshold_bytes(compute_capability=(12, 0)) == 64 * _MIB
    assert evict_c_threshold_bytes(compute_capability=(12, 1)) == 16 * _MIB
    assert evict_c_threshold_bytes(l2_cache_bytes=48 * _MIB) == 32 * _MIB
    assert evict_c_threshold_bytes(l2_cache_bytes=64 * _MIB) == (2 * 64 * _MIB) // 3

    for l2_mib in _L2_SKUS_MIB:
        kernel = Prefill128x256Mxfp8Kernel(l2_cache_bytes=l2_mib * _MIB)
        assert kernel.evict_c_threshold_bytes == (2 * l2_mib * _MIB) // 3

    monkeypatch.setattr(
        "b12x._lib.dense_gemm.compile._max_active_clusters_for",
        lambda _cluster_shape, sm_count: sm_count,
    )
    policy = _DenseGemmPolicy(
        single_work_tile_per_cta=False,
        direct_one_m_tile_scheduler=False,
        use_m1_non_tma=False,
        split_k_slices=1,
        split_k_atomic_bf16=False,
        large_m_unroll=False,
        preserve_raster=False,
    )

    def _make_launch(
        *, sm_version: str, l2_cache_bytes: int | None, quantize_c: bool = False
    ) -> _Prefill128x256Launch:
        return _Prefill128x256Launch(
            n=4096,
            k=4096,
            l=1,
            c_l=1,
            a_major="k",
            b_major="k",
            c_major="n",
            ab_dtype=cutlass.Float8E4M3FN,
            sf_dtype=cutlass.Float8E8M0FNU,
            c_dtype=cutlass.BFloat16,
            alpha_dtype=cutlass.Float32,
            sf_vec_size=32,
            mma_k=32,
            tile_k=64,
            mma_tiler_mn=(128, 256),
            cluster_shape_mn=(1, 1),
            policy=policy,
            sm_count=48,
            sm_version=sm_version,
            load_path="tma",
            swap_ab=False,
            sfb_k_reuse=False,
            quantize_c=quantize_c,
            prefill_v15=True,
            prefill_atom_241=False,
            prefill_streamk=False,
            prefill_streamk_pdl=False,
            l2_cache_bytes=l2_cache_bytes,
        )

    keys = {
        l2_mib: _make_launch(
            sm_version="sm_120", l2_cache_bytes=l2_mib * _MIB
        ).compile_key()
        for l2_mib in _L2_SKUS_MIB
    }
    # Every distinct L2 capacity produces a distinct compile_key for BF16 C output.
    assert len(set(keys.values())) == len(_L2_SKUS_MIB)
    # 96 MiB SM120 preserves the exact suffix-free legacy prefill128x256_w323 tuple.
    assert all(
        not (isinstance(item, tuple) and item[0] == "evict_c_threshold_bytes")
        for item in keys[96][-1]
    )
    assert ("evict_c_threshold_bytes", 16 * _MIB) in keys[24][-1]

    # When l2_cache_bytes is omitted, sm_version provides the deterministic fallback.
    sm121_default = _make_launch(sm_version="sm_121", l2_cache_bytes=None)
    sm120_default = _make_launch(sm_version="sm_120", l2_cache_bytes=None)
    assert sm121_default._prefill_128x256_evict_c_threshold_bytes == 16 * _MIB
    assert sm120_default._prefill_128x256_evict_c_threshold_bytes == 64 * _MIB

    # quantize_c=True never runs the BF16 TMA C store epilogue; keys stay identical.
    qc_24 = _make_launch(
        sm_version="sm_120", l2_cache_bytes=24 * _MIB, quantize_c=True
    ).compile_key()
    qc_96 = _make_launch(
        sm_version="sm_120", l2_cache_bytes=96 * _MIB, quantize_c=True
    ).compile_key()
    assert qc_24 == qc_96


def test_mxfp8_bk64_l2_unroll_scales_with_l2_and_avoids_green_ctx_throttling() -> None:
    import cutlass
    from b12x._lib.dense_gemm.config import (
        _dense_gemm_policy_for,
        _use_low_sm_mxfp8_bk64_large_m_unroll,
    )

    # 24 MiB GB10 preserves the exact 16 MiB cutoff (2048 * 8192 == 16 MiB).
    assert _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 8192, l2_cache_bytes=24 * _MIB
    )
    assert not _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 10240, l2_cache_bytes=24 * _MIB
    )

    # 32 MiB (21.33 MiB cutoff) admits 20 MiB (2048 * 10240), rejects 24 MiB (2048 * 12288).
    assert _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 10240, l2_cache_bytes=32 * _MIB
    )
    assert not _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 12288, l2_cache_bytes=32 * _MIB
    )

    # 48 MiB (32 MiB cutoff) admits 32 MiB (2048 * 16384), rejects 36 MiB (2048 * 18432).
    assert _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 16384, l2_cache_bytes=48 * _MIB
    )
    assert not _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 18432, l2_cache_bytes=48 * _MIB
    )

    # 48-SM Green Context on 96 MiB SM120 (64 MiB cutoff) is NOT falsely throttled
    # to GB10's 16 MiB threshold.
    assert _use_low_sm_mxfp8_bk64_large_m_unroll(
        2048, 2048, 32768, l2_cache_bytes=96 * _MIB
    )

    def _policy(expected_m: int, k: int, sm_count: int, l2_mib: int | None):
        return _dense_gemm_policy_for(
            m=expected_m,
            n=4096,
            k=k,
            l=1,
            ab_dtype=cutlass.Float8E4M3FN,
            c_dtype=cutlass.BFloat16,
            mma_tiler_mn=(128, 128),
            cluster_shape_mn=(1, 1),
            sm_count=sm_count,
            tile_k=64,
            expected_m=expected_m,
            generalize_mxfp8_split_k=True,
            l2_cache_bytes=None if l2_mib is None else l2_mib * _MIB,
        )

    # On 24 MiB GB10 (48 SMs), 4096 * 4096 == 16 MiB disables large_m_unroll.
    assert _policy(4096, 4096, 48, 24).large_m_unroll is False
    # Deviceless default with sm_count=48 preserves 24 MiB GB10 behavior.
    assert _policy(4096, 4096, 48, None).large_m_unroll is False
    # On a 48-SM Green Context on 96 MiB SM120, 16 MiB < 64 MiB keeps large_m_unroll=True,
    # while 64 MiB (8192 * 8192) disables it.
    assert _policy(4096, 4096, 48, 96).large_m_unroll is True
    assert _policy(8192, 8192, 48, 96).large_m_unroll is False
    # High-SM SM120 (170 SMs) stays unchanged.
    assert _policy(4096, 4096, 170, 96).large_m_unroll is True
    assert _policy(8192, 8192, 170, 96).large_m_unroll is True


def test_nvfp4_swizzle_cap_scales_with_l2_and_avoids_green_ctx_false_spill() -> None:
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy
    from b12x._lib.dense_gemm.policy import _select_dense_swizzle_cap

    policy = _DenseGemmPolicy(
        single_work_tile_per_cta=False,
        direct_one_m_tile_scheduler=False,
        use_m1_non_tma=False,
        split_k_slices=1,
        split_k_atomic_bf16=False,
        large_m_unroll=False,
        preserve_raster=False,
    )

    def _cap(expected_m: int, k: int, *, sm_count: int, l2_mib: int | None) -> int:
        return _select_dense_swizzle_cap(
            ab_dtype="float4_e2m1fn",
            sf_vec_size=16,
            m=expected_m,
            n=5376,
            k=k,
            expected_m=expected_m,
            mma_tiler_mn=(128, 128),
            tile_k=128,
            sm_count=sm_count,
            policy=policy,
            is_mxfp8=False,
            block_fp8=False,
            plain_fp8=False,
            is_mxfp6=False,
            swap_ab=False,
            l2_cache_bytes=None if l2_mib is None else l2_mib * _MIB,
        )

    # 24 MiB GB10 (16 MiB cutoff): 15.75 MiB -> 16, 16.875 MiB -> 8.
    assert _cap(4096, 7168, sm_count=48, l2_mib=24) == 16
    assert _cap(6144, 5120, sm_count=48, l2_mib=24) == 8

    # 48 MiB SM120 (32 MiB cutoff): 24.75 MiB (8192x5376) -> 16, 45 MiB (8192x10240) -> 8.
    assert _cap(8192, 5376, sm_count=48, l2_mib=48) == 16
    assert _cap(8192, 10240, sm_count=48, l2_mib=48) == 8

    # 64 MiB SM120 (42.67 MiB cutoff): 36 MiB (8192x8192) -> 16, 45 MiB (8192x10240) -> 8.
    assert _cap(8192, 8192, sm_count=64, l2_mib=64) == 16
    assert _cap(8192, 10240, sm_count=64, l2_mib=64) == 8

    # 48-SM Green Context on 96 MiB SM120 (64 MiB cutoff): 24.75 MiB and 45 MiB stay 16
    # (no false spill), while 94.5 MiB (8192x21504) triggers 8-way swizzle.
    assert _cap(8192, 5376, sm_count=48, l2_mib=96) == 16
    assert _cap(8192, 10240, sm_count=48, l2_mib=96) == 16
    assert _cap(8192, 21504, sm_count=48, l2_mib=96) == 8

    # 128 MiB SKU (85.33 MiB cutoff): 72 MiB (8192x16384) -> 16, 94.5 MiB -> 8.
    assert _cap(8192, 16384, sm_count=48, l2_mib=128) == 16
    assert _cap(8192, 21504, sm_count=48, l2_mib=128) == 8

    # High-SM SM120 (170 SMs) remains untouched (16).
    assert _cap(8192, 21504, sm_count=170, l2_mib=96) == 16


def test_lower_dense_gemm_threads_live_device_l2_cache_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end wiring check through preparation._lower_dense_gemm under 48-SM Green Context."""
    from b12x._lib.dense_gemm import preparation as dg_prep

    # 1. NVFP4 8192x5376x5376 (A + SFA = 24.75 MiB): spills 24 MiB L2 (cap=8), fits 96 MiB L2 (cap=16).
    a_fp4 = _FakeCudaTensor((8192, 5376 // 2, 1), torch.uint8)
    b_fp4 = _FakeCudaTensor((5376, 5376 // 2, 1), torch.uint8)
    sfa_fp4 = _FakeCudaTensor((1,), torch.uint8)
    sfb_fp4 = _FakeCudaTensor((1,), torch.uint8)

    monkeypatch.setattr(dg_prep, "get_l2_cache_size", lambda _dev: 24 * _MIB)
    lower_gb10 = dg_prep._lower_dense_gemm(
        (a_fp4, sfa_fp4),
        (b_fp4, sfb_fp4),
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        mma_tiler_mn=(128, 128),
        expected_m=8192,
        sm_count=48,
    )
    assert lower_gb10.swizzle_cap == 8

    monkeypatch.setattr(dg_prep, "get_l2_cache_size", lambda _dev: 96 * _MIB)
    lower_sm120_gc = dg_prep._lower_dense_gemm(
        (a_fp4, sfa_fp4),
        (b_fp4, sfb_fp4),
        ab_dtype="float4_e2m1fn",
        sf_dtype="float8_e4m3fn",
        c_dtype="bfloat16",
        sf_vec_size=16,
        mma_tiler_mn=(128, 128),
        expected_m=8192,
        sm_count=48,
    )
    assert lower_sm120_gc.swizzle_cap == 16

    # 2. MXFP8 4096x4096x4096 (A = 16 MiB): disables large_m_unroll on 24 MiB L2,
    # keeps large_m_unroll=True on a 48-SM Green Context on 96 MiB SM120.
    a_fp8 = _FakeCudaTensor((4096, 4096, 1), torch.float8_e4m3fn)
    b_fp8 = _FakeCudaTensor((4096, 4096, 1), torch.float8_e4m3fn)
    sfa_fp8 = _FakeCudaTensor((1,), torch.float8_e8m0fnu)
    sfb_fp8 = _FakeCudaTensor((1,), torch.float8_e8m0fnu)

    monkeypatch.setattr(dg_prep, "get_l2_cache_size", lambda _dev: 24 * _MIB)
    lower_fp8_gb10 = dg_prep._lower_dense_gemm(
        (a_fp8, sfa_fp8),
        (b_fp8, sfb_fp8),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        expected_m=4096,
        sm_count=48,
    )
    assert lower_fp8_gb10.policy.large_m_unroll is False

    monkeypatch.setattr(dg_prep, "get_l2_cache_size", lambda _dev: 96 * _MIB)
    lower_fp8_gc = dg_prep._lower_dense_gemm(
        (a_fp8, sfa_fp8),
        (b_fp8, sfb_fp8),
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        c_dtype="bfloat16",
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        expected_m=4096,
        sm_count=48,
    )
    assert lower_fp8_gc.policy.large_m_unroll is True


def test_csf_blocks_tuning_shared_exceptions_scales_with_l2_and_preserves_defaults() -> (
    None
):
    from b12x._lib.quant import csf_blocks_tuning as csf

    # 16 KiB per plane -> 32 KiB per active expert.
    plane = (128, 128, 4, 9, 128, 128, 2048, 0, 1)
    sm121_default = DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10")
    sm120_default = DeviceIdentity("nvidia", (12, 0), 170, "nvidia rtx 5090")

    # Deviceless SM121 preserves exact 24 MiB boundary (768 * 32 KiB == 24 MiB).
    assert (
        csf.TUNING.default_config(
            csf.CsfExpansionQuery(plane, plane, 768, "int32"), sm121_default
        ).shared_exceptions
        is True
    )
    assert (
        csf.TUNING.default_config(
            csf.CsfExpansionQuery(plane, plane, 769, "int32"), sm121_default
        ).shared_exceptions
        is False
    )

    # SM121 with larger hardware L2 (e.g., 32 MiB or 48 MiB) scales the boundary.
    sm121_32m = SimpleNamespace(
        compute_capability=(12, 1), sm_count=48, l2_cache_size=32 * _MIB
    )
    assert (
        csf.TUNING.default_config(
            csf.CsfExpansionQuery(plane, plane, 1024, "int32"), sm121_32m
        ).shared_exceptions
        is True
    )
    assert (
        csf.TUNING.default_config(
            csf.CsfExpansionQuery(plane, plane, 1025, "int32"), sm121_32m
        ).shared_exceptions
        is False
    )

    # SM120 keeps shared_exceptions=False regardless of L2 size.
    assert (
        csf.TUNING.default_config(
            csf.CsfExpansionQuery(plane, plane, 768, "int32"), sm120_default
        ).shared_exceptions
        is False
    )
    sm120_48m = SimpleNamespace(
        compute_capability=(12, 0), sm_count=70, l2_cache_size=48 * _MIB
    )
    assert (
        csf.TUNING.default_config(
            csf.CsfExpansionQuery(plane, plane, 768, "int32"), sm120_48m
        ).shared_exceptions
        is False
    )


def test_l2_cache_size_cpu_only_torch_and_no_unintended_cuda_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU-only PyTorch and uninitialized CUDA must fall back safely without raising or initializing CUDA."""

    def _raise_cpu_only(_idx: int):
        raise AssertionError("Torch not compiled with CUDA enabled")

    # 1. CPU-only PyTorch: is_available() is False and get_device_properties raises AssertionError.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _raise_cpu_only)

    assert get_l2_cache_size(0) == DEFAULT_L2_CACHE_BYTES
    assert get_l2_cache_size(torch.device("cuda", 0)) == DEFAULT_L2_CACHE_BYTES
    assert get_l2_cache_size("cuda:0") == DEFAULT_L2_CACHE_BYTES
    assert (
        resolve_l2_cache_bytes(0, compute_capability=(12, 1))
        == DEFAULT_SM121_L2_CACHE_BYTES
    )

    # 2. Even if is_available() is True, an AssertionError from get_device_properties is caught.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert get_l2_cache_size(0) == DEFAULT_L2_CACHE_BYTES
    assert (
        resolve_l2_cache_bytes(0, compute_capability=(12, 1))
        == DEFAULT_SM121_L2_CACHE_BYTES
    )

    # 3. device=None when CUDA is available but not initialized must NOT trigger CUDA lazy-init.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def _fail_current_device() -> int:
        raise AssertionError("get_l2_cache_size(None) must not call current_device()")

    def _fail_props(_idx: int):
        raise AssertionError(
            "get_l2_cache_size(None) must not probe GPU 0 before CUDA initialization"
        )

    monkeypatch.setattr(torch.cuda, "current_device", _fail_current_device)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_props)
    assert get_l2_cache_size(None) == DEFAULT_L2_CACHE_BYTES


def test_probed_cuda_capability_overrides_caller_fallback_when_l2_nonpositive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Probed (major, minor)=(12, 1) must override caller fallback (12, 0) when L2_cache_size <= 0."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=0, major=12, minor=1),
    )
    assert (
        resolve_l2_cache_bytes(0, compute_capability=(12, 0))
        == DEFAULT_SM121_L2_CACHE_BYTES
    )


@pytest.mark.parametrize(
    ("cc", "sm_count", "l2_mib", "expected_thresh_mib"),
    [
        ((12, 1), 48, 24, 16),
        ((12, 0), 70, 48, 32),
    ],
)
def test_offline_compile_pool_and_live_materialize_agree_on_compile_key_and_program_key(
    monkeypatch: pytest.MonkeyPatch,
    cc: tuple[int, int],
    sm_count: int,
    l2_mib: int,
    expected_thresh_mib: int,
) -> None:
    """Offline CompilePool workers and live materialize() must emit identical compile_key and ProgramKey."""
    from b12x._lib import compile_pool
    from b12x._lib.compiler import KernelCompileSpec
    from b12x._lib.dense_gemm import compile as dg_compile
    from b12x._lib.dense_gemm import preparation as dg_prep
    from b12x.gemm._preparation import _lower_query
    from b12x.gemm._tuning import DenseGemmQuery
    from b12x.gemm.blockscaled import _epilogues as bs_epilogues
    from b12x.preparation import device as prep_device

    l2_bytes = l2_mib * _MIB
    live_props = SimpleNamespace(
        major=cc[0],
        minor=cc[1],
        multi_processor_count=sm_count,
        shared_memory_per_block_optin=101376,
        shared_memory_per_multiprocessor=101376,
        L2_cache_size=l2_bytes,
        name=f"test-gpu-{l2_mib}m",
        uuid=f"GPU-00000000-0000-0000-0000-0000000000{l2_mib:02d}",
    )

    # 1. Verify detect_device captures L2_cache_size onto DetectedDevice.
    monkeypatch.setattr(prep_device, "_DEVICE_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_UUID_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {})
    monkeypatch.setattr(prep_device, "_DEVICE_L2_CACHE_SIZE_CACHE", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: live_props)

    detected = prep_device.detect_device(0)
    assert detected.l2_cache_size == l2_bytes
    assert detected.identity is not None

    # 2. Construct the exact OfflineCudaDeviceProperties shape created by CompilePool._initialize_worker.
    offline_props = type(
        "OfflineCudaDeviceProperties",
        (),
        {
            "major": cc[0],
            "minor": cc[1],
            "multi_processor_count": sm_count,
            "shared_memory_per_block": 101376,
            "shared_memory_per_block_optin": 101376,
            "shared_memory_per_multiprocessor": 101376,
            "L2_cache_size": detected.l2_cache_size,
            "name": detected.identity.product_name,
            "uuid": detected.uuid,
        },
    )()
    assert offline_props.L2_cache_size == l2_bytes

    # 3. Verify _compile_dense_lowering (hardcoded sm_version="sm_120") emits identical
    # compile_key and KernelCompileSpec across offline worker vs live parent materialize().
    query = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=4096,
        in_features=4096,
        out_features=4096,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=4096,
    )
    lowering = _lower_query(
        query,
        detected,
        {"mma_tiler_mn": (128, 256), "_tile_k_override": 64},
    )
    assert lowering.l2_cache_bytes == l2_bytes
    payload = lowering.to_dict()
    assert dg_prep._DenseLowering.from_dict(payload).l2_cache_bytes == l2_bytes

    captured: dict[str, tuple[tuple[object, ...], str]] = {}

    class _DummyDeviceCtx:
        def __init__(self, _ordinal: int):
            pass

        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "device", _DummyDeviceCtx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dg_compile, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        dg_compile,
        "_max_active_clusters_for",
        lambda _cluster_shape, sms: sms,
    )
    monkeypatch.setattr(
        dg_compile, "raise_if_kernel_resolution_frozen", lambda *a, **k: None
    )

    for mode, props in (("offline_worker", offline_props), ("live_parent", live_props)):
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _idx, p=props: p
        )
        dg_compile._get_compiled_dense_gemm.cache_clear()
        dg_prep._compile_dense_lowering.cache_clear()

        def _fake_compile(
            launch, *args, compile_spec: KernelCompileSpec, mode=mode, **kwargs
        ):
            captured[f"dense:{mode}"] = (launch.compile_key(), compile_spec.hash_key)
            return lambda *a, **k: None

        monkeypatch.setattr(dg_compile, "b12x_compile", _fake_compile)
        dg_prep._compile_dense_lowering(payload, 0)

    assert captured["dense:offline_worker"] == captured["dense:live_parent"]
    assert ("evict_c_threshold_bytes", expected_thresh_mib * _MIB) in captured[
        "dense:live_parent"
    ][0][-1]

    # 4. Verify compile_swiglu_down (also hardcoded sm_version="sm_120") agrees identically
    # between offline worker and live parent.
    swiglu_q = bs_epilogues.SwiGLUDownQuery(
        rows=4096,
        width=4096,
        padded_k=4096,
        out_features=4096,
        limit_finite=False,
        limit=0.0,
        round_silu=False,
        clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        residual_capable=False,
        write_scale_rows=False,
    )
    swiglu_payload = bs_epilogues.SWIGLU_DOWN_CONTRACT.encode_query(swiglu_q)
    monkeypatch.setattr(
        bs_epilogues,
        "_get_compiled_swiglu_mxfp8_rows_quant",
        lambda *a, **k: (lambda *aa, **kk: None),
    )

    for mode, props in (("offline_worker", offline_props), ("live_parent", live_props)):
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _idx, p=props: p
        )
        dg_compile._get_compiled_dense_gemm.cache_clear()
        bs_epilogues.compile_swiglu_down.cache_clear()

        def _fake_compile_sw(
            launch, *args, compile_spec: KernelCompileSpec, mode=mode, **kwargs
        ):
            captured[f"swiglu:{mode}"] = (launch.compile_key(), compile_spec.hash_key)
            return lambda *a, **k: None

        monkeypatch.setattr(dg_compile, "b12x_compile", _fake_compile_sw)
        bs_epilogues.compile_swiglu_down(
            swiglu_payload, 0, sm_count, tactic="cutedsl_128x256_k64"
        )

    assert captured["swiglu:offline_worker"] == captured["swiglu:live_parent"]
    assert ("evict_c_threshold_bytes", expected_thresh_mib * _MIB) in captured[
        "swiglu:live_parent"
    ][0][-1]

    # CompilePool validates invalid l2_cache_size eagerly.
    with pytest.raises(ValueError, match="l2_cache_size"):
        compile_pool.CompilePool(
            device_ordinal=0,
            compute_capability=cc,
            device_uuid=detected.uuid or "GPU-test",
            product_name=detected.identity.product_name,
            sm_count=sm_count,
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=101376,
            workers=1,
            l2_cache_size=0,
        )


def test_meta_tensor_lowering_propagates_l2_cache_bytes() -> None:
    """Real device='meta' tensors in gemm preparation must propagate L2 bytes."""
    from b12x.gemm._preparation import _lower_query
    from b12x.gemm._tuning import DenseGemmQuery
    from b12x.preparation.device import DetectedDevice

    sm121_24m = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10"),
        l2_cache_size=24 * _MIB,
    )
    sm120_gc_96m = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 48, "nvidia rtx pro 6000"),
        l2_cache_size=96 * _MIB,
    )

    # 1. NVFP4 meta-tensor lowering via gemm._preparation._lower_query:
    # A + SFA = 24.75 MiB spills 24 MiB L2 (cap=8) but fits 96 MiB L2 (cap=16).
    fp4_query = DenseGemmQuery(
        recipe="nvfp4",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=8192,
        in_features=5376,
        out_features=5376,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=8192,
    )
    low_fp4_gb10 = _lower_query(fp4_query, sm121_24m, {"mma_tiler_mn": (128, 128)})
    low_fp4_gc = _lower_query(fp4_query, sm120_gc_96m, {"mma_tiler_mn": (128, 128)})
    assert low_fp4_gb10.l2_cache_bytes == 24 * _MIB
    assert low_fp4_gb10.swizzle_cap == 8
    assert low_fp4_gc.l2_cache_bytes == 96 * _MIB
    assert low_fp4_gc.swizzle_cap == 16

    # 2. MXFP8 meta-tensor lowering via gemm._preparation._lower_query:
    # 4096x4096x4096 (A = 16 MiB) disables large_m_unroll on 24 MiB L2, keeps True on 96 MiB L2.
    fp8_query = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        output_dtype="bfloat16",
        batch=1,
        max_rows=4096,
        in_features=4096,
        out_features=4096,
        output_mode="provided",
        alpha_mode="unit",
        expected_m=4096,
    )
    low_fp8_gb10 = _lower_query(fp8_query, sm121_24m, {"mma_tiler_mn": (128, 128)})
    low_fp8_gc = _lower_query(fp8_query, sm120_gc_96m, {"mma_tiler_mn": (128, 128)})
    assert low_fp8_gb10.l2_cache_bytes == 24 * _MIB
    assert low_fp8_gb10.policy.large_m_unroll is False
    assert low_fp8_gc.l2_cache_bytes == 96 * _MIB
    assert low_fp8_gc.policy.large_m_unroll is True


def test_l2_cache_memoization_and_dynamo_disable_and_simplifications(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unpatched-only L2 cache memoization, dynamo disable wrappers, and dead-code cleanup."""
    import inspect
    from b12x._lib.dense_gemm import execution as dg_exec
    from b12x._lib.dense_gemm._prefill_128x256 import (
        _EVICT_C_THRESHOLD_BYTES,
        Prefill128x256Mxfp8Kernel,
        Prefill128x256SwiGLUQuantKernel,
    )
    from b12x._lib.quant import csf_blocks_tuning as csf
    from b12x._lib.utils import l2 as l2_mod

    # 1. Real unpatched torch.cuda.get_device_properties is recognized for caching;
    # monkeypatched functions bypass _CUDA_L2_CACHE so tests never see stale entries.
    assert l2_mod._is_unpatched_torch_get_device_properties(
        torch.cuda.get_device_properties
    )
    monkeypatch.setattr(l2_mod, "_CUDA_L2_CACHE", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=24 * _MIB, major=12, minor=1),
    )
    assert not l2_mod._is_unpatched_torch_get_device_properties(
        torch.cuda.get_device_properties
    )
    assert get_l2_cache_size(0) == 24 * _MIB
    assert l2_mod._CUDA_L2_CACHE == {}

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=48 * _MIB, major=12, minor=0),
    )
    assert get_l2_cache_size(0) == 48 * _MIB
    assert l2_mod._CUDA_L2_CACHE == {}

    # 2. Eager dense_gemm helper is wrapped with @torch._dynamo.disable.
    assert hasattr(dg_exec._cuda_l2_cache_bytes, "__wrapped__")

    # 3. quantize_c=True ignores l2_cache_bytes; Prefill128x256SwiGLUQuantKernel has no l2_cache_bytes param.
    qc_kern = Prefill128x256Mxfp8Kernel(
        quantize_c=True, use_pdl=False, l2_cache_bytes=24 * _MIB
    )
    assert qc_kern.evict_c_threshold_bytes == _EVICT_C_THRESHOLD_BYTES
    assert (
        "l2_cache_bytes"
        not in inspect.signature(Prefill128x256SwiGLUQuantKernel.__init__).parameters
    )

    # 4. Dead constant removed from csf_blocks_tuning.
    assert not hasattr(csf, "_SM121_SHARED_EXCEPTIONS_MAX_OUTPUT_BYTES")


def test_blockscaled_and_block_fp8_linear_propagate_l2_cache_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """blockscaled and block_fp8_linear preparation must preserve DetectedDevice / ordinal L2 capacity."""
    from b12x.gemm.block_fp8_linear import _preparation as bfp8_prep
    from b12x.gemm.block_fp8_linear._tuning import BlockFp8LinearQuery
    from b12x.gemm.blockscaled import _preparation as bs_prep
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        FixedBlockscaledQuery,
    )
    from b12x.preparation.device import DetectedDevice

    sm120_48m = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 0), 48, "nvidia rtx 5070"),
        l2_cache_size=48 * _MIB,
    )
    sm121_24m = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10"),
        l2_cache_size=24 * _MIB,
    )

    # 1. blockscaled packed lowering preserves DetectedDevice.l2_cache_size (48 MiB vs 24 MiB):
    # NVFP4 8192x5376x5376 (A + SFA = 24.75 MiB): fits 48 MiB (32 MiB cutoff -> cap=16),
    # spills 24 MiB (16 MiB cutoff -> cap=8).
    bs_query = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=8192,
        in_features=5376,
        padded_in_features=5376,
        out_features=5376,
        expected_m=8192,
    )
    bs_cfg = BlockscaledConfig(mode="quantized")
    low_bs_48m = bs_prep._lower_dense_with_hint(bs_query, bs_cfg, sm120_48m, 8192)
    low_bs_24m = bs_prep._lower_dense_with_hint(bs_query, bs_cfg, sm121_24m, 8192)
    assert low_bs_48m.l2_cache_bytes == 48 * _MIB
    assert low_bs_48m.swizzle_cap == 16
    assert low_bs_24m.l2_cache_bytes == 24 * _MIB
    assert low_bs_24m.swizzle_cap == 8

    # 2. blockscaled fixed lowering preserves DetectedDevice.l2_cache_size.
    fixed_q = FixedBlockscaledQuery(
        recipe="nvfp4",
        call_kind="mm",
        max_rows=8192,
        in_features=5376,
        padded_in_features=5376,
        out_features=5376,
        input_dtype="float4_e2m1fn",
        output_dtype="bfloat16",
        expected_m=8192,
        alpha_mode="unit",
    )
    low_fixed_48m, _ = bs_prep._fixed_lowering(fixed_q, sm120_48m)
    low_fixed_24m, _ = bs_prep._fixed_lowering(fixed_q, sm121_24m)
    assert low_fixed_48m.l2_cache_bytes == 48 * _MIB
    assert low_fixed_48m.swizzle_cap == 16
    assert low_fixed_24m.l2_cache_bytes == 24 * _MIB
    assert low_fixed_24m.swizzle_cap == 8

    # 3. block_fp8_linear._dense_lowering preserves DetectedDevice.l2_cache_size (48 MiB)
    # and compile_block_fp8 attaches get_l2_cache_size(ordinal) (24 MiB on GB10).
    bfp8_q = BlockFp8LinearQuery(
        max_tokens=4096,
        in_features=4096,
        out_features=4096,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="functional",
        weight_block_size=32,
    )
    bfp8_cfg = bfp8_prep.TUNING.default_config(bfp8_q, sm120_48m.identity)
    low_bfp8_48m = bfp8_prep._dense_lowering(bfp8_q, bfp8_cfg, sm120_48m)
    assert low_bfp8_48m.l2_cache_bytes == 48 * _MIB

    captured_lowering: list[dict[str, object]] = []

    class _DummyDeviceCtx:
        def __init__(self, _ordinal: int):
            pass

        def __enter__(self):
            return None

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _DummyDeviceCtx)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(L2_cache_size=24 * _MIB, major=12, minor=1),
    )
    monkeypatch.setattr(
        "b12x._lib.quant.mxfp8_rows._get_compiled_mxfp8_rows_quant",
        lambda *a, **k: (lambda *aa, **kk: None),
    )
    monkeypatch.setattr(
        bfp8_prep._module__lib_dense_gemm_preparation,
        "_compile_dense_lowering",
        lambda payload, _ordinal: captured_lowering.append(payload) or None,
    )
    bfp8_prep.compile_block_fp8.cache_clear()
    bfp8_prep.compile_block_fp8(
        bfp8_prep.TUNING.encode_query(bfp8_q),
        bfp8_prep.TUNING.encode_config(bfp8_cfg),
        0,
        48,
    )
    assert captured_lowering and captured_lowering[0]["l2_cache_bytes"] == 24 * _MIB


def test_wo_projection_tuning_uses_device_l2_for_green_ctx_prefill() -> None:
    """48-SM Green Context on 96 MiB SM120 must keep wo_b_large_m_unroll=True for 4096x4096 prefill."""
    from b12x.gemm.wo_projection._tuning import (
        WoProjectionQuery,
        _dense_autotune_geometry,
    )

    query = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=4096,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
        dynamic_tokens=False,
        sfb_k_replicated=False,
        wo_a_tiled=False,
        wo_b_tiled=False,
    )
    gb10_24m = DeviceIdentity("nvidia", (12, 1), 48, "nvidia gb10")
    sm120_gc_96m = DeviceIdentity("nvidia", (12, 0), 48, "nvidia rtx pro 6000")

    geom_gb10 = _dense_autotune_geometry(query, gb10_24m)
    geom_sm120_gc = _dense_autotune_geometry(query, sm120_gc_96m)
    assert geom_gb10 is not None and geom_sm120_gc is not None
    assert geom_gb10["def_b_unroll"] is False
    assert geom_sm120_gc["def_b_unroll"] is True


def test_compile_pool_initialize_worker_exposes_l2_cache_size_in_subprocess() -> None:
    """Real CompilePool._initialize_worker must expose l2_cache_size on OfflineCudaDeviceProperties."""
    repo_root = Path(__file__).resolve().parents[3]
    exp_root = repo_root / "flashinfer" / "experimental"
    code = """
import multiprocessing
import torch
from b12x._lib.compile_pool import _initialize_worker
from b12x._lib.utils.l2 import get_l2_cache_size

act = multiprocessing.Array("q", (0, 0))
_initialize_worker(
    0,
    (12, 0),
    "GPU-00000000-0000-0000-0000-000000000048",
    "nvidia rtx 5070 ti",
    70,
    101376,
    101376,
    act,
    (),
    70,
    48 << 20,
)
props = torch.cuda.get_device_properties(0)
assert props.L2_cache_size == (48 << 20), props.L2_cache_size
assert get_l2_cache_size(0) == (48 << 20), get_l2_cache_size(0)
assert get_l2_cache_size(None) == (48 << 20), get_l2_cache_size(None)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        env={
            "PYTHONPATH": f"{repo_root}:{exp_root}",
            "CUDA_VISIBLE_DEVICES": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
