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

"""SM120 Distributed Shared Memory (DSMEM) cluster split-K eligibility & occupancy helpers."""

from __future__ import annotations

import os
from typing import Any

import torch

from b12x._lib.compile_plan import planning
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.utils.pdl import parse_pdl_env

SM120_DSMEM_CLUSTER_SIZES = (2, 4, 8)
SM120_DSMEM_AUTO_CLUSTER_SIZES = (2, 4)
SM120_DSMEM_MAX_CLUSTER_CTAS_PER_SM = 2
_DEFAULT_SMEM_PER_SM_BYTES = 102400
_DEFAULT_REGS_PER_SM = 65536
_CLUSTER_LAUNCH_CACHE: dict[int, bool] = {}
_CLUSTER_OCCUPANCY_CACHE: dict[tuple[object, ...], tuple[int, int]] = {}


def _cuda_device_ordinal(device: int | torch.device | str | None) -> int | None:
    """Resolve a CUDA device specifier to a non-negative integer ordinal, or None."""
    if isinstance(device, bool):
        return None
    if device is None:
        if not torch.cuda.is_available():
            return None
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return device if device >= 0 else None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        if device.index is not None:
            return int(device.index)
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    if isinstance(device, str):
        if not device.startswith("cuda"):
            return None
        dev = torch.device(device)
        if dev.index is not None:
            return int(dev.index)
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
    return None


def _is_offline_compile_worker() -> bool:
    """Return True when executing inside a CPU-only b12x offline compile worker.

    Offline compile workers hide GPUs via ``CUDA_VISIBLE_DEVICES=""`` and must
    NEVER invoke ``cuda.bindings.driver`` (``cuInit``, ``cuDeviceGet``,
    ``cuOccupancyMaxActiveClusters``, etc.), which bypasses PyTorch's offline
    sandbox and opens all physical ``/dev/nvidia*`` devices across all workers,
    deadlocking/thrashing the kernel driver RM lock.
    """
    try:
        from b12x._lib import compiler

        return compiler._OFFLINE_COMPILE_DEVICE_ORDINAL is not None
    except Exception:
        return False


def _driver_prohibited() -> bool:
    """Return True when calling CUDA driver APIs is unsafe (offline worker / hidden GPUs)."""
    return _is_offline_compile_worker() or (
        os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized()
    )


def _occupancy_query_prohibited() -> bool:
    """Return True when live CUDA cluster occupancy queries must be skipped."""
    return _is_offline_compile_worker() or planning() or not torch.cuda.is_initialized()


def _resolve_cu_stream(ordinal: int, stream: object | None = None):
    """Return a CUDA driver ``CUstream`` handle for ``stream`` or the active Torch stream."""
    if _driver_prohibited():
        return None
    import cuda.bindings.driver as cuda

    if stream is not None:
        if isinstance(stream, cuda.CUstream):
            return stream
        raw = getattr(stream, "cuda_stream", None)
        return cuda.CUstream(int(raw if raw is not None else stream))
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            return cuda.CUstream(int(torch.cuda.current_stream(ordinal).cuda_stream))
        except Exception:
            return None
    return None


def device_cluster_launch_supported(
    device: int | torch.device | str | None = None,
) -> bool:
    """Return True iff the CUDA driver reports ``CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH``."""
    ordinal = _cuda_device_ordinal(device)
    if ordinal is None:
        return False
    if _is_offline_compile_worker():
        return get_sm_version(device) >= 120
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized():
        return False
    cached = _CLUSTER_LAUNCH_CACHE.get(ordinal)
    if cached is not None:
        return cached
    try:
        import cuda.bindings.driver as cuda

        status, cu_dev = cuda.cuDeviceGet(ordinal)
        if status == cuda.CUresult.CUDA_ERROR_NOT_INITIALIZED:
            init_status, *_ = cuda.cuInit(0)
            if init_status != cuda.CUresult.CUDA_SUCCESS:
                return False
            status, cu_dev = cuda.cuDeviceGet(ordinal)
        if status != cuda.CUresult.CUDA_SUCCESS:
            return False
        attr = getattr(
            cuda.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH", None
        )
        if attr is None:
            return False
        status, value = cuda.cuDeviceGetAttribute(attr, cu_dev)
        if status != cuda.CUresult.CUDA_SUCCESS:
            return False
        supported = int(value) > 0
        _CLUSTER_LAUNCH_CACHE[ordinal] = supported
        return supported
    except Exception:
        return False


def _stream_green_ctx_sm_count(
    ordinal: int, *, stream: object | None = None
) -> int | None:
    """Return the active green-context SM count for ``stream`` if bound to one, else None."""
    if _driver_prohibited():
        return None
    from b12x._lib.utils.device import _active_green_ctx_sm_count

    return _active_green_ctx_sm_count(ordinal, stream=stream)


def get_active_sm_count(
    device: int | torch.device | str | None = None,
    *,
    stream: object | None = None,
) -> int:
    """Return active SM count, respecting green-context SM partitioning and SM budgets."""
    ordinal = _cuda_device_ordinal(device)
    if ordinal is None:
        return 0
    green_sms = _stream_green_ctx_sm_count(ordinal, stream=stream)
    if green_sms is not None:
        active = int(green_sms)
    else:
        try:
            active = int(
                torch.cuda.get_device_properties(ordinal).multi_processor_count
            )
        except Exception:
            return 0
    from b12x._lib.utils.device import clamp_sm_count

    return clamp_sm_count(ordinal, active, query_green_ctx=False)


def device_sm_limits(
    device: int | torch.device | str | None = None,
) -> tuple[int, int]:
    """Return ``(max_smem_per_sm_bytes, max_regs_per_sm)`` for ``device``."""
    ordinal = _cuda_device_ordinal(device)
    if ordinal is None:
        return (_DEFAULT_SMEM_PER_SM_BYTES, _DEFAULT_REGS_PER_SM)
    try:
        props = torch.cuda.get_device_properties(ordinal)
        smem = int(
            getattr(
                props, "shared_memory_per_multiprocessor", _DEFAULT_SMEM_PER_SM_BYTES
            )
        )
        regs = int(getattr(props, "regs_per_multiprocessor", _DEFAULT_REGS_PER_SM))
        return (
            smem if smem > 0 else _DEFAULT_SMEM_PER_SM_BYTES,
            regs if regs > 0 else _DEFAULT_REGS_PER_SM,
        )
    except Exception:
        return (_DEFAULT_SMEM_PER_SM_BYTES, _DEFAULT_REGS_PER_SM)


def sm120_dsmem_split_eligible(num_splits: int) -> bool:
    """Return True when ``num_splits`` is a supported SM120 DSMEM cluster size (<= 8)."""
    return int(num_splits) in SM120_DSMEM_CLUSTER_SIZES


def sm120_dsmem_env_disabled(
    env_var: str | None = "B12X_TC_GEMV_DSMEM_SPLIT",
) -> bool:
    """Return True when DSMEM cluster split-K is explicitly disabled via env kill switch."""
    if env_var is not None:
        specific = parse_pdl_env(os.environ.get(env_var))
        if specific is not None:
            return not specific
    global_override = parse_pdl_env(os.environ.get("B12X_SM120_DSMEM_SPLIT"))
    if global_override is not None:
        return not global_override
    return False


def sm120_dsmem_cluster_feasible(
    device: int | torch.device | str | None = None,
    *,
    num_splits: int,
    stream: object | None = None,
) -> bool:
    """Return True when hardware and the active stream context can launch a cluster of ``num_splits``."""
    if not sm120_dsmem_split_eligible(num_splits):
        return False
    ordinal = _cuda_device_ordinal(device)
    if ordinal is None:
        return False
    if get_sm_version(device) < 120:
        return False
    if not device_cluster_launch_supported(ordinal):
        return False
    if get_active_sm_count(ordinal, stream=stream) < int(num_splits):
        return False
    return True


def validate_explicit_dsmem_cluster(
    device: int | torch.device | str | None,
    *,
    num_splits: int,
    stream: object | None = None,
    feasible_fn=None,
) -> None:
    """Validate explicit ``use_dsmem=True`` split count and live cluster feasibility."""
    if not sm120_dsmem_split_eligible(num_splits):
        raise ValueError(
            f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {num_splits}"
        )
    check = sm120_dsmem_cluster_feasible if feasible_fn is None else feasible_fn
    if not planning() and not check(device, num_splits=num_splits, stream=stream):
        from b12x.preparation.types import CandidateResourceIneligibleError

        raise CandidateResourceIneligibleError(
            f"DSMEM cluster split-K (split_k={num_splits}) is not supported on device {device} / active stream context"
        )


def sm120_dsmem_split_enabled(
    device: int | torch.device | str | None = None,
    *,
    num_splits: int,
    env_var: str | None = None,
    default: bool = False,
    stream: object | None = None,
) -> bool:
    """Return whether SM12x DSMEM cluster split-K should be enabled for ``device``.

    Requires ``num_splits in (2, 4, 8)``, SM120+ capability, driver support for
    ``CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH``, and an active SM partition (including
    any active green context) with at least ``num_splits`` SMs.  Without an
    explicit environment override, SM120 ``(12, 0)`` and SM121 ``(12, 1)`` both
    enable ``SM120_DSMEM_AUTO_CLUSTER_SIZES`` ``(2, 4)`` by default — passing
    ``default=False`` does not opt out of ``(2, 4)`` on SM120/SM121 (use
    ``env_var`` or ``B12X_SM120_DSMEM_SPLIT=0`` to disable), while larger
    cluster sizes (e.g. ``8``) and newer SM122+ architectures follow ``default``.
    Callers MUST fold the returned boolean into both the kernel constructor and
    its ``KernelCompileSpec`` / ``@program_cache`` key.
    """
    if not sm120_dsmem_cluster_feasible(device, num_splits=num_splits, stream=stream):
        return False
    if env_var is not None:
        specific = parse_pdl_env(os.environ.get(env_var))
        if specific is not None:
            return specific
    global_override = parse_pdl_env(os.environ.get("B12X_SM120_DSMEM_SPLIT"))
    if global_override is not None:
        return global_override
    sm = get_sm_version(device)
    if sm in (120, 121):
        return (int(num_splits) in SM120_DSMEM_AUTO_CLUSTER_SIZES) or bool(default)
    return bool(default) and sm >= 120


def sm120_dsmem_occupancy_ok(
    device: int | torch.device | str | None,
    n_blocks: int,
    num_splits: int,
    *,
    stream: object | None = None,
) -> bool:
    """Return True when the cluster size fits on ``device`` without oversubscribing SMs."""
    num_splits = int(num_splits)
    if not sm120_dsmem_split_eligible(num_splits):
        return False
    sm_count = get_active_sm_count(device, stream=stream)
    if sm_count < num_splits:
        return False
    if num_splits >= 4 and int(n_blocks) * num_splits > 2 * sm_count:
        return False
    return True


def sm120_dsmem_context_key(
    device: int | torch.device | str | None = None,
    *,
    env_var: str | None = "B12X_TC_GEMV_DSMEM_SPLIT",
    default: bool = False,
    stream: object | None = None,
) -> tuple[bool, int] | tuple[bool, int, bool]:
    """Return a hashable context key capturing active DSMEM toggle and SM partition.

    Intended for outer ``@program_cache(scope="preparation", context_key=...)``
    factories so toggling DSMEM env vars, switching to a partitioned green
    context, or crossing from compile planning into materialization never
    serves stale cached preparations.
    """
    enabled = sm120_dsmem_split_enabled(
        device,
        num_splits=2,
        env_var=env_var,
        default=default,
        stream=stream,
    )
    if not enabled:
        return (False, 0)
    sm_count = get_active_sm_count(device, stream=stream)
    return (True, sm_count, True) if planning() else (True, sm_count)


def dsmem_partials_smem_bytes(
    warps: int,
    max_rows: int,
    n_tiles: int = 1,
) -> int:
    """Return dynamic shared-memory bytes required by TC-GEMV ``SharedStorage``."""
    max_m_tiles = (int(max_rows) + 7) // 8
    return int(warps) * 32 * 4 * max_m_tiles * int(n_tiles) * 4 + 16


def estimate_dsmem_ctas_per_sm(
    device: int | torch.device | str | None = None,
    *,
    threads_per_block: int,
    smem_bytes: int,
    estimated_regs_per_thread: int,
    smem_per_sm: int | None = None,
    regs_per_sm: int | None = None,
) -> int:
    """Estimate resident CTAs/SM bounded by per-SM shared memory and register file."""
    if smem_per_sm is None or regs_per_sm is None:
        dev_smem, dev_regs = device_sm_limits(device)
        if smem_per_sm is None:
            smem_per_sm = dev_smem
        if regs_per_sm is None:
            regs_per_sm = dev_regs
    max_by_smem = int(smem_per_sm) // max(int(smem_bytes), 1)
    warps_per_cta = max(1, (int(threads_per_block) + 31) // 32)
    # NVIDIA SM register file allocates in 256-register granules per warp.
    regs_per_warp = ((max(1, int(estimated_regs_per_thread)) * 32 + 255) // 256) * 256
    regs_per_cta = warps_per_cta * regs_per_warp
    max_by_regs = int(regs_per_sm) // max(regs_per_cta, 1)
    return max(0, min(max_by_smem, max_by_regs))


def dsmem_auto_requires_single_wave(
    compute_capability: tuple[int, int] | None,
    *,
    active_sm_count: int = 0,
    physical_sm_count: int | None = None,
) -> bool:
    """Return whether automatic DSMEM cluster split-K enforces a single-wave cap.

    SM120 enforces the single-wave cluster cap unconditionally. Full-device
    SM121 (GB10, 48 SMs) allows multi-wave automatic DSMEM, whereas partitioned
    SM121 green contexts (``active_sm_count < physical_sm_count``) re-enable
    the single-wave cap.
    """
    if compute_capability != (12, 1):
        return True
    if type(physical_sm_count) is int and physical_sm_count > 0:
        return int(active_sm_count) < physical_sm_count
    return False


def sm120_dsmem_auto_requires_single_wave(
    device: int | torch.device | str | None = None,
    *,
    stream: object | None = None,
) -> bool:
    """Return whether automatic DSMEM selection requires single-wave residency.

    SM120 restricts automatic DSMEM to single-wave grids so multi-wave tail
    scheduling does not offset the global-memory reduction savings. Full-device
    SM121 (GB10, 48 SMs) allows multi-wave automatic DSMEM because its small SM
    count places most split-K decode projections above one cluster wave while
    DSMEM still removes global scratch traffic and flag-zero memsets;
    partitioned SM121 green contexts (``active_sms < total_sms``) and non-CUDA
    inputs retain the single-wave cap.
    """
    ordinal = _cuda_device_ordinal(device)
    if ordinal is None:
        return True
    if get_sm_version(ordinal) != 121:
        return True
    active_sms = get_active_sm_count(ordinal, stream=stream)
    try:
        total_sms = int(torch.cuda.get_device_properties(ordinal).multi_processor_count)
    except Exception:
        return True
    if total_sms <= 0:
        return True
    return dsmem_auto_requires_single_wave(
        (12, 1),
        active_sm_count=active_sms,
        physical_sm_count=total_sms,
    )


def sm120_dsmem_auto_policy(
    *,
    compute_capability: tuple[int, int] | None,
    active_sm_count: int,
    physical_sm_count: int | None = None,
    n_blocks: int,
    split_k: int,
    warps: int,
    max_rows: int,
    n_tiles: int = 1,
    estimated_regs_per_thread: int = 64,
    max_rows_for_split4: int | None = None,
    env_var: str | None = "B12X_TC_GEMV_DSMEM_SPLIT",
    default: bool = False,
    env_override: bool | None = None,
    global_env_override: bool | None = None,
    smem_per_sm: int = _DEFAULT_SMEM_PER_SM_BYTES,
    regs_per_sm: int = _DEFAULT_REGS_PER_SM,
) -> bool:
    """Device-free occupancy and single-wave predicate for automatic SM12x DSMEM split-K."""
    split_k = int(split_k)
    n_blocks = int(n_blocks)
    warps = int(warps)
    max_rows = int(max_rows)
    n_tiles = int(n_tiles)
    if n_blocks <= 0 or warps <= 0 or max_rows <= 0 or n_tiles <= 0:
        return False
    if split_k not in SM120_DSMEM_AUTO_CLUSTER_SIZES:
        return False
    if n_tiles > 1:
        return False
    if (
        split_k == 4
        and max_rows_for_split4 is not None
        and max_rows > int(max_rows_for_split4)
    ):
        return False
    if compute_capability is None or len(compute_capability) != 2:
        return False
    major, minor = int(compute_capability[0]), int(compute_capability[1])
    sm = major * 10 + minor
    if sm < 120:
        return False
    active_sms = int(active_sm_count)
    if active_sms < split_k:
        return False
    specific = (
        env_override
        if env_override is not None
        else (parse_pdl_env(os.environ.get(env_var)) if env_var is not None else None)
    )
    if specific is not None:
        if not specific:
            return False
    else:
        global_ov = (
            global_env_override
            if global_env_override is not None
            else parse_pdl_env(os.environ.get("B12X_SM120_DSMEM_SPLIT"))
        )
        if global_ov is not None:
            if not global_ov:
                return False
        elif sm in (120, 121):
            if not ((split_k in SM120_DSMEM_AUTO_CLUSTER_SIZES) or bool(default)):
                return False
        elif not (bool(default) and sm >= 120):
            return False
    # Conservative upper bound shared across all four TC-GEMV families; actual
    # per-kernel SharedStorage bytes are validated in validate_launcher_dsmem_cluster.
    smem_bytes = dsmem_partials_smem_bytes(warps, max_rows, n_tiles)
    ctas_per_sm = estimate_dsmem_ctas_per_sm(
        None,
        threads_per_block=warps * 32,
        smem_bytes=smem_bytes,
        estimated_regs_per_thread=estimated_regs_per_thread,
        smem_per_sm=smem_per_sm,
        regs_per_sm=regs_per_sm,
    )
    if ctas_per_sm < 1:
        return False
    if not dsmem_auto_requires_single_wave(
        (major, minor),
        active_sm_count=active_sms,
        physical_sm_count=physical_sm_count,
    ):
        return True
    effective_ctas_per_sm = min(ctas_per_sm, SM120_DSMEM_MAX_CLUSTER_CTAS_PER_SM)
    max_clusters_per_wave = (active_sms // split_k) * effective_ctas_per_sm
    return n_blocks <= max_clusters_per_wave


def sm120_dsmem_auto_enabled(
    device: int | torch.device | str | None,
    *,
    n_blocks: int,
    split_k: int,
    warps: int,
    max_rows: int,
    n_tiles: int = 1,
    estimated_regs_per_thread: int = 64,
    max_rows_for_split4: int | None = None,
    env_var: str | None = "B12X_TC_GEMV_DSMEM_SPLIT",
    default: bool = False,
    stream: object | None = None,
) -> bool:
    """Unified SMEM/register-aware CTA occupancy gate for automatic DSMEM split-K.

    Used across all four TC-GEMV kernels (``MXFP8MultiRowTCGemvKernel``,
    ``GroupedWoaTCGemvKernel``, ``TensorCoreGemvKernel``, and
    ``DualBf16TCGemvKernel``):
    - Requires ``split_k in (2, 4)`` (8-CTA clusters span an 8-SM GPC barrier
      and regress empirically on SM120 even within a single wave).
    - Requires single N-tile CTAs (``n_tiles == 1``); multi-N-tile CTAs
      (``n_per_cta=32``) double register pressure (down to 1 CTA/SM) and cross-SM
      DSMEM traffic, regressing on decode shapes.
    - Respects per-kernel ``max_rows_for_split4`` bounds (e.g. BF16 TC-GEMV
      caps ``split_k=4`` at ``max_rows <= 8``).
    - Requires real hardware cluster support and green-context SM feasibility.
    - Checks SMEM/register-bounded CTA occupancy (at least 1 CTA/SM), and when
      :func:`sm120_dsmem_auto_requires_single_wave` is True (all SM120 devices
      and partitioned SM121 green contexts) bounds ``n_blocks`` to a single
      hardware cluster wave (capped at 2 clustered CTAs/SM).
    """
    split_k = int(split_k)
    n_blocks = int(n_blocks)
    warps = int(warps)
    max_rows = int(max_rows)
    n_tiles = int(n_tiles)
    if n_blocks <= 0 or warps <= 0 or max_rows <= 0 or n_tiles <= 0:
        return False
    if split_k not in SM120_DSMEM_AUTO_CLUSTER_SIZES:
        return False
    if n_tiles > 1:
        return False
    if (
        split_k == 4
        and max_rows_for_split4 is not None
        and max_rows > int(max_rows_for_split4)
    ):
        return False
    if not sm120_dsmem_split_enabled(
        device,
        num_splits=split_k,
        env_var=env_var,
        default=default,
        stream=stream,
    ):
        return False
    ordinal = _cuda_device_ordinal(device)
    if ordinal is None:
        return False
    sm = get_sm_version(ordinal)
    cc = (sm // 10, sm % 10) if sm > 0 else None
    active_sms = get_active_sm_count(ordinal, stream=stream)
    physical_sms: int | None = None
    if sm == 121:
        try:
            total_sms = int(
                torch.cuda.get_device_properties(ordinal).multi_processor_count
            )
        except Exception:
            total_sms = 0
        physical_sms = total_sms if total_sms > 0 else active_sms + 1
    smem_per_sm, regs_per_sm = device_sm_limits(ordinal)
    return sm120_dsmem_auto_policy(
        compute_capability=cc,
        active_sm_count=active_sms,
        physical_sm_count=physical_sms,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=warps,
        max_rows=max_rows,
        n_tiles=n_tiles,
        estimated_regs_per_thread=estimated_regs_per_thread,
        max_rows_for_split4=max_rows_for_split4,
        env_var=env_var,
        default=default,
        env_override=True,
        smem_per_sm=smem_per_sm,
        regs_per_sm=regs_per_sm,
    )


def _resolve_cu_function(raw_program: Any):
    """Extract a CUDA driver ``CUfunction`` from a compiled b12x / CuTe program."""
    import cuda.bindings.driver as cuda

    executable = getattr(raw_program, "_executable", raw_program)
    # Path 1: disk-cached / serialized CuTe executable exposing (library, kernel_info)
    library = getattr(executable, "library", None)
    kernel_info = getattr(executable, "kernel_info", None)
    if library is not None and kernel_info and len(kernel_info) == 1:
        (name,) = kernel_info
        status, kernel = cuda.cuLibraryGetKernel(
            cuda.CUlibrary(int(library)),
            name.encode() if isinstance(name, str) else name,
        )
        if status == cuda.CUresult.CUDA_SUCCESS:
            status, func = cuda.cuKernelGetFunction(kernel)
            if status == cuda.CUresult.CUDA_SUCCESS:
                return func
    # Path 2: freshly JIT-compiled CuTe executable exposing jit_module
    jit_module = getattr(executable, "jit_module", None)
    if jit_module is not None:
        for entry in getattr(jit_module, "cuda_modules", ()):
            kernel = getattr(entry, "kernel", None)
            if kernel is not None:
                status, func = cuda.cuKernelGetFunction(cuda.CUkernel(int(kernel)))
                if status == cuda.CUresult.CUDA_SUCCESS:
                    return func
        cuda_libs = getattr(jit_module, "cuda_library", ())
        if cuda_libs:
            from cuda.bindings import runtime as cudart

            for lib in cuda_libs:
                st_c, count = cudart.cudaLibraryGetKernelCount(lib)
                if st_c == cudart.cudaError_t.cudaSuccess and count > 0:
                    st_e, kernels = cudart.cudaLibraryEnumerateKernels(count, lib)
                    if st_e == cudart.cudaError_t.cudaSuccess and kernels:
                        status, func = cuda.cuKernelGetFunction(
                            cuda.CUkernel(int(kernels[0]))
                        )
                        if status == cuda.CUresult.CUDA_SUCCESS:
                            return func
    return None


def query_cluster_occupancy(
    raw_program: Any,
    *,
    grid_x: int,
    cluster_size: int,
    threads_per_block: int,
    dynamic_smem_bytes: int = 0,
    ordinal: int | None = None,
    stream: object | None = None,
) -> tuple[int, int]:
    """Return ``(max_potential_cluster_size, max_active_clusters)`` via CUDA Driver API.

    Queries ``cuOccupancyMaxPotentialClusterSize`` and
    ``cuOccupancyMaxActiveClusters`` for ``cluster=(1, cluster_size, 1)`` on the
    compiled kernel, binding ``hStream`` so green-context SM partitions are
    respected.  Returns ``(0, 0)`` if the driver query fails.
    """
    if _occupancy_query_prohibited():
        return (0, 0)
    try:
        import cuda.bindings.driver as cuda

        func = _resolve_cu_function(raw_program)
        if func is None:
            return (0, 0)
        attr = cuda.CUlaunchAttribute()
        attr.id = cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.value.clusterDim.x = 1
        attr.value.clusterDim.y = int(cluster_size)
        attr.value.clusterDim.z = 1

        cfg = cuda.CUlaunchConfig()
        cfg.gridDimX = int(grid_x)
        cfg.gridDimY = int(cluster_size)
        cfg.gridDimZ = 1
        cfg.blockDimX = int(threads_per_block)
        cfg.blockDimY = 1
        cfg.blockDimZ = 1
        cfg.sharedMemBytes = int(dynamic_smem_bytes)
        cu_stream = (
            _resolve_cu_stream(ordinal, stream)
            if ordinal is not None
            else (
                _resolve_cu_stream(int(torch.cuda.current_device()), stream)
                if torch.cuda.is_available() and torch.cuda.is_initialized()
                else None
            )
        )
        if cu_stream is not None:
            cfg.hStream = cu_stream
        cfg.attrs = [attr]
        cfg.numAttrs = 1

        st_pot, potential = cuda.cuOccupancyMaxPotentialClusterSize(func, cfg)
        if st_pot != cuda.CUresult.CUDA_SUCCESS:
            return (0, 0)
        st_act, active_clusters = cuda.cuOccupancyMaxActiveClusters(func, cfg)
        if st_act != cuda.CUresult.CUDA_SUCCESS:
            return (int(potential), 0)
        return (int(potential), int(active_clusters))
    except Exception:
        return (0, 0)


def _is_no_compile_phase() -> bool:
    """Return True inside b12x PreparationSession's cache-only no-compilation phase."""
    try:
        from b12x._lib import compiler

        return getattr(compiler._call_cute_compile, "__name__", "") == "reject_compile"
    except Exception:
        return False


def validate_launcher_dsmem_cluster(
    launcher: Any,
    *,
    grid_x: int,
    cluster_size: int,
    threads_per_block: int,
    dynamic_smem_bytes: int,
    require_single_wave: bool,
    ordinal: int | None = None,
    stream: object | None = None,
) -> bool:
    """Validate compiled DSMEM cluster launch feasibility and optional single-wave residency.

    Returns ``True`` during compile planning, inside offline compile workers,
    before CUDA initialization, or when the launcher carries no program
    dependencies. Otherwise loads any deferred program artifact and queries
    CUDA cluster occupancy, requiring ``potential >= cluster_size`` and
    ``active_clusters >= (grid_x if require_single_wave else 1)`` (failing
    closed with ``False`` if an uncompiled deferred program cannot be loaded).
    """
    if _occupancy_query_prohibited():
        return True
    deps = getattr(launcher, "__b12x_dependencies__", None)
    if not deps:
        return True
    raw = deps[0]
    active_sms = (
        get_active_sm_count(ordinal, stream=stream) if ordinal is not None else 0
    )
    cache_key = (
        getattr(raw, "__b12x_programs__", id(raw)),
        int(grid_x),
        int(cluster_size),
        int(threads_per_block),
        int(dynamic_smem_bytes),
        int(active_sms),
    )
    cached = _CLUSTER_OCCUPANCY_CACHE.get(cache_key)
    if cached is not None:
        potential, active_clusters = cached
    else:
        potential, active_clusters = query_cluster_occupancy(
            raw,
            grid_x=grid_x,
            cluster_size=cluster_size,
            threads_per_block=threads_per_block,
            dynamic_smem_bytes=dynamic_smem_bytes,
            ordinal=ordinal,
            stream=stream,
        )
        if potential > 0 and active_clusters > 0:
            _CLUSTER_OCCUPANCY_CACHE[cache_key] = (potential, active_clusters)
    if potential < int(cluster_size) or active_clusters < 1:
        return False
    if (
        require_single_wave
        and not _is_no_compile_phase()
        and int(grid_x) > active_clusters
    ):
        return False
    return True


__all__ = [
    "SM120_DSMEM_AUTO_CLUSTER_SIZES",
    "SM120_DSMEM_CLUSTER_SIZES",
    "SM120_DSMEM_MAX_CLUSTER_CTAS_PER_SM",
    "device_cluster_launch_supported",
    "device_sm_limits",
    "dsmem_auto_requires_single_wave",
    "dsmem_partials_smem_bytes",
    "estimate_dsmem_ctas_per_sm",
    "get_active_sm_count",
    "query_cluster_occupancy",
    "sm120_dsmem_auto_enabled",
    "sm120_dsmem_auto_policy",
    "sm120_dsmem_auto_requires_single_wave",
    "sm120_dsmem_cluster_feasible",
    "sm120_dsmem_context_key",
    "sm120_dsmem_env_disabled",
    "sm120_dsmem_occupancy_ok",
    "sm120_dsmem_split_eligible",
    "sm120_dsmem_split_enabled",
    "validate_explicit_dsmem_cluster",
    "validate_launcher_dsmem_cluster",
]
