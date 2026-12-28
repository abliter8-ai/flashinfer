"""Bit-exact lossless BF12 dense + CSR outlier weight container and codec."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import operator
import sys
import threading
import weakref

import torch
from torch._subclasses.fake_tensor import is_fake
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

BF12_TILE_N = 16
BF12_CHUNK_K = 128
BF12_CHUNK_BYTES = 3072
BF12_MAX_K = 65535
BF12_LUT_SIZE = 16
BF12_OUTLIER_CODE = 15
MAX_SINGLE_LAUNCH_M = 128
BF12_MAX_WARPS_PER_CTA = 32
BF12_SMEM_BYTES_PER_WARP_M_TILE = 32 * 4 * 4
BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP = 17
BF12_MAX_STATIC_SMEM_BYTES = 49152
_PACK_CHUNK_TARGET_ELEMENTS = 4 * 1024 * 1024
_MAX_INT32 = (1 << 31) - 1
BF12_MAX_N = (_MAX_INT32 // BF12_TILE_N) * BF12_TILE_N


def _require_exact_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


VALID_SCHEDULES: tuple[tuple[int, int, int], ...] = (
    (24, 1, 2),
    (8, 1, 4),
    (3, 4, 2),
    (2, 4, 2),
    (1, 6, 1),
)


def select_schedule(max_rows: int) -> tuple[int, int, int]:
    """Return default ``(warps_per_n, n_groups, smem_m_tiles)`` for ``max_rows``."""
    raw_rows = _require_exact_int("max_rows", max_rows)
    if raw_rows <= 0:
        raise ValueError(f"max_rows must be positive, got {raw_rows}")
    rows = min(raw_rows, MAX_SINGLE_LAUNCH_M)
    if rows <= 16:
        return VALID_SCHEDULES[0]
    if rows <= 32:
        return VALID_SCHEDULES[1]
    if rows <= 64:
        return VALID_SCHEDULES[2]
    if rows <= 96:
        return VALID_SCHEDULES[3]
    return VALID_SCHEDULES[4]


def effective_schedule(
    max_rows: int,
    in_features: int,
    warps_per_n: int,
    n_groups: int,
    smem_m_tiles: int,
) -> tuple[int, int, int]:
    """Return the kernel-effective ``(warps_per_n, n_groups, smem_m_tiles)`` after clamping."""
    capped_rows = min(int(max_rows), MAX_SINGLE_LAUNCH_M)
    max_m_tiles = (capped_rows + 7) // 8
    chunks = int(in_features) // BF12_CHUNK_K
    eff_wpn = min(int(warps_per_n), chunks)
    eff_smt = 1 if eff_wpn == 1 else min(int(smem_m_tiles), max_m_tiles)
    return (eff_wpn, int(n_groups), eff_smt)


def schedule_smem_bytes(
    max_rows: int,
    in_features: int,
    warps_per_n: int,
    n_groups: int,
    smem_m_tiles: int,
) -> int:
    """Return shared-memory bytes required by ``BF12CSRGemvKernel``."""
    eff_wpn, eff_ng, eff_smt = effective_schedule(
        max_rows, in_features, warps_per_n, n_groups, smem_m_tiles
    )
    if eff_wpn <= 1:
        return 0
    partials_bytes = eff_ng * eff_wpn * eff_smt * BF12_SMEM_BYTES_PER_WARP_M_TILE
    row_ptr_bytes = (
        ((eff_ng * BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP * 4 + 15) // 16) * 16
        if stage1_reduction_groups(eff_wpn) > 1
        else 0
    )
    return partials_bytes + row_ptr_bytes


def stage1_reduction_groups(warps_per_n: int) -> int:
    """Return the Stage-1 warp group count for SMEM reduction over ``warps_per_n`` warps.

    Returns ``1`` for ``warps_per_n <= 4`` (single-stage, one-barrier reduction).
    For ``warps_per_n > 4``, selects ``G`` in ``[2, warps_per_n - 1]`` minimizing
    the two-stage critical-path SMEM add count ``ceil(W / G) + G - 2``, preferring
    exact divisors of ``W`` (no Stage-1 tail guard) and larger ``G`` (distinct
    Stage-2 owner warps across ``smem_m_tiles``).
    """
    w = int(warps_per_n)
    if w <= 4:
        return 1
    best_g = 2
    best_key = (w, 1, 0)
    for g in range(2, w):
        cost = ((w + g - 1) // g - 1) + (g - 1)
        key = (cost, 0 if w % g == 0 else 1, -g)
        if key < best_key:
            best_key = key
            best_g = g
    return best_g


def _pack_chunk_rows(n: int, k: int) -> int:
    """Return a ``BF12_TILE_N``-aligned row chunk size capping temporary packing RAM."""
    target_tiles = max(1, _PACK_CHUNK_TARGET_ELEMENTS // (int(k) * BF12_TILE_N))
    return min(int(n), target_tiles * BF12_TILE_N)


def _normalize_exp_lut(exp_lut: Sequence[int] | torch.Tensor) -> tuple[int, ...]:
    if isinstance(exp_lut, torch.Tensor):
        if exp_lut.ndim != 1 or exp_lut.numel() != BF12_LUT_SIZE:
            raise ValueError(
                f"exp_lut tensor must have shape ({BF12_LUT_SIZE},), got {tuple(exp_lut.shape)}"
            )
        if (
            exp_lut.dtype == torch.bool
            or exp_lut.is_floating_point()
            or exp_lut.is_complex()
        ):
            raise TypeError(
                f"exp_lut tensor must have an integer dtype, got {exp_lut.dtype}"
            )
        if exp_lut.device.type == "cuda":
            with torch.cuda.device(exp_lut.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "exp_lut CUDA tensor cannot be synchronized during CUDA "
                        "graph capture; pass a host sequence or CPU tensor"
                    )
                values = tuple(int(v) for v in exp_lut.detach().cpu().tolist())
        else:
            values = tuple(int(v) for v in exp_lut.detach().cpu().tolist())
    else:
        if isinstance(exp_lut, (str, bytes, bytearray)):
            raise TypeError(
                f"exp_lut must be a sequence of ints or integer tensor, got {type(exp_lut).__name__}"
            )
        raw_items = tuple(exp_lut)
        values = tuple(
            _require_exact_int(f"exp_lut[{idx}]", item)
            for idx, item in enumerate(raw_items)
        )
    if len(values) != BF12_LUT_SIZE:
        raise ValueError(f"exp_lut must have length {BF12_LUT_SIZE}, got {len(values)}")
    for idx, entry in enumerate(values):
        if not 0 <= entry <= 255:
            raise ValueError(f"exp_lut[{idx}] must be in [0, 255], got {entry}")
    if values[BF12_OUTLIER_CODE] != 0:
        raise ValueError(
            f"exp_lut[{BF12_OUTLIER_CODE}] must be 0 for zero/outlier slot decoding, "
            f"got {values[BF12_OUTLIER_CODE]}"
        )
    return values


def pack_exp_lut_u32(
    exp_lut: Sequence[int] | torch.Tensor,
) -> tuple[int, int, int, int]:
    """Pack a 16-byte exponent lookup table into four little-endian uint32 words."""
    values = _normalize_exp_lut(exp_lut)
    return (
        values[0] | (values[1] << 8) | (values[2] << 16) | (values[3] << 24),
        values[4] | (values[5] << 8) | (values[6] << 16) | (values[7] << 24),
        values[8] | (values[9] << 8) | (values[10] << 16) | (values[11] << 24),
        values[12] | (values[13] << 8) | (values[14] << 16) | (values[15] << 24),
    )


def validate_weight_geometry(out_features: int, in_features: int) -> tuple[int, int]:
    """Validate `(N, K)` constraints for BF12 + CSR storage and kernel execution."""
    n = _require_exact_int("out_features", out_features)
    k = _require_exact_int("in_features", in_features)
    if n <= 0 or n % BF12_TILE_N != 0 or n > BF12_MAX_N:
        raise ValueError(
            f"out_features (N) must be positive, divisible by {BF12_TILE_N}, "
            f"and <= {BF12_MAX_N}, got {n}"
        )
    if k <= 0 or k % BF12_CHUNK_K != 0 or k > BF12_MAX_K:
        raise ValueError(
            f"in_features (K) must be positive, divisible by {BF12_CHUNK_K}, "
            f"and <= {BF12_MAX_K}, got {k}"
        )
    return n, k


def _is_contiguous_symbolic(tensor: torch.Tensor) -> bool:
    shape = tensor.shape
    if any(statically_known_true(dim == 0) for dim in shape):
        return True
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(tensor.stride())):
        if statically_known_true(dim == 1):
            continue
        if statically_known_false((dim == 1) | (stride == expected)):
            return False
        expected = expected * dim
    return True


def _validate_weight_geometry_symbolic(
    out_features: int | torch.SymInt,
    in_features: int | torch.SymInt,
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    if not isinstance(out_features, torch.SymInt):
        out_features = _require_exact_int("out_features", out_features)
    if not isinstance(in_features, torch.SymInt):
        in_features = _require_exact_int("in_features", in_features)
    if (
        statically_known_true(out_features <= 0)
        or statically_known_false(out_features % BF12_TILE_N == 0)
        or statically_known_true(out_features > BF12_MAX_N)
    ):
        raise ValueError(
            f"out_features (N) must be positive, divisible by {BF12_TILE_N}, "
            f"and <= {BF12_MAX_N}, got {out_features}"
        )
    if (
        statically_known_true(in_features <= 0)
        or statically_known_false(in_features % BF12_CHUNK_K == 0)
        or statically_known_true(in_features > BF12_MAX_K)
    ):
        raise ValueError(
            f"in_features (K) must be positive, divisible by {BF12_CHUNK_K}, "
            f"and <= {BF12_MAX_K}, got {in_features}"
        )
    return out_features, in_features


def _validate_csr_contents(
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    n: int,
    k: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Validate CSR row pointers, column bounds/uniqueness, and zeroed dense slots."""
    cap_nnz = int(csr_col_val.numel())
    if int(csr_row_ptr[0].item()) != 0:
        raise ValueError(f"csr_row_ptr[0] must be 0, got {int(csr_row_ptr[0].item())}")
    nnz = int(csr_row_ptr[-1].item())
    if nnz < 0 or nnz > cap_nnz:
        raise ValueError(
            f"csr_row_ptr[-1] ({nnz}) must be in [0, csr_col_val length ({cap_nnz})]"
        )
    if nnz < cap_nnz and bool((csr_col_val[nnz:] != 0).any().item()):
        raise ValueError(
            f"csr_col_val trailing entries past csr_row_ptr[-1] ({nnz} < {cap_nnz}) "
            "must be zero-padded"
        )
    row_counts = csr_row_ptr[1:].to(torch.int64) - csr_row_ptr[:-1].to(torch.int64)
    if bool((row_counts < 0).any().item()):
        raise ValueError("csr_row_ptr must be non-decreasing")
    if nnz == 0:
        return None, None

    cv = csr_col_val[:nnz].to(torch.int64)
    out_cols = cv & 0xFFFF
    if bool((out_cols >= k).any().item()):
        raise ValueError(f"csr_col_val contains column index >= in_features ({k})")
    out_rows = torch.repeat_interleave(
        torch.arange(n, device=csr_row_ptr.device, dtype=torch.int64), row_counts
    )
    if nnz > 1:
        keys = out_rows * k + out_cols
        sorted_keys = torch.sort(keys).values
        if bool((sorted_keys[1:] == sorted_keys[:-1]).any().item()):
            raise ValueError(
                "csr_col_val contains duplicate column indices within a row"
            )

    tile = out_rows // BF12_TILE_N
    row_in_tile = out_rows % BF12_TILE_N
    half = row_in_tile // 8
    grp = row_in_tile % 8
    chunk = out_cols // BF12_CHUNK_K
    col_in_chunk = out_cols % BF12_CHUNK_K
    quad = col_in_chunk // 32
    lane = col_in_chunk % 32
    sm_off = half * 1024 + grp * 128 + quad * 32 + lane
    sm_vals = packed_dense[tile, chunk, sm_off]
    exp_off = 2048 + grp * 128 + quad * 32 + half * 16 + (lane // 2)
    exp_bytes = packed_dense[tile, chunk, exp_off]
    nibble_shift = (lane & 1) * 4
    code_vals = (exp_bytes >> nibble_shift) & 0x0F
    if bool(((code_vals != BF12_OUTLIER_CODE) | (sm_vals != 0)).any().item()):
        raise ValueError(
            "CSR outlier coordinates must correspond to zeroed dense outlier slots "
            "(code == 15, sm == 0)"
        )
    return out_rows, out_cols


_VALIDATED_CSR_LOCK = threading.Lock()
_VALIDATED_CSR_CACHE: dict[
    tuple[int, int, int],
    tuple[weakref.ref, weakref.ref, weakref.ref, tuple[object, ...]],
] = {}


def _csr_cache_fingerprint(
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    n: int,
    k: int,
) -> tuple[object, ...] | None:
    # Only cache CUDA tensors: CPU storage never launches the CUDA kernel and
    # can be mutated externally through NumPy views without changing _version.
    if (
        packed_dense.device.type != "cuda"
        or is_fake(packed_dense)
        or packed_dense.is_inference()
        or csr_row_ptr.is_inference()
        or csr_col_val.is_inference()
    ):
        return None
    return (
        packed_dense.device,
        int(packed_dense.untyped_storage().data_ptr()),
        int(packed_dense.data_ptr()),
        tuple(packed_dense.shape),
        int(packed_dense._version),
        int(csr_row_ptr.untyped_storage().data_ptr()),
        int(csr_row_ptr.data_ptr()),
        tuple(csr_row_ptr.shape),
        int(csr_row_ptr._version),
        int(csr_col_val.untyped_storage().data_ptr()),
        int(csr_col_val.data_ptr()),
        tuple(csr_col_val.shape),
        int(csr_col_val._version),
        int(n),
        int(k),
    )


_MISSING = object()


def _extract_cuda_stream_handle(
    cuda_stream: object,
    *,
    cuda_driver: object | None = None,
) -> int:
    """Strictly extract an integer CUDA stream handle without coercing floats or strings."""
    if isinstance(cuda_stream, bool):
        raise TypeError("cuda_stream must be a CUDA stream or handle, not bool")
    raw_attr = getattr(cuda_stream, "cuda_stream", _MISSING)
    if raw_attr is not _MISSING:
        if isinstance(raw_attr, bool):
            raise TypeError("cuda_stream handle must be an int, not bool")
        try:
            return operator.index(raw_attr)
        except TypeError as exc:
            raise TypeError(
                f"cuda_stream handle must be an int, got {type(raw_attr).__name__}"
            ) from exc
    if cuda_driver is not None:
        cu_stream_cls = getattr(cuda_driver, "CUstream", None)
        if cu_stream_cls is not None and isinstance(cuda_stream, cu_stream_cls):
            return int(cuda_stream)
    elif type(cuda_stream).__name__ == "CUstream":
        try:
            import cuda.bindings.driver as drv
        except ImportError:
            drv = None
        if drv is not None and isinstance(cuda_stream, drv.CUstream):
            return int(cuda_stream)
    try:
        return operator.index(cuda_stream)
    except TypeError as exc:
        raise TypeError(
            f"cuda_stream must be a CUDA stream or int handle, got {type(cuda_stream).__name__}"
        ) from exc


_PRIMARY_CTX_CACHE: dict[int, int] = {}
_PRIMARY_CTX_LOCK = threading.Lock()


def _get_primary_ctx_handle(drv: object, ordinal: int) -> int | None:
    """Return the retained primary CUcontext handle for ``ordinal`` once per ordinal.

    Each ordinal retains the device primary context at most once for the lifetime
    of the process (bounded per ordinal, never accumulating per call) so steady-state
    stream verification runs on a lock-free cached handle comparison.
    """
    real_drv = sys.modules.get("cuda.bindings.driver")
    if real_drv is None or drv is not real_drv:
        return None
    cached = _PRIMARY_CTX_CACHE.get(ordinal)
    if cached is not None:
        return cached
    with _PRIMARY_CTX_LOCK:
        cached = _PRIMARY_CTX_CACHE.get(ordinal)
        if cached is not None:
            return cached
        cu_dev_get = getattr(drv, "cuDeviceGet", None)
        cu_primary_retain = getattr(drv, "cuDevicePrimaryCtxRetain", None)
        if cu_dev_get is None or cu_primary_retain is None:
            return None
        err, cu_dev = cu_dev_get(ordinal)
        if err != drv.CUresult.CUDA_SUCCESS:
            return None
        err, primary_ctx = cu_primary_retain(cu_dev)
        if err != drv.CUresult.CUDA_SUCCESS:
            return None
        ctx_int = int(primary_ctx)
        if ctx_int == 0:
            return None
        _PRIMARY_CTX_CACHE[ordinal] = ctx_int
        return ctx_int


def _reject_mismatched_stream_context(
    stream_ctx_int: int,
    ordinal: int,
    cuda_stream: object,
    primary_ctx: int | None,
) -> None:
    """Fail closed without mutating caller CUDA context TLS."""
    if primary_ctx is None:
        raise ValueError(
            f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: "
            f"unable to verify primary CUDA context on cuda:{ordinal}"
        )
    with _PRIMARY_CTX_LOCK:
        for known_ordinal, known_ctx in _PRIMARY_CTX_CACHE.items():
            if known_ctx == stream_ctx_int and known_ordinal != ordinal:
                raise ValueError(
                    f"cuda_stream belongs to cuda:{known_ordinal}, expected cuda:{ordinal}"
                )
    raise ValueError(
        f"cuda_stream belongs to a foreign or non-primary CUDA context; "
        f"expected cuda:{ordinal} primary context"
    )


def _verify_caller_context(
    drv: object,
    ordinal: int,
    cuda_stream: object,
    primary_ctx: int,
    *,
    green_ctx: object | None = None,
) -> None:
    """Verify the calling thread's current context is compatible without mutating TLS."""
    if not hasattr(drv, "cuCtxGetCurrent"):
        raise RuntimeError(
            "cuda.bindings.driver.cuCtxGetCurrent is required to verify "
            "CUDA stream context ownership"
        )
    success = drv.CUresult.CUDA_SUCCESS
    cur_err, cur_ctx = drv.cuCtxGetCurrent()
    if cur_err != success:
        raise ValueError(
            f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: {cur_err}"
        )
    cur_int = 0 if cur_ctx is None else int(cur_ctx)
    if cur_int == 0 or cur_int == primary_ctx:
        return
    if green_ctx is not None and int(green_ctx) != 0:
        cu_ctx_from_green = getattr(drv, "cuCtxFromGreenCtx", None)
        if cu_ctx_from_green is not None:
            try:
                err_g, ctx_g = cu_ctx_from_green(green_ctx)
            except (AttributeError, RuntimeError):
                err_g, ctx_g = None, None
            if err_g == success and ctx_g is not None and int(ctx_g) == cur_int:
                return
    cu_ctx_get_dev = getattr(drv, "cuCtxGetDevice", None)
    if cu_ctx_get_dev is not None:
        dev_err, cur_dev = cu_ctx_get_dev()
        if dev_err == success:
            cur_ord = int(cur_dev)
            if cur_ord != ordinal and 0 <= cur_ord <= 127:
                cur_primary = _get_primary_ctx_handle(drv, cur_ord)
                if cur_primary is not None and cur_int == cur_primary:
                    return
    _reject_mismatched_stream_context(cur_int, ordinal, cuda_stream, primary_ctx)


def _verify_default_stream_context(
    drv: object,
    ordinal: int,
    cuda_stream: object,
) -> None:
    """Verify the calling thread's current context for default stream 0 non-mutatingly."""
    primary_ctx = _get_primary_ctx_handle(drv, ordinal)
    if primary_ctx is None:
        raise ValueError(
            f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: "
            f"unable to verify primary CUDA context on cuda:{ordinal}"
        )
    _verify_caller_context(drv, ordinal, cuda_stream, primary_ctx)


def _verify_stream_ownership(
    drv: object,
    cu_stream: object,
    ordinal: int,
    cuda_stream: object,
) -> None:
    """Verify ``cu_stream`` belongs to ``ordinal``'s primary or green context.

    Uses strictly non-mutating, capture-safe CUDA 12.0+ driver queries and never
    pushes or pops CUDA contexts on the calling thread.
    """
    success = drv.CUresult.CUDA_SUCCESS
    not_supported = getattr(drv.CUresult, "CUDA_ERROR_NOT_SUPPORTED", None)
    primary_ctx = _get_primary_ctx_handle(drv, ordinal)
    if primary_ctx is None:
        raise ValueError(
            f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: "
            f"unable to verify primary CUDA context on cuda:{ordinal}"
        )

    # Preferred non-mutating CUDA 12.5+ / 13.x path: cuStreamGetCtx_v2 returns
    # the owning device's primary context in ctx_v2 for green-context streams
    # (and the regular context for normal streams) without touching thread TLS.
    cu_stream_get_ctx_v2 = getattr(drv, "cuStreamGetCtx_v2", None)
    if cu_stream_get_ctx_v2 is not None:
        try:
            err_v2, ctx_v2, green_ctx = cu_stream_get_ctx_v2(cu_stream)
        except (AttributeError, RuntimeError):
            err_v2, ctx_v2, green_ctx = None, None, None
        if err_v2 == success:
            if ctx_v2 is None or int(ctx_v2) == 0:
                raise ValueError(
                    f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: {err_v2}"
                )
            ctx_v2_int = int(ctx_v2)
            if ctx_v2_int == primary_ctx:
                _verify_caller_context(
                    drv, ordinal, cuda_stream, primary_ctx, green_ctx=green_ctx
                )
                return
            _reject_mismatched_stream_context(
                ctx_v2_int, ordinal, cuda_stream, primary_ctx
            )
        if err_v2 is not None and (not_supported is None or err_v2 != not_supported):
            raise ValueError(
                f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: {err_v2}"
            )

    # CUDA 12.0-12.4 fallback via cuStreamGetCtx.
    if not hasattr(drv, "cuStreamGetCtx"):
        raise RuntimeError(
            "cuda.bindings.driver.cuStreamGetCtx is required to verify "
            "non-default CUDA stream device ownership"
        )
    err, stream_ctx = drv.cuStreamGetCtx(cu_stream)
    if err == success:
        if stream_ctx is None or int(stream_ctx) == 0:
            raise ValueError(
                f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: {err}"
            )
        stream_ctx_int = int(stream_ctx)
        if stream_ctx_int == primary_ctx:
            _verify_caller_context(drv, ordinal, cuda_stream, primary_ctx)
            return
        _reject_mismatched_stream_context(
            stream_ctx_int, ordinal, cuda_stream, primary_ctx
        )

    # CUDA 12.4 green-context fallback when cuStreamGetCtx_v2 is unavailable:
    # verify non-mutatingly only when the green context is already current on
    # the calling thread; never push a green context across threads.
    if not_supported is not None and err == not_supported:
        cu_stream_get_green_ctx = getattr(drv, "cuStreamGetGreenCtx", None)
        cu_ctx_from_green = getattr(drv, "cuCtxFromGreenCtx", None)
        if cu_stream_get_green_ctx is not None and cu_ctx_from_green is not None:
            try:
                err_gc, green_ctx = cu_stream_get_green_ctx(cu_stream)
            except (AttributeError, RuntimeError):
                err_gc, green_ctx = None, None
            if err_gc == success and green_ctx is not None and int(green_ctx) != 0:
                try:
                    err_g, ctx_g = cu_ctx_from_green(green_ctx)
                except (AttributeError, RuntimeError):
                    err_g, ctx_g = None, None
                if err_g == success and ctx_g is not None and int(ctx_g) != 0:
                    if hasattr(drv, "cuCtxGetCurrent") and hasattr(
                        drv, "cuCtxGetDevice"
                    ):
                        cur_err, cur_ctx = drv.cuCtxGetCurrent()
                        if (
                            cur_err == success
                            and cur_ctx is not None
                            and int(cur_ctx) == int(ctx_g)
                        ):
                            dev_err, cu_dev = drv.cuCtxGetDevice()
                            if dev_err != success:
                                raise ValueError(
                                    f"invalid or unverifiable cuda_stream handle "
                                    f"{cuda_stream!r}: {dev_err}"
                                )
                            if int(cu_dev) != ordinal:
                                raise ValueError(
                                    f"cuda_stream belongs to cuda:{int(cu_dev)}, "
                                    f"expected cuda:{ordinal}"
                                )
                            return
                    raise ValueError(
                        f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: "
                        "cannot verify non-current green context without cuStreamGetCtx_v2"
                    )
    raise ValueError(
        f"invalid or unverifiable cuda_stream handle {cuda_stream!r}: {err}"
    )


def _normalize_and_validate_cuda_stream(
    cuda_stream: object,
    ordinal: int,
    *,
    cuda_driver: object | None = None,
) -> int:
    """Validate ``cuda_stream`` handle type, reserved values, and device ownership."""
    if isinstance(cuda_stream, bool):
        raise TypeError("cuda_stream must be a CUDA stream or handle, not bool")
    if isinstance(cuda_stream, torch.cuda.Stream):
        stream_dev = cuda_stream.device
        if stream_dev.type != "cuda" or stream_dev.index != ordinal:
            raise ValueError(
                f"cuda_stream device {stream_dev} differs from target device cuda:{ordinal}"
            )
    else:
        stream_dev_attr = getattr(cuda_stream, "device", None)
        if stream_dev_attr is not None:
            stream_dev = torch.device(stream_dev_attr)
            if stream_dev.type != "cuda" or (
                stream_dev.index is not None and stream_dev.index != ordinal
            ):
                raise ValueError(
                    f"cuda_stream device {stream_dev} differs from target device cuda:{ordinal}"
                )
    raw_int = _extract_cuda_stream_handle(cuda_stream, cuda_driver=cuda_driver)
    if raw_int < 0:
        raise ValueError(f"invalid cuda_stream handle: {cuda_stream!r}")
    if raw_int in (1, 2):
        raise ValueError(
            "special CUDA stream handles 1 and 2 are not supported; "
            "pass None, 0, or a concrete CUDA stream"
        )
    if torch.cuda.is_initialized():
        drv = cuda_driver
        if drv is None:
            try:
                import cuda.bindings.driver as drv
            except ImportError as exc:
                raise RuntimeError(
                    "cuda.bindings.driver is required to verify "
                    "CUDA stream device ownership"
                ) from exc
        if raw_int == 0:
            _verify_default_stream_context(drv, ordinal, cuda_stream)
        else:
            _verify_stream_ownership(drv, drv.CUstream(raw_int), ordinal, cuda_stream)
    return raw_int


def _parse_cuda_device_string_ordinal(
    device: str, *, name: str = "device"
) -> int | None:
    """Parse ``"cuda"`` or ``"cuda:<canonical_decimal>"`` without int8_t truncation."""
    if device == "cuda":
        return None
    if not device.startswith("cuda:"):
        raise ValueError(f"{name} must be a CUDA device, got {device!r}")
    suffix = device[5:]
    if (
        not suffix
        or not suffix.isascii()
        or not suffix.isdigit()
        or (len(suffix) > 1 and suffix.startswith("0"))
    ):
        raise ValueError(f"invalid CUDA device string: {device!r}")
    ordinal = int(suffix, 10)
    if ordinal > 127:
        raise ValueError(
            f"{name} must be a valid CUDA ordinal in [0, 127], got {ordinal}"
        )
    return ordinal


def _stream_context_from_int(device: torch.device, raw_int: int):
    if device.type != "cuda":
        return nullcontext()
    if raw_int == 0:
        return torch.cuda.stream(torch.cuda.default_stream(device))
    return torch.cuda.stream(torch.cuda.ExternalStream(raw_int, device=device))


def _resolve_validated_stream_int(
    device: torch.device,
    cuda_stream: object | None,
    *,
    cuda_driver: object | None = None,
) -> int:
    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
    if cuda_stream is None:
        if not torch.cuda.is_initialized():
            return 0
        return _normalize_and_validate_cuda_stream(
            torch.cuda.current_stream(device), ordinal, cuda_driver=cuda_driver
        )
    return _normalize_and_validate_cuda_stream(
        cuda_stream, ordinal, cuda_driver=cuda_driver
    )


def _validation_stream_context(
    device: torch.device,
    cuda_stream: object | None,
):
    """Validate ``cuda_stream`` against ``device`` and return its PyTorch stream context."""
    if device.type != "cuda":
        return nullcontext()
    ordinal = torch.cuda.current_device() if device.index is None else int(device.index)
    if cuda_stream is None:
        if torch.cuda.is_initialized():
            _normalize_and_validate_cuda_stream(
                torch.cuda.current_stream(device), ordinal
            )
        return nullcontext()
    raw_int = _normalize_and_validate_cuda_stream(cuda_stream, ordinal)
    return _stream_context_from_int(device, raw_int)


def _evict_csr_validated(
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
) -> None:
    key = (id(packed_dense), id(csr_row_ptr), id(csr_col_val))
    with _VALIDATED_CSR_LOCK:
        _VALIDATED_CSR_CACHE.pop(key, None)


def _is_csr_cached_valid(
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    n: int,
    k: int,
) -> bool:
    fp = _csr_cache_fingerprint(packed_dense, csr_row_ptr, csr_col_val, n, k)
    if fp is None:
        return False
    key = (id(packed_dense), id(csr_row_ptr), id(csr_col_val))
    with _VALIDATED_CSR_LOCK:
        entry = _VALIDATED_CSR_CACHE.get(key)
    if entry is None:
        return False
    w_pd, w_rp, w_cv, cached_fp = entry
    return (
        w_pd() is packed_dense
        and w_rp() is csr_row_ptr
        and w_cv() is csr_col_val
        and cached_fp == fp
    )


def _record_validated_csr(
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    n: int,
    k: int,
) -> None:
    fp = _csr_cache_fingerprint(packed_dense, csr_row_ptr, csr_col_val, n, k)
    if fp is None:
        return
    key = (id(packed_dense), id(csr_row_ptr), id(csr_col_val))

    def _evict(_ref, k_evict=key):
        with _VALIDATED_CSR_LOCK:
            _VALIDATED_CSR_CACHE.pop(k_evict, None)

    entry = (
        weakref.ref(packed_dense, _evict),
        weakref.ref(csr_row_ptr, _evict),
        weakref.ref(csr_col_val, _evict),
        fp,
    )
    with _VALIDATED_CSR_LOCK:
        _VALIDATED_CSR_CACHE[key] = entry


def _ensure_csr_validated_raw(
    packed_dense: torch.Tensor,
    csr_row_ptr: torch.Tensor,
    csr_col_val: torch.Tensor,
    n: int,
    k: int,
    *,
    cuda_stream: object | None = None,
    _stream_int: int | None = None,
    _explicit_stream: bool = True,
) -> None:
    if packed_dense.device.type == "meta" or is_fake(packed_dense):
        return
    device = packed_dense.device
    if _is_csr_cached_valid(packed_dense, csr_row_ptr, csr_col_val, n, k):
        if device.type == "cuda" and _stream_int is None:
            _resolve_validated_stream_int(device, cuda_stream)
        return
    if _stream_int is not None:
        stream_ctx = (
            _stream_context_from_int(device, _stream_int)
            if _explicit_stream
            else nullcontext()
        )
    else:
        stream_ctx = _validation_stream_context(device, cuda_stream)
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with dev_ctx, stream_ctx:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "unvalidated or mutated BF12 + CSR weight cannot be synchronized "
                "during CUDA graph capture; validate weights before capture"
            )
        _validate_csr_contents(packed_dense, csr_row_ptr, csr_col_val, n, k)
    _record_validated_csr(packed_dense, csr_row_ptr, csr_col_val, n, k)


def _validate_weight_tensors(
    packed_dense: object,
    csr_row_ptr: object,
    csr_col_val: object,
    out_features: object,
    in_features: object,
) -> tuple[int | torch.SymInt, int | torch.SymInt]:
    if not isinstance(packed_dense, torch.Tensor):
        raise TypeError("packed_dense must be a torch.Tensor")
    if not isinstance(csr_row_ptr, torch.Tensor):
        raise TypeError("csr_row_ptr must be a torch.Tensor")
    if not isinstance(csr_col_val, torch.Tensor):
        raise TypeError("csr_col_val must be a torch.Tensor")

    symbolic_ok = packed_dense.device.type == "meta" or is_fake(packed_dense)
    if symbolic_ok and (
        isinstance(out_features, torch.SymInt) or isinstance(in_features, torch.SymInt)
    ):
        n, k = _validate_weight_geometry_symbolic(out_features, in_features)
    else:
        n, k = validate_weight_geometry(out_features, in_features)

    expected_packed_shape = (n // BF12_TILE_N, k // BF12_CHUNK_K, BF12_CHUNK_BYTES)
    if packed_dense.dtype != torch.uint8:
        raise ValueError(
            f"packed_dense must have dtype uint8, got {packed_dense.dtype}"
        )
    if packed_dense.ndim != 3 or any(
        statically_known_false(actual == expected)
        for actual, expected in zip(packed_dense.shape, expected_packed_shape)
    ):
        raise ValueError(
            f"packed_dense shape must be {expected_packed_shape}, "
            f"got {tuple(packed_dense.shape)}"
        )
    if not _is_contiguous_symbolic(packed_dense):
        raise ValueError("packed_dense must be contiguous")
    if packed_dense.is_neg():
        raise ValueError("packed_dense must not be a lazy negative view")

    if csr_row_ptr.dtype != torch.int32:
        raise ValueError(f"csr_row_ptr must have dtype int32, got {csr_row_ptr.dtype}")
    if csr_row_ptr.ndim != 1 or statically_known_false(csr_row_ptr.shape[0] == n + 1):
        raise ValueError(
            f"csr_row_ptr shape must be {(n + 1,)}, got {tuple(csr_row_ptr.shape)}"
        )
    if not _is_contiguous_symbolic(csr_row_ptr):
        raise ValueError("csr_row_ptr must be contiguous")
    if csr_row_ptr.is_neg():
        raise ValueError("csr_row_ptr must not be a lazy negative view")
    if csr_row_ptr.device != packed_dense.device:
        raise ValueError("csr_row_ptr must reside on the same device as packed_dense")

    if csr_col_val.dtype != torch.uint32:
        raise ValueError(f"csr_col_val must have dtype uint32, got {csr_col_val.dtype}")
    if csr_col_val.ndim != 1:
        raise ValueError(
            f"csr_col_val must be 1-D, got shape {tuple(csr_col_val.shape)}"
        )
    if not _is_contiguous_symbolic(csr_col_val):
        raise ValueError("csr_col_val must be contiguous")
    if csr_col_val.is_neg():
        raise ValueError("csr_col_val must not be a lazy negative view")
    if csr_col_val.device != packed_dense.device:
        raise ValueError("csr_col_val must reside on the same device as packed_dense")
    if statically_known_true(csr_col_val.shape[0] > _MAX_INT32):
        raise ValueError(
            f"csr_col_val length exceeds int32 row_ptr capacity: {csr_col_val.shape[0]}"
        )
    return n, k


@dataclass(frozen=True)
class BF12CSRWeight:
    """Lossless packed BF12 dense + CSR outlier representation of a BF16 weight.

    Layout of ``packed_dense`` (``uint8 [N // 16, K // 128, 3072]``) per
    ``16 x 128`` tile, arranged for three 256-bit ``ld.global.nc`` warp loads:

    - bytes ``[0, 1024)``: ``sm_lo`` (rows ``0..7`` sign+mantissa, 8 groups x 4 quads x 32 B)
    - bytes ``[1024, 2048)``: ``sm_hi`` (rows ``8..15`` sign+mantissa, 8 groups x 4 quads x 32 B)
    - bytes ``[2048, 3072)``: ``exp_lh`` (packed 4-bit exponent codes, 8 groups x 4 quads x (16 B lo | 16 B hi))

    CSR outlier arrays store elements whose BF16 exponent is not in ``exp_lut[:15]``
    (excluding ``+0.0``, which decodes directly from ``code == 15, sm == 0``):

    - ``csr_row_ptr``: ``int32 [N + 1]`` row offsets, with ``0 <= csr_row_ptr[-1] <= csr_col_val.numel()``
    - ``csr_col_val``: ``uint32 [cap_nnz]`` packed as ``(bf16_bits << 16) | col_idx`` in the active prefix ``[:csr_row_ptr[-1]]``; trailing padding ``[csr_row_ptr[-1]:]`` (used for cross-rank TP shape parity) must be all zero
    """

    packed_dense: torch.Tensor
    csr_row_ptr: torch.Tensor
    csr_col_val: torch.Tensor
    exp_lut: tuple[int, ...]
    out_features: int
    in_features: int

    def _validate_structure(self) -> tuple[int | torch.SymInt, int | torch.SymInt]:
        return _validate_weight_tensors(
            self.packed_dense,
            self.csr_row_ptr,
            self.csr_col_val,
            self.out_features,
            self.in_features,
        )

    def __post_init__(self) -> None:
        n, k = self._validate_structure()
        lut = _normalize_exp_lut(self.exp_lut)
        object.__setattr__(self, "out_features", n)
        object.__setattr__(self, "in_features", k)
        object.__setattr__(self, "exp_lut", lut)

    def validate_csr(self, *, cuda_stream: object | None = None) -> "BF12CSRWeight":
        """Validate weight structure, CSR metadata, and dense-slot zeroing.

        Cached validation tracks tensor version counters and assumes callers do
        not mutate weight storage through unversioned raw aliases (such as
        ``Tensor.set_()`` or external NumPy/DLPack views) without revalidating.
        """
        _evict_csr_validated(self.packed_dense, self.csr_row_ptr, self.csr_col_val)
        n, k = self._validate_structure()
        if self.device.type == "meta" or is_fake(self.packed_dense):
            return self
        stream_ctx = _validation_stream_context(self.device, cuda_stream)
        dev_ctx = (
            torch.cuda.device(self.device)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with dev_ctx, stream_ctx:
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "BF12CSRWeight CSR validation cannot synchronize during CUDA graph "
                    "capture; validate weights before capture"
                )
            _validate_csr_contents(
                self.packed_dense,
                self.csr_row_ptr,
                self.csr_col_val,
                n,
                k,
            )
        _record_validated_csr(
            self.packed_dense, self.csr_row_ptr, self.csr_col_val, n, k
        )
        return self

    def _ensure_validated_for_execution(
        self,
        *,
        cuda_stream: object | None = None,
        _stream_int: int | None = None,
        _explicit_stream: bool = True,
    ) -> None:
        n, k = self._validate_structure()
        _ensure_csr_validated_raw(
            self.packed_dense,
            self.csr_row_ptr,
            self.csr_col_val,
            n,
            k,
            cuda_stream=cuda_stream,
            _stream_int=_stream_int,
            _explicit_stream=_explicit_stream,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def device(self) -> torch.device:
        return self.packed_dense.device

    @property
    def nnz(self) -> int:
        """Allocated ``csr_col_val`` entry capacity (``>= csr_row_ptr[-1]`` when zero-padded)."""
        return int(self.csr_col_val.numel())

    @property
    def total_bytes(self) -> int:
        return (
            int(self.packed_dense.numel())
            + int(self.csr_row_ptr.numel()) * 4
            + int(self.csr_col_val.numel()) * 4
        )

    @property
    def lut_u32(self) -> tuple[int, int, int, int]:
        return pack_exp_lut_u32(self.exp_lut)

    def tensors(self) -> dict[str, torch.Tensor]:
        """Return plain tensor storage dictionary for external serializers."""
        return {
            "packed_dense": self.packed_dense,
            "csr_row_ptr": self.csr_row_ptr,
            "csr_col_val": self.csr_col_val,
        }

    def metadata(self) -> dict[str, object]:
        """Return JSON-serializable weight metadata."""
        return {
            "exp_lut": list(self.exp_lut),
            "out_features": self.out_features,
            "in_features": self.in_features,
        }

    @classmethod
    def from_tensors(
        cls,
        packed_dense: torch.Tensor,
        csr_row_ptr: torch.Tensor,
        csr_col_val: torch.Tensor,
        *,
        exp_lut: Sequence[int] | torch.Tensor,
        out_features: int | None = None,
        in_features: int | None = None,
        validate_csr: bool = True,
    ) -> "BF12CSRWeight":
        """Reconstruct a :class:`BF12CSRWeight` from raw tensors and exponent LUT."""
        if not isinstance(packed_dense, torch.Tensor):
            raise TypeError("packed_dense must be a torch.Tensor")
        if not isinstance(csr_row_ptr, torch.Tensor):
            raise TypeError("csr_row_ptr must be a torch.Tensor")
        if not isinstance(csr_col_val, torch.Tensor):
            raise TypeError("csr_col_val must be a torch.Tensor")
        if not isinstance(validate_csr, bool):
            raise TypeError("validate_csr must be a bool")
        if packed_dense.ndim != 3:
            raise ValueError(
                f"packed_dense must be 3-D, got shape {tuple(packed_dense.shape)}"
            )
        inferred_n = packed_dense.shape[0] * BF12_TILE_N
        inferred_k = packed_dense.shape[1] * BF12_CHUNK_K
        symbolic_ok = packed_dense.device.type == "meta" or is_fake(packed_dense)
        if out_features is None:
            resolved_n = inferred_n
        elif symbolic_ok and isinstance(out_features, torch.SymInt):
            resolved_n = out_features
        else:
            resolved_n = _require_exact_int("out_features", out_features)
        if in_features is None:
            resolved_k = inferred_k
        elif symbolic_ok and isinstance(in_features, torch.SymInt):
            resolved_k = in_features
        else:
            resolved_k = _require_exact_int("in_features", in_features)
        normalized_lut = _normalize_exp_lut(exp_lut)
        # Validate raw input structure before cloning inference tensors so lazy
        # negative views, broadcast views, and shape/dtype/device mismatches are
        # rejected without materializing or copying invalid storage.
        resolved_n, resolved_k = _validate_weight_tensors(
            packed_dense,
            csr_row_ptr,
            csr_col_val,
            resolved_n,
            resolved_k,
        )
        if not symbolic_ok:
            # Normalize inference tensors to ordinary version-tracked storage so
            # imported weights can hold capture-safe validation certificates while
            # remaining zero-copy for normal tensors.
            with torch.inference_mode(False), torch.no_grad():
                if packed_dense.is_inference():
                    packed_dense = packed_dense.clone()
                if csr_row_ptr.is_inference():
                    csr_row_ptr = csr_row_ptr.clone()
                if csr_col_val.is_inference():
                    csr_col_val = csr_col_val.clone()
        weight = cls(
            packed_dense=packed_dense,
            csr_row_ptr=csr_row_ptr,
            csr_col_val=csr_col_val,
            exp_lut=normalized_lut,
            out_features=resolved_n,
            in_features=resolved_k,
        )
        if validate_csr and not symbolic_ok:
            weight.validate_csr()
        return weight

    def to(self, device: torch.device | str) -> "BF12CSRWeight":
        """Return a copy with storage tensors placed on ``device``."""
        if isinstance(device, bool):
            raise TypeError(
                "device must be a torch.device, str, or int ordinal, not bool"
            )
        if isinstance(device, int):
            if device < 0 or device > 127:
                raise ValueError(
                    f"device must be a valid CUDA ordinal in [0, 127], got {device}"
                )
            if torch.cuda.is_available() and device >= torch.cuda.device_count():
                raise ValueError(
                    f"device ordinal {device} out of range for "
                    f"{torch.cuda.device_count()} CUDA device(s)"
                )
        elif isinstance(device, str) and (
            device == "cuda" or device.startswith("cuda:")
        ):
            parsed = _parse_cuda_device_string_ordinal(device, name="device")
            if (
                parsed is not None
                and torch.cuda.is_available()
                and parsed >= torch.cuda.device_count()
            ):
                raise ValueError(
                    f"device ordinal {parsed} out of range for "
                    f"{torch.cuda.device_count()} CUDA device(s)"
                )
        target = torch.device(device)
        was_valid = _is_csr_cached_valid(
            self.packed_dense,
            self.csr_row_ptr,
            self.csr_col_val,
            self.out_features,
            self.in_features,
        )
        source_was_cpu = self.device.type == "cpu"
        with torch.inference_mode(False), torch.no_grad():
            pd = self.packed_dense.to(target)
            rp = self.csr_row_ptr.to(target)
            cv = self.csr_col_val.to(target)
            if pd.device.type != "meta" and not is_fake(pd):
                if pd.is_inference():
                    pd = pd.clone()
                if rp.is_inference():
                    rp = rp.clone()
                if cv.is_inference():
                    cv = cv.clone()
            moved = BF12CSRWeight(
                packed_dense=pd,
                csr_row_ptr=rp,
                csr_col_val=cv,
                exp_lut=self.exp_lut,
                out_features=self.out_features,
                in_features=self.in_features,
            )
        # Revalidate rather than blindly propagating validation certificates from
        # CPU storage, where external unversioned aliases (such as NumPy views)
        # could have mutated the host buffer before transfer.
        if was_valid and not source_was_cpu:
            _record_validated_csr(
                moved.packed_dense,
                moved.csr_row_ptr,
                moved.csr_col_val,
                moved.out_features,
                moved.in_features,
            )
        return moved


@torch.no_grad()
def pack_bf12_csr_weight(weight: torch.Tensor) -> BF12CSRWeight:
    """Losslessly pack a contiguous ``[N, K]`` BF16 weight into BF12 + CSR format.

    Streams in ``BF12_TILE_N``-aligned row chunks so peak temporary storage stays
    bounded regardless of matrix size on both CPU and CUDA. Preserves every
    16-bit BF16 pattern bit-for-bit on round-trip through
    :func:`unpack_bf12_csr_weight`, including ``+0.0``, ``-0.0``, subnormals,
    normals, infinities, and NaN payloads.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError("weight must be a torch.Tensor")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"weight must have dtype bfloat16, got {weight.dtype}")
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D [N, K], got shape {tuple(weight.shape)}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")
    if weight.is_neg():
        raise ValueError("weight must not be a lazy negative view")

    n, k = validate_weight_geometry(weight.shape[0], weight.shape[1])
    device = weight.device
    chunk_rows = _pack_chunk_rows(n, k)
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()

    with torch.inference_mode(False), torch.no_grad(), dev_ctx:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "pack_bf12_csr_weight cannot synchronize during CUDA graph capture"
            )
        # Pass 1: accumulate exact exponent histogram over row chunks.
        # Code 15 with sm == 0 always decodes to +0.0 (exp_lut[15] == 0), so +0.0
        # never needs a LUT slot or a CSR entry. Non-+0.0 exponent-0 values
        # (-0.0 and subnormals) remain counted at exponent 0.
        counts = torch.zeros(256, dtype=torch.int64, device=device)
        pos_zero_count = torch.zeros((), dtype=torch.int64, device=device)
        for row_start in range(0, n, chunk_rows):
            row_end = min(row_start + chunk_rows, n)
            u16_chunk = weight[row_start:row_end].view(torch.uint16).to(torch.int32)
            pos_zero_count += (u16_chunk == 0).sum()
            u16_chunk.bitwise_right_shift_(7).bitwise_and_(0xFF)
            counts += torch.bincount(u16_chunk.reshape(-1), minlength=256)
            del u16_chunk

        counts[0] = counts[0] - pos_zero_count
        _, top_idx = torch.sort(counts, descending=True, stable=True)
        top15 = torch.sort(top_idx[:15]).values.to(torch.uint8)

        exact_nnz = int((counts.sum() - counts[top15.to(torch.int64)].sum()).item())
        if exact_nnz > _MAX_INT32:
            raise ValueError(
                f"outlier count {exact_nnz} exceeds int32 CSR row_ptr capacity"
            )

        lut = torch.zeros(BF12_LUT_SIZE, dtype=torch.uint8, device=device)
        lut[:15] = top15
        lut[BF12_OUTLIER_CODE] = 0

        inv = torch.full((256,), BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
        inv[top15.to(torch.int64)] = torch.arange(15, dtype=torch.uint8, device=device)

        # Pass 2: stream dense packing directly into pre-allocated packed_dense
        # and pre-allocated csr_col_val without retaining per-chunk CSR copies.
        nt = n // BF12_TILE_N
        kc = k // BF12_CHUNK_K
        packed_dense = torch.empty(
            (nt, kc, BF12_CHUNK_BYTES), dtype=torch.uint8, device=device
        )
        row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
        col_val = torch.empty((exact_nnz,), dtype=torch.uint32, device=device)
        outlier_code = torch.tensor(BF12_OUTLIER_CODE, dtype=torch.uint8, device=device)
        total_nnz = 0

        for row_start in range(0, n, chunk_rows):
            row_end = min(row_start + chunk_rows, n)
            chunk_n = row_end - row_start
            chunk_nt = chunk_n // BF12_TILE_N
            tile_start = row_start // BF12_TILE_N
            tile_end = row_end // BF12_TILE_N

            u16 = weight[row_start:row_end].view(torch.uint16).to(torch.int32)
            exps = (u16 >> 7) & 0xFF
            pos_zero = u16 == 0

            codes = inv[exps]
            del exps
            codes = torch.where(pos_zero, outlier_code, codes)
            is_outlier = (codes == BF12_OUTLIER_CODE) & (~pos_zero)
            del pos_zero

            sign = ((u16 >> 15) & 1).to(torch.uint8)
            mant = (u16 & 0x7F).to(torch.uint8)
            sm = torch.where(is_outlier, torch.zeros_like(mant), (sign << 7) | mant)
            del sign, mant

            sm_t = sm.view(chunk_nt, 2, 8, kc, 4, 32).permute(0, 3, 1, 2, 4, 5)
            packed_dense[tile_start:tile_end, :, :1024].view(
                chunk_nt, kc, 8, 4, 32
            ).copy_(sm_t[:, :, 0])
            packed_dense[tile_start:tile_end, :, 1024:2048].view(
                chunk_nt, kc, 8, 4, 32
            ).copy_(sm_t[:, :, 1])
            del sm, sm_t

            exp_packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
            del codes
            packed_dense[tile_start:tile_end, :, 2048:].view(
                chunk_nt, kc, 8, 4, 2, 16
            ).copy_(
                exp_packed.view(chunk_nt, 2, 8, kc, 4, 16).permute(0, 3, 2, 4, 1, 5)
            )
            del exp_packed

            out_rows, out_cols = torch.nonzero(is_outlier, as_tuple=True)
            del is_outlier
            chunk_nnz = int(out_rows.numel())
            if chunk_nnz > 0:
                out_vals = u16[out_rows, out_cols].to(torch.int64)
                col_val[total_nnz : total_nnz + chunk_nnz] = (
                    (out_vals << 16) | out_cols.to(torch.int64)
                ).to(torch.uint32)
                row_counts = torch.bincount(out_rows, minlength=chunk_n)
                row_ptr[row_start + 1 : row_end + 1] = (
                    torch.cumsum(row_counts, dim=0) + total_nnz
                ).to(torch.int32)
                total_nnz += chunk_nnz
                del out_vals, row_counts
            elif total_nnz > 0:
                row_ptr[row_start + 1 : row_end + 1].fill_(total_nnz)
            del u16, out_rows, out_cols

        exp_lut = tuple(int(v) for v in lut.cpu().tolist())

    packed = BF12CSRWeight(
        packed_dense=packed_dense,
        csr_row_ptr=row_ptr,
        csr_col_val=col_val,
        exp_lut=exp_lut,
        out_features=n,
        in_features=k,
    )
    _record_validated_csr(packed_dense, row_ptr, col_val, n, k)
    return packed


@torch.no_grad()
def unpack_bf12_csr_weight(weight: BF12CSRWeight) -> torch.Tensor:
    """Reconstruct the bit-exact ``[N, K]`` BF16 weight matrix from ``weight``."""
    if not isinstance(weight, BF12CSRWeight):
        raise TypeError("weight must be a BF12CSRWeight")

    n, k = weight._validate_structure()
    if weight.device.type == "meta" or is_fake(weight.packed_dense):
        return weight.packed_dense.new_empty((n, k), dtype=torch.bfloat16)

    nt = n // BF12_TILE_N
    kc = k // BF12_CHUNK_K
    device = weight.device
    dev_ctx = torch.cuda.device(device) if device.type == "cuda" else nullcontext()

    with dev_ctx:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "unpack_bf12_csr_weight cannot synchronize during CUDA graph capture"
            )
        out_rows, out_cols = _validate_csr_contents(
            weight.packed_dense,
            weight.csr_row_ptr,
            weight.csr_col_val,
            n,
            k,
        )

        sm_lo = weight.packed_dense[:, :, :1024].reshape(nt, kc, 1, 8, 4, 32)
        sm_hi = weight.packed_dense[:, :, 1024:2048].reshape(nt, kc, 1, 8, 4, 32)
        sm = (
            torch.cat([sm_lo, sm_hi], dim=2)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
            .reshape(n, k)
        )

        exp_lh = (
            weight.packed_dense[:, :, 2048:]
            .reshape(nt, kc, 8, 4, 2, 16)
            .permute(0, 4, 2, 1, 3, 5)
            .contiguous()
            .reshape(n, k // 2)
        )

        codes = torch.empty((n, k), dtype=torch.uint8, device=device)
        codes[:, 0::2] = exp_lh & 0x0F
        codes[:, 1::2] = (exp_lh >> 4) & 0x0F

        lut_tensor = torch.tensor(weight.exp_lut, dtype=torch.uint8, device=device)
        exps = lut_tensor[codes.to(torch.int64)].to(torch.int32)
        sm_i = sm.to(torch.int32)
        u16 = (((sm_i & 0x80) << 8) | (exps << 7) | (sm_i & 0x7F)).to(torch.uint16)

        if out_rows is not None and out_cols is not None:
            cv = weight.csr_col_val[: out_rows.numel()].to(torch.int64)
            out_vals = ((cv >> 16) & 0xFFFF).to(torch.uint16)
            u16.view(torch.int16)[out_rows, out_cols] = out_vals.view(torch.int16)

        return u16.view(torch.bfloat16)


__all__ = [
    "BF12CSRWeight",
    "BF12_CHUNK_BYTES",
    "BF12_CHUNK_K",
    "BF12_LUT_SIZE",
    "BF12_MAX_K",
    "BF12_MAX_N",
    "BF12_MAX_STATIC_SMEM_BYTES",
    "BF12_MAX_WARPS_PER_CTA",
    "BF12_OUTLIER_CODE",
    "BF12_ROW_PTR_SMEM_SLOTS_PER_GROUP",
    "BF12_SMEM_BYTES_PER_WARP_M_TILE",
    "BF12_TILE_N",
    "effective_schedule",
    "pack_bf12_csr_weight",
    "pack_exp_lut_u32",
    "schedule_smem_bytes",
    "stage1_reduction_groups",
    "unpack_bf12_csr_weight",
    "validate_weight_geometry",
]
