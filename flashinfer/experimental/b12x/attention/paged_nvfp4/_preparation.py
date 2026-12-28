# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared lifecycle for SM120 standalone paged NVFP4 FP8-MMA prefill."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32
from cutlass.cute.runtime import from_dlpack, make_fake_tensor

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import _PREPARATION_CACHE, program_cache
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._prefill_kernel import (
    MSA_TOPK,
    REL_RANK,
    msa_max_union_blocks,
    prefill_grid_geometry,
)
from ._tuning import (
    _MAX_INT32,
    TUNING,
    PagedNVFP4Config,
    PagedNVFP4Query,
    validate_config,
    validate_query,
)

_PREFILL_ID = "attention.paged_nvfp4.prefill"
_MERGE_ID = "attention.paged_nvfp4.split_merge"
_MSA_UNION_ID = "attention.paged_nvfp4.msa_union"
_COMPILE_VERSION = 13
_MAX_CUDA_DEVICE_INDEX = 127
_FP32_MAX = float(torch.finfo(torch.float32).max)

_MSA_UNION_OPERANDS = (
    ("q2k_indices", 3, cutlass.Int32, 4),
    ("page_table", 2, cutlass.Int32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("msa_union_blocks", 4, cutlass.Int32, 4),
    ("msa_union_masks", 4, cutlass.Int32, 4),
    ("msa_union_counts", 3, cutlass.Int32, 4),
)

_MERGE_OPERANDS = (
    ("split_o", 3, cutlass.BFloat16, 16),
    ("split_lse", 2, cutlass.Float32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("output", 3, cutlass.BFloat16, 16),
)

_PREFILL_OPERANDS = (
    ("q", 3, cutlass.BFloat16, 16),
    ("k_cache", 4, cutlass.Uint8, 16),
    ("k_scales", 4, cutlass.Uint8, 8),
    ("v_cache", 4, cutlass.Uint8, 16),
    ("v_scales", 4, cutlass.Uint8, 8),
    ("page_table", 2, cutlass.Int32, 4),
    ("cache_seqlens", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("output", 3, cutlass.BFloat16, 16),
    ("sinks", "sinks", cutlass.Float32, 4),
    ("relative_bias_factors", 3, cutlass.BFloat16, 4),
    ("relative_bias_projection", 2, cutlass.BFloat16, 4),
)


def _operand_rank(rank, query: PagedNVFP4Query) -> int:
    if rank == "sinks":
        return 2 if query.sink_layout == "row" else 1
    return rank


def _fake_operand(dtype, rank: int, align: int):
    shape = tuple(cute.sym_int(32) for _ in range(rank))
    strides = tuple(1 if i == rank - 1 else cute.sym_int(64) for i in range(rank))
    return make_fake_tensor(dtype, shape, strides, assumed_align=align)


def _kernel_operand(tensor: torch.Tensor, dtype, align: int):
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"paged_nvfp4 operands require unit inner stride, got {tensor.stride()}"
        )
    converted = from_dlpack(tensor, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def _pack_operands(spec, tensors: dict[str, torch.Tensor]) -> list:
    return [_kernel_operand(tensors[name], dt, align) for name, _, dt, align in spec]


def _parse_cuda_device(device) -> torch.device:
    if isinstance(device, bool):
        raise TypeError("paged_nvfp4 device must be a CUDA torch.device")
    if isinstance(device, int):
        if device < 0 or device > _MAX_CUDA_DEVICE_INDEX:
            raise ValueError(
                f"paged_nvfp4 CUDA device index {device} is out of range "
                f"(must be in [0, {_MAX_CUDA_DEVICE_INDEX}])"
            )
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            return torch.device("cuda")
        if device.startswith("cuda:"):
            raw_idx = device[5:]
            if (
                not raw_idx
                or not raw_idx.isascii()
                or not raw_idx.isdigit()
                or (len(raw_idx) > 1 and raw_idx[0] == "0")
            ):
                raise ValueError("paged_nvfp4 requires a valid CUDA device")
            ordinal = int(raw_idx)
            if ordinal > _MAX_CUDA_DEVICE_INDEX:
                raise ValueError(
                    f"paged_nvfp4 CUDA device index {ordinal} is out of range "
                    f"(must be in [0, {_MAX_CUDA_DEVICE_INDEX}])"
                )
            return torch.device("cuda", ordinal)
        try:
            resolved = torch.device(device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("paged_nvfp4 requires a valid CUDA device") from exc
        if resolved.type != "cuda":
            raise ValueError("paged_nvfp4 requires CUDA")
        return resolved
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError("paged_nvfp4 requires CUDA")
        if device.index is not None and (
            device.index < 0 or device.index > _MAX_CUDA_DEVICE_INDEX
        ):
            raise ValueError(
                f"paged_nvfp4 CUDA device index {device.index} is out of range "
                f"(must be in [0, {_MAX_CUDA_DEVICE_INDEX}])"
            )
        return device
    raise TypeError("paged_nvfp4 device must be a CUDA torch.device")


def _resolve_cuda_ordinal(ordinal) -> int:
    if type(ordinal) is not int or ordinal < 0 or ordinal > _MAX_CUDA_DEVICE_INDEX:
        raise ValueError(
            f"CUDA device ordinal must be an integer in [0, {_MAX_CUDA_DEVICE_INDEX}], "
            f"got {ordinal!r}"
        )
    if torch.cuda.is_available() and ordinal >= torch.cuda.device_count():
        raise ValueError(
            f"CUDA device ordinal {ordinal} is out of range for "
            f"{torch.cuda.device_count()} available device(s)"
        )
    return ordinal


_FUNCTORCH = getattr(torch._C, "_functorch", None)
_IS_FUNCTORCH_WRAPPED = (
    getattr(_FUNCTORCH, "is_functorch_wrapped_tensor", None)
    if _FUNCTORCH is not None
    else None
)


def _require_eligible_tensor(name: str, tensor: object) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.is_nested or tensor.layout != torch.strided:
        raise ValueError(f"{name} must be a strided non-nested tensor")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not be a lazy negated or conjugated view")
    if tensor.requires_grad:
        raise ValueError(f"{name} must not require grad")
    if torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
        raise ValueError(f"{name} must not be a forward-mode AD dual tensor")
    if _IS_FUNCTORCH_WRAPPED is not None and _IS_FUNCTORCH_WRAPPED(tensor):
        raise ValueError(f"{name} must not be a functorch-wrapped tensor")
    return tensor


def _validate_storage_bounds(name: str, tensor: torch.Tensor) -> None:
    for d, stride in enumerate(tensor.stride()):
        if int(stride) < 0:
            raise ValueError(f"{name} must not have negative stride on dim {d}")
    if tensor.numel() == 0:
        return
    max_elem_offset = sum(
        (int(size) - 1) * int(stride)
        for size, stride in zip(tensor.shape, tensor.stride())
        if int(size) > 1
    )
    required_bytes = (int(tensor.storage_offset()) + max_elem_offset + 1) * int(
        tensor.element_size()
    )
    if required_bytes > int(tensor.untyped_storage().nbytes()):
        raise ValueError(f"{name} exceeds its backing storage")


def _exists_mod_in_range(a: int, m: int, n: int, lo: int, hi: int) -> bool:
    """Iterative O(log m) check: exists integer x in [0, n] with lo <= (a * x) % m <= hi."""
    while True:
        if lo <= 0:
            return True
        if n <= 0:
            return False
        a %= m
        if a == 0:
            return False
        g = math.gcd(a, m)
        if ((lo + g - 1) // g) * g > hi:
            return False
        if n >= (m // g) - 1:
            return True
        if 2 * a > m:
            a = m - a
            lo, hi = m - hi, m - lo
        x_first = (lo + a - 1) // a
        if x_first * a <= hi:
            return x_first <= n
        y_max = (a * n - lo) // m
        if y_max <= 0:
            return False
        if m * y_max + hi > a * n:
            x_lo = (m * y_max + lo + a - 1) // a
            if x_lo <= n and x_lo * a <= m * y_max + hi:
                return True
            y_max -= 1
            if y_max <= 0:
                return False
        a, m, n, lo, hi = (-m) % a, a, y_max, lo % a, hi % a


def _arithmetic_intervals_overlap(
    a_start: int,
    a_len: int,
    a_step: int,
    a_count: int,
    b_start: int,
    b_len: int,
    b_step: int,
    b_count: int,
) -> bool:
    """Exact O(log(step)) overlap check for two arithmetic progressions of byte intervals."""
    if a_count <= 0 or b_count <= 0 or a_len <= 0 or b_len <= 0:
        return False
    a_hi_all = a_start + (a_count - 1) * a_step + a_len
    b_hi_all = b_start + (b_count - 1) * b_step + b_len
    if a_hi_all <= b_start or b_hi_all <= a_start:
        return False
    i_lo = max(0, (b_start - a_start - a_len) // a_step + 1)
    i_hi = min(a_count - 1, (b_hi_all - 1 - a_start) // a_step)
    if i_lo > i_hi:
        return False

    def _hit(i: int) -> bool:
        lo = a_start + i * a_step
        hi = lo + a_len
        j_min = max(0, (lo - b_start - b_len) // b_step + 1)
        j_max = min(b_count - 1, (hi - 1 - b_start) // b_step)
        return j_min <= j_max

    if _hit(i_lo) or _hit(i_hi):
        return True
    i_int_hi = min(i_hi, (b_start + b_count * b_step - a_len - a_start) // a_step)
    if i_int_hi < i_hi and _hit(i_int_hi + 1):
        return True
    if i_lo > i_int_hi:
        return False
    w = a_len + b_len - 2
    n = i_int_hi - i_lo
    base = (a_start + i_lo * a_step + a_len - 1 - b_start) % b_step
    if base <= w:
        return True
    lo = b_step - base
    hi = b_step + w - base
    return _exists_mod_in_range(a_step, b_step, n, lo, hi)


def _linear_range_feasible(
    terms: tuple[tuple[int, int], ...], lo: int, hi: int
) -> bool:
    """Return True if exists 0 <= x_i <= u_i with lo <= sum(c_i * x_i) <= hi (c_i > 0).

    Exact for 0, 1, and 2 distinct strides, and for higher-rank inputs below the
    65,536-branch search cutoff; falls back conservatively to True above that
    cutoff so unsafe overlap is never missed.
    """
    if lo > hi:
        return False
    merged: dict[int, int] = {}
    for c, u in terms:
        if u > 0 and c > 0:
            merged[c] = merged.get(c, 0) + u
    norm = tuple(sorted(merged.items(), reverse=True))
    total = sum(c * u for c, u in norm)
    if hi < 0 or lo > total:
        return False
    if lo <= 0 <= hi or lo <= total <= hi:
        return True
    if not norm:
        return False
    g = math.gcd(*(c for c, _ in norm))
    if ((lo + g - 1) // g) * g > hi:
        return False
    if len(norm) == 1:
        c, u = norm[0]
        x = (lo + c - 1) // c
        return 0 <= x <= u and x * c <= hi
    if len(norm) == 2:
        (c0, u0), (c1, u1) = norm
        return _arithmetic_intervals_overlap(
            0, 1, c0, u0 + 1, lo - u1 * c1, hi - lo + 1, c1, u1 + 1
        )
    best_idx = -1
    best_range: tuple[int, int] | None = None
    best_span: int | None = None
    for idx, (c, u) in enumerate(norm):
        rest_total = total - c * u
        x_lo = max(0, (lo - rest_total + c - 1) // c)
        x_hi = min(u, hi // c)
        if x_lo > x_hi:
            return False
        span = x_hi - x_lo + 1
        if best_span is None or span < best_span:
            best_span = span
            best_idx = idx
            best_range = (x_lo, x_hi)
    assert best_range is not None
    c_b, _ = norm[best_idx]
    rest = norm[:best_idx] + norm[best_idx + 1 :]
    x_lo, x_hi = best_range
    if x_hi - x_lo + 1 > 65536:
        return True
    for x in range(x_lo, x_hi + 1):
        if _linear_range_feasible(rest, lo - x * c_b, hi - x * c_b):
            return True
    return False


def _two_dim_blocks_overlap(
    n0: int, s0: int, n1: int, s1: int, block_width: int
) -> bool:
    """Return True iff distinct (i0, i1) in [0, n0) x [0, n1) collide modulo block_width."""
    if s0 < block_width or s1 < block_width:
        return True
    g = math.gcd(s0, s1)
    if g >= block_width:
        return (s1 // g) < n0 and (s0 // g) < n1
    return _arithmetic_intervals_overlap(
        s0, block_width, s0, n0 - 1, 0, block_width, s1, n1
    )


def _require_internal_non_overlap(name: str, tensor: torch.Tensor) -> None:
    if tensor.numel() <= 1:
        return
    active: list[tuple[int, int]] = []
    for d, (size, stride) in enumerate(zip(tensor.shape, tensor.stride())):
        s = int(size)
        st = int(stride)
        if s > 1:
            if st == 0:
                raise ValueError(
                    f"mutable tensor {name} must not have zero stride on dim {d}"
                )
            active.append((st, s))
    active.sort(key=lambda item: item[0])
    # Fast path: strictly nested strides guarantee non-overlap in O(ndim).
    running_max = 0
    first_conflict = -1
    for idx, (st, s) in enumerate(active):
        if st <= running_max:
            first_conflict = idx
            break
        running_max += (s - 1) * st
    if first_conflict == -1:
        return

    # Collapse any contiguous inner prefix (unit-stride block) before checking outer dims.
    block_width = 1
    outer_start = 0
    for idx, (st, s) in enumerate(active):
        if st == block_width:
            block_width *= s
            outer_start = idx + 1
        else:
            break
    outer = active[outer_start:]
    if len(outer) == 2:
        (s0, n0), (s1, n1) = outer
        if not _two_dim_blocks_overlap(n0, s0, n1, s1, block_width):
            return
    elif len(outer) >= 3:
        total_blocks = 1
        for _, n in outer:
            total_blocks *= n
        if total_blocks <= 65536:
            starts = [0]
            for st, n in outer:
                starts = [base + i * st for base in starts for i in range(n)]
            starts.sort()
            if all(
                starts[i + 1] - starts[i] >= block_width for i in range(len(starts) - 1)
            ):
                return
    raise ValueError(f"mutable tensor {name} has self-overlapping memory layout")


def _validate_softmax_scale(softmax_scale: object, default_scale: float) -> float:
    if softmax_scale is None:
        return default_scale
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, (int, float)):
        raise TypeError("softmax_scale must be a finite real number or None")
    try:
        value = float(softmax_scale)
    except OverflowError as exc:
        raise ValueError("softmax_scale overflows float32") from exc
    if not math.isfinite(value) or abs(value) > _FP32_MAX:
        raise ValueError(
            f"softmax_scale must be finite and representable in float32, got {softmax_scale!r}"
        )
    return value


def _extract_byte_layout(
    tensor: torch.Tensor,
) -> tuple[int, tuple[tuple[int, int], ...], int]:
    """Return ``(start_ptr, outer_dims_desc, block_bytes)`` with contiguous inner dims collapsed."""
    elem = int(tensor.element_size())
    active = sorted(
        (
            (int(stride) * elem, int(size))
            for size, stride in zip(tensor.shape, tensor.stride())
            if int(size) > 1 and int(stride) > 0
        ),
        key=lambda item: item[0],
    )
    block = elem
    outer_start = 0
    for idx, (st_b, sz) in enumerate(active):
        if st_b == block:
            block *= sz
            outer_start = idx + 1
        else:
            break
    outer_desc = tuple(reversed(active[outer_start:]))
    return int(tensor.data_ptr()), outer_desc, block


def _layout_span(outer_desc: tuple[tuple[int, int], ...], block: int) -> int:
    return sum((sz - 1) * st_b for st_b, sz in outer_desc) + block


def _cyclic_intervals_disjoint(
    a_start: int, a_len: int, b_start: int, b_len: int, period: int
) -> bool:
    if period <= 0 or a_len + b_len > period:
        return False
    delta = (b_start - a_start) % period
    return delta >= a_len and (period - delta) >= b_len


def _layouts_overlap(
    l_start: int,
    l_outer: tuple[tuple[int, int], ...],
    l_block: int,
    r_start: int,
    r_outer: tuple[tuple[int, int], ...],
    r_block: int,
) -> bool:
    l_span = _layout_span(l_outer, l_block)
    r_span = _layout_span(r_outer, r_block)
    if l_start + l_span <= r_start or r_start + r_span <= l_start:
        return False
    if not l_outer and not r_outer:
        return True

    # O(1) multi-scale cyclic disjointness across all outer stride suffix splits.
    # For any (i, j), every byte of left/right shifts by a multiple of
    # g = gcd(l_outer[:i] strides, r_outer[:j] strides) around its inner span.
    if l_outer and r_outer:
        for i in range(1, len(l_outer) + 1):
            l_inner = _layout_span(l_outer[i:], l_block)
            l_g = math.gcd(*(st_b for st_b, _ in l_outer[:i]))
            if l_g <= l_inner:
                continue
            for j in range(1, len(r_outer) + 1):
                r_inner = _layout_span(r_outer[j:], r_block)
                g = math.gcd(l_g, *(st_b for st_b, _ in r_outer[:j]))
                if g >= l_inner + r_inner and _cyclic_intervals_disjoint(
                    l_start, l_inner, r_start, r_inner, g
                ):
                    return False

    # Recursive O(1)-per-level peel whenever the outermost strides share a GCD
    # at least as large as both inner spans (handles arbitrary odd-head/interleaved arenas).
    if l_outer and r_outer:
        l_st, l_cnt = l_outer[0]
        r_st, r_cnt = r_outer[0]
        l_inner_span = _layout_span(l_outer[1:], l_block)
        r_inner_span = _layout_span(r_outer[1:], r_block)
        g = math.gcd(l_st, r_st)
        if l_inner_span <= g and r_inner_span <= g:
            if _cyclic_intervals_disjoint(
                l_start, l_inner_span, r_start, r_inner_span, g
            ):
                return False
            diff = r_start - l_start
            k_min = (-diff - r_inner_span) // g + 1
            k_max = (l_inner_span - 1 - diff) // g
            same_stride = l_st == r_st
            for k in range(k_min, k_max + 1):
                if same_stride and max(0, -k) > min(l_cnt - 1, r_cnt - 1 - k):
                    continue
                if _layouts_overlap(
                    l_start,
                    l_outer[1:],
                    l_block,
                    r_start + k * g,
                    r_outer[1:],
                    r_block,
                ):
                    if same_stride:
                        return True
                    break
            else:
                return False

        # O(1) bounded-diagonal slab check: compute the exact range [k_min, k_max] of
        # outer index differences k = j - i whose slabs can geometrically intersect.
        # If empty, disjoint; if bounded (<= 16 diagonals) and every diagonal k is
        # cyclically disjoint modulo gcd(|r_st - l_st|, inner strides), disjoint in O(1).
        d_st = r_st - l_st
        lo_d = 0 if d_st >= 0 else (l_cnt - 1) * d_st
        hi_d = (l_cnt - 1) * d_st if d_st >= 0 else 0
        diff_start = r_start - l_start
        k_min = max(
            -(l_cnt - 1),
            (-r_inner_span - diff_start - hi_d) // r_st + 1,
        )
        k_max = min(
            r_cnt - 1,
            (l_inner_span - 1 - diff_start - lo_d) // r_st,
        )
        if k_min > k_max:
            return False
        if k_max - k_min + 1 <= 16:
            inner_strides = [st_b for st_b, _ in l_outer[1:]] + [
                st_b for st_b, _ in r_outer[1:]
            ]
            if d_st != 0:
                inner_strides.append(abs(d_st))
            if inner_strides:
                g_diag = math.gcd(*inner_strides)
                if all(
                    _cyclic_intervals_disjoint(
                        l_start, l_block, r_start + k * r_st, r_block, g_diag
                    )
                    for k in range(k_min, k_max + 1)
                ):
                    return False

    # O(1) periodic checks when one side is contiguous and the other repeats cleanly.
    if not l_outer and r_outer:
        for idx in range(len(r_outer)):
            r_inner = _layout_span(r_outer[idx + 1 :], r_block)
            r_per = math.gcd(*(st_b for st_b, _ in r_outer[: idx + 1]))
            if r_per > r_inner and _cyclic_intervals_disjoint(
                l_start, l_block, r_start, r_inner, r_per
            ):
                return False
    if not r_outer and l_outer:
        for idx in range(len(l_outer)):
            l_inner = _layout_span(l_outer[idx + 1 :], l_block)
            l_per = math.gcd(*(st_b for st_b, _ in l_outer[: idx + 1]))
            if l_per > l_inner and _cyclic_intervals_disjoint(
                l_start, l_inner, r_start, r_block, l_per
            ):
                return False

    if len(l_outer) == 1 and len(r_outer) == 1:
        return _arithmetic_intervals_overlap(
            l_start,
            l_block,
            l_outer[0][0],
            l_outer[0][1],
            r_start,
            r_block,
            r_outer[0][0],
            r_outer[0][1],
        )
    if not l_outer and len(r_outer) == 1:
        return _arithmetic_intervals_overlap(
            l_start, l_block, 1, 1, r_start, r_block, r_outer[0][0], r_outer[0][1]
        )
    if not r_outer and len(l_outer) == 1:
        return _arithmetic_intervals_overlap(
            l_start, l_block, l_outer[0][0], l_outer[0][1], r_start, r_block, 1, 1
        )

    # Exact linear feasibility solver: merges identical strides across left/right
    # (reducing identical-stride 2-outer-dim pairs directly to O(log m) 2-term leaves)
    # and branches on the tightest feasible range for remaining multi-term layouts.
    shift = sum((cnt - 1) * st for st, cnt in r_outer)
    lo = (r_start - l_start - l_block + 1) + shift
    hi = (r_start - l_start + r_block - 1) + shift
    terms = tuple((st, cnt - 1) for st, cnt in l_outer) + tuple(
        (st, cnt - 1) for st, cnt in r_outer
    )
    return _linear_range_feasible(terms, lo, hi)


def _tensors_overlap(left: torch.Tensor, right: torch.Tensor) -> bool:
    if left.numel() == 0 or right.numel() == 0:
        return False
    if left.device != right.device:
        return False
    l_start, l_outer, l_block = _extract_byte_layout(left)
    r_start, r_outer, r_block = _extract_byte_layout(right)
    return _layouts_overlap(l_start, l_outer, l_block, r_start, r_outer, r_block)


def _bump_version(tensor: torch.Tensor | None) -> None:
    if tensor is not None and not tensor.is_inference():
        torch.autograd.graph.increment_version(tensor)


def _check_aliasing(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    layout_cache: dict[int, tuple[int, tuple[tuple[int, int], ...], int] | None] = {}

    def _cached_layout(
        tensor: torch.Tensor,
    ) -> tuple[int, tuple[tuple[int, int], ...], int] | None:
        tid = id(tensor)
        if tid not in layout_cache:
            layout_cache[tid] = _extract_byte_layout(tensor) if tensor.numel() else None
        return layout_cache[tid]

    mut_layouts = [
        (name, tensor.device, _cached_layout(tensor)) for name, tensor in mutable
    ]
    ro_layouts = [
        (name, tensor.device, _cached_layout(tensor)) for name, tensor in read_only
    ]
    for idx, (left_name, left_dev, left_layout) in enumerate(mut_layouts):
        if left_layout is None:
            continue
        l_start, l_outer, l_block = left_layout
        for right_name, right_dev, right_layout in mut_layouts[idx + 1 :]:
            if (
                right_layout is not None
                and left_dev == right_dev
                and _layouts_overlap(l_start, l_outer, l_block, *right_layout)
            ):
                raise ValueError(
                    f"mutable buffers {left_name} and {right_name} overlap or "
                    "cannot be proven disjoint"
                )
        for right_name, right_dev, right_layout in ro_layouts:
            if (
                right_layout is not None
                and left_dev == right_dev
                and _layouts_overlap(l_start, l_outer, l_block, *right_layout)
            ):
                raise ValueError(
                    f"mutable buffer {left_name} overlaps or cannot be proven "
                    f"disjoint from read-only tensor {right_name}"
                )


def _as_u8_operand(
    name: str, tensor: torch.Tensor, allowed: tuple[torch.dtype, ...]
) -> torch.Tensor:
    _require_eligible_tensor(name, tensor)
    if tensor.dtype not in allowed:
        raise ValueError(f"{name} must have dtype in {allowed}, got {tensor.dtype}")
    if tensor.ndim == 0 or tensor.stride(-1) != 1:
        raise ValueError(f"{name} must have positive rank and unit inner stride")
    return tensor if tensor.dtype == torch.uint8 else tensor.view(torch.uint8)


def _validate_operand(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    align: int,
    dtype: torch.dtype | None = None,
    mutable: bool = False,
    check_eligibility: bool = True,
    check_internal_overlap: bool = True,
):
    if check_eligibility:
        _require_eligible_tensor(name, tensor)
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if dtype is not None and tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tensor.ndim != rank or tensor.stride(-1) != 1:
        raise ValueError(f"{name} must have rank {rank} and unit inner stride")
    if any(int(dim) > _MAX_INT32 for dim in tensor.shape):
        raise ValueError(
            f"{name} dimensions {tuple(tensor.shape)} exceed int32 kernel ABI"
        )
    _validate_storage_bounds(name, tensor)
    if tensor.numel() and tensor.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")
    elem = tensor.element_size()
    for d in range(rank - 1):
        if tensor.shape[d] > 1 and (tensor.stride(d) * elem) % align:
            raise ValueError(
                f"{name} dim {d} byte stride {tensor.stride(d) * elem} must be {align}-byte aligned"
            )
    if mutable and check_internal_overlap:
        _require_internal_non_overlap(name, tensor)


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * max(int(shape[idx + 1]), 1)
    return tuple(strides)


def _slice_scratch(buf: torch.Tensor, spec: ScratchBufferSpec) -> torch.Tensor:
    _require_eligible_tensor(spec.name, buf)
    if buf.device != spec.device:
        raise ValueError(f"{spec.name} scratch device {buf.device} != {spec.device}")
    if buf.ndim < 1 or not buf.is_contiguous():
        raise ValueError(f"{spec.name} scratch must be a contiguous non-scalar tensor")
    if buf.is_complex() or buf.dtype == torch.bool:
        raise ValueError(
            f"{spec.name} scratch must have a byte-reinterpretable dtype, got {buf.dtype}"
        )
    _validate_storage_bounds(spec.name, buf)
    nbytes = buf.numel() * buf.element_size()
    if nbytes < spec.nbytes:
        raise ValueError(
            f"{spec.name} scratch has {nbytes} bytes, requires {spec.nbytes}"
        )
    if spec.alignment > 1 and buf.data_ptr() % spec.alignment:
        raise ValueError(f"{spec.name} scratch must be {spec.alignment}-byte aligned")
    if buf.dtype == spec.dtype and tuple(buf.shape) == spec.shape:
        if buf.stride(-1) == 1:
            return buf
        return buf.as_strided(spec.shape, _contiguous_strides(spec.shape))
    return (
        buf.as_strided((buf.numel(),), (1,))
        .view(torch.uint8)[: spec.nbytes]
        .view(spec.dtype)
        .as_strided(spec.shape, _contiguous_strides(spec.shape))
    )


def _layout_signature(
    tensors: tuple[torch.Tensor, ...],
) -> tuple[tuple[int, int, int, tuple[int, ...], tuple[int, ...]], ...]:
    return tuple(
        (
            id(t),
            t.data_ptr(),
            t.untyped_storage().data_ptr(),
            tuple(t.shape),
            tuple(t.stride()),
        )
        for t in tensors
    )


def _compile_key(query: PagedNVFP4Query, config: PagedNVFP4Config) -> tuple:
    fields = {**TUNING.encode_query(query), **config.to_dict()}
    excluded = {
        "max_batch",
        "max_q_per_req",
        "autotune_effort",
        "caller_owned_placeholders",
        "work_slots",
        "partial_rows_capacity",
    }
    return tuple(sorted((k, v) for k, v in fields.items() if k not in excluded))


@program_cache(scope="preparation")
def compile_paged_nvfp4(query_payload, config_payload, ordinal):
    from ._prefill_kernel import (
        PagedNVFP4MsaUnionKernel,
        PagedNVFP4PrefillKernel,
        PagedNVFP4SplitMergeKernel,
    )

    ordinal = _resolve_cuda_ordinal(ordinal)
    query = PagedNVFP4Query(**dict(query_payload))
    config = PagedNVFP4Config.from_config(FrozenMapping(config_payload))
    validate_query(query)
    validate_config(query, config)
    key = _compile_key(query, config)
    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        args = [
            _fake_operand(dt, _operand_rank(rank, query), align)
            for _, rank, dt, align in _PREFILL_OPERANDS
        ]
        partial_lse_arg = (
            _fake_operand(cutlass.Float32, 2, 4) if config.split_kv else None
        )
        union_blocks_arg = (
            _fake_operand(cutlass.Int32, 4, 4) if query.msa_block_sparse else None
        )
        union_masks_arg = (
            _fake_operand(cutlass.Int32, 4, 4) if query.msa_block_sparse else None
        )
        union_counts_arg = (
            _fake_operand(cutlass.Int32, 3, 4) if query.msa_block_sparse else None
        )
        kernel = PagedNVFP4PrefillKernel(
            group_size=query.group_size,
            window_left=query.window_left,
            has_sinks=query.has_sinks,
            sink_layout=query.sink_layout,
            stage_rows=config.stage_rows,
            num_stages=config.num_stages,
            head_dim_qk=query.head_dim_qk,
            head_dim_vo=query.head_dim_vo,
            page_size=query.page_size,
            has_factored_relative_bias=query.has_factored_relative_bias,
            split_kv=config.split_kv,
            msa_block_sparse=query.msa_block_sparse,
        )
        programs = {
            "forward": b12x_compile(
                kernel,
                *args,
                partial_lse_arg,
                union_blocks_arg,
                union_masks_arg,
                union_counts_arg,
                Int32(1),
                Int32(max(config.work_slots, 1)),
                Int32(max(config.partial_rows_capacity, 1)),
                Float32(1.0),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _PREFILL_ID, _COMPILE_VERSION, key
                ),
            )
        }
        if query.msa_block_sparse:
            _, q_tokens_per_cta, _ = prefill_grid_geometry(
                query.group_size, query.num_kv_heads
            )
            union_args = [
                _fake_operand(dt, rank, align)
                for _, rank, dt, align in _MSA_UNION_OPERANDS
            ]
            union_key = (
                ("page_size", query.page_size),
                ("q_tokens_per_cta", q_tokens_per_cta),
            )
            union_kernel = PagedNVFP4MsaUnionKernel(
                q_tokens_per_cta=q_tokens_per_cta,
                page_size=query.page_size,
            )
            programs["msa_union"] = b12x_compile(
                union_kernel,
                *union_args,
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MSA_UNION_ID, _COMPILE_VERSION, union_key
                ),
            )
        if config.split_kv:
            merge_args = [
                _fake_operand(dt, rank, align) for _, rank, dt, align in _MERGE_OPERANDS
            ]
            merge_key = (
                ("group_size", query.group_size),
                ("head_dim_qk", query.head_dim_qk),
                ("head_dim_vo", query.head_dim_vo),
                ("page_size", query.page_size),
                ("stage_rows", config.stage_rows),
                ("window_left", query.window_left),
            )
            merge_kernel = PagedNVFP4SplitMergeKernel(
                group_size=query.group_size,
                window_left=query.window_left,
                page_size=query.page_size,
                stage_rows=config.stage_rows,
                head_dim_qk=query.head_dim_qk,
                head_dim_vo=query.head_dim_vo,
            )
            programs["merge"] = b12x_compile(
                merge_kernel,
                *merge_args,
                Int32(max(config.work_slots, 1)),
                Int32(max(config.partial_rows_capacity, 1)),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MERGE_ID, _COMPILE_VERSION, merge_key
                ),
            )
        return programs


def scratch_specs(
    query: PagedNVFP4Query, config: PagedNVFP4Config, device
) -> tuple[ScratchBufferSpec, ...]:
    specs: list[ScratchBufferSpec] = []
    heads = query.num_q_heads
    if config.split_kv:
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.split_o",
                shape=(config.partial_rows_capacity, heads, query.head_dim_vo),
                dtype=torch.bfloat16,
                device=device,
                alignment=16,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.split_lse",
                shape=(config.partial_rows_capacity, heads),
                dtype=torch.float32,
                device=device,
                alignment=16,
            )
        )
    if query.msa_block_sparse:
        _, q_tokens_per_cta, _ = prefill_grid_geometry(
            query.group_size, query.num_kv_heads
        )
        max_q_tiles_per_req = (
            query.max_q_per_req + q_tokens_per_cta - 1
        ) // q_tokens_per_cta
        max_union = msa_max_union_blocks(q_tokens_per_cta)
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.msa_union_blocks",
                shape=(
                    query.max_batch,
                    max_q_tiles_per_req,
                    query.num_kv_heads,
                    max_union,
                ),
                dtype=torch.int32,
                device=device,
                alignment=16,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.msa_union_masks",
                shape=(
                    query.max_batch,
                    max_q_tiles_per_req,
                    query.num_kv_heads,
                    max_union,
                ),
                dtype=torch.int32,
                device=device,
                alignment=16,
            )
        )
        specs.append(
            ScratchBufferSpec(
                name="paged_nvfp4.msa_union_counts",
                shape=(query.max_batch, max_q_tiles_per_req, query.num_kv_heads),
                dtype=torch.int32,
                device=device,
                alignment=16,
            )
        )
    if query.caller_owned_placeholders:
        if not query.has_sinks:
            sink_shape = (1, heads) if query.sink_layout == "row" else (heads,)
            specs.append(
                ScratchBufferSpec(
                    name="paged_nvfp4.dummy_sinks",
                    shape=sink_shape,
                    dtype=torch.float32,
                    device=device,
                    alignment=16,
                )
            )
        if not query.has_factored_relative_bias:
            specs.append(
                ScratchBufferSpec(
                    name="paged_nvfp4.dummy_rel_proj",
                    shape=(1, REL_RANK),
                    dtype=torch.bfloat16,
                    device=device,
                    alignment=16,
                )
            )
    return tuple(specs)


@dataclass(frozen=True)
class Binding:
    """Bound tensors for one prepared ``paged_nvfp4`` prefill invocation."""

    plan: Plan
    q: torch.Tensor
    k_cache: torch.Tensor
    k_scales: torch.Tensor
    v_cache: torch.Tensor
    v_scales: torch.Tensor
    output: torch.Tensor
    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    sinks: torch.Tensor
    relative_bias_factors: torch.Tensor
    relative_bias_projection: torch.Tensor
    softmax_scale: float
    split_o: torch.Tensor | None = None
    split_lse: torch.Tensor | None = None
    q2k_indices: torch.Tensor | None = None
    msa_union_blocks: torch.Tensor | None = None
    msa_union_masks: torch.Tensor | None = None
    msa_union_counts: torch.Tensor | None = None
    _bound_plan: object = field(default=None, repr=False, compare=False)
    _bound_state: PreparedPagedNVFP4 | None = field(
        default=None, repr=False, compare=False
    )
    _bound_prepared: object = field(default=None, repr=False, compare=False)
    _bound_prep_cache: object = field(default=None, repr=False, compare=False)
    _source_tensors: tuple[
        tuple[str, torch.Tensor, torch.Tensor, tuple[int, ...], tuple[int, ...]], ...
    ] = field(default=(), repr=False, compare=False)
    _bound_total_q: int | None = field(default=None, repr=False, compare=False)
    _bound_batch: int | None = field(default=None, repr=False, compare=False)
    _bound_num_pages: int | None = field(default=None, repr=False, compare=False)
    _bound_max_pages_per_req: int | None = field(
        default=None, repr=False, compare=False
    )
    _bound_rel_proj_rows: int | None = field(default=None, repr=False, compare=False)
    _bound_q2k_cap: int | None = field(default=None, repr=False, compare=False)
    _bound_layout_sig: (
        tuple[tuple[int, int, int, tuple[int, ...], tuple[int, ...]], ...] | None
    ) = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class PreparedPagedNVFP4:
    query: PagedNVFP4Query
    config: PagedNVFP4Config
    device: torch.device
    programs: dict
    dummy_sinks: torch.Tensor | None
    dummy_rel_proj: torch.Tensor | None
    _from_materialize: bool = field(default=False, repr=False, compare=False)
    _owner_plan: Plan | None = field(default=None, repr=False, compare=False)
    _materialized_prep_cache: object = field(
        default_factory=_PREPARATION_CACHE.get, repr=False, compare=False
    )

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return scratch_specs(self.query, self.config, self.device)

    def _validate_binding(
        self,
        binding: Binding,
        *,
        check_plan_state: bool = True,
        check_q_eligibility: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[tuple[int, int, int, tuple[int, ...], tuple[int, ...]], ...],
    ]:
        if not isinstance(binding, Binding):
            raise TypeError("binding must be paged_nvfp4.Binding")
        if self._from_materialize and not isinstance(binding.plan, Plan):
            raise TypeError("binding.plan must be a Plan")
        if check_plan_state:
            if binding._bound_plan is not binding.plan:
                raise ValueError("binding belongs to a different paged_nvfp4 plan")
            if binding._bound_state is not self:
                raise ValueError("binding belongs to a different paged_nvfp4 plan")
            if isinstance(binding.plan, Plan):
                if binding.plan.query != self.query:
                    raise ValueError("binding belongs to a different paged_nvfp4 plan")
                current_prepared = binding.plan._prepared
                if binding._bound_prepared is not None and (
                    binding._bound_prepared.closed
                    or current_prepared is not binding._bound_prepared
                ):
                    raise RuntimeError(
                        "attention.paged_nvfp4 plan resources have been released"
                    )
                if current_prepared is None:
                    if (
                        binding._bound_prep_cache is None
                        or _PREPARATION_CACHE.get() is not binding._bound_prep_cache
                    ):
                        raise RuntimeError(
                            "attention.paged_nvfp4 plan resources have been released"
                        )
                elif binding._bound_prepared is None and (
                    current_prepared.closed or current_prepared.state is not self
                ):
                    raise RuntimeError(
                        "attention.paged_nvfp4 plan resources have been released"
                    )

        for (
            orig_name,
            orig_tensor,
            bound_view,
            bound_shape,
            bound_stride,
        ) in binding._source_tensors:
            _require_eligible_tensor(orig_name, orig_tensor)
            _validate_storage_bounds(orig_name, orig_tensor)
            if check_plan_state:
                if (
                    orig_tensor.untyped_storage().data_ptr()
                    != bound_view.untyped_storage().data_ptr()
                    or orig_tensor.data_ptr() != bound_view.data_ptr()
                ):
                    raise ValueError(
                        f"{orig_name} backing storage changed after bind()"
                    )
                if (
                    tuple(orig_tensor.shape) != bound_shape
                    or tuple(orig_tensor.stride()) != bound_stride
                ):
                    raise ValueError(f"{orig_name} layout changed after bind()")

        query = self.query
        q = binding.q
        output = binding.output
        page_table = binding.page_table
        cache_seqlens = binding.cache_seqlens
        cu_seqlens_q = binding.cu_seqlens_q

        _validate_operand(
            "q",
            q,
            device=self.device,
            rank=3,
            align=16,
            dtype=torch.bfloat16,
            check_eligibility=check_q_eligibility,
        )
        _validate_operand(
            "output",
            output,
            device=self.device,
            rank=3,
            align=16,
            dtype=torch.bfloat16,
            mutable=True,
            check_internal_overlap=False,
        )
        _validate_operand(
            "page_table",
            page_table,
            device=self.device,
            rank=2,
            align=4,
            dtype=torch.int32,
        )
        _validate_operand(
            "cache_seqlens",
            cache_seqlens,
            device=self.device,
            rank=1,
            align=4,
            dtype=torch.int32,
        )
        _validate_operand(
            "cu_seqlens_q",
            cu_seqlens_q,
            device=self.device,
            rank=1,
            align=4,
            dtype=torch.int32,
        )

        batch = int(cache_seqlens.shape[0])
        total_q = int(q.shape[0])
        if batch <= 0 or batch > query.max_batch:
            raise ValueError(f"batch {batch} out of range (1..{query.max_batch})")
        if total_q <= 0 or total_q > query.max_total_q:
            raise ValueError(f"total_q {total_q} out of range (1..{query.max_total_q})")
        if tuple(q.shape[1:]) != (query.num_q_heads, query.head_dim_qk):
            raise ValueError(f"q shape mismatch: {tuple(q.shape)}")
        if tuple(output.shape) != (total_q, query.num_q_heads, query.head_dim_vo):
            raise ValueError(f"output shape mismatch: {tuple(output.shape)}")
        if int(page_table.shape[0]) != batch:
            raise ValueError(f"page_table batch {page_table.shape[0]} != {batch}")
        if int(cu_seqlens_q.shape[0]) != batch + 1:
            raise ValueError(f"cu_seqlens_q len {cu_seqlens_q.shape[0]} != {batch + 1}")
        if check_plan_state:
            if binding._bound_total_q is None or total_q != binding._bound_total_q:
                raise ValueError(
                    f"total_q changed after bind() ({total_q} != {binding._bound_total_q})"
                )
            if binding._bound_batch is None or batch != binding._bound_batch:
                raise ValueError(
                    f"batch changed after bind() ({batch} != {binding._bound_batch})"
                )
            max_pages = int(page_table.shape[1])
            if (
                binding._bound_max_pages_per_req is None
                or max_pages < binding._bound_max_pages_per_req
            ):
                raise ValueError(
                    f"page_table width shrank after bind() ({max_pages} < {binding._bound_max_pages_per_req})"
                )

        k_cache = _as_u8_operand("k_cache", binding.k_cache, (torch.uint8,))
        k_scales = _as_u8_operand(
            "k_scales", binding.k_scales, (torch.uint8, torch.float8_e4m3fn)
        )
        v_cache = _as_u8_operand("v_cache", binding.v_cache, (torch.uint8,))
        v_scales = _as_u8_operand(
            "v_scales", binding.v_scales, (torch.uint8, torch.float8_e4m3fn)
        )
        _validate_operand(
            "k_cache",
            k_cache,
            device=self.device,
            rank=4,
            align=16,
            check_eligibility=False,
        )
        _validate_operand(
            "k_scales",
            k_scales,
            device=self.device,
            rank=4,
            align=8,
            check_eligibility=False,
        )
        _validate_operand(
            "v_cache",
            v_cache,
            device=self.device,
            rank=4,
            align=16,
            check_eligibility=False,
        )
        _validate_operand(
            "v_scales",
            v_scales,
            device=self.device,
            rank=4,
            align=8,
            check_eligibility=False,
        )

        pages = int(k_cache.shape[0])
        if pages <= 0:
            raise ValueError("KV cache must have at least one page")
        if (
            int(k_scales.shape[0]) != pages
            or int(v_cache.shape[0]) != pages
            or int(v_scales.shape[0]) != pages
        ):
            raise ValueError(
                "k_cache, k_scales, v_cache, and v_scales must have identical page counts"
            )
        if check_plan_state and (
            binding._bound_num_pages is None or pages < binding._bound_num_pages
        ):
            raise ValueError(
                f"KV cache page count shrank after bind() ({pages} < {binding._bound_num_pages})"
            )
        if tuple(k_cache.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_qk // 2,
        ):
            raise ValueError(f"k_cache shape mismatch: {tuple(k_cache.shape)}")
        if tuple(k_scales.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_qk // 16,
        ):
            raise ValueError(f"k_scales shape mismatch: {tuple(k_scales.shape)}")
        if tuple(v_cache.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_vo // 2,
        ):
            raise ValueError(f"v_cache shape mismatch: {tuple(v_cache.shape)}")
        if tuple(v_scales.shape[1:]) != (
            query.page_size,
            query.num_kv_heads,
            query.head_dim_vo // 16,
        ):
            raise ValueError(f"v_scales shape mismatch: {tuple(v_scales.shape)}")

        if binding.softmax_scale is None:
            raise TypeError("softmax_scale must be a finite real number, got None")
        _validate_softmax_scale(binding.softmax_scale, query.head_dim_qk**-0.5)

        mutable: list[tuple[str, torch.Tensor]] = [("output", output)]
        read_only: list[tuple[str, torch.Tensor]] = [
            ("q", q),
            ("k_cache", k_cache),
            ("k_scales", k_scales),
            ("v_cache", v_cache),
            ("v_scales", v_scales),
            ("page_table", page_table),
            ("cache_seqlens", cache_seqlens),
            ("cu_seqlens_q", cu_seqlens_q),
        ]

        _validate_operand(
            "sinks",
            binding.sinks,
            device=self.device,
            rank=_operand_rank("sinks", query),
            align=4,
            dtype=torch.float32,
        )
        if query.has_sinks:
            expected_sink_shape = (
                (total_q, query.num_q_heads)
                if query.sink_layout == "row"
                else (query.num_q_heads,)
            )
        else:
            expected_sink_shape = (
                (1, query.num_q_heads)
                if query.sink_layout == "row"
                else (query.num_q_heads,)
            )
        if tuple(binding.sinks.shape) != expected_sink_shape:
            raise ValueError(
                f"attention_sink_bias shape {tuple(binding.sinks.shape)} != {expected_sink_shape}"
            )
        if not query.has_sinks and query.caller_owned_placeholders:
            if not binding.sinks.is_contiguous():
                raise ValueError("paged_nvfp4.dummy_sinks scratch must be contiguous")
            if binding.sinks.numel() and binding.sinks.data_ptr() % 16:
                raise ValueError(
                    "paged_nvfp4.dummy_sinks scratch must be 16-byte aligned"
                )
        read_only.append(("sinks", binding.sinks))

        _validate_operand(
            "relative_bias_factors",
            binding.relative_bias_factors,
            device=self.device,
            rank=3,
            align=4,
            dtype=torch.bfloat16,
            check_eligibility=(binding.relative_bias_factors is not q),
        )
        _validate_operand(
            "relative_bias_projection",
            binding.relative_bias_projection,
            device=self.device,
            rank=2,
            align=4,
            dtype=torch.bfloat16,
        )
        if query.has_factored_relative_bias:
            if tuple(binding.relative_bias_factors.shape) != (
                total_q,
                query.num_q_heads,
                REL_RANK,
            ):
                raise ValueError(
                    "relative_bias_factors shape mismatch: "
                    f"{tuple(binding.relative_bias_factors.shape)}"
                )
            if int(binding.relative_bias_projection.shape[0]) <= 0:
                raise ValueError("relative_bias_projection must have at least one row")
            if int(binding.relative_bias_projection.shape[1]) != REL_RANK:
                raise ValueError(
                    "relative_bias_projection rank "
                    f"{binding.relative_bias_projection.shape[1]} != {REL_RANK}"
                )
            if check_plan_state and (
                binding._bound_rel_proj_rows is None
                or int(binding.relative_bias_projection.shape[0])
                < binding._bound_rel_proj_rows
            ):
                raise ValueError(
                    "relative_bias_projection rows shrank after bind() "
                    f"({binding.relative_bias_projection.shape[0]} < {binding._bound_rel_proj_rows})"
                )
        else:
            if tuple(binding.relative_bias_projection.shape) != (1, REL_RANK):
                raise ValueError(
                    "dummy relative_bias_projection shape mismatch: "
                    f"{tuple(binding.relative_bias_projection.shape)}"
                )
            if query.caller_owned_placeholders:
                if not binding.relative_bias_projection.is_contiguous():
                    raise ValueError(
                        "paged_nvfp4.dummy_rel_proj scratch must be contiguous"
                    )
                if (
                    binding.relative_bias_projection.numel()
                    and binding.relative_bias_projection.data_ptr() % 16
                ):
                    raise ValueError(
                        "paged_nvfp4.dummy_rel_proj scratch must be 16-byte aligned"
                    )
        read_only.append(("relative_bias_factors", binding.relative_bias_factors))
        read_only.append(("relative_bias_projection", binding.relative_bias_projection))

        if self.config.split_kv:
            if binding.split_o is None or binding.split_lse is None:
                raise ValueError("split-KV plan requires split_o and split_lse buffers")
            _validate_operand(
                "split_o",
                binding.split_o,
                device=self.device,
                rank=3,
                align=16,
                dtype=torch.bfloat16,
                mutable=True,
                check_internal_overlap=False,
            )
            _validate_operand(
                "split_lse",
                binding.split_lse,
                device=self.device,
                rank=2,
                align=4,
                dtype=torch.float32,
                mutable=True,
                check_internal_overlap=False,
            )
            if binding.split_lse.numel() and binding.split_lse.data_ptr() % 16:
                raise ValueError("split_lse must be 16-byte aligned")
            if not binding.split_o.is_contiguous() or tuple(binding.split_o.shape) != (
                self.config.partial_rows_capacity,
                query.num_q_heads,
                query.head_dim_vo,
            ):
                raise ValueError(
                    f"split_o must be contiguous with shape "
                    f"{(self.config.partial_rows_capacity, query.num_q_heads, query.head_dim_vo)}"
                )
            if not binding.split_lse.is_contiguous() or tuple(
                binding.split_lse.shape
            ) != (self.config.partial_rows_capacity, query.num_q_heads):
                raise ValueError(
                    f"split_lse must be contiguous with shape "
                    f"{(self.config.partial_rows_capacity, query.num_q_heads)}"
                )
            mutable.append(("split_o", binding.split_o))
            mutable.append(("split_lse", binding.split_lse))

        if query.msa_block_sparse:
            if binding.q2k_indices is None:
                raise ValueError("MSA block-sparse paged_nvfp4 requires q2k_indices")
            if (
                binding.msa_union_blocks is None
                or binding.msa_union_masks is None
                or binding.msa_union_counts is None
            ):
                raise ValueError(
                    "MSA block-sparse paged_nvfp4 requires union scratch buffers"
                )
            _validate_operand(
                "q2k_indices",
                binding.q2k_indices,
                device=self.device,
                rank=3,
                align=4,
                dtype=torch.int32,
            )
            if not binding.q2k_indices.is_contiguous():
                raise ValueError("q2k_indices must be contiguous")
            if (
                int(binding.q2k_indices.shape[0]) != query.num_kv_heads
                or int(binding.q2k_indices.shape[2]) != MSA_TOPK
            ):
                raise ValueError(
                    "q2k_indices must have shape "
                    f"({query.num_kv_heads}, >=total_q, {MSA_TOPK}), "
                    f"got {tuple(binding.q2k_indices.shape)}"
                )
            if int(binding.q2k_indices.shape[1]) < total_q:
                raise ValueError(
                    "q2k_indices total_q_capacity is smaller than the query tensor"
                )
            if check_plan_state and (
                binding._bound_q2k_cap is None
                or int(binding.q2k_indices.shape[1]) < binding._bound_q2k_cap
            ):
                raise ValueError(
                    "q2k_indices capacity shrank after bind() "
                    f"({binding.q2k_indices.shape[1]} < {binding._bound_q2k_cap})"
                )
            _, q_tokens_per_cta, _ = prefill_grid_geometry(
                query.group_size, query.num_kv_heads
            )
            max_q_tiles_per_req = (
                query.max_q_per_req + q_tokens_per_cta - 1
            ) // q_tokens_per_cta
            max_union = msa_max_union_blocks(q_tokens_per_cta)
            union_shape = (
                query.max_batch,
                max_q_tiles_per_req,
                query.num_kv_heads,
                max_union,
            )
            counts_shape = (query.max_batch, max_q_tiles_per_req, query.num_kv_heads)
            for name, buf, rank, exp_shape in (
                ("msa_union_blocks", binding.msa_union_blocks, 4, union_shape),
                ("msa_union_masks", binding.msa_union_masks, 4, union_shape),
                ("msa_union_counts", binding.msa_union_counts, 3, counts_shape),
            ):
                _validate_operand(
                    name,
                    buf,
                    device=self.device,
                    rank=rank,
                    align=4,
                    dtype=torch.int32,
                    mutable=True,
                    check_internal_overlap=False,
                )
                if buf.numel() and buf.data_ptr() % 16:
                    raise ValueError(f"{name} must be 16-byte aligned")
                if not buf.is_contiguous() or tuple(buf.shape) != exp_shape:
                    raise ValueError(
                        f"{name} must be contiguous with shape {exp_shape}"
                    )
                mutable.append((name, buf))
            read_only.append(("q2k_indices", binding.q2k_indices))

        if check_plan_state and not torch.is_inference_mode_enabled():
            for m_name, m_tensor in mutable:
                if m_tensor.is_inference():
                    raise RuntimeError(
                        f"paged_nvfp4 cannot mutate inference tensor {m_name} outside torch.inference_mode()"
                    )
        all_tensors = tuple(t for _, t in mutable) + tuple(t for _, t in read_only)
        layout_sig = _layout_signature(all_tensors)
        if not (
            check_plan_state
            and binding._bound_layout_sig is not None
            and layout_sig == binding._bound_layout_sig
        ):
            for m_name, m_tensor in mutable:
                _require_internal_non_overlap(m_name, m_tensor)
            _check_aliasing(mutable=tuple(mutable), read_only=tuple(read_only))
        return k_cache, k_scales, v_cache, v_scales, layout_sig

    def bind(
        self,
        *,
        plan: Plan,
        scratch,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        k_scales: torch.Tensor,
        v_cache: torch.Tensor,
        v_scales: torch.Tensor,
        output: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        attention_sink_bias: torch.Tensor | None = None,
        relative_bias_factors: torch.Tensor | None = None,
        relative_bias_projection: torch.Tensor | None = None,
        q2k_indices: torch.Tensor | None = None,
        softmax_scale: float | None = None,
    ) -> Binding:
        query = self.query
        if self._from_materialize and not isinstance(plan, Plan):
            raise TypeError("plan must be a Plan")
        if isinstance(scratch, torch.Tensor):
            raise TypeError("scratch must be a sequence of tensors, not a Tensor")
        try:
            buffers = tuple(scratch)
        except TypeError as exc:
            raise TypeError("scratch must be a sequence of tensors") from exc

        _validate_operand(
            "q",
            q,
            device=self.device,
            rank=3,
            align=16,
            dtype=torch.bfloat16,
        )
        if int(q.shape[0]) <= 0:
            raise ValueError(
                f"paged_nvfp4 requires positive total_q, got {int(q.shape[0])}"
            )

        k_cache_u8 = _as_u8_operand("k_cache", k_cache, (torch.uint8,))
        k_scales_u8 = _as_u8_operand(
            "k_scales", k_scales, (torch.uint8, torch.float8_e4m3fn)
        )
        v_cache_u8 = _as_u8_operand("v_cache", v_cache, (torch.uint8,))
        v_scales_u8 = _as_u8_operand(
            "v_scales", v_scales, (torch.uint8, torch.float8_e4m3fn)
        )

        specs = self.scratch_specs()
        if len(buffers) != len(specs):
            raise ValueError(
                f"scratch buffer count mismatch: expected {len(specs)}, got {len(buffers)}"
            )
        sliced = {
            spec.name: _slice_scratch(buf, spec)
            for spec, buf in zip(specs, buffers, strict=True)
        }

        if query.has_sinks:
            if attention_sink_bias is None:
                raise ValueError("plan requires attention_sink_bias")
            sinks = attention_sink_bias
        else:
            if attention_sink_bias is not None:
                raise ValueError(
                    "attention_sink_bias passed to plan with has_sinks=False"
                )
            sinks = sliced.get("paged_nvfp4.dummy_sinks", self.dummy_sinks)

        if query.has_factored_relative_bias:
            if relative_bias_factors is None or relative_bias_projection is None:
                raise ValueError(
                    "factored relative bias requires both factors and projection"
                )
            rel_fac, rel_proj = relative_bias_factors, relative_bias_projection
        else:
            if (
                relative_bias_factors is not None
                or relative_bias_projection is not None
            ):
                raise ValueError(
                    "factored relative bias passed to plan with has_factored_relative_bias=False"
                )
            rel_fac = q
            rel_proj = sliced.get("paged_nvfp4.dummy_rel_proj", self.dummy_rel_proj)

        if query.msa_block_sparse:
            if q2k_indices is None:
                raise ValueError("MSA block-sparse paged_nvfp4 requires q2k_indices")
        elif q2k_indices is not None:
            raise ValueError(
                "q2k_indices can only be supplied for MSA block-sparse plans"
            )

        source_tensors = tuple(
            (name, orig, view, tuple(orig.shape), tuple(orig.stride()))
            for name, orig, view in (
                ("k_cache", k_cache, k_cache_u8),
                ("k_scales", k_scales, k_scales_u8),
                ("v_cache", v_cache, v_cache_u8),
                ("v_scales", v_scales, v_scales_u8),
                *tuple(
                    (spec.name, buf, sliced[spec.name])
                    for spec, buf in zip(specs, buffers, strict=True)
                ),
            )
            if orig is not view
        )
        bound_prepared = None
        bound_prep_cache = None
        if isinstance(plan, Plan):
            if plan.query != query:
                raise ValueError("plan does not match prepared paged_nvfp4 query")
            active_cache = _PREPARATION_CACHE.get()
            in_own_prep = (
                self._materialized_prep_cache is not None
                and active_cache is self._materialized_prep_cache
            )
            current_prepared = plan._prepared
            if current_prepared is None:
                if not in_own_prep or (
                    self._owner_plan is not None and plan is not self._owner_plan
                ):
                    raise RuntimeError(
                        "attention.paged_nvfp4 plan resources have been released"
                    )
                bound_prep_cache = active_cache
            elif current_prepared.closed:
                raise RuntimeError(
                    "attention.paged_nvfp4 plan resources have been released"
                )
            elif current_prepared.state is self:
                bound_prepared = current_prepared
            elif in_own_prep and (self._owner_plan is None or plan is self._owner_plan):
                bound_prepared = current_prepared
            else:
                raise RuntimeError(
                    "attention.paged_nvfp4 plan resources have been released"
                )
        scale = _validate_softmax_scale(softmax_scale, query.head_dim_qk**-0.5)
        binding = Binding(
            plan=plan,
            q=q,
            k_cache=k_cache_u8,
            k_scales=k_scales_u8,
            v_cache=v_cache_u8,
            v_scales=v_scales_u8,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            sinks=sinks,
            relative_bias_factors=rel_fac,
            relative_bias_projection=rel_proj,
            softmax_scale=scale,
            split_o=sliced.get("paged_nvfp4.split_o"),
            split_lse=sliced.get("paged_nvfp4.split_lse"),
            q2k_indices=q2k_indices,
            msa_union_blocks=sliced.get("paged_nvfp4.msa_union_blocks"),
            msa_union_masks=sliced.get("paged_nvfp4.msa_union_masks"),
            msa_union_counts=sliced.get("paged_nvfp4.msa_union_counts"),
            _bound_plan=plan,
            _bound_state=self,
            _bound_prepared=bound_prepared,
            _bound_prep_cache=bound_prep_cache,
            _source_tensors=source_tensors,
        )
        _, _, _, _, layout_sig = self._validate_binding(binding, check_plan_state=False)
        return replace(
            binding,
            _bound_total_q=int(q.shape[0]),
            _bound_batch=int(cache_seqlens.shape[0]),
            _bound_num_pages=int(k_cache_u8.shape[0]),
            _bound_max_pages_per_req=int(page_table.shape[1]),
            _bound_rel_proj_rows=(
                int(rel_proj.shape[0]) if query.has_factored_relative_bias else None
            ),
            _bound_q2k_cap=(
                int(q2k_indices.shape[1]) if q2k_indices is not None else None
            ),
            _bound_layout_sig=layout_sig,
        )

    def run(
        self, binding: Binding, *, _q_eligibility_checked: bool = False
    ) -> torch.Tensor:
        k_cache, k_scales, v_cache, v_scales, _ = self._validate_binding(
            binding,
            check_plan_state=True,
            check_q_eligibility=not _q_eligibility_checked,
        )
        max_q = min(int(binding.q.shape[0]), self.query.max_q_per_req)
        split_kv = self.config.split_kv
        forward_output = binding.split_o if split_kv else binding.output
        tensors = {
            "q": binding.q,
            "k_cache": k_cache,
            "k_scales": k_scales,
            "v_cache": v_cache,
            "v_scales": v_scales,
            "page_table": binding.page_table,
            "cache_seqlens": binding.cache_seqlens,
            "cu_seqlens_q": binding.cu_seqlens_q,
            "output": forward_output,
            "sinks": binding.sinks,
            "relative_bias_factors": binding.relative_bias_factors,
            "relative_bias_projection": binding.relative_bias_projection,
        }
        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            if self.query.msa_block_sparse:
                union_tensors = {
                    "q2k_indices": binding.q2k_indices,
                    "page_table": binding.page_table,
                    "cache_seqlens": binding.cache_seqlens,
                    "cu_seqlens_q": binding.cu_seqlens_q,
                    "msa_union_blocks": binding.msa_union_blocks,
                    "msa_union_masks": binding.msa_union_masks,
                    "msa_union_counts": binding.msa_union_counts,
                }
                union_args = _pack_operands(_MSA_UNION_OPERANDS, union_tensors)
                run_compiled(
                    self.programs["msa_union"],
                    (*union_args, Int32(max_q), stream),
                )
                _bump_version(binding.msa_union_blocks)
                _bump_version(binding.msa_union_masks)
                _bump_version(binding.msa_union_counts)
            args = _pack_operands(_PREFILL_OPERANDS, tensors)
            partial_lse_arg = (
                _kernel_operand(binding.split_lse, cutlass.Float32, 4)
                if split_kv
                else None
            )
            union_blocks_arg = (
                _kernel_operand(binding.msa_union_blocks, cutlass.Int32, 4)
                if self.query.msa_block_sparse
                else None
            )
            union_masks_arg = (
                _kernel_operand(binding.msa_union_masks, cutlass.Int32, 4)
                if self.query.msa_block_sparse
                else None
            )
            union_counts_arg = (
                _kernel_operand(binding.msa_union_counts, cutlass.Int32, 4)
                if self.query.msa_block_sparse
                else None
            )
            work_slots = Int32(max(self.config.work_slots, 1))
            partial_rows_cap = Int32(max(self.config.partial_rows_capacity, 1))
            run_compiled(
                self.programs["forward"],
                (
                    *args,
                    partial_lse_arg,
                    union_blocks_arg,
                    union_masks_arg,
                    union_counts_arg,
                    Int32(max_q),
                    work_slots,
                    partial_rows_cap,
                    Float32(binding.softmax_scale),
                    stream,
                ),
            )
            if split_kv:
                _bump_version(binding.split_o)
                _bump_version(binding.split_lse)
            else:
                _bump_version(binding.output)
            if split_kv:
                merge_tensors = {
                    "split_o": binding.split_o,
                    "split_lse": binding.split_lse,
                    "cache_seqlens": binding.cache_seqlens,
                    "cu_seqlens_q": binding.cu_seqlens_q,
                    "output": binding.output,
                }
                merge_args = _pack_operands(_MERGE_OPERANDS, merge_tensors)
                run_compiled(
                    self.programs["merge"],
                    (*merge_args, work_slots, partial_rows_cap, stream),
                )
                _bump_version(binding.output)
        return binding.output


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be paged_nvfp4.Caps")
    if invocation:
        raise ValueError("paged_nvfp4 declarations carry no invocation metadata")
    device = _parse_cuda_device(caps.device)
    if device.index is None and torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    query = PagedNVFP4Query(
        kv_format=caps.kv_format,
        num_q_heads=caps.num_q_heads,
        num_kv_heads=caps.num_kv_heads,
        head_dim_qk=caps.head_dim_qk,
        head_dim_vo=caps.head_dim_vo,
        page_size=caps.page_size,
        max_batch=caps.max_batch,
        max_q_per_req=caps.max_q_per_req,
        window_left=caps.window_left,
        causal=caps.causal,
        has_sinks=caps.has_sinks,
        sink_layout=caps.sink_layout,
        has_factored_relative_bias=caps.has_factored_relative_bias,
        msa_block_sparse=caps.msa_block_sparse,
        caller_owned_placeholders=caps.caller_owned_placeholders,
    )
    validate_query(query)
    compile_query = replace(query, autotune_effort="default")

    def _validated_detected_ordinal(detected) -> int:
        ordinal = _resolve_cuda_ordinal(getattr(detected, "ordinal", None))
        if device.index is not None and device.index != ordinal:
            raise ValueError(
                f"paged_nvfp4 plan device {device} does not match detected device cuda:{ordinal}"
            )
        return ordinal

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.paged_nvfp4._preparation:compile_paged_nvfp4",
                TUNING.encode_query(compile_query),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def mem_reqs(config, detected):
        ordinal = _validated_detected_ordinal(detected)
        specs = scratch_specs(query, config, torch.device("cuda", ordinal))
        return MemoryRequirements(scratch=specs)

    owner_box: list[Plan] = []

    def materialize(selection, detected):
        ordinal = _validated_detected_ordinal(detected)
        cfg = selection.config
        dev = torch.device("cuda", ordinal)
        with torch.cuda.device(ordinal):
            programs = compile_paged_nvfp4(
                TUNING.encode_query(compile_query), cfg.to_dict(), ordinal
            )
            load_programs(programs)
            if query.caller_owned_placeholders:
                d_sinks = d_rel_proj = None
            else:
                s_shape = (
                    (1, query.num_q_heads)
                    if query.sink_layout == "row"
                    else (query.num_q_heads,)
                )
                d_sinks = (
                    allocate_constant(s_shape, dtype=torch.float32, device=dev).zero_()
                    if not query.has_sinks
                    else None
                )
                d_rel_proj = (
                    allocate_constant(
                        (1, REL_RANK), dtype=torch.bfloat16, device=dev
                    ).zero_()
                    if not query.has_factored_relative_bias
                    else None
                )
            state = PreparedPagedNVFP4(
                query=query,
                config=cfg,
                device=dev,
                programs=programs,
                dummy_sinks=d_sinks,
                dummy_rel_proj=d_rel_proj,
                _from_materialize=True,
                _owner_plan=owner_box[0] if owner_box else None,
            )
            return attach_programs(state, *programs.values())

    declared = Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=mem_reqs,
        _materialize=materialize,
    )
    owner_box.append(declared)
    return declared
