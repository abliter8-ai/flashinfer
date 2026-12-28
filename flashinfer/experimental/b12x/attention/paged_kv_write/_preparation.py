"""Metadata compilation and retained launch for paged K/V writes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cutlass
import torch
from cutlass.cute.runtime import from_dlpack

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import run_compiled
from b12x._lib.device_constants import allocate_constant
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation._tracing import safe_data_ptr, unwrap_tracing_tensor

from ..paged_decode._kv_write import (
    _NVFP4_KV_FORMATS,
    compile_paged_kv_write,
    kv_write_operands,
)
from ._tuning import PagedKVWriteQuery, TUNING


def _is_symbolic_int(value) -> bool:
    return isinstance(value, torch.SymInt)


def _ceil_div(numerator: int, denominator: int) -> int:
    return -((-numerator) // denominator)


@dataclass(frozen=True)
class _ByteLayout:
    base: int
    end: int
    width: int
    dims: tuple[tuple[int, int], ...]


def _coalesce_byte_layout(
    base: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    elem_bytes: int,
) -> _ByteLayout:
    """Represent a non-negative-stride tensor in byte coordinates with coalesced axes."""
    if any(size == 0 for size in shape):
        return _ByteLayout(base=base, end=base, width=0, dims=())
    non_singleton: list[tuple[int, int]] = []
    for size, step in zip(shape, stride, strict=True):
        size_i = int(size)
        step_i = int(step)
        if size_i > 1:
            if step_i < 0:
                raise ValueError("tensor layout strides must be non-negative")
            if step_i > 0:
                non_singleton.append((size_i, step_i * elem_bytes))
    non_singleton.sort(key=lambda item: (item[1], item[0]))
    width = elem_bytes
    dims: list[tuple[int, int]] = []
    for size, byte_stride in non_singleton:
        if not dims and byte_stride == width:
            width *= size
        elif dims and byte_stride == dims[-1][0] * dims[-1][1]:
            dims[-1] = (dims[-1][0] * size, dims[-1][1])
        else:
            dims.append((size, byte_stride))
    end = base + width + sum((size - 1) * byte_stride for size, byte_stride in dims)
    return _ByteLayout(base=base, end=end, width=width, dims=tuple(dims))


def _bounded_sum_hits_interval(
    terms: tuple[tuple[int, int, int], ...],
    offset: int,
    lo: int,
    hi: int,
) -> bool:
    """Return True iff offset + sum(c_i * stride_i) hits [lo, hi] for c_i in [l_i, u_i]."""
    if not terms:
        return lo <= offset <= hi
    ordered = tuple(sorted(terms, key=lambda item: item[0], reverse=True))
    count = len(ordered)
    suf_min = [0] * (count + 1)
    suf_max = [0] * (count + 1)
    suf_gcd = [0] * (count + 1)
    for idx in range(count - 1, -1, -1):
        stride, low, high = ordered[idx]
        suf_min[idx] = suf_min[idx + 1] + low * stride
        suf_max[idx] = suf_max[idx + 1] + high * stride
        suf_gcd[idx] = math.gcd(suf_gcd[idx + 1], stride)

    failed: set[tuple[int, int]] = set()

    def _search(idx: int, cur: int) -> bool:
        state = (idx, cur)
        if state in failed:
            return False
        rem_lo = lo - cur
        rem_hi = hi - cur
        if suf_max[idx] < rem_lo or suf_min[idx] > rem_hi:
            failed.add(state)
            return False
        g = suf_gcd[idx]
        if g == 0:
            if rem_lo <= 0 <= rem_hi:
                return True
            failed.add(state)
            return False
        if _ceil_div(rem_lo, g) > rem_hi // g:
            failed.add(state)
            return False
        stride, low, high = ordered[idx]
        if idx == count - 1:
            if stride == 0:
                if rem_lo <= 0 <= rem_hi:
                    return True
                failed.add(state)
                return False
            c_lo = max(low, _ceil_div(rem_lo, stride))
            c_hi = min(high, rem_hi // stride)
            if c_lo <= c_hi:
                return True
            failed.add(state)
            return False
        next_min = suf_min[idx + 1]
        next_max = suf_max[idx + 1]
        c_lo = max(low, _ceil_div(rem_lo - next_max, stride))
        c_hi = min(high, (rem_hi - next_min) // stride)
        for coeff in range(c_lo, c_hi + 1):
            if _search(idx + 1, cur + coeff * stride):
                return True
        failed.add(state)
        return False

    return _search(0, offset)


def _has_internal_overlap(
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    elem_bytes: int,
) -> bool:
    """Return True iff two distinct index tuples address overlapping bytes."""
    if any(size == 0 for size in shape):
        return False
    # Fast sufficient check: strictly nested positive strides never self-overlap.
    span = 1
    fast_ok = True
    for size, step in sorted(zip(shape, stride, strict=True), key=lambda x: x[1]):
        if size > 1:
            if step <= 0:
                return True
            if step < span:
                fast_ok = False
            else:
                span += (size - 1) * step
    if fast_ok:
        return False

    layout = _coalesce_byte_layout(0, shape, stride, elem_bytes)
    dims = layout.dims
    if not dims:
        return False
    lo = 1 - layout.width
    hi = layout.width - 1
    # Any nonzero difference vector d has a first nonzero coordinate; by symmetry fix d_p > 0.
    for pivot in range(len(dims)):
        p_size, p_stride = dims[pivot]
        merged: dict[int, list[int]] = {}
        for idx in range(pivot, len(dims)):
            size, step = dims[idx]
            low = 1 if idx == pivot else -(size - 1)
            high = size - 1
            if step in merged:
                merged[step][0] += low
                merged[step][1] += high
            else:
                merged[step] = [low, high]
        terms = tuple((step, bounds[0], bounds[1]) for step, bounds in merged.items())
        if _bounded_sum_hits_interval(terms, 0, lo, hi):
            return True
    return False


def _layouts_overlap(left: _ByteLayout, right: _ByteLayout) -> bool:
    """Exact byte-level overlap check for two non-negative-stride tensor layouts."""
    if left.width == 0 or right.width == 0:
        return False
    if left.end <= right.base or right.end <= left.base:
        return False
    if left.base == right.base or (not left.dims and not right.dims):
        return True
    merged: dict[int, list[int]] = {}
    for size, step in left.dims:
        if step in merged:
            merged[step][1] += size - 1
        else:
            merged[step] = [0, size - 1]
    for size, step in right.dims:
        if step in merged:
            merged[step][0] -= size - 1
        else:
            merged[step] = [-(size - 1), 0]
    terms = tuple((step, bounds[0], bounds[1]) for step, bounds in merged.items())
    return _bounded_sum_hits_interval(
        terms,
        left.base - right.base,
        1 - left.width,
        right.width - 1,
    )


def _same_page_layouts_overlap(
    left: torch.Tensor,
    right: torch.Tensor,
    left_full: _ByteLayout,
    right_full: _ByteLayout,
) -> bool:
    """Return True iff ``left[p]`` and ``right[p]`` overlap for some page ``p``.

    All mutable destinations in a paged KV write share ``slot_mapping``, so a
    single call writes page ``p`` of every cache plane together. Interleaved
    circular continuation views (``window_pages()`` / ``ring_pages()``) map
    distinct page ranges of one backing allocation to K and V using identical
    page strides and page-aligned offsets: their full 4D bounding spans
    intersect across different pages, while ``left[p]`` and ``right[p]`` are
    disjoint for every ``p``.
    """
    if left_full.width == 0 or right_full.width == 0:
        return False
    if left_full.end <= right_full.base or right_full.end <= left_full.base:
        return False
    pages = int(left.shape[0])
    if pages == 0:
        return False
    left_elem = int(left.element_size())
    right_elem = int(right.element_size())
    left_page = _coalesce_byte_layout(
        left_full.base,
        tuple(int(s) for s in left.shape[1:]),
        tuple(int(s) for s in left.stride()[1:]),
        left_elem,
    )
    right_page = _coalesce_byte_layout(
        right_full.base,
        tuple(int(s) for s in right.shape[1:]),
        tuple(int(s) for s in right.stride()[1:]),
        right_elem,
    )
    if left_page.width == 0 or right_page.width == 0:
        return False
    delta_p = int(left.stride(0)) * left_elem - int(right.stride(0)) * right_elem
    if pages == 1 or delta_p == 0:
        return _layouts_overlap(left_page, right_page)
    merged: dict[int, list[int]] = {}
    for size, step in left_page.dims:
        if step in merged:
            merged[step][1] += size - 1
        else:
            merged[step] = [0, size - 1]
    for size, step in right_page.dims:
        if step in merged:
            merged[step][0] -= size - 1
        else:
            merged[step] = [-(size - 1), 0]
    p_step = abs(delta_p)
    p_lo, p_hi = (0, pages - 1) if delta_p > 0 else (-(pages - 1), 0)
    if p_step in merged:
        merged[p_step][0] += p_lo
        merged[p_step][1] += p_hi
    else:
        merged[p_step] = [p_lo, p_hi]
    terms = tuple((step, bounds[0], bounds[1]) for step, bounds in merged.items())
    return _bounded_sum_hits_interval(
        terms,
        left_page.base - right_page.base,
        1 - left_page.width,
        right_page.width - 1,
    )


def _relative_byte_layout(tensor: torch.Tensor) -> _ByteLayout | None:
    offset = _resolve_concrete_int(tensor.storage_offset())
    if offset is None:
        return None
    shape = tuple(_resolve_concrete_int(s) for s in tensor.shape)
    strides = tuple(_resolve_concrete_int(s) for s in tensor.stride())
    if any(s is None for s in shape) or any(s is None for s in strides):
        return None
    elem_bytes = int(tensor.element_size())
    return _coalesce_byte_layout(
        offset * elem_bytes,
        shape,
        strides,
        elem_bytes,
    )


def _operands_overlap(
    left_tensor: torch.Tensor,
    left_layout: _ByteLayout | None,
    right_tensor: torch.Tensor,
    right_layout: _ByteLayout | None,
    *,
    same_page_mutable: bool,
) -> bool:
    if left_layout is not None and right_layout is not None:
        if (
            same_page_mutable
            and left_tensor.ndim == 4
            and right_tensor.ndim == 4
            and int(left_tensor.shape[0]) == int(right_tensor.shape[0])
        ):
            return _same_page_layouts_overlap(
                left_tensor, right_tensor, left_layout, right_layout
            )
        return _layouts_overlap(left_layout, right_layout)
    if left_layout is not None or right_layout is not None:
        return False
    if not torch._C._is_alias_of(left_tensor, right_tensor):
        return False
    if any(_resolve_concrete_int(s) == 0 for s in left_tensor.shape) or any(
        _resolve_concrete_int(s) == 0 for s in right_tensor.shape
    ):
        return False
    left_rel = _relative_byte_layout(left_tensor)
    right_rel = _relative_byte_layout(right_tensor)
    if left_rel is None or right_rel is None:
        # Fail closed when aliased pointerless tensors carry symbolic offsets or shapes.
        return True
    if (
        same_page_mutable
        and left_tensor.ndim == 4
        and right_tensor.ndim == 4
        and _resolve_concrete_int(left_tensor.shape[0])
        == _resolve_concrete_int(right_tensor.shape[0])
    ):
        return _same_page_layouts_overlap(
            left_tensor, right_tensor, left_rel, right_rel
        )
    return _layouts_overlap(left_rel, right_rel)


def _require_disjoint_operands(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    mutable_entries: list[tuple[str, torch.Tensor, _ByteLayout | None]] = []
    for name, tensor in mutable:
        raw = unwrap_tracing_tensor(tensor)
        base = safe_data_ptr(raw, unwrapped=True)
        layout = (
            None
            if base is None
            else _coalesce_byte_layout(
                base,
                tuple(int(s) for s in raw.shape),
                tuple(int(s) for s in raw.stride()),
                int(raw.element_size()),
            )
        )
        mutable_entries.append((name, raw, layout))
    read_only_entries: list[tuple[str, torch.Tensor, _ByteLayout | None]] = []
    for name, tensor in read_only:
        raw = unwrap_tracing_tensor(tensor)
        base = safe_data_ptr(raw, unwrapped=True)
        layout = (
            None
            if base is None
            else _coalesce_byte_layout(
                base,
                tuple(int(s) for s in raw.shape),
                tuple(int(s) for s in raw.stride()),
                int(raw.element_size()),
            )
        )
        read_only_entries.append((name, raw, layout))
    for index, (left_name, left_tensor, left_layout) in enumerate(mutable_entries):
        for right_name, right_tensor, right_layout in mutable_entries[index + 1 :]:
            if _operands_overlap(
                left_tensor,
                left_layout,
                right_tensor,
                right_layout,
                same_page_mutable=True,
            ):
                raise ValueError(
                    f"mutable buffers {left_name} and {right_name} must not overlap"
                )
        for right_name, right_tensor, right_layout in read_only_entries:
            if _operands_overlap(
                left_tensor,
                left_layout,
                right_tensor,
                right_layout,
                same_page_mutable=False,
            ):
                raise ValueError(
                    f"mutable buffer {left_name} must not overlap read-only "
                    f"tensor {right_name}"
                )


def _check_autograd_contract(
    *,
    mutable: tuple[tuple[str, torch.Tensor | None], ...],
    read_only: tuple[tuple[str, torch.Tensor | None], ...],
) -> None:
    for name, tensor in mutable:
        if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
            raise RuntimeError(
                f"paged KV write destination {name} must not require grad"
            )
    if torch.is_grad_enabled():
        for name, tensor in (*mutable, *read_only):
            if isinstance(tensor, torch.Tensor) and tensor.requires_grad:
                raise RuntimeError(
                    f"paged KV write does not support autograd for {name}; "
                    "run under torch.no_grad() or torch.inference_mode()"
                )


def _normalize_unit_inner_stride(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim > 0 and tensor.shape[-1] == 1 and tensor.stride(-1) != 1:
        return tensor.as_strided(
            tensor.shape,
            (*tensor.stride()[:-1], 1),
            tensor.storage_offset(),
        )
    return tensor


@program_cache(scope="preparation")
def compile_writer(payload, ordinal):
    q = PagedKVWriteQuery(**dict(payload))
    with torch.cuda.device(ordinal):
        return compile_paged_kv_write(
            kv_dtype=q.kv_dtype,
            num_kv_heads=q.num_kv_heads,
            head_dim_k=q.head_dim_k,
            head_dim_v=q.head_dim_v,
            page_size=q.page_size,
            stream=current_cuda_stream(),
        )


def _resolve_concrete_int(value) -> int | None:
    if not _is_symbolic_int(value):
        return int(value)
    expr = value.node.expr
    if isinstance(expr, int) or getattr(expr, "is_Integer", False):
        return int(expr)
    return None


def _check_tensor_internal_overlap(name: str, tensor: torch.Tensor) -> None:
    resolved_shape = tuple(_resolve_concrete_int(size) for size in tensor.shape)
    if any(size == 0 for size in resolved_shape):
        return
    resolved_stride = tuple(_resolve_concrete_int(step) for step in tensor.stride())
    sym_sizes = [
        size
        for size, r_size in zip(tensor.shape, resolved_shape, strict=True)
        if r_size is None
    ]

    def _gate_nonempty(cond):
        for sym_size in sym_sizes:
            cond = cond | (sym_size == 0)
        return cond

    concrete_shape: list[int] = []
    concrete_stride: list[int] = []
    all_concrete = True
    for size, step, r_size, r_step in zip(
        tensor.shape, tensor.stride(), resolved_shape, resolved_stride, strict=True
    ):
        if r_size is not None and r_step is not None:
            concrete_shape.append(r_size)
            concrete_stride.append(r_step)
        else:
            all_concrete = False
            torch._check(
                _gate_nonempty((size <= 1) | (step > 0)),
                lambda: f"{name} must have nonoverlapping positive strides",
            )
    if concrete_shape and _has_internal_overlap(
        tuple(concrete_shape),
        tuple(concrete_stride),
        int(tensor.element_size()),
    ):
        if not sym_sizes:
            raise ValueError(f"{name} must have nonoverlapping positive strides")
        empty_cond = sym_sizes[0] == 0
        for sym_size in sym_sizes[1:]:
            empty_cond = empty_cond | (sym_size == 0)
        torch._check(
            empty_cond,
            lambda: f"{name} must have nonoverlapping positive strides",
        )
    if not all_concrete:
        # Pairwise constant-rational-ratio check over axes where at least one axis
        # remains symbolic (nonlinear symbolic ratios and multi-axis unresolved
        # Diophantine combinations are checked eagerly once strides are concrete).
        import sympy

        axes: list[tuple[object, int | None, int | None, object]] = []
        for size, step, r_size, r_step in zip(
            tensor.shape, tensor.stride(), resolved_shape, resolved_stride, strict=True
        ):
            if r_size is not None and r_size <= 1:
                continue
            step_expr = sympy.Integer(r_step) if r_step is not None else step.node.expr
            axes.append((size, r_size, r_step, step_expr))
        for i, (size_i, r_size_i, r_step_i, expr_i) in enumerate(axes):
            for size_j, r_size_j, r_step_j, expr_j in axes[i + 1 :]:
                if (
                    r_size_i is not None
                    and r_step_i is not None
                    and r_size_j is not None
                    and r_step_j is not None
                ):
                    continue
                if r_step_i == 0 or r_step_j == 0:
                    continue
                ratio = sympy.simplify(expr_i / expr_j)
                if ratio.is_Rational and ratio > 0:
                    q, p = int(ratio.q), int(ratio.p)
                    if r_size_i is not None and r_size_j is not None and not sym_sizes:
                        if q < r_size_i and p < r_size_j:
                            raise ValueError(
                                f"{name} must have nonoverlapping positive strides"
                            )
                    else:
                        torch._check(
                            _gate_nonempty((size_i <= q) | (size_j <= p)),
                            lambda: f"{name} must have nonoverlapping positive strides",
                        )


def _check_layout(
    name,
    tensor,
    *,
    device,
    rank,
    align,
    check_ptr: bool = True,
    check_overlap: bool = True,
):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if tensor.ndim != rank:
        raise ValueError(f"{name} must have rank {rank} and unit inner stride")
    if rank > 0:
        inner_size = tensor.shape[-1]
        inner_stride = tensor.stride(-1)
        if _is_symbolic_int(inner_size) or _is_symbolic_int(inner_stride):
            torch._check(
                (inner_size <= 1) | (inner_stride == 1),
                lambda: f"{name} must have rank {rank} and unit inner stride",
            )
        elif inner_size > 1 and inner_stride != 1:
            raise ValueError(f"{name} must have rank {rank} and unit inner stride")
    for size in tensor.shape:
        if _is_symbolic_int(size):
            torch._check(
                size < 2**31,
                lambda: f"{name} shape exceeds the Int32 indexing domain",
            )
        elif size >= 2**31:
            raise ValueError(f"{name} shape exceeds the Int32 indexing domain")

    elem_size = int(tensor.element_size())
    if check_ptr:
        ptr = safe_data_ptr(tensor)
        if ptr is not None and tensor.numel() and ptr % align:
            raise ValueError(f"{name} must be {align}-byte aligned")
    if rank > 1:
        for size, step in zip(tensor.shape[:-1], tensor.stride()[:-1], strict=True):
            if _is_symbolic_int(size) or _is_symbolic_int(step):
                torch._check(
                    (size <= 1) | ((step * elem_size) % align == 0),
                    lambda: f"{name} outer strides must be {align}-byte aligned",
                )
            elif size > 1 and (step * elem_size) % align:
                raise ValueError(f"{name} outer strides must be {align}-byte aligned")

    if check_overlap:
        _check_tensor_internal_overlap(name, tensor)


def _check_dim_eq(actual, expected, msg_fn) -> None:
    if _is_symbolic_int(actual) or _is_symbolic_int(expected):
        torch._check(actual == expected, msg_fn)
    elif actual != expected:
        raise ValueError(msg_fn())


def _check_shape_suffix(actual_shape, expected_shape, msg_fn) -> None:
    for actual, expected in zip(actual_shape, expected_shape, strict=True):
        _check_dim_eq(actual, expected, msg_fn)


def _check_scalar_scale(name, tensor, *, device, check_ptr: bool = True):
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be one float32 value")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be one float32 value")
    numel = tensor.numel()
    if _is_symbolic_int(numel):
        torch._check(numel == 1, lambda: f"{name} must be one float32 value")
    elif numel != 1:
        raise ValueError(f"{name} must be one float32 value")
    scale = tensor.reshape(1)
    _check_layout(name, scale, device=device, rank=1, align=4, check_ptr=check_ptr)
    return scale


def validate_static_operands(
    query: PagedKVWriteQuery | None,
    device: torch.device,
    *,
    key,
    value,
    k_cache,
    v_cache,
    slot_mapping,
    k_scale=None,
    v_scale=None,
    k_scales=None,
    v_scales=None,
    dummy_scale=None,
    fallback_dummy_scale=None,
    has_fallback_dummy_scale: bool | None = None,
    fallback_dummy_requires_grad: bool = False,
    allow_meta: bool = False,
    check_ptr: bool = True,
) -> tuple[dict[str, torch.Tensor], object]:
    """Validate operand types, autograd contract, geometry, dtypes, devices, and layouts."""
    if not isinstance(key, torch.Tensor):
        raise TypeError(f"key must be a torch.Tensor, got {type(key).__name__}")
    expected_device = (
        torch.device("meta")
        if allow_meta and key.device.type == "meta"
        else torch.device(device)
    )
    q = query
    nvfp4 = (
        (q.kv_dtype in _NVFP4_KV_FORMATS)
        if q is not None
        else (k_scales is not None or v_scales is not None)
    )
    fp8 = (
        (q.kv_dtype == "float8_e4m3fn")
        if q is not None
        else (
            not nvfp4
            and isinstance(k_cache, torch.Tensor)
            and k_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
        )
    )
    effective_dummy = fallback_dummy_scale if dummy_scale is None else dummy_scale

    _check_autograd_contract(
        mutable=(
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("k_scales", k_scales),
            ("v_scales", v_scales),
        ),
        read_only=(
            ("key", key),
            ("value", value),
            ("slot_mapping", slot_mapping),
            ("k_scale", k_scale),
            ("v_scale", v_scale),
            ("dummy_scale", effective_dummy),
        ),
    )
    if (
        effective_dummy is None
        and fallback_dummy_requires_grad
        and torch.is_grad_enabled()
    ):
        raise RuntimeError(
            "paged KV write does not support autograd for dummy_scale; "
            "run under torch.no_grad() or torch.inference_mode()"
        )

    tensors = dict(
        key=key,
        value=value,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_mapping=slot_mapping,
    )
    if q is not None:
        ops = kv_write_operands(q.kv_dtype)
        layout_specs = [(name, rank, align) for name, rank, _, align in ops[:5]]
    else:
        ops = None
        cache_align = 8 if nvfp4 else 16
        layout_specs = [
            ("key", 3, 16),
            ("value", 3, 16),
            ("k_cache", 4, cache_align),
            ("v_cache", 4, cache_align),
            ("slot_mapping", 1, 8),
        ]
    for name, rank, align in layout_specs:
        _check_layout(
            name,
            tensors[name],
            device=expected_device,
            rank=rank,
            align=align,
            check_ptr=check_ptr,
            check_overlap=False,
        )
    tokens = slot_mapping.shape[0]
    if slot_mapping.dtype != torch.int64:
        raise ValueError("slot_mapping must be contiguous int64 [T]")
    expected_heads = q.num_kv_heads if q is not None else key.shape[1]
    expected_dk = q.head_dim_k if q is not None else key.shape[2]
    expected_dv = q.head_dim_v if q is not None else value.shape[2]
    expected_page_size = q.page_size if q is not None else k_cache.shape[1]
    for name, rows, dim in (
        ("key", key, expected_dk),
        ("value", value, expected_dv),
    ):
        if rows.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be BF16 [T, {expected_heads}, {dim}]")
        _check_shape_suffix(
            rows.shape[1:],
            (expected_heads, dim),
            lambda name=name, dim=dim: (
                f"{name} must be BF16 [T, {expected_heads}, {dim}]"
            ),
        )
        if _is_symbolic_int(rows.shape[0]) or _is_symbolic_int(tokens):
            torch._check(
                rows.shape[0] >= tokens,
                lambda name=name: f"{name} has fewer rows than slot_mapping",
            )
        elif rows.shape[0] < tokens:
            raise ValueError(f"{name} has fewer rows than slot_mapping")

    if nvfp4:
        kv_label = q.kv_dtype if q is not None else "nvfp4"
        if k_scale is not None or v_scale is not None:
            raise ValueError(
                f"{kv_label} KV writes use k_scales/v_scales, not per-tensor k_scale/v_scale"
            )
        if dummy_scale is not None:
            raise ValueError(f"{kv_label} KV writes do not accept dummy_scale")
        if k_scales is None or v_scales is None:
            raise ValueError(f"{kv_label} KV writes require k_scales and v_scales")
        for name, cache, dim in (
            ("k_cache", k_cache, expected_dk),
            ("v_cache", v_cache, expected_dv),
        ):
            _check_shape_suffix(
                cache.shape[1:3],
                (expected_page_size, expected_heads),
                lambda name=name: f"{name} geometry differs from preparation",
            )
            _check_dim_eq(
                cache.shape[3] * 2,
                dim,
                lambda name=name: f"{name} geometry differs from preparation",
            )
            if cache.dtype != torch.uint8:
                raise ValueError(f"{name} dtype must be torch.uint8 for {kv_label}")
        for name, scale, dim in (
            ("k_scales", k_scales, expected_dk),
            ("v_scales", v_scales, expected_dv),
        ):
            if not isinstance(scale, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(scale).__name__}"
                )
            if scale.dtype not in (torch.uint8, torch.float8_e4m3fn):
                raise ValueError(
                    f"{name} dtype must be torch.uint8 or torch.float8_e4m3fn"
                )
            scale_u8 = scale if scale.dtype == torch.uint8 else scale.view(torch.uint8)
            _check_layout(
                name,
                scale_u8,
                device=expected_device,
                rank=4,
                align=1,
                check_ptr=check_ptr,
                check_overlap=False,
            )
            _check_shape_suffix(
                scale_u8.shape[1:3],
                (expected_page_size, expected_heads),
                lambda name=name: f"{name} geometry differs from preparation",
            )
            _check_dim_eq(
                scale_u8.shape[3] * 16,
                dim,
                lambda name=name: f"{name} geometry differs from preparation",
            )
            tensors[name] = scale_u8
        pages = k_cache.shape[0]
        for other in (
            v_cache.shape[0],
            tensors["k_scales"].shape[0],
            tensors["v_scales"].shape[0],
        ):
            if _is_symbolic_int(pages) or _is_symbolic_int(other):
                torch._check(
                    other == pages,
                    lambda: "K/V caches and scales must have the same page count",
                )
            elif other != pages:
                raise ValueError("K/V caches and scales must have the same page count")
    else:
        if k_scales is not None or v_scales is not None:
            raise ValueError("k_scales/v_scales are only valid for NVFP4 KV writes")
        allowed = (torch.float8_e4m3fn, torch.uint8) if fp8 else (torch.bfloat16,)
        for name, cache, dim in (
            ("k_cache", k_cache, expected_dk),
            ("v_cache", v_cache, expected_dv),
        ):
            _check_shape_suffix(
                cache.shape[1:],
                (expected_page_size, expected_heads, dim),
                lambda name=name: f"{name} geometry differs from preparation",
            )
            if cache.dtype not in allowed:
                raise ValueError(f"{name} dtype differs from preparation")
        if _is_symbolic_int(k_cache.shape[0]) or _is_symbolic_int(v_cache.shape[0]):
            torch._check(
                k_cache.shape[0] == v_cache.shape[0],
                lambda: "K/V caches must have the same page count",
            )
        elif k_cache.shape[0] != v_cache.shape[0]:
            raise ValueError("K/V caches must have the same page count")
        if fp8:
            if dummy_scale is not None:
                raise ValueError("FP8 KV writes do not accept dummy_scale")
            for name, scale in (("k_scale", k_scale), ("v_scale", v_scale)):
                tensors[name] = _check_scalar_scale(
                    name, scale, device=expected_device, check_ptr=check_ptr
                )
            tensors["k_cache"] = k_cache.view(torch.uint8)
            tensors["v_cache"] = v_cache.view(torch.uint8)
        else:
            if k_scale is not None or v_scale is not None:
                raise ValueError(
                    "BF16 KV writes do not accept per-tensor k_scale/v_scale"
                )
            if effective_dummy is None:
                if (
                    check_ptr
                    or (q is not None and q.caller_owned_placeholders)
                    or has_fallback_dummy_scale is False
                ):
                    raise ValueError(
                        "BF16 cache write requires one float32 placeholder"
                    )
            else:
                unused = _check_scalar_scale(
                    "dummy_scale",
                    effective_dummy,
                    device=expected_device,
                    check_ptr=check_ptr,
                )
                tensors["k_scale"] = tensors["v_scale"] = unused

    # Check internal stride overlap once after geometry, row-count, and page-count
    # constraints have been applied to ShapeEnv.
    for name in (
        "key",
        "value",
        "k_cache",
        "v_cache",
        "slot_mapping",
        *(("k_scales", "v_scales") if nvfp4 else ()),
    ):
        _check_tensor_internal_overlap(name, tensors[name])

    return tensors, ops


@dataclass(frozen=True)
class PreparedPagedKVWrite:
    query: PagedKVWriteQuery
    device: torch.device
    program: object
    dummy_scale: torch.Tensor | None

    def run(
        self,
        *,
        key,
        value,
        k_cache,
        v_cache,
        slot_mapping,
        k_scale=None,
        v_scale=None,
        k_scales=None,
        v_scales=None,
        dummy_scale=None,
    ):
        q = self.query
        nvfp4 = q.kv_dtype in _NVFP4_KV_FORMATS
        tensors, ops = validate_static_operands(
            q,
            self.device,
            key=key,
            value=value,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_mapping=slot_mapping,
            k_scale=k_scale,
            v_scale=v_scale,
            k_scales=k_scales,
            v_scales=v_scales,
            dummy_scale=dummy_scale,
            fallback_dummy_scale=self.dummy_scale,
            allow_meta=False,
            check_ptr=True,
        )
        if nvfp4:
            mutable = (
                ("k_cache", tensors["k_cache"]),
                ("v_cache", tensors["v_cache"]),
                ("k_scales", tensors["k_scales"]),
                ("v_scales", tensors["v_scales"]),
            )
            read_only = (
                ("key", tensors["key"]),
                ("value", tensors["value"]),
                ("slot_mapping", tensors["slot_mapping"]),
            )
        else:
            mutable = (
                ("k_cache", tensors["k_cache"]),
                ("v_cache", tensors["v_cache"]),
            )
            read_only = (
                ("key", tensors["key"]),
                ("value", tensors["value"]),
                ("slot_mapping", tensors["slot_mapping"]),
                ("k_scale", tensors["k_scale"]),
                ("v_scale", tensors["v_scale"]),
            )
        _require_disjoint_operands(mutable=mutable, read_only=read_only)

        tokens = slot_mapping.numel()
        if not tokens:
            return
        args = []
        for name, _, dtype, align in ops:
            tensor = _normalize_unit_inner_stride(tensors[name].detach())
            converted = from_dlpack(tensor, assumed_align=align)
            converted.element_type = dtype
            args.append(converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1))
        with torch.cuda.device(self.device):
            run_compiled(
                self.program, (*args, cutlass.Int32(tokens), current_cuda_stream())
            )


def make_plan(caps, *, invocation=None, override=None):
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be paged_kv_write.Caps")
    if invocation:
        raise ValueError("paged KV write declarations carry no invocation metadata")
    query = PagedKVWriteQuery(
        num_kv_heads=caps.num_kv_heads,
        head_dim_k=caps.head_dim_k,
        head_dim_v=caps.head_dim_v,
        page_size=caps.page_size,
        kv_dtype=str(caps.kv_dtype).removeprefix("torch."),
        caller_owned_placeholders=bool(caps.caller_owned_placeholders),
    )
    device = torch.device(caps.device)
    if device.type != "cuda":
        raise ValueError("paged KV writes require a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.paged_kv_write._preparation:compile_writer",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        ordinal = getattr(detected, "ordinal", None)
        if ordinal is None:
            raise RuntimeError("paged KV writes require a CUDA device ordinal")
        if type(ordinal) is not int or ordinal < 0 or ordinal != device.index:
            raise ValueError(
                f"detected CUDA ordinal {ordinal!r} does not match declared device {device}"
            )
        cuda_device = torch.device("cuda", ordinal)
        needs_dummy = (
            not query.caller_owned_placeholders and query.kv_dtype == "bfloat16"
        )
        with torch.cuda.device(cuda_device):
            program = compile_writer(TUNING.encode_query(query), ordinal)
            load_programs(program)
            dummy = (
                allocate_constant((1,), dtype=torch.float32, device=cuda_device).fill_(
                    1.0
                )
                if needs_dummy
                else None
            )
            return attach_programs(
                PreparedPagedKVWrite(query, cuda_device, program, dummy),
                program,
            )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
