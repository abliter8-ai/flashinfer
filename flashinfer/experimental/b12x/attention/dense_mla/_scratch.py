"""Caller-owned plan/bind storage for dense K3 MLA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Literal

import torch

from b12x._lib.scratch import (
    ScratchBufferSpec,
    scratch_buffer_spec,
    scratch_tensor,
)
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    dtype_nbytes,
    materialize_scratch_view,
)
from b12x._lib.utils.device import _offline_compile_active, get_active_sm_count

from .._shared import static_fp8_quant
from .._shared._tensor_contracts import (
    check_disjoint_cached as _check_disjoint_cached,
    fake_storage_key as _fake_storage_key,
    is_fake_tensor as _is_fake_tensor,
    same_tensor_address as _same_tensor_address,
    tensor_alignment_ok as _tensor_alignment_ok,
    tensor_byte_offset as _tensor_byte_offset,
)
from .planner import (
    Budget,
    _MAX_CACHE_TOKENS,
    _MAX_GRID_YZ,
    _MAX_INT32,
    _MAX_Q_ROWS,
    _require_exact_bool,
    _require_exact_int,
    choose_num_splits,
)
from ._layout import make_smem_layout
from ._reference import (
    K3_ABSORBED_DIM,
    K3_SM_SCALE,
    K3_VALUE_DIM,
    _validate_sm_scale,
)

_FP8 = torch.float8_e4m3fn
_MAX_QUANT_NUMEL = (1 << 31) - 1024


def _parse_cuda_device_string_ordinal(
    device: str, *, name: str = "device"
) -> int | None:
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


def _validate_cuda_ordinal(
    ordinal: object, *, name: str = "device", check_available: bool = True
) -> int:
    idx = _require_exact_int(name, ordinal)
    if idx < 0 or idx > 127:
        raise ValueError(f"{name} must be a valid CUDA ordinal in [0, 127], got {idx}")
    if (
        check_available
        and torch.cuda.is_available()
        and not _offline_compile_active()
        and idx >= torch.cuda.device_count()
    ):
        raise ValueError(
            f"{name} ordinal {idx} out of range for "
            f"{torch.cuda.device_count()} CUDA device(s)"
        )
    return idx


def _canonical_device(
    device: object,
    *,
    name: str = "device",
    allow_cpu: bool = True,
    check_available: bool = False,
) -> torch.device:
    if isinstance(device, bool):
        raise TypeError(f"{name} must be a torch.device, str, or int ordinal, not bool")
    if isinstance(device, int):
        idx = _validate_cuda_ordinal(device, name=name, check_available=check_available)
        return torch.device("cuda", idx)
    if isinstance(device, str):
        if device == "cpu":
            if not allow_cpu:
                raise ValueError(f"{name} must be a CUDA device, got 'cpu'")
            return torch.device("cpu")
        parsed = _parse_cuda_device_string_ordinal(device, name=name)
        if parsed is None:
            if not torch.cuda.is_available():
                if check_available:
                    raise RuntimeError("CUDA is not available")
                return torch.device("cuda", 0)
            idx = _validate_cuda_ordinal(
                torch.cuda.current_device(),
                name=name,
                check_available=check_available,
            )
            return torch.device("cuda", idx)
        idx = _validate_cuda_ordinal(parsed, name=name, check_available=check_available)
        return torch.device("cuda", idx)
    if isinstance(device, torch.device):
        if device.type == "cpu":
            if not allow_cpu:
                raise ValueError(f"{name} must be a CUDA device, got {device}")
            return torch.device("cpu")
        if device.type != "cuda":
            raise ValueError(f"{name} must be a CUDA device, got {device}")
        if device.index is None:
            if not torch.cuda.is_available():
                if check_available:
                    raise RuntimeError("CUDA is not available")
                return torch.device("cuda", 0)
            idx = _validate_cuda_ordinal(
                torch.cuda.current_device(),
                name=name,
                check_available=check_available,
            )
            return torch.device("cuda", idx)
        idx = _validate_cuda_ordinal(
            device.index, name=name, check_available=check_available
        )
        return torch.device("cuda", idx)
    raise TypeError(
        f"{name} must be a torch.device, str, or int ordinal, got {type(device).__name__}"
    )


def _query_tile(caps: Caps) -> int:
    if (
        caps.mode == "decode"
        or caps.max_batch != 1
        or caps.window_size is not None
        or caps.head_dim > K3_ABSORBED_DIM
    ):
        return 1
    if caps.kv_dtype == _FP8 and caps.max_total_q >= 3:
        return 4
    return 2


def _max_attended_tokens(caps: Caps) -> int:
    if caps.window_size is None:
        return caps.max_cache_tokens
    # A local interval can begin and end in partial physical pages.
    return min(
        caps.max_cache_tokens,
        caps.window_size
        + caps.page_size
        - 1
        + (0 if caps.causal else caps.max_total_q),
    )


@dataclass(frozen=True, kw_only=True)
class Caps:
    device: torch.device | str
    mode: Literal["decode", "extend", "verify"]
    kv_dtype: torch.dtype
    num_q_heads: int
    page_size: int
    max_total_q: int
    max_batch: int
    max_cache_tokens: int
    max_page_table_width: int
    num_cache_pages: int
    dtype: torch.dtype = torch.bfloat16
    q_dtype: torch.dtype | None = None
    head_dim: int = K3_ABSORBED_DIM
    v_head_dim: int = K3_VALUE_DIM
    physical_record_width: int = K3_ABSORBED_DIM
    window_size: int | None = None
    causal: bool = True
    use_cuda_graph: bool = False
    budget: Budget | None = None
    # FP32 storage avoids BF16 rounding of normalized split partials before
    # the merge. The merged output retains its BF16 dtype.
    partial_dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "device", _canonical_device(self.device, name="caps.device")
        )
        _require_exact_bool("causal", self.causal)
        _require_exact_bool("use_cuda_graph", self.use_cuda_graph)
        if self.partial_dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                "dense MLA partial_dtype must be torch.bfloat16 or torch.float32"
            )
        if self.mode not in ("decode", "extend", "verify"):
            raise ValueError(f"unsupported dense MLA mode {self.mode!r}")
        if self.dtype != torch.bfloat16:
            raise TypeError("dense MLA output must be torch.bfloat16")
        if self.kv_dtype not in (torch.bfloat16, _FP8):
            raise TypeError("dense MLA KV must be BF16 or E4M3")
        q_dtype = self.kv_dtype if self.q_dtype is None else self.q_dtype
        if q_dtype not in (torch.bfloat16, _FP8):
            raise TypeError("dense MLA query must be BF16 or E4M3")
        if q_dtype != self.kv_dtype and not (
            q_dtype == torch.bfloat16 and self.kv_dtype == _FP8
        ):
            raise TypeError(
                "dense MLA supports matching query/cache dtypes or a BF16 "
                "query with an E4M3 cache"
            )
        object.__setattr__(self, "q_dtype", q_dtype)
        head_dim = _require_exact_int("head_dim", self.head_dim)
        v_head_dim = _require_exact_int("v_head_dim", self.v_head_dim)
        physical_record_width = _require_exact_int(
            "physical_record_width", self.physical_record_width
        )
        heads = _require_exact_int("num_q_heads", self.num_q_heads)
        page_size = _require_exact_int("page_size", self.page_size)
        max_total_q = _require_exact_int("max_total_q", self.max_total_q)
        max_batch = _require_exact_int("max_batch", self.max_batch)
        max_cache_tokens = _require_exact_int("max_cache_tokens", self.max_cache_tokens)
        max_page_table_width = _require_exact_int(
            "max_page_table_width", self.max_page_table_width
        )
        num_cache_pages = _require_exact_int("num_cache_pages", self.num_cache_pages)
        geometry = (head_dim, v_head_dim)
        if geometry not in ((K3_ABSORBED_DIM, K3_VALUE_DIM), (1088, 1024)):
            raise ValueError(
                "dense MLA supports logical (QK, V) widths (576, 512) and (1088, 1024)"
            )
        if head_dim == 1088 and self.kv_dtype == torch.bfloat16:
            raise ValueError(
                "dense MLA BF16 with (1088, 1024) geometry exceeds SM120 shared memory"
            )
        if physical_record_width < head_dim or physical_record_width > _MAX_INT32:
            raise ValueError("physical_record_width must cover the logical key record")
        if self.window_size is not None:
            w = _require_exact_int("window_size", self.window_size)
            if w <= 0 or w > _MAX_INT32:
                raise ValueError("window_size must be positive or None")
            object.__setattr__(self, "window_size", w)
        if not 1 <= heads <= _MAX_GRID_YZ:
            raise ValueError(f"num_q_heads must be in [1, {_MAX_GRID_YZ}]")
        if (
            page_size <= 0
            or page_size > _MAX_INT32
            or (page_size != 1 and page_size % 16)
        ):
            raise ValueError("page_size must be 1 or a positive multiple of 16")
        if not 1 <= max_total_q <= _MAX_Q_ROWS:
            raise ValueError(f"max_total_q must be in [1, {_MAX_Q_ROWS}]")
        if not 1 <= max_batch <= max_total_q:
            raise ValueError(f"max_batch must be in [1, {max_total_q}]")
        if not 1 <= max_cache_tokens <= _MAX_CACHE_TOKENS:
            raise ValueError(f"max_cache_tokens must be in [1, {_MAX_CACHE_TOKENS}]")
        min_width = (max_cache_tokens + page_size - 1) // page_size
        if max_page_table_width < min_width or max_page_table_width > _MAX_INT32:
            raise ValueError(
                "max_page_table_width does not cover max_cache_tokens: "
                f"need {min_width}, got {max_page_table_width}"
            )
        if num_cache_pages <= 0 or num_cache_pages > _MAX_INT32:
            raise ValueError("num_cache_pages must be positive")
        if (
            q_dtype != self.kv_dtype
            and max_total_q * heads * head_dim > _MAX_QUANT_NUMEL
        ):
            raise ValueError(
                "mixed BF16/E4M3 dense MLA query tensor exceeds Int32 quantizer capacity"
            )
        if self.budget is not None and not isinstance(self.budget, Budget):
            raise TypeError("budget must be dense_mla.Budget or None")
        for name, val in (
            ("num_q_heads", heads),
            ("page_size", page_size),
            ("max_total_q", max_total_q),
            ("max_batch", max_batch),
            ("max_cache_tokens", max_cache_tokens),
            ("max_page_table_width", max_page_table_width),
            ("num_cache_pages", num_cache_pages),
            ("head_dim", head_dim),
            ("v_head_dim", v_head_dim),
            ("physical_record_width", physical_record_width),
        ):
            object.__setattr__(self, name, val)


@dataclass(frozen=True)
class _ScratchLayout:
    nbytes: int
    num_splits: int
    chunks_per_split: int
    partial_output_offset_bytes: int | None
    partial_lse_offset_bytes: int | None
    final_lse_offset_bytes: int
    quantized_q_offset_bytes: int | None


def _compute_scratch_layout(
    *,
    max_total_q: int,
    num_q_heads: int,
    head_dim: int,
    v_head_dim: int,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    partial_dtype: torch.dtype,
    num_splits: int,
    chunks_per_split: int,
) -> _ScratchLayout:
    cursor = 0
    partial_output_offset_bytes = None
    partial_lse_offset_bytes = None
    if num_splits > 1:
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
        partial_output_offset_bytes = cursor
        cursor += (
            max_total_q
            * num_q_heads
            * num_splits
            * v_head_dim
            * dtype_nbytes(partial_dtype)
        )
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
        partial_lse_offset_bytes = cursor
        cursor += max_total_q * num_q_heads * num_splits * dtype_nbytes(torch.float32)

    cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
    final_lse_offset_bytes = cursor
    cursor += max_total_q * num_q_heads * dtype_nbytes(torch.float32)
    quantized_q_offset_bytes = None
    if q_dtype != kv_dtype:
        cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
        quantized_q_offset_bytes = cursor
        cursor += max_total_q * num_q_heads * head_dim * dtype_nbytes(_FP8)
    cursor = align_up(cursor, SCRATCH_ALIGN_BYTES)
    return _ScratchLayout(
        nbytes=max(cursor, SCRATCH_ALIGN_BYTES),
        num_splits=num_splits,
        chunks_per_split=chunks_per_split,
        partial_output_offset_bytes=partial_output_offset_bytes,
        partial_lse_offset_bytes=partial_lse_offset_bytes,
        final_lse_offset_bytes=final_lse_offset_bytes,
        quantized_q_offset_bytes=quantized_q_offset_bytes,
    )


def _dense_mla_scratch_layout(
    caps: Caps,
    *,
    num_splits: int | None = None,
) -> _ScratchLayout:
    query_tile = _query_tile(caps)
    max_attended_tokens = _max_attended_tokens(caps)
    if caps.device.type == "cuda":
        properties = torch.cuda.get_device_properties(caps.device)
        sm_count = int(get_active_sm_count(caps.device))
        shared_layout = make_smem_layout(
            query_tile=query_tile,
            fp8=caps.kv_dtype == _FP8,
            qk_dim=caps.head_dim,
        )
        shared_limit = int(properties.shared_memory_per_block_optin)
        if shared_layout.total_bytes > shared_limit:
            raise ValueError(
                "dense MLA shared-memory specialization exceeds the device "
                f"limit: needs {shared_layout.total_bytes} bytes, device "
                f"permits {shared_limit}"
            )
    else:
        sm_count = 1
    if num_splits is None:
        num_splits = choose_num_splits(
            max_cache_tokens=max_attended_tokens,
            max_total_q=caps.max_total_q,
            num_q_heads=caps.num_q_heads,
            query_tile=query_tile,
            sm_count=sm_count,
            budget=caps.budget,
        )
    else:
        if type(num_splits) is not int or not (
            1 <= num_splits <= (caps.max_cache_tokens + 63) // 64
        ):
            raise ValueError(
                "dense MLA split count must be within the cache chunk count"
            )
        if (
            caps.budget is not None
            and caps.budget.max_splits is not None
            and num_splits > caps.budget.max_splits
        ):
            raise ValueError(
                "dense MLA split count exceeds the configured split budget"
            )
    num_chunks = (max_attended_tokens + 63) // 64
    chunks_per_split = (num_chunks + num_splits - 1) // num_splits
    partial_rows = caps.max_total_q * num_splits
    if (
        caps.budget is not None
        and caps.budget.max_partial_rows is not None
        and num_splits > 1
        and partial_rows > int(caps.budget.max_partial_rows)
    ):
        raise ValueError(
            f"dense MLA needs {partial_rows} partial rows, budget permits "
            f"{caps.budget.max_partial_rows}"
        )

    return _compute_scratch_layout(
        max_total_q=caps.max_total_q,
        num_q_heads=caps.num_q_heads,
        head_dim=caps.head_dim,
        v_head_dim=caps.v_head_dim,
        q_dtype=caps.q_dtype,
        kv_dtype=caps.kv_dtype,
        partial_dtype=caps.partial_dtype,
        num_splits=num_splits,
        chunks_per_split=chunks_per_split,
    )


@dataclass(frozen=True, kw_only=True)
class Scratch:
    shared_scratch: torch.Tensor
    device: torch.device
    mode: str
    q_dtype: torch.dtype
    kv_dtype: torch.dtype
    num_q_heads: int
    page_size: int
    max_total_q: int
    max_batch: int
    max_cache_tokens: int
    max_page_table_width: int
    num_cache_pages: int
    physical_record_width: int
    head_dim: int
    v_head_dim: int
    window_size: int | None
    causal: bool
    num_splits: int
    chunks_per_split: int
    query_tile: int
    use_cuda_graph: bool
    partial_dtype: torch.dtype
    partial_output: torch.Tensor | None
    partial_lse: torch.Tensor | None
    final_lse: torch.Tensor
    quantized_q: torch.Tensor | None
    layout: _ScratchLayout
    external_lse: bool = False


@dataclass(frozen=True, kw_only=True)
class Binding:
    scratch: Scratch
    q: torch.Tensor
    kv_cache: torch.Tensor
    output: torch.Tensor
    page_table: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    kv_scale: torch.Tensor | None
    q_scale: torch.Tensor | None
    sm_scale: float
    active_splits: int
    query_quant: static_fp8_quant.Binding | None
    source_q: torch.Tensor | None = None
    _disjoint_cache: list[object] = field(
        default_factory=list, repr=False, compare=False
    )
    _validated_snapshot: tuple[object, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _validated_meta: tuple[object, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _autograd_writable: tuple[tuple[str, torch.Tensor], ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _autograd_all: tuple[tuple[str, torch.Tensor], ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )


def _require_tensor(name: str, value: object) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.layout != torch.strided:
        raise ValueError(f"{name} must have strided layout, got {value.layout}")
    if value.is_neg():
        raise ValueError(f"{name} must not be a lazy negative view")
    if value.is_conj():
        raise ValueError(f"{name} must not be a conjugate view")
    return value


def _check_no_internal_overlap(name: str, tensor: torch.Tensor) -> None:
    if tensor.numel() <= 1:
        return
    dims_strides: list[tuple[int, int]] = []
    for dim, st in zip(tensor.shape, tensor.stride()):
        if dim > 1:
            if st <= 0:
                raise ValueError(
                    f"writable tensor {name} must have strictly positive strides for "
                    f"non-singleton dimensions, got shape={tuple(tensor.shape)}, "
                    f"stride={tuple(tensor.stride())}"
                )
            dims_strides.append((int(st), int(dim)))
    dims_strides.sort(key=lambda pair: pair[0])
    max_offset = 0
    chain_ok = True
    for st, dim in dims_strides:
        if st <= max_offset:
            chain_ok = False
            break
        max_offset += (dim - 1) * st
    if chain_ok:
        return
    inner_span = 1
    prefix_end = 0
    for idx, (st, dim) in enumerate(dims_strides):
        if st == inner_span:
            inner_span *= dim
            prefix_end = idx + 1
        else:
            break
    outer = dims_strides[prefix_end:]
    if outer and all(st >= inner_span for st, _ in outer):
        if len(outer) == 2:
            (st0, dim0), (st1, dim1) = outer
            g = math.gcd(st0, st1)
            if g >= inner_span:
                if not ((st1 // g) < dim0 and (st0 // g) < dim1):
                    return
            else:
                if dim1 > dim0:
                    st0, dim0, st1, dim1 = st1, dim1, st0, dim0
                if dim1 <= 4096:
                    overlap = False
                    for d1 in range(1, dim1):
                        q_floor = (d1 * st1) // st0
                        for cand in (q_floor, q_floor + 1):
                            if cand < dim0 and abs(d1 * st1 - cand * st0) < inner_span:
                                overlap = True
                                break
                        if overlap:
                            break
                    if not overlap:
                        return
        outer_count = math.prod(dim for _, dim in outer)
        if outer_count <= 4096:
            offsets = [0]
            for st, dim in outer:
                offsets = [base + i * st for base in offsets for i in range(dim)]
            offsets.sort()
            if all(
                offsets[i + 1] - offsets[i] >= inner_span
                for i in range(len(offsets) - 1)
            ):
                return
    raise ValueError(
        f"writable tensor {name} has overlapping internal storage "
        f"(shape={tuple(tensor.shape)}, stride={tuple(tensor.stride())})"
    )


def _tensor_byte_interval(
    tensor: torch.Tensor, *, base: int | None = None
) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    elem = int(tensor.element_size())
    if base is None:
        base = (
            _tensor_byte_offset(tensor)
            if _is_fake_tensor(tensor)
            else int(tensor.data_ptr())
        )
    lo = 0
    hi = 0
    for dim, st in zip(tensor.shape, tensor.stride()):
        if dim > 1:
            span = (int(dim) - 1) * int(st) * elem
            if span < 0:
                lo += span
            else:
                hi += span
    return base + lo, base + hi + elem


def _tensors_provably_disjoint_periodic(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    lo_a: int | None = None,
    lo_b: int | None = None,
) -> bool:
    ea = int(a.element_size())
    eb = int(b.element_size())
    a_dims = [(int(sz), int(st) * ea) for sz, st in zip(a.shape, a.stride()) if sz > 1]
    b_dims = [(int(sz), int(st) * eb) for sz, st in zip(b.shape, b.stride()) if sz > 1]
    if any(st < 0 for _, st in a_dims) or any(st < 0 for _, st in b_dims):
        return False
    raw_periods = {st for _, st in a_dims if st > 0} | {
        st for _, st in b_dims if st > 0
    }
    periods = set(raw_periods)
    for sa in raw_periods:
        for sb in raw_periods:
            g = math.gcd(sa, sb)
            if g > 0:
                periods.add(g)
    if lo_a is None:
        lo_a = _tensor_byte_offset(a) if _is_fake_tensor(a) else int(a.data_ptr())
    if lo_b is None:
        lo_b = _tensor_byte_offset(b) if _is_fake_tensor(b) else int(b.data_ptr())
    for period in periods:
        valid = True
        inner_a = ea
        for sz, st in a_dims:
            if st == 0:
                continue
            if st < period:
                inner_a += (sz - 1) * st
            elif st % period != 0:
                valid = False
                break
        if not valid or inner_a >= period:
            continue
        inner_b = eb
        for sz, st in b_dims:
            if st == 0:
                continue
            if st < period:
                inner_b += (sz - 1) * st
            elif st % period != 0:
                valid = False
                break
        if not valid or inner_b >= period or inner_a + inner_b > period:
            continue
        dist_ab = (lo_b - lo_a) % period
        dist_ba = (lo_a - lo_b) % period
        if dist_ab >= inner_a and dist_ba >= inner_b:
            return True
    return False


def _tensor_row_intervals(
    tensor: torch.Tensor, *, limit: int = 4096, base: int | None = None
) -> list[tuple[int, int]] | None:
    if tensor.numel() == 0:
        return []
    elem = int(tensor.element_size())
    dims = [
        (int(sz), int(st) * elem)
        for sz, st in zip(tensor.shape, tensor.stride())
        if sz > 1
    ]
    if any(st < 0 for _, st in dims):
        return None
    dims.sort(key=lambda pair: pair[1])
    inner_bytes = elem
    prefix_end = 0
    for idx, (sz, st_b) in enumerate(dims):
        if st_b == inner_bytes:
            inner_bytes *= sz
            prefix_end = idx + 1
        else:
            break
    outer = dims[prefix_end:]
    outer_count = math.prod(sz for sz, _ in outer) if outer else 1
    if outer_count > limit:
        return None
    if base is None:
        base = (
            _tensor_byte_offset(tensor)
            if _is_fake_tensor(tensor)
            else int(tensor.data_ptr())
        )
    offsets = [base]
    for sz, st_b in outer:
        offsets = [off + i * st_b for off in offsets for i in range(sz)]
    offsets.sort()
    return [(off, off + inner_bytes) for off in offsets]


def _single_outer_progression(
    tensor: torch.Tensor, *, base: int | None = None
) -> tuple[int, int, int, int] | None:
    """Return (base, count, stride_bytes, inner_bytes) for monotonic 1D-outer layouts."""
    if tensor.numel() == 0:
        return (0, 0, 0, 0)
    elem = int(tensor.element_size())
    dims = [
        (int(sz), int(st) * elem)
        for sz, st in zip(tensor.shape, tensor.stride())
        if sz > 1
    ]
    if any(st < 0 for _, st in dims):
        return None
    dims.sort(key=lambda pair: pair[1])
    inner_bytes = elem
    prefix_end = 0
    for idx, (sz, st_b) in enumerate(dims):
        if st_b == inner_bytes:
            inner_bytes *= sz
            prefix_end = idx + 1
        else:
            break
    outer = dims[prefix_end:]
    if base is None:
        base = (
            _tensor_byte_offset(tensor)
            if _is_fake_tensor(tensor)
            else int(tensor.data_ptr())
        )
    if not outer:
        return (base, 1, inner_bytes, inner_bytes)
    if len(outer) == 1:
        count, stride_b = outer[0]
        if stride_b >= inner_bytes:
            return (base, count, stride_b, inner_bytes)
    return None


def _tensors_provably_disjoint_streaming(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    base_a: int | None = None,
    base_b: int | None = None,
) -> bool:
    pa = _single_outer_progression(a, base=base_a)
    pb = _single_outer_progression(b, base=base_b)
    if pa is None or pb is None:
        return False
    start_a, count_a, stride_a, inner_a = pa
    start_b, count_b, stride_b, inner_b = pb
    if count_a == 0 or count_b == 0:
        return True
    i = 0
    j = 0
    while i < count_a and j < count_b:
        a_lo = start_a + i * stride_a
        a_hi = a_lo + inner_a
        b_lo = start_b + j * stride_b
        b_hi = b_lo + inner_b
        if a_lo < b_hi and b_lo < a_hi:
            return False
        if a_hi <= b_lo:
            step = (b_lo - a_hi) // stride_a + 1 if stride_a > 0 else 1
            i += step if step > 0 else 1
        else:
            step = (a_lo - b_hi) // stride_b + 1 if stride_b > 0 else 1
            j += step if step > 0 else 1
    return True


def _tensors_provably_disjoint_intervals(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    base_a: int | None = None,
    base_b: int | None = None,
) -> bool:
    if _tensors_provably_disjoint_streaming(a, b, base_a=base_a, base_b=base_b):
        return True
    ia = _tensor_row_intervals(a, base=base_a)
    if ia is None:
        return False
    ib = _tensor_row_intervals(b, base=base_b)
    if ib is None:
        return False
    i = 0
    j = 0
    na = len(ia)
    nb = len(ib)
    while i < na and j < nb:
        a_lo, a_hi = ia[i]
        b_lo, b_hi = ib[j]
        if a_lo < b_hi and b_lo < a_hi:
            return False
        if a_hi <= b_lo:
            i += 1
        else:
            j += 1
    return True


def _operand_layout_token(name: str, tensor: torch.Tensor) -> tuple[object, ...]:
    if _is_fake_tensor(tensor):
        loc: tuple[object, ...] = (
            "fake",
            _fake_storage_key(tensor),
            _tensor_byte_offset(tensor),
        )
    else:
        loc = ("real", int(tensor.data_ptr()))
    return (
        name,
        loc,
        int(tensor.untyped_storage().nbytes()),
        tuple(int(dim) for dim in tensor.shape),
        tuple(int(stride) for stride in tensor.stride()),
        tensor.dtype,
        tensor.device,
    )


def _disjoint_snapshot(
    writable: tuple[tuple[str, torch.Tensor], ...],
    all_operands: tuple[tuple[str, torch.Tensor], ...],
) -> tuple[object, ...]:
    return (
        tuple(_operand_layout_token(name, tensor) for name, tensor in writable),
        tuple(_operand_layout_token(name, tensor) for name, tensor in all_operands),
    )


def _check_writable_disjoint(
    writable: tuple[tuple[str, torch.Tensor], ...],
    all_operands: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    fake_flags = {name: _is_fake_tensor(t) for name, t in all_operands}
    storage_keys = {
        name: _fake_storage_key(t) if fake_flags[name] else None
        for name, t in all_operands
    }
    bases = {
        name: _tensor_byte_offset(t) if fake_flags[name] else int(t.data_ptr())
        for name, t in all_operands
    }
    intervals = {
        name: _tensor_byte_interval(t, base=bases[name]) for name, t in all_operands
    }
    for w_name, w_tensor in writable:
        _check_no_internal_overlap(w_name, w_tensor)
        w_iv = intervals[w_name]
        if w_iv is None:
            continue
        w_lo, w_hi = w_iv
        w_fake = fake_flags[w_name]
        for o_name, o_tensor in all_operands:
            if o_name == w_name or o_tensor.device != w_tensor.device:
                continue
            o_fake = fake_flags[o_name]
            if w_fake or o_fake:
                if w_fake != o_fake or storage_keys[w_name] != storage_keys[o_name]:
                    continue
            o_iv = intervals[o_name]
            if o_iv is None:
                continue
            o_lo, o_hi = o_iv
            if w_lo < o_hi and o_lo < w_hi:
                if _tensors_provably_disjoint_periodic(
                    w_tensor,
                    o_tensor,
                    lo_a=bases[w_name],
                    lo_b=bases[o_name],
                ):
                    continue
                if _tensors_provably_disjoint_intervals(
                    w_tensor,
                    o_tensor,
                    base_a=bases[w_name],
                    base_b=bases[o_name],
                ):
                    continue
                raise ValueError(
                    f"writable tensor {w_name} must not overlap operand {o_name}"
                )


def _check_autograd_contract(
    writable: tuple[tuple[str, torch.Tensor], ...],
    all_operands: tuple[tuple[str, torch.Tensor], ...],
    *,
    check_inference_mutation: bool = False,
) -> None:
    dual_active = getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
    if dual_active:
        for name, tensor in all_operands:
            _, tangent = torch.autograd.forward_ad.unpack_dual(tensor)
            if tangent is not None:
                raise RuntimeError(
                    f"dense_mla does not support forward-mode autograd ({name} is a dual tensor)"
                )
    inference_enabled = torch.is_inference_mode_enabled()
    for name, tensor in writable:
        if tensor.requires_grad:
            raise RuntimeError(
                f"dense_mla does not support autograd on writable tensor {name}"
            )
        if (
            check_inference_mutation
            and not inference_enabled
            and tensor.numel() > 0
            and tensor.is_inference()
        ):
            raise RuntimeError(
                f"Cannot mutate inference tensor {name} outside torch.inference_mode()"
            )
    if torch.is_grad_enabled():
        for name, tensor in all_operands:
            if tensor.requires_grad:
                raise RuntimeError(
                    f"dense_mla is inference-only and does not support autograd "
                    f"({name}.requires_grad=True under grad mode)"
                )


def _storage_bounds(tensor: torch.Tensor, *, name: str) -> None:
    if tensor.numel() == 0:
        return
    lo = hi = int(tensor.storage_offset())
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        extent = (int(size) - 1) * int(stride)
        if extent < 0:
            lo += extent
        else:
            hi += extent
    storage_elems = tensor.untyped_storage().nbytes() // tensor.element_size()
    if lo < 0 or hi >= storage_elems:
        raise ValueError(
            f"{name} view is out of storage bounds: shape={tuple(tensor.shape)}, "
            f"stride={tuple(tensor.stride())}, storage_offset={tensor.storage_offset()}"
        )


def _require_16_byte_records(
    tensor: torch.Tensor,
    *,
    name: str,
    row_stride: int,
) -> None:
    if not _tensor_alignment_ok(tensor, 16):
        raise ValueError(f"{name} base pointer must be 16-byte aligned")
    if int(row_stride) * tensor.element_size() % 16:
        raise ValueError(f"{name} row stride must be 16-byte aligned")


def _validate_scalar(
    value: torch.Tensor | None,
    *,
    name: str,
    device: torch.device,
    required: bool,
) -> torch.Tensor | None:
    if value is None:
        if required:
            raise ValueError(f"{name} is required")
        return None
    tensor = _require_tensor(name, value)
    if tensor.dtype != torch.float32 or tensor.numel() != 1 or tensor.ndim > 1:
        raise ValueError(f"{name} must be a scalar float32 tensor")
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}")
    if not _tensor_alignment_ok(tensor, 4):
        raise ValueError(f"{name} must be 4-byte aligned")
    _storage_bounds(tensor, name=name)
    return tensor


def _rank3_cache(
    cache: torch.Tensor,
    *,
    scratch: Scratch,
) -> torch.Tensor:
    cache = _require_tensor("kv_cache", cache)
    if cache.ndim == 4:
        if int(cache.shape[2]) != 1:
            raise ValueError("rank-4 dense MLA cache must have one KV head")
        cache = cache[:, :, 0, :]
    if cache.ndim != 3:
        raise ValueError(
            "kv_cache must be [pages,page_size,physical_record_width] or "
            "[pages,page_size,1,physical_record_width]"
        )
    if cache.dtype != scratch.kv_dtype:
        raise TypeError(
            f"kv_cache dtype {cache.dtype} does not match plan {scratch.kv_dtype}"
        )
    if cache.device != scratch.device:
        raise ValueError("kv_cache device does not match dense MLA plan")
    if tuple(cache.shape[1:]) != (
        scratch.page_size,
        scratch.physical_record_width,
    ):
        raise ValueError(
            "kv_cache inner shape must be "
            f"({scratch.page_size}, {scratch.physical_record_width}), got "
            f"{tuple(cache.shape[1:])}"
        )
    if not 1 <= int(cache.shape[0]) <= scratch.num_cache_pages:
        raise ValueError("kv_cache page count must be in [1, num_cache_pages]")
    if (
        int(cache.stride(2)) != 1
        or int(cache.stride(1)) < scratch.physical_record_width
    ):
        raise ValueError(
            "kv_cache requires contiguous elements and a token stride covering "
            "physical_record_width"
        )
    if scratch.page_size > 1 and int(cache.stride(1)) * cache.element_size() % 16:
        raise ValueError("kv_cache token stride must be 16-byte aligned")
    if int(cache.stride(0)) < scratch.page_size * int(cache.stride(1)):
        raise ValueError("kv_cache page stride is smaller than one page payload")
    _require_16_byte_records(
        cache,
        name="kv_cache",
        row_stride=int(cache.stride(0)),
    )
    _storage_bounds(cache, name="kv_cache")
    return cache


def _validate_scratch_subview(
    *,
    name: str,
    tensor: torch.Tensor | None,
    storage: torch.Tensor,
    offset_bytes: int | None,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if offset_bytes is None:
        if tensor is not None:
            raise ValueError(f"dense MLA scratch {name} must be None for this layout")
        return
    view = _require_tensor(name, tensor)
    if (
        view.dtype != dtype
        or view.device != device
        or tuple(view.shape) != shape
        or not view.is_contiguous()
    ):
        raise ValueError(
            f"dense MLA scratch {name} does not match planned layout "
            f"(expected {shape} {dtype} on {device})"
        )
    if _is_fake_tensor(view) or _is_fake_tensor(storage):
        if (
            not (_is_fake_tensor(view) and _is_fake_tensor(storage))
            or _fake_storage_key(view) != _fake_storage_key(storage)
            or _tensor_byte_offset(view)
            != _tensor_byte_offset(storage) + int(offset_bytes)
        ):
            raise ValueError(
                f"dense MLA scratch {name} pointer does not match planned scratch offset"
            )
    else:
        expected_ptr = int(storage.data_ptr()) + int(offset_bytes)
        if int(view.data_ptr()) != expected_ptr:
            raise ValueError(
                f"dense MLA scratch {name} pointer does not match planned scratch offset"
            )
    _storage_bounds(view, name=name)


def _expected_layout_for_scratch(scratch: Scratch) -> _ScratchLayout:
    return _compute_scratch_layout(
        max_total_q=scratch.max_total_q,
        num_q_heads=scratch.num_q_heads,
        head_dim=scratch.head_dim,
        v_head_dim=scratch.v_head_dim,
        q_dtype=scratch.q_dtype,
        kv_dtype=scratch.kv_dtype,
        partial_dtype=scratch.partial_dtype,
        num_splits=scratch.num_splits,
        chunks_per_split=scratch.chunks_per_split,
    )


def _scratch_matches_caps(
    scratch: Scratch, expected_caps: Caps, authoritative_layout: _ScratchLayout
) -> bool:
    return (
        scratch.device == expected_caps.device
        and scratch.mode == expected_caps.mode
        and scratch.q_dtype == expected_caps.q_dtype
        and scratch.kv_dtype == expected_caps.kv_dtype
        and scratch.num_q_heads == expected_caps.num_q_heads
        and scratch.page_size == expected_caps.page_size
        and scratch.max_total_q == expected_caps.max_total_q
        and scratch.max_batch == expected_caps.max_batch
        and scratch.max_cache_tokens == expected_caps.max_cache_tokens
        and scratch.max_page_table_width == expected_caps.max_page_table_width
        and scratch.num_cache_pages == expected_caps.num_cache_pages
        and scratch.physical_record_width == expected_caps.physical_record_width
        and scratch.head_dim == expected_caps.head_dim
        and scratch.v_head_dim == expected_caps.v_head_dim
        and scratch.window_size == expected_caps.window_size
        and scratch.causal == expected_caps.causal
        and scratch.partial_dtype == expected_caps.partial_dtype
        and scratch.num_splits == authoritative_layout.num_splits
        and scratch.chunks_per_split == authoritative_layout.chunks_per_split
        and scratch.query_tile == _query_tile(expected_caps)
    )


def _validate_scratch_contract(
    scratch: Scratch,
    storage: torch.Tensor,
    *,
    expected_caps: Caps | None = None,
    expected_layout: _ScratchLayout | None = None,
) -> None:
    if not isinstance(scratch.layout, _ScratchLayout):
        raise TypeError("scratch.layout must be _ScratchLayout")
    _require_exact_bool("scratch.external_lse", scratch.external_lse)
    authoritative_layout = (
        expected_layout
        if expected_layout is not None
        else _expected_layout_for_scratch(scratch)
    )
    if scratch.layout != authoritative_layout:
        raise ValueError(
            "dense MLA scratch.layout does not match authoritative planned layout"
        )
    if expected_caps is not None and not _scratch_matches_caps(
        scratch, expected_caps, authoritative_layout
    ):
        raise ValueError("dense MLA scratch metadata differs from its prepared plan")
    layout = authoritative_layout
    if int(storage.numel()) < layout.nbytes:
        raise ValueError(
            f"dense MLA scratch buffer too small: need {layout.nbytes}, "
            f"got {int(storage.numel())}"
        )
    _validate_scratch_subview(
        name="partial_output",
        tensor=scratch.partial_output,
        storage=storage,
        offset_bytes=layout.partial_output_offset_bytes,
        shape=(
            scratch.max_total_q,
            scratch.num_q_heads,
            scratch.num_splits,
            scratch.v_head_dim,
        ),
        dtype=scratch.partial_dtype,
        device=scratch.device,
    )
    _validate_scratch_subview(
        name="partial_lse",
        tensor=scratch.partial_lse,
        storage=storage,
        offset_bytes=layout.partial_lse_offset_bytes,
        shape=(scratch.max_total_q, scratch.num_q_heads, scratch.num_splits),
        dtype=torch.float32,
        device=scratch.device,
    )
    _validate_scratch_subview(
        name="quantized_q",
        tensor=scratch.quantized_q,
        storage=storage,
        offset_bytes=layout.quantized_q_offset_bytes,
        shape=(scratch.max_total_q, scratch.num_q_heads, scratch.head_dim),
        dtype=_FP8,
        device=scratch.device,
    )
    if not scratch.external_lse:
        _validate_scratch_subview(
            name="final_lse",
            tensor=scratch.final_lse,
            storage=storage,
            offset_bytes=layout.final_lse_offset_bytes,
            shape=(scratch.max_total_q, scratch.num_q_heads),
            dtype=torch.float32,
            device=scratch.device,
        )


def _validate_binding(
    *,
    scratch: Scratch,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    output: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_scale: torch.Tensor | None,
    q_scale: torch.Tensor | None,
    sm_scale: float,
    active_splits: int,
    raw_q: torch.Tensor | None = None,
    revalidating: bool = False,
    expected_caps: Caps | None = None,
    expected_layout: _ScratchLayout | None = None,
    existing_query_quant: static_fp8_quant.Binding | None = None,
    disjoint_cache: list[object] | None = None,
) -> Binding:
    q = _require_tensor("q", q)
    output = _require_tensor("output", output)
    page_table = _require_tensor("page_table", page_table)
    cache_seqlens = _require_tensor("cache_seqlens", cache_seqlens)
    cu_seqlens_q = _require_tensor("cu_seqlens_q", cu_seqlens_q)
    storage = _require_tensor("scratch", scratch.shared_scratch)
    final_lse = _require_tensor("final_lse", scratch.final_lse)

    if q.ndim != 3 or tuple(q.shape[1:]) != (
        scratch.num_q_heads,
        scratch.head_dim,
    ):
        raise ValueError(
            "q must have shape "
            f"[total_q,{scratch.num_q_heads},{scratch.head_dim}], got {tuple(q.shape)}"
        )
    expected_q_dtype = scratch.kv_dtype if revalidating else scratch.q_dtype
    if q.dtype != expected_q_dtype:
        raise TypeError(
            f"q dtype {q.dtype} does not match planned query dtype {expected_q_dtype}"
        )
    if q.device != scratch.device:
        raise ValueError("q device does not match dense MLA plan")
    if not 1 <= int(q.shape[0]) <= scratch.max_total_q:
        raise ValueError("q rows exceed planned capacity")
    if int(q.stride(2)) != 1 or int(q.stride(1)) != scratch.head_dim:
        raise ValueError("q requires contiguous absorbed head records")
    if int(q.stride(0)) < scratch.num_q_heads * scratch.head_dim:
        raise ValueError("q row stride overlaps absorbed head records")
    if (
        not revalidating
        and scratch.q_dtype != scratch.kv_dtype
        and int(q.shape[0]) > 1
        and int(q.stride(0)) != scratch.num_q_heads * scratch.head_dim
    ):
        raise ValueError("mixed BF16/E4M3 dense MLA requires contiguous query rows")
    _require_16_byte_records(
        q,
        name="q",
        row_stride=int(q.stride(0)),
    )
    _storage_bounds(q, name="q")

    cache = _rank3_cache(kv_cache, scratch=scratch)
    if output.ndim != 3 or tuple(output.shape) != (
        int(q.shape[0]),
        scratch.num_q_heads,
        scratch.v_head_dim,
    ):
        raise ValueError(
            "output must have shape "
            f"{(int(q.shape[0]), scratch.num_q_heads, scratch.v_head_dim)}, "
            f"got {tuple(output.shape)}"
        )
    if output.dtype != torch.bfloat16 or output.device != scratch.device:
        raise TypeError("output must be BF16 on the plan device")
    if int(output.stride(2)) != 1 or int(output.stride(1)) != scratch.v_head_dim:
        raise ValueError("output requires contiguous latent head records")
    if int(output.stride(0)) < scratch.num_q_heads * scratch.v_head_dim:
        raise ValueError("output row stride overlaps latent head records")
    _require_16_byte_records(
        output,
        name="output",
        row_stride=int(output.stride(0)),
    )
    _storage_bounds(output, name="output")

    if (
        storage.dtype != torch.uint8
        or storage.device != scratch.device
        or not storage.is_contiguous()
        or not _tensor_alignment_ok(storage, 16)
    ):
        raise ValueError("dense MLA scratch must be contiguous 16-byte aligned uint8")
    _storage_bounds(storage, name="scratch")
    _validate_scratch_contract(
        scratch,
        storage,
        expected_caps=expected_caps,
        expected_layout=expected_layout,
    )

    if (
        final_lse.dtype != torch.float32
        or final_lse.device != scratch.device
        or tuple(final_lse.shape) != (scratch.max_total_q, scratch.num_q_heads)
        or not final_lse.is_contiguous()
        or not _tensor_alignment_ok(final_lse, 4)
    ):
        raise ValueError(
            "dense MLA LSE output must be contiguous FP32 at the planned query and head capacities"
        )
    _storage_bounds(final_lse, name="lse_output")

    batch = int(cache_seqlens.shape[0]) if cache_seqlens.ndim == 1 else -1
    if not 1 <= batch <= scratch.max_batch:
        raise ValueError("cache_seqlens batch exceeds planned capacity")
    for name, tensor, shape in (
        ("cache_seqlens", cache_seqlens, (batch,)),
        ("cu_seqlens_q", cu_seqlens_q, (batch + 1,)),
    ):
        if tensor.dtype != torch.int32 or tuple(tensor.shape) != shape:
            raise TypeError(f"{name} must be contiguous int32 with shape {shape}")
        if tensor.device != scratch.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on the plan device")
        if not _tensor_alignment_ok(tensor, 4):
            raise ValueError(f"{name} must be 4-byte aligned")
        _storage_bounds(tensor, name=name)
    if (
        page_table.ndim != 2
        or int(page_table.shape[0]) != batch
        or not 1 <= int(page_table.shape[1]) <= scratch.max_page_table_width
    ):
        raise ValueError(
            "page_table must have shape [batch, 1<=width<=max_page_table_width]"
        )
    if page_table.dtype != torch.int32:
        raise TypeError("page_table must be torch.int32")
    if page_table.device != scratch.device or not page_table.is_contiguous():
        raise ValueError("page_table must be contiguous on the plan device")
    if not _tensor_alignment_ok(page_table, 4):
        raise ValueError("page_table must be 4-byte aligned")
    _storage_bounds(page_table, name="page_table")

    kv_scale_raw = _validate_scalar(
        kv_scale,
        name="kv_scale",
        device=scratch.device,
        required=cache.dtype == _FP8,
    )
    q_scale_raw = _validate_scalar(
        q_scale,
        name="q_scale",
        device=scratch.device,
        required=cache.dtype == _FP8,
    )
    if cache.dtype != _FP8 and (kv_scale_raw is not None or q_scale_raw is not None):
        raise ValueError("BF16 dense MLA does not accept quantization scales")

    sm_scale = _validate_sm_scale(sm_scale)
    active_splits = _require_exact_int("active_splits", active_splits)
    if not 1 <= active_splits <= scratch.num_splits:
        raise ValueError(
            "active_splits must be in the planned range "
            f"[1, {scratch.num_splits}], got {active_splits}"
        )

    # Check aliasing and autograd contracts on raw caller tensors before any .detach().
    # Restrict the writable scratch span to the planned dense MLA prefix so callers
    # that carve disjoint peer operands from a larger arena remain valid.
    dense_scratch = storage.narrow(0, 0, scratch.layout.nbytes)
    q_for_checks = raw_q if raw_q is not None else q
    all_operands: list[tuple[str, torch.Tensor]] = [
        ("q", q_for_checks),
        ("kv_cache", cache),
        ("output", output),
        ("page_table", page_table),
        ("cache_seqlens", cache_seqlens),
        ("cu_seqlens_q", cu_seqlens_q),
        ("scratch", dense_scratch),
    ]
    if kv_scale_raw is not None:
        all_operands.append(("kv_scale", kv_scale_raw))
    if q_scale_raw is not None:
        all_operands.append(("q_scale", q_scale_raw))
    writable: list[tuple[str, torch.Tensor]] = [
        ("output", output),
        ("scratch", dense_scratch),
    ]
    if scratch.external_lse:
        all_operands.append(("lse_output", final_lse))
        writable.append(("lse_output", final_lse))
    writable_tuple = tuple(writable)
    all_operands_tuple = tuple(all_operands)
    snapshot = _disjoint_snapshot(writable_tuple, all_operands_tuple)
    _check_disjoint_cached(
        disjoint_cache,
        snapshot,
        lambda: _check_writable_disjoint(writable_tuple, all_operands_tuple),
    )
    autograd_writable = list(writable)
    autograd_all = list(all_operands)
    if not scratch.external_lse:
        autograd_writable.append(("final_lse", final_lse))
        autograd_all.append(("final_lse", final_lse))
    for sub_name, sub_tensor in (
        ("partial_output", scratch.partial_output),
        ("partial_lse", scratch.partial_lse),
        ("quantized_q", scratch.quantized_q),
    ):
        if sub_tensor is not None:
            autograd_writable.append((sub_name, sub_tensor))
            autograd_all.append((sub_name, sub_tensor))
    if raw_q is not None:
        autograd_writable.append(("native_q", q))
        autograd_all.append(("native_q", q))
    if existing_query_quant is not None:
        autograd_writable.append(("query_quant.output", existing_query_quant.output))
        autograd_all.append(("query_quant.output", existing_query_quant.output))
        autograd_all.append(("query_quant.source", existing_query_quant.source))
        autograd_all.append(("query_quant.scale", existing_query_quant.scale))
    _check_autograd_contract(
        tuple(autograd_writable),
        tuple(autograd_all),
        check_inference_mutation=revalidating,
    )
    if revalidating:
        return None

    query_quant = None
    native_q = q
    if q.dtype != cache.dtype:
        if scratch.quantized_q is None:
            raise RuntimeError("dense MLA query quantization scratch is missing")
        if q_scale_raw is None:
            raise RuntimeError("dense MLA query quantization scale is missing")
        native_q = scratch.quantized_q[: int(q.shape[0])]
        query_quant = static_fp8_quant.bind(
            source=q,
            output=native_q,
            scale=q_scale_raw,
            max_numel=(scratch.max_total_q * scratch.num_q_heads * scratch.head_dim),
        )
        autograd_writable.append(("native_q", native_q))
        autograd_all.append(("native_q", native_q))
        autograd_writable.append(("query_quant.output", query_quant.output))
        autograd_all.append(("query_quant.output", query_quant.output))
        autograd_all.append(("query_quant.source", query_quant.source))
        autograd_all.append(("query_quant.scale", query_quant.scale))
    source_q = q if q.dtype != cache.dtype else raw_q
    binding = Binding(
        scratch=scratch,
        q=native_q,
        kv_cache=cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        kv_scale=kv_scale_raw,
        q_scale=q_scale_raw,
        sm_scale=sm_scale,
        active_splits=active_splits,
        query_quant=query_quant,
        source_q=source_q,
        _disjoint_cache=[snapshot],
    )
    _populate_binding_validation_cache(
        binding,
        autograd_writable=tuple(autograd_writable),
        autograd_all=tuple(autograd_all),
    )
    return binding


def _binding_tracked_tensors(binding: Binding) -> tuple[torch.Tensor | None, ...]:
    scratch = binding.scratch
    qq = binding.query_quant
    return (
        binding.q,
        binding.kv_cache,
        binding.output,
        binding.page_table,
        binding.cache_seqlens,
        binding.cu_seqlens_q,
        binding.kv_scale,
        binding.q_scale,
        scratch.shared_scratch,
        scratch.final_lse,
        scratch.partial_output,
        scratch.partial_lse,
        scratch.quantized_q,
        binding.source_q,
        None if qq is None else qq.source,
        None if qq is None else qq.output,
        None if qq is None else qq.scale,
    )


def _capture_tensor_entry(tensor: torch.Tensor | None) -> object:
    if tensor is None:
        return None
    is_fake = _is_fake_tensor(tensor)
    if is_fake:
        loc0 = _fake_storage_key(tensor)
        loc1 = _tensor_byte_offset(tensor)
    else:
        loc0 = tensor.data_ptr()
        loc1 = 0
    return (
        tensor,
        is_fake,
        loc0,
        loc1,
        tensor.untyped_storage().nbytes(),
        tensor.shape,
        tensor.stride(),
        tensor.storage_offset(),
        tensor.dtype,
        tensor.device,
        tensor.layout,
    )


def _populate_binding_validation_cache(
    binding: Binding,
    *,
    autograd_writable: tuple[tuple[str, torch.Tensor], ...],
    autograd_all: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    tracked = _binding_tracked_tensors(binding)
    all_plain = all(t is None or type(t) is torch.Tensor for t in tracked)
    if all_plain:
        snap = tuple(_capture_tensor_entry(t) for t in tracked)
    else:
        with torch._C.DisableTorchFunctionSubclass():
            snap = tuple(_capture_tensor_entry(t) for t in tracked)
    meta = (
        binding.scratch,
        binding.sm_scale,
        binding.active_splits,
        binding.query_quant,
        binding.source_q,
        all_plain,
    )
    object.__setattr__(binding, "_validated_snapshot", snap)
    object.__setattr__(binding, "_validated_meta", meta)
    object.__setattr__(binding, "_autograd_writable", autograd_writable)
    object.__setattr__(binding, "_autograd_all", autograd_all)


def _tensor_entry_matches(tensor: torch.Tensor | None, entry: object) -> bool:
    if entry is None:
        return tensor is None
    if tensor is None:
        return False
    (
        orig,
        is_fake,
        loc0,
        loc1,
        nbytes,
        shape,
        stride,
        offset,
        dtype,
        dev,
        layout,
    ) = entry
    if tensor is not orig:
        return False
    cur_fake = _is_fake_tensor(tensor)
    if cur_fake != is_fake:
        return False
    if cur_fake:
        if _fake_storage_key(tensor) != loc0 or _tensor_byte_offset(tensor) != loc1:
            return False
    elif tensor.data_ptr() != loc0:
        return False
    return (
        tensor.untyped_storage().nbytes() == nbytes
        and tensor.shape == shape
        and tensor.stride() == stride
        and tensor.storage_offset() == offset
        and tensor.dtype is dtype
        and tensor.device == dev
        and tensor.layout is layout
        and not tensor.is_neg()
        and not tensor.is_conj()
    )


def _binding_fast_path_matches(
    binding: Binding,
    *,
    expected_caps: Caps | None,
    expected_layout: _ScratchLayout | None,
) -> bool:
    snap = binding._validated_snapshot
    meta = binding._validated_meta
    if (
        snap is None
        or meta is None
        or binding._autograd_writable is None
        or binding._autograd_all is None
    ):
        return False
    orig_scratch, orig_sm_scale, orig_splits, orig_qq, orig_src_q, all_plain = meta
    if (
        binding.scratch is not orig_scratch
        or type(binding.sm_scale) is not float
        or binding.sm_scale != orig_sm_scale
        or type(binding.active_splits) is not int
        or binding.active_splits != orig_splits
        or binding.query_quant is not orig_qq
        or binding.source_q is not orig_src_q
    ):
        return False
    if expected_layout is not None and binding.scratch.layout != expected_layout:
        return False
    if expected_caps is not None and not _scratch_matches_caps(
        binding.scratch,
        expected_caps,
        expected_layout if expected_layout is not None else binding.scratch.layout,
    ):
        return False
    tracked = _binding_tracked_tensors(binding)
    if len(tracked) != len(snap):
        return False
    if all_plain:
        return all(_tensor_entry_matches(t, e) for t, e in zip(tracked, snap))
    with torch._C.DisableTorchFunctionSubclass():
        return all(_tensor_entry_matches(t, e) for t, e in zip(tracked, snap))


def revalidate_binding(
    binding: Binding,
    *,
    expected_caps: Caps | None = None,
    expected_layout: _ScratchLayout | None = None,
) -> bool:
    """Re-validate a runtime Binding before kernel launch (catches post-bind mutation).

    Returns ``True`` when the cached geometry snapshot matched (fast path) and
    ``False`` when full revalidation ran.
    """
    if not isinstance(binding, Binding):
        raise TypeError("binding must be dense_mla._scratch.Binding")
    if not isinstance(binding.scratch, Scratch):
        raise TypeError("binding.scratch must be dense_mla.Scratch")
    if _binding_fast_path_matches(
        binding,
        expected_caps=expected_caps,
        expected_layout=expected_layout,
    ):
        _check_autograd_contract(
            binding._autograd_writable,
            binding._autograd_all,
            check_inference_mutation=True,
        )
        return True
    scratch = binding.scratch
    raw_q: torch.Tensor | None = None
    if scratch.q_dtype != scratch.kv_dtype:
        if binding.query_quant is None:
            raise ValueError("mixed BF16/E4M3 dense MLA binding is missing query_quant")
        if scratch.quantized_q is None:
            raise RuntimeError("dense MLA query quantization scratch is missing")
        raw_q = _require_tensor(
            "q",
            binding.source_q
            if binding.source_q is not None
            else binding.query_quant.source,
        )
        if raw_q.dtype != scratch.q_dtype or raw_q.device != scratch.device:
            raise ValueError("query_quant source does not match plan query contract")
        if tuple(raw_q.shape) != tuple(binding.q.shape) or not raw_q.is_contiguous():
            raise ValueError("mixed BF16/E4M3 dense MLA requires contiguous query rows")
        _require_16_byte_records(raw_q, name="q", row_stride=int(raw_q.stride(0)))
        _storage_bounds(raw_q, name="q")
        if (
            not _same_tensor_address(raw_q, binding.query_quant.source)
            or tuple(binding.query_quant.source.shape) != tuple(raw_q.shape)
            or binding.query_quant.source.dtype != raw_q.dtype
            or binding.query_quant.source.device != raw_q.device
        ):
            raise ValueError(
                "mixed BF16/E4M3 dense MLA source_q differs from query_quant.source"
            )
        _storage_bounds(binding.query_quant.source, name="query_quant.source")
        if (
            type(binding.query_quant.max_numel) is not int
            or not 0
            < binding.query_quant.max_numel
            <= static_fp8_quant._MAX_QUANT_NUMEL
            or raw_q.numel() > binding.query_quant.max_numel
        ):
            raise ValueError(
                "mixed BF16/E4M3 dense MLA query_quant.max_numel is out of bounds"
            )
        expected_q_slice = scratch.quantized_q[: int(binding.q.shape[0])]
        if (
            not _same_tensor_address(binding.q, expected_q_slice)
            or not _same_tensor_address(binding.query_quant.output, expected_q_slice)
            or tuple(binding.query_quant.output.shape) != tuple(binding.q.shape)
        ):
            raise ValueError(
                "mixed BF16/E4M3 dense MLA binding.q must match scratch.quantized_q"
            )
        _storage_bounds(binding.query_quant.output, name="query_quant.output")
        if (
            binding.q_scale is None
            or not _same_tensor_address(binding.query_quant.scale, binding.q_scale)
            or binding.query_quant.scale.dtype != binding.q_scale.dtype
            or binding.query_quant.scale.device != binding.q_scale.device
        ):
            raise ValueError(
                "mixed BF16/E4M3 dense MLA query_quant.scale differs from binding.q_scale"
            )
        _storage_bounds(binding.query_quant.scale, name="query_quant.scale")
    elif binding.query_quant is not None:
        raise ValueError(
            "matching-precision dense MLA binding must not carry query_quant"
        )
    _validate_binding(
        scratch=scratch,
        q=binding.q,
        kv_cache=binding.kv_cache,
        output=binding.output,
        page_table=binding.page_table,
        cache_seqlens=binding.cache_seqlens,
        cu_seqlens_q=binding.cu_seqlens_q,
        kv_scale=binding.kv_scale,
        q_scale=binding.q_scale,
        sm_scale=binding.sm_scale,
        active_splits=binding.active_splits,
        raw_q=raw_q,
        revalidating=True,
        expected_caps=expected_caps,
        expected_layout=expected_layout,
        existing_query_quant=binding.query_quant,
        disjoint_cache=binding._disjoint_cache,
    )
    return False


def _materialize(
    caps: Caps,
    scratch_storage: torch.Tensor,
    layout: _ScratchLayout,
    *,
    lse_output: torch.Tensor | None = None,
) -> Scratch:
    partial_output = None
    partial_lse = None
    if layout.num_splits > 1:
        assert layout.partial_output_offset_bytes is not None
        assert layout.partial_lse_offset_bytes is not None
        partial_output, _ = materialize_scratch_view(
            scratch_storage,
            offset_bytes=layout.partial_output_offset_bytes,
            shape=(
                caps.max_total_q,
                caps.num_q_heads,
                layout.num_splits,
                caps.v_head_dim,
            ),
            dtype=caps.partial_dtype,
        )
        partial_lse, _ = materialize_scratch_view(
            scratch_storage,
            offset_bytes=layout.partial_lse_offset_bytes,
            shape=(caps.max_total_q, caps.num_q_heads, layout.num_splits),
            dtype=torch.float32,
        )
    final_lse, _ = materialize_scratch_view(
        scratch_storage,
        offset_bytes=layout.final_lse_offset_bytes,
        shape=(caps.max_total_q, caps.num_q_heads),
        dtype=torch.float32,
    )
    external_lse = False
    if lse_output is not None:
        lse_output = _require_tensor("lse_output", lse_output)
        if (
            lse_output.dtype != torch.float32
            or lse_output.device != caps.device
            or lse_output.shape != final_lse.shape
            or not lse_output.is_contiguous()
        ):
            raise ValueError(
                "dense MLA LSE output must be contiguous FP32 at the planned query and head capacities"
            )
        final_lse = lse_output
        external_lse = True
    quantized_q = None
    if layout.quantized_q_offset_bytes is not None:
        quantized_q, _ = materialize_scratch_view(
            scratch_storage,
            offset_bytes=layout.quantized_q_offset_bytes,
            shape=(caps.max_total_q, caps.num_q_heads, caps.head_dim),
            dtype=_FP8,
        )
    query_tile = _query_tile(caps)
    return Scratch(
        shared_scratch=scratch_storage,
        device=caps.device,
        mode=caps.mode,
        q_dtype=caps.q_dtype,
        kv_dtype=caps.kv_dtype,
        num_q_heads=caps.num_q_heads,
        page_size=caps.page_size,
        max_total_q=caps.max_total_q,
        max_batch=caps.max_batch,
        max_cache_tokens=caps.max_cache_tokens,
        max_page_table_width=caps.max_page_table_width,
        num_cache_pages=caps.num_cache_pages,
        physical_record_width=caps.physical_record_width,
        head_dim=caps.head_dim,
        v_head_dim=caps.v_head_dim,
        window_size=caps.window_size,
        causal=caps.causal,
        num_splits=layout.num_splits,
        chunks_per_split=layout.chunks_per_split,
        query_tile=query_tile,
        use_cuda_graph=caps.use_cuda_graph,
        partial_dtype=caps.partial_dtype,
        partial_output=partial_output,
        partial_lse=partial_lse,
        final_lse=final_lse,
        quantized_q=quantized_q,
        layout=layout,
        external_lse=external_lse,
    )


def _extract_scratch_tensor(
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    specs: tuple[ScratchBufferSpec, ...],
) -> torch.Tensor:
    spec = specs[0]
    if isinstance(scratch, torch.Tensor):
        candidate = scratch
    elif isinstance(scratch, Mapping):
        if spec.name not in scratch:
            raise KeyError(f"scratch mapping is missing {spec.name!r}")
        candidate = scratch[spec.name]
    else:
        if len(scratch) != 1:
            raise ValueError(
                f"scratch sequence must contain exactly one tensor, got {len(scratch)}"
            )
        candidate = scratch[0]
    if not _is_fake_tensor(candidate):
        return scratch_tensor(scratch, specs, owner="dense MLA")
    if candidate.dtype != spec.dtype:
        raise TypeError(
            f"{spec.name} scratch must have dtype {spec.dtype}, got {candidate.dtype}"
        )
    if candidate.device != spec.device:
        raise ValueError(
            f"{spec.name} scratch device {candidate.device} does not match {spec.device}"
        )
    if int(candidate.numel()) < int(spec.shape[0]):
        raise ValueError(
            f"{spec.name} scratch has {int(candidate.numel())} bytes, requires {int(spec.shape[0])}"
        )
    if not candidate.is_contiguous():
        raise ValueError(f"{spec.name} scratch must be contiguous")
    if spec.alignment > 1 and not _tensor_alignment_ok(candidate, spec.alignment):
        raise ValueError(
            f"{spec.name} scratch must start at a {spec.alignment}-byte aligned offset"
        )
    return candidate.reshape(-1)


@dataclass(frozen=True)
class Plan:
    caps: Caps
    layout: _ScratchLayout
    _scratch_specs: tuple[ScratchBufferSpec, ...]

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    @property
    def num_splits(self) -> int:
        return int(self.layout.num_splits)

    @property
    def query_tile(self) -> int:
        return _query_tile(self.caps)

    @property
    def chunks_per_split(self) -> int:
        return int(self.layout.chunks_per_split)

    def bind(
        self,
        *,
        scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        kv_scale: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        sm_scale: float = K3_SM_SCALE,
        active_splits: int | None = None,
        lse_output: torch.Tensor | None = None,
    ) -> Binding:
        storage = _extract_scratch_tensor(
            scratch,
            self._scratch_specs,
        )
        scratch_views = _materialize(
            self.caps, storage, self.layout, lse_output=lse_output
        )
        return _validate_binding(
            scratch=scratch_views,
            q=q,
            kv_cache=kv_cache,
            output=output,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            kv_scale=kv_scale,
            q_scale=q_scale,
            sm_scale=sm_scale,
            active_splits=(
                self.num_splits
                if active_splits is None
                else _require_exact_int("active_splits", active_splits)
            ),
        )


def plan_dense_mla_scratch(
    caps: Caps,
    *,
    num_splits: int | None = None,
) -> Plan:
    layout = _dense_mla_scratch_layout(caps, num_splits=num_splits)
    return Plan(
        caps=caps,
        layout=layout,
        _scratch_specs=(
            scratch_buffer_spec(
                "dense_mla.scratch",
                nbytes=layout.nbytes,
                device=caps.device,
                alignment=16,
            ),
        ),
    )


__all__ = [
    "Binding",
    "Caps",
    "Plan",
    "Scratch",
    "plan_dense_mla_scratch",
    "revalidate_binding",
]
