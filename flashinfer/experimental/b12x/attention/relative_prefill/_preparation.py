"""Prepared SM120 4D-TMA relative prefill attention: declaration, compilation, execution."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import numbers
import weakref

import cutlass
import torch
from cutlass import Float32
from torch._subclasses.fake_tensor import FakeTensor

from b12x._lib.compile_plan import (
    _RETAINED_PROGRAMS,
    attach_programs,
    load_programs,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream, get_active_sm_count
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation.types import current_plan

from .._shared._relative_prep import (
    compile_key,
    fake_operand,
    kernel_operand,
    make_dummy_part,
    relative_scratch_specs,
    validate_and_normalize_sink,
    validate_operand,
)
from ._tuning import (
    TUNING,
    RelativePrefillConfig,
    RelativePrefillQuery,
    _INT32_MAX,
    _max_ragged_slots,
    _require_int,
)

_FORWARD_ID = "attention.relative_prefill.forward"
_MERGE_ID = "attention.relative_prefill.merge"
_COMPILE_VERSION = 9
_FLOAT32_MAX = 3.4028234663852886e38
_LOG2_E = 1.4426950408889634
_FLOAT32_MAX_SM_SCALE = _FLOAT32_MAX / _LOG2_E
_ALIGNED_STRIDE_NAMES = frozenset({"q", "k_cache", "v_cache", "gate", "gated"})
_MAX_CUDA_ORDINAL = 127


def _parse_cuda_device(
    device: object, *, allow_none: bool = False
) -> torch.device | None:
    if device is None:
        if allow_none:
            return None
        raise ValueError("relative_prefill requires a CUDA device, got None")
    if isinstance(device, bool):
        raise TypeError(f"relative_prefill device must not be bool, got {device!r}")
    if isinstance(device, int):
        if device < 0 or device > _MAX_CUDA_ORDINAL:
            raise ValueError(
                f"relative_prefill CUDA device ordinal must be in [0, {_MAX_CUDA_ORDINAL}], got {device}"
            )
        return torch.device("cuda", device)
    if isinstance(device, str):
        if device == "cuda":
            return torch.device("cuda")
        if device.startswith("cuda:"):
            suffix = device[5:]
            if not suffix.isascii() or not suffix.isdigit():
                raise ValueError(
                    f"relative_prefill requires a valid CUDA device, got {device!r}"
                )
            ordinal = int(suffix)
            if ordinal < 0 or ordinal > _MAX_CUDA_ORDINAL:
                raise ValueError(
                    f"relative_prefill CUDA device ordinal must be in [0, {_MAX_CUDA_ORDINAL}], got {device!r}"
                )
            return torch.device("cuda", ordinal)
        raise ValueError(f"relative_prefill requires a CUDA device, got {device!r}")
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"relative_prefill requires a CUDA device, got {device!r}")
        if device.index is not None and (
            device.index < 0 or device.index > _MAX_CUDA_ORDINAL
        ):
            raise ValueError(
                f"relative_prefill CUDA device ordinal must be in [0, {_MAX_CUDA_ORDINAL}], got {device!r}"
            )
        return device
    raise TypeError(
        f"relative_prefill device must be torch.device, str, or int, got {type(device).__name__}"
    )


def _current_plan_or_none() -> Plan | None:
    try:
        return current_plan()
    except RuntimeError:
        return None


def _dlpack_ready_operand(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach() if tensor.requires_grad else tensor


def _validate_softmax_scale(
    softmax_scale: object, head_dim: int, *, allow_none: bool = True
) -> float:
    if softmax_scale is None:
        if not allow_none:
            raise TypeError("softmax_scale must be a real number, got NoneType")
        return float(head_dim**-0.5)
    if isinstance(softmax_scale, bool) or not isinstance(softmax_scale, numbers.Real):
        raise TypeError(
            f"softmax_scale must be a Python real number, got {type(softmax_scale).__name__}"
        )
    try:
        scale = float(softmax_scale)
    except OverflowError as exc:
        raise ValueError(
            f"softmax_scale {softmax_scale!r} overflows finite float32"
        ) from exc
    if not math.isfinite(scale) or scale < 0.0 or scale > _FLOAT32_MAX_SM_SCALE:
        raise ValueError(
            f"softmax_scale must be finite, non-negative, and representable in float32, got {scale!r}"
        )
    return scale


def _real_tensor_device(tensor: torch.Tensor) -> torch.device:
    with torch._C.DisableTorchFunctionSubclass():
        return torch.Tensor.device.__get__(tensor)


def _check_storage_bounds(name: str, tensor: torch.Tensor) -> None:
    if tensor.numel() == 0:
        return
    with torch._C.DisableTorchFunctionSubclass():
        storage_nbytes = int(tensor.untyped_storage().nbytes())
        elem = int(tensor.element_size())
        base_off = int(tensor.storage_offset())
        min_off = base_off
        max_off = base_off
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
            delta = (int(size) - 1) * int(stride)
            if delta < 0:
                min_off += delta
            else:
                max_off += delta
    if min_off < 0 or (max_off + 1) * elem > storage_nbytes:
        raise ValueError(
            f"{name} addressed storage range exceeds backing storage ({storage_nbytes} bytes)"
        )


def _check_concrete_tensor(name: str, tensor: object) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if isinstance(tensor, FakeTensor) or tensor.device.type == "meta":
        raise ValueError(
            f"{name} must be a concrete CUDA tensor, got {type(tensor).__name__} on {tensor.device}"
        )
    real_device = _real_tensor_device(tensor)
    if real_device.type != "cuda":
        raise ValueError(
            f"{name} must be a concrete CUDA tensor, got backing device {real_device}"
        )
    if tensor.device != real_device:
        raise ValueError(
            f"{name} device {tensor.device} disagrees with backing device {real_device}"
        )
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must be a strided tensor, got layout {tensor.layout}")
    if tensor.is_nested:
        raise ValueError(f"{name} must not be a nested tensor")
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError(f"{name} must not have lazy negative or conjugate bits set")
    _check_storage_bounds(name, tensor)
    return tensor


def _check_autograd_contract(
    outputs: tuple[tuple[str, torch.Tensor], ...],
    inputs: tuple[tuple[str, torch.Tensor], ...],
    *,
    check_inference_mutation: bool = True,
) -> None:
    grad_enabled = torch.is_grad_enabled()
    inference_enabled = torch.is_inference_mode_enabled()
    dual_active = getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
    for name, tensor in outputs:
        if tensor.requires_grad:
            raise RuntimeError(f"relative_prefill {name} must not require grad")
        if (
            dual_active
            and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
        ):
            raise RuntimeError(
                f"relative_prefill does not support forward-mode AD dual tensors ({name})"
            )
        if check_inference_mutation and not inference_enabled and tensor.is_inference():
            raise RuntimeError(
                f"relative_prefill cannot mutate inference tensor {name} outside torch.inference_mode()"
            )
    if grad_enabled or dual_active:
        for name, tensor in inputs:
            if grad_enabled and tensor.requires_grad:
                raise RuntimeError(
                    f"relative_prefill does not support autograd for {name}; "
                    "call under torch.no_grad() or torch.inference_mode()"
                )
            if (
                dual_active
                and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None
            ):
                raise RuntimeError(
                    f"relative_prefill does not support forward-mode AD dual tensors ({name})"
                )


def _has_internal_overlap(tensor: torch.Tensor) -> bool:
    if tensor.numel() <= 1:
        return False
    dims = [
        (int(stride), int(size))
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        if size > 1
    ]
    if any(stride <= 0 for stride, _ in dims):
        return True
    dims.sort(key=lambda pair: pair[0])
    max_offset = 0
    monotonic = True
    for stride, size in dims:
        if stride <= max_offset:
            monotonic = False
            break
        max_offset += (size - 1) * stride
    if monotonic:
        return False
    # Exact check for 3-D unit-inner-stride tensors (e.g. gated [T, H, D]) where
    # outer strides may interleave cleanly without monotonic nesting.
    if tensor.ndim == 3 and int(tensor.stride(2)) == 1:
        t_sz, h_sz, d_sz = (
            int(tensor.shape[0]),
            int(tensor.shape[1]),
            int(tensor.shape[2]),
        )
        s0, s1 = int(tensor.stride(0)), int(tensor.stride(1))
        if (t_sz > 1 and s0 < d_sz) or (h_sz > 1 and s1 < d_sz):
            return True
        if t_sz <= 1 or h_sz <= 1:
            return False
        g = math.gcd(s0, s1)
        if g >= d_sz:
            return (s1 // g) < t_sz and (s0 // g) < h_sz
        if min(t_sz, h_sz) <= 65536:
            if t_sz <= h_sz:
                u_max, v_max, su, sv = t_sz, h_sz, s0, s1
            else:
                u_max, v_max, su, sv = h_sz, t_sz, s1, s0
            for u in range(1, u_max):
                target = u * su
                q = target // sv
                if q < v_max and target - q * sv < d_sz:
                    return True
                if q + 1 < v_max and (q + 1) * sv - target < d_sz:
                    return True
            return False
    return True


def _tensor_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    if tensor.numel() == 0:
        return None
    elem = tensor.element_size()
    base = tensor.data_ptr()
    min_off = 0
    max_off = 0
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        delta = (int(size) - 1) * int(stride)
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    return (base + min_off * elem, base + (max_off + 1) * elem)


def _strided_regions_may_overlap(
    base_a: int,
    dims_a: list[tuple[int, int]],
    elem_a: int,
    base_b: int,
    dims_b: list[tuple[int, int]],
    elem_b: int,
) -> bool:
    span_a = sum((sz - 1) * st for sz, st in dims_a) + elem_a
    span_b = sum((sz - 1) * st for sz, st in dims_b) + elem_b
    if base_a + span_a <= base_b or base_b + span_b <= base_a:
        return False
    periods = {st for _, st in dims_a if st > 0} | {st for _, st in dims_b if st > 0}
    for period in periods:
        if any(st % period != 0 for _, st in dims_a if st >= period):
            continue
        if any(st % period != 0 for _, st in dims_b if st >= period):
            continue
        inner_a = sum((sz - 1) * st for sz, st in dims_a if st < period) + elem_a
        inner_b = sum((sz - 1) * st for sz, st in dims_b if st < period) + elem_b
        if inner_a >= period or inner_b >= period:
            continue
        diff = (base_b - base_a) % period
        if inner_a <= diff and diff + inner_b <= period:
            return False
    # Peel a shared largest outer stride when only a bounded number of outer
    # index shifts (k = i_b - i_a) can intersect.
    if dims_a and dims_b and dims_a[0][1] == dims_b[0][1] and dims_a[0][1] > 0:
        outer_stride = dims_a[0][1]
        n_a = dims_a[0][0]
        n_b = dims_b[0][0]
        rest_a = dims_a[1:]
        rest_b = dims_b[1:]
        inner_a = sum((sz - 1) * st for sz, st in rest_a) + elem_a
        inner_b = sum((sz - 1) * st for sz, st in rest_b) + elem_b
        delta = base_b - base_a
        k_lo = max(-(n_a - 1), (-delta - inner_b) // outer_stride + 1)
        k_hi = min(n_b - 1, (inner_a - delta - 1) // outer_stride)
        if k_lo > k_hi:
            return False
        if k_hi - k_lo + 1 <= 4:
            for k in range(k_lo, k_hi + 1):
                if _strided_regions_may_overlap(
                    0, rest_a, elem_a, delta + k * outer_stride, rest_b, elem_b
                ):
                    return True
            return False
    if dims_a and dims_b and dims_a[0][0] * dims_b[0][0] <= 16:
        n_a, st_a = dims_a[0]
        n_b, st_b = dims_b[0]
        rest_a = dims_a[1:]
        rest_b = dims_b[1:]
        for i_a in range(n_a):
            for i_b in range(n_b):
                if _strided_regions_may_overlap(
                    base_a + i_a * st_a,
                    rest_a,
                    elem_a,
                    base_b + i_b * st_b,
                    rest_b,
                    elem_b,
                ):
                    return True
        return False
    return True


def _tensors_may_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    if span_a[1] <= span_b[0] or span_b[1] <= span_a[0]:
        return False
    elem_a = a.element_size()
    elem_b = b.element_size()
    dims_a = sorted(
        (
            (int(sz), int(st) * elem_a)
            for sz, st in zip(a.shape, a.stride(), strict=True)
            if sz > 1
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    dims_b = sorted(
        (
            (int(sz), int(st) * elem_b)
            for sz, st in zip(b.shape, b.stride(), strict=True)
            if sz > 1
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    if any(st < 0 for _, st in dims_a) or any(st < 0 for _, st in dims_b):
        return True
    return _strided_regions_may_overlap(
        a.data_ptr(), dims_a, elem_a, b.data_ptr(), dims_b, elem_b
    )


def _check_no_overlap(
    outputs: tuple[tuple[str, torch.Tensor], ...],
    inputs: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    for name, tensor in outputs:
        if _has_internal_overlap(tensor):
            raise ValueError(
                f"relative_prefill writable tensor {name} must not have internal overlap"
            )
    for i in range(len(outputs)):
        name_a, tensor_a = outputs[i]
        for j in range(i + 1, len(outputs)):
            name_b, tensor_b = outputs[j]
            if _tensors_may_overlap(tensor_a, tensor_b):
                raise ValueError(
                    f"relative_prefill writable tensor {name_a} must not overlap {name_b}"
                )
    for in_name, in_tensor in inputs:
        for out_name, out_tensor in outputs:
            if _tensors_may_overlap(out_tensor, in_tensor):
                raise ValueError(
                    f"relative_prefill writable tensor {out_name} must not overlap {in_name}"
                )


def _bump_version(tensor: torch.Tensor) -> None:
    if not tensor.is_inference():
        torch.autograd.graph.increment_version(tensor)


_FORWARD_OPERANDS = (
    ("q", 3, cutlass.BFloat16, 16),
    ("k_cache", 4, cutlass.Uint8, 16),
    ("v_cache", 4, cutlass.Uint8, 16),
    ("page_table", 2, cutlass.Int32, 4),
    ("lengths", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("bias", 3, cutlass.BFloat16, 2),
    ("gate", 3, cutlass.BFloat16, 8),
    ("sink", 2, cutlass.BFloat16, 2),
    ("gated", 3, cutlass.BFloat16, 8),
    ("o_part", 4, cutlass.Float32, 16),
    ("lse_part", 3, cutlass.Float32, 4),
)

_MERGE_OPERANDS = (
    ("o_part", 4, cutlass.Float32, 16),
    ("lse_part", 3, cutlass.Float32, 4),
    ("lengths", 1, cutlass.Int32, 4),
    ("cu_seqlens_q", 1, cutlass.Int32, 4),
    ("gate", 3, cutlass.BFloat16, 8),
    ("sink", 2, cutlass.BFloat16, 2),
    ("gated", 3, cutlass.BFloat16, 8),
)


def _forward_kernel(query: RelativePrefillQuery, config: RelativePrefillConfig):
    from ._kernel import RelativePrefillKernel

    return RelativePrefillKernel(
        num_q_heads=query.num_q_heads,
        num_kv_heads=query.num_kv_heads,
        head_dim=query.head_dim,
        page_size=query.page_size,
        rel_extent=query.rel_extent,
        window_left=query.window_left,
        q_tile_tokens=config.q_tile_tokens,
        grouped=config.grouped,
        stage_rows=config.stage_rows,
        bn_sub=config.bn_sub,
        num_stages=config.num_stages,
        split_kv=config.split_kv,
        min_stages_per_split=config.min_stages_per_split,
        q_in_smem=config.q_in_smem,
    )


def _merge_kernel(query: RelativePrefillQuery, config: RelativePrefillConfig):
    from ._kernel import RelativePrefillMergeKernel

    return RelativePrefillMergeKernel(
        num_q_heads=query.num_q_heads,
        q_tile_tokens=config.q_tile_tokens,
        stage_rows=config.stage_rows,
        min_stages_per_split=config.min_stages_per_split,
    )


@program_cache(scope="preparation")
def compile_relative_prefill(query_payload, config_payload, ordinal):
    _require_int("ordinal", ordinal)
    if ordinal < 0:
        raise ValueError(f"ordinal must be non-negative, got {ordinal}")
    query = RelativePrefillQuery(**dict(query_payload))
    config = RelativePrefillConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    key = compile_key(TUNING, query, config)
    programs = {}
    with torch.cuda.device(ordinal):
        stream = current_cuda_stream()
        fwd_args = [
            fake_operand(dt, rank, align) for _, rank, dt, align in _FORWARD_OPERANDS
        ]
        programs["forward"] = b12x_compile(
            _forward_kernel(query, config),
            *fwd_args,
            Float32(1.0),
            stream,
            compile_spec=KernelCompileSpec.from_key(_FORWARD_ID, _COMPILE_VERSION, key),
        )
        if config.split_kv:
            merge_args = [
                fake_operand(dt, rank, align) for _, rank, dt, align in _MERGE_OPERANDS
            ]
            programs["merge"] = b12x_compile(
                _merge_kernel(query, config),
                *merge_args,
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    _MERGE_ID, _COMPILE_VERSION, key
                ),
            )
    return programs


def scratch_specs(query: RelativePrefillQuery, config: RelativePrefillConfig, device):
    specs = relative_scratch_specs(
        "relative_prefill",
        split_kv=config.split_kv,
        max_total_q=query.max_total_q,
        num_q_heads=query.num_q_heads,
        max_splits=config.max_splits,
        head_dim=query.head_dim,
        device=device,
    )
    if not specs:
        return specs
    return (
        replace(specs[0], alignment=16),
        replace(specs[1], alignment=4),
    )


def _capture_validated_geometry(
    operands: tuple[torch.Tensor, ...], *, all_plain: bool
) -> tuple[
    tuple[
        torch.Tensor,
        int,
        int,
        torch.Size,
        tuple[int, ...],
        int,
        torch.dtype,
        torch.device,
        torch.layout,
    ],
    ...,
]:
    if all_plain:
        return tuple(
            (
                tensor,
                tensor.data_ptr(),
                tensor.untyped_storage().nbytes(),
                tensor.shape,
                tensor.stride(),
                tensor.storage_offset(),
                tensor.dtype,
                tensor.device,
                tensor.layout,
            )
            for tensor in operands
        )
    with torch._C.DisableTorchFunctionSubclass():
        return tuple(
            (
                tensor,
                tensor.data_ptr(),
                tensor.untyped_storage().nbytes(),
                tensor.shape,
                tensor.stride(),
                tensor.storage_offset(),
                tensor.dtype,
                torch.Tensor.device.__get__(tensor),
                tensor.layout,
            )
            for tensor in operands
        )


@dataclass(frozen=True, kw_only=True)
class Binding:
    plan: Plan
    q: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    page_table: torch.Tensor
    lengths: torch.Tensor
    cu_seqlens_q: torch.Tensor
    bias: torch.Tensor
    gate: torch.Tensor
    sink: torch.Tensor
    gated: torch.Tensor
    o_part: torch.Tensor
    lse_part: torch.Tensor
    softmax_scale: float
    _bound_state: object | None = field(default=None, repr=False, compare=False)
    _retained_ref: weakref.ReferenceType | None = field(
        default=None, repr=False, compare=False
    )
    _raw_scratch: tuple[torch.Tensor, ...] = field(
        default=(), repr=False, compare=False
    )
    _raw_sink: torch.Tensor | None = field(default=None, repr=False, compare=False)
    _validated_geometry: (
        tuple[
            tuple[
                torch.Tensor,
                int,
                int,
                torch.Size,
                tuple[int, ...],
                int,
                torch.dtype,
                torch.device,
                torch.layout,
            ],
            ...,
        ]
        | None
    ) = field(default=None, init=False, repr=False, compare=False)
    _validated_scale: float | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _all_plain_tensors: bool = field(
        default=False, init=False, repr=False, compare=False
    )
    _validated_raw_scratch: tuple[torch.Tensor, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _validated_raw_sink: torch.Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _autograd_outputs: tuple[tuple[str, torch.Tensor], ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _autograd_inputs: tuple[tuple[str, torch.Tensor], ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )


@dataclass(frozen=True)
class PreparedRelativePrefill:
    query: RelativePrefillQuery
    config: RelativePrefillConfig
    device: torch.device
    programs: dict
    dummy_part: tuple[torch.Tensor, torch.Tensor]
    _owner_plan_ref: weakref.ReferenceType[Plan] | None = None
    _published_record: list[object] = field(
        default_factory=list, repr=False, compare=False
    )

    def _validate_plan_identity(
        self, plan: object, label: str, *, binding: Binding | None = None
    ) -> tuple[bool, bool]:
        if not isinstance(plan, Plan):
            raise TypeError(f"{label} must be a Plan, got {type(plan).__name__}")
        if (
            plan.component_id != "attention.relative_prefill"
            or plan.query != self.query
        ):
            raise ValueError(
                f"{label} does not match this prepared relative_prefill state"
            )
        owner_plan = None if self._owner_plan_ref is None else self._owner_plan_ref()
        if self._owner_plan_ref is not None and plan is not owner_plan:
            raise ValueError(
                f"{label} does not match this prepared relative_prefill state"
            )
        if (
            binding is not None
            and binding._bound_state is not None
            and binding._bound_state is not self
        ):
            raise ValueError(
                f"{label} binding belongs to a different prepared relative_prefill state"
            )
        prepared = plan._prepared
        is_installed = (
            prepared is not None and not prepared.closed and prepared.state is self
        )
        if is_installed and not self._published_record:
            self._published_record.append(weakref.ref(prepared))
        if self._published_record:
            if not is_installed:
                raise ValueError(
                    f"{label} does not match this prepared relative_prefill state"
                )
            return True, False
        if (
            binding is not None
            and binding._retained_ref is not None
            and binding._retained_ref() is None
        ):
            raise ValueError(f"{label} binding retained preparation scope has expired")
        in_plan_scope = owner_plan is plan and _current_plan_or_none() is plan
        if in_plan_scope:
            return False, True
        if (
            binding is not None
            and owner_plan is plan
            and binding._bound_state is self
            and binding._retained_ref is not None
            and binding._retained_ref() is not None
        ):
            return False, True
        raise ValueError(f"{label} does not match this prepared relative_prefill state")

    def _validate_and_view_scratch(
        self, scratch
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        query, cfg = self.query, self.config
        if not cfg.split_kv:
            if scratch is not None:
                if isinstance(scratch, (str, bytes, torch.Tensor)):
                    raise TypeError(
                        "non-split relative_prefill expects an empty scratch sequence or None"
                    )
                if len(tuple(scratch)) != 0:
                    raise ValueError("non-split relative_prefill expects empty scratch")
            return self.dummy_part[0], self.dummy_part[1], ()
        if scratch is None or isinstance(scratch, (str, bytes, torch.Tensor)):
            raise TypeError(
                "split relative_prefill requires a sequence of two scratch tensors"
            )
        buffers = tuple(scratch)
        if len(buffers) != 2:
            raise ValueError("split relative_prefill binds two scratch buffers")
        specs = scratch_specs(query, cfg, self.device)
        names = ("o_part", "lse_part")
        aligns = (16, 4)
        viewed: list[torch.Tensor] = []
        raw_outputs: list[tuple[str, torch.Tensor]] = []
        for name, buf, spec, align in zip(names, buffers, specs, aligns, strict=True):
            buf_t = _check_concrete_tensor(name, buf)
            if buf_t.device != self.device:
                raise ValueError(
                    f"{name} scratch must be on {self.device}, got {buf_t.device}"
                )
            if buf_t.dtype not in (torch.uint8, torch.float32):
                raise ValueError(
                    f"{name} scratch must have dtype uint8 or float32, got {buf_t.dtype}"
                )
            if not buf_t.is_contiguous():
                raise ValueError(f"{name} scratch must be contiguous")
            expected_nbytes = math.prod(spec.shape) * 4
            if buf_t.nbytes != expected_nbytes:
                raise ValueError(
                    f"{name} scratch must be {expected_nbytes} bytes, got {buf_t.nbytes}"
                )
            if buf_t.data_ptr() % align:
                raise ValueError(f"{name} scratch must be {align}-byte aligned")
            raw_outputs.append((name, buf_t))
        # Validate autograd/dual semantics on raw scratch buffers before viewing;
        # inference-tensor mutation is enforced at run() so session bind callbacks
        # running under torch.inference_mode(False) can bind preallocated inference buffers.
        _check_autograd_contract(tuple(raw_outputs), (), check_inference_mutation=False)
        for (_, buf_t), spec in zip(raw_outputs, specs, strict=True):
            viewed.append(buf_t.reshape(-1).view(torch.float32).view(spec.shape))
        return viewed[0], viewed[1], buffers

    def _validate_operands(
        self,
        *,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        bias: torch.Tensor,
        gate: torch.Tensor,
        sink: torch.Tensor,
        gated: torch.Tensor,
        o_part: torch.Tensor,
        lse_part: torch.Tensor,
        softmax_scale: float | None,
        normalize_sink: bool,
        allow_none_scale: bool,
        check_inference_mutation: bool,
        raw_scratch: tuple[torch.Tensor, ...] = (),
        raw_sink: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        query, cfg = self.query, self.config
        scale = _validate_softmax_scale(
            softmax_scale, query.head_dim, allow_none=allow_none_scale
        )

        q = _check_concrete_tensor("q", q)
        k_cache = _check_concrete_tensor("k_cache", k_cache)
        v_cache = _check_concrete_tensor("v_cache", v_cache)
        page_table = _check_concrete_tensor("page_table", page_table)
        lengths = _check_concrete_tensor("lengths", lengths)
        cu_seqlens_q = _check_concrete_tensor("cu_seqlens_q", cu_seqlens_q)
        bias = _check_concrete_tensor("bias", bias)
        gate = _check_concrete_tensor("gate", gate)
        sink = _check_concrete_tensor("sink", sink)
        gated = _check_concrete_tensor("gated", gated)
        o_part = _check_concrete_tensor("o_part", o_part)
        lse_part = _check_concrete_tensor("lse_part", lse_part)

        if lengths.ndim != 1:
            raise ValueError(f"lengths must be 1-D, got rank {lengths.ndim}")
        batch = int(lengths.shape[0])
        if not 0 < batch <= query.max_batch:
            raise ValueError(
                f"batch {batch} exceeds planned max_batch {query.max_batch}"
            )
        if tuple(cu_seqlens_q.shape) != (batch + 1,):
            raise ValueError("cu_seqlens_q shape disagrees with lengths")
        if query.window_left < 0 and (
            page_table.ndim != 2
            or page_table.shape[0] != batch
            or page_table.shape[1] < 1
        ):
            raise ValueError("page_table shape disagrees with lengths")

        if q.ndim != 3:
            raise ValueError(f"q must be 3-D, got rank {q.ndim}")
        total_q = int(q.shape[0])
        if not 0 < total_q <= query.max_total_q:
            raise ValueError(f"q rows {total_q} must be in [1, {query.max_total_q}]")
        if tuple(q.shape[1:]) != (query.num_q_heads, query.head_dim):
            raise ValueError(
                f"q trailing shape must be ({query.num_q_heads}, {query.head_dim}), got {tuple(q.shape[1:])}"
            )
        if tuple(gate.shape) != tuple(q.shape):
            raise ValueError(
                f"gate shape {tuple(gate.shape)} must match q shape {tuple(q.shape)}"
            )
        if tuple(gated.shape) != tuple(q.shape):
            raise ValueError(
                f"gated shape {tuple(gated.shape)} must match q shape {tuple(q.shape)}"
            )
        # The kernel reads bias[:, :, :caps.rel_extent] for distances 0 <= d < rel_extent
        # while permitting wider backing tables.
        if (
            bias.ndim != 3
            or tuple(bias.shape[:2]) != (total_q, query.num_q_heads)
            or bias.shape[2] < query.rel_extent
        ):
            raise ValueError(
                f"bias must have shape ({total_q}, {query.num_q_heads}, >= {query.rel_extent}), "
                f"got {tuple(bias.shape)}"
            )
        if normalize_sink:
            sink = validate_and_normalize_sink(
                sink, total_q=total_q, num_q_heads=query.num_q_heads
            )
        elif (
            sink.ndim != 2
            or sink.shape[0] not in (1, total_q)
            or sink.shape[1] != query.num_q_heads
        ):
            raise ValueError(
                f"2-D sink must have shape (1 or {total_q}, {query.num_q_heads}), got {tuple(sink.shape)}"
            )

        tensors = {
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "page_table": page_table,
            "lengths": lengths,
            "cu_seqlens_q": cu_seqlens_q,
            "bias": bias,
            "gate": gate,
            "sink": sink,
            "gated": gated,
            "o_part": o_part,
            "lse_part": lse_part,
        }
        for name, rank, dt, align in _FORWARD_OPERANDS:
            validate_operand(
                name,
                tensors[name],
                device=self.device,
                rank=rank,
                dtype=dt,
                align=align,
                aligned_strides=name in _ALIGNED_STRIDE_NAMES,
            )

        if query.window_left >= 0:
            window_size = query.window_left + 1
            if (
                k_cache.shape[0] < batch
                or k_cache.shape[1] < window_size + total_q
                or k_cache.shape[1] % cfg.stage_rows != 0
                or tuple(k_cache.shape[2:]) != (query.num_kv_heads, query.head_dim)
            ):
                raise ValueError(
                    "staged k_cache must have shape "
                    f"(>= {batch}, >= {window_size + total_q} and multiple of {cfg.stage_rows}, "
                    f"{query.num_kv_heads}, {query.head_dim}), got {tuple(k_cache.shape)}"
                )
        else:
            if k_cache.shape[0] < 1 or tuple(k_cache.shape[1:]) != (
                query.page_size,
                query.num_kv_heads,
                query.head_dim,
            ):
                raise ValueError("k_cache shape disagrees with plan")
        if k_cache.shape != v_cache.shape:
            raise ValueError("k_cache and v_cache shapes must match")
        if k_cache.dtype != v_cache.dtype:
            raise ValueError("k_cache and v_cache dtypes must match")

        if cfg.split_kv:
            o_spec, lse_spec = scratch_specs(query, cfg, self.device)
            if tuple(o_part.shape) != o_spec.shape or not o_part.is_contiguous():
                raise ValueError(
                    f"o_part must be contiguous with shape {o_spec.shape}, got {tuple(o_part.shape)}"
                )
            if tuple(lse_part.shape) != lse_spec.shape or not lse_part.is_contiguous():
                raise ValueError(
                    f"lse_part must be contiguous with shape {lse_spec.shape}, got {tuple(lse_part.shape)}"
                )
        else:
            dummy_o, dummy_lse = self.dummy_part
            if o_part is not dummy_o or lse_part is not dummy_lse:
                raise ValueError(
                    "non-split binding partial buffers must match the prepared plan"
                )

        head_grid = query.num_kv_heads if cfg.grouped else query.num_q_heads
        num_splits = int(lse_part.shape[2]) if cfg.split_kv else 1
        max_slots = _max_ragged_slots(total_q, batch, cfg.q_tile_tokens)
        if max_slots * head_grid * num_splits > _INT32_MAX:
            raise ValueError("launch grid exceeds signed int32 limit")

        inputs = (
            ("q", q),
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("page_table", page_table),
            ("lengths", lengths),
            ("cu_seqlens_q", cu_seqlens_q),
            ("bias", bias),
            ("gate", gate),
            ("sink", sink),
        )
        autograd_inputs = (
            inputs + (("sink", raw_sink),)
            if raw_sink is not None and raw_sink is not sink
            else inputs
        )
        outputs = (
            (("gated", gated), ("o_part", o_part), ("lse_part", lse_part))
            if cfg.split_kv
            else (("gated", gated),)
        )
        autograd_outputs = outputs
        if cfg.split_kv and raw_scratch:
            if len(raw_scratch) != 2:
                raise ValueError(
                    f"split relative_prefill _raw_scratch must contain 2 tensors, got {len(raw_scratch)}"
                )
            autograd_outputs = outputs + tuple(
                zip(("o_part", "lse_part"), raw_scratch, strict=True)
            )
        _check_autograd_contract(
            autograd_outputs,
            autograd_inputs,
            check_inference_mutation=check_inference_mutation,
        )
        _check_no_overlap(outputs, inputs)
        return sink, scale

    def _fast_path_matches(self, binding: Binding) -> bool:
        snap = binding._validated_geometry
        if (
            binding._bound_state is not self
            or snap is None
            or binding._validated_scale is None
            or binding._autograd_outputs is None
            or binding._autograd_inputs is None
            or binding._validated_raw_scratch is None
            or type(binding.softmax_scale) is not float
            or binding.softmax_scale != binding._validated_scale
            or binding._raw_sink is not binding._validated_raw_sink
            or len(binding._raw_scratch) != len(binding._validated_raw_scratch)
            or any(
                a is not b
                for a, b in zip(binding._raw_scratch, binding._validated_raw_scratch)
            )
        ):
            return False
        cur = (
            binding.q,
            binding.k_cache,
            binding.v_cache,
            binding.page_table,
            binding.lengths,
            binding.cu_seqlens_q,
            binding.bias,
            binding.gate,
            binding.sink,
            binding.gated,
            binding.o_part,
            binding.lse_part,
        )
        if len(snap) != len(cur):
            return False
        if binding._all_plain_tensors:
            for (
                tensor,
                (orig, ptr, nbytes, shape, stride, offset, dtype, dev, layout),
            ) in zip(cur, snap):
                if (
                    tensor is not orig
                    or tensor.data_ptr() != ptr
                    or tensor.untyped_storage().nbytes() != nbytes
                    or tensor.shape != shape
                    or tensor.stride() != stride
                    or tensor.storage_offset() != offset
                    or tensor.dtype is not dtype
                    or tensor.device != dev
                    or tensor.layout is not layout
                    or tensor.is_neg()
                    or tensor.is_conj()
                ):
                    return False
            return True
        for tensor, (orig, _, _, _, _, _, _, _, _) in zip(cur, snap):
            if tensor is not orig or tensor.device != self.device:
                return False
        with torch._C.DisableTorchFunctionSubclass():
            for (
                tensor,
                (_, ptr, nbytes, shape, stride, offset, dtype, dev, layout),
            ) in zip(cur, snap):
                if (
                    tensor.data_ptr() != ptr
                    or tensor.untyped_storage().nbytes() != nbytes
                    or tensor.shape != shape
                    or tensor.stride() != stride
                    or tensor.storage_offset() != offset
                    or tensor.dtype is not dtype
                    or torch.Tensor.device.__get__(tensor) != dev
                    or tensor.layout is not layout
                    or tensor.is_neg()
                    or tensor.is_conj()
                ):
                    return False
        return True

    def bind(
        self,
        *,
        plan: Plan,
        scratch,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        bias: torch.Tensor,
        gate: torch.Tensor,
        sink: torch.Tensor,
        gated: torch.Tensor,
        softmax_scale: float | None = None,
    ) -> Binding:
        is_installed, in_plan_scope = self._validate_plan_identity(plan, "plan")
        o_part, lse_part, raw_scratch = self._validate_and_view_scratch(scratch)
        norm_sink, scale = self._validate_operands(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=gated,
            o_part=o_part,
            lse_part=lse_part,
            softmax_scale=softmax_scale,
            normalize_sink=True,
            allow_none_scale=True,
            check_inference_mutation=False,
            raw_scratch=raw_scratch,
            raw_sink=sink,
        )
        retained = (
            _RETAINED_PROGRAMS.get() if (in_plan_scope and not is_installed) else None
        )
        raw_sink = sink if sink is not norm_sink else None
        operands = (
            q,
            k_cache,
            v_cache,
            page_table,
            lengths,
            cu_seqlens_q,
            bias,
            gate,
            norm_sink,
            gated,
            o_part,
            lse_part,
        )
        all_plain = (
            all(type(tensor) is torch.Tensor for tensor in operands)
            and all(type(tensor) is torch.Tensor for tensor in raw_scratch)
            and (raw_sink is None or type(raw_sink) is torch.Tensor)
        )
        inputs = (
            ("q", q),
            ("k_cache", k_cache),
            ("v_cache", v_cache),
            ("page_table", page_table),
            ("lengths", lengths),
            ("cu_seqlens_q", cu_seqlens_q),
            ("bias", bias),
            ("gate", gate),
            ("sink", norm_sink),
        )
        autograd_inputs = (
            inputs + (("sink", raw_sink),) if raw_sink is not None else inputs
        )
        outputs = (
            (("gated", gated), ("o_part", o_part), ("lse_part", lse_part))
            if self.config.split_kv
            else (("gated", gated),)
        )
        autograd_outputs = (
            outputs + tuple(zip(("o_part", "lse_part"), raw_scratch, strict=True))
            if self.config.split_kv and raw_scratch
            else outputs
        )
        binding = Binding(
            plan=plan,
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            lengths=lengths,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=norm_sink,
            gated=gated,
            o_part=o_part,
            lse_part=lse_part,
            softmax_scale=scale,
            _bound_state=self,
            _retained_ref=None if retained is None else weakref.ref(retained),
            _raw_scratch=raw_scratch,
            _raw_sink=raw_sink,
        )
        object.__setattr__(
            binding,
            "_validated_geometry",
            _capture_validated_geometry(operands, all_plain=all_plain),
        )
        object.__setattr__(binding, "_validated_scale", scale)
        object.__setattr__(binding, "_all_plain_tensors", all_plain)
        object.__setattr__(binding, "_validated_raw_scratch", raw_scratch)
        object.__setattr__(binding, "_validated_raw_sink", raw_sink)
        object.__setattr__(binding, "_autograd_outputs", autograd_outputs)
        object.__setattr__(binding, "_autograd_inputs", autograd_inputs)
        return binding

    def run(self, binding: Binding) -> torch.Tensor:
        if not isinstance(binding, Binding):
            raise TypeError("binding must be relative_prefill.Binding")
        self._validate_plan_identity(binding.plan, "binding.plan", binding=binding)
        if self._fast_path_matches(binding):
            _check_autograd_contract(
                binding._autograd_outputs,
                binding._autograd_inputs,
                check_inference_mutation=True,
            )
            scale = binding._validated_scale
        else:
            _, scale = self._validate_operands(
                q=binding.q,
                k_cache=binding.k_cache,
                v_cache=binding.v_cache,
                page_table=binding.page_table,
                lengths=binding.lengths,
                cu_seqlens_q=binding.cu_seqlens_q,
                bias=binding.bias,
                gate=binding.gate,
                sink=binding.sink,
                gated=binding.gated,
                o_part=binding.o_part,
                lse_part=binding.lse_part,
                softmax_scale=binding.softmax_scale,
                normalize_sink=False,
                allow_none_scale=False,
                check_inference_mutation=True,
                raw_scratch=binding._raw_scratch,
                raw_sink=binding._raw_sink,
            )
        with torch.cuda.device(self.device):
            stream = current_cuda_stream()
            run_compiled(
                self.programs["forward"],
                (
                    *(
                        kernel_operand(
                            _dlpack_ready_operand(getattr(binding, name)), dt, align
                        )
                        for name, _, dt, align in _FORWARD_OPERANDS
                    ),
                    Float32(scale),
                    stream,
                ),
            )
            if self.config.split_kv:
                _bump_version(binding.o_part)
                _bump_version(binding.lse_part)
                run_compiled(
                    self.programs["merge"],
                    (
                        *(
                            kernel_operand(
                                _dlpack_ready_operand(getattr(binding, name)), dt, align
                            )
                            for name, _, dt, align in _MERGE_OPERANDS
                        ),
                        stream,
                    ),
                )
        _bump_version(binding.gated)
        return binding.gated


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be relative_prefill.Caps")
    invocation = FrozenMapping(invocation or {})
    if invocation:
        raise ValueError("relative_prefill declarations carry no invocation metadata")
    device = _parse_cuda_device(caps.device, allow_none=False)
    assert device is not None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    sm_count = int(get_active_sm_count(device))
    query = RelativePrefillQuery(
        num_q_heads=_require_int("num_q_heads", caps.num_q_heads),
        num_kv_heads=_require_int("num_kv_heads", caps.num_kv_heads),
        head_dim=_require_int("head_dim", caps.head_dim),
        page_size=_require_int("page_size", caps.page_size),
        rel_extent=_require_int("rel_extent", caps.rel_extent),
        max_batch=_require_int("max_batch", caps.max_batch),
        max_total_q=_require_int("max_total_q", caps.max_total_q),
        sm_count=int(sm_count),
        window_left=_require_int("window_left", caps.window_left),
    )
    TUNING.validate_query(query, None)
    compile_query = TUNING.encode_query(replace(query, autotune_effort="default"))

    def compile_jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.attention.relative_prefill._preparation:compile_relative_prefill",
                compile_query,
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    owner_plan_ref: list[weakref.ReferenceType[Plan]] = []

    def memory(config, detected):
        TUNING.validate_config(query, config, None)
        if owner_plan_ref:
            owner_plan = owner_plan_ref[0]()
            cur_prepared = None if owner_plan is None else owner_plan._prepared
            if (
                cur_prepared is not None
                and not cur_prepared.closed
                and isinstance(cur_prepared.state, PreparedRelativePrefill)
                and not cur_prepared.state._published_record
            ):
                cur_prepared.state._published_record.append(weakref.ref(cur_prepared))
        return MemoryRequirements(
            scratch=scratch_specs(query, config, torch.device("cuda", detected.ordinal))
        )

    def materialize(selection, detected):
        config = selection.config
        if detected.ordinal != device.index:
            raise ValueError(
                f"relative_prefill plan declared on {device}, cannot materialize on cuda:{detected.ordinal}"
            )
        dev = torch.device("cuda", detected.ordinal)
        programs = compile_relative_prefill(
            compile_query, config.to_dict(), detected.ordinal
        )
        with torch.cuda.device(dev):
            load_programs(programs)
            state = PreparedRelativePrefill(
                query=query,
                config=config,
                device=dev,
                programs=programs,
                dummy_part=make_dummy_part(query.num_q_heads, query.head_dim, dev),
                _owner_plan_ref=owner_plan_ref[0] if owner_plan_ref else None,
            )
            return attach_programs(state, *programs.values())

    plan = Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=compile_jobs,
        _memory_requirements=memory,
        _materialize=materialize,
        _device=device,
    )
    owner_plan_ref.append(weakref.ref(plan))
    return plan


__all__ = [
    "Binding",
    "PreparedRelativePrefill",
    "compile_relative_prefill",
    "make_plan",
    "scratch_specs",
]
