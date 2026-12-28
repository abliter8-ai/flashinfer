"""Metadata compilation and retained raw-convolution pipeline launches."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import functools
import math

import cutlass
import cutlass.cute as cute
import torch
import triton
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    materialize_scratch_view,
)
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan
from b12x.preparation._tracing import safe_data_ptr

from ._tuning import (
    OPERANDS,
    SCALAR_COUNTS,
    TUNING,
    ShortConvConfig,
    ShortConvQuery,
)

_SCRATCH = frozenset(("gathered_state", "request_ids"))
_BOOL = frozenset(("state_is_fresh", "request_is_prefill"))
_I32 = frozenset(
    ("query_start_loc", "num_accepted_tokens", "num_seqs", "num_tokens", "request_ids")
)


def _alignment(tensor):
    if tensor is None:
        return 16
    pointer = safe_data_ptr(tensor)
    return min(16, pointer & -pointer) if pointer else 16


def invocation_from_tensors(*, conv_state, scratch=None, **tensors):
    tensors = {"conv_bias": None, **tensors, "conv_state": conv_state}
    if tensors.get("request_is_prefill") is None:
        tensors["request_is_prefill"] = tensors["state_is_fresh"]
    missing = set(OPERANDS) - _SCRATCH - tensors.keys()
    if missing:
        raise ValueError(
            f"short convolution invocation is missing {', '.join(sorted(missing))}"
        )
    alignment = 16
    if scratch is not None:
        if isinstance(scratch, Mapping):
            scratch = scratch["short_conv"]
        elif isinstance(scratch, Sequence) and not isinstance(scratch, torch.Tensor):
            if len(scratch) != 1:
                raise ValueError("short convolution requires one scratch buffer")
            scratch = scratch[0]
        alignment = _alignment(scratch)
    return FrozenMapping(
        {
            "bias_dtype": None
            if tensors["conv_bias"] is None
            else str(tensors["conv_bias"].dtype).removeprefix("torch."),
            "weight_dtype": str(tensors["conv_weight"].dtype).removeprefix("torch."),
            "state_strides": tuple(conv_state.stride()),
            "input_row_stride": tensors["x"].stride(0),
            "input_alignments": tuple(
                alignment
                if name in _SCRATCH
                else 4
                if name in SCALAR_COUNTS
                else _alignment(tensors[name])
                for name in OPERANDS
            ),
        }
    )


@dataclass(frozen=True)
class _CompilePointer:
    dtype: torch.dtype
    alignment: int

    def data_ptr(self):
        return self.alignment


def _compile_query_payload(query: ShortConvQuery) -> dict[str, object]:
    return {
        name: value
        for name, value in TUNING.encode_query(query).items()
        if name != "autotune_effort"
    }


def _state_args(q: ShortConvQuery, block_c: int):
    return (
        q.channels,
        q.state_length,
        q.state_capacity,
        *q.state_strides,
        q.max_speculative_tokens,
        q.mode == "decode",
        q.mode == "mixed",
        block_c,
    )


def _speculative_args(q: ShortConvQuery, block_c: int):
    return (
        q.channels,
        q.state_length,
        q.state_capacity,
        *q.state_strides,
        q.max_speculative_tokens,
        q.kernel_size,
        q.dilation,
        q.input_row_stride,
        q.max_seqs,
        q.max_tokens,
        block_c,
    )


_CUTE_SPEC_ID = "sequence.short_conv.speculative_decode"
_CUTE_SPEC_VERSION = 4


def _cute_spec_ptr_specs(q: ShortConvQuery):
    align_map = dict(zip(OPERANDS, q.input_alignments))
    w_type = cutlass.Float32 if q.weight_dtype == "float32" else cutlass.BFloat16
    b_type = cutlass.Float32 if q.bias_dtype == "float32" else cutlass.BFloat16
    return (
        ("x", cutlass.BFloat16, align_map["x"]),
        ("conv_weight", w_type, align_map["conv_weight"]),
        ("query_start_loc", cutlass.Int32, align_map["query_start_loc"]),
        ("state_slot_ids", cutlass.Int64, align_map["state_slot_ids"]),
        ("state_is_fresh", cutlass.Uint8, 1),
        ("num_accepted_tokens", cutlass.Int32, align_map["num_accepted_tokens"]),
        ("num_seqs", cutlass.Int32, align_map["num_seqs"]),
        ("num_tokens", cutlass.Int32, align_map["num_tokens"]),
        ("conv_state", cutlass.BFloat16, align_map["conv_state"]),
        ("out", cutlass.BFloat16, align_map["out"]),
        (
            "conv_bias",
            b_type,
            align_map["conv_bias"] if q.bias_dtype is not None else align_map["x"],
        ),
    )


def _state_num_warps(config: ShortConvConfig) -> int:
    return min(config.num_warps, max(1, config.block_c // 32))


def _operand_dtype(q: ShortConvQuery, name: str) -> torch.dtype:
    if name in _BOOL:
        return torch.bool
    if name in _I32:
        return torch.int32
    if name == "state_slot_ids":
        return torch.int64
    if name == "conv_weight":
        return getattr(torch, q.weight_dtype)
    if name == "conv_bias":
        return getattr(torch, q.bias_dtype)
    return torch.bfloat16


@program_cache(scope="preparation")
def compile_pipeline(payload, config_payload, ordinal):
    from .. import _short_conv as kernels

    q = ShortConvQuery(**dict(payload), autotune_effort="default")
    c = ShortConvConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(q, None)
    TUNING.validate_config(q, c, None)
    p = {
        name: None
        if name == "conv_bias" and q.bias_dtype is None
        else _CompilePointer(_operand_dtype(q, name), alignment)
        for name, alignment in zip(OPERANDS, q.input_alignments)
    }
    channel_grid = triton.cdiv(q.channels, c.block_c)
    token_tiles = triton.cdiv(q.max_tokens, c.token_block)
    with torch.cuda.device(ordinal):
        if c.backend == "cute":
            from ._cute_kernel import SpeculativeDecodeShortConvKernel

            align_map = dict(zip(OPERANDS, q.input_alignments))
            ptr_specs = _cute_spec_ptr_specs(q)
            kernel = SpeculativeDecodeShortConvKernel(
                channels=q.channels,
                kernel_size=q.kernel_size,
                dilation=q.dilation,
                state_length=q.state_length,
                state_capacity=q.state_capacity,
                stride_state_slot=q.state_strides[0],
                max_speculative=q.max_speculative_tokens,
                input_row_stride=q.input_row_stride,
                max_seqs=q.max_seqs,
                max_tokens=q.max_tokens,
                round_before_silu=q.round_before_silu,
                weight_is_fp32=q.weight_dtype == "float32",
                has_bias=q.bias_dtype is not None,
                bias_is_fp32=q.bias_dtype == "float32",
                state_align16=align_map["conv_state"] >= 16,
                w_align16=align_map["conv_weight"] >= 16,
                qsl_align8=align_map["query_start_loc"] >= 8,
                block_c=c.block_c,
            )
            fake_ptrs = tuple(
                make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=align)
                for _, dt, align in ptr_specs
            )
            key = (
                q.channels,
                q.kernel_size,
                q.dilation,
                q.state_strides[0],
                q.max_speculative_tokens,
                q.input_row_stride,
                q.max_seqs,
                q.max_tokens,
                q.round_before_silu,
                q.weight_dtype,
                q.bias_dtype,
                tuple(align for _, _, align in ptr_specs),
                c.block_c,
            )
            compiled = b12x_compile(
                kernel,
                *fake_ptrs,
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    _CUTE_SPEC_ID, _CUTE_SPEC_VERSION, key
                ),
            )
            return (compiled,)
        if q.mode == "decode" and q.max_speculative_tokens > 0:
            return (
                kernels._speculative_decode_short_conv_kernel.warmup(
                    *(
                        p[name]
                        for name in (
                            "x",
                            "conv_weight",
                            "query_start_loc",
                            "state_slot_ids",
                            "state_is_fresh",
                            "num_accepted_tokens",
                            "num_seqs",
                            "num_tokens",
                            "conv_state",
                            "out",
                        )
                    ),
                    *_speculative_args(q, c.block_c),
                    conv_bias_ptr=p["conv_bias"],
                    ROUND_CONV=q.round_before_silu,
                    num_warps=c.num_warps,
                    grid=(q.max_seqs + 1, channel_grid),
                ),
            )
        if q.mode == "decode" and q.max_speculative_tokens == 0:
            return (
                kernels._decode_short_conv_kernel.warmup(
                    *(
                        p[name]
                        for name in (
                            "x",
                            "conv_weight",
                            "query_start_loc",
                            "state_slot_ids",
                            "state_is_fresh",
                            "num_seqs",
                            "num_tokens",
                            "conv_state",
                            "out",
                        )
                    ),
                    q.channels,
                    q.kernel_size,
                    q.dilation,
                    q.input_row_stride,
                    q.state_strides[0],
                    c.block_c,
                    conv_bias_ptr=p["conv_bias"],
                    ROUND_CONV=q.round_before_silu,
                    num_warps=c.num_warps,
                    grid=(q.max_tokens, channel_grid),
                ),
            )
        state_warps = _state_num_warps(c)
        return (
            kernels._request_ids_kernel.warmup(
                p["query_start_loc"],
                p["num_seqs"],
                p["num_tokens"],
                p["request_ids"],
                q.max_tokens,
                num_warps=1,
                grid=(q.max_tokens,),
            ),
            kernels._prepare_history_kernel.warmup(
                p["conv_state"],
                p["state_slot_ids"],
                p["state_is_fresh"],
                p["num_accepted_tokens"],
                p["request_is_prefill"],
                p["num_seqs"],
                p["gathered_state"],
                *_state_args(q, c.block_c),
                num_warps=state_warps,
                grid=(q.max_seqs, channel_grid),
            ),
            kernels._short_conv_tiled_kernel.warmup(
                p["x"],
                p["gathered_state"],
                p["conv_weight"],
                p["query_start_loc"],
                p["request_ids"],
                p["state_slot_ids"],
                p["num_tokens"],
                p["out"],
                q.channels,
                q.state_length,
                q.kernel_size,
                q.dilation,
                c.block_c,
                q.input_row_stride,
                c.token_block,
                q.max_tokens,
                conv_bias_ptr=p["conv_bias"],
                ROUND_CONV=q.round_before_silu,
                num_warps=c.num_warps,
                grid=(token_tiles, channel_grid),
            )
            if c.token_block > 1
            else kernels._short_conv_kernel.warmup(
                p["x"],
                p["gathered_state"],
                p["conv_weight"],
                p["query_start_loc"],
                p["request_ids"],
                p["state_slot_ids"],
                p["num_tokens"],
                p["out"],
                q.channels,
                q.state_length,
                q.kernel_size,
                q.dilation,
                c.block_c,
                False,
                q.input_row_stride,
                conv_bias_ptr=p["conv_bias"],
                ROUND_CONV=q.round_before_silu,
                num_warps=c.num_warps,
                grid=(q.max_tokens, channel_grid),
            ),
            kernels._update_state_kernel.warmup(
                p["x"],
                p["gathered_state"],
                p["query_start_loc"],
                p["state_slot_ids"],
                p["request_is_prefill"],
                p["num_seqs"],
                p["conv_state"],
                *_state_args(q, c.block_c),
                q.input_row_stride,
                num_warps=state_warps,
                grid=(q.max_seqs, channel_grid),
            ),
        )


def _scratch_layout(query, device):
    ids_offset = align_up(
        query.max_seqs * query.channels * query.state_length * 2,
        SCRATCH_ALIGN_BYTES,
    )
    spec = scratch_buffer_spec(
        "short_conv",
        nbytes=ids_offset + query.max_tokens * 4,
        device=device,
    )
    return ids_offset, spec


def validate_static_tensors(query, device, tensors, *, allow_meta: bool = False):
    """Validate operand shapes, dtypes, devices, and strides without reading data_ptr."""
    from ..ple._contracts import _require_conv_state_tensor, _require_tensor

    q = query
    tensor_map = dict(zip(OPERANDS, tensors, strict=True))
    x = tensor_map["x"]
    expected_device = (
        torch.device("meta")
        if allow_meta and isinstance(x, torch.Tensor) and x.device.type == "meta"
        else torch.device(device)
    )
    if q is None:
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.device != expected_device
        ):
            raise ValueError(
                "short convolution input must match declared BF16 shape and device"
            )
        max_tokens, channels = x.shape
        if x.stride(1) != 1 or x.stride(0) < channels:
            raise ValueError("short convolution input strides differ from preparation")
        state_slot_ids = tensor_map["state_slot_ids"]
        if not isinstance(state_slot_ids, torch.Tensor) or state_slot_ids.ndim != 1:
            raise ValueError("short convolution state_slot_ids must be a 1D tensor")
        max_seqs = state_slot_ids.shape[0]
        conv_weight = tensor_map["conv_weight"]
        if not isinstance(conv_weight, torch.Tensor) or conv_weight.ndim != 2:
            raise ValueError("short convolution conv_weight must be a 2D tensor")
        if conv_weight.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(
                f"conv_weight must have dtype bfloat16 or float32, got {conv_weight.dtype}"
            )
        _require_tensor(
            "conv_weight",
            conv_weight,
            shape=(channels, conv_weight.shape[1]),
            dtype=conv_weight.dtype,
            device=expected_device,
        )
        conv_bias = tensor_map["conv_bias"]
        if conv_bias is not None:
            if not isinstance(conv_bias, torch.Tensor):
                raise ValueError(
                    f"short convolution conv_bias must be a tensor, got {type(conv_bias).__name__}"
                )
            if conv_bias.dtype not in (torch.bfloat16, torch.float32):
                raise TypeError(
                    f"conv_bias must have dtype bfloat16 or float32, got {conv_bias.dtype}"
                )
            _require_tensor(
                "conv_bias",
                conv_bias,
                shape=(channels,),
                dtype=conv_bias.dtype,
                device=expected_device,
            )
        gathered_state = tensor_map["gathered_state"]
        if not isinstance(gathered_state, torch.Tensor) or gathered_state.ndim != 3:
            raise ValueError("short convolution gathered_state must be a 3D tensor")
        _require_tensor(
            "gathered_state",
            gathered_state,
            shape=(max_seqs, channels, gathered_state.shape[2]),
            dtype=torch.bfloat16,
            device=expected_device,
        )
        conv_state = tensor_map["conv_state"]
        if not isinstance(conv_state, torch.Tensor) or conv_state.ndim != 3:
            raise ValueError("short convolution conv_state must be a 3D tensor")
        _require_conv_state_tensor(
            conv_state,
            shape=(conv_state.shape[0], channels, conv_state.shape[2]),
            dtype=torch.bfloat16,
            device=expected_device,
        )
        sym_specs = (
            ("query_start_loc", (max_seqs + 1,), torch.int32),
            ("state_slot_ids", (max_seqs,), torch.int64),
            ("state_is_fresh", (max_seqs,), torch.bool),
            ("num_accepted_tokens", (max_seqs,), torch.int32),
            ("request_is_prefill", (max_seqs,), torch.bool),
            ("num_seqs", (1,), torch.int32),
            ("num_tokens", (1,), torch.int32),
            ("out", (max_tokens, channels), torch.bfloat16),
            ("request_ids", (max_tokens,), torch.int32),
        )
        for name, shape, dtype in sym_specs:
            tensor = tensor_map[name]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(
                    f"short convolution {name} must be a tensor, got {type(tensor).__name__}"
                )
            _require_tensor(
                name,
                tensor,
                shape=shape,
                dtype=dtype,
                device=expected_device,
            )
        return
    shapes = {
        "x": (q.max_tokens, q.channels),
        "out": (q.max_tokens, q.channels),
        "conv_weight": (q.channels, q.kernel_size),
        "conv_bias": (q.channels,),
        "query_start_loc": (q.max_seqs + 1,),
        "num_seqs": (1,),
        "num_tokens": (1,),
        "gathered_state": (q.max_seqs, q.channels, q.state_length),
        "request_ids": (q.max_tokens,),
    }
    for name in OPERANDS:
        tensor = tensor_map[name]
        if name == "conv_bias" and q.bias_dtype is None:
            if tensor is not None:
                raise ValueError(
                    "bias was not declared during short convolution preparation"
                )
            continue
        if name in ("conv_state", "x"):
            continue
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"short convolution {name} must be a tensor, got {type(tensor).__name__}"
            )
        _require_tensor(
            name,
            tensor,
            shape=shapes.get(name, (q.max_seqs,)),
            dtype=_operand_dtype(q, name),
            device=expected_device,
        )
    x = tensor_map["x"]
    if (
        not isinstance(x, torch.Tensor)
        or x.shape != shapes["x"]
        or x.dtype != torch.bfloat16
        or x.device != expected_device
    ):
        raise ValueError(
            "short convolution input must match declared BF16 shape and device"
        )
    if x.stride() != (q.input_row_stride, 1):
        raise ValueError("short convolution input strides differ from preparation")
    conv_state = tensor_map["conv_state"]
    if not isinstance(conv_state, torch.Tensor):
        raise ValueError(
            f"short convolution conv_state must be a tensor, got {type(conv_state).__name__}"
        )
    _require_conv_state_tensor(
        conv_state,
        shape=(q.max_state_slots, q.channels, q.state_capacity),
        dtype=torch.bfloat16,
        device=expected_device,
    )
    if tuple(conv_state.stride()) != q.state_strides:
        raise ValueError("short convolution history strides differ from preparation")


@dataclass(frozen=True)
class _OperandSpan:
    name: str
    base: int
    end: int
    count: int
    step_bytes: int
    block_bytes: int


def _operand_span(name: str, tensor: torch.Tensor) -> _OperandSpan:
    """Precompute an operand's bounding byte span and outer periodic block layout."""
    elem_bytes = int(tensor.element_size())
    base = int(tensor.data_ptr())
    numel = int(tensor.numel())
    if numel == 0:
        return _OperandSpan(name, base, base, 0, 0, 0)
    if tensor.is_contiguous() or tensor.ndim <= 1 or int(tensor.shape[0]) <= 1:
        size_bytes = numel * elem_bytes
        return _OperandSpan(name, base, base + size_bytes, 1, size_bytes, size_bytes)
    # Validated non-contiguous operands in short_conv are row-padded 2D x and slot-padded 3D conv_state,
    # both dense within each outer slice (stride(0) >= inner_numel).
    outer_count = int(tensor.shape[0])
    inner_numel = numel // outer_count
    block_bytes = inner_numel * elem_bytes
    step_bytes = int(tensor.stride(0)) * elem_bytes
    end = base + (outer_count - 1) * step_bytes + block_bytes
    return _OperandSpan(name, base, end, outer_count, step_bytes, block_bytes)


def _interval_overlaps_periodic(
    lo: int,
    hi: int,
    p_base: int,
    p_count: int,
    p_step: int,
    p_block: int,
) -> bool:
    first = max(0, (lo - p_base - p_block) // p_step + 1)
    return first < p_count and p_base + first * p_step < hi


@functools.lru_cache(maxsize=2048)
def _unequal_periodic_spans_overlap(
    rel_offset: int,
    left_count: int,
    left_step: int,
    left_block: int,
    right_count: int,
    right_step: int,
    right_block: int,
) -> bool:
    left_end = (left_count - 1) * left_step + left_block
    right_base = rel_offset
    right_end = right_base + (right_count - 1) * right_step + right_block
    win_lo = max(0, right_base)
    win_hi = min(left_end, right_end)
    if win_lo >= win_hi:
        return False
    g = math.gcd(left_step, right_step)
    lo_num = 1 - left_block + right_base
    hi_num = right_block - 1 + right_base
    if -((-lo_num) // g) > hi_num // g:
        return False
    i_lo = max(0, (win_lo - left_block) // left_step + 1)
    i_hi = min(left_count, (win_hi - 1) // left_step + 1)
    j_lo = max(0, (win_lo - right_base - right_block) // right_step + 1)
    j_hi = min(right_count, (win_hi - 1 - right_base) // right_step + 1)
    if i_lo >= i_hi or j_lo >= j_hi:
        return False
    if (i_hi - i_lo) <= (j_hi - j_lo):
        for idx in range(i_lo, i_hi):
            lo = idx * left_step
            if _interval_overlaps_periodic(
                lo,
                lo + left_block,
                right_base,
                right_count,
                right_step,
                right_block,
            ):
                return True
        return False
    for idx in range(j_lo, j_hi):
        lo = right_base + idx * right_step
        if _interval_overlaps_periodic(
            lo,
            lo + right_block,
            0,
            left_count,
            left_step,
            left_block,
        ):
            return True
    return False


def _spans_overlap(left: _OperandSpan, right: _OperandSpan) -> bool:
    if left.count == 0 or right.count == 0:
        return False
    if left.end <= right.base or right.end <= left.base:
        return False
    if left.count == 1 and right.count == 1:
        return True
    if right.count == 1:
        return _interval_overlaps_periodic(
            right.base,
            right.end,
            left.base,
            left.count,
            left.step_bytes,
            left.block_bytes,
        )
    if left.count == 1:
        return _interval_overlaps_periodic(
            left.base,
            left.end,
            right.base,
            right.count,
            right.step_bytes,
            right.block_bytes,
        )
    if left.step_bytes == right.step_bytes:
        step = left.step_bytes
        diff = left.base - right.base
        d_lo = max(-(right.count - 1), -((-(1 - left.block_bytes - diff)) // step))
        d_hi = min(left.count - 1, (right.block_bytes - 1 - diff) // step)
        return d_lo <= d_hi
    return _unequal_periodic_spans_overlap(
        right.base - left.base,
        left.count,
        left.step_bytes,
        left.block_bytes,
        right.count,
        right.step_bytes,
        right.block_bytes,
    )


def _require_disjoint_operands(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    mutable_spans = tuple(_operand_span(name, tensor) for name, tensor in mutable)
    read_only_spans = tuple(_operand_span(name, tensor) for name, tensor in read_only)
    for index, left in enumerate(mutable_spans):
        for right in mutable_spans[index + 1 :]:
            if _spans_overlap(left, right):
                raise ValueError(
                    f"mutable buffers {left.name} and {right.name} must not overlap"
                )
        for right in read_only_spans:
            if _spans_overlap(left, right):
                raise ValueError(
                    f"mutable buffer {left.name} must not overlap read-only "
                    f"tensor {right.name}"
                )


@dataclass(frozen=True)
class PreparedShortConv:
    query: ShortConvQuery
    device: torch.device
    programs: tuple
    config: ShortConvConfig

    def validate_static_tensors(self, tensors, *, allow_meta: bool = False):
        """Validate operand shapes, dtypes, devices, and strides without reading data_ptr."""
        validate_static_tensors(self.query, self.device, tensors, allow_meta=allow_meta)

    def _check(self, tensors, *, scratch_storage=None):
        self.validate_static_tensors(tensors)
        for name, tensor, alignment in zip(
            OPERANDS, tensors, self.query.input_alignments, strict=True
        ):
            if name == "conv_bias" and tensor is None and self.query.bias_dtype is None:
                continue
            if _alignment(tensor) < alignment:
                raise ValueError(
                    f"short convolution {name} device/alignment differs from preparation"
                )
        tensor_map = dict(zip(OPERANDS, tensors, strict=True))
        if scratch_storage is not None:
            mutable = (
                ("scratch", scratch_storage),
                ("conv_state", tensor_map["conv_state"]),
                ("out", tensor_map["out"]),
            )
        else:
            mutable = (
                ("conv_state", tensor_map["conv_state"]),
                ("out", tensor_map["out"]),
                ("gathered_state", tensor_map["gathered_state"]),
                ("request_ids", tensor_map["request_ids"]),
            )
        read_only = tuple(
            (name, tensor_map[name])
            for name in OPERANDS
            if name not in _SCRATCH
            and name not in ("conv_state", "out")
            and tensor_map[name] is not None
        )
        _require_disjoint_operands(mutable=mutable, read_only=read_only)

    def bind(
        self,
        *,
        plan,
        scratch,
        x,
        conv_weight,
        query_start_loc,
        state_slot_ids,
        state_is_fresh,
        num_accepted_tokens,
        num_seqs,
        num_tokens,
        conv_state,
        out,
        request_is_prefill=None,
        conv_bias=None,
    ):
        from .api import Binding

        q = self.query
        ids_offset, spec = _scratch_layout(q, self.device)
        storage = scratch_tensor(scratch, (spec,), owner="short convolution")
        gathered, _ = materialize_scratch_view(
            storage,
            offset_bytes=0,
            shape=(q.max_seqs, q.channels, q.state_length),
            dtype=torch.bfloat16,
        )
        ids, _ = materialize_scratch_view(
            storage,
            offset_bytes=ids_offset,
            shape=(q.max_tokens,),
            dtype=torch.int32,
        )
        if q.mode == "mixed":
            if request_is_prefill is None:
                raise ValueError("mixed convolution requires request_is_prefill")
        elif request_is_prefill is not None:
            raise ValueError("request_is_prefill requires a mixed convolution plan")
        else:
            request_is_prefill = state_is_fresh
        tensors = dict(
            x=x,
            conv_weight=conv_weight,
            query_start_loc=query_start_loc,
            state_slot_ids=state_slot_ids,
            state_is_fresh=state_is_fresh,
            num_accepted_tokens=num_accepted_tokens,
            request_is_prefill=request_is_prefill,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            conv_state=conv_state,
            out=out,
            gathered_state=gathered,
            request_ids=ids,
            conv_bias=conv_bias,
        )
        self._check(
            tuple(tensors[name] for name in OPERANDS),
            scratch_storage=storage,
        )
        return Binding(plan=plan, scratch=storage, **tensors)

    def run(self, binding):
        self.run_tensors(*(getattr(binding, name) for name in OPERANDS))
        return binding.out

    def run_tensors(
        self,
        x,
        conv_weight,
        query_start_loc,
        state_slot_ids,
        state_is_fresh,
        num_accepted_tokens,
        request_is_prefill,
        num_seqs,
        num_tokens,
        conv_state,
        out,
        gathered_state,
        request_ids,
        conv_bias,
    ):
        self._check(
            (
                x,
                conv_weight,
                query_start_loc,
                state_slot_ids,
                state_is_fresh,
                num_accepted_tokens,
                request_is_prefill,
                num_seqs,
                num_tokens,
                conv_state,
                out,
                gathered_state,
                request_ids,
                conv_bias,
            )
        )
        q, p = self.query, self.programs
        c = self.config
        channels = triton.cdiv(q.channels, c.block_c)
        with torch.cuda.device(self.device):
            if c.backend == "cute":
                tensor_map = {
                    "x": x,
                    "conv_weight": conv_weight,
                    "query_start_loc": query_start_loc,
                    "state_slot_ids": state_slot_ids,
                    "state_is_fresh": state_is_fresh,
                    "num_accepted_tokens": num_accepted_tokens,
                    "num_seqs": num_seqs,
                    "num_tokens": num_tokens,
                    "conv_state": conv_state,
                    "out": out,
                    "conv_bias": x if conv_bias is None else conv_bias,
                }
                ptrs = tuple(
                    make_ptr(
                        dt,
                        tensor_map[name].data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=align,
                    )
                    for name, dt, align in _cute_spec_ptr_specs(q)
                )
                run_compiled(p[0], (*ptrs, current_cuda_stream()))
                return
            if q.mode == "decode" and q.max_speculative_tokens > 0:
                p[0][(q.max_seqs + 1, channels, 1)](
                    x,
                    conv_weight,
                    query_start_loc,
                    state_slot_ids,
                    state_is_fresh,
                    num_accepted_tokens,
                    num_seqs,
                    num_tokens,
                    conv_state,
                    out,
                    *_speculative_args(q, c.block_c),
                    conv_bias,
                    q.round_before_silu,
                )
                return
            if q.mode == "decode" and q.max_speculative_tokens == 0:
                p[0][(q.max_tokens, channels, 1)](
                    x,
                    conv_weight,
                    query_start_loc,
                    state_slot_ids,
                    state_is_fresh,
                    num_seqs,
                    num_tokens,
                    conv_state,
                    out,
                    q.channels,
                    q.kernel_size,
                    q.dilation,
                    q.input_row_stride,
                    q.state_strides[0],
                    c.block_c,
                    conv_bias,
                    q.round_before_silu,
                )
                return
            p[0][(q.max_tokens, 1, 1)](
                query_start_loc,
                num_seqs,
                num_tokens,
                request_ids,
                q.max_tokens,
            )
            p[1][(q.max_seqs, channels, 1)](
                conv_state,
                state_slot_ids,
                state_is_fresh,
                num_accepted_tokens,
                request_is_prefill,
                num_seqs,
                gathered_state,
                *_state_args(q, c.block_c),
            )
            token_block = c.token_block
            if token_block > 1:
                p[2][(triton.cdiv(q.max_tokens, token_block), channels, 1)](
                    x,
                    gathered_state,
                    conv_weight,
                    query_start_loc,
                    request_ids,
                    state_slot_ids,
                    num_tokens,
                    out,
                    q.channels,
                    q.state_length,
                    q.kernel_size,
                    q.dilation,
                    c.block_c,
                    q.input_row_stride,
                    token_block,
                    q.max_tokens,
                    conv_bias,
                    q.round_before_silu,
                )
            else:
                p[2][(q.max_tokens, channels, 1)](
                    x,
                    gathered_state,
                    conv_weight,
                    query_start_loc,
                    request_ids,
                    state_slot_ids,
                    num_tokens,
                    out,
                    q.channels,
                    q.state_length,
                    q.kernel_size,
                    q.dilation,
                    c.block_c,
                    False,
                    q.input_row_stride,
                    conv_bias,
                    q.round_before_silu,
                )
            p[3][(q.max_seqs, channels, 1)](
                x,
                gathered_state,
                query_start_loc,
                state_slot_ids,
                request_is_prefill,
                num_seqs,
                conv_state,
                *_state_args(q, c.block_c),
                q.input_row_stride,
            )


def make_plan(caps, *, invocation=None, override=None):
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be short_conv.Caps")
    invocation = FrozenMapping(invocation or {})
    if set(invocation) - {
        "state_strides",
        "input_alignments",
        "input_row_stride",
        "weight_dtype",
        "bias_dtype",
    }:
        raise ValueError("unknown short convolution invocation metadata")
    query = ShortConvQuery(
        **{
            name: getattr(caps, name)
            for name in Caps.__dataclass_fields__
            if name != "device"
        },
        **dict(invocation),
    )
    device = torch.device(caps.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        del detected
        return (
            CompileJob.create(
                "b12x.sequence.short_conv._preparation:compile_pipeline",
                _compile_query_payload(query),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory(config, detected):
        del config
        _, spec = _scratch_layout(query, torch.device("cuda", detected.ordinal))
        return MemoryRequirements(scratch=(spec,))

    def materialize(selection, detected):
        if detected.ordinal is None:
            raise ValueError("short convolution requires a CUDA device")
        target = torch.device("cuda", detected.ordinal)
        with torch.cuda.device(target):
            programs = compile_pipeline(
                _compile_query_payload(query),
                selection.config.to_dict(),
                detected.ordinal,
            )
            load_programs(programs)
        state = PreparedShortConv(
            query,
            target,
            programs,
            config=selection.config,
        )
        if selection.config.backend == "cute":
            return attach_programs(state, *programs)
        return state

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=False,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=memory,
        _materialize=materialize,
    )
