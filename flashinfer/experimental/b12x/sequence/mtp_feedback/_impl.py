"""Capacity planning, binding, and validation for MTP feedback fusion."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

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
from b12x.preparation import FrozenMapping, Plan
from b12x.preparation._tracing import (
    is_fake_or_meta_tensor as _is_symbolic_storage,
    safe_data_ptr as _safe_data_ptr,
    unwrap_tracing_tensor as _unwrap_tracing_tensor,
)
from b12x.preparation.types import require_prepared

from ._cute_prefill_config import (
    MAX_MTP_TOKENS,
    QWEN_HIDDEN_SIZES,
    QWEN_STREAMS,
    TMA_ALIGNMENT_BYTES,
    is_qwen_projection_contract,
    projection_capacity_rows,
)
from ._tuning import MtpFeedbackConfig, MtpFeedbackQuery


def _canonical_device(device: torch.device | str) -> torch.device:
    result = torch.device(device)
    if result.type == "cuda" and result.index is None:
        result = torch.device("cuda", torch.cuda.current_device())
    return result


def _positive(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_eps(eps: float) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise TypeError(
            f"eps must be a finite positive float, got {type(eps).__name__}"
        )
    eps_value = float(eps)
    if not math.isfinite(eps_value) or eps_value <= 0.0:
        raise ValueError(f"eps must be finite and positive, got {eps_value}")
    return eps_value


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Token capacity and static token/multi-stream feedback geometry."""

    device: torch.device | str
    max_tokens: int
    hidden_size: int = 2560
    streams: int = 4
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        device = _canonical_device(self.device)
        if device.type != "cuda":
            raise ValueError(f"MTP feedback requires a CUDA device, got {device}")
        max_tokens = _positive("max_tokens", self.max_tokens)
        if max_tokens > MAX_MTP_TOKENS:
            raise ValueError(
                f"max_tokens must be <= {MAX_MTP_TOKENS} to stay within int32 "
                f"projection bounds, got {max_tokens}"
            )
        hidden_size = _positive("hidden_size", self.hidden_size)
        streams = _positive("streams", self.streams)
        if not is_qwen_projection_contract(streams=streams, hidden_size=hidden_size):
            raise ValueError(
                "MTP feedback only implements the Qwen CuTe contract "
                f"S={QWEN_STREAMS},H in {QWEN_HIDDEN_SIZES}; got "
                f"S={streams},H={hidden_size}"
            )
        if self.dtype != torch.bfloat16:
            raise TypeError(f"MTP feedback requires torch.bfloat16, got {self.dtype}")
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "max_tokens", max_tokens)
        object.__setattr__(self, "hidden_size", hidden_size)
        object.__setattr__(self, "streams", streams)


@dataclass(frozen=True)
class _Layout:
    """Fixed MTP feedback launch geometry and scratch-buffer contract."""

    caps: Caps
    token_normalized_offset_bytes: int
    state_partial_sums_offset_bytes: int
    state_normalized_offset_bytes: int
    token_path_offset_bytes: int
    _scratch_specs: tuple[ScratchBufferSpec, ...]
    token_projection_rows: int
    state_projection_rows: int
    norm_block_h: int
    norm_block_s: int
    norm_num_warps: int

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    def output_shape(self, tokens: int | None = None) -> tuple[int, int, int]:
        live_tokens = self._live_tokens(tokens)
        return (live_tokens, self.caps.streams, self.caps.hidden_size)

    def output_storage_shape(self) -> tuple[int, int, int]:
        """Return the fixed caller-owned logical-capacity output shape."""
        return self.output_shape()

    def _live_tokens(self, tokens: int | None) -> int:
        if tokens is None:
            return self.caps.max_tokens
        if isinstance(tokens, bool) or not isinstance(tokens, int):
            raise TypeError(
                f"tokens must be an integer or None, got {type(tokens).__name__}"
            )
        if tokens < 0 or tokens > self.caps.max_tokens:
            raise ValueError(f"tokens={tokens} must be in [0, {self.caps.max_tokens}]")
        return tokens


@dataclass(frozen=True)
class Binding:
    """Caller-owned MTP feedback inputs, output, and scratch views.

    Model inputs and weights are read-only; ``output`` is the mutable result
    buffer and all intermediate tensors are views of ``scratch``.
    """

    _state: _Layout
    tokens: int
    scratch: torch.Tensor
    token_normalized: torch.Tensor
    state_partial_sums: torch.Tensor
    state_normalized: torch.Tensor
    token_path: torch.Tensor
    token_embedding: torch.Tensor
    multi_state: torch.Tensor
    token_norm_weight: torch.Tensor
    state_norm_weight: torch.Tensor
    embedding_fc_weight: torch.Tensor
    hidden_fc_weight: torch.Tensor
    output: torch.Tensor
    plan: Plan | None = None


def _scratch_nbytes(
    *,
    max_tokens: int,
    streams: int,
    hidden_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int, int, int, int]:
    token_projection_rows, state_projection_rows = projection_capacity_rows(
        max_tokens=max_tokens,
        streams=streams,
        hidden_size=hidden_size,
    )
    token_normalized_offset_bytes = align_up(0, SCRATCH_ALIGN_BYTES)
    cursor = token_normalized_offset_bytes + (
        token_projection_rows * hidden_size * dtype_nbytes(dtype)
    )
    state_partial_sums_offset_bytes = align_up(cursor, SCRATCH_ALIGN_BYTES)
    cursor = state_partial_sums_offset_bytes + (
        max_tokens * streams * dtype_nbytes(torch.float32)
    )
    state_normalized_offset_bytes = align_up(cursor, SCRATCH_ALIGN_BYTES)
    cursor = state_normalized_offset_bytes + (
        state_projection_rows * hidden_size * dtype_nbytes(dtype)
    )
    token_path_offset_bytes = align_up(cursor, SCRATCH_ALIGN_BYTES)
    cursor = token_path_offset_bytes + (
        token_projection_rows * hidden_size * dtype_nbytes(dtype)
    )
    return (
        token_projection_rows,
        state_projection_rows,
        token_normalized_offset_bytes,
        state_partial_sums_offset_bytes,
        state_normalized_offset_bytes,
        token_path_offset_bytes,
        cursor,
    )


def _materialize_layout(caps: Caps, config: MtpFeedbackConfig) -> _Layout:
    (
        token_projection_rows,
        state_projection_rows,
        token_normalized_offset_bytes,
        state_partial_sums_offset_bytes,
        state_normalized_offset_bytes,
        token_path_offset_bytes,
        cursor,
    ) = _scratch_nbytes(
        max_tokens=caps.max_tokens,
        streams=caps.streams,
        hidden_size=caps.hidden_size,
        dtype=caps.dtype,
    )
    spec = scratch_buffer_spec(
        "mtp_feedback",
        nbytes=cursor,
        device=caps.device,
        alignment=TMA_ALIGNMENT_BYTES,
    )
    result = _Layout(
        caps=caps,
        token_normalized_offset_bytes=token_normalized_offset_bytes,
        state_partial_sums_offset_bytes=state_partial_sums_offset_bytes,
        state_normalized_offset_bytes=state_normalized_offset_bytes,
        token_path_offset_bytes=token_path_offset_bytes,
        _scratch_specs=(spec,),
        token_projection_rows=token_projection_rows,
        state_projection_rows=state_projection_rows,
        norm_block_h=config.norm_block_h,
        norm_block_s=config.norm_block_s,
        norm_num_warps=config.norm_num_warps,
    )
    return result


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: MtpFeedbackConfig | None = None,
) -> Plan:
    """Declare the exact MTP capacity without compiling projections."""
    from ._preparation import make_plan

    if not isinstance(caps, Caps):
        raise TypeError("plan requires MTP Caps")
    return make_plan(caps, invocation=invocation, override=override)


def bind(plan: Plan, **kwargs) -> Binding:
    state = require_prepared(plan, "sequence.mtp_feedback")
    return state.bind(_plan=plan, **kwargs)


def _require_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int | torch.SymInt, ...],
    dtype: torch.dtype,
    device: torch.device,
    allow_meta: bool = False,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.layout != torch.strided:
        raise ValueError(f"{name} must have strided layout, got {tensor.layout}")
    if tensor.ndim != len(shape):
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    for actual, expected in zip(tensor.shape, shape, strict=True):
        dim_matches = actual == expected
        if statically_known_false(dim_matches):
            raise ValueError(
                f"{name} must have shape {shape}, got {tuple(tensor.shape)}"
            )
        if not statically_known_true(dim_matches):
            torch._check(
                dim_matches,
                lambda: f"{name} must have shape {shape}, got {tuple(tensor.shape)}",
            )
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if not (allow_meta and tensor.device.type == "meta"):
        if tensor.device != device:
            raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _relative_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    tensor = _unwrap_tracing_tensor(tensor)
    start = int(tensor.storage_offset()) * int(tensor.element_size())
    if tensor.numel() == 0:
        return start, start
    max_offset = sum(
        (int(size) - 1) * int(stride)
        for size, stride in zip(tensor.shape, tensor.stride())
        if int(size) > 1
    )
    return start, start + (max_offset + 1) * int(tensor.element_size())


def _byte_interval(tensor: torch.Tensor) -> tuple[int, int]:
    tensor = _unwrap_tracing_tensor(tensor)
    base = int(tensor.untyped_storage().data_ptr())
    rel_start, rel_end = _relative_byte_span(tensor)
    return base + rel_start, base + rel_end


def _overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    left = _unwrap_tracing_tensor(left)
    right = _unwrap_tracing_tensor(right)
    if left.numel() == 0 or right.numel() == 0:
        return False
    left_sym = _is_symbolic_storage(left)
    right_sym = _is_symbolic_storage(right)
    if left_sym or right_sym:
        if left_sym != right_sym:
            return False
        if left.untyped_storage()._cdata != right.untyped_storage()._cdata:
            return False
        left_start, left_end = _relative_byte_span(left)
        right_start, right_end = _relative_byte_span(right)
        return left_start < right_end and right_start < left_end
    left_start, left_end = _byte_interval(left)
    right_start, right_end = _byte_interval(right)
    return left_start < right_end and right_start < left_end


def _require_disjoint_buffers(
    *,
    mutable: tuple[tuple[str, torch.Tensor], ...],
    read_only: tuple[tuple[str, torch.Tensor], ...],
) -> None:
    for index, (left_name, left) in enumerate(mutable):
        for right_name, right in mutable[index + 1 :]:
            if _overlaps(left, right):
                raise ValueError(
                    f"mutable buffers {left_name} and {right_name} must not overlap"
                )
        for right_name, right in read_only:
            if _overlaps(left, right):
                raise ValueError(
                    f"mutable buffer {left_name} must not overlap read-only "
                    f"tensor {right_name}"
                )


def _bind(
    plan: _Layout,
    *,
    _plan: Plan | None = None,
    scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    token_embedding: torch.Tensor,
    multi_state: torch.Tensor,
    token_norm_weight: torch.Tensor,
    state_norm_weight: torch.Tensor,
    embedding_fc_weight: torch.Tensor,
    hidden_fc_weight: torch.Tensor,
    output: torch.Tensor,
    tokens: int | None = None,
) -> Binding:
    """Bind fixed-capacity tensors without allocating runtime storage."""
    if not isinstance(plan, _Layout):
        raise TypeError("MTP binding requires a materialized layout")
    caps = plan.caps
    live_tokens = plan._live_tokens(tokens)
    scratch_storage = scratch_tensor(
        scratch,
        plan.scratch_specs(),
        owner="MTP feedback",
    )
    token_normalized, _ = materialize_scratch_view(
        scratch_storage,
        offset_bytes=plan.token_normalized_offset_bytes,
        shape=(plan.token_projection_rows, caps.hidden_size),
        dtype=caps.dtype,
    )
    state_partial_sums, _ = materialize_scratch_view(
        scratch_storage,
        offset_bytes=plan.state_partial_sums_offset_bytes,
        shape=(caps.max_tokens, caps.streams),
        dtype=torch.float32,
    )
    state_normalized, _ = materialize_scratch_view(
        scratch_storage,
        offset_bytes=plan.state_normalized_offset_bytes,
        shape=(
            plan.state_projection_rows // caps.streams,
            caps.streams,
            caps.hidden_size,
        ),
        dtype=caps.dtype,
    )
    token_path, _ = materialize_scratch_view(
        scratch_storage,
        offset_bytes=plan.token_path_offset_bytes,
        shape=(plan.token_projection_rows, caps.hidden_size),
        dtype=caps.dtype,
    )
    capacity_shapes = {
        "token_embedding": (caps.max_tokens, caps.hidden_size),
        "multi_state": (caps.max_tokens, caps.streams, caps.hidden_size),
        "token_norm_weight": (caps.hidden_size,),
        "state_norm_weight": (caps.streams * caps.hidden_size,),
        "embedding_fc_weight": (caps.hidden_size, caps.hidden_size),
        "hidden_fc_weight": (caps.hidden_size, caps.hidden_size),
        "output": plan.output_storage_shape(),
    }
    tensors = {
        "token_embedding": token_embedding,
        "multi_state": multi_state,
        "token_norm_weight": token_norm_weight,
        "state_norm_weight": state_norm_weight,
        "embedding_fc_weight": embedding_fc_weight,
        "hidden_fc_weight": hidden_fc_weight,
        "output": output,
    }
    for name, shape in capacity_shapes.items():
        _require_tensor(
            name,
            tensors[name],
            shape=shape,
            dtype=caps.dtype,
            device=caps.device,
        )
    for name in ("embedding_fc_weight", "hidden_fc_weight", "output"):
        tensor = tensors[name]
        ptr = _safe_data_ptr(tensor) if tensor.numel() else None
        if ptr is not None and ptr % TMA_ALIGNMENT_BYTES != 0:
            raise ValueError(
                f"MTP {name} must start at a {TMA_ALIGNMENT_BYTES}-byte aligned "
                f"address; got {ptr}"
            )

    _require_disjoint_buffers(
        mutable=(("scratch", scratch_storage), ("output", output)),
        read_only=tuple(
            (name, tensor) for name, tensor in tensors.items() if name != "output"
        ),
    )

    return Binding(
        _state=plan,
        plan=_plan,
        tokens=live_tokens,
        scratch=scratch_storage,
        token_normalized=token_normalized[:live_tokens],
        state_partial_sums=state_partial_sums[:live_tokens],
        state_normalized=state_normalized[:live_tokens],
        token_path=token_path[:live_tokens],
        token_embedding=token_embedding[:live_tokens],
        multi_state=multi_state[:live_tokens],
        token_norm_weight=token_norm_weight,
        state_norm_weight=state_norm_weight,
        embedding_fc_weight=embedding_fc_weight,
        hidden_fc_weight=hidden_fc_weight,
        output=output[:live_tokens],
    )


def run(binding: Binding, *, eps: float = 1e-6) -> torch.Tensor:
    """Write and return the caller-owned BF16 ``[T,S,H]`` draft input."""
    if not isinstance(binding, Binding):
        raise TypeError(f"binding must be Binding, got {type(binding)!r}")
    eps_value = _validate_eps(eps)
    if binding.plan is None:
        raise TypeError("MTP run requires a session-prepared binding")
    state = require_prepared(binding.plan, "sequence.mtp_feedback")
    if binding._state is not state.layout:
        raise ValueError("binding belongs to another prepared MTP layout")
    from ._kernels import run_mtp_feedback

    run_mtp_feedback(
        binding.token_embedding,
        binding.multi_state,
        binding.token_norm_weight,
        binding.state_norm_weight,
        binding.embedding_fc_weight,
        binding.hidden_fc_weight,
        binding.scratch,
        binding.output,
        eps=eps_value,
        plan=binding.plan,
    )
    return binding.output


__all__ = ["Caps", "Plan", "Binding", "plan", "bind", "run"]
