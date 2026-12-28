"""Prepared contiguous batched and packed-varlen attention declarations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import torch
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    current_plan,
    current_prepared_state,
)
from b12x.preparation.types import require_prepared

from ._contracts import (
    INT32_MAX,
    bump_versions,
    check_alignment,
    check_autograd_and_views,
    check_storage_bounds,
    require_exact_bool,
    require_tensor,
    require_writable_disjoint,
    validate_cuda_ordinal,
    validate_int32_bound,
    validate_sink_dtype,
    validate_sink_storage_tensor,
    validate_softmax_scale,
    validate_window_size,
)
from ._tuning import TUNING, VarlenAttentionConfig, VarlenAttentionQuery


def _dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def _batched_payload(query_payload, invocation):
    from b12x.attention._shared.contiguous import api as contiguous

    query = VarlenAttentionQuery(**dict(query_payload))
    values = dict(invocation)
    return (
        query,
        (
            tuple(values["q_shape"]),
            tuple(values["k_shape"]),
            tuple(values["v_shape"]),
            getattr(torch, values["dtype"]),
            bool(values["causal"]),
            int(values["window_size_left"]),
            int(values["window_size_right"]),
            bool(values["has_attention_sink_bias"]),
        ),
        contiguous,
    )


def _varlen_payload(query_payload, invocation):
    from b12x.attention._shared.contiguous import api as contiguous

    query = VarlenAttentionQuery(**dict(query_payload))
    values = dict(invocation)
    return (
        query,
        (
            tuple(values["q_shape"]),
            tuple(values["k_shape"]),
            tuple(values["v_shape"]),
            tuple(values["cu_seqlens_q_shape"]),
            tuple(values["cu_seqlens_k_shape"]),
            getattr(torch, values["dtype"]),
            bool(values["causal"]),
            int(values["window_size_left"]),
            int(values["window_size_right"]),
            bool(values["has_attention_sink_bias"]),
            int(values["max_seqlen_q"]),
            int(values["max_seqlen_k"]),
            bool(values.get("block_sparse", False)),
            bool(values.get("per_segment_tiles", False)),
        ),
        contiguous,
    )


@program_cache(scope="preparation")
def compile_batched_attention(query_payload, invocation, config_payload, ordinal):
    idx = validate_cuda_ordinal(ordinal)
    query, values, contiguous = _batched_payload(query_payload, invocation)
    config = VarlenAttentionConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    q_shape, k_shape, v_shape, dtype, causal, left, right, has_sink = values
    with torch.cuda.device(idx):
        return contiguous._compile_attention(
            q_shape,
            k_shape,
            v_shape,
            dtype,
            causal,
            left,
            right,
            has_sink,
            config.tile_m,
            config.tile_n,
        )


@program_cache(scope="preparation")
def compile_varlen_attention(query_payload, invocation, config_payload, ordinal):
    idx = validate_cuda_ordinal(ordinal)
    query, values, contiguous = _varlen_payload(query_payload, invocation)
    config = VarlenAttentionConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    if query.math_mode == "eager_bf16":
        from ._eager_bf16 import compile_programs

        return compile_programs(invocation, config, idx)
    (
        *shapes,
        dtype,
        causal,
        left,
        right,
        has_sink,
        max_q,
        max_k,
        block_sparse,
        per_segment_tiles,
    ) = values
    q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape = shapes
    with torch.cuda.device(idx):
        return contiguous._compile_varlen_attention(
            q_shape,
            k_shape,
            v_shape,
            cu_q_shape,
            cu_k_shape,
            dtype,
            causal,
            left,
            right,
            has_sink,
            max_q,
            max_k,
            config.tile_m,
            config.tile_n,
            block_sparse=bool(block_sparse),
            num_q_tiles=int(invocation["num_q_tiles"]),
            total_blocks_cap=int(invocation["total_blocks_cap"]),
            per_segment_tiles=bool(per_segment_tiles),
            q_stride=tuple(invocation["q_stride"]),
            k_stride=tuple(invocation["k_stride"]),
            v_stride=tuple(invocation["v_stride"]),
        )


@dataclass(frozen=True)
class BatchedBinding:
    plan: Plan | None
    binding: object
    sink_source: torch.Tensor | None = None
    sink_storage: torch.Tensor | None = None
    return_lse: bool = True
    _scratch: torch.Tensor | None = field(default=None, repr=False, compare=False)
    _lse_from_scratch: bool = field(default=False, repr=False, compare=False)


@dataclass(frozen=True)
class VarlenBinding:
    plan: Plan | None
    binding: object
    sink_source: torch.Tensor | None = None
    sink_storage: torch.Tensor | None = None
    block_indices: torch.Tensor | None = None
    block_offsets: torch.Tensor | None = None
    return_lse: bool = True
    _scratch: torch.Tensor | None = field(default=None, repr=False, compare=False)
    _lse_from_scratch: bool = field(default=False, repr=False, compare=False)


def _normalize_override(override) -> VarlenAttentionConfig | None:
    if override is None:
        return None
    if isinstance(override, VarlenAttentionConfig):
        return override
    if isinstance(override, Mapping):
        return VarlenAttentionConfig.from_config(FrozenMapping(override))
    raise TypeError(
        f"override must be a VarlenAttentionConfig or mapping, got {type(override).__name__}"
    )


def _validate_sparse_csr_tensors(
    plan_obj,
    block_indices: object,
    block_offsets: object,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not plan_obj.block_sparse:
        if block_indices is not None or block_offsets is not None:
            raise ValueError(
                "block_indices and block_offsets are only supported for block_sparse plans"
            )
        return None, None
    validated: list[torch.Tensor] = []
    for name, tensor, capacity in (
        ("block_indices", block_indices, plan_obj.total_blocks_cap),
        ("block_offsets", block_offsets, plan_obj.num_q_tiles + 1),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Sparse attention requires {name}")
        if (
            tensor.dtype != torch.int32
            or tensor.device != plan_obj.device
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or tensor.numel() < capacity
        ):
            raise ValueError(
                f"{name} must be contiguous CUDA int32 with capacity {capacity}"
            )
        check_storage_bounds(tensor, name=name)
        check_alignment(tensor, alignment=4, name=name)
        validated.append(tensor)
    return validated[0], validated[1]


def _validate_sink_binding_state(
    state,
    *,
    sink_source: torch.Tensor | None,
    sink_storage: torch.Tensor | None,
    bound_sink: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    from b12x.attention._shared.contiguous import api as contiguous

    if not state.plan.has_attention_sink_bias:
        if sink_source is not None:
            raise ValueError(
                "attention_sink_bias is not enabled for this prepared plan"
            )
        if sink_storage is not None and sink_storage is not state.sink_storage:
            raise ValueError("unexpected sink_storage for plan without attention sinks")
        if bound_sink is not None and bound_sink is not state.sink_storage:
            raise ValueError(
                "attention_sink_bias placeholder mismatch on prepared binding"
            )
        return None, None

    if state.sink_storage is not None:
        if sink_source is None:
            raise ValueError("attention_sink_bias is required by this prepared plan")
        require_tensor(sink_source, name="attention_sink_bias")
        validate_sink_dtype(sink_source)
        contiguous._validate_attention_sink_bias_metadata(
            sink_source,
            q_shape=state.plan.q_shape,
            device=state.plan.device,
        )
        check_storage_bounds(sink_source, name="attention_sink_bias")
        if (
            sink_storage is not state.sink_storage
            or bound_sink is not state.sink_storage
        ):
            raise ValueError("prepared attention sink_storage mismatch")
        validate_sink_storage_tensor(
            sink_storage,
            num_q_heads=int(state.plan.q_shape[-2]),
            device=state.plan.device,
            check_bounds_and_align=True,
        )
        return sink_source, sink_storage

    if sink_source is not None or sink_storage is not None:
        raise ValueError("unexpected sink conversion storage on direct-sink binding")
    if bound_sink is None:
        raise ValueError("attention_sink_bias is required by this prepared plan")
    require_tensor(bound_sink, name="attention_sink_bias")
    contiguous._validate_attention_sink_bias_metadata(
        bound_sink,
        q_shape=state.plan.q_shape,
        device=state.plan.device,
    )
    if bound_sink.dtype != torch.float32 or not bound_sink.is_contiguous():
        raise ValueError("prepared attention sink requires conversion storage")
    check_storage_bounds(bound_sink, name="attention_sink_bias")
    check_alignment(bound_sink, alignment=4, name="attention_sink_bias")
    return bound_sink, None


def _validate_live_binding_buffers(
    *,
    bounds_tensors: tuple[tuple[str, torch.Tensor], ...],
    align16_tensors: tuple[tuple[str, torch.Tensor], ...],
    align4_tensors: tuple[tuple[str, torch.Tensor], ...],
    all_tensors: tuple[tuple[str, torch.Tensor | None], ...],
    readonly: tuple[tuple[str, torch.Tensor | None], ...],
    output: torch.Tensor,
    lse: torch.Tensor,
    scratch: torch.Tensor | None,
    writable_sink: torch.Tensor | None,
    lse_from_scratch: bool,
    check_inference_mutation: bool,
) -> None:
    for name, tensor in bounds_tensors:
        check_storage_bounds(tensor, name=name)
    for name, tensor in align16_tensors:
        check_alignment(tensor, alignment=16, name=name)
    for name, tensor in align4_tensors:
        check_alignment(tensor, alignment=4, name=name)
    writable_names = {"out", "lse"}
    if lse_from_scratch and scratch is not None:
        writable_names.add("scratch")
    if writable_sink is not None:
        writable_names.add("sink_storage")
    check_autograd_and_views(
        all_tensors,
        writable_names=frozenset(writable_names),
        check_inference_mutation=check_inference_mutation,
    )
    if lse_from_scratch and scratch is not None:
        require_writable_disjoint(
            (
                ("out", output),
                ("scratch", scratch),
                ("sink_storage", writable_sink),
            ),
            readonly,
        )
        require_writable_disjoint(
            (
                ("out", output),
                ("lse", lse),
                ("sink_storage", writable_sink),
            ),
            readonly,
        )
    else:
        require_writable_disjoint(
            (
                ("out", output),
                ("lse", lse),
                ("scratch", scratch),
                ("sink_storage", writable_sink),
            ),
            readonly,
        )


@dataclass(frozen=True)
class _BatchedState:
    plan: object
    scratch_plan: object
    sink_storage: torch.Tensor | None

    @property
    def __b12x_dependencies__(self):
        return (self.plan,)

    def _sink(self, attention_sink_bias):
        from b12x.attention._shared.contiguous import api as contiguous

        if attention_sink_bias is not None:
            require_tensor(attention_sink_bias, name="attention_sink_bias")
            validate_sink_dtype(attention_sink_bias)
        sink = contiguous._validate_attention_sink_bias_metadata(
            attention_sink_bias,
            q_shape=self.plan.q_shape,
            device=self.plan.device,
        )
        if sink is None:
            if self.plan.has_attention_sink_bias:
                raise ValueError(
                    "attention_sink_bias is required by this prepared plan"
                )
            return self.sink_storage
        if not self.plan.has_attention_sink_bias:
            raise ValueError(
                "attention_sink_bias is not enabled for this prepared plan"
            )
        check_storage_bounds(sink, name="attention_sink_bias")
        if self.sink_storage is not None:
            return self.sink_storage
        if sink.dtype != torch.float32 or not sink.is_contiguous():
            raise ValueError("prepared attention sink requires conversion storage")
        check_alignment(sink, alignment=4, name="attention_sink_bias")
        return sink

    def _validate_live_binding(
        self,
        binding: BatchedBinding,
        *,
        check_inference_mutation: bool,
    ) -> None:
        from b12x.attention._shared.contiguous import api as contiguous

        inner = binding.binding
        if not isinstance(inner, contiguous.AttentionBinding):
            raise TypeError("BatchedBinding wraps an invalid native binding")
        if inner.plan is not self.plan:
            raise ValueError("BatchedBinding belongs to another prepared plan")
        for name, tensor in (
            ("q", inner.q),
            ("k", inner.k),
            ("v", inner.v),
            ("out", inner.output),
            ("lse", inner.lse),
        ):
            require_tensor(tensor, name=name)
        if (
            min(inner.q.shape, default=0) <= 0
            or min(inner.k.shape, default=0) <= 0
            or min(inner.v.shape, default=0) <= 0
        ):
            raise ValueError("batched attention requires positive tensor dimensions")
        q_shape, k_shape, v_shape, device, dtype = contiguous._validate_forward_inputs(
            inner.q, inner.k, inner.v
        )
        if k_shape[-3] != v_shape[-3]:
            raise ValueError("k and v must have the same sequence length")
        contiguous._validate_attention_inputs_against_plan(
            q_shape=q_shape,
            k_shape=k_shape,
            v_shape=v_shape,
            device=device,
            dtype=dtype,
            plan=self.plan,
        )
        contiguous._validate_attention_output_lse(
            output=inner.output, lse=inner.lse, plan=self.plan
        )
        validate_softmax_scale(inner.softmax_scale, head_dim=q_shape[-1])
        scratch = binding._scratch
        if scratch is not None:
            require_tensor(scratch, name="scratch")
            scratch_tensor(
                scratch,
                self.scratch_plan.scratch_specs(),
                owner="contiguous attention",
            )
            check_storage_bounds(scratch, name="scratch")
            if binding._lse_from_scratch:
                check_alignment(scratch, alignment=4, name="scratch")
        readonly_sink, writable_sink = _validate_sink_binding_state(
            self,
            sink_source=binding.sink_source,
            sink_storage=binding.sink_storage,
            bound_sink=inner.attention_sink_bias,
        )
        _validate_live_binding_buffers(
            bounds_tensors=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("out", inner.output),
                ("lse", inner.lse),
            ),
            align16_tensors=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("out", inner.output),
            ),
            align4_tensors=(("lse", inner.lse),),
            all_tensors=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("out", inner.output),
                ("lse", inner.lse),
                ("scratch", scratch),
                ("attention_sink_bias", readonly_sink),
                ("sink_storage", writable_sink),
            ),
            readonly=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("attention_sink_bias", readonly_sink),
            ),
            output=inner.output,
            lse=inner.lse,
            scratch=scratch,
            writable_sink=writable_sink,
            lse_from_scratch=binding._lse_from_scratch,
            check_inference_mutation=check_inference_mutation,
        )

    def bind(
        self,
        *,
        plan: Plan | None = None,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        softmax_scale=None,
        attention_sink_bias=None,
    ):
        if plan is not None and not isinstance(plan, Plan):
            raise TypeError("plan must be a Plan or None")
        require_tensor(q, name="q")
        require_tensor(k, name="k")
        require_tensor(v, name="v")
        if out is not None:
            require_tensor(out, name="out")
        if lse is not None:
            require_tensor(lse, name="lse")
        if q.ndim not in (3, 4):
            raise ValueError(f"q must be rank-3 or rank-4, got rank {q.ndim}")
        if (
            min(q.shape, default=0) <= 0
            or min(k.shape, default=0) <= 0
            or min(v.shape, default=0) <= 0
        ):
            raise ValueError("batched attention requires positive tensor dimensions")
        resolved_scale = validate_softmax_scale(
            softmax_scale, head_dim=int(q.shape[-1])
        )
        arena = scratch_tensor(
            scratch,
            self.scratch_plan.scratch_specs(),
            owner="contiguous attention",
        )
        lse_from_scratch = out is not None and lse is None
        if lse_from_scratch:
            check_alignment(arena, alignment=4, name="scratch")
        sink = self._sink(attention_sink_bias)
        with torch.cuda.device(self.plan.device):
            binding = self.scratch_plan.bind(
                scratch=arena,
                out=out,
                lse=lse,
                q=q,
                k=k,
                v=v,
                softmax_scale=resolved_scale,
                attention_sink_bias=sink if self.plan.has_attention_sink_bias else None,
            )
        if not self.plan.has_attention_sink_bias:
            binding = replace(binding, attention_sink_bias=sink)
        wrapped = BatchedBinding(
            plan,
            binding,
            attention_sink_bias
            if self.sink_storage is not None and attention_sink_bias is not None
            else None,
            self.sink_storage if attention_sink_bias is not None else None,
            return_lse=lse is not None or out is None,
            _scratch=arena,
            _lse_from_scratch=lse_from_scratch,
        )
        self._validate_live_binding(wrapped, check_inference_mutation=False)
        return wrapped

    def run(self, binding):
        if not isinstance(binding, BatchedBinding):
            raise TypeError("run_batched requires a prepared BatchedBinding")
        self._validate_live_binding(binding, check_inference_mutation=True)
        from b12x.attention._shared.contiguous.api import b12x_attention_forward

        with torch.cuda.device(binding.binding.q.device):
            if binding.sink_source is not None:
                with torch.no_grad():
                    binding.sink_storage.copy_(binding.sink_source)
            output, lse = b12x_attention_forward(binding=binding.binding)
        bump_versions(
            binding.binding.output,
            binding.binding.lse,
            binding._scratch if binding._lse_from_scratch else None,
        )
        return output, lse


@dataclass(frozen=True)
class _VarlenState:
    plan: object
    scratch_plan: object
    sink_storage: torch.Tensor | None

    @property
    def __b12x_dependencies__(self):
        return (self.plan,)

    def _sink(self, attention_sink_bias):
        from b12x.attention._shared.contiguous import api as contiguous

        if attention_sink_bias is not None:
            require_tensor(attention_sink_bias, name="attention_sink_bias")
            validate_sink_dtype(attention_sink_bias)
        sink = contiguous._validate_attention_sink_bias_metadata(
            attention_sink_bias,
            q_shape=self.plan.q_shape,
            device=self.plan.device,
        )
        if sink is None:
            if self.plan.has_attention_sink_bias:
                raise ValueError(
                    "attention_sink_bias is required by this prepared plan"
                )
            return self.sink_storage
        if not self.plan.has_attention_sink_bias:
            raise ValueError(
                "attention_sink_bias is not enabled for this prepared plan"
            )
        check_storage_bounds(sink, name="attention_sink_bias")
        if self.sink_storage is not None:
            return self.sink_storage
        if sink.dtype != torch.float32 or not sink.is_contiguous():
            raise ValueError("prepared attention sink requires conversion storage")
        check_alignment(sink, alignment=4, name="attention_sink_bias")
        return sink

    def _validate_live_binding(
        self,
        binding: VarlenBinding,
        *,
        check_inference_mutation: bool,
    ) -> None:
        from b12x.attention._shared.contiguous import api as contiguous

        inner = binding.binding
        if not isinstance(inner, contiguous.VarlenAttentionBinding):
            raise TypeError("VarlenBinding wraps an invalid native binding")
        if inner.plan is not self.plan:
            raise ValueError("VarlenBinding belongs to another prepared plan")
        for name, tensor in (
            ("q", inner.q),
            ("k", inner.k),
            ("v", inner.v),
            ("cu_seqlens_q", inner.cu_seqlens_q),
            ("cu_seqlens_k", inner.cu_seqlens_k),
            ("out", inner.output),
            ("lse", inner.lse),
        ):
            require_tensor(tensor, name=name)
        if (
            min(inner.q.shape, default=0) <= 0
            or min(inner.k.shape, default=0) <= 0
            or min(inner.v.shape, default=0) <= 0
        ):
            raise ValueError("varlen attention requires positive tensor capacities")
        q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape, device, dtype = (
            contiguous._validate_varlen_inputs(
                inner.q,
                inner.k,
                inner.v,
                inner.cu_seqlens_q,
                inner.cu_seqlens_k,
            )
        )
        if k_shape[0] != v_shape[0]:
            raise ValueError("k and v must have the same number of KV rows")
        if cu_q_shape[0] < 2:
            raise ValueError(
                "cu_seqlens_q and cu_seqlens_k must contain at least one segment"
            )
        for name, val in (
            ("q_rows", q_shape[0]),
            ("k_rows", k_shape[0]),
            ("cu_seqlens_q", cu_q_shape[0]),
            ("q_row_stride", int(inner.q.stride(0))),
            ("k_row_stride", int(inner.k.stride(0))),
            ("v_row_stride", int(inner.v.stride(0))),
        ):
            validate_int32_bound(val, name=name)
        if inner.max_seqlen_q is not None:
            max_q = _explicit_max_seqlen(inner.max_seqlen_q, name="max_seqlen_q")
            if max_q > self.plan.max_seqlen_q:
                raise ValueError(
                    f"max_seqlen_q mismatch: plan has {self.plan.max_seqlen_q}, got {max_q}"
                )
        if inner.max_seqlen_k is not None:
            max_k = _explicit_max_seqlen(inner.max_seqlen_k, name="max_seqlen_k")
            if max_k > self.plan.max_seqlen_k:
                raise ValueError(
                    f"max_seqlen_k mismatch: plan has {self.plan.max_seqlen_k}, got {max_k}"
                )
        if inner.causal is not None:
            causal_val = require_exact_bool(inner.causal, name="causal")
            if causal_val != self.plan.causal:
                raise ValueError(
                    f"causal mismatch: plan has {self.plan.causal}, got {causal_val}"
                )
        if inner.window_size is not None:
            left, right = validate_window_size(inner.window_size)
            if (left, right) != (
                self.plan.window_size_left,
                self.plan.window_size_right,
            ):
                raise ValueError(
                    "window_size mismatch: "
                    f"plan has {(self.plan.window_size_left, self.plan.window_size_right)}, "
                    f"got {(left, right)}"
                )
        contiguous._validate_varlen_inputs_against_plan(
            q_stride=tuple(inner.q.stride()),
            k_stride=tuple(inner.k.stride()),
            v_stride=tuple(inner.v.stride()),
            q_shape=q_shape,
            k_shape=k_shape,
            v_shape=v_shape,
            cu_seqlens_q_shape=cu_q_shape,
            cu_seqlens_k_shape=cu_k_shape,
            device=device,
            dtype=dtype,
            plan=self.plan,
        )
        contiguous._validate_attention_output_lse(
            output=inner.output, lse=inner.lse, plan=self.plan
        )
        validate_softmax_scale(inner.softmax_scale, head_dim=q_shape[-1])
        block_indices, block_offsets = _validate_sparse_csr_tensors(
            self.plan,
            binding.block_indices,
            binding.block_offsets,
        )
        scratch = binding._scratch
        if scratch is not None:
            require_tensor(scratch, name="scratch")
            scratch_tensor(
                scratch,
                self.scratch_plan.scratch_specs(),
                owner="varlen contiguous attention",
            )
            check_storage_bounds(scratch, name="scratch")
            if binding._lse_from_scratch:
                check_alignment(scratch, alignment=4, name="scratch")
        readonly_sink, writable_sink = _validate_sink_binding_state(
            self,
            sink_source=binding.sink_source,
            sink_storage=binding.sink_storage,
            bound_sink=inner.attention_sink_bias,
        )
        _validate_live_binding_buffers(
            bounds_tensors=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("cu_seqlens_q", inner.cu_seqlens_q),
                ("cu_seqlens_k", inner.cu_seqlens_k),
                ("out", inner.output),
                ("lse", inner.lse),
            ),
            align16_tensors=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("out", inner.output),
            ),
            align4_tensors=(
                ("lse", inner.lse),
                ("cu_seqlens_q", inner.cu_seqlens_q),
                ("cu_seqlens_k", inner.cu_seqlens_k),
            ),
            all_tensors=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("cu_seqlens_q", inner.cu_seqlens_q),
                ("cu_seqlens_k", inner.cu_seqlens_k),
                ("out", inner.output),
                ("lse", inner.lse),
                ("scratch", scratch),
                ("attention_sink_bias", readonly_sink),
                ("sink_storage", writable_sink),
                ("block_indices", block_indices),
                ("block_offsets", block_offsets),
            ),
            readonly=(
                ("q", inner.q),
                ("k", inner.k),
                ("v", inner.v),
                ("cu_seqlens_q", inner.cu_seqlens_q),
                ("cu_seqlens_k", inner.cu_seqlens_k),
                ("attention_sink_bias", readonly_sink),
                ("block_indices", block_indices),
                ("block_offsets", block_offsets),
            ),
            output=inner.output,
            lse=inner.lse,
            scratch=scratch,
            writable_sink=writable_sink,
            lse_from_scratch=binding._lse_from_scratch,
            check_inference_mutation=check_inference_mutation,
        )

    def _bind_impl(
        self,
        *,
        plan: Plan | None = None,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=None,
        window_size=None,
        attention_sink_bias=None,
        block_indices=None,
        block_offsets=None,
        validate: bool,
    ):
        if plan is not None and not isinstance(plan, Plan):
            raise TypeError("plan must be a Plan or None")
        require_tensor(q, name="q")
        require_tensor(k, name="k")
        require_tensor(v, name="v")
        require_tensor(cu_seqlens_q, name="cu_seqlens_q")
        if cu_seqlens_k is not None:
            require_tensor(cu_seqlens_k, name="cu_seqlens_k")
        if out is not None:
            require_tensor(out, name="out")
        if lse is not None:
            require_tensor(lse, name="lse")
        if q.ndim != 3:
            raise ValueError("varlen attention expects packed rank-3 q/k/v tensors")
        if (
            min(q.shape, default=0) <= 0
            or min(k.shape, default=0) <= 0
            or min(v.shape, default=0) <= 0
        ):
            raise ValueError("varlen attention requires positive tensor capacities")
        if max_seqlen_q is not None:
            max_seqlen_q = _explicit_max_seqlen(max_seqlen_q, name="max_seqlen_q")
        if max_seqlen_k is not None:
            max_seqlen_k = _explicit_max_seqlen(max_seqlen_k, name="max_seqlen_k")
        if causal is not None:
            causal = require_exact_bool(causal, name="causal")
        if window_size is not None:
            window_size = validate_window_size(window_size)
        resolved_scale = validate_softmax_scale(
            softmax_scale, head_dim=int(q.shape[-1])
        )
        if validate:
            block_indices, block_offsets = _validate_sparse_csr_tensors(
                self.plan, block_indices, block_offsets
            )
        arena = scratch_tensor(
            scratch,
            self.scratch_plan.scratch_specs(),
            owner="varlen contiguous attention",
        )
        lse_from_scratch = out is not None and lse is None
        if lse_from_scratch:
            check_alignment(arena, alignment=4, name="scratch")
        sink = self._sink(attention_sink_bias)
        with torch.cuda.device(self.plan.device):
            binding = self.scratch_plan.bind(
                scratch=arena,
                out=out,
                lse=lse,
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=resolved_scale,
                causal=causal,
                window_size=window_size,
                attention_sink_bias=sink if self.plan.has_attention_sink_bias else None,
            )
        if not self.plan.has_attention_sink_bias:
            binding = replace(binding, attention_sink_bias=sink)
        wrapped = VarlenBinding(
            plan,
            binding,
            attention_sink_bias
            if self.sink_storage is not None and attention_sink_bias is not None
            else None,
            self.sink_storage if attention_sink_bias is not None else None,
            block_indices,
            block_offsets,
            return_lse=lse is not None or out is None,
            _scratch=arena,
            _lse_from_scratch=lse_from_scratch,
        )
        if validate:
            self._validate_live_binding(wrapped, check_inference_mutation=False)
        return wrapped

    def bind(
        self,
        *,
        plan: Plan | None = None,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=None,
        window_size=None,
        attention_sink_bias=None,
        block_indices=None,
        block_offsets=None,
    ):
        return self._bind_impl(
            plan=plan,
            scratch=scratch,
            out=out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            attention_sink_bias=attention_sink_bias,
            block_indices=block_indices,
            block_offsets=block_offsets,
            validate=True,
        )

    def _bind_for_run_out(
        self,
        *,
        scratch,
        out,
        lse,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        attention_sink_bias,
        block_indices,
        block_offsets,
    ):
        return self._bind_impl(
            scratch=scratch,
            out=out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            attention_sink_bias=attention_sink_bias,
            block_indices=block_indices,
            block_offsets=block_offsets,
            validate=False,
        )

    def run(self, binding):
        if not isinstance(binding, VarlenBinding):
            raise TypeError("run requires a prepared VarlenBinding")
        self._validate_live_binding(binding, check_inference_mutation=True)
        from b12x.attention._shared.contiguous.api import b12x_varlen_attention_forward

        with torch.cuda.device(binding.binding.q.device):
            if binding.sink_source is not None:
                with torch.no_grad():
                    binding.sink_storage.copy_(binding.sink_source)
            output, lse = b12x_varlen_attention_forward(
                binding=binding.binding,
                block_indices=getattr(binding, "block_indices", None),
                block_offsets=getattr(binding, "block_offsets", None),
            )
        bump_versions(
            binding.binding.output,
            binding.binding.lse,
            binding._scratch if binding._lse_from_scratch else None,
        )
        return output, lse


def _explicit_max_seqlen(value, *, name: str) -> int:
    if value is None:
        raise ValueError(
            f"{name} must be an explicit host integer for prepared varlen attention"
        )
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    if type(value) is not int:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    if value < 0 or value > INT32_MAX:
        raise ValueError(f"{name} must be a non-negative int32 integer, got {value!r}")
    return value


def _batched_invocation(q, k, v, *, causal, window_size, attention_sink_bias):
    from b12x.attention._shared.contiguous import api as contiguous

    require_tensor(q, name="q")
    require_tensor(k, name="k")
    require_tensor(v, name="v")
    if attention_sink_bias is not None:
        require_tensor(attention_sink_bias, name="attention_sink_bias")
        validate_sink_dtype(attention_sink_bias)
    causal = require_exact_bool(causal, name="causal")
    if (
        min(q.shape, default=0) <= 0
        or min(k.shape, default=0) <= 0
        or min(v.shape, default=0) <= 0
    ):
        raise ValueError("batched attention requires positive tensor dimensions")
    q_shape, k_shape, v_shape, device, dtype = contiguous._validate_forward_inputs(
        q, k, v
    )
    if k_shape[-3] != v_shape[-3]:
        raise ValueError("k and v must have the same sequence length")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        check_storage_bounds(tensor, name=name)
        check_alignment(tensor, alignment=16, name=name)
        if tensor.is_neg() or tensor.is_conj():
            raise ValueError(f"{name} must not be a lazy negative or conjugate view")
    sink = contiguous._validate_attention_sink_bias_metadata(
        attention_sink_bias,
        q_shape=q_shape,
        device=device,
    )
    if sink is not None:
        check_storage_bounds(sink, name="attention_sink_bias")
        if sink.is_neg() or sink.is_conj():
            raise ValueError(
                "attention_sink_bias must not be a lazy negative or conjugate view"
            )
    left, right = validate_window_size(window_size)
    batch_dims, seqlen_q, q_heads, q_dim = contiguous._seq_dims(q_shape)
    _, seqlen_k, kv_heads, _ = contiguous._seq_dims(k_shape)
    batch_size = batch_dims[0] if batch_dims else 1
    query_rows = seqlen_q * batch_size
    kv_rows = seqlen_k * batch_size
    for name, val in (
        ("batch_size", batch_size),
        ("seqlen_q", seqlen_q),
        ("seqlen_k", seqlen_k),
        ("query_rows", query_rows),
        ("kv_rows", kv_rows),
    ):
        validate_int32_bound(val, name=name)
    query = VarlenAttentionQuery(
        variant="batched",
        dtype=_dtype_name(dtype),
        causal=causal,
        batch_size=batch_size,
        q_heads=q_heads,
        kv_heads=kv_heads,
        q_head_dim=q_dim,
        v_head_dim=v_shape[-1],
        query_rows=query_rows,
        kv_rows=kv_rows,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        window_size_left=left,
        window_size_right=right,
    )
    TUNING.validate_query(query, None)
    return query, FrozenMapping(
        {
            "q_shape": q_shape,
            "k_shape": k_shape,
            "v_shape": v_shape,
            "dtype": _dtype_name(dtype),
            "causal": causal,
            "window_size_left": left,
            "window_size_right": right,
            "has_attention_sink_bias": sink is not None,
            "sink_requires_copy": contiguous._attention_sink_requires_copy(sink),
        }
    )


def _varlen_invocation(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    *,
    max_seqlen_q,
    max_seqlen_k,
    causal,
    window_size,
    attention_sink_bias,
    block_sparse=False,
    per_segment_tiles=False,
    num_q_tiles=0,
    total_blocks_cap=0,
    math_mode="flash",
):
    from b12x.attention._shared.contiguous import api as contiguous

    require_tensor(q, name="q")
    require_tensor(k, name="k")
    require_tensor(v, name="v")
    require_tensor(cu_seqlens_q, name="cu_seqlens_q")
    if cu_seqlens_k is None:
        cu_seqlens_k = cu_seqlens_q
    else:
        require_tensor(cu_seqlens_k, name="cu_seqlens_k")
    if attention_sink_bias is not None:
        require_tensor(attention_sink_bias, name="attention_sink_bias")
        validate_sink_dtype(attention_sink_bias)
    causal = require_exact_bool(causal, name="causal")
    block_sparse = require_exact_bool(block_sparse, name="block_sparse")
    per_segment_tiles = require_exact_bool(per_segment_tiles, name="per_segment_tiles")
    if type(math_mode) is not str or math_mode not in ("flash", "eager_bf16"):
        raise ValueError(f"unsupported attention math mode {math_mode!r}")
    if not block_sparse:
        if per_segment_tiles:
            raise ValueError("per_segment_tiles requires block_sparse=True")
        if type(num_q_tiles) is not int or num_q_tiles != 0:
            raise ValueError("num_q_tiles must be 0 when block_sparse=False")
        if type(total_blocks_cap) is not int or total_blocks_cap != 0:
            raise ValueError("total_blocks_cap must be 0 when block_sparse=False")
    if (
        min(q.shape, default=0) <= 0
        or min(k.shape, default=0) <= 0
        or min(v.shape, default=0) <= 0
    ):
        raise ValueError("varlen attention requires positive tensor capacities")
    q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape, device, dtype = (
        contiguous._validate_varlen_inputs(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            allow_row_padding=math_mode == "flash",
        )
    )
    if k_shape[0] != v_shape[0]:
        raise ValueError("k and v must have the same number of KV rows")
    if cu_q_shape[0] < 2:
        raise ValueError(
            "cu_seqlens_q and cu_seqlens_k must contain at least one segment"
        )
    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        check_storage_bounds(tensor, name=name)
        if tensor.is_neg() or tensor.is_conj():
            raise ValueError(f"{name} must not be a lazy negative or conjugate view")
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        check_alignment(tensor, alignment=16, name=name)
    for name, tensor in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        check_alignment(tensor, alignment=4, name=name)
    sink = contiguous._validate_attention_sink_bias_metadata(
        attention_sink_bias,
        q_shape=q_shape,
        device=device,
    )
    if sink is not None:
        check_storage_bounds(sink, name="attention_sink_bias")
        if sink.is_neg() or sink.is_conj():
            raise ValueError(
                "attention_sink_bias must not be a lazy negative or conjugate view"
            )
    max_q = _explicit_max_seqlen(max_seqlen_q, name="max_seqlen_q")
    max_k = _explicit_max_seqlen(max_seqlen_k, name="max_seqlen_k")
    left, right = validate_window_size(window_size)
    total_q, q_heads, q_dim = q_shape
    total_k, kv_heads, _ = k_shape
    for name, val in (
        ("q_rows", total_q),
        ("k_rows", total_k),
        ("cu_seqlens_q", cu_q_shape[0]),
        ("q_row_stride", int(q.stride(0))),
        ("k_row_stride", int(k.stride(0))),
        ("v_row_stride", int(v.stride(0))),
    ):
        validate_int32_bound(val, name=name)
    if math_mode == "eager_bf16":
        from ._eager_bf16 import validate_extents

        validate_extents(q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape)
    query = VarlenAttentionQuery(
        variant="varlen",
        dtype=_dtype_name(dtype),
        causal=causal,
        batch_size=cu_q_shape[0] - 1,
        q_heads=q_heads,
        kv_heads=kv_heads,
        q_head_dim=q_dim,
        v_head_dim=v_shape[-1],
        query_rows=total_q,
        kv_rows=total_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        block_sparse=block_sparse,
        per_segment_tiles=per_segment_tiles,
        math_mode=math_mode,
        q_row_stride=int(q.stride(0)),
        k_row_stride=int(k.stride(0)),
        v_row_stride=int(v.stride(0)),
        window_size_left=left,
        window_size_right=right,
    )
    TUNING.validate_query(query, None)
    if math_mode == "eager_bf16" and (left != -1 or right != -1 or sink is not None):
        raise ValueError("eager_bf16 does not support local windows or attention sinks")
    return query, FrozenMapping(
        {
            "q_shape": q_shape,
            "k_shape": k_shape,
            "v_shape": v_shape,
            "q_stride": tuple(q.stride()),
            "k_stride": tuple(k.stride()),
            "v_stride": tuple(v.stride()),
            "cu_seqlens_q_shape": cu_q_shape,
            "cu_seqlens_k_shape": cu_k_shape,
            "dtype": _dtype_name(dtype),
            "causal": causal,
            "window_size_left": left,
            "window_size_right": right,
            "has_attention_sink_bias": sink is not None,
            "sink_requires_copy": contiguous._attention_sink_requires_copy(sink),
            "max_seqlen_q": max_q,
            "max_seqlen_k": max_k,
            "block_sparse": block_sparse,
            "per_segment_tiles": per_segment_tiles,
            "num_q_tiles": num_q_tiles if type(num_q_tiles) is int else 0,
            "total_blocks_cap": (
                total_blocks_cap if type(total_blocks_cap) is int else 0
            ),
            "math_mode": math_mode,
        }
    )


def _sink_memory(invocation, device):
    values = dict(invocation)
    from b12x.preparation.types import _owned_tensor_nbytes

    if not values["has_attention_sink_bias"]:
        from b12x.attention._shared.contiguous.api import (
            _attention_sink_placeholder_resident,
        )

        resident = _owned_tensor_nbytes(
            (_attention_sink_placeholder_resident(device.ordinal),)
        )
        return (
            PersistentMemory(
                ("contiguous_attention.sink_placeholder", device.ordinal),
                4,
                resident,
            ),
        )
    if values["sink_requires_copy"]:
        state = current_prepared_state()
        resident = (
            _owned_tensor_nbytes((state.sink_storage,))
            if isinstance(state, (_BatchedState, _VarlenState))
            else 0
        )
        return (
            PersistentMemory(
                (
                    "contiguous_attention.sink_conversion",
                    current_plan(),
                    device.ordinal,
                ),
                int(values["q_shape"][-2]) * 4,
                resident,
            ),
        )
    return ()


def _sink_storage(invocation, device):
    from b12x.attention._shared.contiguous import api as contiguous

    idx = validate_cuda_ordinal(device.ordinal)
    values = dict(invocation)
    with torch.cuda.device(idx):
        if not values["has_attention_sink_bias"]:
            return contiguous._attention_sink_placeholder(idx)
        if values["sink_requires_copy"]:
            from b12x._lib.device_constants import allocate_constant

            return allocate_constant(
                (int(values["q_shape"][-2]),),
                dtype=torch.float32,
                device=torch.device("cuda", idx),
            )
    return None


def _batched_memory(invocation, device):
    from b12x.attention._shared.contiguous import api as contiguous

    values = dict(invocation)
    layout = contiguous._attention_scratch_layout(
        q_shape=tuple(values["q_shape"]),
        v_shape=tuple(values["v_shape"]),
        dtype=getattr(torch, values["dtype"]),
    )
    return MemoryRequirements(
        scratch=(
            scratch_buffer_spec(
                "contiguous_attention.scratch",
                nbytes=layout.nbytes,
                device=torch.device("cuda", device.ordinal),
            ),
        ),
        persistent=_sink_memory(invocation, device),
    )


def _varlen_memory(invocation, device):
    if invocation.get("math_mode", "flash") == "eager_bf16":
        from ._eager_bf16 import scratch_spec

        return MemoryRequirements(scratch=(scratch_spec(invocation, device.ordinal),))
    from b12x.attention._shared.contiguous import api as contiguous

    values = dict(invocation)
    layout = contiguous._attention_scratch_layout(
        q_shape=tuple(values["q_shape"]),
        v_shape=tuple(values["v_shape"]),
        dtype=getattr(torch, values["dtype"]),
    )
    return MemoryRequirements(
        scratch=(
            scratch_buffer_spec(
                "varlen_contiguous_attention.scratch",
                nbytes=layout.nbytes,
                device=torch.device("cuda", device.ordinal),
            ),
        ),
        persistent=_sink_memory(invocation, device),
    )


def plan_batched(
    q, k, v, *, causal=True, window_size=None, attention_sink_bias=None, override=None
):
    query, invocation = _batched_invocation(
        q,
        k,
        v,
        causal=causal,
        window_size=window_size,
        attention_sink_bias=attention_sink_bias,
    )
    resolved_override = _normalize_override(override)
    if resolved_override is not None:
        TUNING.validate_config(query, resolved_override, None)

    def materialize(selection, device):
        idx = validate_cuda_ordinal(device.ordinal)
        _, values, contiguous = _batched_payload(
            TUNING.encode_query(replace(query, autotune_effort="default")),
            invocation,
        )
        q_shape, k_shape, v_shape, dtype, selected_causal, left, right, has_sink = (
            values
        )
        with torch.cuda.device(idx):
            concrete = contiguous._get_attention_plan(
                q_shape,
                k_shape,
                v_shape,
                idx,
                dtype,
                selected_causal,
                left,
                right,
                has_sink,
                selection.config.tile_m,
                selection.config.tile_n,
            )
            load_programs(concrete)
            return _BatchedState(
                concrete,
                contiguous.plan_attention_scratch(concrete),
                _sink_storage(invocation, device),
            )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=resolved_override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.attention.varlen._preparation:compile_batched_attention",
                TUNING.encode_query(replace(query, autotune_effort="default")),
                invocation.to_dict(),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, device: _batched_memory(invocation, device),
        _materialize=materialize,
        _device=q.device,
    )


def plan(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k=None,
    *,
    max_seqlen_q,
    max_seqlen_k,
    causal=False,
    window_size=None,
    attention_sink_bias=None,
    override=None,
    block_sparse=False,
    num_q_tiles=0,
    total_blocks_cap=0,
    per_segment_tiles=False,
    math_mode="flash",
):
    """Prepare row and segment capacities for packed varlen attention.

    Sparse lists use the override's tile sizes, or the default configuration's
    sizes when no override is supplied. Tuning preserves this CSR geometry.
    Lists are authoritative; causal and local masks are not reapplied. Offsets
    must be monotonic, begin at zero, and stay within total_blocks_cap. Listed
    K block IDs must be valid for each segment using that list. Per-segment
    lists require every segment's starting Q offset to be tile_m-aligned.
    Callers producing mutable CSR tensors must preserve these value invariants
    across replay. Binding validates storage metadata without reading GPU values.

    Bindings may use fewer packed rows or segments than the planning tensors.
    Head dimensions, dtype, and input strides remain fixed. Packed inputs may
    have row padding with contiguous heads and 16-byte-aligned row strides.
    GPU cumulative lengths must describe the bound tensors; supplied maximum lengths must not
    exceed the prepared limits. Live shapes never select or compile a program.

    ``math_mode="eager_bf16"`` rounds QK and scaled scores to BF16, performs
    FP32 softmax, and rounds normalized probabilities to BF16 before PV. Two
    tiled passes retain linear-size row statistics without a score matrix.
    This mode requires contiguous BF16 inputs, equal Q/KV heads, and dense
    noncausal attention without local windows or attention sinks. The default ``"flash"`` retains
    FP32 scores and rounds unnormalized tile probabilities before PV.
    """
    query, invocation = _varlen_invocation(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        causal=causal,
        window_size=window_size,
        attention_sink_bias=attention_sink_bias,
        block_sparse=block_sparse,
        per_segment_tiles=per_segment_tiles,
        num_q_tiles=num_q_tiles,
        total_blocks_cap=total_blocks_cap,
        math_mode=math_mode,
    )
    resolved_override = _normalize_override(override)

    if block_sparse:
        from ._tuning import _default_config

        config = (
            resolved_override
            if resolved_override is not None
            else _default_config(query, None)
        )
        TUNING.validate_config(query, config, None)
        query = replace(query, block_tile_m=config.tile_m, block_tile_n=config.tile_n)
        TUNING.validate_query(query, None)
        TUNING.validate_config(query, config, None)
        required_tiles = (
            (query.query_rows + config.tile_m - 1) // config.tile_m
            if per_segment_tiles
            else (query.max_seqlen_q + config.tile_m - 1) // config.tile_m
        )
        if type(num_q_tiles) is not int or num_q_tiles < max(1, required_tiles):
            raise ValueError(
                f"Sparse attention requires at least {max(1, required_tiles)} query tiles"
            )
        if num_q_tiles + 1 > INT32_MAX:
            raise ValueError(
                f"Sparse attention num_q_tiles={num_q_tiles} exceeds int32 bounds"
            )
        if type(total_blocks_cap) is not int or total_blocks_cap < 0:
            raise ValueError(
                "Sparse attention block capacity must be a nonnegative integer"
            )
        if total_blocks_cap > INT32_MAX:
            raise ValueError(
                f"Sparse attention total_blocks_cap={total_blocks_cap} exceeds int32 bounds"
            )
        inv_dict = invocation.to_dict()
        inv_dict["num_q_tiles"] = num_q_tiles
        inv_dict["total_blocks_cap"] = total_blocks_cap
        invocation = FrozenMapping(inv_dict)
    elif resolved_override is not None:
        TUNING.validate_config(query, resolved_override, None)

    def materialize(selection, device):
        idx = validate_cuda_ordinal(device.ordinal)
        if query.math_mode == "eager_bf16":
            from ._eager_bf16 import materialize

            return materialize(invocation, selection.config, idx)
        _, values, contiguous = _varlen_payload(
            TUNING.encode_query(replace(query, autotune_effort="default")),
            invocation,
        )
        (
            *shapes,
            dtype,
            selected_causal,
            left,
            right,
            has_sink,
            max_q,
            max_k,
            selected_block_sparse,
            selected_per_segment_tiles,
        ) = values
        q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape = shapes
        with torch.cuda.device(idx):
            concrete = contiguous._get_varlen_attention_plan(
                q_shape,
                k_shape,
                v_shape,
                cu_q_shape,
                cu_k_shape,
                idx,
                dtype,
                selected_causal,
                left,
                right,
                has_sink,
                max_q,
                max_k,
                selection.config.tile_m,
                selection.config.tile_n,
                block_sparse=bool(selected_block_sparse),
                num_q_tiles=int(invocation["num_q_tiles"]),
                total_blocks_cap=int(invocation["total_blocks_cap"]),
                per_segment_tiles=bool(selected_per_segment_tiles),
                q_stride=tuple(invocation["q_stride"]),
                k_stride=tuple(invocation["k_stride"]),
                v_stride=tuple(invocation["v_stride"]),
            )
            load_programs(concrete)
            return _VarlenState(
                concrete,
                contiguous.plan_varlen_attention_scratch(concrete),
                _sink_storage(invocation, device),
            )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=resolved_override,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.attention.varlen._preparation:compile_varlen_attention",
                TUNING.encode_query(replace(query, autotune_effort="default")),
                invocation.to_dict(),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, device: _varlen_memory(invocation, device),
        _materialize=materialize,
        _device=q.device,
    )


def bind_batched(plan, **kwargs):
    if not isinstance(plan, Plan):
        raise TypeError("bind_batched requires a prepared Plan")
    if "q" not in kwargs:
        raise TypeError("bind_batched missing required keyword argument: 'q'")
    q = require_tensor(kwargs["q"], name="q")
    state = require_prepared(plan, "attention.varlen", q.device)
    if not isinstance(state, _BatchedState):
        raise ValueError("bind_batched requires a plan created by plan_batched")
    return state.bind(plan=plan, **kwargs)


def bind(plan, **kwargs):
    if not isinstance(plan, Plan):
        raise TypeError("bind requires a prepared Plan")
    if "q" not in kwargs:
        raise TypeError("bind missing required keyword argument: 'q'")
    q = require_tensor(kwargs["q"], name="q")
    state = require_prepared(plan, "attention.varlen", q.device)
    if isinstance(state, _BatchedState):
        raise ValueError("bind requires a plan created by plan, not plan_batched")
    return state.bind(plan=plan, **kwargs)


def run_batched(binding):
    if not isinstance(binding, BatchedBinding):
        raise TypeError("run_batched requires a prepared BatchedBinding")
    if not isinstance(binding.plan, Plan):
        raise TypeError("run_batched requires a BatchedBinding bound to a Plan")
    inner = getattr(binding, "binding", None)
    q = getattr(inner, "q", None)
    if not isinstance(q, torch.Tensor):
        raise TypeError("BatchedBinding is missing a valid query tensor")
    state = require_prepared(binding.plan, "attention.varlen", q.device)
    if not isinstance(state, _BatchedState):
        raise ValueError("run_batched requires a plan created by plan_batched")
    output, lse = state.run(binding)
    return output, lse if binding.return_lse else None


def run(binding):
    if not isinstance(binding, VarlenBinding):
        raise TypeError("run requires a prepared VarlenBinding")
    if not isinstance(binding.plan, Plan):
        raise TypeError("run requires a VarlenBinding bound to a Plan")
    inner = getattr(binding, "binding", None)
    q = getattr(inner, "q", None)
    if not isinstance(q, torch.Tensor):
        raise TypeError("VarlenBinding is missing a valid query tensor")
    state = require_prepared(binding.plan, "attention.varlen", q.device)
    if isinstance(state, _BatchedState):
        raise ValueError("run requires a plan created by plan, not plan_batched")
    output, lse = state.run(binding)
    return output, lse if binding.return_lse else None
