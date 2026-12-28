"""Prepared two-pass attention with BF16 score and probability boundaries."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr
from b12x.attention._shared.contiguous.forward import ContiguousAttentionForwardKernel
from b12x.preparation import Plan

from ._contracts import (
    INT32_MAX,
    bump_versions,
    check_alignment,
    check_autograd_and_views,
    check_storage_bounds,
    require_tensor,
    require_writable_disjoint,
    validate_cuda_ordinal,
    validate_int32_bound,
    validate_softmax_scale,
)


def _align(value):
    return (value + 1023) // 1024 * 1024


def _layout(invocation):
    rows, heads, _ = invocation["q_shape"]
    row_bytes = rows * heads * 4
    maximum = _align(row_bytes)
    inverse = _align(maximum + row_bytes)
    return (0, maximum, inverse), max(1, inverse + row_bytes)


def scratch_spec(invocation, ordinal):
    idx = validate_cuda_ordinal(ordinal)
    return scratch_buffer_spec(
        "varlen_eager_bf16.scratch",
        nbytes=_layout(invocation)[1],
        device=torch.device("cuda", idx),
        alignment=16,
    )


def validate_extents(q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape):
    for shape in (q_shape, k_shape, v_shape, cu_q_shape, cu_k_shape):
        if any(type(dim) is not int for dim in shape):
            raise ValueError("eager_bf16 tensor shapes must contain integers")
    if min(q_shape[0], k_shape[0], v_shape[0]) <= 0:
        raise ValueError(
            "eager_bf16 requires positive tensor row capacities; represent empty segments in cumulative lengths"
        )
    if k_shape[0] != v_shape[0]:
        raise ValueError("eager_bf16 K/V row counts must match")
    if min(cu_q_shape[0], cu_k_shape[0]) < 2:
        raise ValueError(
            "eager_bf16 requires at least one segment in cumulative-length storage"
        )
    for name, value in (
        ("q_rows", q_shape[0]),
        ("k_rows", k_shape[0]),
        ("cu_seqlens_q", cu_q_shape[0]),
        ("cu_seqlens_k", cu_k_shape[0]),
    ):
        validate_int32_bound(value, name=name)


class _Launch:
    def __init__(self, invocation, config, phase):
        self.q_shape = tuple(invocation["q_shape"])
        self.k_shape = tuple(invocation["k_shape"])
        self.v_shape = tuple(invocation["v_shape"])
        self.max_q = invocation["max_seqlen_q"]
        self.max_k = invocation["max_seqlen_k"]
        if not ContiguousAttentionForwardKernel.can_implement(
            BFloat16,
            self.q_shape[-1],
            self.v_shape[-1],
            config.tile_m,
            config.tile_n,
            1,
            160,
            False,
        ):
            raise ValueError(
                "eager_bf16 head geometry or tile does not fit the SM120 attention kernel"
            )
        self.kernel = ContiguousAttentionForwardKernel(
            BFloat16,
            self.q_shape[-1],
            head_dim_v=self.v_shape[-1],
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            math_phase=phase,
            pack_gqa=False,
        )

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        maximum_ptr: cute.Pointer,
        inverse_ptr: cute.Pointer,
        cu_q_ptr: cute.Pointer,
        cu_k_ptr: cute.Pointer,
        scale: Float32,
        q_rows: Int32,
        k_rows: Int32,
        segments: Int32,
        stream: cuda.CUstream,
    ):
        heads, qdim, vdim = self.q_shape[1], self.q_shape[2], self.v_shape[2]
        q = cute.make_tensor(
            q_ptr,
            cute.make_layout((q_rows, heads, qdim), stride=(heads * qdim, qdim, 1)),
        )
        k = cute.make_tensor(
            k_ptr,
            cute.make_layout((k_rows, heads, qdim), stride=(heads * qdim, qdim, 1)),
        )
        v = cute.make_tensor(
            v_ptr,
            cute.make_layout((k_rows, heads, vdim), stride=(heads * vdim, vdim, 1)),
        )
        out = cute.make_tensor(
            out_ptr,
            cute.make_layout(
                (self.q_shape[0], heads, vdim), stride=(heads * vdim, vdim, 1)
            ),
        )
        stats_layout = cute.make_layout(
            (heads, self.q_shape[0]), stride=(self.q_shape[0], 1)
        )
        lse = cute.make_tensor(lse_ptr, stats_layout)
        maximum = cute.make_tensor(maximum_ptr, stats_layout)
        inverse = cute.make_tensor(inverse_ptr, stats_layout)
        cu_q = cute.make_tensor(
            cu_q_ptr, cute.make_layout((segments + 1,), stride=(1,))
        )
        cu_k = cute.make_tensor(
            cu_k_ptr, cute.make_layout((segments + 1,), stride=(1,))
        )
        self.kernel(
            q,
            k,
            v,
            out,
            lse,
            scale,
            mCuSeqlensQ=cu_q,
            mCuSeqlensK=cu_k,
            aux_tensors=(maximum, inverse),
            logical_num_batch_static=1,
            logical_seqlen_q_static=self.max_q,
            logical_seqlen_k_static=self.max_k,
            learnable_sink=lse[None, 0],
            stream=stream,
        )


@program_cache(scope="preparation")
def compile_programs(invocation, config, ordinal):
    idx = validate_cuda_ordinal(ordinal)
    programs = []
    with torch.cuda.device(idx):
        for phase in ("statistics", "normalized"):
            launch = _Launch(invocation, config, phase)
            dtypes = (BFloat16,) * 4 + (Float32,) * 3 + (Int32,) * 2
            pointers = tuple(
                make_ptr(
                    dtype,
                    16,
                    cute.AddressSpace.gmem,
                    assumed_align=16 if dtype == BFloat16 else 4,
                )
                for dtype in dtypes
            )
            key = (
                "eager_bf16",
                phase,
                tuple(invocation["q_shape"]),
                tuple(invocation["k_shape"]),
                tuple(invocation["v_shape"]),
                int(invocation["max_seqlen_q"]),
                int(invocation["max_seqlen_k"]),
                config.tile_m,
                config.tile_n,
            )
            programs.append(
                b12x_compile(
                    launch,
                    *pointers,
                    Float32(1),
                    Int32(1),
                    Int32(1),
                    Int32(1),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "attention.varlen.eager_bf16", 2, key
                    ),
                )
            )
    return tuple(programs)


@dataclass(frozen=True)
class _Plan:
    invocation: object
    compiled: tuple
    device: torch.device


@dataclass(frozen=True)
class _Binding:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    output: torch.Tensor
    lse: torch.Tensor
    maximum: torch.Tensor
    inverse: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    scale: float
    plan: _Plan
    arena: torch.Tensor | None = None
    lse_from_scratch: bool = False


@dataclass(frozen=True)
class _ScratchPlan:
    plan: _Plan

    def scratch_specs(self):
        return (scratch_spec(self.plan.invocation, self.plan.device.index),)

    def shapes_and_dtypes(self):
        return tuple((spec.shape, spec.dtype) for spec in self.scratch_specs())


@dataclass(frozen=True)
class _State:
    plan: _Plan
    scratch_plan: _ScratchPlan

    @property
    def __b12x_dependencies__(self):
        return (self.plan,)

    def _validate_live_tensors(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        lse: torch.Tensor,
        maximum: torch.Tensor,
        inverse: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        arena: torch.Tensor | None,
        lse_from_scratch: bool,
        scale: object,
        check_inference_mutation: bool,
    ) -> float:
        from b12x.attention._shared.contiguous import api as contiguous

        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("out", output),
            ("lse", lse),
            ("maximum", maximum),
            ("inverse", inverse),
            ("cu_seqlens_q", cu_q),
            ("cu_seqlens_k", cu_k),
        ):
            require_tensor(tensor, name=name)
        if arena is not None:
            require_tensor(arena, name="scratch")
        if (
            min(q.shape, default=0) <= 0
            or min(k.shape, default=0) <= 0
            or min(v.shape, default=0) <= 0
        ):
            raise ValueError(
                "eager_bf16 requires positive tensor row capacities; represent empty segments in cumulative lengths"
            )
        qshape, kshape, vshape, cqshape, ckshape, device, dtype = (
            contiguous._validate_varlen_inputs(
                q,
                k,
                v,
                cu_q,
                cu_k,
                allow_row_padding=False,
            )
        )
        validate_extents(qshape, kshape, vshape, cqshape, ckshape)
        invocation = self.plan.invocation
        if device != self.plan.device or dtype != torch.bfloat16:
            raise ValueError(
                "eager_bf16 binding device or dtype differs from prepared plan"
            )
        for name, shape in (
            ("q", qshape),
            ("k", kshape),
            ("v", vshape),
            ("cu_seqlens_q", cqshape),
            ("cu_seqlens_k", ckshape),
        ):
            capacity = tuple(invocation[name + "_shape"])
            if shape[1:] != capacity[1:] or shape[0] > capacity[0]:
                raise ValueError(
                    f"{name} shape exceeds or differs from eager_bf16 prepared capacity"
                )
        resolved_scale = validate_softmax_scale(scale, head_dim=qshape[-1])
        rows, heads, _ = invocation["q_shape"]
        if (
            output.shape != (qshape[0], heads, vshape[-1])
            or output.dtype != dtype
            or output.device != device
            or not output.is_contiguous()
            or lse.shape != (heads, qshape[0])
            or lse.dtype != torch.float32
            or lse.device != device
            or lse.stride() != (rows, 1)
        ):
            raise ValueError(
                "attention output and lse must match the live query geometry"
            )
        stats_shape = (heads, rows)
        for name, tensor in (("maximum", maximum), ("inverse", inverse)):
            if (
                tensor.shape != stats_shape
                or tensor.dtype != torch.float32
                or tensor.device != device
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"eager_bf16 {name} buffer does not match prepared statistics layout"
                )
        if arena is not None:
            scratch_tensor(
                arena,
                self.scratch_plan.scratch_specs(),
                owner="eager_bf16 attention",
            )
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("out", output),
            ("lse", lse),
            ("maximum", maximum),
            ("inverse", inverse),
            ("cu_seqlens_q", cu_q),
            ("cu_seqlens_k", cu_k),
            ("scratch", arena),
        ):
            if tensor is not None:
                check_storage_bounds(tensor, name=name)
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("out", output),
            ("scratch", arena),
        ):
            if tensor is not None:
                check_alignment(tensor, alignment=16, name=name)
        for name, tensor in (
            ("lse", lse),
            ("maximum", maximum),
            ("inverse", inverse),
            ("cu_seqlens_q", cu_q),
            ("cu_seqlens_k", cu_k),
        ):
            check_alignment(tensor, alignment=4, name=name)
        all_tensors = (
            ("q", q),
            ("k", k),
            ("v", v),
            ("cu_seqlens_q", cu_q),
            ("cu_seqlens_k", cu_k),
            ("out", output),
            ("lse", lse),
            ("maximum", maximum),
            ("inverse", inverse),
            ("scratch", arena),
        )
        writable_names = frozenset({"out", "lse", "maximum", "inverse", "scratch"})
        check_autograd_and_views(
            all_tensors,
            writable_names=writable_names,
            check_inference_mutation=check_inference_mutation,
        )
        readonly = (
            ("q", q),
            ("k", k),
            ("v", v),
            ("cu_seqlens_q", cu_q),
            ("cu_seqlens_k", cu_k),
        )
        require_writable_disjoint(
            (
                ("out", output),
                ("lse", lse),
                ("maximum", maximum),
                ("inverse", inverse),
            ),
            readonly,
        )
        if arena is not None:
            arena_writable = [("scratch", arena), ("out", output)]
            if not lse_from_scratch:
                arena_writable.append(("lse", lse))
            require_writable_disjoint(arena_writable, readonly)
        if (
            q.stride(0) > INT32_MAX
            or k.stride(0) > INT32_MAX
            or v.stride(0) > INT32_MAX
        ):
            raise ValueError("eager_bf16 row strides exceed int32 bounds")
        return resolved_scale

    def _bind_impl(
        self,
        *,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k=None,
        plan=None,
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
        from ._preparation import VarlenBinding, _explicit_max_seqlen

        if plan is not None and not isinstance(plan, Plan):
            raise TypeError("plan must be a Plan or None")
        if (causal is not None and causal is not False) or any(
            value is not None
            for value in (
                window_size,
                attention_sink_bias,
                block_indices,
                block_offsets,
            )
        ):
            raise ValueError(
                "eager_bf16 binding requires dense noncausal attention without windows or sinks"
            )
        require_tensor(q, name="q")
        require_tensor(k, name="k")
        require_tensor(v, name="v")
        require_tensor(cu_seqlens_q, name="cu_seqlens_q")
        cu_seqlens_k = cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k
        require_tensor(cu_seqlens_k, name="cu_seqlens_k")
        if out is not None:
            require_tensor(out, name="out")
        if lse is not None:
            require_tensor(lse, name="lse")
        invocation = self.plan.invocation
        for name, length in (
            ("max_seqlen_q", max_seqlen_q),
            ("max_seqlen_k", max_seqlen_k),
        ):
            if (
                length is not None
                and _explicit_max_seqlen(length, name=name) > invocation[name]
            ):
                raise ValueError(f"{name} exceeds eager_bf16 prepared capacity")
        rows, heads, q_head_dim = invocation["q_shape"]
        v_head_dim = invocation["v_shape"][-1]
        scale = validate_softmax_scale(softmax_scale, head_dim=q_head_dim)
        arena = scratch_tensor(
            scratch, self.scratch_plan.scratch_specs(), owner="eager_bf16 attention"
        )
        offsets, _ = _layout(invocation)
        shape = (heads, rows)
        private_lse, maximum, inverse = (
            arena.narrow(0, offset, math.prod(shape) * 4)
            .view(torch.float32)
            .reshape(shape)
            for offset in offsets
        )
        return_lse = lse is not None or out is None
        lse_from_scratch = out is not None and lse is None
        if out is None or lse is None:
            if (
                min(q.shape, default=0) <= 0
                or min(k.shape, default=0) <= 0
                or min(v.shape, default=0) <= 0
            ):
                raise ValueError(
                    "eager_bf16 requires positive tensor row capacities; represent empty segments in cumulative lengths"
                )
            if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
                raise ValueError("eager_bf16 expects packed rank-3 q/k/v tensors")
            for name, tensor in (("q", q), ("k", k), ("v", v)):
                if tensor.dtype not in (torch.float16, torch.bfloat16):
                    raise TypeError(
                        f"eager_bf16 {name} must be float16 or bfloat16, got {tensor.dtype}"
                    )
            if (
                q.device != self.plan.device
                or k.device != self.plan.device
                or v.device != self.plan.device
                or q.dtype != torch.bfloat16
                or k.dtype != torch.bfloat16
                or v.dtype != torch.bfloat16
            ):
                raise ValueError(
                    "eager_bf16 binding device or dtype differs from prepared plan"
                )
            for name, tensor in (("q", q), ("k", k), ("v", v)):
                capacity = tuple(invocation[name + "_shape"])
                t_shape = tuple(tensor.shape)
                if t_shape[1:] != capacity[1:] or t_shape[0] > capacity[0]:
                    raise ValueError(
                        f"{name} shape exceeds or differs from eager_bf16 prepared capacity"
                    )
            with torch.cuda.device(self.plan.device):
                if out is None:
                    out = torch.empty(
                        (q.shape[0], heads, v_head_dim),
                        device=self.plan.device,
                        dtype=torch.bfloat16,
                    )
                if lse is None:
                    lse = (
                        torch.empty(
                            (heads, rows), device=self.plan.device, dtype=torch.float32
                        )
                        if return_lse
                        else private_lse
                    )[:, : q.shape[0]]
        if validate:
            self._validate_live_tensors(
                q=q,
                k=k,
                v=v,
                output=out,
                lse=lse,
                maximum=maximum,
                inverse=inverse,
                cu_q=cu_seqlens_q,
                cu_k=cu_seqlens_k,
                arena=arena,
                lse_from_scratch=lse_from_scratch,
                scale=scale,
                check_inference_mutation=False,
            )
        binding = _Binding(
            q,
            k,
            v,
            out,
            lse,
            maximum,
            inverse,
            cu_seqlens_q,
            cu_seqlens_k,
            scale,
            self.plan,
            arena=arena,
            lse_from_scratch=lse_from_scratch,
        )
        return VarlenBinding(
            plan,
            binding,
            return_lse=return_lse,
            _scratch=arena,
            _lse_from_scratch=lse_from_scratch,
        )

    def bind(
        self,
        *,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k=None,
        plan=None,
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
            scratch=scratch,
            out=out,
            lse=lse,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            plan=plan,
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
        from ._preparation import VarlenBinding

        if not isinstance(binding, VarlenBinding):
            raise TypeError("eager_bf16 run requires a prepared VarlenBinding")
        active = binding.binding
        if not isinstance(active, _Binding) or active.plan is not self.plan:
            raise ValueError("eager_bf16 binding belongs to another prepared plan")
        scale = self._validate_live_tensors(
            q=active.q,
            k=active.k,
            v=active.v,
            output=active.output,
            lse=active.lse,
            maximum=active.maximum,
            inverse=active.inverse,
            cu_q=active.cu_q,
            cu_k=active.cu_k,
            arena=active.arena,
            lse_from_scratch=active.lse_from_scratch,
            scale=active.scale,
            check_inference_mutation=True,
        )
        tensors = (
            active.q,
            active.k,
            active.v,
            active.output,
            active.lse,
            active.maximum,
            active.inverse,
            active.cu_q,
            active.cu_k,
        )
        dtypes = (BFloat16,) * 4 + (Float32,) * 3 + (Int32,) * 2
        pointers = tuple(
            make_ptr(
                dtype,
                tensor.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=16 if dtype == BFloat16 else 4,
            )
            for tensor, dtype in zip(tensors, dtypes)
        )
        with torch.cuda.device(active.q.device):
            stream = current_cuda_stream()
            for program in self.plan.compiled:
                program(
                    *pointers,
                    scale,
                    active.q.shape[0],
                    active.k.shape[0],
                    active.cu_q.shape[0] - 1,
                    stream,
                )
        bump_versions(
            active.output,
            active.lse,
            active.maximum,
            active.inverse,
            active.arena,
        )
        return active.output, active.lse


def materialize(invocation, config, ordinal):
    idx = validate_cuda_ordinal(ordinal)
    with torch.cuda.device(idx):
        plan = _Plan(
            invocation,
            compile_programs(invocation, config, idx),
            torch.device("cuda", idx),
        )
        attach_programs(plan, *plan.compiled)
        load_programs(plan)
    return _State(plan, _ScratchPlan(plan))
