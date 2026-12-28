"""Prepared batched and packed-varlen contiguous attention."""

from __future__ import annotations

from dataclasses import replace
import re

import torch
from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._contracts import (
    check_autograd_and_views,
    require_tensor,
    require_writable_disjoint,
    validate_sink_dtype,
    validate_sink_storage_tensor,
    validate_softmax_scale,
)
from ._preparation import (
    BatchedBinding,
    VarlenBinding,
    _BatchedState,
    _VarlenState,
    _explicit_max_seqlen,
    bind,
    bind_batched,
    plan,
    plan_batched,
    run,
    run_batched,
)
from ._tuning import VarlenAttentionConfig, VarlenAttentionQuery

_STRICT_CUDA_STR_RE = re.compile(r"^cuda(?::(?:0|[1-9][0-9]{0,9}))?$")


def _validate_run_out_sink_storage(plan: Plan, state, sink_storage, device):
    requires_copy = bool(plan.invocation.get("sink_requires_copy", False))
    if not requires_copy:
        if sink_storage is not None:
            raise ValueError(
                "sink_storage is only supported when attention_sink_bias requires conversion"
            )
        return state
    if sink_storage is None:
        raise ValueError(
            "sink_storage is required when attention_sink_bias requires conversion"
        )
    if not isinstance(state, _VarlenState):
        raise ValueError("sink_storage requires a prepared flash varlen state")
    validate_sink_storage_tensor(
        sink_storage,
        num_q_heads=int(plan.invocation["q_shape"][-2]),
        device=device,
        check_bounds_and_align=True,
    )
    return replace(state, sink_storage=sink_storage)


def _concrete_int(value) -> int | None:
    return value if type(value) is int else None


@torch.library.custom_op(
    "b12x::varlen_attention_out", mutates_args=("out", "lse", "scratch", "sink_storage")
)
def _run_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    scratch: torch.Tensor,
    sink: torch.Tensor | None,
    sink_storage: torch.Tensor | None,
    block_indices: torch.Tensor | None,
    block_offsets: torch.Tensor | None,
    max_q: int,
    max_k: int,
    softmax_scale: torch.types.Number,
    handle: int,
) -> None:
    if type(handle) is not int:
        raise TypeError(f"plan handle must be an integer, got {type(handle).__name__}")
    plan = plan_from_handle(handle)
    if not isinstance(plan, Plan) or plan.contract.component_id != "attention.varlen":
        raise ValueError("plan handle does not name an attention.varlen plan")
    if plan.query.variant != "varlen":
        raise ValueError(
            "varlen_attention_out requires a varlen plan, not plan_batched"
        )
    state = require_prepared(plan, "attention.varlen", q.device)
    if isinstance(state, _BatchedState):
        raise ValueError(
            "varlen_attention_out requires a varlen plan, not plan_batched"
        )
    state = _validate_run_out_sink_storage(plan, state, sink_storage, q.device)
    max_q = _explicit_max_seqlen(max_q, name="max_seqlen_q")
    max_k = _explicit_max_seqlen(max_k, name="max_seqlen_k")
    scale = validate_softmax_scale(softmax_scale, head_dim=int(plan.query.q_head_dim))
    binding = state._bind_for_run_out(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        out=out,
        lse=lse,
        scratch=scratch,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        softmax_scale=scale,
        attention_sink_bias=sink,
        block_indices=block_indices,
        block_offsets=block_offsets,
    )
    state.run(binding)


@_run_out.register_fake
def _run_out_fake(
    q,
    k,
    v,
    cu_q,
    cu_k,
    out,
    lse,
    scratch,
    sink,
    sink_storage,
    block_indices,
    block_offsets,
    max_q,
    max_k,
    softmax_scale,
    handle,
) -> None:
    symbolic_handle = isinstance(handle, torch.SymInt)
    if not symbolic_handle and type(handle) is not int:
        raise TypeError(f"plan handle must be an integer, got {type(handle).__name__}")
    plan = None
    if not symbolic_handle:
        plan = plan_from_handle(handle)
        if (
            not isinstance(plan, Plan)
            or plan.contract.component_id != "attention.varlen"
        ):
            raise ValueError("plan handle does not name an attention.varlen plan")
        if plan.query.variant != "varlen":
            raise ValueError(
                "varlen_attention_out requires a varlen plan, not plan_batched"
            )
    for name, tensor in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("cu_seqlens_q", cu_q),
        ("cu_seqlens_k", cu_k),
        ("out", out),
        ("scratch", scratch),
    ):
        require_tensor(tensor, name=name)
    for name, tensor in (
        ("lse", lse),
        ("attention_sink_bias", sink),
        ("sink_storage", sink_storage),
        ("block_indices", block_indices),
        ("block_offsets", block_offsets),
    ):
        if tensor is not None:
            require_tensor(tensor, name=name)
    if q.device.type != "cuda":
        raise ValueError("varlen_attention_out requires CUDA tensors")
    state = None
    if not symbolic_handle:
        assert plan is not None
        state = require_prepared(plan, "attention.varlen", q.device)
        if isinstance(state, _BatchedState):
            raise ValueError(
                "varlen_attention_out requires a varlen plan, not plan_batched"
            )
    device = q.device
    for name, tensor in (
        ("k", k),
        ("v", v),
        ("cu_seqlens_q", cu_q),
        ("cu_seqlens_k", cu_k),
        ("out", out),
        ("scratch", scratch),
        ("lse", lse),
        ("attention_sink_bias", sink),
        ("sink_storage", sink_storage),
        ("block_indices", block_indices),
        ("block_offsets", block_offsets),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"{name} device {tensor.device} does not match {device}")
    inv = plan.invocation if plan is not None else None
    if inv is not None:
        expected_dtype = getattr(torch, inv["dtype"])
    else:
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError(f"q dtype {q.dtype} must be float16 or bfloat16")
        expected_dtype = q.dtype
    for name, tensor in (("q", q), ("k", k), ("v", v), ("out", out)):
        if tensor.ndim != 3:
            raise ValueError(f"{name} must be rank-3, got rank {tensor.ndim}")
        if tensor.dtype != expected_dtype:
            dtype_label = "plan dtype" if inv is not None else "q dtype"
            raise TypeError(
                f"{name} dtype {tensor.dtype} does not match {dtype_label} {expected_dtype}"
            )
    if not out.is_contiguous():
        raise ValueError("attention output must be contiguous")
    for name, tensor in (("cu_seqlens_q", cu_q), ("cu_seqlens_k", cu_k)):
        if (
            tensor.ndim != 1
            or tensor.dtype != torch.int32
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be a contiguous rank-1 int32 tensor")
    k_lead = _concrete_int(k.shape[0])
    v_lead = _concrete_int(v.shape[0])
    if k_lead is not None and v_lead is not None and k_lead != v_lead:
        raise ValueError("k and v must have the same number of KV rows")
    cu_q_lead = _concrete_int(cu_q.shape[0])
    cu_k_lead = _concrete_int(cu_k.shape[0])
    if cu_q_lead is not None and cu_k_lead is not None and cu_q_lead != cu_k_lead:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have matching lengths")

    if inv is not None:
        assert state is not None
        q_cap = tuple(inv["q_shape"])
        k_cap = tuple(inv["k_shape"])
        v_cap = tuple(inv["v_shape"])
        cu_q_cap = tuple(inv["cu_seqlens_q_shape"])
        cu_k_cap = tuple(inv["cu_seqlens_k_shape"])
        for name, tensor, cap in (
            ("q", q, q_cap),
            ("k", k, k_cap),
            ("v", v, v_cap),
            ("cu_seqlens_q", cu_q, cu_q_cap),
            ("cu_seqlens_k", cu_k, cu_k_cap),
        ):
            for axis in range(1, len(cap)):
                dim = _concrete_int(tensor.shape[axis])
                if dim is not None and dim != cap[axis]:
                    raise ValueError(
                        f"{name} shape {tuple(tensor.shape)} does not match capacity {cap}"
                    )
            lead = _concrete_int(tensor.shape[0])
            min_lead = 2 if name.startswith("cu_seqlens_") else 1
            if lead is not None and not (min_lead <= lead <= cap[0]):
                raise ValueError(
                    f"{name} leading dimension {lead} must be in [{min_lead}, {cap[0]}]"
                )
        math_mode = inv.get("math_mode", "flash")
        if math_mode == "flash":
            for name, tensor, key in (
                ("q", q, "q_stride"),
                ("k", k, "k_stride"),
                ("v", v, "v_stride"),
            ):
                expected_stride = tuple(inv[key])
                for actual_s, exp_s in zip(tensor.stride(), expected_stride):
                    concrete_s = _concrete_int(actual_s)
                    if concrete_s is not None and concrete_s != exp_s:
                        raise ValueError(
                            f"{name} strides {tuple(tensor.stride())} must match prepared strides {expected_stride}"
                        )
            expected_out_shape = (q_cap[0], q_cap[1], v_cap[2])
            for actual_dim, exp_dim in zip(out.shape, expected_out_shape):
                dim = _concrete_int(actual_dim)
                if dim is not None and dim != exp_dim:
                    raise ValueError(
                        f"attention output must have shape {expected_out_shape}, got {tuple(out.shape)}"
                    )
            if lse is not None:
                if (
                    lse.ndim != 2
                    or lse.dtype != torch.float32
                    or not lse.is_contiguous()
                ):
                    raise ValueError(
                        "attention lse must be a contiguous rank-2 float32 tensor"
                    )
                expected_lse_shape = (q_cap[1], q_cap[0])
                for actual_dim, exp_dim in zip(lse.shape, expected_lse_shape):
                    dim = _concrete_int(actual_dim)
                    if dim is not None and dim != exp_dim:
                        raise ValueError(
                            f"attention lse must have shape {expected_lse_shape}, got {tuple(lse.shape)}"
                        )
        else:
            for name, tensor in (("q", q), ("k", k), ("v", v)):
                if not tensor.is_contiguous():
                    raise ValueError(f"eager_bf16 {name} must be contiguous")
            q_lead = _concrete_int(q.shape[0])
            out_lead = _concrete_int(out.shape[0])
            out_heads = _concrete_int(out.shape[1])
            out_vdim = _concrete_int(out.shape[2])
            if (
                (q_lead is not None and out_lead is not None and out_lead != q_lead)
                or (out_heads is not None and out_heads != q_cap[1])
                or (out_vdim is not None and out_vdim != v_cap[2])
            ):
                raise ValueError(
                    "attention output must match the live eager_bf16 query geometry"
                )
            if lse is not None:
                if lse.ndim != 2 or lse.dtype != torch.float32:
                    raise ValueError("attention lse must be a rank-2 float32 tensor")
                lse_heads = _concrete_int(lse.shape[0])
                lse_rows = _concrete_int(lse.shape[1])
                expected_lse_stride = (q_cap[0], 1)
                lse_stride_mismatch = any(
                    _concrete_int(actual_s) is not None
                    and _concrete_int(actual_s) != exp_s
                    for actual_s, exp_s in zip(lse.stride(), expected_lse_stride)
                )
                if (
                    (lse_heads is not None and lse_heads != q_cap[1])
                    or (
                        q_lead is not None
                        and lse_rows is not None
                        and lse_rows != q_lead
                    )
                    or lse_stride_mismatch
                ):
                    raise ValueError(
                        "attention lse must match the live eager_bf16 query geometry"
                    )
        expected_q_heads: int | None = q_cap[1]
        softmax_head_dim = q_cap[2]
    else:
        for name, tensor in (("cu_seqlens_q", cu_q), ("cu_seqlens_k", cu_k)):
            lead = _concrete_int(tensor.shape[0])
            if lead is not None and lead < 2:
                raise ValueError(f"{name} leading dimension {lead} must be >= 2")
        for name, tensor in (("q", q), ("k", k), ("v", v), ("out", out)):
            for axis in range(3):
                dim = _concrete_int(tensor.shape[axis])
                if dim is not None and dim < 1:
                    raise ValueError(
                        f"{name} shape {tuple(tensor.shape)} must have positive dimensions"
                    )
        q_lead = _concrete_int(q.shape[0])
        q_heads = _concrete_int(q.shape[1])
        q_head_dim = _concrete_int(q.shape[2])
        k_heads = _concrete_int(k.shape[1])
        k_head_dim = _concrete_int(k.shape[2])
        v_heads = _concrete_int(v.shape[1])
        v_head_dim = _concrete_int(v.shape[2])
        out_lead = _concrete_int(out.shape[0])
        out_heads = _concrete_int(out.shape[1])
        out_vdim = _concrete_int(out.shape[2])
        if k_heads is not None and v_heads is not None and k_heads != v_heads:
            raise ValueError(f"k heads {k_heads} does not match v heads {v_heads}")
        kv_heads = k_heads if k_heads is not None else v_heads
        if q_heads is not None and kv_heads is not None and q_heads % kv_heads != 0:
            raise ValueError(
                f"q heads {q_heads} must be divisible by kv heads {kv_heads}"
            )
        if (
            q_head_dim is not None
            and k_head_dim is not None
            and k_head_dim != q_head_dim
        ):
            raise ValueError(
                f"k head_dim {k_head_dim} does not match q head_dim {q_head_dim}"
            )
        if q_lead is not None and out_lead is not None and out_lead < q_lead:
            raise ValueError(
                f"out leading dimension {out_lead} must be >= q leading dimension {q_lead}"
            )
        if q_heads is not None and out_heads is not None and out_heads != q_heads:
            raise ValueError(f"out heads {out_heads} does not match q heads {q_heads}")
        if v_head_dim is not None and out_vdim is not None and out_vdim != v_head_dim:
            raise ValueError(
                f"out head_dim {out_vdim} does not match v head_dim {v_head_dim}"
            )
        if lse is not None:
            if lse.ndim != 2 or lse.dtype != torch.float32:
                raise ValueError("attention lse must be a rank-2 float32 tensor")
            lse_heads = _concrete_int(lse.shape[0])
            lse_rows = _concrete_int(lse.shape[1])
            if (lse_heads is not None and lse_heads < 1) or (
                lse_rows is not None and lse_rows < 1
            ):
                raise ValueError(
                    f"attention lse shape {tuple(lse.shape)} must have positive dimensions"
                )
            if q_heads is not None and lse_heads is not None and lse_heads != q_heads:
                raise ValueError(
                    f"attention lse heads {lse_heads} does not match q heads {q_heads}"
                )
            if q_lead is not None and lse_rows is not None and lse_rows < q_lead:
                raise ValueError(
                    f"attention lse columns {lse_rows} must be >= q leading dimension {q_lead}"
                )
        expected_q_heads = q_heads
        softmax_head_dim = q_head_dim if q_head_dim is not None else 64

    if scratch.dtype != torch.uint8 or not scratch.is_contiguous():
        raise ValueError("scratch must be a contiguous uint8 tensor")
    if state is not None:
        (scratch_spec,) = state.scratch_plan.scratch_specs()
        scratch_numel = _concrete_int(scratch.numel())
        if scratch_numel is not None and scratch_numel < int(scratch_spec.shape[0]):
            raise ValueError(
                f"scratch has {scratch_numel} bytes, requires {int(scratch_spec.shape[0])}"
            )

    if inv is not None:
        has_sink = bool(inv["has_attention_sink_bias"])
        requires_copy = bool(inv["sink_requires_copy"])
        if (sink is not None) != has_sink:
            raise ValueError(
                f"attention_sink_bias mismatch: plan expects {has_sink}, got {sink is not None}"
            )
        if sink is not None:
            validate_sink_dtype(sink)
            sink_len = _concrete_int(sink.shape[0]) if sink.ndim == 1 else None
            if sink.ndim != 1 or (
                sink_len is not None and sink_len != expected_q_heads
            ):
                raise ValueError(
                    f"attention_sink_bias must be rank-1 [{expected_q_heads}]"
                )
            if not requires_copy and (
                sink.dtype != torch.float32 or not sink.is_contiguous()
            ):
                raise ValueError("prepared attention sink requires conversion storage")
        if (sink_storage is not None) != requires_copy:
            raise ValueError(
                f"sink_storage mismatch: plan expects requires_copy={requires_copy}"
            )
        if sink_storage is not None:
            assert expected_q_heads is not None
            validate_sink_storage_tensor(
                sink_storage,
                num_q_heads=expected_q_heads,
                device=None,
                check_bounds_and_align=False,
            )
    else:
        if sink is None and sink_storage is not None:
            raise ValueError(
                "sink_storage cannot be provided without attention_sink_bias"
            )
        sink_len = None
        if sink is not None:
            validate_sink_dtype(sink)
            sink_len = _concrete_int(sink.shape[0]) if sink.ndim == 1 else None
            if (
                sink.ndim != 1
                or (sink_len is not None and sink_len < 1)
                or (
                    expected_q_heads is not None
                    and sink_len is not None
                    and sink_len != expected_q_heads
                )
            ):
                raise ValueError(f"attention_sink_bias must be rank-1 [{q.shape[1]}]")
            if sink_storage is None and (
                sink.dtype != torch.float32 or not sink.is_contiguous()
            ):
                raise ValueError("prepared attention sink requires conversion storage")
        if sink_storage is not None:
            sink_st_len = (
                _concrete_int(sink_storage.shape[0]) if sink_storage.ndim == 1 else None
            )
            if (
                sink_storage.ndim != 1
                or sink_storage.dtype != torch.float32
                or not sink_storage.is_contiguous()
                or (sink_st_len is not None and sink_st_len < 1)
                or (
                    expected_q_heads is not None
                    and sink_st_len is not None
                    and sink_st_len != expected_q_heads
                )
                or (
                    sink_len is not None
                    and sink_st_len is not None
                    and sink_st_len != sink_len
                )
            ):
                raise ValueError(
                    f"sink_storage must be a contiguous rank-1 float32 tensor [{q.shape[1]}]"
                )

    if inv is not None:
        block_sparse = bool(inv.get("block_sparse", False))
        if not block_sparse:
            if block_indices is not None or block_offsets is not None:
                raise ValueError(
                    "block_indices and block_offsets are only supported for block_sparse plans"
                )
        else:
            for name, tensor, cap in (
                ("block_indices", block_indices, int(inv["total_blocks_cap"])),
                ("block_offsets", block_offsets, int(inv["num_q_tiles"]) + 1),
            ):
                if tensor is None:
                    raise ValueError(f"Sparse attention requires {name}")
                numel = _concrete_int(tensor.numel())
                if (
                    tensor.ndim != 1
                    or tensor.dtype != torch.int32
                    or not tensor.is_contiguous()
                    or (numel is not None and numel < cap)
                ):
                    raise ValueError(
                        f"{name} must be contiguous CUDA int32 with capacity {cap}"
                    )
    else:
        if (block_indices is None) != (block_offsets is None):
            raise ValueError(
                "block_indices and block_offsets must be provided together"
            )
        for name, tensor in (
            ("block_indices", block_indices),
            ("block_offsets", block_offsets),
        ):
            if tensor is not None and (
                tensor.ndim != 1
                or tensor.dtype != torch.int32
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"{name} must be a contiguous rank-1 int32 tensor")

    if not isinstance(max_q, torch.SymInt):
        resolved_max_q = _explicit_max_seqlen(max_q, name="max_seqlen_q")
        if inv is not None and resolved_max_q > int(inv["max_seqlen_q"]):
            raise ValueError(
                f"max_seqlen_q mismatch: plan has {inv['max_seqlen_q']}, got {resolved_max_q}"
            )
    if not isinstance(max_k, torch.SymInt):
        resolved_max_k = _explicit_max_seqlen(max_k, name="max_seqlen_k")
        if inv is not None and resolved_max_k > int(inv["max_seqlen_k"]):
            raise ValueError(
                f"max_seqlen_k mismatch: plan has {inv['max_seqlen_k']}, got {resolved_max_k}"
            )
    if not isinstance(softmax_scale, torch.SymFloat):
        validate_softmax_scale(softmax_scale, head_dim=softmax_head_dim)
    all_tensors = (
        ("q", q),
        ("k", k),
        ("v", v),
        ("cu_seqlens_q", cu_q),
        ("cu_seqlens_k", cu_k),
        ("out", out),
        ("lse", lse),
        ("scratch", scratch),
        ("attention_sink_bias", sink),
        ("sink_storage", sink_storage),
        ("block_indices", block_indices),
        ("block_offsets", block_offsets),
    )
    writable_names = {"out", "scratch"}
    if lse is not None:
        writable_names.add("lse")
    if sink_storage is not None:
        writable_names.add("sink_storage")
    check_autograd_and_views(
        all_tensors,
        writable_names=frozenset(writable_names),
        check_inference_mutation=False,
    )
    require_writable_disjoint(
        (
            ("out", out),
            ("lse", lse),
            ("scratch", scratch),
            ("sink_storage", sink_storage),
        ),
        (
            ("q", q),
            ("k", k),
            ("v", v),
            ("cu_seqlens_q", cu_q),
            ("cu_seqlens_k", cu_k),
            ("attention_sink_bias", sink),
            ("block_indices", block_indices),
            ("block_offsets", block_offsets),
        ),
    )


def run_out(
    q,
    k,
    v,
    cu_seqlens_q,
    *,
    out,
    scratch,
    plan: Plan,
    lse=None,
    cu_seqlens_k=None,
    max_seqlen_q=None,
    max_seqlen_k=None,
    softmax_scale=None,
    attention_sink_bias=None,
    block_indices=None,
    block_offsets=None,
):
    """Write attention and LSE outputs with caller-owned private workspace.

    When lse is omitted, normalization statistics stay private to scratch and
    the returned LSE is None. The dispatcher operation itself returns None.
    """
    if not isinstance(plan, Plan):
        raise TypeError("run_out requires a prepared Plan")
    require_tensor(q, name="q")
    require_tensor(k, name="k")
    require_tensor(v, name="v")
    require_tensor(cu_seqlens_q, name="cu_seqlens_q")
    require_tensor(out, name="out")
    require_tensor(scratch, name="scratch")
    if lse is not None:
        require_tensor(lse, name="lse")
    if cu_seqlens_k is not None:
        require_tensor(cu_seqlens_k, name="cu_seqlens_k")
    if attention_sink_bias is not None:
        require_tensor(attention_sink_bias, name="attention_sink_bias")
    if block_indices is not None:
        require_tensor(block_indices, name="block_indices")
    if block_offsets is not None:
        require_tensor(block_offsets, name="block_offsets")
    state = require_prepared(plan, "attention.varlen", q.device)
    if isinstance(state, _BatchedState) or plan.query.variant != "varlen":
        raise ValueError("run_out requires a plan created by plan, not plan_batched")
    query = plan.query
    resolved_max_q = (
        query.max_seqlen_q
        if max_seqlen_q is None
        else (
            max_seqlen_q
            if isinstance(max_seqlen_q, torch.SymInt)
            else _explicit_max_seqlen(max_seqlen_q, name="max_seqlen_q")
        )
    )
    resolved_max_k = (
        query.max_seqlen_k
        if max_seqlen_k is None
        else (
            max_seqlen_k
            if isinstance(max_seqlen_k, torch.SymInt)
            else _explicit_max_seqlen(max_seqlen_k, name="max_seqlen_k")
        )
    )
    resolved_scale = (
        softmax_scale
        if isinstance(softmax_scale, torch.SymFloat)
        else validate_softmax_scale(
            softmax_scale,
            head_dim=int(query.q_head_dim),
        )
    )
    sink_storage = (
        getattr(state, "sink_storage", None)
        if plan.invocation["sink_requires_copy"]
        else None
    )
    _run_out(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k,
        out,
        lse,
        scratch,
        attention_sink_bias,
        sink_storage,
        block_indices,
        block_offsets,
        resolved_max_q,
        resolved_max_k,
        resolved_scale,
        plan.handle,
    )
    return out, lse


def is_supported(device=None) -> bool:
    """True on SM120/SM121 with nvidia-cutlass-dsl >= 4.6.0."""
    if device is not None:
        if isinstance(device, bool):
            return False
        if isinstance(device, int):
            if device < 0:
                return False
            if not torch.cuda.is_available() or device >= torch.cuda.device_count():
                return False
            device = torch.device("cuda", device)
        elif isinstance(device, str):
            if not _STRICT_CUDA_STR_RE.fullmatch(device):
                return False
            if ":" in device:
                ordinal = int(device.split(":", 1)[1])
                if (
                    not torch.cuda.is_available()
                    or ordinal >= torch.cuda.device_count()
                ):
                    return False
                device = torch.device("cuda", ordinal)
            else:
                device = torch.device("cuda")
        elif isinstance(device, torch.device):
            if device.type != "cuda":
                return False
            if device.index is not None and (
                device.index < 0
                or not torch.cuda.is_available()
                or device.index >= torch.cuda.device_count()
            ):
                return False
        else:
            return False
    try:
        return default_is_supported(device, requires=META.requires)
    except (TypeError, ValueError, RuntimeError):
        return False


__all__ = [
    "BatchedBinding",
    "Plan",
    "VarlenAttentionConfig",
    "VarlenAttentionQuery",
    "VarlenBinding",
    "bind",
    "bind_batched",
    "is_supported",
    "plan",
    "plan_batched",
    "run",
    "run_out",
    "run_batched",
]
