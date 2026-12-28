"""Opaque mutation boundary for the prepared CuTe KDA prefill pipeline."""

from __future__ import annotations

import torch

from b12x.preparation import Plan
from b12x.preparation.types import plan_from_handle, require_prepared
from .._shared.kda_math import KDA_HEAD_DIM
from ._impl import (
    _check_eps,
    _check_live_bounds,
    _check_lower_bound,
    _check_scale,
    _reject_bool_scalars,
)

_INPUTS = (
    "q",
    "k",
    "v",
    "raw_g",
    "raw_beta",
    "A_log",
    "dt_bias",
    "cu_seqlens",
    "initial_state_indices",
    "final_state_indices",
    "checkpoint_state_indices",
    "checkpoint_offsets",
    "num_seqs",
    "num_tokens",
)


def _validate_fake_plan(plan_handle: int, *, expected_component: str) -> Plan | None:
    if isinstance(plan_handle, torch.SymInt):
        return None
    plan = plan_from_handle(plan_handle)
    if not isinstance(plan, Plan) or plan.component_id != expected_component:
        raise ValueError(f"expected a {expected_component} Plan")
    if plan._prepared is not None and plan._prepared.closed:
        raise RuntimeError(f"{expected_component} plan has been closed")
    if plan._device is not None and torch.device(plan._device).type != "cuda":
        raise ValueError(f"{expected_component} requires a CUDA device")
    return plan


def _check_dim_eq(name: str, actual: int, expected: int) -> None:
    if type(actual) is int and type(expected) is int:
        if actual != expected:
            raise ValueError(
                f"{name} dimension mismatch: got {actual}, expected {expected}"
            )
    else:
        torch._check(actual == expected)


def _check_dim_range(name: str, value: int, *, lo: int, hi: int | None) -> None:
    if type(value) is int:
        if value < lo or (hi is not None and value > hi):
            raise ValueError(f"{name} value {value} out of range [{lo}, {hi}]")
    else:
        torch._check(value >= lo)
        if hi is not None:
            torch._check(value <= hi)


def _check_contiguous_fake(name: str, tensor: torch.Tensor) -> None:
    if all(type(d) is int for d in tensor.shape) and all(
        type(s) is int for s in tensor.stride()
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        return
    expected_stride: int | torch.SymInt = 1
    for dim, stride in reversed(list(zip(tensor.shape, tensor.stride(), strict=True))):
        if type(dim) is int and dim == 1:
            continue
        if type(stride) is int and type(expected_stride) is int:
            if type(dim) is int:
                if stride != expected_stride:
                    raise ValueError(f"{name} must be contiguous")
            elif stride != expected_stride:
                torch._check(dim == 1)
        elif type(dim) is int:
            torch._check(stride == expected_stride)
        else:
            torch._check((dim == 1) | (stride == expected_stride))
        expected_stride = expected_stride * dim


def _check_row_contiguous_fake(
    name: str, tensor: torch.Tensor, *, expected_inner: tuple[int, ...], min_outer: int
) -> None:
    for stride, expected in zip(tensor.stride()[1:], expected_inner, strict=True):
        _check_dim_eq(f"{name} inner stride", stride, expected)
    outer = tensor.stride(0)
    if type(outer) is int and type(min_outer) is int:
        if outer < min_outer:
            raise ValueError(
                f"{name} token rows must not overlap; expected outer stride at least {min_outer}, got {outer}"
            )
    else:
        torch._check(outer >= min_outer)


def _check_fake_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    ndim: int | None = None,
    dtypes: tuple[torch.dtype, ...],
    shape: tuple[int | torch.SymInt, ...] | None = None,
    contiguous: bool = False,
) -> None:
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {tensor.ndim}D")
    if tensor.dtype not in dtypes:
        expected = " or ".join(str(dtype) for dtype in dtypes)
        raise TypeError(f"{name} must have dtype {expected}, got {tensor.dtype}")
    if shape is not None:
        for axis, (actual, expected_dim) in enumerate(
            zip(tensor.shape, shape, strict=True)
        ):
            _check_dim_eq(f"{name}.shape[{axis}]", actual, expected_dim)
    if contiguous:
        _check_contiguous_fake(name, tensor)


def _fake_byte_interval(tensor: torch.Tensor):
    """Bounding byte interval matching ``b12x.sequence._shared.tensors.byte_interval``.

    Concrete zero-sized and negative-stride dimensions match ``byte_interval``
    directly; symbolic extents assume validated KDA operands with positive
    dimensions and strides.
    """
    storage_id = tensor.untyped_storage()._cdata
    elem_size = tensor.element_size()
    min_elem = max_elem = tensor.storage_offset()
    for size, stride in zip(tensor.shape, tensor.stride(), strict=True):
        if type(size) is int and size == 0:
            start = min_elem * elem_size
            return storage_id, start, start
        extent = (size - 1) * stride
        if type(extent) is int:
            min_elem = min_elem + min(0, extent)
            max_elem = max_elem + max(0, extent)
        else:
            max_elem = max_elem + extent
    return storage_id, min_elem * elem_size, (max_elem + 1) * elem_size


def _check_fake_interval_disjoint(
    left_name: str,
    left_interval: tuple,
    right_name: str,
    right_interval: tuple,
    *,
    both_mutable: bool,
) -> None:
    l_sid, l_start, l_end = left_interval
    r_sid, r_start, r_end = right_interval
    if l_sid != r_sid:
        return
    msg = (
        f"{left_name} and {right_name} must not overlap"
        if both_mutable
        else f"{left_name} must not overlap read-only tensor {right_name}"
    )
    c1 = l_end <= r_start
    c2 = r_end <= l_start
    if (type(c1) is bool and c1) or (type(c2) is bool and c2):
        return
    if type(c1) is bool and type(c2) is bool:
        raise ValueError(msg)
    if type(c1) is bool:
        torch._check(c2)
    elif type(c2) is bool:
        torch._check(c1)
    else:
        torch._check(c1 | c2)


def _check_fake_scalars(lower_bound: object, scale: object, eps: object) -> None:
    _reject_bool_scalars(lower_bound, scale, eps)
    if not isinstance(lower_bound, (torch.SymFloat, torch.SymInt)):
        _check_lower_bound(lower_bound)
    if scale is not None and not isinstance(scale, (torch.SymFloat, torch.SymInt)):
        _check_scale(scale)
    if not isinstance(eps, (torch.SymFloat, torch.SymInt)):
        _check_eps(eps)


def _validate_fake_kda_operands(
    plan: Plan | None,
    *,
    input_names: tuple[str, ...],
    inputs: list[torch.Tensor],
    scratch: torch.Tensor,
    recurrent_state: torch.Tensor,
    output: torch.Tensor,
    state_name: str,
    require_state_indices: bool,
) -> None:
    if len(inputs) != len(input_names):
        raise ValueError(
            f"expected {len(input_names)} input tensors, got {len(inputs)}"
        )
    input_map = dict(zip(input_names, inputs, strict=True))
    all_named = {
        **input_map,
        "scratch": scratch,
        state_name: recurrent_state,
        "output": output,
    }
    for name, tensor in all_named.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")

    device = output.device
    if device.type not in ("cuda", "meta"):
        raise ValueError(f"KDA prefill requires CUDA or Meta, got {device!r}")
    if (
        plan is not None
        and device.type != "meta"
        and plan._device is not None
        and device != torch.device(plan._device)
    ):
        raise ValueError(
            f"KDA prefill operands must be on {plan._device}, got {device}"
        )
    for name, tensor in all_named.items():
        if tensor.device != device:
            raise ValueError(f"{name} must be on {device}, got {tensor.device}")

    q = input_map["q"]
    cu_seqlens = input_map["cu_seqlens"]
    if q.ndim != 3:
        raise ValueError(f"q must be 3D, got {q.ndim}D")
    if cu_seqlens.ndim != 1:
        raise ValueError(f"cu_seqlens must be 1D, got {cu_seqlens.ndim}D")

    max_tokens = plan.query.max_tokens if plan is not None else None
    max_seqs = plan.query.max_seqs if plan is not None else None
    heads = plan.query.heads if plan is not None else q.shape[1]
    max_slots = plan.query.max_state_slots if plan is not None else None

    tok = q.shape[0]
    _check_dim_range("token capacity", tok, lo=1, hi=max_tokens)
    _check_dim_range("heads", heads, lo=1, hi=None)
    seq = cu_seqlens.shape[0] - 1
    _check_dim_range(
        "seq capacity", seq, lo=1, hi=max_seqs if max_seqs is not None else 4096
    )

    for name in ("q", "k", "v", "raw_g", "output"):
        t = all_named[name]
        _check_fake_tensor(
            name, t, ndim=3, dtypes=(torch.bfloat16,), shape=(tok, heads, KDA_HEAD_DIM)
        )
        _check_row_contiguous_fake(
            name, t, expected_inner=(KDA_HEAD_DIM, 1), min_outer=heads * KDA_HEAD_DIM
        )

    raw_beta = input_map["raw_beta"]
    _check_fake_tensor(
        "raw_beta", raw_beta, ndim=2, dtypes=(torch.bfloat16,), shape=(tok, heads)
    )
    for s in raw_beta.stride():
        _check_dim_range("raw_beta stride", s, lo=1, hi=None)

    a_log = input_map["A_log"]
    dt_bias = input_map["dt_bias"]
    valid_param_dtypes = (torch.bfloat16, torch.float32)
    _check_fake_tensor(
        "A_log",
        a_log,
        ndim=1,
        dtypes=valid_param_dtypes,
        shape=(heads,),
        contiguous=True,
    )
    _check_fake_tensor(
        "dt_bias",
        dt_bias,
        ndim=2,
        dtypes=valid_param_dtypes,
        shape=(heads, KDA_HEAD_DIM),
        contiguous=True,
    )
    if plan is not None:
        if a_log.dtype != getattr(torch, plan.query.a_log_dtype):
            raise ValueError("A_log dtype differs from preparation")
        if dt_bias.dtype != getattr(torch, plan.query.dt_bias_dtype):
            raise ValueError("dt_bias dtype differs from preparation")

    _check_fake_tensor(state_name, recurrent_state, ndim=4, dtypes=(torch.float32,))
    if max_slots is not None:
        _check_dim_eq(f"{state_name}.shape[0]", recurrent_state.shape[0], max_slots)
    else:
        min_slots = 1 if require_state_indices else 2 + 4 * seq
        slots_dim = recurrent_state.shape[0]
        if type(slots_dim) is int and type(min_slots) is int:
            if slots_dim < min_slots:
                raise ValueError(
                    f"{state_name}.shape[0] {slots_dim} is below required minimum {min_slots}"
                )
        else:
            torch._check(slots_dim >= min_slots)
    _check_dim_eq(f"{state_name}.shape[1]", recurrent_state.shape[1], heads)
    _check_dim_eq(f"{state_name}.shape[2]", recurrent_state.shape[2], KDA_HEAD_DIM)
    _check_dim_eq(f"{state_name}.shape[3]", recurrent_state.shape[3], KDA_HEAD_DIM)
    _check_row_contiguous_fake(
        state_name,
        recurrent_state,
        expected_inner=(KDA_HEAD_DIM * KDA_HEAD_DIM, KDA_HEAD_DIM, 1),
        min_outer=heads * KDA_HEAD_DIM * KDA_HEAD_DIM,
    )

    _check_fake_tensor(
        "cu_seqlens", cu_seqlens, ndim=1, dtypes=(torch.int32,), contiguous=True
    )

    idx_dtypes = (torch.int32, torch.int64)
    idx_names = (
        ("initial_state_indices", "final_state_indices", "checkpoint_state_indices")
        if require_state_indices
        else ("checkpoint_state_indices",)
    )
    expected_idx_dtype = (
        getattr(torch, plan.query.state_indices_dtype) if plan is not None else None
    )
    seen_idx_dtype = None
    for name in idx_names:
        t = input_map[name]
        _check_fake_tensor(
            name,
            t,
            ndim=1,
            dtypes=idx_dtypes,
            shape=(seq,),
            contiguous=(name != "final_state_indices"),
        )
        if name == "final_state_indices":
            _check_dim_range("final_state_indices stride", t.stride(0), lo=1, hi=None)
        if seen_idx_dtype is None:
            seen_idx_dtype = t.dtype
        elif t.dtype != seen_idx_dtype:
            raise TypeError("state index tensors must share one dtype")
        if expected_idx_dtype is not None and t.dtype != expected_idx_dtype:
            raise ValueError(f"{name} dtype differs from preparation")

    ckpt_off = input_map["checkpoint_offsets"]
    _check_fake_tensor(
        "checkpoint_offsets",
        ckpt_off,
        ndim=1,
        dtypes=(torch.int32,),
        shape=(seq,),
        contiguous=True,
    )

    for name in ("num_seqs", "num_tokens"):
        _check_fake_tensor(
            name,
            input_map[name],
            ndim=1,
            dtypes=(torch.int32,),
            shape=(1,),
            contiguous=True,
        )

    _check_fake_tensor("scratch", scratch, dtypes=(torch.uint8,), contiguous=True)
    min_scratch = 1
    if plan is not None and plan._prepared is not None and not plan._prepared.closed:
        layout = getattr(plan._prepared.state, "layout", None)
        if layout is not None:
            specs = layout.scratch_specs()
            if specs:
                min_scratch = max(1, int(specs[0].nbytes))
    scratch_bytes: int | torch.SymInt = 1
    for dim in scratch.shape:
        scratch_bytes = scratch_bytes * dim
    _check_dim_range("scratch bytes", scratch_bytes, lo=min_scratch, hi=None)

    mutable = (
        ("scratch", _fake_byte_interval(scratch)),
        (state_name, _fake_byte_interval(recurrent_state)),
        ("output", _fake_byte_interval(output)),
    )
    read_only = tuple(
        (name, _fake_byte_interval(input_map[name])) for name in input_names
    )
    for index, (left_name, left_interval) in enumerate(mutable):
        for right_name, right_interval in mutable[index + 1 :]:
            _check_fake_interval_disjoint(
                left_name, left_interval, right_name, right_interval, both_mutable=True
            )
        for right_name, right_interval in read_only:
            _check_fake_interval_disjoint(
                left_name, left_interval, right_name, right_interval, both_mutable=False
            )


@torch.library.custom_op(
    "b12x::kda_prefill",
    mutates_args=("scratch", "recurrent_state", "output"),
)
def _run(
    inputs: list[torch.Tensor],
    scratch: torch.Tensor,
    recurrent_state: torch.Tensor,
    output: torch.Tensor,
    plan_handle: int,
    lower_bound: float,
    scale: float | None,
    eps: float,
    max_live_tokens: int | None,
    max_live_seqs: int | None,
) -> None:
    _reject_bool_scalars(lower_bound, scale, eps)
    _check_live_bounds(max_live_tokens, max_live_seqs)
    plan = plan_from_handle(plan_handle)
    state = require_prepared(plan, "sequence.kda_prefill", output.device)
    binding = state.bind(
        _plan=plan,
        scratch=scratch,
        recurrent_state=recurrent_state,
        output=output,
        **dict(zip(_INPUTS, inputs, strict=True)),
    )
    state.run(
        binding,
        lower_bound=lower_bound,
        scale=scale,
        eps=eps,
        max_live_tokens=max_live_tokens,
        max_live_seqs=max_live_seqs,
    )


@_run.register_fake
def _fake_run(
    inputs,
    scratch,
    recurrent_state,
    output,
    plan_handle,
    lower_bound,
    scale,
    eps,
    max_live_tokens,
    max_live_seqs,
):
    _check_fake_scalars(lower_bound, scale, eps)
    _check_live_bounds(max_live_tokens, max_live_seqs)
    plan = _validate_fake_plan(plan_handle, expected_component="sequence.kda_prefill")
    _validate_fake_kda_operands(
        plan,
        input_names=_INPUTS,
        inputs=inputs,
        scratch=scratch,
        recurrent_state=recurrent_state,
        output=output,
        state_name="recurrent_state",
        require_state_indices=True,
    )
    max_tokens_hi = plan.query.max_tokens if plan is not None else None
    max_seqs_hi = plan.query.max_seqs if plan is not None else 4096
    if max_live_tokens is not None:
        _check_dim_range("max_live_tokens", max_live_tokens, lo=0, hi=max_tokens_hi)
    if max_live_seqs is not None:
        _check_dim_range("max_live_seqs", max_live_seqs, lo=0, hi=max_seqs_hi)
    return None


def run(binding, *, lower_bound, scale, eps, max_live_tokens, max_live_seqs):
    if not isinstance(binding.plan, Plan):
        raise TypeError("binding must belong to a prepared KDA prefill plan")
    _reject_bool_scalars(lower_bound, scale, eps)
    _check_live_bounds(max_live_tokens, max_live_seqs)
    _run(
        [getattr(binding, name) for name in _INPUTS],
        binding.scratch,
        binding.recurrent_state,
        binding.output,
        binding.plan.handle,
        lower_bound,
        scale,
        eps,
        max_live_tokens,
        max_live_seqs,
    )
    return binding.output
