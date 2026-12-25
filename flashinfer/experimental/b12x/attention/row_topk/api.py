"""Experimental prepared selection over FP32 scores and int32 candidate IDs.

Only the first ``clamp(lengths[row], 0, width)`` candidates participate.
Missing output entries are ``(-inf, -1)``. Non-negative candidate IDs are
gathered verbatim; negative ``gather_table`` entries emit ``-1``. Output
ordering is unspecified. The caller owns every input and output allocation.
"""

from dataclasses import dataclass

import torch
from torch.fx.experimental.symbolic_shapes import guard_int

from b12x._lib.gating import default_is_supported
from b12x.preparation import Plan, plan_from_handle, require_prepared
from ._preparation import (
    RowTopKQuery,
    _check_autograd_contract,
    _validate,
    _validate_plan_device,
    plan,
)


def is_supported(device=None) -> bool:
    if device is None:
        return default_is_supported(None)
    try:
        resolved = _validate_plan_device(device)
    except (TypeError, ValueError):
        return False
    if not torch.cuda.is_available():
        return False
    if resolved.index is not None and resolved.index >= torch.cuda.device_count():
        return False
    return default_is_supported(resolved)


def _resolve_fake_plan(handle, component_id: str, tensor_device: torch.device):
    if isinstance(handle, bool):
        raise TypeError("row top-k handle must be an integer")
    if isinstance(handle, torch.SymInt):
        if not handle.node.has_hint():
            raise ValueError("row top-k handle must be a concrete plan handle")
        handle_int = guard_int(handle)
    elif type(handle) is int:
        handle_int = handle
    else:
        raise TypeError("row top-k handle must be an integer")

    resolved_plan = plan_from_handle(handle_int)
    if resolved_plan.component_id != component_id:
        raise ValueError(
            f"plan belongs to {resolved_plan.component_id}, not {component_id}"
        )
    prepared = resolved_plan._prepared
    if prepared is None:
        raise RuntimeError(f"{component_id} plan is not prepared")
    if prepared.closed:
        raise RuntimeError(f"{component_id} plan resources have been released")
    actual = torch.device(tensor_device)
    if actual.type != "cuda" or actual.index != prepared.device.ordinal:
        raise ValueError("plan and tensor device differ")
    return resolved_plan.query, torch.device("cuda", prepared.device.ordinal)


@torch.library.custom_op("b12x::row_topk", mutates_args=("out_values", "out_indices"))
def _topk(
    handle: int,
    scores: torch.Tensor,
    lengths: torch.Tensor,
    gather_table: torch.Tensor,
    out_values: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    state = require_prepared(
        plan_from_handle(handle), "attention.row_topk", scores.device
    )
    state.run(scores, lengths, gather_table, out_values, out_indices)


@_topk.register_fake
def _fake(handle, scores, lengths, gather_table, out_values, out_indices):
    if not isinstance(scores, torch.Tensor):
        raise TypeError("scores must be a torch.Tensor")
    query, device = _resolve_fake_plan(handle, "attention.row_topk", scores.device)
    _validate(
        query,
        device,
        scores,
        lengths,
        gather_table,
        out_values,
        out_indices,
        fake=True,
    )
    return None


def _reject_lazy_view(handle, scores, lengths, gather_table, out_values, out_indices):
    for name, tensor in (
        ("scores", scores),
        ("lengths", lengths),
        ("gather_table", gather_table),
        ("out_values", out_values),
        ("out_indices", out_indices),
    ):
        if isinstance(tensor, torch.Tensor) and (tensor.is_neg() or tensor.is_conj()):
            raise ValueError(f"{name} must not be a lazy negated or conjugated view")
    raise ValueError("row top-k does not support lazy negated or conjugated views")


def _topk_autograd(
    keyset,
    handle: int,
    scores: torch.Tensor,
    lengths: torch.Tensor,
    gather_table: torch.Tensor,
    out_values: torch.Tensor,
    out_indices: torch.Tensor,
) -> None:
    _check_autograd_contract(
        mutable=(("out_values", out_values), ("out_indices", out_indices)),
        read_only=(
            ("scores", scores),
            ("lengths", lengths),
            ("gather_table", gather_table),
        ),
        op_name="row top-k",
    )
    with torch._C._AutoDispatchBelowAutograd():
        torch.ops.b12x.row_topk.default.redispatch(
            keyset & torch._C._after_autograd_keyset,
            handle,
            scores,
            lengths,
            gather_table,
            out_values,
            out_indices,
        )


_DISPATCH_LIB = torch.library.Library("b12x", "IMPL")
_DISPATCH_LIB.impl(
    "row_topk",
    _topk_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
_DISPATCH_LIB.impl(
    "row_topk",
    _reject_lazy_view,
    "Negative",
    allow_override=True,
)
_DISPATCH_LIB.impl(
    "row_topk",
    _reject_lazy_view,
    "Conjugate",
    allow_override=True,
)


def topk(plan: Plan, scores, lengths, gather_table, out_values, out_indices):
    if not isinstance(plan, Plan):
        raise TypeError("row top-k requires a Plan")
    _topk(plan.handle, scores, lengths, gather_table, out_values, out_indices)
    return out_values, out_indices


@dataclass(frozen=True)
class Binding:
    plan: Plan

    def __post_init__(self):
        if not isinstance(self.plan, Plan):
            raise TypeError("row top-k binding requires a Plan")
        require_prepared(self.plan, "attention.row_topk")

    def run(self, scores, lengths, gather_table, out_values, out_indices):
        return topk(self.plan, scores, lengths, gather_table, out_values, out_indices)

    __call__ = run


def bind(plan: Plan):
    return Binding(plan)


__all__ = ["RowTopKQuery", "plan", "bind", "topk", "is_supported"]
