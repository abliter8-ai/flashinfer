# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared AOT, FakeTensor, and FunctionalTensor tracing-contract helpers."""

from __future__ import annotations

import torch

from b12x._lib.runtime_control import kernel_resolution_frozen
from b12x.preparation.types import Plan, plan_from_handle

try:
    from torch._subclasses.fake_tensor import (
        FakeTensor as _FakeTensor,
        is_fake as _is_fake_fn,
    )
except ImportError:
    _FakeTensor = ()
    _is_fake_fn = None

try:
    from torch._subclasses.functional_tensor import (
        FunctionalTensor as _FunctionalTensor,
    )
except ImportError:
    _FunctionalTensor = ()

_IS_FUNCTIONAL_TENSOR = getattr(torch, "_is_functional_tensor", None)
_FROM_FUNCTIONAL_TENSOR = getattr(torch, "_from_functional_tensor", None)
_IS_FUNCTORCH_WRAPPED = getattr(
    getattr(torch._C, "_functorch", None),
    "is_functorch_wrapped_tensor",
    None,
)


def unwrap_tracing_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Peel Python and C++ FunctionalTensor wrappers to reach the inner tensor."""
    while True:
        if _FunctionalTensor and isinstance(tensor, _FunctionalTensor):
            tensor = tensor.elem
        elif (
            _IS_FUNCTIONAL_TENSOR is not None
            and _FROM_FUNCTIONAL_TENSOR is not None
            and _IS_FUNCTIONAL_TENSOR(tensor)
        ):
            tensor = _FROM_FUNCTIONAL_TENSOR(tensor)
        else:
            return tensor


def _is_raw_fake_tensor(tensor: torch.Tensor) -> bool:
    if (
        type(tensor) is torch.Tensor
        and not getattr(tensor, "_is_fake", False)
        and (_IS_FUNCTORCH_WRAPPED is None or not _IS_FUNCTORCH_WRAPPED(tensor))
    ):
        return False
    return bool(
        getattr(tensor, "_is_fake", False)
        or (bool(_FakeTensor) and isinstance(tensor, _FakeTensor))
        or (_is_fake_fn is not None and _is_fake_fn(tensor))
    )


def is_fake_or_meta_tensor(tensor: object) -> bool:
    """Return True when ``tensor`` (after unwrapping) is a FakeTensor or meta tensor."""
    if not isinstance(tensor, torch.Tensor):
        return False
    inner = unwrap_tracing_tensor(tensor)
    return bool(inner.is_meta or _is_raw_fake_tensor(inner))


def safe_data_ptr(tensor: torch.Tensor, *, unwrapped: bool = False) -> int | None:
    """Return the concrete data pointer after unwrapping, or ``None`` for fake/meta storage."""
    inner = tensor if unwrapped else unwrap_tracing_tensor(tensor)
    if inner.is_meta or _is_raw_fake_tensor(inner):
        return None
    return int(inner.data_ptr())


def safe_storage_offset(tensor: torch.Tensor) -> int | torch.SymInt:
    """Return ``storage_offset()`` on the unwrapped underlying tensor."""
    return unwrap_tracing_tensor(tensor).storage_offset()


def is_alias_of(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Check storage aliasing after unwrapping FunctionalTensor wrappers."""
    return bool(
        torch._C._is_alias_of(unwrap_tracing_tensor(left), unwrap_tracing_tensor(right))
    )


def _extract_concrete_handle(handle: object, *, component_id: str) -> int | None:
    """Extract a concrete integer handle without specializing symbolic SymInts.

    Concrete ``int`` values and constant-folded ``torch.SymInt`` expressions
    resolve to an ``int``. Hinted and unbacked symbolic ``torch.SymInt`` handles
    return ``None`` so AOT export (``unbacked_sources``) and dynamic tracing
    never raise ``GuardOnDataDependentSymNode`` or emit spurious handle guards.
    """
    if isinstance(handle, bool):
        raise TypeError(f"{component_id} plan handle must be an integer, got bool")
    if isinstance(handle, torch.SymInt):
        node = getattr(handle, "node", None)
        expr = getattr(node, "expr", None)
        if isinstance(expr, int) or getattr(expr, "is_Integer", False):
            return int(expr)
        return None
    if isinstance(handle, int):
        return int(handle)
    raise TypeError(
        f"{component_id} plan handle must be an integer, got {type(handle).__name__}"
    )


def resolve_fake_plan_handle(
    handle: object,
    *,
    component_id: str,
    expected_query_type: type | None = None,
    require_prepared: bool = False,
    check_frozen: bool = False,
    component_mismatch_message: str | None = None,
    closed_message: str | None = None,
) -> Plan | None:
    """Resolve and validate a plan handle inside a ``register_fake`` handler.

    Returns ``None`` when ``handle`` is a symbolic (hinted or unbacked)
    ``torch.SymInt`` so callers validate plan-independent tensor contracts
    without concretizing unbacked AOT handle symbols.
    """
    handle_int = _extract_concrete_handle(handle, component_id=component_id)
    if handle_int is None:
        return None

    plan = plan_from_handle(handle_int)
    if not isinstance(plan, Plan):
        raise TypeError(f"{component_id} requires a Plan, got {type(plan).__name__}")
    if plan.component_id != component_id:
        raise ValueError(
            component_mismatch_message
            or f"plan belongs to {plan.component_id}, not {component_id}"
        )
    if expected_query_type is not None and not isinstance(
        plan.query, expected_query_type
    ):
        raise TypeError(f"{component_id} plan requires {expected_query_type.__name__}")
    prepared = plan._prepared
    if prepared is not None and prepared.closed:
        raise RuntimeError(
            closed_message or f"{component_id} plan resources have been released"
        )
    if prepared is None:
        if require_prepared:
            raise RuntimeError(f"{component_id} plan is not prepared")
        if check_frozen and kernel_resolution_frozen():
            raise RuntimeError(
                f"{component_id} plan is not prepared and kernel resolution is frozen"
            )
    return plan


__all__ = [
    "is_alias_of",
    "is_fake_or_meta_tensor",
    "resolve_fake_plan_handle",
    "safe_data_ptr",
    "safe_storage_offset",
    "unwrap_tracing_tensor",
]
