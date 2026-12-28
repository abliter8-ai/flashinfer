"""Public surface for :mod:`b12x.attention.relative_prefill`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._preparation import (
    Binding,
    _check_concrete_tensor,
    _parse_cuda_device,
    make_plan,
)
from ._tuning import (
    RelativePrefillConfig,
    RelativePrefillQuery,
    _default_config,
    _validate_config,
    validate_query,
)

_COMPONENT = "attention.relative_prefill"


@dataclass(frozen=True, kw_only=True)
class Caps:
    """One paged full or staged-window prefill layer family's contract."""

    device: torch.device | str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    rel_extent: int
    max_batch: int
    max_total_q: int
    window_left: int = -1


def plan(
    caps: Caps, *, invocation=None, override: RelativePrefillConfig | None = None
) -> Plan:
    return make_plan(caps, invocation=invocation, override=override)


def bind(
    plan: Plan,
    *,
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
    if not isinstance(plan, Plan):
        raise TypeError(f"plan must be a Plan, got {type(plan).__name__}")
    _check_concrete_tensor("q", q)
    state = require_prepared(plan, _COMPONENT, q.device)
    return state.bind(
        plan=plan,
        scratch=scratch,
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
        softmax_scale=softmax_scale,
    )


def run(binding: Binding) -> torch.Tensor:
    if not isinstance(binding, Binding):
        raise TypeError("binding must be relative_prefill.Binding")
    if not isinstance(binding.plan, Plan):
        raise TypeError(
            f"binding.plan must be a Plan, got {type(binding.plan).__name__}"
        )
    snap = binding._validated_geometry
    if (
        binding._bound_state is None
        or snap is None
        or not snap
        or binding.q is not snap[0][0]
        or not isinstance(binding.q, torch.Tensor)
        or binding.q.device.type != "cuda"
    ):
        _check_concrete_tensor("q", binding.q)
    return require_prepared(binding.plan, _COMPONENT, binding.q.device).run(binding)


def is_supported(device=None) -> bool:
    try:
        parsed = _parse_cuda_device(device, allow_none=True)
    except (TypeError, ValueError):
        return False
    if not torch.cuda.is_available():
        return False
    if parsed is not None and parsed.index is not None:
        if parsed.index >= torch.cuda.device_count():
            return False
    return default_is_supported(parsed, requires=META.requires)


def supports(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    rel_extent: int,
    max_total_q: int,
    window_left: int = -1,
    device=None,
) -> bool:
    if not is_supported(device):
        return False
    try:
        query = RelativePrefillQuery(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            rel_extent=rel_extent,
            max_batch=1,
            max_total_q=max_total_q,
            sm_count=1,
            window_left=window_left,
        )
        validate_query(query)
        _validate_config(query, _default_config(query))
    except (TypeError, ValueError):
        return False
    return True


def clear_caches() -> None:
    """Compiled programs live on prepared plans; nothing is cached globally."""


__all__ = [
    "Binding",
    "Caps",
    "Plan",
    "RelativePrefillConfig",
    "RelativePrefillQuery",
    "bind",
    "clear_caches",
    "is_supported",
    "plan",
    "run",
    "supports",
]
