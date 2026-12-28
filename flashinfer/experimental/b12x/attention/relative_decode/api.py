"""Public surface for :mod:`b12x.attention.relative_decode`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._preparation import Binding, _resolve_cuda_device, make_plan
from ._tuning import (
    RelativeDecodeConfig,
    RelativeDecodeQuery,
    _default_config,
    _require_exact_bool,
    _require_exact_int,
    _validate_config,
    validate_query,
)

_COMPONENT = "attention.relative_decode"


@dataclass(frozen=True, kw_only=True)
class Caps:
    """One relative-attention layer family's decode/verify contract."""

    device: torch.device | str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    is_window: bool
    commit_ring: bool
    page_or_window: int
    window_left: int
    rel_extent: int
    max_batch: int
    max_q_per_req: int = 1
    max_total_q: int | None = None


def plan(
    caps: Caps, *, invocation=None, override: RelativeDecodeConfig | None = None
) -> Plan:
    """Declare a relative decode/verify layer family; ``PreparationSession`` compiles it."""
    return make_plan(caps, invocation=invocation, override=override)


def bind(
    plan: Plan,
    *,
    scratch,
    q: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    starts: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    gated: torch.Tensor,
    staged_k: torch.Tensor | None = None,
    staged_v: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    state_rows: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> Binding:
    """Bind caller tensors to a prepared plan (capture-safe: no allocation).

    Callers must give each active request exclusive writable cache slots:
    shared read-only prefix pages are supported, whereas a physical page being
    written by one active request must not be read or written by another active
    request in the same launch.
    """
    if not isinstance(plan, Plan):
        raise TypeError(f"plan must be a Plan, got {type(plan).__name__}")
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"q must be a torch.Tensor, got {type(q).__name__}")
    state = require_prepared(plan, _COMPONENT, q.device)
    return state.bind(
        plan=plan,
        scratch=scratch,
        q=q,
        new_k=new_k,
        new_v=new_v,
        k_cache=k_cache,
        v_cache=v_cache,
        starts=starts,
        cu_seqlens_q=cu_seqlens_q,
        bias=bias,
        gate=gate,
        sink=sink,
        gated=gated,
        staged_k=staged_k,
        staged_v=staged_v,
        page_table=page_table,
        state_rows=state_rows,
        softmax_scale=softmax_scale,
    )


def run(binding: Binding) -> torch.Tensor:
    """Launch the prepared forward (and split merge); returns ``gated``."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be relative_decode.Binding")
    if not isinstance(binding.plan, Plan):
        raise TypeError(
            f"binding.plan must be a Plan, got {type(binding.plan).__name__}"
        )
    if not isinstance(binding.q, torch.Tensor):
        raise TypeError(
            f"binding.q must be a torch.Tensor, got {type(binding.q).__name__}"
        )
    return require_prepared(binding.plan, _COMPONENT, binding.q.device).run(binding)


def is_supported(device=None) -> bool:
    try:
        if not torch.cuda.is_available():
            return False
        if device is not None:
            device = _resolve_cuda_device(device, check_available=True)
        return default_is_supported(device, requires=META.requires)
    except (TypeError, ValueError, RuntimeError, AssertionError):
        return False


def supports(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    is_window: bool,
    commit_ring: bool,
    page_or_window: int,
    window_left: int,
    rel_extent: int,
    max_q_per_req: int = 1,
    device=None,
) -> bool:
    """Whether a layer family's geometry and device fit this op's contract."""
    if not is_supported(device):
        return False
    try:
        q_heads = _require_exact_int("num_q_heads", num_q_heads)
        kv_heads = _require_exact_int("num_kv_heads", num_kv_heads)
        hdim = _require_exact_int("head_dim", head_dim)
        window = _require_exact_bool("is_window", is_window)
        commit = _require_exact_bool("commit_ring", commit_ring)
        pow_size = _require_exact_int("page_or_window", page_or_window)
        wleft = _require_exact_int("window_left", window_left)
        rext = _require_exact_int("rel_extent", rel_extent)
        max_q = _require_exact_int("max_q_per_req", max_q_per_req)
        query = RelativeDecodeQuery(
            num_q_heads=q_heads,
            num_kv_heads=kv_heads,
            head_dim=hdim,
            is_window=window,
            commit_ring=commit,
            page_or_window=pow_size,
            window_left=wleft,
            rel_extent=rext,
            max_batch=1,
            max_q_per_req=max_q,
            max_total_q=max_q,
            sm_count=1,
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
    "RelativeDecodeConfig",
    "RelativeDecodeQuery",
    "bind",
    "clear_caches",
    "is_supported",
    "plan",
    "run",
    "supports",
]
