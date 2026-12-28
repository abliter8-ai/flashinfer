# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.attention.isocast`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._preparation import Binding, PagedIsoCastPool, make_plan
from ._tuning import (
    CELL_TOKENS,
    ISOCAST_TUNING,
    PAGE_CELLS,
    PAGE_TOKENS,
    IsoCastConfig,
    IsoCastQuery,
    plane_specs,
    validate_query,
)

_COMPONENT = "attention.isocast"


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static contract for one prepared IsoCast v3 paged KV attention family."""

    device: torch.device | str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    max_batch: int
    max_pages_per_req: int
    max_exact_tokens: int = 192
    mode: str = "balanced"
    paged: bool = True
    stride_m: int = 1
    return_lse: bool = False
    include_pack: bool = True


def plan(
    caps: Caps,
    *,
    invocation=None,
    override: IsoCastConfig | None = None,
) -> Plan:
    """Declare a prepared IsoCast v3 attention (and optional packing) plan."""
    return make_plan(caps, invocation=invocation, override=override)


def bind(
    plan: Plan,
    *,
    scratch=(),
    q: torch.Tensor,
    k_exact: torch.Tensor,
    v_exact: torch.Tensor,
    pool: PagedIsoCastPool,
    page_table: torch.Tensor,
    num_cells_per_req: torch.Tensor,
    t_ex_per_req: torch.Tensor,
    max_cells: int,
    signs: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None = None,
    k_new: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    signs_q: torch.Tensor | None = None,
    signs_k: torch.Tensor | None = None,
    omega_rms: torch.Tensor | None = None,
    k_ex_slot_ids: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    record_tiers: bool = False,
) -> Binding:
    """Validate and bind live tensors to a prepared IsoCast v3 decode plan."""
    state = require_prepared(plan, _COMPONENT, q.device)
    return state.bind(
        plan=plan,
        scratch=scratch,
        q=q,
        k_exact=k_exact,
        v_exact=v_exact,
        pool=pool,
        page_table=page_table,
        num_cells_per_req=num_cells_per_req,
        t_ex_per_req=t_ex_per_req,
        max_cells=max_cells,
        signs=signs,
        output=output,
        output_lse=output_lse,
        k_new=k_new,
        v_new=v_new,
        signs_q=signs_q,
        signs_k=signs_k,
        omega_rms=omega_rms,
        k_ex_slot_ids=k_ex_slot_ids,
        softmax_scale=softmax_scale,
        record_tiers=record_tiers,
    )


def run(binding: Binding) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Execute a bound prepared IsoCast v3 decode invocation."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be isocast.Binding")
    state = require_prepared(binding.plan, _COMPONENT, binding.q.device)
    return state.run(binding)


def compute_sb0_gauge(
    plan: Plan,
    *,
    k_sb0: torch.Tensor,
    signs: torch.Tensor,
    lam_d_out: torch.Tensor,
    signs_q_out: torch.Tensor,
    signs_k_out: torch.Tensor,
    q_sb0: torch.Tensor | None = None,
    d_rot: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute SB0 dual-gauge ``(lam_d, signs_q, signs_k)`` using a prepared plan."""
    state = require_prepared(plan, _COMPONENT, k_sb0.device)
    return state.compute_sb0_gauge(
        k_sb0=k_sb0,
        signs=signs,
        lam_d_out=lam_d_out,
        signs_q_out=signs_q_out,
        signs_k_out=signs_k_out,
        q_sb0=q_sb0,
        d_rot=d_rot,
    )


def transform_exact(
    plan: Plan,
    *,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    signs: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    signs_k: torch.Tensor | None = None,
    k_raw_out: torch.Tensor | None = None,
    v_raw_out: torch.Tensor | None = None,
    out_tok_off: int = 0,
    raw_tok_off: int = 0,
) -> None:
    """Transform exact sink/local KV tokens into IsoCast rotated/gauged space."""
    state = require_prepared(plan, _COMPONENT, k_in.device)
    state.transform_exact(
        k_in=k_in,
        v_in=v_in,
        signs=signs,
        k_out=k_out,
        v_out=v_out,
        signs_k=signs_k,
        k_raw_out=k_raw_out,
        v_raw_out=v_raw_out,
        out_tok_off=out_tok_off,
        raw_tok_off=raw_tok_off,
    )


def bisect_and_pack_paged(
    plan: Plan,
    *,
    scratch=(),
    k_far_raw: torch.Tensor,
    v_far_raw: torch.Tensor,
    signs: torch.Tensor,
    pool: PagedIsoCastPool,
    page_table: torch.Tensor,
    out_vref_sum: torch.Tensor,
    page_off: int = 0,
    prev_vref_sum: torch.Tensor | None = None,
    prev_vref_count: int = 0,
    lam_d: torch.Tensor | None = None,
    signs_k: torch.Tensor | None = None,
    w_d: torch.Tensor | None = None,
    lam_v: float = 0.75,
    phase_cluster: bool = False,
) -> tuple[torch.Tensor, int]:
    """Bisect and pack 512-token super-blocks directly into ``PagedIsoCastPool``."""
    state = require_prepared(plan, _COMPONENT, k_far_raw.device)
    return state.bisect_and_pack_paged(
        scratch=scratch,
        k_far_raw=k_far_raw,
        v_far_raw=v_far_raw,
        signs=signs,
        pool=pool,
        page_table=page_table,
        out_vref_sum=out_vref_sum,
        page_off=page_off,
        prev_vref_sum=prev_vref_sum,
        prev_vref_count=prev_vref_count,
        lam_d=lam_d,
        signs_k=signs_k,
        w_d=w_d,
        lam_v=lam_v,
        phase_cluster=phase_cluster,
    )


def is_supported(device: torch.device | str | None = None) -> bool:
    return default_is_supported(device, requires=META.requires)


def supports(caps: Caps) -> bool:
    try:
        query = IsoCastQuery(
            num_q_heads=int(caps.num_q_heads),
            num_kv_heads=int(caps.num_kv_heads),
            head_dim=int(caps.head_dim),
            max_batch=int(caps.max_batch),
            max_pages_per_req=int(caps.max_pages_per_req),
            max_exact_tokens=int(caps.max_exact_tokens),
            mode=str(caps.mode),
            paged=bool(caps.paged),
            stride_m=int(caps.stride_m),
            return_lse=bool(caps.return_lse),
            include_pack=bool(caps.include_pack),
        )
        validate_query(query)
    except (TypeError, ValueError):
        return False
    return is_supported(caps.device)


def clear_caches() -> None:
    """Compiled programs live on prepared plans."""


__all__ = [
    "Binding",
    "CELL_TOKENS",
    "Caps",
    "ISOCAST_TUNING",
    "IsoCastConfig",
    "IsoCastQuery",
    "PAGE_CELLS",
    "PAGE_TOKENS",
    "PagedIsoCastPool",
    "Plan",
    "bind",
    "bisect_and_pack_paged",
    "clear_caches",
    "compute_sb0_gauge",
    "is_supported",
    "plan",
    "plane_specs",
    "run",
    "supports",
    "transform_exact",
]
