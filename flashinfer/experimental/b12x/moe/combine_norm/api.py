# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.moe.combine_norm`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan

from .._fused_moe_combine_norm import (
    FusedMoeCombineResidualNormKernel,
    _check_eps,
    _check_operand_types,
    clear_fused_moe_combine_norm_cache as clear_caches,
    fused_moe_combine_residual_norm,
    is_supported,
)
from . import META
from ._ops import fused_moe_combine_residual_norm_op
from ._preparation import make_plan
from ._tuning import FusedMoeCombineNormQuery

SUPPORTS_FUSED_MOE_COMBINE_NORM = True


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static geometry and mode contract for SM120 fused MoE combine + residual + RMSNorm."""

    device: torch.device | str
    hidden_size: int
    top_k: int
    has_shared_expert: bool = False
    has_residual: bool = False
    norm_dtype: str | None = "fp32"
    norm_weight_dtype: torch.dtype | str = torch.bfloat16
    use_pdl: bool = True
    fast_math: bool = False


def plan(caps: Caps, *, invocation=None, override=None) -> Plan:
    """Declare a prepared SM120 fused MoE combine + residual + RMSNorm plan."""
    return make_plan(caps, invocation=invocation, override=override)


def run(
    plan: Plan,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    shared_expert: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Execute a prepared SM120 fused MoE combine + residual + RMSNorm plan."""
    if not isinstance(plan, Plan):
        raise TypeError(f"moe.combine_norm requires a Plan, got {type(plan).__name__}")
    _check_operand_types(
        expert_outputs=expert_outputs,
        unpermute_indices=unpermute_indices,
        expert_weights=expert_weights,
        output=output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
    )
    eps_checked = _check_eps(eps)
    fused_moe_combine_residual_norm_op(
        plan.handle,
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert,
        residual,
        norm_weight,
        eps_checked,
    )
    return output


__all__ = list(META.entry_points)
