# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared fused QK-Norm/RoPE/NVFP4 KV writes."""

from __future__ import annotations

import torch

from b12x.preparation._tracing import resolve_fake_plan_handle
from b12x.preparation.types import plan_from_handle, require_prepared


@torch.library.custom_op(
    "b12x::fused_rope_nvfp4_kv_write",
    mutates_args=("q_out", "k_cache", "k_scales", "v_cache", "v_scales"),
)
def fused_rope_nvfp4_kv_write_op(
    plan_handle: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    eps: float,
    mscale: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, "attention.fused_rope_nvfp4_kv", query.device).run(
        query=query,
        key=key,
        value=value,
        q_out=q_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
        eps=eps,
        mscale=mscale,
    )


@fused_rope_nvfp4_kv_write_op.register_fake
def _fused_rope_nvfp4_kv_write_fake(
    plan_handle: int,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    q_norm_weight: torch.Tensor | None,
    k_norm_weight: torch.Tensor | None,
    eps: float,
    mscale: float,
) -> None:
    from ._impl import _validate_fake_operands

    plan = resolve_fake_plan_handle(
        plan_handle,
        component_id="attention.fused_rope_nvfp4_kv",
        component_mismatch_message=(
            "fused_rope_nvfp4_kv_write requires an attention.fused_rope_nvfp4_kv Plan"
        ),
        closed_message="fused_rope_nvfp4_kv plan has been closed",
    )

    _validate_fake_operands(
        query=query,
        key=key,
        value=value,
        q_out=q_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slot_mapping,
        positions=positions,
        inv_freq=inv_freq,
        q_norm_weight=q_norm_weight,
        k_norm_weight=k_norm_weight,
        eps=eps,
        mscale=mscale,
        plan=plan,
    )
