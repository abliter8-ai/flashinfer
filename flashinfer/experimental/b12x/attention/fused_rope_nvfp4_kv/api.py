# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.attention.fused_rope_nvfp4_kv`."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan

from . import META
from ._impl import (
    FUSED_ROPE_NVFP4_KV_COMPILE_ID,
    FUSED_ROPE_NVFP4_KV_COMPILE_VERSION,
    FUSED_ROPE_NVFP4_KV_THREADS,
    FusedQkNormRopeNvfp4KvWriteKernel,
    FusedRopeNvfp4KvKey,
    SUPPORTED_HEAD_DIMS,
    SUPPORTED_PAGE_SIZES,
    _check_autograd_contract,
    clear_caches,
    compile_fused_rope_nvfp4_kv_write,
    dequantize_nvfp4_paged_kv,
    fused_qk_norm_rope_nvfp4_kv_write,
    fused_qk_norm_rope_nvfp4_kv_write_reference,
    fused_rope_nvfp4_kv_operands,
    is_supported,
    make_rope_inv_freq,
    quantize_nvfp4_block16_reference,
    validate_geometry,
)
from ._ops import fused_rope_nvfp4_kv_write_op
from ._preparation import make_plan
from ._tuning import FusedRopeNvfp4KvQuery

SUPPORTS_FUSED_ROPE_NVFP4_KV = True


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static geometry and mode contract for fused QK-Norm + RoPE + NVFP4 KV writes."""

    device: torch.device | str
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    page_size: int
    rope_interleaved: bool = False
    has_qk_norm: bool = True
    norm_weight_bf16: bool = True
    norm_unit_offset: bool = False
    kv_4o6_v: bool = False
    use_pdl: bool = True


def plan(caps: Caps, *, invocation=None, override=None) -> Plan:
    """Declare a prepared fused QK-Norm + RoPE + NVFP4 paged KV write plan."""
    return make_plan(caps, invocation=invocation, override=override)


def run(
    plan: Plan,
    *,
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
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    mscale: float = 1.0,
) -> None:
    """Execute a prepared fused QK-Norm + RoPE + NVFP4 KV write through its custom op."""
    if isinstance(eps, bool) or isinstance(mscale, bool):
        raise TypeError("eps and mscale must be real numbers, not bool")
    _check_autograd_contract(
        {
            "query": query,
            "key": key,
            "value": value,
            "q_out": q_out,
            "k_cache": k_cache,
            "k_scales": k_scales,
            "v_cache": v_cache,
            "v_scales": v_scales,
            "slot_mapping": slot_mapping,
            "positions": positions,
            "inv_freq": inv_freq,
            "q_norm_weight": q_norm_weight,
            "k_norm_weight": k_norm_weight,
        }
    )
    eps_arg = (
        eps
        if isinstance(eps, torch.SymFloat)
        else (torch.sym_float(eps) if isinstance(eps, torch.SymInt) else float(eps))
    )
    mscale_arg = (
        mscale
        if isinstance(mscale, torch.SymFloat)
        else (
            torch.sym_float(mscale)
            if isinstance(mscale, torch.SymInt)
            else float(mscale)
        )
    )
    fused_rope_nvfp4_kv_write_op(
        plan.handle,
        query,
        key,
        value,
        q_out,
        k_cache,
        k_scales,
        v_cache,
        v_scales,
        slot_mapping,
        positions,
        inv_freq,
        q_norm_weight,
        k_norm_weight,
        eps_arg,
        mscale_arg,
    )


__all__ = list(META.entry_points)
