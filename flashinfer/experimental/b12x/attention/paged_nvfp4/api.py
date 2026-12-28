# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Public surface for :mod:`b12x.attention.paged_nvfp4` (standalone prefill).

Numerical and edge-case contract:
  - Supports ``kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv")``,
    ``(head_dim_qk, head_dim_vo)`` of ``(128, 128)``, ``(256, 256)``,
    ``(512, 256)`` or ``(512, 512)``, and
    ``page_size in (64, 128)``. Both formats share ``b12x``'s token-major
    4-tensor paged cache layout (``[pages, page_size, Hkv, D // 2]`` packed
    uint8 data with 16-byte alignment and ``[pages, page_size, Hkv, D // 16]``
    E4M3 scales with 8-byte alignment, no global tensor scale):
    ``nvfp4_4o6k`` uses 4-or-6 MAE block scales for K and fixed max/6 for V;
    ``nvfp4_4o6kv`` uses 4-or-6 MAE block scales for both K and V. See
    ``docs/design_docs/b12x_paged_nvfp4_kv_layout.md``.
  - Prefill uses SM120 FP8-MMA with producer-dequant ``e2m1 * e4m3 -> e4m3``
    saturation (clamping dequantized ``|K|`` and ``|V|`` to ``<= 448.0``) and
    overflow-safe FP16-accum scaling: ``Q_FP8_MAX=1.0`` for ``D=128``
    (``128 * 1.0 * 448 = 57,344 < 65,504``), ``Q_FP8_MAX_D256=0.5`` for
    ``D=256`` and ``Q_FP8_MAX_D512=0.25`` for ``D=512`` with factorized
    ``((dot * sm_scale_log2_q) * q_amax)`` Q-scale restoration (preventing
    ``0 * inf = NaN`` when ``q_amax * sm_scale_log2_q`` would overflow FP32),
    and ``P_FP8_SCALE=4.0``.
  - For KV cache writes over ``nvfp4_4o6k`` or ``nvfp4_4o6kv``, use
    :mod:`b12x.attention.paged_kv_write` or :mod:`b12x.attention.paged_decode`
    ``write_kv()``.
  - Requests with ``cache_seqlens[b] <= 0`` or ``qo_len <= 0`` exit early without
    writing ``output`` rows (matching ``b12x.attention.paged_decode``).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from ..._lib.gating import default_is_supported
from . import META
from ._preparation import (
    Binding,
    _parse_cuda_device,
    _require_eligible_tensor,
    make_plan,
)
from ._tuning import PagedNVFP4Config, PagedNVFP4Query, validate_query

_COMPONENT = "attention.paged_nvfp4"


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static contract for one paged NVFP4 FP8-MMA prefill attention family.

    ``max_q_per_req`` bounds each individual request's query length
    (``cu_seqlens_q[b + 1] - cu_seqlens_q[b] <= max_q_per_req``). Callers must
    honor this per-request bound: ``bind()`` validates ``total_q`` on host
    without syncing device ``cu_seqlens_q`` so capture-safe CUDA graphs remain
    zero-sync.
    """

    device: torch.device | str
    kv_format: str = "nvfp4_4o6k"
    num_q_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    max_batch: int
    max_q_per_req: int = 128
    window_left: int = -1
    causal: bool = True
    has_sinks: bool = False
    sink_layout: str = "head"
    has_factored_relative_bias: bool = False
    msa_block_sparse: bool = False
    caller_owned_placeholders: bool = False


def plan(
    caps: Caps, *, invocation=None, override: PagedNVFP4Config | None = None
) -> Plan:
    """Declare a prepared paged NVFP4 prefill attention plan."""
    return make_plan(caps, invocation=invocation, override=override)


def bind(
    plan: Plan,
    *,
    scratch=(),
    q: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    output: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    attention_sink_bias: torch.Tensor | None = None,
    relative_bias_factors: torch.Tensor | None = None,
    relative_bias_projection: torch.Tensor | None = None,
    q2k_indices: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> Binding:
    """Validate and bind live tensors to a prepared ``paged_nvfp4`` prefill plan.

    Requires ``1 <= q.shape[0] <= max_batch * max_q_per_req`` and each request's
    device query span ``cu_seqlens_q[b + 1] - cu_seqlens_q[b] <= max_q_per_req``
    (not host-synced here to keep ``bind()`` CUDA-graph capture-safe).  Live KV
    cache entries (positions ``< cache_seqlens[b]``) must be finite; unused
    page tails ``>= cache_seqlens[b]`` are masked/zero-filled before PV MMA.
    """
    if not isinstance(plan, Plan):
        raise TypeError("plan must be a Plan")
    _require_eligible_tensor("q", q)
    state = require_prepared(plan, _COMPONENT, q.device)
    return state.bind(
        plan=plan,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=attention_sink_bias,
        relative_bias_factors=relative_bias_factors,
        relative_bias_projection=relative_bias_projection,
        q2k_indices=q2k_indices,
        softmax_scale=softmax_scale,
    )


def run(binding: Binding) -> torch.Tensor:
    """Execute a bound prepared ``paged_nvfp4`` prefill plan."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be paged_nvfp4.Binding")
    if not isinstance(binding.plan, Plan):
        raise TypeError("binding.plan must be a Plan")
    _require_eligible_tensor("q", binding.q)
    if binding._bound_plan is not binding.plan:
        raise ValueError("binding belongs to a different paged_nvfp4 plan")
    if binding.plan.prepared is None:
        raise RuntimeError(
            "attention.paged_nvfp4 plan is not prepared or has been released"
        )
    return require_prepared(binding.plan, _COMPONENT, binding.q.device).run(
        binding, _q_eligibility_checked=True
    )


def is_supported(device=None) -> bool:
    """Return True if the target CUDA device supports SM120/SM121 ``paged_nvfp4``."""
    if device is None:
        return default_is_supported(None, requires=META.requires)
    try:
        resolved = _parse_cuda_device(device)
    except (TypeError, ValueError):
        return False
    if not torch.cuda.is_available():
        return False
    if resolved.index is not None and resolved.index >= torch.cuda.device_count():
        return False
    return default_is_supported(resolved, requires=META.requires)


def supports(
    *,
    kv_format: str = "nvfp4_4o6k",
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    head_dim_vo: int,
    page_size: int,
    max_q_per_req: int = 128,
    window_left: int = -1,
    causal: bool = True,
    has_sinks: bool = False,
    sink_layout: str = "head",
    has_factored_relative_bias: bool = False,
    msa_block_sparse: bool = False,
) -> bool:
    """Return True if the requested prefill geometry and feature flags are supported."""
    try:
        validate_query(
            PagedNVFP4Query(
                kv_format=kv_format,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                page_size=page_size,
                max_batch=1,
                max_q_per_req=max_q_per_req,
                window_left=window_left,
                causal=causal,
                has_sinks=has_sinks,
                sink_layout=sink_layout,
                has_factored_relative_bias=has_factored_relative_bias,
                msa_block_sparse=msa_block_sparse,
            )
        )
    except (TypeError, ValueError):
        return False
    return True


def clear_caches() -> None:
    """Compiled programs live on prepared plans."""


__all__ = [
    "Binding",
    "Caps",
    "PagedNVFP4Config",
    "PagedNVFP4Query",
    "Plan",
    "bind",
    "clear_caches",
    "is_supported",
    "plan",
    "run",
    "supports",
]
