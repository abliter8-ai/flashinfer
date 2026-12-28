# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Torch compiler custom op boundary for prepared SM120 fused MoE combine + residual + RMSNorm."""

from __future__ import annotations

import torch

from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x.preparation._tracing import resolve_fake_plan_handle
from b12x.preparation.types import Plan, plan_from_handle, require_prepared

from .._fused_moe_combine_norm import (
    _bump_output_version,
    _check_autograd_contract,
    _check_no_neg_or_conj,
)
from ._preparation import validate_prepared_operands


def _resolve_fake_plan(
    plan_handle: int, *, expert_outputs: object
) -> tuple[Plan | None, torch.device]:
    plan = resolve_fake_plan_handle(
        plan_handle, component_id="moe.combine_norm", check_frozen=True
    )
    if plan is None:
        if not isinstance(expert_outputs, torch.Tensor):
            raise TypeError(
                f"expert_outputs must be a torch.Tensor, got {type(expert_outputs).__name__}"
            )
        device = expert_outputs.device
        if device.type not in ("cuda", "meta"):
            raise ValueError("moe.combine_norm requires a CUDA device")
        return None, device
    prepared = plan._prepared
    if prepared is not None:
        device = prepared.state.device
    elif plan._device is not None:
        device = torch.device(plan._device)
    else:
        raise RuntimeError("moe.combine_norm plan has no target device")
    if device.type != "cuda":
        raise ValueError("moe.combine_norm requires a CUDA device")
    return plan, device


@torch.library.custom_op(
    "b12x::fused_moe_combine_residual_norm",
    mutates_args=("output",),
)
def fused_moe_combine_residual_norm_op(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    plan = plan_from_handle(plan_handle)
    require_prepared(plan, "moe.combine_norm", expert_outputs.device)._run_validated(
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
        check_types=False,
        check_autograd=torch.is_inference_mode_enabled(),
    )


@fused_moe_combine_residual_norm_op.register_fake
def _fused_moe_combine_residual_norm_fake(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    plan, device = _resolve_fake_plan(plan_handle, expert_outputs=expert_outputs)
    validate_prepared_operands(
        None if plan is None else plan.query,
        device,
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert=shared_expert,
        residual=residual,
        norm_weight=norm_weight,
        eps=eps,
        allow_meta=True,
        check_ptr=False,
        check_types=False,
        check_autograd=torch.is_inference_mode_enabled(),
    )


def _fused_moe_combine_residual_norm_autograd(
    keyset,
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    # Run the single autograd/forward-AD/inference-mode contract check above
    # _AutoDispatchBelowAutograd (so forward-AD unpack_dual works on both real
    # and FakeTensor operands); downstream _run_validated/_fake skip repeating
    # it unless torch.inference_mode() bypassed this Autograd key.
    _check_autograd_contract(
        output=output,
        inputs=(
            ("expert_outputs", expert_outputs),
            ("unpermute_indices", unpermute_indices),
            ("expert_weights", expert_weights),
            ("shared_expert", shared_expert),
            ("residual", residual),
            ("norm_weight", norm_weight),
        ),
    )
    with torch._C._AutoDispatchBelowAutograd():
        torch.ops.b12x.fused_moe_combine_residual_norm.default.redispatch(
            keyset & torch._C._after_autograd_keyset,
            plan_handle,
            expert_outputs,
            unpermute_indices,
            expert_weights,
            output,
            shared_expert,
            residual,
            norm_weight,
            eps,
        )


def _fused_moe_combine_residual_norm_adinplaceorview(
    keyset,
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    # When every operand is an inference tensor, PyTorch omits the Autograd
    # dispatch key even outside torch.inference_mode(); reject inference-tensor
    # output mutation here before redispatching to the backend.
    if output.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(
            "cannot mutate inference tensor output outside torch.inference_mode()"
        )
    # Redispatch before bumping output._version so rejected launches (including
    # under inference_mode, FakeTensorMode, or raw custom-op calls) never mutate
    # output._version.
    torch.ops.b12x.fused_moe_combine_residual_norm.default.redispatch(
        keyset & torch._C._after_ADInplaceOrView_keyset,
        plan_handle,
        expert_outputs,
        unpermute_indices,
        expert_weights,
        output,
        shared_expert,
        residual,
        norm_weight,
        eps,
    )
    # ADInplaceOrView owns the single output._version bump for custom-op calls;
    # PreparedMoeCombineNorm.run invokes _run_validated directly (see
    # _preparation.py) so output._version is never double-incremented.
    # Skip the version bump when compile-only discovery suppressed the launch.
    if not compile_only_launches_enabled():
        _bump_output_version(output)


def _fused_moe_combine_residual_norm_reject_neg_or_conj(
    plan_handle: int,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    shared_expert: torch.Tensor | None,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    eps: float,
) -> None:
    del plan_handle, eps
    _check_no_neg_or_conj(
        (
            ("expert_outputs", expert_outputs),
            ("unpermute_indices", unpermute_indices),
            ("expert_weights", expert_weights),
            ("output", output),
            ("shared_expert", shared_expert),
            ("residual", residual),
            ("norm_weight", norm_weight),
        )
    )
    raise ValueError("operands must not have lazy negative or conjugate bits set")


_AUTOGRAD_LIB = torch.library.Library("b12x", "IMPL")
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_autograd,
    "Autograd",
    with_keyset=True,
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_adinplaceorview,
    "ADInplaceOrView",
    with_keyset=True,
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_reject_neg_or_conj,
    "Negative",
    allow_override=True,
)
_AUTOGRAD_LIB.impl(
    "fused_moe_combine_residual_norm",
    _fused_moe_combine_residual_norm_reject_neg_or_conj,
    "Conjugate",
    allow_override=True,
)
