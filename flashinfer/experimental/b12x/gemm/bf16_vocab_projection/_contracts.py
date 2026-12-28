"""Declarative and prepared BF16 vocabulary projection boundary."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import FrozenMapping, Plan
from b12x.preparation.types import require_prepared

from ._kernel import bf16_vocab_projection  # noqa: F401
from ._tuning import Bf16VocabProjectionConfig

_TRITON_PTR_ALIGN_BYTES = 16


def _canonical_device(device: torch.device | str) -> torch.device:
    result = torch.device(device)
    if result.type == "cuda" and result.index is None:
        result = torch.device("cuda", torch.cuda.current_device())
    return result


@dataclass(frozen=True, kw_only=True)
class Caps:
    device: torch.device | str
    max_tokens: int
    in_features: int
    out_features: int
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", _canonical_device(self.device))
        for name in ("max_tokens", "in_features", "out_features"):
            raw = getattr(self, name)
            if type(raw) is not int or raw <= 0:
                raise ValueError(f"{name} must be a positive integer, got {raw!r}")
        if self.dtype != torch.bfloat16:
            raise TypeError("BF16 vocabulary projection requires torch.bfloat16")


@dataclass(frozen=True, kw_only=True)
class Binding:
    plan: Plan
    source: torch.Tensor
    weight: torch.Tensor


def plan(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: Bf16VocabProjectionConfig | None = None,
) -> Plan:
    """Declare vocabulary projection preparation without resolving a backend."""
    from ._preparation import make_plan

    return make_plan(caps, invocation=invocation, override=override)


def _validate_inputs(
    caps: Caps,
    *,
    source: torch.Tensor,
    weight: torch.Tensor,
    triton_backend: bool = False,
) -> None:
    if source.ndim != 2 or not 0 < source.shape[0] <= caps.max_tokens:
        raise ValueError(
            f"source must have 1..{caps.max_tokens} rows, got {tuple(source.shape)}"
        )
    if source.shape[1] != caps.in_features:
        raise ValueError(f"source K must be {caps.in_features}, got {source.shape[1]}")
    if tuple(weight.shape) != (caps.out_features, caps.in_features):
        raise ValueError(
            f"weight must have shape {(caps.out_features, caps.in_features)}, got {tuple(weight.shape)}"
        )
    if triton_backend and source.shape[0] * caps.out_features >= 2**31:
        raise ValueError(
            "Triton vocabulary projection requires rows * out_features < 2**31"
        )
    for name, tensor in (("source", source), ("weight", weight)):
        if tensor.device != caps.device:
            raise ValueError(f"{name} must be on {caps.device}, got {tensor.device}")
        if tensor.dtype != caps.dtype:
            raise TypeError(f"{name} must have dtype {caps.dtype}, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if triton_backend and tensor.data_ptr() % _TRITON_PTR_ALIGN_BYTES != 0:
            raise ValueError(
                f"{name} must be {_TRITON_PTR_ALIGN_BYTES}-byte aligned for the Triton backend"
            )


def _bind(
    caps: Caps,
    *,
    plan: Plan,
    source: torch.Tensor,
    weight: torch.Tensor,
    triton_backend: bool = False,
) -> Binding:
    _validate_inputs(caps, source=source, weight=weight, triton_backend=triton_backend)
    return Binding(plan=plan, source=source, weight=weight)


def bind(plan: Plan, *, source: torch.Tensor, weight: torch.Tensor) -> Binding:
    """Bind live tensors to a fully prepared vocabulary projection."""
    state = require_prepared(plan, "gemm.bf16_vocab_projection", source.device)
    return state.bind(plan=plan, source=source, weight=weight)


def run(binding: Binding) -> torch.Tensor:
    """Run only the backend selected during preparation."""
    if not isinstance(binding, Binding):
        raise TypeError("binding must be Binding")
    return torch.ops.b12x.bf16_vocab_projection(
        binding.source,
        binding.weight,
        binding.plan.handle,
    )


__all__ = ["Binding", "Caps", "Plan", "bind", "plan", "run"]
