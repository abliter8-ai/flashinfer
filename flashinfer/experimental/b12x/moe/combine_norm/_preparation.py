# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""PreparationSession compilation and retained execution for SM120 fused MoE combine+norm."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from cutlass import BFloat16, Float32, Float64, Int32

from b12x._lib.compile_plan import (
    attach_programs,
    compile_only_launches_enabled,
    load_programs,
)
from b12x._lib.compile_pool import CompileJob
from b12x._lib.compiler import run_compiled
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import current_cuda_stream
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from .._fused_moe_combine_norm import (
    FusedMoeCombineResidualNormKernel,
    _bump_output_version,
    _check_autograd_contract,
    _check_eps,
    _check_no_overlap,
    _check_operand_types,
    _check_routed_rows,
    _pointer,
    _validate_tensor,
)
from ._tuning import FusedMoeCombineNormQuery, TUNING


def _normalize_norm_weight_dtype(dtype: object) -> str:
    if dtype is torch.bfloat16 or dtype == "bfloat16":
        return "bfloat16"
    if dtype is torch.float32 or dtype == "float32":
        return "float32"
    raise ValueError(
        "norm_weight_dtype must be torch.bfloat16, torch.float32, 'bfloat16', or 'float32'"
    )


def _torch_dtype_from_name(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported norm_weight_dtype {name!r}")


def _kernel_key(q: FusedMoeCombineNormQuery) -> tuple[object, ...]:
    w_dtype = _torch_dtype_from_name(q.norm_weight_dtype)
    return (
        q.has_shared_expert,
        q.has_residual,
        q.hidden_size,
        q.top_k,
        q.norm_dtype,
        str(w_dtype),
        q.use_pdl,
        q.fast_math,
    )


def validate_prepared_operands(
    q: FusedMoeCombineNormQuery | None,
    device: torch.device,
    expert_outputs: torch.Tensor,
    unpermute_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    shared_expert: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    eps: float = 1.0e-6,
    allow_meta: bool = False,
    check_ptr: bool = True,
    check_types: bool = True,
    check_autograd: bool = True,
) -> tuple[int | torch.SymInt, torch.dtype, float | torch.SymFloat]:
    """Validate operand types, autograd, geometry, dtypes, layouts, eps, and aliasing."""
    if check_types:
        _check_operand_types(
            expert_outputs=expert_outputs,
            unpermute_indices=unpermute_indices,
            expert_weights=expert_weights,
            output=output,
            shared_expert=shared_expert,
            residual=residual,
            norm_weight=norm_weight,
        )
    if check_autograd:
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
    if q is not None:
        if (shared_expert is not None) != q.has_shared_expert:
            raise ValueError(
                f"prepared has_shared_expert={q.has_shared_expert}, got {shared_expert is not None}"
            )
        if (residual is not None) != q.has_residual:
            raise ValueError(
                f"prepared has_residual={q.has_residual}, got {residual is not None}"
            )
    expected_device = (
        torch.device("meta") if (allow_meta and expert_outputs.is_meta) else device
    )
    meta_mode = expected_device.type == "meta"
    if unpermute_indices.ndim != 2:
        expected_top_k = q.top_k if q is not None else "top_k"
        raise ValueError(
            f"unpermute_indices must be contiguous CUDA {(torch.int32,)} "
            f"with shape (rows, {expected_top_k}) on {expected_device}"
        )
    rows = unpermute_indices.shape[0]
    top_k = q.top_k if q is not None else unpermute_indices.shape[1]
    if q is None:
        if output.ndim != 2:
            raise ValueError(
                f"output must be contiguous CUDA {(torch.bfloat16,)} "
                f"with shape (rows, hidden_size) on {expected_device}"
            )
        hidden_size = output.shape[1]
        if isinstance(hidden_size, torch.SymInt):
            torch._check(hidden_size > 0)
        elif hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    else:
        hidden_size = q.hidden_size
    shape = (rows, top_k)
    _validate_tensor(
        unpermute_indices,
        "unpermute_indices",
        device=expected_device,
        dtype=torch.int32,
        shape=shape,
        allow_meta=meta_mode,
        allow_fake=allow_meta,
    )
    _validate_tensor(
        expert_weights,
        "expert_weights",
        device=expected_device,
        dtype=torch.float32,
        shape=shape,
        allow_meta=meta_mode,
        allow_fake=allow_meta,
    )
    _validate_tensor(
        expert_outputs,
        "expert_outputs",
        device=expected_device,
        dtype=torch.bfloat16,
        shape=(rows * top_k, hidden_size),
        allow_meta=meta_mode,
        allow_fake=allow_meta,
    )
    _validate_tensor(
        output,
        "output",
        device=expected_device,
        dtype=torch.bfloat16,
        shape=(rows, hidden_size),
        allow_meta=meta_mode,
        allow_fake=allow_meta,
    )
    _check_routed_rows(rows, top_k)
    eps_checked = _check_eps(eps)
    for tensor, name in ((shared_expert, "shared_expert"), (residual, "residual")):
        if tensor is not None:
            _validate_tensor(
                tensor,
                name,
                device=expected_device,
                dtype=torch.bfloat16,
                shape=(rows, hidden_size),
                allow_meta=meta_mode,
                allow_fake=allow_meta,
            )
    if q is None:
        expected_w_dtype = (
            norm_weight.dtype if norm_weight is not None else torch.bfloat16
        )
        if norm_weight is not None:
            _validate_tensor(
                norm_weight,
                "norm_weight",
                device=expected_device,
                dtype=(torch.bfloat16, torch.float32),
                shape=(hidden_size,),
                allow_meta=meta_mode,
                allow_fake=allow_meta,
            )
    else:
        expected_w_dtype = _torch_dtype_from_name(q.norm_weight_dtype)
        if q.norm_dtype is None:
            if norm_weight is not None:
                raise ValueError("norm_weight requires norm_dtype='fp32' or 'fp64'")
        else:
            if norm_weight is None:
                raise ValueError("norm_weight is required when RMSNorm is enabled")
            _validate_tensor(
                norm_weight,
                "norm_weight",
                device=expected_device,
                dtype=expected_w_dtype,
                shape=(q.hidden_size,),
                allow_meta=meta_mode,
                allow_fake=allow_meta,
            )
    _check_no_overlap(
        output,
        (
            expert_outputs,
            unpermute_indices,
            expert_weights,
            shared_expert,
            residual,
            norm_weight,
        ),
        check_ptr=check_ptr,
    )
    return rows, expected_w_dtype, eps_checked


@program_cache(scope="preparation")
def compile_combine_norm(payload, ordinal):
    q = FusedMoeCombineNormQuery(**dict(payload))
    kernel = FusedMoeCombineResidualNormKernel(
        q.hidden_size,
        q.top_k,
        norm_dtype=q.norm_dtype,
        use_pdl=q.use_pdl,
        fast_math=q.fast_math,
    )
    w_dtype = _torch_dtype_from_name(q.norm_weight_dtype)
    device = torch.device("cuda", int(ordinal))
    ctx = torch.cuda.device(device) if torch.cuda.is_available() else nullcontext()
    with ctx:
        return kernel._compile(device, w_dtype, _kernel_key(q))


@dataclass(frozen=True)
class PreparedMoeCombineNorm:
    query: FusedMoeCombineNormQuery
    device: torch.device
    program: object

    def _run_validated(
        self,
        expert_outputs: torch.Tensor,
        unpermute_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        output: torch.Tensor,
        *,
        shared_expert: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        norm_weight: torch.Tensor | None = None,
        eps: float = 1.0e-6,
        check_types: bool = True,
        check_autograd: bool = True,
    ) -> torch.Tensor:
        rows, expected_w_dtype, eps_checked = validate_prepared_operands(
            self.query,
            self.device,
            expert_outputs,
            unpermute_indices,
            expert_weights,
            output,
            shared_expert=shared_expert,
            residual=residual,
            norm_weight=norm_weight,
            eps=eps,
            allow_meta=False,
            check_ptr=True,
            check_types=check_types,
            check_autograd=check_autograd,
        )

        shared = output if shared_expert is None else shared_expert
        residual_tensor = output if residual is None else residual
        weight = output if norm_weight is None else norm_weight
        with torch.cuda.device(self.device):
            run_compiled(
                self.program,
                (
                    _pointer(expert_outputs, BFloat16),
                    _pointer(unpermute_indices, Int32),
                    _pointer(expert_weights, Float32),
                    _pointer(shared, BFloat16),
                    _pointer(residual_tensor, BFloat16),
                    _pointer(
                        weight,
                        Float32 if expected_w_dtype == torch.float32 else BFloat16,
                    ),
                    _pointer(output, BFloat16),
                    Int32(int(rows)),
                    Float64(float(eps_checked)),
                    current_cuda_stream(),
                ),
            )
        return output

    def run(
        self,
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
        self._run_validated(
            expert_outputs,
            unpermute_indices,
            expert_weights,
            output,
            shared_expert=shared_expert,
            residual=residual,
            norm_weight=norm_weight,
            eps=eps,
        )
        # Direct prepared-state execution bypasses the custom op (whose
        # ADInplaceOrView impl bumps output._version in _ops.py), so this path
        # must stay on _run_validated to preserve the single-bump invariant.
        # Skip the version bump when compile-only discovery suppressed the launch.
        if not compile_only_launches_enabled():
            _bump_output_version(output)
        return output


def make_plan(caps, *, invocation=None, override=None) -> Plan:
    from .api import Caps

    if not isinstance(caps, Caps):
        raise TypeError("caps must be moe.combine_norm.Caps")
    if invocation:
        raise ValueError("moe.combine_norm declarations carry no invocation metadata")
    normalized_weight_dtype = _normalize_norm_weight_dtype(caps.norm_weight_dtype)
    norm_weight_dtype = (
        normalized_weight_dtype if caps.norm_dtype is not None else "bfloat16"
    )
    query = FusedMoeCombineNormQuery(
        hidden_size=caps.hidden_size,
        top_k=caps.top_k,
        has_shared_expert=caps.has_shared_expert,
        has_residual=caps.has_residual,
        norm_dtype=caps.norm_dtype,
        norm_weight_dtype=norm_weight_dtype,
        use_pdl=caps.use_pdl,
        fast_math=caps.fast_math,
    )
    device = torch.device(caps.device)
    if device.type != "cuda":
        raise ValueError("moe.combine_norm requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    def jobs(config, detected):
        return (
            CompileJob.create(
                "b12x.moe.combine_norm._preparation:compile_combine_norm",
                TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, detected):
        ordinal = getattr(detected, "ordinal", None)
        if ordinal is None:
            raise RuntimeError("moe.combine_norm requires a CUDA device ordinal")
        if type(ordinal) is not int or ordinal < 0 or ordinal != device.index:
            raise ValueError(
                f"detected CUDA ordinal {ordinal!r} does not match declared device {device}"
            )
        cuda_device = torch.device("cuda", ordinal)
        with torch.cuda.device(cuda_device):
            program = compile_combine_norm(TUNING.encode_query(query), ordinal)
            load_programs(program)
            return attach_programs(
                PreparedMoeCombineNorm(query, cuda_device, program),
                program,
            )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=FrozenMapping(),
        override=override,
        _device=device,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=materialize,
    )
