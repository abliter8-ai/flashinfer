"""Declarative configuration and session-prepared plans."""

from __future__ import annotations

import importlib
from typing import Any

from .._lib.compile_plan import (
    CompiledCuTeProgram,
    DeferredCuTeKernel,
    DeferredTritonKernel,
    attach_programs,
    compile_only_launches,
    launch_triton,
    load_programs,
    register_native_triton_jit,
)
from .._lib.compile_pool import (
    CompileJob,
    register_worker_initializer,
    unregister_worker_initializer,
    worker_initializers,
)
from .._lib.program_cache import program_cache
from .._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from ._efficiency import AutotuneEffort, autotune_effort
from ._measurement import capture_benchmark_call
from ._measurement import _l2_flush_fn as l2_flush_fn
from ._progress import PreparationDisplay
from .device import DetectedDevice, detect_device
from .session import (
    CollectiveBarrierTimeout,
    PreparationJob,
    PreparationSession,
    coalesce_requests,
    declaration_key,
    expand_requests,
    iter_plans,
    prepare_default,
)
from .tuning import (
    BackendConfig,
    CollectiveBucket,
    CollectiveGrid,
    EligiblePlan,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningConfiguration,
    TuningContract,
    make_fixed_contract,
)
from .types import (
    CandidateResourceIneligibleError,
    CollectiveRequirement,
    CollectiveTuningRequirement,
    CompositePlan,
    DeviceIdentity,
    FixedMemoryRequirements,
    FrozenMapping,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    PreparationProgress,
    PreparationRequest,
    PreparationResult,
    PreparedCall,
    PreparedSlot,
    PreparedState,
    Selection,
    TuningCacheRequirement,
    TuningRequirement,
    current_plan,
    current_prepared_state,
    custom_plan,
    is_composite_plan,
    plan_compile_jobs,
    plan_from_handle,
    plan_memory_requirements,
    plan_variants,
    require_prepared,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SCRATCH_ALIGN_BYTES": (".._lib.scratch_layout", "SCRATCH_ALIGN_BYTES"),
    "align_up": (".._lib.scratch_layout", "align_up"),
    "current_cuda_stream": (".._lib.utils.device", "current_cuda_stream"),
    "get_active_sm_count": (".._lib.utils.device", "get_active_sm_count"),
    "get_num_sm": (".._lib.utils.device", "get_num_sm"),
    "limit_active_sm_count": (".._lib.utils.device", "limit_active_sm_count"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr = target
        value = getattr(importlib.import_module(module_name, __name__), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "prepare_default",
    "AutotuneEffort",
    "autotune_effort",
    "BackendConfig",
    "CandidateResourceIneligibleError",
    "CollectiveBarrierTimeout",
    "CollectiveBucket",
    "CollectiveGrid",
    "CollectiveRequirement",
    "CollectiveTuningRequirement",
    "CompileJob",
    "CompiledCuTeProgram",
    "CompositePlan",
    "DeferredCuTeKernel",
    "DeferredTritonKernel",
    "DetectedDevice",
    "DeviceIdentity",
    "EligiblePlan",
    "FixedMemoryRequirements",
    "FrozenMapping",
    "Knob",
    "MemoryRequirements",
    "PersistentMemory",
    "ParameterBinding",
    "ParameterSpace",
    "Plan",
    "PreparationProgress",
    "PreparationJob",
    "PreparationSession",
    "PreparationDisplay",
    "PreparationRequest",
    "PreparationResult",
    "PreparedCall",
    "PreparedSlot",
    "PreparedState",
    "SCRATCH_ALIGN_BYTES",
    "ScratchBufferSpec",
    "Selection",
    "TuningCacheRequirement",
    "TuningConfiguration",
    "TuningContract",
    "TuningRequirement",
    "align_up",
    "attach_programs",
    "capture_benchmark_call",
    "coalesce_requests",
    "compile_only_launches",
    "current_cuda_stream",
    "current_plan",
    "current_prepared_state",
    "custom_plan",
    "declaration_key",
    "detect_device",
    "expand_requests",
    "get_active_sm_count",
    "get_num_sm",
    "is_composite_plan",
    "iter_plans",
    "l2_flush_fn",
    "launch_triton",
    "limit_active_sm_count",
    "load_programs",
    "make_fixed_contract",
    "plan_compile_jobs",
    "plan_from_handle",
    "plan_memory_requirements",
    "plan_variants",
    "program_cache",
    "register_native_triton_jit",
    "register_worker_initializer",
    "require_prepared",
    "scratch_buffer_spec",
    "scratch_tensor",
    "unregister_worker_initializer",
    "worker_initializers",
]
