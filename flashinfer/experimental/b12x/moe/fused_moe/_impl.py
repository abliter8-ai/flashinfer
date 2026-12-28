"""Tensor-parallel MoE entrypoints backed by fused CuTe DSL kernels."""

from __future__ import annotations

import b12x.moe._shared.kernels.w4a16.kernel.direct_launch as _module_moe__shared_kernels_w4a16_kernel_direct_launch


from b12x._lib.quant.block_codec import BLOCK_CODECS

import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import triton
import triton.language as tl
import torch
import torch.nn.functional as F
from torch.profiler import record_function

from b12x._lib.compile_plan import launch_triton, planning
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
)
from b12x._lib.intrinsics.math import align_up
from b12x._lib.intrinsics.reference import as_grouped_scale_view, swizzle_block_scale
from b12x._lib.utils.device import (
    current_cuda_stream,
    effective_cooperative_sms,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr
from cutlass.cutlass_dsl import Int32
from b12x.moe._shared.routing import (
    route_topk as triton_route_topk,
    _validate_score_options,
)
from b12x.moe._shared.kernels.relu2 import (
    MoEDynamicKernelClampedRelu2,
    MoEDynamicKernelRelu2,
    MoEMicroKernelClampedRelu2,
    MoEMicroKernelRelu2,
)
from b12x.moe._shared.kernels.silu import (
    MoEDynamicKernelSilu,
    MoEDynamicKernelSwiGLUOAI,
    MoEMicroKernelSilu,
    MoEMicroKernelSwiGLUOAI,
)
from b12x.moe._shared.kernels.geglu import (
    MoEDynamicKernelGeglu,
    MoEMicroKernelGeglu,
)
from b12x.moe._shared.kernels.situ import (
    MoEDynamicKernelSitu,
    MoEMicroKernelSitu,
)
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    GEGLU,
    SITU,
    SWIGLUOAI_UNINTERLEAVE,
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_moe_activation,
    normalize_relu2_clamp_scale_for_activation,
    normalize_swiglu_alpha_for_activation,
    normalize_swiglu_beta_for_activation,
    normalize_swiglu_limit_for_activation,
    normalize_w13_layout as _normalize_w13_layout,
    normalize_w13_layout_for_activation as _normalize_w13_layout_for_activation,
)
from b12x.moe._shared.kernels.micro.config import (
    _BLOCK_DIM as _DIRECT_MICRO_BLOCK_DIM,
    _direct_k_segments_for_k,
    _direct_k_segments_supported,
)
from b12x.moe._shared.kernels.dynamic.kernel import (
    attach_dynamic_cooperative_meta,
    require_dynamic_min_compute_sms,
)
from b12x.moe._shared.kernels.micro.kernel import (
    MoEMicroKernelBackend,
    attach_micro_cooperative_meta,
)
from b12x.moe._shared.execution import (
    MoEExecutionPlan,
    MoERegime,
    GemmEngine,
    MoESpec,
    MoEWeightPreparationPlan,
    OutputReduction,
    PreparedWeightLayout,
    WeightPreparationTransform,
    WorkScheduler,
    lower_moe_execution,
    make_moe_spec,
    mxfp4_mma_tiles_cover,
    plan_moe_weight_preparation,
)
from b12x.moe._shared.execution import (
    _SOURCE_FORMATS as _EXECUTION_SOURCE_FORMATS,
    _TRELLIS_SOURCE_FORMATS as _EXECUTION_TRELLIS_SOURCE_FORMATS,
)
from b12x.moe._shared.trellis_codebooks import LUT_E4M3
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT,
    W4A8_WEIGHT_PACK_STANDARD,
    apply_w4a8_canonical_lane_u32,
    apply_w4a8_nibble_split_u32,
    normalize_w4a8_weight_pack,
    require_compiled_w4a8_weight_pack,
    tag_compiled_w4a8_weight_pack,
)
from b12x.moe._shared.trellis_codebooks import PROCEDURAL_NPK
from b12x.moe._shared.trellis_codebooks import TRELLIS256_BITS
from b12x.moe._shared.trellis_codebooks import is_half_bit_trellis
from b12x.moe._shared.trellis_codebooks import normalize_trellis_bits
from b12x.moe._shared.trellis_codebooks import (
    mixed_trellis_max_planner_bits,
    mixed_trellis_max_route_block_size,
    trellis_planner_weight_bits,
)
from b12x.preparation import DeviceIdentity
from b12x._lib.runtime_control import (
    raise_if_kernel_resolution_frozen,
)
from b12x._lib.scratch import (
    ScratchBufferSpec,
    scratch_buffer_spec,
    scratch_tensor,
)

from ._route_pack_cache import route_pack_prewarm_key
from ._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    _NRV2_M1_DIRECT_SHAPES,
    _nrv2_staged_prefill_geometry,
    _nrv2_staged_prefill_tokens,
)

logger = logging.getLogger(__name__)
_B12X_TIMING = (
    os.getenv("B12X_TIMING", "0") == "1" or os.getenv("VLLM_B12X_TIMING", "0") == "1"
)
_B12X_TIMING_THRESHOLD_MS = float(
    os.getenv(
        "B12X_TIMING_THRESHOLD_MS",
        os.getenv("VLLM_B12X_TIMING_THRESHOLD_MS", "0"),
    )
)

_NVFP4_BLOCK_SIZE = 16
_RUNTIME_MEMREF_LIMIT = (1 << 31) - 1
_LEVEL_TILE_M = 128
_LEVEL_TILE_N = 128
_DYNAMIC_SLICE_CHUNK = 1
_DYNAMIC_WORK_SOURCE_ENV = "B12X_DYNAMIC_WORK_SOURCE"
_DYNAMIC_WORK_SOURCE_DEFAULT = "materialized_queue"
_DYNAMIC_EXTERNAL_ROUTE_PLAN_ENV = "B12X_DYNAMIC_EXTERNAL_ROUTE_PLAN"
_DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS = 4096
_DYNAMIC_EXTERNAL_ROUTE_PLAN_BLOCK_ROUTES = 256
_DYNAMIC_COMPACT_W4A8_EXTERNAL_ROUTE_PLAN_MAX_ROWS = 256
_DYNAMIC_PREQUANT_EXTERNAL_ROUTE_PLAN_MAX_ROWS = 131072
_PREQUANT_ROUTE_HIST_BLOCK = 1024
_PREQUANT_ROUTE_SCATTER_BLOCK = 256
_DYNAMIC_WORK_SOURCES = {
    "persistent_grid",
    "materialized_queue",
    "ready_queue",
}
_W4A16_ROUTE_PACK_PREWARMED: set[tuple[object, ...]] = set()
# W4A8's unified dynamic specialization consumes an N256/K128 lane-major
# weight representation.  Preparation is independent from scheduling: the
# same representation serves both materialized queue and persistent-grid work.
_DYNAMIC_W4A8_REPACKED_ENV = "B12X_DYNAMIC_W4A8_REPACKED"
_DYNAMIC_W4A8_SHARE_INPUT_ENV = "B12X_DYNAMIC_W4A8_SHARE_INPUT"
_DYNAMIC_W4A8_MATERIALIZED_ENV = "B12X_DYNAMIC_W4A8_MATERIALIZED"
# Captured by plan construction as a constraint on NVFP4 materialization.
_DYNAMIC_NVFP4_MATERIALIZED_ENV = "B12X_NVFP4_DYNAMIC_MATERIALIZED"
_W4A8_CONVERT_SCRATCH_MB_ENV = "B12X_W4A8_CONVERT_SCRATCH_MB"
_W4A8_CONVERT_SCRATCH_MB_DEFAULT = 64
# The source-format vocabulary is owned by b12x.moe._shared.execution;
# these views keep the historical local names.
_FP4_SOURCE_FORMATS = {name: name for name in _EXECUTION_SOURCE_FORMATS}
_TRELLIS_SOURCE_FORMATS = frozenset(_EXECUTION_TRELLIS_SOURCE_FORMATS)
_PROJECTION_MIXED_TRELLIS_MAX_ROUTE_BLOCK_SIZE = 48
_W4A16_SCALE_FORMATS = {
    "iq2_xs": "iq2_xs",
    "iq2_xxs": "iq2_xxs",
    "q8_0": "q8_0",
    "nrv1_g128": "nrv1_g128",
    "nrv2_g16": "nrv2_g16",
    "nrv2_g32": "nrv2_g32",
    "nrv2_g64": "nrv2_g64",
    "nrv2_g128": "nrv2_g128",
    "nrv2_r128": "nrv2_r128",
    "e4m3_k16": "e4m3_k16",
    "e4m3_k32": "e4m3_k32",
    "e8m0_k32": "e8m0_k32",
}

_DEVICE_CAPABILITY_CACHE: dict[int, tuple[int, int]] = {}


def _current_compute_capability() -> tuple[int, int] | None:
    """Return the active CUDA device capability without repeated driver queries."""

    if not torch.cuda.is_available():
        return None
    device_index = torch.cuda.current_device()
    capability = _DEVICE_CAPABILITY_CACHE.get(device_index)
    if capability is None:
        capability = tuple(torch.cuda.get_device_capability(device_index))
        _DEVICE_CAPABILITY_CACHE[device_index] = capability
    return capability


@dataclass(kw_only=True)
class TPMoEWorkspace:
    """Reusable scratch buffers for one `b12x_moe_fp4` shape family."""

    implementation: str
    quant_mode: str
    state_E: int
    weight_E: int
    max_rows: int
    k: int
    n: int
    num_topk: int
    device: torch.device
    dtype: torch.dtype
    row_counts: torch.Tensor
    token_map: torch.Tensor
    token_weights: torch.Tensor
    packed_input: torch.Tensor
    packed_input_scale: torch.Tensor
    barrier_count: torch.Tensor
    barrier_epoch: torch.Tensor
    packed_a_view: object = None
    sfa_ptr: object = None
    packed_a_flat: torch.Tensor | None = None
    scale_flat: torch.Tensor | None = None
    packed_a_storage_ptr: object = None
    route_workspace: "_TPRouteWorkspace | None" = None
    volatile_launch_state: bool = False

    def bind_fp4(self, **kwargs) -> "TPMoEFP4Binding":
        return build_tp_moe_fp4_binding(scratch=self, **kwargs)

    def bind_route(self, **kwargs) -> "TPMoERouteBinding":
        return build_tp_moe_route_binding(scratch=self, **kwargs)

    def bind_sparse_fp4(self, **kwargs) -> "TPMoESparseFP4Binding":
        return build_tp_moe_sparse_fp4_binding(scratch=self, **kwargs)


@dataclass(kw_only=True)
class TPMicroWorkspace(TPMoEWorkspace):
    routed_rows_capacity: int
    active_expert_count: torch.Tensor
    weight_expert_ids: torch.Tensor
    global_to_local_expert: torch.Tensor
    compact_topk_ids: torch.Tensor
    micro_intermediate: torch.Tensor


@dataclass(kw_only=True)
class TPDynamicWorkspace(TPMoEWorkspace):
    routed_rows_capacity: int
    physical_tiles_capacity: int
    task_capacity: int
    route_output: torch.Tensor
    materialized_intermediate: torch.Tensor
    expert_write_rows: torch.Tensor
    expert_tile_base: torch.Tensor
    input_gs: torch.Tensor
    down_input_scale: torch.Tensor
    pair_head: torch.Tensor
    producers_done_count: torch.Tensor
    all_work_published: torch.Tensor
    task_head: torch.Tensor
    task_tail: torch.Tensor
    task_ready: torch.Tensor
    task_expert: torch.Tensor
    task_m_tile: torch.Tensor
    task_slice_begin: torch.Tensor
    task_slice_count: torch.Tensor
    task_valid_rows: torch.Tensor
    tile_write_count: torch.Tensor
    input_gs_src_ptr: int = 0
    down_input_scale_src_ptr: int = 0
    raw_routes: bool = False


@dataclass(kw_only=True)
class TPW4A16Workspace:
    implementation: str
    quant_mode: str
    activation: str
    state_E: int
    weight_E: int
    route_E: int
    max_rows: int
    k: int
    n: int
    num_topk: int
    device: torch.device
    dtype: torch.dtype
    routed_rows_capacity: int
    intermediate_cache13: torch.Tensor
    intermediate_cache2: torch.Tensor
    prefill_sum_accum: torch.Tensor | None
    fc1_c_tmp: torch.Tensor
    fc2_c_tmp: torch.Tensor
    packed_route_indices: torch.Tensor
    block_expert_ids: torch.Tensor
    packed_route_count: torch.Tensor
    expert_offsets: torch.Tensor
    expert_counts: torch.Tensor | None = None
    full_rotation_output: torch.Tensor | None = None
    rotation_a_gate: torch.Tensor | None = None
    rotation_a_up: torch.Tensor | None = None
    kernel_workspace: torch.Tensor | None = None
    full_rotation: bool = False
    trellis_bits: int | float = 3
    trellis_tile_config: tuple[int, int, int, int] | None = None
    trellis_pair_kinds: frozenset[str] | None = None
    trellis_codebook: str | None = None
    intermediate_hadamard: bool = False
    route_block_size_m: int | None = None
    planned_token_counts: frozenset[int] = field(default_factory=frozenset)
    planned_apply_router_weight_on_input: bool = False
    planned_swiglu_limit: float | None = None
    planned_swiglu_alpha: float = 1.0
    planned_swiglu_beta: float = 0.0
    planned_relu2_clamp_scale: float | None = None
    planned_scale_format: str = "e4m3_k16"
    planned_collect_activation_amax: bool = False
    planned_pipeline_stages: int | None = None
    planned_small_m_occupancy: int | None = None
    planned_prefill_fused_sum_fp32: bool = False
    planned_sms: int | None = None
    planned_fused_moe_launches: dict[object, object] = field(default_factory=dict)
    planned_topk_sum_launches: dict[object, object] = field(default_factory=dict)
    # Mapped direct-route launches, keyed by exact live token count. These
    # consume global router ids plus the binding's global->local map inside the
    # fused kernel and therefore bypass expert route packing during decode.
    planned_mapped_direct_launches: dict[int, object] = field(default_factory=dict)
    # Unmapped direct-top-k launches for non-gated W4A16, keyed by exact live
    # token count. These retain the separate top-k reduction.
    planned_direct_topk_launches: dict[int, object] = field(default_factory=dict)
    # TC-decode fused-sum launches, keyed by exact token count (only the small-M
    # decode sizes in TC-decode's supported set, packed layout only).
    planned_tc_decode_launches: dict[int, object] = field(default_factory=dict)
    route_workspace: "_TPRouteWorkspace | None" = None
    volatile_launch_state: bool = False

    def bind_fp4(self, **kwargs) -> "TPMoEFP4Binding":
        return build_tp_moe_fp4_binding(scratch=self, **kwargs)

    def bind_route(self, **kwargs) -> "TPMoERouteBinding":
        return build_tp_moe_route_binding(scratch=self, **kwargs)

    def bind_sparse_fp4(self, **kwargs) -> "TPMoESparseFP4Binding":
        return build_tp_moe_sparse_fp4_binding(scratch=self, **kwargs)


@dataclass
class TPMoEWorkspacePool:
    """Caller-owned capacity-based workspace cache for one execution lane.

    A single explicit pool may be shared across layers in a lane. Independent
    overlapping lanes must use distinct pools; internal fork/join streams share
    the lane pool and therefore the same scratch arena.
    """

    workspaces: Dict[Tuple, object] = field(default_factory=dict)
    route_workspaces: Dict[Tuple, "_TPRouteWorkspace"] = field(default_factory=dict)
    core_arenas: Dict[Tuple, "_TPCoreArena"] = field(default_factory=dict)
    shared_arena: torch.Tensor | None = None
    shared_arena_nbytes: int = 0
    route_workspace_nbytes: int = 0
    core_arena_offset_bytes: int = 0
    core_arena_nbytes: int = 0
    frozen: bool = False

    def clear(self) -> None:
        self.workspaces.clear()
        self.route_workspaces.clear()
        self.core_arenas.clear()

    def bind_shared_arena(
        self,
        shared_arena: torch.Tensor,
        *,
        route_workspace_nbytes: int,
        core_workspace_nbytes: int,
        frozen: bool = True,
    ) -> None:
        if shared_arena.dtype != torch.uint8:
            raise TypeError(
                f"shared_arena must have dtype torch.uint8, got {shared_arena.dtype}"
            )
        route_workspace_nbytes = align_up(max(int(route_workspace_nbytes), 0), 16)
        core_workspace_nbytes = max(int(core_workspace_nbytes), 0)
        required = route_workspace_nbytes + core_workspace_nbytes
        if shared_arena.numel() < max(required, 1):
            raise ValueError(
                f"shared_arena has {shared_arena.numel()} bytes, but MoE workspace requires {required}"
            )
        self.clear()
        self.shared_arena = shared_arena
        self.shared_arena_nbytes = int(shared_arena.numel())
        self.route_workspace_nbytes = route_workspace_nbytes
        self.core_arena_offset_bytes = route_workspace_nbytes
        self.core_arena_nbytes = core_workspace_nbytes
        self.frozen = bool(frozen)

    def bind_fp4(self, **kwargs) -> "TPMoEFP4Binding":
        return build_tp_moe_fp4_binding(scratch=self, **kwargs)

    def bind_route(self, **kwargs) -> "TPMoERouteBinding":
        return build_tp_moe_route_binding(scratch=self, **kwargs)

    def bind_sparse_fp4(self, **kwargs) -> "TPMoESparseFP4Binding":
        return build_tp_moe_sparse_fp4_binding(scratch=self, **kwargs)


@dataclass(frozen=True, kw_only=True)
class _PreparedW4A8Weights:
    """Exact tiled W4A8 weights prepared for the unified dynamic kernel."""

    w13_rp: torch.Tensor
    w13_sfb: torch.Tensor
    w2_rp: torch.Tensor
    w2_sfb: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    params_dtype: torch.dtype
    source_format: str = "fp4_e8m0_k32"
    w13_layout: str = "w13"
    n64_repack: bool = False
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_format",
            _normalize_fp4_source_format(self.source_format),
        )
        object.__setattr__(self, "w13_layout", _normalize_w13_layout(self.w13_layout))
        object.__setattr__(
            self, "weight_pack", normalize_w4a8_weight_pack(self.weight_pack)
        )
        object.__setattr__(self, "num_experts", int(self.num_experts))
        object.__setattr__(self, "hidden_size", int(self.hidden_size))
        object.__setattr__(self, "intermediate_size", int(self.intermediate_size))


@dataclass(frozen=True, kw_only=True)
class _PreparedWeightRepresentation:
    """One materialized representation selected by the weight planner."""

    quant_mode: str
    layout: PreparedWeightLayout
    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(self, "quant_mode", str(self.quant_mode).lower())
        object.__setattr__(self, "layout", PreparedWeightLayout(self.layout))


@dataclass(frozen=True, kw_only=True)
class B12XFP4ExpertWeights:
    """The sole owner and complete runtime contract for FP4 MoE experts.

    The weight and scale fields are canonical storage handles.  A planner may
    reinterpret or repack those allocations in place, but a representation is
    invalid if its FC1/FC2 weights live in different storage.  Execution takes
    this object directly; there is no raw-weights-plus-prepared dual API.
    """

    plan: MoEWeightPreparationPlan
    a1_gscale: torch.Tensor  # reciprocal activation global scale for FC1 input
    w1_fp4: torch.Tensor
    w1_blockscale: torch.Tensor
    w1_alphas: torch.Tensor
    a2_gscale: torch.Tensor  # reciprocal activation global scale for FC2 input
    w2_fp4: torch.Tensor
    w2_blockscale: torch.Tensor
    w2_alphas: torch.Tensor
    representation: _PreparedWeightRepresentation | None = None
    immutable_input_scales: bool = False
    nvfp4_csf: object | None = None
    a4_prefill_scales: bool = False
    w13_normalized: bool = False
    w1_prefill_global: torch.Tensor | None = None
    w2_prefill_global: torch.Tensor | None = None
    _uniform_a1_scale: bool = field(default=False, init=False, repr=False)
    _a1_scale_version: int | None = field(default=None, init=False, repr=False)
    # TrellisMX small-M plans keyed by ``(top_k, max_tokens)``. A plan holds
    # views of this bundle's tensors and read-only compiled programs, but no
    # mutable call buffer: every binding carves its own scratch out of the
    # caller's arena. The plans live and die with the bundle;
    # dataclasses.replace() starts an empty cache.
    _trellismx_smallm_plans: dict = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _m1_unit_scale_versions: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.plan, MoEWeightPreparationPlan):
            raise TypeError("plan must be a MoEWeightPreparationPlan")
        for name, tensor in (
            ("a1_gscale", self.a1_gscale),
            ("w1_fp4", self.w1_fp4),
            ("w1_blockscale", self.w1_blockscale),
            ("w1_alphas", self.w1_alphas),
            ("a2_gscale", self.a2_gscale),
            ("w2_fp4", self.w2_fp4),
            ("w2_blockscale", self.w2_blockscale),
            ("w2_alphas", self.w2_alphas),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
        representation = self.representation
        if representation is not None:
            if not isinstance(representation, _PreparedWeightRepresentation):
                raise TypeError(
                    "representation must be a planner-created prepared weight "
                    "representation"
                )
            key = (representation.quant_mode, representation.layout)
            if representation.quant_mode not in self.plan.quant_modes:
                raise ValueError(
                    f"prepared quant_mode={representation.quant_mode!r} is absent "
                    "from the weight-preparation plan"
                )
            required = self.plan.required_weight_layout(representation.quant_mode)
            if required is not representation.layout:
                raise ValueError(
                    f"prepared layout={representation.layout.value!r} does not "
                    "match planned layout="
                    f"{required.value if required is not None else None!r}"
                )
            value = representation.value
            prepared_w1 = getattr(value, "w13_rp", getattr(value, "w13", None))
            prepared_w2 = getattr(value, "w2_rp", getattr(value, "w2", None))
            prepared_s1 = getattr(value, "w13_sfb", getattr(value, "w13_scale", None))
            prepared_s2 = getattr(value, "w2_sfb", getattr(value, "w2_scale", None))
            if not isinstance(prepared_w1, torch.Tensor) or not isinstance(
                prepared_w2, torch.Tensor
            ):
                raise TypeError("prepared representation is missing FC1/FC2 tensors")
            if (
                prepared_w1.untyped_storage().data_ptr()
                != self.w1_fp4.untyped_storage().data_ptr()
                or prepared_w2.untyped_storage().data_ptr()
                != self.w2_fp4.untyped_storage().data_ptr()
            ):
                raise ValueError(
                    "prepared FC1/FC2 tensors must reuse the expert package's "
                    "canonical allocations; retaining source plus repack is invalid"
                )
            if self.plan.discards_source_parameters:
                if not isinstance(prepared_s1, torch.Tensor) or not isinstance(
                    prepared_s2, torch.Tensor
                ):
                    raise TypeError("prepared representation is missing FC1/FC2 scales")
                if (
                    prepared_s1.untyped_storage().data_ptr()
                    != self.w1_blockscale.untyped_storage().data_ptr()
                    or prepared_s2.untyped_storage().data_ptr()
                    != self.w2_blockscale.untyped_storage().data_ptr()
                ):
                    raise ValueError(
                        "a transferred representation must be the package's "
                        "canonical scale storage"
                    )
            for name, expected_value in (
                ("num_experts", self.num_experts),
                ("hidden_size", self.hidden_size),
                ("intermediate_size", self.intermediate_size),
            ):
                actual_value = getattr(value, name, None)
                if actual_value is not None and int(actual_value) != expected_value:
                    raise ValueError(
                        f"prepared {name}={int(actual_value)} does not match "
                        f"plan {name}={expected_value}"
                    )
            actual = {key}
            if self.source_format == "nrv2" and representation.quant_mode == "nvfp4":
                # One row-major NRV2 representation serves A4 and the A16
                # token cutoff (the W2A16 kernel reads it as nrv2_r128).
                actual |= {
                    (mode, representation.layout)
                    for mode in self.plan.quant_modes
                    if self.plan.required_weight_layout(mode) is representation.layout
                }
        else:
            actual = set()
        expected = {
            (mode, required)
            for mode in self.plan.quant_modes
            if (required := self.plan.required_weight_layout(mode)) is not None
        }
        if actual != expected:
            raise ValueError(
                "materialized weight representation does not match the plan: "
                f"expected={sorted((m, l.value) for m, l in expected)}, "
                f"actual={sorted((m, l.value) for m, l in actual)}"
            )
        source_mode_selected = self.source_format != "nrv2" and bool(
            {"nvfp4", "w4a8_nvfp4"} & self.plan.quant_modes
        )
        if source_mode_selected or representation is None:
            if self.w1_fp4.ndim != 3 or self.w2_fp4.ndim != 3:
                raise ValueError("source-native FP4 expert weights must be rank-3")
            actual_w2 = (
                int(self.w2_fp4.shape[0]),
                int(self.w2_fp4.shape[1]),
                int(self.w2_fp4.shape[2]) * 2,
            )
            expected_w2 = (
                self.num_experts,
                self.hidden_size,
                self.intermediate_size,
            )
            if actual_w2 != expected_w2:
                raise ValueError(
                    "FC2 shape does not match the prepared plan: "
                    f"actual={actual_w2}, expected={expected_w2}"
                )

        if representation is not None:
            # A representation that depends on how its owner is assembled
            # (the TrellisMX record with an attached P8 runtime) checks it.
            validate_owner = getattr(representation.value, "validate_owner", None)
            if validate_owner is not None:
                validate_owner(self)

        if (
            self.immutable_input_scales
            and "nvfp4" in self.plan.quant_modes
            and not self.a1_gscale.is_meta
        ):
            # Weight preparation may inspect values; binding and graph replay
            # may not. Preserve the vector so caller-owned scratch bindings can
            # keep reading canonical expert scales without expansion copies.
            scales = self.a1_gscale.detach().reshape(-1)
            if scales.numel() > 1:
                uniform = bool(
                    (torch.isfinite(scales) & (scales > 0) & (scales == scales[0]))
                    .all()
                    .item()
                )
                object.__setattr__(self, "_uniform_a1_scale", uniform)
                if not torch.is_inference(self.a1_gscale):
                    object.__setattr__(
                        self, "_a1_scale_version", self.a1_gscale._version
                    )

        if (
            _m1_fp32_atomic_source(self.source_format)
            and "nvfp4" in self.plan.quant_modes
        ):
            globals_ = (
                self.a1_gscale,
                self.a2_gscale,
                self.w1_alphas,
                self.w2_alphas,
                *(
                    (self.w1_prefill_global, self.w2_prefill_global)
                    if self.w1_prefill_global is not None
                    and self.w2_prefill_global is not None
                    else ()
                ),
            )
            if not any(t.is_meta for t in globals_):
                if all(
                    bool((torch.isfinite(t) & (t > 0)).all().item()) for t in globals_
                ):
                    object.__setattr__(
                        self,
                        "_m1_unit_scale_versions",
                        tuple(
                            None if torch.is_inference(t) else t._version
                            for t in globals_
                        ),
                    )

    def _check_m1_fp32_atomic_scales(self) -> None:
        # These prepared globals must remain immutable for a live CUDA graph.
        # Inference tensors have no version counter and use that same contract.
        globals_ = (
            self.a1_gscale,
            self.a2_gscale,
            self.w1_alphas,
            self.w2_alphas,
            *(
                (self.w1_prefill_global, self.w2_prefill_global)
                if self.w1_prefill_global is not None
                and self.w2_prefill_global is not None
                else ()
            ),
        )
        versions = self._m1_unit_scale_versions
        if versions is None or any(
            version is not None and t._version != version
            for t, version in zip(globals_, versions)
        ):
            raise ValueError(
                "M1 FP32 atomic output requires prepared, unchanged globals"
            )

    def can_share_input(self, *, input_scales_static: bool) -> bool:
        """Whether one NVFP4 input quantization can serve every routed expert.

        Vector sharing requires immutable_input_scales at weight preparation:
        values must not change while a binding or captured graph remains live.
        Reprepare weights and recapture graphs after changing those values.
        Versioned eager mutations invalidate the preparation-time proof;
        inference tensors rely on the explicitly supplied static contract.
        """
        if self.a1_gscale.numel() == 1:
            return True
        if (
            not self.immutable_input_scales
            or not input_scales_static
            or not self._uniform_a1_scale
        ):
            return False
        return (
            self._a1_scale_version is None
            or self.a1_gscale._version == self._a1_scale_version
        )

    def _micro_scale_counts(self) -> tuple[int, int]:
        if (
            self.source_format == "nrv2"
            and self.a1_gscale is self.a2_gscale
            and self.immutable_input_scales
            and self._uniform_a1_scale
            and self.a1_gscale.numel() > 1
        ):
            if self._a1_scale_version is None:
                raise ValueError("shared micro input scales require a version counter")
            if not self.can_share_input(input_scales_static=True):
                raise ValueError("input scales changed after shared-input preparation")
            return (1, 1)
        return (int(self.a1_gscale.numel()), int(self.a2_gscale.numel()))

    @property
    def source_format(self) -> str:
        return self.plan.source_format

    @property
    def w13_layout(self) -> str:
        return self.plan.w13_layout

    @property
    def w4a8_weight_pack(self) -> str | None:
        rep = self.representation
        if rep is not None and isinstance(rep.value, _PreparedW4A8Weights):
            return rep.value.weight_pack
        return None

    @property
    def activation(self) -> str:
        return self.plan.activation

    @property
    def num_experts(self) -> int:
        return self.plan.num_experts

    @property
    def hidden_size(self) -> int:
        return self.plan.hidden_size

    @property
    def intermediate_size(self) -> int:
        return self.plan.intermediate_size

    def representation_for(self, quant_mode: str) -> Any | None:
        quant_mode = str(quant_mode).lower()
        required = self.plan.required_weight_layout(quant_mode)
        if required is None:
            return None
        representation = self.representation
        if (
            representation is not None
            # One NRV2 representation serves A4 and the A16 token cutoff.
            and (
                representation.quant_mode == quant_mode
                or (
                    self.source_format == "nrv2"
                    and representation.quant_mode == "nvfp4"
                )
            )
            and representation.layout is required
        ):
            return representation.value
        raise RuntimeError(
            f"planned {quant_mode!r} representation {required.value!r} was not "
            "materialized"
        )


def _prepared_payload_for_runtime(
    experts: B12XFP4ExpertWeights,
    *,
    quant_mode: str,
    source_format: str,
    activation: str,
    w13_layout: str,
    dtype: torch.dtype,
    hidden_size: int,
) -> Any | None:
    if not isinstance(experts, B12XFP4ExpertWeights):
        raise TypeError(
            "runtime MoE launches require B12XFP4ExpertWeights from "
            "prepare_b12x_fp4_moe_weights"
        )
    expected = (
        str(quant_mode).lower(),
        _normalize_fp4_source_format(source_format),
        normalize_moe_activation(activation),
        _normalize_w13_layout_for_activation(activation, w13_layout),
        str(dtype).removeprefix("torch."),
        int(hidden_size),
    )
    actual = (
        str(quant_mode).lower(),
        experts.source_format,
        experts.plan.activation,
        experts.w13_layout,
        experts.plan.io_dtype,
        experts.hidden_size,
    )
    if expected != actual:
        raise ValueError(
            "prepared-weight contract does not match runtime: "
            f"runtime={expected}, experts={actual}"
        )
    return experts.representation_for(quant_mode)


def _select_prepared_quant_mode(
    experts: B12XFP4ExpertWeights,
    requested: str | None,
) -> str:
    modes = experts.plan.quant_modes
    if requested is None:
        if len(modes) != 1:
            raise ValueError(
                "quant_mode is required when a prepared-weight plan contains "
                f"multiple recipes: {sorted(modes)}"
            )
        return next(iter(modes))
    quant_mode = _normalize_quant_mode_requested(requested)
    if quant_mode not in modes:
        raise ValueError(
            f"quant_mode={quant_mode!r} is absent from the prepared-weight "
            f"plan {sorted(modes)}"
        )
    return quant_mode


@dataclass(frozen=True, kw_only=True)
class B12XTopKRouting:
    """Top-k routing selection for sparse-block MoE wrappers."""

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: torch.Tensor | None = None
    flat_ids: torch.Tensor | None = None
    flat_weights: torch.Tensor | None = None


@dataclass(kw_only=True)
class _TPRouteWorkspace:
    router_logits: torch.Tensor
    topk_logits: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class _TensorAllocSpec:
    name: str
    shape: Tuple[int, ...]
    dtype: torch.dtype
    init: str = "empty"


@dataclass(frozen=True, kw_only=True)
class _TPCoreWorkspacePlan:
    implementation: str
    quant_mode: str
    activation: str
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    relu2_clamp_scale: float | None = None
    state_E: int
    weight_E: int
    route_E: int
    routed_rows: int
    max_rows: int
    k: int
    n: int
    num_topk: int
    device: torch.device
    dtype: torch.dtype
    deterministic_output: bool = False
    raw_routes: bool = False
    dynamic_physical_tiles: int | None = None
    dynamic_task_capacity: int | None = None
    dynamic_tile_m: int | None = None
    dynamic_tile_n: int | None = None
    dynamic_route_mode: str | None = None
    full_rotation: bool = False
    projection_mixed_trellis: bool = False
    exl3_roofline: bool = False
    exl3_prefill_mode: str = "w2a16"
    trellis_bits: int | float = 3
    trellis_tile_config: tuple[int, int, int, int] | None = None
    trellis_pair_kinds: frozenset[str] | None = None
    trellis_tier_bits: tuple[int | float, ...] | None = None
    trellis_codebook: str | None = None
    intermediate_hadamard: bool = False
    route_block_size_m: int | None = None
    prefill_fused_sum_fp32: bool = False
    planned_sms: int | None = None
    tensor_specs: Tuple[_TensorAllocSpec, ...] = ()


@dataclass
class _TPCoreArena:
    plan: _TPCoreWorkspacePlan
    shared_arena: torch.Tensor
    tensors: Dict[str, torch.Tensor]


@dataclass(frozen=True, kw_only=True)
class TPMoEArenaLayout:
    route_workspace_nbytes: int
    core_workspace_nbytes: int
    total_nbytes: int
    core_token_counts: tuple[int, ...] = ()
    # TrellisMX: where the small-M arm's caller-owned buffers live in the arena
    # and how many bytes they take (zero when the arm does not serve this
    # variant). ``smallm_layout`` is the arm's buffer layout, kept so bind can
    # carve exactly the views preparation sized.
    smallm_workspace_offset: int = 0
    smallm_workspace_nbytes: int = 0
    smallm_layout: object | None = None


@dataclass(frozen=True, kw_only=True)
class TPMoEPlan:
    """Logical launch plan plus precision-neutral MoE execution descriptors."""

    spec: MoESpec
    execution: MoEExecutionPlan
    implementation: str
    quant_mode: str
    activation: str
    decode_config: MoeDecodeConfig
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float = 1.0
    swiglu_beta: float = 0.0
    relu2_clamp_scale: float | None = None
    state_E: int
    weight_E: int
    routed_rows: int
    max_rows: int
    k: int
    n: int
    num_topk: int
    device: torch.device
    dtype: torch.dtype
    max_tokens_per_launch: int
    dynamic_physical_tiles: int | None = None
    dynamic_task_capacity: int | None = None
    reserve_sms: int = 0
    skip_zero_scatter: bool = False
    trellis_bits: int | float | None = None
    trellis_codebook: str | None = None
    trellis_tile_config: tuple[int, int, int, int] | None = None

    @property
    def deterministic_output(self) -> bool:
        return self.execution.reduction is OutputReduction.ROUTE_BUFFER_TOPK_SUM


@dataclass(frozen=True, kw_only=True)
class TPMoEScratchCaps:
    output_layout: str = "token"
    split_fc1_scales: bool = False
    max_tokens: int
    num_topk: int
    device: torch.device | str
    weight_plan: MoEWeightPreparationPlan
    quant_mode: str
    decode_config: MoeDecodeConfig
    core_token_counts: tuple[int, ...] | None = None
    route_num_experts: int | None = None
    route_logits_dtype: torch.dtype | None = None
    apply_router_weight_on_input: bool = False
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    relu2_clamp_scale: float | None = None
    collect_activation_amax: bool = False
    deterministic_output: bool | None = None
    w4a16_block_size_m: int | None = None
    w4a16_fast_math: bool = True
    w4a16_prefill_fused_sum: bool | None = None
    w4a16_fp32_topk_weights: bool | None = None
    trellis_decode_table: str = "auto"
    w4a16_skip_empty_m_blocks: bool = True
    w4a16_small_m_occupancy: int = 1
    w4a16_a4_prefill_enabled: bool = False
    w4a16_a4_prefill_terms: int = 1
    w4a16_a4_prefill_warps: int = 8
    w4a16_a4_prefill_fused_sum: bool | None = None
    prequantized_input: bool = False
    reserve_sms: int = 0
    skip_zero_scatter: bool = False
    nrv2_rescale_scales: bool = False
    exl3_roofline: bool | None = None
    exl3_prefill_mode: str | None = None
    # TrellisMX: the largest m the small-M arm serves for this variant (0: the
    # grouped arm serves every m). Its buffers are part of the arena when it
    # does, bind carves them out of the caller's buffer, and the binding carries
    # the value to dispatch, which follows it instead of the bundle's default.
    smallm_tokens: int = 0
    frozen: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_tokens", max(int(self.max_tokens), 1))
        object.__setattr__(self, "num_topk", max(int(self.num_topk), 1))
        object.__setattr__(self, "device", torch.device(self.device))
        if (
            isinstance(self.reserve_sms, bool)
            or not isinstance(self.reserve_sms, int)
            or self.reserve_sms < 0
        ):
            raise ValueError("reserve_sms must be a non-negative integer")
        if not isinstance(self.decode_config, MoeDecodeConfig):
            raise TypeError("decode_config must be a concrete MoeDecodeConfig")
        if not isinstance(self.weight_plan, MoEWeightPreparationPlan):
            raise TypeError("weight_plan must be a MoEWeightPreparationPlan")
        quant_mode = _normalize_quant_mode_for_source(
            self.quant_mode,
            self.weight_plan.source_format,
        )
        if quant_mode not in self.weight_plan.quant_modes:
            raise ValueError(
                f"quant_mode={quant_mode!r} is absent from the weight plan"
            )
        object.__setattr__(self, "quant_mode", quant_mode)
        if type(self.swiglu_clamp_after_silu) is not bool:
            raise TypeError("swiglu_clamp_after_silu must be a boolean")
        if self.swiglu_clamp_after_silu and (
            quant_mode not in {"nvfp4", "w4a16"} or self.activation != "silu"
        ):
            raise ValueError(
                "post-SiLU clamping requires SiLU with A4 or A16 activations"
            )
        if self.core_token_counts is not None:
            object.__setattr__(
                self,
                "core_token_counts",
                tuple(max(int(count), 1) for count in self.core_token_counts),
            )
        if self.route_num_experts is not None:
            object.__setattr__(
                self,
                "route_num_experts",
                max(int(self.route_num_experts), 0),
            )
        limit, alpha, beta = _normalize_swiglu_params(
            self.activation,
            self.swiglu_limit,
            self.swiglu_alpha,
            self.swiglu_beta,
        )
        relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
            self.activation,
            self.relu2_clamp_scale,
        )
        object.__setattr__(self, "swiglu_limit", limit)
        object.__setattr__(self, "swiglu_alpha", alpha)
        object.__setattr__(self, "swiglu_beta", beta)
        object.__setattr__(self, "relu2_clamp_scale", relu2_clamp_scale)
        object.__setattr__(
            self, "collect_activation_amax", bool(self.collect_activation_amax)
        )
        if self.deterministic_output is not None:
            object.__setattr__(
                self, "deterministic_output", bool(self.deterministic_output)
            )
        if self.w4a16_block_size_m is not None:
            block_size_m = int(self.w4a16_block_size_m)
            if block_size_m not in (8, 16, 32, 48, 64):
                raise ValueError("w4a16_block_size_m must be one of 8, 16, 32, 48, 64")
            object.__setattr__(self, "w4a16_block_size_m", block_size_m)
        object.__setattr__(self, "w4a16_fast_math", bool(self.w4a16_fast_math))
        if self.trellis_decode_table not in {"auto", "compact", "full"}:
            raise ValueError("trellis decode table must be auto, compact, or full")
        if self.w4a16_prefill_fused_sum is None:
            from b12x.moe._shared.kernels.w4a16.host import prefill_fused_sum_enabled

            object.__setattr__(
                self, "w4a16_prefill_fused_sum", prefill_fused_sum_enabled()
            )
        else:
            object.__setattr__(
                self, "w4a16_prefill_fused_sum", bool(self.w4a16_prefill_fused_sum)
            )
        if self.w4a16_fp32_topk_weights is None:
            from b12x.moe._shared.kernels.w4a16.kernel.config import _FP32_TOPK_WEIGHTS

            object.__setattr__(
                self, "w4a16_fp32_topk_weights", bool(_FP32_TOPK_WEIGHTS)
            )
        else:
            object.__setattr__(
                self, "w4a16_fp32_topk_weights", bool(self.w4a16_fp32_topk_weights)
            )
        if self.w4a16_a4_prefill_fused_sum is None:
            from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
                a4_prefill_fused_sum_enabled,
            )

            object.__setattr__(
                self,
                "w4a16_a4_prefill_fused_sum",
                a4_prefill_fused_sum_enabled(),
            )
        else:
            object.__setattr__(
                self,
                "w4a16_a4_prefill_fused_sum",
                bool(self.w4a16_a4_prefill_fused_sum),
            )
        if self.exl3_roofline is None:
            from b12x.moe._shared.kernels.exl3_roofline_launch import (
                exl3_roofline_enabled,
            )

            object.__setattr__(self, "exl3_roofline", exl3_roofline_enabled())
        else:
            object.__setattr__(self, "exl3_roofline", bool(self.exl3_roofline))
        if self.exl3_prefill_mode is None:
            from b12x.moe._shared.kernels.exl3_roofline_launch import (
                exl3_roofline_prefill_mode,
            )

            object.__setattr__(self, "exl3_prefill_mode", exl3_roofline_prefill_mode())
        else:
            mode = str(self.exl3_prefill_mode).strip().lower()
            if mode not in ("w2a16", "mxfp8"):
                raise ValueError(
                    f"exl3_prefill_mode must be 'w2a16' or 'mxfp8', got {mode!r}"
                )
            object.__setattr__(self, "exl3_prefill_mode", mode)
        object.__setattr__(self, "frozen", bool(self.frozen))

    @property
    def weight_E(self) -> int:
        return self.weight_plan.num_experts

    @property
    def k(self) -> int:
        return self.weight_plan.hidden_size

    @property
    def n(self) -> int:
        return self.weight_plan.intermediate_size

    @property
    def dtype(self) -> torch.dtype:
        try:
            return {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
            }[self.weight_plan.io_dtype]
        except KeyError as exc:
            raise TypeError(
                f"unsupported MoE plan dtype {self.weight_plan.io_dtype!r}"
            ) from exc

    @property
    def activation(self) -> str:
        return self.weight_plan.activation

    @property
    def source_format(self) -> str:
        return self.weight_plan.source_format

    @property
    def w13_layout(self) -> str:
        return self.weight_plan.w13_layout

    @property
    def w4a16_weight_layout(self) -> str | None:
        return self.weight_plan.w4a16_weight_layout

    @property
    def w4a16_scale_format(self) -> str | None:
        return self.weight_plan.w4a16_scale_format


@dataclass(frozen=True)
class TPMoEScratchPlan:
    caps: TPMoEScratchCaps
    layout: TPMoEArenaLayout
    launch_plan: TPMoEPlan
    _core_workspace_plan: _TPCoreWorkspacePlan
    _scratch_specs: tuple[ScratchBufferSpec, ...]
    _prewarmed_fused_launches: tuple[tuple[int, object], ...] = field(
        default=(), repr=False
    )
    _prewarmed_topk_sum_launches: tuple[tuple[torch.dtype, bool, object], ...] = field(
        default=(), repr=False
    )
    _mixed_trellis_launches: tuple[tuple[torch.dtype, bool, bool, object], ...] = field(
        default=(), repr=False
    )
    _exl3_roofline_launches: object | None = field(default=None, repr=False)
    _prewarmed_route_pack_launches: object | None = field(default=None, repr=False)

    @property
    def full_rotation(self) -> bool:
        """Whether this plan owns the EXL3 full-rotation execution path."""
        return self._core_workspace_plan.full_rotation

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)

    def bind(
        self,
        *,
        scratch: torch.Tensor | Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
        a: torch.Tensor,
        experts: B12XFP4ExpertWeights,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        output: torch.Tensor | None = None,
        input_scales_static: bool = False,
        fast_math: bool | None = None,
        unit_scale_contract: bool = False,
        activation_amax: torch.Tensor | None = None,
        layer_idx: int | None = None,
        route_expert_map: torch.Tensor | None = None,
        output_expert_map: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        scales_expanded: bool = False,
        skip_w1_csf_decode: bool = False,
        a4_prefill: bool | None = None,
        skip_zero_scatter: bool | None = None,
        pre_phase2_event: torch.cuda.Event | None = None,
        pre_phase2_stream: int = 0,
        precomputed_cta_counts: bool = False,
        _w4a16_launches: object | None = None,
    ) -> "TPMoEFP4Binding":
        """Bind live tensors to this scratch plan.

        ``scales_expanded`` states that ``expand_scales(experts)`` ran on this
        call's stream (or one it waits for) after the last other use of the
        shared NVFP4-CSF scratch; the call then skips its own expansion.

        ``a4_prefill=True`` selects prepared NVFP4 activation launches.
        False and None keep W4A16 regardless of token count. Unsupported
        calls and uncalibrated weights remain W4A16.
        """
        if not isinstance(experts, B12XFP4ExpertWeights):
            raise TypeError("experts must come from prepare_b12x_fp4_moe_weights")
        weight_plan = experts.plan
        if weight_plan != self.caps.weight_plan:
            raise ValueError(
                "experts do not match the plan used to size TP MoE scratch"
            )
        if int(a.shape[0]) > int(self.caps.max_tokens):
            raise ValueError(
                f"input tokens {int(a.shape[0])} exceed TP MoE scratch capacity "
                f"{int(self.caps.max_tokens)}"
            )
        if int(a.shape[1]) != int(self.caps.k):
            raise ValueError(
                f"input hidden size {int(a.shape[1])} does not match TP MoE "
                f"scratch K={int(self.caps.k)}"
            )
        if int(topk_ids.shape[1]) != int(self.caps.num_topk):
            raise ValueError(
                f"top-k {int(topk_ids.shape[1])} does not match TP MoE scratch "
                f"top-k={int(self.caps.num_topk)}"
            )
        prepared_rec = getattr(experts.representation, "value", None)
        if (
            isinstance(prepared_rec, _PreparedW4A8TrellisWeights)
            and prepared_rec.p8 is None
        ):
            _require_unpacked_trellismx_fallback(prepared_rec)
        if a_scales is not None:
            if not self.caps.prequantized_input:
                raise ValueError(
                    "a_scales requires a prequantized_input TP MoE scratch plan"
                )
            a_strided_ok = (
                a.ndim == 2
                and a.stride(1) == 1
                and a.stride(0) >= int(a.shape[1])
                and a.stride(0) % 16 == 0
            )
            if (
                a.dtype != torch.float8_e4m3fn
                or not (a.is_contiguous() or a_strided_ok)
                or a.data_ptr() % 16
            ):
                raise ValueError(
                    "prequantized MoE input a must be 16B-aligned float8_e4m3fn "
                    "with stride(1) == 1, stride(0) >= K, and stride(0) % 16 == 0"
                )
            if not a.is_contiguous():
                from ._preparation import _plan_uses_split_materialized_dynamic

                if not _plan_uses_split_materialized_dynamic(
                    self.launch_plan, self.caps
                ):
                    raise ValueError(
                        "strided prequantized MoE input a is only supported by the "
                        "split-materialized dynamic W4A8 path"
                    )
            scales_strided_ok = (
                a_scales.ndim in (2, 3)
                and a_scales.stride(-1) == 1
                and a_scales.stride(-2) >= int(a.shape[1]) // 32
                and a_scales.stride(-2) % 4 == 0
                and (a_scales.ndim == 2 or int(a_scales.shape[0]) == 1)
            )
            if (
                a_scales.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or a_scales.device != a.device
                or not (a_scales.is_contiguous() or scales_strided_ok)
                or a_scales.data_ptr() % 4
                or (a_scales.is_contiguous() and a_scales.data_ptr() % 16)
                or tuple(a_scales.shape)
                not in (
                    (int(a.shape[0]), int(a.shape[1]) // 32),
                    (1, int(a.shape[0]), int(a.shape[1]) // 32),
                )
            ):
                raise ValueError(
                    "prequantized MoE a_scales must be contiguous 16B-aligned or "
                    "strided 4B-aligned [M, K//32] UE8M0"
                )
            if not a_scales.is_contiguous():
                from ._preparation import _plan_uses_split_materialized_dynamic

                if not _plan_uses_split_materialized_dynamic(
                    self.launch_plan, self.caps
                ):
                    raise ValueError(
                        "strided prequantized MoE a_scales is only supported by the "
                        "split-materialized dynamic W4A8 path"
                    )
        elif self.caps.prequantized_input:
            raise ValueError("prequantized_input TP MoE scratch plan requires a_scales")
        scratch_storage = scratch_tensor(scratch, self._scratch_specs, owner="TP MoE")
        # The TrellisMX small-M arm's buffers are the caller's too: carve this
        # binding's views out of the region the layout reserved for them. Each
        # binding gets its own views, so two bindings of one plan never write
        # each other's storage, and bind allocates nothing.
        smallm_scratch = None
        smallm_tokens = int(self.caps.smallm_tokens)
        if self.layout.smallm_layout is not None:
            from b12x.moe._shared.kernels.trellismx_smallm import (
                carve_smallm_scratch,
            )

            smallm_scratch = carve_smallm_scratch(
                scratch_storage,
                self.layout.smallm_layout,
                offset_bytes=self.layout.smallm_workspace_offset,
            )
        # Eager vLLM bind: MAP caller-owned scratch into per-spec kernel-arg views
        # and build the binding directly. NEVER construct a workspace/arena object
        # (no _materialize_core_arena / _TPCoreArena) and never init/allocate -- the
        # kernel prologue zeros counters/queues, weight_expert_ids is write-first,
        # and the launch wrapper re-zeros the barrier scalars in-place
        # (volatile_launch_state=True on the reconstructed workspaces below). This
        # keeps bind allocation-free / CUDA-graph-capturable, matching the
        # compressed-MLA views-container discipline.
        tensors = _map_core_workspace_views(
            self._core_workspace_plan,
            scratch_storage,
            offset_bytes=self.layout.route_workspace_nbytes,
            capacity_nbytes=self.layout.core_workspace_nbytes,
            do_init=False,
        )
        if self._core_workspace_plan.projection_mixed_trellis:
            return _bind_projection_mixed_trellis_from_views(
                scratch_plan=self,
                tensors=tensors,
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                input_scales_static=input_scales_static,
                fast_math=fast_math,
                activation_amax=activation_amax,
                layer_idx=layer_idx,
                route_expert_map=route_expert_map,
                output_expert_map=output_expert_map,
            )
        if self._core_workspace_plan.exl3_roofline:
            return _bind_exl3_roofline_from_views(
                scratch_plan=self,
                tensors=tensors,
                a=a,
                experts=experts,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output=output,
                input_scales_static=input_scales_static,
                fast_math=fast_math,
                activation_amax=activation_amax,
                layer_idx=layer_idx,
                route_expert_map=route_expert_map,
                output_expert_map=output_expert_map,
            )
        if fast_math is None and self.caps.quant_mode == "w4a16":
            fast_math = self.caps.w4a16_fast_math
        # Full-rotation Trellis materialization owns its resolved native
        # launchers.  Do not ask a module cache to rediscover them at bind/run
        # time: cache eviction is allowed after trial cleanup while this
        # prepared plan remains leased.  Route-id width and mapped routing
        # are ABI inputs. Prefer exact decode carriers and use the retained
        # prefill capacity for other live row counts.
        fused_launch = None
        topk_sum_launch = None
        route_pack_launches = None
        a4_prefill_launches = None
        if (
            self.caps.quant_mode == "w4a16"
            and not self._core_workspace_plan.full_rotation
            and _w4a16_launches is not None
        ):
            select = getattr(_w4a16_launches, "select", None)
            if select is None:
                raise TypeError("prepared W4A16 launch owner has no selector")
            fused_launch, topk_sum_launch, route_pack_launches = select(
                tokens=int(a.shape[0]),
                route_ids_dtype=topk_ids.dtype,
                has_route_map=route_expert_map is not None,
                activation_amax=activation_amax,
            )
            if experts.a4_prefill_scales:
                a4_prefill_launches = _w4a16_launches.select_a4(
                    tokens=int(a.shape[0]),
                    route_ids_dtype=topk_ids.dtype,
                    has_route_map=(
                        route_expert_map is not None or output_expert_map is not None
                    ),
                    activation_amax=activation_amax,
                    apply_router_weight_on_input=self.caps.apply_router_weight_on_input,
                    cache13_bytes=tensors["intermediate_cache13"].numel()
                    * tensors["intermediate_cache13"].element_size(),
                    cache2_bytes=tensors["intermediate_cache2"].numel()
                    * tensors["intermediate_cache2"].element_size(),
                    force=a4_prefill,
                    scales_expanded=scales_expanded,
                )
        elif (
            self.caps.quant_mode == "w4a16" and self._core_workspace_plan.full_rotation
        ):
            route_pack_launches = self._prewarmed_route_pack_launches
            tokens = int(a.shape[0])
            prepared = experts.representation_for("w4a16")
            broadcast_suh = prepared.gate_suh.numel() == self.caps.k
            broadcast_svh = prepared.down_svh.numel() == self.caps.k
            capacity = min(
                (
                    count
                    for count, _ in self._prewarmed_fused_launches
                    if count >= tokens
                ),
                default=None,
            )
            fused_launch = next(
                (
                    launch
                    for count, launch in self._prewarmed_fused_launches
                    if count == capacity and launch.broadcast_suh == broadcast_suh
                ),
                None,
            )
            expected_sum_output_dtype = (
                _w4a16_element_dtype(output.dtype)
                if output is not None
                and output.dtype == a.dtype
                and output.dtype == self._core_workspace_plan.dtype
                else "fp32"
            )
            topk_sum_launch = next(
                (
                    launch
                    for ids_dtype, mapped, launch in self._prewarmed_topk_sum_launches
                    if ids_dtype == topk_ids.dtype
                    and mapped
                    == (output_expert_map is not None or route_expert_map is not None)
                    and launch.broadcast_svh == broadcast_svh
                    and (getattr(launch, "output_dtype", None) or "fp32")
                    == expected_sum_output_dtype
                ),
                None,
            )
            if fused_launch is None:
                raise RuntimeError(
                    f"W4A16 token count {tokens} exceeds the retained launch capacity"
                )
            if topk_sum_launch is None:
                raise RuntimeError(
                    "W4A16 route-id/map specialization was not materialized"
                )
        binding = _build_tp_moe_fp4_binding_from_views(
            plan=self._core_workspace_plan,
            execution_plan=self.launch_plan,
            tensors=tensors,
            a=a,
            a_scales=a_scales,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=self.caps.apply_router_weight_on_input,
            output=output,
            input_scales_static=input_scales_static,
            fast_math=fast_math,
            quant_mode=self.caps.quant_mode,
            decode_config=self.caps.decode_config,
            unit_scale_contract=unit_scale_contract,
            swiglu_limit=self.caps.swiglu_limit,
            swiglu_clamp_after_silu=self.caps.swiglu_clamp_after_silu,
            swiglu_alpha=self.caps.swiglu_alpha,
            swiglu_beta=self.caps.swiglu_beta,
            relu2_clamp_scale=self.caps.relu2_clamp_scale,
            activation_amax=activation_amax,
            layer_idx=layer_idx,
            route_expert_map=route_expert_map,
            output_expert_map=output_expert_map,
            fused_launch=fused_launch,
            topk_sum_launch=topk_sum_launch,
            route_pack_launches=route_pack_launches,
            a4_prefill_launches=a4_prefill_launches,
            precomputed_cta_counts=bool(precomputed_cta_counts),
        )
        # The binding carries the caps' declaration either way: a raw scratch
        # plan declares ``smallm_tokens=0`` by default (the grouped arm serves
        # every m), and dispatch must follow that declaration rather than
        # re-resolve the bundle's default. When the caps do reserve the arm, the
        # arm's plan is built here for the same geometry the arena was sized
        # for, so a binding of a raw scratch plan launches it exactly as one of
        # a prepared plan does.
        smallm_plan = None
        if smallm_scratch is not None:
            smallm_plan = _trellismx_smallm_plan(
                experts, top_k=int(self.caps.num_topk), max_tokens=smallm_tokens
            )
        resolved_skip_zero_scatter = (
            bool(self.caps.skip_zero_scatter)
            if skip_zero_scatter is None
            else bool(skip_zero_scatter)
        )
        bound = replace(
            binding,
            scales_expanded=bool(scales_expanded),
            skip_w1_csf_decode=bool(skip_w1_csf_decode),
            skip_zero_scatter=resolved_skip_zero_scatter,
            pre_phase2_event=pre_phase2_event,
            pre_phase2_stream=int(pre_phase2_stream),
            trellismx_smallm_tokens=smallm_tokens,
            trellismx_smallm_plan=smallm_plan,
            trellismx_smallm_scratch=smallm_scratch,
        )
        if (
            bound.skip_w1_csf_decode
            and not bound.scales_expanded
            and experts.nvfp4_csf is not None
            and self.launch_plan is not None
            and not self.launch_plan.decode_config.csf_inline_scales
            and not _binding_uses_asym_csf_phase2(bound)
        ):
            required_p2 = (
                experts.nvfp4_csf.plane2_programs
                if bound.route_expert_map is None
                else experts.nvfp4_csf.mapped_plane2_programs
            )
            if required_p2 is None:
                raise ValueError(
                    "skip_w1_csf_decode=True requires inline CSF, asymmetric Phase-2 CSF, "
                    "or prepared plane2_programs"
                )
        return bound


@dataclass(frozen=True, kw_only=True)
class TPMoEFP4Binding:
    output_layout: str = "token"
    a: torch.Tensor
    experts: B12XFP4ExpertWeights
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    implementation: str
    state_E: int
    weight_E: int
    max_rows: int
    k: int
    n: int
    num_topk: int
    device: torch.device
    dtype: torch.dtype
    execution_plan: TPMoEPlan | None = None
    apply_router_weight_on_input: bool = False
    output: torch.Tensor | None = None
    output_cast_target: torch.Tensor | None = None
    input_scales_static: bool = False
    compact_launches: object | None = None
    nvfp4_decode_tc_launches: object | None = None
    weight_views_cache: dict | None = None
    fast_math: bool | None = None
    quant_mode: str | None = None
    decode_config: MoeDecodeConfig | None = None
    plan: object = None
    deterministic_output: bool = False
    unit_scale_contract: bool = False
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    relu2_clamp_scale: float | None = None
    activation_amax: torch.Tensor | None = None
    layer_idx: int | None = None
    row_counts: torch.Tensor | None = None
    token_map: torch.Tensor | None = None
    token_weights: torch.Tensor | None = None
    packed_input: torch.Tensor | None = None
    packed_input_scale: torch.Tensor | None = None
    barrier_count: torch.Tensor | None = None
    barrier_epoch: torch.Tensor | None = None
    packed_a_view: object = None
    sfa_ptr: object = None
    packed_a_flat: torch.Tensor | None = None
    scale_flat: torch.Tensor | None = None
    packed_a_storage_ptr: object = None
    routed_rows_capacity: int | None = None
    active_expert_count: torch.Tensor | None = None
    weight_expert_ids: torch.Tensor | None = None
    global_to_local_expert: torch.Tensor | None = None
    compact_topk_ids: torch.Tensor | None = None
    micro_intermediate: torch.Tensor | None = None
    physical_tiles_capacity: int | None = None
    task_capacity: int | None = None
    expert_write_rows: torch.Tensor | None = None
    expert_tile_base: torch.Tensor | None = None
    input_gs: torch.Tensor | None = None
    down_input_scale: torch.Tensor | None = None
    pair_head: torch.Tensor | None = None
    producers_done_count: torch.Tensor | None = None
    all_work_published: torch.Tensor | None = None
    task_head: torch.Tensor | None = None
    task_tail: torch.Tensor | None = None
    task_ready: torch.Tensor | None = None
    task_expert: torch.Tensor | None = None
    task_m_tile: torch.Tensor | None = None
    task_slice_begin: torch.Tensor | None = None
    task_slice_count: torch.Tensor | None = None
    task_valid_rows: torch.Tensor | None = None
    tile_write_count: torch.Tensor | None = None
    route_output: torch.Tensor | None = None
    materialized_intermediate: torch.Tensor | None = None
    intermediate_cache13: torch.Tensor | None = None
    intermediate_cache2: torch.Tensor | None = None
    prefill_sum_accum: torch.Tensor | None = None
    fc1_c_tmp: torch.Tensor | None = None
    fc2_c_tmp: torch.Tensor | None = None
    packed_route_indices: torch.Tensor | None = None
    block_expert_ids: torch.Tensor | None = None
    packed_route_count: torch.Tensor | None = None
    expert_offsets: torch.Tensor | None = None
    expert_counts: torch.Tensor | None = None
    rotation_a_gate: torch.Tensor | None = None
    rotation_a_up: torch.Tensor | None = None
    kernel_workspace: torch.Tensor | None = None
    prequant_a_values: torch.Tensor | None = None
    prequant_a_scales: torch.Tensor | None = None
    prequant_a4_x_q: torch.Tensor | None = None
    prequant_a4_x_sf: torch.Tensor | None = None
    # Preserve the route geometry selected by the caller-owned scratch plan.
    # Re-running the live-batch heuristic here can select a smaller block than
    # the arena was sized for (for example, planned 64 versus live 48).
    route_block_size_m: int | None = None
    route_expert_map: torch.Tensor | None = None
    output_expert_map: torch.Tensor | None = None
    fused_launch: object | None = None
    topk_sum_launch: object | None = None
    route_pack_launches: object | None = None
    a4_prefill_launches: object | None = None
    # The caller expanded every expert's NVFP4-CSF scales with expand_scales().
    scales_expanded: bool = False
    # Half-B reuse under asymmetric Phase-2 CSF: skip plane-1 w1_blockscale decode.
    skip_w1_csf_decode: bool = False
    a_scales: torch.Tensor | None = None
    csf_route_pack: bool = False
    csf_inline_scales_validated: bool = False
    mixed_trellis_binding: object | None = None
    mixed_trellis_buffers: object | None = None
    exl3_roofline_launches: object | None = None
    exl3_roofline_buffers: object | None = None
    compiler_scratch: torch.Tensor | None = None
    compiler_a4_prefill: bool | None = None
    share_csf_sfb: bool = False
    skip_zero_scatter: bool = False
    pre_phase2_event: torch.cuda.Event | None = None
    pre_phase2_stream: int = 0
    precomputed_cta_counts: bool = False
    router_logits: torch.Tensor | None = None
    selected_logits: torch.Tensor | None = None
    correction_bias: torch.Tensor | None = None
    image_correction_bias: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    num_valid_tokens: torch.Tensor | None = None
    route_state: object | None = None
    # TrellisMX P8: the caller-owned arena the runtime carves its buffers from
    # and the launch configuration its prepared plan selected (``compiler_scratch``
    # carries the arena). Both are None for every other implementation.
    p8_launch: object | None = None
    p8_reserve_sms: int = 0
    # TrellisMX: the largest m the small-M arm serves, as the plan that made
    # this binding declared it (0: the grouped arm serves every m). A prepared
    # plan stamps the value it compiled; a raw scratch plan stamps its caps'
    # ``smallm_tokens``. Only a hand-constructed binding is None, and its
    # dispatch resolves the bundle's default.
    trellismx_smallm_tokens: int | None = None
    # TrellisMX: the arm's plan and compiled programs, built by preparation for
    # this plan's token count, and the arm's buffers carved from the caller's
    # scratch for this binding. Dispatch launches them and allocates nothing;
    # two bindings of one plan hold distinct buffers.
    trellismx_smallm_plan: object | None = None
    trellismx_smallm_scratch: object | None = None

    def run(
        self,
        *,
        pre_phase2_event: torch.cuda.Event | None = None,
    ) -> torch.Tensor:
        from .api import run

        return run(binding=self, pre_phase2_event=pre_phase2_event)


@dataclass(frozen=True, kw_only=True)
class TPMoERouteBinding:
    hidden_states: torch.Tensor
    top_k: int
    scratch: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool | None = None
    gate_weight: torch.Tensor | None = None
    gate_bias: torch.Tensor | None = None
    router_logits: torch.Tensor | None = None
    renormalize: bool = True
    score_func: str = "softmax"
    correction_bias: torch.Tensor | None = None
    image_correction_bias: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    num_valid_tokens: torch.Tensor | None = None
    routed_scaling_factor: float = 1.0
    plan: object | None = None

    def run(self) -> B12XTopKRouting:
        return b12x_route_experts_fast(binding=self)


@dataclass(frozen=True, kw_only=True)
class TPMoESparseFP4Binding:
    hidden_states: torch.Tensor
    experts: B12XFP4ExpertWeights
    scratch: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool
    routing: B12XTopKRouting | None = None
    top_k: int | None = None
    gate_weight: torch.Tensor | None = None
    gate_bias: torch.Tensor | None = None
    router_logits: torch.Tensor | None = None
    renormalize_topk: bool = True
    score_func: str = "softmax"
    correction_bias: torch.Tensor | None = None
    image_correction_bias: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    num_valid_tokens: torch.Tensor | None = None
    routed_scaling_factor: float = 1.0
    output: torch.Tensor | None = None
    return_routing: bool = False
    input_scales_static: bool = False
    fast_math: bool | None = None
    quant_mode: str | None = None
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    relu2_clamp_scale: float | None = None
    activation_amax: torch.Tensor | None = None
    layer_idx: int | None = None
    plan: object | None = None
    decode_config: MoeDecodeConfig | None = None

    def run(self) -> torch.Tensor | tuple[torch.Tensor, B12XTopKRouting]:
        return b12x_sparse_moe_fp4(binding=self)


@dataclass(frozen=True, kw_only=True)
class _TPMoEWorkspacePolicy:
    can_chunk: bool


@dataclass
class _WeightViews:
    """Cached weight views for the concatenated expert-weight layout."""

    w13: torch.Tensor  # [2*n, k//2, E] uint8 (permuted view, no copy)
    down: torch.Tensor  # [k, n//2, E] uint8 (permuted view, no copy)
    w13_sf: torch.Tensor  # 6D MMA view for concatenated w13 scale factors
    down_sf: torch.Tensor  # [E, down_sf_rows, sf_cols] uint8 (view)
    w1_alpha: torch.Tensor  # [E] or [2*E] float32 kernel-order gains
    w2_alpha: torch.Tensor  # [E] float32 contiguous tensor
    w1_storage: torch.Tensor  # original [E, w1_n, k//2] tensor for direct micro
    w1_scale_storage: torch.Tensor
    w2_storage: torch.Tensor  # original [E, k, n//2] tensor for direct micro
    w2_scale_storage: torch.Tensor
    # Pre-computed fp4 views and CuTe pointers
    w13_fp4: object = None
    down_fp4: object = None
    sfb_w13_ptr: object = None
    sfb_down_ptr: object = None
    # w4a8 recipe operands (None unless prepared): plain UE8M0 K/32 grids and
    # E4M3 per-K/16 residuals from the NVFP4 scale decomposition.
    sfb_w13_mx: torch.Tensor | None = None
    sfb_down_mx: torch.Tensor | None = None
    w13_residual: torch.Tensor | None = None
    down_residual: torch.Tensor | None = None
    # Immutable unaligned gated FC1 halves use atom-aligned scale views.
    # Micro kernels and mutable scale scratch retain the concatenated layout.
    w13_up_sf: torch.Tensor | None = None
    w13_gate_sf: torch.Tensor | None = None
    dynamic_down_fp4: torch.Tensor | None = None
    dynamic_down_sf: torch.Tensor | None = None
    w1_prefill_global: torch.Tensor | None = None
    w2_prefill_global: torch.Tensor | None = None


@dataclass(frozen=True)
class _PackedInputBindingViews:
    packed_a_view: object
    sfa_ptr: object
    packed_a_flat: torch.Tensor
    scale_flat: torch.Tensor
    packed_a_storage_ptr: object


@dataclass(frozen=True)
class _ActivationKernelSpec:
    activation: str
    is_gated: bool
    micro_kernel_cls: type
    dynamic_kernel_cls: type
    default_w13_layout: str = "w13"

    def w1_rows(self, n: int) -> int:
        return (2 if self.is_gated else 1) * n

    def make_micro_kernel(
        self,
        *,
        swiglu_limit=None,
        swiglu_clamp_after_silu: bool = False,
        swiglu_alpha=None,
        swiglu_beta=None,
        relu2_clamp_scale=None,
        **kernel_kwargs,
    ):
        if self.is_gated:
            kernel_kwargs.update(
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
            )
        if self.activation == CLAMPED_RELU2:
            kernel_kwargs["relu2_clamp_scale"] = relu2_clamp_scale
        if swiglu_clamp_after_silu:
            kernel_kwargs["swiglu_clamp_after_silu"] = True
        return self.micro_kernel_cls(**kernel_kwargs)

    def make_dynamic_kernel(
        self,
        *,
        swiglu_limit=None,
        swiglu_clamp_after_silu: bool = False,
        swiglu_alpha=None,
        swiglu_beta=None,
        relu2_clamp_scale=None,
        **kernel_kwargs,
    ):
        if self.is_gated:
            kernel_kwargs.update(
                swiglu_limit=swiglu_limit,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
            )
        if self.activation == CLAMPED_RELU2:
            kernel_kwargs["relu2_clamp_scale"] = relu2_clamp_scale
        if swiglu_clamp_after_silu:
            kernel_kwargs["swiglu_clamp_after_silu"] = True
        return self.dynamic_kernel_cls(**kernel_kwargs)


_ACTIVATION_KERNEL_SPECS = {
    "silu": _ActivationKernelSpec(
        activation="silu",
        is_gated=True,
        micro_kernel_cls=MoEMicroKernelSilu,
        dynamic_kernel_cls=MoEDynamicKernelSilu,
    ),
    SITU: _ActivationKernelSpec(
        activation=SITU,
        is_gated=True,
        micro_kernel_cls=MoEMicroKernelSitu,
        dynamic_kernel_cls=MoEDynamicKernelSitu,
    ),
    GEGLU: _ActivationKernelSpec(
        activation=GEGLU,
        is_gated=True,
        micro_kernel_cls=MoEMicroKernelGeglu,
        dynamic_kernel_cls=MoEDynamicKernelGeglu,
    ),
    SWIGLUOAI_UNINTERLEAVE: _ActivationKernelSpec(
        activation=SWIGLUOAI_UNINTERLEAVE,
        is_gated=True,
        micro_kernel_cls=MoEMicroKernelSwiGLUOAI,
        dynamic_kernel_cls=MoEDynamicKernelSwiGLUOAI,
        default_w13_layout="w31",
    ),
    "relu2": _ActivationKernelSpec(
        activation="relu2",
        is_gated=False,
        micro_kernel_cls=MoEMicroKernelRelu2,
        dynamic_kernel_cls=MoEDynamicKernelRelu2,
    ),
    CLAMPED_RELU2: _ActivationKernelSpec(
        activation=CLAMPED_RELU2,
        is_gated=False,
        micro_kernel_cls=MoEMicroKernelClampedRelu2,
        dynamic_kernel_cls=MoEDynamicKernelClampedRelu2,
    ),
}


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value not in ("", "0", "false", "False")


def _dynamic_deterministic_output_enabled(
    *, quant_mode: str, device: torch.device
) -> bool:
    if torch.device(device).type != "cuda":
        return False
    if _normalize_quant_mode(quant_mode) == "w4a16":
        return False
    return _env_flag("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", default=False)


def _dynamic_work_source() -> str:
    """Select the compile-time dynamic-kernel work source.

    ``materialized_queue`` load-balances the fully published work domain and is
    the production default. ``persistent_grid`` provides arithmetic striding
    for controlled A/B measurements. ``ready_queue`` enables the experimental
    overlapped publisher.
    """

    source = (
        os.environ.get(_DYNAMIC_WORK_SOURCE_ENV, _DYNAMIC_WORK_SOURCE_DEFAULT)
        .strip()
        .lower()
    )
    aliases = {
        "grid": "persistent_grid",
        "queue": "materialized_queue",
        "streaming": "ready_queue",
    }
    source = aliases.get(source, source)
    if source not in _DYNAMIC_WORK_SOURCES:
        raise ValueError(
            f"unsupported {_DYNAMIC_WORK_SOURCE_ENV}={source!r}; "
            f"expected one of {sorted(_DYNAMIC_WORK_SOURCES)}"
        )
    return source


def default_moe_quant_mode() -> str:
    return "nvfp4"


_W4A8_QUANT_MODES = {"w4a8_mx", "w4a8_nvfp4"}
# W6A8 MX-FP6 (E2M3 weights x FP8 E4M3 activations on the mxf8f6f4 MMA) and
# W8A8 MXFP8 (E4M3 weights x E4M3 activations on the same m16n8k32 atom) are
# distinct recipe families: neither may satisfy _is_w4a8_quant_mode, whose
# predicates assume FP4 weight packing and the W4A8 repacked layouts.
_W6A8_QUANT_MODES = {"w6a8_mx"}
_W8A8_QUANT_MODES = {"w8a8_mx"}
# Both share the one-byte-per-element activation scratch and UE8M0 K/32 scale
# plane (the FP4 recipes pack two codes per byte and use E4M3 K/16 scales).
_MX_BYTE_CONTAINER_QUANT_MODES = _W6A8_QUANT_MODES | _W8A8_QUANT_MODES


def _is_w4a8_quant_mode(quant_mode: str) -> bool:
    return quant_mode in _W4A8_QUANT_MODES


def _dynamic_kernel_intermediate_size(n: int, quant_mode: str) -> int:
    """Return the intermediate extent consumed by the dynamic kernel.

    Prepared W4A8-MX weights use ceil-tiled N128 storage. The launch treats
    that zero-padded tail as part of the kernel extent, so every plan-time
    geometry and scratch calculation must use the same padded value.
    """

    n = int(n)
    if _normalize_quant_mode(quant_mode) == "w4a8_mx":
        return align_up(n, 128)
    return n


def _micro_scale_format_for_quant_mode(quant_mode: str) -> str:
    quant_mode = _normalize_quant_mode(quant_mode)
    return "e8m0_k32" if quant_mode == "w4a8_mx" else "e4m3_k16"


def _micro_e8m0_scale_layout_for_quant_mode(quant_mode: str) -> str:
    quant_mode = _normalize_quant_mode(quant_mode)
    return "logical" if quant_mode == "w4a8_mx" else "packed"


def _normalize_quant_mode_requested(quant_mode: str | None) -> str:
    """Lower-case a requested quant mode and reject unsupported recipes."""
    if quant_mode is None:
        return "nvfp4"
    normalized = str(quant_mode).lower()
    if (
        normalized
        not in {"nvfp4", "w4a16"} | _W4A8_QUANT_MODES | _MX_BYTE_CONTAINER_QUANT_MODES
    ):
        raise ValueError(f"unsupported quant_mode {quant_mode!r}")
    return normalized


def _normalize_quant_mode(quant_mode: str | None) -> str:
    return _normalize_quant_mode_requested(quant_mode)


def _normalize_fp4_source_format(source_format: str) -> str:
    if source_format.lower() == "mxfp4_native":
        raise ValueError(
            "source_format='mxfp4_native' has been removed; use "
            "source_format='fp4_e8m0_k32' for byte-preserved E8M0 K/32 "
            "scales, or add a real MXFP4 source contract"
        )
    try:
        return _FP4_SOURCE_FORMATS[source_format.lower()]
    except KeyError as exc:
        raise ValueError(
            "source_format must be one of "
            f"{sorted(_FP4_SOURCE_FORMATS)}, got {source_format!r}"
        ) from exc


def _normalize_quant_mode_for_source(
    quant_mode: str | None,
    source_format: str,
) -> str:
    source_format = _normalize_fp4_source_format(source_format)
    normalized = _normalize_quant_mode_requested(quant_mode)
    _validate_fp4_source_format_for_quant_mode(
        source_format=source_format,
        quant_mode=normalized,
    )
    return normalized


def _normalize_w4a16_scale_format(scale_format: str) -> str:
    try:
        return _W4A16_SCALE_FORMATS[scale_format.lower()]
    except KeyError as exc:
        raise ValueError(
            "scale_format must be one of 'e4m3_k16', 'e4m3_k32', or "
            "'e8m0_k32', "
            f"got {scale_format!r}"
        ) from exc


def _nrv2_group_size(scale_format: str) -> int:
    """G of an NRV1/NRV2 W2A16 scale format."""
    if scale_format in ("nrv2_r128", "nrv1_g128"):
        return 128
    return int(scale_format.removeprefix("nrv2_g"))


def _w4a16_scale_format_for_source(source_format: str) -> str:
    source_format = _normalize_fp4_source_format(source_format)
    if source_format == "nrv1":
        return "nrv1_g128"
    if source_format == "nrv2":
        return "nrv2_g128"
    if source_format in BLOCK_CODECS:
        return source_format
    if source_format in _TRELLIS_SOURCE_FORMATS:
        return "e4m3_k32"
    return "e8m0_k32" if source_format == "fp4_e8m0_k32" else "e4m3_k16"


def _w4a16_weight_layout_for_source(
    source_format: str,
    *,
    hidden_size: int,
    intermediate_size: int,
) -> str:
    """Return the default W4A16 layout selected by weight preparation."""
    source_format = _normalize_fp4_source_format(source_format)
    if source_format in (*BLOCK_CODECS, "nrv1", "nrv2"):
        return source_format
    if source_format in _TRELLIS_SOURCE_FORMATS:
        return "trellis_t256"
    if source_format == "fp4_e8m0_k32" and not mxfp4_mma_tiles_cover(
        hidden_size, intermediate_size
    ):
        return "modelopt"
    return "packed"


_W4A16_WEIGHT_LAYOUTS = {
    "packed",
    "modelopt",
    "trellis_t256",
    "iq2_xs",
    "iq2_xxs",
    "q8_0",
    "nrv1",
    "nrv2",
}


def _normalize_w4a16_weight_layout(weight_layout: str) -> str:
    layout = str(weight_layout).lower()
    if layout not in _W4A16_WEIGHT_LAYOUTS:
        raise ValueError(
            "weight_layout must be one of "
            f"{sorted(_W4A16_WEIGHT_LAYOUTS)}, got {weight_layout!r}"
        )
    return layout


def _normalize_swiglu_params(
    activation: str,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> tuple[float | None, float, float]:
    activation = normalize_moe_activation(activation)
    return (
        normalize_swiglu_limit_for_activation(activation, swiglu_limit),
        normalize_swiglu_alpha_for_activation(activation, swiglu_alpha),
        normalize_swiglu_beta_for_activation(activation, swiglu_beta),
    )


def _derive_trellis_codebook(
    source_format: str, trellis_codebook: str | None
) -> str | None:
    """Kernel decode codebook declared by the Trellis weight plan."""

    format_id = str(source_format or "").lower()
    if format_id == "trellismx":
        # The released sidecars decode with the procedural-NPK law; the LUT
        # table would silently produce wrong weights.
        if trellis_codebook not in (None, PROCEDURAL_NPK):
            raise ValueError(
                "source_format 'trellismx' requires trellis_codebook="
                f"{PROCEDURAL_NPK!r}; got {trellis_codebook!r}"
            )
        return PROCEDURAL_NPK
    if trellis_codebook == PROCEDURAL_NPK:
        raise ValueError(
            f"trellis_codebook={PROCEDURAL_NPK!r} requires source_format "
            f"'trellismx'; got {source_format!r}"
        )
    return trellis_codebook


def _fc_trellis_pair_kind(workspace) -> str | None:
    """Compile-time pair kind from the plan's declared rate summary.

    Compact P33/P43 descriptors serve {P33, P43}; PDYNAMIC mode tables
    serve {P33} and {P33, P24}.
    """

    kinds = workspace.trellis_pair_kinds
    if kinds:
        return "P33_P43" if "P43" in kinds else "PDYNAMIC"
    return None


def _validate_fp4_source_format_for_quant_mode(
    *, source_format: str, quant_mode: str
) -> None:
    """Validate a canonical checkpoint-format/numeric-recipe pair."""

    source_format = _normalize_fp4_source_format(source_format)
    quant_mode = _normalize_quant_mode_requested(quant_mode)
    # The packed MX-FP6 and raw MXFP8 sources are each exclusive to their own
    # recipe, and both are mutually exclusive with every FP4 pairing (including
    # w4a16, which keeps its FP4 trio).
    if source_format == "mxfp6_e2m3" or quant_mode == "w6a8_mx":
        if source_format == "mxfp6_e2m3" and quant_mode == "w6a8_mx":
            return
        raise ValueError(
            f"source_format={source_format!r} with quant_mode={quant_mode!r} "
            "is unsupported; quant_mode='w6a8_mx' requires "
            "source_format='mxfp6_e2m3' and vice versa"
        )
    if source_format == "mxfp8_e8m0_k32" or quant_mode == "w8a8_mx":
        if source_format == "mxfp8_e8m0_k32" and quant_mode == "w8a8_mx":
            return
        raise ValueError(
            f"source_format={source_format!r} with quant_mode={quant_mode!r} "
            "is unsupported; quant_mode='w8a8_mx' requires "
            "source_format='mxfp8_e8m0_k32' and vice versa"
        )
    if quant_mode == "w4a16":
        return
    if source_format == "modelopt_nvfp4" or (
        source_format == "nrv2" and quant_mode == "nvfp4"
    ):
        return
    if source_format == "fp4_e8m0_k32" and quant_mode == "w4a8_mx":
        return
    if source_format in _TRELLIS_SOURCE_FORMATS and quant_mode == "w4a8_mx":
        return
    raise ValueError(
        f"source_format={source_format!r} with quant_mode={quant_mode!r} is "
        "unsupported; use quant_mode='w4a16' for non-NVFP4 sources, "
        "quant_mode='w4a8_mx' for source_format='fp4_e8m0_k32', or "
        "source_format='modelopt_nvfp4' for NVFP4/W4A8-NVFP4 kernels"
    )


def _get_activation_kernel_spec(
    activation: str,
    *,
    quant_mode: str = "nvfp4",
) -> _ActivationKernelSpec:
    if _normalize_quant_mode(quant_mode) == "w4a16":
        raise ValueError(
            "W4A16 dispatch uses b12x.moe._shared.kernels.w4a16.kernel directly"
        )
    if (
        _is_w4a8_quant_mode(_normalize_quant_mode(quant_mode))
        and activation == SWIGLUOAI_UNINTERLEAVE
    ):
        raise NotImplementedError(
            "activation='swigluoai_uninterleave' is not supported for W4A8 MoE"
        )
    try:
        return _ACTIVATION_KERNEL_SPECS[normalize_moe_activation(activation)]
    except KeyError as exc:
        raise ValueError(f"unsupported activation {activation!r}") from exc


def _activation_w1_rows(activation: str, n: int) -> int:
    return moe_activation_w1_rows(activation, n)


# Override for the dynamic-kernel MMA tile (tile_m, tile_n). Set via the env
# B12X_DYNAMIC_TILE_MN="64x128" or programmatically (tp_moe._DYNAMIC_TILE_MN_OVERRIDE).
# Used to specialize/benchmark dynamic across the tile set it should cover.
_DYNAMIC_TILE_MN_OVERRIDE: Tuple[int, int] | None = None


def _dynamic_tile_mn_override() -> Tuple[int, int] | None:
    env = os.environ.get("B12X_DYNAMIC_TILE_MN")
    if env:
        m, n = (int(x) for x in env.split("x"))
        return (m, n)
    return _DYNAMIC_TILE_MN_OVERRIDE


def _dynamic_tile_n(quant_mode: str = "nvfp4") -> int:
    _normalize_quant_mode(quant_mode)
    ovr = _dynamic_tile_mn_override()
    return ovr[1] if ovr is not None else _LEVEL_TILE_N


def _dynamic_tile_m(quant_mode: str = "nvfp4") -> int:
    _normalize_quant_mode(quant_mode)
    ovr = _dynamic_tile_mn_override()
    return ovr[0] if ovr is not None else _LEVEL_TILE_M


def _nvfp4_uses_separate_w13_halves(
    quant_mode: str,
    activation: str,
    n: int,
    *,
    csf_inline_scales: bool = False,
) -> bool:
    """Whether dynamic NVFP4 uses independently aligned w13 gate/up halves."""
    del csf_inline_scales
    quant_mode = _normalize_quant_mode(quant_mode)
    return bool(
        quant_mode == "nvfp4"
        and _get_activation_kernel_spec(activation, quant_mode=quant_mode).is_gated
        and int(n) % 32 == 16
    )


def _select_dynamic_tile_mn(
    routed_rows: int,
    n: int,
    quant_mode: str = "nvfp4",
    *,
    num_experts: int,
    activation: str = "silu",
    compute_capability: tuple[int, int] | None = None,
    planned_tile_m: int | None = None,
    separate_w13_halves: bool | None = None,
) -> Tuple[int, int]:
    """Tile planner for the dynamic kernel.

    Generally keyed on average routed rows per expert, with narrowly measured
    static-shape tactic entries for serving workloads whose route distribution
    is known.  The scratch plan and kernel build both call this with the same
    inputs, so they select the SAME tile -- a mismatch mis-sizes grouped
    task/scale scratch.

    tile_n is fixed at 128 (the verified column). A small tile_m cuts per-expert
    M-tile padding and dead rows in the grouped GEMM for small decode-band
    workloads; 128 amortizes best for large prefill. An explicit
    B12X_DYNAMIC_TILE_MN / programmatic override wins (for benchmarking).
    """
    quant_mode = _normalize_quant_mode(quant_mode)
    ovr = _dynamic_tile_mn_override()
    if ovr is not None:
        return ovr
    if planned_tile_m is not None:
        planned_tile_m = int(planned_tile_m)
        if planned_tile_m not in {16, 32, 64, 128}:
            raise ValueError("planned dynamic tile M must be one of 16, 32, 64, 128")
        if (
            quant_mode == "w6a8_mx"
            or (quant_mode == "w8a8_mx" and not is_gated_moe_activation(activation))
        ) and planned_tile_m != 128:
            raise ValueError(
                f"{quant_mode} ({activation}) supports only the M128 dynamic tile"
            )
        return planned_tile_m, _LEVEL_TILE_N
    routed_rows = max(1, int(routed_rows))
    num_experts = max(1, int(num_experts))
    if quant_mode in _MX_BYTE_CONTAINER_QUANT_MODES:
        # The MX byte-container dynamic kernels build only the (128, 128) MMA
        # tile (their ctor rejects everything else), so the M16-M64 ladder does
        # not exist for w6a8_mx or w8a8_mx.  Every planner/scratch/kernel
        # caller therefore selects the same fixed tile.
        return (_LEVEL_TILE_M, _LEVEL_TILE_N)
    if _is_w4a8_quant_mode(quant_mode):
        if compute_capability is None:
            compute_capability = _current_compute_capability()
        # DSV4-Flash TP2 speculative-verify band.  Like the CUTLASS tactic
        # selector, this is keyed only by the static workload shape and routed
        # row count; live expert counts still come from the device histogram.
        # M32 reduces repeated expert-weight streaming for the measured
        # 64--384-token band without adding a second routing/scheduling path.
        if (
            quant_mode == "w4a8_mx"
            and activation == "silu"
            and num_experts == 256
            and int(n) == 1024
            and 384 <= routed_rows <= 2304
        ):
            return (32, _LEVEL_TILE_N)
        # On SM121 (GB10, 48 SMs), keep the fused M32 specialization here for
        # E=256, I=1024 as the base tile for inline-CSF plans and large batches
        # above M=2048 (where M128 regressed vs M32). Non-CSF prefill through
        # M=2048 is promoted to split-materialized M128 in
        # _sm121_w4a8_mx_default_config (_tuning.py). Keep SM120 unchanged.
        if (
            compute_capability == (12, 1)
            and quant_mode == "w4a8_mx"
            and activation == "silu"
            and num_experts == 256
            and int(n) == 1024
            and 2304 < routed_rows <= 384 * num_experts
        ):
            return (32, _LEVEL_TILE_N)
        # W4A8 uses M16/M32 for sparse decode and the split M64 compute path
        # for dense prefill.  DSV4 TP2 graph-replay probes place M32->M64
        # between 34.5 and 36 routed rows/expert (M32 wins at 34.5; M64 wins
        # at 36).  Keep the conservative integer boundary at 36.  M128 remains
        # an explicit override or autotuned choice.
        if routed_rows >= 36 * num_experts:
            return (64, _LEVEL_TILE_N)
        if routed_rows > 16 * num_experts:
            return (32, _LEVEL_TILE_N)
        return (16, _LEVEL_TILE_N)
    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)
    activation = activation_spec.activation
    if activation in ("relu2", CLAMPED_RELU2):
        return (_LEVEL_TILE_M, _LEVEL_TILE_N)
    # Gated NVFP4 supports the full M16/M32/M64/M128 ladder.  DSV4 TP2/TP4
    # boundary probes put M16->M32 between 14 and 15 routed rows/expert, while
    # SM120 prefill measurements match W4A8's M32->M64 crossover at 36 rows/expert
    # (reducing expert-weight reads by ~2x on 512x320 M=2048 half-chunks).
    # On GB10 (SM121, 48 SMs), M128 halves block parallelism and regresses
    # high-expert-count prefill (E=512, I=640, T=8192: 28.49 ms/L at M128 vs
    # 12.41 ms/L at M64), so cap gated NVFP4 at M64.
    if compute_capability is None:
        compute_capability = _current_compute_capability()
    if routed_rows < 15 * num_experts:
        tile_m = 16
    elif routed_rows < 36 * num_experts:
        tile_m = 32
    elif routed_rows < 96 * num_experts or compute_capability == (12, 1):
        tile_m = 64
    else:
        tile_m = _LEVEL_TILE_M
    if (
        quant_mode == "nvfp4"
        and tile_m == 64
        and activation_spec.is_gated
        and not bool(separate_w13_halves)
        and int(n) % 128 != 0
        and int(n) % 32 == 0
    ):
        # Default swapped FC1 keeps M32 in the M64 band; M64 remains
        # selectable via explicit planned_tile_m or autotuning. Independently
        # aligned w13 halves (separate_w13_halves=True) disable swap_ab and
        # run M64 natively.
        tile_m = 32
    return (tile_m, _LEVEL_TILE_N)


def _w4a8_dynamic_dense_candidate(
    *,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    num_experts: int,
    k: int,
    n: int,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
) -> bool:
    """Whether the proven token-major materialized W4A8 regime can run.

    This is intentionally a structural predicate, separate from the feature
    env flags.  All dispatch, preparation, scratch validation, and kernel
    specialization sites use the same predicate so they cannot disagree about
    which representation the launch consumes.
    """

    return bool(
        _normalize_quant_mode(quant_mode) == "w4a8_mx"
        and activation in {"silu", SITU, CLAMPED_RELU2}
        and k % 256 == 0
        # Half-aligned ceil-tiled rp storage keeps the up/gate halves on
        # 128-row tile boundaries, so the per-tile pairing works for any
        # 32-aligned shard (352 = 2048/TP6, 192 = 3072/TP16).
        and n % 32 == 0
        and _select_dynamic_tile_mn(
            routed_rows,
            n,
            quant_mode,
            num_experts=num_experts,
            activation=activation,
            planned_tile_m=planned_tile_m,
        )
        in {(32, 128), (64, 128), (128, 128)}
        and _dynamic_work_source() != "ready_queue"
    )


def _w4a8_dynamic_decode_candidate(
    *,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    num_experts: int,
    n: int,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
) -> bool:
    """Whether prepared W4A8 should use its shared-input decode regime."""

    return bool(
        _normalize_quant_mode(quant_mode) == "w4a8_mx"
        and activation in {"silu", SITU, CLAMPED_RELU2}
        and 0 < routed_rows <= _W4A8_DECODE_MAX_ROUTED_ROWS
        and _select_dynamic_tile_mn(
            routed_rows,
            n,
            quant_mode,
            num_experts=num_experts,
            activation=activation,
            planned_tile_m=planned_tile_m,
        )
        == (16, 128)
        and _dynamic_work_source() != "ready_queue"
        and not deterministic_output
    )


def _w4a8_dynamic_direct_candidate(
    *,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    num_experts: int,
    n: int,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
) -> bool:
    """Whether tiny prepared W4A8 can bypass grouped route compaction."""

    return bool(
        activation == "silu"
        and routed_rows <= _DIRECT_ROUTING_MAX_ROUTED_ROWS
        and _w4a8_dynamic_decode_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=num_experts,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
    )


def _nvfp4_dynamic_direct_candidate(
    *,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    num_experts: int,
    n: int,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
) -> bool:
    """Whether tiny A4 execution can bypass grouped route compaction."""

    return bool(
        _normalize_quant_mode(quant_mode) == "nvfp4"
        and activation == "silu"
        and 0 < routed_rows <= _DIRECT_ROUTING_MAX_ROUTED_ROWS
        and _select_dynamic_tile_mn(
            routed_rows,
            n,
            quant_mode,
            num_experts=num_experts,
            activation=activation,
            planned_tile_m=planned_tile_m,
        )
        == (16, 128)
        and _dynamic_work_source() != "ready_queue"
        and not deterministic_output
    )


@triton.jit(do_not_specialize=["live_routes"])
def _dynamic_route_plan_kernel(
    topk_ids,
    row_counts,
    expert_tile_base,
    barrier_count,
    barrier_epoch,
    task_head,
    p2_task_head,
    live_routes,
    NUM_EXPERTS: tl.constexpr,
    TILE_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Initialize grouped routing and its resident-grid barrier in one CTA."""
    # Wait for the preceding kernel before zeroing workspace buffers because
    # graph memory planners may alias dead producer outputs (such as router
    # topk_logits) with row_counts or control scalars.
    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    tl.store(barrier_count, 0)
    tl.store(barrier_epoch, 0)
    tl.store(task_head, 0)
    tl.store(p2_task_head, 0)
    experts = tl.arange(0, BLOCK_E)
    expert_mask = experts < NUM_EXPERTS
    tl.store(row_counts + experts, 0, mask=expert_mask)
    tl.debug_barrier()

    offs = tl.arange(0, BLOCK_ROUTES)
    base = 0
    while base < live_routes:
        routes = base + offs
        in_range = routes < live_routes
        expert_ids = tl.load(
            topk_ids + routes,
            mask=in_range,
            other=-1,
        )
        valid = in_range & (expert_ids >= 0) & (expert_ids < NUM_EXPERTS)
        expert_ids = tl.where(valid, expert_ids, 0).to(tl.int32)
        tl.atomic_add(row_counts + expert_ids, 1, mask=valid, sem="relaxed")
        base += BLOCK_ROUTES
    tl.debug_barrier()

    counts = tl.load(row_counts + experts, mask=expert_mask, other=0)
    tiles = (counts + TILE_M - 1) // TILE_M
    tiles = tl.where(expert_mask, tiles, 0)
    inclusive = tl.cumsum(tiles, axis=0)
    tl.store(expert_tile_base + experts, inclusive - tiles, mask=expert_mask)
    tl.store(expert_tile_base + NUM_EXPERTS, tl.sum(tiles, axis=0))
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _prequant_route_init_zero_kernel(
    row_counts,
    expert_write_rows,
    barrier_count,
    barrier_epoch,
    task_head,
    p2_task_head,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    RESET_BARRIER: tl.constexpr,
):
    """Zero routing counters in a single CTA before multi-CTA histogramming."""
    experts = tl.arange(0, BLOCK_E)
    mask = experts < NUM_EXPERTS
    tl.store(row_counts + experts, 0, mask=mask)
    tl.store(expert_write_rows + experts, 0, mask=mask)
    tl.store(task_head, 0)
    tl.store(p2_task_head, 0)
    if RESET_BARRIER:
        tl.store(barrier_count, 0)
        tl.store(barrier_epoch, 0)


@triton.jit(do_not_specialize=["live_routes"])
def _prequant_route_hist_kernel(
    topk_ids,
    row_counts,
    live_routes,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
):
    """Multi-CTA parallel expert histogram for prequantized W4A8 prefill."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
    ids = tl.load(topk_ids + offs, mask=offs < live_routes, other=-1)
    valid = (offs < live_routes) & (ids >= 0) & (ids < NUM_EXPERTS)
    e = tl.where(valid, ids, 0).to(tl.int32)
    tl.atomic_add(row_counts + e, 1, mask=valid, sem="relaxed")


@triton.jit
def _prequant_route_prefix_kernel(
    row_counts,
    expert_tile_base,
    NUM_EXPERTS: tl.constexpr,
    TILE_M: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Compute exclusive physical tile offsets for all experts."""
    experts = tl.arange(0, BLOCK_E)
    expert_mask = experts < NUM_EXPERTS
    counts = tl.load(row_counts + experts, mask=expert_mask, other=0)
    tiles = (counts + TILE_M - 1) // TILE_M
    tiles = tl.where(expert_mask, tiles, 0)
    inclusive = tl.cumsum(tiles, axis=0)
    tl.store(expert_tile_base + experts, inclusive - tiles, mask=expert_mask)
    tl.store(expert_tile_base + NUM_EXPERTS, tl.sum(tiles, axis=0))


@triton.jit(do_not_specialize=["live_routes", "gate_tile_cnt"])
def _prequant_route_scatter_kernel(
    topk_ids,
    topk_weights,
    row_counts,
    expert_write_rows,
    expert_tile_base,
    token_map,
    token_weights,
    task_expert,
    task_valid_rows,
    live_routes,
    gate_tile_cnt,
    NUM_EXPERTS: tl.constexpr,
    NUM_TOPK: tl.constexpr,
    TILE_M: tl.constexpr,
    BLOCK_ROUTES: tl.constexpr,
    STORE_PAIR_IDX: tl.constexpr,
):
    """Multi-CTA route scatter and per-tile task metadata publication."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_ROUTES + tl.arange(0, BLOCK_ROUTES)
    ids = tl.load(topk_ids + offs, mask=offs < live_routes, other=-1)
    valid = (offs < live_routes) & (ids >= 0) & (ids < NUM_EXPERTS)
    e = tl.where(valid, ids, 0).to(tl.int32)
    w = tl.load(topk_weights + offs, mask=valid, other=0.0)
    row = tl.atomic_add(expert_write_rows + e, 1, mask=valid, sem="relaxed")
    tile_in_e = row // TILE_M
    row_in_tile = row % TILE_M
    base = tl.load(expert_tile_base + e, mask=valid, other=0)
    phys_tile = base + tile_in_e
    phys_row = phys_tile * TILE_M + row_in_tile
    map_val = offs if STORE_PAIR_IDX else (offs // NUM_TOPK)
    tl.store(token_map + phys_row, map_val.to(tl.int32), mask=valid)
    tl.store(token_weights + phys_row, w, mask=valid)
    is_tile_first = valid & (row_in_tile == 0)
    total_e_rows = tl.load(row_counts + e, mask=is_tile_first, other=0)
    valid_rows = tl.minimum(TILE_M, total_e_rows - row)
    meta_idx = phys_tile * gate_tile_cnt
    tl.store(task_expert + meta_idx, e, mask=is_tile_first)
    tl.store(task_valid_rows + meta_idx, valid_rows, mask=is_tile_first)


# =============================================================================
# Wave 32.2-2C: SMEM-Privatized CuTeDSL Prequant Route (Zero Global Atomics)
# =============================================================================

_SMEM_PREQUANT_MAX_GRID = 64
_SMEM_PREQUANT_ROUTES_PER_CTA = 512
_SMEM_PREQUANT_THREADS = 256
# Prefix/scatter holds 3 int32[num_experts] arrays + warp scratch in static SMEM;
# 3072 experts = 36.9 KiB (< 48 KiB default static SMEM ceiling).
_SMEM_PREQUANT_MAX_EXPERTS = 3072
_SMEM_PREQUANT_CACHE: dict[tuple[object, ...], object] = {}
register_program_cache(_SMEM_PREQUANT_CACHE)


def _smem_prequant_route_supported(num_experts: int) -> bool:
    """Return True when SMEM-privatized CuTeDSL prequant routing fits static SMEM."""
    return 1 <= int(num_experts) <= _SMEM_PREQUANT_MAX_EXPERTS


def _make_smem_prequant_ops():
    from b12x._lib.intrinsics.memory import shared_ptr_to_u32 as _shared_ptr_to_u32
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass.cutlass_dsl import T as _T, dsl_user_op as _dsl_user_op

    @_dsl_user_op
    def _red_shared_add_u32(
        smem_addr: cutlass.Uint32, val: cutlass.Int32, *, loc=None, ip=None
    ) -> None:
        _llvm.inline_asm(
            None,
            [
                cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "red.shared.add.u32 [$0], $1;",
            "r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=_llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _atom_shared_add_i32(
        smem_addr: cutlass.Uint32, val: cutlass.Int32, *, loc=None, ip=None
    ) -> cutlass.Int32:
        return cutlass.Int32(
            _llvm.inline_asm(
                _T.i32(),
                [
                    cutlass.Uint32(smem_addr).ir_value(loc=loc, ip=ip),
                    cutlass.Int32(val).ir_value(loc=loc, ip=ip),
                ],
                "atom.shared.add.u32 $0, [$1], $2;",
                "=r,r,r",
                has_side_effects=True,
                is_align_stack=False,
                asm_dialect=_llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    return _red_shared_add_u32, _atom_shared_add_i32, _shared_ptr_to_u32


_red_shared_add_u32, _atom_shared_add_i32, _smem_prequant_ptr_to_u32 = (
    _make_smem_prequant_ops()
)


class _SmemPrequantRouteHistKernel:
    """Kernel 1 (W32.2-2C): Per-CTA SMEM histogram + scalar counter zeroing (0 global atomics)."""

    def __init__(
        self,
        num_experts: int,
        reset_barrier: bool,
        ids_is_i32: bool,
    ) -> None:
        self.num_experts = int(num_experts)
        self.reset_barrier = bool(reset_barrier)
        self.ids_is_i32 = bool(ids_is_i32)
        self.e_iters = (
            self.num_experts + _SMEM_PREQUANT_THREADS - 1
        ) // _SMEM_PREQUANT_THREADS

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        cta_counts: cute.Pointer,
        barrier_count: cute.Pointer,
        barrier_epoch: cute.Pointer,
        task_head: cute.Pointer,
        p2_task_head: cute.Pointer,
        live_routes: Int32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            topk_ids,
            cta_counts,
            barrier_count,
            barrier_epoch,
            task_head,
            p2_task_head,
            live_routes,
            grid_x,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_SMEM_PREQUANT_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        cta_counts: cute.Pointer,
        barrier_count: cute.Pointer,
        barrier_epoch: cute.Pointer,
        task_head: cute.Pointer,
        p2_task_head: cute.Pointer,
        live_routes: Int32,
        grid_x: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)

        smem = cutlass.utils.SmemAllocator()
        smem_hist = smem.allocate_tensor(
            Int32, cute.make_layout((self.num_experts,), stride=(1,)), 16
        )
        smem_hist_base = _smem_prequant_ptr_to_u32(smem_hist.iterator)

        for it in cutlass.range_constexpr(self.e_iters):
            e = Int32(it * _SMEM_PREQUANT_THREADS) + tid
            if e < Int32(self.num_experts):
                smem_hist[e] = Int32(0)

        if cta == Int32(0) and tid == Int32(0):
            task_head[0] = Int32(0)
            p2_task_head[0] = Int32(0)
            if cutlass.const_expr(self.reset_barrier):
                barrier_count[0] = Int32(0)
                barrier_epoch[0] = Int32(0)
        cute.arch.sync_threads()

        chunk = (live_routes + grid_x - Int32(1)) // grid_x
        start = cta * chunk
        end = start + chunk
        if end > live_routes:
            end = live_routes

        i = start + tid
        while i < end:
            if cutlass.const_expr(self.ids_is_i32):
                e_raw = Int32(topk_ids[i])
                if e_raw >= Int32(0) and e_raw < Int32(self.num_experts):
                    _red_shared_add_u32(
                        smem_hist_base + cutlass.Uint32(e_raw << Int32(2)),
                        Int32(1),
                    )
            else:
                e_raw64 = cutlass.Int64(topk_ids[i])
                if e_raw64 >= cutlass.Int64(0) and e_raw64 < cutlass.Int64(
                    self.num_experts
                ):
                    e32 = Int32(e_raw64)
                    _red_shared_add_u32(
                        smem_hist_base + cutlass.Uint32(e32 << Int32(2)),
                        Int32(1),
                    )
            i = i + Int32(_SMEM_PREQUANT_THREADS)
        cute.arch.sync_threads()

        out_row = cta * Int32(self.num_experts)
        for it in cutlass.range_constexpr(self.e_iters):
            e = Int32(it * _SMEM_PREQUANT_THREADS) + tid
            if e < Int32(self.num_experts):
                cta_counts[out_row + e] = smem_hist[e]


class _SmemPrequantRoutePrefixScatterKernel:
    """Cross-CTA prefix sum and zero-global-atomic scatter."""

    def __init__(
        self,
        num_experts: int,
        num_topk: int,
        tile_m: int,
        full_route_plan: bool,
        store_pair_idx: bool,
        ids_is_i32: bool,
        reset_counters: bool = False,
        reset_barrier: bool = False,
        token_chunked: bool = False,
        emit_pdl_launch_dependents: bool = False,
    ) -> None:
        self.num_experts = int(num_experts)
        self.num_topk = int(num_topk)
        self.tile_m = int(tile_m)
        self.full_route_plan = bool(full_route_plan)
        self.store_pair_idx = bool(store_pair_idx)
        self.ids_is_i32 = bool(ids_is_i32)
        self.reset_counters = bool(reset_counters)
        self.reset_barrier = bool(reset_barrier)
        self.token_chunked = bool(token_chunked)
        self.emit_pdl_launch_dependents = bool(emit_pdl_launch_dependents)
        self.e_iters = (
            self.num_experts + _SMEM_PREQUANT_THREADS - 1
        ) // _SMEM_PREQUANT_THREADS

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        cta_counts: cute.Pointer,
        row_counts: cute.Pointer,
        expert_write_rows: cute.Pointer,
        expert_tile_base: cute.Pointer,
        token_map: cute.Pointer,
        token_weights: cute.Pointer,
        task_expert: cute.Pointer,
        task_valid_rows: cute.Pointer,
        barrier_count: cute.Pointer,
        barrier_epoch: cute.Pointer,
        task_head: cute.Pointer,
        p2_task_head: cute.Pointer,
        live_routes: Int32,
        gate_tile_cnt: Int32,
        hist_grid_x: Int32,
        launch_grid_x: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            topk_ids,
            topk_weights,
            cta_counts,
            row_counts,
            expert_write_rows,
            expert_tile_base,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            barrier_count,
            barrier_epoch,
            task_head,
            p2_task_head,
            live_routes,
            gate_tile_cnt,
            hist_grid_x,
        ).launch(
            grid=(launch_grid_x, 1, 1),
            block=(_SMEM_PREQUANT_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        cta_counts: cute.Pointer,
        row_counts: cute.Pointer,
        expert_write_rows: cute.Pointer,
        expert_tile_base: cute.Pointer,
        token_map: cute.Pointer,
        token_weights: cute.Pointer,
        task_expert: cute.Pointer,
        task_valid_rows: cute.Pointer,
        barrier_count: cute.Pointer,
        barrier_epoch: cute.Pointer,
        task_head: cute.Pointer,
        p2_task_head: cute.Pointer,
        live_routes: Int32,
        gate_tile_cnt: Int32,
        hist_grid_x: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        if cutlass.const_expr(self.reset_counters):
            if cta == Int32(0) and tid == Int32(0):
                task_head[0] = Int32(0)
                p2_task_head[0] = Int32(0)
                if cutlass.const_expr(self.reset_barrier):
                    barrier_count[0] = Int32(0)
                    barrier_epoch[0] = Int32(0)

        smem = cutlass.utils.SmemAllocator()
        smem_row_counts = smem.allocate_tensor(
            Int32, cute.make_layout((self.num_experts,), stride=(1,)), 16
        )
        smem_write_cursor = smem.allocate_tensor(
            Int32, cute.make_layout((self.num_experts,), stride=(1,)), 16
        )
        smem_tile_base = smem.allocate_tensor(
            Int32, cute.make_layout((self.num_experts,), stride=(1,)), 16
        )
        warp_sums = smem.allocate_tensor(Int32, cute.make_layout((8,), stride=(1,)), 16)
        warp_excl = smem.allocate_tensor(Int32, cute.make_layout((9,), stride=(1,)), 16)
        smem_cursor_base = _smem_prequant_ptr_to_u32(smem_write_cursor.iterator)

        # Phase 1: Reduce per-CTA histograms (L2-resident [G, E]) to get total count
        # and exclusive cross-CTA write cursor for this CTA.
        for it in cutlass.range_constexpr(self.e_iters):
            e = Int32(it * _SMEM_PREQUANT_THREADS) + tid
            if e < Int32(self.num_experts):
                total_e = Int32(0)
                prefix_e = Int32(0)
                g = Int32(0)
                while g < hist_grid_x:
                    c = Int32(cta_counts[g * Int32(self.num_experts) + e])
                    if g < cta:
                        prefix_e = prefix_e + c
                    total_e = total_e + c
                    g = g + Int32(1)
                smem_row_counts[e] = total_e
                smem_write_cursor[e] = prefix_e
                tiles_e = (total_e + Int32(self.tile_m - 1)) // Int32(self.tile_m)
                smem_tile_base[e] = tiles_e
                if cta == Int32(0):
                    row_counts[e] = total_e
                    if cutlass.const_expr(self.full_route_plan):
                        expert_write_rows[e] = total_e
                    else:
                        expert_write_rows[e] = Int32(0)
        cute.arch.sync_threads()

        # Phase 2: Exclusive prefix sum of per-expert tile counts in SMEM.
        running_base = Int32(0)
        for it in cutlass.range_constexpr(self.e_iters):
            e = Int32(it * _SMEM_PREQUANT_THREADS) + tid
            val = smem_tile_base[e] if e < Int32(self.num_experts) else Int32(0)
            w_inc = val
            for step in cutlass.range_constexpr(5):
                d = 1 << step
                up = cute.arch.shuffle_sync_up(w_inc, offset=d)
                if lane >= Int32(d):
                    w_inc = w_inc + up
            if lane == Int32(31):
                warp_sums[warp] = w_inc
            cute.arch.sync_threads()
            if warp == Int32(0):
                ws = warp_sums[lane] if lane < Int32(8) else Int32(0)
                ws_inc = ws
                for step in cutlass.range_constexpr(3):
                    d = 1 << step
                    up = cute.arch.shuffle_sync_up(ws_inc, offset=d)
                    if lane >= Int32(d):
                        ws_inc = ws_inc + up
                if lane < Int32(8):
                    warp_excl[lane] = ws_inc - ws
                if lane == Int32(7):
                    warp_excl[8] = ws_inc
            cute.arch.sync_threads()
            excl = running_base + warp_excl[warp] + (w_inc - val)
            if e < Int32(self.num_experts):
                smem_tile_base[e] = excl
                if cta == Int32(0):
                    expert_tile_base[e] = excl
            running_base = running_base + warp_excl[8]
            cute.arch.sync_threads()

        if cta == Int32(0) and tid == Int32(0):
            expert_tile_base[self.num_experts] = running_base

        # Phase 3: Zero-global-atomic scatter using per-CTA SMEM write cursors.
        if cutlass.const_expr(self.full_route_plan):
            if cutlass.const_expr(self.token_chunked):
                num_tokens = live_routes // Int32(self.num_topk)
                tok_chunk = (num_tokens + hist_grid_x - Int32(1)) // hist_grid_x
                route_chunk = tok_chunk * Int32(self.num_topk)
                start = cta * route_chunk
                end = start + route_chunk
                if cta == hist_grid_x - Int32(1):
                    end = live_routes
            else:
                chunk = (live_routes + hist_grid_x - Int32(1)) // hist_grid_x
                start = cta * chunk
                end = start + chunk
            if end > live_routes:
                end = live_routes

            i = start + tid
            while i < end:
                if cutlass.const_expr(self.ids_is_i32):
                    e = Int32(topk_ids[i])
                    valid = (e >= Int32(0)) & (e < Int32(self.num_experts))
                else:
                    e_raw64 = cutlass.Int64(topk_ids[i])
                    valid = (e_raw64 >= cutlass.Int64(0)) & (
                        e_raw64 < cutlass.Int64(self.num_experts)
                    )
                    e = Int32(e_raw64)
                if valid:
                    w = cutlass.Float32(topk_weights[i])
                    row = _atom_shared_add_i32(
                        smem_cursor_base + cutlass.Uint32(e << Int32(2)),
                        Int32(1),
                    )
                    tile_in_e = row // Int32(self.tile_m)
                    row_in_tile = row - tile_in_e * Int32(self.tile_m)
                    phys_tile = smem_tile_base[e] + tile_in_e
                    phys_row = cutlass.Int64(phys_tile) * cutlass.Int64(
                        self.tile_m
                    ) + cutlass.Int64(row_in_tile)
                    map_val = (
                        i
                        if cutlass.const_expr(self.store_pair_idx)
                        else (i // Int32(self.num_topk))
                    )
                    token_map[phys_row] = map_val
                    token_weights[phys_row] = w
                    if row_in_tile == Int32(0):
                        total_e_rows = smem_row_counts[e]
                        rem = total_e_rows - row
                        valid_rows = (
                            Int32(self.tile_m) if rem > Int32(self.tile_m) else rem
                        )
                        meta_idx = cutlass.Int64(phys_tile) * cutlass.Int64(
                            gate_tile_cnt
                        )
                        task_expert[meta_idx] = e
                        task_valid_rows[meta_idx] = valid_rows
                i = i + Int32(_SMEM_PREQUANT_THREADS)

        if cutlass.const_expr(self.emit_pdl_launch_dependents):
            cute.arch.sync_threads()
            if tid == Int32(0):
                cute.arch.griddepcontrol_launch_dependents()


def _fused_router_cta_counts_view(
    buf: torch.Tensor | None,
    *,
    num_tokens: int,
    num_experts: int,
) -> torch.Tensor | None:
    """Return a 16B-aligned int32 ``[hist_grid_x, num_experts]`` view of ``buf``."""
    if buf is None or int(num_tokens) <= 0:
        return None
    from b12x.moe._shared.routing import fused_router_hist_grid_x

    hist_grid_x = fused_router_hist_grid_x(int(num_tokens))
    need_bytes = hist_grid_x * int(num_experts) * 4
    if buf.numel() * buf.element_size() >= need_bytes and int(buf.data_ptr()) % 16 == 0:
        return (
            buf.view(torch.uint8)
            .reshape(-1)[:need_bytes]
            .view(torch.int32)
            .view(hist_grid_x, int(num_experts))
        )
    return None


def _launch_smem_prequant_route(
    *,
    flat_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    row_counts: torch.Tensor,
    expert_write_rows: torch.Tensor,
    expert_tile_base: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    task_expert: torch.Tensor,
    task_valid_rows: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    task_head: torch.Tensor,
    p2_task_head: torch.Tensor,
    live_routes: int,
    gate_tile_cnt: int,
    num_experts: int,
    num_topk: int,
    tile_m: int,
    full_route_plan: bool,
    store_pair_idx: bool,
    ids_is_i32: bool,
    cta_counts_buffer: torch.Tensor | None = None,
    precomputed_cta_counts: bool = False,
    emit_pdl_launch_dependents: bool = False,
) -> None:
    """Launch SMEM-privatized CuTeDSL prequant route histogram and scatter."""
    from b12x._lib.compiler import run_compiled

    device = flat_ids.device
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    use_precomputed = bool(precomputed_cta_counts)
    if use_precomputed:
        if int(live_routes) % int(num_topk) != 0:
            raise ValueError(
                f"precomputed_cta_counts requires live_routes ({live_routes}) "
                f"divisible by num_topk ({num_topk})"
            )
        num_tokens = int(live_routes) // int(num_topk)
        cta_counts = _fused_router_cta_counts_view(
            cta_counts_buffer,
            num_tokens=num_tokens,
            num_experts=int(num_experts),
        )
        if cta_counts is None:
            raise ValueError(
                "precomputed_cta_counts requires a 16B-aligned cta_counts_buffer "
                f"with sufficient capacity for {num_tokens} tokens and {num_experts} experts"
            )
        hist_grid_x = int(cta_counts.shape[0])
    else:
        hist_grid_x = max(
            1,
            min(
                _SMEM_PREQUANT_MAX_GRID,
                (int(live_routes) + _SMEM_PREQUANT_ROUTES_PER_CTA - 1)
                // _SMEM_PREQUANT_ROUTES_PER_CTA,
            ),
        )
        need_bytes = hist_grid_x * int(num_experts) * 4
        if (
            cta_counts_buffer is not None
            and cta_counts_buffer.numel() * cta_counts_buffer.element_size()
            >= need_bytes
            and int(cta_counts_buffer.data_ptr()) % 16 == 0
        ):
            cta_counts = (
                cta_counts_buffer.view(torch.uint8)
                .reshape(-1)[:need_bytes]
                .view(torch.int32)
                .view(hist_grid_x, int(num_experts))
            )
        else:
            cta_counts = torch.empty(
                (hist_grid_x, int(num_experts)),
                dtype=torch.int32,
                device=device,
            )
    launch_grid_x = hist_grid_x if full_route_plan else 1
    ids_dtype = cutlass.Int32 if ids_is_i32 else cutlass.Int64
    ids_align = 4 if ids_is_i32 else 8

    def _p(dt, t, align=4):
        return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    stream = current_cuda_stream()
    if not use_precomputed:
        hist_args = (
            _p(ids_dtype, flat_ids, ids_align),
            _p(cutlass.Int32, cta_counts, 16),
            _p(cutlass.Int32, barrier_count, 4),
            _p(cutlass.Int32, barrier_epoch, 4),
            _p(cutlass.Int32, task_head, 4),
            _p(cutlass.Int32, p2_task_head, 4),
            Int32(int(live_routes)),
            Int32(int(hist_grid_x)),
            stream,
        )
        hist_key = (
            "hist",
            int(num_experts),
            not bool(full_route_plan),
            bool(ids_is_i32),
        )
        cache_hist_key = (int(dev_idx), *hist_key)
        compiled_hist = None if planning() else _SMEM_PREQUANT_CACHE.get(cache_hist_key)
        if compiled_hist is None:
            hist_kernel = _SmemPrequantRouteHistKernel(
                num_experts=num_experts,
                reset_barrier=not bool(full_route_plan),
                ids_is_i32=bool(ids_is_i32),
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=hist_kernel, cache_key=hist_key
            )
            spec = KernelCompileSpec.from_key(
                "moe.smem_prequant_route_hist", 1, hist_key
            )
            compiled_hist = b12x_compile(
                hist_kernel,
                *hist_args,
                compile_spec=spec,
            )
            if not planning():
                _SMEM_PREQUANT_CACHE[cache_hist_key] = compiled_hist
        run_compiled(compiled_hist, hist_args)

    reset_counters = bool(use_precomputed)
    reset_barrier = bool(use_precomputed and not full_route_plan)
    token_chunked = bool(use_precomputed)
    pdl_ld = bool(emit_pdl_launch_dependents)
    ps_args = (
        _p(ids_dtype, flat_ids, ids_align),
        _p(cutlass.Float32, flat_weights, 4),
        _p(cutlass.Int32, cta_counts, 16),
        _p(cutlass.Int32, row_counts, 4),
        _p(cutlass.Int32, expert_write_rows, 4),
        _p(cutlass.Int32, expert_tile_base, 4),
        _p(cutlass.Int32, token_map, 4),
        _p(cutlass.Float32, token_weights, 4),
        _p(cutlass.Int32, task_expert, 4),
        _p(cutlass.Int32, task_valid_rows, 4),
        _p(cutlass.Int32, barrier_count, 4),
        _p(cutlass.Int32, barrier_epoch, 4),
        _p(cutlass.Int32, task_head, 4),
        _p(cutlass.Int32, p2_task_head, 4),
        Int32(int(live_routes)),
        Int32(int(gate_tile_cnt)),
        Int32(int(hist_grid_x)),
        Int32(int(launch_grid_x)),
        stream,
    )
    ps_key = (
        "prefix_scatter",
        int(num_experts),
        int(num_topk),
        int(tile_m),
        bool(full_route_plan),
        bool(store_pair_idx),
        bool(ids_is_i32),
        *(
            (
                "reset_counters",
                bool(reset_counters),
                "reset_barrier",
                bool(reset_barrier),
            )
            if (reset_counters or reset_barrier)
            else ()
        ),
        *(("token_chunked",) if token_chunked else ()),
        *(("pdl_ld",) if pdl_ld else ()),
    )
    cache_ps_key = (int(dev_idx), *ps_key)
    compiled_ps = None if planning() else _SMEM_PREQUANT_CACHE.get(cache_ps_key)
    if compiled_ps is None:
        ps_kernel = _SmemPrequantRoutePrefixScatterKernel(
            num_experts=num_experts,
            num_topk=num_topk,
            tile_m=tile_m,
            full_route_plan=bool(full_route_plan),
            store_pair_idx=bool(store_pair_idx),
            ids_is_i32=bool(ids_is_i32),
            reset_counters=reset_counters,
            reset_barrier=reset_barrier,
            token_chunked=token_chunked,
            emit_pdl_launch_dependents=pdl_ld,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=ps_kernel, cache_key=ps_key
        )
        spec = KernelCompileSpec.from_key(
            "moe.smem_prequant_route_prefix_scatter", 3, ps_key
        )
        compiled_ps = b12x_compile(
            ps_kernel,
            *ps_args,
            compile_spec=spec,
        )
        if not planning():
            _SMEM_PREQUANT_CACHE[cache_ps_key] = compiled_ps
    run_compiled(compiled_ps, ps_args)


def _compile_smem_prequant_route_programs(
    *,
    dev_idx: int | None,
    num_experts: int,
    num_topk: int,
    tile_m: int,
    full_route_plan: bool,
    store_pair_idx: bool,
    ids_is_i32: bool,
    reset_counters: bool = False,
    token_chunked: bool = False,
    emit_pdl_launch_dependents: bool = False,
) -> tuple:
    """Pre-compile SMEM-privatized _prequant_route CuTe programs for PreparationSession."""
    ids_dtype = cutlass.Int32 if ids_is_i32 else cutlass.Int64
    ids_align = 4 if ids_is_i32 else 8

    def _fake_ptr(dt, align=4):
        return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=align)

    resolved_dev_idx = (
        int(dev_idx) if dev_idx is not None else int(torch.cuda.current_device())
    )
    with torch.cuda.device(resolved_dev_idx):
        stream = current_cuda_stream()
        hist_args = (
            _fake_ptr(ids_dtype, ids_align),
            _fake_ptr(cutlass.Int32, 16),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            Int32(0),
            Int32(1),
            stream,
        )
        hist_key = (
            "hist",
            int(num_experts),
            not bool(full_route_plan),
            bool(ids_is_i32),
        )
        cache_hist_key = (resolved_dev_idx, *hist_key)
        compiled_hist = None if planning() else _SMEM_PREQUANT_CACHE.get(cache_hist_key)
        if compiled_hist is None:
            hist_kernel = _SmemPrequantRouteHistKernel(
                num_experts=num_experts,
                reset_barrier=not bool(full_route_plan),
                ids_is_i32=bool(ids_is_i32),
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=hist_kernel, cache_key=hist_key
            )
            spec = KernelCompileSpec.from_key(
                "moe.smem_prequant_route_hist", 1, hist_key
            )
            compiled_hist = b12x_compile(
                hist_kernel,
                *hist_args,
                compile_spec=spec,
            )
            if not planning():
                _SMEM_PREQUANT_CACHE[cache_hist_key] = compiled_hist

        reset_barrier = bool(reset_counters and not full_route_plan)
        pdl_ld = bool(emit_pdl_launch_dependents)
        ps_args = (
            _fake_ptr(ids_dtype, ids_align),
            _fake_ptr(cutlass.Float32, 4),
            _fake_ptr(cutlass.Int32, 16),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Float32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            _fake_ptr(cutlass.Int32, 4),
            Int32(0),
            Int32(1),
            Int32(1),
            Int32(1),
            stream,
        )
        ps_key = (
            "prefix_scatter",
            int(num_experts),
            int(num_topk),
            int(tile_m),
            bool(full_route_plan),
            bool(store_pair_idx),
            bool(ids_is_i32),
            *(
                (
                    "reset_counters",
                    bool(reset_counters),
                    "reset_barrier",
                    bool(reset_barrier),
                )
                if (reset_counters or reset_barrier)
                else ()
            ),
            *(("token_chunked",) if token_chunked else ()),
            *(("pdl_ld",) if pdl_ld else ()),
        )
        cache_ps_key = (resolved_dev_idx, *ps_key)
        compiled_ps = None if planning() else _SMEM_PREQUANT_CACHE.get(cache_ps_key)
        if compiled_ps is None:
            ps_kernel = _SmemPrequantRoutePrefixScatterKernel(
                num_experts=num_experts,
                num_topk=num_topk,
                tile_m=tile_m,
                full_route_plan=bool(full_route_plan),
                store_pair_idx=bool(store_pair_idx),
                ids_is_i32=bool(ids_is_i32),
                reset_counters=bool(reset_counters),
                reset_barrier=reset_barrier,
                token_chunked=bool(token_chunked),
                emit_pdl_launch_dependents=pdl_ld,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=ps_kernel, cache_key=ps_key
            )
            spec = KernelCompileSpec.from_key(
                "moe.smem_prequant_route_prefix_scatter", 3, ps_key
            )
            compiled_ps = b12x_compile(
                ps_kernel,
                *ps_args,
                compile_spec=spec,
            )
            if not planning():
                _SMEM_PREQUANT_CACHE[cache_ps_key] = compiled_ps
    return (compiled_hist, compiled_ps)


def _dynamic_direct_routing_candidate(
    *,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    num_experts: int,
    n: int,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
) -> bool:
    return bool(
        _w4a8_dynamic_direct_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=num_experts,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        or _nvfp4_dynamic_direct_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=num_experts,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
    )


def _dynamic_direct_routing_selected(
    *,
    route_mode: str,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    num_experts: int,
    n: int,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
) -> bool:
    route_mode = str(route_mode).lower()
    if route_mode not in {"direct", "grouped"}:
        raise ValueError("dynamic route mode must be 'direct' or 'grouped'")
    direct_supported = _dynamic_direct_routing_candidate(
        quant_mode=quant_mode,
        activation=activation,
        routed_rows=routed_rows,
        num_experts=num_experts,
        n=n,
        deterministic_output=deterministic_output,
        planned_tile_m=planned_tile_m,
    )
    # Permit the measured Bolt ReLU2 route only for an explicit direct plan.
    # The automatic candidate and default route heuristic remain unchanged.
    if (
        route_mode == "direct"
        and quant_mode == "nvfp4"
        and activation == "relu2"
        and (routed_rows, planned_tile_m) == (9, 16)
        and (num_experts, n) in _NRV2_M1_DIRECT_SHAPES
        and not deterministic_output
    ):
        direct_supported = _nvfp4_dynamic_direct_candidate(
            quant_mode=quant_mode,
            activation="silu",
            routed_rows=routed_rows,
            num_experts=num_experts,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
    if route_mode == "direct" and not direct_supported:
        raise RuntimeError(
            "planned dynamic direct routing is unsupported for this launch shape"
        )
    return route_mode == "direct"


def _dynamic_external_route_plan_supported(
    *,
    quant_mode: str,
    activation: str,
    routed_rows: int,
    planned_tile_m: int,
    dynamic_route_mode: str,
    deterministic_output: bool,
    w4a8_n64_repacked: bool = False,
    prequantized_input: bool = False,
    work_source: str | None = None,
) -> bool:
    qm = _normalize_quant_mode(quant_mode)
    resolved_work_source = (
        _dynamic_work_source() if work_source is None else str(work_source)
    )
    if (
        prequantized_input
        and qm == "w4a8_mx"
        and activation in {"silu", SITU, CLAMPED_RELU2}
        and int(planned_tile_m) in {16, 32, 64, 128}
        and 0 < int(routed_rows) <= _DYNAMIC_PREQUANT_EXTERNAL_ROUTE_PLAN_MAX_ROWS
        and dynamic_route_mode == "grouped"
        and not deterministic_output
        and resolved_work_source in {_DYNAMIC_WORK_SOURCE_DEFAULT, "persistent_grid"}
    ):
        return True
    max_rows = (
        _DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS
        if qm == "nvfp4"
        else _DYNAMIC_COMPACT_W4A8_EXTERNAL_ROUTE_PLAN_MAX_ROWS
    )
    return bool(
        (qm == "nvfp4" or (qm == "w4a8_mx" and w4a8_n64_repacked))
        and activation == "silu"
        and int(planned_tile_m) == 16
        and 0 < int(routed_rows) <= max_rows
        and dynamic_route_mode == "grouped"
        and not deterministic_output
        and resolved_work_source in {_DYNAMIC_WORK_SOURCE_DEFAULT, "persistent_grid"}
    )


def _dynamic_pdl_supported(
    *,
    external_route_plan: bool,
    quant_mode: str,
    activation: str,
) -> bool:
    """Return whether a dynamic MoE specialization supports consumer PDL."""
    return bool(external_route_plan and quant_mode == "nvfp4" and activation == "silu")


def _dynamic_pdl_enabled(
    device: int | torch.device | str,
    *,
    external_route_plan: bool,
    quant_mode: str,
    activation: str,
) -> bool:
    """Return whether consumer-side SM120 PDL is enabled for dynamic MoE."""
    return _dynamic_pdl_supported(
        external_route_plan=external_route_plan,
        quant_mode=quant_mode,
        activation=activation,
    ) and sm120_consumer_pdl_enabled(device, default=True)


def _w4a8_dynamic_materialized_enabled(
    *,
    quant_mode: str,
    activation: str,
    num_tokens: int,
    routed_rows: int,
    num_experts: int,
    k: int,
    n: int,
    w4a8_repacked: bool,
    share_input_across_experts: bool,
    deterministic_output: bool,
    planned_tile_m: int | None = None,
    trellis_codebook: str | None = None,
) -> bool:
    """Resolve the complete unified-W4A8 specialization as one decision."""

    if str(trellis_codebook or "").lower() == PROCEDURAL_NPK:
        # The procedural-NPK trellis arm has no materialized-intermediate
        # implementation (its phase kernels have no codebook selection), so a
        # TrellisMX plan always constructs the monolithic w4a8_trellis arm.
        return False
    dense_candidate = _w4a8_dynamic_dense_candidate(
        quant_mode=quant_mode,
        activation=activation,
        routed_rows=routed_rows,
        num_experts=num_experts,
        k=k,
        n=n,
        deterministic_output=deterministic_output,
        planned_tile_m=planned_tile_m,
    )
    m1_candidate = bool(
        int(num_tokens) == 1
        and k % 256 == 0
        # Half-aligned ceil-tiled rp storage keeps the up/gate halves on
        # 128-row tile boundaries, so the per-tile pairing works for any
        # 32-aligned shard (352 = 2048/TP6, 192 = 3072/TP16).
        and n % 32 == 0
        and _w4a8_dynamic_direct_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=num_experts,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
    )
    candidate = dense_candidate or m1_candidate
    return bool(
        candidate
        and w4a8_repacked
        and share_input_across_experts
        and _env_flag(_DYNAMIC_W4A8_MATERIALIZED_ENV, default=candidate)
    )


_MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS = 3072
_W4A8_PACKED_M32_MIN_TOKENS = 256
_W4A8_PACKED_M32_MAX_TOKENS = 2048


def moe_share_csf_sfb_enabled() -> bool:
    """Return whether split-materialized dynamic MoE shares w1_sfb/w2_sfb sequentially."""
    return True


def _w4a8_asym_csf_phase2_core_eligible(
    *,
    quant_mode: str,
    source_format: str | None,
    activation: str,
    tile_m: int | None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
) -> bool:
    """Shared eligibility predicate for asymmetric W4A8 Phase-2 inline CSF."""
    if (
        quant_mode != "w4a8_mx"
        or source_format != "fp4_e8m0_k32"
        or activation not in ("silu", SITU, "clamped_relu2")
        or tile_m is None
        or int(tile_m) not in {16, 32, 64, 128}
    ):
        return False
    if hidden_size is not None and int(hidden_size) % 256 != 0:
        return False
    if intermediate_size is not None and int(intermediate_size) % 64 != 0:
        return False
    return True


def _binding_uses_asym_csf_phase2(binding) -> bool:
    """Return True when a dynamic W4A8 binding uses Phase-2 inline CSF + external w1_blockscale."""
    if not hasattr(binding, "experts"):
        return False
    experts = binding.experts
    decoder = getattr(experts, "nvfp4_csf", None)
    if decoder is None or getattr(decoder, "indexed_scales", None) is not None:
        return False
    if binding.implementation != "dynamic":
        return False
    plan = binding.execution_plan
    if plan is None or plan.decode_config.csf_inline_scales:
        return False
    if not getattr(plan.decode_config, "csf_inline_phase2", False):
        return False
    if (
        binding.csf_route_pack
        or getattr(binding, "a4_prefill_launches", None) is not None
    ):
        return False
    quant_mode = _normalize_quant_mode(
        _normalize_quant_mode_for_source(binding.quant_mode, experts.source_format)
    )
    planned_tile_m = plan.execution.tile_m
    if not _w4a8_asym_csf_phase2_core_eligible(
        quant_mode=quant_mode,
        source_format=experts.source_format,
        activation=experts.activation,
        tile_m=planned_tile_m,
    ):
        return False
    prepared_payload = (
        None if experts.representation is None else experts.representation.value
    )
    dynamic_w4a8_prepared = (
        _w4a8_prepared_dict(prepared_payload) if prepared_payload is not None else None
    )
    if dynamic_w4a8_prepared is None:
        return False
    if getattr(prepared_payload, "weight_layout", None) == "trellis_t256":
        return False
    w4a8_n64_repacked = bool(getattr(prepared_payload, "n64_repack", False))
    packed_m32 = bool(getattr(plan.decode_config, "packed_m32", False))
    if (
        int(planned_tile_m) in {64, 128} or (int(planned_tile_m) == 32 and packed_m32)
    ) and not w4a8_n64_repacked:
        logical_n = int(binding.n)
        dense_cand = _w4a8_dynamic_dense_candidate(
            quant_mode=quant_mode,
            activation=experts.activation,
            routed_rows=plan.routed_rows,
            num_experts=binding.weight_E,
            k=binding.k,
            n=logical_n,
            deterministic_output=binding.deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        decode_cand = _w4a8_dynamic_decode_candidate(
            quant_mode=quant_mode,
            activation=experts.activation,
            routed_rows=plan.routed_rows,
            num_experts=binding.weight_E,
            n=logical_n,
            deterministic_output=binding.deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        share_input = _env_flag(
            _DYNAMIC_W4A8_SHARE_INPUT_ENV,
            default=(dense_cand or decode_cand),
        )
        planned_num_tokens = plan.routed_rows // plan.num_topk
        kernel_n = (
            _dynamic_kernel_intermediate_size(logical_n, quant_mode)
            if logical_n % 128 != 0
            else logical_n
        )
        materialize = _w4a8_dynamic_materialized_enabled(
            quant_mode=quant_mode,
            activation=experts.activation,
            num_tokens=planned_num_tokens,
            routed_rows=plan.routed_rows,
            num_experts=binding.weight_E,
            k=binding.k,
            n=kernel_n,
            w4a8_repacked=True,
            share_input_across_experts=share_input,
            deterministic_output=binding.deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        if not materialize:
            return False
    return True


def _dynamic_uses_split_materialized(
    *,
    quant_mode: str,
    w4a8_repacked: bool,
    w4a8_n64_repacked: bool,
    materialize_intermediate: bool,
    tile_m: int,
    w4a8_packed_m32: bool = False,
) -> bool:
    if not materialize_intermediate:
        return False
    if w4a8_repacked:
        return (
            (w4a8_n64_repacked and int(tile_m) == 16)
            or int(tile_m) in (64, 128)
            or (not w4a8_n64_repacked and int(tile_m) == 32 and bool(w4a8_packed_m32))
        )
    return _normalize_quant_mode(quant_mode) == "nvfp4" and int(tile_m) == 128


def _binding_supports_split_csf_sfb(
    binding, *, ignore_scales_expanded: bool = False
) -> bool:
    """Return True when a dynamic MoE binding can sequentially share w1_sfb/w2_sfb."""
    if not moe_share_csf_sfb_enabled():
        return False
    if not hasattr(binding, "experts"):
        return False
    experts = binding.experts
    decoder = getattr(experts, "nvfp4_csf", None)
    if decoder is None or getattr(decoder, "indexed_scales", None) is not None:
        return False
    if binding.implementation != "dynamic":
        return False
    plan = binding.execution_plan
    if plan is None or plan.decode_config.csf_inline_scales:
        return False
    if _binding_uses_asym_csf_phase2(binding):
        return False
    if not ignore_scales_expanded and binding.scales_expanded:
        return False
    if (
        binding.csf_route_pack
        or getattr(binding, "a4_prefill_launches", None) is not None
    ):
        return False
    w1_scale, w2_scale = experts.w1_blockscale, experts.w2_blockscale
    if not (w1_scale.is_contiguous() and w2_scale.is_contiguous()):
        return False
    w1_nbytes = w1_scale.numel() * w1_scale.element_size()
    w2_nbytes = w2_scale.numel() * w2_scale.element_size()
    if w2_nbytes <= 0 or w1_nbytes < w2_nbytes:
        return False
    quant_mode = _normalize_quant_mode(
        _normalize_quant_mode_for_source(binding.quant_mode, experts.source_format)
    )
    prepared_payload = (
        None if experts.representation is None else experts.representation.value
    )
    dynamic_w4a8_prepared = (
        _w4a8_prepared_dict(prepared_payload)
        if prepared_payload is not None and quant_mode == "w4a8_mx"
        else None
    )
    w4a8_repacked = dynamic_w4a8_prepared is not None
    w4a8_n64_repacked = bool(getattr(prepared_payload, "n64_repack", False))
    planned_tile_m = plan.execution.tile_m
    if planned_tile_m is None:
        return False
    logical_n = int(binding.n)
    kernel_n = (
        _dynamic_kernel_intermediate_size(logical_n, quant_mode)
        if (w4a8_repacked and logical_n % 128 != 0 and not w4a8_n64_repacked)
        else logical_n
    )
    planned_num_tokens = plan.routed_rows // plan.num_topk
    selected_tile_m = _select_dynamic_tile_mn(
        plan.routed_rows,
        kernel_n,
        quant_mode,
        num_experts=binding.weight_E,
        activation=experts.activation,
        planned_tile_m=planned_tile_m,
    )[0]
    decode_config = plan.decode_config
    if w4a8_repacked:
        dense_cand = _w4a8_dynamic_dense_candidate(
            quant_mode=quant_mode,
            activation=experts.activation,
            routed_rows=plan.routed_rows,
            num_experts=binding.weight_E,
            k=binding.k,
            n=logical_n,
            deterministic_output=binding.deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        decode_cand = _w4a8_dynamic_decode_candidate(
            quant_mode=quant_mode,
            activation=experts.activation,
            routed_rows=plan.routed_rows,
            num_experts=binding.weight_E,
            n=logical_n,
            deterministic_output=binding.deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        share_input = _env_flag(
            _DYNAMIC_W4A8_SHARE_INPUT_ENV,
            default=(dense_cand or decode_cand),
        )
    else:
        share_input = bool(quant_mode == "nvfp4" and decode_config.nvfp4_share_input)
    materialize = (
        _w4a8_dynamic_materialized_enabled(
            quant_mode=quant_mode,
            activation=experts.activation,
            num_tokens=planned_num_tokens,
            routed_rows=plan.routed_rows,
            num_experts=binding.weight_E,
            k=binding.k,
            n=kernel_n,
            w4a8_repacked=w4a8_repacked,
            share_input_across_experts=share_input,
            deterministic_output=binding.deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        or (quant_mode == "nvfp4" and decode_config.nvfp4_materialize_intermediate)
        or w4a8_n64_repacked
    )
    return _dynamic_uses_split_materialized(
        quant_mode=quant_mode,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        materialize_intermediate=materialize,
        tile_m=selected_tile_m,
        w4a8_packed_m32=bool(getattr(decode_config, "packed_m32", False)),
    )


def _dynamic_materialized_intermediate_bytes(
    *, quant_mode: str, rows_padded: int, n: int
) -> int:
    """Return the byte extent of the materialized payload and scale planes."""
    if quant_mode == "nvfp4":
        return rows_padded * (n // 128) * 72
    materialized_n = align_up(n, 128) if _is_w4a8_quant_mode(quant_mode) else n
    return rows_padded * (materialized_n + materialized_n // 32)


_WEIGHT_CACHE: Dict[Tuple[int, int, int], _WeightViews] = {}
# Compiled-kernel memos hold every program a process compiles; the
# preparation session evicts the ones no prepared plan retains, so timing
# trials do not keep their losing candidates resident.
_MICRO_KERNEL_CACHE: Dict[Tuple, object] = {}
_DYNAMIC_KERNEL_CACHE: Dict[Tuple, object] = {}
register_program_cache(_MICRO_KERNEL_CACHE)
register_program_cache(_DYNAMIC_KERNEL_CACHE)
_MAC_CACHE: Dict[Tuple[int | None, str, int], int] = {}  # (ordinal, impl, active_sms)
# Micro owns the tiny tail below this routed-row cutover; dynamic owns the rest.
# The measured GLM crossover under CUDA graph replay is 64 routed rows.
_MICRO_DYNAMIC_CUTOVER_PAIRS_DEFAULT = 64
# Micro keeps the m tokens' activations resident in registers; 8 is the budget
# ceiling. Micro is correct for any 1<=m<=8 (not just powers of two).
_MICRO_MAX_TOKENS = 8
_COMPACT_W4A8_MAX_TOKENS = 64
_COMPACT_W4A8_MAX_TOKENS_SM121 = 64
# Prepared MXFP4 decode keeps the shared-input producer through M=8, while
# pair-direct routing wins through M=4 for the common top-k=8 regime.
_W4A8_DECODE_MAX_ROUTED_ROWS = 64
_DIRECT_ROUTING_MAX_ROUTED_ROWS = 32
# SM120 defaults gated SiLU NVFP4 decode to nvfp4_decode_tc through 1024 routed
# rows and 16 routed rows per expert (chunk_groups=1 through 256 routed rows,
# chunk_groups=2 above). Paired cold-L2 RTX 5090 runs measured 1.05x-1.53x over
# the prior micro/dynamic default inside that band, 0.90x-1.05x from 1536 to
# 2560 routed rows, and 0.89x-0.94x at 25.6 routed rows per expert, so launches
# outside the band keep the prior default unless tuned. CSF scales at
# hidden_size >= 2048 also keep the prior default: nvfp4_decode_tc measured
# 0.65x-0.92x with inline CSF and 0.98x-1.29x with expanded scales there.
_SM120_NVFP4_DECODE_TC_DEFAULT_MAX_ROUTED_ROWS = 1024
_SM120_NVFP4_DECODE_TC_DEFAULT_MAX_ROWS_PER_EXPERT = 16
_SM120_NVFP4_DECODE_TC_CG1_MAX_ROUTED_ROWS = 256
_SM120_NVFP4_DECODE_TC_CSF_HIDDEN_LIMIT = 2048
_MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE: Dict[str, int] = {}
_DYNAMIC_MULTICTA_CACHE: bool | None = None
_DYNAMIC_DOWN_SCALE_CACHE: bool | None = None
_DYNAMIC_SWAP_AB_OVERRIDE = os.environ.get("B12X_DYNAMIC_SWAP_AB")
_LAST_WEIGHTS: Tuple = (None, None)  # (cache_key, views)
_MICRO_DIRECT_LAUNCH_CAP_CACHE: Dict[Tuple[int, int], bool] = {}
_CURRENT_DISPATCH_STAGE: str | None = None
_DIRECT_MICRO_SHAPE_ATTR = "_b12x_direct_micro_shape"


def _sm120_nvfp4_decode_tc_default_band(query: MoeDecodeQuery) -> bool:
    return (
        query.routed_rows <= _SM120_NVFP4_DECODE_TC_DEFAULT_MAX_ROUTED_ROWS
        and query.routed_rows
        <= _SM120_NVFP4_DECODE_TC_DEFAULT_MAX_ROWS_PER_EXPERT * query.num_experts
        and not (
            query.csf_inline_scales
            and query.hidden_size >= _SM120_NVFP4_DECODE_TC_CSF_HIDDEN_LIMIT
        )
    )


def _tensor_version(t: torch.Tensor) -> int:
    try:
        return int(t._version)
    except RuntimeError:
        # Inference tensors intentionally do not track a version counter.
        # Model weights/scales are expected to be immutable during serving.
        return 0


@contextmanager
def b12x_moe_dispatch_context(stage: str | None):
    global _CURRENT_DISPATCH_STAGE
    previous_stage = _CURRENT_DISPATCH_STAGE
    _CURRENT_DISPATCH_STAGE = stage
    try:
        yield
    finally:
        _CURRENT_DISPATCH_STAGE = previous_stage


def clear_tp_moe_caches() -> None:
    """Clear runtime caches owned by `tp_moe`.

    Explicit workspaces and workspace pools are caller-owned and intentionally
    unaffected by this helper.
    """
    from b12x.moe._shared.kernels.trellismx_boundary_fused import (
        clear_boundary_launcher_cache,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.execution import clear_w4a16_kernel_cache
    from b12x.moe._shared.kernels.w4a8_compact_micro import (
        _compiled_direct_w4a8_compact,
    )

    global _LAST_WEIGHTS
    global _MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE
    global _DYNAMIC_MULTICTA_CACHE
    global _DYNAMIC_DOWN_SCALE_CACHE
    global _DYNAMIC_SWAP_AB_OVERRIDE
    _WEIGHT_CACHE.clear()
    _W13_NORMALIZED_STORAGES.clear()
    clear_boundary_launcher_cache()
    clear_w4a16_kernel_cache()
    _compiled_direct_w4a8_compact.cache_clear()
    _MICRO_KERNEL_CACHE.clear()
    _DYNAMIC_KERNEL_CACHE.clear()
    _SMEM_PREQUANT_CACHE.clear()
    _MAC_CACHE.clear()
    _MICRO_DIRECT_LAUNCH_CAP_CACHE.clear()
    _MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE.clear()
    _DYNAMIC_MULTICTA_CACHE = None
    _DYNAMIC_DOWN_SCALE_CACHE = None
    _DYNAMIC_SWAP_AB_OVERRIDE = os.environ.get("B12X_DYNAMIC_SWAP_AB")
    _LAST_WEIGHTS = (None, None)


_FAST_MATH_DEFAULT = _env_flag("B12X_FAST_MATH", default=True)


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value
    return None


def _get_micro_dynamic_cutover_pairs(quant_mode: str = "nvfp4") -> int:
    quant_mode = _normalize_quant_mode(quant_mode)
    cached = _MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE.get(quant_mode)
    if cached is None:
        cutover = os.environ.get("B12X_MICRO_DYNAMIC_CUTOVER_PAIRS")
        if cutover is None:
            cached = _MICRO_DYNAMIC_CUTOVER_PAIRS_DEFAULT
        else:
            cached = max(0, int(cutover))
        _MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE[quant_mode] = cached
    return cached


def _arena_core_token_counts(
    *,
    max_tokens: int,
    num_topk: int,
    core_token_counts: tuple[int, ...] | None,
    quant_mode: str,
    bucket_w4a16_tokens: bool = True,
) -> tuple[int, ...]:
    max_tokens = max(int(max_tokens), 1)
    num_topk = max(int(num_topk), 1)
    quant_mode = _normalize_quant_mode(quant_mode)
    if quant_mode == "w4a16" and bucket_w4a16_tokens:
        from b12x.moe._shared.kernels.w4a16.host import (
            route_pack_token_capacity,
        )

        max_tokens = route_pack_token_capacity(max_tokens, num_topk)
    if core_token_counts is None:
        normalized = (max_tokens,)
    else:
        normalized = tuple(
            max(int(token_count), 1) for token_count in core_token_counts
        )
        if quant_mode == "w4a16" and bucket_w4a16_tokens:
            normalized = tuple(
                route_pack_token_capacity(token_count, num_topk)
                for token_count in normalized
            )
        if max_tokens not in normalized:
            normalized = (max_tokens, *normalized)
    normalized = tuple(dict.fromkeys(normalized))
    micro_cutover_pairs = _get_micro_dynamic_cutover_pairs(quant_mode)
    max_micro_tokens = micro_cutover_pairs // num_topk
    if max_micro_tokens >= 1:
        micro_boundary_tokens = min(max_tokens, max_micro_tokens)
        if quant_mode == "w4a16" and bucket_w4a16_tokens:
            micro_boundary_tokens = route_pack_token_capacity(
                micro_boundary_tokens,
                num_topk,
            )
        if micro_boundary_tokens not in normalized:
            normalized = (*normalized, micro_boundary_tokens)
    return normalized


def _dynamic_multicta_enabled() -> bool:
    global _DYNAMIC_MULTICTA_CACHE
    if _DYNAMIC_MULTICTA_CACHE is None:
        multicta_env = _first_env(
            "B12X_DYNAMIC_ENABLE_MULTICTA",
            "B12X_LEVEL10_ENABLE_MULTICTA",
        )
        if multicta_env is None:
            multicta_env = "1"
        _DYNAMIC_MULTICTA_CACHE = multicta_env == "1"
    return _DYNAMIC_MULTICTA_CACHE


def _dynamic_down_scale_enabled() -> bool:
    global _DYNAMIC_DOWN_SCALE_CACHE
    if _DYNAMIC_DOWN_SCALE_CACHE is None:
        _DYNAMIC_DOWN_SCALE_CACHE = _env_flag(
            "B12X_ENABLE_DYNAMIC_DOWN_SCALE", default=False
        )
    return _DYNAMIC_DOWN_SCALE_CACHE


def _flatten_routing_ids(topk_ids: torch.Tensor) -> torch.Tensor:
    with record_function("tp_moe.flatten_routing_ids"):
        flat_ids = topk_ids.view(-1)
        if flat_ids.dtype not in (torch.int32, torch.int64):
            with record_function("tp_moe.flatten_routing_ids.cast_int32"):
                return flat_ids.to(torch.int32)
        if not flat_ids.is_contiguous():
            with record_function("tp_moe.flatten_routing_ids.contiguous"):
                return flat_ids.contiguous()
        return flat_ids


def _flatten_routing_weights(topk_weights: torch.Tensor) -> torch.Tensor:
    with record_function("tp_moe.flatten_routing_weights"):
        flat_weights = topk_weights.view(-1)
        if flat_weights.dtype != torch.float32:
            with record_function("tp_moe.flatten_routing_weights.cast_fp32"):
                return flat_weights.to(torch.float32)
        if not flat_weights.is_contiguous():
            with record_function("tp_moe.flatten_routing_weights.contiguous"):
                return flat_weights.contiguous()
        return flat_weights


def _prepare_expert_scale(scale: torch.Tensor, weight_E: int) -> torch.Tensor:
    with record_function("tp_moe.prepare_expert_scale"):
        if scale.numel() == 1:
            with record_function("tp_moe.prepare_expert_scale.expand_scalar"):
                return scale.reshape(()).expand(weight_E).to(torch.float32).contiguous()
        if scale.numel() != weight_E:
            raise ValueError(
                f"expected expert scale with {weight_E} elements, got {scale.numel()}"
            )
        # A contiguous [E] scale stays contiguous through reshape + to(float32),
        # so the trailing .contiguous() was redundant here (kept in the scalar
        # .expand() branch above, where expand yields a non-contiguous view).
        return scale.reshape(weight_E).to(torch.float32)


def _prepare_fc1_scale_vector(
    scale: torch.Tensor, weight_E: int, *, name: str
) -> torch.Tensor:
    if tuple(scale.shape) == (weight_E, 2):
        return scale.to(torch.float32).contiguous()
    return _prepare_expert_scale_vector(scale, weight_E, name=name)


def _prepare_expert_scale_vector(
    scale: torch.Tensor,
    weight_E: int,
    *,
    name: str,
) -> torch.Tensor:
    with record_function("tp_moe.prepare_expert_scale_vector"):
        if scale.numel() == 1:
            with record_function("tp_moe.prepare_expert_scale_vector.expand_scalar"):
                return scale.reshape(()).expand(weight_E).to(torch.float32).contiguous()
        if scale.numel() != weight_E:
            raise ValueError(
                f"expected {name} with {weight_E} elements, got {scale.numel()}"
            )
        return scale.reshape(weight_E).to(torch.float32).contiguous()


def _safe_dynamic_max_rows_per_launch(
    E: int,
    k: int,
    _n: int,
    quant_mode: str = "nvfp4",
) -> int:
    """Largest graph-safe routed-row budget for the compact dynamic workspace.

    Dynamic now stores routed activations in a compact physical-tile pool, so
    the dominant CuTe memref extents scale with `rows_padded` rather than
    `E * max_rows`. Graph-safe chunking still has to budget for the worst-case
    active-expert envelope, so it reserves `E - 1` extra 128-row tiles in that
    large-row regime.
    """
    tile_m = _dynamic_tile_m(quant_mode)
    rows_padded_limit = _dynamic_rows_padded_limit(k, quant_mode=quant_mode)
    extra_rows = max(0, E - 1) * tile_m
    safe_rows = rows_padded_limit - extra_rows
    if safe_rows <= 0:
        return tile_m
    return max(tile_m, safe_rows - (safe_rows % tile_m))


def _activation_scale_cols_pad(k: int, quant_mode: str) -> int:
    """A-operand scale bytes per row for ``quant_mode``.

    The FP4 recipes carry one E4M3 scale per 16 values; the MX recipes
    (``w4a8_mx``, ``w6a8_mx``, ``w8a8_mx``) carry one UE8M0 byte per 32, and
    both ``_DynamicMoEW4A8Launch`` and ``_DynamicMoEByteContainerLaunch``
    declare the plane as ``rows_padded * (k // 32)`` with no column padding
    (``w4a8_phase1`` reads the row at ``tok * input_k128_tiles * 4`` = k/32
    bytes). Sizing the MX recipes at the FP4 width therefore allocated twice
    the bytes the launch reads, and ``_dynamic_rows_padded_limit`` budgeted its
    row count against that doubled width. The plane is consumed as a flat
    buffer (``_packed_input_binding_views`` hands the launch
    ``packed_input_scale.view(-1)`` and its base pointer), so the extra bytes
    were never read: the FP4 width was safe but wasteful, not wrong. The W4A8
    recipes share this launch ABI; ``w4a8_nvfp4`` keeps the FP4 width, which
    this change does not touch.
    """

    mx_scale_block = _MX_BYTE_CONTAINER_QUANT_MODES | {"w4a8_mx"}
    block = 32 if str(quant_mode).lower() in mx_scale_block else _NVFP4_BLOCK_SIZE
    return align_up(k // block, 4)


def _dynamic_rows_padded_limit(k: int, *, quant_mode: str = "nvfp4") -> int:
    """Return the largest padded row count whose packed input and scale planes fit
    the runtime memref limit.
    """
    tile_m = _dynamic_tile_m(quant_mode)
    cols_pad_k = _activation_scale_cols_pad(k, _normalize_quant_mode(quant_mode))
    _qm = _normalize_quant_mode(quant_mode)
    input_cols = (
        k
        if (
            _qm == "w4a16"
            or _is_w4a8_quant_mode(_qm)
            or _qm in _MX_BYTE_CONTAINER_QUANT_MODES
        )
        else k // 2
    )
    rows_padded_limit = min(
        _RUNTIME_MEMREF_LIMIT // max(1, input_cols),
        _RUNTIME_MEMREF_LIMIT // max(1, cols_pad_k),
    )
    return rows_padded_limit - (rows_padded_limit % tile_m)


def _safe_dynamic_token_chunk(
    E: int,
    k: int,
    n: int,
    num_topk: int,
    quant_mode: str = "nvfp4",
) -> int:
    """Largest token chunk that fits the compact dynamic launch ABI."""
    tile_m = _dynamic_tile_m(quant_mode)
    safe_rows = _safe_dynamic_max_rows_per_launch(E, k, n, quant_mode)
    max_tokens = max(1, safe_rows // max(1, num_topk))
    while max_tokens > 1 and align_up(max_tokens * num_topk, tile_m) > safe_rows:
        max_tokens -= 1
    return max_tokens


def _dynamic_token_chunk_limit(
    E: int,
    k: int,
    n: int,
    num_topk: int,
    quant_mode: str = "nvfp4",
) -> int:
    """Largest token chunk supported by the compact dynamic launch ABI."""
    return _safe_dynamic_token_chunk(E, k, n, num_topk, quant_mode)


def _workspace_policy(
    workspace: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool,
) -> _TPMoEWorkspacePolicy:
    is_pool = isinstance(workspace, TPMoEWorkspacePool)
    return _TPMoEWorkspacePolicy(
        can_chunk=is_pool,
    )


def select_tp_moe_backend(
    *,
    num_tokens: int,
    num_topk: int,
    quant_mode: str = "nvfp4",
) -> str:
    """Pick the fused MoE backend from the intrinsic routed workload shape.

    Direct-micro owns the tiny-decode tail where it wins on GPU time; dynamic
    owns all larger routed workloads.
    """
    routed_rows = num_tokens * num_topk
    cutover = _get_micro_dynamic_cutover_pairs(quant_mode)
    if num_tokens <= _MICRO_MAX_TOKENS and routed_rows < cutover:
        return "micro"
    return "dynamic"


def _canonical_moe_policy_source_format(source_format: str) -> str:
    source_format = _normalize_fp4_source_format(source_format)
    if source_format in _TRELLIS_SOURCE_FORMATS:
        return "b12x_trellis"
    return source_format


def _w4a8_mx_micro_supported(
    *,
    num_tokens: int,
    k: int,
    n: int,
    num_topk: int,
    weight_E: int,
    activation: str,
    source_format: str,
    deterministic_output: bool = False,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: object = None,
    swiglu_beta: object = None,
    relu2_clamp_scale: object = None,
) -> bool:
    source_format = _canonical_moe_policy_source_format(source_format)
    if source_format == "b12x_trellis":
        return bool(
            num_tokens <= _MICRO_MAX_TOKENS
            and n % 128 == 0
            and MoEMicroKernelBackend.is_supported(
                m=num_tokens,
                k=k,
                n=n,
                num_topk=num_topk,
                weight_E=weight_E,
            )
        )
    if source_format == "fp4_e8m0_k32" and n % 128 == 64 and activation == "silu":
        # The compact micro kernel grid-strides any token count; the SM120/SM121
        # token caps in _w4a8_mx_micro_preferred are heuristic choices, not
        # capability limits.
        return bool(
            1 <= num_tokens and k % 256 == 0 and 0 < num_topk <= 32 and weight_E > 0
        )
    return (
        not deterministic_output
        and _tiny_decode_swiglu_supported(
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
        and _tiny_decode_enabled()
        and _tiny_decode_supports(
            num_tokens=num_tokens,
            k=k,
            n=n,
            activation=activation,
            relu2_clamp_scale=relu2_clamp_scale,
            num_experts=weight_E,
        )
    )


def _w4a8_mx_micro_preferred(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
) -> bool:
    if query.output_layout == "routes" or query.split_fc1_scales:
        return False
    if query.source_format == "trellismx":
        # The micro W4A8 trellis arm carries no codebook selection: it decodes
        # every payload through the lut_e4m3 value table, while TrellisMX
        # payloads are procedural NPK. Route them to the dynamic monolithic
        # arm, which owns that decode law.
        return False
    if not _w4a8_mx_micro_supported(
        num_tokens=query.num_tokens,
        k=query.hidden_size,
        n=query.intermediate_size,
        num_topk=query.top_k,
        weight_E=query.num_experts,
        activation=query.activation,
        source_format=query.source_format,
        deterministic_output=query.deterministic_output,
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        swiglu_alpha=query.swiglu_alpha,
        swiglu_beta=query.swiglu_beta,
        relu2_clamp_scale=query.relu2_clamp_scale,
    ):
        return False
    capability = (
        device.compute_capability
        if device is not None
        else _current_compute_capability()
    )
    compact_max_tokens = (
        _COMPACT_W4A8_MAX_TOKENS_SM121
        if capability == (12, 1)
        else _COMPACT_W4A8_MAX_TOKENS
    )
    if (
        query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 64
        and query.activation == "silu"
    ):
        from b12x.moe._shared.kernels.w4a8_compact_micro import _COALESCED_MAX_PAIRS

        if (
            query.num_tokens > compact_max_tokens
            or query.routed_rows > _COALESCED_MAX_PAIRS
        ):
            # No-tune heuristic: coalesced compact decode stays on the micro
            # kernel through 64 tokens (at most 1024 routed pairs) on both
            # SM120 and SM121.
            return False
    return not (
        capability == (12, 1)
        and query.num_tokens >= 3
        and query.hidden_size == 6144
        and query.intermediate_size == 1024
    )


def _policy_micro_supported(query: MoeDecodeQuery) -> bool:
    if query.source_format == "trellismx":
        # The micro W4A8 trellis arm carries no codebook selection: it decodes
        # every payload through the lut_e4m3 value table. TrellisMX payloads
        # are procedural NPK, so they must run the dynamic monolithic arm,
        # which is where that decode law lives.
        return False
    if query.output_layout == "routes" or query.split_fc1_scales:
        return False
    if (
        query.quant_mode == "w4a8_nvfp4"
        and query.routed_rows > _DIRECT_ROUTING_MAX_ROUTED_ROWS
    ):
        return False
    if query.quant_mode == "w4a8_mx":
        return _w4a8_mx_micro_supported(
            num_tokens=query.num_tokens,
            k=query.hidden_size,
            n=query.intermediate_size,
            num_topk=query.top_k,
            weight_E=query.num_experts,
            activation=query.activation,
            source_format=query.source_format,
            deterministic_output=query.deterministic_output,
            swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
            swiglu_alpha=query.swiglu_alpha,
            swiglu_beta=query.swiglu_beta,
            relu2_clamp_scale=query.relu2_clamp_scale,
        )
    return _band_runs_direct_micro(
        num_tokens=query.num_tokens,
        k=query.hidden_size,
        n=query.intermediate_size,
        num_topk=query.top_k,
        weight_E=query.num_experts,
        activation=query.activation,
        quant_mode=query.quant_mode,
    )


def _heuristic_dynamic_route_mode(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
    *,
    planned_tile_m: int,
) -> str:
    if query.source_format == "trellismx":
        # The direct/materialized M16 band is not qualified for the
        # procedural-NPK trellis arm; it runs the grouped dynamic schedule.
        return "grouped"
    dynamic_n = _dynamic_kernel_intermediate_size(
        query.intermediate_size,
        query.quant_mode,
    )
    direct = _dynamic_direct_routing_candidate(
        quant_mode=query.quant_mode,
        activation=query.activation,
        routed_rows=query.routed_rows,
        num_experts=query.num_experts,
        n=dynamic_n,
        deterministic_output=bool(query.deterministic_output),
        planned_tile_m=planned_tile_m,
    )
    if (
        direct
        and device is not None
        and device.compute_capability == (12, 1)
        and query.quant_mode == "w4a8_mx"
        and query.num_experts == 256
        and dynamic_n == 1024
    ):
        direct = False
    return "direct" if direct else "grouped"


def _w4a16_direct_routing_supported(query: MoeDecodeQuery) -> bool:
    weight_layout = query.w4a16_weight_layout or _w4a16_weight_layout_for_source(
        query.source_format,
        hidden_size=query.hidden_size,
        intermediate_size=query.intermediate_size,
    )
    if weight_layout in (*BLOCK_CODECS, "nrv1", "nrv2"):
        from b12x.moe._shared.kernels.w4a16.kernel.config import _TC_DECODE_MAX_M

        capacity_supported = (
            query.activation in {"silu", "relu2"}
            and query.num_tokens <= _TC_DECODE_MAX_M
        )
        return bool(
            capacity_supported
            and query.io_dtype == "bfloat16"
            and not query.deterministic_output
            and not query.collect_activation_amax
            and not query.apply_router_weight_on_input
        )
    if weight_layout == "trellis_t256":
        return False
    from b12x.moe._shared.kernels.w4a16.kernel.config import _MAX_DIRECT_TOPK_ROUTE_M
    from b12x.moe._shared.kernels.w4a16.kernel.direct_launch import (
        _small_m_direct_supported,
    )

    if weight_layout == "modelopt":
        return not query.collect_activation_amax and _small_m_direct_supported(
            m=query.num_tokens,
            hidden_size=query.hidden_size,
            intermediate_size=query.intermediate_size,
            num_experts=query.num_experts,
            topk=query.top_k,
            activation=query.activation,
            apply_router_weight_on_input=query.apply_router_weight_on_input,
            swiglu_limit=query.swiglu_limit,
            swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
            swiglu_alpha=query.swiglu_alpha,
            swiglu_beta=query.swiglu_beta,
            element_dtype="bf16" if query.io_dtype == "bfloat16" else "fp16",
            weight_layout=weight_layout,
            w13_layout=query.w13_layout,
            scale_format=query.w4a16_scale_format
            or _w4a16_scale_format_for_source(query.source_format),
        )
    # Planned launches carry the unmapped direct top-k kernel only up to
    # _MAX_DIRECT_TOPK_ROUTE_M rows; the TC-decode variant that would serve
    # larger small-M calls is not a planned launch, so a declaration above
    # that limit cannot honor a direct route mode.
    return bool(query.num_tokens <= _MAX_DIRECT_TOPK_ROUTE_M)


def _heuristic_w4a16_route_mode(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
) -> str:
    if query.source_format in (*BLOCK_CODECS, "nrv1", "nrv2"):
        return (
            "direct"
            if query.num_tokens == 1
            and query.w4a16_block_size_m in (None, 8)
            and _w4a16_direct_routing_supported(query)
            else "packed"
        )
    if not _w4a16_direct_routing_supported(query):
        return "packed"
    layout = query.w4a16_weight_layout or _w4a16_weight_layout_for_source(
        query.source_format,
        hidden_size=query.hidden_size,
        intermediate_size=query.intermediate_size,
    )
    if layout == "modelopt":
        return "direct"
    if (
        query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 64
        and query.num_tokens > 1
    ):
        # Packing combines repeated experts across rows. A direct tile for
        # each assignment repeats the same K64-tail projection weights.
        return "packed"
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _MAX_DIRECT_TOPK_ROUTE_M,
        _TC_DECODE_MAX_M,
        _w4a16_tc_decode_preferred,
    )

    if query.num_tokens <= _MAX_DIRECT_TOPK_ROUTE_M:
        return "direct"
    assert query.num_tokens <= _TC_DECODE_MAX_M
    if device is not None and device.sm_count > 0:
        sms = device.sm_count
    elif torch.cuda.is_available():
        sms = get_active_sm_count(torch.device("cuda"))
    else:
        sms = 48
    return (
        "direct"
        if _w4a16_tc_decode_preferred(
            m=query.num_tokens,
            topk=query.top_k,
            num_experts=query.num_experts,
            sms=sms,
        )
        else "packed"
    )


def _heuristic_moe_decode_config(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
) -> MoeDecodeConfig:
    """Choose the backend, tile, and route mode for a decode query without tuning
    data.
    """
    if query.quant_mode == "w4a16":
        return MoeDecodeConfig(
            backend="w4a16",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=None,
            dynamic_route_mode=None,
            w4a16_route_mode=_heuristic_w4a16_route_mode(query, device),
        )
    if query.quant_mode in _MX_BYTE_CONTAINER_QUANT_MODES:
        # The MX byte-container recipes exist only in the unified dynamic
        # kernel; there is no micro specialization for them.
        backend = "dynamic"
    elif query.quant_mode == "w4a8_mx":
        compact_prequant_micro = bool(
            query.prequantized_input
            and query.source_format == "fp4_e8m0_k32"
            and query.intermediate_size % 128 == 64
            and query.activation == "silu"
            and _w4a8_mx_micro_preferred(query, device)
        )
        backend = (
            "micro"
            if compact_prequant_micro
            else (
                "dynamic"
                if query.prequantized_input
                else ("micro" if _w4a8_mx_micro_preferred(query, device) else "dynamic")
            )
        )
    else:
        backend = select_tp_moe_backend(
            num_tokens=query.num_tokens,
            num_topk=query.top_k,
            quant_mode=query.quant_mode,
        )
        if backend == "micro" and not _policy_micro_supported(query):
            backend = "dynamic"
        if (
            backend == "micro"
            and query.quant_mode == "w4a8_nvfp4"
            and query.routed_rows > _DIRECT_ROUTING_MAX_ROUTED_ROWS
        ):
            backend = "dynamic"
    capability = (
        device.compute_capability
        if device is not None
        else _current_compute_capability()
    )
    if (
        capability in ((12, 0), (12, 1))
        and query.activation == "silu"
        and (
            _sm120_nvfp4_decode_tc_default_band(query)
            if capability == (12, 0)
            else query.num_tokens <= 32
        )
        and _get_micro_dynamic_cutover_pairs(query.quant_mode) != 0
        and query.controls.get("dynamic_tile_mn") is None
    ):
        from ._tuning import _nvfp4_decode_tc_query_supported

        if _nvfp4_decode_tc_query_supported(query, device):
            chunk_groups = 1
            if (
                capability == (12, 0)
                and query.routed_rows > _SM120_NVFP4_DECODE_TC_CG1_MAX_ROUTED_ROWS
            ):
                chunk_groups = 2
            return MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                dynamic_tile_m=None,
                dynamic_route_mode=None,
                nvfp4_decode_tc=True,
                nvfp4_decode_tc_chunk_groups=chunk_groups,
            )
    if (
        backend == "micro"
        and capability == (12, 0)
        and query.quant_mode == "nvfp4"
        and query.activation == "silu"
        and query.output_layout == "token"
        and not query.deterministic_output
        and query.shared_input_scales
        and query.num_tokens >= 6
        and query.routed_rows >= 48
    ):
        backend = "dynamic"
    dynamic_tile_m = None
    dynamic_route_mode = None
    if backend == "dynamic":
        compact_n64_pipeline = bool(
            query.quant_mode == "w4a8_mx"
            and query.source_format == "fp4_e8m0_k32"
            and query.intermediate_size % 128 == 64
            and is_gated_moe_activation(query.activation)
        )
        # On SM121 (GB10, 48 SMs, 273 GB/s LPDDR5X), gated W4A8-MX prefill runs
        # the split-materialized phase kernels where source_tile_m=128 uses
        # 3-stage M128xN64 / M128xK64 pipelines with dynamic valid-row narrowing
        # (16..128), halving expert-weight DRAM traffic relative to the 2-stage
        # M64 kernels and avoiding M16 weight re-streaming on compact-N64.
        w4a8_mx_m128_common = bool(
            device is not None
            and query.quant_mode == "w4a8_mx"
            and query.source_format == "fp4_e8m0_k32"
            and query.activation in {"silu", SITU}
            and query.io_dtype == "bfloat16"
            and query.output_layout == "token"
            and not query.apply_router_weight_on_input
            and not query.split_fc1_scales
            and not query.collect_activation_amax
            and query.hidden_size % 256 == 0
            and query.controls.get("dynamic_tile_mn") is None
            and query.controls.get("dynamic_work_source") != "ready_queue"
            and query.controls.get("dynamic_w4a8_repacked") is not False
        )
        sm121_w4a8_mx_m128_eligible = bool(
            w4a8_mx_m128_common
            and device.compute_capability == (12, 1)
            and query.intermediate_size % 32 == 0
            and not (
                query.csf_inline_scales
                and compact_n64_pipeline
                and query.activation == "silu"
            )
            and query.controls.get("dynamic_w4a8_materialized") is not False
            and query.controls.get("dynamic_w4a8_share_input") is not False
        )
        # Compact-N64 unconditionally runs the materialized shared-input repacked
        # pipeline, so dynamic_w4a8_materialized/share_input controls are inert
        # here and intermediate_size % 128 == 64 already implies % 32 == 0.
        sm120_compact_w4a8_mx_m128_eligible = bool(
            w4a8_mx_m128_common
            and device.compute_capability == (12, 0)
            and compact_n64_pipeline
            and not query.prequantized_input
        )
        if compact_n64_pipeline:
            # Larger compact launches use the split-materialized M16 kernels
            # through 128 tokens (including pre-quantized MXFP8 inputs). Wider
            # pre-quantized prefill batches use dense shared-input repacked
            # routing: M64 for moderate prefill densities and M128 (with exact
            # N64 Phase 1 and K64 Phase 2) once average expert occupancy reaches
            # >= 48 rows. On SM120, wide BF16 compact-N64 prefill also promotes
            # to M128 once tokens >= 2048 (>= _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
            # for CSF bundles so full inline CSF stays off) and occupancy reaches
            # >= 32 rows/expert, avoiding ~2x M16 weight re-streaming under
            # untuned defaults. On SM121, M128 beats both M16 and M64 once
            # average expert occupancy reaches >= 16 routed rows/expert for both
            # BF16 and pre-quantized MXFP8 inputs, unless an explicit external
            # route plan request on BF16 input requires M16.
            keep_compact_m16_external_route_plan = bool(
                not query.prequantized_input
                and query.controls.get("dynamic_external_route_plan")
                and _dynamic_external_route_plan_supported(
                    quant_mode=query.quant_mode,
                    activation=query.activation,
                    routed_rows=query.routed_rows,
                    planned_tile_m=16,
                    dynamic_route_mode="grouped",
                    deterministic_output=bool(query.deterministic_output),
                    w4a8_n64_repacked=True,
                    prequantized_input=False,
                    work_source=query.controls.get("dynamic_work_source"),
                )
            )
            sm120_min_tokens = (
                _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
                if query.csf_inline_scales
                else 2048
            )
            if (
                sm121_w4a8_mx_m128_eligible
                and not keep_compact_m16_external_route_plan
                and query.num_tokens > 128
                and query.routed_rows >= 16 * query.num_experts
            ):
                dynamic_tile_m = 128
            elif (
                sm120_compact_w4a8_mx_m128_eligible
                and not keep_compact_m16_external_route_plan
                and query.num_tokens >= sm120_min_tokens
                and query.routed_rows >= 32 * query.num_experts
            ):
                dynamic_tile_m = 128
            elif query.prequantized_input and query.num_tokens > 128:
                dynamic_tile_m = (
                    128 if query.routed_rows >= 48 * query.num_experts else 64
                )
            else:
                dynamic_tile_m = 16
            dynamic_route_mode = "grouped"
        else:
            dynamic_n = _dynamic_kernel_intermediate_size(
                query.intermediate_size,
                query.quant_mode,
            )
            separate_w13_halves = _nvfp4_uses_separate_w13_halves(
                query.quant_mode,
                query.activation,
                dynamic_n,
                csf_inline_scales=query.csf_inline_scales,
            )
            dynamic_tile_m = _select_dynamic_tile_mn(
                query.routed_rows,
                dynamic_n,
                query.quant_mode,
                num_experts=query.num_experts,
                activation=query.activation,
                compute_capability=(
                    None if device is None else device.compute_capability
                ),
                separate_w13_halves=separate_w13_halves,
            )[0]
            if (
                query.quant_mode == "w4a8_nvfp4"
                and is_gated_moe_activation(query.activation)
                and query.hidden_size % 256 != 0
                and dynamic_tile_m in (16, 32)
            ):
                # Paired small-tile gated W4A8 FC2 requires hidden_size % 256 == 0.
                dynamic_tile_m = 64
            if query.prequantized_input and dynamic_tile_m == 16:
                dynamic_tile_m = 32
            if (
                query.prequantized_input
                and query.quant_mode == "w4a8_mx"
                and query.routed_rows >= 48 * query.num_experts
                and (device is None or device.compute_capability != (12, 1))
            ):
                dynamic_tile_m = 128
            if sm121_w4a8_mx_m128_eligible and dynamic_tile_m == 64:
                dynamic_tile_m = 128
            if str(
                query.source_format
            ).lower() == "trellismx" and dynamic_tile_m not in (16, 32):
                # w4a8_trellis builds monolithic tiles only up to M32 and M64/M128 only as the
                # split-materialized phase kernels, which procedural NPK never takes
                # (_w4a8_dynamic_materialized_enabled), so the large-prefill M64/M128 default
                # cannot be built for TrellisMX. Cap it at M32.
                dynamic_tile_m = 32
            dynamic_route_mode = (
                "grouped"
                if query.prequantized_input
                else _heuristic_dynamic_route_mode(
                    query,
                    device,
                    planned_tile_m=dynamic_tile_m,
                )
            )
    route_planner = "internal"
    if (
        backend == "dynamic"
        and query.prequantized_input
        and query.quant_mode == "w4a8_mx"
        and query.output_layout == "token"
        and (
            query.num_tokens < 4096
            or (
                (
                    capability == (12, 0)
                    or (capability == (12, 1) and dynamic_tile_m == 128)
                )
                and query.csf_inline_scales
                and query.activation != CLAMPED_RELU2
            )
        )
        and _dynamic_external_route_plan_supported(
            quant_mode=query.quant_mode,
            activation=query.activation,
            routed_rows=query.routed_rows,
            planned_tile_m=dynamic_tile_m,
            dynamic_route_mode=dynamic_route_mode,
            deterministic_output=bool(query.deterministic_output),
            w4a8_n64_repacked=bool(
                query.source_format == "fp4_e8m0_k32"
                and query.intermediate_size % 128 == 64
                and is_gated_moe_activation(query.activation)
            ),
            prequantized_input=True,
            work_source=query.controls.get("dynamic_work_source"),
        )
    ):
        route_planner = "triton"
    elif (
        backend == "dynamic"
        and capability == (12, 0)
        and query.quant_mode == "nvfp4"
        and query.output_layout == "token"
        and _dynamic_external_route_plan_supported(
            quant_mode=query.quant_mode,
            activation=query.activation,
            routed_rows=query.routed_rows,
            planned_tile_m=dynamic_tile_m,
            dynamic_route_mode=dynamic_route_mode,
            deterministic_output=bool(query.deterministic_output),
        )
    ):
        route_planner = "triton"
    max_active_clusters = None
    micro_fc1_tile_n = 128
    if (
        backend == "micro"
        and capability == (12, 1)
        and query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 64
        and query.activation == "silu"
    ):
        if device is not None and device.sm_count > 0:
            sms = device.sm_count
        elif torch.cuda.is_available():
            sms = get_active_sm_count(torch.device("cuda"))
        else:
            sms = 48
        if query.num_tokens == 1:
            # Single-wave uncoalesced tile_n=64 launch (min_blocks_per_mp=4).
            max_active_clusters = sms
        elif query.num_tokens <= 8:
            # Yields sms // 2 (2 CTAs/SM) on even SM counts and sms (4 CTAs/SM)
            # on odd SM counts so (mac * 4) % sms == 0 on 1..3-wave decode.
            max_active_clusters = max(1, sms // math.gcd(sms, 2))
        else:
            quarter = max(1, sms // 4)
            half = max(1, sms // 2)
            if query.num_tokens < 12:
                if 4 * quarter >= sms:
                    max_active_clusters = quarter
                elif 32 <= sms <= 64:
                    max_active_clusters = 16
                else:
                    max_active_clusters = half
            elif query.num_tokens <= 48:
                if 32 <= sms <= 64:
                    max_active_clusters = 16
                elif sms < 32:
                    max_active_clusters = half
                else:
                    max_active_clusters = quarter if 4 * quarter >= sms else half
            else:
                max_active_clusters = half
        micro_fc1_tile_n = 64
    return MoeDecodeConfig(
        backend=backend,
        route_planner=route_planner,
        max_active_clusters=max_active_clusters,
        dynamic_tile_m=dynamic_tile_m,
        dynamic_route_mode=dynamic_route_mode,
        w4a16_route_mode=None,
        micro_fc1_tile_n=micro_fc1_tile_n,
    )


def _dynamic_task_geometry(
    E: int,
    n: int,
    routed_rows: int,
    tile_m: int = _LEVEL_TILE_M,
    tile_n: int = _LEVEL_TILE_N,
) -> tuple[int, int, int]:
    routed_rows = max(1, routed_rows)
    base_m_tiles = align_up(routed_rows, tile_m) // tile_m
    # At most one new physical tile is introduced per active expert beyond the
    # first, and the routed workload cannot touch more experts than routed rows.
    active_expert_upper_bound = min(E, routed_rows)
    max_m_tiles = max(1, base_m_tiles + active_expert_upper_bound - 1)
    gate_tile_cnt = max(1, (n + tile_n - 1) // tile_n)
    slice_groups = max(
        1, (gate_tile_cnt + _DYNAMIC_SLICE_CHUNK - 1) // _DYNAMIC_SLICE_CHUNK
    )
    max_tasks = max_m_tiles * slice_groups
    return max_m_tiles, gate_tile_cnt, max_tasks


def _refresh_dynamic_workspace_scales(
    workspace: TPDynamicWorkspace,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    *,
    input_scales_static: bool,
    force: bool = False,
) -> None:
    a1_src_ptr = a1_gscale.data_ptr()
    a2_src_ptr = a2_gscale.data_ptr()
    # Canonical per-expert vectors can be consumed directly. Their owner stays
    # alive through the binding, and live value updates need no staging copy.
    if (
        workspace.input_gs.data_ptr() == a1_src_ptr
        and workspace.down_input_scale.data_ptr() == a2_src_ptr
    ):
        workspace.input_gs_src_ptr = a1_src_ptr
        workspace.down_input_scale_src_ptr = a2_src_ptr
        return
    if (
        force
        or not input_scales_static
        or workspace.input_gs_src_ptr != a1_src_ptr
        or workspace.down_input_scale_src_ptr != a2_src_ptr
    ):
        workspace.input_gs.copy_(a1_gscale.expand(workspace.weight_E))
        workspace.down_input_scale.copy_(a2_gscale.expand(workspace.weight_E))
        workspace.input_gs_src_ptr = a1_src_ptr if input_scales_static else 0
        workspace.down_input_scale_src_ptr = a2_src_ptr if input_scales_static else 0


def _packed_input_binding_views(
    *,
    packed_input: torch.Tensor,
    packed_input_scale: torch.Tensor,
) -> _PackedInputBindingViews:
    sf_dtype = cutlass.Float8E4M3FN
    # Keep as uint8: the float4 element type is conveyed to CUTLASS via
    # _gptr / compile-time dtype, and dlpack does not support float4.
    return _PackedInputBindingViews(
        packed_a_view=packed_input.permute(1, 2, 0),
        packed_a_flat=packed_input.view(-1),
        scale_flat=packed_input_scale.view(-1),
        sfa_ptr=make_ptr(
            sf_dtype,
            packed_input_scale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        packed_a_storage_ptr=make_ptr(
            cutlass.Uint8,
            packed_input.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
    )


def _finalize_workspace_views(workspace: TPMoEWorkspace) -> None:
    views = _packed_input_binding_views(
        packed_input=workspace.packed_input,
        packed_input_scale=workspace.packed_input_scale,
    )
    workspace.packed_a_view = views.packed_a_view
    workspace.packed_a_flat = views.packed_a_flat
    workspace.scale_flat = views.scale_flat
    workspace.sfa_ptr = views.sfa_ptr
    workspace.packed_a_storage_ptr = views.packed_a_storage_ptr


def _build_tp_moe_fp4_binding_from_views(
    *,
    plan: _TPCoreWorkspacePlan,
    execution_plan: TPMoEPlan,
    tensors: Dict[str, torch.Tensor],
    a: torch.Tensor,
    a_scales: torch.Tensor | None = None,
    experts: B12XFP4ExpertWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool = False,
    output: torch.Tensor | None = None,
    input_scales_static: bool = False,
    fast_math: bool | None = None,
    quant_mode: str | None = None,
    decode_config: MoeDecodeConfig | None = None,
    unit_scale_contract: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    activation_amax: torch.Tensor | None = None,
    layer_idx: int | None = None,
    route_expert_map: torch.Tensor | None = None,
    output_expert_map: torch.Tensor | None = None,
    fused_launch: object | None = None,
    topk_sum_launch: object | None = None,
    route_pack_launches: object | None = None,
    a4_prefill_launches: object | None = None,
    precomputed_cta_counts: bool = False,
) -> TPMoEFP4Binding:
    if not isinstance(experts, B12XFP4ExpertWeights):
        raise TypeError("experts must come from prepare_b12x_fp4_moe_weights")
    if a.ndim != 2:
        raise ValueError(
            f"expected input activations with rank 2, got {tuple(a.shape)}"
        )
    if topk_weights.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError("topk_weights and topk_ids must be rank-2 tensors")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "topk_weights and topk_ids shape mismatch: "
            f"{tuple(topk_weights.shape)} vs {tuple(topk_ids.shape)}"
        )
    if topk_ids.shape[0] != a.shape[0]:
        raise ValueError(
            f"routing batch mismatch: expected {a.shape[0]}, got {topk_ids.shape[0]}"
        )

    source_format = experts.source_format
    quant_mode = _normalize_quant_mode_for_source(
        quant_mode if quant_mode is not None else plan.quant_mode,
        source_format,
    )
    unit_scale_contract = bool(unit_scale_contract and quant_mode == "w4a16")
    activation = experts.activation
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation,
        relu2_clamp_scale,
    )
    w13_layout = experts.w13_layout
    _validate_fp4_source_format_for_quant_mode(
        source_format=source_format,
        quant_mode=quant_mode,
    )
    if quant_mode != plan.quant_mode:
        raise ValueError(
            f"scratch plan quant_mode={plan.quant_mode!r} cannot bind "
            f"quant_mode={quant_mode!r}"
        )
    plan_activation = activation
    if quant_mode != "w4a16":
        plan_activation = _get_activation_kernel_spec(
            activation,
            quant_mode=quant_mode,
        ).activation
    if plan_activation != plan.activation:
        raise ValueError(
            f"scratch plan activation={plan.activation!r} cannot bind "
            f"activation={activation!r}"
        )
    if (
        swiglu_limit != plan.swiglu_limit
        or swiglu_clamp_after_silu != plan.swiglu_clamp_after_silu
        or swiglu_alpha != plan.swiglu_alpha
        or swiglu_beta != plan.swiglu_beta
        or relu2_clamp_scale != plan.relu2_clamp_scale
    ):
        raise ValueError(
            "scratch plan activation params do not match binding params: "
            f"planned=(limit={plan.swiglu_limit}, alpha={plan.swiglu_alpha}, "
            f"beta={plan.swiglu_beta}, relu2_clamp_scale={plan.relu2_clamp_scale}), "
            f"binding=(limit={swiglu_limit}, alpha={swiglu_alpha}, "
            f"beta={swiglu_beta}, relu2_clamp_scale={relu2_clamp_scale})"
        )

    m, k = map(int, a.shape)
    _prepared_payload_for_runtime(
        experts,
        quant_mode=quant_mode,
        source_format=source_format,
        activation=activation,
        w13_layout=w13_layout,
        dtype=plan.dtype if a_scales is not None else a.dtype,
        hidden_size=k,
    )
    num_topk = int(topk_ids.shape[1])
    weight_E = experts.num_experts
    n = experts.intermediate_size
    if k != plan.k:
        raise ValueError(f"scratch plan K={plan.k} cannot bind input K={k}")
    if num_topk != plan.num_topk:
        raise ValueError(
            f"scratch plan top-k={plan.num_topk} cannot bind top-k={num_topk}"
        )
    if weight_E != plan.weight_E:
        raise ValueError(
            f"scratch plan weight_E={plan.weight_E} cannot bind weight_E={weight_E}"
        )
    if n != plan.n:
        raise ValueError(f"scratch plan N={plan.n} cannot bind N={n}")
    if m * num_topk > plan.routed_rows:
        raise ValueError(
            f"scratch plan routed-row capacity {plan.routed_rows} cannot bind "
            f"{m * num_topk} routed rows"
        )
    if output_expert_map is not None and not plan.full_rotation:
        raise ValueError("output_expert_map requires a full-rotation Trellis plan")
    if route_expert_map is not None and plan.implementation != "w4a16":
        raise ValueError("route_expert_map is only supported for W4A16 plans")
    for name, expert_map in (
        ("route_expert_map", route_expert_map),
        ("output_expert_map", output_expert_map),
    ):
        if expert_map is None:
            continue
        if (
            expert_map.dtype != torch.int32
            or expert_map.device != a.device
            or tuple(expert_map.shape) != (plan.route_E,)
            or not expert_map.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous int32[{plan.route_E}] on {a.device}"
            )
    output_cast_target = None
    if plan.full_rotation:
        if topk_weights.dtype != torch.float32:
            raise TypeError("full-rotation Trellis topk_weights must be float32")
        if topk_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("full-rotation Trellis topk_ids must be int32 or int64")
        if output is None:
            output = tensors["full_rotation_output"][:m]
        elif (
            output.device != a.device
            or output.ndim != 2
            or tuple(output.shape)
            not in {(m, k), tuple(tensors["full_rotation_output"].shape)}
            or not output.is_contiguous()
            or output.dtype not in {torch.float32, a.dtype}
        ):
            raise ValueError(
                "full-rotation Trellis output must be a contiguous live or "
                "capacity buffer in FP32 or the input dtype on the input device"
            )
        if output.dtype == a.dtype:
            desired_out_dtype = _w4a16_element_dtype(output.dtype)
            if (
                topk_sum_launch is None
                or getattr(topk_sum_launch, "output_dtype", None) == desired_out_dtype
            ):
                output = output[:m]
            else:
                output_cast_target = output[:m]
                output = tensors["full_rotation_output"][:m]
        else:
            output = output[:m]
        # The persistent fused kernel uses this scratch for grid-barrier state.
        # Unlike the ordinary W4A16 prepared object, this arena is caller-owned
        # and may contain arbitrary bytes on its first bind. Record one zero-fill
        # in the same stream as the launch; when bind occurs during CUDA graph
        # capture the initialization is replayed with the graph as required.
        tensors["kernel_workspace"].zero_()

    if (
        not plan.raw_routes
        and "route_output" in tensors
        and tensors["route_output"].dtype == torch.float32
    ):
        experts._check_m1_fp32_atomic_scales()
    common_kwargs = dict(
        a=a,
        a_scales=a_scales,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        implementation=plan.implementation,
        state_E=plan.state_E,
        weight_E=plan.weight_E,
        max_rows=plan.max_rows,
        k=plan.k,
        n=plan.n,
        num_topk=plan.num_topk,
        device=plan.device,
        dtype=plan.dtype,
        execution_plan=execution_plan,
        apply_router_weight_on_input=bool(apply_router_weight_on_input),
        output=output,
        output_cast_target=output_cast_target,
        input_scales_static=bool(input_scales_static),
        fast_math=fast_math,
        quant_mode=quant_mode,
        decode_config=decode_config,
        deterministic_output=plan.deterministic_output,
        unit_scale_contract=unit_scale_contract,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        activation_amax=activation_amax,
        layer_idx=layer_idx,
        precomputed_cta_counts=bool(precomputed_cta_counts),
    )
    if plan.implementation == "w4a16":
        return TPMoEFP4Binding(
            **common_kwargs,
            routed_rows_capacity=plan.routed_rows,
            intermediate_cache13=tensors["intermediate_cache13"],
            intermediate_cache2=tensors["intermediate_cache2"],
            prefill_sum_accum=tensors.get("prefill_sum_accum"),
            fc1_c_tmp=tensors["fc1_c_tmp"],
            fc2_c_tmp=tensors["fc2_c_tmp"],
            packed_route_indices=tensors["packed_route_indices"],
            block_expert_ids=tensors["block_expert_ids"],
            packed_route_count=tensors["packed_route_count"],
            expert_offsets=tensors["expert_offsets"],
            expert_counts=tensors.get("expert_counts"),
            rotation_a_gate=tensors.get("rotation_a_gate"),
            rotation_a_up=(
                tensors.get("rotation_a_gate")
                if plan.intermediate_hadamard
                else tensors.get("rotation_a_up")
            ),
            kernel_workspace=tensors.get("kernel_workspace"),
            route_block_size_m=plan.route_block_size_m,
            route_expert_map=route_expert_map,
            output_expert_map=output_expert_map,
            fused_launch=fused_launch,
            topk_sum_launch=topk_sum_launch,
            route_pack_launches=route_pack_launches,
            a4_prefill_launches=a4_prefill_launches,
        )

    if plan.implementation == "micro":
        view_kwargs = _packed_input_binding_views(
            packed_input=tensors["packed_input"],
            packed_input_scale=tensors["packed_input_scale"],
        )
        return TPMoEFP4Binding(
            **common_kwargs,
            row_counts=tensors["row_counts"],
            token_map=tensors["token_map"],
            token_weights=tensors["token_weights"],
            packed_input=tensors["packed_input"],
            packed_input_scale=tensors["packed_input_scale"],
            barrier_count=tensors["barrier_count"],
            barrier_epoch=tensors["barrier_epoch"],
            routed_rows_capacity=plan.routed_rows,
            packed_a_view=view_kwargs.packed_a_view,
            sfa_ptr=view_kwargs.sfa_ptr,
            packed_a_flat=view_kwargs.packed_a_flat,
            scale_flat=view_kwargs.scale_flat,
            packed_a_storage_ptr=view_kwargs.packed_a_storage_ptr,
            active_expert_count=tensors["active_expert_count"],
            weight_expert_ids=tensors["weight_expert_ids"],
            global_to_local_expert=tensors["global_to_local_expert"],
            compact_topk_ids=tensors["compact_topk_ids"],
            micro_intermediate=tensors["micro_intermediate"],
        )

    if plan.implementation == "dynamic":
        if plan.dynamic_physical_tiles is None or plan.dynamic_task_capacity is None:
            raise RuntimeError("dynamic TP MoE binding plan is missing capacities")
        direct_scales = all(
            scale.dtype == torch.float32
            and scale.device == a.device
            and scale.numel() == plan.weight_E
            and scale.is_contiguous()
            for scale in (experts.a1_gscale, experts.a2_gscale)
        )
        # Bind maps views only. Scalar/strided scales are expanded into the
        # caller's scratch by the run-time refresh before their consumer.
        input_gs = (
            experts.a1_gscale.view(plan.weight_E)
            if direct_scales
            else tensors["input_gs"]
        )
        down_input_scale = (
            experts.a2_gscale.view(plan.weight_E)
            if direct_scales
            else tensors["down_input_scale"]
        )
        view_kwargs = _packed_input_binding_views(
            packed_input=tensors["packed_input"],
            packed_input_scale=tensors["packed_input_scale"],
        )
        return TPMoEFP4Binding(
            **common_kwargs,
            row_counts=tensors["row_counts"],
            token_map=tensors["token_map"],
            token_weights=tensors["token_weights"],
            packed_input=tensors["packed_input"],
            packed_input_scale=tensors["packed_input_scale"],
            barrier_count=tensors["barrier_count"],
            barrier_epoch=tensors["barrier_epoch"],
            routed_rows_capacity=plan.routed_rows,
            packed_a_view=view_kwargs.packed_a_view,
            sfa_ptr=view_kwargs.sfa_ptr,
            packed_a_flat=view_kwargs.packed_a_flat,
            scale_flat=view_kwargs.scale_flat,
            packed_a_storage_ptr=view_kwargs.packed_a_storage_ptr,
            physical_tiles_capacity=plan.dynamic_physical_tiles,
            task_capacity=plan.dynamic_task_capacity,
            route_output=tensors["route_output"],
            materialized_intermediate=tensors["materialized_intermediate"],
            expert_write_rows=tensors["expert_write_rows"],
            expert_tile_base=tensors["expert_tile_base"],
            input_gs=input_gs,
            down_input_scale=down_input_scale,
            pair_head=tensors["pair_head"],
            producers_done_count=tensors["producers_done_count"],
            all_work_published=tensors["all_work_published"],
            task_head=tensors["task_head"],
            task_tail=tensors["task_tail"],
            task_ready=tensors["task_ready"],
            task_expert=tensors["task_expert"],
            task_m_tile=tensors["task_m_tile"],
            task_slice_begin=tensors["task_slice_begin"],
            task_slice_count=tensors["task_slice_count"],
            task_valid_rows=tensors["task_valid_rows"],
            tile_write_count=tensors["tile_write_count"],
        )

    raise ValueError(
        f"unsupported TP MoE binding implementation {plan.implementation!r}"
    )


def _dtype_nbytes(dtype: torch.dtype) -> int:
    return dtype.itemsize


def _tensor_numel(shape: Tuple[int, ...]) -> int:
    numel = 1
    for dim in shape:
        numel *= dim
    return numel


def _dynamic_packed_input_shapes(
    *,
    quant_mode: str,
    source_format: str,
    activation: str,
    state_E: int,
    k: int,
    n: int,
    num_topk: int,
    routed_rows: int,
    dynamic_rows_padded: int,
    dynamic_tile_m: int,
    deterministic_output: bool,
    prequantized_input: bool = False,
    w4a8_repacked: bool = False,
) -> tuple[tuple[int, int, int], tuple[int, int]]:
    """Return `(packed_input_shape, packed_input_scale_shape)` for dynamic MoE."""
    is_w4a8 = _is_w4a8_quant_mode(quant_mode)
    # w4a8 and w6a8/w8a8 stage one E4M3 byte per activation element; nvfp4
    # packs two FP4 elements per byte.
    packed_input_cols = (
        k if (is_w4a8 or quant_mode in _MX_BYTE_CONTAINER_QUANT_MODES) else k // 2
    )
    if is_w4a8 and prequantized_input:
        # Prequantized W4A8 consumes caller-supplied MXFP8 activations and
        # scales directly without writing packed_a_storage or scale_storage.
        # Retain 16-byte aligned minimal sentinels so binding views and any
        # unused TMA descriptors hold valid addresses.
        return (1, 1, 16), (1, 16)
    if is_w4a8:
        # W4A8 stores plain row-major UE8M0 K/32 activation scales (1 byte per
        # 32 elements), not 128-row swizzled NVFP4 K/16 atoms.
        w4a8_scale_cols = _activation_scale_cols_pad(k, quant_mode)
        w4a8_n64_repacked = bool(
            w4a8_repacked
            and quant_mode == "w4a8_mx"
            and source_format == "fp4_e8m0_k32"
            and is_gated_moe_activation(activation)
            and int(n) % 128 == 64
        )
        token_capacity = max(
            1,
            (int(routed_rows) + max(1, int(num_topk)) - 1) // max(1, int(num_topk)),
        )
        w4a8_share_input = w4a8_n64_repacked
        w4a8_materialized = w4a8_n64_repacked
        if not w4a8_n64_repacked and w4a8_repacked and quant_mode == "w4a8_mx":
            w4a8_dense = _w4a8_dynamic_dense_candidate(
                quant_mode=quant_mode,
                activation=activation,
                routed_rows=routed_rows,
                num_experts=state_E,
                k=k,
                n=n,
                deterministic_output=deterministic_output,
                planned_tile_m=dynamic_tile_m,
            )
            w4a8_decode = _w4a8_dynamic_decode_candidate(
                quant_mode=quant_mode,
                activation=activation,
                routed_rows=routed_rows,
                num_experts=state_E,
                n=n,
                deterministic_output=deterministic_output,
                planned_tile_m=dynamic_tile_m,
            )
            w4a8_share_input = _env_flag(
                _DYNAMIC_W4A8_SHARE_INPUT_ENV,
                default=(w4a8_dense or w4a8_decode),
            )
            w4a8_materialized = _w4a8_dynamic_materialized_enabled(
                quant_mode=quant_mode,
                activation=activation,
                num_tokens=token_capacity,
                routed_rows=routed_rows,
                num_experts=state_E,
                k=k,
                n=n,
                w4a8_repacked=True,
                share_input_across_experts=w4a8_share_input,
                deterministic_output=deterministic_output,
                planned_tile_m=dynamic_tile_m,
            )
        # Materialized shared-input W4A8 writes one quantized row per input
        # token (indexed by token_idx in [0, num_tokens)) and gathers through
        # token_map in FC1, never indexing dynamic_rows_padded.
        w4a8_packed_rows = (
            token_capacity
            if (w4a8_share_input and w4a8_materialized)
            else dynamic_rows_padded
        )
        return (1, w4a8_packed_rows, packed_input_cols), (
            w4a8_packed_rows,
            w4a8_scale_cols,
        )
    cols_pad_k = _activation_scale_cols_pad(k, quant_mode)
    # NVFP4 scale addressing uses 128-row hardware SF atoms even when the
    # compute tile is M16/M32/M64.  The final partial atom therefore needs
    # physical storage through its full 128-row extent.
    dynamic_scale_rows = align_up(dynamic_rows_padded, 128)
    return (1, dynamic_rows_padded, packed_input_cols), (
        dynamic_scale_rows,
        cols_pad_k,
    )


# Tests may replace this private selector for an expanded NVFP4 arithmetic control.
def _m1_fp32_atomic_source(source_format: str) -> bool:
    return source_format == "nrv2"


def _m1_fp32_atomic_eligible(
    implementation,
    quant_mode,
    activation,
    source_format,
    routed_rows,
    num_topk,
    deterministic_output,
    materialize_intermediate=False,
) -> bool:
    return bool(
        implementation == "dynamic"
        and quant_mode == "nvfp4"
        and activation == "relu2"
        and _m1_fp32_atomic_source(source_format)
        and num_topk > 0
        and routed_rows == num_topk
        and not deterministic_output
        and not materialize_intermediate
    )


def _plan_core_workspace(
    implementation: str,
    quant_mode: str,
    state_E: int,
    weight_E: int,
    k: int,
    n: int,
    num_topk: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    routed_rows: int,
    max_rows: int,
    activation: str = "silu",
    dynamic_physical_tiles: int | None = None,
    dynamic_task_capacity: int | None = None,
    dynamic_tile_m: int | None = None,
    dynamic_tile_n: int | None = None,
    dynamic_route_mode: str | None = None,
    separate_w13_halves: bool | None = None,
    nvfp4_materialize_intermediate: bool = False,
    nvfp4_decode_tc: bool = False,
    nvfp4_decode_tc_chunk_groups: int = 1,
    nvfp4_decode_tc_tokens: int | None = None,
    micro_intermediate_min_nbytes: int = 0,
    prequantized_input: bool = False,
    w4a8_repacked: bool = False,
    source_format: str = "modelopt_nvfp4",
    w13_layout: str = "w13",
    w4a16_weight_layout: str | None = None,
    w4a16_scale_format: str | None = None,
    route_num_experts: int | None = None,
    w4a16_block_size_m: int | None = None,
    w4a16_prefill_fused_sum: bool | None = None,
    trellis_bits: int | float = 3,
    trellis_tile_config: tuple[int, int, int, int] | None = None,
    trellis_pair_kinds: frozenset[str] | None = None,
    trellis_tier_bits: tuple[int | float, ...] | None = None,
    trellis_codebook: str | None = None,
    intermediate_hadamard: bool = False,
    projection_mixed_trellis: bool = False,
    exl3_roofline: bool | None = None,
    exl3_prefill_mode: str | None = None,
    w4a16_fast_math: bool = True,
    w4a16_a4_prefill_terms: int | None = None,
    apply_router_weight_on_input: bool = False,
    collect_activation_amax: bool = False,
    deterministic_output: bool = False,
    raw_routes: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
) -> _TPCoreWorkspacePlan:
    """Size every scratch buffer the selected MoE implementation needs for this
    geometry.
    """
    source_format = _normalize_fp4_source_format(source_format)
    quant_mode = _normalize_quant_mode_for_source(quant_mode, source_format)
    activation = normalize_moe_activation(activation)
    raw_deterministic_output = bool(deterministic_output)
    deterministic_output = bool(deterministic_output and implementation == "dynamic")
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation,
        relu2_clamp_scale,
    )
    if implementation == "w4a16":
        from b12x.moe._shared.kernels.w4a16.host import (
            max_packed_route_slots,
            packed_gemm_scratch_elements,
            prefill_fused_sum_eligible,
            route_block_sizes_for_capacity,
            select_route_block_size_m,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.config import (
            _MAX_DIRECT_TOPK_ROUTE_M,
            _TC_DECODE_MAX_M,
        )
        from b12x.moe._shared.kernels.w4a16.kernel.direct_launch import (
            _small_m_direct_supported,
        )

        w13_layout = _normalize_w13_layout(w13_layout)
        scale_format = (
            _normalize_w4a16_scale_format(w4a16_scale_format)
            if w4a16_scale_format is not None
            else _w4a16_scale_format_for_source(source_format)
        )
        weight_layout = (
            _normalize_w4a16_weight_layout(w4a16_weight_layout)
            if w4a16_weight_layout is not None
            else _w4a16_weight_layout_for_source(
                source_format,
                hidden_size=k,
                intermediate_size=n,
            )
        )
        requested_route_E = int(route_num_experts or weight_E)
        full_rotation = weight_layout == "trellis_t256"
        # Route metadata must address every physical weight and every global
        # router ID accepted through route_expert_map.
        route_E = max(int(weight_E), requested_route_E)
        if full_rotation:
            if source_format not in _TRELLIS_SOURCE_FORMATS:
                raise ValueError(
                    "trellis_t256 workspace requires a trellis source format"
                )
            if int(k) % 128 != 0 or int(n) % 128 != 0:
                raise ValueError(
                    "full-rotation Trellis requires hidden and intermediate "
                    "dimensions divisible by 128"
                )
            try:
                trellis_bits = normalize_trellis_bits(
                    trellis_bits, allowed=TRELLIS256_BITS
                )
            except ValueError as exc:
                raise ValueError(
                    f"trellis_bits must be one of {TRELLIS256_BITS}, got {trellis_bits!r}"
                ) from exc
            trellis_tile_config = trellis_tile_config or (
                (64, 256, 64, 256)
                if (int(k) % 256 == 0 and int(n) % 256 == 0)
                else (64, 128, 64, 128)
            )
            if trellis_pair_kinds and (
                trellis_bits != 3 or is_half_bit_trellis(trellis_bits) or int(n) != 256
            ):
                raise ValueError(
                    "per-expert-pair exl3 extents require n=256 and trellis_bits=3"
                )
        if projection_mixed_trellis:
            from b12x.moe.fused_moe.trellis import resolve_mixed_trellis_tiers

            if not full_rotation or trellis_codebook not in ("mcg", "mul1"):
                raise ValueError(
                    "projection-mixed Trellis requires native MCG or MUL1 weights"
                )
            if activation not in ("silu", "relu2", "clamped_relu2"):
                raise NotImplementedError(
                    "projection-mixed Trellis execution requires silu, relu2, or clamped_relu2"
                )
            if apply_router_weight_on_input:
                raise NotImplementedError(
                    "projection-mixed Trellis does not apply router weights on input"
                )
            if intermediate_hadamard:
                raise ValueError(
                    "projection-mixed Trellis does not support an expert transform"
                )
            if route_E != int(weight_E):
                raise NotImplementedError(
                    "projection-mixed Trellis currently requires the route and "
                    "weight expert namespaces to match"
                )
            if int(weight_E) > 65536:
                raise ValueError(
                    "projection-mixed Trellis supports at most 65536 experts"
                )
            resolved_tiers = resolve_mixed_trellis_tiers(
                trellis_codebook, trellis_tier_bits
            )
            impl_name = (
                "trellis_mixed4" if len(resolved_tiers) == 4 else "trellis_mixed3"
            )
            is_gated = is_gated_moe_activation(activation)
            routed_capacity = max(int(routed_rows), 1)
            topk = max(int(num_topk), 1)
            token_capacity = (routed_capacity + topk - 1) // topk
            block_size_m = (
                int(w4a16_block_size_m)
                if w4a16_block_size_m is not None
                else select_route_block_size_m(token_capacity, topk, route_E)
            )
            max_mixed_bsm = mixed_trellis_max_route_block_size(
                resolved_tiers, default=_PROJECTION_MIXED_TRELLIS_MAX_ROUTE_BLOCK_SIZE
            )
            block_size_m = min(block_size_m, max_mixed_bsm)
            route_slots_capacity = max_packed_route_slots(
                routed_capacity,
                block_size_m,
                route_E,
            )
            route_blocks_capacity = (
                route_slots_capacity + block_size_m - 1
            ) // block_size_m
            sms = max(1, int(get_active_sm_count(device)))
            fc1_cols = _activation_w1_rows(activation, int(n))
            tensor_specs = (
                _TensorAllocSpec(
                    "intermediate_cache13",
                    (routed_capacity * fc1_cols,),
                    torch.float16,
                ),
                _TensorAllocSpec(
                    "intermediate_cache2",
                    (routed_capacity * int(n),),
                    torch.float16,
                ),
                _TensorAllocSpec(
                    "fc1_c_tmp",
                    (
                        packed_gemm_scratch_elements(
                            size_n=fc1_cols,
                            route_slots=route_slots_capacity,
                            moe_block_size=block_size_m,
                            sms=sms,
                        ),
                    ),
                    torch.float32,
                ),
                _TensorAllocSpec(
                    "fc2_c_tmp",
                    (
                        packed_gemm_scratch_elements(
                            size_n=int(k),
                            route_slots=route_slots_capacity,
                            moe_block_size=block_size_m,
                            sms=sms,
                        ),
                    ),
                    torch.float32,
                ),
                _TensorAllocSpec(
                    "packed_route_indices", (route_slots_capacity,), torch.int32
                ),
                _TensorAllocSpec(
                    "block_expert_ids", (route_blocks_capacity,), torch.int32
                ),
                _TensorAllocSpec("packed_route_count", (1,), torch.int32),
                _TensorAllocSpec("expert_offsets", (route_E + 1,), torch.int32),
                _TensorAllocSpec("expert_counts", (route_E,), torch.int32),
                _TensorAllocSpec(
                    "full_rotation_output",
                    (token_capacity, int(k)),
                    torch.float32,
                ),
                _TensorAllocSpec(
                    "rotation_a_gate",
                    (routed_capacity, int(k)),
                    torch.float16,
                ),
                *(
                    (
                        _TensorAllocSpec(
                            "rotation_a_up",
                            (routed_capacity, int(k)),
                            torch.float16,
                        ),
                    )
                    if is_gated
                    else ()
                ),
                _TensorAllocSpec(
                    "kernel_workspace",
                    (sms * 4 + 2,),
                    torch.int32,
                    init="zeros",
                ),
            )
            return _TPCoreWorkspacePlan(
                implementation=impl_name,
                quant_mode=quant_mode,
                activation=activation,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                relu2_clamp_scale=relu2_clamp_scale,
                state_E=state_E,
                weight_E=weight_E,
                route_E=route_E,
                routed_rows=routed_capacity,
                max_rows=max(max_rows, routed_capacity),
                k=k,
                n=n,
                num_topk=num_topk,
                device=device,
                dtype=dtype,
                deterministic_output=False,
                full_rotation=True,
                projection_mixed_trellis=True,
                trellis_bits=3,
                trellis_tile_config=trellis_tile_config or (128, 128, 128, 128),
                trellis_tier_bits=resolved_tiers,
                trellis_codebook=trellis_codebook,
                intermediate_hadamard=False,
                route_block_size_m=block_size_m,
                planned_sms=sms,
                tensor_specs=tensor_specs,
            )
        if full_rotation and not projection_mixed_trellis:
            from b12x.moe._shared.kernels.exl3_roofline_launch import (
                exl3_roofline_eligible,
                exl3_roofline_prefill_mode,
                exl3_roofline_scratch_geometry,
            )

            if exl3_roofline_eligible(
                enabled=exl3_roofline,
                trellis_codebook=trellis_codebook,
                trellis_bits=trellis_bits,
                intermediate_hadamard=intermediate_hadamard,
                activation=activation,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                dtype=dtype,
                hidden_size=k,
                intermediate_size=n,
                weight_E=weight_E,
                route_E=route_E,
                apply_router_weight_on_input=apply_router_weight_on_input,
                collect_activation_amax=collect_activation_amax,
                raw_routes=raw_routes,
                fast_math=w4a16_fast_math,
                deterministic_output=raw_deterministic_output,
                device=device,
            ):
                resolved_prefill_mode = (
                    exl3_roofline_prefill_mode()
                    if exl3_prefill_mode is None
                    else exl3_prefill_mode
                )
                routed_capacity = max(int(routed_rows), 1)
                topk = max(int(num_topk), 1)
                token_capacity = (routed_capacity + topk - 1) // topk
                max_slots, max_blks, _, inter_words = exl3_roofline_scratch_geometry(
                    capacity_tokens=token_capacity,
                    top_k=topk,
                    hidden_size=int(k),
                    intermediate_size=int(n),
                    num_experts=route_E,
                    prefill_mode=resolved_prefill_mode,
                )
                tensor_specs = (
                    _TensorAllocSpec(
                        "x_rot_f16", (token_capacity, int(k)), torch.float16
                    ),
                    _TensorAllocSpec(
                        "a_scales", (token_capacity, int(k) // 32), torch.uint8
                    ),
                    _TensorAllocSpec("intermediate_u32", (inter_words,), torch.uint32),
                    _TensorAllocSpec(
                        "fc1_accum_f32",
                        (max(topk * 2 * int(n), int(k)),),
                        torch.float32,
                    ),
                    _TensorAllocSpec(
                        "y_rot_bf16", (token_capacity, int(k)), torch.bfloat16
                    ),
                    _TensorAllocSpec("packed_route_indices", (max_slots,), torch.int32),
                    _TensorAllocSpec("block_expert_ids", (max_blks,), torch.int32),
                    _TensorAllocSpec("packed_route_count", (1,), torch.int32),
                    _TensorAllocSpec("expert_offsets", (route_E + 1,), torch.int32),
                    _TensorAllocSpec("expert_counts", (route_E,), torch.int32),
                    _TensorAllocSpec(
                        "full_rotation_output",
                        (token_capacity, int(k)),
                        torch.float32,
                    ),
                )
                return _TPCoreWorkspacePlan(
                    implementation="exl3_roofline",
                    quant_mode=quant_mode,
                    activation=activation,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    state_E=state_E,
                    weight_E=weight_E,
                    route_E=route_E,
                    routed_rows=routed_capacity,
                    max_rows=max(max_rows, routed_capacity),
                    k=k,
                    n=n,
                    num_topk=num_topk,
                    device=device,
                    dtype=dtype,
                    deterministic_output=False,
                    full_rotation=True,
                    projection_mixed_trellis=False,
                    exl3_roofline=True,
                    exl3_prefill_mode=resolved_prefill_mode,
                    trellis_bits=trellis_bits,
                    trellis_tile_config=trellis_tile_config,
                    trellis_codebook=trellis_codebook,
                    intermediate_hadamard=True,
                    route_block_size_m=64 if token_capacity > 32 else 8,
                    tensor_specs=tensor_specs,
                )
        routed_capacity = max(int(routed_rows), 1)
        fc1_cols = _activation_w1_rows(activation, int(n))
        route_slots_capacity = 1
        route_blocks_capacity = 1
        fc1_c_tmp_elements = 1
        fc2_c_tmp_elements = 1
        sms = max(1, int(get_active_sm_count(device)))
        topk = max(int(num_topk), 1)
        token_capacity = (routed_capacity + topk - 1) // topk
        direct_route_slots_by_block: dict[int, int] = {}
        if weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}:
            direct_m_cap = _MAX_DIRECT_TOPK_ROUTE_M
            if dtype == torch.bfloat16 and (
                is_gated_moe_activation(activation)
                or (
                    weight_layout in (*BLOCK_CODECS, "nrv1", "nrv2")
                    and activation == "relu2"
                )
            ):
                direct_m_cap = _TC_DECODE_MAX_M
            for direct_m in range(1, min(token_capacity, direct_m_cap) + 1):
                direct_block_size = (
                    int(w4a16_block_size_m)
                    if w4a16_block_size_m is not None
                    else select_route_block_size_m(direct_m, topk, route_E)
                )
                direct_route_slots_by_block[direct_block_size] = max(
                    direct_route_slots_by_block.get(direct_block_size, 0),
                    direct_m * topk * direct_block_size,
                )
        block_sizes = (
            (int(w4a16_block_size_m),)
            if w4a16_block_size_m is not None
            else route_block_sizes_for_capacity(
                max_tokens=token_capacity,
                topk=topk,
                num_experts=route_E,
            )
        )
        for block_size in block_sizes:
            route_slots = max_packed_route_slots(
                routed_capacity,
                int(block_size),
                route_E,
            )
            scratch_route_slots = max(
                route_slots,
                direct_route_slots_by_block.get(int(block_size), 0),
            )
            route_blocks = (route_slots + int(block_size) - 1) // int(block_size)
            route_slots_capacity = max(route_slots_capacity, route_slots)
            route_blocks_capacity = max(route_blocks_capacity, route_blocks)
            fc1_c_tmp_elements = max(
                fc1_c_tmp_elements,
                packed_gemm_scratch_elements(
                    size_n=fc1_cols,
                    route_slots=scratch_route_slots,
                    moe_block_size=int(block_size),
                    sms=sms,
                    weight_layout=weight_layout,
                ),
            )
            fc2_c_tmp_elements = max(
                fc2_c_tmp_elements,
                packed_gemm_scratch_elements(
                    size_n=int(k),
                    route_slots=scratch_route_slots,
                    moe_block_size=int(block_size),
                    sms=sms,
                    weight_layout=weight_layout,
                ),
            )
        # Packed BF16 decode uses a direct top-k route for every supported
        # small-M shape. Unlike expert-packed routing, each routed row owns a
        # whole M block, so its GEMM scratch capacity is
        # ``m * topk * block_size``. This can exceed the expert-pack upper
        # bound when a compact tier has fewer experts than top-k (for example,
        # one kept expert with top-k=8). Frozen workspaces prewarm every
        # direct-decode shape up to their token capacity, so budget each exact
        # route geometry here as well.
        direct_decode_capacity = routed_capacity // max(int(num_topk), 1)
        if (
            weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
            and dtype == torch.bfloat16
            and is_gated_moe_activation(activation)
            and direct_decode_capacity >= 1
        ):
            for direct_m in range(
                1,
                min(direct_decode_capacity, _TC_DECODE_MAX_M) + 1,
            ):
                direct_block_size = (
                    int(w4a16_block_size_m)
                    if w4a16_block_size_m is not None
                    else select_route_block_size_m(
                        direct_m,
                        int(num_topk),
                        route_E,
                    )
                )
                direct_route_slots = direct_m * int(num_topk) * direct_block_size
                fc1_c_tmp_elements = max(
                    fc1_c_tmp_elements,
                    packed_gemm_scratch_elements(
                        size_n=fc1_cols,
                        route_slots=direct_route_slots,
                        moe_block_size=direct_block_size,
                        sms=sms,
                        weight_layout=weight_layout,
                    ),
                )
                fc2_c_tmp_elements = max(
                    fc2_c_tmp_elements,
                    packed_gemm_scratch_elements(
                        size_n=int(k),
                        route_slots=direct_route_slots,
                        moe_block_size=direct_block_size,
                        sms=sms,
                        weight_layout=weight_layout,
                    ),
                )
        intermediate_cache2_elements = routed_capacity * int(n)
        if weight_layout == "modelopt" and not full_rotation:
            intermediate_cache2_elements = max(
                intermediate_cache2_elements,
                min(token_capacity, 8) * int(num_topk) * align_up(int(n), 256),
            )
        direct_m = routed_capacity // max(int(num_topk), 1)
        if (
            not full_rotation
            and routed_capacity == direct_m * int(num_topk)
            and _small_m_direct_supported(
                m=direct_m,
                hidden_size=int(k),
                intermediate_size=int(n),
                num_experts=route_E,
                topk=int(num_topk),
                activation=activation,
                apply_router_weight_on_input=bool(apply_router_weight_on_input),
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                element_dtype=_w4a16_element_dtype(dtype),
                weight_layout=weight_layout,
                w13_layout=w13_layout,
                scale_format=scale_format,
                expert_map=None,
            )
        ):
            fc2_n_chunks = ((int(n) // 2) + 127) // 128
            direct_cache2_u32 = direct_m * fc2_n_chunks * 128 * int(num_topk)
            direct_cache2_nbytes = direct_cache2_u32 * _dtype_nbytes(torch.uint32)
            intermediate_cache2_elements = max(
                intermediate_cache2_elements,
                align_up(direct_cache2_nbytes, _dtype_nbytes(dtype))
                // _dtype_nbytes(dtype),
            )
        cache_dtype = torch.float16 if full_rotation else dtype
        use_prefill_fused_sum = prefill_fused_sum_eligible(
            dtype=dtype,
            m=token_capacity,
            full_rotation=full_rotation,
            weight_layout=weight_layout,
            collect_activation_amax=collect_activation_amax,
            enabled=w4a16_prefill_fused_sum,
        )
        intermediate_cache13_elements = (
            max(
                routed_capacity * fc1_cols,
                token_capacity * int(k),
            )
            if use_prefill_fused_sum
            else routed_capacity * fc1_cols
            if full_rotation
            else routed_capacity * max(fc1_cols, int(k))
        )
        if (
            w4a16_a4_prefill_terms is not None
            and not full_rotation
            and route_E == weight_E
            and not apply_router_weight_on_input
            and not collect_activation_amax
        ):
            from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
                a4_prefill_block_m,
                a4_prefill_scratch_bytes,
                a4_prefill_supported,
            )

            a4_block_m = a4_prefill_block_m(token_capacity, topk, route_E)
            # Keep small decode variants lean; A4 prefill scratch sizing applies at prefill route capacities.
            if routed_capacity >= a4_block_m and a4_prefill_supported(
                prepared_layout=weight_layout,
                scale_format=scale_format,
                activation=activation,
                swiglu_limit=swiglu_limit,
                dtype=dtype,
                hidden_size=int(k),
                intermediate_size=int(n),
            ):
                a4_cache2_nbytes = a4_prefill_scratch_bytes(
                    tokens=token_capacity,
                    topk=topk,
                    hidden_size=int(k),
                    intermediate_size=int(n),
                    num_experts=route_E,
                    terms=int(w4a16_a4_prefill_terms),
                    block_m=a4_block_m,
                )
                intermediate_cache2_elements = max(
                    intermediate_cache2_elements,
                    align_up(a4_cache2_nbytes, _dtype_nbytes(cache_dtype))
                    // _dtype_nbytes(cache_dtype),
                )
                intermediate_cache13_elements = max(
                    intermediate_cache13_elements,
                    routed_capacity * int(k),
                )
        tensor_specs = [
            _TensorAllocSpec(
                "intermediate_cache13",
                (intermediate_cache13_elements,),
                cache_dtype,
            ),
            _TensorAllocSpec(
                "intermediate_cache2",
                (intermediate_cache2_elements,),
                cache_dtype,
            ),
            _TensorAllocSpec("fc1_c_tmp", (fc1_c_tmp_elements,), torch.float32),
            _TensorAllocSpec("fc2_c_tmp", (fc2_c_tmp_elements,), torch.float32),
            _TensorAllocSpec(
                "packed_route_indices", (route_slots_capacity,), torch.int32
            ),
            _TensorAllocSpec("block_expert_ids", (route_blocks_capacity,), torch.int32),
            _TensorAllocSpec("packed_route_count", (1,), torch.int32),
            _TensorAllocSpec("expert_offsets", (route_E + 1,), torch.int32),
            _TensorAllocSpec("expert_counts", (route_E,), torch.int32),
        ]
        if use_prefill_fused_sum:
            tensor_specs.append(
                _TensorAllocSpec(
                    "prefill_sum_accum",
                    (token_capacity * int(k),),
                    torch.float32,
                )
            )
        if full_rotation:
            max_tokens = max(routed_capacity // max(int(num_topk), 1), 1)
            tensor_specs.extend(
                (
                    _TensorAllocSpec(
                        "full_rotation_output",
                        (max_tokens, int(k)),
                        torch.float32,
                    ),
                    _TensorAllocSpec(
                        "rotation_a_gate",
                        (routed_capacity, int(k)),
                        torch.float16,
                    ),
                    _TensorAllocSpec("kernel_workspace", (sms * 4 + 2,), torch.int32),
                )
            )
            if not intermediate_hadamard and _activation_w1_rows(activation, 1) == 2:
                tensor_specs.append(
                    _TensorAllocSpec(
                        "rotation_a_up",
                        (routed_capacity, int(k)),
                        torch.float16,
                    )
                )
        return _TPCoreWorkspacePlan(
            implementation=implementation,
            quant_mode=quant_mode,
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            state_E=state_E,
            weight_E=weight_E,
            route_E=route_E,
            routed_rows=routed_capacity,
            max_rows=max(max_rows, routed_capacity),
            k=k,
            n=n,
            num_topk=num_topk,
            device=device,
            dtype=dtype,
            deterministic_output=False,
            full_rotation=full_rotation,
            trellis_bits=trellis_bits,
            trellis_tile_config=trellis_tile_config,
            trellis_pair_kinds=trellis_pair_kinds,
            trellis_codebook=trellis_codebook,
            intermediate_hadamard=bool(intermediate_hadamard),
            route_block_size_m=w4a16_block_size_m,
            prefill_fused_sum_fp32=use_prefill_fused_sum,
            planned_sms=sms,
            tensor_specs=tuple(tensor_specs),
        )

    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)

    # Recipe-dependent A scale granularity: 16 for the FP4 recipes, 32 for the
    # MX recipes (see _activation_scale_cols_pad).
    cols_pad_k = _activation_scale_cols_pad(k, quant_mode)
    direct_micro_tokens = max(1, routed_rows // max(1, num_topk))
    direct_micro_k_supported = (
        k > 0
        and k % _NVFP4_BLOCK_SIZE == 0
        and k % 128 == 0
        and _direct_k_segments_supported(_direct_k_segments_for_k(k))
    )
    direct_micro_token_supported = 1 <= direct_micro_tokens <= _MICRO_MAX_TOKENS
    direct_micro_candidate = (
        implementation == "micro"
        and n % _NVFP4_BLOCK_SIZE == 0
        and direct_micro_k_supported
        and 0 < num_topk <= 32
        and weight_E > 0
        and routed_rows == direct_micro_tokens * num_topk
        and direct_micro_token_supported
    )
    if implementation == "dynamic":
        # Dynamic kernels use only slot 0 of barrier_count / barrier_epoch.
        barrier_slots = 1
    else:
        barrier_slots = max(1, routed_rows)
        if direct_micro_candidate:
            barrier_slots = max(barrier_slots, routed_rows + direct_micro_tokens * 16)
    common_specs = (
        _TensorAllocSpec("row_counts", (state_E,), torch.int32, init="zeros"),
        _TensorAllocSpec("barrier_count", (barrier_slots,), torch.int32, init="zeros"),
        _TensorAllocSpec("barrier_epoch", (barrier_slots,), torch.int32, init="zeros"),
    )
    if implementation == "micro":
        compact_micro = (
            quant_mode == "w4a8_mx"
            and source_format == "fp4_e8m0_k32"
            and n % 128 == 64
            and activation == "silu"
        )
        nvfp4_tc_micro = bool(nvfp4_decode_tc and quant_mode == "nvfp4")
        if compact_micro or nvfp4_tc_micro:
            # The compact and NVFP4 TC decode launches read `micro_intermediate`
            # and the caller's operands; the legacy packed-input route is unused.
            # Size those binding slots minimally instead of (routed_rows, routed_rows, k/2).
            micro_rows_pad_k = 1
            packed_input_shape = (1, 1, k // 2)
            token_map_shape = (1, 1)
            token_weights_shape = (1, 1)
        else:
            micro_rows_pad_k = align_up(max_rows, 128)
            packed_input_shape = (state_E, max_rows, k // 2)
            token_map_shape = (state_E, max_rows)
            token_weights_shape = (state_E, max_rows)
        packed_input_dtype = torch.uint8
        micro_intermediate_elements = state_E * n
        if nvfp4_tc_micro:
            from b12x.moe._shared.kernels.nvfp4_decode_tc import (
                nvfp4_decode_tc_scratch_nbytes,
            )

            micro_intermediate_elements = max(
                micro_intermediate_elements,
                (
                    nvfp4_decode_tc_scratch_nbytes(
                        direct_micro_tokens
                        if nvfp4_decode_tc_tokens is None
                        else nvfp4_decode_tc_tokens,
                        k,
                        n,
                        num_topk,
                        chunk_groups=nvfp4_decode_tc_chunk_groups,
                        num_experts=weight_E,
                    )
                    + 3
                )
                // 4,
            )
        if quant_mode == "w4a8_mx":
            # tiny_decode stages fp32 [routed_rows, w1_rows] FC1 sums here.
            micro_intermediate_elements = max(
                micro_intermediate_elements, max_rows * activation_spec.w1_rows(n)
            )
            if n % 128 == 0:
                # Trellis-native micro decode: per-token f16-pair
                # intermediate words plus the FC1 K-split scratch tail
                # (2*i_chunk floats and one arrival counter per base task,
                # i_chunk = 128). The workspace is zero-initialized and the
                # kernel restores the tail to zero after each use.
                micro_intermediate_elements = max(
                    micro_intermediate_elements,
                    direct_micro_tokens * num_topk * (n // 2)
                    + direct_micro_tokens * num_topk * (n // 128) * 257,
                )
            if (
                source_format == "fp4_e8m0_k32"
                and n % 128 == 64
                and activation == "silu"
            ):
                from b12x.moe._shared.kernels.w4a8_compact_micro import (
                    micro_scratch_nbytes,
                )

                micro_intermediate_elements = max(
                    micro_intermediate_elements,
                    (
                        micro_scratch_nbytes(
                            direct_micro_tokens,
                            k,
                            n,
                            num_topk,
                        )
                        + 3
                    )
                    // 4,
                )
        if direct_micro_candidate:
            fc2_n_chunks = (n // 2 + 127) // 128
            micro_intermediate_elements = max(
                micro_intermediate_elements,
                direct_micro_tokens * num_topk * k
                + direct_micro_tokens * num_topk * fc2_n_chunks * 128,
            )
        # Pool growth passes the retained scratch size so a grown workspace
        # still covers every previously warmed launch.
        micro_intermediate_elements = max(
            micro_intermediate_elements, (int(micro_intermediate_min_nbytes) + 3) // 4
        )
        return _TPCoreWorkspacePlan(
            implementation=implementation,
            quant_mode=quant_mode,
            activation=activation_spec.activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            state_E=state_E,
            weight_E=weight_E,
            route_E=weight_E,
            routed_rows=routed_rows,
            max_rows=max_rows,
            k=k,
            n=n,
            num_topk=num_topk,
            device=device,
            dtype=dtype,
            deterministic_output=False,
            tensor_specs=common_specs
            + (
                _TensorAllocSpec(
                    "token_map", token_map_shape, torch.int32, init="zeros"
                ),
                _TensorAllocSpec(
                    "token_weights", token_weights_shape, torch.float32, init="zeros"
                ),
                _TensorAllocSpec(
                    "packed_input", packed_input_shape, packed_input_dtype
                ),
                _TensorAllocSpec(
                    "packed_input_scale",
                    (state_E, micro_rows_pad_k, cols_pad_k),
                    torch.uint8,
                ),
                _TensorAllocSpec(
                    "active_expert_count", (1,), torch.int32, init="zeros"
                ),
                _TensorAllocSpec(
                    "weight_expert_ids", (state_E,), torch.int32, init="arange"
                ),
                _TensorAllocSpec("global_to_local_expert", (weight_E,), torch.int32),
                _TensorAllocSpec("compact_topk_ids", (routed_rows,), torch.int32),
                _TensorAllocSpec(
                    "micro_intermediate",
                    (micro_intermediate_elements,),
                    torch.float32,
                    init="zeros",
                ),
            ),
        )

    # Tile planner: must match the kernel's choice (keyed identically on the
    # workspace capacity) so the grouped task/scale scratch is sized correctly.
    dynamic_kernel_n = _dynamic_kernel_intermediate_size(n, quant_mode)
    dynamic_tile_m, selected_tile_n = _select_dynamic_tile_mn(
        routed_rows,
        dynamic_kernel_n,
        quant_mode,
        num_experts=state_E,
        activation=activation_spec.activation,
        planned_tile_m=dynamic_tile_m,
        separate_w13_halves=separate_w13_halves,
    )
    if dynamic_tile_n is not None and int(dynamic_tile_n) != selected_tile_n:
        raise ValueError(
            f"planned dynamic tile N={dynamic_tile_n} does not match "
            f"supported tile N={selected_tile_n}"
        )
    dynamic_tile_n = selected_tile_n
    if dynamic_physical_tiles is None or dynamic_task_capacity is None:
        dynamic_tiles, _, dynamic_max_tasks = _dynamic_task_geometry(
            state_E,
            dynamic_kernel_n,
            routed_rows,
            tile_m=dynamic_tile_m,
            tile_n=dynamic_tile_n,
        )
        if _dynamic_direct_routing_selected(
            route_mode=dynamic_route_mode or "grouped",
            quant_mode=quant_mode,
            activation=activation_spec.activation,
            routed_rows=routed_rows,
            num_experts=state_E,
            n=dynamic_kernel_n,
            deterministic_output=deterministic_output,
            planned_tile_m=dynamic_tile_m,
        ):
            direct_groups = max(
                1,
                (
                    (dynamic_kernel_n + dynamic_tile_n - 1) // dynamic_tile_n
                    + _DYNAMIC_SLICE_CHUNK
                    - 1
                )
                // _DYNAMIC_SLICE_CHUNK,
            )
            dynamic_tiles = max(dynamic_tiles, routed_rows)
            dynamic_max_tasks = max(dynamic_max_tasks, routed_rows * direct_groups)
    else:
        dynamic_tiles = dynamic_physical_tiles
        dynamic_max_tasks = dynamic_task_capacity
    dynamic_rows_padded = dynamic_tiles * dynamic_tile_m
    packed_input_shape, packed_input_scale_shape = _dynamic_packed_input_shapes(
        quant_mode=quant_mode,
        source_format=source_format,
        activation=activation_spec.activation,
        state_E=state_E,
        k=k,
        n=n,
        num_topk=num_topk,
        routed_rows=routed_rows,
        dynamic_rows_padded=dynamic_rows_padded,
        dynamic_tile_m=dynamic_tile_m,
        deterministic_output=deterministic_output,
        prequantized_input=prequantized_input,
        w4a8_repacked=w4a8_repacked,
    )
    packed_input_dtype = torch.uint8
    # Raw routes retain FP32 FC2 partials until fixed-order reduction and BF16 conversion.
    # Atomic scatter reserves one row (native M1 NRV2 uses it for FP32 sums; other
    # atomic paths write directly into caller output). Deterministic token reduction
    # retains one BF16 row per routed pair.
    route_output_rows = (
        max(int(routed_rows), 1) if deterministic_output or raw_routes else 1
    )
    if raw_routes:
        route_output_rows *= (int(n) + dynamic_tile_n - 1) // dynamic_tile_n
    # Materialized W4A8 phase 1 writes one E4M3 byte per activation plus one
    # UE8M0 byte per K32 block.  This storage must not alias route_output:
    # deterministic phase 2 writes one BF16 row per token-major route there
    # before the fixed-order top-k reduction.  Keep a small aligned sentinel
    # for unsupported recipes and geometry so every binding has an invariant ABI.
    # The selected plan exposes NVFP4 payload and scales through its scratch
    # specifications. The caller allocates that extent before binding; bind and
    # run only map/use the supplied storage.
    # Layout: [physical_row][n//128 * 16] payload u32, followed by
    # [n//128][rows_capacity][2] scale u32: rows_padded * (n//128) * 72 bytes.
    materialized_intermediate_bytes = 16
    if _is_w4a8_quant_mode(quant_mode):
        materialized_intermediate_bytes = max(
            16,
            _dynamic_materialized_intermediate_bytes(
                quant_mode=quant_mode,
                rows_padded=dynamic_rows_padded,
                n=dynamic_kernel_n,
            ),
        )
    elif quant_mode == "nvfp4" and nvfp4_materialize_intermediate:
        materialized_intermediate_bytes = max(
            16,
            _dynamic_materialized_intermediate_bytes(
                quant_mode=quant_mode,
                rows_padded=dynamic_rows_padded,
                n=int(n),
            ),
        )
    materialized_intermediate_rows = max(
        1,
        (materialized_intermediate_bytes + int(k) * int(dtype.itemsize) - 1)
        // (int(k) * int(dtype.itemsize)),
    )
    return _TPCoreWorkspacePlan(
        implementation=implementation,
        quant_mode=quant_mode,
        activation=activation_spec.activation,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        state_E=state_E,
        weight_E=weight_E,
        route_E=weight_E,
        routed_rows=routed_rows,
        max_rows=max_rows,
        k=k,
        n=n,
        num_topk=num_topk,
        device=device,
        dtype=dtype,
        deterministic_output=deterministic_output,
        raw_routes=raw_routes,
        dynamic_physical_tiles=dynamic_tiles,
        dynamic_task_capacity=dynamic_max_tasks,
        dynamic_tile_m=dynamic_tile_m,
        dynamic_tile_n=dynamic_tile_n,
        dynamic_route_mode=dynamic_route_mode,
        tensor_specs=common_specs
        + (
            # Keep volatile launch-control scalars immediately after
            # barrier_count/barrier_epoch so _zero_launch_control clears all
            # four in one contiguous DMA memset.
            _TensorAllocSpec("producers_done_count", (1,), torch.int32, init="zeros"),
            _TensorAllocSpec("task_head", (1,), torch.int32, init="zeros"),
            _TensorAllocSpec(
                "token_map", (dynamic_rows_padded,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "token_weights", (dynamic_rows_padded,), torch.float32, init="zeros"
            ),
            _TensorAllocSpec(
                "route_output",
                (route_output_rows, int(k)),
                torch.float32
                if raw_routes
                or _m1_fp32_atomic_eligible(
                    implementation,
                    quant_mode,
                    activation,
                    source_format,
                    routed_rows,
                    num_topk,
                    deterministic_output,
                    nvfp4_materialize_intermediate,
                )
                else dtype,
            ),
            _TensorAllocSpec(
                "materialized_intermediate",
                (materialized_intermediate_rows, int(k)),
                dtype,
            ),
            _TensorAllocSpec("packed_input", packed_input_shape, packed_input_dtype),
            _TensorAllocSpec(
                "packed_input_scale", packed_input_scale_shape, torch.uint8
            ),
            _TensorAllocSpec(
                "expert_write_rows", (state_E,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "expert_tile_base", (state_E + 1,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec("input_gs", (weight_E,), torch.float32),
            _TensorAllocSpec("down_input_scale", (weight_E,), torch.float32),
            _TensorAllocSpec("pair_head", (1,), torch.int32, init="zeros"),
            _TensorAllocSpec("all_work_published", (1,), torch.int32, init="zeros"),
            _TensorAllocSpec("task_tail", (1,), torch.int32, init="zeros"),
            _TensorAllocSpec(
                "task_ready", (dynamic_max_tasks,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "task_expert", (dynamic_max_tasks,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "task_m_tile", (dynamic_max_tasks,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "task_slice_begin", (dynamic_max_tasks,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "task_slice_count", (dynamic_max_tasks,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "task_valid_rows", (dynamic_max_tasks,), torch.int32, init="zeros"
            ),
            _TensorAllocSpec(
                "tile_write_count", (dynamic_tiles,), torch.int32, init="zeros"
            ),
        ),
    )


def _allocate_arena_tensor(
    shared_arena: torch.Tensor,
    offset: int,
    spec: _TensorAllocSpec,
    *,
    do_init: bool = True,
) -> tuple[torch.Tensor, int]:
    alignment = max(16, _dtype_nbytes(spec.dtype))
    offset = align_up(offset, alignment)
    nbytes = _tensor_numel(spec.shape) * _dtype_nbytes(spec.dtype)
    storage = shared_arena.narrow(0, offset, nbytes)
    if spec.dtype == torch.uint8:
        tensor = storage.view(spec.shape)
    else:
        tensor = storage.view(spec.dtype).view(spec.shape)
    # The vLLM eager-bind path passes do_init=False: a binding must only MAP
    # caller-owned scratch into views and must never write/allocate (any
    # allocation -- e.g. the init="arange" temp -- is illegal under CUDA graph
    # capture). Per-call state is instead owned by the kernel: the persistent MoE
    # kernel zeros its counters/queues in its Phase-0 prologue and writes
    # weight_expert_ids/token_map write-first, and the launch wrapper re-zeros the
    # read-before-write barrier scalars in-place (gated on volatile_launch_state).
    # The sglang workspace/pool path keeps do_init=True (one-time, pre-capture).
    if do_init:
        if spec.init == "zeros":
            tensor.zero_()
        elif spec.init == "arange":
            tensor.copy_(
                torch.arange(
                    tensor.numel(), dtype=tensor.dtype, device=tensor.device
                ).view(spec.shape)
            )
        elif spec.init != "empty":
            raise ValueError(f"unsupported tensor init mode {spec.init!r}")
    return tensor, offset + nbytes


def _core_workspace_nbytes(plan: _TPCoreWorkspacePlan) -> int:
    arena_nbytes = 0
    for spec in plan.tensor_specs:
        arena_nbytes = align_up(arena_nbytes, max(16, _dtype_nbytes(spec.dtype)))
        arena_nbytes += _tensor_numel(spec.shape) * _dtype_nbytes(spec.dtype)
    return int(arena_nbytes)


def _emit_core_workspace_stats(
    plan: _TPCoreWorkspacePlan,
    *,
    storage: str,
    required_nbytes: int,
    capacity_nbytes: int | None = None,
) -> None:
    return


def _map_core_workspace_views(
    plan: _TPCoreWorkspacePlan,
    shared_arena: torch.Tensor,
    *,
    offset_bytes: int = 0,
    capacity_nbytes: int | None = None,
    do_init: bool = True,
) -> Dict[str, torch.Tensor]:
    """Map caller-owned scratch into the per-spec kernel-arg views (no arena/workspace
    object). With do_init=False this is the vLLM eager-bind primitive: pure
    narrow()+view() at computed offsets, zero allocation, zero init writes."""
    arena_nbytes = _core_workspace_nbytes(plan)
    offset_bytes = int(offset_bytes)
    if capacity_nbytes is None:
        capacity_nbytes = shared_arena.numel() - offset_bytes
    if capacity_nbytes < arena_nbytes:
        raise ValueError(
            f"MoE core arena requires {arena_nbytes} bytes, but only {capacity_nbytes} are available"
        )
    relative_offset = 0
    tensors: Dict[str, torch.Tensor] = {}
    for spec in plan.tensor_specs:
        tensor, absolute_next = _allocate_arena_tensor(
            shared_arena,
            offset_bytes + relative_offset,
            spec,
            do_init=do_init,
        )
        tensors[spec.name] = tensor
        relative_offset = absolute_next - offset_bytes
    return tensors


def _materialize_core_arena(
    plan: _TPCoreWorkspacePlan,
    shared_arena: torch.Tensor,
    *,
    offset_bytes: int = 0,
    capacity_nbytes: int | None = None,
) -> _TPCoreArena:
    # SGLANG workspace/arena materialization (one-time, pre-capture; init writes
    # allowed). The vLLM eager bind path must NEVER call this -- it maps views via
    # _map_core_workspace_views and builds the binding directly, never owning or
    # constructing a workspace/arena object.
    tensors = _map_core_workspace_views(
        plan,
        shared_arena,
        offset_bytes=offset_bytes,
        capacity_nbytes=capacity_nbytes,
        do_init=True,
    )
    return _TPCoreArena(plan=plan, shared_arena=shared_arena, tensors=tensors)


def _allocate_core_arena(plan: _TPCoreWorkspacePlan) -> _TPCoreArena:
    arena_nbytes = _core_workspace_nbytes(plan)
    shared_arena = torch.empty(
        arena_nbytes,
        dtype=torch.uint8,
        device=plan.device,
    )
    arena = _materialize_core_arena(plan, shared_arena)
    _emit_core_workspace_stats(
        plan,
        storage="standalone",
        required_nbytes=arena_nbytes,
    )
    return arena


def _core_arena_satisfies(
    arena: _TPCoreArena | None, plan: _TPCoreWorkspacePlan
) -> bool:
    """Return True when every buffer in ``plan.tensor_specs`` fits in ``arena``."""
    if arena is None:
        return False
    for spec in plan.tensor_specs:
        tensor = arena.tensors.get(spec.name)
        if (
            tensor is None
            or tensor.dtype != spec.dtype
            or tensor.numel() < _tensor_numel(spec.shape)
        ):
            return False
    return True


def _materialize_workspace_from_core_arena(
    plan: _TPCoreWorkspacePlan,
    arena: _TPCoreArena,
    *,
    a1_gscale: torch.Tensor | None,
    a2_gscale: torch.Tensor | None,
    input_scales_static: bool,
    volatile_launch_state: bool = False,
) -> TPMoEWorkspace | TPW4A16Workspace:
    tensors = arena.tensors
    if plan.implementation == "w4a16":
        return TPW4A16Workspace(
            implementation=plan.implementation,
            quant_mode=plan.quant_mode,
            activation=plan.activation,
            planned_swiglu_limit=plan.swiglu_limit,
            planned_swiglu_alpha=plan.swiglu_alpha,
            planned_swiglu_beta=plan.swiglu_beta,
            planned_relu2_clamp_scale=plan.relu2_clamp_scale,
            state_E=plan.state_E,
            weight_E=plan.weight_E,
            route_E=plan.route_E,
            max_rows=plan.max_rows,
            k=plan.k,
            n=plan.n,
            num_topk=plan.num_topk,
            device=plan.device,
            dtype=plan.dtype,
            routed_rows_capacity=plan.routed_rows,
            intermediate_cache13=tensors["intermediate_cache13"],
            intermediate_cache2=tensors["intermediate_cache2"],
            prefill_sum_accum=tensors.get("prefill_sum_accum"),
            fc1_c_tmp=tensors["fc1_c_tmp"],
            fc2_c_tmp=tensors["fc2_c_tmp"],
            packed_route_indices=tensors["packed_route_indices"],
            block_expert_ids=tensors["block_expert_ids"],
            packed_route_count=tensors["packed_route_count"],
            expert_offsets=tensors["expert_offsets"],
            expert_counts=tensors.get("expert_counts"),
            full_rotation_output=tensors.get("full_rotation_output"),
            rotation_a_gate=tensors.get("rotation_a_gate"),
            rotation_a_up=(
                tensors.get("rotation_a_gate")
                if plan.intermediate_hadamard
                else tensors.get("rotation_a_up")
            ),
            kernel_workspace=tensors.get("kernel_workspace"),
            full_rotation=plan.full_rotation,
            trellis_bits=plan.trellis_bits,
            trellis_tile_config=plan.trellis_tile_config,
            trellis_pair_kinds=plan.trellis_pair_kinds,
            trellis_codebook=plan.trellis_codebook,
            intermediate_hadamard=plan.intermediate_hadamard,
            route_block_size_m=plan.route_block_size_m,
            planned_prefill_fused_sum_fp32=plan.prefill_fused_sum_fp32,
            planned_sms=plan.planned_sms,
            volatile_launch_state=bool(volatile_launch_state),
        )
    if a1_gscale is None or a2_gscale is None:
        raise ValueError("NVFP4 workspace materialization requires input scale tensors")

    common_kwargs = dict(
        implementation=plan.implementation,
        quant_mode=plan.quant_mode,
        state_E=plan.state_E,
        weight_E=plan.weight_E,
        max_rows=plan.max_rows,
        k=plan.k,
        n=plan.n,
        num_topk=plan.num_topk,
        device=plan.device,
        dtype=plan.dtype,
        row_counts=tensors["row_counts"],
        barrier_count=tensors["barrier_count"],
        barrier_epoch=tensors["barrier_epoch"],
        volatile_launch_state=bool(volatile_launch_state),
    )
    if plan.implementation == "micro":
        workspace = TPMicroWorkspace(
            **common_kwargs,
            routed_rows_capacity=plan.routed_rows,
            token_map=tensors["token_map"],
            token_weights=tensors["token_weights"],
            packed_input=tensors["packed_input"],
            packed_input_scale=tensors["packed_input_scale"],
            active_expert_count=tensors["active_expert_count"],
            weight_expert_ids=tensors["weight_expert_ids"],
            global_to_local_expert=tensors["global_to_local_expert"],
            compact_topk_ids=tensors["compact_topk_ids"],
            micro_intermediate=tensors["micro_intermediate"],
        )
        _finalize_workspace_views(workspace)
        return workspace

    assert plan.dynamic_physical_tiles is not None
    assert plan.dynamic_task_capacity is not None
    workspace = TPDynamicWorkspace(
        **common_kwargs,
        routed_rows_capacity=plan.routed_rows,
        physical_tiles_capacity=plan.dynamic_physical_tiles,
        task_capacity=plan.dynamic_task_capacity,
        route_output=tensors["route_output"],
        materialized_intermediate=tensors["materialized_intermediate"],
        token_map=tensors["token_map"],
        token_weights=tensors["token_weights"],
        packed_input=tensors["packed_input"],
        packed_input_scale=tensors["packed_input_scale"],
        expert_write_rows=tensors["expert_write_rows"],
        expert_tile_base=tensors["expert_tile_base"],
        input_gs=tensors["input_gs"],
        down_input_scale=tensors["down_input_scale"],
        pair_head=tensors["pair_head"],
        producers_done_count=tensors["producers_done_count"],
        all_work_published=tensors["all_work_published"],
        task_head=tensors["task_head"],
        task_tail=tensors["task_tail"],
        task_ready=tensors["task_ready"],
        task_expert=tensors["task_expert"],
        task_m_tile=tensors["task_m_tile"],
        task_slice_begin=tensors["task_slice_begin"],
        task_slice_count=tensors["task_slice_count"],
        task_valid_rows=tensors["task_valid_rows"],
        tile_write_count=tensors["tile_write_count"],
        raw_routes=plan.raw_routes,
    )
    _refresh_dynamic_workspace_scales(
        workspace,
        a1_gscale,
        a2_gscale,
        input_scales_static=input_scales_static,
        force=volatile_launch_state,
    )
    _finalize_workspace_views(workspace)
    return workspace


def _alloc_workspace(
    implementation: str,
    quant_mode: str,
    state_E: int,
    weight_E: int,
    k: int,
    n: int,
    num_topk: int,
    device: torch.device,
    dtype: torch.dtype,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    *,
    routed_rows: int,
    max_rows: int,
    input_scales_static: bool,
    deterministic_output: bool = False,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    dynamic_physical_tiles: int | None = None,
    dynamic_task_capacity: int | None = None,
    dynamic_tile_m: int | None = None,
    dynamic_tile_n: int | None = None,
    dynamic_route_mode: str | None = None,
    separate_w13_halves: bool | None = None,
    nvfp4_materialize_intermediate: bool = False,
    nvfp4_decode_tc: bool = False,
    nvfp4_decode_tc_chunk_groups: int = 1,
    nvfp4_decode_tc_tokens: int | None = None,
    micro_intermediate_min_nbytes: int = 0,
    prequantized_input: bool = False,
    w4a8_repacked: bool = False,
    source_format: str = "modelopt_nvfp4",
    trellis_bits: int | float | None = None,
    trellis_codebook: str | None = None,
    trellis_tile_config: tuple[int, int, int, int] | None = None,
    pool: TPMoEWorkspacePool | None = None,
    storage_key: tuple | None = None,
) -> TPMoEWorkspace | TPW4A16Workspace:
    plan = _plan_core_workspace(
        implementation,
        quant_mode,
        state_E,
        weight_E,
        k,
        n,
        num_topk,
        device,
        dtype,
        source_format=source_format,
        routed_rows=routed_rows,
        max_rows=max_rows,
        deterministic_output=deterministic_output,
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        dynamic_physical_tiles=dynamic_physical_tiles,
        dynamic_task_capacity=dynamic_task_capacity,
        dynamic_tile_m=dynamic_tile_m,
        dynamic_tile_n=dynamic_tile_n,
        dynamic_route_mode=dynamic_route_mode,
        separate_w13_halves=separate_w13_halves,
        nvfp4_materialize_intermediate=nvfp4_materialize_intermediate,
        nvfp4_decode_tc=nvfp4_decode_tc,
        nvfp4_decode_tc_chunk_groups=nvfp4_decode_tc_chunk_groups,
        nvfp4_decode_tc_tokens=nvfp4_decode_tc_tokens,
        micro_intermediate_min_nbytes=micro_intermediate_min_nbytes,
        prequantized_input=prequantized_input,
        w4a8_repacked=w4a8_repacked,
        trellis_bits=trellis_bits if trellis_bits is not None else 3,
        trellis_codebook=trellis_codebook,
        trellis_tile_config=trellis_tile_config,
    )
    if pool is not None:
        if storage_key is None:
            raise ValueError(
                "storage_key is required when allocating from a workspace pool"
            )
        arena = pool.core_arenas.get(storage_key)
        if arena is None or arena.plan != plan:
            if pool.shared_arena is None:
                arena = _allocate_core_arena(plan)
            else:
                if pool.shared_arena.device != plan.device:
                    raise ValueError(
                        f"MoE pool arena device {pool.shared_arena.device} does not match plan device {plan.device}"
                    )
                arena = _materialize_core_arena(
                    plan,
                    pool.shared_arena,
                    offset_bytes=pool.core_arena_offset_bytes,
                    capacity_nbytes=pool.core_arena_nbytes,
                )
                _emit_core_workspace_stats(
                    plan,
                    storage="shared",
                    required_nbytes=_core_workspace_nbytes(plan),
                    capacity_nbytes=pool.core_arena_nbytes,
                )
            pool.core_arenas[storage_key] = arena
    else:
        arena = _allocate_core_arena(plan)
    return _materialize_workspace_from_core_arena(
        plan,
        arena,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        input_scales_static=input_scales_static,
        volatile_launch_state=bool(pool is not None and pool.shared_arena is not None),
    )


def _unswizzle_block_scales_batched(
    swizzled_u8: torch.Tensor, rows: int, cols_blocks: int
) -> torch.Tensor:
    """Invert the FlashInfer vec16 scale swizzle for a stack of experts.

    Batched equivalent of ``reference.unswizzle_block_scale``; returns f32
    ``[E, rows, cols_blocks]``.
    """
    E = swizzled_u8.shape[0]
    rows_pad = align_up(rows, 128)
    cols_pad = align_up(cols_blocks, 4)
    s = swizzled_u8.reshape(E, rows_pad // 128, cols_pad // 4, 32, 4, 4)
    s = s.permute(0, 1, 4, 3, 2, 5).reshape(E, rows_pad, cols_pad)
    return s[:, :rows, :cols_blocks].view(torch.float8_e4m3fn).to(torch.float32)


def _split_gated_nvfp4_scale_views(
    swizzled_u8: torch.Tensor,
    n: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build independently atom-aligned scale views for gated FC1 halves."""
    rows = 2 * n
    cols_blocks = k // _NVFP4_BLOCK_SIZE
    logical_u8 = _unswizzle_block_scale_bytes(
        swizzled_u8,
        rows,
        cols_blocks,
    )

    def make_view(row_begin: int) -> torch.Tensor:
        logical_half = logical_u8[
            :, row_begin : row_begin + n, :cols_blocks
        ].contiguous()
        storage = swizzle_block_scale(logical_half.view(torch.float8_e4m3fn)).view(
            torch.uint8
        )
        return as_grouped_scale_view(storage, n, k)

    return make_view(0), make_view(n)


def _unswizzle_block_scale_bytes(
    swizzled_u8: torch.Tensor,
    rows: int,
    cols_blocks: int,
) -> torch.Tensor:
    experts = swizzled_u8.shape[0]
    rows_padded = align_up(rows, 128)
    cols_padded = align_up(cols_blocks, 4)
    logical_u8 = (
        swizzled_u8.view(torch.uint8)
        .reshape(experts, rows_padded // 128, cols_padded // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(experts, rows_padded, cols_padded)
    )
    return logical_u8[:, :rows, :cols_blocks].contiguous()


def _pad_nvfp4_down_for_tma(
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    k: int,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad FC2's packed row stride to TMA's 16-byte alignment."""
    n_padded = align_up(n, 32)
    padded_weight = w2_fp4.new_zeros(
        (w2_fp4.shape[0], k, n_padded // 2),
        dtype=torch.uint8,
    )
    padded_weight[:, :, : n // 2].copy_(w2_fp4.view(torch.uint8))

    logical_scale = _unswizzle_block_scale_bytes(
        w2_blockscale,
        k,
        n // _NVFP4_BLOCK_SIZE,
    )
    padded_scale = logical_scale.new_zeros(
        (logical_scale.shape[0], k, n_padded // _NVFP4_BLOCK_SIZE)
    )
    padded_scale[:, :, : n // _NVFP4_BLOCK_SIZE].copy_(logical_scale)
    scale_storage = swizzle_block_scale(padded_scale.view(torch.float8_e4m3fn)).view(
        torch.uint8
    )
    return (
        padded_weight.permute(1, 2, 0),
        as_grouped_scale_view(scale_storage, k, n_padded),
    )


def _derive_w4a8_weight_grids(
    blockscale_u8: torch.Tensor, rows: int, k_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """NVFP4 checkpoint scales -> (UE8M0 K/32 grid, E4M3 residual grid)."""
    from b12x.moe._shared.kernels.reference import (
        decompose_nvfp4_scales_to_mx_residual,
    )

    scales = _unswizzle_block_scales_batched(blockscale_u8, rows, k_dim // 16)
    ue8m0, residual = decompose_nvfp4_scales_to_mx_residual(scales)
    return ue8m0.contiguous(), residual.view(torch.uint8).contiguous()


def _pad_w4a8_grid_rows(
    grid: torch.Tensor,
    *,
    logical_n: int,
    is_gated: bool,
) -> torch.Tensor:
    padded_n = align_up(logical_n, _LEVEL_TILE_N)
    if padded_n == logical_n:
        return grid
    padded_rows = 2 * padded_n if is_gated else padded_n
    padded = grid.new_zeros((grid.shape[0], padded_rows, grid.shape[2]))
    if is_gated:
        padded[:, :logical_n].copy_(grid[:, :logical_n])
        padded[:, padded_n : padded_n + logical_n].copy_(
            grid[:, logical_n : 2 * logical_n]
        )
    else:
        padded[:, :logical_n].copy_(grid)
    return padded


def _pad_w4a8_grid_columns(
    grid: torch.Tensor,
    *,
    logical_n: int,
    elements_per_scale: int,
) -> torch.Tensor:
    padded_columns = align_up(logical_n, _LEVEL_TILE_N) // elements_per_scale
    if padded_columns == grid.shape[2]:
        return grid
    padded = grid.new_zeros((grid.shape[0], grid.shape[1], padded_columns))
    padded[:, :, : grid.shape[2]].copy_(grid)
    return padded


def _as_e8m0_k32_grid(
    scales: torch.Tensor, rows: int, k_dim: int, *, name: str
) -> torch.Tensor:
    """Validate a checkpoint-native per-K/32 E8M0 grid for w4a8_mx."""
    if scales.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(
            f"{name} must be E8M0 bytes (uint8/float8_e8m0fnu) for w4a8_mx, "
            f"got {scales.dtype}"
        )
    grid = scales.view(torch.uint8)
    # Already-prepared ceil-tiled sfb views arrive with padded extents
    # (rows to 256-tiles, K to 128-tiles); logical grids arrive unpadded.
    rows_pad = -(-rows // 256) * 256
    cols = k_dim // 32
    cols_pad = (-(-k_dim // 128) * 128) // 32
    expected = (int(grid.shape[0]), rows, cols)
    expected_pad = (int(grid.shape[0]), rows_pad, cols_pad)
    if grid.dim() != 3 or tuple(grid.shape) not in (expected, expected_pad):
        raise ValueError(
            f"{name} must be [E, rows, K//32] = {expected} (or the ceil-tiled "
            f"{expected_pad}) for w4a8_mx, got {tuple(grid.shape)}"
        )
    return grid.contiguous()


def _w4a8_rp_shape(size_n: int, size_k: int) -> tuple[int, int, int, int, int, int]:
    size_n = int(size_n)
    size_k = int(size_k)
    if size_n % 8 != 0 or size_k % 32 != 0:
        raise ValueError(
            "W4A8 weight repack requires N multiple of 8 and K "
            f"multiple of 32; got N={size_n}, K={size_k}"
        )
    # Ceil-tiled: shards that 256/128 tiles don't divide (e.g. 2048/TP6 = 352)
    # store zero-filled tail tiles so the fixed 4096-word tile addressing
    # stays uniform; kernels bound their reads by the logical sizes.
    return (-(-size_n // 256), -(-size_k // 128), 4, 8, 32, 4)


def _w4a8_sfb_shape(size_n: int, size_k: int) -> tuple[int, int, int, int]:
    size_n = int(size_n)
    size_k = int(size_k)
    if size_n % 8 != 0 or size_k % 32 != 0:
        raise ValueError(
            "W4A8 scale repack requires N multiple of 8 and K "
            f"multiple of 32; got N={size_n}, K={size_k}"
        )
    return (-(-size_n // 256), -(-size_k // 128), 32, 8)


def _w4a16_packed_weight_shape(size_k: int, size_n: int) -> tuple[int, int]:
    size_k = int(size_k)
    size_n = int(size_n)
    if size_k % 16 != 0 or size_n % 64 != 0:
        raise ValueError(
            f"W4A16 packed weights require K,N multiples of 16,64; got "
            f"K={size_k}, N={size_n}"
        )
    return (size_k // 16, (size_n // 64) * 128)


@triton.jit
def _w4a16_packed_to_qweight_kernel(
    src,
    q,
    total_programs: tl.constexpr,
    k_tiles: tl.constexpr,
    n_tiles: tl.constexpr,
    q_cols: tl.constexpr,
    src_expert_stride: tl.constexpr,
    q_expert_stride: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= total_programs:
        return
    tile = pid
    expert = tile // (k_tiles * n_tiles)
    rem = tile - expert * (k_tiles * n_tiles)
    kt = rem // n_tiles
    nt = rem - kt * n_tiles
    offs = tl.arange(0, 128)
    source_half = offs // 64
    source_row = offs - source_half * 64
    warp_id = source_row // 16
    col_in_warp = source_row - warp_id * 16
    col_group = col_in_warp // 8
    tc_col = col_in_warp - col_group * 8
    slot_base = col_group * 2 + source_half

    values = tl.zeros((128,), tl.int32)
    for row_pair in range(4):
        th_id = tc_col * 4 + row_pair
        source_lane = th_id * 4 + warp_id
        word = tl.load(
            src
            + expert * src_expert_stride
            + kt * (n_tiles * 128)
            + nt * 128
            + source_lane
        )
        low = (word >> (slot_base * 4)) & 0xF
        high = (word >> ((slot_base + 4) * 4)) & 0xF
        values |= low << (row_pair * 8)
        values |= high << (row_pair * 8 + 4)

    q_base = expert * q_expert_stride + (nt * 64 + source_row) * q_cols
    tl.store(q + q_base + kt * 2 + source_half, values)


@triton.jit
def _qweight_to_w4a8_rp_kernel(
    q,
    dst,
    total_programs: tl.constexpr,
    n_tiles_256: tl.constexpr,
    k_tiles_128: tl.constexpr,
    q_cols: tl.constexpr,
    rows: tl.constexpr,
    q_expert_stride: tl.constexpr,
    dst_expert_stride: tl.constexpr,
    row_rotation: tl.constexpr,
    half_rows: tl.constexpr = 0,
    half_rows_pad: tl.constexpr = 0,
    BLOCK: tl.constexpr = 1024,
    CANONICAL_PRESPLIT: tl.constexpr = False,
):
    pid = tl.program_id(0)
    if pid >= total_programs:
        return
    block_in_tile = pid % tl.cdiv(4096, BLOCK)
    tile = pid // tl.cdiv(4096, BLOCK)
    expert = tile // (n_tiles_256 * k_tiles_128)
    rem = tile - expert * (n_tiles_256 * k_tiles_128)
    nt = rem // k_tiles_128
    kt = rem - nt * k_tiles_128
    idx = block_in_tile * BLOCK + tl.arange(0, BLOCK)
    mask = idx < 4096

    n8i = idx & 3
    tmp = idx >> 2
    combined = tmp & 31
    cgrp = combined & 3
    r8 = combined >> 2
    tmp = tmp >> 5
    n8c = tmp & 7
    k32 = tmp >> 3

    row = n8c * 32 + n8i * 8 + r8
    dst_row = nt * 256 + row
    if half_rows_pad > 0:
        # Gated W13 with a ceil-tiled half: dst rows [0, half_pad) hold the
        # up half, [half_pad, 2*half_pad) the gate half, each zero-padded to
        # a 128-row boundary so the dynamic kernel's per-128-tile up/gate
        # pairing stays aligned. `row_rotation` here is the SOURCE row of the
        # up half (n for w31 sources, 0 for w13); the other half starts at
        # (rotation + half) % (2*half).
        is_gate = dst_row >= half_rows_pad
        half_dst = dst_row - tl.where(is_gate, half_rows_pad, 0)
        half_src_base = row_rotation + tl.where(is_gate, half_rows, 0)
        half_src_base = tl.where(
            half_src_base >= 2 * half_rows,
            half_src_base - 2 * half_rows,
            half_src_base,
        )
        src_row = half_src_base + half_dst
        row_in_bounds = (dst_row < 2 * half_rows_pad) & (half_dst < half_rows)
    else:
        src_row = dst_row + row_rotation
        src_row = tl.where(src_row >= rows, src_row - rows, src_row)
        # Tail tiles: positions past the logical N/K read as zero (FP4 zero
        # rows and columns), keeping the fixed tile addressing uniform.
        row_in_bounds = dst_row < rows
    safe_row = tl.where(row_in_bounds, src_row, 0)
    if CANONICAL_PRESPLIT:
        lo_cgrp = cgrp >> 1
        hi_cgrp = lo_cgrp + 2
        half_shift = ((cgrp & 1) * 16).to(tl.uint32)
        src_col_lo = kt * 16 + k32 * 4 + lo_cgrp
        src_col_hi = kt * 16 + k32 * 4 + hi_cgrp
        in_bounds_lo = row_in_bounds & (src_col_lo < q_cols)
        in_bounds_hi = row_in_bounds & (src_col_hi < q_cols)
        w_lo = tl.load(
            q
            + expert * q_expert_stride
            + safe_row * q_cols
            + tl.where(in_bounds_lo, src_col_lo, 0),
            mask=mask & in_bounds_lo,
            other=0,
        ).to(tl.uint32, bitcast=True)
        w_hi = tl.load(
            q
            + expert * q_expert_stride
            + safe_row * q_cols
            + tl.where(in_bounds_hi, src_col_hi, 0),
            mask=mask & in_bounds_hi,
            other=0,
        ).to(tl.uint32, bitcast=True)
        u = ((w_lo >> half_shift) & 0xFFFF) | (((w_hi >> half_shift) & 0xFFFF) << 16)
        u = (
            (u & 0x0000000F)
            | ((u & 0x000000F0) << 4)
            | ((u & 0x00000F00) << 8)
            | ((u & 0x0000F000) << 12)
            | ((u & 0x000F0000) >> 12)
            | ((u & 0x00F00000) >> 8)
            | ((u & 0x0F000000) >> 4)
            | (u & 0xF0000000)
        )
        values = u.to(tl.int32, bitcast=True)
    else:
        src_col = kt * 16 + k32 * 4 + cgrp
        in_bounds = row_in_bounds & (src_col < q_cols)
        src_col = tl.where(in_bounds, src_col, 0)
        values = tl.load(
            q + expert * q_expert_stride + safe_row * q_cols + src_col,
            mask=mask & in_bounds,
            other=0,
        )
        values = tl.where(in_bounds, values, 0)
    dst_base = expert * dst_expert_stride + (nt * k_tiles_128 + kt) * 4096
    tl.store(dst + dst_base + idx, values, mask=mask)


@triton.jit
def _e8m0_scale_to_grid_kernel(
    scale,
    grid,
    total_elements: tl.constexpr,
    rows: tl.constexpr,
    scale_cols: tl.constexpr,
    rows_pad: tl.constexpr,
    scale_expert_stride: tl.constexpr,
    grid_expert_stride: tl.constexpr,
    source_is_logical: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_elements
    expert = idx // (rows * scale_cols)
    rem = idx - expert * (rows * scale_cols)
    row = rem // scale_cols
    col = rem - row * scale_cols

    if source_is_logical:
        src_off = expert * scale_expert_stride + row * scale_cols + col
    else:
        perm = (row % 8) * 8 + (row // 8) % 8
        pre_row = (row // 64) * 64 + perm
        flat = col * rows_pad + pre_row
        group4 = flat // 4
        byte = flat - group4 * 4
        src_byte = tl.where(byte == 1, 2, tl.where(byte == 2, 1, byte))
        src_off = expert * scale_expert_stride + group4 * 4 + src_byte
    values = tl.load(scale + src_off, mask=mask, other=0)
    values = tl.minimum(values, 247)
    tl.store(
        grid + expert * grid_expert_stride + row * scale_cols + col,
        values,
        mask=mask,
    )


@triton.jit
def _qweight_to_w4a8_n64_kernel(
    q,
    dst,
    total_words: tl.constexpr,
    rows: tl.constexpr,
    group_rows: tl.constexpr,
    q_cols: tl.constexpr,
    row_rotation: tl.constexpr,
    BLOCK: tl.constexpr,
    CANONICAL_PRESPLIT: tl.constexpr = False,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_words
    expert_words = rows * q_cols
    expert = idx // expert_words
    local = idx - expert * expert_words
    group_words = group_rows * q_cols
    group = local // group_words
    group_local = local - group * group_words

    full_n_tiles = group_rows // 128
    full_n_words = full_n_tiles * 128 * q_cols
    if group_rows % 128:
        n_tail = group_local >= full_n_words
        nt = tl.where(n_tail, full_n_tiles, group_local // (128 * q_cols))
        n_rows = tl.where(n_tail, group_rows % 128, 128)
        within_n = tl.where(
            n_tail,
            group_local - full_n_words,
            group_local - nt * 128 * q_cols,
        )
    else:
        nt = group_local // (128 * q_cols)
        n_rows = 128
        within_n = group_local - nt * 128 * q_cols

    full_k_tiles = q_cols // 16
    full_k_words = full_k_tiles * n_rows * 16
    if q_cols % 16:
        k_tail = within_n >= full_k_words
        kt = tl.where(k_tail, full_k_tiles, within_n // (n_rows * 16))
        k_words = tl.where(k_tail, q_cols % 16, 16)
        within_kt = tl.where(
            k_tail,
            within_n - full_k_words,
            within_n - kt * n_rows * 16,
        )
    else:
        kt = within_n // (n_rows * 16)
        k_words = 16
        within_kt = within_n - kt * n_rows * 16

    n32_count = n_rows // 32
    k32 = within_kt // (n32_count * 128)
    within_k32 = within_kt - k32 * n32_count * 128
    n32 = within_k32 // 128
    inner = within_k32 - n32 * 128
    n8 = inner & 3
    combined = inner >> 2
    cgrp = combined & 3
    r8 = combined >> 2
    row = group * group_rows + nt * 128 + n32 * 32 + n8 * 8 + r8
    row = row + row_rotation
    row = tl.where(row >= rows, row - rows, row)
    if CANONICAL_PRESPLIT:
        lo_cgrp = cgrp >> 1
        hi_cgrp = lo_cgrp + 2
        half_shift = ((cgrp & 1) * 16).to(tl.uint32)
        col_lo = kt * 16 + k32 * 4 + lo_cgrp
        col_hi = kt * 16 + k32 * 4 + hi_cgrp
        w_lo = tl.load(
            q + expert * expert_words + row * q_cols + col_lo,
            mask=mask,
            other=0,
        ).to(tl.uint32, bitcast=True)
        w_hi = tl.load(
            q + expert * expert_words + row * q_cols + col_hi,
            mask=mask,
            other=0,
        ).to(tl.uint32, bitcast=True)
        u = ((w_lo >> half_shift) & 0xFFFF) | (((w_hi >> half_shift) & 0xFFFF) << 16)
        u = (
            (u & 0x0000000F)
            | ((u & 0x000000F0) << 4)
            | ((u & 0x00000F00) << 8)
            | ((u & 0x0000F000) << 12)
            | ((u & 0x000F0000) >> 12)
            | ((u & 0x00F00000) >> 8)
            | ((u & 0x0F000000) >> 4)
            | (u & 0xF0000000)
        )
        value = u.to(tl.int32, bitcast=True)
    else:
        col = kt * 16 + k32 * 4 + cgrp
        value = tl.load(
            q + expert * expert_words + row * q_cols + col,
            mask=mask,
            other=0,
        )
    tl.store(dst + idx, value, mask=mask)


@triton.jit
def _grid_to_w4a8_n64_sfb_kernel(
    grid,
    dst,
    total_bytes: tl.constexpr,
    rows: tl.constexpr,
    group_rows: tl.constexpr,
    scale_cols: tl.constexpr,
    row_rotation: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_bytes
    expert_bytes = rows * scale_cols
    expert = idx // expert_bytes
    local = idx - expert * expert_bytes
    group_bytes = group_rows * scale_cols
    group = local // group_bytes
    group_local = local - group * group_bytes

    full_n_tiles = group_rows // 128
    full_n_bytes = full_n_tiles * 128 * scale_cols
    if group_rows % 128:
        n_tail = group_local >= full_n_bytes
        nt = tl.where(n_tail, full_n_tiles, group_local // (128 * scale_cols))
        n_rows = tl.where(n_tail, group_rows % 128, 128)
        within_n = tl.where(
            n_tail,
            group_local - full_n_bytes,
            group_local - nt * 128 * scale_cols,
        )
    else:
        nt = group_local // (128 * scale_cols)
        n_rows = 128
        within_n = group_local - nt * 128 * scale_cols

    full_k_tiles = scale_cols // 4
    full_k_bytes = full_k_tiles * n_rows * 4
    if scale_cols % 4:
        k_tail = within_n >= full_k_bytes
        kt = tl.where(k_tail, full_k_tiles, within_n // (n_rows * 4))
        tile_cols = tl.where(k_tail, scale_cols % 4, 4)
        within_kt = tl.where(
            k_tail,
            within_n - full_k_bytes,
            within_n - kt * n_rows * 4,
        )
    else:
        kt = within_n // (n_rows * 4)
        tile_cols = 4
        within_kt = within_n - kt * n_rows * 4
    row = group * group_rows + nt * 128 + within_kt // tile_cols
    row = row + row_rotation
    row = tl.where(row >= rows, row - rows, row)
    col = kt * 4 + within_kt % tile_cols
    value = tl.load(
        grid + expert * expert_bytes + row * scale_cols + col,
        mask=mask,
        other=0,
    )
    tl.store(dst + idx, value, mask=mask)


@triton.jit
def _grid_to_w4a8_sfb_kernel(
    grid,
    dst,
    total_elements: tl.constexpr,
    rows: tl.constexpr,
    scale_cols: tl.constexpr,
    n_tiles_256: tl.constexpr,
    k_tiles_128: tl.constexpr,
    grid_expert_stride: tl.constexpr,
    dst_expert_stride: tl.constexpr,
    row_rotation: tl.constexpr,
    half_rows: tl.constexpr,
    half_rows_pad: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total_elements
    expert = idx // dst_expert_stride
    local = idx - expert * dst_expert_stride

    kb = local & 3
    tmp = local >> 2
    row8 = tmp & 7
    tmp = tmp >> 3
    n32 = tmp & 31
    tmp = tmp >> 5
    kt = tmp % k_tiles_128
    nt = tmp // k_tiles_128

    dst_row = nt * 256 + n32 * 8 + row8
    col = kt * 4 + kb
    if half_rows_pad > 0:
        # Same half-aligned mapping as the weight repack (see
        # _qweight_to_w4a8_rp_kernel).
        is_gate = dst_row >= half_rows_pad
        half_dst = dst_row - tl.where(is_gate, half_rows_pad, 0)
        half_src_base = row_rotation + tl.where(is_gate, half_rows, 0)
        half_src_base = tl.where(
            half_src_base >= 2 * half_rows,
            half_src_base - 2 * half_rows,
            half_src_base,
        )
        row = half_src_base + half_dst
        in_bounds = (
            (dst_row < 2 * half_rows_pad) & (half_dst < half_rows) & (col < scale_cols)
        )
    else:
        row = dst_row + row_rotation
        row = tl.where(row >= rows, row - rows, row)
        # Tail tiles: scale bytes past the logical grid are zero (2^-127
        # scale on already-zero FP4 weights).
        in_bounds = (dst_row < rows) & (col < scale_cols)
    row = tl.where(in_bounds, row, 0)
    col = tl.where(in_bounds, col, 0)
    values = tl.load(
        grid + expert * grid_expert_stride + row * scale_cols + col,
        mask=mask & in_bounds,
        other=0,
    )
    values = tl.where(in_bounds, values, 0)
    tl.store(dst + expert * dst_expert_stride + local, values, mask=mask)


def _w4a8_convert_scratch_nbytes() -> int:
    raw = os.environ.get(_W4A8_CONVERT_SCRATCH_MB_ENV)
    mb = _W4A8_CONVERT_SCRATCH_MB_DEFAULT
    if raw is not None and raw.strip():
        mb = max(1, int(raw))
    return int(mb) << 20


def _w4a8_convert_chunk_experts(
    *,
    weight_E: int,
    scratch_elements_per_expert: int,
    dtype: torch.dtype,
) -> int:
    per_expert = max(1, int(scratch_elements_per_expert)) * _dtype_nbytes(dtype)
    chunk = _w4a8_convert_scratch_nbytes() // per_expert
    return max(1, min(int(weight_E), int(chunk)))


def _decode_w4a16_packed_expert_to_qweight(
    packed_expert: torch.Tensor,
    q_scratch: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
) -> None:
    """Decode one W4A16-packed expert into a caller-owned qweight scratch."""
    packed = packed_expert.view(torch.int32)
    size_k = int(size_k)
    size_n = int(size_n)
    k_tiles = size_k // 16
    n_tiles = size_n // 64
    if tuple(packed.shape) != (k_tiles, n_tiles * 128):
        raise ValueError(
            f"packed expert must be {(k_tiles, n_tiles * 128)}, "
            f"got {tuple(packed.shape)}"
        )
    if q_scratch.dtype != torch.int32 or tuple(q_scratch.shape) != (
        size_n,
        size_k // 8,
    ):
        raise ValueError(
            f"q_scratch must be int32 {(size_n, size_k // 8)}, "
            f"got {q_scratch.dtype} {tuple(q_scratch.shape)}"
        )

    src = packed.reshape(k_tiles, n_tiles, 128)
    out_pos = torch.arange(128, device=packed.device, dtype=torch.long)
    th_id = out_pos // 4
    warp_id = out_pos % 4
    tc_col = th_id // 4
    tc_row = (th_id % 4) * 2
    offsets = torch.tensor([0, 1, 8, 9], device=packed.device, dtype=torch.long)
    pack_idx = torch.tensor(
        [0, 2, 4, 6, 1, 3, 5, 7],
        device=packed.device,
        dtype=torch.long,
    )
    elem = tc_row[:, None] + offsets[None, :]
    row = elem // 8
    pos = elem % 8
    col1 = (warp_id * 16 + tc_col)[:, None].expand(-1, 4)
    col2 = col1 + 8
    source_index = torch.cat(
        [row * 64 + col1, row * 64 + col2],
        dim=1,
    )[:, pack_idx]
    source_shift = (torch.cat([pos, pos], dim=1)[:, pack_idx] * 4).to(torch.int32)
    source_half = source_index // 64
    source_col = source_index % 64

    for kt in range(k_tiles):
        cols = q_scratch[:, kt * 2 : (kt + 1) * 2]
        cols.zero_()
        cols_view = cols.view(n_tiles, 64, 2)
        src_tile = src[kt]
        for slot in range(8):
            values = ((src_tile >> (slot * 4)) & 0xF) << source_shift[:, slot].view(
                1, 128
            )
            values = values.to(torch.int32)
            for half in (0, 1):
                mask = source_half[:, slot] == half
                idx = (
                    source_col[:, slot][mask]
                    .view(1, -1)
                    .expand(
                        n_tiles,
                        -1,
                    )
                )
                cols_view[:, :, half].scatter_add_(1, idx, values[:, mask])


def _copy_qweight_to_w4a8_rp_inplace(
    dst: torch.Tensor,
    qweight: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    row_rotation: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> None:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    use_canonical_presplit = resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    size_k = int(size_k)
    size_n = int(size_n)
    nt = size_n // 256
    kt = size_k // 128
    if dst.dtype != torch.int32 or tuple(dst.shape) != _w4a8_rp_shape(size_n, size_k):
        raise ValueError(
            f"dst must be W4A8 rp int32 {_w4a8_rp_shape(size_n, size_k)}, "
            f"got {dst.dtype} {tuple(dst.shape)}"
        )
    if qweight.dtype != torch.int32 or tuple(qweight.shape) != (size_n, size_k // 8):
        raise ValueError(
            f"qweight must be int32 {(size_n, size_k // 8)}, "
            f"got {qweight.dtype} {tuple(qweight.shape)}"
        )
    rotation = 0 if row_rotation is None else int(row_rotation)
    if rotation < 0 or rotation >= size_n:
        raise ValueError(f"row_rotation={rotation} is invalid for N={size_n}")

    dst_view = dst.view(nt, kt, 4, 8, 8, 4, 4)
    wrap_tmp: torch.Tensor | None = None
    for n_tile in range(nt):
        src_start = (n_tile * 256 + rotation) % size_n
        if src_start + 256 <= size_n:
            block = qweight[src_start : src_start + 256]
        else:
            if wrap_tmp is None:
                wrap_tmp = torch.empty(
                    (256, size_k // 8),
                    dtype=qweight.dtype,
                    device=qweight.device,
                )
            first = size_n - src_start
            wrap_tmp[:first].copy_(qweight[src_start:])
            wrap_tmp[first:].copy_(qweight[: 256 - first])
            block = wrap_tmp
        src = block.reshape(8, 4, 8, kt, 4, 4).permute(3, 4, 0, 2, 5, 1)
        if use_canonical_presplit:
            src = apply_w4a8_canonical_lane_u32(src)
            src = apply_w4a8_nibble_split_u32(src)
        dst_view[n_tile].copy_(src)


def _logical_weight_to_w4a8_rp_inplace(
    weight: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    row_rotation: int | None = None,
    gated_half_rows: int | None = None,
    allocate=None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> torch.Tensor:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    use_canonical_presplit = resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    size_k = int(size_k)
    size_n = int(size_n)
    if weight.dtype != torch.uint8 or tuple(weight.shape[1:]) != (
        size_n,
        size_k // 2,
    ):
        raise ValueError(
            f"logical FP4 weight must be uint8 [E, {size_n}, {size_k // 2}], "
            f"got {weight.dtype} {tuple(weight.shape)}"
        )
    rp_shape = _w4a8_rp_shape(size_n, size_k)
    n_tiles = -(-size_n // 256)
    k_tiles = -(-size_k // 128)
    rp_words = _tensor_numel(rp_shape)
    has_tail = rp_words != size_n * (size_k // 8)
    # Gated W13 tails place each half's zero rows at a 128-row boundary so
    # the dynamic kernel's per-tile up/gate pairing stays aligned. The
    # interpretation of row_rotation shifts to "source row of the up half"
    # (numerically identical for the aligned case).
    half_rows = 0
    half_rows_pad = 0
    if has_tail and gated_half_rows is not None:
        half_rows = int(gated_half_rows)
        half_rows_pad = -(-half_rows // 128) * 128
        assert 2 * half_rows == size_n, (half_rows, size_n)
        assert 2 * half_rows_pad == n_tiles * 256, (half_rows_pad, n_tiles)
    if weight.is_cuda:
        weight_E = int(weight.shape[0])
        q_cols = size_k // 8
        chunk = _w4a8_convert_chunk_experts(
            weight_E=weight_E,
            scratch_elements_per_expert=size_n * q_cols,
            dtype=torch.int32,
        )
        block = 1024
        row_rot = 0 if row_rotation is None else int(row_rotation)
        weight_i32 = weight.view(torch.int32)
        # Ceil-tiled tails don't fit the source storage; write a fresh
        # destination and read the (never-aliased) source directly.
        out_i32 = (
            (torch.empty if allocate is None else allocate)(
                (weight_E, rp_words), dtype=torch.int32, device=weight.device
            )
            if has_tail
            else None
        )
        dst_expert_stride = rp_words
        blocks_per_tile = triton.cdiv(4096, block)
        for e0 in range(0, weight_E, chunk):
            e1 = min(weight_E, e0 + chunk)
            if has_tail:
                q_chunk = weight_i32[e0:e1].reshape(e1 - e0, size_n, q_cols)
                dst_chunk = out_i32[e0:e1]
            else:
                q_chunk = torch.empty(
                    (e1 - e0, size_n, q_cols),
                    dtype=torch.int32,
                    device=weight.device,
                )
                q_chunk.copy_(weight_i32[e0:e1].reshape(e1 - e0, size_n, q_cols))
                dst_chunk = weight_i32[e0:e1]
            total_programs = (e1 - e0) * n_tiles * k_tiles
            total_programs *= blocks_per_tile
            _qweight_to_w4a8_rp_kernel[(total_programs,)](
                q_chunk,
                dst_chunk,
                total_programs,
                n_tiles,
                k_tiles,
                q_cols,
                size_n,
                size_n * q_cols,
                dst_expert_stride,
                row_rot,
                half_rows,
                half_rows_pad,
                BLOCK=block,
                CANONICAL_PRESPLIT=use_canonical_presplit,
                num_warps=4,
            )
        base = out_i32 if has_tail else weight_i32
        return base.view(weight_E, *rp_shape)

    if has_tail:
        raise NotImplementedError(
            "ceil-tiled W4A8 repack tails are CUDA-only; move the weights to "
            f"a CUDA device (N={size_n}, K={size_k})"
        )
    q_scratch = torch.empty(
        (size_n, size_k // 8),
        dtype=torch.int32,
        device=weight.device,
    )
    weight_i32 = weight.view(torch.int32)
    for expert in range(int(weight.shape[0])):
        q_scratch.copy_(weight_i32[expert].reshape(size_n, size_k // 8))
        dst = weight_i32[expert].view(rp_shape)
        _copy_qweight_to_w4a8_rp_inplace(
            dst,
            q_scratch,
            size_k=size_k,
            size_n=size_n,
            row_rotation=row_rotation,
            weight_pack=resolved_pack,
        )
    return weight_i32.view(int(weight.shape[0]), *rp_shape)


def _logical_weight_to_w4a8_n64_inplace(
    weight: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    row_rotation: int | None = None,
    group_rows: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> torch.Tensor:
    """Repack exact N128 tiles with compact N64/K64 boundary tiles."""

    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    use_canonical_presplit = resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    size_k = int(size_k)
    size_n = int(size_n)
    group_rows = size_n if group_rows is None else int(group_rows)
    if size_n % 64 or size_k % 64 or group_rows % 64 or size_n % group_rows:
        raise ValueError(
            "exact W4A8 repack requires N, K, and group rows divisible by 64 "
            f"with whole row groups; got N={size_n}, K={size_k}, "
            f"group_rows={group_rows}"
        )
    if weight.dtype != torch.uint8 or tuple(weight.shape[1:]) != (
        size_n,
        size_k // 2,
    ):
        raise ValueError(
            f"logical FP4 weight must be uint8 [E, {size_n}, {size_k // 2}], "
            f"got {weight.dtype} {tuple(weight.shape)}"
        )
    if not weight.is_cuda:
        raise NotImplementedError("exact W4A8 repack currently requires CUDA weights")

    weight_E = int(weight.shape[0])
    q_cols = size_k // 8
    expert_words = size_n * q_cols
    weight_i32 = weight.view(torch.int32)
    chunk = _w4a8_convert_chunk_experts(
        weight_E=weight_E,
        scratch_elements_per_expert=expert_words,
        dtype=torch.int32,
    )
    row_rot = 0 if row_rotation is None else int(row_rotation)
    block = 256
    for e0 in range(0, weight_E, chunk):
        e1 = min(weight_E, e0 + chunk)
        q_chunk = torch.empty(
            (e1 - e0, size_n, q_cols),
            dtype=torch.int32,
            device=weight.device,
        )
        q_chunk.copy_(weight_i32[e0:e1].reshape(e1 - e0, size_n, q_cols))
        dst_chunk = weight_i32[e0:e1].reshape(-1)
        total_words = (e1 - e0) * expert_words
        _qweight_to_w4a8_n64_kernel[(triton.cdiv(total_words, block),)](
            q_chunk,
            dst_chunk,
            total_words,
            size_n,
            group_rows,
            q_cols,
            row_rot,
            BLOCK=block,
            CANONICAL_PRESPLIT=use_canonical_presplit,
            num_warps=4,
        )
    return weight_i32.view(weight_E, -1)


def _packed_w4a16_weight_to_w4a8_rp_inplace(
    packed_weight: torch.Tensor,
    *,
    size_k: int,
    size_n: int,
    row_rotation: int | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> torch.Tensor:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    use_canonical_presplit = resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
    size_k = int(size_k)
    size_n = int(size_n)
    packed = packed_weight.view(torch.int32)
    packed_shape = _w4a16_packed_weight_shape(size_k, size_n)
    if packed.dim() != 3 or tuple(packed.shape[1:]) != packed_shape:
        raise ValueError(
            f"W4A16 packed weight must be [E, {packed_shape[0]}, "
            f"{packed_shape[1]}], got {tuple(packed.shape)}"
        )
    rp_shape = _w4a8_rp_shape(size_n, size_k)
    if packed.is_cuda:
        weight_E = int(packed.shape[0])
        q_cols = size_k // 8
        chunk = _w4a8_convert_chunk_experts(
            weight_E=weight_E,
            scratch_elements_per_expert=size_n * q_cols,
            dtype=torch.int32,
        )
        block = 1024
        row_rot = 0 if row_rotation is None else int(row_rotation)
        src_expert_stride = _tensor_numel(packed_shape)
        dst_expert_stride = _tensor_numel(rp_shape)
        blocks_per_tile = triton.cdiv(4096, block)
        for e0 in range(0, weight_E, chunk):
            e1 = min(weight_E, e0 + chunk)
            q_scratch = torch.empty(
                (e1 - e0, size_n, q_cols),
                dtype=torch.int32,
                device=packed.device,
            )
            total_decode = (e1 - e0) * (size_k // 16) * (size_n // 64)
            _w4a16_packed_to_qweight_kernel[(total_decode,)](
                packed[e0:e1],
                q_scratch,
                total_decode,
                size_k // 16,
                size_n // 64,
                q_cols,
                src_expert_stride,
                size_n * q_cols,
                num_warps=4,
            )
            total_pack = (e1 - e0) * (size_n // 256) * (size_k // 128)
            total_pack *= blocks_per_tile
            _qweight_to_w4a8_rp_kernel[(total_pack,)](
                q_scratch,
                packed[e0:e1],
                total_pack,
                size_n // 256,
                size_k // 128,
                q_cols,
                size_n,
                size_n * q_cols,
                dst_expert_stride,
                row_rot,
                0,
                0,
                BLOCK=block,
                CANONICAL_PRESPLIT=use_canonical_presplit,
                num_warps=4,
            )
        return packed.view(weight_E, *rp_shape)

    q_scratch = torch.empty(
        (size_n, size_k // 8),
        dtype=torch.int32,
        device=packed.device,
    )
    for expert in range(int(packed.shape[0])):
        _decode_w4a16_packed_expert_to_qweight(
            packed[expert],
            q_scratch,
            size_k=size_k,
            size_n=size_n,
        )
        dst = packed[expert].view(rp_shape)
        _copy_qweight_to_w4a8_rp_inplace(
            dst,
            q_scratch,
            size_k=size_k,
            size_n=size_n,
            row_rotation=row_rotation,
            weight_pack=resolved_pack,
        )
    return packed.view(int(packed.shape[0]), *rp_shape)


def _recover_w4a16_e8m0_scale_expert(
    scale: torch.Tensor,
    grid_scratch: torch.Tensor,
    *,
    rows: int,
    k_dim: int,
) -> None:
    rows = int(rows)
    k_dim = int(k_dim)
    scale_cols = k_dim // 32
    packed = scale.view(torch.uint8)
    if packed.dim() != 2 or int(packed.shape[0]) != scale_cols:
        raise ValueError(
            f"packed E8M0 scale expert must be [{scale_cols}, >= {rows}], "
            f"got {tuple(packed.shape)}"
        )
    if int(packed.shape[1]) < rows or int(packed.shape[1]) % 64 != 0:
        raise ValueError(
            f"packed E8M0 scale expert second dim must be a multiple of 64 "
            f"and >= {rows}, got {int(packed.shape[1])}"
        )
    if grid_scratch.dtype != torch.uint8 or tuple(grid_scratch.shape) != (
        rows,
        scale_cols,
    ):
        raise ValueError(
            f"grid_scratch must be uint8 {(rows, scale_cols)}, "
            f"got {grid_scratch.dtype} {tuple(grid_scratch.shape)}"
        )

    perm = torch.tensor(
        [i + 8 * j for i in range(8) for j in range(8)],
        dtype=torch.long,
        device=packed.device,
    )
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(64, dtype=torch.long, device=packed.device)

    stage = torch.empty_like(packed)
    stage.view(-1, 4).copy_(packed.view(-1, 4)[:, [0, 2, 1, 3]])
    stage.copy_(stage.reshape(-1, 64)[:, inv_perm].reshape_as(stage))
    grid_scratch.copy_(stage.transpose(0, 1)[:rows])


def _copy_scale_grid_to_w4a8_sfb_inplace(
    dst: torch.Tensor,
    grid: torch.Tensor,
    *,
    rows: int,
    k_dim: int,
    row_rotation: int | None = None,
) -> None:
    rows = int(rows)
    k_dim = int(k_dim)
    nt = rows // 256
    kt = k_dim // 128
    if grid.dtype != torch.uint8 or tuple(grid.shape) != (rows, k_dim // 32):
        raise ValueError(
            f"scale grid must be uint8 {(rows, k_dim // 32)}, "
            f"got {grid.dtype} {tuple(grid.shape)}"
        )
    dst_u8 = dst.view(torch.uint8).view(nt, kt, 32, 8, 4)
    rotation = 0 if row_rotation is None else int(row_rotation)
    if rotation < 0 or rotation >= rows:
        raise ValueError(f"row_rotation={rotation} is invalid for rows={rows}")

    wrap_tmp: torch.Tensor | None = None
    for n_tile in range(nt):
        src_start = (n_tile * 256 + rotation) % rows
        if src_start + 256 <= rows:
            block = grid[src_start : src_start + 256]
        else:
            if wrap_tmp is None:
                wrap_tmp = torch.empty(
                    (256, k_dim // 32),
                    dtype=grid.dtype,
                    device=grid.device,
                )
            first = rows - src_start
            wrap_tmp[:first].copy_(grid[src_start:])
            wrap_tmp[first:].copy_(grid[: 256 - first])
            block = wrap_tmp
        src = block.reshape(32, 8, kt, 4).permute(2, 0, 1, 3)
        dst_u8[n_tile].copy_(src)


def _e8m0_scale_to_w4a8_sfb_inplace(
    scale: torch.Tensor,
    *,
    weight_E: int,
    rows: int,
    k_dim: int,
    row_rotation: int | None = None,
    gated_half_rows: int | None = None,
    allocate=None,
) -> torch.Tensor:
    weight_E = int(weight_E)
    rows = int(rows)
    k_dim = int(k_dim)
    scale_cols = k_dim // 32
    scale_u8 = scale.view(torch.uint8)
    is_logical, is_packed = _validate_e8m0_scale_w4a8_convertible(
        scale_u8,
        weight_E=weight_E,
        rows=rows,
        k_dim=k_dim,
    )
    sfb_shape = _w4a8_sfb_shape(rows, k_dim)
    n_tiles = -(-rows // 256)
    k_tiles = -(-k_dim // 128)
    sfb_bytes = _tensor_numel(sfb_shape) * 4
    has_tail = sfb_bytes != rows * (k_dim // 32)
    half_rows = 0
    half_rows_pad = 0
    if has_tail and gated_half_rows is not None:
        half_rows = int(gated_half_rows)
        half_rows_pad = -(-half_rows // 128) * 128
        assert 2 * half_rows == rows, (half_rows, rows)
    if scale.is_cuda:
        scale_cols = k_dim // 32
        rows_pad = rows if is_logical else int(scale_u8.shape[2])
        if rows_pad != rows:
            raise ValueError(
                "W4A8 in-place scale conversion requires unpadded E8M0 "
                f"scale storage; got rows={rows}, rows_pad={rows_pad}"
            )
        chunk = _w4a8_convert_chunk_experts(
            weight_E=weight_E,
            scratch_elements_per_expert=rows * scale_cols,
            dtype=torch.uint8,
        )
        block = 256
        row_rot = 0 if row_rotation is None else int(row_rotation)
        total_per_expert = rows * scale_cols
        source_stride = rows * scale_cols if is_logical else scale_cols * rows_pad
        # Ceil-tiled tails don't fit the source storage in place.
        out_u8 = (
            (torch.empty if allocate is None else allocate)(
                (weight_E, sfb_bytes), dtype=torch.uint8, device=scale.device
            )
            if has_tail
            else None
        )
        for e0 in range(0, weight_E, chunk):
            e1 = min(weight_E, e0 + chunk)
            chunk_experts = e1 - e0
            grid_scratch = torch.empty(
                (chunk_experts, rows, scale_cols),
                dtype=torch.uint8,
                device=scale.device,
            )
            total = chunk_experts * total_per_expert
            _e8m0_scale_to_grid_kernel[(triton.cdiv(total, block),)](
                scale_u8[e0:e1],
                grid_scratch,
                total,
                rows,
                scale_cols,
                rows_pad,
                source_stride,
                total_per_expert,
                is_logical,
                BLOCK=block,
                num_warps=4,
            )
            dst_chunk = out_u8[e0:e1] if has_tail else scale_u8[e0:e1]
            total_sfb = chunk_experts * sfb_bytes
            _grid_to_w4a8_sfb_kernel[(triton.cdiv(total_sfb, block),)](
                grid_scratch,
                dst_chunk,
                total_sfb,
                rows,
                scale_cols,
                n_tiles,
                k_tiles,
                total_per_expert,
                sfb_bytes,
                row_rot,
                half_rows,
                half_rows_pad,
                BLOCK=block,
                num_warps=4,
            )
        base = out_u8 if has_tail else scale_u8
        return base.view(torch.int32).view(weight_E, *sfb_shape)

    if has_tail:
        raise NotImplementedError(
            "ceil-tiled W4A8 scale tails are CUDA-only; move the scales to "
            f"a CUDA device (rows={rows}, K={k_dim})"
        )
    grid_scratch = torch.empty(
        (rows, scale_cols),
        dtype=torch.uint8,
        device=scale.device,
    )
    for expert in range(weight_E):
        if is_logical:
            grid_scratch.copy_(scale_u8[expert])
            grid_scratch.clamp_(max=247)
        else:
            _recover_w4a16_e8m0_scale_expert(
                scale_u8[expert],
                grid_scratch,
                rows=rows,
                k_dim=k_dim,
            )
        dst = scale_u8[expert].view(torch.int32).view(sfb_shape)
        _copy_scale_grid_to_w4a8_sfb_inplace(
            dst,
            grid_scratch,
            rows=rows,
            k_dim=k_dim,
            row_rotation=row_rotation,
        )
    return scale_u8.view(torch.int32).view(weight_E, *sfb_shape)


def _e8m0_scale_to_w4a8_n64_sfb_inplace(
    scale: torch.Tensor,
    *,
    weight_E: int,
    rows: int,
    k_dim: int,
    row_rotation: int | None = None,
    group_rows: int | None = None,
) -> torch.Tensor:
    """Repack E8M0 scales into exact N128 tiles with compact boundaries."""

    weight_E = int(weight_E)
    rows = int(rows)
    k_dim = int(k_dim)
    group_rows = rows if group_rows is None else int(group_rows)
    if rows % 64 or k_dim % 64 or group_rows % 64 or rows % group_rows:
        raise ValueError(
            "exact W4A8 scale repack requires N, K, and group rows divisible "
            f"by 64 with whole row groups; got N={rows}, K={k_dim}, "
            f"group_rows={group_rows}"
        )
    scale_cols = k_dim // 32
    scale_u8 = scale.view(torch.uint8)
    is_logical, _ = _validate_e8m0_scale_w4a8_convertible(
        scale_u8,
        weight_E=weight_E,
        rows=rows,
        k_dim=k_dim,
    )
    if not scale.is_cuda:
        raise NotImplementedError(
            "exact W4A8 scale repack currently requires CUDA scales"
        )
    rows_pad = rows if is_logical else int(scale_u8.shape[2])
    if rows_pad != rows:
        raise ValueError(
            "exact W4A8 in-place scale conversion requires unpadded E8M0 "
            f"storage; got rows={rows}, rows_pad={rows_pad}"
        )
    expert_bytes = rows * scale_cols
    chunk = _w4a8_convert_chunk_experts(
        weight_E=weight_E,
        scratch_elements_per_expert=expert_bytes,
        dtype=torch.uint8,
    )
    row_rot = 0 if row_rotation is None else int(row_rotation)
    source_stride = expert_bytes if is_logical else scale_cols * rows_pad
    block = 256
    for e0 in range(0, weight_E, chunk):
        e1 = min(weight_E, e0 + chunk)
        chunk_experts = e1 - e0
        grid_scratch = torch.empty(
            (chunk_experts, rows, scale_cols),
            dtype=torch.uint8,
            device=scale.device,
        )
        total_bytes = chunk_experts * expert_bytes
        _e8m0_scale_to_grid_kernel[(triton.cdiv(total_bytes, block),)](
            scale_u8[e0:e1],
            grid_scratch,
            total_bytes,
            rows,
            scale_cols,
            rows_pad,
            source_stride,
            expert_bytes,
            is_logical,
            BLOCK=block,
            num_warps=4,
        )
        _grid_to_w4a8_n64_sfb_kernel[(triton.cdiv(total_bytes, block),)](
            grid_scratch,
            scale_u8[e0:e1].reshape(-1),
            total_bytes,
            rows,
            group_rows,
            scale_cols,
            row_rot,
            BLOCK=block,
            num_warps=4,
        )
    return scale_u8.reshape(weight_E, -1).view(torch.int32)


def _validate_e8m0_scale_w4a8_convertible(
    scale_u8: torch.Tensor,
    *,
    weight_E: int,
    rows: int,
    k_dim: int,
) -> tuple[bool, bool]:
    weight_E = int(weight_E)
    rows = int(rows)
    k_dim = int(k_dim)
    scale_cols = k_dim // 32
    logical_shape = (weight_E, rows, scale_cols)
    packed_shape = (weight_E, scale_cols)
    is_logical = scale_u8.dim() == 3 and tuple(scale_u8.shape) == logical_shape
    is_packed = (
        scale_u8.dim() == 3
        and tuple(scale_u8.shape[:2]) == packed_shape
        and int(scale_u8.shape[2]) >= rows
        and int(scale_u8.shape[2]) % 64 == 0
    )
    if not is_logical and not is_packed:
        raise ValueError(
            "E8M0 scale must be logical [E, rows, K//32] or W4A16 packed "
            f"[E, K//32, rows_pad]; got {tuple(scale_u8.shape)}"
        )
    _w4a8_sfb_shape(rows, k_dim)
    return is_logical, is_packed


def _swap_w13_scale_halves_inplace(
    blockscale: torch.Tensor, *, rows: int, cols_blocks: int
) -> None:
    """Swap the FC1 half blocks of a FlashInfer vec16-swizzled scale stack."""
    u8 = blockscale.view(torch.uint8)
    E = u8.shape[0]
    rows_pad = align_up(rows, 128)
    cols_pad = align_up(cols_blocks, 4)
    grid = (
        u8.reshape(E, rows_pad // 128, cols_pad // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(E, rows_pad, cols_pad)
    )
    half = rows // 2
    swapped = torch.cat([grid[:, half:rows], grid[:, :half], grid[:, rows:]], dim=1)
    back = (
        swapped.reshape(E, rows_pad // 128, 4, 32, cols_pad // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(E, -1)
    )
    u8.reshape(E, -1).copy_(back)


# Storages already flipped to the kernel-native [up; gate] order, keyed by
# data_ptr. Values hold the tensors while active so the allocator cannot recycle
# a registered address; cleared by ``clear_tp_moe_caches()`` to release VRAM.
_W13_NORMALIZED_STORAGES: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def is_w13_normalized(w1_fp4: torch.Tensor, w1_blockscale: torch.Tensor) -> bool:
    """Return True if ``(w1_fp4, w1_blockscale)`` was already flipped to kernel ``w13`` order."""
    return (w1_fp4.data_ptr(), w1_blockscale.data_ptr()) in _W13_NORMALIZED_STORAGES


def _ensure_w13_kernel_order_inplace(
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    *,
    n: int,
    k: int,
    quant_mode: str = "nvfp4",
) -> None:
    """One-time in-place flip of gate-first ("w31") FC1 storage to kernel order.

    The gated micro/dynamic kernels consume fused FC1 weights as [up; gate]
    ("w13"). vLLM fuses [gate; up], so flip the caller's weight and block-scale
    storage once at first use, the load-time mirror of the W4A16 prepare-path
    row rotation. Mutates caller storage in place.
    """
    reg_key = (w1_fp4.data_ptr(), w1_blockscale.data_ptr())
    if reg_key in _W13_NORMALIZED_STORAGES:
        return
    if not w1_fp4.is_contiguous() or not w1_blockscale.is_contiguous():
        raise ValueError("w31 FC1 normalization requires contiguous w1 storage")
    w1_u8 = w1_fp4.view(torch.uint8)
    if w1_u8.dim() != 3 or int(w1_u8.shape[1]) != 2 * n:
        raise ValueError(
            f"w31 FC1 weights must be [E, 2n, K bytes]; got {tuple(w1_u8.shape)} "
            f"for n={n}"
        )
    E = int(w1_u8.shape[0])
    # Swap halves a few experts at a time to bound the temporary.
    per_expert = int(w1_u8.shape[1]) * int(w1_u8.shape[2])
    chunk = max(1, min(E, (32 << 20) // max(1, per_expert)))
    for e0 in range(0, E, chunk):
        sl = w1_u8[e0 : e0 + chunk]
        tmp = sl[:, :n].clone()
        sl[:, :n] = sl[:, n:]
        sl[:, n:] = tmp
    if quant_mode in ("w4a8_mx", "w8a8_mx"):
        # MXFP4 and MXFP8 sources carry plain [E, 2n, K//32] grids. Swap rows
        # directly (the byte width of the payload differs, the grid does not).
        grid = _as_e8m0_k32_grid(w1_blockscale, 2 * n, k, name="w1_blockscale")
        tmp = grid[:, :n].clone()
        grid[:, :n] = grid[:, n:]
        grid[:, n:] = tmp
    else:
        _swap_w13_scale_halves_inplace(w1_blockscale, rows=2 * n, cols_blocks=k // 16)
    _W13_NORMALIZED_STORAGES[reg_key] = (w1_fp4, w1_blockscale)


def _get_w6a8_weight_views(
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
    n: int,
    k: int,
    *,
    activation_spec: _ActivationKernelSpec,
    cache=None,
) -> _WeightViews:
    """Weight views for the prepared w6a8_mx (MX-FP6) expert layout.

    Mirrors ``_get_weight_views`` structurally, but the operands are the
    PreparedW6A8MXFP6Weights canonical tensors: packed FP6 code bytes
    ``[E, N, 3K//4]`` and MMA-swizzled UE8M0 scale atoms
    ``[E, pad128(N), pad4(K//32)]``.  The dynamic launch passes the permuted
    code views through Float8E4M3FN gmem pointers and the swizzled scale bytes
    through Float8E8M0FNU pointers (sf_vec_size 32).
    """
    global _LAST_WEIGHTS
    w1_n = activation_spec.w1_rows(n)
    w1_u8 = w1_fp4.view(torch.uint8)
    w2_u8 = w2_fp4.view(torch.uint8)
    if w1_u8.dim() != 3 or tuple(w1_u8.shape[1:]) != (w1_n, 3 * k // 4):
        raise ValueError(
            "w6a8_mx FC1 weights must be packed [E, w1_n, 3*k//4]; got "
            f"{tuple(w1_u8.shape)} for w1_n={w1_n}, k={k}"
        )
    if w2_u8.dim() != 3 or tuple(w2_u8.shape[1:]) != (k, 3 * n // 4):
        raise ValueError(
            "w6a8_mx FC2 weights must be packed [E, k, 3*n//4]; got "
            f"{tuple(w2_u8.shape)} for k={k}, n={n}"
        )
    if not w1_alphas.is_contiguous() or not w2_alphas.is_contiguous():
        raise ValueError("w1_alphas and w2_alphas must be contiguous")
    key = (
        w1_u8.data_ptr(),
        w1_blockscale.data_ptr(),
        w2_u8.data_ptr(),
        w2_blockscale.data_ptr(),
        w1_alphas.data_ptr(),
        w2_alphas.data_ptr(),
        activation_spec.activation,
        "w6a8_mx",
    )
    last_wkey, last_wval = _LAST_WEIGHTS if cache is None else (None, None)
    if last_wkey == key:
        return last_wval
    weight_cache = _WEIGHT_CACHE if cache is None else cache
    cached = weight_cache.get(key)
    if cached is not None:
        if cache is None:
            _LAST_WEIGHTS = (key, cached)
        return cached

    # Permute [E, rows, 3K//4] -> [rows, 3K//4, E] (view, no copy!) to match
    # the kernel's k-major [N, K_packed, E] weight tensors.
    w13 = w1_u8.permute(1, 2, 0)
    down = w2_u8.permute(1, 2, 0)
    w13_sf = w1_blockscale.view(torch.uint8)
    down_sf = w2_blockscale.view(torch.uint8)
    views = _WeightViews(
        w13=w13,
        down=down,
        w13_sf=w13_sf,
        down_sf=down_sf,
        w1_alpha=w1_alphas,
        w2_alpha=w2_alphas,
        w1_storage=w1_u8,
        w1_scale_storage=w13_sf,
        w2_storage=w2_u8,
        w2_scale_storage=down_sf,
    )
    # One FP6 code byte-triplet per four elements; the Float8E4M3FN element
    # type is conveyed via _gptr / compile-time fakes, so keep uint8 views.
    views.w13_fp4 = w13
    views.down_fp4 = down
    views.sfb_w13_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        w13_sf.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    views.sfb_down_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        down_sf.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    weight_cache[key] = views
    if cache is None:
        _LAST_WEIGHTS = (key, views)
    return views


def _resolve_w8a8_weight_views(
    w1_fp8: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
    n: int,
    k: int,
    *,
    activation_spec: _ActivationKernelSpec,
) -> _WeightViews:
    """Resolve the dynamic-launch views of prepared w8a8_mx (MXFP8) experts.

    Called once by weight preparation; the result is stored on the prepared
    container (``PreparedW8A8MXFP8Weights.launch_views``) and the launch path
    reads it without re-validating geometry.  The operands are the canonical
    tensors: byte-exact E4M3 codes ``[E, N, K]`` (gmem K extent == logical K,
    no 3:4 packing) and MMA-swizzled UE8M0 K/32 scale atoms
    ``[E, pad128(N), pad4(K//32)]``.  The dynamic launch passes the permuted
    code views through Float8E4M3FN gmem pointers and the swizzled scale bytes
    through Float8E8M0FNU pointers (sf_vec_size 32), so the native MmaMXF8Op
    consumes them directly.
    """
    w1_n = activation_spec.w1_rows(n)
    w1_u8 = w1_fp8.view(torch.uint8)
    w2_u8 = w2_fp8.view(torch.uint8)
    if w1_u8.dim() != 3 or tuple(w1_u8.shape[1:]) != (w1_n, k):
        raise ValueError(
            "w8a8_mx FC1 weights must be [E, w1_n, k] with one E4M3 byte per "
            f"element; got {tuple(w1_u8.shape)} for w1_n={w1_n}, k={k}"
        )
    if w2_u8.dim() != 3 or tuple(w2_u8.shape[1:]) != (k, n):
        raise ValueError(
            "w8a8_mx FC2 weights must be [E, k, n] with one E4M3 byte per "
            f"element; got {tuple(w2_u8.shape)} for k={k}, n={n}"
        )
    if not w1_alphas.is_contiguous() or not w2_alphas.is_contiguous():
        raise ValueError("w1_alphas and w2_alphas must be contiguous")

    # Permute [E, rows, K] -> [rows, K, E] (view, no copy!) to match the
    # kernel's k-major [N, K, E] weight tensors.
    w13 = w1_u8.permute(1, 2, 0)
    down = w2_u8.permute(1, 2, 0)
    down_sf = w2_blockscale.view(torch.uint8)
    w13_gate_sf = None
    if activation_spec.is_gated and n % _LEVEL_TILE_N != 0:
        # Non-128 intermediate: preparation swizzled the up and gate halves
        # independently ([2, E, pad128(n), pad4(k//32)]) for the kernel's
        # separate FC1 half descriptors.
        split_sf = w1_blockscale.view(torch.uint8)
        if split_sf.dim() != 4 or split_sf.shape[0] != 2:
            raise ValueError(
                "w8a8_mx with intermediate % 128 != 0 requires half-major "
                f"[2, E, rows, cols] FC1 scales; got {tuple(split_sf.shape)}"
            )
        w13_sf = split_sf[0]
        w13_gate_sf = split_sf[1]
    else:
        w13_sf = w1_blockscale.view(torch.uint8)
    views = _WeightViews(
        w13=w13,
        down=down,
        w13_sf=w13_sf,
        down_sf=down_sf,
        w1_alpha=w1_alphas,
        w2_alpha=w2_alphas,
        w1_storage=w1_u8,
        w1_scale_storage=w13_sf,
        w2_storage=w2_u8,
        w2_scale_storage=down_sf,
    )
    views.w13_gate_sf = w13_gate_sf
    # One E4M3 byte per element: the Float8E4M3FN element type is conveyed via
    # _gptr / compile-time fakes, so keep uint8 views here.
    views.w13_fp4 = w13
    views.down_fp4 = down
    views.sfb_w13_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        w13_sf.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    views.sfb_down_ptr = make_ptr(
        cutlass.Float8E8M0FNU,
        down_sf.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    return views


def _get_weight_views(
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
    n: int,
    k: int,
    *,
    activation_spec: _ActivationKernelSpec,
    quant_mode: str = "nvfp4",
    w13_layout: str = "w13",
    w13_normalized: bool = False,
    scale_views=None,
    cache=None,
    w1_prefill_global: torch.Tensor | None = None,
    w2_prefill_global: torch.Tensor | None = None,
) -> _WeightViews:
    """Create weight views from the expert-weight layout.

    For gated SwiGLU kernels, ``w1_fp4`` is `[E, 2*n, k//2]`; ``w13_layout``
    names the source half order ("w31"/gate-first sources are flipped to the
    kernel-native [up; gate] order in place, once per storage).
    For relu2 kernels, ``w1_fp4`` is `[E, n, k//2]`.
    """
    global _LAST_WEIGHTS
    quant_mode = _normalize_quant_mode(quant_mode)
    if quant_mode == "nvfp4" and w1_fp4.dtype == torch.int32:
        # NRV2 A4 retains row-major seed pairs and signed G128 scale bytes.
        views = _WeightViews(
            w13=w1_fp4.permute(1, 2, 0),
            down=w2_fp4.permute(1, 2, 0),
            w13_sf=w1_blockscale,
            down_sf=w2_blockscale,
            w1_alpha=w1_alphas,
            w2_alpha=w2_alphas,
            w1_storage=w1_fp4,
            w1_scale_storage=w1_blockscale,
            w2_storage=w2_fp4,
            w2_scale_storage=w2_blockscale,
            w1_prefill_global=w1_prefill_global,
            w2_prefill_global=w2_prefill_global,
        )
        views.w13_fp4 = views.w13
        views.down_fp4 = views.down
        views.sfb_w13_ptr = make_ptr(
            cutlass.Float8E4M3FN,
            w1_blockscale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        views.sfb_down_ptr = make_ptr(
            cutlass.Float8E4M3FN,
            w2_blockscale.data_ptr(),
            cute.AddressSpace.gmem,
            assumed_align=16,
        )
        return views
    if quant_mode == "w6a8_mx":
        # PreparedW6A8MXFP6Weights canonical storage: w1_fp4/w2_fp4 carry the
        # 3:4-packed FP6 code bytes ([E, N, 3K//4] uint8, already [up; gate])
        # and the blockscales carry the MMA-swizzled UE8M0 K/32 atoms
        # ([E, pad128(N), pad4(K//32)] uint8).  The dynamic kernel consumes
        # the packed bytes as Float8E4M3FN views with gmem K extent 3K/4
        # (expanded to byte-containers in smem) and rebuilds SF geometry from
        # the LOGICAL K, so the views are plain [N, 3K//4, E] permutes; the
        # FP4 K//2 view math and the in-place w31 flip below never apply.
        return _get_w6a8_weight_views(
            w1_fp4,
            w1_blockscale,
            w2_fp4,
            w2_blockscale,
            w1_alphas,
            w2_alphas,
            n,
            k,
            activation_spec=activation_spec,
            cache=cache,
        )
    if quant_mode == "w4a8_mx" and w1_fp4.dim() != 3:
        # In-place N256/K128-repacked storage (tiny_decode band): view flat as the
        # source-native 3-D shape for pointer plumbing. The prep rotation
        # already normalized the half order -- never flip rp storage in place.
        e_dim = w1_fp4.shape[0]
        # Ceil-tiled storage views back as ceil-row/col 3-D shapes (equal to
        # the logical shapes when the tiles divide exactly); consumers use rp
        # tile addressing from the base pointer, never these extents.
        w1_rows_pad = -(-activation_spec.w1_rows(n) // 256) * 256
        n_pad = -(-n // 128) * 128
        w1_fp4 = w1_fp4.view(torch.uint8).reshape(e_dim, w1_rows_pad, k // 2)
        w2_fp4 = w2_fp4.view(torch.uint8).reshape(e_dim, k, n_pad // 2)
        w1_blockscale = w1_blockscale.view(torch.uint8).reshape(
            e_dim, w1_rows_pad, k // 32
        )
        w2_blockscale = w2_blockscale.view(torch.uint8).reshape(e_dim, k, n_pad // 32)
        w13_layout = "w13"
    w13_layout = _normalize_w13_layout_for_activation(
        activation_spec.activation,
        w13_layout,
    )
    if w13_layout == "w31" and activation_spec.is_gated and not w13_normalized:
        _ensure_w13_kernel_order_inplace(
            w1_fp4, w1_blockscale, n=n, k=k, quant_mode=quant_mode
        )
    key = (
        w1_fp4.data_ptr(),
        w1_blockscale.data_ptr() if scale_views is None else scale_views[0].data_ptr(),
        w2_fp4.data_ptr(),
        w2_blockscale.data_ptr() if scale_views is None else scale_views[1].data_ptr(),
        w1_alphas.data_ptr(),
        w2_alphas.data_ptr(),
        activation_spec.activation,
        quant_mode if _is_w4a8_quant_mode(quant_mode) else "nvfp4",
    )
    last_wkey, last_wval = _LAST_WEIGHTS if cache is None else (None, None)
    if last_wkey == key:
        return last_wval
    weight_cache = _WEIGHT_CACHE if cache is None else cache
    cached = weight_cache.get(key)
    if cached is not None:
        if cache is None:
            _LAST_WEIGHTS = (key, cached)
        return cached

    # Permute [E, w1_n, k//2] → [w1_n, k//2, E] (view, no copy!)
    w13 = w1_fp4.permute(1, 2, 0)  # [w1_n, k//2, E]
    down = w2_fp4.permute(1, 2, 0)  # [k, n//2, E]

    # Compact contiguous scale storage for the FC1 weights.
    w1_n = activation_spec.w1_rows(n)
    bs_u8 = w1_blockscale.view(torch.uint8)
    w1_scale_storage = w1_blockscale
    w2_scale_storage = w2_blockscale
    if scale_views is not None:
        w13_sf, down_sf = scale_views
        w1_scale_storage, w2_scale_storage = scale_views
    elif quant_mode == "w4a8_mx":
        # MXFP4 sources carry checkpoint-native per-K/32 E8M0 grids
        # ([E, rows, K//32] bytes); there is no vec16 scale stack to view.
        # The w4a8 kernels never read the vec16 SF descriptors, so the
        # vec16 view slots are pointed at the grid bytes below purely to
        # plumb valid addresses through the launch.
        w13_sf = _as_e8m0_k32_grid(w1_blockscale, w1_n, k, name="w1_blockscale")
        down_sf = _as_e8m0_k32_grid(w2_blockscale, k, n, name="w2_blockscale")
        w1_scale_storage = w13_sf
        w2_scale_storage = down_sf
    else:
        w13_sf = as_grouped_scale_view(bs_u8, w1_n, k)
        down_sf = as_grouped_scale_view(w2_blockscale.view(torch.uint8), k, n)
    if not w1_alphas.is_contiguous() or not w2_alphas.is_contiguous():
        raise ValueError("w1_alphas and w2_alphas must be contiguous")

    sf_dtype = cutlass.Float8E4M3FN
    views = _WeightViews(
        w13=w13,
        down=down,
        w13_sf=w13_sf,
        down_sf=down_sf,
        w1_alpha=w1_alphas.reshape(-1),
        w2_alpha=w2_alphas,
        w1_storage=w1_fp4,
        w1_scale_storage=w1_scale_storage,
        w2_storage=w2_fp4,
        w2_scale_storage=w2_scale_storage,
    )
    # Keep as uint8 for dlpack compatibility: torch float4 types are not
    # supported by dlpack, and sglang may load weights as native float4.
    # The CUTLASS kernel receives the element type via _gptr / compile-time
    # dtype, not from the torch tensor dtype.
    views.w13_fp4 = w13.view(torch.uint8)
    views.down_fp4 = down.view(torch.uint8)
    views.sfb_w13_ptr = make_ptr(
        sf_dtype, w13_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )
    views.sfb_down_ptr = make_ptr(
        sf_dtype, down_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
    )
    if _is_w4a8_quant_mode(quant_mode):
        if quant_mode == "w4a8_nvfp4":
            dynamic_w13_storage = _pad_w4a8_grid_rows(
                w1_fp4,
                logical_n=n,
                is_gated=activation_spec.is_gated,
            )
            views.w13_fp4 = dynamic_w13_storage.permute(1, 2, 0).view(torch.uint8)
            w13_mx, w13_residual = _derive_w4a8_weight_grids(bs_u8, w1_n, k)
            down_mx, down_residual = _derive_w4a8_weight_grids(
                w2_blockscale.view(torch.uint8), k, n
            )
            views.sfb_w13_mx = _pad_w4a8_grid_rows(
                w13_mx,
                logical_n=n,
                is_gated=activation_spec.is_gated,
            )
            views.w13_residual = _pad_w4a8_grid_rows(
                w13_residual,
                logical_n=n,
                is_gated=activation_spec.is_gated,
            )
            views.sfb_down_mx = _pad_w4a8_grid_columns(
                down_mx,
                logical_n=n,
                elements_per_scale=32,
            )
            views.down_residual = _pad_w4a8_grid_columns(
                down_residual,
                logical_n=n,
                elements_per_scale=16,
            )
        else:
            # w4a8_mx: the checkpoint E8M0 K/32 grids feed the kernel
            # directly. Residuals stay None: the w4a8_mx kernel neither
            # stages nor reads them (const_expr-gated) and the launch
            # substitutes dummy pointers.
            views.sfb_w13_mx = w13_sf
            views.sfb_down_mx = down_sf
    weight_cache[key] = views
    if cache is None:
        _LAST_WEIGHTS = (key, views)
    return views


def _ensure_dynamic_nvfp4_tail_views(
    views: _WeightViews,
    n: int,
    k: int,
    *,
    activation_spec: _ActivationKernelSpec,
    immutable_scales: bool,
) -> None:
    del immutable_scales
    # 32-aligned widths run the swapped FC1, which reads the gate half from the
    # joint scale plane; only 16-mod-32 widths need independently aligned halves.
    if n % 32 != 16:
        return
    needs_split = activation_spec.is_gated and views.w13_up_sf is None
    needs_pad = views.dynamic_down_fp4 is None
    if (needs_split or needs_pad) and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "dynamic NVFP4 tail weight views must be materialized before CUDA graph capture"
        )
    if needs_split:
        views.w13_up_sf, views.w13_gate_sf = _split_gated_nvfp4_scale_views(
            views.w1_scale_storage,
            n,
            k,
        )
    if needs_pad:
        views.dynamic_down_fp4, views.dynamic_down_sf = _pad_nvfp4_down_for_tma(
            views.w2_storage,
            views.w2_scale_storage,
            k,
            n,
        )


# --------------------------------------------------------------------------
# Prepared W4A8 weight representation
# --------------------------------------------------------------------------


def _w4a8_trellis_weight_views(
    prepared: object,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
) -> _WeightViews:
    """Micro-launch views for the trellis-native w4a8 representation.

    The trellis payloads are opaque byte streams to the launch ABI, and the
    micro trellis arm reads no weight block scales. The w13 scale slot
    therefore carries the per-expert boundary rotations (fp16, [E, 3*I]
    ordinary or [E, 6*I] with an intermediate Hadamard); the compact micro
    launch rebinds it as the rotation operand and fetches the shared value table from the
    per-device cache.
    """

    if not w1_alphas.is_contiguous() or not w2_alphas.is_contiguous():
        raise ValueError("w1_alphas and w2_alphas must be contiguous")
    rotations = prepared.intermediate_rotations
    if rotations.dtype != torch.float16:
        raise TypeError("trellis intermediate rotations must be fp16")
    rotations = rotations.contiguous()
    w13 = prepared.w13.contiguous().view(torch.uint8).reshape(-1)
    w2 = prepared.w2.contiguous().view(torch.uint8).reshape(-1)
    # A TrellisMX bundle carries real UE8M0 sfb planes; the W4A16 trellis
    # bundle carries only the boundary rotations, and the W4A8 scale slots are
    # then compile-time dead.
    dummy = prepared.w2_scale
    w13_scale = getattr(prepared, "w13_sfb", None)
    w2_scale = getattr(prepared, "w2_sfb", None)
    return _WeightViews(
        w13=w13,
        down=w2,
        w13_sf=dummy if w13_scale is None else w13_scale,
        down_sf=dummy if w2_scale is None else w2_scale,
        w1_alpha=w1_alphas,
        w2_alpha=w2_alphas,
        w1_storage=w13,
        w1_scale_storage=rotations,
        w2_storage=w2,
        w2_scale_storage=dummy if w2_scale is None else w2_scale,
    )


def _w4a8_prepared_dict(prepared: object) -> dict[str, torch.Tensor]:
    """Normalize public prepared metadata to the dynamic launch ABI."""

    if isinstance(prepared, dict):
        values = prepared
    elif getattr(prepared, "weight_layout", None) == "trellis_t256":
        # Trellis-native representation: the rp slots carry the
        # projection-major payloads and the sfb slots carry the fp16 boundary
        # rotations. The dynamic launch keys trellis mode off that dtype; the
        # kernel's SFB operands are compile-time dead (identity UE8M0 word).
        # A TrellisMX bundle additionally exposes its released UE8M0 planes in
        # the logical (``sfb_*_mx``) slots, which is the operand the release's
        # own monolithic arm reads (p8_native_kernel.py:326-328).
        values = {
            "w13_rp": prepared.w13,
            "w13_sfb": prepared.intermediate_rotations,
            "w2_rp": prepared.w2,
            "w2_sfb": prepared.intermediate_rotations,
        }
        w13_scale = getattr(prepared, "w13_scale", None)
        w2_scale = getattr(prepared, "w2_scale", None)
        if isinstance(w13_scale, torch.Tensor) and isinstance(w2_scale, torch.Tensor):
            values["w13_logical_scale"] = w13_scale
            values["w2_logical_scale"] = w2_scale
        boundary = getattr(prepared, "boundary", None)
        if boundary is not None:
            # Not a tensor: the prepared input/output stage ops the launch
            # calls to fill the A operands.
            values["boundary"] = boundary
    else:
        values = {
            name: getattr(prepared, name)
            for name in ("w13_rp", "w13_sfb", "w2_rp", "w2_sfb")
        }
    for name, value in values.items():
        if name in ("boundary", "weight_pack", "n64_repack"):
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"prepared W4A8 {name} must be a tensor")
    return values


def _w4a8_prepared_weight_views(
    prepared: object,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
) -> _WeightViews:
    """Build pointer carriers when source-native storage was compacted.

    Every source-layout operand is compile-time dead in the repacked W4A8
    specialization.  Reuse the prepared tensors as valid pointer carriers so
    serving does not need to retain a second copy of the logical weights.
    """

    if not w1_alphas.is_contiguous() or not w2_alphas.is_contiguous():
        raise ValueError("w1_alphas and w2_alphas must be contiguous")
    views = _w4a8_prepared_dict(prepared)
    w13_rp = views["w13_rp"]
    w13_sfb = views["w13_sfb"]
    # TrellisMX: the released logical UE8M0 planes feed the sfb_*_mx operands
    # (what the release's monolithic arm consumes); the repacked sfb planes
    # stay available on the prepared bundle for the split-materialized arms.
    w13_logical = views.get("w13_logical_scale")
    w2_logical = views.get("w2_logical_scale")
    w2_rp = views["w2_rp"]
    w2_sfb = views["w2_sfb"]
    return _WeightViews(
        w13=w13_rp,
        down=w2_rp,
        w13_sf=w13_sfb,
        down_sf=w2_sfb,
        w1_alpha=w1_alphas,
        w2_alpha=w2_alphas,
        w1_storage=w13_rp,
        w1_scale_storage=w13_sfb,
        w2_storage=w2_rp,
        w2_scale_storage=w2_sfb,
        w13_fp4=w13_rp,
        down_fp4=w2_rp,
        sfb_w13_mx=w13_sfb if w13_logical is None else w13_logical,
        sfb_down_mx=w2_sfb if w2_logical is None else w2_logical,
    )


def _require_unit_weight_alphas(
    w1_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    *,
    context: str,
) -> None:
    unit_alphas = bool(
        torch.all(w1_global_scale == 1.0).item()
        and torch.all(w2_global_scale == 1.0).item()
    )
    if not unit_alphas:
        raise RuntimeError(f"{context} requires unit w1/w2 global scales")


def _w4a8_weight_pack_of(prepared: object) -> str:
    """Resolve the declared W4A8 weight_pack from a prepared payload."""
    if prepared is None:
        return W4A8_DEFAULT_WEIGHT_PACK
    if isinstance(prepared, dict):
        return normalize_w4a8_weight_pack(prepared.get("weight_pack"))
    return normalize_w4a8_weight_pack(getattr(prepared, "weight_pack", None))


def _prepare_w4a8_from_e8m0_source(
    *,
    w1_fp4: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    activation: str,
    params_dtype: torch.dtype,
    source_format: str,
    w13_layout: str,
    n64_repack: bool = False,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    allocate=None,
    scale_allocate=None,
) -> _PreparedW4A8Weights:
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    source_format = _normalize_fp4_source_format(source_format)
    if source_format != "fp4_e8m0_k32":
        raise ValueError(
            "W4A8 preparation requires source_format='fp4_e8m0_k32', "
            f"got {source_format!r}"
        )
    activation = normalize_moe_activation(activation)
    w13_layout = _normalize_w13_layout_for_activation(activation, w13_layout)
    _require_unit_weight_alphas(
        w1_global_scale,
        w2_global_scale,
        context="W4A8 preparation",
    )

    if w1_fp4.dtype != torch.uint8 or w2_fp4.dtype != torch.uint8:
        raise TypeError(
            "W4A8 preparation requires logical uint8 FP4 weights; "
            f"got w1={w1_fp4.dtype}, w2={w2_fp4.dtype}"
        )
    if w1_fp4.dim() != 3 or w2_fp4.dim() != 3:
        raise ValueError(
            "W4A8 preparation requires logical rank-3 FP4 weights; "
            f"got w1={tuple(w1_fp4.shape)}, w2={tuple(w2_fp4.shape)}"
        )
    weight_E = int(w1_fp4.shape[0])
    if int(w2_fp4.shape[0]) != weight_E:
        raise ValueError(
            "W4A8 preparation expert count mismatch: "
            f"w1={int(w1_fp4.shape[0])}, w2={int(w2_fp4.shape[0])}"
        )
    k = int(w2_fp4.shape[1])
    n = int(w2_fp4.shape[2]) * 2
    if int(w1_fp4.shape[2]) * 2 != k:
        raise ValueError(
            "W4A8 preparation hidden size mismatch: "
            f"w1 K={int(w1_fp4.shape[2]) * 2}, w2 K={k}"
        )
    w1_rows = _activation_w1_rows(activation, n)
    expected_w1_shape = (weight_E, w1_rows, k // 2)
    expected_w2_shape = (weight_E, k, n // 2)
    if tuple(w1_fp4.shape) != expected_w1_shape:
        raise ValueError(
            "W4A8 preparation requires w1 logical shape "
            f"{expected_w1_shape}; got {tuple(w1_fp4.shape)}"
        )
    if tuple(w2_fp4.shape) != expected_w2_shape:
        raise ValueError(
            "W4A8 preparation requires w2 logical shape "
            f"{expected_w2_shape}; got {tuple(w2_fp4.shape)}"
        )
    _as_e8m0_k32_grid(w1_blockscale, w1_rows, k, name="w1_blockscale")
    _as_e8m0_k32_grid(w2_blockscale, k, n, name="w2_blockscale")

    is_gated = is_gated_moe_activation(activation)
    row_rotation = n if w13_layout == "w31" and is_gated else None
    if n64_repack:
        w13_rp = _logical_weight_to_w4a8_n64_inplace(
            w1_fp4,
            size_k=k,
            size_n=w1_rows,
            row_rotation=row_rotation,
            group_rows=n if is_gated else None,
            weight_pack=resolved_pack,
        )
        w2_rp = _logical_weight_to_w4a8_n64_inplace(
            w2_fp4,
            size_k=n,
            size_n=k,
            weight_pack=resolved_pack,
        )
        w13_sfb = _e8m0_scale_to_w4a8_n64_sfb_inplace(
            w1_blockscale,
            weight_E=weight_E,
            rows=w1_rows,
            k_dim=k,
            row_rotation=row_rotation,
            group_rows=n if is_gated else None,
        )
        w2_sfb = _e8m0_scale_to_w4a8_n64_sfb_inplace(
            w2_blockscale,
            weight_E=weight_E,
            rows=k,
            k_dim=n,
        )
    else:
        w13_rp = _logical_weight_to_w4a8_rp_inplace(
            w1_fp4,
            size_k=k,
            size_n=w1_rows,
            row_rotation=row_rotation,
            gated_half_rows=n if is_gated else None,
            allocate=allocate,
            weight_pack=resolved_pack,
        )
        w2_rp = _logical_weight_to_w4a8_rp_inplace(
            w2_fp4,
            size_k=n,
            size_n=k,
            allocate=allocate,
            weight_pack=resolved_pack,
        )
        w13_sfb = _e8m0_scale_to_w4a8_sfb_inplace(
            w1_blockscale,
            weight_E=weight_E,
            rows=w1_rows,
            k_dim=k,
            row_rotation=row_rotation,
            gated_half_rows=n if is_gated else None,
            allocate=scale_allocate,
        )
        w2_sfb = _e8m0_scale_to_w4a8_sfb_inplace(
            w2_blockscale,
            weight_E=weight_E,
            rows=k,
            k_dim=n,
            allocate=scale_allocate,
        )
    return _PreparedW4A8Weights(
        w13_rp=w13_rp,
        w13_sfb=w13_sfb,
        w2_rp=w2_rp,
        w2_sfb=w2_sfb,
        num_experts=weight_E,
        hidden_size=k,
        intermediate_size=n,
        params_dtype=params_dtype,
        source_format=source_format,
        w13_layout=w13_layout,
        n64_repack=n64_repack,
        weight_pack=resolved_pack,
    )


def _prepare_w6a8_from_mxfp6_source(
    *,
    w1_fp6: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_global_scale: torch.Tensor,
    w2_fp6: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    activation: str,
    source_format: str,
    w13_layout: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
):
    """Prepare packed MX-FP6 experts for the w6a8_mx dynamic-kernel port.

    Weight codes stay source-native ([E, N, 3K//4] uint8); UE8M0 grids are
    swizzled to the MMA layout and per-expert alphas come from the
    ``*_weight_scale_2`` globals divided by the reciprocal activation global
    scales.  Returns a
    :class:`b12x.moe._shared.kernels.w6a8.PreparedW6A8MXFP6Weights`.
    """
    from b12x.moe._shared.kernels.w6a8 import prepare_w6a8_mxfp6_weights

    source_format = _normalize_fp4_source_format(source_format)
    if source_format != "mxfp6_e2m3":
        raise ValueError(
            "W6A8 preparation requires source_format='mxfp6_e2m3', "
            f"got {source_format!r}"
        )
    activation = normalize_moe_activation(activation)
    if activation != "silu":
        raise ValueError(
            f"W6A8 MX-FP6 preparation currently requires silu, got {activation!r}"
        )
    w13_layout = _normalize_w13_layout_for_activation(activation, w13_layout)
    if w13_layout != "w13":
        raise NotImplementedError(
            "w6a8_mx: gate-first ('w31') FC1 row rotation of packed FP6 "
            "storage pending kernel port; fuse FC1 as [up; gate] ('w13')"
        )
    return prepare_w6a8_mxfp6_weights(
        w13_packed=w1_fp6,
        w13_scale=w1_blockscale,
        w13_scale_2=w1_global_scale,
        w2_packed=w2_fp6,
        w2_scale=w2_blockscale,
        w2_scale_2=w2_global_scale,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )


def _prepare_w8a8_from_mxfp8_source(
    *,
    w1_fp8: torch.Tensor,
    w1_blockscale: torch.Tensor,
    w1_global_scale: torch.Tensor | None,
    w2_fp8: torch.Tensor,
    w2_blockscale: torch.Tensor,
    w2_global_scale: torch.Tensor | None,
    a1_gscale: torch.Tensor | None,
    a2_gscale: torch.Tensor | None,
    activation: str,
    source_format: str,
    w13_layout: str,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
):
    """Prepare MXFP8 experts and resolve their dynamic-launch views.

    Weight codes stay source-native and byte-exact ([E, N, K] uint8, no
    requantization and no re-packing); UE8M0 grids are validated and swizzled
    to the MMA layout by the canonical helpers, and per-expert alphas come
    from the ``*_weight_scale_2`` globals divided by the reciprocal activation
    global scales.  Checkpoints without those globals pass ``None`` and run with
    unit alphas, which is the same arithmetic as an E4M3 x UE8M0 dequantization
    with no extra per-expert factor.  A gate-first ("w31") FC1 is rotated to kernel order
    here, while the payload and its scale grid are still both unswizzled, so
    the row flip and the MMA swizzle cannot disagree about which row is which.
    Returns a
    :class:`b12x.moe._shared.kernels.w8a8.PreparedW8A8MXFP8Weights` whose
    ``launch_views`` carry the validated kernel operand views and pointers.
    """
    from b12x.moe._shared.kernels.w8a8 import prepare_w8a8_mxfp8_weights

    source_format = _normalize_fp4_source_format(source_format)
    if source_format != "mxfp8_e8m0_k32":
        raise ValueError(
            "W8A8 preparation requires source_format='mxfp8_e8m0_k32', "
            f"got {source_format!r}"
        )
    activation = normalize_moe_activation(activation)
    if activation not in {"silu", "situ", "relu2"}:
        raise ValueError(
            f"W8A8 MXFP8 preparation requires silu, situ, or relu2, got {activation!r}"
        )
    w13_layout = _normalize_w13_layout_for_activation(activation, w13_layout)
    if is_gated_moe_activation(activation) and w13_layout == "w31":
        _ensure_w13_kernel_order_inplace(
            w1_fp8,
            w1_blockscale,
            n=intermediate_size,
            k=hidden_size,
            quant_mode="w8a8_mx",
        )
    prepared = prepare_w8a8_mxfp8_weights(
        w13_values=w1_fp8,
        w13_scale=w1_blockscale,
        w13_scale_2=w1_global_scale,
        w2_values=w2_fp8,
        w2_scale=w2_blockscale,
        w2_scale_2=w2_global_scale,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation=activation,
    )
    # Geometry and pointer resolution happen here, once per prepared layer;
    # the launch path reads launch_views directly.
    launch_views = _resolve_w8a8_weight_views(
        prepared.w13_values,
        prepared.w13_sf_swizzled,
        prepared.w2_values,
        prepared.w2_sf_swizzled,
        prepared.w13_alpha,
        prepared.w2_alpha,
        intermediate_size,
        hidden_size,
        activation_spec=_get_activation_kernel_spec(activation, quant_mode="w8a8_mx"),
    )
    return replace(prepared, launch_views=launch_views)


def _prepare_modelopt_nvfp4_runtime_alphas(
    w1_global_scale: torch.Tensor,
    a1_gscale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    a2_gscale: torch.Tensor,
    *,
    weight_E: int | None = None,
    allocate=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare W4A4 runtime alphas from raw ModelOpt NVFP4 scales.

    ModelOpt stores per-expert weight global scales separately from activation
    input scales. The existing NVFP4 W4A4 kernels consume
    ``weight_global_scale * input_scale`` while vLLM exposes reciprocal input
    scales in ``a*_gscale``. Keep that conversion in B12X preparation so
    integrations do not mutate checkpoint-owned scale tensors in-place.
    """
    if weight_E is None:
        weight_E = int(
            w1_global_scale.shape[0]
            if w1_global_scale.ndim == 2
            else w1_global_scale.numel()
        )
    w1_scale = _prepare_fc1_scale_vector(
        w1_global_scale,
        weight_E,
        name="w1_global_scale",
    )
    w2_scale = _prepare_expert_scale_vector(
        w2_global_scale,
        weight_E,
        name="w2_global_scale",
    )
    a1_recip = _prepare_expert_scale_vector(a1_gscale, weight_E, name="a1_gscale")
    a2_recip = _prepare_expert_scale_vector(a2_gscale, weight_E, name="a2_gscale")
    w1_runtime = (torch.empty if allocate is None else allocate)(
        w1_scale.shape, dtype=w1_scale.dtype, device=w1_scale.device
    )
    w2_runtime = (torch.empty if allocate is None else allocate)(
        w2_scale.shape, dtype=w2_scale.dtype, device=w2_scale.device
    )
    torch.div(
        w1_scale, a1_recip[:, None] if w1_scale.ndim == 2 else a1_recip, out=w1_runtime
    )
    torch.div(w2_scale, a2_recip, out=w2_runtime)
    return w1_runtime.contiguous(), w2_runtime.contiguous()


def plan_b12x_fp4_moe_weights(
    *,
    quant_modes: str | Sequence[str],
    source_format: str,
    activation: str,
    params_dtype: torch.dtype,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    csf_inline_scales: bool = False,
    w13_layout: str = "w13",
    w4a16_layout: PreparedWeightLayout | str | None = None,
    trellis_bits: int | float | None = None,
    trellis_tile_config: tuple[int, int, int, int] | None = None,
    intermediate_hadamard: bool | None = None,
    trellis_codebook: str | None = None,
    trellis_rate_granularity: str | None = None,
    trellis_pair_kinds: Sequence[str] | frozenset[str] | None = None,
    trellis_tier_bits: Sequence[int | float] | None = None,
    intermediate_hadamard_blocks: tuple[int, int] | None = None,
    nrv2_group_size: int | None = None,
) -> MoEWeightPreparationPlan:
    """Plan the one canonical weight allocation used by selected recipes."""

    source_format = _normalize_fp4_source_format(source_format)
    activation = normalize_moe_activation(activation)
    w13_layout = _normalize_w13_layout_for_activation(activation, w13_layout)
    modes = (quant_modes,) if isinstance(quant_modes, str) else tuple(quant_modes)
    if not modes:
        raise ValueError("quant_modes must contain at least one recipe")
    specs = tuple(
        make_moe_spec(
            quant_mode=_normalize_quant_mode_for_source(mode, source_format),
            source_format=source_format,
            activation=activation,
            io_dtype=str(params_dtype).removeprefix("torch."),
            w13_layout=w13_layout,
            nrv2_group_size=nrv2_group_size,
        )
        for mode in modes
    )
    result = plan_moe_weight_preparation(
        specs,
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        w4a16_layout=w4a16_layout,
        trellis_bits=trellis_bits,
        trellis_tile_config=trellis_tile_config,
        intermediate_hadamard=intermediate_hadamard,
        trellis_codebook=trellis_codebook,
        trellis_rate_granularity=trellis_rate_granularity,
        trellis_pair_kinds=trellis_pair_kinds,
        trellis_tier_bits=trellis_tier_bits,
        intermediate_hadamard_blocks=intermediate_hadamard_blocks,
    )

    return replace(
        result,
        csf_inline_scales=bool(csf_inline_scales),
    )


def prepare_b12x_fp4_moe_weights(
    *,
    plan: MoEWeightPreparationPlan,
    params_dtype: torch.dtype,
    w1_fp4: torch.Tensor | None = None,
    w2_fp4: torch.Tensor | None = None,
    w1_global_scale: torch.Tensor | None = None,
    w2_global_scale: torch.Tensor | None = None,
    w1_blockscale: torch.Tensor | None = None,
    w2_blockscale: torch.Tensor | None = None,
    a1_gscale: torch.Tensor | None = None,
    a2_gscale: torch.Tensor | None = None,
    exl3_layer: object | None = None,
    exl3_device: torch.device | str | None = None,
    dummy_scale: torch.Tensor | None = None,
    immutable_input_scales: bool = False,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    allocate=None,
    scale_allocate=None,
) -> B12XFP4ExpertWeights:
    """Transfer source tensors into the planner-selected runtime owner.

    immutable_input_scales promises that input scale values cannot change
    until this owner and its captured graphs are discarded. It permits a
    preparation-time equality proof without changing mutable-scale callers.
    """

    if not isinstance(plan, MoEWeightPreparationPlan):
        raise TypeError("plan must be a MoEWeightPreparationPlan")
    actual_dtype = str(params_dtype).removeprefix("torch.")
    if actual_dtype != plan.io_dtype:
        raise ValueError(
            f"params_dtype={actual_dtype!r} does not match plan dtype={plan.io_dtype!r}"
        )
    resolved_w4a8_weight_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    if (
        resolved_w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK
        and WeightPreparationTransform.W4A8_QMMA not in plan.transforms
    ):
        raise ValueError(
            f"w4a8_weight_pack={resolved_w4a8_weight_pack!r} is only supported "
            "for W4A8 QMMA-repacked expert weights"
        )
    if plan.source_format == "exl3":
        from b12x.moe._shared.kernels.w4a16.exl3 import (
            Exl3Layer,
            prepare_exl3_moe_weights,
        )

        if not isinstance(exl3_layer, Exl3Layer):
            raise ValueError(
                "exl3 preparation requires exl3_layer, a Exl3Layer extent from "
                "read_exl3_layer"
            )
        if exl3_device is None:
            raise ValueError(
                "exl3 preparation requires exl3_device, the CUDA device that "
                "owns the prepared weights"
            )
        if len(plan.quant_modes) != 1 or not plan.quant_modes <= frozenset(
            {"w4a16", "w4a8_mx"}
        ):
            raise ValueError(
                "exl3 weights support exactly one of quant_mode='w4a16' or "
                "quant_mode='w4a8_mx'"
            )
        manifest = exl3_layer.manifest
        if manifest.codebook != plan.trellis_codebook:
            raise ValueError(
                f"exl3 manifest codebook {manifest.codebook!r} does not match "
                f"the plan's trellis_codebook {plan.trellis_codebook!r}"
            )
        if manifest.rates.bits is not None and manifest.rates.bits != plan.trellis_bits:
            raise ValueError(
                f"exl3 manifest declares bits={manifest.rates.bits}; the plan "
                f"declares trellis_bits={plan.trellis_bits}"
            )
        if manifest.rates.structure != (plan.trellis_rate_granularity or "uniform"):
            raise ValueError(
                "exl3 manifest rate structure "
                f"{manifest.rates.structure!r} does not match the plan's "
                f"{plan.trellis_rate_granularity!r}"
            )
        if (manifest.rates.pair_kinds or None) != plan.trellis_pair_kinds:
            raise ValueError(
                "exl3 manifest pair kinds do not match the plan's trellis_pair_kinds"
            )
        if manifest.hadamard.intermediate_hadamard != plan.intermediate_hadamard:
            raise ValueError(
                "exl3 manifest intermediate-Hadamard declaration does not match the plan"
            )
        if (
            manifest.geometry.num_experts != plan.num_experts
            or manifest.geometry.hidden_size != plan.hidden_size
        ):
            raise ValueError(
                "exl3 manifest geometry does not match the plan's expert "
                "count or hidden size"
            )
        if exl3_layer.local_intermediate_size != plan.intermediate_size:
            raise ValueError(
                f"exl3 extent covers {exl3_layer.local_intermediate_size} "
                "intermediate channels; the plan declares "
                f"{plan.intermediate_size}"
            )
        value = prepare_exl3_moe_weights(
            exl3_layer,
            activation=plan.activation,
            device=exl3_device,
            params_dtype=torch.float16,
            tile_config=plan.trellis_tile_config,
            dummy_scale=dummy_scale,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode=next(iter(plan.quant_modes)),
            layout=PreparedWeightLayout.TRELLIS_NATIVE,
            value=value,
        )
        input_scale = torch.ones((), dtype=torch.float32, device=value.w13.device)
        return B12XFP4ExpertWeights(
            plan=plan,
            a1_gscale=a1_gscale if a1_gscale is not None else input_scale,
            w1_fp4=value.w13,
            w1_blockscale=value.w13_scale,
            w1_alphas=value.w13_global_scale,
            a2_gscale=a2_gscale if a2_gscale is not None else input_scale,
            w2_fp4=value.w2,
            w2_blockscale=value.w2_scale,
            w2_alphas=value.w2_global_scale,
            representation=representation,
        )
    if w1_fp4 is None or w2_fp4 is None:
        raise ValueError("weight preparation requires both w1_fp4 and w2_fp4")

    required_tensors = {
        "w1_global_scale": w1_global_scale,
        "w2_global_scale": w2_global_scale,
        "w1_blockscale": w1_blockscale,
        "w2_blockscale": w2_blockscale,
        "a1_gscale": a1_gscale,
        "a2_gscale": a2_gscale,
    }
    unit_alpha_recipe = WeightPreparationTransform.W8A8_MXFP8 in plan.transforms
    if unit_alpha_recipe:
        # Raw MXFP8 checkpoints without *_weight_scale_2 globals or calibrated
        # activation scales run with unit per-expert alphas (pure E4M3 x UE8M0
        # dequantization) and scalar unit activation global scales.
        for name in ("w1_global_scale", "w2_global_scale", "a1_gscale", "a2_gscale"):
            required_tensors.pop(name)
    missing = sorted(name for name, value in required_tensors.items() if value is None)
    if missing:
        raise ValueError(
            "non-Trellis weight preparation is missing: " + ", ".join(missing)
        )
    if unit_alpha_recipe and a1_gscale is None:
        a1_gscale = torch.ones((), dtype=torch.float32, device=w1_fp4.device)
    if unit_alpha_recipe and a2_gscale is None:
        a2_gscale = torch.ones((), dtype=torch.float32, device=w1_fp4.device)
    assert w1_blockscale is not None and w2_blockscale is not None

    if int(w1_fp4.shape[0]) != plan.num_experts:
        raise ValueError(
            f"w1 expert count {int(w1_fp4.shape[0])} does not match "
            f"plan expert count {plan.num_experts}"
        )

    if not unit_alpha_recipe:
        w1_runtime_alphas = _prepare_fc1_scale_vector(
            w1_global_scale,
            plan.num_experts,
            name="w1_global_scale",
        )
        w2_runtime_alphas = _prepare_expert_scale_vector(
            w2_global_scale,
            plan.num_experts,
            name="w2_global_scale",
        )
    else:
        # w8a8_mx: _prepare_w8a8_from_mxfp8_source owns the per-expert runtime alphas.
        w1_runtime_alphas = None
        w2_runtime_alphas = None
    if plan.prepares_runtime_alphas:
        assert w1_global_scale is not None and w2_global_scale is not None
        assert a1_gscale is not None and a2_gscale is not None
        w1_runtime_alphas, w2_runtime_alphas = _prepare_modelopt_nvfp4_runtime_alphas(
            w1_global_scale,
            a1_gscale,
            w2_global_scale,
            a2_gscale,
            weight_E=plan.num_experts,
            allocate=allocate,
        )

    representation: _PreparedWeightRepresentation | None = None
    if WeightPreparationTransform.W4A16_NATIVE in plan.transforms:
        if representation is not None:
            raise AssertionError("weight plan selected multiple prepared layouts")
        from b12x.moe._shared.kernels.w4a16.prepare import (
            prepare_w4a16_e8m0_native_weights,
            prepare_w4a16_modelopt_native_weights,
        )

        if plan.source_format == "modelopt_nvfp4":
            value = prepare_w4a16_modelopt_native_weights(
                w1_fp4,
                w1_blockscale,
                w1_global_scale,
                w2_fp4,
                w2_blockscale,
                w2_global_scale,
                activation=plan.activation,
                params_dtype=params_dtype,
                source_format=plan.source_format,
                w13_layout=plan.w13_layout,
                allocate=allocate,
                scale_allocate=scale_allocate,
            )
        elif plan.source_format == "fp4_e8m0_k32":
            value = prepare_w4a16_e8m0_native_weights(
                w1_fp4,
                w1_blockscale,
                w1_global_scale,
                w2_fp4,
                w2_blockscale,
                w2_global_scale,
                activation=plan.activation,
                params_dtype=params_dtype,
                w13_layout=plan.w13_layout,
                allocate=allocate,
                scale_allocate=scale_allocate,
            )
        else:
            raise AssertionError(
                f"planner selected native W4A16 for {plan.source_format!r}"
            )
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=PreparedWeightLayout.SOURCE_NATIVE,
            value=value,
        )

    if WeightPreparationTransform.W4A16_PACKED in plan.transforms:
        if representation is not None:
            raise AssertionError("weight plan selected multiple prepared layouts")
        from b12x.moe._shared.kernels.w4a16.prepare import (
            prepare_w4a16_packed_weights,
        )

        value = prepare_w4a16_packed_weights(
            w1_fp4,
            w1_blockscale,
            w1_global_scale,
            w2_fp4,
            w2_blockscale,
            w2_global_scale,
            activation=plan.activation,
            params_dtype=params_dtype,
            source_format=plan.source_format,
            w13_layout=plan.w13_layout,
            reuse_input_storage=True,
            allocate=allocate,
            scale_allocate=scale_allocate,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=PreparedWeightLayout.MMA_PACKED,
            value=value,
        )

    if WeightPreparationTransform.W4A8_QMMA in plan.transforms:
        if representation is not None:
            raise AssertionError("weight plan selected multiple prepared layouts")
        value = _prepare_w4a8_from_e8m0_source(
            w1_fp4=w1_fp4,
            w1_blockscale=w1_blockscale,
            w1_global_scale=w1_global_scale,
            w2_fp4=w2_fp4,
            w2_blockscale=w2_blockscale,
            w2_global_scale=w2_global_scale,
            activation=plan.activation,
            params_dtype=params_dtype,
            source_format=plan.source_format,
            w13_layout=plan.w13_layout,
            n64_repack=(
                plan.intermediate_size % 128 == 64
                and is_gated_moe_activation(plan.activation)
            ),
            weight_pack=resolved_w4a8_weight_pack,
            allocate=allocate,
            scale_allocate=scale_allocate,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w4a8_mx",
            layout=PreparedWeightLayout.QMMA_REPACKED,
            value=value,
        )

    if WeightPreparationTransform.W6A8_MXFP6 in plan.transforms:
        if representation is not None:
            raise AssertionError("weight plan selected multiple prepared layouts")
        # For the mxfp6_e2m3 source, the w1_fp4/w2_fp4 arguments carry the
        # packed FP6 code bytes and the blockscales carry unswizzled UE8M0
        # K/32 grids.
        value = _prepare_w6a8_from_mxfp6_source(
            w1_fp6=w1_fp4,
            w1_blockscale=w1_blockscale,
            w1_global_scale=w1_global_scale,
            w2_fp6=w2_fp4,
            w2_blockscale=w2_blockscale,
            w2_global_scale=w2_global_scale,
            a1_gscale=a1_gscale,
            a2_gscale=a2_gscale,
            activation=plan.activation,
            source_format=plan.source_format,
            w13_layout=plan.w13_layout,
            num_experts=plan.num_experts,
            hidden_size=plan.hidden_size,
            intermediate_size=plan.intermediate_size,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w6a8_mx",
            layout=PreparedWeightLayout.SOURCE_NATIVE,
            value=value,
        )

    if WeightPreparationTransform.W8A8_MXFP8 in plan.transforms:
        if representation is not None:
            raise AssertionError("weight plan selected multiple prepared layouts")
        # For the mxfp8_e8m0_k32 source, the w1_fp4/w2_fp4 arguments carry the
        # raw E4M3 code bytes (one per element) and the blockscales carry
        # unswizzled UE8M0 K/32 grids.
        value = _prepare_w8a8_from_mxfp8_source(
            w1_fp8=w1_fp4,
            w1_blockscale=w1_blockscale,
            w1_global_scale=w1_global_scale,
            w2_fp8=w2_fp4,
            w2_blockscale=w2_blockscale,
            w2_global_scale=w2_global_scale,
            a1_gscale=a1_gscale,
            a2_gscale=a2_gscale,
            activation=plan.activation,
            source_format=plan.source_format,
            w13_layout=plan.w13_layout,
            num_experts=plan.num_experts,
            hidden_size=plan.hidden_size,
            intermediate_size=plan.intermediate_size,
        )
        representation = _PreparedWeightRepresentation(
            quant_mode="w8a8_mx",
            layout=PreparedWeightLayout.SOURCE_NATIVE,
            value=value,
        )

    canonical_w1 = w1_fp4
    canonical_s1 = w1_blockscale
    canonical_a1 = w1_runtime_alphas
    if canonical_a1 is not None and canonical_a1.ndim == 2:
        if plan.quant_modes != frozenset({"nvfp4"}) or not is_gated_moe_activation(
            plan.activation
        ):
            raise ValueError("paired FC1 gains require gated NVFP4 A4 preparation")
        if plan.w13_layout == "w31":
            flipped = canonical_a1.flip(1).contiguous()
            if allocate is not None and plan.prepares_runtime_alphas:
                canonical_a1.copy_(flipped)
            else:
                canonical_a1 = flipped
                if allocate is not None:
                    canonical_a1 = allocate(
                        canonical_a1.shape,
                        dtype=canonical_a1.dtype,
                        device=canonical_a1.device,
                    ).copy_(canonical_a1)
    canonical_w2 = w2_fp4
    canonical_s2 = w2_blockscale
    canonical_a2 = w2_runtime_alphas
    source_mode_selected = bool({"nvfp4", "w4a8_nvfp4"} & plan.quant_modes)
    if representation is not None and not source_mode_selected:
        value = representation.value
        canonical_w1 = getattr(value, "w13_rp", getattr(value, "w13", None))
        canonical_s1 = getattr(value, "w13_sfb", getattr(value, "w13_scale", None))
        canonical_w2 = getattr(value, "w2_rp", getattr(value, "w2", None))
        canonical_s2 = getattr(value, "w2_sfb", getattr(value, "w2_scale", None))
        canonical_a1 = getattr(value, "w13_global_scale", canonical_a1)
        canonical_a2 = getattr(value, "w2_global_scale", canonical_a2)
        if not all(
            isinstance(tensor, torch.Tensor)
            for tensor in (canonical_w1, canonical_s1, canonical_w2, canonical_s2)
        ):
            raise RuntimeError(
                "prepared representation is missing canonical runtime tensors"
            )

    return B12XFP4ExpertWeights(
        plan=plan,
        a1_gscale=a1_gscale,
        w1_fp4=canonical_w1,
        w1_blockscale=canonical_s1,
        w1_alphas=canonical_a1,
        a2_gscale=a2_gscale,
        w2_fp4=canonical_w2,
        w2_blockscale=canonical_s2,
        w2_alphas=canonical_a2,
        representation=representation,
        immutable_input_scales=immutable_input_scales,
    )


def prepare_b12x_iq2_xs_weights(
    *, plan, weights, allocate=None
) -> B12XFP4ExpertWeights:
    """Own compact IQ2_XS planes through the canonical expert package."""
    from b12x.moe._shared.kernels.w4a16.iq2_xs import prepare_iq2_xs_moe_weights

    value = prepare_iq2_xs_moe_weights(
        weights.w13,
        weights.w2,
        hidden_size=plan.hidden_size,
        intermediate_size=plan.intermediate_size,
        num_experts=plan.num_experts,
        activation=plan.activation,
        w13_layout=plan.w13_layout,
        codec=weights.codec,
        allocate=allocate,
    )
    unit = (torch.empty if allocate is None else allocate)(
        (), dtype=torch.float32, device=value.w13.device
    ).fill_(1)
    return B12XFP4ExpertWeights(
        plan=plan,
        a1_gscale=unit,
        a2_gscale=unit,
        w1_fp4=value.w13,
        w2_fp4=value.w2,
        w1_blockscale=value.w13_scale,
        w2_blockscale=value.w2_scale,
        w1_alphas=value.w13_global_scale,
        w2_alphas=value.w2_global_scale,
        representation=_PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=PreparedWeightLayout(weights.codec + "_compact"),
            value=value,
        ),
    )


def _prepare_nrv_scale_vector(
    tensor: torch.Tensor | None,
    num_experts: int,
    device: torch.device,
    name: str,
    allocate=None,
) -> torch.Tensor:
    from b12x._lib.quant.global_scale import prepare_fp32_global_scale

    out = prepare_fp32_global_scale(
        tensor,
        num_elements=num_experts,
        device=device,
        label=f"NRV2 {name}",
        allow_none_as_ones=True,
        allow_higher_ndim=True,
        allocate=allocate,
    )
    assert out is not None
    return out


def prepare_b12x_nrv1_weights(
    *, plan, weights, group_size=128, allocate=None
) -> B12XFP4ExpertWeights:
    """Own compact PRQ1 (NRV1 dual32) planes through the canonical expert package."""
    from b12x.moe._shared.kernels.w4a16.nrv2 import prepare_nrv1_moe_weights

    value = prepare_nrv1_moe_weights(
        weights.w13_seeds,
        weights.w13_scales,
        weights.w2_seeds,
        weights.w2_scales,
        hidden_size=plan.hidden_size,
        intermediate_size=plan.intermediate_size,
        num_experts=plan.num_experts,
        activation=plan.activation,
        w13_layout=plan.w13_layout,
        group_size=group_size,
        w13_global_scale=weights.w13_global_scale,
        w2_global_scale=weights.w2_global_scale,
        allocate=allocate,
    )
    with torch.inference_mode(False):
        unit = (torch.empty if allocate is None else allocate)(
            (plan.num_experts,), dtype=torch.float32, device=value.w13.device
        ).fill_(1)
    return B12XFP4ExpertWeights(
        plan=plan,
        a1_gscale=unit,
        a2_gscale=unit,
        immutable_input_scales=True,
        w1_fp4=value.w13,
        w2_fp4=value.w2,
        w1_blockscale=value.w13_scale,
        w2_blockscale=value.w2_scale,
        w1_alphas=value.w13_global_scale,
        w2_alphas=value.w2_global_scale,
        representation=_PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=PreparedWeightLayout.NRV1_COMPACT,
            value=value,
        ),
    )


def prepare_b12x_nrv2_weights(
    *, plan, weights, group_size, allocate=None
) -> B12XFP4ExpertWeights:
    """Own compact NRV2 planes through the canonical expert package."""
    from b12x.moe._shared.kernels.w4a16.nrv2 import prepare_nrv2_moe_weights

    use_a4 = "nvfp4" in plan.quant_modes
    value = prepare_nrv2_moe_weights(
        weights.w13_seeds,
        weights.w13_scales,
        weights.w2_seeds,
        weights.w2_scales,
        hidden_size=plan.hidden_size,
        intermediate_size=plan.intermediate_size,
        num_experts=plan.num_experts,
        activation=plan.activation,
        w13_layout=plan.w13_layout,
        group_size=group_size,
        activation_mode="a4" if use_a4 else "a16",
        w13_global_scale=weights.w13_global_scale,
        w2_global_scale=weights.w2_global_scale,
        allocate=allocate,
    )
    device = value.w13.device
    has_optional = any(
        getattr(weights, name) is not None
        for name in (
            "w13_global_scale",
            "w2_global_scale",
            "w13_prefill_global",
            "w2_prefill_global",
            "a1_gscale",
            "a2_gscale",
        )
    )
    if use_a4 and has_optional:
        a1_gscale = _prepare_nrv_scale_vector(
            weights.a1_gscale, plan.num_experts, device, "a1_gscale", allocate
        )
        a2_gscale = _prepare_nrv_scale_vector(
            weights.a2_gscale, plan.num_experts, device, "a2_gscale", allocate
        )
        has_prefill_global = (
            weights.w13_prefill_global is not None
            or weights.w2_prefill_global is not None
        )
        if has_prefill_global:
            w1_pg = _prepare_nrv_scale_vector(
                weights.w13_prefill_global,
                plan.num_experts,
                device,
                "w13_prefill_global",
                allocate,
            )
            w2_pg = _prepare_nrv_scale_vector(
                weights.w2_prefill_global,
                plan.num_experts,
                device,
                "w2_prefill_global",
                allocate,
            )
        else:
            w1_pg = None
            w2_pg = None
        alloc = torch.empty if allocate is None else allocate
        with torch.inference_mode(False):
            w1_alphas = alloc((plan.num_experts,), dtype=torch.float32, device=device)
            w2_alphas = alloc((plan.num_experts,), dtype=torch.float32, device=device)
            w1_num = (
                value.w13_global_scale * w1_pg
                if w1_pg is not None
                else value.w13_global_scale
            )
            w2_num = (
                value.w2_global_scale * w2_pg
                if w2_pg is not None
                else value.w2_global_scale
            )
            torch.div(w1_num, a1_gscale, out=w1_alphas)
            torch.div(w2_num, a2_gscale, out=w2_alphas)
        w1_prefill_global = w1_pg
        w2_prefill_global = w2_pg
    else:
        with torch.inference_mode(False):
            unit = (torch.empty if allocate is None else allocate)(
                (plan.num_experts,), dtype=torch.float32, device=device
            ).fill_(1)
        a1_gscale = unit
        a2_gscale = unit
        w1_alphas = value.w13_global_scale
        w2_alphas = value.w2_global_scale
        w1_prefill_global = None
        w2_prefill_global = None
    return B12XFP4ExpertWeights(
        plan=plan,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        immutable_input_scales=True,
        w1_fp4=value.w13,
        w2_fp4=value.w2,
        w1_blockscale=value.w13_scale,
        w2_blockscale=value.w2_scale,
        w1_alphas=w1_alphas,
        w2_alphas=w2_alphas,
        w1_prefill_global=w1_prefill_global,
        w2_prefill_global=w2_prefill_global,
        representation=_PreparedWeightRepresentation(
            quant_mode="nvfp4" if use_a4 else "w4a16",
            layout=PreparedWeightLayout.NRV2_COMPACT,
            value=value,
        ),
    )


def prepare_b12x_trellis_v2_weights(
    *,
    plan: MoEWeightPreparationPlan,
    source: object,
    weights: object,
    device: torch.device | str | None = None,
    staging: object | None = None,
    rotation_dtype: torch.dtype | None = None,
    allocate=None,
) -> B12XFP4ExpertWeights:
    """Prepare canonical v2 trellis tensors into the normal expert owner."""

    from b12x.moe.fused_moe.source import TrellisSource
    from b12x.moe.fused_moe.trellis import prepare_trellis_weights
    from b12x.moe.fused_moe.weights import TrellisWeights

    if not isinstance(source, TrellisSource):
        raise TypeError("source must be a TrellisSource")
    if not isinstance(weights, TrellisWeights):
        raise TypeError("trellis preparation requires TrellisWeights")
    params_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }.get(plan.io_dtype)
    if params_dtype is None:
        raise TypeError(f"unsupported trellis activation dtype {plan.io_dtype!r}")
    effective_params_dtype = (
        rotation_dtype
        if rotation_dtype is not None
        else (
            torch.float16
            if source.config.transform.projection.kind != "none"
            else params_dtype
        )
    )
    value = prepare_trellis_weights(
        source,
        weights,
        activation=plan.activation,
        params_dtype=effective_params_dtype,
        num_experts=plan.num_experts,
        hidden_size=plan.hidden_size,
        intermediate_size=plan.intermediate_size,
        device=device,
        staging=staging,
        tile_config=plan.trellis_tile_config,
        allocate=allocate,
    )
    representation = _PreparedWeightRepresentation(
        quant_mode="w4a16",
        layout=PreparedWeightLayout.TRELLIS_NATIVE,
        value=value,
    )
    alloc = torch.empty if allocate is None else allocate
    unit_input = alloc((), dtype=torch.float32, device=value.w13.device).fill_(1)
    return B12XFP4ExpertWeights(
        plan=plan,
        a1_gscale=unit_input,
        w1_fp4=value.w13,
        w1_blockscale=value.w13_scale,
        w1_alphas=value.w13_global_scale,
        a2_gscale=unit_input,
        w2_fp4=value.w2,
        w2_blockscale=value.w2_scale,
        w2_alphas=value.w2_global_scale,
        representation=representation,
    )


#: TrellisMX runs the dynamic kernel's pre-quantized-A mode: the prepared input
#: boundary writes the A payload and UE8M0 scales, and the kernel runs no FC1
#: activation producer. Preparation's program planning and the prepared payload
#: both read this, so the planned kernel is the one the run launches.
_TRELLISMX_PRE_QUANTIZED_A = True

#: What every prepared TrellisMX record declares, fixed: the W4A8 trellis arm,
#: the small-M arm and an attached P8 runtime all execute exactly this, so a
#: record (or a ``dataclasses.replace`` of one) declaring anything else is
#: rejected instead of being planned for one computation and run as another.
_TRELLISMX_RECORD_INVARIANTS = (
    ("source_format", "trellismx"),
    ("trellis_codebook", "procedural_npk"),
    ("trellis_exact_hadamard", True),
    ("trellis_fp32_boundary", True),
    ("trellis_pre_quantized_a", _TRELLISMX_PRE_QUANTIZED_A),
    ("weight_layout", "trellis_t256"),
    ("scale_format", "e8m0_k32"),
    ("w13_layout", "w13"),
    ("params_dtype", torch.bfloat16),
)


@dataclass(frozen=True, kw_only=True)
class _PreparedW4A8TrellisWeights:
    """One rank-local TrellisMX layer in the W4A8 trellis prepared layout.

    ``w13``/``w2`` are the released ``int16`` carriers unchanged (the W4A8
    trellis arm's payload ABI is the same assembled ``[K16, N16, 16*bits]``
    tile order the W4A16 arm uses), ``*_sfb`` are the released UE8M0 K32
    planes repacked by ``_e8m0_scale_to_w4a8_sfb_inplace`` exactly as the
    release's own loader does, and ``intermediate_rotations`` is the fp16
    coupled-boundary rotation set (values followed by the appended per-expert
    sign draw). The fields in ``_TRELLISMX_RECORD_INVARIANTS`` are not
    configurable.
    """

    w13: torch.Tensor
    w2: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor
    w13_sfb: torch.Tensor
    w2_sfb: torch.Tensor
    intermediate_rotations: torch.Tensor
    gate_suh: torch.Tensor
    up_suh: torch.Tensor
    down_svh: torch.Tensor
    w13_global_scale: torch.Tensor
    w2_global_scale: torch.Tensor
    num_experts: int
    hidden_size: int
    intermediate_size: int
    params_dtype: torch.dtype
    trellis_bits: int
    trellis_codebook: str = "procedural_npk"
    trellis_alphabet: str = "e4m3"
    per_expert_rates: bool = False
    per_expert_assignment_digest: str | None = None
    # The coupled boundary divides by the exact Sylvester norm and keeps its
    # per-expert arithmetic in FP32.
    trellis_exact_hadamard: bool = True
    trellis_fp32_boundary: bool = True
    # The kernel runs no FC1 activation producer; the prepared input boundary
    # writes the A payload and UE8M0 scales itself.
    trellis_pre_quantized_a: bool = _TRELLISMX_PRE_QUANTIZED_A
    # The coupled boundary as prepared, graph-capturable ops bound to this
    # layer's released vectors (input stage before the kernel, output stage
    # after it).
    boundary: object | None = None
    source_format: str = "trellismx"
    w13_layout: str = "w13"
    weight_layout: str = "trellis_t256"
    scale_format: str = "e8m0_k32"
    # Whether every UE8M0 byte keeps the small-M arm's fp16 weight-scale product
    # exact (see _TRELLISMX_SMALLM_EXACT_SCALE_BYTES); otherwise small m runs the
    # grouped arm, whose tensor cores consume the scales directly.
    smallm_exact_scales: bool = False
    # The external P8 runtime that serves this layer instead of this package's
    # arms (``fused_moe.trellismx_p8``); it is verified against, and owned by,
    # this record.
    p8: object | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        for name in (
            "w13",
            "w2",
            "w13_scale",
            "w2_scale",
            "w13_sfb",
            "w2_sfb",
            "intermediate_rotations",
            "gate_suh",
            "up_suh",
            "down_svh",
            "w13_global_scale",
            "w2_global_scale",
        ):
            if not isinstance(getattr(self, name), torch.Tensor):
                raise TypeError(f"prepared W4A8 trellis {name} must be a tensor")
        if self.w13.dtype != torch.int16 or self.w2.dtype != torch.int16:
            raise TypeError("prepared W4A8 trellis carriers must stay int16")
        try:
            normalize_trellis_bits(self.trellis_bits, allowed=(2, 3, 4))
        except ValueError as exc:
            raise ValueError(
                f"prepared W4A8 trellis bits must be 2, 3 or 4; got {self.trellis_bits!r}"
            ) from exc
        if self.trellis_alphabet not in ("e4m3", "e2m1", "hybrid"):
            raise ValueError(
                "prepared W4A8 trellis alphabet must be 'e4m3', 'e2m1', or "
                f"'hybrid'; got {self.trellis_alphabet!r}"
            )
        if self.intermediate_rotations.dtype != torch.float16:
            raise TypeError("prepared W4A8 trellis rotations must be fp16")
        for name, required in _TRELLISMX_RECORD_INVARIANTS:
            value = getattr(self, name)
            if type(value) is not type(required) or value != required:
                raise ValueError(
                    f"prepared TrellisMX records fix {name}={required!r}; got {value!r}"
                )
        if self.p8 is not None:
            from .trellismx_p8 import TrellisMxP8Attachment, TrellisMxP8Descriptor

            if not isinstance(self.p8, (TrellisMxP8Attachment, TrellisMxP8Descriptor)):
                raise TypeError(
                    "attach a P8 runtime with trellismx_p8.attach_trellismx_p8_runtime"
                )
            self.p8.check_record(self)

    def validate_owner(self, owner: "B12XFP4ExpertWeights") -> None:
        """Reject an expert bundle that does not execute this record's tensors."""

        if self.p8 is not None:
            self.p8.check_owner(owner, self)


#: UE8M0 bytes for which the small-M arm's fp16 product ``w * 2**(b - 127)`` is
#: exact. Decoded procedural-NPK weights span 2**-9 .. 8 (E4M3 with three
#: mantissa bits), so the product is exact iff 2**-9 * 2**s >= 2**-24 (no fp16
#: underflow) and 8 * 2**s <= 65504 (no overflow), i.e. s in [-15, 12].
_TRELLISMX_SMALLM_EXACT_SCALE_BYTES = (112, 139)


def prepare_b12x_trellis_w4a8_weights(
    *,
    plan: MoEWeightPreparationPlan,
    source: object,
    weights: object,
    device: torch.device | str | None = None,
) -> B12XFP4ExpertWeights:
    """Prepare a released TrellisMX sidecar for the W4A8 trellis recipe.

    Lossless by construction: the ``int16`` carriers are transferred as they
    are, the UE8M0 planes are only *repacked* (byte-preserving permutation of
    the same 32-byte K blocks), and a CSF slab is expanded to the identical
    UE8M0 bytes.  Nothing is requantized, rounded or re-encoded.
    """

    from b12x.moe.fused_moe.source import TrellisSource
    from b12x.moe.fused_moe.trellis import (
        _effective_input_scales,
        _effective_intermediate_scales,
        _effective_output_scales,
    )
    from b12x.moe.fused_moe.trellis_layout import append_intermediate_signs
    from b12x.moe.fused_moe.trellismx import (
        PER_EXPERT_RATES,
        TrellisMxPerExpertWeights,
        TrellisMxWeights,
    )

    if not isinstance(source, TrellisSource):
        raise TypeError("source must be a TrellisSource")
    if source.source_format != "trellismx":
        raise ValueError(
            "prepare_b12x_trellis_w4a8_weights requires source_format='trellismx'; "
            f"got {source.source_format!r}"
        )
    if not isinstance(weights, (TrellisMxWeights, TrellisMxPerExpertWeights)):
        raise TypeError(
            "trellismx preparation requires TrellisMxWeights or TrellisMxPerExpertWeights"
        )
    if not isinstance(plan, MoEWeightPreparationPlan):
        raise TypeError("plan must be a MoEWeightPreparationPlan")
    if plan.quant_modes != frozenset({"w4a8_mx"}):
        raise ValueError(
            "trellismx lowers onto the W4A8 trellis recipe only; the plan "
            f"declares {sorted(plan.quant_modes)}"
        )
    if plan.trellis_codebook != "procedural_npk":
        raise ValueError(
            "trellismx requires trellis_codebook='procedural_npk'; got "
            f"{plan.trellis_codebook!r}"
        )
    if not plan.intermediate_hadamard:
        raise ValueError(
            "trellismx requires the coupled intermediate-Hadamard boundary"
        )
    if plan.intermediate_hadamard_blocks != (128, 128):
        raise ValueError(
            "trellismx requires coupled-boundary expert blocks (128, 128); got "
            f"{plan.intermediate_hadamard_blocks}"
        )
    if plan.io_dtype != "bfloat16" or plan.activation != "silu":
        # Every TrellisMX execution path (the fused boundary kernels, the
        # small-M arm, a P8 runtime) takes BF16 activations through silu-cap10.
        raise ValueError(
            "trellismx executes BF16 silu; the plan declares "
            f"io_dtype={plan.io_dtype!r}, activation={plan.activation!r}"
        )

    experts = int(plan.num_experts)
    hidden = int(plan.hidden_size)
    local = int(plan.intermediate_size)
    bits = int(normalize_trellis_bits(plan.trellis_bits, allowed=(2, 3, 4)))
    hidden_tiles = hidden // 16
    local_tiles = local // 16
    stream_words = 16 * bits
    for name in ("num_experts", "hidden_size", "intermediate_size"):
        value = int(getattr(plan, name))
        if value <= 0:
            raise ValueError(f"trellismx plan {name} must be positive")

    # Kernel tiling the W4A8 trellis arm requires (K16/N16 windows, 128-wide
    # activation boundary, K32 scale groups).
    if hidden % 128 or local % 128:
        raise ValueError(
            "trellismx requires hidden_size % 128 == 0 and intermediate_size "
            f"% 128 == 0; got H={hidden}, I={local}"
        )

    if device is None:
        if isinstance(weights, TrellisMxPerExpertWeights):
            device = next(iter(weights.w13_banks.values())).device
        else:
            device = weights.w13.device
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        # ``torch.device("cuda") != torch.device("cuda:0")``; the scale
        # validators compare device identity, so resolve the index once here.
        device = torch.device("cuda", torch.cuda.current_device())

    def to_device(tensor: torch.Tensor, *, name: str) -> torch.Tensor:
        if tensor.device.type not in ("cpu", "cuda"):
            raise ValueError(f"{name} must live on CPU or CUDA")
        return tensor.to(device=device)

    per_expert_rates = False
    per_expert_assignment_digest: str | None = None
    if isinstance(weights, TrellisMxPerExpertWeights):
        from b12x.moe._shared.p8.rates import (
            pack_per_expert_streams_cpu,
            per_expert_assignment_sha256,
        )

        rate_set = tuple(rate for rate in PER_EXPERT_RATES if rate in weights.w13_banks)
        w13_cpu, w2_cpu, rates_cpu, w13_base_cpu, w2_base_cpu = (
            pack_per_expert_streams_cpu(
                weights.w13_banks,
                weights.w2_banks,
                weights.expert_rates,
                weights.expert_slots,
                rate_set=rate_set,
                hidden=hidden,
                intermediate=local,
            )
        )
        per_expert_rates = True
        per_expert_assignment_digest = per_expert_assignment_sha256(
            rates_cpu, w13_base_cpu, w2_base_cpu
        )
        w13 = w13_cpu.to(device=device).view(torch.int16).reshape(-1).contiguous()
        w2 = w2_cpu.to(device=device).view(torch.int16).reshape(-1).contiguous()
    else:
        w13 = to_device(weights.w13, name="w13_trellis")
        w2 = to_device(weights.w2, name="w2_trellis")
        expected_w13 = (2, experts, hidden_tiles, local_tiles, stream_words)
        expected_w2 = (experts, local_tiles, hidden_tiles, stream_words)
        if tuple(w13.shape) != expected_w13:
            raise ValueError(
                f"w13_trellis must have shape {expected_w13}; got {tuple(w13.shape)}"
            )
        if tuple(w2.shape) != expected_w2:
            raise ValueError(
                f"w2_trellis must have shape {expected_w2}; got {tuple(w2.shape)}"
            )
        w13 = w13.contiguous()
        w2 = w2.contiguous()

    def scale_plane(
        value: object, *, name: str, rows: int, columns: int
    ) -> torch.Tensor:
        from b12x.loader._csf_source import CsfSource

        from b12x.moe.fused_moe.trellismx import decode_csf_scale_plane

        if isinstance(value, CsfSource):
            plane, _bases = decode_csf_scale_plane(value, name=name)
        elif isinstance(value, torch.Tensor):
            plane = value
        else:
            raise TypeError(
                f"{name} must be a uint8 UE8M0 plane or a CSF source; got "
                f"{type(value).__name__}"
            )
        if plane.dtype != torch.uint8:
            raise ValueError(f"{name} must be uint8; got {plane.dtype}")
        if tuple(plane.shape) != (experts, rows, columns):
            raise ValueError(
                f"{name} must have shape {(experts, rows, columns)}; got "
                f"{tuple(plane.shape)}"
            )
        if bool(torch.any(plane > 247)):
            # The W4A8 sfb repack clamps E8M0 to 247; a released plane above
            # that would be silently changed, so refuse it instead.
            raise ValueError(
                f"{name} carries a UE8M0 scale above the W4A8 repack range "
                f"(max {int(plane.max())} > 247); refusing to clamp a released "
                "scale"
            )
        return to_device(plane, name=name).contiguous()

    w13_scale = scale_plane(
        weights.w13_scale, name="w13_scale", rows=2 * local, columns=hidden // 32
    )
    w2_scale = scale_plane(
        weights.w2_scale, name="w2_scale", rows=hidden, columns=local // 32
    )
    low, high = _TRELLISMX_SMALLM_EXACT_SCALE_BYTES
    smallm_exact_scales = all(
        low <= int(plane.min()) and int(plane.max()) <= high
        for plane in (w13_scale, w2_scale)
    )

    # The released w13 plane is already in kernel (up-gate) order and the
    # kernel's trellis arm reads it as stored (no gate/up row offset), so it is
    # handed over unchanged; swapping its halves here would double-swap them.
    # Repack into the W4A8 sfb layout. The conversion writes in place, so each
    # plane is cloned first and the logical plane is retained for the
    # monolithic arm's sfb_*_mx slot.
    w13_sfb = _e8m0_scale_to_w4a8_sfb_inplace(
        w13_scale.clone(),
        weight_E=experts,
        rows=2 * local,
        k_dim=hidden,
        gated_half_rows=local,
    )
    w2_sfb = _e8m0_scale_to_w4a8_sfb_inplace(
        w2_scale.clone(),
        weight_E=experts,
        rows=hidden,
        k_dim=local,
    )

    sign_patterns = to_device(
        weights.expert_sign_patterns, name="expert_sign_patterns"
    ).contiguous()
    if sign_patterns.dtype != torch.uint8 or tuple(sign_patterns.shape) != (experts,):
        raise ValueError(
            f"expert_sign_patterns must be uint8[{experts}]; got "
            f"{sign_patterns.dtype} {tuple(sign_patterns.shape)}"
        )
    if source.extent is None or source.extent.intermediate_size != local:
        raise ValueError(
            "trellismx preparation requires an extent covering exactly the "
            "local intermediate size"
        )

    scale = source.config.scale
    gate_suh, up_suh = _effective_input_scales(
        weights.input_scales,
        scale.input_scales,
        num_experts=experts,
        hidden_size=hidden,
        device=device,
    )
    intermediate = _effective_intermediate_scales(
        weights.intermediate_scales,
        scale.intermediate_scales,
        num_experts=experts,
        intermediate_size=local,
        device=device,
    )
    down_svh = _effective_output_scales(
        weights.output_scales,
        scale.output_scales,
        num_experts=experts,
        hidden_size=hidden,
        device=device,
    )

    rotations = append_intermediate_signs(
        intermediate.reshape(experts, -1),
        sign_patterns,
        extent=source.extent,
    )
    if int(rotations.shape[1]) != 6 * local:
        raise RuntimeError(
            "trellismx coupled-boundary rotations must be 6*I wide; got "
            f"{int(rotations.shape[1])}"
        )

    from b12x.moe.fused_moe.trellismx import TrellisMxBoundaryOps

    boundary = TrellisMxBoundaryOps(
        hidden_size=hidden,
        intermediate_size=local,
        bits=bits,
        gate_up_suh=gate_suh[0].contiguous(),
        down_svh=down_svh[0].contiguous(),
    )
    # Per-expert alphas: the dynamic launch indexes them by expert id, so a
    # 0-dim scalar would be read out of bounds for every expert but the first
    # (that is what made expert 0 the only correct expert on the real GLM
    # bundle: e>=1 picked up ~0 and its output collapsed by six orders).
    unit = torch.ones(experts, dtype=torch.float32, device=device)
    value = _PreparedW4A8TrellisWeights(
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
        w13_sfb=w13_sfb,
        w2_sfb=w2_sfb,
        intermediate_rotations=rotations,
        gate_suh=gate_suh,
        up_suh=up_suh,
        down_svh=down_svh,
        w13_global_scale=unit,
        w2_global_scale=unit,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=local,
        params_dtype=torch.bfloat16,
        trellis_bits=bits,
        trellis_codebook=plan.trellis_codebook,
        trellis_alphabet=weights.alphabet,
        per_expert_rates=per_expert_rates,
        per_expert_assignment_digest=per_expert_assignment_digest,
        trellis_pre_quantized_a=_TRELLISMX_PRE_QUANTIZED_A,
        boundary=boundary,
        w13_layout=plan.w13_layout,
        smallm_exact_scales=smallm_exact_scales,
    )
    representation = _PreparedWeightRepresentation(
        quant_mode="w4a8_mx",
        layout=PreparedWeightLayout.TRELLIS_NATIVE,
        value=value,
    )
    return B12XFP4ExpertWeights(
        plan=plan,
        a1_gscale=unit,
        w1_fp4=value.w13,
        w1_blockscale=value.w13_sfb,
        w1_alphas=value.w13_global_scale,
        a2_gscale=unit,
        w2_fp4=value.w2,
        w2_blockscale=value.w2_sfb,
        w2_alphas=value.w2_global_scale,
        representation=representation,
    )


def prepare_w4a16_fc2_e8m0(
    w2_fp4: torch.Tensor,
    w2_e8m0_scale: torch.Tensor,
):
    """Prepare a source-native MXFP4 down projection for FC2-only execution."""

    from b12x.moe._shared.kernels.w4a16.prepare import (
        prepare_w4a16_fc2_e8m0_weights,
    )

    return prepare_w4a16_fc2_e8m0_weights(
        w2_fp4,
        w2_e8m0_scale,
        params_dtype=torch.bfloat16,
    )


def prewarm_w4a16_fc2_e8m0(experts, *, route_ids_dtype: torch.dtype):
    """Resolve and return the native FC2 carrier before graph capture."""

    from b12x.moe._shared.kernels.w4a16.prepare import W4A16FC2Weights

    if isinstance(experts, W4A16FC2Weights):
        hidden_size = experts.hidden_size
        intermediate_size = experts.intermediate_size
        num_experts = experts.num_experts
        device = experts.w2.device
    elif isinstance(experts, B12XFP4ExpertWeights):
        if experts.plan.required_weight_layout("w4a16") is None:
            raise ValueError("prepared expert package has no W4A16 representation")
        hidden_size = experts.hidden_size
        intermediate_size = experts.intermediate_size
        num_experts = experts.num_experts
        device = experts.w2_fp4.device
    else:
        raise TypeError("experts must carry a prepared W4A16 FC2 representation")
    return _module_moe__shared_kernels_w4a16_kernel_direct_launch._compile_w4a16_fc2_direct(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        topk_ids_dtype=route_ids_dtype,
        device=device,
    )


def run_w4a16_fc2_e8m0(
    intermediate: torch.Tensor,
    experts,
    route_expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    launcher=None,
) -> torch.Tensor:
    """Execute route-major BF16 activations through native MXFP4 FC2 weights."""

    # Importing the kernel module registers the custom launch op.
    from b12x.moe._shared.kernels.w4a16 import kernel as _w4a16_kernel  # noqa: F401
    from b12x.moe._shared.kernels.w4a16.prepare import W4A16FC2Weights

    if isinstance(experts, B12XFP4ExpertWeights):
        experts = experts.representation_for("w4a16")
    if not isinstance(experts, W4A16FC2Weights):
        raise TypeError("experts must carry a prepared W4A16 FC2 representation")
    if intermediate.ndim != 2 or intermediate.dtype != torch.bfloat16:
        raise TypeError("intermediate must be rank-2 torch.bfloat16")
    if not intermediate.is_cuda or not intermediate.is_contiguous():
        raise ValueError("intermediate must be contiguous CUDA storage")
    m, intermediate_size = map(int, intermediate.shape)
    if m <= 0:
        raise ValueError("FC2-only execution requires at least one route")
    if intermediate_size != experts.intermediate_size:
        raise ValueError(
            f"intermediate width {intermediate_size} does not match "
            f"prepared width {experts.intermediate_size}"
        )
    if route_expert_ids.ndim not in (1, 2) or route_expert_ids.numel() != m:
        raise ValueError("route_expert_ids must contain one ID per route")
    if route_expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("route_expert_ids must be int32 or int64")
    if route_weights.ndim not in (1, 2) or route_weights.numel() != m:
        raise ValueError("route_weights must contain one value per route")
    if route_weights.dtype != torch.float32:
        raise TypeError("route_weights must be torch.float32")
    route_expert_ids = route_expert_ids.reshape(-1)
    route_weights = route_weights.reshape(-1)
    for name, tensor in (
        ("route_expert_ids", route_expert_ids),
        ("route_weights", route_weights),
    ):
        if tensor.device != intermediate.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {intermediate.device}")
    if experts.w2.device != intermediate.device:
        raise ValueError("prepared FC2 weights and activations must share a device")
    if output is None:
        if _cuda_capturing():
            raise RuntimeError("FC2-only output must be preallocated during capture")
        output = torch.empty(
            (m, experts.hidden_size),
            dtype=torch.bfloat16,
            device=intermediate.device,
        )
    elif (
        tuple(output.shape) != (m, experts.hidden_size)
        or output.dtype != torch.bfloat16
        or output.device != intermediate.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            "output must be contiguous BF16 [routes, hidden_size] on the input device"
        )

    if launcher is None:
        torch.ops.b12x.w4a16_fc2_direct_launch(
            intermediate,
            experts.w2,
            experts.w2_scale,
            experts.w2_global_scale,
            route_expert_ids,
            route_weights,
            output,
            experts.workspace[-2:-1],
            experts.workspace[-1:],
            m,
            experts.hidden_size,
            experts.intermediate_size,
            experts.num_experts,
            int(current_cuda_stream()),
        )
    else:
        _module_moe__shared_kernels_w4a16_kernel_direct_launch._w4a16_fc2_direct_launch_flat(
            intermediate,
            experts.w2,
            experts.w2_scale,
            experts.w2_global_scale,
            route_expert_ids,
            route_weights,
            output,
            experts.workspace[-2:-1],
            experts.workspace[-1:],
            m,
            experts.hidden_size,
            experts.intermediate_size,
            experts.num_experts,
            int(current_cuda_stream()),
            launcher=launcher,
        )
    return output


def _band_runs_direct_micro(
    *,
    num_tokens: int,
    k: int,
    n: int,
    num_topk: int,
    weight_E: int,
    activation: str,
    quant_mode: str,
) -> bool:
    """Whether direct-micro can run this (tiny-decode band) shape.

    Direct-micro owns the tiny-decode band when it supports the shape. Shapes it
    rejects (for example, more than 12 direct K segments, ``k % 128 != 0``, or
    ``n % 16 != 0``) route to the dynamic grouped GEMM.
    """
    _qm = _normalize_quant_mode(quant_mode)
    if _qm != "nvfp4" and not _is_w4a8_quant_mode(_qm):
        return False
    micro_cls = _get_activation_kernel_spec(
        activation, quant_mode=quant_mode
    ).micro_kernel_cls
    return micro_cls.is_supported(
        m=num_tokens, k=k, n=n, num_topk=num_topk, weight_E=weight_E
    )


def _resolve_workspace_layout(
    *,
    num_tokens: int,
    weight_E: int,
    num_topk: int,
    k: int,
    n: int,
    activation: str,
    quant_mode: str = "nvfp4",
    source_format: str = "modelopt_nvfp4",
    weight_layout: str | None = None,
    separate_w13_halves: bool | None = None,
    decode_config: MoeDecodeConfig,
) -> tuple[str, int, int]:
    routed_rows = num_tokens * num_topk
    normalized_quant_mode = _normalize_quant_mode(quant_mode)
    if not isinstance(decode_config, MoeDecodeConfig):
        raise TypeError("decode_config must be a concrete MoeDecodeConfig")
    implementation = decode_config.backend
    if normalized_quant_mode == "w4a16":
        if implementation != "w4a16":
            raise RuntimeError("W4A16 policy did not resolve the W4A16 family")
        return implementation, weight_E, max(1, routed_rows)
    if implementation == "micro":
        return implementation, max(1, routed_rows), max(1, routed_rows)
    if implementation != "dynamic":
        raise RuntimeError(
            f"unsupported {normalized_quant_mode} MoE implementation {implementation!r}"
        )
    dynamic_n = _dynamic_kernel_intermediate_size(n, normalized_quant_mode)
    tile_m, _ = _select_dynamic_tile_mn(
        routed_rows,
        dynamic_n,
        normalized_quant_mode,
        num_experts=weight_E,
        activation=activation,
        planned_tile_m=decode_config.dynamic_tile_m,
        separate_w13_halves=separate_w13_halves,
    )
    return implementation, weight_E, align_up(routed_rows, tile_m)


def plan_tp_moe_execution(
    *,
    num_tokens: int,
    num_topk: int,
    device: torch.device | str,
    weight_plan: MoEWeightPreparationPlan,
    quant_mode: str,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    apply_router_weight_on_input: bool = False,
    deterministic_output: bool | None = None,
    decode_config: MoeDecodeConfig,
    reserve_sms: int = 0,
    skip_zero_scatter: bool = False,
) -> TPMoEPlan:
    """Lower one recipe from an authoritative weight-preparation plan.

    ``implementation`` names the concrete kernel family. ``spec`` and
    ``execution`` carry the independent numeric and scheduling decisions.
    """
    if not isinstance(weight_plan, MoEWeightPreparationPlan):
        raise TypeError("weight_plan must be a MoEWeightPreparationPlan")
    quant_mode = _normalize_quant_mode_for_source(
        quant_mode,
        weight_plan.source_format,
    )
    if quant_mode not in weight_plan.quant_modes:
        raise ValueError(f"quant_mode={quant_mode!r} is absent from the weight plan")
    try:
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[weight_plan.io_dtype]
    except KeyError as exc:
        raise TypeError(f"unsupported MoE plan dtype {weight_plan.io_dtype!r}") from exc
    device = torch.device(device)
    if not isinstance(decode_config, MoeDecodeConfig):
        raise TypeError("decode_config must be a concrete MoeDecodeConfig")
    weight_E = weight_plan.num_experts
    k = weight_plan.hidden_size
    n = weight_plan.intermediate_size
    source_format = weight_plan.source_format
    activation = weight_plan.activation
    w13_layout = weight_plan.w13_layout
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation,
        relu2_clamp_scale,
    )
    if quant_mode == "w4a16":
        _activation_w1_rows(activation, 1)
    else:
        activation = _get_activation_kernel_spec(
            activation, quant_mode=quant_mode
        ).activation
    w13_layout = _normalize_w13_layout_for_activation(activation, w13_layout)
    routed_rows = num_tokens * num_topk
    dynamic_kernel_n = _dynamic_kernel_intermediate_size(n, quant_mode)
    separate_w13_halves = _nvfp4_uses_separate_w13_halves(
        quant_mode,
        activation,
        dynamic_kernel_n,
        csf_inline_scales=weight_plan.csf_inline_scales,
    )
    implementation, state_E, max_rows = _resolve_workspace_layout(
        num_tokens=num_tokens,
        weight_E=weight_E,
        num_topk=num_topk,
        k=k,
        n=n,
        activation=activation,
        quant_mode=quant_mode,
        source_format=source_format,
        weight_layout=weight_plan.w4a8_weight_layout,
        separate_w13_halves=separate_w13_halves,
        decode_config=decode_config,
    )
    if deterministic_output is None:
        deterministic_output = _dynamic_deterministic_output_enabled(
            quant_mode=quant_mode,
            device=device,
        )
    dynamic_physical_tiles = None
    dynamic_task_capacity = None
    dynamic_tile_m = None
    dynamic_tile_n = None
    max_tokens_per_launch = num_tokens
    if implementation == "dynamic":
        # Tile planner (same routed_rows/n as _plan_core_workspace and the kernel
        # build) -> the task/row geometry sized here matches what the kernel
        # indexes. Must NOT use the bare _dynamic_tile_m (would size for 128 while
        # the kernel runs the planner's tile -> scratch under-size).
        dynamic_tile_m, dynamic_tile_n = _select_dynamic_tile_mn(
            routed_rows,
            dynamic_kernel_n,
            quant_mode,
            num_experts=state_E,
            activation=activation,
            planned_tile_m=decode_config.dynamic_tile_m,
            separate_w13_halves=separate_w13_halves,
        )
        dynamic_physical_tiles, gate_tile_cnt, dynamic_task_capacity = (
            _dynamic_task_geometry(
                state_E,
                dynamic_kernel_n,
                routed_rows,
                tile_m=dynamic_tile_m,
                tile_n=dynamic_tile_n,
            )
        )
        if _dynamic_direct_routing_selected(
            route_mode=decode_config.dynamic_route_mode or "",
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=state_E,
            n=dynamic_kernel_n,
            deterministic_output=deterministic_output,
            planned_tile_m=dynamic_tile_m,
        ):
            direct_groups = max(
                1,
                (gate_tile_cnt + _DYNAMIC_SLICE_CHUNK - 1) // _DYNAMIC_SLICE_CHUNK,
            )
            dynamic_physical_tiles = max(dynamic_physical_tiles, routed_rows)
            dynamic_task_capacity = max(
                dynamic_task_capacity, routed_rows * direct_groups
            )
        max_tokens_per_launch = _dynamic_token_chunk_limit(
            weight_E,
            k,
            n,
            num_topk,
            quant_mode,
        )
    spec = make_moe_spec(
        quant_mode=quant_mode,
        source_format=source_format,
        activation=activation,
        io_dtype=str(dtype).removeprefix("torch."),
        w13_layout=w13_layout,
        apply_router_weight_on_input=apply_router_weight_on_input,
        nrv2_group_size=(
            _nrv2_group_size(weight_plan.w4a16_scale_format)
            if source_format in ("nrv1", "nrv2")
            else None
        ),
    )
    execution_scheduler = None
    if implementation == "micro":
        regime = MoERegime.DIRECT
    elif implementation == "dynamic":
        dynamic_work_source = _dynamic_work_source()
        if dynamic_work_source == "ready_queue":
            regime = MoERegime.STREAMING_FUSED
        else:
            regime = MoERegime.MATERIALIZED_FUSED
            execution_scheduler = (
                WorkScheduler.ATOMIC_QUEUE
                if dynamic_work_source == "materialized_queue"
                else WorkScheduler.PERSISTENT_GRID
            )
    else:
        regime = MoERegime.MATERIALIZED_PERSISTENT
    route_block_rows = None
    if implementation == "w4a16":
        from b12x.moe._shared.kernels.w4a16.host import (
            select_route_block_size_m,
        )

        route_block_rows = select_route_block_size_m(
            num_tokens,
            num_topk,
            weight_E,
        )
    execution = lower_moe_execution(
        spec,
        regime=regime,
        tile_m=dynamic_tile_m,
        tile_n=dynamic_tile_n,
        route_block_rows=route_block_rows,
        deterministic_output=bool(deterministic_output),
        scheduler=execution_scheduler,
        required_weight_layout=weight_plan.required_weight_layout(quant_mode),
    )
    compact_w4a8_micro = bool(
        implementation == "micro"
        and quant_mode == "w4a8_mx"
        and source_format == "fp4_e8m0_k32"
        and n % 128 == 64
        and activation == "silu"
    )
    if compact_w4a8_micro:
        if apply_router_weight_on_input:
            raise ValueError("compact W4A8 micro requires route weights after FC2")
        execution = replace(
            execution,
            gemm_engine=GemmEngine.MXFP8_QMMA,
            reduction=OutputReduction.ROUTE_BUFFER_TOPK_SUM,
            tile_m=16,
            tile_n=128,
        )
    if not weight_plan.supports(
        quant_mode=quant_mode,
        execution=execution,
    ):
        raise RuntimeError(
            f"weight plan does not support execution layout "
            f"{execution.weight_layout.value!r}"
        )
    return TPMoEPlan(
        spec=spec,
        execution=execution,
        implementation=implementation,
        quant_mode=quant_mode,
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        state_E=state_E,
        weight_E=weight_E,
        routed_rows=routed_rows,
        max_rows=max_rows,
        k=k,
        n=n,
        num_topk=num_topk,
        device=device,
        dtype=dtype,
        max_tokens_per_launch=max_tokens_per_launch,
        dynamic_physical_tiles=dynamic_physical_tiles,
        dynamic_task_capacity=dynamic_task_capacity,
        decode_config=decode_config,
        reserve_sms=reserve_sms,
        skip_zero_scatter=bool(skip_zero_scatter),
        trellis_bits=weight_plan.trellis_bits,
        trellis_codebook=_derive_trellis_codebook(
            weight_plan.source_format, weight_plan.trellis_codebook
        ),
        trellis_tile_config=(
            decode_config.w4a16_tile_config
            if _is_tunable_trellis_weight_plan(weight_plan, quant_mode)
            and decode_config.w4a16_tile_config is not None
            else weight_plan.trellis_tile_config
        ),
    )


def _validate_workspace(
    workspace: object,
    *,
    plan: TPMoEPlan,
    prequantized_input: bool = False,
) -> None:
    def _canonical_device(device: torch.device) -> torch.device:
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return device

    expected = (
        plan.implementation,
        plan.quant_mode,
        plan.weight_E,
        plan.k,
        plan.n,
        plan.num_topk,
        _canonical_device(plan.device),
        plan.dtype,
    )
    actual = (
        workspace.implementation,
        workspace.quant_mode,
        workspace.weight_E,
        workspace.k,
        workspace.n,
        workspace.num_topk,
        _canonical_device(workspace.device),
        workspace.dtype,
    )
    if actual != expected:
        raise ValueError(
            "workspace metadata mismatch: "
            f"expected {(plan.implementation, plan.quant_mode, plan.weight_E, plan.k, plan.n, plan.num_topk, plan.device, plan.dtype)}, "
            f"got {actual}"
        )
    if (
        plan.implementation == "micro"
        and plan.quant_mode == "w4a8_mx"
        and plan.n % 128 == 64
        and plan.activation == "silu"
    ):
        from b12x.moe._shared.kernels.w4a8_compact_micro import (
            micro_scratch_nbytes,
        )

        required = micro_scratch_nbytes(
            plan.max_rows // plan.num_topk,
            plan.k,
            plan.n,
            plan.num_topk,
        )
        if workspace.micro_intermediate.nbytes < required:
            raise ValueError(
                "compact W4A8 micro workspace is smaller than its planned capacity"
            )
    if (
        plan.implementation == "micro"
        and plan.quant_mode == "nvfp4"
        and plan.decode_config.nvfp4_decode_tc
    ):
        from b12x.moe._shared.kernels.nvfp4_decode_tc import (
            nvfp4_decode_tc_scratch_nbytes,
        )

        required = nvfp4_decode_tc_scratch_nbytes(
            plan.max_rows // plan.num_topk,
            plan.k,
            plan.n,
            plan.num_topk,
            chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            num_experts=plan.weight_E,
        )
        if workspace.micro_intermediate.nbytes < required:
            raise ValueError(
                "NVFP4 decode TC workspace is smaller than its planned capacity"
            )
    if plan.implementation == "w4a16":
        if not isinstance(workspace, TPW4A16Workspace):
            raise TypeError("expected a TPW4A16Workspace for the W4A16 backend")
        if workspace.activation != plan.activation:
            raise ValueError("workspace activation mismatch")
        if workspace.state_E < plan.state_E:
            raise ValueError(
                "workspace expert capacity mismatch: "
                f"expected at least {plan.state_E}, got {workspace.state_E}"
            )
        if workspace.max_rows < plan.max_rows:
            raise ValueError(
                "workspace row capacity mismatch: "
                f"expected at least {plan.max_rows}, got {workspace.max_rows}"
            )
        if workspace.routed_rows_capacity < plan.routed_rows:
            raise ValueError(
                "workspace routed-row capacity mismatch: "
                f"expected at least {plan.routed_rows}, got {workspace.routed_rows_capacity}"
            )
        return
    if workspace.state_E < plan.state_E:
        raise ValueError(
            "workspace expert capacity mismatch: "
            f"expected at least {plan.state_E}, got {workspace.state_E}"
        )
    if workspace.max_rows < plan.max_rows:
        raise ValueError(
            "workspace row capacity mismatch: "
            f"expected at least {plan.max_rows}, got {workspace.max_rows}"
        )
    if plan.implementation == "micro" and not isinstance(workspace, TPMicroWorkspace):
        raise TypeError("expected a TPMicroWorkspace for the direct-micro backend")
    if plan.implementation == "dynamic" and not isinstance(
        workspace, TPDynamicWorkspace
    ):
        raise TypeError("expected a TPDynamicWorkspace for the dynamic backend")
    if (
        isinstance(workspace, TPMicroWorkspace)
        and workspace.routed_rows_capacity < plan.routed_rows
    ):
        raise ValueError(
            "workspace routed-row capacity mismatch: "
            f"expected at least {plan.routed_rows}, got {workspace.routed_rows_capacity}"
        )
    if (
        isinstance(workspace, TPDynamicWorkspace)
        and workspace.routed_rows_capacity < plan.routed_rows
    ):
        raise ValueError(
            "workspace routed-row capacity mismatch: "
            f"expected at least {plan.routed_rows}, got {workspace.routed_rows_capacity}"
        )
    if (
        isinstance(workspace, TPDynamicWorkspace)
        and plan.dynamic_physical_tiles is not None
        and workspace.physical_tiles_capacity < plan.dynamic_physical_tiles
    ):
        raise ValueError(
            "workspace physical-tile capacity mismatch: "
            f"expected at least {plan.dynamic_physical_tiles}, got {workspace.physical_tiles_capacity}"
        )
    if (
        isinstance(workspace, TPDynamicWorkspace)
        and plan.dynamic_task_capacity is not None
        and workspace.task_capacity < plan.dynamic_task_capacity
    ):
        raise ValueError(
            "workspace task capacity mismatch: "
            f"expected at least {plan.dynamic_task_capacity}, got {workspace.task_capacity}"
        )
    if (
        isinstance(workspace, TPDynamicWorkspace)
        and plan.deterministic_output
        and workspace.route_output.numel() < plan.routed_rows * plan.k
    ):
        raise ValueError(
            "workspace deterministic route-output capacity mismatch: "
            f"expected at least {plan.routed_rows * plan.k} elements, got "
            f"{workspace.route_output.numel()}"
        )
    if (
        isinstance(workspace, TPDynamicWorkspace)
        and plan.dynamic_physical_tiles is not None
        and plan.execution.tile_m is not None
    ):
        req_packed_shape, req_scale_shape = _dynamic_packed_input_shapes(
            quant_mode=plan.quant_mode,
            source_format=plan.spec.source_format,
            activation=plan.activation,
            state_E=plan.state_E,
            k=plan.k,
            n=plan.n,
            num_topk=plan.num_topk,
            routed_rows=plan.routed_rows,
            dynamic_rows_padded=plan.dynamic_physical_tiles * plan.execution.tile_m,
            dynamic_tile_m=plan.execution.tile_m,
            deterministic_output=plan.deterministic_output,
            prequantized_input=prequantized_input,
            w4a8_repacked=plan.execution.weight_layout
            is PreparedWeightLayout.QMMA_REPACKED,
        )
        req_packed_numel = _tensor_numel(req_packed_shape)
        req_scale_numel = _tensor_numel(req_scale_shape)
        if workspace.packed_input.numel() < req_packed_numel:
            raise ValueError(
                "workspace packed-input capacity mismatch: "
                f"expected at least {req_packed_numel} elements, got "
                f"{workspace.packed_input.numel()}"
            )
        if workspace.packed_input_scale.numel() < req_scale_numel:
            raise ValueError(
                "workspace packed-input-scale capacity mismatch: "
                f"expected at least {req_scale_numel} elements, got "
                f"{workspace.packed_input_scale.numel()}"
            )


def _workspace_pool_key(
    implementation: str,
    *,
    quant_mode: str,
    activation: str,
    state_E: int,
    weight_E: int,
    max_rows: int,
    k: int,
    n: int,
    num_topk: int,
    device: torch.device,
    dtype: torch.dtype,
    source_format: str = "modelopt_nvfp4",
    trellis_bits: int | float | None = None,
    trellis_codebook: str | None = None,
    trellis_tile_config: tuple[int, int, int, int] | None = None,
    fp32_atomic_output: bool = False,
) -> tuple:
    # Pool-backed workspaces are capacity-based. Avoid
    # exact-shape keys here or long-tail prompt lengths will accumulate one
    # retained workspace per distinct routed-row count.
    if implementation in ("micro", "dynamic", "w4a16"):
        state_E = -1
        max_rows = -1
    return (
        implementation,
        quant_mode,
        activation if implementation == "w4a16" else "",
        state_E,
        weight_E,
        max_rows,
        k,
        n,
        num_topk,
        device.index or 0,
        dtype,
        # Scratch buffer sets and sizes depend on the source format.
        source_format,
        (normalize_trellis_bits(trellis_bits) if trellis_bits is not None else 0)
        if implementation == "w4a16"
        else 0,
        (trellis_codebook or "") if implementation == "w4a16" else "",
        trellis_tile_config if implementation == "w4a16" else None,
        bool(fp32_atomic_output),
    )


def _lookup_capture_micro_workspace(
    workspace: TPMoEWorkspacePool,
    *,
    plan: TPMoEPlan,
) -> TPMicroWorkspace | None:
    if plan.implementation != "micro":
        return None
    for candidate in workspace.workspaces.values():
        if not isinstance(candidate, TPMicroWorkspace):
            continue
        if (
            candidate.implementation != plan.implementation
            or candidate.quant_mode != plan.quant_mode
            or candidate.weight_E != plan.weight_E
            or candidate.k != plan.k
            or candidate.n != plan.n
            or candidate.num_topk != plan.num_topk
            or candidate.device != plan.device
            or candidate.dtype != plan.dtype
        ):
            continue
        if candidate.state_E < plan.state_E:
            continue
        if candidate.max_rows < plan.max_rows:
            continue
        if candidate.routed_rows_capacity < plan.routed_rows:
            continue
        return candidate
    return None


def _normalize_w4a16_swiglu_limit(value: float | None) -> float | None:
    return None if value is None else float(value)


def _validate_frozen_w4a16_launch(
    workspace: TPW4A16Workspace,
    *,
    plan: TPMoEPlan,
    apply_router_weight_on_input: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float,
    swiglu_beta: float,
    weight_layout: str,
    scale_format: str,
    collect_activation_amax: bool = False,
) -> None:
    scale_format = _normalize_w4a16_scale_format(scale_format)
    token_count = int(plan.max_tokens_per_launch)
    planned_capacity = min(
        (
            planned
            for planned in workspace.planned_token_counts
            if planned >= token_count
        ),
        default=None,
    )
    if planned_capacity is None:
        raise RuntimeError(
            "frozen W4A16 MoE workspace was asked to launch an unplanned token "
            f"count: tokens={token_count}, planned={sorted(workspace.planned_token_counts)}"
        )
    if bool(apply_router_weight_on_input) != bool(
        workspace.planned_apply_router_weight_on_input
    ):
        raise RuntimeError(
            "frozen W4A16 MoE workspace apply_router_weight_on_input mismatch: "
            f"requested={bool(apply_router_weight_on_input)}, "
            f"planned={workspace.planned_apply_router_weight_on_input}"
        )
    requested_limit = _normalize_w4a16_swiglu_limit(swiglu_limit)
    if requested_limit != workspace.planned_swiglu_limit:
        raise RuntimeError(
            "frozen W4A16 MoE workspace swiglu_limit mismatch: "
            f"requested={requested_limit}, planned={workspace.planned_swiglu_limit}"
        )
    if float(swiglu_alpha) != float(workspace.planned_swiglu_alpha):
        raise RuntimeError(
            "frozen W4A16 MoE workspace swiglu_alpha mismatch: "
            f"requested={float(swiglu_alpha)}, planned={workspace.planned_swiglu_alpha}"
        )
    if float(swiglu_beta) != float(workspace.planned_swiglu_beta):
        raise RuntimeError(
            "frozen W4A16 MoE workspace swiglu_beta mismatch: "
            f"requested={float(swiglu_beta)}, planned={workspace.planned_swiglu_beta}"
        )
    planned_scale_format = _normalize_w4a16_scale_format(
        getattr(workspace, "planned_scale_format", "e4m3_k16")
    )
    if scale_format != planned_scale_format:
        raise RuntimeError(
            "frozen W4A16 MoE workspace scale_format mismatch: "
            f"requested={scale_format!r}, planned={planned_scale_format!r}"
        )
    if (
        weight_layout == "trellis_t256"
        and not workspace.intermediate_hadamard
        and not workspace.trellis_pair_kinds
    ):
        cfg = plan.decode_config
        if (
            cfg.w4a16_block_size_m is not None
            and workspace.route_block_size_m is not None
            and int(cfg.w4a16_block_size_m) != int(workspace.route_block_size_m)
        ):
            raise RuntimeError(
                "frozen W4A16 MoE workspace route_block_size_m mismatch: "
                f"requested={int(cfg.w4a16_block_size_m)}, "
                f"planned={workspace.route_block_size_m}"
            )
        if cfg.w4a16_pipeline_stages != workspace.planned_pipeline_stages:
            raise RuntimeError(
                "frozen W4A16 MoE workspace pipeline_stages mismatch: "
                f"requested={cfg.w4a16_pipeline_stages}, "
                f"planned={workspace.planned_pipeline_stages}"
            )
        if workspace.planned_small_m_occupancy is not None and int(
            cfg.w4a16_small_m_occupancy
        ) != int(workspace.planned_small_m_occupancy):
            raise RuntimeError(
                "frozen W4A16 MoE workspace small_m_occupancy mismatch: "
                f"requested={int(cfg.w4a16_small_m_occupancy)}, "
                f"planned={workspace.planned_small_m_occupancy}"
            )
    fused = workspace.planned_fused_moe_launches.get(
        (weight_layout, scale_format, planned_capacity, bool(collect_activation_amax))
    )
    if fused is None:
        raise RuntimeError(
            "frozen W4A16 MoE workspace is missing its preplanned fused launch "
            f"for capacity={planned_capacity}, weight_layout={weight_layout!r}, "
            f"scale_format={scale_format!r}, "
            f"collect_activation_amax={bool(collect_activation_amax)}"
        )
    fused_reduces_routes = bool(
        getattr(fused, "tc_decode_fused_sum", False)
        or getattr(fused, "prefill_fused_sum_fp32", False)
    )
    has_topk_sum = any(
        key[0] == planned_capacity for key in workspace.planned_topk_sum_launches
    )
    if not fused_reduces_routes and not has_topk_sum:
        raise RuntimeError(
            "frozen W4A16 MoE workspace is missing its preplanned top-k sum launch "
            f"for capacity={planned_capacity}"
        )


def _w4a16_preplanned_launches(
    workspace: TPW4A16Workspace,
    *,
    token_count: int,
    weight_layout: str,
    scale_format: str = "e4m3_k16",
    collect_activation_amax: bool = False,
    route_ids_dtype: torch.dtype = torch.int32,
    use_route_expert_map: bool = False,
    use_output_expert_map: bool = False,
    route_mode: str = "auto",
) -> tuple[object | None, object | None]:
    token_count = int(token_count)
    scale_format = _normalize_w4a16_scale_format(scale_format)
    collect_activation_amax = bool(collect_activation_amax)
    route_mode = str(route_mode).lower()
    if route_mode not in {"auto", "direct", "packed"}:
        raise ValueError("W4A16 route mode must be 'auto', 'direct', or 'packed'")
    if not workspace.planned_token_counts:
        return None, None
    # Prefer a preplanned TC-decode launch for an exact small-M decode size. It
    # was compiled at this exact token count (its FC2 atomically sums per-route
    # partials into the output), so it only applies when m matches exactly.
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _TC_DECODE_MAX_M,
        _TOPK_SUM_PREFILL_MIN_M,
        _w4a16_tc_decode_preferred,
    )

    sum_uses_expert_map = bool(use_output_expert_map or use_route_expert_map)
    if (
        route_mode != "packed"
        and use_route_expert_map
        and not collect_activation_amax
        and route_ids_dtype == torch.int32
    ):
        mapped_direct = workspace.planned_mapped_direct_launches.get(token_count)
        if mapped_direct is not None:
            if bool(getattr(mapped_direct, "tc_decode_fused_sum", False)):
                return mapped_direct, None
            return mapped_direct, workspace.planned_topk_sum_launches.get(
                (token_count, route_ids_dtype, sum_uses_expert_map)
            )

    prefer_tc_decode = route_mode == "direct" or (
        route_mode == "auto"
        and _w4a16_tc_decode_preferred(
            m=token_count,
            topk=workspace.num_topk,
            num_experts=workspace.weight_E,
            sms=get_active_sm_count(workspace.device),
        )
    )
    if (
        not collect_activation_amax
        and route_mode != "packed"
        and weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
        and is_gated_moe_activation(workspace.activation)
        and token_count <= _TC_DECODE_MAX_M
        and prefer_tc_decode
    ):
        tc_decode = workspace.planned_tc_decode_launches.get(token_count)
        if tc_decode is not None:
            return tc_decode, None
    if (
        not collect_activation_amax
        and route_mode == "direct"
        and weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
    ):
        direct = workspace.planned_direct_topk_launches.get(token_count)
        if direct is not None:
            return direct, workspace.planned_topk_sum_launches.get(
                (token_count, route_ids_dtype, sum_uses_expert_map)
            )
    planned_capacity = min(
        (
            planned
            for planned in workspace.planned_token_counts
            if planned >= token_count
        ),
        default=None,
    )
    if planned_capacity is None:
        raise RuntimeError(
            "W4A16 MoE workspace was asked to launch an unplanned token count: "
            f"tokens={token_count}, planned={sorted(workspace.planned_token_counts)}"
        )
    fused = workspace.planned_fused_moe_launches.get(
        (weight_layout, scale_format, planned_capacity, collect_activation_amax)
    )
    if fused is not None and bool(
        getattr(fused, "tc_decode_fused_sum", False)
        or getattr(fused, "prefill_fused_sum_fp32", False)
    ):
        return fused, None
    topk_sum = None
    if (
        token_count < _TOPK_SUM_PREFILL_MIN_M
        and planned_capacity >= _TOPK_SUM_PREFILL_MIN_M
    ):
        topk_sum = workspace.planned_topk_sum_launches.get(
            (0, route_ids_dtype, sum_uses_expert_map)
        )
    if topk_sum is None:
        topk_sum_key = (planned_capacity, route_ids_dtype, sum_uses_expert_map)
        topk_sum = workspace.planned_topk_sum_launches.get(topk_sum_key)
    if fused is None or topk_sum is None:
        raise RuntimeError(
            "W4A16 MoE workspace is missing preplanned launches for "
            f"capacity={planned_capacity}, weight_layout={weight_layout!r}, "
            f"scale_format={scale_format!r}, "
            f"collect_activation_amax={collect_activation_amax}"
        )
    return fused, topk_sum


def _resolve_workspace(
    workspace: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool,
    *,
    plan: TPMoEPlan,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    input_scales_static: bool,
    prequantized_input: bool = False,
    apply_router_weight_on_input: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    weight_layout: str = "packed",
    scale_format: str = "e4m3_k16",
    collect_activation_amax: bool = False,
) -> object:
    scale_format = _normalize_w4a16_scale_format(scale_format)
    if isinstance(workspace, (TPMoEWorkspace, TPW4A16Workspace)):
        _validate_workspace(
            workspace,
            plan=plan,
            prequantized_input=prequantized_input,
        )
        if isinstance(workspace, TPDynamicWorkspace):
            _refresh_dynamic_workspace_scales(
                workspace,
                a1_gscale,
                a2_gscale,
                input_scales_static=input_scales_static,
            )
        return workspace

    if not isinstance(workspace, TPMoEWorkspacePool):
        raise TypeError(
            "workspace must be a TPMoEWorkspace, TPW4A16Workspace, or TPMoEWorkspacePool"
        )

    w4a8_repacked = plan.execution.weight_layout is PreparedWeightLayout.QMMA_REPACKED
    key = _workspace_pool_key(
        plan.implementation,
        state_E=plan.state_E,
        weight_E=plan.weight_E,
        max_rows=plan.max_rows,
        k=plan.k,
        n=plan.n,
        num_topk=plan.num_topk,
        device=plan.device,
        dtype=plan.dtype,
        quant_mode=plan.quant_mode,
        activation=plan.activation,
        source_format=plan.spec.source_format,
        trellis_bits=plan.trellis_bits,
        trellis_codebook=plan.trellis_codebook,
        trellis_tile_config=plan.trellis_tile_config,
        fp32_atomic_output=_m1_fp32_atomic_eligible(
            plan.implementation,
            plan.quant_mode,
            plan.activation,
            plan.spec.source_format,
            plan.routed_rows,
            plan.num_topk,
            plan.deterministic_output,
            plan.decode_config.nvfp4_materialize_intermediate,
        ),
    )
    resolved = workspace.workspaces.get(key)
    if resolved is None and torch.cuda.is_current_stream_capturing():
        capture_micro = _lookup_capture_micro_workspace(workspace, plan=plan)
        if capture_micro is not None:
            # Capture may switch to a dedicated stream, but the micro
            # workspace is stream-agnostic scratch. Reuse the warmed eager
            # workspace instead of allocating a fresh one inside capture.
            workspace.workspaces[key] = capture_micro
            resolved = capture_micro
    if resolved is None:
        if workspace.frozen:
            raise RuntimeError(
                "frozen MoE workspace pool does not contain a preplanned workspace "
                f"for implementation={plan.implementation!r}, quant_mode={plan.quant_mode!r}, "
                f"tokens={plan.max_tokens_per_launch}, routed_rows={plan.routed_rows}"
            )
        if plan.implementation == "w4a16" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "W4A16 workspace is not initialized for CUDA graph capture; "
                "run a warmup with the workspace pool or allocate a sufficient workspace before capture"
            )
        resolved = _alloc_workspace(
            plan.implementation,
            plan.quant_mode,
            plan.state_E,
            plan.weight_E,
            plan.k,
            plan.n,
            plan.num_topk,
            plan.device,
            plan.dtype,
            a1_gscale,
            a2_gscale,
            routed_rows=plan.routed_rows,
            max_rows=plan.max_rows,
            input_scales_static=input_scales_static,
            deterministic_output=plan.deterministic_output,
            activation=plan.activation,
            relu2_clamp_scale=plan.relu2_clamp_scale,
            dynamic_physical_tiles=plan.dynamic_physical_tiles,
            dynamic_task_capacity=plan.dynamic_task_capacity,
            dynamic_tile_m=plan.execution.tile_m,
            dynamic_tile_n=plan.execution.tile_n,
            dynamic_route_mode=plan.decode_config.dynamic_route_mode,
            nvfp4_materialize_intermediate=plan.decode_config.nvfp4_materialize_intermediate,
            nvfp4_decode_tc=plan.decode_config.nvfp4_decode_tc,
            nvfp4_decode_tc_chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            prequantized_input=prequantized_input,
            w4a8_repacked=w4a8_repacked,
            source_format=plan.spec.source_format,
            trellis_bits=plan.trellis_bits,
            trellis_codebook=plan.trellis_codebook,
            trellis_tile_config=plan.trellis_tile_config,
            pool=workspace,
            storage_key=key,
        )
        workspace.workspaces[key] = resolved
        return resolved

    nvfp4_tc_too_small = False
    retained_micro_nbytes = 0
    if isinstance(resolved, TPMicroWorkspace):
        retained_micro_nbytes = int(resolved.micro_intermediate.nbytes)
    if (
        plan.implementation == "micro"
        and plan.decode_config.nvfp4_decode_tc
        and isinstance(resolved, TPMicroWorkspace)
    ):
        from b12x.moe._shared.kernels.nvfp4_decode_tc import (
            nvfp4_decode_tc_scratch_nbytes,
        )

        # Scratch depends on (tokens, chunk_groups, experts) and is not
        # monotonic across chunk_groups, so size it for this launch alone and
        # let micro_intermediate_min_nbytes keep earlier launches covered.
        nvfp4_tc_too_small = retained_micro_nbytes < nvfp4_decode_tc_scratch_nbytes(
            plan.max_rows // plan.num_topk,
            plan.k,
            plan.n,
            plan.num_topk,
            chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            num_experts=plan.weight_E,
        )
    req_packed_numel = 0
    req_scale_numel = 0
    if (
        isinstance(resolved, TPDynamicWorkspace)
        and plan.dynamic_physical_tiles is not None
        and plan.execution.tile_m is not None
    ):
        req_packed_shape, req_scale_shape = _dynamic_packed_input_shapes(
            quant_mode=plan.quant_mode,
            source_format=plan.spec.source_format,
            activation=plan.activation,
            state_E=plan.state_E,
            k=plan.k,
            n=plan.n,
            num_topk=plan.num_topk,
            routed_rows=plan.routed_rows,
            dynamic_rows_padded=plan.dynamic_physical_tiles * plan.execution.tile_m,
            dynamic_tile_m=plan.execution.tile_m,
            deterministic_output=plan.deterministic_output,
            prequantized_input=prequantized_input,
            w4a8_repacked=w4a8_repacked,
        )
        req_packed_numel = _tensor_numel(req_packed_shape)
        req_scale_numel = _tensor_numel(req_scale_shape)
    w4a16_sm_too_small = False
    w4a16_active_sms: int | None = None
    w4a16_planned_sms: int | None = None
    if isinstance(resolved, TPW4A16Workspace):
        w4a16_active_sms = max(1, int(get_active_sm_count(plan.device)))
        w4a16_planned_sms = getattr(resolved, "planned_sms", None)
        if w4a16_planned_sms is not None and w4a16_active_sms > w4a16_planned_sms:
            w4a16_sm_too_small = True
        elif (
            resolved.kernel_workspace is not None
            and resolved.kernel_workspace.numel() < w4a16_active_sms * 4 + 2
        ):
            w4a16_sm_too_small = True
    needs_growth = (
        resolved.state_E < plan.state_E
        or resolved.max_rows < plan.max_rows
        or nvfp4_tc_too_small
        or w4a16_sm_too_small
        or (
            isinstance(resolved, (TPDynamicWorkspace, TPMicroWorkspace))
            and resolved.routed_rows_capacity < plan.routed_rows
        )
        or (
            isinstance(resolved, TPW4A16Workspace)
            and resolved.routed_rows_capacity < plan.routed_rows
        )
        or (
            isinstance(resolved, TPDynamicWorkspace)
            and plan.dynamic_physical_tiles is not None
            and resolved.physical_tiles_capacity < plan.dynamic_physical_tiles
        )
        or (
            isinstance(resolved, TPDynamicWorkspace)
            and plan.dynamic_task_capacity is not None
            and resolved.task_capacity < plan.dynamic_task_capacity
        )
        or (
            isinstance(resolved, TPDynamicWorkspace)
            and plan.deterministic_output
            and resolved.route_output.numel() < plan.routed_rows * plan.k
        )
        or (
            isinstance(resolved, TPDynamicWorkspace)
            and (
                resolved.packed_input.numel() < req_packed_numel
                or resolved.packed_input_scale.numel() < req_scale_numel
            )
        )
    )
    if needs_growth:
        if workspace.frozen:
            sm_detail = (
                f", active_sms={w4a16_active_sms}, planned_sms={w4a16_planned_sms}"
                if w4a16_sm_too_small
                else ""
            )
            raise RuntimeError(
                "frozen MoE workspace pool capacity is too small for a requested "
                f"launch: implementation={plan.implementation!r}, quant_mode={plan.quant_mode!r}, "
                f"tokens={plan.max_tokens_per_launch}, routed_rows={plan.routed_rows}"
                f"{sm_detail}"
            )
        if plan.implementation == "w4a16" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "W4A16 workspace capacity is too small for CUDA graph capture; "
                "run an eager warmup with a larger routed-row budget before capture"
            )
        dynamic_tiles = plan.dynamic_physical_tiles
        dynamic_tasks = plan.dynamic_task_capacity
        if isinstance(resolved, TPDynamicWorkspace):
            dynamic_tiles = max(dynamic_tiles or 0, resolved.physical_tiles_capacity)
            dynamic_tasks = max(dynamic_tasks or 0, resolved.task_capacity)
        resolved = _alloc_workspace(
            plan.implementation,
            plan.quant_mode,
            max(plan.state_E, resolved.state_E),
            plan.weight_E,
            plan.k,
            plan.n,
            plan.num_topk,
            plan.device,
            plan.dtype,
            a1_gscale,
            a2_gscale,
            routed_rows=max(
                plan.routed_rows, getattr(resolved, "routed_rows_capacity", 0)
            ),
            max_rows=max(plan.max_rows, resolved.max_rows),
            input_scales_static=input_scales_static,
            deterministic_output=plan.deterministic_output,
            activation=plan.activation,
            relu2_clamp_scale=plan.relu2_clamp_scale,
            dynamic_physical_tiles=dynamic_tiles,
            dynamic_task_capacity=dynamic_tasks,
            dynamic_tile_m=plan.execution.tile_m,
            dynamic_tile_n=plan.execution.tile_n,
            dynamic_route_mode=plan.decode_config.dynamic_route_mode,
            nvfp4_materialize_intermediate=plan.decode_config.nvfp4_materialize_intermediate,
            nvfp4_decode_tc=plan.decode_config.nvfp4_decode_tc,
            nvfp4_decode_tc_chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            nvfp4_decode_tc_tokens=plan.max_rows // plan.num_topk,
            micro_intermediate_min_nbytes=retained_micro_nbytes,
            prequantized_input=prequantized_input,
            w4a8_repacked=w4a8_repacked,
            source_format=plan.spec.source_format,
            trellis_bits=plan.trellis_bits,
            trellis_codebook=plan.trellis_codebook,
            trellis_tile_config=plan.trellis_tile_config,
            pool=workspace,
            storage_key=key,
        )
        workspace.workspaces[key] = resolved
        return resolved

    if workspace.frozen and isinstance(resolved, TPW4A16Workspace):
        _validate_frozen_w4a16_launch(
            resolved,
            plan=plan,
            apply_router_weight_on_input=apply_router_weight_on_input,
            swiglu_limit=swiglu_limit,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            weight_layout=weight_layout,
            scale_format=scale_format,
            collect_activation_amax=collect_activation_amax,
        )

    if isinstance(resolved, TPDynamicWorkspace):
        _refresh_dynamic_workspace_scales(
            resolved,
            a1_gscale,
            a2_gscale,
            input_scales_static=input_scales_static,
            force=resolved.volatile_launch_state,
        )
    return resolved


def plan_tp_moe_arena_layout(
    *,
    max_tokens: int,
    num_topk: int,
    device: torch.device | str,
    weight_plan: MoEWeightPreparationPlan,
    quant_mode: str,
    core_token_counts: tuple[int, ...] | None = None,
    route_num_experts: int | None = None,
    route_logits_dtype: torch.dtype | None = None,
    apply_router_weight_on_input: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    collect_activation_amax: bool = False,
    deterministic_output: bool | None = None,
    raw_routes: bool = False,
    w4a16_block_size_m: int | None = None,
    w4a16_prefill_fused_sum: bool | None = None,
    w4a16_fast_math: bool = True,
    w4a16_a4_prefill_terms: int | None = None,
    exl3_roofline: bool | None = None,
    exl3_prefill_mode: str | None = None,
    smallm_tokens: int = 0,
    prequantized_input: bool = False,
    decode_config: MoeDecodeConfig,
) -> TPMoEArenaLayout:
    """Compute the byte layout needed by one lane-owned MoE pool."""
    if not isinstance(weight_plan, MoEWeightPreparationPlan):
        raise TypeError("weight_plan must be a MoEWeightPreparationPlan")
    source_format = weight_plan.source_format
    quant_mode = _normalize_quant_mode_for_source(quant_mode, source_format)
    if quant_mode not in weight_plan.quant_modes:
        raise ValueError(f"quant_mode={quant_mode!r} is absent from the weight plan")
    activation = weight_plan.activation
    w13_layout = weight_plan.w13_layout
    w4a16_weight_layout = weight_plan.w4a16_weight_layout
    w4a16_scale_format = weight_plan.w4a16_scale_format
    weight_E = weight_plan.num_experts
    k = weight_plan.hidden_size
    n = weight_plan.intermediate_size
    try:
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[weight_plan.io_dtype]
    except KeyError as exc:
        raise TypeError(f"unsupported MoE plan dtype {weight_plan.io_dtype!r}") from exc
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation,
        relu2_clamp_scale,
    )
    device = torch.device(device)
    if deterministic_output is None:
        deterministic_output = _dynamic_deterministic_output_enabled(
            quant_mode=quant_mode,
            device=device,
        )
    else:
        deterministic_output = bool(deterministic_output)
    max_tokens = max(int(max_tokens), 1)
    weight_E = max(int(weight_E), 1)
    k = max(int(k), 1)
    n = max(int(n), 1)
    num_topk = max(int(num_topk), 1)
    core_token_counts = _arena_core_token_counts(
        max_tokens=max_tokens,
        num_topk=num_topk,
        core_token_counts=core_token_counts,
        quant_mode=quant_mode,
        # Trellis plans one fixed caller-owned capacity and its route-pack
        # wrapper already falls back to that exact capacity when the supplied
        # buffers are smaller than the generic compile bucket. Rounding a
        # 3072-token EXL3 plan to 4096 therefore reserves roughly 320 MiB of
        # unreachable activation scratch without reducing launch variants.
        bucket_w4a16_tokens=source_format not in _TRELLIS_SOURCE_FORMATS,
    )
    route_num_experts = int(
        route_num_experts if route_num_experts is not None else weight_E
    )
    route_logits_dtype = route_logits_dtype or dtype
    core_nbytes = 0
    for token_count in core_token_counts:
        plan = plan_tp_moe_execution(
            num_tokens=token_count,
            num_topk=num_topk,
            device=device,
            weight_plan=weight_plan,
            quant_mode=quant_mode,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            apply_router_weight_on_input=apply_router_weight_on_input,
            deterministic_output=deterministic_output,
            decode_config=decode_config,
        )
        core_plan = _plan_core_workspace(
            plan.implementation,
            plan.quant_mode,
            plan.state_E,
            plan.weight_E,
            plan.k,
            plan.n,
            plan.num_topk,
            plan.device,
            plan.dtype,
            routed_rows=plan.routed_rows,
            max_rows=plan.max_rows,
            activation=plan.activation,
            dynamic_physical_tiles=plan.dynamic_physical_tiles,
            dynamic_task_capacity=plan.dynamic_task_capacity,
            dynamic_tile_m=plan.execution.tile_m,
            dynamic_tile_n=plan.execution.tile_n,
            dynamic_route_mode=plan.decode_config.dynamic_route_mode,
            nvfp4_materialize_intermediate=plan.decode_config.nvfp4_materialize_intermediate,
            nvfp4_decode_tc=plan.decode_config.nvfp4_decode_tc,
            nvfp4_decode_tc_chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            prequantized_input=prequantized_input,
            w4a8_repacked=plan.execution.weight_layout
            is PreparedWeightLayout.QMMA_REPACKED,
            source_format=source_format,
            w13_layout=w13_layout,
            w4a16_weight_layout=w4a16_weight_layout,
            w4a16_scale_format=w4a16_scale_format,
            route_num_experts=route_num_experts,
            w4a16_block_size_m=(
                w4a16_block_size_m
                if w4a16_block_size_m is not None
                else (
                    decode_config.w4a16_block_size_m
                    if _is_tunable_trellis_weight_plan(weight_plan, quant_mode)
                    else None
                )
            ),
            w4a16_prefill_fused_sum=w4a16_prefill_fused_sum,
            trellis_bits=weight_plan.trellis_bits or 3,
            trellis_tile_config=plan.trellis_tile_config,
            trellis_pair_kinds=weight_plan.trellis_pair_kinds,
            trellis_tier_bits=weight_plan.trellis_tier_bits,
            trellis_codebook=_derive_trellis_codebook(
                weight_plan.source_format, weight_plan.trellis_codebook
            ),
            intermediate_hadamard=weight_plan.intermediate_hadamard,
            projection_mixed_trellis=_uses_projection_mixed_trellis(weight_plan),
            exl3_roofline=exl3_roofline,
            exl3_prefill_mode=exl3_prefill_mode,
            w4a16_fast_math=w4a16_fast_math,
            w4a16_a4_prefill_terms=w4a16_a4_prefill_terms,
            apply_router_weight_on_input=apply_router_weight_on_input,
            collect_activation_amax=collect_activation_amax,
            deterministic_output=plan.deterministic_output,
            raw_routes=raw_routes,
            swiglu_limit=plan.swiglu_limit,
            swiglu_clamp_after_silu=plan.swiglu_clamp_after_silu,
            swiglu_alpha=plan.swiglu_alpha,
            swiglu_beta=plan.swiglu_beta,
            relu2_clamp_scale=plan.relu2_clamp_scale,
        )
        core_nbytes = max(core_nbytes, _core_workspace_nbytes(core_plan))
    if route_num_experts > 0:
        route_nbytes = _route_workspace_nbytes(
            num_tokens=max_tokens,
            num_experts=route_num_experts,
            top_k=num_topk,
            logits_dtype=route_logits_dtype,
        )
    else:
        route_nbytes = 0
    route_nbytes = align_up(route_nbytes, 16)
    # The TrellisMX small-M arm's buffers are the caller's too: they follow the
    # grouped arm's regions in the same arena, 16-byte aligned like every launch
    # pointer, and are sized from the arm's own layout.
    smallm_layout = None
    smallm_offset = 0
    smallm_nbytes = 0
    if smallm_tokens and source_format != "trellismx":
        raise ValueError(
            f"the small-M arm serves trellismx experts; got {source_format!r}"
        )
    if smallm_tokens:
        smallm_layout = _smallm_scratch_layout(
            hidden_size=k,
            intermediate_size=n,
            num_experts=weight_E,
            top_k=num_topk,
            max_tokens=int(smallm_tokens),
            device=device,
        )
        smallm_offset = align_up(route_nbytes + core_nbytes, 16)
        smallm_nbytes = int(smallm_layout.nbytes)
    return TPMoEArenaLayout(
        route_workspace_nbytes=route_nbytes,
        core_workspace_nbytes=core_nbytes,
        total_nbytes=max(route_nbytes + core_nbytes, smallm_offset + smallm_nbytes, 1),
        core_token_counts=core_token_counts,
        smallm_workspace_offset=smallm_offset,
        smallm_workspace_nbytes=smallm_nbytes,
        smallm_layout=smallm_layout,
    )


def _smallm_scratch_layout(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    max_tokens: int,
    device: torch.device,
):
    """The small-M arm's buffer layout for one geometry, without allocating.

    The arm's packed scratch is bounded by the device's SM count, so the layout
    needs the device; it reads no tensor and allocates nothing.
    """

    from b12x.moe._shared.kernels.trellismx_smallm import smallm_scratch_layout

    if torch.device(device).type != "cuda":
        raise RuntimeError(
            "the TrellisMX small-M arm's scratch is sized on its CUDA device; "
            f"got {device}"
        )
    return smallm_scratch_layout(
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_experts=int(num_experts),
        top_k=int(top_k),
        max_tokens=int(max_tokens),
        sms=int(get_active_sm_count(device)),
    )


def _plan_full_rotation_w4a16_launches(
    *,
    caps: TPMoEScratchCaps,
    core_plan: _TPCoreWorkspacePlan,
    capacity_tokens: int,
    overrides: tuple[
        bool, tuple[int, int, int, int] | None, int | None, int | None, int
    ]
    | None = None,
) -> tuple[
    tuple[tuple[int, object], ...],
    tuple[tuple[torch.dtype, bool, object], ...],
]:
    """Compile the fixed Trellis launches before serving memory profiling.

    The immutable scratch plan owns compiled programs independently of module
    cache eviction. Runtime binding performs no kernel resolution or allocation.
    """
    if (
        not core_plan.full_rotation
        or core_plan.projection_mixed_trellis
        or core_plan.exl3_roofline
    ):
        return (), ()
    if caps.quant_mode != "w4a16":
        raise RuntimeError("full-rotation TP MoE requires W4A16 execution")
    if core_plan.device.type != "cuda":
        return (), ()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA must be available before planning Trellis MoE")
    if _cuda_capturing():
        raise RuntimeError("Trellis launch planning cannot run during capture")

    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe._shared.kernels.w4a16.kernel.config import _DEFAULT_MAX_SHARED_MEM
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import compile_w4a16_topk_sum

    capacity_tokens = max(int(capacity_tokens), 1)
    if not core_plan.route_block_size_m:
        raise RuntimeError(
            "Trellis launch planning requires the arena's route_block_size_m"
        )
    block_size_m = int(core_plan.route_block_size_m)
    weight_layout = _normalize_w4a16_weight_layout(
        caps.w4a16_weight_layout
        or _w4a16_weight_layout_for_source(
            caps.source_format,
            hidden_size=caps.k,
            intermediate_size=caps.n,
        )
    )
    scale_format = _normalize_w4a16_scale_format(
        caps.w4a16_scale_format or _w4a16_scale_format_for_source(caps.source_format)
    )
    if weight_layout != "trellis_t256" or scale_format != "e4m3_k32":
        raise RuntimeError(
            "full-rotation Trellis launch planning requires "
            "weight_layout='trellis_t256' and scale_format='e4m3_k32'; "
            f"got weight_layout={weight_layout!r}, scale_format={scale_format!r}"
        )
    w13_layout = (
        "trellis_t256_proj"
        if is_gated_moe_activation(core_plan.activation)
        else "packed"
    )
    _, _, capacity_m_blocks = route_pack_capacity(
        capacity_tokens * core_plan.num_topk,
        block_size_m,
        core_plan.route_E,
        topk=core_plan.num_topk,
        bucket_tokens=False,
    )
    rotation_input_dtype = _w4a16_element_dtype(core_plan.dtype)

    with torch.cuda.device(core_plan.device):
        props = torch.cuda.get_device_properties(core_plan.device)
        sms = get_active_sm_count(core_plan.device)
        effective_cooperative_sms(core_plan.device, caps.reserve_sms, available_sms=sms)
        max_shared_mem = int(
            getattr(
                props,
                "shared_memory_per_block_optin",
                _DEFAULT_MAX_SHARED_MEM,
            )
        )
        # Decode plans are deliberately exact-M: the unified API's measured
        # speedup over the retired Trellis wrapper comes from specializing the
        # small live shapes instead of always launching its M=32 capacity
        # kernel.  Large prefill plans retain one capacity launch.
        fused_token_counts = (
            tuple(range(1, capacity_tokens + 1))
            if capacity_tokens <= 32
            else (capacity_tokens,)
        )

        (
            _uniform_trellis,
            resolved_tile,
            _explicit_block,
            pipeline_stages,
            small_m_occupancy,
        ) = (
            _resolve_uniform_trellis_launch_overrides(caps)
            if overrides is None
            else overrides
        )
        uniform_trellis_tile = (
            resolved_tile
            if resolved_tile is not None
            else core_plan.trellis_tile_config
        )

        def compile_fused(token_count: int, broadcast_suh: bool) -> object:
            return compile_w4a16_fused_moe(
                size_m=token_count,
                hidden_size=core_plan.k,
                intermediate_size=core_plan.n,
                num_experts=core_plan.weight_E,
                top_k=core_plan.num_topk,
                activation=core_plan.activation,
                apply_router_weight_on_input=caps.apply_router_weight_on_input,
                zero_fc2_output=False,
                moe_block_size=block_size_m,
                # Match the lazy unified path: specialize the live M while
                # retaining the caller-owned route arena's full grid capacity.
                max_m_blocks=capacity_m_blocks,
                element_dtype="fp16",
                fast_math=caps.w4a16_fast_math,
                sms=sms,
                max_shared_mem=max_shared_mem,
                swiglu_limit=core_plan.swiglu_limit,
                swiglu_clamp_after_silu=core_plan.swiglu_clamp_after_silu,
                swiglu_alpha=core_plan.swiglu_alpha,
                swiglu_beta=core_plan.swiglu_beta,
                relu2_clamp_scale=core_plan.relu2_clamp_scale,
                weight_layout=weight_layout,
                scale_format=scale_format,
                w13_layout=w13_layout,
                trellis_bits=core_plan.trellis_bits,
                trellis_codebook=core_plan.trellis_codebook or LUT_E4M3,
                trellis_decode_table=caps.trellis_decode_table,
                skip_empty_m_blocks=caps.w4a16_skip_empty_m_blocks,
                small_m_occupancy=small_m_occupancy,
                force_tile_config=uniform_trellis_tile,
                pipeline_stages=pipeline_stages,
                intermediate_rotation=True,
                full_rotation=True,
                intermediate_hadamard=core_plan.intermediate_hadamard,
                rotation_input_dtype=rotation_input_dtype,
                broadcast_suh=broadcast_suh,
                reserve_sms=caps.reserve_sms,
            )

        fused_launches = tuple(
            (token_count, compile_fused(token_count, broadcast_suh))
            for token_count in fused_token_counts
            for broadcast_suh in (False, True)
        )
        sum_output_dtypes = tuple(
            dict.fromkeys(("fp32", _w4a16_element_dtype(core_plan.dtype)))
        )
        topk_sum_launches = tuple(
            (
                ids_dtype,
                mapped,
                compile_w4a16_topk_sum(
                    m=capacity_tokens,
                    topk=core_plan.num_topk,
                    hidden_size=core_plan.k,
                    element_dtype="fp16",
                    full_rotation=True,
                    intermediate_hadamard=core_plan.intermediate_hadamard,
                    num_experts=core_plan.weight_E,
                    route_num_experts=(core_plan.route_E if mapped else 0),
                    route_ids_dtype=ids_dtype,
                    use_expert_map=mapped,
                    broadcast_svh=broadcast_svh,
                    output_dtype=out_dtype,
                ),
            )
            for ids_dtype in (torch.int32, torch.int64)
            for mapped in (False, True)
            for broadcast_svh in (False, True)
            for out_dtype in sum_output_dtypes
        )
    return fused_launches, topk_sum_launches


def _plan_projection_mixed_trellis_launches(
    *,
    caps: TPMoEScratchCaps,
    core_plan: _TPCoreWorkspacePlan,
    capacity_tokens: int,
) -> tuple[tuple[torch.dtype, bool, bool, object], ...]:
    """Compile every graph-reachable MCG K3/K4/K5 launch specialization."""

    if not core_plan.projection_mixed_trellis:
        return ()
    if core_plan.device.type != "cuda":
        return ()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA must be available before planning Trellis MoE")
    if _cuda_capturing():
        raise RuntimeError("Trellis launch planning cannot run during capture")
    if not core_plan.route_block_size_m:
        raise RuntimeError(
            "projection-mixed Trellis requires a planned route block size"
        )

    from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
    from b12x.moe._shared.kernels.w4a16.kernel.config import _DEFAULT_MAX_SHARED_MEM
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        compile_mixed_trellis3,
        compile_mixed_trellis4,
    )
    from b12x.moe.fused_moe.trellis import resolve_mixed_trellis_tiers

    capacity_tokens = max(int(capacity_tokens), 1)
    block_size_m = int(core_plan.route_block_size_m)
    capacity_rows = capacity_tokens * int(core_plan.num_topk)
    route_slots = max_packed_route_slots(
        capacity_rows,
        block_size_m,
        core_plan.route_E,
    )
    route_blocks = (route_slots + block_size_m - 1) // block_size_m
    rotation_input_dtype = _w4a16_element_dtype(core_plan.dtype)
    codebook = core_plan.trellis_codebook or "mcg"
    tiers = resolve_mixed_trellis_tiers(codebook, core_plan.trellis_tier_bits)
    tile_cfg = core_plan.trellis_tile_config or (128, 128, 128, 128)

    with torch.cuda.device(core_plan.device):
        props = torch.cuda.get_device_properties(core_plan.device)
        sms = get_active_sm_count(core_plan.device)
        effective_cooperative_sms(core_plan.device, caps.reserve_sms, available_sms=sms)
        max_shared_mem = int(
            getattr(
                props,
                "shared_memory_per_block_optin",
                _DEFAULT_MAX_SHARED_MEM,
            )
        )

        def _compile_one(
            ids_dtype: torch.dtype, broadcast_suh: bool, broadcast_svh: bool
        ):
            common_kwargs = dict(
                size_m=capacity_tokens,
                hidden_size=core_plan.k,
                intermediate_size=core_plan.n,
                tier0_num_experts=core_plan.weight_E,
                tier1_num_experts=core_plan.weight_E,
                tier2_num_experts=core_plan.weight_E,
                tier0_bits=tiers[0],
                tier1_bits=tiers[1],
                tier2_bits=tiers[2],
                route_num_experts=core_plan.route_E,
                top_k=core_plan.num_topk,
                max_m_blocks=route_blocks,
                sms=sms,
                max_shared_mem=max_shared_mem,
                force_tile_config=tile_cfg,
                trellis_codebook=codebook,
                moe_block_size=block_size_m,
                rotation_input_dtype=rotation_input_dtype,
                route_ids_dtype=ids_dtype,
                broadcast_suh=broadcast_suh,
                broadcast_svh=broadcast_svh,
                reserve_sms=caps.reserve_sms,
                activation=core_plan.activation,
                relu2_clamp_scale=core_plan.relu2_clamp_scale,
                pipeline_stages=caps.decode_config.w4a16_pipeline_stages,
            )
            if len(tiers) == 4:
                return compile_mixed_trellis4(
                    **common_kwargs,
                    tier3_num_experts=core_plan.weight_E,
                    tier3_bits=tiers[3],
                )
            return compile_mixed_trellis3(**common_kwargs)

        launches = tuple(
            (
                ids_dtype,
                broadcast_suh,
                broadcast_svh,
                _compile_one(ids_dtype, broadcast_suh, broadcast_svh),
            )
            for ids_dtype in (torch.int32, torch.int64)
            for broadcast_suh in (False, True)
            for broadcast_svh in (False, True)
        )
        for _, _, _, launch in launches:
            if int(launch.blocks_per_sm) > 4:
                raise RuntimeError(
                    "projection-mixed Trellis exceeds the planned workspace "
                    f"capacity: blocks_per_sm={int(launch.blocks_per_sm)}"
                )
    return launches


def _uses_projection_mixed_trellis(
    weight_plan: MoEWeightPreparationPlan,
) -> bool:
    if weight_plan.source_format not in _TRELLIS_SOURCE_FORMATS:
        return False
    if weight_plan.trellis_tier_bits is not None:
        return weight_plan.trellis_rate_granularity in {
            "per_expert",
            "per_expert_projection",
        }
    return (
        weight_plan.trellis_codebook == "mcg"
        and weight_plan.trellis_rate_granularity == "per_expert_projection"
    )


def _bind_projection_mixed_trellis_from_views(
    *,
    scratch_plan: TPMoEScratchPlan,
    tensors: Mapping[str, torch.Tensor],
    a: torch.Tensor,
    experts: B12XFP4ExpertWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor | None,
    input_scales_static: bool,
    fast_math: bool | None,
    activation_amax: torch.Tensor | None,
    layer_idx: int | None,
    route_expert_map: torch.Tensor | None,
    output_expert_map: torch.Tensor | None,
) -> TPMoEFP4Binding:
    """Bind canonical MCG weights to caller-owned mixed-tier scratch views."""

    from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
        MixedTrellisBuffers,
        bind_mixed_trellis3,
        bind_mixed_trellis4,
    )
    from b12x.moe.fused_moe.trellis import PreparedProjectionTrellisWeights

    core_plan = scratch_plan._core_workspace_plan
    if not core_plan.projection_mixed_trellis:
        raise TypeError("scratch plan is not projection-mixed Trellis")
    if route_expert_map is not None or output_expert_map is not None:
        raise NotImplementedError(
            "projection-mixed Trellis does not yet support external expert maps"
        )
    if activation_amax is not None:
        raise NotImplementedError(
            "projection-mixed Trellis does not collect activation amax"
        )
    effective_fast_math = (
        scratch_plan.caps.w4a16_fast_math if fast_math is None else bool(fast_math)
    )
    if not effective_fast_math:
        raise NotImplementedError(
            "projection-mixed Trellis currently has only the fast-math kernel"
        )
    if a.ndim != 2 or tuple(a.shape[1:]) != (core_plan.k,):
        raise ValueError(
            f"input must have shape [M,{core_plan.k}], got {tuple(a.shape)}"
        )
    m = int(a.shape[0])
    capacity_tokens = core_plan.routed_rows // core_plan.num_topk
    if m <= 0 or m > capacity_tokens:
        raise ValueError(f"input rows must be in [1,{capacity_tokens}], got {m}")
    expected_routes = (m, core_plan.num_topk)
    if tuple(topk_weights.shape) != expected_routes:
        raise ValueError(
            f"topk_weights must have shape {expected_routes}, "
            f"got {tuple(topk_weights.shape)}"
        )
    if tuple(topk_ids.shape) != expected_routes:
        raise ValueError(
            f"topk_ids must have shape {expected_routes}, got {tuple(topk_ids.shape)}"
        )
    for name, tensor, dtype in (
        ("input", a, core_plan.dtype),
        ("topk_weights", topk_weights, torch.float32),
    ):
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
        if tensor.device != a.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {a.device}")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be torch.int32 or torch.int64")
    if topk_ids.device != a.device or not topk_ids.is_contiguous():
        raise ValueError(f"topk_ids must be contiguous on {a.device}")
    if int(a.data_ptr()) % 16:
        raise ValueError("input must have at least 16-byte alignment")

    prepared = experts.representation_for("w4a16")
    if not isinstance(prepared, PreparedProjectionTrellisWeights):
        raise TypeError(
            "projection-mixed scratch requires prepared b12x_trellis MCG weights"
        )
    if prepared.w13.device != a.device:
        raise ValueError(
            f"prepared weights must be on {a.device}, got {prepared.w13.device}"
        )

    broadcast_suh = int(prepared.rotations.gate_suh.shape[0]) == 1
    broadcast_svh = int(prepared.rotations.down_svh.shape[0]) == 1
    launch = next(
        (
            candidate
            for ids_dtype, candidate_suh, candidate_svh, candidate in (
                scratch_plan._mixed_trellis_launches
            )
            if ids_dtype == topk_ids.dtype
            and candidate_suh == broadcast_suh
            and candidate_svh == broadcast_svh
        ),
        None,
    )
    if launch is None:
        raise RuntimeError(
            "projection-mixed Trellis launch specialization was not planned"
        )

    output_cast_target = None
    if output is None:
        output_tensor = tensors["full_rotation_output"][:m]
    elif output.dtype == a.dtype:
        if (
            output.device != a.device
            or output.ndim != 2
            or tuple(output.shape)
            not in {(m, core_plan.k), tuple(tensors["full_rotation_output"].shape)}
            or not output.is_contiguous()
            or int(output.data_ptr()) % 16
        ):
            raise ValueError(
                "projection-mixed output must be contiguous, 16-byte-aligned "
                "and have live or capacity shape on the input device"
            )
        output_cast_target = output[:m]
        output_tensor = tensors["full_rotation_output"][:m]
    else:
        output_tensor = output
    if (
        tuple(output_tensor.shape) != (m, core_plan.k)
        or output_tensor.dtype != torch.float32
        or output_tensor.device != a.device
        or not output_tensor.is_contiguous()
        or int(output_tensor.data_ptr()) % 16
    ):
        raise ValueError(
            "projection-mixed output must be contiguous, 16-byte-aligned "
            f"float32[{m},{core_plan.k}] on {a.device}"
        )

    # This caller-owned arena may contain arbitrary bytes. The cooperative
    # mixed grid reads its barrier count and sense before writing them.
    is_gated = is_gated_moe_activation(core_plan.activation)
    fc1_cols = _activation_w1_rows(core_plan.activation, core_plan.n)
    tensors["kernel_workspace"].zero_()
    buffers = MixedTrellisBuffers(
        rotation_gate=tensors["rotation_a_gate"],
        rotation_up=tensors["rotation_a_up"] if is_gated else None,
        fc1=tensors["intermediate_cache13"].view(core_plan.routed_rows, fc1_cols),
        activated=tensors["intermediate_cache2"].view(
            core_plan.routed_rows, core_plan.n
        ),
        fc2=tensors["rotation_a_gate"],
        output=output_tensor,
        packed_route_indices=tensors["packed_route_indices"],
        block_expert_ids=tensors["block_expert_ids"],
        packed_route_count=tensors["packed_route_count"],
        expert_offsets=tensors["expert_offsets"],
        expert_counts=tensors["expert_counts"],
        fc1_scratch=tensors["fc1_c_tmp"],
        fc2_scratch=tensors["fc2_c_tmp"],
        workspace=tensors["kernel_workspace"],
    )
    if len(prepared.tiers) == 4:
        mixed_binding: object = bind_mixed_trellis4(
            prepared.tiers[0],
            prepared.tiers[1],
            prepared.tiers[2],
            prepared.tiers[3],
            prepared.global_to_combined,
            prepared.descriptor_map,
            prepared.rotations,
            launch,
            gate_experts=prepared.gate_counts,
            up_experts=prepared.up_counts,
        )
        impl_name = "trellis_mixed4"
    else:
        mixed_binding = bind_mixed_trellis3(
            prepared.tiers[0],
            prepared.tiers[1],
            prepared.tiers[2],
            prepared.global_to_combined,
            prepared.descriptor_map,
            prepared.rotations,
            launch,
            gate_experts=prepared.gate_counts,
            up_experts=prepared.up_counts,
        )
        impl_name = "trellis_mixed3"
    return TPMoEFP4Binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        implementation=impl_name,
        state_E=core_plan.state_E,
        weight_E=core_plan.weight_E,
        max_rows=core_plan.max_rows,
        k=core_plan.k,
        n=core_plan.n,
        num_topk=core_plan.num_topk,
        device=core_plan.device,
        dtype=core_plan.dtype,
        execution_plan=scratch_plan.launch_plan,
        output=output_tensor,
        output_cast_target=output_cast_target,
        input_scales_static=bool(input_scales_static),
        fast_math=True,
        quant_mode="w4a16",
        decode_config=scratch_plan.caps.decode_config,
        routed_rows_capacity=core_plan.routed_rows,
        layer_idx=layer_idx,
        route_block_size_m=core_plan.route_block_size_m,
        mixed_trellis_binding=mixed_binding,
        mixed_trellis_buffers=buffers,
    )


def _plan_exl3_roofline_launches(
    *,
    caps: TPMoEScratchCaps,
    core_plan: _TPCoreWorkspacePlan,
    capacity_tokens: int,
):
    """Precompile every CuTeDSL and Triton kernel for the EXL3 2-bit roofline engine."""
    if not core_plan.exl3_roofline or core_plan.device.type != "cuda":
        return None
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA must be available before planning EXL3 roofline MoE")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("EXL3 roofline launch planning cannot run during capture")

    from b12x.moe._shared.kernels.exl3_roofline_launch import (
        compile_exl3_roofline_launches,
    )

    return compile_exl3_roofline_launches(
        capacity_tokens=max(int(capacity_tokens), 1),
        hidden_size=core_plan.k,
        intermediate_size=core_plan.n,
        num_experts=core_plan.weight_E,
        top_k=core_plan.num_topk,
        trellis_bits=core_plan.trellis_bits,
        prefill_mode=core_plan.exl3_prefill_mode,
        device=core_plan.device,
    )


def _bind_exl3_roofline_from_views(
    *,
    scratch_plan: TPMoEScratchPlan,
    tensors: Mapping[str, torch.Tensor],
    a: torch.Tensor,
    experts: B12XFP4ExpertWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor | None,
    input_scales_static: bool,
    fast_math: bool | None,
    activation_amax: torch.Tensor | None,
    layer_idx: int | None,
    route_expert_map: torch.Tensor | None,
    output_expert_map: torch.Tensor | None,
) -> TPMoEFP4Binding:
    """Bind canonical EXL3 2-bit weights to caller-owned roofline scratch views."""
    from b12x.moe._shared.kernels.exl3_roofline_launch import (
        Exl3RooflineBuffers,
        Exl3RooflineLaunches,
        lut_e4m3_direct_table,
    )

    core_plan = scratch_plan._core_workspace_plan
    if not core_plan.exl3_roofline:
        raise TypeError("scratch plan is not EXL3 roofline")
    if output_expert_map is not None:
        raise NotImplementedError(
            "EXL3 roofline does not support external output_expert_map"
        )
    if activation_amax is not None:
        raise NotImplementedError("EXL3 roofline does not collect activation amax")
    effective_fast_math = (
        scratch_plan.caps.w4a16_fast_math if fast_math is None else bool(fast_math)
    )
    if not effective_fast_math:
        raise NotImplementedError("EXL3 roofline requires fast_math=True")
    if a.ndim != 2 or tuple(a.shape[1:]) != (core_plan.k,):
        raise ValueError(
            f"input must have shape [M,{core_plan.k}], got {tuple(a.shape)}"
        )
    m = int(a.shape[0])
    capacity_tokens = core_plan.routed_rows // core_plan.num_topk
    if m <= 0 or m > capacity_tokens:
        raise ValueError(f"input rows must be in [1,{capacity_tokens}], got {m}")
    expected_routes = (m, core_plan.num_topk)
    if tuple(topk_weights.shape) != expected_routes:
        raise ValueError(
            f"topk_weights must have shape {expected_routes}, "
            f"got {tuple(topk_weights.shape)}"
        )
    if tuple(topk_ids.shape) != expected_routes:
        raise ValueError(
            f"topk_ids must have shape {expected_routes}, got {tuple(topk_ids.shape)}"
        )
    for name, tensor, dtype in (
        ("input", a, core_plan.dtype),
        ("topk_weights", topk_weights, torch.float32),
    ):
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
        if tensor.device != a.device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on {a.device}")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("topk_ids must be torch.int32 or torch.int64")
    if topk_ids.device != a.device or not topk_ids.is_contiguous():
        raise ValueError(f"topk_ids must be contiguous on {a.device}")
    if int(a.data_ptr()) % 16:
        raise ValueError("input must have at least 16-byte alignment")

    prepared = experts.representation_for("w4a16")
    if prepared.trellis is None or not prepared.trellis.intermediate_hadamard:
        raise TypeError(
            "EXL3 roofline requires prepared intermediate-Hadamard Trellis weights"
        )
    if prepared.w13.device != a.device:
        raise ValueError(
            f"prepared weights must be on {a.device}, got {prepared.w13.device}"
        )
    if (
        prepared.gate_suh is None
        or prepared.up_suh is None
        or prepared.down_svh is None
        or prepared.intermediate_rotations is None
        or prepared.intermediate_sign_table is None
        or prepared.intermediate_sign_patterns is None
    ):
        raise ValueError(
            "EXL3 roofline requires full-rotation Trellis scale and compact sign tables"
        )
    if route_expert_map is not None:
        raise ValueError("EXL3 roofline does not support route_expert_map")
    if (
        prepared.gate_suh.numel() != core_plan.k
        or prepared.up_suh.data_ptr() != prepared.gate_suh.data_ptr()
        or prepared.down_svh.numel() != core_plan.k
    ):
        raise ValueError(
            "EXL3 roofline requires shared broadcast gate/up suh and down svh vectors"
        )

    launches = scratch_plan._exl3_roofline_launches
    if not isinstance(launches, Exl3RooflineLaunches):
        raise RuntimeError("EXL3 roofline launches were not compiled")

    if output is None:
        output_tensor = tensors["full_rotation_output"][:m]
    else:
        if (
            output.device != a.device
            or output.ndim != 2
            or output.dtype not in (torch.bfloat16, torch.float32)
            or tuple(output.shape)
            not in {(m, core_plan.k), (capacity_tokens, core_plan.k)}
            or not output.is_contiguous()
            or int(output.data_ptr()) % 16
        ):
            raise ValueError(
                "EXL3 roofline output must be contiguous, 16-byte-aligned "
                f"bf16/fp32[{m},{core_plan.k}] on {a.device}"
            )
        output_tensor = output[:m]

    rot_flat = prepared.intermediate_rotations.reshape(-1)
    packed_rot = 1 if rot_flat.numel() != core_plan.weight_E * 3 * core_plan.n else 0
    buffers = Exl3RooflineBuffers(
        x_rot_f16=tensors["x_rot_f16"],
        a_scales=tensors["a_scales"],
        intermediate_u32=tensors["intermediate_u32"],
        fc1_accum_f32=tensors["fc1_accum_f32"],
        y_rot_bf16=tensors["y_rot_bf16"],
        packed_route_indices=tensors["packed_route_indices"],
        block_expert_ids=tensors["block_expert_ids"],
        packed_route_count=tensors["packed_route_count"],
        expert_offsets=tensors["expert_offsets"],
        expert_counts=tensors["expert_counts"],
        direct_lut=(
            launches.direct_lut
            if launches.direct_lut is not None
            else lut_e4m3_direct_table(a.device)
        ),
        w13_u32=prepared.w13.view(torch.uint32).reshape(-1),
        w2_u32=prepared.w2.view(torch.uint32).reshape(-1),
        rot_f16=rot_flat,
        rot_u16=rot_flat.view(torch.uint16),
        packed_rot=packed_rot,
        sign_patterns=prepared.intermediate_sign_patterns.reshape(-1),
        sign_table=prepared.intermediate_sign_table.reshape(-1),
        gate_suh=prepared.gate_suh.reshape(-1),
        down_svh=prepared.down_svh.reshape(-1),
    )
    return TPMoEFP4Binding(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        implementation="exl3_roofline",
        state_E=core_plan.state_E,
        weight_E=core_plan.weight_E,
        max_rows=core_plan.max_rows,
        k=core_plan.k,
        n=core_plan.n,
        num_topk=core_plan.num_topk,
        device=core_plan.device,
        dtype=core_plan.dtype,
        execution_plan=scratch_plan.launch_plan,
        output=output_tensor,
        input_scales_static=bool(input_scales_static),
        fast_math=True,
        quant_mode="w4a16",
        decode_config=scratch_plan.caps.decode_config,
        routed_rows_capacity=core_plan.routed_rows,
        layer_idx=layer_idx,
        route_block_size_m=core_plan.route_block_size_m,
        route_expert_map=route_expert_map,
        exl3_roofline_launches=launches,
        exl3_roofline_buffers=buffers,
    )


def _is_uniform_trellis_weight_plan(
    weight_plan: MoEWeightPreparationPlan,
    quant_mode: str,
) -> bool:
    return (
        weight_plan.source_format in _TRELLIS_SOURCE_FORMATS
        and _normalize_quant_mode(quant_mode) == "w4a16"
        and not weight_plan.trellis_pair_kinds
        and not weight_plan.intermediate_hadamard
        and not _uses_projection_mixed_trellis(weight_plan)
    )


def _is_tunable_trellis_weight_plan(
    weight_plan: MoEWeightPreparationPlan,
    quant_mode: str,
) -> bool:
    return (
        weight_plan.source_format in _TRELLIS_SOURCE_FORMATS
        and _normalize_quant_mode(quant_mode) == "w4a16"
        and not weight_plan.trellis_pair_kinds
        and not weight_plan.intermediate_hadamard
    )


def _resolve_uniform_trellis_launch_overrides(
    caps: TPMoEScratchCaps,
) -> tuple[
    bool,
    tuple[int, int, int, int] | None,
    int | None,
    int | None,
    int,
]:
    """Resolve one effective launch configuration from caps and decode_config.

    Returns ``(is_uniform_trellis, tile_config, explicit_block_size_m,
    pipeline_stages, small_m_occupancy)``. Rejects conflicting duplicate
    ``w4a16_block_size_m`` declarations between ``caps`` and ``decode_config``,
    rejects conflicting ``caps.w4a16_small_m_occupancy == 2`` when
    ``decode_config.w4a16_small_m_occupancy == 1`` for uniform Trellis (keeping
    ``decode_config`` authoritative for frozen-pool validation), and rejects
    incompatible ``(pipeline_stages > 3, small_m_occupancy == 2)``.
    """
    uniform_trellis = _is_uniform_trellis_weight_plan(
        caps.weight_plan,
        caps.quant_mode,
    )
    tunable_trellis = _is_tunable_trellis_weight_plan(
        caps.weight_plan,
        caps.quant_mode,
    )
    cfg_block = caps.decode_config.w4a16_block_size_m
    if (
        caps.w4a16_block_size_m is not None
        and cfg_block is not None
        and int(caps.w4a16_block_size_m) != int(cfg_block)
    ):
        raise ValueError(
            "TPMoEScratchCaps.w4a16_block_size_m conflicts with "
            f"decode_config.w4a16_block_size_m ({caps.w4a16_block_size_m} vs {cfg_block})"
        )
    explicit_block = (
        int(caps.w4a16_block_size_m)
        if caps.w4a16_block_size_m is not None
        else (int(cfg_block) if tunable_trellis and cfg_block is not None else None)
    )
    tile = (
        caps.decode_config.w4a16_tile_config
        if tunable_trellis and caps.decode_config.w4a16_tile_config is not None
        else caps.weight_plan.trellis_tile_config
    )
    pipeline_stages = (
        caps.decode_config.w4a16_pipeline_stages if tunable_trellis else None
    )
    if (
        uniform_trellis
        and int(caps.w4a16_small_m_occupancy) == 2
        and int(caps.decode_config.w4a16_small_m_occupancy) != 2
    ):
        raise ValueError(
            "TPMoEScratchCaps.w4a16_small_m_occupancy conflicts with "
            f"decode_config.w4a16_small_m_occupancy ({caps.w4a16_small_m_occupancy} vs "
            f"{caps.decode_config.w4a16_small_m_occupancy})"
        )
    small_m_occupancy = (
        int(caps.decode_config.w4a16_small_m_occupancy)
        if uniform_trellis
        else int(caps.w4a16_small_m_occupancy)
    )
    if (
        uniform_trellis
        and pipeline_stages is not None
        and int(pipeline_stages) > 3
        and int(small_m_occupancy) == 2
    ):
        raise ValueError(
            "uniform trellis_t256 small_m_occupancy=2 requires "
            f"w4a16_pipeline_stages <= 3, got {pipeline_stages}"
        )
    return uniform_trellis, tile, explicit_block, pipeline_stages, small_m_occupancy


def _resolve_trellis_route_block_size(
    caps: TPMoEScratchCaps,
    *,
    overrides: tuple[
        bool, tuple[int, int, int, int] | None, int | None, int | None, int
    ]
    | None = None,
) -> int | None:
    """Resolve the one route geometry shared by trellis sizing and binding."""
    (
        _uniform_trellis,
        tile,
        explicit_block,
        pipeline_stages,
        small_m_occupancy,
    ) = (
        _resolve_uniform_trellis_launch_overrides(caps)
        if overrides is None
        else overrides
    )
    if explicit_block is not None:
        return explicit_block
    if caps.source_format not in _TRELLIS_SOURCE_FORMATS:
        return None
    if _normalize_quant_mode(caps.quant_mode) != "w4a16":
        # Trellis sources under w4a8_mx run the micro/dynamic regimes,
        # which do not use the w4a16 route-block geometry.
        return None
    from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m

    token_counts = _arena_core_token_counts(
        max_tokens=caps.max_tokens,
        num_topk=caps.num_topk,
        core_token_counts=caps.core_token_counts,
        quant_mode=caps.quant_mode,
        bucket_w4a16_tokens=False,
    )
    route_experts = caps.route_num_experts or caps.weight_E
    preferred = select_route_block_size_m(
        max(token_counts),
        caps.num_topk,
        route_experts,
    )
    if tile is None or torch.device(caps.device).type != "cuda":
        return preferred
    # Native Trellis packing fixes both projection tiles. The route block
    # must fit those tiles' shared memory, not a different automatically
    # selected GEMM tile with the same logical weight dimensions.
    from b12x.moe._shared.kernels.w4a16.host import (
        route_block_sizes_for_capacity,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.config import _candidate_tile_fits

    props = torch.cuda.get_device_properties(caps.device)
    budget = int(props.shared_memory_per_block_optin) - 512
    is_mixed = _uses_projection_mixed_trellis(caps.weight_plan)
    if is_mixed:
        from b12x.moe.fused_moe.trellis import resolve_mixed_trellis_tiers

        resolved_tier_bits = resolve_mixed_trellis_tiers(
            caps.weight_plan.trellis_codebook or "mcg",
            caps.weight_plan.trellis_tier_bits,
        )
        max_mixed_bsm = mixed_trellis_max_route_block_size(
            resolved_tier_bits,
            default=_PROJECTION_MIXED_TRELLIS_MAX_ROUTE_BLOCK_SIZE,
        )
    else:
        resolved_tier_bits = None
        max_mixed_bsm = _PROJECTION_MIXED_TRELLIS_MAX_ROUTE_BLOCK_SIZE
    candidates = route_block_sizes_for_capacity(
        max_tokens=max(token_counts),
        topk=caps.num_topk,
        num_experts=route_experts,
    )
    if is_mixed:
        candidates = tuple(b for b in candidates if b <= max_mixed_bsm)
    planner_bits = (
        mixed_trellis_max_planner_bits(resolved_tier_bits)
        if is_mixed
        else trellis_planner_weight_bits(caps.weight_plan.trellis_bits or 3)
    )
    fc1_rows = caps.n
    for block_rows in reversed(candidates):
        fc2_block = 8 if (is_mixed and block_rows in (32, 64)) else block_rows
        phases = (
            (fc1_rows, caps.k, tile[:2], block_rows),
            (caps.k, caps.n, tile[2:], fc2_block),
        )
        if all(
            _candidate_tile_fits(
                problem_n=n,
                problem_k=k,
                cta_m_blocks=(p_block + 15) // 16,
                tile_k=tk,
                tile_n=tn,
                cta_threads=tk * tn // 64,
                max_shared_mem=budget,
                scale_format="e4m3_k32",
                weight_layout="trellis_t256",
                weight_bits=planner_bits,
                uses_m_block_8=p_block == 8,
                pipeline_stages=pipeline_stages,
                small_m_occupancy=small_m_occupancy,
            )
            for n, k, (tk, tn), p_block in phases
        ):
            return block_rows
    raise ValueError("Native Trellis projection tiles exceed shared-memory capacity")


def _plan_tp_moe_arena_layout_from_caps(
    caps: TPMoEScratchCaps,
    *,
    deterministic_output: bool | None = None,
) -> TPMoEArenaLayout:
    if not isinstance(caps, TPMoEScratchCaps):
        raise TypeError("caps must be a TPMoEScratchCaps")
    if deterministic_output is None:
        deterministic_output = caps.deterministic_output
    return plan_tp_moe_arena_layout(
        max_tokens=caps.max_tokens,
        num_topk=caps.num_topk,
        device=caps.device,
        weight_plan=caps.weight_plan,
        core_token_counts=caps.core_token_counts,
        route_num_experts=caps.route_num_experts,
        route_logits_dtype=caps.route_logits_dtype,
        quant_mode=caps.quant_mode,
        apply_router_weight_on_input=caps.apply_router_weight_on_input,
        swiglu_limit=caps.swiglu_limit,
        swiglu_clamp_after_silu=caps.swiglu_clamp_after_silu,
        swiglu_alpha=caps.swiglu_alpha,
        swiglu_beta=caps.swiglu_beta,
        relu2_clamp_scale=caps.relu2_clamp_scale,
        collect_activation_amax=caps.collect_activation_amax,
        deterministic_output=deterministic_output,
        raw_routes=caps.output_layout == "routes",
        w4a16_block_size_m=_resolve_trellis_route_block_size(caps),
        w4a16_prefill_fused_sum=caps.w4a16_prefill_fused_sum,
        w4a16_fast_math=caps.w4a16_fast_math,
        w4a16_a4_prefill_terms=(
            caps.w4a16_a4_prefill_terms if caps.w4a16_a4_prefill_enabled else None
        ),
        exl3_roofline=caps.exl3_roofline,
        exl3_prefill_mode=caps.exl3_prefill_mode,
        smallm_tokens=int(caps.smallm_tokens),
        prequantized_input=caps.prequantized_input,
        decode_config=caps.decode_config,
    )


def tp_moe_required_nbytes(caps: TPMoEScratchCaps) -> int:
    """Return the planned arena bytes without compiling launches or retaining storage."""
    return _plan_tp_moe_arena_layout_from_caps(caps).total_nbytes


def plan_tp_moe_scratch(
    caps: TPMoEScratchCaps,
    *,
    prewarm_launches: bool = True,
) -> TPMoEScratchPlan:
    deterministic_output = caps.deterministic_output
    layout = _plan_tp_moe_arena_layout_from_caps(
        caps,
        deterministic_output=deterministic_output,
    )
    capacity_tokens = max(layout.core_token_counts or (int(caps.max_tokens),))
    launch_plan = plan_tp_moe_execution(
        num_tokens=capacity_tokens,
        num_topk=caps.num_topk,
        device=caps.device,
        weight_plan=caps.weight_plan,
        quant_mode=caps.quant_mode,
        swiglu_limit=caps.swiglu_limit,
        swiglu_clamp_after_silu=caps.swiglu_clamp_after_silu,
        swiglu_alpha=caps.swiglu_alpha,
        swiglu_beta=caps.swiglu_beta,
        relu2_clamp_scale=caps.relu2_clamp_scale,
        apply_router_weight_on_input=caps.apply_router_weight_on_input,
        deterministic_output=deterministic_output,
        decode_config=caps.decode_config,
        reserve_sms=caps.reserve_sms,
        skip_zero_scatter=caps.skip_zero_scatter,
    )
    launch_overrides = _resolve_uniform_trellis_launch_overrides(caps)
    resolved_trellis_tile = launch_overrides[1]
    resolved_block_size_m = _resolve_trellis_route_block_size(
        caps, overrides=launch_overrides
    )
    core_workspace_plan = _plan_core_workspace(
        launch_plan.implementation,
        launch_plan.quant_mode,
        launch_plan.state_E,
        launch_plan.weight_E,
        launch_plan.k,
        launch_plan.n,
        launch_plan.num_topk,
        launch_plan.device,
        launch_plan.dtype,
        routed_rows=launch_plan.routed_rows,
        max_rows=launch_plan.max_rows,
        activation=launch_plan.activation,
        dynamic_physical_tiles=launch_plan.dynamic_physical_tiles,
        dynamic_task_capacity=launch_plan.dynamic_task_capacity,
        dynamic_tile_m=launch_plan.execution.tile_m,
        dynamic_tile_n=launch_plan.execution.tile_n,
        dynamic_route_mode=launch_plan.decode_config.dynamic_route_mode,
        nvfp4_materialize_intermediate=launch_plan.decode_config.nvfp4_materialize_intermediate,
        nvfp4_decode_tc=launch_plan.decode_config.nvfp4_decode_tc,
        nvfp4_decode_tc_chunk_groups=launch_plan.decode_config.nvfp4_decode_tc_chunk_groups,
        prequantized_input=caps.prequantized_input,
        w4a8_repacked=launch_plan.execution.weight_layout
        is PreparedWeightLayout.QMMA_REPACKED,
        source_format=caps.source_format,
        w13_layout=caps.w13_layout,
        w4a16_weight_layout=caps.w4a16_weight_layout,
        w4a16_scale_format=caps.w4a16_scale_format,
        route_num_experts=caps.route_num_experts,
        w4a16_block_size_m=resolved_block_size_m,
        w4a16_prefill_fused_sum=caps.w4a16_prefill_fused_sum,
        trellis_bits=caps.weight_plan.trellis_bits or 3,
        trellis_tile_config=resolved_trellis_tile,
        trellis_pair_kinds=caps.weight_plan.trellis_pair_kinds,
        trellis_tier_bits=caps.weight_plan.trellis_tier_bits,
        trellis_codebook=_derive_trellis_codebook(
            caps.weight_plan.source_format, caps.weight_plan.trellis_codebook
        ),
        intermediate_hadamard=caps.weight_plan.intermediate_hadamard,
        projection_mixed_trellis=_uses_projection_mixed_trellis(caps.weight_plan),
        exl3_roofline=caps.exl3_roofline,
        exl3_prefill_mode=caps.exl3_prefill_mode,
        w4a16_fast_math=caps.w4a16_fast_math,
        w4a16_a4_prefill_terms=(
            caps.w4a16_a4_prefill_terms if caps.w4a16_a4_prefill_enabled else None
        ),
        apply_router_weight_on_input=caps.apply_router_weight_on_input,
        collect_activation_amax=caps.collect_activation_amax,
        deterministic_output=launch_plan.deterministic_output,
        raw_routes=caps.output_layout == "routes",
        swiglu_limit=launch_plan.swiglu_limit,
        swiglu_clamp_after_silu=launch_plan.swiglu_clamp_after_silu,
        swiglu_alpha=launch_plan.swiglu_alpha,
        swiglu_beta=launch_plan.swiglu_beta,
        relu2_clamp_scale=launch_plan.relu2_clamp_scale,
    )
    if prewarm_launches:
        fused_launches, topk_sum_launches = _plan_full_rotation_w4a16_launches(
            caps=caps,
            core_plan=core_workspace_plan,
            capacity_tokens=capacity_tokens,
            overrides=launch_overrides,
        )
        mixed_trellis_launches = _plan_projection_mixed_trellis_launches(
            caps=caps,
            core_plan=core_workspace_plan,
            capacity_tokens=capacity_tokens,
        )
        exl3_roofline_launches = _plan_exl3_roofline_launches(
            caps=caps,
            core_plan=core_workspace_plan,
            capacity_tokens=capacity_tokens,
        )
    else:
        fused_launches = ()
        topk_sum_launches = ()
        mixed_trellis_launches = ()
        exl3_roofline_launches = None
    route_pack_launches = None
    if (
        prewarm_launches
        and (
            core_workspace_plan.full_rotation
            or core_workspace_plan.projection_mixed_trellis
        )
        and not core_workspace_plan.exl3_roofline
        and core_workspace_plan.device.type == "cuda"
    ):
        from b12x.moe._shared.kernels.w4a16.route_pack import (
            compile_w4a16_route_pack_launches,
        )

        rp_block_size = (
            mixed_trellis_launches[0][3].moe_block_size
            if (core_workspace_plan.projection_mixed_trellis and mixed_trellis_launches)
            else resolved_block_size_m
        )
        route_pack_launches = compile_w4a16_route_pack_launches(
            tokens=capacity_tokens,
            topk=core_workspace_plan.num_topk,
            block_size=rp_block_size,
            num_experts=core_workspace_plan.route_E,
            ordinal=(
                core_workspace_plan.device.index
                if core_workspace_plan.device.index is not None
                else torch.cuda.current_device()
            ),
            bucket_tokens=False,
        )
        if core_workspace_plan.projection_mixed_trellis and mixed_trellis_launches:
            from b12x._lib.compile_plan import attach_programs

            mixed_trellis_launches = tuple(
                (
                    *item[:3],
                    attach_programs(
                        replace(item[3], route_pack_launches=route_pack_launches),
                        item[3],
                        route_pack_launches,
                    ),
                )
                for item in mixed_trellis_launches
            )
    return TPMoEScratchPlan(
        caps=caps,
        layout=layout,
        launch_plan=launch_plan,
        _core_workspace_plan=core_workspace_plan,
        _scratch_specs=(
            scratch_buffer_spec(
                "tp_moe.scratch",
                nbytes=layout.total_nbytes,
                device=torch.device(caps.device),
            ),
        ),
        # Retain every route/GEMM/reduction program required after cache eviction.
        _prewarmed_fused_launches=fused_launches,
        _prewarmed_topk_sum_launches=topk_sum_launches,
        _mixed_trellis_launches=mixed_trellis_launches,
        _exl3_roofline_launches=exl3_roofline_launches,
        _prewarmed_route_pack_launches=route_pack_launches,
    )


def _w4a16_element_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    raise TypeError(f"unsupported W4A16 activation dtype {dtype}")


def _prewarm_w4a16_planned_launches(
    workspace: TPW4A16Workspace,
    *,
    token_counts: tuple[int, ...],
    apply_router_weight_on_input: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float,
    swiglu_beta: float,
    swiglu_clamp_after_silu: bool = False,
    relu2_clamp_scale: float | None = None,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    w13_layout: str = "w13",
    collect_activation_amax: bool = False,
    prefill_fused_sum: bool = False,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
    reserve_sms: int = 0,
) -> None:
    """Resolve every W4A16 kernel shape owned by a frozen arena.

    ``weight_layout`` and ``w13_layout`` must match the prepared weights the
    binding will run with: E8M0 sources keep native ``modelopt`` weights (so the
    FC1 ``source_n_rotation`` depends on ``w13_layout``), while NVFP4 sources are
    ``packed`` (rotation already folded in, ``w13_layout`` irrelevant).
    """
    if workspace.device.type != "cuda":
        raise RuntimeError("W4A16 MoE launch planning requires a CUDA device")
    scale_format = _normalize_w4a16_scale_format(scale_format)
    weight_layout = _normalize_w4a16_weight_layout(weight_layout)
    full_rotation = bool(workspace.full_rotation)
    if full_rotation:
        w13_layout = (
            "trellis_t256_proj"
            if is_gated_moe_activation(workspace.activation)
            else "packed"
        )
    else:
        w13_layout = _normalize_w13_layout(w13_layout)
    collect_activation_amax = bool(collect_activation_amax)

    from b12x.moe._shared.kernels.w4a16.host import (
        prefill_fused_sum_eligible,
        route_pack_capacity,
        select_route_block_size_m,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _DEFAULT_MAX_SHARED_MEM,
        _MAX_DIRECT_TOPK_ROUTE_M,
        _TC_DECODE_MAX_M,
        _W4A16_SMALL_M_DIRECT_MAX_M,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.buffers import _rot_scales_dummy
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum import (
        _select_w4a16_topk_sum_vec8_tiles_h,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import compile_w4a16_topk_sum
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        pack_topk_routes_by_expert,
    )

    token_counts = tuple(
        sorted({max(int(token_count), 1) for token_count in token_counts})
    )
    if not token_counts:
        raise ValueError("W4A16 launch planning requires at least one token count")

    t0 = time.perf_counter() if _B12X_TIMING else 0.0
    with torch.cuda.device(workspace.device):
        is_capturing = torch.cuda.is_current_stream_capturing()
        _rot_scales_dummy(workspace.device)
        props = torch.cuda.get_device_properties(workspace.device)
        sms = get_active_sm_count(workspace.device)
        effective_cooperative_sms(workspace.device, reserve_sms, available_sms=sms)
        max_shared_mem = int(
            getattr(props, "shared_memory_per_block_optin", _DEFAULT_MAX_SHARED_MEM)
        )
        input_element_dtype = _w4a16_element_dtype(workspace.dtype)
        element_dtype = "fp16" if full_rotation else input_element_dtype
        fused_launches: dict[object, object] = {}
        topk_sum_launches: dict[tuple[int, torch.dtype, bool], object] = {}
        mapped_direct_launches: dict[int, object] = {}
        direct_topk_launches: dict[int, object] = {}
        tc_decode_launches: dict[int, object] = {}
        # TC-decode is a packed-layout small-M decode path; always build its
        # fused-sum launch variant for the supported decode sizes so the binding
        # can dispatch to it instead of the general fused launch.
        build_tc_decode = bool(
            not collect_activation_amax
            and weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
            and element_dtype == "bf16"
            and is_gated_moe_activation(workspace.activation)
        )
        for token_count in token_counts:
            t_token = time.perf_counter() if _B12X_TIMING else 0.0
            block_size_m = workspace.route_block_size_m or select_route_block_size_m(
                token_count, workspace.num_topk, workspace.route_E
            )
            routed_rows = int(token_count) * int(workspace.num_topk)
            _, _, max_m_blocks = route_pack_capacity(
                routed_rows,
                block_size_m,
                workspace.route_E,
                topk=workspace.num_topk,
                bucket_tokens=not full_rotation,
            )
            t_shape = time.perf_counter() if _B12X_TIMING else 0.0
            fused_key = (
                weight_layout,
                scale_format,
                token_count,
                collect_activation_amax,
            )
            build_prefill_fused_sum = prefill_fused_sum_eligible(
                dtype=element_dtype,
                m=token_count,
                full_rotation=full_rotation,
                weight_layout=weight_layout,
                collect_activation_amax=collect_activation_amax,
                enabled=prefill_fused_sum,
            )
            # Rotation-table row count belongs to the prepared artifact, which
            # is not bound until after the workspace is frozen. Resolve both
            # full-rotation specializations now so either artifact contract is
            # graph-safe and allocation-free at bind/run time.
            broadcast_suh_options = (False, True) if full_rotation else (False,)
            for broadcast_suh in broadcast_suh_options:
                resolved_fused = compile_w4a16_fused_moe(
                    size_m=token_count,
                    hidden_size=workspace.k,
                    intermediate_size=workspace.n,
                    num_experts=workspace.weight_E,
                    top_k=workspace.num_topk,
                    activation=workspace.activation,
                    apply_router_weight_on_input=bool(apply_router_weight_on_input),
                    zero_fc2_output=False,
                    moe_block_size=block_size_m,
                    max_m_blocks=max_m_blocks,
                    element_dtype=element_dtype,
                    sms=sms,
                    max_shared_mem=max_shared_mem,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    relu2_clamp_scale=relu2_clamp_scale,
                    weight_layout=weight_layout,
                    scale_format=scale_format,
                    w13_layout=w13_layout,
                    prefill_fused_sum_fp32=build_prefill_fused_sum,
                    collect_activation_amax=collect_activation_amax,
                    trellis_bits=workspace.trellis_bits,
                    trellis_codebook=workspace.trellis_codebook or LUT_E4M3,
                    fc1_trellis_pair_kind=_fc_trellis_pair_kind(workspace),
                    fc2_trellis_pair_kind=_fc_trellis_pair_kind(workspace),
                    force_tile_config=workspace.trellis_tile_config,
                    pipeline_stages=pipeline_stages,
                    small_m_occupancy=small_m_occupancy,
                    intermediate_rotation=full_rotation,
                    full_rotation=full_rotation,
                    intermediate_hadamard=workspace.intermediate_hadamard,
                    rotation_input_dtype=input_element_dtype,
                    broadcast_suh=broadcast_suh,
                    reserve_sms=reserve_sms,
                )
                if not broadcast_suh:
                    fused_launches[fused_key] = resolved_fused
            t_fused = time.perf_counter() if _B12X_TIMING else 0.0
            if full_rotation:
                for ids_dtype in (torch.int32, torch.int64):
                    for mapped in (False, True):
                        for broadcast_svh in (False, True):
                            resolved_topk_sum = compile_w4a16_topk_sum(
                                m=token_count,
                                topk=workspace.num_topk,
                                hidden_size=workspace.k,
                                element_dtype=element_dtype,
                                full_rotation=True,
                                intermediate_hadamard=workspace.intermediate_hadamard,
                                num_experts=workspace.weight_E,
                                route_num_experts=(workspace.route_E if mapped else 0),
                                route_ids_dtype=ids_dtype,
                                use_expert_map=mapped,
                                broadcast_svh=broadcast_svh,
                            )
                            if not broadcast_svh:
                                topk_sum_launches[(token_count, ids_dtype, mapped)] = (
                                    resolved_topk_sum
                                )
            elif not build_prefill_fused_sum:
                warm_decode_sum = _select_w4a16_topk_sum_vec8_tiles_h(
                    m=token_count,
                    topk=workspace.num_topk,
                    hidden_size=workspace.k,
                ) != _select_w4a16_topk_sum_vec8_tiles_h(
                    m=1,
                    topk=workspace.num_topk,
                    hidden_size=workspace.k,
                )
                for ids_dtype in (torch.int32, torch.int64):
                    for mapped in (False, True):
                        topk_sum_launches[(token_count, ids_dtype, mapped)] = (
                            compile_w4a16_topk_sum(
                                m=token_count,
                                topk=workspace.num_topk,
                                hidden_size=workspace.k,
                                element_dtype=element_dtype,
                                num_experts=workspace.weight_E if mapped else 0,
                                route_num_experts=workspace.route_E if mapped else 0,
                                route_ids_dtype=ids_dtype,
                                use_expert_map=mapped,
                            )
                        )
                        if (
                            warm_decode_sum
                            and (0, ids_dtype, mapped) not in topk_sum_launches
                        ):
                            topk_sum_launches[(0, ids_dtype, mapped)] = (
                                compile_w4a16_topk_sum(
                                    m=1,
                                    topk=workspace.num_topk,
                                    hidden_size=workspace.k,
                                    element_dtype=element_dtype,
                                    num_experts=workspace.weight_E if mapped else 0,
                                    route_num_experts=(
                                        workspace.route_E if mapped else 0
                                    ),
                                    route_ids_dtype=ids_dtype,
                                    use_expert_map=mapped,
                                )
                            )
            t_sum = time.perf_counter() if _B12X_TIMING else 0.0

            # The real route-pack launch happens in run_w4a16_moe. During CUDA
            # graph capture this prewarm-only launch would be recorded as
            # useless work in every captured MoE graph.
            if is_capturing:
                if _B12X_TIMING:
                    total_ms = (t_sum - t_token) * 1000.0
                    if total_ms >= _B12X_TIMING_THRESHOLD_MS:
                        logger.warning(
                            "b12x_w4a16_prewarm timing tokens=%d capturing=%s "
                            "shape=%.3fms compile_fused=%.3fms "
                            "compile_sum=%.3fms route_pack=skipped total=%.3fms",
                            int(token_count),
                            is_capturing,
                            (t_shape - t_token) * 1000.0,
                            (t_fused - t_shape) * 1000.0,
                            (t_sum - t_fused) * 1000.0,
                            total_ms,
                        )
                continue

            route_pack_key = route_pack_prewarm_key(
                workspace.device.type,
                int(torch.cuda.current_device()),
                torch.int32,
                token_count,
                workspace.num_topk,
                workspace.packed_route_indices.numel(),
                workspace.block_expert_ids.numel(),
                int(block_size_m),
                int(workspace.route_E),
                False,
            )
            if route_pack_key in _W4A16_ROUTE_PACK_PREWARMED:
                if _B12X_TIMING:
                    total_ms = (t_sum - t_token) * 1000.0
                    if total_ms >= _B12X_TIMING_THRESHOLD_MS:
                        logger.warning(
                            "b12x_w4a16_prewarm timing tokens=%d capturing=%s "
                            "shape=%.3fms compile_fused=%.3fms "
                            "compile_sum=%.3fms route_pack=cached total=%.3fms",
                            int(token_count),
                            is_capturing,
                            (t_shape - t_token) * 1000.0,
                            (t_fused - t_shape) * 1000.0,
                            (t_sum - t_fused) * 1000.0,
                            total_ms,
                        )
                continue

            dummy_topk_ids = torch.empty(
                token_count,
                workspace.num_topk,
                dtype=torch.int32,
                device=workspace.device,
            )
            dummy_topk_ids.zero_()
            pack_topk_routes_by_expert(
                dummy_topk_ids,
                block_size_m,
                workspace.route_E,
                packed_route_indices=workspace.packed_route_indices,
                block_expert_ids=workspace.block_expert_ids,
                packed_route_count=workspace.packed_route_count,
                expert_offsets=workspace.expert_offsets,
            )
            _W4A16_ROUTE_PACK_PREWARMED.add(route_pack_key)
            if _B12X_TIMING:
                t_route = time.perf_counter()
                total_ms = (t_route - t_token) * 1000.0
                if total_ms >= _B12X_TIMING_THRESHOLD_MS:
                    logger.warning(
                        "b12x_w4a16_prewarm timing tokens=%d capturing=%s "
                        "shape=%.3fms compile_fused=%.3fms compile_sum=%.3fms "
                        "route_pack=%.3fms total=%.3fms",
                        int(token_count),
                        is_capturing,
                        (t_shape - t_token) * 1000.0,
                        (t_fused - t_shape) * 1000.0,
                        (t_sum - t_fused) * 1000.0,
                        (t_route - t_sum) * 1000.0,
                        total_ms,
                    )
        mapped_tc_decode = bool(
            not full_rotation
            and weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
            and element_dtype == "bf16"
            and is_gated_moe_activation(workspace.activation)
        )
        if (full_rotation or mapped_tc_decode) and not collect_activation_amax:
            # Capture buckets are usually powers of two, while speculative
            # decode can produce any m in this range. Precompile every exact
            # mapped-direct geometry. Packed W4A16 folds the top-k reduction
            # into FC2; full-rotation Trellis retains its ordered FP32 reducer.
            for direct_m in range(1, _W4A16_SMALL_M_DIRECT_MAX_M + 1):
                direct_block_size_m = (
                    workspace.route_block_size_m
                    or select_route_block_size_m(
                        direct_m,
                        workspace.num_topk,
                        workspace.route_E,
                    )
                )
                for broadcast_suh in (False, True) if full_rotation else (False,):
                    resolved_mapped_direct = compile_w4a16_fused_moe(
                        size_m=direct_m,
                        hidden_size=workspace.k,
                        intermediate_size=workspace.n,
                        num_experts=workspace.weight_E,
                        top_k=workspace.num_topk,
                        activation=workspace.activation,
                        apply_router_weight_on_input=bool(apply_router_weight_on_input),
                        zero_fc2_output=False,
                        moe_block_size=direct_block_size_m,
                        max_m_blocks=direct_m * int(workspace.num_topk),
                        element_dtype=element_dtype,
                        sms=sms,
                        max_shared_mem=max_shared_mem,
                        swiglu_limit=swiglu_limit,
                        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                        swiglu_alpha=swiglu_alpha,
                        swiglu_beta=swiglu_beta,
                        relu2_clamp_scale=relu2_clamp_scale,
                        weight_layout=weight_layout,
                        scale_format=scale_format,
                        w13_layout=w13_layout,
                        collect_activation_amax=False,
                        trellis_bits=workspace.trellis_bits,
                        trellis_codebook=workspace.trellis_codebook or LUT_E4M3,
                        fc1_trellis_pair_kind=_fc_trellis_pair_kind(workspace),
                        fc2_trellis_pair_kind=_fc_trellis_pair_kind(workspace),
                        force_tile_config=workspace.trellis_tile_config,
                        pipeline_stages=pipeline_stages,
                        small_m_occupancy=small_m_occupancy,
                        direct_topk_routes=True,
                        use_expert_map=True,
                        tc_decode_fused_sum=mapped_tc_decode,
                        intermediate_rotation=full_rotation,
                        full_rotation=full_rotation,
                        intermediate_hadamard=workspace.intermediate_hadamard,
                        rotation_input_dtype=input_element_dtype,
                        broadcast_suh=broadcast_suh,
                        reserve_sms=reserve_sms,
                    )
                    if not broadcast_suh:
                        mapped_direct_launches[direct_m] = resolved_mapped_direct
                if full_rotation:
                    for broadcast_svh in (False, True):
                        resolved_topk_sum = compile_w4a16_topk_sum(
                            m=direct_m,
                            topk=workspace.num_topk,
                            hidden_size=workspace.k,
                            element_dtype=element_dtype,
                            full_rotation=True,
                            intermediate_hadamard=workspace.intermediate_hadamard,
                            num_experts=workspace.weight_E,
                            route_num_experts=workspace.route_E,
                            route_ids_dtype=torch.int32,
                            use_expert_map=True,
                            broadcast_svh=broadcast_svh,
                        )
                        if not broadcast_svh:
                            topk_sum_launches[(direct_m, torch.int32, True)] = (
                                resolved_topk_sum
                            )

        if build_tc_decode:
            # The capture/route-pack token counts above are powers of two, but the
            # real decode shapes are seqs*(1+num_spec) (e.g. 3, 6 under MTP). The
            # binding looks up TC-decode launches by the *exact* runtime m, so build
            # one for every small-M size in the supported range, independent of the
            # capture buckets.
            for tc_m in range(1, _TC_DECODE_MAX_M + 1):
                tc_block_size_m = select_route_block_size_m(
                    tc_m, workspace.num_topk, workspace.weight_E
                )
                tc_decode_launches[tc_m] = compile_w4a16_fused_moe(
                    size_m=tc_m,
                    hidden_size=workspace.k,
                    intermediate_size=workspace.n,
                    num_experts=workspace.weight_E,
                    top_k=workspace.num_topk,
                    activation=workspace.activation,
                    apply_router_weight_on_input=bool(apply_router_weight_on_input),
                    zero_fc2_output=False,
                    moe_block_size=tc_block_size_m,
                    # Direct-topk routing uses one block per routed row.
                    max_m_blocks=tc_m * int(workspace.num_topk),
                    element_dtype=element_dtype,
                    sms=sms,
                    max_shared_mem=max_shared_mem,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    relu2_clamp_scale=relu2_clamp_scale,
                    weight_layout=weight_layout,
                    scale_format=scale_format,
                    w13_layout=w13_layout,
                    small_m_occupancy=small_m_occupancy,
                    direct_topk_routes=True,
                    tc_decode_fused_sum=True,
                    reserve_sms=reserve_sms,
                )

        build_direct_topk = bool(
            not collect_activation_amax
            and weight_layout in {"packed", "iq2_xs", "iq2_xxs", "q8_0", "nrv1", "nrv2"}
            and not is_gated_moe_activation(workspace.activation)
        )
        if build_direct_topk:
            for direct_m in range(1, _MAX_DIRECT_TOPK_ROUTE_M + 1):
                direct_block_size_m = select_route_block_size_m(
                    direct_m,
                    workspace.num_topk,
                    workspace.route_E,
                )
                direct_topk_launches[direct_m] = compile_w4a16_fused_moe(
                    size_m=direct_m,
                    hidden_size=workspace.k,
                    intermediate_size=workspace.n,
                    num_experts=workspace.weight_E,
                    top_k=workspace.num_topk,
                    activation=workspace.activation,
                    apply_router_weight_on_input=bool(apply_router_weight_on_input),
                    zero_fc2_output=False,
                    moe_block_size=direct_block_size_m,
                    max_m_blocks=direct_m * int(workspace.num_topk),
                    element_dtype=element_dtype,
                    sms=sms,
                    max_shared_mem=max_shared_mem,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    swiglu_alpha=swiglu_alpha,
                    swiglu_beta=swiglu_beta,
                    relu2_clamp_scale=relu2_clamp_scale,
                    weight_layout=weight_layout,
                    scale_format=scale_format,
                    w13_layout=w13_layout,
                    small_m_occupancy=small_m_occupancy,
                    direct_topk_routes=True,
                    reserve_sms=reserve_sms,
                )
                for ids_dtype in (torch.int32, torch.int64):
                    for mapped in (False, True):
                        topk_sum_launches[(direct_m, ids_dtype, mapped)] = (
                            compile_w4a16_topk_sum(
                                m=direct_m,
                                topk=workspace.num_topk,
                                hidden_size=workspace.k,
                                element_dtype=element_dtype,
                                num_experts=workspace.weight_E if mapped else 0,
                                route_num_experts=workspace.route_E if mapped else 0,
                                route_ids_dtype=ids_dtype,
                                use_expert_map=mapped,
                            )
                        )

        workspace.planned_fused_moe_launches = fused_launches
        workspace.planned_topk_sum_launches = topk_sum_launches
        workspace.planned_mapped_direct_launches = mapped_direct_launches
        workspace.planned_direct_topk_launches = direct_topk_launches
        workspace.planned_tc_decode_launches = tc_decode_launches
        workspace.planned_scale_format = scale_format
        workspace.planned_collect_activation_amax = collect_activation_amax
    if _B12X_TIMING:
        t_done = time.perf_counter()
        total_ms = (t_done - t0) * 1000.0
        if total_ms >= _B12X_TIMING_THRESHOLD_MS:
            logger.warning(
                "b12x_w4a16_prewarm_total timing counts=%s capturing=%s total=%.3fms",
                token_counts,
                is_capturing,
                total_ms,
            )


def materialize_tp_moe_arena_workspaces(
    pool: TPMoEWorkspacePool,
    *,
    caps: TPMoEScratchCaps,
) -> None:
    """Materialize graph-sensitive pool state from one authoritative plan."""
    if not isinstance(caps, TPMoEScratchCaps):
        raise TypeError("caps must be a TPMoEScratchCaps")
    t0 = time.perf_counter() if _B12X_TIMING else 0.0
    weight_plan = caps.weight_plan
    max_tokens = caps.max_tokens
    num_topk = caps.num_topk
    device = caps.device
    quant_mode = caps.quant_mode
    source_format = caps.source_format
    w13_layout = caps.w13_layout
    apply_router_weight_on_input = caps.apply_router_weight_on_input
    swiglu_limit = caps.swiglu_limit
    swiglu_clamp_after_silu = caps.swiglu_clamp_after_silu
    swiglu_alpha = caps.swiglu_alpha
    swiglu_beta = caps.swiglu_beta
    relu2_clamp_scale = caps.relu2_clamp_scale
    collect_activation_amax = caps.collect_activation_amax
    deterministic_output = caps.deterministic_output
    if deterministic_output is None:
        deterministic_output = _dynamic_deterministic_output_enabled(
            quant_mode=quant_mode,
            device=torch.device(device),
        )
    w4a16_scale_format = caps.w4a16_scale_format or _w4a16_scale_format_for_source(
        source_format
    )
    w4a16_weight_layout = caps.w4a16_weight_layout or _w4a16_weight_layout_for_source(
        source_format,
        hidden_size=caps.k,
        intermediate_size=caps.n,
    )
    core_token_counts = _arena_core_token_counts(
        max_tokens=max_tokens,
        num_topk=num_topk,
        core_token_counts=caps.core_token_counts,
        quant_mode=quant_mode,
        bucket_w4a16_tokens=source_format not in _TRELLIS_SOURCE_FORMATS,
    )
    launch_overrides = _resolve_uniform_trellis_launch_overrides(caps)
    _, resolved_trellis_tile, _, resolved_stages, resolved_occ = launch_overrides
    resolved_block_size_m = _resolve_trellis_route_block_size(
        caps, overrides=launch_overrides
    )
    t_counts = time.perf_counter() if _B12X_TIMING else 0.0
    selected: dict[tuple, tuple[TPMoEPlan, _TPCoreWorkspacePlan, int]] = {}
    for token_count in core_token_counts:
        plan = plan_tp_moe_execution(
            num_tokens=token_count,
            num_topk=num_topk,
            device=device,
            weight_plan=weight_plan,
            quant_mode=quant_mode,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            apply_router_weight_on_input=apply_router_weight_on_input,
            deterministic_output=deterministic_output,
            decode_config=caps.decode_config,
            reserve_sms=caps.reserve_sms,
        )
        core_plan = _plan_core_workspace(
            plan.implementation,
            plan.quant_mode,
            plan.state_E,
            plan.weight_E,
            plan.k,
            plan.n,
            plan.num_topk,
            plan.device,
            plan.dtype,
            routed_rows=plan.routed_rows,
            max_rows=plan.max_rows,
            activation=plan.activation,
            dynamic_physical_tiles=plan.dynamic_physical_tiles,
            dynamic_task_capacity=plan.dynamic_task_capacity,
            dynamic_tile_m=plan.execution.tile_m,
            dynamic_tile_n=plan.execution.tile_n,
            dynamic_route_mode=plan.decode_config.dynamic_route_mode,
            nvfp4_materialize_intermediate=plan.decode_config.nvfp4_materialize_intermediate,
            nvfp4_decode_tc=plan.decode_config.nvfp4_decode_tc,
            nvfp4_decode_tc_chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            prequantized_input=caps.prequantized_input,
            w4a8_repacked=plan.execution.weight_layout
            is PreparedWeightLayout.QMMA_REPACKED,
            source_format=source_format,
            w13_layout=w13_layout,
            w4a16_weight_layout=w4a16_weight_layout,
            w4a16_scale_format=w4a16_scale_format,
            route_num_experts=caps.route_num_experts,
            w4a16_block_size_m=resolved_block_size_m,
            w4a16_prefill_fused_sum=caps.w4a16_prefill_fused_sum,
            trellis_bits=weight_plan.trellis_bits or 3,
            trellis_tile_config=resolved_trellis_tile,
            trellis_pair_kinds=weight_plan.trellis_pair_kinds,
            trellis_tier_bits=weight_plan.trellis_tier_bits,
            trellis_codebook=_derive_trellis_codebook(
                weight_plan.source_format, weight_plan.trellis_codebook
            ),
            intermediate_hadamard=weight_plan.intermediate_hadamard,
            projection_mixed_trellis=_uses_projection_mixed_trellis(weight_plan),
            exl3_roofline=False,
            exl3_prefill_mode=caps.exl3_prefill_mode,
            w4a16_fast_math=caps.w4a16_fast_math,
            w4a16_a4_prefill_terms=(
                caps.w4a16_a4_prefill_terms if caps.w4a16_a4_prefill_enabled else None
            ),
            apply_router_weight_on_input=apply_router_weight_on_input,
            collect_activation_amax=collect_activation_amax,
            deterministic_output=plan.deterministic_output,
            raw_routes=caps.output_layout == "routes",
            swiglu_limit=plan.swiglu_limit,
            swiglu_clamp_after_silu=plan.swiglu_clamp_after_silu,
            swiglu_alpha=plan.swiglu_alpha,
            swiglu_beta=plan.swiglu_beta,
            relu2_clamp_scale=plan.relu2_clamp_scale,
        )
        required_nbytes = _core_workspace_nbytes(core_plan)
        key = _workspace_pool_key(
            plan.implementation,
            quant_mode=plan.quant_mode,
            activation=plan.activation,
            state_E=plan.state_E,
            weight_E=plan.weight_E,
            max_rows=plan.max_rows,
            k=plan.k,
            n=plan.n,
            num_topk=plan.num_topk,
            device=plan.device,
            dtype=plan.dtype,
            source_format=plan.spec.source_format,
            trellis_bits=plan.trellis_bits,
            trellis_codebook=plan.trellis_codebook,
            trellis_tile_config=core_plan.trellis_tile_config,
            fp32_atomic_output=_m1_fp32_atomic_eligible(
                plan.implementation,
                plan.quant_mode,
                plan.activation,
                plan.spec.source_format,
                plan.routed_rows,
                plan.num_topk,
                plan.deterministic_output,
                plan.decode_config.nvfp4_materialize_intermediate,
            ),
        )
        existing_selection = selected.get(key)
        if existing_selection is None or required_nbytes > existing_selection[2]:
            selected[key] = (plan, core_plan, required_nbytes)

    t_selected = time.perf_counter() if _B12X_TIMING else 0.0
    materialize_ms = 0.0
    prewarm_ms = 0.0
    for key, (plan, core_plan, required_nbytes) in selected.items():
        existing = pool.workspaces.get(key)
        if existing is not None and _core_arena_satisfies(
            pool.core_arenas.get(key), core_plan
        ):
            with suppress(TypeError, ValueError):
                _validate_workspace(
                    existing,
                    plan=plan,
                    prequantized_input=caps.prequantized_input,
                )
                if isinstance(existing, TPW4A16Workspace) and (
                    not set(core_token_counts).issubset(existing.planned_token_counts)
                    or existing.intermediate_hadamard != core_plan.intermediate_hadamard
                    or existing.planned_apply_router_weight_on_input
                    != bool(apply_router_weight_on_input)
                    or existing.planned_swiglu_limit != plan.swiglu_limit
                    or existing.planned_swiglu_alpha != plan.swiglu_alpha
                    or existing.planned_swiglu_beta != plan.swiglu_beta
                    or getattr(existing, "planned_relu2_clamp_scale", None)
                    != plan.relu2_clamp_scale
                    or _normalize_w4a16_scale_format(
                        getattr(existing, "planned_scale_format", "e4m3_k16")
                    )
                    != w4a16_scale_format
                    or bool(getattr(existing, "planned_collect_activation_amax", False))
                    != collect_activation_amax
                    or bool(
                        getattr(
                            existing,
                            "planned_prefill_fused_sum_fp32",
                            False,
                        )
                    )
                    != core_plan.prefill_fused_sum_fp32
                    or existing.route_block_size_m != core_plan.route_block_size_m
                    or existing.planned_pipeline_stages != resolved_stages
                    or existing.planned_small_m_occupancy != resolved_occ
                    or (
                        core_plan.planned_sms is not None
                        and (
                            getattr(existing, "planned_sms", None) is None
                            or existing.planned_sms < core_plan.planned_sms
                        )
                    )
                ):
                    pass
                else:
                    continue

        if pool.shared_arena is None:
            arena = _allocate_core_arena(core_plan)
        else:
            if pool.shared_arena.device != plan.device:
                raise ValueError(
                    f"MoE pool arena device {pool.shared_arena.device} does not match plan device {plan.device}"
                )
            arena = _materialize_core_arena(
                core_plan,
                pool.shared_arena,
                offset_bytes=pool.core_arena_offset_bytes,
                capacity_nbytes=pool.core_arena_nbytes,
            )
            _emit_core_workspace_stats(
                core_plan,
                storage="shared",
                required_nbytes=required_nbytes,
                capacity_nbytes=pool.core_arena_nbytes,
            )
        pool.core_arenas[key] = arena

        if quant_mode == "w4a16":
            a1_init = None
            a2_init = None
        else:
            a1_init = torch.ones((), dtype=torch.float32, device=plan.device)
            a2_init = torch.ones((), dtype=torch.float32, device=plan.device)
        t_materialize0 = time.perf_counter() if _B12X_TIMING else 0.0
        materialized = _materialize_workspace_from_core_arena(
            core_plan,
            arena,
            a1_gscale=a1_init,
            a2_gscale=a2_init,
            input_scales_static=True,
            volatile_launch_state=bool(pool.shared_arena is not None),
        )
        if _B12X_TIMING:
            materialize_ms += (time.perf_counter() - t_materialize0) * 1000.0
        if quant_mode == "w4a16":
            if not isinstance(materialized, TPW4A16Workspace):
                raise TypeError(
                    "expected W4A16 arena materialization to create TPW4A16Workspace"
                )
            materialized.planned_token_counts = frozenset(core_token_counts)
            materialized.planned_apply_router_weight_on_input = bool(
                apply_router_weight_on_input
            )
            materialized.planned_swiglu_limit = plan.swiglu_limit
            materialized.planned_swiglu_alpha = plan.swiglu_alpha
            materialized.planned_swiglu_beta = plan.swiglu_beta
            materialized.planned_relu2_clamp_scale = plan.relu2_clamp_scale
            materialized.planned_collect_activation_amax = collect_activation_amax
            materialized.planned_prefill_fused_sum_fp32 = (
                core_plan.prefill_fused_sum_fp32
            )
            materialized.planned_pipeline_stages = resolved_stages
            materialized.planned_small_m_occupancy = resolved_occ
            t_prewarm0 = time.perf_counter() if _B12X_TIMING else 0.0
            _prewarm_w4a16_planned_launches(
                materialized,
                token_counts=core_token_counts,
                apply_router_weight_on_input=bool(apply_router_weight_on_input),
                swiglu_limit=materialized.planned_swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=materialized.planned_swiglu_alpha,
                swiglu_beta=materialized.planned_swiglu_beta,
                relu2_clamp_scale=materialized.planned_relu2_clamp_scale,
                scale_format=w4a16_scale_format,
                weight_layout=w4a16_weight_layout,
                w13_layout=w13_layout,
                collect_activation_amax=collect_activation_amax,
                prefill_fused_sum=core_plan.prefill_fused_sum_fp32,
                pipeline_stages=resolved_stages,
                small_m_occupancy=resolved_occ,
                reserve_sms=caps.reserve_sms,
            )
            if _B12X_TIMING:
                prewarm_ms += (time.perf_counter() - t_prewarm0) * 1000.0
        pool.workspaces[key] = materialized
    if _B12X_TIMING:
        t_done = time.perf_counter()
        total_ms = (t_done - t0) * 1000.0
        if total_ms >= _B12X_TIMING_THRESHOLD_MS:
            logger.warning(
                "b12x_tp_moe_materialize timing max_tokens=%d counts=%s "
                "selected=%d quant=%s counts=%.3fms select=%.3fms "
                "materialize=%.3fms prewarm=%.3fms total=%.3fms",
                max_tokens,
                core_token_counts,
                len(selected),
                quant_mode,
                (t_counts - t0) * 1000.0,
                (t_selected - t_counts) * 1000.0,
                materialize_ms,
                prewarm_ms,
                total_ms,
            )


def allocate_tp_moe_workspace_pool(
    *,
    shared_arena: torch.Tensor | None = None,
    route_workspace_nbytes: int = 0,
    core_workspace_nbytes: int = 0,
    frozen: bool = False,
) -> TPMoEWorkspacePool:
    """Allocate an explicit caller-owned workspace pool for one execution lane."""
    pool = TPMoEWorkspacePool()
    if shared_arena is not None:
        pool.bind_shared_arena(
            shared_arena,
            route_workspace_nbytes=route_workspace_nbytes,
            core_workspace_nbytes=core_workspace_nbytes,
            frozen=frozen,
        )
    return pool


def build_tp_moe_fp4_binding(
    *,
    scratch: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool,
    a: torch.Tensor,
    experts: B12XFP4ExpertWeights,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool = False,
    output: torch.Tensor | None = None,
    input_scales_static: bool = False,
    fast_math: bool | None = None,
    quant_mode: str | None = None,
    decode_config: MoeDecodeConfig,
    unit_scale_contract: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    activation_amax: torch.Tensor | None = None,
    layer_idx: int | None = None,
    route_expert_map: torch.Tensor | None = None,
    output_expert_map: torch.Tensor | None = None,
    precomputed_cta_counts: bool = False,
) -> TPMoEFP4Binding:
    workspace = scratch
    if not isinstance(experts, B12XFP4ExpertWeights):
        raise TypeError("experts must come from prepare_b12x_fp4_moe_weights")
    if not isinstance(
        workspace, (TPMoEWorkspace, TPW4A16Workspace, TPMoEWorkspacePool)
    ):
        raise TypeError("scratch must be a TP MoE scratch object")
    if a.ndim != 2:
        raise ValueError(
            f"expected input activations with rank 2, got {tuple(a.shape)}"
        )
    if topk_weights.ndim != 2 or topk_ids.ndim != 2:
        raise ValueError("topk_weights and topk_ids must be rank-2 tensors")
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "topk_weights and topk_ids shape mismatch: "
            f"{tuple(topk_weights.shape)} vs {tuple(topk_ids.shape)}"
        )
    if topk_ids.shape[0] != a.shape[0]:
        raise ValueError(
            f"routing batch mismatch: expected {a.shape[0]}, got {topk_ids.shape[0]}"
        )
    source_format = experts.source_format
    workspace_quant_mode = getattr(workspace, "quant_mode", None)
    quant_mode = _select_prepared_quant_mode(
        experts,
        quant_mode if quant_mode is not None else workspace_quant_mode,
    )
    _validate_fp4_source_format_for_quant_mode(
        source_format=source_format,
        quant_mode=quant_mode,
    )
    collect_activation_amax = activation_amax is not None
    unit_scale_contract = bool(unit_scale_contract and quant_mode == "w4a16")
    activation = experts.activation
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation,
        relu2_clamp_scale,
    )
    w13_layout = experts.w13_layout
    m, k = map(int, a.shape)
    prepared_payload = _prepared_payload_for_runtime(
        experts,
        quant_mode=quant_mode,
        source_format=source_format,
        activation=activation,
        w13_layout=w13_layout,
        dtype=a.dtype,
        hidden_size=k,
    )
    num_topk = int(topk_ids.shape[1])
    requested_deterministic_output = _dynamic_deterministic_output_enabled(
        quant_mode=quant_mode,
        device=a.device,
    )
    plan = plan_tp_moe_execution(
        num_tokens=m,
        num_topk=num_topk,
        device=a.device,
        weight_plan=experts.plan,
        quant_mode=quant_mode,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        apply_router_weight_on_input=apply_router_weight_on_input,
        deterministic_output=requested_deterministic_output,
        decode_config=decode_config,
    )
    deterministic_output = plan.deterministic_output
    if isinstance(workspace, TPMoEWorkspacePool):
        weight_layout = "packed"
        scale_format = "e4m3_k16"
        if quant_mode == "w4a16":
            if prepared_payload is not None:
                weight_layout = getattr(prepared_payload, "weight_layout", "packed")
                scale_format = _normalize_w4a16_scale_format(
                    getattr(
                        prepared_payload,
                        "scale_format",
                        _w4a16_scale_format_for_source(source_format),
                    )
                )
            else:
                weight_layout = _w4a16_weight_layout_for_source(
                    source_format,
                    hidden_size=plan.k,
                    intermediate_size=plan.n,
                )
                scale_format = _w4a16_scale_format_for_source(source_format)
        workspace = _resolve_workspace(
            workspace,
            plan=plan,
            a1_gscale=experts.a1_gscale,
            a2_gscale=experts.a2_gscale,
            input_scales_static=input_scales_static,
            apply_router_weight_on_input=apply_router_weight_on_input,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            weight_layout=weight_layout,
            scale_format=scale_format,
            collect_activation_amax=collect_activation_amax,
        )
    elif isinstance(workspace, TPDynamicWorkspace):
        deterministic_output = requested_deterministic_output
        if deterministic_output and workspace.route_output.numel() < m * num_topk * k:
            raise ValueError(
                "dynamic workspace was planned without enough deterministic "
                "route-output capacity: "
                f"expected at least {m * num_topk * k} elements, got "
                f"{workspace.route_output.numel()}"
            )
    if (
        isinstance(workspace, TPDynamicWorkspace)
        and not workspace.raw_routes
        and workspace.route_output.dtype == torch.float32
    ):
        experts._check_m1_fp32_atomic_scales()
    common_kwargs = dict(
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        apply_router_weight_on_input=bool(apply_router_weight_on_input),
        output=output,
        input_scales_static=bool(input_scales_static),
        fast_math=fast_math,
        quant_mode=quant_mode,
        execution_plan=plan,
        deterministic_output=deterministic_output,
        unit_scale_contract=unit_scale_contract,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        activation_amax=activation_amax,
        layer_idx=layer_idx,
        route_expert_map=route_expert_map,
        output_expert_map=output_expert_map,
        precomputed_cta_counts=bool(precomputed_cta_counts),
    )
    if isinstance(workspace, TPW4A16Workspace):
        if quant_mode != "w4a16":
            raise ValueError(
                f"TPW4A16Workspace cannot bind non-W4A16 quant_mode {quant_mode!r}"
            )
        weight_layout = "packed"
        scale_format = "e4m3_k16"
        if prepared_payload is not None:
            weight_layout = getattr(
                prepared_payload,
                "weight_layout",
                "packed",
            )
            scale_format = _normalize_w4a16_scale_format(
                getattr(
                    prepared_payload,
                    "scale_format",
                    _w4a16_scale_format_for_source(source_format),
                )
            )
        elif quant_mode == "w4a16":
            weight_layout = _w4a16_weight_layout_for_source(
                source_format,
                hidden_size=plan.k,
                intermediate_size=plan.n,
            )
            scale_format = _w4a16_scale_format_for_source(source_format)
        if workspace.full_rotation:
            if workspace.full_rotation_output is None:
                raise RuntimeError("Trellis workspace is missing its FP32 output")
            if output is None:
                common_kwargs["output"] = workspace.full_rotation_output[:m]
            else:
                if (
                    output.dtype != torch.float32
                    or output.device != a.device
                    or output.ndim != 2
                    or tuple(output.shape)
                    not in {
                        (m, k),
                        tuple(workspace.full_rotation_output.shape),
                    }
                    or not output.is_contiguous()
                ):
                    raise ValueError(
                        "full-rotation Trellis output must be a contiguous FP32 "
                        "live or capacity buffer on the input device"
                    )
                common_kwargs["output"] = output[:m]
            if topk_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("full-rotation Trellis topk_ids must be int32 or int64")
            for name, expert_map in (
                ("route_expert_map", route_expert_map),
                ("output_expert_map", output_expert_map),
            ):
                if expert_map is None:
                    continue
                if (
                    expert_map.dtype != torch.int32
                    or expert_map.device != a.device
                    or tuple(expert_map.shape) != (workspace.route_E,)
                    or not expert_map.is_contiguous()
                ):
                    raise ValueError(
                        f"{name} must be contiguous int32[{workspace.route_E}] "
                        f"on {a.device}"
                    )
        route_mode = plan.decode_config.w4a16_route_mode
        if route_mode is None:
            raise RuntimeError("W4A16 MoE configuration is missing its route mode")
        fused_launch, topk_sum_launch = _w4a16_preplanned_launches(
            workspace,
            token_count=m,
            weight_layout=weight_layout,
            scale_format=scale_format,
            collect_activation_amax=collect_activation_amax,
            route_ids_dtype=topk_ids.dtype,
            use_route_expert_map=route_expert_map is not None,
            use_output_expert_map=output_expert_map is not None,
            route_mode=route_mode,
        )
        return TPMoEFP4Binding(
            **common_kwargs,
            implementation=workspace.implementation,
            state_E=workspace.state_E,
            weight_E=workspace.weight_E,
            max_rows=workspace.max_rows,
            k=workspace.k,
            n=workspace.n,
            num_topk=workspace.num_topk,
            device=workspace.device,
            dtype=workspace.dtype,
            routed_rows_capacity=workspace.routed_rows_capacity,
            intermediate_cache13=workspace.intermediate_cache13,
            intermediate_cache2=workspace.intermediate_cache2,
            prefill_sum_accum=workspace.prefill_sum_accum,
            fc1_c_tmp=workspace.fc1_c_tmp,
            fc2_c_tmp=workspace.fc2_c_tmp,
            packed_route_indices=workspace.packed_route_indices,
            block_expert_ids=workspace.block_expert_ids,
            packed_route_count=workspace.packed_route_count,
            expert_offsets=workspace.expert_offsets,
            expert_counts=workspace.expert_counts,
            rotation_a_gate=workspace.rotation_a_gate,
            rotation_a_up=workspace.rotation_a_up,
            kernel_workspace=workspace.kernel_workspace,
            route_block_size_m=workspace.route_block_size_m,
            fused_launch=fused_launch,
            topk_sum_launch=topk_sum_launch,
        )
    if isinstance(workspace, TPMicroWorkspace):
        return TPMoEFP4Binding(
            **common_kwargs,
            implementation=workspace.implementation,
            state_E=workspace.state_E,
            weight_E=workspace.weight_E,
            max_rows=workspace.max_rows,
            k=workspace.k,
            n=workspace.n,
            num_topk=workspace.num_topk,
            device=workspace.device,
            dtype=workspace.dtype,
            row_counts=workspace.row_counts,
            token_map=workspace.token_map,
            token_weights=workspace.token_weights,
            packed_input=workspace.packed_input,
            packed_input_scale=workspace.packed_input_scale,
            barrier_count=workspace.barrier_count,
            barrier_epoch=workspace.barrier_epoch,
            packed_a_view=workspace.packed_a_view,
            sfa_ptr=workspace.sfa_ptr,
            packed_a_flat=workspace.packed_a_flat,
            scale_flat=workspace.scale_flat,
            packed_a_storage_ptr=workspace.packed_a_storage_ptr,
            routed_rows_capacity=workspace.routed_rows_capacity,
            active_expert_count=workspace.active_expert_count,
            weight_expert_ids=workspace.weight_expert_ids,
            global_to_local_expert=workspace.global_to_local_expert,
            compact_topk_ids=workspace.compact_topk_ids,
            micro_intermediate=workspace.micro_intermediate,
        )
    if isinstance(workspace, TPDynamicWorkspace):
        return TPMoEFP4Binding(
            **common_kwargs,
            implementation=workspace.implementation,
            state_E=workspace.state_E,
            weight_E=workspace.weight_E,
            max_rows=workspace.max_rows,
            k=workspace.k,
            n=workspace.n,
            num_topk=workspace.num_topk,
            device=workspace.device,
            dtype=workspace.dtype,
            row_counts=workspace.row_counts,
            token_map=workspace.token_map,
            token_weights=workspace.token_weights,
            packed_input=workspace.packed_input,
            packed_input_scale=workspace.packed_input_scale,
            barrier_count=workspace.barrier_count,
            barrier_epoch=workspace.barrier_epoch,
            packed_a_view=workspace.packed_a_view,
            sfa_ptr=workspace.sfa_ptr,
            packed_a_flat=workspace.packed_a_flat,
            scale_flat=workspace.scale_flat,
            packed_a_storage_ptr=workspace.packed_a_storage_ptr,
            routed_rows_capacity=workspace.routed_rows_capacity,
            physical_tiles_capacity=workspace.physical_tiles_capacity,
            task_capacity=workspace.task_capacity,
            route_output=workspace.route_output,
            materialized_intermediate=workspace.materialized_intermediate,
            expert_write_rows=workspace.expert_write_rows,
            expert_tile_base=workspace.expert_tile_base,
            input_gs=workspace.input_gs,
            down_input_scale=workspace.down_input_scale,
            pair_head=workspace.pair_head,
            producers_done_count=workspace.producers_done_count,
            all_work_published=workspace.all_work_published,
            task_head=workspace.task_head,
            task_tail=workspace.task_tail,
            task_ready=workspace.task_ready,
            task_expert=workspace.task_expert,
            task_m_tile=workspace.task_m_tile,
            task_slice_begin=workspace.task_slice_begin,
            task_slice_count=workspace.task_slice_count,
            task_valid_rows=workspace.task_valid_rows,
            tile_write_count=workspace.tile_write_count,
        )
    if not isinstance(workspace, TPMoEWorkspace):
        raise TypeError("expected a materialized TP MoE workspace")
    return TPMoEFP4Binding(
        **common_kwargs,
        implementation=workspace.implementation,
        state_E=workspace.state_E,
        weight_E=workspace.weight_E,
        max_rows=workspace.max_rows,
        k=workspace.k,
        n=workspace.n,
        num_topk=workspace.num_topk,
        device=workspace.device,
        dtype=workspace.dtype,
        row_counts=workspace.row_counts,
        token_map=workspace.token_map,
        token_weights=workspace.token_weights,
        packed_input=workspace.packed_input,
        packed_input_scale=workspace.packed_input_scale,
        barrier_count=workspace.barrier_count,
        barrier_epoch=workspace.barrier_epoch,
        packed_a_view=workspace.packed_a_view,
        sfa_ptr=workspace.sfa_ptr,
        packed_a_flat=workspace.packed_a_flat,
        scale_flat=workspace.scale_flat,
        packed_a_storage_ptr=workspace.packed_a_storage_ptr,
    )


def build_tp_moe_route_binding(
    *,
    scratch: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool | None = None,
    hidden_states: torch.Tensor,
    top_k: int,
    gate_weight: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    router_logits: torch.Tensor | None = None,
    renormalize: bool = True,
    score_func: str = "softmax",
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> TPMoERouteBinding:
    """Bind prepared routing; score controls match :func:`route_topk`."""
    if scratch is not None and not isinstance(
        scratch,
        (TPMoEWorkspace, TPW4A16Workspace, TPMoEWorkspacePool),
    ):
        raise TypeError("scratch must be a TP MoE scratch object or None")
    if hidden_states.ndim != 2:
        raise ValueError(
            f"expected hidden_states with rank 2, got shape {tuple(hidden_states.shape)}"
        )
    if int(top_k) <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if router_logits is not None and gate_weight is not None:
        raise ValueError("pass either router_logits or gate_weight, not both")
    if router_logits is None and gate_weight is None:
        raise ValueError("expected router_logits or gate_weight")
    return TPMoERouteBinding(
        hidden_states=hidden_states,
        top_k=int(top_k),
        scratch=scratch,
        gate_weight=gate_weight,
        gate_bias=gate_bias,
        router_logits=router_logits,
        renormalize=bool(renormalize),
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        routed_scaling_factor=float(routed_scaling_factor),
    )


def build_tp_moe_sparse_fp4_binding(
    *,
    scratch: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool,
    hidden_states: torch.Tensor,
    experts: B12XFP4ExpertWeights,
    routing: B12XTopKRouting | None = None,
    top_k: int | None = None,
    gate_weight: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    router_logits: torch.Tensor | None = None,
    renormalize_topk: bool = True,
    score_func: str = "softmax",
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    output: torch.Tensor | None = None,
    return_routing: bool = False,
    input_scales_static: bool = False,
    fast_math: bool | None = None,
    quant_mode: str | None = None,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    activation_amax: torch.Tensor | None = None,
    layer_idx: int | None = None,
    decode_config: MoeDecodeConfig | None = None,
) -> TPMoESparseFP4Binding:
    if not isinstance(scratch, (TPMoEWorkspace, TPW4A16Workspace, TPMoEWorkspacePool)):
        raise TypeError("scratch must be a TP MoE scratch object")
    if hidden_states.ndim != 2:
        raise ValueError(
            "expected hidden_states with rank 2, got shape "
            f"{tuple(hidden_states.shape)}"
        )
    if not isinstance(experts, B12XFP4ExpertWeights):
        raise TypeError("experts must be a B12XFP4ExpertWeights")
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        experts.activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        experts.activation,
        relu2_clamp_scale,
    )
    _select_prepared_quant_mode(experts, quant_mode)
    if routing is not None:
        if (
            top_k is not None
            or gate_weight is not None
            or gate_bias is not None
            or router_logits is not None
            or score_func != "softmax"
            or correction_bias is not None
            or image_correction_bias is not None
            or image_mask is not None
            or num_valid_tokens is not None
        ):
            raise ValueError(
                "routing is mutually exclusive with gate, top-k, and score-selection arguments"
            )
    elif top_k is None:
        raise ValueError("top_k is required when routing is not provided")
    return TPMoESparseFP4Binding(
        hidden_states=hidden_states,
        experts=experts,
        scratch=scratch,
        routing=routing,
        top_k=None if top_k is None else int(top_k),
        gate_weight=gate_weight,
        gate_bias=gate_bias,
        router_logits=router_logits,
        renormalize_topk=bool(renormalize_topk),
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        routed_scaling_factor=float(routed_scaling_factor),
        output=output,
        return_routing=bool(return_routing),
        input_scales_static=bool(input_scales_static),
        fast_math=fast_math,
        quant_mode=quant_mode,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        activation_amax=activation_amax,
        layer_idx=layer_idx,
        decode_config=decode_config,
    )


def _get_kernel_cache(impl: str) -> Dict[Tuple, Tuple]:
    if impl == "micro":
        return _MICRO_KERNEL_CACHE
    if impl == "dynamic":
        return _DYNAMIC_KERNEL_CACHE
    raise ValueError(f"unsupported implementation {impl!r}")


def _apply_dynamic_reserve_sms(
    effective_mac: int,
    *,
    num_sm: int,
    blocks_per_sm: int,
    reserve_sms: int,
) -> int:
    """Cap resident CTA count ``effective_mac`` to leave ``reserve_sms`` SMs free.

    ``effective_mac`` is measured in resident CTAs (``num_sm * blocks_per_sm``
    at full occupancy), whereas ``reserve_sms`` is measured in SMs.
    """
    blocks_per_sm = max(1, int(blocks_per_sm))
    eff_sms = effective_cooperative_sms(None, reserve_sms, available_sms=int(num_sm))
    if reserve_sms == 0:
        return int(effective_mac)
    available_ctas = eff_sms * blocks_per_sm
    return max(1, min(int(effective_mac), available_ctas))


def _resolve_dynamic_launch_cluster_args(
    unreserved_mac: int,
    effective_mac: int,
    *,
    w4a8_repacked: bool,
    w4a8_n64_repacked: bool,
    tile_m: int,
    trellis_codebook: str = LUT_E4M3,
    w4a8_packed_m32: bool = False,
    reserve_sms: int = 0,
) -> tuple[int, int]:
    """Resolve ``(launch_mac, launch_reserve_sms)`` passed to ``compiled(...)``.

    Passing the un-reserved cluster budget alongside the applied SM reserve
    lets ``MoEDynamicKernelBackend.__call__`` honor ``reserve_sms`` once on
    cooperative-frontend, Phase-1, and Phase-2 launches without
    double-subtracting the cooperative ``-8`` fallback. Post-join solo Phase-2
    launches pass ``reserve_sms=0`` explicitly so they run at full
    ``unreserved_mac`` width while sequential ``split_dynamic_csf`` splits
    preserve the caller's ``reserve_sms``.

    When ``reserve_sms > 0`` was explicitly requested (or host reservation was
    already applied) and ``unreserved_mac`` was clamped or ``cluster_delta`` is
    not an exact multiple of ``ctas_per_sm``, returns ``(effective_mac, -1)`` so
    the kernel uses ``effective_mac`` directly without falling into the
    cooperative ``-8`` double-subtraction branch.
    """
    from b12x.moe._shared.kernels.dynamic.kernel import _dynamic_reserve_ctas_per_sm

    ctas_per_sm = _dynamic_reserve_ctas_per_sm(
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        tile_m=tile_m,
        trellis_codebook=trellis_codebook,
        w4a8_packed_m32=w4a8_packed_m32,
    )
    cluster_delta = int(unreserved_mac) - int(effective_mac)
    if cluster_delta > 0 and cluster_delta % ctas_per_sm == 0:
        return int(unreserved_mac), cluster_delta // ctas_per_sm
    if int(reserve_sms) > 0 or cluster_delta > 0:
        return int(effective_mac), -1
    return int(effective_mac), 0


def _w4a8_packed_m32_enabled(
    *,
    quant_mode: str,
    w4a8_repacked: bool,
    w4a8_n64_repacked: bool,
    trellis_bits: int,
    materialize_intermediate: bool,
    tile_m: int,
    tile_n: int = 128,
    activation: str,
    packed_m32: bool,
) -> bool:
    """Return True when the compact packed-M32 split-materialized W4A8 path is active."""
    return bool(
        _is_w4a8_quant_mode(quant_mode)
        and w4a8_repacked
        and not w4a8_n64_repacked
        and int(trellis_bits) == 0
        and materialize_intermediate
        and int(tile_m) == 32
        and int(tile_n) == 128
        and normalize_moe_activation(activation) in ("silu", SITU, CLAMPED_RELU2)
        and packed_m32
    )


def _smem_prequant_route_pdl_ld_enabled(
    *,
    quant_mode: str,
    w4a8_repacked: bool,
    w4a8_n64_repacked: bool,
    trellis_bits: int,
    materialize_intermediate: bool,
    tile_m: int,
    tile_n: int = 128,
    activation: str,
    packed_m32: bool,
    split_phase_pdl: bool,
    device: torch.device | int | None,
) -> bool:
    """Return True when SMEM prequant scatter should emit PDL ``launch_dependents``.

    Shared by preparation precompilation and runtime dispatch so frozen kernel
    resolution always agrees on the ``emit_pdl_launch_dependents`` compile key.
    """
    from b12x.moe._shared.kernels.w4a8_phase1 import w4a8_pdl_enabled

    w4a8_packed_m32 = _w4a8_packed_m32_enabled(
        quant_mode=quant_mode,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        trellis_bits=trellis_bits,
        materialize_intermediate=materialize_intermediate,
        tile_m=tile_m,
        tile_n=tile_n,
        activation=activation,
        packed_m32=packed_m32,
    )
    return bool(
        _is_w4a8_quant_mode(quant_mode)
        and w4a8_repacked
        and int(trellis_bits) == 0
        and materialize_intermediate
        and (int(tile_m) == 128 or w4a8_packed_m32)
        and normalize_moe_activation(activation) in ("silu", SITU, CLAMPED_RELU2)
        and split_phase_pdl
        and w4a8_pdl_enabled(device)
    )


def _get_impl_mac(
    impl: str,
    *,
    routed_rows: int | None = None,
    device: torch.device | None = None,
    stream: object | None = None,
) -> int:
    if device is None or (device.type == "cuda" and device.index is None):
        device = torch.device("cuda", torch.cuda.current_device())
    sm_count = get_active_sm_count(device, stream=stream)
    key = (device.index, impl, sm_count)
    mac = _MAC_CACHE.get(key)
    if mac is None:
        override_name = f"B12X_{impl.upper()}_MAX_ACTIVE_CLUSTERS"
        if impl.startswith("dynamic"):
            mac_override = _first_env(
                override_name,
                "B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS",
                "B12X_LEVEL10_MAX_ACTIVE_CLUSTERS",
            )
        else:
            mac_override = _first_env(override_name)
        # One CTA per cluster: the launch stream's active SM count is the limit.
        mac = sm_count
        if mac_override is not None:
            mac = max(1, min(int(mac_override), sm_count))
        _MAC_CACHE[key] = mac
    return mac


def _select_micro_mma_tiler_mn(
    max_rows: int,
    n: int,
    *,
    resident_clusters: int | None = None,
) -> tuple[int, int]:
    if os.environ.get("B12X_MOE_TILE_MN"):
        return tuple(int(x) for x in os.environ["B12X_MOE_TILE_MN"].split("x"))
    sm_count = get_active_sm_count(torch.device("cuda"))
    coarse_tile = (128, 128)
    if max_rows <= 32 and n <= 256:
        return (64, 128)
    if resident_clusters is not None and resident_clusters < sm_count:
        return coarse_tile
    coarse_tiles = ((max_rows + coarse_tile[0] - 1) // coarse_tile[0]) * (
        (n + coarse_tile[1] - 1) // coarse_tile[1]
    )
    # Single-token decode often lands exactly on the "half the machine" boundary.
    # Keeping the coarse 128x128 tile there leaves the M dimension badly underfilled.
    if max_rows <= 64 or (max_rows <= 128 and coarse_tiles <= max(1, sm_count // 2)):
        return (64, 128)
    return (128, 128)


def _get_micro_kernel(
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    *,
    topk_ids_dtype: torch.dtype,
    fast_math: bool,
    share_input_across_experts: bool = False,
    share_expert_scales: bool = False,
    single_token: bool = False,
    mac_override: int | None = None,
    activation: str = "silu",
    device: torch.device | None = None,
    quant_mode: str = "nvfp4",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    compile_time_phase: int = 0,
    weight_layout: str | None = None,
    nrv2_rescale_scales: bool = False,
    trellis_bits: int = 0,
    trellis_intermediate_hadamard: bool = False,
    reserve_sms: int = 0,
):
    quant_mode = _normalize_quant_mode(quant_mode)
    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)
    target_device = device if device is not None else torch.device("cuda")
    eff_sms = effective_cooperative_sms(target_device, reserve_sms)
    base_mac = (
        mac_override
        if mac_override is not None
        else _get_impl_mac("micro", device=target_device)
    )
    mac = min(int(base_mac), int(eff_sms))
    is_w4a8 = _is_w4a8_quant_mode(quant_mode)
    scale_format = _micro_scale_format_for_quant_mode(quant_mode)
    e8m0_scale_layout = _micro_e8m0_scale_layout_for_quant_mode(quant_mode)
    dynamic_down_scale = _dynamic_down_scale_enabled() and not is_w4a8

    micro_kwargs = dict(
        sf_vec_size=16,
        mma_tiler_mn=(64, 128),
        output_tile_count_n=1,
        fast_math=fast_math,
        share_input_across_experts=share_input_across_experts and not is_w4a8,
        share_expert_scales=share_expert_scales,
        single_token=single_token,
        dynamic_down_scale=dynamic_down_scale,
        a8_mx_mode=is_w4a8,
        scale_format=scale_format,
        e8m0_scale_layout=e8m0_scale_layout,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
    )
    micro_trellis = weight_layout == "trellis_t256"
    if weight_layout == "nrv2":
        micro_kwargs["weight_layout"] = "nrv2"
        if nrv2_rescale_scales:
            micro_kwargs["nrv2_rescale_scales"] = True
    if micro_trellis:
        micro_kwargs["weight_layout"] = weight_layout
        micro_kwargs["trellis_bits"] = int(
            normalize_trellis_bits(trellis_bits, allowed=(2, 3, 4))
        )
        micro_kwargs["trellis_intermediate_hadamard"] = bool(
            trellis_intermediate_hadamard
        )
    # The native NVFP4 split is currently a GLM SiLU decode specialization.
    # Keep existing activation wrappers untouched for the normal fused phase.
    if compile_time_phase:
        micro_kwargs["compile_time_phase"] = int(compile_time_phase)
    if (
        weight_layout == "nrv2"
        and quant_mode == "nvfp4"
        and activation == "relu2"
        and (m, k, num_topk) == (1, 1024, 9)
        and (weight_E, n)
        in (
            (240, 1536),
            (240, 2048),
            (240, 2304),
            (304, 2048),
            (304, 2304),
            (304, 2560),
            (368, 2048),
            (368, 2304),
            (368, 2560),
            (432, 2304),
            (432, 2560),
            (496, 2560),
        )
        and share_input_across_experts
        and single_token
        and not dynamic_down_scale
        and compile_time_phase == 0
    ):
        micro_kwargs["_native_packed_m1"] = True
    kernel = activation_spec.make_micro_kernel(**micro_kwargs)
    kernel.configure(m, k, n, num_topk, weight_E, max_active_ctas=mac, device=device)
    kernel_key = kernel.__cache_key__

    cache_key = (
        quant_mode,
        "micro_direct",
        kernel_key,
        topk_ids_dtype,
    )
    # Compile planning produces deferred programs that must never be memoized
    # or returned in place of a compiled kernel.
    reuse_compiled = (
        not planning() and os.environ.get("B12X_MICRO_REUSE_COMPILED", "1") != "0"
    )
    if reuse_compiled:
        cached = _MICRO_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return cached, kernel.grid_x

    def dummy(dt):
        return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=16)

    ids_dtype = cutlass.Int32 if topk_ids_dtype == torch.int32 else cutlass.Int64
    barrier_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )

    raise_if_kernel_resolution_frozen(
        "cute.compile", target=kernel, cache_key=cache_key
    )
    compile_kwargs = {}
    compile_options = os.environ.get("B12X_DIRECT_CUTE_OPTIONS", "")
    if compile_options:
        compile_kwargs["options"] = compile_options
    compile_m = int(kernel.m_const) if int(kernel.m_const) != 0 else 8
    compiled = b12x_compile(
        kernel,
        dummy(cutlass.BFloat16),  # x_ptr
        dummy(cutlass.Uint8),  # w1_ptr
        dummy(cutlass.Uint8),  # w1s_ptr
        dummy(cutlass.Float32),  # w1a_ptr
        dummy(cutlass.Float32),  # a1_ptr
        dummy(cutlass.Float32),  # a2_ptr
        dummy(cutlass.Uint32),  # inter_ptr
        dummy(cutlass.Uint8),  # w2_ptr
        dummy(cutlass.Uint8),  # w2s_ptr
        dummy(cutlass.Float32),  # w2a_ptr
        dummy(ids_dtype),  # tid_ptr
        dummy(cutlass.Float32),  # tw_ptr
        dummy(cutlass.BFloat16),  # out_ptr
        barrier_fake,  # barrier_count
        barrier_fake,  # barrier_epoch
        Int32(weight_E),  # route_expert_limit
        Int32(compile_m),  # m_val
        Int32(1),  # grid_x
        current_cuda_stream(),  # stream
        *(
            (
                dummy(cutlass.Uint8),  # trellis_lut_ptr
                dummy(cutlass.Float16),  # trellis_rot_ptr
            )
            if micro_trellis
            else (
                dummy(cutlass.Float32),  # w1_prefill_global_ptr
                dummy(cutlass.Float32),  # w2_prefill_global_ptr
            )
            if nrv2_rescale_scales
            else ()
        ),
        compile_spec=KernelCompileSpec.from_key(
            "integration.tp_moe.micro_direct",
            1,
            cache_key,
        ),
        **compile_kwargs,
    )
    with suppress(Exception):
        setattr(
            compiled,
            _DIRECT_MICRO_SHAPE_ATTR,
            cache_key,
        )
    attach_micro_cooperative_meta(compiled, kernel)

    if reuse_compiled:
        _MICRO_KERNEL_CACHE[cache_key] = compiled
    return compiled, kernel.grid_x


def _direct_micro_shape_accepts_block_dim(compiled, block_dim: int) -> bool:
    return True


def _compiled_direct_micro_accepts_block_dim(compiled, block_dim: int) -> bool:
    """Return whether the compiled direct micro kernel can launch `block_dim` threads."""
    cache_key = (
        id(compiled),
        int(block_dim),
        getattr(compiled, _DIRECT_MICRO_SHAPE_ATTR, None),
    )
    cached = _MICRO_DIRECT_LAUNCH_CAP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not _direct_micro_shape_accepts_block_dim(compiled, block_dim):
        _MICRO_DIRECT_LAUNCH_CAP_CACHE[cache_key] = False
        return False

    accepted = False
    try:
        from cuda.bindings import driver, runtime

        executor = compiled.to(None)
        kernel_info = getattr(compiled, "kernel_info", None) or {}
        kernel_name = next(iter(kernel_info.keys()), None)
        if kernel_name is None and hasattr(compiled, "_get_name"):
            kernel_name = compiled._get_name()
        if isinstance(kernel_name, str):
            kernel_name = kernel_name.encode()
        if kernel_name is None:
            raise RuntimeError("compiled micro kernel did not expose a kernel name")

        jit_module = getattr(executor, "jit_module", None)
        cuda_library = getattr(jit_module, "cuda_library", None)
        if isinstance(cuda_library, (list, tuple)):
            cuda_library = cuda_library[0] if cuda_library else None
        if cuda_library is None:
            cuda_library = getattr(executor, "kernel", None)
        if cuda_library is None:
            raise RuntimeError("compiled micro kernel did not expose a CUDA library")

        err, kernel = runtime.cudaLibraryGetKernel(cuda_library, kernel_name)
        if err != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaLibraryGetKernel failed with {err}")
        cu_kernel = driver.CUkernel(int(kernel))
        err, max_threads = driver.cuKernelGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            cu_kernel,
            0,
        )
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuKernelGetAttribute failed with {err}")
        accepted = int(max_threads) >= int(block_dim)
    except Exception:
        accepted = False

    _MICRO_DIRECT_LAUNCH_CAP_CACHE[cache_key] = accepted
    return accepted


class _DynamicMoELaunch:
    """Thin wrapper that makes num_tokens and max_rows runtime Int32."""

    def __init__(self, kernel, k, n, w1_n, num_topk):
        self._kernel = kernel
        self._k = k
        self._n = n
        self._w1_n = w1_n
        self._half_k = k // 2
        self._num_topk = num_topk
        self._cols_pad_k = align_up(k // _NVFP4_BLOCK_SIZE, 4)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        packed_a_storage_ptr: cute.Pointer,
        scale_storage_ptr: cute.Pointer,
        intermediate_ptr: cute.Pointer,
        barrier_count: cute.Tensor,
        barrier_epoch: cute.Tensor,
        pair_head: cute.Tensor,
        producers_done_count: cute.Tensor,
        all_work_published: cute.Tensor,
        task_head: cute.Tensor,
        task_tail: cute.Tensor,
        task_ready_ptr: cute.Pointer,
        task_expert_ptr: cute.Pointer,
        task_m_tile_ptr: cute.Pointer,
        task_slice_begin_ptr: cute.Pointer,
        task_slice_count_ptr: cute.Pointer,
        task_valid_rows_ptr: cute.Pointer,
        tile_write_count_ptr: cute.Pointer,
        b_w13: cute.Tensor,
        sfb_w13_ptr: cute.Pointer,
        sfb_w13_gate_ptr: cute.Pointer,
        b_down: cute.Tensor,
        sfb_down_ptr: cute.Pointer,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        input_global_scale: cute.Tensor,
        alpha: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        scatter_ptr: cute.Pointer,
        token_map_ptr: cute.Pointer,
        token_weights_ptr: cute.Pointer,
        num_tokens: cutlass.Int32,
        max_rows: cutlass.Int32,
        scatter_rows: cutlass.Int32,
        rows_padded: cutlass.Int32,
        max_tasks: cutlass.Int32,
        max_phys_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        reserve_sms: cutlass.Int32,
        skip_zero_scatter: cutlass.Int32,
        a_row_stride_bytes: cutlass.Int32,
        sfa_row_stride_bytes: cutlass.Int32,
        stream: cuda.CUstream,
        w13_prefill_global: cute.Tensor | None = None,
        w2_prefill_global: cute.Tensor | None = None,
    ):
        """Assemble the kernel's tensor views from flat pointers and invoke it."""
        a_input = cute.make_tensor(
            a_ptr, layout=cute.make_layout((num_tokens, self._k), stride=(self._k, 1))
        )
        topk_ids = cute.make_tensor(
            topk_ids_ptr,
            layout=cute.make_layout((num_tokens * self._num_topk,), stride=(1,)),
        )
        topk_weights_t = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((num_tokens * self._num_topk,), stride=(1,)),
        )
        scatter_output = cute.make_tensor(
            scatter_ptr,
            layout=cute.make_layout((scatter_rows, self._k), stride=(self._k, 1)),
        )
        packed_a = cute.make_tensor(
            packed_a_ptr,
            layout=cute.make_layout(
                (rows_padded, self._k, 1), stride=(self._k, 1, rows_padded * self._k)
            ),
        )
        packed_a_storage = cute.make_tensor(
            packed_a_storage_ptr,
            layout=cute.make_layout((rows_padded * self._half_k,), stride=(1,)),
        )
        scale_storage = cute.make_tensor(
            scale_storage_ptr,
            layout=cute.make_layout((rows_padded * self._cols_pad_k,), stride=(1,)),
        )
        if cutlass.const_expr(self._kernel.nvfp4_split_materialized):
            intermediate_tiles = self._n // 128
            words_per_row = intermediate_tiles * 16
            intermediate_u32 = cute.make_tensor(
                intermediate_ptr,
                layout=cute.make_layout(
                    (
                        rows_padded * words_per_row
                        + intermediate_tiles * rows_padded * 2,
                    ),
                    stride=(1,),
                ),
            )
        else:
            intermediate_u32 = cute.make_tensor(
                intermediate_ptr, layout=cute.make_layout((1,), stride=(1,))
            )
        token_map = cute.make_tensor(
            token_map_ptr, layout=cute.make_layout((rows_padded,), stride=(1,))
        )
        token_weights_t = cute.make_tensor(
            token_weights_ptr, layout=cute.make_layout((rows_padded,), stride=(1,))
        )
        task_ready = cute.make_tensor(
            task_ready_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_expert = cute.make_tensor(
            task_expert_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_m_tile = cute.make_tensor(
            task_m_tile_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_slice_begin = cute.make_tensor(
            task_slice_begin_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_slice_count = cute.make_tensor(
            task_slice_count_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_valid_rows = cute.make_tensor(
            task_valid_rows_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        tile_write_count = cute.make_tensor(
            tile_write_count_ptr,
            layout=cute.make_layout((max_phys_tiles,), stride=(1,)),
        )
        if cutlass.const_expr(self._kernel.nrv2):
            b_w13 = cute.make_tensor(
                cute.recast_ptr(b_w13.iterator, dtype=cutlass.Float4E2M1FN),
                cute.make_layout(
                    (self._w1_n, self._k, row_counts.shape[0]),
                    stride=(self._k, 1, self._w1_n * self._k),
                ),
            )
            b_down = cute.make_tensor(
                cute.recast_ptr(b_down.iterator, dtype=cutlass.Float4E2M1FN),
                cute.make_layout(
                    (self._k, self._n, row_counts.shape[0]),
                    stride=(self._n, 1, self._k * self._n),
                ),
            )
        if cutlass.const_expr(self._kernel.separate_w13_halves):
            half_layout = cute.make_layout(
                (self._n, self._k, row_counts.shape[0]),
                stride=(self._k, 1, self._w1_n * self._k),
            )
            b_w13_up = cute.make_tensor(b_w13.iterator, half_layout)
            b_w13_bytes = cute.recast_ptr(
                b_w13.iterator.align(16),
                dtype=cutlass.Uint8,
            )
            # _half_k is the packed bytes per K row: k // 2 for FP4 codes,
            # k for the one-byte MXFP8 codes.
            gate_iterator = cute.recast_ptr(
                (b_w13_bytes + self._n * self._half_k).align(16),
                dtype=b_w13.element_type,
            )
            b_w13_gate = cute.make_tensor(
                gate_iterator,
                half_layout,
            )
        else:
            b_w13_up = b_w13
            b_w13_gate = b_w13
        self._kernel(
            a_input,
            topk_ids,
            topk_weights_t,
            packed_a,
            sfa_ptr,
            packed_a_storage,
            scale_storage,
            intermediate_u32,
            barrier_count,
            barrier_epoch,
            pair_head,
            producers_done_count,
            all_work_published,
            task_head,
            task_tail,
            task_ready,
            task_expert,
            task_m_tile,
            task_slice_begin,
            task_slice_count,
            task_valid_rows,
            tile_write_count,
            b_w13_up,
            sfb_w13_ptr,
            b_down,
            sfb_down_ptr,
            row_counts,
            expert_write_rows,
            expert_tile_base,
            input_global_scale,
            alpha,
            down_alpha,
            global_scale,
            scatter_output,
            token_map,
            token_weights_t,
            max_active_clusters=max_active_clusters,
            stream=stream,
            b_w13_gate=b_w13_gate,
            sfb_w13_gate_ptr=sfb_w13_gate_ptr,
            reserve_sms=reserve_sms,
            skip_zero_scatter=skip_zero_scatter,
            a_row_stride_bytes=a_row_stride_bytes,
            sfa_row_stride_bytes=sfa_row_stride_bytes,
            w13_prefill_global=w13_prefill_global,
            w2_prefill_global=w2_prefill_global,
        )


class _DynamicMoEByteContainerLaunch(_DynamicMoELaunch):
    """MX byte-container variant of _DynamicMoELaunch.

    Serves both ``w6a8_mx`` and ``w8a8_mx`` (same kernel-call ABI, no repack or
    residual operands).  Only the flat scratch extents differ from the FP4
    recipes: packed-A stages one E4M3 byte per element (k bytes/row instead of
    the FP4 k//2), and the activation-scale plane holds the swizzled UE8M0
    K/32 atoms (4 bytes per 128 K elements per row).  ``packed_a`` keeps the
    [rows_padded, k, 1] shape; its Float8E4M3FN element type comes from the
    caller's pointer.
    """

    def __init__(self, kernel, k, n, w1_n, num_topk):
        super().__init__(kernel, k, n, w1_n, num_topk)
        # One E4M3 byte per element (the FP4 recipes pack two per byte).
        self._half_k = k
        # Swizzled 128-row SF atoms: one UE8M0 byte per K/32 block, padded to
        # the 4-block atom column -> align_up(k // 32, 4) bytes per row
        # (the vec16 recipes use align_up(k // 16, 4)).
        self._cols_pad_k = align_up(k // 32, 4)


class _DynamicMoEW4A8Launch:
    """w4a8 variant of _DynamicMoELaunch: adds the plain UE8M0 weight-scale
    grids (and, for the NVFP4-source recipe, the E4M3 residual grids), and
    sizes the packed-A scratch for one E4M3 byte per element with plain
    per-32 activation scales."""

    def __init__(
        self, kernel, k, n, w1_n, num_topk, *, materialize_intermediate_n=True
    ):
        if getattr(kernel, "w4a8_fc2_pair", False) and int(k) % 256 != 0:
            raise ValueError(
                "paired W4A8 FC2 dynamic kernel requires hidden_size % 256 == 0, "
                f"got hidden_size={int(k)}"
            )
        self._kernel = kernel
        self._k = k
        self._n = n
        self._w1_n = w1_n
        self._num_topk = num_topk
        # The materialized phase kernels write N128-padded intermediate tiles,
        # so their scratch view is declared at the padded extent. A kernel that
        # writes exactly ``n`` columns declares ``n``.
        self._materialize_intermediate_n = bool(materialize_intermediate_n)
        self._fp16_route_reducer = None
        self._fp16_route_reducer_accum = None

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        packed_a_storage_ptr: cute.Pointer,
        scale_storage_ptr: cute.Pointer,
        intermediate_ptr: cute.Pointer,
        barrier_count: cute.Tensor,
        barrier_epoch: cute.Tensor,
        pair_head: cute.Tensor,
        producers_done_count: cute.Tensor,
        all_work_published: cute.Tensor,
        task_head: cute.Tensor,
        task_tail: cute.Tensor,
        task_ready_ptr: cute.Pointer,
        task_expert_ptr: cute.Pointer,
        task_m_tile_ptr: cute.Pointer,
        task_slice_begin_ptr: cute.Pointer,
        task_slice_count_ptr: cute.Pointer,
        task_valid_rows_ptr: cute.Pointer,
        tile_write_count_ptr: cute.Pointer,
        b_w13: cute.Tensor,
        sfb_w13_ptr: cute.Pointer,
        b_down: cute.Tensor,
        sfb_down_ptr: cute.Pointer,
        sfb_w13_mx_ptr: cute.Pointer,
        sfb_down_mx_ptr: cute.Pointer,
        w13_residual_ptr: cute.Pointer,
        down_residual_ptr: cute.Pointer,
        w13_rp_ptr: cute.Pointer,
        w13_sfb_rp_ptr: cute.Pointer,
        down_rp_ptr: cute.Pointer,
        down_sfb_rp_ptr: cute.Pointer,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        input_global_scale: cute.Tensor,
        alpha: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        scatter_ptr: cute.Pointer,
        token_map_ptr: cute.Pointer,
        token_weights_ptr: cute.Pointer,
        num_tokens: cutlass.Int32,
        max_rows: cutlass.Int32,
        scatter_rows: cutlass.Int32,
        rows_padded: cutlass.Int32,
        max_tasks: cutlass.Int32,
        max_phys_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        reserve_sms: cutlass.Int32,
        skip_zero_scatter: cutlass.Int32,
        a_row_stride_bytes: cutlass.Int32,
        sfa_row_stride_bytes: cutlass.Int32,
        stream: cuda.CUstream,
        trellis_lut_ptr: cute.Pointer | None = None,
        trellis_rot_ptr: cute.Pointer | None = None,
        expert_rate_ptr: cute.Pointer | None = None,
        w13_expert_base_ptr: cute.Pointer | None = None,
        w2_expert_base_ptr: cute.Pointer | None = None,
        final_output_ptr: cute.Pointer | None = None,
    ):
        a_input = cute.make_tensor(
            a_ptr, layout=cute.make_layout((num_tokens, self._k), stride=(self._k, 1))
        )
        topk_ids = cute.make_tensor(
            topk_ids_ptr,
            layout=cute.make_layout((num_tokens * self._num_topk,), stride=(1,)),
        )
        topk_weights_t = cute.make_tensor(
            topk_weights_ptr,
            layout=cute.make_layout((num_tokens * self._num_topk,), stride=(1,)),
        )
        scatter_cols = (
            self._k // 2
            if cutlass.const_expr(
                self._fp16_route_reducer is not None and final_output_ptr is not None
            )
            else self._k
        )
        scatter_output = cute.make_tensor(
            scatter_ptr,
            layout=cute.make_layout(
                (scatter_rows, scatter_cols), stride=(scatter_cols, 1)
            ),
        )
        # E4M3 storage is one byte per element; the fp4-typed view spans 2k
        # nibble positions so the byte footprint is k per row.
        packed_a = cute.make_tensor(
            packed_a_ptr,
            layout=cute.make_layout(
                (rows_padded, 2 * self._k, 1),
                stride=(2 * self._k, 1, rows_padded * 2 * self._k),
            ),
        )
        packed_a_storage = cute.make_tensor(
            packed_a_storage_ptr,
            layout=cute.make_layout((rows_padded * self._k,), stride=(1,)),
        )
        scale_storage = cute.make_tensor(
            scale_storage_ptr,
            layout=cute.make_layout((rows_padded * (self._k // 32),), stride=(1,)),
        )
        materialized_n = (
            align_up(self._n, 128) if self._materialize_intermediate_n else self._n
        )
        intermediate_u32 = cute.make_tensor(
            intermediate_ptr,
            layout=cute.make_layout(
                (rows_padded * (materialized_n + materialized_n // 32) // 4,),
                stride=(1,),
            ),
        )
        w13_grid_rows = self._w1_n
        down_mx_columns = self._n // 32
        down_residual_columns = self._n // 16
        if cutlass.const_expr(self._kernel.w4a8_residual):
            padded_n = align_up(self._n, _LEVEL_TILE_N)
            w13_grid_rows = 2 * padded_n if self._kernel.is_gated else padded_n
            down_mx_columns = padded_n // 32
            down_residual_columns = padded_n // 16
        sfb_w13_mx = cute.make_tensor(
            sfb_w13_mx_ptr,
            layout=cute.make_layout(
                (w13_grid_rows, self._k // 32, row_counts.shape[0]),
                stride=(
                    self._k // 32,
                    1,
                    w13_grid_rows * (self._k // 32),
                ),
            ),
        )
        sfb_down_mx = cute.make_tensor(
            sfb_down_mx_ptr,
            layout=cute.make_layout(
                (self._k, down_mx_columns, row_counts.shape[0]),
                stride=(down_mx_columns, 1, self._k * down_mx_columns),
            ),
        )
        w13_residual = cute.make_tensor(
            w13_residual_ptr,
            layout=cute.make_layout(
                (w13_grid_rows, self._k // 16, row_counts.shape[0]),
                stride=(
                    self._k // 16,
                    1,
                    w13_grid_rows * (self._k // 16),
                ),
            ),
        )
        down_residual = cute.make_tensor(
            down_residual_ptr,
            layout=cute.make_layout(
                (self._k, down_residual_columns, row_counts.shape[0]),
                stride=(
                    down_residual_columns,
                    1,
                    self._k * down_residual_columns,
                ),
            ),
        )
        num_experts = row_counts.shape[0]
        if cutlass.const_expr(getattr(self._kernel, "w4a8_trellis", False)):
            # Projection-major trellis payloads: w13 [2][E][K16][N16]
            # window blocks of 8*bits u32 (the prepared trellis layout), down
            # [E][K16(I)][N16(K)]. SFB tensors are compile-time dead
            # (identity UE8M0 word).
            _tr_bits = int(self._kernel.trellis_bits)
            _tr_w13_u32 = 2 * (self._k // 16) * ((self._w1_n // 2) // 16) * 8 * _tr_bits
            _tr_down_u32 = (self._n // 16) * (self._k // 16) * 8 * _tr_bits
            w13_rp = cute.make_tensor(
                w13_rp_ptr,
                layout=cute.make_layout((num_experts * _tr_w13_u32,), stride=(1,)),
            )
            down_rp = cute.make_tensor(
                down_rp_ptr,
                layout=cute.make_layout((num_experts * _tr_down_u32,), stride=(1,)),
            )
            # The trellis arm parks the fp16 boundary rotations in these slots
            # (the scale operands it reads are the logical ``sfb_*_mx`` planes
            # bound above), so they are compile-time dead here.
            _tr_sentinel = cute.make_layout((1,), stride=(1,))
            w13_sfb_rp = cute.make_tensor(w13_sfb_rp_ptr, layout=_tr_sentinel)
            down_sfb_rp = cute.make_tensor(down_sfb_rp_ptr, layout=_tr_sentinel)
        elif cutlass.const_expr(self._kernel.w4a8_n64_repacked):
            w13_rp = cute.make_tensor(
                w13_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * self._w1_n * self._k // 8,),
                    stride=(1,),
                ),
            )
            w13_sfb_rp = cute.make_tensor(
                w13_sfb_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * self._w1_n * (self._k // 32) // 4,),
                    stride=(1,),
                ),
            )
            down_rp = cute.make_tensor(
                down_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * self._k * self._n // 8,),
                    stride=(1,),
                ),
            )
            down_sfb_rp = cute.make_tensor(
                down_sfb_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * self._k * (self._n // 32) // 4,),
                    stride=(1,),
                ),
            )
        elif cutlass.const_expr(self._kernel.w4a8_repacked):
            w13_n_tiles = (self._w1_n + 255) // 256
            w13_rp = cute.make_tensor(
                w13_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * w13_n_tiles * (self._k // 128) * 4096,),
                    stride=(1,),
                ),
            )
            w13_sfb_rp = cute.make_tensor(
                w13_sfb_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * w13_n_tiles * (self._k // 128) * 256,),
                    stride=(1,),
                ),
            )
            down_rp = cute.make_tensor(
                down_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * (self._k // 256) * (self._n // 128) * 4096,),
                    stride=(1,),
                ),
            )
            down_sfb_rp = cute.make_tensor(
                down_sfb_rp_ptr,
                layout=cute.make_layout(
                    (num_experts * (self._k // 256) * (self._n // 128) * 256,),
                    stride=(1,),
                ),
            )
        else:
            # CUTLASS DSL 4.6 rejects zero-sized layouts.  Repacked tensors are
            # compile-time dead in this specialization, so retain ABI-stable
            # sentinel views instead of constructing e.g. w1_n // 256 == 0.
            sentinel_layout = cute.make_layout((1,), stride=(1,))
            w13_rp = cute.make_tensor(w13_rp_ptr, layout=sentinel_layout)
            w13_sfb_rp = cute.make_tensor(w13_sfb_rp_ptr, layout=sentinel_layout)
            down_rp = cute.make_tensor(down_rp_ptr, layout=sentinel_layout)
            down_sfb_rp = cute.make_tensor(down_sfb_rp_ptr, layout=sentinel_layout)
        token_map = cute.make_tensor(
            token_map_ptr, layout=cute.make_layout((rows_padded,), stride=(1,))
        )
        token_weights_t = cute.make_tensor(
            token_weights_ptr, layout=cute.make_layout((rows_padded,), stride=(1,))
        )
        task_ready = cute.make_tensor(
            task_ready_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_expert = cute.make_tensor(
            task_expert_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_m_tile = cute.make_tensor(
            task_m_tile_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_slice_begin = cute.make_tensor(
            task_slice_begin_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_slice_count = cute.make_tensor(
            task_slice_count_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        task_valid_rows = cute.make_tensor(
            task_valid_rows_ptr, layout=cute.make_layout((max_tasks,), stride=(1,))
        )
        tile_write_count = cute.make_tensor(
            tile_write_count_ptr,
            layout=cute.make_layout((max_phys_tiles,), stride=(1,)),
        )
        self._kernel(
            a_input,
            topk_ids,
            topk_weights_t,
            packed_a,
            sfa_ptr,
            packed_a_storage,
            scale_storage,
            intermediate_u32,
            barrier_count,
            barrier_epoch,
            pair_head,
            producers_done_count,
            all_work_published,
            task_head,
            task_tail,
            task_ready,
            task_expert,
            task_m_tile,
            task_slice_begin,
            task_slice_count,
            task_valid_rows,
            tile_write_count,
            b_w13,
            sfb_w13_ptr,
            b_down,
            sfb_down_ptr,
            row_counts,
            expert_write_rows,
            expert_tile_base,
            input_global_scale,
            alpha,
            down_alpha,
            global_scale,
            scatter_output,
            token_map,
            token_weights_t,
            max_active_clusters=max_active_clusters,
            stream=stream,
            sfb_w13_mx=sfb_w13_mx,
            sfb_down_mx=sfb_down_mx,
            w13_residual=w13_residual,
            down_residual=down_residual,
            w13_rp=w13_rp,
            w13_sfb_rp=w13_sfb_rp,
            down_rp=down_rp,
            down_sfb_rp=down_sfb_rp,
            reserve_sms=reserve_sms,
            skip_zero_scatter=skip_zero_scatter,
            a_row_stride_bytes=a_row_stride_bytes,
            sfa_row_stride_bytes=sfa_row_stride_bytes,
            trellis_lut=(
                cute.make_tensor(
                    trellis_lut_ptr,
                    layout=cute.make_layout((4096,), stride=(1,)),
                )
                if cutlass.const_expr(trellis_lut_ptr is not None)
                else None
            ),
            trellis_rotations=(
                cute.make_tensor(
                    trellis_rot_ptr,
                    layout=cute.make_layout(
                        (
                            row_counts.shape[0]
                            * (
                                6
                                if getattr(
                                    self._kernel, "trellis_intermediate_hadamard", False
                                )
                                else 3
                            )
                            * self._n,
                        ),
                        stride=(1,),
                    ),
                )
                if cutlass.const_expr(trellis_rot_ptr is not None)
                else None
            ),
            expert_rate=(
                cute.make_tensor(
                    expert_rate_ptr,
                    layout=cute.make_layout((num_experts,), stride=(1,)),
                )
                if cutlass.const_expr(expert_rate_ptr is not None)
                else None
            ),
            w13_expert_base=(
                cute.make_tensor(
                    w13_expert_base_ptr,
                    layout=cute.make_layout((2 * num_experts,), stride=(1,)),
                )
                if cutlass.const_expr(w13_expert_base_ptr is not None)
                else None
            ),
            w2_expert_base=(
                cute.make_tensor(
                    w2_expert_base_ptr,
                    layout=cute.make_layout((num_experts,), stride=(1,)),
                )
                if cutlass.const_expr(w2_expert_base_ptr is not None)
                else None
            ),
        )
        if cutlass.const_expr(
            self._fp16_route_reducer is not None and final_output_ptr is not None
        ):
            if (skip_zero_scatter & Int32(2)) == Int32(0):
                if cutlass.const_expr(self._fp16_route_reducer_accum is not None):
                    if (skip_zero_scatter & Int32(1)) != Int32(0):
                        self._fp16_route_reducer_accum.launch_fp16(
                            scatter_ptr,
                            topk_weights_ptr,
                            topk_ids_ptr,
                            trellis_rot_ptr,
                            final_output_ptr,
                            num_tokens,
                            Int32(self._n),
                            stream,
                        )
                    else:
                        self._fp16_route_reducer.launch_fp16(
                            scatter_ptr,
                            topk_weights_ptr,
                            topk_ids_ptr,
                            trellis_rot_ptr,
                            final_output_ptr,
                            num_tokens,
                            Int32(self._n),
                            stream,
                        )
                else:
                    self._fp16_route_reducer.launch_fp16(
                        scatter_ptr,
                        topk_weights_ptr,
                        topk_ids_ptr,
                        trellis_rot_ptr,
                        final_output_ptr,
                        num_tokens,
                        Int32(self._n),
                        stream,
                    )


def _get_dynamic_kernel(
    E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    max_rows: int,
    *,
    topk_ids_dtype: torch.dtype,
    fast_math: bool,
    mac_override: int | None = None,
    activation: str = "silu",
    quant_mode: str = "nvfp4",
    w4a8_repacked: bool = False,
    w4a8_n64_repacked: bool = False,
    nvfp4_materialize_intermediate: bool = False,
    csf_inline_scales: bool = False,
    csf_inline_phase2: bool = False,
    separate_w13_halves: bool | None = None,
    mma_warps: int | None = None,
    materialized_fc1_cta_budget: int = 2,
    nrv2: bool = False,
    nrv2_rescale_scales: bool = False,
    fp32_atomic_output: bool = False,
    direct_routing: bool = False,
    external_route_plan: bool = False,
    share_input_across_experts: bool = False,
    prequantized_input: bool = False,
    deterministic_output: bool = False,
    raw_routes: bool = False,
    split_fc1_scales: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    relu2_clamp_scale: float | None = None,
    trellis_bits: int = 0,
    trellis_intermediate_hadamard: bool = False,
    trellis_codebook: str = LUT_E4M3,
    trellis_exact_hadamard: bool = False,
    trellis_fp32_boundary: bool = False,
    trellis_pre_quantized_a: bool = False,
    planned_tile_m: int | None = None,
    planned_num_tokens: int | None = None,
    use_pdl: bool = False,
    split_phase_launch: int = 0,
    skip_zero_scatter: bool = False,
    split_phase_pdl: bool = False,
    packed_m32: bool = False,
    w4a8_p1_group_n: int = 12,
    w4a8_p2_group_n: int = 8,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    device: int | torch.device | str | None = None,
):
    """Resolve, compile, and cache the dynamic MoE kernel specialization for this
    launch geometry.
    """
    resolved_w4a8_weight_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    if type(
        materialized_fc1_cta_budget
    ) is not int or materialized_fc1_cta_budget not in (2, 3):
        raise ValueError("materialized FC1 CTA budget must be two or three")
    if type(split_phase_launch) is not int or split_phase_launch not in (0, 1, 2):
        raise ValueError("split_phase_launch must be 0, 1, or 2")
    if (
        type(w4a8_p1_group_n) is not int
        or w4a8_p1_group_n not in _DYNAMIC_W4A8_P1_GROUP_NS
    ):
        raise ValueError(
            f"w4a8_p1_group_n must be one of {_DYNAMIC_W4A8_P1_GROUP_NS}, got {w4a8_p1_group_n!r}"
        )
    if (
        type(w4a8_p2_group_n) is not int
        or w4a8_p2_group_n not in _DYNAMIC_W4A8_P2_GROUP_NS
    ):
        raise ValueError(
            f"w4a8_p2_group_n must be one of {_DYNAMIC_W4A8_P2_GROUP_NS}, got {w4a8_p2_group_n!r}"
        )
    quant_mode = _normalize_quant_mode(quant_mode)
    if (
        nvfp4_materialize_intermediate
        and activation == "relu2"
        and not (
            quant_mode == "nvfp4"
            and deterministic_output
            and not direct_routing
            and _nrv2_staged_prefill_tokens(m)
            and _nrv2_staged_prefill_geometry(E, k, n, num_topk)
            and planned_tile_m in {None, 128}
        )
    ):
        raise ValueError(
            "Staged ReLU2 requires the explicit Bolt M8..M131072/M128 scope"
        )
    if nrv2_rescale_scales and not nrv2:
        raise ValueError("NRV2 scale rescaling requires NRV2 A4 execution")
    if nrv2 and (quant_mode != "nvfp4" or activation != "relu2" or csf_inline_scales):
        raise ValueError("NRV2 A4 requires NVFP4 ReLU2 execution")
    # Both MX byte-container recipes ride the nvfp4-shaped launch ABI (no
    # repack/residual operands) and the MXFP8 activation scratch with UE8M0
    # K/32 scales (sf_vec_size 32).  w6a8_mx passes Float8E4M3FN views of the
    # 3:4-packed FP6 bytes (gmem K extent 3K/4, inline mxf8f6f4 MMA); w8a8_mx
    # passes views of the raw E4M3 bytes (gmem K extent == logical K, native
    # MmaMXF8Op).  The ctor rejects swap_ab, direct_routing,
    # materialize_intermediate and share_input_across_experts for these
    # recipes; all resolve to False below via the quant-mode predicates.
    is_w6a8 = quant_mode in _W6A8_QUANT_MODES
    is_w8a8 = quant_mode in _W8A8_QUANT_MODES
    is_byte_container = is_w6a8 or is_w8a8
    share_input_across_experts = bool(
        share_input_across_experts
        and (quant_mode == "nvfp4" or (quant_mode == "w4a8_mx" and w4a8_repacked))
    )
    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation_spec.activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation_spec.activation,
        relu2_clamp_scale,
    )
    # The MX recipes quantize per MX K/32 block (the ctor requires sf_vec_size
    # 32); the FP4 recipes keep the NVFP4 vec16 scale granularity.
    sf_vec_size = 32 if is_byte_container else 16
    mac = mac_override if mac_override is not None else _get_impl_mac("dynamic")
    is_w4a8 = _is_w4a8_quant_mode(quant_mode)
    if resolved_w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK and not (
        is_w4a8 and w4a8_repacked and int(trellis_bits) == 0
    ):
        raise ValueError(
            f"w4a8_weight_pack={resolved_w4a8_weight_pack!r} requires repacked "
            "non-trellis W4A8 execution"
        )
    # w4a8 is self-ranging; the dynamic per-tile FC2 scale does not apply.
    dynamic_down_scale = _dynamic_down_scale_enabled() and not is_w4a8
    work_source = _dynamic_work_source()
    use_pdl = bool(
        use_pdl
        and _dynamic_pdl_supported(
            external_route_plan=external_route_plan,
            quant_mode=quant_mode,
            activation=activation_spec.activation,
        )
    )
    # Tile planner (same routed_rows as the scratch plan -> consistent choice).
    mma_tiler_mn = _select_dynamic_tile_mn(
        m * num_topk,
        n,
        quant_mode,
        num_experts=E,
        activation=activation_spec.activation,
        planned_tile_m=planned_tile_m,
        separate_w13_halves=separate_w13_halves,
    )
    # A capacity plan must retain its FC1/FC2 representation when the live
    # count shrinks to one; otherwise replay asks for an unprepared kernel.
    specialization_tokens = m if planned_num_tokens is None else planned_num_tokens
    materialize_intermediate = not raw_routes and (
        _w4a8_dynamic_materialized_enabled(
            quant_mode=quant_mode,
            activation=activation_spec.activation,
            num_tokens=specialization_tokens,
            routed_rows=specialization_tokens * num_topk,
            num_experts=E,
            k=k,
            n=n,
            w4a8_repacked=w4a8_repacked,
            share_input_across_experts=share_input_across_experts,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
            trellis_codebook=trellis_codebook,
        )
        or (quant_mode == "nvfp4" and nvfp4_materialize_intermediate)
    )
    if w4a8_n64_repacked and not w4a8_repacked:
        raise ValueError("w4a8_n64_repacked requires repacked W4A8 weights")
    if w4a8_n64_repacked and n % 64 != 0:
        raise ValueError("w4a8_n64_repacked requires N divisible by 64")
    if w4a8_n64_repacked:
        materialize_intermediate = True
        share_input_across_experts = True
    # Independently aligned 32-row NVFP4 halves require immutable scales.
    # Default selection preserves the 16-mod-32 NVFP4 and MXFP8 layouts.
    if separate_w13_halves is None:
        separate_w13_halves = bool(
            activation_spec.is_gated
            and (
                (quant_mode == "nvfp4" and int(n) % 32 == 16)
                or (is_w8a8 and int(n) % _LEVEL_TILE_N != 0)
            )
        )
    # Swapped FC1 handles 32-aligned shards using combined scale storage.
    # Independently aligned half descriptors override this orientation below.
    swap_ab = bool(
        quant_mode == "nvfp4"
        and activation_spec.is_gated
        and int(n) % 128 != 0
        and int(n) % 32 == 0
    )
    _swap_env = _DYNAMIC_SWAP_AB_OVERRIDE
    if _swap_env is not None:
        swap_ab = _swap_env != "0"
    if is_w4a8 or is_byte_container:
        # None of these recipes build the swapped FC1 (their ctors reject it).
        swap_ab = False
    if separate_w13_halves:
        swap_ab = False
    dynamic_down_n = align_up(n, 32) if quant_mode == "nvfp4" and n % 32 == 16 else n
    from b12x.moe._shared.kernels.w4a8_phase1 import w4a8_pdl_enabled

    if isinstance(trellis_bits, bool):
        raise ValueError("W4A8 trellis_bits must not be a bool")
    if trellis_bits:
        trellis_bits = int(normalize_trellis_bits(trellis_bits, allowed=(2, 3, 4)))
    else:
        trellis_bits = 0
    w4a8_n64_tail = bool(w4a8_n64_repacked and int(n) % 128)
    w4a8_packed_m32 = _w4a8_packed_m32_enabled(
        quant_mode=quant_mode,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        trellis_bits=trellis_bits,
        materialize_intermediate=materialize_intermediate,
        tile_m=int(mma_tiler_mn[0]),
        tile_n=int(mma_tiler_mn[1]),
        activation=activation_spec.activation,
        packed_m32=packed_m32,
    )
    w4a8_m128_fast = bool(
        is_w4a8
        and w4a8_repacked
        and int(trellis_bits) == 0
        and materialize_intermediate
        and (int(mma_tiler_mn[0]) == 128 or w4a8_packed_m32)
        and activation_spec.activation in ("silu", SITU, CLAMPED_RELU2)
    )
    w4a8_n256_tma = bool(w4a8_m128_fast and not w4a8_n64_repacked)
    w4a8_l2_multitile = bool(w4a8_m128_fast and (w4a8_n64_repacked or w4a8_n256_tma))
    w4a8_p1_group_n_val = int(w4a8_p1_group_n) if w4a8_m128_fast else 4
    w4a8_p2_group_n_val = int(w4a8_p2_group_n) if w4a8_m128_fast else 8
    w4a8_pdl_split = bool(
        w4a8_m128_fast
        and external_route_plan
        and prequantized_input
        and not direct_routing
        and split_phase_pdl
        and w4a8_pdl_enabled(device)
    )
    w4a8_pdl = bool(
        w4a8_m128_fast
        and external_route_plan
        and prequantized_input
        and not direct_routing
        and (
            w4a8_pdl_split
            or (
                split_phase_launch == 0
                and not skip_zero_scatter
                and w4a8_pdl_enabled(device)
            )
        )
    )

    # The key is also the program's compile spec, so every element is spelled
    # canonically: values that compare equal must serialize identically.
    staged_m128 = bool(
        nrv2
        and materialize_intermediate
        and quant_mode == "nvfp4"
        and activation == "relu2"
        and deterministic_output
        and not direct_routing
        and not external_route_plan
        and _nrv2_staged_prefill_tokens(m)
        and _nrv2_staged_prefill_geometry(E, k, n, num_topk)
        and mma_tiler_mn == (128, 128)
    )
    cache_key = (
        *(("nrv2_staged_compute_m128_v1",) if staged_m128 else ()),
        str(quant_mode),
        "dynamic",
        int(E),
        int(k),
        int(n),
        int(num_topk),
        tuple(int(value) for value in mma_tiler_mn),
        topk_ids_dtype,
        bool(fast_math),
        str(activation),
        None if swiglu_limit is None else float(swiglu_limit),
        bool(swiglu_clamp_after_silu),
        None if swiglu_alpha is None else float(swiglu_alpha),
        None if swiglu_beta is None else float(swiglu_beta),
        bool(dynamic_down_scale),
        bool(share_input_across_experts),
        bool(swap_ab),
        "split_w13_v2" if separate_w13_halves else False,
        "down_stride32" if dynamic_down_n != n else False,
        bool(deterministic_output),
        bool(raw_routes),
        bool(split_fc1_scales),
        bool(fp32_atomic_output),
        str(work_source),
        bool(w4a8_repacked),
        bool(w4a8_n64_repacked),
        bool(direct_routing),
        bool(external_route_plan),
        bool(materialize_intermediate),
        mma_warps,
        int(materialized_fc1_cta_budget),
        int(trellis_bits),
        bool(trellis_intermediate_hadamard),
        str(trellis_codebook),
        bool(trellis_exact_hadamard),
        bool(trellis_fp32_boundary),
        bool(trellis_pre_quantized_a),
        *(("csf_inline_scales",) if csf_inline_scales else ()),
        *(("csf_inline_phase2",) if csf_inline_phase2 else ()),
        *(("prequantized_input",) if prequantized_input else ()),
        *(("use_pdl",) if use_pdl else ()),
        *(("w4a8_n256_tma",) if w4a8_n256_tma else ()),
        *(("w4a8_l2_multitile",) if w4a8_l2_multitile else ()),
        *(
            (("w4a8_p1_group_n", int(w4a8_p1_group_n_val)),)
            if w4a8_p1_group_n_val != 4
            else ()
        ),
        *(
            (("w4a8_p2_group_n", int(w4a8_p2_group_n_val)),)
            if w4a8_p2_group_n_val != 8
            else ()
        ),
        *(("w4a8_packed_m32",) if w4a8_packed_m32 else ()),
        *(("w4a8_pdl",) if w4a8_pdl else ()),
        *(("w4a8_pdl_split",) if w4a8_pdl_split else ()),
        *(("split_phase", int(split_phase_launch)) if split_phase_launch else ()),
        *(("skip_zero_scatter",) if skip_zero_scatter else ()),
        *(("nrv2_g128",) if nrv2 else ()),
        *(("nrv2_rescale_scales_v1",) if nrv2_rescale_scales else ()),
        *(
            (("w4a8_weight_pack", resolved_w4a8_weight_pack),)
            if (is_w4a8 and w4a8_repacked and int(trellis_bits) == 0)
            else ()
        ),
        *(
            (("relu2_clamp_scale", float(relu2_clamp_scale)),)
            if relu2_clamp_scale is not None
            else ()
        ),
    )
    reuse_compiled = _first_env(
        "B12X_DYNAMIC_REUSE_COMPILED",
        "B12X_LEVEL10_REUSE_COMPILED",
    )
    if reuse_compiled is None:
        reuse_compiled = "1"
    # Compile planning produces deferred programs that must never be memoized
    # or returned in place of a compiled kernel.
    reuse_compiled = reuse_compiled != "0" and not planning()
    if reuse_compiled:
        cached = _DYNAMIC_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return cached, mac

    if is_byte_container:
        # Both MX recipes carry one byte per operand element in Float8E4M3FN
        # views (FP6 codes for w6a8_mx, real E4M3 codes for w8a8_mx) and read
        # every block scale as UE8M0.
        weight_dtype = cutlass.Float8E4M3FN
        a_scratch_dtype = cutlass.Float8E4M3FN
        sf_dtype = cutlass.Float8E8M0FNU
    else:
        weight_dtype = cutlass.Float4E2M1FN
        a_scratch_dtype = weight_dtype
        sf_dtype = cutlass.Float8E4M3FN
    a_dtype = cutlass.BFloat16
    alpha_dtype = cutlass.Float32

    kernel_kwargs = dict(
        sf_vec_size=sf_vec_size,
        mma_tiler_mn=mma_tiler_mn,
        fast_math=fast_math,
        dynamic_down_scale=dynamic_down_scale,
    )
    if mma_warps is not None:
        kernel_kwargs["mma_warps"] = mma_warps
    if materialized_fc1_cta_budget != 2:
        kernel_kwargs["materialized_fc1_cta_budget"] = materialized_fc1_cta_budget
    if fp32_atomic_output:
        kernel_kwargs["fp32_atomic_output"] = True
    if nrv2:
        kernel_kwargs["nrv2"] = True
        if nrv2_rescale_scales:
            kernel_kwargs["nrv2_rescale_scales"] = True
    kernel_kwargs["share_input_across_experts"] = share_input_across_experts
    if prequantized_input:
        kernel_kwargs["prequantized_input"] = True
    if raw_routes or split_fc1_scales:
        kernel_kwargs["raw_routes"] = raw_routes
        kernel_kwargs["split_fc1_scales"] = split_fc1_scales
    kernel_kwargs["deterministic_output"] = bool(deterministic_output)
    kernel_kwargs["num_topk"] = int(num_topk)
    kernel_kwargs["swap_ab"] = swap_ab
    kernel_kwargs["separate_w13_halves"] = separate_w13_halves
    kernel_kwargs["work_source"] = work_source
    kernel_kwargs["materialize_intermediate"] = materialize_intermediate
    kernel_kwargs["swiglu_limit"] = swiglu_limit
    kernel_kwargs["swiglu_clamp_after_silu"] = swiglu_clamp_after_silu
    kernel_kwargs["swiglu_alpha"] = swiglu_alpha
    kernel_kwargs["swiglu_beta"] = swiglu_beta
    kernel_kwargs["relu2_clamp_scale"] = relu2_clamp_scale
    kernel_kwargs["direct_routing"] = bool(direct_routing)
    if external_route_plan:
        kernel_kwargs["external_route_plan"] = True
    if use_pdl:
        kernel_kwargs["use_pdl"] = True
    if is_w4a8 and trellis_bits:
        kernel_kwargs["quant_recipe"] = "w4a8_trellis"
        kernel_kwargs["w4a8_repacked"] = True
        kernel_kwargs["trellis_bits"] = int(trellis_bits)
        kernel_kwargs["trellis_intermediate_hadamard"] = bool(
            trellis_intermediate_hadamard
        )
        kernel_kwargs["trellis_exact_hadamard"] = bool(trellis_exact_hadamard)
        kernel_kwargs["trellis_fp32_boundary"] = bool(trellis_fp32_boundary)
        if trellis_pre_quantized_a:
            # Only pass the option when it is selected: the activation
            # wrappers enumerate their kwargs, so an explicit False would need
            # their forwarding line too.
            kernel_kwargs["trellis_pre_quantized_a"] = True
        kernel_kwargs["trellis_codebook"] = str(trellis_codebook)
    elif is_w4a8:
        kernel_kwargs["quant_recipe"] = quant_mode
        kernel_kwargs["w4a8_repacked"] = bool(w4a8_repacked)
        kernel_kwargs["w4a8_n64_repacked"] = w4a8_n64_repacked
        kernel_kwargs["w4a8_n64_tail"] = w4a8_n64_tail
        kernel_kwargs["w4a8_weight_pack"] = resolved_w4a8_weight_pack
        if activation_spec.activation in ("silu", SITU, CLAMPED_RELU2):
            kernel_kwargs["w4a8_n256_tma"] = w4a8_n256_tma
            kernel_kwargs["w4a8_l2_multitile"] = w4a8_l2_multitile
            kernel_kwargs["w4a8_p1_group_n"] = w4a8_p1_group_n_val
            kernel_kwargs["w4a8_p2_group_n"] = w4a8_p2_group_n_val
            kernel_kwargs["w4a8_pdl"] = w4a8_pdl
            kernel_kwargs["w4a8_pdl_split"] = w4a8_pdl_split
            if w4a8_packed_m32:
                kernel_kwargs["w4a8_packed_m32"] = True
    elif is_w6a8 or is_w8a8:
        # w6a8_mx keeps the ctor defaults ("e4m3" MXFP8 activations against
        # "e2m3" FP6 weights); w8a8_mx keeps mxfp6_fmt_a/b unset so the kernel
        # emits the native MmaMXF8Op instead of the inline FP6 MMA.
        kernel_kwargs["quant_recipe"] = quant_mode
    if csf_inline_scales:
        kernel_kwargs["csf_inline_scales"] = True
    if csf_inline_phase2:
        kernel_kwargs["csf_inline_phase2"] = True
    if split_phase_launch:
        kernel_kwargs["split_phase_launch"] = int(split_phase_launch)
    if skip_zero_scatter:
        kernel_kwargs["skip_zero_scatter"] = True
    kernel = activation_spec.make_dynamic_kernel(**kernel_kwargs)
    if staged_m128:
        kernel.materialized_phase1_kernel = type(kernel.materialized_phase1_kernel)(
            fast_math=fast_math,
            source_tile_m=128,
            activation="relu2",
            nrv2=True,
            nrv2_rescale_scales=nrv2_rescale_scales,
            swiglu_limit=swiglu_limit,
            _compute_tile_m=128,
        )
        kernel.materialized_phase2_kernel = type(kernel.materialized_phase2_kernel)(
            source_tile_m=128,
            deterministic_output=True,
            nrv2=True,
            nrv2_rescale_scales=nrv2_rescale_scales,
            _compute_tile_m=128,
        )
    if is_w4a8:
        launch = _DynamicMoEW4A8Launch(
            kernel,
            k=k,
            n=n,
            w1_n=activation_spec.w1_rows(n),
            num_topk=num_topk,
        )
    elif is_byte_container:
        launch = _DynamicMoEByteContainerLaunch(
            kernel,
            k=k,
            n=n,
            w1_n=activation_spec.w1_rows(n),
            num_topk=num_topk,
        )
    else:
        launch = _DynamicMoELaunch(
            kernel,
            k=k,
            n=n,
            w1_n=activation_spec.w1_rows(n),
            num_topk=num_topk,
        )

    topk_ids_cutlass_dtype = (
        cutlass.Int32 if topk_ids_dtype == torch.int32 else cutlass.Int64
    )
    topk_ids_align = 4 if topk_ids_dtype == torch.int32 else 8

    # a_input, topk_ids, topk_weights, scatter_output are pointers. Shapes
    # are constructed at runtime from num_tokens Int32.
    a_input_fake = make_ptr(
        cutlass.Float8E4M3FN if prequantized_input else a_dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    topk_ids_fake = make_ptr(
        topk_ids_cutlass_dtype,
        topk_ids_align,
        cute.AddressSpace.gmem,
        assumed_align=topk_ids_align,
    )
    topk_weights_fake = make_ptr(
        cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4
    )

    packed_a_fake = make_ptr(
        a_scratch_dtype, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    sfa_fake = make_ptr(sf_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    packed_a_storage_fake = make_ptr(
        cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    scale_storage_fake = make_ptr(
        cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    intermediate_fake = make_ptr(
        cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    barrier_count_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    barrier_epoch_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    pair_head_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    producers_done_count_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    all_work_published_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    task_head_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    task_tail_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (1,),
        assumed_align=4,
    )
    task_ready_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    task_expert_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    task_m_tile_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    task_slice_begin_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    task_slice_count_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    task_valid_rows_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    tile_write_count_fake = make_ptr(
        cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4
    )
    w1_n = activation_spec.w1_rows(n)
    dynamic_w1_n = w1_n
    if quant_mode == "w4a8_nvfp4":
        padded_n = align_up(n, _LEVEL_TILE_N)
        dynamic_w1_n = 2 * padded_n if activation_spec.is_gated else padded_n
    # The MX-FP6 weight tensors are the 3:4-packed FP6 bytes, so their gmem K
    # extent is 3K/4 one-byte elements (the kernel expands to full-K
    # byte-containers in smem).  MXFP8 weights keep gmem K extent == logical K.
    b_w13_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32 if nrv2 else weight_dtype,
        (dynamic_w1_n, k // 16 if nrv2 else 3 * k // 4 if is_w6a8 else k, E),
        stride_order=(1, 0, 2),
        assumed_align=16,
    )
    sfb_w13_fake = make_ptr(sf_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    b_down_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32 if nrv2 else weight_dtype,
        (k, n // 16 if nrv2 else 3 * n // 4 if is_w6a8 else dynamic_down_n, E),
        stride_order=(1, 0, 2),
        assumed_align=16,
    )
    sfb_down_fake = make_ptr(sf_dtype, 16, cute.AddressSpace.gmem, assumed_align=16)
    row_counts_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (E,),
        assumed_align=4,
    )
    expert_write_rows_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (E,),
        assumed_align=4,
    )
    expert_tile_base_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Int32,
        (E + 1,),
        assumed_align=4,
    )
    input_gs_fake = cute.runtime.make_fake_compact_tensor(
        alpha_dtype,
        (E,),
        assumed_align=16,
    )
    alpha_fake = cute.runtime.make_fake_compact_tensor(
        alpha_dtype,
        (2 * E if split_fc1_scales else E,),
        assumed_align=16,
    )
    down_alpha_fake = cute.runtime.make_fake_compact_tensor(
        alpha_dtype,
        (E,),
        assumed_align=16,
    )
    global_scale_fake = cute.runtime.make_fake_compact_tensor(
        alpha_dtype,
        (E,),
        assumed_align=16,
    )
    scatter_fake = make_ptr(
        cutlass.Float32 if (raw_routes or fp32_atomic_output) else a_dtype,
        4,
        cute.AddressSpace.gmem,
        assumed_align=4,
    )
    token_map_fake = make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4)
    token_weights_fake = make_ptr(
        alpha_dtype, 16, cute.AddressSpace.gmem, assumed_align=16
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=cache_key
    )
    dsl_compile_options = None
    if is_w4a8:
        # ptxas -O3's scheduler register-starves the scalar-heavy w4a8
        # mainloop (40-reg compile, accumulators spilled around every MMA);
        # -O2 allocates honestly (observed 255 regs, 320B stack).
        from cutlass.base_dsl.compiler import OptLevel

        dsl_compile_options = OptLevel(2)
    compiled = b12x_compile(
        launch,
        a_input_fake,
        topk_ids_fake,
        topk_weights_fake,
        packed_a_fake,
        sfa_fake,
        packed_a_storage_fake,
        scale_storage_fake,
        intermediate_fake,
        barrier_count_fake,
        barrier_epoch_fake,
        pair_head_fake,
        producers_done_count_fake,
        all_work_published_fake,
        task_head_fake,
        task_tail_fake,
        task_ready_fake,
        task_expert_fake,
        task_m_tile_fake,
        task_slice_begin_fake,
        task_slice_count_fake,
        task_valid_rows_fake,
        tile_write_count_fake,
        b_w13_fake,
        sfb_w13_fake,
        *((sfb_w13_fake,) if not is_w4a8 else ()),
        b_down_fake,
        sfb_down_fake,
        *(
            (
                make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16),
            )
            if is_w4a8
            else ()
        ),
        row_counts_fake,
        expert_write_rows_fake,
        expert_tile_base_fake,
        input_gs_fake,
        alpha_fake,
        down_alpha_fake,
        global_scale_fake,
        scatter_fake,
        token_map_fake,
        token_weights_fake,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        int(k),
        int(k) // 32,
        current_cuda_stream(),
        *(
            (
                make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
                make_ptr(
                    cutlass.Float16,
                    16,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
            )
            if int(trellis_bits) > 0
            else (
                down_alpha_fake,
                down_alpha_fake,
            )
            if nrv2_rescale_scales
            else ()
        ),
        compile_spec=KernelCompileSpec.from_key(
            "integration.tp_moe.dynamic",
            44,
            cache_key,
        ),
        dsl_compile_options=dsl_compile_options,
    )
    if is_w4a8 and w4a8_repacked and int(trellis_bits) == 0:
        tag_compiled_w4a8_weight_pack(compiled, resolved_w4a8_weight_pack)
    attach_dynamic_cooperative_meta(compiled, kernel)

    if reuse_compiled:
        _DYNAMIC_KERNEL_CACHE[cache_key] = compiled
    return compiled, mac


def _zero_launch_control(*tensors: torch.Tensor) -> None:
    """Zero volatile launch-control scalars in one DMA memset when adjacent."""
    first = tensors[0]
    if (
        len(tensors) > 1
        and first.is_cuda
        and all(
            t.is_contiguous() and t.device == first.device and t.nbytes > 0
            for t in tensors
        )
    ):
        expected = first.data_ptr()
        adjacent = True
        for tensor in tensors:
            if tensor.data_ptr() != expected:
                adjacent = False
                break
            expected += align_up(tensor.nbytes, max(16, tensor.element_size()))
        if adjacent:
            span = tensors[-1].data_ptr() + tensors[-1].nbytes - first.data_ptr()
            with torch.cuda.device(first.device):
                cu_stream = cuda.CUstream(
                    torch.cuda.current_stream(first.device).cuda_stream
                )
                res = cuda.cuMemsetD8Async(first.data_ptr(), 0, span, cu_stream)
            if res[0] != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemsetD8Async failed for launch control words: {res[0]}"
                )
            return
    for tensor in tensors:
        tensor.zero_()


def _launch_dynamic_flat(
    *,
    packed_a_view: torch.Tensor,
    packed_a_flat: torch.Tensor,
    scale_flat: torch.Tensor,
    materialized_intermediate: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    pair_head: torch.Tensor,
    producers_done_count: torch.Tensor,
    all_work_published: torch.Tensor,
    task_head: torch.Tensor,
    task_tail: torch.Tensor,
    task_ready: torch.Tensor,
    task_expert: torch.Tensor,
    task_m_tile: torch.Tensor,
    task_slice_begin: torch.Tensor,
    task_slice_count: torch.Tensor,
    task_valid_rows: torch.Tensor,
    tile_write_count: torch.Tensor,
    row_counts: torch.Tensor,
    expert_write_rows: torch.Tensor,
    expert_tile_base: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_sf: torch.Tensor,
    down_fp4: torch.Tensor,
    down_sf: torch.Tensor,
    sfb_w13_mx: torch.Tensor,
    sfb_down_mx: torch.Tensor,
    w13_residual: torch.Tensor,
    down_residual: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb_rp: torch.Tensor,
    down_rp: torch.Tensor,
    down_sfb_rp: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a: torch.Tensor,
    flat_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    routed_rows: int,
    max_rows: int,
    physical_tiles_capacity: int,
    task_capacity: int,
    topk_ids_are_i32: bool,
    fast_math: bool,
    activation: str,
    quant_mode: str,
    w4a8_repacked: bool,
    w4a8_n64_repacked: bool,
    nvfp4_materialize_intermediate: bool,
    csf_inline_scales: bool,
    csf_inline_phase2: bool = False,
    mma_warps: int | None = None,
    materialized_fc1_cta_budget: int = 2,
    share_input_across_experts: bool,
    prequantized_input: bool = False,
    deterministic_output: bool,
    raw_routes: bool = False,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    swiglu_alpha: float,
    swiglu_beta: float,
    external_route_plan_requested: bool,
    policy_max_active_clusters: int,
    volatile_launch_state: bool,
    planned_tile_m: int,
    planned_direct_routing: bool,
    planned_num_tokens: int,
    reserve_sms: int = 0,
    split_phase_launch: int = 0,
    skip_zero_scatter: bool = False,
    precomputed_cta_counts: bool = False,
    split_phase_pdl: bool = False,
    packed_m32: bool = False,
    w4a8_p1_group_n: int = 12,
    w4a8_p2_group_n: int = 8,
    trellis_codebook: str = LUT_E4M3,
    trellis_exact_hadamard: bool = False,
    trellis_fp32_boundary: bool = False,
    trellis_pre_quantized_a: bool = False,
    w1_prefill_global: torch.Tensor | None = None,
    w2_prefill_global: torch.Tensor | None = None,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    relu2_clamp_scale: float | None = None,
) -> None:
    """Launch the compiled dynamic MoE kernel over bound workspace and weight views."""
    resolved_w4a8_weight_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    quant_mode = _normalize_quant_mode(quant_mode)
    # Output rows follow the reduction contract, never an independent caller
    # quantity: route outputs use one row per route, token reductions one per token.
    if (
        not raw_routes
        and scatter_output is not None
        and scatter_output.dtype == torch.float32
        and not (
            _m1_fp32_atomic_eligible(
                "dynamic",
                quant_mode,
                activation,
                "nrv2" if w13_fp4.dtype == torch.int32 else "modelopt_nvfp4",
                routed_rows,
                num_topk,
                deterministic_output,
                nvfp4_materialize_intermediate,
            )
            and m == 1
            and planned_num_tokens == 1
            and not csf_inline_scales
            and scatter_output.shape == (1, k)
        )
    ):
        raise ValueError("FP32 atomic output requires a planned M1 NVFP4 ReLU2 launch")
    if (
        not raw_routes
        and scatter_output is not None
        and scatter_output.dtype == torch.float32
        and scatter_output.data_ptr() % 16
    ):
        raise ValueError(
            "FP32 atomic output requires a 16-byte-aligned scratch pointer"
        )
    scatter_rows = routed_rows if deterministic_output or raw_routes else m
    if raw_routes:
        tile_n = _select_dynamic_tile_mn(
            routed_rows,
            n,
            quant_mode,
            num_experts=E,
            activation=activation,
            planned_tile_m=planned_tile_m,
        )[1]
        scatter_rows *= (n + tile_n - 1) // tile_n
    # A trellis-native w4a8 binding carries the fp16 boundary rotations in
    # the sfb slot (the QMMA repack stores int32 scale words there); the
    # trellis geometry is recovered from the operand extents. TrellisMX uses
    # the same slots and additionally supplies its released UE8M0 planes in
    # the logical ``sfb_*_mx`` operands.
    w4a8_trellis = _is_w4a8_quant_mode(quant_mode) and w13_sfb_rp.dtype == torch.float16
    trellis_bits = 0
    trellis_intermediate_hadamard = False
    trellis_lut_tensor = None
    trellis_rotations = w13_sfb_rp
    if w4a8_trellis:
        from b12x.moe._shared.kernels.w4a16.kernel.config import (
            _trellis256_execution_lut,
        )

        payload_u32 = w13_rp.numel() * w13_rp.element_size() // 4
        window_words = 2 * E * (k // 16) * (n // 16) * 8
        trellis_bits = payload_u32 // window_words
        if trellis_bits not in (2, 3, 4) or trellis_bits * window_words != payload_u32:
            raise RuntimeError(
                "w4a8 trellis payload extent does not match the launch "
                f"shape (E={E}, k={k}, n={n}, payload_u32={payload_u32})"
            )
        rot_elems = w13_sfb_rp.numel()
        if rot_elems == E * 6 * n:
            trellis_intermediate_hadamard = True
        elif rot_elems != E * 3 * n:
            raise RuntimeError(
                "w4a8 trellis rotation extent must be E*3n or E*6n fp16 "
                f"values, got {rot_elems} for E={E}, n={n}"
            )
        # The 4 KiB lut_e4m3 table is unused by the procedural NPK arm
        # (``w4a8_trellis_lut`` is False there) but the launch ABI still
        # carries a valid pointer for it.
        trellis_lut_tensor = _trellis256_execution_lut(a.device, LUT_E4M3)
    if w4a8_repacked and int(n) % 128 != 0 and not w4a8_n64_repacked:
        # The legacy N128 repack materializes zero-padded weight tails. Launch
        # that representation at its physical N extent. Exact N64 repacks keep
        # logical N and specialize the CuTe staging path instead.
        n = _dynamic_kernel_intermediate_size(n, quant_mode)
    decode_regime = bool(
        w4a8_repacked
        and _w4a8_dynamic_decode_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=planned_num_tokens * num_topk,
            num_experts=E,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
    )
    direct_routing = bool(
        (quant_mode != "w4a8_mx" or w4a8_repacked)
        and _dynamic_direct_routing_selected(
            route_mode="direct" if planned_direct_routing else "grouped",
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=E,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
    )
    mac_backend = "dynamic_w4a8_decode" if decode_regime else "dynamic"
    effective_mac = _get_impl_mac(mac_backend, routed_rows=routed_rows)
    multicta_enabled = _dynamic_multicta_enabled()
    separate_w13_halves = (
        sfb_w13_mx.dtype == torch.float8_e4m3fn if quant_mode == "nvfp4" else None
    )
    selected_tile_m, selected_tile_n = _select_dynamic_tile_mn(
        m * num_topk,
        n,
        quant_mode,
        num_experts=E,
        activation=activation,
        planned_tile_m=planned_tile_m,
        separate_w13_halves=separate_w13_halves,
    )
    materialize_intermediate = not raw_routes and (
        _w4a8_dynamic_materialized_enabled(
            quant_mode=quant_mode,
            activation=activation,
            num_tokens=planned_num_tokens,
            routed_rows=planned_num_tokens * num_topk,
            num_experts=E,
            k=k,
            n=n,
            w4a8_repacked=w4a8_repacked,
            share_input_across_experts=share_input_across_experts,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
            trellis_codebook=trellis_codebook,
        )
        or (quant_mode == "nvfp4" and nvfp4_materialize_intermediate)
    )
    external_route_plan_supported = _dynamic_external_route_plan_supported(
        quant_mode=quant_mode,
        activation=activation,
        routed_rows=routed_rows,
        planned_tile_m=selected_tile_m,
        dynamic_route_mode=("direct" if direct_routing else "grouped"),
        deterministic_output=deterministic_output,
        w4a8_n64_repacked=w4a8_n64_repacked,
        prequantized_input=prequantized_input,
    )
    external_route_plan = bool(
        external_route_plan_supported
        and _env_flag(
            _DYNAMIC_EXTERNAL_ROUTE_PLAN_ENV,
            default=external_route_plan_requested,
        )
    )
    materialize_intermediate = materialize_intermediate or w4a8_n64_repacked
    if materialize_intermediate:
        required_intermediate_bytes = _dynamic_materialized_intermediate_bytes(
            quant_mode=quant_mode,
            rows_padded=physical_tiles_capacity * selected_tile_m,
            n=n,
        )
        available_intermediate_bytes = (
            materialized_intermediate.numel() * materialized_intermediate.element_size()
        )
        if available_intermediate_bytes < required_intermediate_bytes:
            raise ValueError(
                f"dynamic {quant_mode} materialized scratch exceeds preplanned "
                f"capacity: need {required_intermediate_bytes} bytes, have "
                f"{available_intermediate_bytes}; physical_tiles_capacity="
                f"{physical_tiles_capacity}, selected_tile_m={selected_tile_m}, "
                f"n={n}, routed_rows={routed_rows}, m={m}, num_topk={num_topk}"
            )
    num_sm = get_active_sm_count(a.device)
    w4a8_packed_m32 = _w4a8_packed_m32_enabled(
        quant_mode=quant_mode,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        trellis_bits=trellis_bits,
        materialize_intermediate=materialize_intermediate,
        tile_m=selected_tile_m,
        tile_n=selected_tile_n,
        activation=activation,
        packed_m32=packed_m32,
    )
    blocks_per_sm = 1
    if not multicta_enabled:
        effective_mac = 1
    elif w4a8_n64_repacked and selected_tile_m == 16:
        # The compact split-M16 front-end retains one cooperative participant
        # per SM. Its standalone phase kernels launch their own two-wave grids,
        # but those CTAs do not join the front-end's grid-wide barrier.
        effective_mac = min(effective_mac, num_sm)
    elif (
        w4a8_repacked
        and selected_tile_m <= 32
        and str(trellis_codebook).lower() == PROCEDURAL_NPK
    ):
        # The procedural-NPK trellis arm stages a different shared-memory and
        # register budget than the QMMA repack (it decodes in registers and
        # carries no value table), so the two-wave allowance below does not
        # hold: keep the conservative one-CTA/SM resident cap.
        effective_mac = min(effective_mac, num_sm)
    elif w4a8_packed_m32:
        # Compact packed-M32 materialized phase kernels scale grid_z by
        # launch_cta_budget=4; keep blocks_per_sm=1 so max_active_clusters
        # remains in SM units instead of oversubscribing 8 CTAs/SM.
        effective_mac = min(effective_mac, num_sm)
    elif w4a8_repacked and selected_tile_m <= 32:
        # The compact repacked-W4A8 storage specialization is deliberately
        # sized for two resident CTAs/SM (49.15 KiB and a two-block register
        # limit).  The generic resident-grid cap is one CTA/SM because its
        # barrier must never over-launch.  This specialization has a proven-
        # resident second wave, so expose it to the same materialized work
        # queue.  Preserve routed-row MAC tuning proportionally and cap at the
        # physical two-wave grid.
        blocks_per_sm = 2
        effective_mac = min(
            effective_mac * 2,
            num_sm * 2,
        )
    if direct_routing:
        # One physical M tile per routed pair and one task per N128 slice.
        # Materialized M=1 has a second, wider route x N256 phase; size the
        # resident grid for whichever fixed phase exposes more parallel work.
        direct_task_count = routed_rows * max(1, (n + 127) // 128)
        if materialize_intermediate and m == 1:
            direct_task_count = max(
                direct_task_count,
                routed_rows * max(1, (k + 255) // 256),
            )
        effective_mac = min(effective_mac, direct_task_count)
    if (
        (
            external_route_plan
            or w4a8_n64_repacked
            or (w4a8_repacked and n % 128 == 0 and selected_tile_m <= 32)
        )
        and policy_max_active_clusters > 0
        and _first_env(
            f"B12X_{mac_backend.upper()}_MAX_ACTIVE_CLUSTERS",
            "B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS",
            "B12X_LEVEL10_MAX_ACTIVE_CLUSTERS",
        )
        is None
    ):
        effective_mac = min(
            effective_mac,
            policy_max_active_clusters,
        )
    unreserved_mac = effective_mac
    if reserve_sms > 0:
        effective_mac = _apply_dynamic_reserve_sms(
            effective_mac,
            num_sm=num_sm,
            blocks_per_sm=blocks_per_sm,
            reserve_sms=reserve_sms,
        )
    launch_mac, launch_reserve_sms = _resolve_dynamic_launch_cluster_args(
        unreserved_mac,
        effective_mac,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        tile_m=selected_tile_m,
        trellis_codebook=trellis_codebook,
        w4a8_packed_m32=w4a8_packed_m32,
        reserve_sms=reserve_sms,
    )
    use_pdl = _dynamic_pdl_enabled(
        a.device,
        external_route_plan=external_route_plan,
        quant_mode=quant_mode,
        activation=activation,
    )
    # Do not enlarge this grid beyond the measured resident count: the fused
    # kernel has a resident-grid barrier, so over-launching would deadlock.
    # Native gate scales are E4M3 views; absent storage uses int32 routing scratch.
    compiled, mac = _get_dynamic_kernel(
        E,
        m,
        k,
        n,
        num_topk,
        max_rows,
        topk_ids_dtype=torch.int32 if topk_ids_are_i32 else torch.int64,
        fast_math=fast_math,
        mac_override=launch_mac,
        activation=activation,
        quant_mode=quant_mode,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        nvfp4_materialize_intermediate=nvfp4_materialize_intermediate,
        csf_inline_scales=csf_inline_scales,
        csf_inline_phase2=csf_inline_phase2,
        separate_w13_halves=separate_w13_halves,
        mma_warps=mma_warps,
        materialized_fc1_cta_budget=materialized_fc1_cta_budget,
        nrv2=quant_mode == "nvfp4" and w13_fp4.dtype == torch.int32,
        nrv2_rescale_scales=(
            quant_mode == "nvfp4"
            and w13_fp4.dtype == torch.int32
            and w1_prefill_global is not None
        ),
        fp32_atomic_output=(not raw_routes) and scatter_output.dtype == torch.float32,
        direct_routing=direct_routing,
        external_route_plan=external_route_plan,
        share_input_across_experts=share_input_across_experts,
        prequantized_input=prequantized_input,
        deterministic_output=deterministic_output,
        raw_routes=raw_routes,
        split_fc1_scales=w1_alpha.numel() == 2 * E,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        trellis_bits=trellis_bits,
        trellis_intermediate_hadamard=trellis_intermediate_hadamard,
        trellis_codebook=trellis_codebook,
        trellis_exact_hadamard=trellis_exact_hadamard,
        trellis_fp32_boundary=trellis_fp32_boundary,
        trellis_pre_quantized_a=trellis_pre_quantized_a,
        planned_tile_m=planned_tile_m,
        planned_num_tokens=planned_num_tokens,
        use_pdl=use_pdl,
        split_phase_launch=split_phase_launch,
        skip_zero_scatter=bool(skip_zero_scatter),
        split_phase_pdl=bool(split_phase_pdl),
        packed_m32=bool(packed_m32),
        w4a8_p1_group_n=int(w4a8_p1_group_n),
        w4a8_p2_group_n=int(w4a8_p2_group_n),
        device=a.device,
        w4a8_weight_pack=resolved_w4a8_weight_pack,
    )
    if _is_w4a8_quant_mode(quant_mode) and w4a8_repacked and int(trellis_bits) == 0:
        require_compiled_w4a8_weight_pack(
            compiled,
            resolved_w4a8_weight_pack,
            context="_launch_dynamic_flat",
        )
    launch_stream = current_cuda_stream()
    fallback_w4a8_split = bool(
        _is_w4a8_quant_mode(quant_mode)
        and w4a8_repacked
        and materialize_intermediate
        and (selected_tile_m in {16, 64, 128} or w4a8_packed_m32)
    )
    fallback_nvfp4_split = bool(
        quant_mode == "nvfp4"
        and not w4a8_repacked
        and materialize_intermediate
        and selected_tile_m == 128
        and not direct_routing
        and not external_route_plan
    )
    fallback_external_full_route_plan = bool(
        external_route_plan
        and prequantized_input
        and fallback_w4a8_split
        and not direct_routing
        and not w4a8_trellis
    )
    require_dynamic_min_compute_sms(
        compiled,
        max_active_clusters=mac,
        reserve_sms=launch_reserve_sms,
        device=a.device,
        stream=launch_stream,
        uses_cooperative_frontend=(
            not fallback_external_full_route_plan and split_phase_launch != 2
        ),
        ctas_per_sm=blocks_per_sm,
        external_materialized_fc1=(fallback_w4a8_split or fallback_nvfp4_split),
    )
    if volatile_launch_state and not external_route_plan and split_phase_launch != 2:
        _zero_launch_control(
            barrier_count,
            barrier_epoch,
            producers_done_count,
            task_head,
        )

    if external_route_plan and split_phase_launch != 2:
        block_e = 1 << (int(E) - 1).bit_length()
        if prequantized_input:
            full_route_plan = bool(
                materialize_intermediate
                and (
                    selected_tile_m in {16, 64, 128}
                    or (selected_tile_m == 32 and not w4a8_n64_repacked and packed_m32)
                )
                and not direct_routing
                and not w4a8_trellis
            )
            zero_output = bool(
                full_route_plan
                and not raw_routes
                and not deterministic_output
                and not skip_zero_scatter
            )
            if zero_output:
                scatter_output[:scatter_rows].zero_()
            use_precomputed_cta_counts = bool(
                precomputed_cta_counts
                and int(E) == 384
                and int(num_topk) == 6
                and topk_ids_are_i32
            )
            if _smem_prequant_route_supported(E) or use_precomputed_cta_counts:
                gate_tile_cnt = (
                    (int(n) + _LEVEL_TILE_N - 1) // _LEVEL_TILE_N
                    if full_route_plan
                    else 1
                )
                emit_pdl_ld = _smem_prequant_route_pdl_ld_enabled(
                    quant_mode=quant_mode,
                    w4a8_repacked=w4a8_repacked,
                    w4a8_n64_repacked=w4a8_n64_repacked,
                    trellis_bits=trellis_bits,
                    materialize_intermediate=materialize_intermediate,
                    tile_m=selected_tile_m,
                    tile_n=selected_tile_n,
                    activation=activation,
                    packed_m32=packed_m32,
                    split_phase_pdl=split_phase_pdl,
                    device=a.device,
                )
                _launch_smem_prequant_route(
                    flat_ids=flat_ids,
                    flat_weights=flat_weights,
                    row_counts=row_counts,
                    expert_write_rows=expert_write_rows,
                    expert_tile_base=expert_tile_base,
                    token_map=token_map,
                    token_weights=token_weights,
                    task_expert=task_expert,
                    task_valid_rows=task_valid_rows,
                    barrier_count=barrier_count,
                    barrier_epoch=barrier_epoch,
                    task_head=task_head,
                    p2_task_head=producers_done_count,
                    live_routes=routed_rows,
                    gate_tile_cnt=gate_tile_cnt,
                    num_experts=E,
                    num_topk=num_topk,
                    tile_m=selected_tile_m,
                    full_route_plan=full_route_plan,
                    store_pair_idx=bool(deterministic_output or raw_routes),
                    ids_is_i32=bool(topk_ids_are_i32),
                    cta_counts_buffer=(
                        materialized_intermediate
                        if (materialize_intermediate or use_precomputed_cta_counts)
                        else None
                    ),
                    precomputed_cta_counts=use_precomputed_cta_counts,
                    emit_pdl_launch_dependents=emit_pdl_ld,
                )
            else:
                launch_triton(
                    _prequant_route_init_zero_kernel,
                    (1,),
                    row_counts,
                    expert_write_rows,
                    barrier_count,
                    barrier_epoch,
                    task_head,
                    producers_done_count,
                    NUM_EXPERTS=E,
                    BLOCK_E=block_e,
                    RESET_BARRIER=not full_route_plan,
                    num_warps=4,
                )
                hist_grid = max(
                    1,
                    (routed_rows + _PREQUANT_ROUTE_HIST_BLOCK - 1)
                    // _PREQUANT_ROUTE_HIST_BLOCK,
                )
                launch_triton(
                    _prequant_route_hist_kernel,
                    (hist_grid,),
                    flat_ids,
                    row_counts,
                    routed_rows,
                    NUM_EXPERTS=E,
                    BLOCK_ROUTES=_PREQUANT_ROUTE_HIST_BLOCK,
                    num_warps=4,
                )
                launch_triton(
                    _prequant_route_prefix_kernel,
                    (1,),
                    row_counts,
                    expert_tile_base,
                    NUM_EXPERTS=E,
                    TILE_M=selected_tile_m,
                    BLOCK_E=block_e,
                    num_warps=4,
                )
                if full_route_plan:
                    gate_tile_cnt = (int(n) + _LEVEL_TILE_N - 1) // _LEVEL_TILE_N
                    scatter_grid = max(
                        1,
                        (routed_rows + _PREQUANT_ROUTE_SCATTER_BLOCK - 1)
                        // _PREQUANT_ROUTE_SCATTER_BLOCK,
                    )
                    launch_triton(
                        _prequant_route_scatter_kernel,
                        (scatter_grid,),
                        flat_ids,
                        flat_weights,
                        row_counts,
                        expert_write_rows,
                        expert_tile_base,
                        token_map,
                        token_weights,
                        task_expert,
                        task_valid_rows,
                        routed_rows,
                        gate_tile_cnt,
                        NUM_EXPERTS=E,
                        NUM_TOPK=num_topk,
                        TILE_M=selected_tile_m,
                        BLOCK_ROUTES=_PREQUANT_ROUTE_SCATTER_BLOCK,
                        STORE_PAIR_IDX=bool(deterministic_output or raw_routes),
                        num_warps=4,
                    )
        else:
            # A planned launch: compile-only planning warms and records this
            # specialization, so the race and the frozen serving path never
            # meet an uncached Triton program here.
            launch_triton(
                _dynamic_route_plan_kernel,
                (1,),
                flat_ids,
                row_counts,
                expert_tile_base,
                barrier_count,
                barrier_epoch,
                task_head,
                producers_done_count,
                routed_rows,
                NUM_EXPERTS=E,
                TILE_M=selected_tile_m,
                BLOCK_E=block_e,
                BLOCK_ROUTES=_DYNAMIC_EXTERNAL_ROUTE_PLAN_BLOCK_ROUTES,
                USE_PDL=use_pdl,
                num_warps=8,
                launch_pdl=use_pdl,
            )

    def _gptr(dtype, t, align=16):
        return make_ptr(
            dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    ids_cutlass_dtype = cutlass.Int32 if topk_ids_are_i32 else cutlass.Int64
    ids_align = 4 if topk_ids_are_i32 else 8
    # The MX byte-container recipes stage one E4M3 byte per activation element
    # in packed_a and UE8M0 K/32 block scales (weight SFBs included); the FP4
    # recipes keep the FP4x2 packed view and E4M3 vec16 scale pointers.
    is_byte_container = quant_mode in _MX_BYTE_CONTAINER_QUANT_MODES
    packed_a_cutlass_dtype = (
        cutlass.Float8E4M3FN if is_byte_container else cutlass.Float4E2M1FN
    )
    sf_cutlass_dtype = (
        cutlass.Float8E8M0FNU if is_byte_container else cutlass.Float8E4M3FN
    )
    a_row_stride_bytes = int(a.stride(0)) if prequantized_input else int(k)
    sfa_row_stride_bytes = (
        int(scale_flat.stride(-2))
        if prequantized_input and scale_flat.ndim >= 2
        else int(k) // 32
    )
    compiled(
        _gptr(cutlass.Float8E4M3FN if prequantized_input else cutlass.BFloat16, a),
        _gptr(ids_cutlass_dtype, flat_ids, ids_align),
        _gptr(cutlass.Float32, flat_weights, 4),
        _gptr(packed_a_cutlass_dtype, packed_a_view),
        _gptr(sf_cutlass_dtype, scale_flat),
        _gptr(cutlass.Uint8, a if prequantized_input else packed_a_flat),
        _gptr(cutlass.Uint8, scale_flat),
        _gptr(cutlass.Uint32, materialized_intermediate),
        barrier_count,
        barrier_epoch,
        pair_head,
        producers_done_count,
        all_work_published,
        task_head,
        task_tail,
        _gptr(cutlass.Int32, task_ready, 4),
        _gptr(cutlass.Int32, task_expert, 4),
        _gptr(cutlass.Int32, task_m_tile, 4),
        _gptr(cutlass.Int32, task_slice_begin, 4),
        _gptr(cutlass.Int32, task_slice_count, 4),
        _gptr(cutlass.Int32, task_valid_rows, 4),
        _gptr(cutlass.Int32, tile_write_count, 4),
        w13_fp4,
        _gptr(sf_cutlass_dtype, w13_sf),
        *(
            (_gptr(sf_cutlass_dtype, sfb_w13_mx),)
            if not _is_w4a8_quant_mode(quant_mode)
            else ()
        ),
        down_fp4,
        _gptr(sf_cutlass_dtype, down_sf),
        *(
            (
                _gptr(cutlass.Uint8, sfb_w13_mx),
                _gptr(cutlass.Uint8, sfb_down_mx),
                _gptr(cutlass.Uint8, w13_residual),
                _gptr(cutlass.Uint8, down_residual),
                _gptr(cutlass.Uint32, w13_rp),
                _gptr(cutlass.Uint32, w13_sfb_rp),
                _gptr(cutlass.Uint32, down_rp),
                _gptr(cutlass.Uint32, down_sfb_rp),
            )
            if _is_w4a8_quant_mode(quant_mode)
            else ()
        ),
        row_counts,
        expert_write_rows,
        expert_tile_base,
        input_gs,
        w1_alpha,
        w2_alpha,
        down_input_scale,
        _gptr(
            cutlass.Float32
            if (raw_routes or scatter_output.dtype == torch.float32)
            else cutlass.BFloat16,
            scatter_output,
            4,
        ),
        _gptr(cutlass.Int32, token_map, 4),
        _gptr(cutlass.Float32, token_weights, 4),
        m,
        max_rows,
        scatter_rows,
        physical_tiles_capacity * selected_tile_m,
        task_capacity,
        physical_tiles_capacity,
        mac,
        launch_reserve_sms,
        int(bool(skip_zero_scatter)),
        a_row_stride_bytes,
        sfa_row_stride_bytes,
        launch_stream,
        *(
            (
                _gptr(cutlass.Uint8, trellis_lut_tensor),
                _gptr(cutlass.Float16, trellis_rotations),
            )
            if w4a8_trellis
            else (w1_prefill_global, w2_prefill_global)
            if (
                quant_mode == "nvfp4"
                and w13_fp4.dtype == torch.int32
                and w1_prefill_global is not None
            )
            else ()
        ),
    )


_DYNAMIC_TILE_M_POLICY_CODES = {16: 0, 32: 1, 64: 2, 128: 3}
_DYNAMIC_POLICY_TILE_MS = tuple(_DYNAMIC_TILE_M_POLICY_CODES)
_DYNAMIC_W4A8_P1_GROUP_N_CODES = {12: 0, 4: 1, 6: 2}
_DYNAMIC_W4A8_P1_GROUP_NS = tuple(_DYNAMIC_W4A8_P1_GROUP_N_CODES)
_DYNAMIC_W4A8_P2_GROUP_N_CODES = {8: 0, 4: 1, 10: 2, 16: 3, 20: 4, 40: 5}
_DYNAMIC_W4A8_P2_GROUP_NS = tuple(_DYNAMIC_W4A8_P2_GROUP_N_CODES)
# Bits 10..13 encode the 4 compile-time trellis flags (exact_hadamard,
# fp32_boundary, procedural_npk, pre_quantized_a); bits 14..37 encode
# policy_max_active_clusters (+1); bits 38..40 encode w4a8_p2_group_n
# (0 = default 8, 1 = 4, 2 = 10, 3 = 16, 4 = 20, 5 = 40); bit 41 selects
# asymmetric Phase-2 inline CSF; bit 42 selects skip_zero_scatter; bits 43..44
# encode split_phase_launch (0 = fused, 1 = frontend+FC1, 2 = FC2); bit 45
# signals precomputed per-CTA router histograms in materialized_intermediate;
# bit 46 selects split-phase consumer/producer PDL; bit 47 selects compact
# packed-M32 W4A8; bit 48 selects opt-in canonical_presplit W4A8 weight pack
# (0 = standard); bits 49..50 encode w4a8_p1_group_n (0 = default 12, 1 = 4,
# 2 = 6); bit 52 selects per-expert NRV2 scale rescaling; bits 53..60 encode
# reserve_sms (0..255); bit 61 selects prequantized input; bit 62 selects FC1
# budget three. The signed high bit selects unweighted route output storage.
_DYNAMIC_W4A8_P2_GROUP_N_SHIFT = 38
_DYNAMIC_W4A8_P2_GROUP_N_MASK = 0x7
_DYNAMIC_CSF_INLINE_PHASE2_BIT = 1 << 41
_DYNAMIC_SKIP_ZERO_SCATTER_BIT = 1 << 42
_DYNAMIC_SPLIT_PHASE_SHIFT = 43
_DYNAMIC_SPLIT_PHASE_MASK = 0x3
_DYNAMIC_PRECOMPUTED_CTA_COUNTS_BIT = 1 << 45
_DYNAMIC_SPLIT_PHASE_PDL_BIT = 1 << 46
_DYNAMIC_PACKED_M32_BIT = 1 << 47
_DYNAMIC_W4A8_CANONICAL_PRESPLIT_BIT = 1 << 48
_DYNAMIC_W4A8_P1_GROUP_N_SHIFT = 49
_DYNAMIC_W4A8_P1_GROUP_N_MASK = 0x3
_DYNAMIC_CLUSTER_FIELD_LIMIT = 1 << _DYNAMIC_W4A8_P2_GROUP_N_SHIFT
_DYNAMIC_NRV2_RESCALE_SCALES_SHIFT = 52
_DYNAMIC_NRV2_RESCALE_SCALES_BIT = 1 << _DYNAMIC_NRV2_RESCALE_SCALES_SHIFT
_DYNAMIC_RESERVE_SMS_SHIFT = 53
_DYNAMIC_RESERVE_SMS_MASK = 0xFF << _DYNAMIC_RESERVE_SMS_SHIFT
_DYNAMIC_PREQUANTIZED_INPUT_BIT = 1 << 61
_DYNAMIC_FC1_BUDGET3_BIT = 1 << 62
_DYNAMIC_RAW_ROUTES_BIT = 1 << 63


def _encode_dynamic_launch_policy(
    *,
    volatile_launch_state: bool,
    external_route_plan_requested: bool,
    policy_max_active_clusters: int,
    planned_tile_m: int,
    planned_direct_routing: bool,
    w4a8_n64_repacked: bool,
    nvfp4_materialize_intermediate: bool = False,
    csf_inline_scales: bool = False,
    csf_inline_phase2: bool = False,
    mma_warps: int | None = None,
    materialized_fc1_cta_budget: int = 2,
    swiglu_clamp_after_silu: bool = False,
    prequantized_input: bool = False,
    reserve_sms: int = 0,
    split_phase_launch: int = 0,
    skip_zero_scatter: bool = False,
    precomputed_cta_counts: bool = False,
    split_phase_pdl: bool = False,
    packed_m32: bool = False,
    w4a8_p1_group_n: int = 12,
    w4a8_p2_group_n: int = 8,
    trellis_exact_hadamard: bool = False,
    trellis_fp32_boundary: bool = False,
    trellis_procedural_npk: bool = False,
    trellis_pre_quantized_a: bool = False,
    nrv2_rescale_scales: bool = False,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> int:
    resolved_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    try:
        tile_code = _DYNAMIC_TILE_M_POLICY_CODES[int(planned_tile_m)]
    except KeyError as exc:
        raise ValueError(
            f"planned_tile_m must be one of {_DYNAMIC_POLICY_TILE_MS}"
        ) from exc
    if (
        type(w4a8_p1_group_n) is not int
        or w4a8_p1_group_n not in _DYNAMIC_W4A8_P1_GROUP_N_CODES
    ):
        raise ValueError(
            f"w4a8_p1_group_n must be one of {_DYNAMIC_W4A8_P1_GROUP_NS}, got {w4a8_p1_group_n!r}"
        )
    if (
        type(w4a8_p2_group_n) is not int
        or w4a8_p2_group_n not in _DYNAMIC_W4A8_P2_GROUP_N_CODES
    ):
        raise ValueError(
            f"w4a8_p2_group_n must be one of {_DYNAMIC_W4A8_P2_GROUP_NS}, got {w4a8_p2_group_n!r}"
        )
    p1_group_n_code = _DYNAMIC_W4A8_P1_GROUP_N_CODES[w4a8_p1_group_n]
    p2_group_n_code = _DYNAMIC_W4A8_P2_GROUP_N_CODES[w4a8_p2_group_n]
    if policy_max_active_clusters < -1:
        raise ValueError("policy_max_active_clusters must be -1 or nonnegative")
    if policy_max_active_clusters > (1 << (_DYNAMIC_W4A8_P2_GROUP_N_SHIFT - 14)) - 2:
        raise ValueError("policy_max_active_clusters exceeds the launch policy field")
    if reserve_sms < 0 or reserve_sms > 255:
        raise ValueError("reserve_sms must be in [0, 255]")
    if type(
        materialized_fc1_cta_budget
    ) is not int or materialized_fc1_cta_budget not in (2, 3):
        raise ValueError("materialized FC1 CTA budget must be two or three")
    if type(split_phase_launch) is not int or split_phase_launch not in (0, 1, 2):
        raise ValueError("split_phase_launch must be 0, 1, or 2")
    if mma_warps not in (None, 4):
        raise ValueError("compute warps must be four or the tile default")
    return (
        int(bool(volatile_launch_state))
        | (int(bool(external_route_plan_requested)) << 1)
        | (tile_code << 2)
        | (int(bool(planned_direct_routing)) << 4)
        | (int(bool(w4a8_n64_repacked)) << 5)
        | (int(bool(nvfp4_materialize_intermediate)) << 6)
        | (int(mma_warps == 4) << 7)
        | (int(bool(swiglu_clamp_after_silu)) << 8)
        | (int(bool(csf_inline_scales)) << 9)
        # TrellisMX compile-time selections. They change compiled code, so
        # they travel with the launch policy (the custom-op schema has a hard
        # 64-argument ceiling) and the cluster count starts above them.
        | (int(bool(trellis_exact_hadamard)) << 10)
        | (int(bool(trellis_fp32_boundary)) << 11)
        | (int(bool(trellis_procedural_npk)) << 12)
        | (int(bool(trellis_pre_quantized_a)) << 13)
        | ((int(policy_max_active_clusters) + 1) << 14)
        | (_DYNAMIC_CSF_INLINE_PHASE2_BIT if csf_inline_phase2 else 0)
        | (_DYNAMIC_SKIP_ZERO_SCATTER_BIT if skip_zero_scatter else 0)
        | (int(split_phase_launch) << _DYNAMIC_SPLIT_PHASE_SHIFT)
        | (_DYNAMIC_PRECOMPUTED_CTA_COUNTS_BIT if precomputed_cta_counts else 0)
        | (p2_group_n_code << _DYNAMIC_W4A8_P2_GROUP_N_SHIFT)
        | (_DYNAMIC_SPLIT_PHASE_PDL_BIT if split_phase_pdl else 0)
        | (_DYNAMIC_PACKED_M32_BIT if packed_m32 else 0)
        | (_DYNAMIC_NRV2_RESCALE_SCALES_BIT if nrv2_rescale_scales else 0)
        | (
            _DYNAMIC_W4A8_CANONICAL_PRESPLIT_BIT
            if resolved_pack == W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
            else 0
        )
        | (p1_group_n_code << _DYNAMIC_W4A8_P1_GROUP_N_SHIFT)
        | (int(reserve_sms) << _DYNAMIC_RESERVE_SMS_SHIFT)
        | (_DYNAMIC_PREQUANTIZED_INPUT_BIT if prequantized_input else 0)
        | (_DYNAMIC_FC1_BUDGET3_BIT if materialized_fc1_cta_budget == 3 else 0)
    )


def _decode_dynamic_launch_policy(
    value: int,
) -> tuple[bool, bool, int, bool, bool, bool, int | None, int]:
    value = int(value)
    return (
        bool(value & 1),
        bool(value & 2),
        _DYNAMIC_POLICY_TILE_MS[(value >> 2) & 3],
        bool(value & 16),
        bool(value & 32),
        bool(value & 64),
        4 if value & 128 else None,
        ((value & (_DYNAMIC_CLUSTER_FIELD_LIMIT - 1)) >> 14) - 1,
    )


def _decode_dynamic_trellis_policy(value: int) -> tuple[bool, bool, bool, bool]:
    """``(exact_hadamard, fp32_boundary, procedural_npk, pre_quantized_a)``."""

    value = int(value)
    return (
        bool(value & 1024),
        bool(value & 2048),
        bool(value & 4096),
        bool(value & 8192),
    )


def _decode_dynamic_csf_inline_phase2(value: int) -> bool:
    return bool(int(value) & _DYNAMIC_CSF_INLINE_PHASE2_BIT)


def _decode_dynamic_skip_zero_scatter(value: int) -> bool:
    return bool(int(value) & _DYNAMIC_SKIP_ZERO_SCATTER_BIT)


def _decode_dynamic_split_phase_launch(value: int) -> int:
    return (int(value) >> _DYNAMIC_SPLIT_PHASE_SHIFT) & _DYNAMIC_SPLIT_PHASE_MASK


def _decode_dynamic_precomputed_cta_counts(value: int) -> bool:
    return bool(int(value) & _DYNAMIC_PRECOMPUTED_CTA_COUNTS_BIT)


def _decode_dynamic_split_phase_pdl(value: int) -> bool:
    return bool(int(value) & _DYNAMIC_SPLIT_PHASE_PDL_BIT)


def _decode_dynamic_packed_m32(value: int) -> bool:
    return bool(int(value) & _DYNAMIC_PACKED_M32_BIT)


def _decode_dynamic_w4a8_p1_group_n(value: int) -> int:
    code = (
        int(value) >> _DYNAMIC_W4A8_P1_GROUP_N_SHIFT
    ) & _DYNAMIC_W4A8_P1_GROUP_N_MASK
    if code >= len(_DYNAMIC_W4A8_P1_GROUP_NS):
        raise ValueError(f"reserved dynamic launch_policy w4a8_p1_group_n code {code}")
    return _DYNAMIC_W4A8_P1_GROUP_NS[code]


def _decode_dynamic_w4a8_p2_group_n(value: int) -> int:
    code = (
        int(value) >> _DYNAMIC_W4A8_P2_GROUP_N_SHIFT
    ) & _DYNAMIC_W4A8_P2_GROUP_N_MASK
    if code >= len(_DYNAMIC_W4A8_P2_GROUP_NS):
        raise ValueError(f"reserved dynamic launch_policy w4a8_p2_group_n code {code}")
    return _DYNAMIC_W4A8_P2_GROUP_NS[code]


def _decode_dynamic_w4a8_weight_pack(value: int) -> str:
    return (
        W4A8_WEIGHT_PACK_CANONICAL_PRESPLIT
        if (int(value) & _DYNAMIC_W4A8_CANONICAL_PRESPLIT_BIT)
        else W4A8_WEIGHT_PACK_STANDARD
    )


@torch.library.custom_op(
    "b12x::tp_moe_dynamic_launch",
    # Only caller-owned execution buffers are writable. Marking every operand
    # mutable increments canonical weight/scale versions even though the GPU
    # only reads them, invalidating preparation-time scale metadata.
    mutates_args=(
        "packed_a_view",
        "packed_a_flat",
        "scale_flat",
        "materialized_intermediate",
        "barrier_count",
        "barrier_epoch",
        "pair_head",
        "producers_done_count",
        "all_work_published",
        "task_head",
        "task_tail",
        "task_ready",
        "task_expert",
        "task_m_tile",
        "task_slice_begin",
        "task_slice_count",
        "task_valid_rows",
        "tile_write_count",
        "row_counts",
        "expert_write_rows",
        "expert_tile_base",
        "token_map",
        "token_weights",
        "scatter_output",
    ),
)
def _tp_moe_dynamic_launch_op(
    packed_a_view: torch.Tensor,
    packed_a_flat: torch.Tensor,
    scale_flat: torch.Tensor,
    materialized_intermediate: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    pair_head: torch.Tensor,
    producers_done_count: torch.Tensor,
    all_work_published: torch.Tensor,
    task_head: torch.Tensor,
    task_tail: torch.Tensor,
    task_ready: torch.Tensor,
    task_expert: torch.Tensor,
    task_m_tile: torch.Tensor,
    task_slice_begin: torch.Tensor,
    task_slice_count: torch.Tensor,
    task_valid_rows: torch.Tensor,
    tile_write_count: torch.Tensor,
    row_counts: torch.Tensor,
    expert_write_rows: torch.Tensor,
    expert_tile_base: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_sf: torch.Tensor,
    down_fp4: torch.Tensor,
    down_sf: torch.Tensor,
    sfb_w13_mx: torch.Tensor,
    sfb_down_mx: torch.Tensor,
    w13_residual: torch.Tensor,
    down_residual: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb_rp: torch.Tensor,
    down_rp: torch.Tensor,
    down_sfb_rp: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a: torch.Tensor,
    flat_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    routed_rows: int,
    max_rows: int,
    physical_tiles_capacity: int,
    task_capacity: int,
    topk_ids_are_i32: bool,
    fast_math: bool,
    activation: str,
    quant_mode: str,
    w4a8_repacked: bool,
    share_input_across_experts: bool,
    deterministic_output: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float,
    swiglu_beta: float,
    launch_policy: int,
    planned_num_tokens: int,
) -> None:
    (
        volatile_launch_state,
        external_route_plan_requested,
        planned_tile_m,
        planned_direct_routing,
        w4a8_n64_repacked,
        nvfp4_materialize_intermediate,
        mma_warps,
        policy_max_active_clusters,
    ) = _decode_dynamic_launch_policy(launch_policy)
    (
        trellis_exact_hadamard,
        trellis_fp32_boundary,
        trellis_procedural_npk,
        trellis_pre_quantized_a,
    ) = _decode_dynamic_trellis_policy(launch_policy)
    swiglu_clamp_after_silu = bool(launch_policy & 256)
    prequantized_input = bool(launch_policy & _DYNAMIC_PREQUANTIZED_INPUT_BIT)
    nrv2_rescale_scales = bool(launch_policy & _DYNAMIC_NRV2_RESCALE_SCALES_BIT)
    reserve_sms = (
        launch_policy & _DYNAMIC_RESERVE_SMS_MASK
    ) >> _DYNAMIC_RESERVE_SMS_SHIFT
    w1_prefill_global = w13_residual if nrv2_rescale_scales else None
    w2_prefill_global = down_residual if nrv2_rescale_scales else None
    # torch.library.custom_op caps schemas at 64 arguments; ungated
    # clamped_relu2 never uses swiglu_limit, so it shares that scalar slot.
    if activation == CLAMPED_RELU2:
        relu2_clamp_scale = swiglu_limit
        swiglu_limit = None
    else:
        relu2_clamp_scale = None
    _launch_dynamic_flat(
        packed_a_view=packed_a_view,
        packed_a_flat=packed_a_flat,
        scale_flat=scale_flat,
        materialized_intermediate=materialized_intermediate,
        sfb_w13_mx=sfb_w13_mx,
        sfb_down_mx=sfb_down_mx,
        w13_residual=w13_residual,
        down_residual=down_residual,
        w13_rp=w13_rp,
        w13_sfb_rp=w13_sfb_rp,
        down_rp=down_rp,
        down_sfb_rp=down_sfb_rp,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        pair_head=pair_head,
        producers_done_count=producers_done_count,
        all_work_published=all_work_published,
        task_head=task_head,
        task_tail=task_tail,
        task_ready=task_ready,
        task_expert=task_expert,
        task_m_tile=task_m_tile,
        task_slice_begin=task_slice_begin,
        task_slice_count=task_slice_count,
        task_valid_rows=task_valid_rows,
        tile_write_count=tile_write_count,
        row_counts=row_counts,
        expert_write_rows=expert_write_rows,
        expert_tile_base=expert_tile_base,
        input_gs=input_gs,
        down_input_scale=down_input_scale,
        token_map=token_map,
        token_weights=token_weights,
        w13_fp4=w13_fp4,
        w13_sf=w13_sf,
        down_fp4=down_fp4,
        down_sf=down_sf,
        w1_alpha=w1_alpha,
        w2_alpha=w2_alpha,
        a=a,
        flat_ids=flat_ids,
        flat_weights=flat_weights,
        scatter_output=scatter_output,
        E=E,
        m=m,
        k=k,
        n=n,
        num_topk=num_topk,
        routed_rows=routed_rows,
        max_rows=max_rows,
        physical_tiles_capacity=physical_tiles_capacity,
        task_capacity=task_capacity,
        topk_ids_are_i32=topk_ids_are_i32,
        fast_math=fast_math,
        activation=activation,
        quant_mode=quant_mode,
        w4a8_repacked=w4a8_repacked,
        w4a8_n64_repacked=w4a8_n64_repacked,
        nvfp4_materialize_intermediate=nvfp4_materialize_intermediate,
        raw_routes=bool(launch_policy & _DYNAMIC_RAW_ROUTES_BIT),
        csf_inline_scales=bool(launch_policy & 512),
        csf_inline_phase2=_decode_dynamic_csf_inline_phase2(launch_policy),
        materialized_fc1_cta_budget=3
        if launch_policy & _DYNAMIC_FC1_BUDGET3_BIT
        else 2,
        mma_warps=mma_warps,
        share_input_across_experts=share_input_across_experts,
        prequantized_input=prequantized_input,
        deterministic_output=deterministic_output,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        external_route_plan_requested=external_route_plan_requested,
        policy_max_active_clusters=policy_max_active_clusters,
        volatile_launch_state=volatile_launch_state,
        planned_tile_m=planned_tile_m,
        planned_direct_routing=planned_direct_routing,
        planned_num_tokens=planned_num_tokens,
        reserve_sms=reserve_sms,
        split_phase_launch=_decode_dynamic_split_phase_launch(launch_policy),
        skip_zero_scatter=_decode_dynamic_skip_zero_scatter(launch_policy),
        precomputed_cta_counts=_decode_dynamic_precomputed_cta_counts(launch_policy),
        split_phase_pdl=_decode_dynamic_split_phase_pdl(launch_policy),
        packed_m32=_decode_dynamic_packed_m32(launch_policy),
        w4a8_p1_group_n=_decode_dynamic_w4a8_p1_group_n(launch_policy),
        w4a8_p2_group_n=_decode_dynamic_w4a8_p2_group_n(launch_policy),
        trellis_codebook=(PROCEDURAL_NPK if trellis_procedural_npk else LUT_E4M3),
        trellis_exact_hadamard=bool(trellis_exact_hadamard),
        trellis_fp32_boundary=bool(trellis_fp32_boundary),
        trellis_pre_quantized_a=bool(trellis_pre_quantized_a),
        w1_prefill_global=w1_prefill_global,
        w2_prefill_global=w2_prefill_global,
        w4a8_weight_pack=_decode_dynamic_w4a8_weight_pack(launch_policy),
    )


@_tp_moe_dynamic_launch_op.register_fake
def _tp_moe_dynamic_launch_fake(
    packed_a_view: torch.Tensor,
    packed_a_flat: torch.Tensor,
    scale_flat: torch.Tensor,
    materialized_intermediate: torch.Tensor,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    pair_head: torch.Tensor,
    producers_done_count: torch.Tensor,
    all_work_published: torch.Tensor,
    task_head: torch.Tensor,
    task_tail: torch.Tensor,
    task_ready: torch.Tensor,
    task_expert: torch.Tensor,
    task_m_tile: torch.Tensor,
    task_slice_begin: torch.Tensor,
    task_slice_count: torch.Tensor,
    task_valid_rows: torch.Tensor,
    tile_write_count: torch.Tensor,
    row_counts: torch.Tensor,
    expert_write_rows: torch.Tensor,
    expert_tile_base: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    token_map: torch.Tensor,
    token_weights: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_sf: torch.Tensor,
    down_fp4: torch.Tensor,
    down_sf: torch.Tensor,
    sfb_w13_mx: torch.Tensor,
    sfb_down_mx: torch.Tensor,
    w13_residual: torch.Tensor,
    down_residual: torch.Tensor,
    w13_rp: torch.Tensor,
    w13_sfb_rp: torch.Tensor,
    down_rp: torch.Tensor,
    down_sfb_rp: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a: torch.Tensor,
    flat_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    routed_rows: int,
    max_rows: int,
    physical_tiles_capacity: int,
    task_capacity: int,
    topk_ids_are_i32: bool,
    fast_math: bool,
    activation: str,
    quant_mode: str,
    w4a8_repacked: bool,
    share_input_across_experts: bool,
    deterministic_output: bool,
    swiglu_limit: float | None,
    swiglu_alpha: float,
    swiglu_beta: float,
    launch_policy: int,
    planned_num_tokens: int,
) -> None:
    del launch_policy
    return None


def _launch_dynamic(
    *,
    workspace: TPDynamicWorkspace,
    weights: _WeightViews,
    a: torch.Tensor,
    flat_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    routed_rows: int,
    max_rows: int,
    topk_ids_dtype: torch.dtype,
    fast_math: bool,
    stream,
    activation: str = "silu",
    quant_mode: str = "nvfp4",
    w4a8_prepared: dict | None = None,
    w4a8_n64_repacked: bool = False,
    nvfp4_materialize_intermediate: bool = False,
    csf_inline_scales: tuple | None = None,
    csf_inline_phase2_scales: object | None = None,
    mma_warps: int | None = None,
    materialized_fc1_cta_budget: int = 2,
    share_input_across_experts: bool = False,
    prequantized_input: bool = False,
    prequantized_scales: torch.Tensor | None = None,
    deterministic_output: bool = False,
    raw_routes: bool = False,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    relu2_clamp_scale: float | None = None,
    external_route_plan_requested: bool = False,
    policy_max_active_clusters: int = -1,
    planned_tile_m: int = 128,
    dynamic_route_mode: str = "grouped",
    planned_num_tokens: int | None = None,
    reserve_sms: int = 0,
    split_phase_launch: int = 0,
    skip_zero_scatter: bool = False,
    precomputed_cta_counts: bool = False,
    split_phase_pdl: bool = False,
    packed_m32: bool = False,
    w4a8_p1_group_n: int = 12,
    w4a8_p2_group_n: int = 8,
    trellis_codebook: str = LUT_E4M3,
    trellis_exact_hadamard: bool = False,
    trellis_fp32_boundary: bool = False,
    trellis_pre_quantized_a: bool = False,
    w1_prefill_global: torch.Tensor | None = None,
    w2_prefill_global: torch.Tensor | None = None,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> None:
    del stream
    resolved_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    if dynamic_route_mode not in {"direct", "grouped"}:
        raise ValueError("dynamic_route_mode must be 'direct' or 'grouped'")
    eff_w1_pg = (
        w1_prefill_global
        if w1_prefill_global is not None
        else weights.w1_prefill_global
    )
    eff_w2_pg = (
        w2_prefill_global
        if w2_prefill_global is not None
        else weights.w2_prefill_global
    )
    nrv2_rescale_scales = (
        quant_mode == "nvfp4"
        and weights.w13_fp4.dtype == torch.int32
        and eff_w1_pg is not None
        and eff_w2_pg is not None
    )
    launch_policy = _encode_dynamic_launch_policy(
        volatile_launch_state=workspace.volatile_launch_state,
        external_route_plan_requested=external_route_plan_requested,
        policy_max_active_clusters=policy_max_active_clusters,
        planned_tile_m=planned_tile_m,
        planned_direct_routing=dynamic_route_mode == "direct",
        w4a8_n64_repacked=w4a8_n64_repacked,
        nvfp4_materialize_intermediate=nvfp4_materialize_intermediate,
        csf_inline_scales=csf_inline_scales is not None,
        csf_inline_phase2=(
            csf_inline_scales is None and csf_inline_phase2_scales is not None
        ),
        mma_warps=mma_warps,
        materialized_fc1_cta_budget=materialized_fc1_cta_budget,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        prequantized_input=prequantized_input,
        reserve_sms=reserve_sms,
        split_phase_launch=split_phase_launch,
        skip_zero_scatter=skip_zero_scatter,
        precomputed_cta_counts=precomputed_cta_counts,
        split_phase_pdl=split_phase_pdl,
        packed_m32=packed_m32,
        w4a8_p1_group_n=w4a8_p1_group_n,
        w4a8_p2_group_n=w4a8_p2_group_n,
        trellis_exact_hadamard=trellis_exact_hadamard,
        trellis_fp32_boundary=trellis_fp32_boundary,
        trellis_procedural_npk=(str(trellis_codebook).lower() == PROCEDURAL_NPK),
        trellis_pre_quantized_a=trellis_pre_quantized_a,
        nrv2_rescale_scales=nrv2_rescale_scales,
        w4a8_weight_pack=resolved_pack,
    )
    if raw_routes:
        launch_policy -= _DYNAMIC_RAW_ROUTES_BIT
        raw_slices = (int(n) + _LEVEL_TILE_N - 1) // _LEVEL_TILE_N
        required_route_elems = raw_slices * routed_rows * k
        if workspace.route_output.dtype != torch.float32:
            raise RuntimeError(
                "raw-route dynamic launch requires FP32 route_output storage, "
                f"got {workspace.route_output.dtype}"
            )
        if workspace.route_output.numel() < required_route_elems:
            raise RuntimeError(
                "raw-route dynamic launch exceeds the planned route-output "
                f"capacity: need {required_route_elems} elements, got "
                f"{workspace.route_output.numel()}"
            )
    if trellis_pre_quantized_a:
        # The kernel runs no FC1 activation producer in this mode: the prepared
        # input boundary writes the A operand bytes directly into the arena
        # views (one E4M3 byte per hidden channel in the native K32 permutation
        # and one UE8M0 byte per K32 block, at token rows 0..m-1).
        boundary = None if w4a8_prepared is None else w4a8_prepared.get("boundary")
        if boundary is None:
            raise RuntimeError(
                "trellis_pre_quantized_a requires the prepared TrellisMX "
                "boundary (the launch has no A producer to fall back on)"
            )
        payload_flat = workspace.packed_a_flat
        scale_flat_storage = workspace.scale_flat
        if payload_flat.numel() < m * k or scale_flat_storage.numel() < m * (k // 32):
            raise RuntimeError(
                "prepared A operands exceed the planned packed-input capacity"
            )
        payload_view = payload_flat[: m * k].view(m, k)
        scale_view = scale_flat_storage[: m * (k // 32)].view(m, k // 32)
        payload, scales = boundary.input_boundary_quantized(
            a, out_payload=payload_view, out_scales=scale_view
        )
        if tuple(payload.shape) != (m, k) or payload.dtype != torch.uint8:
            raise RuntimeError(
                f"prepared A payload must be uint8 {(m, k)}; got "
                f"{payload.dtype} {tuple(payload.shape)}"
            )
        if tuple(scales.shape) != (m, k // 32) or scales.dtype != torch.uint8:
            raise RuntimeError(
                f"prepared A scales must be uint8 {(m, k // 32)}; got "
                f"{scales.dtype} {tuple(scales.shape)}"
            )
        if payload.data_ptr() != payload_view.data_ptr():
            payload_view.copy_(payload)
        if scales.data_ptr() != scale_view.data_ptr():
            scale_view.copy_(scales)
    if deterministic_output and workspace.route_output.numel() < routed_rows * k:
        raise RuntimeError(
            "deterministic dynamic launch exceeds the planned route-output "
            f"capacity: need {routed_rows * k} elements, got "
            f"{workspace.route_output.numel()}"
        )
    fp32_atomic_output = (
        not raw_routes and workspace.route_output.dtype == torch.float32
    )
    if fp32_atomic_output and not (
        _m1_fp32_atomic_eligible(
            "dynamic",
            quant_mode,
            activation,
            "nrv2" if weights.w13_fp4.dtype == torch.int32 else "modelopt_nvfp4",
            routed_rows,
            num_topk,
            deterministic_output,
            nvfp4_materialize_intermediate,
        )
        and m == 1
        and workspace.routed_rows_capacity == num_topk
        and csf_inline_scales is None
        and workspace.route_output.shape == (1, k)
        and scatter_output.dtype == torch.bfloat16
    ):
        raise ValueError("FP32 atomic scratch requires a planned M1 NVFP4 ReLU2 launch")
    kernel_output = (
        workspace.route_output
        if deterministic_output or raw_routes or fp32_atomic_output
        else scatter_output
    )
    w4a8_repacked = w4a8_prepared is not None
    w13_rp = w4a8_prepared["w13_rp"] if w4a8_repacked else workspace.row_counts
    w13_sfb_rp = w4a8_prepared["w13_sfb"] if w4a8_repacked else workspace.row_counts
    down_rp = w4a8_prepared["w2_rp"] if w4a8_repacked else workspace.row_counts
    down_sfb_rp = w4a8_prepared["w2_sfb"] if w4a8_repacked else workspace.row_counts
    dynamic_w13_sf = (
        weights.w13_up_sf if weights.w13_up_sf is not None else weights.w13_sf
    )
    dynamic_w13_gate_sf = (
        weights.w13_gate_sf if weights.w13_gate_sf is not None else weights.sfb_w13_mx
    )
    dynamic_down_fp4 = (
        weights.dynamic_down_fp4
        if weights.dynamic_down_fp4 is not None
        else weights.down_fp4
    )
    dynamic_down_sf = (
        weights.dynamic_down_sf
        if weights.dynamic_down_sf is not None
        else weights.down_sf
    )
    if csf_inline_scales is not None:
        dynamic_w13_sf, dynamic_down_sf = (p.storage for p in csf_inline_scales)
        if w4a8_repacked:
            w13_sfb_rp, down_sfb_rp = dynamic_w13_sf, dynamic_down_sf
    elif csf_inline_phase2_scales is not None:
        dynamic_down_sf = csf_inline_phase2_scales.storage
        if w4a8_repacked:
            down_sfb_rp = dynamic_down_sf
    sfb_down_mx = weights.sfb_down_mx
    launch_packed_a_flat = workspace.packed_a_flat
    launch_scale_flat = (
        prequantized_scales.view(torch.uint8)
        if prequantized_input
        else workspace.scale_flat
    )
    if activation == CLAMPED_RELU2 and swiglu_limit is not None:
        raise ValueError("swiglu_limit is not supported with clamped_relu2 activation")
    torch.ops.b12x.tp_moe_dynamic_launch(
        workspace.packed_a_view,
        launch_packed_a_flat,
        launch_scale_flat,
        workspace.materialized_intermediate,
        workspace.barrier_count,
        workspace.barrier_epoch,
        workspace.pair_head,
        workspace.producers_done_count,
        workspace.all_work_published,
        workspace.task_head,
        workspace.task_tail,
        workspace.task_ready,
        workspace.task_expert,
        workspace.task_m_tile,
        workspace.task_slice_begin,
        workspace.task_slice_count,
        workspace.task_valid_rows,
        workspace.tile_write_count,
        workspace.row_counts,
        workspace.expert_write_rows,
        workspace.expert_tile_base,
        workspace.input_gs,
        workspace.down_input_scale,
        workspace.token_map,
        workspace.token_weights,
        weights.w13_fp4,
        dynamic_w13_sf,
        dynamic_down_fp4,
        dynamic_down_sf,
        dynamic_w13_gate_sf
        if dynamic_w13_gate_sf is not None
        else workspace.row_counts,
        sfb_down_mx if sfb_down_mx is not None else workspace.row_counts,
        eff_w1_pg
        if nrv2_rescale_scales
        else (
            weights.w13_residual
            if weights.w13_residual is not None
            else workspace.row_counts
        ),
        eff_w2_pg
        if nrv2_rescale_scales
        else (
            weights.down_residual
            if weights.down_residual is not None
            else workspace.row_counts
        ),
        w13_rp,
        w13_sfb_rp,
        down_rp,
        down_sfb_rp,
        weights.w1_alpha,
        weights.w2_alpha,
        a,
        flat_ids,
        flat_weights,
        kernel_output,
        E,
        m,
        k,
        n,
        num_topk,
        routed_rows,
        max_rows,
        workspace.physical_tiles_capacity,
        workspace.task_capacity,
        topk_ids_dtype == torch.int32,
        bool(fast_math),
        activation,
        quant_mode,
        w4a8_repacked,
        bool(share_input_across_experts),
        bool(deterministic_output),
        relu2_clamp_scale if activation == CLAMPED_RELU2 else swiglu_limit,
        float(swiglu_alpha),
        float(swiglu_beta),
        launch_policy,
        m if planned_num_tokens is None else planned_num_tokens,
    )

    if fp32_atomic_output:
        scatter_output.copy_(kernel_output[:m])


def _launch_raw_route_sum(parts, ids, output, routes, experts, intermediate, tile_n):
    _raw_route_sum_op(
        parts, ids, output, routes, experts, (intermediate + tile_n - 1) // tile_n
    )


@torch.library.custom_op("b12x::moe_raw_route_sum", mutates_args=("output",))
def _raw_route_sum_op(
    parts: torch.Tensor,
    ids: torch.Tensor,
    output: torch.Tensor,
    routes: int,
    experts: int,
    slices: int,
) -> None:
    from b12x.moe._shared.kernels.raw_route_sum import compile_raw_route_sum

    if (
        parts.device.type != "cuda"
        or parts.dtype != torch.float32
        or output.dtype != torch.bfloat16
        or ids.dtype not in (torch.int32, torch.int64)
        or any(t.device != parts.device or not t.is_contiguous() for t in (ids, output))
        or not parts.is_contiguous()
        or routes < 0
        or experts <= 0
        or slices <= 0
        or ids.numel() < routes
        or output.numel() != routes * output.shape[-1]
    ):
        raise ValueError(
            "raw route reduction requires contiguous FP32 partials, integer IDs and BF16 output"
        )
    if parts.numel() < slices * routes * output.shape[-1]:
        raise ValueError(
            "raw route partial storage is smaller than its reduction geometry"
        )
    compile_raw_route_sum(parts.device.index, output.shape[-1], slices, ids.dtype)(
        parts,
        ids,
        output,
        routes,
        experts,
    )


@_raw_route_sum_op.register_fake
def _raw_route_sum_fake(parts, ids, output, routes, experts, slices) -> None:
    return None


def _launch_dynamic_topk_sum(
    *,
    route_output: torch.Tensor,
    output: torch.Tensor,
    m: int,
    num_topk: int,
    k: int,
    route_expert_ids: torch.Tensor,
    stream,
) -> None:
    del stream
    _dynamic_topk_sum_op(route_output, output, m, num_topk, k, route_expert_ids)


@torch.library.custom_op("b12x::moe_route_sum", mutates_args=("output",))
def _dynamic_topk_sum_op(
    route_output: torch.Tensor,
    output: torch.Tensor,
    m: int,
    num_topk: int,
    k: int,
    route_expert_ids: torch.Tensor,
) -> None:
    if route_output.numel() < m * num_topk * k:
        raise RuntimeError(
            "top-k reduction exceeds the planned route-output capacity: "
            f"need {m * num_topk * k} elements, got {route_output.numel()}"
        )
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import compile_w4a16_topk_sum

    element_dtype = _w4a16_element_dtype(route_output.dtype)
    # Dynamic kernels write router-weighted routes: an unweighted sum.
    launcher = compile_w4a16_topk_sum(
        m=m,
        topk=num_topk,
        hidden_size=k,
        element_dtype=element_dtype,
        float32_output=output.dtype == torch.float32,
        apply_topk_weights=False,
        route_ids_dtype=route_expert_ids.dtype,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
        _w4a16_topk_sum_launch_flat,
    )

    _w4a16_topk_sum_launch_flat(
        route_output,
        output,
        m,
        num_topk,
        k,
        element_dtype,
        int(current_cuda_stream()),
        route_expert_ids=route_expert_ids,
        launcher=launcher,
    )


@_dynamic_topk_sum_op.register_fake
def _dynamic_topk_sum_fake(
    route_output, output, m, num_topk, k, route_expert_ids
) -> None:
    pass


def _launch_compact_micro_flat(
    *,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    micro_intermediate: torch.Tensor,
    w1_storage: torch.Tensor,
    w1_scale_storage: torch.Tensor,
    w2_storage: torch.Tensor,
    w2_scale_storage: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a: torch.Tensor,
    launch_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    fast_math: bool,
    share_input_across_experts: bool,
    share_expert_scales: bool,
    activation: str,
    quant_mode: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    swiglu_alpha: float,
    swiglu_beta: float,
    volatile_launch_state: bool,
    reserve_sms: int = 0,
    w1_prefill_global: torch.Tensor | None = None,
    w2_prefill_global: torch.Tensor | None = None,
    relu2_clamp_scale: float | None = None,
) -> None:
    quant_mode = _normalize_quant_mode(quant_mode)
    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)
    micro_cls = activation_spec.micro_kernel_cls
    # The QMMA tiny-decode band never reaches the compact op, so a w4a8_mx
    # arrival here is the trellis-native micro path: w1_storage is the
    # projection-major payload, w1_scale_storage carries the per-expert
    # boundary rotations, and the trellis geometry is recovered from the
    # operand extents.
    w4a8_trellis = quant_mode == "w4a8_mx"
    trellis_bits = 0
    trellis_intermediate_hadamard = False
    trellis_lut = None
    trellis_rotations = None
    if w4a8_trellis:
        window_words = 2 * weight_E * (k // 16) * (n // 16) * 32
        trellis_bits = w1_storage.numel() // window_words
        if (
            trellis_bits not in (2, 3, 4)
            or trellis_bits * window_words != w1_storage.numel()
        ):
            raise RuntimeError(
                "w4a8 trellis payload extent does not match the launch "
                f"shape (E={weight_E}, k={k}, n={n}, "
                f"payload_bytes={w1_storage.numel()})"
            )
        rot_elems = w1_scale_storage.numel()
        if rot_elems == weight_E * 6 * n:
            trellis_intermediate_hadamard = True
        elif rot_elems != weight_E * 3 * n:
            raise RuntimeError(
                "w4a8 trellis rotation extent must be E*3n or E*6n fp16 "
                f"values, got {rot_elems} for E={weight_E}, n={n}"
            )
        from b12x.moe._shared.kernels.w4a16.kernel.config import (
            _trellis256_execution_lut,
        )

        trellis_lut = _trellis256_execution_lut(a.device, LUT_E4M3)
        trellis_rotations = w1_scale_storage
    # The split path is opt-in until it matches W4A8 residual-scale numerics.
    use_native_nvfp4_split = (
        quant_mode == "w4a8_nvfp4"
        and 1 <= m <= 8
        and activation == "silu"
        and os.environ.get("B12X_NVFP4_SPLIT_DECODE", "0") != "0"
    )
    if use_native_nvfp4_split:
        # Preserve the ModelOpt NVFP4 representation and scalar math exactly.
        # Stream order supplies the FC1->FC2 dependency, so the 188-CTA
        # resident-grid barrier in the fused decode body is unnecessary.
        for phase in (1, 2):
            compiled, grid_x = _get_micro_kernel(
                weight_E,
                m,
                k,
                n,
                num_topk,
                topk_ids_dtype=launch_ids.dtype,
                fast_math=fast_math,
                share_input_across_experts=share_input_across_experts,
                share_expert_scales=share_expert_scales,
                single_token=True,
                activation=activation,
                device=a.device,
                quant_mode=quant_mode,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                compile_time_phase=phase,
                reserve_sms=reserve_sms,
            )
            split_block_dim = (
                _DIRECT_MICRO_BLOCK_DIM // 2
                if phase == 2 and m == 1
                else _DIRECT_MICRO_BLOCK_DIM
            )
            if not _compiled_direct_micro_accepts_block_dim(compiled, split_block_dim):
                raise RuntimeError(
                    "compiled split NVFP4 micro MoE kernel cannot launch"
                )
            micro_cls.launch(
                compiled,
                x=a,
                w1_fp4=w1_storage,
                w1_blockscale=w1_scale_storage,
                w1_alphas=w1_alpha,
                a1_gscale=input_gs,
                a2_gscale=down_input_scale,
                inter_fp32=micro_intermediate,
                w2_fp4=w2_storage,
                w2_blockscale=w2_scale_storage,
                w2_alphas=w2_alpha,
                topk_ids=launch_ids.view(m, num_topk),
                topk_weights=flat_weights.view(m, num_topk),
                out=scatter_output,
                barrier_count=barrier_count,
                barrier_epoch=barrier_epoch,
                m=m,
                grid_x=grid_x,
                cooperative=False,
            )
        return
    compiled, grid_x = _get_micro_kernel(
        weight_E,
        m,
        k,
        n,
        num_topk,
        topk_ids_dtype=launch_ids.dtype,
        fast_math=fast_math,
        share_input_across_experts=share_input_across_experts,
        share_expert_scales=share_expert_scales,
        single_token=(m == 1),
        activation=activation,
        device=a.device,
        quant_mode=quant_mode,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        weight_layout=(
            "trellis_t256"
            if w4a8_trellis
            else "nrv2"
            if quant_mode == "nvfp4" and w1_storage.dtype == torch.int32
            else None
        ),
        nrv2_rescale_scales=(
            quant_mode == "nvfp4"
            and w1_storage.dtype == torch.int32
            and w1_prefill_global is not None
        ),
        trellis_bits=trellis_bits,
        trellis_intermediate_hadamard=trellis_intermediate_hadamard,
        reserve_sms=reserve_sms,
    )
    if not _compiled_direct_micro_accepts_block_dim(
        compiled,
        _DIRECT_MICRO_BLOCK_DIM,
    ):
        raise RuntimeError("compiled direct micro MoE kernel cannot launch")
    if volatile_launch_state:
        _zero_launch_control(barrier_count, barrier_epoch)
    micro_cls.launch(
        compiled,
        x=a,
        w1_fp4=w1_storage,
        w1_blockscale=w1_scale_storage,
        w1_alphas=w1_alpha,
        a1_gscale=input_gs,
        a2_gscale=down_input_scale,
        inter_fp32=micro_intermediate,
        w2_fp4=w2_storage,
        w2_blockscale=w2_scale_storage,
        w2_alphas=w2_alpha,
        topk_ids=launch_ids.view(m, num_topk),
        topk_weights=flat_weights.view(m, num_topk),
        out=scatter_output,
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        m=m,
        grid_x=grid_x,
        trellis_lut=trellis_lut,
        trellis_rotations=trellis_rotations,
        w1_prefill_global=w1_prefill_global,
        w2_prefill_global=w2_prefill_global,
        cooperative=True,
    )


def _tiny_decode_enabled() -> bool:
    # Default on; B12X_W4A8_TINY_DECODE=0 is the kill switch.
    return os.environ.get("B12X_W4A8_TINY_DECODE", "1") != "0"


def _tiny_decode_supports(
    *,
    num_tokens: int,
    k: int,
    n: int,
    activation: str,
    relu2_clamp_scale: object = None,
    num_experts: int | None = None,
) -> bool:
    from b12x.moe._shared.kernels.tiny_decode import tiny_decode_max_tokens

    # The rp storage is ceil-tiled with zero-filled tails, and the tiny FC2
    # bounds its intermediate loads by the logical n, so any 32-aligned shard
    # works (e.g. 352 from GLM 2048/TP6, 192 from DS4-Pro 3072/TP16).
    max_tokens = tiny_decode_max_tokens(activation, num_experts)
    if not (1 <= num_tokens <= max_tokens and k % 256 == 0 and n % 32 == 0):
        return False
    if activation == "silu":
        return (k // 128) % 4 == 0
    if activation == CLAMPED_RELU2:
        # FC2 packs activated intermediates in FP16 ([0, scale^2]); bounding
        # scale <= 200 keeps scale^2 <= 40000 well within finite FP16 range.
        return (
            not isinstance(relu2_clamp_scale, bool)
            and isinstance(relu2_clamp_scale, (int, float))
            and math.isfinite(float(relu2_clamp_scale))
            and 0.0 < float(relu2_clamp_scale) <= 200.0
        )
    return False


def _tiny_decode_swiglu_supported(
    *,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: object = None,
    swiglu_beta: object = None,
) -> bool:
    # tiny_decode specializes swiglu_limit (pre-SiLU gate/up clamp) at compile
    # time, but implements neither post-SiLU clamping nor SwiGLU alpha/beta.
    # Unset and identity values (alpha 1, beta 0) are plain SiLU-GLU.
    return (
        not swiglu_clamp_after_silu
        and (swiglu_alpha is None or swiglu_alpha == 1.0)
        and (swiglu_beta is None or swiglu_beta == 0.0)
    )


_TINY_DECODE_KERNEL_CACHE: dict = {}
register_program_cache(_TINY_DECODE_KERNEL_CACHE)


def _get_tiny_decode_kernel(
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    *,
    device: torch.device | None = None,
    topk_ids_dtype: torch.dtype = torch.int32,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    relu2_clamp_scale: float | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    use_pdl: bool | None = None,
):
    from b12x.moe._shared.kernels.tiny_decode import (
        MoETinyDecodeKernelBackendPhase1,
        MoETinyDecodeKernelBackendPhase2,
    )

    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    resolved_pdl = (
        sm120_consumer_pdl_enabled(device, default=True)
        if use_pdl is None
        else bool(use_pdl)
    )
    if topk_ids_dtype not in (torch.int32, torch.int64):
        raise TypeError("tiny decode expert IDs must be int32 or int64")
    ids_type = cutlass.Int32 if topk_ids_dtype == torch.int32 else cutlass.Int64
    compiled_phases = []
    # Only FC2 applies the activation, so only phase 2 specializes the clamp.
    for kernel in (
        MoETinyDecodeKernelBackendPhase1(
            activation=activation,
            weight_pack=resolved_pack,
            use_pdl=resolved_pdl,
        ),
        MoETinyDecodeKernelBackendPhase2(
            activation=activation,
            swiglu_limit=swiglu_limit,
            relu2_clamp_scale=relu2_clamp_scale,
            weight_pack=resolved_pack,
            use_pdl=resolved_pdl,
        ),
    ):
        kernel.configure(m, k, n, num_topk, weight_E, device=device)
        cache_key = ("tiny_decode", str(topk_ids_dtype)) + kernel.__cache_key__
        cached = None if planning() else _TINY_DECODE_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            compiled_phases.append(cached)
            continue

        def dummy(dt, align=16):
            return make_ptr(dt, 16, cute.AddressSpace.gmem, assumed_align=align)

        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=cache_key
        )
        compiled = b12x_compile(
            kernel,
            dummy(cutlass.BFloat16),
            dummy(cutlass.Uint8),
            dummy(cutlass.Uint8),
            dummy(cutlass.Float32),
            dummy(cutlass.Uint8),
            dummy(cutlass.Uint8),
            dummy(ids_type, 16 if topk_ids_dtype == torch.int32 else 8),
            dummy(cutlass.Float32),
            dummy(cutlass.BFloat16),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "integration.tp_moe.tiny_decode",
                4,
                cache_key,
            ),
        )
        tag_compiled_w4a8_weight_pack(compiled, resolved_pack)
        if not planning():
            _TINY_DECODE_KERNEL_CACHE[cache_key] = compiled
        compiled_phases.append(compiled)
    return compiled_phases[0], compiled_phases[1]


def _launch_tiny_decode_flat(
    *,
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    micro_intermediate: torch.Tensor,
    w1_storage: torch.Tensor,
    w1_scale_storage: torch.Tensor,
    w2_storage: torch.Tensor,
    w2_scale_storage: torch.Tensor,
    a: torch.Tensor,
    launch_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    relu2_clamp_scale: float | None = None,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
) -> None:
    from b12x.moe._shared.kernels.tiny_decode import (
        MoETinyDecodeKernelBackend,
    )

    del barrier_count, barrier_epoch
    resolved_pack = normalize_w4a8_weight_pack(weight_pack)
    compiled_fc1, compiled_fc2 = _get_tiny_decode_kernel(
        weight_E,
        m,
        k,
        n,
        num_topk,
        device=a.device,
        topk_ids_dtype=launch_ids.dtype,
        activation=activation,
        swiglu_limit=swiglu_limit,
        relu2_clamp_scale=relu2_clamp_scale,
        weight_pack=resolved_pack,
    )
    rt = m * num_topk
    inter_stride = n if activation == CLAMPED_RELU2 else 2 * n
    inter = micro_intermediate.view(torch.float32).reshape(-1)[: rt * inter_stride]
    MoETinyDecodeKernelBackend.launch(
        compiled_fc1,
        compiled_fc2,
        x=a.reshape(-1),
        w13_rp=w1_storage,
        sfb13=w1_scale_storage,
        inter_fp32=inter,
        w2_rp=w2_storage,
        sfb2=w2_scale_storage,
        topk_ids=launch_ids,
        topk_weights=flat_weights,
        out=scatter_output.reshape(-1),
        weight_pack=resolved_pack,
    )


@torch.library.custom_op(
    "b12x::tp_moe_tiny_decode_launch",
    mutates_args="unknown",
)
def _tp_moe_tiny_decode_launch_op(
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    micro_intermediate: torch.Tensor,
    w1_storage: torch.Tensor,
    w1_scale_storage: torch.Tensor,
    w2_storage: torch.Tensor,
    w2_scale_storage: torch.Tensor,
    a: torch.Tensor,
    launch_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    swiglu_limit: float | None,
    volatile_launch_state: bool,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    activation: str = "silu",
    relu2_clamp_scale: float | None = None,
) -> None:
    del volatile_launch_state
    _launch_tiny_decode_flat(
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        micro_intermediate=micro_intermediate,
        w1_storage=w1_storage,
        w1_scale_storage=w1_scale_storage,
        w2_storage=w2_storage,
        w2_scale_storage=w2_scale_storage,
        a=a,
        launch_ids=launch_ids,
        flat_weights=flat_weights,
        scatter_output=scatter_output,
        weight_E=weight_E,
        m=m,
        k=k,
        n=n,
        num_topk=num_topk,
        activation=activation,
        swiglu_limit=swiglu_limit,
        relu2_clamp_scale=relu2_clamp_scale,
        weight_pack=weight_pack,
    )


@_tp_moe_tiny_decode_launch_op.register_fake
def _tp_moe_tiny_decode_launch_fake(
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    micro_intermediate: torch.Tensor,
    w1_storage: torch.Tensor,
    w1_scale_storage: torch.Tensor,
    w2_storage: torch.Tensor,
    w2_scale_storage: torch.Tensor,
    a: torch.Tensor,
    launch_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    swiglu_limit: float | None,
    volatile_launch_state: bool,
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    activation: str = "silu",
    relu2_clamp_scale: float | None = None,
) -> None:
    return None


@torch.library.custom_op(
    "b12x::tp_moe_compact_micro_launch",
    # Decode must not invalidate immutable scale metadata used by prefill.
    mutates_args=(
        "barrier_count",
        "barrier_epoch",
        "micro_intermediate",
        "scatter_output",
    ),
)
def _tp_moe_compact_micro_launch_op(
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    micro_intermediate: torch.Tensor,
    w1_storage: torch.Tensor,
    w1_scale_storage: torch.Tensor,
    w2_storage: torch.Tensor,
    w2_scale_storage: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a: torch.Tensor,
    launch_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    fast_math: bool,
    share_input_across_experts: bool,
    share_expert_scales: bool,
    activation: str,
    quant_mode: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    swiglu_alpha: float,
    swiglu_beta: float,
    volatile_launch_state: bool,
    reserve_sms: int = 0,
    w1_prefill_global: torch.Tensor | None = None,
    w2_prefill_global: torch.Tensor | None = None,
    relu2_clamp_scale: float | None = None,
) -> None:
    _launch_compact_micro_flat(
        barrier_count=barrier_count,
        barrier_epoch=barrier_epoch,
        micro_intermediate=micro_intermediate,
        w1_storage=w1_storage,
        w1_scale_storage=w1_scale_storage,
        w2_storage=w2_storage,
        w2_scale_storage=w2_scale_storage,
        w1_alpha=w1_alpha,
        w2_alpha=w2_alpha,
        a=a,
        launch_ids=launch_ids,
        flat_weights=flat_weights,
        input_gs=input_gs,
        down_input_scale=down_input_scale,
        scatter_output=scatter_output,
        weight_E=weight_E,
        m=m,
        k=k,
        n=n,
        num_topk=num_topk,
        fast_math=fast_math,
        share_input_across_experts=share_input_across_experts,
        share_expert_scales=share_expert_scales,
        activation=activation,
        quant_mode=quant_mode,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        volatile_launch_state=volatile_launch_state,
        reserve_sms=reserve_sms,
        w1_prefill_global=w1_prefill_global,
        w2_prefill_global=w2_prefill_global,
        relu2_clamp_scale=relu2_clamp_scale,
    )


@_tp_moe_compact_micro_launch_op.register_fake
def _tp_moe_compact_micro_launch_fake(
    barrier_count: torch.Tensor,
    barrier_epoch: torch.Tensor,
    micro_intermediate: torch.Tensor,
    w1_storage: torch.Tensor,
    w1_scale_storage: torch.Tensor,
    w2_storage: torch.Tensor,
    w2_scale_storage: torch.Tensor,
    w1_alpha: torch.Tensor,
    w2_alpha: torch.Tensor,
    a: torch.Tensor,
    launch_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    fast_math: bool,
    share_input_across_experts: bool,
    share_expert_scales: bool,
    activation: str,
    quant_mode: str,
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool,
    swiglu_alpha: float,
    swiglu_beta: float,
    volatile_launch_state: bool,
    reserve_sms: int = 0,
    w1_prefill_global: torch.Tensor | None = None,
    w2_prefill_global: torch.Tensor | None = None,
    relu2_clamp_scale: float | None = None,
) -> None:
    del w1_prefill_global, w2_prefill_global, relu2_clamp_scale
    return None


def _launch_micro(
    *,
    workspace: TPMicroWorkspace,
    weights: _WeightViews,
    a: torch.Tensor,
    flat_ids: torch.Tensor,
    flat_weights: torch.Tensor,
    input_gs: torch.Tensor,
    down_input_scale: torch.Tensor,
    scatter_output: torch.Tensor,
    weight_E: int,
    m: int,
    k: int,
    n: int,
    num_topk: int,
    routed_rows: int,
    topk_ids_dtype: torch.dtype,
    fast_math: bool,
    stream,
    share_input_across_experts: bool = False,
    share_expert_scales: bool = False,
    activation: str = "silu",
    quant_mode: str = "nvfp4",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float = 1.0,
    swiglu_beta: float = 0.0,
    relu2_clamp_scale: float | None = None,
    unit_scale_contract: bool = False,
    w4a8_trellis: bool = False,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    reserve_sms: int = 0,
) -> None:
    del stream, unit_scale_contract
    quant_mode = _normalize_quant_mode(quant_mode)
    if quant_mode == "w4a8_mx" and not w4a8_trellis:
        # The w4a8_mx tiny band reaches the compact family only via the
        # tiny_decode resolve gate; its weights are N256/K128-repacked,
        # which direct-micro cannot read.
        launch_ids = flat_ids
        torch.ops.b12x.tp_moe_tiny_decode_launch(
            workspace.barrier_count,
            workspace.barrier_epoch,
            workspace.micro_intermediate,
            weights.w1_storage,
            weights.w1_scale_storage,
            weights.w2_storage,
            weights.w2_scale_storage,
            a,
            launch_ids,
            flat_weights,
            scatter_output,
            weight_E,
            m,
            k,
            n,
            num_topk,
            swiglu_limit,
            workspace.volatile_launch_state,
            normalize_w4a8_weight_pack(w4a8_weight_pack),
            activation,
            relu2_clamp_scale,
        )
        return
    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)
    micro_cls = activation_spec.micro_kernel_cls
    del routed_rows, topk_ids_dtype
    # The trellis band is gated on the shared backend's shape predicate:
    # activation wrappers such as SiTU keep is_supported False to hold the
    # nvfp4-family compact path closed while serving the trellis arm.
    shape_supported = (
        MoEMicroKernelBackend.is_supported if w4a8_trellis else micro_cls.is_supported
    )
    use_micro_direct = (
        quant_mode == "nvfp4" or _is_w4a8_quant_mode(quant_mode)
    ) and shape_supported(
        m=m,
        k=k,
        n=n,
        num_topk=num_topk,
        weight_E=weight_E,
    )
    # _resolve_workspace_layout routes unsupported shapes to dynamic, so a
    # micro workspace must always be able to run its bound shape.
    if not use_micro_direct:
        raise RuntimeError(
            "compact MoE workspace reached with a shape direct-micro cannot run "
            f"(m={m}, k={k}, n={n}, num_topk={num_topk}); such shapes must route "
            "to the dynamic backend (see _resolve_workspace_layout)."
        )
    if flat_ids.dtype == torch.int32 and flat_ids.is_contiguous():
        launch_ids = flat_ids
    else:
        launch_ids = workspace.compact_topk_ids[: flat_ids.numel()]
        launch_ids.copy_(flat_ids.to(torch.int32))
    torch.ops.b12x.tp_moe_compact_micro_launch(
        workspace.barrier_count,
        workspace.barrier_epoch,
        workspace.micro_intermediate,
        weights.w1_storage,
        weights.w1_scale_storage,
        weights.w2_storage,
        weights.w2_scale_storage,
        weights.w1_alpha,
        weights.w2_alpha,
        a,
        launch_ids,
        flat_weights,
        input_gs,
        down_input_scale,
        scatter_output,
        weight_E,
        m,
        k,
        n,
        num_topk,
        bool(fast_math),
        bool(share_input_across_experts),
        bool(share_expert_scales),
        activation,
        quant_mode,
        swiglu_limit,
        swiglu_clamp_after_silu,
        float(swiglu_alpha),
        float(swiglu_beta),
        workspace.volatile_launch_state,
        int(reserve_sms),
        weights.w1_prefill_global,
        weights.w2_prefill_global,
        relu2_clamp_scale,
    )


def _require_binding_field(binding: TPMoEFP4Binding, field_name: str):
    value = getattr(binding, field_name)
    if value is None:
        raise RuntimeError(f"TP MoE FP4 binding is missing {field_name}")
    return value


def _finalize_trellis_output(
    binding: TPMoEFP4Binding, result: torch.Tensor
) -> torch.Tensor:
    target = binding.output_cast_target
    if target is None:
        return result
    target.copy_(result)
    return target


#: GLM-5.3 ``silu-cap10``; the small-M arm and the P8 runtime hard-code it.
_TRELLISMX_SWIGLU_LIMIT = 10.0


def _trellismx_smallm_request(max_tokens: int | None) -> int:
    """Validate the plan's ``smallm_max_tokens`` declaration.

    ``None`` takes the declared default, the small-M module's
    ``SMALLM_MAX_TOKENS`` (16, the release runtime's direct limit); ``0`` hands
    every m to the grouped arm. The arm's boundary and fused launches are
    compiled per token count over 1..``SMALLM_MAX_TOKENS``, so a larger value
    names a program that does not exist.
    """

    from b12x.moe._shared.kernels.trellismx_smallm import SMALLM_MAX_TOKENS

    if max_tokens is None:
        return int(SMALLM_MAX_TOKENS)
    if type(max_tokens) is not int:
        raise TypeError(
            f"smallm_max_tokens must be an integer or None; got {type(max_tokens).__name__}"
        )
    if not 0 <= max_tokens <= SMALLM_MAX_TOKENS:
        raise ValueError(
            f"smallm_max_tokens must be 0 (grouped arm only) or 1.."
            f"{SMALLM_MAX_TOKENS}; got {max_tokens}"
        )
    return int(max_tokens)


def _trellismx_smallm_policy(
    experts: "B12XFP4ExpertWeights",
    *,
    fast_math: bool | None,
    max_tokens: int | None = None,
) -> tuple[bool, int]:
    """``(enabled, limit)``: whether m <= ``limit`` takes the small-M arm.

    ``limit`` is the plan's declared ``smallm_max_tokens``
    (``_trellismx_smallm_request``: 16 unless the declaration says otherwise,
    0 to hand every m to the grouped arm). ``plan_execution`` resolves this once
    and keeps it in the plan's controls; discovery compiles from those controls
    and every binding the prepared plan makes carries them
    (``TPMoEFP4Binding.trellismx_smallm_tokens``), which dispatch consumes. Only
    a hand-constructed binding (no plan stamped it) has dispatch call this, and
    it resolves the declared default. The grouped arm serves every m instead when
    the bundle's scale bytes would make the arm's fp16 weight-scale product
    inexact, or when the call requires exact math: the small-M arm is compiled
    with fast math only.
    """

    limit = _trellismx_smallm_request(max_tokens)
    record = getattr(getattr(experts, "representation", None), "value", None)
    exact = bool(getattr(record, "smallm_exact_scales", False))
    fast = _FAST_MATH_DEFAULT if fast_math is None else bool(fast_math)
    return bool(limit) and exact and fast, limit


def _trellismx_smallm_tokens(policy: tuple[bool, int]) -> int:
    """The largest m the small-M arm serves under ``policy`` (0: none)."""

    enabled, limit = policy
    return int(limit) if enabled else 0


def _trellismx_smallm_limit(binding: TPMoEFP4Binding) -> int:
    """The largest m this binding sends to the small-M arm (0: none).

    The decision of the plan that made the binding when it carries one (a raw
    scratch plan's declared ``smallm_tokens`` included), so dispatch runs
    exactly the arm that plan sized and compiled for.
    """

    stored = binding.trellismx_smallm_tokens
    if stored is not None:
        return int(stored)
    return _trellismx_smallm_tokens(
        _trellismx_smallm_policy(binding.experts, fast_math=binding.fast_math)
    )


def _on_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda


def _require_unpacked_trellismx_fallback(record: _PreparedW4A8TrellisWeights) -> None:
    """Reject non-P8 TrellisMX fallback on per-expert streams, unsupported alphabets, or packed P8 storage."""

    if (
        getattr(record, "per_expert_rates", False)
        or record.w13.ndim != 5
        or record.w2.ndim != 4
    ):
        raise ValueError(
            "non-P8 TrellisMX fallback supports uniform-rate weights only; "
            "this bundle carries per-expert variable-rate streams "
            "(attach a P8 runtime with trellismx_p8.attach_trellismx_p8_runtime)"
        )
    if record.trellis_alphabet != "e4m3":
        raise ValueError(
            "non-P8 TrellisMX fallback supports alphabet='e4m3' only; "
            f"got {record.trellis_alphabet!r} (attach a P8 runtime "
            "with trellismx_p8.attach_trellismx_p8_runtime)"
        )
    experts = int(record.num_experts)
    hidden = int(record.hidden_size)
    local = int(record.intermediate_size)
    expected_rot = (experts, 6 * local)
    expected_w13_scale = (experts, 2 * local, hidden // 32)
    expected_w2_scale = (experts, hidden, local // 32)
    if (
        tuple(record.intermediate_rotations.shape) != expected_rot
        or record.w13_scale.dtype != torch.uint8
        or tuple(record.w13_scale.shape) != expected_w13_scale
        or record.w2_scale.dtype != torch.uint8
        or tuple(record.w2_scale.shape) != expected_w2_scale
    ):
        raise ValueError(
            "non-P8 TrellisMX fallback requires unpacked scales and 2D rotations; "
            "detach the P8 runtime with trellismx_p8.detach_trellismx_p8_runtime "
            "or prepare the bundle again"
        )


def _validate_trellismx_binding(
    binding: TPMoEFP4Binding,
    *,
    top_k: int,
    ids_dtypes: tuple[torch.dtype, ...] = (torch.int32, torch.int64),
) -> None:
    """Reject a TrellisMX call that no TrellisMX arm can execute as declared.

    Runs before every TrellisMX fast-path return (P8 runtime, small-M arm), so
    those paths observe the same routing, activation and output contract as the
    grouped launch.
    """

    a = binding.a
    experts = binding.experts
    if (
        a.ndim != 2
        or a.dtype != torch.bfloat16
        or int(a.shape[1]) != experts.hidden_size
    ):
        raise ValueError(
            f"TrellisMX takes BF16 [m, {experts.hidden_size}] activations; got "
            f"{a.dtype} {tuple(a.shape)}"
        )
    # Every TrellisMX launch hands the activations and the output to its
    # kernels as 16-byte aligned pointers on the weights' device.
    if a.device != experts.w1_fp4.device:
        raise ValueError(
            f"activations live on {a.device}; the TrellisMX experts on "
            f"{experts.w1_fp4.device}"
        )
    if not a.is_contiguous() or a.data_ptr() % 16:
        raise ValueError("TrellisMX activations must be contiguous and 16-byte aligned")
    m = int(a.shape[0])
    ids, weights = binding.topk_ids, binding.topk_weights
    if tuple(ids.shape) != (m, int(top_k)) or tuple(weights.shape) != (m, int(top_k)):
        raise ValueError(
            f"TrellisMX routing must be [{m}, {int(top_k)}]; got ids "
            f"{tuple(ids.shape)} weights {tuple(weights.shape)}"
        )
    if ids.dtype not in ids_dtypes:
        raise TypeError(f"topk_ids must be one of {ids_dtypes}; got {ids.dtype}")
    if not weights.is_floating_point():
        raise TypeError(f"topk_weights must be floating point; got {weights.dtype}")
    if ids.device != a.device or weights.device != a.device:
        raise ValueError("routing tensors must live on the activation device")
    if binding.apply_router_weight_on_input:
        raise NotImplementedError(
            "TrellisMX applies router weights in its top-k reduction only"
        )
    if binding.route_expert_map is not None or binding.output_expert_map is not None:
        raise ValueError("TrellisMX does not take expert route maps")
    if binding.activation_amax is not None:
        raise NotImplementedError("TrellisMX cannot collect activation amax")
    if (
        binding.swiglu_limit is None
        or float(binding.swiglu_limit) != _TRELLISMX_SWIGLU_LIMIT
        or binding.swiglu_clamp_after_silu
    ):
        raise ValueError(
            "TrellisMX executes silu-cap10 (SwiGLU limit 10, clamp before SiLU); "
            f"the binding declares limit={binding.swiglu_limit}, "
            f"clamp_after_silu={binding.swiglu_clamp_after_silu}"
        )
    if binding.swiglu_alpha not in (None, 1.0) or binding.swiglu_beta not in (
        None,
        0.0,
    ):
        # Plain SiLU gating: no arm (or P8 runtime) applies an alpha/beta.
        raise ValueError(
            "TrellisMX silu takes no swiglu_alpha/swiglu_beta; the binding declares "
            f"alpha={binding.swiglu_alpha}, beta={binding.swiglu_beta}"
        )
    if binding.quant_mode not in (None, "w4a8_mx"):
        raise ValueError(f"TrellisMX runs w4a8_mx; got {binding.quant_mode!r}")
    if binding.output_cast_target is not None:
        raise ValueError(
            "TrellisMX writes its BF16 output directly; it takes no cast target"
        )
    capacity = binding.routed_rows_capacity or binding.max_rows
    if capacity and m * int(top_k) > int(capacity):
        raise ValueError(
            f"{m} tokens x top-{int(top_k)} exceed the bound capacity of "
            f"{int(capacity)} routed rows"
        )
    output = binding.output
    if output is not None and (
        output.dtype != torch.bfloat16
        or tuple(output.shape) != (m, experts.hidden_size)
        or output.device != a.device
        or not output.is_contiguous()
        or output.data_ptr() % 16
    ):
        raise ValueError(
            f"TrellisMX output must be a contiguous, 16-byte aligned BF16 "
            f"[{m}, {experts.hidden_size}] tensor on {a.device}; got {output.dtype} "
            f"{tuple(output.shape)} on {output.device}"
        )


def _cuda_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _trellismx_output(binding: TPMoEFP4Binding) -> torch.Tensor:
    output = binding.output
    if output is None:
        if _cuda_capturing():
            raise ValueError("CUDA graph capture requires a caller-owned output buffer")
        output = torch.zeros(
            int(binding.a.shape[0]),
            binding.experts.hidden_size,
            dtype=torch.bfloat16,
            device=binding.a.device,
        )
    return output


def _trellismx_smallm_plan(
    experts: B12XFP4ExpertWeights, *, top_k: int, max_tokens: int
) -> object:
    """The bundle's small-M arm for ``(top_k, max_tokens)``, built once.

    The arm reads the same prepared bundle as the grouped arm (payload and
    UE8M0 planes as views, boundary vectors from the bundle). Planning resolves
    the arm's programs and declares its buffer layout, so preparation builds it
    (``_preparation.materialize``, for every plan whose token count the arm
    serves) and dispatch only looks it up; a capture that reaches an unbuilt
    arm fails loudly instead of compiling or allocating.

    The plan holds no mutable buffer: every binding carves its own from the
    caller's scratch (``TPMoEScratchPlan.bind``), so calls and captured replays
    on one bundle do not share storage. The compiled programs are shared,
    which is safe: they are read-only.
    """

    plans = experts._trellismx_smallm_plans
    key = (int(top_k), int(max_tokens))
    plan = plans.get(key)
    if plan is not None:
        return plan
    if _cuda_capturing():
        raise RuntimeError(
            "the TrellisMX small-M arm must be planned before CUDA graph "
            f"capture: prepare a plan for this bundle whose token count is "
            f"at most {int(max_tokens)} (m <= {int(max_tokens)})"
        )
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.trellismx_smallm import TrellisMxSmallM

    plan = TrellisMxSmallM.plan(
        SimpleNamespace(_impl=experts),
        max_tokens=int(max_tokens),
        top_k=int(top_k),
    )
    plans[key] = plan
    return plan


def _run_trellismx_fast_path(
    binding: TPMoEFP4Binding,
    *,
    pre_phase2_event: torch.cuda.Event | None = None,
) -> torch.Tensor | None:
    """Serve a TrellisMX binding outside the grouped launch, or return None.

    A bundle that owns a P8 runtime runs it for every m (its direct RP2 kernels
    up to the configured direct small-M token limit, grouped above; its FP32
    top-k reducer stores the BF16 partial sum into the output). A bundle
    deserialized from one carries an inert descriptor instead and raises here:
    it never launches and never falls back to this package's arms. Otherwise m
    <= the small-M limit the plan resolved takes the small-M arm (its own FP32
    top-k sum and H128/svh/H512 output stage) and larger m the grouped dynamic
    arm. m is fixed per captured graph, so the choice is static and needs no
    host sync.
    """

    from .trellismx_p8 import P8_BACKEND, trellismx_p8_attachment

    experts = binding.experts
    entry = trellismx_p8_attachment(experts)
    if entry is not None:
        attachment = entry.require_live()
        # Host-side only: the verified runtime handles and settings are unchanged.
        attachment.check_runtime()
        if attachment.contract.device != binding.a.device:
            raise ValueError(
                f"the P8 runtime lives on {attachment.contract.device}; the "
                f"activations on {binding.a.device}"
            )
        _validate_trellismx_binding(
            binding,
            top_k=attachment.contract.top_k,
            ids_dtypes=(torch.int32,),
        )
        if binding.fast_math is False:
            raise ValueError(
                "the P8 runtime's arithmetic is fixed; fast_math=False cannot be honored"
            )
        if binding.compiler_scratch is None:
            raise RuntimeError(
                "the P8 runtime takes its scratch from the caller: bind the plan's "
                "scratch buffer"
            )
        # The runtime carves every buffer out of the bound arena and writes a
        # caller-owned output, so a captured call allocates nothing. The output
        # is the caller's, or one allocated here on the eager path; capture
        # requires the caller to own it (_trellismx_output).
        p8_kwargs: dict[str, object] = {
            "scratch": binding.compiler_scratch,
            "config": binding.p8_launch,
        }
        if int(binding.p8_reserve_sms) != 0:
            p8_kwargs["reserve_sms"] = int(binding.p8_reserve_sms)
        if bool(binding.skip_zero_scatter):
            p8_kwargs["skip_zero_scatter"] = True
        effective_event = (
            pre_phase2_event
            if pre_phase2_event is not None
            else binding.pre_phase2_event
        )
        if effective_event is not None:
            torch.cuda.current_stream(binding.a.device).wait_event(effective_event)
        if int(binding.pre_phase2_stream or 0):
            aux_stream = torch.cuda.ExternalStream(
                int(binding.pre_phase2_stream), device=binding.a.device
            )
            torch.cuda.current_stream(binding.a.device).wait_stream(aux_stream)
        return attachment.runtime(
            binding.a,
            binding.topk_weights,
            binding.topk_ids,
            _trellismx_output(binding),
            **p8_kwargs,
        )
    if binding.implementation == P8_BACKEND:
        raise RuntimeError(
            "this binding was planned for a P8 runtime that its experts do not own"
        )
    _validate_trellismx_binding(binding, top_k=binding.num_topk)
    m = int(binding.a.shape[0])
    limit = _trellismx_smallm_limit(binding)
    if not (0 < m <= limit and _on_cuda(binding.a)):
        return None
    # Preparation built the arm for every plan whose token count it serves and
    # the binding carries that plan, so dispatch only looks it up: a capture
    # allocates and resolves nothing. A binding made without a prepared plan
    # builds the arm here (and refuses to do so inside capture).
    plan = binding.trellismx_smallm_plan
    if plan is None:
        plan = _trellismx_smallm_plan(experts, top_k=binding.num_topk, max_tokens=limit)
    # The arm's buffers are the caller's: bind carved this binding's views out
    # of the scratch it was given, and a call never shares them with another
    # binding. With a bound output the call allocates nothing either; without
    # one, ``_trellismx_output`` allocates the tensor it returns (capture
    # refuses that case).
    scratch = binding.trellismx_smallm_scratch
    if scratch is None:
        raise RuntimeError(
            "the TrellisMX small-M arm takes caller-owned scratch: bind a plan "
            "that declares the arm's token count (plan_execution(...)) with a "
            "scratch buffer of plan.scratch_specs()"
        )
    from b12x.moe._shared.kernels.trellismx_smallm import TrellisMxSmallM

    if bool(binding.skip_zero_scatter):
        raise ValueError(
            "skip_zero_scatter=True is not supported on the TrellisMX small-M arm "
            "because its reducer overwrites output"
        )
    effective_event = (
        pre_phase2_event if pre_phase2_event is not None else binding.pre_phase2_event
    )
    if effective_event is not None:
        torch.cuda.current_stream(binding.a.device).wait_event(effective_event)
    if int(binding.pre_phase2_stream or 0):
        aux_stream = torch.cuda.ExternalStream(
            int(binding.pre_phase2_stream), device=binding.a.device
        )
        torch.cuda.current_stream(binding.a.device).wait_stream(aux_stream)
    output = _trellismx_output(binding)
    TrellisMxSmallM.run(
        binding.a,
        binding.topk_ids,
        binding.topk_weights,
        output,
        workspace=plan,
        scratch=scratch,
    )
    return output


def b12x_moe_fp4(
    *,
    binding: TPMoEFP4Binding,
    pre_phase2_event: torch.cuda.Event | None = None,
) -> torch.Tensor:
    """Execute one fully planned, prepared, and scratch-bound FP4 MoE launch."""
    if not isinstance(binding, TPMoEFP4Binding):
        raise TypeError("binding must be a TPMoEFP4Binding")
    if not isinstance(binding.experts, B12XFP4ExpertWeights):
        raise TypeError("binding.experts must be a B12XFP4ExpertWeights")
    if binding.experts.source_format == "trellismx":
        served = _run_trellismx_fast_path(binding, pre_phase2_event=pre_phase2_event)
        if served is not None:
            return served

    a = binding.a
    experts = binding.experts
    if (
        binding.output_layout != "routes"
        and binding.route_output is not None
        and binding.route_output.dtype == torch.float32
    ):
        experts._check_m1_fp32_atomic_scales()
    if binding.implementation in ("trellis_mixed3", "trellis_mixed4"):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
            MixedTrellis3Binding,
            MixedTrellis4Binding,
            MixedTrellisBuffers,
            run_bound_mixed_trellis3,
            run_bound_mixed_trellis4,
        )

        mixed_binding = binding.mixed_trellis_binding
        mixed_buffers = binding.mixed_trellis_buffers
        if not isinstance(mixed_buffers, MixedTrellisBuffers):
            raise TypeError(
                "projection-mixed Trellis binding is missing scratch buffers"
            )
        if binding.implementation == "trellis_mixed4":
            if not isinstance(mixed_binding, MixedTrellis4Binding):
                raise TypeError(
                    "projection-mixed4 Trellis binding is missing prepared artifacts"
                )
            result = run_bound_mixed_trellis4(
                binding.a,
                binding.topk_weights,
                binding.topk_ids,
                mixed_binding,
                mixed_buffers,
            )
        else:
            if not isinstance(mixed_binding, MixedTrellis3Binding):
                raise TypeError(
                    "projection-mixed Trellis binding is missing prepared artifacts"
                )
            result = run_bound_mixed_trellis3(
                binding.a,
                binding.topk_weights,
                binding.topk_ids,
                mixed_binding,
                mixed_buffers,
            )
        return _finalize_trellis_output(binding, result)
    if binding.implementation == "exl3_roofline":
        from b12x.moe._shared.kernels.exl3_roofline_launch import (
            Exl3RooflineBuffers,
            Exl3RooflineLaunches,
            run_exl3_roofline_moe,
        )

        exl3_launches = binding.exl3_roofline_launches
        exl3_buffers = binding.exl3_roofline_buffers
        if not isinstance(exl3_launches, Exl3RooflineLaunches):
            raise TypeError("EXL3 roofline binding is missing compiled launches")
        if not isinstance(exl3_buffers, Exl3RooflineBuffers):
            raise TypeError("EXL3 roofline binding is missing scratch buffers")
        return run_exl3_roofline_moe(
            a=binding.a,
            topk_weights=binding.topk_weights,
            topk_ids=binding.topk_ids,
            output=_require_binding_field(binding, "output"),
            launches=exl3_launches,
            buffers=exl3_buffers,
            route_expert_map=binding.route_expert_map,
        )
    plan = binding.execution_plan
    if plan is None:
        raise RuntimeError(
            "TP MoE binding is missing its execution plan; construct bindings "
            "with TPMoEScratchPlan.bind() or build_tp_moe_fp4_binding()"
        )
    a1_gscale = experts.a1_gscale
    w1_fp4 = experts.w1_fp4
    w1_blockscale = experts.w1_blockscale
    w1_alphas = experts.w1_alphas
    a2_gscale = experts.a2_gscale
    w2_fp4 = experts.w2_fp4
    w2_blockscale = experts.w2_blockscale
    w2_alphas = experts.w2_alphas
    topk_weights = binding.topk_weights
    topk_ids = binding.topk_ids
    a4_launches = getattr(binding, "a4_prefill_launches", None)
    if binding.prequant_a4_x_q is not None or binding.prequant_a4_x_sf is not None:
        if a4_launches is None:
            raise ValueError(
                "prequantized A4 inputs require an active A4 prefill launch"
            )
        from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
            validate_prequant_a4_inputs,
        )

        target_device = (
            binding.output.device if binding.output is not None else a.device
        )
        validate_prequant_a4_inputs(
            tokens=int(a.shape[0]),
            hidden_size=int(a4_launches.hidden_size),
            device=target_device,
            terms=a4_launches.terms,
            prequant_x_q=binding.prequant_a4_x_q,
            prequant_x_sf=binding.prequant_a4_x_sf,
            forbidden_buffers=(
                binding.intermediate_cache2,
                binding.intermediate_cache13,
                binding.output,
            ),
        )
    csf_reset_barriers = (
        experts.nvfp4_csf is not None
        and binding.implementation == "micro"
        and topk_ids.numel() > 0
    )
    inline_scales = None
    asym_phase2_scales = None
    routes_packed = False
    # A W4A16 kernel reads compressed scales only when its launch was compiled
    # for inline CSF. The eager fallback in run_w4a16_moe and prewarmed pool
    # launches use expanded scales, so those bindings expand them. A4 prefill
    # launches carry their own flag, checked against inline_scales below.
    if (
        experts.nvfp4_csf is not None
        and plan.decode_config.csf_inline_scales
        and not (
            plan.quant_mode == "w4a16"
            and binding.a4_prefill_launches is None
            and not getattr(binding.fused_launch, "csf_inline_scales", False)
        )
    ):
        inline_scales = (
            experts.nvfp4_csf.first.scales,
            experts.nvfp4_csf.second.scales,
        )
    asym_csf_phase2 = bool(
        inline_scales is None and _binding_uses_asym_csf_phase2(binding)
    )
    if asym_csf_phase2:
        asym_phase2_scales = experts.nvfp4_csf.second.scales
    split_dynamic_csf = bool(
        not asym_csf_phase2
        and (
            binding.share_csf_sfb
            or _binding_supports_split_csf_sfb(binding, ignore_scales_expanded=True)
        )
    )
    need_csf_phase2_decode = bool(
        experts.nvfp4_csf is not None
        and inline_scales is None
        and not binding.scales_expanded
    )
    need_csf_decode = bool(
        experts.nvfp4_csf is not None
        and inline_scales is None
        and not (binding.scales_expanded and not csf_reset_barriers)
        and not ((asym_csf_phase2 or split_dynamic_csf) and binding.skip_w1_csf_decode)
    )
    if need_csf_decode:
        barriers = (
            (
                _require_binding_field(binding, "barrier_count"),
                _require_binding_field(binding, "barrier_epoch"),
            )
            if csf_reset_barriers
            else None
        )
        if asym_csf_phase2 or split_dynamic_csf:
            experts.nvfp4_csf.decode(
                topk_ids,
                w1_blockscale,
                w2_blockscale,
                barriers=barriers,
                expert_map=binding.route_expert_map,
                plane_select=1,
            )
        elif binding.skip_w1_csf_decode:
            experts.nvfp4_csf.decode(
                topk_ids,
                w1_blockscale,
                w2_blockscale,
                barriers=barriers,
                expert_map=binding.route_expert_map,
                plane_select=2,
            )
        else:
            experts.nvfp4_csf.decode(
                topk_ids,
                w1_blockscale,
                w2_blockscale,
                barriers=barriers,
                packed_routes=(
                    _require_binding_field(binding, "packed_route_indices"),
                    _require_binding_field(binding, "block_expert_ids"),
                    _require_binding_field(binding, "packed_route_count"),
                )
                if binding.csf_route_pack
                else None,
                expert_map=binding.route_expert_map,
            )
            routes_packed = binding.csf_route_pack
    workspace = None
    apply_router_weight_on_input = binding.apply_router_weight_on_input
    output = binding.output
    input_scales_static = binding.input_scales_static
    fast_math = binding.fast_math
    activation = experts.activation
    quant_mode = binding.quant_mode
    swiglu_limit = binding.swiglu_limit
    swiglu_clamp_after_silu = binding.swiglu_clamp_after_silu
    swiglu_alpha = binding.swiglu_alpha
    swiglu_beta = binding.swiglu_beta
    relu2_clamp_scale = binding.relu2_clamp_scale
    activation_amax = binding.activation_amax
    layer_idx = binding.layer_idx
    unit_scale_contract = binding.unit_scale_contract
    source_format = experts.source_format
    w13_layout = experts.w13_layout
    quant_mode = _normalize_quant_mode_for_source(quant_mode, source_format)
    unit_scale_contract = bool(unit_scale_contract and quant_mode == "w4a16")

    if binding.implementation == "micro":
        workspace = TPMicroWorkspace(
            implementation=binding.implementation,
            # CSF expansion initializes these scalars in its preceding kernel.
            # Other weights retain the launch wrapper's scalar initialization.
            volatile_launch_state=not csf_reset_barriers,
            quant_mode=quant_mode,
            state_E=binding.state_E,
            weight_E=binding.weight_E,
            max_rows=binding.max_rows,
            k=binding.k,
            n=binding.n,
            num_topk=binding.num_topk,
            device=binding.device,
            dtype=binding.dtype,
            row_counts=_require_binding_field(binding, "row_counts"),
            token_map=_require_binding_field(binding, "token_map"),
            token_weights=_require_binding_field(binding, "token_weights"),
            packed_input=_require_binding_field(binding, "packed_input"),
            packed_input_scale=_require_binding_field(binding, "packed_input_scale"),
            barrier_count=_require_binding_field(binding, "barrier_count"),
            barrier_epoch=_require_binding_field(binding, "barrier_epoch"),
            packed_a_view=binding.packed_a_view,
            sfa_ptr=binding.sfa_ptr,
            packed_a_flat=binding.packed_a_flat,
            scale_flat=binding.scale_flat,
            packed_a_storage_ptr=binding.packed_a_storage_ptr,
            routed_rows_capacity=_require_binding_field(
                binding, "routed_rows_capacity"
            ),
            active_expert_count=_require_binding_field(binding, "active_expert_count"),
            weight_expert_ids=_require_binding_field(binding, "weight_expert_ids"),
            global_to_local_expert=_require_binding_field(
                binding, "global_to_local_expert"
            ),
            compact_topk_ids=_require_binding_field(binding, "compact_topk_ids"),
            micro_intermediate=_require_binding_field(binding, "micro_intermediate"),
        )
    elif binding.implementation == "dynamic":
        workspace = TPDynamicWorkspace(
            implementation=binding.implementation,
            # Eager-bind maps views only and no longer zeros the read-before-write
            # barrier scalars; the launch wrapper must re-zero them in-place each
            # call (gated on volatile_launch_state), like the W4A16 path.
            volatile_launch_state=True,
            quant_mode=quant_mode,
            state_E=binding.state_E,
            weight_E=binding.weight_E,
            max_rows=binding.max_rows,
            k=binding.k,
            n=binding.n,
            num_topk=binding.num_topk,
            device=binding.device,
            dtype=binding.dtype,
            row_counts=_require_binding_field(binding, "row_counts"),
            token_map=_require_binding_field(binding, "token_map"),
            token_weights=_require_binding_field(binding, "token_weights"),
            packed_input=_require_binding_field(binding, "packed_input"),
            packed_input_scale=_require_binding_field(binding, "packed_input_scale"),
            barrier_count=_require_binding_field(binding, "barrier_count"),
            barrier_epoch=_require_binding_field(binding, "barrier_epoch"),
            packed_a_view=binding.packed_a_view,
            sfa_ptr=binding.sfa_ptr,
            packed_a_flat=binding.packed_a_flat,
            scale_flat=binding.scale_flat,
            packed_a_storage_ptr=binding.packed_a_storage_ptr,
            routed_rows_capacity=_require_binding_field(
                binding, "routed_rows_capacity"
            ),
            physical_tiles_capacity=_require_binding_field(
                binding, "physical_tiles_capacity"
            ),
            task_capacity=_require_binding_field(binding, "task_capacity"),
            route_output=_require_binding_field(binding, "route_output"),
            raw_routes=binding.output_layout == "routes",
            materialized_intermediate=_require_binding_field(
                binding, "materialized_intermediate"
            ),
            expert_write_rows=_require_binding_field(binding, "expert_write_rows"),
            expert_tile_base=_require_binding_field(binding, "expert_tile_base"),
            input_gs=_require_binding_field(binding, "input_gs"),
            down_input_scale=_require_binding_field(binding, "down_input_scale"),
            pair_head=_require_binding_field(binding, "pair_head"),
            producers_done_count=_require_binding_field(
                binding, "producers_done_count"
            ),
            all_work_published=_require_binding_field(binding, "all_work_published"),
            task_head=_require_binding_field(binding, "task_head"),
            task_tail=_require_binding_field(binding, "task_tail"),
            task_ready=_require_binding_field(binding, "task_ready"),
            task_expert=_require_binding_field(binding, "task_expert"),
            task_m_tile=_require_binding_field(binding, "task_m_tile"),
            task_slice_begin=_require_binding_field(binding, "task_slice_begin"),
            task_slice_count=_require_binding_field(binding, "task_slice_count"),
            task_valid_rows=_require_binding_field(binding, "task_valid_rows"),
            tile_write_count=_require_binding_field(binding, "tile_write_count"),
        )
    elif binding.implementation != "w4a16":
        raise TypeError(
            f"unsupported TP MoE FP4 binding implementation {binding.implementation!r}"
        )

    quant_mode_arg = quant_mode
    source_format = _normalize_fp4_source_format(source_format)
    quant_mode = _normalize_quant_mode_for_source(quant_mode_arg, source_format)
    unit_scale_contract = bool(unit_scale_contract and quant_mode == "w4a16")
    activation = normalize_moe_activation(activation)
    swiglu_limit, swiglu_alpha, swiglu_beta = _normalize_swiglu_params(
        activation,
        swiglu_limit,
        swiglu_alpha,
        swiglu_beta,
    )
    relu2_clamp_scale = normalize_relu2_clamp_scale_for_activation(
        activation,
        relu2_clamp_scale,
    )
    w13_layout = _normalize_w13_layout_for_activation(activation, w13_layout)
    if activation_amax is not None and quant_mode != "w4a16":
        raise NotImplementedError(
            "activation_amax calibration is only supported for W4A16"
        )
    num_topk = topk_ids.shape[1]
    m, k = a.shape
    prequantized_input = binding.a_scales is not None
    prepared_payload = _prepared_payload_for_runtime(
        experts,
        quant_mode=quant_mode,
        source_format=source_format,
        activation=activation,
        w13_layout=w13_layout,
        dtype=binding.dtype if prequantized_input else a.dtype,
        hidden_size=k,
    )
    if (
        inline_scales is not None
        and getattr(experts, "_csf_scale_templates", None) is not None
    ):
        prepared_payload = (
            replace(
                prepared_payload,
                **{
                    name: inline_scales[index].storage
                    for name, index, _, _ in experts._csf_scale_templates.aliases
                },
            )
            if prepared_payload is not None
            else None
        )
    device = a.device
    prepared_hidden = experts.hidden_size
    if prepared_hidden != k:
        raise ValueError(
            f"prepared hidden_size mismatch: expected {k}, got {prepared_hidden}"
        )
    prepared_dtype = experts.plan.io_dtype
    if prequantized_input:
        if prepared_dtype != str(binding.dtype).removeprefix("torch."):
            raise TypeError(
                f"prepared weights were built for {prepared_dtype}, but binding dtype is "
                f"{binding.dtype}"
            )
    elif prepared_dtype != str(a.dtype).removeprefix("torch."):
        raise TypeError(
            f"prepared weights were built for {prepared_dtype}, but a has "
            f"dtype {a.dtype}"
        )
    weight_E = experts.num_experts
    n = experts.intermediate_size
    routed_rows = m * num_topk
    if apply_router_weight_on_input and quant_mode != "w4a16":
        raise NotImplementedError(
            "apply_router_weight_on_input is not implemented in b12x_moe_fp4"
        )
    if activation == SWIGLUOAI_UNINTERLEAVE and _is_w4a8_quant_mode(quant_mode):
        raise NotImplementedError(
            "activation='swigluoai_uninterleave' is not supported for W4A8 MoE"
        )
    if fast_math is None:
        fast_math = _FAST_MATH_DEFAULT
    # Shared scalar input scales are weight-side constants in the benchmarked
    # path, so treat them as static and avoid re-expanding them every launch.
    effective_input_scales_static = input_scales_static or (
        a1_gscale.numel() == 1 and a2_gscale.numel() == 1
    )
    if quant_mode == "w4a16":
        from b12x.moe._shared.kernels.w4a16.kernel.execution import run_w4a16_moe

        prepared = prepared_payload
        if inline_scales is not None:
            scale_fields = dict(
                w13_scale=inline_scales[0].storage, w2_scale=inline_scales[1].storage
            )
            prepared = replace(prepared, **scale_fields)
        if prepared is None:
            raise RuntimeError(
                "the W4A16 weight plan did not materialize its required representation"
            )
        full_rotation = getattr(prepared, "weight_layout", "") == "trellis_t256"
        if output is None:
            default_output_dtype = torch.float32 if full_rotation else a.dtype
            if _cuda_capturing():
                raise RuntimeError(
                    "CUDA graph capture requires a caller-owned W4A16 output"
                )
            scatter_output = torch.empty(
                m, k, dtype=default_output_dtype, device=device
            )
        else:
            scatter_output = output
        if scatter_output.shape != (m, k):
            raise ValueError(
                f"output must have shape {(m, k)}, got {tuple(scatter_output.shape)}"
            )
        valid_output_dtypes = (torch.float32, a.dtype) if full_rotation else (a.dtype,)
        if scatter_output.dtype not in valid_output_dtypes:
            expected_desc = (
                f"torch.float32 or {a.dtype}" if full_rotation else str(a.dtype)
            )
            raise ValueError(
                f"output must have dtype {expected_desc}, got {scatter_output.dtype}"
            )
        if scatter_output.device != device:
            raise ValueError(
                f"output must be on device {device}, got {scatter_output.device}"
            )
        if not scatter_output.is_contiguous():
            raise ValueError("output must be contiguous")

        if binding.implementation != "w4a16":
            raise TypeError("expected a W4A16 TP MoE binding")
        if (binding.routed_rows_capacity or 0) < routed_rows:
            raise RuntimeError(
                "W4A16 TP MoE binding capacity is too small: "
                f"capacity={binding.routed_rows_capacity}, requested={routed_rows}"
            )
        intermediate_cache13 = _require_binding_field(binding, "intermediate_cache13")
        intermediate_cache2 = _require_binding_field(binding, "intermediate_cache2")
        prefill_sum_accum = binding.prefill_sum_accum
        fc1_c_tmp = _require_binding_field(binding, "fc1_c_tmp")
        fc2_c_tmp = _require_binding_field(binding, "fc2_c_tmp")
        packed_route_indices = _require_binding_field(binding, "packed_route_indices")
        block_expert_ids = _require_binding_field(binding, "block_expert_ids")
        packed_route_count = _require_binding_field(binding, "packed_route_count")
        expert_offsets = _require_binding_field(binding, "expert_offsets")
        if full_rotation:
            # Persistent weights retain only a zero-copy placeholder. The live
            # barrier/counter storage is part of the caller-owned scratch plan
            # and may be overwritten by sibling candidates or layers sharing an
            # arena between bind() and replay, so zero it on each execution.
            kernel_workspace = _require_binding_field(binding, "kernel_workspace")
            kernel_workspace.zero_()
            prepared = replace(
                prepared,
                workspace=kernel_workspace,
            )
        fused_launch = binding.fused_launch
        topk_sum_launch = binding.topk_sum_launch
        if not topk_weights.is_contiguous():
            if _cuda_capturing():
                raise ValueError(
                    "CUDA graph capture requires contiguous W4A16 topk_weights"
                )
            topk_weights = topk_weights.contiguous()
        if not topk_ids.is_contiguous():
            if _cuda_capturing():
                raise ValueError(
                    "CUDA graph capture requires contiguous W4A16 topk_ids"
                )
            topk_ids = topk_ids.contiguous()
        a4_launches = binding.a4_prefill_launches
        if a4_launches is not None:
            if a4_launches.csf_inline_scales and inline_scales is None:
                raise RuntimeError(
                    "A4 prefill inline CSF scales requested without compressed scale storage"
                )
            if not a4_launches.csf_inline_scales and inline_scales is not None:
                raise RuntimeError(
                    "A4 prefill expanded-scale launch received compressed inline CSF scale storage"
                )
            from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
                run_w4a16_a4_prefill,
            )

            return run_w4a16_a4_prefill(
                a,
                prepared,
                topk_weights,
                topk_ids,
                a1_gscale=a1_gscale,
                a2_gscale=a2_gscale,
                intermediate_cache13=intermediate_cache13,
                intermediate_cache2=intermediate_cache2,
                output=scatter_output,
                launches=a4_launches,
                prequant_x_q=binding.prequant_a4_x_q,
                prequant_x_sf=binding.prequant_a4_x_sf,
            )
        result = run_w4a16_moe(
            a,
            prepared,
            topk_weights,
            topk_ids,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            fast_math=fast_math,
            intermediate_cache13=intermediate_cache13,
            intermediate_cache2=intermediate_cache2,
            prefill_sum_accum=prefill_sum_accum,
            output=scatter_output,
            fc1_c_tmp=fc1_c_tmp,
            fc2_c_tmp=fc2_c_tmp,
            packed_route_indices=packed_route_indices,
            block_expert_ids=block_expert_ids,
            packed_route_count=packed_route_count,
            expert_offsets=expert_offsets,
            expert_counts=_require_binding_field(binding, "expert_counts"),
            expert_map=binding.route_expert_map,
            output_expert_map=binding.output_expert_map,
            activation_amax=activation_amax,
            layer_idx=layer_idx,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            fused_launch=fused_launch,
            topk_sum_launch=topk_sum_launch,
            route_pack_launches=binding.route_pack_launches,
            routes_packed=routes_packed,
            route_block_size_m=binding.route_block_size_m,
            intermediate_rotation_scales=(
                prepared.intermediate_rotations if full_rotation else None
            ),
            full_rotation=full_rotation,
            suh_gate_table=prepared.gate_suh if full_rotation else None,
            suh_up_table=prepared.up_suh if full_rotation else None,
            svh_table=prepared.down_svh if full_rotation else None,
            rotation_a_gate=(
                _require_binding_field(binding, "rotation_a_gate")
                if full_rotation
                else None
            ),
            rotation_a_up=(
                _require_binding_field(binding, "rotation_a_up")
                if full_rotation and _activation_w1_rows(activation, 1) == 2
                else None
            ),
            route_mode=(
                "packed"
                if binding.route_pack_launches is not None
                else plan.decode_config.w4a16_route_mode or "auto"
            ),
        )
        return _finalize_trellis_output(binding, result)
    activation_spec = _get_activation_kernel_spec(activation, quant_mode=quant_mode)
    impl = plan.implementation
    max_rows = plan.max_rows
    if impl == "dynamic" and m > plan.max_tokens_per_launch:
        raise ValueError(
            "the bound MoE launch exceeds the dynamic kernel's per-launch "
            f"token limit ({m} > {plan.max_tokens_per_launch}); split the "
            "request while constructing bindings"
        )

    s = _resolve_workspace(
        workspace,
        plan=plan,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        input_scales_static=effective_input_scales_static,
        prequantized_input=prequantized_input,
    )

    # CUDA graph capture may run on a non-default stream, so the launch stream
    # must be fetched per-call rather than cached per-device.
    stream = current_cuda_stream()

    if impl == "micro":
        assert isinstance(s, TPMicroWorkspace)
        flat_ids = _flatten_routing_ids(topk_ids)
        flat_weights = _flatten_routing_weights(topk_weights)

        micro_w4a8_trellis = (
            quant_mode == "w4a8_mx"
            and getattr(prepared_payload, "weight_layout", None) == "trellis_t256"
        )
        if micro_w4a8_trellis:
            wv = _w4a8_trellis_weight_views(
                prepared_payload,
                w1_alphas,
                w2_alphas,
            )
        elif prepared_payload is not None and quant_mode == "w4a8_mx":
            wv = _w4a8_prepared_weight_views(
                prepared_payload,
                w1_alphas,
                w2_alphas,
            )
        else:
            wv = _get_weight_views(
                w1_fp4,
                w1_blockscale,
                w2_fp4,
                w2_blockscale,
                w1_alphas,
                w2_alphas,
                n,
                k,
                activation_spec=activation_spec,
                quant_mode=quant_mode,
                w13_layout=w13_layout,
                w13_normalized=experts.w13_normalized,
                scale_views=None
                if inline_scales is None
                else tuple(p.storage for p in inline_scales),
                cache=binding.weight_views_cache,
                w1_prefill_global=experts.w1_prefill_global,
                w2_prefill_global=experts.w2_prefill_global,
            )
        input_gs = _prepare_expert_scale(a1_gscale, weight_E)
        down_input_scale = _prepare_expert_scale(a2_gscale, weight_E)
    else:
        assert isinstance(s, TPDynamicWorkspace)
        if quant_mode == "w6a8_mx":
            # The prepared payload is a PreparedW6A8MXFP6Weights container
            # (source-native packed FP6 codes, MMA-swizzled UE8M0 scales,
            # per-expert alphas).  Build the dynamic-launch views from it
            # directly, mirroring the prepared-W4A8 branch below; the FP4
            # view builder must never touch packed FP6 bytes.
            if prepared_payload is None:
                raise RuntimeError(
                    "the w6a8_mx weight plan did not materialize its "
                    "prepared MX-FP6 representation"
                )
            wv = _get_w6a8_weight_views(
                prepared_payload.w13_packed,
                prepared_payload.w13_sf_swizzled,
                prepared_payload.w2_packed,
                prepared_payload.w2_sf_swizzled,
                w1_alphas,
                w2_alphas,
                n,
                k,
                activation_spec=activation_spec,
                cache=binding.weight_views_cache,
            )
        elif quant_mode == "w8a8_mx":
            # Weight preparation validated the MXFP8 geometry and resolved the
            # launch views once (_prepare_w8a8_from_mxfp8_source); the planner
            # guarantees the representation exists (representation_for).
            wv = prepared_payload.launch_views
        elif prepared_payload is not None and quant_mode == "w4a8_mx":
            wv = _w4a8_prepared_weight_views(
                prepared_payload,
                w1_alphas,
                w2_alphas,
            )
        else:
            wv = _get_weight_views(
                w1_fp4,
                w1_blockscale,
                w2_fp4,
                w2_blockscale,
                w1_alphas,
                w2_alphas,
                n,
                k,
                activation_spec=activation_spec,
                quant_mode=quant_mode,
                w13_layout=w13_layout,
                w13_normalized=experts.w13_normalized,
                scale_views=None
                if inline_scales is None
                else tuple(p.storage for p in inline_scales),
                cache=binding.weight_views_cache,
                w1_prefill_global=experts.w1_prefill_global,
                w2_prefill_global=experts.w2_prefill_global,
            )
            if quant_mode == "nvfp4" and inline_scales is None:
                _ensure_dynamic_nvfp4_tail_views(
                    wv,
                    n,
                    k,
                    activation_spec=activation_spec,
                    immutable_scales=experts.nvfp4_csf is None,
                )
        input_gs = s.input_gs
        down_input_scale = s.down_input_scale
        flat_ids = _flatten_routing_ids(topk_ids)
        flat_weights = _flatten_routing_weights(topk_weights)

    raw_routes = binding.output_layout == "routes"
    output_shape = (m, num_topk, k) if raw_routes else (m, k)
    expected_output_dtype = binding.dtype if prequantized_input else a.dtype
    if output is None:
        if _cuda_capturing():
            raise ValueError("CUDA graph capture requires a caller-owned output buffer")
        scatter_output = torch.zeros(
            output_shape, dtype=expected_output_dtype, device=device
        )
    else:
        scatter_output = output
    if scatter_output.shape != output_shape:
        raise ValueError(
            f"output must have shape {output_shape}, got {tuple(scatter_output.shape)}"
        )
    if scatter_output.dtype != expected_output_dtype:
        raise ValueError(
            f"output must have dtype {expected_output_dtype}, got {scatter_output.dtype}"
        )
    if scatter_output.device != device:
        raise ValueError(
            f"output must be on device {device}, got {scatter_output.device}"
        )
    if not scatter_output.is_contiguous():
        raise ValueError("output must be contiguous")
    required_output_align = 4 if (impl == "dynamic" and not raw_routes) else 16
    if int(scatter_output.data_ptr()) % required_output_align != 0:
        raise ValueError(
            f"output must be at least {required_output_align}-byte aligned"
        )

    compact_w4a8_micro = bool(
        impl == "micro"
        and quant_mode == "w4a8_mx"
        and getattr(prepared_payload, "n64_repack", False)
    )
    if compact_w4a8_micro:
        compact = binding.compact_launches
        if compact is None:
            raise RuntimeError(
                "compact W4A8 execution requires its prepared native launchers"
            )
        from b12x.moe._shared.kernels.w4a8_compact_micro import (
            launch_w4a8_compact_micro,
        )

        launch_w4a8_compact_micro(
            scratch=s.micro_intermediate,
            output=scatter_output,
            _prepared_kernel=compact.kernels[topk_ids.dtype],
            _prepared_quantize=compact.quantize,
            max_active_clusters=plan.decode_config.max_active_clusters,
            fc1_tile_n=plan.decode_config.micro_fc1_tile_n,
            fc1_max_copy_groups=plan.decode_config.micro_fc1_max_copy_groups,
            fc1_pipeline_stages=plan.decode_config.micro_fc1_pipeline_stages,
            coalesced=plan.decode_config.micro_fc1_coalesced,
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13=wv.w1_storage,
            w13_scales=wv.w1_scale_storage
            if inline_scales is None
            else inline_scales[0].storage,
            w2=wv.w2_storage,
            w2_scales=wv.w2_scale_storage
            if inline_scales is None
            else inline_scales[1].storage,
            alpha1=wv.w1_alpha,
            alpha2=wv.w2_alpha,
            input_scale=input_gs,
            down_scale=down_input_scale,
            max_tokens=plan.max_rows // num_topk,
            num_topk=num_topk,
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
            csf_inline_scales=inline_scales is not None,
            fuse_input_quantization=plan.decode_config.compact_fuse_input_quantization,
            prequant_a_values=(
                a.view(torch.uint8) if prequantized_input else binding.prequant_a_values
            ),
            prequant_a_scales=(
                binding.a_scales.view(torch.uint8)
                if prequantized_input
                else binding.prequant_a_scales
            ),
            weight_pack=_w4a8_weight_pack_of(prepared_payload),
        )
        return scatter_output

    if impl == "micro" and quant_mode == "nvfp4" and plan.decode_config.nvfp4_decode_tc:
        from b12x.moe._shared.kernels.nvfp4_decode_tc import (
            launch_nvfp4_decode_tc,
            validate_nvfp4_decode_tc_csf_plane,
        )

        if inline_scales is not None:
            if binding.csf_inline_scales_validated:
                w1s_inline = inline_scales[0].storage
                w2s_inline = inline_scales[1].storage
            else:
                w1s_inline = validate_nvfp4_decode_tc_csf_plane(
                    inline_scales[0],
                    rows=moe_activation_w1_rows(activation, n),
                    columns=k // 16,
                    num_experts=weight_E,
                    device=a.device,
                    name="w1s_base",
                    check_header=False,
                )
                w2s_inline = validate_nvfp4_decode_tc_csf_plane(
                    inline_scales[1],
                    rows=k,
                    columns=n // 16,
                    num_experts=weight_E,
                    device=a.device,
                    name="w2s_base",
                    check_header=False,
                )
        else:
            w1s_inline = w1_blockscale
            w2s_inline = w2_blockscale
        nvfp4_tc = binding.nvfp4_decode_tc_launches
        compiled_tc = (
            nvfp4_tc.kernels.get(flat_ids.dtype) if nvfp4_tc is not None else None
        )
        launch_nvfp4_decode_tc(
            a=a,
            topk_ids=flat_ids.view(m, num_topk),
            topk_weights=flat_weights.view(m, num_topk),
            w1_base=w1_fp4,
            w1s_base=w1s_inline,
            w2_base=w2_fp4,
            w2s_base=w2s_inline,
            w1_alphas=wv.w1_alpha,
            w2_alphas=wv.w2_alpha,
            a1_gscale=input_gs,
            a2_gscale=down_input_scale,
            scratch=s.micro_intermediate,
            output=scatter_output,
            num_experts=weight_E,
            inter=n,
            activation=activation,
            # `_get_weight_views` already flipped `w31` storage into `w13` order in place.
            w13_layout="w13",
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            fast_math=bool(fast_math),
            csf_inline_scales=inline_scales is not None,
            csf_scales_validated=(
                inline_scales is not None and binding.csf_inline_scales_validated
            ),
            compiled=compiled_tc,
            max_tokens=plan.max_rows // num_topk,
            chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            fc1_warps=plan.decode_config.nvfp4_decode_tc_fc1_warps,
        )
        return scatter_output

    if impl == "dynamic":
        if plan.decode_config.nvfp4_share_input and not experts.can_share_input(
            input_scales_static=True
        ):
            raise ValueError("input scales changed after shared-input preparation")
        deterministic_output = plan.deterministic_output
        decode_config = plan.decode_config
        planned_tile_m = plan.execution.tile_m
        if planned_tile_m is None:
            raise RuntimeError("dynamic MoE plan is missing its planned tile M")
        dense_w4a8_candidate = _w4a8_dynamic_dense_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=weight_E,
            k=k,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        decode_w4a8_candidate = _w4a8_dynamic_decode_candidate(
            quant_mode=quant_mode,
            activation=activation,
            routed_rows=routed_rows,
            num_experts=weight_E,
            n=n,
            deterministic_output=deterministic_output,
            planned_tile_m=planned_tile_m,
        )
        dynamic_w4a8_prepared = (
            _w4a8_prepared_dict(prepared_payload)
            if prepared_payload is not None and quant_mode == "w4a8_mx"
            else None
        )
        if (
            quant_mode == "w4a8_mx"
            and dynamic_w4a8_prepared is None
            and plan.execution.weight_layout is PreparedWeightLayout.QMMA_REPACKED
        ):
            raise RuntimeError(
                "the W4A8-MX weight plan did not materialize its required "
                "QMMA representation"
            )
        if isinstance(prepared_payload, _PreparedW4A8TrellisWeights):
            _require_unpacked_trellismx_fallback(prepared_payload)
        dynamic_launch_kwargs = dict(
            workspace=s,
            weights=wv,
            a=a,
            flat_ids=flat_ids,
            flat_weights=flat_weights,
            scatter_output=scatter_output,
            E=weight_E,
            m=m,
            k=k,
            n=n,
            num_topk=num_topk,
            routed_rows=routed_rows,
            max_rows=max_rows,
            topk_ids_dtype=flat_ids.dtype,
            fast_math=fast_math,
            stream=stream,
            activation=activation,
            quant_mode=quant_mode,
            w4a8_prepared=dynamic_w4a8_prepared,
            w4a8_weight_pack=_w4a8_weight_pack_of(prepared_payload),
            csf_inline_scales=inline_scales,
            csf_inline_phase2_scales=asym_phase2_scales,
            w4a8_n64_repacked=bool(getattr(prepared_payload, "n64_repack", False)),
            nvfp4_materialize_intermediate=decode_config.nvfp4_materialize_intermediate,
            mma_warps=decode_config.dynamic_mma_warps,
            materialized_fc1_cta_budget=decode_config.materialized_fc1_cta_budget,
            deterministic_output=deterministic_output,
            raw_routes=raw_routes,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            external_route_plan_requested=decode_config.route_planner == "triton",
            policy_max_active_clusters=(
                -1
                if decode_config.max_active_clusters is None
                else decode_config.max_active_clusters
            ),
            planned_tile_m=planned_tile_m,
            planned_num_tokens=plan.routed_rows // plan.num_topk,
            # A TrellisMX bundle declares its bitrate and boundary rotations
            # explicitly; the W4A16 trellis bundle keeps the dtype heuristic.
            trellis_codebook=(
                str(getattr(prepared_payload, "trellis_codebook", LUT_E4M3))
                if getattr(prepared_payload, "w13_sfb", None) is not None
                else LUT_E4M3
            ),
            trellis_exact_hadamard=bool(
                getattr(prepared_payload, "trellis_exact_hadamard", False)
            ),
            trellis_fp32_boundary=bool(
                getattr(prepared_payload, "trellis_fp32_boundary", False)
            ),
            trellis_pre_quantized_a=bool(
                getattr(prepared_payload, "trellis_pre_quantized_a", False)
            ),
            dynamic_route_mode=decode_config.dynamic_route_mode or "",
            prequantized_input=prequantized_input,
            prequantized_scales=binding.a_scales,
            reserve_sms=plan.reserve_sms,
            skip_zero_scatter=bool(binding.skip_zero_scatter),
            precomputed_cta_counts=bool(binding.precomputed_cta_counts),
            split_phase_pdl=bool(getattr(decode_config, "split_phase_pdl", False)),
            packed_m32=bool(getattr(decode_config, "packed_m32", False)),
            w4a8_p1_group_n=int(getattr(decode_config, "w4a8_p1_group_n", 12)),
            w4a8_p2_group_n=int(getattr(decode_config, "w4a8_p2_group_n", 8)),
            share_input_across_experts=(
                (quant_mode == "nvfp4" and decode_config.nvfp4_share_input)
                or (
                    dynamic_w4a8_prepared is not None
                    and _env_flag(
                        _DYNAMIC_W4A8_SHARE_INPUT_ENV,
                        default=(dense_w4a8_candidate or decode_w4a8_candidate),
                    )
                )
            ),
        )
        if bool(binding.skip_zero_scatter) and deterministic_output and not raw_routes:
            raise ValueError(
                "skip_zero_scatter=True is not supported with deterministic_output=True "
                "on dynamic MoE because the deterministic top-k reducer overwrites output"
            )
        resolved_pre_phase2_event = (
            pre_phase2_event
            if pre_phase2_event is not None
            else binding.pre_phase2_event
        )
        resolved_pre_phase2_stream = int(binding.pre_phase2_stream)
        split_for_pre_phase2 = (
            resolved_pre_phase2_event is not None or resolved_pre_phase2_stream != 0
        )
        if split_dynamic_csf or split_for_pre_phase2:
            _launch_dynamic(**dynamic_launch_kwargs, split_phase_launch=1)
            if split_dynamic_csf and need_csf_phase2_decode:
                experts.nvfp4_csf.decode(
                    topk_ids,
                    w1_blockscale,
                    w2_blockscale,
                    expert_map=binding.route_expert_map,
                    plane_select=2,
                    reuse_active=not binding.skip_w1_csf_decode,
                )
            if resolved_pre_phase2_event is not None:
                torch.cuda.current_stream(a.device).wait_event(
                    resolved_pre_phase2_event
                )
            if resolved_pre_phase2_stream:
                aux_stream = torch.cuda.ExternalStream(
                    resolved_pre_phase2_stream, device=a.device
                )
                torch.cuda.current_stream(a.device).wait_stream(aux_stream)
            phase2_kwargs = (
                {**dynamic_launch_kwargs, "reserve_sms": 0}
                if split_for_pre_phase2
                else dynamic_launch_kwargs
            )
            _launch_dynamic(**phase2_kwargs, split_phase_launch=2)
        else:
            _launch_dynamic(**dynamic_launch_kwargs)
        if raw_routes:
            _launch_raw_route_sum(
                s.route_output,
                flat_ids,
                scatter_output,
                m * num_topk,
                weight_E,
                n,
                plan.execution.tile_n,
            )
        if deterministic_output and not raw_routes:
            _launch_dynamic_topk_sum(
                route_output=s.route_output,
                output=scatter_output,
                m=m,
                num_topk=num_topk,
                k=k,
                route_expert_ids=flat_ids,
                stream=stream,
            )
    else:
        input_scale_count, intermediate_scale_count = experts._micro_scale_counts()
        _launch_micro(
            workspace=s,
            weights=wv,
            a=a,
            flat_ids=flat_ids,
            flat_weights=flat_weights,
            input_gs=input_gs,
            down_input_scale=down_input_scale,
            scatter_output=scatter_output,
            weight_E=weight_E,
            m=m,
            k=k,
            n=n,
            num_topk=num_topk,
            routed_rows=routed_rows,
            topk_ids_dtype=flat_ids.dtype,
            fast_math=fast_math,
            stream=stream,
            share_input_across_experts=(
                activation in ("relu2", "silu")
                and m == 1
                and input_scale_count == 1
                and os.environ.get("B12X_MICRO_SHARE_INPUT_ACROSS_EXPERTS", "1") != "0"
            ),
            share_expert_scales=(
                activation in ("relu2", "silu")
                and input_scale_count == 1
                and intermediate_scale_count == 1
            ),
            activation=activation,
            quant_mode=quant_mode,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            relu2_clamp_scale=relu2_clamp_scale,
            unit_scale_contract=unit_scale_contract,
            w4a8_trellis=micro_w4a8_trellis,
            w4a8_weight_pack=_w4a8_weight_pack_of(prepared_payload),
            reserve_sms=plan.reserve_sms,
        )
    if getattr(prepared_payload, "trellis_codebook", None) == PROCEDURAL_NPK:
        # TrellisMX: the kernel returns the reduced per-token value in the
        # coupled boundary's inner basis, so the declared output stage belongs
        # to the run path, not to each caller. Exact algebra: the per-route
        # H128 and the per-hidden-channel down_svh are both linear and act on
        # the same axis as the router-order weighted sum, so applying them once
        # after the reduction is identical to applying them per route before it
        # (`boundary.apply_output` documents the same identity). Two rounding
        # points differ from the release: its per-route FP16 store, which the
        # kernel does not have, and the BF16 store of the reduced sum here
        # (``scatter_output`` has the activation dtype), which the release keeps
        # in FP32 until after the outer H512.
        boundary = getattr(prepared_payload, "boundary", None)
        if boundary is None:
            raise RuntimeError(
                "a trellismx execution needs its prepared coupled boundary to "
                "finish the output stage"
            )
        from b12x.moe._shared.kernels.trellismx_boundary_fused import (
            fused_output_stage,
        )

        # One fused kernel for the whole output stage (H128 -> *down_svh ->
        # outer H512), avoiding intermediate tensor materialization and staying
        # bit-exact to:
        #   boundary.outer_h512(
        #       h128_normalized(scatter_output.float()) * boundary.down_svh.float()
        #   )
        # Each CTA owns a disjoint 512-element chunk and reads it completely
        # before the first barrier, so contiguous scatter_output updates safely
        # in place without temporary allocations or extra copies.
        if scatter_output.is_contiguous():
            fused_output_stage(
                scatter_output,
                boundary.down_svh,
                hidden_size=int(scatter_output.shape[1]),
                out=scatter_output,
            )
        else:
            staged = fused_output_stage(
                scatter_output,
                boundary.down_svh,
                hidden_size=int(scatter_output.shape[1]),
            )
            scatter_output.copy_(staged)
    return scatter_output


def _validate_sparse_routing(
    hidden_states: torch.Tensor, routing: B12XTopKRouting
) -> None:
    if routing.topk_ids.ndim != 2:
        raise ValueError(
            f"expected topk_ids with rank 2, got shape {tuple(routing.topk_ids.shape)}"
        )
    if routing.topk_weights.ndim != 2:
        raise ValueError(
            "expected topk_weights with rank 2, got shape "
            f"{tuple(routing.topk_weights.shape)}"
        )
    if routing.topk_ids.shape != routing.topk_weights.shape:
        raise ValueError(
            "topk_ids and topk_weights must have the same shape, got "
            f"{tuple(routing.topk_ids.shape)} and {tuple(routing.topk_weights.shape)}"
        )
    if routing.topk_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError(
            "routing batch mismatch: expected "
            f"{hidden_states.shape[0]}, got {routing.topk_ids.shape[0]}"
        )
    if (
        routing.router_logits is not None
        and routing.router_logits.shape[0] != hidden_states.shape[0]
    ):
        raise ValueError(
            "router_logits batch mismatch: expected "
            f"{hidden_states.shape[0]}, got {routing.router_logits.shape[0]}"
        )
    if (
        routing.flat_ids is not None
        and routing.flat_ids.numel() != routing.topk_ids.numel()
    ):
        raise ValueError(
            "flat_ids size mismatch: expected "
            f"{routing.topk_ids.numel()}, got {routing.flat_ids.numel()}"
        )
    if (
        routing.flat_weights is not None
        and routing.flat_weights.numel() != routing.topk_weights.numel()
    ):
        raise ValueError(
            "flat_weights size mismatch: expected "
            f"{routing.topk_weights.numel()}, got {routing.flat_weights.numel()}"
        )


def _alloc_route_workspace(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    logits_dtype: torch.dtype,
) -> _TPRouteWorkspace:
    required = _route_workspace_nbytes(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        logits_dtype=logits_dtype,
    )
    _emit_route_workspace_stats(
        storage="standalone",
        required_nbytes=required,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        device=device,
        logits_dtype=logits_dtype,
    )
    return _TPRouteWorkspace(
        router_logits=torch.empty(
            num_tokens, num_experts, device=device, dtype=logits_dtype
        ),
        topk_logits=torch.empty(num_tokens, top_k, device=device, dtype=torch.float32),
        topk_ids=torch.empty(num_tokens, top_k, device=device, dtype=torch.int32),
        topk_weights=torch.empty(num_tokens, top_k, device=device, dtype=torch.float32),
    )


def _route_workspace_specs(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    logits_dtype: torch.dtype,
) -> tuple[_TensorAllocSpec, ...]:
    return (
        _TensorAllocSpec("router_logits", (num_tokens, num_experts), logits_dtype),
        _TensorAllocSpec("topk_logits", (num_tokens, top_k), torch.float32),
        _TensorAllocSpec("topk_ids", (num_tokens, top_k), torch.int32),
        _TensorAllocSpec("topk_weights", (num_tokens, top_k), torch.float32),
    )


def _route_workspace_nbytes(
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    logits_dtype: torch.dtype,
) -> int:
    offset = 0
    for spec in _route_workspace_specs(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        logits_dtype=logits_dtype,
    ):
        offset = align_up(offset, max(16, _dtype_nbytes(spec.dtype)))
        offset += _tensor_numel(spec.shape) * _dtype_nbytes(spec.dtype)
    return int(offset)


def _emit_route_workspace_stats(
    *,
    storage: str,
    required_nbytes: int,
    capacity_nbytes: int | None = None,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    logits_dtype: torch.dtype,
) -> None:
    return


def _materialize_route_workspace(
    shared_arena: torch.Tensor,
    *,
    offset_bytes: int,
    capacity_nbytes: int,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    logits_dtype: torch.dtype,
) -> _TPRouteWorkspace:
    required = _route_workspace_nbytes(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        logits_dtype=logits_dtype,
    )
    if capacity_nbytes < required:
        raise ValueError(
            f"MoE route workspace requires {required} bytes, but only {capacity_nbytes} are available"
        )
    _emit_route_workspace_stats(
        storage="shared",
        required_nbytes=required,
        capacity_nbytes=capacity_nbytes,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        device=shared_arena.device,
        logits_dtype=logits_dtype,
    )
    offset = int(offset_bytes)
    tensors: Dict[str, torch.Tensor] = {}
    for spec in _route_workspace_specs(
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        logits_dtype=logits_dtype,
    ):
        tensors[spec.name], offset = _allocate_arena_tensor(shared_arena, offset, spec)
    return _TPRouteWorkspace(
        router_logits=tensors["router_logits"],
        topk_logits=tensors["topk_logits"],
        topk_ids=tensors["topk_ids"],
        topk_weights=tensors["topk_weights"],
    )


def _slice_route_workspace(
    route_workspace: _TPRouteWorkspace, num_tokens: int
) -> _TPRouteWorkspace:
    if route_workspace.router_logits.shape[0] == num_tokens:
        return route_workspace
    return _TPRouteWorkspace(
        router_logits=route_workspace.router_logits[:num_tokens],
        topk_logits=route_workspace.topk_logits[:num_tokens],
        topk_ids=route_workspace.topk_ids[:num_tokens],
        topk_weights=route_workspace.topk_weights[:num_tokens],
    )


def _get_route_workspace(
    hidden_states: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    logits_dtype: torch.dtype,
    workspace: TPMoEWorkspace | TPW4A16Workspace | TPMoEWorkspacePool | None,
) -> _TPRouteWorkspace | None:
    if workspace is None:
        return None

    m = hidden_states.shape[0]
    device = hidden_states.device

    if isinstance(workspace, TPMoEWorkspacePool):
        key = (
            device.index,
            num_experts,
            top_k,
            logits_dtype,
        )
        route_workspace = workspace.route_workspaces.get(key)
        needs_growth = (
            route_workspace is None
            or route_workspace.router_logits.shape[0] < m
            or route_workspace.router_logits.shape[1] != num_experts
            or route_workspace.topk_ids.shape[1] != top_k
            or route_workspace.router_logits.dtype != logits_dtype
            or route_workspace.router_logits.device != device
        )
        if needs_growth:
            if workspace.shared_arena is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "the sparse route workspace is not allocated for CUDA graph "
                        "capture; make one call with this pool and at least this "
                        "token count before capture"
                    )
                route_workspace = _alloc_route_workspace(
                    num_tokens=m,
                    num_experts=num_experts,
                    top_k=top_k,
                    device=device,
                    logits_dtype=logits_dtype,
                )
            else:
                if workspace.shared_arena.device != device:
                    raise ValueError(
                        f"MoE pool arena device {workspace.shared_arena.device} does not match hidden_states device {device}"
                    )
                route_workspace = _materialize_route_workspace(
                    workspace.shared_arena,
                    offset_bytes=0,
                    capacity_nbytes=workspace.route_workspace_nbytes,
                    num_tokens=m,
                    num_experts=num_experts,
                    top_k=top_k,
                    logits_dtype=logits_dtype,
                )
            workspace.route_workspaces[key] = route_workspace
        return _slice_route_workspace(route_workspace, m)

    route_workspace = workspace.route_workspace
    if (
        route_workspace is None
        or route_workspace.router_logits.shape != (m, num_experts)
        or route_workspace.topk_logits.shape != (m, top_k)
        or route_workspace.router_logits.dtype != logits_dtype
        or route_workspace.router_logits.device != device
    ):
        route_workspace = _alloc_route_workspace(
            num_tokens=m,
            num_experts=num_experts,
            top_k=top_k,
            device=device,
            logits_dtype=logits_dtype,
        )
        workspace.route_workspace = route_workspace
    return route_workspace


def _select_experts_reference(
    hidden_states: torch.Tensor,
    *,
    top_k: int,
    gate_weight: torch.Tensor | None = None,
    gate_bias: torch.Tensor | None = None,
    router_logits: torch.Tensor | None = None,
    renormalize: bool = True,
    score_func: str = "softmax",
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> B12XTopKRouting:
    """Reference routing selection for sparse-block MoE wrappers.

    Keep this path simple and obviously correct. Optimized routing should live
    in a separate public fast path rather than accreting special cases here.
    """

    if hidden_states.ndim != 2:
        raise ValueError(
            "expected hidden_states with rank 2, got shape "
            f"{tuple(hidden_states.shape)}"
        )
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if router_logits is not None and gate_weight is not None:
        raise ValueError("pass either router_logits or gate_weight, not both")
    if router_logits is None and gate_weight is None:
        raise ValueError("expected router_logits or gate_weight")

    if router_logits is None:
        assert gate_weight is not None
        if gate_weight.ndim != 2:
            raise ValueError(
                f"expected gate_weight with rank 2, got shape {tuple(gate_weight.shape)}"
            )
        if gate_weight.shape[1] != hidden_states.shape[1]:
            raise ValueError(
                "gate_weight hidden-size mismatch: expected "
                f"{hidden_states.shape[1]}, got {gate_weight.shape[1]}"
            )
        if gate_bias is not None:
            if gate_bias.ndim != 1:
                raise ValueError(
                    f"expected gate_bias with rank 1, got shape {tuple(gate_bias.shape)}"
                )
            if gate_bias.shape[0] != gate_weight.shape[0]:
                raise ValueError(
                    "gate_bias expert mismatch: expected "
                    f"{gate_weight.shape[0]}, got {gate_bias.shape[0]}"
                )
        router_logits = F.linear(hidden_states, gate_weight, gate_bias)
    else:
        if router_logits.ndim != 2:
            raise ValueError(
                "expected router_logits with rank 2, got shape "
                f"{tuple(router_logits.shape)}"
            )
        if router_logits.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "router_logits batch mismatch: expected "
                f"{hidden_states.shape[0]}, got {router_logits.shape[0]}"
            )

    num_experts = router_logits.shape[1]
    if top_k > num_experts:
        raise ValueError(f"top_k={top_k} exceeds num_experts={num_experts}")

    _validate_score_options(
        router_logits,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
    )
    logits_f32 = router_logits.float()
    if score_func == "sqrtsoftplus":
        scores = F.softplus(logits_f32).sqrt()
    elif correction_bias is not None or (
        image_correction_bias is not None and image_mask is not None
    ):
        scores = logits_f32.softmax(dim=-1)
    else:
        scores = logits_f32
    selection_scores = scores
    if correction_bias is not None:
        selection_scores = scores + correction_bias
    if image_correction_bias is not None and image_mask is not None:
        selection_scores = torch.where(
            image_mask[:, None], scores + image_correction_bias, selection_scores
        )
    # Stable descending sort on reversed experts matches the native larger-ID tie rule.
    reverse_ids = selection_scores.flip(-1).argsort(
        dim=-1, descending=True, stable=True
    )[:, :top_k]
    topk_ids = num_experts - 1 - reverse_ids
    if score_func == "sqrtsoftplus":
        topk_weights = scores.gather(1, topk_ids)
        if renormalize and top_k > 1:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            )
    else:
        topk_logits = logits_f32.gather(1, topk_ids)
        topk_weights = topk_logits.softmax(dim=-1) if renormalize else topk_logits
    topk_weights = topk_weights * routed_scaling_factor
    return B12XTopKRouting(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        router_logits=router_logits,
    )


def b12x_route_experts_fast(
    *,
    binding: TPMoERouteBinding,
    route_topk_launcher=None,
    out_cta_counts: torch.Tensor | None = None,
) -> B12XTopKRouting:
    """Run top-k routing over the binding's caller-owned route buffers."""
    if not isinstance(binding, TPMoERouteBinding):
        raise TypeError("binding must be a TPMoERouteBinding")
    hidden_states = binding.hidden_states
    top_k = binding.top_k
    gate_weight = binding.gate_weight
    gate_bias = binding.gate_bias
    router_logits = binding.router_logits
    renormalize = binding.renormalize
    score_func = binding.score_func
    correction_bias = binding.correction_bias
    image_correction_bias = binding.image_correction_bias
    image_mask = binding.image_mask
    num_valid_tokens = binding.num_valid_tokens
    routed_scaling_factor = binding.routed_scaling_factor
    scratch = binding.scratch
    if hidden_states.ndim != 2:
        raise ValueError(
            "expected hidden_states with rank 2, got shape "
            f"{tuple(hidden_states.shape)}"
        )
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    if router_logits is not None and gate_weight is not None:
        raise ValueError("pass either router_logits or gate_weight, not both")
    if router_logits is None and gate_weight is None:
        raise ValueError("expected router_logits or gate_weight")

    if router_logits is None:
        assert gate_weight is not None
        if gate_weight.ndim != 2:
            raise ValueError(
                f"expected gate_weight with rank 2, got shape {tuple(gate_weight.shape)}"
            )
        if gate_weight.shape[1] != hidden_states.shape[1]:
            raise ValueError(
                "gate_weight hidden-size mismatch: expected "
                f"{hidden_states.shape[1]}, got {gate_weight.shape[1]}"
            )
        if gate_bias is not None:
            if gate_bias.ndim != 1:
                raise ValueError(
                    f"expected gate_bias with rank 1, got shape {tuple(gate_bias.shape)}"
                )
            if gate_bias.shape[0] != gate_weight.shape[0]:
                raise ValueError(
                    "gate_bias expert mismatch: expected "
                    f"{gate_weight.shape[0]}, got {gate_bias.shape[0]}"
                )
        num_experts = gate_weight.shape[0]
        logits_dtype = torch.result_type(hidden_states, gate_weight)
    else:
        if router_logits.ndim != 2:
            raise ValueError(
                "expected router_logits with rank 2, got shape "
                f"{tuple(router_logits.shape)}"
            )
        if router_logits.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                "router_logits batch mismatch: expected "
                f"{hidden_states.shape[0]}, got {router_logits.shape[0]}"
            )
        num_experts = router_logits.shape[1]
        logits_dtype = router_logits.dtype

    if top_k > num_experts:
        raise ValueError(f"top_k={top_k} exceeds num_experts={num_experts}")

    if not hidden_states.is_cuda or num_experts > 1024:
        raise ValueError(
            "prepared native routing requires CUDA and at most 1024 experts"
        )

    route_workspace = _get_route_workspace(
        hidden_states,
        num_experts=num_experts,
        top_k=top_k,
        logits_dtype=logits_dtype,
        workspace=scratch,
    )
    if route_workspace is None:
        route_workspace = _alloc_route_workspace(
            num_tokens=hidden_states.shape[0],
            num_experts=num_experts,
            top_k=top_k,
            device=hidden_states.device,
            logits_dtype=logits_dtype,
        )

    if router_logits is None:
        assert gate_weight is not None
        torch.mm(hidden_states, gate_weight.t(), out=route_workspace.router_logits)
        if gate_bias is not None:
            route_workspace.router_logits.add_(
                gate_bias.to(route_workspace.router_logits.dtype)
            )
        router_logits = route_workspace.router_logits
    else:
        if not router_logits.is_contiguous():
            route_workspace.router_logits.copy_(router_logits)
            router_logits = route_workspace.router_logits

    triton_route_topk(
        router_logits,
        route_workspace.topk_logits,
        route_workspace.topk_ids,
        route_workspace.topk_weights,
        renormalize=renormalize,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
        num_valid_tokens=num_valid_tokens,
        routed_scaling_factor=routed_scaling_factor,
        out_cta_counts=out_cta_counts,
        _launcher=route_topk_launcher,
    )
    topk_ids = route_workspace.topk_ids
    topk_weights = route_workspace.topk_weights

    return B12XTopKRouting(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        router_logits=router_logits,
        flat_ids=topk_ids.view(-1),
        flat_weights=topk_weights.view(-1),
    )


def _resolve_fused_router_cta_counts(
    *,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor | None,
    gate_weight: torch.Tensor | None,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    quant_mode: str,
    num_experts: int,
    top_k: int,
    materialized_intermediate: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return a workspace-aliased per-CTA histogram view when fused router tail applies."""
    if (
        quant_mode != "w4a8_mx"
        or int(top_k) != 6
        or int(num_experts) != 384
        or materialized_intermediate is None
    ):
        return None
    from b12x.moe._shared.routing import (
        _CUTE_ROUTE_HIST_MAX_TOKENS,
        _CUTE_ROUTE_MIN_TOKENS,
        _can_use_cute_route_topk,
    )

    num_toks = int(hidden_states.shape[0])
    if num_toks < _CUTE_ROUTE_MIN_TOKENS or num_toks >= _CUTE_ROUTE_HIST_MAX_TOKENS:
        return None
    logits_ok = (
        _can_use_cute_route_topk(
            router_logits,
            num_tokens=num_toks,
            num_experts=384,
            top_k=6,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
        )
        if router_logits is not None
        else (
            hidden_states.is_cuda
            and gate_weight is not None
            and torch.result_type(hidden_states, gate_weight)
            in (torch.bfloat16, torch.float32)
            and (
                correction_bias is None
                or (
                    correction_bias.stride(0) == 1
                    and correction_bias.data_ptr() % 16 == 0
                )
            )
            and (
                image_correction_bias is None
                or image_mask is None
                or (
                    image_correction_bias.stride(0) == 1
                    and image_correction_bias.data_ptr() % 16 == 0
                )
            )
        )
    )
    if logits_ok and materialized_intermediate.is_cuda:
        return _fused_router_cta_counts_view(
            materialized_intermediate,
            num_tokens=num_toks,
            num_experts=384,
        )
    return None


def _select_sparse_routing(
    binding: TPMoESparseFP4Binding,
    route_topk_launcher=None,
    *,
    out_cta_counts: torch.Tensor | None = None,
) -> B12XTopKRouting:
    """Validate the sparse routing arguments and select the top-k routing."""
    hidden_states = binding.hidden_states
    workspace = binding.scratch
    routing = binding.routing
    top_k = binding.top_k
    gate_weight = binding.gate_weight
    gate_bias = binding.gate_bias
    router_logits = binding.router_logits
    renormalize_topk = binding.renormalize_topk
    score_func = binding.score_func
    correction_bias = binding.correction_bias
    image_correction_bias = binding.image_correction_bias
    image_mask = binding.image_mask
    num_valid_tokens = binding.num_valid_tokens
    routed_scaling_factor = binding.routed_scaling_factor

    if routing is not None:
        if (
            top_k is not None
            or gate_weight is not None
            or gate_bias is not None
            or router_logits is not None
            or score_func != "softmax"
            or correction_bias is not None
            or image_correction_bias is not None
            or image_mask is not None
            or num_valid_tokens is not None
        ):
            raise ValueError(
                "routing is mutually exclusive with gate, top-k, and score-selection arguments"
            )
        selected = routing
    else:
        if top_k is None:
            raise ValueError("top_k is required when routing is not provided")
        route_binding = build_tp_moe_route_binding(
            scratch=workspace,
            hidden_states=hidden_states,
            top_k=top_k,
            gate_weight=gate_weight,
            gate_bias=gate_bias,
            router_logits=router_logits,
            renormalize=renormalize_topk,
            score_func=score_func,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=routed_scaling_factor,
        )
        selected = b12x_route_experts_fast(
            binding=route_binding,
            route_topk_launcher=route_topk_launcher,
            out_cta_counts=out_cta_counts,
        )

    _validate_sparse_routing(hidden_states, selected)
    return selected


def b12x_sparse_moe_fp4(
    *,
    binding: TPMoESparseFP4Binding,
    route_topk_launcher=None,
    decode_config: MoeDecodeConfig | None = None,
) -> torch.Tensor | tuple[torch.Tensor, B12XTopKRouting]:
    """Execute a fully bound ``gate -> top-k -> routed experts`` block.

    ``routed_scaling_factor`` scales gate-derived routing weights inside the
    top-k route kernel. Caller-supplied ``routing`` weights are not scaled by
    the kernel, so the factor is applied to their output instead.
    """
    if not isinstance(binding, TPMoESparseFP4Binding):
        raise TypeError("binding must be a TPMoESparseFP4Binding")
    config = decode_config if decode_config is not None else binding.decode_config
    if config is None:
        raise ValueError(
            "b12x_sparse_moe_fp4 requires a decode_config. Declare the MoE with "
            "fused_moe.plan_execution() and run it with fused_moe.run_sparse(), "
            "or pass decode_config to build_tp_moe_sparse_fp4_binding()."
        )
    hidden_states = binding.hidden_states
    experts = binding.experts
    workspace = binding.scratch
    routing = binding.routing
    routed_scaling_factor = binding.routed_scaling_factor
    output = binding.output
    return_routing = binding.return_routing
    input_scales_static = binding.input_scales_static
    fast_math = binding.fast_math
    quant_mode = binding.quant_mode
    swiglu_limit = binding.swiglu_limit
    swiglu_clamp_after_silu = binding.swiglu_clamp_after_silu
    swiglu_alpha = binding.swiglu_alpha
    swiglu_beta = binding.swiglu_beta
    relu2_clamp_scale = binding.relu2_clamp_scale
    activation_amax = binding.activation_amax
    layer_idx = binding.layer_idx

    quant_mode_normalized = _select_prepared_quant_mode(
        experts,
        quant_mode,
    )

    route_cta_counts = (
        _resolve_fused_router_cta_counts(
            hidden_states=hidden_states,
            router_logits=binding.router_logits,
            gate_weight=binding.gate_weight,
            correction_bias=binding.correction_bias,
            image_correction_bias=binding.image_correction_bias,
            image_mask=binding.image_mask,
            quant_mode=quant_mode_normalized,
            num_experts=experts.num_experts,
            top_k=int(binding.top_k) if binding.top_k is not None else 0,
            materialized_intermediate=(
                workspace.materialized_intermediate
                if isinstance(workspace, TPDynamicWorkspace)
                else None
            ),
        )
        if routing is None
        else None
    )
    selected = _select_sparse_routing(
        binding,
        route_topk_launcher,
        out_cta_counts=route_cta_counts,
    )

    moe_binding = build_tp_moe_fp4_binding(
        scratch=workspace,
        a=hidden_states,
        experts=experts,
        topk_weights=selected.topk_weights,
        topk_ids=selected.topk_ids,
        output=output,
        input_scales_static=input_scales_static,
        fast_math=fast_math,
        quant_mode=quant_mode_normalized,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        relu2_clamp_scale=relu2_clamp_scale,
        activation_amax=activation_amax,
        layer_idx=layer_idx,
        decode_config=config,
        precomputed_cta_counts=(routing is None and route_cta_counts is not None),
    )
    routed_output = b12x_moe_fp4(binding=moe_binding)
    if routing is not None and routed_scaling_factor != 1.0:
        routed_output.mul_(routed_scaling_factor)
    if return_routing:
        return routed_output, selected
    return routed_output
