"""Experimental TP-local SM120 TrellisMX P8 routed-expert runtime (``procedural-npk``).

In-tree port of the P8 kernels and runtime (originating from
local-inference-lab/b12x#342) with the same kernels, numerics, tile policy and
arms. The in-tree runtime takes its behavior settings from
:class:`P8RuntimeOptions` instead of the process environment, and adds
:class:`P8TensorSource`, the caller-owned ``scratch`` and ``out`` of
``__call__``, and the per-call :class:`P8LaunchConfig` a prepared plan races.

This is a direct device path: a K3, K4 or K5 trellis stream is decoded to E4M3 inside
the MMA kernel and physical UE8M0/32 scales are consumed by the tensor core.
It implements the frozen TP4 identity-boundary P8 contract and an opt-in M1
H128 suh/svh scale component for a GLM routed layer whose sidecar carries the
matching immutable layer identity.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch
from cutlass.base_dsl.compiler import OptLevel
from cutlass.cute.runtime import make_ptr
from safetensors import safe_open
from b12x._lib.device_constants import allocate_constant, copy_to_device_constant
from .launch import P8LaunchConfig
from .plan import (
    P8ProgramSpec,
    arm_capabilities,
    arm_key as _arm_key,
    launch_spec,
    p8_capacity_launch_rows,
    p8_capacity_scratch_nbytes,
    p8_scratch_layout_for,
    select_arm as _select_arm,
    use_fp16_route_output as _use_fp16_route_output,
)
from .rates import (
    CSF_ROW_BASE_ACCEPTED,
    PAIR_MIX_INCREMENT,
    PAIR_MIX_MULTIPLIER,
    PER_EXPERT_SCHEMA,
    PER_EXPERT_SCHEMA_V2,
    PER_EXPERT_SCHEMAS,
    RATE_CODE,
    RATE_TILE_U32,
    csf_inline_geometry,
    decode_row_base_csf_plane,
    max_tile_u32,
    normalize_rate_set,
    pack_per_expert_streams_cpu,
    pack_row_base_csf_to_block_payload,
    sha256_row_base_csf_plane,
    validate_alphabet_and_compander,
)
from .p8_coupled_scales import (
    COUPLED_SCHEMA as P8_COUPLED_SCHEMA,
    SCALE_NAMES,
    SCHEMA as P8_SCALE_COMPONENT_SCHEMA,
    tensor_sha256 as _p8_tensor_sha256,
    validate_coupled_component,
    validate_coupled_per_expert_v2_component,
    validate_scale_component,
)
from .scratch import (
    INTERMEDIATE,
    P8_ARENA_ALIGNMENT,
    ROUTE_OUTPUT,
    p8_clear_spans,
)
from .tile_policy import resolve_grid_cap

from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as b12x_compile,
)
from b12x._lib.compile_plan import attach_programs, program_keys
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x.moe._shared.kernels.dynamic.kernel import (
    attach_dynamic_cooperative_meta,
    require_dynamic_min_compute_sms,
)
from b12x.moe._shared.p8.kernels.route_hoist_dynamic import P8DynamicKernelBackend
from b12x.moe._shared.p8.kernels.w4a8_launch import P8DynamicMoEW4A8Launch
from b12x.moe.fused_moe._impl import (
    _e8m0_scale_to_w4a8_sfb_inplace,
    _launch_dynamic_topk_sum,
)
from b12x._lib.utils.device import (
    current_cuda_stream,
    effective_cooperative_sms,
    get_hardware_info,
)
from b12x.moe._shared.p8.options import GLM53_SERVING_OPTIONS, P8RuntimeOptions

_LOG = logging.getLogger(__name__)


def get_max_active_clusters(cluster_size: int) -> int:
    """Occupancy-bounded active clusters, queried as the P8 kernels were tuned.

    b12x's shared helper answers a one-CTA cluster with the SM count instead;
    the monolithic P8 arms keep the occupancy query.
    """
    return get_hardware_info().get_max_active_clusters(cluster_size)


def _gptr(dtype, tensor: torch.Tensor, align: int = 16):
    return make_ptr(
        dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
    )


def _fake_i32(shape: tuple[int, ...]):
    return cute.runtime.make_fake_compact_tensor(cutlass.Int32, shape, assumed_align=4)


def _fake_f32(shape: tuple[int, ...]):
    return cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, shape, assumed_align=16
    )


@dataclass(frozen=True)
class _CompiledArm:
    compiled: object
    tile_m: int
    materialized: bool
    mac: int
    fp16_route_output: bool = False
    uses_cooperative_frontend: bool = True
    external_materialized_fc1: bool = False


@dataclass(frozen=True)
class _CompiledPrograms:
    arms: tuple[tuple[tuple, _CompiledArm], ...]
    reducer: object
    reducer_accum: object = None


#: Importable compile-job factory for the programs a runtime call launches.
P8_PROGRAM_FACTORY = __name__ + ":compile_p8_programs"


#: Compile-cache version of ``glm53.p8.native.tp`` arm programs.
P8_NATIVE_COMPILE_VERSION = 51

#: Maximum expert count supported by the 388-entry cooperative prefill SMEM
#: routing headers (indices ``0..experts`` inclusive).
P8_MAX_EXPERTS = 387


def _validate_p8_program_experts(spec: P8ProgramSpec, *, small_m: bool = False) -> None:
    """Reject unsupported expert counts for P8 kernels."""

    if (
        spec.full_coupled or spec.scale_sandwich or spec.small_m_scheduler or small_m
    ) and (isinstance(spec.experts, bool) or not (1 <= spec.experts <= P8_MAX_EXPERTS)):
        raise ValueError(
            f"P8 full-coupled, scale-sandwich, and small-M kernels require "
            f"1..{P8_MAX_EXPERTS} experts; got {spec.experts}"
        )


def _validate_p8_program_swiglu_limit(
    spec: P8ProgramSpec, *, small_m: bool = False
) -> None:
    """Reject non-10.0 SwiGLU limits for P8 FC1 kernels that hardcode cap 10.0."""

    if (
        spec.full_coupled or spec.scale_sandwich or spec.small_m_scheduler or small_m
    ) and float(spec.swiglu_limit) != 10.0:
        raise ValueError(
            "P8 full-coupled, scale-sandwich, and small-M kernels require swiglu_limit == 10.0; "
            f"got {spec.swiglu_limit}"
        )


def _build_arm(spec: P8ProgramSpec, key: tuple) -> _CompiledArm:
    """Compile (or, while b12x plans compilations, describe) one arm."""

    materialized, small_m, tile_m, rp2_stride, _, _ = key
    _validate_p8_program_experts(spec, small_m=bool(small_m))
    _validate_p8_program_swiglu_limit(spec, small_m=bool(small_m))
    if not materialized and spec.alphabet != "e4m3":
        raise ValueError(
            "non-materialized monolithic P8 arm supports alphabet='e4m3' only; "
            f"got {spec.alphabet!r}"
        )
    mac = (
        spec.mac_override
        if spec.mac_override is not None
        else (64 if materialized else int(get_max_active_clusters(1)))
    )
    kernel = P8DynamicKernelBackend(
        16,
        (tile_m, 128),
        activation="silu",
        quant_recipe="w4a8_trellis",
        w4a8_repacked=True,
        num_topk=spec.topk,
        trellis_rate_set=spec.rate_set,
        trellis_codebook="procedural_npk",
        trellis_scaled=True,
        trellis_identity_boundary=not spec.full_coupled,
        direct_routing=small_m,
        materialize_intermediate=materialized,
        p8_small_m=small_m,
        p8_fc1_tile_n=spec.fc1_tile_n if small_m else 128,
        p8_scale_sandwich=spec.scale_sandwich,
        p8_full_coupled=spec.full_coupled,
        share_input_across_experts=materialized,
        deterministic_output=spec.deterministic_output,
        swiglu_limit=spec.swiglu_limit,
    )
    if spec.p8_down_remainder:
        if not spec.full_coupled:
            raise RuntimeError("D-x2 is implemented for the full-coupled P8 paths only")
        from b12x.moe._shared.p8.kernels.p8_down_remainder import (
            enable_down_remainder,
        )

        enable_down_remainder(kernel, spec.dx2_phases)
    if spec.p8_dx2_rowpack and small_m:
        if not spec.full_coupled:
            raise RuntimeError(
                "D-x2-RP is implemented for the full-coupled P8 paths only"
            )
        if spec.p8_input_rowpack and not spec.fc1_broadcast_a:
            raise RuntimeError(
                "D-x2-RP2 needs fc1_broadcast_a=True: otherwise ordinary FC1 staging also writes A row 8"
            )
        from b12x.moe._shared.p8.kernels.p8_down_remainder import enable_rowpack

        enable_rowpack(kernel, input_hop=spec.p8_input_rowpack)
        # Keep high and residual carriers disjoint for every enabled row.
        kernel.p8_input_rowpack_stride = rp2_stride
        kernel.materialized_phase1_kernel.p8_input_rowpack_stride = rp2_stride
    w13_csf_reader = None
    w2_csf_reader = None
    if spec.csf_inline_scales:
        from b12x._lib.quant.csf_inline import CsfInlineReader

        w13_csf_reader = CsfInlineReader(
            csf_inline_geometry(
                experts=spec.experts,
                section_rows=spec.intermediate,
                columns=spec.hidden // 32,
                sections=2,
            )
        )
        w2_csf_reader = CsfInlineReader(
            csf_inline_geometry(
                experts=spec.experts,
                section_rows=spec.hidden,
                columns=spec.intermediate // 32,
                sections=1,
            )
        )
    kernel.trellis_alphabet = spec.alphabet
    for _sub, _reader in (
        (kernel.materialized_phase1_kernel, w13_csf_reader),
        (kernel.materialized_phase2_kernel, w2_csf_reader),
        (getattr(kernel, "p8_m16_phase1_kernel", None), w13_csf_reader),
        (getattr(kernel, "p8_m16_phase2_kernel", None), w2_csf_reader),
    ):
        if _sub is not None:
            _sub.trellis_alphabet = spec.alphabet
            _sub.num_topk = spec.topk
            _sub.csf_inline = bool(spec.csf_inline_scales)
            _sub.csf_reader = _reader
            if spec.full_coupled or spec.scale_sandwich or small_m:
                _sub.p8_intermediate = spec.intermediate
                _sub.p8_hidden = spec.hidden
                _sub.p8_experts = spec.experts
    if spec.csf_inline_scales and not kernel._supports_csf_inline():
        raise ValueError(
            f"csf_inline_scales=True is unsupported for P8 arm {key} "
            f"(intermediate={spec.intermediate}, rate_set={spec.rate_set!r}, "
            f"full_coupled={spec.full_coupled}, "
            f"deterministic_output={spec.deterministic_output}, "
            f"p8_down_remainder={spec.p8_down_remainder})"
        )
    if spec.alphabet != "e4m3" and not (
        kernel._use_grouped_rp2_decode()
        or kernel._use_grouped_m16_1plane()
        or kernel._use_grouped_m64_prefill()
    ):
        raise ValueError(
            f"alphabet={spec.alphabet!r} is unsupported for P8 arm {key} "
            f"(intermediate={spec.intermediate}, rate_set={spec.rate_set!r})"
        )
    if spec.full_coupled:
        if small_m:
            fc1 = kernel.materialized_phase1_kernel
            fc1.p8_epi_par = spec.p8_epi_par
            # Direct owner invokes _run_task with valid_rows=1. Never
            # apply this specialization to grouped multi-row owners.
            fc1.p8_broadcast_a = spec.fc1_broadcast_a
            fc1.num_warps = spec.fc1_warps
            fc1.threads_per_cta = 32 * spec.fc1_warps
            fc1.p8_n8_per_warp = 16 // spec.fc1_warps
            fc1.owned_row_groups = fc1.tile_m // spec.fc1_warps
            fc1.p8_pipeline_stages = spec.fc1_pipeline_stages
            fc1.shared_bytes = max(
                fc1.shared_bytes, spec.fc1_pipeline_stages * fc1.stage_bytes
            )
            fc1.shared_words = (fc1.shared_bytes + 3) // 4
            fc1.trellis_lut_offset = fc1.shared_bytes
    fp16_route = _use_fp16_route_output(spec, materialized, small_m, tile_m)
    if fp16_route:
        kernel.materialized_phase2_kernel.fp16_route_output = True
    launch = P8DynamicMoEW4A8Launch(
        kernel,
        k=spec.hidden,
        n=spec.intermediate,
        w1_n=2 * spec.intermediate,
        num_topk=spec.topk,
    )
    if fp16_route:
        from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel

        launch._fp16_route_reducer = P8CoupledTopKSumKernel(
            topk=spec.topk,
            hidden=spec.hidden,
            experts=spec.experts,
            accumulate_output=False,
        )
        launch._fp16_route_reducer_accum = P8CoupledTopKSumKernel(
            topk=spec.topk,
            hidden=spec.hidden,
            experts=spec.experts,
            accumulate_output=True,
        )

    def ptr(dtype, address: int, align: int = 16):
        return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)

    def fake_ptr_u8():
        return ptr(cutlass.Uint8, 16)

    def fake_ptr_i32():
        return ptr(cutlass.Int32, 4, 4)

    def fake_ptr_u32():
        return ptr(cutlass.Uint32, 16)

    b_w13_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float4E2M1FN,
        (2 * spec.intermediate, spec.hidden, spec.experts),
        stride_order=(1, 0, 2),
        assumed_align=16,
    )
    b_w2_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float4E2M1FN,
        (spec.hidden, spec.intermediate, spec.experts),
        stride_order=(1, 0, 2),
        assumed_align=16,
    )
    compiled = b12x_compile(
        launch,
        ptr(cutlass.BFloat16, 16),
        fake_ptr_i32(),
        ptr(cutlass.Float32, 4, 4),
        ptr(cutlass.Float4E2M1FN, 16),
        ptr(cutlass.Float8E4M3FN, 16),
        fake_ptr_u8(),
        fake_ptr_u8(),
        fake_ptr_u32(),
        _fake_i32((1,)),
        _fake_i32((1,)),
        _fake_i32((1,)),
        _fake_i32((1,)),
        _fake_i32((1,)),
        _fake_i32((1,)),
        _fake_i32((1,)),
        fake_ptr_i32(),
        fake_ptr_i32(),
        fake_ptr_i32(),
        fake_ptr_i32(),
        fake_ptr_i32(),
        fake_ptr_i32(),
        fake_ptr_i32(),
        b_w13_fake,
        ptr(cutlass.Float8E4M3FN, 16),
        b_w2_fake,
        ptr(cutlass.Float8E4M3FN, 16),
        fake_ptr_u8(),
        fake_ptr_u8(),
        fake_ptr_u8(),
        fake_ptr_u8(),
        fake_ptr_u32(),
        fake_ptr_u32(),
        fake_ptr_u32(),
        fake_ptr_u32(),
        _fake_i32((spec.experts,)),
        _fake_i32((spec.experts,)),
        _fake_i32((spec.experts + 1,)),
        _fake_f32((spec.experts,)),
        _fake_f32((spec.experts,)),
        _fake_f32((spec.experts,)),
        _fake_f32((spec.experts,)),
        ptr(
            cutlass.Float32 if spec.full_coupled else cutlass.BFloat16,
            16,
        ),
        fake_ptr_i32(),
        ptr(cutlass.Float32, 16),
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        current_cuda_stream(),
        fake_ptr_u8(),
        ptr(cutlass.Float16, 16),
        expert_rate_ptr=ptr(cutlass.Int32, 4, 4),
        w13_expert_base_ptr=ptr(cutlass.Int64, 8, 8),
        w2_expert_base_ptr=ptr(cutlass.Int64, 8, 8),
        final_output_ptr=ptr(cutlass.BFloat16, 16),
        # The compile spec is the JIT cache key and includes every specialized
        # field, especially stored rate, topology and epilogue dimensions. It
        # carries no tensor-parallel rank: no arm kernel receives one, so the
        # four ranks of a layer compile and race one identical program.
        compile_spec=KernelCompileSpec.from_fields(
            "glm53.p8.native.tp",
            P8_NATIVE_COMPILE_VERSION,
            ("fc1_row_alias376", 1),
            ("requested_m_regime_direct_policy", 1),
            ("fc1_route_hoist", 1),
            ("tile_m", tile_m),
            ("rate_set", ",".join(spec.rate_set)),
            ("expert_rate_tables", 4),
            ("npk_k5_funnel", int(small_m and spec.rate_set == ("k5",))),
            ("fc2_carveout100_grid564", int(small_m)),
            ("fc2_k5_funnel", int(small_m and spec.rate_set == ("k5",))),
            ("grouped_fc2_grid376", int(not small_m)),
            ("compact_input_storage", int(spec.compact_input_storage and not small_m)),
            ("csf_inline_scales", int(spec.csf_inline_scales)),
            ("fp16_route_output", int(fp16_route)),
            ("fc1_pipeline_stages", spec.fc1_pipeline_stages if small_m else 3),
            ("fc1_warps", spec.fc1_warps if small_m else 8),
            ("fc1_broadcast_a", int(spec.fc1_broadcast_a and small_m)),
            ("materialized", int(materialized)),
            ("small_m_scheduler", int(small_m)),
            ("fc1_tile_n", spec.fc1_tile_n if small_m else 128),
            ("experts", spec.experts),
            ("hidden", spec.hidden),
            ("intermediate", spec.intermediate),
            ("topk", spec.topk),
            ("scaled", 1),
            ("identity", int(not spec.full_coupled)),
            ("scale_sandwich", int(spec.scale_sandwich)),
            ("full_coupled", int(spec.full_coupled)),
            ("codebook", "procedural_npk"),
            ("alphabet", spec.alphabet),
            ("deterministic_output", int(spec.deterministic_output)),
            (
                "swiglu_limit",
                repr(
                    0.0 if float(spec.swiglu_limit) == 0.0 else float(spec.swiglu_limit)
                ),
            ),
            ("down_remainder", int(spec.p8_down_remainder)),
            (
                "down_remainder_phases",
                spec.dx2_phases if spec.p8_down_remainder else "none",
            ),
            ("dx2_rowpack", int(spec.p8_dx2_rowpack and small_m)),
            ("dx2_input_rowpack", int(spec.p8_input_rowpack and small_m)),
            (
                "rp2_input_row_stride",
                rp2_stride if spec.p8_input_rowpack and small_m else 0,
            ),
            ("epi_par", int(spec.p8_epi_par and small_m)),
        ),
        # Every arm is a pure function of this key.
    )
    uses_coop = (
        not (
            kernel._use_grouped_rp2_decode()
            or kernel._use_grouped_m16_1plane()
            or kernel._use_grouped_m64_prefill()
        )
        and not kernel.external_full_route_plan
        and kernel.split_phase_launch != 2
    )
    attach_dynamic_cooperative_meta(
        compiled,
        kernel,
        uses_cooperative_frontend=uses_coop,
    )
    return attach_programs(
        _CompiledArm(
            compiled=compiled,
            tile_m=tile_m,
            materialized=materialized,
            mac=mac,
            fp16_route_output=fp16_route,
            uses_cooperative_frontend=uses_coop,
            external_materialized_fc1=bool(kernel.external_materialized_fc1),
        ),
        compiled,
    )


def _build_coupled_reducer(spec: P8ProgramSpec, *, accumulate_output: bool = False):
    """Compile (or describe) the full-coupled deterministic top-k reducer."""

    from b12x.moe._shared.p8.kernels.p8_coupled_topk import P8CoupledTopKSumKernel

    compiled = b12x_compile(
        P8CoupledTopKSumKernel(
            topk=spec.topk,
            hidden=spec.hidden,
            experts=spec.experts,
            accumulate_output=bool(accumulate_output),
        ),
        make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.Float32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.Int32, 4, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(cutlass.BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        1,
        current_cuda_stream(),
        # Rank-free for the same reason as the arm above: the reducer reduces
        # a rank-local route output and receives no rank.
        compile_spec=KernelCompileSpec.from_fields(
            "glm53.p8.native.coupled_topk",
            11,
            ("topk", spec.topk),
            ("hidden", spec.hidden),
            ("experts", spec.experts),
            ("route_dtype", "fp32"),
            ("accumulate_output", int(bool(accumulate_output))),
        ),
    )
    return compiled


@program_cache(scope="preparation")
def compile_p8_programs(spec: P8ProgramSpec, tokens: int, ordinal: int):
    """Compile-job factory: the programs any runtime call with 1 to ``tokens`` rows launches.

    The arm of every such launch and the deterministic reducer, built by the code
    the runtime builds them with, so b12x preparation declares, compiles and checks
    the programs the runtime launches for every call a capacity of ``tokens`` rows
    accepts. Only full-coupled deterministic runtimes are attached to prepared
    experts, so only they declare programs.
    """

    if int(tokens) < 1:
        raise ValueError("a capacity declares at least one row")

    if not spec.full_coupled or not spec.deterministic_output:
        raise ValueError(
            "compile_p8_programs declares only the programs of full-coupled "
            "deterministic runtimes"
        )
    _validate_p8_program_experts(spec)
    _validate_p8_program_swiglu_limit(spec)
    with torch.cuda.device(int(ordinal)):
        arms = {}
        for rows in p8_capacity_launch_rows(spec, tokens):
            materialized, small_m = _select_arm(spec, rows)
            key = _arm_key(spec, materialized, small_m, rows)
            arms[key] = _build_arm(spec, key)
        reducer = _build_coupled_reducer(spec, accumulate_output=False)
        reducer_accum = _build_coupled_reducer(spec, accumulate_output=True)
    return attach_programs(
        _CompiledPrograms(tuple(arms.items()), reducer, reducer_accum),
        *(arm for _, arm in arms.items()),
        reducer,
        reducer_accum,
    )


class P8TensorSource:
    """A sidecar's tensors and metadata, already read by their host.

    ``safe_open`` reopens the file and copies every tensor; a host that has
    already loaded a sidecar hands the tensors here instead, and the runtime
    reads them through the same interface. Nothing is copied or moved, so a
    tensor on a device stays on it.
    """

    def __init__(self, tensors, metadata):
        self._tensors = dict(tensors)
        self._metadata = None if metadata is None else dict(metadata)

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        return False

    def keys(self):
        return tuple(self._tensors)

    def metadata(self):
        return self._metadata

    def get_tensor(self, name):
        return self._tensors[name]


def _validate_routing_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    shape: tuple[int, int],
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device != device
        or tensor.dtype not in dtypes
        or tuple(tensor.shape) != shape
        or not tensor.is_contiguous()
        or tensor.data_ptr() % 4
    ):
        raise RuntimeError(
            f"P8 native routing contract mismatch: {name} "
            f"{getattr(tensor, 'dtype', type(tensor).__name__)} "
            f"{tuple(getattr(tensor, 'shape', ()))} on "
            f"{getattr(tensor, 'device', None)}"
        )


class P8NativeTPMoE:
    """Own one TP rank's physical P8 payload and launch compiled MoE kernels.

    ``options`` (:class:`P8RuntimeOptions`; default the GLM-5.3 Flash
    serving configuration) holds every behavior setting. They are resolved once, here,
    into the attributes b12x's P8 attachment records
    (``trellismx_p8.P8_OPTION_ATTRIBUTES``); nothing is read from the process
    environment. The launch geometry is not an option: a call names it with a
    :class:`P8LaunchConfig`, and a call that names none runs the serving one.
    """

    def __init__(
        self,
        sidecar: Path | tuple[Path, Path] | P8TensorSource,
        *,
        device: torch.device,
        tp_rank: int,
        layer: int = 3,
        expected_design_sha256: str | None = None,
        expected_transform_sha256: str | None = None,
        topk: int = 8,
        hidden: int = 4096,
        intermediate: int = 512,
        swiglu_limit: float = 10.0,
        world_size: int = 4,
        tp4_parent_sha256: tuple[str, str] | None = None,
        options: P8RuntimeOptions | None = None,
        external_stream_pool: torch.Tensor | None = None,
    ) -> None:
        options = GLM53_SERVING_OPTIONS if options is None else options
        if not isinstance(options, P8RuntimeOptions):
            raise TypeError(
                f"options must be a P8RuntimeOptions; got {type(options).__name__}"
            )
        self.options = options
        requested_device = torch.device(device)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if requested_device.type == "cuda" and requested_device.index is None
            else requested_device
        )
        # D-x2: captured once; joins the compile spec below.
        self.p8_down_remainder = options.down_remainder == "dx2"
        self._dx2_planes = 2 if self.p8_down_remainder else 1
        self._dx2_phases = options.down_remainder_phases
        self.p8_dx2_rowpack = options.down_remainder in ("rp", "rp2")
        self.p8_input_rowpack = options.down_remainder == "rp2"
        # Keep speculative verify batches on the RP2 direct kernels when enabled.
        self.rp2_direct_max_tokens = options.rp2_direct_max_tokens
        self.rp2_skip_input_clear = options.rp2_skip_input_clear
        # The launch geometry belongs to ``P8LaunchConfig``: a prepared plan
        # races it and every prepared call names the winner, so the runtime
        # carries no geometry option. These attributes are the serving
        # configuration's values, which a call that names no configuration uses.
        serving = P8LaunchConfig.serving()
        self.rp2_direct_tile_m = serving.direct_tile_m
        self.fc1_pipeline_stages = serving.fc1_pipeline_stages
        self.fc1_warps = serving.fc1_warps
        if not 0 <= self.rp2_direct_max_tokens <= 192:
            raise ValueError("rp2_direct_max_tokens must be in 0..192")
        # EPI-PAR: bit-identical parallel small-M FC1 epilogue; joins the compile spec below.
        self.p8_epi_par = options.epi_par
        if self.p8_epi_par:
            _LOG.debug("P8_EPI_PAR_ACTIVE layer=%s rank=%s", layer, tp_rank)
        if self.p8_dx2_rowpack:
            _LOG.debug(
                "P8_DX2_ROWPACK_ACTIVE layer=%s rank=%s input_hop=%d",
                layer,
                tp_rank,
                int(self.p8_input_rowpack),
            )
        self.fc1_broadcast_a = options.fc1_broadcast_a
        self.grouped_tile_m = options.grouped_tile_m
        self.grid_policy = options.grid_policy
        self.prefill_chunk_tokens = options.prefill_chunk_tokens
        if self.prefill_chunk_tokens < 0 or self.prefill_chunk_tokens % 64:
            raise ValueError(
                "P8 prefill chunk must be zero or a positive multiple of 64"
            )
        self.compact_scale_storage = options.compact_scale_storage
        self.compact_input_storage = options.compact_input_storage
        self.csf_inline_scales = options.csf_inline_scales
        self.tp_rank = int(tp_rank)
        self.world_size = int(world_size)
        if self.world_size not in (1, 2, 3, 4, 6) or self.tp_rank not in range(
            self.world_size
        ):
            raise ValueError(
                f"P8 native supports TP1, TP2, TP3, TP4, and TP6 only; got world_size={self.world_size}, tp_rank={self.tp_rank}"
            )
        self.external_stream_pool = external_stream_pool is not None
        self.layer = int(layer)
        if self.layer < 0:
            raise ValueError(f"P8 native layer must be non-negative; got {self.layer}")
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.intermediate = int(intermediate)
        self.swiglu_limit = float(swiglu_limit)
        self.force_materialized = options.force_materialized
        self.mac_override = options.mac_override
        self.deterministic_output = options.deterministic_output
        # Explicit developmental opt-in. M2/M3 and prefill retain baseline
        # selection; this is not enabled through a serving environment flag.
        self.small_m_scheduler = options.small_m_scheduler
        self.fc1_tile_n = options.fc1_tile_n
        self.debug_capture = options.debug_capture
        self.debug_tensors = {}
        if self.fc1_tile_n not in (32, 64, 128):
            raise ValueError("FC1 tile N must be 32, 64, or 128")
        if self.fc1_tile_n != 128 and (
            not self.small_m_scheduler or self.swiglu_limit != 10.0
        ):
            raise ValueError("Narrow FC1 requires small-M and SwiGLU limit 10")
        if self.small_m_scheduler and (
            not self.deterministic_output
            or self.force_materialized is not None
            or topk <= 0
            or hidden <= 0
            or hidden % 512 != 0
            or intermediate <= 0
            or intermediate % 128 != 0
        ):
            raise ValueError(
                "P8 small-M requires deterministic output, automatic fallback, "
                "512-aligned hidden, and 128-aligned intermediate"
            )
        if self.mac_override is not None and self.mac_override <= 0:
            raise ValueError("mac_override must be positive")
        if isinstance(sidecar, (tuple, list)):
            if self.world_size != 2:
                raise ValueError("Parent-pair adapter requires TP2")
            from .tp2_merge import open_tp2_pair

            source = open_tp2_pair(
                sidecar, tp4_parent_sha256, layer=self.layer, rank=self.tp_rank
            )
        elif tp4_parent_sha256 is not None:
            raise ValueError(
                "tp4_parent_sha256 requires a (rank_a, rank_b) sidecar path pair"
            )
        elif isinstance(sidecar, P8TensorSource):
            source = sidecar
        else:
            source = safe_open(sidecar, framework="pt", device="cpu")
        with source as src:
            metadata = src.metadata() or {}
            schema = metadata.get("schema")
            source_design_sha256 = metadata.get("source_design_sha256")
            per_expert_v2_schema = schema == PER_EXPERT_SCHEMA_V2
            per_expert_schema = schema in PER_EXPERT_SCHEMAS
            bits_text = metadata.get("bits", "")
            if per_expert_schema:
                declared_rate_set = normalize_rate_set(metadata.get("rate_set", ""))
                if not (
                    len(declared_rate_set) >= 2
                    and set(declared_rate_set) <= {"k2", "p25", "k3", "k4"}
                ):
                    raise RuntimeError(
                        f"unsupported per-expert P8 rate_set: {metadata.get('rate_set')!r}"
                    )
                self.trellis_bits = (max_tile_u32(declared_rate_set) + 7) // 8
                if per_expert_v2_schema:
                    law = metadata.get("law")
                    if law not in (
                        "procedural-npk",
                        "procedural-mcg-alpha2",
                    ):
                        raise RuntimeError(f"unsupported per-expert v2 law: {law!r}")
                    if metadata.get("tp_size", metadata.get("world_size")) != str(
                        self.world_size
                    ):
                        raise RuntimeError("per-expert v2 tp_size/world_size mismatch")
                    try:
                        alphabet, _ = validate_alphabet_and_compander(
                            metadata, law=str(law)
                        )
                    except ValueError as error:
                        raise RuntimeError(str(error)) from error
                    self.alphabet = alphabet
                    base_required = {
                        "layer": str(self.layer),
                        "rank": str(self.tp_rank),
                        "scale": "ue8m0-k32",
                        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
                        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
                    }
                else:
                    self.alphabet = "e4m3"
                    base_required = {
                        "layer": str(self.layer),
                        "rank": str(self.tp_rank),
                        "world_size": str(self.world_size),
                        "alphabet": "e4m3",
                        "scale": "ue8m0-k32",
                        "law": "procedural-mcg-alpha2",
                        "ldlq": "false",
                        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
                        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
                    }
            else:
                self.alphabet = "e4m3"
                if bits_text not in {"2", "3", "4", "5"}:
                    raise RuntimeError(f"invalid P8 trellis rate: {bits_text!r}")
                self.trellis_bits = int(bits_text)
                base_required = {
                    "layer": str(self.layer),
                    "rank": str(self.tp_rank),
                    "world_size": str(self.world_size),
                    "bits": bits_text,
                    "alphabet": "e4m3",
                    "scale": "ue8m0-k32",
                    "law": "procedural-mcg-alpha2",
                    "ldlq": "false",
                }
            identity_schema = schema in {
                "glm53-p8-identity-mcg-tp4-rank.v1",
                "glm53-p8-mcg-tp4-rank.v2",
            }
            scale_component_schema = schema == P8_SCALE_COMPONENT_SCHEMA
            full_coupled_schema = schema in {
                P8_COUPLED_SCHEMA.replace("tp4", f"tp{self.world_size}"),
                PER_EXPERT_SCHEMA,
                PER_EXPERT_SCHEMA_V2,
            }
            if self.world_size != 4 and not full_coupled_schema:
                raise RuntimeError(
                    f"TP{self.world_size} port only supports the full-coupled schema"
                )
            if (
                not (identity_schema or scale_component_schema or full_coupled_schema)
                or any(
                    metadata.get(key) != value for key, value in base_required.items()
                )
                or (identity_schema and metadata.get("boundary") != "identity")
            ):
                raise RuntimeError(f"invalid P8 native sidecar metadata: {metadata}")
            if not per_expert_v2_schema:
                try:
                    validate_alphabet_and_compander(
                        metadata, law=str(metadata.get("law", ""))
                    )
                except ValueError as error:
                    raise RuntimeError(str(error)) from error
            if per_expert_v2_schema:
                source_design_sha256 = metadata.get("rate_assignment_sha256")
                if (
                    not isinstance(source_design_sha256, str)
                    or len(source_design_sha256) != 64
                    or any(c not in "0123456789abcdef" for c in source_design_sha256)
                ):
                    raise RuntimeError(
                        "per-expert v2 sidecar lacks valid rate_assignment_sha256"
                    )
                if (
                    expected_design_sha256 is not None
                    and source_design_sha256 != expected_design_sha256
                ):
                    raise RuntimeError("per-expert v2 rate_assignment_sha256 mismatch")
            elif full_coupled_schema or schema in {
                "glm53-p8-mcg-tp4-rank.v2",
                P8_SCALE_COMPONENT_SCHEMA,
                P8_COUPLED_SCHEMA,
            }:
                if (
                    not isinstance(source_design_sha256, str)
                    or len(source_design_sha256) != 64
                    or any(
                        char not in "0123456789abcdef" for char in source_design_sha256
                    )
                ):
                    raise RuntimeError("v2 P8 sidecar lacks a valid source design hash")
                if (
                    expected_design_sha256 is not None
                    and source_design_sha256 != expected_design_sha256
                ):
                    raise RuntimeError("P8 sidecar does not match the expected design")
            elif expected_design_sha256 is not None:
                raise RuntimeError(
                    "historical P8 sidecars cannot satisfy a v2 design pin"
                )
            src_keys = set(src.keys())
            if self.external_stream_pool and not per_expert_schema:
                raise RuntimeError(
                    "external_stream_pool requires per-expert rate sidecar"
                )
            if per_expert_schema:
                expert_rate_u8 = src.get_tensor("expert_rate_u8")
                expert_slot_u16 = src.get_tensor("expert_slot_u16")
                w13 = None
                w2 = None
            else:
                w13 = src.get_tensor("w13_trellis")
                w2 = src.get_tensor("w2_trellis")
            w13_csf_raw = None
            w2_csf_raw = None
            if "w13_scale_csf_base" in src_keys and self.csf_inline_scales:
                if metadata.get("csf_encoding") not in CSF_ROW_BASE_ACCEPTED:
                    raise RuntimeError(
                        f"unsupported row-base CSF encoding: {metadata.get('csf_encoding')!r}"
                    )
                num_e = (
                    int(expert_rate_u8.shape[0])
                    if per_expert_schema
                    else int(w13.shape[1])
                )
                w13_csf_raw = (
                    src.get_tensor("w13_scale_csf_base"),
                    src.get_tensor("w13_scale_csf_bitplane"),
                    src.get_tensor("w13_scale_csf_exceptions"),
                    src.get_tensor("w13_scale_csf_exc_index"),
                )
                w2_csf_raw = (
                    src.get_tensor("w2_scale_csf_base"),
                    src.get_tensor("w2_scale_csf_bitplane"),
                    src.get_tensor("w2_scale_csf_exceptions"),
                    src.get_tensor("w2_scale_csf_exc_index"),
                )
                for sname, csf_raw, sshape in (
                    (
                        "w13_scale_ue8m0",
                        w13_csf_raw,
                        (num_e, 2 * intermediate, hidden // 32),
                    ),
                    (
                        "w2_scale_ue8m0",
                        w2_csf_raw,
                        (num_e, hidden, intermediate // 32),
                    ),
                ):
                    exp_h = metadata.get(f"sha256_{sname}")
                    if (
                        exp_h is not None
                        and sha256_row_base_csf_plane(*csf_raw, shape=sshape) != exp_h
                    ):
                        raise RuntimeError(
                            f"expanded CSF scale hash mismatch for {sname}"
                        )
                w13_scale = None
                w2_scale = None
            elif "w13_scale_ue8m0" in src_keys:
                if self.csf_inline_scales:
                    raise RuntimeError(
                        "csf_inline_scales requires row-base CSF weight scale tensors"
                    )
                w13_scale = src.get_tensor("w13_scale_ue8m0")
                w2_scale = src.get_tensor("w2_scale_ue8m0")
            elif "w13_scale_csf_base" in src_keys:
                if metadata.get("csf_encoding") not in CSF_ROW_BASE_ACCEPTED:
                    raise RuntimeError(
                        f"unsupported row-base CSF encoding: {metadata.get('csf_encoding')!r}"
                    )
                num_e = (
                    int(expert_rate_u8.shape[0])
                    if per_expert_schema
                    else int(w13.shape[1])
                )
                w13_scale = decode_row_base_csf_plane(
                    src.get_tensor("w13_scale_csf_base"),
                    src.get_tensor("w13_scale_csf_bitplane"),
                    src.get_tensor("w13_scale_csf_exceptions"),
                    src.get_tensor("w13_scale_csf_exc_index"),
                    shape=(num_e, 2 * intermediate, hidden // 32),
                )
                w2_scale = decode_row_base_csf_plane(
                    src.get_tensor("w2_scale_csf_base"),
                    src.get_tensor("w2_scale_csf_bitplane"),
                    src.get_tensor("w2_scale_csf_exceptions"),
                    src.get_tensor("w2_scale_csf_exc_index"),
                    shape=(num_e, hidden, intermediate // 32),
                )
                for sname, stensor in (
                    ("w13_scale_ue8m0", w13_scale),
                    ("w2_scale_ue8m0", w2_scale),
                ):
                    exp_h = metadata.get(f"sha256_{sname}")
                    if exp_h is not None and _p8_tensor_sha256(stensor) != exp_h:
                        raise RuntimeError(
                            f"expanded CSF scale hash mismatch for {sname}"
                        )
            else:
                raise RuntimeError(
                    "P8 sidecar missing UE8M0 or row-base CSF weight scales"
                )
            scale_tensors = (
                {name: src.get_tensor(name) for name in SCALE_NAMES}
                if scale_component_schema or full_coupled_schema
                else None
            )
            if scale_tensors is not None and "coupled_sign_draw_u8" in src_keys:
                scale_tensors["coupled_sign_draw_u8"] = src.get_tensor(
                    "coupled_sign_draw_u8"
                )
            if per_expert_schema and not self.external_stream_pool:
                w13_banks = {
                    name: src.get_tensor(f"w13_trellis_{name}")
                    for name in declared_rate_set
                    if f"w13_trellis_{name}" in src_keys
                }
                w2_banks = {
                    name: src.get_tensor(f"w2_trellis_{name}")
                    for name in declared_rate_set
                    if f"w2_trellis_{name}" in src_keys
                }
            else:
                w13_banks = {}
                w2_banks = {}
        self.source_design_sha256 = source_design_sha256
        if per_expert_schema:
            experts = int(expert_rate_u8.shape[0])
            counts = {
                name: int(str(metadata.get(f"experts_{name}", "0")))
                for name in RATE_CODE
            }
            if experts <= 0 or sum(counts.values()) != experts:
                raise RuntimeError(
                    f"invalid per-expert rate counts: {counts} for {experts} experts"
                )
            if tuple(expert_slot_u16.shape) != (experts,):
                raise RuntimeError("unexpected per-expert slot table shape")
            for name in RATE_CODE:
                expected_slot = 0
                for expert in range(experts):
                    if int(expert_rate_u8[expert]) != RATE_CODE[name]:
                        continue
                    if int(expert_slot_u16[expert]) != expected_slot:
                        raise RuntimeError(
                            f"per-expert {name} slots are not ascending from zero"
                        )
                    expected_slot += 1
            for name, count in counts.items():
                if count and name not in declared_rate_set:
                    raise RuntimeError(
                        f"per-expert {name} count is {count}, outside rate_set {declared_rate_set}"
                    )
                actual = int((expert_rate_u8 == RATE_CODE[name]).sum().item())
                if actual != count:
                    raise RuntimeError(
                        f"per-expert {name} count is {actual}, metadata says {count}"
                    )
                expected_w13 = (
                    2,
                    count,
                    hidden // 16,
                    intermediate // 16,
                    2 * RATE_TILE_U32[name],
                )
                expected_w2 = (
                    count,
                    intermediate // 16,
                    hidden // 16,
                    2 * RATE_TILE_U32[name],
                )
                if not self.external_stream_pool:
                    w13_bank = w13_banks.get(name) if count else None
                    w2_bank = w2_banks.get(name) if count else None
                    if count and (
                        w13_bank is None or tuple(w13_bank.shape) != expected_w13
                    ):
                        raise RuntimeError(
                            f"unexpected {name} W13 bank shape {None if w13_bank is None else tuple(w13_bank.shape)}"
                        )
                    if count and (
                        w2_bank is None or tuple(w2_bank.shape) != expected_w2
                    ):
                        raise RuntimeError(
                            f"unexpected {name} W2 bank shape {None if w2_bank is None else tuple(w2_bank.shape)}"
                        )
                    if count == 0 and (
                        f"w13_trellis_{name}" in src_keys
                        or f"w2_trellis_{name}" in src_keys
                    ):
                        raise RuntimeError(
                            f"empty per-expert {name} bank carries tensors"
                        )
            self.per_expert_rates = True
            self.rate_set = declared_rate_set
        else:
            experts = int(w13.shape[1])
            stream_words = 16 * self.trellis_bits
            if tuple(w13.shape) != (
                2,
                experts,
                hidden // 16,
                intermediate // 16,
                stream_words,
            ):
                raise RuntimeError(f"unexpected W13 trellis shape {tuple(w13.shape)}")
            if tuple(w2.shape) != (
                experts,
                intermediate // 16,
                hidden // 16,
                stream_words,
            ):
                raise RuntimeError(f"unexpected W2 trellis shape {tuple(w2.shape)}")
            self.per_expert_rates = False
            self.rate_set = (f"k{self.trellis_bits}",)
        if w13_scale is not None:
            if tuple(w13_scale.shape) != (experts, 2 * intermediate, hidden // 32):
                raise RuntimeError(
                    f"unexpected W13 scale shape {tuple(w13_scale.shape)}"
                )
            if tuple(w2_scale.shape) != (experts, hidden, intermediate // 32):
                raise RuntimeError(f"unexpected W2 scale shape {tuple(w2_scale.shape)}")
        self.experts = experts
        self.scale_component = None
        self.full_coupled = bool(full_coupled_schema)
        if self.csf_inline_scales and not self.full_coupled:
            raise ValueError("csf_inline_scales requires the full-coupled P8 owners")
        if self.compact_scale_storage and not self.full_coupled:
            raise ValueError("compact scales require the external full-coupled owners")
        if (
            self.full_coupled
            and expected_transform_sha256 is None
            and not per_expert_v2_schema
        ):
            raise RuntimeError(
                "full-coupled P8 requires an externally pinned encoder transform"
            )
        if scale_tensors is not None:
            if per_expert_v2_schema:
                self.scale_component = validate_coupled_per_expert_v2_component(
                    metadata,
                    scale_tensors,
                    layer=self.layer,
                    rank=self.tp_rank,
                    experts=experts,
                    hidden=hidden,
                    intermediate=intermediate,
                    world_size=self.world_size,
                    expected_assignment_sha256=expected_design_sha256,
                )
            else:
                validator = (
                    validate_coupled_component
                    if self.full_coupled
                    else validate_scale_component
                )
                validator_kwargs = (
                    {} if self.world_size == 4 else {"world_size": self.world_size}
                )
                if self.full_coupled:
                    validator_kwargs["expected_transform_sha256"] = (
                        expected_transform_sha256
                    )
                component_metadata = dict(metadata)
                if per_expert_schema:
                    component_metadata["schema"] = P8_COUPLED_SCHEMA.replace(
                        "tp4", f"tp{self.world_size}"
                    )
                self.scale_component = validator(
                    component_metadata,
                    scale_tensors,
                    layer=self.layer,
                    rank=self.tp_rank,
                    experts=experts,
                    hidden=hidden,
                    intermediate=intermediate,
                    **validator_kwargs,
                )
            grouped = (
                not self.small_m_scheduler
                and (
                    self.force_materialized is True
                    or (
                        self.full_coupled
                        and self.deterministic_output
                        and self.force_materialized is None
                    )
                )
                and self.grouped_tile_m in (0, 32, 64)
            )
            if not (grouped or (self.small_m_scheduler and self.fc1_tile_n == 128)):
                raise RuntimeError(
                    "P8 scale component requires the grouped owners or the M1 N128 "
                    "owner path"
                )
        # The trellis storage is byte-for-byte the same size as the packed
        # E2M1 descriptor carrier expected by the inherited W4A8 launch ABI.
        # Alias it for the descriptor-only arguments instead of allocating a
        # second ~0.9 GiB of unread dummy weights per layer and TP rank.  The
        # kernel reads the procedural stream through the uint32 pointers below;
        # it never dereferences the descriptor carrier values.
        if self.external_stream_pool:
            if not self.per_expert_rates:
                raise RuntimeError(
                    "external_stream_pool requires per-expert rate sidecar"
                )
            self.w13_stream = self._validate_external_stream_pool(external_stream_pool)
            self.w2_stream = self.w13_stream
            self.expert_rate = copy_to_device_constant(
                expert_rate_u8.detach().to(dtype=torch.int32), self.device
            )
            # Dynamic 16-byte-aligned 64-bit uint32-word offset tables (multiples
            # of 4 uint32 words, required by 16-byte cp.async.cg loads) updated
            # in-place by the caller before each inference launch against the
            # external pool. ``w13_expert_base`` aliases ``w13_expert_base_upload``
            # as a (2, E) view ([0, e] = gate, [1, e] = up) so writes through
            # either handle stay coherent; zero init permits safe autotune/warmup
            # launches against the bound pool prior to dynamic page-in.
            self.w13_expert_base_upload = torch.zeros(
                (2 * experts,), dtype=torch.int64, device=self.device
            )
            self.w13_expert_base = self.w13_expert_base_upload.view(
                experts, 2
            ).transpose(0, 1)
            self.w2_expert_base = torch.zeros(
                (experts,), dtype=torch.int64, device=self.device
            )
        elif self.per_expert_rates:
            w13_cpu, w2_cpu, rates_cpu, w13_base_cpu, w2_base_cpu = (
                pack_per_expert_streams_cpu(
                    w13_banks,
                    w2_banks,
                    expert_rate_u8,
                    expert_slot_u16,
                    rate_set=self.rate_set,
                    hidden=hidden,
                    intermediate=intermediate,
                )
            )
            self.w13_stream = w13_cpu.to(device=self.device).reshape(-1).contiguous()
            self.w2_stream = w2_cpu.to(device=self.device).reshape(-1).contiguous()
            self.expert_rate = copy_to_device_constant(rates_cpu, self.device)
            self.w13_expert_base = copy_to_device_constant(w13_base_cpu, self.device)
            self.w2_expert_base = copy_to_device_constant(w2_base_cpu, self.device)
            self.w13_expert_base_upload = copy_to_device_constant(
                w13_base_cpu.transpose(0, 1).reshape(-1), self.device
            )
        else:
            w13_stream_storage = w13.to(device=self.device).contiguous()
            w2_stream_storage = w2.to(device=self.device).contiguous()
            self.w13_stream = w13_stream_storage.view(torch.int32).reshape(-1)
            self.w2_stream = w2_stream_storage.view(torch.int32).reshape(-1)
            uniform_name = f"k{self.trellis_bits}"
            self.expert_rate = allocate_constant(
                (experts,),
                dtype=torch.int32,
                device=self.device,
            ).fill_(RATE_CODE[uniform_name])
            uniform_tile = RATE_TILE_U32[uniform_name]
            w13_half_expert = (hidden // 16) * (intermediate // 16) * uniform_tile
            w13_half = experts * w13_half_expert
            w13_base_cpu = torch.empty((2, experts), dtype=torch.int64)
            w13_base_cpu[0] = torch.arange(experts, dtype=torch.int64) * w13_half_expert
            w13_base_cpu[1] = w13_base_cpu[0] + w13_half
            self.w13_expert_base = copy_to_device_constant(w13_base_cpu, self.device)
            self.w13_expert_base_upload = copy_to_device_constant(
                w13_base_cpu.transpose(0, 1).reshape(-1), self.device
            )
            self.w2_expert_base = copy_to_device_constant(
                torch.arange(experts, dtype=torch.int64)
                * ((intermediate // 16) * (hidden // 16) * uniform_tile),
                self.device,
            )
        if self.csf_inline_scales:
            assert w13_csf_raw is not None and w2_csf_raw is not None
            self.w13_csf_payload = pack_row_base_csf_to_block_payload(
                *w13_csf_raw,
                experts=experts,
                rows=2 * intermediate,
                columns=hidden // 32,
                group_rows=intermediate,
                device=self.device,
            )
            self.w2_csf_payload = pack_row_base_csf_to_block_payload(
                *w2_csf_raw,
                experts=experts,
                rows=hidden,
                columns=intermediate // 32,
                group_rows=None,
                device=self.device,
            )
            self.w13_sfb = self.w13_csf_payload.storage.view(torch.int32).reshape(-1)
            self.w2_sfb = self.w2_csf_payload.storage.view(torch.int32).reshape(-1)
            self.w13_scale_mx = self.w13_sfb
            self.w2_scale_mx = self.w2_sfb
        else:
            self.w13_csf_payload = None
            self.w2_csf_payload = None
            w13_scale = w13_scale.to(device=self.device).contiguous()
            w2_scale = w2_scale.to(device=self.device).contiguous()
            # The monolithic kernel consumes the logical [E, N, K/32] UE8M0
            # plane through the sfb_*_mx ABI slots.  The split materialized
            # kernels consume a separately repacked copy through *_sfb_rp.
            # Keep both representations: a one-byte sentinel in the logical slots
            # is an out-of-bounds scale read, not an identity scale.
            self.w13_scale_mx = w13_scale.reshape(-1)
            self.w2_scale_mx = w2_scale.reshape(-1)
            self.w13_sfb = _e8m0_scale_to_w4a8_sfb_inplace(
                w13_scale.clone(),
                weight_E=experts,
                rows=2 * intermediate,
                k_dim=hidden,
                gated_half_rows=intermediate,
            ).reshape(-1)
            self.w2_sfb = _e8m0_scale_to_w4a8_sfb_inplace(
                w2_scale.clone(),
                weight_E=experts,
                rows=hidden,
                k_dim=intermediate,
            ).reshape(-1)
            if self.compact_scale_storage:
                # Full coupling forces external materialized FC1/FC2 for every M.
                # Logical-scale ABI arguments remain non-null aliases, but are
                # not read by those owners. Never enable for a monolithic arm.
                # This is opt-in pending device closure against separate storage.
                self.w13_scale_mx = self.w13_sfb
                self.w2_scale_mx = self.w2_sfb
        # These are descriptor carriers only; they alias the trellis storage
        # above and therefore add zero payload bytes.  Their trailing extent is
        # the PACKED row length, which is bits/8 bytes per weight: hidden // 2
        # only at K4.  Deriving it from the stored rate keeps K4 byte-identical
        # while letting K3 and K5 describe their own shorter or longer rows.
        self.w13_dummy, self.w2_dummy = self._build_dummy_descriptors(
            self.w13_stream, self.w2_stream
        )
        self.sentinel = allocate_constant(
            (1,), dtype=torch.uint8, device=self.device
        ).zero_()
        # NPK never dereferences the LUT pointer; one zero byte stands in for it.
        self.zero_lut = allocate_constant(
            (1,), dtype=torch.uint8, device=self.device
        ).zero_()
        self.zero_rotation = allocate_constant(
            (1,), dtype=torch.float16, device=self.device
        ).zero_()
        self.scale_component_packed = (
            copy_to_device_constant(self.scale_component.packed, self.device)
            if self.scale_component is not None
            else self.zero_rotation
        )
        self.ones = allocate_constant(
            (experts,), dtype=torch.float32, device=self.device
        ).fill_(1.0)
        if (
            self.small_m_scheduler
            or self.full_coupled
            or self.scale_component is not None
        ) and not (1 <= self.experts <= P8_MAX_EXPERTS):
            raise ValueError(
                f"P8 full-coupled, scale-sandwich, and small-M runtimes require "
                f"1..{P8_MAX_EXPERTS} experts; got {self.experts}"
            )
        if (
            self.small_m_scheduler
            or self.full_coupled
            or self.scale_component is not None
        ) and self.swiglu_limit != 10.0:
            raise ValueError(
                "P8 full-coupled, scale-sandwich, and small-M runtimes require swiglu_limit == 10.0; "
                f"got {self.swiglu_limit}"
            )
        # Every stored rate compiles both owners: the small-M (M1) arm for the
        # row counts it serves and the fused grouped arm for the rest. The
        # grouped owner is the M32-or-M64/N128 arm the tile policy or a raced
        # or pinned ``P8LaunchConfig`` selects: ``select_tile`` gives M32
        # through 128 rows and M64 above, and each tile has its own FC1/FC2
        # programs. Grouped work is never replayed row by row through the M1
        # kernel, and a non-K4 layer takes the same native path as K4 (see
        # ``__call__``).
        self._compiled: dict[tuple, _CompiledArm] = {}
        self._coupled_reducer = None
        self._coupled_reducer_accum = None
        # Every setting that selects or specializes a launched program, as the
        # metadata a compile job carries: a change to any field is a different
        # program, so planned keys equal launched keys only when both are built
        # from this spec. ``launch_spec`` derives the spec of one raced
        # ``P8LaunchConfig`` from it. ``self.tp_rank`` is deliberately not one:
        # it selects and verifies this rank's sidecar slice, and no launched
        # kernel receives it (see ``P8ProgramSpec``).
        self.program_spec = P8ProgramSpec.from_options(
            self.options,
            rate_set=self.rate_set,
            alphabet=self.alphabet,
            experts=self.experts,
            hidden=self.hidden,
            intermediate=self.intermediate,
            topk=self.topk,
            swiglu_limit=self.swiglu_limit,
            full_coupled=self.full_coupled,
            scale_sandwich=self.scale_component is not None,
        )
        # The compile job that declares every program a call launches.
        self.program_declaration = (P8_PROGRAM_FACTORY, self.program_spec)

    def _validate_external_stream_pool(
        self, external_stream_pool: torch.Tensor
    ) -> torch.Tensor:
        if (
            not isinstance(external_stream_pool, torch.Tensor)
            or external_stream_pool.device != self.device
            or not external_stream_pool.is_contiguous()
            or external_stream_pool.data_ptr() % 16 != 0
            or external_stream_pool.nbytes % 16 != 0
        ):
            raise ValueError(
                "external_stream_pool must be a contiguous 16-byte-aligned "
                "tensor on device with byte size divisible by 16"
            )
        return external_stream_pool.view(torch.uint8).reshape(-1).view(torch.int32)

    def _build_dummy_descriptors(
        self, w13_stream: torch.Tensor, w2_stream: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        experts, hidden, intermediate = self.experts, self.hidden, self.intermediate
        w13_bytes = w13_stream.numel() * 4
        w2_bytes = w2_stream.numel() * 4
        if self.external_stream_pool:
            # Zero-initialized base tables read from offset 0 during warmup/autotune
            # prior to dynamic page-in, so the bound pool must fit at least one
            # max-rate expert slab for both W13 (gate/up) and W2.
            min_expert_bytes = (
                (hidden // 16) * (intermediate // 16) * max_tile_u32(self.rate_set) * 4
            )
            if w13_bytes < min_expert_bytes or w2_bytes < min_expert_bytes:
                raise ValueError(
                    f"P8 external stream pool too small for a single max-rate expert "
                    f"slab: need >= {min_expert_bytes} bytes, have "
                    f"({w13_bytes}, {w2_bytes})"
                )
            w13_row_bytes = 16
            w2_row_bytes = 16
        else:
            w13_row_bytes = w13_bytes // (experts * 2 * intermediate)
            w2_row_bytes = w2_bytes // (experts * hidden)
        w13_dummy_bytes = experts * 2 * intermediate * w13_row_bytes
        w2_dummy_bytes = experts * hidden * w2_row_bytes
        if w13_dummy_bytes > w13_bytes or w2_dummy_bytes > w2_bytes:
            raise ValueError(
                f"P8 stream pool too small for dummy descriptors: need "
                f"({w13_dummy_bytes}, {w2_dummy_bytes}) bytes, have "
                f"({w13_bytes}, {w2_bytes})"
            )
        w13_dummy = (
            w13_stream.view(torch.uint8)
            .reshape(-1)[:w13_dummy_bytes]
            .reshape(experts, 2 * intermediate, w13_row_bytes)
        )
        w2_dummy = (
            w2_stream.view(torch.uint8)
            .reshape(-1)[:w2_dummy_bytes]
            .reshape(experts, hidden, w2_row_bytes)
        )
        return w13_dummy, w2_dummy

    def bind_external_stream_pool(self, external_stream_pool: torch.Tensor) -> None:
        """Atomically rebind external trellis stream storage (e.g., DEVICE_POOL) before attachment.

        Resets ``w13_expert_base_upload`` (aliased by ``w13_expert_base``) and
        ``w2_expert_base`` in-place to zero after validation succeeds so stale
        offsets from a previous pool cannot survive a rebind. Callers then update
        these tables in-place with 16-byte-aligned 64-bit uint32-word offsets
        (multiples of 4 uint32 words; required by 16-byte cp.async.cg loads)
        into the bound pool before launching inference.
        """
        if not self.external_stream_pool:
            raise RuntimeError(
                "bind_external_stream_pool requires an external_stream_pool P8 runtime"
            )
        stream = self._validate_external_stream_pool(external_stream_pool)
        w13_dummy, w2_dummy = self._build_dummy_descriptors(stream, stream)
        self.w13_stream = stream
        self.w2_stream = stream
        self.w13_dummy = w13_dummy
        self.w2_dummy = w2_dummy
        # Restore zero-init warmup safety asynchronously without replacing
        # tensor handles or breaking the w13_expert_base alias.
        self.w13_expert_base_upload.zero_()
        self.w2_expert_base.zero_()

    def launch_spec(self, config: P8LaunchConfig | None = None) -> P8ProgramSpec:
        """The program spec of one launch configuration."""

        return launch_spec(self.program_spec, config)

    def scratch_specs(
        self, device: torch.device, tokens: int, config: P8LaunchConfig | None = None
    ) -> tuple:
        """The one caller-owned buffer every call of 1 to ``tokens`` rows fits."""

        return (
            scratch_buffer_spec(
                "trellismx_p8",
                nbytes=p8_capacity_scratch_nbytes(self.launch_spec(config), tokens),
                device=torch.device(device),
                alignment=P8_ARENA_ALIGNMENT,
            ),
        )

    def _arm_capabilities(
        self,
        *,
        small_m: bool,
        materialized: bool,
        tile_m: int,
    ) -> tuple[bool, bool, bool]:
        """Return ``(is_rp2, is_m16_1plane, is_m64_prefill)`` for an arm."""
        return arm_capabilities(
            self.program_spec,
            small_m=small_m,
            materialized=materialized,
            tile_m=tile_m,
        )

    def scratch_views(
        self,
        tokens: int,
        scratch: torch.Tensor,
        config: P8LaunchConfig | None = None,
    ) -> dict[str, object]:
        """Expose arena views and active input/route contract for Wave 3 persistent-layer fusion."""
        m = int(tokens)
        spec = self.launch_spec(config)
        materialized, small_m = _select_arm(spec, m)
        arm = self._compile(spec, materialized, small_m=small_m, expected_m=m)
        tile_m = arm.tile_m
        layout = p8_scratch_layout_for(spec, m)
        arena = self._workspace(scratch, layout)
        packed_a = layout.view(arena, "packed_a")
        scale_flat = layout.view(arena, "scale_flat")
        route_output = layout.view(arena, ROUTE_OUTPUT)
        is_rp2, is_m16_1plane, is_m64_prefill = self._arm_capabilities(
            small_m=small_m, materialized=materialized, tile_m=tile_m
        )
        gate_up_suh = self.scale_component_packed[: self.hidden]
        svh_off = self.hidden + 3 * self.experts * self.intermediate
        down_svh = self.scale_component_packed[svh_off : svh_off + self.hidden]
        return {
            "packed_a": packed_a,
            "scale_flat": scale_flat,
            "route_output": route_output,
            "fp16_route_output": bool(arm.fp16_route_output),
            "p8_input_mode": "rp2" if is_rp2 else "1plane",
            "rp2_stride": int(spec.rp2_stride) if is_rp2 else 0,
            "supports_prepacked_input": bool(is_rp2 or is_m16_1plane or is_m64_prefill),
            "gate_up_suh": gate_up_suh,
            "down_svh": down_svh,
        }

    def run_routed_fc1_fc2(
        self,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        scratch: torch.Tensor,
        x: torch.Tensor | None = None,
        config: P8LaunchConfig | None = None,
        reserve_sms: int = 0,
        prepacked_input: bool = True,
    ) -> tuple[torch.Tensor, bool]:
        """Launch P8 route-table + FC1 + FC2 only, leaving raw route outputs in scratch.

        When ``prepacked_input=True``, assumes ``TrellisMXPreFFNMegakernel`` already
        wrote P8's ``packed_a`` and ``scale_flat`` arena views and skips redundant
        input-boundary H512/suh/H128/MXFP8 work. Skips standalone ``P8CoupledTopKSumKernel``
        so ``TrellisMXPostFFNMegakernel`` can consume ``route_output`` via PDL.
        """
        if not self.full_coupled or not self.deterministic_output:
            raise RuntimeError(
                "run_routed_fc1_fc2 requires full_coupled and deterministic_output"
            )
        m = int(topk_ids.shape[0])
        _validate_routing_tensor(
            "topk_ids",
            topk_ids,
            shape=(m, self.topk),
            device=self.device,
            dtypes=(torch.int32,),
        )
        _validate_routing_tensor(
            "topk_weights",
            topk_weights,
            shape=(m, self.topk),
            device=self.device,
            dtypes=(torch.float32,),
        )
        spec = self.launch_spec(config)
        materialized, small_m = _select_arm(spec, m)
        arm = self._compile(spec, materialized, small_m=small_m, expected_m=m)
        tile_m = arm.tile_m
        layout = p8_scratch_layout_for(spec, m)
        arena = self._workspace(scratch, layout)
        buffers = {name: layout.view(arena, name) for name in layout.names()}
        packed_a = buffers["packed_a"]
        scale_flat = buffers["scale_flat"]
        kernel_output = buffers[ROUTE_OUTPUT]
        if m == 0:
            return kernel_output, bool(arm.fp16_route_output)
        is_rp2, is_m16_1plane, is_m64_prefill = self._arm_capabilities(
            small_m=small_m, materialized=materialized, tile_m=tile_m
        )
        supports_prepacked = bool(is_rp2 or is_m16_1plane or is_m64_prefill)
        if prepacked_input and not supports_prepacked:
            raise RuntimeError(
                "run_routed_fc1_fc2(prepacked_input=True) is not supported for this arm "
                f"(small_m={small_m}, materialized={materialized}, tile_m={tile_m})"
            )
        if not prepacked_input:
            if (
                x is None
                or x.dtype != torch.bfloat16
                or tuple(x.shape) != (m, self.hidden)
                or x.device != self.device
                or not x.is_contiguous()
                or x.data_ptr() % 16
            ):
                raise RuntimeError(
                    "run_routed_fc1_fc2(prepacked_input=False) requires contiguous 16B-aligned BF16 x"
                )
        skip_all_clear = bool(
            (self.rp2_skip_input_clear and is_rp2)
            or (not self.debug_capture and (is_m16_1plane or is_m64_prefill))
        )
        if not skip_all_clear:
            clear_start = layout.region(INTERMEDIATE).offset if prepacked_input else 0
            for offset, nbytes in p8_clear_spans(
                layout, start=clear_start, skip=(ROUTE_OUTPUT,)
            ):
                arena.narrow(0, offset, nbytes).zero_()
        effective_sms = effective_cooperative_sms(self.device, reserve_sms)
        config_mac = 0 if config is None else config.mac
        noncoop_grouped = bool(is_m16_1plane or is_m64_prefill)
        if noncoop_grouped and self.mac_override is None and not config_mac:
            launch_mac = effective_sms
        else:
            launch_mac = resolve_grid_cap(
                m,
                arm=arm.mac,
                config=config_mac,
                policy=self.grid_policy,
                pin=self.mac_override,
                max_clusters=effective_sms,
            )
        # Bit 1 (2): skip internal FP16 reducer; Bit 2 (4): skip redundant input prep.
        mode_flags = 2 | (4 if prepacked_input else 0)
        x_in = packed_a if x is None else x
        flat_ids = topk_ids.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        launch_stream = current_cuda_stream()
        require_dynamic_min_compute_sms(
            arm.compiled,
            max_active_clusters=launch_mac,
            reserve_sms=0,
            device=self.device,
            stream=launch_stream,
            owner="P8DynamicKernelBackend",
            uses_cooperative_frontend=arm.uses_cooperative_frontend,
            ctas_per_sm=1,
            external_materialized_fc1=arm.external_materialized_fc1,
        )
        arm.compiled(
            _gptr(cutlass.BFloat16, x_in),
            _gptr(cutlass.Int32, flat_ids, 4),
            _gptr(cutlass.Float32, flat_weights, 4),
            _gptr(cutlass.Float4E2M1FN, packed_a),
            _gptr(cutlass.Float8E4M3FN, scale_flat),
            _gptr(cutlass.Uint8, packed_a),
            _gptr(cutlass.Uint8, scale_flat),
            _gptr(cutlass.Uint32, buffers[INTERMEDIATE]),
            buffers["barrier_count"],
            buffers["barrier_epoch"],
            buffers["pair_head"],
            buffers["producers_done"],
            buffers["all_published"],
            buffers["task_head"],
            buffers["task_tail"],
            _gptr(cutlass.Int32, buffers["task_ready"], 4),
            _gptr(cutlass.Int32, buffers["task_expert"], 4),
            _gptr(cutlass.Int32, buffers["task_m_tile"], 4),
            _gptr(cutlass.Int32, buffers["task_slice_begin"], 4),
            _gptr(cutlass.Int32, buffers["task_slice_count"], 4),
            _gptr(cutlass.Int32, buffers["task_valid_rows"], 4),
            _gptr(cutlass.Int32, buffers["tile_write_count"], 4),
            self.w13_dummy,
            _gptr(cutlass.Float8E4M3FN, self.sentinel),
            self.w2_dummy,
            _gptr(cutlass.Float8E4M3FN, self.sentinel),
            _gptr(cutlass.Uint8, self.w13_scale_mx),
            _gptr(cutlass.Uint8, self.w2_scale_mx),
            _gptr(cutlass.Uint8, self.sentinel),
            _gptr(cutlass.Uint8, self.sentinel),
            _gptr(cutlass.Uint32, self.w13_stream),
            _gptr(cutlass.Uint32, self.w13_sfb),
            _gptr(cutlass.Uint32, self.w2_stream),
            _gptr(cutlass.Uint32, self.w2_sfb),
            buffers["row_counts"],
            buffers["expert_write_rows"],
            buffers["expert_tile_base"],
            self.ones,
            self.ones,
            self.ones,
            self.ones,
            _gptr(cutlass.Float32, kernel_output),
            _gptr(cutlass.Int32, buffers["token_map"], 4),
            _gptr(cutlass.Float32, buffers["token_weights"], 4),
            m,
            m * self.topk,
            m * self.topk,
            layout.region("token_map").shape[0],
            layout.region("task_ready").shape[0],
            layout.region("tile_write_count").shape[0],
            launch_mac,
            0,
            mode_flags,
            0,
            0,
            launch_stream,
            _gptr(cutlass.Uint8, self.zero_lut),
            _gptr(cutlass.Float16, self.scale_component_packed),
            expert_rate_ptr=_gptr(cutlass.Int32, self.expert_rate, 4),
            w13_expert_base_ptr=_gptr(cutlass.Int64, self.w13_expert_base_upload, 8),
            w2_expert_base_ptr=_gptr(cutlass.Int64, self.w2_expert_base, 8),
            final_output_ptr=_gptr(cutlass.BFloat16, packed_a),
        )
        return kernel_output, bool(arm.fp16_route_output)

    def _workspace(self, scratch, layout):
        """The caller's arena, checked against the extents this call needs.

        Missing, wrongly typed, wrongly placed, too small or misaligned storage
        raises; the runtime never allocates one. The launch hands each region's
        pointer to the kernels with ``assumed_align=16``, so an arena whose
        start is not 16-byte aligned would make every region misaligned.
        """

        if scratch is None:
            raise RuntimeError(
                "a P8 call takes its scratch from the caller: bind the plan's "
                "scratch buffer (P8NativeTPMoE.scratch_specs) and pass it"
            )
        return scratch_tensor(
            scratch,
            (
                scratch_buffer_spec(
                    "trellismx_p8",
                    nbytes=layout.nbytes,
                    device=self.device,
                    alignment=P8_ARENA_ALIGNMENT,
                ),
            ),
            owner="P8 native",
        ).narrow(0, 0, layout.nbytes)

    def _compile(
        self,
        spec: P8ProgramSpec,
        materialized: bool,
        small_m: bool = False,
        expected_m: int | None = None,
    ) -> _CompiledArm:
        cache_key = _arm_key(spec, materialized, small_m, expected_m)
        try:
            return self._compiled[cache_key]
        except KeyError as error:
            raise RuntimeError(
                f"P8 arm {cache_key} was not installed before launch"
            ) from error

    def _compile_full_coupled_reducer(self, *, accumulate_output: bool = False):
        if not self.full_coupled:
            raise RuntimeError("coupled reducer requested for non-coupled P8")
        reducer = (
            self._coupled_reducer_accum if accumulate_output else self._coupled_reducer
        )
        if reducer is None:
            raise RuntimeError(
                "the P8 accumulating coupled reducer was not installed before launch"
                if accumulate_output
                else "the P8 coupled reducer was not installed before launch"
            )
        return reducer

    def install_compiled_programs(self, programs, tokens: int, config=None) -> None:
        if not isinstance(programs, _CompiledPrograms):
            raise TypeError(
                "P8 programs must come from compile_p8_programs; got "
                f"{type(programs).__name__}"
            )
        if int(tokens) < 1:
            raise ValueError("a P8 program installation covers at least one row")
        spec = self.launch_spec(config)
        expected = set()
        for rows in p8_capacity_launch_rows(spec, int(tokens)):
            materialized, small_m = _select_arm(spec, rows)
            expected.add(_arm_key(spec, materialized, small_m, expected_m=rows))
        installed = {}
        for key, arm in programs.arms:
            if key not in expected:
                raise RuntimeError(f"P8 program bundle declares unknown arm {key}")
            if key in installed:
                raise RuntimeError(f"P8 program bundle repeats arm {key}")
            if arm.tile_m != key[2] or arm.materialized != key[0]:
                raise RuntimeError(f"P8 program carrier disagrees with arm {key}")
            if not callable(arm.compiled) or not program_keys(arm):
                raise RuntimeError(f"P8 program carrier lacks arm {key}")
            installed[key] = arm
        if set(installed) != expected:
            missing = sorted(expected - set(installed), key=repr)
            raise RuntimeError(f"P8 program bundle lacks arms {missing}")
        if not callable(programs.reducer) or not program_keys(programs.reducer):
            raise RuntimeError("P8 program bundle lacks the coupled reducer")
        if programs.reducer_accum is not None and (
            not callable(programs.reducer_accum)
            or not program_keys(programs.reducer_accum)
        ):
            raise RuntimeError(
                "P8 program bundle lacks the accumulating coupled reducer"
            )
        self._compiled.update(installed)
        self._coupled_reducer = programs.reducer
        if programs.reducer_accum is not None:
            self._coupled_reducer_accum = programs.reducer_accum
        if self.world_size > 1 and self.device.type == "cuda":
            # Eagerly materialize CUDA modules on this device before multi-GPU collective
            # launches so cuModuleLoadData cannot serialize behind a spinning peer Push-v2 kernel.
            with torch.cuda.device(self.device):
                for arm in installed.values():
                    inner = getattr(arm.compiled, "_executable", arm.compiled)
                    if (
                        hasattr(inner, "to")
                        and getattr(inner, "_default_executor", None) is None
                    ):
                        inner._default_executor = inner.to(None)

    @torch.inference_mode()
    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        out: torch.Tensor,
        *,
        scratch: torch.Tensor | object = None,
        config: P8LaunchConfig | None = None,
        reserve_sms: int = 0,
        skip_zero_scatter: bool = False,
    ) -> torch.Tensor:
        """Run one call through the arm its row count selects.

        ``scratch`` is the caller's arena (:meth:`scratch_specs` sizes it): every
        buffer a non-empty call touches is carved out of it, so a call allocates
        neither scratch nor an output, and a non-empty call without a large
        enough 16-byte-aligned arena raises. An empty batch (``m == 0``)
        validates input, routing, output, and determinism contracts and returns
        ``out`` early without touching ``scratch`` or launching a kernel. ``out``
        is the caller's output storage and is required: the arena holds no
        result, so a call never returns storage a later call overwrites.
        ``config`` is the launch configuration the prepared plan selected.
        """
        if (
            x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.hidden
            or x.device != self.device
            or not x.is_contiguous()
            or x.data_ptr() % 16
        ):
            raise RuntimeError(
                f"P8 native input contract mismatch: {x.dtype} {tuple(x.shape)} "
                f"on {x.device}"
            )
        m = int(x.shape[0])
        _validate_routing_tensor(
            "topk_ids",
            topk_ids,
            shape=(m, self.topk),
            device=self.device,
            dtypes=(torch.int32,),
        )
        _validate_routing_tensor(
            "topk_weights",
            topk_weights,
            shape=(m, self.topk),
            device=self.device,
            dtypes=(torch.float32,),
        )
        if out is None:
            raise RuntimeError(
                "a P8 call writes a caller-owned output; pass out= (the arena "
                "holds scratch only)"
            )
        if (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (m, self.hidden)
            or out.device != self.device
            or not out.is_contiguous()
            or out.data_ptr() % 16
        ):
            raise RuntimeError(
                f"P8 native output contract mismatch: {out.dtype} {tuple(out.shape)}"
            )
        if self.full_coupled and not self.deterministic_output:
            # The kernel's grouped output is FP32 and only the coupled
            # deterministic reducer casts it to the BF16 result.
            raise RuntimeError(
                "a full-coupled P8 runtime without its deterministic reducer "
                "has no BF16 output stage"
            )
        if skip_zero_scatter and self.deterministic_output and not self.full_coupled:
            raise ValueError(
                "skip_zero_scatter=True with deterministic_output=True requires "
                "a full-coupled P8 accumulating reducer"
            )
        if m == 0:
            return out
        if self.prefill_chunk_tokens and m > self.prefill_chunk_tokens:
            if not self.full_coupled or self.debug_capture:
                raise RuntimeError(
                    "bounded prefill requires full coupling without debug capture"
                )
            # MoE is token-local. Bound route-output and materialized carrier
            # storage without changing the scheduler batch or attention work.
            # The chunks reuse the caller's arena on the same stream; no host
            # readback or sync.
            for start in range(0, m, self.prefill_chunk_tokens):
                stop = min(start + self.prefill_chunk_tokens, m)
                self(
                    x[start:stop],
                    topk_weights[start:stop],
                    topk_ids[start:stop],
                    out[start:stop],
                    scratch=scratch,
                    config=config,
                    reserve_sms=reserve_sms,
                    skip_zero_scatter=skip_zero_scatter,
                )
            return out
        # Every stored rate has a fused grouped owner, the M32-or-M64/N128
        # arm the tile policy or the raced configuration selects, so a non-K4
        # layer at M>1 runs the same native path as K4 rather than looping the
        # M1 kernel row by row. A rate without a grouped specialization fails
        # closed instead of silently serving at a fraction of the speed.
        if self.scale_component is not None and not self.full_coupled and m != 1:
            raise RuntimeError("P8 scale sandwich supports M=1 only")
        spec = self.launch_spec(config)
        materialized, small_m = _select_arm(spec, m)
        arm = self._compile(spec, materialized, small_m=small_m, expected_m=m)
        tile_m = arm.tile_m
        flat_ids = topk_ids.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        # The same declaration the plan sized the capacity with: the arena the
        # caller bound and the regions this call carves cannot drift apart.
        layout = p8_scratch_layout_for(spec, m)
        arena = self._workspace(scratch, layout)
        # One GPU fill initializes the regions and their alignment padding; the
        # views add no casts, copies, or device kernels. Two spans are skipped,
        # and only because every element of them is written before anything
        # reads it:
        #
        # * The direct RP2 prologue overwrites every high/residual input
        #   payload and scale that a valid route consumes, so only the state
        #   from the intermediate carrier onward is cleared there.
        # * The per-route partial sum (``route_output``, m * top-k * hidden
        #   floats) is written in full by the split FC2 owners before the
        #   reducer reads it: every valid route owns one physical row, and the
        #   scale-sandwich epilogue stores ``hidden`` FP32 columns of it with
        #   plain (non-accumulating) stores, four per lane over all 128-column
        #   output tiles. The monolithic arm never writes it without first
        #   clearing it in its own phase 0, which is the same rule the shared
        #   kernel states where it skips that clear.
        #
        # No other output, intermediate, queue, or routing clear is skipped.
        # The region is declared last, so the clear is the prefix before it
        # plus any alignment padding after it (none at the serving geometry);
        # that padding lies outside every region and no kernel addresses it.
        is_rp2, is_m16_1plane, is_m64_prefill = self._arm_capabilities(
            small_m=small_m, materialized=materialized, tile_m=tile_m
        )
        direct_rp2_clear_skip = bool(
            self.rp2_skip_input_clear
            and small_m
            and self.full_coupled
            and self.p8_input_rowpack
            and self.fc1_broadcast_a
        )
        skip_all_clear = bool(
            (self.rp2_skip_input_clear and is_rp2)
            or (not self.debug_capture and (is_m16_1plane or is_m64_prefill))
        )
        if not skip_all_clear:
            if (
                not small_m
                and self.full_coupled
                and self.deterministic_output
                and self.compact_input_storage
                and tile_m == 64
                and not self.p8_down_remainder
            ):
                clear_start = layout.region("barrier_count").offset
            elif direct_rp2_clear_skip:
                clear_start = layout.region(INTERMEDIATE).offset
            else:
                clear_start = 0
            for offset, nbytes in p8_clear_spans(
                layout,
                start=clear_start,
                skip=(ROUTE_OUTPUT,) if self.deterministic_output else (),
            ):
                arena.narrow(0, offset, nbytes).zero_()
        buffers = {name: layout.view(arena, name) for name in layout.names()}
        packed_a = buffers["packed_a"]
        scale_flat = buffers["scale_flat"]
        intermediate_u32 = buffers[INTERMEDIATE]
        barrier_count = buffers["barrier_count"]
        barrier_epoch = buffers["barrier_epoch"]
        pair_head = buffers["pair_head"]
        producers_done = buffers["producers_done"]
        all_published = buffers["all_published"]
        task_head = buffers["task_head"]
        task_tail = buffers["task_tail"]
        task_ready = buffers["task_ready"]
        task_expert = buffers["task_expert"]
        task_m_tile = buffers["task_m_tile"]
        task_slice_begin = buffers["task_slice_begin"]
        task_slice_count = buffers["task_slice_count"]
        task_valid_rows = buffers["task_valid_rows"]
        tile_write_count = buffers["tile_write_count"]
        row_counts = buffers["row_counts"]
        expert_write_rows = buffers["expert_write_rows"]
        expert_tile_base = buffers["expert_tile_base"]
        token_map = buffers["token_map"]
        token_weights = buffers["token_weights"]
        # The reducer writes the caller's storage directly.
        output = out
        kernel_output = buffers[ROUTE_OUTPUT] if self.deterministic_output else output
        effective_sms = effective_cooperative_sms(self.device, reserve_sms)
        config_mac = 0 if config is None else config.mac
        noncoop_grouped = bool(is_m16_1plane or is_m64_prefill)
        if noncoop_grouped and self.mac_override is None and not config_mac:
            launch_mac = effective_sms
        else:
            launch_mac = resolve_grid_cap(
                m,
                arm=arm.mac,
                config=config_mac,
                policy=self.grid_policy,
                pin=self.mac_override,
                max_clusters=effective_sms,
            )
        for _tbl_name, _tbl, _expected_dtype in (
            ("expert_rate", self.expert_rate, torch.int32),
            ("w13_expert_base_upload", self.w13_expert_base_upload, torch.int64),
            ("w2_expert_base", self.w2_expert_base, torch.int64),
        ):
            if (
                _tbl.dtype != _expected_dtype
                or _tbl.device != self.device
                or not _tbl.is_contiguous()
            ):
                raise RuntimeError(
                    f"P8 native launch requires contiguous {_expected_dtype} {_tbl_name} on "
                    f"{self.device}; got {_tbl.dtype} on {_tbl.device}"
                )
        launch_stream = current_cuda_stream()
        require_dynamic_min_compute_sms(
            arm.compiled,
            max_active_clusters=launch_mac,
            reserve_sms=0,
            device=self.device,
            stream=launch_stream,
            owner="P8DynamicKernelBackend",
            uses_cooperative_frontend=arm.uses_cooperative_frontend,
            ctas_per_sm=1,
            external_materialized_fc1=arm.external_materialized_fc1,
        )
        arm.compiled(
            _gptr(cutlass.BFloat16, x),
            _gptr(cutlass.Int32, flat_ids, 4),
            _gptr(cutlass.Float32, flat_weights, 4),
            _gptr(cutlass.Float4E2M1FN, packed_a),
            _gptr(cutlass.Float8E4M3FN, scale_flat),
            _gptr(cutlass.Uint8, packed_a),
            _gptr(cutlass.Uint8, scale_flat),
            _gptr(cutlass.Uint32, intermediate_u32),
            barrier_count,
            barrier_epoch,
            pair_head,
            producers_done,
            all_published,
            task_head,
            task_tail,
            _gptr(cutlass.Int32, task_ready, 4),
            _gptr(cutlass.Int32, task_expert, 4),
            _gptr(cutlass.Int32, task_m_tile, 4),
            _gptr(cutlass.Int32, task_slice_begin, 4),
            _gptr(cutlass.Int32, task_slice_count, 4),
            _gptr(cutlass.Int32, task_valid_rows, 4),
            _gptr(cutlass.Int32, tile_write_count, 4),
            self.w13_dummy,
            _gptr(cutlass.Float8E4M3FN, self.sentinel),
            self.w2_dummy,
            _gptr(cutlass.Float8E4M3FN, self.sentinel),
            _gptr(cutlass.Uint8, self.w13_scale_mx),
            _gptr(cutlass.Uint8, self.w2_scale_mx),
            _gptr(cutlass.Uint8, self.sentinel),
            _gptr(cutlass.Uint8, self.sentinel),
            _gptr(cutlass.Uint32, self.w13_stream),
            _gptr(cutlass.Uint32, self.w13_sfb),
            _gptr(cutlass.Uint32, self.w2_stream),
            _gptr(cutlass.Uint32, self.w2_sfb),
            row_counts,
            expert_write_rows,
            expert_tile_base,
            self.ones,
            self.ones,
            self.ones,
            self.ones,
            _gptr(
                cutlass.Float32 if self.full_coupled else cutlass.BFloat16,
                kernel_output,
            ),
            _gptr(cutlass.Int32, token_map, 4),
            _gptr(cutlass.Float32, token_weights, 4),
            m,
            m * self.topk,
            m * self.topk if self.deterministic_output else m,
            # Padded rows, task capacity and physical tiles: the arena's
            # extents, so a launch can never address outside its own regions.
            layout.region("token_map").shape[0],
            layout.region("task_ready").shape[0],
            layout.region("tile_write_count").shape[0],
            launch_mac,
            0,
            int(bool(skip_zero_scatter)),
            0,
            0,
            launch_stream,
            _gptr(cutlass.Uint8, self.zero_lut),
            _gptr(cutlass.Float16, self.scale_component_packed),
            expert_rate_ptr=_gptr(cutlass.Int32, self.expert_rate, 4),
            w13_expert_base_ptr=_gptr(cutlass.Int64, self.w13_expert_base_upload, 8),
            w2_expert_base_ptr=_gptr(cutlass.Int64, self.w2_expert_base, 8),
            final_output_ptr=_gptr(cutlass.BFloat16, output),
        )
        if self.deterministic_output:
            if self.full_coupled:
                if not arm.fp16_route_output:
                    reducer = self._compile_full_coupled_reducer(
                        accumulate_output=bool(skip_zero_scatter)
                    )
                    reducer(
                        _gptr(cutlass.Float32, kernel_output),
                        _gptr(cutlass.Float32, flat_weights, 4),
                        _gptr(cutlass.Int32, flat_ids, 4),
                        _gptr(cutlass.BFloat16, output),
                        m,
                        current_cuda_stream(),
                    )
            else:
                _launch_dynamic_topk_sum(
                    route_output=kernel_output,
                    output=output,
                    m=m,
                    num_topk=self.topk,
                    k=self.hidden,
                    route_expert_ids=flat_ids,
                    stream=current_cuda_stream(),
                )
        if self.debug_capture:
            self.debug_tensors = {
                "packed_a": packed_a,
                "scale_flat": scale_flat,
                "intermediate_u32": intermediate_u32,
                "route_output": kernel_output,
                "token_map": token_map,
                "task_expert": task_expert,
                "row_counts": row_counts,
                "expert_tile_base": expert_tile_base,
            }
            self.debug_dispatch = {
                "small_m": small_m,
                "materialized": materialized,
                "fc1_tile_n": self.fc1_tile_n if small_m else 128,
                "tile_m": tile_m,
                "scratch_nbytes": layout.nbytes,
            }
        return output
