"""Canonical fused-MoE weight planning and preparation."""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .trellismx import TrellisMxWeights

from .._shared.execution import MoEWeightPreparationPlan
from .._shared.kernels.activations import (
    CLAMPED_RELU2,
    is_gated_moe_activation,
    normalize_relu2_clamp_scale_for_activation,
)
from .._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    normalize_w4a8_weight_pack,
)
from ._impl import (
    plan_b12x_fp4_moe_weights,
    prepare_b12x_fp4_moe_weights,
    prepare_b12x_trellis_v2_weights,
    prepare_b12x_trellis_w4a8_weights,
    prepare_b12x_iq2_xs_weights,
    prepare_b12x_nrv1_weights,
    prepare_b12x_nrv2_weights,
)
from .config import TrellisConfig
from .source import PackedSource, TrellisSource, WeightSource
from .trellis_layout import TrellisStaging
from .weights import (
    CsfBlockPlanes,
    Nvfp4CsfWeights,
    PackedWeights,
    Mxfp4CsfWeights,
    IQ2XSWeights,
    NRV1Weights,
    NRV2Weights,
    PreparedExperts,
    PreparedWeightFormat,
    ScaleEncoding,
    TrellisWeights,
    WeightEncoding,
    WeightPacking,
)


class ActivationMode(str, Enum):
    """Numeric activation contract at the fused GEMM boundaries."""

    A16 = "a16"
    A8 = "a8"
    A4 = "a4"


@dataclass(frozen=True, kw_only=True)
class ActivationSpec:
    """Activation precision, nonlinearity, and public I/O dtype.

    ``rotation_dtype`` selects the internal full-rotation trellis arithmetic,
    independently of BF16/FP16 public inputs. None retains the I/O dtype.
    Only the FP16 full-rotation implementation is supported explicitly.

    ``a16_max_tokens`` forces A16 up to an inclusive token capacity, except
    for an explicit hybrid ``bind(a4_prefill=True)`` selection; zero
    disables the constraint. Larger calls retain ``mode``. An explicit
    ``plan_execution(activation_mode=...)`` selects an available weight-owner
    mode independently of this cutoff.

    ``a4_prefill=True`` retains calibrated A4 prefill on packed NVFP4 A16
    weights. Calls select it with ``bind(a4_prefill=True)``. Explicit True
    uses one activation plane and eight warps, independently of environment
    controls. False disables this capability; None preserves environment-based
    preparation. Explicit enablement requires compatible geometry and scales.

    ``swiglu_clamp_after_silu`` clamps SiLU(gate) instead of gate before
    multiplying by the symmetrically clamped up branch. It specializes the
    A4 and A16 kernels at compile time; the default clamps gate before SiLU.

    ``outer_scale="token"`` quantizes each input and activated intermediate
    row independently. It requires NVFP4 A4 weights with native or CSF block
    scales and no calibrated input or intermediate scale tensors. The default
    retains expert scales.

    ``relu2_clamp_scale`` is required when ``nonlinearity="clamped_relu2"`` and
    must be None for every other nonlinearity. It configures the tanh clamp
    scale in ``relu(bf16(scale * tanh(x / scale)))^2``.
    """

    mode: ActivationMode
    nonlinearity: str
    io_dtype: torch.dtype
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    relu2_clamp_scale: float | None = None
    rotation_dtype: torch.dtype | None = None
    a16_max_tokens: int = 0
    a4_prefill: bool | None = None
    outer_scale: str = "expert"

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", ActivationMode(self.mode))
        object.__setattr__(self, "nonlinearity", str(self.nonlinearity).lower())
        if self.outer_scale not in ("expert", "token"):
            raise ValueError("outer_scale must be 'expert' or 'token'")
        if self.outer_scale == "token" and (
            self.mode is not ActivationMode.A4 or self.a16_max_tokens
        ):
            raise ValueError("token outer scaling requires A4 without an A16 cutoff")
        if self.io_dtype not in {torch.bfloat16, torch.float16}:
            raise TypeError("io_dtype must be torch.bfloat16 or torch.float16")
        if self.rotation_dtype not in (None, torch.float16):
            raise TypeError("rotation_dtype must be torch.float16 or None")
        if type(self.a16_max_tokens) is not int or self.a16_max_tokens < 0:
            raise ValueError("a16_max_tokens must be a nonnegative integer")
        if self.a4_prefill is not None and type(self.a4_prefill) is not bool:
            raise TypeError("a4_prefill must be a boolean or None")
        if self.a4_prefill is True and self.mode is not ActivationMode.A16:
            raise ValueError("A4 prefill capability requires A16 weight preparation")
        if type(self.swiglu_clamp_after_silu) is not bool:
            raise TypeError("swiglu_clamp_after_silu must be a boolean")
        if self.swiglu_clamp_after_silu and (
            self.nonlinearity != "silu"
            or self.mode not in (ActivationMode.A4, ActivationMode.A16)
        ):
            raise ValueError(
                "post-SiLU clamping requires SiLU with A4 or A16 activations"
            )
        if self.nonlinearity == CLAMPED_RELU2:
            object.__setattr__(
                self,
                "relu2_clamp_scale",
                normalize_relu2_clamp_scale_for_activation(
                    self.nonlinearity, self.relu2_clamp_scale
                ),
            )
            if (
                self.swiglu_limit is not None
                or self.swiglu_alpha is not None
                or self.swiglu_beta is not None
            ):
                raise ValueError(
                    "swiglu_limit, swiglu_alpha, and swiglu_beta are not valid for clamped_relu2"
                )
        elif self.relu2_clamp_scale is not None:
            raise ValueError(
                "relu2_clamp_scale is only valid for nonlinearity='clamped_relu2'"
            )


@dataclass(frozen=True, kw_only=True)
class MoEGeometry:
    """Shape of one tensor-parallel expert shard."""

    num_experts: int
    hidden_size: int
    intermediate_size: int

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = int(getattr(self, name))
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, kw_only=True)
class WeightPlanConstraints:
    """Integration requirements that constrain B12X preparation policy."""

    required_packing: WeightPacking | None = None
    # "csf" compresses native FP4 block scales losslessly while preparing them.
    scale_compression: str | None = None

    def __post_init__(self) -> None:
        if self.scale_compression not in (None, "csf"):
            raise ValueError("scale_compression must be None or 'csf'")
        if self.required_packing is not None:
            object.__setattr__(
                self,
                "required_packing",
                WeightPacking(self.required_packing),
            )


@dataclass(frozen=True, kw_only=True)
class WeightPlan:
    """Canonical load-time plan with no public execution-recipe names."""

    source: WeightSource
    activation: ActivationSpec
    geometry: MoEGeometry
    prepared_format: PreparedWeightFormat
    _impl: MoEWeightPreparationPlan
    scale_compression: str | None = None

    @property
    def quant_modes(self) -> tuple[str, ...]:
        """Active quantization modes planned for these experts."""
        return tuple(self._impl.quant_modes)


def _packed_recipe(source: PackedSource, mode: ActivationMode) -> str:
    """Map a packed source format and activation mode to its quant recipe."""
    source_format = source.format.value
    if mode is ActivationMode.A16:
        if source_format in ("mxfp6_e2m3", "mxfp8_e8m0_k32"):
            raise ValueError(f"{source_format} weights require A8 activations")
        return "w4a16"
    if mode is ActivationMode.A4:
        if source_format not in {"modelopt_nvfp4", "nrv2"}:
            raise ValueError("A4 activations require ModelOpt NVFP4 or NRV2 weights")
        return "nvfp4"
    try:
        return {
            "fp4_e8m0_k32": "w4a8_mx",
            "modelopt_nvfp4": "w4a8_nvfp4",
            "mxfp6_e2m3": "w6a8_mx",
            "mxfp8_e8m0_k32": "w8a8_mx",
        }[source_format]
    except KeyError as exc:
        raise ValueError(
            f"source format {source_format!r} does not support A8 activations"
        ) from exc


#: The activation every TrellisMX execution path implements: GLM-5.3's
#: ``silu-cap10`` (clamp gate at 10 and up to [-10, 10] before SiLU) with BF16
#: activations in and out.
TRELLISMX_SWIGLU_LIMIT = 10.0


def _validate_trellismx_activation(activation: ActivationSpec) -> None:
    """Reject an activation spec that the TrellisMX arms would not honor.

    The fused boundary kernels, the small-M arm and the P8 runtime take BF16
    inputs and hard-code silu-cap10, so any other declaration would be planned
    for one arm and executed differently by another.
    """

    if activation.nonlinearity != "silu":
        raise ValueError(
            "trellismx executes silu-cap10; got nonlinearity "
            f"{activation.nonlinearity!r}"
        )
    if activation.io_dtype != torch.bfloat16:
        raise ValueError(
            f"trellismx executes BF16 activations; got io_dtype {activation.io_dtype}"
        )
    if (
        activation.swiglu_limit is None
        or float(activation.swiglu_limit) != TRELLISMX_SWIGLU_LIMIT
        or activation.swiglu_clamp_after_silu
    ):
        raise ValueError(
            "trellismx executes silu-cap10 (swiglu_limit=10.0, clamp before "
            f"SiLU); got swiglu_limit={activation.swiglu_limit!r}, "
            f"swiglu_clamp_after_silu={activation.swiglu_clamp_after_silu}"
        )
    if activation.swiglu_alpha not in (None, 1.0) or activation.swiglu_beta not in (
        None,
        0.0,
    ):
        raise ValueError("trellismx silu takes no swiglu_alpha/swiglu_beta")
    if activation.rotation_dtype is not None or activation.a16_max_tokens:
        raise ValueError(
            "trellismx has no rotation_dtype or A16 token cutoff; its coupled "
            "boundary fixes both"
        )


def _validate_trellis_runtime(
    source: TrellisConfig,
    *,
    explicit_uniform: bool = False,
    source_format: str = "b12x_trellis",
) -> None:
    trellismx = str(source_format).lower() == "trellismx"
    if source.codebook.value == "lut_fp16" and not explicit_uniform:
        raise NotImplementedError(
            "lut_fp16 preparation requires an explicit uniform_bits declaration"
        )
    if source.rate.group_size is not None:
        raise NotImplementedError(
            "grouped trellis rates are defined by the checkpoint schema but "
            "are not implemented by the fused MoE runtime"
        )
    if trellismx:
        # TrellisMX's coupled boundary puts H512 on the projection (hidden)
        # axis and H128 per expert on the intermediate axis; the W4A8 trellis
        # kernels own both stages.
        if source.transform.projection.kind != "scaled_hadamard" or (
            source.transform.projection.block_size != 512
        ):
            raise NotImplementedError(
                "trellismx requires scaled_hadamard(512); got "
                f"{source.transform.projection.to_dict()}"
            )
        expert = source.transform.expert
        if expert.kind != "intermediate_hadamard" or (
            expert.pre_block_size,
            expert.post_block_size,
        ) != (128, 128):
            raise NotImplementedError(
                "trellismx requires the coupled intermediate_hadamard boundary "
                "with blocks (128, 128); got "
                f"{expert.to_dict()}"
            )
        if expert.sign_pattern_granularity != "per_expert":
            raise NotImplementedError(
                "trellismx requires per-expert coupled sign patterns"
            )
        if source.codebook.value != "procedural_npk":
            raise ValueError(
                "trellismx requires the procedural_npk codebook; got "
                f"{source.codebook.value!r}"
            )
        if source.rate.granularity.value != "uniform":
            raise ValueError(
                "trellismx is a uniform-rate container; got "
                f"{source.rate.granularity.value!r}"
            )
        return
    if source.transform.projection.kind != "scaled_hadamard" or (
        source.transform.projection.block_size != 128
    ):
        raise NotImplementedError(
            "fused MoE trellis execution requires scaled_hadamard(128)"
        )
    expert = source.transform.expert
    if expert.kind == "intermediate_hadamard" and (
        source.codebook.value != "lut_e4m3"
        or source.rate.granularity.value != "uniform"
    ):
        raise NotImplementedError(
            "fused MoE intermediate_hadamard execution currently requires the "
            "lut_e4m3 codebook with uniform rates"
        )
    if expert.kind == "intermediate_hadamard" and (
        expert.pre_block_size,
        expert.post_block_size,
    ) != (512, 128):
        raise NotImplementedError(
            "fused MoE intermediate_hadamard requires block sizes (512, 128)"
        )


def _prepared_format(
    *,
    source: WeightSource,
    plan: MoEWeightPreparationPlan,
    recipe: str,
    constraints: WeightPlanConstraints,
) -> PreparedWeightFormat:
    """Resolve the prepared weight format for a recipe from the preparation plan."""
    available = frozenset(WeightPacking(layout.value) for layout in plan.weight_layouts)
    required = plan.required_weight_layout(recipe)
    default_packing = (
        WeightPacking.SOURCE_NATIVE
        if required is None
        else WeightPacking(required.value)
    )
    packing = constraints.required_packing or default_packing
    if packing not in available:
        raise ValueError(
            f"required packing {packing.value!r} is not available; "
            f"planner produced {sorted(value.value for value in available)}"
        )
    if isinstance(source, TrellisSource):
        weights = WeightEncoding.TRELLIS
        scales = (
            ScaleEncoding.E8M0_K32
            if source.source_format == "trellismx"
            else ScaleEncoding.TRELLIS_SCALES
        )
    else:
        weights = (
            WeightEncoding(source.format.value)
            if source.format.value in (*BLOCK_CODECS, "nrv1", "nrv2")
            else WeightEncoding.FP6_E2M3
            if source.format.value == "mxfp6_e2m3"
            else WeightEncoding.FP8_E4M3
            if source.format.value == "mxfp8_e8m0_k32"
            else WeightEncoding.FP4_E2M1
        )
        scales = ScaleEncoding(
            plan.specs[0].source_weight_scale.value
            if source.format.value in ("nrv1", "nrv2")
            else plan.specs[0].weight_scale.value
        )
    return PreparedWeightFormat(
        weights=weights,
        scales=scales,
        packing=packing,
        available_packings=available,
    )


def plan_weights(
    *,
    source: WeightSource,
    activation: ActivationSpec,
    geometry: MoEGeometry,
    constraints: WeightPlanConstraints | None = None,
) -> WeightPlan:
    """Plan preparation from independent source, activation, and shape axes."""

    if not isinstance(activation, ActivationSpec):
        raise TypeError("activation must be an ActivationSpec")
    if not isinstance(geometry, MoEGeometry):
        raise TypeError("geometry must be a MoEGeometry")
    constraints = constraints or WeightPlanConstraints()
    if not isinstance(constraints, WeightPlanConstraints):
        raise TypeError("constraints must be WeightPlanConstraints")
    if activation.outer_scale == "token" and (
        not isinstance(source, PackedSource) or source.format.value != "modelopt_nvfp4"
    ):
        raise ValueError("token outer scaling requires ModelOpt NVFP4 weights")
    if isinstance(source, TrellisConfig):
        source = TrellisSource(config=source)
    if activation.rotation_dtype is not None and not isinstance(source, TrellisSource):
        raise ValueError("rotation_dtype is only valid for trellis weights")
    if constraints.scale_compression is not None and not (
        isinstance(source, PackedSource)
        and (
            is_gated_moe_activation(activation.nonlinearity)
            or (
                activation.nonlinearity == "relu2"
                and source.format.value == "modelopt_nvfp4"
                and activation.mode is ActivationMode.A4
                and not activation.a16_max_tokens
            )
            or (
                activation.nonlinearity in {"relu2", "clamped_relu2"}
                and source.format.value == "fp4_e8m0_k32"
                and activation.mode is ActivationMode.A8
                and not activation.a16_max_tokens
                and geometry.intermediate_size % 128 == 0
            )
        )
        and (
            (
                source.format.value == "fp4_e8m0_k32"
                and activation.mode in (ActivationMode.A8, ActivationMode.A16)
            )
            or (
                source.format.value == "modelopt_nvfp4"
                and activation.mode in (ActivationMode.A4, ActivationMode.A16)
            )
        )
        and (
            not activation.a16_max_tokens
            or activation.mode is ActivationMode.A16
            or (
                source.format.value == "modelopt_nvfp4"
                and activation.mode is ActivationMode.A4
            )
        )
    ):
        raise ValueError(
            "CSF scale compression requires gated native MXFP4 A8/A16, gated NVFP4 A4/A16, "
            "ungated ReLU2 NVFP4 A4, or 128-aligned ungated ReLU2/clamped_relu2 MXFP4 A8"
        )

    if isinstance(source, PackedSource):
        if source.format.value == "nrv1" and (
            activation.mode is not ActivationMode.A16
            or activation.io_dtype is not torch.bfloat16
            or activation.nonlinearity != "relu2"
        ):
            raise ValueError("NRV1 requires explicit A16 with BF16 I/O and ReLU²")
        if source.format.value == "nrv2" and (
            activation.mode not in {ActivationMode.A16, ActivationMode.A4}
            or activation.io_dtype is not torch.bfloat16
            or activation.nonlinearity != "relu2"
        ):
            raise ValueError("NRV2 requires explicit A16/A4 with BF16 I/O and ReLU²")
        if (
            source.format.value == "nrv2"
            and activation.mode is ActivationMode.A4
            and source.nrv2_group_size != 128
        ):
            raise ValueError("NRV2 A4 requires G128")
        if activation.a16_max_tokens and (
            source.format.value not in {"modelopt_nvfp4", "nrv2"}
            or activation.io_dtype is not torch.bfloat16
            or (
                source.format.value == "nrv2"
                and activation.mode is not ActivationMode.A4
            )
        ):
            raise ValueError(
                "A16 token cutoff requires BF16 inputs and ModelOpt NVFP4 "
                "or NRV2 A4 weights"
            )
        recipe = _packed_recipe(source, activation.mode)
        shared_a16 = activation.a16_max_tokens > 0 and recipe != "w4a16"
        requested_layout = None
        if recipe == "w4a16" and constraints.required_packing is not None:
            if constraints.required_packing not in {
                WeightPacking.SOURCE_NATIVE,
                WeightPacking.MMA_PACKED,
                WeightPacking.IQ2_XS_COMPACT,
                WeightPacking.IQ2_XXS_COMPACT,
                WeightPacking.Q8_0_COMPACT,
                WeightPacking.NRV1_COMPACT,
                WeightPacking.NRV2_COMPACT,
            }:
                raise ValueError(
                    "A16 preparation requires source_native or mma_packed packing"
                )
            requested_layout = constraints.required_packing.value
        raw_plan = plan_b12x_fp4_moe_weights(
            quant_modes=(recipe, "w4a16") if shared_a16 else recipe,
            source_format=source.format.value,
            activation=activation.nonlinearity,
            params_dtype=activation.io_dtype,
            num_experts=geometry.num_experts,
            hidden_size=geometry.hidden_size,
            intermediate_size=geometry.intermediate_size,
            w13_layout=(
                "w13"
                if shared_a16 and source.format.value != "nrv2"
                else source.w13_layout.value
            ),
            w4a16_layout=requested_layout,
            nrv2_group_size=source.nrv2_group_size,
        )
    elif isinstance(source, TrellisSource):
        config = source.config
        trellismx = source.source_format == "trellismx"
        if activation.a16_max_tokens:
            raise ValueError("A16 token cutoff requires ModelOpt NVFP4 weights")
        if trellismx:
            if activation.mode is not ActivationMode.A8:
                raise ValueError(
                    "trellismx lowers onto the W4A8 trellis recipe; it requires "
                    f"A8 activations, got {activation.mode.value!r}"
                )
            _validate_trellismx_activation(activation)
        elif activation.mode is not ActivationMode.A16:
            raise ValueError("Trellis fused MoE requires A16 activations")
        if constraints.required_packing not in {None, WeightPacking.TRELLIS_NATIVE}:
            raise ValueError("Trellis weights require trellis_native packing")
        _validate_trellis_runtime(
            config,
            explicit_uniform=source.uniform_bits is not None,
            source_format=source.source_format,
        )
        expert = config.transform.expert
        if source.extent is not None:
            if source.extent.intermediate_size != geometry.intermediate_size:
                raise ValueError(
                    "trellis extent width differs from the weight geometry"
                )
            if expert.kind == "intermediate_hadamard" and (
                32 * source.extent.first_slot % expert.post_block_size
                or geometry.intermediate_size % expert.post_block_size
            ):
                raise ValueError(
                    "trellis extent must contain complete post-Hadamard blocks"
                )
        if activation.rotation_dtype is not None and (
            config.codebook.value == "mcg" and source.uniform_bits is None
        ):
            raise ValueError("rotation_dtype requires a uniform full-rotation path")
        recipe = "w4a8_mx" if trellismx else "w4a16"
        bits = source.uniform_bits or 3
        # Match the native K2 intermediate-Hadamard and projection-tiered
        # geometries; container identity does not select an execution policy.
        # TrellisMX runs the dynamic W4A8 kernel, whose tile shape is planned
        # at execution time, so it declares no W4A16 tile config.
        tile_config = (
            None
            if trellismx
            else (128, 128, 128, 128)
            if source.tier_bits is not None
            or (config.codebook.value == "mcg" and source.uniform_bits is None)
            or (expert.kind == "intermediate_hadamard" and bits == 2)
            else (64, 256, 64, 256)
            if geometry.intermediate_size % 256 == 0 and geometry.hidden_size % 256 == 0
            else (64, 128, 64, 128)
        )
        raw_plan = plan_b12x_fp4_moe_weights(
            quant_modes=recipe,
            source_format=source.source_format,
            activation=activation.nonlinearity,
            params_dtype=activation.io_dtype,
            num_experts=geometry.num_experts,
            hidden_size=geometry.hidden_size,
            intermediate_size=geometry.intermediate_size,
            # TrellisMX payloads carry gate/up by projection and its UE8M0
            # plane is already in kernel (up-gate) order, so no rotation.
            w13_layout="w13" if trellismx else "w31",
            w4a16_layout=None if trellismx else "trellis_native",
            trellis_bits=bits,
            trellis_tile_config=tile_config,
            intermediate_hadamard=expert.kind == "intermediate_hadamard",
            trellis_codebook=config.codebook.value,
            trellis_rate_granularity=config.rate.granularity.value,
            trellis_tier_bits=source.tier_bits,
            intermediate_hadamard_blocks=(
                None
                if expert.kind == "none"
                else (expert.pre_block_size, expert.post_block_size)
            ),
        )
    else:
        raise TypeError("source must be a PackedSource, TrellisConfig or TrellisSource")

    if activation.a4_prefill is True:
        from b12x.moe._shared.kernels.w4a16.prefill_a4 import a4_prefill_supported

        if not (
            isinstance(source, PackedSource)
            and source.format.value == "modelopt_nvfp4"
            and a4_prefill_supported(
                prepared_layout=raw_plan.w4a16_weight_layout,
                scale_format=raw_plan.w4a16_scale_format,
                activation=activation.nonlinearity,
                swiglu_limit=activation.swiglu_limit,
                dtype=activation.io_dtype,
                hidden_size=geometry.hidden_size,
                intermediate_size=geometry.intermediate_size,
            )
        ):
            raise ValueError(
                "A4 prefill requires compatible packed NVFP4 BF16 SiLU or SiTU weights"
            )

    return WeightPlan(
        source=source,
        activation=activation,
        geometry=geometry,
        prepared_format=_prepared_format(
            source=source,
            plan=raw_plan,
            recipe=recipe,
            constraints=constraints,
        ),
        _impl=raw_plan,
        scale_compression=constraints.scale_compression,
    )


def prepare_weights(
    *,
    plan: WeightPlan,
    weights: PackedWeights
    | TrellisWeights
    | IQ2XSWeights
    | NRV1Weights
    | NRV2Weights
    | Mxfp4CsfWeights
    | Nvfp4CsfWeights
    | "TrellisMxWeights",
    device: torch.device | str | None = None,
    staging: TrellisStaging | None = None,
    scale_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    allocate=None,
) -> PreparedExperts:
    """Materialize the in-memory representation selected by ``plan_weights``.

    A plan with ``scale_compression="csf"`` takes native ``PackedWeights`` and
    two caller-owned ``scale_scratch`` expansion buffers, which serialized layers
    may share; the prepared experts retain only compressed scales.
    """

    return _prepare_weights(
        plan=plan,
        weights=weights,
        device=device,
        staging=staging,
        scale_scratch=scale_scratch,
        w4a8_weight_pack=w4a8_weight_pack,
        allocate=allocate,
        scale_allocate=allocate,
    )


def _prepare_weights(
    *,
    plan,
    weights,
    device=None,
    staging=None,
    scale_scratch=None,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
    allocate=None,
    scale_allocate=None,
):
    if not isinstance(plan, WeightPlan):
        raise TypeError("plan must be a WeightPlan")
    resolved_w4a8_weight_pack = normalize_w4a8_weight_pack(w4a8_weight_pack)
    if (device is not None or staging is not None) and not isinstance(
        plan.source, TrellisSource
    ):
        raise ValueError(
            "device and staging are only supported for trellis preparation"
        )
    if plan.scale_compression is not None:
        from ._csf_preparation import prepare_online_csf_weights

        return prepare_online_csf_weights(
            plan,
            weights,
            scale_scratch,
            allocate=allocate,
            w4a8_weight_pack=resolved_w4a8_weight_pack,
        )
    if scale_scratch is not None:
        raise ValueError("scale_scratch requires a scale_compression plan")
    if isinstance(weights, (Nvfp4CsfWeights, Mxfp4CsfWeights)):
        from b12x.loader._csf_source import CsfSource

        if not all(
            isinstance(source, (CsfBlockPlanes, CsfSource))
            for source in (weights.w13_scales, weights.w2_scales)
        ):
            raise TypeError("Compressed expert weights require CSF checkpoint sources")
        from ._csf_preparation import prepare_csf_block_weights

        return prepare_csf_block_weights(
            plan,
            weights,
            allocate=allocate,
            w4a8_weight_pack=resolved_w4a8_weight_pack,
        )
    if isinstance(plan.source, PackedSource) and plan.source.format.value == "nrv1":
        if resolved_w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK:
            raise ValueError(
                f"w4a8_weight_pack={resolved_w4a8_weight_pack!r} is only supported "
                "for W4A8 QMMA-repacked expert weights"
            )
        if not isinstance(weights, NRV1Weights):
            raise TypeError("NRV1 preparation requires NRV1Weights")
        prepared = prepare_b12x_nrv1_weights(
            plan=plan._impl,
            weights=weights,
            group_size=plan.source.nrv2_group_size,
            allocate=allocate,
        )
    elif isinstance(plan.source, PackedSource) and plan.source.format.value == "nrv2":
        if resolved_w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK:
            raise ValueError(
                f"w4a8_weight_pack={resolved_w4a8_weight_pack!r} is only supported "
                "for W4A8 QMMA-repacked expert weights"
            )
        if not isinstance(weights, NRV2Weights):
            raise TypeError("NRV2 preparation requires NRV2Weights")
        prepared = prepare_b12x_nrv2_weights(
            plan=plan._impl,
            weights=weights,
            group_size=plan.source.nrv2_group_size,
            allocate=allocate,
        )
    elif (
        isinstance(plan.source, PackedSource)
        and plan.source.format.value in BLOCK_CODECS
    ):
        if resolved_w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK:
            raise ValueError(
                f"w4a8_weight_pack={resolved_w4a8_weight_pack!r} is only supported "
                "for W4A8 QMMA-repacked expert weights"
            )
        if (
            not isinstance(weights, IQ2XSWeights)
            or weights.codec != plan.source.format.value
        ):
            raise TypeError(
                f"{plan.source.format.value} preparation requires matching BlockQuantWeights"
            )
        prepared = prepare_b12x_iq2_xs_weights(
            plan=plan._impl, weights=weights, allocate=allocate
        )
    elif isinstance(plan.source, TrellisSource):
        if resolved_w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK:
            raise ValueError(
                f"w4a8_weight_pack={resolved_w4a8_weight_pack!r} is only supported "
                "for W4A8 QMMA-repacked expert weights"
            )
        if plan.source.source_format == "trellismx":
            from .trellismx import TrellisMxPerExpertWeights, TrellisMxWeights

            if not isinstance(weights, (TrellisMxWeights, TrellisMxPerExpertWeights)):
                raise TypeError(
                    "trellismx preparation requires TrellisMxWeights or "
                    "TrellisMxPerExpertWeights (the released sidecar carriers "
                    "and scale planes)"
                )
            prepared = prepare_b12x_trellis_w4a8_weights(
                plan=plan._impl,
                source=plan.source,
                weights=weights,
                device=device,
            )
        else:
            if not isinstance(weights, TrellisWeights):
                raise TypeError("Trellis preparation requires TrellisWeights")
            prepared = prepare_b12x_trellis_v2_weights(
                plan=plan._impl,
                source=plan.source,
                weights=weights,
                device=device,
                staging=staging,
                rotation_dtype=plan.activation.rotation_dtype,
                allocate=allocate,
            )
    else:
        if not isinstance(weights, PackedWeights):
            raise TypeError("packed preparation requires PackedWeights")
        if (
            plan.activation.a16_max_tokens
            and is_gated_moe_activation(plan._impl.activation)
            and plan.source.w13_layout.value == "w31"
            and plan._impl.w13_layout == "w13"
        ):
            from ._impl import _ensure_w13_kernel_order_inplace

            # Both activation precisions must see the same physical FC1 halves.
            mode = _packed_recipe(plan.source, plan.activation.mode)
            _ensure_w13_kernel_order_inplace(
                weights.w13,
                weights.w13_block_scales,
                n=plan.geometry.intermediate_size,
                k=plan.geometry.hidden_size,
                quant_mode=mode,
            )
        input_scale = weights.input_scale
        intermediate_scale = weights.intermediate_scale
        from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
            a4_prefill_enabled,
            a4_prefill_supported,
        )

        keep_activation_scales = (
            plan.activation.mode is ActivationMode.A16
            and (
                a4_prefill_enabled()
                if plan.activation.a4_prefill is None
                else plan.activation.a4_prefill
            )
            and a4_prefill_supported(
                prepared_layout=plan._impl.w4a16_weight_layout or "packed",
                scale_format=plan._impl.w4a16_scale_format or "e4m3_k16",
                activation=plan.activation.nonlinearity,
                swiglu_limit=plan.activation.swiglu_limit,
                dtype=plan.activation.io_dtype,
                hidden_size=plan.geometry.hidden_size,
                intermediate_size=plan.geometry.intermediate_size,
            )
            and input_scale is not None
            and intermediate_scale is not None
            and all(
                scale.numel() > 0 and bool((torch.isfinite(scale) & (scale > 0)).all())
                for scale in (input_scale, intermediate_scale)
            )
            # Unit scales are the uncalibrated W4A16 placeholder.
            and (
                plan.activation.a4_prefill is True
                or not all(
                    bool((scale == 1).all())
                    for scale in (input_scale, intermediate_scale)
                )
            )
        )
        if plan.activation.a4_prefill is True and not keep_activation_scales:
            raise ValueError(
                "A4 prefill requires finite positive input and intermediate calibration scales"
            )
        if keep_activation_scales:
            # Shared input quantization uses the widest calibrated expert range.
            input_scale = (
                input_scale.detach().reshape(-1).amin().reshape(1).contiguous()
            )
            if allocate is not None:
                input_scale = allocate(
                    input_scale.shape,
                    dtype=input_scale.dtype,
                    device=input_scale.device,
                ).copy_(input_scale)
        if plan.activation.outer_scale == "token":
            if input_scale is not None or intermediate_scale is not None:
                raise ValueError(
                    "token outer scaling does not consume static activation scales"
                )
            input_scale = (torch.empty if allocate is None else allocate)(
                (plan.geometry.num_experts,),
                dtype=torch.float32,
                device=weights.w13.device,
            ).fill_(1)
            intermediate_scale = input_scale
        elif plan.activation.mode is ActivationMode.A16 and not keep_activation_scales:
            input_scale = (torch.empty if allocate is None else allocate)(
                (plan.geometry.num_experts,),
                dtype=torch.float32,
                device=weights.w13.device,
            ).fill_(1)
            intermediate_scale = input_scale
        elif (input_scale is None) != (intermediate_scale is None):
            raise ValueError(
                "input_scale and intermediate_scale must be supplied together"
            )
        elif input_scale is None:
            if plan.source.format.value == "modelopt_nvfp4":
                raise ValueError(
                    "ModelOpt NVFP4 A4/A8 preparation requires activation scales"
                )
            # Raw W8A8-MXFP8 checkpoints without calibrated activation scales use
            # scalar (0-D) unit scales so prepare_b12x_fp4_moe_weights and the
            # single-scale MoE dispatch path see numel() == 1.
            scale_shape = (
                ()
                if plan.source.format.value == "mxfp8_e8m0_k32"
                else (plan.geometry.num_experts,)
            )
            input_scale = (torch.empty if allocate is None else allocate)(
                scale_shape,
                dtype=torch.float32,
                device=weights.w13.device,
            ).fill_(1)
            intermediate_scale = input_scale
        prepared = prepare_b12x_fp4_moe_weights(
            plan=plan._impl,
            params_dtype=plan.activation.io_dtype,
            w1_fp4=weights.w13,
            w2_fp4=weights.w2,
            w1_global_scale=weights.w13_global_scales,
            w2_global_scale=weights.w2_global_scales,
            w1_blockscale=weights.w13_block_scales,
            w2_blockscale=weights.w2_block_scales,
            immutable_input_scales=weights.immutable_input_scales,
            a1_gscale=input_scale,
            a2_gscale=intermediate_scale,
            w4a8_weight_pack=resolved_w4a8_weight_pack,
            allocate=allocate,
            scale_allocate=scale_allocate,
        )
        if keep_activation_scales:
            prepared = replace(prepared, a4_prefill_scales=True)
    return PreparedExperts(plan=plan, _impl=prepared)


__all__ = [
    "ActivationMode",
    "ActivationSpec",
    "MoEGeometry",
    "WeightPlan",
    "WeightPlanConstraints",
    "plan_weights",
    "prepare_weights",
]
