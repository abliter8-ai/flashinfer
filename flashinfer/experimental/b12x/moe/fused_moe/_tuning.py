"""Configuration contract for fused-MoE decode preparation."""

from __future__ import annotations

import math

from b12x._lib.quant.block_codec import BLOCK_CODECS, block_codec
from b12x.moe._shared.kernels.activations import (
    CLAMPED_RELU2,
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_relu2_clamp_scale_for_activation,
)
from b12x.moe._shared.kernels.w4a8.weights import W4A8_DEFAULT_WEIGHT_PACK
from b12x.moe._shared.trellis_codebooks import (
    MUL1,
    TRELLIS256_BITS,
    is_canonical_trellis_bits,
    is_half_bit_trellis,
    mixed_trellis_max_planner_bits,
    mixed_trellis_max_route_block_size,
    trellis_planner_weight_bits,
)

from dataclasses import dataclass, replace

from b12x.preparation._efficiency import AutotuneEffort

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
    make_fixed_contract,
)


@dataclass(frozen=True)
class MoeDecodeQuery:
    """Numerical and lowering contract for a planned token capacity."""

    quant_mode: str
    quant_modes: tuple[str, ...]
    source_format: str
    activation: str
    io_dtype: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_tokens: int
    routed_rows: int
    route_num_experts: int | None
    route_logits_dtype: str | None
    apply_router_weight_on_input: bool
    collect_activation_amax: bool
    deterministic_output: bool | None
    swiglu_limit: object
    swiglu_alpha: object
    swiglu_beta: object
    w13_layout: str
    weight_layouts: tuple[str, ...]
    w4a16_weight_layout: str | None
    w4a16_scale_format: str | None
    w4a16_block_size_m: int | None
    fast_math: bool
    numerical_recipe: str | None
    controls: FrozenMapping
    output_layout: str = "token"
    split_fc1_scales: bool = False
    shared_input_scales: bool = False
    csf_inline_scales: bool = False
    csf_inline_scales_versioned: bool = True
    swiglu_clamp_after_silu: bool = False
    a4_prefill: bool | None = None
    autotune_effort: str = "default"
    prequantized_input: bool = False
    reserve_sms: int = 0
    skip_zero_scatter: bool = False
    trellis_bits: int | float | None = None
    trellis_tile_config: tuple[int, int, int, int] | None = None
    intermediate_hadamard: bool = False
    trellis_codebook: str | None = None
    trellis_rate_granularity: str | None = None
    trellis_pair_kinds: tuple[str, ...] | None = None
    trellis_tier_bits: tuple[int | float, ...] | None = None
    intermediate_hadamard_blocks: tuple[int, int] | None = None
    nrv2_rescale_scales: bool = False
    relu2_clamp_scale: object = None

    def to_dict(self) -> dict[str, object]:
        d = {
            "output_layout": self.output_layout,
            "split_fc1_scales": self.split_fc1_scales,
            "a4_prefill": self.a4_prefill,
            "autotune_effort": self.autotune_effort,
            "activation": self.activation,
            "apply_router_weight_on_input": self.apply_router_weight_on_input,
            "collect_activation_amax": self.collect_activation_amax,
            "controls": self.controls.to_dict(),
            "shared_input_scales": self.shared_input_scales,
            "csf_inline_scales": self.csf_inline_scales,
            "deterministic_output": self.deterministic_output,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "io_dtype": self.io_dtype,
            "num_experts": self.num_experts,
            "num_tokens": self.num_tokens,
            "quant_mode": self.quant_mode,
            "quant_modes": self.quant_modes,
            "route_logits_dtype": self.route_logits_dtype,
            "route_num_experts": self.route_num_experts,
            "routed_rows": self.routed_rows,
            "source_format": self.source_format,
            "swiglu_alpha": self.swiglu_alpha,
            "swiglu_beta": self.swiglu_beta,
            "swiglu_limit": self.swiglu_limit,
            "swiglu_clamp_after_silu": self.swiglu_clamp_after_silu,
            "numerical_recipe": self.numerical_recipe,
            "top_k": self.top_k,
            "w13_layout": self.w13_layout,
            "w4a16_scale_format": self.w4a16_scale_format,
            "w4a16_weight_layout": self.w4a16_weight_layout,
            "w4a16_block_size_m": self.w4a16_block_size_m,
            "fast_math": self.fast_math,
            "weight_layouts": self.weight_layouts,
        }
        if self.prequantized_input:
            d["prequantized_input"] = True
        if self.reserve_sms:
            d["reserve_sms"] = int(self.reserve_sms)
        if self.skip_zero_scatter:
            d["skip_zero_scatter"] = True
        if not self.csf_inline_scales_versioned:
            d["csf_inline_scales_versioned"] = False
        if self.trellis_bits is not None:
            d["trellis_bits"] = (
                int(self.trellis_bits)
                if type(self.trellis_bits) is int
                else float(self.trellis_bits)
            )
        if self.trellis_tile_config is not None:
            d["trellis_tile_config"] = tuple(int(v) for v in self.trellis_tile_config)
        if self.intermediate_hadamard:
            d["intermediate_hadamard"] = True
        if self.trellis_codebook is not None:
            d["trellis_codebook"] = str(self.trellis_codebook)
        if self.trellis_rate_granularity is not None:
            d["trellis_rate_granularity"] = str(self.trellis_rate_granularity)
        if self.trellis_pair_kinds is not None:
            d["trellis_pair_kinds"] = tuple(
                sorted(str(v) for v in self.trellis_pair_kinds)
            )
        if self.trellis_tier_bits is not None:
            d["trellis_tier_bits"] = tuple(
                int(v) if type(v) is int else float(v) for v in self.trellis_tier_bits
            )
        if self.intermediate_hadamard_blocks is not None:
            d["intermediate_hadamard_blocks"] = tuple(
                int(v) for v in self.intermediate_hadamard_blocks
            )
        if self.nrv2_rescale_scales:
            d["nrv2_rescale_scales"] = True
        if self.relu2_clamp_scale is not None:
            d["relu2_clamp_scale"] = self.relu2_clamp_scale
        return d


def _resolved_mixed_trellis_tier_bits(query: MoeDecodeQuery) -> tuple[int | float, ...]:
    """Use the same concrete tiers as mixed-Trellis compilation and workspace planning."""
    from .trellis import resolve_mixed_trellis_tiers

    return resolve_mixed_trellis_tiers(
        query.trellis_codebook or "mcg", query.trellis_tier_bits
    )


@dataclass(frozen=True)
class MoeDecodeConfig:
    backend: str
    route_planner: str
    max_active_clusters: int | None
    dynamic_tile_m: int | None = None
    dynamic_mma_warps: int | None = None
    dynamic_route_mode: str | None = None
    w4a16_route_mode: str | None = None
    nvfp4_share_input: bool = False
    nvfp4_materialize_intermediate: bool = False
    csf_inline_scales: bool = False
    csf_inline_phase2: bool = False
    w4a16_tile_config: tuple[int, int, int, int] | None = None
    w4a16_block_size_m: int | None = None
    w4a16_pipeline_stages: int | None = None
    w4a16_fc1_pipeline_stages: int | None = None
    micro_fc1_tile_n: int = 128
    materialized_fc1_cta_budget: int = 2
    micro_fc1_max_copy_groups: int = 2
    compact_fuse_input_quantization: bool = False
    micro_fc1_pipeline_stages: int = 2
    w4a16_direct_schedule: str = "fused"
    w4a16_packed_schedule: str = "fused"
    w4a16_small_m_occupancy: int = 1
    nvfp4_decode_tc: bool = False
    nvfp4_decode_tc_chunk_groups: int = 1
    nvfp4_decode_tc_fc1_warps: int | None = None
    micro_fc1_coalesced: bool | None = None
    split_phase_pdl: bool = False
    packed_m32: bool = False
    w4a8_p1_group_n: int = 12
    w4a8_p2_group_n: int = 8

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "MoeDecodeConfig":
        expected = {
            "materialized_fc1_cta_budget",
            "compact_fuse_input_quantization",
            "backend",
            "dynamic_route_mode",
            "dynamic_tile_m",
            "dynamic_mma_warps",
            "max_active_clusters",
            "micro_fc1_tile_n",
            "micro_fc1_max_copy_groups",
            "micro_fc1_pipeline_stages",
            "route_planner",
            "w4a16_route_mode",
            "nvfp4_share_input",
            "nvfp4_materialize_intermediate",
            "csf_inline_scales",
            "w4a16_tile_config",
            "w4a16_block_size_m",
            "w4a16_pipeline_stages",
            "w4a16_fc1_pipeline_stages",
            "w4a16_direct_schedule",
        }
        if (
            set(payload)
            - {
                "w4a16_packed_schedule",
                "w4a16_small_m_occupancy",
                "nvfp4_decode_tc",
                "nvfp4_decode_tc_chunk_groups",
                "nvfp4_decode_tc_fc1_warps",
                "micro_fc1_coalesced",
                "csf_inline_phase2",
                "split_phase_pdl",
                "packed_m32",
                "w4a8_p1_group_n",
                "w4a8_p2_group_n",
            }
            != expected
        ):
            raise ValueError(
                "MoE decode config fields must be exactly "
                f"{sorted(expected)}; got {sorted(payload)}"
            )
        backend = payload["backend"]
        route_planner = payload["route_planner"]
        max_active_clusters = payload["max_active_clusters"]
        micro_fc1_tile_n = payload["micro_fc1_tile_n"]
        if type(micro_fc1_tile_n) is not int:
            raise TypeError("micro_fc1_tile_n must be an integer")
        micro_fc1_max_copy_groups = payload["micro_fc1_max_copy_groups"]
        if type(micro_fc1_max_copy_groups) is not int:
            raise TypeError("micro_fc1_max_copy_groups must be an integer")
        micro_fc1_pipeline_stages = payload["micro_fc1_pipeline_stages"]
        if type(micro_fc1_pipeline_stages) is not int:
            raise TypeError("micro_fc1_pipeline_stages must be an integer")
        dynamic_tile_m = payload["dynamic_tile_m"]
        dynamic_mma_warps = payload["dynamic_mma_warps"]
        materialized_fc1_cta_budget = payload["materialized_fc1_cta_budget"]
        if type(materialized_fc1_cta_budget) is not int:
            raise TypeError("materialized_fc1_cta_budget must be an integer")
        if dynamic_mma_warps is not None and type(dynamic_mma_warps) is not int:
            raise TypeError("dynamic_mma_warps must be an integer or null")
        dynamic_route_mode = payload["dynamic_route_mode"]
        w4a16_route_mode = payload["w4a16_route_mode"]
        if not isinstance(backend, str) or not isinstance(route_planner, str):
            raise TypeError("MoE backend and route_planner must be strings")
        if max_active_clusters is not None and (
            not isinstance(max_active_clusters, int)
            or isinstance(max_active_clusters, bool)
        ):
            raise TypeError("max_active_clusters must be an integer or null")
        if dynamic_tile_m is not None and (
            not isinstance(dynamic_tile_m, int) or isinstance(dynamic_tile_m, bool)
        ):
            raise TypeError("dynamic_tile_m must be an integer or null")
        if dynamic_route_mode is not None and not isinstance(dynamic_route_mode, str):
            raise TypeError("dynamic_route_mode must be a string or null")
        if w4a16_route_mode is not None and not isinstance(w4a16_route_mode, str):
            raise TypeError("w4a16_route_mode must be a string or null")
        if not isinstance(payload["w4a16_direct_schedule"], str):
            raise TypeError("w4a16_direct_schedule must be a string")
        csf_inline_phase2 = payload.get("csf_inline_phase2", False)
        if type(csf_inline_phase2) is not bool:
            raise TypeError("csf_inline_phase2 must be boolean")
        if any(
            type(payload[name]) is not bool
            for name in (
                "nvfp4_share_input",
                "nvfp4_materialize_intermediate",
                "csf_inline_scales",
                "compact_fuse_input_quantization",
            )
        ):
            raise TypeError("Scale and NVFP4 lowering controls must be boolean")
        for name in (
            "w4a16_block_size_m",
            "w4a16_pipeline_stages",
            "w4a16_fc1_pipeline_stages",
        ):
            if payload[name] is not None and type(payload[name]) is not int:
                raise TypeError(f"{name} must be an integer or null")
        tiles = payload["w4a16_tile_config"]
        if tiles is not None and (
            not isinstance(tiles, tuple)
            or len(tiles) != 4
            or any(type(value) is not int for value in tiles)
        ):
            raise TypeError(
                "w4a16_tile_config must contain FC1 K/N and FC2 K/N integers"
            )
        w4a16_small_m_occupancy = payload.get("w4a16_small_m_occupancy", 1)
        if type(w4a16_small_m_occupancy) is not int:
            raise TypeError("w4a16_small_m_occupancy must be an integer")
        if w4a16_small_m_occupancy not in (1, 2):
            raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
        nvfp4_decode_tc = payload.get("nvfp4_decode_tc", False)
        if type(nvfp4_decode_tc) is not bool:
            raise TypeError("nvfp4_decode_tc must be a boolean")
        nvfp4_decode_tc_chunk_groups = payload.get("nvfp4_decode_tc_chunk_groups", 1)
        if type(nvfp4_decode_tc_chunk_groups) is not int:
            raise TypeError("nvfp4_decode_tc_chunk_groups must be an integer")
        if nvfp4_decode_tc_chunk_groups not in (1, 2, 4):
            raise ValueError("nvfp4_decode_tc_chunk_groups must be 1, 2, or 4")
        nvfp4_decode_tc_fc1_warps = payload.get("nvfp4_decode_tc_fc1_warps", None)
        if nvfp4_decode_tc_fc1_warps is not None:
            if type(nvfp4_decode_tc_fc1_warps) is not int:
                raise TypeError("nvfp4_decode_tc_fc1_warps must be an integer or null")
            if nvfp4_decode_tc_fc1_warps not in _NVFP4_DECODE_TC_FC1_WARPS:
                raise ValueError(
                    "nvfp4_decode_tc_fc1_warps must be one of "
                    f"{_NVFP4_DECODE_TC_FC1_WARPS}"
                )
        micro_fc1_coalesced = payload.get("micro_fc1_coalesced", None)
        if micro_fc1_coalesced is not None and type(micro_fc1_coalesced) is not bool:
            raise TypeError("micro_fc1_coalesced must be a boolean or null")
        split_phase_pdl = payload.get("split_phase_pdl", False)
        if type(split_phase_pdl) is not bool:
            raise TypeError("split_phase_pdl must be a boolean")
        packed_m32 = payload.get("packed_m32", False)
        if type(packed_m32) is not bool:
            raise TypeError("packed_m32 must be a boolean")
        w4a8_p1_group_n = payload.get("w4a8_p1_group_n", 12)
        if type(w4a8_p1_group_n) is not int:
            raise TypeError("w4a8_p1_group_n must be an integer")
        if w4a8_p1_group_n not in _W4A8_P1_VALID_GROUP_N:
            raise ValueError(f"w4a8_p1_group_n must be one of {_W4A8_P1_VALID_GROUP_N}")
        w4a8_p2_group_n = payload.get("w4a8_p2_group_n", 8)
        if type(w4a8_p2_group_n) is not int:
            raise TypeError("w4a8_p2_group_n must be an integer")
        if w4a8_p2_group_n not in _W4A8_P2_VALID_GROUP_N:
            raise ValueError(f"w4a8_p2_group_n must be one of {_W4A8_P2_VALID_GROUP_N}")
        return cls(
            backend=backend,
            route_planner=route_planner,
            max_active_clusters=max_active_clusters,
            micro_fc1_tile_n=micro_fc1_tile_n,
            micro_fc1_max_copy_groups=micro_fc1_max_copy_groups,
            micro_fc1_pipeline_stages=micro_fc1_pipeline_stages,
            micro_fc1_coalesced=micro_fc1_coalesced,
            dynamic_tile_m=dynamic_tile_m,
            dynamic_mma_warps=dynamic_mma_warps,
            materialized_fc1_cta_budget=materialized_fc1_cta_budget,
            dynamic_route_mode=dynamic_route_mode,
            w4a16_route_mode=w4a16_route_mode,
            nvfp4_share_input=payload["nvfp4_share_input"],
            nvfp4_materialize_intermediate=payload["nvfp4_materialize_intermediate"],
            csf_inline_scales=payload["csf_inline_scales"],
            csf_inline_phase2=csf_inline_phase2,
            compact_fuse_input_quantization=payload["compact_fuse_input_quantization"],
            w4a16_tile_config=tiles,
            w4a16_block_size_m=payload["w4a16_block_size_m"],
            w4a16_pipeline_stages=payload["w4a16_pipeline_stages"],
            w4a16_fc1_pipeline_stages=payload["w4a16_fc1_pipeline_stages"],
            w4a16_direct_schedule=payload["w4a16_direct_schedule"],
            w4a16_packed_schedule=payload.get("w4a16_packed_schedule", "fused"),
            w4a16_small_m_occupancy=w4a16_small_m_occupancy,
            nvfp4_decode_tc=nvfp4_decode_tc,
            nvfp4_decode_tc_chunk_groups=nvfp4_decode_tc_chunk_groups,
            nvfp4_decode_tc_fc1_warps=nvfp4_decode_tc_fc1_warps,
            split_phase_pdl=split_phase_pdl,
            packed_m32=packed_m32,
            w4a8_p1_group_n=w4a8_p1_group_n,
            w4a8_p2_group_n=w4a8_p2_group_n,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "route_planner": self.route_planner,
            "max_active_clusters": self.max_active_clusters,
            "micro_fc1_tile_n": self.micro_fc1_tile_n,
            "micro_fc1_max_copy_groups": self.micro_fc1_max_copy_groups,
            "micro_fc1_pipeline_stages": self.micro_fc1_pipeline_stages,
            "micro_fc1_coalesced": self.micro_fc1_coalesced,
            "dynamic_tile_m": self.dynamic_tile_m,
            "dynamic_mma_warps": self.dynamic_mma_warps,
            "materialized_fc1_cta_budget": self.materialized_fc1_cta_budget,
            "compact_fuse_input_quantization": self.compact_fuse_input_quantization,
            "dynamic_route_mode": self.dynamic_route_mode,
            "w4a16_route_mode": self.w4a16_route_mode,
            "nvfp4_share_input": self.nvfp4_share_input,
            "nvfp4_materialize_intermediate": self.nvfp4_materialize_intermediate,
            "csf_inline_scales": self.csf_inline_scales,
            "csf_inline_phase2": self.csf_inline_phase2,
            "w4a16_tile_config": self.w4a16_tile_config,
            "w4a16_block_size_m": self.w4a16_block_size_m,
            "w4a16_pipeline_stages": self.w4a16_pipeline_stages,
            "w4a16_fc1_pipeline_stages": self.w4a16_fc1_pipeline_stages,
            "w4a16_direct_schedule": self.w4a16_direct_schedule,
            "w4a16_packed_schedule": self.w4a16_packed_schedule,
            "w4a16_small_m_occupancy": self.w4a16_small_m_occupancy,
            "nvfp4_decode_tc": self.nvfp4_decode_tc,
            "nvfp4_decode_tc_chunk_groups": self.nvfp4_decode_tc_chunk_groups,
            "nvfp4_decode_tc_fc1_warps": self.nvfp4_decode_tc_fc1_warps,
            "split_phase_pdl": self.split_phase_pdl,
            "packed_m32": self.packed_m32,
            "w4a8_p1_group_n": self.w4a8_p1_group_n,
            "w4a8_p2_group_n": self.w4a8_p2_group_n,
        }


# Each pair is (K, N). Both fused phases share a CTA, hence their thread
# counts must match; their tile shapes may differ. These are existing kernel
# geometries, independent of the codec's packed storage and live token count.
_W4A16_MOE_TILES = ((128, 64), (64, 128), (128, 128), (64, 256))
_W4A8_P1_VALID_GROUP_N: tuple[int, ...] = (4, 6, 12)
_W4A8_P2_VALID_GROUP_N: tuple[int, ...] = (4, 8, 10, 16, 20, 40)
_NVFP4_DECODE_TC_FC1_WARPS: tuple[int, ...] = (1, 2, 4, 5, 6, 8)
_COMPACT_MICRO_COALESCED_MAX_TOKENS = 170
_COMPACT_MICRO_COALESCED_MAX_PAIRS = 1024


def _split_packed_projections_supported(query):
    return (
        (
            (
                query.w4a16_weight_layout == "packed"
                and query.w4a16_scale_format == "e8m0_k32"
                and query.activation in {"silu", "situ", "swigluoai_uninterleave"}
            )
            or (
                query.source_format in {"nrv1", "nrv2"}
                and query.activation == "relu2"
                # Non-cooperative split launches place routed rows on grid.y.
                and query.routed_rows <= 65535
            )
        )
        and query.io_dtype == "bfloat16"
        and not query.collect_activation_amax
        and not query.controls.get("w4a16_prefill_fused_sum", False)
    )


def _uniform_trellis_w4a16_tunable(query: MoeDecodeQuery) -> bool:
    """Whether a Trellis query uses uniform 16x16 full-rotation W4A16 storage.

    Uniform ``trellis_t256`` weights store independent 16x16 tiles without
    pair-mode or intermediate-Hadamard tile coupling, so FC1/FC2 CTA tile
    shapes, route block sizes, and pipeline depths can be selected per regime
    without repacking weights.
    """
    return bool(
        query.source_format in ("b12x_trellis", "exl3")
        and (query.quant_mode == "w4a16" or "w4a16" in query.quant_modes)
        and (
            is_gated_moe_activation(query.activation)
            or query.activation in ("relu2", CLAMPED_RELU2)
        )
        and query.w4a16_weight_layout in (None, "trellis_t256")
        and query.w4a16_scale_format in (None, "e4m3_k32")
        and query.trellis_rate_granularity in (None, "uniform")
        and not query.trellis_pair_kinds
        and not query.trellis_tier_bits
        and not query.intermediate_hadamard
        and query.hidden_size % 128 == 0
        and query.intermediate_size % 128 == 0
    )


def _mixed_trellis_w4a16_tunable(query: MoeDecodeQuery) -> bool:
    """Whether a Trellis query uses projection-mixed full-rotation W4A16 storage."""
    is_mixed_granularity = (
        query.trellis_tier_bits is not None
        and query.trellis_rate_granularity in ("per_expert", "per_expert_projection")
    ) or (
        query.trellis_tier_bits is None
        and query.trellis_codebook in (None, "mcg")
        and query.trellis_rate_granularity == "per_expert_projection"
    )
    return bool(
        query.source_format in ("b12x_trellis", "exl3")
        and (query.quant_mode == "w4a16" or "w4a16" in query.quant_modes)
        and (
            is_gated_moe_activation(query.activation)
            or query.activation in ("relu2", CLAMPED_RELU2)
        )
        and query.w4a16_weight_layout in (None, "trellis_t256")
        and query.w4a16_scale_format in (None, "e4m3_k32")
        and is_mixed_granularity
        and not query.trellis_pair_kinds
        and not query.intermediate_hadamard
        and query.hidden_size % 128 == 0
        and query.intermediate_size % 128 == 0
    )


def _validate_w4a16_launch(query, config):
    knobs = (
        config.w4a16_tile_config,
        config.w4a16_block_size_m,
        config.w4a16_pipeline_stages,
    )
    if (
        all(value is None for value in knobs)
        and config.w4a16_fc1_pipeline_stages is None
    ):
        return
    is_block_codec = query.source_format in (*BLOCK_CODECS, "nrv1", "nrv2")
    is_uniform_trellis = _uniform_trellis_w4a16_tunable(query)
    is_mixed_trellis = _mixed_trellis_w4a16_tunable(query)
    is_trellis = is_uniform_trellis or is_mixed_trellis
    if config.backend != "w4a16" or not (
        is_block_codec
        or is_trellis
        or query.source_format in ("modelopt_nvfp4", "fp4_e8m0_k32")
    ):
        raise ValueError(
            "W4A16 tile tuning requires packed FP4, block-codec, or Trellis weights"
        )
    if not is_block_codec and config.w4a16_route_mode != "packed":
        raise ValueError("explicit FP4 W4A16 launch geometry requires packed routing")
    if any(value is None for value in knobs):
        raise ValueError(
            "W4A16 tile, route-block and pipeline choices must be specified together"
        )
    tiles, block, stages = knobs
    fc1_stages = config.w4a16_fc1_pipeline_stages
    if is_trellis and fc1_stages is not None:
        raise ValueError(
            "w4a16_fc1_pipeline_stages is not supported for Trellis W4A16 launches"
        )
    if fc1_stages is not None and (
        type(fc1_stages) is not int or fc1_stages not in (2, 3, 4, 5)
    ):
        raise ValueError("unsupported W4A16 FC1 pipeline depth")
    if (
        not isinstance(tiles, tuple)
        or len(tiles) != 4
        or any(type(v) is not int for v in tiles)
    ):
        raise ValueError("W4A16 tile config must contain four integers")
    if type(block) is not int or block not in (8, 16, 32, 48, 64):
        raise ValueError("unsupported W4A16 route-block size")
    if type(stages) is not int or stages not in (2, 3, 4, 5):
        raise ValueError("unsupported W4A16 pipeline depth")
    if query.w4a16_block_size_m is not None and block != query.w4a16_block_size_m:
        raise ValueError("W4A16 tuning conflicts with the declared route-block size")
    if config.w4a16_route_mode == "direct" and block != 8:
        raise ValueError("direct block-codec routing requires an M8 route block")
    if tiles[:2] not in _W4A16_MOE_TILES or tiles[2:] not in _W4A16_MOE_TILES:
        raise ValueError("unsupported W4A16 tile geometry")
    if tiles[0] * tiles[1] != tiles[2] * tiles[3]:
        raise ValueError("fused W4A16 FC1/FC2 thread counts must match")
    if is_mixed_trellis:
        if tiles[0] < 128:
            raise ValueError("mixed Trellis FC1 requires tile_k >= 128")
        if block > mixed_trellis_max_route_block_size(
            _resolved_mixed_trellis_tier_bits(query)
        ):
            raise ValueError(
                "mixed Trellis route-block size exceeds cooperative tier budget"
            )
        if config.w4a16_small_m_occupancy != 1:
            raise ValueError(
                "mixed Trellis W4A16 launches require w4a16_small_m_occupancy == 1"
            )
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _candidate_tile_fits,
        _DEFAULT_MAX_SHARED_MEM,
    )

    # Projection-major full-rotation Trellis requires fc1_tile_n to divide
    # each gate/up projection width (intermediate_size), not just 2*I.
    fc1_n = (
        query.intermediate_size
        if is_trellis
        else moe_activation_w1_rows(query.activation, query.intermediate_size)
    )
    weight_layout = (
        query.source_format
        if is_block_codec
        else "trellis_t256"
        if is_trellis
        else (query.w4a16_weight_layout or "packed")
    )
    scale_format = (
        "e4m3_k32" if is_trellis else (query.w4a16_scale_format or "e4m3_k16")
    )
    weight_bits = (
        mixed_trellis_max_planner_bits(_resolved_mixed_trellis_tier_bits(query))
        if is_mixed_trellis
        else trellis_planner_weight_bits(query.trellis_bits or 3)
        if is_uniform_trellis
        else 4
    )
    fc2_block = 8 if (is_mixed_trellis and block in (32, 64)) else block
    for n, k, tile_k, tile_n, phase_stages, phase_block in (
        (fc1_n, query.hidden_size, *tiles[:2], fc1_stages or stages, block),
        (query.hidden_size, query.intermediate_size, *tiles[2:], stages, fc2_block),
    ):
        if not _candidate_tile_fits(
            problem_n=n,
            problem_k=k,
            cta_m_blocks=(phase_block + 15) // 16,
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=tile_n * tile_k // 64,
            max_shared_mem=_DEFAULT_MAX_SHARED_MEM - 512,
            weight_layout=weight_layout,
            scale_format=scale_format,
            weight_bits=weight_bits,
            uses_m_block_8=phase_block == 8,
            pipeline_stages=phase_stages,
            small_m_occupancy=config.w4a16_small_m_occupancy,
        ):
            raise ValueError(
                "W4A16 tile/pipeline exceeds geometry or shared-memory limits"
            )


def _validate_query(query: MoeDecodeQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, MoeDecodeQuery):
        raise TypeError("query must be MoeDecodeQuery")
    if query.output_layout not in {"token", "routes"}:
        raise ValueError("MoE output layout must be token or routes")
    if type(query.split_fc1_scales) is not bool:
        raise TypeError("split_fc1_scales must be boolean")
    AutotuneEffort(query.autotune_effort)
    if not isinstance(query.controls, FrozenMapping):
        raise TypeError("MoE controls must be frozen declaration metadata")
    if query.a4_prefill is not None and type(query.a4_prefill) is not bool:
        raise TypeError("a4_prefill must be a boolean or None")
    if query.controls.get("trellis_decode_table", "auto") not in {
        "auto",
        "compact",
        "full",
    }:
        raise ValueError("trellis decode table must be auto, compact, or full")
    # The small-M arm choice is a declared plan parameter; its resolved pair is
    # part of the query identity, so a hand-built query cannot carry a value the
    # arm has no programs for.
    has_smallm = "trellismx_smallm" in query.controls
    if has_smallm != ("trellismx_smallm_limit" in query.controls):
        raise ValueError(
            "TrellisMX small-M controls must declare the arm choice and its limit"
        )
    if has_smallm:
        if type(query.controls["trellismx_smallm"]) is not bool:
            raise TypeError("TrellisMX small-M arm choice must be boolean")
        limit = query.controls["trellismx_smallm_limit"]
        from b12x.moe._shared.kernels.trellismx_smallm import SMALLM_MAX_TOKENS

        if type(limit) is not int or not 0 <= limit <= SMALLM_MAX_TOKENS:
            raise ValueError(
                "TrellisMX small-M limit must be an integer in "
                f"0..{SMALLM_MAX_TOKENS}; got {limit!r}"
            )
    if query.io_dtype not in {"bfloat16", "float16"}:
        raise TypeError("MoE I/O dtype must be bfloat16 or float16")
    if query.route_logits_dtype not in {None, "float16", "bfloat16", "float32"}:
        raise TypeError("MoE router logits dtype is unsupported")
    if query.numerical_recipe is not None and not isinstance(
        query.numerical_recipe, str
    ):
        raise TypeError("MoE numerical_recipe must be a string or null")
    if "w4a16_small_m_occupancy" in query.controls:
        occ = query.controls["w4a16_small_m_occupancy"]
        if type(occ) is not int:
            raise TypeError("w4a16_small_m_occupancy must be an integer (1 or 2)")
        if occ not in (1, 2):
            raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
    if "w4a16_small_m_occupancy_pinned" in query.controls:
        if type(query.controls["w4a16_small_m_occupancy_pinned"]) is not bool:
            raise TypeError("w4a16_small_m_occupancy_pinned must be boolean")
    if type(query.shared_input_scales) is not bool:
        raise TypeError("shared_input_scales must be boolean")
    if type(query.csf_inline_scales) is not bool:
        raise TypeError("csf_inline_scales must be boolean")
    if type(query.csf_inline_scales_versioned) is not bool:
        raise TypeError("csf_inline_scales_versioned must be boolean")
    if not query.weight_layouts:
        raise ValueError("MoE query requires declared weight layouts")
    if (
        isinstance(query.reserve_sms, bool)
        or not isinstance(query.reserve_sms, int)
        or query.reserve_sms < 0
    ):
        raise ValueError("MoE reserve_sms must be a non-negative integer")
    if query.trellis_bits is not None:
        if not is_canonical_trellis_bits(query.trellis_bits):
            raise ValueError(
                "MoE trellis_bits must be a canonical supported bitrate in "
                f"{TRELLIS256_BITS} or None, got {query.trellis_bits!r}"
            )
        if is_half_bit_trellis(query.trellis_bits):
            if query.trellis_codebook != MUL1:
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    f"explicit trellis_codebook='mul1', got {query.trellis_codebook!r}"
                )
            if query.quant_mode != "w4a16" or query.quant_modes != ("w4a16",):
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    f"quant_mode='w4a16' and quant_modes=('w4a16',), got "
                    f"quant_mode={query.quant_mode!r}, quant_modes={query.quant_modes!r}"
                )
            if query.trellis_rate_granularity not in (None, "uniform"):
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    "uniform rate granularity, got "
                    f"{query.trellis_rate_granularity!r}"
                )
            if query.trellis_pair_kinds:
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} is "
                    "incompatible with trellis_pair_kinds"
                )
            if query.intermediate_hadamard:
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} is "
                    "incompatible with intermediate_hadamard"
                )
            if query.source_format not in ("exl3", "b12x_trellis"):
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    f"source_format in ('exl3', 'b12x_trellis'), got {query.source_format!r}"
                )
            if query.weight_layouts != ("trellis_native",):
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    f"weight_layouts=('trellis_native',), got {query.weight_layouts!r}"
                )
            if query.w4a16_weight_layout != "trellis_t256":
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    f"w4a16_weight_layout='trellis_t256', got {query.w4a16_weight_layout!r}"
                )
            if query.w4a16_scale_format != "e4m3_k32":
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} requires "
                    f"w4a16_scale_format='e4m3_k32', got {query.w4a16_scale_format!r}"
                )
            if query.intermediate_hadamard_blocks is not None:
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} is "
                    "incompatible with intermediate_hadamard_blocks"
                )
            if query.collect_activation_amax:
                raise ValueError(
                    f"half-bit MoE trellis_bits={query.trellis_bits} is "
                    "incompatible with collect_activation_amax"
                )
    if query.trellis_tile_config is not None and (
        not isinstance(query.trellis_tile_config, tuple)
        or len(query.trellis_tile_config) != 4
        or any(type(v) is not int or v <= 0 for v in query.trellis_tile_config)
    ):
        raise ValueError(
            "MoE trellis_tile_config must be a 4-tuple of positive integers"
        )
    if type(query.intermediate_hadamard) is not bool:
        raise TypeError("intermediate_hadamard must be boolean")
    if query.trellis_codebook is not None and (
        not isinstance(query.trellis_codebook, str) or not query.trellis_codebook
    ):
        raise ValueError("MoE trellis_codebook must be a non-empty string or None")
    if query.trellis_rate_granularity is not None and (
        not isinstance(query.trellis_rate_granularity, str)
        or not query.trellis_rate_granularity
    ):
        raise ValueError(
            "MoE trellis_rate_granularity must be a non-empty string or None"
        )
    if query.trellis_pair_kinds is not None and (
        not isinstance(query.trellis_pair_kinds, tuple)
        or not query.trellis_pair_kinds
        or any(not isinstance(v, str) or not v for v in query.trellis_pair_kinds)
    ):
        raise ValueError(
            "MoE trellis_pair_kinds must be a non-empty tuple of non-empty strings"
        )
    if query.trellis_tier_bits is not None:
        if (
            not isinstance(query.trellis_tier_bits, tuple)
            or not 2 <= len(query.trellis_tier_bits) <= 4
            or any(not is_canonical_trellis_bits(v) for v in query.trellis_tier_bits)
            or len(set(query.trellis_tier_bits)) != len(query.trellis_tier_bits)
        ):
            raise ValueError(
                "MoE trellis_tier_bits must be a tuple of 2..4 distinct canonical bitrates"
            )
    if query.intermediate_hadamard_blocks is not None and (
        not isinstance(query.intermediate_hadamard_blocks, tuple)
        or len(query.intermediate_hadamard_blocks) != 2
        or any(type(v) is not int or v <= 0 for v in query.intermediate_hadamard_blocks)
    ):
        raise ValueError(
            "MoE intermediate_hadamard_blocks must be a 2-tuple of positive integers"
        )
    normalize_relu2_clamp_scale_for_activation(
        query.activation, query.relu2_clamp_scale
    )


def _nvfp4_query(query):
    return query.quant_mode == "nvfp4" or (
        query.quant_mode == "multi" and "nvfp4" in query.quant_modes
    )


def _w4a16_a4_prefill_active(query) -> bool:
    """Whether W4A16 A4 prefill governs inline-CSF eligibility and row caps."""
    if query.quant_mode != "w4a16":
        return False
    if query.a4_prefill is True:
        return True
    if query.a4_prefill is not None or not query.controls.get(
        "w4a16_a4_prefill_enabled", False
    ):
        return False
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import a4_prefill_supported

    swiglu_limit = {"+inf": float("inf"), "-inf": float("-inf")}.get(
        query.swiglu_limit, query.swiglu_limit
    )
    return a4_prefill_supported(
        prepared_layout=query.w4a16_weight_layout,
        scale_format=query.w4a16_scale_format,
        activation=query.activation,
        swiglu_limit=swiglu_limit,
        dtype=query.io_dtype,
        hidden_size=int(query.hidden_size),
        intermediate_size=int(query.intermediate_size),
    )


def _w4a16_small_m_occupancy_pinned(query: MoeDecodeQuery) -> int | None:
    """Return an explicit caller or environment small-M occupancy pin, if any."""
    raw = query.controls.get("w4a16_small_m_occupancy")
    if raw is None:
        return None
    if type(raw) is not int:
        raise TypeError("w4a16_small_m_occupancy must be an integer (1 or 2)")
    if raw not in (1, 2):
        raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
    pinned = query.controls.get("w4a16_small_m_occupancy_pinned", False)
    if type(pinned) is not bool:
        raise TypeError("w4a16_small_m_occupancy_pinned must be boolean")
    # Also honor legacy hand-built queries that set controls["w4a16_small_m_occupancy"]=2
    # without recording w4a16_small_m_occupancy_pinned.
    if pinned or raw == 2:
        return raw
    return None


def _w4a16_small_m_occupancy_eligible(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig | None = None,
) -> bool:
    """Whether packed NVFP4 or uniform Trellis W4A16 small-M (m8) two-CTA occupancy applies."""
    if config is not None and config.backend != "w4a16":
        return False
    if query.quant_mode != "w4a16" and "w4a16" not in query.quant_modes:
        return False
    if _uniform_trellis_w4a16_tunable(query):
        block = (
            config.w4a16_block_size_m
            if config is not None and config.w4a16_block_size_m is not None
            else query.w4a16_block_size_m
        )
        if block is not None:
            return block == 8
        from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m

        route_experts = query.route_num_experts or query.num_experts
        return (
            select_route_block_size_m(query.num_tokens, query.top_k, route_experts) == 8
        )
    if query.source_format != "modelopt_nvfp4":
        return False
    # Exclude only plans fixed to A4 prefill; hybrid plans (a4_prefill=None)
    # still compile W4A16 small-M decode kernels with small_m_occupancy.
    if query.a4_prefill is True:
        return False
    from ._impl import _w4a16_weight_layout_for_source

    layout = query.w4a16_weight_layout or _w4a16_weight_layout_for_source(
        query.source_format,
        hidden_size=query.hidden_size,
        intermediate_size=query.intermediate_size,
    )
    if layout != "packed":
        return False
    if query.w4a16_scale_format not in (None, "e4m3_k16"):
        return False
    block = (
        config.w4a16_block_size_m
        if config is not None and config.w4a16_block_size_m is not None
        else query.w4a16_block_size_m
    )
    if block is not None:
        return block == 8
    from b12x.moe._shared.kernels.w4a16.host import (
        route_pack_token_capacity,
        select_route_block_size_m,
    )

    route_experts = query.route_num_experts or query.num_experts
    bucketed_tokens = route_pack_token_capacity(query.num_tokens, query.top_k)
    return select_route_block_size_m(bucketed_tokens, query.top_k, route_experts) == 8


def _sm121_trellis_t256_m8_tile(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
) -> tuple[int, int, int, int] | None:
    """SM121 uniform Trellis m8 decode tile when I is not divisible by 256.

    When intermediate_size is divisible by 128 but not 256, weight planning
    falls back from 256-thread (64, 256) tiles to 128-thread (64, 128) tiles
    at 1 CTA/SM (4 warps/SM). Promoting small-M (bsm=8) launches on SM121 to
    256-thread tiles with 3 stages and 2 CTAs/SM raises occupancy to 16
    warps/SM without changing weight storage.
    """
    if not (
        config.backend == "w4a16"
        and _uniform_trellis_w4a16_tunable(query)
        and _w4a16_small_m_occupancy_eligible(query, config)
        and query.w4a16_block_size_m in (None, 8)
        and query.intermediate_size % 256 != 0
    ):
        return None
    tile = (128, 128, 64, 256) if query.hidden_size % 256 == 0 else (128, 128, 128, 128)
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _candidate_tile_fits,
        _DEFAULT_MAX_SHARED_MEM,
    )

    weight_bits = trellis_planner_weight_bits(query.trellis_bits or 3)
    if all(
        _candidate_tile_fits(
            problem_n=n,
            problem_k=k,
            cta_m_blocks=1,
            tile_n=tn,
            tile_k=tk,
            cta_threads=tn * tk // 64,
            max_shared_mem=_DEFAULT_MAX_SHARED_MEM - 512,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            weight_bits=weight_bits,
            uses_m_block_8=True,
            pipeline_stages=3,
            small_m_occupancy=2,
        )
        for (n, k), (tk, tn) in (
            ((query.intermediate_size, query.hidden_size), tile[:2]),
            ((query.hidden_size, query.intermediate_size), tile[2:]),
        )
    ):
        return tile
    return None


def _sm121_trellis_t256_m64_prefill_tile(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
) -> tuple[int, int, int, int] | None:
    """SM121 M>=64 uniform trellis_t256 prefill tile where 3 stages restore 2 CTAs/SM."""
    if not _uniform_trellis_w4a16_tunable(query):
        return None
    if config.backend != "w4a16" or config.w4a16_route_mode != "packed":
        return None
    if config.w4a16_tile_config is not None or config.w4a16_pipeline_stages is not None:
        return None
    from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m

    bsm = (
        query.w4a16_block_size_m
        if query.w4a16_block_size_m is not None
        else select_route_block_size_m(
            query.num_tokens,
            query.top_k,
            query.route_num_experts or query.num_experts,
        )
    )
    if bsm != 64:
        return None
    if query.intermediate_size % 256 == 0 and query.hidden_size % 256 == 0:
        return None
    tile = (64, 128, 64, 128)
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _candidate_tile_fits,
        _DEFAULT_MAX_SHARED_MEM,
    )

    weight_bits = trellis_planner_weight_bits(query.trellis_bits or 3)
    if all(
        _candidate_tile_fits(
            problem_n=n,
            problem_k=k,
            cta_m_blocks=4,
            tile_n=tn,
            tile_k=tk,
            cta_threads=tn * tk // 64,
            max_shared_mem=_DEFAULT_MAX_SHARED_MEM - 512,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            weight_bits=weight_bits,
            uses_m_block_8=False,
            pipeline_stages=3,
            small_m_occupancy=1,
        )
        for (n, k), (tk, tn) in (
            ((query.intermediate_size, query.hidden_size), tile[:2]),
            ((query.hidden_size, query.intermediate_size), tile[2:]),
        )
    ):
        return tile
    return None


def _sm121_csf_small_m_band(query: MoeDecodeQuery, config: MoeDecodeConfig) -> bool:
    """Small-M packed NVFP4+CSF decode band where SM121 prefers occ=2 + inline CSF."""
    return bool(
        query.csf_inline_scales
        and config.backend == "w4a16"
        and not _w4a16_a4_prefill_active(query)
        and _csf_inline_eligible(query, config)
        and query.routed_rows <= 16 * query.num_experts
        and query.num_tokens <= 32
        and (
            query.num_tokens >= 8
            or (query.num_tokens >= 2 and query.hidden_size >= 4096)
            or (
                query.io_dtype == "bfloat16"
                and 2048 <= query.hidden_size <= 7168
                and (
                    320 <= query.intermediate_size <= 2048
                    or (query.num_tokens >= 4 and query.intermediate_size == 256)
                )
            )
        )
    )


def _sm121_w4a16_t256_m8_band(query: MoeDecodeQuery, config: MoeDecodeConfig) -> bool:
    """SM121 packed NVFP4 m8 decode band preferring 256-thread (128,128,64,256) occ=2.

    Default small-batch W4A16 tile selection omits ``(64, 256, 256)``, so shards
    with ``intermediate_size % 128 == 64`` fall back to 128-thread
    ``(64, 128, 64, 128)`` tiles (4 warps/CTA). Likewise, ``intermediate_size ==
    256`` drops FC2 back from ``(64, 256)`` to ``(128, 128)`` above the 8-token
    decode override cap. On SM121, explicit packed ``(128, 128, 64, 256)`` with
    ``block_size_m=8``, 3 stages, and 2 CTAs/SM raises warp occupancy to 16
    warps/SM and cuts decode latency across the measured bounds below.
    """
    if not (
        config.backend == "w4a16"
        and query.source_format == "modelopt_nvfp4"
        and query.io_dtype == "bfloat16"
        and is_gated_moe_activation(query.activation)
        and not _w4a16_a4_prefill_active(query)
        and _w4a16_small_m_occupancy_eligible(query, config)
        and query.w4a16_block_size_m in (None, 8)
        and 2048 <= query.hidden_size <= 4096
        and query.hidden_size % 256 == 0
    ):
        return False
    half_tile_n = (
        query.intermediate_size % 128 == 64
        and 320 <= query.intermediate_size <= 704
        and 4 <= query.num_tokens <= 32
    )
    narrow_i256_m16_32 = query.intermediate_size == 256 and 16 <= query.num_tokens <= 32
    return bool(half_tile_n or narrow_i256_m16_32)


def _w4a8_control_enabled(
    query: MoeDecodeQuery,
    control_key: str,
    env_name: str,
    *,
    default: bool,
) -> bool:
    if control_key in query.controls:
        value = query.controls[control_key]
        return default if value is None else bool(value)
    from ._impl import _env_flag

    return _env_flag(env_name, default=default)


def _w4a8_repacked_and_materialized(query: MoeDecodeQuery) -> tuple[bool, bool]:
    """Return ``(repacked, materialized)`` eligibility for dynamic W4A8 MX."""
    from ._impl import (
        _DYNAMIC_W4A8_MATERIALIZED_ENV,
        _DYNAMIC_W4A8_REPACKED_ENV,
        _DYNAMIC_W4A8_SHARE_INPUT_ENV,
    )

    repacked = (
        "qmma_repacked" in query.weight_layouts or _compact_w4a8_query(query)
    ) and _w4a8_control_enabled(
        query,
        "dynamic_w4a8_repacked",
        _DYNAMIC_W4A8_REPACKED_ENV,
        default=True,
    )
    if not repacked:
        return False, False
    if query.output_layout == "routes" or query.split_fc1_scales:
        # Route outputs and split FC1 gains require the monolithic dynamic
        # backend (runtime forces materialize_intermediate=False).
        return True, False
    n64_repacked = _compact_n64_w4a8_query(query)
    share_input = _w4a8_control_enabled(
        query,
        "dynamic_w4a8_share_input",
        _DYNAMIC_W4A8_SHARE_INPUT_ENV,
        default=True,
    )
    materialized = n64_repacked or (
        share_input
        and _w4a8_control_enabled(
            query,
            "dynamic_w4a8_materialized",
            _DYNAMIC_W4A8_MATERIALIZED_ENV,
            default=True,
        )
    )
    return True, bool(materialized)


def _csf_inline_eligible(query, config):
    """Only prepared compact CSF payloads expose inline scale candidates."""
    tile = query.controls.get("dynamic_tile_mn")
    tile_n_ok = tile is None or tuple(tile)[1] == 128
    if config.backend == "dynamic" and config.dynamic_tile_m not in {16, 32}:
        repacked, materialized = _w4a8_repacked_and_materialized(query)
        if not (
            query.quant_mode == "w4a8_mx"
            and query.source_format == "fp4_e8m0_k32"
            and query.hidden_size % 256 == 0
            and query.intermediate_size % 64 == 0
            and query.controls.get("dynamic_work_source") != "ready_queue"
            and config.dynamic_tile_m in {64, 128}
            and tile_n_ok
            and repacked
            and materialized
        ):
            return False
    if (
        query.csf_inline_scales
        and config.backend in {"micro", "dynamic"}
        and query.quant_mode == "w4a8_mx"
    ):
        activation_ok = query.activation == "silu" or (
            config.backend == "dynamic"
            and (
                config.dynamic_tile_m in {64, 128}
                or (config.dynamic_tile_m == 32 and config.packed_m32)
            )
            and query.activation == "situ"
        )
        return (
            (config.backend != "micro" or _compact_w4a8_query(query))
            and query.source_format == "fp4_e8m0_k32"
            and activation_ok
            and query.hidden_size % 256 == 0
            and query.intermediate_size % 64 == 0
            and (config.backend != "dynamic" or tile_n_ok)
        )
    if query.csf_inline_scales and config.backend == "w4a16":
        a4_active = _w4a16_a4_prefill_active(query)
        if a4_active:
            from b12x.moe._shared.kernels.w4a16.host import (
                route_pack_token_capacity,
            )
            from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
                a4_prefill_csf_inline_fits_smem,
            )

            a4_terms = int(query.controls.get("w4a16_a4_prefill_terms", 1))
            a4_fused_sum = bool(
                query.controls.get("w4a16_a4_prefill_fused_sum", False)
                and query.deterministic_output is False
                and not query.controls.get("w4a16_fp32_topk_weights", False)
            )
            bucketed_tokens = route_pack_token_capacity(query.num_tokens, query.top_k)
            if not a4_prefill_csf_inline_fits_smem(
                tokens=bucketed_tokens,
                topk=query.top_k,
                num_experts=query.num_experts,
                hidden_size=query.hidden_size,
                intermediate_size=query.intermediate_size,
                terms=a4_terms,
                fused_topk_sum=a4_fused_sum,
            ):
                return False
        return bool(
            query.quant_mode == "w4a16"
            and query.source_format in {"modelopt_nvfp4", "fp4_e8m0_k32"}
            and query.w4a16_scale_format in {"e4m3_k16", "e8m0_k32"}
            and query.hidden_size % (256 if a4_active else 128) == 0
            and query.intermediate_size % 64 == 0
            and query.w4a16_weight_layout == "packed"
            and (not a4_active or query.w4a16_scale_format == "e4m3_k16")
        )
    if query.csf_inline_scales and config.backend == "micro" and config.nvfp4_decode_tc:
        return bool(
            not config.nvfp4_materialize_intermediate
            and config.dynamic_tile_m is None
            and config.dynamic_route_mode is None
            and config.route_planner == "internal"
            and config.max_active_clusters is None
            and query.csf_inline_scales_versioned
            and _nvfp4_decode_tc_query_supported(query, None)
        )
    return bool(
        query.csf_inline_scales
        and _nvfp4_query(query)
        and config.backend == "dynamic"
        and not config.nvfp4_materialize_intermediate
        and query.activation == "silu"
        and query.hidden_size % 128 == 0
        and query.intermediate_size % 64 == 0
        and tile_n_ok
    )


def _csf_inline_phase2_eligible(query, config):
    """Asymmetric CSF: Phase 2 decodes compact CSF inline while Phase 1 reads external w1_blockscale."""
    from ._impl import _w4a8_asym_csf_phase2_core_eligible

    if (
        not query.csf_inline_scales
        or config.backend != "dynamic"
        or config.csf_inline_scales
        or not _w4a8_asym_csf_phase2_core_eligible(
            quant_mode=query.quant_mode,
            source_format=query.source_format,
            activation=query.activation,
            tile_m=config.dynamic_tile_m,
            hidden_size=query.hidden_size,
            intermediate_size=query.intermediate_size,
        )
    ):
        return False
    tile = query.controls.get("dynamic_tile_mn")
    if tile is not None and tuple(tile)[1] != 128:
        return False
    repacked, materialized = _w4a8_repacked_and_materialized(query)
    if not repacked:
        return False
    if config.dynamic_tile_m in {64, 128} or (
        config.dynamic_tile_m == 32 and config.packed_m32
    ):
        return bool(
            materialized and query.controls.get("dynamic_work_source") != "ready_queue"
        )
    return True


def _packed_m32_eligible(query, config) -> bool:
    """Compact M32 split-materialized W4A8 Phase 1/2 fast path."""
    if (
        query.quant_mode != "w4a8_mx"
        or query.source_format != "fp4_e8m0_k32"
        or query.output_layout == "routes"
        or query.split_fc1_scales
        or config.backend != "dynamic"
        or config.dynamic_tile_m != 32
        or config.dynamic_route_mode != "grouped"
        or _compact_n64_w4a8_query(query)
        or query.activation not in {"silu", "situ", CLAMPED_RELU2}
        or query.hidden_size % 256 != 0
        or query.intermediate_size % 128 != 0
        or query.controls.get("dynamic_work_source") == "ready_queue"
    ):
        return False
    tile = query.controls.get("dynamic_tile_mn")
    if tile is not None and tuple(tile)[1] != 128:
        return False
    repacked, materialized = _w4a8_repacked_and_materialized(query)
    return bool(repacked and materialized)


def _w4a8_l2_strip_group_eligible(query, config) -> bool:
    """True when W4A8 Phase 1 (fast_m128_src) and Phase 2 (fast_k64_path) L2 strip grouping runs."""
    if (
        query.quant_mode != "w4a8_mx"
        or query.source_format != "fp4_e8m0_k32"
        or query.output_layout == "routes"
        or query.split_fc1_scales
        or config.backend != "dynamic"
        or config.dynamic_route_mode != "grouped"
        or query.activation not in {"silu", "situ", CLAMPED_RELU2}
        or query.controls.get("dynamic_work_source") == "ready_queue"
    ):
        return False
    tile = query.controls.get("dynamic_tile_mn")
    if tile is not None and (
        tuple(tile)[0] != config.dynamic_tile_m or tuple(tile)[1] != 128
    ):
        return False
    if config.dynamic_tile_m == 32:
        return bool(config.packed_m32 and _packed_m32_eligible(query, config))
    if config.dynamic_tile_m != 128:
        return False
    if not _compact_n64_w4a8_query(query):
        if query.hidden_size % 256 != 0 or query.intermediate_size % 32 != 0:
            return False
    elif query.hidden_size % 128 != 0:
        return False
    repacked, materialized = _w4a8_repacked_and_materialized(query)
    return bool(repacked and materialized)


def _split_phase_pdl_eligible(query, config, device=None) -> bool:
    """Consumer-only SM120+ PDL on split-materialized W4A8 Phase 1 and Phase 2."""
    if device is not None and device.compute_capability[0] < 12:
        return False
    if (
        query.quant_mode != "w4a8_mx"
        or query.source_format != "fp4_e8m0_k32"
        or query.output_layout == "routes"
        or query.split_fc1_scales
        or config.backend != "dynamic"
        or config.route_planner != "triton"
        or config.dynamic_route_mode != "grouped"
        or not query.prequantized_input
        or query.activation not in {"silu", "situ", CLAMPED_RELU2}
        or query.hidden_size % 256 != 0
        or query.intermediate_size % 64 != 0
        or query.controls.get("dynamic_work_source") == "ready_queue"
    ):
        return False
    tile_ok = config.dynamic_tile_m == 128 or (
        config.dynamic_tile_m == 32 and config.packed_m32
    )
    if not tile_ok:
        return False
    repacked, materialized = _w4a8_repacked_and_materialized(query)
    return bool(repacked and materialized)


def _compact_n64_w4a8_query(query):
    """All gated compact-N64 weight-repack shapes (intermediate_size % 128 == 64)."""
    return (
        query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 64
        and is_gated_moe_activation(query.activation)
    )


def _compact_w4a8_query(query):
    """SiLU-only compact-N64 paths (compact micro, inline CSF, launch ladder)."""
    return _compact_n64_w4a8_query(query) and query.activation == "silu"


def _compact_n64_external_route_plan_requires_m16(query: MoeDecodeQuery) -> bool:
    if (
        query.prequantized_input
        or not query.controls.get("dynamic_external_route_plan")
        or not _compact_n64_w4a8_query(query)
    ):
        return False
    from ._impl import _dynamic_external_route_plan_supported

    return _dynamic_external_route_plan_supported(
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


def _compact_input_quantization_eligible(query, config):
    base_ok = (
        config.backend == "micro"
        and config.micro_fc1_tile_n == 128
        and _compact_w4a8_query(query)
        and not query.prequantized_input
        and query.io_dtype == "bfloat16"
        and query.activation == "silu"
        and query.hidden_size % 256 == 0
        and 2 <= query.num_tokens <= 16
    )
    if not base_ok:
        return False
    if config.micro_fc1_coalesced is False:
        return 4 <= query.num_tokens <= 8
    if config.micro_fc1_coalesced is None and (
        query.num_tokens > _COMPACT_MICRO_COALESCED_MAX_TOKENS
        or query.routed_rows > _COMPACT_MICRO_COALESCED_MAX_PAIRS
    ):
        return 4 <= query.num_tokens <= 8
    return True


def _repacked_w4a8_decode_query(query):
    from ._impl import SITU, _W4A8_DECODE_MAX_ROUTED_ROWS

    return (
        query.quant_mode == "w4a8_mx"
        and query.source_format == "fp4_e8m0_k32"
        and query.intermediate_size % 128 == 0
        and query.activation in {"silu", SITU, CLAMPED_RELU2}
        and 0 < query.routed_rows <= _W4A8_DECODE_MAX_ROUTED_ROWS
        and not query.deterministic_output
        and query.controls.get("dynamic_work_source") != "ready_queue"
    )


# Staged prefill accepts any engine prefill chunk from 8 to 131072 tokens.
_NRV2_STAGED_PREFILL_MAX_TOKENS = 131072


def _nrv2_staged_prefill_tokens(num_tokens) -> bool:
    return 8 <= int(num_tokens) <= _NRV2_STAGED_PREFILL_MAX_TOKENS


def _nrv2_staged_prefill_geometry(
    num_experts, hidden_size, intermediate_size, top_k
) -> bool:
    """True for a Bolt MoE geometry that the staged ReLU2 prefill admits."""
    return (
        int(hidden_size) == 1024
        and int(top_k) in _NRV2_STAGED_PREFILL_TOP_K
        and (int(num_experts), int(intermediate_size)) in _NRV2_STAGED_PREFILL_SHAPES
    )


# Explicit staged-prefill candidate shapes (num_experts, intermediate) from the Bolt
# checkpoints: A9B (top-k 9) and A12B (top-k 22), both with a 1024-wide MoE latent.
# The staged kernels do not specialize on top-k (a launch argument), so a shape that
# passes parity at one top-k uses the same compiled program at the other.
_NRV2_STAGED_PREFILL_TOP_K = frozenset({9, 22})
_NRV2_STAGED_PREFILL_SHAPES = frozenset(
    {
        (256, 1280),
        (256, 1536),
        (256, 2048),
        (256, 2304),
        (256, 2560),
        (320, 2048),
        (320, 2304),
        (320, 2560),
        (384, 2048),
        (384, 2304),
        (384, 2560),
        (448, 2304),
        (448, 2560),
        (512, 2304),
        (512, 2560),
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
    }
)


def _nvfp4_materialization_eligible(query, config):
    tile = query.controls.get("dynamic_tile_mn")
    return bool(
        _nvfp4_query(query)
        and config.backend == "dynamic"
        and config.dynamic_tile_m == 128
        and (tile is None or tuple(tile) == (128, 128))
        and (
            (
                query.activation == "silu"
                and not query.deterministic_output
                and query.shared_input_scales
                and config.nvfp4_share_input
            )
            or (
                config.nvfp4_materialize_intermediate
                and query.activation == "relu2"
                and query.deterministic_output
                and query.source_format in {"nrv2", "modelopt_nvfp4"}
                and query.io_dtype == "bfloat16"
                and _nrv2_staged_prefill_tokens(query.num_tokens)
                and _nrv2_staged_prefill_geometry(
                    query.num_experts,
                    query.hidden_size,
                    query.intermediate_size,
                    query.top_k,
                )
                and config.dynamic_route_mode in {None, "grouped"}
                and config.route_planner == "internal"
            )
        )
        and query.hidden_size % 128 == 0
        and query.intermediate_size % 128 == 0
        and query.controls.get("dynamic_work_source", "materialized_queue")
        != "ready_queue"
        and not query.controls.get("dynamic_down_scale", False)
        and query.controls.get("dynamic_swap_ab") in (None, "0")
    )


def _nvfp4_decode_tc_query_supported(
    query: MoeDecodeQuery,
    device: DeviceIdentity | None,
) -> bool:
    if device is not None and device.compute_capability[0] < 12:
        return False
    if (
        query.quant_mode != "nvfp4"
        or query.prequantized_input
        or query.controls.get("dynamic_down_scale", False)
    ):
        return False
    from b12x.moe._shared.kernels.nvfp4_decode_tc import nvfp4_decode_tc_supported

    # query.csf_inline_scales indicates compressed CSF scale planes are available
    # to race both expanded (config.csf_inline_scales=False) and inline
    # (config.csf_inline_scales=True) nvfp4_decode_tc candidates.
    return nvfp4_decode_tc_supported(
        k=query.hidden_size,
        inter=query.intermediate_size,
        m=query.num_tokens,
        top_k=query.top_k,
        activation=query.activation,
        w13_layout=query.w13_layout,
        io_dtype=query.io_dtype,
        apply_router_weight_on_input=query.apply_router_weight_on_input,
        collect_activation_amax=query.collect_activation_amax,
        csf_inline_scales=query.csf_inline_scales,
        split_fc1_scales=query.split_fc1_scales,
        output_layout=query.output_layout,
        deterministic_output=bool(query.deterministic_output),
        swiglu_limit=query.swiglu_limit,
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        swiglu_alpha=query.swiglu_alpha,
        swiglu_beta=query.swiglu_beta,
        num_experts=query.num_experts,
    )


# Candidate coverage from the Bolt checkpoint; engine policy awaits shape timings.
_NRV2_M1_DIRECT_SHAPES = frozenset(
    {
        (368, 2048),
        (304, 2048),
        (432, 2560),
        (240, 2048),
        (368, 2304),
        (304, 2304),
        (240, 2304),
        (240, 1536),
        (432, 2304),
        (368, 2560),
        (496, 2560),
        (304, 2560),
    }
)


def _validate_relu2_direct_scope(query, config):
    """Limit explicit ReLU2 direct routing across both public planning APIs."""
    if (
        config.backend == "dynamic"
        and config.dynamic_route_mode == "direct"
        and query.activation == "relu2"
        and not (
            query.quant_mode == "nvfp4"
            and query.source_format in {"nrv2", "modelopt_nvfp4"}
            and query.io_dtype == "bfloat16"
            and (
                query.num_tokens,
                query.top_k,
                query.routed_rows,
                query.hidden_size,
            )
            == (1, 9, 9, 1024)
            and (query.num_experts, query.intermediate_size) in _NRV2_M1_DIRECT_SHAPES
            and not query.deterministic_output
        )
    ):
        raise ValueError("ReLU2 direct routing requires Bolt M1 NRV2 or expanded NVFP4")


def validate_moe_decode_config(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    _device: DeviceIdentity | None,
) -> None:
    """Reject a decode config the query's recipe cannot execute."""
    if (query.output_layout == "routes" or query.split_fc1_scales) and (
        config.backend != "dynamic"
        or config.nvfp4_materialize_intermediate
        or config.packed_m32
        or config.split_phase_pdl
    ):
        raise ValueError(
            "route outputs and split FC1 gains require the monolithic dynamic backend"
        )
    if type(config.w4a16_small_m_occupancy) is not int:
        raise TypeError("w4a16_small_m_occupancy must be an integer")
    if config.w4a16_small_m_occupancy not in (1, 2):
        raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
    if config.w4a16_small_m_occupancy == 2:
        if not _w4a16_small_m_occupancy_eligible(query, config):
            raise ValueError(
                "w4a16_small_m_occupancy=2 requires packed NVFP4 W4A16 m8 or uniform Trellis W4A16 m8 execution"
            )
        if (
            config.w4a16_pipeline_stages is not None
            and config.w4a16_pipeline_stages > 3
        ) or (
            config.w4a16_fc1_pipeline_stages is not None
            and config.w4a16_fc1_pipeline_stages > 3
        ):
            raise ValueError(
                "w4a16_small_m_occupancy=2 requires at most 3 pipeline stages"
            )
    _validate_relu2_direct_scope(query, config)
    _validate_w4a16_launch(query, config)
    if type(config.micro_fc1_tile_n) is not int:
        raise TypeError("micro_fc1_tile_n must be an integer")
    if config.micro_fc1_tile_n not in (64, 128):
        raise ValueError("compact FC1 tile N must be 64 or 128")
    if type(config.micro_fc1_max_copy_groups) is not int:
        raise TypeError("micro_fc1_max_copy_groups must be an integer")
    if config.micro_fc1_max_copy_groups not in (1, 2):
        raise ValueError("compact FC1 permits one or two pending copy groups")
    if type(config.micro_fc1_pipeline_stages) is not int:
        raise TypeError("micro_fc1_pipeline_stages must be an integer")
    if config.micro_fc1_pipeline_stages not in (1, 2):
        raise ValueError("micro_fc1_pipeline_stages must be one or two")
    if query.source_format == "nrv1":
        if (
            query.quant_mode != "w4a16"
            or query.io_dtype != "bfloat16"
            or query.activation != "relu2"
            or query.hidden_size % 128
            or query.intermediate_size % 128
        ):
            raise ValueError("NRV1 requires BF16 A16, ReLU², and H/I divisible by 128")
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError("NRV1 direct routing is unsupported for this query")
    if query.source_format == "nrv2":
        if (
            query.quant_mode not in {"w4a16", "nvfp4"}
            or query.io_dtype != "bfloat16"
            or query.activation != "relu2"
            or query.hidden_size % 128
            or query.intermediate_size % 128
        ):
            raise ValueError(
                "NRV2 requires BF16 A16/A4, ReLU², and H/I divisible by 128"
            )
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError("NRV2 direct routing is unsupported for this query")
    if query.source_format in BLOCK_CODECS:
        if query.quant_mode != "w4a16" or query.io_dtype != "bfloat16":
            raise ValueError("IQ2_XS requires BF16 W4A16 execution")
        if (
            query.activation not in {"silu", "relu2"}
            or query.hidden_size
            % max(128, block_codec(query.source_format).block_weights)
            or query.intermediate_size
            % max(128, block_codec(query.source_format).block_weights)
        ):
            raise ValueError("IQ2_XS requires aligned SiLU or ReLU² geometry")
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError(
                    "IQ2_XS direct routing requires nondeterministic SiLU or ReLU² capacity <= 8, "
                    "without activation amax or input router weights"
                )
    if query.quant_mode == "multi":
        if config.backend == "w4a16":
            if "w4a16" not in query.quant_modes:
                raise ValueError(
                    "W4A16 backend is absent from the declared MoE recipes"
                )
            query = replace(query, quant_mode="w4a16")
        else:
            non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
            if len(non_a16) != 1:
                raise ValueError(
                    "non-W4A16 multi-recipe MoE requires an explicit recipe route"
                )
            query = replace(query, quant_mode=non_a16[0])
    if config.micro_fc1_tile_n == 64 and not (
        config.backend == "micro" and _compact_w4a8_query(query)
    ):
        raise ValueError("N64 FC1 tiles require native compact W4A8 micro geometry")
    if config.micro_fc1_max_copy_groups == 1 and not (
        config.backend == "micro" and _compact_w4a8_query(query)
    ):
        raise ValueError(
            "one pending FC1 copy group requires native compact micro execution"
        )
    if config.micro_fc1_pipeline_stages == 1 and not (
        config.backend == "micro"
        and _compact_w4a8_query(query)
        and config.micro_fc1_max_copy_groups == 1
    ):
        raise ValueError(
            "one FC1 pipeline stage requires native compact micro and one copy group"
        )
    if (
        config.micro_fc1_coalesced is not None
        and type(config.micro_fc1_coalesced) is not bool
    ):
        raise TypeError("micro_fc1_coalesced must be a boolean or null")
    if config.micro_fc1_coalesced is not None:
        if not (config.backend == "micro" and _compact_w4a8_query(query)):
            raise ValueError(
                "micro_fc1_coalesced requires native compact W4A8 micro execution"
            )
        if config.micro_fc1_coalesced and (
            query.num_tokens > _COMPACT_MICRO_COALESCED_MAX_TOKENS
            or query.routed_rows > _COMPACT_MICRO_COALESCED_MAX_PAIRS
        ):
            raise ValueError(
                "coalesced compact W4A8 requires "
                f"num_tokens <= {_COMPACT_MICRO_COALESCED_MAX_TOKENS} and "
                f"routed_rows <= {_COMPACT_MICRO_COALESCED_MAX_PAIRS}"
            )
    if type(config.materialized_fc1_cta_budget) is not int:
        raise TypeError("materialized_fc1_cta_budget must be an integer")
    if config.materialized_fc1_cta_budget not in (2, 3):
        raise ValueError("materialized_fc1_cta_budget must be two or three")
    if config.materialized_fc1_cta_budget == 3 and not (
        config.backend == "dynamic"
        and config.dynamic_tile_m == 16
        and config.csf_inline_scales
        and _compact_w4a8_query(query)
        and _csf_inline_eligible(query, config)
    ):
        raise ValueError(
            "three-CTA materialized FC1 requires native N64 M16 SiLU with inline CSF scales"
        )
    if config.dynamic_mma_warps is not None and not (
        type(config.dynamic_mma_warps) is int
        and config.dynamic_mma_warps == 4
        and config.backend == "dynamic"
        and config.dynamic_tile_m == 16
        and query.quant_mode == "nvfp4"
        and query.activation == "silu"
    ):
        raise ValueError(
            "explicit compute warps require four-warp NVFP4 SiLU M16 execution"
        )
    if any(
        type(value) is not bool
        for value in (
            config.nvfp4_share_input,
            config.nvfp4_materialize_intermediate,
            config.csf_inline_scales,
            config.csf_inline_phase2,
            config.compact_fuse_input_quantization,
            config.split_phase_pdl,
            config.packed_m32,
        )
    ):
        raise TypeError("Scale and NVFP4 lowering controls must be boolean")
    if config.packed_m32 and not _packed_m32_eligible(query, config):
        raise ValueError(
            "packed_m32 requires repacked non-N64 W4A8 MX grouped dynamic tile_m=32"
        )
    if config.split_phase_pdl and not _split_phase_pdl_eligible(query, config, _device):
        raise ValueError(
            "split_phase_pdl requires SM120+ prequantized triton-planned W4A8 MX "
            "split-materialized M128 or packed M32 execution"
        )
    if type(config.w4a8_p1_group_n) is not int:
        raise TypeError("w4a8_p1_group_n must be an integer")
    if config.w4a8_p1_group_n not in _W4A8_P1_VALID_GROUP_N:
        raise ValueError(f"w4a8_p1_group_n must be one of {_W4A8_P1_VALID_GROUP_N}")
    if type(config.w4a8_p2_group_n) is not int:
        raise TypeError("w4a8_p2_group_n must be an integer")
    if config.w4a8_p2_group_n not in _W4A8_P2_VALID_GROUP_N:
        raise ValueError(f"w4a8_p2_group_n must be one of {_W4A8_P2_VALID_GROUP_N}")
    if (
        config.w4a8_p1_group_n != 12 or config.w4a8_p2_group_n != 8
    ) and not _w4a8_l2_strip_group_eligible(query, config):
        raise ValueError(
            "w4a8_p1_group_n/w4a8_p2_group_n overrides require grouped W4A8 MX "
            "split-materialized M128 or packed M32 execution"
        )
    if (
        config.compact_fuse_input_quantization
        and not _compact_input_quantization_eligible(query, config)
    ):
        raise ValueError(
            "fused compact input quantization requires paired N128 BF16 native N64 SiLU execution"
        )
    if config.nvfp4_share_input and not (
        query.quant_mode == "nvfp4"
        and config.backend == "dynamic"
        and query.shared_input_scales
    ):
        raise ValueError(
            "shared NVFP4 input requires validated uniform input scales and dynamic execution"
        )
    if config.nvfp4_materialize_intermediate and not _nvfp4_materialization_eligible(
        query, config
    ):
        raise ValueError(
            "NVFP4 split materialization requires shared-input SiLU M128 or explicit staged Bolt ReLU2 prefill"
        )
    if type(config.nvfp4_decode_tc) is not bool:
        raise TypeError("nvfp4_decode_tc must be a boolean")
    if type(config.nvfp4_decode_tc_chunk_groups) is not int:
        raise TypeError("nvfp4_decode_tc_chunk_groups must be an integer")
    if config.nvfp4_decode_tc_chunk_groups not in (1, 2, 4):
        raise ValueError("nvfp4_decode_tc_chunk_groups must be 1, 2, or 4")
    if config.nvfp4_decode_tc_chunk_groups != 1 and not config.nvfp4_decode_tc:
        raise ValueError(
            "nvfp4_decode_tc_chunk_groups > 1 requires nvfp4_decode_tc=True"
        )
    if config.nvfp4_decode_tc_fc1_warps is not None:
        if type(config.nvfp4_decode_tc_fc1_warps) is not int:
            raise TypeError("nvfp4_decode_tc_fc1_warps must be an integer or null")
        if config.nvfp4_decode_tc_fc1_warps not in _NVFP4_DECODE_TC_FC1_WARPS:
            raise ValueError(
                f"nvfp4_decode_tc_fc1_warps must be one of {_NVFP4_DECODE_TC_FC1_WARPS}"
            )
        if not config.nvfp4_decode_tc:
            raise ValueError("nvfp4_decode_tc_fc1_warps requires nvfp4_decode_tc=True")
        if (
            query.hidden_size % 256 != 0
            or (query.hidden_size // 256) % config.nvfp4_decode_tc_fc1_warps != 0
        ):
            raise ValueError(
                f"nvfp4_decode_tc_fc1_warps={config.nvfp4_decode_tc_fc1_warps} "
                f"must divide hidden_size // 256 for hidden_size={query.hidden_size}"
            )
    if config.nvfp4_decode_tc and not (
        config.backend == "micro"
        and config.route_planner == "internal"
        and config.max_active_clusters is None
        and _nvfp4_decode_tc_query_supported(query, _device)
    ):
        raise ValueError(
            "nvfp4_decode_tc requires SM120+ NVFP4 micro execution with a supported activation"
        )
    if config.csf_inline_scales and not _csf_inline_eligible(query, config):
        raise ValueError(
            "Inline scales require prepared compressed planes and a compatible native FP4 kernel"
        )
    if config.csf_inline_phase2 and config.csf_inline_scales:
        raise ValueError(
            "csf_inline_phase2 cannot be combined with full csf_inline_scales"
        )
    if config.csf_inline_phase2 and not _csf_inline_phase2_eligible(query, config):
        raise ValueError(
            "Asymmetric Phase-2 inline CSF requires prepared compressed W4A8 MX "
            "planes and a compatible repacked dynamic kernel"
        )
    if (
        _compact_n64_w4a8_query(query)
        and config.backend == "dynamic"
        and (
            config.dynamic_tile_m not in {16, 64, 128}
            or config.dynamic_route_mode != "grouped"
        )
    ):
        raise ValueError(
            "compact N64 W4A8 dynamic execution requires grouped M16, M64, or M128 routing"
        )
    if (
        config.backend == "dynamic"
        and _compact_n64_external_route_plan_requires_m16(query)
        and config.dynamic_tile_m != 16
    ):
        raise ValueError(
            "compact N64 W4A8 external route planning on BF16 inputs requires dynamic_tile_m=16"
        )
    if config.backend not in {"micro", "dynamic", "w4a16"}:
        raise ValueError(f"unsupported MoE backend {config.backend!r}")
    if query.prequantized_input:
        compact_micro_ok = (
            config.backend == "micro"
            and _compact_w4a8_query(query)
            and not config.compact_fuse_input_quantization
        )
        dynamic_tiles = (
            {16, 64, 128} if _compact_n64_w4a8_query(query) else {32, 64, 128}
        )
        dynamic_ok = (
            config.backend == "dynamic"
            and query.quant_mode == "w4a8_mx"
            and config.dynamic_route_mode != "direct"
            and config.dynamic_tile_m in dynamic_tiles
        )
        if not (compact_micro_ok or dynamic_ok):
            raise ValueError(
                "prequantized MXFP8 MoE inputs require grouped dynamic W4A8 MX execution"
            )
    if config.w4a16_packed_schedule not in {"fused", "split"}:
        raise ValueError("W4A16 packed schedule must be 'fused' or 'split'")
    if config.w4a16_packed_schedule == "split" and not (
        config.backend == "w4a16"
        and config.w4a16_route_mode == "packed"
        and not config.csf_inline_scales
        and _split_packed_projections_supported(query)
    ):
        raise ValueError(
            "split packed projections require BF16 gated MXFP4 with separate route reduction"
        )
    if config.w4a16_direct_schedule not in {"fused", "split"}:
        raise ValueError("W4A16 direct schedule must be 'fused' or 'split'")
    if config.w4a16_direct_schedule == "split" and not (
        config.backend == "w4a16"
        and config.w4a16_route_mode == "direct"
        and query.w4a16_weight_layout == "modelopt"
    ):
        raise ValueError("split W4A16 execution requires native direct routing")
    if query.quant_mode == "w4a16":
        if config.backend != "w4a16":
            raise ValueError("W4A16 queries require the W4A16 backend")
        if config.w4a16_route_mode not in {"direct", "packed"}:
            raise ValueError("W4A16 route mode must be 'direct' or 'packed'")
        if config.w4a16_route_mode == "direct":
            from ._impl import _w4a16_direct_routing_supported

            if not _w4a16_direct_routing_supported(query):
                raise ValueError(
                    "W4A16 direct routing does not support this concrete query"
                )
    else:
        if config.backend == "w4a16":
            raise ValueError("the W4A16 backend requires quant_mode='w4a16'")
        if config.w4a16_route_mode is not None:
            raise ValueError("w4a16_route_mode is only valid for W4A16")
    if query.quant_mode in {"w6a8_mx", "w8a8_mx"} and config.backend != "dynamic":
        raise ValueError("MX byte-container queries require the dynamic backend")
    if config.route_planner not in {"internal", "triton"}:
        raise ValueError(f"unsupported MoE route planner {config.route_planner!r}")
    if config.route_planner == "triton" and config.backend != "dynamic":
        raise ValueError("the Triton route planner requires dynamic MoE")
    if config.route_planner == "triton" and config.dynamic_route_mode != "grouped":
        raise ValueError("the Triton route planner requires grouped dynamic routing")
    if config.route_planner == "triton":
        prequant_triton_ok = bool(
            query.prequantized_input
            and query.quant_mode == "w4a8_mx"
            and config.dynamic_tile_m
            in ({16, 64, 128} if _compact_n64_w4a8_query(query) else {32, 64, 128})
            and not query.deterministic_output
            and query.activation in {"silu", "situ", CLAMPED_RELU2}
            and 0 < query.routed_rows <= 131072
            and query.controls.get("dynamic_work_source", "materialized_queue")
            in {"materialized_queue", "persistent_grid"}
        )
        if not prequant_triton_ok:
            from ._impl import (
                _DYNAMIC_COMPACT_W4A8_EXTERNAL_ROUTE_PLAN_MAX_ROWS,
                _DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS,
            )

            if config.dynamic_tile_m != 16:
                raise ValueError("the Triton route planner requires dynamic_tile_m=16")
            if not (
                (
                    (
                        query.quant_mode == "nvfp4"
                        and 0
                        < query.routed_rows
                        <= _DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS
                    )
                    or (
                        _compact_w4a8_query(query)
                        and 0
                        < query.routed_rows
                        <= _DYNAMIC_COMPACT_W4A8_EXTERNAL_ROUTE_PLAN_MAX_ROWS
                        and query.controls.get(
                            "dynamic_work_source", "materialized_queue"
                        )
                        in {"materialized_queue", "persistent_grid"}
                    )
                )
                and not query.deterministic_output
                and query.activation == "silu"
            ):
                raise ValueError(
                    "the Triton route planner requires small nondeterministic NVFP4 or compact W4A8 SiLU workloads"
                )
    if config.max_active_clusters is not None and config.max_active_clusters <= 0:
        raise ValueError("max_active_clusters must be positive when set")
    if config.max_active_clusters is not None:
        if (
            config.route_planner == "triton"
            and _device is not None
            and config.max_active_clusters > _device.sm_count
        ):
            raise ValueError("NVFP4 grid exceeds the resident SM count")
        repacked_decode = (
            _repacked_w4a8_decode_query(query)
            and config.backend == "dynamic"
            and config.dynamic_tile_m in {16, 32}
        )
        if (
            config.route_planner != "triton"
            and not (
                _compact_w4a8_query(query) and config.backend in {"micro", "dynamic"}
            )
            and not repacked_decode
        ):
            raise ValueError(
                "max_active_clusters requires Triton routing, compact W4A8, "
                "or repacked W4A8 M16/M32 decode"
            )
        if (
            _compact_w4a8_query(query)
            and _device is not None
            and config.max_active_clusters > _device.sm_count
        ):
            raise ValueError(
                "max_active_clusters must not exceed the resident SM count"
            )
        if (
            repacked_decode
            and _device is not None
            and config.max_active_clusters > 2 * _device.sm_count
        ):
            raise ValueError(
                "max_active_clusters exceeds the two-CTA-per-SM resident grid"
            )
    if config.backend == "dynamic":
        if config.dynamic_tile_m not in {16, 32, 64, 128}:
            raise ValueError("dynamic_tile_m must be one of 16, 32, 64, 128")
        if (
            query.quant_mode == "w4a8_nvfp4"
            and is_gated_moe_activation(query.activation)
            and config.dynamic_tile_m in {16, 32}
            and query.hidden_size % 256 != 0
        ):
            # Gated small-tile (M16/M32) W4A8 dynamic kernels stage and scatter
            # FC2 weights in pairs of N128 tiles (256 output columns per step)
            # without a second-tile column guard.
            raise ValueError(
                "paired small-tile gated W4A8-NVFP4 dynamic execution requires "
                "hidden_size % 256 == 0"
            )
        if str(
            query.source_format
        ).lower() == "trellismx" and config.dynamic_tile_m not in {16, 32}:
            # The w4a8_trellis kernel rejects M64/M128 outside the
            # split-materialized phase kernels, which procedural NPK never takes; reject them here so
            # program discovery skips the candidate instead of failing the export.
            raise ValueError(
                "TrellisMX dynamic execution supports dynamic_tile_m 16 or 32 "
                "(procedural NPK has no split-materialized M64/M128 kernels)"
            )
        if (
            query.quant_mode == "w6a8_mx"
            or (
                query.quant_mode == "w8a8_mx"
                and not is_gated_moe_activation(query.activation)
            )
        ) and config.dynamic_tile_m != 128:
            # w6a8_mx and ungated w8a8_mx dynamic kernels build only the (128, 128)
            # MMA tile; a smaller declared tile could not be materialized.
            raise ValueError(
                "MX byte-container recipe requires the production M128 dynamic tile"
            )
        if config.dynamic_route_mode not in {"direct", "grouped"}:
            raise ValueError("dynamic_route_mode must be 'direct' or 'grouped'")
        if (
            str(query.source_format).lower() == "trellismx"
            and config.dynamic_route_mode != "grouped"
        ):
            # The dynamic kernel builds direct routing only for NVFP4 and
            # materialized W4A8, so a procedural-NPK candidate skips here
            # instead of failing the export.
            raise ValueError(
                "TrellisMX dynamic execution requires dynamic_route_mode "
                "'grouped' (procedural NPK has no direct-routing kernel)"
            )
        if config.dynamic_route_mode == "direct" and query.deterministic_output:
            raise ValueError(
                "dynamic direct routing does not support deterministic output"
            )
    elif config.dynamic_tile_m is not None:
        raise ValueError("dynamic_tile_m is only valid for dynamic MoE")
    elif config.dynamic_route_mode is not None:
        raise ValueError("dynamic_route_mode is only valid for dynamic MoE")


def _sm121_csf_default_config(
    query: MoeDecodeQuery, config: MoeDecodeConfig
) -> MoeDecodeConfig:
    """Choose SM121 inline-CSF scale and tile defaults from routing density.

    On GB10 (SM121, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X), expanding CSF scales
    into scratch DRAM before the MoE kernel pays a full scale-plane write and
    read once active scales spill L2, whereas inline CSF decoding eliminates
    the upfront expand_scales launch and DRAM round-trip while per-expert row
    reuse stays within the measured kernel efficiency band.
    """
    if config.backend == "w4a16":
        # Small-M packed NVFP4 W4A16 (m8 block): inline CSF stalls under
        # 1 CTA/SM on scale memory latency, whereas 2 CTAs/SM (3 stages) hides
        # that latency. Keep explicit occupancy=1 pins on expanded scales.
        if config.w4a16_small_m_occupancy == 2 and _sm121_csf_small_m_band(
            query, config
        ):
            return replace(config, csf_inline_scales=True)
        if not _csf_inline_eligible(query, config):
            return config
        if _w4a16_a4_prefill_active(query):
            # A4 prefill over W4A16 weights: inline CSF eliminates the upfront
            # scale-expansion launch and DRAM round-trip through 128 routed
            # rows/expert across both block_m=64 and block_m=128 regimes.
            # Hybrid plans (a4_prefill=None) keep M <= 32 on expanded scales so
            # W4A16 m8 decode at occ=1 is not forced onto inline scales.
            min_a4_tokens = 16 if query.a4_prefill is True else 33
            if (
                query.num_tokens >= min_a4_tokens
                and query.routed_rows <= 128 * query.num_experts
            ):
                return replace(config, csf_inline_scales=True)
            return config
        min_tokens = 16 if query.source_format == "fp4_e8m0_k32" else 33
        if (
            query.num_tokens >= min_tokens
            and query.routed_rows <= 32 * query.num_experts
        ):
            return replace(config, csf_inline_scales=True)
        return config

    if config.backend == "micro" and config.nvfp4_decode_tc:
        if not _csf_inline_eligible(query, config):
            return config
        # Wide-expert scale planes spill SM121 L2 even at low active token
        # counts; smaller experts keep expanded scales resident in L2.
        if query.intermediate_size >= 1024 and (
            query.hidden_size >= 7168
            or (query.hidden_size >= 6144 and query.num_tokens >= 8)
        ):
            return replace(config, csf_inline_scales=True)
        return config

    if config.backend == "dynamic":
        nvfp4 = _nvfp4_query(query)
        if (
            nvfp4
            and config.dynamic_tile_m == 16
            and config.dynamic_route_mode == "grouped"
            and query.output_layout == "token"
            and not query.deterministic_output
            and query.controls.get("dynamic_tile_mn") is None
            and 8 * query.num_experts <= query.routed_rows <= 32 * query.num_experts
        ):
            promoted = replace(
                config,
                dynamic_tile_m=32,
                dynamic_mma_warps=None,
                route_planner="internal",
                max_active_clusters=None,
            )
            if _csf_inline_eligible(query, promoted):
                config = promoted
        w4a8_inline_ok = query.quant_mode == "w4a8_mx" and (
            (
                not _compact_n64_w4a8_query(query)
                and not query.prequantized_input
                and config.dynamic_tile_m in {16, 32}
            )
            or config.dynamic_tile_m == 128
        )
        if (
            ((nvfp4 and config.dynamic_tile_m in {16, 32}) or w4a8_inline_ok)
            and _csf_inline_eligible(query, config)
            and query.num_tokens >= 8
            and config.dynamic_tile_m is not None
            and query.routed_rows <= config.dynamic_tile_m * query.num_experts
        ):
            return replace(config, csf_inline_scales=True)
    return config


_SM120_SMALL_EXPERT_EXPANDED_CSF_MAX_SCALE_BYTES = 48 * 1024 * 1024


def _w4a8_mx_expanded_scale_bytes(query: MoeDecodeQuery) -> int:
    """Return total expanded UE8M0 scale-plane bytes across all experts for W4A8-MX."""
    w1_rows = moe_activation_w1_rows(query.activation, query.intermediate_size)
    bytes_per_expert = w1_rows * ((query.hidden_size + 31) // 32) + (
        query.hidden_size * ((query.intermediate_size + 31) // 32)
    )
    return query.num_experts * bytes_per_expert


def _csf_default_config(query, config, device):
    """Choose conservative SM120/SM121 scale and tile defaults from routing density."""
    if (
        not query.csf_inline_scales
        or device is None
        or device.compute_capability not in {(12, 0), (12, 1)}
    ):
        return config
    from ._impl import _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS

    prefill_full_inline_suppressed = (
        device.compute_capability == (12, 0)
        and query.quant_mode == "w4a8_mx"
        and query.num_tokens >= _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
    )
    # On SM120 Blackwell GPUs (48 to 128 MiB L2 cache; 128 MiB on RTX PRO 6000
    # Blackwell), small expert tables (<= 128 experts) whose expanded UE8M0
    # scale planes fit within 48 MiB (e.g. 6 to 45 MiB for E=64/128 with
    # H<=5120, I<=768, versus 54 MiB for E=128, H=6144, I=768 which spills
    # out of the L2 working set) stay L2-resident across FC1/FC2 tiles. In
    # high-occupancy split-materialized prefill (dynamic_tile_m in {64, 128},
    # routed_rows > 32 * num_experts), avoiding repeated inline CSF bit-unpack
    # inside the MMA loop outweighs the per-call scale expansion cost.
    sm120_small_expert_expanded = (
        device.compute_capability == (12, 0)
        and query.quant_mode == "w4a8_mx"
        and query.num_experts <= 128
        and _w4a8_mx_expanded_scale_bytes(query)
        <= _SM120_SMALL_EXPERT_EXPANDED_CSF_MAX_SCALE_BYTES
        and config.backend == "dynamic"
        and config.dynamic_tile_m in {64, 128}
        and query.routed_rows > 32 * query.num_experts
    )
    if _compact_w4a8_query(query):
        result = replace(
            config,
            csf_inline_scales=bool(
                not prefill_full_inline_suppressed
                and not sm120_small_expert_expanded
                and _csf_inline_eligible(query, config)
                and (
                    config.backend == "micro"
                    or (
                        config.dynamic_tile_m is not None
                        and query.routed_rows
                        <= config.dynamic_tile_m * query.num_experts
                    )
                )
            ),
        )
        if (
            not result.csf_inline_scales
            and query.num_tokens >= _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
            and _csf_inline_phase2_eligible(query, result)
        ):
            result = replace(result, csf_inline_phase2=True)
        return result
    if device.compute_capability == (12, 1):
        result = _sm121_csf_default_config(query, config)
        p2_min_tokens = (
            24
            if query.activation == CLAMPED_RELU2
            else _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
        )
        if (
            not result.csf_inline_scales
            and query.quant_mode == "w4a8_mx"
            and query.num_tokens >= p2_min_tokens
            and _csf_inline_phase2_eligible(query, result)
        ):
            result = replace(result, csf_inline_phase2=True)
        return result
    if device.compute_capability != (12, 0):
        return config
    if config.backend == "micro" and config.nvfp4_decode_tc:
        # The SM120 nvfp4_decode_tc default band keeps expanded CSF scales.
        return config
    nvfp4 = _nvfp4_query(query)
    if (
        nvfp4
        and config.backend == "micro"
        and query.num_tokens >= 4
        and query.controls.get("dynamic_tile_mn") is None
    ):
        dynamic = replace(
            config,
            backend="dynamic",
            dynamic_tile_m=16,
            dynamic_route_mode="grouped",
            nvfp4_share_input=query.shared_input_scales,
        )
        if _csf_inline_eligible(query, dynamic):
            config = dynamic
    if (
        config.backend == "dynamic"
        and query.controls.get("dynamic_tile_mn") is None
        and _csf_inline_eligible(query, replace(config, dynamic_tile_m=16))
    ):
        rows, experts = query.routed_rows, query.num_experts
        if nvfp4:
            if 12 * experts <= rows < 48 * experts:
                config = replace(config, dynamic_tile_m=32, route_planner="internal")
            materialized = replace(config, dynamic_tile_m=128, route_planner="internal")
            if (
                rows >= 48 * experts
                and _nvfp4_materialization_eligible(query, materialized)
                and query.controls.get("dynamic_nvfp4_materialized") is not False
            ):
                config = materialized
        elif (
            query.quant_mode == "w4a8_mx"
            and config.dynamic_tile_m == 16
            and not _compact_n64_w4a8_query(query)
        ):
            if rows >= 16 * experts:
                planner = (
                    config.route_planner if query.prequantized_input else "internal"
                )
                config = replace(config, dynamic_tile_m=32, route_planner=planner)
    # Expansion amortizes repeated decoding at high expert occupancy; tiny
    # launches and compact N64 kernels retain expansion as their default.
    # A4 prefill over W4A16 weights uses inline CSF across prefill sizes up to
    # 128 routed rows/expert.
    a4_active = _w4a16_a4_prefill_active(query)
    min_tokens = 8 if query.quant_mode == "w4a8_mx" else 16
    max_rows_per_expert = (
        128
        if a4_active
        else (
            config.dynamic_tile_m
            if query.quant_mode == "w4a8_mx"
            and config.backend == "dynamic"
            and config.dynamic_tile_m is not None
            else (32 if query.quant_mode == "w4a8_mx" else 16)
        )
    )
    result = replace(
        config,
        csf_inline_scales=bool(
            not prefill_full_inline_suppressed
            and not sm120_small_expert_expanded
            and _csf_inline_eligible(query, config)
            and query.num_tokens >= min_tokens
            and query.routed_rows <= max_rows_per_expert * query.num_experts
            and (
                config.backend == "w4a16"
                or (
                    config.dynamic_tile_m is not None
                    and query.routed_rows <= config.dynamic_tile_m * query.num_experts
                )
            )
        ),
    )

    if (
        not result.csf_inline_scales
        and query.quant_mode == "w4a8_mx"
        and query.activation != CLAMPED_RELU2
        and query.num_tokens >= _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
        and _csf_inline_phase2_eligible(query, result)
    ):
        result = replace(result, csf_inline_phase2=True)
    return result


def _sm121_nvfp4_prefill_tile_m(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    device: DeviceIdentity | None,
) -> int | None:
    """Return SM121 dynamic tile M override for NVFP4 and W4A8-NVFP4 prefill.

    On GB10 (SM121, 48 SMs, 273 GB/s LPDDR5X):
    - Monolithic gated NVFP4 (with split-intermediate materialization disabled)
      amortizes FP4 weight reads with M128 once per-expert occupancy reaches
      >= 256 rows/expert (I >= 768) or >= 128 rows/expert for E <= 64 (I >= 1024).
    - Monolithic SiLU W4A8-NVFP4 benefits from M32 across moderate prefill
      occupancy (36..95 rows/expert, 256 <= I <= 640) to curb M-tile padding and
      register pressure, and from M128 at high occupancy (>= 256 rows/expert,
      I >= 384).
    """
    if (
        device is None
        or device.compute_capability != (12, 1)
        or config.backend != "dynamic"
        or config.dynamic_route_mode != "grouped"
        or query.output_layout != "token"
        or query.apply_router_weight_on_input
        or query.split_fc1_scales
        or query.prequantized_input
        or query.controls.get("dynamic_tile_mn") is not None
        or query.intermediate_size % 128 != 0
    ):
        return None
    rows = query.routed_rows
    experts = query.num_experts
    n = query.intermediate_size
    if query.quant_mode == "nvfp4" and is_gated_moe_activation(query.activation):
        if config.dynamic_tile_m == 64 and (
            (n >= 768 and rows >= 256 * experts)
            or (n >= 1024 and experts <= 64 and rows >= 128 * experts)
        ):
            return 128
        return None
    if query.quant_mode == "w4a8_nvfp4" and query.activation == "silu":
        if config.dynamic_tile_m == 64:
            if n >= 384 and rows >= 256 * experts:
                return 128
            if (
                query.hidden_size % 256 == 0
                and 256 <= n <= 640
                and 36 * experts <= rows < 96 * experts
            ):
                return 32
    return None


def _sm121_w4a8_mx_default_config(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    device: DeviceIdentity | None,
) -> MoeDecodeConfig:
    """Promote eligible SM121 W4A8-MX plans to split-materialized M128.

    On GB10 (SM121, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X), the three-stage
    split-materialized W4A8-MX M128 kernels dynamically narrow active-row
    execution across 16..128 rows while streaming repacked weights once per
    expert tile. CSF-weighted gated (``silu``/``situ``) plans join the M128
    prefill promotion at ``num_tokens >= 1024`` while preserving prior CSF
    defaults below 1024 tokens and for ``clamped_relu2``:

    - Non-compact gated W4A8-MX BF16 decode (``1 <= num_tokens <= 4``,
      ``intermediate_size >= 256``, ``hidden_size >= 1024``,
      ``intermediate_size % 128 != 64``): promotes non-compact ``micro`` and
      monolithic ``dynamic`` M16/M32 decode to grouped ``dynamic`` M128 while
      leaving ``intermediate_size == 128`` on ``micro`` and compact-N64
      (``intermediate_size % 128 == 64``) on compact ``micro``.
    - Non-compact gated W4A8-MX prefill (``num_tokens >= 128``,
      ``routed_rows >= 12 * num_experts``, ``intermediate_size >= 128``,
      ``hidden_size >= 1024``, ``intermediate_size % 128 != 64``): promotes
      grouped ``dynamic`` M16/M32 to M128 across BF16 and pre-quantized MXFP8
      inputs (capping ``num_experts == 256, intermediate_size == 1024, silu``
      to ``num_tokens <= 2048`` to preserve M32 above the measured band).
    - Compact-N64 gated W4A8-MX prefill (``intermediate_size % 128 == 64``,
      ``num_tokens > 128``, ``routed_rows >= 8 * num_experts``,
      ``hidden_size >= 1024``): promotes grouped ``dynamic`` M16/M64 to M128
      across BF16 and pre-quantized MXFP8 inputs.
    - Ungated ``clamped_relu2`` W4A8-MX prefill (``num_tokens >= 128``,
      ``routed_rows > 16 * num_experts``, ``hidden_size >= 768``,
      ``intermediate_size >= 128``): promotes grouped ``dynamic`` M32/M64 to
      M128 across BF16 and pre-quantized MXFP8 inputs while leaving
      ``routed_rows <= 16 * num_experts`` (for example, ``M <= 512`` at
      ``E=512, top_k=10``) on ``micro`` or ``dynamic`` M16/M32.
    """
    is_clamped_relu2 = query.activation == CLAMPED_RELU2
    min_hidden_size = 768 if is_clamped_relu2 else 1024
    if (
        device is None
        or device.compute_capability != (12, 1)
        or query.quant_mode != "w4a8_mx"
        or query.source_format != "fp4_e8m0_k32"
        or (query.csf_inline_scales and query.num_tokens < 1024)
        or query.activation not in {"silu", "situ", CLAMPED_RELU2}
        or query.io_dtype != "bfloat16"
        or query.output_layout != "token"
        or query.apply_router_weight_on_input
        or query.split_fc1_scales
        or query.collect_activation_amax
        or query.hidden_size % 256 != 0
        or query.hidden_size < min_hidden_size
        or query.intermediate_size % 32 != 0
        or query.intermediate_size < 128
        or query.controls.get("dynamic_tile_mn") is not None
        or query.controls.get("dynamic_work_source") == "ready_queue"
        or query.controls.get("dynamic_w4a8_materialized") is False
        or query.controls.get("dynamic_w4a8_repacked") is False
        or query.controls.get("dynamic_w4a8_share_input") is False
    ):
        return config

    is_compact_n64 = query.intermediate_size % 128 == 64
    if is_clamped_relu2:
        promote = bool(
            config.backend == "dynamic"
            and config.dynamic_tile_m in {32, 64}
            and query.num_tokens >= 128
            and query.routed_rows > 16 * query.num_experts
        )
    elif is_compact_n64:
        promote = bool(
            config.backend == "dynamic"
            and not _compact_n64_external_route_plan_requires_m16(query)
            and config.dynamic_tile_m in {16, 64}
            and query.num_tokens > 128
            and query.routed_rows >= 8 * query.num_experts
            and not _compact_n64_external_route_plan_requires_m16(query)
        )
    else:
        non_compact_decode = bool(
            1 <= query.num_tokens <= 4
            and query.intermediate_size >= 256
            and not query.prequantized_input
            and (
                config.backend == "micro"
                or (config.backend == "dynamic" and config.dynamic_tile_m in {16, 32})
            )
        )
        dsv4_tp2_large_prefill = (
            query.activation == "silu"
            and query.num_experts == 256
            and query.intermediate_size == 1024
            and query.num_tokens > 2048
        )
        non_compact_prefill = bool(
            config.backend == "dynamic"
            and config.dynamic_tile_m in {16, 32}
            and query.num_tokens >= 128
            and query.routed_rows >= 12 * query.num_experts
            and not dsv4_tp2_large_prefill
        )
        promote = non_compact_decode or non_compact_prefill

    if not promote:
        return config

    return replace(
        config,
        backend="dynamic",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
    )


def _sm121_clamped_relu2_default_config(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    device: DeviceIdentity | None,
) -> MoeDecodeConfig:
    """Route wide SM121 W4A8-MX clamped_relu2 decode from tiny_decode to grouped M16.

    On GB10 (SM121, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X), ``tiny_decode``
    (``backend="micro"``) evaluates each ``(token, top_k)`` route independently
    and round-trips FP32 intermediates through global memory, while grouped
    monolithic ``dynamic`` M16 deduplicates expert weight reads across tokens
    and keeps intermediates on-chip. For wide BF16 ``clamped_relu2`` shards
    (``hidden_size >= 768``), grouped ``dynamic`` M16 beats ``tiny_decode``
    across diffuse, skewed, and correlated routing starting at:

    - ``num_tokens >= 3`` for ``intermediate_size >= 3072`` (e.g. TP1 ``I=4096``),
    - ``num_tokens >= 6`` for ``intermediate_size >= 2048`` (e.g. TP2 ``I=2048``).

    Narrower shards (``intermediate_size < 2048``, e.g. TP4 ``I=1024``) and
    smaller token counts retain ``micro``. ``micro`` remains reachable in
    ``TUNING.choices`` and through explicit ``MoeDecodeConfig`` overrides, and
    non-SM121 devices are unchanged.
    """
    if (
        device is None
        or device.compute_capability != (12, 1)
        or config.backend != "micro"
        or query.quant_mode != "w4a8_mx"
        or query.source_format != "fp4_e8m0_k32"
        or query.csf_inline_scales
        or query.activation != CLAMPED_RELU2
        or query.io_dtype != "bfloat16"
        or query.output_layout != "token"
        or query.apply_router_weight_on_input
        or query.split_fc1_scales
        or query.prequantized_input
        or query.collect_activation_amax
        or query.hidden_size < 768
        or query.hidden_size % 256 != 0
        or query.intermediate_size % 128 != 0
        or query.controls.get("dynamic_tile_mn") is not None
        or query.controls.get("dynamic_work_source") == "ready_queue"
    ):
        return config
    promote = (query.intermediate_size >= 3072 and query.num_tokens >= 3) or (
        query.intermediate_size >= 2048 and query.num_tokens >= 6
    )
    if not promote:
        return config
    return replace(
        config,
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
    )


def _sm121_w4a8_mx_packed_m32_default_config(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    device: DeviceIdentity | None,
) -> MoeDecodeConfig:
    """Promote eligible SM121 non-CSF W4A8-MX mid-batch defaults to packed M32.

    On GB10 (SM121, 48 SMs, 24 MiB L2, 273 GB/s LPDDR5X), monolithic grouped
    ``dynamic`` M16 scatters and quantizes hidden-width inputs per padded
    expert tile and splits experts above 16 rows across multiple weight passes,
    while monolithic M32 runs the uncompacted split-materialized path. In the
    mid-batch regime (``routed_rows <= 16 * num_experts``) below the M128
    prefill band, compact ``packed_m32`` (``dynamic_tile_m=32``,
    ``packed_m32=True``, ``split_phase_pdl=False``) shares dense input
    quantization across routes and reduces expert-weight streaming and scratch
    memory:

    - Monolithic grouped M32 plans (including prequantized MXFP8 inputs and
      BF16 M32 bands) promote to ``packed_m32=True`` with identical scratch.
    - Monolithic grouped M16 plans promote to ``packed_m32=True`` when
      ``hidden_size >= 2 * intermediate_size`` (input-dominated geometry across
      mid-batch token counts) or when ``hidden_size >= intermediate_size`` and
      ``routed_rows >= 8 * num_experts`` (dense mid-batch band).

    Narrow-hidden latent geometries (``hidden_size < intermediate_size`` on
    BF16 M16), CSF inline-scale plans, compact-N64 shards, large-batch M32
    plans above ``16 * num_experts``, ``micro`` and M64/M128 defaults,
    non-SM121 devices, and ``TUNING.choices`` are unchanged.
    """
    if (
        device is None
        or device.compute_capability != (12, 1)
        or config.backend != "dynamic"
        or config.dynamic_route_mode != "grouped"
        or config.dynamic_tile_m not in {16, 32}
        or config.packed_m32
        or query.quant_mode != "w4a8_mx"
        or query.source_format != "fp4_e8m0_k32"
        or query.csf_inline_scales
        or query.activation not in {"silu", "situ", CLAMPED_RELU2}
        or query.io_dtype != "bfloat16"
        or query.output_layout != "token"
        or query.apply_router_weight_on_input
        or query.split_fc1_scales
        or query.collect_activation_amax
        or query.routed_rows > 16 * query.num_experts
        or query.controls.get("dynamic_tile_mn") is not None
        or query.controls.get("dynamic_work_source") == "ready_queue"
        or query.controls.get("dynamic_w4a8_materialized") is False
        or query.controls.get("dynamic_w4a8_repacked") is False
        or query.controls.get("dynamic_w4a8_share_input") is False
    ):
        return config
    promote = (
        config.dynamic_tile_m == 32
        or query.hidden_size >= 2 * query.intermediate_size
        or (
            query.hidden_size >= query.intermediate_size
            and query.routed_rows >= 8 * query.num_experts
        )
    )
    if not promote:
        return config
    candidate = replace(
        config,
        max_active_clusters=None,
        dynamic_tile_m=32,
        dynamic_route_mode="grouped",
        packed_m32=True,
    )
    if not _packed_m32_eligible(query, candidate):
        return config
    return candidate


def _default_config(
    query: MoeDecodeQuery, device: DeviceIdentity | None
) -> MoeDecodeConfig:
    from ._impl import (
        _W4A8_PACKED_M32_MAX_TOKENS,
        _W4A8_PACKED_M32_MIN_TOKENS,
        _heuristic_moe_decode_config,
    )

    if query.quant_mode == "multi":
        non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
        if len(non_a16) != 1:
            raise ValueError(
                "multi-recipe MoE requires an explicit default recipe route"
            )
        query = replace(query, quant_mode=non_a16[0])
    config = _heuristic_moe_decode_config(query, device)
    if config.backend == "w4a16":
        pinned_occ = _w4a16_small_m_occupancy_pinned(query)
        if pinned_occ is not None:
            if pinned_occ == 1 or _w4a16_small_m_occupancy_eligible(query, config):
                config = replace(config, w4a16_small_m_occupancy=pinned_occ)
        elif (
            device is not None
            and device.compute_capability == (12, 1)
            and _w4a16_small_m_occupancy_eligible(query, config)
        ):
            if _sm121_w4a16_t256_m8_band(query, config):
                config = replace(
                    config,
                    w4a16_route_mode="packed",
                    w4a16_tile_config=(128, 128, 64, 256),
                    w4a16_block_size_m=8,
                    w4a16_pipeline_stages=3,
                    w4a16_small_m_occupancy=2,
                )
            elif (
                trellis_tile := _sm121_trellis_t256_m8_tile(query, config)
            ) is not None:
                config = replace(
                    config,
                    w4a16_route_mode="packed",
                    w4a16_tile_config=trellis_tile,
                    w4a16_block_size_m=8,
                    w4a16_pipeline_stages=3,
                    w4a16_small_m_occupancy=2,
                )
            else:
                sm121_csf_occ2 = _sm121_csf_small_m_band(query, config)
                sm121_narrow_occ2 = (
                    query.source_format == "modelopt_nvfp4"
                    and query.intermediate_size <= 512
                    and query.num_tokens <= 2
                )
                if sm121_csf_occ2 or sm121_narrow_occ2:
                    config = replace(config, w4a16_small_m_occupancy=2)
        if (
            device is not None
            and device.compute_capability == (12, 1)
            and (m64_tile := _sm121_trellis_t256_m64_prefill_tile(query, config))
            is not None
        ):
            config = replace(
                config,
                w4a16_route_mode="packed",
                w4a16_tile_config=m64_tile,
                w4a16_block_size_m=64,
                w4a16_pipeline_stages=3,
            )
    config = replace(
        config,
        nvfp4_share_input=bool(
            _nvfp4_query(query)
            and config.backend == "dynamic"
            and query.shared_input_scales
        ),
    )
    sm121_tile_m = _sm121_nvfp4_prefill_tile_m(query, config, device)
    if sm121_tile_m is not None:
        config = replace(config, dynamic_tile_m=sm121_tile_m)
    config = _sm121_w4a8_mx_default_config(query, config, device)
    config = _sm121_clamped_relu2_default_config(query, config, device)
    config = _sm121_w4a8_mx_packed_m32_default_config(query, config, device)
    # Keep the [256, 2048] packed_m32 and split_phase_pdl defaults scoped to
    # SM120 (12, 0); SM121 (GB10) mid-batch packed_m32 promotion is handled by
    # _sm121_w4a8_mx_packed_m32_default_config while preserving CSF inline and
    # large-batch (> 16 * num_experts) monolithic M32 defaults.
    sm120_device = device is not None and device.compute_capability == (12, 0)
    # Pre-check packed_m32 before _csf_default_config (so _csf_inline_eligible
    # sees the situ arm) and re-check after (for M16 -> M32 promotion).
    if (
        sm120_device
        and _W4A8_PACKED_M32_MIN_TOKENS
        <= query.num_tokens
        <= _W4A8_PACKED_M32_MAX_TOKENS
        and _packed_m32_eligible(query, replace(config, packed_m32=True))
    ):
        config = replace(config, packed_m32=True)
    config = _csf_default_config(query, config, device)
    if (
        sm120_device
        and _W4A8_PACKED_M32_MIN_TOKENS
        <= query.num_tokens
        <= _W4A8_PACKED_M32_MAX_TOKENS
        and _packed_m32_eligible(query, replace(config, packed_m32=True))
    ):
        config = replace(config, packed_m32=True)
    # Enable split_phase_pdl by default only for packed_m32 on SM120.
    # M128 split-materialized prefill keeps split_phase_pdl=False by default
    # because Phase-1/Phase-2 PDL overlap regresses M128 prefill (~1.5% at M=3072
    # on SM120), while explicit overrides and audit autotuning remain eligible.
    if (
        sm120_device
        and config.packed_m32
        and _split_phase_pdl_eligible(
            query, replace(config, split_phase_pdl=True), device
        )
    ):
        config = replace(config, split_phase_pdl=True)
    # On SM121 (GB10, 273 GB/s LPDDR5X), split-intermediate materialization adds
    # a full FP4 DRAM round-trip that regresses NVFP4 M128 by 2.0x-2.7x; default
    # to monolithic execution unless explicitly forced via controls while keeping
    # materialized execution reachable in TUNING.choices.
    sm121_unmaterialized = (
        device is not None
        and device.compute_capability == (12, 1)
        and query.controls.get("dynamic_nvfp4_materialized") is not True
    )
    config = replace(
        config,
        nvfp4_materialize_intermediate=bool(
            query.output_layout != "routes"
            and not query.split_fc1_scales
            and _nvfp4_materialization_eligible(query, config)
            and query.controls.get("dynamic_nvfp4_materialized") is not False
            and not sm121_unmaterialized
        ),
    )
    if (
        device is not None
        and device.compute_capability == (12, 1)
        and device.sm_count > 0
        and config.backend == "dynamic"
        and config.dynamic_tile_m in {16, 32}
        and not config.packed_m32
        and config.max_active_clusters is None
        and _repacked_w4a8_decode_query(query)
        and query.controls.get("dynamic_w4a8_repacked") is not False
        and query.num_experts == 256
        and query.hidden_size == 6144
        and query.intermediate_size == 1024
        and 24 <= query.routed_rows <= 48
    ):
        # Repacked M16/M32 decode on SM121 saturates memory bandwidth at half
        # the active SM count (24 resident CTAs on 48-SM GB10). Express this as
        # the no-tune default so autotune and explicit configs govern the grid.
        config = replace(config, max_active_clusters=(device.sm_count + 1) // 2)
    return config


def _materialize_tuning(query, device, choice):
    """Apply the same concrete route eligibility used by production resolution."""
    from ._impl import (
        _dynamic_direct_routing_selected,
        _dynamic_kernel_intermediate_size,
        _policy_micro_supported,
    )

    config = MoeDecodeConfig.from_config(choice)
    validate_moe_decode_config(query, config, device)
    if (
        min(
            query.num_experts,
            query.hidden_size,
            query.intermediate_size,
            query.top_k,
            query.num_tokens,
        )
        <= 0
        or query.top_k > query.num_experts
        or query.routed_rows != query.num_tokens * query.top_k
    ):
        raise ValueError("MoE tuning requires consistent concrete routing geometry")
    effective_query = query
    if query.quant_mode == "multi":
        if config.backend == "w4a16":
            effective_query = replace(query, quant_mode="w4a16")
        else:
            non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
            if len(non_a16) != 1:
                raise ValueError(
                    "non-W4A16 multi-recipe MoE requires an explicit recipe route"
                )
            effective_query = replace(query, quant_mode=non_a16[0])
    if (
        config.backend == "micro"
        and effective_query.quant_mode == "w4a8_mx"
        and query.intermediate_size % 128 == 64
        and query.activation == "silu"
        and query.io_dtype != "bfloat16"
    ):
        raise ValueError("compact W4A8 micro requires BF16 activations")
    if (
        config.backend == "micro"
        and not (
            config.nvfp4_decode_tc
            and _nvfp4_decode_tc_query_supported(effective_query, device)
        )
        and not _policy_micro_supported(effective_query)
    ):
        raise ValueError("micro MoE does not support this concrete query")
    if config.backend == "dynamic":
        if (
            effective_query.quant_mode == "w6a8_mx"
            or (
                effective_query.quant_mode == "w8a8_mx"
                and not is_gated_moe_activation(query.activation)
            )
        ) and config.dynamic_tile_m != 128:
            raise ValueError(
                "MX byte-container recipe requires the production M128 dynamic tile"
            )
        try:
            _dynamic_direct_routing_selected(
                route_mode=config.dynamic_route_mode,
                quant_mode=effective_query.quant_mode,
                activation=query.activation,
                routed_rows=query.routed_rows,
                num_experts=query.num_experts,
                n=_dynamic_kernel_intermediate_size(
                    query.intermediate_size, effective_query.quant_mode
                ),
                deterministic_output=bool(query.deterministic_output),
                planned_tile_m=config.dynamic_tile_m,
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
    return config


def _launch_parameter_space(query, device):
    if device is None or device.sm_count <= 0:
        raise ValueError("MoE launch tuning requires the device SM count")
    if query.source_format in {"nrv1", "nrv2"}:
        if query.quant_mode != "w4a16":
            return {"max_active_clusters": (None,)}
        from itertools import product
        from b12x.moe._shared.kernels.w4a16.kernel.config import _nrv2_tile_supported

        scale_fmt = query.w4a16_scale_format or (
            "nrv1_g128" if query.source_format == "nrv1" else "nrv2_g128"
        )
        nrv2_tiles = tuple(
            tile
            for tile in _W4A16_MOE_TILES
            if _nrv2_tile_supported(tile[0], tile[1], scale_fmt)
            and (query.num_tokens > 8 or tile[0] >= 128)
        )
        tiles = tuple(
            a + b
            for a, b in product(nrv2_tiles, repeat=2)
            if a[0] * a[1] == b[0] * b[1]
        )
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else (8,)
            if query.num_tokens <= 8
            else (8, 16)
            if query.num_tokens <= 16
            else (8, 16, 32, 48, 64)
        )
        return {
            "max_active_clusters": (None,),
            "w4a16_tile_config": (None, *tiles),
            "w4a16_block_size_m": (None, *blocks),
            "w4a16_pipeline_stages": (None, 2, 3, 4, 5),
        }
    if query.source_format in BLOCK_CODECS:
        from itertools import product

        tiles = tuple(
            a + b
            for a, b in product(_W4A16_MOE_TILES, repeat=2)
            if a[0] * a[1] == b[0] * b[1]
        )
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else (8, 16, 32, 48, 64)
        )
        return {
            "max_active_clusters": (None,),
            "w4a16_tile_config": (None, *tiles),
            "w4a16_block_size_m": (None, *blocks),
            "w4a16_pipeline_stages": (None, 2, 3, 4, 5),
        }
    if _compact_w4a8_query(query):
        # FC1 and FC2 expose different task counts. Retain the full SM ladder
        # for both, plus half/three-quarter grids and the original uncapped path.
        sms = device.sm_count
        ladder = sorted(
            {1 << exponent for exponent in range(sms.bit_length())}
            | {
                max(1, sms // 4),
                max(1, sms // 2),
                max(1, 3 * sms // 4),
                max(1, 7 * sms // 8),
                sms,
            }
        )
        return ParameterSpace.create(
            tuple(
                replace(knob, when=FrozenMapping())
                if knob.name == "max_active_clusters"
                else knob
                for knob in TUNING.knobs
            ),
            values={
                "max_active_clusters": (None, *ladder),
                "micro_fc1_tile_n": (128, 64),
                "micro_fc1_max_copy_groups": (2, 1),
                "compact_fuse_input_quantization": (False, True)
                if _compact_input_quantization_eligible(
                    query, MoeDecodeConfig("micro", "internal", None)
                )
                else (False,),
                "micro_fc1_pipeline_stages": (2, 1),
                "micro_fc1_coalesced": (None, False, True)
                if (
                    query.num_tokens <= _COMPACT_MICRO_COALESCED_MAX_TOKENS
                    and query.routed_rows <= _COMPACT_MICRO_COALESCED_MAX_PAIRS
                )
                else (None, False),
            },
        )
    if _repacked_w4a8_decode_query(query):
        # M16/M32 repacked kernels permit two resident CTAs per SM. The knob
        # counts physical CTAs after that occupancy expansion, not logical SMs.
        # Keep the uncapped choice and race smaller grids without recompiling.
        limit = 2 * device.sm_count
        ladder = sorted(
            {1 << exponent for exponent in range(limit.bit_length())}
            | {
                max(1, (device.sm_count + 1) // 2),
                device.sm_count,
                max(1, 3 * limit // 4),
                max(1, 7 * limit // 8),
                limit,
            }
        )
        return ParameterSpace.create(
            tuple(
                replace(knob, when=FrozenMapping({"backend": "dynamic"}))
                if knob.name == "max_active_clusters"
                else knob
                for knob in TUNING.knobs
            ),
            values={"max_active_clusters": (None, *ladder)},
        )
    from ._impl import (
        _LEVEL_TILE_N,
        _dynamic_kernel_intermediate_size,
        _dynamic_task_geometry,
    )

    # The Triton planner is legal only for grouped NVFP4 dynamic routing at tile
    # M16. Its grid is clamped to the resident SMs, and a cluster beyond the
    # planned task queue takes no task and only joins the resident-grid barrier.
    tasks = _dynamic_task_geometry(
        query.num_experts,
        _dynamic_kernel_intermediate_size(query.intermediate_size, "nvfp4"),
        query.routed_rows,
        tile_m=16,
        tile_n=_LEVEL_TILE_N,
    )[2]
    clamp = min(device.sm_count, tasks)
    # Race partial resident grids without compiling another kernel.
    ladder = sorted(
        {1 << exponent for exponent in range(clamp.bit_length())}
        | {
            clamp,
            min(clamp, max(1, device.sm_count // 2)),
            min(clamp, max(1, 3 * device.sm_count // 4)),
            min(clamp, max(1, 7 * device.sm_count // 8)),
        }
    )
    return {"max_active_clusters": (None, *ladder)}


def _tuning_parameters(query, device):
    launch_query = query
    if query.quant_mode == "multi":
        non_a16 = tuple(mode for mode in query.quant_modes if mode != "w4a16")
        if len(non_a16) != 1:
            raise ValueError("multi-recipe MoE requires one non-W4A16 recipe")
        launch_query = replace(query, quant_mode=non_a16[0])
    space = _launch_parameter_space(launch_query, device)
    if not isinstance(space, ParameterSpace):
        space = ParameterSpace.create(TUNING.knobs, values=space)
    w4a16_values = {}
    is_uniform_trellis = _uniform_trellis_w4a16_tunable(query)
    is_mixed_trellis = _mixed_trellis_w4a16_tunable(query)
    if (
        query.source_format == "nrv2"
        and query.quant_mode == "multi"
        and "w4a16" in query.quant_modes
    ):
        from itertools import product
        from b12x.moe._shared.kernels.w4a16.kernel.config import _nrv2_tile_supported

        scale_fmt = query.w4a16_scale_format or "nrv2_g128"
        nrv2_tiles = tuple(
            tile
            for tile in _W4A16_MOE_TILES
            if _nrv2_tile_supported(tile[0], tile[1], scale_fmt)
            and (query.num_tokens > 8 or tile[0] >= 128)
        )
        tiles = tuple(
            a + b
            for a, b in product(nrv2_tiles, repeat=2)
            if a[0] * a[1] == b[0] * b[1]
        )
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else (8,)
            if query.num_tokens <= 8
            else (8, 16)
            if query.num_tokens <= 16
            else (8, 16, 32, 48, 64)
        )
        w4a16_values = {
            "w4a16_tile_config": (None, *tiles),
            "w4a16_block_size_m": (None, *blocks),
            "w4a16_pipeline_stages": (None, 2, 3, 4, 5),
        }
    elif is_uniform_trellis or (
        query.source_format in ("modelopt_nvfp4", "fp4_e8m0_k32")
        and (query.quant_mode == "w4a16" or "w4a16" in query.quant_modes)
    ):
        from itertools import product

        tiles = tuple(
            a + b
            for a, b in product(_W4A16_MOE_TILES, repeat=2)
            if a[0] * a[1] == b[0] * b[1]
        )
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else (8, 16, 32, 48, 64)
        )
        w4a16_values = {
            "w4a16_tile_config": (None, *tiles),
            "w4a16_block_size_m": (None, *blocks),
            "w4a16_pipeline_stages": (None, 2, 3, 4, 5),
        }
    elif is_mixed_trellis:
        from itertools import product

        fc1_mixed_tiles = tuple(t for t in _W4A16_MOE_TILES if t[0] >= 128)
        tiles = tuple(
            a + b
            for a, b in product(fc1_mixed_tiles, _W4A16_MOE_TILES)
            if a[0] * a[1] == b[0] * b[1]
        )
        max_mixed_bsm = mixed_trellis_max_route_block_size(
            _resolved_mixed_trellis_tier_bits(query)
        )
        blocks = (
            (query.w4a16_block_size_m,)
            if query.w4a16_block_size_m is not None
            else tuple(b for b in (8, 16, 32, 48) if b <= max_mixed_bsm)
        )
        w4a16_values = {
            "w4a16_tile_config": (None, *tiles),
            "w4a16_block_size_m": (None, *blocks),
            "w4a16_pipeline_stages": (None, 2, 3, 4, 5),
        }
    if (
        query.source_format == "fp4_e8m0_k32"
        and query.io_dtype == "bfloat16"
        and query.hidden_size >= 1024
        and query.num_tokens <= 8
        and w4a16_values
    ):
        w4a16_values["w4a16_fc1_pipeline_stages"] = (None, 2, 3, 4, 5)
    if _split_packed_projections_supported(query):
        w4a16_values["w4a16_packed_schedule"] = ("fused", "split")
    heuristic_occ_eligible = _w4a16_small_m_occupancy_eligible(query)
    pinned_occ = None
    if heuristic_occ_eligible or (
        is_uniform_trellis and query.w4a16_block_size_m in (None, 8)
    ):
        pinned_occ = _w4a16_small_m_occupancy_pinned(query)
        if heuristic_occ_eligible:
            w4a16_values["w4a16_small_m_occupancy"] = (
                (pinned_occ,) if pinned_occ is not None else (1, 2)
            )
        else:
            # Heuristic route block is M>=16 so default_config uses occ=1,
            # while explicit M8 audit candidates may still explore occ=2.
            w4a16_values["w4a16_small_m_occupancy"] = (
                (1,) if pinned_occ == 1 else (1, 2)
            )
    # Compact W4A8 backend, tile, and inline-scale choices are measured, not
    # pruned. The per-row micro kernel, the M16 dynamic kernel, and inline
    # scales each win in a band that depends on the device and routing density;
    # a token-count guess here hid the winning inline choice on GB10 between 8
    # and 2048 tokens.
    #
    # The compact micro kernel has no token ceiling; the SM120/SM121 token cap
    # is a no-tune heuristic in `_w4a8_mx_micro_preferred`, not a capability bound.
    # Other micro families keep their own capability checks.
    from ._impl import _policy_micro_supported

    micro_supported = _policy_micro_supported(launch_query)
    nvfp4_tc_supported = _nvfp4_decode_tc_query_supported(launch_query, device)
    # Direct compact FC2 launches on grid.z = tokens * ceil(hidden / 128). With
    # no cluster cap that exceeds CUDA's 65535 limit on long launches, so the
    # uncapped assignment is a resource violation, not a slow choice. A cluster
    # cap grid-strides the launch, so capped micro stays legal at any length.
    micro_z_factor = -(-launch_query.hidden_size // 128)
    compact_micro = _compact_w4a8_query(launch_query)

    def micro_grid_fits(p):
        if p["backend"] != "micro" or not compact_micro:
            return True
        if p["max_active_clusters"] is not None:
            return True
        return launch_query.num_tokens * micro_z_factor <= 65535

    def compact_packed_search(choice):
        if (
            not _split_packed_projections_supported(query)
            or choice["w4a16_route_mode"] != "packed"
        ):
            return True
        # In small top-k calls each token contributes at most one route to
        # each selected expert. Wider padded blocks can still be audited.
        block = choice["w4a16_block_size_m"]
        if query.num_tokens <= 16 and block is not None and block > 16:
            return False
        # Vary the shared pipeline depth and the FC1-only override on separate
        # axes. Audit effort retains their full Cartesian product.
        from b12x.moe._shared.kernels.w4a16.kernel.config import _STAGES

        first = choice["w4a16_fc1_pipeline_stages"]
        if first is not None:
            return (
                choice["w4a16_pipeline_stages"] == _STAGES
                and first != _STAGES
                and choice["w4a16_packed_schedule"] == "fused"
            )
        if choice["w4a16_packed_schedule"] == "split":
            if query.source_format in {"nrv1", "nrv2"}:
                return query.num_tokens <= 64
            # Ordered launches primarily reduce grid rendezvous cost when the
            # intermediate activation fits in one vectorized CTA wave.
            elements = query.routed_rows * query.intermediate_size
            return elements <= device.sm_count * 128 * 8
        return True

    grid_knob = next(knob for knob in space.knobs if knob.name == "max_active_clusters")
    top_cap = max((value for value in grid_knob.values if value is not None), default=0)
    extra_values = dict(w4a16_values)
    from ._impl import _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS

    if not query.csf_inline_scales:
        extra_values["csf_inline_phase2"] = (False,)
    if _compact_n64_external_route_plan_requires_m16(launch_query):
        extra_values["dynamic_tile_m"] = (16,)

    probe_m32_any = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=32,
        dynamic_route_mode="grouped",
        packed_m32=True,
    )
    packed_m32_query_ok = _packed_m32_eligible(launch_query, probe_m32_any)
    if not packed_m32_query_ok:
        extra_values["packed_m32"] = (False,)
    probe_pdl_any = MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        split_phase_pdl=True,
    )
    if not (
        _split_phase_pdl_eligible(launch_query, probe_pdl_any, device)
        or (
            packed_m32_query_ok
            and _split_phase_pdl_eligible(
                launch_query,
                replace(probe_pdl_any, dynamic_tile_m=32, packed_m32=True),
                device,
            )
        )
    ):
        extra_values["split_phase_pdl"] = (False,)
    probe_m128_any = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
    )
    w4a8_l2_strip_query_ok = bool(
        _w4a8_l2_strip_group_eligible(launch_query, probe_m128_any)
        or packed_m32_query_ok
    )
    if not w4a8_l2_strip_query_ok:
        extra_values["w4a8_p1_group_n"] = (12,)
        extra_values["w4a8_p2_group_n"] = (8,)
    if nvfp4_tc_supported and launch_query.hidden_size % 256 == 0:
        k_blocks256 = launch_query.hidden_size // 256
        valid_tc_fc1_warps = tuple(
            w for w in _NVFP4_DECODE_TC_FC1_WARPS if k_blocks256 % w == 0
        )
        extra_values["nvfp4_decode_tc_fc1_warps"] = (None, *valid_tc_fc1_warps)
    else:
        extra_values["nvfp4_decode_tc_fc1_warps"] = (None,)

    from ._impl import _W4A8_PACKED_M32_MAX_TOKENS, _W4A8_PACKED_M32_MIN_TOKENS

    default_cfg_for_w4a8 = (
        _default_config(query, device) if launch_query.quant_mode == "w4a8_mx" else None
    )
    pinned_tile = query.controls.get("dynamic_tile_mn")
    pinned_tile_m = None if pinned_tile is None else int(tuple(pinned_tile)[0])
    is_sm120 = device is not None and device.compute_capability == (12, 0)
    is_sm121 = device is not None and device.compute_capability == (12, 1)
    compact_w4a8 = bool(
        launch_query.quant_mode == "w4a8_mx"
        and not compact_micro
        and not _compact_n64_w4a8_query(launch_query)
        and default_cfg_for_w4a8 is not None
    )
    shared_prequant_triton = bool(
        default_cfg_for_w4a8 is not None
        and query.prequantized_input
        and not query.deterministic_output
        and query.activation in {"silu", "situ", CLAMPED_RELU2}
        and 0 < query.routed_rows <= 131072
        and query.controls.get("dynamic_work_source", "materialized_queue")
        in {"materialized_queue", "persistent_grid"}
        and default_cfg_for_w4a8.backend == "dynamic"
        and default_cfg_for_w4a8.dynamic_route_mode == "grouped"
        and default_cfg_for_w4a8.route_planner == "triton"
    )
    prequant_triton_lock = bool(compact_w4a8 and shared_prequant_triton)
    packed_m32_band = bool(
        is_sm120
        and _W4A8_PACKED_M32_MIN_TOKENS
        <= query.num_tokens
        <= _W4A8_PACKED_M32_MAX_TOKENS
    )

    def compact_w4a8_search(p):
        if launch_query.quant_mode != "w4a8_mx" or p["backend"] != "dynamic":
            return True
        if compact_w4a8:
            if prequant_triton_lock and p["route_planner"] != "triton":
                return False
            if not is_sm121 and query.num_tokens >= 128 and pinned_tile_m is None:
                tm = p["dynamic_tile_m"]
                if (
                    tm in {16, 64}
                    and tm != default_cfg_for_w4a8.dynamic_tile_m
                    and (
                        query.prequantized_input
                        or not p["csf_inline_scales"]
                        or query.num_tokens >= 512
                    )
                ):
                    return False
                if (
                    query.num_tokens > _W4A8_PACKED_M32_MAX_TOKENS
                    and tm == 32
                    and default_cfg_for_w4a8.dynamic_tile_m != 32
                ):
                    return False
            if (
                is_sm120
                and p["dynamic_tile_m"] == 32
                and p["dynamic_route_mode"] == "grouped"
            ):
                probe_m32 = MoeDecodeConfig(
                    backend="dynamic",
                    route_planner=p["route_planner"],
                    max_active_clusters=p["max_active_clusters"],
                    dynamic_tile_m=32,
                    dynamic_route_mode="grouped",
                    packed_m32=True,
                )
                if _packed_m32_eligible(launch_query, probe_m32):
                    if p["packed_m32"] != packed_m32_band:
                        return False
        if (
            is_sm120
            and p["route_planner"] == "triton"
            and p["dynamic_route_mode"] == "grouped"
        ):
            probe_pdl = MoeDecodeConfig(
                backend="dynamic",
                route_planner="triton",
                max_active_clusters=p["max_active_clusters"],
                dynamic_tile_m=p["dynamic_tile_m"],
                dynamic_route_mode="grouped",
                packed_m32=bool(p["packed_m32"]),
                split_phase_pdl=True,
            )
            if _split_phase_pdl_eligible(launch_query, probe_pdl, device):
                # Default effort locks split_phase_pdl to packed_m32 (True for
                # packed_m32, False for M128); AUDIT effort explores both.
                if p["split_phase_pdl"] != bool(p["packed_m32"]):
                    return False
        return True

    uniform_trellis_default = (
        _default_config(query, device) if is_uniform_trellis else None
    )
    if is_uniform_trellis:
        from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m

        _trellis_default_bsm = (
            query.w4a16_block_size_m
            if query.w4a16_block_size_m is not None
            else select_route_block_size_m(
                query.num_tokens,
                query.top_k,
                query.route_num_experts or query.num_experts,
            )
        )
        if query.w4a16_block_size_m is not None:
            _trellis_eff_blocks = {query.w4a16_block_size_m}
        elif _trellis_default_bsm == 8:
            _trellis_eff_blocks = {8, 16}
        elif _trellis_default_bsm == 16:
            _trellis_eff_blocks = {16, 32}
        elif _trellis_default_bsm == 32:
            _trellis_eff_blocks = {32, 48}
        else:
            _trellis_eff_blocks = {48, 64}
    else:
        _trellis_eff_blocks = set()

    def uniform_trellis_search(p):
        if not is_uniform_trellis or p["backend"] != "w4a16":
            return True
        if uniform_trellis_default is not None and (
            p["w4a16_tile_config"] == uniform_trellis_default.w4a16_tile_config
            and p["w4a16_block_size_m"] == uniform_trellis_default.w4a16_block_size_m
            and p["w4a16_pipeline_stages"]
            == uniform_trellis_default.w4a16_pipeline_stages
            and p["w4a16_small_m_occupancy"]
            == uniform_trellis_default.w4a16_small_m_occupancy
        ):
            return True
        tile = p["w4a16_tile_config"]
        block = p["w4a16_block_size_m"]
        stages = p["w4a16_pipeline_stages"]
        if tile is None and block is None and stages is None:
            return True
        if tile is None or block is None or stages is None:
            return False
        if block not in _trellis_eff_blocks:
            return False
        if stages not in (3, 4):
            return False
        return tile in (
            (64, 128, 64, 128),
            (128, 128, 128, 128),
            (128, 128, 64, 256),
            (64, 256, 64, 256),
        )

    if is_mixed_trellis:
        from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m

        _max_mbsm = mixed_trellis_max_route_block_size(
            _resolved_mixed_trellis_tier_bits(query)
        )
        _mixed_default_bsm = min(
            query.w4a16_block_size_m
            if query.w4a16_block_size_m is not None
            else select_route_block_size_m(
                query.num_tokens,
                query.top_k,
                query.route_num_experts or query.num_experts,
            ),
            _max_mbsm,
        )
        if query.w4a16_block_size_m is not None:
            _mixed_eff_blocks = {query.w4a16_block_size_m}
        elif _mixed_default_bsm == 8:
            _mixed_eff_blocks = {8, 16}
        elif _mixed_default_bsm == 16:
            _mixed_eff_blocks = {16, 32}
        else:
            _mixed_eff_blocks = {b for b in (32, 48) if b <= _max_mbsm}
    else:
        _mixed_eff_blocks = set()

    def mixed_trellis_search(p):
        if not is_mixed_trellis or p["backend"] != "w4a16":
            return True
        tile = p["w4a16_tile_config"]
        block = p["w4a16_block_size_m"]
        stages = p["w4a16_pipeline_stages"]
        if tile is None and block is None and stages is None:
            return True
        if tile is None or block is None or stages is None:
            return False
        if block not in _mixed_eff_blocks:
            return False
        if stages not in (3, 4):
            return False
        return tile in (
            (128, 64, 64, 128),
            (128, 128, 128, 128),
            (128, 128, 64, 256),
        )

    from b12x.moe._shared.kernels.w4a8_compact_micro import (
        _coalesced_eligible,
        compact_micro_fc1_min_blocks,
    )

    sm120_wide_prefill_lock = bool(
        is_sm120
        and device.sm_count >= 128
        and query.quant_mode == "w4a8_mx"
        and query.csf_inline_scales
        and query.num_tokens >= _MOE_W4A8_PREFILL_CSF_INLINE_MIN_TOKENS
        and default_cfg_for_w4a8 is not None
    )
    if sm120_wide_prefill_lock:
        sm120_wide_lock_inline_false = not default_cfg_for_w4a8.csf_inline_scales
        phase2_probe = replace(
            default_cfg_for_w4a8, csf_inline_scales=False, csf_inline_phase2=False
        )
        phase2_eligible = _csf_inline_phase2_eligible(query, phase2_probe)
        if not phase2_eligible:
            sm120_wide_phase2_allowed = (False,)
        elif query.num_tokens >= 4096 and default_cfg_for_w4a8.csf_inline_phase2:
            sm120_wide_phase2_allowed = (True,)
        else:
            sm120_wide_phase2_allowed = (False, True)
        sm120_wide_lock_tile_m128 = bool(
            default_cfg_for_w4a8.backend == "dynamic"
            and default_cfg_for_w4a8.dynamic_tile_m == 128
            and query.controls.get("dynamic_tile_mn") is None
        )
        sm120_wide_lock_prequant_triton = shared_prequant_triton
        sm120_wide_lock_mac_none = bool(
            sm120_wide_lock_prequant_triton
            and default_cfg_for_w4a8.max_active_clusters is None
        )
    else:
        sm120_wide_lock_inline_false = False
        sm120_wide_phase2_allowed = (False, True)
        sm120_wide_lock_tile_m128 = False
        sm120_wide_lock_prequant_triton = False
        sm120_wide_lock_mac_none = False

    def sm120_wide_prefill_w4a8_search(p):
        if not sm120_wide_prefill_lock:
            return True
        if sm120_wide_lock_inline_false and p["csf_inline_scales"]:
            return False
        if p["csf_inline_phase2"] not in sm120_wide_phase2_allowed:
            return False
        if (
            sm120_wide_lock_tile_m128
            and p["backend"] == "dynamic"
            and p["dynamic_tile_m"] != 128
        ):
            return False
        if sm120_wide_lock_prequant_triton and p["route_planner"] != "triton":
            return False
        if sm120_wide_lock_mac_none and p["max_active_clusters"] is not None:
            return False
        return True

    def compact_small_sm_grid_exact(p):
        if (
            p["backend"] != "micro"
            or not compact_micro
            or device.sm_count > 64
            or launch_query.num_tokens > 8
        ):
            return True
        mac = p["max_active_clusters"]
        if mac is None:
            return (
                default_cfg_for_w4a8 is not None
                and default_cfg_for_w4a8.backend == "micro"
                and default_cfg_for_w4a8.max_active_clusters is None
            )
        min_blocks = compact_micro_fc1_min_blocks(
            launch_query.num_tokens,
            launch_query.top_k,
            p["micro_fc1_tile_n"],
            p["micro_fc1_pipeline_stages"],
            k=launch_query.hidden_size,
            fc1_split_k=True,
            sm_count=device.sm_count,
            coalesced=p["micro_fc1_coalesced"],
        )
        sms = device.sm_count
        if (mac * min_blocks) % sms == 0:
            return True
        # Preserve wave-aligned SM-relative rungs when sm_count is not divisible
        # by min_blocks (e.g., 34-SM GPUs or odd Green Context partitions) so
        # default search never collapses to a single capped grid.
        return mac in {
            max(1, (wave * sms) // min_blocks) for wave in range(1, min_blocks + 1)
        }

    def large_prefill_w4a8_guard(p):
        if launch_query.quant_mode != "w4a8_mx" or launch_query.num_tokens < 512:
            return True
        return p["backend"] != "micro"

    def compact_micro_coalesced_search(p):
        if p["backend"] != "micro" or not compact_micro:
            return True
        mc = p["micro_fc1_coalesced"]
        if mc is None:
            return True
        auto_coalesced = _coalesced_eligible(
            launch_query.num_tokens,
            launch_query.top_k,
            p["micro_fc1_tile_n"],
            k=launch_query.hidden_size,
            fc1_split_k=True,
            sm_count=device.sm_count,
        )
        # At default effort, only race coalesced=True when the device default is
        # uncoalesced (e.g. M=1 on small-SM devices). Coalesced=False remains
        # reachable under audit effort and explicit overrides.
        return mc is True and not auto_coalesced

    def w4a8_l2_strip_search(p):
        # Default effort keeps canonical (12, 8); audit effort and explicit
        # overrides explore the full Cartesian L2 strip-group domain.
        return p["w4a8_p1_group_n"] == 12 and p["w4a8_p2_group_n"] == 8

    def nvfp4_decode_tc_warps_search(p):
        if not p["nvfp4_decode_tc"]:
            return True
        # Default effort keeps the canonical largest legal divisor (None);
        # audit effort and explicit overrides explore all legal divisors.
        return p["nvfp4_decode_tc_fc1_warps"] is None

    final_knobs = (
        tuple(
            replace(
                knob,
                when=FrozenMapping(
                    {
                        "backend": "dynamic",
                        "dynamic_route_mode": "grouped",
                        "dynamic_tile_m": 128,
                    }
                ),
            )
            if knob.name in {"w4a8_p1_group_n", "w4a8_p2_group_n"}
            else knob
            for knob in space.knobs
        )
        if w4a8_l2_strip_query_ok and not packed_m32_query_ok
        else space.knobs
    )

    return ParameterSpace.create(
        final_knobs,
        values=extra_values,
        predicates=space.predicates
        + (
            lambda p: (
                p["backend"] != "micro"
                or (nvfp4_tc_supported if p["nvfp4_decode_tc"] else micro_supported)
            ),
            lambda p: (
                (p["w4a8_p1_group_n"] == 12 and p["w4a8_p2_group_n"] == 8)
                or (
                    p["backend"] == "dynamic"
                    and p["dynamic_route_mode"] == "grouped"
                    and (
                        p["dynamic_tile_m"] == 128
                        or (p["dynamic_tile_m"] == 32 and p["packed_m32"])
                    )
                )
            ),
            lambda p: not (
                p["backend"] == "micro"
                and p["compact_fuse_input_quantization"]
                and p["micro_fc1_coalesced"] is False
                and not (
                    p["micro_fc1_tile_n"] == 128 and 4 <= launch_query.num_tokens <= 8
                )
            ),
            lambda p: (
                (
                    p["w4a16_small_m_occupancy"] != 2
                    or (
                        (
                            p["w4a16_block_size_m"] == 8
                            or (
                                p["w4a16_block_size_m"] is None
                                and heuristic_occ_eligible
                            )
                        )
                        and p["w4a16_pipeline_stages"] in (None, 2, 3)
                    )
                )
                and (
                    pinned_occ != 2
                    or p["w4a16_block_size_m"] != 8
                    or p["w4a16_small_m_occupancy"] == 2
                )
            ),
            micro_grid_fits,
        ),
        efficiency_predicates=(
            compact_packed_search,
            compact_w4a8_search,
            sm120_wide_prefill_w4a8_search,
            uniform_trellis_search,
            mixed_trellis_search,
            compact_small_sm_grid_exact,
            large_prefill_w4a8_guard,
            compact_micro_coalesced_search,
            w4a8_l2_strip_search,
            nvfp4_decode_tc_warps_search,
            # Caps below a quarter of the ladder's top rung never win a race.
            lambda p: (
                p["max_active_clusters"] is None
                or 4 * p["max_active_clusters"] >= top_cap
            ),
        ),
        autotune_effort=query.autotune_effort,
    )


@dataclass(frozen=True, kw_only=True)
class MoeRouteQuery:
    """Immutable ABI for the native top-k routing program."""

    num_tokens: int
    num_experts: int
    top_k: int
    logits_dtype: str
    score_func: str
    renormalize: bool
    has_correction_bias: bool
    has_image_correction_bias: bool
    has_image_mask: bool
    routed_scaling_factor: float
    logits_row_stride: int
    topk_row_stride: int
    ids_row_stride: int
    weights_row_stride: int
    has_valid_tokens: bool = False


@dataclass(frozen=True, kw_only=True)
class MoeFC2Query:
    """Immutable ABI for the standalone W4A16 FC2 launch."""

    max_routes: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    route_ids_dtype: str


@dataclass(frozen=True, kw_only=True)
class MoeNvfp4DecodeTcDirectPoolQuery:
    """Immutable ABI for the prepared NVFP4 decode TC direct-pool launch."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_experts: int
    ids_dtype: str = "int32"
    weights_dtype: str = "float32"
    activation: str = "silu"
    w13_layout: str = "w13"
    per_expert_a1: bool = True
    per_expert_a2: bool = True
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    swiglu_alpha: float | None = None
    swiglu_beta: float | None = None
    fast_math: bool = True
    csf_inline_scales: bool = False


@dataclass(frozen=True, kw_only=True)
class MoeW4a8TinyDecodeDirectPoolQuery:
    """Immutable ABI for the prepared W4A8 tiny-decode direct-pool launch."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_experts: int
    ids_dtype: str = "int32"
    weights_dtype: str = "float32"
    activation: str = "silu"
    swiglu_limit: float | None = None
    relu2_clamp_scale: float | None = None
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK
    use_pdl: bool | None = None


@dataclass(frozen=True, kw_only=True)
class MoeNvfp4PrefillDirectPoolQuery:
    """Immutable ABI for the prepared NVFP4 prefill direct-pool launch."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_experts: int
    ids_dtype: str = "int32"
    weights_dtype: str = "float32"
    w13_layout: str = "w13"
    source_tile_m: int = 64
    share_a1_gscale: bool = False
    per_expert_a2: bool = True
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    fast_math: bool = True
    csf_inline_scales: bool = False
    reserve_sms: int = 0


def _validate_route_query(query: MoeRouteQuery, _device) -> None:
    if min(query.num_tokens, query.num_experts, query.top_k) <= 0:
        raise ValueError("native route preparation requires positive geometry")
    if query.num_experts > 1024 or query.top_k > query.num_experts:
        raise ValueError("native route preparation supports top-k within 1024 experts")
    if query.logits_dtype not in {"float16", "bfloat16", "float32"}:
        raise TypeError("router logits must be float16, bfloat16, or float32")
    if query.score_func not in {"softmax", "sqrtsoftplus", "sigmoid"}:
        raise ValueError("unsupported router score function")
    if query.has_image_correction_bias != query.has_image_mask:
        raise ValueError(
            "image correction bias and image mask must be supplied together"
        )
    if (
        min(
            query.logits_row_stride,
            query.topk_row_stride,
            query.ids_row_stride,
            query.weights_row_stride,
        )
        <= 0
    ):
        raise ValueError("route row strides must be positive")


def _validate_fc2_query(query: MoeFC2Query, _device) -> None:
    if (
        min(
            query.max_routes,
            query.hidden_size,
            query.intermediate_size,
            query.num_experts,
        )
        <= 0
    ):
        raise ValueError("FC2 preparation requires positive geometry")
    if query.route_ids_dtype not in {"int32", "int64"}:
        raise TypeError("FC2 route IDs must be int32 or int64")


def _validate_nvfp4_decode_tc_direct_pool_query(
    query: MoeNvfp4DecodeTcDirectPoolQuery, device
) -> None:
    if device is not None and device.compute_capability[0] < 12:
        raise ValueError("NVFP4 decode TC direct-pool requires SM120+ hardware")
    if query.num_experts <= 0:
        raise ValueError("NVFP4 decode TC direct-pool requires positive num_experts")
    if query.ids_dtype not in {"int32", "int64"}:
        raise TypeError("NVFP4 decode TC direct-pool ids_dtype must be int32 or int64")
    if query.weights_dtype not in {"float32", "bfloat16"}:
        raise TypeError(
            "NVFP4 decode TC direct-pool weights_dtype must be float32 or bfloat16"
        )
    if query.swiglu_limit is not None:
        if (
            not isinstance(query.swiglu_limit, (int, float))
            or isinstance(query.swiglu_limit, bool)
            or not math.isfinite(float(query.swiglu_limit))
            or float(query.swiglu_limit) <= 0.0
        ):
            raise ValueError(
                "NVFP4 decode TC direct-pool swiglu_limit must be a positive finite float or None"
            )
    if type(query.csf_inline_scales) is not bool:
        raise TypeError("NVFP4 decode TC direct-pool csf_inline_scales must be boolean")
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _normalize_nvfp4_decode_tc_activation_params,
        nvfp4_decode_tc_supported,
    )

    _normalize_nvfp4_decode_tc_activation_params(
        activation=query.activation,
        swiglu_limit=query.swiglu_limit,
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        swiglu_alpha=query.swiglu_alpha,
        swiglu_beta=query.swiglu_beta,
    )
    if not nvfp4_decode_tc_supported(
        k=query.hidden_size,
        inter=query.intermediate_size,
        m=query.max_tokens,
        top_k=query.top_k,
        num_experts=query.num_experts,
        activation=query.activation,
        w13_layout=query.w13_layout,
        csf_inline_scales=query.csf_inline_scales,
        swiglu_limit=query.swiglu_limit,
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        swiglu_alpha=query.swiglu_alpha,
        swiglu_beta=query.swiglu_beta,
    ):
        raise ValueError(
            "unsupported NVFP4 decode TC direct-pool geometry "
            f"(max_tokens={query.max_tokens}, hidden_size={query.hidden_size}, "
            f"intermediate_size={query.intermediate_size}, top_k={query.top_k}, "
            f"num_experts={query.num_experts}, "
            f"activation={query.activation!r}, w13_layout={query.w13_layout!r})"
        )


def _validate_w4a8_tiny_decode_direct_pool_query(
    query: MoeW4a8TinyDecodeDirectPoolQuery, device
) -> None:
    if device is not None and device.compute_capability[0] < 12:
        raise ValueError("W4A8 tiny decode direct-pool requires SM120+ hardware")
    if query.ids_dtype not in {"int32", "int64"}:
        raise TypeError("W4A8 tiny decode direct-pool ids_dtype must be int32 or int64")
    if query.weights_dtype != "float32":
        raise TypeError("W4A8 tiny decode direct-pool weights_dtype must be float32")
    from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
        w4a8_tiny_decode_direct_pool_supported,
    )

    if not w4a8_tiny_decode_direct_pool_supported(
        k=query.hidden_size,
        inter=query.intermediate_size,
        m=query.max_tokens,
        top_k=query.top_k,
        num_experts=query.num_experts,
        activation=query.activation,
        weight_pack=query.weight_pack,
        swiglu_limit=query.swiglu_limit,
        relu2_clamp_scale=query.relu2_clamp_scale,
    ):
        raise ValueError(
            "unsupported W4A8 tiny decode direct-pool geometry "
            f"(max_tokens={query.max_tokens}, hidden_size={query.hidden_size}, "
            f"intermediate_size={query.intermediate_size}, top_k={query.top_k}, "
            f"num_experts={query.num_experts}, activation={query.activation!r})"
        )


def _validate_nvfp4_prefill_direct_pool_query(
    query: MoeNvfp4PrefillDirectPoolQuery, device
) -> None:
    if device is not None and device.compute_capability[0] < 12:
        raise ValueError("NVFP4 prefill direct-pool requires SM120+ hardware")
    if query.num_experts <= 0:
        raise ValueError("NVFP4 prefill direct-pool requires positive num_experts")
    if query.ids_dtype not in {"int32", "int64"}:
        raise TypeError("NVFP4 prefill direct-pool ids_dtype must be int32 or int64")
    if query.weights_dtype not in {"float32", "bfloat16"}:
        raise TypeError(
            "NVFP4 prefill direct-pool weights_dtype must be float32 or bfloat16"
        )
    if query.swiglu_limit is not None:
        if (
            not isinstance(query.swiglu_limit, (int, float))
            or isinstance(query.swiglu_limit, bool)
            or not math.isfinite(float(query.swiglu_limit))
            or float(query.swiglu_limit) <= 0.0
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool swiglu_limit must be a positive finite float or None"
            )
    if type(query.csf_inline_scales) is not bool:
        raise TypeError("NVFP4 prefill direct-pool csf_inline_scales must be boolean")
    from b12x._lib.utils.device import validate_reserve_sms

    validate_reserve_sms(query.reserve_sms)
    if device is not None and query.reserve_sms >= int(device.sm_count):
        raise ValueError(
            f"reserve_sms must be in [0, {int(device.sm_count)}), got {query.reserve_sms}"
        )
    from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
        nvfp4_prefill_direct_pool_supported,
    )

    if not nvfp4_prefill_direct_pool_supported(
        k=query.hidden_size,
        inter=query.intermediate_size,
        m=query.max_tokens,
        top_k=query.top_k,
        source_tile_m=query.source_tile_m,
        activation="silu",
        w13_layout=query.w13_layout,
        csf_inline_scales=query.csf_inline_scales,
    ):
        raise ValueError(
            "unsupported NVFP4 prefill direct-pool geometry "
            f"(max_tokens={query.max_tokens}, hidden_size={query.hidden_size}, "
            f"intermediate_size={query.intermediate_size}, top_k={query.top_k}, "
            f"num_experts={query.num_experts}, source_tile_m={query.source_tile_m}, "
            f"w13_layout={query.w13_layout!r})"
        )


ROUTE_TUNING = make_fixed_contract(
    component_id="moe.route_topk", query_type=MoeRouteQuery, backend="triton"
)
ROUTE_TUNING = replace(
    ROUTE_TUNING, query_schema_version=24, validate_query=_validate_route_query
)

FC2_TUNING = make_fixed_contract(
    component_id="moe.fc2_w4a16", query_type=MoeFC2Query, backend="cutedsl"
)
FC2_TUNING = replace(FC2_TUNING, validate_query=_validate_fc2_query)

NVFP4_DECODE_TC_DIRECT_POOL_TUNING = make_fixed_contract(
    component_id="moe.nvfp4_decode_tc_direct_pool",
    query_type=MoeNvfp4DecodeTcDirectPoolQuery,
    backend="cutedsl",
)
NVFP4_DECODE_TC_DIRECT_POOL_TUNING = replace(
    NVFP4_DECODE_TC_DIRECT_POOL_TUNING,
    query_schema_version=24,
    validate_query=_validate_nvfp4_decode_tc_direct_pool_query,
)

W4A8_TINY_DECODE_DIRECT_POOL_TUNING = make_fixed_contract(
    component_id="moe.w4a8_tiny_decode_direct_pool",
    query_type=MoeW4a8TinyDecodeDirectPoolQuery,
    backend="cutedsl",
)
W4A8_TINY_DECODE_DIRECT_POOL_TUNING = replace(
    W4A8_TINY_DECODE_DIRECT_POOL_TUNING,
    validate_query=_validate_w4a8_tiny_decode_direct_pool_query,
)

NVFP4_PREFILL_DIRECT_POOL_TUNING = make_fixed_contract(
    component_id="moe.nvfp4_prefill_direct_pool",
    query_type=MoeNvfp4PrefillDirectPoolQuery,
    backend="cutedsl",
)
NVFP4_PREFILL_DIRECT_POOL_TUNING = replace(
    NVFP4_PREFILL_DIRECT_POOL_TUNING,
    validate_query=_validate_nvfp4_prefill_direct_pool_query,
)


TUNING = TuningContract(
    component_id="moe.decode",
    query_schema_version=34,
    config_schema_version=40,
    query_fields=frozenset(MoeDecodeQuery.__dataclass_fields__),
    config_fields=frozenset(MoeDecodeConfig.__dataclass_fields__),
    encode_query=MoeDecodeQuery.to_dict,
    encode_config=MoeDecodeConfig.to_dict,
    decode_config=MoeDecodeConfig.from_config,
    validate_query=_validate_query,
    validate_config=validate_moe_decode_config,
    default_config=_default_config,
    candidate_contract_version=94,
    knobs=(
        Knob(
            name="backend",
            values=("w4a16", "micro", "dynamic"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="nvfp4_decode_tc",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro"}),
            otherwise=False,
        ),
        Knob(
            name="nvfp4_decode_tc_chunk_groups",
            values=(1, 2, 4),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro", "nvfp4_decode_tc": True}),
            otherwise=1,
        ),
        Knob(
            name="nvfp4_decode_tc_fc1_warps",
            values=(None, *_NVFP4_DECODE_TC_FC1_WARPS),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro", "nvfp4_decode_tc": True}),
            otherwise=None,
        ),
        Knob(
            name="micro_fc1_tile_n",
            values=(128,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro"}),
            otherwise=128,
        ),
        Knob(
            name="micro_fc1_max_copy_groups",
            values=(2,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro"}),
            otherwise=2,
        ),
        Knob(
            name="micro_fc1_pipeline_stages",
            values=(2,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro", "micro_fc1_max_copy_groups": 1}),
            otherwise=2,
        ),
        Knob(
            name="micro_fc1_coalesced",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro"}),
            otherwise=None,
        ),
        Knob(
            name="route_planner",
            values=("internal", "triton"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="max_active_clusters",
            values=None,
            binding=ParameterBinding.RUNTIME,
            when=FrozenMapping({"route_planner": "triton"}),
        ),
        Knob(
            name="dynamic_tile_m",
            values=(16, 32, 64, 128),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
        ),
        Knob(
            name="dynamic_mma_warps",
            values=(None, 4),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic", "dynamic_tile_m": 16}),
        ),
        Knob(
            name="dynamic_route_mode",
            values=("direct", "grouped"),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
        ),
        Knob(
            name="packed_m32",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic", "dynamic_tile_m": 32}),
            otherwise=False,
        ),
        Knob(
            name="split_phase_pdl",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping(
                {
                    "backend": "dynamic",
                    "route_planner": "triton",
                    "dynamic_route_mode": "grouped",
                }
            ),
            otherwise=False,
        ),
        Knob(
            name="w4a8_p1_group_n",
            values=_W4A8_P1_VALID_GROUP_N,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic", "dynamic_route_mode": "grouped"}),
            otherwise=12,
        ),
        Knob(
            name="w4a8_p2_group_n",
            values=_W4A8_P2_VALID_GROUP_N,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic", "dynamic_route_mode": "grouped"}),
            otherwise=8,
        ),
        Knob(
            name="nvfp4_share_input",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic"}),
            otherwise=False,
        ),
        Knob(
            name="nvfp4_materialize_intermediate",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"nvfp4_share_input": True}),
            otherwise=False,
        ),
        Knob(
            name="csf_inline_scales",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="csf_inline_phase2",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "dynamic", "csf_inline_scales": False}),
            otherwise=False,
        ),
        Knob(
            name="compact_fuse_input_quantization",
            values=(False,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "micro", "micro_fc1_tile_n": 128}),
            otherwise=False,
        ),
        Knob(
            name="materialized_fc1_cta_budget",
            values=(2, 3),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping(
                {"backend": "dynamic", "dynamic_tile_m": 16, "csf_inline_scales": True}
            ),
            otherwise=2,
        ),
        Knob(
            name="w4a16_route_mode",
            values=("direct", "packed"),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_tile_config",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_packed_schedule",
            values=("fused",),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16", "w4a16_route_mode": "packed"}),
            otherwise="fused",
        ),
        Knob(
            name="w4a16_direct_schedule",
            values=("fused", "split"),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16", "w4a16_route_mode": "direct"}),
            otherwise="fused",
        ),
        Knob(
            name="w4a16_block_size_m",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_pipeline_stages",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
        ),
        Knob(
            name="w4a16_fc1_pipeline_stages",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16", "w4a16_route_mode": "packed"}),
        ),
        Knob(
            name="w4a16_small_m_occupancy",
            values=(1,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "w4a16"}),
            otherwise=1,
        ),
    ),
    materialize=_materialize_tuning,
    parameters=_tuning_parameters,
)


__all__ = [
    "TUNING",
    "ROUTE_TUNING",
    "FC2_TUNING",
    "NVFP4_DECODE_TC_DIRECT_POOL_TUNING",
    "NVFP4_PREFILL_DIRECT_POOL_TUNING",
    "MoeDecodeConfig",
    "MoeDecodeQuery",
    "MoeRouteQuery",
    "MoeFC2Query",
    "MoeNvfp4DecodeTcDirectPoolQuery",
    "MoeNvfp4PrefillDirectPoolQuery",
    "validate_moe_decode_config",
]
