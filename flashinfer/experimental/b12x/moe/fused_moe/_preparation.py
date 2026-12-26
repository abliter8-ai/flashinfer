"""Preparation declarations for canonical fused tensor-parallel MoE."""

from __future__ import annotations

from b12x._lib.quant.block_codec import BLOCK_CODECS

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import MappingProxyType

import torch
from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import scratch_buffer_spec
from b12x._lib.utils.device import effective_cooperative_sms, get_active_sm_count
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x.preparation._efficiency import capture_autotune_effort
from b12x.preparation.types import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    _CompositePlan,
)

from ._impl import (
    TPMoEScratchCaps,
    _nrv2_group_size,
    plan_b12x_fp4_moe_weights,
    plan_tp_moe_scratch,
    tp_moe_required_nbytes,
)
from ._tuning import (
    FC2_TUNING,
    NVFP4_DECODE_TC_DIRECT_POOL_TUNING,
    W4A8_TINY_DECODE_DIRECT_POOL_TUNING,
    NVFP4_PREFILL_DIRECT_POOL_TUNING,
    ROUTE_TUNING,
    MoeDecodeConfig,
    MoeDecodeQuery,
    MoeNvfp4DecodeTcDirectPoolQuery,
    MoeW4a8TinyDecodeDirectPoolQuery,
    MoeNvfp4PrefillDirectPoolQuery,
    TUNING,
)
from b12x.moe._shared.kernels.w4a8.weights import (
    W4A8_DEFAULT_WEIGHT_PACK,
    normalize_w4a8_weight_pack,
)
from b12x.moe._shared.trellis_codebooks import (
    LUT_E4M3,
    PROCEDURAL_NPK,
    normalize_trellis_bits,
)
from .planning import _packed_recipe
from .weights import PreparedExperts
from .execution import ExecutionCapacity, RoutingSpec


@lru_cache(maxsize=2048)
def _scratch_memory(caps: TPMoEScratchCaps) -> MemoryRequirements:
    return MemoryRequirements(
        scratch=(
            scratch_buffer_spec(
                "tp_moe.scratch",
                nbytes=tp_moe_required_nbytes(caps),
                device=caps.device,
            ),
        )
    )


@dataclass(frozen=True, kw_only=True)
class RouteTopKInvocation:
    """Complete, immutable ABI for one top-k routing operation."""

    num_tokens: int
    num_experts: int
    top_k: int
    logits_dtype: str
    score_func: str = "softmax"
    renormalize: bool = True
    has_correction_bias: bool = False
    has_image_correction_bias: bool = False
    has_image_mask: bool = False
    has_valid_tokens: bool = False
    routed_scaling_factor: float = 1.0
    logits_row_stride: int | None = None
    topk_row_stride: int | None = None
    ids_row_stride: int | None = None
    weights_row_stride: int | None = None

    def query(self):
        from ._tuning import MoeRouteQuery

        return MoeRouteQuery(
            num_tokens=self.num_tokens,
            num_experts=self.num_experts,
            top_k=self.top_k,
            logits_dtype=self.logits_dtype,
            score_func=self.score_func,
            renormalize=self.renormalize,
            has_correction_bias=self.has_correction_bias,
            has_image_correction_bias=self.has_image_correction_bias,
            has_image_mask=self.has_image_mask,
            has_valid_tokens=self.has_valid_tokens,
            routed_scaling_factor=self.routed_scaling_factor,
            logits_row_stride=self.logits_row_stride or self.num_experts,
            topk_row_stride=self.topk_row_stride or self.top_k,
            ids_row_stride=self.ids_row_stride or self.top_k,
            weights_row_stride=self.weights_row_stride or self.top_k,
        )


@dataclass(frozen=True, kw_only=True)
class FC2Invocation:
    """Complete, immutable ABI for standalone route-major W4A16 FC2."""

    max_routes: int
    route_ids_dtype: str = "int32"


def _codec_scalar(value):
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("MoE numerical controls cannot be NaN")
        if not math.isfinite(value):
            return "+inf" if value > 0 else "-inf"
    return value


def _decode_scalar(value):
    return {"+inf": float("inf"), "-inf": float("-inf")}.get(value, value)


def _quant_mode(experts: PreparedExperts, config: MoeDecodeConfig) -> str:
    modes = experts.plan._impl.quant_modes
    # A canonical weight plan may intentionally retain more than one recipe.
    # The selected backend determines the A16 route; all other retained recipes
    # use their declared concrete mode rather than assuming an arbitrary set order.
    if config.backend == "w4a16":
        if "w4a16" not in modes:
            raise ValueError("selected W4A16 backend is absent from the weight plan")
        return "w4a16"
    non_a16 = tuple(mode for mode in modes if mode != "w4a16")
    if len(non_a16) != 1:
        raise ValueError(
            "non-W4A16 fused MoE selection requires one concrete quantization recipe"
        )
    return non_a16[0]


def _control_snapshot(
    a4_prefill: bool | None = None,
    *,
    a4_prefill_terms_override: int | None = None,
    w4a16_small_m_occupancy_override: int | None = None,
    exl3_roofline_allowed: bool = True,
) -> FrozenMapping:
    """Capture host controls once while declaring the immutable query."""
    if w4a16_small_m_occupancy_override is not None:
        if type(w4a16_small_m_occupancy_override) is not int:
            raise TypeError("w4a16_small_m_occupancy must be an integer (1 or 2)")
        if w4a16_small_m_occupancy_override not in (1, 2):
            raise ValueError("w4a16_small_m_occupancy must be 1 or 2")
    from . import _impl
    from b12x.moe._shared.kernels.w4a16.host import (
        prefill_fused_sum_enabled,
        trellis_decode_table,
    )

    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _FP32_TOPK_WEIGHTS,
        _w4a16_small_m_occupancy,
    )
    from b12x.moe._shared.kernels.exl3_roofline_launch import (
        exl3_roofline_enabled,
        exl3_roofline_prefill_mode,
    )
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
        a4_prefill_enabled,
        a4_prefill_fused_sum_enabled,
        a4_prefill_terms,
        a4_prefill_warps,
    )

    def _optional_env_flag(name: str) -> bool | None:
        if _impl.os.environ.get(name) is None:
            return None
        return _impl._env_flag(name, default=False)

    tile = _impl._dynamic_tile_mn_override()
    raw_materialized = _impl.os.environ.get(_impl._DYNAMIC_NVFP4_MATERIALIZED_ENV)
    a4_enabled = a4_prefill_enabled() if a4_prefill is None else a4_prefill
    roofline_on = exl3_roofline_enabled() and bool(exl3_roofline_allowed)
    resolved_a4_terms = (
        int(a4_prefill_terms_override)
        if a4_enabled and a4_prefill_terms_override is not None
        else (a4_prefill_terms() if a4_enabled and a4_prefill is None else 1)
    )
    return FrozenMapping(
        {
            "exl3_roofline": roofline_on,
            "exl3_prefill_mode": exl3_roofline_prefill_mode()
            if roofline_on
            else "w2a16",
            "trellis_decode_table": trellis_decode_table(),
            "w4a16_small_m_occupancy": (
                int(w4a16_small_m_occupancy_override)
                if w4a16_small_m_occupancy_override is not None
                else _w4a16_small_m_occupancy()
            ),
            "w4a16_small_m_occupancy_pinned": bool(
                w4a16_small_m_occupancy_override is not None
                or "B12X_W4A16_SMALL_M_OCCUPANCY" in _impl.os.environ
            ),
            "w4a16_fp32_topk_weights": _FP32_TOPK_WEIGHTS,
            "w4a16_a4_prefill_enabled": a4_enabled,
            "w4a16_a4_prefill_terms": resolved_a4_terms,
            "w4a16_a4_prefill_warps": (
                a4_prefill_warps() if a4_enabled and a4_prefill is None else 8
            ),
            "w4a16_a4_prefill_fused_sum": (
                a4_prefill_fused_sum_enabled() if a4_enabled else False
            ),
            "w4a16_prefill_fused_sum": prefill_fused_sum_enabled(),
            "w4a16_skip_empty_m_blocks": _impl.os.environ.get(
                "B12X_W4A16_SKIP_EMPTY_M_BLOCKS", "1"
            )
            == "1",
            "dynamic_nvfp4_materialized": (
                None
                if raw_materialized is None
                else raw_materialized not in ("", "0", "false", "False")
            ),
            "dynamic_down_scale": _impl._dynamic_down_scale_enabled(),
            "dynamic_swap_ab": _impl._DYNAMIC_SWAP_AB_OVERRIDE,
            "dynamic_tile_mn": None if tile is None else tuple(int(v) for v in tile),
            "dynamic_work_source": _impl._dynamic_work_source(),
            "dynamic_external_route_plan": _impl._env_flag(
                _impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_ENV, default=False
            ),
            "dynamic_w4a8_repacked": _optional_env_flag(
                _impl._DYNAMIC_W4A8_REPACKED_ENV
            ),
            "dynamic_w4a8_share_input": _optional_env_flag(
                _impl._DYNAMIC_W4A8_SHARE_INPUT_ENV
            ),
            "dynamic_w4a8_materialized": _optional_env_flag(
                _impl._DYNAMIC_W4A8_MATERIALIZED_ENV
            ),
        }
    )


def _query(
    experts: PreparedExperts,
    capacity: ExecutionCapacity,
    tokens: int,
    routing: RoutingSpec,
    controls: FrozenMapping,
    invocation: FrozenMapping,
    activation_mode=None,
) -> MoeDecodeQuery:
    plan = experts.plan._impl
    quant_modes = tuple(sorted(plan.quant_modes))
    quant_mode = quant_modes[0] if len(quant_modes) == 1 else "multi"
    cutoff = experts.plan.activation.a16_max_tokens
    if activation_mode is not None:
        quant_mode = _packed_recipe(experts.plan.source, activation_mode)
        quant_modes = (quant_mode,)
    elif cutoff:
        if tokens <= cutoff:
            quant_mode, quant_modes = "w4a16", ("w4a16",)
        else:
            quant_mode = _packed_recipe(
                experts.plan.source, experts.plan.activation.mode
            )
            quant_modes = (quant_mode,)
    deterministic_output = routing.deterministic_output
    if deterministic_output is None:
        from ._impl import _dynamic_deterministic_output_enabled

        # Candidate eligibility and the compiled kernel must see the same
        # reduction contract, including environment-selected determinism.
        deterministic_output = any(
            _dynamic_deterministic_output_enabled(
                quant_mode=mode, device=experts.device
            )
            for mode in quant_modes
        )
    has_nvfp4 = "nvfp4" in quant_modes
    has_dynamic = any(mode != "w4a16" for mode in quant_modes)
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=quant_modes,
        source_format=plan.source_format,
        activation=plan.activation,
        io_dtype=plan.io_dtype,
        num_experts=experts.num_experts,
        hidden_size=experts.hidden_size,
        intermediate_size=experts.intermediate_size,
        top_k=capacity.top_k,
        num_tokens=tokens,
        routed_rows=tokens * capacity.top_k,
        route_num_experts=capacity.route_num_experts,
        route_logits_dtype=None
        if routing.logits_dtype is None
        else str(routing.logits_dtype).removeprefix("torch."),
        apply_router_weight_on_input=bool(routing.apply_router_weight_on_input),
        collect_activation_amax=bool(routing.collect_activation_amax),
        deterministic_output=deterministic_output,
        output_layout=capacity.output_layout,
        split_fc1_scales=has_dynamic and experts._impl.w1_alphas.ndim == 2,
        swiglu_limit=_codec_scalar(experts.plan.activation.swiglu_limit),
        swiglu_clamp_after_silu=experts.plan.activation.swiglu_clamp_after_silu,
        swiglu_alpha=_codec_scalar(experts.plan.activation.swiglu_alpha),
        swiglu_beta=_codec_scalar(experts.plan.activation.swiglu_beta),
        relu2_clamp_scale=_codec_scalar(experts.plan.activation.relu2_clamp_scale),
        w13_layout=plan.w13_layout,
        weight_layouts=tuple(sorted(layout.value for layout in plan.weight_layouts)),
        w4a16_weight_layout=plan.w4a16_weight_layout,
        w4a16_scale_format=plan.w4a16_scale_format,
        w4a16_block_size_m=invocation.get("w4a16_block_size_m"),
        fast_math=bool(invocation.get("fast_math", True)),
        numerical_recipe=invocation.get("numerical_recipe"),
        controls=controls,
        shared_input_scales=(
            has_nvfp4 and experts._impl.can_share_input(input_scales_static=True)
        ),
        csf_inline_scales=plan.csf_inline_scales,
        csf_inline_scales_versioned=(
            not plan.csf_inline_scales
            or (lsc := getattr(experts._impl, "nvfp4_csf", None)) is None
            or (
                _tensor_version_or_none(lsc.first.scales.storage) is not None
                and _tensor_version_or_none(lsc.second.scales.storage) is not None
            )
        ),
        a4_prefill=invocation.get("a4_prefill"),
        autotune_effort=capture_autotune_effort().value,
        prequantized_input=capacity.input_format == "mxfp8",
        reserve_sms=capacity.reserve_sms,
        skip_zero_scatter=capacity.skip_zero_scatter,
        trellis_bits=plan.trellis_bits,
        trellis_tile_config=plan.trellis_tile_config,
        intermediate_hadamard=bool(plan.intermediate_hadamard),
        trellis_codebook=plan.trellis_codebook,
        trellis_rate_granularity=plan.trellis_rate_granularity,
        trellis_pair_kinds=(
            None
            if plan.trellis_pair_kinds is None
            else tuple(sorted(plan.trellis_pair_kinds))
        ),
        trellis_tier_bits=plan.trellis_tier_bits,
        intermediate_hadamard_blocks=plan.intermediate_hadamard_blocks,
        nrv2_rescale_scales=bool(
            has_nvfp4
            and plan.source_format == "nrv2"
            and experts._impl.w1_prefill_global is not None
        ),
    )


def _weight_payload(experts: PreparedExperts) -> dict[str, object]:
    """Serialize native planner inputs using its public layout enum values."""
    plan = experts.plan._impl
    w4a16_layout = (
        plan.required_weight_layout("w4a16") if "w4a16" in plan.quant_modes else None
    )
    w4a8_weight_pack = normalize_w4a8_weight_pack(
        getattr(experts, "w4a8_weight_pack", None)
    )
    payload: dict[str, object] = {
        "quant_modes": tuple(sorted(plan.quant_modes)),
        "csf_inline_scales": plan.csf_inline_scales,
        "source_format": plan.source_format,
        "nrv2_group_size": (
            _nrv2_group_size(plan.w4a16_scale_format)
            if plan.source_format in ("nrv1", "nrv2")
            else None
        ),
        "activation": plan.activation,
        "params_dtype": plan.io_dtype,
        "num_experts": plan.num_experts,
        "hidden_size": plan.hidden_size,
        "intermediate_size": plan.intermediate_size,
        "w13_layout": plan.w13_layout,
        "w4a16_layout": (None if w4a16_layout is None else w4a16_layout.value),
        "trellis_bits": plan.trellis_bits,
        "trellis_tile_config": plan.trellis_tile_config,
        "intermediate_hadamard": plan.intermediate_hadamard,
        "trellis_codebook": plan.trellis_codebook,
        "trellis_rate_granularity": plan.trellis_rate_granularity,
        "trellis_pair_kinds": None
        if plan.trellis_pair_kinds is None
        else tuple(sorted(plan.trellis_pair_kinds)),
        "trellis_tier_bits": plan.trellis_tier_bits,
        "intermediate_hadamard_blocks": plan.intermediate_hadamard_blocks,
    }
    if w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK:
        payload["w4a8_weight_pack"] = w4a8_weight_pack
    return payload


def _program_query_payload(query: MoeDecodeQuery) -> dict[str, object]:
    """Encode kernel inputs without search-effort policy."""
    payload = query.to_dict()
    payload.pop("autotune_effort")
    return payload


def _decode_query(payload) -> MoeDecodeQuery:
    values = dict(payload)
    values["controls"] = FrozenMapping(values["controls"])
    if values.get("trellis_tier_bits") is not None:
        values["trellis_tier_bits"] = tuple(
            normalize_trellis_bits(v) for v in values["trellis_tier_bits"]
        )
    if values.get("trellis_tile_config") is not None:
        values["trellis_tile_config"] = tuple(
            int(v) for v in values["trellis_tile_config"]
        )
    return MoeDecodeQuery(**values)


def _route_query_from_moe(query: MoeDecodeQuery, routing: RoutingSpec):
    from ._tuning import MoeRouteQuery

    return MoeRouteQuery(
        num_tokens=query.num_tokens,
        num_experts=query.route_num_experts or query.num_experts,
        top_k=query.top_k,
        logits_dtype=query.route_logits_dtype or "float32",
        score_func=routing.score_func,
        renormalize=routing.renormalize,
        has_correction_bias=routing.has_correction_bias,
        has_image_correction_bias=routing.has_image_correction_bias,
        has_image_mask=routing.has_image_mask,
        has_valid_tokens=routing.has_valid_tokens,
        routed_scaling_factor=routing.routed_scaling_factor,
        logits_row_stride=query.route_num_experts or query.num_experts,
        topk_row_stride=query.top_k,
        ids_row_stride=query.top_k,
        weights_row_stride=query.top_k,
    )


def _lower_caps(
    query: MoeDecodeQuery,
    config: MoeDecodeConfig,
    weight_plan,
    device: torch.device,
) -> TPMoEScratchCaps:
    """One config-to-Caps lowering shared by compilation, sizing and serving."""
    mode = query.quant_mode
    if mode == "multi":
        if config.backend == "w4a16":
            mode = "w4a16"
        else:
            modes = tuple(item for item in weight_plan.quant_modes if item != "w4a16")
            if len(modes) != 1:
                raise ValueError(
                    "prepared multi-recipe MoE requires an explicit backend route"
                )
            mode = modes[0]
    return TPMoEScratchCaps(
        max_tokens=query.num_tokens,
        num_topk=query.top_k,
        device=device,
        weight_plan=weight_plan,
        quant_mode=mode,
        decode_config=config,
        core_token_counts=(query.num_tokens,),
        route_num_experts=query.route_num_experts,
        route_logits_dtype=(
            None
            if query.route_logits_dtype is None
            else getattr(torch, query.route_logits_dtype)
        ),
        apply_router_weight_on_input=query.apply_router_weight_on_input,
        collect_activation_amax=query.collect_activation_amax,
        deterministic_output=query.deterministic_output,
        output_layout=query.output_layout,
        split_fc1_scales=query.split_fc1_scales,
        swiglu_limit=_decode_scalar(query.swiglu_limit),
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        swiglu_alpha=_decode_scalar(query.swiglu_alpha),
        relu2_clamp_scale=_decode_scalar(query.relu2_clamp_scale),
        w4a16_block_size_m=(
            config.w4a16_block_size_m
            if config.w4a16_block_size_m is not None
            else query.w4a16_block_size_m
        ),
        w4a16_fast_math=query.fast_math,
        w4a16_prefill_fused_sum=bool(
            query.controls.get("w4a16_prefill_fused_sum", False)
        ),
        w4a16_fp32_topk_weights=bool(
            query.controls.get("w4a16_fp32_topk_weights", False)
        ),
        trellis_decode_table=str(query.controls.get("trellis_decode_table", "auto")),
        w4a16_small_m_occupancy=int(config.w4a16_small_m_occupancy),
        w4a16_a4_prefill_enabled=bool(
            query.controls.get("w4a16_a4_prefill_enabled", False)
            and query.a4_prefill is not False
        ),
        w4a16_a4_prefill_terms=int(query.controls.get("w4a16_a4_prefill_terms", 1)),
        w4a16_a4_prefill_warps=int(query.controls.get("w4a16_a4_prefill_warps", 8)),
        w4a16_a4_prefill_fused_sum=bool(
            query.controls.get("w4a16_a4_prefill_fused_sum", False)
            and query.a4_prefill is not False
        ),
        w4a16_skip_empty_m_blocks=bool(
            query.controls.get("w4a16_skip_empty_m_blocks", True)
        ),
        exl3_roofline=bool(query.controls.get("exl3_roofline", True)),
        exl3_prefill_mode=str(query.controls.get("exl3_prefill_mode", "w2a16")),
        swiglu_beta=_decode_scalar(query.swiglu_beta),
        prequantized_input=query.prequantized_input,
        reserve_sms=query.reserve_sms,
        skip_zero_scatter=query.skip_zero_scatter,
        nrv2_rescale_scales=query.nrv2_rescale_scales,
        smallm_tokens=(
            _query_smallm_capacity(query) if query.source_format == "trellismx" else 0
        ),
    )


@dataclass(frozen=True)
class _W4A16PrimaryLaunches:
    """Native W4A16 launches for a capacity and its exact direct route."""

    tokens: int
    route_mode: str
    packed: object
    packed_mapped: object
    direct: object | None
    direct_mapped: object | None
    topk_sum: object
    mapped_topk_sum: object
    route_pack: object | None
    native_direct: object | None = None
    a4_prefill: object | None = None
    decode_topk_sum: object | None = None
    decode_mapped_topk_sum: object | None = None
    topk_sum_prefill_min_m: int = 0

    def _select_topk_sum(
        self,
        *,
        tokens: int,
        route_ids_dtype: torch.dtype,
        has_route_map: bool,
    ):
        table = self.mapped_topk_sum if has_route_map else self.topk_sum
        decode_table = (
            self.decode_mapped_topk_sum if has_route_map else self.decode_topk_sum
        )
        if decode_table is not None:
            min_m = self.topk_sum_prefill_min_m
            if min_m <= 0:
                from b12x.moe._shared.kernels.w4a16.kernel.config import (
                    _TOPK_SUM_PREFILL_MIN_M,
                )

                min_m = _TOPK_SUM_PREFILL_MIN_M
            if int(tokens) < min_m:
                table = decode_table
        return table[route_ids_dtype]

    def select_a4(
        self,
        *,
        tokens: int,
        route_ids_dtype: torch.dtype,
        has_route_map: bool,
        activation_amax: object | None,
        apply_router_weight_on_input: bool,
        cache13_bytes: int,
        cache2_bytes: int,
        force: bool | None = None,
        scales_expanded: bool = False,
    ) -> object | None:
        """Select compatible A4 calls, preserving explicit caller precision."""
        launches = self.a4_prefill
        if (
            launches is None
            or force is not True
            or not 0 < int(tokens) <= launches.tokens
            or route_ids_dtype not in (torch.int32, torch.int64)
            or has_route_map
            or activation_amax is not None
            or apply_router_weight_on_input
            or not launches.fits_buffers(tokens, cache13_bytes, cache2_bytes)
        ):
            return None
        return launches

    def select(
        self,
        *,
        tokens: int,
        route_ids_dtype: torch.dtype,
        has_route_map: bool,
        activation_amax: object | None,
    ) -> tuple[object, object, object | None]:
        if not 0 < int(tokens) <= self.tokens:
            raise RuntimeError(
                "W4A16 execution exceeds its prepared capacity: "
                f"requested={int(tokens)}, prepared={self.tokens}"
            )
        if (
            self.native_direct is not None
            and self.route_mode != "packed"
            and not has_route_map
            and activation_amax is None
            and any(
                launch.m == int(tokens) and launch.topk_ids_dtype == route_ids_dtype
                for launch in self.native_direct.small_m_direct_launches
            )
        ):
            return self.native_direct, None, None
        native_direct = (
            int(tokens) == self.tokens
            and self.route_mode != "packed"
            and not has_route_map
            and activation_amax is None
            and any(
                launch.topk_ids_dtype == route_ids_dtype
                for launch in getattr(self.packed, "small_m_direct_launches", ())
            )
        )
        if native_direct:
            return (
                self.packed,
                self._select_topk_sum(
                    tokens=tokens,
                    route_ids_dtype=route_ids_dtype,
                    has_route_map=False,
                ),
                None,
            )
        direct = (
            int(tokens) == self.tokens
            and self.route_mode != "packed"
            and activation_amax is None
            and route_ids_dtype == torch.int32
            and (self.direct_mapped if has_route_map else self.direct) is not None
        )
        if direct:
            return (
                self.direct_mapped if has_route_map else self.direct,
                self._select_topk_sum(
                    tokens=tokens,
                    route_ids_dtype=route_ids_dtype,
                    has_route_map=has_route_map,
                ),
                None,
            )
        if self.route_pack is None:
            raise RuntimeError(
                "prepared W4A16 direct route has no packed-route fallback"
            )
        return (
            self.packed_mapped if has_route_map else self.packed,
            self._select_topk_sum(
                tokens=tokens,
                route_ids_dtype=route_ids_dtype,
                has_route_map=has_route_map,
            ),
            self.route_pack,
        )

    def carriers(self) -> tuple[object, ...]:
        return tuple(
            launcher
            for launcher in (
                self.packed,
                self.packed_mapped,
                self.direct,
                self.direct_mapped,
                *(() if self.topk_sum is None else self.topk_sum.values()),
                *(
                    ()
                    if self.mapped_topk_sum is None
                    else self.mapped_topk_sum.values()
                ),
                *(
                    ()
                    if self.decode_topk_sum is None
                    else self.decode_topk_sum.values()
                ),
                *(
                    ()
                    if self.decode_mapped_topk_sum is None
                    else self.decode_mapped_topk_sum.values()
                ),
                self.native_direct,
                *(() if self.route_pack is None else self.route_pack.carriers()),
                *(() if self.a4_prefill is None else self.a4_prefill.carriers()),
            )
            if launcher is not None
        )

    @property
    def __b12x_dependencies__(self) -> tuple[object, ...]:
        return self.carriers()


def _w4a16_a4_prefill_fused_topk_sum(caps) -> bool:
    """Resolve whether A4 prefill FC2 fuses weighted BF16x2 scatter-add."""
    return bool(
        caps.w4a16_a4_prefill_fused_sum
        and caps.deterministic_output is False
        and not caps.w4a16_fp32_topk_weights
    )


def _w4a16_primary_launches(scratch, caps) -> _W4A16PrimaryLaunches:
    """Compile capacity launches and exact direct routing from metadata.

    This intentionally uses only immutable declaration metadata and compiler
    fake descriptors.  It must stay independent of caller scratch, routes, and
    bound expert tensors so compile admission never relies on a representative
    GPU invocation.
    """
    from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
    from b12x.moe._shared.kernels.w4a16.kernel.config import (
        _DEFAULT_MAX_SHARED_MEM,
        _MAX_DIRECT_TOPK_ROUTE_M,
        _TOPK_SUM_PREFILL_MIN_M,
        _W4A16_SMALL_M_DIRECT_MAX_M,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.types import (
        W4A16SmallMDirectCompileResult,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.direct_launch import (
        _compile_w4a16_small_m_direct,
        _small_m_direct_supported,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import (
        compile_w4a16_fused_moe,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum import (
        _select_w4a16_topk_sum_vec8_tiles_h,
    )
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import compile_w4a16_topk_sum
    from b12x.moe._shared.kernels.w4a16.route_pack import (
        compile_w4a16_route_pack_launches,
    )

    core = scratch._core_workspace_plan
    if core.full_rotation or core.projection_mixed_trellis:
        raise RuntimeError("standard W4A16 compiler adapter received a Trellis plan")
    tokens = int(scratch.launch_plan.max_tokens_per_launch)
    weight_layout = caps.w4a16_weight_layout or "packed"
    scale_format = caps.w4a16_scale_format or "e4m3_k16"
    if weight_layout not in {
        "packed",
        "modelopt",
        "iq2_xs",
        "iq2_xxs",
        "q8_0",
        "nrv1",
        "nrv2",
    }:
        raise ValueError(f"unsupported standard W4A16 weight layout {weight_layout!r}")
    element_dtype = "bf16" if core.dtype == torch.bfloat16 else "fp16"
    w13_layout = caps.w13_layout if weight_layout == "modelopt" else "packed"
    route_block = core.route_block_size_m
    if route_block is None:
        from b12x.moe._shared.kernels.w4a16.host import select_route_block_size_m

        route_block = select_route_block_size_m(tokens, core.num_topk, core.route_E)
    _, _, packed_blocks = route_pack_capacity(
        tokens * core.num_topk,
        int(route_block),
        core.route_E,
        topk=core.num_topk,
    )
    with torch.cuda.device(core.device):
        props = torch.cuda.get_device_properties(core.device)
        active_sms = get_active_sm_count(core.device)
        effective_sms = effective_cooperative_sms(
            core.device,
            caps.reserve_sms,
            available_sms=active_sms,
        )
        native_direct = None
        native_tokens = int(caps.max_tokens)
        native_args = dict(
            hidden_size=core.k,
            intermediate_size=core.n,
            num_experts=core.weight_E,
            topk=core.num_topk,
            activation=core.activation,
            swiglu_limit=core.swiglu_limit,
            swiglu_clamp_after_silu=core.swiglu_clamp_after_silu,
            swiglu_alpha=core.swiglu_alpha,
            swiglu_beta=core.swiglu_beta,
            scale_format=scale_format,
            w13_layout=w13_layout,
        )
        if (
            caps.decode_config.w4a16_route_mode != "packed"
            and not caps.collect_activation_amax
            and _small_m_direct_supported(
                **native_args,
                m=native_tokens,
                apply_router_weight_on_input=caps.apply_router_weight_on_input,
                element_dtype=element_dtype,
                weight_layout=weight_layout,
            )
        ):
            split = caps.decode_config.w4a16_direct_schedule == "split"
            launches = tuple(
                _compile_w4a16_small_m_direct(
                    **native_args,
                    m=m,
                    fast_math=caps.w4a16_fast_math,
                    topk_ids_dtype=ids_dtype,
                    device=core.device,
                    compile_time_phase=1 if split else 0,
                    reserve_sms=caps.reserve_sms,
                )
                for m in range(1, native_tokens + 1)
                for ids_dtype in (torch.int32, torch.int64)
            )
            fc2_launches = (
                tuple(
                    _compile_w4a16_small_m_direct(
                        **native_args,
                        m=m,
                        fast_math=caps.w4a16_fast_math,
                        topk_ids_dtype=ids_dtype,
                        device=core.device,
                        compile_time_phase=3,
                        reserve_sms=caps.reserve_sms,
                    )
                    for m in range(1, native_tokens + 1)
                    for ids_dtype in (torch.int32, torch.int64)
                )
                if split
                else ()
            )
            native_direct = attach_programs(
                W4A16SmallMDirectCompileResult(
                    int(route_block), launches, fc2_launches
                ),
                *(launch.compiled for launch in (*launches, *fc2_launches)),
            )
            # Native micro kernels support K16 tails outside the generic tile grid.
            if scale_format == "e4m3_k16" and core.n % 64:
                return _W4A16PrimaryLaunches(
                    tokens=int(caps.max_tokens),
                    route_mode=caps.decode_config.w4a16_route_mode or "auto",
                    packed=None,
                    packed_mapped=None,
                    direct=None,
                    direct_mapped=None,
                    topk_sum=None,
                    mapped_topk_sum=None,
                    route_pack=None,
                    native_direct=native_direct,
                )
        compiler_args = dict(
            size_m=tokens,
            hidden_size=core.k,
            intermediate_size=core.n,
            direct_token_capacity=int(caps.max_tokens),
            num_experts=core.weight_E,
            top_k=core.num_topk,
            activation=core.activation,
            apply_router_weight_on_input=caps.apply_router_weight_on_input,
            moe_block_size=int(route_block),
            element_dtype=element_dtype,
            fast_math=caps.w4a16_fast_math,
            sms=active_sms,
            max_shared_mem=int(
                getattr(props, "shared_memory_per_block_optin", _DEFAULT_MAX_SHARED_MEM)
            ),
            swiglu_limit=core.swiglu_limit,
            swiglu_clamp_after_silu=core.swiglu_clamp_after_silu,
            swiglu_alpha=core.swiglu_alpha,
            swiglu_beta=core.swiglu_beta,
            weight_layout=weight_layout,
            scale_format=scale_format,
            w13_layout=w13_layout,
            force_tile_config=caps.decode_config.w4a16_tile_config,
            csf_inline_scales=caps.decode_config.csf_inline_scales,
            pipeline_stages=caps.decode_config.w4a16_pipeline_stages,
            fc1_pipeline_stages=caps.decode_config.w4a16_fc1_pipeline_stages,
            skip_empty_m_blocks=caps.w4a16_skip_empty_m_blocks,
            small_m_occupancy=caps.w4a16_small_m_occupancy,
            reserve_sms=caps.reserve_sms,
        )
        split_packed = caps.decode_config.w4a16_packed_schedule == "split"
        fc2_tile_k_sel = (
            caps.decode_config.w4a16_tile_config[2]
            if caps.decode_config.w4a16_tile_config is not None
            else 128
        )
        fc2_k_tiles_sel = (
            core.n // fc2_tile_k_sel if core.n % fc2_tile_k_sel == 0 else 0
        )
        split_fused_sum_ok = bool(
            split_packed
            and weight_layout in ("nrv1", "nrv2")
            and int(route_block) == 8
            and caps.output_layout != "routes"
            and not caps.collect_activation_amax
            and not core.prefill_fused_sum_fp32
            and fc2_k_tiles_sel >= 8
            and fc2_k_tiles_sel % 2 == 0
            and int(tokens) * int(core.num_topk) * int(core.k)
            <= int(active_sms) * 4 * 8 * 256
        )
        split_pdl_ok = bool(
            split_packed
            and weight_layout in ("nrv1", "nrv2")
            and sm120_consumer_pdl_enabled(core.device, default=True)
        )
        packed = compile_w4a16_fused_moe(
            **compiler_args,
            split_projections=split_packed,
            split_fused_sum=split_fused_sum_ok,
            use_pdl=split_pdl_ok,
            zero_fc2_output=False,
            max_m_blocks=packed_blocks,
            prefill_fused_sum_fp32=core.prefill_fused_sum_fp32,
        )
        packed_mapped = compile_w4a16_fused_moe(
            **compiler_args,
            split_projections=caps.decode_config.w4a16_packed_schedule == "split",
            zero_fc2_output=True,
            max_m_blocks=packed_blocks,
            prefill_fused_sum_fp32=core.prefill_fused_sum_fp32,
        )
        direct = direct_mapped = None
        if weight_layout in (*BLOCK_CODECS, "nrv1", "nrv2"):
            if (
                caps.decode_config.w4a16_route_mode != "packed"
                and tokens <= 8
                and core.activation in {"silu", "relu2"}
                and not caps.deterministic_output
                and not caps.collect_activation_amax
                and not caps.apply_router_weight_on_input
            ):
                decode_args = {**compiler_args, "moe_block_size": 8}
                direct = compile_w4a16_fused_moe(
                    **decode_args,
                    zero_fc2_output=False,
                    max_m_blocks=tokens * core.num_topk,
                    direct_topk_routes=True,
                    tc_decode_fused_sum=True,
                )
                direct_mapped = compile_w4a16_fused_moe(
                    **decode_args,
                    zero_fc2_output=False,
                    max_m_blocks=tokens * core.num_topk,
                    direct_topk_routes=True,
                    use_expert_map=True,
                    tc_decode_fused_sum=True,
                )
        elif weight_layout == "packed":
            if tokens <= _MAX_DIRECT_TOPK_ROUTE_M:
                direct = compile_w4a16_fused_moe(
                    **compiler_args,
                    zero_fc2_output=False,
                    max_m_blocks=tokens * core.num_topk,
                    direct_topk_routes=True,
                )
            if tokens <= _W4A16_SMALL_M_DIRECT_MAX_M:
                direct_mapped = compile_w4a16_fused_moe(
                    **compiler_args,
                    zero_fc2_output=False,
                    max_m_blocks=tokens * core.num_topk,
                    direct_topk_routes=True,
                    use_expert_map=True,
                )
        topk_sum = MappingProxyType(
            {
                dtype: compile_w4a16_topk_sum(
                    m=tokens,
                    topk=core.num_topk,
                    hidden_size=core.k,
                    element_dtype=element_dtype,
                    route_ids_dtype=dtype,
                )
                for dtype in (torch.int32, torch.int64)
            }
        )
        mapped_topk_sum = MappingProxyType(
            {
                dtype: compile_w4a16_topk_sum(
                    m=tokens,
                    topk=core.num_topk,
                    hidden_size=core.k,
                    element_dtype=element_dtype,
                    num_experts=core.weight_E,
                    route_num_experts=caps.route_num_experts or core.weight_E,
                    route_ids_dtype=dtype,
                    use_expert_map=True,
                )
                for dtype in (torch.int32, torch.int64)
            }
        )
        decode_topk_sum = None
        decode_mapped_topk_sum = None
        if _select_w4a16_topk_sum_vec8_tiles_h(
            m=tokens,
            topk=core.num_topk,
            hidden_size=core.k,
        ) != _select_w4a16_topk_sum_vec8_tiles_h(
            m=1,
            topk=core.num_topk,
            hidden_size=core.k,
        ):
            decode_topk_sum = MappingProxyType(
                {
                    dtype: compile_w4a16_topk_sum(
                        m=1,
                        topk=core.num_topk,
                        hidden_size=core.k,
                        element_dtype=element_dtype,
                        route_ids_dtype=dtype,
                    )
                    for dtype in (torch.int32, torch.int64)
                }
            )
            decode_mapped_topk_sum = MappingProxyType(
                {
                    dtype: compile_w4a16_topk_sum(
                        m=1,
                        topk=core.num_topk,
                        hidden_size=core.k,
                        element_dtype=element_dtype,
                        num_experts=core.weight_E,
                        route_num_experts=caps.route_num_experts or core.weight_E,
                        route_ids_dtype=dtype,
                        use_expert_map=True,
                    )
                    for dtype in (torch.int32, torch.int64)
                }
            )
        route_pack = compile_w4a16_route_pack_launches(
            tokens=tokens,
            topk=core.num_topk,
            block_size=int(route_block),
            num_experts=core.route_E,
            ordinal=core.device.index,
        )
        a4_prefill = None
        from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
            a4_prefill_block_m,
            a4_prefill_supported,
            compile_w4a16_a4_prefill,
        )

        if (
            caps.w4a16_a4_prefill_enabled
            and core.route_E == core.weight_E
            and not caps.apply_router_weight_on_input
            and a4_prefill_supported(
                prepared_layout=weight_layout,
                scale_format=scale_format,
                activation=core.activation,
                swiglu_limit=core.swiglu_limit,
                dtype=core.dtype,
                hidden_size=core.k,
                intermediate_size=core.n,
            )
        ):
            a4_args = dict(
                tokens=tokens,
                topk=core.num_topk,
                hidden_size=core.k,
                intermediate_size=core.n,
                num_experts=core.weight_E,
                sms=effective_sms,
                ordinal=core.device.index,
                fast_math=bool(caps.w4a16_fast_math),
                terms=caps.w4a16_a4_prefill_terms,
                warps=caps.w4a16_a4_prefill_warps,
                activation=core.activation,
                swiglu_limit=core.swiglu_limit,
                swiglu_clamp_after_silu=core.swiglu_clamp_after_silu,
                block_m=a4_prefill_block_m(tokens, core.num_topk, core.weight_E),
                csf_inline_scales=bool(
                    caps.weight_plan.csf_inline_scales
                    and caps.decode_config.csf_inline_scales
                ),
                max_shared_mem=int(
                    getattr(
                        props, "shared_memory_per_block_optin", _DEFAULT_MAX_SHARED_MEM
                    )
                ),
                fused_topk_sum=_w4a16_a4_prefill_fused_topk_sum(caps),
            )
            a4_prefill = compile_w4a16_a4_prefill(
                **a4_args,
            )
    # Direct routing requires exact M; packed routing accepts live M up to capacity.
    return _W4A16PrimaryLaunches(
        tokens=int(caps.max_tokens),
        route_mode=caps.decode_config.w4a16_route_mode or "auto",
        packed=packed,
        packed_mapped=packed_mapped,
        direct=direct,
        direct_mapped=direct_mapped,
        topk_sum=topk_sum,
        mapped_topk_sum=mapped_topk_sum,
        route_pack=route_pack,
        native_direct=native_direct,
        a4_prefill=a4_prefill,
        decode_topk_sum=decode_topk_sum,
        decode_mapped_topk_sum=decode_mapped_topk_sum,
        topk_sum_prefill_min_m=_TOPK_SUM_PREFILL_MIN_M,
    )


def _dynamic_program_arguments(plan, caps) -> dict[str, object]:
    """Derive the dynamic compiler ABI from the same native metadata as launch.

    The runtime does not use ``execution.weight_layout`` to decide whether
    W4A8 has its prepared operands: it receives the canonical prepared payload.
    A dynamic W4A8 declaration is valid only when the weight plan declares that
    payload, including the Trellis representation.  Keep this lowering beside
    the metadata compiler adapter so its program identity follows the real
    launch ABI rather than an execution-planner proxy.
    """
    from . import _impl

    quant_mode = plan.quant_mode
    prepared_w4a8 = (
        quant_mode == "w4a8_mx"
        and caps.weight_plan.required_weight_layout(quant_mode) is not None
    )
    logical_n = plan.n
    n = logical_n
    n64_repacked = bool(
        prepared_w4a8
        and caps.weight_plan.source_format == "fp4_e8m0_k32"
        and int(n) % 128 == 64
        and _impl.is_gated_moe_activation(plan.activation)
    )
    if prepared_w4a8 and int(n) % 128 != 0 and not n64_repacked:
        n = _impl._dynamic_kernel_intermediate_size(n, quant_mode)
    tile_m = plan.execution.tile_m
    if tile_m is None:
        raise RuntimeError("dynamic MoE plan is missing its planned tile M")
    direct_routing = bool(
        (quant_mode != "w4a8_mx" or prepared_w4a8)
        and _impl._dynamic_direct_routing_selected(
            route_mode=plan.decode_config.dynamic_route_mode or "grouped",
            quant_mode=quant_mode,
            activation=plan.activation,
            routed_rows=plan.routed_rows,
            num_experts=plan.weight_E,
            n=n,
            deterministic_output=plan.deterministic_output,
            planned_tile_m=tile_m,
        )
    )
    external_route_plan = bool(
        _impl._dynamic_external_route_plan_supported(
            quant_mode=quant_mode,
            activation=plan.activation,
            routed_rows=plan.routed_rows,
            planned_tile_m=tile_m,
            dynamic_route_mode="direct" if direct_routing else "grouped",
            deterministic_output=plan.deterministic_output,
            w4a8_n64_repacked=n64_repacked,
            prequantized_input=bool(caps.prequantized_input),
        )
        and _impl._env_flag(
            _impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_ENV,
            default=plan.decode_config.route_planner == "triton",
        )
    )
    share_input = plan.decode_config.nvfp4_share_input
    if prepared_w4a8:
        dense = _impl._w4a8_dynamic_dense_candidate(
            quant_mode=quant_mode,
            activation=plan.activation,
            routed_rows=plan.routed_rows,
            num_experts=plan.weight_E,
            k=plan.k,
            n=logical_n,
            deterministic_output=plan.deterministic_output,
            planned_tile_m=tile_m,
        )
        decode = _impl._w4a8_dynamic_decode_candidate(
            quant_mode=quant_mode,
            activation=plan.activation,
            routed_rows=plan.routed_rows,
            num_experts=plan.weight_E,
            n=logical_n,
            deterministic_output=plan.deterministic_output,
            planned_tile_m=tile_m,
        )
        share_input = _impl._env_flag(
            _impl._DYNAMIC_W4A8_SHARE_INPUT_ENV,
            default=dense or decode,
        )
    packed_m32 = bool(getattr(plan.decode_config, "packed_m32", False))
    split_phase_pdl = bool(getattr(plan.decode_config, "split_phase_pdl", False))
    csf_inline_scales = bool(
        caps.weight_plan.csf_inline_scales and plan.decode_config.csf_inline_scales
    )
    csf_inline_phase2 = False
    if (
        caps.weight_plan.csf_inline_scales
        and not csf_inline_scales
        and getattr(plan.decode_config, "csf_inline_phase2", False)
        and prepared_w4a8
        and (caps.weight_plan.trellis_bits or 0) == 0
        and _impl._w4a8_asym_csf_phase2_core_eligible(
            quant_mode=quant_mode,
            source_format=caps.weight_plan.source_format,
            activation=plan.activation,
            tile_m=tile_m,
        )
    ):
        if (
            int(tile_m) in {64, 128} or (int(tile_m) == 32 and packed_m32)
        ) and not n64_repacked:
            exact_m = plan.routed_rows // plan.num_topk
            csf_inline_phase2 = bool(
                _impl._w4a8_dynamic_materialized_enabled(
                    quant_mode=quant_mode,
                    activation=plan.activation,
                    num_tokens=exact_m,
                    routed_rows=plan.routed_rows,
                    num_experts=plan.weight_E,
                    k=plan.k,
                    n=n,
                    w4a8_repacked=True,
                    share_input_across_experts=share_input,
                    deterministic_output=plan.deterministic_output,
                    planned_tile_m=tile_m,
                )
            )
        else:
            csf_inline_phase2 = True
    return {
        "raw_routes": caps.output_layout == "routes",
        "n": n,
        "nrv2": caps.weight_plan.source_format == "nrv2" and quant_mode == "nvfp4",
        "nrv2_rescale_scales": bool(
            caps.nrv2_rescale_scales
            and caps.weight_plan.source_format == "nrv2"
            and quant_mode == "nvfp4"
        ),
        "fp32_atomic_output": caps.output_layout != "routes"
        and _impl._m1_fp32_atomic_eligible(
            plan.implementation,
            quant_mode,
            plan.activation,
            caps.weight_plan.source_format,
            plan.routed_rows,
            plan.num_topk,
            plan.deterministic_output,
            plan.decode_config.nvfp4_materialize_intermediate,
        ),
        "w4a8_repacked": prepared_w4a8,
        "w4a8_n64_repacked": n64_repacked,
        "direct_routing": direct_routing,
        "external_route_plan": external_route_plan,
        "share_input_across_experts": share_input,
        "prequantized_input": bool(caps.prequantized_input),
        "planned_tile_m": tile_m,
        "mma_warps": plan.decode_config.dynamic_mma_warps,
        "materialized_fc1_cta_budget": plan.decode_config.materialized_fc1_cta_budget,
        "csf_inline_scales": csf_inline_scales,
        "csf_inline_phase2": csf_inline_phase2,
        "split_phase_pdl": split_phase_pdl,
        "packed_m32": packed_m32,
        "w4a8_p1_group_n": int(getattr(plan.decode_config, "w4a8_p1_group_n", 12)),
        "w4a8_p2_group_n": int(getattr(plan.decode_config, "w4a8_p2_group_n", 8)),
    }


def _dynamic_plan_materializes_intermediate(plan, caps, dynamic) -> bool:
    """Return True when a prepared dynamic MoE plan materializes intermediates.

    Mirrors ``_impl._get_dynamic_kernel`` and ``_impl._launch_dynamic_flat`` so
    preparation and runtime always agree (in particular, ``raw_routes`` forces
    non-N64 plans onto the monolithic path).
    """
    from . import _impl

    exact_m = plan.routed_rows // plan.num_topk
    materialize = not dynamic["raw_routes"] and (
        _impl._w4a8_dynamic_materialized_enabled(
            quant_mode=plan.quant_mode,
            activation=plan.activation,
            num_tokens=exact_m,
            routed_rows=plan.routed_rows,
            num_experts=plan.weight_E,
            k=plan.k,
            n=dynamic["n"],
            w4a8_repacked=dynamic["w4a8_repacked"],
            share_input_across_experts=dynamic["share_input_across_experts"],
            deterministic_output=plan.deterministic_output,
            planned_tile_m=dynamic["planned_tile_m"],
        )
        or (
            plan.quant_mode == "nvfp4"
            and plan.decode_config.nvfp4_materialize_intermediate
        )
    )
    return bool(materialize or dynamic["w4a8_n64_repacked"])


def _plan_uses_split_materialized_dynamic(plan, caps) -> bool:
    """Return True when a prepared dynamic MoE plan uses split-materialized phases."""
    from . import _impl

    if plan.implementation != "dynamic":
        return False
    dynamic = _dynamic_program_arguments(plan, caps)
    materialize = _dynamic_plan_materializes_intermediate(plan, caps, dynamic)
    selected_tile_m = _impl._select_dynamic_tile_mn(
        plan.routed_rows,
        dynamic["n"],
        plan.quant_mode,
        num_experts=plan.weight_E,
        activation=plan.activation,
        planned_tile_m=dynamic["planned_tile_m"],
    )[0]
    return _impl._dynamic_uses_split_materialized(
        quant_mode=plan.quant_mode,
        w4a8_repacked=dynamic["w4a8_repacked"],
        w4a8_n64_repacked=dynamic["w4a8_n64_repacked"],
        materialize_intermediate=materialize,
        tile_m=selected_tile_m,
        w4a8_packed_m32=bool(dynamic.get("packed_m32", False)),
    )


def _plan_uses_asym_csf_phase2(plan, caps) -> bool:
    """Return True when a prepared dynamic MoE plan uses asymmetric Phase-2 inline CSF."""
    if plan.implementation != "dynamic":
        return False
    return bool(_dynamic_program_arguments(plan, caps)["csf_inline_phase2"])


def _plan_shares_csf_sfb(plan, caps) -> bool:
    """Return True when a prepared dynamic MoE plan supports sequential CSF SFB sharing."""
    from . import _impl

    if (
        not _impl.moe_share_csf_sfb_enabled()
        or plan.implementation != "dynamic"
        or plan.decode_config.csf_inline_scales
        or _plan_uses_asym_csf_phase2(plan, caps)
    ):
        return False
    return _plan_uses_split_materialized_dynamic(plan, caps)


@dataclass(frozen=True)
class _CompactLaunches:
    kernels: object
    quantize: object


@dataclass(frozen=True)
class _Nvfp4DecodeTcLaunches:
    kernels: object


def _nvfp4_decode_tc_launches(plan, caps):
    if not (
        plan.implementation == "micro"
        and plan.quant_mode == "nvfp4"
        and plan.decode_config.nvfp4_decode_tc
    ):
        return None
    from b12x.moe._shared.kernels.nvfp4_decode_tc import compile_nvfp4_decode_tc

    m = plan.max_rows // plan.num_topk
    ordinal = plan.device.index
    kernels = {
        dtype: compile_nvfp4_decode_tc(
            m=m,
            k=plan.k,
            inter=plan.n,
            top_k=plan.num_topk,
            num_experts=plan.weight_E,
            ids_dtype=dtype,
            weights_dtype=torch.float32,
            activation=plan.activation,
            # `_get_weight_views` normalizes gate-first (`w31`) storage into kernel-native `w13` order in place.
            w13_layout="w13",
            per_expert_a1=True,
            per_expert_a2=True,
            swiglu_limit=plan.swiglu_limit,
            swiglu_clamp_after_silu=plan.swiglu_clamp_after_silu,
            swiglu_alpha=plan.swiglu_alpha,
            swiglu_beta=plan.swiglu_beta,
            fast_math=bool(caps.w4a16_fast_math),
            use_slot_map=False,
            csf_inline_scales=bool(
                caps.weight_plan.csf_inline_scales
                and plan.decode_config.csf_inline_scales
            ),
            device_ordinal=ordinal,
            chunk_groups=plan.decode_config.nvfp4_decode_tc_chunk_groups,
            fc1_warps=plan.decode_config.nvfp4_decode_tc_fc1_warps,
        )
        for dtype in (torch.int32, torch.int64)
    }
    flat_progs = tuple(prog for bundle in kernels.values() for prog in bundle)
    return attach_programs(
        _Nvfp4DecodeTcLaunches(MappingProxyType(kernels)),
        *flat_progs,
    )


def _compact_launches(
    plan,
    caps,
    *,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
):
    if not (
        plan.implementation == "micro"
        and plan.quant_mode == "w4a8_mx"
        and caps.weight_plan.source_format == "fp4_e8m0_k32"
        and plan.n % 128 == 64
        and plan.activation == "silu"
    ):
        return None
    from b12x._lib.quant.mxfp8_rows import (
        _get_compiled_mxfp8_rows_quant,
        mxfp8_rows_quant_launch_options,
    )
    from b12x.moe._shared.kernels.w4a8_compact_micro import (
        _compiled_direct_w4a8_compact,
    )

    m = plan.max_rows // plan.num_topk
    ordinal = plan.device.index
    sms = get_active_sm_count(plan.device)
    subgroup, threads = mxfp8_rows_quant_launch_options(m, "linear")
    quantize = _get_compiled_mxfp8_rows_quant(
        plan.k,
        torch.bfloat16,
        subgroup,
        threads,
        "linear",
        device_ordinal=ordinal,
        sm_count=sms,
    )
    kernels = {
        dtype: _compiled_direct_w4a8_compact(
            ordinal,
            m,
            plan.num_topk,
            plan.k,
            plan.n,
            plan.weight_E,
            dtype,
            plan.weight_E,
            plan.weight_E,
            plan.swiglu_limit,
            caps.w4a16_fast_math,
            plan.decode_config.micro_fc1_tile_n,
            bool(
                caps.weight_plan.csf_inline_scales
                and plan.decode_config.csf_inline_scales
            ),
            plan.decode_config.micro_fc1_max_copy_groups,
            plan.decode_config.compact_fuse_input_quantization,
            plan.decode_config.micro_fc1_pipeline_stages,
            coalesced=plan.decode_config.micro_fc1_coalesced,
            weight_pack=w4a8_weight_pack,
        )
        for dtype in (torch.int32, torch.int64)
    }
    return attach_programs(
        _CompactLaunches(
            MappingProxyType(kernels),
            quantize,
        ),
        tuple(kernels.values()),
        quantize,
    )


def _trellis_kernel_options(plan) -> tuple[str | None, bool, bool]:
    """Codebook and coupled-boundary flags the routed kernel must be built with.

    ``plan.trellis_codebook`` is validated against the source format when the
    plan is built; this helper hands it to the kernel constructor. A
    ``trellismx`` plan whose kernel is built with the default ``lut_e4m3``
    codebook silently decodes the procedural-NPK payload through the LUT table
    instead of crashing.

    The two coupled-boundary flags follow the same source format, because
    ``coupled-h512-h128-suh-svh-v1`` is what ``trellismx`` means: the
    intermediate-axis Hadamards must normalize with a correctly-rounded
    ``div.rn.f32`` (``trellis_exact_hadamard``) and the staging between the last
    H128 and the E4M3 quantizer must stay FP32 (``trellis_fp32_boundary``).

    Returns ``(codebook, exact_hadamard, fp32_boundary)``.  A ``trellismx``
    plan that declares any other codebook raises here rather than compiling a
    kernel that would decode the wrong way.
    """

    codebook = getattr(plan, "trellis_codebook", None)
    source_format = str(getattr(plan, "source_format", "") or "").lower()
    if not source_format:
        # The dynamic branch receives a ``TPMoEPlan`` (the execution plan), which
        # carries no source format of its own: it is on the ``MoESpec`` it was
        # lowered from. Without this the trellismx codebook never reaches the
        # kernel constructor, procedural_npk takes the m<=16 materialized
        # branch of _w4a8_dynamic_materialized_enabled and the M=1 plan cannot
        # be built at all.
        spec = getattr(plan, "spec", None)
        source_format = str(getattr(spec, "source_format", "") or "").lower()
    if source_format != "trellismx":
        return codebook, False, False
    if codebook not in (None, PROCEDURAL_NPK):
        raise ValueError(
            "trellismx requires trellis_codebook="
            f"{PROCEDURAL_NPK!r}; the plan declares {codebook!r}"
        )
    return PROCEDURAL_NPK, True, True


def _clamped_relu2_options(plan) -> dict[str, float]:
    relu2_clamp_scale = getattr(plan, "relu2_clamp_scale", None)
    return (
        {"relu2_clamp_scale": relu2_clamp_scale}
        if relu2_clamp_scale is not None
        else {}
    )


def _program_carriers(
    scratch,
    caps,
    w4a16_launches: _W4A16PrimaryLaunches | None = None,
    *,
    compact_launches=None,
    nvfp4_decode_tc_launches=None,
    input_scale_count: int,
    intermediate_scale_count: int,
    w4a8_weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK,
):
    """Return every real launch carrier required by the selected native branch."""
    from . import _impl

    launches = [item[-1] for item in scratch._prewarmed_fused_launches]
    launches.extend(item[-1] for item in scratch._prewarmed_topk_sum_launches)
    launches.extend(item[-1] for item in scratch._mixed_trellis_launches)
    if getattr(scratch, "_exl3_roofline_launches", None) is not None:
        launches.extend(scratch._exl3_roofline_launches.carriers())
    if scratch._prewarmed_route_pack_launches is not None:
        launches.extend(scratch._prewarmed_route_pack_launches.carriers())
    plan = scratch.launch_plan
    clamped_relu2_options = _clamped_relu2_options(plan)
    if plan.implementation == "w4a16" and not scratch.full_rotation:
        launches.extend(
            (w4a16_launches or _w4a16_primary_launches(scratch, caps)).carriers()
        )
    elif plan.implementation == "micro":
        # The micro backend has neither a procedural-NPK arm nor a coupled
        # boundary, so it must never serve a trellismx plan: it would run
        # the payload through the default decode and return a silent wrong
        # answer. Refuse before compiling anything.
        micro_codebook, micro_exact, micro_fp32 = _trellis_kernel_options(plan)
        if micro_exact or micro_fp32 or micro_codebook == PROCEDURAL_NPK:
            raise ValueError(
                "the micro backend cannot serve a trellismx plan: it has no "
                "procedural_npk decode arm and no coupled "
                "h512/h128/suh/svh boundary. Select backend='dynamic'."
            )
        if nvfp4_decode_tc_launches is not None:
            launches.append(nvfp4_decode_tc_launches)
            return tuple(launches)
        compact = compact_launches
        if compact is not None:
            launches.append(compact)
            return tuple(launches)
        # Tiny W4A8-MX dispatch does not enter _get_micro_kernel: it always
        # resolves both integer ID ABIs for the paired tiny-decode phases.
        # Its layout is fixed by the same canonical weight plan that owns the
        # materialized payload, not by a guessed kernel-layout spelling.
        if (
            plan.quant_mode == "w4a8_mx"
            and caps.weight_plan.w4a8_weight_layout != "trellis_t256"
        ):
            for dtype in (torch.int32, torch.int64):
                launches.extend(
                    _impl._get_tiny_decode_kernel(
                        plan.weight_E,
                        plan.max_tokens_per_launch,
                        plan.k,
                        plan.n,
                        plan.num_topk,
                        device=plan.device,
                        topk_ids_dtype=dtype,
                        activation=plan.activation,
                        swiglu_limit=plan.swiglu_limit,
                        weight_pack=w4a8_weight_pack,
                        **clamped_relu2_options,
                    )
                )
        else:
            weight_layout = (
                caps.weight_plan.w4a8_weight_layout
                if plan.quant_mode == "w4a8_mx"
                else caps.w4a16_weight_layout
            )
            single_token = plan.max_tokens_per_launch == 1
            share_expert_scales = (
                plan.activation in ("relu2", "silu")
                and input_scale_count == 1
                and intermediate_scale_count == 1
            )
            share_input_options = (
                (False, True)
                if (
                    plan.activation in ("relu2", "silu")
                    and single_token
                    and input_scale_count == 1
                )
                else (False,)
            )
            for dtype in (torch.int32, torch.int64):
                for share_input in share_input_options:
                    launch, _ = _impl._get_micro_kernel(
                        plan.weight_E,
                        plan.max_tokens_per_launch,
                        plan.k,
                        plan.n,
                        plan.num_topk,
                        topk_ids_dtype=dtype,
                        fast_math=caps.w4a16_fast_math,
                        share_input_across_experts=share_input,
                        share_expert_scales=share_expert_scales,
                        single_token=single_token,
                        activation=plan.activation,
                        device=plan.device,
                        quant_mode=plan.quant_mode,
                        swiglu_limit=plan.swiglu_limit,
                        swiglu_clamp_after_silu=plan.swiglu_clamp_after_silu,
                        swiglu_alpha=plan.swiglu_alpha,
                        swiglu_beta=plan.swiglu_beta,
                        weight_layout=weight_layout,
                        nrv2_rescale_scales=bool(
                            caps.nrv2_rescale_scales
                            and weight_layout == "nrv2"
                            and plan.quant_mode == "nvfp4"
                        ),
                        trellis_bits=caps.weight_plan.trellis_bits or 0,
                        trellis_intermediate_hadamard=caps.weight_plan.intermediate_hadamard,
                        reserve_sms=caps.reserve_sms,
                        **clamped_relu2_options,
                    )
                    launches.append(launch)
    elif plan.implementation == "dynamic":
        exact_m = plan.routed_rows // plan.num_topk
        dynamic = _dynamic_program_arguments(plan, caps)
        trellis_codebook, exact_hadamard, fp32_boundary = _trellis_kernel_options(plan)
        trellis_options = {}
        if trellis_codebook is not None:
            trellis_options["trellis_codebook"] = trellis_codebook
        if exact_hadamard:
            trellis_options["trellis_exact_hadamard"] = True
        if fp32_boundary:
            trellis_options["trellis_fp32_boundary"] = True
        if trellis_codebook == PROCEDURAL_NPK and _impl._TRELLISMX_PRE_QUANTIZED_A:
            # The A operands come from the fused boundary, not from the
            # kernel its run launches.
            trellis_options["trellis_pre_quantized_a"] = True
        w4a8_dynamic_options = {}
        if dynamic.get("split_phase_pdl", False):
            w4a8_dynamic_options["split_phase_pdl"] = True
        if dynamic.get("packed_m32", False):
            w4a8_dynamic_options["packed_m32"] = True
        if int(dynamic.get("w4a8_p1_group_n", 12)) != 12:
            w4a8_dynamic_options["w4a8_p1_group_n"] = int(dynamic["w4a8_p1_group_n"])
        if int(dynamic.get("w4a8_p2_group_n", 8)) != 8:
            w4a8_dynamic_options["w4a8_p2_group_n"] = int(dynamic["w4a8_p2_group_n"])
        if (
            w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK
            and dynamic["w4a8_repacked"]
            and not (caps.weight_plan.trellis_bits or 0)
        ):
            w4a8_dynamic_options["w4a8_weight_pack"] = w4a8_weight_pack
        for dtype in (torch.int32, torch.int64):
            launch, _ = _impl._get_dynamic_kernel(
                plan.weight_E,
                exact_m,
                plan.k,
                dynamic["n"],
                plan.num_topk,
                plan.max_rows,
                topk_ids_dtype=dtype,
                fast_math=caps.w4a16_fast_math,
                activation=plan.activation,
                quant_mode=plan.quant_mode,
                w4a8_repacked=dynamic["w4a8_repacked"],
                w4a8_n64_repacked=dynamic["w4a8_n64_repacked"],
                nvfp4_materialize_intermediate=plan.decode_config.nvfp4_materialize_intermediate,
                csf_inline_scales=dynamic["csf_inline_scales"],
                csf_inline_phase2=dynamic.get("csf_inline_phase2", False),
                separate_w13_halves=(
                    _impl._nvfp4_uses_separate_w13_halves(
                        plan.quant_mode,
                        plan.activation,
                        dynamic["n"],
                        csf_inline_scales=caps.weight_plan.csf_inline_scales,
                    )
                    if plan.quant_mode == "nvfp4"
                    else None
                ),
                nrv2=dynamic["nrv2"],
                nrv2_rescale_scales=dynamic["nrv2_rescale_scales"],
                fp32_atomic_output=dynamic["fp32_atomic_output"],
                direct_routing=dynamic["direct_routing"],
                external_route_plan=dynamic["external_route_plan"],
                share_input_across_experts=dynamic["share_input_across_experts"],
                prequantized_input=dynamic["prequantized_input"],
                deterministic_output=plan.deterministic_output,
                raw_routes=dynamic["raw_routes"],
                split_fc1_scales=caps.split_fc1_scales,
                swiglu_limit=plan.swiglu_limit,
                swiglu_clamp_after_silu=plan.swiglu_clamp_after_silu,
                swiglu_alpha=plan.swiglu_alpha,
                swiglu_beta=plan.swiglu_beta,
                trellis_bits=caps.weight_plan.trellis_bits or 0,
                trellis_intermediate_hadamard=caps.weight_plan.intermediate_hadamard,
                planned_tile_m=dynamic["planned_tile_m"],
                mma_warps=dynamic["mma_warps"],
                materialized_fc1_cta_budget=dynamic["materialized_fc1_cta_budget"],
                use_pdl=_impl._dynamic_pdl_enabled(
                    plan.device,
                    external_route_plan=dynamic["external_route_plan"],
                    quant_mode=plan.quant_mode,
                    activation=plan.activation,
                ),
                skip_zero_scatter=getattr(caps, "skip_zero_scatter", False),
                device=plan.device,
                **clamped_relu2_options,
                **w4a8_dynamic_options,
                **trellis_options,
            )
            launches.append(launch)
        if (
            dynamic["external_route_plan"]
            and dynamic["prequantized_input"]
            and _impl._smem_prequant_route_supported(plan.weight_E)
        ):
            smem_tile_m = int(dynamic["planned_tile_m"] or plan.execution.tile_m)
            smem_store_pair = bool(plan.deterministic_output or dynamic["raw_routes"])
            smem_materialize = _dynamic_plan_materializes_intermediate(
                plan, caps, dynamic
            )
            smem_pdl_ld = _impl._smem_prequant_route_pdl_ld_enabled(
                quant_mode=plan.quant_mode,
                w4a8_repacked=dynamic["w4a8_repacked"],
                w4a8_n64_repacked=dynamic["w4a8_n64_repacked"],
                trellis_bits=caps.weight_plan.trellis_bits or 0,
                materialize_intermediate=smem_materialize,
                tile_m=smem_tile_m,
                activation=plan.activation,
                packed_m32=bool(dynamic.get("packed_m32", False)),
                split_phase_pdl=bool(dynamic.get("split_phase_pdl", False)),
                device=plan.device,
            )
            smem_fused_tail = bool(
                plan.quant_mode == "w4a8_mx"
                and plan.weight_E == 384
                and plan.num_topk == 6
            )
            for ids_i32 in (True, False):
                for frp in (True, False):
                    launches.extend(
                        _impl._compile_smem_prequant_route_programs(
                            dev_idx=plan.device.index,
                            num_experts=plan.weight_E,
                            num_topk=plan.num_topk,
                            tile_m=smem_tile_m,
                            full_route_plan=frp,
                            store_pair_idx=smem_store_pair,
                            ids_is_i32=ids_i32,
                            emit_pdl_launch_dependents=smem_pdl_ld,
                        )
                    )
                    if smem_fused_tail and ids_i32:
                        launches.extend(
                            _impl._compile_smem_prequant_route_programs(
                                dev_idx=plan.device.index,
                                num_experts=plan.weight_E,
                                num_topk=plan.num_topk,
                                tile_m=smem_tile_m,
                                full_route_plan=frp,
                                store_pair_idx=smem_store_pair,
                                ids_is_i32=True,
                                reset_counters=True,
                                token_chunked=True,
                                emit_pdl_launch_dependents=smem_pdl_ld,
                            )
                        )
        if caps.output_layout == "routes":
            from b12x.moe._shared.kernels.raw_route_sum import compile_raw_route_sum

            slices = (plan.n + plan.execution.tile_n - 1) // plan.execution.tile_n
            launches.extend(
                compile_raw_route_sum(plan.device.index, plan.k, slices, dtype)
                for dtype in (torch.int32, torch.int64)
            )
        if plan.deterministic_output:
            from b12x.moe._shared.kernels.w4a16.kernel.sum import (
                _select_w4a16_topk_sum_vec8_tiles_h,
            )
            from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
                compile_w4a16_topk_sum,
            )

            # The dynamic kernel writes one result per routed pair. Its
            # deterministic reduction is a separate retained launch. Warm every
            # distinct vec8 tiling bucket reachable for live 1 <= m <= exact_m
            # so sub-capacity calls hit _SUM_CACHE under frozen resolution.
            element_dtype = _impl._w4a16_element_dtype(plan.dtype)
            seen_tiles_h: set[int | None] = set()
            for sum_m in (1, exact_m):
                tiles_h = _select_w4a16_topk_sum_vec8_tiles_h(
                    m=sum_m,
                    topk=plan.num_topk,
                    hidden_size=plan.k,
                )
                if tiles_h in seen_tiles_h:
                    continue
                seen_tiles_h.add(tiles_h)
                for dtype in (torch.int32, torch.int64):
                    launches.append(
                        compile_w4a16_topk_sum(
                            m=sum_m,
                            topk=plan.num_topk,
                            hidden_size=plan.k,
                            element_dtype=element_dtype,
                            apply_topk_weights=False,
                            route_ids_dtype=dtype,
                        )
                    )
    return tuple(launches)


@dataclass(frozen=True)
class _FusedMoePrograms:
    fused_launches: tuple
    topk_sum_launches: tuple
    mixed_trellis_launches: tuple
    exl3_roofline_launches: object | None
    route_pack_launches: object | None
    w4a16: _W4A16PrimaryLaunches | None
    compact: object | None
    nvfp4_decode_tc: object | None
    launchers: tuple
    # TrellisMX: the small-M arm's program carriers, which belong to the arm's
    # own plan rather than to the grouped scratch. Preparation loads them so
    # the arm's first launch may be inside a capture.
    trellismx: tuple = ()


@program_cache(scope="preparation")
def compile_nvfp4_csf_programs(payload, ordinal):
    """Declare both integer routing ABIs for native NVFP4 scale expansion."""
    from b12x._lib.quant.nvfp4_csf import compile_nvfp4_csf_pair
    from b12x._lib.quant.csf_routing import compile_csf_active_experts

    first, second, indexed, bitmap_routes = payload
    with torch.cuda.device(ordinal):
        return tuple(
            compile_nvfp4_csf_pair(first, second, ids64, use_index, mapped=mapped)
            for mapped in (False, True)
            for ids64 in (False, True)
            for use_index in ((False, True) if indexed else (False,))
        ) + tuple(
            compile_csf_active_experts(
                ids64, first[6] if bitmap_routes else 0, mapped=mapped
            )
            for mapped in (False, True)
            for ids64 in (False, True)
        )


@program_cache(scope="preparation")
def compile_csf_packed_routes(first, second, geometry, ordinal):
    """Declare both route ID widths for fused scale and route preparation."""
    from b12x._lib.quant.nvfp4_csf import compile_nvfp4_csf_pair

    with torch.cuda.device(ordinal):
        return tuple(
            compile_nvfp4_csf_pair(first, second, ids64, packed_routes=geometry)
            for ids64 in (False, True)
        )


@program_cache(scope="preparation")
def compile_csf_split_planes(first, second, ordinal):
    """Declare single-plane CSF expansion programs for sequential SFB sharing."""
    from b12x._lib.quant.nvfp4_csf import compile_nvfp4_csf_pair

    with torch.cuda.device(ordinal):
        plane1 = tuple(
            compile_nvfp4_csf_pair(first, second, ids64, plane_select=1)
            for ids64 in (False, True)
        )
        plane2 = tuple(
            compile_nvfp4_csf_pair(first, second, ids64, plane_select=2)
            for ids64 in (False, True)
        )
        mapped_plane1 = tuple(
            compile_nvfp4_csf_pair(first, second, ids64, mapped=True, plane_select=1)
            for ids64 in (False, True)
        )
        mapped_plane2 = tuple(
            compile_nvfp4_csf_pair(first, second, ids64, mapped=True, plane_select=2)
            for ids64 in (False, True)
        )
    return plane1, plane2, mapped_plane1, mapped_plane2


def _fused_moe_pdl_key(
    query_payload,
    config_payload,
    weight_payload,
    scale_counts,
    ordinal,
    fp32_atomic_source=False,
):
    del query_payload, config_payload, weight_payload, scale_counts, fp32_atomic_source
    return (
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_W4A8_COMPACT_PDL", default=True
        ),
        sm120_consumer_pdl_enabled(ordinal, default=True),
    )


def _fused_moe_split_phase_key(query_payload, config_payload, weight_payload, ordinal):
    del query_payload, config_payload, weight_payload
    return (
        sm120_consumer_pdl_enabled(
            ordinal, env_var="B12X_W4A8_COMPACT_PDL", default=True
        ),
        sm120_consumer_pdl_enabled(ordinal, default=True),
    )


@program_cache(scope="preparation", context_key=_fused_moe_split_phase_key)
def compile_fused_moe_split_phases(
    query_payload, config_payload, weight_payload, ordinal
):
    """Compile split-phase dynamic MoE kernels (frontend+FC1 and FC2)."""
    from . import _impl

    query = _decode_query(query_payload)
    config = MoeDecodeConfig.from_config(FrozenMapping(config_payload))
    weight_args = dict(weight_payload)
    w4a8_weight_pack = normalize_w4a8_weight_pack(
        weight_args.pop("w4a8_weight_pack", None)
    )
    weight_args["params_dtype"] = getattr(
        torch, str(weight_args["params_dtype"]).removeprefix("torch.")
    )
    weight_plan = plan_b12x_fp4_moe_weights(**weight_args)
    caps = _lower_caps(query, config, weight_plan, torch.device("cuda", ordinal))
    scratch = plan_tp_moe_scratch(caps, prewarm_launches=False)
    plan = scratch.launch_plan
    clamped_relu2_options = _clamped_relu2_options(plan)
    if not (
        _plan_shares_csf_sfb(plan, caps)
        or (
            caps.skip_zero_scatter and _plan_uses_split_materialized_dynamic(plan, caps)
        )
    ):
        return ()
    exact_m = plan.routed_rows // plan.num_topk
    dynamic = _dynamic_program_arguments(plan, caps)
    trellis_codebook, exact_hadamard, fp32_boundary = _trellis_kernel_options(plan)
    trellis_options = {}
    if trellis_codebook is not None:
        trellis_options["trellis_codebook"] = trellis_codebook
    if exact_hadamard:
        trellis_options["trellis_exact_hadamard"] = True
    if fp32_boundary:
        trellis_options["trellis_fp32_boundary"] = True
    if trellis_codebook == PROCEDURAL_NPK and _impl._TRELLISMX_PRE_QUANTIZED_A:
        trellis_options["trellis_pre_quantized_a"] = True
    w4a8_dynamic_options = {}
    if dynamic.get("split_phase_pdl", False):
        w4a8_dynamic_options["split_phase_pdl"] = True
    if dynamic.get("packed_m32", False):
        w4a8_dynamic_options["packed_m32"] = True
    if int(dynamic.get("w4a8_p1_group_n", 12)) != 12:
        w4a8_dynamic_options["w4a8_p1_group_n"] = int(dynamic["w4a8_p1_group_n"])
    if int(dynamic.get("w4a8_p2_group_n", 8)) != 8:
        w4a8_dynamic_options["w4a8_p2_group_n"] = int(dynamic["w4a8_p2_group_n"])
    if (
        w4a8_weight_pack != W4A8_DEFAULT_WEIGHT_PACK
        and dynamic["w4a8_repacked"]
        and not (caps.weight_plan.trellis_bits or 0)
    ):
        w4a8_dynamic_options["w4a8_weight_pack"] = w4a8_weight_pack
    launches = []
    with torch.cuda.device(ordinal):
        for split_phase in (1, 2):
            for dtype in (torch.int32, torch.int64):
                launch, _ = _impl._get_dynamic_kernel(
                    plan.weight_E,
                    exact_m,
                    plan.k,
                    dynamic["n"],
                    plan.num_topk,
                    plan.max_rows,
                    topk_ids_dtype=dtype,
                    fast_math=caps.w4a16_fast_math,
                    activation=plan.activation,
                    quant_mode=plan.quant_mode,
                    w4a8_repacked=dynamic["w4a8_repacked"],
                    w4a8_n64_repacked=dynamic["w4a8_n64_repacked"],
                    nvfp4_materialize_intermediate=plan.decode_config.nvfp4_materialize_intermediate,
                    csf_inline_scales=dynamic["csf_inline_scales"],
                    csf_inline_phase2=dynamic.get("csf_inline_phase2", False),
                    separate_w13_halves=(
                        _impl._nvfp4_uses_separate_w13_halves(
                            plan.quant_mode,
                            plan.activation,
                            dynamic["n"],
                            csf_inline_scales=caps.weight_plan.csf_inline_scales,
                        )
                        if plan.quant_mode == "nvfp4"
                        else None
                    ),
                    direct_routing=dynamic["direct_routing"],
                    external_route_plan=dynamic["external_route_plan"],
                    share_input_across_experts=dynamic["share_input_across_experts"],
                    prequantized_input=dynamic["prequantized_input"],
                    deterministic_output=plan.deterministic_output,
                    raw_routes=dynamic["raw_routes"],
                    split_fc1_scales=caps.split_fc1_scales,
                    swiglu_limit=plan.swiglu_limit,
                    swiglu_clamp_after_silu=plan.swiglu_clamp_after_silu,
                    swiglu_alpha=plan.swiglu_alpha,
                    swiglu_beta=plan.swiglu_beta,
                    trellis_bits=caps.weight_plan.trellis_bits or 0,
                    trellis_intermediate_hadamard=caps.weight_plan.intermediate_hadamard,
                    planned_tile_m=dynamic["planned_tile_m"],
                    mma_warps=dynamic["mma_warps"],
                    materialized_fc1_cta_budget=dynamic["materialized_fc1_cta_budget"],
                    use_pdl=_impl._dynamic_pdl_enabled(
                        plan.device,
                        external_route_plan=dynamic["external_route_plan"],
                        quant_mode=plan.quant_mode,
                        activation=plan.activation,
                    ),
                    split_phase_launch=split_phase,
                    skip_zero_scatter=getattr(caps, "skip_zero_scatter", False),
                    device=ordinal,
                    **clamped_relu2_options,
                    **w4a8_dynamic_options,
                    **trellis_options,
                )
                launches.append(launch)
    return tuple(launches)


def _query_smallm_tokens(query) -> int:
    """The largest m a TrellisMX query sends to the small-M arm (0: none)."""

    controls = query.controls
    if not {"trellismx_smallm", "trellismx_smallm_limit"} <= set(controls):
        raise ValueError(
            "a TrellisMX query must carry the small-M policy plan_execution resolves"
        )
    from ._impl import _trellismx_smallm_tokens

    return _trellismx_smallm_tokens(
        (bool(controls["trellismx_smallm"]), int(controls["trellismx_smallm_limit"]))
    )


def _query_smallm_capacity(query) -> int:
    """The small-M arm's token limit when this query's count uses the arm, else 0.

    The arena reserves the arm's caller-owned buffers only for a variant the
    arm serves: a larger variant never launches it, and reserving them there
    would be unreachable scratch.
    """

    limit = _query_smallm_tokens(query)
    return limit if 0 < int(query.num_tokens) <= limit else 0


def _trellismx_smallm_arm(experts, query) -> object | None:
    """The small-M arm this variant's token count serves, built by preparation.

    Preparation resolves the arm's programs here with the rest of the plan
    instead of on the first eager call, and the variant's arena reserves the
    arm's caller-owned buffers (``_query_smallm_capacity``). A variant whose
    token count the arm does not serve (above the limit, or the limit is 0)
    gets none: its calls never reach it, and planning it would resolve programs
    that no call launches. The plan is cached on the bundle, so the variants of
    one composite plan share it; its programs are read-only and each binding
    carves its own buffers.
    """

    if query.source_format != "trellismx":
        return None
    limit = _query_smallm_tokens(query)
    if not 0 < int(query.num_tokens) <= limit:
        return None
    from ._impl import _trellismx_smallm_plan

    return _trellismx_smallm_plan(experts, top_k=int(query.top_k), max_tokens=limit)


@program_cache(scope="preparation")
def _precompile_trellismx_programs(query, weight_plan, ordinal):
    """Declare the programs a TrellisMX shape's calls launch outside the grouped
    arm. A shape above the small-M limit runs the grouped arm only, so its input
    and output stages are declared here; otherwise every call runs the small-M
    arm wrapped by the fused input boundary (E4M3 mode) and fused output stage.
    An export that freezes kernel resolution
    rejects, so discovery compiles exactly the ones this shape's calls use.
    Returns their program carriers, which compile_fused_moe returns with its
    own: a compile factory must return every program it compiles.
    """

    from b12x.moe._shared.kernels.trellismx_boundary_fused import (
        _compile_input,
        _compile_output,
    )

    hidden = int(query.hidden_size)
    bits = int(weight_plan.trellis_bits or 0)
    # Compile for the device this job runs on: the job binds its device ordinal
    # to the caller's selected device before the factory runs.
    device = torch.device("cuda", int(ordinal))
    # The arm decision the plan resolved (_impl._trellismx_smallm_policy); the
    # prepared state stamps the same value on every binding and dispatch
    # consumes it from there.
    tokens = _query_smallm_tokens(query)
    limit = int(query.controls["trellismx_smallm_limit"])
    with torch.cuda.device(device):
        if tokens and int(query.num_tokens) <= limit:
            from b12x.moe._shared.kernels.trellismx_smallm import (
                compile_smallm_programs,
            )

            return (
                compile_smallm_programs(
                    hidden_size=hidden,
                    intermediate_size=int(query.intermediate_size),
                    num_experts=int(query.num_experts),
                    top_k=int(query.top_k),
                    bits=int(bits),
                    device=device,
                    max_tokens=limit,
                ),
            )
        return (
            # The grouped arm's own input stage and output stage, at the token
            # count this shape serves.
            _compile_input(hidden, "e4m3", int(query.num_tokens), device),
            *(
                _compile_output(hidden, int(query.num_tokens), device, dtype)
                for dtype in (torch.bfloat16, torch.float16, torch.float32)
            ),
        )


@program_cache(scope="preparation", context_key=_fused_moe_pdl_key)
def compile_fused_moe(
    query_payload,
    config_payload,
    weight_payload,
    scale_counts,
    ordinal,
    fp32_atomic_source,
):
    """Compile and return actual primary native launch carriers from metadata."""
    query = _decode_query(query_payload)
    config = MoeDecodeConfig.from_config(FrozenMapping(config_payload))
    weight_args = dict(weight_payload)
    w4a8_weight_pack = normalize_w4a8_weight_pack(
        weight_args.pop("w4a8_weight_pack", None)
    )
    weight_args["params_dtype"] = getattr(
        torch, str(weight_args["params_dtype"]).removeprefix("torch.")
    )
    weight_plan = plan_b12x_fp4_moe_weights(**weight_args)
    from . import _impl

    if fp32_atomic_source != _impl._m1_fp32_atomic_source(weight_plan.source_format):
        raise ValueError("M1 FP32 atomic source policy changed during preparation")
    with torch.cuda.device(ordinal):
        caps = _lower_caps(query, config, weight_plan, torch.device("cuda", ordinal))
        trellismx = (
            _precompile_trellismx_programs(query, weight_plan, ordinal)
            if query.source_format == "trellismx"
            else ()
        )
        scratch = plan_tp_moe_scratch(caps, prewarm_launches=True)
        w4a16 = (
            _w4a16_primary_launches(scratch, caps)
            if scratch.launch_plan.implementation == "w4a16"
            and not scratch.full_rotation
            else None
        )
        compact = _compact_launches(
            scratch.launch_plan,
            caps,
            w4a8_weight_pack=w4a8_weight_pack,
        )
        nvfp4_tc = _nvfp4_decode_tc_launches(scratch.launch_plan, caps)
        launchers = _program_carriers(
            scratch,
            caps,
            w4a16,
            compact_launches=compact,
            nvfp4_decode_tc_launches=nvfp4_tc,
            input_scale_count=int(scale_counts[0]),
            intermediate_scale_count=int(scale_counts[1]),
            w4a8_weight_pack=w4a8_weight_pack,
        )
    return attach_programs(
        _FusedMoePrograms(
            scratch._prewarmed_fused_launches,
            scratch._prewarmed_topk_sum_launches,
            scratch._mixed_trellis_launches,
            scratch._exl3_roofline_launches,
            scratch._prewarmed_route_pack_launches,
            w4a16,
            compact,
            nvfp4_tc,
            launchers,
            trellismx=trellismx,
        ),
        *launchers,
        compact,
        nvfp4_tc,
        *trellismx,
    )


def _tensor_version_or_none(tensor: torch.Tensor) -> int | None:
    if tensor.is_inference():
        return None
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


@dataclass(frozen=True, eq=False)
class _CsfPlaneSnapshot:
    plane: object
    storage: torch.Tensor
    data_ptr: int
    version: int

    def matches(self, other: _CsfPlaneSnapshot) -> bool:
        return (
            self.plane is other.plane
            and self.storage is other.storage
            and self.data_ptr == other.data_ptr
            and self.version == other.version
        )


@dataclass(frozen=True, eq=False)
class _CsfValidationCacheEntry:
    first: _CsfPlaneSnapshot
    second: _CsfPlaneSnapshot
    k: int
    n: int
    num_experts: int
    device: torch.device
    w1_rows: int

    def matches(self, other: _CsfValidationCacheEntry) -> bool:
        return (
            self.first.matches(other.first)
            and self.second.matches(other.second)
            and self.k == other.k
            and self.n == other.n
            and self.num_experts == other.num_experts
            and self.device == other.device
            and self.w1_rows == other.w1_rows
        )


def _csf_plane_snapshot(plane: object) -> _CsfPlaneSnapshot | None:
    storage = getattr(plane, "storage", None)
    if not isinstance(storage, torch.Tensor):
        return None
    ver = _tensor_version_or_none(storage)
    if ver is None:
        return None
    return _CsfPlaneSnapshot(
        plane=plane, storage=storage, data_ptr=int(storage.data_ptr()), version=ver
    )


def _require_matching_csf_inline_storage(
    exec_decoder: object, expert_decoder: object | None
) -> None:
    if expert_decoder is None:
        return
    if (
        exec_decoder.first.scales.storage is not expert_decoder.first.scales.storage
        or exec_decoder.second.scales.storage
        is not expert_decoder.second.scales.storage
    ):
        raise ValueError(
            "Scale expansion plans for nvfp4_decode_tc inline CSF must share "
            "the expert weights compressed scale storage"
        )


def _validate_or_reuse_csf_inline_planes(
    cache: list[_CsfValidationCacheEntry],
    first_plane: object,
    second_plane: object,
    *,
    k: int,
    n: int,
    num_experts: int,
    device: torch.device,
    activation: str = "silu",
) -> bool:
    """Validate or reuse cached version-tracked CSF inline scale planes.

    Returns True when both planes are validated for this binding (either via a
    matching version-tracked snapshot or fresh ``check_header=True`` validation
    outside CUDA graph capture), and False when the target stream is currently
    capturing without a matching snapshot.

    Unversioned storage (such as tensors created under ``torch.inference_mode()``)
    never populates the version cache so a missing version counter is never
    treated as proof of immutability; it validates cleanly outside capture and
    fails closed if bound fresh during capture.
    """
    from b12x.moe._shared.kernels.activations import moe_activation_w1_rows
    from b12x.moe._shared.kernels.nvfp4_decode_tc import (
        _is_cuda_stream_capturing,
        validate_nvfp4_decode_tc_csf_plane,
    )

    w1_rows = moe_activation_w1_rows(activation, int(n))
    cur1 = _csf_plane_snapshot(first_plane)
    cur2 = _csf_plane_snapshot(second_plane)
    entry = (
        _CsfValidationCacheEntry(
            first=cur1,
            second=cur2,
            k=int(k),
            n=int(n),
            num_experts=int(num_experts),
            device=device,
            w1_rows=w1_rows,
        )
        if cur1 is not None and cur2 is not None
        else None
    )
    if cache and entry is not None and cache[0].matches(entry):
        return True
    if _is_cuda_stream_capturing(device):
        return False
    validate_nvfp4_decode_tc_csf_plane(
        first_plane,
        rows=w1_rows,
        columns=int(k) // 16,
        num_experts=int(num_experts),
        device=device,
        name="w1s_base",
        check_header=True,
    )
    validate_nvfp4_decode_tc_csf_plane(
        second_plane,
        rows=int(k),
        columns=int(n) // 16,
        num_experts=int(num_experts),
        device=device,
        name="w2s_base",
        check_header=True,
    )
    if entry is not None:
        cache[:] = [entry]
    else:
        cache.clear()
    return True


@dataclass(frozen=True)
class _FusedMoeState:
    experts: PreparedExperts
    scratch: object
    config: MoeDecodeConfig
    route_query: object
    launchers: object
    route_launcher: object
    w4a16_launches: _W4A16PrimaryLaunches | None = None
    compact_launches: _CompactLaunches | None = None
    nvfp4_decode_tc_launches: _Nvfp4DecodeTcLaunches | None = None
    execution_experts: object | None = None
    a4_prefill: bool | None = None
    # TrellisMX: the small-M arm's token limit this plan resolved and compiled;
    # every binding carries it to dispatch. None for other source formats.
    trellismx_smallm_tokens: int | None = None
    # TrellisMX: the arm's plan and buffers when this variant's token count is
    # one the arm serves, built here so dispatch only looks it up.
    trellismx_smallm_plan: object | None = None
    trellismx_programs: tuple = ()
    csf_inline_validation_cache: list[_CsfValidationCacheEntry] = field(
        default_factory=list, repr=False, compare=False, hash=False
    )

    @property
    def __b12x_dependencies__(self):
        return tuple(
            dep
            for dep in (
                self.launchers,
                self.route_launcher,
                None if self.w4a16_launches is None else self.w4a16_launches.carriers(),
                self.compact_launches,
                self.nvfp4_decode_tc_launches,
                self.trellismx_programs,
                self.trellismx_smallm_plan,
            )
            if dep is not None
        )

    def _precision_choice(self, requested):
        if self.a4_prefill is None:
            return requested
        if requested is not None and requested is not self.a4_prefill:
            raise ValueError("a4_prefill differs from the prepared numerical contract")
        return self.a4_prefill

    def _a4_launch_for(
        self,
        *,
        num_tokens,
        a4_prefill,
        route_ids_dtype,
        has_route_map,
        collect_activation_amax,
        scales_expanded=False,
    ):
        a4_prefill = self._precision_choice(a4_prefill)
        if self.w4a16_launches is None or not self.experts._impl.a4_prefill_scales:
            return None
        sizes = {
            spec.name: math.prod(spec.shape) * spec.dtype.itemsize
            for spec in self.scratch._core_workspace_plan.tensor_specs
            if spec.name in ("intermediate_cache13", "intermediate_cache2")
        }
        return self.w4a16_launches.select_a4(
            tokens=num_tokens,
            route_ids_dtype=route_ids_dtype,
            has_route_map=has_route_map,
            activation_amax=True if collect_activation_amax else None,
            apply_router_weight_on_input=self.scratch.caps.apply_router_weight_on_input,
            cache13_bytes=sizes.get("intermediate_cache13", 0),
            cache2_bytes=sizes.get("intermediate_cache2", 0),
            force=a4_prefill,
            scales_expanded=scales_expanded,
        )

    def uses_expanded_nvfp4_scales(
        self,
        *,
        num_tokens,
        a4_prefill,
        route_ids_dtype,
        has_route_map,
        collect_activation_amax,
        scales_expanded=False,
    ) -> bool:
        self._precision_choice(a4_prefill)
        if not 0 < int(num_tokens) <= self.scratch.caps.max_tokens:
            raise ValueError("token count exceeds prepared MoE capacity")
        decoder = self.experts._impl.nvfp4_csf
        return decoder is not None and not (
            self.config.csf_inline_scales and self.experts._impl.plan.csf_inline_scales
        )

    def uses_asym_csf_phase2(
        self,
        *,
        num_tokens,
        a4_prefill=None,
        route_ids_dtype=torch.int32,
        has_route_map=False,
        collect_activation_amax=False,
        scales_expanded=False,
    ) -> bool:
        del route_ids_dtype, has_route_map, collect_activation_amax, scales_expanded
        self._precision_choice(a4_prefill)
        if not 0 < int(num_tokens) <= self.scratch.caps.max_tokens:
            raise ValueError("token count exceeds prepared MoE capacity")
        decoder = self.experts._impl.nvfp4_csf
        if decoder is None or getattr(decoder, "indexed_scales", None) is not None:
            return False
        return _plan_uses_asym_csf_phase2(self.scratch.launch_plan, self.scratch.caps)

    def uses_split_materialized_dynamic(
        self,
        *,
        num_tokens=None,
        a4_prefill=None,
        route_ids_dtype=torch.int32,
        has_route_map=False,
        collect_activation_amax=False,
        scales_expanded=False,
    ) -> bool:
        del route_ids_dtype, has_route_map, collect_activation_amax, scales_expanded
        self._precision_choice(a4_prefill)
        if (
            num_tokens is not None
            and not 0 < int(num_tokens) <= self.scratch.caps.max_tokens
        ):
            raise ValueError("token count exceeds prepared MoE capacity")
        return _plan_uses_split_materialized_dynamic(
            self.scratch.launch_plan, self.scratch.caps
        )

    def bind(self, **kwargs):
        experts = kwargs.pop("experts", self.experts)
        scale_buffers = kwargs.pop("_scale_buffers", ())
        weight_views_cache = kwargs.pop("_weight_views_cache", None)
        prequant_a_values = kwargs.pop("prequant_a_values", None)
        prequant_a_scales = kwargs.pop("prequant_a_scales", None)
        prequant_a4_x_q = kwargs.pop("prequant_a4_x_q", None)
        prequant_a4_x_sf = kwargs.pop("prequant_a4_x_sf", None)
        has_prequant_a4 = prequant_a4_x_q is not None or prequant_a4_x_sf is not None
        if has_prequant_a4 and (prequant_a4_x_q is None or prequant_a4_x_sf is None):
            raise ValueError(
                "prequant_a4_x_q and prequant_a4_x_sf must both be provided"
            )
        if has_prequant_a4 and (
            prequant_a_values is not None
            or prequant_a_scales is not None
            or kwargs.get("a_scales") is not None
        ):
            raise ValueError(
                "prequant_a4_x_q/prequant_a4_x_sf cannot be combined with MXFP8 prequant inputs"
            )
        router_logits = kwargs.pop("router_logits", None)
        selected_logits = kwargs.pop("selected_logits", None)
        correction_bias = kwargs.pop("correction_bias", None)
        image_correction_bias = kwargs.pop("image_correction_bias", None)
        image_mask = kwargs.pop("image_mask", None)
        num_valid_tokens = kwargs.pop("num_valid_tokens", None)
        route_state = None
        if router_logits is not None:
            if not self.scratch.caps.route_num_experts:
                raise ValueError("expert plan was not prepared for integrated routing")
            if selected_logits is None:
                raise ValueError(
                    "integrated routing requires selected_logits destination storage"
                )
            if (
                (correction_bias is not None) != self.route_query.has_correction_bias
                or (image_correction_bias is not None)
                != self.route_query.has_image_correction_bias
                or (image_mask is not None) != self.route_query.has_image_mask
                or (num_valid_tokens is not None) != self.route_query.has_valid_tokens
            ):
                raise ValueError(
                    "integrated routing controls differ from the prepared route invocation"
                )
            route_state = _RouteTopKState(self.route_query, self.route_launcher)
        elif any(
            value is not None
            for value in (
                selected_logits,
                correction_bias,
                image_correction_bias,
                image_mask,
                num_valid_tokens,
            )
        ):
            raise ValueError("routing controls require router_logits")
        if experts is not self.experts:
            raise ValueError("prepared experts differ from the plan declaration")
        if self.trellismx_smallm_tokens is not None:
            # TrellisMX boundary and small-M programs are compiled for one exact
            # token count, so a TrellisMX variant serves only the count it planned.
            a = kwargs.get("a")
            tokens = int(a.shape[0]) if isinstance(a, torch.Tensor) else 0
            planned = int(self.scratch.caps.max_tokens)
            if 0 < tokens != planned:
                raise ValueError(
                    f"a TrellisMX plan prepared for {planned} tokens cannot serve "
                    f"{tokens}: its boundary programs are compiled per token count; "
                    "plan the count as max_tokens or a warmup token count"
                )
        kwargs["a4_prefill"] = self._precision_choice(kwargs.get("a4_prefill"))
        if self.config.nvfp4_share_input and not self.experts._impl.can_share_input(
            input_scales_static=True
        ):
            raise ValueError(
                "the input scales no longer satisfy the prepared shared-input contract"
            )
        fast_math = self.scratch.caps.w4a16_fast_math
        if (
            kwargs.get("fast_math") is not None
            and bool(kwargs["fast_math"]) != fast_math
        ):
            raise ValueError("fast_math differs from the prepared numerical contract")
        kwargs["fast_math"] = fast_math
        kwargs["experts"] = self.execution_experts or self.experts._impl
        if scale_buffers:
            from ._binding_ops import _resolve_scale_buffers, _scale_view

            impl = kwargs["experts"]
            resolved = _resolve_scale_buffers(impl, scale_buffers)
            kwargs["experts"] = _scale_view(
                impl, resolved, replace(impl.nvfp4_csf, active=resolved[2])
            )
        kwargs["unit_scale_contract"] = (
            _quant_mode(self.experts, self.config) == "w4a16"
        )
        if self.w4a16_launches is not None:
            kwargs["_w4a16_launches"] = self.w4a16_launches
        binding = replace(
            self.scratch.bind(**kwargs),
            compact_launches=self.compact_launches,
            nvfp4_decode_tc_launches=self.nvfp4_decode_tc_launches,
            output_layout=self.scratch.caps.output_layout,
            weight_views_cache=weight_views_cache,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
            prequant_a4_x_q=prequant_a4_x_q,
            prequant_a4_x_sf=prequant_a4_x_sf,
            router_logits=router_logits,
            selected_logits=selected_logits,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            route_state=route_state,
            trellismx_smallm_tokens=self.trellismx_smallm_tokens,
            trellismx_smallm_plan=self.trellismx_smallm_plan,
        )
        if (
            self.experts.plan.activation.a4_prefill is not None
            and kwargs["a4_prefill"] is True
            and binding.a4_prefill_launches is None
        ):
            raise ValueError(
                "A4 prefill has no compatible prepared launch for this binding"
            )
        if has_prequant_a4:
            if binding.a4_prefill_launches is None:
                raise ValueError(
                    "prequantized A4 inputs require an active A4 prefill launch"
                )
            from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
                validate_prequant_a4_inputs,
            )

            target_device = (
                binding.output.device
                if binding.output is not None
                else binding.a.device
            )
            validate_prequant_a4_inputs(
                tokens=int(binding.a.shape[0]),
                hidden_size=int(binding.a4_prefill_launches.hidden_size),
                device=target_device,
                terms=binding.a4_prefill_launches.terms,
                prequant_x_q=prequant_a4_x_q,
                prequant_x_sf=prequant_a4_x_sf,
                forbidden_buffers=(
                    binding.intermediate_cache2,
                    binding.intermediate_cache13,
                    binding.output,
                ),
            )
        decoder = binding.experts.nvfp4_csf
        if (
            decoder is not None
            and binding.implementation == "micro"
            and binding.quant_mode == "nvfp4"
            and self.config.nvfp4_decode_tc
            and self.config.csf_inline_scales
        ):
            if _validate_or_reuse_csf_inline_planes(
                self.csf_inline_validation_cache,
                decoder.first.scales,
                decoder.second.scales,
                k=int(binding.k),
                n=int(binding.n),
                num_experts=int(binding.weight_E),
                device=binding.device,
                activation=binding.experts.activation,
            ):
                binding = replace(binding, csf_inline_scales_validated=True)
        if (
            decoder is not None
            and decoder.packed_route_geometry is not None
            and binding.route_pack_launches is not None
            and binding.route_expert_map is None
            and not binding.scales_expanded
            and not self.config.csf_inline_scales
            and binding.a4_prefill_launches is None
        ):
            route_pack = binding.route_pack_launches
            if decoder.packed_route_geometry == (
                route_pack.numel_capacity,
                route_pack.block_size,
                route_pack.max_packed_routes,
                route_pack.max_route_blocks,
            ):
                binding = replace(binding, csf_route_pack=True)
        return binding

    def run(self, binding, *, pre_phase2_event: torch.cuda.Event | None = None):
        return binding.run(pre_phase2_event=pre_phase2_event)

    def _check_route(self, route):
        if (
            route.score_func != self.route_query.score_func
            or route.renormalize != self.route_query.renormalize
            or route.routed_scaling_factor != self.route_query.routed_scaling_factor
            or (route.correction_bias is not None)
            != self.route_query.has_correction_bias
            or (route.image_correction_bias is not None)
            != self.route_query.has_image_correction_bias
            or (route.image_mask is not None) != self.route_query.has_image_mask
            or (getattr(route, "num_valid_tokens", None) is not None)
            != self.route_query.has_valid_tokens
        ):
            raise ValueError("route binding differs from prepared routing invocation")

    def route(self, binding):
        from ._impl import b12x_route_experts_fast

        self._check_route(binding)
        return b12x_route_experts_fast(
            binding=binding, route_topk_launcher=self.route_launcher
        )

    def run_sparse(self, binding):
        """Prepared routing plus this state's dense prepared expert bind."""
        import torch

        from ._impl import (
            TPMoEWorkspacePool,
            _map_core_workspace_views,
            _normalize_quant_mode_requested,
            _normalize_swiglu_params,
            _resolve_fused_router_cta_counts,
            _select_sparse_routing,
        )

        caps = self.scratch.caps
        if binding.decode_config is not None and binding.decode_config != self.config:
            raise ValueError("decode_config differs from the prepared plan's config")
        fast_math = caps.w4a16_fast_math
        if binding.fast_math is not None and bool(binding.fast_math) != fast_math:
            raise ValueError("fast_math differs from the prepared numerical contract")
        if (
            binding.quant_mode is not None
            and _normalize_quant_mode_requested(binding.quant_mode) != caps.quant_mode
        ):
            raise ValueError("quant_mode differs from the prepared plan")
        # The sparse binding stores swiglu parameters already normalized, so a
        # caller default is the normalized default; only a non-default value
        # that conflicts with the plan is rejected.
        default_swiglu = _normalize_swiglu_params(
            self.experts._impl.activation, None, None, None
        )
        plan_swiglu = _normalize_swiglu_params(
            self.experts._impl.activation,
            caps.swiglu_limit,
            caps.swiglu_alpha,
            caps.swiglu_beta,
        )
        for name, got, default, planned in zip(
            ("swiglu_limit", "swiglu_alpha", "swiglu_beta"),
            (binding.swiglu_limit, binding.swiglu_alpha, binding.swiglu_beta),
            default_swiglu,
            plan_swiglu,
        ):
            if got is not None and got != default and got != planned:
                raise ValueError(f"{name} differs from the prepared plan")
        # The plan compiles one clamp order; the binding default is False.
        if binding.swiglu_clamp_after_silu and not caps.swiglu_clamp_after_silu:
            raise ValueError("swiglu_clamp_after_silu differs from the prepared plan")
        if (
            binding.relu2_clamp_scale is not None
            and binding.relu2_clamp_scale != caps.relu2_clamp_scale
        ):
            raise ValueError("relu2_clamp_scale differs from the prepared plan")
        if int(binding.hidden_states.shape[1]) != int(caps.k):
            raise ValueError("hidden size differs from the prepared plan")
        top_k = (
            int(binding.routing.topk_ids.shape[1])
            if binding.routing is not None
            else binding.top_k
        )
        if top_k is not None and int(top_k) != int(caps.num_topk):
            raise ValueError("top_k differs from the prepared plan")
        if binding.routing is None:
            route = type(
                "_Route",
                (),
                {
                    "score_func": binding.score_func,
                    "renormalize": binding.renormalize_topk,
                    "routed_scaling_factor": binding.routed_scaling_factor,
                    "correction_bias": binding.correction_bias,
                    "image_correction_bias": binding.image_correction_bias,
                    "image_mask": binding.image_mask,
                    "num_valid_tokens": binding.num_valid_tokens,
                },
            )()
            self._check_route(route)
        if (
            binding.routing is not None
            and binding.routed_scaling_factor != 1.0
            and caps.apply_router_weight_on_input
        ):
            raise ValueError(
                "routed_scaling_factor with caller routing is not supported when "
                "the plan applies router weights on input"
            )
        # Resolve every failure before the route kernel launches.
        pool = binding.scratch
        if not isinstance(pool, TPMoEWorkspacePool):
            raise TypeError(
                "run_sparse requires a TPMoEWorkspacePool scratch; it caches the "
                "prepared scratch buffers on the pool"
            )
        specs = self.scratch.scratch_specs()
        device = binding.hidden_states.device
        # Keyed by layout, so layers and variants with identical scratch share
        # one buffer set (callers run one pool lane in stream order).
        key = ("prepared_sparse", device, self.scratch.shapes_and_dtypes())
        buffers = pool.workspaces.get(key)
        if buffers is None:
            if pool.frozen:
                raise RuntimeError(
                    "prepared sparse needs a non-frozen TPMoEWorkspacePool for its "
                    "first call per scratch layout (pools with a shared arena are "
                    "frozen at creation and are not supported by prepared sparse)"
                )
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "prepared sparse scratch buffers are not allocated for CUDA "
                    "graph capture; make one call with this pool before capture"
                )
            # The kernels own their per-call state, as on the dense prepared
            # path. The buffers are zeroed once at allocation, outside capture.
            buffers = tuple(
                torch.zeros(spec.shape, dtype=spec.dtype, device=device)
                for spec in specs
            )
            pool.workspaces[key] = buffers
        route_cta_counts = None
        launcher_compiled_hist = getattr(self.route_launcher, "compiled_hist", None)
        launcher_is_bf16 = getattr(self.route_launcher, "is_bf16", None)
        logits_dtype = (
            binding.router_logits.dtype
            if binding.router_logits is not None
            else (
                torch.result_type(binding.hidden_states, binding.gate_weight)
                if binding.gate_weight is not None
                else None
            )
        )
        launcher_hist_ready = (
            launcher_compiled_hist is not None
            and logits_dtype is not None
            and (logits_dtype == torch.bfloat16) == launcher_is_bf16
        )
        if (
            binding.routing is None
            and self.scratch.launch_plan.implementation == "dynamic"
            and caps.quant_mode == "w4a8_mx"
            and launcher_hist_ready
        ):
            core_views = _map_core_workspace_views(
                self.scratch._core_workspace_plan,
                buffers[0],
                offset_bytes=self.scratch.layout.route_workspace_nbytes,
                capacity_nbytes=self.scratch.layout.core_workspace_nbytes,
                do_init=False,
            )
            route_cta_counts = _resolve_fused_router_cta_counts(
                hidden_states=binding.hidden_states,
                router_logits=binding.router_logits,
                gate_weight=binding.gate_weight,
                correction_bias=binding.correction_bias,
                image_correction_bias=binding.image_correction_bias,
                image_mask=binding.image_mask,
                quant_mode=caps.quant_mode,
                num_experts=caps.weight_plan.num_experts,
                top_k=int(caps.num_topk),
                materialized_intermediate=core_views.get("materialized_intermediate"),
            )
        selected = _select_sparse_routing(
            binding,
            self.route_launcher,
            out_cta_counts=route_cta_counts,
        )
        # A missing output is allocated by the expert launch, which knows the
        # output layout and rejects allocation during graph capture.
        dense = self.bind(
            a=binding.hidden_states,
            topk_ids=selected.topk_ids,
            topk_weights=selected.topk_weights,
            output=binding.output,
            scratch=buffers,
            input_scales_static=binding.input_scales_static,
            fast_math=fast_math,
            activation_amax=binding.activation_amax,
            layer_idx=binding.layer_idx,
            precomputed_cta_counts=(
                binding.routing is None and route_cta_counts is not None
            ),
        )
        result = self.run(dense)
        if binding.routing is not None and binding.routed_scaling_factor != 1.0:
            result.mul_(binding.routed_scaling_factor)
        if binding.return_routing:
            return result, selected
        return result


def variant_for(variants: Mapping[int, object], tokens: int):
    """Use an exact planned variant, otherwise the declared prefill capacity."""
    tokens = int(tokens)
    capacity = max(variants, default=0)
    if not 0 < tokens <= capacity:
        raise ValueError(
            f"token count {tokens} exceeds prepared MoE capacity {capacity}"
        )
    return variants[tokens] if tokens in variants else variants[capacity]


@dataclass(frozen=True)
class _FusedMoeCapacityState:
    variants: MappingProxyType
    a16_max_tokens: int = 0

    @property
    def __b12x_dependencies__(self):
        return tuple(self.variants.values())

    def for_tokens(
        self,
        tokens,
        *,
        a4_prefill=None,
        route_ids_dtype=torch.int32,
        has_route_map=False,
        collect_activation_amax=False,
        scales_expanded=False,
    ):
        if 0 < tokens <= self.a16_max_tokens and tokens not in self.variants:
            state = self.variants[self.a16_max_tokens]
        else:
            state = variant_for(self.variants, tokens)
        a4_prefill = state._precision_choice(a4_prefill)
        if a4_prefill is True:
            selection = dict(
                num_tokens=tokens,
                a4_prefill=True,
                route_ids_dtype=route_ids_dtype,
                has_route_map=has_route_map,
                collect_activation_amax=collect_activation_amax,
                scales_expanded=scales_expanded,
            )
            if state._a4_launch_for(**selection) is None:
                # Exact decode variants may lack A4's padded route workspace.
                # Reuse a fitting prepared variant within the same scratch arena.
                for capacity, candidate in sorted(self.variants.items()):
                    if (
                        capacity > state.scratch.caps.max_tokens
                        and candidate._a4_launch_for(**selection) is not None
                    ):
                        return candidate
        return state

    def bind(self, **kwargs):
        activations = kwargs.get("a")
        if not isinstance(activations, torch.Tensor) or activations.ndim != 2:
            raise TypeError("fused MoE binding requires a rank-two activation tensor")
        tokens = activations.shape[0]
        return self.for_tokens(
            tokens,
            a4_prefill=kwargs.get("a4_prefill"),
            route_ids_dtype=kwargs["topk_ids"].dtype,
            has_route_map=kwargs.get("route_expert_map") is not None
            or kwargs.get("output_expert_map") is not None,
            collect_activation_amax=kwargs.get("activation_amax") is not None,
            scales_expanded=kwargs.get("scales_expanded", False),
        ).bind(**kwargs)

    def run(self, binding, *, pre_phase2_event: torch.cuda.Event | None = None):
        return binding.run(pre_phase2_event=pre_phase2_event)


def _validate_trellismx_declaration(experts, capacity, routing, invocation) -> None:
    """Reject, while planning, what no TrellisMX arm executes."""

    if routing.apply_router_weight_on_input:
        raise ValueError(
            "TrellisMX applies router weights in its top-k reduction; "
            "apply_router_weight_on_input is not supported"
        )
    if routing.collect_activation_amax:
        raise ValueError("TrellisMX cannot collect activation amax")
    if capacity.route_num_experts not in (None, 0, experts.num_experts):
        raise ValueError("TrellisMX does not take expert route maps")
    if invocation.get("a4_prefill") is True:
        raise ValueError("TrellisMX has no A4 prefill precision")
    record = getattr(experts._impl.representation, "value", None)
    if record is not None:
        from ._impl import (
            _PreparedW4A8TrellisWeights,
            _require_unpacked_trellismx_fallback,
        )

        if isinstance(record, _PreparedW4A8TrellisWeights):
            _require_unpacked_trellismx_fallback(record)
        elif getattr(record, "trellis_alphabet", "e4m3") != "e4m3":
            raise ValueError(
                "non-P8 TrellisMX fallback supports alphabet='e4m3' only; "
                f"got {record.trellis_alphabet!r} (attach a P8 runtime with "
                "trellismx_p8.attach_trellismx_p8_runtime)"
            )


def plan(
    experts: PreparedExperts,
    *,
    capacity: ExecutionCapacity,
    routing: RoutingSpec | None = None,
    invocation: FrozenMapping = FrozenMapping(),
    override: MoeDecodeConfig | None = None,
    scale_expansion=None,
    activation_mode=None,
    smallm_max_tokens: int | None = None,
):
    """Declare prefill capacity and exact planned variants without GPU work."""
    if not isinstance(experts, PreparedExperts):
        raise TypeError("experts must come from canonical prepare_weights")
    if not isinstance(capacity, ExecutionCapacity):
        raise TypeError("capacity must be an ExecutionCapacity")
    routing = routing or RoutingSpec()
    if not isinstance(routing, RoutingSpec):
        raise TypeError("routing must be a RoutingSpec")
    invocation = FrozenMapping(invocation)
    if (
        invocation.get("a4_prefill") is not None
        and type(invocation["a4_prefill"]) is not bool
    ):
        raise TypeError("a4_prefill must be a boolean or None")
    a4_terms_override = invocation.get("a4_prefill_terms")
    if a4_terms_override is not None:
        if type(a4_terms_override) is not int:
            raise TypeError("a4_prefill_terms must be an integer (1 or 2)")
        if a4_terms_override not in (1, 2):
            raise ValueError("a4_prefill_terms must be 1 or 2")
    if activation_mode is not None:
        if invocation.get("a4_prefill") is True or a4_terms_override is not None:
            raise ValueError(
                "execution activation_mode cannot be combined with a4_prefill=True"
            )
        invocation = FrozenMapping({**invocation.to_dict(), "a4_prefill": False})
    roofline_allowed = True
    if "w4a16" in experts._impl.plan.quant_modes:
        w4a16_rep = experts._impl.representation_for("w4a16")
        trellis = getattr(w4a16_rep, "trellis", None)
        if trellis is not None and getattr(trellis, "intermediate_hadamard", False):
            hidden_size = int(experts._impl.plan.hidden_size)
            if (
                w4a16_rep.gate_suh is None
                or w4a16_rep.up_suh is None
                or w4a16_rep.down_svh is None
                or w4a16_rep.gate_suh.numel() != hidden_size
                or w4a16_rep.up_suh.data_ptr() != w4a16_rep.gate_suh.data_ptr()
                or w4a16_rep.down_svh.numel() != hidden_size
            ):
                roofline_allowed = False
    controls = _control_snapshot(
        experts.plan.activation.a4_prefill,
        a4_prefill_terms_override=a4_terms_override,
        w4a16_small_m_occupancy_override=invocation.get("w4a16_small_m_occupancy"),
        exl3_roofline_allowed=roofline_allowed,
    )
    if a4_terms_override is not None and (
        invocation.get("a4_prefill") is False
        or not controls["w4a16_a4_prefill_enabled"]
    ):
        raise ValueError("a4_prefill_terms requires A4 prefill capability")
    if smallm_max_tokens is not None:
        # The declaration is this package's small-M arm, so it means nothing for
        # another source format or for a bundle an attached P8 runtime serves.
        if experts._impl.source_format != "trellismx":
            raise ValueError(
                "smallm_max_tokens applies to trellismx experts; "
                f"got source_format={experts._impl.source_format!r}"
            )
        from .trellismx_p8 import trellismx_p8_attachment

        if trellismx_p8_attachment(experts) is not None:
            raise ValueError(
                "an attached P8 runtime serves every call; smallm_max_tokens "
                "does not apply to its plan"
            )
    if experts._impl.source_format == "trellismx":
        from .trellismx_p8 import plan_p8_execution, trellismx_p8_attachment

        if trellismx_p8_attachment(experts) is not None:
            # The attached runtime executes every call: plan it, not this
            # package's arms (no compile jobs and no tuning race of programs
            # that would never run).
            return plan_p8_execution(
                experts,
                capacity=capacity,
                routing=routing,
                invocation=invocation,
                override=override,
                scale_expansion=scale_expansion,
            )
        _validate_trellismx_declaration(experts, capacity, routing, invocation)
        from ._impl import _trellismx_smallm_policy

        # The small-M dispatch decision is part of what the plan compiles and
        # serves, so it is resolved once here and kept in the plan's identity.
        smallm, limit = _trellismx_smallm_policy(
            experts._impl,
            fast_math=bool(invocation.get("fast_math", True)),
            max_tokens=smallm_max_tokens,
        )
        controls = FrozenMapping(
            {
                **controls.to_dict(),
                "trellismx_smallm": smallm,
                "trellismx_smallm_limit": limit,
            }
        )
    cutoff = (
        min(experts.plan.activation.a16_max_tokens, capacity.max_tokens)
        if activation_mode is None
        else 0
    )
    counts = tuple(
        sorted(
            {
                capacity.max_tokens,
                *capacity.warmup_token_counts,
                *([cutoff] if cutoff else []),
            }
        )
    )
    from . import _impl

    fp32_atomic_source = _impl._m1_fp32_atomic_source(experts.plan._impl.source_format)
    weight_payload = _weight_payload(experts)
    scale_counts = experts._impl._micro_scale_counts()
    lsc = experts._impl.nvfp4_csf
    lsc_payload = (
        ()
        if lsc is None
        else (
            lsc.first.geometry,
            lsc.second.geometry,
            lsc.indexed_programs is not None,
            lsc.bitmap_routes,
        )
    )
    expansions = (
        {}
        if scale_expansion is None
        else dict(scale_expansion)
        if isinstance(scale_expansion, Mapping)
        else {counts[0]: scale_expansion}
    )
    if expansions and (lsc is None or set(expansions) != set(counts)):
        raise ValueError(
            "Scale expansion plans must cover every compressed MoE variant"
        )
    for tokens, expansion in expansions.items():
        if (
            not isinstance(expansion, Plan)
            or expansion.contract.component_id != "quantization.csf_block_expansion"
            or expansion.query.routes != tokens * capacity.top_k
            or expansion.query.first != lsc.first.geometry[:7] + lsc.first.geometry[9:]
            or expansion.query.second
            != lsc.second.geometry[:7] + lsc.second.geometry[9:]
        ):
            raise ValueError("Scale expansion geometry differs from its MoE variant")

    def child(tokens):
        expansion = expansions.get(tokens)
        query = _query(
            experts, capacity, tokens, routing, controls, invocation, activation_mode
        )
        declaration_invocation = FrozenMapping(
            {
                **invocation.to_dict(),
                "fp32_atomic_source": fp32_atomic_source,
                "routing": FrozenMapping(
                    {
                        "route_num_experts": query.route_num_experts,
                        "route_logits_dtype": query.route_logits_dtype,
                        "apply_router_weight_on_input": query.apply_router_weight_on_input,
                        "collect_activation_amax": query.collect_activation_amax,
                        "deterministic_output": query.deterministic_output,
                    }
                ),
                "controls": controls,
                **({"nvfp4_csf_programs": lsc_payload} if lsc_payload else {}),
                **(
                    {"w4a8_weight_pack": weight_payload["w4a8_weight_pack"]}
                    if "w4a8_weight_pack" in weight_payload
                    else {}
                ),
            }
        )

        def caps_for(config, device):
            return _lower_caps(
                query, config, experts.plan._impl, torch.device("cuda", device.ordinal)
            )

        def packed_expansion_arguments(
            config, device, scale_config=None, *, scratch=None
        ):
            if (
                lsc is None
                or config.w4a16_route_mode != "packed"
                or config.csf_inline_scales
            ):
                return None
            if scale_config is not None:
                first, second = tuple(
                    replace(
                        plane,
                        groups_per_task=scale_config.groups_per_task,
                        shared_exceptions=scale_config.shared_exceptions,
                    )
                    for plane in (lsc.first, lsc.second)
                )
                direct_routes = scale_config.direct_routes
            else:
                decoder = expansion.prepared.state if expansion is not None else lsc
                if getattr(decoder, "indexed_programs", None) is not None:
                    return None
                first, second = decoder.first, decoder.second
                direct_routes = decoder.direct_routes
            if scratch is None:
                scratch = plan_tp_moe_scratch(
                    caps_for(config, device), prewarm_launches=False
                )
            if scratch.launch_plan.implementation != "w4a16" or scratch.full_rotation:
                return None
            from b12x.moe._shared.kernels.w4a16.host import (
                route_pack_capacity,
                select_route_block_size_m,
            )

            core = scratch._core_workspace_plan
            tokens = int(scratch.launch_plan.max_tokens_per_launch)
            block_m = core.route_block_size_m or select_route_block_size_m(
                tokens, core.num_topk, core.route_E
            )
            routes, slots, blocks = route_pack_capacity(
                tokens * core.num_topk, block_m, core.route_E, topk=core.num_topk
            )
            rounded = 1 << (routes - 1).bit_length()
            threads = max(
                min(getattr(plane, "groups_per_task", 8), 8) * 32
                for plane in (first, second)
            )
            if (
                not 0 < routes <= 512
                or slots > 4096
                or rounded > 2 * threads
                or core.route_E != first.num_experts
                or routes >= 16 * core.route_E
                or (routes >= 64 and not direct_routes)
                or (core.route_E + 1) * rounded > 2**31
            ):
                return None
            return (
                first.geometry,
                second.geometry,
                (routes, block_m, max(slots, 1), max(blocks, 1)),
            )

        def split_plane_arguments(config, device, scale_config=None, *, scratch=None):
            if (
                lsc is None
                or lsc.indexed_scales is not None
                or config.csf_inline_scales
            ):
                return None
            caps = caps_for(config, device)
            if scratch is None:
                scratch = plan_tp_moe_scratch(caps, prewarm_launches=False)
            launch_plan = scratch.launch_plan
            shares_sfb = _plan_shares_csf_sfb(launch_plan, caps)
            asym_p2 = _plan_uses_asym_csf_phase2(launch_plan, caps)
            if not (shares_sfb or asym_p2):
                return None
            if shares_sfb:
                w1_scale = experts._impl.w1_blockscale
                w2_scale = experts._impl.w2_blockscale
                if (
                    not (w1_scale.is_contiguous() and w2_scale.is_contiguous())
                    or w1_scale.numel() * w1_scale.element_size()
                    < w2_scale.numel() * w2_scale.element_size()
                ):
                    return None
            if scale_config is not None:
                first, second = tuple(
                    replace(
                        plane,
                        groups_per_task=scale_config.groups_per_task,
                        shared_exceptions=scale_config.shared_exceptions,
                    )
                    for plane in (lsc.first, lsc.second)
                )
            else:
                decoder = expansion.prepared.state if expansion is not None else lsc
                first, second = decoder.first, decoder.second
            return (first.geometry, second.geometry)

        def compile_jobs(config, device):
            route_query = _route_query_from_moe(query, routing)
            caps = caps_for(config, device)
            scratch = plan_tp_moe_scratch(caps, prewarm_launches=False)
            launch_plan = scratch.launch_plan
            if expansion is None or expansion.prepared is not None:
                packed_expansions = (
                    packed_expansion_arguments(config, device, scratch=scratch),
                )
                split_expansions = (
                    split_plane_arguments(config, device, scratch=scratch),
                )
            else:
                scale_configs = (
                    (expansion.override,)
                    if expansion.override is not None
                    else tuple(
                        candidate
                        for _, candidate in expansion.contract.eligible_plan(
                            expansion.query, device.identity
                        ).candidates
                    )
                )
                packed_expansions = tuple(
                    dict.fromkeys(
                        packed_expansion_arguments(
                            config, device, scale_config, scratch=scratch
                        )
                        for scale_config in scale_configs
                    )
                )
                split_expansions = tuple(
                    dict.fromkeys(
                        split_plane_arguments(
                            config, device, scale_config, scratch=scratch
                        )
                        for scale_config in scale_configs
                    )
                )
            has_split_csf_sharing = any(
                item is not None for item in split_expansions
            ) and _plan_shares_csf_sfb(launch_plan, caps)
            needs_split_phases = has_split_csf_sharing or (
                caps.skip_zero_scatter
                and _plan_uses_split_materialized_dynamic(launch_plan, caps)
            )
            return (
                CompileJob.create(
                    "b12x.moe.fused_moe._preparation:compile_fused_moe",
                    _program_query_payload(query),
                    TUNING.encode_config(config),
                    weight_payload,
                    scale_counts,
                    CompileJob.DEVICE_ORDINAL,
                    fp32_atomic_source,
                ),
                CompileJob.create(
                    "b12x.moe.fused_moe._preparation:compile_route_topk",
                    ROUTE_TUNING.encode_query(route_query),
                    CompileJob.DEVICE_ORDINAL,
                ),
                *(
                    (
                        CompileJob.create(
                            "b12x.moe.fused_moe._preparation:compile_nvfp4_csf_programs",
                            lsc_payload,
                            CompileJob.DEVICE_ORDINAL,
                        ),
                    )
                    if lsc_payload and expansion is None
                    else ()
                ),
                *(
                    CompileJob.create(
                        "b12x.moe.fused_moe._preparation:compile_csf_packed_routes",
                        *packed_expansion,
                        CompileJob.DEVICE_ORDINAL,
                    )
                    for packed_expansion in packed_expansions
                    if packed_expansion is not None
                ),
                *(
                    CompileJob.create(
                        "b12x.moe.fused_moe._preparation:compile_csf_split_planes",
                        *split_expansion,
                        CompileJob.DEVICE_ORDINAL,
                    )
                    for split_expansion in split_expansions
                    if split_expansion is not None
                ),
                *(
                    (
                        CompileJob.create(
                            "b12x.moe.fused_moe._preparation:compile_fused_moe_split_phases",
                            _program_query_payload(query),
                            TUNING.encode_config(config),
                            weight_payload,
                            CompileJob.DEVICE_ORDINAL,
                        ),
                    )
                    if needs_split_phases
                    else ()
                ),
                *(
                    CompileJob.create(
                        "b12x.moe.fused_moe._preparation:compile_dynamic_route_plan",
                        payload,
                        CompileJob.DEVICE_ORDINAL,
                    )
                    for payload in _dynamic_route_plan_payloads(launch_plan, caps)
                ),
            )

        def memory(config, device):
            return _scratch_memory(caps_for(config, device))

        def materialize(selection, device):
            caps = caps_for(selection.config, device)
            programs = compile_fused_moe(
                _program_query_payload(query),
                TUNING.encode_config(selection.config),
                weight_payload,
                scale_counts,
                device.ordinal,
                fp32_atomic_source,
            )
            scratch = replace(
                plan_tp_moe_scratch(caps, prewarm_launches=False),
                _prewarmed_fused_launches=programs.fused_launches,
                _prewarmed_topk_sum_launches=programs.topk_sum_launches,
                _mixed_trellis_launches=programs.mixed_trellis_launches,
                _exl3_roofline_launches=programs.exl3_roofline_launches,
                _prewarmed_route_pack_launches=programs.route_pack_launches,
            )
            launchers = list(programs.launchers)
            scale_decoder = None
            if expansion is not None:
                scale_decoder = expansion.prepared.state.decoder(lsc.active)
                launchers.extend(scale_decoder.programs)
                launchers.extend(scale_decoder.routing_programs)
                launchers.extend(scale_decoder.mapped_programs)
                launchers.extend(scale_decoder.mapped_routing_programs)
            elif lsc_payload:
                launchers.extend(
                    compile_nvfp4_csf_programs(lsc_payload, device.ordinal)
                )
            packed_expansion = packed_expansion_arguments(selection.config, device)
            if packed_expansion is not None:
                packed_programs = compile_csf_packed_routes(
                    *packed_expansion, device.ordinal
                )
                scale_decoder = replace(
                    scale_decoder or lsc,
                    packed_route_geometry=packed_expansion[2],
                    packed_route_programs=packed_programs,
                )
                launchers.extend(packed_programs)
            split_expansion = split_plane_arguments(selection.config, device)
            if split_expansion is not None:
                plane1, plane2, mapped_plane1, mapped_plane2 = compile_csf_split_planes(
                    *split_expansion, device.ordinal
                )
                scale_decoder = replace(
                    scale_decoder or lsc,
                    plane1_programs=plane1,
                    plane2_programs=plane2,
                    mapped_plane1_programs=mapped_plane1,
                    mapped_plane2_programs=mapped_plane2,
                )
                launchers.extend(plane1)
                launchers.extend(plane2)
                launchers.extend(mapped_plane1)
                launchers.extend(mapped_plane2)
            if (
                split_expansion is not None
                and _plan_shares_csf_sfb(scratch.launch_plan, caps)
            ) or (
                caps.skip_zero_scatter
                and _plan_uses_split_materialized_dynamic(scratch.launch_plan, caps)
            ):
                launchers.extend(
                    compile_fused_moe_split_phases(
                        _program_query_payload(query),
                        TUNING.encode_config(selection.config),
                        weight_payload,
                        device.ordinal,
                    )
                )
            route_query = _route_query_from_moe(query, routing)
            route_launcher = compile_route_topk(
                ROUTE_TUNING.encode_query(route_query), device.ordinal
            )
            launchers.append(route_launcher)
            launchers.extend(
                compile_dynamic_route_plan(payload, device.ordinal)
                for payload in _dynamic_route_plan_payloads(scratch.launch_plan, caps)
            )
            launchers = tuple(launchers)
            carrier_tree = attach_programs(scratch, *launchers)
            load_programs(carrier_tree)
            # The small-M arm's programs hang off the compile factory's own
            # tree, not the grouped scratch, so load them here: preparation
            # loads every variant before capture, and the arm's first launch
            # may be the captured one (its Triton route pack included).
            for trellismx_programs in programs.trellismx:
                load_programs(trellismx_programs)
            execution_experts = (
                replace(experts._impl, nvfp4_csf=scale_decoder)
                if scale_decoder is not None
                else experts._impl
            )
            csf_inline_validation_cache: list[_CsfValidationCacheEntry] = []
            exec_decoder = execution_experts.nvfp4_csf
            lp = scratch.launch_plan
            if (
                exec_decoder is not None
                and lp.implementation == "micro"
                and lp.quant_mode == "nvfp4"
                and lp.decode_config.nvfp4_decode_tc
                and lp.decode_config.csf_inline_scales
            ):
                _require_matching_csf_inline_storage(exec_decoder, lsc)
                _validate_or_reuse_csf_inline_planes(
                    csf_inline_validation_cache,
                    exec_decoder.first.scales,
                    exec_decoder.second.scales,
                    k=int(lp.k),
                    n=int(lp.n),
                    num_experts=int(lp.weight_E),
                    device=lp.device,
                    activation=execution_experts.activation,
                )
            return _FusedMoeState(
                experts,
                scratch,
                selection.config,
                route_query,
                launchers,
                route_launcher,
                programs.w4a16,
                programs.compact,
                programs.nvfp4_decode_tc,
                execution_experts,
                a4_prefill=query.a4_prefill,
                trellismx_smallm_tokens=_query_smallm_tokens(query)
                if query.source_format == "trellismx"
                else None,
                trellismx_smallm_plan=_trellismx_smallm_arm(execution_experts, query),
                trellismx_programs=programs.trellismx,
                csf_inline_validation_cache=csf_inline_validation_cache,
            )

        return Plan(
            contract=TUNING,
            query=query,
            invocation=declaration_invocation,
            override=override,
            _compile_jobs=compile_jobs,
            _active_compile_jobs=compile_jobs if expansion is not None else None,
            _memory_requirements=memory,
            _materialize=materialize,
            _device=experts.device,
        )

    children = {tokens: child(tokens) for tokens in counts}
    if len(counts) == 1:
        return children[counts[0]]

    def assemble(states, device):
        del device
        return _FusedMoeCapacityState(
            MappingProxyType({tokens: states[tokens] for tokens in counts}),
            a16_max_tokens=cutoff,
        )

    return _CompositePlan(
        component_id="moe.decode",
        capacity_metadata=FrozenMapping(
            {
                "token_counts": counts,
                "top_k": capacity.top_k,
                "controls": controls,
                "invocation": invocation,
                **({"a16_max_tokens": cutoff} if cutoff else {}),
            }
        ),
        variants=children,
        _assemble=assemble,
    )


def _dynamic_route_plan_payloads(plan, caps):
    """Route-plan program identities a dynamic launch plan can reach.

    The kernel is specialized on the route-id dtype and on the tile the
    launch selects for the plan's routed rows; both are fixed by the
    declaration, so the race and the frozen serving path launch programs the
    compile jobs have already produced.
    """
    from . import _impl

    if plan.implementation != "dynamic":
        return ()
    dynamic = _dynamic_program_arguments(plan, caps)
    if not dynamic["external_route_plan"]:
        return ()
    planned = dynamic["planned_tile_m"]
    separate_w13_halves = (
        _impl._nvfp4_uses_separate_w13_halves(
            plan.quant_mode,
            plan.activation,
            dynamic["n"],
            csf_inline_scales=caps.weight_plan.csf_inline_scales,
        )
        if plan.quant_mode == "nvfp4"
        else None
    )
    tiles = (
        (
            int(
                _impl._select_dynamic_tile_mn(
                    plan.routed_rows,
                    dynamic["n"],
                    plan.quant_mode,
                    num_experts=plan.weight_E,
                    activation=plan.activation,
                    planned_tile_m=planned,
                    separate_w13_halves=separate_w13_halves,
                )[0]
            ),
        )
        if planned is not None
        else (16, 32, 64, 128)
    )
    if dynamic["prequantized_input"]:
        w4a8_repacked = bool(dynamic["w4a8_repacked"])
        w4a8_n64_repacked = bool(dynamic["w4a8_n64_repacked"])
        raw_routes = bool(dynamic["raw_routes"])
        det = bool(plan.deterministic_output)
        w4a8_trellis = bool(caps.weight_plan.trellis_bits)
        trellis_codebook, _, _ = _trellis_kernel_options(plan)
        exact_m = plan.routed_rows // plan.num_topk
        payloads = []
        for tile in tiles:
            materialize_intermediate = (
                not raw_routes
                and _impl._w4a8_dynamic_materialized_enabled(
                    quant_mode=plan.quant_mode,
                    activation=plan.activation,
                    num_tokens=exact_m,
                    routed_rows=plan.routed_rows,
                    num_experts=plan.weight_E,
                    k=plan.k,
                    n=dynamic["n"],
                    w4a8_repacked=w4a8_repacked,
                    share_input_across_experts=bool(
                        dynamic["share_input_across_experts"]
                    ),
                    deterministic_output=det,
                    planned_tile_m=tile,
                    trellis_codebook=trellis_codebook,
                )
            ) or w4a8_n64_repacked
            full_route_plan = bool(
                materialize_intermediate
                and (
                    tile in {16, 64, 128}
                    or (
                        tile == 32
                        and not w4a8_n64_repacked
                        and dynamic.get("packed_m32", False)
                    )
                )
                and not dynamic["direct_routing"]
                and not w4a8_trellis
            )
            for ids_dtype in ("int32", "int64"):
                payloads.append(
                    {
                        "num_experts": int(plan.weight_E),
                        "tile_m": tile,
                        "ids_dtype": ids_dtype,
                        "prequantized_input": True,
                        "num_topk": int(plan.num_topk),
                        "full_route_plan": full_route_plan,
                        "store_pair_idx": bool(det or raw_routes),
                    }
                )
        return tuple(payloads)
    return tuple(
        {
            "num_experts": int(plan.weight_E),
            "tile_m": tile,
            "ids_dtype": ids_dtype,
            "use_pdl": _impl._dynamic_pdl_supported(
                external_route_plan=True,
                quant_mode=plan.quant_mode,
                activation=plan.activation,
            ),
        }
        for tile in tiles
        for ids_dtype in ("int32", "int64")
    )


def _dynamic_route_plan_pdl_key(payload, ordinal):
    del payload
    return sm120_consumer_pdl_enabled(ordinal, default=True)


@program_cache(scope="preparation", context_key=_dynamic_route_plan_pdl_key)
def compile_dynamic_route_plan(payload, ordinal):
    """Compile the Triton route-plan program for one dynamic MoE launch."""
    from triton.runtime.jit import MockTensor
    from . import _impl

    payload = dict(payload)
    num_experts = int(payload["num_experts"])
    tile_m = int(payload["tile_m"])
    ids_dtype = getattr(torch, payload["ids_dtype"])
    block_e = 1 << (num_experts - 1).bit_length()
    if payload.get("prequantized_input", False):
        num_topk = int(payload["num_topk"])
        full_route_plan = bool(payload["full_route_plan"])
        store_pair_idx = bool(payload["store_pair_idx"])
        rows = _impl._DYNAMIC_PREQUANT_EXTERNAL_ROUTE_PLAN_MAX_ROWS
        compiled = []
        with torch.cuda.device(ordinal):
            compiled.append(
                _impl._prequant_route_init_zero_kernel.warmup(
                    MockTensor(torch.int32, (num_experts,)),
                    MockTensor(torch.int32, (num_experts,)),
                    MockTensor(torch.int32, (1,)),
                    MockTensor(torch.int32, (1,)),
                    MockTensor(torch.int32, (1,)),
                    MockTensor(torch.int32, (1,)),
                    NUM_EXPERTS=num_experts,
                    BLOCK_E=block_e,
                    RESET_BARRIER=not full_route_plan,
                    num_warps=4,
                    grid=(1,),
                )
            )
            compiled.append(
                _impl._prequant_route_hist_kernel.warmup(
                    MockTensor(ids_dtype, (rows,)),
                    MockTensor(torch.int32, (num_experts,)),
                    rows,
                    NUM_EXPERTS=num_experts,
                    BLOCK_ROUTES=_impl._PREQUANT_ROUTE_HIST_BLOCK,
                    num_warps=4,
                    grid=(1,),
                )
            )
            compiled.append(
                _impl._prequant_route_prefix_kernel.warmup(
                    MockTensor(torch.int32, (num_experts,)),
                    MockTensor(torch.int32, (num_experts + 1,)),
                    NUM_EXPERTS=num_experts,
                    TILE_M=tile_m,
                    BLOCK_E=block_e,
                    num_warps=4,
                    grid=(1,),
                )
            )
            if full_route_plan:
                compiled.append(
                    _impl._prequant_route_scatter_kernel.warmup(
                        MockTensor(ids_dtype, (rows,)),
                        MockTensor(torch.float32, (rows,)),
                        MockTensor(torch.int32, (num_experts,)),
                        MockTensor(torch.int32, (num_experts,)),
                        MockTensor(torch.int32, (num_experts + 1,)),
                        MockTensor(torch.int32, (rows,)),
                        MockTensor(torch.float32, (rows,)),
                        MockTensor(torch.int32, (rows,)),
                        MockTensor(torch.int32, (rows,)),
                        rows,
                        5,
                        NUM_EXPERTS=num_experts,
                        NUM_TOPK=num_topk,
                        TILE_M=tile_m,
                        BLOCK_ROUTES=_impl._PREQUANT_ROUTE_SCATTER_BLOCK,
                        STORE_PAIR_IDX=store_pair_idx,
                        num_warps=4,
                        grid=(1,),
                    )
                )
        return tuple(compiled)
    rows = _impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_MAX_ROWS
    use_pdl = bool(
        payload.get("use_pdl", False)
        and sm120_consumer_pdl_enabled(ordinal, default=True)
    )
    with torch.cuda.device(ordinal):
        return _impl._dynamic_route_plan_kernel.warmup(
            MockTensor(ids_dtype, (rows,)),
            MockTensor(torch.int32, (num_experts,)),
            MockTensor(torch.int32, (num_experts + 1,)),
            MockTensor(torch.int32, (1,)),
            MockTensor(torch.int32, (1,)),
            MockTensor(torch.int32, (1,)),
            MockTensor(torch.int32, (1,)),
            rows,
            NUM_EXPERTS=num_experts,
            TILE_M=tile_m,
            BLOCK_E=block_e,
            BLOCK_ROUTES=_impl._DYNAMIC_EXTERNAL_ROUTE_PLAN_BLOCK_ROUTES,
            USE_PDL=use_pdl,
            num_warps=8,
            launch_pdl=use_pdl,
            grid=(1,),
        )


@program_cache(scope="preparation")
def compile_route_topk(query_payload, ordinal):
    """Compile the exact Triton route program from immutable ABI metadata."""
    import triton
    from b12x.moe._shared.routing import _route_topk_kernel
    from ._tuning import MoeRouteQuery

    query = MoeRouteQuery(**dict(query_payload))
    ROUTE_TUNING.validate_query(query, None)
    block_e = triton.next_power_of_2(query.num_experts)
    topk_block = triton.next_power_of_2(query.top_k)
    use_pdl = get_sm_version(ordinal) >= 120
    with torch.cuda.device(ordinal):
        return _route_topk_kernel.warmup(
            getattr(torch, query.logits_dtype),
            torch.float32,
            torch.int32,
            torch.float32,
            torch.float32,
            torch.float32,
            torch.bool if query.has_image_mask else torch.float32,
            query.logits_row_stride,
            query.topk_row_stride,
            query.ids_row_stride,
            query.weights_row_stride,
            1 if query.has_correction_bias else 0,
            1 if query.has_image_correction_bias else 0,
            1 if query.has_image_mask else 0,
            query.routed_scaling_factor,
            query.num_experts,
            torch.int32,
            BLOCK_E=block_e,
            TOP_K=query.top_k,
            TOPK_BLOCK=topk_block,
            RENORMALIZE=query.renormalize,
            SCORE_FUNC=query.score_func,
            HAS_CORRECTION_BIAS=query.has_correction_bias,
            HAS_IMAGE_BIAS=query.has_image_correction_bias,
            HAS_VALID_TOKENS=query.has_valid_tokens,
            USE_PDL=use_pdl,
            num_warps=4 if block_e <= 512 else 8,
            grid=(query.num_tokens,),
        )


@dataclass(frozen=True)
class _RouteTopKState:
    query: object
    launcher: object

    @property
    def __b12x_dependencies__(self):
        return (self.launcher,)

    def run(self, router_logits, topk_logits, topk_ids, topk_weights, **kwargs):
        from b12x.moe._shared.routing import route_topk

        if (
            tuple(router_logits.shape)
            != (self.query.num_tokens, self.query.num_experts)
            or tuple(topk_logits.shape) != (self.query.num_tokens, self.query.top_k)
            or router_logits.stride(0) != self.query.logits_row_stride
            or topk_logits.stride(0) != self.query.topk_row_stride
            or topk_ids.stride(0) != self.query.ids_row_stride
            or topk_weights.stride(0) != self.query.weights_row_stride
        ):
            raise ValueError("routing tensors differ from the prepared top-k ABI")
        for name, expected in (
            ("renormalize", self.query.renormalize),
            ("score_func", self.query.score_func),
            ("routed_scaling_factor", self.query.routed_scaling_factor),
        ):
            actual = kwargs.pop(name, expected)
            if actual != expected:
                raise ValueError(f"{name} differs from the prepared route invocation")
        correction_bias = kwargs.pop("correction_bias", None)
        image_correction_bias = kwargs.pop("image_correction_bias", None)
        image_mask = kwargs.pop("image_mask", None)
        num_valid_tokens = kwargs.pop("num_valid_tokens", None)
        if (num_valid_tokens is not None) != self.query.has_valid_tokens:
            raise ValueError(
                "valid-token count differs from the prepared route invocation"
            )
        if (correction_bias is not None) != self.query.has_correction_bias:
            raise ValueError(
                "correction bias differs from the prepared route invocation"
            )
        if (
            image_correction_bias is not None
        ) != self.query.has_image_correction_bias or (
            image_mask is not None
        ) != self.query.has_image_mask:
            raise ValueError(
                "image routing controls differ from the prepared route invocation"
            )
        route_topk(
            router_logits,
            topk_logits,
            topk_ids,
            topk_weights,
            renormalize=self.query.renormalize,
            score_func=self.query.score_func,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=self.query.routed_scaling_factor,
            _launcher=self.launcher,
            **kwargs,
        )


@dataclass(frozen=True)
class _FC2State:
    experts: PreparedExperts
    query: object
    launcher: object

    @property
    def __b12x_dependencies__(self):
        return (self.launcher,)

    def run(self, intermediate, route_expert_ids, route_weights, *, output=None):
        from ._impl import run_w4a16_fc2_e8m0

        if int(intermediate.shape[0]) > self.query.max_routes:
            raise ValueError("FC2 route count exceeds prepared capacity")
        if (
            str(route_expert_ids.dtype).removeprefix("torch.")
            != self.query.route_ids_dtype
        ):
            raise TypeError("FC2 route-ID dtype differs from the prepared plan")
        return run_w4a16_fc2_e8m0(
            intermediate,
            self.experts._impl,
            route_expert_ids,
            route_weights,
            output=output,
            launcher=self.launcher,
        )


def plan_route_topk(
    invocation: RouteTopKInvocation,
    *,
    override=None,
    declaration_invocation: FrozenMapping = FrozenMapping(),
) -> Plan:
    if not isinstance(invocation, RouteTopKInvocation):
        raise TypeError("route_topk preparation requires RouteTopKInvocation")
    query = invocation.query()
    declaration_invocation = FrozenMapping(declaration_invocation)

    def jobs(config, device):
        return (
            CompileJob.create(
                "b12x.moe.fused_moe._preparation:compile_route_topk",
                ROUTE_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, device):
        launcher = compile_route_topk(ROUTE_TUNING.encode_query(query), device.ordinal)
        load_programs(launcher)
        return _RouteTopKState(query, launcher)

    return Plan(
        contract=ROUTE_TUNING,
        query=query,
        invocation=declaration_invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )


@program_cache(scope="preparation")
def compile_fc2(query_payload, ordinal):
    """Resolve the exact standalone FC2 launcher retained by its prepared plan."""
    from ._tuning import MoeFC2Query

    query = MoeFC2Query(**dict(query_payload))
    FC2_TUNING.validate_query(query, None)
    from b12x.moe._shared.kernels.w4a16.kernel.direct_launch import (
        _compile_w4a16_fc2_direct,
    )

    return _compile_w4a16_fc2_direct(
        hidden_size=query.hidden_size,
        intermediate_size=query.intermediate_size,
        num_experts=query.num_experts,
        topk_ids_dtype=getattr(torch, query.route_ids_dtype),
        device=torch.device("cuda", ordinal),
    )


def plan_fc2(
    experts: PreparedExperts,
    invocation: FC2Invocation,
    *,
    override=None,
    declaration_invocation: FrozenMapping = FrozenMapping(),
) -> Plan:
    if not isinstance(experts, PreparedExperts):
        raise TypeError("FC2 preparation requires canonical PreparedExperts")
    if experts.plan._impl.source_format in (*BLOCK_CODECS, "nrv1", "nrv2"):
        raise NotImplementedError("standalone IQ2_XS FC2 is unsupported; use fused MoE")
    if not isinstance(invocation, FC2Invocation):
        raise TypeError("FC2 preparation requires FC2Invocation")
    from ._tuning import MoeFC2Query

    query = MoeFC2Query(
        max_routes=invocation.max_routes,
        hidden_size=experts.hidden_size,
        intermediate_size=experts.intermediate_size,
        num_experts=experts.num_experts,
        route_ids_dtype=invocation.route_ids_dtype,
    )
    declaration_invocation = FrozenMapping(declaration_invocation)

    def jobs(config, device):
        return (
            CompileJob.create(
                "b12x.moe.fused_moe._preparation:compile_fc2",
                FC2_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def materialize(selection, device):
        launcher = compile_fc2(FC2_TUNING.encode_query(query), device.ordinal)
        load_programs(launcher)
        return _FC2State(experts, query, launcher)

    return Plan(
        contract=FC2_TUNING,
        query=query,
        invocation=declaration_invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
        _device=experts.device,
    )


def _normalize_dtype_name(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, torch.dtype):
        return str(dtype).removeprefix("torch.")
    if isinstance(dtype, str):
        return dtype.removeprefix("torch.")
    raise TypeError(f"expected torch.dtype or str, got {type(dtype).__name__}")


@dataclass(frozen=True, kw_only=True)
class Nvfp4DecodeTcDirectPoolInvocation:
    """Immutable declaration for a prepared NVFP4 decode TC direct-pool MoE plan."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_experts: int
    ids_dtype: torch.dtype | str = torch.int32
    weights_dtype: torch.dtype | str = torch.float32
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

    def query(self) -> MoeNvfp4DecodeTcDirectPoolQuery:
        from b12x.moe._shared.kernels.nvfp4_decode_tc import (
            _normalize_nvfp4_decode_tc_activation_params,
        )

        act, lim, alpha, beta = _normalize_nvfp4_decode_tc_activation_params(
            activation=self.activation,
            swiglu_limit=self.swiglu_limit,
            swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
            swiglu_alpha=self.swiglu_alpha,
            swiglu_beta=self.swiglu_beta,
        )
        return MoeNvfp4DecodeTcDirectPoolQuery(
            max_tokens=int(self.max_tokens),
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            top_k=int(self.top_k),
            num_experts=int(self.num_experts),
            ids_dtype=_normalize_dtype_name(self.ids_dtype),
            weights_dtype=_normalize_dtype_name(self.weights_dtype),
            activation=act,
            w13_layout=str(self.w13_layout),
            per_expert_a1=bool(self.per_expert_a1),
            per_expert_a2=bool(self.per_expert_a2),
            swiglu_limit=lim,
            swiglu_clamp_after_silu=bool(self.swiglu_clamp_after_silu),
            swiglu_alpha=alpha if act == "swigluoai_uninterleave" else None,
            swiglu_beta=beta if act == "swigluoai_uninterleave" else None,
            fast_math=bool(self.fast_math),
            csf_inline_scales=bool(self.csf_inline_scales),
        )


@dataclass(frozen=True)
class _Nvfp4DecodeTcDirectPoolState:
    query: MoeNvfp4DecodeTcDirectPoolQuery
    compiled: object
    device: torch.device

    def run(
        self,
        *,
        a: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        device_pool: torch.Tensor,
        active_count: torch.Tensor,
        active_expert_ids: torch.Tensor,
        gather_src_slots: torch.Tensor,
        a1_gscale: torch.Tensor,
        w1_alphas: torch.Tensor,
        a2_gscale: torch.Tensor,
        w2_alphas: torch.Tensor,
        scratch: torch.Tensor,
        output: torch.Tensor,
        slab_bytes: int,
        off_w1: int,
        off_w2: int,
        off_w1s: int,
        off_w2s: int,
        w1s_csf: torch.Tensor | None = None,
        w2s_csf: torch.Tensor | None = None,
        csf_scales_validated: bool = False,
    ) -> torch.Tensor:
        from b12x.moe._shared.kernels.nvfp4_decode_tc import launch_nvfp4_decode_tc

        query = self.query
        if _normalize_dtype_name(local_ids.dtype) != query.ids_dtype:
            raise TypeError(
                f"NVFP4 decode TC direct-pool ids dtype {local_ids.dtype} "
                f"differs from prepared {query.ids_dtype}"
            )
        if _normalize_dtype_name(local_weights.dtype) != query.weights_dtype:
            raise TypeError(
                f"NVFP4 decode TC direct-pool weights dtype {local_weights.dtype} "
                f"differs from prepared {query.weights_dtype}"
            )
        if (int(a1_gscale.numel()) > 1) != query.per_expert_a1:
            raise ValueError(
                "NVFP4 decode TC direct-pool a1_gscale granularity differs from prepared plan"
            )
        if (int(a2_gscale.numel()) > 1) != query.per_expert_a2:
            raise ValueError(
                "NVFP4 decode TC direct-pool a2_gscale granularity differs from prepared plan"
            )
        if query.csf_inline_scales:
            if w1s_csf is None or w2s_csf is None:
                raise ValueError(
                    "NVFP4 decode TC direct-pool plan prepared with csf_inline_scales=True "
                    "requires w1s_csf and w2s_csf scale planes"
                )
            w1s_base = w1s_csf
            w2s_base = w2s_csf
            eff_off_w1s = 0
            eff_off_w2s = 0
            eff_w1s_stride = 0
            eff_w2s_stride = 0
        else:
            if w1s_csf is not None or w2s_csf is not None:
                raise ValueError(
                    "NVFP4 decode TC direct-pool plan was prepared with csf_inline_scales=False "
                    "and does not accept external CSF scale planes"
                )
            w1s_base = device_pool
            w2s_base = device_pool
            eff_off_w1s = int(off_w1s)
            eff_off_w2s = int(off_w2s)
            eff_w1s_stride = int(slab_bytes)
            eff_w2s_stride = int(slab_bytes)
        return launch_nvfp4_decode_tc(
            a=a,
            topk_ids=local_ids,
            topk_weights=local_weights,
            w1_base=device_pool,
            w1s_base=w1s_base,
            w2_base=device_pool,
            w2s_base=w2s_base,
            w1_alphas=w1_alphas,
            w2_alphas=w2_alphas,
            a1_gscale=a1_gscale,
            a2_gscale=a2_gscale,
            scratch=scratch,
            output=output,
            num_experts=query.num_experts,
            inter=query.intermediate_size,
            activation=query.activation,
            w13_layout=query.w13_layout,
            swiglu_limit=query.swiglu_limit,
            swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
            swiglu_alpha=query.swiglu_alpha,
            swiglu_beta=query.swiglu_beta,
            fast_math=query.fast_math,
            off_w1=int(off_w1),
            off_w1s=eff_off_w1s,
            off_w2=int(off_w2),
            off_w2s=eff_off_w2s,
            w1_expert_stride=int(slab_bytes),
            w1s_expert_stride=eff_w1s_stride,
            w2_expert_stride=int(slab_bytes),
            w2s_expert_stride=eff_w2s_stride,
            active_count=active_count,
            active_expert_ids=active_expert_ids,
            gather_src_slots=gather_src_slots,
            csf_inline_scales=query.csf_inline_scales,
            csf_scales_validated=bool(csf_scales_validated),
            compiled=self.compiled,
            max_tokens=query.max_tokens,
        )


@program_cache(scope="preparation")
def compile_nvfp4_decode_tc_direct_pool(query_payload, ordinal):
    """Compile the 4-kernel NVFP4 decode TC direct-pool bundle inside CompilePool."""
    from b12x.moe._shared.kernels.nvfp4_decode_tc import compile_nvfp4_decode_tc

    query = MoeNvfp4DecodeTcDirectPoolQuery(**dict(query_payload))
    NVFP4_DECODE_TC_DIRECT_POOL_TUNING.validate_query(query, None)
    return compile_nvfp4_decode_tc(
        m=query.max_tokens,
        k=query.hidden_size,
        inter=query.intermediate_size,
        top_k=query.top_k,
        num_experts=query.num_experts,
        ids_dtype=getattr(torch, query.ids_dtype),
        weights_dtype=getattr(torch, query.weights_dtype),
        activation=query.activation,
        w13_layout=query.w13_layout,
        per_expert_a1=query.per_expert_a1,
        per_expert_a2=query.per_expert_a2,
        swiglu_limit=query.swiglu_limit,
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        swiglu_alpha=query.swiglu_alpha,
        swiglu_beta=query.swiglu_beta,
        fast_math=query.fast_math,
        use_slot_map=True,
        csf_inline_scales=query.csf_inline_scales,
        device_ordinal=int(ordinal),
    )


def plan_nvfp4_decode_tc_direct_pool(
    invocation: Nvfp4DecodeTcDirectPoolInvocation,
    *,
    device: torch.device | str | None = None,
    override=None,
    declaration_invocation: FrozenMapping = FrozenMapping(),
) -> Plan:
    """Declare a first-class PreparationSession Plan for NVFP4 decode TC direct-pool MoE."""
    if not isinstance(invocation, Nvfp4DecodeTcDirectPoolInvocation):
        raise TypeError(
            "NVFP4 decode TC direct-pool preparation requires Nvfp4DecodeTcDirectPoolInvocation"
        )
    query = invocation.query()
    NVFP4_DECODE_TC_DIRECT_POOL_TUNING.validate_query(query, None)
    declaration_invocation = FrozenMapping(declaration_invocation)
    plan_device = None if device is None else torch.device(device)

    def jobs(config, detected_device):
        return (
            CompileJob.create(
                "b12x.moe.fused_moe._preparation:compile_nvfp4_decode_tc_direct_pool",
                NVFP4_DECODE_TC_DIRECT_POOL_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory_requirements(config, detected_device):
        from b12x.moe._shared.kernels.nvfp4_decode_tc import (
            nvfp4_decode_tc_scratch_nbytes,
        )

        target_device = (
            torch.device("cuda", detected_device.ordinal)
            if detected_device is not None and detected_device.ordinal is not None
            else (plan_device if plan_device is not None else torch.device("cpu"))
        )
        nbytes = nvfp4_decode_tc_scratch_nbytes(
            query.max_tokens,
            query.hidden_size,
            query.intermediate_size,
            query.top_k,
        )
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    "nvfp4_decode_tc_direct_pool",
                    nbytes=nbytes,
                    device=target_device,
                ),
            )
        )

    def materialize(selection, detected_device):
        bundle = compile_nvfp4_decode_tc_direct_pool(
            NVFP4_DECODE_TC_DIRECT_POOL_TUNING.encode_query(query),
            detected_device.ordinal,
        )
        load_programs(bundle)
        state = _Nvfp4DecodeTcDirectPoolState(
            query=query,
            compiled=bundle,
            device=torch.device("cuda", detected_device.ordinal),
        )
        return attach_programs(state, *bundle)

    return Plan(
        contract=NVFP4_DECODE_TC_DIRECT_POOL_TUNING,
        query=query,
        invocation=declaration_invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=memory_requirements,
        _materialize=materialize,
        _device=plan_device,
    )


@dataclass(frozen=True, kw_only=True)
class W4a8TinyDecodeDirectPoolInvocation:
    """Immutable declaration for a prepared W4A8 tiny-decode direct-pool MoE plan."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_experts: int
    ids_dtype: torch.dtype | str = torch.int32
    weights_dtype: torch.dtype | str = torch.float32
    activation: str = "silu"
    swiglu_limit: float | None = None
    relu2_clamp_scale: float | None = None
    weight_pack: str = W4A8_DEFAULT_WEIGHT_PACK
    use_pdl: bool | None = None

    def query(self) -> MoeW4a8TinyDecodeDirectPoolQuery:
        if isinstance(self.swiglu_limit, bool):
            raise TypeError("swiglu_limit must be a positive finite float, got bool")
        if isinstance(self.relu2_clamp_scale, bool):
            raise TypeError(
                "relu2_clamp_scale must be a positive finite float, got bool"
            )
        return MoeW4a8TinyDecodeDirectPoolQuery(
            max_tokens=int(self.max_tokens),
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            top_k=int(self.top_k),
            num_experts=int(self.num_experts),
            ids_dtype=_normalize_dtype_name(self.ids_dtype),
            weights_dtype=_normalize_dtype_name(self.weights_dtype),
            activation=str(self.activation),
            swiglu_limit=None
            if self.swiglu_limit is None
            else float(self.swiglu_limit),
            relu2_clamp_scale=(
                None
                if self.relu2_clamp_scale is None
                else float(self.relu2_clamp_scale)
            ),
            weight_pack=normalize_w4a8_weight_pack(self.weight_pack),
            use_pdl=None if self.use_pdl is None else bool(self.use_pdl),
        )


@dataclass(frozen=True, kw_only=True)
class _W4a8TinyDecodeDirectPoolState:
    query: MoeW4a8TinyDecodeDirectPoolQuery
    compiled: object
    device: torch.device

    def run(
        self,
        *,
        a: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        device_pool: torch.Tensor,
        active_count: torch.Tensor,
        gather_src_slots: torch.Tensor,
        wait_comp_slots: torch.Tensor,
        scratch: torch.Tensor,
        output: torch.Tensor,
        slab_bytes: int,
        off_w1: int,
        off_w2: int,
        off_w1s: int,
        off_w2s: int,
        filter_mode: int = 0,
        zero_output: bool = True,
    ) -> torch.Tensor:
        from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
            launch_w4a8_tiny_decode_direct_pool,
        )

        query = self.query
        if _normalize_dtype_name(local_ids.dtype) != query.ids_dtype:
            raise TypeError(
                f"W4A8 tiny decode direct-pool ids dtype {local_ids.dtype} "
                f"differs from prepared {query.ids_dtype}"
            )
        if _normalize_dtype_name(local_weights.dtype) != query.weights_dtype:
            raise TypeError(
                f"W4A8 tiny decode direct-pool weights dtype {local_weights.dtype} "
                f"differs from prepared {query.weights_dtype}"
            )
        if (
            a.device.type == "cuda"
            and self.device.type == "cuda"
            and a.device != self.device
        ):
            raise ValueError(
                f"W4A8 tiny decode direct-pool input device {a.device} "
                f"differs from prepared {self.device}"
            )
        return launch_w4a8_tiny_decode_direct_pool(
            self.compiled,
            x=a,
            device_pool=device_pool,
            active_count=active_count,
            gather_src_slots=gather_src_slots,
            wait_comp_slots=wait_comp_slots,
            scratch=scratch,
            topk_ids=local_ids,
            topk_weights=local_weights,
            out=output,
            slab_bytes=slab_bytes,
            off_w1=off_w1,
            off_w2=off_w2,
            off_w1s=off_w1s,
            off_w2s=off_w2s,
            filter_mode=filter_mode,
            zero_output=bool(zero_output),
        )


def _w4a8_tiny_decode_direct_pool_pdl_key(query_payload, ordinal):
    use_pdl = dict(query_payload).get("use_pdl")
    if use_pdl is None:
        return sm120_consumer_pdl_enabled(ordinal, default=True)
    return bool(use_pdl)


@program_cache(scope="preparation", context_key=_w4a8_tiny_decode_direct_pool_pdl_key)
def compile_w4a8_tiny_decode_direct_pool_plan(query_payload, ordinal):
    from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
        compile_w4a8_tiny_decode_direct_pool,
    )

    query = MoeW4a8TinyDecodeDirectPoolQuery(**dict(query_payload))
    W4A8_TINY_DECODE_DIRECT_POOL_TUNING.validate_query(query, None)
    return compile_w4a8_tiny_decode_direct_pool(
        m=query.max_tokens,
        k=query.hidden_size,
        inter=query.intermediate_size,
        top_k=query.top_k,
        num_experts=query.num_experts,
        ids_dtype=getattr(torch, query.ids_dtype),
        activation=query.activation,
        swiglu_limit=query.swiglu_limit,
        relu2_clamp_scale=query.relu2_clamp_scale,
        weight_pack=query.weight_pack,
        use_pdl=query.use_pdl,
        device_ordinal=int(ordinal),
    )


def plan_w4a8_tiny_decode_direct_pool(
    invocation: W4a8TinyDecodeDirectPoolInvocation,
    *,
    device: torch.device | str | None = None,
    override=None,
    declaration_invocation: FrozenMapping = FrozenMapping(),
) -> Plan:
    if not isinstance(invocation, W4a8TinyDecodeDirectPoolInvocation):
        raise TypeError(
            "W4A8 tiny decode direct-pool preparation requires W4a8TinyDecodeDirectPoolInvocation"
        )
    from b12x.moe._shared.kernels.w4a8_tiny_decode_direct_pool import (
        w4a8_tiny_decode_direct_pool_scratch_nbytes,
    )

    query = invocation.query()
    W4A8_TINY_DECODE_DIRECT_POOL_TUNING.validate_query(query, None)
    declaration_invocation = FrozenMapping(declaration_invocation)
    plan_device = None if device is None else torch.device(device)
    inter_nbytes = w4a8_tiny_decode_direct_pool_scratch_nbytes(
        query.max_tokens,
        query.intermediate_size,
        query.top_k,
        query.activation,
    )

    def jobs(config, detected_device):
        return (
            CompileJob.create(
                "b12x.moe.fused_moe._preparation:compile_w4a8_tiny_decode_direct_pool_plan",
                W4A8_TINY_DECODE_DIRECT_POOL_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory_requirements(config, detected_device):
        target_device = (
            torch.device("cuda", detected_device.ordinal)
            if detected_device is not None and detected_device.ordinal is not None
            else (plan_device if plan_device is not None else torch.device("cpu"))
        )
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    "w4a8_tiny_decode_direct_pool",
                    nbytes=inter_nbytes,
                    device=target_device,
                ),
            )
        )

    def materialize(selection, detected_device):
        bundle = compile_w4a8_tiny_decode_direct_pool_plan(
            W4A8_TINY_DECODE_DIRECT_POOL_TUNING.encode_query(query),
            detected_device.ordinal,
        )
        load_programs(bundle)
        state = _W4a8TinyDecodeDirectPoolState(
            query=query,
            compiled=bundle,
            device=torch.device("cuda", detected_device.ordinal),
        )
        return attach_programs(state, *bundle)

    return Plan(
        contract=W4A8_TINY_DECODE_DIRECT_POOL_TUNING,
        query=query,
        invocation=declaration_invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=memory_requirements,
        _materialize=materialize,
        _device=plan_device,
    )


@dataclass(frozen=True, kw_only=True)
class Nvfp4PrefillDirectPoolInvocation:
    """Immutable declaration for a prepared NVFP4 prefill direct-pool MoE plan."""

    max_tokens: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_experts: int
    ids_dtype: torch.dtype | str = torch.int32
    weights_dtype: torch.dtype | str = torch.float32
    w13_layout: str = "w13"
    source_tile_m: int = 64
    share_a1_gscale: bool = False
    per_expert_a2: bool = True
    swiglu_limit: float | None = None
    swiglu_clamp_after_silu: bool = False
    fast_math: bool = True
    csf_inline_scales: bool = False
    reserve_sms: int = 0

    def query(self) -> MoeNvfp4PrefillDirectPoolQuery:
        lim = (
            None
            if (self.swiglu_limit is None or float(self.swiglu_limit) >= 1.0e30)
            else float(self.swiglu_limit)
        )
        return MoeNvfp4PrefillDirectPoolQuery(
            max_tokens=int(self.max_tokens),
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            top_k=int(self.top_k),
            num_experts=int(self.num_experts),
            ids_dtype=_normalize_dtype_name(self.ids_dtype),
            weights_dtype=_normalize_dtype_name(self.weights_dtype),
            w13_layout=str(self.w13_layout),
            source_tile_m=int(self.source_tile_m),
            share_a1_gscale=bool(self.share_a1_gscale),
            per_expert_a2=bool(self.per_expert_a2),
            swiglu_limit=lim,
            swiglu_clamp_after_silu=bool(self.swiglu_clamp_after_silu),
            fast_math=bool(self.fast_math),
            csf_inline_scales=bool(self.csf_inline_scales),
            reserve_sms=self.reserve_sms,
        )


@dataclass(frozen=True)
class _Nvfp4PrefillDirectPoolState:
    query: MoeNvfp4PrefillDirectPoolQuery
    prepare_unmasked: tuple[object, object, object, object, object]
    prepare_masked: tuple[object, object, object, object, object]
    wave: tuple[object, object]
    device: torch.device
    max_active_clusters: int

    def run_prepare(
        self,
        *,
        a: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        a1_gscale: torch.Tensor,
        scratch: torch.Tensor,
        expert_tile_base: torch.Tensor,
        output: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
            launch_nvfp4_prefill_direct_pool_prepare,
        )

        query = self.query
        if a.ndim != 2 or tuple(a.shape) != (query.max_tokens, query.hidden_size):
            raise ValueError(
                f"NVFP4 prefill direct-pool input shape {tuple(a.shape)} "
                f"differs from prepared ({query.max_tokens}, {query.hidden_size})"
            )
        if tuple(topk_ids.shape) != (query.max_tokens, query.top_k):
            raise ValueError(
                f"NVFP4 prefill direct-pool topk_ids shape {tuple(topk_ids.shape)} "
                f"differs from prepared ({query.max_tokens}, {query.top_k})"
            )
        if tuple(topk_weights.shape) != (query.max_tokens, query.top_k):
            raise ValueError(
                f"NVFP4 prefill direct-pool topk_weights shape {tuple(topk_weights.shape)} "
                f"differs from prepared ({query.max_tokens}, {query.top_k})"
            )
        if _normalize_dtype_name(topk_ids.dtype) != query.ids_dtype:
            raise TypeError(
                f"NVFP4 prefill direct-pool ids dtype {topk_ids.dtype} "
                f"differs from prepared {query.ids_dtype}"
            )
        if _normalize_dtype_name(topk_weights.dtype) != query.weights_dtype:
            raise TypeError(
                f"NVFP4 prefill direct-pool weights dtype {topk_weights.dtype} "
                f"differs from prepared {query.weights_dtype}"
            )
        min_a1 = 1 if query.share_a1_gscale else query.num_experts
        if int(a1_gscale.numel()) < min_a1:
            raise ValueError(
                f"NVFP4 prefill direct-pool a1_gscale requires >= {min_a1} entries, "
                f"got {int(a1_gscale.numel())}"
            )
        compiled = (
            self.prepare_masked
            if num_valid_tokens is not None
            else self.prepare_unmasked
        )
        launch_nvfp4_prefill_direct_pool_prepare(
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            a1_gscale=a1_gscale,
            scratch=scratch,
            expert_tile_base=expert_tile_base,
            output=output,
            num_experts=query.num_experts,
            inter=query.intermediate_size,
            source_tile_m=query.source_tile_m,
            share_a1_gscale=query.share_a1_gscale,
            fast_math=query.fast_math,
            num_valid_tokens=num_valid_tokens,
            compiled=compiled,
        )

    def run_wave(
        self,
        *,
        device_pool: torch.Tensor,
        expert_tile_base: torch.Tensor,
        slot_map: torch.Tensor,
        active_flag: torch.Tensor,
        w1_alphas: torch.Tensor,
        a2_gscale: torch.Tensor,
        w2_alphas: torch.Tensor,
        scratch: torch.Tensor,
        output: torch.Tensor,
        slab_bytes: int,
        off_w1: int,
        off_w2: int,
        off_w1s: int,
        off_w2s: int,
        w1s_csf: torch.Tensor | None = None,
        w2s_csf: torch.Tensor | None = None,
        csf_scales_validated: bool = False,
    ) -> None:
        from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
            launch_nvfp4_prefill_direct_pool_wave,
        )

        query = self.query
        min_a2 = query.num_experts if query.per_expert_a2 else 1
        if int(a2_gscale.numel()) < min_a2 or (
            query.num_experts > 1
            and (int(a2_gscale.numel()) > 1) != query.per_expert_a2
        ):
            raise ValueError(
                "NVFP4 prefill direct-pool a2_gscale granularity differs from prepared plan"
            )
        if query.csf_inline_scales:
            if w1s_csf is None or w2s_csf is None:
                raise ValueError(
                    "NVFP4 prefill direct-pool plan prepared with csf_inline_scales=True "
                    "requires w1s_csf and w2s_csf scale planes"
                )
            eff_off_w1s = 0
            eff_off_w2s = 0
        else:
            if w1s_csf is not None or w2s_csf is not None:
                raise ValueError(
                    "NVFP4 prefill direct-pool plan was prepared with csf_inline_scales=False "
                    "and does not accept external CSF scale planes"
                )
            eff_off_w1s = int(off_w1s)
            eff_off_w2s = int(off_w2s)
        launch_nvfp4_prefill_direct_pool_wave(
            device_pool=device_pool,
            expert_tile_base=expert_tile_base,
            slot_map=slot_map,
            active_flag=active_flag,
            w1_alphas=w1_alphas,
            a2_gscale=a2_gscale,
            w2_alphas=w2_alphas,
            scratch=scratch,
            output=output,
            m=query.max_tokens,
            k=query.hidden_size,
            inter=query.intermediate_size,
            top_k=query.top_k,
            num_experts=query.num_experts,
            slab_bytes=int(slab_bytes),
            off_w1=int(off_w1),
            off_w2=int(off_w2),
            off_w1s=eff_off_w1s,
            off_w2s=eff_off_w2s,
            w13_layout=query.w13_layout,
            source_tile_m=query.source_tile_m,
            swiglu_limit=query.swiglu_limit,
            swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
            fast_math=query.fast_math,
            csf_w1s=w1s_csf,
            csf_w2s=w2s_csf,
            csf_scales_validated=bool(csf_scales_validated),
            max_active_clusters=self.max_active_clusters,
            compiled=self.wave,
        )


@program_cache(scope="preparation")
def compile_nvfp4_prefill_direct_pool(query_payload, ordinal):
    """Compile the NVFP4 prefill direct-pool prepare (unmasked/masked) and wave bundles."""
    from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
        compile_nvfp4_prefill_direct_pool_prepare,
        compile_nvfp4_prefill_direct_pool_wave,
    )

    query = MoeNvfp4PrefillDirectPoolQuery(**dict(query_payload))
    NVFP4_PREFILL_DIRECT_POOL_TUNING.validate_query(query, None)
    dev_idx = int(ordinal)
    prepare_unmasked = compile_nvfp4_prefill_direct_pool_prepare(
        m=query.max_tokens,
        k=query.hidden_size,
        inter=query.intermediate_size,
        top_k=query.top_k,
        num_experts=query.num_experts,
        ids_dtype=getattr(torch, query.ids_dtype),
        weights_dtype=getattr(torch, query.weights_dtype),
        source_tile_m=query.source_tile_m,
        share_a1_gscale=query.share_a1_gscale,
        fast_math=query.fast_math,
        has_valid_tokens=False,
        device_ordinal=dev_idx,
    )
    prepare_masked = compile_nvfp4_prefill_direct_pool_prepare(
        m=query.max_tokens,
        k=query.hidden_size,
        inter=query.intermediate_size,
        top_k=query.top_k,
        num_experts=query.num_experts,
        ids_dtype=getattr(torch, query.ids_dtype),
        weights_dtype=getattr(torch, query.weights_dtype),
        source_tile_m=query.source_tile_m,
        share_a1_gscale=query.share_a1_gscale,
        fast_math=query.fast_math,
        has_valid_tokens=True,
        device_ordinal=dev_idx,
    )
    wave = compile_nvfp4_prefill_direct_pool_wave(
        m=query.max_tokens,
        k=query.hidden_size,
        inter=query.intermediate_size,
        top_k=query.top_k,
        num_experts=query.num_experts,
        w13_layout=query.w13_layout,
        source_tile_m=query.source_tile_m,
        per_expert_a2=query.per_expert_a2,
        swiglu_limit=query.swiglu_limit,
        swiglu_clamp_after_silu=query.swiglu_clamp_after_silu,
        fast_math=query.fast_math,
        csf_inline_scales=query.csf_inline_scales,
        device_ordinal=dev_idx,
    )
    return (prepare_unmasked, prepare_masked, wave)


def plan_nvfp4_prefill_direct_pool(
    invocation: Nvfp4PrefillDirectPoolInvocation,
    *,
    device: torch.device | str | None = None,
    override=None,
    declaration_invocation: FrozenMapping = FrozenMapping(),
) -> Plan:
    """Declare a first-class PreparationSession Plan for NVFP4 prefill direct-pool MoE."""
    if not isinstance(invocation, Nvfp4PrefillDirectPoolInvocation):
        raise TypeError(
            "NVFP4 prefill direct-pool preparation requires Nvfp4PrefillDirectPoolInvocation"
        )
    query = invocation.query()
    NVFP4_PREFILL_DIRECT_POOL_TUNING.validate_query(query, None)
    declaration_invocation = FrozenMapping(declaration_invocation)
    plan_device = None if device is None else torch.device(device)

    def jobs(config, detected_device):
        return (
            CompileJob.create(
                "b12x.moe.fused_moe._preparation:compile_nvfp4_prefill_direct_pool",
                NVFP4_PREFILL_DIRECT_POOL_TUNING.encode_query(query),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    def memory_requirements(config, detected_device):
        from b12x.moe._shared.kernels.nvfp4_prefill_direct_pool import (
            nvfp4_prefill_direct_pool_scratch_nbytes,
        )

        target_device = (
            torch.device("cuda", detected_device.ordinal)
            if detected_device is not None and detected_device.ordinal is not None
            else (plan_device if plan_device is not None else torch.device("cpu"))
        )
        nbytes = nvfp4_prefill_direct_pool_scratch_nbytes(
            query.max_tokens,
            query.hidden_size,
            query.intermediate_size,
            query.top_k,
            query.num_experts,
            query.source_tile_m,
        )
        return MemoryRequirements(
            scratch=(
                scratch_buffer_spec(
                    "nvfp4_prefill_direct_pool",
                    nbytes=nbytes,
                    device=target_device,
                ),
            )
        )

    def materialize(selection, detected_device):
        prepare_unmasked, prepare_masked, wave = compile_nvfp4_prefill_direct_pool(
            NVFP4_PREFILL_DIRECT_POOL_TUNING.encode_query(query),
            detected_device.ordinal,
        )
        all_kernels = (*prepare_unmasked, *prepare_masked, *wave)
        load_programs(all_kernels)
        target_device = torch.device("cuda", detected_device.ordinal)
        with torch.cuda.device(detected_device.ordinal):
            active_sms = get_active_sm_count(target_device)
            max_active_clusters = int(
                effective_cooperative_sms(
                    target_device,
                    query.reserve_sms,
                    available_sms=active_sms,
                )
            )
        state = _Nvfp4PrefillDirectPoolState(
            query=query,
            prepare_unmasked=prepare_unmasked,
            prepare_masked=prepare_masked,
            wave=wave,
            device=target_device,
            max_active_clusters=max_active_clusters,
        )
        return attach_programs(state, *all_kernels)

    return Plan(
        contract=NVFP4_PREFILL_DIRECT_POOL_TUNING,
        query=query,
        invocation=declaration_invocation,
        override=override,
        _compile_jobs=jobs,
        _memory_requirements=memory_requirements,
        _materialize=materialize,
        _device=plan_device,
    )
