"""Heuristic planning for the tensor-based fused-MoE API."""

from __future__ import annotations

import torch

from dataclasses import dataclass

from b12x.preparation import detect_device
from . import _impl
from ._preparation import _codec_scalar, _control_snapshot
from ._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    TUNING,
    _validate_relu2_direct_scope,
)


@dataclass(frozen=True, kw_only=True)
class Caps(_impl.TPMoEScratchCaps):
    decode_config: MoeDecodeConfig | None = None

    def __post_init__(self):
        if self.decode_config is None or (
            isinstance(self.decode_config, MoeDecodeConfig)
            and self.decode_config.backend == "dynamic"
            and self.decode_config.dynamic_route_mode == "direct"
            and getattr(self.weight_plan, "activation", None) == "relu2"
        ):
            weight = self.weight_plan
            if not isinstance(weight, _impl.MoEWeightPreparationPlan):
                raise TypeError("weight_plan must be a MoEWeightPreparationPlan")
            quant_mode = _impl._normalize_quant_mode_for_source(
                self.quant_mode,
                weight.source_format,
            )
            limit, alpha, beta = _impl._normalize_swiglu_params(
                weight.activation,
                self.swiglu_limit,
                self.swiglu_alpha,
                self.swiglu_beta,
            )
            query = MoeDecodeQuery(
                quant_mode=quant_mode,
                quant_modes=tuple(sorted(weight.quant_modes)),
                source_format=weight.source_format,
                activation=weight.activation,
                io_dtype=weight.io_dtype,
                num_experts=weight.num_experts,
                hidden_size=weight.hidden_size,
                intermediate_size=weight.intermediate_size,
                top_k=self.num_topk,
                num_tokens=self.max_tokens,
                routed_rows=self.max_tokens * self.num_topk,
                route_num_experts=self.route_num_experts,
                route_logits_dtype=None
                if self.route_logits_dtype is None
                else str(self.route_logits_dtype).removeprefix("torch."),
                output_layout=self.output_layout,
                split_fc1_scales=self.split_fc1_scales,
                prequantized_input=self.prequantized_input,
                apply_router_weight_on_input=self.apply_router_weight_on_input,
                collect_activation_amax=self.collect_activation_amax,
                deterministic_output=(
                    _impl._dynamic_deterministic_output_enabled(
                        quant_mode=quant_mode,
                        device=torch.device(self.device),
                    )
                    if self.deterministic_output is None
                    else self.deterministic_output
                ),
                swiglu_limit=_codec_scalar(limit),
                swiglu_clamp_after_silu=self.swiglu_clamp_after_silu,
                swiglu_alpha=_codec_scalar(alpha),
                swiglu_beta=_codec_scalar(beta),
                relu2_clamp_scale=_codec_scalar(self.relu2_clamp_scale),
                w13_layout=weight.w13_layout,
                weight_layouts=tuple(
                    sorted(layout.value for layout in weight.weight_layouts)
                ),
                w4a16_weight_layout=weight.w4a16_weight_layout,
                w4a16_scale_format=weight.w4a16_scale_format,
                w4a16_block_size_m=self.w4a16_block_size_m,
                fast_math=self.w4a16_fast_math,
                numerical_recipe=None,
                controls=_control_snapshot(),
                csf_inline_scales=weight.csf_inline_scales,
                trellis_bits=weight.trellis_bits,
                trellis_tile_config=weight.trellis_tile_config,
                intermediate_hadamard=bool(weight.intermediate_hadamard),
                trellis_codebook=weight.trellis_codebook,
                trellis_rate_granularity=weight.trellis_rate_granularity,
                trellis_pair_kinds=(
                    None
                    if weight.trellis_pair_kinds is None
                    else tuple(sorted(weight.trellis_pair_kinds))
                ),
                trellis_tier_bits=weight.trellis_tier_bits,
                intermediate_hadamard_blocks=weight.intermediate_hadamard_blocks,
            )
            if self.decode_config is None:
                configured = TUNING.configure(
                    query, device=detect_device(self.device).identity, search=False
                )
                object.__setattr__(self, "decode_config", configured.default)
            else:
                _validate_relu2_direct_scope(query, self.decode_config)
        super().__post_init__()


def plan_execution(
    *,
    num_tokens,
    num_topk,
    device,
    weight_plan,
    quant_mode,
    decode_config=None,
    **kwargs,
):
    caps = Caps(
        max_tokens=num_tokens,
        num_topk=num_topk,
        device=device,
        weight_plan=weight_plan,
        quant_mode=quant_mode,
        decode_config=decode_config,
        **kwargs,
    )
    return _impl.plan_tp_moe_execution(
        num_tokens=num_tokens,
        num_topk=num_topk,
        device=device,
        weight_plan=weight_plan,
        quant_mode=quant_mode,
        decode_config=caps.decode_config,
        **kwargs,
    )
