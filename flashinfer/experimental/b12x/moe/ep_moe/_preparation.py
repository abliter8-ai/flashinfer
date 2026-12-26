"""Prepared declarations for replicated-input expert-parallel W4A16 MoE."""

from __future__ import annotations

from dataclasses import dataclass
import os
from types import MappingProxyType

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import (
    effective_cooperative_sms,
    get_active_sm_count,
)
from b12x.preparation import FrozenMapping, MemoryRequirements, PersistentMemory, Plan
from b12x.preparation.types import _CompositePlan
from b12x.moe._shared.kernels.w4a16.host import (
    route_pack_capacity,
    trellis_decode_table,
)
from b12x.moe._shared.kernels.w4a16.kernel.buffers import _rot_scales_dummy
from b12x.moe._shared.kernels.w4a16.kernel.fused_launch import compile_w4a16_fused_moe
from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import compile_w4a16_topk_sum
from b12x.moe._shared.kernels.w4a16.route_pack import (
    compile_w4a16_route_id_sanitize_launch,
    compile_w4a16_route_pack_launches,
)
from b12x.moe._shared.trellis_codebooks import normalize_trellis_bits
from ..fused_moe._impl import B12XFP4ExpertWeights, plan_b12x_fp4_moe_weights
from ._impl import EPExpertMap, EPMoEFP4Binding, EPMoEScratchCaps, _materialize_layout
from ._tuning import (
    EpMoeConfig,
    EpMoeQuery,
    TUNING,
    _direct_topk_routes_for_fields,
    _resolve_block_size_m,
)


def _alignment(tensor: torch.Tensor) -> int:
    pointer = tensor.data_ptr()
    return min(16, pointer & -pointer) if pointer else 16


def invocation_from_tensors(
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    expert_map: EPExpertMap,
    **unused,
) -> FrozenMapping:
    """Capture immutable tensor layout/dtype metadata from the actual EP owners."""
    if not isinstance(expert_map, EPExpertMap):
        raise TypeError("expert_map must come from prepare_ep_expert_map")
    return FrozenMapping(
        {
            "input_dtype": str(a.dtype).removeprefix("torch."),
            "route_ids_dtype": str(topk_ids.dtype).removeprefix("torch."),
            "route_weights_dtype": str(topk_weights.dtype).removeprefix("torch."),
            "output_dtype": str(output.dtype).removeprefix("torch."),
            "alignments": tuple(
                _alignment(tensor)
                for tensor in (a, topk_ids, topk_weights, output, expert_map.tensor)
            ),
            "expert_map_ptr": expert_map.tensor.data_ptr(),
            "expert_map_version": expert_map._version,
        }
    )


def _weight_payload(experts: B12XFP4ExpertWeights) -> dict[str, object]:
    plan = experts.plan
    w4a16_layout = (
        plan.required_weight_layout("w4a16") if "w4a16" in plan.quant_modes else None
    )
    return {
        "quant_modes": tuple(plan.quant_modes),
        "source_format": plan.source_format,
        "activation": plan.activation,
        "params_dtype": plan.io_dtype,
        "num_experts": plan.num_experts,
        "hidden_size": plan.hidden_size,
        "intermediate_size": plan.intermediate_size,
        "w13_layout": plan.w13_layout,
        "w4a16_layout": None if w4a16_layout is None else w4a16_layout.value,
        "trellis_bits": plan.trellis_bits,
        "trellis_tile_config": plan.trellis_tile_config,
        "intermediate_hadamard": plan.intermediate_hadamard,
        "trellis_codebook": plan.trellis_codebook,
        "trellis_rate_granularity": plan.trellis_rate_granularity,
        "trellis_pair_kinds": None
        if plan.trellis_pair_kinds is None
        else tuple(sorted(str(v) for v in plan.trellis_pair_kinds)),
        "intermediate_hadamard_blocks": plan.intermediate_hadamard_blocks,
    }


def _prepared_metadata(weight_payload):
    args = dict(weight_payload)
    args["params_dtype"] = getattr(
        torch, str(args["params_dtype"]).removeprefix("torch.")
    )
    return plan_b12x_fp4_moe_weights(**args)


def _direct_topk_routes(
    num_tokens: int,
    route_ids_dtype: str | torch.dtype,
    weight_layout: str | None,
) -> bool:
    dtype_name = (
        route_ids_dtype
        if isinstance(route_ids_dtype, str)
        else str(route_ids_dtype).removeprefix("torch.")
    )
    return _direct_topk_routes_for_fields(num_tokens, dtype_name, weight_layout)


def _effective_trellis_decode_table(
    *,
    weight_layout: str,
    requested: str | None = None,
) -> str:
    """Resolve trellis_decode_table for EP MoE without forwarding "full".

    EP MoE does not forward ``intermediate_hadamard`` or ``full_rotation`` to
    ``compile_w4a16_fused_moe``, so ``W4A16FusedMoeKernel`` never enables
    direct-LUT mode and rejects ``trellis_decode_table="full"``. Clamp
    ``"full"`` to ``"auto"`` unconditionally across all EP MoE plans.
    """
    if weight_layout != "trellis_t256":
        return "auto"
    raw = trellis_decode_table() if requested is None else str(requested)
    return "auto" if raw == "full" else raw


def _compile_arguments(
    query: EpMoeQuery,
    config: EpMoeConfig,
    invocation: FrozenMapping,
    weight_payload,
    ordinal: int,
    sm_count: int | None = None,
):
    del invocation
    prepared = _prepared_metadata(weight_payload)
    weight_layout = prepared.w4a16_weight_layout or "packed"
    route_ids_dtype = getattr(torch, query.route_ids_dtype)
    direct = config.route_mode == "direct"
    block_size = _resolve_block_size_m(query, config.block_size_m)
    _, _, packed_blocks = route_pack_capacity(
        query.num_tokens * query.top_k,
        int(block_size),
        query.num_experts,
        topk=query.top_k,
    )
    max_m_blocks = query.num_tokens * query.top_k if direct else packed_blocks
    force_tile_config = (
        config.tile_config
        if config.tile_config is not None
        else prepared.trellis_tile_config
    )
    with torch.cuda.device(torch.device("cuda", ordinal)):
        device = torch.device("cuda", ordinal)
        props = torch.cuda.get_device_properties(ordinal)
        sms = get_active_sm_count(device) if sm_count is None else int(sm_count)
        effective_cooperative_sms(device, query.reserve_sms, available_sms=sms)
        fused = compile_w4a16_fused_moe(
            size_m=query.num_tokens,
            hidden_size=query.hidden_size,
            intermediate_size=query.intermediate_size,
            num_experts=query.local_num_experts,
            top_k=query.top_k,
            activation=query.activation,
            apply_router_weight_on_input=query.apply_router_weight_on_input,
            zero_fc2_output=not direct,
            moe_block_size=block_size,
            max_m_blocks=max_m_blocks,
            element_dtype="bf16",
            fast_math=query.fast_math,
            sms=sms,
            max_shared_mem=int(props.shared_memory_per_block_optin),
            swiglu_limit=query.swiglu_limit,
            swiglu_alpha=query.swiglu_alpha,
            swiglu_beta=query.swiglu_beta,
            weight_layout=weight_layout,
            scale_format=prepared.w4a16_scale_format or "e4m3_k16",
            w13_layout=prepared.w13_layout or "w13",
            trellis_bits=(
                3
                if prepared.trellis_bits is None
                else normalize_trellis_bits(prepared.trellis_bits)
            ),
            trellis_codebook=(
                "lut_e4m3"
                if prepared.trellis_codebook is None
                else str(prepared.trellis_codebook)
            ),
            fc1_trellis_pair_kind=getattr(prepared, "fc1_trellis_pair_kind", None),
            fc2_trellis_pair_kind=getattr(prepared, "fc2_trellis_pair_kind", None),
            direct_topk_routes=direct,
            use_expert_map=direct,
            force_tile_config=force_tile_config,
            pipeline_stages=config.pipeline_stages,
            trellis_decode_table=_effective_trellis_decode_table(
                weight_layout=weight_layout,
                requested=query.trellis_decode_table,
            ),
            small_m_occupancy=int(config.small_m_occupancy),
            split_projections=config.packed_schedule == "split",
            reserve_sms=query.reserve_sms,
        )
        sum_route_ids_dtype = (
            torch.int32
            if route_ids_dtype == torch.int64 and direct
            else route_ids_dtype
        )
        topk_sum = compile_w4a16_topk_sum(
            m=query.num_tokens,
            topk=query.top_k,
            hidden_size=query.hidden_size,
            element_dtype="bf16",
            num_experts=query.local_num_experts,
            route_num_experts=query.num_experts,
            route_ids_dtype=sum_route_ids_dtype,
            use_expert_map=True,
        )
        route_pack = (
            None
            if direct
            else compile_w4a16_route_pack_launches(
                tokens=query.num_tokens,
                topk=query.top_k,
                block_size=block_size,
                num_experts=query.num_experts,
                ordinal=ordinal,
            )
        )
        route_id_sanitize = (
            compile_w4a16_route_id_sanitize_launch(ordinal=ordinal)
            if route_ids_dtype == torch.int64 and direct
            else None
        )
        return {
            "fused": fused,
            "topk_sum": topk_sum,
            "route_pack": route_pack,
            "route_id_sanitize": route_id_sanitize,
        }


@program_cache(scope="preparation")
def compile_ep_moe(
    query_payload,
    config_payload,
    invocation_payload,
    weight_payload,
    ordinal,
    sm_count=None,
):
    """Compile the real W4A16 EP route/GEMM/reduction launch from metadata only."""
    return _compile_arguments(
        EpMoeQuery(**dict(query_payload)),
        EpMoeConfig.from_config(FrozenMapping(config_payload)),
        FrozenMapping(invocation_payload),
        weight_payload,
        ordinal,
        sm_count=sm_count,
    )


@dataclass(frozen=True)
class _EPState:
    caps: EPMoEScratchCaps
    expert_map: EPExpertMap
    layout: object
    launch: object
    topk_sum_launch: object
    route_pack_launch: object
    query: EpMoeQuery
    route_ids_workspace: bool
    route_id_sanitize_launch: object | None = None
    route_mode: str = "auto"

    @property
    def __b12x_dependencies__(self):
        return (
            self.launch,
            self.topk_sum_launch,
            self.route_pack_launch,
            self.route_id_sanitize_launch,
        )

    def bind(self, **kwargs):
        plan = kwargs.pop("_plan", None)
        experts = kwargs.pop("experts", None)
        if not isinstance(experts, B12XFP4ExpertWeights):
            impl = getattr(experts, "_impl", None)
            if isinstance(impl, B12XFP4ExpertWeights):
                experts = impl
            else:
                raise TypeError("experts must come from prepare_b12x_fp4_moe_weights")
        if experts.plan != self.caps.weight_plan:
            raise ValueError("experts do not match the prepared EP weight plan")
        supplied_map = kwargs.pop("expert_map", self.expert_map)
        if supplied_map is not self.expert_map:
            raise ValueError("prepared EP plan requires its declared expert_map owner")
        return self.layout.bind(
            experts=experts,
            expert_map=self.expert_map,
            _launch=self.launch,
            _topk_sum_launch=self.topk_sum_launch,
            _route_pack_launch=self.route_pack_launch,
            _route_ids_workspace=self.route_ids_workspace,
            _route_id_sanitize_launch=self.route_id_sanitize_launch,
            _route_mode=self.route_mode,
            _plan=plan,
            **kwargs,
        )

    def run(self, binding):
        from ._impl import _run_bound_ep_moe

        return _run_bound_ep_moe(binding)


@dataclass(frozen=True)
class _EPCapacityState:
    variants: MappingProxyType

    def bind(self, **kwargs):
        a = kwargs.get("a")
        if not isinstance(a, torch.Tensor) or a.ndim != 2:
            raise TypeError("EP MoE binding requires rank-two activations")
        try:
            return self.variants[int(a.shape[0])].bind(**kwargs)
        except KeyError:
            raise ValueError(
                f"token count {int(a.shape[0])} was not prepared"
            ) from None

    def run(self, binding):
        return binding.run()


def _query(
    caps: EPMoEScratchCaps,
    expert_map: EPExpertMap,
    tokens: int,
    invocation: FrozenMapping,
):
    allowed = {
        "input_dtype",
        "route_ids_dtype",
        "route_weights_dtype",
        "output_dtype",
        "alignments",
        "expert_map_ptr",
        "expert_map_version",
        "token_counts",
        "fast_math",
    }
    if set(invocation) - allowed:
        raise ValueError("unknown EP MoE invocation metadata")
    if (
        invocation.get("input_dtype", "bfloat16") != "bfloat16"
        or invocation.get("output_dtype", "bfloat16") != "bfloat16"
    ):
        raise TypeError("replicated-input EP requires BF16 activations and output")
    route_dtype = str(invocation.get("route_ids_dtype", "int32"))
    if route_dtype not in {"int32", "int64"}:
        raise TypeError("EP topk_ids must have dtype torch.int32 or torch.int64")
    if invocation.get("route_weights_dtype", "float32") != "float32":
        raise TypeError("EP topk_weights must have dtype torch.float32")
    if (
        invocation.get("expert_map_ptr", expert_map.tensor.data_ptr())
        != expert_map.tensor.data_ptr()
        or invocation.get("expert_map_version", expert_map._version)
        != expert_map._version
    ):
        raise ValueError(
            "EP invocation expert_map identity differs from declared owner"
        )
    occ_env_raw = os.environ.get("B12X_W4A16_SMALL_M_OCCUPANCY")
    if occ_env_raw is not None:
        if occ_env_raw not in ("1", "2"):
            raise ValueError("B12X_W4A16_SMALL_M_OCCUPANCY must be 1 or 2")
        small_m_occupancy_env = int(occ_env_raw)
    else:
        small_m_occupancy_env = None
    weight_plan = caps.weight_plan
    return EpMoeQuery(
        max_tokens=caps.max_tokens,
        num_tokens=tokens,
        top_k=caps.num_topk,
        num_experts=caps.global_num_experts,
        local_num_experts=caps.local_num_experts,
        hidden_size=weight_plan.hidden_size,
        intermediate_size=weight_plan.intermediate_size,
        activation=weight_plan.activation,
        apply_router_weight_on_input=caps.apply_router_weight_on_input,
        swiglu_limit=caps.swiglu_limit,
        swiglu_alpha=float(caps.swiglu_alpha),
        swiglu_beta=float(caps.swiglu_beta),
        route_ids_dtype=route_dtype,
        fast_math=bool(invocation.get("fast_math", True)),
        reserve_sms=caps.reserve_sms,
        weight_layout=weight_plan.w4a16_weight_layout or "packed",
        scale_format=weight_plan.w4a16_scale_format or "e4m3_k16",
        w13_layout=weight_plan.w13_layout or "w13",
        trellis_bits=weight_plan.trellis_bits,
        trellis_tile_config=weight_plan.trellis_tile_config,
        trellis_pair_kinds=(
            None
            if weight_plan.trellis_pair_kinds is None
            else tuple(sorted(str(v) for v in weight_plan.trellis_pair_kinds))
        ),
        intermediate_hadamard=bool(weight_plan.intermediate_hadamard),
        trellis_decode_table=_effective_trellis_decode_table(
            weight_layout=weight_plan.w4a16_weight_layout or "packed",
        ),
        small_m_occupancy_env=small_m_occupancy_env,
    )


def plan(
    caps: EPMoEScratchCaps,
    *,
    expert_map: EPExpertMap,
    invocation: FrozenMapping = FrozenMapping(),
    override: EpMoeConfig | None = None,
):
    """Declare exact EP specializations; compilation and scratch allocation are session work."""
    if not isinstance(caps, EPMoEScratchCaps):
        raise TypeError("caps must be an EPMoEScratchCaps")
    if not isinstance(expert_map, EPExpertMap):
        raise TypeError("expert_map must come from prepare_ep_expert_map")
    expert_map.validate_static()
    if (
        expert_map.global_num_experts != caps.global_num_experts
        or expert_map.local_num_experts != caps.local_num_experts
        or expert_map.device != caps.device
    ):
        raise ValueError("expert_map does not match EP capacity/weight ownership")
    invocation = FrozenMapping(invocation)
    requested = invocation.get("token_counts", ())
    if not isinstance(requested, tuple):
        raise TypeError("EP token_counts invocation metadata must be a tuple")
    counts = tuple(sorted({caps.max_tokens, *(int(value) for value in requested)}))
    if any(count <= 0 or count > caps.max_tokens for count in counts):
        raise ValueError("EP token_counts must be positive and within capacity")
    weights = _weight_payload_placeholder(caps)

    def child(tokens):
        query = _query(caps, expert_map, tokens, invocation)

        def compile_jobs(config, device):
            sm_count = (
                None
                if device is None or getattr(device, "identity", None) is None
                else int(device.identity.sm_count)
            )
            return (
                CompileJob.create(
                    "b12x.moe.ep_moe._preparation:compile_ep_moe",
                    TUNING.encode_query(query),
                    TUNING.encode_config(config),
                    invocation.to_dict(),
                    weights,
                    CompileJob.DEVICE_ORDINAL,
                    sm_count,
                ),
            )

        def memory(config, device):
            del device
            route_ids_workspace = (
                query.route_ids_dtype == "int64" and config.route_mode == "direct"
            )
            layout = _materialize_layout(
                EPMoEScratchCaps(**{**caps.__dict__, "max_tokens": tokens}),
                route_ids_workspace=route_ids_workspace,
                block_size_m=config.block_size_m,
            )
            return MemoryRequirements(
                scratch=layout.scratch_specs(),
                persistent=(
                    PersistentMemory(
                        key=("ep_expert_map", expert_map.tensor.data_ptr()),
                        required_nbytes=expert_map.tensor.numel()
                        * expert_map.tensor.element_size(),
                        resident_nbytes=expert_map.tensor.numel()
                        * expert_map.tensor.element_size(),
                    ),
                ),
            )

        def materialize(selection, device):
            config = selection.config
            route_ids_workspace = (
                query.route_ids_dtype == "int64" and config.route_mode == "direct"
            )
            child_caps = EPMoEScratchCaps(**{**caps.__dict__, "max_tokens": tokens})
            layout = _materialize_layout(
                child_caps,
                route_ids_workspace=route_ids_workspace,
                block_size_m=config.block_size_m,
            )
            sm_count = (
                None
                if device is None or getattr(device, "identity", None) is None
                else int(device.identity.sm_count)
            )
            programs = compile_ep_moe(
                TUNING.encode_query(query),
                TUNING.encode_config(config),
                invocation.to_dict(),
                weights,
                device.ordinal,
                sm_count,
            )
            load_programs(programs)
            _rot_scales_dummy(torch.device("cuda", device.ordinal))
            return _EPState(
                child_caps,
                expert_map,
                layout,
                programs["fused"],
                programs["topk_sum"],
                programs["route_pack"],
                query,
                route_ids_workspace,
                programs["route_id_sanitize"],
                config.route_mode,
            )

        return Plan(
            contract=TUNING,
            query=query,
            invocation=invocation,
            override=override,
            _compile_jobs=compile_jobs,
            _memory_requirements=memory,
            _materialize=materialize,
            _device=caps.device,
        )

    children = {tokens: child(tokens) for tokens in counts}
    if len(counts) == 1:
        return children[counts[0]]

    def assemble(states, device):
        del device
        return _EPCapacityState(
            MappingProxyType({tokens: states[tokens] for tokens in counts})
        )

    return _CompositePlan(
        component_id="moe.ep_moe",
        capacity_metadata=FrozenMapping(
            {
                "caps": caps.max_tokens,
                "expert_map": expert_map.tensor.data_ptr(),
                "invocation": invocation,
            }
        ),
        variants=children,
        _assemble=assemble,
    )


def _weight_payload_placeholder(caps):
    # The declaration holds only the immutable weight-plan metadata; tensors stay caller-owned.
    plan = caps.weight_plan
    w4a16_layout = (
        plan.required_weight_layout("w4a16") if "w4a16" in plan.quant_modes else None
    )
    return {
        "quant_modes": tuple(plan.quant_modes),
        "source_format": plan.source_format,
        "activation": plan.activation,
        "params_dtype": plan.io_dtype,
        "num_experts": plan.num_experts,
        "hidden_size": plan.hidden_size,
        "intermediate_size": plan.intermediate_size,
        "w13_layout": plan.w13_layout,
        "w4a16_layout": None if w4a16_layout is None else w4a16_layout.value,
        "trellis_bits": plan.trellis_bits,
        "trellis_tile_config": plan.trellis_tile_config,
        "intermediate_hadamard": plan.intermediate_hadamard,
        "trellis_codebook": plan.trellis_codebook,
        "trellis_rate_granularity": plan.trellis_rate_granularity,
        "trellis_pair_kinds": None
        if plan.trellis_pair_kinds is None
        else tuple(sorted(str(v) for v in plan.trellis_pair_kinds)),
        "intermediate_hadamard_blocks": plan.intermediate_hadamard_blocks,
    }
