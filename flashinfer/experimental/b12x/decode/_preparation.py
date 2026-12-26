"""``b12x.preparation`` integration for SM120 persistent decode layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from b12x.preparation import CompileJob, load_programs
from b12x.preparation.types import MemoryRequirements, Plan

from ._tile_ar import LAMPORT_NUM_BANKS, resolve_tile_ar_transport
from ._trellismx_layer import (
    TrellisMXDecodeScratchLayout,
    compile_trellismx_decode_post_ffn,
    compile_trellismx_decode_pre_ffn,
    compute_trellismx_decode_scratch_layout,
    trellismx_decode_split_k_params,
)
from ._tuning import DecodeLayerConfig, DecodeLayerQuery, TUNING
from ._w4a8_layer import (
    W4A8DecodeScratchLayout,
    compile_w4a8_decode_layer,
    compute_w4a8_decode_scratch_layout,
    w4a8_decode_split_k_params,
)


@dataclass(frozen=True)
class PreparedDecodeState:
    """Prepared state stored inside ``Plan`` after ``PreparationSession``."""

    query: DecodeLayerQuery
    config: DecodeLayerConfig
    layout: W4A8DecodeScratchLayout | TrellisMXDecodeScratchLayout
    runner: object
    post_runner: object | None = None


def _resolve_transport(
    query: DecodeLayerQuery, config: DecodeLayerConfig
) -> tuple[str, str]:
    override = None if config.transport == "bypass" else config.transport
    return resolve_tile_ar_transport(
        query.max_tokens,
        query.world_size,
        wire_mode=query.wire_mode,
        transport_override=override,
    )


def _build_layout(query: DecodeLayerQuery):
    if query.backend == "trellismx_p8":
        wo_sk, r_sk, sh_sk = trellismx_decode_split_k_params(
            max_tokens=query.max_tokens,
            hidden_size=query.hidden_size,
            local_groups=query.local_groups,
            rank_dim=query.rank_dim,
            group_width=query.group_width,
            experts=query.experts,
            shared_inter=query.shared_inter,
        )
        return compute_trellismx_decode_scratch_layout(
            max_tokens=query.max_tokens,
            hidden_size=query.hidden_size,
            local_groups=query.local_groups,
            rank_dim=query.rank_dim,
            experts=query.experts,
            top_k=query.top_k,
            shared_inter=query.shared_inter,
            wo_a_split_k=wo_sk,
            router_split_k=r_sk,
            sh_fc1_split_k=sh_sk,
        )
    (
        fn_ctas,
        wo_sk,
        r_sk,
        sh_sk,
        fc1_sk,
        sh_n_step,
        max_group_rows,
    ) = w4a8_decode_split_k_params(
        max_tokens=query.max_tokens,
        hidden_size=query.hidden_size,
        local_groups=query.local_groups,
        rank_dim=query.rank_dim,
        group_width=query.group_width,
        experts=query.experts,
        shared_inter=query.shared_inter,
        has_attn_fn=query.has_attn_fn,
    )
    return compute_w4a8_decode_scratch_layout(
        max_tokens=query.max_tokens,
        hidden_size=query.hidden_size,
        local_groups=query.local_groups,
        rank_dim=query.rank_dim,
        experts=query.experts,
        top_k=query.top_k,
        inter_local=query.inter_local,
        shared_inter=query.shared_inter,
        max_group_rows=max_group_rows,
        wo_a_split_k=wo_sk,
        router_split_k=r_sk,
        sh_fc1_split_k=sh_sk,
        fc1_split_k=fc1_sk,
        fn_ctas_override=fn_ctas,
        sh_n_step=sh_n_step,
        group_width=query.group_width,
    )


def _w4a8_compile_kwargs(
    query: DecodeLayerQuery,
    config: DecodeLayerConfig,
    *,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
) -> dict[str, object]:
    transport, eff_wire = _resolve_transport(query, config)
    return {
        "hidden_size": query.hidden_size,
        "inter_local": query.inter_local,
        "experts": query.experts,
        "top_k": query.top_k,
        "local_groups": query.local_groups,
        "rank_dim": query.rank_dim,
        "group_width": query.group_width,
        "shared_inter": query.shared_inter,
        "world_size": query.world_size,
        "rank": query.rank,
        "max_tokens": query.max_tokens,
        "weight_pack": query.weight_pack,
        "csf_inline": query.csf_inline,
        "transport": transport,
        "wire_mode": eff_wire,
        "epilogue_mode": query.epilogue_mode,
        "has_attn_fn": query.has_attn_fn,
        "run_ffn_fn": query.run_ffn_fn,
        "write_stream_mean": query.write_stream_mean,
        "has_token_scale": query.has_token_scale,
        "fuse_inv_rope": query.fuse_inv_rope,
        "fn_is_bf16": query.fn_is_bf16,
        "norm_is_bf16": query.norm_is_bf16,
        "score_func": query.score_func,
        "renormalize": query.renormalize,
        "has_correction_bias": query.has_correction_bias,
        "has_image_bias": query.has_image_bias,
        "has_valid_tokens": query.has_valid_tokens,
        "bias_is_bf16": query.bias_is_bf16,
        "rms_eps": query.rms_eps,
        "hc_eps": query.hc_eps,
        "norm_eps": query.norm_eps,
        "sinkhorn_iters": query.sinkhorn_iters,
        "swiglu_limit": query.swiglu_limit,
        "emit_next_mxfp8": query.emit_next_mxfp8,
        "device_slot_selection": device_slot_selection,
        "slot_bias": slot_bias,
        "num_banks": num_banks,
        "ffn_only": query.backend == "w4a8_ffn",
        "use_pdl": config.use_pdl,
    }


def _trellismx_pre_kwargs(
    query: DecodeLayerQuery,
    config: DecodeLayerConfig,
    *,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
) -> dict[str, object]:
    transport, eff_wire = _resolve_transport(query, config)
    return {
        "hidden_size": query.hidden_size,
        "experts": query.experts,
        "top_k": query.top_k,
        "local_groups": query.local_groups,
        "rank_dim": query.rank_dim,
        "group_width": query.group_width,
        "shared_inter": query.shared_inter,
        "world_size": query.world_size,
        "rank": query.rank,
        "max_tokens": query.max_tokens,
        "transport": transport,
        "wire_mode": eff_wire,
        "p8_input_mode": query.p8_input_mode,
        "rp2_stride": query.rp2_stride,
        "has_token_scale": query.has_token_scale,
        "fuse_inv_rope": query.fuse_inv_rope,
        "fn_is_bf16": query.fn_is_bf16,
        "norm_is_bf16": query.norm_is_bf16,
        "score_func": query.score_func,
        "renormalize": query.renormalize,
        "has_correction_bias": query.has_correction_bias,
        "has_image_bias": query.has_image_bias,
        "has_valid_tokens": query.has_valid_tokens,
        "bias_is_bf16": query.bias_is_bf16,
        "rms_eps": query.rms_eps,
        "hc_eps": query.hc_eps,
        "norm_eps": query.norm_eps,
        "sinkhorn_iters": query.sinkhorn_iters,
        "swiglu_limit": query.swiglu_limit,
        "device_slot_selection": device_slot_selection,
        "slot_bias": slot_bias,
        "num_banks": num_banks,
        "use_pdl": config.use_pdl,
    }


def _trellismx_post_kwargs(
    query: DecodeLayerQuery,
    config: DecodeLayerConfig,
    *,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
) -> dict[str, object]:
    transport, eff_wire = _resolve_transport(query, config)
    return {
        "hidden_size": query.hidden_size,
        "experts": query.experts,
        "top_k": query.top_k,
        "local_groups": query.local_groups,
        "rank_dim": query.rank_dim,
        "shared_inter": query.shared_inter,
        "world_size": query.world_size,
        "rank": query.rank,
        "max_tokens": query.max_tokens,
        "fp16_route_output": query.fp16_route_output,
        "transport": transport,
        "wire_mode": eff_wire,
        "epilogue_mode": query.epilogue_mode,
        "run_ffn_fn": query.run_ffn_fn,
        "write_stream_mean": query.write_stream_mean,
        "fn_is_bf16": query.fn_is_bf16,
        "norm_is_bf16": query.norm_is_bf16,
        "rms_eps": query.rms_eps,
        "hc_eps": query.hc_eps,
        "norm_eps": query.norm_eps,
        "sinkhorn_iters": query.sinkhorn_iters,
        "emit_next_mxfp8": query.emit_next_mxfp8,
        "device_slot_selection": device_slot_selection,
        "slot_bias": slot_bias,
        "num_banks": num_banks,
        "use_pdl": config.use_pdl,
    }


def plan_decode_layer(
    query: DecodeLayerQuery | None = None,
    *,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
    override: DecodeLayerConfig | None = None,
    **query_kwargs,
) -> Plan:
    """Declare a side-effect-free ``b12x.preparation.Plan`` for a persistent decode layer."""
    if query is None:
        query = DecodeLayerQuery(**query_kwargs)
    elif query_kwargs:
        raise TypeError(
            "pass either a DecodeLayerQuery or keyword query fields, not both"
        )
    TUNING.validate_query(query, None)
    eff_slot_bias = int(slot_bias) & 1 if device_slot_selection else 0
    layout = _build_layout(query)

    def _compile_jobs(config: DecodeLayerConfig, _device) -> tuple[CompileJob, ...]:
        # Runtime rank & slot_mode allow all ranks & Lamport phases to share ONE cubin!
        if query.backend == "trellismx_p8":
            pre_kw = _trellismx_pre_kwargs(
                query,
                config,
                device_slot_selection=True,
                slot_bias=0,
                num_banks=num_banks,
            )
            pre_kw["rank"] = 0
            post_kw = _trellismx_post_kwargs(
                query,
                config,
                device_slot_selection=True,
                slot_bias=0,
                num_banks=num_banks,
            )
            post_kw["rank"] = 0
            return (
                CompileJob.create(
                    "b12x.decode._trellismx_layer:compile_trellismx_decode_pre_ffn",
                    CompileJob.DEVICE_ORDINAL,
                    **pre_kw,
                ),
                CompileJob.create(
                    "b12x.decode._trellismx_layer:compile_trellismx_decode_post_ffn",
                    CompileJob.DEVICE_ORDINAL,
                    **post_kw,
                ),
            )
        w4_kw = _w4a8_compile_kwargs(
            query, config, device_slot_selection=True, slot_bias=0, num_banks=num_banks
        )
        w4_kw["rank"] = 0
        return (
            CompileJob.create(
                "b12x.decode._w4a8_layer:compile_w4a8_decode_layer",
                CompileJob.DEVICE_ORDINAL,
                **w4_kw,
            ),
        )

    def _memory_requirements(_config: DecodeLayerConfig, device) -> MemoryRequirements:
        dev = (
            torch.device("cuda", int(device.ordinal))
            if hasattr(device, "ordinal")
            else torch.device("cuda", 0)
        )
        return MemoryRequirements(scratch=(layout.spec(dev),))

    def _materialize(selection, device) -> PreparedDecodeState:
        ordinal = int(device.ordinal)
        cfg = selection.config
        if query.backend == "trellismx_p8":
            pre = compile_trellismx_decode_pre_ffn(
                ordinal,
                **_trellismx_pre_kwargs(
                    query,
                    cfg,
                    device_slot_selection=device_slot_selection,
                    slot_bias=eff_slot_bias,
                    num_banks=num_banks,
                ),
            )
            post = compile_trellismx_decode_post_ffn(
                ordinal,
                **_trellismx_post_kwargs(
                    query,
                    cfg,
                    device_slot_selection=device_slot_selection,
                    slot_bias=eff_slot_bias,
                    num_banks=num_banks,
                ),
            )
            load_programs((pre, post))
            if hasattr(pre, "_refresh_measured_bpsm"):
                pre._refresh_measured_bpsm()
            if hasattr(post, "_refresh_measured_bpsm"):
                post._refresh_measured_bpsm()
            return PreparedDecodeState(
                query=query,
                config=cfg,
                layout=layout,
                runner=pre,
                post_runner=post,
            )
        runner = compile_w4a8_decode_layer(
            ordinal,
            **_w4a8_compile_kwargs(
                query,
                cfg,
                device_slot_selection=device_slot_selection,
                slot_bias=eff_slot_bias,
                num_banks=num_banks,
            ),
        )
        load_programs(runner)
        if hasattr(runner, "_refresh_measured_bpsm"):
            runner._refresh_measured_bpsm()
        return PreparedDecodeState(
            query=query,
            config=cfg,
            layout=layout,
            runner=runner,
            post_runner=None,
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation={
            "num_banks": int(num_banks),
            "device_slot_selection": bool(device_slot_selection),
            "slot_bias": eff_slot_bias,
        },
        override=override,
        _compile_jobs=_compile_jobs,
        _memory_requirements=_memory_requirements,
        _materialize=_materialize,
    )


__all__ = [
    "PreparedDecodeState",
    "plan_decode_layer",
]
