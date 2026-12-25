"""Tuning contract and query/config types for ``b12x.decode`` (``moe.decode``)."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import FrozenMapping
from b12x.preparation.tuning import Knob, ParameterBinding, TuningContract

from ._tile_ar import _SUPPORTED_WIRE_MODES, resolve_tile_ar_transport


@dataclass(frozen=True, kw_only=True)
class DecodeLayerQuery:
    """Immutable specialization query for persistent SM120 post-attention decode."""

    backend: str = "w4a8"  # "w4a8" | "w4a8_ffn" | "trellismx_p8"
    hidden_size: int = 5120
    inter_local: int = 576
    experts: int = 384
    top_k: int = 6
    local_groups: int = 2
    rank_dim: int = 1024
    group_width: int = 4096
    shared_inter: int = 0
    world_size: int = 4
    rank: int = 0
    max_tokens: int = 16
    weight_pack: str = "canonical_presplit"
    csf_inline: bool = False
    wire_mode: str = "bf16"
    epilogue_mode: int = 0
    has_attn_fn: bool = True
    run_ffn_fn: bool = True
    write_stream_mean: bool = False
    has_token_scale: bool = False
    fuse_inv_rope: bool = True
    fn_is_bf16: bool = False
    norm_is_bf16: bool = True
    score_func: str = "sigmoid"
    renormalize: bool = True
    has_correction_bias: bool = True
    has_image_bias: bool = False
    has_valid_tokens: bool = False
    bias_is_bf16: bool = False
    emit_next_mxfp8: bool = True
    p8_input_mode: str = "1plane"
    rp2_stride: int = 0
    fp16_route_output: bool = False
    rms_eps: float = 1e-20
    hc_eps: float = 1e-6
    norm_eps: float = 1e-6
    sinkhorn_iters: int = 20
    swiglu_limit: float | None = None


@dataclass(frozen=True, kw_only=True)
class DecodeLayerConfig:
    """Tunable execution policy for SM120 persistent decode layers."""

    transport: str  # "bypass" (world_size==1) | "oneshot" | "rsag"
    use_pdl: bool = True


def _default_config(query: DecodeLayerQuery, _device=None) -> DecodeLayerConfig:
    transport, _ = resolve_tile_ar_transport(
        query.max_tokens,
        query.world_size,
        kind=("mlp" if query.backend == "w4a8_ffn" else "attn"),
    )
    return DecodeLayerConfig(
        transport=transport,
        use_pdl=True,
    )


def _encode_query(query: DecodeLayerQuery) -> dict[str, object]:
    return {name: getattr(query, name) for name in query.__dataclass_fields__}


def _encode_config(config: DecodeLayerConfig) -> dict[str, object]:
    return {
        "transport": str(config.transport),
        "use_pdl": bool(config.use_pdl),
    }


def _decode_config(payload: FrozenMapping) -> DecodeLayerConfig:
    return DecodeLayerConfig(
        transport=str(payload["transport"]),
        use_pdl=bool(payload["use_pdl"]),
    )


from ._tile_ar import validate_decode_geometry  # noqa: E402


def _validate_query(query: DecodeLayerQuery, _device=None) -> None:
    if not isinstance(query, DecodeLayerQuery):
        raise TypeError("query must be DecodeLayerQuery")
    if query.backend not in ("w4a8", "w4a8_ffn", "trellismx_p8"):
        raise ValueError(
            "DecodeLayerQuery requires concrete backend in "
            f"('w4a8', 'w4a8_ffn', 'trellismx_p8'), got {query.backend!r}"
        )
    if isinstance(query.rank, bool) or not isinstance(query.rank, int):
        raise ValueError(
            f"DecodeLayerQuery requires concrete integer rank, got {query.rank!r}"
        )
    if query.wire_mode not in _SUPPORTED_WIRE_MODES:
        raise ValueError(
            f"invalid wire_mode {query.wire_mode!r}; expected one of {_SUPPORTED_WIRE_MODES}"
        )
    validate_decode_geometry(
        backend=query.backend,
        hidden_size=query.hidden_size,
        inter_local=query.inter_local,
        experts=query.experts,
        top_k=query.top_k,
        local_groups=query.local_groups,
        rank_dim=query.rank_dim,
        group_width=query.group_width,
        shared_inter=query.shared_inter,
        world_size=query.world_size,
        rank=query.rank,
        max_tokens=query.max_tokens,
        fuse_inv_rope=query.fuse_inv_rope,
        head_dim=512,
        nope_dim=448,
        rope_dim=64,
        has_attn_fn=query.has_attn_fn,
        p8_input_mode=query.p8_input_mode,
        rp2_stride=query.rp2_stride,
    )


def _validate_config(
    query: DecodeLayerQuery, config: DecodeLayerConfig, _device=None
) -> None:
    if not isinstance(config, DecodeLayerConfig):
        raise TypeError("config must be DecodeLayerConfig")
    valid_transports = _parameters(query)["transport"]
    if config.transport not in valid_transports:
        raise ValueError(
            f"invalid decode transport {config.transport!r} for world_size={query.world_size}; "
            f"expected one of {valid_transports}"
        )
    if not isinstance(config.use_pdl, bool):
        raise TypeError("config.use_pdl must be bool")


def _parameters(query: DecodeLayerQuery, _device=None) -> dict[str, tuple[object, ...]]:
    transports = ("bypass",) if query.world_size == 1 else ("oneshot", "rsag")
    return {
        "transport": transports,
        "use_pdl": (True, False),
    }


TUNING = TuningContract(
    component_id="moe.decode",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(DecodeLayerQuery.__dataclass_fields__),
    config_fields=frozenset(DecodeLayerConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=_encode_config,
    decode_config=_decode_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="transport", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="use_pdl", values=(True, False), binding=ParameterBinding.COMPILE),
    ),
    parameters=_parameters,
)


__all__ = [
    "DecodeLayerConfig",
    "DecodeLayerQuery",
    "TUNING",
    "validate_decode_geometry",
]
