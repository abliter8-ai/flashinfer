"""Tuning contract and query/config types for ``b12x.decode`` (``moe.decode``)."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import FrozenMapping
from b12x.preparation.tuning import Knob, ParameterBinding, TuningContract

from ._tile_ar import resolve_tile_ar_transport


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


def _validate_query(query: DecodeLayerQuery, _device=None) -> None:
    if not isinstance(query, DecodeLayerQuery):
        raise TypeError("query must be DecodeLayerQuery")
    if query.backend not in ("w4a8", "w4a8_ffn", "trellismx_p8"):
        raise ValueError(f"unsupported decode backend {query.backend!r}")
    if query.world_size not in (1, 2, 3, 4):
        raise ValueError(f"unsupported world_size {query.world_size}")
    if not 0 <= query.rank < query.world_size:
        raise ValueError(f"rank {query.rank} out of [0, {query.world_size})")
    if query.hidden_size <= 0 or query.hidden_size % 256 != 0:
        raise ValueError(
            f"hidden_size must be a multiple of 256, got {query.hidden_size}"
        )
    if query.max_tokens <= 0 or query.max_tokens > 128:
        raise ValueError(f"max_tokens must be in [1, 128], got {query.max_tokens}")
    if query.shared_inter < 0 or (
        query.shared_inter > 0 and query.shared_inter % 64 != 0
    ):
        raise ValueError(
            f"shared_inter must be 0 or a multiple of 64 >= 64, got {query.shared_inter}"
        )
    if query.backend != "w4a8_ffn":
        if query.local_groups <= 0:
            raise ValueError(f"local_groups must be >= 1, got {query.local_groups}")
        if query.rank_dim < 128 or query.rank_dim % 128 != 0:
            raise ValueError(
                f"rank_dim must be a positive multiple of 128, got {query.rank_dim}"
            )
        if query.group_width < 128 or query.group_width % 128 != 0:
            raise ValueError(
                f"group_width must be a positive multiple of 128, got {query.group_width}"
            )
        if query.fuse_inv_rope and query.group_width % 512 != 0:
            raise ValueError(
                f"fuse_inv_rope=True requires group_width % 512 == 0, got {query.group_width}"
            )
    if query.backend == "trellismx_p8" and query.hidden_size % 512 != 0:
        raise ValueError(
            f"trellismx_p8 backend requires hidden_size % 512 == 0, got {query.hidden_size}"
        )
    if query.backend == "trellismx_p8" and not query.has_attn_fn:
        raise ValueError("trellismx_p8 backend requires has_attn_fn=True")
    if query.backend == "trellismx_p8":
        if query.p8_input_mode not in ("1plane", "rp2"):
            raise ValueError(f"unsupported p8_input_mode {query.p8_input_mode!r}")
        if query.p8_input_mode == "rp2" and query.rp2_stride < query.max_tokens:
            raise ValueError(
                f"p8_input_mode='rp2' requires rp2_stride >= max_tokens ({query.max_tokens}) "
                f"to avoid plane overlap, got {query.rp2_stride}"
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


__all__ = ["DecodeLayerConfig", "DecodeLayerQuery", "TUNING"]
