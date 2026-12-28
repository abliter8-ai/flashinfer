"""Typed tuning contract for contiguous batched and varlen attention."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from b12x.preparation._efficiency import (
    capture_autotune_effort,
)

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

from ._contracts import INT32_MAX


@dataclass(frozen=True, kw_only=True)
class VarlenAttentionQuery:
    variant: str
    dtype: str
    causal: bool
    batch_size: int
    q_heads: int
    kv_heads: int
    q_head_dim: int
    v_head_dim: int
    query_rows: int
    kv_rows: int
    max_seqlen_q: int
    max_seqlen_k: int
    math_mode: str = "flash"
    q_row_stride: int = 0
    k_row_stride: int = 0
    v_row_stride: int = 0
    block_sparse: bool = False
    per_segment_tiles: bool = False
    block_tile_m: int = 0
    block_tile_n: int = 0
    window_size_left: int = -1
    window_size_right: int = -1
    autotune_effort: str = field(default_factory=capture_autotune_effort)


@dataclass(frozen=True, kw_only=True)
class VarlenAttentionConfig:
    tile_m: int
    tile_n: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "VarlenAttentionConfig":
        if not isinstance(payload, Mapping) or set(payload) != {"tile_m", "tile_n"}:
            raise ValueError("varlen attention configs require tile_m and tile_n")
        tile_m = payload["tile_m"]
        tile_n = payload["tile_n"]
        if type(tile_m) is not int or type(tile_n) is not int:
            raise ValueError("varlen attention tile_m and tile_n must be integers")
        return cls(tile_m=tile_m, tile_n=tile_n)

    def to_dict(self) -> dict[str, object]:
        return {"tile_m": self.tile_m, "tile_n": self.tile_n}


def _encode(query: VarlenAttentionQuery) -> dict[str, object]:
    return {
        name: getattr(query, name) for name in VarlenAttentionQuery.__dataclass_fields__
    }


# ContiguousAttentionForwardKernel sets num_mma_regs = 248 (within the SM120
# 256-register/thread ceiling) across 4 compute warps (128 threads), holding
# FP32 S/P (tile_m x tile_n) and O (tile_m x v_width) accumulators in registers.
_FP32_ACCUM_REGS_PER_THREAD = 256
_COMPUTE_THREADS = 4 * 32
_ACCUM_BUDGET_ELEMS = _FP32_ACCUM_REGS_PER_THREAD * _COMPUTE_THREADS


def _within_accum_budget(tile_m: int, tile_n: int, v_width: int) -> bool:
    return tile_m * (tile_n + v_width) <= _ACCUM_BUDGET_ELEMS or (
        tile_m == 64 and tile_n == 16
    )


def _clamp_default_to_accum_budget(
    tile_m: int, tile_n: int, v_width: int
) -> tuple[int, int]:
    if _within_accum_budget(tile_m, tile_n, v_width):
        return tile_m, tile_n
    for candidate_m in (tile_m, 64):
        max_n = ((_ACCUM_BUDGET_ELEMS // candidate_m) - v_width) // 16 * 16
        if max_n >= 16:
            return candidate_m, min(tile_n, max_n)
    return 64, 16


def _is_sm121_device(device: DeviceIdentity | None) -> bool:
    return device is not None and device.compute_capability == (12, 1)


def _is_sm121_aligned_causal_dims(query: VarlenAttentionQuery) -> bool:
    return (
        32 <= query.q_head_dim <= 128
        and query.q_head_dim % 16 == 0
        and 32 <= query.v_head_dim <= query.q_head_dim
        and query.v_head_dim % 16 == 0
    )


def _default_config(
    query: VarlenAttentionQuery,
    device: DeviceIdentity | None,
) -> VarlenAttentionConfig:
    _validate_query(query, device)
    if query.block_sparse and query.block_tile_m:
        return VarlenAttentionConfig(
            tile_m=query.block_tile_m, tile_n=query.block_tile_n
        )
    is_sm121 = _is_sm121_device(device)
    is_sm121_flash = is_sm121 and not query.block_sparse and query.math_mode == "flash"
    # On SM121, a causal flash query whose tile_m=64 grid fits inside a single
    # wave of active SMs either eliminates >= 64 padded Q rows (max_seqlen_q <= 64)
    # or doubles active SM parallelism without adding a second wave, while
    # halving causal diagonal waste.
    sm121_single_wave_causal = (
        is_sm121_flash
        and device is not None
        and query.causal
        and _is_sm121_aligned_causal_dims(query)
        and query.batch_size > 0
        and query.q_heads > 0
        and query.max_seqlen_q > 0
        and query.batch_size * query.q_heads * ((query.max_seqlen_q + 63) // 64)
        <= device.sm_count
    )
    if query.q_head_dim <= 64:
        if sm121_single_wave_causal:
            tile_m, tile_n = 64, 80
        elif is_sm121_flash and query.causal and _is_sm121_aligned_causal_dims(query):
            # On SM121, causal D<=64 with tile_n=128 wastes up to 127 masked
            # keys per diagonal block and stages twice the K/V SMEM and S/P
            # accumulators; (128, 64) halves diagonal waste while preserving
            # 128-row Q reuse.
            tile_m, tile_n = 128, 64
        else:
            tile_m, tile_n = 128, 128
    elif query.q_head_dim <= 128:
        if sm121_single_wave_causal:
            tile_m, tile_n = 64, 80
        elif (
            is_sm121_flash
            and not query.causal
            and query.dtype == "bfloat16"
            and query.q_head_dim == 72
            and query.v_head_dim == 72
            and query.window_size_left < 0
            and query.window_size_right < 0
            and query.max_seqlen_q >= 1536
            and query.max_seqlen_k >= 1536
            and query.batch_size > 0
            and query.kv_rows >= 1024 * query.batch_size
        ):
            # On SM121, non-causal BF16 D=72 vision attention (padded to 80 in
            # SMEM) amortizes unaligned 144-byte K/V row loads over half as
            # many K-loop iterations with tile_n=128 while staying within the
            # 256-register FP32 accumulator ceiling.
            tile_m, tile_n = 128, 128
        else:
            tile_m, tile_n = 128, 64
    elif query.q_head_dim == 192 and query.v_head_dim <= 128:
        # On SM121 (GB10, 48 SMs), shrinking tile_n from 64 to 48 for BF16
        # causal MLA prefill (max_seqlen_k >= 512) lowers K-stage SMEM and
        # diagonal waste without losing 128-row Q reuse; FP16 and short
        # contexts (< 512) retain (128, 64).
        if (
            is_sm121
            and query.v_head_dim == 128
            and not query.block_sparse
            and query.causal
            and query.dtype == "bfloat16"
            and query.max_seqlen_k >= 512
        ):
            tile_m, tile_n = 128, 48
        else:
            tile_m, tile_n = 128, 64
    elif query.q_head_dim == 256:
        # On SM121, full-context causal D=256 prefill (max_seqlen_k >= 1024,
        # window_size_left < 0) benefits from wider K/V tiles ((64, 64) for
        # BF16 with max_seqlen_k >= 1536 and >= 16 active head-batch groups,
        # (64, 48) otherwise) that amortize inner-loop overhead over fewer K
        # blocks while staying inside the 256-register FP32 accumulator budget.
        # Sliding-window layers (window_size_left >= 0) and short contexts
        # (< 1024) retain (64, 32) to avoid edge waste.
        if (
            is_sm121
            and query.v_head_dim == 256
            and not query.block_sparse
            and query.causal
            and query.window_size_left < 0
            and query.window_size_right < 0
            and query.max_seqlen_k >= 1024
        ):
            if (
                query.dtype == "bfloat16"
                and query.max_seqlen_k >= 1536
                and query.batch_size * query.q_heads >= 16
            ):
                tile_m, tile_n = 64, 64
            else:
                tile_m, tile_n = 64, 48
        else:
            tile_m, tile_n = 64, 32 if query.causal else 48
    else:
        raise ValueError(f"unsupported contiguous head_dim={query.q_head_dim}")
    v_width = (query.v_head_dim + 15) // 16 * 16
    tile_m, tile_n = _clamp_default_to_accum_budget(tile_m, tile_n, v_width)
    return VarlenAttentionConfig(tile_m=tile_m, tile_n=tile_n)


def _validate_query(
    query: VarlenAttentionQuery,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(query, VarlenAttentionQuery):
        raise TypeError("query must be a VarlenAttentionQuery")
    for name in ("causal", "block_sparse", "per_segment_tiles"):
        if type(getattr(query, name)) is not bool:
            raise ValueError(f"attention {name} must be a bool")
    if type(query.variant) is not str or query.variant not in ("batched", "varlen"):
        raise ValueError(f"unsupported attention variant {query.variant!r}")
    if type(query.dtype) is not str or query.dtype not in ("bfloat16", "float16"):
        raise ValueError(f"unsupported attention dtype {query.dtype!r}")
    if type(query.math_mode) is not str or query.math_mode not in (
        "flash",
        "eager_bf16",
    ):
        raise ValueError(f"unsupported attention math mode {query.math_mode!r}")
    if not isinstance(query.autotune_effort, str) or query.autotune_effort not in (
        "off",
        "default",
        "audit",
    ):
        raise ValueError(
            f"unsupported attention autotune_effort {query.autotune_effort!r}"
        )
    for name in (
        "batch_size",
        "q_heads",
        "kv_heads",
        "q_head_dim",
        "v_head_dim",
        "query_rows",
        "kv_rows",
        "max_seqlen_q",
        "max_seqlen_k",
        "q_row_stride",
        "k_row_stride",
        "v_row_stride",
        "block_tile_m",
        "block_tile_n",
    ):
        value = getattr(query, name)
        if type(value) is not int or value < 0 or value > INT32_MAX:
            raise ValueError(
                f"attention {name} must be a non-negative int32 integer, got {value!r}"
            )
    if (
        type(query.window_size_left) is not int
        or query.window_size_left < -1
        or query.window_size_left > INT32_MAX
    ):
        raise ValueError("attention window_size_left must be an int32 integer >= -1")
    if (
        type(query.window_size_right) is not int
        or query.window_size_right < -1
        or query.window_size_right > INT32_MAX
    ):
        raise ValueError("attention window_size_right must be an int32 integer >= -1")
    if query.q_heads <= 0 or query.kv_heads <= 0:
        raise ValueError("attention head counts must be positive")
    if query.q_heads % query.kv_heads:
        raise ValueError("q_heads must be divisible by kv_heads")
    if query.q_head_dim <= 0 or query.v_head_dim <= 0:
        raise ValueError("attention head dimensions must be positive")
    if query.q_head_dim % 8 or query.v_head_dim % 8:
        raise ValueError("attention head dimensions must be multiples of 8")
    if query.variant == "batched" and (query.block_sparse or query.per_segment_tiles):
        raise ValueError("block_sparse and per_segment_tiles require varlen attention")
    if query.per_segment_tiles and not query.block_sparse:
        raise ValueError("per_segment_tiles requires block_sparse=True")
    if query.block_sparse:
        if (query.block_tile_m == 0) != (query.block_tile_n == 0):
            raise ValueError(
                "Sparse attention block_tile_m and block_tile_n must both be zero or both be positive"
            )
        if query.block_tile_m and (query.block_tile_m % 64 or query.block_tile_n % 16):
            raise ValueError(
                "Sparse attention block_tile_m must be a multiple of 64 and block_tile_n a multiple of 16"
            )
    elif query.block_tile_m or query.block_tile_n:
        raise ValueError(
            "block_tile_m and block_tile_n must be zero unless block_sparse=True"
        )
    if query.math_mode == "eager_bf16" and (
        query.variant != "varlen"
        or query.dtype != "bfloat16"
        or query.causal
        or query.block_sparse
        or query.per_segment_tiles
        or query.window_size_left != -1
        or query.window_size_right != -1
        or query.q_heads != query.kv_heads
        or query.query_rows <= 0
        or query.kv_rows <= 0
        or query.batch_size <= 0
    ):
        raise ValueError(
            "eager_bf16 requires dense noncausal BF16 varlen attention with equal Q/KV heads"
        )


def _validate_config(
    _query: VarlenAttentionQuery,
    config: VarlenAttentionConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, VarlenAttentionConfig):
        raise TypeError("config must be a VarlenAttentionConfig")
    if type(config.tile_m) is not int or type(config.tile_n) is not int:
        raise ValueError("attention tile dimensions must be integers")
    if (
        _query.block_sparse
        and _query.block_tile_m
        and (
            config.tile_m,
            config.tile_n,
        )
        != (
            _query.block_tile_m,
            _query.block_tile_n,
        )
    ):
        raise ValueError(
            "Sparse attention tiles must match the declared CSR block geometry"
        )
    if config.tile_m <= 0 or config.tile_n <= 0:
        raise ValueError("attention tile dimensions must be positive")
    if config.tile_m > INT32_MAX or config.tile_n > INT32_MAX:
        raise ValueError("attention tile dimensions must fit in int32")
    if config.tile_m % 64 or config.tile_n % 16:
        raise ValueError(
            "attention tile_m must be a multiple of 64 and tile_n must be a multiple of 16"
        )


def _tuning_parameters(
    query: VarlenAttentionQuery,
    _device: DeviceIdentity | None,
):
    import cutlass.utils as utils

    # Production fixes four compute warps, one stage and 160 threads. These
    # independent bounds contain every tile that can fit shared storage;
    # materialization applies the exact joint can_implement predicate.
    _validate_query(query, _device)
    if query.block_sparse:
        if query.block_tile_m <= 0 or query.block_tile_n <= 0:
            raise ValueError(
                "Sparse attention parameter space requires positive block_tile_m and block_tile_n"
            )
        return ParameterSpace.create(
            TUNING.knobs,
            values={"tile_m": (query.block_tile_m,), "tile_n": (query.block_tile_n,)},
            autotune_effort=query.autotune_effort,
        )
    # ContiguousAttentionForwardKernel.can_implement and __call__ bound shared
    # memory to SM120 capacity; keep parameter-space bounds aligned with it.
    capacity = utils.get_smem_capacity_in_bytes("sm_120")
    q_width = (query.q_head_dim + 15) // 16 * 16
    v_width = (query.v_head_dim + 15) // 16 * 16
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "tile_m": range(64, capacity // (2 * q_width) + 1, 64),
            "tile_n": range(16, capacity // (2 * (q_width + v_width)) + 1, 16),
        },
        autotune_effort=query.autotune_effort,
        predicates=(lambda p: p["tile_m"] <= 256,),
        efficiency_predicates=(
            lambda p: p["tile_m"] <= 128,
            # Prune tiles exceeding the 256-register/thread FP32 accumulator
            # ceiling (forcing heavy local-memory spills and inflating the CUDA
            # context local-memory pool during autotuning), while preserving the
            # smallest (64, 16) tile floor so large v_head_dim never empties the
            # default candidate space.
            lambda p: _within_accum_budget(p["tile_m"], p["tile_n"], v_width),
        ),
    )


def _materialize_tuning(
    query: VarlenAttentionQuery,
    _device: DeviceIdentity | None,
    choice: FrozenMapping,
) -> VarlenAttentionConfig:
    import cutlass

    from .._shared.contiguous.forward import ContiguousAttentionForwardKernel

    if any(type(choice[name]) is not int for name in ("tile_m", "tile_n")):
        raise ValueError("attention tuning tiles must be integers")
    config = VarlenAttentionConfig.from_config(choice)
    _validate_config(query, config, _device)
    dtype = cutlass.BFloat16 if query.dtype == "bfloat16" else cutlass.Float16
    if not ContiguousAttentionForwardKernel.can_implement(
        dtype,
        query.q_head_dim,
        query.v_head_dim,
        config.tile_m,
        config.tile_n,
        1,
        160,
        query.causal,
    ):
        raise ValueError(
            "attention tuning tile is unsupported by the production kernel"
        )
    return config


TUNING = TuningContract(
    component_id="attention.varlen",
    query_schema_version=25,
    config_schema_version=22,
    query_fields=frozenset(VarlenAttentionQuery.__dataclass_fields__),
    config_fields=frozenset(VarlenAttentionConfig.__dataclass_fields__),
    encode_query=_encode,
    encode_config=VarlenAttentionConfig.to_dict,
    decode_config=VarlenAttentionConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="tile_m", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="tile_n", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=5,
    parameters=_tuning_parameters,
    materialize=_materialize_tuning,
)


__all__ = ["VarlenAttentionConfig", "VarlenAttentionQuery", "TUNING"]
