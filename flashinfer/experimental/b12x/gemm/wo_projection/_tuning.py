"""Startup selection for W_o projection launch geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from b12x._lib.utils.split_k_scoring import (
    SMALL_M_SPLIT_K_MAX_TOKENS,
    combined_small_m_split_k_penalty_us,
    effective_tc_gemv_k64_warps,
    split_k_needs_memset,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)
from b12x.preparation.tuning import scoring_physical_sm_count


@dataclass(frozen=True, kw_only=True)
class WoProjectionQuery:
    dtype: str
    max_tokens: int
    dynamic_tokens: bool = False
    groups: int
    group_width: int
    rank: int
    hidden: int
    codegen: FrozenMapping = FrozenMapping()
    operation: str = "plain"
    heads_per_group: int | None = None
    nope_dim: int | None = None
    rope_dim: int | None = None
    return_3d: bool = False
    positions_dtype: str = "int64"
    cos_sin_dtype: str = "bfloat16"
    sfb_k_replicated: bool = False
    wo_a_tiled: bool = False
    wo_b_tiled: bool = False
    # WO-B weights and scales are ready before a dependent launch and remain
    # unchanged until completion. Required for pre-wait A16 TC-GEMV RHS loads.
    rhs_prefetch_ready: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(self, "codegen", FrozenMapping(self.codegen))
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class WoProjectionConfig:
    backend: str = "mxfp8"
    decode_tile_n: int = 0
    wo_a_split_k: int = 1
    wo_b_split_k: int = 1
    wo_a_warps: int = 4
    wo_b_warps: int = 4
    wo_a_dsmem: bool | None = None
    wo_b_dsmem: bool | None = None
    wo_a_mma_tiler_mn: tuple[int, int] | None = None
    wo_b_mma_tiler_mn: tuple[int, int] | None = None
    wo_a_tile_k: int | None = None
    wo_b_tile_k: int | None = None
    wo_a_swap_ab: bool = False
    wo_b_swap_ab: bool = False
    wo_a_evict_first: bool = False
    wo_b_evict_first: bool = False
    wo_a_large_m_unroll: bool | None = None
    wo_b_large_m_unroll: bool | None = None
    wo_a_preserve_raster: bool | None = None
    wo_b_preserve_raster: bool | None = None
    wo_a_prefill_variant: str | None = None
    wo_b_prefill_variant: str | None = None
    programmatic_serialization: bool = False


from b12x._lib.dense_gemm.config import (
    PREFILL_128X256_VARIANTS as _WO_PREFILL_128X256_VARIANTS,
    _is_high_sm_sm120_device,
    _use_low_sm_dense_tactics,
)

_WO_DENSE_CANDIDATE_TILES = ((128, 128), (128, 64), (64, 128))


def _ordered_first(first, items):
    return tuple(dict.fromkeys((first, *items)))


def _decode_wo_config(payload) -> WoProjectionConfig:
    data = dict(payload)
    for key in ("wo_a_mma_tiler_mn", "wo_b_mma_tiler_mn"):
        val = data.get(key)
        if isinstance(val, list):
            data[key] = tuple(val)
    return WoProjectionConfig(**data)


def _is_sm121(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        identity = getattr(device, "identity", None)
        cap = getattr(identity, "compute_capability", None)
    return (
        isinstance(cap, (tuple, list))
        and len(cap) == 2
        and all(type(v) is int and v >= 0 for v in cap)
        and (cap[0], cap[1]) == (12, 1)
    )


def _device_sm_count(device) -> int:
    if device is None:
        return 0
    raw = getattr(device, "sm_count", None)
    if raw is None:
        identity = getattr(device, "identity", None)
        raw = getattr(identity, "sm_count", None)
    return int(raw) if type(raw) is int and raw > 0 else 0


def _dense_autotune_geometry(query, device):
    """Return dense autotuning metadata for SM120/SM121 prefill WO, or None if ineligible."""
    if not (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.dtype == "bfloat16"
        and query.max_tokens >= 64
        and not query.wo_a_tiled
        and not query.wo_b_tiled
        and not query.sfb_k_replicated
        and query.group_width % 128 == 0
        and (query.groups * query.rank) % 128 == 0
        and query.rank >= 64
        and query.rank % 8 == 0
        and query.hidden >= 64
        and query.hidden % 8 == 0
    ):
        return None
    import cutlass
    from b12x._lib.dense_gemm.config import (
        _PREFILL_128X256_QUANTIZE_C,
        _dense_gemm_policy_for,
    )
    from b12x._lib.dense_gemm.kernel import DenseGemmKernel
    from b12x._lib.dense_gemm.policy import (
        _select_default_dense_gemm_plan,
        _select_mxfp8_tile_k,
    )
    from b12x._lib.utils.l2 import resolve_l2_cache_bytes

    sm_count = _device_sm_count(device)
    if sm_count <= 0:
        return None
    l2_cache_bytes = resolve_l2_cache_bytes(device)
    m = query.max_tokens
    plan_a = _select_default_dense_gemm_plan(
        m,
        query.rank,
        query.group_width,
        sm_count,
        is_mxfp8=True,
        expected_m=m,
        batch=query.groups,
        l2_cache_bytes=l2_cache_bytes,
    )
    plan_b = _select_default_dense_gemm_plan(
        m,
        query.hidden,
        query.groups * query.rank,
        sm_count,
        is_mxfp8=True,
        expected_m=m,
        batch=1,
        l2_cache_bytes=l2_cache_bytes,
    )
    if (
        plan_a.load_path != "tma"
        or plan_a.swap_ab
        or plan_b.load_path != "tma"
        or plan_b.swap_ab
    ):
        return None
    def_a_tk = _select_mxfp8_tile_k(
        m,
        query.rank,
        query.group_width,
        m,
        sm_count,
        batch=query.groups,
        l2_cache_bytes=l2_cache_bytes,
    )
    if plan_a.mma_tiler_mn[0] != 128 and query.group_width % 128 == 0:
        def_a_tk = 128
    def_b_tk = _select_mxfp8_tile_k(
        m,
        query.hidden,
        query.groups * query.rank,
        m,
        sm_count,
        batch=1,
        l2_cache_bytes=l2_cache_bytes,
    )
    if plan_b.mma_tiler_mn[0] != 128 and (query.groups * query.rank) % 128 == 0:
        def_b_tk = 128
    policy_a = _dense_gemm_policy_for(
        m=m,
        n=query.rank,
        k=query.group_width,
        l=query.groups,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=plan_a.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=def_a_tk,
        expected_m=m,
        generalize_mxfp8_split_k=True,
        l2_cache_bytes=l2_cache_bytes,
    )
    policy_b = _dense_gemm_policy_for(
        m=m,
        n=query.hidden,
        k=query.groups * query.rank,
        l=1,
        ab_dtype=cutlass.Float8E4M3FN,
        c_dtype=cutlass.BFloat16,
        mma_tiler_mn=plan_b.mma_tiler_mn,
        cluster_shape_mn=(1, 1),
        sm_count=sm_count,
        tile_k=def_b_tk,
        expected_m=m,
        generalize_mxfp8_split_k=True,
        l2_cache_bytes=l2_cache_bytes,
    )
    if policy_a.split_k_slices != 1 or policy_b.split_k_slices != 1:
        return None

    def _legal_tiles(def_tile, n, k, batch, *, allow_128x256: bool = False):
        tiles = []
        swap_tiles = set()
        candidates = (
            (*_WO_DENSE_CANDIDATE_TILES, (128, 256))
            if allow_128x256
            else _WO_DENSE_CANDIDATE_TILES
        )
        for tile in _ordered_first(def_tile, candidates):
            if not DenseGemmKernel.can_implement(
                cutlass.Float8E4M3FN,
                cutlass.Float8E8M0FNU,
                32,
                cutlass.BFloat16,
                tile,
                (1, 1),
                n,
                k,
                batch,
                "k",
                "k",
                "n",
                load_path="tma",
                swap_ab=False,
                block_fp8=False,
            ):
                continue
            p_check = _dense_gemm_policy_for(
                m=m,
                n=n,
                k=k,
                l=batch,
                ab_dtype=cutlass.Float8E4M3FN,
                c_dtype=cutlass.BFloat16,
                mma_tiler_mn=tile,
                cluster_shape_mn=(1, 1),
                sm_count=sm_count,
                tile_k=64 if tile == (128, 256) else 128,
                expected_m=m,
                generalize_mxfp8_split_k=True,
                l2_cache_bytes=l2_cache_bytes,
            )
            if p_check.split_k_slices != 1:
                continue
            tiles.append(tile)
            if (
                batch == 1
                and tile != (128, 256)
                and DenseGemmKernel.can_implement(
                    cutlass.Float8E4M3FN,
                    cutlass.Float8E8M0FNU,
                    32,
                    cutlass.BFloat16,
                    tile,
                    (1, 1),
                    n,
                    k,
                    batch,
                    "k",
                    "k",
                    "n",
                    load_path="tma",
                    swap_ab=True,
                    block_fp8=False,
                )
            ):
                swap_tiles.add(tile)
        return tuple(tiles), frozenset(swap_tiles)

    # Prefill128x256 fits in the 99 KiB SM120/SM121 opt-in SMEM budget at
    # 1 CTA/SM across full-device and low-SM / Green Context partitions.
    a_allow_128x256 = m >= 512 and _PREFILL_128X256_QUANTIZE_C
    a_tiles, a_swap_tiles = _legal_tiles(
        plan_a.mma_tiler_mn,
        query.rank,
        query.group_width,
        query.groups,
        allow_128x256=a_allow_128x256,
    )
    b_allow_128x256 = m >= 512
    b_tiles, b_swap_tiles = _legal_tiles(
        plan_b.mma_tiler_mn,
        query.hidden,
        query.groups * query.rank,
        1,
        allow_128x256=b_allow_128x256,
    )
    a_tile_ks = (
        _ordered_first(def_a_tk, (64, 128))
        if any(t[0] == 128 for t in a_tiles)
        else (128,)
    )
    b_tile_ks = (
        _ordered_first(def_b_tk, (64, 128))
        if any(t[0] == 128 for t in b_tiles)
        else (128,)
    )
    return {
        "a_tiles": a_tiles,
        "b_tiles": b_tiles,
        "def_a_tile": plan_a.mma_tiler_mn,
        "def_b_tile": plan_b.mma_tiler_mn,
        "a_swap_tiles": a_swap_tiles,
        "b_swap_tiles": b_swap_tiles,
        "a_tile_ks": a_tile_ks,
        "b_tile_ks": b_tile_ks,
        "def_a_tk": def_a_tk,
        "def_b_tk": def_b_tk,
        "def_a_unroll": bool(policy_a.large_m_unroll),
        "def_b_unroll": bool(policy_b.large_m_unroll),
        "allow_preserve_raster": m >= 512,
        "def_a_preserve_raster": bool(policy_a.preserve_raster) if m >= 512 else None,
        "def_b_preserve_raster": bool(policy_b.preserve_raster) if m >= 512 else None,
    }


def _a16_tc_gemv_eligible(query, device):
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.dtype == "bfloat16"
        and not query.wo_a_tiled
        and not query.wo_b_tiled
        and not query.sfb_k_replicated
        and 1 <= query.max_tokens <= 32
        and query.group_width % 64 == 0
        and (query.groups * query.rank) % 64 == 0
        and query.rank % 16 == 0
        and query.hidden % 8 == 0
        and (
            query.operation == "plain"
            or (
                query.operation == "inv_rope"
                and query.nope_dim % 16 == 0
                and query.rope_dim % 16 == 0
                and query.cos_sin_dtype == "float32"
            )
        )
    )


def _decode_domain(query):
    return (
        not query.dynamic_tokens
        and query.dtype == "bfloat16"
        and 1 <= query.max_tokens <= 8
        and query.groups * query.rank % 128 == 0
        and (query.groups == 1 or query.rank % 32 == 0)
    )


def _decode_tuning_geometry(query):
    return _decode_domain(query) and (
        query.groups,
        query.group_width,
        query.rank,
        query.hidden,
    ) == (2, 4096, 1024, 5120)


def _validate_query(query, device):
    if not isinstance(query, WoProjectionQuery):
        raise TypeError("WO query must be WoProjectionQuery")
    if query.dtype not in ("bfloat16", "float16"):
        raise TypeError("WO input must be BF16 or FP16")
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.max_tokens,
            query.groups,
            query.group_width,
            query.rank,
            query.hidden,
        )
    ):
        raise ValueError("WO geometry must contain positive integer dimensions")
    if type(query.dynamic_tokens) is not bool:
        raise TypeError("WO dynamic_tokens must be a boolean")
    if any(
        type(value) is not bool
        for value in (query.sfb_k_replicated, query.wo_a_tiled, query.wo_b_tiled)
    ):
        raise TypeError("WO packed-weight contracts must be boolean")
    if type(query.rhs_prefetch_ready) is not bool:
        raise TypeError("WO rhs_prefetch_ready must be a boolean")
    if query.wo_a_tiled and (query.groups, query.rank, query.group_width) != (
        4,
        1024,
        4096,
    ):
        raise ValueError("tiled WO-A requires four packed 1024-by-4096 weight groups")
    if query.wo_b_tiled and (query.hidden, query.groups * query.rank) != (4096, 4096):
        raise ValueError("tiled WO-B requires the packed 4096-by-4096 weight layout")
    if query.groups > 1 and (query.rank * 2) % 16 != 0:
        raise ValueError(
            "grouped WO-A requires a 16-byte-aligned rank row stride "
            f"(rank % 8 == 0 for {query.dtype}); got groups={query.groups}, rank={query.rank}"
        )
    if query.operation not in ("plain", "inv_rope", "prequantized"):
        raise ValueError("WO operation must be plain, inv_rope, or prequantized")
    if query.operation == "inv_rope" and (
        any(
            type(value) is not int or value <= 0
            for value in (query.heads_per_group, query.nope_dim, query.rope_dim)
        )
        or query.heads_per_group * (query.nope_dim + query.rope_dim)
        != query.group_width
        or query.rope_dim % 2
        or query.positions_dtype not in ("int32", "int64")
        or query.cos_sin_dtype not in ("bfloat16", "float16", "float32")
    ):
        raise ValueError("inverse-RoPE WO geometry or pointer dtypes are invalid")


def _validate(query, config, device):
    _validate_query(query, device)
    if not isinstance(config, WoProjectionConfig) or config.backend not in (
        "mxfp8",
        "a16_tc_gemv",
    ):
        raise ValueError("WO projection requires an MXFP8 or A16 TC-GEMV configuration")
    if config.backend == "a16_tc_gemv":
        if not _a16_tc_gemv_eligible(query, device):
            raise ValueError("WO A16 TC-GEMV backend is ineligible for this query")
        if query.operation == "plain" and query.codegen.get("wo_b_fused_tile", ""):
            raise ValueError(
                "WO A16 TC-GEMV backend cannot override explicit wo_b_fused_tile"
            )
        if (
            type(config.decode_tile_n) is not int
            or config.decode_tile_n not in (16, 32)
            or type(config.wo_a_split_k) is not int
            or config.wo_a_split_k not in (1, 2, 4)
            or (query.group_width // 64) % config.wo_a_split_k != 0
            # Explicit overrides permit wo_b_split_k=2 / wo_*_dsmem across legal
            # decode_tile_n and non-SM121 devices, broader than SM121 candidate search.
            or type(config.wo_b_split_k) is not int
            or config.wo_b_split_k not in (1, 2)
            or ((query.groups * query.rank) // 64) % config.wo_b_split_k != 0
            or type(config.wo_a_warps) is not int
            or config.wo_a_warps not in (4, 8)
            or type(config.wo_b_warps) is not int
            or config.wo_b_warps not in (4, 8)
            or (
                config.wo_a_dsmem is not None
                and (
                    type(config.wo_a_dsmem) is not bool
                    or config.wo_a_split_k not in (2, 4)
                )
            )
            or (
                config.wo_b_dsmem is not None
                and (type(config.wo_b_dsmem) is not bool or config.wo_b_split_k != 2)
            )
            or config.wo_a_mma_tiler_mn is not None
            or config.wo_b_mma_tiler_mn is not None
            or config.wo_a_tile_k is not None
            or config.wo_b_tile_k is not None
            or config.wo_a_swap_ab
            or config.wo_b_swap_ab
            or config.wo_a_evict_first
            or config.wo_b_evict_first
            or config.wo_a_large_m_unroll is not None
            or config.wo_b_large_m_unroll is not None
            or config.wo_a_preserve_raster is not None
            or config.wo_b_preserve_raster is not None
            or config.wo_a_prefill_variant is not None
            or config.wo_b_prefill_variant is not None
            or config.programmatic_serialization
        ):
            raise ValueError("invalid WO A16 TC-GEMV configuration")
        return
    if (
        config.wo_a_split_k != 1
        or config.wo_b_split_k != 1
        or config.wo_a_warps != 4
        or config.wo_b_warps != 4
        or config.wo_a_dsmem is not None
        or config.wo_b_dsmem is not None
    ):
        raise ValueError("WO A16 TC-GEMV knobs require backend='a16_tc_gemv'")
    if type(config.decode_tile_n) is not int or config.decode_tile_n not in (
        0,
        64,
        128,
    ):
        raise ValueError("WO decode_tile_n must be 0, 64 or 128")
    if config.decode_tile_n and not _decode_domain(query):
        raise ValueError("WO decode tile requires static BF16 M1..8 and aligned K/span")
    override = query.codegen.get("wo_b_fused_tile", "")
    if override and config.decode_tile_n not in (0, int(override.split("x")[1])):
        raise ValueError("WO decode tile conflicts with the captured tile control")
    has_dense_override = (
        config.wo_a_mma_tiler_mn is not None
        or config.wo_b_mma_tiler_mn is not None
        or config.wo_a_tile_k is not None
        or config.wo_b_tile_k is not None
        or config.wo_a_swap_ab
        or config.wo_b_swap_ab
        or config.wo_a_evict_first
        or config.wo_b_evict_first
        or config.wo_a_large_m_unroll is not None
        or config.wo_b_large_m_unroll is not None
        or config.wo_a_preserve_raster is not None
        or config.wo_b_preserve_raster is not None
        or config.wo_a_prefill_variant is not None
        or config.wo_b_prefill_variant is not None
        or config.programmatic_serialization
    )
    if (
        type(config.wo_a_swap_ab) is not bool
        or type(config.wo_b_swap_ab) is not bool
        or type(config.wo_a_evict_first) is not bool
        or type(config.wo_b_evict_first) is not bool
        or type(config.programmatic_serialization) is not bool
        or (
            config.wo_a_large_m_unroll is not None
            and type(config.wo_a_large_m_unroll) is not bool
        )
        or (
            config.wo_b_large_m_unroll is not None
            and type(config.wo_b_large_m_unroll) is not bool
        )
        or (
            config.wo_a_preserve_raster is not None
            and type(config.wo_a_preserve_raster) is not bool
        )
        or (
            config.wo_b_preserve_raster is not None
            and type(config.wo_b_preserve_raster) is not bool
        )
    ):
        raise ValueError("WO dense launch flags must be booleans or None")
    if has_dense_override:
        dense_geo = _dense_autotune_geometry(query, device)
        if dense_geo is None:
            raise ValueError(
                "WO dense launch overrides require SM120 BF16 prefill (max_tokens >= 64)"
            )
        if config.wo_a_mma_tiler_mn is not None and (
            type(config.wo_a_mma_tiler_mn) is not tuple
            or config.wo_a_mma_tiler_mn not in dense_geo["a_tiles"]
        ):
            raise ValueError("invalid wo_a_mma_tiler_mn for WO dense configuration")
        if config.wo_b_mma_tiler_mn is not None and (
            type(config.wo_b_mma_tiler_mn) is not tuple
            or config.wo_b_mma_tiler_mn not in dense_geo["b_tiles"]
        ):
            raise ValueError("invalid wo_b_mma_tiler_mn for WO dense configuration")
        eff_a_tile = (
            dense_geo["def_a_tile"]
            if config.wo_a_mma_tiler_mn is None
            else config.wo_a_mma_tiler_mn
        )
        eff_b_tile = (
            dense_geo["def_b_tile"]
            if config.wo_b_mma_tiler_mn is None
            else config.wo_b_mma_tiler_mn
        )
        if config.wo_a_swap_ab and (
            eff_a_tile not in dense_geo["a_swap_tiles"] or config.wo_a_evict_first
        ):
            raise ValueError("invalid wo_a_swap_ab for WO dense configuration")
        if config.wo_b_swap_ab and (
            eff_b_tile not in dense_geo["b_swap_tiles"] or config.wo_b_evict_first
        ):
            raise ValueError("invalid wo_b_swap_ab for WO dense configuration")
        a_allowed_tks = (
            (64,)
            if eff_a_tile == (128, 256)
            else (64, 128)
            if (eff_a_tile[0] == 128 and not config.wo_a_swap_ab)
            else (128,)
        )
        b_allowed_tks = (
            (64,)
            if eff_b_tile == (128, 256)
            else (64, 128)
            if (eff_b_tile[0] == 128 and not config.wo_b_swap_ab)
            else (128,)
        )
        if eff_a_tile == (128, 256) and (
            config.wo_a_swap_ab
            or config.wo_a_evict_first
            or config.programmatic_serialization
        ):
            raise ValueError(
                "wo_a (128, 256) requires unswapped BK64 TMA without evict-first or PDL"
            )
        if eff_b_tile == (128, 256) and (
            config.wo_b_swap_ab
            or config.wo_b_evict_first
            or config.programmatic_serialization
        ):
            raise ValueError(
                "wo_b (128, 256) requires unswapped BK64 TMA without evict-first or PDL"
            )
        if config.wo_a_tile_k is not None and (
            type(config.wo_a_tile_k) is not int
            or config.wo_a_tile_k not in a_allowed_tks
        ):
            raise ValueError("invalid wo_a_tile_k for WO dense configuration")
        if config.wo_b_tile_k is not None and (
            type(config.wo_b_tile_k) is not int
            or config.wo_b_tile_k not in b_allowed_tks
        ):
            raise ValueError("invalid wo_b_tile_k for WO dense configuration")
        eff_a_tk = (
            (
                128
                if eff_a_tile[0] != 128 or config.wo_a_swap_ab
                else dense_geo["def_a_tk"]
            )
            if config.wo_a_tile_k is None
            else config.wo_a_tile_k
        )
        eff_b_tk = (
            (
                128
                if eff_b_tile[0] != 128 or config.wo_b_swap_ab
                else dense_geo["def_b_tk"]
            )
            if config.wo_b_tile_k is None
            else config.wo_b_tile_k
        )
        if config.programmatic_serialization and (
            eff_a_tk != 128
            or eff_b_tk != 128
            or config.wo_a_swap_ab
            or config.wo_b_swap_ab
        ):
            raise ValueError(
                "WO programmatic_serialization requires unswapped tile_k=128 on both wo_a and wo_b"
            )
        if not dense_geo["allow_preserve_raster"] and (
            config.wo_a_preserve_raster is not None
            or config.wo_b_preserve_raster is not None
        ):
            raise ValueError("WO preserve_raster overrides require max_tokens >= 512")
        if config.wo_a_preserve_raster is True and (
            eff_a_tile not in ((128, 128), (128, 256))
            or eff_a_tk != 64
            or config.wo_a_swap_ab
            or config.wo_a_large_m_unroll is False
        ):
            raise ValueError(
                "wo_a_preserve_raster=True requires unswapped (128, 128/256) BK64 without large_m_unroll=False"
            )
        if config.wo_b_preserve_raster is True and (
            eff_b_tile not in ((128, 128), (128, 256))
            or eff_b_tk != 64
            or config.wo_b_swap_ab
            or config.wo_b_large_m_unroll is False
        ):
            raise ValueError(
                "wo_b_preserve_raster=True requires unswapped (128, 128/256) BK64 without large_m_unroll=False"
            )
        for pv_name, pv_val, eff_tile, n_dim, k_dim, l_dim in (
            (
                "wo_a_prefill_variant",
                config.wo_a_prefill_variant,
                eff_a_tile,
                query.rank,
                query.group_width,
                query.groups,
            ),
            (
                "wo_b_prefill_variant",
                config.wo_b_prefill_variant,
                eff_b_tile,
                query.hidden,
                query.groups * query.rank,
                1,
            ),
        ):
            if pv_val is not None:
                if pv_val not in _WO_PREFILL_128X256_VARIANTS:
                    raise ValueError(f"invalid {pv_name}: {pv_val!r}")
                if eff_tile != (128, 256):
                    raise ValueError(f"{pv_name} requires (128, 256) tile")
                if pv_val == "v15_241_sk":
                    from b12x._lib.dense_gemm._prefill_128x256 import (
                        streamk_required_bytes,
                    )

                    sm_count = _device_sm_count(device)
                    if (
                        streamk_required_bytes(
                            query.max_tokens, n_dim, l_dim, k_dim, sm_count
                        )
                        <= 0
                    ):
                        raise ValueError(
                            f"{pv_name}='v15_241_sk' requires Stream-K eligible geometry"
                        )


def _plain_a16_default_search_eligible(query, device) -> bool:
    """Return True when plain WO decode races A16 TC-GEMV under default effort."""
    return (
        _a16_tc_gemv_eligible(query, device)
        and query.operation == "plain"
        and not query.dynamic_tokens
        and not query.codegen.get("wo_b_fused_tile", "")
        and query.group_width >= 2048
        and query.hidden >= 2048
        and query.groups * (query.rank // 16) >= 64
    )


def _sm121_plain_a16_default_eligible(query, device) -> bool:
    """Return True when SM121 plain WO decode benefits from A16 TC-GEMV default."""
    return _is_sm121(device) and _plain_a16_default_search_eligible(query, device)


def _prefill_128x256_config(a_variant: str, b_variant: str) -> WoProjectionConfig:
    """Return the unswapped (128, 256, 64) prefill default config for explicit variants."""
    return WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_b_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=False,
        wo_b_evict_first=False,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
        wo_a_prefill_variant=a_variant,
        wo_b_prefill_variant=b_variant,
        programmatic_serialization=False,
    )


def _sm121_wo_streamk_default(
    m: int,
    n: int,
    l: int,
    k: int,
    sm_count: int,
) -> bool:
    """Select 2-wave Stream-K (v15_241_sk) for SM121 Prefill128x256 half-wave tails.

    Pure data-parallel Prefill128x256 leaves at least half of the active SMs idle
    on the final wave whenever ``0 < ctas % sm_count <= sm_count // 2``. Requiring
    ``k >= 3072`` (>= 48 BK64 tiles) amortizes transient FP32 partial-reduction
    overhead so shorter-K stages such as TP4 WO-B (``K = 2048``) stay on
    ``v15_241_dp``.
    """
    if sm_count <= 0 or k < 3072 or (k % 128) != 0:
        return False
    ctas = ((m + 127) // 128) * ((n + 255) // 256) * l
    full_waves, rem = divmod(ctas, sm_count)
    if full_waves < 1 or rem == 0 or rem > sm_count // 2:
        return False
    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

    return streamk_required_bytes(m, n, l, k, sm_count) > 0


def _sm121_dense_default_config(query, device, dense_geo):
    """Select SM121 prefill WO defaults from active-SM wave occupancy."""
    m = query.max_tokens
    sm_count = _device_sm_count(device)
    a_256_ctas = query.groups * ((m + 127) // 128) * ((query.rank + 255) // 256)
    b_256_ctas = ((m + 127) // 128) * ((query.hidden + 255) // 256)
    a_waves_ok = sm_count > 0 and (
        a_256_ctas >= 4 * sm_count
        or (
            a_256_ctas >= 2 * sm_count
            and a_256_ctas % sm_count == 0
            and b_256_ctas % sm_count == 0
        )
    )
    if (
        not query.dynamic_tokens
        and sm_count > 0
        and m >= 1536
        and query.group_width >= 4096
        and query.rank >= 1024
        and query.rank % 32 == 0
        and query.groups * query.rank >= 2048
        and query.hidden >= 3712
        and a_waves_ok
        and b_256_ctas >= 4 * sm_count
        and (128, 256) in dense_geo["a_tiles"]
        and (128, 256) in dense_geo["b_tiles"]
        and 64 in dense_geo["a_tile_ks"]
        and 64 in dense_geo["b_tile_ks"]
    ):
        a_var = (
            "v15_241_sk"
            if _sm121_wo_streamk_default(
                m, query.rank, query.groups, query.group_width, sm_count
            )
            else "v15_241_dp"
        )
        b_var = (
            "v15_241_sk"
            if _sm121_wo_streamk_default(
                m, query.hidden, 1, query.groups * query.rank, sm_count
            )
            else "v15_241_dp"
        )
        return _prefill_128x256_config(a_var, b_var)
    a_128_ctas = query.groups * ((m + 127) // 128) * ((query.rank + 127) // 128)
    b_128_ctas = ((m + 127) // 128) * ((query.hidden + 127) // 128)
    if (
        m >= 1024
        and sm_count > 0
        and a_128_ctas >= 2 * sm_count
        and b_128_ctas >= 2 * sm_count
        and (128, 128) in dense_geo["a_tiles"]
        and (128, 128) in dense_geo["b_tiles"]
        and 64 in dense_geo["a_tile_ks"]
        and 64 in dense_geo["b_tile_ks"]
    ):
        return WoProjectionConfig(
            wo_a_mma_tiler_mn=(128, 128),
            wo_b_mma_tiler_mn=(128, 128),
            wo_a_tile_k=64,
            wo_b_tile_k=64,
            wo_a_swap_ab=False,
            wo_b_swap_ab=False,
            wo_a_evict_first=False,
            wo_b_evict_first=False,
            wo_a_large_m_unroll=True,
            wo_b_large_m_unroll=True,
            wo_a_preserve_raster=True,
            wo_b_preserve_raster=True,
            programmatic_serialization=False,
        )
    def_a_tile = dense_geo["def_a_tile"]
    def_b_tile = dense_geo["def_b_tile"]
    def_a_tk = dense_geo["def_a_tk"]
    def_b_tk = dense_geo["def_b_tk"]
    can_evict = m <= 1024 and def_a_tile != (128, 256) and def_b_tile != (128, 256)
    can_pdl = (
        def_a_tk == 128
        and def_b_tk == 128
        and def_a_tile != (128, 256)
        and def_b_tile != (128, 256)
    )
    return WoProjectionConfig(
        wo_a_mma_tiler_mn=def_a_tile,
        wo_b_mma_tiler_mn=def_b_tile,
        wo_a_tile_k=def_a_tk,
        wo_b_tile_k=def_b_tk,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=can_evict,
        wo_b_evict_first=can_evict,
        wo_a_large_m_unroll=dense_geo["def_a_unroll"],
        wo_b_large_m_unroll=dense_geo["def_b_unroll"],
        wo_a_preserve_raster=dense_geo["def_a_preserve_raster"],
        wo_b_preserve_raster=dense_geo["def_b_preserve_raster"],
        programmatic_serialization=can_pdl,
    )


def _default(query, device):
    _validate_query(query, device)
    use_inv_rope_a16 = (
        _a16_tc_gemv_eligible(query, device)
        and not query.dynamic_tokens
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    )
    if use_inv_rope_a16 or _sm121_plain_a16_default_eligible(query, device):
        if _is_sm121(device):
            # On 48-SM SM121 (GB10), decode_tile_n=16 avoids halving WO-B CTA count
            # at M >= 25, wo_b_split_k=2 enables split-K for K_b >= 2048 (auto-DSMEM
            # on full-device SM121, falling back to non-DSMEM split_k=2 via the
            # aliased scratch tail under B12X_TC_GEMV_DSMEM_SPLIT=0 or partitioned
            # green contexts), and keeping wo_a_warps=8 up to M=24 (or when WO-A has
            # <= 64 CTAs and cannot fill 2 CTAs/SM across 48 SMs) hides LPDDR5x latency.
            wo_a_ctas = query.groups * (query.rank // 16)
            k_b = query.groups * query.rank
            wo_a_split_k = (
                2
                if (
                    query.max_tokens <= 8
                    and query.group_width >= 4096
                    and wo_a_ctas <= 192
                    and (query.group_width // 64) % 2 == 0
                    and ((query.group_width // 64) // 2) % 16 == 0
                )
                else 1
            )
            wo_b_split_k = 2 if (k_b >= 2048 and (k_b // 64) % 2 == 0) else 1
            return WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=16,
                wo_a_split_k=wo_a_split_k,
                wo_b_split_k=wo_b_split_k,
                wo_a_warps=8 if (query.max_tokens <= 24 or wo_a_ctas <= 64) else 4,
                wo_b_warps=8 if query.max_tokens <= 8 else 4,
            )
        wo_b_tn = 32 if query.max_tokens >= 25 else 16
        if not _is_high_sm_sm120_device(device):
            warps = 8 if query.max_tokens <= 8 else 4
            return WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=wo_b_tn,
                wo_a_split_k=1,
                wo_a_warps=warps,
                wo_b_warps=warps,
            )
        wo_a_sk = 1
        if 25 <= query.max_tokens <= 32:
            sm_count = _device_sm_count(device)
            n_blocks = query.groups * ((query.rank + 15) // 16)
            can_split_k2 = (
                n_blocks <= min(192, (sm_count // 2) * 2)
                and (query.group_width // 64) % 2 == 0
            )
            if can_split_k2:
                wo_a_sk = 2
        wo_b_w = 8 if (query.max_tokens <= 8 or 25 <= query.max_tokens <= 32) else 4
        return WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=wo_b_tn,
            wo_a_split_k=wo_a_sk,
            wo_a_warps=8,
            wo_b_warps=wo_b_w,
        )
    dense_geo = _dense_autotune_geometry(query, device)
    if dense_geo is not None:
        if _is_sm121(device):
            return _sm121_dense_default_config(query, device, dense_geo)
        sm_count = _device_sm_count(device)
        m = query.max_tokens
        if (
            _is_high_sm_sm120_device(device)
            and not query.dynamic_tokens
            and m >= 1536
            and query.group_width >= 4096
            and query.rank >= 256
            and query.rank % 32 == 0
            and query.hidden >= 4096
            and (128, 256) in dense_geo["a_tiles"]
            and (128, 256) in dense_geo["b_tiles"]
            and 64 in dense_geo["a_tile_ks"]
            and 64 in dense_geo["b_tile_ks"]
        ):
            from b12x._lib.dense_gemm._prefill_128x256 import streamk_should_auto_enable

            a_sk = streamk_should_auto_enable(
                m, query.rank, query.groups, query.group_width, sm_count
            )
            b_sk = streamk_should_auto_enable(
                m, query.hidden, 1, query.groups * query.rank, sm_count
            )
            return _prefill_128x256_config(
                "v15_241_sk" if a_sk else "v15_241_dp",
                "v15_241_sk" if b_sk else "v15_241_dp",
            )
        return WoProjectionConfig(
            wo_a_mma_tiler_mn=dense_geo["def_a_tile"],
            wo_b_mma_tiler_mn=dense_geo["def_b_tile"],
            wo_a_tile_k=dense_geo["def_a_tk"],
            wo_b_tile_k=dense_geo["def_b_tk"],
            wo_a_swap_ab=False,
            wo_b_swap_ab=False,
            wo_a_evict_first=False,
            wo_b_evict_first=False,
            wo_a_large_m_unroll=dense_geo["def_a_unroll"],
            wo_b_large_m_unroll=dense_geo["def_b_unroll"],
            wo_a_preserve_raster=dense_geo["def_a_preserve_raster"],
            wo_b_preserve_raster=dense_geo["def_b_preserve_raster"],
            programmatic_serialization=False,
        )
    if not _decode_tuning_geometry(query):
        return WoProjectionConfig()
    override = query.codegen.get("wo_b_fused_tile", "")
    tile_n = (
        int(override.split("x")[1])
        if override
        else (64 if query.max_tokens == 1 else 128)
    )
    return WoProjectionConfig(decode_tile_n=tile_n)


def _parameters(query, device):
    override = query.codegen.get("wo_b_fused_tile", "")
    mxfp8_tiles = (0, int(override.split("x")[1])) if override else (0, 64, 128)
    mxfp8_tiles = mxfp8_tiles if _decode_domain(query) else (0,)
    inv_rope_a16_ok = (
        _a16_tc_gemv_eligible(query, device)
        and query.operation == "inv_rope"
        and query.cos_sin_dtype == "float32"
    )
    plain_a16_ok = (
        _a16_tc_gemv_eligible(query, device)
        and query.operation == "plain"
        and not override
    )
    plain_a16_default_search_ok = _plain_a16_default_search_eligible(query, device)
    a16_ok = inv_rope_a16_ok or plain_a16_ok
    dense_geo = _dense_autotune_geometry(query, device)
    a16_tiles = (16, 32) if query.max_tokens >= 17 else (16,)
    a16_splits = [1]
    if a16_ok and query.groups * ((query.rank + 15) // 16) <= 192:
        for sk in (2, 4):
            if (query.group_width // 64) % sk == 0:
                a16_splits.append(sk)
    a16_splits = tuple(a16_splits)
    k_b = query.groups * query.rank
    a16_b_splits = (
        (1, 2)
        if (a16_ok and _is_sm121(device) and k_b >= 2048 and (k_b // 64) % 2 == 0)
        else (1,)
    )
    sm121_a16_dsmem_race = a16_ok and _is_sm121(device)
    backends = ("mxfp8", "a16_tc_gemv") if a16_ok else ("mxfp8",)
    all_tiles = tuple(dict.fromkeys((*mxfp8_tiles, *(a16_tiles if a16_ok else ()))))

    from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

    race_wo_variants = dense_geo is not None
    raw_sm_count = _device_sm_count(device)
    sm_c = raw_sm_count
    a_has_sk = (
        race_wo_variants
        and (128, 256) in dense_geo["a_tiles"]
        and streamk_required_bytes(
            query.max_tokens, query.rank, query.groups, query.group_width, sm_c
        )
        > 0
    )
    b_has_sk = (
        race_wo_variants
        and (128, 256) in dense_geo["b_tiles"]
        and streamk_required_bytes(
            query.max_tokens, query.hidden, 1, query.groups * query.rank, sm_c
        )
        > 0
    )
    a_pv_active = (
        _WO_PREFILL_128X256_VARIANTS if a_has_sk else _WO_PREFILL_128X256_VARIANTS[:2]
    )
    b_pv_active = (
        _WO_PREFILL_128X256_VARIANTS if b_has_sk else _WO_PREFILL_128X256_VARIANTS[:2]
    )

    def eligible(choice):
        if choice["backend"] == "mxfp8":
            base_ok = (
                choice["decode_tile_n"] in mxfp8_tiles
                and choice["wo_a_split_k"] == 1
                and choice["wo_b_split_k"] == 1
                and choice["wo_a_warps"] == 4
                and choice["wo_b_warps"] == 4
                and choice["wo_a_dsmem"] is None
                and choice["wo_b_dsmem"] is None
            )
            if not base_ok:
                return False
            if dense_geo is None:
                return (
                    choice["wo_a_mma_tiler_mn"] is None
                    and choice["wo_b_mma_tiler_mn"] is None
                    and choice["wo_a_tile_k"] is None
                    and choice["wo_b_tile_k"] is None
                    and not choice["wo_a_swap_ab"]
                    and not choice["wo_b_swap_ab"]
                    and not choice["wo_a_evict_first"]
                    and not choice["wo_b_evict_first"]
                    and choice["wo_a_large_m_unroll"] is None
                    and choice["wo_b_large_m_unroll"] is None
                    and choice["wo_a_preserve_raster"] is None
                    and choice["wo_b_preserve_raster"] is None
                    and choice["wo_a_prefill_variant"] is None
                    and choice["wo_b_prefill_variant"] is None
                    and not choice["programmatic_serialization"]
                )
            a_tile = choice["wo_a_mma_tiler_mn"]
            b_tile = choice["wo_b_mma_tiler_mn"]
            if a_tile not in dense_geo["a_tiles"] or b_tile not in dense_geo["b_tiles"]:
                return False
            if race_wo_variants and a_tile == (128, 256):
                if choice["wo_a_prefill_variant"] not in a_pv_active:
                    return False
            elif choice["wo_a_prefill_variant"] is not None:
                return False
            if race_wo_variants and b_tile == (128, 256):
                if choice["wo_b_prefill_variant"] not in b_pv_active:
                    return False
            elif choice["wo_b_prefill_variant"] is not None:
                return False
            if choice["wo_a_swap_ab"] and (
                a_tile not in dense_geo["a_swap_tiles"]
                or choice["wo_a_tile_k"] != 128
                or choice["wo_a_evict_first"]
            ):
                return False
            if choice["wo_b_swap_ab"] and (
                b_tile not in dense_geo["b_swap_tiles"]
                or choice["wo_b_tile_k"] != 128
                or choice["wo_b_evict_first"]
            ):
                return False
            if a_tile == (128, 256):
                if (
                    choice["wo_a_tile_k"] != 64
                    or choice["wo_a_swap_ab"]
                    or choice["wo_a_evict_first"]
                    or choice["programmatic_serialization"]
                ):
                    return False
            elif a_tile[0] != 128 and choice["wo_a_tile_k"] != 128:
                return False
            if b_tile == (128, 256):
                if (
                    choice["wo_b_tile_k"] != 64
                    or choice["wo_b_swap_ab"]
                    or choice["wo_b_evict_first"]
                    or choice["programmatic_serialization"]
                ):
                    return False
            elif b_tile[0] != 128 and choice["wo_b_tile_k"] != 128:
                return False
            if choice["wo_a_preserve_raster"] is True and (
                a_tile not in ((128, 128), (128, 256))
                or choice["wo_a_tile_k"] != 64
                or choice["wo_a_swap_ab"]
                or choice["wo_a_large_m_unroll"] is False
            ):
                return False
            if choice["wo_b_preserve_raster"] is True and (
                b_tile not in ((128, 128), (128, 256))
                or choice["wo_b_tile_k"] != 64
                or choice["wo_b_swap_ab"]
                or choice["wo_b_large_m_unroll"] is False
            ):
                return False
            if choice["programmatic_serialization"] and (
                choice["wo_a_tile_k"] != 128
                or choice["wo_b_tile_k"] != 128
                or choice["wo_a_swap_ab"]
                or choice["wo_b_swap_ab"]
            ):
                return False
            return True
        if not (
            a16_ok
            and choice["decode_tile_n"] in a16_tiles
            and choice["wo_a_split_k"] in a16_splits
            and choice["wo_b_split_k"] in a16_b_splits
            and choice["wo_a_warps"] in (4, 8)
            and choice["wo_b_warps"] in (4, 8)
            and choice["wo_a_mma_tiler_mn"] is None
            and choice["wo_b_mma_tiler_mn"] is None
            and choice["wo_a_tile_k"] is None
            and choice["wo_b_tile_k"] is None
            and not choice["wo_a_swap_ab"]
            and not choice["wo_b_swap_ab"]
            and not choice["wo_a_evict_first"]
            and not choice["wo_b_evict_first"]
            and choice["wo_a_large_m_unroll"] is None
            and choice["wo_b_large_m_unroll"] is None
            and choice["wo_a_preserve_raster"] is None
            and choice["wo_b_preserve_raster"] is None
            and choice["wo_a_prefill_variant"] is None
            and choice["wo_b_prefill_variant"] is None
            and not choice["programmatic_serialization"]
        ):
            return False
        if choice["wo_b_split_k"] > 1 and choice["decode_tile_n"] != 16:
            return False
        if sm121_a16_dsmem_race:
            if choice["wo_a_split_k"] == 1:
                if choice["wo_a_dsmem"] is not None:
                    return False
            elif (
                choice["wo_a_dsmem"] is True
                and raw_sm_count > 0
                and raw_sm_count < choice["wo_a_split_k"]
            ):
                return False
            if choice["wo_b_split_k"] == 1:
                if choice["wo_b_dsmem"] is not None:
                    return False
            elif (
                choice["wo_b_dsmem"] is True
                and raw_sm_count > 0
                and raw_sm_count < choice["wo_b_split_k"]
            ):
                return False
        elif choice["wo_a_dsmem"] is not None or choice["wo_b_dsmem"] is not None:
            return False
        return True

    def prefer_a16(choice):
        # Single-launch grouped A16 TC-GEMV streams WO-A and WO-B once from DRAM
        # without activation quantization, consistently beating MXFP8 DenseGemm
        # in cold DRAM for M <= 32 even when hot-L2 single-layer tuning prefers MXFP8.
        # Keep MXFP8 candidates reachable for admitted plain WO while pruning
        # unpromoted small/dynamic plain shapes from default-effort A16 search
        # (audit remains free to explore legal small/dynamic A16 candidates).
        if plain_a16_ok and not plain_a16_default_search_ok:
            return choice["backend"] != "a16_tc_gemv"
        return (
            not inv_rope_a16_ok
            or query.dynamic_tokens
            or choice["backend"] == "a16_tc_gemv"
        )

    def compact_a16_dsmem(choice):
        if choice["backend"] != "a16_tc_gemv":
            return True
        # Under default effort on SM121, race auto-DSMEM (None) against explicit
        # high-occupancy non-DSMEM (False) for WO-A split-K, and race WO-B sk=1
        # against sk=2 auto-DSMEM (None); explicit True and WO-B non-DSMEM sk=2
        # remain reachable under audit effort.
        if choice["wo_a_dsmem"] is True:
            return False
        if choice["wo_b_dsmem"] is not None:
            return False
        return True

    def compact_dense_search(choice):
        if dense_geo is None or choice["backend"] != "mxfp8":
            return True
        if (
            _is_sm121(device)
            and query.max_tokens < 1024
            and (
                choice["wo_a_mma_tiler_mn"] == (128, 256)
                or choice["wo_b_mma_tiler_mn"] == (128, 256)
            )
        ):
            return False
        def_a_tile = dense_geo["def_a_tile"]
        def_b_tile = dense_geo["def_b_tile"]
        def_a_tk = dense_geo["def_a_tk"]
        def_b_tk = dense_geo["def_b_tk"]
        def_a_unroll = dense_geo["def_a_unroll"]
        def_b_unroll = dense_geo["def_b_unroll"]
        is_def_tiles = (
            choice["wo_a_mma_tiler_mn"] == def_a_tile
            and choice["wo_b_mma_tiler_mn"] == def_b_tile
        )
        if choice["wo_a_evict_first"] or choice["wo_b_evict_first"]:
            if (
                not is_def_tiles
                or choice["wo_a_evict_first"] != choice["wo_b_evict_first"]
                or choice["wo_a_preserve_raster"] != dense_geo["def_a_preserve_raster"]
                or choice["wo_b_preserve_raster"] != dense_geo["def_b_preserve_raster"]
            ):
                return False
            return choice["wo_a_large_m_unroll"] == choice["wo_b_large_m_unroll"] or (
                choice["wo_a_large_m_unroll"] == def_a_unroll
                and choice["wo_b_large_m_unroll"] == def_b_unroll
            )
        if choice["programmatic_serialization"]:
            if (
                not is_def_tiles
                or choice["wo_a_preserve_raster"] != dense_geo["def_a_preserve_raster"]
                or choice["wo_b_preserve_raster"] != dense_geo["def_b_preserve_raster"]
            ):
                return False
            return choice["wo_a_large_m_unroll"] == choice["wo_b_large_m_unroll"] or (
                choice["wo_a_large_m_unroll"] == def_a_unroll
                and choice["wo_b_large_m_unroll"] == def_b_unroll
            )
        if choice["wo_a_swap_ab"] or choice["wo_b_swap_ab"]:
            if (
                choice["wo_a_swap_ab"]
                and choice["wo_b_swap_ab"]
                or choice["wo_a_preserve_raster"] is True
                or choice["wo_b_preserve_raster"] is True
            ):
                return False
            if choice["wo_a_swap_ab"]:
                return (
                    choice["wo_b_mma_tiler_mn"] == def_b_tile
                    and choice["wo_b_tile_k"] == def_b_tk
                    and choice["wo_a_large_m_unroll"] == def_a_unroll
                    and choice["wo_b_large_m_unroll"] == def_b_unroll
                )
            return (
                choice["wo_a_mma_tiler_mn"] == def_a_tile
                and choice["wo_a_tile_k"] == def_a_tk
                and choice["wo_a_large_m_unroll"] == def_a_unroll
                and choice["wo_b_large_m_unroll"] == def_b_unroll
            )
        unroll_ok = choice["wo_a_large_m_unroll"] == choice["wo_b_large_m_unroll"] or (
            choice["wo_a_large_m_unroll"] == def_a_unroll
            and choice["wo_b_large_m_unroll"] == def_b_unroll
        )
        if not unroll_ok:
            return False
        if dense_geo["allow_preserve_raster"]:
            pr_a = choice["wo_a_preserve_raster"]
            pr_b = choice["wo_b_preserve_raster"]
            if (pr_a is True or pr_b is True) and not (
                pr_a == pr_b
                or (
                    choice["wo_a_mma_tiler_mn"] == def_a_tile
                    and choice["wo_a_tile_k"] == def_a_tk
                    and choice["wo_b_mma_tiler_mn"] == def_b_tile
                    and choice["wo_b_tile_k"] == def_b_tk
                )
                or choice["wo_b_mma_tiler_mn"] == (128, 256)
            ):
                return False
        return True

    a_unroll_vals = (
        _ordered_first(dense_geo["def_a_unroll"], (False, True))
        if dense_geo is not None
        else (None,)
    )
    b_unroll_vals = (
        _ordered_first(dense_geo["def_b_unroll"], (False, True))
        if dense_geo is not None
        else (None,)
    )
    a_pr_vals = (
        _ordered_first(dense_geo["def_a_preserve_raster"], (False, True))
        if (dense_geo is not None and dense_geo["allow_preserve_raster"])
        else (None,)
    )
    b_pr_vals = (
        _ordered_first(dense_geo["def_b_preserve_raster"], (False, True))
        if (dense_geo is not None and dense_geo["allow_preserve_raster"])
        else (None,)
    )
    values = {
        "backend": backends,
        "decode_tile_n": all_tiles,
        "wo_a_split_k": a16_splits if a16_ok else (1,),
        "wo_b_split_k": a16_b_splits if a16_ok else (1,),
        "wo_a_warps": (4, 8) if a16_ok else (4,),
        "wo_b_warps": (4, 8) if a16_ok else (4,),
        "wo_a_dsmem": (
            (None, False, True)
            if (sm121_a16_dsmem_race and len(a16_splits) > 1)
            else (None,)
        ),
        "wo_b_dsmem": (
            (None, False, True)
            if (sm121_a16_dsmem_race and len(a16_b_splits) > 1)
            else (None,)
        ),
        "wo_a_mma_tiler_mn": (
            dense_geo["a_tiles"] if dense_geo is not None else (None,)
        ),
        "wo_b_mma_tiler_mn": (
            dense_geo["b_tiles"] if dense_geo is not None else (None,)
        ),
        "wo_a_tile_k": dense_geo["a_tile_ks"] if dense_geo is not None else (None,),
        "wo_b_tile_k": dense_geo["b_tile_ks"] if dense_geo is not None else (None,),
        "wo_a_swap_ab": (
            (False, True)
            if (dense_geo is not None and dense_geo["a_swap_tiles"])
            else (False,)
        ),
        "wo_b_swap_ab": (
            (False, True)
            if (dense_geo is not None and dense_geo["b_swap_tiles"])
            else (False,)
        ),
        "wo_a_evict_first": (False, True) if dense_geo is not None else (False,),
        "wo_b_evict_first": (False, True) if dense_geo is not None else (False,),
        "wo_a_large_m_unroll": a_unroll_vals,
        "wo_b_large_m_unroll": b_unroll_vals,
        "wo_a_preserve_raster": a_pr_vals,
        "wo_b_preserve_raster": b_pr_vals,
        "wo_a_prefill_variant": (
            (None, *a_pv_active)
            if (race_wo_variants and (128, 256) in dense_geo["a_tiles"])
            else (None,)
        ),
        "wo_b_prefill_variant": (
            (None, *b_pv_active)
            if (race_wo_variants and (128, 256) in dense_geo["b_tiles"])
            else (None,)
        ),
        "programmatic_serialization": (
            (False, True) if dense_geo is not None else (False,)
        ),
    }
    eff_preds: list = [prefer_a16, compact_a16_dsmem, compact_dense_search]
    high_sm = _is_high_sm_sm120_device(device)
    if high_sm and dense_geo is not None and query.max_tokens >= 512:
        compact_a_tiles = tuple(
            t for t in dense_geo["a_tiles"] if t in ((128, 128), (128, 256))
        )
        compact_b_tiles = tuple(
            t for t in dense_geo["b_tiles"] if t in ((128, 128), (128, 256))
        )
        lock_a_tk64 = 64 in dense_geo["a_tile_ks"]
        lock_b_tk64 = 64 in dense_geo["b_tile_ks"]
        drop_a_v15_421 = len(a_pv_active) > 1 and "v15_421_dp" in a_pv_active

        def compact_wo_prefill(choice):
            if choice["backend"] != "mxfp8":
                return True
            if compact_a_tiles and choice["wo_a_mma_tiler_mn"] not in compact_a_tiles:
                return False
            if compact_b_tiles and choice["wo_b_mma_tiler_mn"] not in compact_b_tiles:
                return False
            if lock_a_tk64 and choice["wo_a_tile_k"] != 64:
                return False
            if lock_b_tk64 and choice["wo_b_tile_k"] != 64:
                return False
            if choice["wo_a_swap_ab"] or choice["wo_b_swap_ab"]:
                return False
            if choice["programmatic_serialization"]:
                return False
            if drop_a_v15_421 and choice["wo_a_prefill_variant"] == "v15_421_dp":
                return False
            return True

        default_payload = asdict(_default(query, device))
        if compact_wo_prefill(default_payload):
            eff_preds.append(compact_wo_prefill)

    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        predicates=(eligible,),
        efficiency_predicates=tuple(eff_preds),
        autotune_effort=query.autotune_effort,
    )


def _wo_candidate_score_us(
    query: WoProjectionQuery,
    device: DeviceIdentity | None,
    config: WoProjectionConfig,
    latency_us: float,
) -> float:
    """Adjust small-M (M <= 8) split-K latencies for CUDA-graph capture overhead."""
    latency = float(latency_us)
    if query.max_tokens > SMALL_M_SPLIT_K_MAX_TOKENS or config.backend != "a16_tc_gemv":
        return latency
    physical_sm = getattr(device, "physical_sm_count", None)
    if physical_sm is None:
        physical_sm = scoring_physical_sm_count()
    max_rows = int(query.max_tokens)
    max_m_tiles = (max_rows + 7) // 8
    split_k_launches: list[bool] = []
    wo_a_sk = int(config.wo_a_split_k or 1)
    if wo_a_sk > 1:
        wo_a_blocks = query.groups * ((query.rank + 15) // 16)
        wo_a_warps = effective_tc_gemv_k64_warps(
            query.group_width, wo_a_sk, int(config.wo_a_warps or 4)
        )
        split_k_launches.append(
            split_k_needs_memset(
                split_k=wo_a_sk,
                explicit_dsmem=config.wo_a_dsmem,
                n_blocks=wo_a_blocks,
                n_tiles=1,
                device=device,
                physical_sm_count=physical_sm,
                warps=wo_a_warps,
                max_rows=max_rows,
                estimated_regs_per_thread=48 + 10 * max_m_tiles,
            )
        )
    wo_b_sk = int(config.wo_b_split_k or 1)
    if wo_b_sk > 1:
        tile_n = int(config.decode_tile_n or 16)
        n_tiles = max(1, tile_n // 16)
        wo_b_blocks = (query.hidden + tile_n - 1) // tile_n
        k_b = query.groups * query.rank
        active_k_b = min(k_b, ((k_b + 63) // 64) * 64)
        wo_b_warps = effective_tc_gemv_k64_warps(
            active_k_b, wo_b_sk, int(config.wo_b_warps or 4)
        )
        wo_b_regs = (48 + 14 * max_m_tiles) if n_tiles == 1 else (64 + 24 * max_m_tiles)
        split_k_launches.append(
            split_k_needs_memset(
                split_k=wo_b_sk,
                explicit_dsmem=config.wo_b_dsmem,
                n_blocks=wo_b_blocks,
                n_tiles=n_tiles,
                device=device,
                physical_sm_count=physical_sm,
                warps=wo_b_warps,
                max_rows=max_rows,
                estimated_regs_per_thread=wo_b_regs,
            )
        )
    if not split_k_launches:
        return latency
    return latency + combined_small_m_split_k_penalty_us(latency, split_k_launches)


TUNING = TuningContract(
    component_id="gemm.wo_projection",
    query_schema_version=24,
    config_schema_version=27,
    query_fields=frozenset(WoProjectionQuery.__dataclass_fields__),
    config_fields=frozenset(WoProjectionConfig.__dataclass_fields__),
    encode_query=lambda query: {
        name: getattr(query, name) for name in query.__dataclass_fields__
    },
    encode_config=asdict,
    decode_config=_decode_wo_config,
    validate_query=_validate_query,
    validate_config=_validate,
    default_config=_default,
    knobs=(
        Knob(
            name="backend",
            values=("mxfp8", "a16_tc_gemv"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(name="decode_tile_n", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="wo_a_split_k", values=(1, 2, 4), binding=ParameterBinding.COMPILE),
        Knob(name="wo_b_split_k", values=(1, 2), binding=ParameterBinding.COMPILE),
        Knob(name="wo_a_warps", values=(4, 8), binding=ParameterBinding.COMPILE),
        Knob(name="wo_b_warps", values=(4, 8), binding=ParameterBinding.COMPILE),
        Knob(
            name="wo_a_dsmem",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_dsmem",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_mma_tiler_mn",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_mma_tiler_mn",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_tile_k",
            values=(None, 64, 128),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_tile_k",
            values=(None, 64, 128),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_swap_ab",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_swap_ab",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_evict_first",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_evict_first",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_large_m_unroll",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_preserve_raster",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_preserve_raster",
            values=(None, False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_a_prefill_variant",
            values=(None, *_WO_PREFILL_128X256_VARIANTS),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="wo_b_prefill_variant",
            values=(None, *_WO_PREFILL_128X256_VARIANTS),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="programmatic_serialization",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=20,
    parameters=_parameters,
    materialize=lambda query, device, choice: _decode_wo_config(choice),
    candidate_score_us=_wo_candidate_score_us,
)


__all__ = ["TUNING", "WoProjectionConfig", "WoProjectionQuery"]
