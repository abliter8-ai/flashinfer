"""Configuration contract for SM120 4D-TMA relative prefill attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort

from .._shared._relative_constants import SMEM_LIMIT

MAX_SPLITS = 32
_CUDA_MAX_GRID_YZ = 65535
_INT32_MAX = (1 << 31) - 1
_STAGE_ROWS = 64
_MAX_STAGED_CAPACITY = (_INT32_MAX // _STAGE_ROWS) * _STAGE_ROWS


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _max_ragged_slots(max_total_q: int, max_batch: int, q_tile_tokens: int) -> int:
    return (max_total_q - 1) // q_tile_tokens + max_batch


def _min_legal_grid_pair(query: RelativePrefillQuery) -> tuple[int, bool]:
    """Return the (q_tile_tokens, grouped) pair that minimizes flattened launch grid."""
    if query.group_size <= 12:
        grouped_q_tile = (
            64 if query.group_size <= 3 else (32 if query.group_size <= 6 else 16)
        )
        grouped_grid = (
            _max_ragged_slots(query.max_total_q, query.max_batch, grouped_q_tile)
            * query.num_kv_heads
        )
        if query.num_q_heads <= _CUDA_MAX_GRID_YZ:
            ungrouped_grid = (
                _max_ragged_slots(query.max_total_q, query.max_batch, 64)
                * query.num_q_heads
            )
            if ungrouped_grid < grouped_grid:
                return (64, False)
        return (grouped_q_tile, True)
    return (64, False)


def _grid_fits_int32(
    query: RelativePrefillQuery,
    *,
    q_tile_tokens: int,
    grouped: bool,
    max_splits: int = 1,
) -> bool:
    head_grid = query.num_kv_heads if grouped else query.num_q_heads
    if head_grid > _CUDA_MAX_GRID_YZ:
        return False
    if query.max_batch * max_splits > _CUDA_MAX_GRID_YZ:
        return False
    max_slots = _max_ragged_slots(query.max_total_q, query.max_batch, q_tile_tokens)
    return max_slots * head_grid * max_splits <= _INT32_MAX


@dataclass(frozen=True, kw_only=True)
class RelativePrefillQuery:
    """Geometry and capacity contract of one paged full or staged-window prefill layer family."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    rel_extent: int
    max_batch: int
    max_total_q: int
    sm_count: int
    window_left: int = -1
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads


@dataclass(frozen=True, kw_only=True)
class RelativePrefillConfig:
    """Kernel knobs: CTA tile shape, head grouping, TMA pipeline, and split-KV budget."""

    q_tile_tokens: int
    grouped: bool
    stage_rows: int
    bn_sub: int
    num_stages: int
    split_kv: bool
    max_splits: int
    min_stages_per_split: int
    q_in_smem: bool = False

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "RelativePrefillConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"relative_prefill config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: RelativePrefillQuery) -> None:
    if type(query) is not RelativePrefillQuery:
        raise TypeError("relative_prefill query must be RelativePrefillQuery")
    _require_int("num_q_heads", query.num_q_heads)
    _require_int("num_kv_heads", query.num_kv_heads)
    _require_int("head_dim", query.head_dim)
    _require_int("page_size", query.page_size)
    _require_int("rel_extent", query.rel_extent)
    _require_int("max_batch", query.max_batch)
    _require_int("max_total_q", query.max_total_q)
    _require_int("sm_count", query.sm_count)
    _require_int("window_left", query.window_left)
    if query.head_dim != 128:
        raise ValueError(f"head_dim must be 128, got {query.head_dim}")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if (
        query.page_size <= 0
        or query.page_size % 64 != 0
        or query.page_size > _INT32_MAX
    ):
        raise ValueError("page_size must be a positive multiple of 64 within int32")
    if query.rel_extent <= 0 or query.rel_extent > _INT32_MAX:
        raise ValueError("rel_extent must be a positive int32")
    if query.window_left < -1:
        raise ValueError("window_left must be -1 (full) or non-negative")
    if query.max_batch <= 0 or query.max_total_q <= 0 or query.sm_count <= 0:
        raise ValueError("max_batch, max_total_q and sm_count must be positive")
    if query.max_total_q > _INT32_MAX:
        raise ValueError(
            f"max_total_q {query.max_total_q} exceeds signed int32 limit {_INT32_MAX}"
        )
    if (
        query.window_left >= 0
        and query.window_left + 1 + query.max_total_q > _MAX_STAGED_CAPACITY
    ):
        raise ValueError(
            "window_left + 1 + max_total_q exceeds aligned signed int32 staged capacity"
        )
    if query.max_batch > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"max_batch {query.max_batch} exceeds CUDA grid.z limit {_CUDA_MAX_GRID_YZ}"
        )
    if query.num_kv_heads > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"num_kv_heads {query.num_kv_heads} exceeds CUDA grid.y limit {_CUDA_MAX_GRID_YZ}"
        )
    if query.num_q_heads > _CUDA_MAX_GRID_YZ and query.group_size > 12:
        raise ValueError(
            f"num_q_heads {query.num_q_heads} exceeds CUDA grid.y limit {_CUDA_MAX_GRID_YZ} "
            f"and group_size {query.group_size} cannot use grouped mode (max 12 compute warps)"
        )
    min_q_tile, min_grouped = _min_legal_grid_pair(query)
    min_head = query.num_kv_heads if min_grouped else query.num_q_heads
    min_slots = _max_ragged_slots(query.max_total_q, query.max_batch, min_q_tile)
    if min_slots * min_head > _INT32_MAX:
        raise ValueError(
            f"minimum legal flattened launch grid ({min_slots * min_head}) "
            f"exceeds signed int32 limit {_INT32_MAX}"
        )
    effort = query.autotune_effort
    if (
        type(effort) is not str and type(effort) is not AutotuneEffort
    ) or effort not in ("off", "default", "audit"):
        raise ValueError(
            f"autotune_effort must be 'off', 'default', or 'audit', got {effort!r}"
        )


def _split_kv_mem_cap(query: RelativePrefillQuery) -> int:
    # Each split stores an FP32 output vector and one FP32 LSE per query head.
    split_bytes = query.max_total_q * query.num_q_heads * (query.head_dim + 1) * 4
    if split_bytes <= 0:
        return MAX_SPLITS
    return min(MAX_SPLITS, max(1, (256 << 20) // split_bytes))


def _split_kv_max_splits(query: RelativePrefillQuery) -> int:
    # Split-KV launches the forward kernel with grid.z = num_reqs * num_splits
    # and the merge kernel with grid.y = num_q_heads; both must stay <= 65535.
    if query.num_q_heads > _CUDA_MAX_GRID_YZ:
        return 1
    grid_z_cap = max(1, _CUDA_MAX_GRID_YZ // max(1, query.max_batch))
    return min(_split_kv_mem_cap(query), grid_z_cap)


def _default_split_count(
    query: RelativePrefillQuery, *, q_tile_tokens: int, grouped: bool
) -> int:
    q_tiles = max(1, (query.max_total_q + q_tile_tokens - 1) // q_tile_tokens)
    head_ctas = query.num_kv_heads if grouped else query.num_q_heads
    single_req_ctas = q_tiles * head_ctas
    if single_req_ctas < query.sm_count:
        splits = min(MAX_SPLITS, max(1, query.sm_count // max(single_req_ctas, 1)))
    elif query.max_total_q >= 2048 and grouped and q_tile_tokens == 64:
        splits = 2
    else:
        splits = 1
    max_slots = _max_ragged_slots(query.max_total_q, query.max_batch, q_tile_tokens)
    grid_split_cap = max(1, _INT32_MAX // max(1, max_slots * head_ctas))
    return min(splits, _split_kv_max_splits(query), grid_split_cap)


def _base_default_config(query: RelativePrefillQuery) -> RelativePrefillConfig:
    group_size = query.group_size
    is_window = query.window_left >= 0
    must_group = query.num_q_heads > _CUDA_MAX_GRID_YZ
    if is_window:
        # Grouped 64-token Q tiles use 4 warps/head, so cap at group_size <= 3 (ncw <= 12).
        if group_size <= 3 and query.max_total_q >= 2048:
            q_tile_tokens = 64
            grouped = True
            q_in_smem = True
        elif group_size <= 4 and query.max_total_q >= 1024:
            q_tile_tokens = 32
            grouped = True
            q_in_smem = False
        elif group_size <= 4 and query.max_total_q >= 512:
            q_tile_tokens = 16
            grouped = True
            q_in_smem = False
        elif must_group:
            q_tile_tokens = 16
            grouped = True
            q_in_smem = False
        else:
            q_tile_tokens = 16
            grouped = False
            q_in_smem = False
        if not _grid_fits_int32(query, q_tile_tokens=q_tile_tokens, grouped=grouped):
            q_tile_tokens, grouped = _min_legal_grid_pair(query)
            q_in_smem = grouped and q_tile_tokens == 64 and group_size <= 3
        return RelativePrefillConfig(
            q_tile_tokens=q_tile_tokens,
            grouped=grouped,
            stage_rows=64,
            bn_sub=64,
            num_stages=3,
            split_kv=False,
            max_splits=1,
            min_stages_per_split=16,
            q_in_smem=q_in_smem,
        )
    if group_size <= 3 and query.max_total_q >= 64:
        q_tile_tokens = 64
        grouped = True
        bn_sub = 64
    elif group_size <= 6 and query.max_total_q >= 32:
        q_tile_tokens = 32
        grouped = True
        bn_sub = 64
    elif must_group:
        q_tile_tokens = 16
        grouped = True
        bn_sub = 64
    else:
        q_tile_tokens = 64 if query.max_total_q >= 64 else 16
        grouped = False
        bn_sub = 64
    if not _grid_fits_int32(query, q_tile_tokens=q_tile_tokens, grouped=grouped):
        q_tile_tokens, grouped = _min_legal_grid_pair(query)
    splits = _default_split_count(query, q_tile_tokens=q_tile_tokens, grouped=grouped)
    split_kv = splits > 1
    return RelativePrefillConfig(
        q_tile_tokens=q_tile_tokens,
        grouped=grouped,
        stage_rows=64,
        bn_sub=bn_sub,
        num_stages=3,
        split_kv=split_kv,
        max_splits=splits if split_kv else 1,
        min_stages_per_split=16 if query.max_total_q >= 2048 else 4,
        q_in_smem=False,
    )


def _ungrouped_q64_config(query: RelativePrefillQuery) -> RelativePrefillConfig:
    return RelativePrefillConfig(
        q_tile_tokens=64,
        grouped=False,
        stage_rows=64,
        bn_sub=64,
        num_stages=3,
        split_kv=False,
        max_splits=1,
        min_stages_per_split=(
            16 if (query.window_left >= 0 or query.max_total_q >= 2048) else 4
        ),
        q_in_smem=False,
    )


def _default_config(
    query: RelativePrefillQuery, device: DeviceIdentity | None = None
) -> RelativePrefillConfig:
    base = _base_default_config(query)
    if (
        getattr(device, "compute_capability", None) != (12, 1)
        or query.sm_count <= 0
        or query.num_q_heads > _CUDA_MAX_GRID_YZ
        or not _grid_fits_int32(query, q_tile_tokens=64, grouped=False)
    ):
        return base
    # On SM121 (GB10, 48 SMs, 99 KiB opt-in SMEM, 273 GB/s LPDDR5X), ungrouped
    # 64-token Q tiles use 4 compute warps per CTA (2 CTAs/SM -> 2 * sm_count
    # CTAs per residency wave) and expose num_q_heads CTAs per Q tile, saturating
    # SMs without split-KV partial DRAM round-trips.
    ungrouped_q64_ctas = ((query.max_total_q + 63) // 64) * query.num_q_heads
    residency_wave_ctas = 2 * query.sm_count
    if query.window_left >= 0:
        if ungrouped_q64_ctas >= query.sm_count and query.max_total_q >= 128:
            return _ungrouped_q64_config(query)
        # Windowed ungrouped 16-token Q tiles also fit 2 CTAs/SM in 99 KiB SMEM.
        # Once ceil(max_total_q / 16) * num_q_heads exceeds one residency wave
        # (> 2 * sm_count) and average per-request Q exceeds one 16-token tile
        # (max_total_q > 16 * max_batch), 16-token tiles spill into extra waves
        # with 4x redundant K/V reads; ungrouped 64-token tiles collapse wave
        # count with identical arithmetic and zero split scratch.
        if (
            base.q_tile_tokens == 16
            and not base.grouped
            and query.max_total_q >= 24
            and query.max_total_q > 16 * query.max_batch
            and ((query.max_total_q + 15) // 16) * query.num_q_heads
            > residency_wave_ctas
        ):
            return _ungrouped_q64_config(query)
        return base
    if ungrouped_q64_ctas < query.sm_count:
        return base
    # Preserve split-KV for short-Q chunked prefills where splits >= 3 are needed
    # to parallelize long cached KV lengths across SMs.
    if (query.max_total_q >= 512 and base.max_splits <= 2) or (
        query.max_total_q >= 256 and base.max_splits == 1
    ):
        return _ungrouped_q64_config(query)
    # Single-request unsplit orphan zone (64 <= max_total_q < 256, grouped base
    # with max_splits == 1): grouped CTAs land in (sm_count // 2, sm_count),
    # leaving SMs idle while sm_count // base_ctas == 1 prevents split-KV.
    # Require base_q_tiles >= 2 so single-tile high-Hkv shapes (e.g. 64h/32kv
    # T=64) keep grouped K/V reuse when ungrouping has no cross-Q-tile reuse.
    if (
        query.max_batch == 1
        and base.max_splits == 1
        and base.grouped
        and query.max_total_q >= 64
        and ungrouped_q64_ctas <= residency_wave_ctas
    ):
        base_q_tiles = (
            query.max_total_q + base.q_tile_tokens - 1
        ) // base.q_tile_tokens
        if base_q_tiles >= 2 and base_q_tiles * query.num_kv_heads < query.sm_count:
            return _ungrouped_q64_config(query)
    return base


def _validate_config(
    query: RelativePrefillQuery, config: RelativePrefillConfig
) -> None:
    if type(config) is not RelativePrefillConfig:
        raise TypeError("relative_prefill config must be RelativePrefillConfig")
    _require_int("q_tile_tokens", config.q_tile_tokens)
    _require_bool("grouped", config.grouped)
    _require_int("stage_rows", config.stage_rows)
    _require_int("bn_sub", config.bn_sub)
    _require_int("num_stages", config.num_stages)
    _require_bool("split_kv", config.split_kv)
    _require_int("max_splits", config.max_splits)
    _require_int("min_stages_per_split", config.min_stages_per_split)
    _require_bool("q_in_smem", config.q_in_smem)
    if config.q_tile_tokens not in (16, 32, 64):
        raise ValueError("q_tile_tokens must be one of (16, 32, 64)")
    if config.stage_rows != 64 or query.page_size % config.stage_rows != 0:
        raise ValueError("stage_rows must be 64 and divide page_size")
    if config.bn_sub != 64:
        raise ValueError("bn_sub must be 64")
    if config.num_stages < 1:
        raise ValueError("num_stages must be >= 1")
    if config.min_stages_per_split < 1 or config.min_stages_per_split > _INT32_MAX:
        raise ValueError("min_stages_per_split must be a positive int32")
    if config.split_kv and query.window_left >= 0:
        raise ValueError("staged-window relative_prefill does not support split_kv")
    if not 1 <= config.max_splits <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}]")
    if not config.split_kv and config.max_splits != 1:
        raise ValueError("non-split relative_prefill requires max_splits == 1")
    if config.split_kv and config.max_splits < 2:
        raise ValueError("split_kv relative_prefill requires max_splits >= 2")
    head_grid = query.num_kv_heads if config.grouped else query.num_q_heads
    if head_grid > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"head grid {head_grid} exceeds CUDA grid.y limit {_CUDA_MAX_GRID_YZ}"
        )
    if config.split_kv and query.num_q_heads > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"split_kv merge head grid {query.num_q_heads} exceeds CUDA grid.y limit {_CUDA_MAX_GRID_YZ}"
        )
    if query.max_batch * config.max_splits > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"max_batch * max_splits ({query.max_batch * config.max_splits}) "
            f"exceeds CUDA grid.z limit {_CUDA_MAX_GRID_YZ}"
        )
    max_slots = _max_ragged_slots(
        query.max_total_q, query.max_batch, config.q_tile_tokens
    )
    if max_slots * head_grid * config.max_splits > _INT32_MAX:
        raise ValueError(
            f"flattened launch grid ({max_slots * head_grid * config.max_splits}) "
            f"exceeds signed int32 limit {_INT32_MAX}"
        )
    warps_per_head = config.q_tile_tokens // 16
    ncw = (query.group_size * warps_per_head) if config.grouped else warps_per_head
    if ncw > 12:
        raise ValueError(f"compute warp count {ncw} exceeds 12")
    smem = 2 * config.num_stages * config.stage_rows * 128 + (
        ncw * 4096 if config.q_in_smem else 0
    )
    if smem + 2048 > SMEM_LIMIT:
        raise ValueError("config exceeds SM120 shared-memory limit")


def _default_min_stages_per_split(query: RelativePrefillQuery) -> int:
    return 16 if (query.window_left >= 0 or query.max_total_q >= 2048) else 4


def _default_split_ladder(
    query: RelativePrefillQuery, *, q_tile_tokens: int, grouped: bool
) -> frozenset[int]:
    split_cap = _split_kv_max_splits(query)
    if split_cap < 2:
        return frozenset()
    base_splits = _default_split_count(
        query, q_tile_tokens=q_tile_tokens, grouped=grouped
    )
    anchor = base_splits if base_splits >= 2 else 2
    return frozenset(
        {
            max(2, anchor // 2),
            min(split_cap, anchor),
            min(split_cap, 2 * anchor),
        }
    )


def _allow_ungrouped_q64_default(query: RelativePrefillQuery) -> bool:
    if query.num_q_heads > _CUDA_MAX_GRID_YZ or query.sm_count <= 0:
        return False
    if query.max_total_q >= 64:
        return True
    # Admit ungrouped 64-token Q tiles under default effort on any architecture
    # when windowed 16-token tiles spill past one 2-CTA/SM residency wave.
    return (
        query.window_left >= 0
        and query.max_total_q >= 24
        and query.max_total_q > 16 * query.max_batch
        and ((query.max_total_q + 15) // 16) * query.num_q_heads > 2 * query.sm_count
    )


def _equivalence_key(
    query: RelativePrefillQuery,
    device: DeviceIdentity | None,
    config: RelativePrefillConfig,
) -> tuple[object, ...]:
    del query, device
    return (
        config.q_tile_tokens,
        config.grouped,
        config.stage_rows,
        config.bn_sub,
        config.num_stages,
        config.q_in_smem,
        config.split_kv,
        config.max_splits if config.split_kv else 1,
        config.min_stages_per_split if config.split_kv else None,
    )


def _tuning_parameters(
    query: RelativePrefillQuery, device: DeviceIdentity | None
) -> ParameterSpace:
    default = _default_config(query, device)
    base = _base_default_config(query)
    split_cap = _split_kv_max_splits(query)
    can_split = query.window_left < 0 and split_cap >= 2
    default_min_stages = _default_min_stages_per_split(query)
    allow_ungrouped_q64 = _allow_ungrouped_q64_default(query)

    default_q_tiles = frozenset(
        {
            default.q_tile_tokens,
            base.q_tile_tokens,
            *((64,) if allow_ungrouped_q64 else ()),
        }
    )
    default_grouped = frozenset(
        {
            default.grouped,
            base.grouped,
            *((False,) if query.num_q_heads <= _CUDA_MAX_GRID_YZ else ()),
            *((True,) if query.group_size <= 6 else ()),
        }
    )
    default_q_in_smem = frozenset({default.q_in_smem, base.q_in_smem, False})
    base_stages = frozenset({default.num_stages, base.num_stages})
    stage_anchors_set = {
        (
            default.q_tile_tokens,
            default.grouped,
            default.q_in_smem,
            default.split_kv,
            default.max_splits,
        ),
        (
            base.q_tile_tokens,
            base.grouped,
            base.q_in_smem,
            base.split_kv,
            base.max_splits,
        ),
    }
    if allow_ungrouped_q64:
        stage_anchors_set.add((64, False, False, False, 1))
    stage_anchors = frozenset(stage_anchors_set)
    split_ladders = (
        {
            (q_tile, grouped): _default_split_ladder(
                query, q_tile_tokens=q_tile, grouped=grouped
            )
            for q_tile in default_q_tiles
            for grouped in default_grouped
        }
        if can_split
        else {}
    )

    def _is_legal(p) -> bool:
        head_grid = query.num_kv_heads if p["grouped"] else query.num_q_heads
        if head_grid > _CUDA_MAX_GRID_YZ:
            return False
        if p["split_kv"]:
            if not can_split:
                return False
            if not 2 <= int(p["max_splits"]) <= split_cap:
                return False
            eff_splits = int(p["max_splits"])
        elif int(p["max_splits"]) != 1:
            return False
        else:
            eff_splits = 1
        max_slots = _max_ragged_slots(
            query.max_total_q, query.max_batch, int(p["q_tile_tokens"])
        )
        if max_slots * head_grid * eff_splits > _INT32_MAX:
            return False
        warps_per_head = int(p["q_tile_tokens"]) // 16
        ncw = (query.group_size * warps_per_head) if p["grouped"] else warps_per_head
        if ncw > 12:
            return False
        smem = 2 * int(p["num_stages"]) * 64 * 128 + (
            ncw * 4096 if p["q_in_smem"] else 0
        )
        return smem + 2048 <= SMEM_LIMIT

    def _default_effort(p) -> bool:
        if p["split_kv"] and p["min_stages_per_split"] != default_min_stages:
            return False
        q_tile = int(p["q_tile_tokens"])
        grouped = bool(p["grouped"])
        q_in_smem = bool(p["q_in_smem"])
        split_kv = bool(p["split_kv"])
        max_splits = int(p["max_splits"])
        # Race every SMEM-legal pipeline depth in (2, 3, 4) on the primary
        # anchors (default, base, and ungrouped Q64) while keeping the rest
        # of the tile/grouping/split neighborhood anchored at base_stages.
        if (q_tile, grouped, q_in_smem, split_kv, max_splits) in stage_anchors:
            return True
        if int(p["num_stages"]) not in base_stages:
            return False
        if (
            q_tile not in default_q_tiles
            or grouped not in default_grouped
            or q_in_smem not in default_q_in_smem
        ):
            return False
        if split_kv:
            return max_splits in split_ladders.get((q_tile, grouped), ())
        return True

    num_stages = tuple(sorted({2, 3, 4, default.num_stages}))
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "q_tile_tokens": (16, 32, 64),
            "grouped": (False, True),
            "num_stages": num_stages,
            "q_in_smem": (False, True),
            "split_kv": (False, True) if can_split else (False,),
            "max_splits": tuple(range(2, split_cap + 1)) if can_split else (2,),
            "min_stages_per_split": (4, 16),
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_default_effort,),
        autotune_effort=query.autotune_effort,
    )


def _materialize_config(
    query: RelativePrefillQuery,
    device: DeviceIdentity | None,
    choice: FrozenMapping,
) -> RelativePrefillConfig:
    del device
    q_tile_tokens = int(choice["q_tile_tokens"])
    grouped = bool(choice["grouped"])
    num_stages = int(choice["num_stages"])
    q_in_smem = bool(choice["q_in_smem"])
    split_kv = bool(choice["split_kv"])
    max_splits = int(choice["max_splits"]) if split_kv else 1
    raw_min_stages = choice["min_stages_per_split"]
    min_stages = (
        int(raw_min_stages)
        if split_kv and raw_min_stages is not None
        else _default_min_stages_per_split(query)
    )
    return RelativePrefillConfig(
        q_tile_tokens=q_tile_tokens,
        grouped=grouped,
        stage_rows=64,
        bn_sub=64,
        num_stages=num_stages,
        split_kv=split_kv,
        max_splits=max_splits,
        min_stages_per_split=min_stages,
        q_in_smem=q_in_smem,
    )


TUNING = TuningContract(
    component_id="attention.relative_prefill",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(RelativePrefillQuery)),
    config_fields=frozenset(f.name for f in fields(RelativePrefillConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: RelativePrefillConfig(**dict(payload)),
    validate_query=lambda query, _device=None: validate_query(query),
    validate_config=lambda query, config, _device=None: _validate_config(query, config),
    default_config=lambda query, device=None: _default_config(query, device),
    knobs=(
        Knob(
            name="q_tile_tokens",
            values=(16, 32, 64),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="grouped",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="num_stages",
            values=(2, 3, 4),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="q_in_smem",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="split_kv",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="max_splits",
            values=None,
            binding=ParameterBinding.RUNTIME,
            when=FrozenMapping({"split_kv": True}),
            otherwise=1,
        ),
        Knob(
            name="min_stages_per_split",
            values=(4, 16),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"split_kv": True}),
            otherwise=None,
        ),
    ),
    candidate_contract_version=3,
    parameters=_tuning_parameters,
    materialize=_materialize_config,
    equivalence_key=_equivalence_key,
)

__all__ = [
    "RelativePrefillConfig",
    "RelativePrefillQuery",
    "TUNING",
    "validate_query",
]
