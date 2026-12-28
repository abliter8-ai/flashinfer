"""Configuration contract for SM120 TMA relative decode/verify attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort

from .._shared._relative_constants import SMEM_LIMIT, default_max_splits

MAX_Q_PER_REQ = 16
MAX_SPLITS = 32
_MAX_INT32 = (1 << 31) - 1
_MAX_GRID_YZ = 65535
_MAX_MIN_TILES_PER_SPLIT = 1 << 20
_SPLIT_SCRATCH_BUDGET_BYTES = 256 << 20
_AUDIT_SPLIT_GRID = (2, 3, 4, 6, 8, 12, 16, 24, 32)
_VALID_AUTOTUNE_EFFORTS = frozenset(e.value for e in AutotuneEffort)


def _require_exact_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _require_exact_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True, kw_only=True)
class RelativeDecodeQuery:
    """Geometry and cache-mode contract of one relative attention layer family."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    is_window: bool
    commit_ring: bool
    page_or_window: int
    window_left: int
    rel_extent: int
    max_batch: int
    max_q_per_req: int
    max_total_q: int
    sm_count: int
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads


@dataclass(frozen=True, kw_only=True)
class RelativeDecodeConfig:
    """Kernel knobs: split-KV budget and CTA organization."""

    split_kv: bool
    max_splits: int
    stage_rows: int
    num_stages: int
    num_consumer_warps: int
    min_tiles_per_split: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "RelativeDecodeConfig":
        if not isinstance(payload, (FrozenMapping, dict)):
            raise TypeError(
                f"relative_decode config payload must be a mapping, got {type(payload).__name__}"
            )
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"relative_decode config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(
            split_kv=_require_exact_bool("split_kv", payload["split_kv"]),
            max_splits=_require_exact_int("max_splits", payload["max_splits"]),
            stage_rows=_require_exact_int("stage_rows", payload["stage_rows"]),
            num_stages=_require_exact_int("num_stages", payload["num_stages"]),
            num_consumer_warps=_require_exact_int(
                "num_consumer_warps", payload["num_consumer_warps"]
            ),
            min_tiles_per_split=_require_exact_int(
                "min_tiles_per_split", payload["min_tiles_per_split"]
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: RelativeDecodeQuery) -> None:
    if not isinstance(query, RelativeDecodeQuery):
        raise TypeError("relative_decode query must be RelativeDecodeQuery")
    num_q_heads = _require_exact_int("num_q_heads", query.num_q_heads)
    num_kv_heads = _require_exact_int("num_kv_heads", query.num_kv_heads)
    head_dim = _require_exact_int("head_dim", query.head_dim)
    is_window = _require_exact_bool("is_window", query.is_window)
    commit_ring = _require_exact_bool("commit_ring", query.commit_ring)
    page_or_window = _require_exact_int("page_or_window", query.page_or_window)
    window_left = _require_exact_int("window_left", query.window_left)
    rel_extent = _require_exact_int("rel_extent", query.rel_extent)
    max_batch = _require_exact_int("max_batch", query.max_batch)
    max_q_per_req = _require_exact_int("max_q_per_req", query.max_q_per_req)
    max_total_q = _require_exact_int("max_total_q", query.max_total_q)
    sm_count = _require_exact_int("sm_count", query.sm_count)

    effort = query.autotune_effort
    effort_val = effort.value if isinstance(effort, AutotuneEffort) else effort
    if not isinstance(effort_val, str) or effort_val not in _VALID_AUTOTUNE_EFFORTS:
        raise ValueError(
            f"autotune_effort must be one of {sorted(_VALID_AUTOTUNE_EFFORTS)}, "
            f"got {effort!r}"
        )

    if head_dim != 128:
        raise ValueError(f"head_dim must be 128, got {head_dim}")
    if num_kv_heads <= 0 or num_q_heads <= 0 or num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if num_kv_heads > _MAX_GRID_YZ or num_q_heads > _MAX_GRID_YZ:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) and num_kv_heads ({num_kv_heads}) "
            f"must be <= {_MAX_GRID_YZ}"
        )
    if not 1 <= max_q_per_req <= MAX_Q_PER_REQ:
        raise ValueError(f"max_q_per_req must be in [1, {MAX_Q_PER_REQ}]")
    if max_batch <= 0 or max_total_q < max_batch or sm_count <= 0:
        raise ValueError("max_batch, max_total_q and sm_count must be positive")
    if max_batch > _MAX_INT32 - 1 or max_total_q > _MAX_INT32:
        raise ValueError(
            f"max_batch ({max_batch}) and max_total_q ({max_total_q}) must fit int32 ABI"
        )
    if page_or_window <= 0 or page_or_window % 16 != 0 or page_or_window > _MAX_INT32:
        raise ValueError(
            f"page_or_window must be a positive multiple of 16 and <= {_MAX_INT32}"
        )
    if rel_extent <= 0 or rel_extent > _MAX_INT32:
        raise ValueError(f"rel_extent must be in [1, {_MAX_INT32}]")
    if is_window:
        if window_left < 0 or window_left >= page_or_window:
            raise ValueError(
                "window_left must be in [0, page_or_window) for windowed layers"
            )
        if commit_ring and window_left + max_q_per_req > page_or_window:
            raise ValueError(
                "windowed ring commit requires window_left + max_q_per_req <= page_or_window "
                "so new KV writes cannot overwrite historical ring slots read concurrently by split-KV CTAs"
            )
    elif window_left != -1:
        raise ValueError("window_left must be -1 for paged full-attention layers")
    group_size = num_q_heads // num_kv_heads
    row_groups = (group_size * max_q_per_req + 15) // 16
    if row_groups > 8:
        raise ValueError("query group * max_q_per_req exceeds CTA row capacity")


def _default_config(query: RelativeDecodeQuery, device=None) -> RelativeDecodeConfig:
    max_splits = min(
        default_max_splits(
            query.max_batch, query.num_kv_heads, num_sms=query.sm_count, cap=MAX_SPLITS
        ),
        _split_kv_budget_cap(query),
    )
    split_kv = max_splits > 1
    row_groups = max(1, (query.group_size * query.max_q_per_req + 15) // 16)
    is_sm121 = device is not None and device.compute_capability == (12, 1)
    if query.is_window:
        # On SM121 (48 SMs, 24 MiB L2), splitting windowed ring key tiles across two
        # consumer warps improves TMA/MMA overlap and reduces decode/verify latency across
        # single-row-group shapes (group_size * max_q_per_req <= 16) without extra scratch.
        ncw = max(2, row_groups) if is_sm121 else row_groups
        num_stages = 4
    else:
        ncw = max(2, row_groups) if row_groups <= 1 else max(4, row_groups)
        num_stages = 4 if ncw <= 2 else 6
    return RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=max_splits if split_kv else 1,
        stage_rows=16,
        num_stages=num_stages,
        num_consumer_warps=ncw,
        min_tiles_per_split=2,
    )


def _smem_bytes(num_stages: int, num_consumer_warps: int, stage_rows: int = 16) -> int:
    kv_bytes = 2 * num_stages * stage_rows * 128
    comb_bytes = (
        0
        if num_consumer_warps == 1
        else (num_consumer_warps * (8 * 8 * 32 + 4 * 32) * 4)
    )
    return max(kv_bytes, comb_bytes, 4096)


def _validate_config(query: RelativeDecodeQuery, config: RelativeDecodeConfig) -> None:
    validate_query(query)
    if not isinstance(config, RelativeDecodeConfig):
        raise TypeError("relative_decode config must be RelativeDecodeConfig")
    split_kv = _require_exact_bool("split_kv", config.split_kv)
    max_splits = _require_exact_int("max_splits", config.max_splits)
    stage_rows = _require_exact_int("stage_rows", config.stage_rows)
    num_stages = _require_exact_int("num_stages", config.num_stages)
    num_consumer_warps = _require_exact_int(
        "num_consumer_warps", config.num_consumer_warps
    )
    min_tiles_per_split = _require_exact_int(
        "min_tiles_per_split", config.min_tiles_per_split
    )
    if stage_rows != 16 or query.page_or_window % stage_rows != 0:
        raise ValueError("stage_rows must be 16 and divide page_or_window")
    if num_stages < 1:
        raise ValueError("num_stages must be >= 1")
    if not 1 <= min_tiles_per_split <= _MAX_MIN_TILES_PER_SPLIT:
        raise ValueError(
            f"min_tiles_per_split must be in [1, {_MAX_MIN_TILES_PER_SPLIT}], "
            f"got {min_tiles_per_split}"
        )
    if not 1 <= max_splits <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}]")
    if split_kv and max_splits < 2:
        raise ValueError("split relative_decode requires max_splits >= 2")
    if not split_kv and max_splits != 1:
        raise ValueError("non-split relative_decode requires max_splits == 1")
    row_groups = (query.group_size * query.max_q_per_req + 15) // 16
    if num_consumer_warps < row_groups or num_consumer_warps > 8:
        raise ValueError("num_consumer_warps cannot cover query rows")
    if _smem_bytes(num_stages, num_consumer_warps, stage_rows) + 2048 > SMEM_LIMIT:
        raise ValueError("config exceeds SM120 shared-memory limit")


def _legal_stage_choices() -> tuple[int, ...]:
    max_stages = 1
    while _smem_bytes(max_stages + 1, 1, 16) + 2048 <= SMEM_LIMIT:
        max_stages += 1
    return tuple(range(2, max_stages + 1))


def _round_up_256(nbytes: int) -> int:
    return (nbytes + 255) // 256 * 256


def _split_kv_budget_cap(query: RelativeDecodeQuery) -> int:
    # Account for per-buffer 256-byte rounding across o_part and lse_part.
    o_per_split = query.max_total_q * query.num_q_heads * query.head_dim * 4
    lse_per_split = query.max_total_q * query.num_q_heads * 4
    if o_per_split <= 0 and lse_per_split <= 0:
        return MAX_SPLITS
    mem_cap = min(
        MAX_SPLITS,
        max(1, _SPLIT_SCRATCH_BUDGET_BYTES // (o_per_split + lse_per_split)),
    )
    while (
        mem_cap > 1
        and _round_up_256(o_per_split * mem_cap)
        + _round_up_256(lse_per_split * mem_cap)
        > _SPLIT_SCRATCH_BUDGET_BYTES
    ):
        mem_cap -= 1
    return mem_cap


def _split_kv_max_splits(query: RelativeDecodeQuery, base: RelativeDecodeConfig) -> int:
    return min(MAX_SPLITS, max(base.max_splits, _split_kv_budget_cap(query)))


def _default_split_ladder(
    query: RelativeDecodeQuery,
    base: RelativeDecodeConfig,
    split_cap: int,
) -> frozenset[int]:
    if split_cap < 2:
        return frozenset()
    ctas = max(query.max_batch * query.num_kv_heads, 1)
    if base.max_splits >= 2:
        rungs = {
            max(2, base.max_splits // 2),
            min(split_cap, base.max_splits),
            min(split_cap, max(2, (query.sm_count + ctas - 1) // ctas)),
            min(split_cap, 2 * base.max_splits),
        }
    elif ctas < query.sm_count:
        rungs = {
            min(split_cap, 2),
            min(split_cap, max(2, (2 * query.sm_count) // ctas)),
        }
    else:
        rungs = {min(split_cap, 2)}
    return frozenset(s for s in rungs if 2 <= s <= split_cap)


def _audit_split_values(
    base: RelativeDecodeConfig,
    default_splits: frozenset[int],
    split_cap: int,
) -> tuple[int, ...]:
    """Structured split-KV rungs keeping audit Cartesian size <= 20,000."""
    if split_cap < 2:
        return (2,)
    splits: set[int] = {s for s in _AUDIT_SPLIT_GRID if 2 <= s <= split_cap}
    splits.add(split_cap)
    splits.update(s for s in default_splits if 2 <= s <= split_cap)
    if base.split_kv and 2 <= base.max_splits <= split_cap:
        splits.add(base.max_splits)
    return tuple(sorted(splits))


def _equivalence_key(
    query: RelativeDecodeQuery,
    device,
    config: RelativeDecodeConfig,
) -> tuple[object, ...]:
    del query, device
    return (
        config.num_consumer_warps,
        config.stage_rows,
        config.num_stages,
        config.split_kv,
        config.max_splits if config.split_kv else 1,
        config.min_tiles_per_split if config.split_kv else None,
    )


def _parameters(query: RelativeDecodeQuery, device=None) -> ParameterSpace:
    base = _default_config(query, device)
    row_groups = max(1, (query.group_size * query.max_q_per_req + 15) // 16)
    legal_warps = tuple(range(row_groups, 9))
    default_warps = frozenset(
        (
            base.num_consumer_warps,
            row_groups,
            max(2, row_groups),
            max(4, row_groups),
        )
    )
    legal_stages = _legal_stage_choices()
    default_stages = frozenset((base.num_stages, 4, 6))
    split_cap = _split_kv_max_splits(query, base)
    can_split = split_cap >= 2
    default_splits = _default_split_ladder(query, base, split_cap)

    def _is_legal(p) -> bool:
        ncw = int(p["num_consumer_warps"])
        stages = int(p["num_stages"])
        if _smem_bytes(stages, ncw, 16) + 2048 > SMEM_LIMIT:
            return False
        if p["split_kv"]:
            return can_split and 2 <= int(p["max_splits"]) <= split_cap
        return int(p["max_splits"]) == 1

    def _default_effort(p) -> bool:
        if p["split_kv"] and p["min_tiles_per_split"] != base.min_tiles_per_split:
            return False
        ncw = int(p["num_consumer_warps"])
        stages = int(p["num_stages"])
        split_kv = bool(p["split_kv"])
        max_splits = int(p["max_splits"])
        # Jointly race consumer warps with unsplit and the runtime-bound SM-relative
        # split ladder (including base // 2 and ceil-wave rungs) at base.num_stages,
        # plus 1D num_stages perturbations on the base anchor.
        vary_warp_and_split = (
            stages == base.num_stages
            and ncw in default_warps
            and (not split_kv or max_splits in default_splits)
        )
        vary_stages = (
            ncw == base.num_consumer_warps
            and split_kv == base.split_kv
            and max_splits == base.max_splits
            and stages in default_stages
        )
        return vary_warp_and_split or vary_stages

    audit_splits = _audit_split_values(base, default_splits, split_cap)
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "num_consumer_warps": legal_warps,
            "num_stages": legal_stages,
            "split_kv": (False, True) if can_split else (False,),
            "max_splits": audit_splits,
            "min_tiles_per_split": (1, 2),
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_default_effort,),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query: RelativeDecodeQuery, _device, choice) -> RelativeDecodeConfig:
    del query
    split_kv = bool(choice["split_kv"])
    max_splits = int(choice["max_splits"]) if split_kv else 1
    raw_min_tiles = choice["min_tiles_per_split"]
    min_tiles = int(raw_min_tiles) if split_kv and raw_min_tiles is not None else 2
    return RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=max_splits,
        stage_rows=16,
        num_stages=int(choice["num_stages"]),
        num_consumer_warps=int(choice["num_consumer_warps"]),
        min_tiles_per_split=min_tiles,
    )


TUNING = TuningContract(
    component_id="attention.relative_decode",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(RelativeDecodeQuery)),
    config_fields=frozenset(f.name for f in fields(RelativeDecodeConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: RelativeDecodeConfig.from_config(
        FrozenMapping(payload)
    ),
    validate_query=lambda query, _device=None: validate_query(query),
    validate_config=lambda query, config, _device=None: _validate_config(query, config),
    default_config=lambda query, device=None: _default_config(query, device),
    knobs=(
        Knob(name="num_consumer_warps", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="num_stages", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="split_kv", values=(False, True), binding=ParameterBinding.COMPILE),
        Knob(
            name="max_splits",
            values=None,
            binding=ParameterBinding.RUNTIME,
            when=FrozenMapping({"split_kv": True}),
            otherwise=1,
        ),
        Knob(
            name="min_tiles_per_split",
            values=(1, 2),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"split_kv": True}),
            otherwise=None,
        ),
    ),
    candidate_contract_version=3,
    parameters=_parameters,
    materialize=_materialize,
    equivalence_key=_equivalence_key,
)

__all__ = [
    "RelativeDecodeConfig",
    "RelativeDecodeQuery",
    "TUNING",
    "validate_query",
]
