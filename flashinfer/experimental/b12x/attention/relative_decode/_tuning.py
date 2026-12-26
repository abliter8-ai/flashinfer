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
from b12x.preparation._efficiency import capture_autotune_effort

from .._shared._relative_constants import SMEM_LIMIT, default_max_splits

MAX_Q_PER_REQ = 16
MAX_SPLITS = 32
_SPLIT_SCRATCH_BUDGET_BYTES = 256 << 20
_AUDIT_SPLIT_GRID = (2, 3, 4, 6, 8, 12, 16, 24, 32)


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
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"relative_decode config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: RelativeDecodeQuery) -> None:
    if not isinstance(query, RelativeDecodeQuery):
        raise TypeError("relative_decode query must be RelativeDecodeQuery")
    if query.head_dim != 128:
        raise ValueError(f"head_dim must be 128, got {query.head_dim}")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if not 1 <= query.max_q_per_req <= MAX_Q_PER_REQ:
        raise ValueError(f"max_q_per_req must be in [1, {MAX_Q_PER_REQ}]")
    if (
        query.max_batch <= 0
        or query.max_total_q < query.max_batch
        or query.sm_count <= 0
    ):
        raise ValueError("max_batch, max_total_q and sm_count must be positive")
    if query.page_or_window <= 0 or query.page_or_window % 16 != 0:
        raise ValueError("page_or_window must be a positive multiple of 16")
    if query.rel_extent <= 0:
        raise ValueError("rel_extent must be positive")
    if query.is_window:
        if query.window_left < 0 or query.window_left >= query.page_or_window:
            raise ValueError(
                "window_left must be in [0, page_or_window) for windowed layers"
            )
        if (
            query.commit_ring
            and query.window_left + query.max_q_per_req > query.page_or_window
        ):
            raise ValueError(
                "windowed ring commit requires window_left + max_q_per_req <= page_or_window "
                "so new KV writes cannot overwrite historical ring slots read concurrently by split-KV CTAs"
            )
    elif query.window_left != -1:
        raise ValueError("window_left must be -1 for paged full-attention layers")
    row_groups = (query.group_size * query.max_q_per_req + 15) // 16
    if row_groups > 8:
        raise ValueError("query group * max_q_per_req exceeds CTA row capacity")


def _default_config(query: RelativeDecodeQuery, device=None) -> RelativeDecodeConfig:
    max_splits = default_max_splits(
        query.max_batch, query.num_kv_heads, num_sms=query.sm_count, cap=MAX_SPLITS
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
    if config.stage_rows != 16 or query.page_or_window % config.stage_rows != 0:
        raise ValueError("stage_rows must be 16 and divide page_or_window")
    if config.num_stages < 1:
        raise ValueError("num_stages must be >= 1")
    if config.min_tiles_per_split < 1:
        raise ValueError("min_tiles_per_split must be >= 1")
    if not 1 <= config.max_splits <= MAX_SPLITS:
        raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}]")
    if not config.split_kv and config.max_splits != 1:
        raise ValueError("non-split relative_decode requires max_splits == 1")
    row_groups = (query.group_size * query.max_q_per_req + 15) // 16
    if config.num_consumer_warps < row_groups or config.num_consumer_warps > 8:
        raise ValueError("num_consumer_warps cannot cover query rows")
    if (
        _smem_bytes(config.num_stages, config.num_consumer_warps, config.stage_rows)
        + 2048
        > SMEM_LIMIT
    ):
        raise ValueError("config exceeds SM120 shared-memory limit")


def _legal_stage_choices() -> tuple[int, ...]:
    max_stages = 1
    while _smem_bytes(max_stages + 1, 1, 16) + 2048 <= SMEM_LIMIT:
        max_stages += 1
    return tuple(range(2, max_stages + 1))


def _split_kv_max_splits(query: RelativeDecodeQuery, base: RelativeDecodeConfig) -> int:
    split_bytes = query.max_total_q * query.num_q_heads * (query.head_dim + 1) * 4
    mem_cap = (
        MAX_SPLITS
        if split_bytes <= 0
        else min(MAX_SPLITS, max(1, _SPLIT_SCRATCH_BUDGET_BYTES // split_bytes))
    )
    return min(MAX_SPLITS, max(base.max_splits, mem_cap))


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
    decode_config=lambda payload: RelativeDecodeConfig(**dict(payload)),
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
