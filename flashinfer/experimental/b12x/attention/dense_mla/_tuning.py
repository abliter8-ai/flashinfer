"""Configuration contract for dense MLA planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
    powers_of_two,
)
from typing import Mapping

from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

from .planner import (
    Budget,
    _MAX_GRID_YZ,
    _MAX_INT32,
    _require_exact_bool,
    _require_exact_int,
    choose_num_splits,
)

_MAX_Q_ROWS = 65_536
_MAX_CACHE_TOKENS = 1_048_576
_MAX_QUANT_NUMEL = (1 << 31) - 1024
_VALID_AUTOTUNE_EFFORTS = frozenset(e.value for e in AutotuneEffort)


@dataclass(frozen=True, kw_only=True)
class DenseMlaQuery:
    mode: str
    q_dtype: str
    kv_dtype: str
    num_q_heads: int
    qk_head_dim: int
    v_head_dim: int
    page_size: int
    query_rows: int
    max_batch: int
    cache_tokens: int
    physical_record_width: int
    window_size: int | None
    use_cuda_graph: bool
    max_page_table_width: int
    num_cache_pages: int
    abi: FrozenMapping
    causal: bool = True
    partial_dtype: str = "bfloat16"
    max_splits: int | None = None
    max_partial_rows: int | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "q_dtype": self.q_dtype,
            "kv_dtype": self.kv_dtype,
            "num_q_heads": self.num_q_heads,
            "qk_head_dim": self.qk_head_dim,
            "v_head_dim": self.v_head_dim,
            "page_size": self.page_size,
            "query_rows": self.query_rows,
            "max_batch": self.max_batch,
            "cache_tokens": self.cache_tokens,
            "physical_record_width": self.physical_record_width,
            "window_size": self.window_size,
            "causal": self.causal,
            "use_cuda_graph": self.use_cuda_graph,
            "max_page_table_width": self.max_page_table_width,
            "num_cache_pages": self.num_cache_pages,
            "abi": self.abi.to_dict(),
            "partial_dtype": self.partial_dtype,
            "max_splits": self.max_splits,
            "max_partial_rows": self.max_partial_rows,
            "autotune_effort": self.autotune_effort,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DenseMlaQuery":
        if set(payload) != set(cls.__dataclass_fields__):
            raise ValueError("dense MLA queries require complete capacity metadata")
        values = dict(payload)
        values["abi"] = FrozenMapping(values["abi"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class DenseMlaConfig:
    max_splits: int

    def __post_init__(self) -> None:
        ms = _require_exact_int("max_splits", self.max_splits)
        if not 1 <= ms <= _MAX_GRID_YZ:
            raise ValueError(f"dense MLA max_splits must be in [1, {_MAX_GRID_YZ}]")

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "DenseMlaConfig":
        if set(payload) != {"max_splits"}:
            raise ValueError("dense MLA configs require exactly max_splits")
        value = payload["max_splits"]
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("dense MLA max_splits must be an integer")
        return cls(max_splits=value)


def _query_tile(query: DenseMlaQuery) -> int:
    if (
        query.mode == "decode"
        or query.max_batch != 1
        or query.window_size is not None
        or query.qk_head_dim > 576
    ):
        return 1
    if query.kv_dtype == "float8_e4m3fn" and query.query_rows >= 3:
        return 4
    return 2


_SM121_L2_OVERFLOW_BYTES = 16 * 1024 * 1024
_SM121_L2_WAVE_ALIGNED_OVERFLOW_BYTES = 20 * 1024 * 1024
_SM121_L2_SMALL_GRID_OVERFLOW_BYTES = 8 * 1024 * 1024
_SM121_L2_SPLIT_BYTES = 12 * 1024 * 1024
_SM121_L2_VERIFY_UNALIGNED_SPLIT_BYTES = 6 * 1024 * 1024
_SM121_L2_EXTEND_SPLIT_BYTES = 9 * 1024 * 1024
_SM121_L2_SMALL_GRID_SPLIT_BYTES = 3 * 1024 * 1024
_SM121_L2_MEDIUM_GRID_BOOST_CAP = 12
_SM121_L2_TARGET_WAVES = 8
_SM121_L2_EXTEND_BATCH_MAX_Q_PER_REQ = 64
_SM121_L2_SCRATCH_CAP_BYTES = 512 * 1024 * 1024
_SM121_MAX_L2_SPLITS = 24
_SM121_WAVE_ALIGN_MIN_REQ_KV_BYTES = 1 * 1024 * 1024
_SM121_WAVE_ALIGN_DEEP_REQ_KV_BYTES = 2 * 1024 * 1024
_SM121_WAVE_ALIGN_MAX_FACTOR = 6


def _partial_scratch_bytes(query: DenseMlaQuery, num_splits: int) -> int:
    """Return exact aligned partial-output and FP32 partial-LSE scratch bytes."""
    if num_splits <= 1:
        return 0
    partial_elem_bytes = 4 if query.partial_dtype == "float32" else 2
    partial_output_bytes = (
        query.query_rows
        * query.num_q_heads
        * num_splits
        * query.v_head_dim
        * partial_elem_bytes
    )
    partial_lse_bytes = query.query_rows * query.num_q_heads * num_splits * 4
    return align_up(partial_output_bytes, SCRATCH_ALIGN_BYTES) + align_up(
        partial_lse_bytes, SCRATCH_ALIGN_BYTES
    )


def _sm121_wave_align_factor(
    independent_tiles: int,
    sm_count: int,
    req_kv_bytes: int,
) -> int:
    """Return SM wave-alignment split factor when eligible, else 1."""
    wave_align = sm_count // math.gcd(independent_tiles, sm_count)
    if (
        2 <= wave_align <= _SM121_WAVE_ALIGN_MAX_FACTOR
        and req_kv_bytes >= _SM121_WAVE_ALIGN_MIN_REQ_KV_BYTES
    ):
        return wave_align
    return 1


def _sm121_l2_min_splits(
    query: DenseMlaQuery,
    *,
    max_attended_tokens: int,
    device: DeviceIdentity | None,
) -> int:
    """Keep each split-K wave resident in SM121 L2 and wave-aligned on 48 SMs.

    The dense MLA forward grid launches `(query_tiles, head_tiles, splits)`, so
    all query and head tiles of a split iterate over the active KV slice before
    advancing to the next split. On 48-SM SM121 (24 MiB L2):

    - For batched `extend` with at most 64 query rows per request, head tiles
      re-read the union of active requests' KV across waves; targeting <= 9 MiB
      per split when active KV exceeds 16 MiB keeps each split L2-resident.
      For longer `extend` queries (or single-request `extend` with
      `query_tile <= 2`), a single request's KV exceeding 16 MiB overflows L2
      within its own waves and targets <= 12 MiB per split.
    - For `decode` and `verify`, grids whose `independent_tiles` divides or is
      a multiple of `sm_count` align cleanly with SM waves and split above
      20 MiB at <= 12 MiB per split.
    - For unaligned `decode` and `verify` grids:
      - Above 16 MiB active KV (with a merge-cost guard on borderline 16-20 MiB
        shapes), `verify` with `independent_tiles <= 3 * sm_count` targets
        <= 6 MiB per split so two overlapping splits stay within 24 MiB L2,
        while `decode` and larger grids target <= 12 MiB per split (or <= 3 MiB
        below `2 * sm_count`, capped at 12 above `sm_count`) with an
        `8 * sm_count // independent_tiles` wave floor.
      - At or below 16 MiB active KV, single-request `verify` with
        `query_tile >= 4` (FP8 `Q >= 3`) aligns to
        `sm_count // gcd(independent_tiles, sm_count)` once per-request KV
        reaches 1 MiB without forcing deep small-grid split counts, preserving
        full L2-overflow splitting above 16 MiB. Remaining unaligned grids with
        `2 <= wave_align <= 6` and per-request KV >= 1 MiB align to
        `wave_align` (or `2 * wave_align` at per-request KV >= 2 MiB for
        `independent_tiles <= 3 * sm_count`; larger grids require
        `bytes_per_split * wave_align <= active_kv_bytes`), combined with the
        `8 * sm_count // independent_tiles` floor above 8 MiB when
        `independent_tiles < 2 * sm_count`.

    Default partial-output scratch is capped at 512 MiB, and caller budgets and
    cache chunk counts always clamp the returned split count.
    """
    sm_count = getattr(device, "sm_count", 0)
    if (
        getattr(device, "compute_capability", None) != (12, 1)
        or not isinstance(sm_count, int)
        or isinstance(sm_count, bool)
        or sm_count <= 0
    ):
        return 1
    kv_elem_bytes = 1 if query.kv_dtype == "float8_e4m3fn" else 2
    query_tile = _query_tile(query)
    query_tiles = (max(query.query_rows, 1) + query_tile - 1) // query_tile
    head_tiles = max(1, (query.num_q_heads + 7) // 8)
    independent_tiles = query_tiles * head_tiles
    pool_tokens = query.num_cache_pages * query.page_size
    effective_kv_tokens = min(query.max_batch * max_attended_tokens, pool_tokens)
    active_kv_bytes = effective_kv_tokens * query.physical_record_width * kv_elem_bytes
    req_kv_tokens = min(max_attended_tokens, pool_tokens)
    req_kv_bytes = req_kv_tokens * query.physical_record_width * kv_elem_bytes
    partial_elem_bytes = 4 if query.partial_dtype == "float32" else 2
    bytes_per_split = max(
        1,
        query.query_rows
        * query.num_q_heads
        * (query.v_head_dim * partial_elem_bytes + 4),
    )

    if query.mode == "extend":
        batch = max(1, query.max_batch)
        avg_q_per_req = (max(query.query_rows, 1) + batch - 1) // batch
        if (
            query.max_batch >= 2
            and avg_q_per_req <= _SM121_L2_EXTEND_BATCH_MAX_Q_PER_REQ
        ):
            if active_kv_bytes <= _SM121_L2_OVERFLOW_BYTES:
                return 1
            l2_splits = (
                active_kv_bytes + _SM121_L2_EXTEND_SPLIT_BYTES - 1
            ) // _SM121_L2_EXTEND_SPLIT_BYTES
        elif query_tile <= 2 or avg_q_per_req <= _SM121_L2_EXTEND_BATCH_MAX_Q_PER_REQ:
            if req_kv_bytes <= _SM121_L2_OVERFLOW_BYTES:
                return 1
            l2_splits = (
                req_kv_bytes + _SM121_L2_SPLIT_BYTES - 1
            ) // _SM121_L2_SPLIT_BYTES
        else:
            return 1
    else:
        if query.max_batch < 2 and query.mode == "decode":
            return 1
        wave_aligned = (
            independent_tiles % sm_count == 0 or sm_count % independent_tiles == 0
        )
        if wave_aligned:
            if (
                query.max_batch < 2
                or active_kv_bytes <= _SM121_L2_WAVE_ALIGNED_OVERFLOW_BYTES
            ):
                return 1
            l2_splits = (
                active_kv_bytes + _SM121_L2_SPLIT_BYTES - 1
            ) // _SM121_L2_SPLIT_BYTES
        elif active_kv_bytes > _SM121_L2_OVERFLOW_BYTES:
            # Skip borderline 16-20 MiB splits when 2-split partial merge
            # traffic exceeds 75% of the active KV working set.
            if (
                active_kv_bytes <= _SM121_L2_WAVE_ALIGNED_OVERFLOW_BYTES
                and bytes_per_split * 8 > active_kv_bytes * 3
            ):
                return 1
            split_bytes = (
                _SM121_L2_VERIFY_UNALIGNED_SPLIT_BYTES
                if query.mode == "verify" and independent_tiles <= 3 * sm_count
                else _SM121_L2_SPLIT_BYTES
            )
            base_l2_splits = (active_kv_bytes + split_bytes - 1) // split_bytes
            if independent_tiles < sm_count:
                l2_splits = (
                    active_kv_bytes + _SM121_L2_SMALL_GRID_SPLIT_BYTES - 1
                ) // _SM121_L2_SMALL_GRID_SPLIT_BYTES
            elif independent_tiles < 2 * sm_count:
                small_grid_splits = (
                    active_kv_bytes + _SM121_L2_SMALL_GRID_SPLIT_BYTES - 1
                ) // _SM121_L2_SMALL_GRID_SPLIT_BYTES
                l2_splits = max(
                    base_l2_splits,
                    min(small_grid_splits, _SM121_L2_MEDIUM_GRID_BOOST_CAP),
                )
            else:
                l2_splits = base_l2_splits
            wave_floor = (_SM121_L2_TARGET_WAVES * sm_count) // independent_tiles
            l2_splits = max(l2_splits, wave_floor)
        else:
            wave_align = _sm121_wave_align_factor(
                independent_tiles, sm_count, req_kv_bytes
            )
            if query.max_batch < 2 and query_tile >= 4:
                if wave_align <= 1:
                    return 1
                l2_splits = wave_align
            else:
                l2_splits = 1
                if (
                    active_kv_bytes > _SM121_L2_SMALL_GRID_OVERFLOW_BYTES
                    and independent_tiles < 2 * sm_count
                ):
                    l2_splits = (_SM121_L2_TARGET_WAVES * sm_count) // independent_tiles
                if wave_align > 1:
                    if independent_tiles <= 3 * sm_count:
                        align_splits = (
                            2 * wave_align
                            if req_kv_bytes >= _SM121_WAVE_ALIGN_DEEP_REQ_KV_BYTES
                            else wave_align
                        )
                    elif bytes_per_split * wave_align <= active_kv_bytes:
                        align_splits = wave_align
                    else:
                        align_splits = 1
                    l2_splits = max(l2_splits, align_splits)
                if l2_splits <= 1:
                    return 1

    scratch_limited = max(1, _SM121_L2_SCRATCH_CAP_BYTES // bytes_per_split)
    while (
        scratch_limited > 1
        and _partial_scratch_bytes(query, scratch_limited) > _SM121_L2_SCRATCH_CAP_BYTES
    ):
        scratch_limited -= 1
    max_attended_chunks = max(1, (max_attended_tokens + 63) // 64)
    return max(
        1,
        min(
            l2_splits,
            _SM121_MAX_L2_SPLITS,
            scratch_limited,
            max_attended_chunks,
            _split_capacity(query),
        ),
    )


def _default_config(
    query: DenseMlaQuery,
    device: DeviceIdentity | None,
) -> DenseMlaConfig:
    max_attended_tokens = query.cache_tokens
    if query.window_size is not None:
        max_attended_tokens = min(
            query.cache_tokens,
            query.window_size
            + query.page_size
            - 1
            + (0 if query.causal else query.query_rows),
        )
    splits = choose_num_splits(
        max_cache_tokens=max_attended_tokens,
        max_total_q=query.query_rows,
        num_q_heads=query.num_q_heads,
        query_tile=_query_tile(query),
        sm_count=1 if device is None else device.sm_count,
        budget=Budget(
            max_splits=query.max_splits, max_partial_rows=query.max_partial_rows
        ),
    )
    splits = max(
        splits,
        _sm121_l2_min_splits(
            query,
            max_attended_tokens=max_attended_tokens,
            device=device,
        ),
    )
    return DenseMlaConfig(max_splits=splits)


def _validate_query(query: DenseMlaQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, DenseMlaQuery):
        raise TypeError("query must be DenseMlaQuery")
    if query.mode not in ("decode", "extend", "verify"):
        raise ValueError(f"unsupported dense MLA mode {query.mode!r}")
    if query.kv_dtype not in ("bfloat16", "float8_e4m3fn"):
        raise TypeError("dense MLA KV must be bfloat16 or float8_e4m3fn")
    if query.q_dtype not in ("bfloat16", "float8_e4m3fn"):
        raise TypeError("dense MLA query must be bfloat16 or float8_e4m3fn")
    if query.q_dtype != query.kv_dtype and not (
        query.q_dtype == "bfloat16" and query.kv_dtype == "float8_e4m3fn"
    ):
        raise TypeError(
            "dense MLA supports matching query/cache dtypes or a bfloat16 "
            "query with a float8_e4m3fn cache"
        )
    if query.partial_dtype not in ("bfloat16", "float32"):
        raise TypeError("dense MLA partial_dtype must be bfloat16 or float32")
    num_q_heads = _require_exact_int("num_q_heads", query.num_q_heads)
    qk_head_dim = _require_exact_int("qk_head_dim", query.qk_head_dim)
    v_head_dim = _require_exact_int("v_head_dim", query.v_head_dim)
    page_size = _require_exact_int("page_size", query.page_size)
    query_rows = _require_exact_int("query_rows", query.query_rows)
    max_batch = _require_exact_int("max_batch", query.max_batch)
    cache_tokens = _require_exact_int("cache_tokens", query.cache_tokens)
    physical_record_width = _require_exact_int(
        "physical_record_width", query.physical_record_width
    )
    max_page_table_width = _require_exact_int(
        "max_page_table_width", query.max_page_table_width
    )
    num_cache_pages = _require_exact_int("num_cache_pages", query.num_cache_pages)
    _require_exact_bool("causal", query.causal)
    _require_exact_bool("use_cuda_graph", query.use_cuda_graph)
    if query.window_size is not None:
        w = _require_exact_int("window_size", query.window_size)
        if w <= 0 or w > _MAX_INT32:
            raise ValueError(f"window_size must be in [1, {_MAX_INT32}] or None")
    effort = query.autotune_effort
    effort_val = effort.value if isinstance(effort, AutotuneEffort) else effort
    if not isinstance(effort_val, str) or effort_val not in _VALID_AUTOTUNE_EFFORTS:
        raise ValueError(
            f"autotune_effort must be one of {sorted(_VALID_AUTOTUNE_EFFORTS)}, "
            f"got {effort!r}"
        )
    if (qk_head_dim, v_head_dim) not in ((576, 512), (1088, 1024)):
        raise ValueError(
            "dense MLA supports logical (QK, V) widths (576, 512) and (1088, 1024)"
        )
    if qk_head_dim == 1088 and query.kv_dtype == "bfloat16":
        raise ValueError(
            "dense MLA BF16 with (1088, 1024) geometry exceeds SM120 shared memory"
        )
    if physical_record_width < qk_head_dim or physical_record_width > _MAX_INT32:
        raise ValueError("physical_record_width must cover the logical key record")
    if not 1 <= num_q_heads <= _MAX_GRID_YZ:
        raise ValueError(f"num_q_heads must be in [1, {_MAX_GRID_YZ}]")
    if page_size <= 0 or page_size > _MAX_INT32 or (page_size != 1 and page_size % 16):
        raise ValueError("page_size must be 1 or a positive multiple of 16")
    if not 1 <= query_rows <= _MAX_Q_ROWS:
        raise ValueError(f"query_rows must be in [1, {_MAX_Q_ROWS}]")
    if not 1 <= max_batch <= query_rows:
        raise ValueError(f"max_batch must be in [1, {query_rows}]")
    if not 1 <= cache_tokens <= _MAX_CACHE_TOKENS:
        raise ValueError(f"cache_tokens must be in [1, {_MAX_CACHE_TOKENS}]")
    min_width = (cache_tokens + page_size - 1) // page_size
    if max_page_table_width < min_width or max_page_table_width > _MAX_INT32:
        raise ValueError(f"max_page_table_width must be in [{min_width}, {_MAX_INT32}]")
    if num_cache_pages <= 0 or num_cache_pages > _MAX_INT32:
        raise ValueError(f"num_cache_pages must be in [1, {_MAX_INT32}]")
    if (
        query.q_dtype != query.kv_dtype
        and query_rows * num_q_heads * qk_head_dim > _MAX_QUANT_NUMEL
    ):
        raise ValueError(
            "mixed BF16/E4M3 dense MLA query tensor exceeds Int32 quantizer capacity"
        )
    Budget(max_splits=query.max_splits, max_partial_rows=query.max_partial_rows)


def _split_capacity(query: DenseMlaQuery) -> int:
    capacity = min(_MAX_GRID_YZ, max(1, (query.cache_tokens + 63) // 64))
    if query.max_splits is not None:
        capacity = min(capacity, int(query.max_splits))
    if query.max_partial_rows is not None:
        # One split writes the final output directly, without partial rows.
        capacity = min(
            capacity, max(1, int(query.max_partial_rows) // max(1, query.query_rows))
        )
    return capacity


def _validate_config(
    query: DenseMlaQuery,
    config: DenseMlaConfig,
    _device: DeviceIdentity | None,
) -> None:
    _validate_query(query, _device)
    if not isinstance(config, DenseMlaConfig):
        raise TypeError("config must be DenseMlaConfig")
    max_splits = _require_exact_int("max_splits", config.max_splits)
    if max_splits <= 0:
        raise ValueError("dense MLA max_splits must be positive")
    if max_splits > _MAX_GRID_YZ:
        raise ValueError(f"dense MLA max_splits must be <= {_MAX_GRID_YZ}")
    max_chunks = max(1, (query.cache_tokens + 63) // 64)
    if max_splits > max_chunks:
        raise ValueError("dense MLA max_splits cannot exceed the cache chunk count")
    if max_splits > _split_capacity(query):
        raise ValueError("dense MLA max_splits exceeds the caller scratch budget")


def _tuning_parameters(query: DenseMlaQuery, device: DeviceIdentity | None):
    capacity = _split_capacity(query)
    splits = set(powers_of_two(capacity))
    divisor = 1
    while divisor <= capacity:
        quotient = (capacity + divisor - 1) // divisor
        splits.add(quotient)
        if quotient == 1:
            break
        divisor = (capacity - 1) // (quotient - 1) + 1
    splits.add(_default_config(query, device).max_splits)
    return ParameterSpace.create(
        TUNING.knobs,
        values={"max_splits": range(1, capacity + 1)},
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(lambda p: p["max_splits"] in splits,),
    )


TUNING = TuningContract(
    component_id="attention.mla",
    query_schema_version=24,
    config_schema_version=23,
    query_fields=frozenset(
        {
            "mode",
            "q_dtype",
            "kv_dtype",
            "num_q_heads",
            "qk_head_dim",
            "v_head_dim",
            "page_size",
            "query_rows",
            "max_batch",
            "cache_tokens",
            "physical_record_width",
            "window_size",
            "causal",
            "use_cuda_graph",
            "max_page_table_width",
            "num_cache_pages",
            "abi",
            "partial_dtype",
            "max_splits",
            "max_partial_rows",
            "autotune_effort",
        }
    ),
    config_fields=frozenset({"max_splits"}),
    encode_query=DenseMlaQuery.to_dict,
    encode_config=asdict,
    decode_config=DenseMlaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(Knob(name="max_splits", values=None, binding=ParameterBinding.COMPILE),),
    candidate_contract_version=5,
    parameters=_tuning_parameters,
)


__all__ = ["DenseMlaConfig", "DenseMlaQuery", "TUNING"]
