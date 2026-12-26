"""Configuration contract for paged decode/verify attention."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    capture_autotune_effort,
)

from .._shared.nvfp4 import is_nvfp4_kv_format, kv_stage_sizes
from .._shared.nvfp4_geometry import validate_decode_dims, vo_tile_width
from ._kernel import (
    MSA_BLOCK_TOKENS,
    MSA_DECODE_MAX_Q,
    MSA_SMEM_BYTES,
    MSA_TOPK,
    SMEM_LIMIT,
    TREE_MASK_BITS,
    default_max_splits,
)

KV_DTYPES = ("bfloat16", "float8_e4m3fn", "nvfp4_4o6k", "nvfp4_4o6kv")
PAGE_SIZES = (64, 128)
MAX_Q_PER_REQ = 16
MAX_SPLITS = 128
DESCALE_LAYOUTS = ("tensor", "request", "head")
SINK_LAYOUTS = ("head", "row")
_SPLIT_SCRATCH_BUDGET_BYTES = 256 << 20
_AUDIT_SPLIT_GRID = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def _consumer_warps(query):
    if query.head_dim_vo >= 256:
        return 4
    if is_nvfp4_kv_format(query.kv_dtype):
        # NVFP4 decode/verify uses ~238 regs/thread; 8 consumer warps (288 threads)
        # exceeds the 65536-reg SM12x CTA budget (227 regs/thread) and collapses in
        # ptxas to 40 regs with ~1.5 KiB/thread local-memory spills (7-18x slower).
        # Prefer 4 consumer warps (160 threads, 0 spills) whenever the finest valid
        # head split fits <= 64 packed query rows per CTA.
        min_rows = (
            query.group_size // _head_split_choices(query)[-1]
        ) * query.max_q_per_req
        return 4 if min_rows <= 64 else 8
    return 8


@dataclass(frozen=True, kw_only=True)
class PagedDecodeQuery:
    """Geometry and masking contract of one layer family."""

    kv_dtype: str
    num_q_heads: int
    num_kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    max_batch: int
    max_q_per_req: int
    window_left: int
    causal: bool
    has_sinks: bool
    descale_layout: str
    sm_count: int
    caller_owned_placeholders: bool = False
    has_relative_bias: bool = False
    sink_layout: str = "head"
    tail_pages_per_request: int = 0
    msa_block_sparse: bool = False
    has_tree_mask: bool = False
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_total_q(self) -> int:
        return self.max_batch * self.max_q_per_req


@dataclass(frozen=True, kw_only=True)
class PagedDecodeConfig:
    """Kernel knobs: split-KV partition and CTA organization."""

    split_kv: bool
    max_splits: int
    head_splits: int
    stage_rows: int
    num_stages: int
    min_tiles_per_split: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "PagedDecodeConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"paged_decode config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: PagedDecodeQuery) -> None:
    if not isinstance(query, PagedDecodeQuery):
        raise TypeError("paged_decode query must be PagedDecodeQuery")
    if query.kv_dtype not in KV_DTYPES:
        raise ValueError(f"KV dtype must be one of {KV_DTYPES}, got {query.kv_dtype!r}")
    packed = is_nvfp4_kv_format(query.kv_dtype)
    validate_decode_dims(query.head_dim_qk, query.head_dim_vo, packed)
    if query.page_size not in PAGE_SIZES:
        raise ValueError(f"page size must be one of {PAGE_SIZES}")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads
    ):
        raise ValueError("query heads must be a positive multiple of KV heads")
    if not 1 <= query.max_q_per_req <= MAX_Q_PER_REQ:
        raise ValueError(f"max_q_per_req must be in [1, {MAX_Q_PER_REQ}]")
    if query.max_batch <= 0 or query.sm_count <= 0:
        raise ValueError("max_batch and sm_count must be positive")
    if (
        type(query.tail_pages_per_request) is not int
        or query.tail_pages_per_request < 0
    ):
        raise ValueError("tail_pages_per_request must be a nonnegative integer")
    if (
        query.tail_pages_per_request
        and query.tail_pages_per_request * query.page_size
        < query.page_size - 1 + query.max_q_per_req
    ):
        raise ValueError(
            "private tail pages must cover a partial page and every query row"
        )
    if query.window_left < -1:
        raise ValueError("window_left must be -1 (none) or nonnegative")
    if query.sink_layout not in SINK_LAYOUTS:
        raise ValueError(f"sink_layout must be one of {SINK_LAYOUTS}")
    if query.sink_layout == "row" and not query.has_sinks:
        raise ValueError("a per-row sink layout requires has_sinks")
    if query.descale_layout not in DESCALE_LAYOUTS:
        raise ValueError(f"descale_layout must be one of {DESCALE_LAYOUTS}")
    if packed:
        if not query.causal:
            raise ValueError("NVFP4 decode currently supports causal=True only")
        if query.descale_layout != "tensor":
            raise ValueError(
                "NVFP4 decode uses block-16 scales, not FP8 descale_layout"
            )
    if query.has_tree_mask:
        if not query.causal:
            raise ValueError("has_tree_mask requires causal=True")
        if query.max_q_per_req > TREE_MASK_BITS:
            raise ValueError(
                f"has_tree_mask requires max_q_per_req <= {TREE_MASK_BITS}"
            )
    if query.msa_block_sparse:
        if query.has_tree_mask:
            raise ValueError("msa_block_sparse does not support tree_mask")
        if query.kv_dtype != "nvfp4_4o6k":
            raise ValueError(
                "paged_decode msa_block_sparse currently supports kv_dtype='nvfp4_4o6k' only"
            )
        if (query.head_dim_qk, query.head_dim_vo) != (128, 128):
            raise ValueError("msa_block_sparse requires head_dim=(128, 128)")
        if query.page_size != MSA_BLOCK_TOKENS:
            raise ValueError(f"msa_block_sparse requires page_size={MSA_BLOCK_TOKENS}")
        if query.window_left != -1:
            raise ValueError("msa_block_sparse does not support window_left >= 0")
        if query.has_sinks:
            raise ValueError("msa_block_sparse does not support attention sinks")
        if query.has_relative_bias:
            raise ValueError(
                "msa_block_sparse does not support relative attention bias"
            )
        if query.tail_pages_per_request != 0:
            raise ValueError("msa_block_sparse does not support private tail pages")
        if query.max_q_per_req > MSA_DECODE_MAX_Q:
            raise ValueError(
                f"msa_block_sparse requires max_q_per_req <= {MSA_DECODE_MAX_Q}, got {query.max_q_per_req}"
            )
    if not any(_rows_fit(query, hs) for hs in _head_split_choices(query)):
        raise ValueError("no head split fits the query rows into one CTA")


def _head_split_choices(query: PagedDecodeQuery) -> tuple[int, ...]:
    return tuple(hs for hs in (1, 2, 4, 8, 16) if query.group_size % hs == 0)


def _rows_fit(query: PagedDecodeQuery, head_splits: int) -> bool:
    rows = (query.group_size // head_splits) * query.max_q_per_req
    return (rows + 15) // 16 <= _consumer_warps(query)


def _stage_bytes(query: PagedDecodeQuery, stage_rows: int, num_stages: int) -> int:
    """Shared payload: the K/V stage ring, reused afterwards by the combine."""
    vo = vo_tile_width(query.head_dim_qk, query.head_dim_vo)
    if is_nvfp4_kv_format(query.kv_dtype):
        ring = num_stages * kv_stage_sizes(stage_rows, query.head_dim_qk, vo)[-1]
    else:
        plane = stage_rows * 128  # one 128-byte TMA plane row per token
        if query.kv_dtype == "float8_e4m3fn":
            planes = (query.head_dim_qk + 127) // 128 + (query.head_dim_vo + 127) // 128
        else:
            planes = (query.head_dim_qk + query.head_dim_vo) // 64
        ring = planes * num_stages * plane
    ncw = _consumer_warps(query)
    combine = (ncw * (vo // 16) * 8 * 32 + 2 * ncw * 2 * 32) * 4
    extra = MSA_SMEM_BYTES if query.msa_block_sparse else 0
    return max(ring, combine) + extra


def _target_and_work_ctas(query: PagedDecodeQuery, head_splits: int) -> tuple[int, int]:
    if is_nvfp4_kv_format(query.kv_dtype):
        vo = vo_tile_width(query.head_dim_qk, query.head_dim_vo)
        ncw = _consumer_warps(query)
        per_cta = _stage_bytes(query, 16, 12 if ncw == 4 else 16)
        ctas_per_sm = 2 if (ncw == 4 and 2 * (per_cta + 2048) <= SMEM_LIMIT) else 1
        target_ctas = query.sm_count * ctas_per_sm
        work_ctas = max(
            query.max_batch
            * query.num_kv_heads
            * head_splits
            * (query.head_dim_vo // vo),
            1,
        )
        return target_ctas, work_ctas
    return query.sm_count, max(query.max_batch * query.num_kv_heads * head_splits, 1)


def _split_budget(query: PagedDecodeQuery, head_splits: int) -> int:
    target_ctas, work_ctas = _target_and_work_ctas(query, head_splits)
    budget = default_max_splits(1, 1, target_ctas, MAX_SPLITS, head_splits=work_ctas)
    if is_nvfp4_kv_format(query.kv_dtype) and query.msa_block_sparse:
        max_useful = query.max_q_per_req * (MSA_TOPK * MSA_BLOCK_TOKENS // 64)
        return max(1, min(budget, max_useful))
    return budget


def _is_sm121(device) -> bool:
    if device is None:
        return False
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        cap = getattr(getattr(device, "identity", None), "compute_capability", None)
    return cap == (12, 1)


def default_config(query: PagedDecodeQuery, device=None) -> PagedDecodeConfig:
    """Measured defaults on SM120 (188 SMs) and SM121 (GB10, 48 SMs).

    Full-context layers and low-occupancy sliding-window layers
    (window_left >= 1024 and max_batch * num_kv_heads <= 8) split the KV range
    across CTAs on both architectures.  On SM120, non-split sliding-window
    layers slice the GQA group across CTAs (head_splits=4) to fill 188 SMs, and
    non-causal drafter layers pick head_splits=4/2 at low/high batch sizes.
    On SM121 (48 SMs, 24 MiB L2, LPDDR5x), head_splits > 1 rereads each KV head
    from DRAM and thrashes L2, so those two branches request head_splits=1 and
    rely on the hs_choices clamp below when a larger slice is required to fit.
    SM121 also keeps bounded non-causal drafters with at least four KV-head
    CTAs and bounded per-CTA work (0 <= window_left <= 1023,
    head_dim_qk <= 128, head_dim_vo <= 128, group_size * max_q_per_req <= 64,
    and max_batch * num_kv_heads >= 4) as well as single-split budgets
    (max_splits <= 1) unsplit to eliminate partial buffers and merge launches.
    For NVFP4 KV formats (head_dim_vo < 256), _consumer_warps prefers 4
    consumer warps (num_stages=12, <= 64 packed query rows per CTA via
    head_splits) whenever a legal head split fits, avoiding SM12x register
    spills at 8 consumer warps.
    For FP8 KV caches with head_dim_vo <= 128 and at least 64 KV-head work
    items (max_batch * num_kv_heads >= 64), single-split budgets
    (max_splits <= 1, e.g. >= 95 KV-head work items on 188-SM SM120) also run
    unsplit to avoid allocating partial buffers and launching
    PagedDecodeMergeKernel for one split. Non-causal high-batch FP8 decode
    (max_batch > 12, head_dim_vo <= 128) likewise uses head_splits=1 once
    max_batch * num_kv_heads >= 128 to avoid redundant KV reads.
    """
    hs_choices = [hs for hs in _head_split_choices(query) if _rows_fit(query, hs)]
    is_sm121 = _is_sm121(device)
    if not query.causal:
        if (
            is_sm121
            and 0 <= query.window_left <= 1023
            and query.head_dim_qk <= 128
            and query.head_dim_vo <= 128
            and query.group_size * query.max_q_per_req <= 64
            and query.max_batch * query.num_kv_heads >= 4
        ):
            split, hs = False, 1
        elif query.max_batch <= 2:
            split, hs = True, 1 if is_sm121 else 4
        elif query.max_batch <= 12:
            split, hs = True, 1
        else:
            split, hs = (
                False,
                1
                if (
                    is_sm121
                    or (
                        query.kv_dtype == "float8_e4m3fn"
                        and query.head_dim_vo <= 128
                        and query.max_batch * query.num_kv_heads >= 128
                    )
                )
                else 2,
            )
    elif query.window_left < 0 or (
        query.window_left >= 1024 and query.max_batch * query.num_kv_heads <= 8
    ):
        split, hs = True, 1
        # For high-row-count FP8 full-context decode/verify (e.g. speculative M>=4
        # with wide GQA), slicing the query group into <=32 packed rows per CTA
        # increases consumer key-group parallelism and shrinks split partials
        # while staying in one SM wave when enough splits remain.
        if query.kv_dtype == "float8_e4m3fn" and query.head_dim_vo <= 128:
            for cand in hs_choices:
                if cand > 4:
                    break
                rows = (query.group_size // cand) * query.max_q_per_req
                if _split_budget(query, cand) >= 4:
                    hs = cand
                    if rows <= 32:
                        break
    else:
        split, hs = False, 1 if is_sm121 else 4
    if hs not in hs_choices:
        hs = min(hs_choices, key=lambda value: abs(value - hs))
    # FP8 and NVFP4 stages are smaller, so the ring runs deeper.
    if is_nvfp4_kv_format(query.kv_dtype):
        stages = 12 if _consumer_warps(query) == 4 else 16
    elif query.kv_dtype == "float8_e4m3fn":
        stages = 16 if query.head_dim_qk <= 128 else 12
    else:
        stages = 9
    while stages > 2 and _stage_bytes(query, 16, stages) + 2048 > SMEM_LIMIT:
        stages -= 1
    splits = _split_budget(query, hs) if split else 1
    if (
        split
        and splits <= 1
        and (
            is_sm121
            or (
                query.kv_dtype == "float8_e4m3fn"
                and query.head_dim_vo <= 128
                and query.max_batch * query.num_kv_heads >= 64
            )
        )
    ):
        split = False
    return PagedDecodeConfig(
        split_kv=split,
        max_splits=splits,
        head_splits=hs,
        stage_rows=16,
        num_stages=stages,
        min_tiles_per_split=4,
    )


def validate_config(
    query: PagedDecodeQuery, config: PagedDecodeConfig, device=None
) -> None:
    if not isinstance(config, PagedDecodeConfig):
        raise TypeError("paged_decode config must be PagedDecodeConfig")
    if config.head_splits not in _head_split_choices(query) or not _rows_fit(
        query, config.head_splits
    ):
        raise ValueError(
            f"head_splits={config.head_splits} does not fit the query rows"
        )
    if config.stage_rows not in (16, 32) or query.page_size % config.stage_rows:
        raise ValueError("stage_rows must be 16 or 32 and divide the page size")
    if config.num_stages < 2 or (
        _stage_bytes(query, config.stage_rows, config.num_stages) + 2048 > SMEM_LIMIT
    ):
        raise ValueError("stage ring does not fit shared memory")
    if config.min_tiles_per_split < 1:
        raise ValueError("min_tiles_per_split must be positive")
    if config.split_kv:
        if not 1 <= config.max_splits <= MAX_SPLITS:
            raise ValueError(f"max_splits must be in [1, {MAX_SPLITS}]")
    elif config.max_splits != 1:
        raise ValueError("unsplit configs use max_splits=1")


def _validate_query(query, device):
    validate_query(query)


def _legal_stage_choices_for_rows(
    query: PagedDecodeQuery, stage_rows: int
) -> tuple[int, ...]:
    if query.page_size % stage_rows:
        return ()
    max_stages = 1
    while _stage_bytes(query, stage_rows, max_stages + 1) + 2048 <= SMEM_LIMIT:
        max_stages += 1
    return tuple(range(2, max_stages + 1)) if max_stages >= 2 else ()


def _legal_stage_choices(
    query: PagedDecodeQuery, base: PagedDecodeConfig
) -> tuple[int, ...]:
    return _legal_stage_choices_for_rows(query, base.stage_rows)


def _stage_choices(
    query: PagedDecodeQuery,
    base: PagedDecodeConfig,
    legal_stages: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    ncw = _consumer_warps(query)
    base_s = base.num_stages
    step = ncw if base_s >= 2 * ncw else max(2, ncw // 2)
    legal = frozenset(
        _legal_stage_choices(query, base) if legal_stages is None else legal_stages
    )
    return tuple(
        sorted(
            {
                stages
                for stages in (max(2, base_s - step), base_s, base_s + step)
                if stages in legal
            }
        )
    )


def _split_kv_max_splits(query: PagedDecodeQuery, base: PagedDecodeConfig) -> int:
    # Each split stores an FP32 output vector and one FP32 LSE per query head.
    split_bytes = query.max_total_q * query.num_q_heads * (query.head_dim_vo + 1) * 4
    mem_cap = (
        MAX_SPLITS
        if split_bytes <= 0
        else min(MAX_SPLITS, max(1, _SPLIT_SCRATCH_BUDGET_BYTES // split_bytes))
    )
    cap = max(base.max_splits, mem_cap)
    if query.msa_block_sparse:
        max_useful = query.max_q_per_req * (MSA_TOPK * MSA_BLOCK_TOKENS // 64)
        cap = min(cap, max(base.max_splits, max_useful))
    return min(MAX_SPLITS, max(1, cap))


def _default_split_ladder(
    query: PagedDecodeQuery,
    base: PagedDecodeConfig,
    head_splits: int,
    split_cap: int,
) -> frozenset[int]:
    base_single = (
        head_splits == base.head_splits and base.split_kv and base.max_splits == 1
    )
    if split_cap < 2:
        return frozenset({1}) if base_single else frozenset()
    target_ctas, work_ctas = _target_and_work_ctas(query, head_splits)
    budget = _split_budget(query, head_splits)
    rungs: set[int] = set()
    if budget >= 2:
        rungs.update(
            (
                max(2, budget // 2),
                min(split_cap, budget),
                min(split_cap, max(2, (target_ctas + work_ctas - 1) // work_ctas)),
                min(split_cap, max(2, (2 * target_ctas) // work_ctas)),
            )
        )
    elif work_ctas < target_ctas:
        # Under-subscribed orphan zone (target_ctas // 2 < work_ctas < target_ctas):
        # floor division collapses budget to 1 while SMs sit idle, so race the
        # 2-split ceil rung and the 2-wave floor (2 or 3 splits).
        rungs.update(
            (
                min(split_cap, 2),
                min(split_cap, max(2, (2 * target_ctas) // work_ctas)),
            )
        )
    if head_splits == base.head_splits and base.split_kv:
        rungs.add(base.max_splits)
    return frozenset(
        s for s in rungs if (s == 1 and base_single) or (2 <= s <= split_cap)
    )


def _audit_split_values(
    query: PagedDecodeQuery,
    base: PagedDecodeConfig,
    legal_hs: tuple[int, ...],
    default_splits_by_hs: dict[int, frozenset[int]],
    split_cap: int,
) -> tuple[int, ...]:
    """Structured split-KV rungs keeping audit Cartesian size <= 20,000."""
    base_single_split = base.split_kv and base.max_splits == 1
    if split_cap < 2:
        return (1,) if base_single_split else (2,)
    splits: set[int] = {s for s in _AUDIT_SPLIT_GRID if 2 <= s <= split_cap}
    splits.add(split_cap)
    for hs in legal_hs:
        budget = _split_budget(query, hs)
        if 2 <= budget <= split_cap:
            splits.add(budget)
    for rungs in default_splits_by_hs.values():
        splits.update(s for s in rungs if 2 <= s <= split_cap)
    if base.split_kv and (base.max_splits == 1 or 2 <= base.max_splits <= split_cap):
        splits.add(base.max_splits)
    return tuple(sorted(splits))


def _equivalence_key(
    query: PagedDecodeQuery,
    device,
    config: PagedDecodeConfig,
) -> tuple[object, ...]:
    del query, device
    return (
        config.head_splits,
        config.split_kv,
        config.max_splits if config.split_kv else 1,
        config.stage_rows,
        config.num_stages,
        config.min_tiles_per_split if config.split_kv else None,
    )


def _parameters(query, device):
    base = default_config(query, device)
    legal_hs = tuple(hs for hs in _head_split_choices(query) if _rows_fit(query, hs))
    default_hs = frozenset((base.head_splits, *legal_hs[:2]))
    legal_stages_16 = _legal_stage_choices_for_rows(query, 16)
    legal_stages_32 = _legal_stage_choices_for_rows(query, 32)
    legal_stage_rows = tuple(
        rows
        for rows, stages in ((16, legal_stages_16), (32, legal_stages_32))
        if stages
    )
    legal_stages_by_rows = {
        16: frozenset(legal_stages_16),
        32: frozenset(legal_stages_32),
    }
    all_legal_stages = tuple(sorted(set(legal_stages_16) | set(legal_stages_32)))
    default_stages_16 = frozenset(_stage_choices(query, base, legal_stages_16))
    stage32_base = (
        min(legal_stages_32[-1], max(2, base.num_stages // 2))
        if legal_stages_32
        else None
    )
    split_cap = _split_kv_max_splits(query, base)
    base_single_split = base.split_kv and base.max_splits == 1
    can_split = split_cap >= 2 or base_single_split
    default_splits_by_hs = {
        hs: _default_split_ladder(query, base, hs, split_cap) for hs in default_hs
    }
    split_values = _audit_split_values(
        query, base, legal_hs, default_splits_by_hs, split_cap
    )
    # When base is a legacy single-split plan (split_kv=True, max_splits=1),
    # anchor 1D stage_rows=16 num_stages perturbations on the non-dominated
    # unsplit config so SM120/SM103 single-split queries keep stage tuning.
    stage_anchor_split_kv = base.split_kv and not base_single_split
    stage_anchor_max_splits = base.max_splits if stage_anchor_split_kv else 1

    def _is_legal(p) -> bool:
        if not _rows_fit(query, p["head_splits"]):
            return False
        stage_rows = int(p["stage_rows"])
        if int(p["num_stages"]) not in legal_stages_by_rows.get(stage_rows, ()):
            return False
        if p["split_kv"]:
            max_splits = int(p["max_splits"])
            if max_splits == 1:
                return (
                    base_single_split
                    and p["head_splits"] == base.head_splits
                    and stage_rows == base.stage_rows
                    and int(p["num_stages"]) == base.num_stages
                )
            return 2 <= max_splits <= split_cap
        return int(p["max_splits"]) == 1

    def _default_effort(p) -> bool:
        hs = int(p["head_splits"])
        split_kv = bool(p["split_kv"])
        max_splits = int(p["max_splits"])
        stage_rows = int(p["stage_rows"])
        num_stages = int(p["num_stages"])
        if stage_rows == base.stage_rows:
            if hs not in default_hs:
                return False
            if split_kv and max_splits not in default_splits_by_hs.get(hs, ()):
                return False
            if num_stages == base.num_stages:
                return True
            return (
                hs == base.head_splits
                and split_kv == stage_anchor_split_kv
                and max_splits == stage_anchor_max_splits
                and num_stages in default_stages_16
            )
        if stage32_base is None or stage_rows != 32:
            return False
        if hs != base.head_splits or num_stages != stage32_base:
            return False
        if not split_kv:
            return True
        return max_splits >= 2 and max_splits in default_splits_by_hs.get(hs, ())

    # Default effort races a bounded neighborhood around the heuristic base:
    # - stage_rows=16: up to {base, smallest, next} legal head slices across
    #   unsplit and a runtime-bound SM-relative max_splits wave ladder (half-wave,
    #   1-wave floor/ceil, 2-wave, plus the under-subscribed orphan zone), and 1D
    #   num_stages perturbations on the base anchor;
    # - stage_rows=32: matched-capacity num_stages on base.head_splits across
    #   unsplit and the same runtime-bound split ladder (+1 to +2 compiles).
    # Audit lifts these efficiency predicates to expose the full legal space.
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "head_splits": _head_split_choices(query),
            "split_kv": (False, True) if can_split else (False,),
            "max_splits": split_values,
            "stage_rows": legal_stage_rows,
            "num_stages": all_legal_stages,
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_default_effort,),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query, device, choice):
    base = default_config(query, device)
    choice_map = dict(choice)
    config = {**base.to_dict(), **choice_map}
    if not config["split_kv"]:
        config["max_splits"] = 1
    elif "max_splits" not in choice_map or choice_map["max_splits"] is None:
        config["max_splits"] = _split_budget(query, config["head_splits"])
    return PagedDecodeConfig(**config)


TUNING = TuningContract(
    component_id="attention.paged_decode",
    query_schema_version=30,
    config_schema_version=22,
    query_fields=frozenset(field.name for field in fields(PagedDecodeQuery)),
    config_fields=frozenset(field.name for field in fields(PagedDecodeConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: PagedDecodeConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="head_splits", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="split_kv", values=(False, True), binding=ParameterBinding.COMPILE),
        Knob(
            name="max_splits",
            values=None,
            binding=ParameterBinding.RUNTIME,
            when=FrozenMapping({"split_kv": True}),
            otherwise=1,
        ),
        Knob(name="stage_rows", values=(16, 32), binding=ParameterBinding.COMPILE),
        Knob(name="num_stages", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=12,
    parameters=_parameters,
    materialize=_materialize,
    equivalence_key=_equivalence_key,
)
