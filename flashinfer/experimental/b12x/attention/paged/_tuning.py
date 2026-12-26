"""Tuning contract for prepared paged GQA graph capacities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from b12x.preparation._efficiency import (
    capture_autotune_effort,
    powers_of_two,
)

from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

from ._controls import DECODE_GRAPH_CHUNK_POLICY_CONTROLS


def _compress_lut(values: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    runs: list[tuple[int, int]] = []
    for page_count, chunk_pages in enumerate(values, start=1):
        if runs and runs[-1][1] == int(chunk_pages):
            runs[-1] = (page_count, int(chunk_pages))
        else:
            runs.append((page_count, int(chunk_pages)))
    return tuple(runs)


def _expand_lut(
    runs: tuple[tuple[int, int], ...],
    *,
    page_count: int,
) -> tuple[int, ...]:
    values: list[int] = []
    previous_end = 0
    for end, chunk_pages in runs:
        if end <= previous_end or end > page_count or chunk_pages <= 0:
            raise ValueError("invalid paged GQA chunk-pages run table")
        values.extend([chunk_pages] * (end - previous_end))
        previous_end = end
    if previous_end != page_count:
        raise ValueError("paged GQA chunk-pages runs do not cover the capacity")
    return tuple(values)


def _factor_chunk_pages_lut(
    values: tuple[int, ...],
    *,
    max_chunks_per_request: int,
) -> tuple[int, ...]:
    max_chunks_per_request = int(max_chunks_per_request)
    if max_chunks_per_request <= 0:
        raise ValueError("paged GQA max_chunks_per_request must be positive")
    return tuple(
        chunk_pages
        if chunk_pages
        > (page_count + max_chunks_per_request - 1) // max_chunks_per_request
        else 1
        for page_count, chunk_pages in enumerate(values, start=1)
    )


@dataclass(frozen=True, kw_only=True)
class GqaQuery:
    device: object
    mode: str
    q_dtype: str
    kv_dtype: str
    q_heads: int
    kv_heads: int
    head_dim_qk: int
    head_dim_vo: int
    page_size: int
    kv_cache_layout: str
    batch_size: int
    query_len: int
    cache_tokens: int
    window_left: int
    requested_graph_ctas_per_sm: int | None
    requested_max_work_items: int | None
    requested_max_partial_rows: int | None
    force_split_kv: bool | None
    abi: FrozenMapping
    controls: FrozenMapping
    use_cuda_graph: bool = True
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def selected_verify(self) -> bool:
        return self.mode == "verify" and self.abi.get("q2k_indices") is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "q_dtype": self.q_dtype,
            "kv_dtype": self.kv_dtype,
            "q_heads": self.q_heads,
            "kv_heads": self.kv_heads,
            "head_dim_qk": self.head_dim_qk,
            "head_dim_vo": self.head_dim_vo,
            "page_size": self.page_size,
            "kv_cache_layout": self.kv_cache_layout,
            "batch_size": self.batch_size,
            "query_len": self.query_len,
            "cache_tokens": self.cache_tokens,
            "window_left": self.window_left,
            "requested_graph_ctas_per_sm": self.requested_graph_ctas_per_sm,
            "requested_max_work_items": self.requested_max_work_items,
            "requested_max_partial_rows": self.requested_max_partial_rows,
            "force_split_kv": self.force_split_kv,
            "abi": self.abi,
            "controls": self.controls,
            "use_cuda_graph": self.use_cuda_graph,
            "autotune_effort": self.autotune_effort,
        }


@dataclass(frozen=True, kw_only=True)
class GqaConfig:
    graph_ctas_per_sm: int
    cta_tile_q: int
    query_tiles_per_request: int
    architecture_max_chunks_per_request: int
    max_chunks_per_request: int
    max_work_items: int
    max_partial_rows: int
    max_effective_kv_pages: int
    worst_page_count: int
    base_chunk_pages_runs: tuple[tuple[int, int], ...]
    extend_bf16_wide_tile: bool | None = None
    extend_fp8_pv_repack: bool | None = None

    @classmethod
    def from_capacity(cls, capacity: object) -> "GqaConfig":
        max_chunks_per_request = int(capacity.max_chunks_per_request)
        factored_lut = _factor_chunk_pages_lut(
            tuple(int(value) for value in capacity.chunk_pages_lut),
            max_chunks_per_request=max_chunks_per_request,
        )
        return cls(
            graph_ctas_per_sm=int(capacity.graph_ctas_per_sm),
            cta_tile_q=int(capacity.cta_tile_q),
            query_tiles_per_request=int(capacity.query_tiles_per_request),
            architecture_max_chunks_per_request=int(
                capacity.architecture_max_chunks_per_request
            ),
            max_chunks_per_request=max_chunks_per_request,
            max_work_items=int(capacity.max_work_items),
            max_partial_rows=int(capacity.max_partial_rows),
            max_effective_kv_pages=int(capacity.max_effective_kv_pages),
            worst_page_count=int(capacity.worst_page_count),
            base_chunk_pages_runs=_compress_lut(factored_lut),
        )

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "GqaConfig":
        required_fields = {
            "graph_ctas_per_sm",
            "cta_tile_q",
            "query_tiles_per_request",
            "architecture_max_chunks_per_request",
            "max_chunks_per_request",
            "max_work_items",
            "max_partial_rows",
            "max_effective_kv_pages",
            "worst_page_count",
            "base_chunk_pages_runs",
        }
        optional_bool_fields = {
            "extend_bf16_wide_tile",
            "extend_fp8_pv_repack",
        }
        payload_keys = set(payload)
        if not (
            required_fields <= payload_keys <= (required_fields | optional_bool_fields)
        ):
            raise ValueError("paged GQA config fields do not match schema")
        raw_runs = payload["base_chunk_pages_runs"]
        if not isinstance(raw_runs, tuple):
            raise TypeError("paged GQA base_chunk_pages_runs must be an array")
        runs: list[tuple[int, int]] = []
        for raw_run in raw_runs:
            if not isinstance(raw_run, tuple) or len(raw_run) != 2:
                raise TypeError("paged GQA chunk-pages runs must be pairs")
            end, chunk_pages = raw_run
            if any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in (end, chunk_pages)
            ):
                raise TypeError("paged GQA chunk-pages runs must contain integers")
            runs.append((end, chunk_pages))
        scalar_values = {
            field: payload[field]
            for field in required_fields - {"base_chunk_pages_runs"}
        }
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in scalar_values.values()
        ):
            raise TypeError("paged GQA scalar config fields must be integers")
        optional_values: dict[str, bool | None] = {}
        for field_name in optional_bool_fields:
            value = payload.get(field_name)
            if value is not None and not isinstance(value, bool):
                raise TypeError(
                    f"paged GQA {field_name} config field must be bool or None"
                )
            optional_values[field_name] = value
        return cls(
            **scalar_values,
            base_chunk_pages_runs=tuple(runs),
            **optional_values,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "graph_ctas_per_sm": self.graph_ctas_per_sm,
            "cta_tile_q": self.cta_tile_q,
            "query_tiles_per_request": self.query_tiles_per_request,
            "architecture_max_chunks_per_request": (
                self.architecture_max_chunks_per_request
            ),
            "max_chunks_per_request": self.max_chunks_per_request,
            "max_work_items": self.max_work_items,
            "max_partial_rows": self.max_partial_rows,
            "max_effective_kv_pages": self.max_effective_kv_pages,
            "worst_page_count": self.worst_page_count,
            "base_chunk_pages_runs": [list(run) for run in self.base_chunk_pages_runs],
            "extend_bf16_wide_tile": self.extend_bf16_wide_tile,
            "extend_fp8_pv_repack": self.extend_fp8_pv_repack,
        }

    def chunk_pages_lut(self) -> tuple[int, ...]:
        base_lut = _expand_lut(
            self.base_chunk_pages_runs,
            page_count=self.max_effective_kv_pages,
        )
        return tuple(
            max(
                base_chunk_pages,
                (page_count + self.max_chunks_per_request - 1)
                // self.max_chunks_per_request,
            )
            for page_count, base_chunk_pages in enumerate(base_lut, start=1)
        )


_SM121_DIRECT_DECODE_HEAD_DIMS = frozenset(((128, 128), (192, 128), (256, 256)))
_SM121_DIRECT_DECODE_MAX_TOKENS = {
    "bfloat16": 512,
    "float8_e4m3fn": 256,
}


def _sm121_prefers_direct_short_span_decode(
    query: GqaQuery,
    device: DeviceIdentity | None,
) -> bool:
    """Return whether SM121 decode avoids split-KV merge overhead on short spans.

    On SM121 (48 SMs, 24 MiB L2, 273 GB/s LPDDR5X), bounded short-span decode
    with at least two KV heads finishes faster in one direct pass than
    splitting across multiple chunks and launching a merge kernel.
    """
    if device is None or device.compute_capability != (12, 1):
        return False
    if (
        query.mode != "decode"
        or query.q_dtype != "bfloat16"
        or query.kv_dtype not in _SM121_DIRECT_DECODE_MAX_TOKENS
        or query.page_size not in (64, 128)
        or (query.head_dim_qk, query.head_dim_vo) not in _SM121_DIRECT_DECODE_HEAD_DIMS
        or query.kv_heads < 2
        or query.requested_graph_ctas_per_sm is not None
        or query.force_split_kv is not None
        or query.abi.get("q2k_indices") is not None
    ):
        return False
    if any(
        raw is not None and str(raw).strip() != ""
        for name in DECODE_GRAPH_CHUNK_POLICY_CONTROLS
        for raw in (query.controls.get(name),)
    ):
        return False
    # Preserve the specialized Laguna GQA6 FP8 page-128 analytic split-KV
    # decode path, which skips the metadata updater and outperforms direct
    # decode on 1-live partial batches.
    if (
        query.kv_dtype == "float8_e4m3fn"
        and query.q_heads == 24
        and query.kv_heads == 4
        and query.head_dim_qk == 128
        and query.head_dim_vo == 128
        and query.page_size == 128
        and query.window_left < 0
        and query.batch_size <= 8
    ):
        return False
    effective_tokens = (
        min(query.cache_tokens, query.window_left + 1)
        if query.window_left >= 0
        else query.cache_tokens
    )
    return 0 < effective_tokens <= _SM121_DIRECT_DECODE_MAX_TOKENS[query.kv_dtype]


def _extend_total_q(query: GqaQuery) -> int:
    q_desc = query.abi.get("q")
    if isinstance(q_desc, Mapping):
        shape = q_desc.get("shape")
        if isinstance(shape, (tuple, list)) and shape:
            return max(int(shape[0]), 1)
    return max(int(query.query_len), max(int(query.batch_size), 1))


def _extend_cta_tile_q_is_64(query: GqaQuery) -> bool:
    import torch

    from .planner import _extend_cta_tile_q

    pages = max(
        (int(query.cache_tokens) + int(query.page_size) - 1) // int(query.page_size), 1
    )
    return (
        _extend_cta_tile_q(
            total_q=_extend_total_q(query),
            batch=query.batch_size,
            gqa_group_size=query.q_heads // query.kv_heads,
            head_dim_qk=query.head_dim_qk,
            kv_dtype=getattr(torch, query.kv_dtype),
            page_size=query.page_size,
            max_effective_kv_pages=pages,
            enable_cuda_graph=bool(query.use_cuda_graph),
        )
        == 64
    )


def _extend_num_qo_tiles(query: GqaQuery) -> int:
    from .planner import _extend_num_qo_tiles as _planner_extend_num_qo_tiles

    return _planner_extend_num_qo_tiles(
        total_q=_extend_total_q(query),
        batch=query.batch_size,
        gqa_group_size=query.q_heads // query.kv_heads,
        cta_tile_q=64,
        enable_cuda_graph=bool(query.use_cuda_graph),
    )


def _pinned_extend_bf16_wide_tile(query: GqaQuery) -> bool | None:
    if query.controls.get("B12X_PAGED_EXTEND_BF16_N16") == "1":
        return False
    if query.controls.get("B12X_PAGED_EXTEND_BF16_N32") == "1":
        return True
    return None


def _pinned_extend_fp8_pv_repack(query: GqaQuery) -> bool | None:
    raw = query.controls.get("B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK")
    if raw is None:
        return None
    return raw == "1"


def _extend_bf16_wide_tile_shape_eligible(query: GqaQuery) -> bool:
    return (
        query.mode == "extend"
        and bool(query.use_cuda_graph)
        and query.q_dtype == "bfloat16"
        and query.kv_dtype == "bfloat16"
        and query.head_dim_qk == 256
        and query.head_dim_vo == 256
        and query.abi.get("q2k_indices") is None
        and _extend_cta_tile_q_is_64(query)
    )


def _extend_bf16_wide_tile_eligible(
    query: GqaQuery,
    device: DeviceIdentity | None,
) -> bool:
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and query.force_split_kv is not True
        and _extend_bf16_wide_tile_shape_eligible(query)
    )


def _extend_fp8_pv_repack_shape_eligible(query: GqaQuery) -> bool:
    return (
        query.mode == "extend"
        and query.q_dtype == "bfloat16"
        and query.kv_dtype == "float8_e4m3fn"
        and query.head_dim_qk == 256
        and query.head_dim_vo == 256
        and query.page_size == 64
        and query.window_left < 0
        and query.abi.get("q2k_indices") is None
        and query.abi.get("relative_attention_bias") is None
        and query.abi.get("relative_bias_factors") is None
        and query.controls.get("B12X_PAGED_EXTEND_QWEN_FP8_QK_QUARTER_REPACK") != "0"
        and query.controls.get("B12X_TURBO_ATTN") != "1"
        and _extend_cta_tile_q_is_64(query)
    )


def _extend_fp8_pv_repack_eligible(
    query: GqaQuery,
    device: DeviceIdentity | None,
) -> bool:
    return (
        device is not None
        and device.compute_capability in ((12, 0), (12, 1))
        and _extend_fp8_pv_repack_shape_eligible(query)
    )


def _default_extend_bf16_wide_tile(
    query: GqaQuery,
    device: DeviceIdentity,
) -> bool:
    pinned = _pinned_extend_bf16_wide_tile(query)
    if pinned is not None:
        return pinned
    from .planner import _extend_unsplit_kv_chunk_size
    from .traits import _decide_extend_bf16_wide_tile

    batch_capacity = max(int(query.batch_size), 1)
    total_q = _extend_total_q(query)
    average_q_len = (total_q + batch_capacity - 1) // batch_capacity
    kv_chunk_size = _extend_unsplit_kv_chunk_size(
        cache_tokens=query.cache_tokens,
        total_q=total_q,
        batch=batch_capacity,
        page_size=query.page_size,
        window_left=query.window_left,
        enable_cuda_graph=bool(query.use_cuda_graph),
    )
    average_visible_kv = max(kv_chunk_size - average_q_len // 2, 1)
    if query.window_left >= 0:
        average_visible_kv = min(average_visible_kv, int(query.window_left) + 1)
    # Narrow BF16 H256 extend uses cta_tile_kv=16 (2 CTAs/SM) and wide uses
    # cta_tile_kv=32 (1 CTA/SM) on SM12x 100 KiB SMEM.
    narrow_loop_iters = (average_visible_kv + 15) // 16
    active_ctas = _extend_num_qo_tiles(query) * int(query.kv_heads)
    return _decide_extend_bf16_wide_tile(
        narrow_loop_iters=narrow_loop_iters,
        lost_resident_ctas=1,
        active_ctas=active_ctas,
        num_sms=device.sm_count,
    )


def _default_extend_fp8_pv_repack(
    query: GqaQuery,
    device: DeviceIdentity,
) -> bool:
    pinned = _pinned_extend_fp8_pv_repack(query)
    if pinned is not None:
        return pinned
    from .planner import _decide_extend_fp8_pv_repack

    active_ctas = _extend_num_qo_tiles(query) * int(query.kv_heads)
    # H256 BF16-Q / FP8-KV CTA_TILE_Q=64 extend fits 2 resident CTAs/SM on SM12x.
    return _decide_extend_fp8_pv_repack(
        active_ctas=active_ctas,
        resident_ctas_per_sm=2,
        num_sms=device.sm_count,
    )


def _heuristic(
    query: GqaQuery,
    device: DeviceIdentity | None,
    *,
    apply_chunk_efficiency_policy: bool = True,
    extend_bf16_wide_tile: bool | None = None,
    extend_fp8_pv_repack: bool | None = None,
    resolve_extend_defaults: bool = True,
) -> GqaConfig:
    import torch

    from .planner import _plan_decode_graph_capacity_heuristic
    from ._controls import paged_controls

    graph_ctas_per_sm = query.requested_graph_ctas_per_sm
    force_split_kv = query.force_split_kv
    if apply_chunk_efficiency_policy and _sm121_prefers_direct_short_span_decode(
        query, device
    ):
        graph_ctas_per_sm = 1
        force_split_kv = False

    with paged_controls(query.controls):
        capacity = _plan_decode_graph_capacity_heuristic(
            device=query.device,
            q_dtype=getattr(torch, query.q_dtype),
            kv_dtype=getattr(torch, query.kv_dtype),
            num_q_heads=query.q_heads,
            num_kv_heads=query.kv_heads,
            head_dim_qk=query.head_dim_qk,
            head_dim_vo=query.head_dim_vo,
            page_size=query.page_size,
            batch=query.batch_size * (query.query_len if query.selected_verify else 1),
            max_cache_page_count=min(
                (query.cache_tokens + query.page_size - 1) // query.page_size,
                16 * (128 // query.page_size),
            )
            if query.selected_verify
            else (query.cache_tokens + query.page_size - 1) // query.page_size,
            window_left=query.window_left,
            graph_ctas_per_sm=graph_ctas_per_sm,
            max_work_items=query.requested_max_work_items,
            max_partial_rows=query.requested_max_partial_rows,
            force_split_kv=force_split_kv,
            apply_chunk_efficiency_policy=apply_chunk_efficiency_policy,
        )
    config = GqaConfig.from_capacity(capacity)
    if query.selected_verify:
        config = replace(config, query_tiles_per_request=query.query_len)
    if resolve_extend_defaults:
        resolved_bf16_wide = (
            _default_extend_bf16_wide_tile(query, device)
            if config.max_partial_rows == 0
            and _extend_bf16_wide_tile_eligible(query, device)
            else None
        )
        resolved_fp8_repack = (
            _default_extend_fp8_pv_repack(query, device)
            if _extend_fp8_pv_repack_eligible(query, device)
            else None
        )
    else:
        resolved_bf16_wide = extend_bf16_wide_tile
        resolved_fp8_repack = extend_fp8_pv_repack
    return replace(
        config,
        extend_bf16_wide_tile=resolved_bf16_wide,
        extend_fp8_pv_repack=resolved_fp8_repack,
    )


def _validate(
    query: GqaQuery,
    config: GqaConfig,
    _device: DeviceIdentity | None,
) -> None:
    if query.mode not in ("decode", "verify", "extend") or query.query_len <= 0:
        raise ValueError("unsupported paged GQA preparation mode")
    if query.kv_cache_layout not in ("separate", "combined"):
        raise ValueError("unsupported paged GQA KV-cache layout")
    if query.q_heads <= 0 or query.kv_heads <= 0:
        raise ValueError("paged GQA head counts must be positive")
    if query.q_heads % query.kv_heads:
        raise ValueError("paged GQA query heads must be divisible by KV heads")
    if query.page_size <= 0 or query.cache_tokens <= 0:
        raise ValueError("paged GQA page and cache capacities must be positive")
    positive = (
        config.graph_ctas_per_sm,
        config.cta_tile_q,
        config.query_tiles_per_request,
        config.architecture_max_chunks_per_request,
        config.max_chunks_per_request,
        config.max_work_items,
        config.max_effective_kv_pages,
        config.worst_page_count,
    )
    if any(value <= 0 for value in positive) or config.max_partial_rows < 0:
        raise ValueError("paged GQA profile capacities must be non-negative")
    expected_pages = (query.cache_tokens + query.page_size - 1) // query.page_size
    if query.selected_verify:
        expected_pages = min(expected_pages, 16 * (128 // query.page_size))
    if query.window_left >= 0:
        expected_pages = min(
            expected_pages,
            max(1, (query.window_left + 2 * query.page_size - 1) // query.page_size),
        )
    if config.max_effective_kv_pages != expected_pages:
        raise ValueError(
            "paged GQA profile effective-page capacity does not match the query"
        )
    group_size = query.q_heads // query.kv_heads
    expected_query_tiles = (group_size + config.cta_tile_q - 1) // config.cta_tile_q
    if query.selected_verify:
        expected_query_tiles *= query.query_len
    if config.query_tiles_per_request != expected_query_tiles:
        raise ValueError("paged GQA profile query tile count is inconsistent")
    if config.max_chunks_per_request > (config.architecture_max_chunks_per_request):
        raise ValueError("paged GQA profile exceeds the architecture chunk limit")
    if not 1 <= config.worst_page_count <= config.max_effective_kv_pages:
        raise ValueError("paged GQA worst page count is outside the capacity")
    if (
        query.requested_graph_ctas_per_sm is not None
        and config.graph_ctas_per_sm != query.requested_graph_ctas_per_sm
    ):
        raise ValueError("paged GQA profile ignores requested graph CTA residency")
    if (
        query.requested_max_work_items is not None
        and config.max_work_items > query.requested_max_work_items
    ):
        raise ValueError("paged GQA profile exceeds requested work-item capacity")
    if (
        query.requested_max_partial_rows is not None
        and config.max_partial_rows > query.requested_max_partial_rows
    ):
        raise ValueError("paged GQA profile exceeds requested partial-row capacity")
    if query.force_split_kv is False and config.max_chunks_per_request != 1:
        raise ValueError("paged GQA direct-only query selected a split profile")
    lut = config.chunk_pages_lut()
    maximum_chunks = max(
        (page_count + chunk_pages - 1) // chunk_pages
        for page_count, chunk_pages in enumerate(lut, start=1)
    )
    if maximum_chunks > config.max_chunks_per_request:
        raise ValueError("paged GQA LUT exceeds max_chunks_per_request")
    direct_work = query.batch_size * config.query_tiles_per_request
    if config.max_work_items < direct_work:
        raise ValueError("paged GQA profile cannot hold the direct schedule")
    if config.extend_bf16_wide_tile is not None:
        if not isinstance(config.extend_bf16_wide_tile, bool):
            raise TypeError("paged GQA extend_bf16_wide_tile must be bool or None")
        if (
            config.max_partial_rows != 0
            or not _extend_bf16_wide_tile_shape_eligible(query)
            or (
                _device is not None
                and _device.compute_capability not in ((12, 0), (12, 1))
            )
        ):
            raise ValueError(
                "paged GQA extend_bf16_wide_tile is only valid for unsplit SM12x BF16 H256 graph extend"
            )
        pinned_bf16 = _pinned_extend_bf16_wide_tile(query)
        if pinned_bf16 is not None and config.extend_bf16_wide_tile is not pinned_bf16:
            raise ValueError(
                "paged GQA extend_bf16_wide_tile conflicts with pinned control"
            )
    if config.extend_fp8_pv_repack is not None:
        if not isinstance(config.extend_fp8_pv_repack, bool):
            raise TypeError("paged GQA extend_fp8_pv_repack must be bool or None")
        if not _extend_fp8_pv_repack_shape_eligible(query) or (
            _device is not None and _device.compute_capability not in ((12, 0), (12, 1))
        ):
            raise ValueError(
                "paged GQA extend_fp8_pv_repack is only valid for SM12x FP8 H256 page-64 full extend"
            )
        pinned_fp8 = _pinned_extend_fp8_pv_repack(query)
        if pinned_fp8 is not None and config.extend_fp8_pv_repack is not pinned_fp8:
            raise ValueError(
                "paged GQA extend_fp8_pv_repack conflicts with pinned control"
            )


def _validate_query(query: GqaQuery, _device: DeviceIdentity | None) -> None:
    if query.mode not in ("decode", "verify", "extend") or query.query_len <= 0:
        raise ValueError("unsupported paged GQA preparation mode")
    if query.kv_cache_layout not in ("separate", "combined"):
        raise ValueError("unsupported paged GQA KV-cache layout")
    if query.q_heads <= 0 or query.kv_heads <= 0 or query.q_heads % query.kv_heads:
        raise ValueError("paged GQA requires positive, divisible head counts")
    if query.page_size <= 0 or query.cache_tokens <= 0 or query.batch_size <= 0:
        raise ValueError("paged GQA capacities must be positive")


def _tuning_parameters(
    query: GqaQuery,
    device: DeviceIdentity | None,
):
    if query.requested_graph_ctas_per_sm is not None:
        graph_options = (query.requested_graph_ctas_per_sm,)
    else:
        if device is None or device.sm_count <= 0:
            raise ValueError("GQA tuning requires a device identity with an SM count")
        if min(query.batch_size, query.q_heads, query.kv_heads, query.page_size) <= 0:
            raise ValueError("GQA tuning geometry must be positive")
        if query.q_heads % query.kv_heads or query.cache_tokens <= 0:
            raise ValueError(
                "GQA tuning requires divisible heads and positive cache capacity"
            )
        pages = (query.cache_tokens + query.page_size - 1) // query.page_size
        if query.selected_verify:
            pages = min(pages, 16 * (128 // query.page_size))
        if query.window_left >= 0:
            pages = min(
                pages,
                max(
                    1, (query.window_left + 2 * query.page_size - 1) // query.page_size
                ),
            )
        query_tiles = (query.q_heads // query.kv_heads + 15) // 16
        if query.selected_verify:
            query_tiles *= query.query_len
        # Decode is M16. Ordinary schedules cannot split below one page;
        # the analytic FP8 route can split each page into 64-token stages
        # (planner._plan_decode_graph_capacity_heuristic). Cover both through
        # enough slots for every query tile and stage, not a residency favorite.
        # Higher positive residencies are accepted by production, but cannot
        # expose more nonempty work than this captured-capacity saturation.
        import torch
        from ._controls import paged_controls
        from .planner import resolve_decode_graph_ctas_per_sm

        with paged_controls(query.controls):
            default_residency = resolve_decode_graph_ctas_per_sm(
                kv_dtype=getattr(torch, query.kv_dtype),
                batch=query.batch_size
                * (query.query_len if query.selected_verify else 1),
                page_size=query.page_size,
                head_dim_qk=query.head_dim_qk,
                head_dim_vo=query.head_dim_vo,
                gqa_group_size=query.q_heads // query.kv_heads,
            )
        stages_per_page = max(query.page_size // 64, 1)
        work_ctas = (
            query.batch_size * query_tiles * pages * stages_per_page * query.kv_heads
        )
        maximum = max(
            1,
            default_residency,
            (work_ctas + device.sm_count - 1) // device.sm_count,
        )
        graph_options = range(1, maximum + 1)
        residencies = powers_of_two(maximum) | {3, 6, maximum, default_residency}
    if query.requested_graph_ctas_per_sm is not None:
        residencies = frozenset(graph_options)
    if _extend_bf16_wide_tile_eligible(query, device):
        pinned_bf16 = _pinned_extend_bf16_wide_tile(query)
        extend_bf16_values: tuple[bool | None, ...] = (
            (pinned_bf16,) if pinned_bf16 is not None else (False, True)
        )
    else:
        extend_bf16_values = (None,)
    if _extend_fp8_pv_repack_eligible(query, device):
        pinned_fp8 = _pinned_extend_fp8_pv_repack(query)
        extend_fp8_values: tuple[bool | None, ...] = (
            (pinned_fp8,) if pinned_fp8 is not None else (False, True)
        )
    else:
        extend_fp8_values = (None,)
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "graph_ctas_per_sm": graph_options,
            "force_split_kv": (
                (query.force_split_kv,)
                if query.force_split_kv is not None
                else (False, True)
            ),
            "extend_bf16_wide_tile": extend_bf16_values,
            "extend_fp8_pv_repack": extend_fp8_values,
        },
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(
            lambda p: p["graph_ctas_per_sm"] in residencies,
            lambda p: p["apply_chunk_efficiency_policy"],
        ),
    )


def _materialize_tuning(
    query: GqaQuery,
    device: DeviceIdentity | None,
    choice: FrozenMapping,
) -> GqaConfig:
    graph_ctas = choice["graph_ctas_per_sm"]
    if type(graph_ctas) is not int or graph_ctas <= 0:
        raise ValueError("GQA CTA residency must be a positive integer")
    if (
        query.requested_graph_ctas_per_sm is not None
        and graph_ctas != query.requested_graph_ctas_per_sm
    ):
        raise ValueError("GQA tuning choice conflicts with requested CTA residency")
    if (
        query.force_split_kv is not None
        and choice["force_split_kv"] is not query.force_split_kv
    ):
        raise ValueError("GQA tuning choice conflicts with requested split policy")
    extend_bf16_wide_tile = choice["extend_bf16_wide_tile"]
    if extend_bf16_wide_tile is not None and not isinstance(
        extend_bf16_wide_tile, bool
    ):
        raise ValueError("GQA extend_bf16_wide_tile choice must be bool or None")
    extend_fp8_pv_repack = choice["extend_fp8_pv_repack"]
    if extend_fp8_pv_repack is not None and not isinstance(extend_fp8_pv_repack, bool):
        raise ValueError("GQA extend_fp8_pv_repack choice must be bool or None")
    # Only independent planner inputs are choices. Tile geometry, LUTs and
    # workspace capacities remain derived from residency and caller bounds.
    return _heuristic(
        replace(
            query,
            requested_graph_ctas_per_sm=graph_ctas,
            force_split_kv=choice["force_split_kv"],
        ),
        device,
        apply_chunk_efficiency_policy=choice["apply_chunk_efficiency_policy"],
        extend_bf16_wide_tile=extend_bf16_wide_tile,
        extend_fp8_pv_repack=extend_fp8_pv_repack,
        resolve_extend_defaults=False,
    )


TUNING = TuningContract(
    component_id="attention.gqa",
    query_schema_version=24,
    config_schema_version=23,
    semantic_version=1,
    candidate_contract_version=10,
    query_fields=frozenset(GqaQuery.__dataclass_fields__) - {"device"},
    config_fields=frozenset(GqaConfig.__dataclass_fields__),
    encode_query=GqaQuery.to_dict,
    encode_config=GqaConfig.to_dict,
    decode_config=GqaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate,
    default_config=_heuristic,
    knobs=(
        Knob(
            name="graph_ctas_per_sm",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="force_split_kv",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="apply_chunk_efficiency_policy",
            values=(True, False),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="extend_bf16_wide_tile",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"force_split_kv": False}),
            otherwise=None,
        ),
        Knob(
            name="extend_fp8_pv_repack",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
    materialize=_materialize_tuning,
)


__all__ = ["GqaConfig", "GqaQuery", "TUNING"]
