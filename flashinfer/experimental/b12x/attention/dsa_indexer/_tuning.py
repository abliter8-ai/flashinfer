"""Preparation tuning contract for native DSA indexer execution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

from b12x._lib.utils.device import validate_active_sm_count, validate_reserve_sms
from b12x.attention._shared.fused_indexer_scratch import (
    FUSED_MERGE_AUTO,
    FUSED_MERGE_CHOICES,
    FUSED_MERGE_COOPERATIVE,
    FUSED_MERGE_SERIAL,
    _FORCE_LAST_CTA,
    default_fused_ctas_per_group,
    resolve_fused_merge_threshold,
)
from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation._efficiency import (
    capture_autotune_effort,
)
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

from ._mxfp4_tuning import (
    FusedMXFP4Config,
    configuration_values,
    default_fused_config,
    device_compute_capability,
    effective_device_sms,
    is_sm121_device,
    resolve_mxfp4_serial_merge,
    small_output_config,
)

FP8_ROUTE_AUTO = "auto"
FP8_ROUTE_PAGED_FUSED = "paged_fused"
FP8_ROUTE_PAGED_TILED = "paged_tiled"
FP8_ROUTE_PACKED_CONTIGUOUS = "packed_contiguous"
FP8_ROUTE_PREFILL_FUSED = "prefill_fused"
FP8_ROUTE_CHOICES = (
    FP8_ROUTE_AUTO,
    FP8_ROUTE_PAGED_FUSED,
    FP8_ROUTE_PAGED_TILED,
    FP8_ROUTE_PACKED_CONTIGUOUS,
    FP8_ROUTE_PREFILL_FUSED,
)
_SM12X_CAPABILITIES = frozenset({(12, 0), (12, 1)})
_BACKEND = "native"


@dataclass(frozen=True, kw_only=True)
class DsaIndexerQuery:
    source_layout: str
    mode: str
    dtype: str
    kv_dtype: str
    num_q_heads: int
    num_idx_heads: int
    max_q_rows: int
    max_k_rows: int
    top_k: int
    page_size: int
    score_mode: str
    shared_page_table: bool
    max_page_table_width: int
    route: str
    output_physical_slots: bool
    supertile_k: int
    prefill_block_k: int
    reserve_paged_logits: bool
    paged_logits_k_rows: int
    operands: FrozenMapping
    cache_format: str = "fp8"
    max_candidates: int = 0
    candidate_topk_blocks: int = 0
    emit_block_outputs: bool = False
    force_newest: bool = True
    dynamic_force_newest: bool = False
    reserve_sms: int = 0
    active_sm_count: int = 0
    max_kv_len: int = 0
    autotune_effort: str = field(default_factory=capture_autotune_effort)


@dataclass(frozen=True, kw_only=True)
class DsaIndexerConfig:
    backend: str
    fused_merge: str = FUSED_MERGE_AUTO
    mxfp4: FusedMXFP4Config | None = None
    fp8_route: str = FP8_ROUTE_AUTO
    fp8_ctas_per_group: int | None = None

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "DsaIndexerConfig":
        required = {"backend", "fused_merge", "mxfp4"}
        allowed = required | {"fp8_route", "fp8_ctas_per_group"}
        keys = set(payload)
        if not required.issubset(keys) or not keys.issubset(allowed):
            raise ValueError(
                "DSA indexer config requires backend, fused_merge and mxfp4 "
                "(plus optional fp8_route and fp8_ctas_per_group)"
            )
        fused = payload["mxfp4"]
        return cls(
            backend=payload["backend"],
            fused_merge=payload["fused_merge"],
            mxfp4=None if fused is None else FusedMXFP4Config.from_config(fused),
            fp8_route=payload.get("fp8_route", FP8_ROUTE_AUTO),
            fp8_ctas_per_group=payload.get("fp8_ctas_per_group", None),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "fused_merge": self.fused_merge,
            "mxfp4": None if self.mxfp4 is None else self.mxfp4.to_dict(),
            "fp8_route": self.fp8_route,
            "fp8_ctas_per_group": self.fp8_ctas_per_group,
        }


def _encode_query(query: DsaIndexerQuery) -> dict[str, object]:
    if not isinstance(query, DsaIndexerQuery):
        raise TypeError("query must be DsaIndexerQuery")
    return {name: getattr(query, name) for name in DsaIndexerQuery.__dataclass_fields__}


def _encode_config(config: DsaIndexerConfig) -> dict[str, object]:
    if not isinstance(config, DsaIndexerConfig):
        raise TypeError("config must be DsaIndexerConfig")
    return config.to_dict()


def _validate_query(query: DsaIndexerQuery, _device: DeviceIdentity | None) -> None:
    if not isinstance(query, DsaIndexerQuery):
        raise TypeError("query must be DsaIndexerQuery")
    validate_reserve_sms(query.reserve_sms, name="DSA reserve_sms")
    validate_active_sm_count(query.active_sm_count, name="DSA active_sm_count")
    if _device is not None:
        if query.active_sm_count > int(_device.sm_count):
            raise ValueError("DSA active_sm_count exceeds device SM count")
        effective_device_sms(query, _device)
    elif query.active_sm_count > 0:
        effective_device_sms(query, None)
    if query.source_layout not in ("paged", "contiguous"):
        raise ValueError("unsupported DSA source layout")
    if query.mode not in ("decode", "prefill"):
        raise ValueError("unsupported DSA mode")
    if query.route not in (
        "auto",
        "paged_fused",
        "paged_grouped",
        "paged_tiled",
        "packed_contiguous",
        "prefill_fused",
    ):
        raise ValueError("unsupported DSA route")
    if query.page_size <= 0 or query.max_q_rows <= 0 or query.top_k <= 0:
        raise ValueError("DSA capacities must be positive")
    if int(query.max_kv_len) < 0:
        raise ValueError("DSA max_kv_len must be non-negative")
    if not isinstance(query.operands, FrozenMapping):
        raise TypeError("DSA declarations require immutable operand metadata")
    if query.cache_format not in ("fp8", "mxfp4"):
        raise ValueError("unsupported DSA cache format")
    if query.cache_format != "mxfp4":
        if (
            query.emit_block_outputs
            or not query.force_newest
            or query.dynamic_force_newest
        ):
            raise ValueError(
                "FP8 indexer does not support MXFP4 hierarchical block export or newest gating"
            )
        from .fp8_grouped_decode import validate_fp8_grouped_decode_eligibility

        k_desc = query.operands.get("index_k_cache")
        q_desc = query.operands.get("q_fp8")
        validate_fp8_grouped_decode_eligibility(
            route=query.route,
            mode=query.mode,
            shared_page_table=bool(query.shared_page_table),
            has_request_ids=query.operands.get("request_ids") is not None,
            num_heads=int(query.num_q_heads),
            page_size=int(query.page_size),
            topk=int(query.top_k),
            score_mode=str(query.score_mode),
            output_physical_slots=bool(query.output_physical_slots),
            k_cache_row_stride=(
                None
                if k_desc is None or not k_desc.get("strides")
                else int(k_desc["strides"][0])
            ),
            k_cache_alignment=None if k_desc is None else int(k_desc["alignment"]),
            q_fp8_alignment=None if q_desc is None else int(q_desc["alignment"]),
        )
    if query.route == "prefill_fused" and query.cache_format == "fp8":
        from .fp8_prefill_fused import supports_fp8_prefill_fused

        if query.source_layout != "paged":
            raise ValueError("prefill_fused route requires paged source layout")
        k_desc = query.operands.get("index_k_cache")
        q_desc = query.operands.get("q_fp8")
        k_stride = (
            int(k_desc["strides"][0])
            if k_desc is not None and len(k_desc["strides"]) >= 1
            else None
        )
        k_align = None if k_desc is None else int(k_desc["alignment"])
        q_align = None if q_desc is None else int(q_desc["alignment"])
        if not supports_fp8_prefill_fused(
            num_heads=int(query.num_q_heads),
            head_dim=128,
            page_size=int(query.page_size),
            topk=int(query.top_k),
            shared_page_table=bool(query.shared_page_table),
            score_mode=str(query.score_mode),
            k_cache_row_stride=k_stride,
            k_cache_alignment=k_align,
            q_fp8_alignment=q_align,
        ):
            raise ValueError("prefill_fused route is unavailable for this query")
    if query.cache_format == "mxfp4":
        if query.route not in ("auto", "paged_fused"):
            raise ValueError("MXFP4 route must be auto or paged_fused")
        if (
            query.top_k != 512
            or query.page_size % 8
            or not 0 < query.max_k_rows < 2**31
        ):
            raise ValueError(
                "MXFP4 requires logical top-k=512 and a positive page size"
            )
        if query.num_q_heads <= 0 or query.num_q_heads > 64 or 64 % query.num_q_heads:
            raise ValueError("MXFP4 index heads must divide 64")
        if (
            not 0 <= query.max_candidates <= 16384
            or query.candidate_topk_blocks not in (0, 2048)
        ):
            raise ValueError("unsupported MXFP4 candidate capacity")
        if query.max_candidates and query.candidate_topk_blocks:
            raise ValueError("MXFP4 source and reindex candidates are exclusive")
        if not query.candidate_topk_blocks and (
            query.emit_block_outputs
            or not query.force_newest
            or query.dynamic_force_newest
        ):
            raise ValueError(
                "emit_block_outputs, force_newest=False, and dynamic_force_newest require candidate_topk_blocks > 0"
            )
        if not query.force_newest and query.dynamic_force_newest:
            raise ValueError(
                "dynamic_force_newest cannot be combined with force_newest=False"
            )


def _requires_multiquery_dense(query: DsaIndexerQuery) -> bool:
    """Return True when a dense MXFP4 query requires the multi-query path.

    Explicit ``request_ids`` / ``query_start_loc`` mappings or compact
    request-indexed page tables (``1 < pt_rows != max_q_rows``) cannot run on
    the single-query ``DSAFusedIndexerKernel``; tuning and validation must stay
    within the canonical ``default_fused_config(..., ctas_per_row=...)`` space
    that dispatches to ``MultiQueryFusedMXFP4``.
    """
    if (
        query.cache_format != "mxfp4"
        or query.candidate_topk_blocks
        or query.max_candidates
    ):
        return False
    if query.max_q_rows < 2 or query.max_page_table_width * query.page_size <= 512:
        return False
    if (
        query.operands.get("request_ids") is not None
        or query.operands.get("query_start_loc") is not None
    ):
        return True
    pt = query.operands.get("page_table")
    if pt is not None:
        pt_rows = int(pt["shape"][0])
        pt_strides = pt.get("strides")
        if (
            pt_rows != 1
            and (pt_strides is None or int(pt_strides[0]) != 0)
            and pt_rows != query.max_q_rows
        ):
            return True
    return False


def _fp8_paged_fused_kernel_supported(query: DsaIndexerQuery) -> bool:
    """Return whether the FP8 fused decode kernel can structurally run this query."""
    if (
        query.cache_format != "fp8"
        or query.source_layout != "paged"
        or query.shared_page_table
        or query.mode == "prefill"
        or query.operands.get("request_ids") is not None
        or query.score_mode != "dsa"
        or int(query.page_size) != 64
        or os.getenv("B12X_FUSED_INDEXER", "1") == "0"
    ):
        return False
    from .fused_indexer import supports_fused_indexer
    from .kernel import _num_q_head_tiles

    return supports_fused_indexer(
        topk=query.top_k,
        num_rows=query.max_q_rows,
        width=query.max_page_table_width * query.page_size,
    ) and _num_q_head_tiles(query.num_q_heads) in (1, 2, 4)


def _fp8_paged_fused_supported(
    query: DsaIndexerQuery, device: DeviceIdentity | None
) -> bool:
    return device_compute_capability(
        device
    ) in _SM12X_CAPABILITIES and _fp8_paged_fused_kernel_supported(query)


def _descriptor_is_contiguous(shape: object, strides: object) -> bool:
    if not isinstance(shape, (tuple, list)) or not isinstance(strides, (tuple, list)):
        return False
    if len(shape) != len(strides):
        return False
    dims = [int(dim) for dim in shape]
    stride_vals = [int(stride) for stride in strides]
    if any(dim == 0 for dim in dims):
        return True
    expected = 1
    for dim, stride in zip(reversed(dims), reversed(stride_vals), strict=True):
        if dim > 1:
            if stride != expected:
                return False
            expected *= dim
    return True


def _fp8_prefill_fused_kernel_supported(query: DsaIndexerQuery) -> bool:
    """Return whether the FP8 fused prefill kernel can structurally run this query."""
    if (
        query.cache_format != "fp8"
        or query.source_layout != "paged"
        or not (query.shared_page_table or query.mode == "prefill")
        or query.operands.get("request_ids") is not None
    ):
        return False
    w_desc = query.operands.get("query_weights")
    if w_desc is not None:
        if str(w_desc.get("dtype", "")) not in ("float32", "bfloat16"):
            return False
        w_shape = w_desc.get("shape")
        w_strides = w_desc.get("strides")
        if w_shape is None or w_strides is None:
            return False
        if len(w_shape) == 3 and int(w_shape[2]) == 1:
            if not _descriptor_is_contiguous(w_shape[:2], w_strides[:2]):
                return False
        elif len(w_shape) == 2:
            if not _descriptor_is_contiguous(w_shape, w_strides):
                return False
        else:
            return False
    q_desc = query.operands.get("q_fp8")
    if q_desc is not None:
        if str(q_desc.get("dtype", "")) not in ("", "float8_e4m3fn"):
            return False
        q_shape = q_desc.get("shape")
        q_strides = q_desc.get("strides")
        if (
            q_shape is None
            or q_strides is None
            or len(q_shape) != 3
            or not _descriptor_is_contiguous(q_shape, q_strides)
        ):
            return False
    from .fp8_prefill_fused import supports_fp8_prefill_fused

    k_desc = query.operands.get("index_k_cache")
    k_stride = (
        int(k_desc["strides"][0])
        if k_desc is not None and len(k_desc.get("strides", ())) >= 1
        else None
    )
    k_align = None if k_desc is None else int(k_desc["alignment"])
    q_align = None if q_desc is None else int(q_desc["alignment"])
    return supports_fp8_prefill_fused(
        num_heads=int(query.num_q_heads),
        head_dim=128,
        page_size=int(query.page_size),
        topk=int(query.top_k),
        shared_page_table=bool(query.shared_page_table),
        score_mode=str(query.score_mode),
        k_cache_row_stride=k_stride,
        k_cache_alignment=k_align,
        q_fp8_alignment=q_align,
    )


def _fp8_packed_contiguous_weights_supported(query: DsaIndexerQuery) -> bool:
    """Return whether declared query_weights dtype is supported by packed_contiguous."""
    w_desc = query.operands.get("query_weights")
    if w_desc is None:
        return True
    return str(w_desc.get("dtype", "")) in ("", "float32")


def _fp8_prefill_fused_supported(
    query: DsaIndexerQuery, device: DeviceIdentity | None
) -> bool:
    return device_compute_capability(
        device
    ) in _SM12X_CAPABILITIES and _fp8_prefill_fused_kernel_supported(query)


def _resolve_fp8_effective_route(
    query: DsaIndexerQuery,
    config: DsaIndexerConfig,
    device: DeviceIdentity | None,
) -> str:
    if config.fp8_route != FP8_ROUTE_AUTO:
        return config.fp8_route
    if query.route != "auto":
        return query.route
    if query.operands.get("request_ids") is not None:
        return "paged_grouped"
    cap = device_compute_capability(device)
    if query.shared_page_table or query.mode == "prefill":
        from .fp8_prefill_fused import resolve_fp8_prefill_fused_auto

        k_desc = query.operands.get("index_k_cache")
        q_desc = query.operands.get("q_fp8")
        k_stride = (
            int(k_desc["strides"][0])
            if k_desc is not None and len(k_desc.get("strides", ())) >= 1
            else None
        )
        k_align = None if k_desc is None else int(k_desc["alignment"])
        q_align = None if q_desc is None else int(q_desc["alignment"])
        if resolve_fp8_prefill_fused_auto(
            num_heads=int(query.num_q_heads),
            head_dim=128,
            page_size=int(query.page_size),
            topk=int(query.top_k),
            max_q_rows=int(query.max_q_rows),
            max_width_tokens=int(query.max_page_table_width) * int(query.page_size),
            shared_page_table=bool(query.shared_page_table),
            compute_capability=cap,
            score_mode=str(query.score_mode),
            k_cache_row_stride=k_stride,
            k_cache_alignment=k_align,
            q_fp8_alignment=q_align,
        ):
            return FP8_ROUTE_PREFILL_FUSED
        return FP8_ROUTE_PACKED_CONTIGUOUS
    if os.getenv("B12X_FUSED_INDEXER", "1") != "0":
        from .fused_indexer import resolve_fused_indexer_path
        from .kernel import _num_q_head_tiles

        if resolve_fused_indexer_path(
            topk=query.top_k,
            num_rows=query.max_q_rows,
            width=query.max_page_table_width * query.page_size,
            num_heads=query.num_q_heads,
            compute_capability=cap,
        ) and _num_q_head_tiles(query.num_q_heads) in (1, 2, 4):
            return FP8_ROUTE_PAGED_FUSED
    return FP8_ROUTE_PAGED_TILED


def _fp8_default_ctas_per_group(
    query: DsaIndexerQuery, device: DeviceIdentity | None
) -> int:
    if device is None and query.active_sm_count == 0:
        return 1
    eff_sms = effective_device_sms(query, device)
    return default_fused_ctas_per_group(
        num_rows=query.max_q_rows,
        max_pages=query.max_page_table_width,
        num_sms=eff_sms,
    )


def _validate_config(query, config: DsaIndexerConfig, _device) -> None:
    if not isinstance(config, DsaIndexerConfig):
        raise TypeError("config must be DsaIndexerConfig")
    if config.backend != _BACKEND:
        raise ValueError(
            f"unsupported attention.dsa_indexer backend {config.backend!r}"
        )
    if config.fused_merge not in FUSED_MERGE_CHOICES:
        raise ValueError(f"unsupported fused_merge {config.fused_merge!r}")
    if (
        not isinstance(config.fp8_route, str)
        or config.fp8_route not in FP8_ROUTE_CHOICES
    ):
        raise ValueError(f"unsupported fp8_route {config.fp8_route!r}")
    if config.fp8_ctas_per_group is not None and (
        type(config.fp8_ctas_per_group) is not int or config.fp8_ctas_per_group <= 0
    ):
        raise ValueError("fp8_ctas_per_group must be None or a positive integer")

    if query.cache_format == "mxfp4":
        if config.fp8_route != FP8_ROUTE_AUTO or config.fp8_ctas_per_group is not None:
            raise ValueError("FP8 route and CTA overrides require the FP8 cache recipe")
        if not isinstance(config.mxfp4, FusedMXFP4Config):
            raise ValueError("MXFP4 requires a fused configuration")
        fused = config.mxfp4
        eff_sms = effective_device_sms(query, _device)
        serial = resolve_mxfp4_serial_merge(query, config, eff_sms)
        if query.candidate_topk_blocks and (
            config.fused_merge != FUSED_MERGE_AUTO
            or fused
            != FusedMXFP4Config(
                ctas_per_row=fused.ctas_per_row,
                mxfp4_mq_q_tile=fused.mxfp4_mq_q_tile,
            )
        ):
            raise ValueError("hierarchical MXFP4 supports only CTA configuration")
        if _requires_multiquery_dense(query) and (
            config.fused_merge != FUSED_MERGE_AUTO
            or replace(fused, mxfp4_mq_q_tile=0)
            != default_fused_config(query, _device, ctas_per_row=fused.ctas_per_row)
        ):
            raise ValueError(
                "explicit request-mapped dense MXFP4 supports only canonical multi-query CTA configurations"
            )
        width = query.max_candidates or query.max_page_table_width * query.page_size
        if fused.mxfp4_mq_q_tile != 0:
            min_q_tile_rows = (
                16 * eff_sms + 1 if fused.mxfp4_mq_q_tile in (8, 9, 10, 11) else 3072
            )
            from ._mxfp4_preparation import (
                _multiquery_dense_spec,
                _multiquery_hierarchical_spec,
            )

            mq_spec = (
                _multiquery_hierarchical_spec(query, config, _device, sms=eff_sms)
                if query.candidate_topk_blocks
                else _multiquery_dense_spec(query, config, _device, sms=eff_sms)
            )
            if (
                config.fused_merge != FUSED_MERGE_AUTO
                or query.max_q_rows < min_q_tile_rows
                or query.num_q_heads > 32
                or query.max_candidates
                or width <= 512
                or replace(fused, mxfp4_mq_q_tile=0)
                != default_fused_config(query, _device, ctas_per_row=fused.ctas_per_row)
                or mq_spec is None
            ):
                raise ValueError(
                    "mxfp4_mq_q_tile override (8..14) requires eligible wide multiquery prefill "
                    f"(max_q_rows >= {min_q_tile_rows}, num_q_heads <= 32, canonical multiquery config)"
                )
        if fused.mxfp4_small_output and (
            config.fused_merge != FUSED_MERGE_AUTO
            or fused
            != small_output_config(
                width,
                aligned_q=fused.mxfp4_aligned_q,
                ordered_output=fused.ordered_output,
            )
        ):
            raise ValueError(
                "small-output MXFP4 requires canonical fixed geometry and neutral streaming options"
            )
        if fused.grid_layout == "row_major" and (
            query.max_q_rows > 65535 or fused.ctas_per_row > 2**31 - 1
        ):
            raise ValueError("row-major MXFP4 grid exceeds CUDA dimension limits")
        if fused.grid_layout == "slice_major" and (
            fused.ctas_per_row > 65535 or query.max_q_rows > 2**31 - 1
        ):
            raise ValueError("slice-major MXFP4 grid exceeds CUDA dimension limits")
        if (
            fused.grid_layout == "flat"
            and query.max_q_rows * fused.ctas_per_row > 2**31 - 1
        ):
            raise ValueError("flat MXFP4 grid exceeds CUDA dimension limits")
        if fused.mxfp4_merge_bits == 16 and (serial or fused.ctas_per_row == 1):
            raise ValueError("16-bit MXFP4 merge requires a cooperative multi-CTA grid")
        if fused.mxfp4_merge_bits == 8 and (
            fused.mxfp4_histogram_count_bits != 16 or fused.mxfp4_histogram_bitmap
        ):
            raise ValueError(
                "cooperative histogram policies require 16-bit MXFP4 merge"
            )
        if fused.mxfp4_serial_state_words == 2 and not serial:
            raise ValueError("compact MXFP4 state requires a statically serial grid")
        if fused.mxfp4_aligned_q and any(
            query.operands.get(name) is None or query.operands[name]["alignment"] < 4
            for name in ("q_mxfp4", "q_scales")
        ):
            raise ValueError(
                "aligned MXFP4 loads require declared four-byte Q and scale alignment"
            )
        if fused.vector_output_pairs and (
            query.max_k_rows > 65536
            or any(
                query.operands.get(name) is None
                or query.operands[name]["alignment"] < 8
                for name in ("output_indices", "output_scores")
            )
        ):
            raise ValueError(
                "paired output stores require eight-byte outputs and bounded positions"
            )
        if fused.mxfp4_partition_count != 1 and query.num_q_heads != 32:
            raise ValueError("private MXFP4 partitions require 32 query heads")
        if fused.mxfp4_small_output and (width > 512 or fused.ctas_per_row != 1):
            raise ValueError(
                "small MXFP4 output requires one CTA and capacity at most512"
            )
        if fused.ctas_per_row > max(1, (width + 511) // 512):
            raise ValueError("MXFP4 CTA count exceeds score tiles")
        if not query.candidate_topk_blocks:
            from ._mxfp4_preparation import _kernel

            _kernel(query, config, _device, sms=eff_sms)
    else:
        if config.mxfp4 is not None:
            raise ValueError(
                "MXFP4 fused configuration requires the MXFP4 cache recipe"
            )
        if config.fp8_route != FP8_ROUTE_AUTO:
            if query.source_layout != "paged":
                raise ValueError("fp8_route override requires paged source layout")
            if query.route != "auto" and config.fp8_route != query.route:
                raise ValueError(
                    f"fp8_route {config.fp8_route!r} conflicts with declared route {query.route!r}"
                )
            if query.operands.get("request_ids") is not None:
                raise ValueError(
                    "fp8_route override is incompatible with grouped request_ids decode"
                )
            cap = device_compute_capability(_device)
            if config.fp8_route == FP8_ROUTE_PAGED_FUSED:
                if _device is not None and cap not in _SM12X_CAPABILITIES:
                    raise ValueError(
                        "paged_fused fp8_route requires an SM120 or SM121 device"
                    )
                if not _fp8_paged_fused_kernel_supported(query):
                    raise ValueError(
                        "paged_fused fp8_route is unavailable for this query"
                    )
            elif config.fp8_route == FP8_ROUTE_PAGED_TILED:
                if query.shared_page_table or query.mode == "prefill":
                    raise ValueError("paged_tiled fp8_route is decode-only")
            elif config.fp8_route == FP8_ROUTE_PACKED_CONTIGUOUS:
                if not (query.shared_page_table or query.mode == "prefill"):
                    raise ValueError("packed_contiguous fp8_route is prefill-only")
            elif config.fp8_route == FP8_ROUTE_PREFILL_FUSED:
                if _device is not None and cap not in _SM12X_CAPABILITIES:
                    raise ValueError(
                        "prefill_fused fp8_route requires an SM120 or SM121 device"
                    )
                if not _fp8_prefill_fused_kernel_supported(query):
                    raise ValueError(
                        "prefill_fused fp8_route is unavailable for this query"
                    )
        if (
            query.route in (FP8_ROUTE_PAGED_FUSED, FP8_ROUTE_PREFILL_FUSED)
            and _device is not None
            and device_compute_capability(_device) not in _SM12X_CAPABILITIES
        ):
            raise ValueError(f"{query.route} route requires an SM120 or SM121 device")
        eff_route = _resolve_fp8_effective_route(query, config, _device)
        if (
            eff_route == FP8_ROUTE_PACKED_CONTIGUOUS
            and not _fp8_packed_contiguous_weights_supported(query)
        ):
            raise ValueError(
                "packed_contiguous fp8_route requires float32 query_weights"
            )
        if config.fp8_ctas_per_group is not None:
            if (
                _device is not None
                and device_compute_capability(_device) not in _SM12X_CAPABILITIES
            ):
                raise ValueError("fp8_ctas_per_group requires an SM120 or SM121 device")
            if eff_route != FP8_ROUTE_PAGED_FUSED:
                raise ValueError(
                    "fp8_ctas_per_group requires the paged_fused FP8 route"
                )
            if config.fp8_ctas_per_group > query.max_page_table_width:
                raise ValueError("fp8_ctas_per_group exceeds max_page_table_width")
            if (
                query.max_q_rows * config.fp8_ctas_per_group > 2**31 - 1
                or config.fp8_ctas_per_group * query.top_k >= 2**31
                or (
                    config.fp8_ctas_per_group > 1
                    and query.max_q_rows * config.fp8_ctas_per_group * query.top_k
                    > 2**31 - 1
                )
            ):
                raise ValueError(
                    "fp8_ctas_per_group exceeds CUDA launch or pack bounds"
                )
            if _device is not None or query.active_sm_count > 0:
                eff_sms = effective_device_sms(query, _device)
                if (
                    config.fused_merge == FUSED_MERGE_COOPERATIVE
                    and config.fp8_ctas_per_group > 1
                    and query.max_q_rows * config.fp8_ctas_per_group > eff_sms
                ):
                    raise ValueError(
                        "cooperative FP8 fused merge exceeds active SM resident capacity"
                    )


def _default(query, device) -> DsaIndexerConfig:
    fp8_route = FP8_ROUTE_AUTO
    if (
        query.cache_format == "fp8"
        and query.route == "auto"
        and _fp8_prefill_fused_supported(query, device)
        and not _fp8_packed_contiguous_weights_supported(query)
    ):
        fp8_route = FP8_ROUTE_PREFILL_FUSED
    return DsaIndexerConfig(
        backend=_BACKEND,
        mxfp4=default_fused_config(query, device)
        if query.cache_format == "mxfp4"
        else None,
        fp8_route=fp8_route,
    )


def _equivalence(query, device, config):
    if query.cache_format == "mxfp4":
        eff_sms = effective_device_sms(query, device)
        serial = (
            config.fused_merge == "serial"
            or query.max_q_rows * config.mxfp4.ctas_per_row
            > eff_sms * config.mxfp4.mxfp4_coop_residency
        )
        if query.candidate_topk_blocks:
            return {
                "hierarchical_ctas": config.mxfp4.ctas_per_row,
                "mxfp4_mq_q_tile": config.mxfp4.mxfp4_mq_q_tile,
            }
        return FrozenMapping(
            {
                "merge": "serial" if serial else "cooperative",
                "mxfp4": config.mxfp4.to_dict(),
            }
        )
    eff_route = _resolve_fp8_effective_route(query, config, device)
    if eff_route != FP8_ROUTE_PAGED_FUSED:
        return FrozenMapping({"fp8_route": eff_route})

    ctas = (
        int(config.fp8_ctas_per_group)
        if config.fp8_ctas_per_group is not None
        else _fp8_default_ctas_per_group(query, device)
    )
    eff_sms = (
        effective_device_sms(query, device)
        if device is not None or query.active_sm_count > 0
        else 0
    )
    oversubscribed = eff_sms > 0 and ctas > 1 and query.max_q_rows * ctas > eff_sms
    merge_threshold = (
        _FORCE_LAST_CTA
        if oversubscribed
        else resolve_fused_merge_threshold(
            config.fused_merge,
            ctas_per_group=ctas,
            num_heads=query.num_q_heads,
            topk=query.top_k,
        )
    )
    return FrozenMapping(
        {
            "fp8_route": eff_route,
            "fp8_ctas_per_group": ctas,
            "merge_threshold": merge_threshold,
        }
    )


_MAX_PREFILL_PARTIAL_SCRATCH_BYTES = 128 * 1024 * 1024


def _partial_bytes_per_cta(query, device=None) -> int:
    from ._mxfp4_preparation import _multiquery_hierarchical_eligible

    rows = query.max_q_rows
    if query.candidate_topk_blocks:
        if _multiquery_hierarchical_eligible(query, device):
            return rows * (512 * 6 + 4)
        return rows * (2560 * 8 + 8)
    return rows * 512 * 8


def _parameters(query, device):
    choices = (None,)
    if query.cache_format == "mxfp4":
        from ._mxfp4_tuning import (
            default_ctas,
            multiquery_ctas,
            multiquery_q_tile,
            query_tuning_width,
        )

        eff_sms = effective_device_sms(query, device)
        width = query.max_candidates or query.max_page_table_width * query.page_size
        tuning_width = query_tuning_width(query)
        tiles = max(1, (width + 511) // 512)
        def_c = default_ctas(query.max_q_rows, tuning_width, eff_sms)
        requires_mq_dense = _requires_multiquery_dense(query)
        cta_values = configuration_values(query, device, sms=eff_sms)
        if requires_mq_dense:
            from ._mxfp4_preparation import _query_num_requests, _query_request_aligned

            num_req = _query_num_requests(query)
            req_aligned = _query_request_aligned(query)
            mq_qt = multiquery_q_tile(
                query.max_q_rows,
                query.num_q_heads,
                width=tuning_width,
                sms=eff_sms,
                num_requests=num_req,
                request_aligned=req_aligned,
                compute_capability=device_compute_capability(device),
            )
            mq_cap = multiquery_ctas(
                query.max_q_rows,
                tuning_width,
                eff_sms,
                mq_qt,
                num_groups=num_req if req_aligned and mq_qt <= 6 else None,
            )
            max_c = (
                1
                if mq_cap == 1
                else (max(mq_cap, 4) if query.max_q_rows >= 512 else mq_cap)
            )
            cta_values = tuple(c for c in cta_values if c == def_c or c <= max_c)
        elif query.max_q_rows >= 512 and not query.max_candidates:
            mq_qt = multiquery_q_tile(
                query.max_q_rows,
                query.num_q_heads,
                width=tuning_width,
                hierarchical=bool(query.candidate_topk_blocks),
                sms=eff_sms,
                compute_capability=device_compute_capability(device),
            )
            mq_cap = multiquery_ctas(
                query.max_q_rows,
                tuning_width,
                eff_sms,
                mq_qt,
                hierarchical=bool(query.candidate_topk_blocks),
            )
            if mq_cap == 1:
                cta_values = tuple(sorted({1, def_c}))
            else:
                prefill_splits = tuple(c for c in (1, 2, 4, 8) if c <= tiles)
                cta_values = tuple(
                    sorted({def_c, *prefill_splits, *(c for c in cta_values if c <= 8)})
                )
        max_scratch_ctas = max(
            1,
            _MAX_PREFILL_PARTIAL_SCRATCH_BYTES // _partial_bytes_per_cta(query, device),
        )
        cta_values = tuple(
            c for c in cta_values if c in (1, def_c) or c <= max_scratch_ctas
        )
        configs = []
        for ctas in cta_values:
            base = default_fused_config(query, device, ctas_per_row=ctas, sms=eff_sms)
            if query.candidate_topk_blocks or requires_mq_dense:
                configs.append(FrozenMapping(base.to_dict()))
                continue
            for schedule in ("contiguous", "cyclic") if ctas > 1 else ("contiguous",):
                grids = (
                    ("flat", "row_major", "slice_major")
                    if query.max_q_rows <= 65535
                    and ctas <= 65535
                    and query.max_q_rows * ctas <= 2**31 - 1
                    else (base.grid_layout,)
                )
                for grid in grids:
                    configs.append(
                        FrozenMapping(
                            replace(
                                base, tile_schedule=schedule, grid_layout=grid
                            ).to_dict()
                        )
                    )
        if not query.candidate_topk_blocks and not requires_mq_dense:
            base = default_fused_config(query, device, ctas_per_row=def_c, sms=eff_sms)
            variants = [
                replace(base, mxfp4_warp_weights=not base.mxfp4_warp_weights),
                replace(base, mxfp4_query_offset_mode=1),
                replace(base, mxfp4_query_offset_mode=2),
                replace(base, ordered_output=False, vector_output_pairs=False),
            ]
            if query.max_candidates:
                variants.append(replace(base, mxfp4_unsigned_candidate_pages=True))
            if base.ctas_per_row > 1:
                variants.append(replace(base, state_reset_pdl=False))
                if query.max_q_rows * base.ctas_per_row <= eff_sms:
                    variants.append(
                        replace(
                            base, mxfp4_merge_bits=16, mxfp4_histogram_count_bits=32
                        )
                    )
                    if base.ctas_per_row * 512 <= 8192:
                        variants.extend(
                            (
                                replace(base, mxfp4_merge_bits=16),
                                replace(
                                    base,
                                    mxfp4_merge_bits=16,
                                    mxfp4_histogram_bitmap=True,
                                ),
                            )
                        )
            if base.mxfp4_serial_state_words == 2:
                variants.append(replace(base, mxfp4_serial_state_words=8968))
            if base.mxfp4_aligned_q:
                variants.append(replace(base, mxfp4_aligned_q=False))
            if query.max_k_rows <= 65536 and all(
                query.operands.get(name) is not None
                and query.operands[name]["alignment"] >= 8
                for name in ("output_indices", "output_scores")
            ):
                variants.append(replace(base, vector_output_pairs=True))
            if query.num_q_heads == 32:
                for partitions in (2, 4):
                    for batch in (1, 2):
                        for cutoff in (
                            ("local",)
                            if partitions == 2
                            else ("local", "shared", "shared_compact")
                        ):
                            variants.append(
                                replace(
                                    base,
                                    tile_schedule="contiguous",
                                    mxfp4_partition_count=partitions,
                                    mxfp4_score_batch_tiles=batch,
                                    mxfp4_cutoff_strategy=cutoff,
                                )
                            )
            if (
                base.ctas_per_row == 1
                and (query.max_candidates or query.max_k_rows) <= 512
            ):
                variants.append(
                    small_output_config(
                        query.max_candidates or query.max_k_rows,
                        aligned_q=base.mxfp4_aligned_q,
                    )
                )
            for passes in (1, 2, 4):
                variants.append(
                    replace(base, mxfp4_threads=512, mxfp4_score_passes=passes)
                )
                variants.append(
                    replace(
                        base,
                        mxfp4_threads=512,
                        mxfp4_score_passes=passes,
                        mxfp4_compact_shared=True,
                    )
                )
            for ctas in cta_values:
                if eff_sms < query.max_q_rows * ctas <= eff_sms * 2:
                    variants.append(
                        replace(
                            default_fused_config(
                                query, device, ctas_per_row=ctas, sms=eff_sms
                            ),
                            mxfp4_threads=512,
                            mxfp4_compact_shared=True,
                            mxfp4_coop_residency=2,
                            mxfp4_score_passes=2,
                            mxfp4_serial_state_words=8968,
                        )
                    )
            if is_sm121_device(device):
                sm121_default = default_fused_config(query, device, sms=eff_sms)
                if sm121_default != base:
                    variants.append(sm121_default)
            configs.extend(FrozenMapping(config.to_dict()) for config in variants)
        if (
            query.num_q_heads <= 32
            and not query.max_candidates
            and width > 512
            and query.max_q_rows > 16 * eff_sms
        ):
            from ._mxfp4_preparation import (
                _multiquery_dense_spec,
                _multiquery_hierarchical_spec,
            )

            base = default_fused_config(query, device, sms=eff_sms)
            base_cfg = DsaIndexerConfig(
                backend=_BACKEND, fused_merge=FUSED_MERGE_AUTO, mxfp4=base
            )
            mq_spec = (
                _multiquery_hierarchical_spec(query, base_cfg, device, sms=eff_sms)
                if query.candidate_topk_blocks
                else _multiquery_dense_spec(query, base_cfg, device, sms=eff_sms)
            )
            default_qt = None if mq_spec is None else mq_spec[0]
            if default_qt is not None:
                for q_tile in (8, 9, 10, 11):
                    if q_tile != default_qt:
                        configs.append(
                            FrozenMapping(
                                replace(base, mxfp4_mq_q_tile=q_tile).to_dict()
                            )
                        )
        choices = tuple(dict.fromkeys(configs))

    def proven_variants(p):
        # Sixteen-bit merges, two-way partitions, batched score tiles, compact
        # shared cutoffs, four score passes and unordered output never came
        # within 2% of a winner; the audit still races them.
        fused = p["mxfp4"]
        return fused is None or (
            fused["mxfp4_merge_bits"] == 8
            and fused["mxfp4_partition_count"] != 2
            and fused["mxfp4_score_batch_tiles"] == 1
            and fused["mxfp4_cutoff_strategy"] != "shared_compact"
            and fused["mxfp4_score_passes"] != 4
            and fused["ordered_output"]
        )

    eff_preds: list = [proven_variants]
    if query.cache_format == "mxfp4" and not is_sm121_device(device):
        multi_grid = len({c["ctas_per_row"] for c in choices if c is not None}) > 1

        def _base_grid_layout(ctas: int) -> str:
            if query.max_q_rows <= 65535:
                return "row_major"
            if ctas <= 65535:
                return "slice_major"
            return "flat"

        def compact_variants(p):
            fused = p["mxfp4"]
            if fused is None or fused["mxfp4_small_output"]:
                return True
            ctas = fused["ctas_per_row"]
            base_grid = _base_grid_layout(ctas)
            if fused["grid_layout"] == "slice_major" and base_grid != "slice_major":
                return False
            if multi_grid and ctas != def_c and fused["grid_layout"] != base_grid:
                return False
            if fused["mxfp4_query_offset_mode"] in (1, 2):
                return False
            if fused["mxfp4_warp_weights"]:
                return False
            if fused["mxfp4_partition_count"] == 4:
                return False
            if fused["mxfp4_cutoff_strategy"] == "shared":
                return False
            if fused["mxfp4_threads"] == 512 and fused["mxfp4_coop_residency"] == 1:
                return False
            return True

        if any(
            proven_variants({"mxfp4": c}) and compact_variants({"mxfp4": c})
            for c in choices
        ):
            eff_preds.append(compact_variants)

    fp8_route_values: tuple[str, ...] = (FP8_ROUTE_AUTO,)
    fp8_cta_values: tuple[int | None, ...] = (None,)
    predicates: tuple = ()
    if query.cache_format == "fp8" and query.route == "auto":
        if _fp8_paged_fused_supported(query, device):
            default_c = _fp8_default_ctas_per_group(query, device)
            eff_sms = effective_device_sms(query, device)
            max_pages = max(1, int(query.max_page_table_width))
            if query.max_q_rows >= eff_sms:
                raw_rungs = (1,)
            else:
                raw_rungs = (
                    default_c,
                    max(1, default_c // 2),
                    min(max_pages, default_c * 2),
                )
            rungs = tuple(
                c
                for c in sorted(set(raw_rungs))
                if query.max_q_rows * c <= 2**31 - 1
                and c * query.top_k < 2**31
                and (c == 1 or query.max_q_rows * c * query.top_k <= 2**31 - 1)
            )
            fp8_route_values = (
                FP8_ROUTE_AUTO,
                FP8_ROUTE_PAGED_FUSED,
                FP8_ROUTE_PAGED_TILED,
            )
            fp8_cta_values = (None, *rungs)
            predicates = (
                lambda p: (p["fp8_ctas_per_group"] is None)
                if p["fp8_route"] != FP8_ROUTE_PAGED_FUSED
                else (p["fp8_ctas_per_group"] is not None),
            )
        elif _fp8_prefill_fused_supported(query, device):
            if _fp8_packed_contiguous_weights_supported(query):
                fp8_route_values = (
                    FP8_ROUTE_AUTO,
                    FP8_ROUTE_PACKED_CONTIGUOUS,
                    FP8_ROUTE_PREFILL_FUSED,
                )
            else:
                fp8_route_values = (FP8_ROUTE_PREFILL_FUSED,)

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": (_BACKEND,),
            "fused_merge": (FUSED_MERGE_AUTO,),
            "mxfp4": choices,
            "fp8_route": fp8_route_values,
            "fp8_ctas_per_group": fp8_cta_values,
        },
        predicates=predicates,
        efficiency_predicates=tuple(eff_preds),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="attention.dsa_indexer",
    query_schema_version=26,
    config_schema_version=26,
    query_fields=frozenset(DsaIndexerQuery.__dataclass_fields__),
    config_fields=frozenset(DsaIndexerConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=_encode_config,
    decode_config=DsaIndexerConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default,
    knobs=(
        Knob(name="backend", values=(_BACKEND,), binding=ParameterBinding.COMPILE),
        Knob(name="fused_merge", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="mxfp4", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="fp8_route", values=None, binding=ParameterBinding.COMPILE),
        Knob(name="fp8_ctas_per_group", values=None, binding=ParameterBinding.COMPILE),
    ),
    candidate_contract_version=20,
    equivalence_key=_equivalence,
    parameters=_parameters,
    materialize=lambda query, device, choice: DsaIndexerConfig.from_config(choice),
)

__all__ = [
    "DsaIndexerConfig",
    "DsaIndexerQuery",
    "TUNING",
    "FP8_ROUTE_AUTO",
    "FP8_ROUTE_CHOICES",
    "FP8_ROUTE_PACKED_CONTIGUOUS",
    "FP8_ROUTE_PAGED_FUSED",
    "FP8_ROUTE_PAGED_TILED",
    "FP8_ROUTE_PREFILL_FUSED",
    "FUSED_MERGE_AUTO",
    "FUSED_MERGE_CHOICES",
    "FUSED_MERGE_COOPERATIVE",
    "FUSED_MERGE_SERIAL",
]
