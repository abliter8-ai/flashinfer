"""Concrete constructor choices for fused MXFP4 DSA indexing."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from b12x._lib.utils.device import effective_cooperative_sms


@dataclass(frozen=True, kw_only=True)
class FusedMXFP4Config:
    ctas_per_row: int
    tile_schedule: str = "contiguous"
    grid_layout: str = "flat"
    ordered_output: bool = True
    state_reset_pdl: bool = False
    vector_output_pairs: bool = False
    mxfp4_warp_weights: bool = False
    mxfp4_aligned_q: bool = False
    mxfp4_query_offset_mode: int = 0
    mxfp4_unsigned_candidate_pages: bool = False
    mxfp4_merge_bits: int = 8
    mxfp4_histogram_count_bits: int = 16
    mxfp4_histogram_bitmap: bool = False
    mxfp4_serial_state_words: int = 8968
    mxfp4_small_output: bool = False
    mxfp4_partition_count: int = 1
    mxfp4_score_batch_tiles: int = 1
    mxfp4_cutoff_strategy: str = "local"
    mxfp4_threads: int = 1024
    mxfp4_score_passes: int = 1
    mxfp4_coop_residency: int = 1
    mxfp4_compact_shared: bool = False
    mxfp4_mq_q_tile: int = 0

    def __post_init__(self):
        if type(self.ctas_per_row) is not int or self.ctas_per_row <= 0:
            raise ValueError("ctas_per_row must be a positive integer")
        if self.tile_schedule not in ("contiguous", "cyclic"):
            raise ValueError("tile_schedule must be contiguous or cyclic")
        if self.grid_layout not in ("flat", "row_major", "slice_major"):
            raise ValueError("grid_layout must be flat, row_major, or slice_major")
        for name in (
            "mxfp4_small_output",
            "mxfp4_compact_shared",
            "ordered_output",
            "state_reset_pdl",
            "vector_output_pairs",
            "mxfp4_warp_weights",
            "mxfp4_aligned_q",
            "mxfp4_unsigned_candidate_pages",
            "mxfp4_histogram_bitmap",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        for name, values in (
            ("mxfp4_threads", (512, 1024)),
            ("mxfp4_coop_residency", (1, 2)),
            ("mxfp4_partition_count", (1, 2, 4)),
            ("mxfp4_score_batch_tiles", (1, 2)),
            ("mxfp4_query_offset_mode", (0, 1, 2)),
            ("mxfp4_merge_bits", (8, 16)),
            ("mxfp4_histogram_count_bits", (16, 32)),
            ("mxfp4_serial_state_words", (2, 8968)),
            ("mxfp4_mq_q_tile", (0, 8, 9, 10, 11, 12, 13, 14)),
        ):
            if (
                type(getattr(self, name)) is not int
                or getattr(self, name) not in values
            ):
                raise ValueError(f"unsupported {name}")
        if (
            type(self.mxfp4_score_passes) is not int
            or not 1 <= self.mxfp4_score_passes <= 3072 // self.mxfp4_threads
        ):
            raise ValueError("MXFP4 score passes exceed carry append capacity")
        if self.mxfp4_cutoff_strategy not in ("local", "shared", "shared_compact"):
            raise ValueError("unsupported MXFP4 cutoff strategy")
        if self.mxfp4_coop_residency == 2 and self.mxfp4_threads != 512:
            raise ValueError("two-block MXFP4 residency requires 512 threads")
        if self.mxfp4_partition_count != 1 and (
            self.mxfp4_threads != 1024
            or self.mxfp4_compact_shared
            or self.mxfp4_score_passes != 1
            or self.tile_schedule != "contiguous"
            or self.mxfp4_small_output
        ):
            raise ValueError(
                "private MXFP4 partitions require contiguous full-shared 1024-thread scoring"
            )
        if self.mxfp4_partition_count == 1 and self.mxfp4_score_batch_tiles != 1:
            raise ValueError("paired score tiles require private MXFP4 partitions")
        if self.mxfp4_partition_count != 4 and self.mxfp4_cutoff_strategy != "local":
            raise ValueError("shared cutoff requires four MXFP4 partitions")
        if self.vector_output_pairs and not self.ordered_output:
            raise ValueError("paired stores require ordered output")
        if self.mxfp4_histogram_bitmap and self.mxfp4_histogram_count_bits != 16:
            raise ValueError("bitmap histograms require 16-bit counts")

    @classmethod
    def from_config(cls, payload):
        if set(payload) != set(cls.__dataclass_fields__):
            raise ValueError("MXFP4 fused configuration fields differ from schema")
        return cls(**dict(payload))

    def to_dict(self):
        return asdict(self)

    def constructor_options(self):
        return {
            "ctas_per_group": self.ctas_per_row,
            "mxfp4_small_output": self.mxfp4_small_output,
            "mxfp4_partition_count": self.mxfp4_partition_count,
            "mxfp4_score_batch_tiles": self.mxfp4_score_batch_tiles,
            "mxfp4_cutoff_strategy": self.mxfp4_cutoff_strategy,
            "mxfp4_threads": self.mxfp4_threads,
            "mxfp4_score_passes": self.mxfp4_score_passes,
            "mxfp4_coop_residency": self.mxfp4_coop_residency,
            "mxfp4_compact_shared": self.mxfp4_compact_shared,
            "tile_schedule": self.tile_schedule,
            "grid_layout": self.grid_layout,
            "ordered_output": self.ordered_output,
            "state_reset_pdl": self.state_reset_pdl,
            "vector_output_pairs": self.vector_output_pairs,
            "mxfp4_warp_weights": self.mxfp4_warp_weights,
            "mxfp4_aligned_q": self.mxfp4_aligned_q,
            "mxfp4_query_offset_mode": self.mxfp4_query_offset_mode,
            "mxfp4_unsigned_candidate_pages": self.mxfp4_unsigned_candidate_pages,
            "mxfp4_merge_bits": self.mxfp4_merge_bits,
            "mxfp4_histogram_count_bits": self.mxfp4_histogram_count_bits,
            "mxfp4_histogram_bitmap": self.mxfp4_histogram_bitmap,
            "mxfp4_serial_state_words": self.mxfp4_serial_state_words,
        }


def default_ctas(rows: int, width: int, sms: int) -> int:
    """Balance one-resident CTA waves against four/eight score-tile carries."""
    tiles = (width + 511) // 512
    ctas = max(1, min(tiles, sms // rows))
    if rows * ctas * 4 < sms * 3 and tiles >= 8:
        ctas = min(tiles, ctas * 4)
    else:
        depth = (tiles + ctas - 1) // ctas
        ctas = (tiles + depth - 1) // depth
    if ctas > 1 and rows * ctas > sms and tiles <= sms:
        carry = max(ctas, (tiles + 3) // 4)
        compact = max(ctas, (tiles + 7) // 8)
        carry_steps = ((rows * carry + sms - 1) // sms) * ((tiles + carry - 1) // carry)
        compact_steps = ((rows * compact + sms - 1) // sms) * (
            (tiles + compact - 1) // compact
        )
        ctas = compact if compact_steps <= carry_steps else carry
    return ctas


def device_compute_capability(device) -> tuple[int, int] | None:
    """Return ``(major, minor)`` compute capability when known on a device or identity."""
    identity = getattr(device, "identity", device)
    cap = getattr(identity, "compute_capability", None)
    if cap is None:
        return None
    return (int(cap[0]), int(cap[1]))


def is_sm120_device(device) -> bool:
    return device_compute_capability(device) == (12, 0)


def is_sm121_device(device) -> bool:
    return device_compute_capability(device) == (12, 1)


def _sm121_multiwave_prefill_q_tile(rows: int, sms: int, width: int) -> int:
    """Select the wave-cost-minimal multi-wave dense MXFP4 prefill q_tile on SM121 (H <= 32).

    Beyond two 9-row waves (rows > 18 * sms), the generic cap stays at q_tile=9,
    leaving severe tail waves (e.g. R=896 -> 100 CTAs = 3 waves on 48 SMs where
    q_tile=10 fits in 2 waves, and R=1024 -> 114 CTAs = 3 waves where q_tile=11
    fits in 2 waves) and missing the pack4b (32768 <= width <= 65536) and
    carry5b (width > 65536) multi-wave throughput of q_tile=10 and q_tile=11.
    """
    if width < 32768:
        weights = ((9, 100), (10, 116), (11, 135))
    elif width <= 65536:
        weights = ((9, 100), (10, 105), (11, 135))
    else:
        weights = ((9, 100), (10, 112), (11, 117))
    return min(
        weights,
        key=lambda item: (
            (((rows + item[0] - 1) // item[0] + sms - 1) // sms) * item[1],
            item[0],
        ),
    )[0]


def effective_device_sms(query, device) -> int:
    """Resolve the single authoritative cooperative SM budget for a DSA query."""
    identity = getattr(device, "identity", device)
    available_sms = None if identity is None else int(identity.sm_count)
    active_sm_count = int(getattr(query, "active_sm_count", 0))
    if active_sm_count > 0:
        available_sms = (
            active_sm_count
            if available_sms is None
            else min(available_sms, active_sm_count)
        )
    if available_sms is None:
        raise ValueError("effective SM count requires a device identity")
    return effective_cooperative_sms(
        None,
        int(getattr(query, "reserve_sms", 0)),
        available_sms=available_sms,
    )


def resolve_mxfp4_serial_merge(query, config, sms: int) -> bool:
    """Return whether MXFP4 uses serial last-CTA merge, rejecting non-resident cooperative grids."""
    fused = config.mxfp4
    resident = query.max_q_rows * fused.ctas_per_row <= sms * fused.mxfp4_coop_residency
    if config.fused_merge == "cooperative" and not resident:
        raise ValueError("cooperative MXFP4 grid exceeds resident capacity")
    return config.fused_merge == "serial" or not resident


def configuration_values(query, device, *, sms: int | None = None):
    width = query.max_candidates or query.max_page_table_width * query.page_size
    if sms is None:
        sms = effective_device_sms(query, device)
    rows = max(int(query.max_q_rows), 1)
    tiles = max(1, (width + 511) // 512)
    carry4 = max(1, (tiles + 3) // 4)
    carry8 = max(1, (tiles + 7) // 8)
    if rows >= 64 and (not getattr(query, "candidate_topk_blocks", 0) or rows > 128):
        # Cap carry-split CTAs at large row counts so prefill shapes (e.g. M=768)
        # never explore 128/256/512 CTAs/row and blow up partial scratch VRAM,
        # without capping layer20.index0 (q=128, k=1M, candidate_topk_blocks>0).
        max_ctas = min(8, max(4 if rows <= 512 else 2, (2 * sms) // rows))
        carry4 = min(carry4, max_ctas)
        carry8 = min(carry8, max_ctas)
    base_ctas = default_ctas(rows, width, sms)
    values = {
        1,
        max(1, min(tiles, sms // rows)),
        max(1, min(tiles, (2 * sms) // rows)),
        carry4,
        carry8,
        base_ctas,
    }
    tuning_width = query_tuning_width(query)
    hier_ctas = _sm121_streaming_hierarchical_ctas(
        query,
        device,
        width=tuning_width,
        sms=sms,
        base_ctas=default_ctas(rows, tuning_width, sms),
    )
    if hier_ctas is not None:
        values.add(hier_ctas)
    return tuple(sorted(values))


def _is_explicit_request_page_table(query) -> bool:
    operands = getattr(query, "operands", None) or {}
    if (
        operands.get("request_ids") is not None
        or operands.get("query_start_loc") is not None
    ):
        return True
    pt = operands.get("page_table")
    if pt is None:
        return False
    pt_rows = int(pt["shape"][0])
    strides = pt.get("strides")
    if pt_rows == 1 or (
        strides is not None and len(strides) > 0 and int(strides[0]) == 0
    ):
        return False
    return pt_rows != int(query.max_q_rows)


def _is_single_row_page_table(query) -> bool:
    operands = getattr(query, "operands", None) or {}
    page_table = operands.get("page_table")
    if page_table is None:
        return False
    shape = page_table.get("shape")
    if not shape:
        return False
    strides = page_table.get("strides")
    return int(shape[0]) == 1 or (
        strides is not None and len(strides) > 0 and int(strides[0]) == 0
    )


def _sm121_streaming_hierarchical_ctas(
    query, device, *, width: int, sms: int, base_ctas: int
) -> int | None:
    """Cap CTAs/row for SM121 streaming HierarchicalFusedMXFP4 to bound merge cost.

    On SM121 (<=64 SMs), ``rows == 1`` and single-row page-table ``rows < 16``
    queries stay on the streaming ``HierarchicalFusedMXFP4`` path rather than
    direct multi-query Layer-20. Over-splitting into 16..48 CTAs per row adds
    serial 2048-block hierarchical merge overhead that dominates scan savings.
    """
    if (
        not is_sm121_device(device)
        or not (0 < sms <= 64)
        or not getattr(query, "candidate_topk_blocks", 0)
        or width < 8192
    ):
        return None
    rows = max(int(query.max_q_rows), 1)
    if rows > 1 and not (
        rows < 16
        and _is_single_row_page_table(query)
        and not _is_explicit_request_page_table(query)
    ):
        return None
    cap = 8 if width <= 32768 else 16
    capped = min(base_ctas, cap)
    return capped if capped < base_ctas else None


def _sm121_default_fused_config(
    query,
    device,
    *,
    width: int,
    sms: int,
    base_ctas: int,
    aligned_q: bool,
) -> FusedMXFP4Config | None:
    """Select 2-CTA/SM compact-shared 512-thread fused MXFP4 defaults on SM121.

    On SM121 (at most 48 SMs), 32-head DSAFusedIndexerKernel with 512
    threads and compact shared memory reaches 2 resident blocks per SM (up to
    96 concurrent CTAs):

    - Candidate-restricted single-CTA rows (max_candidates in
      [1024, 16384], sms < rows <= 2048, base_ctas == 1) double
      concurrent rows per wave with mxfp4_score_passes=2 and no merge.
    - Multi-CTA cooperative fused queries (2 <= rows <= sms,
      base_ctas > 1, 4096 <= width <= 131072) use
      ctas = min(tiles, (2 * sms) // rows) with mxfp4_score_passes=1
      when sms < rows * ctas <= 2 * sms and this avoids serial last-CTA
      merge or reduces score tiles per CTA.

    Dense queries routed to MultiQueryFusedMXFP4 (rows >= 16 or
    explicit request-indexed page tables) and hierarchical queries return
    None so their multi-query dispatch contract stays unchanged.
    """
    if not is_sm121_device(device) or not 0 < sms <= 48:
        return None
    if getattr(query, "candidate_topk_blocks", 0):
        return None
    if int(getattr(query, "num_q_heads", 0)) != 32:
        return None
    rows = int(query.max_q_rows)
    max_candidates = int(getattr(query, "max_candidates", 0))
    if not max_candidates and (rows >= 16 or _is_explicit_request_page_table(query)):
        return None
    tiles = max(1, (width + 511) // 512)
    if (
        max_candidates
        and 1024 <= width <= 16384
        and sms < rows <= 2048
        and base_ctas == 1
    ):
        serial2 = rows > 2 * sms
        return FusedMXFP4Config(
            ctas_per_row=1,
            tile_schedule="contiguous",
            grid_layout="row_major" if rows <= 65535 else "slice_major",
            state_reset_pdl=False,
            mxfp4_aligned_q=aligned_q,
            mxfp4_serial_state_words=2 if serial2 else 8968,
            mxfp4_histogram_count_bits=16,
            mxfp4_threads=512,
            mxfp4_score_passes=2,
            mxfp4_coop_residency=2,
            mxfp4_compact_shared=True,
        )
    if 2 <= rows <= sms and base_ctas > 1 and 4096 <= width <= 131072:
        ctas2 = max(1, min(tiles, (2 * sms) // rows))
        depth1 = (tiles + base_ctas - 1) // base_ctas
        depth2 = (tiles + ctas2 - 1) // ctas2
        base_serial = rows * base_ctas > sms
        if sms < rows * ctas2 <= 2 * sms and (base_serial or depth2 < depth1):
            return FusedMXFP4Config(
                ctas_per_row=ctas2,
                tile_schedule="cyclic" if ctas2 > 1 else "contiguous",
                grid_layout="row_major"
                if rows <= 65535
                else "slice_major"
                if ctas2 <= 65535
                else "flat",
                state_reset_pdl=ctas2 > 1,
                mxfp4_aligned_q=aligned_q,
                mxfp4_serial_state_words=8968,
                mxfp4_histogram_count_bits=16,
                mxfp4_threads=512,
                mxfp4_score_passes=1,
                mxfp4_coop_residency=2,
                mxfp4_compact_shared=True,
            )
    return None


def default_fused_config(query, device, *, ctas_per_row=None, sms: int | None = None):
    """Resolve a resource-based backup, including explicitly pinned CTA counts."""
    width = query_tuning_width(query)
    if sms is None:
        sms = effective_device_sms(query, device)
    ctas = (
        default_ctas(query.max_q_rows, width, sms)
        if ctas_per_row is None
        else ctas_per_row
    )
    if getattr(query, "candidate_topk_blocks", 0):
        if ctas_per_row is None:
            hier_ctas = _sm121_streaming_hierarchical_ctas(
                query, device, width=width, sms=sms, base_ctas=ctas
            )
            if hier_ctas is not None:
                ctas = hier_ctas
        return FusedMXFP4Config(ctas_per_row=ctas)
    serial = query.max_q_rows * ctas > sms
    operands = query.operands
    aligned_q = all(
        operands.get(name) is not None and operands[name]["alignment"] >= 4
        for name in ("q_mxfp4", "q_scales")
    )
    if ctas_per_row is None:
        sm121_cfg = _sm121_default_fused_config(
            query,
            device,
            width=width,
            sms=sms,
            base_ctas=ctas,
            aligned_q=aligned_q,
        )
        if sm121_cfg is not None:
            return sm121_cfg
    return FusedMXFP4Config(
        ctas_per_row=ctas,
        tile_schedule="cyclic" if not serial and ctas > 1 else "contiguous",
        grid_layout="row_major"
        if query.max_q_rows <= 65535
        else "slice_major"
        if ctas <= 65535
        else "flat",
        state_reset_pdl=ctas > 1,
        mxfp4_aligned_q=aligned_q,
        mxfp4_serial_state_words=2 if serial else 8968,
        mxfp4_histogram_count_bits=16,
    )


DEEP_CTX_QT11_C2_MIN_KV_LEN = 276480


def query_tuning_width(query) -> int:
    """Resolve effective KV width (keys) for deep-context kernel selection.

    Prefers explicit graph ``max_kv_len`` (actual KV budget) over static KV pool
    capacity shared across short and long prefill graphs.
    """
    static_width = int(
        query.max_candidates or query.max_page_table_width * query.page_size
    )
    max_kv_len = int(getattr(query, "max_kv_len", 0) or 0)
    if max_kv_len > 0:
        return min(static_width, max_kv_len)
    return static_width


def _single_wave_prefill_q_tile(
    rows: int,
    sms: int,
    *,
    heads: int = 32,
    width: int = 0,
    hierarchical: bool = False,
    compute_capability: tuple[int, int] | None = None,
) -> int:
    """Pick the best prefill q_tile balancing SM wave utilization and K-page reuse."""
    is_sm121 = compute_capability == (12, 1)
    if heads <= 32:
        # Unlock q_tile=11 for 1-wave ctas=1 shapes (rows <= 11 * sms) and for
        # deep-context SM120 dense prefill (width >= DEEP_CTX_QT11_C2_MIN_KV_LEN),
        # keeping shorter multi-wave prefill on q_tile=9, ctas=1 to avoid
        # unnecessary ctas=2 merge overhead.
        if sms > 0 and rows <= 11 * sms:
            max_q = 11
        elif (
            not is_sm121
            and not hierarchical
            and sms > 0
            and width >= DEEP_CTX_QT11_C2_MIN_KV_LEN
        ):
            max_q = 11
        else:
            max_q = 9
    else:
        max_q = 8
    min_q = 5 if is_sm121 else 8
    if sms > 0 and 4 * sms < rows <= max_q * sms:
        # Only force q_tile=11 on deep-context single-wave tails when the
        # resulting split-K grid still fits inside a single SM wave; otherwise
        # forcing q_tile=11 spills a 1-wave q_tile=8 shape (e.g. R=1408 on
        # 188 SMs: 176 <= 188) into 2 waves (128*2 = 256 > 188).
        if (
            not is_sm121
            and not hierarchical
            and heads <= 32
            and max_q == 11
            and width >= DEEP_CTX_QT11_C2_MIN_KV_LEN
            and rows > 5 * sms
        ):
            groups = (rows + max_q - 1) // max_q
            ctas = multiquery_ctas(rows, width, sms, max_q, hierarchical=False)
            if ctas > 1 and groups * ctas <= sms:
                return max_q
        for candidate in range(min_q, max_q + 1):
            if (rows + candidate - 1) // candidate <= sms:
                return candidate
    if sms > 0 and max_q * sms < rows <= max_q * 2 * sms:
        if heads <= 32:
            g_max = (rows + max_q - 1) // max_q
            if (11 * sms) // 4 <= g_max * 2 <= 3 * sms and g_max < (3 * sms) // 2:
                return max_q
        for candidate in range(min_q, max_q + 1):
            if (rows + candidate - 1) // candidate <= 2 * sms:
                return candidate
    if sms > 0 and rows > max_q * 2 * sms and heads <= 32:
        if is_sm121 and not hierarchical and heads == 32:
            return _sm121_multiwave_prefill_q_tile(rows, sms, width)
        return max_q
    return 8


def multiquery_q_tile(
    rows: int,
    heads: int,
    *,
    width: int = 0,
    hierarchical: bool = False,
    sms: int = 0,
    num_requests: int = 0,
    request_aligned: bool = False,
    compute_capability: tuple[int, int] | None = None,
) -> int:
    """Choose grouped-query tile width balancing K reuse and SM utilization."""
    if request_aligned and num_requests > 0 and num_requests < rows <= num_requests * 6:
        if num_requests == 1:
            if rows <= 2:
                return 2
            if rows <= 4:
                return 4
            return min(6, rows)
        return 2 if rows <= 2 else (4 if rows <= 4 else 6)
    if hierarchical and rows == 1 and compute_capability == (12, 0):
        return 1
    if num_requests == 1 and rows <= 8:
        if rows <= 2:
            return 2
        if rows <= 4:
            return 4
        return rows
    if hierarchical:
        if rows < 16:
            return 2 if rows <= 2 else 4
        # Gate q_tile=8 on hierarchical multi-request packed verify (M=16..64
        # with <6 queries/request) so C4..C16 aligns 1 request/group at q_tile=4.
        if rows <= 64 and (
            (rows < 48 and num_requests <= 0)
            or (num_requests > 0 and rows // num_requests < 6)
        ):
            return 4
        return _single_wave_prefill_q_tile(
            rows,
            sms,
            heads=heads,
            width=width,
            hierarchical=True,
            compute_capability=compute_capability,
        )
    if rows == 64 and num_requests > 0 and rows // num_requests < 6:
        return 4
    if rows >= 64:
        return _single_wave_prefill_q_tile(
            rows,
            sms,
            heads=heads,
            width=width,
            compute_capability=compute_capability,
        )
    return 4


def multiquery_ctas(
    rows: int,
    width: int,
    sms: int,
    q_tile: int,
    *,
    hierarchical: bool = False,
    num_groups: int | None = None,
) -> int:
    """Choose K-split CTA count per query group for 1024-thread multi-query scoring."""
    groups = (
        int(num_groups)
        if num_groups is not None and num_groups > 0
        else (rows + q_tile - 1) // q_tile
    )
    tiles512 = max(1, (width + 511) // 512)
    wave = max(1, sms // max(1, groups))
    if hierarchical:
        if groups <= 4:
            if sms >= 128:
                cap = min(wave, sms if width >= 98304 else 128)
            elif sms >= 64:
                cap = min(wave, 96 if width >= 98304 else 64)
            else:
                cap = min(wave, 48 if width >= 131072 else 32)
            return max(1, min(tiles512, cap))
        if groups > sms and groups < (3 * sms) // 2 and width > 2048 and tiles512 >= 2:
            return 2
        return max(1, min(tiles512, wave))
    if groups * 2 >= sms and width <= 2048:
        return 1
    # Full or near-full 1-wave ([0.75*sms, sms]) or 2-wave ([1.5*sms, 2*sms]):
    # keep ctas=1 to eliminate merge_kernel overhead and extra wave tail.
    if (groups >= (3 * sms) // 4 and groups <= sms) or (
        groups >= (3 * sms) // 2 and groups <= 2 * sms
    ):
        return 1
    if groups > sms // 2 and groups < sms * 2 and tiles512 >= 2:
        return 2
    if groups <= 4:
        if sms >= 128:
            cap = min(wave, sms if width >= 98304 else 128)
        elif sms >= 64:
            cap = min(wave, 96 if width >= 98304 else 64)
        else:
            cap = 32
    else:
        cap = wave
    return max(1, min(tiles512, min(wave, cap)))


def small_output_config(
    width: int, *, aligned_q: bool = False, ordered_output: bool = True
):
    """Record fixed small-output geometry and its executed load/store composition."""
    return FusedMXFP4Config(
        ctas_per_row=1,
        mxfp4_small_output=True,
        mxfp4_threads=512 if width == 512 else 1024,
        mxfp4_aligned_q=aligned_q,
        ordered_output=ordered_output,
    )
