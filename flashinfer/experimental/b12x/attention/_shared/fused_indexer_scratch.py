"""Pure-arithmetic scratch-sizing helpers for the fused DSA indexer.

Kept separate from ``b12x.attention.dsa_indexer.fused_indexer`` so shared
attention workspace allocation does not pull the DSA indexer kernel tree into
unrelated ``SourceDependencies`` closures (such as ``compressed_sparse_mla``).
"""

from __future__ import annotations

# Measured small-row limits. C4 uses top-k 512 with either 64 heads
# (DeepSeek V4) or 32 heads (GLM-5.3-Flash), extending the fused route through
# 16 rows on SM120 and through 6 rows on 48-SM SM121 (where 7..16 rows lose to
# paged_tiled from 4K to 128K live tokens). Top-k 2048 shapes with 4 or 32
# heads extend the fused route through 16 rows on SM120 and through 12 rows on
# 48-SM SM121, where 13..16 rows drop to 3 CTAs per group and lose to paged_tiled.
FUSED_MAX_ROWS = 6
_C4_B12X_FUSED_MAX_ROWS = 16
_GLM32_FUSED_MAX_ROWS = 16
_SM121_TOPK512_FUSED_MAX_ROWS = 6
_SM121_TOPK2048_FUSED_MAX_ROWS = 12

# Cooperative merge state layout (kept in lock-step with fused_indexer.py,
# which cross-checks _FUSED_RADIX == tiled_topk._RADIX and
# _FUSED_WIDE_RADIX == 4 * tiled_topk._THREADS_PER_CTA at import time).
_FUSED_RADIX = 256
_FUSED_WIDE_RADIX = 4096
_FUSED_COARSE0 = 0
_FUSED_FINE0 = _FUSED_COARSE0 + _FUSED_RADIX
_FUSED_COARSE1 = _FUSED_FINE0 + _FUSED_WIDE_RADIX
_FUSED_FINE1 = _FUSED_COARSE1 + _FUSED_RADIX
_FUSED_COARSE2 = _FUSED_FINE1 + _FUSED_WIDE_RADIX
_FUSED_STATE_ARRIVAL = _FUSED_COARSE2 + _FUSED_RADIX
_COOP_STATE_WORDS = _FUSED_STATE_ARRIVAL + 8
assert _COOP_STATE_WORDS % 4 == 0


def fused_indexer_scratch_max_rows(
    *,
    topk: int,
    num_heads: int,
    compute_capability: tuple[int, int] | None = None,
) -> int:
    """Return the fixed row capacity needed by fused decode scratch."""

    if (
        int(topk) == 512
        and int(num_heads) in {32, 64}
        and compute_capability in {(12, 0), (12, 1)}
    ):
        if compute_capability == (12, 1):
            return _SM121_TOPK512_FUSED_MAX_ROWS
        return _C4_B12X_FUSED_MAX_ROWS
    if int(topk) == 2048 and int(num_heads) in {4, 32}:
        if compute_capability == (12, 1):
            return _SM121_TOPK2048_FUSED_MAX_ROWS
        return _GLM32_FUSED_MAX_ROWS
    return FUSED_MAX_ROWS


def fused_indexer_scratch_capacity(
    max_rows: int, topk: int, num_sms: int
) -> tuple[int, int]:
    """Frugal FIXED capacity for the fused cross-CTA merge scratch -- for a workspace to
    allocate ONCE and reuse, never grow.

    The merge packs each cooperating CTA's local top-k (already trimmed to `topk`) into a
    per-group slab slot. With ctas_per_group = num_sms // rows, the total packed
    candidates = rows * ctas_per_group * topk <= num_sms * topk for ANY rows in
    [1, num_sms]. So the pack slab is bounded by num_sms * topk -- INDEPENDENT of batch
    size AND sequence length (the candidate count is capped by per-CTA top-k trimming,
    not seq_len). This is the whole point: unlike a per-seq gather buffer, the fused merge
    scratch never scales with context/max_model_len, so the frugal constant cap is exact.

    Returns (pack_elems, state_words): pack_values and pack_indices each need pack_elems
    (f32 / i32); merge_state needs state_words int32.
    """
    pack_elems = max(1, int(num_sms)) * int(topk)
    state_words = max(1, int(max_rows)) * _COOP_STATE_WORDS
    return pack_elems, state_words


FUSED_MERGE_AUTO = "auto"
FUSED_MERGE_COOPERATIVE = "cooperative"
FUSED_MERGE_SERIAL = "serial"
FUSED_MERGE_CHOICES = (
    FUSED_MERGE_AUTO,
    FUSED_MERGE_COOPERATIVE,
    FUSED_MERGE_SERIAL,
)
# Sentinel "never coop" threshold: larger than any live seq_len, so the per-group
# auto-switch always takes the serial last-CTA arm (single-CTA groups, and
# groups that cannot be co-resident).
_FORCE_LAST_CTA = 1 << 30


def default_fused_ctas_per_group(
    *,
    num_rows: int,
    max_pages: int,
    num_sms: int,
) -> int:
    """Target one CTA wave (rows * ctas_per_group <= num_sms), never splitting below 1 page."""
    return max(1, min(int(max_pages), int(num_sms) // max(1, int(num_rows))))


def _resolve_default_merge_threshold(
    *,
    ctas_per_group: int,
    num_heads: int,
    topk: int,
) -> int:
    """Live-length threshold above which a multi-CTA group merges cooperatively.

    The cooperative arm publishes each radix round's histogram with one grid
    barrier and places its output without another; measured under graph
    replay on sm120 (top-k 512 with 64 heads and top-k 2048 with 32 heads,
    1 to 8 rows, 4k to 64k live tokens) it won or tied the serial last-CTA
    arm at every point, so every co-resident group merges cooperatively at
    any live length. Single-CTA groups have no cross-CTA merge.
    """
    del num_heads, topk
    if int(ctas_per_group) <= 1:
        return _FORCE_LAST_CTA
    return 0


def resolve_fused_merge_threshold(
    fused_merge: str,
    *,
    ctas_per_group: int,
    num_heads: int,
    topk: int,
) -> int:
    """Live-length threshold implementing the policy's ``fused_merge`` choice.

    A group whose live row length exceeds the threshold merges cooperatively;
    otherwise it takes the serial last-CTA arm. Single-CTA groups have no
    cross-CTA merge. ``auto`` applies the planner default
    (:func:`_resolve_default_merge_threshold`).
    """
    if fused_merge not in FUSED_MERGE_CHOICES:
        raise ValueError(
            f"unsupported fused_merge {fused_merge!r}; expected one of "
            f"{FUSED_MERGE_CHOICES}"
        )
    if int(ctas_per_group) <= 1 or fused_merge == FUSED_MERGE_SERIAL:
        return _FORCE_LAST_CTA
    if fused_merge == FUSED_MERGE_COOPERATIVE:
        return 0
    return _resolve_default_merge_threshold(
        ctas_per_group=int(ctas_per_group),
        num_heads=int(num_heads),
        topk=int(topk),
    )
