"""Pure-Python decode split and DSV4 head-tile policy shared by kernel and tuning.

Kept free of CuTe-DSL and CUDA imports so host/offline preparation and tuning
contracts can share one source of truth with ``kernel.py``.

Prepared ``attention.sparse_mla`` decode captures ``B12X_MLA_SM120_NUM_SPLITS``,
``B12X_MLA_SM120_DSV4_H16_NATIVE``, and ``B12X_MLA_SM120_GLM_H8_NATIVE`` at
``plan()`` time so cache keys and compile jobs stay deterministic; direct
``prepare_unified_decode_launch`` callers continue reading them per call.
"""

from __future__ import annotations

import os

# BI=64 candidates per chunk (one full/empty KV buffer window).
MLA_CAND_WINDOW = 64

# Largest DSV4 trace regime validated for the H8/H16 specialization: 2 SWA
# chunks plus 128 indexed chunks.
DSV4_H8_MAX_CHUNKS = 130

# Wave-balance ceiling for chunks_per_block search.
MLA_CEIL_WAVES_MAX = 3

# Auto H8/H16 policy constants (measured on RTX PRO 6000 Blackwell, 188 SMs).
DSV4_H16_MIN_BW_CHUNKS = 24
DSV4_H16_MIN_BW_ROWS = 2
DSV4_H16_H8_CTA_LIMIT = 256

# Optional decode split-count override (<= 0 or unset -> heuristic; >= 1 -> pin).
MLA_SM120_NUM_SPLITS_ENV = "B12X_MLA_SM120_NUM_SPLITS"

# Tri-state DSV4 H16 override: unset -> auto policy, 0/false/off/no -> H8,
# 1/true/on/yes -> H16.
MLA_SM120_DSV4_H16_NATIVE_ENV = "B12X_MLA_SM120_DSV4_H16_NATIVE"

# Exact GLM TP8 decode specialization: default-on unless explicitly disabled.
MLA_SM120_GLM_H8_NATIVE_ENV = "B12X_MLA_SM120_GLM_H8_NATIVE"


def env_num_splits_override() -> int:
    """Read ``B12X_MLA_SM120_NUM_SPLITS`` per call (<= 0 / unset / invalid -> 0)."""
    raw = os.environ.get(MLA_SM120_NUM_SPLITS_ENV)
    if raw is None:
        return 0
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        return 0
    return value if value > 0 else 0


def env_dsv4_h16_native_mode() -> bool | None:
    """Tri-state H16 override: None = auto policy, False = never, True = always."""
    raw = os.environ.get(MLA_SM120_DSV4_H16_NATIVE_ENV)
    if raw is None:
        return None
    text = raw.strip().lower()
    if text in {"1", "true", "on", "yes"}:
        return True
    if text in {"0", "false", "off", "no"}:
        return False
    return None


def env_glm_h8_native_enabled() -> bool:
    """Read ``B12X_MLA_SM120_GLM_H8_NATIVE`` (default-on unless explicitly disabled)."""
    raw = os.environ.get(MLA_SM120_GLM_H8_NATIVE_ENV)
    return raw is None or raw.strip().lower() not in {"0", "false", "off", "no"}


def _max_one_wave_num_splits(
    *, num_chunks: int, per_token_head: int, sm_count: int
) -> int:
    """Return the largest achievable split count whose CTAs fit in one SM wave."""
    num_chunks = max(int(num_chunks), 1)
    per_token_head = max(int(per_token_head), 1)
    sm_count = max(int(sm_count), 1)
    max_splits = sm_count // per_token_head
    if max_splits <= 1:
        return 1
    best = 1
    for cpb in range(1, num_chunks + 1):
        eff = (num_chunks + cpb - 1) // cpb
        if eff <= max_splits and eff > best:
            best = eff
    return best


def dsv4_h16_auto(
    *,
    rows: int,
    heads: int,
    num_chunks: int,
    h8_num_splits: int,
    sm_count: int | None = None,
) -> bool:
    h8_ctas = rows * (heads // 8) * max(1, int(h8_num_splits))
    if sm_count is not None and 0 < sm_count <= 64:
        if num_chunks >= 128:
            return True
        if rows >= 8 and num_chunks > 2:
            return True
        if heads == 32:
            h8_one_wave_ctas = rows * (heads // 8)
            h16_one_wave_ctas = rows * (heads // 16)
            if (
                num_chunks == 2
                and h8_one_wave_ctas > sm_count
                and h16_one_wave_ctas <= sm_count
            ):
                return True
            if 8 <= num_chunks <= 12 and h8_ctas > 2 * sm_count:
                return True
    if num_chunks >= DSV4_H16_MIN_BW_CHUNKS and rows >= DSV4_H16_MIN_BW_ROWS:
        return True
    if (
        sm_count is not None
        and num_chunks >= 2
        and h8_ctas > MLA_CEIL_WAVES_MAX * sm_count
    ):
        return True
    return h8_ctas > DSV4_H16_H8_CTA_LIMIT


def dsv4_spark_short_gather_num_splits(
    *,
    rows: int,
    heads: int,
    num_chunks: int,
    sm_count: int | None,
    native_dsv4_h16: bool,
) -> int | None:
    """Return single-wave split counts for DSV4 TP2 short gathers on <=64-SM GPUs."""
    if (
        not native_dsv4_h16
        or heads != 32
        or sm_count is None
        or not (0 < sm_count <= 64)
    ):
        return None
    h16_per_token_head = rows * (heads // 16)
    if h16_per_token_head <= 0 or h16_per_token_head > sm_count:
        return None
    if num_chunks == 2 and rows * (heads // 8) > sm_count:
        return 1
    if 4 <= num_chunks <= 12:
        return _max_one_wave_num_splits(
            num_chunks=num_chunks,
            per_token_head=h16_per_token_head,
            sm_count=sm_count,
        )
    return None


def wave_balanced_num_splits(
    *, num_chunks: int, per_token_head: int, sm_count: int
) -> int:
    """Return the wave-balanced active split count within the 3-wave ceiling.

    Matches FlashInfer's wave-balanced split search in
    ``csrc/sparse_mla_sm120_decode_dsv4.cu:69-102``.
    """
    num_chunks = max(int(num_chunks), 1)
    per_token_head = max(int(per_token_head), 1)
    sm_count = max(int(sm_count), 1)

    if (per_token_head + sm_count - 1) // sm_count > MLA_CEIL_WAVES_MAX:
        return 1

    chunks_per_block = 1
    best_gap = 2.0
    for cpb in range(1, num_chunks + 1):
        eff = (num_chunks + cpb - 1) // cpb
        active = per_token_head * eff
        ceil_w = (active + sm_count - 1) // sm_count
        if ceil_w > MLA_CEIL_WAVES_MAX:
            continue
        waves = active / sm_count
        gap = ceil_w - waves
        if gap < best_gap - 1e-6 or (gap < best_gap + 1e-6 and cpb > chunks_per_block):
            best_gap = gap
            chunks_per_block = cpb
    return (num_chunks + chunks_per_block - 1) // chunks_per_block


__all__ = [
    "DSV4_H8_MAX_CHUNKS",
    "DSV4_H16_H8_CTA_LIMIT",
    "DSV4_H16_MIN_BW_CHUNKS",
    "DSV4_H16_MIN_BW_ROWS",
    "MLA_CAND_WINDOW",
    "MLA_CEIL_WAVES_MAX",
    "MLA_SM120_DSV4_H16_NATIVE_ENV",
    "MLA_SM120_GLM_H8_NATIVE_ENV",
    "MLA_SM120_NUM_SPLITS_ENV",
    "dsv4_h16_auto",
    "dsv4_spark_short_gather_num_splits",
    "env_dsv4_h16_native_mode",
    "env_glm_h8_native_enabled",
    "env_num_splits_override",
    "wave_balanced_num_splits",
]
