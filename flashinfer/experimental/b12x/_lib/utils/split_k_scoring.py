# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Small-M split-K CUDA-graph overhead scoring helpers shared across GEMM contracts."""

from __future__ import annotations

from collections.abc import Iterable

from b12x._lib.utils.dsmem import (
    dsmem_auto_requires_single_wave,
    sm120_dsmem_auto_policy,
)

SMALL_M_SPLIT_K_MAX_TOKENS = 8
# Graph-capture overhead guard for small-M (M <= 8) split_k > 1 candidates:
# non-DSMEM split-K adds an on-stream flag-zero memset launch and global atomic
# barrier that break incoming PDL (~1.5-4 us/layer in CUDA graphs), while DSMEM
# split-K adds cluster synchronization and delays last-CTA PDL release.
SMALL_M_SPLIT_K_MEMSET_PENALTY_US = 2.0
SMALL_M_SPLIT_K_MEMSET_REL_MARGIN = 0.05
SMALL_M_SPLIT_K_DSMEM_PENALTY_US = 0.5
SMALL_M_SPLIT_K_DSMEM_REL_MARGIN = 0.025


def effective_tc_gemv_k64_warps(active_k: int, split_k: int, mma_warps: int) -> int:
    """Return the effective warp count for K=64-chunked TC-GEMV kernels."""
    chunks_per_split = (int(active_k) // 64) // max(1, int(split_k))
    if chunks_per_split <= 0:
        return max(1, int(mma_warps))
    warps = min(max(1, int(mma_warps)), chunks_per_split)
    while chunks_per_split % warps != 0:
        warps -= 1
    return warps


def split_k_needs_memset(
    *,
    split_k: int,
    explicit_dsmem: bool | None,
    n_blocks: int,
    n_tiles: int,
    device: object | None,
    physical_sm_count: int | None = None,
    warps: int = 4,
    max_rows: int = SMALL_M_SPLIT_K_MAX_TOKENS,
    estimated_regs_per_thread: int = 64,
    max_rows_for_split4: int | None = None,
) -> bool:
    """Return True when a DSMEM-capable TC-GEMV split-K config uses memset reduction."""
    if split_k <= 1:
        return False
    if explicit_dsmem is False:
        return True
    if explicit_dsmem is True:
        return False
    cc = getattr(device, "compute_capability", None)
    if cc is None and device is not None:
        cc = getattr(getattr(device, "identity", None), "compute_capability", None)
    raw_sm = getattr(device, "sm_count", None)
    if raw_sm is None and device is not None:
        raw_sm = getattr(getattr(device, "identity", None), "sm_count", None)
    sm_count = int(raw_sm) if type(raw_sm) is int and raw_sm > 0 else 0
    resolved_physical_sm = physical_sm_count
    if resolved_physical_sm is None and device is not None:
        resolved_physical_sm = getattr(device, "physical_sm_count", None)
    return not sm120_dsmem_auto_policy(
        compute_capability=cc,
        active_sm_count=sm_count,
        physical_sm_count=resolved_physical_sm,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=warps,
        max_rows=max_rows,
        n_tiles=n_tiles,
        estimated_regs_per_thread=estimated_regs_per_thread,
        max_rows_for_split4=max_rows_for_split4,
    )


def combined_small_m_split_k_penalty_us(
    latency_us: float,
    launch_needs_memset: Iterable[bool],
) -> float:
    """Return the small-M split-K penalty across one or more split-K launches.

    Sums per-launch absolute overhead floors while applying a single relative
    measurement-noise margin against the combined timed latency.
    """
    abs_floor = 0.0
    rel_margin = 0.0
    for needs_memset in launch_needs_memset:
        if needs_memset:
            abs_floor += SMALL_M_SPLIT_K_MEMSET_PENALTY_US
            rel_margin = max(rel_margin, SMALL_M_SPLIT_K_MEMSET_REL_MARGIN)
        else:
            abs_floor += SMALL_M_SPLIT_K_DSMEM_PENALTY_US
            rel_margin = max(rel_margin, SMALL_M_SPLIT_K_DSMEM_REL_MARGIN)
    if abs_floor == 0.0:
        return 0.0
    return max(abs_floor, rel_margin * float(latency_us))


def small_m_split_k_penalty_us(
    latency_us: float,
    *,
    needs_memset: bool,
) -> float:
    """Return the small-M split-K CUDA-graph overhead penalty for one launch."""
    return combined_small_m_split_k_penalty_us(latency_us, (needs_memset,))


__all__ = [
    "SMALL_M_SPLIT_K_DSMEM_PENALTY_US",
    "SMALL_M_SPLIT_K_DSMEM_REL_MARGIN",
    "SMALL_M_SPLIT_K_MAX_TOKENS",
    "SMALL_M_SPLIT_K_MEMSET_PENALTY_US",
    "SMALL_M_SPLIT_K_MEMSET_REL_MARGIN",
    "combined_small_m_split_k_penalty_us",
    "dsmem_auto_requires_single_wave",
    "effective_tc_gemv_k64_warps",
    "small_m_split_k_penalty_us",
    "split_k_needs_memset",
]
