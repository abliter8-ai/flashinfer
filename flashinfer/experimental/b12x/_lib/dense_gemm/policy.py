# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Dense GEMM tile and scheduling selection."""

from typing import Optional
from typing import Tuple
from b12x._lib.dense_gemm import config as _dense_gemm_config
from b12x._lib.utils.l2 import (
    DEFAULT_SM121_L2_CACHE_BYTES,
    l2_working_set_threshold_bytes,
    resolve_l2_cache_bytes,
)
from b12x._lib.dense_gemm.config import (
    _DenseGemmPlan,
    _DenseGemmPolicy,
    _FP6_DECODE_TILE,
    _FP6_PREFILL_TILE,
    _select_block_fp8_decode_slices,
    _use_low_sm_dense_tactics,
    _use_low_sm_mxfp8_bk64_large_m_unroll,
)


def _select_default_mma_tiler_mn(
    m: int,
    n: int,
    sm_count: int,
    *,
    is_mxfp8: bool,
    is_mxfp6: bool = False,
    expected_m: Optional[int] = None,
    k: Optional[int] = None,
    batch: int = 1,
) -> Tuple[int, int]:
    coarse_tile = (128, 128)
    if is_mxfp6:
        # Decode and speculative verification fit in one 16-row M tile. A
        # declared expected-M regime hint owns the decision when present.
        plan_m = expected_m if expected_m is not None else m
        if n > 1536 and plan_m <= 16:
            return _FP6_DECODE_TILE
        if n > 1536:
            # The wide-N prefill choice is independent of live M, preserving
            # one kernel per expected-M regime and (N, K) shape.
            return _FP6_PREFILL_TILE
        return coarse_tile
    # The serving WO-B prefill GEMM is [M,4096] x [4096,4096]. DeepGEMM's
    # specialized O-projection dispatch switches it from BM64/BK128 to
    # BM128/BK64 at M>=2048, and the same exact-shape switch wins in b12x.
    # WO-A is deliberately excluded: its four grouped [M,512]x[1024,512]
    # GEMMs remain faster with BM64/BK128 on this kernel.
    if (
        is_mxfp8
        and expected_m is not None
        and expected_m >= 2048
        and k is not None
        and (n, k) == (4096, 4096)
    ):
        return (128, 128)
    if is_mxfp8 and n > 1536:
        # DeepGEMM-style regime hint. When a caller declares expected_m, pick the
        # per-regime optimal tile and key the compile on it: ONE kernel per
        # (N,K,expected_m), reused for every live M in that regime under frozen
        # resolution (M-independent within the regime). Probe optima
        # (benchmarks/probe_dense_fp8_tile_sweep.py): exact M=1 -> 16x64
        # (flushed common-shape decode sweep); expected_m=2..8 -> 16x128.
        # The DSV4 TP2 q_b shape keeps that tile through M=16; its 16-row tile
        # sustains two resident CTAs per SM, while 32x128 drops to one and loses
        # the evict-first short-K load policy. Other wide-N shapes retain the
        # existing 32x128 small-batch regime.
        # <=128 (small batch) -> 32x128 (~25% faster than 64x128 at M=32..128);
        # else -> 64x128 (the M-independent default, good to prefill).
        if expected_m is not None:
            if (
                expected_m >= 2048
                and (n, k) == (16384, 1024)
                and _use_low_sm_dense_tactics(sm_count)
            ):
                return (64, 128)
            if _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, sm_count, batch=batch):
                return (128, 128)
            if (
                expected_m >= 2048
                and not _use_low_sm_dense_tactics(sm_count)
                and k is not None
                and k >= 2048
                and n <= 8192
            ):
                return (128, 64)
            if expected_m >= 2048 and n >= 16384 and k is not None and k <= 1024:
                return (128, 128)
            if expected_m == 1:
                return (16, 64)
            # The 64-column short-K tile keeps the remainder wave populated on
            # parts whose two-CTA resident grid is smaller than this output.
            if (
                expected_m <= 16
                and (n, k) == (16384, 1024)
                and _use_low_sm_dense_tactics(sm_count)
            ):
                return (16, 64)
            if expected_m <= 8 or (expected_m <= 16 and (n, k) == (16384, 1024)):
                return (16, 128)
            if (
                25 <= expected_m <= 48
                and k == 2048
                and n >= 20480
                and not _use_low_sm_dense_tactics(sm_count)
            ):
                # DenseGemmKernel has no tile_m=32 / b=288 tactic (tile_m=32 is
                # 4 MMA warps => b=160 with 2x weight reload at M=36; swap_ab on
                # (32, 128) is illegal). (64, 64) gives b=288 (8 MMA warps + 1
                # TMA warp), 1x weight load across M=25..48, and 400 CTAs at N=25600.
                return (64, 64)
            if expected_m <= 128:
                return (32, 128)
            return (64, 128)
        # No regime hint: keep the true single-token decode specialization and
        # use the decode-tuned tile for tiny standalone graph shapes. Broader
        # live-M reuse still falls back to the M-independent prefill-safe tile.
        if m == 1:
            return (16, 64)
        if m <= 8:
            return (16, 128)
        # Wide-N MXFP8: the 128x128 pin spans only ceil(N/128) column tiles, so
        # at small/medium M it launches ~32-64 CTAs and runs flat (~80us, B-BW
        # starved). It is in fact the WORST tile at every M (geomean ~121us over
        # M=2..4096; see benchmarks/probe_dense_fp8_tile_sweep.py). 64x128 is the
        # best M-INDEPENDENT tile: it beats 128x128 at every M (1.1x-2.4x; geomean
        # ~69us) with byte-identical output. M-independence is required because
        # dense serving warms one kernel per (N,K) and reuses it for all live M
        # under frozen resolution (see test_block_fp8_linear_small_live_m_reuses_
        # prefill_dense_kernel) -- an M-dependent tile forces an illegal recompile
        # mid-serve. (Smaller 32x128/16x128 are faster at M<=128 but regress
        # prefill M>=2k and would break that one-kernel-per-(N,K) reuse contract.)
        return (64, 128)

    if is_mxfp8:
        # Narrow-N MXFP8 (n <= 1536; the n > 1536 case returned above). The
        # (128,128) coarse tile spans only ceil(N/128) column tiles (<=12 at
        # N<=1536), so at M>=512 it can leave a large-SM launch CTA-starved --
        # 2x-3.5x slower than a CTA-multiplying tile
        # (probe_dense_fp8_tile_sweep.py: N=1024 M=512 (128,128)=63.5us vs
        # (64,64)=18.4us; N=1536 M=512 (128,128)=65.5us vs (64,128)=24.6us).
        # Mirror the wide-N expected_m design where we have data. Exact M=1
        # gets the flushed common-shape decode winner (16,64). Declared prefill
        # (expected_m>128) -> (64,128): the best narrow-N tile at M>=512 for
        # both N=1024 and N=1536 across M=512..8192 (probe sweep), recovering
        # both the M~512 cliff and the large-M tail (N=1024 M=4096:
        # (64,128)=80us vs (64,64)=105us vs (128,128)=125us). Other
        # decode/small and the no-hint default use the M-independent (64,64)
        # (max CTAs; best at M<=512), preserving the one-kernel-per-(N,K) reuse
        # contract.
        if expected_m == 1 or (expected_m is None and m == 1):
            return (16, 64)
        if _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, sm_count, batch=batch):
            return (128, 128)
        if (
            expected_m is not None
            and expected_m >= 2048
            and not _use_low_sm_dense_tactics(sm_count)
            and k is not None
            and k >= 2048
        ):
            return (128, 64)
        if expected_m is not None and expected_m > 128:
            return (64, 128)
        return (64, 64)

    plan_m = expected_m if expected_m is not None else m
    if (
        not _use_low_sm_dense_tactics(sm_count)
        and plan_m <= 128
        and k is not None
        and k >= 4096
        and (n <= 4096 or (plan_m >= 64 and n <= 6144))
    ):
        return (64, 64)
    if plan_m == 1 and k is not None:
        # Flushed M=1 FP4 probe (benchmarks/probe_dense_fp4_tile_load_sweep.py)
        # across the repo's common shapes:
        #   * wide/medium N: (64,128)/TMA has the best geomean and wins nearly all
        #     shapes.
        #   * N=1024,K=5376: (64,64)/TMA wins the boundary by a small margin.
        #   * N<=512 with long K: (64,32)/TMA+swap_ab is the only clear tiny-N win.
        # Keep the tile selector tile-only; the launch planner below attaches
        # swap_ab to the narrow tile.
        if n <= 512 and k >= 4096:
            return (64, 32)
        if n <= 1024:
            return (64, 64)
        return (64, 128)

    if _use_low_sm_dense_tactics(sm_count) and 64 < plan_m <= 128:
        # On low-SM GPUs, splitting 65..128 rows across two 64-row M tiles
        # doubles DRAM weight traffic and disables evict-first loads (which
        # require max_rows <= tile_m). Keep a single 128-row covering tile;
        # GB10 sweeps favor (128, 64) through n <= 1024 and (128, 128) for
        # n >= 1280.
        return (128, 128) if n > 1024 else (128, 64)

    planned_coarse_tiles = ((plan_m + coarse_tile[0] - 1) // coarse_tile[0]) * (
        (n + coarse_tile[1] - 1) // coarse_tile[1]
    )
    if (
        not _use_low_sm_dense_tactics(sm_count)
        and 1024 <= plan_m <= 2048
        and planned_coarse_tiles < max(1, sm_count // 2)
    ):
        return (64, 128)

    # Wide-N NVFP4/FP4 decode/verify (e.g. Draft LM head N=43136, M_dft=60..80)
    # avoids the M=64->80 cliff when jumping from (64, 128) to (128, 128).
    if (
        not _use_low_sm_dense_tactics(sm_count)
        and 48 <= plan_m <= 128
        and n >= 32768
        and (n < 65536 or plan_m > 64)
    ):
        return (64, 128)

    coarse_tiles = ((m + coarse_tile[0] - 1) // coarse_tile[0]) * (
        (n + coarse_tile[1] - 1) // coarse_tile[1]
    )
    # The coarse CTA-count heuristic misses exact-small-M, wide-N cases: a wide
    # N dimension can generate plenty of CTAs even while each 128-row M tile is
    # mostly empty. Keep using the narrower 64x128 tile while the 128x128 plan
    # still leaves the GPU below the existing half-SM occupancy proxy.
    if n > 1536:
        if m <= 64:
            # Very wide outputs already expose multiple full 128-column waves.
            # A 64-column tile gives the producer/epilogue a smaller working
            # set without relying on extra K splits; keep 128 columns for
            # narrower grids where duplicating A traffic does not pay back.
            if (n + 127) // 128 >= 2 * sm_count:
                return (64, 64)
            return (64, 128)
        if m <= 256 and coarse_tiles < max(1, sm_count // 2):
            return (64, 128)
    if m <= 128 and coarse_tiles < max(1, sm_count // 2):
        if n > 1536:
            return (64, 128)
        medium_tile = (128, 64)
        medium_tiles = ((m + medium_tile[0] - 1) // medium_tile[0]) * (
            (n + medium_tile[1] - 1) // medium_tile[1]
        )
        if medium_tiles < max(1, sm_count // 2):
            return (64, 64)
        return (128, 64)
    return coarse_tile


def _use_high_sm_mxfp8_bk64_prefill(
    expected_m: Optional[int],
    n: int,
    k: Optional[int],
    sm_count: int,
    *,
    batch: int = 1,
) -> bool:
    if (
        expected_m is None
        or expected_m < 512
        or k is None
        or _use_low_sm_dense_tactics(sm_count)
    ):
        return False
    is_wo_a = n == 1024 and k == 4096
    shape_ok = (
        (n >= 4096 and k <= 1536)
        or (n == 4096 and 4096 <= k <= 6144)
        or (n >= 8192 and k <= 6144)
        or (n == 5120 and k in (2048, 4096, 8192))
        or (n == 6400 and k in (2048, 5120, 6144))
        or (n == 2048 and k == 5120)
        or (n == 1536 and k == 5120)
        or (is_wo_a and batch >= 2)
        or (expected_m >= 4096 and n == 1792 and k == 5120)
    )
    if not shape_ok:
        return False
    m_tiles = (expected_m + 127) // 128
    n_tiles = (n + 127) // 128
    cta_count = m_tiles * n_tiles * max(int(batch), 1)
    if expected_m < 2048 or is_wo_a:
        if sm_count < 128:
            return False
        if expected_m < 1024 and not is_wo_a:
            min_ctas = sm_count
        else:
            min_ctas = (
                (3 * sm_count) // 2
                if is_wo_a or (n == 4096 and k == 4096) or (n == 5120 and k == 8192)
                else 2 * sm_count
            )
        return cta_count >= min_ctas
    return True


def _use_low_sm_mxfp8_large_prefill_bk64(
    expected_m: Optional[int],
    n: int,
    k: Optional[int],
    sm_count: int,
    *,
    batch: int = 1,
    plain_fp8: bool = False,
    l2_cache_bytes: Optional[int] = None,
) -> bool:
    """Select (128, 128) BK64 for low-SM Blackwell MXFP8 prefill.

    Preserves the existing expected_m >= 4096, n >= 3072, 2048 <= k <= 6144
    window across all batches and FP8 recipes, and broadens single-batch
    block-scaled MXFP8 (batch == 1, plain_fp8=False) across explicit
    expected_m >= 1024 and k >= 2048 shapes. When the activation footprint
    exceeds low-SM L2 capacity (expected_m >= 4096 or expected_m * k > 16 MiB),
    L2 swizzling depends on the largest power-of-two divisor of ceil(N / 128):
    odd N-tile counts drop to swizzle_size=1 and regress for N < 3072, while
    deep K (8192 < k <= 17408) requires at least 4-way swizzling
    (ceil(N / 128) % 4 == 0).
    """
    if (
        expected_m is None
        or expected_m < 1024
        or k is None
        or k < 2048
        or not _use_low_sm_dense_tactics(sm_count)
    ):
        return False
    if expected_m >= 4096 and n >= 3072 and k <= 6144:
        return True
    if batch != 1 or plain_fp8:
        return False
    n_tiles = (n + 127) // 128
    if k > 8192:
        max_k = 17408 if expected_m >= 2048 else 10240
        if k > max_k or n < 1536 or n_tiles % 4 != 0:
            return False
    if _use_low_sm_mxfp8_bk64_large_m_unroll(
        expected_m, n, k, l2_cache_bytes=l2_cache_bytes
    ):
        return True
    if n_tiles % 2 != 0:
        return False
    if expected_m >= 3072:
        return n >= 512
    if expected_m >= 1536:
        return n >= 1024
    return n >= 2048


def _select_mxfp8_tile_k(
    m: int,
    n: int,
    k: int,
    expected_m: Optional[int],
    sm_count: int,
    *,
    batch: int = 1,
    plain_fp8: bool = False,
    l2_cache_bytes: Optional[int] = None,
) -> int:
    if k % 128 != 0 and k % 64 == 0:
        return 64
    plan_m = expected_m if expected_m is not None else m
    if _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, sm_count, batch=batch):
        return 64
    if _use_low_sm_mxfp8_large_prefill_bk64(
        expected_m,
        n,
        k,
        sm_count,
        batch=batch,
        plain_fp8=plain_fp8,
        l2_cache_bytes=l2_cache_bytes,
    ):
        return 64
    if (
        expected_m is not None
        and k <= 1024
        and n >= 4096
        and _use_low_sm_dense_tactics(sm_count)
    ):
        medium_prefill_bk64 = (
            1536 <= plan_m <= 2048 and (n + 127) // 128 <= 2 * sm_count
        )
        return 64 if medium_prefill_bk64 else 128
    if (
        1536 <= plan_m <= 2048
        and n >= 4096
        and k >= 2048
        and _use_low_sm_dense_tactics(sm_count)
        and (expected_m is None or batch != 1 or plain_fp8)
    ):
        return 64
    # Keep tile M and K tied for the short-K, wide-output prefill plan.
    if (
        expected_m is not None
        and expected_m >= 2048
        and (n, k) == (16384, 1024)
        and _use_low_sm_dense_tactics(sm_count)
    ):
        return 128
    # BK64 is an explicitly hinted production specialization. Choosing it from
    # live M when expected_m is absent would change both tile K and generated
    # code at M=2048, violating the no-hint frozen-resolution reuse contract.
    hinted_bk64 = (
        expected_m is not None
        and expected_m >= 2048
        and ((n >= 16384 and k <= 1024) or (n, k) == (4096, 4096))
    )
    return 64 if hinted_bk64 else 128


def _select_fp4_tile_k(
    m: int,
    n: int,
    k: int,
    expected_m: Optional[int],
    sm_count: int,
    mma_tiler_mn: Tuple[int, int],
) -> int:
    """Select the staged K depth for prequantized NVFP4 GEMM."""
    plan_m = expected_m if expected_m is not None else m
    if _use_low_sm_dense_tactics(sm_count):
        if plan_m <= 256 and k >= 512 and k % 256 == 0:
            return 256
        return 128
    if plan_m <= 128 and k >= 4096 and k % 256 == 0:
        tile_n = mma_tiler_mn[1]
        n_tiles = (n + tile_n - 1) // tile_n
        minimum_tiles = (sm_count + 2) // 3 if plan_m >= 48 else sm_count + 1
        if tile_n <= 64 or n_tiles >= minimum_tiles:
            return 256
    return 128


def _supports_dense_swap_ab(
    *,
    l: int,
    ab_dtype: str,
    sf_vec_size: int,
    is_mxfp8: bool,
    block_fp8: bool,
    k: int,
) -> bool:
    return l == 1 and (
        (ab_dtype == "float4_e2m1fn" and sf_vec_size == 16)
        or (is_mxfp8 and not block_fp8 and k % 128 == 0)
    )


def _select_swapped_output_storage(
    *,
    use_default_output_storage: bool,
    supports_swap_ab: bool,
    output_requires_swapped_store: bool,
    is_mxfp8: bool,
    block_fp8: bool,
    n: int,
) -> bool:
    return (
        use_default_output_storage
        and supports_swap_ab
        and (output_requires_swapped_store or (is_mxfp8 and not block_fp8 and n < 64))
    )


def _infer_explicit_tile_swap_ab(
    mma_tiler_mn: Tuple[int, int],
    *,
    supports_swap_ab: bool,
    output_requires_swapped_store: bool,
) -> bool:
    tile_requires_swap_ab = mma_tiler_mn[0] >= 64 and mma_tiler_mn[1] < 64
    return supports_swap_ab and (tile_requires_swap_ab or output_requires_swapped_store)


def _validate_mxfp8_bk64_plan(
    tile_k: int,
    mma_tiler_mn: Tuple[int, int],
    swap_ab: bool,
    *,
    allow_short_m: bool = False,
) -> None:
    if tile_k == 64 and (swap_ab or (not allow_short_m and mma_tiler_mn[0] != 128)):
        raise ValueError(
            "MXFP8 BK64 packed-scale staging requires an unswapped "
            f"128-row tile, got tile={mma_tiler_mn}, swap_ab={swap_ab}"
        )


def _select_default_dense_gemm_plan(
    m: int,
    n: int,
    k: int,
    sm_count: int,
    *,
    is_mxfp8: bool,
    is_mxfp6: bool = False,
    block_fp8: bool = False,
    plain_fp8: bool = False,
    expected_m: Optional[int] = None,
    select_swapped_output_storage: bool = False,
    allow_fp4_swap: bool = True,
    batch: int = 1,
    l2_cache_bytes: Optional[int] = None,
) -> _DenseGemmPlan:
    tile = _select_default_mma_tiler_mn(
        m,
        n,
        sm_count,
        is_mxfp8=is_mxfp8,
        is_mxfp6=is_mxfp6,
        expected_m=expected_m,
        k=k,
        batch=batch,
    )
    plan_m = expected_m if expected_m is not None else m
    if block_fp8 and _select_block_fp8_decode_slices(plan_m, n, k, sm_count) > 1:
        tile = (32, 64)
    elif block_fp8 and not _use_low_sm_dense_tactics(sm_count) and plan_m >= 2048:
        tile = (64, 128)
    elif block_fp8 and not _use_low_sm_dense_tactics(sm_count) and 96 <= plan_m <= 128:
        work_tiles = ((plan_m + 63) // 64) * ((n + 127) // 128)
        if (sm_count + 1) // 2 <= work_tiles <= sm_count:
            tile = (64, 128)
    elif (
        is_mxfp8
        and not block_fp8
        and not select_swapped_output_storage
        and expected_m is not None
        and 32 < expected_m <= 128
        and _use_low_sm_dense_tactics(sm_count)
    ):
        # On low-SM Blackwell (GB10, 48 SMs), 32x128 (or 64x64 for n<=1536) splits
        # medium-batch MXFP8 across 2-4 M tiles, reloading weights and
        # disqualifying TMA evict_first (which requires max_rows <= tile_m).
        # Keeping one covering M tile ((64, 128) for 32<M<=64 on N>1536, and
        # (128, 64) for 64<M<=128) reads weights once and unlocks evict_first.
        if expected_m <= 64:
            if n > 1536:
                tile = (64, 128)
        else:
            tile = (128, 64)
    elif (
        is_mxfp8
        and not block_fp8
        and k <= 1024
        and n >= 4096
        and _use_low_sm_dense_tactics(sm_count)
    ):
        n_tiles_128 = (n + 127) // 128
        if plan_m <= 6:
            # Short-K decode is output-grid-bound. A 64-column tile supplies
            # at least one full CTA wave down through TP=8 while preserving
            # the two-CTA occupancy policy for the 16-row MMA tile.
            tile = (16, 64)
        elif 1536 <= plan_m <= 2048 and n_tiles_128 <= 2 * sm_count:
            # Smaller medium-prefill shards benefit from BK64 scale staging;
            # wider grids retain the 64x128/BK128 plan.
            tile = (128, 128)
        elif plan_m > 128:
            tile = (64, 128)
    elif (
        is_mxfp8
        and not block_fp8
        and plan_m <= 6
        and k % (4 * 128) == 0
        and 4096 <= k <= 6144
        and (n + 63) // 64 >= sm_count
        and _use_low_sm_dense_tactics(sm_count)
    ):
        # The four-slice decode kernel uses one 64-column CTA per output tile.
        # Select the jointly tuned 32-row tile only once that grid spans a full
        # SM wave; smaller grids retain the direct 16-row plan.
        tile = (32, 64)
    elif (
        is_mxfp8
        and not block_fp8
        and _use_low_sm_mxfp8_large_prefill_bk64(
            expected_m,
            n,
            k,
            sm_count,
            batch=batch,
            plain_fp8=plain_fp8,
            l2_cache_bytes=l2_cache_bytes,
        )
    ):
        tile = (128, 128)
    elif (
        is_mxfp8
        and not block_fp8
        and 1536 <= plan_m <= 2048
        and n >= 4096
        and k >= 2048
        and _use_low_sm_dense_tactics(sm_count)
        and (expected_m is None or batch != 1 or plain_fp8)
    ):
        # Across Qwen TP=1/2/4/8 and the N=4096 K-boundary corpus, the
        # 128x128/BK64 plan is the bounded medium-prefill winner. The M bounds
        # exclude measured 1024 and 3072 counterexamples.
        tile = (128, 128)
    elif (
        is_mxfp8
        and not block_fp8
        and 512 <= plan_m <= 3072
        and 1536 < n < 4096
        and _use_low_sm_dense_tactics(sm_count)
    ):
        # A narrow-wide output does not provide enough 128-column tiles to
        # offset repeated B loads from the 64-row prefill default. Doubling M
        # while halving N preserves the output grid and wins throughout the
        # qualified prefill window; M=4096 counterexamples retain 64x128.
        tile = (128, 64)
    if (
        block_fp8
        and 96 <= plan_m <= 128
        and k >= 8192
        and (n + 127) // 128 < sm_count
        and _use_low_sm_dense_tactics(sm_count)
    ):
        # Deep-K medium batches benefit from B reuse before the full prefill
        # regime begins; the narrow output grid remains a full M-expanded wave.
        tile = (128, 128)
    if (
        is_mxfp8
        and not block_fp8
        and expected_m is not None
        and expected_m <= 8
        and k >= 8192
        and (n + 127) // 128 < sm_count
    ):
        # A deep-K, narrow-N decode shape otherwise exposes fewer than one
        # 128-column wave and falls back to split-K. Two 64-column waves keep
        # the same CTA parallelism without partial-output reduction.
        tile = (16, 64)
    elif (
        is_mxfp8
        and not block_fp8
        and expected_m is not None
        and expected_m >= 2048
        and k >= 8192
        and (n + 127) // 128 < sm_count
        and not _use_high_sm_mxfp8_bk64_prefill(expected_m, n, k, sm_count, batch=batch)
    ):
        # Deep-K prefill reloads the full weight matrix once per M tile. A
        # 128-row tile halves those reloads while the large M dimension still
        # leaves a deeply oversubscribed grid. Large-SM grids retain 64 output
        # columns to expose enough independent CTAs.
        tile = (128, 128) if _use_low_sm_dense_tactics(sm_count) else (128, 64)
    if (
        block_fp8
        and expected_m is not None
        and expected_m >= 2048
        and k >= 10240
        and _use_low_sm_dense_tactics(sm_count)
    ):
        # Block-FP8 accumulates and rescales every K128 stage. Deep-K prefill
        # benefits from doubling tile M: it halves the number of CTAs that
        # reload each weight/scaling block without starving the large-M grid.
        tile = (128, 128)
    if not is_mxfp8 and not is_mxfp6 and not allow_fp4_swap and tile[1] < 64:
        tile = (tile[0], 64)
    plan = _DenseGemmPlan(
        mma_tiler_mn=tile,
        load_path="tma",
        swap_ab=(not is_mxfp8 and not is_mxfp6 and tile[1] < 64),
    )
    if (
        not is_mxfp8
        and not is_mxfp6
        and allow_fp4_swap
        and select_swapped_output_storage
    ):
        if plan.swap_ab:
            return plan
        swapped_tile = (128, 64) if tile == (64, 128) else tile
        return _DenseGemmPlan(swapped_tile, plan.load_path, True)
    if not (
        is_mxfp8 and not block_fp8 and k % 128 == 0 and select_swapped_output_storage
    ):
        return plan

    # Swapping operands reverses the logical MMA tile axes. Transpose the
    # tuned default so expected-M, N, K, and SM-count policy remains intact.
    # A 64x32 tile gives the qualified narrow-output path more independent N
    # tiles than the square default without changing the public output shape.
    swapped_tile = (
        (64, 32) if n < 64 or (n <= 256 and tile == (64, 64)) else (tile[1], tile[0])
    )
    return _DenseGemmPlan(swapped_tile, plan.load_path, True)


_LOW_SM_NVFP4_L2_SPILL_BYTES = l2_working_set_threshold_bytes(
    DEFAULT_SM121_L2_CACHE_BYTES
)


def _nvfp4_l2_spill_bytes(l2_cache_bytes: Optional[int] = None) -> int:
    """Return the NVFP4 L2 spill threshold ``(2 * l2) // 3`` in bytes."""
    if l2_cache_bytes is None:
        return _LOW_SM_NVFP4_L2_SPILL_BYTES
    resolved_l2 = resolve_l2_cache_bytes(
        compute_capability=(12, 1),
        l2_cache_size=l2_cache_bytes,
    )
    return l2_working_set_threshold_bytes(resolved_l2)


def _select_dense_swizzle_cap(
    *,
    ab_dtype: str,
    sf_vec_size: int,
    m: int,
    n: int,
    k: int,
    expected_m: Optional[int],
    mma_tiler_mn: Tuple[int, int],
    tile_k: int,
    sm_count: int,
    policy: _DenseGemmPolicy,
    is_mxfp8: bool,
    block_fp8: bool,
    plain_fp8: bool,
    is_mxfp6: bool,
    swap_ab: bool,
    l2_cache_bytes: Optional[int] = None,
) -> int:
    """Select the N-raster swizzle cap for dense GEMM lowering and launch."""
    tiler_mn = tuple(mma_tiler_mn)
    plan_m = expected_m if expected_m is not None else m
    if (
        is_mxfp8
        and not block_fp8
        and not plain_fp8
        and not is_mxfp6
        and tile_k == 64
        and not swap_ab
        and tiler_mn in ((128, 128), (128, 256))
        and 1024 <= plan_m < 4096
        and (policy.preserve_raster or not policy.large_m_unroll)
    ):
        return 8
    # On low-SM Blackwell (GB10, 48 SMs, 24 MiB L2), native W4A4 NVFP4 prefill
    # inputs (A + SFA = M * K * 9/16 bytes) spill L2 once A + SFA exceeds
    # 16 MiB. Non-1024-aligned N shapes otherwise drop to swizzle_size=1 and
    # reload A on every N-tile. Enabling 8-way swizzling with OOB phantom-tile
    # skip preserves exact outputs while keeping smaller L2-resident M*K
    # regimes unswizzled and preserving frozen-resolution M-independence when
    # expected_m is absent.
    if (
        ab_dtype == "float4_e2m1fn"
        and sf_vec_size == 16
        and not swap_ab
        and policy.split_k_slices <= 1
        and tiler_mn == (128, 128)
        and tile_k in (128, 256)
        and _use_low_sm_dense_tactics(sm_count)
        and _dense_gemm_config._DENSE_GEMM_OOB_TILE_SKIP
        and expected_m is not None
        and expected_m * k * 9 > _nvfp4_l2_spill_bytes(l2_cache_bytes) * 16
        and n % 1024 != 0
        and (n + 127) // 128 >= 8
    ):
        return 8
    return 16
