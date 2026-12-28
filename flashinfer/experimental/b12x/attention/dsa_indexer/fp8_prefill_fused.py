# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused multi-query planar-FP8 prefill DSA indexer kernel.

Scores a tile of queries directly against paged planar-FP8 index keys in shared
memory using SM120/SM121 FP8 tensor cores (``mma.sync.aligned.m16n8k32``) and
maintains a bounded per-query candidate carry buffer trimmed via exact
512-thread in-SMEM 10+10+6+6 radix selection inside the quiescent K stage.
Eliminates materializing dense ``[M, chunk_k]`` FP32 logits in global memory.
"""

from __future__ import annotations

from functools import lru_cache
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compiler import (
    KernelCompileSpec,
    launch as b12x_launch,
    tensor_compile_fact,
)
from b12x._lib.intrinsics.math import fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_pred,
    cp_async4_shared_global_pred_l2_256b,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.utils.device import current_cuda_stream, effective_cooperative_sms
from b12x._lib.utils.l2 import _offline_compile_ordinal, resolve_l2_cache_bytes
from b12x.attention.dsa_indexer.contiguous_kernel import (
    _INDEX_HEAD_DIM,
    _permuted_offset_128b,
    _smem_addr_from_b128_offset,
    _to_kernel_tensor,
)
from b12x.attention.dsa_indexer.tiled_topk import (
    _smem_ld,
    _smem_red_add,
    _smem_st,
)

_PAGE_SIZE = 64
_FP8_PREFILL_FUSED_Q_TILE = 16
_FP8_PREFILL_FUSED_Q_TILES = (16, 32, 48)
_FP8_PREFILL_FUSED_MAX_Q_SMEM_BYTES = 28672
_FP8_PREFILL_FUSED_THREADS = 512
_FP8_PREFILL_FUSED_WARPS = _FP8_PREFILL_FUSED_THREADS // 32
_FP8_PREFILL_FUSED_PAGES_PER_STEP = 4
_FP8_PREFILL_FUSED_STEP_TOKENS = _FP8_PREFILL_FUSED_PAGES_PER_STEP * _PAGE_SIZE
_FP8_PREFILL_FUSED_TOPK_MAX = 2048
_FP8_PREFILL_FUSED_CARRY_CAP_MAX = 4096
_FP8_PREFILL_FUSED_MAX_HEADS = 32
_FP8_PREFILL_FUSED_INLINE_MAX_HEADS = 14
_FP8_PREFILL_FUSED_HEAD_CHUNK = 8


@dsl_user_op
def _raw_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@cute.jit
def _raw_bits_to_sortable_u32(bits: Uint32) -> Uint32:
    """Bijectively map IEEE-754 float32 raw bits to an order-preserving uint32 key."""
    sign = bits & Uint32(0x80000000)
    result = Uint32(0)
    if sign != Uint32(0):
        result = ~bits
    else:
        result = bits | Uint32(0x80000000)
    return result


@cute.jit
def _sortable_u32_to_raw_bits(key: Uint32) -> Uint32:
    """Exact inverse of ``_raw_bits_to_sortable_u32``."""
    sign = key & Uint32(0x80000000)
    result = Uint32(0)
    if sign != Uint32(0):
        result = key & Uint32(0x7FFFFFFF)
    else:
        result = ~key
    return result


@dsl_user_op
def _ctz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _retire_u32_and_sync_warp(val: Uint32, *, loc=None, ip=None) -> Uint32:
    """Force a pending load into ``val`` to retire in all 32 lanes before warp sync.

    Executes a data-dependent ``vote.sync.ballot.b32`` + ``bar.warp.sync`` with
    a compiler memory clobber so neither LLVM nor PTXAS can sink ``LDG val``
    past the barrier or hoist subsequent in-place ``STG`` instructions before it.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .b32 m; setp.ne.u32 p, $1, 0; "
            "vote.sync.ballot.b32 m, p, 0xffffffff; "
            "bar.warp.sync 0xffffffff; mov.b32 $0, $1; }",
            "=r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _align_up(value: int, multiple: int) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


def _wave_count(max_q_rows: int, q_tile: int, num_sms: int) -> int:
    num_tiles = max(1, (int(max_q_rows) + int(q_tile) - 1) // int(q_tile))
    return max(1, (num_tiles + max(1, int(num_sms)) - 1) // max(1, int(num_sms)))


def _device_l2_cache_bytes(device: torch.device | str | None) -> int | None:
    """Return hardware L2 cache bytes for a resolved live or offline CUDA device."""
    if device is None or not torch.cuda.is_available():
        return None
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if (
        dev.index is None
        and not torch.cuda.is_initialized()
        and _offline_compile_ordinal() is None
    ):
        return None
    return resolve_l2_cache_bytes(dev)


def fp8_prefill_fused_carry_cap(topk: int) -> int:
    """Bounded per-query carry capacity (multiple of 512, strictly > topk + 256)."""
    topk = int(topk)
    if topk <= 0 or topk > _FP8_PREFILL_FUSED_TOPK_MAX:
        raise ValueError(
            f"fp8 prefill fused indexer requires 0 < topk <= {_FP8_PREFILL_FUSED_TOPK_MAX}, got {topk}"
        )
    return _align_up(max(2 * topk, topk + 1024), 512)


def _fp8_prefill_fused_q_smem_heads(num_heads: int) -> int:
    """Return the number of query heads held in shared memory per CTA."""
    num_heads = int(num_heads)
    if num_heads > _FP8_PREFILL_FUSED_INLINE_MAX_HEADS:
        return _FP8_PREFILL_FUSED_HEAD_CHUNK
    return num_heads


def fp8_prefill_fused_q_tile(
    num_heads: int,
    *,
    max_q_rows: int | None = None,
    num_sms: int | None = None,
    topk: int | None = None,
    l2_cache_bytes: int | None = None,
) -> int:
    """Queries-per-CTA tile sized for wave balance, L2 carry residency, and 99 KB SMEM.

    Returns ``16`` when ``num_heads > 14`` (chunked-head mode) or when called
    without ``max_q_rows``/``num_sms``. When live SM and L2 geometry are
    supplied for ``num_heads <= 14``, picks the smallest tile in
    ``(16, 32, 48)`` that fits shared memory and keeps active carry scratch
    within ``75%`` of L2 while strictly reducing CTA waves without increasing
    per-SM query work.
    """
    num_heads = int(num_heads)
    if num_heads <= 0 or num_heads > _FP8_PREFILL_FUSED_MAX_HEADS:
        raise ValueError(
            f"fp8 prefill fused indexer requires 0 < num_heads <= {_FP8_PREFILL_FUSED_MAX_HEADS}, got {num_heads}"
        )
    if num_heads > _FP8_PREFILL_FUSED_INLINE_MAX_HEADS:
        return _FP8_PREFILL_FUSED_Q_TILE
    if max_q_rows is None or num_sms is None:
        return _FP8_PREFILL_FUSED_Q_TILE
    rows = max(1, int(max_q_rows))
    sms = max(1, int(num_sms))
    ccap = fp8_prefill_fused_carry_cap(
        _FP8_PREFILL_FUSED_TOPK_MAX if topk is None else int(topk)
    )
    q_smem_heads = _fp8_prefill_fused_q_smem_heads(num_heads)
    best_qt = _FP8_PREFILL_FUSED_Q_TILE
    best_waves = _wave_count(rows, best_qt, sms)
    l2_budget = (
        (3 * int(l2_cache_bytes)) // 4
        if l2_cache_bytes is not None and int(l2_cache_bytes) > 0
        else None
    )
    for qt in _FP8_PREFILL_FUSED_Q_TILES[1:]:
        if qt * q_smem_heads * _INDEX_HEAD_DIM > _FP8_PREFILL_FUSED_MAX_Q_SMEM_BYTES:
            continue
        waves = _wave_count(rows, qt, sms)
        if waves >= best_waves:
            continue
        if waves * qt > best_waves * best_qt:
            continue
        if l2_budget is not None:
            ctas = max(1, min((rows + qt - 1) // qt, sms))
            carry_bytes = ctas * qt * ccap * 8
            if carry_bytes > l2_budget:
                continue
        best_waves = waves
        best_qt = qt
    return best_qt


def _resolve_fp8_prefill_fused_q_tile(
    *,
    max_q_rows: int,
    num_heads: int,
    device: torch.device | str | None = None,
    q_tile: int | None = None,
    topk: int | None = None,
    reserve_sms: int = 0,
    available_sms: int | None = None,
) -> tuple[int, int]:
    """Resolve ``(effective_sms, q_tile)`` consistently across CTA and scratch planners."""
    if device is None:
        sms = int(available_sms) if available_sms else 48
        l2_bytes = None
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            sms = int(available_sms) if available_sms else 48
            l2_bytes = None
        else:
            sms = effective_cooperative_sms(
                dev, reserve_sms, available_sms=available_sms
            )
            l2_bytes = _device_l2_cache_bytes(dev)
    if q_tile is None:
        qt = (
            fp8_prefill_fused_q_tile(
                num_heads,
                max_q_rows=max_q_rows,
                num_sms=sms,
                topk=topk,
                l2_cache_bytes=l2_bytes,
            )
            if l2_bytes is not None
            else fp8_prefill_fused_q_tile(num_heads)
        )
    else:
        qt = int(q_tile)
    return sms, qt


def fp8_prefill_fused_num_ctas(
    *,
    max_q_rows: int,
    num_heads: int,
    device: torch.device | str | None = None,
    q_tile: int | None = None,
    topk: int | None = None,
    reserve_sms: int = 0,
    available_sms: int | None = None,
) -> int:
    """Number of persistent 512-thread CTAs (1 CTA/SM) allocated for this plan."""
    sms, qt = _resolve_fp8_prefill_fused_q_tile(
        max_q_rows=max_q_rows,
        num_heads=num_heads,
        device=device,
        q_tile=q_tile,
        topk=topk,
        reserve_sms=reserve_sms,
        available_sms=available_sms,
    )
    num_tiles = max(1, (int(max_q_rows) + qt - 1) // qt)
    return max(1, min(num_tiles, sms))


def fp8_prefill_fused_scratch_shapes(
    *,
    max_q_rows: int,
    num_heads: int,
    topk: int,
    device: torch.device | str | None = None,
    q_tile: int | None = None,
    carry_cap: int | None = None,
    reserve_sms: int = 0,
    available_sms: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(num_ctas, q_tile, carry_cap)`` for packed 64-bit carry scratch."""
    sms, qt = _resolve_fp8_prefill_fused_q_tile(
        max_q_rows=max_q_rows,
        num_heads=num_heads,
        device=device,
        q_tile=q_tile,
        topk=topk,
        reserve_sms=reserve_sms,
        available_sms=available_sms,
    )
    num_tiles = max(1, (int(max_q_rows) + qt - 1) // qt)
    num_ctas = max(1, min(num_tiles, sms))
    ccap = fp8_prefill_fused_carry_cap(topk) if carry_cap is None else int(carry_cap)
    return num_ctas, qt, ccap


def fp8_prefill_fused_auto_env_enabled() -> bool:
    """Return whether ``B12X_FUSED_FP8_PREFILL`` enables SM121 auto-selection."""
    raw = os.getenv("B12X_FUSED_FP8_PREFILL", "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


def supports_fp8_prefill_fused(
    *,
    num_heads: int,
    head_dim: int,
    page_size: int,
    topk: int,
    shared_page_table: bool,
    score_mode: str = "dsa",
    force_newest_tokens: int = 0,
    dcp_world_size: int = 1,
    k_cache_row_stride: int | None = None,
    k_cache_alignment: int | None = None,
    q_fp8_alignment: int | None = None,
) -> bool:
    """Return whether a planar-FP8 indexer call can run on the fused prefill kernel."""
    if k_cache_row_stride is not None and int(k_cache_row_stride) % 16 != 0:
        return False
    if k_cache_alignment is not None and int(k_cache_alignment) < 16:
        return False
    if q_fp8_alignment is not None and int(q_fp8_alignment) < 16:
        return False
    return (
        bool(shared_page_table)
        and str(score_mode) == "dsa"
        and int(head_dim) == _INDEX_HEAD_DIM
        and int(page_size) == _PAGE_SIZE
        and 0 < int(num_heads) <= _FP8_PREFILL_FUSED_MAX_HEADS
        and 0 < int(topk) <= _FP8_PREFILL_FUSED_TOPK_MAX
        and int(force_newest_tokens) == 0
        and int(dcp_world_size) == 1
    )


_FP8_PREFILL_FUSED_AUTO_MIN_Q_ROWS = 512
_FP8_PREFILL_FUSED_AUTO_MIN_WIDTH = 32768


def resolve_fp8_prefill_fused_auto(
    *,
    num_heads: int,
    head_dim: int,
    page_size: int,
    topk: int,
    max_q_rows: int,
    max_width_tokens: int,
    shared_page_table: bool,
    compute_capability: tuple[int, int] | None,
    score_mode: str = "dsa",
    force_newest_tokens: int = 0,
    dcp_world_size: int = 1,
    k_cache_row_stride: int | None = None,
    k_cache_alignment: int | None = None,
    q_fp8_alignment: int | None = None,
) -> bool:
    """Return whether ``route="auto"`` selects the fused FP8 prefill kernel.

    Default ``route="auto"`` retains ``packed_contiguous`` so fixed-capacity
    serving plans do not regress on short live contexts or small query batches.
    Setting ``B12X_FUSED_FP8_PREFILL=1`` opts ``route="auto"`` into
    ``prefill_fused`` on SM121 long-context 4-head planar-FP8 prefill plans
    (``max_q_rows >= 512``, ``max_width_tokens >= 32768``, 16-byte-aligned
    cache stride and operand pointers when declared). Callers can also select
    ``route="prefill_fused"`` explicitly without the environment variable.
    """
    if not fp8_prefill_fused_auto_env_enabled():
        return False
    if compute_capability != (12, 1):
        return False
    if int(num_heads) != 4:
        return False
    if int(max_q_rows) < _FP8_PREFILL_FUSED_AUTO_MIN_Q_ROWS:
        return False
    if int(max_width_tokens) < _FP8_PREFILL_FUSED_AUTO_MIN_WIDTH:
        return False
    return supports_fp8_prefill_fused(
        num_heads=num_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        shared_page_table=shared_page_table,
        score_mode=score_mode,
        force_newest_tokens=force_newest_tokens,
        dcp_world_size=dcp_world_size,
        k_cache_row_stride=k_cache_row_stride,
        k_cache_alignment=k_cache_alignment,
        q_fp8_alignment=q_fp8_alignment,
    )


@cute.jit
def _block_hist1024_find_bin(
    hist_addr: Int32,
    wsum_addr: Int32,
    rem_k: Int32,
    warp: Int32,
    lane: Int32,
):
    """512-thread 1024-bin suffix scan that zeroes ``hist_addr`` in-place (2 barriers)."""
    b = warp * Int32(64) + lane * Int32(2)
    v0 = _smem_ld(hist_addr, b)
    v1 = _smem_ld(hist_addr, b + Int32(1))
    _smem_st(hist_addr, b, Int32(0))
    _smem_st(hist_addr, b + Int32(1), Int32(0))

    pair_sum = v0 + v1
    wsum = pair_sum
    for delta in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_down(wsum, offset=1 << delta)
        if lane < Int32(32 - (1 << delta)):
            wsum = wsum + other

    after_lane = cute.arch.shuffle_sync_down(wsum, offset=1)
    if lane == Int32(31):
        after_lane = Int32(0)

    if lane == Int32(0):
        _smem_st(wsum_addr, warp, wsum)
    cute.arch.sync_threads()

    ws = _smem_ld(wsum_addr, lane) if lane < Int32(16) else Int32(0)
    ws_suf = ws
    for delta in cutlass.range_constexpr(4):
        other = cute.arch.shuffle_sync_down(ws_suf, offset=1 << delta)
        if lane < Int32(16 - (1 << delta)):
            ws_suf = ws_suf + other

    gt_w = cute.arch.shuffle_sync_down(ws_suf, offset=1)
    if lane >= Int32(15):
        gt_w = Int32(0)

    is_win_w = (lane < Int32(16)) & (ws_suf >= rem_k) & (gt_w < rem_k)
    wm = Uint32(cute.arch.vote_ballot_sync(is_win_w))
    win_w = _ctz_u32(wm)
    after_win_w = cute.arch.shuffle_sync(gt_w, win_w)

    if warp == win_w:
        ge0 = pair_sum + after_lane + after_win_w
        gt0 = v1 + after_lane + after_win_w
        gt1 = after_lane + after_win_w
        if (ge0 >= rem_k) & (gt0 < rem_k):
            _smem_st(wsum_addr, Int32(32), b)
            _smem_st(wsum_addr, Int32(33), gt0)
            _smem_st(wsum_addr, Int32(34), v0)
        elif (gt0 >= rem_k) & (gt1 < rem_k):
            _smem_st(wsum_addr, Int32(32), b + Int32(1))
            _smem_st(wsum_addr, Int32(33), gt1)
            _smem_st(wsum_addr, Int32(34), v1)
    cute.arch.sync_threads()

    thr_bin = _smem_ld(wsum_addr, Int32(32))
    thr_gt = _smem_ld(wsum_addr, Int32(33))
    thr_cnt = _smem_ld(wsum_addr, Int32(34))
    return thr_bin, thr_gt, thr_cnt


@cute.jit
def _warp_hist64_find_bin(
    hist_addr: Int32,
    rem_k: Int32,
    lane: Int32,
):
    """Warp-local 64-bin suffix scan (zero CTA barriers, identical across all warps)."""
    b = lane * Int32(2)
    v0 = _smem_ld(hist_addr, b)
    v1 = _smem_ld(hist_addr, b + Int32(1))

    pair_sum = v0 + v1
    wsum = pair_sum
    for delta in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_down(wsum, offset=1 << delta)
        if lane < Int32(32 - (1 << delta)):
            wsum = wsum + other

    after_lane = cute.arch.shuffle_sync_down(wsum, offset=1)
    if lane == Int32(31):
        after_lane = Int32(0)

    found = False
    my_bin = Int32(0)
    my_gt = Int32(0)
    my_cnt = Int32(0)

    ge0 = pair_sum + after_lane
    gt0 = v1 + after_lane
    gt1 = after_lane
    if (ge0 >= rem_k) & (gt0 < rem_k):
        found = True
        my_bin = b
        my_gt = gt0
        my_cnt = v0
    elif (gt0 >= rem_k) & (gt1 < rem_k):
        found = True
        my_bin = b + Int32(1)
        my_gt = gt1
        my_cnt = v1

    bm = Uint32(cute.arch.vote_ballot_sync(found))
    win_lane = _ctz_u32(bm)
    thr_bin = cute.arch.shuffle_sync(my_bin, win_lane)
    thr_gt = cute.arch.shuffle_sync(my_gt, win_lane)
    thr_cnt = cute.arch.shuffle_sync(my_cnt, win_lane)
    return thr_bin, thr_gt, thr_cnt


@cute.jit
def _block_radix_select_smem(
    carry_u32: cute.Tensor,
    score_base: Int64,
    n_total: Int32,
    topk_static: cutlass.Constexpr[int],
    tx: Int32,
    warp: Int32,
    lane: Int32,
    stage_addr: Int32,
    wsum_addr: Int32,
):
    """Exact 512-thread 10+10+6+6 radix select inside a single 32 KiB K stage.

    Layout inside ``stage_addr`` (32,768 B, leaving the other K stage untouched):
      - ``[0, 16384)``: ``keys_addr`` (``Uint32[4096]`` sortable score keys)
      - Phase A ``[16384, 20480)``: ``hist_addr`` (``Int32[1024]`` histogram)
      - Phase B ``[16384, 24576)``: ``kept_pos_addr`` (``Int32[2048]`` source indices)
      - Phase B ``[24576, 32768)``: ``kept_key_addr`` (``Uint32[2048]`` sortable keys)

    Reads global ``carry_u32[score_base ..]`` once in 4-way coalesced bursts and
    scatters the exact ``topk_static`` winners deterministically without atomics.
    """
    keys_addr = stage_addr
    hist_addr = stage_addr + Int32(16384)
    kept_pos_addr = stage_addr + Int32(16384)
    kept_key_addr = stage_addr + Int32(24576)

    # Zero 1024-bin histogram (2 stores/thread).
    _smem_st(hist_addr, tx * Int32(2), Int32(0))
    _smem_st(hist_addr, tx * Int32(2) + Int32(1), Int32(0))
    cute.arch.sync_threads()

    # Pass 0: 4-way batched coalesced score loads (max n_total <= 4096 -> 2 batches).
    i0 = tx
    i1 = tx + Int32(512)
    i2 = tx + Int32(1024)
    i3 = tx + Int32(1536)
    r0 = Uint32(carry_u32[score_base + Int64(i0)]) if i0 < n_total else Uint32(0)
    r1 = Uint32(carry_u32[score_base + Int64(i1)]) if i1 < n_total else Uint32(0)
    r2 = Uint32(carry_u32[score_base + Int64(i2)]) if i2 < n_total else Uint32(0)
    r3 = Uint32(carry_u32[score_base + Int64(i3)]) if i3 < n_total else Uint32(0)
    if i0 < n_total:
        k0 = _raw_bits_to_sortable_u32(r0)
        _smem_st(keys_addr, i0, Int32(k0))
        _smem_red_add(hist_addr, Int32((k0 >> Uint32(22)) & Uint32(0x3FF)), Int32(1))
    if i1 < n_total:
        k1 = _raw_bits_to_sortable_u32(r1)
        _smem_st(keys_addr, i1, Int32(k1))
        _smem_red_add(hist_addr, Int32((k1 >> Uint32(22)) & Uint32(0x3FF)), Int32(1))
    if i2 < n_total:
        k2 = _raw_bits_to_sortable_u32(r2)
        _smem_st(keys_addr, i2, Int32(k2))
        _smem_red_add(hist_addr, Int32((k2 >> Uint32(22)) & Uint32(0x3FF)), Int32(1))
    if i3 < n_total:
        k3 = _raw_bits_to_sortable_u32(r3)
        _smem_st(keys_addr, i3, Int32(k3))
        _smem_red_add(hist_addr, Int32((k3 >> Uint32(22)) & Uint32(0x3FF)), Int32(1))

    if n_total > Int32(2048):
        i4 = tx + Int32(2048)
        i5 = tx + Int32(2560)
        i6 = tx + Int32(3072)
        i7 = tx + Int32(3584)
        r4 = Uint32(carry_u32[score_base + Int64(i4)]) if i4 < n_total else Uint32(0)
        r5 = Uint32(carry_u32[score_base + Int64(i5)]) if i5 < n_total else Uint32(0)
        r6 = Uint32(carry_u32[score_base + Int64(i6)]) if i6 < n_total else Uint32(0)
        r7 = Uint32(carry_u32[score_base + Int64(i7)]) if i7 < n_total else Uint32(0)
        if i4 < n_total:
            k4 = _raw_bits_to_sortable_u32(r4)
            _smem_st(keys_addr, i4, Int32(k4))
            _smem_red_add(
                hist_addr, Int32((k4 >> Uint32(22)) & Uint32(0x3FF)), Int32(1)
            )
        if i5 < n_total:
            k5 = _raw_bits_to_sortable_u32(r5)
            _smem_st(keys_addr, i5, Int32(k5))
            _smem_red_add(
                hist_addr, Int32((k5 >> Uint32(22)) & Uint32(0x3FF)), Int32(1)
            )
        if i6 < n_total:
            k6 = _raw_bits_to_sortable_u32(r6)
            _smem_st(keys_addr, i6, Int32(k6))
            _smem_red_add(
                hist_addr, Int32((k6 >> Uint32(22)) & Uint32(0x3FF)), Int32(1)
            )
        if i7 < n_total:
            k7 = _raw_bits_to_sortable_u32(r7)
            _smem_st(keys_addr, i7, Int32(k7))
            _smem_red_add(
                hist_addr, Int32((k7 >> Uint32(22)) & Uint32(0x3FF)), Int32(1)
            )
    cute.arch.sync_threads()

    b0, gt0, cnt0 = _block_hist1024_find_bin(
        hist_addr, wsum_addr, Int32(topk_static), warp, lane
    )
    rem_k = Int32(topk_static) - gt0
    prefix = Uint32(b0) << Uint32(22)
    pivot = Uint32(0)
    ties_to_take = Int32(0)
    if (rem_k == cnt0) & (prefix > Uint32(0)):
        pivot = prefix - Uint32(1)
        ties_to_take = Int32(0)
        rem_k = Int32(0)

    # Pass 1 (10-bit): reads keys from SMEM; hist_addr already zeroed by Pass 0.
    if rem_k > Int32(0):
        idx = tx
        while idx < n_total:
            key = Uint32(_smem_ld(keys_addr, idx))
            if (key & Uint32(0xFFC00000)) == prefix:
                _smem_red_add(
                    hist_addr, Int32((key >> Uint32(12)) & Uint32(0x3FF)), Int32(1)
                )
            idx += Int32(512)
        cute.arch.sync_threads()

        b1, gt1, cnt1 = _block_hist1024_find_bin(
            hist_addr, wsum_addr, rem_k, warp, lane
        )
        rem_k = rem_k - gt1
        prefix = prefix | (Uint32(b1) << Uint32(12))
        if (rem_k == cnt1) & (prefix > Uint32(0)):
            pivot = prefix - Uint32(1)
            ties_to_take = Int32(0)
            rem_k = Int32(0)

    # Pass 2 (6-bit, hist_addr[0..63]) and Pass 3 (6-bit, hist_addr[64..127]):
    # both regions were zeroed by Pass 1's _block_hist1024_find_bin.
    if rem_k > Int32(0):
        idx = tx
        while idx < n_total:
            key = Uint32(_smem_ld(keys_addr, idx))
            if (key & Uint32(0xFFFFF000)) == prefix:
                _smem_red_add(
                    hist_addr, Int32((key >> Uint32(6)) & Uint32(0x3F)), Int32(1)
                )
            idx += Int32(512)
        cute.arch.sync_threads()

        b2, gt2, cnt2 = _warp_hist64_find_bin(hist_addr, rem_k, lane)
        rem_k = rem_k - gt2
        prefix = prefix | (Uint32(b2) << Uint32(6))
        if (rem_k == cnt2) & (prefix > Uint32(0)):
            pivot = prefix - Uint32(1)
            ties_to_take = Int32(0)
            rem_k = Int32(0)

    if rem_k > Int32(0):
        hist3_addr = hist_addr + Int32(256)
        idx = tx
        while idx < n_total:
            key = Uint32(_smem_ld(keys_addr, idx))
            if (key & Uint32(0xFFFFFFC0)) == prefix:
                _smem_red_add(hist3_addr, Int32(key & Uint32(0x3F)), Int32(1))
            idx += Int32(512)
        cute.arch.sync_threads()

        b3, gt3, _ = _warp_hist64_find_bin(hist3_addr, rem_k, lane)
        rem_k = rem_k - gt3
        pivot = prefix | Uint32(b3)
        ties_to_take = rem_k

    # Phase B: deterministic atomic-free scatter into kept_pos_addr / kept_key_addr.
    my_gt = Int32(0)
    my_eq = Int32(0)
    idx = tx
    while idx < n_total:
        key = Uint32(_smem_ld(keys_addr, idx))
        if key > pivot:
            my_gt = my_gt + Int32(1)
        elif key == pivot:
            my_eq = my_eq + Int32(1)
        idx += Int32(512)

    w_gt = my_gt
    w_eq = my_eq
    for delta in cutlass.range_constexpr(5):
        og = cute.arch.shuffle_sync_up(w_gt, offset=1 << delta)
        oe = cute.arch.shuffle_sync_up(w_eq, offset=1 << delta)
        if lane >= Int32(1 << delta):
            w_gt = w_gt + og
            w_eq = w_eq + oe
    lane_gt_exc = w_gt - my_gt
    lane_eq_exc = w_eq - my_eq

    if lane == Int32(31):
        _smem_st(wsum_addr, warp, w_gt)
        _smem_st(wsum_addr, Int32(16) + warp, w_eq)
    cute.arch.sync_threads()

    wg = _smem_ld(wsum_addr, lane) if lane < Int32(16) else Int32(0)
    we = _smem_ld(wsum_addr, Int32(16) + lane) if lane < Int32(16) else Int32(0)
    wg_inc = wg
    we_inc = we
    for delta in cutlass.range_constexpr(4):
        og = cute.arch.shuffle_sync_up(wg_inc, offset=1 << delta)
        oe = cute.arch.shuffle_sync_up(we_inc, offset=1 << delta)
        if lane >= Int32(1 << delta):
            wg_inc = wg_inc + og
            we_inc = we_inc + oe
    total_gt = cute.arch.shuffle_sync(wg_inc, Int32(15))
    warp_gt_exc = cute.arch.shuffle_sync(wg_inc - wg, warp)
    warp_eq_exc = cute.arch.shuffle_sync(we_inc - we, warp)

    gt_pos = warp_gt_exc + lane_gt_exc
    eq_pos = warp_eq_exc + lane_eq_exc

    idx = tx
    while idx < n_total:
        key = Uint32(_smem_ld(keys_addr, idx))
        if key > pivot:
            _smem_st(kept_pos_addr, gt_pos, idx)
            _smem_st(kept_key_addr, gt_pos, Int32(key))
            gt_pos = gt_pos + Int32(1)
        elif (key == pivot) & (eq_pos < ties_to_take):
            dst = total_gt + eq_pos
            _smem_st(kept_pos_addr, dst, idx)
            _smem_st(kept_key_addr, dst, Int32(key))
            eq_pos = eq_pos + Int32(1)
        idx += Int32(512)
    cute.arch.sync_threads()


@cute.jit
def _block_compact_carry_from_smem(
    carry_u32: cute.Tensor,
    score_base: Int64,
    idx_base: Int64,
    topk_static: cutlass.Constexpr[int],
    tx: Int32,
    warp: Int32,
    lane: Int32,
    stage_addr: Int32,
    wsum_addr: Int32,
    s_cutoff: cute.Tensor,
    s_count: cute.Tensor,
    q_l: Int32,
):
    """4-way batched carry compaction from ``kept_pos``/``kept_key`` SMEM buffers."""
    kept_pos_addr = stage_addr + Int32(16384)
    kept_key_addr = stage_addr + Int32(24576)

    j0 = tx
    j1 = tx + Int32(512)
    j2 = tx + Int32(1024)
    j3 = tx + Int32(1536)
    k0 = Uint32(0)
    k1 = Uint32(0)
    k2 = Uint32(0)
    k3 = Uint32(0)
    b0 = Uint32(0)
    b1 = Uint32(0)
    b2 = Uint32(0)
    b3 = Uint32(0)
    min_val = Float32(float("inf"))

    if j0 < Int32(topk_static):
        p0 = _smem_ld(kept_pos_addr, j0)
        k0 = Uint32(carry_u32[idx_base + Int64(p0)])
        b0 = _sortable_u32_to_raw_bits(Uint32(_smem_ld(kept_key_addr, j0)))
        min_val = fmin_f32(min_val, _raw_bits_to_f32(b0))
    if j1 < Int32(topk_static):
        p1 = _smem_ld(kept_pos_addr, j1)
        k1 = Uint32(carry_u32[idx_base + Int64(p1)])
        b1 = _sortable_u32_to_raw_bits(Uint32(_smem_ld(kept_key_addr, j1)))
        min_val = fmin_f32(min_val, _raw_bits_to_f32(b1))
    if j2 < Int32(topk_static):
        p2 = _smem_ld(kept_pos_addr, j2)
        k2 = Uint32(carry_u32[idx_base + Int64(p2)])
        b2 = _sortable_u32_to_raw_bits(Uint32(_smem_ld(kept_key_addr, j2)))
        min_val = fmin_f32(min_val, _raw_bits_to_f32(b2))
    if j3 < Int32(topk_static):
        p3 = _smem_ld(kept_pos_addr, j3)
        k3 = Uint32(carry_u32[idx_base + Int64(p3)])
        b3 = _sortable_u32_to_raw_bits(Uint32(_smem_ld(kept_key_addr, j3)))
        min_val = fmin_f32(min_val, _raw_bits_to_f32(b3))

    for delta in cutlass.range_constexpr(5):
        ov = cute.arch.shuffle_sync_bfly(min_val, offset=1 << delta)
        min_val = fmin_f32(min_val, ov)
    if lane == Int32(0):
        _smem_st(wsum_addr, warp, Int32(f32_to_raw_bits(min_val)))

    # Ensure all 4 batched k_tok loads retire into registers before CTA-wide overwrite.
    _ = _retire_u32_and_sync_warp(k0 ^ k1 ^ k2 ^ k3)
    cute.arch.sync_threads()

    if j0 < Int32(topk_static):
        carry_u32[score_base + Int64(j0)] = b0
        carry_u32[idx_base + Int64(j0)] = k0
    if j1 < Int32(topk_static):
        carry_u32[score_base + Int64(j1)] = b1
        carry_u32[idx_base + Int64(j1)] = k1
    if j2 < Int32(topk_static):
        carry_u32[score_base + Int64(j2)] = b2
        carry_u32[idx_base + Int64(j2)] = k2
    if j3 < Int32(topk_static):
        carry_u32[score_base + Int64(j3)] = b3
        carry_u32[idx_base + Int64(j3)] = k3

    if warp == Int32(0):
        wm = (
            _raw_bits_to_f32(Uint32(_smem_ld(wsum_addr, lane)))
            if lane < Int32(16)
            else Float32(float("inf"))
        )
        for delta in cutlass.range_constexpr(4):
            ow = cute.arch.shuffle_sync_bfly(wm, offset=1 << delta)
            wm = fmin_f32(wm, ow)
        if lane == Int32(0):
            s_cutoff[q_l] = wm
            s_count[q_l] = Int32(topk_static)
    cute.arch.sync_threads()


@cute.jit
def _prepare_quad_4(
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    k0: Int32,
    k1: Int32,
    k2: Int32,
    k3: Int32,
    q_sl: Int32,
    q_cut: Float32,
    tid: Int32,
):
    """Compute per-lane admission predicates and 4-lane warp-quad prefix offsets."""
    p0 = (k0 < q_sl) & (s0 > q_cut)
    p1 = (k1 < q_sl) & (s1 > q_cut)
    p2 = (k2 < q_sl) & (s2 > q_cut)
    p3 = (k3 < q_sl) & (s3 > q_cut)
    my_cnt = Int32(0)
    if p0:
        my_cnt = my_cnt + Int32(1)
    if p1:
        my_cnt = my_cnt + Int32(1)
    if p2:
        my_cnt = my_cnt + Int32(1)
    if p3:
        my_cnt = my_cnt + Int32(1)
    pref = my_cnt
    c1 = cute.arch.shuffle_sync_up(pref, offset=1)
    if tid >= Int32(1):
        pref = pref + c1
    c2 = cute.arch.shuffle_sync_up(pref, offset=2)
    if tid >= Int32(2):
        pref = pref + c2
    lane_off = pref - my_cnt
    return p0, p1, p2, p3, pref, lane_off


@cute.jit
def _store_quad_4(
    q_local: Int32,
    base: Int32,
    lane_off: Int32,
    p0,
    p1,
    p2,
    p3,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    k0: Int32,
    k1: Int32,
    k2: Int32,
    k3: Int32,
    carry_u32: cute.Tensor,
    cta_carry_word_base: Int64,
    carry_cap: cutlass.Constexpr[int],
):
    """Write admitted (score, k_tok) pairs into SoA carry buffers at deterministic slots."""
    if p0 | p1 | p2 | p3:
        slot = base + lane_off
        q_score_base = cta_carry_word_base + Int64(q_local) * Int64(2 * carry_cap)
        q_idx_base = q_score_base + Int64(carry_cap)
        if p0:
            carry_u32[q_score_base + Int64(slot)] = f32_to_raw_bits(s0)
            carry_u32[q_idx_base + Int64(slot)] = Uint32(k0)
            slot = slot + Int32(1)
        if p1:
            carry_u32[q_score_base + Int64(slot)] = f32_to_raw_bits(s1)
            carry_u32[q_idx_base + Int64(slot)] = Uint32(k1)
            slot = slot + Int32(1)
        if p2:
            carry_u32[q_score_base + Int64(slot)] = f32_to_raw_bits(s2)
            carry_u32[q_idx_base + Int64(slot)] = Uint32(k2)
            slot = slot + Int32(1)
        if p3:
            carry_u32[q_score_base + Int64(slot)] = f32_to_raw_bits(s3)
            carry_u32[q_idx_base + Int64(slot)] = Uint32(k3)


@cute.jit
def _issue_4page_step(
    stage_idx: Int32,
    p_base: Int32,
    cp_page_slot: Int32,
    tx_in_page: Int32,
    page_table_row0: cute.Tensor,
    index_k_cache: cute.Tensor,
    num_cache_pages: Int32,
    k_cache_row_stride: Int64,
    s_k_stage_base: Int32,
    s_ks_stage_base: Int32,
    k_cp_dst_off0: Int32,
    k_cp_dst_off1: Int32,
    k_cp_dst_off2: Int32,
    k_cp_dst_off3: Int32,
    k_cp_src_off0: Int64,
    ks_cp_active,
    ks_cp_dst_off: Int32,
    ks_cp_src_off: Int64,
    s_ctrl: cute.Tensor,
):
    """Issue 4 pages (256 tokens = 32 KB + 1 KB scales) asynchronously into one stage."""
    p_my = p_base - cp_page_slot
    pid_my = Int32(page_table_row0[p_my]) if p_my >= Int32(0) else Int32(-1)
    v_my = Int32(1) if ((pid_my >= Int32(0)) & (pid_my < num_cache_pages)) else Int32(0)
    if tx_in_page == Int32(0):
        s_ctrl[Int32(6) + stage_idx * Int32(4) + cp_page_slot] = v_my
    if v_my != Int32(0):
        poff = Int64(pid_my) * k_cache_row_stride + k_cp_src_off0
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off0,
            get_ptr_as_int64(index_k_cache, poff),
            Int32(1),
        )
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off1,
            get_ptr_as_int64(index_k_cache, poff + Int64(16 * _INDEX_HEAD_DIM)),
            Int32(1),
        )
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off2,
            get_ptr_as_int64(index_k_cache, poff + Int64(32 * _INDEX_HEAD_DIM)),
            Int32(1),
        )
        cp_async4_shared_global_pred_l2_256b(
            s_k_stage_base + k_cp_dst_off3,
            get_ptr_as_int64(index_k_cache, poff + Int64(48 * _INDEX_HEAD_DIM)),
            Int32(1),
        )
        if ks_cp_active:
            cp_async4_shared_global_pred_l2_256b(
                s_ks_stage_base + ks_cp_dst_off,
                get_ptr_as_int64(
                    index_k_cache, Int64(pid_my) * k_cache_row_stride + ks_cp_src_off
                ),
                Int32(1),
            )
    cute.arch.cp_async_commit_group()


@cute.jit
def _score_head_into_sums(
    q_head_base: Int32,
    q_row_ldm: Int32,
    q_half_ldm: Int32,
    kb0_0: Uint32,
    kb0_1: Uint32,
    kb0_2: Uint32,
    kb0_3: Uint32,
    kb1_0: Uint32,
    kb1_1: Uint32,
    kb1_2: Uint32,
    kb1_3: Uint32,
    kb2_0: Uint32,
    kb2_1: Uint32,
    kb2_2: Uint32,
    kb2_3: Uint32,
    kb3_0: Uint32,
    kb3_1: Uint32,
    kb3_2: Uint32,
    kb3_3: Uint32,
    wl: Float32,
    wh: Float32,
    sum_lo0: Float32,
    sum_lo1: Float32,
    sum_lo2: Float32,
    sum_lo3: Float32,
    sum_hi0: Float32,
    sum_hi1: Float32,
    sum_hi2: Float32,
    sum_hi3: Float32,
) -> tuple[
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
    Float32,
]:
    """Accumulate one query head's weighted ReLU MMA scores into the 8 running sums."""
    a00 = Float32(0.0)
    a01 = Float32(0.0)
    a02 = Float32(0.0)
    a03 = Float32(0.0)
    a10 = Float32(0.0)
    a11 = Float32(0.0)
    a12 = Float32(0.0)
    a13 = Float32(0.0)

    qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
        _smem_addr_from_b128_offset(
            q_head_base,
            _permuted_offset_128b(q_row_ldm, q_half_ldm, Int32(8)),
        )
    )
    a00, a01, a02, a03 = mma_m16n8k32_f32_e4m3(
        a00, a01, a02, a03, qa0, qa1, qa2, qa3, kb0_0, kb0_1
    )
    a10, a11, a12, a13 = mma_m16n8k32_f32_e4m3(
        a10, a11, a12, a13, qa0, qa1, qa2, qa3, kb0_2, kb0_3
    )

    qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
        _smem_addr_from_b128_offset(
            q_head_base,
            _permuted_offset_128b(q_row_ldm, Int32(2) + q_half_ldm, Int32(8)),
        )
    )
    a00, a01, a02, a03 = mma_m16n8k32_f32_e4m3(
        a00, a01, a02, a03, qa0, qa1, qa2, qa3, kb1_0, kb1_1
    )
    a10, a11, a12, a13 = mma_m16n8k32_f32_e4m3(
        a10, a11, a12, a13, qa0, qa1, qa2, qa3, kb1_2, kb1_3
    )

    qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
        _smem_addr_from_b128_offset(
            q_head_base,
            _permuted_offset_128b(q_row_ldm, Int32(4) + q_half_ldm, Int32(8)),
        )
    )
    a00, a01, a02, a03 = mma_m16n8k32_f32_e4m3(
        a00, a01, a02, a03, qa0, qa1, qa2, qa3, kb2_0, kb2_1
    )
    a10, a11, a12, a13 = mma_m16n8k32_f32_e4m3(
        a10, a11, a12, a13, qa0, qa1, qa2, qa3, kb2_2, kb2_3
    )

    qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
        _smem_addr_from_b128_offset(
            q_head_base,
            _permuted_offset_128b(q_row_ldm, Int32(6) + q_half_ldm, Int32(8)),
        )
    )
    a00, a01, a02, a03 = mma_m16n8k32_f32_e4m3(
        a00, a01, a02, a03, qa0, qa1, qa2, qa3, kb3_0, kb3_1
    )
    a10, a11, a12, a13 = mma_m16n8k32_f32_e4m3(
        a10, a11, a12, a13, qa0, qa1, qa2, qa3, kb3_2, kb3_3
    )

    return (
        sum_lo0 + fmax_f32(a00, Float32(0.0)) * wl,
        sum_lo1 + fmax_f32(a01, Float32(0.0)) * wl,
        sum_lo2 + fmax_f32(a10, Float32(0.0)) * wl,
        sum_lo3 + fmax_f32(a11, Float32(0.0)) * wl,
        sum_hi0 + fmax_f32(a02, Float32(0.0)) * wh,
        sum_hi1 + fmax_f32(a03, Float32(0.0)) * wh,
        sum_hi2 + fmax_f32(a12, Float32(0.0)) * wh,
        sum_hi3 + fmax_f32(a13, Float32(0.0)) * wh,
    )


class MultiQueryFusedFP8Kernel:
    """Persistent multi-query fused planar-FP8 prefill indexer kernel.

    Processes 16, 32, or 48 queries per CTA tile using 512 threads (16 warps,
    1 CTA/SM) and 4-page (256-token) K super-tiles double-buffered in shared
    memory. K ``ldmatrix`` fragments are loaded once per step and reused across
    all query heads and 16-query subtiles. Carry trimming runs 512-thread
    10+10+6+6 in-SMEM radix selection inside the quiescent 32 KiB K stage
    without discarding the in-flight prefetch stage.
    """

    def __init__(
        self,
        *,
        num_heads: int,
        topk: int,
        q_tile: int,
        carry_cap: int,
        output_physical_slots: bool,
        write_scores: bool,
        weights_bf16: bool,
    ):
        self.num_heads = int(num_heads)
        self.topk = int(topk)
        self.q_tile = int(q_tile)
        self.carry_cap = int(carry_cap)
        self.output_physical_slots = bool(output_physical_slots)
        self.write_scores = bool(write_scores)
        self.weights_bf16 = bool(weights_bf16)
        self.threads = _FP8_PREFILL_FUSED_THREADS
        if self.q_tile not in _FP8_PREFILL_FUSED_Q_TILES:
            raise ValueError(
                f"q_tile must be in {_FP8_PREFILL_FUSED_Q_TILES}, got {self.q_tile}"
            )
        if self.topk <= 0 or self.topk > _FP8_PREFILL_FUSED_TOPK_MAX:
            raise ValueError(
                f"topk must be in 1..{_FP8_PREFILL_FUSED_TOPK_MAX}, got {self.topk}"
            )
        if self.carry_cap <= self.topk + _FP8_PREFILL_FUSED_STEP_TOKENS:
            raise ValueError(
                f"carry_cap ({self.carry_cap}) must exceed topk + {_FP8_PREFILL_FUSED_STEP_TOKENS}"
            )
        if self.carry_cap > _FP8_PREFILL_FUSED_CARRY_CAP_MAX:
            raise ValueError(
                f"carry_cap ({self.carry_cap}) exceeds in-stage radix capacity {_FP8_PREFILL_FUSED_CARRY_CAP_MAX}"
            )
        if self.num_heads <= 0 or self.num_heads > _FP8_PREFILL_FUSED_MAX_HEADS:
            raise ValueError(
                f"num_heads must be in 1..{_FP8_PREFILL_FUSED_MAX_HEADS}, got {self.num_heads}"
            )
        self.chunked_heads = self.num_heads > _FP8_PREFILL_FUSED_INLINE_MAX_HEADS
        self.q_smem_heads = _fp8_prefill_fused_q_smem_heads(self.num_heads)
        if self.chunked_heads and self.q_tile != _FP8_PREFILL_FUSED_Q_TILE:
            raise ValueError(
                f"chunked-head mode (num_heads={self.num_heads}) requires q_tile={_FP8_PREFILL_FUSED_Q_TILE}, got {self.q_tile}"
            )
        if (
            self.q_tile * self.q_smem_heads * _INDEX_HEAD_DIM
            > _FP8_PREFILL_FUSED_MAX_Q_SMEM_BYTES
        ):
            raise ValueError(
                f"q_tile={self.q_tile} with num_heads={self.num_heads} exceeds shared memory budget"
            )

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        index_k_cache: cute.Tensor,
        page_table_row0: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        carry_u32: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        page_table_width: Int32,
        num_cache_pages: Int32,
        k_cache_row_stride: Int64,
        has_active_width: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_bytes,
            weights,
            index_k_cache,
            page_table_row0,
            seqlens,
            active_width,
            carry_u32,
            out_indices,
            out_scores,
            q_rows,
            page_table_width,
            num_cache_pages,
            k_cache_row_stride,
            has_active_width,
        ).launch(
            grid=(Int32(num_ctas), Int32(1), Int32(1)),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        index_k_cache: cute.Tensor,
        page_table_row0: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        carry_u32: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        page_table_width: Int32,
        num_cache_pages: Int32,
        k_cache_row_stride: Int64,
        has_active_width: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        gx_u, _, _ = cute.arch.grid_dim()
        tx = Int32(tx_u)
        block_id = Int32(bx_u)
        grid_dim = Int32(gx_u)
        warp = tx >> Int32(5)
        lane = tx & Int32(31)
        group_id = lane >> Int32(2)
        tid = lane & Int32(3)

        num_heads = self.num_heads
        q_tile = self.q_tile
        q_groups = q_tile // 16
        topk_static = self.topk
        carry_cap = self.carry_cap
        threads = self.threads
        step_tokens = _FP8_PREFILL_FUSED_STEP_TOKENS
        trim_trigger = carry_cap - step_tokens

        k_stage_bytes = step_tokens * _INDEX_HEAD_DIM  # 32768 B
        ks_offset = 2 * k_stage_bytes  # 65536 B
        k_union_bytes = ks_offset + 2 * step_tokens * 4  # 67584 B

        smem = cutlass.utils.SmemAllocator()
        chunked_heads = self.chunked_heads
        q_smem_heads = self.q_smem_heads
        s_q = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((q_tile * q_smem_heads * _INDEX_HEAD_DIM,)),
            byte_alignment=128,
        )
        s_union = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((k_union_bytes,)),
            byte_alignment=128,
        )
        s_w = smem.allocate_tensor(
            Float32, cute.make_layout((q_tile * num_heads,)), byte_alignment=16
        )
        s_seqlen = smem.allocate_tensor(
            Int32, cute.make_layout((q_tile,)), byte_alignment=16
        )
        s_count = smem.allocate_tensor(
            Int32, cute.make_layout((q_tile,)), byte_alignment=16
        )
        s_cutoff = smem.allocate_tensor(
            Float32, cute.make_layout((q_tile,)), byte_alignment=16
        )
        # Scalar control words:
        #   5: need_trim, 6..9: valid_s0[0..3], 10..13: valid_s1[0..3], 14: tile_max_len
        s_ctrl = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)
        # Warp reduction scratch for 512-thread radix:
        #   0..15: wsum / wgt / warp_min, 16..31: weq, 32..34: winning (bin, gt, cnt)
        s_warp_scratch = smem.allocate_tensor(
            Int32, cute.make_layout((36,)), byte_alignment=16
        )
        # Per-warp admission counts / deterministic prefix offsets for 16 queries x 16 warps (1 KiB).
        s_admit_cnt = smem.allocate_tensor(
            Int32, cute.make_layout((16 * 16,)), byte_alignment=16
        )

        s_ks = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(ks_offset), dtype=Float32),
            cute.make_layout((2 * step_tokens,)),
        )

        s_q_base = shared_ptr_to_u32(s_q.iterator)
        s_k_base0 = shared_ptr_to_u32(s_union.iterator)
        s_k_base1 = s_k_base0 + Int32(k_stage_bytes)
        s_ks_base0 = s_k_base0 + Int32(ks_offset)
        s_ks_base1 = s_ks_base0 + Int32(step_tokens * 4)
        s_ctrl_addr = shared_ptr_to_u32(s_ctrl.iterator)
        s_wsum_addr = shared_ptr_to_u32(s_warp_scratch.iterator)
        need_trim_addr = s_ctrl_addr + Int32(20)

        max_width_tokens = page_table_width * Int32(_PAGE_SIZE)
        active_bound = max_width_tokens
        if has_active_width != Int32(0):
            aw = Int32(active_width[Int32(0)])
            if aw < Int32(0):
                aw = Int32(0)
            if aw < active_bound:
                active_bound = aw

        cp_page_slot = tx >> Int32(7)  # 0..3
        tx_in_page = tx & Int32(127)
        cp_tok0 = tx_in_page >> Int32(3)  # 0..15
        cp_vec = tx_in_page & Int32(7)
        cp_page_byte_off = cp_page_slot * Int32(_PAGE_SIZE * _INDEX_HEAD_DIM)
        k_cp_dst_off0 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0, cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_dst_off1 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0 + Int32(16), cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_dst_off2 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0 + Int32(32), cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_dst_off3 = cp_page_byte_off + _permuted_offset_128b(
            cp_tok0 + Int32(48), cp_vec, Int32(8)
        ) * Int32(16)
        k_cp_src_off0 = Int64(cp_tok0 * Int32(_INDEX_HEAD_DIM) + cp_vec * Int32(16))
        ks_cp_active = tx_in_page < Int32(16)
        ks_cp_dst_off = cp_page_slot * Int32(_PAGE_SIZE * 4) + tx_in_page * Int32(16)
        ks_cp_src_off = Int64(_PAGE_SIZE * _INDEX_HEAD_DIM + tx_in_page * Int32(16))

        my_page_slot = warp >> Int32(2)
        k_tok_base_in_page = (warp & Int32(3)) * Int32(16)

        q_lo_local = group_id
        q_hi_local = group_id + Int32(8)

        q_row_ldm = lane & Int32(15)
        q_half_ldm = lane >> Int32(4)
        k_tok_off_base = my_page_slot * Int32(_PAGE_SIZE) + k_tok_base_in_page
        k_row_ldm_base = (
            k_tok_off_base + ((lane >> Int32(4)) * Int32(8)) + (lane & Int32(7))
        )
        k_half_ldm = (lane >> Int32(3)) & Int32(1)

        cta_carry_word_base = Int64(block_id) * Int64(q_tile * 2 * carry_cap)
        num_q_tiles = (q_rows + Int32(q_tile - 1)) // Int32(q_tile)

        tile_idx = block_id
        while tile_idx < num_q_tiles:
            q_base = tile_idx * Int32(q_tile)

            if tx < Int32(q_tile):
                qg = q_base + tx
                sl = Int32(0)
                if qg < q_rows:
                    sl = Int32(seqlens[qg])
                    if sl < Int32(0):
                        sl = Int32(0)
                    if sl > active_bound:
                        sl = active_bound
                s_seqlen[tx] = sl
                s_count[tx] = Int32(0)
                s_cutoff[tx] = Float32(float("-inf"))
            if tx == Int32(0):
                _smem_st(need_trim_addr, Int32(0), Int32(0))

            v = tx
            while v < Int32(q_tile * num_heads):
                ql = v // Int32(num_heads)
                h = v - ql * Int32(num_heads)
                qg = q_base + ql
                wv = Float32(0.0)
                if qg < q_rows:
                    wv = Float32(weights[Int64(qg) * Int64(num_heads) + Int64(h)])
                s_w[v] = wv
                v += Int32(threads)

            if cutlass.const_expr(not chunked_heads):
                total_q_vecs = q_tile * num_heads * 8
                v = tx
                while v < Int32(total_q_vecs):
                    col = v & Int32(7)
                    row_vh = v >> Int32(3)
                    ql = row_vh // Int32(num_heads)
                    h = row_vh - ql * Int32(num_heads)
                    qg = q_base + ql
                    q_sub = ql >> Int32(4)
                    ql_in_sub = ql & Int32(15)
                    dst_addr = (
                        s_q_base
                        + (q_sub * Int32(num_heads) + h) * Int32(16 * _INDEX_HEAD_DIM)
                        + _permuted_offset_128b(ql_in_sub, col, Int32(8)) * Int32(16)
                    )
                    src_off = (Int64(qg) * Int64(num_heads) + Int64(h)) * Int64(
                        _INDEX_HEAD_DIM
                    ) + Int64(col * Int32(16))
                    cp_async4_shared_global_pred(
                        dst_addr,
                        get_ptr_as_int64(q_bytes, src_off),
                        Int32(1) if qg < q_rows else Int32(0),
                    )
                    v += Int32(threads)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if warp == Int32(0):
                ml = Int32(s_seqlen[lane]) if lane < Int32(q_tile) else Int32(0)
                if cutlass.const_expr(q_tile > 32):
                    if (lane + Int32(32)) < Int32(q_tile):
                        ml2 = Int32(s_seqlen[lane + Int32(32)])
                        if ml2 > ml:
                            ml = ml2
                for delta in cutlass.range_constexpr(5):
                    oml = cute.arch.shuffle_sync_bfly(ml, offset=1 << delta)
                    if oml > ml:
                        ml = oml
                if lane == Int32(0):
                    s_ctrl[Int32(14)] = ml
            cute.arch.sync_threads()
            tile_max_len = Int32(s_ctrl[Int32(14)])
            tile_num_pages = (tile_max_len + Int32(_PAGE_SIZE - 1)) // Int32(_PAGE_SIZE)
            num_steps = (tile_num_pages + Int32(3)) // Int32(4)

            if num_steps > Int32(0):
                q_sl_lo_reg = Int32(s_seqlen[q_lo_local])
                q_sl_hi_reg = Int32(s_seqlen[q_hi_local])
                q_cut_lo_reg = Float32(float("-inf"))
                q_cut_hi_reg = Float32(float("-inf"))

                if cutlass.const_expr(q_groups == 1 and num_heads <= 4):
                    w_lo_reg = cute.make_rmem_tensor(
                        cute.make_layout((num_heads,)), Float32
                    )
                    w_hi_reg = cute.make_rmem_tensor(
                        cute.make_layout((num_heads,)), Float32
                    )
                    for h in cutlass.range_constexpr(num_heads):
                        w_lo_reg[h] = Float32(
                            s_w[q_lo_local * Int32(num_heads) + Int32(h)]
                        )
                        w_hi_reg[h] = Float32(
                            s_w[q_hi_local * Int32(num_heads) + Int32(h)]
                        )

                if cutlass.const_expr(chunked_heads):
                    num_h_chunks_pre = (num_heads + q_smem_heads - 1) // q_smem_heads
                    q_chunk_slots = (16 * q_smem_heads * 8 + threads - 1) // threads
                    q_reg = cute.make_rmem_tensor(
                        cute.make_layout((num_h_chunks_pre * q_chunk_slots * 4,)),
                        Uint32,
                    )
                    for hc in cutlass.range_constexpr(num_h_chunks_pre):
                        h_chunk_len = min(q_smem_heads, num_heads - hc * q_smem_heads)
                        chunk_q_vecs = 16 * h_chunk_len * 8
                        hc_slots = (chunk_q_vecs + threads - 1) // threads
                        for slot in cutlass.range_constexpr(hc_slots):
                            v = tx + Int32(slot * threads)
                            reg_base = (hc * q_chunk_slots + slot) * 4
                            q0 = Uint32(0)
                            q1 = Uint32(0)
                            q2 = Uint32(0)
                            q3 = Uint32(0)
                            if v < Int32(chunk_q_vecs):
                                col = v & Int32(7)
                                row_vh = v >> Int32(3)
                                ql = row_vh // Int32(h_chunk_len)
                                h_loc = row_vh - ql * Int32(h_chunk_len)
                                h_glb = Int32(hc * q_smem_heads) + h_loc
                                qg = q_base + ql
                                if qg < q_rows:
                                    src_off = (
                                        Int64(qg) * Int64(num_heads) + Int64(h_glb)
                                    ) * Int64(_INDEX_HEAD_DIM) + Int64(col * Int32(16))
                                    q0, q1, q2, q3 = ld_global_nc_v4_u32(
                                        get_ptr_as_int64(q_bytes, src_off)
                                    )
                            q_reg[reg_base] = q0
                            q_reg[reg_base + 1] = q1
                            q_reg[reg_base + 2] = q2
                            q_reg[reg_base + 3] = q3

                _issue_4page_step(
                    Int32(0),
                    tile_num_pages - Int32(1),
                    cp_page_slot,
                    tx_in_page,
                    page_table_row0,
                    index_k_cache,
                    num_cache_pages,
                    k_cache_row_stride,
                    s_k_base0,
                    s_ks_base0,
                    k_cp_dst_off0,
                    k_cp_dst_off1,
                    k_cp_dst_off2,
                    k_cp_dst_off3,
                    k_cp_src_off0,
                    ks_cp_active,
                    ks_cp_dst_off,
                    ks_cp_src_off,
                    s_ctrl,
                )

                step = Int32(0)
                while step < num_steps:
                    cur_stage = step & Int32(1)
                    nxt_stage = Int32(1) - cur_stage
                    has_next = (step + Int32(1)) < num_steps

                    if has_next:
                        nxt_k_base = s_k_base0 if nxt_stage == Int32(0) else s_k_base1
                        nxt_ks_base = (
                            s_ks_base0 if nxt_stage == Int32(0) else s_ks_base1
                        )
                        _issue_4page_step(
                            nxt_stage,
                            tile_num_pages - Int32(1) - Int32(4) * (step + Int32(1)),
                            cp_page_slot,
                            tx_in_page,
                            page_table_row0,
                            index_k_cache,
                            num_cache_pages,
                            k_cache_row_stride,
                            nxt_k_base,
                            nxt_ks_base,
                            k_cp_dst_off0,
                            k_cp_dst_off1,
                            k_cp_dst_off2,
                            k_cp_dst_off3,
                            k_cp_src_off0,
                            ks_cp_active,
                            ks_cp_dst_off,
                            ks_cp_src_off,
                            s_ctrl,
                        )
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    cur_k_base = s_k_base0 if cur_stage == Int32(0) else s_k_base1
                    my_valid = Int32(
                        s_ctrl[Int32(6) + cur_stage * Int32(4) + my_page_slot]
                    )
                    kb0_0 = Uint32(0)
                    kb0_1 = Uint32(0)
                    kb0_2 = Uint32(0)
                    kb0_3 = Uint32(0)
                    kb1_0 = Uint32(0)
                    kb1_1 = Uint32(0)
                    kb1_2 = Uint32(0)
                    kb1_3 = Uint32(0)
                    kb2_0 = Uint32(0)
                    kb2_1 = Uint32(0)
                    kb2_2 = Uint32(0)
                    kb2_3 = Uint32(0)
                    kb3_0 = Uint32(0)
                    kb3_1 = Uint32(0)
                    kb3_2 = Uint32(0)
                    kb3_3 = Uint32(0)
                    ks0 = Float32(0.0)
                    ks1 = Float32(0.0)
                    ks2 = Float32(0.0)
                    ks3 = Float32(0.0)
                    kg = Int32(0)
                    if my_valid != Int32(0):
                        cur_p_my = (
                            tile_num_pages - Int32(1) - Int32(4) * step - my_page_slot
                        )
                        ks_stage_base = (
                            cur_stage * Int32(step_tokens)
                            + k_tok_off_base
                            + Int32(2) * tid
                        )
                        kg = (
                            cur_p_my * Int32(_PAGE_SIZE)
                            + k_tok_base_in_page
                            + Int32(2) * tid
                        )
                        ks0 = Float32(s_ks[ks_stage_base])
                        ks1 = Float32(s_ks[ks_stage_base + Int32(1)])
                        ks2 = Float32(s_ks[ks_stage_base + Int32(8)])
                        ks3 = Float32(s_ks[ks_stage_base + Int32(9)])

                        # Preload K matrix fragments once per step and reuse across
                        # all query heads and 16-query subtiles.
                        kb0_0, kb0_1, kb0_2, kb0_3 = ldmatrix_m8n8x4_b16(
                            _smem_addr_from_b128_offset(
                                cur_k_base,
                                _permuted_offset_128b(
                                    k_row_ldm_base, k_half_ldm, Int32(8)
                                ),
                            )
                        )
                        kb1_0, kb1_1, kb1_2, kb1_3 = ldmatrix_m8n8x4_b16(
                            _smem_addr_from_b128_offset(
                                cur_k_base,
                                _permuted_offset_128b(
                                    k_row_ldm_base, Int32(2) + k_half_ldm, Int32(8)
                                ),
                            )
                        )
                        kb2_0, kb2_1, kb2_2, kb2_3 = ldmatrix_m8n8x4_b16(
                            _smem_addr_from_b128_offset(
                                cur_k_base,
                                _permuted_offset_128b(
                                    k_row_ldm_base, Int32(4) + k_half_ldm, Int32(8)
                                ),
                            )
                        )
                        kb3_0, kb3_1, kb3_2, kb3_3 = ldmatrix_m8n8x4_b16(
                            _smem_addr_from_b128_offset(
                                cur_k_base,
                                _permuted_offset_128b(
                                    k_row_ldm_base, Int32(6) + k_half_ldm, Int32(8)
                                ),
                            )
                        )

                    for q_sub in cutlass.range_constexpr(q_groups):
                        if q_base + Int32(q_sub * 16) < q_rows:
                            q_lo_cur = Int32(q_sub * 16) + q_lo_local
                            q_hi_cur = Int32(q_sub * 16) + q_hi_local
                            sum_lo0 = Float32(0.0)
                            sum_lo1 = Float32(0.0)
                            sum_lo2 = Float32(0.0)
                            sum_lo3 = Float32(0.0)
                            sum_hi0 = Float32(0.0)
                            sum_hi1 = Float32(0.0)
                            sum_hi2 = Float32(0.0)
                            sum_hi3 = Float32(0.0)

                            if cutlass.const_expr(chunked_heads):
                                num_h_chunks = (
                                    num_heads + q_smem_heads - 1
                                ) // q_smem_heads
                                q_chunk_slots = (
                                    16 * q_smem_heads * 8 + threads - 1
                                ) // threads
                                for hc in cutlass.range_constexpr(num_h_chunks):
                                    h_chunk_len = min(
                                        q_smem_heads, num_heads - hc * q_smem_heads
                                    )
                                    chunk_q_vecs = 16 * h_chunk_len * 8
                                    hc_slots = (chunk_q_vecs + threads - 1) // threads
                                    for slot in cutlass.range_constexpr(hc_slots):
                                        v = tx + Int32(slot * threads)
                                        if v < Int32(chunk_q_vecs):
                                            col = v & Int32(7)
                                            row_vh = v >> Int32(3)
                                            ql = row_vh // Int32(h_chunk_len)
                                            h_loc = row_vh - ql * Int32(h_chunk_len)
                                            dst_addr = (
                                                s_q_base
                                                + h_loc * Int32(16 * _INDEX_HEAD_DIM)
                                                + _permuted_offset_128b(
                                                    ql, col, Int32(8)
                                                )
                                                * Int32(16)
                                            )
                                            reg_base = (hc * q_chunk_slots + slot) * 4
                                            st_shared_v4_u32(
                                                dst_addr,
                                                q_reg[reg_base],
                                                q_reg[reg_base + 1],
                                                q_reg[reg_base + 2],
                                                q_reg[reg_base + 3],
                                            )
                                    cute.arch.sync_threads()
                                    if my_valid != Int32(0):
                                        for h_loc in cutlass.range_constexpr(
                                            h_chunk_len
                                        ):
                                            h_glb = hc * q_smem_heads + h_loc
                                            q_head_base = s_q_base + Int32(
                                                h_loc * 16 * _INDEX_HEAD_DIM
                                            )
                                            wl = Float32(
                                                s_w[
                                                    q_lo_cur * Int32(num_heads)
                                                    + Int32(h_glb)
                                                ]
                                            )
                                            wh = Float32(
                                                s_w[
                                                    q_hi_cur * Int32(num_heads)
                                                    + Int32(h_glb)
                                                ]
                                            )
                                            (
                                                sum_lo0,
                                                sum_lo1,
                                                sum_lo2,
                                                sum_lo3,
                                                sum_hi0,
                                                sum_hi1,
                                                sum_hi2,
                                                sum_hi3,
                                            ) = _score_head_into_sums(
                                                q_head_base,
                                                q_row_ldm,
                                                q_half_ldm,
                                                kb0_0,
                                                kb0_1,
                                                kb0_2,
                                                kb0_3,
                                                kb1_0,
                                                kb1_1,
                                                kb1_2,
                                                kb1_3,
                                                kb2_0,
                                                kb2_1,
                                                kb2_2,
                                                kb2_3,
                                                kb3_0,
                                                kb3_1,
                                                kb3_2,
                                                kb3_3,
                                                wl,
                                                wh,
                                                sum_lo0,
                                                sum_lo1,
                                                sum_lo2,
                                                sum_lo3,
                                                sum_hi0,
                                                sum_hi1,
                                                sum_hi2,
                                                sum_hi3,
                                            )
                                    if cutlass.const_expr(hc + 1 < num_h_chunks):
                                        cute.arch.sync_threads()
                            else:
                                if my_valid != Int32(0):
                                    q_sub_base = s_q_base + Int32(
                                        q_sub * num_heads * 16 * _INDEX_HEAD_DIM
                                    )
                                    for h in cutlass.range_constexpr(num_heads):
                                        q_head_base = q_sub_base + Int32(
                                            h * 16 * _INDEX_HEAD_DIM
                                        )
                                        if cutlass.const_expr(
                                            q_groups == 1 and num_heads <= 4
                                        ):
                                            wl = w_lo_reg[h]
                                            wh = w_hi_reg[h]
                                        else:
                                            wl = Float32(
                                                s_w[
                                                    q_lo_cur * Int32(num_heads)
                                                    + Int32(h)
                                                ]
                                            )
                                            wh = Float32(
                                                s_w[
                                                    q_hi_cur * Int32(num_heads)
                                                    + Int32(h)
                                                ]
                                            )
                                        (
                                            sum_lo0,
                                            sum_lo1,
                                            sum_lo2,
                                            sum_lo3,
                                            sum_hi0,
                                            sum_hi1,
                                            sum_hi2,
                                            sum_hi3,
                                        ) = _score_head_into_sums(
                                            q_head_base,
                                            q_row_ldm,
                                            q_half_ldm,
                                            kb0_0,
                                            kb0_1,
                                            kb0_2,
                                            kb0_3,
                                            kb1_0,
                                            kb1_1,
                                            kb1_2,
                                            kb1_3,
                                            kb2_0,
                                            kb2_1,
                                            kb2_2,
                                            kb2_3,
                                            kb3_0,
                                            kb3_1,
                                            kb3_2,
                                            kb3_3,
                                            wl,
                                            wh,
                                            sum_lo0,
                                            sum_lo1,
                                            sum_lo2,
                                            sum_lo3,
                                            sum_hi0,
                                            sum_hi1,
                                            sum_hi2,
                                            sum_hi3,
                                        )

                            s_lo0 = sum_lo0 * ks0
                            s_lo1 = sum_lo1 * ks1
                            s_lo2 = sum_lo2 * ks2
                            s_lo3 = sum_lo3 * ks3
                            s_hi0 = sum_hi0 * ks0
                            s_hi1 = sum_hi1 * ks1
                            s_hi2 = sum_hi2 * ks2
                            s_hi3 = sum_hi3 * ks3
                            p_lo0 = False
                            p_lo1 = False
                            p_lo2 = False
                            p_lo3 = False
                            p_hi0 = False
                            p_hi1 = False
                            p_hi2 = False
                            p_hi3 = False
                            pref_lo = Int32(0)
                            lane_off_lo = Int32(0)
                            pref_hi = Int32(0)
                            lane_off_hi = Int32(0)
                            if my_valid != Int32(0):
                                if cutlass.const_expr(q_groups == 1):
                                    q_sl_lo = q_sl_lo_reg
                                    q_sl_hi = q_sl_hi_reg
                                    q_cut_lo = q_cut_lo_reg
                                    q_cut_hi = q_cut_hi_reg
                                else:
                                    q_sl_lo = Int32(s_seqlen[q_lo_cur])
                                    q_sl_hi = Int32(s_seqlen[q_hi_cur])
                                    q_cut_lo = Float32(s_cutoff[q_lo_cur])
                                    q_cut_hi = Float32(s_cutoff[q_hi_cur])
                                (
                                    p_lo0,
                                    p_lo1,
                                    p_lo2,
                                    p_lo3,
                                    pref_lo,
                                    lane_off_lo,
                                ) = _prepare_quad_4(
                                    s_lo0,
                                    s_lo1,
                                    s_lo2,
                                    s_lo3,
                                    kg,
                                    kg + Int32(1),
                                    kg + Int32(8),
                                    kg + Int32(9),
                                    q_sl_lo,
                                    q_cut_lo,
                                    tid,
                                )
                                (
                                    p_hi0,
                                    p_hi1,
                                    p_hi2,
                                    p_hi3,
                                    pref_hi,
                                    lane_off_hi,
                                ) = _prepare_quad_4(
                                    s_hi0,
                                    s_hi1,
                                    s_hi2,
                                    s_hi3,
                                    kg,
                                    kg + Int32(1),
                                    kg + Int32(8),
                                    kg + Int32(9),
                                    q_sl_hi,
                                    q_cut_hi,
                                    tid,
                                )
                            if tid == Int32(3):
                                s_admit_cnt[group_id * Int32(16) + warp] = pref_lo
                                s_admit_cnt[
                                    (group_id + Int32(8)) * Int32(16) + warp
                                ] = pref_hi
                            cute.arch.sync_threads()

                            # Warp `warp` (0..15) computes the deterministic warp-order
                            # prefix sum across all 16 warps for query `q_sub * 16 + warp`.
                            q_scan = Int32(q_sub * 16) + warp
                            old_cnt = (
                                Int32(s_count[q_scan])
                                if lane == Int32(15)
                                else Int32(0)
                            )
                            old_cnt = cute.arch.shuffle_sync(old_cnt, Int32(15))
                            wc = (
                                Int32(s_admit_cnt[warp * Int32(16) + lane])
                                if lane < Int32(16)
                                else Int32(0)
                            )
                            inc = wc
                            for delta in cutlass.range_constexpr(4):
                                prev = cute.arch.shuffle_sync_up(inc, offset=1 << delta)
                                if lane >= Int32(1 << delta):
                                    inc = inc + prev
                            excl = inc - wc
                            if lane < Int32(16):
                                s_admit_cnt[warp * Int32(16) + lane] = old_cnt + excl
                            if lane == Int32(15):
                                new_cnt = old_cnt + inc
                                s_count[q_scan] = new_cnt
                                if new_cnt > Int32(trim_trigger):
                                    _smem_red_add(need_trim_addr, Int32(0), Int32(1))
                            cute.arch.sync_threads()

                            if my_valid != Int32(0):
                                base_lo = Int32(
                                    s_admit_cnt[group_id * Int32(16) + warp]
                                )
                                base_hi = Int32(
                                    s_admit_cnt[
                                        (group_id + Int32(8)) * Int32(16) + warp
                                    ]
                                )
                                _store_quad_4(
                                    q_lo_cur,
                                    base_lo,
                                    lane_off_lo,
                                    p_lo0,
                                    p_lo1,
                                    p_lo2,
                                    p_lo3,
                                    s_lo0,
                                    s_lo1,
                                    s_lo2,
                                    s_lo3,
                                    kg,
                                    kg + Int32(1),
                                    kg + Int32(8),
                                    kg + Int32(9),
                                    carry_u32,
                                    cta_carry_word_base,
                                    carry_cap,
                                )
                                _store_quad_4(
                                    q_hi_cur,
                                    base_hi,
                                    lane_off_hi,
                                    p_hi0,
                                    p_hi1,
                                    p_hi2,
                                    p_hi3,
                                    s_hi0,
                                    s_hi1,
                                    s_hi2,
                                    s_hi3,
                                    kg,
                                    kg + Int32(1),
                                    kg + Int32(8),
                                    kg + Int32(9),
                                    carry_u32,
                                    cta_carry_word_base,
                                    carry_cap,
                                )
                        cute.arch.sync_threads()

                    need_trim = _smem_ld(need_trim_addr, Int32(0))
                    if need_trim != Int32(0):
                        # 512-thread in-SMEM 10+10+6+6 radix uses only cur_stage
                        # (32 KiB), leaving nxt_stage's in-flight cp.async undisturbed.
                        for q_l in range(q_tile):
                            cnt = Int32(s_count[q_l])
                            if cnt > Int32(topk_static):
                                q_score_base = cta_carry_word_base + Int64(q_l) * Int64(
                                    2 * carry_cap
                                )
                                q_idx_base = q_score_base + Int64(carry_cap)
                                _block_radix_select_smem(
                                    carry_u32,
                                    q_score_base,
                                    cnt,
                                    topk_static,
                                    tx,
                                    warp,
                                    lane,
                                    cur_k_base,
                                    s_wsum_addr,
                                )
                                _block_compact_carry_from_smem(
                                    carry_u32,
                                    q_score_base,
                                    q_idx_base,
                                    topk_static,
                                    tx,
                                    warp,
                                    lane,
                                    cur_k_base,
                                    s_wsum_addr,
                                    s_cutoff,
                                    s_count,
                                    Int32(q_l),
                                )
                        cute.arch.sync_threads()
                        if tx == Int32(0):
                            _smem_st(need_trim_addr, Int32(0), Int32(0))
                        if cutlass.const_expr(q_groups == 1):
                            q_cut_lo_reg = Float32(s_cutoff[q_lo_local])
                            q_cut_hi_reg = Float32(s_cutoff[q_hi_local])

                    step += Int32(1)

            # Tile epilogue: 512-thread in-SMEM radix using quiescent stage 0 SMEM.
            ep_kept_pos_addr = s_k_base0 + Int32(16384)
            ep_kept_key_addr = s_k_base0 + Int32(24576)
            for q_l in range(q_tile):
                qg = q_base + Int32(q_l)
                if qg < q_rows:
                    cnt = Int32(s_count[q_l])
                    q_score_base = cta_carry_word_base + Int64(q_l) * Int64(
                        2 * carry_cap
                    )
                    q_idx_base = q_score_base + Int64(carry_cap)
                    out_base = Int64(qg) * Int64(topk_static)
                    if cnt > Int32(topk_static):
                        _block_radix_select_smem(
                            carry_u32,
                            q_score_base,
                            cnt,
                            topk_static,
                            tx,
                            warp,
                            lane,
                            s_k_base0,
                            s_wsum_addr,
                        )
                        out_pos = tx
                        while out_pos < Int32(topk_static):
                            sel_pos = _smem_ld(ep_kept_pos_addr, out_pos)
                            k_tok = Int32(
                                Uint32(carry_u32[q_idx_base + Int64(sel_pos)])
                            )
                            if cutlass.const_expr(self.output_physical_slots):
                                p_idx = k_tok >> Int32(6)
                                off_in_p = k_tok & Int32(63)
                                phys_p = Int32(page_table_row0[p_idx])
                                out_indices[out_base + Int64(out_pos)] = (
                                    phys_p * Int32(_PAGE_SIZE) + off_in_p
                                )
                            else:
                                out_indices[out_base + Int64(out_pos)] = k_tok
                            if cutlass.const_expr(self.write_scores):
                                raw_b = _sortable_u32_to_raw_bits(
                                    Uint32(_smem_ld(ep_kept_key_addr, out_pos))
                                )
                                out_scores[out_base + Int64(out_pos)] = (
                                    _raw_bits_to_f32(raw_b)
                                )
                            out_pos += Int32(threads)
                        cute.arch.sync_threads()
                    else:
                        out_pos = tx
                        while out_pos < Int32(topk_static):
                            if out_pos < cnt:
                                k_tok = Int32(
                                    Uint32(carry_u32[q_idx_base + Int64(out_pos)])
                                )
                                if cutlass.const_expr(self.output_physical_slots):
                                    p_idx = k_tok >> Int32(6)
                                    off_in_p = k_tok & Int32(63)
                                    phys_p = Int32(page_table_row0[p_idx])
                                    out_indices[out_base + Int64(out_pos)] = (
                                        phys_p * Int32(_PAGE_SIZE) + off_in_p
                                    )
                                else:
                                    out_indices[out_base + Int64(out_pos)] = k_tok
                                if cutlass.const_expr(self.write_scores):
                                    bits = Uint32(
                                        carry_u32[q_score_base + Int64(out_pos)]
                                    )
                                    out_scores[out_base + Int64(out_pos)] = (
                                        _raw_bits_to_f32(bits)
                                    )
                            else:
                                out_indices[out_base + Int64(out_pos)] = Int32(-1)
                                if cutlass.const_expr(self.write_scores):
                                    out_scores[out_base + Int64(out_pos)] = Float32(
                                        float("-inf")
                                    )
                            out_pos += Int32(threads)

            cute.arch.sync_threads()
            tile_idx += grid_dim


@lru_cache(maxsize=64)
def _build_fp8_prefill_fused_kernel(
    *,
    num_heads: int,
    topk: int,
    q_tile: int,
    carry_cap: int,
    output_physical_slots: bool,
    write_scores: bool,
    weights_bf16: bool,
) -> MultiQueryFusedFP8Kernel:
    return MultiQueryFusedFP8Kernel(
        num_heads=num_heads,
        topk=topk,
        q_tile=q_tile,
        carry_cap=carry_cap,
        output_physical_slots=output_physical_slots,
        write_scores=write_scores,
        weights_bf16=weights_bf16,
    )


def _has_real_storage(tensor: torch.Tensor) -> bool:
    return (
        tensor.numel() > 0 and not tensor.is_meta and not hasattr(tensor, "fake_mode")
    )


def run_fp8_prefill_fused(
    *,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    real_page_table: torch.Tensor,
    seqlens: torch.Tensor,
    carry_pairs: torch.Tensor,
    out_indices: torch.Tensor | None = None,
    out_scores: torch.Tensor | None = None,
    active_width: torch.Tensor | None = None,
    topk: int | None = None,
    q_tile: int | None = None,
    carry_cap: int | None = None,
    num_ctas: int | None = None,
    output_physical_slots: bool = False,
    launcher=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Launch the fused multi-query planar-FP8 prefill indexer kernel."""
    if q_fp8.ndim != 3:
        raise ValueError(f"q_fp8 must be rank-3, got {tuple(q_fp8.shape)}")
    q_rows, num_heads, head_dim = (int(x) for x in q_fp8.shape)
    if head_dim != _INDEX_HEAD_DIM:
        raise ValueError(f"head_dim must be {_INDEX_HEAD_DIM}, got {head_dim}")
    if q_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(f"q_fp8 must be float8_e4m3fn, got {q_fp8.dtype}")
    if not q_fp8.is_contiguous():
        raise ValueError("q_fp8 must be contiguous")
    if _has_real_storage(q_fp8) and q_fp8.data_ptr() % 16 != 0:
        raise ValueError(
            "fp8 prefill fused indexer requires 16-byte-aligned q_fp8 storage, "
            f"got data_ptr={q_fp8.data_ptr()}"
        )

    if weights.ndim == 3 and weights.shape[2] == 1:
        weights_2d = weights.squeeze(-1)
    elif weights.ndim == 2:
        weights_2d = weights
    else:
        raise ValueError(
            f"weights must have shape (M, H) or (M, H, 1), got {tuple(weights.shape)}"
        )
    if tuple(weights_2d.shape) != (q_rows, num_heads):
        raise ValueError(
            f"weights shape {tuple(weights_2d.shape)} does not match q_fp8 {(q_rows, num_heads)}"
        )
    if weights_2d.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"weights dtype must be float32 or bfloat16, got {weights_2d.dtype}"
        )
    if not weights_2d.is_contiguous():
        if launcher is not None:
            raise ValueError(
                "prepared fp8 prefill fused indexer requires contiguous weights"
            )
        weights_2d = weights_2d.contiguous()
    weights_bf16 = weights_2d.dtype == torch.bfloat16

    if index_k_cache.ndim != 2 or index_k_cache.dtype != torch.uint8:
        raise ValueError(
            f"index_k_cache must be rank-2 uint8, got shape={tuple(index_k_cache.shape)} dtype={index_k_cache.dtype}"
        )
    if index_k_cache.stride(1) != 1:
        raise ValueError(
            f"index_k_cache inner stride must be 1, got {index_k_cache.stride()}"
        )
    expected_width = _PAGE_SIZE * (_INDEX_HEAD_DIM + 4)
    if int(index_k_cache.shape[1]) != expected_width:
        raise ValueError(
            f"index_k_cache width must be {expected_width}, got {index_k_cache.shape[1]}"
        )
    num_cache_pages = int(index_k_cache.shape[0])
    k_cache_row_stride = int(index_k_cache.stride(0))
    if num_cache_pages > 1 and k_cache_row_stride < expected_width:
        raise ValueError(
            "index_k_cache outer stride must be at least one page wide "
            f"({expected_width} bytes), got {k_cache_row_stride}"
        )
    if num_cache_pages > 0 and k_cache_row_stride % 16 != 0:
        raise ValueError(
            "fp8 prefill fused indexer requires 16-byte-aligned index_k_cache row stride, "
            f"got {k_cache_row_stride}"
        )
    if _has_real_storage(index_k_cache) and index_k_cache.data_ptr() % 16 != 0:
        raise ValueError(
            "fp8 prefill fused indexer requires 16-byte-aligned index_k_cache storage, "
            f"got data_ptr={index_k_cache.data_ptr()}"
        )
    if _has_real_storage(index_k_cache) and num_cache_pages > 0:
        required_k_span = (num_cache_pages - 1) * k_cache_row_stride + expected_width
        available_k_bytes = (
            index_k_cache.untyped_storage().nbytes() - index_k_cache.storage_offset()
        )
        if required_k_span > available_k_bytes:
            raise ValueError(
                "index_k_cache storage is smaller than required page span: "
                f"required={required_k_span} bytes, available={available_k_bytes} bytes"
            )
    if real_page_table.ndim != 2:
        raise ValueError(
            f"real_page_table must be rank-2, got {tuple(real_page_table.shape)}"
        )

    if topk is None:
        if out_indices is not None:
            topk_val = int(out_indices.shape[1])
        elif out_scores is not None:
            topk_val = int(out_scores.shape[1])
        else:
            raise ValueError(
                "topk must be provided when out_indices and out_scores are None"
            )
    else:
        topk_val = int(topk)
    if out_indices is None:
        out_indices = torch.empty(
            (q_rows, topk_val), dtype=torch.int32, device=q_fp8.device
        )
    elif not out_indices.is_contiguous():
        raise ValueError("out_indices must be contiguous")
    if out_scores is not None and not out_scores.is_contiguous():
        raise ValueError("out_scores must be contiguous")

    if q_tile is None:
        if (
            carry_pairs.ndim == 3
            and int(carry_pairs.shape[1]) in _FP8_PREFILL_FUSED_Q_TILES
        ):
            qt = int(carry_pairs.shape[1])
        else:
            qt = fp8_prefill_fused_q_tile(num_heads)
    else:
        qt = int(q_tile)
    ccap = (
        fp8_prefill_fused_carry_cap(topk_val) if carry_cap is None else int(carry_cap)
    )
    write_scores = out_scores is not None

    compiled_launcher = None
    if launcher is not None:
        if isinstance(launcher, tuple):
            if len(launcher) != 3:
                raise ValueError(
                    "prepared prefill_fused launcher must be (launcher, write_scores, weights_bf16)"
                )
            compiled_launcher, compiled_write_scores, compiled_weights_bf16 = launcher
            if write_scores != bool(compiled_write_scores):
                raise ValueError(
                    "prepared prefill_fused output_scores presence must match the prepared declaration: "
                    f"prepared write_scores={bool(compiled_write_scores)}, runtime write_scores={write_scores}"
                )
            if weights_bf16 != bool(compiled_weights_bf16):
                raise ValueError(
                    "prepared prefill_fused query_weights dtype must match the prepared declaration: "
                    f"prepared weights_bf16={bool(compiled_weights_bf16)}, runtime weights_bf16={weights_bf16}"
                )
        else:
            compiled_launcher = launcher

    if q_rows == 0:
        return out_indices, out_scores

    carry_u64 = carry_pairs.view(torch.int64).reshape(-1)
    if num_ctas is None:
        max_slots = int(carry_u64.numel()) // (qt * ccap)
        num_tiles = max(1, (q_rows + qt - 1) // qt)
        num_ctas = max(1, min(num_tiles, max_slots))
    if int(carry_u64.numel()) < num_ctas * qt * ccap:
        raise ValueError("carry_pairs scratch is too small for planned CTA count")
    carry_u32 = carry_u64.view(torch.int32)

    if real_page_table.stride(1) != 1:
        if compiled_launcher is not None:
            raise ValueError(
                "prepared fp8 prefill fused indexer requires unit inner stride on real_page_table"
            )
        page_table_row0 = real_page_table[0].contiguous()
    else:
        page_table_row0 = real_page_table[0]
    page_table_width = int(page_table_row0.shape[0])

    has_active_width = 1 if active_width is not None else 0
    active_t = active_width if active_width is not None else seqlens
    scores_t = out_scores if out_scores is not None else out_indices.view(torch.float32)

    q_flat = q_fp8.view(torch.uint8).reshape(-1)
    w_flat = weights_2d.reshape(-1)
    # The kernel addresses index_k_cache via its 64-bit base pointer plus
    # Int64(pid) * k_cache_row_stride (bounded by num_cache_pages). Size the
    # 1D memref descriptor to one page so >2 GiB cache arenas do not overflow
    # CuTeDSL's 32-bit memref shape.
    k_flat_len = expected_width if num_cache_pages > 0 else 0
    k_flat = index_k_cache.as_strided((k_flat_len,), (1,))
    pt_flat = page_table_row0.reshape(-1)
    seq_flat = seqlens.reshape(-1)
    aw_flat = active_t.reshape(-1)
    oi_flat = out_indices.reshape(-1)
    os_flat = scores_t.reshape(-1)

    w_cutlass_dtype = cutlass.BFloat16 if weights_bf16 else cutlass.Float32
    w_align = 2 if weights_bf16 else 4
    cute_args = (
        _to_kernel_tensor(q_flat, cutlass.Uint8, assumed_align=16),
        _to_kernel_tensor(w_flat, w_cutlass_dtype, assumed_align=w_align),
        _to_kernel_tensor(k_flat, cutlass.Uint8, assumed_align=16),
        _to_kernel_tensor(pt_flat, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(seq_flat, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(aw_flat, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(carry_u32, cutlass.Uint32, assumed_align=8),
        _to_kernel_tensor(oi_flat, cutlass.Int32, assumed_align=4),
        _to_kernel_tensor(os_flat, cutlass.Float32, assumed_align=4),
        Int32(q_rows),
        Int32(page_table_width),
        Int32(num_cache_pages),
        Int64(k_cache_row_stride),
        Int32(has_active_width),
        Int32(num_ctas),
        current_cuda_stream(),
    )

    if compiled_launcher is not None:
        from b12x._lib.compiler import run_compiled

        run_compiled(compiled_launcher, cute_args)
        return out_indices, out_scores

    kernel = _build_fp8_prefill_fused_kernel(
        num_heads=num_heads,
        topk=topk_val,
        q_tile=qt,
        carry_cap=ccap,
        output_physical_slots=bool(output_physical_slots),
        write_scores=write_scores,
        weights_bf16=weights_bf16,
    )

    key_tensors = (
        ("q_flat", q_flat),
        ("w_flat", w_flat),
        ("k_flat", k_flat),
        ("pt_flat", pt_flat),
        ("seq_flat", seq_flat),
        ("aw_flat", aw_flat),
        ("carry_u32", carry_u32),
        ("oi_flat", oi_flat),
        ("os_flat", os_flat),
    )
    policy = (
        "fp8_prefill_fused",
        num_heads,
        topk_val,
        qt,
        ccap,
        bool(output_physical_slots),
        write_scores,
        weights_bf16,
    )
    cache_key = tuple(
        tensor_compile_fact(name, t, dynamic_dims=(0,)) for name, t in key_tensors
    ) + (policy,)
    labels = tuple(name for name, _ in key_tensors) + ("policy",)
    compile_spec = KernelCompileSpec.from_key(
        "attention.indexer.fp8_prefill_fused", 3, cache_key, labels=labels
    )
    b12x_launch(
        kernel,
        compile_spec=compile_spec,
        compile_args=cute_args,
        runtime_args=cute_args,
    )
    return out_indices, out_scores
