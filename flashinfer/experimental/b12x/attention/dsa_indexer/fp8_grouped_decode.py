# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped multi-query shared-K planar-FP8 decode DSA indexer.

Groups decode/verification queries that share a ``request_id`` (and therefore a
paged planar-FP8 index-K page table) into tiles of up to 16 queries, streams
each request's K pages once per group via double-buffered 4-page ``cp.async``
loads, scores all queries in the group simultaneously on SM120/SM121 FP8 tensor
cores (``mma.sync.aligned.m16n8k32``), and dynamically splits K across SMs when
active request count is smaller than the GPU SM count.
"""

from __future__ import annotations

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compiler import (
    KernelCompileSpec,
    launch as b12x_launch,
    run_compiled,
    tensor_compile_fact,
)
from b12x._lib.intrinsics.math import fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_pred,
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import f32_to_raw_bits
from b12x._lib.utils.device import current_cuda_stream, effective_cooperative_sms
from b12x.attention.dsa_indexer.contiguous_kernel import (
    _INDEX_HEAD_DIM,
    _permuted_offset_128b,
    _smem_addr_from_b128_offset,
    _to_kernel_tensor,
)
from b12x.attention.dsa_indexer.tiled_topk import (
    _convert_to_uint32,
    _smem_ld,
    _smem_red_add,
    _smem_st,
    _smem_xadd,
)

_PAGE_SIZE = 64
_Q_TILE = 16
_THREADS = 512
_WARPS = _THREADS // 32
_PAGES_PER_STEP = 4
_STEP_TOKENS = _PAGES_PER_STEP * _PAGE_SIZE
_TOPK_MAX = 2048
_MAX_HEADS = 14
_MAX_SPLITS = 24
_MERGE_SMEM_CAP = 3072
_BUILD_SMEM_GROUPS = 512
# Per-group descriptor layout in group_meta (after 2 header words):
#   [req_id, q_count, q_row_0 .. q_row_15] = 18 Int32 words per group.
_GROUP_STRIDE = 18


@dsl_user_op
def _raw_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def _ctz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    result = llvm.inline_asm(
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
    return Int32(result)


def _align_up(value: int, multiple: int) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


def _tensor_address(tensor: torch.Tensor) -> int:
    if hasattr(tensor, "fake_mode") or tensor.is_meta:
        return int(tensor.storage_offset()) * int(tensor.element_size())
    return int(tensor.data_ptr())


def fp8_grouped_decode_carry_cap(topk: int) -> int:
    """Bounded per-query carry capacity (multiple of 512, at least topk + 1536)."""
    topk = int(topk)
    if topk <= 0 or topk > _TOPK_MAX:
        raise ValueError(
            f"fp8 grouped decode indexer requires 0 < topk <= {_TOPK_MAX}, got {topk}"
        )
    return _align_up(topk + 1536, 512)


def fp8_grouped_decode_num_ctas(
    *,
    max_q_rows: int,
    device: torch.device | str | None = None,
    reserve_sms: int = 0,
    available_sms: int | None = None,
) -> int:
    """Fixed persistent CTA count for grouped planar-FP8 decode."""
    if device is None:
        sms = int(available_sms) if available_sms else 48
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            sms = int(available_sms) if available_sms else 48
        else:
            sms = effective_cooperative_sms(
                dev, reserve_sms, available_sms=available_sms
            )
    return max(1, min(int(sms), max(1, int(max_q_rows)) * _MAX_SPLITS))


def fp8_grouped_decode_carry_slots(max_q_rows: int) -> int:
    """Per-CTA query slots retained in carry buffers (<= 16)."""
    return max(1, min(_Q_TILE, int(max_q_rows)))


def fp8_grouped_decode_scratch_shapes(
    *,
    max_q_rows: int,
    topk: int,
    num_ctas: int,
) -> tuple[
    tuple[tuple[int, ...], torch.dtype],
    tuple[tuple[int, ...], torch.dtype],
    tuple[tuple[int, ...], torch.dtype],
]:
    """Fixed, sequence-length-independent scratch shapes for grouped planar-FP8 decode.

    Returns ``(carry_pairs, split_counts, group_meta)`` specs:
    - ``carry_pairs``: ``uint64 [num_ctas * carry_slots * carry_cap]`` (also holds
      per-split top-k pairs in-place for the merge kernel when ``num_splits > 1``)
    - ``split_counts``: ``int32 [num_ctas * carry_slots]``
    - ``group_meta``: ``int32 [2 + max_q_rows * (18 + 2)]`` holding
      ``[num_groups, splits_per_group]``, per-group descriptors (18 words each),
      and per-row ``(group_idx, q_local)`` reverse map (2 words per row).
    """
    max_q_rows = max(1, int(max_q_rows))
    topk = int(topk)
    num_ctas = max(1, int(num_ctas))
    carry_slots = fp8_grouped_decode_carry_slots(max_q_rows)
    carry_cap = fp8_grouped_decode_carry_cap(topk)
    meta_words = 2 + max_q_rows * _GROUP_STRIDE + max_q_rows * 2
    return (
        ((num_ctas * carry_slots * carry_cap,), torch.uint64),
        ((num_ctas * carry_slots,), torch.int32),
        ((meta_words,), torch.int32),
    )


def supports_fp8_grouped_decode(
    *,
    num_heads: int,
    head_dim: int,
    page_size: int,
    topk: int,
    has_request_ids: bool,
    score_mode: str = "dsa",
    output_physical_slots: bool = False,
    k_cache_row_stride: int | None = None,
    k_cache_alignment: int | None = None,
    q_fp8_alignment: int | None = None,
) -> bool:
    """Return whether a planar-FP8 decode plan can run on the grouped kernel."""
    if k_cache_row_stride is not None and int(k_cache_row_stride) % 16 != 0:
        return False
    if k_cache_alignment is not None and int(k_cache_alignment) < 16:
        return False
    if q_fp8_alignment is not None and int(q_fp8_alignment) < 16:
        return False
    return (
        bool(has_request_ids)
        and str(score_mode) == "dsa"
        and not bool(output_physical_slots)
        and int(head_dim) == _INDEX_HEAD_DIM
        and int(page_size) == _PAGE_SIZE
        and 0 < int(num_heads) <= _MAX_HEADS
        and 0 < int(topk) <= _TOPK_MAX
    )


def validate_fp8_grouped_decode_eligibility(
    *,
    route: str,
    mode: str,
    shared_page_table: bool = False,
    has_request_ids: bool,
    num_heads: int,
    head_dim: int = _INDEX_HEAD_DIM,
    page_size: int,
    topk: int,
    score_mode: str = "dsa",
    output_physical_slots: bool = False,
    k_cache_row_stride: int | None = None,
    k_cache_alignment: int | None = None,
    q_fp8_alignment: int | None = None,
) -> bool:
    """Validate grouped planar-FP8 decode eligibility and report whether it applies.

    Returns ``False`` when neither ``route == "paged_grouped"`` nor
    ``has_request_ids`` requests the grouped planar-FP8 decode route.
    Raises ``ValueError`` when grouped decode is requested or implied by
    ``request_ids`` on an incompatible route, mode, or tensor/capacity ABI.
    """
    route_s = str(route)
    if route_s == "paged_grouped" and not has_request_ids:
        raise ValueError("grouped paged indexer route requires request_ids")
    if has_request_ids and route_s not in ("auto", "paged_grouped"):
        raise ValueError(
            f"request_ids on planar-FP8 plans is unsupported on route {route_s!r}; "
            "use auto or paged_grouped"
        )
    if not has_request_ids and route_s != "paged_grouped":
        return False
    if shared_page_table or str(mode) != "decode":
        raise ValueError("grouped paged indexer route is decode-only")
    if output_physical_slots:
        raise ValueError(
            "grouped paged indexer route requires logical output_index_space"
        )
    if not supports_fp8_grouped_decode(
        num_heads=num_heads,
        head_dim=head_dim,
        page_size=page_size,
        topk=topk,
        has_request_ids=True,
        score_mode=score_mode,
        output_physical_slots=False,
        k_cache_row_stride=k_cache_row_stride,
        k_cache_alignment=k_cache_alignment,
        q_fp8_alignment=q_fp8_alignment,
    ):
        raise ValueError(
            "grouped paged indexer route is unavailable for the declared caps/ABI: "
            f"num_q_heads={int(num_heads)}, head_dim={int(head_dim)}, "
            f"page_size={int(page_size)}, topk={int(topk)}, "
            f"score_mode={score_mode!r}"
        )
    return True


@cute.jit
def _suffix_sum_4096(
    s_hist: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    tx: Int32,
    warp: Int32,
    lane: Int32,
):
    b = tx * Int32(8)
    v0 = Int32(s_hist[b])
    v1 = Int32(s_hist[b + Int32(1)])
    v2 = Int32(s_hist[b + Int32(2)])
    v3 = Int32(s_hist[b + Int32(3)])
    v4 = Int32(s_hist[b + Int32(4)])
    v5 = Int32(s_hist[b + Int32(5)])
    v6 = Int32(s_hist[b + Int32(6)])
    v7 = Int32(s_hist[b + Int32(7)])
    s7 = v7
    s6 = v6 + s7
    s5 = v5 + s6
    s4 = v4 + s5
    s3 = v3 + s4
    s2 = v2 + s3
    s1 = v1 + s2
    s0 = v0 + s1
    wsum = s0
    for delta in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_down(wsum, offset=1 << delta)
        if lane < Int32(32 - (1 << delta)):
            wsum = wsum + other
    if lane == Int32(0):
        s_warp_scratch[warp] = wsum
    cute.arch.sync_threads()

    ws = Int32(s_warp_scratch[lane]) if lane < Int32(16) else Int32(0)
    for delta in cutlass.range_constexpr(4):
        other = cute.arch.shuffle_sync_down(ws, offset=1 << delta)
        if lane < Int32(16 - (1 << delta)):
            ws = ws + other
    suffix_after_warp = Int32(0)
    if warp < Int32(15):
        suffix_after_warp = cute.arch.shuffle_sync(ws, warp + Int32(1))
    after_me = (wsum + suffix_after_warp) - s0
    s_hist[b] = s0 + after_me
    s_hist[b + Int32(1)] = s1 + after_me
    s_hist[b + Int32(2)] = s2 + after_me
    s_hist[b + Int32(3)] = s3 + after_me
    s_hist[b + Int32(4)] = s4 + after_me
    s_hist[b + Int32(5)] = s5 + after_me
    s_hist[b + Int32(6)] = s6 + after_me
    s_hist[b + Int32(7)] = s7 + after_me
    cute.arch.sync_threads()


@cute.jit
def _suffix_sum_1024(
    s_hist: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    tx: Int32,
    warp: Int32,
    lane: Int32,
):
    b0 = tx * Int32(2)
    v0 = Int32(s_hist[b0])
    v1 = Int32(s_hist[b0 + Int32(1)])
    wsum = v0 + v1
    for delta in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_down(wsum, offset=1 << delta)
        if lane < Int32(32 - (1 << delta)):
            wsum = wsum + other
    if lane == Int32(0):
        s_warp_scratch[warp] = wsum
    cute.arch.sync_threads()

    ws = Int32(s_warp_scratch[lane]) if lane < Int32(16) else Int32(0)
    for delta in cutlass.range_constexpr(4):
        other = cute.arch.shuffle_sync_down(ws, offset=1 << delta)
        if lane < Int32(16 - (1 << delta)):
            ws = ws + other
    suffix_after_warp = Int32(0)
    if warp < Int32(15):
        suffix_after_warp = cute.arch.shuffle_sync(ws, warp + Int32(1))
    s_hist[b0] = wsum + suffix_after_warp
    s_hist[b0 + Int32(1)] = (wsum - v0) + suffix_after_warp
    cute.arch.sync_threads()


@cute.jit
def _suffix_sum_64(
    s_hist: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    tx: Int32,
    warp: Int32,
    lane: Int32,
):
    val = Int32(0)
    if tx < Int32(64):
        val = Int32(s_hist[tx])
        for delta in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_down(val, offset=1 << delta)
            if lane < Int32(32 - (1 << delta)):
                val = val + other
        if lane == Int32(0):
            s_warp_scratch[warp] = val
    cute.arch.sync_threads()

    if tx < Int32(64):
        extra = Int32(s_warp_scratch[Int32(1)]) if warp == Int32(0) else Int32(0)
        s_hist[tx] = val + extra
    cute.arch.sync_threads()


@cute.jit
def _radix_select_carry_slots_smem(
    carry_pairs: cute.Tensor,
    carry_base: Int64,
    n_total: Int32,
    topk_static: cutlass.Constexpr[int],
    tx: Int32,
    warp: Int32,
    lane: Int32,
    s_pairs: cute.Tensor,
    s_hist0: cute.Tensor,
    s_warp_scratch: cute.Tensor,
    s_out: cute.Tensor,
    s_cand_idx0: cute.Tensor,
    s_cand_idx1: cute.Tensor,
    h0_addr: Int32,
    s_ctrl_addr: Int32,
    threads: cutlass.Constexpr[int],
):
    ctr_addr = s_ctrl_addr
    thr_addr = s_ctrl_addr + Int32(4)
    ni0_addr = s_ctrl_addr + Int32(8)
    ni1_addr = s_ctrl_addr + Int32(12)
    lr_addr = s_ctrl_addr + Int32(16)

    if tx == Int32(0):
        _smem_st(ctr_addr, Int32(0), Int32(0))
        _smem_st(ni0_addr, Int32(0), Int32(0))
        _smem_st(ni1_addr, Int32(0), Int32(0))
    s_hist0[tx] = Int32(0)
    s_hist0[tx + Int32(512)] = Int32(0)
    if tx == Int32(0):
        s_hist0[Int32(1024)] = Int32(0)
    cute.arch.sync_threads()

    i = tx
    while i < n_total:
        pair = Uint64(carry_pairs[carry_base + Int64(i)])
        s_pairs[i] = pair
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        _smem_red_add(h0_addr, Int32(key >> Uint32(22)), Int32(1))
        i += Int32(threads)
    cute.arch.sync_threads()

    _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
    b0 = tx * Int32(2)
    if Int32(s_hist0[b0]) >= Int32(topk_static) and Int32(
        s_hist0[b0 + Int32(1)]
    ) < Int32(topk_static):
        _smem_st(thr_addr, Int32(0), b0)
        _smem_st(lr_addr, Int32(0), Int32(topk_static) - Int32(s_hist0[b0 + Int32(1)]))
    b1 = b0 + Int32(1)
    if Int32(s_hist0[b1]) >= Int32(topk_static) and Int32(
        s_hist0[b1 + Int32(1)]
    ) < Int32(topk_static):
        _smem_st(thr_addr, Int32(0), b1)
        _smem_st(lr_addr, Int32(0), Int32(topk_static) - Int32(s_hist0[b1 + Int32(1)]))
    cute.arch.sync_threads()

    p0 = _smem_ld(thr_addr, Int32(0))
    remaining = _smem_ld(lr_addr, Int32(0))
    i = tx
    while i < n_total:
        pair = Uint64(s_pairs[i])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        d = Int32(key >> Uint32(22))
        if d > p0:
            pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
            if pos < Int32(topk_static):
                s_out[pos] = Uint16(i)
        elif d == p0:
            cpos = _smem_xadd(ni0_addr, Int32(0), Int32(1))
            s_cand_idx0[cpos] = Uint16(i)
        i += Int32(threads)
    cute.arch.sync_threads()

    n_cand = _smem_ld(ni0_addr, Int32(0))
    s_hist0[tx] = Int32(0)
    s_hist0[tx + Int32(512)] = Int32(0)
    if tx == Int32(0):
        s_hist0[Int32(1024)] = Int32(0)
        _smem_st(ni1_addr, Int32(0), Int32(0))
    cute.arch.sync_threads()

    i = tx
    while i < n_cand:
        idx = Int32(s_cand_idx0[i])
        pair = Uint64(s_pairs[idx])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        _smem_red_add(h0_addr, Int32((key >> Uint32(12)) & Uint32(1023)), Int32(1))
        i += Int32(threads)
    cute.arch.sync_threads()

    _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
    if Int32(s_hist0[b0]) >= remaining and Int32(s_hist0[b0 + Int32(1)]) < remaining:
        _smem_st(thr_addr, Int32(0), b0)
        _smem_st(lr_addr, Int32(0), remaining - Int32(s_hist0[b0 + Int32(1)]))
    if Int32(s_hist0[b1]) >= remaining and Int32(s_hist0[b1 + Int32(1)]) < remaining:
        _smem_st(thr_addr, Int32(0), b1)
        _smem_st(lr_addr, Int32(0), remaining - Int32(s_hist0[b1 + Int32(1)]))
    cute.arch.sync_threads()

    p1 = _smem_ld(thr_addr, Int32(0))
    remaining = _smem_ld(lr_addr, Int32(0))
    i = tx
    while i < n_cand:
        idx = Int32(s_cand_idx0[i])
        pair = Uint64(s_pairs[idx])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        d = Int32((key >> Uint32(12)) & Uint32(1023))
        if d > p1:
            pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
            if pos < Int32(topk_static):
                s_out[pos] = Uint16(idx)
        elif d == p1:
            cpos = _smem_xadd(ni1_addr, Int32(0), Int32(1))
            s_cand_idx1[cpos] = Uint16(idx)
        i += Int32(threads)
    cute.arch.sync_threads()

    n_cand = _smem_ld(ni1_addr, Int32(0))
    if tx < Int32(65):
        s_hist0[tx] = Int32(0)
    if tx == Int32(0):
        _smem_st(ni0_addr, Int32(0), Int32(0))
    cute.arch.sync_threads()

    i = tx
    while i < n_cand:
        idx = Int32(s_cand_idx1[i])
        pair = Uint64(s_pairs[idx])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        _smem_red_add(h0_addr, Int32((key >> Uint32(6)) & Uint32(63)), Int32(1))
        i += Int32(threads)
    cute.arch.sync_threads()

    _suffix_sum_64(s_hist0, s_warp_scratch, tx, warp, lane)
    if tx < Int32(64):
        if (
            Int32(s_hist0[tx]) >= remaining
            and Int32(s_hist0[tx + Int32(1)]) < remaining
        ):
            _smem_st(thr_addr, Int32(0), tx)
            _smem_st(lr_addr, Int32(0), remaining - Int32(s_hist0[tx + Int32(1)]))
    cute.arch.sync_threads()

    p2 = _smem_ld(thr_addr, Int32(0))
    remaining = _smem_ld(lr_addr, Int32(0))
    i = tx
    while i < n_cand:
        idx = Int32(s_cand_idx1[i])
        pair = Uint64(s_pairs[idx])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        d = Int32((key >> Uint32(6)) & Uint32(63))
        if d > p2:
            pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
            if pos < Int32(topk_static):
                s_out[pos] = Uint16(idx)
        elif d == p2:
            cpos = _smem_xadd(ni0_addr, Int32(0), Int32(1))
            s_cand_idx0[cpos] = Uint16(idx)
        i += Int32(threads)
    cute.arch.sync_threads()

    n_cand = _smem_ld(ni0_addr, Int32(0))
    if tx < Int32(65):
        s_hist0[tx] = Int32(0)
    cute.arch.sync_threads()

    i = tx
    while i < n_cand:
        idx = Int32(s_cand_idx0[i])
        pair = Uint64(s_pairs[idx])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        _smem_red_add(h0_addr, Int32(key & Uint32(63)), Int32(1))
        i += Int32(threads)
    cute.arch.sync_threads()

    _suffix_sum_64(s_hist0, s_warp_scratch, tx, warp, lane)
    if tx < Int32(64):
        if (
            Int32(s_hist0[tx]) >= remaining
            and Int32(s_hist0[tx + Int32(1)]) < remaining
        ):
            _smem_st(thr_addr, Int32(0), tx)
            _smem_st(lr_addr, Int32(0), remaining - Int32(s_hist0[tx + Int32(1)]))
    cute.arch.sync_threads()

    p3 = _smem_ld(thr_addr, Int32(0))
    i = tx
    while i < n_cand:
        idx = Int32(s_cand_idx0[i])
        pair = Uint64(s_pairs[idx])
        key = _convert_to_uint32(_raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF))))
        d = Int32(key & Uint32(63))
        if d > p3:
            pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
            if pos < Int32(topk_static):
                s_out[pos] = Uint16(idx)
        elif d == p3:
            old_rem = _smem_xadd(lr_addr, Int32(0), Int32(-1))
            if old_rem > Int32(0):
                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                if pos < Int32(topk_static):
                    s_out[pos] = Uint16(idx)
        i += Int32(threads)
    cute.arch.sync_threads()


@cute.jit
def _admit_quad_4(
    q_local: Int32,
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
    group_id: Int32,
    tid: Int32,
    s_count_addr: Int32,
    need_trim_addr: Int32,
    trim_trigger: Int32,
    carry_pairs: cute.Tensor,
    cta_carry_base: Int64,
    carry_cap: cutlass.Constexpr[int],
):
    p0 = (k0 < q_sl) & (s0 > q_cut)
    p1 = (k1 < q_sl) & (s1 > q_cut)
    p2 = (k2 < q_sl) & (s2 > q_cut)
    p3 = (k3 < q_sl) & (s3 > q_cut)
    any_lane = p0 | p1 | p2 | p3
    ballot = Uint32(cute.arch.vote_ballot_sync(any_lane))
    if ballot != Uint32(0):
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
        base = Int32(0)
        if (tid == Int32(3)) & (pref > Int32(0)):
            base = _smem_xadd(s_count_addr, q_local, pref)
            if base + pref > trim_trigger:
                _smem_st(need_trim_addr, Int32(0), Int32(1))
        base = cute.arch.shuffle_sync(base, group_id * Int32(4) + Int32(3))
        if any_lane:
            slot = base + lane_off
            q_cbase = cta_carry_base + Int64(q_local) * Int64(carry_cap)
            if p0:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k0)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s0))
                slot = slot + Int32(1)
            if p1:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k1)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s1))
                slot = slot + Int32(1)
            if p2:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k2)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s2))
                slot = slot + Int32(1)
            if p3:
                carry_pairs[q_cbase + Int64(slot)] = (
                    Uint64(Uint32(k3)) << Uint64(32)
                ) | Uint64(f32_to_raw_bits(s3))


@dsl_user_op
def _cp_async4_shared_global_l2_256b_l2hint(
    smem_addr: Int32,
    gmem_addr: Int64,
    cache_policy: Uint64,
    *,
    loc=None,
    ip=None,
):
    """16-byte ``cp.async.cg.shared.global.L2::256B.L2::cache_hint`` copy."""
    # Masking smem_addr to 20 bits (1 MiB > SM120 SMEM) prevents ptxas 13.x on
    # sm_120a from folding a uniform dynamic-SMEM base (UR) into LDGSTS alongside
    # the L2 cache-policy descriptor, which otherwise mis-encodes desc[UR1] (err 715).
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 sm; and.b32 sm, $0, 0x000fffff; cp.async.cg.shared.global.L2::256B.L2::cache_hint [sm], [$1], 16, $2; }",
        "r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _issue_4page_step_range(
    stage_idx: Int32,
    p_base: Int32,
    p_min: Int32,
    cp_page_slot: Int32,
    tx_in_page: Int32,
    page_table: cute.Tensor,
    req_pt_base: Int64,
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
    k_l2_policy: Uint64,
):
    p_my = p_base - cp_page_slot
    pid_my = (
        Int32(page_table[req_pt_base + Int64(p_my)]) if p_my >= p_min else Int32(-1)
    )
    v_my = Int32(1) if ((pid_my >= Int32(0)) & (pid_my < num_cache_pages)) else Int32(0)
    if tx_in_page == Int32(0):
        s_ctrl[Int32(6) + stage_idx * Int32(4) + cp_page_slot] = v_my
    if v_my != Int32(0):
        poff = Int64(pid_my) * k_cache_row_stride + k_cp_src_off0
        _cp_async4_shared_global_l2_256b_l2hint(
            s_k_stage_base + k_cp_dst_off0,
            get_ptr_as_int64(index_k_cache, poff),
            k_l2_policy,
        )
        _cp_async4_shared_global_l2_256b_l2hint(
            s_k_stage_base + k_cp_dst_off1,
            get_ptr_as_int64(index_k_cache, poff + Int64(16 * _INDEX_HEAD_DIM)),
            k_l2_policy,
        )
        _cp_async4_shared_global_l2_256b_l2hint(
            s_k_stage_base + k_cp_dst_off2,
            get_ptr_as_int64(index_k_cache, poff + Int64(32 * _INDEX_HEAD_DIM)),
            k_l2_policy,
        )
        _cp_async4_shared_global_l2_256b_l2hint(
            s_k_stage_base + k_cp_dst_off3,
            get_ptr_as_int64(index_k_cache, poff + Int64(48 * _INDEX_HEAD_DIM)),
            k_l2_policy,
        )
        if ks_cp_active:
            cp_async4_shared_global_l2hint(
                s_ks_stage_base + ks_cp_dst_off,
                get_ptr_as_int64(
                    index_k_cache,
                    Int64(pid_my) * k_cache_row_stride + ks_cp_src_off,
                ),
                k_l2_policy,
            )
    cute.arch.cp_async_commit_group()


class _FP8GroupBuildKernel:
    """Group query rows by request_id (<= carry_slots per tile) and choose split-K."""

    def __init__(self, carry_slots: int, max_splits: int = _MAX_SPLITS):
        self.carry_slots = int(carry_slots)
        self.max_splits = int(max_splits)

    @cute.jit
    def __call__(
        self,
        request_ids: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        group_meta: cute.Tensor,
        q_rows: Int32,
        num_requests: Int32,
        num_ctas: Int32,
        page_table_width: Int32,
        has_active_width: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            request_ids,
            seqlens,
            active_width,
            group_meta,
            q_rows,
            num_requests,
            num_ctas,
            page_table_width,
            has_active_width,
        ).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        request_ids: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        group_meta: cute.Tensor,
        q_rows: Int32,
        num_requests: Int32,
        num_ctas: Int32,
        page_table_width: Int32,
        has_active_width: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        tx = Int32(tx_u)
        carry_slots = Int32(self.carry_slots)
        smem_groups = _BUILD_SMEM_GROUPS

        smem = cutlass.utils.SmemAllocator()
        s_req_id = smem.allocate_tensor(
            Int32, cute.make_layout((smem_groups,)), byte_alignment=16
        )
        s_q_cnt = smem.allocate_tensor(
            Int32, cute.make_layout((smem_groups,)), byte_alignment=16
        )
        s_g_rows = smem.allocate_tensor(
            Int32, cute.make_layout((smem_groups * _Q_TILE,)), byte_alignment=16
        )
        s_in_rid = smem.allocate_tensor(
            Int32, cute.make_layout((smem_groups,)), byte_alignment=16
        )
        s_rev_g = smem.allocate_tensor(
            Int32, cute.make_layout((smem_groups,)), byte_alignment=16
        )
        s_rev_ql = smem.allocate_tensor(
            Int32, cute.make_layout((smem_groups,)), byte_alignment=16
        )

        max_width_tokens = page_table_width * Int32(_PAGE_SIZE)
        active_bound = max_width_tokens
        if has_active_width != Int32(0):
            aw = Int32(0)
            if tx == Int32(0):
                aw = Int32(active_width[Int32(0)])
            aw = cute.arch.shuffle_sync(aw, Int32(0))
            if aw < Int32(0):
                aw = Int32(0)
            if aw < active_bound:
                active_bound = aw

        rev_base = Int32(2) + q_rows * Int32(_GROUP_STRIDE)
        num_groups = Int32(0)
        local_max_len = Int32(0)
        last_rid = Int32(-1)
        last_g = Int32(-1)
        last_ql = Int32(0)

        chunk_base = Int32(0)
        while chunk_base < q_rows:
            chunk_len = q_rows - chunk_base
            if chunk_len > Int32(smem_groups):
                chunk_len = Int32(smem_groups)

            # Parallel coalesced preload of request_ids and seqlens max-reduction.
            j = tx
            while j < chunk_len:
                r_idx = chunk_base + j
                rid_j = Int32(request_ids[r_idx])
                s_in_rid[j] = rid_j
                if (rid_j >= Int32(0)) & (rid_j < num_requests):
                    sl_j = Int32(seqlens[r_idx])
                    if sl_j < Int32(0):
                        sl_j = Int32(0)
                    if sl_j > active_bound:
                        sl_j = active_bound
                    if sl_j > local_max_len:
                        local_max_len = sl_j
                j += Int32(32)
            cute.arch.sync_threads()

            j = Int32(0)
            while j < chunk_len:
                r = chunk_base + j
                rid = Int32(s_in_rid[j])
                if (rid >= Int32(0)) & (rid < num_requests):
                    if (rid == last_rid) & (last_ql < carry_slots):
                        if tx == Int32(0):
                            if last_g < Int32(smem_groups):
                                s_g_rows[last_g * Int32(_Q_TILE) + last_ql] = r
                                s_q_cnt[last_g] = last_ql + Int32(1)
                            else:
                                g_off = Int32(2) + last_g * Int32(_GROUP_STRIDE)
                                group_meta[g_off + Int32(2) + last_ql] = r
                                group_meta[g_off + Int32(1)] = last_ql + Int32(1)
                            s_rev_g[j] = last_g
                            s_rev_ql[j] = last_ql
                        last_ql = last_ql + Int32(1)
                    else:
                        cute.arch.sync_threads()
                        found_g = Int32(-1)
                        smem_lim = (
                            num_groups
                            if num_groups < Int32(smem_groups)
                            else Int32(smem_groups)
                        )
                        g_base = Int32(0)
                        while (g_base < smem_lim) & (found_g < Int32(0)):
                            gg = g_base + tx
                            match = False
                            if gg < smem_lim:
                                match = (Int32(s_req_id[gg]) == rid) & (
                                    Int32(s_q_cnt[gg]) < carry_slots
                                )
                            bm = Uint32(cute.arch.vote_ballot_sync(match))
                            if bm != Uint32(0):
                                found_g = g_base + _ctz_u32(bm)
                            g_base += Int32(32)

                        if (found_g < Int32(0)) & (num_groups > Int32(smem_groups)):
                            g_base = Int32(smem_groups)
                            while (g_base < num_groups) & (found_g < Int32(0)):
                                gg = g_base + tx
                                match = False
                                if gg < num_groups:
                                    g_off_m = Int32(2) + gg * Int32(_GROUP_STRIDE)
                                    match = (Int32(group_meta[g_off_m]) == rid) & (
                                        Int32(group_meta[g_off_m + Int32(1)])
                                        < carry_slots
                                    )
                                bm = Uint32(cute.arch.vote_ballot_sync(match))
                                if bm != Uint32(0):
                                    found_g = g_base + _ctz_u32(bm)
                                g_base += Int32(32)

                        if found_g < Int32(0):
                            found_g = num_groups
                            num_groups = num_groups + Int32(1)
                            if tx == Int32(0):
                                if found_g < Int32(smem_groups):
                                    s_req_id[found_g] = rid
                                    s_q_cnt[found_g] = Int32(1)
                                    s_g_rows[found_g * Int32(_Q_TILE)] = r
                                else:
                                    g_off = Int32(2) + found_g * Int32(_GROUP_STRIDE)
                                    group_meta[g_off] = rid
                                    group_meta[g_off + Int32(1)] = Int32(1)
                                    group_meta[g_off + Int32(2)] = r
                                s_rev_g[j] = found_g
                                s_rev_ql[j] = Int32(0)
                            last_rid = rid
                            last_g = found_g
                            last_ql = Int32(1)
                        else:
                            new_ql = Int32(0)
                            if tx == Int32(0):
                                ql = Int32(0)
                                if found_g < Int32(smem_groups):
                                    ql = Int32(s_q_cnt[found_g])
                                    s_g_rows[found_g * Int32(_Q_TILE) + ql] = r
                                    s_q_cnt[found_g] = ql + Int32(1)
                                else:
                                    g_off = Int32(2) + found_g * Int32(_GROUP_STRIDE)
                                    ql = Int32(group_meta[g_off + Int32(1)])
                                    group_meta[g_off + Int32(2) + ql] = r
                                    group_meta[g_off + Int32(1)] = ql + Int32(1)
                                s_rev_g[j] = found_g
                                s_rev_ql[j] = ql
                                new_ql = ql + Int32(1)
                            new_ql = cute.arch.shuffle_sync(new_ql, Int32(0))
                            last_rid = rid
                            last_g = found_g
                            last_ql = new_ql
                        cute.arch.sync_threads()
                else:
                    if tx == Int32(0):
                        s_rev_g[j] = Int32(-1)
                        s_rev_ql[j] = Int32(-1)
                j += Int32(1)

            cute.arch.sync_threads()
            # Parallel flush of reverse map for this chunk.
            j = tx
            while j < chunk_len:
                r_idx = chunk_base + j
                group_meta[rev_base + r_idx * Int32(2)] = Int32(s_rev_g[j])
                group_meta[rev_base + r_idx * Int32(2) + Int32(1)] = Int32(s_rev_ql[j])
                j += Int32(32)
            cute.arch.sync_threads()
            chunk_base += Int32(smem_groups)

        # Parallel flush of buffered group descriptors [0..smem_lim).
        smem_lim = num_groups if num_groups < Int32(smem_groups) else Int32(smem_groups)
        g = tx
        while g < smem_lim:
            g_off = Int32(2) + g * Int32(_GROUP_STRIDE)
            cnt_g = Int32(s_q_cnt[g])
            group_meta[g_off] = Int32(s_req_id[g])
            group_meta[g_off + Int32(1)] = cnt_g
            ql = Int32(0)
            while ql < cnt_g:
                group_meta[g_off + Int32(2) + ql] = Int32(
                    s_g_rows[g * Int32(_Q_TILE) + ql]
                )
                ql += Int32(1)
            g += Int32(32)

        # Warp max-reduction for global_max_len.
        for delta in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_down(local_max_len, offset=1 << delta)
            if other > local_max_len:
                local_max_len = other

        if tx == Int32(0):
            global_max_len = local_max_len
            max_pages = (global_max_len + Int32(_PAGE_SIZE - 1)) // Int32(_PAGE_SIZE)
            splits = Int32(1)
            if num_groups > Int32(0) and max_pages > Int32(8):
                splits = num_ctas // num_groups
                if splits > Int32(self.max_splits):
                    splits = Int32(self.max_splits)
                # Keep at least 32 pages (2048 tokens) per split so merge volume stays bounded.
                max_by_pages = (max_pages + Int32(31)) // Int32(32)
                if splits > max_by_pages:
                    splits = max_by_pages
                if splits < Int32(1):
                    splits = Int32(1)
            group_meta[Int32(0)] = num_groups
            group_meta[Int32(1)] = splits


class _FP8GroupedScoreKernel:
    """Shared-K FP8 tensor-core scorer with dynamic split-K across active groups."""

    def __init__(
        self,
        *,
        num_heads: int,
        topk: int,
        carry_slots: int,
        carry_cap: int,
    ):
        self.num_heads = int(num_heads)
        self.topk = int(topk)
        self.carry_slots = int(carry_slots)
        self.carry_cap = int(carry_cap)
        self.threads = _THREADS

    @cute.jit
    def __call__(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        index_k_cache: cute.Tensor,
        page_table: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        group_meta: cute.Tensor,
        carry_pairs: cute.Tensor,
        split_counts: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        page_table_width: Int32,
        page_table_row_stride: Int64,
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
            page_table,
            seqlens,
            active_width,
            group_meta,
            carry_pairs,
            split_counts,
            out_indices,
            out_scores,
            q_rows,
            page_table_width,
            page_table_row_stride,
            num_cache_pages,
            k_cache_row_stride,
            has_active_width,
        ).launch(grid=(num_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_bytes: cute.Tensor,
        weights: cute.Tensor,
        index_k_cache: cute.Tensor,
        page_table: cute.Tensor,
        seqlens: cute.Tensor,
        active_width: cute.Tensor,
        group_meta: cute.Tensor,
        carry_pairs: cute.Tensor,
        split_counts: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        page_table_width: Int32,
        page_table_row_stride: Int64,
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

        num_groups = Int32(group_meta[Int32(0)])
        num_splits = Int32(group_meta[Int32(1)])
        safe_splits = num_splits if num_splits > Int32(0) else Int32(1)
        groups_per_wave = grid_dim // safe_splits

        num_heads = self.num_heads
        q_tile = _Q_TILE
        carry_slots = self.carry_slots
        topk_static = self.topk
        carry_cap = self.carry_cap
        threads = self.threads
        step_tokens = _STEP_TOKENS
        trim_trigger = carry_cap - step_tokens

        k_stage_bytes = step_tokens * _INDEX_HEAD_DIM
        ks_offset = 2 * k_stage_bytes
        k_union_bytes = ks_offset + 2 * step_tokens * 4

        hist0_off = 0
        out_off = _align_up(1025 * 4, 16)
        cand_idx0_off = _align_up(out_off + topk_static * 2, 16)
        cand_idx1_off = _align_up(cand_idx0_off + carry_cap * 2, 16)
        pairs_off = _align_up(cand_idx1_off + carry_cap * 2, 16)
        radix_union_bytes = _align_up(pairs_off + carry_cap * 8, 16)
        union_bytes = max(k_union_bytes, radix_union_bytes)

        smem = cutlass.utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((q_tile * num_heads * _INDEX_HEAD_DIM,)),
            byte_alignment=128,
        )
        s_union = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((union_bytes,)),
            byte_alignment=128,
        )
        s_w = smem.allocate_tensor(
            Float32, cute.make_layout((q_tile * num_heads,)), byte_alignment=16
        )
        s_q_rows = smem.allocate_tensor(
            Int32, cute.make_layout((q_tile,)), byte_alignment=16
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
        s_warp_scratch = smem.allocate_tensor(
            Int32, cute.make_layout((_WARPS,)), byte_alignment=16
        )
        s_warp_min = smem.allocate_tensor(
            Float32, cute.make_layout((_WARPS,)), byte_alignment=16
        )
        s_ctrl = smem.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=16)

        s_ks = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(ks_offset), dtype=Float32),
            cute.make_layout((2 * step_tokens,)),
        )
        s_hist0 = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(hist0_off), dtype=Int32),
            cute.make_layout((1025,)),
        )
        s_out = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(out_off), dtype=Uint16),
            cute.make_layout((topk_static,)),
        )
        s_cand_idx0 = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(cand_idx0_off), dtype=Uint16),
            cute.make_layout((carry_cap,)),
        )
        s_cand_idx1 = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(cand_idx1_off), dtype=Uint16),
            cute.make_layout((carry_cap,)),
        )
        s_pairs = cute.make_tensor(
            cute.recast_ptr(s_union.iterator + Int32(pairs_off), dtype=Uint64),
            cute.make_layout((carry_cap,)),
        )

        s_q_base = shared_ptr_to_u32(s_q.iterator)
        s_k_base0 = shared_ptr_to_u32(s_union.iterator)
        s_k_base1 = s_k_base0 + Int32(k_stage_bytes)
        s_ks_base0 = s_k_base0 + Int32(ks_offset)
        s_ks_base1 = s_ks_base0 + Int32(step_tokens * 4)
        s_count_addr = shared_ptr_to_u32(s_count.iterator)
        s_ctrl_addr = shared_ptr_to_u32(s_ctrl.iterator)
        need_trim_addr = s_ctrl_addr + Int32(20)
        h0_addr = shared_ptr_to_u32(s_hist0.iterator)

        max_width_tokens = page_table_width * Int32(_PAGE_SIZE)
        active_bound = max_width_tokens
        if has_active_width != Int32(0):
            aw = Int32(active_width[Int32(0)])
            if aw < Int32(0):
                aw = Int32(0)
            if aw < active_bound:
                active_bound = aw

        cp_page_slot = tx >> Int32(7)
        tx_in_page = tx & Int32(127)
        cp_tok0 = tx_in_page >> Int32(3)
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

        cta_carry_base = Int64(block_id) * Int64(carry_slots * carry_cap)
        total_q_vecs = q_tile * num_heads * 8

        g = block_id // safe_splits
        split_id = block_id - g * safe_splits
        if (
            num_groups <= Int32(0)
            or groups_per_wave <= Int32(0)
            or block_id >= groups_per_wave * safe_splits
        ):
            g = num_groups

        while g < num_groups:
            g_off = Int32(2) + g * Int32(_GROUP_STRIDE)
            req_id = Int32(group_meta[g_off])
            q_count = Int32(group_meta[g_off + Int32(1)])
            req_pt_base = Int64(req_id) * page_table_row_stride

            if tx < Int32(q_tile):
                qg = Int32(-1)
                sl = Int32(0)
                if tx < q_count:
                    qg = Int32(group_meta[g_off + Int32(2) + tx])
                    sl = Int32(seqlens[qg])
                    if sl < Int32(0):
                        sl = Int32(0)
                    if sl > active_bound:
                        sl = active_bound
                s_q_rows[tx] = qg
                s_seqlen[tx] = sl
                s_count[tx] = Int32(0)
                s_cutoff[tx] = Float32(float("-inf"))
            if tx == Int32(0):
                _smem_st(need_trim_addr, Int32(0), Int32(0))
            cute.arch.sync_threads()

            v = tx
            while v < Int32(q_tile * num_heads):
                ql = v // Int32(num_heads)
                h = v - ql * Int32(num_heads)
                qg = Int32(s_q_rows[ql])
                wv = Float32(0.0)
                if qg >= Int32(0):
                    wv = Float32(weights[Int64(qg) * Int64(num_heads) + Int64(h)])
                s_w[v] = wv
                v += Int32(threads)

            v = tx
            while v < Int32(total_q_vecs):
                col = v & Int32(7)
                row_vh = v >> Int32(3)
                ql = row_vh // Int32(num_heads)
                h = row_vh - ql * Int32(num_heads)
                qg = Int32(s_q_rows[ql])
                safe_qg = qg if qg >= Int32(0) else Int32(0)
                dst_addr = (
                    s_q_base
                    + h * Int32(16 * _INDEX_HEAD_DIM)
                    + _permuted_offset_128b(ql, col, Int32(8)) * Int32(16)
                )
                src_off = Int64(safe_qg) * Int64(num_heads * _INDEX_HEAD_DIM) + Int64(
                    h * _INDEX_HEAD_DIM + col * 16
                )
                cp_async4_shared_global_pred(
                    dst_addr,
                    get_ptr_as_int64(q_bytes, src_off),
                    Int32(1) if qg >= Int32(0) else Int32(0),
                )
                v += Int32(threads)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if warp == Int32(0):
                ml = Int32(s_seqlen[lane]) if lane < Int32(q_tile) else Int32(0)
                for delta in cutlass.range_constexpr(4):
                    oml = cute.arch.shuffle_sync_bfly(ml, offset=1 << delta)
                    if oml > ml:
                        ml = oml
                if lane == Int32(0):
                    s_ctrl[Int32(14)] = ml
            cute.arch.sync_threads()

            tile_max_len = Int32(s_ctrl[Int32(14)])
            total_pages = (tile_max_len + Int32(_PAGE_SIZE - 1)) // Int32(_PAGE_SIZE)
            pages_per_split = (total_pages + num_splits - Int32(1)) // num_splits
            p_begin = split_id * pages_per_split
            p_end = p_begin + pages_per_split
            if p_end > total_pages:
                p_end = total_pages
            my_pages = p_end - p_begin
            if my_pages < Int32(0):
                my_pages = Int32(0)
            num_steps = (my_pages + Int32(3)) // Int32(4)

            if num_steps > Int32(0):
                q_sl_lo = Int32(s_seqlen[q_lo_local])
                q_sl_hi = Int32(s_seqlen[q_hi_local])
                q_cut_lo = Float32(float("-inf"))
                q_cut_hi = Float32(float("-inf"))

                if cutlass.const_expr(num_heads <= 4):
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

                # Stream K-index pages and scales evict-first so long-context
                # indexer scans do not displace resident weights from L2.
                k_l2_policy = create_l2_evict_first_policy()
                _issue_4page_step_range(
                    Int32(0),
                    p_end - Int32(1),
                    p_begin,
                    cp_page_slot,
                    tx_in_page,
                    page_table,
                    req_pt_base,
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
                    k_l2_policy,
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
                        _issue_4page_step_range(
                            nxt_stage,
                            p_end - Int32(1) - Int32(4) * (step + Int32(1)),
                            p_begin,
                            cp_page_slot,
                            tx_in_page,
                            page_table,
                            req_pt_base,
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
                            k_l2_policy,
                        )
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    my_valid = Int32(
                        s_ctrl[Int32(6) + cur_stage * Int32(4) + my_page_slot]
                    )
                    if my_valid != Int32(0):
                        cur_k_base = s_k_base0 if cur_stage == Int32(0) else s_k_base1
                        cur_p_my = p_end - Int32(1) - Int32(4) * step - my_page_slot
                        ks_stage_base = (
                            cur_stage * Int32(step_tokens)
                            + k_tok_off_base
                            + Int32(2) * tid
                        )
                        k_global_base = (
                            cur_p_my * Int32(_PAGE_SIZE)
                            + k_tok_base_in_page
                            + Int32(2) * tid
                        )

                        sum_lo0 = Float32(0.0)
                        sum_lo1 = Float32(0.0)
                        sum_lo2 = Float32(0.0)
                        sum_lo3 = Float32(0.0)
                        sum_hi0 = Float32(0.0)
                        sum_hi1 = Float32(0.0)
                        sum_hi2 = Float32(0.0)
                        sum_hi3 = Float32(0.0)

                        for h in cutlass.range_constexpr(num_heads):
                            a00 = Float32(0.0)
                            a01 = Float32(0.0)
                            a02 = Float32(0.0)
                            a03 = Float32(0.0)
                            a10 = Float32(0.0)
                            a11 = Float32(0.0)
                            a12 = Float32(0.0)
                            a13 = Float32(0.0)
                            q_head_base = s_q_base + Int32(h * 16 * _INDEX_HEAD_DIM)
                            for k_step in cutlass.range_constexpr(4):
                                qa0, qa1, qa2, qa3 = ldmatrix_m8n8x4_b16(
                                    _smem_addr_from_b128_offset(
                                        q_head_base,
                                        _permuted_offset_128b(
                                            q_row_ldm,
                                            Int32(2 * k_step) + q_half_ldm,
                                            Int32(8),
                                        ),
                                    )
                                )
                                b00, b01, b10, b11 = ldmatrix_m8n8x4_b16(
                                    _smem_addr_from_b128_offset(
                                        cur_k_base,
                                        _permuted_offset_128b(
                                            k_row_ldm_base,
                                            Int32(2 * k_step) + k_half_ldm,
                                            Int32(8),
                                        ),
                                    )
                                )
                                a00, a01, a02, a03 = mma_m16n8k32_f32_e4m3(
                                    a00, a01, a02, a03, qa0, qa1, qa2, qa3, b00, b01
                                )
                                a10, a11, a12, a13 = mma_m16n8k32_f32_e4m3(
                                    a10, a11, a12, a13, qa0, qa1, qa2, qa3, b10, b11
                                )
                            if cutlass.const_expr(num_heads <= 4):
                                wl = w_lo_reg[h]
                                wh = w_hi_reg[h]
                            else:
                                wl = Float32(
                                    s_w[q_lo_local * Int32(num_heads) + Int32(h)]
                                )
                                wh = Float32(
                                    s_w[q_hi_local * Int32(num_heads) + Int32(h)]
                                )
                            sum_lo0 = sum_lo0 + fmax_f32(a00, Float32(0.0)) * wl
                            sum_lo1 = sum_lo1 + fmax_f32(a01, Float32(0.0)) * wl
                            sum_hi0 = sum_hi0 + fmax_f32(a02, Float32(0.0)) * wh
                            sum_hi1 = sum_hi1 + fmax_f32(a03, Float32(0.0)) * wh
                            sum_lo2 = sum_lo2 + fmax_f32(a10, Float32(0.0)) * wl
                            sum_lo3 = sum_lo3 + fmax_f32(a11, Float32(0.0)) * wl
                            sum_hi2 = sum_hi2 + fmax_f32(a12, Float32(0.0)) * wh
                            sum_hi3 = sum_hi3 + fmax_f32(a13, Float32(0.0)) * wh

                        ks0 = Float32(s_ks[ks_stage_base])
                        ks1 = Float32(s_ks[ks_stage_base + Int32(1)])
                        ks2 = Float32(s_ks[ks_stage_base + Int32(8)])
                        ks3 = Float32(s_ks[ks_stage_base + Int32(9)])
                        kg = k_global_base

                        _admit_quad_4(
                            q_lo_local,
                            sum_lo0 * ks0,
                            sum_lo1 * ks1,
                            sum_lo2 * ks2,
                            sum_lo3 * ks3,
                            kg,
                            kg + Int32(1),
                            kg + Int32(8),
                            kg + Int32(9),
                            q_sl_lo,
                            q_cut_lo,
                            group_id,
                            tid,
                            s_count_addr,
                            need_trim_addr,
                            Int32(trim_trigger),
                            carry_pairs,
                            cta_carry_base,
                            carry_cap,
                        )
                        if cutlass.const_expr(carry_slots > 8):
                            if q_count > Int32(8):
                                _admit_quad_4(
                                    q_hi_local,
                                    sum_hi0 * ks0,
                                    sum_hi1 * ks1,
                                    sum_hi2 * ks2,
                                    sum_hi3 * ks3,
                                    kg,
                                    kg + Int32(1),
                                    kg + Int32(8),
                                    kg + Int32(9),
                                    q_sl_hi,
                                    q_cut_hi,
                                    group_id,
                                    tid,
                                    s_count_addr,
                                    need_trim_addr,
                                    Int32(trim_trigger),
                                    carry_pairs,
                                    cta_carry_base,
                                    carry_cap,
                                )
                    cute.arch.sync_threads()

                    if Int32(s_ctrl[Int32(5)]) != Int32(0):
                        if has_next:
                            cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                        ql = Int32(0)
                        while ql < q_count:
                            cnt = Int32(s_count[ql])
                            if cnt > Int32(trim_trigger):
                                q_cbase = cta_carry_base + Int64(ql) * Int64(carry_cap)
                                _radix_select_carry_slots_smem(
                                    carry_pairs,
                                    q_cbase,
                                    cnt,
                                    topk_static,
                                    tx,
                                    warp,
                                    lane,
                                    s_pairs,
                                    s_hist0,
                                    s_warp_scratch,
                                    s_out,
                                    s_cand_idx0,
                                    s_cand_idx1,
                                    h0_addr,
                                    s_ctrl_addr,
                                    threads,
                                )
                                local_min = Float32(float("inf"))
                                i = tx
                                while i < Int32(topk_static):
                                    pair = Uint64(s_pairs[Int32(s_out[i])])
                                    carry_pairs[q_cbase + Int64(i)] = pair
                                    val = _raw_bits_to_f32(
                                        Uint32(pair & Uint64(0xFFFFFFFF))
                                    )
                                    local_min = fmin_f32(local_min, val)
                                    i += Int32(threads)
                                for delta in cutlass.range_constexpr(5):
                                    local_min = fmin_f32(
                                        local_min,
                                        cute.arch.shuffle_sync_bfly(
                                            local_min, offset=1 << delta
                                        ),
                                    )
                                if lane == Int32(0):
                                    s_warp_min[warp] = local_min
                                cute.arch.sync_threads()
                                if warp == Int32(0):
                                    wm = (
                                        Float32(s_warp_min[lane])
                                        if lane < Int32(_WARPS)
                                        else Float32(float("inf"))
                                    )
                                    for delta in cutlass.range_constexpr(4):
                                        wm = fmin_f32(
                                            wm,
                                            cute.arch.shuffle_sync_bfly(
                                                wm, offset=1 << delta
                                            ),
                                        )
                                    if lane == Int32(0):
                                        s_cutoff[ql] = wm
                                        s_count[ql] = Int32(topk_static)
                                cute.arch.sync_threads()
                            ql += Int32(1)
                        if tx == Int32(0):
                            _smem_st(need_trim_addr, Int32(0), Int32(0))
                        cute.arch.sync_threads()
                        q_cut_lo = Float32(s_cutoff[q_lo_local])
                        q_cut_hi = Float32(s_cutoff[q_hi_local])
                        if has_next:
                            nxt_k_base = (
                                s_k_base0 if nxt_stage == Int32(0) else s_k_base1
                            )
                            nxt_ks_base = (
                                s_ks_base0 if nxt_stage == Int32(0) else s_ks_base1
                            )
                            _issue_4page_step_range(
                                nxt_stage,
                                p_end - Int32(1) - Int32(4) * (step + Int32(1)),
                                p_begin,
                                cp_page_slot,
                                tx_in_page,
                                page_table,
                                req_pt_base,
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
                                k_l2_policy,
                            )
                    step += Int32(1)

            # Epilogue: direct write when num_splits == 1; else retain top-k pairs
            # in-place in carry_pairs[cta_carry_base + ql * carry_cap] for the merge
            # kernel. Whenever num_splits > 1, num_groups * num_splits <= grid_dim, so
            # block_id == g * num_splits + split_id is unique and this loop runs once.
            ql = Int32(0)
            while ql < q_count:
                qg = Int32(s_q_rows[ql])
                cnt = Int32(s_count[ql])
                q_cbase = cta_carry_base + Int64(ql) * Int64(carry_cap)
                if num_splits == Int32(1):
                    out_base = Int64(qg) * Int64(topk_static)
                    if cnt > Int32(topk_static):
                        _radix_select_carry_slots_smem(
                            carry_pairs,
                            q_cbase,
                            cnt,
                            topk_static,
                            tx,
                            warp,
                            lane,
                            s_pairs,
                            s_hist0,
                            s_warp_scratch,
                            s_out,
                            s_cand_idx0,
                            s_cand_idx1,
                            h0_addr,
                            s_ctrl_addr,
                            threads,
                        )
                        i = tx
                        while i < Int32(topk_static):
                            pair = Uint64(s_pairs[Int32(s_out[i])])
                            out_indices[out_base + Int64(i)] = Int32(pair >> Uint64(32))
                            out_scores[out_base + Int64(i)] = _raw_bits_to_f32(
                                Uint32(pair & Uint64(0xFFFFFFFF))
                            )
                            i += Int32(threads)
                    else:
                        i = tx
                        while i < Int32(topk_static):
                            if i < cnt:
                                pair = Uint64(carry_pairs[q_cbase + Int64(i)])
                                out_indices[out_base + Int64(i)] = Int32(
                                    pair >> Uint64(32)
                                )
                                out_scores[out_base + Int64(i)] = _raw_bits_to_f32(
                                    Uint32(pair & Uint64(0xFFFFFFFF))
                                )
                            else:
                                out_indices[out_base + Int64(i)] = Int32(-1)
                                out_scores[out_base + Int64(i)] = Float32(float("-inf"))
                            i += Int32(threads)
                else:
                    slot_idx = (Int64(g) * Int64(num_splits) + Int64(split_id)) * Int64(
                        carry_slots
                    ) + Int64(ql)
                    if cnt > Int32(topk_static):
                        _radix_select_carry_slots_smem(
                            carry_pairs,
                            q_cbase,
                            cnt,
                            topk_static,
                            tx,
                            warp,
                            lane,
                            s_pairs,
                            s_hist0,
                            s_warp_scratch,
                            s_out,
                            s_cand_idx0,
                            s_cand_idx1,
                            h0_addr,
                            s_ctrl_addr,
                            threads,
                        )
                        i = tx
                        while i < Int32(topk_static):
                            carry_pairs[q_cbase + Int64(i)] = Uint64(
                                s_pairs[Int32(s_out[i])]
                            )
                            i += Int32(threads)
                        if tx == Int32(0):
                            split_counts[slot_idx] = Int32(topk_static)
                    else:
                        if tx == Int32(0):
                            split_counts[slot_idx] = cnt
                cute.arch.sync_threads()
                ql += Int32(1)

            g += groups_per_wave


class _FP8GroupedMergeKernel:
    """Cross-split top-k radix merge (12+10+10 bit) over per-split carry_pairs."""

    def __init__(
        self,
        topk: int,
        carry_slots: int,
        carry_cap: int,
        smem_cap: int = _MERGE_SMEM_CAP,
    ):
        self.topk = int(topk)
        self.carry_slots = int(carry_slots)
        self.carry_cap = int(carry_cap)
        self.smem_cap = int(smem_cap)
        self.threads = _THREADS

    @cute.jit
    def __call__(
        self,
        group_meta: cute.Tensor,
        carry_pairs: cute.Tensor,
        split_counts: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            group_meta,
            carry_pairs,
            split_counts,
            out_indices,
            out_scores,
            q_rows,
        ).launch(grid=(q_rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        group_meta: cute.Tensor,
        carry_pairs: cute.Tensor,
        split_counts: cute.Tensor,
        out_indices: cute.Tensor,
        out_scores: cute.Tensor,
        q_rows: Int32,
    ):
        tx_u, _, _ = cute.arch.thread_idx()
        bx_u, _, _ = cute.arch.block_idx()
        tx = Int32(tx_u)
        qg = Int32(bx_u)
        warp = tx >> Int32(5)
        lane = tx & Int32(31)
        topk_static = self.topk
        carry_slots = self.carry_slots
        carry_cap = self.carry_cap
        smem_cap = self.smem_cap
        threads = self.threads

        num_splits = Int32(group_meta[Int32(1)])
        rev_base = Int32(2) + q_rows * Int32(_GROUP_STRIDE)
        g = Int32(group_meta[rev_base + qg * Int32(2)])
        ql = Int32(group_meta[rev_base + qg * Int32(2) + Int32(1)])
        out_base = Int64(qg) * Int64(topk_static)

        smem = cutlass.utils.SmemAllocator()
        s_hist0 = smem.allocate_tensor(
            Int32, cute.make_layout((4097,)), byte_alignment=128
        )
        s_cand0 = smem.allocate_tensor(
            Uint64, cute.make_layout((smem_cap,)), byte_alignment=128
        )
        s_cand1 = smem.allocate_tensor(
            Uint64, cute.make_layout((smem_cap,)), byte_alignment=128
        )
        s_warp_scratch = smem.allocate_tensor(
            Int32, cute.make_layout((_WARPS,)), byte_alignment=16
        )
        s_counts = smem.allocate_tensor(
            Int32, cute.make_layout((64,)), byte_alignment=16
        )
        s_offsets = smem.allocate_tensor(
            Int32, cute.make_layout((65,)), byte_alignment=16
        )
        s_ctrl = smem.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=16)

        h0_addr = shared_ptr_to_u32(s_hist0.iterator)
        s_ctrl_addr = shared_ptr_to_u32(s_ctrl.iterator)
        ctr_addr = s_ctrl_addr
        thr_addr = s_ctrl_addr + Int32(4)
        lr_addr = s_ctrl_addr + Int32(8)
        nc_addr = s_ctrl_addr + Int32(12)

        if g < Int32(0):
            i = tx
            while i < Int32(topk_static):
                out_indices[out_base + Int64(i)] = Int32(-1)
                out_scores[out_base + Int64(i)] = Float32(float("-inf"))
                i += Int32(threads)
        elif num_splits > Int32(1):
            if tx < num_splits:
                slot_idx = (Int64(g) * Int64(num_splits) + Int64(tx)) * Int64(
                    carry_slots
                ) + Int64(ql)
                s_counts[tx] = Int32(split_counts[slot_idx])
            cute.arch.sync_threads()
            if tx == Int32(0):
                acc = Int32(0)
                s = Int32(0)
                while s < num_splits:
                    s_offsets[s] = acc
                    acc = acc + Int32(s_counts[s])
                    s += Int32(1)
                s_offsets[num_splits] = acc
                _smem_st(ctr_addr, Int32(0), Int32(0))
                _smem_st(nc_addr, Int32(0), Int32(0))
            cute.arch.sync_threads()

            n_total = Int32(s_offsets[num_splits])
            if n_total <= Int32(topk_static):
                s = Int32(0)
                while s < num_splits:
                    cnt = Int32(s_counts[s])
                    off = Int32(s_offsets[s])
                    slot_idx = (Int64(g) * Int64(num_splits) + Int64(s)) * Int64(
                        carry_slots
                    ) + Int64(ql)
                    sb = slot_idx * Int64(carry_cap)
                    i = tx
                    while i < cnt:
                        pair = Uint64(carry_pairs[sb + Int64(i)])
                        out_indices[out_base + Int64(off + i)] = Int32(
                            pair >> Uint64(32)
                        )
                        out_scores[out_base + Int64(off + i)] = _raw_bits_to_f32(
                            Uint32(pair & Uint64(0xFFFFFFFF))
                        )
                        i += Int32(threads)
                    s += Int32(1)
                i = n_total + tx
                while i < Int32(topk_static):
                    out_indices[out_base + Int64(i)] = Int32(-1)
                    out_scores[out_base + Int64(i)] = Float32(float("-inf"))
                    i += Int32(threads)
            else:
                # Pass 0: 12-bit (4096 bins, bits 20..31) with 2x unrolled loads.
                for k in cutlass.range_constexpr(8):
                    s_hist0[tx + Int32(k * 512)] = Int32(0)
                if tx == Int32(0):
                    s_hist0[Int32(4096)] = Int32(0)
                cute.arch.sync_threads()

                s = Int32(0)
                while s < num_splits:
                    cnt = Int32(s_counts[s])
                    slot_idx = (Int64(g) * Int64(num_splits) + Int64(s)) * Int64(
                        carry_slots
                    ) + Int64(ql)
                    sb = slot_idx * Int64(carry_cap)
                    i = tx
                    while i + Int32(threads) < cnt:
                        pair0 = Uint64(carry_pairs[sb + Int64(i)])
                        pair1 = Uint64(carry_pairs[sb + Int64(i + Int32(threads))])
                        k0 = _convert_to_uint32(
                            _raw_bits_to_f32(Uint32(pair0 & Uint64(0xFFFFFFFF)))
                        )
                        k1 = _convert_to_uint32(
                            _raw_bits_to_f32(Uint32(pair1 & Uint64(0xFFFFFFFF)))
                        )
                        _smem_red_add(h0_addr, Int32(k0 >> Uint32(20)), Int32(1))
                        _smem_red_add(h0_addr, Int32(k1 >> Uint32(20)), Int32(1))
                        i += Int32(threads * 2)
                    if i < cnt:
                        pair0 = Uint64(carry_pairs[sb + Int64(i)])
                        k0 = _convert_to_uint32(
                            _raw_bits_to_f32(Uint32(pair0 & Uint64(0xFFFFFFFF)))
                        )
                        _smem_red_add(h0_addr, Int32(k0 >> Uint32(20)), Int32(1))
                    s += Int32(1)
                cute.arch.sync_threads()

                _suffix_sum_4096(s_hist0, s_warp_scratch, tx, warp, lane)
                b_base = tx * Int32(8)
                for k in cutlass.range_constexpr(8):
                    bk = b_base + Int32(k)
                    if Int32(s_hist0[bk]) >= Int32(topk_static) and Int32(
                        s_hist0[bk + Int32(1)]
                    ) < Int32(topk_static):
                        _smem_st(thr_addr, Int32(0), bk)
                        _smem_st(
                            lr_addr,
                            Int32(0),
                            Int32(topk_static) - Int32(s_hist0[bk + Int32(1)]),
                        )
                cute.arch.sync_threads()

                p0 = _smem_ld(thr_addr, Int32(0))
                rem = _smem_ld(lr_addr, Int32(0))
                bucket_cnt = Int32(s_hist0[p0]) - Int32(s_hist0[p0 + Int32(1)])
                b0 = tx * Int32(2)
                b1 = b0 + Int32(1)

                if bucket_cnt <= Int32(smem_cap):
                    # Fast path (2 global scans): emit d0 > p0 and compact d0 == p0 to SMEM.
                    s = Int32(0)
                    while s < num_splits:
                        cnt = Int32(s_counts[s])
                        slot_idx = (Int64(g) * Int64(num_splits) + Int64(s)) * Int64(
                            carry_slots
                        ) + Int64(ql)
                        sb = slot_idx * Int64(carry_cap)
                        i = tx
                        while i + Int32(threads) < cnt:
                            pair0 = Uint64(carry_pairs[sb + Int64(i)])
                            pair1 = Uint64(carry_pairs[sb + Int64(i + Int32(threads))])
                            v0 = _raw_bits_to_f32(Uint32(pair0 & Uint64(0xFFFFFFFF)))
                            v1 = _raw_bits_to_f32(Uint32(pair1 & Uint64(0xFFFFFFFF)))
                            d0 = Int32(_convert_to_uint32(v0) >> Uint32(20))
                            d1 = Int32(_convert_to_uint32(v1) >> Uint32(20))
                            if d0 > p0:
                                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                if pos < Int32(topk_static):
                                    out_indices[out_base + Int64(pos)] = Int32(
                                        pair0 >> Uint64(32)
                                    )
                                    out_scores[out_base + Int64(pos)] = v0
                            elif d0 == p0:
                                cpos = _smem_xadd(nc_addr, Int32(0), Int32(1))
                                if cpos < Int32(smem_cap):
                                    s_cand0[cpos] = pair0
                            if d1 > p0:
                                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                if pos < Int32(topk_static):
                                    out_indices[out_base + Int64(pos)] = Int32(
                                        pair1 >> Uint64(32)
                                    )
                                    out_scores[out_base + Int64(pos)] = v1
                            elif d1 == p0:
                                cpos = _smem_xadd(nc_addr, Int32(0), Int32(1))
                                if cpos < Int32(smem_cap):
                                    s_cand0[cpos] = pair1
                            i += Int32(threads * 2)
                        if i < cnt:
                            pair0 = Uint64(carry_pairs[sb + Int64(i)])
                            v0 = _raw_bits_to_f32(Uint32(pair0 & Uint64(0xFFFFFFFF)))
                            d0 = Int32(_convert_to_uint32(v0) >> Uint32(20))
                            if d0 > p0:
                                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                if pos < Int32(topk_static):
                                    out_indices[out_base + Int64(pos)] = Int32(
                                        pair0 >> Uint64(32)
                                    )
                                    out_scores[out_base + Int64(pos)] = v0
                            elif d0 == p0:
                                cpos = _smem_xadd(nc_addr, Int32(0), Int32(1))
                                if cpos < Int32(smem_cap):
                                    s_cand0[cpos] = pair0
                        s += Int32(1)
                    cute.arch.sync_threads()

                    nc = _smem_ld(nc_addr, Int32(0))
                    if nc > Int32(smem_cap):
                        nc = Int32(smem_cap)
                    cute.arch.sync_threads()

                    # Two 10-bit SMEM passes: bits 10..19 then bits 0..9.
                    for rpass in cutlass.range_constexpr(2):
                        shift = 10 if rpass == 0 else 0
                        src_c = s_cand0 if rpass == 0 else s_cand1
                        s_hist0[tx] = Int32(0)
                        s_hist0[tx + Int32(512)] = Int32(0)
                        if tx == Int32(0):
                            s_hist0[Int32(1024)] = Int32(0)
                            _smem_st(nc_addr, Int32(0), Int32(0))
                        cute.arch.sync_threads()

                        i = tx
                        while i < nc:
                            pair = Uint64(src_c[i])
                            key = _convert_to_uint32(
                                _raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF)))
                            )
                            _smem_red_add(
                                h0_addr,
                                Int32((key >> Uint32(shift)) & Uint32(1023)),
                                Int32(1),
                            )
                            i += Int32(threads)
                        cute.arch.sync_threads()

                        _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
                        if (
                            Int32(s_hist0[b0]) >= rem
                            and Int32(s_hist0[b0 + Int32(1)]) < rem
                        ):
                            _smem_st(thr_addr, Int32(0), b0)
                            _smem_st(
                                lr_addr, Int32(0), rem - Int32(s_hist0[b0 + Int32(1)])
                            )
                        if (
                            Int32(s_hist0[b1]) >= rem
                            and Int32(s_hist0[b1 + Int32(1)]) < rem
                        ):
                            _smem_st(thr_addr, Int32(0), b1)
                            _smem_st(
                                lr_addr, Int32(0), rem - Int32(s_hist0[b1 + Int32(1)])
                            )
                        cute.arch.sync_threads()

                        piv = _smem_ld(thr_addr, Int32(0))
                        next_rem = _smem_ld(lr_addr, Int32(0))
                        cute.arch.sync_threads()

                        i = tx
                        while i < nc:
                            pair = Uint64(src_c[i])
                            val = _raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF)))
                            d = Int32(
                                (_convert_to_uint32(val) >> Uint32(shift))
                                & Uint32(1023)
                            )
                            if d > piv:
                                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                if pos < Int32(topk_static):
                                    out_indices[out_base + Int64(pos)] = Int32(
                                        pair >> Uint64(32)
                                    )
                                    out_scores[out_base + Int64(pos)] = val
                            elif d == piv:
                                if cutlass.const_expr(rpass == 1):
                                    old_r = _smem_xadd(lr_addr, Int32(0), Int32(-1))
                                    if old_r > Int32(0):
                                        pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                        if pos < Int32(topk_static):
                                            out_indices[out_base + Int64(pos)] = Int32(
                                                pair >> Uint64(32)
                                            )
                                            out_scores[out_base + Int64(pos)] = val
                                else:
                                    cpos = _smem_xadd(nc_addr, Int32(0), Int32(1))
                                    if cpos < Int32(smem_cap):
                                        s_cand1[cpos] = pair
                            i += Int32(threads)
                        cute.arch.sync_threads()
                        nc = _smem_ld(nc_addr, Int32(0))
                        if nc > Int32(smem_cap):
                            nc = Int32(smem_cap)
                        rem = next_rem
                        cute.arch.sync_threads()
                else:
                    # Overflow path: pass-1 global histogram (bits 10..19, 1024 bins).
                    s_hist0[tx] = Int32(0)
                    s_hist0[tx + Int32(512)] = Int32(0)
                    if tx == Int32(0):
                        s_hist0[Int32(1024)] = Int32(0)
                    cute.arch.sync_threads()

                    s = Int32(0)
                    while s < num_splits:
                        cnt = Int32(s_counts[s])
                        slot_idx = (Int64(g) * Int64(num_splits) + Int64(s)) * Int64(
                            carry_slots
                        ) + Int64(ql)
                        sb = slot_idx * Int64(carry_cap)
                        i = tx
                        while i < cnt:
                            pair = Uint64(carry_pairs[sb + Int64(i)])
                            key = _convert_to_uint32(
                                _raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF)))
                            )
                            if Int32(key >> Uint32(20)) == p0:
                                _smem_red_add(
                                    h0_addr,
                                    Int32((key >> Uint32(10)) & Uint32(1023)),
                                    Int32(1),
                                )
                            i += Int32(threads)
                        s += Int32(1)
                    cute.arch.sync_threads()

                    _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
                    if (
                        Int32(s_hist0[b0]) >= rem
                        and Int32(s_hist0[b0 + Int32(1)]) < rem
                    ):
                        _smem_st(thr_addr, Int32(0), b0)
                        _smem_st(lr_addr, Int32(0), rem - Int32(s_hist0[b0 + Int32(1)]))
                    if (
                        Int32(s_hist0[b1]) >= rem
                        and Int32(s_hist0[b1 + Int32(1)]) < rem
                    ):
                        _smem_st(thr_addr, Int32(0), b1)
                        _smem_st(lr_addr, Int32(0), rem - Int32(s_hist0[b1 + Int32(1)]))
                    cute.arch.sync_threads()

                    p1 = _smem_ld(thr_addr, Int32(0))
                    rem = _smem_ld(lr_addr, Int32(0))
                    bucket_cnt1 = Int32(s_hist0[p1]) - Int32(s_hist0[p1 + Int32(1)])
                    p01 = (Uint32(p0) << Uint32(10)) | Uint32(p1)
                    cute.arch.sync_threads()

                    if bucket_cnt1 <= Int32(smem_cap):
                        # 3 global scans total: emit top22 > p01, compact top22 == p01, 1 SMEM pass.
                        s = Int32(0)
                        while s < num_splits:
                            cnt = Int32(s_counts[s])
                            slot_idx = (
                                Int64(g) * Int64(num_splits) + Int64(s)
                            ) * Int64(carry_slots) + Int64(ql)
                            sb = slot_idx * Int64(carry_cap)
                            i = tx
                            while i < cnt:
                                pair = Uint64(carry_pairs[sb + Int64(i)])
                                val = _raw_bits_to_f32(
                                    Uint32(pair & Uint64(0xFFFFFFFF))
                                )
                                top22 = _convert_to_uint32(val) >> Uint32(10)
                                if top22 > p01:
                                    pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                    if pos < Int32(topk_static):
                                        out_indices[out_base + Int64(pos)] = Int32(
                                            pair >> Uint64(32)
                                        )
                                        out_scores[out_base + Int64(pos)] = val
                                elif top22 == p01:
                                    cpos = _smem_xadd(nc_addr, Int32(0), Int32(1))
                                    if cpos < Int32(smem_cap):
                                        s_cand0[cpos] = pair
                                i += Int32(threads)
                            s += Int32(1)
                        cute.arch.sync_threads()

                        nc = _smem_ld(nc_addr, Int32(0))
                        if nc > Int32(smem_cap):
                            nc = Int32(smem_cap)
                        s_hist0[tx] = Int32(0)
                        s_hist0[tx + Int32(512)] = Int32(0)
                        if tx == Int32(0):
                            s_hist0[Int32(1024)] = Int32(0)
                        cute.arch.sync_threads()

                        i = tx
                        while i < nc:
                            pair = Uint64(s_cand0[i])
                            key = _convert_to_uint32(
                                _raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF)))
                            )
                            _smem_red_add(h0_addr, Int32(key & Uint32(1023)), Int32(1))
                            i += Int32(threads)
                        cute.arch.sync_threads()

                        _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
                        if (
                            Int32(s_hist0[b0]) >= rem
                            and Int32(s_hist0[b0 + Int32(1)]) < rem
                        ):
                            _smem_st(thr_addr, Int32(0), b0)
                            _smem_st(
                                lr_addr, Int32(0), rem - Int32(s_hist0[b0 + Int32(1)])
                            )
                        if (
                            Int32(s_hist0[b1]) >= rem
                            and Int32(s_hist0[b1 + Int32(1)]) < rem
                        ):
                            _smem_st(thr_addr, Int32(0), b1)
                            _smem_st(
                                lr_addr, Int32(0), rem - Int32(s_hist0[b1 + Int32(1)])
                            )
                        cute.arch.sync_threads()

                        p2 = _smem_ld(thr_addr, Int32(0))
                        cute.arch.sync_threads()
                        i = tx
                        while i < nc:
                            pair = Uint64(s_cand0[i])
                            val = _raw_bits_to_f32(Uint32(pair & Uint64(0xFFFFFFFF)))
                            d = Int32(_convert_to_uint32(val) & Uint32(1023))
                            if d > p2:
                                pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                if pos < Int32(topk_static):
                                    out_indices[out_base + Int64(pos)] = Int32(
                                        pair >> Uint64(32)
                                    )
                                    out_scores[out_base + Int64(pos)] = val
                            elif d == p2:
                                old_r = _smem_xadd(lr_addr, Int32(0), Int32(-1))
                                if old_r > Int32(0):
                                    pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                    if pos < Int32(topk_static):
                                        out_indices[out_base + Int64(pos)] = Int32(
                                            pair >> Uint64(32)
                                        )
                                        out_scores[out_base + Int64(pos)] = val
                            i += Int32(threads)
                    else:
                        # 4 global scans total even for massive ties: emit top22 > p01
                        # while histogramming bits 0..9 for top22 == p01, then final emit.
                        s_hist0[tx] = Int32(0)
                        s_hist0[tx + Int32(512)] = Int32(0)
                        if tx == Int32(0):
                            s_hist0[Int32(1024)] = Int32(0)
                        cute.arch.sync_threads()

                        s = Int32(0)
                        while s < num_splits:
                            cnt = Int32(s_counts[s])
                            slot_idx = (
                                Int64(g) * Int64(num_splits) + Int64(s)
                            ) * Int64(carry_slots) + Int64(ql)
                            sb = slot_idx * Int64(carry_cap)
                            i = tx
                            while i < cnt:
                                pair = Uint64(carry_pairs[sb + Int64(i)])
                                val = _raw_bits_to_f32(
                                    Uint32(pair & Uint64(0xFFFFFFFF))
                                )
                                key = _convert_to_uint32(val)
                                top22 = key >> Uint32(10)
                                if top22 > p01:
                                    pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                    if pos < Int32(topk_static):
                                        out_indices[out_base + Int64(pos)] = Int32(
                                            pair >> Uint64(32)
                                        )
                                        out_scores[out_base + Int64(pos)] = val
                                elif top22 == p01:
                                    _smem_red_add(
                                        h0_addr, Int32(key & Uint32(1023)), Int32(1)
                                    )
                                i += Int32(threads)
                            s += Int32(1)
                        cute.arch.sync_threads()

                        _suffix_sum_1024(s_hist0, s_warp_scratch, tx, warp, lane)
                        if (
                            Int32(s_hist0[b0]) >= rem
                            and Int32(s_hist0[b0 + Int32(1)]) < rem
                        ):
                            _smem_st(thr_addr, Int32(0), b0)
                            _smem_st(
                                lr_addr, Int32(0), rem - Int32(s_hist0[b0 + Int32(1)])
                            )
                        if (
                            Int32(s_hist0[b1]) >= rem
                            and Int32(s_hist0[b1 + Int32(1)]) < rem
                        ):
                            _smem_st(thr_addr, Int32(0), b1)
                            _smem_st(
                                lr_addr, Int32(0), rem - Int32(s_hist0[b1 + Int32(1)])
                            )
                        cute.arch.sync_threads()

                        p2 = _smem_ld(thr_addr, Int32(0))
                        cute.arch.sync_threads()

                        s = Int32(0)
                        while s < num_splits:
                            cnt = Int32(s_counts[s])
                            slot_idx = (
                                Int64(g) * Int64(num_splits) + Int64(s)
                            ) * Int64(carry_slots) + Int64(ql)
                            sb = slot_idx * Int64(carry_cap)
                            i = tx
                            while i < cnt:
                                pair = Uint64(carry_pairs[sb + Int64(i)])
                                val = _raw_bits_to_f32(
                                    Uint32(pair & Uint64(0xFFFFFFFF))
                                )
                                key = _convert_to_uint32(val)
                                if (key >> Uint32(10)) == p01:
                                    d = Int32(key & Uint32(1023))
                                    if d > p2:
                                        pos = _smem_xadd(ctr_addr, Int32(0), Int32(1))
                                        if pos < Int32(topk_static):
                                            out_indices[out_base + Int64(pos)] = Int32(
                                                pair >> Uint64(32)
                                            )
                                            out_scores[out_base + Int64(pos)] = val
                                    elif d == p2:
                                        old_r = _smem_xadd(lr_addr, Int32(0), Int32(-1))
                                        if old_r > Int32(0):
                                            pos = _smem_xadd(
                                                ctr_addr, Int32(0), Int32(1)
                                            )
                                            if pos < Int32(topk_static):
                                                out_indices[out_base + Int64(pos)] = (
                                                    Int32(pair >> Uint64(32))
                                                )
                                                out_scores[out_base + Int64(pos)] = val
                                i += Int32(threads)
                            s += Int32(1)


@lru_cache(maxsize=64)
def _build_group_kernel(carry_slots: int) -> _FP8GroupBuildKernel:
    return _FP8GroupBuildKernel(carry_slots=carry_slots)


@lru_cache(maxsize=64)
def _build_score_kernel(
    num_heads: int, topk: int, carry_slots: int, carry_cap: int
) -> _FP8GroupedScoreKernel:
    return _FP8GroupedScoreKernel(
        num_heads=num_heads,
        topk=topk,
        carry_slots=carry_slots,
        carry_cap=carry_cap,
    )


@lru_cache(maxsize=64)
def _build_merge_kernel(
    topk: int, carry_slots: int, carry_cap: int
) -> _FP8GroupedMergeKernel:
    return _FP8GroupedMergeKernel(
        topk=topk, carry_slots=carry_slots, carry_cap=carry_cap
    )


def clear_fp8_grouped_decode_cache() -> None:
    """Clear cached grouped planar-FP8 decode kernel wrapper instances."""
    _build_group_kernel.cache_clear()
    _build_score_kernel.cache_clear()
    _build_merge_kernel.cache_clear()


def _validate_scratch_buffer(
    tensor: torch.Tensor,
    *,
    name: str,
    dtype: torch.dtype,
    min_numel: int,
    device: torch.device,
) -> torch.Tensor:
    if tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.device != device:
        raise ValueError(f"{name} device {tensor.device} does not match {device}")
    if int(tensor.numel()) < int(min_numel):
        raise ValueError(
            f"{name} numel {int(tensor.numel())} is smaller than required {int(min_numel)}"
        )
    return tensor.view(-1)


def run_fp8_grouped_decode(
    *,
    q_bytes: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_ids: torch.Tensor,
    seqlens: torch.Tensor,
    active_width: torch.Tensor | None,
    topk: int,
    out_indices: torch.Tensor,
    out_scores: torch.Tensor | None = None,
    carry_pairs: torch.Tensor | None = None,
    split_counts: torch.Tensor | None = None,
    group_meta: torch.Tensor | None = None,
    num_ctas: int | None = None,
    carry_slots: int | None = None,
    launcher_sink: dict[object, object] | None = None,
    launchers: tuple[object, object, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run grouped multi-query shared-K planar-FP8 decode top-k selection."""
    if q_bytes.ndim != 3:
        raise ValueError(
            f"q_bytes must be 3-D [rows, heads, 128], got {tuple(q_bytes.shape)}"
        )
    q_rows, num_heads, head_dim = map(int, q_bytes.shape)
    if head_dim != _INDEX_HEAD_DIM:
        raise ValueError(f"head_dim must be {_INDEX_HEAD_DIM}, got {head_dim}")
    if num_heads <= 0 or num_heads > _MAX_HEADS:
        raise ValueError(f"num_heads must be in 1..{_MAX_HEADS}, got {num_heads}")
    if not q_bytes.is_contiguous():
        raise ValueError("q_bytes must be contiguous")
    if _tensor_address(q_bytes) % 16 != 0:
        raise ValueError("q_bytes must be 16-byte aligned")
    dev = q_bytes.device
    if dev.type != "cuda":
        raise NotImplementedError("grouped planar-FP8 decode indexer requires CUDA")
    if weights.shape != (q_rows, num_heads) or weights.dtype != torch.float32:
        raise ValueError("weights must be float32 [rows, num_heads]")
    if not weights.is_contiguous() or weights.device != dev:
        raise ValueError("weights must be contiguous on the q_bytes device")
    if request_ids.shape != (q_rows,) or request_ids.dtype != torch.int32:
        raise ValueError("request_ids must be int32 [rows]")
    if not request_ids.is_contiguous() or request_ids.device != dev:
        raise ValueError("request_ids must be contiguous on the q_bytes device")
    if seqlens.shape != (q_rows,) or seqlens.dtype != torch.int32:
        raise ValueError("seqlens must be int32 [rows]")
    if not seqlens.is_contiguous() or seqlens.device != dev:
        raise ValueError("seqlens must be contiguous on the q_bytes device")
    if page_table.ndim != 2 or page_table.dtype != torch.int32:
        raise ValueError("page_table must be 2-D int32 [num_requests, width]")
    if not page_table.is_contiguous() or page_table.device != dev:
        raise ValueError("page_table must be contiguous on the q_bytes device")
    if active_width is not None:
        if (
            active_width.dtype != torch.int32
            or int(active_width.numel()) != 1
            or not active_width.is_contiguous()
            or active_width.device != dev
        ):
            raise ValueError(
                "active_width must be a contiguous single-element int32 CUDA tensor"
            )

    topk = int(topk)
    if topk <= 0 or topk > _TOPK_MAX:
        raise ValueError(f"topk must be in 1..{_TOPK_MAX}, got {topk}")
    if out_indices.shape != (q_rows, topk) or out_indices.dtype != torch.int32:
        raise ValueError("out_indices must be int32 [rows, topk]")
    if not out_indices.is_contiguous() or out_indices.device != dev:
        raise ValueError("out_indices must be contiguous on the q_bytes device")
    if out_scores is None:
        out_scores = torch.empty((q_rows, topk), dtype=torch.float32, device=dev)
    elif (
        out_scores.shape != (q_rows, topk)
        or out_scores.dtype != torch.float32
        or not out_scores.is_contiguous()
        or out_scores.device != dev
    ):
        raise ValueError(
            "out_scores must be contiguous float32 [rows, topk] on the q_bytes device"
        )

    if q_rows == 0:
        return out_indices, out_scores

    # Validate planar-FP8 index_k_cache layout (supports >2 GiB physical storage).
    expected_page_bytes = _PAGE_SIZE * _INDEX_HEAD_DIM + _PAGE_SIZE * 4
    if index_k_cache.ndim == 2 and index_k_cache.dtype == torch.uint8:
        if index_k_cache.device != dev:
            raise ValueError("index_k_cache device must match q_bytes device")
        num_cache_pages = int(index_k_cache.shape[0])
        if int(index_k_cache.shape[1]) < expected_page_bytes:
            raise ValueError(
                f"index_k_cache width {index_k_cache.shape[1]} < {expected_page_bytes}"
            )
        if int(index_k_cache.stride(1)) != 1:
            raise ValueError("index_k_cache inner dimension must be contiguous")
        k_cache_row_stride = int(index_k_cache.stride(0))
        k_1page = index_k_cache[:1, :expected_page_bytes].view(-1)
    else:
        raise ValueError("index_k_cache must be 2-D uint8 [num_pages, page_bytes]")
    if k_cache_row_stride % 16 != 0 or _tensor_address(index_k_cache) % 16 != 0:
        raise ValueError(
            "index_k_cache base pointer and row stride must be 16B-aligned"
        )

    eff_slots = (
        fp8_grouped_decode_carry_slots(q_rows)
        if carry_slots is None
        else int(carry_slots)
    )
    if eff_slots <= 0 or eff_slots > _Q_TILE:
        raise ValueError(f"carry_slots must be in 1..{_Q_TILE}, got {eff_slots}")
    eff_ctas = (
        fp8_grouped_decode_num_ctas(max_q_rows=q_rows, device=dev)
        if num_ctas is None
        else int(num_ctas)
    )
    if eff_ctas <= 0:
        raise ValueError(f"num_ctas must be positive, got {eff_ctas}")
    carry_cap = fp8_grouped_decode_carry_cap(topk)
    min_carry_numel = eff_ctas * eff_slots * carry_cap
    min_counts_numel = eff_ctas * eff_slots
    min_meta_numel = 2 + q_rows * (_GROUP_STRIDE + 2)
    if carry_pairs is None:
        carry_pairs = torch.empty((min_carry_numel,), dtype=torch.uint64, device=dev)
    else:
        carry_pairs = _validate_scratch_buffer(
            carry_pairs,
            name="carry_pairs",
            dtype=torch.uint64,
            min_numel=min_carry_numel,
            device=dev,
        )
    if split_counts is None:
        split_counts = torch.empty((min_counts_numel,), dtype=torch.int32, device=dev)
    else:
        split_counts = _validate_scratch_buffer(
            split_counts,
            name="split_counts",
            dtype=torch.int32,
            min_numel=min_counts_numel,
            device=dev,
        )
    if group_meta is None:
        group_meta = torch.empty((min_meta_numel,), dtype=torch.int32, device=dev)
    else:
        group_meta = _validate_scratch_buffer(
            group_meta,
            name="group_meta",
            dtype=torch.int32,
            min_numel=min_meta_numel,
            device=dev,
        )

    has_aw = 1 if active_width is not None else 0
    aw_tensor = active_width.view(-1) if active_width is not None else seqlens[:1]
    num_requests = int(page_table.shape[0])
    pt_width = int(page_table.shape[1])
    pt_row_stride = int(page_table.stride(0))
    pt_flat = page_table.view(-1)
    q_flat = q_bytes.view(-1)
    w_flat = weights.view(-1)
    out_i_flat = out_indices.view(-1)
    out_s_flat = out_scores.view(-1)
    cu_stream = current_cuda_stream()

    build_args = (
        _to_kernel_tensor(request_ids, Int32, assumed_align=4),
        _to_kernel_tensor(seqlens, Int32, assumed_align=4),
        _to_kernel_tensor(aw_tensor, Int32, assumed_align=4),
        _to_kernel_tensor(group_meta, Int32, assumed_align=4),
        Int32(q_rows),
        Int32(num_requests),
        Int32(eff_ctas),
        Int32(pt_width),
        Int32(has_aw),
        cu_stream,
    )
    score_args = (
        _to_kernel_tensor(q_flat, cutlass.Uint8, assumed_align=16),
        _to_kernel_tensor(w_flat, Float32, assumed_align=4),
        _to_kernel_tensor(k_1page, cutlass.Uint8, assumed_align=16),
        _to_kernel_tensor(pt_flat, Int32, assumed_align=4),
        _to_kernel_tensor(seqlens, Int32, assumed_align=4),
        _to_kernel_tensor(aw_tensor, Int32, assumed_align=4),
        _to_kernel_tensor(group_meta, Int32, assumed_align=4),
        _to_kernel_tensor(carry_pairs, Uint64, assumed_align=8),
        _to_kernel_tensor(split_counts, Int32, assumed_align=4),
        _to_kernel_tensor(out_i_flat, Int32, assumed_align=4),
        _to_kernel_tensor(out_s_flat, Float32, assumed_align=4),
        Int32(q_rows),
        Int32(pt_width),
        Int64(pt_row_stride),
        Int32(num_cache_pages),
        Int64(k_cache_row_stride),
        Int32(has_aw),
        Int32(eff_ctas),
        cu_stream,
    )
    merge_args = (
        _to_kernel_tensor(group_meta, Int32, assumed_align=4),
        _to_kernel_tensor(carry_pairs, Uint64, assumed_align=8),
        _to_kernel_tensor(split_counts, Int32, assumed_align=4),
        _to_kernel_tensor(out_i_flat, Int32, assumed_align=4),
        _to_kernel_tensor(out_s_flat, Float32, assumed_align=4),
        Int32(q_rows),
        cu_stream,
    )

    if launchers is not None:
        l_build, l_score, l_merge = launchers
        run_compiled(l_build, build_args)
        run_compiled(l_score, score_args)
        run_compiled(l_merge, merge_args)
        return out_indices, out_scores

    k_build = _build_group_kernel(eff_slots)
    k_score = _build_score_kernel(num_heads, topk, eff_slots, carry_cap)
    k_merge = _build_merge_kernel(topk, eff_slots, carry_cap)

    build_spec = KernelCompileSpec.from_key(
        "attention.dsa_indexer.fp8_grouped_build",
        3,
        (eff_slots, _MAX_SPLITS, _BUILD_SMEM_GROUPS),
        labels=("carry_slots", "max_splits", "smem_groups"),
    )
    score_spec = KernelCompileSpec.from_key(
        "attention.dsa_indexer.fp8_grouped_score",
        4,
        (
            num_heads,
            topk,
            eff_slots,
            carry_cap,
            tensor_compile_fact("q", q_flat, dynamic_dims=(0,)),
            tensor_compile_fact("w", w_flat, dynamic_dims=(0,)),
            tensor_compile_fact("k", k_1page, dynamic_dims=(0,)),
        ),
        labels=("num_heads", "topk", "carry_slots", "carry_cap", "q", "w", "k"),
    )
    merge_spec = KernelCompileSpec.from_key(
        "attention.dsa_indexer.fp8_grouped_merge",
        3,
        (topk, eff_slots, carry_cap, _MERGE_SMEM_CAP),
        labels=("topk", "carry_slots", "carry_cap", "smem_cap"),
    )

    l_build = b12x_launch(
        k_build,
        compile_args=build_args,
        runtime_args=build_args,
        compile_spec=build_spec,
    )
    l_score = b12x_launch(
        k_score,
        compile_args=score_args,
        runtime_args=score_args,
        compile_spec=score_spec,
    )
    l_merge = b12x_launch(
        k_merge,
        compile_args=merge_args,
        runtime_args=merge_args,
        compile_spec=merge_spec,
    )
    if launcher_sink is not None:
        launcher_sink["fp8_grouped_build"] = l_build
        launcher_sink["fp8_grouped_score"] = l_score
        launcher_sink["fp8_grouped_merge"] = l_merge

    return out_indices, out_scores


__all__ = [
    "clear_fp8_grouped_decode_cache",
    "fp8_grouped_decode_carry_cap",
    "fp8_grouped_decode_carry_slots",
    "fp8_grouped_decode_num_ctas",
    "fp8_grouped_decode_scratch_shapes",
    "run_fp8_grouped_decode",
    "supports_fp8_grouped_decode",
    "validate_fp8_grouped_decode_eligibility",
]
