# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared SM120 PTX 9.2 NVFP4 register unpack, MMA, and async staging helpers."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global,
    cp_async_u32_shared_global_l2hint,
    cp_async_u64_shared_global,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_shared_u8_offset,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n16k16_f32
from b12x._lib.intrinsics.packed import bfloat2_mul
from b12x.attention.paged.forward_paged import _mask_pv_bf16_pair_windowed

LOG2_E = 1.4426950408889634
NVFP4_KV_FORMATS = ("nvfp4_4o6k", "nvfp4_4o6kv")


@cute.jit
def value_tile(block_y: Int32, vo_tiles: cutlass.Constexpr, width: cutlass.Constexpr):
    """Recover the original head group before indexing any per-head operands."""
    if const_expr(vo_tiles == 1):
        return block_y, Int32(0)
    return block_y // Int32(vo_tiles), (block_y % Int32(vo_tiles)) * Int32(width)


@cute.jit
def offset_v(data: cute.Tensor, scales: cute.Tensor, column: Int32):
    """Select a value tile without changing the page, token or head strides."""
    return (
        cute.domain_offset((0, 0, 0, column // Int32(2)), data),
        cute.domain_offset((0, 0, 0, column // Int32(16)), scales),
    )


def is_nvfp4_kv_format(kv_format: str) -> bool:
    """Return True when ``kv_format`` uses the 4-tensor block-16 NVFP4 cache layout."""
    return kv_format in NVFP4_KV_FORMATS


def kv_stage_sizes(
    stage_rows: int, head_dim_qk: int, head_dim_vo: int
) -> tuple[int, int, int, int, int]:
    """Return ``(k_data, k_scale, v_data, v_scale, total)`` bytes per KV stage."""
    kd = stage_rows * (head_dim_qk // 2)
    ks = stage_rows * (head_dim_qk // 16)
    vd = stage_rows * (head_dim_vo // 2)
    vs = stage_rows * (head_dim_vo // 16)
    return kd, ks, vd, vs, kd + ks + vd + vs


@dsl_user_op
def _ld_shared_u32(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """Load one 4-byte aligned ``u32`` from shared memory.

    Ordered against barriers and pipelined ring-buffer reuse so LLVM cannot
    hoist or CSE loads across stages.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cvt_e2m1x2_to_bf16x2_sm120(
    packed_u8_in_u32: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Convert low 8 bits (two E2M1 nibbles) to packed bf16x2 via PTX 9.2 SM120a."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(packed_u8_in_u32).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b8 q;
                cvt.u8.u32 q, $1;
                cvt.rn.bf16x2.e2m1x2 $0, q;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _extract_e4m3_broadcast(
    sf_word: Uint32, byte_idx: int, dst_fmt: str = "bf16x2", *, loc=None, ip=None
) -> Uint32:
    """Extract byte ``byte_idx`` (0..3) from ``sf_word`` and broadcast to ``dst_fmt``."""
    sel = int(byte_idx) | (int(byte_idx) << 4)
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(sf_word).ir_value(loc=loc, ip=ip)],
            f"""
            {{
                .reg .b32 pair;
                .reg .b16 sf;
                prmt.b32 pair, $1, $1, 0x00{sel:02x};
                cvt.u16.u32 sf, pair;
                cvt.rn.{dst_fmt}.e4m3x2 $0, sf;
            }}
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _combine_e4m3_pair(
    w0: Uint32, w1: Uint32, byte_idx: int, dst_fmt: str = "bf16x2", *, loc=None, ip=None
) -> Uint32:
    """Pick byte ``byte_idx`` from ``w0`` (low) and ``w1`` (high) and convert to ``dst_fmt``."""
    b = int(byte_idx)
    sel = b | ((b + 4) << 4)
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(w0).ir_value(loc=loc, ip=ip), Uint32(w1).ir_value(loc=loc, ip=ip)],
            f"""
            {{
                .reg .b32 pair;
                .reg .b16 sf;
                prmt.b32 pair, $1, $2, 0x00{sel:02x};
                cvt.u16.u32 sf, pair;
                cvt.rn.{dst_fmt}.e4m3x2 $0, sf;
            }}
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pv_dequant_pair_sm120(
    raw_k0: Uint32,
    raw_k1: Uint32,
    nib_shift: Uint32,
    fac_bf2: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Extract two E2M1 nibbles (one from raw_k0, one from raw_k1), decode to bf16x2, multiply by fac_bf2."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(raw_k0).ir_value(loc=loc, ip=ip),
                Uint32(raw_k1).ir_value(loc=loc, ip=ip),
                Uint32(nib_shift).ir_value(loc=loc, ip=ip),
                Uint32(fac_bf2).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 n0, n1, packed, val;
                .reg .b8 q;
                shr.u32 n0, $1, $3;
                shr.u32 n1, $2, $3;
                and.b32 n0, n0, 0xf;
                shl.b32 n1, n1, 4;
                or.b32 packed, n0, n1;
                cvt.u8.u32 q, packed;
                cvt.rn.bf16x2.e2m1x2 val, q;
                mul.bf16x2 $0, val, $4;
            }
            """,
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_u64_shared_global_l2hint(
    smem_addr: Int32,
    gmem_addr: Int64,
    cache_policy: Uint64,
    *,
    loc=None,
    ip=None,
):
    """8-byte ``cp.async.ca.shared.global.L2::cache_hint`` copy."""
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
        "{ .reg .u32 sm; and.b32 sm, $0, 0x000fffff; cp.async.ca.shared.global.L2::cache_hint [sm], [$1], 8, $2; }",
        "r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _cp_async_2d(
    lane: Int32,
    gmem_base: Int64,
    tok_stride: Int64,
    smem_base: Int32,
    token_offset: Int32,
    stage_rows: cutlass.Constexpr,
    row_bytes: cutlass.Constexpr,
    vec_bytes: cutlass.Constexpr,
    use_evict_first: cutlass.Constexpr = False,
    cache_policy: Uint64 = Uint64(0),
):
    """Issue coalesced 2D ``cp.async`` copies of ``[stage_rows, row_bytes]``."""
    vecs_per_row: cutlass.Constexpr = row_bytes // vec_bytes
    total_vecs: cutlass.Constexpr = stage_rows * vecs_per_row
    for it in cutlass.range_constexpr((total_vecs + 31) // 32):
        idx = lane + Int32(it * 32)
        if idx < Int32(total_vecs):
            r = idx // Int32(vecs_per_row)
            c = idx - r * Int32(vecs_per_row)
            src = (
                gmem_base + Int64(token_offset + r) * tok_stride + Int64(c * vec_bytes)
            )
            dst = smem_base + r * Int32(row_bytes) + c * Int32(vec_bytes)
            if const_expr(use_evict_first):
                if const_expr(vec_bytes == 16):
                    cp_async4_shared_global_l2hint(dst, src, cache_policy)
                elif const_expr(vec_bytes == 8):
                    _cp_async_u64_shared_global_l2hint(dst, src, cache_policy)
                else:
                    cp_async_u32_shared_global_l2hint(dst, src, cache_policy)
            else:
                if const_expr(vec_bytes == 16):
                    cp_async4_shared_global(dst, src)
                elif const_expr(vec_bytes == 8):
                    cp_async_u64_shared_global(dst, src)
                else:
                    cp_async_u32_shared_global(dst, src)


@cute.jit
def run_kv_producer_loop(
    lane: Int32,
    vo_offset: Int32,
    mKCache: cute.Tensor,
    mKScales: cute.Tensor,
    mVCache: cute.Tensor,
    mVScales: cute.Tensor,
    mPageTable: cute.Tensor,
    request_idx: Int32,
    kv_head_idx: Int32,
    chunk_start: Int32,
    ntiles: Int32,
    num_key_groups: Int32,
    stages_per_group: Int32,
    payload_base_addr: Int32,
    full_mbar: cute.Pointer,
    empty_mbar: cute.Pointer,
    page_size: cutlass.Constexpr,
    stage_rows: cutlass.Constexpr,
    head_dim_qk: cutlass.Constexpr,
    head_dim_vo: cutlass.Constexpr,
    mTailK: cute.Tensor | None = None,
    mTailKScales: cute.Tensor | None = None,
    mTailV: cute.Tensor | None = None,
    mTailVScales: cute.Tensor | None = None,
    tail_start_page=0,
    tail_pages_per_request: cutlass.Constexpr = 0,
    sMsaBlocks: cute.Tensor | None = None,
    msa_block_sparse: cutlass.Constexpr = False,
    use_evict_first_k: cutlass.Constexpr = False,
    use_evict_first_v: cutlass.Constexpr = False,
):
    """Warp-specialized producer loop streaming paged NVFP4 K/V + scales via ``cp.async``."""
    tail_start_page_i32 = Int32(tail_start_page)
    kd_row_b: cutlass.Constexpr = head_dim_qk // 2
    ks_row_b: cutlass.Constexpr = head_dim_qk // 16
    vd_row_b: cutlass.Constexpr = head_dim_vo // 2
    vs_row_b: cutlass.Constexpr = head_dim_vo // 16
    kd_b: cutlass.Constexpr = stage_rows * kd_row_b
    ks_b: cutlass.Constexpr = stage_rows * ks_row_b
    vd_b: cutlass.Constexpr = stage_rows * vd_row_b
    vs_b: cutlass.Constexpr = stage_rows * vs_row_b
    stage_b: cutlass.Constexpr = kd_b + ks_b + vd_b + vs_b

    # Cap scale cp.async width at the binding alignment (4 B for D=192, otherwise 8 B).
    ks_vec: cutlass.Constexpr = 8 if ks_row_b % 8 == 0 else 4
    vs_vec: cutlass.Constexpr = 8 if vs_row_b % 8 == 0 else 4

    k_base = get_ptr_as_int64(mKCache, 0) + Int64(kv_head_idx) * Int64(
        mKCache.stride[2]
    )
    ks_base = get_ptr_as_int64(mKScales, 0) + Int64(kv_head_idx) * Int64(
        mKScales.stride[2]
    )
    if const_expr(head_dim_qk == 512):
        mVCache, mVScales = offset_v(mVCache, mVScales, vo_offset)
        if const_expr(tail_pages_per_request > 0):
            mTailV, mTailVScales = offset_v(mTailV, mTailVScales, vo_offset)
    v_base = get_ptr_as_int64(mVCache, 0) + Int64(kv_head_idx) * Int64(
        mVCache.stride[2]
    )
    vs_base = get_ptr_as_int64(mVScales, 0) + Int64(kv_head_idx) * Int64(
        mVScales.stride[2]
    )
    k_ps, k_ts = Int64(mKCache.stride[0]), Int64(mKCache.stride[1])
    ks_ps, ks_ts = Int64(mKScales.stride[0]), Int64(mKScales.stride[1])
    v_ps, v_ts = Int64(mVCache.stride[0]), Int64(mVCache.stride[1])
    vs_ps, vs_ts = Int64(mVScales.stride[0]), Int64(mVScales.stride[1])

    tk_base, tks_base, tv_base, tvs_base = Int64(0), Int64(0), Int64(0), Int64(0)
    tk_ps, tk_ts = Int64(0), Int64(0)
    tks_ps, tks_ts = Int64(0), Int64(0)
    tv_ps, tv_ts = Int64(0), Int64(0)
    tvs_ps, tvs_ts = Int64(0), Int64(0)
    if const_expr(tail_pages_per_request > 0):
        tk_base = get_ptr_as_int64(mTailK, 0) + Int64(kv_head_idx) * Int64(
            mTailK.stride[2]
        )
        tks_base = get_ptr_as_int64(mTailKScales, 0) + Int64(kv_head_idx) * Int64(
            mTailKScales.stride[2]
        )
        tv_base = get_ptr_as_int64(mTailV, 0) + Int64(kv_head_idx) * Int64(
            mTailV.stride[2]
        )
        tvs_base = get_ptr_as_int64(mTailVScales, 0) + Int64(kv_head_idx) * Int64(
            mTailVScales.stride[2]
        )
        tk_ps, tk_ts = Int64(mTailK.stride[0]), Int64(mTailK.stride[1])
        tks_ps, tks_ts = Int64(mTailKScales.stride[0]), Int64(mTailKScales.stride[1])
        tv_ps, tv_ts = Int64(mTailV.stride[0]), Int64(mTailV.stride[1])
        tvs_ps, tvs_ts = Int64(mTailVScales.stride[0]), Int64(mTailVScales.stride[1])

    pt_width = mPageTable.shape[1]
    pt_base = Int32(0)
    pid_lane = Int32(0)
    if const_expr(not msa_block_sparse):
        pt_base = chunk_start // Int32(page_size)
        pt_idx = pt_base + lane
        if pt_idx < pt_width and (
            Int32(tail_pages_per_request) == Int32(0) or pt_idx < tail_start_page_i32
        ):
            pid_lane = mPageTable[request_idx, pt_idx]

    kv_l2_policy = (
        create_l2_evict_first_policy()
        if const_expr(use_evict_first_k or use_evict_first_v)
        else Uint64(0)
    )

    t = Int32(0)
    while t < ntiles:
        kg_t = t % num_key_groups
        j = t // num_key_groups
        buf = kg_t * stages_per_group + j % stages_per_group
        use = j // stages_per_group
        if use > Int32(0):
            cute.arch.mbarrier_wait(empty_mbar + buf, phase=(use - Int32(1)) & Int32(1))
        token_base = chunk_start + t * Int32(stage_rows)
        page_idx = token_base // Int32(page_size)
        tok_in_page = token_base - page_idx * Int32(page_size)
        if const_expr(msa_block_sparse):
            block_id = sMsaBlocks[page_idx]
            safe_block_id = cutlass.select_(
                (block_id >= Int32(0)) and (block_id < pt_width),
                block_id,
                Int32(0),
            )
            page_id = mPageTable[request_idx, safe_block_id]
        else:
            if page_idx - pt_base >= Int32(32):
                pt_base = pt_base + Int32(32)
                pt_idx = pt_base + lane
                pid_lane = Int32(0)
                if pt_idx < pt_width and (
                    Int32(tail_pages_per_request) == Int32(0)
                    or pt_idx < tail_start_page_i32
                ):
                    pid_lane = mPageTable[request_idx, pt_idx]
            page_id = cute.arch.shuffle_sync(pid_lane, page_idx - pt_base)
        sK_data = payload_base_addr + buf * Int32(stage_b)
        sK_scale = sK_data + Int32(kd_b)
        sV_data = sK_scale + Int32(ks_b)
        sV_scale = sV_data + Int32(vd_b)
        if const_expr(tail_pages_per_request > 0):
            if page_idx >= tail_start_page_i32:
                tail_page = (
                    request_idx * Int32(tail_pages_per_request)
                    + page_idx
                    - tail_start_page_i32
                )
                _cp_async_2d(
                    lane,
                    tk_base + Int64(tail_page) * tk_ps,
                    tk_ts,
                    sK_data,
                    tok_in_page,
                    stage_rows,
                    kd_row_b,
                    16,
                    use_evict_first=use_evict_first_k,
                    cache_policy=kv_l2_policy,
                )
                _cp_async_2d(
                    lane,
                    tks_base + Int64(tail_page) * tks_ps,
                    tks_ts,
                    sK_scale,
                    tok_in_page,
                    stage_rows,
                    ks_row_b,
                    ks_vec,
                    use_evict_first=use_evict_first_k,
                    cache_policy=kv_l2_policy,
                )
                _cp_async_2d(
                    lane,
                    tv_base + Int64(tail_page) * tv_ps,
                    tv_ts,
                    sV_data,
                    tok_in_page,
                    stage_rows,
                    vd_row_b,
                    16,
                    use_evict_first=use_evict_first_v,
                    cache_policy=kv_l2_policy,
                )
                _cp_async_2d(
                    lane,
                    tvs_base + Int64(tail_page) * tvs_ps,
                    tvs_ts,
                    sV_scale,
                    tok_in_page,
                    stage_rows,
                    vs_row_b,
                    vs_vec,
                    use_evict_first=use_evict_first_v,
                    cache_policy=kv_l2_policy,
                )
            else:
                _cp_async_2d(
                    lane,
                    k_base + Int64(page_id) * k_ps,
                    k_ts,
                    sK_data,
                    tok_in_page,
                    stage_rows,
                    kd_row_b,
                    16,
                    use_evict_first=use_evict_first_k,
                    cache_policy=kv_l2_policy,
                )
                _cp_async_2d(
                    lane,
                    ks_base + Int64(page_id) * ks_ps,
                    ks_ts,
                    sK_scale,
                    tok_in_page,
                    stage_rows,
                    ks_row_b,
                    ks_vec,
                    use_evict_first=use_evict_first_k,
                    cache_policy=kv_l2_policy,
                )
                _cp_async_2d(
                    lane,
                    v_base + Int64(page_id) * v_ps,
                    v_ts,
                    sV_data,
                    tok_in_page,
                    stage_rows,
                    vd_row_b,
                    16,
                    use_evict_first=use_evict_first_v,
                    cache_policy=kv_l2_policy,
                )
                _cp_async_2d(
                    lane,
                    vs_base + Int64(page_id) * vs_ps,
                    vs_ts,
                    sV_scale,
                    tok_in_page,
                    stage_rows,
                    vs_row_b,
                    vs_vec,
                    use_evict_first=use_evict_first_v,
                    cache_policy=kv_l2_policy,
                )
        else:
            _cp_async_2d(
                lane,
                k_base + Int64(page_id) * k_ps,
                k_ts,
                sK_data,
                tok_in_page,
                stage_rows,
                kd_row_b,
                16,
                use_evict_first=use_evict_first_k,
                cache_policy=kv_l2_policy,
            )
            _cp_async_2d(
                lane,
                ks_base + Int64(page_id) * ks_ps,
                ks_ts,
                sK_scale,
                tok_in_page,
                stage_rows,
                ks_row_b,
                ks_vec,
                use_evict_first=use_evict_first_k,
                cache_policy=kv_l2_policy,
            )
            _cp_async_2d(
                lane,
                v_base + Int64(page_id) * v_ps,
                v_ts,
                sV_data,
                tok_in_page,
                stage_rows,
                vd_row_b,
                16,
                use_evict_first=use_evict_first_v,
                cache_policy=kv_l2_policy,
            )
            _cp_async_2d(
                lane,
                vs_base + Int64(page_id) * vs_ps,
                vs_ts,
                sV_scale,
                tok_in_page,
                stage_rows,
                vs_row_b,
                vs_vec,
                use_evict_first=use_evict_first_v,
                cache_policy=kv_l2_policy,
            )
        cute.arch.cp_async_mbarrier_arrive_noinc(full_mbar + buf)
        t += Int32(1)


@cute.jit
def qk_nvfp4_into_sfrag(
    frag_S: cute.Tensor,
    q_regs: cute.Tensor,
    sK_data_addr: Int32,
    sK_scale_addr: Int32,
    lane: Int32,
    key_base: Int32,
    mma_kv: cutlass.Constexpr = 0,
    num_mma_q: cutlass.Constexpr = 1,
    head_dim_qk: cutlass.Constexpr = 128,
):
    """S[num_mma_q*16, 16] += Q @ K_nvfp4->bf16^T using SM120 BF16 m16n16k16 MMA."""
    scale_row_bytes: cutlass.Constexpr = head_dim_qk // 16
    data_row_bytes: cutlass.Constexpr = head_dim_qk // 2
    num_scale_words: cutlass.Constexpr = scale_row_bytes // 4

    g = lane // Int32(4)
    t = lane % Int32(4)
    k_lo = key_base + g
    k_hi = k_lo + Int32(8)
    scale_base_lo = sK_scale_addr + k_lo * Int32(scale_row_bytes)
    scale_base_hi = sK_scale_addr + k_hi * Int32(scale_row_bytes)
    data_base_lo = sK_data_addr + k_lo * Int32(data_row_bytes) + t
    data_base_hi = sK_data_addr + k_hi * Int32(data_row_bytes) + t

    for sw in cutlass.range_constexpr(num_scale_words):
        sf_lo = _ld_shared_u32(scale_base_lo + Int32(sw * 4))
        sf_hi = _ld_shared_u32(scale_base_hi + Int32(sw * 4))
        for b_idx in cutlass.range_constexpr(4):
            s_idx: cutlass.Constexpr = sw * 4 + b_idx
            off0: cutlass.Constexpr = s_idx * 8
            off4: cutlass.Constexpr = off0 + 4
            sf_lo_bf2 = _extract_e4m3_broadcast(sf_lo, b_idx, "bf16x2")
            sf_hi_bf2 = _extract_e4m3_broadcast(sf_hi, b_idx, "bf16x2")
            b0 = bfloat2_mul(
                _cvt_e2m1x2_to_bf16x2_sm120(ld_shared_u8_offset(data_base_lo, off0)),
                sf_lo_bf2,
            )
            b1 = bfloat2_mul(
                _cvt_e2m1x2_to_bf16x2_sm120(ld_shared_u8_offset(data_base_lo, off4)),
                sf_lo_bf2,
            )
            b2 = bfloat2_mul(
                _cvt_e2m1x2_to_bf16x2_sm120(ld_shared_u8_offset(data_base_hi, off0)),
                sf_hi_bf2,
            )
            b3 = bfloat2_mul(
                _cvt_e2m1x2_to_bf16x2_sm120(ld_shared_u8_offset(data_base_hi, off4)),
                sf_hi_bf2,
            )
            for mq in cutlass.range_constexpr(num_mma_q):
                d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
                    frag_S[mq, mma_kv, 0],
                    frag_S[mq, mma_kv, 1],
                    frag_S[mq, mma_kv, 2],
                    frag_S[mq, mma_kv, 3],
                    frag_S[mq, mma_kv, 4],
                    frag_S[mq, mma_kv, 5],
                    frag_S[mq, mma_kv, 6],
                    frag_S[mq, mma_kv, 7],
                    q_regs[s_idx, mq, 0],
                    q_regs[s_idx, mq, 1],
                    q_regs[s_idx, mq, 2],
                    q_regs[s_idx, mq, 3],
                    b0,
                    b1,
                    b2,
                    b3,
                )
                frag_S[mq, mma_kv, 0] = d0
                frag_S[mq, mma_kv, 1] = d1
                frag_S[mq, mma_kv, 2] = d2
                frag_S[mq, mma_kv, 3] = d3
                frag_S[mq, mma_kv, 4] = d4
                frag_S[mq, mma_kv, 5] = d5
                frag_S[mq, mma_kv, 6] = d6
                frag_S[mq, mma_kv, 7] = d7


@cute.jit
def pv_nvfp4_into_ofrag(
    o_frag: cute.Tensor,
    p_frag: cute.Tensor,
    sV_data_addr: Int32,
    sV_scale_addr: Int32,
    lane: Int32,
    key_base: Int32,
    valid_rows: Int32,
    window_lo: Int32,
    mma_kv: cutlass.Constexpr = 0,
    num_mma_q: cutlass.Constexpr = 1,
    skip_mask: cutlass.Constexpr = False,
    head_dim_vo: cutlass.Constexpr = 128,
):
    """O[num_mma_q*16, head_dim_vo] += P @ V_nvfp4->bf16 using SM120 BF16 m16n16k16 MMA."""
    scale_row_bytes: cutlass.Constexpr = head_dim_vo // 16
    data_row_bytes: cutlass.Constexpr = head_dim_vo // 2
    num_scale_words: cutlass.Constexpr = scale_row_bytes // 4

    g = lane // Int32(4)
    t = lane % Int32(4)
    k0 = key_base + Int32(2) * t
    k1, k8, k9 = k0 + Int32(1), k0 + Int32(8), k0 + Int32(9)
    g_byte = g // Int32(2)
    nib_shift = Uint32((g & Int32(1)) * Int32(4))

    s0_base = sV_scale_addr + k0 * Int32(scale_row_bytes)
    s1_base = sV_scale_addr + k1 * Int32(scale_row_bytes)
    s8_base = sV_scale_addr + k8 * Int32(scale_row_bytes)
    s9_base = sV_scale_addr + k9 * Int32(scale_row_bytes)
    d0_base = sV_data_addr + k0 * Int32(data_row_bytes) + g_byte
    d1_base = sV_data_addr + k1 * Int32(data_row_bytes) + g_byte
    d8_base = sV_data_addr + k8 * Int32(data_row_bytes) + g_byte
    d9_base = sV_data_addr + k9 * Int32(data_row_bytes) + g_byte

    for sw in cutlass.range_constexpr(num_scale_words):
        sf0_w = _ld_shared_u32(s0_base + Int32(sw * 4))
        sf1_w = _ld_shared_u32(s1_base + Int32(sw * 4))
        sf8_w = _ld_shared_u32(s8_base + Int32(sw * 4))
        sf9_w = _ld_shared_u32(s9_base + Int32(sw * 4))
        for b_idx in cutlass.range_constexpr(4):
            mma_d: cutlass.Constexpr = sw * 4 + b_idx
            off_lo: cutlass.Constexpr = mma_d * 8
            off_hi: cutlass.Constexpr = off_lo + 4
            fac01 = _combine_e4m3_pair(sf0_w, sf1_w, b_idx, "bf16x2")
            fac89 = _combine_e4m3_pair(sf8_w, sf9_w, b_idx, "bf16x2")

            b0 = _pv_dequant_pair_sm120(
                ld_shared_u8_offset(d0_base, off_lo),
                ld_shared_u8_offset(d1_base, off_lo),
                nib_shift,
                fac01,
            )
            b1 = _pv_dequant_pair_sm120(
                ld_shared_u8_offset(d8_base, off_lo),
                ld_shared_u8_offset(d9_base, off_lo),
                nib_shift,
                fac89,
            )
            b2 = _pv_dequant_pair_sm120(
                ld_shared_u8_offset(d0_base, off_hi),
                ld_shared_u8_offset(d1_base, off_hi),
                nib_shift,
                fac01,
            )
            b3 = _pv_dequant_pair_sm120(
                ld_shared_u8_offset(d8_base, off_hi),
                ld_shared_u8_offset(d9_base, off_hi),
                nib_shift,
                fac89,
            )

            if const_expr(not skip_mask):
                b0 = _mask_pv_bf16_pair_windowed(b0, k0, valid_rows, window_lo)
                b1 = _mask_pv_bf16_pair_windowed(b1, k8, valid_rows, window_lo)
                b2 = _mask_pv_bf16_pair_windowed(b2, k0, valid_rows, window_lo)
                b3 = _mask_pv_bf16_pair_windowed(b3, k8, valid_rows, window_lo)

            for mq in cutlass.range_constexpr(num_mma_q):
                d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
                    o_frag[mq, mma_d, 0],
                    o_frag[mq, mma_d, 1],
                    o_frag[mq, mma_d, 2],
                    o_frag[mq, mma_d, 3],
                    o_frag[mq, mma_d, 4],
                    o_frag[mq, mma_d, 5],
                    o_frag[mq, mma_d, 6],
                    o_frag[mq, mma_d, 7],
                    p_frag[mq, mma_kv, 0],
                    p_frag[mq, mma_kv, 1],
                    p_frag[mq, mma_kv, 2],
                    p_frag[mq, mma_kv, 3],
                    b0,
                    b1,
                    b2,
                    b3,
                )
                o_frag[mq, mma_d, 0] = d0
                o_frag[mq, mma_d, 1] = d1
                o_frag[mq, mma_d, 2] = d2
                o_frag[mq, mma_d, 3] = d3
                o_frag[mq, mma_d, 4] = d4
                o_frag[mq, mma_d, 5] = d5
                o_frag[mq, mma_d, 6] = d6
                o_frag[mq, mma_d, 7] = d7
