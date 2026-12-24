# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 warp-specialized producer-dequant ldmatrix FP8-MMA prefill over paged NVFP4.

Each producer warp loads a 16 x 128 subtile of NVFP4 data and E4M3 scales
directly from global memory via vectorized ``ld.global.nc.v4/u32`` (2 lanes/row for
128 B coalescing and 2x dequant throughput), dequantizes once per stage into
bank-conflict-free XOR-swizzled E4M3 shared memory and signals
independent ``full_k`` / ``full_v`` mbarriers so V transfers overlap QK MMA and
online softmax.

Consumer warps each hold 16 Q rows and execute SM120
``mma.sync.aligned.m16n8k32.f16.e4m3`` for QK and per-tile PV
(with overflow-safe scaling ``q_fp8_max=128/Dqk`` and
``P_FP8_SCALE=4.0`` so worst-case sums stay below FP16 max for all finite E4M3
``|K|, |V| <= 448``, and FP32 cross-tile ``O`` and online softmax), fed directly
by ``ldmatrix.m8n8.x4.b16`` (K) and ``ldmatrix.m16n16.x1.trans.b8`` (V).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Uint64, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4, f16x2_to_f32x2
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    create_l2_evict_first_policy,
    create_l2_evict_normal_policy,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m16n16x1_trans_b8,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    pack_f32x2_to_bfloat2,
)
from b12x.attention.paged.forward_paged import (
    _exit_thread,
    _exp2_approx_ftz_f32,
    _max_nan_f32,
)
from .._shared.nvfp4 import LOG2_E, _extract_e4m3_broadcast, offset_v, value_tile
from .._shared.nvfp4_geometry import PREFILL_HEAD_DIMS, vo_tile_width

WARP_Q_ROWS = 16
REL_RANK = 16
MSA_BLOCK_TOKENS = 128
MSA_TOPK = 16
# Bounded so FP16 MMA accumulators cannot overflow for any finite E4M3 K/V (|K|,|V| <= 448):
#   QK (D=128): 128 * 1.0 * 448 = 57,344 < 65,504
#   QK (D=256): 256 * 0.5 * 448 = 57,344 < 65,504
#   QK (D=512): 512 * 0.25 * 448 = 57,344 < 65,504
#   PV (k=32):   32 * 4.0 * 448 = 57,344 < 65,504
#   PV (k=16):   16 * 4.0 * 448 = 28,672 < 65,504
Q_FP8_MAX = 1.0
Q_FP8_MAX_D256 = 0.5
Q_FP8_MAX_D512 = 0.25
P_FP8_SCALE = 4.0
_SUBTILE_BYTES_16x128 = 16 * 128  # 2048 B per [16, 128] XOR-swizzled E4M3 subtile


def msa_max_union_blocks(q_tokens_per_cta: int) -> int:
    """Return the exact worst-case distinct MSA block count for one prefill CTA."""
    return int(q_tokens_per_cta) * MSA_TOPK


def _make_prefill_e4m3_shared_storage_cls(
    num_stages: int,
    stage_rows: int = 32,
    head_dim_qk: int = 128,
    head_dim_vo: int = 128,
):
    stage_bytes = stage_rows * (head_dim_qk + head_dim_vo)
    payload_bytes = num_stages * stage_bytes

    class SharedStorage:
        pass

    SharedStorage.__annotations__ = {
        "full_k": cute.struct.MemRange[cutlass.Int64, num_stages],
        "full_v": cute.struct.MemRange[cutlass.Int64, num_stages],
        "empty_k": cute.struct.MemRange[cutlass.Int64, num_stages],
        "empty_v": cute.struct.MemRange[cutlass.Int64, num_stages],
        "payload": cute.struct.Align[
            cute.struct.MemRange[cutlass.Uint8, payload_bytes], 16
        ],
    }
    return cute.struct(SharedStorage)


@dsl_user_op
def _mma_m16n8k32_f16_e4m3(
    d0: Uint32,
    d1: Uint32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Full-rate SM120 FP8 E4M3 warp MMA ``m16n8k32`` with packed FP16x2 accumulators."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1, d0, d1)],
        """
        mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
        {$0, $1},
        {$2, $3, $4, $5},
        {$6, $7},
        {$0, $1};
        """,
        "=r,=r,r,r,r,r,r,r,0,1",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    r0 = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    r1 = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(r0), Uint32(r1)


@dsl_user_op
def _nvfp4_u32_to_e4m3x8(packed_u32: Uint32, sf_f16x2: Uint32, *, loc=None, ip=None):
    """Decode 4 NVFP4 bytes (8 nibbles) scaled by ``sf_f16x2`` into 8 packed E4M3 bytes."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed_u32).ir_value(loc=loc, ip=ip),
            Uint32(sf_f16x2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tmp, h0, h1, h2, h3;
            .reg .b8 b0, b1, b2, b3;
            .reg .b16 e0, e1, e2, e3;
            cvt.u8.u32 b0, $2;
            shr.u32 tmp, $2, 8;
            cvt.u8.u32 b1, tmp;
            shr.u32 tmp, $2, 16;
            cvt.u8.u32 b2, tmp;
            shr.u32 tmp, $2, 24;
            cvt.u8.u32 b3, tmp;
            cvt.rn.f16x2.e2m1x2 h0, b0;
            cvt.rn.f16x2.e2m1x2 h1, b1;
            cvt.rn.f16x2.e2m1x2 h2, b2;
            cvt.rn.f16x2.e2m1x2 h3, b3;
            mul.f16x2 h0, h0, $3;
            mul.f16x2 h1, h1, $3;
            mul.f16x2 h2, h2, $3;
            mul.f16x2 h3, h3, $3;
            cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;
            cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;
            cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;
            mov.b32 $0, {e0, e1};
            mov.b32 $1, {e2, e3};
        }
        """,
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    e0 = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    e1 = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(e0), Uint32(e1)


@cute.jit
def _bf16x2_dot_f32(a: Uint32, b: Uint32) -> Float32:
    a0 = u32_as_f32(a << Uint32(16))
    a1 = u32_as_f32(a & Uint32(0xFFFF0000))
    b0 = u32_as_f32(b << Uint32(16))
    b1 = u32_as_f32(b & Uint32(0xFFFF0000))
    return a0 * b0 + a1 * b1


@dsl_user_op
def _selp_l2_policy(
    pred: Boolean, if_true: Uint64, if_false: Uint64, *, loc=None, ip=None
) -> Uint64:
    """Select between two L2 cache-policy descriptors without branching."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(if_true).ir_value(loc=loc, ip=ip),
                Uint64(if_false).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; selp.u64 $0, $2, $3, p; }",
            "=l,r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_l2_hint_v4_u32(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load 128 bits read-only with dynamic L2::cache_hint."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _run_e4m3_dequant_producer_half(
    lane: Int32,
    warp_sub: Int32,  # Row subtile for 32-row stages, column subtile otherwise.
    mCache: cute.Tensor,  # [pages, P, Hkv, D//2] u8
    mScales: cute.Tensor,  # [pages, P, Hkv, D//16] u8
    mPageTable: cute.Tensor,  # [B, W] i32
    request_idx: Int32,
    kv_head_idx: Int32,
    chunk_start: Int32,
    first_key: Int32,
    last_key_exclusive: Int32,
    ntiles: Int32,
    num_stages: cutlass.Constexpr,
    stage_bytes: cutlass.Constexpr,
    plane_offset_bytes: cutlass.Constexpr,
    payload_base_addr: Int32,
    full_mbar,
    empty_mbar,
    page_size: cutlass.Constexpr,
    stage_rows: cutlass.Constexpr,
    head_dim: cutlass.Constexpr,
    mUnionBlocks: cute.Tensor | None = None,
    q_tile_idx: Int32 = Int32(0),
    msa_block_sparse: cutlass.Constexpr = False,
    allow_stream_kv: cutlass.Constexpr = False,
    stream_kv: Boolean = Boolean(False),
):
    """Load 16x128 NVFP4 elements across 1 warp (2 lanes/row = 64 cols/lane), dequant to E4M3 SMEM."""
    mCacheFlat = cute.flatten(mCache)
    mScalesFlat = cute.flatten(mScales)
    d_base_ptr = get_ptr_as_int64(mCacheFlat, Int64(0))
    s_base_ptr = get_ptr_as_int64(mScalesFlat, Int64(0))
    d_s0 = Int64(mCache.stride[0])
    d_s1 = Int64(mCache.stride[1])
    d_h_off = Int64(kv_head_idx) * Int64(mCache.stride[2])
    s_s0 = Int64(mScales.stride[0])
    s_s1 = Int64(mScales.stride[1])
    s_h_off = Int64(kv_head_idx) * Int64(mScales.stride[2])

    local_row = lane >> Int32(1)  # 0..15
    half = lane & Int32(
        1
    )  # 0 -> cols 0..63, 1 -> cols 64..127 within this 128-col subtile
    row_in_stage = (
        local_row
        if const_expr(stage_rows == 16)
        else (warp_sub * Int32(16) + local_row)
    )
    row_swiz = row_in_stage & Int32(7)
    d_col_off = (
        Int64(warp_sub) * Int64(64) + Int64(half) * Int64(32)
        if const_expr(head_dim >= 256)
        else Int64(half) * Int64(32)
    )
    s_col_off = (
        Int64(warp_sub) * Int64(8) + Int64(half) * Int64(4)
        if const_expr(head_dim >= 256)
        else Int64(half) * Int64(4)
    )
    subtile_off = (
        warp_sub * Int32(_SUBTILE_BYTES_16x128)
        if const_expr(head_dim >= 256)
        else Int32(0)
    )
    chunk_base = half * Int32(4)

    pt_width = mPageTable.shape[1]
    kv_policy = Uint64(0)
    if cutlass.const_expr(allow_stream_kv):
        kv_policy = _selp_l2_policy(
            stream_kv,
            create_l2_evict_first_policy(),
            create_l2_evict_normal_policy(),
        )
    t = Int32(0)
    while t < ntiles:
        buf = t % Int32(num_stages)
        use = t // Int32(num_stages)
        if t >= Int32(num_stages):
            cute.arch.mbarrier_wait(empty_mbar + buf, phase=(use - Int32(1)) & Int32(1))

        stage_base = (
            payload_base_addr
            + buf * Int32(stage_bytes)
            + Int32(plane_offset_bytes)
            + subtile_off
        )
        in_bounds = False
        page_idx = Int64(0)
        slot = Int64(0)
        if const_expr(msa_block_sparse):
            block_j = t >> Int32(2)
            sub_stage = t & Int32(3)
            block_id = mUnionBlocks[request_idx, q_tile_idx, kv_head_idx, block_j]
            slot_i32 = sub_stage * Int32(stage_rows) + row_in_stage
            row_abs = block_id * Int32(MSA_BLOCK_TOKENS) + slot_i32
            in_bounds = (
                (block_id >= Int32(0))
                and (block_id < pt_width)
                and (row_abs < last_key_exclusive)
            )
            if in_bounds:
                page_idx = Int64(mPageTable[request_idx, block_id])
                slot = Int64(slot_i32)
        else:
            row_abs = chunk_start + t * Int32(stage_rows) + row_in_stage
            in_bounds = row_abs >= first_key and row_abs < last_key_exclusive
            if in_bounds:
                page_idx = Int64(mPageTable[request_idx, row_abs // Int32(page_size)])
                slot = Int64(row_abs % Int32(page_size))
        if in_bounds:
            d_off = page_idx * d_s0 + slot * d_s1 + d_h_off + d_col_off
            s_off = page_idx * s_s0 + slot * s_s1 + s_h_off + s_col_off
            sf = ld_global_nc_u32(s_base_ptr + s_off)
            if cutlass.const_expr(allow_stream_kv):
                w0, w1, w2, w3 = _ld_global_nc_l2_hint_v4_u32(
                    d_base_ptr + d_off, kv_policy
                )
                w4, w5, w6, w7 = _ld_global_nc_l2_hint_v4_u32(
                    d_base_ptr + d_off + Int64(16), kv_policy
                )
            else:
                w0, w1, w2, w3 = ld_global_nc_v4_u32(d_base_ptr + d_off)
                w4, w5, w6, w7 = ld_global_nc_v4_u32(d_base_ptr + d_off + Int64(16))
            words = (w0, w1, w2, w3, w4, w5, w6, w7)
            for c in cutlass.range_constexpr(4):
                sf_h2 = _extract_e4m3_broadcast(sf, c, "f16x2")
                e0, e1 = _nvfp4_u32_to_e4m3x8(words[2 * c], sf_h2)
                e2, e3 = _nvfp4_u32_to_e4m3x8(words[2 * c + 1], sf_h2)
                st_shared_v4_u32(
                    stage_base
                    + (row_in_stage * Int32(8) + ((chunk_base + Int32(c)) ^ row_swiz))
                    * Int32(16),
                    e0,
                    e1,
                    e2,
                    e3,
                )
        else:
            z = Uint32(0)
            for c in cutlass.range_constexpr(4):
                st_shared_v4_u32(
                    stage_base
                    + (row_in_stage * Int32(8) + ((chunk_base + Int32(c)) ^ row_swiz))
                    * Int32(16),
                    z,
                    z,
                    z,
                    z,
                )
        cute.arch.mbarrier_arrive(full_mbar + buf)
        t += Int32(1)


@cute.jit
def _qk_ldmatrix_fp8mma_f16(
    frag_S: cute.Tensor,
    q_fp8_regs: cute.Tensor,
    q_amax_0: Float32,
    q_amax_1: Float32,
    sm_scale_log2_q: Float32,
    sK_base: Int32,
    lane: Int32,
    sub: cutlass.Constexpr,
    head_dim_qk: cutlass.Constexpr = 128,
):
    """Compute ``frag_S[sub, 0..7] = ((Q_e4m3 @ K_e4m3^T) * sm_scale_log2_q) * q_amax``."""
    d_halves: cutlass.Constexpr = head_dim_qk // 128
    mat = lane // Int32(8)
    k_row = Int32(sub * 16) + (mat & Int32(1)) * Int32(8) + (lane & Int32(7))
    chunk_off = mat >> Int32(1)
    k_swiz = k_row & Int32(7)
    h0 = Uint32(0)
    h1 = Uint32(0)
    h2 = Uint32(0)
    h3 = Uint32(0)
    for dh in cutlass.range_constexpr(d_halves):
        subtile_base = sK_base + Int32(dh * _SUBTILE_BYTES_16x128)
        for k32_local in cutlass.range_constexpr(4):
            k32: cutlass.Constexpr = dh * 4 + k32_local
            chunk = Int32(k32_local * 2) + chunk_off
            r0, r1, r2, r3 = ldmatrix_m8n8x4_b16(
                subtile_base + (k_row * Int32(8) + (chunk ^ k_swiz)) * Int32(16)
            )
            h0, h1 = _mma_m16n8k32_f16_e4m3(
                h0,
                h1,
                q_fp8_regs[k32, 0],
                q_fp8_regs[k32, 1],
                q_fp8_regs[k32, 2],
                q_fp8_regs[k32, 3],
                r0,
                r2,
            )
            h2, h3 = _mma_m16n8k32_f16_e4m3(
                h2,
                h3,
                q_fp8_regs[k32, 0],
                q_fp8_regs[k32, 1],
                q_fp8_regs[k32, 2],
                q_fp8_regs[k32, 3],
                r1,
                r3,
            )
    f0, f1 = f16x2_to_f32x2(h0)
    f2, f3 = f16x2_to_f32x2(h1)
    f4, f5 = f16x2_to_f32x2(h2)
    f6, f7 = f16x2_to_f32x2(h3)
    # Apply sm_scale_log2_q and q_amax separately so amax * sm_scale_log2_q never
    # overflows to inf before multiplying a zero QK dot (avoiding 0 * inf = NaN).
    sm_p = (sm_scale_log2_q, sm_scale_log2_q)
    a0p = (q_amax_0, q_amax_0)
    a1p = (q_amax_1, q_amax_1)
    f0, f1 = cute.arch.mul_packed_f32x2(cute.arch.mul_packed_f32x2((f0, f1), sm_p), a0p)
    f4, f5 = cute.arch.mul_packed_f32x2(cute.arch.mul_packed_f32x2((f4, f5), sm_p), a0p)
    f2, f3 = cute.arch.mul_packed_f32x2(cute.arch.mul_packed_f32x2((f2, f3), sm_p), a1p)
    f6, f7 = cute.arch.mul_packed_f32x2(cute.arch.mul_packed_f32x2((f6, f7), sm_p), a1p)
    frag_S[sub, 0] = f0
    frag_S[sub, 1] = f1
    frag_S[sub, 2] = f2
    frag_S[sub, 3] = f3
    frag_S[sub, 4] = f4
    frag_S[sub, 5] = f5
    frag_S[sub, 6] = f6
    frag_S[sub, 7] = f7


@cute.jit
def _pv_ldmatrix_trans_fp8mma_f16(
    o_frag: cute.Tensor,
    p_fp8_regs: cute.Tensor,
    sV_base: Int32,
    lane: Int32,
    head_dim_vo: cutlass.Constexpr = 128,
    stage_rows: cutlass.Constexpr = 32,
):
    """Compute ``O_f32 += fp32(P_e4m3 @ V_e4m3)`` using full-rate FP16-accum per-tile MMA."""
    d_halves: cutlass.Constexpr = head_dim_vo // 128
    lane16 = lane & Int32(15)
    lane_row = (
        (lane16 & Int32(0x1))
        | ((lane16 & Int32(0x4)) >> Int32(1))
        | ((lane16 & Int32(0x8)) >> Int32(1))
        | ((lane16 & Int32(0x2)) << Int32(2))
    )
    v_swiz = lane_row & Int32(7)
    row_lo_off = lane_row * Int32(8)
    row_hi_off = (lane_row + Int32(16)) * Int32(8)
    p0 = p_fp8_regs[0]
    p1 = p_fp8_regs[1]
    p2 = p_fp8_regs[2] if const_expr(stage_rows == 32) else Uint32(0)
    p3 = p_fp8_regs[3] if const_expr(stage_rows == 32) else Uint32(0)
    z = Uint32(0)
    for dh in cutlass.range_constexpr(d_halves):
        subtile_base = sV_base + Int32(dh * _SUBTILE_BYTES_16x128)
        for m in cutlass.range_constexpr(8):
            mma_d: cutlass.Constexpr = dh * 8 + m
            c_swiz = Int32(m) ^ v_swiz
            b0_lo, b0_hi = ldmatrix_m16n16x1_trans_b8(
                subtile_base + (row_lo_off + c_swiz) * Int32(16)
            )
            b1_lo, b1_hi = z, z
            if const_expr(stage_rows == 32):
                b1_lo, b1_hi = ldmatrix_m16n16x1_trans_b8(
                    subtile_base + (row_hi_off + c_swiz) * Int32(16)
                )
            h0, h1 = _mma_m16n8k32_f16_e4m3(z, z, p0, p1, p2, p3, b0_lo, b1_lo)
            h2, h3 = _mma_m16n8k32_f16_e4m3(z, z, p0, p1, p2, p3, b0_hi, b1_hi)
            f0, f1 = f16x2_to_f32x2(h0)
            f2, f3 = f16x2_to_f32x2(h1)
            f4, f5 = f16x2_to_f32x2(h2)
            f6, f7 = f16x2_to_f32x2(h3)
            o_frag[mma_d, 0] = o_frag[mma_d, 0] + f0
            o_frag[mma_d, 1] = o_frag[mma_d, 1] + f1
            o_frag[mma_d, 2] = o_frag[mma_d, 2] + f2
            o_frag[mma_d, 3] = o_frag[mma_d, 3] + f3
            o_frag[mma_d, 4] = o_frag[mma_d, 4] + f4
            o_frag[mma_d, 5] = o_frag[mma_d, 5] + f5
            o_frag[mma_d, 6] = o_frag[mma_d, 6] + f6
            o_frag[mma_d, 7] = o_frag[mma_d, 7] + f7


@cute.jit
def _add_factored_relative_bias_subtile(
    frag_S: cute.Tensor,
    mma_kv: cutlass.Constexpr,
    rel_q_regs: cute.Tensor,
    mRelProjBytes: cute.Tensor,
    proj_row_stride_bytes: Int64,
    row_pos: cute.Tensor,
    row_valid: cute.Tensor,
    key_abs_base: Int32,
    lane_pair_base: Int32,
    extent: Int32,
):
    """Add BF16-rounded factored relative bias in log2 units directly to ``frag_S``."""
    log2_e = Float32(LOG2_E)
    for reg_id in cutlass.range_constexpr(8):
        row_slot = (reg_id % 4) // 2
        key_abs = (
            key_abs_base + lane_pair_base + Int32(8 * (reg_id // 4) + (reg_id % 2))
        )
        distance = row_pos[row_slot] - key_abs
        if (
            row_valid[row_slot] != Int32(0)
            and distance >= Int32(0)
            and distance < extent
        ):
            p_base = Int64(distance) * proj_row_stride_bytes
            acc = Float32(0.0)
            for k2 in cutlass.range_constexpr(REL_RANK // 2):
                pw = ld_global_nc_u32(
                    get_ptr_as_int64(mRelProjBytes, p_base + Int64(k2 * 4))
                )
                acc = acc + _bf16x2_dot_f32(rel_q_regs[row_slot, k2], pw)
            bias_bf16 = acc.to(cutlass.BFloat16).to(Float32)
            frag_S[mma_kv, reg_id] = frag_S[mma_kv, reg_id] + bias_bf16 * log2_e


@cute.jit
def _mask_subtile_kv(
    frag_S: cute.Tensor,
    mma_kv: cutlass.Constexpr,
    key_offset: Int32,
    tile_base: Int32,
    tile_tokens: Int32,
    lane_pair_base: Int32,
    causal_hi: cute.Tensor,
    window_lo: cute.Tensor,
    has_window: cutlass.Constexpr,
    row_sel: cute.Tensor | None = None,
    use_row_sel: cutlass.Constexpr = False,
):
    """Apply bounds, causal, optional window, and optional MSA mask to ``frag_S[mma_kv, :]``."""
    for reg_id in cutlass.range_constexpr(8):
        row_slot = (reg_id % 4) // 2
        key_rel = key_offset + lane_pair_base + Int32(8 * (reg_id // 4) + (reg_id % 2))
        key_abs = tile_base + key_rel
        masked = (key_rel >= tile_tokens) or (key_abs > causal_hi[row_slot])
        if const_expr(has_window):
            masked = masked or (key_abs < window_lo[row_slot])
        if const_expr(use_row_sel):
            masked = masked or (row_sel[row_slot] == Int32(0))
        if masked:
            frag_S[mma_kv, reg_id] = Float32(-Float32.inf)


@cute.jit
def _update_mdo_pack_p_fp8(
    s_frag: cute.Tensor,
    o_frag: cute.Tensor,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    p_fp8_regs: cute.Tensor,
    num_sub: cutlass.Constexpr = 2,
    num_mma_d_vo: cutlass.Constexpr = 8,
):
    """Log2-domain online softmax over ``num_sub * 16`` KV tokens with E4M3 packing."""
    p_scale = Float32(P_FP8_SCALE)
    for row_slot in cutlass.range_constexpr(2):
        r0 = row_slot * 2 + 0
        r1 = row_slot * 2 + 1
        r4 = row_slot * 2 + 4
        r5 = row_slot * 2 + 5
        m_prev = Float32(m_frag[row_slot])
        m_new = Float32(m_prev)
        for sub in cutlass.range_constexpr(num_sub):
            m_loc = _max_nan_f32(
                _max_nan_f32(s_frag[sub, r0], s_frag[sub, r1]),
                _max_nan_f32(s_frag[sub, r4], s_frag[sub, r5]),
            )
            m_new = _max_nan_f32(m_new, m_loc)
        m_new = _max_nan_f32(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=2))
        m_new = _max_nan_f32(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=1))

        has_mass = m_new != -Float32.inf
        if m_new > m_prev and m_prev != -Float32.inf:
            scale_term = _exp2_approx_ftz_f32(m_prev - m_new)
            d_frag[row_slot] = d_frag[row_slot] * scale_term
            sp = (scale_term, scale_term)
            for mma_d in cutlass.range_constexpr(num_mma_d_vo):
                o0, o1 = cute.arch.mul_packed_f32x2(
                    (o_frag[mma_d, r0], o_frag[mma_d, r1]), sp
                )
                o4, o5 = cute.arch.mul_packed_f32x2(
                    (o_frag[mma_d, r4], o_frag[mma_d, r5]), sp
                )
                o_frag[mma_d, r0] = o0
                o_frag[mma_d, r1] = o1
                o_frag[mma_d, r4] = o4
                o_frag[mma_d, r5] = o5

        d_loc = Float32(0.0)
        for sub in cutlass.range_constexpr(num_sub):
            p0 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r0] - m_new), Float32(0.0)
            )
            p1 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r1] - m_new), Float32(0.0)
            )
            p2 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r4] - m_new), Float32(0.0)
            )
            p3 = cutlass.select_(
                has_mass, _exp2_approx_ftz_f32(s_frag[sub, r5] - m_new), Float32(0.0)
            )
            d_loc = d_loc + ((p0 + p1) + (p2 + p3))
            p_fp8_regs[row_slot + 2 * sub] = cvt_f32x4_to_e4m3x4(
                p0 * p_scale,
                p1 * p_scale,
                p2 * p_scale,
                p3 * p_scale,
            )
        if const_expr(num_sub == 1):
            p_fp8_regs[row_slot + 2] = Uint32(0)
        d_loc = d_loc + cute.arch.shuffle_sync_bfly(d_loc, offset=2)
        d_loc = d_loc + cute.arch.shuffle_sync_bfly(d_loc, offset=1)
        d_frag[row_slot] = d_frag[row_slot] + d_loc
        m_frag[row_slot] = m_new


def prefill_grid_geometry(
    group_size: int,
    num_kv_heads: int,
    *,
    head_dim_qk: int = 128,
    head_dim_vo: int = 128,
) -> tuple[int, int, int]:
    """Return heads, tokens and head groups per value tile for NVFP4 prefill."""
    # QK512 uses five producer warps. Stay below nine total warps so the
    # compiler can allocate the full register file needed for Q and O.
    num_q_warps = 2 if head_dim_qk == 512 else 4 if head_dim_vo >= 256 else 8
    q_heads_per_cta = max(
        h
        for h in (1, 2, 4, 8)
        if h <= num_q_warps and group_size % h == 0 and num_q_warps % h == 0
    )
    warps_per_head = num_q_warps // q_heads_per_cta
    q_tokens_per_cta = warps_per_head * WARP_Q_ROWS
    head_groups_per_kv = group_size // q_heads_per_cta
    grid_y = num_kv_heads * head_groups_per_kv
    return q_heads_per_cta, q_tokens_per_cta, grid_y


@cute.jit
def _split_kv_request_tile_bounds(
    qo_len: Int32,
    seq_len: Int32,
    window_left: cutlass.Constexpr,
    stage_rows: cutlass.Constexpr,
):
    """Return ``(tile_begin, tile_end)`` in ``stage_rows`` tiles for one request."""
    first_k = Int32(0)
    if const_expr(window_left >= 0):
        win = seq_len - qo_len - Int32(window_left)
        first_k = cutlass.select_(win > Int32(0), win, Int32(0))
    tile_begin = first_k // Int32(stage_rows)
    tile_end = (seq_len + Int32(stage_rows - 1)) // Int32(stage_rows)
    return tile_begin, tile_end


@cute.jit
def _split_kv_tiles_per_split(
    mSeqLens: cute.Tensor,
    mCuSeqlensQ: cute.Tensor,
    work_slots: Int32,
    partial_rows_capacity: Int32,
    q_tokens_per_cta: cutlass.Constexpr,
    page_size: cutlass.Constexpr,
    window_left: cutlass.Constexpr,
    stage_rows: cutlass.Constexpr,
):
    """Compute the shared dynamic ``tiles_per_split`` across all active requests."""
    batch = mSeqLens.shape[0]
    min_tiles_per_split = Int32(page_size // stage_rows)
    total_live_q_tiles = Int32(0)
    total_live_q_rows = Int32(0)
    max_req_ntiles = Int32(1)
    b = Int32(0)
    while b < batch:
        b_qs = mCuSeqlensQ[b]
        b_qo = mCuSeqlensQ[b + Int32(1)] - b_qs
        b_seq = mSeqLens[b]
        if b_qo > Int32(0) and b_seq > Int32(0):
            b_qt = (b_qo + Int32(q_tokens_per_cta - 1)) // Int32(q_tokens_per_cta)
            total_live_q_tiles += b_qt
            total_live_q_rows += b_qo
            b_tb, b_te = _split_kv_request_tile_bounds(
                b_qo, b_seq, window_left, stage_rows
            )
            b_nt = b_te - b_tb
            if b_nt > max_req_ntiles:
                max_req_ntiles = b_nt
        b += Int32(1)

    safe_qt = cutlass.select_(
        total_live_q_tiles > Int32(0), total_live_q_tiles, Int32(1)
    )
    safe_qr = cutlass.select_(total_live_q_rows > Int32(0), total_live_q_rows, Int32(1))
    sb_work = work_slots // safe_qt
    sb_part = partial_rows_capacity // safe_qr
    split_budget = cutlass.select_(sb_work < sb_part, sb_work, sb_part)
    split_budget = cutlass.select_(split_budget > Int32(0), split_budget, Int32(1))
    tiles_per_split = (max_req_ntiles + split_budget - Int32(1)) // split_budget
    if tiles_per_split < min_tiles_per_split:
        tiles_per_split = min_tiles_per_split
    return tiles_per_split


@cute.jit
def _split_kv_request_num_splits(
    tile_begin: Int32,
    tile_end: Int32,
    tiles_per_split: Int32,
):
    """Return the split count (>= 1) for a request covering ``[tile_begin, tile_end)``."""
    ntiles = tile_end - tile_begin
    ns = (ntiles + tiles_per_split - Int32(1)) // tiles_per_split
    return cutlass.select_(ns > Int32(0), ns, Int32(1))


class PagedNVFP4MsaUnionKernel:
    """Warp-parallel MSA block-list union builder aligned to ``paged_nvfp4`` Q tiles.

    One 32-thread CTA owns ``(request_idx, q_tile_idx, kv_head_idx)``, deduplicating
    valid causal block IDs from ``mQ2KIndices[kv_head, q_row, 0..15]`` across the
    ``q_tokens_per_cta`` (<= 32) query tokens of the tile using ``vote_ballot_sync``
    and writing ``mUnionBlocks``, ``mUnionMasks`` (1 bit per local token), and
    ``mUnionCounts``.
    """

    def __init__(self, *, q_tokens_per_cta: int, page_size: int = 128):
        if not (1 <= int(q_tokens_per_cta) <= 32):
            raise ValueError(
                f"MSA union kernel requires 1 <= q_tokens_per_cta <= 32, got {q_tokens_per_cta}"
            )
        if int(page_size) != MSA_BLOCK_TOKENS:
            raise ValueError(
                f"MSA union kernel requires page_size={MSA_BLOCK_TOKENS}, got {page_size}"
            )
        self.q_tokens_per_cta = int(q_tokens_per_cta)
        self.page_size = int(page_size)
        self.max_union_blocks = msa_max_union_blocks(self.q_tokens_per_cta)

    def _get_shared_storage_cls(self):
        cap = self.max_union_blocks

        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "blocks": cute.struct.MemRange[cutlass.Int32, cap],
            "masks": cute.struct.MemRange[cutlass.Uint32, cap],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mQ2KIndices: cute.Tensor,  # [Hkv, Q_cap, 16] i32
        mPageTable: cute.Tensor,  # [B, W] i32
        mSeqLens: cute.Tensor,  # [B] i32
        mCuSeqlensQ: cute.Tensor,  # [B + 1] i32
        mUnionBlocks: cute.Tensor,  # [B, max_qt, Hkv, max_union] i32
        mUnionMasks: cute.Tensor,  # [B, max_qt, Hkv, max_union] i32
        mUnionCounts: cute.Tensor,  # [B, max_qt, Hkv] i32
        max_q_per_req: Int32,
        stream: cuda.CUstream,
    ):
        batch = mSeqLens.shape[0]
        num_kv_heads = mQ2KIndices.shape[0]
        q_tiles = (max_q_per_req + Int32(self.q_tokens_per_cta - 1)) // Int32(
            self.q_tokens_per_cta
        )
        self.kernel(
            mQ2KIndices,
            mPageTable,
            mSeqLens,
            mCuSeqlensQ,
            mUnionBlocks,
            mUnionMasks,
            mUnionCounts,
        ).launch(
            grid=(q_tiles, num_kv_heads, batch),
            block=[32, 1, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ2KIndices: cute.Tensor,
        mPageTable: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mUnionBlocks: cute.Tensor,
        mUnionMasks: cute.Tensor,
        mUnionCounts: cute.Tensor,
    ):
        q_tile_idx, kv_head_idx, request_idx = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()

        q_start = mCuSeqlensQ[request_idx]
        qo_len = mCuSeqlensQ[request_idx + Int32(1)] - q_start
        seq_len = mSeqLens[request_idx]
        q_tile_base = q_tile_idx * Int32(self.q_tokens_per_cta)
        if qo_len <= Int32(0) or seq_len <= Int32(0) or q_tile_base >= qo_len:
            if lane == Int32(0):
                mUnionBlocks[request_idx, q_tile_idx, kv_head_idx, Int32(0)] = Int32(-1)
                mUnionMasks[request_idx, q_tile_idx, kv_head_idx, Int32(0)] = Int32(0)
                mUnionCounts[request_idx, q_tile_idx, kv_head_idx] = Int32(0)
            _exit_thread()

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        s_blocks = storage.blocks.get_tensor(
            cute.make_layout((self.max_union_blocks,), stride=(1,))
        )
        s_masks = storage.masks.get_tensor(
            cute.make_layout((self.max_union_blocks,), stride=(1,))
        )

        context_len = seq_len - qo_len
        q_tile_len = cutlass.select_(
            q_tile_base + Int32(self.q_tokens_per_cta) < qo_len,
            Int32(self.q_tokens_per_cta),
            qo_len - q_tile_base,
        )
        pt_width = mPageTable.shape[1]
        q2k_cap = mQ2KIndices.shape[1]
        union_count = Int32(0)

        tok = Int32(0)
        while tok < q_tile_len:
            q_row = q_start + q_tile_base + tok
            visible_len = context_len + q_tile_base + tok + Int32(1)
            visible_len = cutlass.select_(visible_len < seq_len, visible_len, seq_len)
            visible_blocks = cutlass.select_(
                visible_len > Int32(0),
                Int32(1) + (visible_len - Int32(1)) // Int32(MSA_BLOCK_TOKENS),
                Int32(0),
            )
            tok_bit = Uint32(1) << Uint32(tok)

            my_blk = Int32(-1)
            if lane < Int32(MSA_TOPK) and q_row >= Int32(0) and q_row < q2k_cap:
                cand = mQ2KIndices[kv_head_idx, q_row, lane]
                if cand >= Int32(0) and cand < pt_width and cand < visible_blocks:
                    my_blk = cand

            for list_idx in cutlass.range_constexpr(MSA_TOPK):
                blk = cute.arch.shuffle_sync(my_blk, Int32(list_idx))
                if blk >= Int32(0):
                    found = Int32(0)
                    found_slot = Int32(0)
                    base = Int32(0)
                    while base < union_count and found == Int32(0):
                        idx = base + lane
                        match = Int32(0)
                        if idx < union_count:
                            if s_blocks[idx] == blk:
                                match = Int32(1)
                        ballot = Uint32(cute.arch.vote_ballot_sync(match != Int32(0)))
                        if ballot != Uint32(0):
                            lsb = ballot & (Uint32(0) - ballot)
                            found_slot = base + (Int32(31) - Int32(cute.arch.clz(lsb)))
                            found = Int32(1)
                        base += Int32(32)
                    if found != Int32(0):
                        if lane == Int32(0):
                            s_masks[found_slot] = s_masks[found_slot] | tok_bit
                        cute.arch.sync_warp()
                    elif union_count < Int32(self.max_union_blocks):
                        if lane == Int32(0):
                            s_blocks[union_count] = blk
                            s_masks[union_count] = tok_bit
                        union_count += Int32(1)
                        cute.arch.sync_warp()
            tok += Int32(1)

        cute.arch.sync_warp()
        if union_count == Int32(0):
            if lane == Int32(0):
                mUnionBlocks[request_idx, q_tile_idx, kv_head_idx, Int32(0)] = Int32(-1)
                mUnionMasks[request_idx, q_tile_idx, kv_head_idx, Int32(0)] = Int32(0)
                mUnionCounts[request_idx, q_tile_idx, kv_head_idx] = Int32(0)
        else:
            i = lane
            while i < union_count:
                mUnionBlocks[request_idx, q_tile_idx, kv_head_idx, i] = s_blocks[i]
                mUnionMasks[request_idx, q_tile_idx, kv_head_idx, i] = Int32(s_masks[i])
                i += Int32(32)
            if lane == Int32(0):
                mUnionCounts[request_idx, q_tile_idx, kv_head_idx] = union_count


class PagedNVFP4PrefillKernel:
    """Warp-specialized ldmatrix FP8-MMA prefill over paged block-16 NVFP4."""

    def __init__(
        self,
        *,
        group_size: int,
        window_left: int = -1,
        has_sinks: bool = False,
        sink_layout: str = "head",
        stage_rows: int = 32,
        num_stages: int = 4,
        head_dim_qk: int = 128,
        head_dim_vo: int = 128,
        page_size: int = 128,
        has_factored_relative_bias: bool = False,
        split_kv: bool = False,
        msa_block_sparse: bool = False,
    ):
        if sink_layout not in ("head", "row"):
            raise ValueError(f"unsupported sink layout {sink_layout!r}")
        if (head_dim_qk, head_dim_vo) not in PREFILL_HEAD_DIMS:
            raise ValueError(f"prefill requires head dims in {PREFILL_HEAD_DIMS}")
        expected_stage_rows = 16 if head_dim_qk >= 256 else 32
        if stage_rows != expected_stage_rows or page_size % stage_rows != 0:
            raise ValueError(
                f"FP8-MMA prefill requires stage_rows={expected_stage_rows} dividing page_size, got {stage_rows}"
            )

        self.group_size = int(group_size)
        self.head_dim_qk = int(head_dim_qk)
        self.head_dim_vo = vo_tile_width(self.head_dim_qk, int(head_dim_vo))
        self.vo_tiles = int(head_dim_vo) // self.head_dim_vo
        self.q_heads_per_cta, self.q_tokens_per_cta, self.head_groups_per_kv = (
            prefill_grid_geometry(
                self.group_size, 1, head_dim_qk=head_dim_qk, head_dim_vo=head_dim_vo
            )
        )
        self.warps_per_head = self.q_tokens_per_cta // WARP_Q_ROWS
        self.num_q_warps = self.warps_per_head * self.q_heads_per_cta

        self.window_left = int(window_left)
        self.has_sinks = bool(has_sinks)
        self.sink_per_row = sink_layout == "row"
        self.stage_rows = int(stage_rows)
        self.num_stages = int(num_stages)
        self.stage_half_bytes = self.stage_rows * self.head_dim_qk
        self.stage_bytes = self.stage_rows * (self.head_dim_qk + self.head_dim_vo)
        self.num_sub = self.stage_rows // 16
        self.num_k32 = self.head_dim_qk // 32
        self.num_mma_d_vo = self.head_dim_vo // 16
        self.q_fp8_max = {128: Q_FP8_MAX, 256: Q_FP8_MAX_D256, 512: Q_FP8_MAX_D512}[
            self.head_dim_qk
        ]
        self.k_warps = self.stage_half_bytes // _SUBTILE_BYTES_16x128
        self.v_warps = self.stage_rows * self.head_dim_vo // _SUBTILE_BYTES_16x128
        self.page_size = int(page_size)
        self.has_factored_relative_bias = bool(has_factored_relative_bias)
        self.split_kv = bool(split_kv)
        self.msa_block_sparse = bool(msa_block_sparse)
        if self.msa_block_sparse:
            if (head_dim_qk, head_dim_vo) != (128, 128):
                raise ValueError("msa_block_sparse requires head_dim=(128, 128)")
            if self.page_size != MSA_BLOCK_TOKENS:
                raise ValueError(
                    f"MSA block-sparse prefill requires page_size={MSA_BLOCK_TOKENS}"
                )
            if self.q_tokens_per_cta > 32:
                raise ValueError(
                    f"MSA block-sparse prefill requires q_tokens_per_cta <= 32, got {self.q_tokens_per_cta}"
                )
            if self.window_left >= 0:
                raise ValueError(
                    "MSA block-sparse prefill does not support window_left >= 0"
                )
            if self.has_sinks:
                raise ValueError("MSA block-sparse prefill does not support sinks")
            if self.has_factored_relative_bias:
                raise ValueError(
                    "MSA block-sparse prefill does not support factored relative bias"
                )
            if self.split_kv:
                raise ValueError("MSA block-sparse prefill does not support split_kv")
        # Each producer handles one 16 x 128 subtile of K or V.
        self.num_warps = self.num_q_warps + self.k_warps + self.v_warps

    def _get_shared_storage_cls(self):
        return _make_prefill_e4m3_shared_storage_cls(
            self.num_stages, self.stage_rows, self.head_dim_qk, self.head_dim_vo
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # [T, Hq, Dqk] bf16
        mKCache: cute.Tensor,  # [pages, P, Hkv, Dqk // 2] u8
        mKScales: cute.Tensor,  # [pages, P, Hkv, Dqk // 16] u8
        mVCache: cute.Tensor,  # [pages, P, Hkv, Dvo // 2] u8
        mVScales: cute.Tensor,  # [pages, P, Hkv, Dvo // 16] u8
        mPageTable: cute.Tensor,  # [B, W] i32
        mSeqLens: cute.Tensor,  # [B] i32
        mCuSeqlensQ: cute.Tensor,  # [B + 1] i32
        mO: cute.Tensor,  # [T or partial_cap, Hq, Dvo] bf16
        mSinks: cute.Tensor,  # [Hq] or [T, Hq] f32
        mRelFactors: cute.Tensor,  # [T, Hq, 16] bf16
        mRelProj: cute.Tensor,  # [extent, 16] bf16
        mPartialLSE: cute.Tensor | None,  # [partial_cap, Hq] f32 when split_kv
        mUnionBlocks: cute.Tensor | None,  # [B, max_qt, Hkv, max_union] i32 when msa
        mUnionMasks: cute.Tensor | None,  # [B, max_qt, Hkv, max_union] i32 when msa
        mUnionCounts: cute.Tensor | None,  # [B, max_qt, Hkv] i32 when msa
        max_q_per_req: Int32,
        work_slots: Int32,
        partial_rows_capacity: Int32,
        softmax_scale: Float32,
        stream: cuda.CUstream,
    ):
        batch = mSeqLens.shape[0]
        num_kv_heads = mKCache.shape[2]
        grid_y = num_kv_heads * self.head_groups_per_kv * self.vo_tiles
        sm_scale_log2 = softmax_scale * Float32(LOG2_E)
        if const_expr(self.split_kv):
            grid = (work_slots, grid_y, Int32(1))
        else:
            q_tiles = (max_q_per_req + Int32(self.q_tokens_per_cta - 1)) // Int32(
                self.q_tokens_per_cta
            )
            grid = (q_tiles, grid_y, batch)
        self.kernel(
            mQ,
            mKCache,
            mKScales,
            mVCache,
            mVScales,
            mPageTable,
            mSeqLens,
            mCuSeqlensQ,
            mO,
            mSinks,
            mRelFactors,
            mRelProj,
            mPartialLSE,
            mUnionBlocks,
            mUnionMasks,
            mUnionCounts,
            work_slots,
            partial_rows_capacity,
            sm_scale_log2,
        ).launch(
            grid=grid,
            block=[32, self.num_warps, 1],
            smem=self._get_shared_storage_cls().size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mKScales: cute.Tensor,
        mVCache: cute.Tensor,
        mVScales: cute.Tensor,
        mPageTable: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        mSinks: cute.Tensor,
        mRelFactors: cute.Tensor,
        mRelProj: cute.Tensor,
        mPartialLSE: cute.Tensor | None,
        mUnionBlocks: cute.Tensor | None,
        mUnionMasks: cute.Tensor | None,
        mUnionCounts: cute.Tensor | None,
        work_slots: Int32,
        partial_rows_capacity: Int32,
        sm_scale_log2: Float32,
    ):
        STAGE = self.stage_rows
        S = self.num_stages
        NQW = self.num_q_warps
        lane, warp, _ = cute.arch.thread_idx()
        bx, block_y, bz = cute.arch.block_idx()
        head_group_idx, vo_offset = value_tile(block_y, self.vo_tiles, self.head_dim_vo)
        if const_expr(self.vo_tiles > 1):
            mVCache, mVScales = offset_v(mVCache, mVScales, vo_offset)
            mO = cute.domain_offset((0, 0, vo_offset), mO)
        kv_head_idx = head_group_idx // Int32(self.head_groups_per_kv)
        head_group_sub = head_group_idx % Int32(self.head_groups_per_kv)
        cta_q_head_base = kv_head_idx * Int32(self.group_size) + head_group_sub * Int32(
            self.q_heads_per_cta
        )

        request_idx = bz
        q_tile_idx = (cute.arch.grid_dim()[0] - Int32(1)) - bx
        split_idx = Int32(0)
        num_splits = Int32(1)
        req_partial_base = Int32(0)
        req_tile_begin = Int32(0)
        req_tile_end = Int32(0)
        tiles_per_split = Int32(0)

        if const_expr(self.split_kv):
            batch = mSeqLens.shape[0]
            tiles_per_split = _split_kv_tiles_per_split(
                mSeqLens,
                mCuSeqlensQ,
                work_slots,
                partial_rows_capacity,
                self.q_tokens_per_cta,
                self.page_size,
                self.window_left,
                self.stage_rows,
            )

            found = Int32(0)
            work_prefix = Int32(0)
            partial_prefix = Int32(0)
            b = Int32(0)
            while b < batch:
                b_qs = mCuSeqlensQ[b]
                b_qo = mCuSeqlensQ[b + Int32(1)] - b_qs
                b_seq = mSeqLens[b]
                if b_qo > Int32(0) and b_seq > Int32(0):
                    b_qt = (b_qo + Int32(self.q_tokens_per_cta - 1)) // Int32(
                        self.q_tokens_per_cta
                    )
                    b_tb, b_te = _split_kv_request_tile_bounds(
                        b_qo, b_seq, self.window_left, self.stage_rows
                    )
                    b_ns = _split_kv_request_num_splits(b_tb, b_te, tiles_per_split)
                    b_work = b_qt * b_ns
                    if (
                        found == Int32(0)
                        and bx >= work_prefix
                        and bx < work_prefix + b_work
                    ):
                        found = Int32(1)
                        local_w = bx - work_prefix
                        raw_qt = local_w // b_ns
                        # Reverse Q-tile order puts longest causal tiles first.
                        q_tile_idx = (b_qt - Int32(1)) - raw_qt
                        split_idx = local_w - raw_qt * b_ns
                        request_idx = b
                        req_partial_base = partial_prefix
                        num_splits = b_ns
                        req_tile_begin = b_tb
                        req_tile_end = b_te
                    work_prefix += b_work
                    partial_prefix += b_qo * b_ns
                b += Int32(1)
            if found == Int32(0):
                _exit_thread()

        q_start = mCuSeqlensQ[request_idx]
        qo_len = mCuSeqlensQ[request_idx + 1] - q_start
        seq_len = mSeqLens[request_idx]
        q_tile_base = q_tile_idx * Int32(self.q_tokens_per_cta)
        if q_tile_base >= qo_len or seq_len <= Int32(0):
            _exit_thread()
        context_len = seq_len - qo_len
        q_tile_len = cutlass.select_(
            q_tile_base + Int32(self.q_tokens_per_cta) < qo_len,
            Int32(self.q_tokens_per_cta),
            qo_len - q_tile_base,
        )

        max_q_pos = context_len + q_tile_base + q_tile_len - Int32(1)
        last_key_exclusive = cutlass.select_(
            max_q_pos + Int32(1) < seq_len, max_q_pos + Int32(1), seq_len
        )
        first_key = Int32(0)
        if const_expr(self.window_left >= 0):
            min_win = context_len + q_tile_base - Int32(self.window_left)
            first_key = cutlass.select_(min_win > Int32(0), min_win, Int32(0))
        tile_begin = first_key // Int32(STAGE)
        tile_end = (last_key_exclusive + Int32(STAGE - 1)) // Int32(STAGE)
        if const_expr(self.split_kv):
            split_begin = req_tile_begin + split_idx * tiles_per_split
            split_end = split_begin + tiles_per_split
            if split_end > req_tile_end:
                split_end = req_tile_end
            if split_begin > tile_begin:
                tile_begin = split_begin
            if split_end < tile_end:
                tile_end = split_end
        if const_expr(self.msa_block_sparse):
            union_count = mUnionCounts[request_idx, q_tile_idx, kv_head_idx]
            union_count = cutlass.select_(union_count > Int32(0), union_count, Int32(0))
            ntiles = union_count * Int32(self.page_size // STAGE)
        else:
            ntiles = tile_end - tile_begin
            if ntiles < Int32(0):
                ntiles = Int32(0)

        tidx = lane + warp * Int32(32)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self._get_shared_storage_cls())
        full_k_mbar = storage.full_k.data_ptr()
        full_v_mbar = storage.full_v.data_ptr()
        empty_k_mbar = storage.empty_k.data_ptr()
        empty_v_mbar = storage.empty_v.data_ptr()
        if tidx < Int32(S):
            cute.arch.mbarrier_init(full_k_mbar + tidx, Int32(self.k_warps * 32))
            cute.arch.mbarrier_init(full_v_mbar + tidx, Int32(self.v_warps * 32))
            cute.arch.mbarrier_init(empty_k_mbar + tidx, Int32(NQW * 32))
            cute.arch.mbarrier_init(empty_v_mbar + tidx, Int32(NQW * 32))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        payload_u8 = storage.payload.get_tensor(
            cute.make_layout((S * self.stage_bytes,), stride=(1,))
        )
        payload_base_addr = shared_ptr_to_u32(payload_u8.iterator)
        chunk_start = tile_begin * Int32(STAGE)

        allow_stream_kv = const_expr(
            self.head_groups_per_kv == 1 and self.vo_tiles == 1
        )
        stream_kv = (
            qo_len <= Int32(self.q_tokens_per_cta)
            if const_expr(allow_stream_kv)
            else Boolean(False)
        )

        if warp >= Int32(NQW) and warp < Int32(NQW + self.k_warps):
            _run_e4m3_dequant_producer_half(
                lane,
                warp - Int32(NQW),
                mKCache,
                mKScales,
                mPageTable,
                request_idx,
                kv_head_idx,
                chunk_start,
                first_key,
                last_key_exclusive,
                ntiles,
                S,
                self.stage_bytes,
                0,
                payload_base_addr,
                full_k_mbar,
                empty_k_mbar,
                self.page_size,
                self.stage_rows,
                self.head_dim_qk,
                mUnionBlocks,
                q_tile_idx,
                self.msa_block_sparse,
                allow_stream_kv,
                stream_kv,
            )
        elif warp >= Int32(NQW + self.k_warps):
            _run_e4m3_dequant_producer_half(
                lane,
                warp - Int32(NQW + self.k_warps),
                mVCache,
                mVScales,
                mPageTable,
                request_idx,
                kv_head_idx,
                chunk_start,
                first_key,
                last_key_exclusive,
                ntiles,
                S,
                self.stage_bytes,
                self.stage_half_bytes,
                payload_base_addr,
                full_v_mbar,
                empty_v_mbar,
                self.page_size,
                self.stage_rows,
                self.head_dim_vo,
                mUnionBlocks,
                q_tile_idx,
                self.msa_block_sparse,
                allow_stream_kv,
                stream_kv,
            )
        else:
            lane_group = lane // Int32(4)
            lane_quad = lane % Int32(4)
            lane_pair_base = Int32(2) * lane_quad
            q_head_local = warp // Int32(self.warps_per_head)
            q_head_idx = cta_q_head_base + q_head_local
            warp_tok_in_cta = (warp % Int32(self.warps_per_head)) * Int32(WARP_Q_ROWS)
            warp_q_base = q_tile_base + warp_tok_in_cta

            o_frag = cute.make_rmem_tensor(
                cute.make_layout((self.num_mma_d_vo, 8), stride=(8, 1)), Float32
            )
            m_frag = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Float32)
            d_frag = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Float32)
            row_valid = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            q_local = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
            row_pos = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
            causal_hi = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            window_lo = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            q_scale_log2 = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Float32
            )

            for row_slot in cutlass.range_constexpr(2):
                ql = warp_q_base + lane_group + Int32(8 * row_slot)
                valid_r = ql < qo_len
                row_valid[row_slot] = Int32(valid_r)
                q_local[row_slot] = ql
                rp = context_len + ql
                row_pos[row_slot] = rp
                causal_hi[row_slot] = cutlass.select_(valid_r, rp, Int32(-1))
                window_lo[row_slot] = rp - Int32(self.window_left)

            causal_hi_min = context_len + warp_q_base
            window_lo_max = (
                context_len
                + warp_q_base
                + Int32(WARP_Q_ROWS - 1)
                - Int32(self.window_left)
            )

            # Per-row dynamic E4M3 quantization of Q[16, Dqk] scaled to [-q_fp8_max, q_fp8_max].
            q_fp8_regs = cute.make_rmem_tensor(
                cute.make_layout((self.num_k32, 4), stride=(4, 1)), Uint32
            )
            mQBytes = cute.flatten(cute.recast_tensor(mQ, cutlass.Uint8))
            q_tok_stride_b = Int64(mQ.stride[0]) * Int64(2)
            q_head_off_b = Int64(q_head_idx) * Int64(mQ.stride[1]) * Int64(2)
            q_bf_tmp = cute.make_rmem_tensor(
                cute.make_layout((self.num_k32, 2, 2), stride=(4, 2, 1)), Uint32
            )
            for row_slot in cutlass.range_constexpr(2):
                row_b = (
                    Int64(q_start + q_local[row_slot]) * q_tok_stride_b + q_head_off_b
                )
                amax = Float32(0.0)
                packed_max = Uint32(0)
                for k32 in cutlass.range_constexpr(self.num_k32):
                    for half in cutlass.range_constexpr(2):
                        col = k32 * 32 + half * 16 + Int32(4) * lane_quad
                        w0, w1 = Uint32(0), Uint32(0)
                        if row_valid[row_slot] != Int32(0):
                            w0, w1 = ld_global_nc_v2_u32(
                                get_ptr_as_int64(mQBytes, row_b + Int64(col * Int32(2)))
                            )
                        q_bf_tmp[k32, half, 0] = w0
                        q_bf_tmp[k32, half, 1] = w1
                        if const_expr(self.head_dim_qk == 512):
                            # Keep Q packed until the row scale is known.
                            pair = bfloat2_hmax2(bfloat2_habs2(w0), bfloat2_habs2(w1))
                            packed_max = bfloat2_hmax2(packed_max, pair)
                        else:
                            f0 = fabs_f32(u32_as_f32(w0 << Uint32(16)))
                            f1 = fabs_f32(u32_as_f32(w0 & Uint32(0xFFFF0000)))
                            f2 = fabs_f32(u32_as_f32(w1 << Uint32(16)))
                            f3 = fabs_f32(u32_as_f32(w1 & Uint32(0xFFFF0000)))
                            amax = fmax_f32(
                                amax, fmax_f32(fmax_f32(f0, f1), fmax_f32(f2, f3))
                            )
                if const_expr(self.head_dim_qk == 512):
                    amax = bfloat2_hmax_to_f32(packed_max)
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                nz = amax > Float32(0.0)
                q_scale_log2[row_slot] = cutlass.select_(nz, amax, Float32(0.0))
                inv_qs = cutlass.select_(
                    nz, Float32(self.q_fp8_max) / amax, Float32(0.0)
                )
                for k32 in cutlass.range_constexpr(self.num_k32):
                    for half in cutlass.range_constexpr(2):
                        w0, w1 = q_bf_tmp[k32, half, 0], q_bf_tmp[k32, half, 1]
                        q_fp8_regs[k32, row_slot + 2 * half] = cvt_f32x4_to_e4m3x4(
                            u32_as_f32(w0 << Uint32(16)) * inv_qs,
                            u32_as_f32(w0 & Uint32(0xFFFF0000)) * inv_qs,
                            u32_as_f32(w1 << Uint32(16)) * inv_qs,
                            u32_as_f32(w1 & Uint32(0xFFFF0000)) * inv_qs,
                        )

            rel_reg_cols = (REL_RANK // 2) if self.has_factored_relative_bias else 1
            rel_q_regs = cute.make_rmem_tensor(
                cute.make_layout((2, rel_reg_cols), stride=(rel_reg_cols, 1)),
                Uint32,
            )
            bias_extent = Int32(0)
            bias_key_lo = Int32(0)
            bias_key_hi = Int32(-1)
            proj_row_stride_b = Int64(0)
            mRelProjBytes = cute.flatten(cute.recast_tensor(mRelProj, cutlass.Uint8))
            if const_expr(self.has_factored_relative_bias):
                bias_extent = Int32(mRelProj.shape[0])
                bias_key_lo = context_len + warp_q_base - bias_extent + Int32(1)
                bias_key_hi = context_len + warp_q_base + Int32(WARP_Q_ROWS - 1)
                proj_row_stride_b = Int64(mRelProj.stride[0]) * Int64(2)
                mRelFacBytes = cute.flatten(
                    cute.recast_tensor(mRelFactors, cutlass.Uint8)
                )
                rf_tok_stride_b = Int64(mRelFactors.stride[0]) * Int64(2)
                rf_head_off_b = (
                    Int64(q_head_idx) * Int64(mRelFactors.stride[1]) * Int64(2)
                )
                for row_slot in cutlass.range_constexpr(2):
                    rb = (
                        Int64(q_start + q_local[row_slot]) * rf_tok_stride_b
                        + rf_head_off_b
                    )
                    for k2 in cutlass.range_constexpr(REL_RANK // 2):
                        v = Uint32(0)
                        if row_valid[row_slot] != Int32(0):
                            v = ld_global_nc_u32(
                                get_ptr_as_int64(mRelFacBytes, rb + Int64(k2 * 4))
                            )
                        rel_q_regs[row_slot, k2] = v

            positive_sink = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            for mma_d in cutlass.range_constexpr(self.num_mma_d_vo):
                for reg_id in cutlass.range_constexpr(8):
                    o_frag[mma_d, reg_id] = Float32(0.0)
            for row_slot in cutlass.range_constexpr(2):
                m_frag[row_slot] = Float32(-Float32.inf)
                d_frag[row_slot] = Float32(0.0)
                positive_sink[row_slot] = Int32(0)
                if const_expr(self.has_sinks):
                    apply_sink = row_valid[row_slot] != Int32(0)
                    if const_expr(self.split_kv):
                        apply_sink = apply_sink and (split_idx == Int32(0))
                    if apply_sink:
                        raw = (
                            Float32(mSinks[q_start + q_local[row_slot], q_head_idx])
                            if const_expr(self.sink_per_row)
                            else Float32(mSinks[q_head_idx])
                        )
                        is_pos_inf = raw == Float32.inf
                        positive_sink[row_slot] = Int32(is_pos_inf)
                        sv = raw * Float32(LOG2_E)
                        m_frag[row_slot] = cutlass.select_(is_pos_inf, -Float32.inf, sv)
                        d_frag[row_slot] = cutlass.select_(
                            m_frag[row_slot] != -Float32.inf, Float32(1.0), Float32(0.0)
                        )

            frag_S = cute.make_rmem_tensor(
                cute.make_layout((self.num_sub, 8), stride=(8, 1)), Float32
            )
            p_fp8_regs = cute.make_rmem_tensor(
                cute.make_layout((4,), stride=(1,)), Uint32
            )
            q_amax0 = q_scale_log2[0]
            q_amax1 = q_scale_log2[1]
            sm_scale_log2_q = sm_scale_log2 * Float32(1.0 / self.q_fp8_max)
            warp_valid_count = qo_len - warp_q_base
            warp_valid_count = cutlass.select_(
                warp_valid_count > Int32(0), warp_valid_count, Int32(0)
            )
            warp_valid_count = cutlass.select_(
                warp_valid_count < Int32(WARP_Q_ROWS),
                warp_valid_count,
                Int32(WARP_Q_ROWS),
            )
            warp_max_key = cutlass.select_(
                warp_valid_count > Int32(0),
                context_len + warp_q_base + warp_valid_count - Int32(1),
                Int32(-1),
            )
            warp_valid_mask = (Uint32(1) << Uint32(warp_valid_count)) - Uint32(1)
            row_sel = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
            row_sel[0] = Int32(1)
            row_sel[1] = Int32(1)

            t = Int32(0)
            while t < ntiles:
                buf = t % Int32(S)
                phase = (t // Int32(S)) & Int32(1)
                if const_expr(self.msa_block_sparse):
                    block_j = t >> Int32(2)
                    sub_stage = t & Int32(3)
                    block_id = mUnionBlocks[
                        request_idx, q_tile_idx, kv_head_idx, block_j
                    ]
                    block_mask = Uint32(
                        mUnionMasks[request_idx, q_tile_idx, kv_head_idx, block_j]
                    )
                    warp_mask = (
                        block_mask >> Uint32(warp_tok_in_cta)
                    ) & warp_valid_mask
                    tile_base = block_id * Int32(MSA_BLOCK_TOKENS) + sub_stage * Int32(
                        STAGE
                    )
                    stage_active = (
                        (block_id >= Int32(0))
                        and (warp_mask != Uint32(0))
                        and (tile_base <= warp_max_key)
                        and (tile_base < last_key_exclusive)
                    )
                    all_warp_selected = warp_mask == warp_valid_mask
                    for row_slot in cutlass.range_constexpr(2):
                        tok_in_cta = warp_tok_in_cta + lane_group + Int32(8 * row_slot)
                        row_sel[row_slot] = Int32(
                            ((block_mask >> Uint32(tok_in_cta)) & Uint32(1))
                            != Uint32(0)
                        )
                else:
                    tile_base = chunk_start + t * Int32(STAGE)
                    stage_active = tile_base <= warp_max_key
                    all_warp_selected = True

                cute.arch.mbarrier_wait(full_k_mbar + buf, phase=phase)
                if stage_active:
                    rem_tokens = last_key_exclusive - tile_base
                    tile_tokens = cutlass.select_(
                        rem_tokens > Int32(STAGE),
                        Int32(STAGE),
                        rem_tokens,
                    )
                    sK_base = payload_base_addr + buf * Int32(self.stage_bytes)
                    sV_base = sK_base + Int32(self.stage_half_bytes)

                    tile_interior = (
                        all_warp_selected
                        and (tile_tokens >= Int32(STAGE))
                        and (tile_base + Int32(STAGE - 1) <= causal_hi_min)
                    )
                    if const_expr(self.window_left >= 0):
                        tile_interior = tile_interior and (tile_base >= window_lo_max)

                    for sub in cutlass.range_constexpr(self.num_sub):
                        if Int32(sub * 16) < tile_tokens:
                            _qk_ldmatrix_fp8mma_f16(
                                frag_S,
                                q_fp8_regs,
                                q_amax0,
                                q_amax1,
                                sm_scale_log2_q,
                                sK_base,
                                lane,
                                sub,
                                head_dim_qk=self.head_dim_qk,
                            )
                            sub_base = tile_base + Int32(sub * 16)
                            if const_expr(self.has_factored_relative_bias):
                                if (
                                    sub_base <= bias_key_hi
                                    and sub_base + Int32(15) >= bias_key_lo
                                ):
                                    _add_factored_relative_bias_subtile(
                                        frag_S,
                                        sub,
                                        rel_q_regs,
                                        mRelProjBytes,
                                        proj_row_stride_b,
                                        row_pos,
                                        row_valid,
                                        sub_base,
                                        lane_pair_base,
                                        bias_extent,
                                    )
                            if not tile_interior:
                                _mask_subtile_kv(
                                    frag_S,
                                    sub,
                                    Int32(sub * 16),
                                    tile_base,
                                    tile_tokens,
                                    lane_pair_base,
                                    causal_hi,
                                    window_lo,
                                    self.window_left >= 0,
                                    row_sel,
                                    self.msa_block_sparse,
                                )
                        else:
                            for r in cutlass.range_constexpr(8):
                                frag_S[sub, r] = Float32(-Float32.inf)

                    cute.arch.sync_warp()
                    cute.arch.mbarrier_arrive(empty_k_mbar + buf)

                    _update_mdo_pack_p_fp8(
                        frag_S,
                        o_frag,
                        m_frag,
                        d_frag,
                        p_fp8_regs,
                        num_sub=self.num_sub,
                        num_mma_d_vo=self.num_mma_d_vo,
                    )
                    cute.arch.mbarrier_wait(full_v_mbar + buf, phase=phase)
                    _pv_ldmatrix_trans_fp8mma_f16(
                        o_frag,
                        p_fp8_regs,
                        sV_base,
                        lane,
                        head_dim_vo=self.head_dim_vo,
                        stage_rows=self.stage_rows,
                    )
                    cute.arch.sync_warp()
                    cute.arch.mbarrier_arrive(empty_v_mbar + buf)
                else:
                    cute.arch.mbarrier_arrive(empty_k_mbar + buf)
                    cute.arch.mbarrier_wait(full_v_mbar + buf, phase=phase)
                    cute.arch.mbarrier_arrive(empty_v_mbar + buf)
                t += Int32(1)

            for row_slot in cutlass.range_constexpr(2):
                if row_valid[row_slot] != Int32(0):
                    q_row = q_start + q_local[row_slot]
                    out_row = (
                        req_partial_base + q_local[row_slot] * num_splits + split_idx
                        if const_expr(self.split_kv)
                        else q_row
                    )
                    m_val = m_frag[row_slot]
                    d_val = d_frag[row_slot]
                    inv_d = Float32(0.0)
                    has_finite = d_val > Float32(0.0) and m_val != -Float32.inf
                    if has_finite:
                        inv_d = Float32(1.0 / P_FP8_SCALE) / d_val
                    pos_sink = positive_sink[row_slot]
                    for mma_d in cutlass.range_constexpr(self.num_mma_d_vo):
                        c0 = mma_d * 16 + Int32(2) * lane_quad
                        c8 = c0 + Int32(8)
                        o0 = o_frag[mma_d, row_slot * 2 + 0] * inv_d
                        o1 = o_frag[mma_d, row_slot * 2 + 1] * inv_d
                        o2 = o_frag[mma_d, row_slot * 2 + 4] * inv_d
                        o3 = o_frag[mma_d, row_slot * 2 + 5] * inv_d
                        if pos_sink != Int32(0):
                            o0, o1, o2, o3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                        mO[out_row, q_head_idx, c0 + 0] = o0.to(cutlass.BFloat16)
                        mO[out_row, q_head_idx, c0 + 1] = o1.to(cutlass.BFloat16)
                        mO[out_row, q_head_idx, c8 + 0] = o2.to(cutlass.BFloat16)
                        mO[out_row, q_head_idx, c8 + 1] = o3.to(cutlass.BFloat16)
                    if const_expr(self.split_kv):
                        if lane_quad == Int32(0) and vo_offset == Int32(0):
                            lse_val = Float32(-Float32.inf)
                            if pos_sink != Int32(0):
                                lse_val = Float32.inf
                            elif has_finite:
                                lse_val = m_val + cute.math.log2(d_val, fastmath=True)
                            mPartialLSE[out_row, q_head_idx] = lse_val


class PagedNVFP4SplitMergeKernel:
    """Warp-per-(row, head) reduction for split-KV paged NVFP4 prefill partials."""

    def __init__(
        self,
        *,
        group_size: int,
        window_left: int = -1,
        page_size: int = 128,
        stage_rows: int = 32,
        head_dim_qk: int = 128,
        head_dim_vo: int = 128,
    ):
        self.group_size = int(group_size)
        self.head_dim_vo = int(head_dim_vo)
        self.stage_rows = int(stage_rows)
        self.d_chunks = self.head_dim_vo // 128
        _, self.q_tokens_per_cta, _ = prefill_grid_geometry(
            self.group_size, 1, head_dim_qk=head_dim_qk, head_dim_vo=self.head_dim_vo
        )
        self.window_left = int(window_left)
        self.page_size = int(page_size)

    @cute.jit
    def __call__(
        self,
        mPartialO: cute.Tensor,  # [partial_cap, Hq, Dvo] bf16
        mPartialLSE: cute.Tensor,  # [partial_cap, Hq] f32
        mSeqLens: cute.Tensor,  # [B] i32
        mCuSeqlensQ: cute.Tensor,  # [B + 1] i32
        mO: cute.Tensor,  # [T, Hq, Dvo] bf16
        work_slots: Int32,
        partial_rows_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mPartialO,
            mPartialLSE,
            mSeqLens,
            mCuSeqlensQ,
            mO,
            work_slots,
            partial_rows_capacity,
        ).launch(
            grid=(mO.shape[0], mO.shape[1], Int32(1)),
            block=[32, 1, 1],
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mPartialO: cute.Tensor,
        mPartialLSE: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        work_slots: Int32,
        partial_rows_capacity: Int32,
    ):
        q_row, q_head_idx, _ = cute.arch.block_idx()
        lane, _, _ = cute.arch.thread_idx()
        batch = mSeqLens.shape[0]
        if q_row >= mCuSeqlensQ[batch]:
            _exit_thread()

        tiles_per_split = _split_kv_tiles_per_split(
            mSeqLens,
            mCuSeqlensQ,
            work_slots,
            partial_rows_capacity,
            self.q_tokens_per_cta,
            self.page_size,
            self.window_left,
            self.stage_rows,
        )

        found = Int32(0)
        q_local = Int32(0)
        req_partial_base = Int32(0)
        num_splits = Int32(0)
        partial_prefix = Int32(0)
        b = Int32(0)
        while b < batch:
            b_qs = mCuSeqlensQ[b]
            b_qo = mCuSeqlensQ[b + Int32(1)] - b_qs
            b_seq = mSeqLens[b]
            if b_qo > Int32(0) and b_seq > Int32(0):
                b_tb, b_te = _split_kv_request_tile_bounds(
                    b_qo, b_seq, self.window_left, self.stage_rows
                )
                b_ns = _split_kv_request_num_splits(b_tb, b_te, tiles_per_split)
                if found == Int32(0) and q_row >= b_qs and q_row < b_qs + b_qo:
                    found = Int32(1)
                    q_local = q_row - b_qs
                    req_partial_base = partial_prefix
                    num_splits = b_ns
                partial_prefix += b_qo * b_ns
            b += Int32(1)

        if found == Int32(0) or num_splits <= Int32(0):
            _exit_thread()

        row_partial_base = req_partial_base + q_local * num_splits
        mPartOBytes = cute.flatten(cute.recast_tensor(mPartialO, cutlass.Uint8))
        po_row_stride_b = Int64(mPartialO.stride[0]) * Int64(2)
        po_head_off_b = Int64(q_head_idx) * Int64(mPartialO.stride[1]) * Int64(
            2
        ) + Int64(lane * Int32(8))

        o_acc = cute.make_rmem_tensor(
            cute.make_layout((self.d_chunks, 4), stride=(4, 1)), Float32
        )
        for dc in cutlass.range_constexpr(self.d_chunks):
            for k in cutlass.range_constexpr(4):
                o_acc[dc, k] = Float32(0.0)
        state_m = Float32(-Float32.inf)
        state_d = Float32(0.0)

        s = Int32(0)
        while s < num_splits:
            prow = row_partial_base + s
            lse_s = Float32(mPartialLSE[prow, q_head_idx])
            if state_m == Float32.inf or lse_s == Float32.inf:
                for dc in cutlass.range_constexpr(self.d_chunks):
                    for k in cutlass.range_constexpr(4):
                        o_acc[dc, k] = Float32(0.0)
                state_m = Float32.inf
                state_d = Float32(1.0)
            elif lse_s != -Float32.inf:
                if state_m == -Float32.inf:
                    for dc in cutlass.range_constexpr(self.d_chunks):
                        w0, w1 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(
                                mPartOBytes,
                                Int64(prow) * po_row_stride_b
                                + po_head_off_b
                                + Int64(dc * 256),
                            )
                        )
                        o_acc[dc, 0] = u32_as_f32(w0 << Uint32(16))
                        o_acc[dc, 1] = u32_as_f32(w0 & Uint32(0xFFFF0000))
                        o_acc[dc, 2] = u32_as_f32(w1 << Uint32(16))
                        o_acc[dc, 3] = u32_as_f32(w1 & Uint32(0xFFFF0000))
                    state_m = lse_s
                    state_d = Float32(1.0)
                else:
                    new_m = fmax_f32(state_m, lse_s)
                    s0 = _exp2_approx_ftz_f32(state_m - new_m)
                    s1 = _exp2_approx_ftz_f32(lse_s - new_m)
                    state_d = state_d * s0 + s1
                    for dc in cutlass.range_constexpr(self.d_chunks):
                        w0, w1 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(
                                mPartOBytes,
                                Int64(prow) * po_row_stride_b
                                + po_head_off_b
                                + Int64(dc * 256),
                            )
                        )
                        o_acc[dc, 0] = (
                            o_acc[dc, 0] * s0 + u32_as_f32(w0 << Uint32(16)) * s1
                        )
                        o_acc[dc, 1] = (
                            o_acc[dc, 1] * s0 + u32_as_f32(w0 & Uint32(0xFFFF0000)) * s1
                        )
                        o_acc[dc, 2] = (
                            o_acc[dc, 2] * s0 + u32_as_f32(w1 << Uint32(16)) * s1
                        )
                        o_acc[dc, 3] = (
                            o_acc[dc, 3] * s0 + u32_as_f32(w1 & Uint32(0xFFFF0000)) * s1
                        )
                    state_m = new_m
            s += Int32(1)

        inv_d = Float32(0.0)
        if (
            state_m != -Float32.inf
            and state_m != Float32.inf
            and state_d > Float32(0.0)
        ):
            inv_d = Float32(1.0) / state_d
        mOBytes = cute.flatten(cute.recast_tensor(mO, cutlass.Uint8))
        out_base_b = (
            Int64(q_row) * Int64(mO.stride[0]) * Int64(2)
            + Int64(q_head_idx) * Int64(mO.stride[1]) * Int64(2)
            + Int64(lane * Int32(8))
        )
        for dc in cutlass.range_constexpr(self.d_chunks):
            out_w0 = pack_f32x2_to_bfloat2(o_acc[dc, 0] * inv_d, o_acc[dc, 1] * inv_d)
            out_w1 = pack_f32x2_to_bfloat2(o_acc[dc, 2] * inv_d, o_acc[dc, 3] * inv_d)
            st_global_v2_u32(
                get_ptr_as_int64(mOBytes, out_base_b + Int64(dc * 256)),
                out_w0,
                out_w1,
            )


__all__ = [
    "MSA_BLOCK_TOKENS",
    "MSA_TOPK",
    "PagedNVFP4MsaUnionKernel",
    "PagedNVFP4PrefillKernel",
    "PagedNVFP4SplitMergeKernel",
    "REL_RANK",
    "msa_max_union_blocks",
    "prefill_grid_geometry",
]
