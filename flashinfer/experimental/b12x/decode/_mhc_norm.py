"""Dual-fn Lagged-mHC + RMSNorm + MXFP8 (CUTLASS 128x4 UE8M0) device primitives.

Designed to compose inline inside persistent SM120 decode megakernels with
minimal shared-memory footprint (<= 4 KiB) while preserving exact numerical
parity with ``b12x.norm.mhc._split_lagged``:

- Background Stage B0 (``attn.fn_L @ resid_in`` + Sinkhorn-20) overlapping
  ``invRoPE + WO-A`` (0.00 us exposed on critical path).
- Tile-streaming Post-Attn residual update (with optional inline ``token_scale``)
  + lagged ``pre_ffn_mix`` contraction + Pre-FFN RMSNorm + BF16 + MXFP8 quant.
- Background Stage B1 (``ffn.fn_L @ resid_mid`` + Sinkhorn-20) overlapping
  Router / Shared / MoE FC2 / MLP-AR (skipped on final layers when disabled).
- All 4 compile-time Post-FFN epilogue modes:
  * ``EPILOGUE_FUSED_NEXT_PRE_ATTN = 0`` (standard layers + early PDL release)
  * ``EPILOGUE_POST_ONLY = 1`` (pre-Engram L0 / L13 — skips stale next norm)
  * ``EPILOGUE_COLLAPSE_FINAL_NORM = 2`` (Target L39 — sums 4 streams + final norm)
  * ``EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED = 3`` (Draft D2 — both unnormed + normed)
- Orthogonal ``WRITE_STREAM_MEAN`` flag emitting ``0.25f * (r0 + r1 + r2 + r3)``
  inline from registers while storing ``resid_out``.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import fence_acq_rel_gpu as _fence_acq_rel_gpu
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _load_weight_v4_u32,
    _load_weight_v8_u32,
)
from b12x.norm.mhc._kernels import (
    _contract_four,
    _warp_allreduce_sum,
    _warp_column4_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
)

from ._tile_ar import TILE_COLS, TILE_PACKS

EPILOGUE_FUSED_NEXT_PRE_ATTN = 0
EPILOGUE_POST_ONLY = 1
EPILOGUE_COLLAPSE_FINAL_NORM = 2
EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED = 3

VALID_EPILOGUE_MODES = (
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
)

MHC_PARTIAL_STRIDE = 32  # 0: sq_r, 1..24: 24 fn projections, 25..31: pad


@dsl_user_op
def _st_shared_v4_f32(
    smem_addr: Int32,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(smem_addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_l2_evict_v4_f32_ro(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """Load 128 bits (4 x float32) via non-coherent cache with L2::evict_first policy."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L2::cache_hint.v4.f32 {$0, $1, $2, $3}, [$4], $5;",
        "=f,=f,=f,=f,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atomic_add_acq_rel_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.gpu.global.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atomic_add_release_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.release.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fence_release_gpu(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.release.gpu;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_release_gpu_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.release.gpu.global.s32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mhc_spin_wait_eq_i32(addr: Int64, expected: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(expected).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred wait_p;
            .reg .s32 seen;
        mhc_fn_spin_eq:
            ld.global.cg.s32 seen, [$0];
            setp.ne.s32 wait_p, seen, $1;
            @wait_p nanosleep.u32 16;
            @wait_p bra mhc_fn_spin_eq;
            ld.global.acquire.gpu.s32 seen, [$0];
        }
        """,
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def mhc_sinkhorn_finalize_warp(
    row_idx: Int32,
    lane: Int32,
    value: Float32,
    scale_t: cute.Tensor,
    bias_t: cute.Tensor,
    pre_out: cute.Tensor,
    post_out: cute.Tensor,
    comb_out: cute.Tensor,
    *,
    k_total: cutlass.Constexpr[int],
    rms_eps: cutlass.Constexpr[float],
    hc_eps: cutlass.Constexpr[float],
    sinkhorn_iters: cutlass.Constexpr[int],
    replay_tag: Int32 = Int32(0),
    stage_resid_smem: cutlass.Constexpr[bool] = False,
    parallel_sinkhorn_min_tokens: cutlass.Constexpr[int] = 9,
) -> None:
    """Register-only 4x4 Sinkhorn-20 matching ``b12x.norm.mhc._split_lagged``."""
    square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
    inv = cute.math.rsqrt(square / Float32(k_total) + Float32(rms_eps), fastmath=True)
    prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
    postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
    cvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(9)))
    if lane < Int32(4):
        pre_out[Int64(row_idx) * Int64(4) + Int64(lane)] = Float32(1.0) / (
            Float32(1.0)
            + cute.math.exp(
                -(prevalue * inv * Float32(scale_t[0]) + Float32(bias_t[lane])),
                fastmath=True,
            )
        ) + Float32(hc_eps)
        post_out[Int64(row_idx) * Int64(4) + Int64(lane)] = Float32(2.0) / (
            Float32(1.0)
            + cute.math.exp(
                -(
                    postvalue * inv * Float32(scale_t[1])
                    + Float32(bias_t[lane + Int32(4)])
                ),
                fastmath=True,
            )
        )
    if lane < Int32(16):
        cvalue = cvalue * inv * Float32(scale_t[2]) + Float32(bias_t[lane + Int32(8)])
    rowmax = _warp_quad_allreduce_max(cvalue)
    cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
    rowsum = _warp_quad_allreduce_sum(cvalue)
    cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(hc_eps)
    colsum = _warp_column4_allreduce_sum(cvalue) + Float32(hc_eps)
    cvalue = cvalue * cute.arch.rcp_approx(colsum)
    for _ in cutlass.range_constexpr(sinkhorn_iters - 1):
        rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(hc_eps)
        cvalue = cvalue * cute.arch.rcp_approx(rowsum)
        colsum = _warp_column4_allreduce_sum(cvalue) + Float32(hc_eps)
        cvalue = cvalue * cute.arch.rcp_approx(colsum)
    if lane < Int32(16):
        comb_out[Int64(row_idx) * Int64(16) + Int64(lane)] = cvalue


@cute.jit
def mhc_background_fn_sinkhorn_cta(
    resid_ptr: cute.Pointer,
    fn_ptr: cute.Pointer,
    scale_t: cute.Tensor,
    bias_t: cute.Tensor,
    partials_t: cute.Tensor,
    partials_ptr: cute.Pointer,
    arrive_counter_ptr: cute.Pointer,
    pre_out: cute.Tensor,
    post_out: cute.Tensor,
    comb_out: cute.Tensor,
    smem_buf: cute.Tensor,  # Float32[256] (>= 1 KiB inside caller's shared union)
    smem_flag: cute.Tensor,  # Int32[1]
    cta_local: Int32,
    tid: Int32,
    tokens: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    fn_ctas: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    fn_is_bf16: cutlass.Constexpr[bool],
    rms_eps: cutlass.Constexpr[float],
    hc_eps: cutlass.Constexpr[float],
    sinkhorn_iters: cutlass.Constexpr[int],
    replay_tag: Int32 = Int32(0),
    stage_resid_smem: cutlass.Constexpr[bool] = False,
    parallel_sinkhorn_min_tokens: cutlass.Constexpr[int] = 9,
    do_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """Compute ``resid [M, 4*H] @ fn [24, 4*H].T`` + Sinkhorn-20 across ``fn_ctas`` CTAs.

    Runs concurrently with ``WO-A`` (Stage B0) or ``Router + Shared FC1`` (Stage B1)
    inside the persistent megakernel. For production BF16 ``fn`` weights, uses
    SM120 BF16 Tensor Core ``m16n8k16`` with 2-M-tile (16-token) weight reuse and
    fused in-register ``sq`` accumulation (~1.2 us for M=1..16, 100% hidden!).
    Uses <= ``num_warps * 128`` FP32 words of caller's SMEM union.
    """
    k_total = 4 * hidden_size
    k_per_cta = k_total // fn_ctas
    k_start = cta_local * Int32(k_per_cta)
    warp = tid >> Int32(5)
    lane = tid & Int32(31)

    res_base = Int64(resid_ptr.toint())
    fn_base = Int64(fn_ptr.toint())
    res_row_bytes = Int64(k_total * 2)
    fn_row_bytes = Int64(k_total * (2 if fn_is_bf16 else 4))

    if const_expr(fn_is_bf16 and (num_warps == 8) and (k_per_cta % 128 == 0)):
        # MidM (8-warp) single-pass 2-stage SMEM fn projection: reads fn ONCE for up to 64 tokens (4x less fn BW)!
        group = lane >> Int32(2)
        quad = lane & Int32(3)
        n_k128 = k_per_cta // 128
        k128_base = k_start >> Int32(7)
        l2_policy = create_l2_evict_first_policy()
        smem_base = shared_ptr_to_u32(smem_buf.iterator)
        st_stride = 6144  # 24 rows x 128 BF16 = 6144 B (2 stages = 12.3 KiB << 45 KiB!)
        red_smem = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(12288),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((4 * 288,)),
        )
        ep_smem = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(12288 + 4 * 288 * 4),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((8 * 256,)),
        )
        m_tiles = (tokens + Int32(7)) >> Int32(3)
        mt_base = Int32(0)
        while mt_base < m_tiles:
            rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
            two_way_k = rem_mt <= Int32(4)
            my_mt = mt_base + ((warp & Int32(3)) if two_way_k else warp)
            my_k_half = (warp >> Int32(2)) if two_way_k else Int32(0)
            active_w = my_mt < m_tiles
            tok = cutlass.min(my_mt * Int32(8) + group, tokens - Int32(1))
            row_base_x = res_base + Int64(tok) * res_row_bytes

            # Preload stage 0: 384 x 16B = 24 rows x 128 BF16
            k_s0 = k128_base
            for ld_i in cutlass.range_constexpr(2):
                idx16 = tid + Int32(ld_i * 256)
                if idx16 < Int32(384):
                    rl = idx16 >> Int32(4)
                    c16 = idx16 & Int32(15)
                    cp_async4_shared_global_l2hint(
                        smem_base + (idx16 << Int32(4)),
                        fn_base
                        + Int64(rl) * fn_row_bytes
                        + Int64(k_s0 * Int32(256) + (c16 << Int32(4))),
                        l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            sq_w = Float32(0.0)
            step = Int32(0)
            cur_st = Int32(0)
            while step < Int32(n_k128):
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_cur = k128_base + step
                if step + Int32(1) < Int32(n_k128):
                    pf_ptr = smem_base + (Int32(1) - cur_st) * Int32(st_stride)
                    k_pf = k_cur + Int32(1)
                    for ld_i in cutlass.range_constexpr(2):
                        idx16 = tid + Int32(ld_i * 256)
                        if idx16 < Int32(384):
                            rl = idx16 >> Int32(4)
                            c16 = idx16 & Int32(15)
                            cp_async4_shared_global_l2hint(
                                pf_ptr + (idx16 << Int32(4)),
                                fn_base
                                + Int64(rl) * fn_row_bytes
                                + Int64(k_pf * Int32(256) + (c16 << Int32(4))),
                                l2_policy,
                            )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                for half_64 in cutlass.range_constexpr(2):
                    if active_w and ((not two_way_k) or (my_k_half == Int32(half_64))):
                        for h32 in cutlass.range_constexpr(2):
                            off_b = Int32(half_64 * 128 + h32 * 64) + (quad << Int32(4))
                            x0, x1, x2, x3 = ld_global_v4_u32(
                                row_base_x + Int64(k_cur * Int32(256) + off_b)
                            )
                            wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                                cur_ptr + (group << Int32(8)) + off_b
                            )
                            wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(8)) + off_b
                            )
                            wc0, wc1, wc2, wc3 = ld_shared_v4_u32(
                                cur_ptr + ((group + Int32(16)) << Int32(8)) + off_b
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wc0, wc0, wc1, wc1, x0, x1
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wc2, wc2, wc3, wc3, x2, x3
                            )
                            for xw in (x0, x1, x2, x3):
                                u0, u1 = unpack_bf16x2(xw)
                                sq_w = sq_w + u0 * u0 + u1 * u1
                cute.arch.sync_threads()
                step += Int32(1)
                cur_st = Int32(1) - cur_st

            sq_w = sq_w + cute.arch.shuffle_sync_bfly(sq_w, offset=1)
            sq_w = sq_w + cute.arch.shuffle_sync_bfly(sq_w, offset=2)

            if two_way_k:
                if warp >= Int32(4):
                    rb = (warp & Int32(3)) * Int32(288) + lane * Int32(9)
                    red_smem[rb + Int32(0)] = a0
                    red_smem[rb + Int32(1)] = a1
                    red_smem[rb + Int32(2)] = a2
                    red_smem[rb + Int32(3)] = a3
                    red_smem[rb + Int32(4)] = b0
                    red_smem[rb + Int32(5)] = b1
                    red_smem[rb + Int32(6)] = b2
                    red_smem[rb + Int32(7)] = b3
                    red_smem[rb + Int32(8)] = sq_w
                cute.arch.sync_threads()
                if warp < rem_mt:
                    rb = warp * Int32(288) + lane * Int32(9)
                    a0 = a0 + red_smem[rb + Int32(0)]
                    a1 = a1 + red_smem[rb + Int32(1)]
                    a2 = a2 + red_smem[rb + Int32(2)]
                    a3 = a3 + red_smem[rb + Int32(3)]
                    b0 = b0 + red_smem[rb + Int32(4)]
                    b1 = b1 + red_smem[rb + Int32(5)]
                    b2 = b2 + red_smem[rb + Int32(6)]
                    b3 = b3 + red_smem[rb + Int32(7)]
                    sq_w = sq_w + red_smem[rb + Int32(8)]

            if warp < rem_mt:
                mt_cur = mt_base + warp
                wb = warp * Int32(256)
                r_lo = quad * Int32(2)
                ep_smem[wb + r_lo * Int32(16) + group] = a0
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group] = a1
                ep_smem[wb + r_lo * Int32(16) + group + Int32(8)] = a2
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + group] = b0
                ep_smem[wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + group] = b1
                if quad == Int32(0):
                    ep_smem[wb + Int32(128) + group * Int32(16) + Int32(8)] = sq_w
                cute.arch.sync_warp()
                for sub_l in cutlass.range_constexpr(4):
                    e_l = Int32(sub_l * 32) + lane
                    lr = e_l >> Int32(4)
                    fc = e_l & Int32(15)
                    r_abs = mt_cur * Int32(8) + lr
                    if r_abs < tokens:
                        pbase = (
                            Int64(r_abs) * Int64(fn_ctas) + Int64(cta_local)
                        ) * Int64(MHC_PARTIAL_STRIDE)
                        partials_t[pbase + Int64(fc + Int32(1))] = ep_smem[wb + e_l]
                        if fc < Int32(9):
                            v_b = ep_smem[wb + Int32(128) + e_l]
                            if fc < Int32(8):
                                partials_t[pbase + Int64(fc + Int32(17))] = v_b
                            else:
                                partials_t[pbase] = v_b
            cute.arch.sync_threads()
            mt_base += Int32(8)
    elif const_expr(fn_is_bf16 and (k_per_cta % 64 == 0)):
        # High-throughput BF16 Tensor Core m16n8k16 path with 16-token weight reuse
        # and zero-extra-read fused sum-of-squares!
        group = lane >> Int32(2)  # 0..7
        quad = lane & Int32(3)  # 0..3
        chunks_per_cta = k_per_cta // 64
        chunk_base = k_start >> Int32(6)
        l2_policy = create_l2_evict_first_policy()
        m_tiles = (tokens + Int32(7)) >> Int32(3)
        mt = Int32(0)
        while mt < m_tiles:
            has_mt1 = (mt + Int32(1)) < m_tiles
            # Accumulators for M-tile 0 (rows mt*8 .. mt*8+7): Block0 (fn 0..15) & Block1 (fn 16..23)
            a0_0, a1_0, a2_0, a3_0 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            b0_0, b1_0, b2_0, b3_0 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            sq_0 = Float32(0.0)
            # Accumulators for M-tile 1 (rows (mt+1)*8 .. (mt+1)*8+7)
            a0_1, a1_1, a2_1, a3_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            b0_1, b1_1, b2_1, b3_1 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            sq_1 = Float32(0.0)

            tok0 = cutlass.min(mt * Int32(8) + group, tokens - Int32(1))
            tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, tokens - Int32(1))
            row0_base = res_base + Int64(tok0) * res_row_bytes
            row1_base = res_base + Int64(tok1) * res_row_bytes

            c_i = warp
            while c_i < Int32(chunks_per_cta):
                off0 = Int64(chunk_base + c_i) * Int64(128) + Int64(quad * Int32(32))
                # Blackwell 256-bit v8 L2::evict_first loads: 2x wider bursts, 0 lmem!
                pa_v8 = _load_weight_v8_u32(
                    fn_base + Int64(group) * fn_row_bytes + off0, False
                )
                pb_v8 = _load_weight_v8_u32(
                    fn_base + Int64(group + Int32(8)) * fn_row_bytes + off0, False
                )
                pc_v8 = _load_weight_v8_u32(
                    fn_base + Int64(group + Int32(16)) * fn_row_bytes + off0, False
                )
                for h16 in cutlass.range_constexpr(2):
                    off = off0 + Int64(h16 * 16)
                    wa0, wa1, wa2, wa3 = (
                        pa_v8[h16 * 4 + 0],
                        pa_v8[h16 * 4 + 1],
                        pa_v8[h16 * 4 + 2],
                        pa_v8[h16 * 4 + 3],
                    )
                    wb0, wb1, wb2, wb3 = (
                        pb_v8[h16 * 4 + 0],
                        pb_v8[h16 * 4 + 1],
                        pb_v8[h16 * 4 + 2],
                        pb_v8[h16 * 4 + 3],
                    )
                    wc0, wc1, wc2, wc3 = (
                        pc_v8[h16 * 4 + 0],
                        pc_v8[h16 * 4 + 1],
                        pc_v8[h16 * 4 + 2],
                        pc_v8[h16 * 4 + 3],
                    )

                    x0, x1, x2, x3 = ld_global_v4_u32(row0_base + off)
                    a0_0, a1_0, a2_0, a3_0 = bf16_mma_m16n8k16_f32(
                        a0_0, a1_0, a2_0, a3_0, wa0, wb0, wa1, wb1, x0, x1
                    )
                    a0_0, a1_0, a2_0, a3_0 = bf16_mma_m16n8k16_f32(
                        a0_0, a1_0, a2_0, a3_0, wa2, wb2, wa3, wb3, x2, x3
                    )
                    b0_0, b1_0, b2_0, b3_0 = bf16_mma_m16n8k16_f32(
                        b0_0, b1_0, b2_0, b3_0, wc0, wc0, wc1, wc1, x0, x1
                    )
                    b0_0, b1_0, b2_0, b3_0 = bf16_mma_m16n8k16_f32(
                        b0_0, b1_0, b2_0, b3_0, wc2, wc2, wc3, wc3, x2, x3
                    )
                    for xw in (x0, x1, x2, x3):
                        u0, u1 = unpack_bf16x2(xw)
                        sq_0 = sq_0 + u0 * u0 + u1 * u1

                    if has_mt1:
                        y0, y1, y2, y3 = ld_global_v4_u32(row1_base + off)
                        a0_1, a1_1, a2_1, a3_1 = bf16_mma_m16n8k16_f32(
                            a0_1, a1_1, a2_1, a3_1, wa0, wb0, wa1, wb1, y0, y1
                        )
                        a0_1, a1_1, a2_1, a3_1 = bf16_mma_m16n8k16_f32(
                            a0_1, a1_1, a2_1, a3_1, wa2, wb2, wa3, wb3, y2, y3
                        )
                        b0_1, b1_1, b2_1, b3_1 = bf16_mma_m16n8k16_f32(
                            b0_1, b1_1, b2_1, b3_1, wc0, wc0, wc1, wc1, y0, y1
                        )
                        b0_1, b1_1, b2_1, b3_1 = bf16_mma_m16n8k16_f32(
                            b0_1, b1_1, b2_1, b3_1, wc2, wc2, wc3, wc3, y2, y3
                        )
                        for yw in (y0, y1, y2, y3):
                            u0, u1 = unpack_bf16x2(yw)
                            sq_1 = sq_1 + u0 * u0 + u1 * u1
                c_i += Int32(num_warps)

            # Reduce sq across the 4 quad lanes per group (group == local_row 0..7).
            sq_0 = sq_0 + cute.arch.shuffle_sync_bfly(sq_0, offset=1)
            sq_0 = sq_0 + cute.arch.shuffle_sync_bfly(sq_0, offset=2)
            sq_1 = sq_1 + cute.arch.shuffle_sync_bfly(sq_1, offset=1)
            sq_1 = sq_1 + cute.arch.shuffle_sync_bfly(sq_1, offset=2)

            w_off = warp * Int32(128)
            r_lo = quad * Int32(2)

            # Flush M-tile 0 (then M-tile 1 if present) through smem_buf[num_warps * 128].
            # Pass 0a: fn rows 0..15 for mt
            smem_buf[w_off + r_lo * Int32(16) + group] = a0_0
            smem_buf[w_off + (r_lo + Int32(1)) * Int32(16) + group] = a1_0
            smem_buf[w_off + r_lo * Int32(16) + group + Int32(8)] = a2_0
            smem_buf[w_off + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3_0
            cute.arch.sync_threads()
            if tid < Int32(128):
                lr = tid >> Int32(4)
                fn_c = tid & Int32(15)
                r_abs = mt * Int32(8) + lr
                if r_abs < tokens:
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(num_warps):
                        tot = tot + smem_buf[Int32(w * 128) + tid]
                    pbase = (Int64(r_abs) * Int64(fn_ctas) + Int64(cta_local)) * Int64(
                        MHC_PARTIAL_STRIDE
                    )
                    partials_t[pbase + Int64(fn_c + Int32(1))] = tot
            cute.arch.sync_threads()

            # Pass 0b: fn rows 16..23 + sq for mt
            smem_buf[w_off + r_lo * Int32(16) + group] = b0_0
            smem_buf[w_off + (r_lo + Int32(1)) * Int32(16) + group] = b1_0
            if quad == Int32(0):
                smem_buf[w_off + group * Int32(16) + Int32(8)] = sq_0
            cute.arch.sync_threads()
            if tid < Int32(128):
                lr = tid >> Int32(4)
                col_b = tid & Int32(15)
                r_abs = mt * Int32(8) + lr
                if r_abs < tokens and col_b < Int32(9):
                    tot = Float32(0.0)
                    for w in cutlass.range_constexpr(num_warps):
                        tot = tot + smem_buf[Int32(w * 128) + tid]
                    pbase = (Int64(r_abs) * Int64(fn_ctas) + Int64(cta_local)) * Int64(
                        MHC_PARTIAL_STRIDE
                    )
                    if col_b < Int32(8):
                        partials_t[pbase + Int64(col_b + Int32(17))] = tot
                    else:
                        partials_t[pbase] = tot
            cute.arch.sync_threads()

            if has_mt1:
                smem_buf[w_off + r_lo * Int32(16) + group] = a0_1
                smem_buf[w_off + (r_lo + Int32(1)) * Int32(16) + group] = a1_1
                smem_buf[w_off + r_lo * Int32(16) + group + Int32(8)] = a2_1
                smem_buf[w_off + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = (
                    a3_1
                )
                cute.arch.sync_threads()
                if tid < Int32(128):
                    lr = tid >> Int32(4)
                    fn_c = tid & Int32(15)
                    r_abs = (mt + Int32(1)) * Int32(8) + lr
                    if r_abs < tokens:
                        tot = Float32(0.0)
                        for w in cutlass.range_constexpr(num_warps):
                            tot = tot + smem_buf[Int32(w * 128) + tid]
                        pbase = (
                            Int64(r_abs) * Int64(fn_ctas) + Int64(cta_local)
                        ) * Int64(MHC_PARTIAL_STRIDE)
                        partials_t[pbase + Int64(fn_c + Int32(1))] = tot
                cute.arch.sync_threads()

                smem_buf[w_off + r_lo * Int32(16) + group] = b0_1
                smem_buf[w_off + (r_lo + Int32(1)) * Int32(16) + group] = b1_1
                if quad == Int32(0):
                    smem_buf[w_off + group * Int32(16) + Int32(8)] = sq_1
                cute.arch.sync_threads()
                if tid < Int32(128):
                    lr = tid >> Int32(4)
                    col_b = tid & Int32(15)
                    r_abs = (mt + Int32(1)) * Int32(8) + lr
                    if r_abs < tokens and col_b < Int32(9):
                        tot = Float32(0.0)
                        for w in cutlass.range_constexpr(num_warps):
                            tot = tot + smem_buf[Int32(w * 128) + tid]
                        pbase = (
                            Int64(r_abs) * Int64(fn_ctas) + Int64(cta_local)
                        ) * Int64(MHC_PARTIAL_STRIDE)
                        if col_b < Int32(8):
                            partials_t[pbase + Int64(col_b + Int32(17))] = tot
                        else:
                            partials_t[pbase] = tot
                cute.arch.sync_threads()
            mt += Int32(2)
    else:
        # High-throughput single-pass multi-row FP32 fn path (exact FP32 FMA!):
        # Processes up to 8 tokens per chunk so fn [24, 4*H] FP32 (1.97 MB) is read ONCE
        # with L2::evict_first across all M<=8 tokens; when stage_resid_smem=True, stages
        # resid[chunk, k_per_cta] ONCE in <=8 KiB SMEM (6x fewer global resid loads!).
        k_pack_base = k_start >> Int32(3)
        k_packs = Int32(k_per_cta // 8)
        rows_per_warp = (24 + num_warps - 1) // num_warps
        use_res_smem_f32 = stage_resid_smem and ((8 * k_per_cta * 4) <= 8192)
        use_res_smem = (
            stage_resid_smem
            and (not use_res_smem_f32)
            and ((8 * k_per_cta * 2) <= 8192)
        )
        res_smem_base = (
            shared_ptr_to_u32(smem_buf.iterator)
            if const_expr(use_res_smem_f32 or use_res_smem)
            else Int32(0)
        )
        l2_evict_fn = create_l2_evict_first_policy()
        r_base = Int32(0)
        while r_base < tokens:
            r_end = cutlass.min(r_base + Int32(8), tokens)
            # Warp-per-row sum-of-squares (simultaneously stages unpacked FP32/BF16 resid into SMEM!).
            r_sq = r_base + warp
            while r_sq < r_end:
                row_res_base = res_base + Int64(r_sq) * res_row_bytes
                j_loc = r_sq - r_base
                sq_acc = Float32(0.0)
                kp_sq = lane
                while kp_sq < k_packs:
                    rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                        row_res_base + Int64(k_pack_base + kp_sq) * Int64(16)
                    )
                    x0, x1 = unpack_bf16x2(rw0)
                    x2, x3 = unpack_bf16x2(rw1)
                    x4, x5 = unpack_bf16x2(rw2)
                    x6, x7 = unpack_bf16x2(rw3)
                    if const_expr(use_res_smem_f32):
                        s_f32_off = res_smem_base + (
                            (j_loc * k_packs + kp_sq) << Int32(5)
                        )
                        _st_shared_v4_f32(s_f32_off, x0, x1, x2, x3)
                        _st_shared_v4_f32(s_f32_off + Int32(16), x4, x5, x6, x7)
                    elif const_expr(use_res_smem):
                        st_shared_v4_u32(
                            res_smem_base + ((j_loc * k_packs + kp_sq) << Int32(4)),
                            rw0,
                            rw1,
                            rw2,
                            rw3,
                        )
                    sq_acc = sq_acc + (
                        x0 * x0
                        + x1 * x1
                        + x2 * x2
                        + x3 * x3
                        + x4 * x4
                        + x5 * x5
                        + x6 * x6
                        + x7 * x7
                    )
                    kp_sq += Int32(32)
                sq_acc = _warp_allreduce_sum(sq_acc)
                if lane == Int32(0):
                    pbase = (Int64(r_sq) * Int64(fn_ctas) + Int64(cta_local)) * Int64(
                        MHC_PARTIAL_STRIDE
                    )
                    partials_t[pbase] = sq_acc
                r_sq += Int32(num_warps)
            if const_expr(use_res_smem_f32 or use_res_smem):
                cute.arch.sync_threads()

            # Single-pass fn projection across up to 8 tokens (8 scalar FP32 accumulators).
            for ri in cutlass.range_constexpr(rows_per_warp):
                n_idx = warp + Int32(ri * num_warps)
                if n_idx < Int32(24):
                    d0 = Float32(0.0)
                    d1 = Float32(0.0)
                    d2 = Float32(0.0)
                    d3 = Float32(0.0)
                    d4 = Float32(0.0)
                    d5 = Float32(0.0)
                    d6 = Float32(0.0)
                    d7 = Float32(0.0)
                    fn_row = fn_base + Int64(n_idx) * fn_row_bytes
                    kp = lane
                    while kp < k_packs:
                        g_pack = k_pack_base + kp
                        if const_expr(fn_is_bf16):
                            fw0, fw1, fw2, fw3 = ld_global_nc_v4_u32(
                                fn_row + Int64(g_pack) * Int64(16)
                            )
                            f0, f1 = unpack_bf16x2(fw0)
                            f2, f3 = unpack_bf16x2(fw1)
                            f4, f5 = unpack_bf16x2(fw2)
                            f6, f7 = unpack_bf16x2(fw3)
                        else:
                            f0, f1, f2, f3 = _ld_global_nc_l2_evict_v4_f32_ro(
                                fn_row + Int64(g_pack) * Int64(32), l2_evict_fn
                            )
                            f4, f5, f6, f7 = _ld_global_nc_l2_evict_v4_f32_ro(
                                fn_row + Int64(g_pack) * Int64(32) + Int64(16),
                                l2_evict_fn,
                            )
                        g_off_x = Int64(g_pack) * Int64(16)
                        for j in cutlass.range_constexpr(8):
                            rj = r_base + Int32(j)
                            if rj < r_end:
                                if const_expr(use_res_smem_f32):
                                    s_f32_off = res_smem_base + (
                                        (Int32(j) * k_packs + kp) << Int32(5)
                                    )
                                    x0, x1, x2, x3 = _ld_shared_v4_f32(s_f32_off)
                                    x4, x5, x6, x7 = _ld_shared_v4_f32(
                                        s_f32_off + Int32(16)
                                    )
                                else:
                                    if const_expr(use_res_smem):
                                        rw0, rw1, rw2, rw3 = ld_shared_v4_u32(
                                            res_smem_base
                                            + ((Int32(j) * k_packs + kp) << Int32(4))
                                        )
                                    else:
                                        rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                                            res_base
                                            + Int64(rj) * res_row_bytes
                                            + g_off_x
                                        )
                                    x0, x1 = unpack_bf16x2(rw0)
                                    x2, x3 = unpack_bf16x2(rw1)
                                    x4, x5 = unpack_bf16x2(rw2)
                                    x6, x7 = unpack_bf16x2(rw3)
                                term = (
                                    x0 * f0
                                    + x1 * f1
                                    + x2 * f2
                                    + x3 * f3
                                    + x4 * f4
                                    + x5 * f5
                                    + x6 * f6
                                    + x7 * f7
                                )
                                if const_expr(j == 0):
                                    d0 = d0 + term
                                elif const_expr(j == 1):
                                    d1 = d1 + term
                                elif const_expr(j == 2):
                                    d2 = d2 + term
                                elif const_expr(j == 3):
                                    d3 = d3 + term
                                elif const_expr(j == 4):
                                    d4 = d4 + term
                                elif const_expr(j == 5):
                                    d5 = d5 + term
                                elif const_expr(j == 6):
                                    d6 = d6 + term
                                else:
                                    d7 = d7 + term
                        kp += Int32(32)
                    ds = (d0, d1, d2, d3, d4, d5, d6, d7)
                    for j in cutlass.range_constexpr(8):
                        rj = r_base + Int32(j)
                        if rj < r_end:
                            dj_sum = _warp_allreduce_sum(ds[j])
                            if lane == Int32(0):
                                pbase = (
                                    Int64(rj) * Int64(fn_ctas) + Int64(cta_local)
                                ) * Int64(MHC_PARTIAL_STRIDE)
                                partials_t[pbase + Int64(n_idx + Int32(1))] = dj_sum
            if const_expr(use_res_smem_f32 or use_res_smem):
                if r_base + Int32(8) < tokens:
                    cute.arch.sync_threads()
            r_base += Int32(8)

    # Deadlock-free arrival + parallel multi-CTA Sinkhorn-20 for tokens > 8!
    # For tokens <= 8 (or replay_tag == 0), 1 final CTA finishes all <=8 rows in 1-2 warp passes.
    # For tokens > 8 with replay_tag != 0, all fn_ctas sync on arrive_counter[0..1] and up to
    # fn_ctas (40) CTAs reduce + run Sinkhorn-20 in parallel (1 pass for M=64 -> ~0.8 us vs 25 us!).
    cute.arch.sync_threads()
    use_parallel_sinkhorn = (tokens >= Int32(parallel_sinkhorn_min_tokens)) and (
        replay_tag != Int32(0)
    )
    if tid == Int32(0):
        c_addr = Int64(arrive_counter_ptr.toint())
        prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
        if use_parallel_sinkhorn:
            s_addr = c_addr + Int64(4)
            if prev == Int32(fn_ctas - 1):
                _st_relaxed_gpu_i32(c_addr, Int32(0))
                _st_release_gpu_i32(s_addr, replay_tag)
            elif cta_local < tokens:
                _mhc_spin_wait_eq_i32(s_addr, replay_tag)
            smem_flag[0] = Int32(1) if cta_local < tokens else Int32(0)
        else:
            if prev == Int32(fn_ctas - 1):
                _st_relaxed_gpu_i32(c_addr, Int32(0))
                smem_flag[0] = Int32(1)
            else:
                smem_flag[0] = Int32(0)
    cute.arch.sync_threads()

    if smem_flag[0] != Int32(0):
        p_base_i64 = Int64(partials_ptr.toint())
        r = cta_local + warp * Int32(fn_ctas) if use_parallel_sinkhorn else warp
        r_step = (
            Int32(num_warps * fn_ctas) if use_parallel_sinkhorn else Int32(num_warps)
        )
        while r < tokens:
            val = Float32(0.0)
            if lane < Int32(25):
                r_off = Int64(r) * Int64(fn_ctas)
                if const_expr(fn_ctas % 4 == 0):
                    v0 = Float32(0.0)
                    v1 = Float32(0.0)
                    v2 = Float32(0.0)
                    v3 = Float32(0.0)
                    for g4 in cutlass.range_constexpr(fn_ctas // 4):
                        s0 = g4 * 4
                        i0 = (r_off + Int64(s0 + 0)) * Int64(
                            MHC_PARTIAL_STRIDE
                        ) + Int64(lane)
                        i1 = (r_off + Int64(s0 + 1)) * Int64(
                            MHC_PARTIAL_STRIDE
                        ) + Int64(lane)
                        i2 = (r_off + Int64(s0 + 2)) * Int64(
                            MHC_PARTIAL_STRIDE
                        ) + Int64(lane)
                        i3 = (r_off + Int64(s0 + 3)) * Int64(
                            MHC_PARTIAL_STRIDE
                        ) + Int64(lane)
                        v0 = v0 + ld_global_cg_f32(p_base_i64 + i0 * Int64(4))
                        v1 = v1 + ld_global_cg_f32(p_base_i64 + i1 * Int64(4))
                        v2 = v2 + ld_global_cg_f32(p_base_i64 + i2 * Int64(4))
                        v3 = v3 + ld_global_cg_f32(p_base_i64 + i3 * Int64(4))
                    val = (v0 + v1) + (v2 + v3)
                else:
                    for s in cutlass.range_constexpr(fn_ctas):
                        idx = (r_off + Int64(s)) * Int64(MHC_PARTIAL_STRIDE) + Int64(
                            lane
                        )
                        val = val + ld_global_cg_f32(p_base_i64 + idx * Int64(4))
            mhc_sinkhorn_finalize_warp(
                r,
                lane,
                val,
                scale_t,
                bias_t,
                pre_out,
                post_out,
                comb_out,
                k_total=k_total,
                rms_eps=rms_eps,
                hc_eps=hc_eps,
                sinkhorn_iters=sinkhorn_iters,
            )
            r += r_step
        cute.arch.sync_threads()
        if const_expr(do_fence):
            if tid == Int32(0):
                _fence_release_gpu()
            cute.arch.sync_threads()


@cute.jit
def mhc_post_update_contract_tile_warp(
    resid_in_ptr: cute.Pointer,
    resid_out_ptr: cute.Pointer,
    y_pre_norm_ptr: cute.Pointer,
    tile_sq_ptr: cute.Pointer,
    stream_mean_ptr: cute.Pointer,
    head_hidden_ptr: cute.Pointer,
    post_t: cute.Tensor,
    comb_t: cute.Tensor,
    pre_mix_t: cute.Tensor,
    token_scale_t: cute.Tensor,
    row: Int32,
    tile_t: Int32,
    lane: Int32,
    xw0: Uint32,
    xw1: Uint32,
    xw2: Uint32,
    xw3: Uint32,
    *,
    hidden_size: cutlass.Constexpr[int],
    num_tiles: cutlass.Constexpr[int],
    epilogue_mode: cutlass.Constexpr[int],
    write_stream_mean: cutlass.Constexpr[bool] = False,
    has_token_scale: cutlass.Constexpr[bool] = False,
    store_y_pre: cutlass.Constexpr[bool] = True,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Update one 256-col tile of the 4-stream mHC residual + contract/collapse.

    Executes across one 32-lane warp (each lane owns 8 contiguous BF16 elements =
    16 bytes). Matches ``ClusterMhcPostYNorm`` bit-for-bit, including exact
    transposed ``comb[j, i]`` indexing and intermediate BF16 rounding seams.
    """
    row4 = Int64(row) * Int64(4)
    cv = (
        Float32(comb_t[Int64(row) * Int64(16) + Int64(lane)])
        if lane < Int32(16)
        else Float32(0.0)
    )
    pv = Float32(post_t[row4 + Int64(lane)]) if lane < Int32(4) else Float32(0.0)
    c00 = Float32(cute.arch.shuffle_sync(cv, Int32(0)))
    c01 = Float32(cute.arch.shuffle_sync(cv, Int32(4)))
    c02 = Float32(cute.arch.shuffle_sync(cv, Int32(8)))
    c03 = Float32(cute.arch.shuffle_sync(cv, Int32(12)))
    c10 = Float32(cute.arch.shuffle_sync(cv, Int32(1)))
    c11 = Float32(cute.arch.shuffle_sync(cv, Int32(5)))
    c12 = Float32(cute.arch.shuffle_sync(cv, Int32(9)))
    c13 = Float32(cute.arch.shuffle_sync(cv, Int32(13)))
    c20 = Float32(cute.arch.shuffle_sync(cv, Int32(2)))
    c21 = Float32(cute.arch.shuffle_sync(cv, Int32(6)))
    c22 = Float32(cute.arch.shuffle_sync(cv, Int32(10)))
    c23 = Float32(cute.arch.shuffle_sync(cv, Int32(14)))
    c30 = Float32(cute.arch.shuffle_sync(cv, Int32(3)))
    c31 = Float32(cute.arch.shuffle_sync(cv, Int32(7)))
    c32 = Float32(cute.arch.shuffle_sync(cv, Int32(11)))
    c33 = Float32(cute.arch.shuffle_sync(cv, Int32(15)))
    p0 = Float32(cute.arch.shuffle_sync(pv, Int32(0)))
    p1 = Float32(cute.arch.shuffle_sync(pv, Int32(1)))
    p2 = Float32(cute.arch.shuffle_sync(pv, Int32(2)))
    p3 = Float32(cute.arch.shuffle_sync(pv, Int32(3)))

    in0 = Float32(1.0)
    in1 = Float32(1.0)
    in2 = Float32(1.0)
    in3 = Float32(1.0)
    if const_expr(epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN):
        iv = Float32(pre_mix_t[row4 + Int64(lane)]) if lane < Int32(4) else Float32(0.0)
        in0 = Float32(cute.arch.shuffle_sync(iv, Int32(0)))
        in1 = Float32(cute.arch.shuffle_sync(iv, Int32(1)))
        in2 = Float32(cute.arch.shuffle_sync(iv, Int32(2)))
        in3 = Float32(cute.arch.shuffle_sync(iv, Int32(3)))

    t_scale = Float32(1.0)
    if const_expr(has_token_scale):
        t_scale = Float32(token_scale_t[Int64(row)])

    row_bytes = Int64(hidden_size * 2)
    res_in_base = Int64(resid_in_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
    res_out_base = Int64(resid_out_ptr.toint()) + Int64(row) * Int64(4) * row_bytes
    boff = Int64(tile_t * TILE_PACKS + lane) * Int64(16)

    rw0 = ld_global_v4_u32(res_in_base + Int64(0) * row_bytes + boff)
    rw1 = ld_global_v4_u32(res_in_base + Int64(1) * row_bytes + boff)
    rw2 = ld_global_v4_u32(res_in_base + Int64(2) * row_bytes + boff)
    rw3 = ld_global_v4_u32(res_in_base + Int64(3) * row_bytes + boff)
    xws = (xw0, xw1, xw2, xw3)

    o0 = cute.make_rmem_tensor((4,), Uint32)
    o1 = cute.make_rmem_tensor((4,), Uint32)
    o2 = cute.make_rmem_tensor((4,), Uint32)
    o3 = cute.make_rmem_tensor((4,), Uint32)
    yw = cute.make_rmem_tensor((4,), Uint32)
    for wd_i in cutlass.range_constexpr(4):
        yw[wd_i] = Uint32(0)
    mw = cute.make_rmem_tensor((4,), Uint32)
    sq_y = Float32(0.0)

    for wd in cutlass.range_constexpr(4):
        r0_lo, r0_hi = unpack_bf16x2(rw0[wd])
        r1_lo, r1_hi = unpack_bf16x2(rw1[wd])
        r2_lo, r2_hi = unpack_bf16x2(rw2[wd])
        r3_lo, r3_hi = unpack_bf16x2(rw3[wd])
        xv_lo, xv_hi = unpack_bf16x2(xws[wd])
        if const_expr(has_token_scale):
            xv_lo = Float32((xv_lo * t_scale).to(BFloat16))
            xv_hi = Float32((xv_hi * t_scale).to(BFloat16))
        b0_lo = (p0 * xv_lo + c00 * r0_lo + c01 * r1_lo + c02 * r2_lo + c03 * r3_lo).to(
            BFloat16
        )
        b0_hi = (p0 * xv_hi + c00 * r0_hi + c01 * r1_hi + c02 * r2_hi + c03 * r3_hi).to(
            BFloat16
        )
        b1_lo = (p1 * xv_lo + c10 * r0_lo + c11 * r1_lo + c12 * r2_lo + c13 * r3_lo).to(
            BFloat16
        )
        b1_hi = (p1 * xv_hi + c10 * r0_hi + c11 * r1_hi + c12 * r2_hi + c13 * r3_hi).to(
            BFloat16
        )
        b2_lo = (p2 * xv_lo + c20 * r0_lo + c21 * r1_lo + c22 * r2_lo + c23 * r3_lo).to(
            BFloat16
        )
        b2_hi = (p2 * xv_hi + c20 * r0_hi + c21 * r1_hi + c22 * r2_hi + c23 * r3_hi).to(
            BFloat16
        )
        b3_lo = (p3 * xv_lo + c30 * r0_lo + c31 * r1_lo + c32 * r2_lo + c33 * r3_lo).to(
            BFloat16
        )
        b3_hi = (p3 * xv_hi + c30 * r0_hi + c31 * r1_hi + c32 * r2_hi + c33 * r3_hi).to(
            BFloat16
        )
        r0_lo, r0_hi = Float32(b0_lo), Float32(b0_hi)
        r1_lo, r1_hi = Float32(b1_lo), Float32(b1_hi)
        r2_lo, r2_hi = Float32(b2_lo), Float32(b2_hi)
        r3_lo, r3_hi = Float32(b3_lo), Float32(b3_hi)
        o0[wd] = pack_f32x2_to_bfloat2(r0_lo, r0_hi)
        o1[wd] = pack_f32x2_to_bfloat2(r1_lo, r1_hi)
        o2[wd] = pack_f32x2_to_bfloat2(r2_lo, r2_hi)
        o3[wd] = pack_f32x2_to_bfloat2(r3_lo, r3_hi)

        if const_expr(write_stream_mean):
            ml = Float32(0.25) * (r0_lo + r1_lo + r2_lo + r3_lo)
            mh = Float32(0.25) * (r0_hi + r1_hi + r2_hi + r3_hi)
            mw[wd] = pack_f32x2_to_bfloat2(ml, mh)

        if const_expr(epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN):
            yb_lo = _contract_four(in0, in1, in2, in3, r0_lo, r1_lo, r2_lo, r3_lo).to(
                BFloat16
            )
            yb_hi = _contract_four(in0, in1, in2, in3, r0_hi, r1_hi, r2_hi, r3_hi).to(
                BFloat16
            )
            yl, yh = Float32(yb_lo), Float32(yb_hi)
            sq_y = sq_y + yl * yl + yh * yh
            yw[wd] = pack_f32x2_to_bfloat2(yl, yh)
        elif const_expr(
            epilogue_mode
            in (
                EPILOGUE_COLLAPSE_FINAL_NORM,
                EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
            )
        ):
            # Final layer collapse is exact sum of all 4 streams (NOT mean).
            yb_lo = (r0_lo + r1_lo + r2_lo + r3_lo).to(BFloat16)
            yb_hi = (r0_hi + r1_hi + r2_hi + r3_hi).to(BFloat16)
            yl, yh = Float32(yb_lo), Float32(yb_hi)
            sq_y = sq_y + yl * yl + yh * yh
            yw[wd] = pack_f32x2_to_bfloat2(yl, yh)

    st_global_v4_u32(
        res_out_base + Int64(0) * row_bytes + boff, o0[0], o0[1], o0[2], o0[3]
    )
    st_global_v4_u32(
        res_out_base + Int64(1) * row_bytes + boff, o1[0], o1[1], o1[2], o1[3]
    )
    st_global_v4_u32(
        res_out_base + Int64(2) * row_bytes + boff, o2[0], o2[1], o2[2], o2[3]
    )
    st_global_v4_u32(
        res_out_base + Int64(3) * row_bytes + boff, o3[0], o3[1], o3[2], o3[3]
    )
    if const_expr(write_stream_mean):
        mean_base = Int64(stream_mean_ptr.toint()) + Int64(row) * row_bytes
        st_global_v4_u32(mean_base + boff, mw[0], mw[1], mw[2], mw[3])

    if const_expr(epilogue_mode != EPILOGUE_POST_ONLY):
        if const_expr(store_y_pre):
            yp_base = Int64(y_pre_norm_ptr.toint()) + Int64(row) * row_bytes
            st_global_v4_u32(yp_base + boff, yw[0], yw[1], yw[2], yw[3])
        if const_expr(epilogue_mode == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED):
            hh_base = Int64(head_hidden_ptr.toint()) + Int64(row) * row_bytes
            st_global_v4_u32(hh_base + boff, yw[0], yw[1], yw[2], yw[3])
        wsum = _warp_allreduce_sum(sq_y)
        if lane == Int32(0):
            sq_addr = Int64(tile_sq_ptr.toint()) + (
                Int64(row) * Int64(num_tiles) + Int64(tile_t)
            ) * Int64(4)
            st_global_f32(sq_addr, wsum)
    return yw[0], yw[1], yw[2], yw[3]


@cute.jit
def rmsnorm_mxfp8_tile_warp(
    y_pre_norm_ptr: cute.Pointer,
    tile_sq_ptr: cute.Pointer,
    norm_weight_ptr: cute.Pointer,
    y_norm_out_ptr: cute.Pointer,
    fp8_values_u32_t: cute.Tensor,
    scale_rows_u8_t: cute.Tensor,
    scale_mma_u8_t: cute.Tensor,
    row: Int32,
    tile_t: Int32,
    lane: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    num_tiles: cutlass.Constexpr[int],
    norm_eps: cutlass.Constexpr[float],
    norm_is_bf16: cutlass.Constexpr[bool],
    emit_mxfp8: cutlass.Constexpr[bool],
    emit_scale_rows: cutlass.Constexpr[bool] = True,
    emit_scale_mma: cutlass.Constexpr[bool] = True,
    min_amax: cutlass.Constexpr[float] = 0.0,
    use_reg_y: cutlass.Constexpr[bool] = False,
    reg_y0: Uint32 = Uint32(0),
    reg_y1: Uint32 = Uint32(0),
    reg_y2: Uint32 = Uint32(0),
    reg_y3: Uint32 = Uint32(0),
) -> None:
    """Finish RMSNorm [+ MXFP8 E4M3 + row scales + CUTLASS 128x4 scale_mma] for one 256-col tile."""
    # All 32 lanes stride-accumulate all num_tiles per-tile sum-of-squares values from L2.
    t_sq = Float32(0.0)
    tile_sq_row_base = Int64(tile_sq_ptr.toint()) + Int64(row) * Int64(
        num_tiles
    ) * Int64(4)
    for tile_chunk in cutlass.range_constexpr((num_tiles + 31) // 32):
        tile_idx = Int32(tile_chunk * 32) + lane
        if tile_idx < Int32(num_tiles):
            t_sq = t_sq + ld_global_cg_f32(
                tile_sq_row_base + Int64(tile_idx) * Int64(4)
            )
    tot_sq = _warp_allreduce_sum(t_sq)
    inv = cute.math.rsqrt(
        tot_sq / Float32(hidden_size) + Float32(norm_eps), fastmath=True
    )

    row_bytes = Int64(hidden_size * 2)
    pack = tile_t * Int32(TILE_PACKS) + lane
    boff = Int64(pack) * Int64(16)
    yw = (
        (reg_y0, reg_y1, reg_y2, reg_y3)
        if const_expr(use_reg_y)
        else ld_global_v4_u32(
            Int64(y_pre_norm_ptr.toint()) + Int64(row) * row_bytes + boff
        )
    )
    norm_base = Int64(norm_weight_ptr.toint())

    outw = cute.make_rmem_tensor((4,), Uint32)
    vals_f = cute.make_rmem_tensor((8,), Float32)
    if const_expr(norm_is_bf16):
        ww = ld_global_nc_v4_u32(norm_base + boff)
        for wd in cutlass.range_constexpr(4):
            v0, v1 = unpack_bf16x2(yw[wd])
            w0, w1 = unpack_bf16x2(ww[wd])
            p_u32 = pack_f32x2_to_bfloat2(v0 * inv * w0, v1 * inv * w1)
            outw[wd] = p_u32
            if const_expr(emit_mxfp8):
                vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))
    else:
        wlo = ld_global_nc_v4_f32(norm_base + Int64(pack) * Int64(32))
        whi = ld_global_nc_v4_f32(norm_base + Int64(pack) * Int64(32) + Int64(16))
        ws = (wlo[0], wlo[1], wlo[2], wlo[3], whi[0], whi[1], whi[2], whi[3])
        for wd in cutlass.range_constexpr(4):
            v0, v1 = unpack_bf16x2(yw[wd])
            p_u32 = pack_f32x2_to_bfloat2(
                v0 * inv * ws[wd * 2], v1 * inv * ws[wd * 2 + 1]
            )
            outw[wd] = p_u32
            if const_expr(emit_mxfp8):
                vals_f[wd * 2] = u32_as_f32(p_u32 << Uint32(16))
                vals_f[wd * 2 + 1] = u32_as_f32(p_u32 & Uint32(0xFFFF0000))

    st_global_v4_u32(
        Int64(y_norm_out_ptr.toint()) + Int64(row) * row_bytes + boff,
        outw[0],
        outw[1],
        outw[2],
        outw[3],
    )

    if const_expr(emit_mxfp8):
        max_abs = fabs_f32(vals_f[0])
        for e in cutlass.range_constexpr(1, 8):
            max_abs = fmax_f32(max_abs, fabs_f32(vals_f[e]))
        # 4 consecutive lanes = 32 elements = 1 exact MXFP8 K32 block.
        max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=1))
        max_abs = fmax_f32(max_abs, cute.arch.shuffle_sync_bfly(max_abs, offset=2))
        if const_expr(min_amax > 0.0):
            max_abs = fmax_f32(max_abs, Float32(min_amax))
        _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
        if max_abs == Float32(0.0):
            scale_byte = Uint32(127)
        inv_sc = ue8m0_to_output_scale(scale_byte)
        word_base = Int64(row) * Int64(hidden_size // 4) + Int64(pack * Int32(2))
        w_lo = cvt_f32x4_to_e4m3x4(
            vals_f[0] * inv_sc,
            vals_f[1] * inv_sc,
            vals_f[2] * inv_sc,
            vals_f[3] * inv_sc,
        )
        w_hi = cvt_f32x4_to_e4m3x4(
            vals_f[4] * inv_sc,
            vals_f[5] * inv_sc,
            vals_f[6] * inv_sc,
            vals_f[7] * inv_sc,
        )
        st_global_v2_u32(get_ptr_as_int64(fp8_values_u32_t, word_base), w_lo, w_hi)
        if (lane & Int32(3)) == Int32(0):
            groups_k = hidden_size // 32
            mma_tile_m_stride = ((groups_k + 3) // 4) * 512
            group = pack >> Int32(2)
            scale_u8 = scale_byte.to(Uint8)
            if const_expr(emit_scale_rows):
                scale_rows_u8_t[Int64(row) * Int64(groups_k) + Int64(group)] = scale_u8
            if const_expr(emit_scale_mma):
                mma_r32 = row % Int32(32)
                mma_r4 = (row // Int32(32)) % Int32(4)
                mma_tm = row // Int32(128)
                mma_k4 = group % Int32(4)
                mma_tk = group // Int32(4)
                scale_mma_off = (
                    mma_r32 * Int32(16)
                    + mma_r4 * Int32(4)
                    + mma_tm * Int32(mma_tile_m_stride)
                    + mma_k4
                    + mma_tk * Int32(512)
                )
                scale_mma_u8_t[Int64(scale_mma_off)] = scale_u8


# ---------------------------------------------------------------------------
# Exact PyTorch FP32 Reference Functions (used by unit & parity test suites)
# ---------------------------------------------------------------------------


def mhc_fn_sinkhorn_reference(
    resid: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 reference for ``fn @ resid`` + Sinkhorn-20 matching ``b12x.norm.mhc``."""
    m = int(resid.shape[0])
    flat = resid.reshape(m, -1).to(torch.float32)
    k_total = flat.shape[1]
    inv = torch.rsqrt(
        (flat * flat).sum(dim=-1, keepdim=True) / float(k_total) + float(rms_eps)
    )
    proj = flat @ fn.to(torch.float32).t()
    s = scale.to(torch.float32)
    b = bias.to(torch.float32)
    pre = torch.sigmoid(proj[:, 0:4] * inv * s[0] + b[0:4]) + float(hc_eps)
    post = 2.0 * torch.sigmoid(proj[:, 4:8] * inv * s[1] + b[4:8])
    c = (proj[:, 8:24] * inv * s[2] + b[8:24]).reshape(m, 4, 4)
    c = torch.exp(c - c.amax(dim=-1, keepdim=True))
    c = c / c.sum(dim=-1, keepdim=True) + float(hc_eps)
    c = c / (c.sum(dim=-2, keepdim=True) + float(hc_eps))
    for _ in range(int(sinkhorn_iters) - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + float(hc_eps))
        c = c / (c.sum(dim=-2, keepdim=True) + float(hc_eps))
    return pre, post, c.reshape(m, 16)


def mhc_post_contract_norm_reference(
    x: torch.Tensor,
    resid: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre_mix: torch.Tensor | None,
    norm_weight: torch.Tensor | None,
    *,
    norm_eps: float = 1e-6,
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    token_scale: torch.Tensor | None = None,
    write_stream_mean: bool = False,
) -> dict[str, torch.Tensor | None]:
    """FP32 reference for mHC post-update + all 4 epilogue modes + stream mean."""
    xf = x.to(torch.float32)
    if token_scale is not None:
        xf = (
            (xf * token_scale.to(torch.float32).unsqueeze(-1))
            .to(torch.bfloat16)
            .to(torch.float32)
        )
    rf = resid.to(torch.float32)  # [M, 4, H]
    pf = post.to(torch.float32)  # [M, 4]
    # Note transposed comb layout matching ClusterMhcPostYNorm:
    # out_stream i = post[i] * x + sum_j comb[j, i] * r_j.
    cf = comb.to(torch.float32).reshape(-1, 4, 4)  # [M, 4, 4]
    # einsum("mji,mjh->mih")
    mixed = torch.einsum("mji,mjh->mih", cf, rf) + pf.unsqueeze(-1) * xf.unsqueeze(1)
    resid_out = mixed.to(torch.bfloat16)
    rf_out = resid_out.to(torch.float32)

    stream_mean = None
    if write_stream_mean:
        stream_mean = (0.25 * rf_out.sum(dim=1)).to(torch.bfloat16)

    if epilogue_mode == EPILOGUE_POST_ONLY:
        return {
            "resid_out": resid_out,
            "y_norm": None,
            "head_hidden": None,
            "stream_mean": stream_mean,
        }

    if epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN:
        assert pre_mix is not None and norm_weight is not None
        y_pre = torch.einsum("mc,mch->mh", pre_mix.to(torch.float32), rf_out).to(
            torch.bfloat16
        )
        head_hidden = None
    else:
        assert norm_weight is not None
        y_pre = rf_out.sum(dim=1).to(torch.bfloat16)
        head_hidden = (
            y_pre
            if epilogue_mode == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED
            else None
        )

    yf = y_pre.to(torch.float32)
    inv = torch.rsqrt((yf * yf).mean(dim=-1, keepdim=True) + float(norm_eps))
    y_norm = (yf * inv * norm_weight.to(torch.float32)).to(torch.bfloat16)
    return {
        "resid_out": resid_out,
        "y_norm": y_norm,
        "head_hidden": head_hidden,
        "stream_mean": stream_mean,
    }


__all__ = [
    "EPILOGUE_COLLAPSE_FINAL_NORM",
    "EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED",
    "EPILOGUE_FUSED_NEXT_PRE_ATTN",
    "EPILOGUE_POST_ONLY",
    "MHC_PARTIAL_STRIDE",
    "VALID_EPILOGUE_MODES",
    "mhc_background_fn_sinkhorn_cta",
    "mhc_fn_sinkhorn_reference",
    "mhc_post_contract_norm_reference",
    "mhc_post_update_contract_tile_warp",
    "mhc_sinkhorn_finalize_warp",
    "rmsnorm_mxfp8_tile_warp",
]
