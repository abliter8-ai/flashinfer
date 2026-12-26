"""SM120 MidM (8-warp, M=17..128) coalesced SMEM-X + native MXFP8 QMMA ops.

Provides:
  - ``wo_a_inv_rope_quant_mxfp8_cta``: 336-CTA fused inverse-RoPE + MXFP8 block-32 quantizer
    (matches reference ``b12x.gemm.wo_projection`` MXFP8 input quantization).
  - ``wo_a_midm_mxfp8_cta``: N32xK128 coalesced SMEM-X + SMEM-W native SM120 MXFP8 QMMA
    ``WO-A`` (1-pass for M <= 128, 8/16 float accs -> 0 LMEM spills, 64-CTA 2-split reduction).
  - ``router_midm_smem_x_n16_cta``: N16xK64 coalesced SMEM-X + SMEM-W BF16 TC Router GEMV
    (1-pass for M <= 128, 4/8 float accs -> 0 LMEM spills, 128B cache-line-isolated counters).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr

from b12x._lib.intrinsics.atomics import ld_shared_u32
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global_l2hint,
    create_l2_evict_first_policy,
    ld_global_nc_v4_f32,
    ld_global_v4_u32,
    ld_shared_v4_u32,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32, mxfp8_mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.decode._wo_router import (
    _atomic_add_acq_rel_gpu_i32,
    _fence_acq_rel_gpu,
    _ld_global_cg_v4_f32,
    _st_relaxed_gpu_i32,
    _store_mxfp8_n32_4lane,
    st_global_release_i32,
)
from b12x.gemm.blockscaled._mxfp8_tc_gemv import _f8_128x4_offset
from b12x.gemm.wo_projection._tc_gemv import _inv_rotate_bf16x2


@cute.jit
def wo_a_inv_rope_quant_mxfp8_cta(
    x_bf16_ptr: cute.Pointer,
    positions: cute.Tensor,
    cos_sin_ptr: cute.Pointer,
    x_fp8_ptr: cute.Pointer,
    x_sf_ptr: cute.Pointer,
    cta_id: Int32,
    num_ctas: Int32,
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    cos_sin_stride: Int64,
    *,
    local_groups: cutlass.Constexpr[int],
    group_width: cutlass.Constexpr[int],
    fuse_inv_rope: cutlass.Constexpr[bool],
    head_dim: cutlass.Constexpr[int] = 512,
    nope_dim: cutlass.Constexpr[int] = 448,
    rope_dim: cutlass.Constexpr[int] = 64,
) -> None:
    """Fused inverse-RoPE + MXFP8 block-32 quantization of ``attn_out`` into L2 scratch."""
    lane = tid & Int32(31)
    q4 = lane & Int32(3)
    x_base = Int64(x_bf16_ptr.toint())
    cs_base = Int64(cos_sin_ptr.toint())
    fp8_base = Int64(x_fp8_ptr.toint())
    sf_base = Int64(x_sf_ptr.toint())

    blks_per_group = group_width // 32
    half_rope = rope_dim // 2
    head_dim_is_pow2 = (head_dim & (head_dim - 1)) == 0
    row_elems = local_groups * group_width
    row_blks_full = local_groups * blks_per_group
    active_row_blks = active_wo_groups * Int32(blks_per_group)
    total_blks = rows * active_row_blks

    blk = cta_id * Int32(64) + (tid >> Int32(2))
    stride = num_ctas * Int32(64)
    while blk < total_blks:
        row = blk // active_row_blks
        in_row = blk - row * active_row_blks
        g = in_row // Int32(blks_per_group)
        b_in_g = in_row - g * Int32(blks_per_group)
        col0 = b_in_g * Int32(32) + q4 * Int32(8)
        elem_off = Int64(row) * Int64(row_elems) + Int64(g * Int32(group_width) + col0)
        w0, w1, w2, w3 = ld_global_v4_u32(x_base + elem_off * Int64(2))
        if const_expr(fuse_inv_rope):
            hd = (
                (col0 & Int32(head_dim - 1))
                if const_expr(head_dim_is_pow2)
                else (col0 % Int32(head_dim))
            )
            if hd >= Int32(nope_dim):
                cs_r = cs_base + Int64(positions[row]) * cos_sin_stride * Int64(4)
                pr = (hd - Int32(nope_dim)) >> Int32(1)
                rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(cs_r + Int64(pr) * Int64(4))
                rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                    cs_r + Int64(half_rope + pr) * Int64(4)
                )
                w0 = _inv_rotate_bf16x2(w0, rc0, rs0)
                w1 = _inv_rotate_bf16x2(w1, rc1, rs1)
                w2 = _inv_rotate_bf16x2(w2, rc2, rs2)
                w3 = _inv_rotate_bf16x2(w3, rc3, rs3)
        f0, f1 = unpack_bf16x2(w0)
        f2, f3 = unpack_bf16x2(w1)
        f4, f5 = unpack_bf16x2(w2)
        f6, f7 = unpack_bf16x2(w3)
        m0 = fmax_f32(
            fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))
        )
        m1 = fmax_f32(
            fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7))
        )
        mx = fmax_f32(m0, m1)
        mx = fmax_f32(mx, cute.arch.shuffle_sync_bfly(mx, offset=1))
        mx = fmax_f32(mx, cute.arch.shuffle_sync_bfly(mx, offset=2))
        _, sc_b = pow2_ceil_ue8m0(mx * Float32(1.0 / FLOAT8_E4M3_MAX))
        if mx == Float32(0.0):
            sc_b = Uint32(127)
        inv_s = ue8m0_to_output_scale(sc_b)
        p0 = cvt_f32x4_to_e4m3x4(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s)
        p1 = cvt_f32x4_to_e4m3x4(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s)
        st_global_v2_u32(fp8_base + elem_off, p0, p1)
        if q4 == Int32(0):
            st_global_u8(
                sf_base
                + Int64(row) * Int64(row_blks_full)
                + Int64(g * Int32(blks_per_group) + b_in_g),
                sc_b.to(Uint8),
            )
        blk += stride
    cute.arch.sync_threads()


@cute.jit
def wo_a_midm_mxfp8_cta(
    x_fp8_ptr: cute.Pointer,
    x_sf_ptr: cute.Pointer,
    w_u8_ptr: cute.Pointer,
    s_u8_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    splitk_scratch_ptr: cute.Pointer,
    splitk_flags_ptr: cute.Pointer,
    smem_base: Int32,  # >= 38,016 B (M<=64) or 42,240 B (M<=128)
    smem_flag: cute.Tensor,
    gn_tile: Int32,  # 0 .. (local_groups * rank_dim // 32) - 1
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    *,
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    group_width: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int] = 64,
    flag_stride_bytes: cutlass.Constexpr[int] = 128,
    eff_split_k: Int32 | None = None,
    emit_mxfp8_out: cutlass.Constexpr[bool] = True,
) -> None:
    """MidM (8-warp) Coalesced SMEM-X + SMEM-W N32xK128 Native SM120 MXFP8 QMMA ``WO-A``."""
    n_blocks_per_group = rank_dim // 32
    g_idx = gn_tile // Int32(n_blocks_per_group)
    if tid == Int32(0):
        smem_flag[0] = Int32(0)
    cute.arch.sync_threads()
    if g_idx < active_wo_groups:
        n_local = gn_tile - g_idx * Int32(n_blocks_per_group)
        first_n = n_local * Int32(32)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)
        n8_sf = lane & Int32(1)

        k_blocks4 = (group_width // 32 + 3) // 4
        w_group_bytes = rank_dim * group_width
        s_group_bytes = ((rank_dim + 127) // 128) * k_blocks4 * 512
        total_out_cols = local_groups * rank_dim
        x_row_bytes = Int64(local_groups * group_width)
        xs_row_bytes = Int64(local_groups * (group_width // 32))

        w_base = Int64(w_u8_ptr.toint()) + Int64(g_idx) * Int64(w_group_bytes)
        s_base = Int64(s_u8_ptr.toint()) + Int64(g_idx) * Int64(s_group_bytes)
        xf_base = Int64(x_fp8_ptr.toint()) + Int64(g_idx) * Int64(group_width)
        xs_base = Int64(x_sf_ptr.toint()) + Int64(g_idx) * Int64(group_width // 32)
        out_base = Int64(out_ptr.toint())
        out_sf_base = out_base + Int64(max_tokens * total_out_cols)
        l2_pol = create_l2_evict_first_policy()

        eff_sk = Int32(split_k) if const_expr(eff_split_k is None) else eff_split_k
        total_k128 = group_width // 128
        k_beg = (k_split * Int32(total_k128)) // eff_sk
        k_end = ((k_split + Int32(1)) * Int32(total_k128)) // eff_sk
        n_k = k_end - k_beg

        m_cap = 64 if const_expr(max_tokens <= 64) else 128
        m_per_w = 1 if const_expr(max_tokens <= 64) else 2
        n_st = 3 if const_expr(m_cap <= 64) else 2
        w_bytes = 32 * 128
        x_bytes = m_cap * 128
        ws_bytes = 32 * 4
        xs_bytes = m_cap * 4
        st_stride = w_bytes + x_bytes + ws_bytes + xs_bytes
        x_off_st = w_bytes
        ws_off_st = w_bytes + x_bytes
        xs_off_st = ws_off_st + ws_bytes
        x_chunks32 = m_cap // 32

        rl_w = tid >> Int32(3)
        cp_col16 = tid & Int32(7)
        sw_w = (rl_w << Int32(7)) + ((cp_col16 ^ (rl_w & Int32(7))) << Int32(4))
        g_sw_w = group << Int32(4)

        m_tiles = (rows + Int32(7)) >> Int32(3)
        mt0 = warp
        mt1 = warp + Int32(8)
        has_mt0 = mt0 < m_tiles
        has_mt1 = (
            (mt1 < m_tiles) if const_expr(m_per_w == 2) else cutlass.Boolean(False)
        )
        r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
        r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))
        g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
        g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

        for pre_s in cutlass.range_constexpr(n_st - 1):
            if Int32(pre_s) < n_k:
                st_ptr = smem_base + Int32(pre_s * st_stride)
                ks = k_beg + Int32(pre_s)
                k_b = ks * Int32(128)
                cp_async4_shared_global_l2hint(
                    st_ptr + sw_w,
                    w_base
                    + Int64(first_n + rl_w) * Int64(group_width)
                    + Int64(k_b + (cp_col16 << Int32(4))),
                    l2_pol,
                )
                if tid < Int32(32):
                    cp_async_u32_shared_global_l2hint(
                        st_ptr + Int32(ws_off_st) + (tid << Int32(2)),
                        s_base
                        + _f8_128x4_offset(first_n + tid, ks * Int32(4), k_blocks4),
                        l2_pol,
                    )
                for xc in cutlass.range_constexpr(x_chunks32):
                    xr = Int32(xc * 32) + rl_w
                    if xr < rows:
                        cp_async4_shared_global_l2hint(
                            st_ptr + Int32(x_off_st + xc * 4096) + sw_w,
                            xf_base
                            + Int64(xr) * x_row_bytes
                            + Int64(k_b + (cp_col16 << Int32(4))),
                            l2_pol,
                        )
                if tid < rows and tid < Int32(m_cap):
                    cp_async_u32_shared_global_l2hint(
                        st_ptr + Int32(xs_off_st) + (tid << Int32(2)),
                        xs_base + Int64(tid) * xs_row_bytes + Int64(ks * Int32(4)),
                        l2_pol,
                    )
                cute.arch.cp_async_commit_group()

        a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b00, b01, b02, b03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b10, b11, b12, b13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        step = Int32(0)
        cur_st = Int32(0)
        while step < n_k:
            cur_ptr = smem_base + cur_st * Int32(st_stride)
            pf_step = step + Int32(n_st - 1)
            pf_st = cur_st - Int32(1)
            if pf_st < Int32(0):
                pf_st = Int32(n_st - 1)
            if pf_step < n_k:
                pf_ptr = smem_base + pf_st * Int32(st_stride)
                ks = k_beg + pf_step
                k_b = ks * Int32(128)
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw_w,
                    w_base
                    + Int64(first_n + rl_w) * Int64(group_width)
                    + Int64(k_b + (cp_col16 << Int32(4))),
                    l2_pol,
                )
                if tid < Int32(32):
                    cp_async_u32_shared_global_l2hint(
                        pf_ptr + Int32(ws_off_st) + (tid << Int32(2)),
                        s_base
                        + _f8_128x4_offset(first_n + tid, ks * Int32(4), k_blocks4),
                        l2_pol,
                    )
                for xc in cutlass.range_constexpr(x_chunks32):
                    xr = Int32(xc * 32) + rl_w
                    if xr < rows:
                        cp_async4_shared_global_l2hint(
                            pf_ptr + Int32(x_off_st + xc * 4096) + sw_w,
                            xf_base
                            + Int64(xr) * x_row_bytes
                            + Int64(k_b + (cp_col16 << Int32(4))),
                            l2_pol,
                        )
                if tid < rows and tid < Int32(m_cap):
                    cp_async_u32_shared_global_l2hint(
                        pf_ptr + Int32(xs_off_st) + (tid << Int32(2)),
                        xs_base + Int64(tid) * xs_row_bytes + Int64(ks * Int32(4)),
                        l2_pol,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(n_st - 1)
            else:
                if const_expr(n_st == 3):
                    if n_k - Int32(1) - step >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                else:
                    cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if has_mt0:
                sfa0 = ld_shared_u32(
                    cur_ptr
                    + Int32(ws_off_st)
                    + ((group + n8_sf * Int32(8)) << Int32(2))
                )
                sfa1 = ld_shared_u32(
                    cur_ptr
                    + Int32(ws_off_st)
                    + ((group + Int32(16) + n8_sf * Int32(8)) << Int32(2))
                )
                sfb0 = ld_shared_u32(cur_ptr + Int32(xs_off_st) + (r_s0 << Int32(2)))
                sfb1 = (
                    ld_shared_u32(cur_ptr + Int32(xs_off_st) + (r_s1 << Int32(2)))
                    if has_mt1
                    else Uint32(0)
                )
                for kb in cutlass.range_constexpr(4):
                    sw0_w = (Int32(kb * 32) ^ g_sw_w) + (quad << Int32(2))
                    sw1_w = (Int32(kb * 32 + 16) ^ g_sw_w) + (quad << Int32(2))
                    sw0_x0 = (Int32(kb * 32) ^ g_sw_x0) + (quad << Int32(2))
                    sw1_x0 = (Int32(kb * 32 + 16) ^ g_sw_x0) + (quad << Int32(2))
                    x0_b0 = ld_shared_u32(
                        cur_ptr + Int32(x_off_st) + (r_s0 << Int32(7)) + sw0_x0
                    )
                    x0_b1 = ld_shared_u32(
                        cur_ptr + Int32(x_off_st) + (r_s0 << Int32(7)) + sw1_x0
                    )
                    wa0 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw0_w)
                    wa2 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw1_w)
                    wa1 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0_w
                    )
                    wa3 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1_w
                    )
                    a00, a01, a02, a03 = mxfp8_mma_m16n8k32_f32_e4m3(
                        a00,
                        a01,
                        a02,
                        a03,
                        wa0,
                        wa1,
                        wa2,
                        wa3,
                        x0_b0,
                        x0_b1,
                        sfa0,
                        sfb0,
                        bid_a=kb,
                        bid_b=kb,
                    )
                    x1_b0 = Uint32(0)
                    x1_b1 = Uint32(0)
                    if const_expr(m_per_w == 2):
                        if has_mt1:
                            sw0_x1 = (Int32(kb * 32) ^ g_sw_x1) + (quad << Int32(2))
                            sw1_x1 = (Int32(kb * 32 + 16) ^ g_sw_x1) + (
                                quad << Int32(2)
                            )
                            x1_b0 = ld_shared_u32(
                                cur_ptr + Int32(x_off_st) + (r_s1 << Int32(7)) + sw0_x1
                            )
                            x1_b1 = ld_shared_u32(
                                cur_ptr + Int32(x_off_st) + (r_s1 << Int32(7)) + sw1_x1
                            )
                            a10, a11, a12, a13 = mxfp8_mma_m16n8k32_f32_e4m3(
                                a10,
                                a11,
                                a12,
                                a13,
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                x1_b0,
                                x1_b1,
                                sfa0,
                                sfb1,
                                bid_a=kb,
                                bid_b=kb,
                            )
                    wb0 = ld_shared_u32(
                        cur_ptr + ((group + Int32(16)) << Int32(7)) + sw0_w
                    )
                    wb2 = ld_shared_u32(
                        cur_ptr + ((group + Int32(16)) << Int32(7)) + sw1_w
                    )
                    wb1 = ld_shared_u32(
                        cur_ptr + ((group + Int32(24)) << Int32(7)) + sw0_w
                    )
                    wb3 = ld_shared_u32(
                        cur_ptr + ((group + Int32(24)) << Int32(7)) + sw1_w
                    )
                    b00, b01, b02, b03 = mxfp8_mma_m16n8k32_f32_e4m3(
                        b00,
                        b01,
                        b02,
                        b03,
                        wb0,
                        wb1,
                        wb2,
                        wb3,
                        x0_b0,
                        x0_b1,
                        sfa1,
                        sfb0,
                        bid_a=kb,
                        bid_b=kb,
                    )
                    if const_expr(m_per_w == 2):
                        if has_mt1:
                            b10, b11, b12, b13 = mxfp8_mma_m16n8k32_f32_e4m3(
                                b10,
                                b11,
                                b12,
                                b13,
                                wb0,
                                wb1,
                                wb2,
                                wb3,
                                x1_b0,
                                x1_b1,
                                sfa1,
                                sfb1,
                                bid_a=kb,
                                bid_b=kb,
                            )
            cute.arch.sync_threads()
            step += Int32(1)
            cur_st += Int32(1)
            if cur_st == Int32(n_st):
                cur_st = Int32(0)

        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 256,)),
        )
        direct_out = (
            cutlass.Boolean(True) if const_expr(split_k == 1) else (eff_sk == Int32(1))
        )
        for mp in cutlass.range_constexpr(m_per_w):
            if has_mt0 if const_expr(mp == 0) else has_mt1:
                mt_c = mt0 if const_expr(mp == 0) else mt1
                wb = warp * Int32(256)
                r_lo = quad * Int32(2)
                ep_smem[wb + r_lo * Int32(16) + group] = (
                    a00 if const_expr(mp == 0) else a10
                )
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group] = (
                    a01 if const_expr(mp == 0) else a11
                )
                ep_smem[wb + r_lo * Int32(16) + group + Int32(8)] = (
                    a02 if const_expr(mp == 0) else a12
                )
                ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = (
                    a03 if const_expr(mp == 0) else a13
                )
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + group] = (
                    b00 if const_expr(mp == 0) else b10
                )
                ep_smem[wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + group] = (
                    b01 if const_expr(mp == 0) else b11
                )
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + group + Int32(8)] = (
                    b02 if const_expr(mp == 0) else b12
                )
                ep_smem[
                    wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                ] = b03 if const_expr(mp == 0) else b13
                cute.arch.sync_warp()
                lr = lane >> Int32(2)
                q4 = lane & Int32(3)
                sub_16 = q4 >> Int32(1)
                half_n = q4 & Int32(1)
                r_abs = mt_c * Int32(8) + lr
                if direct_out:
                    eb = wb + sub_16 * Int32(128) + lr * Int32(16) + half_n * Int32(8)
                    f0, f1, f2, f3 = (
                        ep_smem[eb],
                        ep_smem[eb + Int32(1)],
                        ep_smem[eb + Int32(2)],
                        ep_smem[eb + Int32(3)],
                    )
                    f4, f5, f6, f7 = (
                        ep_smem[eb + Int32(4)],
                        ep_smem[eb + Int32(5)],
                        ep_smem[eb + Int32(6)],
                        ep_smem[eb + Int32(7)],
                    )
                    col_n32 = g_idx * Int32(rank_dim) + first_n
                    if const_expr(emit_mxfp8_out):
                        _store_mxfp8_n32_4lane(
                            f0,
                            f1,
                            f2,
                            f3,
                            f4,
                            f5,
                            f6,
                            f7,
                            out_base,
                            out_sf_base,
                            r_abs,
                            rows,
                            total_out_cols,
                            col_n32,
                            q4,
                        )
                    else:
                        if r_abs < rows:
                            st_global_v4_u32(
                                out_base
                                + (
                                    Int64(r_abs) * Int64(total_out_cols)
                                    + Int64(col_n32 + q4 * Int32(8))
                                )
                                * Int64(2),
                                pack_f32x2_to_bfloat2(f0, f1),
                                pack_f32x2_to_bfloat2(f2, f3),
                                pack_f32x2_to_bfloat2(f4, f5),
                                pack_f32x2_to_bfloat2(f6, f7),
                            )
                else:
                    if r_abs < rows:
                        e4 = lane * Int32(4)
                        sp_base = Int64(splitk_scratch_ptr.toint()) + (
                            (Int64(gn_tile) * Int64(eff_sk) + Int64(k_split))
                            * Int64(m_tiles)
                            + Int64(mt_c)
                        ) * Int64(256 * 4)
                        st_global_v4_f32(
                            sp_base + Int64(e4) * Int64(4),
                            ep_smem[wb + e4],
                            ep_smem[wb + e4 + Int32(1)],
                            ep_smem[wb + e4 + Int32(2)],
                            ep_smem[wb + e4 + Int32(3)],
                        )
                        st_global_v4_f32(
                            sp_base + Int64(128 + e4) * Int64(4),
                            ep_smem[wb + Int32(128) + e4],
                            ep_smem[wb + Int32(128) + e4 + Int32(1)],
                            ep_smem[wb + Int32(128) + e4 + Int32(2)],
                            ep_smem[wb + Int32(128) + e4 + Int32(3)],
                        )
        cute.arch.sync_threads()

        if const_expr(split_k > 1):
            if eff_sk > Int32(1):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    f_addr = Int64(splitk_flags_ptr.toint()) + Int64(gn_tile) * Int64(
                        flag_stride_bytes
                    )
                    prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                    if prev == eff_sk - Int32(1):
                        _st_relaxed_gpu_i32(f_addr, Int32(0))
                        smem_flag[0] = Int32(1)
                    else:
                        smem_flag[0] = Int32(0)
                cute.arch.sync_threads()
                if smem_flag[0] != Int32(0):
                    tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                        gn_tile
                    ) * Int64(eff_sk) * Int64(m_tiles) * Int64(256 * 4)
                    split_stride_bytes = Int64(m_tiles) * Int64(256 * 4)
                    mt_r = warp
                    while mt_r < m_tiles:
                        lr = lane >> Int32(2)
                        q4 = lane & Int32(3)
                        sub_16 = q4 >> Int32(1)
                        half_n = q4 & Int32(1)
                        r_abs = mt_r * Int32(8) + lr
                        f0, f1, f2, f3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        f4, f5, f6, f7 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        if r_abs < rows:
                            e_off = Int64(
                                mt_r * Int32(256)
                                + sub_16 * Int32(128)
                                + lr * Int32(16)
                                + half_n * Int32(8)
                            ) * Int64(4)
                            sp = Int32(0)
                            while sp < eff_sk:
                                addr = (
                                    tile_sp_base
                                    + Int64(sp) * split_stride_bytes
                                    + e_off
                                )
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(addr)
                                v4, v5, v6, v7 = _ld_global_cg_v4_f32(addr + Int64(16))
                                f0, f1, f2, f3 = f0 + v0, f1 + v1, f2 + v2, f3 + v3
                                f4, f5, f6, f7 = f4 + v4, f5 + v5, f6 + v6, f7 + v7
                                sp += Int32(1)
                        col_n32 = g_idx * Int32(rank_dim) + first_n
                        if const_expr(emit_mxfp8_out):
                            _store_mxfp8_n32_4lane(
                                f0,
                                f1,
                                f2,
                                f3,
                                f4,
                                f5,
                                f6,
                                f7,
                                out_base,
                                out_sf_base,
                                r_abs,
                                rows,
                                total_out_cols,
                                col_n32,
                                q4,
                            )
                        else:
                            if r_abs < rows:
                                st_global_v4_u32(
                                    out_base
                                    + (
                                        Int64(r_abs) * Int64(total_out_cols)
                                        + Int64(col_n32 + q4 * Int32(8))
                                    )
                                    * Int64(2),
                                    pack_f32x2_to_bfloat2(f0, f1),
                                    pack_f32x2_to_bfloat2(f2, f3),
                                    pack_f32x2_to_bfloat2(f4, f5),
                                    pack_f32x2_to_bfloat2(f6, f7),
                                )
                        mt_r += Int32(8)
                    cute.arch.sync_threads()
            else:
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
                cute.arch.sync_threads()
        else:
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
            cute.arch.sync_threads()


@cute.jit
def router_midm_smem_x_n16_cta(
    x_ptr: cute.Pointer,
    weight_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,
    counter_ptr: cute.Pointer,
    router_logits_ptr: cute.Pointer,
    smem_base: Int32,  # >= 30,720 B (M<=64) or 36,864 B (M<=128)
    smem_flag: cute.Tensor,
    n_tile: Int32,  # 0 .. (experts // 16) - 1
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    experts: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    max_tokens: cutlass.Constexpr[int] = 64,
    signal_done: cutlass.Constexpr[bool] = True,
    expected_sense: Int32 = Int32(0),
    done_slot: cutlass.Constexpr[int] = 0,
    counter_stride_bytes: cutlass.Constexpr[int] = 128,
) -> None:
    """MidM (8-warp) Coalesced SMEM-X + SMEM-W N16xK64 BF16 Router GEMV (128B isolated counters!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n_blocks = experts // 16
    eff_done_slot = (n_blocks + 1) if const_expr(done_slot == 0) else done_slot

    first_e = n_tile * Int32(16)
    weight_base = Int64(weight_ptr.toint())
    x_base = Int64(x_ptr.toint())
    w_row_bytes = Int64(hidden_size * 2)
    x_row_bytes = Int64(hidden_size * 2)
    partials_base = Int64(partials_ptr.toint())
    logits_base = Int64(router_logits_ptr.toint())
    l2_pol = create_l2_evict_first_policy()

    total_k64 = hidden_size // 64
    k_beg = (k_split * Int32(total_k64)) // Int32(split_k)
    k_end = ((k_split + Int32(1)) * Int32(total_k64)) // Int32(split_k)
    n_k = k_end - k_beg

    m_cap = 64 if const_expr(max_tokens <= 64) else 128
    m_per_w = 1 if const_expr(max_tokens <= 64) else 2
    n_st = 3 if const_expr(m_cap <= 64) else 2
    w_bytes = 16 * 128
    x_bytes = m_cap * 128
    st_stride = w_bytes + x_bytes
    x_off_st = w_bytes
    x_chunks32 = m_cap // 32

    rl = tid >> Int32(3)
    cp_col16 = tid & Int32(7)
    sw = (rl << Int32(7)) + ((cp_col16 ^ (rl & Int32(7))) << Int32(4))
    g_sw_w = group << Int32(4)

    m_tiles = (rows + Int32(7)) >> Int32(3)
    mt0 = warp
    mt1 = warp + Int32(8)
    has_mt0 = mt0 < m_tiles
    has_mt1 = (mt1 < m_tiles) if const_expr(m_per_w == 2) else cutlass.Boolean(False)
    r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
    r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))
    g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
    g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

    for pre_s in cutlass.range_constexpr(n_st - 1):
        if Int32(pre_s) < n_k:
            st_ptr = smem_base + Int32(pre_s * st_stride)
            k_b = (k_beg + Int32(pre_s)) * Int32(128)
            if tid < Int32(128):
                cp_async4_shared_global_l2hint(
                    st_ptr + sw,
                    weight_base
                    + Int64(first_e + rl) * w_row_bytes
                    + Int64(k_b + (cp_col16 << Int32(4))),
                    l2_pol,
                )
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + rl
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        st_ptr + Int32(x_off_st + xc * 4096) + sw,
                        x_base
                        + Int64(xr) * x_row_bytes
                        + Int64(k_b + (cp_col16 << Int32(4))),
                        l2_pol,
                    )
            cute.arch.cp_async_commit_group()

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

    step = Int32(0)
    cur_st = Int32(0)
    while step < n_k:
        cur_ptr = smem_base + cur_st * Int32(st_stride)
        pf_step = step + Int32(n_st - 1)
        pf_st = cur_st - Int32(1)
        if pf_st < Int32(0):
            pf_st = Int32(n_st - 1)
        if pf_step < n_k:
            pf_ptr = smem_base + pf_st * Int32(st_stride)
            k_b = (k_beg + pf_step) * Int32(128)
            if tid < Int32(128):
                cp_async4_shared_global_l2hint(
                    pf_ptr + sw,
                    weight_base
                    + Int64(first_e + rl) * w_row_bytes
                    + Int64(k_b + (cp_col16 << Int32(4))),
                    l2_pol,
                )
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + rl
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(x_off_st + xc * 4096) + sw,
                        x_base
                        + Int64(xr) * x_row_bytes
                        + Int64(k_b + (cp_col16 << Int32(4))),
                        l2_pol,
                    )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(n_st - 1)
        else:
            if const_expr(n_st == 3):
                if n_k - Int32(1) - step >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            else:
                cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if has_mt0:
            for h32 in cutlass.range_constexpr(2):
                off_base = Int32(h32 * 64) + (quad << Int32(4))
                off_w = off_base ^ g_sw_w
                off_x0 = off_base ^ g_sw_x0
                x0_0, x0_1, x0_2, x0_3 = ld_shared_v4_u32(
                    cur_ptr + Int32(x_off_st) + (r_s0 << Int32(7)) + off_x0
                )
                wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                    cur_ptr + (group << Int32(7)) + off_w
                )
                wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                    cur_ptr + ((group + Int32(8)) << Int32(7)) + off_w
                )
                a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                    a00, a01, a02, a03, wa0, wb0, wa1, wb1, x0_0, x0_1
                )
                a00, a01, a02, a03 = bf16_mma_m16n8k16_f32(
                    a00, a01, a02, a03, wa2, wb2, wa3, wb3, x0_2, x0_3
                )
                if const_expr(m_per_w == 2):
                    if has_mt1:
                        off_x1 = off_base ^ g_sw_x1
                        x1_0, x1_1, x1_2, x1_3 = ld_shared_v4_u32(
                            cur_ptr + Int32(x_off_st) + (r_s1 << Int32(7)) + off_x1
                        )
                        a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                            a10, a11, a12, a13, wa0, wb0, wa1, wb1, x1_0, x1_1
                        )
                        a10, a11, a12, a13 = bf16_mma_m16n8k16_f32(
                            a10, a11, a12, a13, wa2, wb2, wa3, wb3, x1_2, x1_3
                        )
        cute.arch.sync_threads()
        step += Int32(1)
        cur_st += Int32(1)
        if cur_st == Int32(n_st):
            cur_st = Int32(0)

    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8 * 128,)),
    )
    for mp in cutlass.range_constexpr(m_per_w):
        if has_mt0 if const_expr(mp == 0) else has_mt1:
            mt_c = mt0 if const_expr(mp == 0) else mt1
            wb = warp * Int32(128)
            r_lo = quad * Int32(2)
            ep_smem[wb + r_lo * Int32(16) + group] = a00 if const_expr(mp == 0) else a10
            ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group] = (
                a01 if const_expr(mp == 0) else a11
            )
            ep_smem[wb + r_lo * Int32(16) + group + Int32(8)] = (
                a02 if const_expr(mp == 0) else a12
            )
            ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = (
                a03 if const_expr(mp == 0) else a13
            )
            cute.arch.sync_warp()
            lr = lane >> Int32(2)
            q4 = (lane & Int32(3)) * Int32(4)
            r_abs = mt_c * Int32(8) + lr
            if r_abs < rows:
                e4 = lane * Int32(4)
                if const_expr(split_k == 1):
                    st_global_v4_f32(
                        logits_base
                        + (Int64(r_abs) * Int64(experts) + Int64(first_e + q4))
                        * Int64(4),
                        ep_smem[wb + e4 + Int32(0)],
                        ep_smem[wb + e4 + Int32(1)],
                        ep_smem[wb + e4 + Int32(2)],
                        ep_smem[wb + e4 + Int32(3)],
                    )
                else:
                    sp_off = (
                        (Int64(n_tile) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_c)
                    ) * Int64(128)
                    st_global_v4_f32(
                        partials_base + (sp_off + Int64(e4)) * Int64(4),
                        ep_smem[wb + e4 + Int32(0)],
                        ep_smem[wb + e4 + Int32(1)],
                        ep_smem[wb + e4 + Int32(2)],
                        ep_smem[wb + e4 + Int32(3)],
                    )
    cute.arch.sync_threads()

    counter_base = Int64(counter_ptr.toint())
    if const_expr(split_k == 1):
        if const_expr(signal_done):
            if tid == Int32(0):
                fin_addr = counter_base + Int64(n_blocks) * Int64(counter_stride_bytes)
                prev = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                if prev == Int32(n_blocks - 1):
                    _st_relaxed_gpu_i32(fin_addr, Int32(0))
                    st_global_release_i32(
                        counter_base
                        + Int64(eff_done_slot) * Int64(counter_stride_bytes),
                        expected_sense,
                    )
            cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            t_addr = counter_base + Int64(n_tile) * Int64(counter_stride_bytes)
            prev_k = _atomic_add_acq_rel_gpu_i32(t_addr, Int32(1))
            if prev_k == Int32(split_k - 1):
                _st_relaxed_gpu_i32(t_addr, Int32(0))
                smem_flag[0] = Int32(1)
            else:
                smem_flag[0] = Int32(0)
        cute.arch.sync_threads()
        if smem_flag[0] != Int32(0):
            tile_sp_base = partials_base + Int64(n_tile) * Int64(split_k) * Int64(
                m_tiles
            ) * Int64(128 * 4)
            split_stride_bytes = Int64(m_tiles) * Int64(128 * 4)
            mt_r = warp
            while mt_r < m_tiles:
                lr = lane >> Int32(2)
                q4 = (lane & Int32(3)) * Int32(4)
                r_abs = mt_r * Int32(8) + lr
                if r_abs < rows:
                    s0, s1, s2, s3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    e_off = Int64(mt_r * Int32(128) + lr * Int32(16) + q4) * Int64(4)
                    sp = Int32(0)
                    while sp < Int32(split_k):
                        v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                            tile_sp_base + Int64(sp) * split_stride_bytes + e_off
                        )
                        s0, s1, s2, s3 = s0 + v0, s1 + v1, s2 + v2, s3 + v3
                        sp += Int32(1)
                    st_global_v4_f32(
                        logits_base
                        + (Int64(r_abs) * Int64(experts) + Int64(first_e + q4))
                        * Int64(4),
                        s0,
                        s1,
                        s2,
                        s3,
                    )
                mt_r += Int32(8)
            cute.arch.sync_threads()
            if const_expr(signal_done):
                if tid == Int32(0):
                    fin_addr = counter_base + Int64(n_blocks) * Int64(
                        counter_stride_bytes
                    )
                    prev_n = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                    if prev_n == Int32(n_blocks - 1):
                        _st_relaxed_gpu_i32(fin_addr, Int32(0))
                        st_global_release_i32(
                            counter_base
                            + Int64(eff_done_slot) * Int64(counter_stride_bytes),
                            expected_sense,
                        )
            cute.arch.sync_threads()


__all__ = [
    "router_midm_smem_x_n16_cta",
    "wo_a_inv_rope_quant_mxfp8_cta",
    "wo_a_midm_mxfp8_cta",
]
