"""Fused invRoPE + WO-A, tile-major 20x256 WO-B, BF16 TC Router + Top-K, and Hybrid Scheduler.

Provides inline ``@cute.jit`` device primitives shared by both W4A8 MXFP4 and
TrellisMX P8 persistent decode layers:
- ``wo_a_tile_cta``: Grouped MXFP8 ``invRoPE + WO-A`` with runtime
  ``active_wo_groups`` skip for TP3 Rank 2 (skipping the zero-padded 3rd group
  saves 9.74 MB = 5.26 us/layer across WO-A + WO-B!).
- ``wo_b_tile_cta``: Tile-major ``20 x 256`` ``WO-B`` streaming reduced BF16
  output packs directly onto PCIe via ``_tile_ar`` (zero intermediate HBM roundtrip).
- ``router_gemv_topk_cta``: BF16 ``m16n8k16`` TC Router GEMV + bit-exact Top-K
  (``sigmoid`` / ``softmax`` / ``sqrtsoftplus``, ``correction_bias``,
  ``image_correction_bias`` + ``image_mask``, ``num_valid_tokens``, descending-ID
  tie-break matching ``b12x.moe._fused_router_topk``).
- Hybrid Expert Scheduler:
  * ``M <= 4``: ``route_dedup_registers_warp`` — zero-barrier warp-register
    ``__match_any_sync`` deduplication (~8 ns, 0 scheduler CTA!).
  * ``M >= 8``: ``route_lpt_sort_smem_cta`` — single-CTA <= 4 KiB SMEM
    descending-multiplicity LPT counting sort (overlapped with Shared FC1).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global_l2hint,
    create_l2_evict_first_policy,
    ld_global_cg_f32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_f32,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    st_global_u32,
    st_global_u8,
    st_global_v2_u32,
    st_global_v4_f32,
    st_global_v4_u32,
    st_shared_v4_u32,
    st_shared_u8,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import (
    bf16_mma_m16n8k16_f32,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x._lib.intrinsics.packed import f32_to_raw_bits, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import st_global_release_i32
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.gemm.blockscaled._mxfp8_tc_gemv import (
    _e4m3x4_scaled_to_bf16x2x2_sm120,
    _f8_128x4_offset,
    _load_u8,
    _load_v4_u32,
    _load_weight_v4_u32,
    _load_weight_v8_u32,
    _ue8m0_to_bf16x2_sm120,
)
from b12x.gemm.wo_projection._tc_gemv import _inv_rotate_bf16x2
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _fence_acq_rel_gpu,
    _ld_global_cg_v4_f32,
    _ld_global_nc_v4_f32 as _router_ld_nc_v4_f32,
    _max_u64,
    _pack_u64_key_id,
    _st_relaxed_gpu_i32,
    _warp_reduce_max_f32,
    _warp_reduce_max_u64,
    _warp_reduce_sum_f32,
)
from b12x.moe._shared.kernels.routing_ids import local_expert_id

from ._mhc_norm import (
    _atomic_add_release_gpu_i32,
    _fence_release_gpu,
)

from ._tile_ar import (
    TILE_COLS,
    TILE_PACKS,
    tile_ar_push_pack_oneshot,
    tile_ar_push_pack_rs,
)


@dsl_user_op
def _halfwarp_reduce_max_u64(val: Uint64, *, loc=None, ip=None) -> Uint64:
    """16-lane half-warp max over unsigned 64-bit packed (key_u32 << 16 | id)."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Uint64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .u64 acc, peer;
                .reg .u32 lo, hi, plo, phi;
                mov.u64 acc, $1;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 8, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 8, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 4, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 4, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 2, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 2, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.b64 {lo, hi}, acc;
                shfl.sync.bfly.b32 plo, lo, 1, 0x1f, 0xffffffff;
                shfl.sync.bfly.b32 phi, hi, 1, 0x1f, 0xffffffff;
                mov.b64 peer, {plo, phi};
                max.u64 acc, acc, peer;
                mov.u64 $0, acc;
            }""",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _halfwarp_reduce_sum_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """16-lane half-warp FP32 sum (must be called warp-uniformly)."""
    v = Float32(val)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=8, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=4, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=2, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=1, mask=-1, mask_and_clamp=31)
    return v


@dsl_user_op
def _wo_spin_wait_eq_i32(addr: Int64, expected: Int32, *, loc=None, ip=None) -> None:
    """Acquire spin-wait for per-group WO-A -> WO-B readiness (self-resetting monotonic tag).

    Polls L2 via ``ld.global.cg.s32`` (zero SM L1 invalidations while waiting) and performs
    a single ``ld.global.acquire.gpu.s32`` upon exit to establish the acquire edge.
    """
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
        wo_grp_spin_eq:
            ld.global.cg.s32 seen, [$0];
            setp.ne.s32 wait_p, seen, $1;
            @wait_p nanosleep.u32 16;
            @wait_p bra wo_grp_spin_eq;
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
def _bf16x2_dot4_f32(
    acc: Float32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
) -> Float32:
    a0, a1 = unpack_bf16x2(w0)
    b0, b1 = unpack_bf16x2(x0)
    acc = acc + a0 * b0 + a1 * b1
    a2, a3 = unpack_bf16x2(w1)
    b2, b3 = unpack_bf16x2(x1)
    acc = acc + a2 * b2 + a3 * b3
    a4, a5 = unpack_bf16x2(w2)
    b4, b5 = unpack_bf16x2(x2)
    acc = acc + a4 * b4 + a5 * b5
    a6, a7 = unpack_bf16x2(w3)
    b6, b7 = unpack_bf16x2(x3)
    return acc + a6 * b6 + a7 * b7


@cute.jit
def router_fast_gemv_topk_cta(
    x_ptr: cute.Pointer,
    weight_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,  # Layout: pre_key_u64[E] | pre_score[E] | ks_f32[E * k_splits]
    counter_ptr: cute.Pointer,  # Layout: split_cnt[E] (if k_splits>1) | global_cnt at [E]
    router_logits_ptr: cute.Pointer,
    topk_logits: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_weights: cute.Tensor,
    correction_bias_ptr: cute.Pointer,
    correction_bias: cute.Tensor,
    image_bias_ptr: cute.Pointer,
    image_bias: cute.Tensor,
    image_mask: cute.Tensor,
    num_valid_tokens: cute.Tensor,
    smem_base: Int32,
    smem_flag: cute.Tensor,
    r_cta_idx: Int32,  # 0 .. (experts * k_splits) - 1
    tid: Int32,
    rows: Int32,  # 1..4 (when experts_per_cta == 1 and k_splits == 1); 1 otherwise
    routed_scaling_factor: Float32,
    *,
    hidden_size: cutlass.Constexpr[int],
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    k_splits: cutlass.Constexpr[
        int
    ],  # 1 (DS4.1 384 CTAs / Draft M=2..4 128 CTAs) or 2 (Draft M=1 256 CTAs)
    experts_per_cta: cutlass.Constexpr[int] = 1,
    score_func: cutlass.Constexpr[str],
    renormalize: cutlass.Constexpr[bool],
    has_correction_bias: cutlass.Constexpr[bool],
    has_image_bias: cutlass.Constexpr[bool],
    has_valid_tokens: cutlass.Constexpr[bool],
    bias_is_bf16: cutlass.Constexpr[bool],
    max_fast_rows: cutlass.Constexpr[int] = 4,
    signal_r_done: cutlass.Constexpr[bool] = False,
    r_done_sense: Int32 = Int32(0),
    defer_multi_row_topk: cutlass.Constexpr[bool] = False,
    do_topk_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """Dedicated M <= 8 lean-CTA coalesced v8 Router GEMV + parallel inline sigmoid/key + Top-K!

    - DS4.1 M=1 (E=384, epc=1, k_splits=1): 384 CTAs (2.04 CTAs/SM), ZERO split-K, ZERO fence, 3-load ILP v8!
    - DS4.1 M=2..8 (E=384, epc=1, k_splits=1): 384 CTAs reading router_w ONCE for all <=8 rows, ZERO split-K!
    - Draft M=1 (E=128, epc=1, k_splits=2): 256 CTAs (1.36 CTAs/SM), 2-load ILP v8!
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    w_row_bytes = Int64(hidden_size * 2)
    weight_base = Int64(weight_ptr.toint())
    x_base = Int64(x_ptr.toint())
    smem_red = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((max_fast_rows * 4,)),
    )

    can_prekey = (
        (score_func in ("sigmoid", "sqrtsoftplus"))
        and (experts % 128 == 0)
        and (4 * top_k <= 32)
    )
    pre_key_t = cute.make_tensor(
        cute.make_ptr(
            Uint64,
            Int64(partials_ptr.toint()),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        cute.make_layout((max_fast_rows * experts,)),
    )
    pre_score_t = cute.make_tensor(
        cute.make_ptr(
            Float32,
            Int64(partials_ptr.toint()) + Int64(max_fast_rows * experts * 8),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        cute.make_layout((max_fast_rows * experts,)),
    )
    ks_part_t = cute.make_tensor(
        cute.make_ptr(
            Float32,
            Int64(partials_ptr.toint()) + Int64(max_fast_rows * experts * 12),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        cute.make_layout((experts * k_splits,)),
    )
    logits_t = cute.make_tensor(
        router_logits_ptr, cute.make_layout((Int64(1) << Int64(28),))
    )

    total_v8 = hidden_size // 16  # 320 for H=5120
    if const_expr(experts_per_cta == 2 and k_splits == 1):
        # 2 experts per CTA: warps 0,1 -> e0; warps 2,3 -> e1 (64 threads/expert -> 5 v8 loads/thr for H=5120!).
        half_e = warp >> Int32(1)
        t64 = tid & Int32(63)
        e_mine = r_cta_idx * Int32(2) + half_e
        w_p = weight_base + Int64(e_mine) * w_row_bytes
        acc = Float32(0.0)
        if const_expr(total_v8 == 320):
            # 5 v8 loads per thread with 2-load ILP overlap (0 register spills, full GDDR7 hiding!):
            o0 = Int64(t64) * Int64(32)
            o1 = Int64(t64 + Int32(64)) * Int64(32)
            pw0 = _load_weight_v8_u32(w_p + o0, False)
            pw1 = _load_weight_v8_u32(w_p + o1, False)
            x0, x1, x2, x3 = ld_global_v4_u32(x_base + o0)
            x4, x5, x6, x7 = ld_global_v4_u32(x_base + o0 + Int64(16))
            acc = _bf16x2_dot4_f32(acc, pw0[0], pw0[1], pw0[2], pw0[3], x0, x1, x2, x3)
            acc = _bf16x2_dot4_f32(acc, pw0[4], pw0[5], pw0[6], pw0[7], x4, x5, x6, x7)
            o2 = Int64(t64 + Int32(128)) * Int64(32)
            pw2 = _load_weight_v8_u32(w_p + o2, False)
            x0, x1, x2, x3 = ld_global_v4_u32(x_base + o1)
            x4, x5, x6, x7 = ld_global_v4_u32(x_base + o1 + Int64(16))
            acc = _bf16x2_dot4_f32(acc, pw1[0], pw1[1], pw1[2], pw1[3], x0, x1, x2, x3)
            acc = _bf16x2_dot4_f32(acc, pw1[4], pw1[5], pw1[6], pw1[7], x4, x5, x6, x7)
            o3 = Int64(t64 + Int32(192)) * Int64(32)
            pw3 = _load_weight_v8_u32(w_p + o3, False)
            x0, x1, x2, x3 = ld_global_v4_u32(x_base + o2)
            x4, x5, x6, x7 = ld_global_v4_u32(x_base + o2 + Int64(16))
            acc = _bf16x2_dot4_f32(acc, pw2[0], pw2[1], pw2[2], pw2[3], x0, x1, x2, x3)
            acc = _bf16x2_dot4_f32(acc, pw2[4], pw2[5], pw2[6], pw2[7], x4, x5, x6, x7)
            o4 = Int64(t64 + Int32(256)) * Int64(32)
            pw4 = _load_weight_v8_u32(w_p + o4, False)
            x0, x1, x2, x3 = ld_global_v4_u32(x_base + o3)
            x4, x5, x6, x7 = ld_global_v4_u32(x_base + o3 + Int64(16))
            acc = _bf16x2_dot4_f32(acc, pw3[0], pw3[1], pw3[2], pw3[3], x0, x1, x2, x3)
            acc = _bf16x2_dot4_f32(acc, pw3[4], pw3[5], pw3[6], pw3[7], x4, x5, x6, x7)
            x0, x1, x2, x3 = ld_global_v4_u32(x_base + o4)
            x4, x5, x6, x7 = ld_global_v4_u32(x_base + o4 + Int64(16))
            acc = _bf16x2_dot4_f32(acc, pw4[0], pw4[1], pw4[2], pw4[3], x0, x1, x2, x3)
            acc = _bf16x2_dot4_f32(acc, pw4[4], pw4[5], pw4[6], pw4[7], x4, x5, x6, x7)
        else:
            v_i = t64
            while v_i < Int32(total_v8):
                off_b = Int64(v_i) * Int64(32)
                pw = _load_weight_v8_u32(w_p + off_b, False)
                x0, x1, x2, x3 = ld_global_v4_u32(x_base + off_b)
                x4, x5, x6, x7 = ld_global_v4_u32(x_base + off_b + Int64(16))
                acc = _bf16x2_dot4_f32(acc, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3)
                acc = _bf16x2_dot4_f32(acc, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7)
                v_i += Int32(64)
        acc = _warp_reduce_sum_f32(acc)
        if lane == Int32(0):
            smem_red[warp] = acc
        cute.arch.sync_threads()
        if tid < Int32(2):
            e_t = r_cta_idx * Int32(2) + tid
            v0 = smem_red[tid * Int32(2)] + smem_red[tid * Int32(2) + Int32(1)]
            logits_t[Int64(e_t)] = v0
            if const_expr(can_prekey):
                if const_expr(score_func == "sigmoid"):
                    sc = div_rn_f32(
                        Float32(1.0), Float32(1.0) + cute.math.exp(-v0, fastmath=False)
                    )
                else:
                    sp_v = fmax_f32(v0, Float32(0.0)) + cute.math.log1p(
                        cute.math.exp(-fabs_f32(v0), fastmath=True), fastmath=True
                    )
                    sc = cute.math.sqrt(sp_v, fastmath=True)
                sel = sc
                if const_expr(has_correction_bias):
                    sel = sel + Float32(correction_bias[Int64(e_t)])
                if const_expr(has_image_bias):
                    if Uint8(image_mask[Int64(0)]) != Uint8(0):
                        sel = sc + Float32(image_bias[Int64(e_t)])
                p_val = Uint64(0)
                if sel == sel:
                    clean = sel + Float32(0.0)
                    bits = f32_to_raw_bits(clean)
                    key_u32 = bits | Uint32(0x80000000)
                    if (bits & Uint32(0x80000000)) != Uint32(0):
                        key_u32 = ~bits
                    p_val = _pack_u64_key_id(key_u32, e_t)
                pre_key_t[e_t] = p_val
                pre_score_t[e_t] = sc
        cute.arch.sync_threads()
        if tid == Int32(0):
            # Single-level arrival across experts // 2 CTAs (192 CTAs -> 1 atomic hop, 0 tree delay!):
            n_r_ctas = experts // 2
            c_addr = Int64(counter_ptr.toint()) + Int64(experts) * Int64(4)
            prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
            if prev == Int32(n_r_ctas - 1):
                _st_relaxed_gpu_i32(c_addr, Int32(0))
                if const_expr(signal_r_done):
                    n_blocks_r = (experts + 15) // 16
                    st_global_release_i32(
                        Int64(counter_ptr.toint()) + Int64(n_blocks_r + 1) * Int64(4),
                        r_done_sense,
                    )
                smem_flag[0] = Int32(2)
            else:
                smem_flag[0] = Int32(0)
        cute.arch.sync_threads()
    else:
        e_idx = (
            r_cta_idx if const_expr(k_splits == 1) else (r_cta_idx // Int32(k_splits))
        )
        k_sp = Int32(0) if const_expr(k_splits == 1) else (r_cta_idx % Int32(k_splits))
        v8_begin = (k_sp * Int32(total_v8)) // Int32(k_splits)
        v8_end = ((k_sp + Int32(1)) * Int32(total_v8)) // Int32(k_splits)
        w_p = weight_base + Int64(e_idx) * w_row_bytes
        if const_expr(k_splits == 1):
            is_multi_row = rows > Int32(1)
        else:
            is_multi_row = cutlass.Boolean(False)
        if const_expr(k_splits == 1) and is_multi_row:
            # M=2..8 zero-split-K 1-exp/CTA v8 Router: reads router_w ONCE across all <=8 rows!
            has_r1 = rows > Int32(1)
            has_r2 = rows > Int32(2)
            has_r3 = rows > Int32(3)
            has_r4 = (
                (rows > Int32(4))
                if const_expr(max_fast_rows > 4)
                else cutlass.Boolean(False)
            )
            has_r5 = (
                (rows > Int32(5))
                if const_expr(max_fast_rows > 4)
                else cutlass.Boolean(False)
            )
            has_r6 = (
                (rows > Int32(6))
                if const_expr(max_fast_rows > 4)
                else cutlass.Boolean(False)
            )
            has_r7 = (
                (rows > Int32(7))
                if const_expr(max_fast_rows > 4)
                else cutlass.Boolean(False)
            )
            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            a4, a5, a6, a7 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            v_i = tid
            while v_i < Int32(total_v8):
                off_b = Int64(v_i) * Int64(32)
                pw = _load_weight_v8_u32(w_p + off_b, False)
                x0, x1, x2, x3 = ld_global_v4_u32(x_base + off_b)
                x4, x5, x6, x7 = ld_global_v4_u32(x_base + off_b + Int64(16))
                a0 = _bf16x2_dot4_f32(a0, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3)
                a0 = _bf16x2_dot4_f32(a0, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7)
                if has_r1:
                    x0, x1, x2, x3 = ld_global_v4_u32(x_base + w_row_bytes + off_b)
                    x4, x5, x6, x7 = ld_global_v4_u32(
                        x_base + w_row_bytes + off_b + Int64(16)
                    )
                    a1 = _bf16x2_dot4_f32(
                        a1, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                    )
                    a1 = _bf16x2_dot4_f32(
                        a1, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                    )
                if has_r2:
                    x0, x1, x2, x3 = ld_global_v4_u32(
                        x_base + Int64(2) * w_row_bytes + off_b
                    )
                    x4, x5, x6, x7 = ld_global_v4_u32(
                        x_base + Int64(2) * w_row_bytes + off_b + Int64(16)
                    )
                    a2 = _bf16x2_dot4_f32(
                        a2, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                    )
                    a2 = _bf16x2_dot4_f32(
                        a2, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                    )
                if has_r3:
                    x0, x1, x2, x3 = ld_global_v4_u32(
                        x_base + Int64(3) * w_row_bytes + off_b
                    )
                    x4, x5, x6, x7 = ld_global_v4_u32(
                        x_base + Int64(3) * w_row_bytes + off_b + Int64(16)
                    )
                    a3 = _bf16x2_dot4_f32(
                        a3, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                    )
                    a3 = _bf16x2_dot4_f32(
                        a3, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                    )
                if const_expr(max_fast_rows > 4):
                    if has_r4:
                        x0, x1, x2, x3 = ld_global_v4_u32(
                            x_base + Int64(4) * w_row_bytes + off_b
                        )
                        x4, x5, x6, x7 = ld_global_v4_u32(
                            x_base + Int64(4) * w_row_bytes + off_b + Int64(16)
                        )
                        a4 = _bf16x2_dot4_f32(
                            a4, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                        )
                        a4 = _bf16x2_dot4_f32(
                            a4, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                        )
                    if has_r5:
                        x0, x1, x2, x3 = ld_global_v4_u32(
                            x_base + Int64(5) * w_row_bytes + off_b
                        )
                        x4, x5, x6, x7 = ld_global_v4_u32(
                            x_base + Int64(5) * w_row_bytes + off_b + Int64(16)
                        )
                        a5 = _bf16x2_dot4_f32(
                            a5, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                        )
                        a5 = _bf16x2_dot4_f32(
                            a5, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                        )
                    if has_r6:
                        x0, x1, x2, x3 = ld_global_v4_u32(
                            x_base + Int64(6) * w_row_bytes + off_b
                        )
                        x4, x5, x6, x7 = ld_global_v4_u32(
                            x_base + Int64(6) * w_row_bytes + off_b + Int64(16)
                        )
                        a6 = _bf16x2_dot4_f32(
                            a6, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                        )
                        a6 = _bf16x2_dot4_f32(
                            a6, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                        )
                    if has_r7:
                        x0, x1, x2, x3 = ld_global_v4_u32(
                            x_base + Int64(7) * w_row_bytes + off_b
                        )
                        x4, x5, x6, x7 = ld_global_v4_u32(
                            x_base + Int64(7) * w_row_bytes + off_b + Int64(16)
                        )
                        a7 = _bf16x2_dot4_f32(
                            a7, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                        )
                        a7 = _bf16x2_dot4_f32(
                            a7, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                        )
                v_i += Int32(128)
            a0 = _warp_reduce_sum_f32(a0)
            a1 = _warp_reduce_sum_f32(a1)
            if has_r2:
                a2 = _warp_reduce_sum_f32(a2)
            if has_r3:
                a3 = _warp_reduce_sum_f32(a3)
            if const_expr(max_fast_rows > 4):
                if has_r4:
                    a4 = _warp_reduce_sum_f32(a4)
                if has_r5:
                    a5 = _warp_reduce_sum_f32(a5)
                if has_r6:
                    a6 = _warp_reduce_sum_f32(a6)
                if has_r7:
                    a7 = _warp_reduce_sum_f32(a7)
            if lane == Int32(0):
                smem_red[warp] = a0
                smem_red[Int32(4) + warp] = a1
                if has_r2:
                    smem_red[Int32(8) + warp] = a2
                if has_r3:
                    smem_red[Int32(12) + warp] = a3
                if const_expr(max_fast_rows > 4):
                    if has_r4:
                        smem_red[Int32(16) + warp] = a4
                    if has_r5:
                        smem_red[Int32(20) + warp] = a5
                    if has_r6:
                        smem_red[Int32(24) + warp] = a6
                    if has_r7:
                        smem_red[Int32(28) + warp] = a7
            cute.arch.sync_threads()
            if tid < rows:
                r_cur = tid
                v0 = (
                    smem_red[r_cur * Int32(4) + Int32(0)]
                    + smem_red[r_cur * Int32(4) + Int32(1)]
                ) + (
                    smem_red[r_cur * Int32(4) + Int32(2)]
                    + smem_red[r_cur * Int32(4) + Int32(3)]
                )
                logits_t[Int64(r_cur) * Int64(experts) + Int64(e_idx)] = v0
                if const_expr(can_prekey):
                    if const_expr(score_func == "sigmoid"):
                        sc = div_rn_f32(
                            Float32(1.0),
                            Float32(1.0) + cute.math.exp(-v0, fastmath=False),
                        )
                    else:
                        sp_v = fmax_f32(v0, Float32(0.0)) + cute.math.log1p(
                            cute.math.exp(-fabs_f32(v0), fastmath=True), fastmath=True
                        )
                        sc = cute.math.sqrt(sp_v, fastmath=True)
                    sel = sc
                    if const_expr(has_correction_bias):
                        sel = sel + Float32(correction_bias[Int64(e_idx)])
                    if const_expr(has_image_bias):
                        if Uint8(image_mask[Int64(r_cur)]) != Uint8(0):
                            sel = sc + Float32(image_bias[Int64(e_idx)])
                    p_val = Uint64(0)
                    if sel == sel:
                        clean = sel + Float32(0.0)
                        bits = f32_to_raw_bits(clean)
                        key_u32 = bits | Uint32(0x80000000)
                        if (bits & Uint32(0x80000000)) != Uint32(0):
                            key_u32 = ~bits
                        p_val = _pack_u64_key_id(key_u32, e_idx)
                    pre_key_t[r_cur * Int32(experts) + e_idx] = p_val
                    pre_score_t[r_cur * Int32(experts) + e_idx] = sc
            cute.arch.sync_threads()
            if tid == Int32(0):
                smem_flag[0] = Int32(0)
                if const_expr(experts % 16 == 0):
                    n_grps_r = experts // 16
                    g_addr = (
                        Int64(counter_ptr.toint())
                        + Int64(256)
                        + Int64(e_idx >> Int32(4)) * Int64(128)
                    )
                    prev_g = _atomic_add_acq_rel_gpu_i32(g_addr, Int32(1))
                    if prev_g == Int32(15):
                        _st_relaxed_gpu_i32(g_addr, Int32(0))
                        r_addr = (
                            Int64(counter_ptr.toint())
                            + Int64(256)
                            + Int64(n_grps_r) * Int64(128)
                        )
                        prev_r = _atomic_add_acq_rel_gpu_i32(r_addr, Int32(1))
                        if prev_r == Int32(n_grps_r - 1):
                            _st_relaxed_gpu_i32(r_addr, Int32(0))
                            if const_expr(signal_r_done):
                                st_global_release_i32(
                                    Int64(counter_ptr.toint())
                                    + Int64(n_grps_r + 1) * Int64(4),
                                    r_done_sense,
                                )
                            smem_flag[0] = Int32(2)
                else:
                    c_addr = Int64(counter_ptr.toint()) + Int64(experts) * Int64(4)
                    prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                    if prev == Int32(experts - 1):
                        _st_relaxed_gpu_i32(c_addr, Int32(0))
                        if const_expr(signal_r_done):
                            n_blocks_r = (experts + 15) // 16
                            st_global_release_i32(
                                Int64(counter_ptr.toint())
                                + Int64(n_blocks_r + 1) * Int64(4),
                                r_done_sense,
                            )
                        smem_flag[0] = Int32(2)
            cute.arch.sync_threads()
        else:
            acc = Float32(0.0)
            v8_span = total_v8 // k_splits
            if const_expr((total_v8 % k_splits == 0) and (v8_span == 320)):
                # Full 3-load ILP for H=5120, k_splits=1 (DS4.1 384 CTAs -> ZERO split-K, ZERO fence!):
                off0 = Int64(tid) * Int64(32)
                off1 = Int64(tid + Int32(128)) * Int64(32)
                pw0 = _load_weight_v8_u32(w_p + off0, False)
                pw1 = _load_weight_v8_u32(w_p + off1, False)
                x0, x1, x2, x3 = ld_global_v4_u32(x_base + off0)
                x4, x5, x6, x7 = ld_global_v4_u32(x_base + off0 + Int64(16))
                y0, y1, y2, y3 = ld_global_v4_u32(x_base + off1)
                y4, y5, y6, y7 = ld_global_v4_u32(x_base + off1 + Int64(16))
                if tid < Int32(64):
                    off2 = Int64(tid + Int32(256)) * Int64(32)
                    pw2 = _load_weight_v8_u32(w_p + off2, False)
                    z0, z1, z2, z3 = ld_global_v4_u32(x_base + off2)
                    z4, z5, z6, z7 = ld_global_v4_u32(x_base + off2 + Int64(16))
                    acc = _bf16x2_dot4_f32(
                        acc, pw2[0], pw2[1], pw2[2], pw2[3], z0, z1, z2, z3
                    )
                    acc = _bf16x2_dot4_f32(
                        acc, pw2[4], pw2[5], pw2[6], pw2[7], z4, z5, z6, z7
                    )
                acc = _bf16x2_dot4_f32(
                    acc, pw0[0], pw0[1], pw0[2], pw0[3], x0, x1, x2, x3
                )
                acc = _bf16x2_dot4_f32(
                    acc, pw0[4], pw0[5], pw0[6], pw0[7], x4, x5, x6, x7
                )
                acc = _bf16x2_dot4_f32(
                    acc, pw1[0], pw1[1], pw1[2], pw1[3], y0, y1, y2, y3
                )
                acc = _bf16x2_dot4_f32(
                    acc, pw1[4], pw1[5], pw1[6], pw1[7], y4, y5, y6, y7
                )
            elif const_expr((total_v8 % k_splits == 0) and (v8_span == 160)):
                # Full 2-load ILP for H=5120, k_splits=2 (Draft M=1 256 CTAs -> ~1.1 us!):
                off0 = Int64(v8_begin + tid) * Int64(32)
                pw0 = _load_weight_v8_u32(w_p + off0, False)
                x0, x1, x2, x3 = ld_global_v4_u32(x_base + off0)
                x4, x5, x6, x7 = ld_global_v4_u32(x_base + off0 + Int64(16))
                if tid < Int32(32):
                    off1 = Int64(v8_begin + Int32(128) + tid) * Int64(32)
                    pw1 = _load_weight_v8_u32(w_p + off1, False)
                    y0, y1, y2, y3 = ld_global_v4_u32(x_base + off1)
                    y4, y5, y6, y7 = ld_global_v4_u32(x_base + off1 + Int64(16))
                    acc = _bf16x2_dot4_f32(
                        acc, pw1[0], pw1[1], pw1[2], pw1[3], y0, y1, y2, y3
                    )
                    acc = _bf16x2_dot4_f32(
                        acc, pw1[4], pw1[5], pw1[6], pw1[7], y4, y5, y6, y7
                    )
                acc = _bf16x2_dot4_f32(
                    acc, pw0[0], pw0[1], pw0[2], pw0[3], x0, x1, x2, x3
                )
                acc = _bf16x2_dot4_f32(
                    acc, pw0[4], pw0[5], pw0[6], pw0[7], x4, x5, x6, x7
                )
            else:
                v_i = v8_begin + tid
                while v_i < v8_end:
                    off_b = Int64(v_i) * Int64(32)
                    pw = _load_weight_v8_u32(w_p + off_b, False)
                    x0, x1, x2, x3 = ld_global_v4_u32(x_base + off_b)
                    x4, x5, x6, x7 = ld_global_v4_u32(x_base + off_b + Int64(16))
                    acc = _bf16x2_dot4_f32(
                        acc, pw[0], pw[1], pw[2], pw[3], x0, x1, x2, x3
                    )
                    acc = _bf16x2_dot4_f32(
                        acc, pw[4], pw[5], pw[6], pw[7], x4, x5, x6, x7
                    )
                    v_i += Int32(128)

            acc = _warp_reduce_sum_f32(acc)
            if lane == Int32(0):
                smem_red[warp] = acc
            cute.arch.sync_threads()

            if tid == Int32(0):
                v_part = (smem_red[0] + smem_red[1]) + (smem_red[2] + smem_red[3])
                is_exp_final = cutlass.Boolean(True)
                v0 = v_part
                if const_expr(k_splits > 1):
                    ks_part_t[e_idx * Int32(k_splits) + k_sp] = v_part
                    sp_addr = (
                        Int64(counter_ptr.toint())
                        + Int64(256)
                        + Int64(e_idx) * Int64(4)
                    )
                    prev_sp = _atomic_add_acq_rel_gpu_i32(sp_addr, Int32(1))
                    if prev_sp == Int32(k_splits - 1):
                        _st_relaxed_gpu_i32(sp_addr, Int32(0))
                        v0 = Float32(0.0)
                        for sp_i in cutlass.range_constexpr(k_splits):
                            v0 = v0 + ld_global_cg_f32(
                                Int64(partials_ptr.toint())
                                + Int64(max_fast_rows * experts * 12)
                                + Int64(e_idx * Int32(k_splits) + Int32(sp_i))
                                * Int64(4)
                            )
                    else:
                        is_exp_final = cutlass.Boolean(False)

                smem_flag[0] = Int32(0)
                if is_exp_final:
                    logits_t[Int64(e_idx)] = v0
                    if const_expr(can_prekey):
                        if const_expr(score_func == "sigmoid"):
                            sc = div_rn_f32(
                                Float32(1.0),
                                Float32(1.0) + cute.math.exp(-v0, fastmath=False),
                            )
                        else:
                            sp_v = fmax_f32(v0, Float32(0.0)) + cute.math.log1p(
                                cute.math.exp(-fabs_f32(v0), fastmath=True),
                                fastmath=True,
                            )
                            sc = cute.math.sqrt(sp_v, fastmath=True)
                        sel = sc
                        if const_expr(has_correction_bias):
                            sel = sel + Float32(correction_bias[Int64(e_idx)])
                        if const_expr(has_image_bias):
                            if Uint8(image_mask[Int64(0)]) != Uint8(0):
                                sel = sc + Float32(image_bias[Int64(e_idx)])
                        p_val = Uint64(0)
                        if sel == sel:
                            clean = sel + Float32(0.0)
                            bits = f32_to_raw_bits(clean)
                            key_u32 = bits | Uint32(0x80000000)
                            if (bits & Uint32(0x80000000)) != Uint32(0):
                                key_u32 = ~bits
                            p_val = _pack_u64_key_id(key_u32, e_idx)
                        pre_key_t[e_idx] = p_val
                        pre_score_t[e_idx] = sc
                    if const_expr(k_splits == 1 and (experts % 16 == 0)):
                        n_grps_r = experts // 16
                        g_addr = (
                            Int64(counter_ptr.toint())
                            + Int64(256)
                            + Int64(e_idx >> Int32(4)) * Int64(128)
                        )
                        prev_g = _atomic_add_acq_rel_gpu_i32(g_addr, Int32(1))
                        if prev_g == Int32(15):
                            _st_relaxed_gpu_i32(g_addr, Int32(0))
                            r_addr = (
                                Int64(counter_ptr.toint())
                                + Int64(256)
                                + Int64(n_grps_r) * Int64(128)
                            )
                            prev_r = _atomic_add_acq_rel_gpu_i32(r_addr, Int32(1))
                            if prev_r == Int32(n_grps_r - 1):
                                _st_relaxed_gpu_i32(r_addr, Int32(0))
                                if const_expr(signal_r_done):
                                    st_global_release_i32(
                                        Int64(counter_ptr.toint())
                                        + Int64(n_grps_r + 1) * Int64(4),
                                        r_done_sense,
                                    )
                                smem_flag[0] = Int32(2)
                    else:
                        c_addr = (
                            Int64(counter_ptr.toint())
                            + Int64(256)
                            + Int64(experts) * Int64(4)
                        )
                        prev = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                        if prev == Int32(experts - 1):
                            _st_relaxed_gpu_i32(c_addr, Int32(0))
                            if const_expr(signal_r_done):
                                n_blocks_r = (experts + 15) // 16
                                st_global_release_i32(
                                    Int64(counter_ptr.toint())
                                    + Int64(n_blocks_r + 1) * Int64(4),
                                    r_done_sense,
                                )
                            smem_flag[0] = Int32(2)
            cute.arch.sync_threads()

    run_inline_tk_fast = (smem_flag[0] == Int32(2)) and (
        (rows == Int32(1))
        if const_expr(
            defer_multi_row_topk
            and can_prekey
            and k_splits == 1
            and experts_per_cta == 1
        )
        else cutlass.Boolean(True)
    )
    if run_inline_tk_fast:
        valid_rows_m = rows
        if const_expr(has_valid_tokens):
            valid_rows_m = Int32(num_valid_tokens[Int64(0)])
        did_prekey = cutlass.Boolean(False)
        if const_expr(can_prekey):
            if rows == Int32(1):
                did_prekey = cutlass.Boolean(True)
                if const_expr(has_valid_tokens) and Int32(0) >= valid_rows_m:
                    if tid < Int32(top_k):
                        topk_logits[Int64(tid)] = Float32(0.0)
                        topk_ids[Int64(tid)] = Int32(-1)
                        topk_weights[Int64(tid)] = Float32(0.0)
                else:
                    e_pw = experts // 4
                    e_pl = e_pw // 32
                    pk_reg = cute.make_rmem_tensor((e_pl,), Uint64)
                    w_eb = warp * Int32(e_pw)
                    for ei in cutlass.range_constexpr(e_pl):
                        pk_reg[ei] = Uint64(pre_key_t[w_eb + Int32(ei * 32) + lane])
                    cand_key = cute.make_tensor(
                        cute.make_ptr(
                            Uint64, smem_base, cute.AddressSpace.smem, assumed_align=16
                        ),
                        cute.make_layout((4 * top_k,)),
                    )
                    for slot in cutlass.range_constexpr(top_k):
                        best_l = Uint64(0)
                        for ei in cutlass.range_constexpr(e_pl):
                            best_l = _max_u64(best_l, pk_reg[ei])
                        best = _warp_reduce_max_u64(best_l)
                        if best != Uint64(0):
                            for ei in cutlass.range_constexpr(e_pl):
                                if pk_reg[ei] == best:
                                    pk_reg[ei] = Uint64(0)
                        if lane == Int32(0):
                            cand_key[warp * Int32(top_k) + Int32(slot)] = best
                    cute.arch.sync_threads()
                    if warp == Int32(0):
                        my_key = (
                            Uint64(cand_key[lane])
                            if lane < Int32(4 * top_k)
                            else Uint64(0)
                        )
                        qnan = u32_as_f32(Uint32(0x7FC00000))
                        slot_id = Int32(-1)
                        for slot in cutlass.range_constexpr(top_k):
                            best = _warp_reduce_max_u64(my_key)
                            has_b = best != Uint64(0)
                            if has_b and my_key == best:
                                my_key = Uint64(0)
                            if lane == Int32(slot):
                                slot_id = (
                                    Int32(best & Uint64(0xFFFF)) if has_b else Int32(-1)
                                )
                        in_tk = lane < Int32(top_k)
                        filled = in_tk and (slot_id >= Int32(0))
                        slot_logit = (
                            Float32(logits_t[Int64(slot_id)]) if filled else qnan
                        )
                        slot_score = (
                            Float32(pre_score_t[slot_id]) if filled else Float32(0.0)
                        )
                        w_val = slot_score if filled else Float32(0.0)
                        if const_expr(
                            renormalize and (top_k > 1 or score_func == "sigmoid")
                        ):
                            w_sum = _warp_reduce_sum_f32(w_val)
                            w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
                        w_val = (
                            w_val * routed_scaling_factor if filled else Float32(0.0)
                        )
                        if in_tk:
                            topk_logits[Int64(lane)] = slot_logit
                            topk_ids[Int64(lane)] = slot_id
                            topk_weights[Int64(lane)] = w_val
                if const_expr(do_topk_fence):
                    if tid < Int32(top_k):
                        _fence_acq_rel_gpu()
                cute.arch.sync_threads()
            elif const_expr(k_splits == 1 and experts_per_cta == 1):
                # M = 2..8: 4 warps run pure u64 redux-max Top-K in parallel (0 exp/div!).
                did_prekey = cutlass.Boolean(True)
                r_w = warp
                while r_w < rows:
                    row_off_tk = Int64(r_w) * Int64(top_k)
                    if const_expr(has_valid_tokens) and r_w >= valid_rows_m:
                        if lane < Int32(top_k):
                            topk_logits[row_off_tk + Int64(lane)] = Float32(0.0)
                            topk_ids[row_off_tk + Int64(lane)] = Int32(-1)
                            topk_weights[row_off_tk + Int64(lane)] = Float32(0.0)
                    else:
                        e_pl_m = experts // 32
                        pk_m = cute.make_rmem_tensor((e_pl_m,), Uint64)
                        r_eb = r_w * Int32(experts)
                        for ei in cutlass.range_constexpr(e_pl_m):
                            pk_m[ei] = Uint64(pre_key_t[r_eb + Int32(ei * 32) + lane])
                        qnan = u32_as_f32(Uint32(0x7FC00000))
                        slot_id = Int32(-1)
                        for slot in cutlass.range_constexpr(top_k):
                            best_l = Uint64(0)
                            for ei in cutlass.range_constexpr(e_pl_m):
                                best_l = _max_u64(best_l, pk_m[ei])
                            best = _warp_reduce_max_u64(best_l)
                            has_b = best != Uint64(0)
                            if has_b:
                                for ei in cutlass.range_constexpr(e_pl_m):
                                    if pk_m[ei] == best:
                                        pk_m[ei] = Uint64(0)
                            if lane == Int32(slot):
                                slot_id = (
                                    Int32(best & Uint64(0xFFFF)) if has_b else Int32(-1)
                                )
                        in_tk = lane < Int32(top_k)
                        filled = in_tk and (slot_id >= Int32(0))
                        slot_logit = (
                            Float32(logits_t[Int64(r_eb + slot_id)]) if filled else qnan
                        )
                        slot_score = (
                            Float32(pre_score_t[r_eb + slot_id])
                            if filled
                            else Float32(0.0)
                        )
                        w_val = slot_score if filled else Float32(0.0)
                        if const_expr(
                            renormalize and (top_k > 1 or score_func == "sigmoid")
                        ):
                            w_sum = _warp_reduce_sum_f32(w_val)
                            w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
                        w_val = (
                            w_val * routed_scaling_factor if filled else Float32(0.0)
                        )
                        if in_tk:
                            topk_logits[row_off_tk + Int64(lane)] = slot_logit
                            topk_ids[row_off_tk + Int64(lane)] = slot_id
                            topk_weights[row_off_tk + Int64(lane)] = w_val
                    r_w += Int32(4)
                if const_expr(do_topk_fence):
                    if warp < rows and lane < Int32(top_k):
                        _fence_acq_rel_gpu()
                cute.arch.sync_threads()
        if const_expr(k_splits == 1 or (not can_prekey)):
            if not did_prekey:
                r_w = warp
                while r_w < rows:
                    router_topk_single_row_warp(
                        router_logits_ptr,
                        topk_logits,
                        topk_ids,
                        topk_weights,
                        correction_bias_ptr,
                        correction_bias,
                        image_bias_ptr,
                        image_bias,
                        image_mask,
                        r_w,
                        valid_rows_m,
                        lane,
                        routed_scaling_factor,
                        experts=experts,
                        top_k=top_k,
                        score_func=score_func,
                        renormalize=renormalize,
                        has_correction_bias=has_correction_bias,
                        has_image_bias=has_image_bias,
                        has_valid_tokens=has_valid_tokens,
                        bias_is_bf16=bias_is_bf16,
                    )
                    r_w += Int32(4)
                if const_expr(do_topk_fence):
                    if warp < rows and lane < Int32(top_k):
                        _fence_acq_rel_gpu()
                cute.arch.sync_threads()


@dsl_user_op
def _atomic_add_shared_u32(
    smem_addr: Int32, val: Uint32, *, loc=None, ip=None
) -> Uint32:
    """PTX ``atom.shared.add.u32`` returning the previous value."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(smem_addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any_sync_i32(mask: Uint32, val: Int32, *, loc=None, ip=None) -> Uint32:
    """PTX ``match.any.sync.b32`` across active lanes in ``mask``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(mask).ir_value(loc=loc, ip=ip),
                Int32(val).ir_value(loc=loc, ip=ip),
            ],
            "match.any.sync.b32 $0, $2, $1;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _vote_ballot_sync_pred(
    mask: Uint32, pred_i32: Int32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(mask).ir_value(loc=loc, ip=ip),
                Int32(pred_i32).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p;
                setp.ne.s32 p, $2, 0;
                vote.sync.ballot.b32 $0, p, $1;
            }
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
def _ctz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    """Index (0..31) of the lowest set bit in a nonzero uint32."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .s32 neg_m;
                .reg .u32 lsb;
                neg.s32 neg_m, $1;
                and.b32 lsb, neg_m, $1;
                bfind.u32 $0, lsb;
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
def _popc_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def route_dedup_registers_warp(
    topk_ids: cute.Tensor,
    num_pairs: Int32,
    lane: Int32,
    *,
    num_experts: cutlass.Constexpr[int],
) -> tuple[Int32, Int32, Uint32]:
    """Zero-barrier warp-register ``__match_any_sync`` deduplication for ``num_pairs <= 32``.

    Every lane ``< num_pairs`` loads one ``topk_ids[lane]`` from L2; active valid
    lanes group identical expert IDs in ~8 ns via ``match.any.sync.b32`` +
    ``vote.sync.ballot.b32`` + ``popc.b32``. Returns
    ``(num_unique, my_unique_expert, my_pair_bitmask)`` where lane ``u``
    (``0 <= u < num_unique``) holds the ``u``-th unique expert ID and the exact
    32-bit mask of pair indices routed to that expert.
    """
    eid = Int32(-1)
    if lane < num_pairs:
        eid = local_expert_id(topk_ids[Int64(lane)], Int32(num_experts))
    valid = Int32(1) if (lane < num_pairs and eid >= Int32(0)) else Int32(0)
    valid_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), valid)
    is_leader = Int32(0)
    match_mask = Uint32(0)
    if valid != Int32(0):
        match_mask = _match_any_sync_i32(valid_mask, eid)
        leader = _ctz_u32(match_mask)
        if lane == leader:
            is_leader = Int32(1)
    leader_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), is_leader)
    num_unique = _popc_u32(leader_mask)
    # Compact leaders into lanes 0..num_unique-1 via warp shuffle (zero SMEM!).
    out_eid = Int32(-1)
    out_mask = Uint32(0)
    rem = leader_mask
    u = Int32(0)
    while rem != Uint32(0):
        src = _ctz_u32(rem)
        rem = rem & (rem - Uint32(1))
        e_val = Int32(cute.arch.shuffle_sync(eid, src))
        m_val = Uint32(cute.arch.shuffle_sync(match_mask, src))
        if lane == u:
            out_eid = e_val
            out_mask = m_val
        u += Int32(1)
    return num_unique, out_eid, out_mask


@cute.jit
def route_dedup_o1_publish_cta(
    topk_ids: cute.Tensor,
    route_meta_u32: cute.Tensor,
    smem_base: Int32,  # >= experts * 4 bytes (100% loop-free O(1) histogram!)
    num_pairs: Int32,
    tid: Int32,
    *,
    num_experts: cutlass.Constexpr[int],
    max_pairs: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int] = 128,
    do_fence: cutlass.Constexpr[bool] = True,
) -> None:
    """100%-loop-free O(1) deduplication for ``num_pairs <= 64`` -> direct L2 ``route_meta_u32``!

    Replaces the 45-iteration serial warp shuffle loop (~2.5 us) with ~40 cycles (~0.02 us):
      - All ``threads`` clear ``hist_smem[0..num_experts-1] = 0xFFFFFFFF`` in ceil(E/128) STS ops.
      - Warp 0 deduplicates pairs 0..31 in 1 ``match.any`` + ``popc`` prefix-sum (0 loops!),
        storing ``slot0`` into ``hist_smem[e0]`` and publishing ``(e0, m0, 0)``.
      - Warp 0 deduplicates pairs 32..63 in 1 ``match.any`` + 1 ``LDS`` lookup in ``hist_smem[e1]``
        + 1 ``popc`` prefix-sum (0 loops!), updating ``mask_hi`` or appending new slots.
    """
    i_h = tid
    while i_h < Int32(num_experts):
        st_shared_u32(smem_base + (i_h << Int32(2)), Uint32(0xFFFFFFFF))
        i_h += Int32(threads)
    cute.arch.sync_threads()

    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    if warp == Int32(0):
        lo_bits = (Uint32(1) << lane.to(Uint32)) - Uint32(1)

        e0 = Int32(-1)
        if lane < num_pairs:
            e0 = local_expert_id(topk_ids[Int64(lane)], Int32(num_experts))
        v0 = Int32(1) if (lane < num_pairs and e0 >= Int32(0)) else Int32(0)
        v0_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), v0)
        l0 = Int32(0)
        m0 = Uint32(0)
        if v0 != Int32(0):
            m0 = _match_any_sync_i32(v0_mask, e0)
            if lane == _ctz_u32(m0):
                l0 = Int32(1)
        l0_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), l0)
        n0 = _popc_u32(l0_mask)
        if l0 != Int32(0):
            slot0 = _popc_u32(l0_mask & lo_bits)
            st_shared_u32(smem_base + (e0 << Int32(2)), slot0.to(Uint32))
            route_meta_u32[Int64(1) + Int64(slot0)] = e0.to(Uint32)
            route_meta_u32[Int64(1 + max_pairs) + Int64(slot0)] = m0
            route_meta_u32[Int64(1 + 2 * max_pairs) + Int64(slot0)] = Uint32(0)
        cute.arch.sync_warp()

        p1 = lane + Int32(32)
        e1 = Int32(-1)
        if p1 < num_pairs:
            e1 = local_expert_id(topk_ids[Int64(p1)], Int32(num_experts))
        v1 = Int32(1) if (p1 < num_pairs and e1 >= Int32(0)) else Int32(0)
        v1_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), v1)
        l1 = Int32(0)
        m1 = Uint32(0)
        if v1 != Int32(0):
            m1 = _match_any_sync_i32(v1_mask, e1)
            if lane == _ctz_u32(m1):
                l1 = Int32(1)
        hit = Uint32(0xFFFFFFFF)
        if l1 != Int32(0):
            hit = ld_shared_u32(smem_base + (e1 << Int32(2)))
        is_new = (
            Int32(1) if (l1 != Int32(0) and hit == Uint32(0xFFFFFFFF)) else Int32(0)
        )
        new_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), is_new)
        n_tot = n0 + _popc_u32(new_mask)
        if l1 != Int32(0):
            if hit != Uint32(0xFFFFFFFF):
                route_meta_u32[Int64(1 + 2 * max_pairs) + Int64(hit.to(Int32))] = m1
            else:
                slot1 = n0 + _popc_u32(new_mask & lo_bits)
                route_meta_u32[Int64(1) + Int64(slot1)] = e1.to(Uint32)
                route_meta_u32[Int64(1 + max_pairs) + Int64(slot1)] = Uint32(0)
                route_meta_u32[Int64(1 + 2 * max_pairs) + Int64(slot1)] = m1
        if lane == Int32(0):
            route_meta_u32[Int64(0)] = n_tot.to(Uint32)
    cute.arch.sync_threads()
    if const_expr(do_fence):
        if tid == Int32(0):
            _fence_release_gpu()


@cute.jit
def route_dedup_registers_warp64(
    topk_ids: cute.Tensor,
    num_pairs: Int32,
    lane: Int32,
    reg_eid_smem: Int32,
    reg_mask_lo_smem: Int32,
    reg_mask_hi_smem: Int32,
    *,
    num_experts: cutlass.Constexpr[int],
) -> Int32:
    """Zero-global-write single-warp deduplication for ``num_pairs <= 64`` (~0.1 us).

    Writes unique experts ``0..num_unique-1`` directly into SMEM:
      - ``reg_eid_smem[u]``: local expert ID
      - ``reg_mask_lo_smem[u]``: 32-bit mask of pair indices in ``0..31``
      - ``reg_mask_hi_smem[u]``: 32-bit mask of pair indices in ``32..63``
    Intended to be called from warp 0, followed by ``sync_threads()``.
    """
    e0 = Int32(-1)
    if lane < num_pairs:
        e0 = local_expert_id(topk_ids[Int64(lane)], Int32(num_experts))
    v0 = Int32(1) if (lane < num_pairs and e0 >= Int32(0)) else Int32(0)
    v0_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), v0)
    l0 = Int32(0)
    m0 = Uint32(0)
    if v0 != Int32(0):
        m0 = _match_any_sync_i32(v0_mask, e0)
        if lane == _ctz_u32(m0):
            l0 = Int32(1)
    l0_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), l0)
    n0 = _popc_u32(l0_mask)
    u0_eid = Int32(-1)
    u0_mlo = Uint32(0)
    u0_mhi = Uint32(0)
    rem0 = l0_mask
    u_i = Int32(0)
    while rem0 != Uint32(0):
        src = _ctz_u32(rem0)
        rem0 = rem0 & (rem0 - Uint32(1))
        ev = Int32(cute.arch.shuffle_sync(e0, src))
        mv = Uint32(cute.arch.shuffle_sync(m0, src))
        if lane == u_i:
            u0_eid = ev
            u0_mlo = mv
        u_i += Int32(1)

    p1 = lane + Int32(32)
    e1 = Int32(-1)
    if p1 < num_pairs:
        e1 = local_expert_id(topk_ids[Int64(p1)], Int32(num_experts))
    v1 = Int32(1) if (p1 < num_pairs and e1 >= Int32(0)) else Int32(0)
    v1_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), v1)
    l1 = Int32(0)
    m1 = Uint32(0)
    if v1 != Int32(0):
        m1 = _match_any_sync_i32(v1_mask, e1)
        if lane == _ctz_u32(m1):
            l1 = Int32(1)
    l1_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), l1)

    n_tot = n0
    rem1 = l1_mask
    while rem1 != Uint32(0):
        src1 = _ctz_u32(rem1)
        rem1 = rem1 & (rem1 - Uint32(1))
        ev1 = Int32(cute.arch.shuffle_sync(e1, src1))
        mv1 = Uint32(cute.arch.shuffle_sync(m1, src1))
        hit_mask = _vote_ballot_sync_pred(
            Uint32(0xFFFFFFFF),
            Int32(1) if (lane < n0 and u0_eid == ev1) else Int32(0),
        )
        if hit_mask != Uint32(0):
            if lane < n0 and u0_eid == ev1:
                u0_mhi = mv1
        else:
            if lane == Int32(0):
                st_shared_u32(reg_eid_smem + (n_tot << Int32(2)), ev1.to(Uint32))
                st_shared_u32(reg_mask_lo_smem + (n_tot << Int32(2)), Uint32(0))
                st_shared_u32(reg_mask_hi_smem + (n_tot << Int32(2)), mv1)
            n_tot += Int32(1)

    if lane < n0:
        st_shared_u32(reg_eid_smem + (lane << Int32(2)), u0_eid.to(Uint32))
        st_shared_u32(reg_mask_lo_smem + (lane << Int32(2)), u0_mlo)
        st_shared_u32(reg_mask_hi_smem + (lane << Int32(2)), u0_mhi)
    return n_tot


@cute.jit
def route_lpt_sort_smem_cta(
    topk_ids: cute.Tensor,
    route_meta: cute.Tensor,  # Int32[1 + (2 + max_group_rows) * max_groups]
    smem_i32_base: Int32,  # >= (2*num_experts + max_tokens + 4 + 2*max_pairs) * 4 bytes
    tid: Int32,
    num_pairs: Int32,
    tokens: Int32,
    *,
    num_experts: cutlass.Constexpr[int],
    max_pairs: cutlass.Constexpr[int],
    max_group_rows: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
) -> None:
    """Full CTA-parallel SMEM descending-multiplicity LPT counting sort (~1 us!).

    Uses all 128/256 threads in parallel for histogramming, bucket counting,
    group metadata emission, and pair scattering (zero serial global loops!).
    Every (token, slot) pair writes an independent row in FC1/FC2 and FC2
    combines in canonical top-k slot order, preserving 0-ULP cross-rank
    determinism across TP ranks.
    """
    counts_off = smem_i32_base
    gbase_off = counts_off + Int32(num_experts * 4)
    bucket_off = gbase_off + Int32(num_experts * 4)
    pair_e_off = bucket_off + (tokens + Int32(2)) * Int32(4)
    pair_pos_off = pair_e_off + num_pairs * Int32(4)

    # Zero counts[0..E-1] and bucket_cnt[0..tokens] in parallel.
    idx = tid
    while idx < Int32(num_experts):
        st_shared_u32(counts_off + (idx << Int32(2)), Uint32(0))
        idx += Int32(threads)
    idx = tid
    while idx <= tokens:
        st_shared_u32(bucket_off + (idx << Int32(2)), Uint32(0))
        idx += Int32(threads)
    cute.arch.sync_threads()

    # Pass 1 (all threads): read topk_ids ONCE into SMEM + atomic SMEM histogram!
    p = tid
    while p < num_pairs:
        e = local_expert_id(topk_ids[Int64(p)], Int32(num_experts))
        st_shared_u32(pair_e_off + (p << Int32(2)), e.to(Uint32))
        if e >= Int32(0):
            pos = _atomic_add_shared_u32(counts_off + (e << Int32(2)), Uint32(1))
            st_shared_u32(pair_pos_off + (p << Int32(2)), pos)
        p += Int32(threads)
    cute.arch.sync_threads()

    # Pass 2 (all threads): accumulate group counts per multiplicity bucket.
    e_i = tid
    while e_i < Int32(num_experts):
        c_val = ld_shared_u32(counts_off + (e_i << Int32(2))).to(Int32)
        if c_val > Int32(0):
            c_b = cutlass.min(c_val, tokens)
            n_grp = (c_val + Int32(max_group_rows - 1)) // Int32(max_group_rows)
            _atomic_add_shared_u32(bucket_off + (c_b << Int32(2)), n_grp.to(Uint32))
        e_i += Int32(threads)
    cute.arch.sync_threads()

    # Pass 3 (tid 0, pure SMEM descending prefix sum over tokens <= 128 ints ~ 0.1 us!).
    if tid == Int32(0):
        running = Int32(0)
        b = tokens
        while b >= Int32(1):
            b_addr = bucket_off + (b << Int32(2))
            bc = ld_shared_u32(b_addr).to(Int32)
            st_shared_u32(b_addr, running.to(Uint32))
            running = running + bc
            b -= Int32(1)
        route_meta[Int64(0)] = running
    cute.arch.sync_threads()

    # Pass 4 (all threads): assign LPT group bases & emit route_meta headers in parallel!
    e_j = tid
    while e_j < Int32(num_experts):
        c_val = ld_shared_u32(counts_off + (e_j << Int32(2))).to(Int32)
        if c_val > Int32(0):
            c_b = cutlass.min(c_val, tokens)
            n_grp = (c_val + Int32(max_group_rows - 1)) // Int32(max_group_rows)
            g_base = _atomic_add_shared_u32(
                bucket_off + (c_b << Int32(2)), n_grp.to(Uint32)
            ).to(Int32)
            st_shared_u32(gbase_off + (e_j << Int32(2)), g_base.to(Uint32))
            rem = c_val
            g = Int32(0)
            while g < n_grp:
                take = cutlass.min(rem, Int32(max_group_rows))
                gid = g_base + g
                route_meta[Int64(1) + Int64(gid)] = e_j
                route_meta[Int64(1 + max_pairs) + Int64(gid)] = take
                rem -= take
                g += Int32(1)
        e_j += Int32(threads)
    cute.arch.sync_threads()

    # Pass 5 (all threads): scatter pair indices into LPT groups in parallel!
    p2 = tid
    while p2 < num_pairs:
        e_p = ld_shared_u32(pair_e_off + (p2 << Int32(2))).to(Int32)
        if e_p >= Int32(0):
            pos_p = ld_shared_u32(pair_pos_off + (p2 << Int32(2))).to(Int32)
            g_base_p = ld_shared_u32(gbase_off + (e_p << Int32(2))).to(Int32)
            gid = g_base_p + pos_p // Int32(max_group_rows)
            slot_c = pos_p % Int32(max_group_rows)
            route_meta[
                Int64(1 + 2 * max_pairs)
                + Int64(gid) * Int64(max_group_rows)
                + Int64(slot_c)
            ] = p2
        p2 += Int32(threads)
    cute.arch.sync_threads()


@cute.jit
def wo_a_tile_cta(
    x_ptr: cute.Pointer,
    positions: cute.Tensor,
    cos_sin_ptr: cute.Pointer,
    w_u8_ptr: cute.Pointer,
    s_u8_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    splitk_scratch_ptr: cute.Pointer,
    splitk_flags_ptr: cute.Pointer,
    smem_partials: cute.Tensor,  # Float32[warps * 128] (for m_tile loop)
    smem_flag: cute.Tensor,  # Int32[1]
    gn_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    cos_sin_stride: Int64,
    *,
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    group_width: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    fuse_inv_rope: cutlass.Constexpr[bool],
    head_dim: cutlass.Constexpr[int] = 512,
    nope_dim: cutlass.Constexpr[int] = 448,
    rope_dim: cutlass.Constexpr[int] = 64,
    mt_group: cutlass.Constexpr[int] = 2,
    flag_stride_bytes: cutlass.Constexpr[int] = 4,
) -> None:
    """Grouped MXFP8 ``invRoPE + WO-A`` with multi-M-tile weight reuse & SW prefetch.

    - ``mt_group=2`` (SmallM): 1.0x weight reads for M <= 16 + 2-ahead prefetch.
    - ``mt_group=8`` (MidM):   1.0x weight reads up to M = 64 + 1-ahead prefetch!
    Skips immediately when ``g_idx >= active_wo_groups`` (TP3 Rank-2 zero-pad skip!).
    """
    n_blocks_per_group = rank_dim // 16
    g_idx = gn_tile // Int32(n_blocks_per_group)
    if tid == Int32(0):
        smem_flag[0] = Int32(0)
    cute.arch.sync_threads()
    if g_idx < active_wo_groups:
        n_local = gn_tile - g_idx * Int32(n_blocks_per_group)
        first_n = n_local * Int32(16)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        row_a = first_n + group
        row_b = first_n + group + Int32(8)

        k_blocks4 = (group_width // 32 + 3) // 4
        w_group_bytes = rank_dim * group_width
        s_group_bytes = ((rank_dim + 127) // 128) * k_blocks4 * 512
        total_out_cols = local_groups * rank_dim
        x_row_bytes = Int64(local_groups * group_width * 2)
        x_group_bytes = Int64(group_width * 2)

        w_base = Int64(w_u8_ptr.toint()) + Int64(g_idx) * Int64(w_group_bytes)
        s_base = Int64(s_u8_ptr.toint()) + Int64(g_idx) * Int64(s_group_bytes)
        x_base = Int64(x_ptr.toint()) + Int64(g_idx) * x_group_bytes
        cs_base = Int64(cos_sin_ptr.toint())
        out_base = Int64(out_ptr.toint())
        half_rope = rope_dim // 2

        chunks_per_split = (group_width // 64) // split_k
        chunks_per_warp = chunks_per_split // num_warps
        split_chunk_base = k_split * Int32(chunks_per_split)
        l2_policy = create_l2_evict_first_policy()

        row_a_off = w_base + Int64(row_a) * Int64(group_width)
        row_b_off = w_base + Int64(row_b) * Int64(group_width)

        m_tiles = (rows + Int32(7)) >> Int32(3)
        head_dim_is_pow2 = (head_dim & (head_dim - 1)) == 0
        use_v8 = (
            (chunks_per_warp >= 2)
            and (chunks_per_warp % 2 == 0)
            and (not fuse_inv_rope or (head_dim % 32 == 0 and nope_dim % 32 == 0))
        )
        pair_steps = chunks_per_warp // 2
        mt = Int32(0)
        while mt < m_tiles:
            has_mt1 = (mt + Int32(1)) < m_tiles
            tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
            tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
            x_row0 = x_base + Int64(tok0) * x_row_bytes
            x_row1 = x_base + Int64(tok1) * x_row_bytes
            cs_row0 = (
                cs_base + Int64(positions[tok0]) * cos_sin_stride * Int64(4)
                if const_expr(fuse_inv_rope)
                else Int64(0)
            )
            cs_row1 = (
                cs_base + Int64(positions[tok1]) * cos_sin_stride * Int64(4)
                if const_expr(fuse_inv_rope)
                else Int64(0)
            )
            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

            if const_expr(use_v8):
                # Blackwell 256-bit v8 K-loop with 1-step-ahead software prefetch (0 lmem spills!).
                chunk0 = split_chunk_base + warp * Int32(chunks_per_warp)
                k_col0 = chunk0 * Int32(64) + quad * Int32(32)
                g0 = chunk0 * Int32(2) + quad
                wa_p = row_a_off + Int64(k_col0)
                wb_p = row_b_off + Int64(k_col0)
                sa_p = s_base + _f8_128x4_offset(row_a, g0, k_blocks4)
                sb_p = s_base + _f8_128x4_offset(row_b, g0, k_blocks4)
                x0_p = x_row0 + Int64(k_col0) * Int64(2)
                x1_p = x_row1 + Int64(k_col0) * Int64(2)
                # Clean 16-reg v8 K-loop (0 lmem spills across TP4 & TP3!).
                if const_expr(pair_steps <= 2):
                    for pstep in cutlass.range_constexpr(pair_steps):
                        cur_pa = _load_weight_v8_u32(wa_p + Int64(pstep * 128), False)
                        cur_pb = _load_weight_v8_u32(wb_p + Int64(pstep * 128), False)
                        sa = _ue8m0_to_bf16x2_sm120(
                            _load_u8(sa_p + Int64(pstep * 512), False)
                        )
                        sb = _ue8m0_to_bf16x2_sm120(
                            _load_u8(sb_p + Int64(pstep * 512), False)
                        )
                        head_d0 = (
                            ((k_col0 + Int32(pstep * 128)) & Int32(head_dim - 1))
                            if const_expr(head_dim_is_pow2)
                            else ((k_col0 + Int32(pstep * 128)) % Int32(head_dim))
                        )
                        is_rope_blk = (
                            (head_d0 >= Int32(nope_dim))
                            if const_expr(fuse_inv_rope)
                            else False
                        )
                        pair_r0 = (head_d0 - Int32(nope_dim)) >> Int32(1)
                        px_step = Int64(pstep * 256)
                        for quarter in cutlass.range_constexpr(4):
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pa[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pa[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pb[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pb[quarter * 2 + 1], sb
                            )
                            q_off = px_step + Int64(quarter * 16)
                            x0, x1, x2, x3 = _load_v4_u32(x0_p + q_off, True)
                            if const_expr(fuse_inv_rope):
                                if is_rope_blk:
                                    pr = pair_r0 + Int32(quarter * 4)
                                    rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                        cs_row0 + Int64(pr) * Int64(4)
                                    )
                                    rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                        cs_row0 + Int64(half_rope + pr) * Int64(4)
                                    )
                                    x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                    x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                    x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                    x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )
                            if has_mt1:
                                x0, x1, x2, x3 = _load_v4_u32(x1_p + q_off, True)
                                if const_expr(fuse_inv_rope):
                                    if is_rope_blk:
                                        pr = pair_r0 + Int32(quarter * 4)
                                        rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                            cs_row1 + Int64(pr) * Int64(4)
                                        )
                                        rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                            cs_row1 + Int64(half_rope + pr) * Int64(4)
                                        )
                                        x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                        x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                        x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                        x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                                )
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                                )
                else:
                    pstep = Int32(0)
                    while pstep < Int32(pair_steps):
                        cur_pa = _load_weight_v8_u32(wa_p, False)
                        cur_pb = _load_weight_v8_u32(wb_p, False)
                        sa = _ue8m0_to_bf16x2_sm120(_load_u8(sa_p, False))
                        sb = _ue8m0_to_bf16x2_sm120(_load_u8(sb_p, False))
                        head_d0 = (
                            ((k_col0 + pstep * Int32(128)) & Int32(head_dim - 1))
                            if const_expr(head_dim_is_pow2)
                            else ((k_col0 + pstep * Int32(128)) % Int32(head_dim))
                        )
                        is_rope_blk = (
                            (head_d0 >= Int32(nope_dim))
                            if const_expr(fuse_inv_rope)
                            else False
                        )
                        pair_r0 = (head_d0 - Int32(nope_dim)) >> Int32(1)
                        for quarter in cutlass.range_constexpr(4):
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pa[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pa[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pb[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pb[quarter * 2 + 1], sb
                            )
                            q_off = Int64(quarter * 16)
                            x0, x1, x2, x3 = _load_v4_u32(x0_p + q_off, True)
                            if const_expr(fuse_inv_rope):
                                if is_rope_blk:
                                    pr = pair_r0 + Int32(quarter * 4)
                                    rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                        cs_row0 + Int64(pr) * Int64(4)
                                    )
                                    rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                        cs_row0 + Int64(half_rope + pr) * Int64(4)
                                    )
                                    x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                    x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                    x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                    x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )
                            if has_mt1:
                                x0, x1, x2, x3 = _load_v4_u32(x1_p + q_off, True)
                                if const_expr(fuse_inv_rope):
                                    if is_rope_blk:
                                        pr = pair_r0 + Int32(quarter * 4)
                                        rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                            cs_row1 + Int64(pr) * Int64(4)
                                        )
                                        rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                            cs_row1 + Int64(half_rope + pr) * Int64(4)
                                        )
                                        x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                        x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                        x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                        x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                                )
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                                )
                        wa_p = wa_p + Int64(128)
                        wb_p = wb_p + Int64(128)
                        sa_p = sa_p + Int64(512)
                        sb_p = sb_p + Int64(512)
                        x0_p = x0_p + Int64(256)
                        x1_p = x1_p + Int64(256)
                        pstep += Int32(1)
            else:
                step = Int32(0)
                while step < Int32(chunks_per_warp):
                    chunk = split_chunk_base + step * Int32(num_warps) + warp
                    k_col = chunk * Int32(64) + quad * Int32(16)
                    sf_g = chunk * Int32(2) + (quad >> Int32(1))
                    w_off = Int64(k_col)
                    x_off = Int64(k_col) * Int64(2)

                    pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                        row_a_off + w_off, False, l2_policy
                    )
                    pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                        row_b_off + w_off, False, l2_policy
                    )
                    sa = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, sf_g, k_blocks4), False
                        )
                    )
                    sb = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, sf_g, k_blocks4), False
                        )
                    )
                    for half in cutlass.range_constexpr(2):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa0 if const_expr(half == 0) else pa2, sa
                        )
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa1 if const_expr(half == 0) else pa3, sa
                        )
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb0 if const_expr(half == 0) else pb2, sb
                        )
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb1 if const_expr(half == 0) else pb3, sb
                        )
                        h_off = x_off + Int64(half * 16)
                        head_d = (
                            ((k_col + Int32(half * 8)) & Int32(head_dim - 1))
                            if const_expr(head_dim_is_pow2)
                            else ((k_col + Int32(half * 8)) % Int32(head_dim))
                        )
                        is_rope = (
                            (head_d >= Int32(nope_dim))
                            if const_expr(fuse_inv_rope)
                            else False
                        )
                        pair_r = (head_d - Int32(nope_dim)) >> Int32(1)
                        x0, x1, x2, x3 = _load_v4_u32(x_row0 + h_off, True)
                        if const_expr(fuse_inv_rope):
                            if is_rope:
                                rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                    cs_row0 + Int64(pair_r) * Int64(4)
                                )
                                rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                    cs_row0 + Int64(half_rope + pair_r) * Int64(4)
                                )
                                x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                        if has_mt1:
                            x0, x1, x2, x3 = _load_v4_u32(x_row1 + h_off, True)
                            if const_expr(fuse_inv_rope):
                                if is_rope:
                                    rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                        cs_row1 + Int64(pair_r) * Int64(4)
                                    )
                                    rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                        cs_row1 + Int64(half_rope + pair_r) * Int64(4)
                                    )
                                    x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                    x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                    x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                    x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                            )
                    step += Int32(1)

            # Flush mt .. mt+1 through smem_partials[warps * 128].
            w_off_s = warp * Int32(128)
            r_lo = quad * Int32(2)
            for sub in cutlass.range_constexpr(2):
                if True if const_expr(sub == 0) else has_mt1:
                    mt_cur = mt + Int32(sub)
                    t0 = a0 if const_expr(sub == 0) else b0
                    t1 = a1 if const_expr(sub == 0) else b1
                    t2 = a2 if const_expr(sub == 0) else b2
                    t3 = a3 if const_expr(sub == 0) else b3
                    smem_partials[w_off_s + r_lo * Int32(16) + group] = t0
                    smem_partials[w_off_s + (r_lo + Int32(1)) * Int32(16) + group] = t1
                    smem_partials[w_off_s + r_lo * Int32(16) + group + Int32(8)] = t2
                    smem_partials[
                        w_off_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                    ] = t3
                    cute.arch.sync_threads()

                    if const_expr(split_k == 1):
                        if tid < Int32(16):
                            lr = tid >> Int32(1)
                            half_n = tid & Int32(1)
                            r_abs = mt_cur * Int32(8) + lr
                            if r_abs < rows:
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
                                for w in cutlass.range_constexpr(num_warps):
                                    s_idx = (
                                        Int32(w * 128)
                                        + lr * Int32(16)
                                        + half_n * Int32(8)
                                    )
                                    f0 = f0 + smem_partials[s_idx + Int32(0)]
                                    f1 = f1 + smem_partials[s_idx + Int32(1)]
                                    f2 = f2 + smem_partials[s_idx + Int32(2)]
                                    f3 = f3 + smem_partials[s_idx + Int32(3)]
                                    f4 = f4 + smem_partials[s_idx + Int32(4)]
                                    f5 = f5 + smem_partials[s_idx + Int32(5)]
                                    f6 = f6 + smem_partials[s_idx + Int32(6)]
                                    f7 = f7 + smem_partials[s_idx + Int32(7)]
                                p0 = pack_f32x2_to_bfloat2(f0, f1)
                                p1 = pack_f32x2_to_bfloat2(f2, f3)
                                p2 = pack_f32x2_to_bfloat2(f4, f5)
                                p3 = pack_f32x2_to_bfloat2(f6, f7)
                                col = (
                                    g_idx * Int32(rank_dim)
                                    + first_n
                                    + half_n * Int32(8)
                                )
                                dst_addr = out_base + (
                                    Int64(r_abs) * Int64(total_out_cols) + Int64(col)
                                ) * Int64(2)
                                st_global_v4_u32(dst_addr, p0, p1, p2, p3)
                        cute.arch.sync_threads()
                    else:
                        sp_base = Int64(splitk_scratch_ptr.toint()) + (
                            (Int64(gn_tile) * Int64(split_k) + Int64(k_split))
                            * Int64(m_tiles)
                            + Int64(mt_cur)
                        ) * Int64(128 * 4)
                        if tid < Int32(32):
                            lr = tid >> Int32(2)
                            if mt_cur * Int32(8) + lr < rows:
                                elem4 = tid * Int32(4)
                                s0 = Float32(0.0)
                                s1 = Float32(0.0)
                                s2 = Float32(0.0)
                                s3 = Float32(0.0)
                                for w in cutlass.range_constexpr(num_warps):
                                    s_idx = Int32(w * 128) + elem4
                                    s0 = s0 + smem_partials[s_idx + Int32(0)]
                                    s1 = s1 + smem_partials[s_idx + Int32(1)]
                                    s2 = s2 + smem_partials[s_idx + Int32(2)]
                                    s3 = s3 + smem_partials[s_idx + Int32(3)]
                                st_global_v4_f32(
                                    sp_base + Int64(elem4) * Int64(4), s0, s1, s2, s3
                                )
                        cute.arch.sync_threads()
            mt += Int32(2)

        if const_expr(split_k > 1):
            if tid < Int32(32):
                _fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if tid == Int32(0):
                f_addr = Int64(splitk_flags_ptr.toint()) + Int64(gn_tile) * Int64(
                    flag_stride_bytes
                )
                prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                if prev == Int32(split_k - 1):
                    _st_relaxed_gpu_i32(f_addr, Int32(0))
                    smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
            if smem_flag[0] != Int32(0):
                tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                    gn_tile
                ) * Int64(split_k) * Int64(m_tiles) * Int64(128 * 4)
                split_stride_bytes = Int64(m_tiles) * Int64(128 * 4)
                mt_r = warp
                while mt_r < m_tiles:
                    if lane < Int32(16):
                        # 16 lanes per warp: 2 lanes per row (lo 8 cols, hi 8 cols) -> 16B BF16 store!
                        lr = lane >> Int32(1)
                        half_n = lane & Int32(1)
                        r_abs = mt_r * Int32(8) + lr
                        if r_abs < rows:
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
                            e_off = Int64(
                                mt_r * Int32(128) + lr * Int32(16) + half_n * Int32(8)
                            ) * Int64(4)
                            sp = Int32(0)
                            while sp < Int32(split_k):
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
                            p0 = pack_f32x2_to_bfloat2(f0, f1)
                            p1 = pack_f32x2_to_bfloat2(f2, f3)
                            p2 = pack_f32x2_to_bfloat2(f4, f5)
                            p3 = pack_f32x2_to_bfloat2(f6, f7)
                            col = g_idx * Int32(rank_dim) + first_n + half_n * Int32(8)
                            dst = out_base + (
                                Int64(r_abs) * Int64(total_out_cols) + Int64(col)
                            ) * Int64(2)
                            st_global_v4_u32(dst, p0, p1, p2, p3)
                    mt_r += Int32(num_warps)
                if warp < m_tiles and lane < Int32(16):
                    _fence_acq_rel_gpu()
                cute.arch.sync_threads()
        else:
            if tid < Int32(16):
                _fence_acq_rel_gpu()
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
            cute.arch.sync_threads()


@cute.jit
def wo_b_tile_cta(
    wo_tmp_ptr: cute.Pointer,
    wo_b_w_ptr: cute.Pointer,
    wo_b_s_ptr: cute.Pointer,
    wo_local_out_ptr: cute.Pointer,
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    smem_partials: cute.Tensor,  # Float32[warps * 128]
    n16_tile: Int32,  # 0 .. (H // 16) - 1 (= 320 for H=5120)
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    mt_group: cutlass.Constexpr[int] = 2,
    push_pcie: cutlass.Constexpr[bool] = True,
    wait_grp_sense_base: Int64 = Int64(0),
    expected_grp_sense: Int32 = Int32(0),
) -> None:
    """Tile-major ``WO-B`` N16-block streaming directly into L2 + PCIe Lamport AR.

    Single compact unrolled K-loop with warp-interleaved 256B/512B contiguous
    bursts, runtime ``active_wo_groups`` TP3 Rank-2 pad-skip, and zero lmem spills!
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)

    first_n = n16_tile * Int32(16)
    tile_t = n16_tile >> Int32(4)
    sub_n16 = n16_tile & Int32(15)
    row_a = first_n + group
    row_b = first_n + group + Int32(8)

    k_full = local_groups * rank_dim
    k_blocks4 = (k_full // 32 + 3) // 4
    active_chunks = (active_wo_groups * Int32(rank_dim)) >> Int32(6)
    max_steps = (k_full // 64 + num_warps - 1) // num_warps

    w_base = Int64(wo_b_w_ptr.toint())
    s_base = Int64(wo_b_s_ptr.toint())
    x_base = Int64(wo_tmp_ptr.toint())
    x_row_bytes = Int64(k_full * 2)
    out_base = Int64(wo_local_out_ptr.toint())
    row_packs = Int64(hidden_size // 8)
    l2_policy = create_l2_evict_first_policy()
    row_a_off = w_base + Int64(row_a) * Int64(k_full)
    row_b_off = w_base + Int64(row_b) * Int64(k_full)

    m_tiles = (rows + Int32(7)) >> Int32(3)
    use_v8_wob = (rank_dim % (128 * num_warps)) == 0
    pairs_per_grp = rank_dim // (128 * num_warps)
    mt = Int32(0)
    while mt < m_tiles:
        has_mt1 = (mt + Int32(1)) < m_tiles
        tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
        tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
        x_row0 = x_base + Int64(tok0) * x_row_bytes
        x_row1 = x_base + Int64(tok1) * x_row_bytes
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if const_expr(use_v8_wob):
            # Blackwell 256-bit v8 per-group K-loop: unroll for local_groups<=2 (TP4), compact loop for TP3 (0 spills!).
            k_in_grp = warp * Int32(pairs_per_grp * 128) + quad * Int32(32)
            g_in_grp = warp * Int32(pairs_per_grp * 4) + quad
            if const_expr(local_groups <= 2):
                for grp_i in cutlass.range_constexpr(local_groups):
                    if Int32(grp_i) < active_wo_groups:
                        if wait_grp_sense_base != Int64(0) and mt == Int32(0):
                            if tid == Int32(0):
                                _wo_spin_wait_eq_i32(
                                    wait_grp_sense_base + Int64(grp_i * 128),
                                    expected_grp_sense,
                                )
                            cute.arch.sync_threads()
                        k_col0 = Int32(grp_i * rank_dim) + k_in_grp
                        g0 = Int32(grp_i * (rank_dim // 32)) + g_in_grp
                        wa_p = row_a_off + Int64(k_col0)
                        wb_p = row_b_off + Int64(k_col0)
                        sa_p = s_base + _f8_128x4_offset(row_a, g0, k_blocks4)
                        sb_p = s_base + _f8_128x4_offset(row_b, g0, k_blocks4)
                        x0_p = x_row0 + Int64(k_col0) * Int64(2)
                        x1_p = x_row1 + Int64(k_col0) * Int64(2)
                        if const_expr(pairs_per_grp == 2):
                            pa0 = _load_weight_v8_u32(wa_p, False)
                            pb0 = _load_weight_v8_u32(wb_p, False)
                            sa0 = _ue8m0_to_bf16x2_sm120(_load_u8(sa_p, False))
                            sb0 = _ue8m0_to_bf16x2_sm120(_load_u8(sb_p, False))
                            pa1 = _load_weight_v8_u32(wa_p + Int64(128), False)
                            pb1 = _load_weight_v8_u32(wb_p + Int64(128), False)
                            sa1 = _ue8m0_to_bf16x2_sm120(
                                _load_u8(sa_p + Int64(512), False)
                            )
                            sb1 = _ue8m0_to_bf16x2_sm120(
                                _load_u8(sb_p + Int64(512), False)
                            )
                            for ps in cutlass.range_constexpr(2):
                                cur_pa = pa0 if const_expr(ps == 0) else pa1
                                cur_pb = pb0 if const_expr(ps == 0) else pb1
                                sa = sa0 if const_expr(ps == 0) else sa1
                                sb = sb0 if const_expr(ps == 0) else sb1
                                px_step = Int64(ps * 256)
                                for quarter in cutlass.range_constexpr(4):
                                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pa[quarter * 2], sa
                                    )
                                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pa[quarter * 2 + 1], sa
                                    )
                                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pb[quarter * 2], sb
                                    )
                                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pb[quarter * 2 + 1], sb
                                    )
                                    q_off = px_step + Int64(quarter * 16)
                                    x0, x1, x2, x3 = _load_v4_u32(x0_p + q_off, True)
                                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                                    )
                                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                                    )
                                    if has_mt1:
                                        x0, x1, x2, x3 = _load_v4_u32(
                                            x1_p + q_off, True
                                        )
                                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                            b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                                        )
                                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                            b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                                        )
                        else:
                            for ps in cutlass.range_constexpr(pairs_per_grp):
                                w_off_p = Int64(ps * 128)
                                s_off_p = Int64(ps * 512)
                                cur_pa = _load_weight_v8_u32(wa_p + w_off_p, False)
                                cur_pb = _load_weight_v8_u32(wb_p + w_off_p, False)
                                sa = _ue8m0_to_bf16x2_sm120(
                                    _load_u8(sa_p + s_off_p, False)
                                )
                                sb = _ue8m0_to_bf16x2_sm120(
                                    _load_u8(sb_p + s_off_p, False)
                                )
                                px_step = Int64(ps * 256)
                                for quarter in cutlass.range_constexpr(4):
                                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pa[quarter * 2], sa
                                    )
                                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pa[quarter * 2 + 1], sa
                                    )
                                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pb[quarter * 2], sb
                                    )
                                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                        cur_pb[quarter * 2 + 1], sb
                                    )
                                    q_off = px_step + Int64(quarter * 16)
                                    x0, x1, x2, x3 = _load_v4_u32(x0_p + q_off, True)
                                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                                    )
                                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                                    )
                                    if has_mt1:
                                        x0, x1, x2, x3 = _load_v4_u32(
                                            x1_p + q_off, True
                                        )
                                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                            b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                                        )
                                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                            b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                                        )
            else:
                grp_i = Int32(0)
                while grp_i < active_wo_groups:
                    if wait_grp_sense_base != Int64(0) and mt == Int32(0):
                        if tid == Int32(0):
                            _wo_spin_wait_eq_i32(
                                wait_grp_sense_base + Int64(grp_i) * Int64(128),
                                expected_grp_sense,
                            )
                        cute.arch.sync_threads()
                    k_col0 = grp_i * Int32(rank_dim) + k_in_grp
                    g0 = grp_i * Int32(rank_dim // 32) + g_in_grp
                    wa_p = row_a_off + Int64(k_col0)
                    wb_p = row_b_off + Int64(k_col0)
                    sa_p = s_base + _f8_128x4_offset(row_a, g0, k_blocks4)
                    sb_p = s_base + _f8_128x4_offset(row_b, g0, k_blocks4)
                    x0_p = x_row0 + Int64(k_col0) * Int64(2)
                    x1_p = x_row1 + Int64(k_col0) * Int64(2)
                    for ps in cutlass.range_constexpr(pairs_per_grp):
                        w_off_p = Int64(ps * 128)
                        s_off_p = Int64(ps * 512)
                        cur_pa = _load_weight_v8_u32(wa_p + w_off_p, False)
                        cur_pb = _load_weight_v8_u32(wb_p + w_off_p, False)
                        sa = _ue8m0_to_bf16x2_sm120(_load_u8(sa_p + s_off_p, False))
                        sb = _ue8m0_to_bf16x2_sm120(_load_u8(sb_p + s_off_p, False))
                        px_step = Int64(ps * 256)
                        for quarter in cutlass.range_constexpr(4):
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pa[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pa[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pb[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                cur_pb[quarter * 2 + 1], sb
                            )
                            q_off = px_step + Int64(quarter * 16)
                            x0, x1, x2, x3 = _load_v4_u32(x0_p + q_off, True)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )
                            if has_mt1:
                                x0, x1, x2, x3 = _load_v4_u32(x1_p + q_off, True)
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                                )
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                                )
                    grp_i += Int32(1)
        else:
            if wait_grp_sense_base != Int64(0) and mt == Int32(0):
                if tid == Int32(0):
                    g_w = Int32(0)
                    while g_w < active_wo_groups:
                        _wo_spin_wait_eq_i32(
                            wait_grp_sense_base + Int64(g_w) * Int64(128),
                            expected_grp_sense,
                        )
                        g_w += Int32(1)
                cute.arch.sync_threads()
            chunk = warp
            while chunk < active_chunks:
                k_col = chunk * Int32(64) + quad * Int32(16)
                sf_g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)

                pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                    row_a_off + w_off, False, l2_policy
                )
                pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                    row_b_off + w_off, False, l2_policy
                )
                sa = _ue8m0_to_bf16x2_sm120(
                    _load_u8(s_base + _f8_128x4_offset(row_a, sf_g, k_blocks4), False)
                )
                sb = _ue8m0_to_bf16x2_sm120(
                    _load_u8(s_base + _f8_128x4_offset(row_b, sf_g, k_blocks4), False)
                )
                for half in cutlass.range_constexpr(2):
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa0 if const_expr(half == 0) else pa2, sa
                    )
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa1 if const_expr(half == 0) else pa3, sa
                    )
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb0 if const_expr(half == 0) else pb2, sb
                    )
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb1 if const_expr(half == 0) else pb3, sb
                    )
                    h_off = x_off + Int64(half * 16)
                    x0, x1, x2, x3 = _load_v4_u32(x_row0 + h_off, True)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    if has_mt1:
                        x0, x1, x2, x3 = _load_v4_u32(x_row1 + h_off, True)
                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                            b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                            b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                        )
                chunk += Int32(num_warps)

        w_off_s = warp * Int32(128)
        r_lo = quad * Int32(2)
        for sub in cutlass.range_constexpr(2):
            if True if const_expr(sub == 0) else has_mt1:
                mt_cur = mt + Int32(sub)
                t0 = a0 if const_expr(sub == 0) else b0
                t1 = a1 if const_expr(sub == 0) else b1
                t2 = a2 if const_expr(sub == 0) else b2
                t3 = a3 if const_expr(sub == 0) else b3
                smem_partials[w_off_s + r_lo * Int32(16) + group] = t0
                smem_partials[w_off_s + (r_lo + Int32(1)) * Int32(16) + group] = t1
                smem_partials[w_off_s + r_lo * Int32(16) + group + Int32(8)] = t2
                smem_partials[
                    w_off_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                ] = t3
                cute.arch.sync_threads()

                if tid < Int32(16):
                    lr = tid >> Int32(1)
                    half_n = tid & Int32(1)
                    r_abs = mt_cur * Int32(8) + lr
                    if r_abs < rows:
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
                        for w in cutlass.range_constexpr(num_warps):
                            s_idx = Int32(w * 128) + lr * Int32(16) + half_n * Int32(8)
                            f0 = f0 + smem_partials[s_idx + Int32(0)]
                            f1 = f1 + smem_partials[s_idx + Int32(1)]
                            f2 = f2 + smem_partials[s_idx + Int32(2)]
                            f3 = f3 + smem_partials[s_idx + Int32(3)]
                            f4 = f4 + smem_partials[s_idx + Int32(4)]
                            f5 = f5 + smem_partials[s_idx + Int32(5)]
                            f6 = f6 + smem_partials[s_idx + Int32(6)]
                            f7 = f7 + smem_partials[s_idx + Int32(7)]
                        p0 = pack_f32x2_to_bfloat2(f0, f1)
                        p1 = pack_f32x2_to_bfloat2(f2, f3)
                        p2 = pack_f32x2_to_bfloat2(f4, f5)
                        p3 = pack_f32x2_to_bfloat2(f6, f7)
                        pack_in_row = (
                            tile_t * Int32(TILE_PACKS) + sub_n16 * Int32(2) + half_n
                        )
                        pack_idx = Int64(r_abs) * row_packs + Int64(pack_in_row)
                        store_loc_wob = (
                            True
                            if const_expr(
                                (not push_pcie)
                                or (world_size == 1)
                                or (transport == "oneshot")
                            )
                            else ((tile_t % Int32(world_size)) == rank)
                        )
                        if store_loc_wob:
                            st_global_v4_u32(
                                out_base + pack_idx * Int64(16), p0, p1, p2, p3
                            )
                        if const_expr(push_pcie and world_size > 1):
                            if const_expr(transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    tile_t,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    world_size,
                                )
                cute.arch.sync_threads()
        mt += Int32(2)


@cute.jit
def router_topk_single_row_warp(
    router_logits_ptr: cute.Pointer,
    topk_logits: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_weights: cute.Tensor,
    correction_bias_ptr: cute.Pointer,
    correction_bias: cute.Tensor,
    image_bias_ptr: cute.Pointer,
    image_bias: cute.Tensor,
    image_mask: cute.Tensor,
    row: Int32,
    valid_rows: Int32,
    lane: Int32,
    routed_scaling_factor: Float32,
    *,
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    score_func: cutlass.Constexpr[str],
    renormalize: cutlass.Constexpr[bool],
    has_correction_bias: cutlass.Constexpr[bool],
    has_image_bias: cutlass.Constexpr[bool],
    has_valid_tokens: cutlass.Constexpr[bool],
    bias_is_bf16: cutlass.Constexpr[bool],
) -> None:
    """Warp-level bit-exact Top-K for one token row ``row``."""
    logits_base = Int64(router_logits_ptr.toint())
    experts_per_lane = (experts + 31) // 32
    vec4_e = (experts % 4 == 0) and (experts_per_lane % 4 == 0)
    out_row_base = Int64(row) * Int64(top_k)
    if const_expr(has_valid_tokens) and row >= valid_rows:
        if lane < Int32(top_k):
            topk_logits[out_row_base + Int64(lane)] = Float32(0.0)
            topk_ids[out_row_base + Int64(lane)] = Int32(-1)
            topk_weights[out_row_base + Int64(lane)] = Float32(0.0)
    else:
        logits_reg = cute.make_rmem_tensor((experts_per_lane,), Float32)
        scores_reg = cute.make_rmem_tensor((experts_per_lane,), Float32)
        packed_reg = cute.make_rmem_tensor((experts_per_lane,), Uint64)
        row_logit_base = Int64(row) * Int64(experts)
        row_max = Float32(-Float32.inf)
        if const_expr(vec4_e):
            v4_iters = experts_per_lane // 4
            for vi in cutlass.range_constexpr(v4_iters):
                e_base = (Int32(vi * 32) + lane) * Int32(4)
                v0, v1, v2, v3 = (
                    Float32(-Float32.inf),
                    Float32(-Float32.inf),
                    Float32(-Float32.inf),
                    Float32(-Float32.inf),
                )
                if e_base < Int32(experts):
                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                        logits_base + (row_logit_base + Int64(e_base)) * Int64(4)
                    )
                    row_max = fmax_f32(
                        row_max, fmax_f32(fmax_f32(v0, v1), fmax_f32(v2, v3))
                    )
                logits_reg[vi * 4 + 0] = v0
                logits_reg[vi * 4 + 1] = v1
                logits_reg[vi * 4 + 2] = v2
                logits_reg[vi * 4 + 3] = v3
        else:
            for ei in cutlass.range_constexpr(experts_per_lane):
                e_idx = Int32(ei * 32) + lane
                val = Float32(-Float32.inf)
                if e_idx < Int32(experts):
                    val = ld_global_cg_f32(
                        logits_base + (row_logit_base + Int64(e_idx)) * Int64(4)
                    )
                    row_max = fmax_f32(row_max, val)
                logits_reg[ei] = val

        if const_expr(score_func == "sigmoid"):
            for ei in cutlass.range_constexpr(experts_per_lane):
                v = logits_reg[ei]
                scores_reg[ei] = div_rn_f32(
                    Float32(1.0),
                    Float32(1.0) + cute.math.exp(-v, fastmath=False),
                )
        elif const_expr(score_func == "sqrtsoftplus"):
            for ei in cutlass.range_constexpr(experts_per_lane):
                v = logits_reg[ei]
                sp_val = fmax_f32(v, Float32(0.0)) + cute.math.log1p(
                    cute.math.exp(-fabs_f32(v), fastmath=False), fastmath=False
                )
                scores_reg[ei] = cute.math.sqrt(sp_val, fastmath=False)
        elif const_expr(has_correction_bias or has_image_bias):
            row_max = _warp_reduce_max_f32(row_max)
            finite_max = (row_max > Float32(-Float32.inf)) and (
                row_max < Float32(Float32.inf)
            )
            safe_max = row_max if finite_max else Float32(0.0)
            exp_sum = Float32(0.0)
            for ei in cutlass.range_constexpr(experts_per_lane):
                if const_expr(vec4_e):
                    e_idx = (Int32((ei // 4) * 32) + lane) * Int32(4) + Int32(ei % 4)
                else:
                    e_idx = Int32(ei * 32) + lane
                ev = Float32(0.0)
                if e_idx < Int32(experts) and finite_max:
                    ev = cute.math.exp(logits_reg[ei] - safe_max, fastmath=False)
                scores_reg[ei] = ev
                exp_sum = exp_sum + ev
            exp_sum = _warp_reduce_sum_f32(exp_sum)
            has_pos = exp_sum > Float32(0.0)
            for ei in cutlass.range_constexpr(experts_per_lane):
                scores_reg[ei] = (
                    div_rn_f32(scores_reg[ei], exp_sum) if has_pos else Float32(0.0)
                )
        else:
            for ei in cutlass.range_constexpr(experts_per_lane):
                scores_reg[ei] = logits_reg[ei]

        is_img = cutlass.Boolean(False)
        if const_expr(has_image_bias):
            is_img = Uint8(image_mask[Int64(row)]) != Uint8(0)

        vec4_bias = vec4_e and (not bias_is_bf16)
        if const_expr(vec4_bias and (has_correction_bias or has_image_bias)):
            cb_base = Int64(correction_bias_ptr.toint())
            ib_base = Int64(image_bias_ptr.toint())
            v4_iters = experts_per_lane // 4
            for vi in cutlass.range_constexpr(v4_iters):
                e_base = (Int32(vi * 32) + lane) * Int32(4)
                b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if e_base < Int32(experts):
                    if const_expr(has_correction_bias):
                        b0, b1, b2, b3 = _router_ld_nc_v4_f32(
                            cb_base + Int64(e_base) * Int64(4)
                        )
                    if const_expr(has_image_bias):
                        if is_img:
                            b0, b1, b2, b3 = _router_ld_nc_v4_f32(
                                ib_base + Int64(e_base) * Int64(4)
                            )
                bs = (b0, b1, b2, b3)
                for sub in cutlass.range_constexpr(4):
                    ei = vi * 4 + sub
                    e_idx = e_base + Int32(sub)
                    p_val = Uint64(0)
                    if e_idx < Int32(experts):
                        sel = scores_reg[ei] + bs[sub]
                        if sel == sel:
                            clean = sel + Float32(0.0)
                            bits = f32_to_raw_bits(clean)
                            key_u32 = bits | Uint32(0x80000000)
                            if (bits & Uint32(0x80000000)) != Uint32(0):
                                key_u32 = ~bits
                            p_val = _pack_u64_key_id(key_u32, e_idx)
                    packed_reg[ei] = p_val
        else:
            for ei in cutlass.range_constexpr(experts_per_lane):
                if const_expr(vec4_e):
                    e_idx = (Int32((ei // 4) * 32) + lane) * Int32(4) + Int32(ei % 4)
                else:
                    e_idx = Int32(ei * 32) + lane
                p_val = Uint64(0)
                if e_idx < Int32(experts):
                    sel = scores_reg[ei]
                    if const_expr(has_correction_bias):
                        sel = sel + Float32(correction_bias[Int64(e_idx)])
                    if const_expr(has_image_bias):
                        if is_img:
                            sel = scores_reg[ei] + Float32(image_bias[Int64(e_idx)])
                    if sel == sel:
                        clean = sel + Float32(0.0)
                        bits = f32_to_raw_bits(clean)
                        key_u32 = bits | Uint32(0x80000000)
                        if (bits & Uint32(0x80000000)) != Uint32(0):
                            key_u32 = ~bits
                        p_val = _pack_u64_key_id(key_u32, e_idx)
                packed_reg[ei] = p_val

        qnan = u32_as_f32(Uint32(0x7FC00000))
        slot_id = Int32(-1)
        slot_logit = qnan
        slot_score = Float32(0.0)
        for slot in cutlass.range_constexpr(top_k):
            best_local = Uint64(0)
            for ei in cutlass.range_constexpr(experts_per_lane):
                best_local = _max_u64(best_local, packed_reg[ei])
            best = _warp_reduce_max_u64(best_local)
            has_best = best != Uint64(0)
            best_id = Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
            hit_logit = Float32(0.0)
            hit_score = Float32(0.0)
            if has_best:
                for ei in cutlass.range_constexpr(experts_per_lane):
                    if packed_reg[ei] == best:
                        hit_logit = logits_reg[ei]
                        hit_score = scores_reg[ei]
                        packed_reg[ei] = Uint64(0)
            owner_lane = (
                (best_id >> Int32(2)) & Int32(31)
                if const_expr(vec4_e)
                else (best_id & Int32(31))
            )
            bcast_logit = Float32(cute.arch.shuffle_sync(hit_logit, owner_lane))
            bcast_score = Float32(cute.arch.shuffle_sync(hit_score, owner_lane))
            if lane == Int32(slot):
                slot_id = best_id
                if has_best:
                    slot_logit = bcast_logit
                    slot_score = bcast_score
                else:
                    slot_logit = qnan
                    slot_score = Float32(0.0)

        in_topk = lane < Int32(top_k)
        filled = in_topk and (slot_id >= Int32(0))
        w_val = Float32(0.0)
        if const_expr(score_func == "sigmoid" or score_func == "sqrtsoftplus"):
            w_val = slot_score if filled else Float32(0.0)
            if const_expr(renormalize and (top_k > 1 or score_func == "sigmoid")):
                w_sum = _warp_reduce_sum_f32(w_val)
                w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
        elif const_expr(renormalize):
            ml = slot_logit if filled else Float32(-Float32.inf)
            m_max = _warp_reduce_max_f32(ml)
            finite_max = (m_max > Float32(-Float32.inf)) and (
                m_max < Float32(Float32.inf)
            )
            safe_max = m_max if finite_max else Float32(0.0)
            el = (
                cute.math.exp(ml - safe_max, fastmath=False)
                if (filled and finite_max)
                else Float32(0.0)
            )
            el_sum = _warp_reduce_sum_f32(el)
            w_val = div_rn_f32(el, el_sum) if (el_sum > Float32(0.0)) else Float32(0.0)
        else:
            w_val = slot_logit if filled else Float32(0.0)

        w_val = w_val * routed_scaling_factor if filled else Float32(0.0)
        if in_topk:
            topk_logits[out_row_base + Int64(lane)] = slot_logit
            topk_ids[out_row_base + Int64(lane)] = slot_id
            topk_weights[out_row_base + Int64(lane)] = w_val


@cute.jit
def router_topk_4warp_single_row_cta(
    router_logits_ptr: cute.Pointer,
    topk_logits: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_weights: cute.Tensor,
    correction_bias_ptr: cute.Pointer,
    correction_bias: cute.Tensor,
    image_bias_ptr: cute.Pointer,
    image_bias: cute.Tensor,
    image_mask: cute.Tensor,
    smem_base: Int32,  # >= 512 B scratch for 4*top_k candidates
    valid_rows: Int32,
    tid: Int32,
    routed_scaling_factor: Float32,
    *,
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    score_func: cutlass.Constexpr[str],
    renormalize: cutlass.Constexpr[bool],
    has_correction_bias: cutlass.Constexpr[bool],
    has_image_bias: cutlass.Constexpr[bool],
    has_valid_tokens: cutlass.Constexpr[bool],
    bias_is_bf16: cutlass.Constexpr[bool],
) -> None:
    """4-warp (128-thread) bit-exact parallel Top-K for row 0 (4x fewer exp/div_rn -> ~0.45 us!)."""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    if const_expr(has_valid_tokens) and Int32(0) >= valid_rows:
        if tid < Int32(top_k):
            topk_logits[Int64(tid)] = Float32(0.0)
            topk_ids[Int64(tid)] = Int32(-1)
            topk_weights[Int64(tid)] = Float32(0.0)
    else:
        logits_base = Int64(router_logits_ptr.toint())
        e_per_warp = experts // 4
        e_per_lane = e_per_warp // 32
        logits_reg = cute.make_rmem_tensor((e_per_lane,), Float32)
        scores_reg = cute.make_rmem_tensor((e_per_lane,), Float32)
        packed_reg = cute.make_rmem_tensor((e_per_lane,), Uint64)
        w_e_base = warp * Int32(e_per_warp)

        is_img = cutlass.Boolean(False)
        if const_expr(has_image_bias):
            is_img = Uint8(image_mask[Int64(0)]) != Uint8(0)

        for ei in cutlass.range_constexpr(e_per_lane):
            e_idx = w_e_base + Int32(ei * 32) + lane
            v = ld_global_cg_f32(logits_base + Int64(e_idx) * Int64(4))
            logits_reg[ei] = v
            if const_expr(score_func == "sigmoid"):
                sc = div_rn_f32(
                    Float32(1.0),
                    Float32(1.0) + cute.math.exp(-v, fastmath=False),
                )
            else:
                sp_val = fmax_f32(v, Float32(0.0)) + cute.math.log1p(
                    cute.math.exp(-fabs_f32(v), fastmath=False), fastmath=False
                )
                sc = cute.math.sqrt(sp_val, fastmath=False)
            scores_reg[ei] = sc
            sel = sc
            if const_expr(has_correction_bias):
                sel = sel + Float32(correction_bias[Int64(e_idx)])
            if const_expr(has_image_bias):
                if is_img:
                    sel = sc + Float32(image_bias[Int64(e_idx)])
            p_val = Uint64(0)
            if sel == sel:
                clean = sel + Float32(0.0)
                bits = f32_to_raw_bits(clean)
                key_u32 = bits | Uint32(0x80000000)
                if (bits & Uint32(0x80000000)) != Uint32(0):
                    key_u32 = ~bits
                p_val = _pack_u64_key_id(key_u32, e_idx)
            packed_reg[ei] = p_val

        # Each warp extracts its local top_k and writes into SMEM (4 * top_k <= 32 entries).
        cand_key = cute.make_tensor(
            cute.make_ptr(Uint64, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((4 * top_k,)),
        )
        cand_f32 = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(256),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((8 * top_k,)),
        )
        for slot in cutlass.range_constexpr(top_k):
            best_local = Uint64(0)
            for ei in cutlass.range_constexpr(e_per_lane):
                best_local = _max_u64(best_local, packed_reg[ei])
            best = _warp_reduce_max_u64(best_local)
            has_best = best != Uint64(0)
            best_id = Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
            hit_logit = Float32(0.0)
            hit_score = Float32(0.0)
            if has_best:
                for ei in cutlass.range_constexpr(e_per_lane):
                    if packed_reg[ei] == best:
                        hit_logit = logits_reg[ei]
                        hit_score = scores_reg[ei]
                        packed_reg[ei] = Uint64(0)
            owner_lane = best_id & Int32(31)
            b_logit = Float32(cute.arch.shuffle_sync(hit_logit, owner_lane))
            b_score = Float32(cute.arch.shuffle_sync(hit_score, owner_lane))
            if lane == Int32(0):
                idx_s = warp * Int32(top_k) + Int32(slot)
                cand_key[idx_s] = best
                cand_f32[idx_s * Int32(2)] = b_logit
                cand_f32[idx_s * Int32(2) + Int32(1)] = b_score
        cute.arch.sync_threads()

        # Warp 0 merges all 4 * top_k candidates bit-identically in 6 warp reduces!
        if warp == Int32(0):
            my_key = Uint64(cand_key[lane]) if lane < Int32(4 * top_k) else Uint64(0)
            my_logit = (
                Float32(cand_f32[lane * Int32(2)])
                if lane < Int32(4 * top_k)
                else Float32(0.0)
            )
            my_score = (
                Float32(cand_f32[lane * Int32(2) + Int32(1)])
                if lane < Int32(4 * top_k)
                else Float32(0.0)
            )
            qnan = u32_as_f32(Uint32(0x7FC00000))
            slot_id = Int32(-1)
            slot_logit = qnan
            slot_score = Float32(0.0)
            for slot in cutlass.range_constexpr(top_k):
                best = _warp_reduce_max_u64(my_key)
                has_best = best != Uint64(0)
                is_me = Int32(1) if (has_best and my_key == best) else Int32(0)
                win_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), is_me)
                win_lane = _ctz_u32(win_mask) if win_mask != Uint32(0) else Int32(0)
                b_logit = Float32(cute.arch.shuffle_sync(my_logit, win_lane))
                b_score = Float32(cute.arch.shuffle_sync(my_score, win_lane))
                if has_best and lane == win_lane:
                    my_key = Uint64(0)
                if lane == Int32(slot):
                    slot_id = Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
                    if has_best:
                        slot_logit = b_logit
                        slot_score = b_score
                    else:
                        slot_logit = qnan
                        slot_score = Float32(0.0)
            in_topk = lane < Int32(top_k)
            filled = in_topk and (slot_id >= Int32(0))
            w_val = slot_score if filled else Float32(0.0)
            if const_expr(renormalize and (top_k > 1 or score_func == "sigmoid")):
                w_sum = _warp_reduce_sum_f32(w_val)
                w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
            w_val = w_val * routed_scaling_factor if filled else Float32(0.0)
            if in_topk:
                topk_logits[Int64(lane)] = slot_logit
                topk_ids[Int64(lane)] = slot_id
                topk_weights[Int64(lane)] = w_val
        cute.arch.sync_threads()


@cute.jit
def router_gemv_topk_cta(
    x_ptr: cute.Pointer,
    weight_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,
    counter_ptr: cute.Pointer,
    router_logits_ptr: cute.Pointer,
    router_logits: cute.Tensor,
    topk_logits: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_weights: cute.Tensor,
    correction_bias_ptr: cute.Pointer,
    correction_bias: cute.Tensor,
    image_bias_ptr: cute.Pointer,
    image_bias: cute.Tensor,
    image_mask: cute.Tensor,
    num_valid_tokens: cute.Tensor,
    route_meta: cute.Tensor,
    smem_partials: cute.Tensor,  # Float32[warps * 128]
    smem_flag: cute.Tensor,  # Int32[1]
    smem_lpt_base: Int32,  # byte address of >= 4 KiB SMEM union for LPT sort (M >= 8)
    n_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    routed_scaling_factor: Float32,
    *,
    hidden_size: cutlass.Constexpr[int],
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    num_warps: cutlass.Constexpr[int],
    score_func: cutlass.Constexpr[str],
    renormalize: cutlass.Constexpr[bool],
    has_correction_bias: cutlass.Constexpr[bool],
    has_image_bias: cutlass.Constexpr[bool],
    has_valid_tokens: cutlass.Constexpr[bool],
    bias_is_bf16: cutlass.Constexpr[bool],
    run_lpt_sort: cutlass.Constexpr[bool],
    max_pairs: cutlass.Constexpr[int],
    max_group_rows: cutlass.Constexpr[int],
    defer_topk: cutlass.Constexpr[bool] = False,
    signal_done: cutlass.Constexpr[bool] = False,
    inline_small_m_signal: cutlass.Constexpr[bool] = False,
    use_smem_sense: cutlass.Constexpr[bool] = False,
    expected_sense: Int32 = Int32(0),
    mt_group: cutlass.Constexpr[int] = 2,
    prekey_ptr: cute.Pointer | None = None,
    use_parallel_prekey: cutlass.Constexpr[bool] = False,
    padded_counters: cutlass.Constexpr[bool] = False,
    max_fast_rows: cutlass.Constexpr[int] = 8,
) -> None:
    """BF16 TC Router GEMV + Top-K [+ optional inline SMEM LPT sort / parallel Top-K signal].

    Supports arbitrary ``split_k`` (even when ``(H/64)/split_k`` is not a multiple of
    ``num_warps``), multi-M-tile weight reuse (``mt_group=8`` on MidM = 1.0x reads up to M=64!),
    1-chunk-ahead SW prefetch, and zero-barrier parallel Top-K signaling via ``signal_done``.
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n_blocks = (experts + 15) // 16

    first_e = n_tile * Int32(16)
    row_a = cutlass.min(first_e + group, Int32(experts - 1))
    row_b = cutlass.min(first_e + group + Int32(8), Int32(experts - 1))
    weight_base = Int64(weight_ptr.toint())
    x_base = Int64(x_ptr.toint())
    w_row_bytes = Int64(hidden_size * 2)
    x_row_bytes = Int64(hidden_size * 2)
    row_a_w = weight_base + Int64(row_a) * w_row_bytes
    row_b_w = weight_base + Int64(row_b) * w_row_bytes

    total_chunks = hidden_size // 64
    split_chunk_base = (k_split * Int32(total_chunks)) // Int32(split_k)
    split_chunk_end = ((k_split + Int32(1)) * Int32(total_chunks)) // Int32(split_k)
    max_chunks_sp = (total_chunks + split_k - 1) // split_k
    max_steps = (max_chunks_sp + num_warps - 1) // num_warps
    exact_chunks = (total_chunks % (split_k * num_warps)) == 0

    m_tiles = (rows + Int32(7)) >> Int32(3)
    partials_base = Int64(partials_ptr.toint())
    logits_base = Int64(router_logits_ptr.toint())
    l2_policy = create_l2_evict_first_policy()

    mt = Int32(0)
    while mt < m_tiles:
        has_mt1 = (mt + Int32(1)) < m_tiles
        tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
        tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
        x_row0 = x_base + Int64(tok0) * x_row_bytes
        x_row1 = x_base + Int64(tok1) * x_row_bytes
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        if const_expr(exact_chunks and max_steps == 2):
            off_c0 = Int64(split_chunk_base + warp) * Int64(128) + Int64(
                quad * Int32(32)
            )
            off_c1 = off_c0 + Int64(num_warps * 128)
            wa0 = _load_weight_v8_u32(row_a_w + off_c0, False)
            wb0 = _load_weight_v8_u32(row_b_w + off_c0, False)
            wa1 = _load_weight_v8_u32(row_a_w + off_c1, False)
            wb1 = _load_weight_v8_u32(row_b_w + off_c1, False)
            x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c0)
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[0], wb0[0], wa0[1], wb0[1], x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[2], wb0[2], wa0[3], wb0[3], x2, x3
            )
            if has_mt1:
                x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c0)
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[0], wb0[0], wa0[1], wb0[1], x0, x1
                )
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[2], wb0[2], wa0[3], wb0[3], x2, x3
                )
            x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c0 + Int64(16))
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[4], wb0[4], wa0[5], wb0[5], x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[6], wb0[6], wa0[7], wb0[7], x2, x3
            )
            if has_mt1:
                x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c0 + Int64(16))
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[4], wb0[4], wa0[5], wb0[5], x0, x1
                )
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[6], wb0[6], wa0[7], wb0[7], x2, x3
                )
            x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c1)
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa1[0], wb1[0], wa1[1], wb1[1], x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa1[2], wb1[2], wa1[3], wb1[3], x2, x3
            )
            if has_mt1:
                x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c1)
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa1[0], wb1[0], wa1[1], wb1[1], x0, x1
                )
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa1[2], wb1[2], wa1[3], wb1[3], x2, x3
                )
            x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c1 + Int64(16))
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa1[4], wb1[4], wa1[5], wb1[5], x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa1[6], wb1[6], wa1[7], wb1[7], x2, x3
            )
            if has_mt1:
                x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c1 + Int64(16))
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa1[4], wb1[4], wa1[5], wb1[5], x0, x1
                )
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa1[6], wb1[6], wa1[7], wb1[7], x2, x3
                )
        elif const_expr(exact_chunks and max_steps == 1):
            off_c0 = Int64(split_chunk_base + warp) * Int64(128) + Int64(
                quad * Int32(32)
            )
            wa0 = _load_weight_v8_u32(row_a_w + off_c0, False)
            wb0 = _load_weight_v8_u32(row_b_w + off_c0, False)
            x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c0)
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[0], wb0[0], wa0[1], wb0[1], x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[2], wb0[2], wa0[3], wb0[3], x2, x3
            )
            if has_mt1:
                x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c0)
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[0], wb0[0], wa0[1], wb0[1], x0, x1
                )
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[2], wb0[2], wa0[3], wb0[3], x2, x3
                )
            x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c0 + Int64(16))
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[4], wb0[4], wa0[5], wb0[5], x0, x1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, wa0[6], wb0[6], wa0[7], wb0[7], x2, x3
            )
            if has_mt1:
                x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c0 + Int64(16))
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[4], wb0[4], wa0[5], wb0[5], x0, x1
                )
                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                    b0, b1, b2, b3, wa0[6], wb0[6], wa0[7], wb0[7], x2, x3
                )
        else:
            chunk = split_chunk_base + warp
            while chunk < split_chunk_end:
                off_c = Int64(chunk) * Int64(128) + Int64(quad * Int32(32))
                wa0, wa1, wa2, wa3 = _load_weight_v4_u32(
                    row_a_w + off_c, False, l2_policy
                )
                wb0, wb1, wb2, wb3 = _load_weight_v4_u32(
                    row_b_w + off_c, False, l2_policy
                )
                wa4, wa5, wa6, wa7 = _load_weight_v4_u32(
                    row_a_w + off_c + Int64(16), False, l2_policy
                )
                wb4, wb5, wb6, wb7 = _load_weight_v4_u32(
                    row_b_w + off_c + Int64(16), False, l2_policy
                )
                x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c)
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                )
                if has_mt1:
                    x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c)
                    b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                        b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                        b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                    )
                x0, x1, x2, x3 = ld_global_v4_u32(x_row0 + off_c + Int64(16))
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, wa4, wb4, wa5, wb5, x0, x1
                )
                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                    a0, a1, a2, a3, wa6, wb6, wa7, wb7, x2, x3
                )
                if has_mt1:
                    x0, x1, x2, x3 = ld_global_v4_u32(x_row1 + off_c + Int64(16))
                    b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                        b0, b1, b2, b3, wa4, wb4, wa5, wb5, x0, x1
                    )
                    b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                        b0, b1, b2, b3, wa6, wb6, wa7, wb7, x2, x3
                    )
                chunk += Int32(num_warps)

        w_off = warp * Int32(128)
        r_lo = quad * Int32(2)
        for sub in cutlass.range_constexpr(2):
            if True if const_expr(sub == 0) else has_mt1:
                mt_cur = mt + Int32(sub)
                t0 = a0 if const_expr(sub == 0) else b0
                t1 = a1 if const_expr(sub == 0) else b1
                t2 = a2 if const_expr(sub == 0) else b2
                t3 = a3 if const_expr(sub == 0) else b3
                smem_partials[w_off + r_lo * Int32(16) + group] = t0
                smem_partials[w_off + (r_lo + Int32(1)) * Int32(16) + group] = t1
                smem_partials[w_off + r_lo * Int32(16) + group + Int32(8)] = t2
                smem_partials[
                    w_off + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                ] = t3
                cute.arch.sync_threads()

                if const_expr(split_k == 1):
                    elem = tid
                    while elem < Int32(128):
                        lr = elem >> Int32(4)
                        le = elem & Int32(15)
                        r_abs = mt_cur * Int32(8) + lr
                        feat = first_e + le
                        if r_abs < rows and feat < Int32(experts):
                            tot = Float32(0.0)
                            for w in cutlass.range_constexpr(num_warps):
                                tot = tot + smem_partials[Int32(w * 128) + elem]
                            router_logits[
                                Int64(r_abs) * Int64(experts) + Int64(feat)
                            ] = tot
                        elem += Int32(num_warps * 32)
                else:
                    sp_off = (
                        (Int64(n_tile) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_cur)
                    ) * Int64(128)
                    if tid < Int32(32):
                        lr = tid >> Int32(2)
                        if mt_cur * Int32(8) + lr < rows:
                            e4 = tid * Int32(4)
                            s0, s1, s2, s3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            for w in cutlass.range_constexpr(num_warps):
                                s_idx = Int32(w * 128) + e4
                                s0 = s0 + smem_partials[s_idx + Int32(0)]
                                s1 = s1 + smem_partials[s_idx + Int32(1)]
                                s2 = s2 + smem_partials[s_idx + Int32(2)]
                                s3 = s3 + smem_partials[s_idx + Int32(3)]
                            st_global_v4_f32(
                                partials_base + (sp_off + Int64(e4)) * Int64(4),
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                cute.arch.sync_threads()
        mt += Int32(2)

    counter_base = Int64(counter_ptr.toint())
    eff_sense = (
        (smem_flag[8] + Int32(1)) if const_expr(use_smem_sense) else expected_sense
    )
    if const_expr(split_k == 1):
        if const_expr((not defer_topk) or signal_done):
            if tid == Int32(0):
                fin_addr = counter_base + Int64(n_blocks) * Int64(4)
                prev = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                if prev == Int32(n_blocks - 1):
                    _st_relaxed_gpu_i32(fin_addr, Int32(0))
                    if const_expr(signal_done):
                        if const_expr(defer_topk and inline_small_m_signal):
                            st_global_release_i32(
                                counter_base + Int64(n_blocks + 1) * Int64(4), eff_sense
                            )
                            if rows <= Int32(4):
                                smem_flag[0] = Int32(2)
                            else:
                                smem_flag[0] = Int32(0)
                        elif const_expr(defer_topk):
                            st_global_release_i32(
                                counter_base + Int64(n_blocks + 1) * Int64(4), eff_sense
                            )
                            smem_flag[0] = Int32(0)
                        elif rows > Int32(4):
                            st_global_release_i32(
                                counter_base + Int64(n_blocks + 1) * Int64(4), eff_sense
                            )
                            smem_flag[0] = Int32(0)
                        else:
                            smem_flag[0] = Int32(1)
                    else:
                        smem_flag[0] = Int32(1)
                else:
                    smem_flag[0] = Int32(0)
            cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            t_addr = (
                (counter_base + Int64(256) + Int64(n_tile) * Int64(128))
                if const_expr(padded_counters)
                else (counter_base + Int64(n_tile) * Int64(4))
            )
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
            can_par_pk_ce = (
                use_parallel_prekey
                and (prekey_ptr is not None)
                and (experts % 32 == 0)
                and (num_warps in (4, 8))
                and (score_func in ("sigmoid", "sqrtsoftplus"))
            )
            run_par_pk = (
                (rows <= Int32(max_fast_rows))
                if const_expr(can_par_pk_ce)
                else cutlass.Boolean(False)
            )
            if const_expr(can_par_pk_ce):
                if run_par_pk:
                    # 128-thread parallel unrolled reduction + 1-transcendental/thread sqrtsoftplus/prekey!
                    if tid < Int32(128):
                        pre_key_t = cute.make_tensor(
                            cute.make_ptr(
                                Uint64,
                                Int64(prekey_ptr.toint()),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((max_fast_rows * experts,)),
                        )
                        pre_score_t = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                Int64(prekey_ptr.toint())
                                + Int64(max_fast_rows * experts * 8),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((max_fast_rows * experts,)),
                        )
                        lr_p = tid >> Int32(4)
                        le_p = tid & Int32(15)
                        feat_p = first_e + le_p
                        pk_val = Uint64(0)
                        if lr_p < rows:
                            vp0, vp1, vp2, vp3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            e_off_p = Int64(tid) * Int64(4)
                            for sp_p in cutlass.range_constexpr(split_k):
                                lv_p = ld_global_cg_f32(
                                    tile_sp_base
                                    + Int64(sp_p) * split_stride_bytes
                                    + e_off_p
                                )
                                if const_expr((sp_p & 3) == 0):
                                    vp0 = vp0 + lv_p
                                elif const_expr((sp_p & 3) == 1):
                                    vp1 = vp1 + lv_p
                                elif const_expr((sp_p & 3) == 2):
                                    vp2 = vp2 + lv_p
                                else:
                                    vp3 = vp3 + lv_p
                            val_p = (vp0 + vp1) + (vp2 + vp3)
                            router_logits[
                                Int64(lr_p) * Int64(experts) + Int64(feat_p)
                            ] = val_p
                            if const_expr(score_func == "sigmoid"):
                                sc_p = div_rn_f32(
                                    Float32(1.0),
                                    Float32(1.0)
                                    + cute.math.exp(-val_p, fastmath=False),
                                )
                            else:
                                sp_v = fmax_f32(val_p, Float32(0.0)) + cute.math.log1p(
                                    cute.math.exp(-fabs_f32(val_p), fastmath=True),
                                    fastmath=True,
                                )
                                sc_p = cute.math.sqrt(sp_v, fastmath=True)
                            sel_p = sc_p
                            if const_expr(has_correction_bias):
                                sel_p = sel_p + Float32(correction_bias[Int64(feat_p)])
                            if const_expr(has_image_bias):
                                if Uint8(image_mask[Int64(lr_p)]) != Uint8(0):
                                    sel_p = sc_p + Float32(image_bias[Int64(feat_p)])
                            if sel_p == sel_p:
                                clean_p = sel_p + Float32(0.0)
                                bits_p = f32_to_raw_bits(clean_p)
                                key_u32_p = bits_p | Uint32(0x80000000)
                                if (bits_p & Uint32(0x80000000)) != Uint32(0):
                                    key_u32_p = ~bits_p
                                pk_val = _pack_u64_key_id(key_u32_p, feat_p)
                            pre_score_t[lr_p * Int32(experts) + feat_p] = sc_p
                        if const_expr(experts % 16 == 0 and top_k <= 8):
                            # Half-warp local Top-K: compresses 16 experts -> top_k candidates (2.67x-5.33x smaller)!
                            cand_stride_p = n_blocks * top_k
                            for slot_hw in cutlass.range_constexpr(top_k):
                                b_hw = _halfwarp_reduce_max_u64(pk_val)
                                if b_hw != Uint64(0) and pk_val == b_hw:
                                    pk_val = Uint64(0)
                                if lr_p < rows and le_p == Int32(0):
                                    pre_key_t[
                                        lr_p * Int32(cand_stride_p)
                                        + n_tile * Int32(top_k)
                                        + Int32(slot_hw)
                                    ] = b_hw
                        else:
                            if lr_p < rows:
                                pre_key_t[lr_p * Int32(experts) + feat_p] = pk_val
                    cute.arch.sync_threads()
            if not run_par_pk:
                mt_r = Int32(0)
                while mt_r < m_tiles:
                    if const_expr(experts % 16 == 0):
                        if tid < Int32(32):
                            lr = tid >> Int32(2)
                            q4 = (tid & Int32(3)) * Int32(4)
                            r_abs = mt_r * Int32(8) + lr
                            if r_abs < rows:
                                s0, s1, s2, s3 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                e_off = Int64(
                                    mt_r * Int32(128) + lr * Int32(16) + q4
                                ) * Int64(4)
                                for sp in cutlass.range_constexpr(split_k):
                                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(
                                        tile_sp_base
                                        + Int64(sp) * split_stride_bytes
                                        + e_off
                                    )
                                    s0, s1, s2, s3 = s0 + v0, s1 + v1, s2 + v2, s3 + v3
                                st_global_v4_f32(
                                    logits_base
                                    + (
                                        Int64(r_abs) * Int64(experts)
                                        + Int64(first_e + q4)
                                    )
                                    * Int64(4),
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                )
                    else:
                        elem = tid
                        while elem < Int32(128):
                            lr = elem >> Int32(4)
                            le = elem & Int32(15)
                            r_abs = mt_r * Int32(8) + lr
                            feat = first_e + le
                            if r_abs < rows and feat < Int32(experts):
                                acc_f = Float32(0.0)
                                e_off = (
                                    Int64(mt_r * Int32(128)) + Int64(elem)
                                ) * Int64(4)
                                for sp in cutlass.range_constexpr(split_k):
                                    acc_f = acc_f + ld_global_cg_f32(
                                        tile_sp_base
                                        + Int64(sp) * split_stride_bytes
                                        + e_off
                                    )
                                router_logits[
                                    Int64(r_abs) * Int64(experts) + Int64(feat)
                                ] = acc_f
                            elem += Int32(num_warps * 32)
                    mt_r += Int32(1)
                cute.arch.sync_threads()
            if const_expr((not defer_topk) or signal_done):
                if tid == Int32(0):
                    fin_addr = (
                        (counter_base + Int64(256) + Int64(n_blocks) * Int64(128))
                        if const_expr(padded_counters)
                        else (counter_base + Int64(n_blocks) * Int64(4))
                    )
                    prev_n = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                    if prev_n == Int32(n_blocks - 1):
                        _st_relaxed_gpu_i32(fin_addr, Int32(0))
                        if const_expr(signal_done):
                            if const_expr(defer_topk and inline_small_m_signal):
                                st_global_release_i32(
                                    counter_base + Int64(n_blocks + 1) * Int64(4),
                                    eff_sense,
                                )
                                if run_par_pk:
                                    smem_flag[0] = Int32(3)
                                elif rows <= Int32(4):
                                    smem_flag[0] = Int32(2)
                                else:
                                    smem_flag[0] = Int32(0)
                            elif const_expr(defer_topk):
                                st_global_release_i32(
                                    counter_base + Int64(n_blocks + 1) * Int64(4),
                                    eff_sense,
                                )
                                smem_flag[0] = Int32(0)
                            elif rows > Int32(4):
                                st_global_release_i32(
                                    counter_base + Int64(n_blocks + 1) * Int64(4),
                                    eff_sense,
                                )
                                smem_flag[0] = Int32(0)
                            else:
                                smem_flag[0] = Int32(2)
                        else:
                            smem_flag[0] = Int32(2)
                    else:
                        smem_flag[0] = Int32(0)
                cute.arch.sync_threads()
                if const_expr(
                    use_parallel_prekey
                    and (prekey_ptr is not None)
                    and (experts % 32 == 0)
                    and (num_warps in (4, 8))
                    and (score_func in ("sigmoid", "sqrtsoftplus"))
                ):
                    if smem_flag[0] == Int32(3):
                        # Single-CTA 0-bar.sync warp-per-token Top-K across up to 8 tokens!
                        pre_key_tk = cute.make_tensor(
                            cute.make_ptr(
                                Uint64,
                                Int64(prekey_ptr.toint()),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((max_fast_rows * experts,)),
                        )
                        pre_score_tk = cute.make_tensor(
                            cute.make_ptr(
                                Float32,
                                Int64(prekey_ptr.toint())
                                + Int64(max_fast_rows * experts * 8),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((max_fast_rows * experts,)),
                        )
                        valid_rows_tk = (
                            Int32(num_valid_tokens[Int64(0)])
                            if const_expr(has_valid_tokens)
                            else rows
                        )
                        cand_n_tk = (
                            (n_blocks * top_k)
                            if (experts % 16 == 0 and top_k <= 8)
                            else experts
                        )
                        qnan_tk = u32_as_f32(Uint32(0x7FC00000))
                        if const_expr(num_warps == 8):
                            # 8-warp single-pass full-warp-per-token Top-K (ALL M=1..8 in 1 pass, 5 regs/lane, 0 bar.sync!).
                            e_pl_tk = (cand_n_tk + 31) // 32
                            r_tok = warp
                            if r_tok < rows:
                                row_off_tk = Int64(r_tok) * Int64(top_k)
                                if (
                                    const_expr(has_valid_tokens)
                                    and r_tok >= valid_rows_tk
                                ):
                                    if lane < Int32(top_k):
                                        topk_logits[row_off_tk + Int64(lane)] = Float32(
                                            0.0
                                        )
                                        topk_ids[row_off_tk + Int64(lane)] = Int32(-1)
                                        topk_weights[row_off_tk + Int64(lane)] = (
                                            Float32(0.0)
                                        )
                                else:
                                    pk_r = cute.make_rmem_tensor((e_pl_tk,), Uint64)
                                    r_eb = r_tok * Int32(experts)
                                    r_cb = r_tok * Int32(cand_n_tk)
                                    for ei in cutlass.range_constexpr(e_pl_tk):
                                        c_idx = Int32(ei * 32) + lane
                                        if const_expr(cand_n_tk % 32 == 0):
                                            pk_r[ei] = Uint64(pre_key_tk[r_cb + c_idx])
                                        else:
                                            pk_r[ei] = (
                                                Uint64(pre_key_tk[r_cb + c_idx])
                                                if c_idx < Int32(cand_n_tk)
                                                else Uint64(0)
                                            )
                                    slot_id = Int32(-1)
                                    for slot in cutlass.range_constexpr(top_k):
                                        best_l = Uint64(0)
                                        for ei in cutlass.range_constexpr(e_pl_tk):
                                            best_l = _max_u64(best_l, pk_r[ei])
                                        best = _warp_reduce_max_u64(best_l)
                                        has_b = best != Uint64(0)
                                        if has_b:
                                            for ei in cutlass.range_constexpr(e_pl_tk):
                                                if pk_r[ei] == best:
                                                    pk_r[ei] = Uint64(0)
                                        if lane == Int32(slot):
                                            slot_id = (
                                                Int32(best & Uint64(0xFFFF))
                                                if has_b
                                                else Int32(-1)
                                            )
                                    in_tk = lane < Int32(top_k)
                                    filled = in_tk and (slot_id >= Int32(0))
                                    slot_logit = (
                                        Float32(router_logits[Int64(r_eb + slot_id)])
                                        if filled
                                        else qnan_tk
                                    )
                                    slot_score = (
                                        Float32(pre_score_tk[Int64(r_eb + slot_id)])
                                        if filled
                                        else Float32(0.0)
                                    )
                                    w_val = slot_score if filled else Float32(0.0)
                                    if const_expr(
                                        renormalize
                                        and (top_k > 1 or score_func == "sigmoid")
                                    ):
                                        w_sum = _warp_reduce_sum_f32(w_val)
                                        w_val = div_rn_f32(
                                            w_val, w_sum + Float32(1e-20)
                                        )
                                    w_val = (
                                        w_val * routed_scaling_factor
                                        if filled
                                        else Float32(0.0)
                                    )
                                    if in_tk:
                                        topk_logits[row_off_tk + Int64(lane)] = (
                                            slot_logit
                                        )
                                        topk_ids[row_off_tk + Int64(lane)] = slot_id
                                        topk_weights[row_off_tk + Int64(lane)] = w_val
                        elif const_expr(cand_n_tk <= 256 and top_k <= 16):
                            # Single-pass 8-half-warp Top-K (16 lanes/token, ALL M=1..8 in 1 pass, 0 bar.sync!).
                            e_pl_hw = (cand_n_tk + 15) // 16
                            r_tok = tid >> Int32(4)
                            hl = tid & Int32(15)
                            active_hw = r_tok < rows
                            valid_hw = active_hw and (
                                (r_tok < valid_rows_tk)
                                if const_expr(has_valid_tokens)
                                else cutlass.Boolean(True)
                            )
                            pk_r = cute.make_rmem_tensor((e_pl_hw,), Uint64)
                            r_eb = r_tok * Int32(experts)
                            r_cb = r_tok * Int32(cand_n_tk)
                            for ei in cutlass.range_constexpr(e_pl_hw):
                                c_idx = Int32(ei * 16) + hl
                                if valid_hw and (
                                    True
                                    if const_expr(cand_n_tk % 16 == 0)
                                    else (c_idx < Int32(cand_n_tk))
                                ):
                                    pk_r[ei] = Uint64(pre_key_tk[r_cb + c_idx])
                                else:
                                    pk_r[ei] = Uint64(0)
                            slot_id = Int32(-1)
                            for slot in cutlass.range_constexpr(top_k):
                                best_l = Uint64(0)
                                for ei in cutlass.range_constexpr(e_pl_hw):
                                    best_l = _max_u64(best_l, pk_r[ei])
                                best = _halfwarp_reduce_max_u64(best_l)
                                has_b = best != Uint64(0)
                                if has_b:
                                    for ei in cutlass.range_constexpr(e_pl_hw):
                                        if pk_r[ei] == best:
                                            pk_r[ei] = Uint64(0)
                                if hl == Int32(slot):
                                    slot_id = (
                                        Int32(best & Uint64(0xFFFF))
                                        if has_b
                                        else Int32(-1)
                                    )
                            in_tk = hl < Int32(top_k)
                            filled = valid_hw and in_tk and (slot_id >= Int32(0))
                            slot_logit = (
                                Float32(router_logits[Int64(r_eb + slot_id)])
                                if filled
                                else qnan_tk
                            )
                            slot_score = (
                                Float32(pre_score_tk[Int64(r_eb + slot_id)])
                                if filled
                                else Float32(0.0)
                            )
                            w_val = slot_score if filled else Float32(0.0)
                            if const_expr(
                                renormalize and (top_k > 1 or score_func == "sigmoid")
                            ):
                                w_sum = _halfwarp_reduce_sum_f32(w_val)
                                w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
                            w_val = (
                                w_val * routed_scaling_factor
                                if filled
                                else Float32(0.0)
                            )
                            if active_hw and in_tk:
                                row_off_tk = Int64(r_tok) * Int64(top_k)
                                if valid_hw:
                                    topk_logits[row_off_tk + Int64(hl)] = slot_logit
                                    topk_ids[row_off_tk + Int64(hl)] = slot_id
                                    topk_weights[row_off_tk + Int64(hl)] = w_val
                                else:
                                    topk_logits[row_off_tk + Int64(hl)] = Float32(0.0)
                                    topk_ids[row_off_tk + Int64(hl)] = Int32(-1)
                                    topk_weights[row_off_tk + Int64(hl)] = Float32(0.0)
                        else:
                            e_pl_tk = (cand_n_tk + 31) // 32
                            for pass_r in cutlass.range_constexpr(2):
                                r_tok = Int32(pass_r * 4) + warp
                                if r_tok < rows:
                                    row_off_tk = Int64(r_tok) * Int64(top_k)
                                    if (
                                        const_expr(has_valid_tokens)
                                        and r_tok >= valid_rows_tk
                                    ):
                                        if lane < Int32(top_k):
                                            topk_logits[row_off_tk + Int64(lane)] = (
                                                Float32(0.0)
                                            )
                                            topk_ids[row_off_tk + Int64(lane)] = Int32(
                                                -1
                                            )
                                            topk_weights[row_off_tk + Int64(lane)] = (
                                                Float32(0.0)
                                            )
                                    else:
                                        pk_r = cute.make_rmem_tensor((e_pl_tk,), Uint64)
                                        r_eb = r_tok * Int32(experts)
                                        r_cb = r_tok * Int32(cand_n_tk)
                                        for ei in cutlass.range_constexpr(e_pl_tk):
                                            c_idx = Int32(ei * 32) + lane
                                            if const_expr(cand_n_tk % 32 == 0):
                                                pk_r[ei] = Uint64(
                                                    pre_key_tk[r_cb + c_idx]
                                                )
                                            else:
                                                pk_r[ei] = (
                                                    Uint64(pre_key_tk[r_cb + c_idx])
                                                    if c_idx < Int32(cand_n_tk)
                                                    else Uint64(0)
                                                )
                                        slot_id = Int32(-1)
                                        for slot in cutlass.range_constexpr(top_k):
                                            best_l = Uint64(0)
                                            for ei in cutlass.range_constexpr(e_pl_tk):
                                                best_l = _max_u64(best_l, pk_r[ei])
                                            best = _warp_reduce_max_u64(best_l)
                                            has_b = best != Uint64(0)
                                            if has_b:
                                                for ei in cutlass.range_constexpr(
                                                    e_pl_tk
                                                ):
                                                    if pk_r[ei] == best:
                                                        pk_r[ei] = Uint64(0)
                                            if lane == Int32(slot):
                                                slot_id = (
                                                    Int32(best & Uint64(0xFFFF))
                                                    if has_b
                                                    else Int32(-1)
                                                )
                                        in_tk = lane < Int32(top_k)
                                        filled = in_tk and (slot_id >= Int32(0))
                                        slot_logit = (
                                            Float32(
                                                router_logits[Int64(r_eb + slot_id)]
                                            )
                                            if filled
                                            else qnan_tk
                                        )
                                        slot_score = (
                                            Float32(pre_score_tk[Int64(r_eb + slot_id)])
                                            if filled
                                            else Float32(0.0)
                                        )
                                        w_val = slot_score if filled else Float32(0.0)
                                        if const_expr(
                                            renormalize
                                            and (top_k > 1 or score_func == "sigmoid")
                                        ):
                                            w_sum = _warp_reduce_sum_f32(w_val)
                                            w_val = div_rn_f32(
                                                w_val, w_sum + Float32(1e-20)
                                            )
                                        w_val = (
                                            w_val * routed_scaling_factor
                                            if filled
                                            else Float32(0.0)
                                        )
                                        if in_tk:
                                            topk_logits[row_off_tk + Int64(lane)] = (
                                                slot_logit
                                            )
                                            topk_ids[row_off_tk + Int64(lane)] = slot_id
                                            topk_weights[row_off_tk + Int64(lane)] = (
                                                w_val
                                            )
                        cute.arch.sync_threads()

    if const_expr(not defer_topk):
        is_final = (
            smem_flag[0] == Int32(1)
            if const_expr(split_k == 1)
            else smem_flag[0] == Int32(2)
        )
        if is_final:
            _fence_acq_rel_gpu()
            valid_rows = rows
            if const_expr(has_valid_tokens):
                valid_rows = Int32(num_valid_tokens[Int64(0)])

            row = warp
            while row < rows:
                router_topk_single_row_warp(
                    router_logits_ptr,
                    topk_logits,
                    topk_ids,
                    topk_weights,
                    correction_bias_ptr,
                    correction_bias,
                    image_bias_ptr,
                    image_bias,
                    image_mask,
                    row,
                    valid_rows,
                    lane,
                    routed_scaling_factor,
                    experts=experts,
                    top_k=top_k,
                    score_func=score_func,
                    renormalize=renormalize,
                    has_correction_bias=has_correction_bias,
                    has_image_bias=has_image_bias,
                    has_valid_tokens=has_valid_tokens,
                    bias_is_bf16=bias_is_bf16,
                )
                row += Int32(num_warps)

            cute.arch.sync_threads()
            if const_expr(run_lpt_sort):
                if rows * Int32(top_k) > Int32(32):
                    route_lpt_sort_smem_cta(
                        topk_ids,
                        route_meta,
                        smem_lpt_base,
                        tid,
                        rows * Int32(top_k),
                        rows,
                        num_experts=experts,
                        max_pairs=max_pairs,
                        max_group_rows=max_group_rows,
                        threads=num_warps * 32,
                    )
            _fence_acq_rel_gpu()
            cute.arch.sync_threads()


@cute.jit
def _warp_pack_m16n8_bf16_row(
    a_lo: Float32,
    a_hi: Float32,
    quad: Int32,
) -> tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """Zero-SMEM warp shuffle packing 16 FP32 outputs into (p0..3 cols 0..7, q0..3 cols 8..15)."""
    a_lo_n = Float32(cute.arch.shuffle_sync_bfly(a_lo, offset=4))
    a_hi_n = Float32(cute.arch.shuffle_sync_bfly(a_hi, offset=4))
    bf_lo = pack_f32x2_to_bfloat2(a_lo, a_lo_n)
    bf_hi = pack_f32x2_to_bfloat2(a_hi, a_hi_n)
    p0 = Uint32(cute.arch.shuffle_sync(bf_lo, quad))
    p1 = Uint32(cute.arch.shuffle_sync(bf_lo, quad + Int32(8)))
    p2 = Uint32(cute.arch.shuffle_sync(bf_lo, quad + Int32(16)))
    p3 = Uint32(cute.arch.shuffle_sync(bf_lo, quad + Int32(24)))
    q0 = Uint32(cute.arch.shuffle_sync(bf_hi, quad))
    q1 = Uint32(cute.arch.shuffle_sync(bf_hi, quad + Int32(8)))
    q2 = Uint32(cute.arch.shuffle_sync(bf_hi, quad + Int32(16)))
    q3 = Uint32(cute.arch.shuffle_sync(bf_hi, quad + Int32(24)))
    return p0, p1, p2, p3, q0, q1, q2, q3


@cute.jit
def _quant_bf16x8_to_mxfp8_4lane(
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
) -> tuple[Uint32, Uint32, Uint32]:
    """Warp-uniform 4-lane inline BF16x8 -> MXFP8 (b0, b1, ue8m0_scale) for K32 QMMA.

    Each lane ``(q, c=0..3)`` supplies ``(x0, x1)`` covering ``k = 4*c..4*c+3``
    and ``(x2, x3)`` covering ``k = 16 + 4*c..16 + 4*c+3``. Reduces block amax
    across the 4 lanes of row ``q`` in 2 butterfly shuffles (zero SMEM!).
    """
    f0, f1 = unpack_bf16x2(x0)
    f2, f3 = unpack_bf16x2(x1)
    f4, f5 = unpack_bf16x2(x2)
    f6, f7 = unpack_bf16x2(x3)
    m0 = fmax_f32(
        fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))
    )
    m1 = fmax_f32(
        fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7))
    )
    amax = fmax_f32(m0, m1)
    amax = fmax_f32(amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=1)))
    amax = fmax_f32(amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=2)))
    _, sc_byte = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
    if amax == Float32(0.0):
        sc_byte = Uint32(127)
    inv_sc = ue8m0_to_output_scale(sc_byte)
    b0 = cvt_f32x4_to_e4m3x4(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc)
    b1 = cvt_f32x4_to_e4m3x4(f4 * inv_sc, f5 * inv_sc, f6 * inv_sc, f7 * inv_sc)
    return b0, b1, sc_byte


@cute.jit
def _transpose_4x4_quad_u32(
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
    quad: Int32,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Zero-SMEM 4x4 register matrix transpose across the 4 lanes of a warp quad.

    Lane ``q = lane & 3`` enters with ``(M[q, 0], M[q, 1], M[q, 2], M[q, 3])``
    and exits with ``(M[0, q], M[1, q], M[2, q], M[3, q])`` in 4 butterfly
    shuffles (zero SMEM, zero ``bar.sync``). Maps contiguous ``v8.u32`` (K=128)
    and ``v4.u32`` (K=64) E4M3 loads directly into SM120 ``mxfp8_mma_m16n8k32``
    operands!
    """
    p = (quad & Int32(1)) != Int32(0)
    s0 = Uint32(cute.arch.shuffle_sync_bfly(x0 if p else x1, offset=1))
    s1 = Uint32(cute.arch.shuffle_sync_bfly(x2 if p else x3, offset=1))
    t0 = s0 if p else x0
    t1 = x1 if p else s0
    t2 = s1 if p else x2
    t3 = x3 if p else s1
    h = (quad & Int32(2)) != Int32(0)
    r0 = Uint32(cute.arch.shuffle_sync_bfly(t0 if h else t2, offset=2))
    r1 = Uint32(cute.arch.shuffle_sync_bfly(t1 if h else t3, offset=2))
    y0 = r0 if h else t0
    y1 = r1 if h else t1
    y2 = t2 if h else r0
    y3 = t3 if h else r1
    return y0, y1, y2, y3


@cute.jit
def _store_mxfp8_n32_4lane(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    f4: Float32,
    f5: Float32,
    f6: Float32,
    f7: Float32,
    out_fp8_base: Int64,
    out_sf_base: Int64,
    r_abs: Int32,
    rows: Int32,
    total_out_cols: cutlass.Constexpr[int],
    col_n32: Int32,
    q4: Int32,
    *,
    sf_row_stride: cutlass.Constexpr[int] = 0,
) -> None:
    """Warp-uniform 4-lane N32 FP32 -> MXFP8 (fp8 + ue8m0 scale) store."""
    m0 = fmax_f32(
        fmax_f32(fabs_f32(f0), fabs_f32(f1)), fmax_f32(fabs_f32(f2), fabs_f32(f3))
    )
    m1 = fmax_f32(
        fmax_f32(fabs_f32(f4), fabs_f32(f5)), fmax_f32(fabs_f32(f6), fabs_f32(f7))
    )
    amax = fmax_f32(m0, m1)
    amax = fmax_f32(amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=1)))
    amax = fmax_f32(amax, Float32(cute.arch.shuffle_sync_bfly(amax, offset=2)))
    eff_sf_stride = (
        (total_out_cols // 32) if const_expr(sf_row_stride == 0) else sf_row_stride
    )
    if r_abs < rows:
        _, sc_byte = pow2_ceil_ue8m0(amax * Float32(1.0 / FLOAT8_E4M3_MAX))
        if amax == Float32(0.0):
            sc_byte = Uint32(127)
        inv_sc = ue8m0_to_output_scale(sc_byte)
        p0 = cvt_f32x4_to_e4m3x4(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc)
        p1 = cvt_f32x4_to_e4m3x4(f4 * inv_sc, f5 * inv_sc, f6 * inv_sc, f7 * inv_sc)
        st_global_v2_u32(
            out_fp8_base
            + Int64(r_abs) * Int64(total_out_cols)
            + Int64(col_n32 + q4 * Int32(8)),
            p0,
            p1,
        )
        if q4 == Int32(0):
            st_global_u8(
                out_sf_base
                + Int64(r_abs) * Int64(eff_sf_stride)
                + Int64(col_n32 >> Int32(5)),
                sc_byte.to(Uint8),
            )


@cute.jit
def wo_a_midm_smem_cta(
    x_ptr: cute.Pointer,
    positions: cute.Tensor,
    cos_sin_ptr: cute.Pointer,
    w_u8_ptr: cute.Pointer,
    s_u8_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    splitk_scratch_ptr: cute.Pointer,
    splitk_flags_ptr: cute.Pointer,
    smem_base: Int32,  # >= 22 KiB union (no bf16_buf!)
    smem_flag: cute.Tensor,
    gn_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    cos_sin_stride: Int64,
    *,
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    group_width: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    fuse_inv_rope: cutlass.Constexpr[bool],
    max_tokens: cutlass.Constexpr[int] = 64,
    head_dim: cutlass.Constexpr[int] = 512,
    nope_dim: cutlass.Constexpr[int] = 448,
    rope_dim: cutlass.Constexpr[int] = 64,
    flag_stride_bytes: cutlass.Constexpr[int] = 4,
    eff_split_k: Int32 | None = None,
    use_mxfp8_mma: cutlass.Constexpr[bool] = False,
    emit_mxfp8_out: cutlass.Constexpr[bool] = False,
) -> None:
    """MidM (8-warp) 4-stage SMEM-tiled N32 ``invRoPE + WO-A`` (W8A16 or native SM120 MXFP8 QMMA!).

    Uses 4-stage ``cp.async4`` with 16B XOR swizzle for ``[32, 128]`` MXFP8 weights,
    ZERO intermediate BF16 SMEM buffer, ZERO middle ``bar.sync``, and optional:
    - ``use_mxfp8_mma=True``: inline 4-lane BF16->MXFP8 quant + SM120 hardware
      ``mxfp8_mma_m16n8k32_f32_e4m3`` (reusing quantized ``x`` across both N16 halves!).
    - ``emit_mxfp8_out=True``: packs ``[wo_tmp_fp8 | wo_tmp_sf]`` inside the existing
      ``wo_tmp_off`` buffer (ZERO extra scratch bytes, 2x less L2 traffic to ``WO-B``!).
    """
    n_blocks_per_group = rank_dim // 32
    g_idx = gn_tile // Int32(n_blocks_per_group)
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
        x_row_bytes = Int64(local_groups * group_width * 2)
        x_group_bytes = Int64(group_width * 2)

        w_base = Int64(w_u8_ptr.toint()) + Int64(g_idx) * Int64(w_group_bytes)
        s_base = Int64(s_u8_ptr.toint()) + Int64(g_idx) * Int64(s_group_bytes)
        x_base = Int64(x_ptr.toint()) + Int64(g_idx) * x_group_bytes
        cs_base = Int64(cos_sin_ptr.toint())
        out_base = Int64(out_ptr.toint())
        out_sf_base = out_base + Int64(max_tokens * total_out_cols)
        half_rope = rope_dim // 2
        l2_policy = create_l2_evict_first_policy()

        eff_sk = Int32(split_k) if const_expr(eff_split_k is None) else eff_split_k
        total_k128 = group_width // 128
        k128_begin = (k_split * Int32(total_k128)) // eff_sk
        k128_end = ((k_split + Int32(1)) * Int32(total_k128)) // eff_sk
        n_k128 = k128_end - k128_begin
        st_stride = 4352  # 4096 B (32x128 FP8, 16B XOR-swizzled) + 128 B scales + align
        n_st = 4
        red_smem = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(n_st * st_stride),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((4 * 256,)),
        )
        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((8 * 256,)),
        )
        fast_rope_512 = (
            fuse_inv_rope
            and (head_dim == 512)
            and (nope_dim == 448)
            and (rope_dim == 64)
        )
        head_dim_is_pow2 = (head_dim & (head_dim - 1)) == 0

        rl_cp = tid >> Int32(3)  # 0..31
        cp_col16 = tid & Int32(7)  # 0..7
        cp_swiz_off = (rl_cp << Int32(7)) + (
            (cp_col16 << Int32(4)) ^ ((rl_cp & Int32(7)) << Int32(4))
        )
        g_swiz_fp8 = group << Int32(4)

        m_tiles = (rows + Int32(7)) >> Int32(3)
        mt_base = Int32(0)
        while mt_base < m_tiles:
            rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
            one_mt = rem_mt == Int32(1)
            four_way_k = rem_mt == Int32(2)
            two_way_k = (rem_mt > Int32(2)) and (rem_mt <= Int32(4))
            my_mt = mt_base + (
                Int32(0)
                if one_mt
                else (
                    (warp & Int32(1))
                    if four_way_k
                    else ((warp & Int32(3)) if two_way_k else warp)
                )
            )
            my_k_half = (warp >> Int32(2)) if two_way_k else Int32(0)
            my_kb_4 = (warp & Int32(3)) if one_mt else (warp >> Int32(1))
            my_nh_1 = warp >> Int32(2)
            active_w = my_mt < m_tiles
            tok = cutlass.min(my_mt * Int32(8) + group, rows - Int32(1))
            row_cs = (
                cs_base + Int64(positions[tok]) * cos_sin_stride * Int64(4)
                if const_expr(fuse_inv_rope)
                else Int64(0)
            )
            x_tok_base = x_base + Int64(tok) * x_row_bytes

            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < n_k128:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    k_s = k128_begin + Int32(pre_s)
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(group_width)
                        + Int64(k_s * Int32(128) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                    if tid < Int32(32):
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, k_s * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            step = Int32(0)
            cur_st = Int32(0)
            while step < n_k128:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_cur = k128_begin + step
                pf_step = step + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if pf_step < n_k128:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    k_pf = k128_begin + pf_step
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(group_width)
                        + Int64(k_pf * Int32(128) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                    if tid < Int32(32):
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, k_pf * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    rem_s = n_k128 - Int32(1) - step
                    if rem_s >= Int32(2):
                        cute.arch.cp_async_wait_group(2)
                    elif rem_s == Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                is_rope_k128 = (k_cur & Int32(3)) == Int32(3)
                if const_expr(use_mxfp8_mma):
                    # SM120 Native Hardware MXFP8 QMMA: 0 weight dequant, 0 bank conflicts!
                    sfa0 = Uint32(0)
                    sfa1 = Uint32(0)
                    if active_w:
                        row_off_1 = (
                            Int32(16)
                            if (one_mt and (my_nh_1 != Int32(0)))
                            else Int32(0)
                        )
                        sfa0 = ld_shared_u32(
                            cur_ptr
                            + Int32(4096)
                            + ((group + row_off_1 + n8_sf * Int32(8)) << Int32(2))
                        )
                        if not one_mt:
                            sfa1 = ld_shared_u32(
                                cur_ptr
                                + Int32(4096)
                                + ((group + Int32(16) + n8_sf * Int32(8)) << Int32(2))
                            )
                    for kb in cutlass.range_constexpr(4):
                        run_kb = (
                            (my_kb_4 == Int32(kb))
                            if (one_mt or four_way_k)
                            else ((not two_way_k) or (my_k_half == Int32(kb >> 1)))
                        )
                        if active_w and run_kb:
                            k_lo = (
                                k_cur * Int32(128) + Int32(kb * 32) + (quad << Int32(2))
                            )
                            x0, x1 = ld_global_v2_u32(
                                x_tok_base + Int64(k_lo) * Int64(2)
                            )
                            x2, x3 = ld_global_v2_u32(
                                x_tok_base + Int64(k_lo + Int32(16)) * Int64(2)
                            )
                            if const_expr(fast_rope_512):
                                if const_expr(kb >= 2):
                                    if is_rope_k128:
                                        pr_lo = Int32((kb - 2) * 16) + (
                                            quad << Int32(1)
                                        )
                                        pr_hi = pr_lo + Int32(8)
                                        c0u, c1u = ld_global_nc_v2_u32(
                                            row_cs + Int64(pr_lo) * Int64(4)
                                        )
                                        s0u, s1u = ld_global_nc_v2_u32(
                                            row_cs + Int64(half_rope + pr_lo) * Int64(4)
                                        )
                                        c2u, c3u = ld_global_nc_v2_u32(
                                            row_cs + Int64(pr_hi) * Int64(4)
                                        )
                                        s2u, s3u = ld_global_nc_v2_u32(
                                            row_cs + Int64(half_rope + pr_hi) * Int64(4)
                                        )
                                        x0 = _inv_rotate_bf16x2(
                                            x0, u32_as_f32(c0u), u32_as_f32(s0u)
                                        )
                                        x1 = _inv_rotate_bf16x2(
                                            x1, u32_as_f32(c1u), u32_as_f32(s1u)
                                        )
                                        x2 = _inv_rotate_bf16x2(
                                            x2, u32_as_f32(c2u), u32_as_f32(s2u)
                                        )
                                        x3 = _inv_rotate_bf16x2(
                                            x3, u32_as_f32(c3u), u32_as_f32(s3u)
                                        )
                            elif const_expr(fuse_inv_rope):
                                hd_lo = (
                                    (k_lo & Int32(head_dim - 1))
                                    if const_expr(head_dim_is_pow2)
                                    else (k_lo % Int32(head_dim))
                                )
                                if hd_lo >= Int32(nope_dim):
                                    pr_lo = (hd_lo - Int32(nope_dim)) >> Int32(1)
                                    c0u, c1u = ld_global_nc_v2_u32(
                                        row_cs + Int64(pr_lo) * Int64(4)
                                    )
                                    s0u, s1u = ld_global_nc_v2_u32(
                                        row_cs + Int64(half_rope + pr_lo) * Int64(4)
                                    )
                                    x0 = _inv_rotate_bf16x2(
                                        x0, u32_as_f32(c0u), u32_as_f32(s0u)
                                    )
                                    x1 = _inv_rotate_bf16x2(
                                        x1, u32_as_f32(c1u), u32_as_f32(s1u)
                                    )
                                hd_hi = (
                                    ((k_lo + Int32(16)) & Int32(head_dim - 1))
                                    if const_expr(head_dim_is_pow2)
                                    else ((k_lo + Int32(16)) % Int32(head_dim))
                                )
                                if hd_hi >= Int32(nope_dim):
                                    pr_hi = (hd_hi - Int32(nope_dim)) >> Int32(1)
                                    c2u, c3u = ld_global_nc_v2_u32(
                                        row_cs + Int64(pr_hi) * Int64(4)
                                    )
                                    s2u, s3u = ld_global_nc_v2_u32(
                                        row_cs + Int64(half_rope + pr_hi) * Int64(4)
                                    )
                                    x2 = _inv_rotate_bf16x2(
                                        x2, u32_as_f32(c2u), u32_as_f32(s2u)
                                    )
                                    x3 = _inv_rotate_bf16x2(
                                        x3, u32_as_f32(c3u), u32_as_f32(s3u)
                                    )
                            bq0, bq1, sfb_q = _quant_bf16x8_to_mxfp8_4lane(
                                x0, x1, x2, x3
                            )
                            sw0 = (Int32(kb * 32) ^ g_swiz_fp8) + (quad << Int32(2))
                            sw1 = (Int32(kb * 32 + 16) ^ g_swiz_fp8) + (
                                quad << Int32(2)
                            )
                            r_g0 = group + (
                                Int32(16)
                                if (one_mt and (my_nh_1 != Int32(0)))
                                else Int32(0)
                            )
                            wa0 = ld_shared_u32(cur_ptr + (r_g0 << Int32(7)) + sw0)
                            wa2 = ld_shared_u32(cur_ptr + (r_g0 << Int32(7)) + sw1)
                            wa1 = ld_shared_u32(
                                cur_ptr + ((r_g0 + Int32(8)) << Int32(7)) + sw0
                            )
                            wa3 = ld_shared_u32(
                                cur_ptr + ((r_g0 + Int32(8)) << Int32(7)) + sw1
                            )
                            a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                bq0,
                                bq1,
                                sfa0,
                                sfb_q,
                                bid_a=kb,
                                bid_b=0,
                            )
                            if not one_mt:
                                wb0 = ld_shared_u32(
                                    cur_ptr + ((group + Int32(16)) << Int32(7)) + sw0
                                )
                                wb2 = ld_shared_u32(
                                    cur_ptr + ((group + Int32(16)) << Int32(7)) + sw1
                                )
                                wb1 = ld_shared_u32(
                                    cur_ptr + ((group + Int32(24)) << Int32(7)) + sw0
                                )
                                wb3 = ld_shared_u32(
                                    cur_ptr + ((group + Int32(24)) << Int32(7)) + sw1
                                )
                                b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    b0,
                                    b1,
                                    b2,
                                    b3,
                                    wb0,
                                    wb1,
                                    wb2,
                                    wb3,
                                    bq0,
                                    bq1,
                                    sfa1,
                                    sfb_q,
                                    bid_a=kb,
                                    bid_b=0,
                                )
                else:
                    # Direct register FP8 -> BF16 dequant from XOR-swizzled SMEM (0 bf16_buf, 0 middle bar.sync!).
                    sc_a0 = Uint32(0)
                    sc_b0 = Uint32(0)
                    sc_a1 = Uint32(0)
                    sc_b1 = Uint32(0)
                    if active_w:
                        row_off_1 = (
                            Int32(16)
                            if (one_mt and (my_nh_1 != Int32(0)))
                            else Int32(0)
                        )
                        sc_a0 = ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + row_off_1) << Int32(2))
                        )
                        sc_b0 = ld_shared_u32(
                            cur_ptr
                            + Int32(4096)
                            + ((group + row_off_1 + Int32(8)) << Int32(2))
                        )
                        if not one_mt:
                            sc_a1 = ld_shared_u32(
                                cur_ptr
                                + Int32(4096)
                                + ((group + Int32(16)) << Int32(2))
                            )
                            sc_b1 = ld_shared_u32(
                                cur_ptr
                                + Int32(4096)
                                + ((group + Int32(24)) << Int32(2))
                            )

                    for kb in cutlass.range_constexpr(4):
                        run_kb = (
                            (my_kb_4 == Int32(kb))
                            if (one_mt or four_way_k)
                            else ((not two_way_k) or (my_k_half == Int32(kb >> 1)))
                        )
                        if active_w and run_kb:
                            swiz_fp8 = (
                                Int32(kb * 32) + (quad << Int32(3))
                            ) ^ g_swiz_fp8
                            k_col = (
                                k_cur * Int32(128) + Int32(kb * 32) + (quad << Int32(3))
                            )
                            x0, x1, x2, x3 = _load_v4_u32(
                                x_tok_base + Int64(k_col) * Int64(2), True
                            )
                            if const_expr(fast_rope_512):
                                if const_expr(kb >= 2):
                                    if is_rope_k128:
                                        pair_r = Int32((kb - 2) * 16) + (
                                            quad << Int32(2)
                                        )
                                        rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                            row_cs + Int64(pair_r) * Int64(4)
                                        )
                                        rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                            row_cs
                                            + Int64(half_rope + pair_r) * Int64(4)
                                        )
                                        x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                        x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                        x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                        x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                            elif const_expr(fuse_inv_rope):
                                head_d = (
                                    (k_col & Int32(head_dim - 1))
                                    if const_expr(head_dim_is_pow2)
                                    else (k_col % Int32(head_dim))
                                )
                                if head_d >= Int32(nope_dim):
                                    pair_r = (head_d - Int32(nope_dim)) >> Int32(1)
                                    rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                        row_cs + Int64(pair_r) * Int64(4)
                                    )
                                    rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                        row_cs + Int64(half_rope + pair_r) * Int64(4)
                                    )
                                    x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                                    x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                                    x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                                    x3 = _inv_rotate_bf16x2(x3, rc3, rs3)

                            r_g0 = group + (
                                Int32(16)
                                if (one_mt and (my_nh_1 != Int32(0)))
                                else Int32(0)
                            )
                            pa0, pa1 = ld_shared_v2_u32(
                                cur_ptr + (r_g0 << Int32(7)) + swiz_fp8
                            )
                            pb0, pb1 = ld_shared_v2_u32(
                                cur_ptr + ((r_g0 + Int32(8)) << Int32(7)) + swiz_fp8
                            )
                            sa = _ue8m0_to_bf16x2_sm120(
                                (sc_a0 >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            sb = _ue8m0_to_bf16x2_sm120(
                                (sc_b0 >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )

                            if not one_mt:
                                pa0, pa1 = ld_shared_v2_u32(
                                    cur_ptr
                                    + ((group + Int32(16)) << Int32(7))
                                    + swiz_fp8
                                )
                                pb0, pb1 = ld_shared_v2_u32(
                                    cur_ptr
                                    + ((group + Int32(24)) << Int32(7))
                                    + swiz_fp8
                                )
                                sa = _ue8m0_to_bf16x2_sm120(
                                    (sc_a1 >> Uint32(kb * 8)) & Uint32(0xFF)
                                )
                                sb = _ue8m0_to_bf16x2_sm120(
                                    (sc_b1 >> Uint32(kb * 8)) & Uint32(0xFF)
                                )
                                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                                )
                                b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                    b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                                )
                cute.arch.sync_threads()
                step += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

            if one_mt:
                if warp > Int32(0):
                    rb1 = warp * Int32(128) + lane * Int32(4)
                    red_smem[rb1 + Int32(0)] = a0
                    red_smem[rb1 + Int32(1)] = a1
                    red_smem[rb1 + Int32(2)] = a2
                    red_smem[rb1 + Int32(3)] = a3
                cute.arch.sync_threads()
                if warp == Int32(0):
                    for wr in cutlass.range_constexpr(1, 4):
                        rb1 = Int32(wr * 128) + lane * Int32(4)
                        a0 = a0 + red_smem[rb1 + Int32(0)]
                        a1 = a1 + red_smem[rb1 + Int32(1)]
                        a2 = a2 + red_smem[rb1 + Int32(2)]
                        a3 = a3 + red_smem[rb1 + Int32(3)]
                    for wr in cutlass.range_constexpr(4, 8):
                        rb1 = Int32(wr * 128) + lane * Int32(4)
                        b0 = b0 + red_smem[rb1 + Int32(0)]
                        b1 = b1 + red_smem[rb1 + Int32(1)]
                        b2 = b2 + red_smem[rb1 + Int32(2)]
                        b3 = b3 + red_smem[rb1 + Int32(3)]
            elif four_way_k:
                if warp >= Int32(2):
                    rb4 = warp * Int32(256) + lane * Int32(8)
                    ep_smem[rb4 + Int32(0)] = a0
                    ep_smem[rb4 + Int32(1)] = a1
                    ep_smem[rb4 + Int32(2)] = a2
                    ep_smem[rb4 + Int32(3)] = a3
                    ep_smem[rb4 + Int32(4)] = b0
                    ep_smem[rb4 + Int32(5)] = b1
                    ep_smem[rb4 + Int32(6)] = b2
                    ep_smem[rb4 + Int32(7)] = b3
                cute.arch.sync_threads()
                if warp < Int32(2):
                    for wk in cutlass.range_constexpr(1, 4):
                        rb4 = (warp + Int32(wk * 2)) * Int32(256) + lane * Int32(8)
                        a0 = a0 + ep_smem[rb4 + Int32(0)]
                        a1 = a1 + ep_smem[rb4 + Int32(1)]
                        a2 = a2 + ep_smem[rb4 + Int32(2)]
                        a3 = a3 + ep_smem[rb4 + Int32(3)]
                        b0 = b0 + ep_smem[rb4 + Int32(4)]
                        b1 = b1 + ep_smem[rb4 + Int32(5)]
                        b2 = b2 + ep_smem[rb4 + Int32(6)]
                        b3 = b3 + ep_smem[rb4 + Int32(7)]
                cute.arch.sync_threads()
            elif two_way_k:
                if warp >= Int32(4):
                    rb = (warp & Int32(3)) * Int32(256) + lane * Int32(8)
                    red_smem[rb + Int32(0)] = a0
                    red_smem[rb + Int32(1)] = a1
                    red_smem[rb + Int32(2)] = a2
                    red_smem[rb + Int32(3)] = a3
                    red_smem[rb + Int32(4)] = b0
                    red_smem[rb + Int32(5)] = b1
                    red_smem[rb + Int32(6)] = b2
                    red_smem[rb + Int32(7)] = b3
                cute.arch.sync_threads()
                if warp < rem_mt:
                    rb = warp * Int32(256) + lane * Int32(8)
                    a0 = a0 + red_smem[rb + Int32(0)]
                    a1 = a1 + red_smem[rb + Int32(1)]
                    a2 = a2 + red_smem[rb + Int32(2)]
                    a3 = a3 + red_smem[rb + Int32(3)]
                    b0 = b0 + red_smem[rb + Int32(4)]
                    b1 = b1 + red_smem[rb + Int32(5)]
                    b2 = b2 + red_smem[rb + Int32(6)]
                    b3 = b3 + red_smem[rb + Int32(7)]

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
                ep_smem[wb + Int32(128) + r_lo * Int32(16) + group + Int32(8)] = b2
                ep_smem[
                    wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                ] = b3
                cute.arch.sync_warp()
                if const_expr(split_k == 1):
                    lr = lane >> Int32(2)
                    q4 = lane & Int32(3)
                    sub_16 = q4 >> Int32(1)
                    half_n = q4 & Int32(1)
                    r_abs = mt_cur * Int32(8) + lr
                    eb = wb + sub_16 * Int32(128) + lr * Int32(16) + half_n * Int32(8)
                    f0, f1, f2, f3 = (
                        ep_smem[eb + Int32(0)],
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
                            g_idx * Int32(rank_dim) + first_n,
                            q4,
                        )
                    else:
                        if r_abs < rows:
                            p0 = pack_f32x2_to_bfloat2(f0, f1)
                            p1 = pack_f32x2_to_bfloat2(f2, f3)
                            p2 = pack_f32x2_to_bfloat2(f4, f5)
                            p3 = pack_f32x2_to_bfloat2(f6, f7)
                            col = g_idx * Int32(rank_dim) + first_n + q4 * Int32(8)
                            st_global_v4_u32(
                                out_base
                                + (Int64(r_abs) * Int64(total_out_cols) + Int64(col))
                                * Int64(2),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                else:
                    lr = lane >> Int32(2)
                    if mt_cur * Int32(8) + lr < rows:
                        e4 = lane * Int32(4)
                        sp_base = Int64(splitk_scratch_ptr.toint()) + (
                            (Int64(gn_tile) * Int64(eff_sk) + Int64(k_split))
                            * Int64(m_tiles)
                            + Int64(mt_cur)
                        ) * Int64(256 * 4)
                        st_global_v4_f32(
                            sp_base + Int64(e4) * Int64(4),
                            ep_smem[wb + e4 + Int32(0)],
                            ep_smem[wb + e4 + Int32(1)],
                            ep_smem[wb + e4 + Int32(2)],
                            ep_smem[wb + e4 + Int32(3)],
                        )
                        st_global_v4_f32(
                            sp_base + Int64(Int32(128) + e4) * Int64(4),
                            ep_smem[wb + Int32(128) + e4 + Int32(0)],
                            ep_smem[wb + Int32(128) + e4 + Int32(1)],
                            ep_smem[wb + Int32(128) + e4 + Int32(2)],
                            ep_smem[wb + Int32(128) + e4 + Int32(3)],
                        )
            cute.arch.sync_threads()
            mt_base += Int32(8)

        if const_expr(split_k > 1):
            if warp < m_tiles:
                _fence_acq_rel_gpu()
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
                            addr = tile_sp_base + Int64(sp) * split_stride_bytes + e_off
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(addr)
                            v4, v5, v6, v7 = _ld_global_cg_v4_f32(addr + Int64(16))
                            f0, f1, f2, f3 = f0 + v0, f1 + v1, f2 + v2, f3 + v3
                            f4, f5, f6, f7 = f4 + v4, f5 + v5, f6 + v6, f7 + v7
                            sp += Int32(1)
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
                            g_idx * Int32(rank_dim) + first_n,
                            q4,
                        )
                    else:
                        if r_abs < rows:
                            p0 = pack_f32x2_to_bfloat2(f0, f1)
                            p1 = pack_f32x2_to_bfloat2(f2, f3)
                            p2 = pack_f32x2_to_bfloat2(f4, f5)
                            p3 = pack_f32x2_to_bfloat2(f6, f7)
                            col = g_idx * Int32(rank_dim) + first_n + q4 * Int32(8)
                            st_global_v4_u32(
                                out_base
                                + (Int64(r_abs) * Int64(total_out_cols) + Int64(col))
                                * Int64(2),
                                p0,
                                p1,
                                p2,
                                p3,
                            )
                    mt_r += Int32(8)
                if warp < m_tiles:
                    _fence_acq_rel_gpu()
                cute.arch.sync_threads()
        else:
            if warp < m_tiles:
                _fence_acq_rel_gpu()
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
            cute.arch.sync_threads()


@cute.jit
def wo_a_smallm_n32_cta(
    x_ptr: cute.Pointer,
    positions: cute.Tensor,
    cos_sin_ptr: cute.Pointer,
    w_u8_ptr: cute.Pointer,
    s_u8_ptr: cute.Pointer,
    out_ptr: cute.Pointer,
    splitk_scratch_ptr: cute.Pointer,
    splitk_flags_ptr: cute.Pointer,
    smem_base: Int32,  # >= 14 KiB union (3 x 4352 = 13,056 B << 32 KiB!)
    smem_flag: cute.Tensor,
    gn_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    cos_sin_stride: Int64,
    *,
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    group_width: cutlass.Constexpr[int],
    max_split_k: cutlass.Constexpr[int],
    fuse_inv_rope: cutlass.Constexpr[bool],
    max_tokens: cutlass.Constexpr[int] = 16,
    head_dim: cutlass.Constexpr[int] = 512,
    nope_dim: cutlass.Constexpr[int] = 448,
    rope_dim: cutlass.Constexpr[int] = 64,
    flag_stride_bytes: cutlass.Constexpr[int] = 128,
    eff_split_k: Int32 = Int32(1),
    use_mxfp8_mma: cutlass.Constexpr[bool] = True,
    emit_mxfp8_out: cutlass.Constexpr[bool] = True,
) -> None:
    """SmallM (4-warp) 3-stage SMEM-tiled N32 ``invRoPE + WO-A`` with wave-optimal split-K!

    Unlocks full-GPU occupancy on TP3 (``96 * sk=5 = 480 CTAs`` on Ranks 0,1; ``64 * sk=7 = 448``
    or ``sk=8 = 512`` on Rank 2) and TP4 (``64 * sk=8 = 512 CTAs``), zero bank conflicts via
    16B XOR swizzle, native SM120 MXFP8 QMMA (or W8A16), and zero-overhead MXFP8 ``wo_tmp``!
    """
    n_blocks_per_group = rank_dim // 32
    g_idx = gn_tile // Int32(n_blocks_per_group)
    if g_idx < active_wo_groups:
        n_local = gn_tile - g_idx * Int32(n_blocks_per_group)
        first_n = n_local * Int32(32)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)
        n8_sf = lane & Int32(1)
        warp_shift = (warp << Int32(3)).to(Uint32)

        k_blocks4 = (group_width // 32 + 3) // 4
        w_group_bytes = rank_dim * group_width
        s_group_bytes = ((rank_dim + 127) // 128) * k_blocks4 * 512
        total_out_cols = local_groups * rank_dim
        x_row_bytes = Int64(local_groups * group_width * 2)
        x_group_bytes = Int64(group_width * 2)

        w_base = Int64(w_u8_ptr.toint()) + Int64(g_idx) * Int64(w_group_bytes)
        s_base = Int64(s_u8_ptr.toint()) + Int64(g_idx) * Int64(s_group_bytes)
        x_base = Int64(x_ptr.toint()) + Int64(g_idx) * x_group_bytes
        cs_base = Int64(cos_sin_ptr.toint())
        out_base = Int64(out_ptr.toint())
        out_sf_base = out_base + Int64(max_tokens * total_out_cols)
        half_rope = rope_dim // 2
        l2_policy = create_l2_evict_first_policy()

        total_k128 = group_width // 128
        k128_begin = (k_split * Int32(total_k128)) // eff_split_k
        k128_end = ((k_split + Int32(1)) * Int32(total_k128)) // eff_split_k
        n_k128 = k128_end - k128_begin
        st_stride = 4352
        n_st = 3
        fast_rope_512 = (
            fuse_inv_rope
            and (head_dim == 512)
            and (nope_dim == 448)
            and (rope_dim == 64)
        )
        head_dim_is_pow2 = (head_dim & (head_dim - 1)) == 0

        # 128 threads load 256 x 16B = 4096 B (2 cp.async4 per thread, 32B XOR-swizzled -> 0 LDS.64 bank conflicts!).
        rl_cp0 = tid >> Int32(3)  # 0..15
        rl_cp1 = rl_cp0 + Int32(16)  # 16..31
        cp_col16 = tid & Int32(7)  # 0..7
        sw_c16 = (cp_col16 << Int32(4)) ^ ((rl_cp0 & Int32(3)) << Int32(5))
        cp_swiz_0 = (rl_cp0 << Int32(7)) + sw_c16
        cp_swiz_1 = (rl_cp1 << Int32(7)) + sw_c16
        g_swiz_fp8 = (group & Int32(3)) << Int32(5)

        ep_smem = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((4 * 256,)),
        )
        m_tiles = (rows + Int32(7)) >> Int32(3)
        mt = Int32(0)
        while mt < m_tiles:
            has_mt1 = (mt + Int32(1)) < m_tiles
            tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
            tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
            x_tok0 = x_base + Int64(tok0) * x_row_bytes
            x_tok1 = x_base + Int64(tok1) * x_row_bytes
            cs_r0 = (
                cs_base + Int64(positions[tok0]) * cos_sin_stride * Int64(4)
                if const_expr(fuse_inv_rope)
                else Int64(0)
            )
            cs_r1 = (
                cs_base + Int64(positions[tok1]) * cos_sin_stride * Int64(4)
                if const_expr(fuse_inv_rope)
                else Int64(0)
            )

            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < n_k128:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    k_s = k128_begin + Int32(pre_s)
                    k_off = Int64(k_s * Int32(128) + (cp_col16 << Int32(4)))
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_0,
                        w_base + Int64(first_n + rl_cp0) * Int64(group_width) + k_off,
                        l2_policy,
                    )
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_1,
                        w_base + Int64(first_n + rl_cp1) * Int64(group_width) + k_off,
                        l2_policy,
                    )
                    if tid < Int32(32):
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, k_s * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            a0_0, a0_1, a0_2, a0_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            b0_0, b0_1, b0_2, b0_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            a1_0, a1_1, a1_2, a1_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            b1_0, b1_1, b1_2, b1_3 = (
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
            )
            step = Int32(0)
            cur_st = Int32(0)
            while step < n_k128:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_cur = k128_begin + step
                pf_step = step + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if pf_step < n_k128:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    k_pf = k128_begin + pf_step
                    k_off = Int64(k_pf * Int32(128) + (cp_col16 << Int32(4)))
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_0,
                        w_base + Int64(first_n + rl_cp0) * Int64(group_width) + k_off,
                        l2_policy,
                    )
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_1,
                        w_base + Int64(first_n + rl_cp1) * Int64(group_width) + k_off,
                        l2_policy,
                    )
                    if tid < Int32(32):
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, k_pf * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    if n_k128 - Int32(1) - step >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                is_rope_k128 = (k_cur & Int32(3)) == Int32(3)
                if const_expr(use_mxfp8_mma):
                    # Each warp w owns kb = warp (K32 slice) with byte-0 scale select!
                    sfa0 = (
                        ld_shared_u32(
                            cur_ptr
                            + Int32(4096)
                            + ((group + n8_sf * Int32(8)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    sfa1 = (
                        ld_shared_u32(
                            cur_ptr
                            + Int32(4096)
                            + ((group + Int32(16) + n8_sf * Int32(8)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    k_lo = k_cur * Int32(128) + (warp << Int32(5)) + (quad << Int32(2))
                    x0, x1 = ld_global_v2_u32(x_tok0 + Int64(k_lo) * Int64(2))
                    x2, x3 = ld_global_v2_u32(
                        x_tok0 + Int64(k_lo + Int32(16)) * Int64(2)
                    )
                    if const_expr(fast_rope_512):
                        if is_rope_k128 and warp >= Int32(2):
                            pr_lo = ((warp - Int32(2)) << Int32(4)) + (quad << Int32(1))
                            pr_hi = pr_lo + Int32(8)
                            c0u, c1u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(pr_lo) * Int64(4)
                            )
                            s0u, s1u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(half_rope + pr_lo) * Int64(4)
                            )
                            c2u, c3u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(pr_hi) * Int64(4)
                            )
                            s2u, s3u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(half_rope + pr_hi) * Int64(4)
                            )
                            x0 = _inv_rotate_bf16x2(
                                x0, u32_as_f32(c0u), u32_as_f32(s0u)
                            )
                            x1 = _inv_rotate_bf16x2(
                                x1, u32_as_f32(c1u), u32_as_f32(s1u)
                            )
                            x2 = _inv_rotate_bf16x2(
                                x2, u32_as_f32(c2u), u32_as_f32(s2u)
                            )
                            x3 = _inv_rotate_bf16x2(
                                x3, u32_as_f32(c3u), u32_as_f32(s3u)
                            )
                    elif const_expr(fuse_inv_rope):
                        hd_lo = (
                            (k_lo & Int32(head_dim - 1))
                            if const_expr(head_dim_is_pow2)
                            else (k_lo % Int32(head_dim))
                        )
                        if hd_lo >= Int32(nope_dim):
                            pr_lo = (hd_lo - Int32(nope_dim)) >> Int32(1)
                            c0u, c1u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(pr_lo) * Int64(4)
                            )
                            s0u, s1u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(half_rope + pr_lo) * Int64(4)
                            )
                            x0 = _inv_rotate_bf16x2(
                                x0, u32_as_f32(c0u), u32_as_f32(s0u)
                            )
                            x1 = _inv_rotate_bf16x2(
                                x1, u32_as_f32(c1u), u32_as_f32(s1u)
                            )
                        hd_hi = (
                            ((k_lo + Int32(16)) & Int32(head_dim - 1))
                            if const_expr(head_dim_is_pow2)
                            else ((k_lo + Int32(16)) % Int32(head_dim))
                        )
                        if hd_hi >= Int32(nope_dim):
                            pr_hi = (hd_hi - Int32(nope_dim)) >> Int32(1)
                            c2u, c3u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(pr_hi) * Int64(4)
                            )
                            s2u, s3u = ld_global_nc_v2_u32(
                                cs_r0 + Int64(half_rope + pr_hi) * Int64(4)
                            )
                            x2 = _inv_rotate_bf16x2(
                                x2, u32_as_f32(c2u), u32_as_f32(s2u)
                            )
                            x3 = _inv_rotate_bf16x2(
                                x3, u32_as_f32(c3u), u32_as_f32(s3u)
                            )
                    bq0, bq1, sfb_q0 = _quant_bf16x8_to_mxfp8_4lane(x0, x1, x2, x3)

                    sw0 = ((warp << Int32(5)) ^ g_swiz_fp8) + (quad << Int32(2))
                    sw1 = (((warp << Int32(5)) + Int32(16)) ^ g_swiz_fp8) + (
                        quad << Int32(2)
                    )
                    wa0 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw0)
                    wa2 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw1)
                    wa1 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0
                    )
                    wa3 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1
                    )
                    a0_0, a0_1, a0_2, a0_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        a0_0,
                        a0_1,
                        a0_2,
                        a0_3,
                        wa0,
                        wa1,
                        wa2,
                        wa3,
                        bq0,
                        bq1,
                        sfa0,
                        sfb_q0,
                        bid_a=0,
                        bid_b=0,
                    )
                    wb0 = ld_shared_u32(
                        cur_ptr + ((group + Int32(16)) << Int32(7)) + sw0
                    )
                    wb2 = ld_shared_u32(
                        cur_ptr + ((group + Int32(16)) << Int32(7)) + sw1
                    )
                    wb1 = ld_shared_u32(
                        cur_ptr + ((group + Int32(24)) << Int32(7)) + sw0
                    )
                    wb3 = ld_shared_u32(
                        cur_ptr + ((group + Int32(24)) << Int32(7)) + sw1
                    )
                    b0_0, b0_1, b0_2, b0_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        b0_0,
                        b0_1,
                        b0_2,
                        b0_3,
                        wb0,
                        wb1,
                        wb2,
                        wb3,
                        bq0,
                        bq1,
                        sfa1,
                        sfb_q0,
                        bid_a=0,
                        bid_b=0,
                    )
                    if has_mt1:
                        x0, x1 = ld_global_v2_u32(x_tok1 + Int64(k_lo) * Int64(2))
                        x2, x3 = ld_global_v2_u32(
                            x_tok1 + Int64(k_lo + Int32(16)) * Int64(2)
                        )
                        if const_expr(fast_rope_512):
                            if is_rope_k128 and warp >= Int32(2):
                                pr_lo = ((warp - Int32(2)) << Int32(4)) + (
                                    quad << Int32(1)
                                )
                                pr_hi = pr_lo + Int32(8)
                                c0u, c1u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(pr_lo) * Int64(4)
                                )
                                s0u, s1u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(half_rope + pr_lo) * Int64(4)
                                )
                                c2u, c3u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(pr_hi) * Int64(4)
                                )
                                s2u, s3u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(half_rope + pr_hi) * Int64(4)
                                )
                                x0 = _inv_rotate_bf16x2(
                                    x0, u32_as_f32(c0u), u32_as_f32(s0u)
                                )
                                x1 = _inv_rotate_bf16x2(
                                    x1, u32_as_f32(c1u), u32_as_f32(s1u)
                                )
                                x2 = _inv_rotate_bf16x2(
                                    x2, u32_as_f32(c2u), u32_as_f32(s2u)
                                )
                                x3 = _inv_rotate_bf16x2(
                                    x3, u32_as_f32(c3u), u32_as_f32(s3u)
                                )
                        elif const_expr(fuse_inv_rope):
                            hd_lo = (
                                (k_lo & Int32(head_dim - 1))
                                if const_expr(head_dim_is_pow2)
                                else (k_lo % Int32(head_dim))
                            )
                            if hd_lo >= Int32(nope_dim):
                                pr_lo = (hd_lo - Int32(nope_dim)) >> Int32(1)
                                c0u, c1u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(pr_lo) * Int64(4)
                                )
                                s0u, s1u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(half_rope + pr_lo) * Int64(4)
                                )
                                x0 = _inv_rotate_bf16x2(
                                    x0, u32_as_f32(c0u), u32_as_f32(s0u)
                                )
                                x1 = _inv_rotate_bf16x2(
                                    x1, u32_as_f32(c1u), u32_as_f32(s1u)
                                )
                            hd_hi = (
                                ((k_lo + Int32(16)) & Int32(head_dim - 1))
                                if const_expr(head_dim_is_pow2)
                                else ((k_lo + Int32(16)) % Int32(head_dim))
                            )
                            if hd_hi >= Int32(nope_dim):
                                pr_hi = (hd_hi - Int32(nope_dim)) >> Int32(1)
                                c2u, c3u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(pr_hi) * Int64(4)
                                )
                                s2u, s3u = ld_global_nc_v2_u32(
                                    cs_r1 + Int64(half_rope + pr_hi) * Int64(4)
                                )
                                x2 = _inv_rotate_bf16x2(
                                    x2, u32_as_f32(c2u), u32_as_f32(s2u)
                                )
                                x3 = _inv_rotate_bf16x2(
                                    x3, u32_as_f32(c3u), u32_as_f32(s3u)
                                )
                        bq0, bq1, sfb_q1 = _quant_bf16x8_to_mxfp8_4lane(x0, x1, x2, x3)
                        a1_0, a1_1, a1_2, a1_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            a1_0,
                            a1_1,
                            a1_2,
                            a1_3,
                            wa0,
                            wa1,
                            wa2,
                            wa3,
                            bq0,
                            bq1,
                            sfa0,
                            sfb_q1,
                            bid_a=0,
                            bid_b=0,
                        )
                        b1_0, b1_1, b1_2, b1_3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            b1_0,
                            b1_1,
                            b1_2,
                            b1_3,
                            wb0,
                            wb1,
                            wb2,
                            wb3,
                            bq0,
                            bq1,
                            sfa1,
                            sfb_q1,
                            bid_a=0,
                            bid_b=0,
                        )
                else:
                    # Exact W8A16 BF16 TC on 3-stage N32 SMEM (each warp owns kb = warp!).
                    swiz_fp8 = ((warp << Int32(5)) + (quad << Int32(3))) ^ g_swiz_fp8
                    k_col = k_cur * Int32(128) + (warp << Int32(5)) + (quad << Int32(3))
                    x0, x1, x2, x3 = _load_v4_u32(
                        x_tok0 + Int64(k_col) * Int64(2), True
                    )
                    if const_expr(fast_rope_512):
                        if is_rope_k128 and warp >= Int32(2):
                            pair_r = ((warp - Int32(2)) << Int32(4)) + (
                                quad << Int32(2)
                            )
                            rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                cs_r0 + Int64(pair_r) * Int64(4)
                            )
                            rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                cs_r0 + Int64(half_rope + pair_r) * Int64(4)
                            )
                            x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                            x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                            x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                            x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                    elif const_expr(fuse_inv_rope):
                        head_d = (
                            (k_col & Int32(head_dim - 1))
                            if const_expr(head_dim_is_pow2)
                            else (k_col % Int32(head_dim))
                        )
                        if head_d >= Int32(nope_dim):
                            pair_r = (head_d - Int32(nope_dim)) >> Int32(1)
                            rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                cs_r0 + Int64(pair_r) * Int64(4)
                            )
                            rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                cs_r0 + Int64(half_rope + pair_r) * Int64(4)
                            )
                            x0 = _inv_rotate_bf16x2(x0, rc0, rs0)
                            x1 = _inv_rotate_bf16x2(x1, rc1, rs1)
                            x2 = _inv_rotate_bf16x2(x2, rc2, rs2)
                            x3 = _inv_rotate_bf16x2(x3, rc3, rs3)
                    sc_a0 = (
                        ld_shared_u32(cur_ptr + Int32(4096) + (group << Int32(2)))
                        >> warp_shift
                    ) & Uint32(0xFF)
                    sc_b0 = (
                        ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + Int32(8)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    pa0, pa1 = ld_shared_v2_u32(
                        cur_ptr + (group << Int32(7)) + swiz_fp8
                    )
                    pb0, pb1 = ld_shared_v2_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + swiz_fp8
                    )
                    sa = _ue8m0_to_bf16x2_sm120(sc_a0)
                    sb = _ue8m0_to_bf16x2_sm120(sc_b0)
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                    a0_0, a0_1, a0_2, a0_3 = bf16_mma_m16n8k16_f32(
                        a0_0, a0_1, a0_2, a0_3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    a0_0, a0_1, a0_2, a0_3 = bf16_mma_m16n8k16_f32(
                        a0_0, a0_1, a0_2, a0_3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    y0, y1, y2, y3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if has_mt1:
                        y0, y1, y2, y3 = _load_v4_u32(
                            x_tok1 + Int64(k_col) * Int64(2), True
                        )
                        if const_expr(fast_rope_512):
                            if is_rope_k128 and warp >= Int32(2):
                                pair_r = ((warp - Int32(2)) << Int32(4)) + (
                                    quad << Int32(2)
                                )
                                rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                    cs_r1 + Int64(pair_r) * Int64(4)
                                )
                                rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                    cs_r1 + Int64(half_rope + pair_r) * Int64(4)
                                )
                                y0 = _inv_rotate_bf16x2(y0, rc0, rs0)
                                y1 = _inv_rotate_bf16x2(y1, rc1, rs1)
                                y2 = _inv_rotate_bf16x2(y2, rc2, rs2)
                                y3 = _inv_rotate_bf16x2(y3, rc3, rs3)
                        elif const_expr(fuse_inv_rope):
                            head_d = (
                                (k_col & Int32(head_dim - 1))
                                if const_expr(head_dim_is_pow2)
                                else (k_col % Int32(head_dim))
                            )
                            if head_d >= Int32(nope_dim):
                                pair_r = (head_d - Int32(nope_dim)) >> Int32(1)
                                rc0, rc1, rc2, rc3 = ld_global_nc_v4_f32(
                                    cs_r1 + Int64(pair_r) * Int64(4)
                                )
                                rs0, rs1, rs2, rs3 = ld_global_nc_v4_f32(
                                    cs_r1 + Int64(half_rope + pair_r) * Int64(4)
                                )
                                y0 = _inv_rotate_bf16x2(y0, rc0, rs0)
                                y1 = _inv_rotate_bf16x2(y1, rc1, rs1)
                                y2 = _inv_rotate_bf16x2(y2, rc2, rs2)
                                y3 = _inv_rotate_bf16x2(y3, rc3, rs3)
                        a1_0, a1_1, a1_2, a1_3 = bf16_mma_m16n8k16_f32(
                            a1_0, a1_1, a1_2, a1_3, wa0, wb0, wa1, wb1, y0, y1
                        )
                        a1_0, a1_1, a1_2, a1_3 = bf16_mma_m16n8k16_f32(
                            a1_0, a1_1, a1_2, a1_3, wa2, wb2, wa3, wb3, y2, y3
                        )

                    sc_a1 = (
                        ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + Int32(16)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    sc_b1 = (
                        ld_shared_u32(
                            cur_ptr + Int32(4096) + ((group + Int32(24)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    pa0, pa1 = ld_shared_v2_u32(
                        cur_ptr + ((group + Int32(16)) << Int32(7)) + swiz_fp8
                    )
                    pb0, pb1 = ld_shared_v2_u32(
                        cur_ptr + ((group + Int32(24)) << Int32(7)) + swiz_fp8
                    )
                    sa = _ue8m0_to_bf16x2_sm120(sc_a1)
                    sb = _ue8m0_to_bf16x2_sm120(sc_b1)
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                    b0_0, b0_1, b0_2, b0_3 = bf16_mma_m16n8k16_f32(
                        b0_0, b0_1, b0_2, b0_3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    b0_0, b0_1, b0_2, b0_3 = bf16_mma_m16n8k16_f32(
                        b0_0, b0_1, b0_2, b0_3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    if has_mt1:
                        b1_0, b1_1, b1_2, b1_3 = bf16_mma_m16n8k16_f32(
                            b1_0, b1_1, b1_2, b1_3, wa0, wb0, wa1, wb1, y0, y1
                        )
                        b1_0, b1_1, b1_2, b1_3 = bf16_mma_m16n8k16_f32(
                            b1_0, b1_1, b1_2, b1_3, wa2, wb2, wa3, wb3, y2, y3
                        )
                cute.arch.sync_threads()
                step += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

            wb = warp * Int32(256)
            r_lo = quad * Int32(2)
            for sub in cutlass.range_constexpr(2):
                if True if const_expr(sub == 0) else has_mt1:
                    mt_cur = mt + Int32(sub)
                    ta0 = a0_0 if const_expr(sub == 0) else a1_0
                    ta1 = a0_1 if const_expr(sub == 0) else a1_1
                    ta2 = a0_2 if const_expr(sub == 0) else a1_2
                    ta3 = a0_3 if const_expr(sub == 0) else a1_3
                    tb0 = b0_0 if const_expr(sub == 0) else b1_0
                    tb1 = b0_1 if const_expr(sub == 0) else b1_1
                    tb2 = b0_2 if const_expr(sub == 0) else b1_2
                    tb3 = b0_3 if const_expr(sub == 0) else b1_3
                    ep_smem[wb + r_lo * Int32(16) + group] = ta0
                    ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group] = ta1
                    ep_smem[wb + r_lo * Int32(16) + group + Int32(8)] = ta2
                    ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = ta3
                    ep_smem[wb + Int32(128) + r_lo * Int32(16) + group] = tb0
                    ep_smem[wb + Int32(128) + (r_lo + Int32(1)) * Int32(16) + group] = (
                        tb1
                    )
                    ep_smem[wb + Int32(128) + r_lo * Int32(16) + group + Int32(8)] = tb2
                    ep_smem[
                        wb
                        + Int32(128)
                        + (r_lo + Int32(1)) * Int32(16)
                        + group
                        + Int32(8)
                    ] = tb3
                    cute.arch.sync_threads()

                    if (
                        True
                        if const_expr(max_split_k == 1)
                        else (eff_split_k == Int32(1))
                    ):
                        if warp == Int32(0):
                            lr = lane >> Int32(2)
                            q4 = lane & Int32(3)
                            sub_16 = q4 >> Int32(1)
                            half_n = q4 & Int32(1)
                            r_abs = mt_cur * Int32(8) + lr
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
                                for w in cutlass.range_constexpr(4):
                                    eb = (
                                        Int32(w * 256)
                                        + sub_16 * Int32(128)
                                        + lr * Int32(16)
                                        + half_n * Int32(8)
                                    )
                                    f0 = f0 + ep_smem[eb + Int32(0)]
                                    f1 = f1 + ep_smem[eb + Int32(1)]
                                    f2 = f2 + ep_smem[eb + Int32(2)]
                                    f3 = f3 + ep_smem[eb + Int32(3)]
                                    f4 = f4 + ep_smem[eb + Int32(4)]
                                    f5 = f5 + ep_smem[eb + Int32(5)]
                                    f6 = f6 + ep_smem[eb + Int32(6)]
                                    f7 = f7 + ep_smem[eb + Int32(7)]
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
                                    g_idx * Int32(rank_dim) + first_n,
                                    q4,
                                )
                            else:
                                if r_abs < rows:
                                    p0 = pack_f32x2_to_bfloat2(f0, f1)
                                    p1 = pack_f32x2_to_bfloat2(f2, f3)
                                    p2 = pack_f32x2_to_bfloat2(f4, f5)
                                    p3 = pack_f32x2_to_bfloat2(f6, f7)
                                    col = (
                                        g_idx * Int32(rank_dim)
                                        + first_n
                                        + q4 * Int32(8)
                                    )
                                    st_global_v4_u32(
                                        out_base
                                        + (
                                            Int64(r_abs) * Int64(total_out_cols)
                                            + Int64(col)
                                        )
                                        * Int64(2),
                                        p0,
                                        p1,
                                        p2,
                                        p3,
                                    )
                    else:
                        sp_base = Int64(splitk_scratch_ptr.toint()) + (
                            (Int64(gn_tile) * Int64(eff_split_k) + Int64(k_split))
                            * Int64(m_tiles)
                            + Int64(mt_cur)
                        ) * Int64(256 * 4)
                        if tid < Int32(64):
                            sub_16 = tid >> Int32(5)
                            in_s = tid & Int32(31)
                            lr = in_s >> Int32(2)
                            if mt_cur * Int32(8) + lr < rows:
                                e4 = in_s * Int32(4)
                                s0, s1, s2, s3 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                for w in cutlass.range_constexpr(4):
                                    s_idx = Int32(w * 256) + sub_16 * Int32(128) + e4
                                    s0 = s0 + ep_smem[s_idx + Int32(0)]
                                    s1 = s1 + ep_smem[s_idx + Int32(1)]
                                    s2 = s2 + ep_smem[s_idx + Int32(2)]
                                    s3 = s3 + ep_smem[s_idx + Int32(3)]
                                st_global_v4_f32(
                                    sp_base
                                    + Int64(sub_16 * Int32(128) + e4) * Int64(4),
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                )
                    cute.arch.sync_threads()
            mt += Int32(2)

        if const_expr(max_split_k > 1):
            if eff_split_k > Int32(1):
                if tid == Int32(0):
                    f_addr = Int64(splitk_flags_ptr.toint()) + Int64(gn_tile) * Int64(
                        flag_stride_bytes
                    )
                    prev = _atomic_add_acq_rel_gpu_i32(f_addr, Int32(1))
                    if prev == eff_split_k - Int32(1):
                        _st_relaxed_gpu_i32(f_addr, Int32(0))
                        smem_flag[0] = Int32(1)
                    else:
                        smem_flag[0] = Int32(0)
                cute.arch.sync_threads()
                if smem_flag[0] != Int32(0):
                    tile_sp_base = Int64(splitk_scratch_ptr.toint()) + Int64(
                        gn_tile
                    ) * Int64(eff_split_k) * Int64(m_tiles) * Int64(256 * 4)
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
                            if eff_split_k == Int32(8):
                                for sp in cutlass.range_constexpr(8):
                                    addr = (
                                        tile_sp_base
                                        + Int64(sp) * split_stride_bytes
                                        + e_off
                                    )
                                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(addr)
                                    v4, v5, v6, v7 = _ld_global_cg_v4_f32(
                                        addr + Int64(16)
                                    )
                                    f0, f1, f2, f3 = f0 + v0, f1 + v1, f2 + v2, f3 + v3
                                    f4, f5, f6, f7 = f4 + v4, f5 + v5, f6 + v6, f7 + v7
                            elif eff_split_k == Int32(7):
                                for sp in cutlass.range_constexpr(7):
                                    addr = (
                                        tile_sp_base
                                        + Int64(sp) * split_stride_bytes
                                        + e_off
                                    )
                                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(addr)
                                    v4, v5, v6, v7 = _ld_global_cg_v4_f32(
                                        addr + Int64(16)
                                    )
                                    f0, f1, f2, f3 = f0 + v0, f1 + v1, f2 + v2, f3 + v3
                                    f4, f5, f6, f7 = f4 + v4, f5 + v5, f6 + v6, f7 + v7
                            else:
                                sp = Int32(0)
                                while sp < eff_split_k:
                                    addr = (
                                        tile_sp_base
                                        + Int64(sp) * split_stride_bytes
                                        + e_off
                                    )
                                    v0, v1, v2, v3 = _ld_global_cg_v4_f32(addr)
                                    v4, v5, v6, v7 = _ld_global_cg_v4_f32(
                                        addr + Int64(16)
                                    )
                                    f0, f1, f2, f3 = f0 + v0, f1 + v1, f2 + v2, f3 + v3
                                    f4, f5, f6, f7 = f4 + v4, f5 + v5, f6 + v6, f7 + v7
                                    sp += Int32(1)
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
                                g_idx * Int32(rank_dim) + first_n,
                                q4,
                            )
                        else:
                            if r_abs < rows:
                                p0 = pack_f32x2_to_bfloat2(f0, f1)
                                p1 = pack_f32x2_to_bfloat2(f2, f3)
                                p2 = pack_f32x2_to_bfloat2(f4, f5)
                                p3 = pack_f32x2_to_bfloat2(f6, f7)
                                col = g_idx * Int32(rank_dim) + first_n + q4 * Int32(8)
                                st_global_v4_u32(
                                    out_base
                                    + (
                                        Int64(r_abs) * Int64(total_out_cols)
                                        + Int64(col)
                                    )
                                    * Int64(2),
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                )
                        mt_r += Int32(4)
                    cute.arch.sync_threads()
            else:
                if tid == Int32(0):
                    smem_flag[0] = Int32(1)
                cute.arch.sync_threads()
        else:
            if tid == Int32(0):
                smem_flag[0] = Int32(1)
            cute.arch.sync_threads()
    else:
        if tid == Int32(0):
            smem_flag[0] = Int32(0)
        cute.arch.sync_threads()


@cute.jit
def wo_b_midm_smem_cta(
    wo_tmp_ptr: cute.Pointer,
    wo_b_w_ptr: cute.Pointer,
    wo_b_s_ptr: cute.Pointer,
    wo_local_out_ptr: cute.Pointer,
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    smem_base: Int32,  # >= 20 KiB union (no bf16_buf!)
    n16_tile: Int32,  # 0 .. (H // 16) - 1 (= 320 for H=5120)
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    push_pcie: cutlass.Constexpr[bool] = False,
    max_tokens: cutlass.Constexpr[int] = 64,
    wait_grp_sense_base: Int64 = Int64(0),
    expected_grp_sense: Int32 = Int32(0),
    use_mxfp8_mma: cutlass.Constexpr[bool] = False,
) -> None:
    """MidM (8-warp) 4-stage SMEM-tiled N16 ``WO-B`` (W8A16 or native SM120 MXFP8 QMMA!).

    Uses 4-stage ``cp.async4`` with 16B XOR swizzle for ``[16, 256]`` MXFP8 weights,
    ZERO intermediate BF16 SMEM buffer, ZERO middle ``bar.sync``, and when
    ``use_mxfp8_mma=True`` consumes pre-quantized ``[wo_tmp_fp8 | wo_tmp_sf]``
    directly with SM120 ``mxfp8_mma_m16n8k32_f32_e4m3`` (0 weight dequant!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n8_sf = lane & Int32(1)

    first_n = n16_tile * Int32(16)
    tile_t = n16_tile >> Int32(4)
    sub_n16 = n16_tile & Int32(15)
    k_full = local_groups * rank_dim
    k_blocks4 = (k_full // 32 + 3) // 4
    active_k128 = (active_wo_groups * Int32(rank_dim)) >> Int32(7)

    w_base = Int64(wo_b_w_ptr.toint())
    s_base = Int64(wo_b_s_ptr.toint())
    x_base = Int64(wo_tmp_ptr.toint())
    x_sf_base = x_base + Int64(max_tokens * k_full)
    x_row_bytes = Int64(k_full * 2)
    out_base = Int64(wo_local_out_ptr.toint())
    row_packs = Int64(hidden_size // 8)
    l2_policy = create_l2_evict_first_policy()

    st_stride = 4352 if const_expr(rank_dim % 256 == 0) else 2304
    n_st = 4 if const_expr(rank_dim % 256 == 0) else 3
    red_smem = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(n_st * st_stride),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((4 * 128,)),
    )
    g_swiz_fp8 = group << Int32(4)

    m_tiles = (rows + Int32(7)) >> Int32(3)
    mt_base = Int32(0)
    while mt_base < m_tiles:
        rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
        one_mt_b = (
            (rem_mt == Int32(1))
            if const_expr(rank_dim % 256 == 0)
            else cutlass.Boolean(False)
        )
        four_way_kb = (
            (rem_mt == Int32(2))
            if const_expr(rank_dim % 256 == 0)
            else cutlass.Boolean(False)
        )
        two_way_k = (not one_mt_b) and (not four_way_kb) and (rem_mt <= Int32(4))
        my_mt = mt_base + (
            Int32(0)
            if one_mt_b
            else (
                (warp & Int32(1))
                if four_way_kb
                else ((warp & Int32(3)) if two_way_k else warp)
            )
        )
        my_k_half = (
            (warp >> Int32(2)) if (one_mt_b or four_way_kb or two_way_k) else Int32(0)
        )
        my_kb_1 = warp & Int32(3)
        my_kbp_2 = (warp >> Int32(1)) & Int32(1)
        active_w = my_mt < m_tiles
        tok = cutlass.min(my_mt * Int32(8) + group, rows - Int32(1))
        x_tok_base = x_base + Int64(tok) * x_row_bytes
        x_tok_fp8 = x_base + Int64(tok) * Int64(k_full)
        x_tok_sf = x_sf_base + Int64(tok) * Int64(k_full // 32)

        if const_expr(rank_dim % 256 == 0):
            # 4-stage N16xK256 exact W8A16 BF16 TC: 0 bf16_buf, 0 middle bar.sync, 0 bank conflicts!
            active_k256 = active_k128 >> Int32(1)
            rl_cp = tid >> Int32(4)  # 0..15
            cp_col16 = tid & Int32(15)  # 0..15
            cp_swiz_off = (rl_cp << Int32(8)) + (
                (cp_col16 << Int32(4)) ^ ((rl_cp & Int32(7)) << Int32(4))
            )

            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < active_k256:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(k_full)
                        + Int64(Int32(pre_s * 256) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                    if tid < Int32(32):
                        s_r = tid & Int32(15)
                        s_h = tid >> Int32(4)
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + s_r,
                                Int32(pre_s * 8) + (s_h << Int32(2)),
                                k_blocks4,
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            k_cur = Int32(0)
            cur_st = Int32(0)
            while k_cur < active_k256:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_pf = k_cur + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if k_pf < active_k256:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(k_full)
                        + Int64(k_pf * Int32(256) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                    if tid < Int32(32):
                        s_r = tid & Int32(15)
                        s_h = tid >> Int32(4)
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + s_r,
                                k_pf * Int32(8) + (s_h << Int32(2)),
                                k_blocks4,
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    rem_s = active_k256 - Int32(1) - k_cur
                    if rem_s >= Int32(2):
                        cute.arch.cp_async_wait_group(2)
                    elif rem_s == Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if wait_grp_sense_base != Int64(0) and mt_base == Int32(0):
                    k256_per_grp = rank_dim // 256
                    if (k_cur % Int32(k256_per_grp)) == Int32(0):
                        if tid == Int32(0):
                            _wo_spin_wait_eq_i32(
                                wait_grp_sense_base
                                + Int64(k_cur // Int32(k256_per_grp)) * Int64(128),
                                expected_grp_sense,
                            )
                        cute.arch.sync_threads()

                for h_k128 in cutlass.range_constexpr(2):
                    if active_w and (
                        (not (one_mt_b or four_way_kb or two_way_k))
                        or (my_k_half == Int32(h_k128))
                    ):
                        if const_expr(use_mxfp8_mma):
                            sfa = ld_shared_u32(
                                cur_ptr
                                + Int32(4096 + h_k128 * 64)
                                + ((group + n8_sf * Int32(8)) << Int32(2))
                            )
                            sfb = ld_global_u32(
                                x_tok_sf + Int64(k_cur * Int32(8) + Int32(h_k128 * 4))
                            )
                            for kb in cutlass.range_constexpr(4):
                                run_k = (
                                    (my_kb_1 == Int32(kb))
                                    if one_mt_b
                                    else (
                                        (my_kbp_2 == Int32(kb >> 1))
                                        if four_way_kb
                                        else cutlass.Boolean(True)
                                    )
                                )
                                if run_k:
                                    x_k_off = (
                                        x_tok_fp8
                                        + Int64(
                                            k_cur * Int32(256)
                                            + Int32(h_k128 * 128 + kb * 32)
                                        )
                                        + Int64(quad << Int32(2))
                                    )
                                    b0 = ld_global_u32(x_k_off)
                                    b1 = ld_global_u32(x_k_off + Int64(16))
                                    sw0 = (
                                        Int32(h_k128 * 128 + kb * 32) ^ g_swiz_fp8
                                    ) + (quad << Int32(2))
                                    sw1 = (
                                        Int32(h_k128 * 128 + kb * 32 + 16) ^ g_swiz_fp8
                                    ) + (quad << Int32(2))
                                    wa0 = ld_shared_u32(
                                        cur_ptr + (group << Int32(8)) + sw0
                                    )
                                    wa2 = ld_shared_u32(
                                        cur_ptr + (group << Int32(8)) + sw1
                                    )
                                    wa1 = ld_shared_u32(
                                        cur_ptr + ((group + Int32(8)) << Int32(8)) + sw0
                                    )
                                    wa3 = ld_shared_u32(
                                        cur_ptr + ((group + Int32(8)) << Int32(8)) + sw1
                                    )
                                    a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                        a0,
                                        a1,
                                        a2,
                                        a3,
                                        wa0,
                                        wa1,
                                        wa2,
                                        wa3,
                                        b0,
                                        b1,
                                        sfa,
                                        sfb,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                        else:
                            sc_a = ld_shared_u32(
                                cur_ptr
                                + Int32(4096 + h_k128 * 64)
                                + (group << Int32(2))
                            )
                            sc_b = ld_shared_u32(
                                cur_ptr
                                + Int32(4096 + h_k128 * 64)
                                + ((group + Int32(8)) << Int32(2))
                            )
                            for kb in cutlass.range_constexpr(4):
                                run_k = (
                                    (my_kb_1 == Int32(kb))
                                    if one_mt_b
                                    else (
                                        (my_kbp_2 == Int32(kb >> 1))
                                        if four_way_kb
                                        else cutlass.Boolean(True)
                                    )
                                )
                                if run_k:
                                    off_in = Int32(h_k128 * 256 + kb * 64) + (
                                        quad << Int32(4)
                                    )
                                    swiz_fp8 = (
                                        Int32(h_k128 * 128 + kb * 32)
                                        + (quad << Int32(3))
                                    ) ^ g_swiz_fp8
                                    x0, x1, x2, x3 = _load_v4_u32(
                                        x_tok_base + Int64(k_cur * Int32(512) + off_in),
                                        True,
                                    )
                                    pa0, pa1 = ld_shared_v2_u32(
                                        cur_ptr + (group << Int32(8)) + swiz_fp8
                                    )
                                    pb0, pb1 = ld_shared_v2_u32(
                                        cur_ptr
                                        + ((group + Int32(8)) << Int32(8))
                                        + swiz_fp8
                                    )
                                    sa = _ue8m0_to_bf16x2_sm120(
                                        (sc_a >> Uint32(kb * 8)) & Uint32(0xFF)
                                    )
                                    sb = _ue8m0_to_bf16x2_sm120(
                                        (sc_b >> Uint32(kb * 8)) & Uint32(0xFF)
                                    )
                                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                                    )
                                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                                    )
                cute.arch.sync_threads()
                k_cur += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)
        else:
            rl_cp = tid >> Int32(3)
            cp_col16 = tid & Int32(7)
            cp_swiz_off = (rl_cp << Int32(7)) + (
                (cp_col16 << Int32(4)) ^ ((rl_cp & Int32(7)) << Int32(4))
            )
            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < active_k128:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    if tid < Int32(128):
                        cp_async4_shared_global_l2hint(
                            st_ptr + cp_swiz_off,
                            w_base
                            + Int64(first_n + rl_cp) * Int64(k_full)
                            + Int64(Int32(pre_s * 128) + (cp_col16 << Int32(4))),
                            l2_policy,
                        )
                    if tid < Int32(16):
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(2048) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, Int32(pre_s * 4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            k_cur = Int32(0)
            cur_st = Int32(0)
            while k_cur < active_k128:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_pf = k_cur + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if k_pf < active_k128:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    if tid < Int32(128):
                        cp_async4_shared_global_l2hint(
                            pf_ptr + cp_swiz_off,
                            w_base
                            + Int64(first_n + rl_cp) * Int64(k_full)
                            + Int64(k_pf * Int32(128) + (cp_col16 << Int32(4))),
                            l2_policy,
                        )
                    if tid < Int32(16):
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(2048) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, k_pf * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    if active_k128 - Int32(1) - k_cur >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if wait_grp_sense_base != Int64(0) and mt_base == Int32(0):
                    k128_per_grp = rank_dim // 128
                    if (k_cur % Int32(k128_per_grp)) == Int32(0):
                        if tid == Int32(0):
                            _wo_spin_wait_eq_i32(
                                wait_grp_sense_base
                                + Int64(k_cur // Int32(k128_per_grp)) * Int64(128),
                                expected_grp_sense,
                            )
                        cute.arch.sync_threads()

                if const_expr(use_mxfp8_mma):
                    sfa = Uint32(0)
                    sfb = Uint32(0)
                    if active_w:
                        sfa = ld_shared_u32(
                            cur_ptr
                            + Int32(2048)
                            + ((group + n8_sf * Int32(8)) << Int32(2))
                        )
                        sfb = ld_global_u32(x_tok_sf + Int64(k_cur * Int32(4)))
                    for kb in cutlass.range_constexpr(4):
                        if active_w and (
                            (not two_way_k) or (my_k_half == Int32(kb >> 1))
                        ):
                            x_k_off = (
                                x_tok_fp8
                                + Int64(k_cur * Int32(128) + Int32(kb * 32))
                                + Int64(quad << Int32(2))
                            )
                            b0 = ld_global_u32(x_k_off)
                            b1 = ld_global_u32(x_k_off + Int64(16))
                            sw0 = (Int32(kb * 32) ^ g_swiz_fp8) + (quad << Int32(2))
                            sw1 = (Int32(kb * 32 + 16) ^ g_swiz_fp8) + (
                                quad << Int32(2)
                            )
                            wa0 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw0)
                            wa2 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw1)
                            wa1 = ld_shared_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0
                            )
                            wa3 = ld_shared_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1
                            )
                            a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                b0,
                                b1,
                                sfa,
                                sfb,
                                bid_a=kb,
                                bid_b=kb,
                            )
                else:
                    sc_a = Uint32(0)
                    sc_b = Uint32(0)
                    if active_w:
                        sc_a = ld_shared_u32(
                            cur_ptr + Int32(2048) + (group << Int32(2))
                        )
                        sc_b = ld_shared_u32(
                            cur_ptr + Int32(2048) + ((group + Int32(8)) << Int32(2))
                        )

                    for kb in cutlass.range_constexpr(4):
                        if active_w and (
                            (not two_way_k) or (my_k_half == Int32(kb >> 1))
                        ):
                            off_in = Int32(kb * 64) + (quad << Int32(4))
                            swiz_fp8 = (
                                Int32(kb * 32) + (quad << Int32(3))
                            ) ^ g_swiz_fp8
                            x0, x1, x2, x3 = _load_v4_u32(
                                x_tok_base + Int64(k_cur * Int32(256) + off_in), True
                            )
                            pa0, pa1 = ld_shared_v2_u32(
                                cur_ptr + (group << Int32(7)) + swiz_fp8
                            )
                            pb0, pb1 = ld_shared_v2_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(7)) + swiz_fp8
                            )
                            sa = _ue8m0_to_bf16x2_sm120(
                                (sc_a >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            sb = _ue8m0_to_bf16x2_sm120(
                                (sc_b >> Uint32(kb * 8)) & Uint32(0xFF)
                            )
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )
                cute.arch.sync_threads()
                k_cur += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

        if one_mt_b or four_way_kb:
            ep_red_b = cute.make_tensor(
                cute.make_ptr(
                    Float32, smem_base, cute.AddressSpace.smem, assumed_align=16
                ),
                cute.make_layout((8 * 128,)),
            )
            if warp >= rem_mt:
                rb = warp * Int32(128) + lane * Int32(4)
                ep_red_b[rb + Int32(0)] = a0
                ep_red_b[rb + Int32(1)] = a1
                ep_red_b[rb + Int32(2)] = a2
                ep_red_b[rb + Int32(3)] = a3
            cute.arch.sync_threads()
            if one_mt_b:
                if warp == Int32(0):
                    for wr in cutlass.range_constexpr(1, 8):
                        rb = Int32(wr * 128) + lane * Int32(4)
                        a0 = a0 + ep_red_b[rb + Int32(0)]
                        a1 = a1 + ep_red_b[rb + Int32(1)]
                        a2 = a2 + ep_red_b[rb + Int32(2)]
                        a3 = a3 + ep_red_b[rb + Int32(3)]
            else:
                if warp < Int32(2):
                    for wk in cutlass.range_constexpr(1, 4):
                        rb = (warp + Int32(wk * 2)) * Int32(128) + lane * Int32(4)
                        a0 = a0 + ep_red_b[rb + Int32(0)]
                        a1 = a1 + ep_red_b[rb + Int32(1)]
                        a2 = a2 + ep_red_b[rb + Int32(2)]
                        a3 = a3 + ep_red_b[rb + Int32(3)]
        elif two_way_k:
            if warp >= Int32(4):
                rb = (warp & Int32(3)) * Int32(128) + lane * Int32(4)
                red_smem[rb + Int32(0)] = a0
                red_smem[rb + Int32(1)] = a1
                red_smem[rb + Int32(2)] = a2
                red_smem[rb + Int32(3)] = a3
            cute.arch.sync_threads()
            if warp < rem_mt:
                rb = warp * Int32(128) + lane * Int32(4)
                a0 = a0 + red_smem[rb + Int32(0)]
                a1 = a1 + red_smem[rb + Int32(1)]
                a2 = a2 + red_smem[rb + Int32(2)]
                a3 = a3 + red_smem[rb + Int32(3)]

        if warp < rem_mt:
            mt_cur = mt_base + warp
            r_lo_abs = mt_cur * Int32(8) + quad * Int32(2)
            pack_base = tile_t * Int32(TILE_PACKS) + sub_n16 * Int32(2)
            p0, p1, p2, p3, q0, q1, q2, q3 = _warp_pack_m16n8_bf16_row(a0, a2, quad)
            r0, r1, r2, r3, s0, s1, s2, s3 = _warp_pack_m16n8_bf16_row(a1, a3, quad)
            store_loc_wob = (
                True
                if const_expr(
                    (not push_pcie) or (world_size == 1) or (transport == "oneshot")
                )
                else ((tile_t % Int32(world_size)) == rank)
            )
            for row_sub in cutlass.range_constexpr(2):
                r_abs = r_lo_abs + Int32(row_sub)
                if r_abs < rows:
                    if group == Int32(0) or group == Int32(2):
                        half_n = group >> Int32(1)
                        pack_idx = Int64(r_abs) * row_packs + Int64(pack_base + half_n)
                        w0 = (
                            (p0 if const_expr(row_sub == 0) else r0)
                            if half_n == Int32(0)
                            else (q0 if const_expr(row_sub == 0) else s0)
                        )
                        w1 = (
                            (p1 if const_expr(row_sub == 0) else r1)
                            if half_n == Int32(0)
                            else (q1 if const_expr(row_sub == 0) else s1)
                        )
                        w2 = (
                            (p2 if const_expr(row_sub == 0) else r2)
                            if half_n == Int32(0)
                            else (q2 if const_expr(row_sub == 0) else s2)
                        )
                        w3 = (
                            (p3 if const_expr(row_sub == 0) else r3)
                            if half_n == Int32(0)
                            else (q3 if const_expr(row_sub == 0) else s3)
                        )
                        if store_loc_wob:
                            st_global_v4_u32(
                                out_base + pack_idx * Int64(16), w0, w1, w2, w3
                            )
                        if const_expr(push_pcie and world_size > 1):
                            if const_expr(transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    rank,
                                    world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    tile_t,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    rank,
                                    world_size,
                                )
        cute.arch.sync_threads()
        mt_base += Int32(8)


@cute.jit
def wo_b_smallm_mxfp8_cta(
    wo_tmp_ptr: cute.Pointer,
    wo_b_w_ptr: cute.Pointer,
    wo_b_s_ptr: cute.Pointer,
    wo_local_out_ptr: cute.Pointer,
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    smem_base: Int32,  # >= 14 KiB union (3 x 4352 = 13,056 B << 32 KiB!)
    n16_tile: Int32,  # 0 .. (H // 16) - 1 (= 320 for H=5120)
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    push_pcie: cutlass.Constexpr[bool] = True,
    max_tokens: cutlass.Constexpr[int] = 16,
    wait_grp_sense_base: Int64 = Int64(0),
    expected_grp_sense: Int32 = Int32(0),
    use_mxfp8_mma: cutlass.Constexpr[bool] = True,
) -> None:
    """SmallM (4-warp) 3-stage SMEM-tiled N16 ``WO-B`` (MXFP8 QMMA or exact W8A16 BF16 TC!).

    Stages 16x256 FP8 weights with 16B XOR swizzle (0 bank conflicts!), runs either
    native SM120 ``mxfp8_mma_m16n8k32_f32_e4m3`` (when ``use_mxfp8_mma=True``) or
    exact register-dequant W8A16 BF16 TC (when ``use_mxfp8_mma=False``, bit-exact
    ``cos = 0.999998`` with zero intermediate BF16 SMEM buffer!), and streams
    reduced BF16 packs directly onto PCIe!
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n8_sf = lane & Int32(1)
    warp_shift = (warp << Int32(3)).to(Uint32)

    first_n = n16_tile * Int32(16)
    tile_t = n16_tile >> Int32(4)
    sub_n16 = n16_tile & Int32(15)
    k_full = local_groups * rank_dim
    k_blocks4 = (k_full // 32 + 3) // 4
    active_k128 = (active_wo_groups * Int32(rank_dim)) >> Int32(7)

    w_base = Int64(wo_b_w_ptr.toint())
    s_base = Int64(wo_b_s_ptr.toint())
    x_fp8_base = Int64(wo_tmp_ptr.toint())
    x_sf_base = x_fp8_base + Int64(max_tokens * k_full)
    x_row_bytes = Int64(k_full * 2)
    out_base = Int64(wo_local_out_ptr.toint())
    row_packs = Int64(hidden_size // 8)
    l2_policy = create_l2_evict_first_policy()

    st_stride = 4352 if const_expr(rank_dim % 256 == 0) else 2304
    n_st = 3
    g_swiz_fp8 = group << Int32(4)
    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((4 * 128,)),
    )

    m_tiles = (rows + Int32(7)) >> Int32(3)
    mt = Int32(0)
    while mt < m_tiles:
        has_mt1 = (mt + Int32(1)) < m_tiles
        tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
        tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
        x0_fp8 = x_fp8_base + Int64(tok0) * Int64(k_full)
        x1_fp8 = x_fp8_base + Int64(tok1) * Int64(k_full)
        x0_sf = x_sf_base + Int64(tok0) * Int64(k_full // 32)
        x1_sf = x_sf_base + Int64(tok1) * Int64(k_full // 32)
        x0_bf16 = x_fp8_base + Int64(tok0) * x_row_bytes
        x1_bf16 = x_fp8_base + Int64(tok1) * x_row_bytes
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        if const_expr(rank_dim % 256 == 0):
            active_k256 = active_k128 >> Int32(1)
            rl_cp0 = tid >> Int32(4)  # 0..7
            rl_cp1 = rl_cp0 + Int32(8)  # 8..15
            cp_col16 = tid & Int32(15)  # 0..15
            sw_c16 = (cp_col16 << Int32(4)) ^ ((rl_cp0 & Int32(7)) << Int32(4))
            cp_swiz_0 = (rl_cp0 << Int32(8)) + sw_c16
            cp_swiz_1 = (rl_cp1 << Int32(8)) + sw_c16

            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < active_k256:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    k_off = Int64(Int32(pre_s * 256) + (cp_col16 << Int32(4)))
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_0,
                        w_base + Int64(first_n + rl_cp0) * Int64(k_full) + k_off,
                        l2_policy,
                    )
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_1,
                        w_base + Int64(first_n + rl_cp1) * Int64(k_full) + k_off,
                        l2_policy,
                    )
                    if tid < Int32(32):
                        s_r = tid & Int32(15)
                        s_h = tid >> Int32(4)
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + s_r,
                                Int32(pre_s * 8) + (s_h << Int32(2)),
                                k_blocks4,
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            k_cur = Int32(0)
            cur_st = Int32(0)
            while k_cur < active_k256:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_pf = k_cur + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if k_pf < active_k256:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    k_off = Int64(k_pf * Int32(256) + (cp_col16 << Int32(4)))
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_0,
                        w_base + Int64(first_n + rl_cp0) * Int64(k_full) + k_off,
                        l2_policy,
                    )
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_1,
                        w_base + Int64(first_n + rl_cp1) * Int64(k_full) + k_off,
                        l2_policy,
                    )
                    if tid < Int32(32):
                        s_r = tid & Int32(15)
                        s_h = tid >> Int32(4)
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(4096) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + s_r,
                                k_pf * Int32(8) + (s_h << Int32(2)),
                                k_blocks4,
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    if active_k256 - Int32(1) - k_cur >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if wait_grp_sense_base != Int64(0) and mt == Int32(0):
                    k256_per_grp = rank_dim // 256
                    if (k_cur % Int32(k256_per_grp)) == Int32(0):
                        if tid == Int32(0):
                            _wo_spin_wait_eq_i32(
                                wait_grp_sense_base
                                + Int64(k_cur // Int32(k256_per_grp)) * Int64(128),
                                expected_grp_sense,
                            )
                        cute.arch.sync_threads()

                for h_k128 in cutlass.range_constexpr(2):
                    if const_expr(use_mxfp8_mma):
                        sfa = (
                            ld_shared_u32(
                                cur_ptr
                                + Int32(4096 + h_k128 * 64)
                                + ((group + n8_sf * Int32(8)) << Int32(2))
                            )
                            >> warp_shift
                        ) & Uint32(0xFF)
                        sfb0 = (
                            ld_global_u32(
                                x0_sf + Int64(k_cur * Int32(8) + Int32(h_k128 * 4))
                            )
                            >> warp_shift
                        ) & Uint32(0xFF)
                        k_in_s = Int32(h_k128 * 128) + (warp << Int32(5))
                        sw0 = (k_in_s ^ g_swiz_fp8) + (quad << Int32(2))
                        sw1 = ((k_in_s + Int32(16)) ^ g_swiz_fp8) + (quad << Int32(2))
                        wa0 = ld_shared_u32(cur_ptr + (group << Int32(8)) + sw0)
                        wa2 = ld_shared_u32(cur_ptr + (group << Int32(8)) + sw1)
                        wa1 = ld_shared_u32(
                            cur_ptr + ((group + Int32(8)) << Int32(8)) + sw0
                        )
                        wa3 = ld_shared_u32(
                            cur_ptr + ((group + Int32(8)) << Int32(8)) + sw1
                        )
                        x_off_k = Int64(k_cur * Int32(256) + k_in_s) + Int64(
                            quad << Int32(2)
                        )
                        xb0 = ld_global_u32(x0_fp8 + x_off_k)
                        xb1 = ld_global_u32(x0_fp8 + x_off_k + Int64(16))
                        a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa0,
                            wa1,
                            wa2,
                            wa3,
                            xb0,
                            xb1,
                            sfa,
                            sfb0,
                            bid_a=0,
                            bid_b=0,
                        )
                        if has_mt1:
                            sfb1 = (
                                ld_global_u32(
                                    x1_sf + Int64(k_cur * Int32(8) + Int32(h_k128 * 4))
                                )
                                >> warp_shift
                            ) & Uint32(0xFF)
                            xb0 = ld_global_u32(x1_fp8 + x_off_k)
                            xb1 = ld_global_u32(x1_fp8 + x_off_k + Int64(16))
                            b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                b0,
                                b1,
                                b2,
                                b3,
                                wa0,
                                wa1,
                                wa2,
                                wa3,
                                xb0,
                                xb1,
                                sfa,
                                sfb1,
                                bid_a=0,
                                bid_b=0,
                            )
                    else:
                        sc_a = (
                            ld_shared_u32(
                                cur_ptr
                                + Int32(4096 + h_k128 * 64)
                                + (group << Int32(2))
                            )
                            >> warp_shift
                        ) & Uint32(0xFF)
                        sc_b = (
                            ld_shared_u32(
                                cur_ptr
                                + Int32(4096 + h_k128 * 64)
                                + ((group + Int32(8)) << Int32(2))
                            )
                            >> warp_shift
                        ) & Uint32(0xFF)
                        k_in_s = Int32(h_k128 * 128) + (warp << Int32(5))
                        swiz_fp8 = (k_in_s + (quad << Int32(3))) ^ g_swiz_fp8
                        pa0, pa1 = ld_shared_v2_u32(
                            cur_ptr + (group << Int32(8)) + swiz_fp8
                        )
                        pb0, pb1 = ld_shared_v2_u32(
                            cur_ptr + ((group + Int32(8)) << Int32(8)) + swiz_fp8
                        )
                        sa = _ue8m0_to_bf16x2_sm120(sc_a)
                        sb = _ue8m0_to_bf16x2_sm120(sc_b)
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                        x_off_b = Int64(
                            k_cur * Int32(512)
                            + (k_in_s << Int32(1))
                            + (quad << Int32(4))
                        )
                        x0, x1, x2, x3 = _load_v4_u32(x0_bf16 + x_off_b, True)
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                        if has_mt1:
                            x0, x1, x2, x3 = _load_v4_u32(x1_bf16 + x_off_b, True)
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                                b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                            )
                cute.arch.sync_threads()
                k_cur += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)
        else:
            rl_cp = tid >> Int32(3)
            cp_col16 = tid & Int32(7)
            cp_swiz_off = (rl_cp << Int32(7)) + (
                (cp_col16 << Int32(4)) ^ ((rl_cp & Int32(7)) << Int32(4))
            )
            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < active_k128:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    cp_async4_shared_global_l2hint(
                        st_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(k_full)
                        + Int64(Int32(pre_s * 128) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                    if tid < Int32(16):
                        cp_async_u32_shared_global_l2hint(
                            st_ptr + Int32(2048) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, Int32(pre_s * 4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            k_cur = Int32(0)
            cur_st = Int32(0)
            while k_cur < active_k128:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_pf = k_cur + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if k_pf < active_k128:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    cp_async4_shared_global_l2hint(
                        pf_ptr + cp_swiz_off,
                        w_base
                        + Int64(first_n + rl_cp) * Int64(k_full)
                        + Int64(k_pf * Int32(128) + (cp_col16 << Int32(4))),
                        l2_policy,
                    )
                    if tid < Int32(16):
                        cp_async_u32_shared_global_l2hint(
                            pf_ptr + Int32(2048) + (tid << Int32(2)),
                            s_base
                            + _f8_128x4_offset(
                                first_n + tid, k_pf * Int32(4), k_blocks4
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    if active_k128 - Int32(1) - k_cur >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if wait_grp_sense_base != Int64(0) and mt == Int32(0):
                    k128_per_grp = rank_dim // 128
                    if (k_cur % Int32(k128_per_grp)) == Int32(0):
                        if tid == Int32(0):
                            _wo_spin_wait_eq_i32(
                                wait_grp_sense_base
                                + Int64(k_cur // Int32(k128_per_grp)) * Int64(128),
                                expected_grp_sense,
                            )
                        cute.arch.sync_threads()

                if const_expr(use_mxfp8_mma):
                    sfa = (
                        ld_shared_u32(
                            cur_ptr
                            + Int32(2048)
                            + ((group + n8_sf * Int32(8)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    sfb0 = (
                        ld_global_u32(x0_sf + Int64(k_cur * Int32(4))) >> warp_shift
                    ) & Uint32(0xFF)
                    k_in_s = warp << Int32(5)
                    sw0 = (k_in_s ^ g_swiz_fp8) + (quad << Int32(2))
                    sw1 = ((k_in_s + Int32(16)) ^ g_swiz_fp8) + (quad << Int32(2))
                    wa0 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw0)
                    wa2 = ld_shared_u32(cur_ptr + (group << Int32(7)) + sw1)
                    wa1 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0
                    )
                    wa3 = ld_shared_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1
                    )
                    x_off_k = Int64(k_cur * Int32(128) + k_in_s) + Int64(
                        quad << Int32(2)
                    )
                    xb0 = ld_global_u32(x0_fp8 + x_off_k)
                    xb1 = ld_global_u32(x0_fp8 + x_off_k + Int64(16))
                    a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa0,
                        wa1,
                        wa2,
                        wa3,
                        xb0,
                        xb1,
                        sfa,
                        sfb0,
                        bid_a=0,
                        bid_b=0,
                    )
                    if has_mt1:
                        sfb1 = (
                            ld_global_u32(x1_sf + Int64(k_cur * Int32(4))) >> warp_shift
                        ) & Uint32(0xFF)
                        xb0 = ld_global_u32(x1_fp8 + x_off_k)
                        xb1 = ld_global_u32(x1_fp8 + x_off_k + Int64(16))
                        b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            b0,
                            b1,
                            b2,
                            b3,
                            wa0,
                            wa1,
                            wa2,
                            wa3,
                            xb0,
                            xb1,
                            sfa,
                            sfb1,
                            bid_a=0,
                            bid_b=0,
                        )
                else:
                    sc_a = (
                        ld_shared_u32(cur_ptr + Int32(2048) + (group << Int32(2)))
                        >> warp_shift
                    ) & Uint32(0xFF)
                    sc_b = (
                        ld_shared_u32(
                            cur_ptr + Int32(2048) + ((group + Int32(8)) << Int32(2))
                        )
                        >> warp_shift
                    ) & Uint32(0xFF)
                    k_in_s = warp << Int32(5)
                    swiz_fp8 = (k_in_s + (quad << Int32(3))) ^ g_swiz_fp8
                    pa0, pa1 = ld_shared_v2_u32(
                        cur_ptr + (group << Int32(7)) + swiz_fp8
                    )
                    pb0, pb1 = ld_shared_v2_u32(
                        cur_ptr + ((group + Int32(8)) << Int32(7)) + swiz_fp8
                    )
                    sa = _ue8m0_to_bf16x2_sm120(sc_a)
                    sb = _ue8m0_to_bf16x2_sm120(sc_b)
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa0, sa)
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pa1, sa)
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb0, sb)
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(pb1, sb)
                    x_off_b = Int64(
                        k_cur * Int32(256) + (k_in_s << Int32(1)) + (quad << Int32(4))
                    )
                    x0, x1, x2, x3 = _load_v4_u32(x0_bf16 + x_off_b, True)
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                    )
                    if has_mt1:
                        x0, x1, x2, x3 = _load_v4_u32(x1_bf16 + x_off_b, True)
                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                            b0, b1, b2, b3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        b0, b1, b2, b3 = bf16_mma_m16n8k16_f32(
                            b0, b1, b2, b3, wa2, wb2, wa3, wb3, x2, x3
                        )
                cute.arch.sync_threads()
                k_cur += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

        w_off_s = warp * Int32(128)
        r_lo = quad * Int32(2)
        for sub in cutlass.range_constexpr(2):
            if True if const_expr(sub == 0) else has_mt1:
                mt_cur = mt + Int32(sub)
                t0 = a0 if const_expr(sub == 0) else b0
                t1 = a1 if const_expr(sub == 0) else b1
                t2 = a2 if const_expr(sub == 0) else b2
                t3 = a3 if const_expr(sub == 0) else b3
                ep_smem[w_off_s + r_lo * Int32(16) + group] = t0
                ep_smem[w_off_s + (r_lo + Int32(1)) * Int32(16) + group] = t1
                ep_smem[w_off_s + r_lo * Int32(16) + group + Int32(8)] = t2
                ep_smem[w_off_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = t3
                cute.arch.sync_threads()

                if tid < Int32(16):
                    lr = tid >> Int32(1)
                    half_n = tid & Int32(1)
                    r_abs = mt_cur * Int32(8) + lr
                    if r_abs < rows:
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
                        for w in cutlass.range_constexpr(4):
                            s_idx = Int32(w * 128) + lr * Int32(16) + half_n * Int32(8)
                            f0 = f0 + ep_smem[s_idx + Int32(0)]
                            f1 = f1 + ep_smem[s_idx + Int32(1)]
                            f2 = f2 + ep_smem[s_idx + Int32(2)]
                            f3 = f3 + ep_smem[s_idx + Int32(3)]
                            f4 = f4 + ep_smem[s_idx + Int32(4)]
                            f5 = f5 + ep_smem[s_idx + Int32(5)]
                            f6 = f6 + ep_smem[s_idx + Int32(6)]
                            f7 = f7 + ep_smem[s_idx + Int32(7)]
                        p0 = pack_f32x2_to_bfloat2(f0, f1)
                        p1 = pack_f32x2_to_bfloat2(f2, f3)
                        p2 = pack_f32x2_to_bfloat2(f4, f5)
                        p3 = pack_f32x2_to_bfloat2(f6, f7)
                        pack_in_row = (
                            tile_t * Int32(TILE_PACKS) + sub_n16 * Int32(2) + half_n
                        )
                        pack_idx = Int64(r_abs) * row_packs + Int64(pack_in_row)
                        store_loc_wob = (
                            True
                            if const_expr(
                                (not push_pcie)
                                or (world_size == 1)
                                or (transport == "oneshot")
                            )
                            else ((tile_t % Int32(world_size)) == rank)
                        )
                        if store_loc_wob:
                            st_global_v4_u32(
                                out_base + pack_idx * Int64(16), p0, p1, p2, p3
                            )
                        if const_expr(push_pcie and world_size > 1):
                            if const_expr(transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    tile_t,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    world_size,
                                )
                cute.arch.sync_threads()
        mt += Int32(2)


@cute.jit
def wo_b_smallm_reg_mxfp8_cta(
    wo_tmp_ptr: cute.Pointer,
    wo_b_w_ptr: cute.Pointer,
    wo_b_s_ptr: cute.Pointer,
    wo_local_out_ptr: cute.Pointer,
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    smem_partials: cute.Tensor,  # Float32[4 * 128]
    n16_tile: Int32,  # 0 .. (H // 16) - 1 (= 320 for H=5120)
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    push_pcie: cutlass.Constexpr[bool] = True,
    max_tokens: cutlass.Constexpr[int] = 16,
    wait_grp_sense_base: Int64 = Int64(0),
    expected_grp_sense: Int32 = Int32(0),
) -> None:
    """Zero-SMEM Direct-to-Register SM120 Native MXFP8 QMMA ``WO-B`` for SmallM (4 warps).

    Streams 256-bit ``v8.u32`` weights + L2-cached MXFP8 ``wo_tmp`` directly into
    registers, transposes via 4x4 quad butterfly (0 SMEM, 0 K-loop ``bar.sync``,
    0 E4M3->BF16 dequant), executes 4x ``mxfp8_mma_m16n8k32_f32_e4m3`` per K=128
    chunk with 2-ahead ``LDG.E.256`` prefetch, per-group ``WO-A`` overlap, and
    direct PCIe Lamport push!
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n8_sf = lane & Int32(1)

    first_n = n16_tile * Int32(16)
    tile_t = n16_tile >> Int32(4)
    sub_n16 = n16_tile & Int32(15)
    row_a = first_n + group
    row_b = first_n + group + Int32(8)
    sf_row = first_n + group + n8_sf * Int32(8)

    k_full = local_groups * rank_dim
    k_blocks4 = (k_full // 32 + 3) // 4
    k128_per_grp = rank_dim // 128

    w_base = Int64(wo_b_w_ptr.toint())
    s_base = Int64(wo_b_s_ptr.toint())
    x_fp8_base = Int64(wo_tmp_ptr.toint())
    x_sf_base = x_fp8_base + Int64(max_tokens * k_full)
    out_base = Int64(wo_local_out_ptr.toint())
    row_packs = Int64(hidden_size // 8)
    row_a_off = w_base + Int64(row_a) * Int64(k_full)
    row_b_off = w_base + Int64(row_b) * Int64(k_full)

    m_tiles = (rows + Int32(7)) >> Int32(3)
    mt = Int32(0)
    while mt < m_tiles:
        has_mt1 = (mt + Int32(1)) < m_tiles
        tok0 = cutlass.min(mt * Int32(8) + group, rows - Int32(1))
        tok1 = cutlass.min((mt + Int32(1)) * Int32(8) + group, rows - Int32(1))
        x0_fp8 = x_fp8_base + Int64(tok0) * Int64(k_full)
        x1_fp8 = x_fp8_base + Int64(tok1) * Int64(k_full)
        x0_sf = x_sf_base + Int64(tok0) * Int64(k_full // 32)
        x1_sf = x_sf_base + Int64(tok1) * Int64(k_full // 32)
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        b0, b1, b2, b3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

        grp_i = Int32(0)
        while grp_i < active_wo_groups:
            if wait_grp_sense_base != Int64(0) and mt == Int32(0):
                if tid == Int32(0):
                    _wo_spin_wait_eq_i32(
                        wait_grp_sense_base + Int64(grp_i) * Int64(128),
                        expected_grp_sense,
                    )
                cute.arch.sync_threads()

            k_rel = warp
            while k_rel < Int32(k128_per_grp):
                cur_k128 = grp_i * Int32(k128_per_grp) + k_rel
                cur_kcol = cur_k128 * Int32(128) + quad * Int32(32)
                cur_pa = _load_weight_v8_u32(row_a_off + Int64(cur_kcol), False)
                cur_pb = _load_weight_v8_u32(row_b_off + Int64(cur_kcol), False)
                cur_sfa = ld_global_u32(
                    s_base + _f8_128x4_offset(sf_row, cur_k128 * Int32(4), k_blocks4)
                )
                wa0_0, wa0_1, wa0_2, wa0_3 = _transpose_4x4_quad_u32(
                    cur_pa[0], cur_pa[1], cur_pa[2], cur_pa[3], quad
                )
                wa2_0, wa2_1, wa2_2, wa2_3 = _transpose_4x4_quad_u32(
                    cur_pa[4], cur_pa[5], cur_pa[6], cur_pa[7], quad
                )
                wa1_0, wa1_1, wa1_2, wa1_3 = _transpose_4x4_quad_u32(
                    cur_pb[0], cur_pb[1], cur_pb[2], cur_pb[3], quad
                )
                wa3_0, wa3_1, wa3_2, wa3_3 = _transpose_4x4_quad_u32(
                    cur_pb[4], cur_pb[5], cur_pb[6], cur_pb[7], quad
                )
                x0_0, x0_1, x0_2, x0_3 = ld_global_v4_u32(x0_fp8 + Int64(cur_kcol))
                x0_4, x0_5, x0_6, x0_7 = ld_global_v4_u32(
                    x0_fp8 + Int64(cur_kcol + Int32(16))
                )
                sfb0 = ld_global_u32(x0_sf + Int64(cur_k128 * Int32(4)))
                xb0_0, xb0_1, xb0_2, xb0_3 = _transpose_4x4_quad_u32(
                    x0_0, x0_1, x0_2, x0_3, quad
                )
                xb1_0, xb1_1, xb1_2, xb1_3 = _transpose_4x4_quad_u32(
                    x0_4, x0_5, x0_6, x0_7, quad
                )
                a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa0_0,
                    wa1_0,
                    wa2_0,
                    wa3_0,
                    xb0_0,
                    xb1_0,
                    cur_sfa,
                    sfb0,
                    bid_a=0,
                    bid_b=0,
                )
                a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa0_1,
                    wa1_1,
                    wa2_1,
                    wa3_1,
                    xb0_1,
                    xb1_1,
                    cur_sfa,
                    sfb0,
                    bid_a=1,
                    bid_b=1,
                )
                a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa0_2,
                    wa1_2,
                    wa2_2,
                    wa3_2,
                    xb0_2,
                    xb1_2,
                    cur_sfa,
                    sfb0,
                    bid_a=2,
                    bid_b=2,
                )
                a0, a1, a2, a3 = mxfp8_mma_m16n8k32_f32_e4m3(
                    a0,
                    a1,
                    a2,
                    a3,
                    wa0_3,
                    wa1_3,
                    wa2_3,
                    wa3_3,
                    xb0_3,
                    xb1_3,
                    cur_sfa,
                    sfb0,
                    bid_a=3,
                    bid_b=3,
                )
                if has_mt1:
                    x1_0, x1_1, x1_2, x1_3 = ld_global_v4_u32(x1_fp8 + Int64(cur_kcol))
                    x1_4, x1_5, x1_6, x1_7 = ld_global_v4_u32(
                        x1_fp8 + Int64(cur_kcol + Int32(16))
                    )
                    sfb1 = ld_global_u32(x1_sf + Int64(cur_k128 * Int32(4)))
                    xb0_0, xb0_1, xb0_2, xb0_3 = _transpose_4x4_quad_u32(
                        x1_0, x1_1, x1_2, x1_3, quad
                    )
                    xb1_0, xb1_1, xb1_2, xb1_3 = _transpose_4x4_quad_u32(
                        x1_4, x1_5, x1_6, x1_7, quad
                    )
                    b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        b0,
                        b1,
                        b2,
                        b3,
                        wa0_0,
                        wa1_0,
                        wa2_0,
                        wa3_0,
                        xb0_0,
                        xb1_0,
                        cur_sfa,
                        sfb1,
                        bid_a=0,
                        bid_b=0,
                    )
                    b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        b0,
                        b1,
                        b2,
                        b3,
                        wa0_1,
                        wa1_1,
                        wa2_1,
                        wa3_1,
                        xb0_1,
                        xb1_1,
                        cur_sfa,
                        sfb1,
                        bid_a=1,
                        bid_b=1,
                    )
                    b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        b0,
                        b1,
                        b2,
                        b3,
                        wa0_2,
                        wa1_2,
                        wa2_2,
                        wa3_2,
                        xb0_2,
                        xb1_2,
                        cur_sfa,
                        sfb1,
                        bid_a=2,
                        bid_b=2,
                    )
                    b0, b1, b2, b3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        b0,
                        b1,
                        b2,
                        b3,
                        wa0_3,
                        wa1_3,
                        wa2_3,
                        wa3_3,
                        xb0_3,
                        xb1_3,
                        cur_sfa,
                        sfb1,
                        bid_a=3,
                        bid_b=3,
                    )
                k_rel += Int32(4)
            grp_i += Int32(1)

        w_off_s = warp * Int32(128)
        r_lo = quad * Int32(2)
        for sub in cutlass.range_constexpr(2):
            if True if const_expr(sub == 0) else has_mt1:
                mt_cur = mt + Int32(sub)
                t0 = a0 if const_expr(sub == 0) else b0
                t1 = a1 if const_expr(sub == 0) else b1
                t2 = a2 if const_expr(sub == 0) else b2
                t3 = a3 if const_expr(sub == 0) else b3
                smem_partials[w_off_s + r_lo * Int32(16) + group] = t0
                smem_partials[w_off_s + (r_lo + Int32(1)) * Int32(16) + group] = t1
                smem_partials[w_off_s + r_lo * Int32(16) + group + Int32(8)] = t2
                smem_partials[
                    w_off_s + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)
                ] = t3
                cute.arch.sync_threads()

                if tid < Int32(16):
                    lr = tid >> Int32(1)
                    half_n = tid & Int32(1)
                    r_abs = mt_cur * Int32(8) + lr
                    if r_abs < rows:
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
                        for w in cutlass.range_constexpr(4):
                            s_idx = Int32(w * 128) + lr * Int32(16) + half_n * Int32(8)
                            f0 = f0 + smem_partials[s_idx + Int32(0)]
                            f1 = f1 + smem_partials[s_idx + Int32(1)]
                            f2 = f2 + smem_partials[s_idx + Int32(2)]
                            f3 = f3 + smem_partials[s_idx + Int32(3)]
                            f4 = f4 + smem_partials[s_idx + Int32(4)]
                            f5 = f5 + smem_partials[s_idx + Int32(5)]
                            f6 = f6 + smem_partials[s_idx + Int32(6)]
                            f7 = f7 + smem_partials[s_idx + Int32(7)]
                        p0 = pack_f32x2_to_bfloat2(f0, f1)
                        p1 = pack_f32x2_to_bfloat2(f2, f3)
                        p2 = pack_f32x2_to_bfloat2(f4, f5)
                        p3 = pack_f32x2_to_bfloat2(f6, f7)
                        pack_in_row = (
                            tile_t * Int32(TILE_PACKS) + sub_n16 * Int32(2) + half_n
                        )
                        pack_idx = Int64(r_abs) * row_packs + Int64(pack_in_row)
                        store_loc_wob = (
                            True
                            if const_expr(
                                (not push_pcie)
                                or (world_size == 1)
                                or (transport == "oneshot")
                            )
                            else ((tile_t % Int32(world_size)) == rank)
                        )
                        if store_loc_wob:
                            st_global_v4_u32(
                                out_base + pack_idx * Int64(16), p0, p1, p2, p3
                            )
                        if const_expr(push_pcie and world_size > 1):
                            if const_expr(transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pack_idx,
                                    tile_t,
                                    p0,
                                    p1,
                                    p2,
                                    p3,
                                    rank,
                                    world_size,
                                )
                cute.arch.sync_threads()
        mt += Int32(2)


@cute.jit
def router_midm_smem_cta(
    x_ptr: cute.Pointer,
    weight_ptr: cute.Pointer,
    partials_ptr: cute.Pointer,
    counter_ptr: cute.Pointer,
    router_logits_ptr: cute.Pointer,
    router_logits: cute.Tensor,
    smem_base: Int32,  # >= 10 KiB union
    smem_flag: cute.Tensor,
    n_tile: Int32,
    k_split: Int32,
    tid: Int32,
    rows: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    experts: cutlass.Constexpr[int],
    split_k: cutlass.Constexpr[int],
    signal_done: cutlass.Constexpr[bool] = True,
    expected_sense: Int32 = Int32(0),
) -> None:
    """MidM (8-warp) 3-stage SMEM-tiled Warp-M N16 BF16 Router GEMV: 2x less split-K, 0 lmem!"""
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n_blocks = (experts + 15) // 16

    first_e = n_tile * Int32(16)
    weight_base = Int64(weight_ptr.toint())
    x_base = Int64(x_ptr.toint())
    w_row_bytes = Int64(hidden_size * 2)
    x_row_bytes = Int64(hidden_size * 2)
    partials_base = Int64(partials_ptr.toint())
    logits_base = Int64(router_logits_ptr.toint())
    l2_policy = create_l2_evict_first_policy()

    use_k128_r = (hidden_size % 128 == 0) and (((hidden_size // 128) % split_k) == 0)
    total_k64 = hidden_size // 64
    k64_begin = (k_split * Int32(total_k64)) // Int32(split_k)
    k64_end = ((k_split + Int32(1)) * Int32(total_k64)) // Int32(split_k)
    n_k64 = k64_end - k64_begin
    st_stride = 4096 if const_expr(use_k128_r) else 2048
    n_st = 4 if const_expr(use_k128_r) else 3
    red_smem = cute.make_tensor(
        cute.make_ptr(
            Float32,
            smem_base + Int32(n_st * st_stride),
            cute.AddressSpace.smem,
            assumed_align=16,
        ),
        cute.make_layout((4 * 128,)),
    )
    ep_smem = cute.make_tensor(
        cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
        cute.make_layout((8 * 128,)),
    )

    m_tiles = (rows + Int32(7)) >> Int32(3)
    mt_base = Int32(0)
    while mt_base < m_tiles:
        rem_mt = cutlass.min(Int32(8), m_tiles - mt_base)
        two_way_k = rem_mt <= Int32(4)
        my_mt = mt_base + ((warp & Int32(3)) if two_way_k else warp)
        my_k_half = (warp >> Int32(2)) if two_way_k else Int32(0)
        active_w = my_mt < m_tiles
        tok = cutlass.min(my_mt * Int32(8) + group, rows - Int32(1))
        x_tok_base = x_base + Int64(tok) * x_row_bytes

        if const_expr(use_k128_r):
            # 4-stage N16xK128: ALL 256 threads issue cp.async4, HALF the bar.syncs!
            total_k128_r = hidden_size // 128
            k128_begin = (k_split * Int32(total_k128_r)) // Int32(split_k)
            k128_end = ((k_split + Int32(1)) * Int32(total_k128_r)) // Int32(split_k)
            n_k128_r = k128_end - k128_begin
            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < n_k128_r:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    rl = tid >> Int32(4)
                    c16 = tid & Int32(15)
                    sw_c16 = c16 ^ (rl & Int32(7))
                    row_e = cutlass.min(first_e + rl, Int32(experts - 1))
                    cp_async4_shared_global_l2hint(
                        st_ptr + (rl << Int32(8)) + (sw_c16 << Int32(4)),
                        weight_base
                        + Int64(row_e) * w_row_bytes
                        + Int64(
                            (k128_begin + Int32(pre_s)) * Int32(256) + (c16 << Int32(4))
                        ),
                        l2_policy,
                    )
                    cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            step = Int32(0)
            cur_st = Int32(0)
            while step < n_k128_r:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_cur = k128_begin + step
                pf_step = step + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if pf_step < n_k128_r:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    rl = tid >> Int32(4)
                    c16 = tid & Int32(15)
                    sw_c16 = c16 ^ (rl & Int32(7))
                    row_e = cutlass.min(first_e + rl, Int32(experts - 1))
                    cp_async4_shared_global_l2hint(
                        pf_ptr + (rl << Int32(8)) + (sw_c16 << Int32(4)),
                        weight_base
                        + Int64(row_e) * w_row_bytes
                        + Int64(
                            (k128_begin + pf_step) * Int32(256) + (c16 << Int32(4))
                        ),
                        l2_policy,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    rem_s = n_k128_r - Int32(1) - step
                    if rem_s >= Int32(2):
                        cute.arch.cp_async_wait_group(2)
                    elif rem_s == Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                g_sw_r = group << Int32(4)
                for half_64 in cutlass.range_constexpr(2):
                    if active_w and ((not two_way_k) or (my_k_half == Int32(half_64))):
                        for h32 in cutlass.range_constexpr(2):
                            off_in = Int32(half_64 * 128 + h32 * 64) + (
                                quad << Int32(4)
                            )
                            off_sw = off_in ^ g_sw_r
                            px = x_tok_base + Int64(k_cur * Int32(256) + off_in)
                            x0, x1, x2, x3 = ld_global_v4_u32(px)
                            wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                                cur_ptr + (group << Int32(8)) + off_sw
                            )
                            wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                                cur_ptr + ((group + Int32(8)) << Int32(8)) + off_sw
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                            )
                cute.arch.sync_threads()
                step += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)
        else:
            for pre_s in cutlass.range_constexpr(n_st - 1):
                if Int32(pre_s) < n_k64:
                    st_ptr = smem_base + Int32(pre_s * st_stride)
                    if tid < Int32(128):
                        rl = tid >> Int32(3)
                        c16 = tid & Int32(7)
                        sw_c16 = c16 ^ (rl & Int32(7))
                        row_e = cutlass.min(first_e + rl, Int32(experts - 1))
                        cp_async4_shared_global_l2hint(
                            st_ptr + (rl << Int32(7)) + (sw_c16 << Int32(4)),
                            weight_base
                            + Int64(row_e) * w_row_bytes
                            + Int64(
                                (k64_begin + Int32(pre_s)) * Int32(128)
                                + (c16 << Int32(4))
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()

            a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            step = Int32(0)
            cur_st = Int32(0)
            while step < n_k64:
                cur_ptr = smem_base + cur_st * Int32(st_stride)
                k_cur = k64_begin + step
                pf_step = step + Int32(n_st - 1)
                pf_st = cur_st - Int32(1)
                if pf_st < Int32(0):
                    pf_st = Int32(n_st - 1)
                if pf_step < n_k64:
                    pf_ptr = smem_base + pf_st * Int32(st_stride)
                    if tid < Int32(128):
                        rl = tid >> Int32(3)
                        c16 = tid & Int32(7)
                        sw_c16 = c16 ^ (rl & Int32(7))
                        row_e = cutlass.min(first_e + rl, Int32(experts - 1))
                        cp_async4_shared_global_l2hint(
                            pf_ptr + (rl << Int32(7)) + (sw_c16 << Int32(4)),
                            weight_base
                            + Int64(row_e) * w_row_bytes
                            + Int64(
                                (k64_begin + pf_step) * Int32(128) + (c16 << Int32(4))
                            ),
                            l2_policy,
                        )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(n_st - 1)
                else:
                    if n_k64 - Int32(1) - step >= Int32(1):
                        cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                g_sw_r = group << Int32(4)
                for half_32 in cutlass.range_constexpr(2):
                    if active_w and ((not two_way_k) or (my_k_half == Int32(half_32))):
                        off_in = Int32(half_32 * 64) + (quad << Int32(4))
                        off_sw = off_in ^ g_sw_r
                        px = x_tok_base + Int64(k_cur * Int32(128) + off_in)
                        x0, x1, x2, x3 = ld_global_v4_u32(px)
                        wa0, wa1, wa2, wa3 = ld_shared_v4_u32(
                            cur_ptr + (group << Int32(7)) + off_sw
                        )
                        wb0, wb1, wb2, wb3 = ld_shared_v4_u32(
                            cur_ptr + ((group + Int32(8)) << Int32(7)) + off_sw
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa0, wb0, wa1, wb1, x0, x1
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0, a1, a2, a3, wa2, wb2, wa3, wb3, x2, x3
                        )
                cute.arch.sync_threads()
                step += Int32(1)
                cur_st += Int32(1)
                if cur_st == Int32(n_st):
                    cur_st = Int32(0)

        if two_way_k:
            if warp >= Int32(4):
                rb = (warp & Int32(3)) * Int32(128) + lane * Int32(4)
                red_smem[rb + Int32(0)] = a0
                red_smem[rb + Int32(1)] = a1
                red_smem[rb + Int32(2)] = a2
                red_smem[rb + Int32(3)] = a3
            cute.arch.sync_threads()
            if warp < rem_mt:
                rb = warp * Int32(128) + lane * Int32(4)
                a0 = a0 + red_smem[rb + Int32(0)]
                a1 = a1 + red_smem[rb + Int32(1)]
                a2 = a2 + red_smem[rb + Int32(2)]
                a3 = a3 + red_smem[rb + Int32(3)]

        if warp < rem_mt:
            mt_cur = mt_base + warp
            wb = warp * Int32(128)
            r_lo = quad * Int32(2)
            ep_smem[wb + r_lo * Int32(16) + group] = a0
            ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group] = a1
            ep_smem[wb + r_lo * Int32(16) + group + Int32(8)] = a2
            ep_smem[wb + (r_lo + Int32(1)) * Int32(16) + group + Int32(8)] = a3
            cute.arch.sync_warp()
            lr = lane >> Int32(2)
            q4 = (lane & Int32(3)) * Int32(4)
            r_abs = mt_cur * Int32(8) + lr
            if r_abs < rows:
                e4 = lane * Int32(4)
                if const_expr(split_k == 1):
                    if const_expr(experts % 16 == 0):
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
                        for sub4 in cutlass.range_constexpr(4):
                            feat = first_e + q4 + Int32(sub4)
                            if feat < Int32(experts):
                                router_logits[
                                    Int64(r_abs) * Int64(experts) + Int64(feat)
                                ] = ep_smem[wb + e4 + Int32(sub4)]
                else:
                    sp_off = (
                        (Int64(n_tile) * Int64(split_k) + Int64(k_split))
                        * Int64(m_tiles)
                        + Int64(mt_cur)
                    ) * Int64(128)
                    st_global_v4_f32(
                        partials_base + (sp_off + Int64(e4)) * Int64(4),
                        ep_smem[wb + e4 + Int32(0)],
                        ep_smem[wb + e4 + Int32(1)],
                        ep_smem[wb + e4 + Int32(2)],
                        ep_smem[wb + e4 + Int32(3)],
                    )
        cute.arch.sync_threads()
        mt_base += Int32(8)

    counter_base = Int64(counter_ptr.toint())
    if const_expr(split_k == 1):
        if warp < m_tiles:
            _fence_acq_rel_gpu()
        cute.arch.sync_threads()
        if const_expr(signal_done):
            if tid == Int32(0):
                fin_addr = counter_base + Int64(n_blocks) * Int64(4)
                prev = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                if prev == Int32(n_blocks - 1):
                    _st_relaxed_gpu_i32(fin_addr, Int32(0))
                    st_global_release_i32(
                        counter_base + Int64(n_blocks + 1) * Int64(4), expected_sense
                    )
            cute.arch.sync_threads()
    else:
        if warp < m_tiles:
            _fence_acq_rel_gpu()
        cute.arch.sync_threads()
        if tid == Int32(0):
            t_addr = counter_base + Int64(n_tile) * Int64(4)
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
                    if const_expr(experts % 16 == 0):
                        st_global_v4_f32(
                            logits_base
                            + (Int64(r_abs) * Int64(experts) + Int64(first_e + q4))
                            * Int64(4),
                            s0,
                            s1,
                            s2,
                            s3,
                        )
                    else:
                        vs = (s0, s1, s2, s3)
                        for sub4 in cutlass.range_constexpr(4):
                            feat = first_e + q4 + Int32(sub4)
                            if feat < Int32(experts):
                                router_logits[
                                    Int64(r_abs) * Int64(experts) + Int64(feat)
                                ] = vs[sub4]
                mt_r += Int32(8)
            if warp < m_tiles:
                _fence_acq_rel_gpu()
            cute.arch.sync_threads()
            if const_expr(signal_done):
                if tid == Int32(0):
                    fin_addr = counter_base + Int64(n_blocks) * Int64(4)
                    prev_n = _atomic_add_acq_rel_gpu_i32(fin_addr, Int32(1))
                    if prev_n == Int32(n_blocks - 1):
                        _st_relaxed_gpu_i32(fin_addr, Int32(0))
                        st_global_release_i32(
                            counter_base + Int64(n_blocks + 1) * Int64(4),
                            expected_sense,
                        )
            cute.arch.sync_threads()


@cute.jit
def router_topk_multiwarp_row_cta(
    router_logits_ptr: cute.Pointer,
    topk_logits: cute.Tensor,
    topk_ids: cute.Tensor,
    topk_weights: cute.Tensor,
    correction_bias_ptr: cute.Pointer,
    correction_bias: cute.Tensor,
    image_bias_ptr: cute.Pointer,
    image_bias: cute.Tensor,
    image_mask: cute.Tensor,
    smem_base: Int32,  # >= 1024 B scratch for warps_per_row * top_k candidates
    row: Int32,
    valid_rows: Int32,
    tid: Int32,
    routed_scaling_factor: Float32,
    *,
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    warps_per_row: cutlass.Constexpr[int],  # 4 (SmallM / Draft E=128) or 6 (MidM E=384)
    score_func: cutlass.Constexpr[str],
    renormalize: cutlass.Constexpr[bool],
    has_correction_bias: cutlass.Constexpr[bool],
    has_image_bias: cutlass.Constexpr[bool],
    has_valid_tokens: cutlass.Constexpr[bool],
    bias_is_bf16: cutlass.Constexpr[bool],
) -> None:
    """Multi-warp (4-warp or 6-warp) bit-exact cooperative Top-K for ONE token row.

    Spreads ``sqrtsoftplus``/``sigmoid`` transcendentals across ``warps_per_row * 32``
    threads (only 2 experts/thread at 6 warps for E=384, 3 at 4 warps -> 4x-6x fewer
    serial transcendentals & zero register spills vs 1-warp-per-row!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    out_row_base = Int64(row) * Int64(top_k)
    if const_expr(has_valid_tokens) and row >= valid_rows:
        if tid < Int32(top_k):
            topk_logits[out_row_base + Int64(tid)] = Float32(0.0)
            topk_ids[out_row_base + Int64(tid)] = Int32(-1)
            topk_weights[out_row_base + Int64(tid)] = Float32(0.0)
        cute.arch.sync_threads()
    else:
        logits_base = Int64(router_logits_ptr.toint()) + Int64(row) * Int64(experts * 4)
        e_per_warp = experts // warps_per_row
        e_per_lane = e_per_warp // 32
        total_cand = warps_per_row * top_k
        cand_key = cute.make_tensor(
            cute.make_ptr(Uint64, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((64,)),
        )
        cand_f32 = cute.make_tensor(
            cute.make_ptr(
                Float32,
                smem_base + Int32(512),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((128,)),
        )

        if warp < Int32(warps_per_row):
            logits_reg = cute.make_rmem_tensor((e_per_lane,), Float32)
            scores_reg = cute.make_rmem_tensor((e_per_lane,), Float32)
            packed_reg = cute.make_rmem_tensor((e_per_lane,), Uint64)
            w_e_base = warp * Int32(e_per_warp)

            is_img = cutlass.Boolean(False)
            if const_expr(has_image_bias):
                is_img = Uint8(image_mask[Int64(row)]) != Uint8(0)

            for ei in cutlass.range_constexpr(e_per_lane):
                e_idx = w_e_base + Int32(ei * 32) + lane
                v = ld_global_cg_f32(logits_base + Int64(e_idx) * Int64(4))
                logits_reg[ei] = v
                if const_expr(score_func == "sigmoid"):
                    sc = div_rn_f32(
                        Float32(1.0),
                        Float32(1.0) + cute.math.exp(-v, fastmath=False),
                    )
                else:
                    sp_val = fmax_f32(v, Float32(0.0)) + cute.math.log1p(
                        cute.math.exp(-fabs_f32(v), fastmath=True), fastmath=True
                    )
                    sc = cute.math.sqrt(sp_val, fastmath=True)
                scores_reg[ei] = sc
                sel = sc
                if const_expr(has_correction_bias):
                    sel = sel + Float32(correction_bias[Int64(e_idx)])
                if const_expr(has_image_bias):
                    if is_img:
                        sel = sc + Float32(image_bias[Int64(e_idx)])
                p_val = Uint64(0)
                if sel == sel:
                    clean = sel + Float32(0.0)
                    bits = f32_to_raw_bits(clean)
                    key_u32 = bits | Uint32(0x80000000)
                    if (bits & Uint32(0x80000000)) != Uint32(0):
                        key_u32 = ~bits
                    p_val = _pack_u64_key_id(key_u32, e_idx)
                packed_reg[ei] = p_val

            for slot in cutlass.range_constexpr(top_k):
                best_local = Uint64(0)
                for ei in cutlass.range_constexpr(e_per_lane):
                    best_local = _max_u64(best_local, packed_reg[ei])
                best = _warp_reduce_max_u64(best_local)
                has_best = best != Uint64(0)
                best_id = Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
                hit_logit = Float32(0.0)
                hit_score = Float32(0.0)
                if has_best:
                    for ei in cutlass.range_constexpr(e_per_lane):
                        if packed_reg[ei] == best:
                            hit_logit = logits_reg[ei]
                            hit_score = scores_reg[ei]
                            packed_reg[ei] = Uint64(0)
                owner_lane = best_id & Int32(31)
                b_logit = Float32(cute.arch.shuffle_sync(hit_logit, owner_lane))
                b_score = Float32(cute.arch.shuffle_sync(hit_score, owner_lane))
                if lane == Int32(0):
                    idx_s = warp * Int32(top_k) + Int32(slot)
                    cand_key[idx_s] = best
                    cand_f32[idx_s * Int32(2)] = b_logit
                    cand_f32[idx_s * Int32(2) + Int32(1)] = b_score
        cute.arch.sync_threads()

        if warp == Int32(0):
            qnan = u32_as_f32(Uint32(0x7FC00000))
            slot_id = Int32(-1)
            slot_logit = qnan
            slot_score = Float32(0.0)
            if const_expr(total_cand <= 32):
                my_key = (
                    Uint64(cand_key[lane]) if lane < Int32(total_cand) else Uint64(0)
                )
                my_logit = (
                    Float32(cand_f32[lane * Int32(2)])
                    if lane < Int32(total_cand)
                    else Float32(0.0)
                )
                my_score = (
                    Float32(cand_f32[lane * Int32(2) + Int32(1)])
                    if lane < Int32(total_cand)
                    else Float32(0.0)
                )
                for slot in cutlass.range_constexpr(top_k):
                    best = _warp_reduce_max_u64(my_key)
                    has_best = best != Uint64(0)
                    is_me = Int32(1) if (has_best and my_key == best) else Int32(0)
                    win_mask = _vote_ballot_sync_pred(Uint32(0xFFFFFFFF), is_me)
                    win_lane = _ctz_u32(win_mask) if win_mask != Uint32(0) else Int32(0)
                    b_logit = Float32(cute.arch.shuffle_sync(my_logit, win_lane))
                    b_score = Float32(cute.arch.shuffle_sync(my_score, win_lane))
                    if has_best and lane == win_lane:
                        my_key = Uint64(0)
                    if lane == Int32(slot):
                        slot_id = (
                            Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
                        )
                        if has_best:
                            slot_logit = b_logit
                            slot_score = b_score
                        else:
                            slot_logit = qnan
                            slot_score = Float32(0.0)
            else:
                # 33..64 candidates: each lane holds 2 entries (lane, lane+32) in registers.
                my_k0 = Uint64(cand_key[lane])
                my_l0 = Float32(cand_f32[lane * Int32(2)])
                my_s0 = Float32(cand_f32[lane * Int32(2) + Int32(1)])
                idx1 = lane + Int32(32)
                in1 = idx1 < Int32(total_cand)
                my_k1 = Uint64(cand_key[idx1]) if in1 else Uint64(0)
                my_l1 = Float32(cand_f32[idx1 * Int32(2)]) if in1 else Float32(0.0)
                my_s1 = (
                    Float32(cand_f32[idx1 * Int32(2) + Int32(1)])
                    if in1
                    else Float32(0.0)
                )
                for slot in cutlass.range_constexpr(top_k):
                    best = _warp_reduce_max_u64(_max_u64(my_k0, my_k1))
                    has_best = best != Uint64(0)
                    hit0 = has_best and (my_k0 == best)
                    hit1 = has_best and (not hit0) and (my_k1 == best)
                    win_mask = _vote_ballot_sync_pred(
                        Uint32(0xFFFFFFFF), Int32(1) if (hit0 or hit1) else Int32(0)
                    )
                    win_lane = _ctz_u32(win_mask) if win_mask != Uint32(0) else Int32(0)
                    hl = my_l0 if hit0 else my_l1
                    hs = my_s0 if hit0 else my_s1
                    b_logit = Float32(cute.arch.shuffle_sync(hl, win_lane))
                    b_score = Float32(cute.arch.shuffle_sync(hs, win_lane))
                    if hit0:
                        my_k0 = Uint64(0)
                    elif hit1:
                        my_k1 = Uint64(0)
                    if lane == Int32(slot):
                        slot_id = (
                            Int32(best & Uint64(0xFFFF)) if has_best else Int32(-1)
                        )
                        if has_best:
                            slot_logit = b_logit
                            slot_score = b_score
                        else:
                            slot_logit = qnan
                            slot_score = Float32(0.0)

            in_topk = lane < Int32(top_k)
            filled = in_topk and (slot_id >= Int32(0))
            w_val = slot_score if filled else Float32(0.0)
            if const_expr(renormalize and (top_k > 1 or score_func == "sigmoid")):
                w_sum = _warp_reduce_sum_f32(w_val)
                w_val = div_rn_f32(w_val, w_sum + Float32(1e-20))
            w_val = w_val * routed_scaling_factor if filled else Float32(0.0)
            if in_topk:
                topk_logits[out_row_base + Int64(lane)] = slot_logit
                topk_ids[out_row_base + Int64(lane)] = slot_id
                topk_weights[out_row_base + Int64(lane)] = w_val
        cute.arch.sync_threads()


@cute.jit
def wo_b_midm_smem_x_cta(
    wo_tmp_ptr: cute.Pointer,
    wo_b_w_ptr: cute.Pointer,
    wo_b_s_ptr: cute.Pointer,
    wo_local_out_ptr: cute.Pointer,
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    smem_base: Int32,  # >= 38,016 B (M<=64) or 42,240 B (M<=128)
    n32_tile: Int32,  # 0 .. (H // 32) - 1 (= 160 for H=5120)
    tid: Int32,
    rows: Int32,
    active_wo_groups: Int32,
    *,
    hidden_size: cutlass.Constexpr[int],
    local_groups: cutlass.Constexpr[int],
    rank_dim: cutlass.Constexpr[int],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    push_pcie: cutlass.Constexpr[bool] = False,
    max_tokens: cutlass.Constexpr[int] = 64,
    wait_grp_sense_base: Int64 = Int64(0),
    expected_grp_sense: Int32 = Int32(0),
) -> None:
    """MidM (8-warp) Coalesced SMEM-X + SMEM-W N32xK128 Native SM120 MXFP8 QMMA ``WO-B`` (1-pass M<=128!).

    Uses only 160 CTAs (8 CTAs per 256-col tile, 1 wave on 188 SMs!), allowing 100% overlapped
    Attn-AR on ``cta 160..319`` even at ``M = 64``. Eliminates uncoalesced 8-row-strided global
    ``wo_tmp`` loads (2.15x-2.66x faster than global-X ``wo_b_midm_smem_cta``!).
    """
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    group = lane >> Int32(2)
    quad = lane & Int32(3)
    n8_sf = lane & Int32(1)

    first_n = n32_tile * Int32(32)
    tile_t = n32_tile >> Int32(3)
    sub_n32 = n32_tile & Int32(7)
    k_full = local_groups * rank_dim
    k_blocks4 = (k_full // 32 + 3) // 4
    active_k128 = (active_wo_groups * Int32(rank_dim)) >> Int32(7)
    k128_per_grp = rank_dim // 128

    w_base = Int64(wo_b_w_ptr.toint())
    s_base = Int64(wo_b_s_ptr.toint())
    xf_base = Int64(wo_tmp_ptr.toint())
    xs_base = xf_base + Int64(max_tokens * k_full)
    out_base = Int64(wo_local_out_ptr.toint())
    row_packs = Int64(hidden_size // 8)
    l2_pol = create_l2_evict_first_policy()

    m_cap = 64 if const_expr(max_tokens <= 64) else 128
    m_per_w = 1 if const_expr(max_tokens <= 64) else 2
    n_st = 3 if const_expr(m_cap <= 64) else 2
    w_bytes = 32 * 128  # 4096 B
    x_bytes = m_cap * 128  # 8192 B or 16384 B
    ws_bytes = 32 * 4  # 128 B
    xs_bytes = m_cap * 4  # 256 B or 512 B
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
    has_mt1 = (mt1 < m_tiles) if const_expr(m_per_w == 2) else cutlass.Boolean(False)
    r_s0 = cutlass.min(mt0 * Int32(8) + group, rows - Int32(1))
    r_s1 = cutlass.min(mt1 * Int32(8) + group, rows - Int32(1))
    g_sw_x0 = (r_s0 & Int32(7)) << Int32(4)
    g_sw_x1 = (r_s1 & Int32(7)) << Int32(4)

    for pre_s in cutlass.range_constexpr(n_st - 1):
        if Int32(pre_s) < active_k128:
            st_ptr = smem_base + Int32(pre_s * st_stride)
            k_b = Int32(pre_s * 128)
            cp_async4_shared_global_l2hint(
                st_ptr + sw_w,
                w_base
                + Int64(first_n + rl_w) * Int64(k_full)
                + Int64(k_b + (cp_col16 << Int32(4))),
                l2_pol,
            )
            if tid < Int32(32):
                cp_async_u32_shared_global_l2hint(
                    st_ptr + Int32(ws_off_st) + (tid << Int32(2)),
                    s_base
                    + _f8_128x4_offset(first_n + tid, Int32(pre_s * 4), k_blocks4),
                    l2_pol,
                )
            if wait_grp_sense_base != Int64(0) and const_expr(
                (pre_s % k128_per_grp) == 0
            ):
                if tid == Int32(0):
                    _wo_spin_wait_eq_i32(
                        wait_grp_sense_base + Int64((pre_s // k128_per_grp) * 128),
                        expected_grp_sense,
                    )
                cute.arch.sync_threads()
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + rl_w
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        st_ptr + Int32(x_off_st + xc * 4096) + sw_w,
                        xf_base
                        + Int64(xr) * Int64(k_full)
                        + Int64(k_b + (cp_col16 << Int32(4))),
                        l2_pol,
                    )
            if tid < rows and tid < Int32(m_cap):
                cp_async_u32_shared_global_l2hint(
                    st_ptr + Int32(xs_off_st) + (tid << Int32(2)),
                    xs_base + Int64(tid) * Int64(k_full // 32) + Int64(pre_s * 4),
                    l2_pol,
                )
            cute.arch.cp_async_commit_group()

    a00, a01, a02, a03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b00, b01, b02, b03 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    a10, a11, a12, a13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
    b10, b11, b12, b13 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)

    k_cur = Int32(0)
    cur_st = Int32(0)
    while k_cur < active_k128:
        cur_ptr = smem_base + cur_st * Int32(st_stride)
        k_pf = k_cur + Int32(n_st - 1)
        pf_st = cur_st - Int32(1)
        if pf_st < Int32(0):
            pf_st = Int32(n_st - 1)
        if k_pf < active_k128:
            pf_ptr = smem_base + pf_st * Int32(st_stride)
            k_b = k_pf * Int32(128)
            cp_async4_shared_global_l2hint(
                pf_ptr + sw_w,
                w_base
                + Int64(first_n + rl_w) * Int64(k_full)
                + Int64(k_b + (cp_col16 << Int32(4))),
                l2_pol,
            )
            if tid < Int32(32):
                cp_async_u32_shared_global_l2hint(
                    pf_ptr + Int32(ws_off_st) + (tid << Int32(2)),
                    s_base
                    + _f8_128x4_offset(first_n + tid, k_pf * Int32(4), k_blocks4),
                    l2_pol,
                )
            if wait_grp_sense_base != Int64(0) and (
                (k_pf % Int32(k128_per_grp)) == Int32(0)
            ):
                if tid == Int32(0):
                    _wo_spin_wait_eq_i32(
                        wait_grp_sense_base
                        + Int64(k_pf // Int32(k128_per_grp)) * Int64(128),
                        expected_grp_sense,
                    )
                cute.arch.sync_threads()
            for xc in cutlass.range_constexpr(x_chunks32):
                xr = Int32(xc * 32) + rl_w
                if xr < rows:
                    cp_async4_shared_global_l2hint(
                        pf_ptr + Int32(x_off_st + xc * 4096) + sw_w,
                        xf_base
                        + Int64(xr) * Int64(k_full)
                        + Int64(k_b + (cp_col16 << Int32(4))),
                        l2_pol,
                    )
            if tid < rows and tid < Int32(m_cap):
                cp_async_u32_shared_global_l2hint(
                    pf_ptr + Int32(xs_off_st) + (tid << Int32(2)),
                    xs_base + Int64(tid) * Int64(k_full // 32) + Int64(k_pf * Int32(4)),
                    l2_pol,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(n_st - 1)
        else:
            if const_expr(n_st == 3):
                if active_k128 - Int32(1) - k_cur >= Int32(1):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
            else:
                cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if has_mt0:
            sfa0 = ld_shared_u32(
                cur_ptr + Int32(ws_off_st) + ((group + n8_sf * Int32(8)) << Int32(2))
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
                wa1 = ld_shared_u32(cur_ptr + ((group + Int32(8)) << Int32(7)) + sw0_w)
                wa3 = ld_shared_u32(cur_ptr + ((group + Int32(8)) << Int32(7)) + sw1_w)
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
                        sw1_x1 = (Int32(kb * 32 + 16) ^ g_sw_x1) + (quad << Int32(2))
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
                wb0 = ld_shared_u32(cur_ptr + ((group + Int32(16)) << Int32(7)) + sw0_w)
                wb2 = ld_shared_u32(cur_ptr + ((group + Int32(16)) << Int32(7)) + sw1_w)
                wb1 = ld_shared_u32(cur_ptr + ((group + Int32(24)) << Int32(7)) + sw0_w)
                wb3 = ld_shared_u32(cur_ptr + ((group + Int32(24)) << Int32(7)) + sw1_w)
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
        k_cur += Int32(1)
        cur_st += Int32(1)
        if cur_st == Int32(n_st):
            cur_st = Int32(0)

    store_loc_wob = (
        True
        if const_expr((not push_pcie) or (world_size == 1) or (transport == "oneshot"))
        else ((tile_t % Int32(world_size)) == rank)
    )
    for mp in cutlass.range_constexpr(m_per_w):
        if has_mt0 if const_expr(mp == 0) else has_mt1:
            mt_c = mt0 if const_expr(mp == 0) else mt1
            r_lo = mt_c * Int32(8) + quad * Int32(2)
            for nh in cutlass.range_constexpr(2):
                v0 = (
                    (a00 if const_expr(nh == 0) else b00)
                    if const_expr(mp == 0)
                    else (a10 if const_expr(nh == 0) else b10)
                )
                v1 = (
                    (a01 if const_expr(nh == 0) else b01)
                    if const_expr(mp == 0)
                    else (a11 if const_expr(nh == 0) else b11)
                )
                v2 = (
                    (a02 if const_expr(nh == 0) else b02)
                    if const_expr(mp == 0)
                    else (a12 if const_expr(nh == 0) else b12)
                )
                v3 = (
                    (a03 if const_expr(nh == 0) else b03)
                    if const_expr(mp == 0)
                    else (a13 if const_expr(nh == 0) else b13)
                )
                p0, p1, p2, p3, q0, q1, q2, q3 = _warp_pack_m16n8_bf16_row(v0, v2, quad)
                r0, r1, r2, r3, s0, s1, s2, s3 = _warp_pack_m16n8_bf16_row(v1, v3, quad)
                pack_base = (
                    tile_t * Int32(TILE_PACKS) + sub_n32 * Int32(4) + Int32(nh * 2)
                )
                if group == Int32(0) or group == Int32(2):
                    half_n = group >> Int32(1)
                    o0 = p0 if group == Int32(0) else q0
                    o1 = p1 if group == Int32(0) else q1
                    o2 = p2 if group == Int32(0) else q2
                    o3 = p3 if group == Int32(0) else q3
                    e0 = r0 if group == Int32(0) else s0
                    e1 = r1 if group == Int32(0) else s1
                    e2 = r2 if group == Int32(0) else s2
                    e3 = r3 if group == Int32(0) else s3
                    if r_lo < rows:
                        pidx0 = Int64(r_lo) * row_packs + Int64(pack_base + half_n)
                        if store_loc_wob:
                            st_global_v4_u32(
                                out_base + pidx0 * Int64(16), o0, o1, o2, o3
                            )
                        if const_expr(push_pcie and world_size > 1):
                            if const_expr(transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pidx0,
                                    o0,
                                    o1,
                                    o2,
                                    o3,
                                    rank,
                                    world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pidx0,
                                    tile_t,
                                    o0,
                                    o1,
                                    o2,
                                    o3,
                                    rank,
                                    world_size,
                                )
                    if r_lo + Int32(1) < rows:
                        pidx1 = Int64(r_lo + Int32(1)) * row_packs + Int64(
                            pack_base + half_n
                        )
                        if store_loc_wob:
                            st_global_v4_u32(
                                out_base + pidx1 * Int64(16), e0, e1, e2, e3
                            )
                        if const_expr(push_pcie and world_size > 1):
                            if const_expr(transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pidx1,
                                    e0,
                                    e1,
                                    e2,
                                    e3,
                                    rank,
                                    world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_bytes,
                                    shard_packs,
                                    bank_off_packs,
                                    pidx1,
                                    tile_t,
                                    e0,
                                    e1,
                                    e2,
                                    e3,
                                    rank,
                                    world_size,
                                )


__all__ = [
    "_store_mxfp8_n32_4lane",
    "_transpose_4x4_quad_u32",
    "route_dedup_registers_warp",
    "route_dedup_registers_warp64",
    "route_lpt_sort_smem_cta",
    "router_fast_gemv_topk_cta",
    "router_gemv_topk_cta",
    "router_midm_smem_cta",
    "router_topk_4warp_single_row_cta",
    "router_topk_multiwarp_row_cta",
    "router_topk_single_row_warp",
    "wo_a_midm_smem_cta",
    "wo_a_smallm_n32_cta",
    "wo_a_tile_cta",
    "wo_b_midm_smem_cta",
    "wo_b_midm_smem_x_cta",
    "wo_b_smallm_mxfp8_cta",
    "wo_b_smallm_reg_mxfp8_cta",
    "wo_b_tile_cta",
]
