"""3-Stage PDL TrellisMX P8 persistent post-attention decode layer (SmallM + MidM).

Orchestrates:
1. ``TrellisMXPreFfnKernel`` (Stage 1):
   ``invRoPE + WO-A (N32 SMEM -> MXFP8 wo_tmp, TP3 Rank-2 pad-skip) || attn.fn/Sinkhorn`` ->
   ``WO-B (native SM120 MXFP8 QMMA) || Tile Attn-AR || Post-Attn mHC + Pre-FFN RMSNorm`` ->
   ``Router+TopK (fast v8 <=8 / MidM SMEM) || Shared FC1+SwiGLU (N32 MXFP8 -> MXFP8 inter)
   || Parallel 8-thread/block TrellisMX P8 Input Boundary``
   (bit-exact ``bf16 -> fp16 -> H512 -> * gate_up_suh -> H128 -> E4M3/UE8M0-K32``,
   supporting both ``1plane`` and ``rp2`` into ``P8NativeTPMoE`` arena views!) ->
   ``griddepcontrol_launch_dependents()``.
2. ``P8NativeTPMoE.run_routed_fc1_fc2(..., prepacked_input=True)`` (Stage 2):
   Clean in-tree P8 routed FC1 + FC2 (``mode_flags = 6``: skips input prep &
   internal FP16/FP32 reducer, leaving ``route_output`` in P8's scratch arena).
3. ``TrellisMXPostFfnKernel`` (Stage 3):
   ``griddepcontrol_wait()`` ->
   ``P8CoupledTopKSum + [H128 * down_svh if fp16_route_output] + outer_h512``
   (10 H512 chunks ``u=0..9``, immediately releasing tile pair ``(2u, 2u+1)``!)
   ``+ Shared Down (native SM120 MXFP8 QMMA) || ffn.fn/Sinkhorn`` ->
   ``Tile MLP-AR || Post-FFN Epilogue (all 4 modes + WRITE_STREAM_MEAN)`` ->
   ``griddepcontrol_launch_dependents()``.

Supports GB202 Dual-Occupancy Regimes:
- ``SmallM`` (``1 <= max_tokens <= 16``): ``3 CTAs/SM x 128 thr``, ``maxrregcount=168``,
  zero full-grid barriers in Stage 3 for ALL ``rows <= 16``.
- ``MidM`` (``17 <= max_tokens <= 128``): ``2 CTAs/SM x 256 thr``, ``maxrregcount=128``,
  3-way overlapped Stage 1 Phase 2 & Stage 3 zero-Barrier-0 overlapped ``ShDown || ffn.fn || H512``.

Imports exact IEEE ``@dsl_user_op`` arithmetic helpers (``_div_rn_f32``,
``_add_rn_f32``, ``_sub_rn_f32``, ``_mul_rn_f32``, ``SQRT512_F32``,
``SQRT128_F32``) directly from clean ``b12x.moe._shared.kernels.trellismx_boundary_fused``
for bit-exact E4M3/FP16 boundary parity across TP4, TP3, TP2, and TP1.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32, const_expr

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.conversion import cvt_e4m3x4_to_f32x4
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    ld_global_acquire_i32,
    st_global_release_i32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    get_active_sm_count,
)
from b12x._lib.utils.pointers import make_ptr
from b12x.comm.pcie._cute_intrinsics import unpack_bf16x2
from b12x.moe._fused_router_topk import (
    _atomic_add_acq_rel_gpu_i32,
    _st_relaxed_gpu_i32,
)
from b12x.moe._shared.kernels.trellismx_boundary import (
    SQRT128_F32,
    SQRT512_F32,
)
from b12x.moe._shared.kernels.trellismx_boundary_fused import (
    _add_rn_f32,
    _div_rn_f32,
    _e4m3x2_rn_f32,
    _mul_rn_f32,
    _pow2_s32,
    _sub_rn_f32,
    _ue8m0_exponent_s32,
)
from b12x.moe._shared.p8.kernels.p8_coupled_topk import (
    _p8_ld_global_cs_v2_u32,
    _p8_ld_global_cs_v4_f32,
    _p8_ld_global_nc_f16x4_to_f32x4,
    _p8_unpack_f16x4_to_f32x4,
)

from ._args import (
    TMX_POST_AG_OFF_PACKS,
    TMX_POST_BANK_STRIDE_PACKS,
    TMX_POST_DOWN_SVH,
    TMX_POST_FFN_BIAS,
    TMX_POST_FFN_COMB_IN,
    TMX_POST_FFN_FN,
    TMX_POST_FFN_POST_IN,
    TMX_POST_FFN_SCALE,
    TMX_POST_HEAD_HIDDEN,
    TMX_POST_NEXT_NORM_W,
    TMX_POST_NEXT_PRE_MIX,
    TMX_POST_NEXT_Y_FP8,
    TMX_POST_NEXT_Y_NORM,
    TMX_POST_NEXT_Y_SF_MMA,
    TMX_POST_NEXT_Y_SF_ROWS,
    TMX_POST_NUM_PTRS,
    TMX_POST_NUM_SCALARS,
    TMX_POST_PEER_PTRS,
    TMX_POST_REGION_PACKS,
    TMX_POST_RESID_OUT,
    TMX_POST_ROUTE_OUTPUT,
    TMX_POST_SH_DOWN_S,
    TMX_POST_SH_DOWN_W,
    TMX_POST_SHARD_PACKS,
    TMX_POST_SIGNAL_PTRS,
    TMX_POST_STREAM_MEAN,
    TMX_PRE_AG_OFF_PACKS,
    TMX_PRE_ATTN_BIAS,
    TMX_PRE_ATTN_FN,
    TMX_PRE_ATTN_OUT,
    TMX_PRE_ATTN_SCALE,
    TMX_PRE_BANK_STRIDE_PACKS,
    TMX_PRE_CORR_BIAS,
    TMX_PRE_COS_SIN,
    TMX_PRE_COS_SIN_STRIDE,
    TMX_PRE_FFN_NORM_W,
    TMX_PRE_GATE_UP_SUH,
    TMX_PRE_IMG_BIAS,
    TMX_PRE_IMG_MASK,
    TMX_PRE_NUM_PTRS,
    TMX_PRE_NUM_SCALARS,
    TMX_PRE_NUM_VALID,
    TMX_PRE_P8_PACKED_A,
    TMX_PRE_P8_SCALE_FLAT,
    TMX_PRE_PEER_PTRS,
    TMX_PRE_POSITIONS,
    TMX_PRE_REGION_PACKS,
    TMX_PRE_RESID_IN,
    TMX_PRE_ROUTER_W,
    TMX_PRE_SH_GU_S,
    TMX_PRE_SH_GU_W,
    TMX_PRE_SHARD_PACKS,
    TMX_PRE_SIGNAL_PTRS,
    TMX_PRE_TOKEN_SCALE,
    TMX_PRE_WO_A_S,
    TMX_PRE_WO_A_W,
    TMX_PRE_WO_B_S,
    TMX_PRE_WO_B_W,
    load_arg_i64,
    load_arg_ptr,
)
from ._mhc_norm import (
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    MHC_PARTIAL_STRIDE,
    VALID_EPILOGUE_MODES,
    mhc_background_fn_sinkhorn_cta,
    mhc_post_update_contract_tile_warp,
    rmsnorm_mxfp8_tile_warp,
)
from ._tile_ar import (
    LAMPORT_NUM_BANKS,
    TILE_COLS,
    TILE_PACKS,
    encode_slot_mode,
    resolve_and_validate_tile_ar_config,
    tile_ar_advance_epoch_direct,
    tile_ar_push_pack_oneshot,
    tile_ar_push_pack_rs,
    tile_ar_read_epoch_only,
    tile_ar_recv_tile_warp,
    tile_ar_slot_and_bank_offset,
    validate_decode_geometry,
    validate_tile_ar_ipc_params,
)
from ._w4a8_layer import (
    GB202_MID_M_MAX_REGS,
    GB202_MID_M_MAX_TOKENS,
    GB202_SMALL_M_MAX_REGS,
    GB202_SMALL_M_MAX_TOKENS,
    _fn_ctas_for_hidden,
    _persistent_grid_barrier,
    _producer_barrier,
    _router_split_k,
    _sh_fc1_split_k,
    _shared_expert_down_midm_smem_cta,
    _shared_expert_down_n64_cta,
    _shared_expert_down_n64_mxfp8_cta,
    _shared_expert_fc1_mxfp8_n32_midm_cta,
    _shared_expert_fc1_mxfp8_n32_smallm_cta,
    _shared_expert_fc1_mxfp8_smallm_cta,
    _shared_expert_fc1_mxfp8_smem_cta,
    _spin_wait_eq_i32,
    _flat,
    _sptr,
    _wo_a_split_k,
    query_persistent_blocks_per_sm,
)
from ._wo_router import (
    router_fast_gemv_topk_cta,
    router_gemv_topk_cta,
    router_midm_smem_cta,
    router_topk_4warp_single_row_cta,
    router_topk_single_row_warp,
    wo_a_midm_smem_cta,
    wo_a_smallm_n32_cta,
    wo_a_tile_cta,
    wo_b_midm_smem_cta,
    wo_b_smallm_mxfp8_cta,
    wo_b_tile_cta,
)

_H512_CHUNK = 512
_E4M3_MAX_F32 = 448.0


@cute.jit
def _hadamard_shared_cta(
    buf: cute.Tensor,
    hidden: cutlass.Constexpr[int],
    size: cutlass.Constexpr[int],
    tid: Int32,
    threads: cutlass.Constexpr[int],
) -> None:
    """Bit-exact normalized Sylvester Hadamard for 128- or 256-thread CTAs."""
    stages = int(size).bit_length() - 1
    half = int(size) // 2
    for stage in cutlass.range_constexpr(stages):
        stride = 1 << stage
        for q in cutlass.range_constexpr((int(hidden) // 2) // int(threads)):
            p = tid + Int32(q * int(threads))
            block = p // Int32(half)
            local = p - block * Int32(half)
            group = local // Int32(stride)
            j = (
                block * Int32(int(size))
                + group * Int32(2 * stride)
                + (local - group * Int32(stride))
            )
            left = buf[j]
            right = buf[j + Int32(stride)]
            buf[j] = _add_rn_f32(left, right)
            buf[j + Int32(stride)] = _sub_rn_f32(left, right)
        cute.arch.sync_threads()
    divisor = SQRT512_F32 if const_expr(int(size) == 512) else SQRT128_F32
    for q in cutlass.range_constexpr(int(hidden) // int(threads)):
        j = tid + Int32(q * int(threads))
        buf[j] = _div_rn_f32(buf[j], Float32(divisor))
    cute.arch.sync_threads()


@cute.jit
def _trellismx_input_h512_chunk_cta(
    y_norm_ptr: cute.Pointer,
    gate_up_suh: cute.Tensor,
    packed_a_ptr: cute.Pointer,
    scale_flat_u8: cute.Tensor,
    smem_h512: cute.Tensor,  # Float32[512]
    row: Int32,
    cidx: Int32,  # 0 .. (H // 512) - 1
    tid: Int32,  # 0 .. threads - 1 (128 or 256)
    *,
    hidden_size: cutlass.Constexpr[int],
    p8_input_mode: cutlass.Constexpr[str],  # "1plane" or "rp2"
    rp2_stride: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int] = 128,
) -> None:
    """Bit-exact ``bf16 -> fp16 -> H512 -> * gate_up_suh -> H128 -> E4M3/UE8M0-K32``.

    Parallelizes K32 quantization across 128 threads (8 threads/K32 block, 4 elems/thread,
    8-lane warp butterfly max reduction, coalesced 32-bit stores, ZERO local-memory spills)
    while staying 0-ULP bit-identical to ``fused_input_boundary_quantized``.
    When ``p8_input_mode == "rp2"``, also writes the second-order residual carrier
    ``x_lo = v - dq(x_hi)`` at row ``row + rp2_stride`` matching ``P8NativeTPMoE``.
    """
    offset = cidx * Int32(_H512_CHUNK)
    y_t = cute.make_tensor(
        y_norm_ptr,
        cute.make_layout((Int64(1) << Int64(36),)),
    )
    row_off = Int64(row) * Int64(hidden_size)
    # Step 1: BF16 -> exact FP16 rounding -> FP32 in SMEM.
    for i in cutlass.range_constexpr(_H512_CHUNK // int(threads)):
        j = tid + Int32(i * int(threads))
        smem_h512[j] = Float32(Float16(y_t[row_off + Int64(offset + j)]))
    cute.arch.sync_threads()

    # Step 2: Exact normalized H512 (div.rn.f32 by SQRT512_F32).
    _hadamard_shared_cta(smem_h512, _H512_CHUNK, _H512_CHUNK, tid, threads)

    # Step 3: Exact non-contracting mul.rn.f32 by gate_up_suh.
    for i in cutlass.range_constexpr(_H512_CHUNK // int(threads)):
        j = tid + Int32(i * int(threads))
        smem_h512[j] = _mul_rn_f32(
            smem_h512[j], Float32(gate_up_suh[Int64(offset + j)])
        )
    cute.arch.sync_threads()

    # Step 4: Exact normalized H128 (div.rn.f32 by SQRT128_F32).
    _hadamard_shared_cta(smem_h512, _H512_CHUNK, 128, tid, threads)

    # Step 5: Parallel 8-thread-per-K32-block quantization (128 threads = 16 blocks x 8 lanes).
    # Exact bitwise K32_PERMUTATION for (4*sub + 0..3): base_p + (0, 1, 8, 9).
    blocks = _H512_CHUNK // 32  # 16
    mx_blocks_per_row = hidden_size // 32
    pa_base_i64 = Int64(packed_a_ptr.toint())
    if tid < Int32(128):
        blk = tid >> Int32(3)  # 0..15
        sub = tid & Int32(7)  # 0..7
        base = blk * Int32(32)
        i0 = sub << Int32(2)
        base_p = (
            ((i0 & Int32(4)) ^ ((i0 & Int32(16)) >> Int32(2)))
            | ((i0 & Int32(8)) >> Int32(2))
            | (i0 & Int32(16))
        )
        v0 = smem_h512[base + base_p]
        v1 = smem_h512[base + base_p + Int32(1)]
        v2 = smem_h512[base + base_p + Int32(8)]
        v3 = smem_h512[base + base_p + Int32(9)]
        amax = fmax_f32(
            fmax_f32(fabs_f32(v0), fabs_f32(v1)),
            fmax_f32(fabs_f32(v2), fabs_f32(v3)),
        )
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=4))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))

        exponent = _ue8m0_exponent_s32(_div_rn_f32(amax, Float32(_E4M3_MAX_F32)))
        scale = _pow2_s32(exponent)
        if amax <= Float32(0.0):
            scale = Float32(1.0)
            exponent = Int32(0)

        blk_idx = Int64(row) * Int64(mx_blocks_per_row) + Int64(
            cidx * Int32(blocks) + blk
        )
        if sub == Int32(0):
            scale_flat_u8[blk_idx] = Uint8(exponent + Int32(127))

        w16_lo = _e4m3x2_rn_f32(_div_rn_f32(v1, scale), _div_rn_f32(v0, scale))
        w16_hi = _e4m3x2_rn_f32(_div_rn_f32(v3, scale), _div_rn_f32(v2, scale))
        w32 = (w16_lo & Uint32(0xFFFF)) | ((w16_hi & Uint32(0xFFFF)) << Uint32(16))
        byte_base = blk_idx * Int64(32)
        st_global_u32(pa_base_i64 + byte_base + Int64(sub << Int32(2)), w32)

        if const_expr(p8_input_mode == "rp2"):
            h0, h1, h2, h3 = cvt_e4m3x4_to_f32x4(w32)
            d0 = _sub_rn_f32(v0, _mul_rn_f32(h0, scale))
            d1 = _sub_rn_f32(v1, _mul_rn_f32(h1, scale))
            d2 = _sub_rn_f32(v2, _mul_rn_f32(h2, scale))
            d3 = _sub_rn_f32(v3, _mul_rn_f32(h3, scale))
            rp2_amax = fmax_f32(
                fmax_f32(fabs_f32(d0), fabs_f32(d1)),
                fmax_f32(fabs_f32(d2), fabs_f32(d3)),
            )
            rp2_amax = fmax_f32(
                rp2_amax, cute.arch.shuffle_sync_bfly(rp2_amax, offset=4)
            )
            rp2_amax = fmax_f32(
                rp2_amax, cute.arch.shuffle_sync_bfly(rp2_amax, offset=2)
            )
            rp2_amax = fmax_f32(
                rp2_amax, cute.arch.shuffle_sync_bfly(rp2_amax, offset=1)
            )

            rp2_exp = _ue8m0_exponent_s32(_div_rn_f32(rp2_amax, Float32(_E4M3_MAX_F32)))
            rp2_sc = _pow2_s32(rp2_exp)
            if rp2_amax <= Float32(0.0):
                rp2_sc = Float32(1.0)
                rp2_exp = Int32(0)

            rp2_blk = blk_idx + Int64(rp2_stride * mx_blocks_per_row)
            if sub == Int32(0):
                scale_flat_u8[rp2_blk] = Uint8(rp2_exp + Int32(127))
            rw16_lo = _e4m3x2_rn_f32(_div_rn_f32(d1, rp2_sc), _div_rn_f32(d0, rp2_sc))
            rw16_hi = _e4m3x2_rn_f32(_div_rn_f32(d3, rp2_sc), _div_rn_f32(d2, rp2_sc))
            rw32 = (rw16_lo & Uint32(0xFFFF)) | (
                (rw16_hi & Uint32(0xFFFF)) << Uint32(16)
            )
            st_global_u32(
                pa_base_i64 + rp2_blk * Int64(32) + Int64(sub << Int32(2)),
                rw32,
            )
    cute.arch.sync_threads()


@cute.jit
def _trellismx_output_h512_reduce_and_push_cta(
    route_output_ptr: cute.Pointer,
    down_svh_ptr: cute.Pointer,
    shared_out_ptr: cute.Pointer,
    topk_ids: cute.Tensor,
    topk_weights: cute.Tensor,
    mlp_local_ptr: cute.Pointer,
    slot_table: cute.Pointer,
    region_bytes: Int64,
    shard_packs: Int64,
    bank_off_packs: Int64,
    smem_h512: cute.Tensor,  # Float32[512]
    row: Int32,
    cidx: Int32,  # 0 .. (H // 512) - 1 -> emits tile pair (2*cidx, 2*cidx + 1)!
    tid: Int32,  # 0 .. threads - 1 (128 or 256)
    *,
    hidden_size: cutlass.Constexpr[int],
    experts: cutlass.Constexpr[int],
    top_k: cutlass.Constexpr[int],
    fp16_route_output: cutlass.Constexpr[bool],
    has_shared_expert: cutlass.Constexpr[bool],
    rank: Int32,
    world_size: cutlass.Constexpr[int],
    transport: cutlass.Constexpr[str],
    threads: cutlass.Constexpr[int] = 128,
    store_mlp_local: cutlass.Constexpr[bool] = True,
    wait_sh_sense: cutlass.Constexpr[bool] = False,
    sh_sense_addr: Int64 = Int64(0),
    sh_sense_tag: Int32 = Int32(0),
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Bit-exact P8CoupledTopKSum + [H128 * down_svh] + outer_h512 + Shared + Tile-Pair AR push.

    Returns ``(p0, p1, p2, p3)`` in warps 0 and 1 (covering tile ``2*cidx`` and
    ``2*cidx + 1``) so zero-barrier PostFfn can proceed directly into
    ``tile_ar_recv_tile_warp`` without an L2 ``mlp_local`` roundtrip!
    """
    col_base = cidx * Int32(_H512_CHUNK)
    row_base_pair = Int64(row) * Int64(top_k)
    r_base_i64 = Int64(route_output_ptr.toint())
    elem_bytes = 2 if const_expr(fp16_route_output) else 4
    route_stride_bytes = Int64(hidden_size * elem_bytes)

    if tid < Int32(128):
        t_col = tid * Int32(4)  # 128 threads x 4 = 512 elements
        a0, a1, a2, a3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        for k in cutlass.range_constexpr(top_k):
            p_idx = row_base_pair + Int64(k)
            eid = Int32(topk_ids[p_idx])
            wk = Float32(topk_weights[p_idx])
            if eid >= Int32(0) and eid < Int32(experts) and wk != Float32(0.0):
                ptr = (
                    r_base_i64
                    + p_idx * route_stride_bytes
                    + Int64(col_base + t_col) * Int64(elem_bytes)
                )
                if const_expr(fp16_route_output):
                    u0, u1 = _p8_ld_global_cs_v2_u32(ptr)
                    v0, v1, v2, v3 = _p8_unpack_f16x4_to_f32x4(u0, u1)
                else:
                    v0, v1, v2, v3 = _p8_ld_global_cs_v4_f32(ptr)
                a0 = _add_rn_f32(a0, _mul_rn_f32(wk, v0))
                a1 = _add_rn_f32(a1, _mul_rn_f32(wk, v1))
                a2 = _add_rn_f32(a2, _mul_rn_f32(wk, v2))
                a3 = _add_rn_f32(a3, _mul_rn_f32(wk, v3))

        smem_h512[t_col + Int32(0)] = a0
        smem_h512[t_col + Int32(1)] = a1
        smem_h512[t_col + Int32(2)] = a2
        smem_h512[t_col + Int32(3)] = a3
    cute.arch.sync_threads()

    if const_expr(fp16_route_output):
        # Linear pre-H128 FP16 route path: H128 -> * down_svh -> outer_h512.
        _hadamard_shared_cta(smem_h512, _H512_CHUNK, 128, tid, threads)
        if tid < Int32(128):
            t_col = tid * Int32(4)
            svh0, svh1, svh2, svh3 = _p8_ld_global_nc_f16x4_to_f32x4(
                Int64(down_svh_ptr.toint()) + Int64(col_base + t_col) * Int64(2)
            )
            smem_h512[t_col + Int32(0)] = _mul_rn_f32(smem_h512[t_col + Int32(0)], svh0)
            smem_h512[t_col + Int32(1)] = _mul_rn_f32(smem_h512[t_col + Int32(1)], svh1)
            smem_h512[t_col + Int32(2)] = _mul_rn_f32(smem_h512[t_col + Int32(2)], svh2)
            smem_h512[t_col + Int32(3)] = _mul_rn_f32(smem_h512[t_col + Int32(3)], svh3)
        cute.arch.sync_threads()

    # Exact outer H512 (div.rn.f32 by SQRT512_F32).
    _hadamard_shared_cta(smem_h512, _H512_CHUNK, _H512_CHUNK, tid, threads)

    # Wait for Shared Down chunk ONLY right before reading shared_out_ptr so 100% of
    # P8CoupledTopKSum + H128 + outer_h512 overlaps behind Shared Down!
    if const_expr(wait_sh_sense and has_shared_expert):
        if tid == Int32(0):
            _spin_wait_eq_i32(sh_sense_addr, sh_sense_tag)
        cute.arch.sync_threads()

    # Combine with Shared Down (when enabled) and emit BOTH 256-col tiles (2*cidx, 2*cidx+1)
    # directly into PCIe Lamport MLP-AR (64 threads = warps 0 & 1 x 8 BF16 = 2 x 512B!).
    out_p0, out_p1, out_p2, out_p3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
    if tid < Int32(64):
        sub_tile = tid >> Int32(5)  # 0 or 1
        lane_t = tid & Int32(31)
        tile_t = cidx * Int32(2) + sub_tile
        row_packs = Int64(hidden_size // 8)
        pack_in_row = tile_t * Int32(TILE_PACKS) + lane_t
        pack_idx = Int64(row) * row_packs + Int64(pack_in_row)
        s0 = tid * Int32(8)
        v0 = smem_h512[s0 + Int32(0)]
        v1 = smem_h512[s0 + Int32(1)]
        v2 = smem_h512[s0 + Int32(2)]
        v3 = smem_h512[s0 + Int32(3)]
        v4 = smem_h512[s0 + Int32(4)]
        v5 = smem_h512[s0 + Int32(5)]
        v6 = smem_h512[s0 + Int32(6)]
        v7 = smem_h512[s0 + Int32(7)]
        if const_expr(has_shared_expert):
            sw0, sw1, sw2, sw3 = ld_global_v4_u32(
                Int64(shared_out_ptr.toint()) + pack_idx * Int64(16)
            )
            b0, b1 = unpack_bf16x2(sw0)
            b2, b3 = unpack_bf16x2(sw1)
            b4, b5 = unpack_bf16x2(sw2)
            b6, b7 = unpack_bf16x2(sw3)
            v0, v1, v2, v3 = v0 + b0, v1 + b1, v2 + b2, v3 + b3
            v4, v5, v6, v7 = v4 + b4, v5 + b5, v6 + b6, v7 + b7
        out_p0 = pack_f32x2_to_bfloat2(v0, v1)
        out_p1 = pack_f32x2_to_bfloat2(v2, v3)
        out_p2 = pack_f32x2_to_bfloat2(v4, v5)
        out_p3 = pack_f32x2_to_bfloat2(v6, v7)
        if const_expr(store_mlp_local):
            st_global_v4_u32(
                Int64(mlp_local_ptr.toint()) + pack_idx * Int64(16),
                out_p0,
                out_p1,
                out_p2,
                out_p3,
            )
        if const_expr(world_size > 1):
            if const_expr(transport == "oneshot"):
                tile_ar_push_pack_oneshot(
                    slot_table,
                    region_bytes,
                    shard_packs,
                    bank_off_packs,
                    pack_idx,
                    out_p0,
                    out_p1,
                    out_p2,
                    out_p3,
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
                    out_p0,
                    out_p1,
                    out_p2,
                    out_p3,
                    rank,
                    world_size,
                )
    cute.arch.sync_threads()
    return out_p0, out_p1, out_p2, out_p3


@dataclass(frozen=True)
class TrellisMXDecodeScratchLayout:
    """Caller-owned scratch layout shared across Stage 1 (Pre-FFN) & Stage 3 (Post-FFN)."""

    total_bytes: int
    sync_cnt_pre_off: int
    sync_sense_pre_off: int
    epoch_pre_off: int
    sync_cnt_post_off: int
    sync_sense_post_off: int
    epoch_post_off: int
    wo_splitk_flags_off: int
    wo_tile_ready_off: int
    fn0_arrive_off: int
    fn1_arrive_off: int
    router_counter_off: int
    sh_fc1_splitk_flags_off: int
    sh_h512_cnt_off: int
    sh_h512_sense_off: int
    end_sq_ctrl_off: int
    mlp_h512_ready_off: int
    wo_tmp_off: int
    wo_splitk_off: int
    wo_local_off: int
    fn0_partials_off: int
    fn1_partials_off: int
    attn_pre_off: int
    attn_post_off: int
    attn_comb_off: int
    ffn_post_off: int
    ffn_comb_off: int
    y_pre_norm_off: int
    tile_sq_off: int
    y_ffn_norm_off: int
    y_ffn_fp8_off: int
    y_ffn_sf_off: int
    router_partials_off: int
    router_logits_off: int
    topk_logits_off: int
    topk_ids_off: int
    topk_weights_off: int
    sh_fc1_splitk_off: int
    shared_inter_off: int
    shared_out_off: int
    mlp_local_off: int
    resid_mid_off: int

    def spec(self, device: torch.device) -> ScratchBufferSpec:
        return scratch_buffer_spec(
            "decode_trellismx_layer",
            nbytes=self.total_bytes,
            device=torch.device(device),
            alignment=SCRATCH_ALIGN_BYTES,
        )


def trellismx_decode_split_k_params(
    *,
    max_tokens: int,
    hidden_size: int,
    local_groups: int,
    rank_dim: int,
    group_width: int = 4096,
    experts: int = 384,
    shared_inter: int = 0,
) -> tuple[int, int, int]:
    """Deterministic ``(wo_a_split_k, router_split_k, sh_fc1_split_k)`` for TrellisMX P8 decode."""
    is_small_m = int(max_tokens) <= GB202_SMALL_M_MAX_TOKENS
    num_warps = 4 if is_small_m else 8
    grid_cap = 564 if is_small_m else 376
    can_n32_wo = (int(rank_dim) % 128 == 0) and (int(group_width) % 128 == 0)
    wo_n_step = 32 if ((not is_small_m) or (is_small_m and can_n32_wo)) else 16
    sh_n_step = 32 if int(shared_inter) > 0 else 16
    fn_ctas = _fn_ctas_for_hidden(hidden_size)
    wo_a_sk = _wo_a_split_k(
        local_groups,
        rank_dim,
        grid_cap,
        group_width,
        num_warps,
        fn_ctas,
        n_step=wo_n_step,
    )
    if is_small_m:
        router_sk = _router_split_k(
            hidden_size,
            experts,
            num_warps,
            shared_inter,
            grid_cap,
            decouple_sh_fc1=False,
            fn_ctas_override=fn_ctas,
        )
    else:
        r_b = (int(experts) + 15) // 16
        router_sk = (
            4
            if (r_b * 4 <= 128 and (int(hidden_size) // 128) % 4 == 0)
            else (2 if ((int(hidden_size) // 128) % 2 == 0) else 1)
        )
    sh_fc1_sk = _sh_fc1_split_k(
        hidden_size,
        shared_inter,
        num_warps,
        grid_cap if is_small_m else 192,
        n_step=sh_n_step,
    )
    return wo_a_sk, router_sk, sh_fc1_sk


def compute_trellismx_decode_scratch_layout(
    *,
    max_tokens: int,
    hidden_size: int,
    local_groups: int,
    rank_dim: int,
    experts: int,
    top_k: int,
    shared_inter: int = 0,
    wo_a_split_k: int = 8,
    router_split_k: int = 20,
    sh_fc1_split_k: int = 10,
) -> TrellisMXDecodeScratchLayout:
    """Deterministic layout invariant across Stage 1 (PreFfn), Stage 3 (PostFfn), and preparation."""
    m = int(max_tokens)
    h = int(hidden_size)
    if h <= 0 or h % _H512_CHUNK != 0:
        raise ValueError(
            f"TrellisMX decode requires hidden_size to be a positive multiple of {_H512_CHUNK}, got {h}"
        )
    if int(local_groups) <= 0:
        raise ValueError(f"local_groups must be >= 1, got {local_groups}")
    if int(rank_dim) < 128 or int(rank_dim) % 128 != 0:
        raise ValueError(f"rank_dim must be a positive multiple of 128, got {rank_dim}")
    num_tiles = h // TILE_COLS
    num_h512 = h // _H512_CHUNK
    fn_ctas = _fn_ctas_for_hidden(h)
    m_tiles = (m + 7) // 8
    max_pairs = m * int(top_k)
    wo_n16_blocks = int(local_groups) * (int(rank_dim) // 16)
    wo_n32_blocks = int(local_groups) * max(1, int(rank_dim) // 32)
    r_n_blocks = (int(experts) + 15) // 16
    r_n_blocks_32 = (int(experts) + 31) // 32
    sh_n16_blocks = max(1, int(shared_inter) // 16)
    sh_n32_blocks = max(1, int(shared_inter) // 32)
    # Floors cover the maximum split-K values returned by trellismx_decode_split_k_params()
    # (wo_a <= 8, router <= 20, sh_fc1 <= 8) so Stage 1, Stage 3, and preparation always
    # produce identical scratch layouts regardless of group_width or expert count.
    eff_wo_sk = max(int(wo_a_split_k), 8)
    eff_r_sk = max(int(router_split_k), 20)
    eff_sh_sk = max(int(sh_fc1_split_k), 10)

    cursor = 0

    def alloc(nbytes: int) -> int:
        nonlocal cursor
        off = cursor
        cursor = align_up(cursor + max(int(nbytes), 16), SCRATCH_ALIGN_BYTES)
        return off

    # Self-resetting 128B-padded control block [0 .. wo_tmp_off) zeroed once before first launch.
    sync_cnt_pre_off = alloc(16 * 128)
    sync_sense_pre_off = alloc(16 * 128)
    epoch_pre_off = alloc(384)
    sync_cnt_post_off = alloc(8 * 128)
    sync_sense_post_off = alloc(8 * 128)
    epoch_post_off = alloc(384)
    wo_splitk_flags_off = alloc(wo_n16_blocks * 128)
    wo_tile_ready_off = alloc((2 * num_tiles + 4) * 128)
    fn0_arrive_off = alloc(4 * 128)
    fn1_arrive_off = alloc(4 * 128)
    router_counter_off = alloc(
        max(
            (r_n_blocks + 6) * 128,
            ((int(experts) * 4 + 127) // 128) * 128 + 18 * 128,
        )
    )
    sh_fc1_splitk_flags_off = alloc(sh_n16_blocks * 128)
    sh_h512_cnt_off = alloc(num_h512 * 128)
    sh_h512_sense_off = alloc(num_h512 * 128)
    end_sq_ctrl_off = alloc(4 * 128)
    mlp_h512_ready_off = alloc(num_tiles * 128)

    wo_tmp_off = alloc(m * int(local_groups) * int(rank_dim) * 2)
    wo_splitk_slots = max(
        wo_n16_blocks * eff_wo_sk,
        wo_n32_blocks * eff_wo_sk * 2,
        640,
    )
    wo_splitk_off = alloc(wo_splitk_slots * m_tiles * 128 * 4)
    wo_local_off = alloc(m * h * 2)
    fn0_partials_off = alloc(m * fn_ctas * MHC_PARTIAL_STRIDE * 4)
    fn1_partials_off = alloc(m * fn_ctas * MHC_PARTIAL_STRIDE * 4)
    attn_pre_off = alloc(m * 4 * 4)
    attn_post_off = alloc(m * 4 * 4)
    attn_comb_off = alloc(m * 16 * 4)
    ffn_post_off = alloc(m * 4 * 4)
    ffn_comb_off = alloc(m * 16 * 4)
    y_pre_norm_off = alloc(m * h * 2)
    tile_sq_off = alloc(m * num_tiles * 4)
    y_ffn_norm_off = alloc(m * h * 2)
    y_ffn_fp8_off = alloc(m * h)
    y_ffn_sf_off = alloc(m * (h // 32))
    r_partials_base_bytes = align_up(
        max(r_n_blocks * 128, r_n_blocks_32 * 256) * eff_r_sk * m_tiles * 4,
        256,
    )
    router_partials_off = alloc(
        r_partials_base_bytes + 8 * int(experts) * 12 + int(experts) * 2 * 4
    )
    router_logits_off = alloc(m * int(experts) * 4)
    topk_logits_off = alloc(max_pairs * 4)
    topk_ids_off = alloc(max_pairs * 4)
    topk_weights_off = alloc(max_pairs * 4)
    sh_fc1_splitk_off = alloc(
        max(
            sh_n16_blocks * eff_sh_sk * m_tiles * 256 * 4,
            sh_n32_blocks * eff_sh_sk * m_tiles * 512 * 4,
        )
    )
    shared_inter_off = alloc(max(1, m * int(shared_inter)) * 2 + 256)
    shared_out_off = alloc(m * h * 2)
    mlp_local_off = alloc(m * h * 2)
    resid_mid_off = alloc(m * 4 * h * 2)

    return TrellisMXDecodeScratchLayout(
        total_bytes=cursor,
        sync_cnt_pre_off=sync_cnt_pre_off,
        sync_sense_pre_off=sync_sense_pre_off,
        epoch_pre_off=epoch_pre_off,
        sync_cnt_post_off=sync_cnt_post_off,
        sync_sense_post_off=sync_sense_post_off,
        epoch_post_off=epoch_post_off,
        wo_splitk_flags_off=wo_splitk_flags_off,
        wo_tile_ready_off=wo_tile_ready_off,
        fn0_arrive_off=fn0_arrive_off,
        fn1_arrive_off=fn1_arrive_off,
        router_counter_off=router_counter_off,
        sh_fc1_splitk_flags_off=sh_fc1_splitk_flags_off,
        sh_h512_cnt_off=sh_h512_cnt_off,
        sh_h512_sense_off=sh_h512_sense_off,
        end_sq_ctrl_off=end_sq_ctrl_off,
        mlp_h512_ready_off=mlp_h512_ready_off,
        wo_tmp_off=wo_tmp_off,
        wo_splitk_off=wo_splitk_off,
        wo_local_off=wo_local_off,
        fn0_partials_off=fn0_partials_off,
        fn1_partials_off=fn1_partials_off,
        attn_pre_off=attn_pre_off,
        attn_post_off=attn_post_off,
        attn_comb_off=attn_comb_off,
        ffn_post_off=ffn_post_off,
        ffn_comb_off=ffn_comb_off,
        y_pre_norm_off=y_pre_norm_off,
        tile_sq_off=tile_sq_off,
        y_ffn_norm_off=y_ffn_norm_off,
        y_ffn_fp8_off=y_ffn_fp8_off,
        y_ffn_sf_off=y_ffn_sf_off,
        router_partials_off=router_partials_off,
        router_logits_off=router_logits_off,
        topk_logits_off=topk_logits_off,
        topk_ids_off=topk_ids_off,
        topk_weights_off=topk_weights_off,
        sh_fc1_splitk_off=sh_fc1_splitk_off,
        shared_inter_off=shared_inter_off,
        shared_out_off=shared_out_off,
        mlp_local_off=mlp_local_off,
        resid_mid_off=resid_mid_off,
    )


def init_trellismx_decode_scratch(
    scratch: torch.Tensor, layout: TrellisMXDecodeScratchLayout
) -> None:
    if scratch.numel() * scratch.element_size() < layout.total_bytes:
        raise ValueError(
            f"TrellisMX decode scratch too small: need {layout.total_bytes} B"
        )
    scratch.view(torch.uint8).narrow(0, 0, layout.wo_tmp_off).zero_()


class TrellisMXPreFfnKernel:
    """Stage 1 PDL kernel: invRoPE+WO-A || attn.fn -> WO-B || Attn-AR -> mHC+Norm -> Router || Shared FC1 || P8 Input Boundary."""

    def __init__(
        self,
        *,
        hidden_size: int = 5120,
        experts: int = 384,
        top_k: int = 6,
        local_groups: int = 2,
        rank_dim: int = 1024,
        group_width: int = 4096,
        shared_inter: int = 0,
        world_size: int = 4,
        rank: int = 0,
        max_tokens: int = 16,
        transport: str | None = None,
        wire_mode: str = "bf16",
        p8_input_mode: str = "1plane",
        rp2_stride: int = 0,
        has_token_scale: bool = False,
        fuse_inv_rope: bool = True,
        head_dim: int = 512,
        nope_dim: int = 448,
        rope_dim: int = 64,
        fn_is_bf16: bool = False,
        norm_is_bf16: bool = True,
        score_func: str = "sigmoid",
        renormalize: bool = True,
        has_correction_bias: bool = True,
        has_image_bias: bool = False,
        has_valid_tokens: bool = False,
        bias_is_bf16: bool = False,
        rms_eps: float = 1e-20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
        sinkhorn_iters: int = 20,
        swiglu_limit: float | None = None,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        num_banks: int = LAMPORT_NUM_BANKS,
        use_pdl: bool = True,
    ) -> None:
        validate_decode_geometry(
            backend="trellismx_p8",
            hidden_size=hidden_size,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            group_width=group_width,
            shared_inter=shared_inter,
            world_size=world_size,
            rank=rank,
            max_tokens=max_tokens,
            fuse_inv_rope=fuse_inv_rope,
            head_dim=head_dim,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
            has_attn_fn=True,
            p8_input_mode=p8_input_mode,
            rp2_stride=rp2_stride,
        )
        eff_transport, _, eff_wire_mode = resolve_and_validate_tile_ar_config(
            world_size=world_size,
            rank=rank,
            transport=transport,
            wire_mode=wire_mode,
        )
        self.hidden_size = int(hidden_size)
        self.num_tiles = self.hidden_size // TILE_COLS
        self.num_h512 = self.hidden_size // _H512_CHUNK
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.local_groups = int(local_groups)
        self.rank_dim = int(rank_dim)
        self.group_width = int(group_width)
        self.shared_inter = int(shared_inter)
        self.has_shared_expert = self.shared_inter > 0
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.max_tokens = int(max_tokens)
        self.transport = eff_transport
        self.wire_mode = eff_wire_mode
        self.p8_input_mode = str(p8_input_mode)
        self.rp2_stride = int(rp2_stride)
        self.has_token_scale = bool(has_token_scale)
        self.fuse_inv_rope = bool(fuse_inv_rope)
        self.head_dim = int(head_dim)
        self.nope_dim = int(nope_dim)
        self.rope_dim = int(rope_dim)
        self.fn_is_bf16 = bool(fn_is_bf16)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.bias_is_bf16 = bool(bias_is_bf16)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        if int(num_banks) < 1:
            raise ValueError(
                f"TrellisMXPreFfnKernel requires num_banks >= 1, got {num_banks}"
            )
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        # Dual-occupancy GB202 regime matching W4A8DecodeLayerKernel.
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.target_ctas_per_sm = 3 if self.is_small_m else 2
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_rregcount = (
            GB202_SMALL_M_MAX_REGS if self.is_small_m else GB202_MID_M_MAX_REGS
        )
        can_n32_wo = (self.rank_dim % 128 == 0) and (self.group_width % 128 == 0)
        self.use_mxfp8_wo_a = False
        self.use_mxfp8_wo_b = can_n32_wo
        self.use_smallm_n32_wo_a = self.is_small_m and can_n32_wo
        self.use_smallm_smem_wo_b = self.is_small_m and self.use_mxfp8_wo_b
        self.use_mxfp8_sh_down = self.has_shared_expert
        self.sh_n_step = 32 if self.has_shared_expert else 16
        self.fn_ctas = _fn_ctas_for_hidden(self.hidden_size)
        self.wo_a_split_k, self.router_split_k, self.sh_fc1_split_k = (
            trellismx_decode_split_k_params(
                max_tokens=self.max_tokens,
                hidden_size=self.hidden_size,
                local_groups=self.local_groups,
                rank_dim=self.rank_dim,
                group_width=self.group_width,
                experts=self.experts,
                shared_inter=self.shared_inter,
            )
        )
        # Union SMEM:
        #   SmallM: N32 ShFC1 (14,080 B) / N32 WO-A (13,056 B) + 256B ctrl <= 16,384 B -> 3 CTAs/SM.
        #   MidM:   N32 ShFC1 (33,536 B) / WO-B (20 KiB) + 256B ctrl <= 34,816 B (< 48 KiB) -> 2 CTAs/SM.
        self.smem_bytes = 16384 if self.is_small_m else 34816
        self.smem_words = self.smem_bytes // 4

    def scratch_layout(self) -> TrellisMXDecodeScratchLayout:
        return compute_trellismx_decode_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            experts=self.experts,
            top_k=self.top_k,
            shared_inter=self.shared_inter,
            wo_a_split_k=self.wo_a_split_k,
            router_split_k=self.router_split_k,
            sh_fc1_split_k=self.sh_fc1_split_k,
        )

    @cute.jit
    def __call__(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _ap20: cute.Pointer,
        _ap21: cute.Pointer,
        _ap22: cute.Pointer,
        _ap23: cute.Pointer,
        _ap24: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        _as4: Int64,
        scratch_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        active_wo_groups: Int32,
        rank: Int32,
        slot_mode: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _ap20,
            _ap21,
            _ap22,
            _ap23,
            _ap24,
            _as0,
            _as1,
            _as2,
            _as3,
            _as4,
            scratch_ptr,
            routed_scaling_factor,
            rows,
            active_wo_groups,
            rank,
            slot_mode,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.target_ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _ap20: cute.Pointer,
        _ap21: cute.Pointer,
        _ap22: cute.Pointer,
        _ap23: cute.Pointer,
        _ap24: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        _as4: Int64,
        scratch_ptr: cute.Pointer,
        routed_scaling_factor: Float32,
        rows: Int32,
        active_wo_groups: Int32,
        rank: Int32,
        slot_mode: Int32,
    ) -> None:
        args_ptr = (
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _ap20,
            _ap21,
            _ap22,
            _ap23,
            _ap24,
            _as0,
            _as1,
            _as2,
            _as3,
            _as4,
        )
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class UnionStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(UnionStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_partials = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((2 * self.num_warps * 128,)),
        )
        smem_h512 = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((_H512_CHUNK,)),
        )
        smem_flag = cute.make_tensor(
            cute.make_ptr(
                Int32,
                smem_base + Int32(self.smem_bytes - 256),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((16,)),
        )

        layout = self.scratch_layout()

        fn_dt = BFloat16 if const_expr(self.fn_is_bf16) else Float32
        norm_dt = BFloat16 if const_expr(self.norm_is_bf16) else Float32
        bias_dt = BFloat16 if const_expr(self.bias_is_bf16) else Float32

        # Store prologue scalars in smem_flag[8,9,15] -> 0 live prologue regs (0 B lmem!).
        base_epoch_init = ld_global_acquire_i32(
            Int64(scratch_ptr.toint()) + Int64(layout.epoch_pre_off)
        )
        if tid == Int32(0):
            smem_flag[8] = base_epoch_init
            smem_flag[15] = Int32(gdim)
        cute.arch.sync_threads()

        gen_init = Uint32(0)
        if const_expr(self.world_size > 1):
            gen_init = tile_ar_read_epoch_only(
                load_arg_ptr(args_ptr, TMX_PRE_SIGNAL_PTRS, Int64, 8),
                rank,
                slot_mode,
            )
        if tid == Int32(0):
            smem_flag[9] = gen_init.to(Int32)
        cute.arch.sync_threads()
        if tid == Int32(0):
            ent_cnt_pre = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_pre_off) + Int64(128)
            )
            ent_sense_pre = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_pre_off) + Int64(256)
            )
            prev_ent_pre = _atomic_add_acq_rel_gpu_i32(ent_cnt_pre, Int32(1))
            if prev_ent_pre == Int32(gdim) - Int32(1):
                _st_relaxed_gpu_i32(ent_cnt_pre, Int32(0))
                st_global_release_i32(ent_sense_pre, smem_flag[8] + Int32(1))

        # =====================================================================
        # PHASE 0: invRoPE + WO-A (N32 SMEM -> MXFP8 wo_tmp) || Decoupled attn.fn + Sinkhorn
        # =====================================================================
        grid_ctas_p0 = smem_flag[15]
        wo_n_step = 32 if ((not self.is_small_m) or self.use_smallm_n32_wo_a) else 16
        wo_n_blocks = self.local_groups * (self.rank_dim // wo_n_step)
        active_wo_n_blocks = active_wo_groups * Int32(self.rank_dim // wo_n_step)
        eff_wo_sk_p0 = Int32(self.wo_a_split_k)
        if const_expr((not self.is_small_m) or self.use_smallm_n32_wo_a):
            if active_wo_groups < Int32(self.local_groups):
                avail_wo_ctas = grid_ctas_p0 - Int32(self.fn_ctas)
                if avail_wo_ctas >= active_wo_n_blocks and active_wo_n_blocks > Int32(
                    0
                ):
                    cand_sk = cutlass.min(
                        Int32(
                            max(self.wo_a_split_k, 8)
                            if const_expr(self.is_small_m)
                            else 5
                        ),
                        avail_wo_ctas // active_wo_n_blocks,
                    )
                    if cand_sk > eff_wo_sk_p0:
                        eff_wo_sk_p0 = cand_sk
        eff_woa_tasks = active_wo_n_blocks * eff_wo_sk_p0

        wo_b_blocks = self.hidden_size // 16
        wo_b_per_tile = TILE_COLS // 16
        inline_p1_recv_p0 = (
            (rows <= Int32(8))
            if const_expr(self.is_small_m)
            else cutlass.Boolean(False)
        )
        k_recv_p1 = Int32(1)
        if const_expr(self.is_small_m):
            if (not inline_p1_recv_p0) and grid_ctas_p0 >= Int32(
                wo_b_blocks + 4 * self.num_tiles
            ):
                k_recv_p1 = Int32(4)
            elif (not inline_p1_recv_p0) and grid_ctas_p0 >= Int32(
                wo_b_blocks + 2 * self.num_tiles
            ):
                k_recv_p1 = Int32(2)
        else:
            if rows > Int32(16):
                k_recv_p1 = Int32(4)
            elif rows > Int32(8):
                k_recv_p1 = Int32(2)
        recv_total_p1 = Int32(self.num_tiles) * k_recv_p1
        p1_non_fn_need = (
            (Int32(wo_b_blocks) + (Int32(0) if inline_p1_recv_p0 else recv_total_p1))
            if const_expr(self.is_small_m)
            else Int32(wo_b_blocks)
        )
        fn_prods_p0 = (
            cutlass.min(rows, Int32(self.fn_ctas)) if rows > Int32(1) else Int32(1)
        )
        decouple_attn_fn = (grid_ctas_p0 >= eff_woa_tasks + Int32(self.fn_ctas)) and (
            grid_ctas_p0 >= p1_non_fn_need + Int32(self.fn_ctas)
        )
        split_p0 = decouple_attn_fn or (
            grid_ctas_p0 >= eff_woa_tasks + Int32(self.fn_ctas)
        )
        fn0_cta_base = (
            (grid_ctas_p0 - Int32(self.fn_ctas)) if decouple_attn_fn else eff_woa_tasks
        )
        is_decoupled_fn0 = decouple_attn_fn and (cta >= fn0_cta_base)
        p0_prods_init = active_wo_n_blocks + (
            Int32(0) if decouple_attn_fn else fn_prods_p0
        )
        overlap_ar_p0 = (
            (grid_ctas_p0 >= Int32(wo_b_blocks + self.num_tiles))
            if const_expr(self.is_small_m)
            else (grid_ctas_p0 >= Int32(wo_b_blocks))
        )
        use_wo_a_grp_sync = (
            split_p0
            and overlap_ar_p0
            and decouple_attn_fn
            and const_expr((self.local_groups <= 8) and ((self.rank_dim % 128) == 0))
        )
        if tid == Int32(0):
            smem_flag[4] = fn0_cta_base
            smem_flag[5] = p0_prods_init
            smem_flag[6] = (
                Int32(2) if use_wo_a_grp_sync else (Int32(1) if split_p0 else Int32(0))
            )
            smem_flag[7] = fn_prods_p0
            smem_flag[11] = Int32(1) if inline_p1_recv_p0 else Int32(0)
            smem_flag[12] = Int32(1) if is_decoupled_fn0 else Int32(0)
            smem_flag[13] = Int32(1) if decouple_attn_fn else Int32(0)
            smem_flag[14] = k_recv_p1
        cute.arch.sync_threads()

        is_p0_prod = cutlass.Boolean(False)
        do_wo_a = (smem_flag[12] == Int32(0)) and (
            (cta < eff_woa_tasks) or (smem_flag[6] == Int32(0))
        )
        if do_wo_a:
            t_wo = cta
            while t_wo < eff_woa_tasks:
                if const_expr(self.is_small_m and self.use_smallm_n32_wo_a):
                    wo_a_smallm_n32_cta(
                        load_arg_ptr(args_ptr, TMX_PRE_ATTN_OUT, BFloat16),
                        _flat(load_arg_ptr(args_ptr, TMX_PRE_POSITIONS, Int64, 8)),
                        load_arg_ptr(args_ptr, TMX_PRE_COS_SIN, Float32),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_A_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_A_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                        _sptr(scratch_ptr, Float32, layout.wo_splitk_off),
                        _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                        smem_base,
                        smem_flag,
                        t_wo // eff_wo_sk_p0,
                        t_wo % eff_wo_sk_p0,
                        tid,
                        rows,
                        active_wo_groups,
                        load_arg_i64(args_ptr, TMX_PRE_COS_SIN_STRIDE),
                        local_groups=self.local_groups,
                        rank_dim=self.rank_dim,
                        group_width=self.group_width,
                        max_split_k=max(self.wo_a_split_k, 8),
                        fuse_inv_rope=self.fuse_inv_rope,
                        max_tokens=self.max_tokens,
                        head_dim=self.head_dim,
                        nope_dim=self.nope_dim,
                        rope_dim=self.rope_dim,
                        flag_stride_bytes=128,
                        eff_split_k=eff_wo_sk_p0,
                        use_mxfp8_mma=self.use_mxfp8_wo_a,
                        emit_mxfp8_out=self.use_mxfp8_wo_b,
                    )
                elif const_expr(self.is_small_m):
                    wo_a_tile_cta(
                        load_arg_ptr(args_ptr, TMX_PRE_ATTN_OUT, BFloat16),
                        _flat(load_arg_ptr(args_ptr, TMX_PRE_POSITIONS, Int64, 8)),
                        load_arg_ptr(args_ptr, TMX_PRE_COS_SIN, Float32),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_A_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_A_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                        _sptr(scratch_ptr, Float32, layout.wo_splitk_off),
                        _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                        smem_partials,
                        smem_flag,
                        t_wo // Int32(self.wo_a_split_k),
                        t_wo % Int32(self.wo_a_split_k),
                        tid,
                        rows,
                        active_wo_groups,
                        load_arg_i64(args_ptr, TMX_PRE_COS_SIN_STRIDE),
                        local_groups=self.local_groups,
                        rank_dim=self.rank_dim,
                        group_width=self.group_width,
                        split_k=self.wo_a_split_k,
                        num_warps=self.num_warps,
                        fuse_inv_rope=self.fuse_inv_rope,
                        head_dim=self.head_dim,
                        nope_dim=self.nope_dim,
                        rope_dim=self.rope_dim,
                        mt_group=2,
                        flag_stride_bytes=128,
                    )
                else:
                    wo_a_midm_smem_cta(
                        load_arg_ptr(args_ptr, TMX_PRE_ATTN_OUT, BFloat16),
                        _flat(load_arg_ptr(args_ptr, TMX_PRE_POSITIONS, Int64, 8)),
                        load_arg_ptr(args_ptr, TMX_PRE_COS_SIN, Float32),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_A_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_A_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                        _sptr(scratch_ptr, Float32, layout.wo_splitk_off),
                        _sptr(scratch_ptr, Int32, layout.wo_splitk_flags_off),
                        smem_base,
                        smem_flag,
                        t_wo // eff_wo_sk_p0,
                        t_wo % eff_wo_sk_p0,
                        tid,
                        rows,
                        active_wo_groups,
                        load_arg_i64(args_ptr, TMX_PRE_COS_SIN_STRIDE),
                        local_groups=self.local_groups,
                        rank_dim=self.rank_dim,
                        group_width=self.group_width,
                        split_k=self.wo_a_split_k,
                        fuse_inv_rope=self.fuse_inv_rope,
                        max_tokens=self.max_tokens,
                        head_dim=self.head_dim,
                        nope_dim=self.nope_dim,
                        rope_dim=self.rope_dim,
                        flag_stride_bytes=128,
                        eff_split_k=eff_wo_sk_p0,
                        use_mxfp8_mma=self.use_mxfp8_wo_a,
                        emit_mxfp8_out=self.use_mxfp8_wo_b,
                    )
                if smem_flag[0] != Int32(0):
                    if smem_flag[6] == Int32(2):
                        if tid == Int32(0):
                            n_blk_pg = Int32(self.rank_dim // wo_n_step)
                            g_done = (t_wo // eff_wo_sk_p0) // n_blk_pg
                            gc_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.sync_cnt_pre_off + 8 * 128)
                                + Int64(g_done) * Int64(128)
                            )
                            prev_g = _atomic_add_acq_rel_gpu_i32(gc_addr, Int32(1))
                            if prev_g == n_blk_pg - Int32(1):
                                _st_relaxed_gpu_i32(gc_addr, Int32(0))
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.sync_sense_pre_off + 8 * 128)
                                    + Int64(g_done) * Int64(128),
                                    smem_flag[8] + Int32(1),
                                )
                    else:
                        is_p0_prod = cutlass.Boolean(True)
                t_wo = (
                    eff_woa_tasks
                    if (smem_flag[6] != Int32(0))
                    else (t_wo + smem_flag[15])
                )

        split_p0_f = smem_flag[6] != Int32(0)
        fn0_base_f = smem_flag[4]
        do_fn0 = (
            (cta >= fn0_base_f and cta < fn0_base_f + Int32(self.fn_ctas))
            if split_p0_f
            else (cta < Int32(self.fn_ctas))
        )
        if do_fn0:
            fi0 = (cta - fn0_base_f) if split_p0_f else cta
            while fi0 < Int32(self.fn_ctas):
                mhc_background_fn_sinkhorn_cta(
                    load_arg_ptr(args_ptr, TMX_PRE_RESID_IN, BFloat16),
                    load_arg_ptr(args_ptr, TMX_PRE_ATTN_FN, fn_dt),
                    _flat(load_arg_ptr(args_ptr, TMX_PRE_ATTN_SCALE, Float32, 4), 16),
                    _flat(load_arg_ptr(args_ptr, TMX_PRE_ATTN_BIAS, Float32, 4), 16),
                    _flat(_sptr(scratch_ptr, Float32, layout.fn0_partials_off), 28),
                    _sptr(scratch_ptr, Float32, layout.fn0_partials_off),
                    _sptr(scratch_ptr, Int32, layout.fn0_arrive_off),
                    _flat(_sptr(scratch_ptr, Float32, layout.attn_pre_off), 24),
                    _flat(_sptr(scratch_ptr, Float32, layout.attn_post_off), 24),
                    _flat(_sptr(scratch_ptr, Float32, layout.attn_comb_off), 24),
                    smem_partials,
                    smem_flag,
                    fi0,
                    tid,
                    rows,
                    hidden_size=self.hidden_size,
                    fn_ctas=self.fn_ctas,
                    num_warps=self.num_warps,
                    fn_is_bf16=self.fn_is_bf16,
                    rms_eps=self.rms_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.sinkhorn_iters,
                    replay_tag=((smem_flag[8] + Int32(1)) if split_p0_f else Int32(0)),
                    stage_resid_smem=True,
                    parallel_sinkhorn_min_tokens=2,
                )
                if smem_flag[0] != Int32(0):
                    if smem_flag[13] != Int32(0):
                        if tid == Int32(0):
                            fn_p0_r = smem_flag[7]
                            if fn_p0_r == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn0_arrive_off + 128),
                                    smem_flag[8] + Int32(1),
                                )
                            else:
                                prev_f0 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn0_arrive_off + 256),
                                    Int32(1),
                                )
                                if prev_f0 == fn_p0_r - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn0_arrive_off + 256),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn0_arrive_off + 128),
                                        smem_flag[8] + Int32(1),
                                    )
                    else:
                        is_p0_prod = cutlass.Boolean(True)
                fi0 = Int32(self.fn_ctas) if split_p0_f else (fi0 + smem_flag[15])

        if smem_flag[6] == Int32(1):
            if smem_flag[12] == Int32(0):
                _producer_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                    0,
                    smem_flag[8] + Int32(1),
                    is_p0_prod,
                    smem_flag[5],
                    tid,
                    do_fence=False,
                    slot_stride_bytes=128,
                )
        elif smem_flag[6] == Int32(0):
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                0,
                smem_flag[8] + Int32(1),
                tid,
                smem_flag[15],
                do_fence=False,
                slot_stride_bytes=128,
            )

        # =====================================================================
        # PHASE 1: WO-B (SM120 MXFP8 QMMA) || Inline Tile Attn-AR + Post-Attn mHC + Fused Pre-FFN Norm+MXFP8!
        #          (ZERO Barrier 1, ZERO y_pre_norm HBM roundtrip for M <= 64!)
        # =====================================================================
        grid_ctas = smem_flag[15]
        inline_p1_recv = smem_flag[11] != Int32(0)
        shard_p1 = load_arg_i64(args_ptr, TMX_PRE_SHARD_PACKS)
        region_b_p1 = load_arg_i64(args_ptr, TMX_PRE_REGION_PACKS) * Int64(16)
        ag_off_p1 = load_arg_i64(args_ptr, TMX_PRE_AG_OFF_PACKS)
        slot_table, bank_off = tile_ar_slot_and_bank_offset(
            load_arg_ptr(args_ptr, TMX_PRE_PEER_PTRS, Int64, 8),
            smem_flag[9].to(Uint32),
            load_arg_i64(args_ptr, TMX_PRE_BANK_STRIDE_PACKS),
            slot_mode,
            self.num_banks,
        )
        attn_pre_t = _flat(_sptr(scratch_ptr, Float32, layout.attn_pre_off), 24)
        attn_post_t = _flat(_sptr(scratch_ptr, Float32, layout.attn_post_off), 24)
        attn_comb_t = _flat(_sptr(scratch_ptr, Float32, layout.attn_comb_off), 24)
        token_scale_t = _flat(
            load_arg_ptr(args_ptr, TMX_PRE_TOKEN_SCALE, Float32, 4), 20
        )
        wob_direct_push = self.is_small_m and (self.transport == "oneshot")
        overlap_ar = (
            (grid_ctas >= Int32(wo_b_blocks + self.num_tiles))
            if const_expr(self.is_small_m)
            else (grid_ctas >= Int32(wo_b_blocks))
        )
        if overlap_ar:
            do_recv_p1 = cutlass.Boolean(False)
            tile_t_p1 = Int32(0)
            sub_r_p1 = Int32(0)
            if smem_flag[12] == Int32(0):
                k_recv_p1_l = smem_flag[14]
                if const_expr(self.is_small_m):
                    if cta < Int32(wo_b_blocks):
                        wo_grp_s_base = (
                            (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.sync_sense_pre_off + 8 * 128)
                            )
                            if (smem_flag[6] == Int32(2))
                            else Int64(0)
                        )
                        if const_expr(self.use_smallm_smem_wo_b):
                            wo_b_smallm_mxfp8_cta(
                                _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                                load_arg_ptr(args_ptr, TMX_PRE_WO_B_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_PRE_WO_B_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.wo_local_off),
                                slot_table,
                                region_b_p1,
                                shard_p1,
                                bank_off,
                                smem_base,
                                cta,
                                tid,
                                rows,
                                active_wo_groups,
                                hidden_size=self.hidden_size,
                                local_groups=self.local_groups,
                                rank_dim=self.rank_dim,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.transport,
                                push_pcie=wob_direct_push,
                                max_tokens=self.max_tokens,
                                wait_grp_sense_base=wo_grp_s_base,
                                expected_grp_sense=(smem_flag[8] + Int32(1)),
                                use_mxfp8_mma=self.use_mxfp8_wo_b,
                            )
                        else:
                            wo_b_tile_cta(
                                _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                                load_arg_ptr(args_ptr, TMX_PRE_WO_B_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_PRE_WO_B_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.wo_local_off),
                                slot_table,
                                region_b_p1,
                                shard_p1,
                                bank_off,
                                smem_partials,
                                cta,
                                tid,
                                rows,
                                active_wo_groups,
                                hidden_size=self.hidden_size,
                                local_groups=self.local_groups,
                                rank_dim=self.rank_dim,
                                num_warps=self.num_warps,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.transport,
                                mt_group=2,
                                push_pcie=wob_direct_push,
                                wait_grp_sense_base=wo_grp_s_base,
                                expected_grp_sense=(smem_flag[8] + Int32(1)),
                            )
                        if tid < Int32(16):
                            fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        t_id = cta >> Int32(4)
                        s_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.wo_tile_ready_off)
                            + Int64((Int32(self.num_tiles) + t_id) * Int32(128))
                        )
                        if tid == Int32(0):
                            r_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.wo_tile_ready_off)
                                + Int64(t_id) * Int64(128)
                            )
                            prev_w = _atomic_add_acq_rel_gpu_i32(r_addr, Int32(1))
                            if prev_w == Int32(wo_b_per_tile - 1):
                                _st_relaxed_gpu_i32(r_addr, Int32(0))
                                if inline_p1_recv:
                                    smem_flag[0] = Int32(1)
                                else:
                                    st_global_release_i32(
                                        s_addr, smem_flag[8] + Int32(1)
                                    )
                                    smem_flag[0] = Int32(0)
                            else:
                                smem_flag[0] = Int32(0)
                        cute.arch.sync_threads()
                        if inline_p1_recv and smem_flag[0] != Int32(0):
                            do_recv_p1 = cutlass.Boolean(True)
                            tile_t_p1 = t_id
                            sub_r_p1 = Int32(0)
                    elif (not inline_p1_recv) and (
                        cta < Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                    ):
                        rel_r = cta - Int32(wo_b_blocks)
                        tile_t_p1 = rel_r % Int32(self.num_tiles)
                        sub_r_p1 = rel_r // Int32(self.num_tiles)
                        s_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.wo_tile_ready_off)
                            + Int64((Int32(self.num_tiles) + tile_t_p1) * Int32(128))
                        )
                        if tid == Int32(0):
                            _spin_wait_eq_i32(s_addr, smem_flag[8] + Int32(1))
                        cute.arch.sync_threads()
                        do_recv_p1 = cutlass.Boolean(True)
                else:
                    # MidM 320-CTA WO-B (native MXFP8 QMMA) + overlapped or immediate Attn-AR!
                    cta_p1_lim = (
                        smem_flag[4] if (smem_flag[13] != Int32(0)) else grid_ctas
                    )
                    midm_ext_p1_recv = (
                        Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                        <= cta_p1_lim
                    )
                    if cta < Int32(wo_b_blocks):
                        m_tiles_wob = (rows + Int32(7)) >> Int32(3)
                        wo_grp_s_base = (
                            (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.sync_sense_pre_off + 8 * 128)
                            )
                            if (smem_flag[6] == Int32(2))
                            else Int64(0)
                        )
                        wo_b_midm_smem_cta(
                            _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                            load_arg_ptr(args_ptr, TMX_PRE_WO_B_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_PRE_WO_B_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.wo_local_off),
                            slot_table,
                            region_b_p1,
                            shard_p1,
                            bank_off,
                            smem_base,
                            cta,
                            tid,
                            rows,
                            active_wo_groups,
                            hidden_size=self.hidden_size,
                            local_groups=self.local_groups,
                            rank_dim=self.rank_dim,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            push_pcie=wob_direct_push,
                            max_tokens=self.max_tokens,
                            wait_grp_sense_base=wo_grp_s_base,
                            expected_grp_sense=(smem_flag[8] + Int32(1)),
                            use_mxfp8_mma=self.use_mxfp8_wo_b,
                        )
                        if warp < m_tiles_wob and (
                            (lane >> Int32(2)) & Int32(5)
                        ) == Int32(0):
                            fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        t_id = cta >> Int32(4)
                        if tid == Int32(0):
                            r_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.wo_tile_ready_off)
                                + Int64(t_id) * Int64(128)
                            )
                            s_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.wo_tile_ready_off)
                                + Int64((Int32(self.num_tiles) + t_id) * Int32(128))
                            )
                            prev_w = _atomic_add_acq_rel_gpu_i32(r_addr, Int32(1))
                            if prev_w == Int32(wo_b_per_tile - 1):
                                _st_relaxed_gpu_i32(r_addr, Int32(0))
                                st_global_release_i32(s_addr, smem_flag[8] + Int32(1))
                        cute.arch.sync_threads()
                        if (not midm_ext_p1_recv) and (
                            cta < Int32(self.num_tiles) * k_recv_p1_l
                        ):
                            tile_t_p1 = cta // k_recv_p1_l
                            sub_r_p1 = cta % k_recv_p1_l
                            s_addr = (
                                Int64(scratch_ptr.toint())
                                + Int64(layout.wo_tile_ready_off)
                                + Int64(
                                    (Int32(self.num_tiles) + tile_t_p1) * Int32(128)
                                )
                            )
                            if tid == Int32(0):
                                _spin_wait_eq_i32(s_addr, smem_flag[8] + Int32(1))
                            cute.arch.sync_threads()
                            do_recv_p1 = cutlass.Boolean(True)
                    elif midm_ext_p1_recv and (
                        cta < Int32(wo_b_blocks) + Int32(self.num_tiles) * k_recv_p1_l
                    ):
                        rel_r = cta - Int32(wo_b_blocks)
                        tile_t_p1 = rel_r % Int32(self.num_tiles)
                        sub_r_p1 = rel_r // Int32(self.num_tiles)
                        s_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.wo_tile_ready_off)
                            + Int64((Int32(self.num_tiles) + tile_t_p1) * Int32(128))
                        )
                        if tid == Int32(0):
                            _spin_wait_eq_i32(s_addr, smem_flag[8] + Int32(1))
                        cute.arch.sync_threads()
                        do_recv_p1 = cutlass.Boolean(True)

            if do_recv_p1:
                k_recv_p1_r = smem_flag[14]
                recv_total_p1_r = Int32(self.num_tiles) * k_recv_p1_r
                row_packs = Int64(self.hidden_size // 8)
                wo_loc_base = Int64(scratch_ptr.toint()) + Int64(layout.wo_local_off)
                r_stride = k_recv_p1_r * Int32(self.num_warps)
                n_r_iters = (rows + r_stride - Int32(1)) // r_stride
                # Stage up to 2 passes in SMEM (4 KiB SmallM / 8 KiB MidM) -> ZERO y_pre_norm HBM!
                keep_p1_y_smem = n_r_iters <= Int32(2)
                smem_pass_bytes = self.threads * 16
                r_it = Int32(0)
                while r_it < n_r_iters:
                    r = r_it * r_stride + sub_r_p1 * Int32(self.num_warps) + warp
                    x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            tile_t_p1 * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            wo_loc_base + pidx * Int64(16)
                        )
                        if const_expr((not wob_direct_push) and self.world_size > 1):
                            if const_expr(self.transport == "oneshot"):
                                tile_ar_push_pack_oneshot(
                                    slot_table,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off,
                                    pidx,
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                    rank,
                                    self.world_size,
                                )
                            else:
                                tile_ar_push_pack_rs(
                                    slot_table,
                                    region_b_p1,
                                    shard_p1,
                                    bank_off,
                                    pidx,
                                    tile_t_p1,
                                    s0,
                                    s1,
                                    s2,
                                    s3,
                                    rank,
                                    self.world_size,
                                )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table,
                            region_b_p1,
                            shard_p1,
                            bank_off,
                            ag_off_p1,
                            r,
                            tile_t_p1,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            wire_mode=self.wire_mode,
                        )
                    if smem_flag[13] != Int32(0):
                        if r_it == Int32(0):
                            if tid == Int32(0):
                                _spin_wait_eq_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn0_arrive_off + 128),
                                    smem_flag[8] + Int32(1),
                                )
                            cute.arch.sync_threads()
                    if r < rows:
                        if keep_p1_y_smem:
                            p1_y0, p1_y1, p1_y2, p1_y3 = (
                                mhc_post_update_contract_tile_warp(
                                    load_arg_ptr(args_ptr, TMX_PRE_RESID_IN, BFloat16),
                                    _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                    attn_post_t,
                                    attn_comb_t,
                                    attn_pre_t,
                                    token_scale_t,
                                    r,
                                    tile_t_p1,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                                    write_stream_mean=False,
                                    has_token_scale=self.has_token_scale,
                                    store_y_pre=False,
                                )
                            )
                            st_shared_v4_u32(
                                smem_base
                                + r_it * Int32(smem_pass_bytes)
                                + (tid << Int32(4)),
                                p1_y0,
                                p1_y1,
                                p1_y2,
                                p1_y3,
                            )
                        else:
                            mhc_post_update_contract_tile_warp(
                                load_arg_ptr(args_ptr, TMX_PRE_RESID_IN, BFloat16),
                                _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                                _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                attn_post_t,
                                attn_comb_t,
                                attn_pre_t,
                                token_scale_t,
                                r,
                                tile_t_p1,
                                lane,
                                x0,
                                x1,
                                x2,
                                x3,
                                hidden_size=self.hidden_size,
                                num_tiles=self.num_tiles,
                                epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                                write_stream_mean=False,
                                has_token_scale=self.has_token_scale,
                                store_y_pre=True,
                            )
                    r_it += Int32(1)
                if (sub_r_p1 * Int32(self.num_warps) + warp) < rows and lane == Int32(
                    0
                ):
                    fence_acq_rel_gpu()
                cute.arch.sync_threads()
                if tid == Int32(0):
                    sq_cnt_addr = Int64(scratch_ptr.toint()) + Int64(
                        layout.wo_tile_ready_off + 2 * self.num_tiles * 128
                    )
                    sq_sense_addr = sq_cnt_addr + Int64(128)
                    prev_sq = _atomic_add_acq_rel_gpu_i32(sq_cnt_addr, Int32(1))
                    if prev_sq == recv_total_p1_r - Int32(1):
                        _st_relaxed_gpu_i32(sq_cnt_addr, Int32(0))
                        st_global_release_i32(sq_sense_addr, smem_flag[8] + Int32(1))
                    else:
                        _spin_wait_eq_i32(sq_sense_addr, smem_flag[8] + Int32(1))
                cute.arch.sync_threads()
                if keep_p1_y_smem:
                    r_it_n = Int32(0)
                    while r_it_n < n_r_iters:
                        r_reg = (
                            r_it_n * r_stride + sub_r_p1 * Int32(self.num_warps) + warp
                        )
                        if r_reg < rows:
                            p1_ry0, p1_ry1, p1_ry2, p1_ry3 = ld_shared_v4_u32(
                                smem_base
                                + r_it_n * Int32(smem_pass_bytes)
                                + (tid << Int32(4))
                            )
                            rmsnorm_mxfp8_tile_warp(
                                _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                load_arg_ptr(args_ptr, TMX_PRE_FFN_NORM_W, norm_dt),
                                _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                                _flat(
                                    _sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(
                                    _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32
                                ),
                                _flat(
                                    _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32
                                ),
                                r_reg,
                                tile_t_p1,
                                lane,
                                hidden_size=self.hidden_size,
                                num_tiles=self.num_tiles,
                                norm_eps=self.norm_eps,
                                norm_is_bf16=self.norm_is_bf16,
                                emit_mxfp8=self.has_shared_expert,
                                emit_scale_rows=self.has_shared_expert,
                                emit_scale_mma=False,
                                use_reg_y=True,
                                reg_y0=p1_ry0,
                                reg_y1=p1_ry1,
                                reg_y2=p1_ry2,
                                reg_y3=p1_ry3,
                            )
                        r_it_n += Int32(1)
                else:
                    r_n = sub_r_p1 * Int32(self.num_warps) + warp
                    while r_n < rows:
                        rmsnorm_mxfp8_tile_warp(
                            _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, TMX_PRE_FFN_NORM_W, norm_dt),
                            _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                            _flat(_sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                            _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                            _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                            r_n,
                            tile_t_p1,
                            lane,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            norm_eps=self.norm_eps,
                            norm_is_bf16=self.norm_is_bf16,
                            emit_mxfp8=self.has_shared_expert,
                            emit_scale_rows=self.has_shared_expert,
                            emit_scale_mma=False,
                        )
                        r_n += r_stride
                if (sub_r_p1 * Int32(self.num_warps) + warp) < rows:
                    fence_acq_rel_gpu()

            _producer_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                2,
                smem_flag[8] + Int32(1),
                do_recv_p1,
                Int32(self.num_tiles) * smem_flag[14],
                tid,
                do_fence=False,
                slot_stride_bytes=128,
            )
        else:
            # Non-overlapping Green-Context fallback (still 100% deadlock-free).
            nb = cta
            while nb < Int32(wo_b_blocks):
                if const_expr(self.is_small_m and self.use_smallm_smem_wo_b):
                    wo_b_smallm_mxfp8_cta(
                        _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_B_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_B_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.wo_local_off),
                        slot_table,
                        region_b_p1,
                        shard_p1,
                        bank_off,
                        smem_base,
                        nb,
                        tid,
                        rows,
                        active_wo_groups,
                        hidden_size=self.hidden_size,
                        local_groups=self.local_groups,
                        rank_dim=self.rank_dim,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        push_pcie=True,
                        max_tokens=self.max_tokens,
                        use_mxfp8_mma=self.use_mxfp8_wo_b,
                    )
                elif const_expr(not self.is_small_m):
                    wo_b_midm_smem_cta(
                        _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_B_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_B_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.wo_local_off),
                        slot_table,
                        region_b_p1,
                        shard_p1,
                        bank_off,
                        smem_base,
                        nb,
                        tid,
                        rows,
                        active_wo_groups,
                        hidden_size=self.hidden_size,
                        local_groups=self.local_groups,
                        rank_dim=self.rank_dim,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        push_pcie=True,
                        max_tokens=self.max_tokens,
                        use_mxfp8_mma=self.use_mxfp8_wo_b,
                    )
                else:
                    wo_b_tile_cta(
                        _sptr(scratch_ptr, BFloat16, layout.wo_tmp_off),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_B_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_PRE_WO_B_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.wo_local_off),
                        slot_table,
                        region_b_p1,
                        shard_p1,
                        bank_off,
                        smem_partials,
                        nb,
                        tid,
                        rows,
                        active_wo_groups,
                        hidden_size=self.hidden_size,
                        local_groups=self.local_groups,
                        rank_dim=self.rank_dim,
                        num_warps=self.num_warps,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        mt_group=2,
                        push_pcie=True,
                    )
                nb += grid_ctas
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                5,
                smem_flag[8] + Int32(1),
                tid,
                grid_ctas,
                slot_stride_bytes=128,
            )
            row_packs = Int64(self.hidden_size // 8)
            wo_loc_base = Int64(scratch_ptr.toint()) + Int64(layout.wo_local_off)
            tile_t = cta
            while tile_t < Int32(self.num_tiles):
                r = warp
                while r < rows:
                    pidx = Int64(r) * row_packs + Int64(
                        tile_t * Int32(TILE_PACKS) + lane
                    )
                    s0, s1, s2, s3 = ld_global_v4_u32(wo_loc_base + pidx * Int64(16))
                    x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                        slot_table,
                        region_b_p1,
                        shard_p1,
                        bank_off,
                        ag_off_p1,
                        r,
                        tile_t,
                        lane,
                        s0,
                        s1,
                        s2,
                        s3,
                        num_tiles=self.num_tiles,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        wire_mode=self.wire_mode,
                    )
                    mhc_post_update_contract_tile_warp(
                        load_arg_ptr(args_ptr, TMX_PRE_RESID_IN, BFloat16),
                        _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                        _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                        _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                        _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                        attn_post_t,
                        attn_comb_t,
                        attn_pre_t,
                        token_scale_t,
                        r,
                        tile_t,
                        lane,
                        x0,
                        x1,
                        x2,
                        x3,
                        hidden_size=self.hidden_size,
                        num_tiles=self.num_tiles,
                        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                        write_stream_mean=False,
                        has_token_scale=self.has_token_scale,
                    )
                    r += Int32(self.num_warps)
                tile_t += grid_ctas
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                1,
                smem_flag[8] + Int32(1),
                tid,
                grid_ctas,
                slot_stride_bytes=128,
            )
            total_norm = rows * Int32(self.num_tiles)
            ni = cta * Int32(self.num_warps) + warp
            nstep = grid_ctas * Int32(self.num_warps)
            while ni < total_norm:
                rmsnorm_mxfp8_tile_warp(
                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                    _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                    load_arg_ptr(args_ptr, TMX_PRE_FFN_NORM_W, norm_dt),
                    _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                    _flat(_sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                    _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                    _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                    ni // Int32(self.num_tiles),
                    ni % Int32(self.num_tiles),
                    lane,
                    hidden_size=self.hidden_size,
                    num_tiles=self.num_tiles,
                    norm_eps=self.norm_eps,
                    norm_is_bf16=self.norm_is_bf16,
                    emit_mxfp8=self.has_shared_expert,
                    emit_scale_rows=self.has_shared_expert,
                    emit_scale_mma=False,
                )
                ni += nstep
            _persistent_grid_barrier(
                _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                2,
                smem_flag[8] + Int32(1),
                tid,
                grid_ctas,
                slot_stride_bytes=128,
            )

        # =====================================================================
        # PHASE 2 (3-Way Overlapped!):
        #   SmallM: Fast v8 Router+TopK (rows <= 8) / TC Router (rows > 8)
        #   MidM:   8-warp SMEM Router + Parallel 8-warp TopK
        #   || Native SM120 MXFP8 QMMA N32 Split-K Shared FC1 + SwiGLU (-> MXFP8 shared_inter!)
        #   || Parallel 8-thread/K32-block TrellisMX P8 Input Boundary!
        # =====================================================================
        grid_ctas = smem_flag[15]
        r_n_blocks = (self.experts + 15) // 16
        router_ctas = r_n_blocks * self.router_split_k
        sh_n_blocks = (
            (self.shared_inter // self.sh_n_step) if self.has_shared_expert else 0
        )
        total_h512_tasks = rows * Int32(self.num_h512)
        can_fast_router = (
            self.is_small_m and (self.hidden_size % 1024 == 0) and (self.experts >= 32)
        )
        can_fast_router_sk2 = can_fast_router and (self.experts <= 192)
        use_fast_router_sk2 = (
            (rows == Int32(1))
            and (grid_ctas >= Int32(2 * self.experts + sh_n_blocks + self.num_h512))
            if const_expr(can_fast_router_sk2)
            else cutlass.Boolean(False)
        )
        use_fast_router_sk1 = (
            (not use_fast_router_sk2)
            and (rows <= Int32(8))
            and (grid_ctas >= Int32(self.experts + sh_n_blocks + self.num_h512))
            if const_expr(can_fast_router)
            else cutlass.Boolean(False)
        )
        use_fast_router = use_fast_router_sk2 or use_fast_router_sk1
        eff_r_ctas = (
            Int32(2 * self.experts)
            if use_fast_router_sk2
            else (Int32(self.experts) if use_fast_router_sk1 else Int32(router_ctas))
        )
        # Balance ShFC1 split-K vs H512 workers: keep >= min(total_h512, 72) CTAs for H512 in SmallM,
        # and >= min(total_h512, 128) CTAs for H512 in MidM!
        h512_reserve = cutlass.min(
            total_h512_tasks,
            Int32(72 if const_expr(self.is_small_m) else 128),
        )
        eff_sh_sk = Int32(1)
        if const_expr(self.has_shared_expert):
            rem_sh = grid_ctas - eff_r_ctas - h512_reserve
            if rem_sh >= Int32(sh_n_blocks):
                eff_sh_sk = cutlass.min(
                    Int32(min(self.sh_fc1_split_k, self.hidden_size // 128)),
                    rem_sh // Int32(sh_n_blocks),
                )
        eff_sh_ctas = (
            (Int32(sh_n_blocks) * eff_sh_sk)
            if const_expr(self.has_shared_expert)
            else Int32(0)
        )

        corr_bias_p = load_arg_ptr(args_ptr, TMX_PRE_CORR_BIAS, bias_dt)
        img_bias_p = load_arg_ptr(args_ptr, TMX_PRE_IMG_BIAS, bias_dt)
        img_mask_t = _flat(load_arg_ptr(args_ptr, TMX_PRE_IMG_MASK, Uint8, 1), 20)
        num_valid_t = _flat(load_arg_ptr(args_ptr, TMX_PRE_NUM_VALID, Int32, 4), 8)
        dummy_meta = _flat(_sptr(scratch_ptr, Int32, layout.wo_tile_ready_off), 16)
        gate_up_suh_t = _flat(load_arg_ptr(args_ptr, TMX_PRE_GATE_UP_SUH, Float16), 20)
        p8_packed_a_p = load_arg_ptr(args_ptr, TMX_PRE_P8_PACKED_A, Uint8)
        p8_scale_flat_t = _flat(
            load_arg_ptr(args_ptr, TMX_PRE_P8_SCALE_FLAT, Uint8), 32
        )

        if use_fast_router or (
            grid_ctas >= Int32(router_ctas) + eff_sh_ctas + Int32(self.num_h512)
        ):
            if cta < eff_r_ctas:
                if const_expr(can_fast_router_sk2):
                    if use_fast_router_sk2:
                        router_fast_gemv_topk_cta(
                            _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, TMX_PRE_ROUTER_W, BFloat16),
                            _sptr(scratch_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(scratch_ptr, Float32, layout.router_logits_off),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.topk_logits_off), 24
                            ),
                            _flat(_sptr(scratch_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=2,
                            experts_per_cta=1,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                        )
                if const_expr(can_fast_router):
                    if use_fast_router_sk1:
                        router_fast_gemv_topk_cta(
                            _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, TMX_PRE_ROUTER_W, BFloat16),
                            _sptr(scratch_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(scratch_ptr, Float32, layout.router_logits_off),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.topk_logits_off), 24
                            ),
                            _flat(_sptr(scratch_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            smem_base,
                            smem_flag,
                            cta,
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            k_splits=1,
                            experts_per_cta=1,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            max_fast_rows=8,
                        )
                if not use_fast_router:
                    if const_expr(self.is_small_m):
                        router_gemv_topk_cta(
                            _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, TMX_PRE_ROUTER_W, BFloat16),
                            _sptr(scratch_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(scratch_ptr, Float32, layout.router_logits_off),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.router_logits_off),
                                28,
                            ),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.topk_logits_off), 24
                            ),
                            _flat(_sptr(scratch_ptr, Int32, layout.topk_ids_off), 24),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.topk_weights_off), 24
                            ),
                            corr_bias_p,
                            _flat(corr_bias_p, 20),
                            img_bias_p,
                            _flat(img_bias_p, 20),
                            img_mask_t,
                            num_valid_t,
                            dummy_meta,
                            smem_partials,
                            smem_flag,
                            smem_base,
                            cta // Int32(self.router_split_k),
                            cta % Int32(self.router_split_k),
                            tid,
                            rows,
                            routed_scaling_factor,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            split_k=self.router_split_k,
                            num_warps=self.num_warps,
                            score_func=self.score_func,
                            renormalize=self.renormalize,
                            has_correction_bias=self.has_correction_bias,
                            has_image_bias=self.has_image_bias,
                            has_valid_tokens=self.has_valid_tokens,
                            bias_is_bf16=self.bias_is_bf16,
                            run_lpt_sort=False,
                            max_pairs=self.max_tokens * self.top_k,
                            max_group_rows=8,
                            mt_group=2,
                        )
                    else:
                        # MidM: 8-warp SMEM Router GEMV + parallel 8-warp Top-K!
                        router_midm_smem_cta(
                            _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                            load_arg_ptr(args_ptr, TMX_PRE_ROUTER_W, BFloat16),
                            _sptr(scratch_ptr, Float32, layout.router_partials_off),
                            _sptr(scratch_ptr, Int32, layout.router_counter_off),
                            _sptr(scratch_ptr, Float32, layout.router_logits_off),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.router_logits_off),
                                28,
                            ),
                            smem_base,
                            smem_flag,
                            cta // Int32(self.router_split_k),
                            cta % Int32(self.router_split_k),
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            split_k=self.router_split_k,
                            signal_done=True,
                            expected_sense=(smem_flag[8] + Int32(1)),
                        )
                        n_tk_ctas = cutlass.min(
                            Int32(router_ctas),
                            (rows + Int32(self.num_warps - 1)) // Int32(self.num_warps),
                        )
                        if cta < n_tk_ctas:
                            r_done_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.router_counter_off + (r_n_blocks + 1) * 4
                            )
                            if tid == Int32(0):
                                _spin_wait_eq_i32(r_done_addr, smem_flag[8] + Int32(1))
                            cute.arch.sync_threads()
                            valid_rows_m = rows
                            if const_expr(self.has_valid_tokens):
                                valid_rows_m = Int32(num_valid_t[Int64(0)])
                            r_tk = cta * Int32(self.num_warps) + warp
                            r_tk_step = n_tk_ctas * Int32(self.num_warps)
                            while r_tk < rows:
                                router_topk_single_row_warp(
                                    _sptr(
                                        scratch_ptr, Float32, layout.router_logits_off
                                    ),
                                    _flat(
                                        _sptr(
                                            scratch_ptr, Float32, layout.topk_logits_off
                                        ),
                                        24,
                                    ),
                                    _flat(
                                        _sptr(scratch_ptr, Int32, layout.topk_ids_off),
                                        24,
                                    ),
                                    _flat(
                                        _sptr(
                                            scratch_ptr,
                                            Float32,
                                            layout.topk_weights_off,
                                        ),
                                        24,
                                    ),
                                    corr_bias_p,
                                    _flat(corr_bias_p, 20),
                                    img_bias_p,
                                    _flat(img_bias_p, 20),
                                    img_mask_t,
                                    r_tk,
                                    valid_rows_m,
                                    lane,
                                    routed_scaling_factor,
                                    experts=self.experts,
                                    top_k=self.top_k,
                                    score_func=self.score_func,
                                    renormalize=self.renormalize,
                                    has_correction_bias=self.has_correction_bias,
                                    has_image_bias=self.has_image_bias,
                                    has_valid_tokens=self.has_valid_tokens,
                                    bias_is_bf16=self.bias_is_bf16,
                                )
                                r_tk += r_tk_step
            elif const_expr(self.has_shared_expert) and cta < eff_r_ctas + eff_sh_ctas:
                sh_t = cta - eff_r_ctas
                if const_expr(self.is_small_m):
                    if const_expr(self.use_mxfp8_sh_down):
                        _shared_expert_fc1_mxfp8_n32_smallm_cta(
                            _sptr(scratch_ptr, Uint8, layout.y_ffn_fp8_off),
                            _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            smem_base,
                            sh_t // eff_sh_sk,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            max_tokens=self.max_tokens,
                            max_split_k=self.sh_fc1_split_k,
                            split_k=eff_sh_sk,
                            k_split=sh_t % eff_sh_sk,
                            splitk_scratch_ptr=_sptr(
                                scratch_ptr, Float32, layout.sh_fc1_splitk_off
                            ),
                            splitk_flags_ptr=_sptr(
                                scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                            ),
                            smem_flag=smem_flag,
                            has_swiglu_limit=self.has_swiglu_limit,
                            swiglu_limit=self.swiglu_limit,
                        )
                    else:
                        _shared_expert_fc1_mxfp8_smallm_cta(
                            _flat(_sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                            _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            smem_base,
                            sh_t // eff_sh_sk,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            max_split_k=self.sh_fc1_split_k,
                            split_k=eff_sh_sk,
                            k_split=sh_t % eff_sh_sk,
                            splitk_scratch_ptr=_sptr(
                                scratch_ptr, Float32, layout.sh_fc1_splitk_off
                            ),
                            splitk_flags_ptr=_sptr(
                                scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                            ),
                            smem_flag=smem_flag,
                            has_swiglu_limit=self.has_swiglu_limit,
                            swiglu_limit=self.swiglu_limit,
                        )
                else:
                    if const_expr(self.use_mxfp8_sh_down):
                        _shared_expert_fc1_mxfp8_n32_midm_cta(
                            _flat(_sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                            _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            smem_base,
                            sh_t // eff_sh_sk,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            max_tokens=self.max_tokens,
                            max_split_k=self.sh_fc1_split_k,
                            split_k=eff_sh_sk,
                            k_split=sh_t % eff_sh_sk,
                            splitk_scratch_ptr=_sptr(
                                scratch_ptr, Float32, layout.sh_fc1_splitk_off
                            ),
                            splitk_flags_ptr=_sptr(
                                scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                            ),
                            smem_flag=smem_flag,
                            has_swiglu_limit=self.has_swiglu_limit,
                            swiglu_limit=self.swiglu_limit,
                        )
                    else:
                        _shared_expert_fc1_mxfp8_smem_cta(
                            _flat(_sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32),
                            _flat(_sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            smem_base,
                            sh_t // eff_sh_sk,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            max_split_k=self.sh_fc1_split_k,
                            split_k=eff_sh_sk,
                            k_split=sh_t % eff_sh_sk,
                            splitk_scratch_ptr=_sptr(
                                scratch_ptr, Float32, layout.sh_fc1_splitk_off
                            ),
                            splitk_flags_ptr=_sptr(
                                scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                            ),
                            smem_flag=smem_flag,
                            has_swiglu_limit=self.has_swiglu_limit,
                            swiglu_limit=self.swiglu_limit,
                        )
            else:
                b_workers = grid_ctas - eff_r_ctas - eff_sh_ctas
                bi = cta - eff_r_ctas - eff_sh_ctas
                while bi < total_h512_tasks:
                    _trellismx_input_h512_chunk_cta(
                        _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                        gate_up_suh_t,
                        p8_packed_a_p,
                        p8_scale_flat_t,
                        smem_h512,
                        bi // Int32(self.num_h512),
                        bi % Int32(self.num_h512),
                        tid,
                        hidden_size=self.hidden_size,
                        p8_input_mode=self.p8_input_mode,
                        rp2_stride=self.rp2_stride,
                        threads=self.threads,
                    )
                    bi += b_workers
        else:
            # Green-context sequential fallback.
            if const_expr(self.is_small_m):
                ri = cta
                while ri < Int32(router_ctas):
                    router_gemv_topk_cta(
                        _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, TMX_PRE_ROUTER_W, BFloat16),
                        _sptr(scratch_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(scratch_ptr, Float32, layout.router_logits_off),
                        _flat(
                            _sptr(scratch_ptr, Float32, layout.router_logits_off), 28
                        ),
                        _flat(_sptr(scratch_ptr, Float32, layout.topk_logits_off), 24),
                        _flat(_sptr(scratch_ptr, Int32, layout.topk_ids_off), 24),
                        _flat(_sptr(scratch_ptr, Float32, layout.topk_weights_off), 24),
                        corr_bias_p,
                        _flat(corr_bias_p, 20),
                        img_bias_p,
                        _flat(img_bias_p, 20),
                        img_mask_t,
                        num_valid_t,
                        dummy_meta,
                        smem_partials,
                        smem_flag,
                        smem_base,
                        ri // Int32(self.router_split_k),
                        ri % Int32(self.router_split_k),
                        tid,
                        rows,
                        routed_scaling_factor,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        top_k=self.top_k,
                        split_k=self.router_split_k,
                        num_warps=self.num_warps,
                        score_func=self.score_func,
                        renormalize=self.renormalize,
                        has_correction_bias=self.has_correction_bias,
                        has_image_bias=self.has_image_bias,
                        has_valid_tokens=self.has_valid_tokens,
                        bias_is_bf16=self.bias_is_bf16,
                        run_lpt_sort=False,
                        max_pairs=self.max_tokens * self.top_k,
                        max_group_rows=8,
                        mt_group=2,
                    )
                    ri += grid_ctas
            else:
                ri = cta
                while ri < Int32(router_ctas):
                    router_midm_smem_cta(
                        _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                        load_arg_ptr(args_ptr, TMX_PRE_ROUTER_W, BFloat16),
                        _sptr(scratch_ptr, Float32, layout.router_partials_off),
                        _sptr(scratch_ptr, Int32, layout.router_counter_off),
                        _sptr(scratch_ptr, Float32, layout.router_logits_off),
                        _flat(
                            _sptr(scratch_ptr, Float32, layout.router_logits_off), 28
                        ),
                        smem_base,
                        smem_flag,
                        ri // Int32(self.router_split_k),
                        ri % Int32(self.router_split_k),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        split_k=self.router_split_k,
                        signal_done=False,
                        expected_sense=(smem_flag[8] + Int32(1)),
                    )
                    ri += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_pre_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_pre_off),
                    6,
                    smem_flag[8] + Int32(1),
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                valid_rows_m = rows
                if const_expr(self.has_valid_tokens):
                    valid_rows_m = Int32(num_valid_t[Int64(0)])
                r_tk = cta * Int32(self.num_warps) + warp
                r_tk_step = grid_ctas * Int32(self.num_warps)
                while r_tk < rows:
                    router_topk_single_row_warp(
                        _sptr(scratch_ptr, Float32, layout.router_logits_off),
                        _flat(_sptr(scratch_ptr, Float32, layout.topk_logits_off), 24),
                        _flat(_sptr(scratch_ptr, Int32, layout.topk_ids_off), 24),
                        _flat(_sptr(scratch_ptr, Float32, layout.topk_weights_off), 24),
                        corr_bias_p,
                        _flat(corr_bias_p, 20),
                        img_bias_p,
                        _flat(img_bias_p, 20),
                        img_mask_t,
                        r_tk,
                        valid_rows_m,
                        lane,
                        routed_scaling_factor,
                        experts=self.experts,
                        top_k=self.top_k,
                        score_func=self.score_func,
                        renormalize=self.renormalize,
                        has_correction_bias=self.has_correction_bias,
                        has_image_bias=self.has_image_bias,
                        has_valid_tokens=self.has_valid_tokens,
                        bias_is_bf16=self.bias_is_bf16,
                    )
                    r_tk += r_tk_step
            if const_expr(self.has_shared_expert):
                si = cta
                while si < Int32(sh_n_blocks):
                    if const_expr(self.is_small_m):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_smallm_cta(
                                _sptr(scratch_ptr, Uint8, layout.y_ffn_fp8_off),
                                _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                si,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=1,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    scratch_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smallm_cta(
                                _flat(
                                    _sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(
                                    _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32
                                ),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                si,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=1,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    scratch_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                    else:
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_fc1_mxfp8_n32_midm_cta(
                                _flat(
                                    _sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(
                                    _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32
                                ),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                si,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_tokens=self.max_tokens,
                                max_split_k=1,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    scratch_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                        else:
                            _shared_expert_fc1_mxfp8_smem_cta(
                                _flat(
                                    _sptr(scratch_ptr, Uint32, layout.y_ffn_fp8_off), 32
                                ),
                                _flat(
                                    _sptr(scratch_ptr, Uint8, layout.y_ffn_sf_off), 32
                                ),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_PRE_SH_GU_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                                smem_base,
                                si,
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                max_split_k=1,
                                split_k=Int32(1),
                                k_split=Int32(0),
                                splitk_scratch_ptr=_sptr(
                                    scratch_ptr, Float32, layout.sh_fc1_splitk_off
                                ),
                                splitk_flags_ptr=_sptr(
                                    scratch_ptr, Int32, layout.sh_fc1_splitk_flags_off
                                ),
                                smem_flag=smem_flag,
                                has_swiglu_limit=self.has_swiglu_limit,
                                swiglu_limit=self.swiglu_limit,
                            )
                    si += grid_ctas
            bi = cta
            while bi < total_h512_tasks:
                _trellismx_input_h512_chunk_cta(
                    _sptr(scratch_ptr, BFloat16, layout.y_ffn_norm_off),
                    gate_up_suh_t,
                    p8_packed_a_p,
                    p8_scale_flat_t,
                    smem_h512,
                    bi // Int32(self.num_h512),
                    bi % Int32(self.num_h512),
                    tid,
                    hidden_size=self.hidden_size,
                    p8_input_mode=self.p8_input_mode,
                    rp2_stride=self.rp2_stride,
                    threads=self.threads,
                )
                bi += grid_ctas

        if cta == Int32(0) and tid == Int32(0):
            _spin_wait_eq_i32(
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_pre_off) + Int64(256),
                smem_flag[8] + Int32(1),
            )
            st_global_release_i32(
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_pre_off),
                smem_flag[8] + Int32(1),
            )
            if const_expr(self.world_size > 1):
                # Phase 1 Attn-AR finished completely before Barrier 2 -> 100% of Lamport slots
                # are already consumed & cleared across all CTAs! Zero-atomic single-CTA advance!
                tile_ar_advance_epoch_direct(
                    load_arg_ptr(args_ptr, TMX_PRE_SIGNAL_PTRS, Int64, 8),
                    rank,
                    smem_flag[9].to(Uint32),
                    1,
                    slot_mode,
                )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class TrellisMXPostFfnKernel:
    """Stage 3 PDL kernel: P8CoupledTopKSum+outer_h512 + Shared Down (MXFP8 QMMA) || ffn.fn -> MLP-AR -> Epilogue."""

    def __init__(
        self,
        *,
        hidden_size: int = 5120,
        experts: int = 384,
        top_k: int = 6,
        local_groups: int = 2,
        rank_dim: int = 1024,
        shared_inter: int = 0,
        world_size: int = 4,
        rank: int = 0,
        max_tokens: int = 16,
        fp16_route_output: bool = False,
        transport: str | None = None,
        wire_mode: str = "bf16",
        epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
        run_ffn_fn: bool = True,
        write_stream_mean: bool = False,
        fn_is_bf16: bool = False,
        norm_is_bf16: bool = True,
        rms_eps: float = 1e-20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
        sinkhorn_iters: int = 20,
        emit_next_mxfp8: bool = True,
        device_slot_selection: bool = True,
        slot_bias: int = 0,
        num_banks: int = LAMPORT_NUM_BANKS,
        use_pdl: bool = True,
    ) -> None:
        if epilogue_mode not in VALID_EPILOGUE_MODES:
            raise ValueError(f"invalid epilogue_mode {epilogue_mode!r}")
        validate_decode_geometry(
            backend="trellismx_p8",
            hidden_size=hidden_size,
            experts=experts,
            top_k=top_k,
            local_groups=local_groups,
            rank_dim=rank_dim,
            shared_inter=shared_inter,
            world_size=world_size,
            rank=rank,
            max_tokens=max_tokens,
            check_wo=False,
        )
        if int(local_groups) <= 0:
            raise ValueError(f"local_groups must be >= 1, got {local_groups}")
        if int(rank_dim) < 128 or int(rank_dim) % 128 != 0:
            raise ValueError(
                f"rank_dim must be a positive multiple of 128, got {rank_dim}"
            )
        eff_transport, _, eff_wire_mode = resolve_and_validate_tile_ar_config(
            world_size=world_size,
            rank=rank,
            transport=transport,
            wire_mode=wire_mode,
        )
        self.hidden_size = int(hidden_size)
        self.num_tiles = self.hidden_size // TILE_COLS
        self.num_h512 = self.hidden_size // _H512_CHUNK
        self.experts = int(experts)
        self.top_k = int(top_k)
        self.local_groups = int(local_groups)
        self.rank_dim = int(rank_dim)
        self.shared_inter = int(shared_inter)
        self.has_shared_expert = self.shared_inter > 0
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.max_tokens = int(max_tokens)
        self.fp16_route_output = bool(fp16_route_output)
        self.transport = eff_transport
        self.wire_mode = eff_wire_mode
        self.epilogue_mode = int(epilogue_mode)
        self.run_ffn_fn = bool(run_ffn_fn)
        self.write_stream_mean = bool(write_stream_mean)
        self.fn_is_bf16 = bool(fn_is_bf16)
        self.norm_is_bf16 = bool(norm_is_bf16)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.emit_next_mxfp8 = bool(emit_next_mxfp8)
        self.device_slot_selection = bool(device_slot_selection)
        self.slot_bias = int(slot_bias) & 1 if self.device_slot_selection else 0
        if int(num_banks) < 1:
            raise ValueError(
                f"TrellisMXPostFfnKernel requires num_banks >= 1, got {num_banks}"
            )
        self.num_banks = int(num_banks)
        self.use_pdl = bool(use_pdl)

        # Dual-occupancy GB202 regime matching Stage 1!
        self.is_small_m = self.max_tokens <= GB202_SMALL_M_MAX_TOKENS
        self.target_ctas_per_sm = 3 if self.is_small_m else 2
        self.num_warps = 4 if self.is_small_m else 8
        self.threads = self.num_warps * 32
        self.max_rregcount = (
            GB202_SMALL_M_MAX_REGS if self.is_small_m else GB202_MID_M_MAX_REGS
        )
        self.use_mxfp8_sh_down = self.has_shared_expert
        self.fn_ctas = _fn_ctas_for_hidden(self.hidden_size)
        # Union SMEM (must strictly clear payload + 256 B smem_flag control tail):
        #   SmallM: max(_shared_expert_down_n64_mxfp8_cta 6,912 B,
        #               mhc_background_fn_sinkhorn_cta resid_smem 8,192 B) + 256 B ctrl <= 10,240 B -> 3 CTAs/SM.
        #   MidM:   max(_shared_expert_down_midm_smem_cta 21,504 B,
        #               mhc_background_fn_sinkhorn_cta bf16 ep_smem 25,088 B) + 256 B ctrl <= 25,600 B -> 2 CTAs/SM.
        self.smem_bytes = 10240 if self.is_small_m else 25600
        self.smem_words = self.smem_bytes // 4

    def scratch_layout(self) -> TrellisMXDecodeScratchLayout:
        return compute_trellismx_decode_scratch_layout(
            max_tokens=self.max_tokens,
            hidden_size=self.hidden_size,
            local_groups=self.local_groups,
            rank_dim=self.rank_dim,
            experts=self.experts,
            top_k=self.top_k,
            shared_inter=self.shared_inter,
        )

    @cute.jit
    def __call__(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        scratch_ptr: cute.Pointer,
        rows: Int32,
        rank: Int32,
        slot_mode: Int32,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _as0,
            _as1,
            _as2,
            _as3,
            scratch_ptr,
            rows,
            rank,
            slot_mode,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=self.target_ctas_per_sm,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        _ap0: cute.Pointer,
        _ap1: cute.Pointer,
        _ap2: cute.Pointer,
        _ap3: cute.Pointer,
        _ap4: cute.Pointer,
        _ap5: cute.Pointer,
        _ap6: cute.Pointer,
        _ap7: cute.Pointer,
        _ap8: cute.Pointer,
        _ap9: cute.Pointer,
        _ap10: cute.Pointer,
        _ap11: cute.Pointer,
        _ap12: cute.Pointer,
        _ap13: cute.Pointer,
        _ap14: cute.Pointer,
        _ap15: cute.Pointer,
        _ap16: cute.Pointer,
        _ap17: cute.Pointer,
        _ap18: cute.Pointer,
        _ap19: cute.Pointer,
        _as0: Int64,
        _as1: Int64,
        _as2: Int64,
        _as3: Int64,
        scratch_ptr: cute.Pointer,
        rows: Int32,
        rank: Int32,
        slot_mode: Int32,
    ) -> None:
        args_ptr = (
            _ap0,
            _ap1,
            _ap2,
            _ap3,
            _ap4,
            _ap5,
            _ap6,
            _ap7,
            _ap8,
            _ap9,
            _ap10,
            _ap11,
            _ap12,
            _ap13,
            _ap14,
            _ap15,
            _ap16,
            _ap17,
            _ap18,
            _ap19,
            _as0,
            _as1,
            _as2,
            _as3,
        )
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class UnionStorage:
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.smem_words], 256]

        storage = smem.allocate(UnionStorage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        smem_partials = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((2 * self.num_warps * 128,)),
        )
        smem_h512 = cute.make_tensor(
            cute.make_ptr(Float32, smem_base, cute.AddressSpace.smem, assumed_align=16),
            cute.make_layout((_H512_CHUNK,)),
        )
        smem_flag = cute.make_tensor(
            cute.make_ptr(
                Int32,
                smem_base + Int32(self.smem_bytes - 256),
                cute.AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((16,)),
        )

        layout = self.scratch_layout()

        fn_dt = BFloat16 if const_expr(self.fn_is_bf16) else Float32
        norm_dt = BFloat16 if const_expr(self.norm_is_bf16) else Float32
        route_dt = Float16 if const_expr(self.fp16_route_output) else Float32

        base_epoch_init = ld_global_acquire_i32(
            Int64(scratch_ptr.toint()) + Int64(layout.epoch_post_off)
        )
        if tid == Int32(0):
            smem_flag[8] = base_epoch_init
            smem_flag[15] = Int32(gdim)
        cute.arch.sync_threads()

        gen_init = Uint32(0)
        if const_expr(self.world_size > 1):
            gen_init = tile_ar_read_epoch_only(
                load_arg_ptr(args_ptr, TMX_POST_SIGNAL_PTRS, Int64, 8),
                rank,
                slot_mode,
            )
        if tid == Int32(0):
            smem_flag[9] = gen_init.to(Int32)
        cute.arch.sync_threads()
        if tid == Int32(0):
            ent_cnt_post = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_post_off) + Int64(128)
            )
            ent_sense_post = (
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_post_off) + Int64(256)
            )
            prev_ent_post = _atomic_add_acq_rel_gpu_i32(ent_cnt_post, Int32(1))
            if prev_ent_post == Int32(gdim) - Int32(1):
                _st_relaxed_gpu_i32(ent_cnt_post, Int32(0))
                st_global_release_i32(ent_sense_post, smem_flag[8] + Int32(1))

        grid_ctas = smem_flag[15]
        shard_p = load_arg_i64(args_ptr, TMX_POST_SHARD_PACKS)
        region_bytes = load_arg_i64(args_ptr, TMX_POST_REGION_PACKS) * Int64(16)
        ag_off_p = load_arg_i64(args_ptr, TMX_POST_AG_OFF_PACKS)
        slot_table, bank_off = tile_ar_slot_and_bank_offset(
            load_arg_ptr(args_ptr, TMX_POST_PEER_PTRS, Int64, 8),
            smem_flag[9].to(Uint32),
            load_arg_i64(args_ptr, TMX_POST_BANK_STRIDE_PACKS),
            slot_mode,
            self.num_banks,
        )
        ffn_post_t = _flat(
            _sptr(scratch_ptr, Float32, layout.ffn_post_off)
            if const_expr(self.run_ffn_fn)
            else load_arg_ptr(args_ptr, TMX_POST_FFN_POST_IN, Float32, 4),
            24,
        )
        ffn_comb_t = _flat(
            _sptr(scratch_ptr, Float32, layout.ffn_comb_off)
            if const_expr(self.run_ffn_fn)
            else load_arg_ptr(args_ptr, TMX_POST_FFN_COMB_IN, Float32, 4),
            24,
        )
        ffn_pre_out_t = _flat(
            load_arg_ptr(args_ptr, TMX_POST_NEXT_PRE_MIX, Float32, 4), 24
        )
        topk_ids_t = _flat(_sptr(scratch_ptr, Int32, layout.topk_ids_off), 24)
        topk_weights_t = _flat(_sptr(scratch_ptr, Float32, layout.topk_weights_off), 24)
        dummy_ts = _flat(_sptr(scratch_ptr, Float32, layout.tile_sq_off), 16)
        emit_mxfp8_out = (
            self.emit_next_mxfp8 and self.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
        )
        replay_tag = smem_flag[8] + Int32(1)
        fn1_ctas_eff = self.fn_ctas if self.run_ffn_fn else 0
        fn1_prods = (
            cutlass.min(rows, Int32(self.fn_ctas)) if rows > Int32(1) else Int32(1)
        )

        if const_expr(self.is_small_m):
            # =====================================================================
            # SMALLM ZERO-GRID-BARRIER FAST PATH (rows <= 16, grid_ctas >= 320 + 40 + rows*10 <= 520 <= 564!):
            #   - 320 CTAs N16 Native MXFP8 QMMA ShDown -> per-H512-chunk atomic signal (32 arrivals/chunk)
            #   - 40  CTAs ffn.fn + Sinkhorn -> fn1_sense (waited ONLY AFTER MLP-AR!)
            #   - rows*10 CTAs H512 -> inline MLP-AR (register packs, 0 mlp_local roundtrip!)
            #                       -> mHC (register y_pre, 0 y_pre_norm roundtrip!) -> EndNorm!
            #   LITERALLY ZERO FULL-GRID BARRIERS FOR ALL M = 1..16 (C=1 width=8 AND C=2 width=8)!
            # =====================================================================
            sh_down_n16_tasks = (self.num_tiles * 16) if self.has_shared_expert else 0
            sh_down_n32_tasks = (self.num_tiles * 8) if self.has_shared_expert else 0
            h512_base = sh_down_n16_tasks + fn1_ctas_eff
            use_zero_bar = (rows <= Int32(16)) and (
                grid_ctas >= Int32(h512_base) + rows * Int32(self.num_h512)
            )
            if use_zero_bar:
                if const_expr(self.has_shared_expert) and cta < Int32(
                    sh_down_n16_tasks
                ):
                    if const_expr(self.use_mxfp8_sh_down):
                        _shared_expert_down_n64_mxfp8_cta(
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                            smem_base,
                            cta >> Int32(4),
                            cta & Int32(15),
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            num_warps=self.num_warps,
                            max_tokens=self.max_tokens,
                            n_sub_blocks=Int32(1),
                            do_fence=True,
                        )
                    else:
                        _shared_expert_down_n64_cta(
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                            smem_partials,
                            cta >> Int32(4),
                            cta & Int32(15),
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            num_warps=self.num_warps,
                            n_sub_blocks=1,
                            mt_group=2,
                            do_fence=True,
                        )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        u_chunk = cta >> Int32(
                            5
                        )  # 2 tiles x 16 N16 sub-blocks = 32 CTAs/H512 chunk
                        c_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.sh_h512_cnt_off)
                            + Int64(u_chunk) * Int64(128)
                        )
                        prev_u = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                        if prev_u == Int32(31):
                            _st_relaxed_gpu_i32(c_addr, Int32(0))
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.sh_h512_sense_off)
                                + Int64(u_chunk) * Int64(128),
                                replay_tag,
                            )
                elif (
                    const_expr(self.run_ffn_fn)
                    and cta >= Int32(sh_down_n16_tasks)
                    and cta < Int32(h512_base)
                ):
                    mhc_background_fn_sinkhorn_cta(
                        _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                        load_arg_ptr(args_ptr, TMX_POST_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, TMX_POST_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, TMX_POST_FFN_BIAS, Float32, 4), 16
                        ),
                        _flat(_sptr(scratch_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(scratch_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        ffn_pre_out_t,
                        ffn_post_t,
                        ffn_comb_t,
                        smem_partials,
                        smem_flag,
                        cta - Int32(sh_down_n16_tasks),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=replay_tag,
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn1_arrive_off + 128),
                                    replay_tag,
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn1_arrive_off + 256),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn1_arrive_off + 256),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn1_arrive_off + 128),
                                        replay_tag,
                                    )
                elif cta >= Int32(h512_base) and cta < Int32(h512_base) + rows * Int32(
                    self.num_h512
                ):
                    hi = cta - Int32(h512_base)
                    r_h = hi // Int32(self.num_h512)
                    cidx = hi % Int32(self.num_h512)
                    p0, p1, p2, p3 = _trellismx_output_h512_reduce_and_push_cta(
                        load_arg_ptr(args_ptr, TMX_POST_ROUTE_OUTPUT, route_dt),
                        load_arg_ptr(args_ptr, TMX_POST_DOWN_SVH, Float16),
                        _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                        topk_ids_t,
                        topk_weights_t,
                        _sptr(scratch_ptr, BFloat16, layout.mlp_local_off),
                        slot_table,
                        region_bytes,
                        shard_p,
                        bank_off,
                        smem_h512,
                        r_h,
                        cidx,
                        tid,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        top_k=self.top_k,
                        fp16_route_output=self.fp16_route_output,
                        has_shared_expert=self.has_shared_expert,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        threads=self.threads,
                        store_mlp_local=False,
                        wait_sh_sense=self.has_shared_expert,
                        sh_sense_addr=(
                            Int64(scratch_ptr.toint())
                            + Int64(layout.sh_h512_sense_off)
                            + Int64(cidx) * Int64(128)
                        ),
                        sh_sense_tag=replay_tag,
                    )
                    tile_w = cidx * Int32(2) + warp
                    x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if warp < Int32(2):
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table,
                            region_bytes,
                            shard_p,
                            bank_off,
                            ag_off_p,
                            r_h,
                            tile_w,
                            lane,
                            p0,
                            p1,
                            p2,
                            p3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            wire_mode=self.wire_mode,
                        )
                    if const_expr(self.run_ffn_fn):
                        if tid == Int32(0):
                            _spin_wait_eq_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.fn1_arrive_off + 128),
                                replay_tag,
                            )
                        cute.arch.sync_threads()
                    ry0, ry1, ry2, ry3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                    if warp < Int32(2):
                        ry0, ry1, ry2, ry3 = mhc_post_update_contract_tile_warp(
                            _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                            load_arg_ptr(args_ptr, TMX_POST_RESID_OUT, BFloat16),
                            _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, TMX_POST_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, TMX_POST_HEAD_HIDDEN, BFloat16),
                            ffn_post_t,
                            ffn_comb_t,
                            ffn_pre_out_t,
                            dummy_ts,
                            r_h,
                            tile_w,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                            store_y_pre=False,
                        )
                    if const_expr(
                        self.epilogue_mode != EPILOGUE_POST_ONLY or self.world_size > 1
                    ):
                        if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                            if warp < Int32(2) and lane == Int32(0):
                                fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            ec_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.end_sq_ctrl_off
                            )
                            es_addr = ec_addr + Int64(128)
                            prev_ec = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                            if prev_ec == rows * Int32(self.num_h512) - Int32(1):
                                _st_relaxed_gpu_i32(ec_addr, Int32(0))
                                if const_expr(self.world_size > 1):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.epoch_post_off)
                                        + Int64(256),
                                        replay_tag,
                                    )
                                    tile_ar_advance_epoch_direct(
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_SIGNAL_PTRS, Int64, 8
                                        ),
                                        rank,
                                        smem_flag[9].to(Uint32),
                                        1,
                                        slot_mode,
                                    )
                                st_global_release_i32(es_addr, replay_tag)
                            elif const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                                _spin_wait_eq_i32(es_addr, replay_tag)
                        cute.arch.sync_threads()
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                        if warp < Int32(2):
                            rmsnorm_mxfp8_tile_warp(
                                _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_NORM_W, norm_dt),
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_NORM, BFloat16),
                                _flat(
                                    load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_FP8, Uint32),
                                    32,
                                ),
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_NEXT_Y_SF_ROWS, Uint8
                                    ),
                                    32,
                                ),
                                _flat(
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_NEXT_Y_SF_MMA, Uint8
                                    ),
                                    32,
                                ),
                                r_h,
                                tile_w,
                                lane,
                                hidden_size=self.hidden_size,
                                num_tiles=self.num_tiles,
                                norm_eps=self.norm_eps,
                                norm_is_bf16=self.norm_is_bf16,
                                emit_mxfp8=emit_mxfp8_out,
                                emit_scale_rows=emit_mxfp8_out,
                                emit_scale_mma=emit_mxfp8_out,
                                min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                use_reg_y=True,
                                reg_y0=ry0,
                                reg_y1=ry1,
                                reg_y2=ry2,
                                reg_y3=ry3,
                            )
                if const_expr(self.use_pdl):
                    if not (
                        cta >= Int32(h512_base)
                        and cta < Int32(h512_base) + rows * Int32(self.num_h512)
                    ):
                        cute.arch.griddepcontrol_launch_dependents()
            else:
                # SmallM Green-Context fallback (small active SM count).
                if const_expr(self.has_shared_expert):
                    sh_down_n64 = self.num_tiles * 4
                    si = cta
                    while si < Int32(sh_down_n64):
                        if const_expr(self.use_mxfp8_sh_down):
                            _shared_expert_down_n64_mxfp8_cta(
                                _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                                smem_base,
                                si >> Int32(2),
                                si & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                max_tokens=self.max_tokens,
                                n_sub_blocks=Int32(4),
                                do_fence=True,
                            )
                        else:
                            _shared_expert_down_n64_cta(
                                _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                                load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_W, Uint8),
                                load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_S, Uint8),
                                _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                                smem_partials,
                                si >> Int32(2),
                                si & Int32(3),
                                tid,
                                rows,
                                hidden_size=self.hidden_size,
                                shared_inter=self.shared_inter,
                                num_warps=self.num_warps,
                                n_sub_blocks=4,
                                mt_group=2,
                                do_fence=True,
                            )
                        si += grid_ctas
                if const_expr(self.run_ffn_fn):
                    fi = cta
                    while fi < Int32(fn1_ctas_eff):
                        mhc_background_fn_sinkhorn_cta(
                            _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                            load_arg_ptr(args_ptr, TMX_POST_FFN_FN, fn_dt),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_FFN_SCALE, Float32, 4),
                                16,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_FFN_BIAS, Float32, 4),
                                16,
                            ),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.fn1_partials_off), 28
                            ),
                            _sptr(scratch_ptr, Float32, layout.fn1_partials_off),
                            _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                            ffn_pre_out_t,
                            ffn_post_t,
                            ffn_comb_t,
                            smem_partials,
                            smem_flag,
                            fi,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            fn_ctas=self.fn_ctas,
                            num_warps=self.num_warps,
                            fn_is_bf16=self.fn_is_bf16,
                            rms_eps=self.rms_eps,
                            hc_eps=self.hc_eps,
                            sinkhorn_iters=self.sinkhorn_iters,
                            replay_tag=Int32(0),
                        )
                        fi += grid_ctas
                if const_expr(self.has_shared_expert or self.run_ffn_fn):
                    _persistent_grid_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                        0,
                        replay_tag,
                        tid,
                        grid_ctas,
                        slot_stride_bytes=128,
                    )
                total_h512 = rows * Int32(self.num_h512)
                hi = cta
                while hi < total_h512:
                    _trellismx_output_h512_reduce_and_push_cta(
                        load_arg_ptr(args_ptr, TMX_POST_ROUTE_OUTPUT, route_dt),
                        load_arg_ptr(args_ptr, TMX_POST_DOWN_SVH, Float16),
                        _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                        topk_ids_t,
                        topk_weights_t,
                        _sptr(scratch_ptr, BFloat16, layout.mlp_local_off),
                        slot_table,
                        region_bytes,
                        shard_p,
                        bank_off,
                        smem_h512,
                        hi // Int32(self.num_h512),
                        hi % Int32(self.num_h512),
                        tid,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        top_k=self.top_k,
                        fp16_route_output=self.fp16_route_output,
                        has_shared_expert=self.has_shared_expert,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        threads=self.threads,
                        store_mlp_local=True,
                    )
                    hi += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                    1,
                    replay_tag,
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                row_packs = Int64(self.hidden_size // 8)
                mlp_loc_base = Int64(scratch_ptr.toint()) + Int64(layout.mlp_local_off)
                rt_i = cta
                while rt_i < Int32(self.num_tiles):
                    r = warp
                    while r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            rt_i * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            mlp_loc_base + pidx * Int64(16)
                        )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table,
                            region_bytes,
                            shard_p,
                            bank_off,
                            ag_off_p,
                            r,
                            rt_i,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            wire_mode=self.wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                            load_arg_ptr(args_ptr, TMX_POST_RESID_OUT, BFloat16),
                            _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, TMX_POST_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, TMX_POST_HEAD_HIDDEN, BFloat16),
                            ffn_post_t,
                            ffn_comb_t,
                            ffn_pre_out_t,
                            dummy_ts,
                            r,
                            rt_i,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                        )
                        r += Int32(self.num_warps)
                    rt_i += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                    2,
                    replay_tag,
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                if const_expr(self.world_size > 1):
                    if cta == Int32(0) and tid == Int32(0):
                        tile_ar_advance_epoch_direct(
                            load_arg_ptr(args_ptr, TMX_POST_SIGNAL_PTRS, Int64, 8),
                            rank,
                            smem_flag[9].to(Uint32),
                            1,
                            slot_mode,
                        )
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                    total_out = rows * Int32(self.num_tiles)
                    ot = cta * Int32(self.num_warps) + warp
                    ostep = grid_ctas * Int32(self.num_warps)
                    while ot < total_out:
                        rmsnorm_mxfp8_tile_warp(
                            _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, TMX_POST_NEXT_NORM_W, norm_dt),
                            load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_NORM, BFloat16),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_FP8, Uint32), 32
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_SF_ROWS, Uint8),
                                32,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_SF_MMA, Uint8),
                                32,
                            ),
                            ot // Int32(self.num_tiles),
                            ot % Int32(self.num_tiles),
                            lane,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            norm_eps=self.norm_eps,
                            norm_is_bf16=self.norm_is_bf16,
                            emit_mxfp8=emit_mxfp8_out,
                            emit_scale_rows=emit_mxfp8_out,
                            emit_scale_mma=emit_mxfp8_out,
                            min_amax=1e-4 if emit_mxfp8_out else 0.0,
                        )
                        ot += ostep
        else:
            # =====================================================================
            # MIDM (2x256 = 376 CTAs) ZERO-BARRIER-0 OVERLAPPED PATH:
            #   - 80  CTAs N64 Native MXFP8 QMMA ShDown -> per-H512-chunk atomic signal (8 arrivals/chunk)
            #   - 40  CTAs ffn.fn + Sinkhorn -> fn1_sense (waited ONLY AFTER MLP-AR!)
            #   - 256 CTAs H512 -> overlap 100% of P8TopKSum + H128 + outer_h512 behind ShDown!
            #   - 1 producer barrier -> 80-CTA parallel MLP-AR + mHC (SMEM y-staging, 0 y_pre_norm HBM!)
            #                        -> EndNorm!
            # =====================================================================
            sh_down_n64_tasks = (self.num_tiles * 4) if self.has_shared_expert else 0
            h512_base_m = sh_down_n64_tasks + fn1_ctas_eff
            use_midm_overlap = grid_ctas >= Int32(h512_base_m + self.num_h512)
            total_h512 = rows * Int32(self.num_h512)

            if use_midm_overlap:
                if const_expr(self.has_shared_expert) and cta < Int32(
                    sh_down_n64_tasks
                ):
                    _shared_expert_down_midm_smem_cta(
                        _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                        load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_W, Uint8),
                        load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_S, Uint8),
                        _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                        smem_base,
                        cta >> Int32(2),
                        cta & Int32(3),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        shared_inter=self.shared_inter,
                        use_mxfp8_mma=self.use_mxfp8_sh_down,
                        prequant_mxfp8_in=self.use_mxfp8_sh_down,
                        max_tokens=self.max_tokens,
                    )
                    if ((lane >> Int32(2)) & Int32(5)) == Int32(0):
                        fence_acq_rel_gpu()
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        u_chunk = cta >> Int32(
                            3
                        )  # 2 tiles x 4 N64 sub-blocks = 8 CTAs/H512 chunk
                        c_addr = (
                            Int64(scratch_ptr.toint())
                            + Int64(layout.sh_h512_cnt_off)
                            + Int64(u_chunk) * Int64(128)
                        )
                        prev_u = _atomic_add_acq_rel_gpu_i32(c_addr, Int32(1))
                        if prev_u == Int32(7):
                            _st_relaxed_gpu_i32(c_addr, Int32(0))
                            st_global_release_i32(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.sh_h512_sense_off)
                                + Int64(u_chunk) * Int64(128),
                                replay_tag,
                            )
                elif (
                    const_expr(self.run_ffn_fn)
                    and cta >= Int32(sh_down_n64_tasks)
                    and cta < Int32(h512_base_m)
                ):
                    mhc_background_fn_sinkhorn_cta(
                        _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                        load_arg_ptr(args_ptr, TMX_POST_FFN_FN, fn_dt),
                        _flat(
                            load_arg_ptr(args_ptr, TMX_POST_FFN_SCALE, Float32, 4), 16
                        ),
                        _flat(
                            load_arg_ptr(args_ptr, TMX_POST_FFN_BIAS, Float32, 4), 16
                        ),
                        _flat(_sptr(scratch_ptr, Float32, layout.fn1_partials_off), 28),
                        _sptr(scratch_ptr, Float32, layout.fn1_partials_off),
                        _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                        ffn_pre_out_t,
                        ffn_post_t,
                        ffn_comb_t,
                        smem_partials,
                        smem_flag,
                        cta - Int32(sh_down_n64_tasks),
                        tid,
                        rows,
                        hidden_size=self.hidden_size,
                        fn_ctas=self.fn_ctas,
                        num_warps=self.num_warps,
                        fn_is_bf16=self.fn_is_bf16,
                        rms_eps=self.rms_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.sinkhorn_iters,
                        replay_tag=replay_tag,
                        stage_resid_smem=True,
                        parallel_sinkhorn_min_tokens=2,
                    )
                    if smem_flag[0] != Int32(0):
                        if tid == Int32(0):
                            if fn1_prods == Int32(1):
                                st_global_release_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn1_arrive_off + 128),
                                    replay_tag,
                                )
                            else:
                                prev_f1 = _atomic_add_acq_rel_gpu_i32(
                                    Int64(scratch_ptr.toint())
                                    + Int64(layout.fn1_arrive_off + 256),
                                    Int32(1),
                                )
                                if prev_f1 == fn1_prods - Int32(1):
                                    _st_relaxed_gpu_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn1_arrive_off + 256),
                                        Int32(0),
                                    )
                                    st_global_release_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn1_arrive_off + 128),
                                        replay_tag,
                                    )
                elif cta >= Int32(h512_base_m):
                    h_workers = grid_ctas - Int32(h512_base_m)
                    hi = cta - Int32(h512_base_m)
                    while hi < total_h512:
                        cidx_m = hi % Int32(self.num_h512)
                        _trellismx_output_h512_reduce_and_push_cta(
                            load_arg_ptr(args_ptr, TMX_POST_ROUTE_OUTPUT, route_dt),
                            load_arg_ptr(args_ptr, TMX_POST_DOWN_SVH, Float16),
                            _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                            topk_ids_t,
                            topk_weights_t,
                            _sptr(scratch_ptr, BFloat16, layout.mlp_local_off),
                            slot_table,
                            region_bytes,
                            shard_p,
                            bank_off,
                            smem_h512,
                            hi // Int32(self.num_h512),
                            cidx_m,
                            tid,
                            hidden_size=self.hidden_size,
                            experts=self.experts,
                            top_k=self.top_k,
                            fp16_route_output=self.fp16_route_output,
                            has_shared_expert=self.has_shared_expert,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            threads=self.threads,
                            store_mlp_local=True,
                            wait_sh_sense=self.has_shared_expert,
                            sh_sense_addr=(
                                Int64(scratch_ptr.toint())
                                + Int64(layout.sh_h512_sense_off)
                                + Int64(cidx_m) * Int64(128)
                            ),
                            sh_sense_tag=replay_tag,
                        )
                        hi += h_workers
                    if tid < Int32(64):
                        fence_acq_rel_gpu()

                _producer_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                    1,
                    replay_tag,
                    cta >= Int32(h512_base_m),
                    grid_ctas - Int32(h512_base_m),
                    tid,
                    do_fence=False,
                    slot_stride_bytes=128,
                )

                # Parallel MLP-AR + mHC (SMEM y-staging for M <= 64) + fused EndNorm!
                row_packs = Int64(self.hidden_size // 8)
                mlp_loc_base = Int64(scratch_ptr.toint()) + Int64(layout.mlp_local_off)
                k_recv = Int32(1)
                if rows > Int32(16) and grid_ctas >= Int32(4 * self.num_tiles):
                    k_recv = Int32(4)
                elif rows > Int32(8) and grid_ctas >= Int32(2 * self.num_tiles):
                    k_recv = Int32(2)
                total_recv = Int32(self.num_tiles) * k_recv
                r_stride = k_recv * Int32(self.num_warps)
                n_r_iters = (rows + r_stride - Int32(1)) // r_stride
                keep_y_smem = n_r_iters <= Int32(2)
                smem_pass_bytes = self.threads * 16

                if cta < total_recv:
                    tile_t = cta % Int32(self.num_tiles)
                    sub_r = cta // Int32(self.num_tiles)
                    r_it = Int32(0)
                    while r_it < n_r_iters:
                        r = r_it * r_stride + sub_r * Int32(self.num_warps) + warp
                        x0, x1, x2, x3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if r < rows:
                            pidx = Int64(r) * row_packs + Int64(
                                tile_t * Int32(TILE_PACKS) + lane
                            )
                            s0, s1, s2, s3 = ld_global_v4_u32(
                                mlp_loc_base + pidx * Int64(16)
                            )
                            x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                                slot_table,
                                region_bytes,
                                shard_p,
                                bank_off,
                                ag_off_p,
                                r,
                                tile_t,
                                lane,
                                s0,
                                s1,
                                s2,
                                s3,
                                num_tiles=self.num_tiles,
                                rank=rank,
                                world_size=self.world_size,
                                transport=self.transport,
                                wire_mode=self.wire_mode,
                            )
                        if const_expr(self.run_ffn_fn):
                            if r_it == Int32(0):
                                if tid == Int32(0):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.fn1_arrive_off + 128),
                                        replay_tag,
                                    )
                                cute.arch.sync_threads()
                        if r < rows:
                            if keep_y_smem:
                                y0, y1, y2, y3 = mhc_post_update_contract_tile_warp(
                                    _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_RESID_OUT, BFloat16
                                    ),
                                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_STREAM_MEAN, BFloat16
                                    ),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_HEAD_HIDDEN, BFloat16
                                    ),
                                    ffn_post_t,
                                    ffn_comb_t,
                                    ffn_pre_out_t,
                                    dummy_ts,
                                    r,
                                    tile_t,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=self.epilogue_mode,
                                    write_stream_mean=self.write_stream_mean,
                                    has_token_scale=False,
                                    store_y_pre=False,
                                )
                                st_shared_v4_u32(
                                    smem_base
                                    + r_it * Int32(smem_pass_bytes)
                                    + (tid << Int32(4)),
                                    y0,
                                    y1,
                                    y2,
                                    y3,
                                )
                            else:
                                mhc_post_update_contract_tile_warp(
                                    _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_RESID_OUT, BFloat16
                                    ),
                                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_STREAM_MEAN, BFloat16
                                    ),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_HEAD_HIDDEN, BFloat16
                                    ),
                                    ffn_post_t,
                                    ffn_comb_t,
                                    ffn_pre_out_t,
                                    dummy_ts,
                                    r,
                                    tile_t,
                                    lane,
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    epilogue_mode=self.epilogue_mode,
                                    write_stream_mean=self.write_stream_mean,
                                    has_token_scale=False,
                                    store_y_pre=True,
                                )
                        r_it += Int32(1)
                    if const_expr(
                        self.epilogue_mode != EPILOGUE_POST_ONLY or self.world_size > 1
                    ):
                        if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                            if (
                                sub_r * Int32(self.num_warps) + warp
                            ) < rows and lane == Int32(0):
                                fence_acq_rel_gpu()
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            ec_addr = Int64(scratch_ptr.toint()) + Int64(
                                layout.end_sq_ctrl_off
                            )
                            es_addr = ec_addr + Int64(128)
                            prev_ec = _atomic_add_acq_rel_gpu_i32(ec_addr, Int32(1))
                            if prev_ec == total_recv - Int32(1):
                                _st_relaxed_gpu_i32(ec_addr, Int32(0))
                                if const_expr(self.world_size > 1):
                                    _spin_wait_eq_i32(
                                        Int64(scratch_ptr.toint())
                                        + Int64(layout.epoch_post_off)
                                        + Int64(256),
                                        replay_tag,
                                    )
                                    tile_ar_advance_epoch_direct(
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_SIGNAL_PTRS, Int64, 8
                                        ),
                                        rank,
                                        smem_flag[9].to(Uint32),
                                        1,
                                        slot_mode,
                                    )
                                st_global_release_i32(es_addr, replay_tag)
                            elif const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                                _spin_wait_eq_i32(es_addr, replay_tag)
                        cute.arch.sync_threads()
                    if const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                        if keep_y_smem:
                            r_it_n = Int32(0)
                            while r_it_n < n_r_iters:
                                r_reg = (
                                    r_it_n * r_stride
                                    + sub_r * Int32(self.num_warps)
                                    + warp
                                )
                                if r_reg < rows:
                                    ry0, ry1, ry2, ry3 = ld_shared_v4_u32(
                                        smem_base
                                        + r_it_n * Int32(smem_pass_bytes)
                                        + (tid << Int32(4))
                                    )
                                    rmsnorm_mxfp8_tile_warp(
                                        _sptr(
                                            scratch_ptr, BFloat16, layout.y_pre_norm_off
                                        ),
                                        _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_NEXT_NORM_W, norm_dt
                                        ),
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_NEXT_Y_NORM, BFloat16
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, TMX_POST_NEXT_Y_FP8, Uint32
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, TMX_POST_NEXT_Y_SF_ROWS, Uint8
                                            ),
                                            32,
                                        ),
                                        _flat(
                                            load_arg_ptr(
                                                args_ptr, TMX_POST_NEXT_Y_SF_MMA, Uint8
                                            ),
                                            32,
                                        ),
                                        r_reg,
                                        tile_t,
                                        lane,
                                        hidden_size=self.hidden_size,
                                        num_tiles=self.num_tiles,
                                        norm_eps=self.norm_eps,
                                        norm_is_bf16=self.norm_is_bf16,
                                        emit_mxfp8=emit_mxfp8_out,
                                        emit_scale_rows=emit_mxfp8_out,
                                        emit_scale_mma=emit_mxfp8_out,
                                        min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                        use_reg_y=True,
                                        reg_y0=ry0,
                                        reg_y1=ry1,
                                        reg_y2=ry2,
                                        reg_y3=ry3,
                                    )
                                r_it_n += Int32(1)
                        else:
                            r_n = sub_r * Int32(self.num_warps) + warp
                            while r_n < rows:
                                rmsnorm_mxfp8_tile_warp(
                                    _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                                    _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_NEXT_NORM_W, norm_dt
                                    ),
                                    load_arg_ptr(
                                        args_ptr, TMX_POST_NEXT_Y_NORM, BFloat16
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_NEXT_Y_FP8, Uint32
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_NEXT_Y_SF_ROWS, Uint8
                                        ),
                                        32,
                                    ),
                                    _flat(
                                        load_arg_ptr(
                                            args_ptr, TMX_POST_NEXT_Y_SF_MMA, Uint8
                                        ),
                                        32,
                                    ),
                                    r_n,
                                    tile_t,
                                    lane,
                                    hidden_size=self.hidden_size,
                                    num_tiles=self.num_tiles,
                                    norm_eps=self.norm_eps,
                                    norm_is_bf16=self.norm_is_bf16,
                                    emit_mxfp8=emit_mxfp8_out,
                                    emit_scale_rows=emit_mxfp8_out,
                                    emit_scale_mma=emit_mxfp8_out,
                                    min_amax=1e-4 if emit_mxfp8_out else 0.0,
                                )
                                r_n += r_stride
                elif const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
            else:
                # MidM Green-Context sequential fallback.
                if const_expr(self.has_shared_expert):
                    si = cta
                    while si < Int32(sh_down_n64_tasks):
                        _shared_expert_down_midm_smem_cta(
                            _sptr(scratch_ptr, BFloat16, layout.shared_inter_off),
                            load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_W, Uint8),
                            load_arg_ptr(args_ptr, TMX_POST_SH_DOWN_S, Uint8),
                            _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                            smem_base,
                            si >> Int32(2),
                            si & Int32(3),
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            shared_inter=self.shared_inter,
                            use_mxfp8_mma=self.use_mxfp8_sh_down,
                            prequant_mxfp8_in=self.use_mxfp8_sh_down,
                            max_tokens=self.max_tokens,
                        )
                        si += grid_ctas
                if const_expr(self.run_ffn_fn):
                    fi = cta
                    while fi < Int32(fn1_ctas_eff):
                        mhc_background_fn_sinkhorn_cta(
                            _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                            load_arg_ptr(args_ptr, TMX_POST_FFN_FN, fn_dt),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_FFN_SCALE, Float32, 4),
                                16,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_FFN_BIAS, Float32, 4),
                                16,
                            ),
                            _flat(
                                _sptr(scratch_ptr, Float32, layout.fn1_partials_off), 28
                            ),
                            _sptr(scratch_ptr, Float32, layout.fn1_partials_off),
                            _sptr(scratch_ptr, Int32, layout.fn1_arrive_off),
                            ffn_pre_out_t,
                            ffn_post_t,
                            ffn_comb_t,
                            smem_partials,
                            smem_flag,
                            fi,
                            tid,
                            rows,
                            hidden_size=self.hidden_size,
                            fn_ctas=self.fn_ctas,
                            num_warps=self.num_warps,
                            fn_is_bf16=self.fn_is_bf16,
                            rms_eps=self.rms_eps,
                            hc_eps=self.hc_eps,
                            sinkhorn_iters=self.sinkhorn_iters,
                            replay_tag=Int32(0),
                        )
                        fi += grid_ctas
                if const_expr(self.has_shared_expert or self.run_ffn_fn):
                    _persistent_grid_barrier(
                        _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                        _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                        0,
                        replay_tag,
                        tid,
                        grid_ctas,
                        slot_stride_bytes=128,
                    )
                hi = cta
                while hi < total_h512:
                    _trellismx_output_h512_reduce_and_push_cta(
                        load_arg_ptr(args_ptr, TMX_POST_ROUTE_OUTPUT, route_dt),
                        load_arg_ptr(args_ptr, TMX_POST_DOWN_SVH, Float16),
                        _sptr(scratch_ptr, BFloat16, layout.shared_out_off),
                        topk_ids_t,
                        topk_weights_t,
                        _sptr(scratch_ptr, BFloat16, layout.mlp_local_off),
                        slot_table,
                        region_bytes,
                        shard_p,
                        bank_off,
                        smem_h512,
                        hi // Int32(self.num_h512),
                        hi % Int32(self.num_h512),
                        tid,
                        hidden_size=self.hidden_size,
                        experts=self.experts,
                        top_k=self.top_k,
                        fp16_route_output=self.fp16_route_output,
                        has_shared_expert=self.has_shared_expert,
                        rank=rank,
                        world_size=self.world_size,
                        transport=self.transport,
                        threads=self.threads,
                        store_mlp_local=True,
                    )
                    hi += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                    1,
                    replay_tag,
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                row_packs = Int64(self.hidden_size // 8)
                mlp_loc_base = Int64(scratch_ptr.toint()) + Int64(layout.mlp_local_off)
                rt_i = cta
                while rt_i < Int32(self.num_tiles):
                    r = warp
                    while r < rows:
                        pidx = Int64(r) * row_packs + Int64(
                            rt_i * Int32(TILE_PACKS) + lane
                        )
                        s0, s1, s2, s3 = ld_global_v4_u32(
                            mlp_loc_base + pidx * Int64(16)
                        )
                        x0, x1, x2, x3 = tile_ar_recv_tile_warp(
                            slot_table,
                            region_bytes,
                            shard_p,
                            bank_off,
                            ag_off_p,
                            r,
                            rt_i,
                            lane,
                            s0,
                            s1,
                            s2,
                            s3,
                            num_tiles=self.num_tiles,
                            rank=rank,
                            world_size=self.world_size,
                            transport=self.transport,
                            wire_mode=self.wire_mode,
                        )
                        mhc_post_update_contract_tile_warp(
                            _sptr(scratch_ptr, BFloat16, layout.resid_mid_off),
                            load_arg_ptr(args_ptr, TMX_POST_RESID_OUT, BFloat16),
                            _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, TMX_POST_STREAM_MEAN, BFloat16),
                            load_arg_ptr(args_ptr, TMX_POST_HEAD_HIDDEN, BFloat16),
                            ffn_post_t,
                            ffn_comb_t,
                            ffn_pre_out_t,
                            dummy_ts,
                            r,
                            rt_i,
                            lane,
                            x0,
                            x1,
                            x2,
                            x3,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            epilogue_mode=self.epilogue_mode,
                            write_stream_mean=self.write_stream_mean,
                            has_token_scale=False,
                        )
                        r += Int32(self.num_warps)
                    rt_i += grid_ctas
                _persistent_grid_barrier(
                    _sptr(scratch_ptr, Int32, layout.sync_cnt_post_off),
                    _sptr(scratch_ptr, Int32, layout.sync_sense_post_off),
                    2,
                    replay_tag,
                    tid,
                    grid_ctas,
                    slot_stride_bytes=128,
                )
                if const_expr(self.world_size > 1):
                    if cta == Int32(0) and tid == Int32(0):
                        tile_ar_advance_epoch_direct(
                            load_arg_ptr(args_ptr, TMX_POST_SIGNAL_PTRS, Int64, 8),
                            rank,
                            smem_flag[9].to(Uint32),
                            1,
                            slot_mode,
                        )
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_launch_dependents()
                if const_expr(self.epilogue_mode != EPILOGUE_POST_ONLY):
                    total_out = rows * Int32(self.num_tiles)
                    ot = cta * Int32(self.num_warps) + warp
                    ostep = grid_ctas * Int32(self.num_warps)
                    while ot < total_out:
                        rmsnorm_mxfp8_tile_warp(
                            _sptr(scratch_ptr, BFloat16, layout.y_pre_norm_off),
                            _sptr(scratch_ptr, Float32, layout.tile_sq_off),
                            load_arg_ptr(args_ptr, TMX_POST_NEXT_NORM_W, norm_dt),
                            load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_NORM, BFloat16),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_FP8, Uint32), 32
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_SF_ROWS, Uint8),
                                32,
                            ),
                            _flat(
                                load_arg_ptr(args_ptr, TMX_POST_NEXT_Y_SF_MMA, Uint8),
                                32,
                            ),
                            ot // Int32(self.num_tiles),
                            ot % Int32(self.num_tiles),
                            lane,
                            hidden_size=self.hidden_size,
                            num_tiles=self.num_tiles,
                            norm_eps=self.norm_eps,
                            norm_is_bf16=self.norm_is_bf16,
                            emit_mxfp8=emit_mxfp8_out,
                            emit_scale_rows=emit_mxfp8_out,
                            emit_scale_mma=emit_mxfp8_out,
                            min_amax=1e-4 if emit_mxfp8_out else 0.0,
                        )
                        ot += ostep

        if cta == Int32(0) and tid == Int32(0):
            _spin_wait_eq_i32(
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_post_off) + Int64(256),
                smem_flag[8] + Int32(1),
            )
            st_global_release_i32(
                Int64(scratch_ptr.toint()) + Int64(layout.epoch_post_off),
                smem_flag[8] + Int32(1),
            )


class _CompiledTrellisMXDecodeBundle:
    """Cached rank- and phase-independent compiled TrellisMX decode cubin bundle."""

    def __init__(self, compiled, kernel, layout, measured_bpsm):
        self.compiled = compiled
        self.kernel = kernel
        self.layout = layout
        self.measured_bpsm = measured_bpsm


@program_cache(scope="preparation")
def _compile_trellismx_decode_pre_ffn_cubin(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 4,
    max_tokens: int = 16,
    transport: str | None = None,
    wire_mode: str = "bf16",
    p8_input_mode: str = "1plane",
    rp2_stride: int = 0,
    has_token_scale: bool = False,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_is_bf16: bool = False,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    swiglu_limit: float | None = None,
    num_banks: int = LAMPORT_NUM_BANKS,
    use_pdl: bool = True,
):
    eff_transport, _, eff_wire_mode = resolve_and_validate_tile_ar_config(
        world_size=world_size,
        rank=0,
        transport=transport,
        wire_mode=wire_mode,
    )
    kernel = TrellisMXPreFfnKernel(
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=world_size,
        rank=0,
        max_tokens=max_tokens,
        transport=eff_transport,
        wire_mode=eff_wire_mode,
        p8_input_mode=p8_input_mode,
        rp2_stride=rp2_stride,
        has_token_scale=has_token_scale,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        device_slot_selection=True,
        slot_bias=0,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    fake_args = (
        *(
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
            for _ in range(TMX_PRE_NUM_PTRS)
        ),
        *(Int64(0) for _ in range(TMX_PRE_NUM_SCALARS)),
        make_ptr(Uint8, 256, cute.AddressSpace.gmem, assumed_align=256),
        Float32(1.0),
        Int32(1),
        Int32(local_groups),
        Int32(0),
        Int32(1),
        Int32(1),
    )
    key = (
        hidden_size,
        experts,
        top_k,
        local_groups,
        rank_dim,
        group_width,
        shared_inter,
        world_size,
        max_tokens,
        eff_transport,
        eff_wire_mode,
        p8_input_mode,
        rp2_stride,
        has_token_scale,
        fuse_inv_rope,
        head_dim,
        nope_dim,
        rope_dim,
        fn_is_bf16,
        norm_is_bf16,
        score_func,
        renormalize,
        has_correction_bias,
        has_image_bias,
        has_valid_tokens,
        bias_is_bf16,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        swiglu_limit,
        num_banks,
        use_pdl,
    )
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake_args,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "decode.trellismx_pre_ffn", 20, key
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kernel.max_rregcount}",
        )
    layout = kernel.scratch_layout()
    measured_bpsm = query_persistent_blocks_per_sm(
        compiled, threads=kernel.threads, dynamic_smem_bytes=0
    )
    bundle = _CompiledTrellisMXDecodeBundle(compiled, kernel, layout, measured_bpsm)
    return attach_programs(bundle, compiled)


def _validate_contiguous_output_buffer(
    tensor: torch.Tensor,
    *,
    name: str,
    required_bytes: int,
    align_bytes: int = 1,
    label: str,
) -> None:
    """Validate a flat contiguous output buffer has distinct writable storage and alignment."""
    req = int(required_bytes)
    if req <= 0:
        return
    if not tensor.is_contiguous():
        raise ValueError(
            f"{label} {name} must be contiguous (non-expanded, unit-stride) "
            "for raw pointer writes"
        )
    elem_bytes = int(tensor.element_size())
    logical_bytes = int(tensor.numel()) * elem_bytes
    if logical_bytes < req:
        raise ValueError(
            f"{label} {name} buffer too small: {logical_bytes} B < required {req} B"
        )
    ptr = int(tensor.data_ptr())
    if ptr <= 0:
        raise ValueError(f"{label} {name} has null data pointer")
    if align_bytes > 1 and (ptr % int(align_bytes)) != 0:
        raise ValueError(
            f"{label} {name} data_ptr ({hex(ptr)}) must be {align_bytes}-byte aligned"
        )
    storage = tensor.untyped_storage()
    storage_nbytes = int(storage.nbytes())
    offset_bytes = int(tensor.storage_offset()) * elem_bytes
    avail_bytes = storage_nbytes - offset_bytes
    if offset_bytes < 0 or avail_bytes < req:
        raise ValueError(
            f"{label} {name} backing storage too small from storage_offset: "
            f"{avail_bytes} B < required {req} B"
        )
    storage_base = int(storage.data_ptr())
    if storage_base > 0 and (
        ptr < storage_base or (ptr - storage_base) + req > storage_nbytes
    ):
        raise ValueError(
            f"{label} {name} data_ptr range exceeds backing storage "
            f"({storage_nbytes} B)"
        )


@program_cache(scope="preparation")
def compile_trellismx_decode_pre_ffn(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    group_width: int = 4096,
    shared_inter: int = 0,
    world_size: int = 4,
    rank: int = 0,
    max_tokens: int = 16,
    transport: str | None = None,
    wire_mode: str = "bf16",
    p8_input_mode: str = "1plane",
    rp2_stride: int = 0,
    has_token_scale: bool = False,
    fuse_inv_rope: bool = True,
    head_dim: int = 512,
    nope_dim: int = 448,
    rope_dim: int = 64,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    score_func: str = "sigmoid",
    renormalize: bool = True,
    has_correction_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = False,
    bias_is_bf16: bool = False,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    swiglu_limit: float | None = None,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
    use_pdl: bool = True,
):
    eff_transport, _, eff_wire_mode = resolve_and_validate_tile_ar_config(
        world_size=world_size,
        rank=rank,
        transport=transport,
        wire_mode=wire_mode,
    )
    bundle = _compile_trellismx_decode_pre_ffn_cubin(
        ordinal,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        group_width=group_width,
        shared_inter=shared_inter,
        world_size=world_size,
        max_tokens=max_tokens,
        transport=eff_transport,
        wire_mode=eff_wire_mode,
        p8_input_mode=p8_input_mode,
        rp2_stride=rp2_stride,
        has_token_scale=has_token_scale,
        fuse_inv_rope=fuse_inv_rope,
        head_dim=head_dim,
        nope_dim=nope_dim,
        rope_dim=rope_dim,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        bias_is_bf16=bias_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        swiglu_limit=swiglu_limit,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    compiled = bundle.compiled
    kernel = bundle.kernel
    layout = bundle.layout
    measured_bpsm = bundle.measured_bpsm
    if measured_bpsm is None and torch.cuda.is_initialized():
        measured_bpsm = query_persistent_blocks_per_sm(
            compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=False
        )
        if measured_bpsm is not None:
            bundle.measured_bpsm = measured_bpsm
    rank_i32 = int(rank)
    slot_mode_i32 = encode_slot_mode(device_slot_selection, slot_bias)

    def _p(t: torch.Tensor | None, fb_addr: int) -> int:
        return int(t.data_ptr()) if t is not None else int(fb_addr)

    def run(
        *,
        attn_out: torch.Tensor,
        resid_in: torch.Tensor,
        wo_a_w: torch.Tensor,
        wo_a_s: torch.Tensor,
        wo_b_w: torch.Tensor,
        wo_b_s: torch.Tensor,
        attn_fn: torch.Tensor,
        attn_scale: torch.Tensor,
        attn_bias: torch.Tensor,
        ffn_norm_w: torch.Tensor,
        router_w: torch.Tensor,
        gate_up_suh: torch.Tensor,
        p8_packed_a: torch.Tensor,
        p8_scale_flat: torch.Tensor,
        scratch: torch.Tensor,
        positions: torch.Tensor | None = None,
        cos_sin: torch.Tensor | None = None,
        token_scale: torch.Tensor | None = None,
        correction_bias: torch.Tensor | None = None,
        image_bias: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        sh_gu_w: torch.Tensor | None = None,
        sh_gu_s: torch.Tensor | None = None,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        slot_mode: int | None = None,
        routed_scaling_factor: float = 1.0,
        active_wo_groups: int | None = None,
        stream=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = int(resid_in.shape[0])
        if m == 0:
            return (
                scratch.new_empty((0, kernel.top_k), dtype=torch.float32),
                scratch.new_empty((0, kernel.top_k), dtype=torch.int32),
            )
        if m > kernel.max_tokens:
            raise ValueError(
                f"TrellisMXPreFfnKernel rows {m} exceeds max_tokens {kernel.max_tokens}"
            )
        scratch_bytes = scratch.numel() * scratch.element_size()
        if scratch_bytes < layout.total_bytes:
            raise ValueError(
                f"TrellisMXPreFfnKernel scratch buffer too small: {scratch_bytes} B < "
                f"required {layout.total_bytes} B"
            )
        missing_tensors: list[str] = []
        if kernel.fuse_inv_rope:
            if positions is None:
                missing_tensors.append("positions")
            if cos_sin is None:
                missing_tensors.append("cos_sin")
        if kernel.has_token_scale and token_scale is None:
            missing_tensors.append("token_scale")
        if kernel.has_correction_bias and correction_bias is None:
            missing_tensors.append("correction_bias")
        if kernel.has_image_bias:
            if image_bias is None:
                missing_tensors.append("image_bias")
            if image_mask is None:
                missing_tensors.append("image_mask")
        if kernel.has_valid_tokens and num_valid_tokens is None:
            missing_tensors.append("num_valid_tokens")
        if kernel.has_shared_expert:
            if sh_gu_w is None:
                missing_tensors.append("sh_gu_w")
            if sh_gu_s is None:
                missing_tensors.append("sh_gu_s")
        if missing_tensors:
            raise ValueError(
                "TrellisMXPreFfnKernel missing required tensor(s) for compiled features: "
                + ", ".join(missing_tensors)
            )
        eff_slot_mode = slot_mode_i32 if slot_mode is None else slot_mode
        validate_tile_ar_ipc_params(
            label="TrellisMXPreFfnKernel",
            world_size=kernel.world_size,
            tokens=m,
            hidden_size=kernel.hidden_size,
            two_shot=(kernel.transport == "rsag"),
            num_banks=kernel.num_banks,
            peer_table_address=peer_table_address,
            signal_table_address=signal_table_address,
            shard_packs=shard_packs,
            region_packs=region_packs,
            bank_stride_packs=bank_stride_packs,
            ag_off_packs=ag_off_packs,
            slot_mode=eff_slot_mode,
            dual_ar=False,
            use_pdl=kernel.use_pdl,
        )
        req_p8_rows = (
            (int(kernel.rp2_stride) + m) if kernel.p8_input_mode == "rp2" else m
        )
        p8_label = (
            f"TrellisMXPreFfnKernel {kernel.p8_input_mode} "
            f"(rp2_stride={kernel.rp2_stride}, rows={m})"
        )
        req_pa_bytes = req_p8_rows * int(kernel.hidden_size)
        _validate_contiguous_output_buffer(
            p8_packed_a,
            name="p8_packed_a",
            required_bytes=req_pa_bytes,
            align_bytes=4,
            label=p8_label,
        )
        req_sf_bytes = req_p8_rows * (int(kernel.hidden_size) // 32)
        _validate_contiguous_output_buffer(
            p8_scale_flat,
            name="p8_scale_flat",
            required_bytes=req_sf_bytes,
            align_bytes=1,
            label=p8_label,
        )
        measured_bpsm = bundle.measured_bpsm
        if measured_bpsm is None and torch.cuda.is_initialized():
            measured_bpsm = query_persistent_blocks_per_sm(
                compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=True
            )
            if measured_bpsm is not None:
                bundle.measured_bpsm = measured_bpsm
                run.measured_blocks_per_sm = measured_bpsm
        if measured_bpsm == 0:
            raise RuntimeError(
                "TrellisMXPreFfnKernel reported 0 active blocks/SM; refusing persistent launch"
            )
        target_dev = (
            resid_in.device
            if resid_in.device.type == "cuda"
            else torch.device("cuda", ordinal)
        )
        eff_stream = stream
        if eff_stream is None and torch.cuda.is_initialized():
            eff_stream = torch.cuda.current_stream(target_dev)
        if measured_bpsm is None and torch.cuda.is_initialized():
            with torch.cuda.device(target_dev):
                if isinstance(eff_stream, torch.cuda.Stream):
                    with torch.cuda.stream(eff_stream):
                        capturing_now = torch.cuda.is_current_stream_capturing()
                else:
                    capturing_now = torch.cuda.is_current_stream_capturing()
            if capturing_now:
                raise RuntimeError(
                    "TrellisMXPreFfnKernel occupancy is unmeasured during CUDA graph capture; "
                    "call load_programs() or run one eager warmup launch before capturing"
                )
        active_sms = get_active_sm_count(ordinal, stream=eff_stream)
        bpsm = (
            min(kernel.target_ctas_per_sm, measured_bpsm)
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )
        grid_ctas = max(1, int(active_sms) * int(bpsm))
        eff_wo = (
            kernel.local_groups if active_wo_groups is None else int(active_wo_groups)
        )
        cs_stride = (
            int(cos_sin.stride(0)) if cos_sin is not None and cos_sin.ndim >= 2 else 0
        )
        fb = int(scratch.data_ptr()) + int(layout.wo_tmp_off)
        stream_int = (
            eff_stream.cuda_stream if hasattr(eff_stream, "cuda_stream") else eff_stream
        )
        ptr_addrs = (
            int(peer_table_address),
            int(signal_table_address),
            int(attn_out.data_ptr()),
            _p(positions, fb),
            _p(cos_sin, fb),
            int(wo_a_w.data_ptr()),
            int(wo_a_s.data_ptr()),
            int(wo_b_w.data_ptr()),
            int(wo_b_s.data_ptr()),
            int(resid_in.data_ptr()),
            int(attn_fn.data_ptr()),
            int(attn_scale.data_ptr()),
            int(attn_bias.data_ptr()),
            int(ffn_norm_w.data_ptr()),
            _p(token_scale, fb),
            int(router_w.data_ptr()),
            _p(correction_bias, fb),
            _p(image_bias, fb),
            _p(image_mask, fb),
            _p(num_valid_tokens, fb),
            _p(sh_gu_w, fb),
            _p(sh_gu_s, fb),
            int(gate_up_suh.data_ptr()),
            int(p8_packed_a.data_ptr()),
            int(p8_scale_flat.data_ptr()),
        )
        run_compiled(
            compiled,
            (
                *(
                    make_ptr(Uint8, addr, cute.AddressSpace.gmem, assumed_align=1)
                    for addr in ptr_addrs
                ),
                Int64(shard_packs),
                Int64(region_packs),
                Int64(bank_stride_packs),
                Int64(ag_off_packs),
                Int64(cs_stride),
                make_ptr(
                    Uint8, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=256
                ),
                Float32(routed_scaling_factor),
                Int32(m),
                Int32(eff_wo),
                Int32(rank_i32),
                Int32(slot_mode_i32 if slot_mode is None else int(slot_mode)),
                Int32(grid_ctas),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )
        # Return zero-copy views into scratch for Stage 2 P8NativeTPMoE.run_routed_fc1_fc2!
        u8 = scratch.view(torch.uint8)
        topk_ids = (
            u8.narrow(0, layout.topk_ids_off, m * kernel.top_k * 4)
            .view(torch.int32)
            .view(m, kernel.top_k)
        )
        topk_weights = (
            u8.narrow(0, layout.topk_weights_off, m * kernel.top_k * 4)
            .view(torch.float32)
            .view(m, kernel.top_k)
        )
        return topk_weights, topk_ids

    def _refresh_measured_bpsm() -> int | None:
        if not torch.cuda.is_initialized():
            return bundle.measured_bpsm
        bpsm_q = query_persistent_blocks_per_sm(
            compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=False
        )
        if bpsm_q is not None:
            bundle.measured_bpsm = bpsm_q
            run.measured_blocks_per_sm = bpsm_q
        return bundle.measured_bpsm

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = measured_bpsm
    run._refresh_measured_bpsm = _refresh_measured_bpsm
    return attach_programs(run, compiled)


@program_cache(scope="preparation")
def _compile_trellismx_decode_post_ffn_cubin(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    shared_inter: int = 0,
    world_size: int = 4,
    max_tokens: int = 16,
    fp16_route_output: bool = False,
    transport: str | None = None,
    wire_mode: str = "bf16",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    run_ffn_fn: bool = True,
    write_stream_mean: bool = False,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    emit_next_mxfp8: bool = True,
    num_banks: int = LAMPORT_NUM_BANKS,
    use_pdl: bool = True,
):
    eff_transport, _, eff_wire_mode = resolve_and_validate_tile_ar_config(
        world_size=world_size,
        rank=0,
        transport=transport,
        wire_mode=wire_mode,
    )
    kernel = TrellisMXPostFfnKernel(
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        shared_inter=shared_inter,
        world_size=world_size,
        rank=0,
        max_tokens=max_tokens,
        fp16_route_output=fp16_route_output,
        transport=eff_transport,
        wire_mode=eff_wire_mode,
        epilogue_mode=epilogue_mode,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        emit_next_mxfp8=emit_next_mxfp8,
        device_slot_selection=True,
        slot_bias=0,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    fake_args = (
        *(
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1)
            for _ in range(TMX_POST_NUM_PTRS)
        ),
        *(Int64(0) for _ in range(TMX_POST_NUM_SCALARS)),
        make_ptr(Uint8, 256, cute.AddressSpace.gmem, assumed_align=256),
        Int32(1),
        Int32(0),
        Int32(1),
        Int32(1),
    )
    key = (
        hidden_size,
        experts,
        top_k,
        local_groups,
        rank_dim,
        shared_inter,
        world_size,
        max_tokens,
        fp16_route_output,
        eff_transport,
        eff_wire_mode,
        epilogue_mode,
        run_ffn_fn,
        write_stream_mean,
        fn_is_bf16,
        norm_is_bf16,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        emit_next_mxfp8,
        num_banks,
        use_pdl,
    )
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            *fake_args,
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "decode.trellismx_post_ffn", 15, key
            ),
            options=f"--opt-level 3 --ptxas-options=--maxrregcount={kernel.max_rregcount}",
        )
    layout = kernel.scratch_layout()
    measured_bpsm = query_persistent_blocks_per_sm(
        compiled, threads=kernel.threads, dynamic_smem_bytes=0
    )
    bundle = _CompiledTrellisMXDecodeBundle(compiled, kernel, layout, measured_bpsm)
    return attach_programs(bundle, compiled)


@program_cache(scope="preparation")
def compile_trellismx_decode_post_ffn(
    ordinal: int,
    *,
    hidden_size: int = 5120,
    experts: int = 384,
    top_k: int = 6,
    local_groups: int = 2,
    rank_dim: int = 1024,
    shared_inter: int = 0,
    world_size: int = 4,
    rank: int = 0,
    max_tokens: int = 16,
    fp16_route_output: bool = False,
    transport: str | None = None,
    wire_mode: str = "bf16",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    run_ffn_fn: bool = True,
    write_stream_mean: bool = False,
    fn_is_bf16: bool = False,
    norm_is_bf16: bool = True,
    rms_eps: float = 1e-20,
    hc_eps: float = 1e-6,
    norm_eps: float = 1e-6,
    sinkhorn_iters: int = 20,
    emit_next_mxfp8: bool = True,
    device_slot_selection: bool = True,
    slot_bias: int = 0,
    num_banks: int = LAMPORT_NUM_BANKS,
    use_pdl: bool = True,
):
    eff_transport, _, eff_wire_mode = resolve_and_validate_tile_ar_config(
        world_size=world_size,
        rank=rank,
        transport=transport,
        wire_mode=wire_mode,
    )
    bundle = _compile_trellismx_decode_post_ffn_cubin(
        ordinal,
        hidden_size=hidden_size,
        experts=experts,
        top_k=top_k,
        local_groups=local_groups,
        rank_dim=rank_dim,
        shared_inter=shared_inter,
        world_size=world_size,
        max_tokens=max_tokens,
        fp16_route_output=fp16_route_output,
        transport=eff_transport,
        wire_mode=eff_wire_mode,
        epilogue_mode=epilogue_mode,
        run_ffn_fn=run_ffn_fn,
        write_stream_mean=write_stream_mean,
        fn_is_bf16=fn_is_bf16,
        norm_is_bf16=norm_is_bf16,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        emit_next_mxfp8=emit_next_mxfp8,
        num_banks=num_banks,
        use_pdl=use_pdl,
    )
    compiled = bundle.compiled
    kernel = bundle.kernel
    layout = bundle.layout
    measured_bpsm = bundle.measured_bpsm
    if measured_bpsm is None and torch.cuda.is_initialized():
        measured_bpsm = query_persistent_blocks_per_sm(
            compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=False
        )
        if measured_bpsm is not None:
            bundle.measured_bpsm = measured_bpsm
    rank_i32 = int(rank)
    slot_mode_i32 = encode_slot_mode(device_slot_selection, slot_bias)

    def _p(t: torch.Tensor | None, fb_addr: int) -> int:
        return int(t.data_ptr()) if t is not None else int(fb_addr)

    def run(
        *,
        route_output: torch.Tensor,
        down_svh: torch.Tensor,
        resid_out: torch.Tensor,
        scratch: torch.Tensor,
        rows: int,
        sh_down_w: torch.Tensor | None = None,
        sh_down_s: torch.Tensor | None = None,
        ffn_fn: torch.Tensor | None = None,
        ffn_scale: torch.Tensor | None = None,
        ffn_bias: torch.Tensor | None = None,
        ffn_post_in: torch.Tensor | None = None,
        ffn_comb_in: torch.Tensor | None = None,
        next_norm_w: torch.Tensor | None = None,
        next_y_norm: torch.Tensor | None = None,
        next_y_fp8: torch.Tensor | None = None,
        next_y_sf_rows: torch.Tensor | None = None,
        next_y_sf_mma: torch.Tensor | None = None,
        next_pre_mix: torch.Tensor | None = None,
        stream_mean: torch.Tensor | None = None,
        head_hidden: torch.Tensor | None = None,
        peer_table_address: int = 0,
        signal_table_address: int = 0,
        shard_packs: int = 0,
        region_packs: int = 0,
        bank_stride_packs: int = 0,
        ag_off_packs: int = 0,
        slot_mode: int | None = None,
        stream=None,
    ) -> None:
        m = int(rows)
        if m == 0:
            return
        if m > kernel.max_tokens:
            raise ValueError(
                f"TrellisMXPostFfnKernel rows {m} exceeds max_tokens {kernel.max_tokens}"
            )
        scratch_bytes = scratch.numel() * scratch.element_size()
        if scratch_bytes < layout.total_bytes:
            raise ValueError(
                f"TrellisMXPostFfnKernel scratch buffer too small: {scratch_bytes} B < "
                f"required {layout.total_bytes} B"
            )
        missing_tensors: list[str] = []
        if kernel.has_shared_expert:
            if sh_down_w is None:
                missing_tensors.append("sh_down_w")
            if sh_down_s is None:
                missing_tensors.append("sh_down_s")
        if kernel.run_ffn_fn:
            for name, val in (
                ("ffn_fn", ffn_fn),
                ("ffn_scale", ffn_scale),
                ("ffn_bias", ffn_bias),
            ):
                if val is None:
                    missing_tensors.append(name)
        else:
            if ffn_post_in is None:
                missing_tensors.append("ffn_post_in")
            if ffn_comb_in is None:
                missing_tensors.append("ffn_comb_in")
            if (
                kernel.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                and next_pre_mix is None
            ):
                missing_tensors.append("next_pre_mix")
        if kernel.write_stream_mean and stream_mean is None:
            missing_tensors.append("stream_mean")
        if kernel.epilogue_mode != EPILOGUE_POST_ONLY:
            if next_norm_w is None:
                missing_tensors.append("next_norm_w")
            if next_y_norm is None:
                missing_tensors.append("next_y_norm")
        if (
            kernel.emit_next_mxfp8
            and kernel.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
        ):
            for name, val in (
                ("next_y_fp8", next_y_fp8),
                ("next_y_sf_rows", next_y_sf_rows),
                ("next_y_sf_mma", next_y_sf_mma),
            ):
                if val is None:
                    missing_tensors.append(name)
        if (
            kernel.epilogue_mode == EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED
            and head_hidden is None
        ):
            missing_tensors.append("head_hidden")
        if missing_tensors:
            raise ValueError(
                "TrellisMXPostFfnKernel missing required tensor(s) for compiled features: "
                + ", ".join(missing_tensors)
            )
        eff_slot_mode = slot_mode_i32 if slot_mode is None else slot_mode
        validate_tile_ar_ipc_params(
            label="TrellisMXPostFfnKernel",
            world_size=kernel.world_size,
            tokens=m,
            hidden_size=kernel.hidden_size,
            two_shot=(kernel.transport == "rsag"),
            num_banks=kernel.num_banks,
            peer_table_address=peer_table_address,
            signal_table_address=signal_table_address,
            shard_packs=shard_packs,
            region_packs=region_packs,
            bank_stride_packs=bank_stride_packs,
            ag_off_packs=ag_off_packs,
            slot_mode=eff_slot_mode,
            dual_ar=False,
            use_pdl=kernel.use_pdl,
        )
        route_bytes = route_output.numel() * route_output.element_size()
        req_route_bytes = (
            m
            * int(kernel.top_k)
            * int(kernel.hidden_size)
            * (2 if kernel.fp16_route_output else 4)
        )
        if route_bytes < req_route_bytes:
            raise ValueError(
                f"TrellisMXPostFfnKernel route_output buffer too small for "
                f"fp16_route_output={kernel.fp16_route_output}: "
                f"{route_bytes} B < required {req_route_bytes} B"
            )
        measured_bpsm = bundle.measured_bpsm
        if measured_bpsm is None and torch.cuda.is_initialized():
            measured_bpsm = query_persistent_blocks_per_sm(
                compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=True
            )
            if measured_bpsm is not None:
                bundle.measured_bpsm = measured_bpsm
                run.measured_blocks_per_sm = measured_bpsm
        if measured_bpsm == 0:
            raise RuntimeError(
                "TrellisMXPostFfnKernel reported 0 active blocks/SM; refusing persistent launch"
            )
        target_dev = (
            resid_out.device
            if resid_out.device.type == "cuda"
            else torch.device("cuda", ordinal)
        )
        eff_stream = stream
        if eff_stream is None and torch.cuda.is_initialized():
            eff_stream = torch.cuda.current_stream(target_dev)
        if measured_bpsm is None and torch.cuda.is_initialized():
            with torch.cuda.device(target_dev):
                if isinstance(eff_stream, torch.cuda.Stream):
                    with torch.cuda.stream(eff_stream):
                        capturing_now = torch.cuda.is_current_stream_capturing()
                else:
                    capturing_now = torch.cuda.is_current_stream_capturing()
            if capturing_now:
                raise RuntimeError(
                    "TrellisMXPostFfnKernel occupancy is unmeasured during CUDA graph capture; "
                    "call load_programs() or run one eager warmup launch before capturing"
                )
        active_sms = get_active_sm_count(ordinal, stream=eff_stream)
        bpsm = (
            min(kernel.target_ctas_per_sm, measured_bpsm)
            if (measured_bpsm is not None and measured_bpsm > 0)
            else 1
        )
        grid_ctas = max(1, int(active_sms) * int(bpsm))
        fb = int(scratch.data_ptr()) + int(layout.wo_tmp_off)
        fb_pre_mix = int(scratch.data_ptr()) + int(layout.attn_pre_off)
        stream_int = (
            eff_stream.cuda_stream if hasattr(eff_stream, "cuda_stream") else eff_stream
        )
        ptr_addrs = (
            int(peer_table_address),
            int(signal_table_address),
            int(route_output.data_ptr()),
            int(down_svh.data_ptr()),
            _p(sh_down_w, fb),
            _p(sh_down_s, fb),
            _p(ffn_fn, fb),
            _p(ffn_scale, fb),
            _p(ffn_bias, fb),
            _p(ffn_post_in, fb),
            _p(ffn_comb_in, fb),
            _p(next_norm_w, fb),
            int(resid_out.data_ptr()),
            _p(next_y_norm, fb),
            _p(next_y_fp8, fb),
            _p(next_y_sf_rows, fb),
            _p(next_y_sf_mma, fb),
            _p(next_pre_mix, fb_pre_mix),
            _p(stream_mean, fb),
            _p(head_hidden, fb),
        )
        run_compiled(
            compiled,
            (
                *(
                    make_ptr(Uint8, addr, cute.AddressSpace.gmem, assumed_align=1)
                    for addr in ptr_addrs
                ),
                Int64(shard_packs),
                Int64(region_packs),
                Int64(bank_stride_packs),
                Int64(ag_off_packs),
                make_ptr(
                    Uint8, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=256
                ),
                Int32(m),
                Int32(rank_i32),
                Int32(slot_mode_i32 if slot_mode is None else int(slot_mode)),
                Int32(grid_ctas),
                cuda_stream_from_int_or_current(stream_int),
            ),
        )

    def _refresh_measured_bpsm() -> int | None:
        if not torch.cuda.is_initialized():
            return bundle.measured_bpsm
        bpsm_q = query_persistent_blocks_per_sm(
            compiled, threads=kernel.threads, dynamic_smem_bytes=0, allow_load=False
        )
        if bpsm_q is not None:
            bundle.measured_bpsm = bpsm_q
            run.measured_blocks_per_sm = bpsm_q
        return bundle.measured_bpsm

    run.kernel = kernel
    run.layout = layout
    run.measured_blocks_per_sm = measured_bpsm
    run._refresh_measured_bpsm = _refresh_measured_bpsm
    return attach_programs(run, compiled)


__all__ = [
    "TrellisMXDecodeScratchLayout",
    "TrellisMXPostFfnKernel",
    "TrellisMXPreFfnKernel",
    "compile_trellismx_decode_post_ffn",
    "compile_trellismx_decode_pre_ffn",
    "compute_trellismx_decode_scratch_layout",
    "init_trellismx_decode_scratch",
]
