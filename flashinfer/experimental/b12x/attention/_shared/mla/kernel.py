"""Launch / dispatch entrypoints for the active SM120 sparse-MLA backend.

The ``run_unified_decode`` entrypoint builds views, plans split-K chunk ranges,
launches the warp-specialized decode grid, and runs the shared base-2 split merge
to produce final output. DSV4 compressed MLA and GLM_NSA use the same promoted
SM120 runtime; the retired pre-unification kernels have been removed.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import from_dlpack

from b12x.attention._shared.cute.ops import LOG2_E
from b12x._lib.compiler import (
    DimKey,
    KernelCompileSpec,
    key_field,
    tensor_key,
)
from b12x._lib.compiler import (
    launch as b12x_launch,
    run_compiled,
)
from b12x._lib.compile_plan import compile_only_launches_enabled
from b12x._lib.intrinsics.atomics import (
    atom_add_acq_rel_gpu_u32,
    ld_shared_u32,
    st_shared_u32,
    store_v4_bf16x2,
)
from b12x._lib.intrinsics.math import fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_cg_f32,
    ld_global_cg_u16,
    ld_global_cg_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.sync import (
    fence_acq_rel_gpu,
    st_relaxed_gpu_u32,
)
from b12x._lib.utils.device import get_active_sm_count
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled

from .decode_math import (
    EPILOGUE_FINAL_BF16,
    EPILOGUE_PARTIAL_WRITEBACK,
    _exp2_approx_ftz_f32,
    _log2_approx_ftz_f32,
    s0_load_q_bf16_to_smem,
    s0_load_q_bf16_vec,
    s0_normalize_dsv41_kv_to_fp8,
    s0_quantize_q_to_smem,
    s0_quantize_q_vec,
    s1_qk_dsv41_source_decode,
    s1_qk_nope_block_scaled,
    s1_qk_nope_block_scaled_dsv4_h8_swap_ab,
    s1_qk_nope_block_scaled_glm_h8_swap_ab,
    s2_qk_rope_bf16,
    s2_qk_rope_bf16_glm_h8_swap_ab,
    s3_mask_and_scale,
    s3_mask_and_scale_glm_h8_swap_ab,
    s4_online_softmax,
    s4_online_softmax_glm_h8_swap_ab,
    s5_fill_sm_p_full,
    s6_xv_dsv41_source_decode,
    s6_xv_nope,
    s6_xv_nope_dsv4_h8_swap_ab,
    s6_xv_nope_glm_h8_swap_ab,
    s6b_xv_rope,
    s6b_xv_rope_h8_swap_ab,
    s7_epilogue,
)
from .decode_policy import (
    DSV4_H8_MAX_CHUNKS as _DSV4_H8_MAX_CHUNKS,
    DSV4_H16_H8_CTA_LIMIT as _DSV4_H16_H8_CTA_LIMIT,
    DSV4_H16_MIN_BW_CHUNKS as _DSV4_H16_MIN_BW_CHUNKS,
    DSV4_H16_MIN_BW_ROWS as _DSV4_H16_MIN_BW_ROWS,
    MLA_CAND_WINDOW as _CAND_WINDOW,
    MLA_CEIL_WAVES_MAX as _CEIL_WAVES_MAX,
    MLA_SM120_DSV4_H16_NATIVE_ENV as _MLA_SM120_DSV4_H16_NATIVE_ENV,
    MLA_SM120_GLM_H8_NATIVE_ENV as _MLA_SM120_GLM_H8_NATIVE_ENV,
    MLA_SM120_NUM_SPLITS_ENV as _MLA_SM120_NUM_SPLITS_ENV,
    dsv4_h16_auto as _dsv4_h16_auto,
    dsv4_spark_short_gather_num_splits as _dsv4_spark_short_gather_num_splits,
    env_dsv4_h16_native_mode as _env_dsv4_h16_native_mode,
    env_glm_h8_native_enabled as _env_glm_h8_native_enabled,
    env_num_splits_override as _env_num_splits_override,
    wave_balanced_num_splits as _wave_balanced_num_splits,
)
from .io import io_issue_gather, io_issue_gather_packed, io_issue_packed_payload
from .smem import get_unified_shared_storage_cls, make_smem_layout
from .traits import (
    ComputeMode,
    DSV41_INDEXED_SMEM_STRIDE,
    ModelType,
    ScaleFormat,
    UnifiedMLATraits,
    is_glm_model_type,
    make_unified_traits,
    resolve_unplanned_traits,
)

# natural-log of 2 (base2 <-> natural LSE conversion).
_LN2 = math.log(2.0)
_NEG_INF = float("-inf")

# BI=32 (cw32) candidate window used by DSV4.1 BF16 with 4 math warps to
# eliminate small-SM wave cliffs (BI=64 ``_CAND_WINDOW`` is imported from
# ``.decode_policy``).
_CAND_WINDOW_32 = 32

# Lock-free last-CTA-wins atomic register-direct fused merge constants.
_UNIFIED_FUSED_MERGE_MAX_SPLITS = 32
_UNIFIED_FUSED_MERGE_ARRIVE_STRIDE = 4  # 16B per (token, head_block) slot
_UNIFIED_FUSED_MERGE_DEFAULT_MIN_SLOTS = 512
_UNIFIED_SPLIT_ARRIVE_CONSTANT = "b12x.attention.mla.unified_decode.split_arrive"

# DSV4 compressed contract head dim (q_nope 448 + q_rope 64).
_DSV4_HEAD_DIM = 512
# GLM_NSA uncompressed contract head dim (q_nope 512 + q_rope 64).
_GLM_HEAD_DIM = 576
# GLM per-token packed cache record (reference.pack_mla_kv_cache_reference).
_GLM_KV_GMEM_STRIDE = 656
# DSV4 H8 packs the contiguous 576-byte data record into a 592-byte smem row.
# The 16-byte pad preserves KV_SMEM_STRIDE/4 % 32 == 20, matching the generic
# 464-byte row's bank rotation while allowing one bulk copy per candidate.
_DSV4_PACKED_SMEM_STRIDE = 592
# DSV4 contiguous data record (448 nope + 128 rope bytes) gathered per token.
_DSV4_IO_STRIDE = 576
_DSV4_PACKED_ROPE_OFFSET = 448
# ``_DSV4_H8_MAX_CHUNKS`` (130 chunks) is shared with tuning via ``.decode_policy``.


@dsl_user_op
def _exit_thread(
    *,
    loc=None,
    ip=None,
):
    """Terminate a thread after a CTA-uniform empty-split decision."""
    llvm.inline_asm(
        None,
        [],
        "exit;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


def shared_unified_split_arrive(
    device,
    *,
    min_slots: int = _UNIFIED_FUSED_MERGE_DEFAULT_MIN_SLOTS,
    like: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a device-keyed zero-initialized 1D int32 arrival counter buffer.

    Each ``(token, head_block)`` slot occupies 4 int32 elements (16 B) to avoid
    L2 atomic false sharing. The winning CTA resets its own slot to 0 before
    running the fused merge so the buffer stays zero across CUDA graph replays
    without ``cudaMemsetAsync``.

    The buffer is cached per ``(device, bucketed slot count)`` and shared across
    launches on that device. Pass an explicit ``split_arrive`` tensor for
    concurrent multi-stream launches, and prewarm before CUDA-graph capture.
    """
    from torch._subclasses.fake_tensor import FakeTensor
    from b12x._lib.device_constants import get_device_constant

    slots = max(int(min_slots), _UNIFIED_FUSED_MERGE_DEFAULT_MIN_SLOTS)
    needed = slots * _UNIFIED_FUSED_MERGE_ARRIVE_STRIDE
    if like is not None and (
        isinstance(like, FakeTensor) or getattr(like, "is_meta", False)
    ):
        return like.new_zeros((needed,), dtype=torch.int32)
    dev = torch.device(device)
    return get_device_constant(
        _UNIFIED_SPLIT_ARRIVE_CONSTANT,
        dev,
        lambda d, alloc: alloc((needed,), dtype=torch.int32, device=d).zero_(),
        key=(needed,),
    )


def _normalize_unified_split_arrive(
    split_arrive: torch.Tensor | None, min_slots: int
) -> torch.Tensor:
    needed = max(1, int(min_slots)) * _UNIFIED_FUSED_MERGE_ARRIVE_STRIDE
    if (
        split_arrive is None
        or split_arrive.ndim != 1
        or split_arrive.dtype != torch.int32
        or not split_arrive.is_contiguous()
        or int(split_arrive.numel()) < needed
    ):
        raise ValueError(
            f"UnifiedDecodeKernel fused_merge requires contiguous 1D int32 split_arrive "
            f"with >={needed} elems, got "
            f"{None if split_arrive is None else (tuple(split_arrive.shape), split_arrive.dtype, split_arrive.stride())}"
        )
    return split_arrive


def _unified_reduction_offsets(s_count: int) -> tuple[int, ...]:
    s = int(s_count)
    if s <= 1:
        return ()
    if s == 2:
        return (1,)
    if s <= 4:
        return (2, 1)
    if s <= 8:
        return (4, 2, 1)
    if s <= 16:
        return (8, 4, 2, 1)
    return (16, 8, 4, 2, 1)


@cute.jit
def _unified_split_arrive_elect_last(
    split_arrive: cute.Tensor,
    slot_idx: Int32,
    num_splits: cutlass.Constexpr,
    is_last_smem_addr: Int32,
    tid: Int32,
    *,
    math_threads: cutlass.Constexpr,
) -> Uint32:
    """Lock-free last-CTA-wins split arrival across math warps."""
    cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)
    if tid == Int32(0):
        fence_acq_rel_gpu()
        arrive_ptr = get_ptr_as_int64(
            split_arrive,
            slot_idx.to(Int64) * Int64(_UNIFIED_FUSED_MERGE_ARRIVE_STRIDE),
        )
        prev = atom_add_acq_rel_gpu_u32(arrive_ptr, Uint32(1))
        is_last = Uint32(0)
        if prev == Uint32(num_splits - 1):
            st_relaxed_gpu_u32(arrive_ptr, Uint32(0))
            is_last = Uint32(1)
        st_shared_u32(is_last_smem_addr, is_last)
    cute.arch.barrier(barrier_id=3, number_of_threads=math_threads)
    return ld_shared_u32(is_last_smem_addr)


@cute.jit
def _accum_bf16x8_v4_u32(
    acc: cute.Tensor,
    ws: Float32,
    x0: Uint32,
    x1: Uint32,
    x2: Uint32,
    x3: Uint32,
):
    """Unpack 4x packed BF16x2 words and accumulate weighted FP32 values into acc[0..7]."""
    i = 0
    for x in (x0, x1, x2, x3):
        acc[i] = acc[i] + ws * u32_as_f32(x << Uint32(16))
        acc[i + 1] = acc[i + 1] + ws * u32_as_f32(x & Uint32(0xFFFF0000))
        i += 2


@cute.jit
def _unified_fused_register_direct_sink_merge(
    mid_out: cute.Tensor,
    mid_lse: cute.Tensor,
    output: cute.Tensor,
    final_lse: cute.Tensor,
    attn_sink: cute.Tensor,
    token_idx: Int32,
    head_base: Int32,
    warp_id: Int32,
    lane: Int32,
    *,
    valid_hpb: cutlass.Constexpr,
    math_warps: cutlass.Constexpr,
    static_num_splits: cutlass.Constexpr,
    has_sink: cutlass.Constexpr,
    write_final_lse: cutlass.Constexpr,
    mid_out_stride_row: cutlass.Constexpr,
    mid_out_stride_head: cutlass.Constexpr,
    mid_out_stride_split: cutlass.Constexpr,
    mid_out_stride_dim: cutlass.Constexpr,
    mid_lse_stride_row: cutlass.Constexpr,
    mid_lse_stride_head: cutlass.Constexpr,
    mid_lse_stride_split: cutlass.Constexpr,
    output_stride_row: cutlass.Constexpr,
    output_stride_head: cutlass.Constexpr,
    output_stride_dim: cutlass.Constexpr,
    final_lse_stride_row: cutlass.Constexpr,
    final_lse_stride_head: cutlass.Constexpr,
    vector_partials: cutlass.Constexpr,
    vector_output: cutlass.Constexpr,
):
    """Register-direct fused split-KV sink-merge executed by the last-arriving CTA.

    Covers all ``valid_hpb`` heads of ``(token_idx, head_block)`` across
    ``math_warps`` (4 or 8 warps, ``D_V = 512``) using L2-coherent ``.cg``
    loads, exact base-2 LSE + optional sink folding, and optional final base-2
    LSE writeback.
    """
    s_count = int(static_num_splits)
    red_offsets = _unified_reduction_offsets(s_count)
    h_steps = (int(valid_hpb) + int(math_warps) - 1) // int(math_warps)

    tok_mid_base = token_idx.to(Int64) * Int64(mid_out_stride_row)
    tok_lse_base = token_idx.to(Int64) * Int64(mid_lse_stride_row)
    tok_out_base = token_idx.to(Int64) * Int64(output_stride_row)
    tok_flse_base = token_idx.to(Int64) * Int64(final_lse_stride_row)

    acc = cute.make_rmem_tensor((8,), Float32)

    for step in cutlass.range(h_steps, unroll=1):
        h_local = warp_id + Int32(step) * Int32(math_warps)
        head_in_bounds = h_local < Int32(valid_hpb)
        if cutlass.const_expr(int(valid_hpb) % int(math_warps) == 0):
            head_in_bounds = cutlass.Boolean(True)
        if head_in_bounds:
            head_idx = head_base + h_local
            lse_val = Float32(_NEG_INF)
            if lane < Int32(s_count):
                lse_ptr = get_ptr_as_int64(
                    mid_lse,
                    tok_lse_base
                    + head_idx.to(Int64) * Int64(mid_lse_stride_head)
                    + lane.to(Int64) * Int64(mid_lse_stride_split),
                )
                lse_val = ld_global_cg_f32(lse_ptr)

            m = lse_val
            for off in cutlass.range_constexpr(len(red_offsets)):
                m = fmax_f32(m, cute.arch.shuffle_sync_bfly(m, offset=red_offsets[off]))

            w_lane = Float32(0.0)
            if lane < Int32(s_count) and lse_val != Float32(_NEG_INF):
                w_lane = _exp2_approx_ftz_f32(lse_val - m)

            d = w_lane
            for off in cutlass.range_constexpr(len(red_offsets)):
                d = d + cute.arch.shuffle_sync_bfly(d, offset=red_offsets[off])

            scale = Float32(0.0)
            final_lse_val = Float32(_NEG_INF)
            if d != Float32(0.0):
                if cutlass.const_expr(has_sink):
                    sink_m = Float32(attn_sink[head_idx]) * Float32(LOG2_E)
                    new_m = fmax_f32(m, sink_m)
                    prev_scale = _exp2_approx_ftz_f32(m - new_m)
                    sink_scale = _exp2_approx_ftz_f32(sink_m - new_m)
                    denom = d * prev_scale + sink_scale
                    scale = prev_scale * cute.arch.rcp_approx(denom)
                    if cutlass.const_expr(write_final_lse):
                        final_lse_val = new_m + _log2_approx_ftz_f32(denom)
                else:
                    scale = cute.arch.rcp_approx(d)
                    if cutlass.const_expr(write_final_lse):
                        final_lse_val = m + _log2_approx_ftz_f32(d)
            elif cutlass.const_expr(write_final_lse and has_sink):
                final_lse_val = Float32(attn_sink[head_idx]) * Float32(LOG2_E)

            if cutlass.const_expr(write_final_lse):
                if lane == Int32(0):
                    flse_ptr = get_ptr_as_int64(
                        final_lse,
                        tok_flse_base
                        + head_idx.to(Int64) * Int64(final_lse_stride_head),
                    )
                    st_global_f32(flse_ptr, final_lse_val)

            w_norm = Float32(0.0)
            if lane < Int32(s_count):
                w_norm = w_lane * scale

            head_mid_base = tok_mid_base + head_idx.to(Int64) * Int64(
                mid_out_stride_head
            )
            head_out_base = tok_out_base + head_idx.to(Int64) * Int64(
                output_stride_head
            )

            # Two-pass D_V=512 (256 dims/pass) halves live accumulators (8 vs 16
            # FP32 regs) and issues up to 4 splits of 128-bit .cg loads in flight
            # per warp to hide L2 latency on 4-warp cw32 and 8-warp cw64 CTAs.
            for half in cutlass.range_constexpr(2):
                dim_off = lane * Int32(8) + Int32(half * 256)
                for i in cutlass.range_constexpr(8):
                    acc[i] = Float32(0.0)

                if cutlass.const_expr(vector_partials):
                    mid_dim_base = head_mid_base + dim_off.to(Int64)
                    n_quads = s_count // 4
                    rem_start = n_quads * 4
                    if cutlass.const_expr(n_quads > 0):
                        for q in cutlass.range(n_quads, unroll=1):
                            s0 = Int32(q) * Int32(4)
                            ws0 = cute.arch.shuffle_sync(w_norm, s0)
                            ws1 = cute.arch.shuffle_sync(w_norm, s0 + Int32(1))
                            ws2 = cute.arch.shuffle_sync(w_norm, s0 + Int32(2))
                            ws3 = cute.arch.shuffle_sync(w_norm, s0 + Int32(3))
                            if (
                                ws0 != Float32(0.0)
                                and ws1 != Float32(0.0)
                                and ws2 != Float32(0.0)
                                and ws3 != Float32(0.0)
                            ):
                                b0 = mid_dim_base + s0.to(Int64) * Int64(
                                    mid_out_stride_split
                                )
                                p0 = get_ptr_as_int64(mid_out, b0)
                                p1 = get_ptr_as_int64(
                                    mid_out, b0 + Int64(mid_out_stride_split)
                                )
                                p2 = get_ptr_as_int64(
                                    mid_out, b0 + Int64(2 * mid_out_stride_split)
                                )
                                p3 = get_ptr_as_int64(
                                    mid_out, b0 + Int64(3 * mid_out_stride_split)
                                )
                                a0, a1, a2, a3 = ld_global_cg_v4_u32(p0)
                                b_0, b_1, b_2, b_3 = ld_global_cg_v4_u32(p1)
                                c0, c1, c2, c3 = ld_global_cg_v4_u32(p2)
                                d0, d1, d2, d3 = ld_global_cg_v4_u32(p3)
                                _accum_bf16x8_v4_u32(acc, ws0, a0, a1, a2, a3)
                                _accum_bf16x8_v4_u32(acc, ws1, b_0, b_1, b_2, b_3)
                                _accum_bf16x8_v4_u32(acc, ws2, c0, c1, c2, c3)
                                _accum_bf16x8_v4_u32(acc, ws3, d0, d1, d2, d3)
                            else:
                                for sub in cutlass.range(4, unroll=1):
                                    ss = s0 + Int32(sub)
                                    ws = cute.arch.shuffle_sync(w_norm, ss)
                                    if ws != Float32(0.0):
                                        src = get_ptr_as_int64(
                                            mid_out,
                                            mid_dim_base
                                            + ss.to(Int64)
                                            * Int64(mid_out_stride_split),
                                        )
                                        x0, x1, x2, x3 = ld_global_cg_v4_u32(src)
                                        _accum_bf16x8_v4_u32(acc, ws, x0, x1, x2, x3)
                    rem = s_count - rem_start
                    if cutlass.const_expr(rem >= 2):
                        s0 = Int32(rem_start)
                        ws0 = cute.arch.shuffle_sync(w_norm, s0)
                        ws1 = cute.arch.shuffle_sync(w_norm, s0 + Int32(1))
                        if ws0 != Float32(0.0) and ws1 != Float32(0.0):
                            b0 = mid_dim_base + Int64(rem_start * mid_out_stride_split)
                            a0, a1, a2, a3 = ld_global_cg_v4_u32(
                                get_ptr_as_int64(mid_out, b0)
                            )
                            b_0, b_1, b_2, b_3 = ld_global_cg_v4_u32(
                                get_ptr_as_int64(
                                    mid_out, b0 + Int64(mid_out_stride_split)
                                )
                            )
                            _accum_bf16x8_v4_u32(acc, ws0, a0, a1, a2, a3)
                            _accum_bf16x8_v4_u32(acc, ws1, b_0, b_1, b_2, b_3)
                        else:
                            for sub in cutlass.range(2, unroll=1):
                                ss = s0 + Int32(sub)
                                ws = cute.arch.shuffle_sync(w_norm, ss)
                                if ws != Float32(0.0):
                                    src = get_ptr_as_int64(
                                        mid_out,
                                        mid_dim_base
                                        + ss.to(Int64) * Int64(mid_out_stride_split),
                                    )
                                    x0, x1, x2, x3 = ld_global_cg_v4_u32(src)
                                    _accum_bf16x8_v4_u32(acc, ws, x0, x1, x2, x3)
                    if cutlass.const_expr((rem % 2) == 1):
                        s_last = Int32(s_count - 1)
                        ws = cute.arch.shuffle_sync(w_norm, s_last)
                        if ws != Float32(0.0):
                            src = get_ptr_as_int64(
                                mid_out,
                                mid_dim_base
                                + Int64((s_count - 1) * mid_out_stride_split),
                            )
                            x0, x1, x2, x3 = ld_global_cg_v4_u32(src)
                            _accum_bf16x8_v4_u32(acc, ws, x0, x1, x2, x3)
                else:
                    for s in cutlass.range(s_count, unroll=1):
                        ws = cute.arch.shuffle_sync(w_norm, Int32(s))
                        if ws != Float32(0.0):
                            split_base = head_mid_base + Int32(s).to(Int64) * Int64(
                                mid_out_stride_split
                            )
                            for i in cutlass.range_constexpr(8):
                                p = get_ptr_as_int64(
                                    mid_out,
                                    split_base
                                    + (dim_off + Int32(i)).to(Int64)
                                    * Int64(mid_out_stride_dim),
                                )
                                acc[i] = acc[i] + ws * u32_as_f32(
                                    ld_global_cg_u16(p) << Uint32(16)
                                )

                if cutlass.const_expr(vector_output):
                    dst = get_ptr_as_int64(output, head_out_base + dim_off.to(Int64))
                    store_v4_bf16x2(
                        dst,
                        acc[0],
                        acc[1],
                        acc[2],
                        acc[3],
                        acc[4],
                        acc[5],
                        acc[6],
                        acc[7],
                    )
                else:
                    for i in cutlass.range_constexpr(8):
                        elem = head_out_base + (dim_off + Int32(i)).to(Int64) * Int64(
                            output_stride_dim
                        )
                        cute.make_tensor(
                            output.iterator + elem,
                            cute.make_layout((1,), stride=(1,)),
                        )[Int32(0)] = acc[i].to(output.element_type)


# Observability: the most recent decode split plan (read by benchmarks / the
# P9c AutoTuner sweep to report num_splits_used). Pure side-channel -- does NOT
# affect numerics or the launch. Keys are informational.
LAST_DECODE_PLAN: dict = {}


# ---------------------------------------------------------------------------
# Split-K planning. Reuse the compressed planner's chunk-count idiom but pin the
# per-split chunk granularity to the kernel's BI=64 window so split boundaries
# land on chunk boundaries (a candidate is processed by exactly one split ->
# multi-split is numerically identical to single-split).
# ---------------------------------------------------------------------------
def plan_unified_decode_splits(
    *,
    topk: int,
    max_chunks: int,
    forced_num_splits: int | None = None,
    num_tokens: int = 1,
    h_blocks: int = 1,
    sm_count: int | None = None,
    extra_topk: int = 0,
    preferred_num_splits: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(num_chunks, num_splits, chunks_per_split)``.

    ``num_chunks = ceil(topk / BI) + ceil(extra_topk / BI)`` is the number of
    BI=64 candidate windows spanning BOTH the main and the EXTRA cache sections
    (DSV4 dual-cache; ``extra_topk=0`` reduces to the single-cache main count).
    ``num_splits`` is chosen by replicating FlashInfer's decode launch tuning:
    FlashInfer splits MAXIMALLY (one block per KV chunk) then wave-balances via a
    chunks_per_block heuristic to an ACTIVE block count
    ``num_splits_eff = ceil(num_chunks / cpb*)``. Our CTA owns a chunk-RANGE, so
    OUR ``num_splits`` directly IS that active count -- we port the same
    CEIL_WAVES_MAX=3 tail-gap search (see ``_wave_balanced_num_splits``).

    Override precedence (highest first):
      1. ``forced_num_splits`` (explicit caller arg -- multi-split numeric checks).
      2. ``B12X_MLA_SM120_NUM_SPLITS`` env (>=1 pins; <=0/unset -> heuristic).
      3. ``preferred_num_splits`` (shape-only hardware policy, when provided).
      4. The FlashInfer-ported wave-balanced heuristic (needs ``sm_count``;
         falls back to 1 if ``sm_count`` is unavailable).

    ``num_splits`` is clamped to ``[1, num_chunks]`` and to ``max_chunks`` (the
    workspace mid_out/mid_lse split capacity).
    """
    # ZERO-WIDTH MAIN (DSV4 dual-cache, all KV in the EXTRA cache): topk==0 means
    # NO main chunks -- the main section is elided and the decode attends ONLY the
    # extra chunks. Keep ceil(0/BI)==0 here (do NOT floor topk to 1, which would
    # fabricate a phantom main chunk that the num_main_chunks==0 dispatch would
    # then mis-route as an over-allocated extra chunk). The single-cache /
    # no-extra empty decode is still protected by the num_chunks>=1 floor below.
    topk = max(int(topk), 0)
    extra_topk = max(int(extra_topk), 0)
    # num_chunks spans main + extra sections (FlashInfer num_splits = ceil(topk/BI)
    # + ceil(extra_topk/BI)); the wave-balance heuristic then picks the active
    # block count over the COMBINED chunk count. Floored to >=1 so a fully-empty
    # decode (topk==0 and extra_topk==0) still launches one (masked) chunk.
    num_chunks = max(
        1,
        (topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        + ((extra_topk + _CAND_WINDOW - 1) // _CAND_WINDOW),
    )

    if forced_num_splits is not None:
        num_splits = max(1, int(forced_num_splits))
    else:
        env_override = _env_num_splits_override()
        if env_override > 0:
            num_splits = env_override
        elif preferred_num_splits is not None:
            num_splits = max(1, int(preferred_num_splits))
        elif sm_count and sm_count > 0:
            num_splits = _wave_balanced_num_splits(
                num_chunks=num_chunks,
                per_token_head=max(1, int(num_tokens)) * max(1, int(h_blocks)),
                sm_count=int(sm_count),
            )
        else:
            num_splits = 1

    num_splits = min(num_splits, num_chunks, max(1, int(max_chunks)))
    chunks_per_split = (num_chunks + num_splits - 1) // num_splits
    return num_chunks, num_splits, chunks_per_split


def should_use_unified_fused_merge(
    *,
    model_type: int,
    num_splits: int,
    direct_output: bool,
    return_lse: bool,
    cand_window: int = _CAND_WINDOW,
    forced_num_splits: int | None = None,
    sm_count: int | None = None,
) -> bool:
    """Default policy for last-CTA-wins atomic fused sink-merge on ``UnifiedDecodeKernel``.

    Coalesced S7 partial writeback plus parallel ``SparseMLASplitDecodeSinkMerge``
    outperforms single-CTA atomic merge across ``S=2..32`` on small-SM GPUs
    (48-SM GB10), and >64-SM auto-selection requires hardware-specific validation
    across all model and head geometries. Default selection therefore returns
    ``False``; callers can opt in explicitly via ``fused_merge=True`` for
    ``2 <= num_splits <= 32``.
    """
    del (
        model_type,
        num_splits,
        direct_output,
        return_lse,
        cand_window,
        forced_num_splits,
        sm_count,
    )
    return False


def plan_unified_cw32_splits(
    *,
    model_type: int,
    native_dsv41_fp8: bool,
    native_dsv41_h24: bool,
    topk: int,
    extra_topk: int,
    has_extra: bool,
    max_chunks: int,
    num_tokens: int,
    h_blocks: int,
    sm_count: int | None,
    cw64_splits: int,
    cw64_cps: int,
    forced_num_splits: int | None = None,
    return_lse: bool = False,
    cand_window_override: int | None = None,
    kv_bufs_override: int | None = None,
) -> tuple[int, int, int, int, int, bool]:
    """Select BI=32 (cw32) split-KV wave-balanced geometry for DSV4.1 BF16.

    Returns ``(cand_window, kv_bufs, num_chunks, num_splits, chunks_per_split, balanced_splits)``.

    On small-SM Blackwell GPUs (<= 64 SMs, e.g., GB10 48-SM Spark), BI=64
    consumes 97 KiB SMEM (1 CTA/SM) and has only 10 chunks for SWA=128 +
    Indexed=512, collapsing from S=10 (40/48 SMs, 1 chunk/CTA) at M=4 to S=5
    (25-35/48 SMs, 2 chunks/CTA) at M=5..7. BI=32 (20 chunks, 4 math warps +
    1 IO warp) fills idle SMs in one wave with balanced tail-weighted split
    bounds so heavier SWA prefix splits take ``floor(chunks / S)`` chunks and
    lighter NVFP4 tail splits absorb ``ceil(chunks / S)`` chunks.
    """
    topk_i = max(int(topk), 0)
    extra_i = max(int(extra_topk), 0) if has_extra else 0
    cw64_chunks = max(
        1,
        (topk_i + _CAND_WINDOW - 1) // _CAND_WINDOW
        + ((extra_i + _CAND_WINDOW - 1) // _CAND_WINDOW if has_extra else 0),
    )
    dsv41_bf16 = (
        int(model_type) == int(ModelType.DSV41)
        and not bool(native_dsv41_fp8)
        and not bool(native_dsv41_h24)
    )
    if kv_bufs_override is not None and int(kv_bufs_override) not in (1, 2):
        raise ValueError(f"kv_bufs must be 1 or 2, got {int(kv_bufs_override)}")
    bufs_req = 2 if kv_bufs_override is None else int(kv_bufs_override)

    def _cw64_plan() -> tuple[int, int, int, int, int, bool]:
        if bufs_req == 1:
            raise ValueError(
                "kv_bufs=1 is only supported with cand_window=32 (DSV4.1 BF16)"
            )
        return _CAND_WINDOW, 2, cw64_chunks, int(cw64_splits), int(cw64_cps), False

    if cand_window_override is not None:
        cw = int(cand_window_override)
        if cw not in (_CAND_WINDOW, _CAND_WINDOW_32):
            raise ValueError(
                f"UnifiedDecodeKernel cand_window must be {_CAND_WINDOW} or {_CAND_WINDOW_32}, got {cw}"
            )
        if cw == _CAND_WINDOW:
            return _cw64_plan()
        if not dsv41_bf16:
            raise ValueError(
                "BI=32 (cw32) is only supported for DSV4.1 BF16 UnifiedDecodeKernel"
            )
        cw32_main = (topk_i + _CAND_WINDOW_32 - 1) // _CAND_WINDOW_32
        cw32_extra = (
            (extra_i + _CAND_WINDOW_32 - 1) // _CAND_WINDOW_32 if has_extra else 0
        )
        cw32_chunks = max(1, cw32_main + cw32_extra)
        per_token_head = max(1, int(num_tokens)) * max(1, int(h_blocks))
        if forced_num_splits is not None:
            cw32_splits = max(1, int(forced_num_splits))
        elif sm_count and int(sm_count) > 0:
            wave_cap = int(sm_count) * (2 if bufs_req == 1 else 1)
            cw32_splits = max(1, wave_cap // per_token_head)
        else:
            cw32_splits = int(cw64_splits)
        cw32_splits = min(
            cw32_splits,
            cw32_chunks,
            max(1, int(max_chunks)),
            _UNIFIED_FUSED_MERGE_MAX_SPLITS,
        )
        cw32_cps = (cw32_chunks + cw32_splits - 1) // cw32_splits
        balanced = cw32_splits >= 2 and (cw32_chunks % cw32_splits) != 0
        return _CAND_WINDOW_32, bufs_req, cw32_chunks, cw32_splits, cw32_cps, balanced

    # Auto cw32 selection for small-SM GPUs (<= 64 SMs, e.g., 48-SM GB10 and
    # 34-SM RTX PRO 2000):
    # - Multi-chunk BI=64 cliffs (cw64_cps >= 2 with idle SMs).
    # - Small-batch dual-cache single-chunk decode (cw64_cps == 1, cw64_chunks >= 4,
    #   and BI=64 fills <= half of SMs -> cw32 halves KV/CTA).
    if (
        not dsv41_bf16
        or forced_num_splits is not None
        or _env_num_splits_override() > 0
        or return_lse
        or sm_count is None
        or not (0 < int(sm_count) <= 64)
    ):
        return _cw64_plan()

    per_token_head = max(1, int(num_tokens)) * max(1, int(h_blocks))
    sm_i = int(sm_count)
    cw64_active = per_token_head * int(cw64_splits)
    if int(cw64_cps) < 2:
        if not (has_extra and cw64_chunks >= 4 and cw64_active <= sm_i // 2):
            return _cw64_plan()
    elif cw64_active >= sm_i:
        return _cw64_plan()

    cw32_main = (topk_i + _CAND_WINDOW_32 - 1) // _CAND_WINDOW_32
    cw32_extra = (extra_i + _CAND_WINDOW_32 - 1) // _CAND_WINDOW_32 if has_extra else 0
    cw32_chunks = max(1, cw32_main + cw32_extra)
    # Default auto mode uses double-buffered kv_bufs=2 (1 CTA/SM, 57.4 KiB SMEM)
    # unless kv_bufs_override selects 1 (2 CTAs/SM, 39.9 KiB SMEM).
    wave_cap = sm_i * (2 if bufs_req == 1 else 1)
    cw32_splits = min(
        max(1, wave_cap // per_token_head),
        cw32_chunks,
        max(1, int(max_chunks)),
        _UNIFIED_FUSED_MERGE_MAX_SPLITS,
    )
    cw32_cps = (cw32_chunks + cw32_splits - 1) // cw32_splits
    # Require strictly more splits AND strictly lower peak tokens/CTA than BI=64
    # (or equal peak tokens with balanced SWA prefix strictly smaller than BI=64).
    if cw32_splits <= int(cw64_splits):
        return _cw64_plan()
    cw32_min_chunks = cw32_chunks // cw32_splits
    if cw32_cps * _CAND_WINDOW_32 > int(cw64_cps) * _CAND_WINDOW:
        return _cw64_plan()
    if (
        cw32_cps * _CAND_WINDOW_32 == int(cw64_cps) * _CAND_WINDOW
        and cw32_min_chunks * _CAND_WINDOW_32 >= int(cw64_cps) * _CAND_WINDOW
    ):
        return _cw64_plan()
    balanced = cw32_splits >= 2 and (cw32_chunks % cw32_splits) != 0
    return _CAND_WINDOW_32, bufs_req, cw32_chunks, cw32_splits, cw32_cps, balanced


class UnifiedDecodeKernel:
    """Warp-specialized sparse-MLA decode with split-K partial writeback.

    Grid = (num_tokens, H_BLOCKS, num_splits). Each CTA owns one query token, one
    HPB=16-head block, and one chunk-range slice (split). The generic path uses
    8 math warps plus one IO warp; native DSV4 H16 uses two IO warps, while the
    native GLM and DSV4 H8 paths use 4 math warps plus one IO warp. Math consumes
    the double-buffered KV gathered with
    cp.async.bulk and mbarriers (io.py), then runs S0-S6b over the split's chunks
    and S7 writes this split's NORMALIZED partial O + base-2 LSE into mid_out /
    mid_lse in the exact split.py merge convention.
    """

    def __init__(
        self,
        traits,
        layout,
        page_block_size,
        chunks_per_split,
        h_blocks,
        num_splits,
        num_heads,
        q_head_dim,
        topk,
        extra_topk,
        q_stride,
        swa_indices_stride0,
        extra_indices_stride0,
        mid_out_stride,
        mid_lse_stride,
        has_extra=False,
        pbs_extra=1,
        valid_hpb=None,
        head_block_offset=0,
        per_token_len=False,
        native_glm_h8=False,
        native_dsv4_h8=False,
        native_dsv4_h16=False,
        native_dsv41_fp8=False,
        vector_q=False,
        direct_output=False,
        fused_merge=False,
        output_stride=(0, 0, 1),
        final_lse_stride=(0, 1),
        total_h_blocks=1,
        balanced_splits=False,
        total_chunks=0,
        min_blocks_per_mp=1,
        has_attn_sink=False,
        write_lse=True,
        use_pdl=False,
        mid_out_aligned_16=True,
        final_out_aligned_16=True,
    ):
        self.traits = traits
        self.layout = layout
        self.page_block_size = int(page_block_size)
        self.chunks_per_split = int(chunks_per_split)
        self.h_blocks = int(h_blocks)
        self.num_splits = int(num_splits)
        self.num_heads = int(num_heads)
        self.q_head_dim = int(q_head_dim)
        self.topk = int(topk)
        self.extra_topk = int(extra_topk)
        self.q_stride_row = int(q_stride[0])
        self.q_stride_head = int(q_stride[1])
        self.q_stride_dim = int(q_stride[2])
        self.swa_indices_stride_row = int(swa_indices_stride0)
        self.extra_indices_stride_row = int(extra_indices_stride0)
        self.mid_out_stride_row = int(mid_out_stride[0])
        self.mid_out_stride_head = int(mid_out_stride[1])
        self.mid_out_stride_split = int(mid_out_stride[2])
        self.mid_out_stride_dim = int(mid_out_stride[3])
        self.mid_lse_stride_row = int(mid_lse_stride[0])
        self.mid_lse_stride_head = int(mid_lse_stride[1])
        self.mid_lse_stride_split = int(mid_lse_stride[2])
        # DSV4 dual-cache (P7c). When False the extra-section code is const_expr-
        # elided -> no-extra DSV4 / GLM PTX byte-identical.
        self.has_extra = bool(has_extra)
        self.pbs_extra = int(pbs_extra)
        # P10b multi-token per-token topk_length. When False the section_len /
        # extra_section_len are uniform Int32 scalars (the byte-identical base /
        # uniform-length path; the per-token length tensors never enter the device
        # entry). When True a per-token int32 length tensor is read in-kernel at
        # t=blockIdx.x and clamped to [0, topk] -> the per-CTA section bound. The
        # launcher routes here ONLY for a genuinely-mixed-length multi-token batch
        # (a uniform batch collapses to the scalar path -> PTX byte-identical).
        self.per_token_len = bool(per_token_len)
        self.native_glm_h8 = bool(native_glm_h8)
        self.native_dsv4_h8 = bool(native_dsv4_h8)
        # V4 uses two H8 groups per H16 CTA; V4.1 schedules independent H8 CTAs.
        self.native_dsv4_h16 = bool(native_dsv4_h16)
        self.native_dsv41_fp8 = bool(native_dsv41_fp8)
        self.native_h16 = self.native_dsv4_h16 or (
            self.native_dsv41_fp8 and int(valid_hpb) == 16
        )
        self.native_h8 = (
            self.native_glm_h8
            or self.native_dsv4_h8
            or (self.native_dsv41_fp8 and int(valid_hpb) <= 8)
        )
        # V4.1 retains its own tagged producer, not V4's packed cache aliases.
        self.packed_glm_next = bool(
            int(traits.model_type) == int(ModelType.GLM_NEXT)
            and int(traits.scale_format) == int(ScaleFormat.ARBITRARY_FP32)
            and not self.native_dsv4_h16
        )
        # The 16-head GLM_NSA arm stages the contiguous 656-byte record at the
        # 656-byte stride across the adjacent kv_fp8 and kv_rope regions (the
        # same aliasing the eight-head GLM arm uses), so it can share the
        # packed producer; its QK/PV stages read K, scales, and RoPE at that
        # stride.
        self.packed_glm_generic = bool(
            int(traits.model_type) == int(ModelType.GLM_NSA)
            and int(traits.scale_format) == int(ScaleFormat.ARBITRARY_FP32)
            and not self.native_glm_h8
        )
        self.packed_io = (
            self.native_glm_h8
            or self.native_dsv4_h8
            or self.packed_glm_next
            or self.packed_glm_generic
        )
        # First-chunk copies may be issued before the per-token length is
        # known only when the first active chunk is fixed (no extra section).
        self.speculative_first_chunk = self.packed_io and not bool(has_extra)
        # Global bytes per candidate record copied by the packed producer.
        if self.packed_glm_next:
            self.packed_record_bytes = int(traits.kv_gmem_stride)
        elif self.native_glm_h8 or self.packed_glm_generic:
            self.packed_record_bytes = _GLM_KV_GMEM_STRIDE
        else:
            self.packed_record_bytes = _DSV4_IO_STRIDE
        # Sixteen-byte Q staging: s0_quantize_q_vec for FP8 Q paths and
        # s0_load_q_bf16_vec for NVFP4/DSV4.1 BF16 Q paths (matching #142's
        # 128-bit Q load instead of scalar BF16->FP32->BF16 element staging).
        # Requires 16-byte-aligned unit-stride q rows; native H16 and DSV4.1
        # FP8 (which emits packed_q_scale_words) keep their own Q staging.
        self.vector_q_bf16 = bool(
            vector_q
            and not self.native_h16
            and not self.native_dsv41_fp8
            and int(traits.scale_format) == int(ScaleFormat.NVFP4_E4M3)
        )
        self.vector_q = bool(
            vector_q
            and not self.native_h16
            and (
                int(traits.scale_format) != int(ScaleFormat.NVFP4_E4M3)
                or self.vector_q_bf16
            )
        )
        self.direct_output = bool(direct_output)
        self.fused_merge = bool(fused_merge)
        if self.direct_output and self.fused_merge:
            raise ValueError(
                "UnifiedDecodeKernel cannot enable both direct_output and fused_merge"
            )
        if self.fused_merge and not (
            2 <= self.num_splits <= _UNIFIED_FUSED_MERGE_MAX_SPLITS
        ):
            raise ValueError(
                "UnifiedDecodeKernel fused_merge requires "
                f"2 <= num_splits <= {_UNIFIED_FUSED_MERGE_MAX_SPLITS}, "
                f"got {self.num_splits}"
            )
        if self.fused_merge and int(traits.d_v) != 512:
            raise ValueError(
                f"UnifiedDecodeKernel fused_merge requires d_v == 512, got {traits.d_v}"
            )
        self.mid_out_aligned_16 = bool(mid_out_aligned_16)
        self.final_out_aligned_16 = bool(final_out_aligned_16)
        self.has_attn_sink = bool(
            (self.direct_output or self.fused_merge) and has_attn_sink
        )
        self.write_final_lse = bool(self.fused_merge and write_lse)
        self.write_lse = bool((not self.direct_output) or write_lse)
        self.output_stride_row = int(output_stride[0])
        self.output_stride_head = int(output_stride[1])
        self.output_stride_dim = int(output_stride[2])
        self.final_lse_stride_row = int(final_lse_stride[0])
        self.final_lse_stride_head = int(final_lse_stride[1])
        self.total_h_blocks = max(1, int(total_h_blocks))
        self.balanced_splits = bool(balanced_splits)
        self.total_chunks = int(total_chunks)
        if self.balanced_splits and self.total_chunks <= 0:
            raise ValueError(
                "UnifiedDecodeKernel balanced_splits requires total_chunks > 0"
            )
        self.min_blocks_per_mp = max(1, int(min_blocks_per_mp))
        self.use_pdl = bool(use_pdl)
        self.vector_q_hpb = 8 if self.native_h8 else int(traits.hpb)
        if self.native_dsv4_h8 or self.native_dsv4_h16:
            packed_span = int(layout.kv_bufs) * int(
                traits.bi
            ) * _DSV4_PACKED_SMEM_STRIDE + int(layout.kv_bufs) * int(
                layout.kv_sc_buf_bytes
            )
            available_span = int(layout.mbar_off) - int(layout.kv_fp8_off)
            if packed_span > available_span:
                raise ValueError(
                    "DSV4 H8 packed KV stage exceeds its shared-memory alias: "
                    f"need {packed_span} bytes, have {available_span}"
                )
        # VALID_HPB (small-TP / non-multiple-of-16 head shards). Upstream
        # VALID_HPB=min(NUM_HEADS,HPB) (decode_dsv4_kernel.cuh:152): the kernel
        # computes a FULL HPB=16 tile with zero-Q padding then gates output/LSE
        # writes to valid_hpb rows. ``valid_hpb`` is a const_expr (s0/s4/s7 gate on
        # it). When valid_hpb == t.hpb (the FULL-block default) the s0/s4/s7 calls
        # pass the IDENTICAL constexpr value as the pre-P10 kernel, so the
        # full-block trace + PTX stay byte-identical. A REMAINDER block (heads not
        # a multiple of 16) is launched as a SEPARATE 1-block grid with
        # valid_hpb=remainder and head_block_offset shifting head_base to the
        # tail head range.
        self.valid_hpb = int(valid_hpb) if valid_hpb is not None else int(traits.hpb)
        # head_base computation is byte-identical to the pre-P10 kernel.
        self.head_block_offset = int(head_block_offset)
        self.math_threads = int(traits.math_threads)
        self.block_threads = 320 if self.native_h16 else int(traits.block_threads)
        self.io_threads = self.block_threads - self.math_threads

    @cute.jit
    def __call__(
        self,
        q_all: cute.Tensor,  # (rows, heads, D_QK) bf16
        kv_cache_u8: cute.Tensor,  # flat (pages*page_nbytes,) u8 (MAIN cache)
        swa_indices: cute.Tensor,  # (rows, topk) int32 (MAIN indices)
        mid_out: cute.Tensor,  # (rows, heads, splits, D_V) bf16 partials or direct out
        mid_lse: cute.Tensor,  # (rows, heads, splits) f32 base-2 LSE
        sm_scale_log2: Float32,
        latent_scale: Float32,
        section_len: Int32,  # MAIN per-row valid topk length
        stride_kv_block: Int64,  # MAIN per-block byte stride
        attn_sink: cute.Tensor,  # (heads,) f32 natural-log sink (direct_output/fused_merge)
        final_out: cute.Tensor,  # (rows, heads, D_V) bf16 final output (fused_merge only)
        final_lse: cute.Tensor,  # (rows, heads) f32 final base-2 LSE (fused_merge only)
        split_arrive: cute.Tensor,  # 1D int32 arrival counters (fused_merge only)
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        # SINGLE-CACHE entry: the deployed eight data args plus the runtime
        # latent_scale (and stream). The dispatcher selects this (func=kernel ->
        # __call__) when has_extra=False; extra-section args never enter it.
        self.kernel(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            section_len,
            stride_kv_block,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
        ).launch(
            grid=(num_tokens, self.h_blocks, self.num_splits),
            block=[self.block_threads, 1, 1],
            # The unified DSV4/GLM decode layouts consume 93--101 KiB of
            # shared memory, so only one CTA can reside on an SM120 SM.  Make
            # that existing resource contract visible to ptxas so it need not
            # target artificial multi-CTA register occupancy. Single-buffered
            # BI=32 uses ~40 KiB and sets min_blocks_per_mp=2.
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_extra(
        self,
        q_all: cute.Tensor,  # (rows, heads, D_QK) bf16
        kv_cache_u8: cute.Tensor,  # flat (pages*page_nbytes,) u8 (MAIN cache)
        swa_indices: cute.Tensor,  # (rows, topk) int32 (MAIN indices)
        mid_out: cute.Tensor,  # (rows, heads, splits, D_V) bf16 partials or direct out
        mid_lse: cute.Tensor,  # (rows, heads, splits) f32 base-2 LSE
        sm_scale_log2: Float32,
        latent_scale: Float32,
        section_len: Int32,  # MAIN per-row valid topk length
        stride_kv_block: Int64,  # MAIN per-block byte stride
        extra_kv_cache_u8: cute.Tensor,  # flat u8 EXTRA cache (DSV4 dual-cache)
        extra_indices: cute.Tensor,  # (rows, extra_topk) int32
        extra_section_len: Int32,  # EXTRA per-row valid length
        num_main_chunks: Int32,  # ceil(main_len/BI); chunks >= this read the EXTRA cache
        stride_extra_kv_block: Int64,  # EXTRA per-block byte stride
        attn_sink: cute.Tensor,  # (heads,) f32 natural-log sink (direct_output/fused_merge)
        final_out: cute.Tensor,  # (rows, heads, D_V) bf16 final output (fused_merge only)
        final_lse: cute.Tensor,  # (rows, heads) f32 final base-2 LSE (fused_merge only)
        split_arrive: cute.Tensor,  # 1D int32 arrival counters (fused_merge only)
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        # DUAL-CACHE entry (DSV4 P7c): the dispatcher selects this (func=
        # kernel.call_extra) only when has_extra=True, so its DISTINCT mangled name
        # never collides with the single-cache __call__. It launches
        # the @cute.kernel (self.kernel_extra), which shares the body via
        # _kernel_body(has_extra=True).
        self.kernel_extra(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            section_len,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_section_len,
            num_main_chunks,
            stride_extra_kv_block,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
        ).launch(
            grid=(num_tokens, self.h_blocks, self.num_splits),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_pertok(
        self,
        q_all: cute.Tensor,  # (rows, heads, D_QK) bf16
        kv_cache_u8: cute.Tensor,  # flat (pages*page_nbytes,) u8 (MAIN cache)
        swa_indices: cute.Tensor,  # (rows, topk) int32 (MAIN indices)
        mid_out: cute.Tensor,  # (rows, heads, splits, D_V) bf16 partials or direct out
        mid_lse: cute.Tensor,  # (rows, heads, splits) f32 base-2 LSE
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,  # (rows,) int32 per-token MAIN valid length
        stride_kv_block: Int64,  # MAIN per-block byte stride
        attn_sink: cute.Tensor,  # (heads,) f32 natural-log sink (direct_output/fused_merge)
        final_out: cute.Tensor,  # (rows, heads, D_V) bf16 final output (fused_merge only)
        final_lse: cute.Tensor,  # (rows, heads) f32 final base-2 LSE (fused_merge only)
        split_arrive: cute.Tensor,  # 1D int32 arrival counters (fused_merge only)
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        # SINGLE-CACHE PER-TOKEN entry (P10b multi-token mixed-length): a DISTINCT
        # mangled name (the topk_length tensor replaces the section_len scalar) so
        # it never collides with the byte-identical uniform-length __call__. Each
        # CTA reads section_len = clamp(topk_length[blockIdx.x], 0, topk) -> the
        # per-token section bound; over-allocated chunks for short tokens are fully
        # masked (idx<0 + section bound) so their partials are -inf and the merge
        # ignores them.
        self.kernel_pertok(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
        ).launch(
            grid=(num_tokens, self.h_blocks, self.num_splits),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_extra_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,  # (rows,) int32 per-token MAIN valid length
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,  # (rows,) int32 per-token EXTRA valid length
        num_main_chunks: Int32,  # ceil(MAX main_len/BI); chunks >= this read EXTRA
        stride_extra_kv_block: Int64,
        attn_sink: cute.Tensor,  # (heads,) f32 natural-log sink (direct_output/fused_merge)
        final_out: cute.Tensor,  # (rows, heads, D_V) bf16 final output (fused_merge only)
        final_lse: cute.Tensor,  # (rows, heads) f32 final base-2 LSE (fused_merge only)
        split_arrive: cute.Tensor,  # 1D int32 arrival counters (fused_merge only)
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        # DUAL-CACHE PER-TOKEN entry (P10b): both the MAIN and EXTRA section lengths
        # are read per-token (topk_length / extra_topk_length at t=blockIdx.x). The
        # main/extra chunk split (num_main_chunks) stays UNIFORM (workspace geometry
        # over the MAX topk); per-token clamping zeroes the over-allocated chunks.
        self.kernel_extra_pertok(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
        ).launch(
            grid=(num_tokens, self.h_blocks, self.num_splits),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def call_mapped_extra_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,  # (rows,) int32 per-token MAIN valid length
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,  # (rows,) int32 per-token EXTRA valid length
        num_main_chunks: Int32,  # ceil(MAX main_len/BI); chunks >= this read EXTRA
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        attn_sink: cute.Tensor,  # (heads,) f32 natural-log sink (direct_output/fused_merge)
        final_out: cute.Tensor,  # (rows, heads, D_V) bf16 final output (fused_merge only)
        final_lse: cute.Tensor,  # (rows, heads) f32 final base-2 LSE (fused_merge only)
        split_arrive: cute.Tensor,  # 1D int32 arrival counters (fused_merge only)
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel_mapped_extra_pertok(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            topk_length,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_topk_length,
            num_main_chunks,
            stride_extra_kv_block,
            indexed_page_table,
            table_width,
            table_stride,
            indexed_num_pages,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
        ).launch(
            grid=(num_tokens, self.h_blocks, self.num_splits),
            block=[self.block_threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        section_len: Int32,
        stride_kv_block: Int64,
        attn_sink: cute.Tensor,
        final_out: cute.Tensor,
        final_lse: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        # SINGLE-CACHE uniform-length @cute.kernel. Shares the body with the
        # other entries (has_extra=False, per_token_len=False); the extra-section
        # and length-tensor slots alias main tensors and are never read.
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            section_len,
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            Int32(0),
            Int32(0),
            stride_kv_block,
            swa_indices,
            swa_indices,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
            has_extra=False,
            per_token_len=False,
        )

    @cute.kernel
    def kernel_extra(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        section_len: Int32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_section_len: Int32,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        attn_sink: cute.Tensor,
        final_out: cute.Tensor,
        final_lse: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        # DUAL-CACHE @cute.kernel: threads the real extra-section args into the
        # shared body (has_extra=True).
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            section_len,
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            extra_section_len,
            num_main_chunks,
            stride_extra_kv_block,
            swa_indices,
            extra_indices,  # length tensors unused (per_token_len=False)
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
            has_extra=True,
            per_token_len=False,
        )

    @cute.kernel
    def kernel_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        attn_sink: cute.Tensor,
        final_out: cute.Tensor,
        final_lse: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        # SINGLE-CACHE PER-TOKEN @cute.kernel (P10b): the per-token MAIN length
        # tensor replaces the scalar section_len; the body reads
        # section_len = clamp(topk_length[blockIdx.x], 0, topk) per CTA. The scalar
        # section_len/extra_section_len/num_main_chunks args are dummies (elided by
        # per_token_len/has_extra const_expr); the extra tensor slots alias
        # swa_indices (never read when has_extra=False).
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            Int32(0),
            stride_kv_block,
            kv_cache_u8,
            swa_indices,
            Int32(0),
            Int32(0),
            stride_kv_block,
            topk_length,
            swa_indices,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
            has_extra=False,
            per_token_len=True,
        )

    @cute.kernel
    def kernel_extra_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        attn_sink: cute.Tensor,
        final_out: cute.Tensor,
        final_lse: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        # DUAL-CACHE PER-TOKEN @cute.kernel (P10b): both MAIN and EXTRA section
        # lengths are read per-token (topk_length / extra_topk_length at
        # t=blockIdx.x). num_main_chunks (the uniform main/extra chunk split) stays
        # a scalar; per-token clamping masks the over-allocated chunks.
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            Int32(0),
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            Int32(0),
            num_main_chunks,
            stride_extra_kv_block,
            topk_length,
            extra_topk_length,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
            has_extra=True,
            per_token_len=True,
        )

    @cute.kernel
    def kernel_mapped_extra_pertok(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        topk_length: cute.Tensor,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_topk_length: cute.Tensor,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        indexed_page_table: cute.Tensor,
        table_width: Int32,
        table_stride: Int64,
        indexed_num_pages: Int64,
        attn_sink: cute.Tensor,
        final_out: cute.Tensor,
        final_lse: cute.Tensor,
        split_arrive: cute.Tensor,
    ):
        self._kernel_body(
            q_all,
            kv_cache_u8,
            swa_indices,
            mid_out,
            mid_lse,
            sm_scale_log2,
            latent_scale,
            Int32(0),
            stride_kv_block,
            extra_kv_cache_u8,
            extra_indices,
            Int32(0),
            num_main_chunks,
            stride_extra_kv_block,
            topk_length,
            extra_topk_length,
            attn_sink,
            final_out,
            final_lse,
            split_arrive,
            has_extra=True,
            per_token_len=True,
            mapping_page_table=indexed_page_table,
            mapping_table_width=table_width,
            mapping_table_stride=table_stride,
            mapping_num_pages=indexed_num_pages,
        )

    @cute.jit
    def _kernel_body(
        self,
        q_all: cute.Tensor,
        kv_cache_u8: cute.Tensor,
        swa_indices: cute.Tensor,
        mid_out: cute.Tensor,
        mid_lse: cute.Tensor,
        sm_scale_log2: Float32,
        latent_scale: Float32,
        section_len: Int32,
        stride_kv_block: Int64,
        extra_kv_cache_u8: cute.Tensor,
        extra_indices: cute.Tensor,
        extra_section_len: Int32,
        num_main_chunks: Int32,
        stride_extra_kv_block: Int64,
        topk_length: cute.Tensor,
        extra_topk_length: cute.Tensor,
        attn_sink: cute.Tensor,
        final_out: cute.Tensor,
        final_lse: cute.Tensor,
        split_arrive: cute.Tensor,
        *,
        has_extra: cutlass.Constexpr,
        per_token_len: cutlass.Constexpr,
        mapping_page_table=None,
        mapping_table_width: Int32 = 0,
        mapping_table_stride: Int64 = 0,
        mapping_num_pages: Int64 = 0,
    ):
        t = self.traits
        L = self.layout
        tid = Int32(cute.arch.thread_idx()[0])
        lane = cute.arch.lane_idx()
        warp_id = tid >> Int32(5)

        token_idx, head_block, split_idx = cute.arch.block_idx()
        token_idx = Int32(token_idx)
        head_block = Int32(head_block)
        split_idx = Int32(split_idx)
        # REMAINDER-block grids shift head_base to the tail head range; the offset
        # const_expr is elided (==0) for the full-block / base path -> byte-identical.
        if cutlass.const_expr(self.head_block_offset != 0):
            head_block = head_block + Int32(self.head_block_offset)
        head_base = head_block * Int32(8 if self.native_h8 else t.hpb)

        smem = cutlass_utils.SmemAllocator()
        SharedStorage = get_unified_shared_storage_cls(t)
        st = smem.allocate(SharedStorage)

        q_fp8_addr = shared_ptr_to_u32(st.q_fp8.data_ptr())
        q_rope_addr = shared_ptr_to_u32(st.q_rope.data_ptr())
        kv_fp8_addr = shared_ptr_to_u32(st.kv_fp8.data_ptr())
        if cutlass.const_expr(t.is_dsv4_layout or t.latent_scale_per_token):
            kv_sc_addr = shared_ptr_to_u32(st.kv_sc.data_ptr())
        else:
            kv_sc_addr = Int32(0)
        kv_rope_addr = shared_ptr_to_u32(st.kv_rope.data_ptr())
        reduce_addr = shared_ptr_to_u32(st.reduce.data_ptr())
        reduce_max_addr = reduce_addr + Int32(L.reduce_warp_max_off - L.reduce_off)
        reduce_sum_addr = reduce_addr + Int32(L.reduce_warp_sum_off - L.reduce_off)
        w_fp8_addr = shared_ptr_to_u32(st.w_fp8.data_ptr())
        sm_p_full_addr = shared_ptr_to_u32(st.sm_p_full.data_ptr())

        q_sc_view = st.q_sc.get_tensor(cute.make_layout(int(L.q_sc_bytes // 4)))
        amax_view = st.reduce.get_tensor(cute.make_layout(int(L.reduce_bytes // 4)))
        token_idx_view = st.token_idx.get_tensor(
            cute.make_layout(int(L.token_idx_buf_bytes * L.token_idx_bufs // 4))
        )
        w_head_sc_view = st.w_head_sc.get_tensor(
            cute.make_layout(int(L.w_head_sc_bytes // 4))
        )

        # Math warps are consumers; the final warp is the IO producer.
        is_io = warp_id >= Int32(self.math_threads // 32)

        # Match the single-cache body's allocation-preserving packed H8 layout.
        staged_kv_stride = t.kv_smem_stride
        if cutlass.const_expr(self.native_glm_h8 or self.packed_glm_generic):
            staged_kv_stride = _GLM_KV_GMEM_STRIDE
        if cutlass.const_expr(self.native_dsv4_h8 or self.native_dsv4_h16):
            staged_kv_stride = _DSV4_PACKED_SMEM_STRIDE
        kv_fp8_buf = Int32(t.bi * staged_kv_stride)
        kv_rope_buf = Int32(L.kv_rope_buf_bytes)
        kv_sc_buf = Int32(L.kv_sc_buf_bytes)
        if cutlass.const_expr(self.native_dsv4_h8 or self.native_dsv4_h16):
            kv_rope_addr = kv_fp8_addr + Int32(_DSV4_PACKED_ROPE_OFFSET)
            kv_rope_buf = kv_fp8_buf
            kv_sc_addr = kv_fp8_addr + Int32(L.kv_bufs) * kv_fp8_buf
        if cutlass.const_expr(self.packed_glm_generic):
            # RoPE follows the 528 nope+scale bytes inside each 656-byte row.
            kv_rope_addr = kv_fp8_addr + Int32(t.kv_smem_stride)
            kv_rope_buf = kv_fp8_buf
        tok_buf_elems = Int32(L.token_idx_buf_bytes // 4)

        # mbarrier array: full[0], full[1], empty[0], empty[1] (u64 each).
        mbar_base = st.mbar.data_ptr()
        n_buf = int(L.kv_bufs)

        # swa_indices for THIS token row: a 1-D (topk,) slice.
        # ZERO-WIDTH MAIN (DSV4 dual-cache, all KV in the EXTRA cache):
        # self.topk == 0 means there are NO main chunks (num_main_chunks
        # ==0) and the main section is never gathered/scanned. cute.make_layout(0)
        # is illegal (size must be strictly positive), so build a degenerate
        # 1-extent main view instead -- it is never referenced because every
        # ``ci < num_main_chunks(==0)`` branch is unreachable, so the kernel
        # attends ONLY the extra section. This is a const_expr (concrete-shape
        # trace), so the non-zero-main DSV4/GLM traces are byte-identical.
        if cutlass.const_expr(self.topk == 0):
            topk_row = cute.make_tensor(
                swa_indices.iterator
                + token_idx.to(Int64) * Int64(self.swa_indices_stride_row),
                cute.make_layout(1),
            )
        else:
            topk_row = cute.make_tensor(
                swa_indices.iterator
                + token_idx.to(Int64) * Int64(self.swa_indices_stride_row),
                cute.make_layout(self.topk),
            )
        # extra_indices for THIS token row (DSV4 dual-cache). Built ONLY when
        # has_extra (extra_indices is None otherwise); const_expr-elided so the
        # no-extra trace never references the extra tensor.
        if cutlass.const_expr(has_extra):
            extra_row = cute.make_tensor(
                extra_indices.iterator
                + token_idx.to(Int64) * Int64(self.extra_indices_stride_row),
                cute.make_layout(self.extra_topk if self.extra_topk > 0 else 1),
            )
        else:
            extra_row = topk_row
        # q for THIS token row: a 2-D (heads, D_QK) view (s0 indexes [head_base+h, d]).
        q_token = cute.make_tensor(
            q_all.iterator + token_idx.to(Int64) * Int64(self.q_stride_row),
            cute.make_layout(
                (self.num_heads, self.q_head_dim),
                stride=(self.q_stride_head, self.q_stride_dim),
            ),
        )
        warp_first_cand = warp_id * Int32(8)
        if cutlass.const_expr(self.native_h8):
            warp_first_cand = warp_id * Int32(16)

        # Native H16 two-group mapping: math warps 0-3 are group 0 (heads
        # [head_base, head_base+8)), warps 4-7 group 1 (+8). Each group runs
        # the H8 math on its own staging half; the KV stage/mbarriers/token
        # buffer are shared. group/warp_sel/tid_sel collapse to the identity
        # for every other specialization (const_expr elided).
        group = Int32(0)
        warp_sel = warp_id
        tid_sel = tid
        if cutlass.const_expr(self.native_h16):
            group = warp_id >> Int32(2)
            warp_sel = warp_id & Int32(3)
            tid_sel = tid - group * Int32(128)
            warp_first_cand = warp_sel * Int32(16)

        full_arrivals = 2 if self.native_h16 else 1
        if tid == Int32(0):
            for s in cutlass.range_constexpr(n_buf):
                cute.arch.mbarrier_init(mbar_base + s, Int32(full_arrivals))
                cute.arch.mbarrier_init(mbar_base + n_buf + s, Int32(1))  # empty[s]
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()  # Full-CTA structural fence.

        # Consumer-side SM120 PDL wait: SMEM allocation, pointer setup, and
        # mbarrier initialization above overlap with the prior grid; synchronize
        # before reading any dependent global tensors (lengths, Q, indices).
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        # Load and clamp replay-time lengths before touching the shared KV
        # pipeline. Capacity planning, launch geometry, and workspace addresses
        # remain fixed across CUDA-graph capture and replay.
        if cutlass.const_expr(per_token_len):
            topk_total = Int32(self.topk)
            section_len = Int32(topk_length[token_idx])
            if section_len < Int32(0):
                section_len = Int32(0)
            if section_len > topk_total:
                section_len = topk_total
            if cutlass.const_expr(has_extra):
                extra_total = Int32(self.extra_topk)
                extra_section_len = Int32(extra_topk_length[token_idx])
                if extra_section_len < Int32(0):
                    extra_section_len = Int32(0)
                if extra_section_len > extra_total:
                    extra_section_len = extra_total

        # ── Length-independent prologue work. The Q staging and the first
        #    chunk's index loads do not depend on the per-token lengths loaded
        #    above, so they are issued before the length-dependent chunk
        #    bookkeeping and the empty-split exit; their latency overlaps the
        #    length load instead of following it. ──
        if cutlass.const_expr(self.vector_q):
            if not is_io:
                if cutlass.const_expr(self.vector_q_bf16):
                    s0_load_q_bf16_vec(
                        q_token,
                        q_fp8_addr,
                        q_rope_addr,
                        head_base,
                        Int32(self.valid_hpb),
                        tid,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        hpb=t.hpb,
                        q_nope_bf16_stride=t.q_nope_stride,
                        q_rope_stride=L.q_rope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        coherent_q_loads=self.use_pdl,
                    )
                else:
                    s0_quantize_q_vec(
                        q_token,
                        q_fp8_addr,
                        q_sc_view,
                        q_rope_addr,
                        head_base,
                        Int32(self.valid_hpb),
                        tid,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        quant_tile=t.quant_tile,
                        num_scales=t.num_scales,
                        q_nope_stride=t.q_nope_stride,
                        q_rope_stride=L.q_rope_stride,
                        num_threads=self.math_threads,
                        barrier_id=2,
                        hpb_local=self.vector_q_hpb,
                        coherent_q_loads=self.use_pdl,
                    )
        split_first_chunk = Int32(0)
        split_last_chunk = Int32(0)
        if cutlass.const_expr(self.balanced_splits):
            base_cps = self.total_chunks // self.num_splits
            rem_cps = self.total_chunks % self.num_splits
            small_splits = self.num_splits - rem_cps
            if split_idx < Int32(small_splits):
                split_first_chunk = split_idx * Int32(base_cps)
                split_last_chunk = split_first_chunk + Int32(base_cps)
            else:
                split_first_chunk = Int32(small_splits * base_cps) + (
                    split_idx - Int32(small_splits)
                ) * Int32(base_cps + 1)
                split_last_chunk = split_first_chunk + Int32(base_cps + 1)
        else:
            cps = Int32(self.chunks_per_split)
            split_first_chunk = split_idx * cps
            split_last_chunk = split_first_chunk + cps

        pre_idx0 = Int32(-1)
        pre_idx1 = Int32(-1)
        pre_ci = Int32(-1)
        if cutlass.const_expr(self.packed_io):
            if is_io:
                io_lane_pre = tid - Int32(self.math_threads)
                pre_ci = split_first_chunk
                main_cap = Int32(self.topk if self.topk > 0 else 1)
                if cutlass.const_expr(has_extra):
                    if pre_ci >= num_main_chunks:
                        pc = (pre_ci - num_main_chunks) * Int32(t.bi) + io_lane_pre
                        if pc < Int32(self.extra_topk):
                            pre_idx0 = Int32(extra_row[pc])
                        if cutlass.const_expr(t.bi > 32):
                            if pc + Int32(32) < Int32(self.extra_topk):
                                pre_idx1 = Int32(extra_row[pc + Int32(32)])
                    else:
                        pc = pre_ci * Int32(t.bi) + io_lane_pre
                        if pc < main_cap:
                            pre_idx0 = Int32(topk_row[pc])
                        if cutlass.const_expr(t.bi > 32):
                            if pc + Int32(32) < main_cap:
                                pre_idx1 = Int32(topk_row[pc + Int32(32)])
                else:
                    pc = pre_ci * Int32(t.bi) + io_lane_pre
                    if pc < main_cap:
                        pre_idx0 = Int32(topk_row[pc])
                    if cutlass.const_expr(t.bi > 32):
                        if pc + Int32(32) < main_cap:
                            pre_idx1 = Int32(topk_row[pc + Int32(32)])
                if cutlass.const_expr(self.speculative_first_chunk):
                    # The first active chunk of a single-section split is
                    # always split_first_chunk, so its record copies start as
                    # soon as the indices arrive; the loop's first iteration
                    # then only stages validity and releases the phase. The
                    # copies are skipped when the token's length leaves this
                    # split without an active chunk: a decode plan sized for
                    # the full top-k width leaves most splits empty at short
                    # live lengths, and their speculative reads would only
                    # burn bandwidth. An empty split still waits on the stage
                    # before it exits, which completes at once with no copies
                    # in flight.
                    spec_valid_chunks = (section_len + Int32(t.bi - 1)) // Int32(t.bi)
                    if spec_valid_chunks > Int32((self.topk + t.bi - 1) // t.bi):
                        spec_valid_chunks = Int32((self.topk + t.bi - 1) // t.bi)
                    if pre_ci < spec_valid_chunks:
                        io_issue_packed_payload(
                            kv_cache_u8,
                            kv_fp8_addr,
                            mbar_base,
                            pre_idx0,
                            pre_idx1,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane_pre,
                            kv_smem_stride=staged_kv_stride,
                            record_bytes=self.packed_record_bytes,
                            bulk_tx_bytes=t.bulk_tx_bytes,
                        )

        # Compact this split's intersection with the independently valid main
        # and extra chunk prefixes. This also handles a short-main gap before the
        # fixed extra-section boundary. Producer and consumer use the same compact
        # order, so their mbarrier phases remain matched.
        main_valid_chunks = (section_len + Int32(t.bi - 1)) // Int32(t.bi)
        if main_valid_chunks < Int32(0):
            main_valid_chunks = Int32(0)
        max_main_chunks = Int32((self.topk + t.bi - 1) // t.bi)
        if main_valid_chunks > max_main_chunks:
            main_valid_chunks = max_main_chunks
        main_chunk_end = split_last_chunk
        if main_chunk_end > main_valid_chunks:
            main_chunk_end = main_valid_chunks
        main_chunk_count = main_chunk_end - split_first_chunk
        if main_chunk_count < Int32(0):
            main_chunk_count = Int32(0)

        extra_first_chunk = split_first_chunk
        extra_chunk_count = Int32(0)
        if cutlass.const_expr(has_extra):
            extra_valid_chunks = (extra_section_len + Int32(t.bi - 1)) // Int32(t.bi)
            if extra_valid_chunks < Int32(0):
                extra_valid_chunks = Int32(0)
            max_extra_chunks = Int32((self.extra_topk + t.bi - 1) // t.bi)
            if extra_valid_chunks > max_extra_chunks:
                extra_valid_chunks = max_extra_chunks
            if extra_first_chunk < num_main_chunks:
                extra_first_chunk = num_main_chunks
            extra_chunk_end = split_last_chunk
            extra_valid_end = num_main_chunks + extra_valid_chunks
            if extra_chunk_end > extra_valid_end:
                extra_chunk_end = extra_valid_end
            extra_chunk_count = extra_chunk_end - extra_first_chunk
            if extra_chunk_count < Int32(0):
                extra_chunk_count = Int32(0)

        active_chunks = main_chunk_count + extra_chunk_count
        if active_chunks == Int32(0):
            if cutlass.const_expr(self.direct_output):
                if not is_io:
                    if cutlass.const_expr(
                        self.mid_out_aligned_16
                        and self.mid_out_stride_dim == 1
                        and self.mid_out_stride_row % 8 == 0
                        and self.mid_out_stride_head % 8 == 0
                        and t.d_v % 8 == 0
                    ):
                        vecs_per_head = t.d_v // 8
                        z_idx = tid
                        while z_idx < Int32(self.valid_hpb * vecs_per_head):
                            zh = z_idx // Int32(vecs_per_head)
                            zd = (z_idx - zh * Int32(vecs_per_head)) * Int32(8)
                            st_global_v4_u32(
                                get_ptr_as_int64(
                                    mid_out,
                                    token_idx.to(Int64) * Int64(self.mid_out_stride_row)
                                    + (head_base + zh).to(Int64)
                                    * Int64(self.mid_out_stride_head)
                                    + zd.to(Int64),
                                ),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            z_idx += Int32(self.math_threads)
                    else:
                        z_idx = tid
                        while z_idx < Int32(self.valid_hpb * t.d_v):
                            zh = z_idx // Int32(t.d_v)
                            zd = z_idx - zh * Int32(t.d_v)
                            elem_off = (
                                token_idx.to(Int64) * Int64(self.mid_out_stride_row)
                                + (head_base + zh).to(Int64)
                                * Int64(self.mid_out_stride_head)
                                + zd.to(Int64) * Int64(self.mid_out_stride_dim)
                            )
                            cute.make_tensor(
                                mid_out.iterator + elem_off,
                                cute.make_layout((1,), stride=(1,)),
                            )[Int32(0)] = Float32(0.0).to(mid_out.element_type)
                            z_idx += Int32(self.math_threads)
                if cutlass.const_expr(self.write_lse):
                    if tid < Int32(self.valid_hpb):
                        empty_lse = Float32(-Float32.inf)
                        if cutlass.const_expr(self.has_attn_sink):
                            empty_lse = Float32(attn_sink[head_base + tid]) * Float32(
                                LOG2_E
                            )
                        lse_off = token_idx.to(Int64) * Int64(
                            self.mid_lse_stride_row
                        ) + (head_base + tid).to(Int64) * Int64(
                            self.mid_lse_stride_head
                        )
                        st_global_f32(get_ptr_as_int64(mid_lse, lse_off), empty_lse)
            else:
                if tid < Int32(self.valid_hpb):
                    lse_off = (
                        token_idx.to(Int64) * Int64(self.mid_lse_stride_row)
                        + (head_base + tid).to(Int64) * Int64(self.mid_lse_stride_head)
                        + split_idx.to(Int64) * Int64(self.mid_lse_stride_split)
                    )
                    st_global_f32(
                        get_ptr_as_int64(mid_lse, lse_off), Float32(-Float32.inf)
                    )
            if cutlass.const_expr(self.speculative_first_chunk):
                # A CTA must not retire with speculative copies in flight:
                # supply the producer arrival the skipped loop would have made,
                # then wait for the first stage's phase to complete (immediate
                # when the split issued no copies).
                if is_io:
                    if tid == Int32(self.math_threads):
                        cute.arch.mbarrier_arrive(mbar_base)
                    cute.arch.mbarrier_wait(mbar_base, phase=0)
            if cutlass.const_expr(
                self.use_pdl and not self.direct_output and not self.fused_merge
            ):
                cute.arch.barrier()
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(not self.fused_merge):
                _exit_thread()

        # ════════════════════════════════════════════════════════════════════
        # IO WARP (PRODUCER) vs MATH WARPS (CONSUMER).
        # ════════════════════════════════════════════════════════════════════
        if is_io:
            io_lane = tid - Int32(self.math_threads)
            prod_phase = Int32(1)
            prod_idx = Int32(0)
            for lc in cutlass.range(active_chunks, unroll=1):
                active_idx = Int32(lc)
                ci = split_first_chunk + active_idx
                if cutlass.const_expr(has_extra):
                    if active_idx >= main_chunk_count:
                        ci = extra_first_chunk + active_idx - main_chunk_count
                buf = (
                    Int32(0)
                    if cutlass.const_expr(n_buf == 1)
                    else (Int32(lc) & Int32(1))
                )

                cute.arch.mbarrier_wait(mbar_base + n_buf + prod_idx, phase=prod_phase)

                tok_buf_view = cute.make_tensor(
                    token_idx_view.iterator + buf * tok_buf_elems,
                    cute.make_layout(int(L.token_idx_buf_bytes // 4)),
                )
                io_kw = dict(
                    bi=t.bi,
                    kv_smem_stride=staged_kv_stride,
                    rope_smem_stride=t.d_rope,
                    scale_bytes_per_token=8,
                    bulk_tx_bytes=t.bulk_tx_bytes,
                    scale_format=t.scale_format,
                    io_threads=self.io_threads,
                    split_mbar_arrival=self.native_h16,
                    fp8_rope=t.fp8_rope,
                    packed_glm=self.native_glm_h8,
                    packed_dsv4=self.native_dsv4_h8 or self.native_dsv4_h16,
                    overlap_footer_gather=self.native_dsv4_h16,
                    per_token_latent_scale=t.latent_scale_per_token,
                    dsv41=t.model_type == ModelType.DSV41,
                    dsv41_fp8=self.native_dsv41_fp8,
                    coherent_loads=self.use_pdl,
                )
                packed_kw = dict(
                    kv_smem_stride=staged_kv_stride,
                    record_bytes=self.packed_record_bytes,
                    bulk_tx_bytes=t.bulk_tx_bytes,
                    dsv4_footer=self.native_dsv4_h8,
                    coherent_loads=self.use_pdl,
                )
                # The first active chunk reuses the indices preloaded before the
                # length-dependent prologue when it is the chunk they came from.
                pre_ok = Int32(0)
                if active_idx == Int32(0):
                    if ci == pre_ci:
                        pre_ok = Int32(1)
                        if cutlass.const_expr(self.speculative_first_chunk):
                            pre_ok = Int32(2)
                # Per-chunk section dispatch (DSV4 dual-cache; FlashInfer
                # decode_dsv4 :243-322). chunks [0, num_main_chunks) gather from the
                # MAIN cache; chunks >= num_main_chunks gather from the EXTRA cache
                # (different base ptr / page size / indices / stride). is_extra is
                # uniform across the IO warp (derived from the chunk index) so the
                # runtime branch is divergence-free. When has_extra=False this is
                # const_expr-pinned to the main gather -> byte-identical PTX.
                if cutlass.const_expr(has_extra):
                    if ci >= num_main_chunks:
                        cis = ci - num_main_chunks
                        g_start = cis * Int32(t.bi)
                        g_end = g_start + Int32(t.bi)
                        if g_end > extra_section_len:
                            g_end = extra_section_len
                        if cutlass.const_expr(self.packed_io):
                            io_issue_gather_packed(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + buf * kv_fp8_buf,
                                kv_sc_addr + buf * kv_sc_buf,
                                tok_buf_view,
                                mbar_base + buf,
                                g_start,
                                g_end,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                pre_ok,
                                pre_idx0,
                                pre_idx1,
                                index_capacity=self.extra_topk,
                                **packed_kw,
                            )
                        else:
                            io_kw_extra = dict(io_kw)
                            if cutlass.const_expr(
                                t.model_type == ModelType.DSV41
                                and not self.native_dsv41_fp8
                            ):
                                io_kw_extra["kv_smem_stride"] = (
                                    DSV41_INDEXED_SMEM_STRIDE
                                )
                            io_issue_gather(
                                extra_kv_cache_u8,
                                extra_row,
                                kv_fp8_addr + buf * kv_fp8_buf,
                                kv_rope_addr + buf * kv_rope_buf,
                                kv_sc_addr + buf * kv_sc_buf,
                                tok_buf_view,
                                mbar_base + buf,
                                g_start,
                                g_end,
                                Int32(self.pbs_extra),
                                stride_extra_kv_block,
                                io_lane,
                                dsv41_swa=False,
                                mapping_page_table=mapping_page_table,
                                mapping_table_width=mapping_table_width,
                                mapping_table_offset=Int64(token_idx)
                                * mapping_table_stride,
                                mapping_num_pages=mapping_num_pages,
                                mapping_page_size=self.pbs_extra,
                                **io_kw_extra,
                            )
                    else:
                        g_start = ci * Int32(t.bi)
                        g_end = g_start + Int32(t.bi)
                        if g_end > section_len:
                            g_end = section_len
                        if cutlass.const_expr(self.packed_io):
                            io_issue_gather_packed(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr + buf * kv_fp8_buf,
                                kv_sc_addr + buf * kv_sc_buf,
                                tok_buf_view,
                                mbar_base + buf,
                                g_start,
                                g_end,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                pre_ok,
                                pre_idx0,
                                pre_idx1,
                                index_capacity=(self.topk if self.topk > 0 else 1),
                                **packed_kw,
                            )
                        else:
                            io_issue_gather(
                                kv_cache_u8,
                                topk_row,
                                kv_fp8_addr + buf * kv_fp8_buf,
                                kv_rope_addr + buf * kv_rope_buf,
                                kv_sc_addr + buf * kv_sc_buf,
                                tok_buf_view,
                                mbar_base + buf,
                                g_start,
                                g_end,
                                Int32(self.page_block_size),
                                stride_kv_block,
                                io_lane,
                                **io_kw,
                            )
                else:
                    g_start = ci * Int32(t.bi)
                    g_end = g_start + Int32(t.bi)
                    if g_end > section_len:
                        g_end = section_len
                    if cutlass.const_expr(self.packed_io):
                        io_issue_gather_packed(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr + buf * kv_fp8_buf,
                            kv_sc_addr + buf * kv_sc_buf,
                            tok_buf_view,
                            mbar_base + buf,
                            g_start,
                            g_end,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            pre_ok,
                            pre_idx0,
                            pre_idx1,
                            index_capacity=(self.topk if self.topk > 0 else 1),
                            **packed_kw,
                        )
                    else:
                        io_issue_gather(
                            kv_cache_u8,
                            topk_row,
                            kv_fp8_addr + buf * kv_fp8_buf,
                            kv_rope_addr + buf * kv_rope_buf,
                            kv_sc_addr + buf * kv_sc_buf,
                            tok_buf_view,
                            mbar_base + buf,
                            g_start,
                            g_end,
                            Int32(self.page_block_size),
                            stride_kv_block,
                            io_lane,
                            **io_kw,
                        )
                prod_idx += Int32(1)
                if prod_idx == Int32(n_buf):
                    prod_idx = Int32(0)
                    prod_phase ^= Int32(1)

        elif active_chunks > Int32(0):
            # MATH WARPS (CONSUMER, warps 0..math_warps-1).
            math_warps = self.math_threads // 32
            n_acc_tiles = int(t.n_v_chunks) * int(t.nt_per_warp_xv)

            # ── Native H16 per-group staging bases. Identity aliases when the
            #    two-group mode is off (const_expr; zero IR change). Each group
            #    strides its cooperative loops by nt_stage=128 threads while
            #    every named barrier spans the full bt_stage=256-thread math
            #    domain (barrier_threads override), so the groups share one
            #    barrier schedule but touch disjoint staging halves. ──
            q_fp8_stage = q_fp8_addr
            q_rope_stage = q_rope_addr
            q_sc_stage_view = q_sc_view
            amax_stage_view = amax_view
            reduce_max_stage = reduce_max_addr
            reduce_sum_stage = reduce_sum_addr
            w_fp8_stage = w_fp8_addr
            sm_p_stage = sm_p_full_addr
            w_head_sc_stage_view = w_head_sc_view
            head_base_stage = head_base
            nt_stage = 128 if self.native_h16 else self.math_threads
            bt_stage = self.math_threads if self.native_h16 else 0
            if cutlass.const_expr(self.native_h16):
                head_base_stage = head_base + group * Int32(8)
                q_fp8_stage = q_fp8_addr + group * Int32(8 * t.q_nope_stride)
                q_rope_stage = q_rope_addr + group * Int32(8 * L.q_rope_stride * 2)
                q_sc_stage_view = cute.make_tensor(
                    q_sc_view.iterator + group * Int32(8 * t.num_scales),
                    cute.make_layout(int(8 * t.num_scales)),
                )
                amax_stage_view = cute.make_tensor(
                    amax_view.iterator + group * Int32(64),
                    cute.make_layout(64),
                )
                reduce_max_stage = reduce_max_addr + group * Int32(4 * t.hpb * 4)
                reduce_sum_stage = reduce_sum_addr + group * Int32(4 * t.hpb * 4)
                w_fp8_stage = w_fp8_addr + group * Int32(8 * (t.bi + 16))
                sm_p_stage = sm_p_full_addr + group * Int32(8 * L.sm_p_full_stride * 2)
                # Group 1 gets the dedicated tail region (w_head_sc packs
                # scale+reciprocal across its full 16-wide row, so the groups
                # cannot split one row).
                w_head_sc_stage_view = cute.make_tensor(
                    w_head_sc_view.iterator
                    + group * Int32((L.w_head_sc2_off - L.w_head_sc_off) // 4),
                    cute.make_layout(int(L.w_head_sc_bytes // 4)),
                )

            if cutlass.const_expr(self.vector_q):
                pass
            elif cutlass.const_expr(
                t.scale_format == ScaleFormat.NVFP4_E4M3 and not self.native_dsv41_fp8
            ):
                s0_load_q_bf16_to_smem(
                    q_token,
                    q_fp8_stage,
                    q_rope_stage,
                    head_base_stage,
                    Int32(self.valid_hpb),
                    tid_sel,
                    d_nope=t.d_nope,
                    d_rope=t.d_rope,
                    hpb=t.hpb,
                    q_nope_bf16_stride=t.q_nope_stride,
                    q_rope_stride=L.q_rope_stride,
                    num_threads=nt_stage,
                    barrier_id=2,
                    barrier_threads=bt_stage,
                )
            else:
                s0_quantize_q_to_smem(
                    q_token,
                    q_fp8_stage,
                    q_sc_stage_view,
                    q_rope_stage,
                    amax_stage_view,
                    head_base_stage,
                    Int32(8 if self.native_h16 else self.valid_hpb),
                    tid_sel,
                    d_nope=t.d_nope,
                    d_rope=t.d_rope,
                    d_qk=t.d_nope + t.d_rope,
                    quant_tile=t.quant_tile,
                    num_scales=t.num_scales,
                    hpb=(8 if (self.native_h8 or self.native_h16) else t.hpb),
                    q_nope_stride=t.q_nope_stride,
                    q_rope_stride=L.q_rope_stride,
                    num_threads=nt_stage,
                    barrier_id=2,
                    barrier_threads=bt_stage,
                    fused_subgroup_quant=self.native_dsv4_h8 or self.native_dsv41_fp8,
                    subgroup_amax=(
                        self.native_dsv4_h8 or self.native_h16 or self.native_dsv41_fp8
                    ),
                    vectorized_rope_copy=(self.native_dsv4_h8 or self.native_h16),
                    packed_q_scale_words=self.native_h16 or self.native_dsv41_fp8,
                    coherent_q_loads=self.use_pdl,
                )

            accn_frag = cute.make_rmem_tensor(n_acc_tiles * 4, Float32)
            rope_acc_elems = 8 if (self.native_dsv4_h8 or self.native_dsv4_h16) else 4
            accr_frag = cute.make_rmem_tensor(rope_acc_elems, Float32)
            gmax_frag = cute.make_rmem_tensor(2, Float32)
            gsum_frag = cute.make_rmem_tensor(2, Float32)
            for k in cutlass.range_constexpr(n_acc_tiles * 4):
                accn_frag[k] = Float32(0.0)
            for k in cutlass.range_constexpr(rope_acc_elems):
                accr_frag[k] = Float32(0.0)
            gmax_frag[0] = Float32(-1e30)
            gmax_frag[1] = Float32(-1e30)
            gsum_frag[0] = Float32(0.0)
            gsum_frag[1] = Float32(0.0)

            cons_phase = Int32(0)
            cons_idx = Int32(0)

            dsv41_bf16 = t.model_type == ModelType.DSV41 and not self.native_dsv41_fp8
            if cutlass.const_expr(dsv41_bf16):
                # Single unified consumer loop for DSV4.1 BF16: keeps S3/S4/S5
                # emitted once to avoid I-cache bloat at small P (chunks_per_split=1)
                # while dispatching S1/S6 on the uniform per-chunk source flag
                # (544B SWA vs 304B bank-conflict-free Indexed NVFP4).
                for lc in cutlass.range(active_chunks, unroll=1):
                    active_idx = Int32(lc)
                    is_extra = cutlass.Boolean(False)
                    ci = split_first_chunk + active_idx
                    if cutlass.const_expr(has_extra):
                        if active_idx >= main_chunk_count:
                            is_extra = cutlass.Boolean(True)
                            ci = extra_first_chunk + active_idx - main_chunk_count
                    buf = (
                        Int32(0)
                        if cutlass.const_expr(n_buf == 1)
                        else (active_idx & Int32(1))
                    )
                    phase_cur = (
                        active_idx & Int32(1)
                        if cutlass.const_expr(n_buf == 1)
                        else ((active_idx >> Int32(1)) & Int32(1))
                    )
                    kv_fp8_b = kv_fp8_addr + buf * kv_fp8_buf
                    tok_buf_view = cute.make_tensor(
                        token_idx_view.iterator + buf * tok_buf_elems,
                        cute.make_layout(int(L.token_idx_buf_bytes // 4)),
                    )
                    acc_nope = [
                        [
                            accn_frag[at * 4 + 0],
                            accn_frag[at * 4 + 1],
                            accn_frag[at * 4 + 2],
                            accn_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    acc_rope = [accr_frag[k] for k in range(rope_acc_elems)]
                    global_max = [gmax_frag[0], gmax_frag[1]]
                    global_sum = [gsum_frag[0], gsum_frag[1]]

                    cute.arch.mbarrier_wait(mbar_base + buf, phase=phase_cur)
                    qk = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    if cutlass.const_expr(has_extra):
                        if is_extra:
                            qk = s1_qk_dsv41_source_decode(
                                qk,
                                q_fp8_addr,
                                kv_fp8_b,
                                warp_first_cand,
                                lane,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_bf16_stride=t.q_nope_stride,
                                swa=False,
                            )
                        else:
                            qk = s1_qk_dsv41_source_decode(
                                qk,
                                q_fp8_addr,
                                kv_fp8_b,
                                warp_first_cand,
                                lane,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_bf16_stride=t.q_nope_stride,
                                swa=True,
                            )
                    else:
                        qk = s1_qk_dsv41_source_decode(
                            qk,
                            q_fp8_addr,
                            kv_fp8_b,
                            warp_first_cand,
                            lane,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_bf16_stride=t.q_nope_stride,
                            swa=True,
                        )
                    sc_start = ci * Int32(t.bi)
                    sec_len = section_len
                    if cutlass.const_expr(has_extra):
                        if is_extra:
                            sc_start = (ci - num_main_chunks) * Int32(t.bi)
                            sec_len = extra_section_len
                    sc_end = sc_start + Int32(t.bi)
                    if sc_end > sec_len:
                        sc_end = sec_len
                    qk = s3_mask_and_scale(
                        qk,
                        tok_buf_view,
                        warp_first_cand,
                        sc_start,
                        sc_end,
                        sec_len,
                        sm_scale_log2,
                        lane,
                    )
                    p = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    p, wr0, wr1 = s4_online_softmax(
                        qk,
                        p,
                        acc_nope,
                        acc_rope,
                        global_max,
                        global_sum,
                        reduce_max_addr,
                        reduce_sum_addr,
                        False,
                        warp_id,
                        lane,
                        tid,
                        n_v_chunks=t.n_v_chunks,
                        hpb=t.hpb,
                        n_warps=math_warps,
                        valid_hpb=self.valid_hpb,
                        num_threads=self.math_threads,
                        barrier_id=3,
                        n_acc_tiles=n_acc_tiles,
                    )
                    w_pre = [
                        p[0] * wr0,
                        p[1] * wr0,
                        p[2] * wr1,
                        p[3] * wr1,
                    ]
                    s5_fill_sm_p_full(
                        w_pre,
                        sm_p_full_addr,
                        w_head_sc_view,
                        warp_id,
                        lane,
                        tid,
                        bi=t.bi,
                        sm_p_stride=L.sm_p_full_stride,
                        n_v_chunks=t.n_v_chunks,
                        hpb=t.hpb,
                        num_threads=self.math_threads,
                        barrier_id=3,
                    )
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                    if cutlass.const_expr(has_extra):
                        if is_extra:
                            acc_nope = s6_xv_dsv41_source_decode(
                                acc_nope,
                                sm_p_full_addr,
                                kv_fp8_b,
                                warp_id,
                                lane,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                bi=t.bi,
                                n_warps=math_warps,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                sm_p_stride=L.sm_p_full_stride,
                                swa=False,
                            )
                        else:
                            acc_nope = s6_xv_dsv41_source_decode(
                                acc_nope,
                                sm_p_full_addr,
                                kv_fp8_b,
                                warp_id,
                                lane,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                bi=t.bi,
                                n_warps=math_warps,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                sm_p_stride=L.sm_p_full_stride,
                                swa=True,
                            )
                    else:
                        acc_nope = s6_xv_dsv41_source_decode(
                            acc_nope,
                            sm_p_full_addr,
                            kv_fp8_b,
                            warp_id,
                            lane,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            bi=t.bi,
                            n_warps=math_warps,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            sm_p_stride=L.sm_p_full_stride,
                            swa=True,
                        )
                    for at in cutlass.range_constexpr(n_acc_tiles):
                        accn_frag[at * 4 + 0] = acc_nope[at][0]
                        accn_frag[at * 4 + 1] = acc_nope[at][1]
                        accn_frag[at * 4 + 2] = acc_nope[at][2]
                        accn_frag[at * 4 + 3] = acc_nope[at][3]
                    gmax_frag[0] = global_max[0]
                    gmax_frag[1] = global_max[1]
                    gsum_frag[0] = global_sum[0]
                    gsum_frag[1] = global_sum[1]

                    if Int32(lc) + Int32(1) < active_chunks:
                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        if tid == Int32(0):
                            cute.arch.mbarrier_arrive(mbar_base + n_buf + buf)
            else:
                for lc in cutlass.range(active_chunks, unroll=1):
                    active_idx = Int32(lc)
                    ci = split_first_chunk + active_idx
                    if cutlass.const_expr(has_extra):
                        if active_idx >= main_chunk_count:
                            ci = extra_first_chunk + active_idx - main_chunk_count
                    split_cand_start = ci * Int32(t.bi)
                    buf = (
                        Int32(0)
                        if cutlass.const_expr(n_buf == 1)
                        else (Int32(lc) & Int32(1))
                    )

                    kv_fp8_b = kv_fp8_addr + buf * kv_fp8_buf
                    kv_rope_b = kv_rope_addr + buf * kv_rope_buf
                    kv_sc_b = kv_sc_addr + buf * kv_sc_buf
                    tok_buf_view = cute.make_tensor(
                        token_idx_view.iterator + buf * tok_buf_elems,
                        cute.make_layout(int(L.token_idx_buf_bytes // 4)),
                    )

                    acc_nope = [
                        [
                            accn_frag[at * 4 + 0],
                            accn_frag[at * 4 + 1],
                            accn_frag[at * 4 + 2],
                            accn_frag[at * 4 + 3],
                        ]
                        for at in range(n_acc_tiles)
                    ]
                    acc_rope = [accr_frag[k] for k in range(rope_acc_elems)]
                    global_max = [gmax_frag[0], gmax_frag[1]]
                    global_sum = [gsum_frag[0], gsum_frag[1]]

                    cute.arch.mbarrier_wait(mbar_base + cons_idx, phase=cons_phase)
                    if cutlass.const_expr(self.native_dsv41_fp8):
                        s0_normalize_dsv41_kv_to_fp8(
                            kv_fp8_b,
                            kv_fp8_b + Int32(544),
                            warp_id,
                            lane,
                            bi=t.bi,
                            kv_smem_stride=staged_kv_stride,
                            ratio_smem_stride=staged_kv_stride,
                            math_warps=self.math_threads // 32,
                        )
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                    if cutlass.const_expr(t.scale_format == 0):
                        # Mask V itself: MMA still propagates NaNs when P is zero.
                        for part in cutlass.range_constexpr(
                            (t.bi * 4 + self.math_threads - 1) // self.math_threads
                        ):
                            entry = tid // Int32(4) + Int32(
                                part * self.math_threads // 4
                            )
                            if entry < Int32(t.bi) and tok_buf_view[entry] < Int32(0):
                                for chunk in cutlass.range_constexpr(448 // 16):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_fp8_b
                                        + entry * Int32(staged_kv_stride)
                                        + offset,
                                        Uint32(0),
                                    )
                                rope_stride = Int32(t.d_rope * 2)
                                if cutlass.const_expr(
                                    self.native_dsv4_h8 or self.native_dsv4_h16
                                ):
                                    rope_stride = Int32(staged_kv_stride)
                                for chunk in cutlass.range_constexpr(128 // 16):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_rope_b + entry * rope_stride + offset,
                                        Uint32(0),
                                    )
                    elif cutlass.const_expr(
                        t.model_type in (ModelType.GLM_NSA, ModelType.GLM_NEXT)
                    ):
                        # Zero payload and scales: zero probabilities do not mask NaNs.
                        for part in cutlass.range_constexpr(
                            (t.bi * 4 + self.math_threads - 1) // self.math_threads
                        ):
                            entry = tid // Int32(4) + Int32(
                                part * self.math_threads // 4
                            )
                            if entry < Int32(t.bi) and tok_buf_view[entry] < Int32(0):
                                for chunk in cutlass.range_constexpr(
                                    staged_kv_stride // 16
                                ):
                                    offset = (tid % Int32(4)) * Int32(4) + Int32(
                                        chunk * 16
                                    )
                                    st_shared_u32(
                                        kv_fp8_b
                                        + entry * Int32(staged_kv_stride)
                                        + offset,
                                        Uint32(0),
                                    )
                                if cutlass.const_expr(
                                    t.scale_format == ScaleFormat.NVFP4_E4M3
                                    and t.d_rope > 0
                                ):
                                    for chunk in cutlass.range_constexpr(
                                        t.d_rope * 2 // 16
                                    ):
                                        offset = (tid % Int32(4)) * Int32(4) + Int32(
                                            chunk * 16
                                        )
                                        st_shared_u32(
                                            kv_rope_b
                                            + entry * Int32(t.d_rope * 2)
                                            + offset,
                                            Uint32(0),
                                        )
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)

                    # P10f: GLM keeps RAW e4m3 K/V (no S0b dequant+requant -- that
                    # discarded the per-group e4m3 mantissa headroom and cost ~0.003
                    # cos). The arbitrary fp32 group scale is applied POST-MMA in S1
                    # (QK) / inline in S6 (V). DSV4 (UE8M0_BYTE) is unaffected (it never
                    # ran S0b: scale_format==0), so its trace/PTX stay byte-identical.

                    qk = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                    if cutlass.const_expr(self.native_h8 or self.native_h16):
                        if cutlass.const_expr(self.native_glm_h8):
                            qk = s1_qk_nope_block_scaled_glm_h8_swap_ab(
                                qk,
                                q_fp8_stage,
                                kv_fp8_b,
                                q_sc_stage_view,
                                warp_first_cand,
                                lane,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_stride=t.q_nope_stride,
                                kv_smem_stride=staged_kv_stride,
                            )
                            h8_rope_addr = kv_fp8_b + Int32(t.kv_smem_stride)
                            h8_rope_stride = staged_kv_stride
                        else:
                            qk = s1_qk_nope_block_scaled_dsv4_h8_swap_ab(
                                qk,
                                q_fp8_stage,
                                kv_fp8_b,
                                q_sc_stage_view,
                                kv_sc_b,
                                warp_first_cand,
                                lane,
                                num_scales=t.num_scales,
                                quant_tile=t.quant_tile,
                                q_nope_stride=t.q_nope_stride,
                                kv_smem_stride=staged_kv_stride,
                                scale_bytes_per_token=8,
                                packed_footer_words=self.native_h16
                                or self.native_dsv41_fp8,
                                packed_q_scale_words=self.native_h16
                                or self.native_dsv41_fp8,
                            )
                            h8_rope_addr = kv_rope_b
                            h8_rope_stride = staged_kv_stride
                        qk = s2_qk_rope_bf16_glm_h8_swap_ab(
                            qk,
                            q_rope_stage,
                            h8_rope_addr,
                            warp_first_cand,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                            kv_rope_stride_bytes=h8_rope_stride,
                        )
                        sc_start = split_cand_start
                        sec_len = section_len
                        if cutlass.const_expr(has_extra):
                            if ci >= num_main_chunks:
                                sc_start = (ci - num_main_chunks) * Int32(t.bi)
                                sec_len = extra_section_len
                        sc_end = sc_start + Int32(t.bi)
                        if sc_end > sec_len:
                            sc_end = sec_len
                        qk = s3_mask_and_scale_glm_h8_swap_ab(
                            qk,
                            tok_buf_view,
                            warp_first_cand,
                            sc_start,
                            sc_end,
                            sec_len,
                            sm_scale_log2,
                            lane,
                        )
                        p = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                        p, wr0, wr1 = s4_online_softmax_glm_h8_swap_ab(
                            qk,
                            p,
                            acc_nope,
                            acc_rope,
                            global_max,
                            global_sum,
                            reduce_max_stage,
                            reduce_sum_stage,
                            warp_sel,
                            lane,
                            tid_sel,
                            n_acc_tiles=n_acc_tiles,
                            hpb=t.hpb,
                            n_warps=4,
                            num_threads=nt_stage,
                            barrier_id=3,
                            rope_tiles_per_warp=(
                                2
                                if (self.native_dsv4_h8 or self.native_dsv4_h16)
                                else 0
                            ),
                            barrier_threads=bt_stage,
                        )
                        w_pre = [
                            p[0] * wr0,
                            p[1] * wr1,
                            p[2] * wr0,
                            p[3] * wr1,
                        ]
                        if cutlass.const_expr(self.native_glm_h8):
                            acc_nope = s6_xv_nope_glm_h8_swap_ab(
                                w_pre,
                                acc_nope,
                                kv_fp8_b,
                                w_head_sc_view,
                                w_fp8_addr,
                                warp_id,
                                lane,
                                tid,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                hpb=t.hpb,
                                bi=t.bi,
                                kv_smem_stride=staged_kv_stride,
                                w_fp8_stride=t.bi + 16,
                                n_warps=4,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                num_threads=self.math_threads,
                                barrier_id=3,
                            )
                        else:
                            acc_nope = s6_xv_nope_dsv4_h8_swap_ab(
                                w_pre,
                                acc_nope,
                                kv_fp8_b,
                                kv_sc_b,
                                w_head_sc_stage_view,
                                w_fp8_stage,
                                sm_p_stage,
                                warp_sel,
                                lane,
                                tid_sel,
                                n_v_chunks=t.n_v_chunks,
                                v_chunk=t.quant_tile,
                                hpb=t.hpb,
                                bi=t.bi,
                                sm_p_stride=L.sm_p_full_stride,
                                kv_smem_stride=staged_kv_stride,
                                w_fp8_stride=t.bi + 16,
                                n_warps=4,
                                nt_per_warp_xv=t.nt_per_warp_xv,
                                scale_bytes_per_token=8,
                                num_threads=nt_stage,
                                barrier_id=3,
                                barrier_threads=bt_stage,
                                packed_footer_words=self.native_h16
                                or self.native_dsv41_fp8,
                            )
                    else:
                        qk = s1_qk_nope_block_scaled(
                            qk,
                            q_fp8_addr,
                            kv_fp8_b,
                            q_sc_view,
                            kv_sc_b,
                            warp_first_cand,
                            lane,
                            latent_scale,
                            num_scales=t.num_scales,
                            quant_tile=t.quant_tile,
                            q_nope_stride=t.q_nope_stride,
                            kv_smem_stride=staged_kv_stride,
                            scale_bytes_per_token=8,
                            scale_format=(
                                ScaleFormat.UE8M0_BYTE
                                if self.native_dsv41_fp8
                                else t.scale_format
                            ),
                            latent_scale_per_token=t.latent_scale_per_token,
                        )
                        qk = s2_qk_rope_bf16(
                            qk,
                            q_rope_addr,
                            kv_rope_b,
                            warp_first_cand,
                            lane,
                            d_rope=t.d_rope,
                            q_rope_stride=L.q_rope_stride,
                            fp8_rope=t.fp8_rope,
                            kv_rope_stride_bytes=(
                                staged_kv_stride
                                if self.packed_glm_generic
                                else t.d_rope * 2
                            ),
                        )

                        # Per-chunk section dispatch for the S3 mask: compare the
                        # candidate's offset within its main/extra section.
                        if cutlass.const_expr(has_extra):
                            sc_start = split_cand_start
                            sec_len = section_len
                            if ci >= num_main_chunks:
                                sc_start = (ci - num_main_chunks) * Int32(t.bi)
                                sec_len = extra_section_len
                            sc_end = sc_start + Int32(t.bi)
                            if sc_end > sec_len:
                                sc_end = sec_len
                            qk = s3_mask_and_scale(
                                qk,
                                tok_buf_view,
                                warp_first_cand,
                                sc_start,
                                sc_end,
                                sec_len,
                                sm_scale_log2,
                                lane,
                            )
                        else:
                            split_cand_end = split_cand_start + Int32(t.bi)
                            if split_cand_end > section_len:
                                split_cand_end = section_len
                            qk = s3_mask_and_scale(
                                qk,
                                tok_buf_view,
                                warp_first_cand,
                                split_cand_start,
                                split_cand_end,
                                section_len,
                                sm_scale_log2,
                                lane,
                            )

                        p = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
                        p, wr0, wr1 = s4_online_softmax(
                            qk,
                            p,
                            acc_nope,
                            acc_rope,
                            global_max,
                            global_sum,
                            reduce_max_addr,
                            reduce_sum_addr,
                            False,
                            warp_id,
                            lane,
                            tid,
                            n_v_chunks=t.n_v_chunks,
                            hpb=t.hpb,
                            n_warps=8,
                            valid_hpb=self.valid_hpb,
                            num_threads=self.math_threads,
                            barrier_id=3,
                            n_acc_tiles=n_acc_tiles,
                        )
                        w_pre = [
                            p[0] * wr0,
                            p[1] * wr0,
                            p[2] * wr1,
                            p[3] * wr1,
                        ]
                        s5_fill_sm_p_full(
                            w_pre,
                            sm_p_full_addr,
                            w_head_sc_view,
                            warp_id,
                            lane,
                            tid,
                            bi=t.bi,
                            sm_p_stride=L.sm_p_full_stride,
                            n_v_chunks=t.n_v_chunks,
                            hpb=t.hpb,
                            num_threads=self.math_threads,
                            barrier_id=3,
                        )
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        acc_nope = s6_xv_nope(
                            w_pre,
                            acc_nope,
                            kv_fp8_b,
                            kv_sc_b,
                            w_head_sc_view,
                            w_fp8_addr,
                            warp_id,
                            lane,
                            tid,
                            latent_scale,
                            n_v_chunks=t.n_v_chunks,
                            v_chunk=t.quant_tile,
                            hpb=t.hpb,
                            bi=t.bi,
                            kv_smem_stride=staged_kv_stride,
                            w_fp8_stride=t.bi + 16,
                            n_warps=8,
                            scale_bytes_per_token=8,
                            nt_per_warp_xv=t.nt_per_warp_xv,
                            scale_format=(
                                ScaleFormat.UE8M0_BYTE
                                if self.native_dsv41_fp8
                                else t.scale_format
                            ),
                            num_threads=self.math_threads,
                            barrier_id=3,
                            sm_p_full_addr=sm_p_full_addr,
                            sm_p_stride=L.sm_p_full_stride,
                            latent_scale_per_token=t.latent_scale_per_token,
                            w_fp8_bufs=L.w_fp8_bufs,
                        )

                    # S6b (XV-RoPE) is DSV4-only (V_HAS_ROPE). const_expr-elided for GLM.
                    if cutlass.const_expr(t.v_has_rope):
                        if cutlass.const_expr(
                            self.native_dsv4_h8 or self.native_dsv4_h16
                        ):
                            acc_rope = s6b_xv_rope_h8_swap_ab(
                                acc_rope,
                                sm_p_stage,
                                kv_rope_b,
                                warp_sel,
                                lane,
                                bi=t.bi,
                                sm_p_stride=L.sm_p_full_stride,
                                d_rope=t.d_rope,
                                n_warps=4,
                                tiles_per_warp=2,
                                kv_rope_stride_bytes=staged_kv_stride,
                            )
                        else:
                            acc_rope = s6b_xv_rope(
                                acc_rope,
                                sm_p_full_addr,
                                kv_rope_b,
                                warp_id,
                                lane,
                                bi=t.bi,
                                sm_p_stride=L.sm_p_full_stride,
                                d_rope=t.d_rope,
                                n_warps=8,
                            )

                    for at in cutlass.range_constexpr(n_acc_tiles):
                        accn_frag[at * 4 + 0] = acc_nope[at][0]
                        accn_frag[at * 4 + 1] = acc_nope[at][1]
                        accn_frag[at * 4 + 2] = acc_nope[at][2]
                        accn_frag[at * 4 + 3] = acc_nope[at][3]
                    for k in cutlass.range_constexpr(rope_acc_elems):
                        accr_frag[k] = acc_rope[k]
                    gmax_frag[0] = global_max[0]
                    gmax_frag[1] = global_max[1]
                    gsum_frag[0] = global_sum[0]
                    gsum_frag[1] = global_sum[1]

                    if Int32(lc) + Int32(1) < active_chunks:
                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier(
                            barrier_id=3, number_of_threads=self.math_threads
                        )
                        if tid == Int32(0):
                            cute.arch.mbarrier_arrive(mbar_base + n_buf + cons_idx)
                    cons_idx += Int32(1)
                    if cons_idx == Int32(n_buf):
                        cons_idx = Int32(0)
                        cons_phase ^= Int32(1)

            # ── S7: write this split's NORMALIZED partial + base-2 LSE into
            #    mid_out[token, :, split, :] / mid_lse[token, :, split]. ──
            fin_acc_nope = [
                [
                    accn_frag[at * 4 + 0],
                    accn_frag[at * 4 + 1],
                    accn_frag[at * 4 + 2],
                    accn_frag[at * 4 + 3],
                ]
                for at in range(n_acc_tiles)
            ]
            fin_acc_rope = [accr_frag[k] for k in range(rope_acc_elems)]
            fin_gmax = [gmax_frag[0], gmax_frag[1]]
            fin_gsum = [gsum_frag[0], gsum_frag[1]]
            if cutlass.const_expr(self.native_h8 or self.native_h16):
                gid = lane >> Int32(2)
                pair_lane = gid >> Int32(1)
                row_gmax0 = cute.arch.shuffle_sync(gmax_frag[0], pair_lane)
                row_gmax1 = cute.arch.shuffle_sync(gmax_frag[1], pair_lane)
                row_gsum0 = cute.arch.shuffle_sync(gsum_frag[0], pair_lane)
                row_gsum1 = cute.arch.shuffle_sync(gsum_frag[1], pair_lane)
                fin_gmax[0] = row_gmax0
                fin_gsum[0] = row_gsum0
                if (gid & Int32(1)) != Int32(0):
                    fin_gmax[0] = row_gmax1
                    fin_gsum[0] = row_gsum1

            if cutlass.const_expr(
                self.native_dsv41_fp8
                and self.valid_hpb < 8
                and not ((self.use_pdl or self.fused_merge) and not self.direct_output)
            ):
                # H8 MMA computes padded rows, but the output pool is sized for
                # the actual TP shard. All cross-warp work is complete here.
                if (lane >> Int32(2)) >= Int32(self.valid_hpb):
                    _exit_thread()

            # mid_out[token, head_base + h, split, dim]: (HPB, D_V) view for this
            # (token, head_block, split). mid_out stride = (h*S*Dv, S*Dv, Dv, 1).
            out_o = cute.make_tensor(
                mid_out.iterator
                + token_idx.to(Int64) * Int64(self.mid_out_stride_row)
                + head_base_stage.to(Int64) * Int64(self.mid_out_stride_head)
                + split_idx.to(Int64) * Int64(self.mid_out_stride_split),
                cute.make_layout(
                    (t.hpb, t.d_v),
                    stride=(self.mid_out_stride_head, self.mid_out_stride_dim),
                ),
            )
            # mid_lse[token, head_base + h, split]: (HPB,) view.
            out_lse = cute.make_tensor(
                mid_lse.iterator
                + token_idx.to(Int64) * Int64(self.mid_lse_stride_row)
                + head_base_stage.to(Int64) * Int64(self.mid_lse_stride_head)
                + split_idx.to(Int64) * Int64(self.mid_lse_stride_split),
                cute.make_layout((t.hpb,), stride=(self.mid_lse_stride_head,)),
            )
            if cutlass.const_expr(
                self.native_dsv41_fp8
                and self.valid_hpb < 8
                and (self.use_pdl or self.fused_merge)
                and not self.direct_output
            ):
                if (lane >> Int32(2)) < Int32(self.valid_hpb):
                    s7_epilogue(
                        fin_acc_nope,
                        fin_acc_rope,
                        fin_gmax,
                        fin_gsum,
                        out_o,
                        out_lse,
                        warp_sel,
                        lane,
                        n_v_chunks=t.n_v_chunks,
                        v_chunk=t.quant_tile,
                        d_nope=t.d_nope,
                        d_rope=t.d_rope,
                        n_warps=(
                            4 if (self.native_h8 or self.native_h16) else math_warps
                        ),
                        valid_hpb=(8 if self.native_h16 else self.valid_hpb),
                        nt_per_warp_xv=t.nt_per_warp_xv,
                        v_has_rope=t.v_has_rope,
                        rope_tiles_per_warp=(
                            2 if (self.native_dsv4_h8 or self.native_dsv4_h16) else 1
                        ),
                        epilogue_mode=EPILOGUE_PARTIAL_WRITEBACK,
                        has_attn_sink=False,
                        attn_sink=attn_sink,
                        head_base=head_base_stage,
                    )
            else:
                s7_coalesced = cutlass.const_expr(
                    dsv41_bf16
                    and not self.native_h8
                    and not self.native_h16
                    and out_o.element_type == cutlass.BFloat16
                    and self.mid_out_aligned_16
                    and self.mid_out_stride_dim == 1
                    and self.mid_out_stride_row % 8 == 0
                    and self.mid_out_stride_head % 8 == 0
                    and self.mid_out_stride_split % 8 == 0
                    and t.d_v % 8 == 0
                    and self.valid_hpb * t.d_v * 2 <= L.kv_fp8_buf_bytes
                )
                if cutlass.const_expr(s7_coalesced):
                    # Ensure all math warps finish reading kv_fp8_addr on the
                    # final chunk (buf == 0 for kv_bufs == 1 or odd chunk count)
                    # before S7 reuses kv_fp8_addr for BF16 staging.
                    cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                s7_epilogue(
                    fin_acc_nope,
                    fin_acc_rope,
                    fin_gmax,
                    fin_gsum,
                    out_o,
                    out_lse,
                    warp_sel,
                    lane,
                    n_v_chunks=t.n_v_chunks,
                    v_chunk=t.quant_tile,
                    d_nope=t.d_nope,
                    d_rope=t.d_rope,
                    n_warps=(4 if (self.native_h8 or self.native_h16) else math_warps),
                    valid_hpb=(8 if self.native_h16 else self.valid_hpb),
                    nt_per_warp_xv=t.nt_per_warp_xv,
                    v_has_rope=t.v_has_rope,
                    rope_tiles_per_warp=(
                        2 if (self.native_dsv4_h8 or self.native_dsv4_h16) else 1
                    ),
                    epilogue_mode=(
                        EPILOGUE_FINAL_BF16
                        if self.direct_output
                        else EPILOGUE_PARTIAL_WRITEBACK
                    ),
                    has_attn_sink=(self.direct_output and self.has_attn_sink),
                    attn_sink=attn_sink,
                    head_base=head_base_stage,
                    fast_rcp=dsv41_bf16,
                    staging_base_addr=kv_fp8_addr if s7_coalesced else None,
                    d_v=t.d_v,
                    num_threads=self.math_threads,
                    barrier_id=3,
                    coalesced_output=s7_coalesced,
                    write_lse=self.write_lse,
                )
            if cutlass.const_expr(
                self.use_pdl and not self.direct_output and not self.fused_merge
            ):
                cute.arch.barrier(barrier_id=3, number_of_threads=self.math_threads)
                cute.arch.griddepcontrol_launch_dependents()

        # Lock-free last-CTA-wins atomic register-direct sink-merge (2 <= S <= 32).
        if cutlass.const_expr(self.fused_merge):
            if not is_io:
                arrive_slot = token_idx * Int32(self.total_h_blocks) + head_block
                is_last = _unified_split_arrive_elect_last(
                    split_arrive,
                    arrive_slot,
                    self.num_splits,
                    reduce_addr,
                    tid,
                    math_threads=self.math_threads,
                )
                if is_last != Uint32(0):
                    if cutlass.const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_launch_dependents()
                    coalesced_partials = cutlass.const_expr(
                        self.mid_out_aligned_16
                        and self.mid_out_stride_dim == 1
                        and self.mid_out_stride_row % 8 == 0
                        and self.mid_out_stride_head % 8 == 0
                        and self.mid_out_stride_split % 8 == 0
                    )
                    coalesced_final = cutlass.const_expr(
                        self.final_out_aligned_16
                        and self.output_stride_dim == 1
                        and self.output_stride_row % 8 == 0
                        and self.output_stride_head % 8 == 0
                    )
                    _unified_fused_register_direct_sink_merge(
                        mid_out,
                        mid_lse,
                        final_out,
                        final_lse,
                        attn_sink,
                        token_idx,
                        head_base,
                        warp_id,
                        lane,
                        valid_hpb=self.valid_hpb,
                        math_warps=self.math_threads // 32,
                        static_num_splits=self.num_splits,
                        has_sink=self.has_attn_sink,
                        write_final_lse=self.write_final_lse,
                        mid_out_stride_row=self.mid_out_stride_row,
                        mid_out_stride_head=self.mid_out_stride_head,
                        mid_out_stride_split=self.mid_out_stride_split,
                        mid_out_stride_dim=self.mid_out_stride_dim,
                        mid_lse_stride_row=self.mid_lse_stride_row,
                        mid_lse_stride_head=self.mid_lse_stride_head,
                        mid_lse_stride_split=self.mid_lse_stride_split,
                        output_stride_row=self.output_stride_row,
                        output_stride_head=self.output_stride_head,
                        output_stride_dim=self.output_stride_dim,
                        final_lse_stride_row=self.final_lse_stride_row,
                        final_lse_stride_head=self.final_lse_stride_head,
                        vector_partials=coalesced_partials,
                        vector_output=coalesced_final,
                    )


def _to_cute(x, dtype, align=16, dynamic_layout=False):
    if compile_only_launches_enabled() and hasattr(x, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        leading_dim = next(
            (idx for idx, stride in enumerate(x.stride()) if stride == 1), None
        )
        if dynamic_layout and x.ndim >= 1 and leading_dim is not None:
            shape = tuple(cute.sym_int(32) for _ in x.shape)
            strides = tuple(
                1 if idx == leading_dim else cute.sym_int(64) for idx in range(x.ndim)
            )
        else:
            shape, strides = tuple(x.shape), tuple(x.stride())
        return make_fake_tensor(dtype, shape, strides, assumed_align=align)
    c = from_dlpack(x, assumed_align=align)
    c.element_type = dtype
    if dynamic_layout and x.ndim >= 1:
        leading_dim = next(
            (idx for idx, stride in enumerate(x.stride()) if stride == 1), None
        )
        if leading_dim is not None:
            c = c.mark_layout_dynamic(leading_dim=leading_dim)
    return c


def _cache_base_tensor(cache: torch.Tensor) -> torch.Tensor:
    # Contiguous cache can use the historical flat view. Packed vLLM cache views
    # are non-contiguous tensors whose storage_offset points at this layer's
    # payload inside a larger packed block. Do not reshape those: reshape would
    # materialize a contiguous copy and lose the packed layout.
    if cache.is_contiguous():
        return cache.reshape(-1)
    if cache.ndim < 2:
        return cache

    # Kernels compute raw byte offsets as block * stride_kv_block + in-page byte.
    # Give Cute a 1-D view over the physical byte span for this layer so
    # pointer+offset arithmetic stays raw-address based while preserving the
    # original storage_offset. The explicit stride_kv_block argument still
    # carries the packed block stride; this view only defines the base pointer.
    span = 1
    for size, stride in zip(cache.shape, cache.stride(), strict=True):
        span += (int(size) - 1) * int(stride)
    return torch.as_strided(cache, size=(span,), stride=(1,))


def _cache_block_stride_bytes(
    cache: torch.Tensor,
    *,
    page_size: int,
    model_type: int,
    record_bytes: int | None = None,
) -> int:
    from b12x.attention._shared.mla.compressed_reference import (
        COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN,
    )

    if is_glm_model_type(model_type) or model_type == ModelType.DSV41:
        # GLM-family per-token contiguous record: 656B (ARBITRARY_FP32) or
        # 432B (NVFP4_E4M3). ``record_bytes`` comes from traits.kv_gmem_stride.
        rec = int(record_bytes) if record_bytes is not None else _GLM_KV_GMEM_STRIDE
        expected = int(page_size) * rec
    else:
        expected = int(page_size) * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN
    if is_glm_model_type(model_type) and cache.is_contiguous():
        return expected
    # Use the tensor's physical page stride for padded views.
    if cache.ndim >= 2:
        stride = int(cache.stride(0)) * int(cache.element_size())
        if stride < expected:
            raise ValueError(
                f"SM120 sparse MLA cache block stride {stride} is smaller than "
                f"page payload {expected}"
            )
        return stride
    return expected


def _topk_bucket(topk: int) -> int:
    """Coarse topk bucket for the compile key (chunks_per_split is the real
    specialization driver; the bucket just keeps the key compact)."""
    return 1 << (max(int(topk), 1) - 1).bit_length()


def _sparse_mla_decode_grid_flat_launch(
    q_all: torch.Tensor,
    kv_flat: torch.Tensor,
    swa_indices: torch.Tensor,
    mid_out: torch.Tensor,
    mid_lse: torch.Tensor,
    swa_len_t: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    model_type: int,
    compute_mode: int,
    scale_format: int,
    fp8_rope: bool,
    swa_page_size: int,
    topk: int,
    extra_topk: int,
    num_main_chunks: int,
    num_splits: int,
    chunks_per_split: int,
    stride_kv_block: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    grid_h_blocks: int,
    valid_hpb: int,
    head_block_offset: int,
    has_extra: bool,
    per_token_len: bool,
    latent_scale_per_token: bool = False,
    v41_fp8_internal: bool = False,
    v41_heads_per_block: int = 16,
    native_glm_h8_override: bool | None = None,
    native_dsv4_h8_override: bool | None = None,
    native_dsv4_h16_override: bool | None = None,
    native_dsv41_fp8_override: bool | None = None,
    vector_q_override: bool | None = None,
    indexed_page_table: torch.Tensor | None = None,
    indexed_num_pages: int = 0,
    attn_sink: torch.Tensor | None = None,
    direct_output: bool = False,
    write_lse: bool = True,
    use_pdl_override: bool | None = None,
    fused_merge: bool = False,
    final_out: torch.Tensor | None = None,
    final_lse: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    total_h_blocks: int = 1,
    cand_window: int = _CAND_WINDOW,
    kv_bufs: int = 2,
    balanced_splits: bool = False,
    total_chunks: int = 0,
    _prepared=None,
) -> None:
    q_head_dim = int(q_all.shape[-1])
    rows = int(q_all.shape[0])
    heads = int(q_all.shape[1])
    native_glm_h8 = (
        bool(native_glm_h8_override)
        if native_glm_h8_override is not None
        else bool(
            int(model_type) == int(ModelType.GLM_NSA)
            and heads == 8
            and int(valid_hpb) == 8
            and int(grid_h_blocks) == 1
            and int(head_block_offset) == 0
            and int(scale_format) != int(ScaleFormat.NVFP4_E4M3)
            and _env_glm_h8_native_enabled()
        )
    )
    native_dsv4_h8 = (
        bool(native_dsv4_h8_override)
        if native_dsv4_h8_override is not None
        else bool(int(model_type) == int(ModelType.DSV4) and int(valid_hpb) == 8)
    )
    native_dsv4_h16 = (
        bool(native_dsv4_h16_override)
        if native_dsv4_h16_override is not None
        else bool(
            int(model_type) == int(ModelType.DSV4)
            and int(valid_hpb) == 16
            and int(head_block_offset) == 0
            and (int(topk) + _CAND_WINDOW - 1) // _CAND_WINDOW
            + (int(extra_topk) + _CAND_WINDOW - 1) // _CAND_WINDOW
            <= _DSV4_H8_MAX_CHUNKS
            and bool(per_token_len)
            and _env_dsv4_h16_native_mode() is not False
        )
    )
    native_dsv41_fp8 = (
        bool(native_dsv41_fp8_override)
        if native_dsv41_fp8_override is not None
        else bool(int(model_type) == int(ModelType.DSV41) and bool(v41_fp8_internal))
    )
    native_h8 = (
        native_glm_h8
        or native_dsv4_h8
        or (native_dsv41_fp8 and int(v41_heads_per_block) == 8)
    )
    # Sixteen-byte Q staging needs unit dim stride and 16-byte-aligned rows.
    vector_q = (
        bool(vector_q_override)
        if vector_q_override is not None
        else bool(
            int(q_all.stride(2)) == 1
            and (int(q_all.stride(1)) * 2) % 16 == 0
            and (int(q_all.stride(0)) * 2) % 16 == 0
            and int(q_all.data_ptr()) % 16 == 0
        )
    )
    mid_out_aligned_16 = (
        int(mid_out.storage_offset()) * int(mid_out.element_size()) % 16 == 0
        if (compile_only_launches_enabled() and hasattr(mid_out, "fake_mode"))
        else int(mid_out.data_ptr()) % 16 == 0
    )
    mid_out_align = 16 if mid_out_aligned_16 else 2
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    if per_token_len:
        pertok_base = (
            _to_cute(q_all, cutlass.BFloat16, dynamic_layout=True),
            _to_cute(kv_flat, cutlass.Uint8, align=16),
            _to_cute(swa_indices, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(
                mid_out, cutlass.BFloat16, align=mid_out_align, dynamic_layout=True
            ),
            _to_cute(mid_lse, cutlass.Float32, align=4, dynamic_layout=True),
            Float32(float(sm_scale) * LOG2_E),
            Float32(float(latent_scale)),
            _to_cute(swa_len_t, cutlass.Int32, align=4, dynamic_layout=True),
            Int64(stride_kv_block),
        )
        if has_extra:
            args = pertok_base + (
                _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
                _to_cute(extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True),
                _to_cute(extra_len_t, cutlass.Int32, align=4, dynamic_layout=True),
                Int32(num_main_chunks),
                Int64(stride_extra_kv_block),
                Int32(rows),
                stream,
            )
        else:
            args = pertok_base + (Int32(rows), stream)
    else:
        base_args = (
            _to_cute(q_all, cutlass.BFloat16, dynamic_layout=True),
            _to_cute(kv_flat, cutlass.Uint8, align=16),
            _to_cute(swa_indices, cutlass.Int32, align=4, dynamic_layout=True),
            _to_cute(
                mid_out, cutlass.BFloat16, align=mid_out_align, dynamic_layout=True
            ),
            _to_cute(mid_lse, cutlass.Float32, align=4, dynamic_layout=True),
            Float32(float(sm_scale) * LOG2_E),
            Float32(float(latent_scale)),
            Int32(topk),
            Int64(stride_kv_block),
        )
        if has_extra:
            args = base_args + (
                _to_cute(extra_kv_flat, cutlass.Uint8, align=16),
                _to_cute(extra_indices_t, cutlass.Int32, align=4, dynamic_layout=True),
                Int32(extra_topk),
                Int32(num_main_chunks),
                Int64(stride_extra_kv_block),
                Int32(rows),
                stream,
            )
        else:
            args = base_args + (Int32(rows), stream)

    fused_mapping = (
        int(model_type) == int(ModelType.DSV41)
        and bool(has_extra)
        and bool(per_token_len)
        and not bool(v41_fp8_internal)
    )
    if fused_mapping:
        if indexed_page_table is None:
            table_flat = extra_indices_t.view(-1)
            table_width, table_stride = -1, 0
        else:
            table_width, table_stride = (
                int(indexed_page_table.shape[1]),
                int(indexed_page_table.stride(0)),
            )
            table_flat = (
                extra_indices_t.view(-1)
                if table_width == 0
                else indexed_page_table.as_strided((table_width,), (1,))
                if table_stride == 0
                else indexed_page_table.view(-1)
            )
        args = (
            args[:-2]
            + (
                _to_cute(table_flat, cutlass.Int32, align=4, dynamic_layout=True),
                Int32(table_width),
                Int64(table_stride),
                Int64(indexed_num_pages),
            )
            + args[-2:]
        )

    direct_output = bool(direct_output)
    fused_merge = bool(fused_merge)
    has_attn_sink = bool((direct_output or fused_merge) and attn_sink is not None)
    write_final_lse = bool(fused_merge and write_lse)
    write_lse_arg = bool((not direct_output and not fused_merge) or write_lse)
    sink_t = attn_sink if has_attn_sink else mid_lse.as_strided((1,), (1,))
    if fused_merge:
        if final_out is None:
            raise ValueError("UnifiedDecodeKernel fused_merge requires final_out")
        final_out_t = final_out
        if write_final_lse:
            if final_lse is None:
                raise ValueError(
                    "UnifiedDecodeKernel fused_merge with write_lse=True requires final_lse"
                )
            final_lse_t = final_lse
        else:
            final_lse_t = mid_lse.as_strided((1,), (1,))
        arrive_t = _normalize_unified_split_arrive(
            split_arrive, max(1, rows) * max(1, int(total_h_blocks))
        )
    else:
        final_out_t = mid_out.as_strided((1,), (1,))
        final_lse_t = mid_lse.as_strided((1,), (1,))
        arrive_t = final_lse_t.view(torch.int32)
    final_out_aligned_16 = (
        (
            int(final_out_t.storage_offset()) * int(final_out_t.element_size()) % 16
            == 0
            if (compile_only_launches_enabled() and hasattr(final_out_t, "fake_mode"))
            else int(final_out_t.data_ptr()) % 16 == 0
        )
        if fused_merge
        else mid_out_aligned_16
    )
    final_out_align = 16 if final_out_aligned_16 else 2
    args = (
        args[:-2]
        + (
            _to_cute(sink_t, cutlass.Float32, align=4, dynamic_layout=True),
            _to_cute(
                final_out_t,
                cutlass.BFloat16,
                align=final_out_align,
                dynamic_layout=True,
            ),
            _to_cute(final_lse_t, cutlass.Float32, align=4, dynamic_layout=True),
            _to_cute(arrive_t, cutlass.Int32, align=4, dynamic_layout=True),
        )
        + args[-2:]
    )

    # A published launch already owns the exact executable.  Its runtime ABI is
    # the pointer/scalar tuple above; do not rebuild traits, layouts, kernels, or
    # compile keys on serving replay.
    if _prepared is not None:
        return run_compiled(_prepared, args)

    cw = int(cand_window)
    bufs = int(kv_bufs)
    if cw not in (_CAND_WINDOW, _CAND_WINDOW_32):
        raise ValueError(
            f"UnifiedDecodeKernel cand_window must be {_CAND_WINDOW} or {_CAND_WINDOW_32}, got {cw}"
        )
    if bufs not in (1, 2):
        raise ValueError(f"UnifiedDecodeKernel kv_bufs must be 1 or 2, got {bufs}")
    if bufs == 1 and cw != _CAND_WINDOW_32:
        raise ValueError("UnifiedDecodeKernel kv_bufs=1 requires cand_window=32")

    traits = make_unified_traits(
        int(model_type),
        int(compute_mode),
        int(scale_format),
        fp8_rope=bool(fp8_rope),
        latent_scale_per_token=bool(latent_scale_per_token),
        has_extra_cache=bool(has_extra),
    )
    if native_dsv41_fp8:
        traits = replace(
            traits,
            compute_mode=ComputeMode.FP8,
            fp8_internal=True,
            q_nope_stride=528,
            kv_smem_stride=624,
        )
    if native_h8:
        # Four warps cover 4*16 candidates in swapped QK.  PV keeps the same
        # output coverage with twice the H16 N-tiles per warp.
        traits = replace(
            traits,
            nt_per_warp_xv=int(traits.nt_per_warp_xv) * 2,
            math_threads=128,
            block_threads=160,
        )
    elif native_dsv4_h16 or native_dsv41_fp8:
        # Two H8 groups retain group-private Q/reduction/P/W staging.
        traits = replace(traits, nt_per_warp_xv=int(traits.nt_per_warp_xv) * 2)
    if cw == _CAND_WINDOW_32:
        if not (
            int(traits.model_type) == int(ModelType.DSV41)
            and not native_dsv41_fp8
            and not native_h8
            and not native_dsv4_h16
        ):
            raise ValueError(
                "cand_window=32 is only supported for DSV4.1 BF16 UnifiedDecodeKernel"
            )
        traits = replace(
            traits,
            bi=_CAND_WINDOW_32,
            kv_bufs=bufs,
            bulk_tx_bytes=_CAND_WINDOW_32 * 528,
            nt_per_warp_xv=int(traits.nt_per_warp_xv) * 2,
            math_threads=128,
            block_threads=160,
        )
    min_blocks_per_mp = 2 if (cw == _CAND_WINDOW_32 and bufs == 1) else 1
    layout = make_smem_layout(traits)
    hpb = int(traits.hpb)
    d_v = int(traits.d_v)

    use_pdl = (
        bool(use_pdl_override)
        if use_pdl_override is not None
        else sm120_consumer_pdl_enabled(
            q_all.device, env_var="B12X_MLA_DECODE_PDL", default=True
        )
    )
    kernel = UnifiedDecodeKernel(
        traits,
        layout,
        int(swa_page_size),
        int(chunks_per_split),
        h_blocks=int(grid_h_blocks),
        num_splits=int(num_splits),
        num_heads=heads,
        q_head_dim=q_head_dim,
        topk=topk,
        extra_topk=extra_topk,
        q_stride=tuple(q_all.stride()),
        swa_indices_stride0=int(swa_indices.stride(0)),
        extra_indices_stride0=int(extra_indices_t.stride(0)),
        mid_out_stride=tuple(mid_out.stride()),
        mid_lse_stride=tuple(mid_lse.stride()),
        has_extra=bool(has_extra),
        pbs_extra=int(pbs_extra),
        valid_hpb=int(valid_hpb),
        head_block_offset=int(head_block_offset),
        per_token_len=bool(per_token_len),
        native_glm_h8=native_glm_h8,
        native_dsv4_h8=native_dsv4_h8,
        native_dsv4_h16=native_dsv4_h16,
        native_dsv41_fp8=native_dsv41_fp8,
        vector_q=vector_q,
        direct_output=direct_output,
        fused_merge=fused_merge,
        output_stride=tuple(final_out.stride()) if fused_merge else (0, 0, 1),
        final_lse_stride=(tuple(final_lse.stride()) if write_final_lse else (0, 1)),
        total_h_blocks=int(total_h_blocks),
        balanced_splits=bool(balanced_splits),
        total_chunks=int(total_chunks),
        min_blocks_per_mp=int(min_blocks_per_mp),
        has_attn_sink=has_attn_sink,
        write_lse=write_lse_arg,
        use_pdl=use_pdl,
        mid_out_aligned_16=mid_out_aligned_16,
        final_out_aligned_16=final_out_aligned_16,
    )
    spec_fields = [
        key_field("model_type", traits.model_type),
        key_field("compute_mode", traits.compute_mode),
        key_field("scale_format", traits.scale_format),
        key_field("fp8_rope", int(traits.fp8_rope)),
        key_field("latent_scale_per_token", int(traits.latent_scale_per_token)),
        key_field("num_heads", heads),
        key_field("hpb", hpb),
        key_field("valid_hpb", int(valid_hpb)),
        key_field("head_block_offset", int(head_block_offset)),
        key_field("grid_h_blocks", int(grid_h_blocks)),
        key_field("num_splits", int(num_splits)),
        key_field("chunks_per_split", int(chunks_per_split)),
        key_field("page_block_size", int(swa_page_size)),
        key_field("topk_bucket", _topk_bucket(topk)),
        key_field("has_extra", int(has_extra)),
        key_field("pbs_extra", int(pbs_extra)),
        key_field("extra_topk_bucket", _topk_bucket(extra_topk) if has_extra else 0),
        key_field("per_token_len", int(per_token_len)),
        key_field("fused_mapping", int(fused_mapping)),
        key_field("native_glm_h8", int(native_glm_h8)),
        key_field("native_dsv4_h8", int(native_dsv4_h8)),
        key_field("native_dsv4_h16", int(native_dsv4_h16)),
        key_field("native_dsv41_fp8", int(native_dsv41_fp8)),
        key_field("vector_q", int(vector_q)),
        key_field("v41_fp8_internal", int(v41_fp8_internal)),
        key_field("v41_heads_per_block", int(v41_heads_per_block)),
        key_field("direct_output", int(direct_output)),
        key_field("fused_merge", int(fused_merge)),
        key_field("write_final_lse", int(write_final_lse)),
        key_field("total_h_blocks", int(total_h_blocks)),
        key_field("cand_window", cw),
        key_field("kv_bufs", bufs),
        key_field("balanced_splits", int(balanced_splits)),
        key_field("total_chunks", int(total_chunks) if balanced_splits else 0),
        key_field("min_blocks_per_mp", int(min_blocks_per_mp)),
        key_field("has_attn_sink", int(has_attn_sink)),
        key_field("write_lse", int(write_lse_arg)),
        key_field("use_pdl", int(use_pdl)),
        key_field("mid_out_aligned_16", int(mid_out_aligned_16)),
        key_field("final_out_aligned_16", int(final_out_aligned_16)),
        tensor_key(
            "q_all",
            q_all,
            dims=(
                DimKey.dynamic(),
                DimKey.exact(heads),
                DimKey.exact(q_head_dim),
            ),
        ),
        tensor_key(
            "swa_indices",
            swa_indices,
            dims=(DimKey.dynamic(), DimKey.bucket(topk)),
        ),
        tensor_key(
            "mid_out",
            mid_out,
            dims=(
                DimKey.dynamic(),
                DimKey.exact(heads),
                DimKey.bucket(num_splits),
                DimKey.exact(d_v),
            ),
        ),
        tensor_key(
            "mid_lse",
            mid_lse,
            dims=(
                DimKey.dynamic(),
                DimKey.exact(heads),
                DimKey.bucket(num_splits),
            ),
        ),
    ]
    if has_extra:
        spec_fields.append(
            tensor_key(
                "extra_indices",
                extra_indices_t,
                dims=(DimKey.dynamic(), DimKey.bucket(max(extra_topk, 1))),
            )
        )
    if per_token_len:
        spec_fields.append(
            tensor_key("topk_length", swa_len_t, dims=(DimKey.dynamic(),))
        )
        if has_extra:
            spec_fields.append(
                tensor_key(
                    "extra_topk_length",
                    extra_len_t,
                    dims=(DimKey.dynamic(),),
                )
            )
    if fused_merge:
        spec_fields.append(
            tensor_key(
                "final_out",
                final_out,
                dims=(DimKey.dynamic(), DimKey.exact(heads), DimKey.exact(d_v)),
            )
        )
        if write_final_lse:
            spec_fields.append(
                tensor_key(
                    "final_lse",
                    final_lse,
                    dims=(DimKey.dynamic(), DimKey.exact(heads)),
                )
            )
    compile_spec = KernelCompileSpec.from_fields(
        "attention.mla.sm120.decode",
        # v18: latent_scale == 1.0 is folded out at trace time, producing a
        # cubin without the outer-scale multiply; the identity and dynamic
        # variants must not share a cache entry.
        # v19: latent_scale_per_token joins the key (per-candidate fp32 scale
        # read from kv_sc smem). In that mode the launch scalar is dead, so the
        # identity fold is forced ON -- no per-scalar variants get compiled.
        # v20: vector_q joins the key (16-byte Q staging on the eight-head paths).
        # v21: single-barrier H8 softmax reduce, packed bf16x2 partial stores,
        # candidate-permuted PV K axis.
        # v22: length-independent prologue (early Q staging and first-chunk
        # index preload) and the packed H8 producer with overlapped footer.
        # v25: merge kernel rewrite (merge.py), keyed here for cache hygiene.
        # v26: generic-arm vector Q staging, GLM_NEXT packed producer, and the
        # permuted PV K axis in the generic PV stage.
        # v27: single-barrier generic softmax reduce.
        # v28: GLM two-pass PV stages HIGH and LOW together and reuses V fragments.
        # v29: speculative first-chunk copies; packed 16-head GLM_NSA staging.
        # v30: empty-split exit arrives on the speculative stage before waiting.
        # v31: vector Q staging excluded for NVFP4 (BF16 Q) caches.
        # v32: speculative first-chunk copies gated on the split being active.
        # v33: paired-lane NVFP4/V4.1 PV dequantization.
        # v34: one packed load/conversion per V4.1 SWA pair.
        # v35: native shared byte loads for packed dequantization.
        # v53: V4.1 execution precision and head grouping are plan-specialized.
        # v54: NVFP4/V4.1 BF16 vector Q load, #142 V4.1 BF16 source-split + 304B
        # indexed stride, overlapped V4.1 FP8 bulk IO, and num_splits==1
        # EPILOGUE_FINAL_BF16 direct output with attn_sink fold (merge bypass).
        # v55: unified DSV4.1 BF16 consumer loop and single-path predicated S1/S6
        # dequant (halves SASS .text and eliminates cold I-cache P=8 regression).
        # v56: consumer-side SM120 PDL (use_pdl + griddepcontrol_wait/launch_dependents).
        # v57: coherent Q loads when consumer PDL is enabled (no ld.global.nc).
        # v58: synchronize CTA/math warps after epilogue stores before launch_dependents.
        # v59: L2::evict_first cache hint on cp.async.bulk KV payload gathers.
        # v60: fence async.shared proxy before empty-mbarrier consumer release.
        # v61: emit mbarrier_init_fence before CTA barrier after mbarrier_init.
        # v62: use explicit Int64 element offsets in empty-split mid_out/mid_lse stores.
        # v63: emit producer-warp sync_warp around SMEM-write arrives and expect_tx.
        # v64: M2 invalid tail-gather skip, M3 LDS.128+shfl SWA QK, last-chunk barrier
        # elision, and direct_output return_lse=False LSE skip.
        # v65: coalesced S7 partial writeback on DSV4.1 BF16, opt-in fused
        # last-CTA-wins atomic register-direct sink-merge (2-pass 4-split
        # L2-pipelined), and BI=32 (cw32) balanced split-KV wave planning.
        65,
        key_field(
            "latent_scale_identity",
            int(float(latent_scale) == 1.0 or bool(latent_scale_per_token)),
        ),
        *spec_fields,
    )
    if fused_mapping:
        entry = kernel.call_mapped_extra_pertok
    elif per_token_len:
        entry = kernel.call_extra_pertok if has_extra else kernel.call_pertok
    else:
        entry = kernel.call_extra if has_extra else kernel
    if _prepared is not None:
        return run_compiled(_prepared, args)
    return b12x_launch(
        entry,
        compile_spec=compile_spec,
        compile_args=args,
        runtime_args=args,
    )


@torch.library.custom_op(
    "b12x::sparse_mla_sm120_decode_grid",
    mutates_args=("mid_out", "mid_lse", "final_out", "final_lse", "split_arrive"),
)
def _sparse_mla_decode_grid_op(
    q_all: torch.Tensor,
    kv_flat: torch.Tensor,
    swa_indices: torch.Tensor,
    mid_out: torch.Tensor,
    mid_lse: torch.Tensor,
    swa_len_t: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    model_type: int,
    compute_mode: int,
    scale_format: int,
    fp8_rope: bool,
    swa_page_size: int,
    topk: int,
    extra_topk: int,
    num_main_chunks: int,
    num_splits: int,
    chunks_per_split: int,
    stride_kv_block: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    grid_h_blocks: int,
    valid_hpb: int,
    head_block_offset: int,
    has_extra: bool,
    per_token_len: bool,
    latent_scale_per_token: bool = False,
    v41_fp8_internal: bool = False,
    v41_heads_per_block: int = 16,
    attn_sink: torch.Tensor | None = None,
    direct_output: bool = False,
    write_lse: bool = True,
    fused_merge: bool = False,
    final_out: torch.Tensor | None = None,
    final_lse: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    total_h_blocks: int = 1,
    cand_window: int = _CAND_WINDOW,
    kv_bufs: int = 2,
    balanced_splits: bool = False,
    total_chunks: int = 0,
) -> None:
    _sparse_mla_decode_grid_flat_launch(
        q_all,
        kv_flat,
        swa_indices,
        mid_out,
        mid_lse,
        swa_len_t,
        extra_kv_flat,
        extra_indices_t,
        extra_len_t,
        sm_scale,
        latent_scale,
        model_type,
        compute_mode,
        scale_format,
        fp8_rope,
        swa_page_size,
        topk,
        extra_topk,
        num_main_chunks,
        num_splits,
        chunks_per_split,
        stride_kv_block,
        pbs_extra,
        stride_extra_kv_block,
        grid_h_blocks,
        valid_hpb,
        head_block_offset,
        has_extra,
        per_token_len,
        latent_scale_per_token,
        v41_fp8_internal,
        v41_heads_per_block,
        attn_sink=attn_sink,
        direct_output=direct_output,
        write_lse=write_lse,
        fused_merge=fused_merge,
        final_out=final_out,
        final_lse=final_lse,
        split_arrive=split_arrive,
        total_h_blocks=total_h_blocks,
        cand_window=cand_window,
        kv_bufs=kv_bufs,
        balanced_splits=balanced_splits,
        total_chunks=total_chunks,
    )


@_sparse_mla_decode_grid_op.register_fake
def _sparse_mla_decode_grid_fake(
    q_all: torch.Tensor,
    kv_flat: torch.Tensor,
    swa_indices: torch.Tensor,
    mid_out: torch.Tensor,
    mid_lse: torch.Tensor,
    swa_len_t: torch.Tensor,
    extra_kv_flat: torch.Tensor,
    extra_indices_t: torch.Tensor,
    extra_len_t: torch.Tensor,
    sm_scale: float,
    latent_scale: float,
    model_type: int,
    compute_mode: int,
    scale_format: int,
    fp8_rope: bool,
    swa_page_size: int,
    topk: int,
    extra_topk: int,
    num_main_chunks: int,
    num_splits: int,
    chunks_per_split: int,
    stride_kv_block: int,
    pbs_extra: int,
    stride_extra_kv_block: int,
    grid_h_blocks: int,
    valid_hpb: int,
    head_block_offset: int,
    has_extra: bool,
    per_token_len: bool,
    latent_scale_per_token: bool = False,
    v41_fp8_internal: bool = False,
    v41_heads_per_block: int = 16,
    attn_sink: torch.Tensor | None = None,
    direct_output: bool = False,
    write_lse: bool = True,
    fused_merge: bool = False,
    final_out: torch.Tensor | None = None,
    final_lse: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    total_h_blocks: int = 1,
    cand_window: int = _CAND_WINDOW,
    kv_bufs: int = 2,
    balanced_splits: bool = False,
    total_chunks: int = 0,
) -> None:
    return None


@dataclass(frozen=True)
class UnifiedDecodeLaunch:
    """Immutable decode lowering and resident launchers selected during preparation."""

    traits: UnifiedMLATraits
    rows: int
    heads: int
    topk: int
    extra_topk: int
    swa_page_size: int
    indexed_page_size: int | None
    max_chunks: int
    num_chunks: int
    num_splits: int
    chunks_per_split: int
    native_dsv4_h8: bool
    native_dsv4_h16: bool
    native_glm_h8: bool
    native_dsv41_fp8: bool
    v41_heads_per_block: int
    hpb: int
    h_blocks: int
    h_blocks_full: int
    rem_heads: int
    has_extra: bool
    has_attn_sink: bool
    return_lse: bool
    sm_count: int
    vector_q: bool
    grid_programs: tuple[object, ...] = ()
    merge_program: object | None = None
    lse_program: object | None = None
    direct_output: bool = False
    unified_fused_merge: bool = False
    cand_window: int = _CAND_WINDOW
    kv_bufs: int = 2
    balanced_splits: bool = False
    native_dsv41_h24: bool = False
    h24_fused_merge: bool = False
    h24_cw32: bool = False
    h24_cw32_main_chunks: int = 0
    h24_cw32_splits: int = 0
    h24_q_rope: bool = False
    h24_split_swa: bool = False
    h24_kv_ready_before_pdl: bool = False


def prepare_unified_decode_launch(
    *,
    q_all: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    workspace,
    swa_page_size: int,
    sm_count: int,
    q_alignment: int | None = None,
    indexed_k_cache: torch.Tensor | None = None,
    indexed_indices: torch.Tensor | None = None,
    indexed_page_size: int | None = None,
    attn_sink: torch.Tensor | None = None,
    forced_num_splits: int | None = None,
    scale_format_override: int | None = None,
    model_type_override: int | None = None,
    fp8_rope_override: bool | None = None,
    latent_scale_per_token: bool = False,
    v41_compute_mode: str = "fp8",
    v41_heads_per_block: int | None = None,
    dsv4_heads_per_block: int | None = None,
    traits_override: UnifiedMLATraits | None = None,
    return_lse: bool = False,
    controls=None,
    q_angles_present: bool = False,
    split_swa_present: bool = False,
    kv_ready_before_pdl: bool = False,
    use_h24: bool | None = None,
    latent_scale: float = 1.0,
    fused_merge: bool | None = None,
    cand_window: int | None = None,
    kv_bufs: int | None = None,
    native_glm_h8_override: bool | None = None,
) -> UnifiedDecodeLaunch:
    has_extra = indexed_k_cache is not None or indexed_indices is not None
    if has_extra != (
        indexed_k_cache is not None
        and indexed_indices is not None
        and indexed_page_size is not None
    ):
        raise ValueError(
            "prepared unified decode requires the complete indexed-cache tuple"
        )
    rows, heads, q_head_dim = map(int, q_all.shape)
    if q_head_dim not in (_DSV4_HEAD_DIM, _GLM_HEAD_DIM) or rows <= 0 or heads <= 0:
        raise ValueError("invalid prepared unified decode q geometry")
    traits = (
        traits_override
        if traits_override is not None
        else resolve_unplanned_traits(
            q_head_dim,
            swa_k_cache.dtype,
            int(swa_k_cache.shape[-1]),
            model_type=model_type_override,
            scale_format=scale_format_override,
            fp8_rope=fp8_rope_override,
            latent_scale_per_token=bool(latent_scale_per_token),
            has_extra_cache=bool(has_extra),
        )
    )
    if has_extra and int(traits.model_type) not in (
        ModelType.DSV4,
        ModelType.DSV41,
        ModelType.GLM_NSA,
    ):
        raise ValueError(
            "prepared unified decode dual-cache supports ModelType.DSV4, "
            f"ModelType.DSV41, and ModelType.GLM_NSA; got {traits.model_type!r}"
        )
    if int(traits.model_type) == int(ModelType.DSV41):
        if v41_compute_mode not in ("bf16", "fp8"):
            raise ValueError("v41_compute_mode must be 'bf16' or 'fp8'")
        if v41_heads_per_block is None:
            v41_heads_per_block = 16 if heads % 16 == 0 else 8
        if int(v41_heads_per_block) not in (8, 16):
            raise ValueError("V4.1 heads_per_block must be 8 or 16")
        if v41_compute_mode == "fp8":
            traits = replace(traits, compute_mode=ComputeMode.FP8, fp8_internal=True)
    else:
        if v41_compute_mode != "fp8" or v41_heads_per_block is not None:
            raise ValueError("V4.1 execution controls require ModelType.DSV41")
    topk = int(swa_indices.shape[1])
    extra_topk = int(indexed_indices.shape[1]) if has_extra else 0
    max_chunks = int(workspace.max_chunks_per_row)
    dsv4_h16_allowed = bool(
        int(traits.model_type) == int(ModelType.DSV4)
        and heads % 16 == 0
        and (topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        + (extra_topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        <= _DSV4_H8_MAX_CHUNKS
    )
    h8_chunks, h8_splits, _ = plan_unified_decode_splits(
        topk=topk,
        extra_topk=extra_topk,
        max_chunks=max_chunks,
        forced_num_splits=forced_num_splits,
        num_tokens=rows,
        h_blocks=max(1, heads // 8),
        sm_count=sm_count,
    )
    if dsv4_heads_per_block is not None:
        if int(traits.model_type) != int(ModelType.DSV4):
            raise ValueError(
                "dsv4_heads_per_block execution control requires ModelType.DSV4"
            )
        if type(dsv4_heads_per_block) is not int or dsv4_heads_per_block not in (8, 16):
            raise ValueError("DSV4 heads_per_block must be 8 or 16")
        if dsv4_heads_per_block == 16 and not dsv4_h16_allowed:
            raise ValueError(
                "DSV4 heads_per_block=16 requires heads % 16 == 0 and "
                f"total chunks <= {_DSV4_H8_MAX_CHUNKS}"
            )
        if dsv4_heads_per_block == 8 and not (
            heads % 8 == 0 and h8_chunks <= _DSV4_H8_MAX_CHUNKS
        ):
            raise ValueError(
                "DSV4 heads_per_block=8 requires heads % 8 == 0 and "
                f"total chunks <= {_DSV4_H8_MAX_CHUNKS}"
            )
        native_dsv4_h16 = dsv4_heads_per_block == 16
        native_dsv4_h8 = dsv4_heads_per_block == 8
    else:
        h16_mode = _env_dsv4_h16_native_mode()
        native_dsv4_h16 = bool(
            dsv4_h16_allowed
            and (
                _dsv4_h16_auto(
                    rows=rows,
                    heads=heads,
                    num_chunks=h8_chunks,
                    h8_num_splits=h8_splits,
                    sm_count=sm_count,
                )
                if h16_mode is None
                else h16_mode
            )
        )
        native_dsv4_h8 = bool(
            int(traits.model_type) == int(ModelType.DSV4)
            and heads % 8 == 0
            and h8_chunks <= _DSV4_H8_MAX_CHUNKS
            and not native_dsv4_h16
        )
    glm_h8_allowed = (
        int(traits.model_type) == int(ModelType.GLM_NSA)
        and heads == 8
        and int(traits.scale_format) != int(ScaleFormat.NVFP4_E4M3)
    )
    if native_glm_h8_override is not None:
        if type(native_glm_h8_override) is not bool:
            raise TypeError("native_glm_h8_override must be a bool or None")
        if native_glm_h8_override and not glm_h8_allowed:
            raise ValueError(
                "native_glm_h8_override=True requires ModelType.GLM_NSA, "
                "heads == 8, and non-NVFP4 scale_format"
            )
        native_glm_h8 = bool(native_glm_h8_override)
    else:
        native_glm_h8 = bool(glm_h8_allowed and _env_glm_h8_native_enabled())
    native_dsv41_fp8 = bool(
        int(traits.model_type) == int(ModelType.DSV41) and traits.fp8_internal
    )
    from .h24_decode import (
        is_h24_decode_eligible,
        should_use_cw32,
        should_use_fused_merge,
    )

    native_dsv41_h24 = bool(
        use_h24 is not False
        and is_h24_decode_eligible(
            q_all=q_all,
            model_type=int(traits.model_type),
            compute_mode=int(traits.compute_mode),
            scale_format=int(traits.scale_format),
            fp8_rope=bool(traits.fp8_rope),
            per_token_len=True,
            latent_scale_per_token=bool(traits.latent_scale_per_token),
            v41_fp8_internal=native_dsv41_fp8,
            topk=topk,
            has_extra=has_extra,
            extra_topk=extra_topk,
            latent_scale=float(latent_scale),
        )
    )
    if native_dsv41_h24:
        hpb = 24
        h_blocks_full = 1
        rem_heads = 0
        h_blocks = 1
    else:
        hpb = (
            int(v41_heads_per_block)
            if native_dsv41_fp8
            else (8 if native_dsv4_h8 else 16)
        )
        h_blocks_full, rem_heads = divmod(heads, hpb)
        h_blocks = h_blocks_full + bool(rem_heads)
    preferred = (
        _dsv4_spark_short_gather_num_splits(
            rows=rows,
            heads=heads,
            num_chunks=h8_chunks,
            sm_count=sm_count,
            native_dsv4_h16=native_dsv4_h16,
        )
        if int(traits.model_type) == int(ModelType.DSV4)
        else None
    )
    num_chunks, num_splits, chunks_per_split = plan_unified_decode_splits(
        topk=topk,
        extra_topk=extra_topk,
        max_chunks=max_chunks,
        forced_num_splits=forced_num_splits,
        num_tokens=rows,
        h_blocks=h_blocks,
        sm_count=sm_count,
        preferred_num_splits=preferred,
    )
    planned_cw = _CAND_WINDOW
    planned_kv_bufs = 2
    planned_balanced = False
    if not native_dsv41_h24:
        (
            planned_cw,
            planned_kv_bufs,
            num_chunks,
            num_splits,
            chunks_per_split,
            planned_balanced,
        ) = plan_unified_cw32_splits(
            model_type=int(traits.model_type),
            native_dsv41_fp8=native_dsv41_fp8,
            native_dsv41_h24=native_dsv41_h24,
            topk=topk,
            extra_topk=extra_topk,
            has_extra=has_extra,
            max_chunks=max_chunks,
            num_tokens=rows,
            h_blocks=h_blocks,
            sm_count=sm_count,
            cw64_splits=num_splits,
            cw64_cps=chunks_per_split,
            forced_num_splits=forced_num_splits,
            return_lse=bool(return_lse),
            cand_window_override=cand_window,
            kv_bufs_override=kv_bufs,
        )
    direct_output = num_splits == 1
    h24_cw32 = False
    h24_cw32_main = 0
    h24_cw32_splits = 0
    h24_fused_merge = False
    unified_fused_merge = False
    if native_dsv41_h24:
        h24_cw32, h24_cw32_main, h24_cw32_splits = should_use_cw32(
            rows,
            has_extra=has_extra,
            topk=topk,
            extra_topk=extra_topk,
            num_splits=num_splits,
            chunks_per_split=chunks_per_split,
            max_chunks_per_row=max_chunks,
            direct_output=direct_output,
            return_lse=bool(return_lse),
            sm_count=sm_count,
        )
        h24_fused_merge = bool(
            not direct_output
            and not h24_cw32
            and not bool(return_lse)
            and should_use_fused_merge(rows, num_splits)
        )
    else:
        if fused_merge is not None:
            unified_fused_merge = bool(fused_merge)
            if unified_fused_merge and (
                direct_output
                or not (2 <= num_splits <= _UNIFIED_FUSED_MERGE_MAX_SPLITS)
            ):
                raise ValueError(
                    "UnifiedDecodeKernel fused_merge requires "
                    f"2 <= num_splits <= {_UNIFIED_FUSED_MERGE_MAX_SPLITS}, "
                    f"got {num_splits}"
                )
        elif not direct_output:
            unified_fused_merge = should_use_unified_fused_merge(
                model_type=int(traits.model_type),
                num_splits=num_splits,
                direct_output=direct_output,
                return_lse=bool(return_lse),
                cand_window=planned_cw,
                forced_num_splits=forced_num_splits,
                sm_count=sm_count,
            )
    return UnifiedDecodeLaunch(
        traits=traits,
        rows=rows,
        heads=heads,
        topk=topk,
        extra_topk=extra_topk,
        swa_page_size=int(swa_page_size),
        indexed_page_size=indexed_page_size,
        max_chunks=max_chunks,
        num_chunks=num_chunks,
        num_splits=num_splits,
        chunks_per_split=chunks_per_split,
        native_dsv4_h8=native_dsv4_h8,
        native_dsv4_h16=native_dsv4_h16,
        native_glm_h8=native_glm_h8,
        native_dsv41_fp8=native_dsv41_fp8,
        v41_heads_per_block=int(v41_heads_per_block or 16),
        hpb=hpb,
        h_blocks=h_blocks,
        h_blocks_full=h_blocks_full,
        rem_heads=rem_heads,
        has_extra=has_extra,
        has_attn_sink=attn_sink is not None,
        return_lse=bool(return_lse),
        sm_count=int(sm_count),
        vector_q=bool(
            int(q_all.stride(2)) == 1
            and (int(q_all.stride(1)) * 2) % 16 == 0
            and (int(q_all.stride(0)) * 2) % 16 == 0
            and (int(q_all.data_ptr()) if q_alignment is None else q_alignment) % 16
            == 0
        ),
        direct_output=direct_output,
        unified_fused_merge=unified_fused_merge,
        cand_window=planned_cw,
        kv_bufs=planned_kv_bufs,
        balanced_splits=planned_balanced,
        native_dsv41_h24=native_dsv41_h24,
        h24_fused_merge=h24_fused_merge,
        h24_cw32=h24_cw32,
        h24_cw32_main_chunks=h24_cw32_main,
        h24_cw32_splits=h24_cw32_splits,
        h24_q_rope=bool(native_dsv41_h24 and q_angles_present),
        h24_split_swa=bool(native_dsv41_h24 and split_swa_present),
        h24_kv_ready_before_pdl=bool(
            native_dsv41_h24
            and split_swa_present
            and not has_extra
            and kv_ready_before_pdl
        ),
    )


def compile_unified_decode_launch(
    *, prepared: UnifiedDecodeLaunch, **run_kwargs
) -> UnifiedDecodeLaunch:
    """Resolve every native decode path and retain its executable launchers.

    ``run_kwargs`` is deliberately the exact ``run_unified_decode`` invocation
    ABI.  This keeps optional length, sink, tail-head, merge, and final-LSE
    routes tied to the metadata that will execute at replay.
    """
    if not isinstance(prepared, UnifiedDecodeLaunch):
        raise TypeError("prepared must be a UnifiedDecodeLaunch")
    from b12x._lib.compile_plan import compile_only_launches

    resolved: list[object] = []
    with compile_only_launches():
        run_unified_decode(prepared=prepared, resolved_programs=resolved, **run_kwargs)
    grid_count = int(prepared.h_blocks_full > 0) + int(prepared.rem_heads > 0)
    skip_merge = bool(
        prepared.direct_output
        or prepared.h24_fused_merge
        or prepared.unified_fused_merge
    )
    if skip_merge:
        expected = grid_count
    else:
        expected = grid_count + 1 + int(prepared.return_lse)
    if len(resolved) != expected:
        raise RuntimeError(
            "unified decode preparation did not resolve every declared launcher: "
            f"expected {expected}, got {len(resolved)}"
        )
    from b12x._lib.compile_plan import attach_programs

    launch = replace(
        prepared,
        grid_programs=tuple(resolved[:grid_count]),
        merge_program=None if skip_merge else resolved[grid_count],
        lse_program=(None if skip_merge or not prepared.return_lse else resolved[-1]),
    )
    return attach_programs(launch, *resolved)


def run_prepared_unified_decode(*, prepared: UnifiedDecodeLaunch, **kwargs):
    """Execute one prepared lowering without resolving traits, controls, or splits."""
    return run_unified_decode(prepared=prepared, **kwargs)


def run_unified_decode(
    *,
    q_all: torch.Tensor,
    swa_k_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_topk_lengths: torch.Tensor,
    workspace,
    sm_scale: float,
    latent_scale: float = 1.0,
    swa_page_size: int,
    indexed_k_cache: torch.Tensor | None = None,
    indexed_indices: torch.Tensor | None = None,
    indexed_topk_lengths: torch.Tensor | None = None,
    indexed_page_size: int | None = None,
    indexed_page_table: torch.Tensor | None = None,
    attn_sink: torch.Tensor | None = None,
    return_lse: bool = False,
    lse_scale: str = "base2",
    forced_num_splits: int | None = None,
    out: torch.Tensor | None = None,
    scale_format_override: int | None = None,
    model_type_override: int | None = None,
    fp8_rope_override: bool | None = None,
    latent_scale_per_token: bool = False,
    v41_compute_mode: str = "fp8",
    v41_heads_per_block: int | None = None,
    traits_override: UnifiedMLATraits | None = None,
    prepared: UnifiedDecodeLaunch | None = None,
    resolved_programs: list[object] | None = None,
    q_angles: torch.Tensor | None = None,
    swa_history: torch.Tensor | None = None,
    swa_history_rows: torch.Tensor | None = None,
    split_arrive: torch.Tensor | None = None,
    kv_ready_before_pdl: bool = False,
    use_h24: bool | None = None,
    fused_merge: bool | None = None,
    cand_window: int | None = None,
    kv_bufs: int | None = None,
):
    """Active SM120 sparse-MLA decode: kernel (split-K partials) + merge.

    Routes DSV4 (q_head_dim==512, UE8M0 footer) AND GLM_NSA (q_head_dim==576,
    ARBITRARY_FP32 inline scales) to the SAME warp-specialized kernel via the
    cute.constexpr traits branches (model_type/scale_format/v_has_rope). The
    dispatch gate guarantees SM120; this entrypoint rejects unsupported features
    so an accidental route never silently mis-computes.

    DUAL-CACHE: when ``indexed_k_cache`` / ``indexed_indices`` /
    ``indexed_topk_lengths`` are supplied (the second KV bank), the decode
    attends over the union of the main paged topk cache and the extra cache in
    one online softmax. The chunk loop processes ``num_main_chunks =
    ceil(topk/BI)`` main chunks (gathering from the main cache) then
    ``num_extra_chunks = ceil(extra_topk/BI)`` extra chunks (gathering from
    ``indexed_k_cache`` with ``indexed_page_size`` / its own per-block stride);
    ``num_splits`` spans both. Supported for ``ModelType.DSV4``,
    ``ModelType.DSV41``, and ``ModelType.GLM_NSA``. With no extra cache the
    kernel is compiled with ``has_extra=False`` so the extra-section code is
    const_expr-elided.
    """
    has_extra = (
        indexed_k_cache is not None
        or indexed_indices is not None
        or indexed_topk_lengths is not None
    )
    # Mapped extra page table is GENUINELY-UPSTREAM-UNSUPPORTED (upstream is
    # raw-slot-id only; no page-table indirection). RAISE, not fallback. Checked
    # BEFORE the has_extra branch so a mapped page table passed WITHOUT the extra
    # trio is still a hard error (never silently ignored / silently routed).
    if indexed_page_table is not None and (
        not has_extra
        or prepared is None
        or prepared.traits.model_type != ModelType.DSV41
        or prepared.native_dsv41_fp8
    ):
        raise ValueError(
            "SM120 sparse MLA decode: indexed_page_table (mapped extra pages) is "
            "unsupported on SM120 sparse-MLA; upstream addresses the extra cache "
            "by raw slot id only"
        )
    if has_extra:
        # Partial dual-cache trio is a HARD ERROR (upstream ICHECKs extra_indices
        # requires extra_kv_cache; sparse_mla_sm120.cu:171-174). NOT a fallback.
        if (
            indexed_k_cache is None
            or indexed_indices is None
            or indexed_page_size is None
        ):
            raise ValueError(
                "SM120 sparse MLA decode dual-cache requires indexed_k_cache, "
                "indexed_indices, and indexed_page_size together (partial extra "
                "trio is unsupported, matching upstream sparse_mla_sm120.cu:171-174)"
            )
        effective_model_type = (
            int(prepared.traits.model_type)
            if prepared is not None
            else (
                int(traits_override.model_type)
                if traits_override is not None
                else (
                    int(model_type_override)
                    if model_type_override is not None
                    else None
                )
            )
        )
        if int(q_all.shape[-1]) not in (_DSV4_HEAD_DIM, _GLM_HEAD_DIM) or (
            effective_model_type is not None
            and effective_model_type
            not in (ModelType.DSV4, ModelType.DSV41, ModelType.GLM_NSA)
        ):
            raise ValueError(
                "SM120 sparse MLA decode dual-cache supports ModelType.DSV4, "
                "ModelType.DSV41, and ModelType.GLM_NSA; "
                f"got q_head_dim={int(q_all.shape[-1])}, "
                f"model_type={effective_model_type!r}"
            )

    q_head_dim = int(q_all.shape[-1])
    if q_head_dim not in (_DSV4_HEAD_DIM, _GLM_HEAD_DIM):
        raise NotImplementedError(
            "SM120 sparse MLA decode supports q_head_dim 512 (DSV4 or explicit "
            "GLM_NEXT) or 576 (GLM_NSA); "
            f"got {q_head_dim}"
        )

    rows, heads, _ = q_all.shape
    hpb = 16
    if heads <= 0:
        raise ValueError(f"SM120 sparse MLA decode requires heads > 0, got {heads}")

    # attn_sink [num_heads] f32: upstream applies it in the DECODE MERGE
    # (sparse_mla_sm120_decode_dsv4.cu:128-129). Validate shape/dtype/device; the
    # fold itself is wired into the split.py sink-merge below (no kernel change).
    if attn_sink is not None:
        attn_sink = attn_sink.detach()
        if attn_sink.shape != (heads,):
            raise ValueError(
                f"SM120 sparse MLA decode attn_sink must have shape [{heads}], "
                f"got {tuple(attn_sink.shape)}"
            )
        if attn_sink.dtype != torch.float32:
            raise TypeError(
                f"SM120 sparse MLA decode attn_sink must be float32, got {attn_sink.dtype}"
            )
        if attn_sink.device != q_all.device:
            raise ValueError(
                "SM120 sparse MLA decode attn_sink must be on the same device as q_all"
            )
        if not attn_sink.is_contiguous():
            raise ValueError("SM120 sparse MLA decode attn_sink must be contiguous")
    if lse_scale not in ("base2", "natural"):
        raise ValueError(
            f"SM120 sparse MLA decode lse_scale must be 'base2' or 'natural', got {lse_scale!r}"
        )
    # VALID_HPB<16 / non-multiple-of-16 heads (small-TP shards): upstream
    # VALID_HPB=min(NUM_HEADS,HPB) (decode_dsv4_kernel.cuh:152) computes a full
    # HPB=16 tile with zero-Q padding and gates writes to valid_hpb rows. We
    # realise this with up to TWO grid launches: ``h_blocks_full`` full blocks
    # (valid_hpb=16) plus one REMAINDER block (valid_hpb=heads%16) when heads is
    # not a multiple of 16. heads in {8} -> 0 full blocks + 1 remainder block of
    # valid_hpb=8. The base case (heads multiple of 16, e.g. 128) is a single
    # full-block grid -> byte-identical to the pre-P10 kernel.
    h_blocks_full = heads // hpb
    rem_heads = heads % hpb
    h_blocks = h_blocks_full + (1 if rem_heads else 0)

    if prepared is not None:
        if traits_override is not None or any(
            value is not None
            for value in (
                forced_num_splits,
                scale_format_override,
                model_type_override,
                fp8_rope_override,
                fused_merge,
                cand_window,
                kv_bufs,
            )
        ):
            raise ValueError(
                "prepared unified decode does not accept runtime lowering controls"
            )
        if (
            rows > prepared.rows
            or heads != prepared.heads
            or int(swa_indices.shape[1]) != prepared.topk
            or bool(has_extra) != prepared.has_extra
            or (has_extra and int(indexed_indices.shape[1]) != prepared.extra_topk)
            or int(swa_page_size) != prepared.swa_page_size
            or (has_extra and int(indexed_page_size) != int(prepared.indexed_page_size))
            or int(workspace.max_chunks_per_row) != prepared.max_chunks
            or bool(attn_sink is not None) != prepared.has_attn_sink
            or bool(return_lse) != prepared.return_lse
            or bool(q_angles is not None) != prepared.h24_q_rope
            or bool(swa_history is not None or swa_history_rows is not None)
            != prepared.h24_split_swa
            or bool(kv_ready_before_pdl) != prepared.h24_kv_ready_before_pdl
        ):
            raise ValueError(
                "runtime unified decode metadata differs from its prepared launch"
            )
        if prepared.h24_q_rope and q_angles is not None:
            from b12x.attention._shared.mla.h24_decode import (
                H24DecodeLaunch,
                _lookup_h24_decode_meta,
                _normalize_angles,
            )

            _, split_angles = _normalize_angles(q_angles, rows, require_contiguous=True)
            first_grid = prepared.grid_programs[0] if prepared.grid_programs else None
            if isinstance(first_grid, H24DecodeLaunch):
                expected_split = first_grid.split_angles
            else:
                recorded_meta = (
                    _lookup_h24_decode_meta(first_grid)
                    if first_grid is not None
                    else None
                )
                expected_split = recorded_meta[1] if recorded_meta is not None else True
            if not compile_only_launches_enabled() and split_angles != expected_split:
                raise ValueError(
                    "prepared H24 decode fused Q-RoPE requires split [rows, 64] or "
                    "[rows, 2, 32] FP32 angles"
                    if expected_split
                    else "prepared H24 decode replay q_angles layout differs from prepared plan"
                )
        if not compile_only_launches_enabled():
            expected_grids = int(prepared.h_blocks_full > 0) + int(
                prepared.rem_heads > 0
            )
            if len(prepared.grid_programs) != expected_grids:
                raise RuntimeError(
                    "prepared unified decode is missing resident grid launchers"
                )
            if not (
                prepared.direct_output
                or prepared.h24_fused_merge
                or prepared.unified_fused_merge
            ):
                if prepared.merge_program is None:
                    raise RuntimeError(
                        "prepared unified decode is missing its merge launcher"
                    )
                if prepared.return_lse and prepared.lse_program is None:
                    raise RuntimeError(
                        "prepared unified decode is missing its final-LSE launcher"
                    )
        traits = prepared.traits
        model_type = int(traits.model_type)
        hpb = prepared.hpb
        h_blocks_full = prepared.h_blocks_full
        rem_heads = prepared.rem_heads
        h_blocks = prepared.h_blocks
        native_dsv4_h16 = prepared.native_dsv4_h16
        native_dsv4_h8 = prepared.native_dsv4_h8
        native_dsv41_h24 = prepared.native_dsv41_h24
        if model_type == ModelType.DSV41 and (
            v41_compute_mode != ("fp8" if prepared.native_dsv41_fp8 else "bf16")
            or (
                v41_heads_per_block is not None
                and int(v41_heads_per_block) != prepared.v41_heads_per_block
            )
        ):
            raise ValueError("runtime V4.1 controls differ from the prepared launch")
        sm_count = prepared.sm_count
    else:
        if traits_override is None:
            traits = resolve_unplanned_traits(
                q_head_dim,
                swa_k_cache.dtype,
                int(swa_k_cache.shape[-1]),
                model_type=model_type_override,
                scale_format=scale_format_override,
                fp8_rope=fp8_rope_override,
                latent_scale_per_token=bool(latent_scale_per_token),
                has_extra_cache=bool(has_extra),
            )
            model_type = int(traits.model_type)
        else:
            traits = traits_override
            model_type = int(traits.model_type)
        if int(model_type) == int(ModelType.DSV41):
            if v41_compute_mode not in ("bf16", "fp8"):
                raise ValueError("v41_compute_mode must be 'bf16' or 'fp8'")
            if v41_heads_per_block is None:
                v41_heads_per_block = 16 if heads % 16 == 0 else 8
            if int(v41_heads_per_block) not in (8, 16):
                raise ValueError("V4.1 heads_per_block must be 8 or 16")
            if v41_compute_mode == "fp8":
                traits = replace(
                    traits, compute_mode=ComputeMode.FP8, fp8_internal=True
                )
        d_v = int(traits.d_v)
        topk = int(swa_indices.shape[1])
        extra_topk = int(indexed_indices.shape[1]) if has_extra else 0
        num_main_chunks = (topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        num_extra_chunks = (extra_topk + _CAND_WINDOW - 1) // _CAND_WINDOW
        max_chunks = int(workspace.max_chunks_per_row)
        sm_count = int(get_active_sm_count(q_all.device)) if q_all.is_cuda else None
        h16_allowed = bool(
            int(model_type) == int(ModelType.DSV4)
            and heads % 16 == 0
            and num_main_chunks + num_extra_chunks <= _DSV4_H8_MAX_CHUNKS
        )
        h16_mode = _env_dsv4_h16_native_mode()
        if h16_allowed and h16_mode is None:
            _nc8, _ns8, _ = plan_unified_decode_splits(
                topk=topk,
                max_chunks=max_chunks,
                forced_num_splits=forced_num_splits,
                num_tokens=rows,
                h_blocks=heads // 8,
                sm_count=sm_count,
                extra_topk=extra_topk,
            )
            native_dsv4_h16 = _dsv4_h16_auto(
                rows=rows,
                heads=heads,
                num_chunks=_nc8,
                h8_num_splits=_ns8,
                sm_count=sm_count,
            )
        else:
            native_dsv4_h16 = bool(h16_allowed and h16_mode)
        native_dsv4_h8 = bool(
            int(model_type) == int(ModelType.DSV4)
            and heads % 8 == 0
            and num_main_chunks + num_extra_chunks <= _DSV4_H8_MAX_CHUNKS
            and not native_dsv4_h16
        )
        native_dsv41_fp8 = int(model_type) == int(ModelType.DSV41) and bool(
            traits.fp8_internal
        )
        from .h24_decode import is_h24_decode_eligible

        native_dsv41_h24 = bool(
            use_h24 is not False
            and is_h24_decode_eligible(
                q_all=q_all,
                model_type=int(model_type),
                compute_mode=int(traits.compute_mode),
                scale_format=int(traits.scale_format),
                fp8_rope=bool(traits.fp8_rope),
                per_token_len=True,
                latent_scale_per_token=bool(traits.latent_scale_per_token),
                v41_fp8_internal=native_dsv41_fp8,
                topk=topk,
                has_extra=has_extra,
                extra_topk=extra_topk,
                latent_scale=float(latent_scale),
            )
        )
        if native_dsv41_h24:
            hpb = 24
            h_blocks_full = 1
            rem_heads = 0
            h_blocks = 1
        elif native_dsv4_h8 or native_dsv41_fp8:
            hpb = int(v41_heads_per_block) if native_dsv41_fp8 else 8
            h_blocks_full = heads // hpb
            rem_heads = heads % hpb
            h_blocks = h_blocks_full + (1 if rem_heads else 0)
    d_v = int(traits.d_v)
    topk = int(swa_indices.shape[1])
    extra_topk = int(indexed_indices.shape[1]) if has_extra else 0
    num_main_chunks = (topk + _CAND_WINDOW - 1) // _CAND_WINDOW
    num_extra_chunks = (extra_topk + _CAND_WINDOW - 1) // _CAND_WINDOW
    max_chunks = int(workspace.max_chunks_per_row)

    # ── P10b PER-TOKEN topk_length threading ──────────────────────────────────
    # Decide whether to route to the per-token kernel (section_len read per CTA
    # from a (rows,) int32 length tensor) or the byte-identical UNIFORM scalar
    # path. The scalar path is taken when every token's length equals the full
    # topk (the common decode contract: swa_topk_lengths[t] == topk for all t, OR
    # the caller -1-pads indices past the length so the uniform full-topk section
    # bound + the S3 idx<0 mask already realise the per-token length). For a
    # GENUINELY-mixed-length batch (some topk_length[t] < topk) the per-token
    # kernel reads each token's clamped length, so over-allocated chunks for short
    # tokens are fully masked (-> mid_lse=-inf -> merge ignores). A batch is uniform
    # ONLY when EVERY row's length >= the full section width (so the scalar bound
    # already equals each clamped length); a single SHORT row (lt[0] < cap) is NOT
    # uniform and must take the per-token clamp path.
    def _length_tensor(lengths, name, cap):
        if lengths is None:
            return None, True
        if not isinstance(lengths, torch.Tensor):
            raise TypeError(f"SM120 sparse MLA decode {name} must be a torch.Tensor")
        if lengths.shape != (rows,):
            raise ValueError(
                f"SM120 sparse MLA decode {name} must have shape [{rows}], "
                f"got {tuple(lengths.shape)}"
            )
        lt = lengths.to(device=q_all.device, dtype=torch.int32).contiguous()
        # CUDA serving must not read length values back to the host to choose a
        # kernel. The per-token path reads each token's CLAMPED length in-kernel,
        # so it is correct for uniform full-width rows and genuinely-short rows;
        # it only skips the scalar fast path. NOTE: rows==1 is NOT automatically
        # uniform here -- a single row whose length is SHORTER than the section
        # width (lt[0] < cap) must still be clamped, so it is per-token, not
        # scalar.
        if q_all.is_cuda:
            return lt, False
        # Uniform iff every token's CLAMPED length is the full section width: then
        # the scalar section bound (Int32(cap)) already equals every token's length
        # -> byte-identical scalar path. A length >= cap clamps to cap in-kernel, so
        # >= (not ==) is the correct full-section test (seqlen can exceed topk).
        is_uniform = bool(torch.all(lt >= int(cap)).item())
        return lt, is_uniform

    swa_len_t, main_uniform = _length_tensor(swa_topk_lengths, "swa_topk_lengths", topk)
    if has_extra:
        extra_len_t, extra_uniform = _length_tensor(
            indexed_topk_lengths, "indexed_topk_lengths", extra_topk
        )
    else:
        extra_len_t, extra_uniform = None, True
    # Per-token kernel only when there IS a length tensor that is not uniform.
    per_token_len = (swa_len_t is not None and not main_uniform) or (
        has_extra and extra_len_t is not None and not extra_uniform
    )
    if per_token_len:
        # Both length tensors must exist for the per-token entries (the kernel reads
        # topk_length[t] / extra_topk_length[t]). Synthesize a full-length tensor
        # for whichever section is uniform / unset so the read collapses to topk.
        if swa_len_t is None:
            swa_len_t = torch.full(
                (rows,), topk, dtype=torch.int32, device=q_all.device
            )
        if has_extra and extra_len_t is None:
            extra_len_t = torch.full(
                (rows,), extra_topk, dtype=torch.int32, device=q_all.device
            )
    if prepared is not None:
        num_chunks = prepared.num_chunks
        num_splits = prepared.num_splits
        chunks_per_split = prepared.chunks_per_split
        native_glm_h8 = prepared.native_glm_h8
        planned_cw = int(prepared.cand_window)
        planned_kv_bufs = int(prepared.kv_bufs)
        planned_balanced = bool(prepared.balanced_splits)
        unified_fused_merge = bool(prepared.unified_fused_merge)
        num_main_chunks = (topk + planned_cw - 1) // planned_cw
        num_extra_chunks = (
            (extra_topk + planned_cw - 1) // planned_cw if has_extra else 0
        )
    else:
        preferred_num_splits = None
        if int(model_type) == int(ModelType.DSV4):
            preferred_num_splits = _dsv4_spark_short_gather_num_splits(
                rows=rows,
                heads=heads,
                num_chunks=num_main_chunks + num_extra_chunks,
                sm_count=sm_count,
                native_dsv4_h16=native_dsv4_h16,
            )
        num_chunks, num_splits, chunks_per_split = plan_unified_decode_splits(
            topk=topk,
            max_chunks=max_chunks,
            forced_num_splits=forced_num_splits,
            num_tokens=rows,
            h_blocks=h_blocks,
            sm_count=sm_count,
            extra_topk=extra_topk,
            preferred_num_splits=preferred_num_splits,
        )
        planned_cw = _CAND_WINDOW
        planned_kv_bufs = 2
        planned_balanced = False
        if not native_dsv41_h24:
            (
                planned_cw,
                planned_kv_bufs,
                num_chunks,
                num_splits,
                chunks_per_split,
                planned_balanced,
            ) = plan_unified_cw32_splits(
                model_type=int(model_type),
                native_dsv41_fp8=native_dsv41_fp8,
                native_dsv41_h24=native_dsv41_h24,
                topk=topk,
                extra_topk=extra_topk,
                has_extra=has_extra,
                max_chunks=max_chunks,
                num_tokens=rows,
                h_blocks=h_blocks,
                sm_count=sm_count,
                cw64_splits=num_splits,
                cw64_cps=chunks_per_split,
                forced_num_splits=forced_num_splits,
                return_lse=bool(return_lse),
                cand_window_override=cand_window,
                kv_bufs_override=kv_bufs,
            )
            num_main_chunks = (topk + planned_cw - 1) // planned_cw
            num_extra_chunks = (
                (extra_topk + planned_cw - 1) // planned_cw if has_extra else 0
            )
        native_glm_h8 = bool(
            int(model_type) == int(ModelType.GLM_NSA)
            and int(heads) == 8
            and int(traits.scale_format) != int(ScaleFormat.NVFP4_E4M3)
            and _env_glm_h8_native_enabled()
        )
        unified_fused_merge = False
    native_h8 = native_glm_h8 or native_dsv4_h8
    direct_output = (
        bool(prepared.direct_output) if prepared is not None else (num_splits == 1)
    )
    if prepared is not None:
        h24_cw32 = bool(prepared.h24_cw32)
        h24_cw32_main = int(prepared.h24_cw32_main_chunks)
        h24_cw32_splits = int(prepared.h24_cw32_splits)
        h24_fused_merge = bool(prepared.h24_fused_merge)
    elif native_dsv41_h24:
        from .h24_decode import should_use_cw32, should_use_fused_merge

        h24_cw32, h24_cw32_main, h24_cw32_splits = should_use_cw32(
            rows,
            has_extra=has_extra,
            topk=topk,
            extra_topk=extra_topk,
            num_splits=num_splits,
            chunks_per_split=chunks_per_split,
            max_chunks_per_row=max_chunks,
            direct_output=direct_output,
            return_lse=bool(return_lse),
            sm_count=sm_count,
        )
        h24_fused_merge = bool(
            not direct_output
            and not h24_cw32
            and not bool(return_lse)
            and should_use_fused_merge(rows, num_splits)
        )
    else:
        h24_cw32 = False
        h24_cw32_main = 0
        h24_cw32_splits = 0
        h24_fused_merge = False
        if fused_merge is not None:
            unified_fused_merge = bool(fused_merge)
            if unified_fused_merge and (
                direct_output
                or not (2 <= num_splits <= _UNIFIED_FUSED_MERGE_MAX_SPLITS)
            ):
                raise ValueError(
                    "UnifiedDecodeKernel fused_merge requires "
                    f"2 <= num_splits <= {_UNIFIED_FUSED_MERGE_MAX_SPLITS}, "
                    f"got {num_splits}"
                )
        elif not direct_output:
            unified_fused_merge = should_use_unified_fused_merge(
                model_type=int(model_type),
                num_splits=num_splits,
                direct_output=direct_output,
                return_lse=bool(return_lse),
                cand_window=planned_cw,
                forced_num_splits=forced_num_splits,
                sm_count=sm_count,
            )
    is_cw32 = planned_cw == _CAND_WINDOW_32
    LAST_DECODE_PLAN.clear()
    LAST_DECODE_PLAN.update(
        model_type=str(model_type),
        native_glm_h8=native_glm_h8,
        native_dsv4_h8=native_dsv4_h8,
        native_dsv4_h16=native_dsv4_h16,
        native_dsv41_h24=native_dsv41_h24,
        h24_fused_merge=h24_fused_merge,
        h24_cw32=h24_cw32,
        unified_fused_merge=unified_fused_merge,
        cand_window=int(planned_cw),
        kv_bufs=int(planned_kv_bufs),
        balanced_splits=bool(planned_balanced),
        heads_per_block=(24 if native_dsv41_h24 else (8 if native_h8 else 16)),
        math_warps=(4 if (native_h8 or is_cw32) else 8),
        block_threads=(
            160
            if (native_h8 or is_cw32)
            else (320 if native_dsv4_h16 else int(traits.block_threads))
        ),
        io_warps=(2 if native_dsv4_h16 else 1),
        kv_stage_packed=native_h8 or native_dsv4_h16,
        kv_smem_stride=(
            _GLM_KV_GMEM_STRIDE
            if native_glm_h8
            else (
                _DSV4_PACKED_SMEM_STRIDE
                if (native_dsv4_h8 or native_dsv4_h16)
                else int(traits.kv_smem_stride)
            )
        ),
        kv_gmem_stride=int(traits.kv_gmem_stride),
        fp8_rope=bool(traits.fp8_rope),
        qk_candidates_per_warp=(16 if (native_h8 or native_dsv4_h16) else 8),
        qk_swap_ab=native_h8 or native_dsv4_h16,
        topk=int(topk),
        extra_topk=int(extra_topk),
        has_extra=bool(has_extra),
        num_main_chunks=int(num_main_chunks),
        num_chunks=int(num_chunks),
        num_splits=int(num_splits),
        chunks_per_split=int(chunks_per_split),
        num_tokens=int(rows),
        h_blocks=int(h_blocks),
        sm_count=(int(sm_count) if sm_count else None),
        per_token_len=bool(per_token_len),
        direct_output=bool(direct_output),
    )
    # Workspace mid_out/mid_lse must hold num_splits partials per (token, head).
    if num_splits > max_chunks:
        raise ValueError(
            f"SM120 sparse MLA decode num_splits {num_splits} exceeds workspace "
            f"max_chunks_per_row {max_chunks}"
        )

    if out is not None:
        if tuple(out.shape) != (rows, heads, d_v):
            raise ValueError(
                f"SM120 sparse MLA decode out must have shape "
                f"{(rows, heads, d_v)}, got {tuple(out.shape)}"
            )
        if out.dtype != torch.bfloat16:
            raise TypeError(
                f"SM120 sparse MLA decode out must be bfloat16, got {out.dtype}"
            )
        if out.device != q_all.device:
            raise ValueError(
                "SM120 sparse MLA decode out must be on the same device as q_all"
            )
        if not out.is_contiguous():
            raise ValueError("SM120 sparse MLA decode out must be contiguous")
        output = out
    else:
        if workspace.output_buffer is None:
            raise RuntimeError(
                "SM120 sparse MLA decode workspace has no internal output buffer; pass out="
            )
        output = workspace.output_buffer.as_strided(
            (rows, heads, d_v), workspace.output_buffer.stride()
        )

    if direct_output:
        # Single-split direct output: UnifiedDecodeKernel writes final BF16
        # output (with optional attn_sink fold) directly into `output` and
        # final base-2 LSE directly into `lse_dest`, bypassing merge entirely.
        grid_out = output.unsqueeze(2)
        if getattr(workspace, "final_lse", None) is not None:
            lse_dest = workspace.final_lse[:rows, :heads]
        elif workspace.tmp_lse is not None:
            lse_dest = workspace.tmp_lse.as_strided(
                (rows, heads), workspace.tmp_lse.stride()[:2]
            )
        else:
            raise RuntimeError(
                "SM120 sparse MLA decode workspace is missing final_lse/tmp_lse"
            )
        grid_lse = lse_dest.unsqueeze(2)
        merge_splits = 1
    else:
        if workspace.tmp_output is None or workspace.tmp_lse is None:
            raise RuntimeError(
                "SM120 sparse MLA decode workspace is missing mid_out/mid_lse"
            )
        merge_splits = h24_cw32_splits if h24_cw32 else num_splits
        # mid_out / mid_lse views over the workspace split buffers (the merge's
        # exact tmp_output[rows,heads,chunks,dim] / tmp_lse[rows,heads,chunks]).
        grid_out = workspace.tmp_output.as_strided(
            (rows, heads, merge_splits, d_v), workspace.tmp_output.stride()
        )
        grid_lse = workspace.tmp_lse.as_strided(
            (rows, heads, merge_splits), workspace.tmp_lse.stride()
        )
        if unified_fused_merge and return_lse:
            if getattr(workspace, "final_lse", None) is None:
                raise RuntimeError(
                    "SM120 sparse MLA decode workspace is missing final_lse "
                    "for fused_merge return_lse=True"
                )
            lse_dest = workspace.final_lse[:rows, :heads]
        else:
            lse_dest = None

    unified_arrive_t = None
    if unified_fused_merge:
        unified_min_slots = (prepared.rows if prepared is not None else rows) * h_blocks
        unified_arrive_t = (
            split_arrive
            if split_arrive is not None
            else shared_unified_split_arrive(
                q_all.device,
                min_slots=unified_min_slots,
                like=q_all,
            )
        )

    stride_kv_block = _cache_block_stride_bytes(
        swa_k_cache,
        page_size=int(swa_page_size),
        model_type=int(model_type),
        record_bytes=int(traits.kv_gmem_stride),
    )

    # ── EXTRA (indexed) cache views. When there is no extra cache they alias the
    #    main cache / main indices and the kernel's has_extra=False const_expr
    #    elides the extra-section reads -> PTX byte-identical. ──
    if has_extra:
        pbs_extra = int(indexed_page_size)
        stride_extra_kv_block = _cache_block_stride_bytes(
            indexed_k_cache,
            page_size=pbs_extra,
            model_type=int(model_type),
            record_bytes=(
                288 if model_type == ModelType.DSV41 else int(traits.kv_gmem_stride)
            ),
        )
        extra_kv_flat = _cache_base_tensor(indexed_k_cache)
        extra_indices_t = indexed_indices.contiguous()
    else:
        pbs_extra = 1
        stride_extra_kv_block = 0
        extra_kv_flat = _cache_base_tensor(
            swa_k_cache
        )  # alias (never read when has_extra=False)
        extra_indices_t = swa_indices  # alias (never read)

    kv_flat = _cache_base_tensor(swa_k_cache)
    swa_len_for_op = swa_len_t if swa_len_t is not None else swa_indices
    extra_len_for_op = extra_len_t if extra_len_t is not None else swa_indices

    def _launch_grid(grid_h_blocks: int, valid_hpb: int, head_block_offset: int):
        args = (
            q_all,
            kv_flat,
            swa_indices,
            grid_out,
            grid_lse,
            swa_len_for_op,
            extra_kv_flat,
            extra_indices_t,
            extra_len_for_op,
            float(sm_scale),
            float(latent_scale),
            int(model_type),
            int(traits.compute_mode),
            int(traits.scale_format),
            bool(traits.fp8_rope),
            int(swa_page_size),
            int(topk),
            int(extra_topk),
            int(num_main_chunks),
            int(num_splits),
            int(chunks_per_split),
            int(stride_kv_block),
            int(pbs_extra),
            int(stride_extra_kv_block),
            int(grid_h_blocks),
            int(valid_hpb),
            int(head_block_offset),
            bool(has_extra),
            bool(per_token_len),
            bool(traits.latent_scale_per_token),
            bool(traits.fp8_internal),
            int(
                prepared.v41_heads_per_block
                if prepared is not None
                else v41_heads_per_block or 16
            ),
        )
        prepared_program = None
        if prepared is not None and not compile_only_launches_enabled():
            program_index = 1 if head_block_offset else 0
            prepared_program = prepared.grid_programs[program_index]
        if compile_only_launches_enabled() or prepared is not None:
            launched = _sparse_mla_decode_grid_flat_launch(
                *args,
                native_glm_h8_override=None
                if prepared is None
                else prepared.native_glm_h8,
                native_dsv4_h8_override=None
                if prepared is None
                else prepared.native_dsv4_h8,
                native_dsv4_h16_override=None
                if prepared is None
                else prepared.native_dsv4_h16,
                native_dsv41_fp8_override=None
                if prepared is None
                else prepared.native_dsv41_fp8,
                vector_q_override=None if prepared is None else prepared.vector_q,
                indexed_page_table=indexed_page_table,
                indexed_num_pages=int(indexed_k_cache.shape[0]) if has_extra else 0,
                attn_sink=attn_sink if (direct_output or unified_fused_merge) else None,
                direct_output=direct_output,
                write_lse=(
                    bool(return_lse) if (direct_output or unified_fused_merge) else True
                ),
                fused_merge=unified_fused_merge,
                final_out=output if unified_fused_merge else None,
                final_lse=lse_dest if (unified_fused_merge and return_lse) else None,
                split_arrive=unified_arrive_t,
                total_h_blocks=int(h_blocks),
                cand_window=int(planned_cw),
                kv_bufs=int(planned_kv_bufs),
                balanced_splits=bool(planned_balanced),
                total_chunks=int(num_chunks),
                _prepared=prepared_program,
            )
            if resolved_programs is not None:
                if launched is None:
                    raise RuntimeError(
                        "unified decode grid preparation did not return a launcher"
                    )
                resolved_programs.append(launched)
            return launched
        return torch.ops.b12x.sparse_mla_sm120_decode_grid(
            *args,
            attn_sink if (direct_output or unified_fused_merge) else None,
            direct_output,
            bool(return_lse) if (direct_output or unified_fused_merge) else True,
            unified_fused_merge,
            output if unified_fused_merge else None,
            lse_dest if (unified_fused_merge and return_lse) else None,
            unified_arrive_t,
            int(h_blocks),
            int(planned_cw),
            int(planned_kv_bufs),
            bool(planned_balanced),
            int(num_chunks),
        )

    if native_dsv41_h24:
        from .h24_decode import (
            CAND_WINDOW,
            CAND_WINDOW_32,
            launch_h24_decode,
            shared_split_arrive,
        )

        if swa_len_t is None:
            swa_len_t = torch.full(
                (rows,), topk, dtype=torch.int32, device=q_all.device
            )
        if has_extra and extra_len_t is None:
            extra_len_t = torch.full(
                (rows,), extra_topk, dtype=torch.int32, device=q_all.device
            )
        h24_extra_len = extra_len_t if has_extra else swa_len_t
        split_swa = (
            (swa_history, swa_history_rows)
            if swa_history is not None and swa_history_rows is not None
            else None
        )
        if (swa_history is None) != (swa_history_rows is None):
            raise ValueError(
                "swa_history and swa_history_rows must be provided together"
            )
        arrive_t = split_arrive
        if h24_fused_merge and arrive_t is None:
            arrive_t = shared_split_arrive(
                q_all.device,
                min_rows=prepared.rows if prepared is not None else rows,
                like=q_all,
            )
        cw_i = CAND_WINDOW_32 if h24_cw32 else CAND_WINDOW
        h24_main_chunks = h24_cw32_main if h24_cw32 else num_main_chunks
        h24_splits = h24_cw32_splits if h24_cw32 else num_splits
        if h24_cw32:
            cw32_total = h24_main_chunks + (
                (extra_topk + CAND_WINDOW_32 - 1) // CAND_WINDOW_32 if has_extra else 0
            )
            h24_cps = max(1, (cw32_total + h24_splits - 1) // h24_splits)
        else:
            h24_cps = chunks_per_split
        prepared_h24_prog = (
            prepared.grid_programs[0]
            if prepared is not None and not compile_only_launches_enabled()
            else None
        )
        launched = launch_h24_decode(
            q_all,
            kv_flat,
            swa_indices,
            grid_out,
            grid_lse,
            swa_len_t,
            extra_kv_flat,
            extra_indices_t,
            h24_extra_len,
            float(sm_scale),
            float(latent_scale),
            int(swa_page_size),
            int(topk),
            int(extra_topk),
            int(h24_main_chunks),
            int(h24_splits),
            int(h24_cps),
            int(stride_kv_block),
            int(pbs_extra),
            int(stride_extra_kv_block),
            indexed_page_table,
            int(indexed_k_cache.shape[0]) if has_extra else 0,
            has_extra=bool(has_extra),
            angles=q_angles,
            output=output if (direct_output or h24_fused_merge) else None,
            attn_sink=attn_sink if (direct_output or h24_fused_merge) else None,
            kv_ready_before_pdl=bool(
                prepared.h24_kv_ready_before_pdl
                if prepared is not None
                else (kv_ready_before_pdl and split_swa and not has_extra)
            ),
            split_swa=split_swa,
            split_arrive=arrive_t,
            cand_window=cw_i,
            _prepared=prepared_h24_prog,
        )
        if resolved_programs is not None:
            if launched is None:
                raise RuntimeError(
                    "H24 unified decode grid preparation did not return a launcher"
                )
            resolved_programs.append(launched)
    else:
        if h_blocks_full > 0:
            # FULL HPB head-blocks (the base path when heads is a multiple of HPB).
            _launch_grid(h_blocks_full, hpb, 0)
        if rem_heads:
            # REMAINDER tail head-block: preserve the physical tail block offset.
            _launch_grid(1, rem_heads, h_blocks_full)

    if direct_output:
        if not return_lse:
            return output
        lse = lse_dest if lse_scale == "base2" else lse_dest.mul_(_LN2)
        return output, lse

    if h24_fused_merge:
        return output

    if unified_fused_merge:
        if not return_lse:
            return output
        lse = lse_dest if lse_scale == "base2" else lse_dest.mul_(_LN2)
        return output, lse

    from .merge import (
        build_sparse_mla_split_decode_merge_binding,
        run_sparse_mla_split_decode_merge,
    )

    merge_binding = build_sparse_mla_split_decode_merge_binding(
        tmp_output=grid_out,
        tmp_lse=grid_lse,
        num_chunks_ptr=workspace.num_chunks_ptr,
        output=output,
        num_chunks=merge_splits,
        attn_sink=attn_sink,
        scratch=workspace,
    )
    merge_program = run_sparse_mla_split_decode_merge(
        binding=merge_binding,
        _prepared=None if prepared is None else prepared.merge_program,
    )
    if resolved_programs is not None:
        if merge_program is None:
            raise RuntimeError(
                "unified decode merge preparation did not return a launcher"
            )
        resolved_programs.append(merge_program)
    if not return_lse:
        return output

    from b12x.attention._shared.mla.api import _final_lse_from_split_workspace

    lse = _final_lse_from_split_workspace(
        workspace=workspace,
        q_rows=rows,
        num_heads=heads,
        launch_num_chunks=merge_splits,
        scale=("natural" if attn_sink is not None else lse_scale),
        _prepared=None if prepared is None else prepared.lse_program,
        resolved_programs=resolved_programs,
    )
    if attn_sink is not None:
        # Fold the per-head sink into the LSE in the natural-log domain (the merge
        # already folded it into O): lse' = log(exp(lse) + exp(sink)).
        torch.logaddexp(lse, attn_sink.view(1, heads), out=lse)
        if lse_scale == "base2":
            lse.div_(_LN2)
    return output, lse


def run_unified_prefill(*args, **kwargs):
    """Active SM120 sparse-MLA DSV4 prefill (P8).

    Thin re-export of ``prefill.run_unified_prefill`` (the correctness-first
    single-pass DSV4 prefill that REUSES the proven 288-thread / 1-IO-warp decode
    pipeline with a FINAL_BF16 epilogue). Imported lazily so launch.py has no hard
    dependency on the prefill module's CuTe symbols at import time."""
    from .prefill import run_unified_prefill as _impl

    return _impl(*args, **kwargs)
