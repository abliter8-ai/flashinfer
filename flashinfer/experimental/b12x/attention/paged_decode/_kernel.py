"""Warp-specialized split-KV paged decode/verify attention kernels (SM120).

One CTA owns every query row of a request for one KV head (rows = q_len x
GQA group, up to 128), so K/V stream once per request instead of once per
query token.  A producer warp issues paged TMA stages gated per stage by
full/empty mbarriers; consumer warps split at run time into row groups and key
groups (key group ``kg`` owns tiles ``kg, kg + KS, ...``), then merge key
groups through shared memory.

* Q is loaded straight into MMA fragments; all shared memory is KV pipeline.
* Split-KV ranges are derived on device from ``cache_seqlens``: the grid
  depends only on the batch capacity, so a captured graph is valid for any
  context length and any mix of per-request query lengths (ragged verify).
* Split partials are FP32 (normalized output + base-2 LSE); the merge kernel
  folds them, and the attention sink, into the BF16 output with one rounding.
* A relative-distance bias variant adds ``bias[row, head, d]`` to the logit of
  each key at distance ``d = row position - key position`` when
  ``0 <= d < extent``; keys at other distances get no bias.  The bias is BF16
  ``[rows, q_heads, extent]`` and is read only for 16-key sub-tiles that
  intersect some row's biased range, so long contexts pay for it only on
  their last ``extent`` keys.
* The attention sink is one extra logit with a zero value in each row's
  softmax denominator: one per head (``[Hq]``) or one per row and head
  (``[rows, Hq]``, indexed by the same row as ``mQ``).
* NVFP4 uses cp.async and tiles V for QK512. BF16 and FP8 can be causal or
  non-causal (every row sees the whole sequence, bounded on the left by the
  window); BF16 or FP8-E4M3 KV (FP8 fragments are widened exactly to BF16 in
  registers after ``ldmatrix``, so the math is the BF16 math and the FP8 stage
  ring needs no widening scratch).

Softmax statistics are FP32; P is BF16 for the PV MMA, as in FA2-style
kernels.
"""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32, const_expr
from cutlass.cutlass_dsl import Int64, dsl_user_op
from cutlass.cute.nvgpu import cpasync

from b12x.attention._shared.cute import copy as cute_copy
from b12x._lib.intrinsics.mma import bf16_mma_m16n16k16_f32
from b12x._lib.intrinsics.packed import (
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
)
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_b16,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_v4_f32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m16n16x1_trans_b8,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x.attention.paged.forward_paged import (
    _assume_tensor_aligned,
    _exit_thread,
    _get_memrange_tensor,
    _literal_pv_mma_into_ofrag_plane_bf16_packed,
    _exp2_approx_ftz_f32,
    _literal_qk_mma_into_sfrag_plane_bf16,
    _literal_update_mdo_states_fp32_pack_p,
    pack_f32x2_to_bfloat2,
    _mask_pv_bf16_pair,
    _mask_pv_bf16_pair_windowed,
    _max_nan_f32,
    _make_paged_kv_tma_source_tensor,
    _make_payload_memrange,
    _paged_kv_tma_plane_layout,
    _paged_kv_tma_plane_stage_layout,
)
from .._shared.nvfp4 import (
    is_nvfp4_kv_format,
    kv_stage_sizes,
    pv_nvfp4_into_ofrag,
    qk_nvfp4_into_sfrag,
    run_kv_producer_loop,
    value_tile,
)
from .._shared.nvfp4_geometry import validate_decode_dims, vo_tile_width

LOG2_E = 1.4426950408889634
PLANE_DIM = 64
SMEM_LIMIT = 99 * 1024
_KV_FORMATS = ("bfloat16", "float8_e4m3fn", "nvfp4_4o6k", "nvfp4_4o6kv")
MSA_BLOCK_TOKENS = 128
MSA_TOPK = 16
MSA_DECODE_MAX_Q = 16
MSA_DECODE_MAX_UNION = MSA_DECODE_MAX_Q * MSA_TOPK  # 256
MSA_SMEM_BYTES = (2 * MSA_DECODE_MAX_UNION + 4) * 4
TREE_MASK_BITS = 32


@cute.jit
def _mask_subtile(
    frag_S: cute.Tensor,
    key_base,
    tile_base,
    tile_tokens,
    lane_pair_base,
    causal_hi: cute.Tensor,
    window_lo: cute.Tensor,
    use_window: cutlass.Constexpr,
    row_sel: cute.Tensor | None = None,
    use_row_sel: cutlass.Constexpr = False,
    row_tree_mask: cute.Tensor | None = None,
    context_len: Int32 = Int32(0),
    use_tree_mask: cutlass.Constexpr = False,
):
    for reg_id in cutlass.range_constexpr(8):
        row_slot = (reg_id % 4) // 2
        key_local = key_base + lane_pair_base + 8 * (reg_id // 4) + (reg_id % 2)
        key_abs = tile_base + key_local
        valid = key_local < tile_tokens
        valid = valid and key_abs <= causal_hi[row_slot]
        if const_expr(use_window):
            valid = valid and key_abs >= window_lo[row_slot]
        if const_expr(use_row_sel):
            valid = valid and (row_sel[row_slot] != Int32(0))
        if const_expr(use_tree_mask):
            in_suffix = key_abs >= context_len
            rel = cutlass.select_(in_suffix, key_abs - context_len, Int32(0))
            rel_safe = cutlass.select_(rel < Int32(TREE_MASK_BITS), rel, Int32(0))
            tree_bit_ok = (rel < Int32(TREE_MASK_BITS)) and (
                ((row_tree_mask[row_slot] >> Uint32(rel_safe)) & Uint32(1)) != Uint32(0)
            )
            valid = valid and ((not in_suffix) or tree_bit_ok)
        if not valid:
            frag_S[0, 0, reg_id] = Float32(-Float32.inf)


@cute.jit
def _add_relative_bias_subtile(
    frag_S: cute.Tensor,
    bias_bytes: cute.Tensor,
    bias_row_byte: cute.Tensor,
    row_pos: cute.Tensor,
    row_valid: cute.Tensor,
    key_abs_base,
    lane_pair_base,
    extent,
    inv_sm_scale,
    s_sub: cutlass.Constexpr = 0,
):
    """S += bias[row, head, row position - key position] / softmax scale.

    ``frag_S`` holds raw q.k products, so the bias is divided by the scale
    that later turns them into logits.  A BF16 value is the high half of the
    FP32 with the same value, so the widening is exact.
    """
    for reg_id in cutlass.range_constexpr(8):
        row_slot = (reg_id % 4) // 2
        key_abs = key_abs_base + lane_pair_base + 8 * (reg_id // 4) + (reg_id % 2)
        distance = row_pos[row_slot] - key_abs
        if (
            row_valid[row_slot] != Int32(0)
            and distance >= Int32(0)
            and distance < extent
        ):
            bits = ld_global_b16(
                get_ptr_as_int64(
                    bias_bytes, bias_row_byte[row_slot] + Int64(distance) * Int64(2)
                )
            )
            frag_S[0, s_sub, reg_id] += u32_as_f32(bits << Uint32(16)) * inv_sm_scale


@cute.jit
def _issue_kv_stage_at(
    load0,
    load1,
    load2,
    load3,
    num_planes: cutlass.Constexpr,
    stage_rows: cutlass.Constexpr,
    buf_idx,
    full_mbar_ptr,
    expected_bytes,
    page_id,
    tile_token_base,
    page_size,
    tiles_per_entry,
    use_evict_first: cutlass.Constexpr = False,
    cache_policy: Int64 = Int64(0),
):
    page_idx = tile_token_base // page_size
    page_tile_idx = (tile_token_base - page_idx * page_size) // stage_rows
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(full_mbar_ptr, expected_bytes)
    src_idx = Int64(page_id) * Int64(tiles_per_entry) + Int64(page_tile_idx)
    if const_expr(use_evict_first):
        load0(
            src_idx=src_idx,
            dst_idx=buf_idx,
            tma_bar_ptr=full_mbar_ptr,
            cache_policy=cache_policy,
        )
        if const_expr(num_planes >= 2):
            load1(
                src_idx=src_idx,
                dst_idx=buf_idx,
                tma_bar_ptr=full_mbar_ptr,
                cache_policy=cache_policy,
            )
        if const_expr(num_planes >= 3):
            load2(
                src_idx=src_idx,
                dst_idx=buf_idx,
                tma_bar_ptr=full_mbar_ptr,
                cache_policy=cache_policy,
            )
        if const_expr(num_planes == 4):
            load3(
                src_idx=src_idx,
                dst_idx=buf_idx,
                tma_bar_ptr=full_mbar_ptr,
                cache_policy=cache_policy,
            )
    else:
        load0(src_idx=src_idx, dst_idx=buf_idx, tma_bar_ptr=full_mbar_ptr)
        if const_expr(num_planes >= 2):
            load1(src_idx=src_idx, dst_idx=buf_idx, tma_bar_ptr=full_mbar_ptr)
        if const_expr(num_planes >= 3):
            load2(src_idx=src_idx, dst_idx=buf_idx, tma_bar_ptr=full_mbar_ptr)
        if const_expr(num_planes == 4):
            load3(src_idx=src_idx, dst_idx=buf_idx, tma_bar_ptr=full_mbar_ptr)


@dsl_user_op
def _kv_stage_loads(
    cache,
    atom,
    payload,
    head,
    byte_offset,
    planes,
    stage_rows,
    stages,
    plane_bytes,
    kv_fp8,
    *,
    loc=None,
    ip=None,
):
    columns = 2 * PLANE_DIM if kv_fp8 else PLANE_DIM
    dtype = cutlass.Uint8 if kv_fp8 else cutlass.BFloat16
    layout = _paged_kv_tma_plane_stage_layout(stage_rows, columns, stages)
    elements = stages * stage_rows * columns
    source = cache[None, None, head, None]
    loads = []
    for plane in range(planes):
        destination = _get_memrange_tensor(
            _make_payload_memrange(
                payload, dtype, byte_offset + plane * plane_bytes, elements
            ),
            layout,
        )
        tile = cute.local_tile(source, (stage_rows, columns), (0, plane, None))
        load, _, _ = cute_copy.tma_get_copy_fn(
            atom, 0, cute.make_layout(1), tile, destination
        )
        loads.append(load)
    return tuple(loads + [loads[0]] * (4 - planes))


@cute.jit
def _pv_pair_mask(key, valid_rows, window_lo, use_window: cutlass.Constexpr):
    if const_expr(use_window):
        lo_ok = key < valid_rows and key >= window_lo
        hi_ok = key + Int32(1) < valid_rows and key + Int32(1) >= window_lo
    else:
        lo_ok = key < valid_rows
        hi_ok = key + Int32(1) < valid_rows
    return cutlass.select_(lo_ok, Uint32(0xFFFF), Uint32(0)) | cutlass.select_(
        hi_ok, Uint32(0xFFFF0000), Uint32(0)
    )


@cute.jit
def _update_mdo_states_fp32_pack_p_fast(
    s_frag: cute.Tensor,
    o_frag: cute.Tensor,
    m_frag: cute.Tensor,
    d_frag: cute.Tensor,
    p_frag: cute.Tensor,
    sm_scale_log2: Float32,
    num_mma_kv: cutlass.Constexpr,
    num_mma_d_vo: cutlass.Constexpr,
):
    """Online softmax update over ``num_mma_kv`` 16-key subtiles.

    Skips ``o_frag`` rescaling when no row in the warp advances its running max,
    and folds ``(s - m_new) * sm_scale_log2`` into a single FMA.
    """
    for row_slot in cutlass.range_constexpr(2):
        m_prev = Float32(m_frag[0, row_slot])
        m_new = Float32(m_prev)
        for mma_kv in cutlass.range_constexpr(num_mma_kv):
            m_local = _max_nan_f32(
                _max_nan_f32(
                    s_frag[0, mma_kv, row_slot * 2 + 0],
                    s_frag[0, mma_kv, row_slot * 2 + 1],
                ),
                _max_nan_f32(
                    s_frag[0, mma_kv, row_slot * 2 + 4],
                    s_frag[0, mma_kv, row_slot * 2 + 5],
                ),
            )
            m_new = _max_nan_f32(m_new, m_local)
        m_new = _max_nan_f32(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=2))
        m_new = _max_nan_f32(m_new, cute.arch.shuffle_sync_bfly(m_new, offset=1))

        if cute.arch.vote_any_sync(m_new != m_prev):
            scale_term = (
                Float32(1.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32((m_prev - m_new) * sm_scale_log2)
            )
            d_frag[0, row_slot] = Float32(d_frag[0, row_slot] * scale_term)
            for mma_d in cutlass.range_constexpr(num_mma_d_vo):
                o_frag[0, mma_d, row_slot * 2 + 0] *= scale_term
                o_frag[0, mma_d, row_slot * 2 + 1] *= scale_term
                o_frag[0, mma_d, row_slot * 2 + 4] *= scale_term
                o_frag[0, mma_d, row_slot * 2 + 5] *= scale_term

        neg_m_scaled = Float32(-m_new * sm_scale_log2)
        p_sum_total = Float32(0.0)
        for mma_kv in cutlass.range_constexpr(num_mma_kv):
            p0 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(
                    s_frag[0, mma_kv, row_slot * 2 + 0] * sm_scale_log2 + neg_m_scaled
                )
            )
            p1 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(
                    s_frag[0, mma_kv, row_slot * 2 + 1] * sm_scale_log2 + neg_m_scaled
                )
            )
            p2 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(
                    s_frag[0, mma_kv, row_slot * 2 + 4] * sm_scale_log2 + neg_m_scaled
                )
            )
            p3 = (
                Float32(0.0)
                if m_new == -Float32.inf
                else _exp2_approx_ftz_f32(
                    s_frag[0, mma_kv, row_slot * 2 + 5] * sm_scale_log2 + neg_m_scaled
                )
            )
            p_sum_total += (p0 + p1) + (p2 + p3)
            p_frag[0, mma_kv, row_slot + 0] = pack_f32x2_to_bfloat2(p0, p1)
            p_frag[0, mma_kv, row_slot + 2] = pack_f32x2_to_bfloat2(p2, p3)
        p_sum_total += cute.arch.shuffle_sync_bfly(p_sum_total, offset=2)
        p_sum_total += cute.arch.shuffle_sync_bfly(p_sum_total, offset=1)
        d_frag[0, row_slot] += p_sum_total
        m_frag[0, row_slot] = Float32(m_new)


@cute.jit
def _qk_fp8_into_sfrag(
    frag_S,
    q_regs,
    k_plane0,
    k_plane1,
    lane,
    key_base,
    num_mma_d_qk,
    s_sub: cutlass.Constexpr = 0,
):
    """S += Q K^T over one 16-key sub-tile of 128-byte FP8 K rows.

    ``ldmatrix`` reads the swizzled FP8 rows as b16 pairs: lane (g, t) of an
    8x8 matrix receives key g's bytes 4t..4t+3 of a 16-column step, widened
    exactly to two BF16 pairs that serve as the B fragment's k 2t..2t+1 and
    2t+8..2t+9.  Q's registers hold the same columns in the same order, so
    every step multiplies matching dims.  One ``x4`` load covers two steps of
    both 8-key halves; a 192-wide head's steps 8..11 read the second plane.
    """
    mat = lane // Int32(8)
    key_row = key_base + (mat % Int32(2)) * Int32(8) + lane % Int32(8)
    row_swizzle = key_row % Int32(8)
    for pair in cutlass.range_constexpr(num_mma_d_qk // 2):
        step = 2 * pair
        plane = k_plane0 if step < 8 else k_plane1
        chunk = Int32(step % 8) + mat // Int32(2)
        r0, r1, r2, r3 = ldmatrix_m8n8x4_b16(
            plane + (key_row * Int32(8) + (chunk ^ row_swizzle)) * Int32(16)
        )
        for half in cutlass.range_constexpr(2):
            b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(r0 if half == 0 else r2)
            b2, b3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(r1 if half == 0 else r3)
            s_idx = step + half
            d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
                frag_S[0, s_sub, 0],
                frag_S[0, s_sub, 1],
                frag_S[0, s_sub, 2],
                frag_S[0, s_sub, 3],
                frag_S[0, s_sub, 4],
                frag_S[0, s_sub, 5],
                frag_S[0, s_sub, 6],
                frag_S[0, s_sub, 7],
                q_regs[s_idx, 0, 0],
                q_regs[s_idx, 0, 1],
                q_regs[s_idx, 0, 2],
                q_regs[s_idx, 0, 3],
                b0,
                b1,
                b2,
                b3,
            )
            frag_S[0, s_sub, 0] = d0
            frag_S[0, s_sub, 1] = d1
            frag_S[0, s_sub, 2] = d2
            frag_S[0, s_sub, 3] = d3
            frag_S[0, s_sub, 4] = d4
            frag_S[0, s_sub, 5] = d5
            frag_S[0, s_sub, 6] = d6
            frag_S[0, s_sub, 7] = d7


@cute.jit
def _pv_fp8_into_ofrag(
    o_frag,
    p_frag,
    v_plane0,
    v_plane1,
    lane,
    key_base,
    num_mma_d_vo,
    valid_rows,
    window_lo,
    p_sub: cutlass.Constexpr = 0,
    mask_v: cutlass.Constexpr = True,
    use_window: cutlass.Constexpr = True,
):
    """O += P V over one 16-key sub-tile of 128-byte FP8 V rows.

    SM120's transposed byte ``ldmatrix`` loads a 16-key x 16-column block per
    output step; the lane-to-row order yields the BF16 B fragments of both
    8-column halves after an exact widening.  P stays BF16 and the V dequant
    scale is applied to the FP32 output.
    """
    lane16 = lane % Int32(16)
    lane_row = (
        (lane16 & Int32(0x1))
        | ((lane16 & Int32(0x4)) >> Int32(1))
        | ((lane16 & Int32(0x8)) >> Int32(1))
        | ((lane16 & Int32(0x2)) << Int32(2))
    )
    v_row = key_base + lane_row
    row_swizzle = v_row % Int32(8)
    mask_lo = Uint32(0xFFFFFFFF)
    mask_hi = Uint32(0xFFFFFFFF)
    if const_expr(mask_v):
        key = key_base + (lane % Int32(4)) * Int32(2)
        mask_lo = _pv_pair_mask(key, valid_rows, window_lo, use_window)
        mask_hi = _pv_pair_mask(key + Int32(8), valid_rows, window_lo, use_window)
    for mma_d in cutlass.range_constexpr(num_mma_d_vo):
        v_plane = v_plane0 if mma_d < 8 else v_plane1
        f0, f1 = ldmatrix_m16n16x1_trans_b8(
            v_plane + (v_row * Int32(8) + (Int32(mma_d % 8) ^ row_swizzle)) * Int32(16)
        )
        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(f0)
        b2, b3 = fp8x4_e4m3_to_bfloat2x2_native_sm120(f1)
        if const_expr(mask_v):
            b0 = b0 & mask_lo
            b1 = b1 & mask_hi
            b2 = b2 & mask_lo
            b3 = b3 & mask_hi
        d0, d1, d2, d3, d4, d5, d6, d7 = bf16_mma_m16n16k16_f32(
            o_frag[0, mma_d, 0],
            o_frag[0, mma_d, 1],
            o_frag[0, mma_d, 2],
            o_frag[0, mma_d, 3],
            o_frag[0, mma_d, 4],
            o_frag[0, mma_d, 5],
            o_frag[0, mma_d, 6],
            o_frag[0, mma_d, 7],
            p_frag[0, p_sub, 0],
            p_frag[0, p_sub, 1],
            p_frag[0, p_sub, 2],
            p_frag[0, p_sub, 3],
            b0,
            b1,
            b2,
            b3,
        )
        o_frag[0, mma_d, 0] = d0
        o_frag[0, mma_d, 1] = d1
        o_frag[0, mma_d, 2] = d2
        o_frag[0, mma_d, 3] = d3
        o_frag[0, mma_d, 4] = d4
        o_frag[0, mma_d, 5] = d5
        o_frag[0, mma_d, 6] = d6
        o_frag[0, mma_d, 7] = d7


class PagedDecodeKernel:
    """Warp-specialized split-KV decode/verify attention over paged K/V (see module doc)."""

    def __init__(
        self,
        *,
        group_size: int,
        max_q_per_req: int = 8,
        window_left: int = -1,
        has_sinks: bool = False,
        split_kv: bool = True,
        stage_rows: int = 16,
        num_stages: int = 9,
        num_consumer_warps: int = 8,
        min_tiles_per_split: int = 4,
        head_dim_qk: int = 192,
        head_dim_vo: int = 128,
        page_size: int = 64,
        head_splits: int = 1,
        causal: bool = True,
        kv_fp8: bool = False,
        kv_format: str | None = None,
        descale_layout: str = "tensor",
        has_relative_bias: bool = False,
        sink_layout: str = "head",
        tail_pages_per_request: int = 0,
        msa_block_sparse: bool = False,
        has_tree_mask: bool = False,
    ):
        if kv_format is None:
            kv_format = "float8_e4m3fn" if kv_fp8 else "bfloat16"
        if kv_format not in _KV_FORMATS:
            raise ValueError(
                f"kv_format must be one of {_KV_FORMATS}, got {kv_format!r}"
            )
        if sink_layout not in ("head", "row"):
            raise ValueError(f"unsupported sink layout {sink_layout!r}")
        self.sink_per_row = sink_layout == "row"
        self.tail_pages_per_request = int(tail_pages_per_request)
        if stage_rows not in (16, 32) or page_size % stage_rows != 0:
            raise ValueError(f"unsupported stage rows {stage_rows}")
        # The grid's z index also selects one of ``head_splits`` slices of the
        # KV head's query heads (fewer packed rows per CTA, more CTAs); with
        # split-KV, z = split * head_splits + slice.
        if head_splits < 1 or group_size % head_splits != 0:
            raise ValueError(f"unsupported head split {head_splits}")
        # Rows are packed (query token, head) pairs; a row group is 16 rows and
        # a partial last group is masked at run time.
        rows_cap = (group_size // head_splits) * max_q_per_req
        if (rows_cap + 15) // 16 > num_consumer_warps:
            raise ValueError(f"unsupported row capacity {rows_cap}")
        self.head_splits = int(head_splits)
        self.group_size = int(group_size)
        self.max_q_per_req = int(max_q_per_req)
        self.window_left = int(window_left)
        self.has_sinks = bool(has_sinks)
        self.has_relative_bias = bool(has_relative_bias)
        self.split_kv = bool(split_kv)
        # Split partials exclude the sink logit; the merge adds it once.
        self.sinks_in_kernel = self.has_sinks and not self.split_kv
        self.causal = bool(causal)
        self.kv_format = kv_format
        self.kv_fp8 = kv_format == "float8_e4m3fn"
        self.kv_nvfp4 = is_nvfp4_kv_format(kv_format)
        self.msa_block_sparse = bool(msa_block_sparse)
        self.has_tree_mask = bool(has_tree_mask)
        if self.has_tree_mask and not self.causal:
            raise ValueError("PagedDecodeKernel has_tree_mask requires causal=True")
        if self.msa_block_sparse:
            if self.has_tree_mask:
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse does not support tree_mask"
                )
            if self.kv_format != "nvfp4_4o6k":
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse requires kv_format='nvfp4_4o6k'"
                )
            if (int(head_dim_qk), int(head_dim_vo)) != (128, 128):
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse requires head_dim=(128, 128)"
                )
            if int(page_size) != MSA_BLOCK_TOKENS:
                raise ValueError(
                    f"PagedDecodeKernel msa_block_sparse requires page_size={MSA_BLOCK_TOKENS}"
                )
            if not self.causal:
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse requires causal=True"
                )
            if self.window_left >= 0:
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse does not support window_left >= 0"
                )
            if self.has_sinks:
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse does not support attention sinks"
                )
            if self.has_relative_bias:
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse does not support relative bias"
                )
            if self.tail_pages_per_request != 0:
                raise ValueError(
                    "PagedDecodeKernel msa_block_sparse does not support tail pages"
                )
            if int(max_q_per_req) > MSA_DECODE_MAX_Q:
                raise ValueError(
                    f"PagedDecodeKernel msa_block_sparse requires max_q_per_req <= {MSA_DECODE_MAX_Q}, got {max_q_per_req}"
                )
        if descale_layout not in ("tensor", "request", "head"):
            raise ValueError(f"unsupported descale layout {descale_layout!r}")
        self.descale_layout = descale_layout
        self.stage_rows = int(stage_rows)
        self.num_stages = int(num_stages)
        self.ncw = int(num_consumer_warps)
        self.num_warps = self.ncw + 1
        self.min_tiles_per_split = int(min_tiles_per_split)
        validate_decode_dims(head_dim_qk, head_dim_vo, self.kv_nvfp4)
        if self.kv_nvfp4 and not self.causal:
            raise ValueError("NVFP4 decode supports causal=True only")
        self.head_dim_qk = int(head_dim_qk)
        # Scratch and merge retain the full value width.
        self.head_dim_vo = vo_tile_width(self.head_dim_qk, int(head_dim_vo))
        self.vo_tiles = int(head_dim_vo) // self.head_dim_vo
        self.page_size = int(page_size)
        self.num_mma_d_qk = self.head_dim_qk // 16
        self.num_mma_d_vo = self.head_dim_vo // 16
        if self.kv_nvfp4:
            # NVFP4 scale strides need not be 16 B aligned. Use cp.async.
            (
                self.k_data_stage_bytes,
                self.k_scale_stage_bytes,
                self.v_data_stage_bytes,
                self.v_scale_stage_bytes,
                self.nvfp4_stage_bytes,
            ) = kv_stage_sizes(self.stage_rows, self.head_dim_qk, self.head_dim_vo)
            self.num_k_planes = 0
            self.num_v_planes = 0
            self.kv_plane_stage_bytes = 0
            self.kv_plane_total_bytes = 0
            self.k_bytes = self.num_stages * self.nvfp4_stage_bytes
            self.v_bytes = 0
            self.kv_copy_bytes_k = 0
            self.kv_copy_bytes_v = 0
        else:
            # A TMA plane row is 128 bytes: 64 BF16 or 128 FP8 columns.  FP8 K
            # takes one plane per 128 columns (a 192-wide head's second plane is
            # half used; TMA zero-fills the columns past the head).
            self.k_data_stage_bytes = 0
            self.k_scale_stage_bytes = 0
            self.v_data_stage_bytes = 0
            self.v_scale_stage_bytes = 0
            self.nvfp4_stage_bytes = 0
            self.num_k_planes = (
                (self.head_dim_qk + 127) // 128
                if self.kv_fp8
                else self.head_dim_qk // PLANE_DIM
            )
            self.num_v_planes = (
                (self.head_dim_vo + 127) // 128
                if self.kv_fp8
                else self.head_dim_vo // PLANE_DIM
            )
            self.kv_plane_stage_bytes = self.stage_rows * 128
            self.kv_plane_total_bytes = self.num_stages * self.kv_plane_stage_bytes
            self.k_bytes = self.num_k_planes * self.kv_plane_total_bytes
            self.v_bytes = self.num_v_planes * self.kv_plane_total_bytes
            self.kv_copy_bytes_k = self.num_k_planes * self.kv_plane_stage_bytes
            self.kv_copy_bytes_v = self.num_v_planes * self.kv_plane_stage_bytes
        # The key-group combine reuses the payload after the stage loop:
        # o fragments + (m, d).
        self.comb_o_floats = self.ncw * self.num_mma_d_vo * 8 * 32
        self.comb_md_floats = self.ncw * 2 * 32
        comb_bytes = (self.comb_o_floats + 2 * self.comb_md_floats) * 4
        self.shared_storage_bytes = max(self.k_bytes + self.v_bytes, comb_bytes)
        msa_extra = MSA_SMEM_BYTES if self.msa_block_sparse else 0
        if self.shared_storage_bytes + msa_extra + 2048 > SMEM_LIMIT:
            raise ValueError(
                f"shared storage {self.shared_storage_bytes + msa_extra} exceeds SM120 limit"
            )

    def _get_shared_storage_cls(self):
        class SharedStorage:
            pass

        if self.kv_nvfp4:
            ann = {
                "full_K": cute.struct.MemRange[cutlass.Int64, self.num_stages],
                "empty": cute.struct.MemRange[cutlass.Int64, self.num_stages],
            }
            if self.msa_block_sparse:
                ann["msa_blocks"] = cute.struct.MemRange[
                    cutlass.Int32, MSA_DECODE_MAX_UNION
                ]
                ann["msa_masks"] = cute.struct.MemRange[
                    cutlass.Uint32, MSA_DECODE_MAX_UNION
                ]
                ann["msa_count"] = cute.struct.MemRange[cutlass.Int32, 4]
            ann["payload"] = cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, int(self.shared_storage_bytes)],
                16,
            ]
            SharedStorage.__annotations__ = ann
        else:
            SharedStorage.__annotations__ = {
                "full_K": cute.struct.MemRange[cutlass.Int64, self.num_stages],
                "full_V": cute.struct.MemRange[cutlass.Int64, self.num_stages],
                "empty": cute.struct.MemRange[cutlass.Int64, self.num_stages],
                "payload": cute.struct.Align[
                    cute.struct.MemRange[cutlass.Uint8, int(self.shared_storage_bytes)],
                    1024,
                ],
            }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mVCache: cute.Tensor,
        mPageTable: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        mOPart: cute.Tensor,
        mLsePart: cute.Tensor,
        mSinks: cute.Tensor,
        mKDescale: cute.Tensor,
        mVDescale: cute.Tensor,
        mRelBias: cute.Tensor,
        mTailK: cute.Tensor,
        mTailV: cute.Tensor,
        mTailKScales: cute.Tensor,
        mTailVScales: cute.Tensor,
        mQ2KIndices: Optional[cute.Tensor],
        mTreeMask: Optional[cute.Tensor],
        sm_scale: Float32,
        stream: cuda.CUstream,
    ):
        """FP8 caches arrive as uint8 views with fp32 dequant scales: one value
        (``[1]``), per request (``[B]``) or per request and KV head
        (``[B, Hkv]``); the K scale joins the softmax scale and the V scale
        multiplies the output.  NVFP4 (``nvfp4_4o6k`` and ``nvfp4_4o6kv``)
        caches arrive as packed uint8
        ``[pages, P, Hkv, D // 2]`` with E4M3 block-16 scales in
        ``mKDescale``/``mVDescale`` (``[pages, P, Hkv, D // 16]`` uint8,
        4-byte aligned for ``Dqk=192`` and 8-byte aligned otherwise).
        BF16 caches ignore both scale tensors.

        ``mRelBias`` is BF16 ``[rows, Hq, extent]``, indexed by the same row
        as ``mQ``; kernels built without the relative bias never read it."""
        mQ = _assume_tensor_aligned(mQ)
        mKCache = _assume_tensor_aligned(mKCache)
        mVCache = _assume_tensor_aligned(mVCache)
        tma_atom_K, tma_atom_V = None, None
        tma_tensor_K, tma_tensor_V = mKCache, mVCache
        tail_atom_K, tail_atom_V = None, None
        tail_tensor_K, tail_tensor_V = mTailK, mTailV
        k_tiles_per_entry, v_tiles_per_entry = Int32(1), Int32(1)
        tail_k_tiles_per_entry, tail_v_tiles_per_entry = Int32(1), Int32(1)
        if const_expr(not self.kv_nvfp4):
            mKCacheT = _make_paged_kv_tma_source_tensor(mKCache, self.stage_rows)
            mVCacheT = _make_paged_kv_tma_source_tensor(mVCache, self.stage_rows)
            # A TMA plane is 128 bytes per row: 64 BF16 or 128 FP8 columns.
            tma_cols = 2 * PLANE_DIM if const_expr(self.kv_fp8) else PLANE_DIM
            plane_layout = _paged_kv_tma_plane_layout(self.stage_rows, tma_cols)
            tma_op = cpasync.CopyBulkTensorTileG2SOp()
            tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
                tma_op, mKCacheT, plane_layout, (self.stage_rows, tma_cols), 1
            )
            tma_atom_V, tma_tensor_V = cpasync.make_tiled_tma_atom(
                tma_op, mVCacheT, plane_layout, (self.stage_rows, tma_cols), 1
            )
            tail_atom_K, tail_atom_V = tma_atom_K, tma_atom_V
            tail_tensor_K, tail_tensor_V = tma_tensor_K, tma_tensor_V
            if const_expr(self.tail_pages_per_request > 0):
                mTailK = _assume_tensor_aligned(mTailK)
                mTailV = _assume_tensor_aligned(mTailV)
                tail_source_K = _make_paged_kv_tma_source_tensor(
                    mTailK, self.stage_rows
                )
                tail_source_V = _make_paged_kv_tma_source_tensor(
                    mTailV, self.stage_rows
                )
                tail_atom_K, tail_tensor_K = cpasync.make_tiled_tma_atom(
                    tma_op, tail_source_K, plane_layout, (self.stage_rows, tma_cols), 1
                )
                tail_atom_V, tail_tensor_V = cpasync.make_tiled_tma_atom(
                    tma_op, tail_source_V, plane_layout, (self.stage_rows, tma_cols), 1
                )
                tail_k_tiles_per_entry = mTailK.stride[0] // (
                    self.stage_rows * mTailK.stride[1]
                )
                tail_v_tiles_per_entry = mTailV.stride[0] // (
                    self.stage_rows * mTailV.stride[1]
                )
            k_tiles_per_entry = mKCache.stride[0] // (
                self.stage_rows * mKCache.stride[1]
            )
            v_tiles_per_entry = mVCache.stride[0] // (
                self.stage_rows * mVCache.stride[1]
            )
        num_splits = (
            mLsePart.shape[2] * self.head_splits
            if const_expr(self.split_kv)
            else self.head_splits
        )
        launch_kwargs = {
            "grid": (mSeqLens.shape[0], mKCache.shape[2] * self.vo_tiles, num_splits),
            "block": [32, self.num_warps, 1],
            "stream": stream,
        }
        if const_expr(not self.kv_nvfp4):
            launch_kwargs["min_blocks_per_mp"] = 1
        self.kernel(
            mQ,
            tma_tensor_K,
            tma_tensor_V,
            mPageTable,
            mSeqLens,
            mCuSeqlensQ,
            mO,
            mOPart,
            mLsePart,
            mSinks,
            mKDescale,
            mVDescale,
            mRelBias,
            tail_tensor_K,
            tail_tensor_V,
            mTailKScales,
            mTailVScales,
            mQ2KIndices,
            mTreeMask,
            tail_atom_K,
            tail_atom_V,
            tail_k_tiles_per_entry,
            tail_v_tiles_per_entry,
            tma_atom_K,
            tma_atom_V,
            k_tiles_per_entry,
            v_tiles_per_entry,
            Float32(sm_scale * LOG2_E),
            Float32(1.0 / sm_scale),
        ).launch(**launch_kwargs)

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKCacheT: cute.Tensor,
        mVCacheT: cute.Tensor,
        mPageTable: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        mOPart: cute.Tensor,
        mLsePart: cute.Tensor,
        mSinks: cute.Tensor,
        mKDescale: cute.Tensor,
        mVDescale: cute.Tensor,
        mRelBias: cute.Tensor,
        mTailK: cute.Tensor,
        mTailV: cute.Tensor,
        mTailKScales: cute.Tensor,
        mTailVScales: cute.Tensor,
        mQ2KIndices: Optional[cute.Tensor],
        mTreeMask: Optional[cute.Tensor],
        tail_atom_K: Optional[cute.CopyAtom],
        tail_atom_V: Optional[cute.CopyAtom],
        tail_k_tiles_per_entry: Int32,
        tail_v_tiles_per_entry: Int32,
        tma_atom_K: Optional[cute.CopyAtom],
        tma_atom_V: Optional[cute.CopyAtom],
        k_tiles_per_entry: Int32,
        v_tiles_per_entry: Int32,
        sm_scale_log2_base: Float32,
        inv_sm_scale_base: Float32,
    ):
        STAGE = self.stage_rows
        S = self.num_stages
        NCW = self.ncw
        lane, warp, _ = cute.arch.thread_idx()
        request_idx, block_y, split_idx = cute.arch.block_idx()
        kv_head_idx, vo_offset = value_tile(block_y, self.vo_tiles, self.head_dim_vo)
        head_slice = split_idx
        num_splits = 1
        if const_expr(self.split_kv):
            _, _, num_splits = cute.arch.grid_dim()
            if const_expr(self.head_splits > 1):
                num_splits = num_splits // Int32(self.head_splits)
                head_slice = split_idx % Int32(self.head_splits)
                split_idx = split_idx // Int32(self.head_splits)

        q_start = mCuSeqlensQ[request_idx]
        qo_len = mCuSeqlensQ[request_idx + 1] - q_start
        seq_len = mSeqLens[request_idx]
        if qo_len <= Int32(0) or seq_len <= Int32(0):
            _exit_thread()
        context_len = seq_len - qo_len
        # The m/d states hold raw q.k products; FP8 K dequant scales them into
        # logits, V dequant scales the finished output.
        sm_scale_log2 = sm_scale_log2_base
        inv_sm_scale = inv_sm_scale_base
        v_scale = Float32(1.0)
        if const_expr(self.kv_fp8):
            k_descale = Float32(0.0)
            if const_expr(self.descale_layout == "head"):
                k_descale = mKDescale[request_idx, kv_head_idx]
                v_scale = mVDescale[request_idx, kv_head_idx]
            elif const_expr(self.descale_layout == "request"):
                k_descale = mKDescale[request_idx]
                v_scale = mVDescale[request_idx]
            else:
                k_descale = mKDescale[0]
                v_scale = mVDescale[0]
            sm_scale_log2 = sm_scale_log2_base * k_descale
            inv_sm_scale = inv_sm_scale_base / k_descale
        group_size = Int32(self.group_size)
        sub_group = Int32(self.group_size // self.head_splits)
        head_base = kv_head_idx * group_size
        if const_expr(self.head_splits > 1):
            head_base = head_base + head_slice * sub_group
        packed_rows = qo_len * sub_group

        num_row_groups = (packed_rows + 15) // 16
        if num_row_groups > Int32(NCW):
            _exit_thread()
        num_key_groups = Int32(NCW) // num_row_groups
        if num_key_groups > Int32(S):
            num_key_groups = Int32(S)
        stages_per_group = Int32(S) // num_key_groups
        tidx = lane + warp * Int32(32)

        SharedStorage = self._get_shared_storage_cls()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        full_K = storage.full_K.data_ptr()
        empty = storage.empty.data_ptr()
        full_V = full_K
        if const_expr(self.kv_nvfp4):
            if tidx < Int32(S):
                cute.arch.mbarrier_init(full_K + tidx, Int32(32))
                cute.arch.mbarrier_init(empty + tidx, num_row_groups * Int32(32))
        else:
            full_V = storage.full_V.data_ptr()
            if tidx < Int32(S):
                cute.arch.mbarrier_init(full_K + tidx, Int32(1))
                cute.arch.mbarrier_init(full_V + tidx, Int32(1))
                cute.arch.mbarrier_init(empty + tidx, num_row_groups)
        cute.arch.mbarrier_init_fence()

        sMsaBlocks = None
        sMsaMasks = None
        if const_expr(self.msa_block_sparse):
            sMsaBlocks = storage.msa_blocks.get_tensor(
                cute.make_layout((MSA_DECODE_MAX_UNION,), stride=(1,))
            )
            sMsaMasks = storage.msa_masks.get_tensor(
                cute.make_layout((MSA_DECODE_MAX_UNION,), stride=(1,))
            )
            sMsaCount = storage.msa_count.get_tensor(
                cute.make_layout((4,), stride=(1,))
            )
            if warp == Int32(0):
                pt_width = mPageTable.shape[1]
                q2k_cap = mQ2KIndices.shape[1]
                union_count = Int32(0)
                tok_limit = cutlass.select_(
                    qo_len < Int32(MSA_DECODE_MAX_Q), qo_len, Int32(MSA_DECODE_MAX_Q)
                )
                tok = Int32(0)
                while tok < tok_limit:
                    q_row = q_start + tok
                    visible_len = context_len + tok + Int32(1)
                    visible_len = cutlass.select_(
                        visible_len < seq_len, visible_len, seq_len
                    )
                    visible_blocks = cutlass.select_(
                        visible_len > Int32(0),
                        Int32(1) + (visible_len - Int32(1)) // Int32(MSA_BLOCK_TOKENS),
                        Int32(0),
                    )
                    tok_bit = Uint32(1) << Uint32(tok)
                    my_blk = Int32(-1)
                    if lane < Int32(MSA_TOPK) and q_row >= Int32(0) and q_row < q2k_cap:
                        cand = mQ2KIndices[kv_head_idx, q_row, lane]
                        if (
                            cand >= Int32(0)
                            and cand < pt_width
                            and cand < visible_blocks
                        ):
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
                                    if sMsaBlocks[idx] == blk:
                                        match = Int32(1)
                                ballot = Uint32(
                                    cute.arch.vote_ballot_sync(match != Int32(0))
                                )
                                if ballot != Uint32(0):
                                    lsb = ballot & (Uint32(0) - ballot)
                                    found_slot = base + (
                                        Int32(31) - Int32(cute.arch.clz(lsb))
                                    )
                                    found = Int32(1)
                                base += Int32(32)
                            if found != Int32(0):
                                if lane == Int32(0):
                                    sMsaMasks[found_slot] = (
                                        sMsaMasks[found_slot] | tok_bit
                                    )
                                cute.arch.sync_warp()
                            elif union_count < Int32(MSA_DECODE_MAX_UNION):
                                if lane == Int32(0):
                                    sMsaBlocks[union_count] = blk
                                    sMsaMasks[union_count] = tok_bit
                                union_count += Int32(1)
                                cute.arch.sync_warp()
                    tok += Int32(1)
                if lane == Int32(0):
                    sMsaCount[0] = union_count
        cute.arch.sync_threads()

        tile_begin = Int32(0)
        tile_end = Int32(0)
        if const_expr(self.msa_block_sparse):
            union_count = storage.msa_count.get_tensor(
                cute.make_layout((4,), stride=(1,))
            )[0]
            tile_begin = Int32(0)
            tile_end = union_count * Int32(self.page_size // STAGE)
        else:
            first_key = Int32(0)
            if const_expr(self.window_left >= 0):
                first_key = cutlass.select_(
                    context_len - Int32(self.window_left) > Int32(0),
                    context_len - Int32(self.window_left),
                    Int32(0),
                )
            tile_begin = first_key // STAGE
            tile_end = (seq_len + (STAGE - 1)) // STAGE
        my_tile_lo = tile_begin
        my_tile_hi = tile_end
        if const_expr(self.split_kv):
            num_tiles = tile_end - tile_begin
            tiles_per_split = (num_tiles + num_splits - 1) // num_splits
            tiles_per_split = cutlass.select_(
                tiles_per_split < Int32(self.min_tiles_per_split),
                Int32(self.min_tiles_per_split),
                tiles_per_split,
            )
            my_tile_lo = tile_begin + split_idx * tiles_per_split
            my_tile_hi = cutlass.select_(
                my_tile_lo + tiles_per_split < tile_end,
                my_tile_lo + tiles_per_split,
                tile_end,
            )
            if my_tile_lo >= tile_end:
                if const_expr(self.msa_block_sparse):
                    if warp == Int32(0):
                        idx = lane
                        while idx < packed_rows:
                            tok = idx // sub_group
                            h_off = idx - tok * sub_group
                            mLsePart[q_start + tok, head_base + h_off, split_idx] = (
                                Float32(-Float32.inf)
                            )
                            idx += Int32(32)
                _exit_thread()
        chunk_start = my_tile_lo * STAGE
        # Dense paths bound tiles with physical chunk_end; MSA derives each
        # tile's physical length from seq_len - (block_id * page_size + tok_in_page).
        chunk_end = Int32(0)
        if const_expr(not self.msa_block_sparse):
            chunk_end = cutlass.select_(
                my_tile_hi * STAGE < seq_len, my_tile_hi * STAGE, seq_len
            )
        ntiles = my_tile_hi - my_tile_lo

        payload_u8 = storage.payload.get_tensor(
            cute.make_layout((self.shared_storage_bytes,), stride=(1,))
        )
        payload_base_addr = shared_ptr_to_u32(payload_u8.iterator)

        is_producer = warp == Int32(NCW)
        is_consumer = warp < num_row_groups * num_key_groups
        row_group = warp % num_row_groups
        key_group = warp // num_row_groups

        o_frag = cute.make_rmem_tensor(
            cute.make_layout(
                (1, self.num_mma_d_vo, 8), stride=(self.num_mma_d_vo * 8, 8, 1)
            ),
            Float32,
        )
        m_frag = cute.make_rmem_tensor(cute.make_layout((1, 2), stride=(2, 1)), Float32)
        d_frag = cute.make_rmem_tensor(cute.make_layout((1, 2), stride=(2, 1)), Float32)
        row_valid = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
        q_token = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
        q_head = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
        lane_group = lane // 4
        lane_quad = lane % 4
        lane_pair_base = Int32(2 * lane_quad)
        warp_row_base = row_group * Int32(16)

        if is_producer:
            if const_expr(self.kv_nvfp4):
                run_kv_producer_loop(
                    lane,
                    vo_offset,
                    mKCacheT,
                    mKDescale,
                    mVCacheT,
                    mVDescale,
                    mPageTable,
                    request_idx,
                    kv_head_idx,
                    chunk_start,
                    ntiles,
                    num_key_groups,
                    stages_per_group,
                    payload_base_addr,
                    full_K,
                    empty,
                    self.page_size,
                    STAGE,
                    self.head_dim_qk,
                    self.head_dim_vo,
                    mTailK=mTailK,
                    mTailKScales=mTailKScales,
                    mTailV=mTailV,
                    mTailVScales=mTailVScales,
                    tail_start_page=context_len // Int32(self.page_size),
                    tail_pages_per_request=self.tail_pages_per_request,
                    sMsaBlocks=sMsaBlocks,
                    msa_block_sparse=self.msa_block_sparse,
                    use_evict_first_k=self.head_splits == 1 and self.vo_tiles == 1,
                    use_evict_first_v=self.head_splits == 1,
                )
            else:
                load_K0, load_K1, load_K2, load_K3 = _kv_stage_loads(
                    mKCacheT,
                    tma_atom_K,
                    payload_u8,
                    kv_head_idx,
                    0,
                    self.num_k_planes,
                    STAGE,
                    S,
                    self.kv_plane_total_bytes,
                    self.kv_fp8,
                )
                load_V0, load_V1, load_V2, load_V3 = _kv_stage_loads(
                    mVCacheT,
                    tma_atom_V,
                    payload_u8,
                    kv_head_idx,
                    self.k_bytes,
                    self.num_v_planes,
                    STAGE,
                    S,
                    self.kv_plane_total_bytes,
                    self.kv_fp8,
                )
                tail_load_K0, tail_load_K1, tail_load_K2, tail_load_K3 = (
                    load_K0,
                    load_K1,
                    load_K2,
                    load_K3,
                )
                tail_load_V0, tail_load_V1, tail_load_V2, tail_load_V3 = (
                    load_V0,
                    load_V1,
                    load_V2,
                    load_V3,
                )
                tail_start_page = context_len // Int32(self.page_size)
                if const_expr(self.tail_pages_per_request > 0):
                    tail_load_K0, tail_load_K1, tail_load_K2, tail_load_K3 = (
                        _kv_stage_loads(
                            mTailK,
                            tail_atom_K,
                            payload_u8,
                            kv_head_idx,
                            0,
                            self.num_k_planes,
                            STAGE,
                            S,
                            self.kv_plane_total_bytes,
                            self.kv_fp8,
                        )
                    )
                    tail_load_V0, tail_load_V1, tail_load_V2, tail_load_V3 = (
                        _kv_stage_loads(
                            mTailV,
                            tail_atom_V,
                            payload_u8,
                            kv_head_idx,
                            self.k_bytes,
                            self.num_v_planes,
                            STAGE,
                            S,
                            self.kv_plane_total_bytes,
                            self.kv_fp8,
                        )
                    )
                    cpasync.prefetch_descriptor(tail_atom_K)
                    cpasync.prefetch_descriptor(tail_atom_V)
                cpasync.prefetch_descriptor(tma_atom_K)
                cpasync.prefetch_descriptor(tma_atom_V)
                use_evict_first = self.head_splits == 1
                kv_l2_policy = (
                    create_l2_evict_first_policy().to(Int64)
                    if const_expr(use_evict_first)
                    else Int64(0)
                )
                # Fetch page ids 32 at a time, one per lane, so the TMA issue loop
                # does not serialize a dependent global load per tile.
                page_table_width = mPageTable.shape[1]
                pt_base = chunk_start // Int32(self.page_size)
                pt_idx = pt_base + lane
                pid_lane = Int32(0)
                if pt_idx < page_table_width and (
                    Int32(self.tail_pages_per_request) == Int32(0)
                    or pt_idx < tail_start_page
                ):
                    pid_lane = mPageTable[request_idx, pt_idx]
                t = Int32(0)
                while t < ntiles:
                    # Buffers are partitioned per key group so each buffer is only
                    # ever consumed by one group, in order; parity waits cannot
                    # then confuse phase k with phase k - 2.
                    kg_t = t % num_key_groups
                    j = t // num_key_groups
                    buf = kg_t * stages_per_group + j % stages_per_group
                    use = j // stages_per_group
                    if use > Int32(0):
                        cute.arch.mbarrier_wait(
                            empty + buf, phase=(use - Int32(1)) & Int32(1)
                        )
                    token_base = chunk_start + t * Int32(STAGE)
                    page_idx = token_base // Int32(self.page_size)
                    if page_idx - pt_base >= Int32(32):
                        pt_base = pt_base + Int32(32)
                        pt_idx = pt_base + lane
                        pid_lane = Int32(0)
                        if pt_idx < page_table_width and (
                            Int32(self.tail_pages_per_request) == Int32(0)
                            or pt_idx < tail_start_page
                        ):
                            pid_lane = mPageTable[request_idx, pt_idx]
                    page_id = cute.arch.shuffle_sync(pid_lane, page_idx - pt_base)
                    if const_expr(self.tail_pages_per_request > 0):
                        if page_idx >= tail_start_page:
                            tail_page = (
                                request_idx * Int32(self.tail_pages_per_request)
                                + page_idx
                                - tail_start_page
                            )
                            _issue_kv_stage_at(
                                tail_load_K0,
                                tail_load_K1,
                                tail_load_K2,
                                tail_load_K3,
                                self.num_k_planes,
                                STAGE,
                                buf,
                                full_K + buf,
                                self.kv_copy_bytes_k,
                                tail_page,
                                token_base,
                                Int32(self.page_size),
                                tail_k_tiles_per_entry,
                                use_evict_first=use_evict_first,
                                cache_policy=kv_l2_policy,
                            )
                            _issue_kv_stage_at(
                                tail_load_V0,
                                tail_load_V1,
                                tail_load_V2,
                                tail_load_V3,
                                self.num_v_planes,
                                STAGE,
                                buf,
                                full_V + buf,
                                self.kv_copy_bytes_v,
                                tail_page,
                                token_base,
                                Int32(self.page_size),
                                tail_v_tiles_per_entry,
                                use_evict_first=use_evict_first,
                                cache_policy=kv_l2_policy,
                            )
                        else:
                            _issue_kv_stage_at(
                                load_K0,
                                load_K1,
                                load_K2,
                                load_K3,
                                self.num_k_planes,
                                STAGE,
                                buf,
                                full_K + buf,
                                self.kv_copy_bytes_k,
                                page_id,
                                token_base,
                                Int32(self.page_size),
                                k_tiles_per_entry,
                                use_evict_first=use_evict_first,
                                cache_policy=kv_l2_policy,
                            )
                            _issue_kv_stage_at(
                                load_V0,
                                load_V1,
                                load_V2,
                                load_V3,
                                self.num_v_planes,
                                STAGE,
                                buf,
                                full_V + buf,
                                self.kv_copy_bytes_v,
                                page_id,
                                token_base,
                                Int32(self.page_size),
                                v_tiles_per_entry,
                                use_evict_first=use_evict_first,
                                cache_policy=kv_l2_policy,
                            )
                    else:
                        _issue_kv_stage_at(
                            load_K0,
                            load_K1,
                            load_K2,
                            load_K3,
                            self.num_k_planes,
                            STAGE,
                            buf,
                            full_K + buf,
                            self.kv_copy_bytes_k,
                            page_id,
                            token_base,
                            Int32(self.page_size),
                            k_tiles_per_entry,
                            use_evict_first=use_evict_first,
                            cache_policy=kv_l2_policy,
                        )
                        _issue_kv_stage_at(
                            load_V0,
                            load_V1,
                            load_V2,
                            load_V3,
                            self.num_v_planes,
                            STAGE,
                            buf,
                            full_V + buf,
                            self.kv_copy_bytes_v,
                            page_id,
                            token_base,
                            Int32(self.page_size),
                            v_tiles_per_entry,
                            use_evict_first=use_evict_first,
                            cache_policy=kv_l2_policy,
                        )
                    t += Int32(1)
        elif is_consumer:
            causal_hi = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            window_lo = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int32
            )
            row_tree_mask = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Uint32
            )
            for row_slot in cutlass.range_constexpr(2):
                packed_row = warp_row_base + lane_group + 8 * row_slot
                valid_row = packed_row < packed_rows
                row_valid[row_slot] = Int32(valid_row)
                token_local = packed_row // sub_group
                q_token[row_slot] = token_local
                q_head[row_slot] = head_base + (packed_row - token_local * sub_group)
                # Last visible key: the row itself (causal) or the sequence end
                # (non-causal or tree-masked, where the bitmask selects suffix
                # keys); a window bounds keys on the left only.
                row_hi = context_len + token_local
                if const_expr(not self.causal or self.has_tree_mask):
                    row_hi = seq_len - Int32(1)
                causal_hi[row_slot] = cutlass.select_(valid_row, row_hi, Int32(-1))
                window_lo[row_slot] = (
                    context_len + token_local - Int32(self.window_left)
                )
                if const_expr(self.has_tree_mask):
                    mask_val = Uint32(0)
                    if valid_row:
                        mask_val = Uint32(mTreeMask[q_start + token_local])
                    row_tree_mask[row_slot] = mask_val

            # Window lower bound shared by this warp's PV fragment: rows are
            # packed in token order, so the earliest row gives the smallest
            # window start; keys below it are unattended by every row this
            # warp's B fragment feeds. No window means no lower bound.
            if const_expr(self.window_left >= 0):
                warp_window_lo = (
                    context_len + warp_row_base // sub_group - Int32(self.window_left)
                )
            else:
                warp_window_lo = Int32(0)

            # Relative bias: each row's byte offset and position, and the key
            # range inside which some valid row of the request has a bias.
            row_pos = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
            bias_row_byte = cute.make_rmem_tensor(
                cute.make_layout((2,), stride=(1,)), Int64
            )
            bias_extent = Int32(0)
            bias_key_lo = Int32(0)
            bias_key_hi = Int32(-1)
            if const_expr(self.has_relative_bias):
                bias_extent = Int32(mRelBias.shape[2])
                bias_key_lo = context_len - bias_extent + Int32(1)
                bias_key_hi = context_len + qo_len - Int32(1)
                for row_slot in cutlass.range_constexpr(2):
                    row_pos[row_slot] = context_len + q_token[row_slot]
                    bias_row_byte[row_slot] = (
                        Int64(q_start + q_token[row_slot]) * Int64(mRelBias.stride[0])
                        + Int64(q_head[row_slot]) * Int64(mRelBias.stride[1])
                    ) * Int64(2)
            mRelBiasBytes = cute.flatten(cute.recast_tensor(mRelBias, cutlass.Uint8))

            q_regs = cute.make_rmem_tensor(
                cute.make_layout((self.num_mma_d_qk, 1, 4), stride=(4, 4, 1)), Uint32
            )
            mQBytes = cute.flatten(cute.recast_tensor(mQ, cutlass.Uint8))
            q_token_stride_bytes = Int64(mQ.stride[0]) * Int64(2)
            q_head_stride_bytes = Int64(mQ.stride[1]) * Int64(2)
            for row_slot in cutlass.range_constexpr(2):
                row_byte = (
                    Int64(q_start + q_token[row_slot]) * q_token_stride_bytes
                    + Int64(q_head[row_slot]) * q_head_stride_bytes
                )
                if const_expr(self.kv_fp8):
                    for mma_d in cutlass.range_constexpr(self.num_mma_d_qk):
                        # FP8 K fragments hold columns 4t..4t+3 of each 16-column step,
                        # so both BF16 pairs are contiguous and 8-byte aligned.
                        col = mma_d * 16 + 4 * lane_quad
                        qv0 = Uint32(0)
                        qv1 = Uint32(0)
                        if row_valid[row_slot] != Int32(0):
                            qv0, qv1 = ld_global_nc_v2_u32(
                                get_ptr_as_int64(mQBytes, row_byte + Int64(col * 2))
                            )
                        q_regs[mma_d, 0, row_slot + 0] = qv0
                        q_regs[mma_d, 0, row_slot + 2] = qv1
                else:
                    for mma_d in cutlass.range_constexpr(self.num_mma_d_qk):
                        for half in cutlass.range_constexpr(2):
                            col = mma_d * 16 + half * 8 + 2 * lane_quad
                            value = Uint32(0)
                            if row_valid[row_slot] != Int32(0):
                                value = ld_global_nc_u32(
                                    get_ptr_as_int64(mQBytes, row_byte + Int64(col * 2))
                                )
                            q_regs[mma_d, 0, row_slot + 2 * half] = value

            for mma_d in cutlass.range_constexpr(self.num_mma_d_vo):
                for reg_id in cutlass.range_constexpr(8):
                    o_frag[0, mma_d, reg_id] = Float32(0.0)
            for row_slot in cutlass.range_constexpr(2):
                m_frag[0, row_slot] = Float32(-Float32.inf)
                d_frag[0, row_slot] = Float32(1.0)
                if const_expr(self.sinks_in_kernel):
                    # The sink logit is counted once, by key group 0.
                    if row_valid[row_slot] != Int32(0) and key_group == Int32(0):
                        if const_expr(self.sink_per_row):
                            m_frag[0, row_slot] = Float32(
                                mSinks[q_start + q_token[row_slot], q_head[row_slot]]
                                * inv_sm_scale
                            )
                        else:
                            m_frag[0, row_slot] = Float32(
                                mSinks[q_head[row_slot]] * inv_sm_scale
                            )
                        # Infinite sinks zero the final output after the finite-key reduction.
                        m_frag[0, row_slot] = cutlass.select_(
                            m_frag[0, row_slot] == Float32.inf,
                            -Float32.inf,
                            m_frag[0, row_slot],
                        )

            NKV = STAGE // 16
            frag_s_tile_layout = cute.make_layout((1, NKV, 8), stride=(NKV * 8, 8, 1))
            frag_s_sub_layout = cute.make_layout((1, 1, 8), stride=(8, 8, 1))
            p_frag_tile = cute.make_rmem_tensor(
                cute.make_layout((1, NKV, 4), stride=(NKV * 4, 4, 1)), Uint32
            )
            p_frag_sub = cute.make_rmem_tensor(
                cute.make_layout((1, 1, 4), stride=(4, 4, 1)), Uint32
            )
            # A tile needs no per-element mask when every valid row sees all
            # of it: row 0 bounds the causal limit, the last row the window.
            # With tree masks, any tile touching [context_len, seq_len) must
            # take the masked path so per-row ancestor bits apply.
            causal_hi_min = context_len
            if const_expr(self.has_tree_mask):
                causal_hi_min = context_len - Int32(1)
            elif const_expr(not self.causal):
                causal_hi_min = seq_len - Int32(1)
            window_lo_max = context_len + qo_len - Int32(1) - Int32(self.window_left)
            row_sel = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
            row_sel[0] = Int32(1)
            row_sel[1] = Int32(1)
            t = key_group
            j = Int32(0)
            while t < ntiles:
                buf = key_group * stages_per_group + j % stages_per_group
                use = j // stages_per_group
                cute.arch.mbarrier_wait(full_K + buf, phase=use & Int32(1))
                warp_any_sel = True
                warp_all_sel = True
                if const_expr(self.msa_block_sparse):
                    virtual_tok = chunk_start + t * Int32(STAGE)
                    block_j = virtual_tok // Int32(self.page_size)
                    tok_in_page = virtual_tok - block_j * Int32(self.page_size)
                    block_id = sMsaBlocks[block_j]
                    block_mask = sMsaMasks[block_j]
                    tile_base = block_id * Int32(self.page_size) + tok_in_page
                    rem_tokens = seq_len - tile_base
                    tile_tokens = cutlass.select_(
                        rem_tokens > Int32(STAGE),
                        Int32(STAGE),
                        rem_tokens,
                    )
                    tile_tokens = cutlass.select_(
                        tile_tokens > Int32(0), tile_tokens, Int32(0)
                    )
                    for row_slot in cutlass.range_constexpr(2):
                        row_sel[row_slot] = Int32(
                            (row_valid[row_slot] != Int32(0))
                            and (
                                ((block_mask >> Uint32(q_token[row_slot])) & Uint32(1))
                                != Uint32(0)
                            )
                        )
                    warp_any_sel = cute.arch.vote_any_sync(
                        (row_sel[0] != Int32(0)) or (row_sel[1] != Int32(0))
                    )
                    warp_all_sel = cute.arch.vote_all_sync(
                        ((row_valid[0] == Int32(0)) or (row_sel[0] != Int32(0)))
                        and ((row_valid[1] == Int32(0)) or (row_sel[1] != Int32(0)))
                    )
                else:
                    tile_base = chunk_start + t * Int32(STAGE)
                    tile_tokens = cutlass.select_(
                        tile_base + STAGE < chunk_end,
                        Int32(STAGE),
                        chunk_end - tile_base,
                    )
                sK_data = Int32(0)
                sK_scale = Int32(0)
                sV_data = Int32(0)
                sV_scale = Int32(0)
                k0 = Int32(0)
                k1 = Int32(0)
                k2 = Int32(0)
                k3 = Int32(0)
                v0 = Int32(0)
                v1 = Int32(0)
                v2 = Int32(0)
                v3 = Int32(0)
                if const_expr(self.kv_nvfp4):
                    sK_data = payload_base_addr + buf * Int32(self.nvfp4_stage_bytes)
                    sK_scale = sK_data + Int32(self.k_data_stage_bytes)
                    sV_data = sK_scale + Int32(self.k_scale_stage_bytes)
                    sV_scale = sV_data + Int32(self.v_data_stage_bytes)
                else:
                    sKStageBytes = cute.make_tensor(
                        payload_u8.iterator,
                        cute.make_layout((self.k_bytes,), stride=(1,)),
                    )
                    sVStageBytes = cute.make_tensor(
                        payload_u8.iterator + Int32(self.k_bytes),
                        cute.make_layout((self.v_bytes,), stride=(1,)),
                    )
                    stage_off = buf * Int32(self.kv_plane_stage_bytes)
                    k0 = shared_ptr_to_u32(sKStageBytes.iterator + stage_off)
                    k1 = k0
                    k2 = k0
                    k3 = k0
                    if const_expr(self.num_k_planes >= 2):
                        k1 = shared_ptr_to_u32(
                            sKStageBytes.iterator
                            + stage_off
                            + Int32(self.kv_plane_total_bytes)
                        )
                    if const_expr(self.num_k_planes >= 3):
                        k2 = shared_ptr_to_u32(
                            sKStageBytes.iterator
                            + stage_off
                            + Int32(2 * self.kv_plane_total_bytes)
                        )
                    if const_expr(self.num_k_planes >= 4):
                        k3 = shared_ptr_to_u32(
                            sKStageBytes.iterator
                            + stage_off
                            + Int32(3 * self.kv_plane_total_bytes)
                        )
                    if const_expr(not self.kv_fp8 and self.num_k_planes == 2):
                        k2 = k1
                    v0 = shared_ptr_to_u32(sVStageBytes.iterator + stage_off)
                    v1 = v0
                    v2 = v0
                    v3 = v0
                    if const_expr(self.num_v_planes >= 2):
                        v1 = shared_ptr_to_u32(
                            sVStageBytes.iterator
                            + stage_off
                            + Int32(self.kv_plane_total_bytes)
                        )
                    if const_expr(self.num_v_planes >= 3):
                        v2 = shared_ptr_to_u32(
                            sVStageBytes.iterator
                            + stage_off
                            + Int32(2 * self.kv_plane_total_bytes)
                        )
                    if const_expr(self.num_v_planes >= 4):
                        v3 = shared_ptr_to_u32(
                            sVStageBytes.iterator
                            + stage_off
                            + Int32(3 * self.kv_plane_total_bytes)
                        )

                if const_expr(self.kv_nvfp4):
                    for sub in cutlass.range_constexpr(NKV):
                        if warp_any_sel and Int32(sub * 16) < tile_tokens:
                            frag_S = cute.make_rmem_tensor(frag_s_sub_layout, Float32)
                            frag_S.fill(0.0)
                            qk_nvfp4_into_sfrag(
                                frag_S,
                                q_regs,
                                sK_data,
                                sK_scale,
                                lane,
                                Int32(sub * 16),
                                head_dim_qk=self.head_dim_qk,
                            )
                            sub_base = tile_base + Int32(sub * 16)
                            if const_expr(self.has_relative_bias):
                                if (
                                    sub_base <= bias_key_hi
                                    and sub_base + Int32(15) >= bias_key_lo
                                ):
                                    _add_relative_bias_subtile(
                                        frag_S,
                                        mRelBiasBytes,
                                        bias_row_byte,
                                        row_pos,
                                        row_valid,
                                        sub_base,
                                        lane_pair_base,
                                        bias_extent,
                                        inv_sm_scale,
                                    )
                            interior = (
                                warp_all_sel
                                and (tile_tokens >= Int32(sub * 16 + 16))
                                and (sub_base + Int32(15) <= causal_hi_min)
                            )
                            if const_expr(self.window_left >= 0):
                                interior = interior and sub_base >= window_lo_max
                            if not interior:
                                _mask_subtile(
                                    frag_S,
                                    Int32(sub * 16),
                                    tile_base,
                                    tile_tokens,
                                    lane_pair_base,
                                    causal_hi,
                                    window_lo,
                                    self.window_left >= 0,
                                    row_sel,
                                    self.msa_block_sparse,
                                    row_tree_mask,
                                    context_len,
                                    self.has_tree_mask,
                                )
                            _update_mdo_states_fp32_pack_p_fast(
                                frag_S,
                                o_frag,
                                m_frag,
                                d_frag,
                                p_frag_sub,
                                sm_scale_log2,
                                1,
                                self.num_mma_d_vo,
                            )
                            if interior:
                                pv_nvfp4_into_ofrag(
                                    o_frag,
                                    p_frag_sub,
                                    sV_data,
                                    sV_scale,
                                    lane,
                                    Int32(sub * 16),
                                    tile_tokens,
                                    warp_window_lo - tile_base,
                                    skip_mask=True,
                                    head_dim_vo=self.head_dim_vo,
                                )
                            else:
                                pv_nvfp4_into_ofrag(
                                    o_frag,
                                    p_frag_sub,
                                    sV_data,
                                    sV_scale,
                                    lane,
                                    Int32(sub * 16),
                                    tile_tokens,
                                    warp_window_lo - tile_base,
                                    skip_mask=False,
                                    head_dim_vo=self.head_dim_vo,
                                )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    cute.arch.mbarrier_arrive(empty + buf)
                else:
                    tile_interior = (tile_tokens >= Int32(STAGE)) and (
                        tile_base + Int32(STAGE - 1) <= causal_hi_min
                    )
                    if const_expr(self.window_left >= 0):
                        tile_interior = tile_interior and tile_base >= window_lo_max

                    if tile_interior:
                        frag_S = cute.make_rmem_tensor(frag_s_tile_layout, Float32)
                        frag_S.fill(0.0)
                        if const_expr(self.kv_fp8):
                            for sub in cutlass.range_constexpr(NKV):
                                _qk_fp8_into_sfrag(
                                    frag_S,
                                    q_regs,
                                    k0,
                                    k1,
                                    lane,
                                    Int32(sub * 16),
                                    self.num_mma_d_qk,
                                    s_sub=sub,
                                )
                        else:
                            _literal_qk_mma_into_sfrag_plane_bf16(
                                frag_S,
                                Int32(0),
                                k0,
                                k1,
                                k2,
                                k3,
                                lane,
                                Int32(0),
                                Int32(0),
                                Int32(0),
                                1,
                                NKV,
                                self.num_mma_d_qk,
                                Int32(self.head_dim_qk // 8),
                                Int32(PLANE_DIM // 8),
                                q_regs=q_regs,
                                q_in_regs=True,
                            )
                        if const_expr(self.has_relative_bias):
                            for sub in cutlass.range_constexpr(NKV):
                                sub_base = tile_base + Int32(sub * 16)
                                if (
                                    sub_base <= bias_key_hi
                                    and sub_base + Int32(15) >= bias_key_lo
                                ):
                                    _add_relative_bias_subtile(
                                        frag_S,
                                        mRelBiasBytes,
                                        bias_row_byte,
                                        row_pos,
                                        row_valid,
                                        sub_base,
                                        lane_pair_base,
                                        bias_extent,
                                        inv_sm_scale,
                                        s_sub=sub,
                                    )
                        _update_mdo_states_fp32_pack_p_fast(
                            frag_S,
                            o_frag,
                            m_frag,
                            d_frag,
                            p_frag_tile,
                            sm_scale_log2,
                            NKV,
                            self.num_mma_d_vo,
                        )
                        cute.arch.mbarrier_wait(full_V + buf, phase=use & Int32(1))
                        if const_expr(self.kv_fp8):
                            for sub in cutlass.range_constexpr(NKV):
                                _pv_fp8_into_ofrag(
                                    o_frag,
                                    p_frag_tile,
                                    v0,
                                    v1,
                                    lane,
                                    Int32(sub * 16),
                                    self.num_mma_d_vo,
                                    tile_tokens,
                                    warp_window_lo - tile_base,
                                    p_sub=sub,
                                    mask_v=False,
                                    use_window=False,
                                )
                        else:
                            _literal_pv_mma_into_ofrag_plane_bf16_packed(
                                o_frag,
                                p_frag_tile,
                                v0,
                                v1,
                                v2,
                                v3,
                                lane,
                                Int32(0),
                                Int32(0),
                                1,
                                NKV,
                                self.num_mma_d_vo,
                                Int32(PLANE_DIM // 8),
                                Float32(1.0),
                                valid_rows=tile_tokens,
                                window_lo=warp_window_lo - tile_base,
                            )
                    else:
                        cute.arch.mbarrier_wait(full_V + buf, phase=use & Int32(1))
                        for sub in cutlass.range_constexpr(NKV):
                            if Int32(sub * 16) < tile_tokens:
                                frag_S = cute.make_rmem_tensor(
                                    frag_s_sub_layout, Float32
                                )
                                frag_S.fill(0.0)
                                if const_expr(self.kv_fp8):
                                    _qk_fp8_into_sfrag(
                                        frag_S,
                                        q_regs,
                                        k0,
                                        k1,
                                        lane,
                                        Int32(sub * 16),
                                        self.num_mma_d_qk,
                                    )
                                else:
                                    _literal_qk_mma_into_sfrag_plane_bf16(
                                        frag_S,
                                        Int32(0),
                                        k0,
                                        k1,
                                        k2,
                                        k3,
                                        lane,
                                        Int32(0),
                                        Int32(0),
                                        Int32(sub * 16),
                                        1,
                                        1,
                                        self.num_mma_d_qk,
                                        Int32(self.head_dim_qk // 8),
                                        Int32(PLANE_DIM // 8),
                                        q_regs=q_regs,
                                        q_in_regs=True,
                                    )
                                sub_base = tile_base + Int32(sub * 16)
                                if const_expr(self.has_relative_bias):
                                    if (
                                        sub_base <= bias_key_hi
                                        and sub_base + Int32(15) >= bias_key_lo
                                    ):
                                        _add_relative_bias_subtile(
                                            frag_S,
                                            mRelBiasBytes,
                                            bias_row_byte,
                                            row_pos,
                                            row_valid,
                                            sub_base,
                                            lane_pair_base,
                                            bias_extent,
                                            inv_sm_scale,
                                        )
                                interior = (tile_tokens >= Int32(sub * 16 + 16)) and (
                                    sub_base + Int32(15) <= causal_hi_min
                                )
                                if const_expr(self.window_left >= 0):
                                    interior = interior and sub_base >= window_lo_max
                                if not interior:
                                    _mask_subtile(
                                        frag_S,
                                        Int32(sub * 16),
                                        tile_base,
                                        tile_tokens,
                                        lane_pair_base,
                                        causal_hi,
                                        window_lo,
                                        self.window_left >= 0,
                                        row_tree_mask=row_tree_mask,
                                        context_len=context_len,
                                        use_tree_mask=self.has_tree_mask,
                                    )
                                _update_mdo_states_fp32_pack_p_fast(
                                    frag_S,
                                    o_frag,
                                    m_frag,
                                    d_frag,
                                    p_frag_sub,
                                    sm_scale_log2,
                                    1,
                                    self.num_mma_d_vo,
                                )
                                if const_expr(self.kv_fp8):
                                    if interior:
                                        _pv_fp8_into_ofrag(
                                            o_frag,
                                            p_frag_sub,
                                            v0,
                                            v1,
                                            lane,
                                            Int32(sub * 16),
                                            self.num_mma_d_vo,
                                            tile_tokens,
                                            warp_window_lo - tile_base,
                                            mask_v=False,
                                            use_window=False,
                                        )
                                    else:
                                        _pv_fp8_into_ofrag(
                                            o_frag,
                                            p_frag_sub,
                                            v0,
                                            v1,
                                            lane,
                                            Int32(sub * 16),
                                            self.num_mma_d_vo,
                                            tile_tokens,
                                            warp_window_lo - tile_base,
                                            mask_v=True,
                                            use_window=self.window_left >= 0,
                                        )
                                else:
                                    _literal_pv_mma_into_ofrag_plane_bf16_packed(
                                        o_frag,
                                        p_frag_sub,
                                        v0,
                                        v1,
                                        v2,
                                        v3,
                                        lane,
                                        Int32(0),
                                        Int32(sub * 16),
                                        1,
                                        1,
                                        self.num_mma_d_vo,
                                        Int32(PLANE_DIM // 8),
                                        Float32(1.0),
                                        valid_rows=tile_tokens,
                                        window_lo=warp_window_lo - tile_base,
                                    )
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(empty + buf)
                t += num_key_groups
                j += Int32(1)

        if const_expr(self.split_kv):
            cute.arch.griddepcontrol_launch_dependents()
        if num_key_groups == Int32(1):
            # Each consumer warp owns all keys for its rows; emit directly without SMEM combine.
            if is_consumer:
                mOPartBytes = cute.flatten(cute.recast_tensor(mOPart, cutlass.Uint8))
                for row_slot in cutlass.range_constexpr(2):
                    if row_valid[row_slot] != Int32(0):
                        m_star = m_frag[0, row_slot]
                        d_star = d_frag[0, row_slot]
                        has_mass = m_star != -Float32.inf
                        inv_d = Float32(0.0)
                        if has_mass:
                            inv_d = cute.arch.rcp_approx(d_star)
                        if const_expr(self.kv_fp8):
                            inv_d = inv_d * v_scale
                        q_row = q_start + q_token[row_slot]
                        head = q_head[row_slot]
                        positive_sink = Int32(0)
                        if const_expr(self.sinks_in_kernel):
                            sink = (
                                mSinks[q_row, head]
                                if const_expr(self.sink_per_row)
                                else mSinks[head]
                            )
                            positive_sink = Int32(sink == Float32.inf)
                        part_base = Int64(0)
                        if const_expr(self.split_kv):
                            part_base = (
                                Int64(q_row) * Int64(mOPart.stride[0])
                                + Int64(head) * Int64(mOPart.stride[1])
                                + Int64(split_idx) * Int64(mOPart.stride[2])
                            ) * Int64(4)
                        for mma_d in cutlass.range_constexpr(self.num_mma_d_vo):
                            dim_low = vo_offset + mma_d * 16 + lane_pair_base
                            o0 = o_frag[0, mma_d, row_slot * 2 + 0] * inv_d
                            o1 = o_frag[0, mma_d, row_slot * 2 + 1] * inv_d
                            o2 = o_frag[0, mma_d, row_slot * 2 + 4] * inv_d
                            o3 = o_frag[0, mma_d, row_slot * 2 + 5] * inv_d
                            if positive_sink != Int32(0):
                                o0, o1, o2, o3 = (
                                    Float32(0),
                                    Float32(0),
                                    Float32(0),
                                    Float32(0),
                                )
                            if const_expr(self.split_kv):
                                st_global_v2_f32(
                                    get_ptr_as_int64(
                                        mOPartBytes, part_base + Int64(dim_low * 4)
                                    ),
                                    o0,
                                    o1,
                                )
                                st_global_v2_f32(
                                    get_ptr_as_int64(
                                        mOPartBytes,
                                        part_base + Int64((dim_low + 8) * 4),
                                    ),
                                    o2,
                                    o3,
                                )
                            else:
                                mO[q_row, head, dim_low + 0] = o0.to(cutlass.BFloat16)
                                mO[q_row, head, dim_low + 1] = o1.to(cutlass.BFloat16)
                                mO[q_row, head, dim_low + 8] = o2.to(cutlass.BFloat16)
                                mO[q_row, head, dim_low + 9] = o3.to(cutlass.BFloat16)
                        if const_expr(self.split_kv):
                            if lane_quad == Int32(0) and vo_offset == Int32(0):
                                lse = Float32(-Float32.inf)
                                if has_mass:
                                    lse = Float32(
                                        m_star * sm_scale_log2
                                        + cute.math.log2(d_star, fastmath=True)
                                    )
                                mLsePart[q_row, head, split_idx] = lse
        else:
            # Every warp reaches here; all TMA writes have been consumed, so the
            # stage buffers can hold the key-group combine scratch.
            cute.arch.sync_threads()
            sComb = cute.make_tensor(
                cute.recast_ptr(payload_u8.iterator.align(16), dtype=Float32),
                cute.make_layout(
                    (self.comb_o_floats + 2 * self.comb_md_floats,), stride=(1,)
                ),
            )
            o_words = self.num_mma_d_vo * 8 * 32
            md_base = self.comb_o_floats
            if is_consumer:
                for mma_d in cutlass.range_constexpr(self.num_mma_d_vo):
                    for reg_id in cutlass.range_constexpr(8):
                        sComb[warp * o_words + (mma_d * 8 + reg_id) * 32 + lane] = (
                            o_frag[0, mma_d, reg_id]
                        )
                for row_slot in cutlass.range_constexpr(2):
                    sComb[md_base + (warp * 2 + row_slot) * 32 + lane] = m_frag[
                        0, row_slot
                    ]
                    sComb[
                        md_base
                        + self.comb_md_floats
                        + (warp * 2 + row_slot) * 32
                        + lane
                    ] = d_frag[0, row_slot]
            cute.arch.sync_threads()

            scales = cute.make_rmem_tensor(
                cute.make_layout((NCW,), stride=(1,)), Float32
            )
            if is_consumer:
                mOPartBytes = cute.flatten(cute.recast_tensor(mOPart, cutlass.Uint8))
                for row_slot in cutlass.range_constexpr(2):
                    if row_valid[row_slot] != Int32(0):
                        # Every warp of the row group derives the same (m*, d*) and
                        # then finalizes only its share of the value columns.
                        m_star = Float32(-Float32.inf)
                        for k in cutlass.range_constexpr(NCW):
                            if Int32(k) < num_key_groups:
                                w = row_group + Int32(k) * num_row_groups
                                m_star = _max_nan_f32(
                                    m_star,
                                    sComb[md_base + (w * 2 + row_slot) * 32 + lane],
                                )
                        has_mass = m_star != -Float32.inf
                        d_star = Float32(0.0)
                        for k in cutlass.range_constexpr(NCW):
                            scales[k] = Float32(0.0)
                            if Int32(k) < num_key_groups and has_mass:
                                w = row_group + Int32(k) * num_row_groups
                                m_k = sComb[md_base + (w * 2 + row_slot) * 32 + lane]
                                if m_k != -Float32.inf:
                                    scales[k] = cute.math.exp2(
                                        (m_k - m_star) * sm_scale_log2, fastmath=True
                                    )
                                d_star += (
                                    scales[k]
                                    * sComb[
                                        md_base
                                        + self.comb_md_floats
                                        + (w * 2 + row_slot) * 32
                                        + lane
                                    ]
                                )
                        inv_d = Float32(0.0)
                        if has_mass:
                            inv_d = cute.arch.rcp_approx(d_star)
                        if const_expr(self.kv_fp8):
                            inv_d = inv_d * v_scale
                        q_row = q_start + q_token[row_slot]
                        head = q_head[row_slot]
                        positive_sink = Int32(0)
                        if const_expr(self.sinks_in_kernel):
                            sink = (
                                mSinks[q_row, head]
                                if const_expr(self.sink_per_row)
                                else mSinks[head]
                            )
                            positive_sink = Int32(sink == Float32.inf)
                        part_base = Int64(0)
                        if const_expr(self.split_kv):
                            part_base = (
                                Int64(q_row) * Int64(mOPart.stride[0])
                                + Int64(head) * Int64(mOPart.stride[1])
                                + Int64(split_idx) * Int64(mOPart.stride[2])
                            ) * Int64(4)
                        for mma_d in cutlass.range_constexpr(self.num_mma_d_vo):
                            if Int32(mma_d) % num_key_groups == key_group:
                                a0 = Float32(0.0)
                                a1 = Float32(0.0)
                                a2 = Float32(0.0)
                                a3 = Float32(0.0)
                                for k in cutlass.range_constexpr(NCW):
                                    if Int32(k) < num_key_groups:
                                        w = row_group + Int32(k) * num_row_groups
                                        base = w * o_words + (mma_d * 8) * 32 + lane
                                        a0 += (
                                            scales[k]
                                            * sComb[base + (row_slot * 2 + 0) * 32]
                                        )
                                        a1 += (
                                            scales[k]
                                            * sComb[base + (row_slot * 2 + 1) * 32]
                                        )
                                        a2 += (
                                            scales[k]
                                            * sComb[base + (row_slot * 2 + 4) * 32]
                                        )
                                        a3 += (
                                            scales[k]
                                            * sComb[base + (row_slot * 2 + 5) * 32]
                                        )
                                dim_low = vo_offset + mma_d * 16 + lane_pair_base
                                o0 = a0 * inv_d
                                o1 = a1 * inv_d
                                o2 = a2 * inv_d
                                o3 = a3 * inv_d
                                if positive_sink != Int32(0):
                                    o0, o1, o2, o3 = (
                                        Float32(0),
                                        Float32(0),
                                        Float32(0),
                                        Float32(0),
                                    )
                                if const_expr(self.split_kv):
                                    st_global_v2_f32(
                                        get_ptr_as_int64(
                                            mOPartBytes, part_base + Int64(dim_low * 4)
                                        ),
                                        o0,
                                        o1,
                                    )
                                    st_global_v2_f32(
                                        get_ptr_as_int64(
                                            mOPartBytes,
                                            part_base + Int64((dim_low + 8) * 4),
                                        ),
                                        o2,
                                        o3,
                                    )
                                else:
                                    mO[q_row, head, dim_low + 0] = o0.to(
                                        cutlass.BFloat16
                                    )
                                    mO[q_row, head, dim_low + 1] = o1.to(
                                        cutlass.BFloat16
                                    )
                                    mO[q_row, head, dim_low + 8] = o2.to(
                                        cutlass.BFloat16
                                    )
                                    mO[q_row, head, dim_low + 9] = o3.to(
                                        cutlass.BFloat16
                                    )
                        if const_expr(self.split_kv):
                            if (
                                lane_quad == Int32(0)
                                and key_group == Int32(0)
                                and vo_offset == Int32(0)
                            ):
                                lse = Float32(-Float32.inf)
                                if has_mass:
                                    lse = Float32(
                                        m_star * sm_scale_log2
                                        + cute.math.log2(d_star, fastmath=True)
                                    )
                                mLsePart[q_row, head, split_idx] = lse


class PagedDecodeMergeKernel:
    """Combine fp32 split partials into the BF16 attention output.

    One CTA owns ``heads_per_cta`` (token, head) rows with ``warps_per_row``
    warps each.  Every warp scans all split LSEs (lanes stride the splits) to
    get the row max and normalizer, then accumulates its share of the splits
    for four value columns per lane; warps combine through shared memory.
    """

    def __init__(
        self,
        *,
        num_q_heads: int = 16,
        max_q_per_req: int = 8,
        min_tiles_per_split: int = 4,
        stage_rows: int = 32,
        head_dim_vo: int = 128,
        window_left: int = -1,
        heads_per_cta: int = 4,
        warps_per_row: int = 4,
        has_sinks: bool = False,
        sink_layout: str = "head",
        msa_block_sparse: bool = False,
    ):
        if sink_layout not in ("head", "row"):
            raise ValueError(f"unsupported sink layout {sink_layout!r}")
        self.sink_per_row = sink_layout == "row"
        if head_dim_vo not in (64, 128, 256, 512):
            raise ValueError("merge kernel requires V64, V128, V256 or V512")
        if num_q_heads % heads_per_cta != 0:
            raise ValueError("heads_per_cta must divide the head count")
        self.num_q_heads = int(num_q_heads)
        self.max_q_per_req = int(max_q_per_req)
        self.min_tiles_per_split = int(min_tiles_per_split)
        self.stage_rows = int(stage_rows)
        self.head_dim_vo = int(head_dim_vo)
        self.window_left = int(window_left)
        self.heads_per_cta = int(heads_per_cta)
        self.warps_per_row = int(warps_per_row)
        # Split partials exclude the attention sink; it joins the normalizer here.
        self.has_sinks = bool(has_sinks)
        self.msa_block_sparse = bool(msa_block_sparse)

    def _get_shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "acc": cute.struct.MemRange[
                Float32, self.heads_per_cta * self.warps_per_row * self.head_dim_vo
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        mOPart: cute.Tensor,  # [T, Hq, S, Dvo] fp32
        mLsePart: cute.Tensor,  # [T, Hq, S] fp32
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,  # [T, Hq, Dvo] bf16
        mSinks: cute.Tensor,  # [Hq] fp32 sink logits (read only with has_sinks)
        stream: cuda.CUstream,
    ):
        self.kernel(mOPart, mLsePart, mSeqLens, mCuSeqlensQ, mO, mSinks).launch(
            grid=(
                mSeqLens.shape[0],
                self.max_q_per_req,
                self.num_q_heads // self.heads_per_cta,
            ),
            block=[32, self.heads_per_cta * self.warps_per_row, 1],
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mOPart: cute.Tensor,
        mLsePart: cute.Tensor,
        mSeqLens: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mO: cute.Tensor,
        mSinks: cute.Tensor,
    ):
        STAGE = self.stage_rows
        WPR = self.warps_per_row
        lane, warp_y, _ = cute.arch.thread_idx()
        request_idx, token_local, head_group = cute.arch.block_idx()
        head_local = warp_y // WPR
        warp_in_row = warp_y - head_local * WPR
        head = head_group * self.heads_per_cta + head_local
        q_start = mCuSeqlensQ[request_idx]
        qo_len = mCuSeqlensQ[request_idx + 1] - q_start
        seq_len = mSeqLens[request_idx]
        if token_local >= qo_len or seq_len <= Int32(0):
            _exit_thread()
        num_splits = mLsePart.shape[2]
        active = num_splits
        if const_expr(not self.msa_block_sparse):
            context_len = seq_len - qo_len
            first_key = Int32(0)
            if const_expr(self.window_left >= 0):
                first_key = cutlass.select_(
                    context_len - Int32(self.window_left) > Int32(0),
                    context_len - Int32(self.window_left),
                    Int32(0),
                )
            tile_begin = first_key // STAGE
            tile_end = (seq_len + (STAGE - 1)) // STAGE
            num_tiles = tile_end - tile_begin
            tiles_per_split = (num_tiles + num_splits - 1) // num_splits
            tiles_per_split = cutlass.select_(
                tiles_per_split < Int32(self.min_tiles_per_split),
                Int32(self.min_tiles_per_split),
                tiles_per_split,
            )
            active = (num_tiles + tiles_per_split - 1) // tiles_per_split
        q_row = q_start + token_local

        # Wait for PagedDecodeKernel to finish writing mOPart/mLsePart before reading.
        cute.arch.griddepcontrol_wait()

        # Row max and normalizer over all active splits (lanes stride splits).
        sink_log2 = Float32(-Float32.inf)
        positive_sink = Int32(0)
        if const_expr(self.has_sinks):
            if const_expr(self.sink_per_row):
                sink_log2 = Float32(mSinks[q_row, head] * LOG2_E)
            else:
                sink_log2 = Float32(mSinks[head] * LOG2_E)
            positive_sink = Int32(sink_log2 == Float32.inf)
            sink_log2 = cutlass.select_(
                positive_sink != Int32(0), -Float32.inf, sink_log2
            )

        fast_weights = active <= Int32(32)
        w_lane = Float32(0.0)
        m_row = Float32(-Float32.inf)
        s_row = Float32(0.0)
        if fast_weights:
            lse_lane = Float32(-Float32.inf)
            if lane < active:
                lse_lane = mLsePart[q_row, head, lane]
            m_row = lse_lane
            for offset in cutlass.range_constexpr(5):
                m_row = _max_nan_f32(
                    m_row, cute.arch.shuffle_sync_bfly(m_row, offset=1 << offset)
                )
            if const_expr(self.has_sinks):
                m_row = _max_nan_f32(m_row, sink_log2)
            if m_row != -Float32.inf and lane < active and lse_lane != -Float32.inf:
                w_lane = cute.math.exp2(lse_lane - m_row, fastmath=True)
            s_row = cute.arch.warp_reduction_sum(w_lane)
        else:
            m_local = Float32(-Float32.inf)
            sp = lane
            while sp < active:
                m_local = _max_nan_f32(m_local, mLsePart[q_row, head, sp])
                sp += Int32(32)
            m_row = m_local
            for offset in cutlass.range_constexpr(5):
                m_row = _max_nan_f32(
                    m_row, cute.arch.shuffle_sync_bfly(m_row, offset=1 << offset)
                )
            if const_expr(self.has_sinks):
                m_row = _max_nan_f32(m_row, sink_log2)
            s_local = Float32(0.0)
            if m_row != -Float32.inf:
                sp = lane
                while sp < active:
                    lse = mLsePart[q_row, head, sp]
                    if lse != -Float32.inf:
                        s_local += cute.math.exp2(lse - m_row, fastmath=True)
                    sp += Int32(32)
            s_row = cute.arch.warp_reduction_sum(s_local)
        if const_expr(self.has_sinks):
            if sink_log2 != -Float32.inf:
                s_row = s_row + cute.math.exp2(sink_log2 - m_row, fastmath=True)

        SharedStorage = self._get_shared_storage_cls()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sAcc = storage.acc.get_tensor(
            cute.make_layout(
                (self.heads_per_cta, WPR, self.head_dim_vo),
                stride=(WPR * self.head_dim_vo, self.head_dim_vo, 1),
            )
        )
        mOBytes = cute.flatten(cute.recast_tensor(mO, cutlass.Uint8))
        o_row_base = (
            Int64(q_row) * Int64(mO.stride[0]) + Int64(head) * Int64(mO.stride[1])
        ) * Int64(2)
        mOPartBytes = cute.flatten(cute.recast_tensor(mOPart, cutlass.Uint8))
        split_stride_bytes = Int64(mOPart.stride[2]) * Int64(4)
        for segment in cutlass.range_constexpr((self.head_dim_vo + 127) // 128):
            column_offset = Int32(segment * 128)
            row_base = (
                Int64(q_row) * Int64(mOPart.stride[0])
                + Int64(head) * Int64(mOPart.stride[1])
            ) * Int64(4) + Int64(lane * 16 + column_offset * 4)
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            if m_row != -Float32.inf:
                col_ok = (
                    True
                    if const_expr(self.head_dim_vo >= 128)
                    else (lane < Int32(self.head_dim_vo // 4))
                )
                if const_expr(self.msa_block_sparse):
                    # MSA idle splits write only LSE=-inf (leaving mOPart untouched),
                    # so guard each split load against LSE=-inf to avoid 0 * NaN.
                    if const_expr(self.head_dim_vo >= 128) or col_ok:
                        sp = warp_in_row
                        while sp < active:
                            lse = mLsePart[q_row, head, sp]
                            if lse != -Float32.inf:
                                w = cute.math.exp2(lse - m_row, fastmath=True)
                                o0, o1, o2, o3 = ld_global_v4_f32(
                                    get_ptr_as_int64(
                                        mOPartBytes,
                                        row_base + Int64(sp) * split_stride_bytes,
                                    )
                                )
                                acc0 += w * o0
                                acc1 += w * o1
                                acc2 += w * o2
                                acc3 += w * o3
                            sp += Int32(WPR)
                elif fast_weights:
                    # All split weights fit in the warp's register file; keep all 32
                    # lanes convergent at shuffle_sync and predicate only the loads.
                    sp = warp_in_row
                    while sp + Int32(3 * WPR) < active:
                        w0 = cute.arch.shuffle_sync(w_lane, sp)
                        w1 = cute.arch.shuffle_sync(w_lane, sp + Int32(WPR))
                        w2 = cute.arch.shuffle_sync(w_lane, sp + Int32(2 * WPR))
                        w3 = cute.arch.shuffle_sync(w_lane, sp + Int32(3 * WPR))
                        if const_expr(self.head_dim_vo >= 128) or col_ok:
                            x0, x1, x2, x3 = ld_global_v4_f32(
                                get_ptr_as_int64(
                                    mOPartBytes,
                                    row_base + Int64(sp) * split_stride_bytes,
                                )
                            )
                            y0, y1, y2, y3 = ld_global_v4_f32(
                                get_ptr_as_int64(
                                    mOPartBytes,
                                    row_base
                                    + Int64(sp + Int32(WPR)) * split_stride_bytes,
                                )
                            )
                            z0, z1, z2, z3 = ld_global_v4_f32(
                                get_ptr_as_int64(
                                    mOPartBytes,
                                    row_base
                                    + Int64(sp + Int32(2 * WPR)) * split_stride_bytes,
                                )
                            )
                            u0, u1, u2, u3 = ld_global_v4_f32(
                                get_ptr_as_int64(
                                    mOPartBytes,
                                    row_base
                                    + Int64(sp + Int32(3 * WPR)) * split_stride_bytes,
                                )
                            )
                            acc0 += w0 * x0 + w1 * y0 + w2 * z0 + w3 * u0
                            acc1 += w0 * x1 + w1 * y1 + w2 * z1 + w3 * u1
                            acc2 += w0 * x2 + w1 * y2 + w2 * z2 + w3 * u2
                            acc3 += w0 * x3 + w1 * y3 + w2 * z3 + w3 * u3
                        sp += Int32(4 * WPR)
                    while sp < active:
                        w = cute.arch.shuffle_sync(w_lane, sp)
                        if const_expr(self.head_dim_vo >= 128) or col_ok:
                            o0, o1, o2, o3 = ld_global_v4_f32(
                                get_ptr_as_int64(
                                    mOPartBytes,
                                    row_base + Int64(sp) * split_stride_bytes,
                                )
                            )
                            acc0 += w * o0
                            acc1 += w * o1
                            acc2 += w * o2
                            acc3 += w * o3
                        sp += Int32(WPR)
                elif const_expr(self.head_dim_vo >= 128) or col_ok:
                    sp = warp_in_row
                    while sp + Int32(3 * WPR) < active:
                        w0 = cute.math.exp2(
                            mLsePart[q_row, head, sp] - m_row, fastmath=True
                        )
                        w1 = cute.math.exp2(
                            mLsePart[q_row, head, sp + Int32(WPR)] - m_row,
                            fastmath=True,
                        )
                        w2 = cute.math.exp2(
                            mLsePart[q_row, head, sp + Int32(2 * WPR)] - m_row,
                            fastmath=True,
                        )
                        w3 = cute.math.exp2(
                            mLsePart[q_row, head, sp + Int32(3 * WPR)] - m_row,
                            fastmath=True,
                        )
                        x0, x1, x2, x3 = ld_global_v4_f32(
                            get_ptr_as_int64(
                                mOPartBytes, row_base + Int64(sp) * split_stride_bytes
                            )
                        )
                        y0, y1, y2, y3 = ld_global_v4_f32(
                            get_ptr_as_int64(
                                mOPartBytes,
                                row_base + Int64(sp + Int32(WPR)) * split_stride_bytes,
                            )
                        )
                        z0, z1, z2, z3 = ld_global_v4_f32(
                            get_ptr_as_int64(
                                mOPartBytes,
                                row_base
                                + Int64(sp + Int32(2 * WPR)) * split_stride_bytes,
                            )
                        )
                        u0, u1, u2, u3 = ld_global_v4_f32(
                            get_ptr_as_int64(
                                mOPartBytes,
                                row_base
                                + Int64(sp + Int32(3 * WPR)) * split_stride_bytes,
                            )
                        )
                        acc0 += w0 * x0 + w1 * y0 + w2 * z0 + w3 * u0
                        acc1 += w0 * x1 + w1 * y1 + w2 * z1 + w3 * u1
                        acc2 += w0 * x2 + w1 * y2 + w2 * z2 + w3 * u2
                        acc3 += w0 * x3 + w1 * y3 + w2 * z3 + w3 * u3
                        sp += Int32(4 * WPR)
                    while sp < active:
                        w = cute.math.exp2(
                            mLsePart[q_row, head, sp] - m_row, fastmath=True
                        )
                        o0, o1, o2, o3 = ld_global_v4_f32(
                            get_ptr_as_int64(
                                mOPartBytes, row_base + Int64(sp) * split_stride_bytes
                            )
                        )
                        acc0 += w * o0
                        acc1 += w * o1
                        acc2 += w * o2
                        acc3 += w * o3
                        sp += Int32(WPR)

            if lane < Int32(self.head_dim_vo // 4):
                sAcc[head_local, warp_in_row, column_offset + lane * 4 + 0] = acc0
                sAcc[head_local, warp_in_row, column_offset + lane * 4 + 1] = acc1
                sAcc[head_local, warp_in_row, column_offset + lane * 4 + 2] = acc2
                sAcc[head_local, warp_in_row, column_offset + lane * 4 + 3] = acc3
            cute.arch.sync_threads()
            if warp_in_row == Int32(0) and lane < Int32(self.head_dim_vo // 4):
                inv = Float32(0.0)
                if s_row > Float32(0.0):
                    inv = Float32(1.0) / s_row
                if positive_sink != Int32(0):
                    inv = Float32(0.0)
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                for wr in cutlass.range_constexpr(WPR):
                    t0 += sAcc[head_local, wr, column_offset + lane * 4 + 0]
                    t1 += sAcc[head_local, wr, column_offset + lane * 4 + 1]
                    t2 += sAcc[head_local, wr, column_offset + lane * 4 + 2]
                    t3 += sAcc[head_local, wr, column_offset + lane * 4 + 3]
                p0 = pack_f32x2_to_bfloat2(t0 * inv, t1 * inv)
                p1 = pack_f32x2_to_bfloat2(t2 * inv, t3 * inv)
                st_global_v2_u32(
                    get_ptr_as_int64(
                        mOBytes, o_row_base + Int64((column_offset + lane * 4) * 2)
                    ),
                    p0,
                    p1,
                )


def default_max_splits(
    num_seqs: int,
    num_kv_heads: int,
    num_sms: int = 188,
    cap: int = 64,
    *,
    head_splits: int = 1,
) -> int:
    """Split budget that fills the GPU in one wave for this batch size.

    A decode CTA's stage ring and registers leave room for one CTA per SM, so
    rounding the split count up (``ceil(188 / 32) = 6`` gives 192 CTAs) sends
    the last few CTAs to a second wave and doubles a long-context call.
    """
    ctas = max(num_seqs * num_kv_heads * head_splits, 1)
    return int(max(1, min(cap, num_sms // ctas)))
