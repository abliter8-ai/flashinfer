"""Developmental P8 M1 FC2: route x N256 ownership, ordered K128 sums.

Adapted from the pinned B12X P8 w4a8_phase2.py
sha256 be317f7f76153ff5f60d2d1cb76f15dae14e6252a109b2d448e7dd8852f66194.
Only compressed stream/scales and quantized activations are stored globally.
This source has not passed device closure; it is opt-in through p8_small_m.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics.atomics import (
    ld_shared_u32,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    cp_async_u32_shared_global,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e4m3
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_trellis_lane_geom
from b12x.moe._shared.kernels.trellis_ring import (
    TRELLIS_RATE_P25,
    TrellisRateDescriptor,
)
from b12x.moe._shared.kernels.trellis_ring import trellis128_pair_lane_geom
from b12x.moe._shared.p8.kernels.npk_decode import (
    w4a8_stage_trellis_b_tile_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate,
    w4a8_trellis_lane_geom_fast_fixed_rate,
    w4a8_trellis_lane_geom_fixed_rate,
    w4a8_trellis_pair_words_fixed_rate,
    w4a8_trellis_prefetch_pair_u32,
    w4a8_trellis_task_lane_geom,
    w4a8_trellis_task_pair_words,
    w4a8_trellis_task_tile_u32,
    w4a8_trellis_pair_words_rate_dispatch,
)

from b12x.moe._shared.p8.kernels.w4a8_phase2 import (
    P8W4A8MaterializedPhase2Kernel,
)


@dsl_user_op
def _p8_st_global_v4_f32(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_pack_f32x2_to_half2(x0, x1, *, loc=None, ip=None):
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(x0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(x1).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_ld_shared_f16_to_f32(addr, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "{.reg .b16 tmp; ld.shared.b16 tmp, [$1]; cvt.f32.f16 $0, tmp;}",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class P8SmallMPhase2Kernel(P8W4A8MaterializedPhase2Kernel):
    """M16 arithmetic inherited from P8, with one real row per route."""

    p8_tile_major = False
    tile_m = 16
    p8_intermediate = 512
    p8_hidden = 4096
    p8_experts = 288
    trellis_alphabet = "e4m3"
    source_tile_m = 16
    mma_m_blocks = 1
    owned_row_groups = 4
    prefill_grouped = False
    p8_pipeline_stages = 2
    a_payload_bytes = 16 * 128
    a_scale_bytes = 16 * 4
    a_stage_bytes = a_payload_bytes + a_scale_bytes
    a_storage_bytes = 2 * a_stage_bytes
    b_storage_offset = ((a_storage_bytes + 1023) // 1024) * 1024
    b_stage_bytes = 128 * 128 // 2
    b_storage_bytes = 2 * b_stage_bytes
    sfb_storage_offset = b_storage_offset + b_storage_bytes
    sfb_stage_bytes = 16 * 8 * 4
    shared_bytes = sfb_storage_offset + 2 * sfb_stage_bytes
    shared_words = (shared_bytes + 3) // 4

    def __init__(
        self,
        *,
        scale_sandwich: bool = False,
        full_coupled: bool = False,
        trellis_bits: int | TrellisRateDescriptor = 4,
        per_expert_rates: bool = False,
    ):
        # The only codec toggle in this P8-only arm is the stored trellis rate.
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = TrellisRateDescriptor.scalar(trellis_bits)
        if rate != TRELLIS_RATE_P25 and not (
            rate.operands_per_symbol == 1 and rate.symbol_bits in (2, 3, 4, 5)
        ):
            raise ValueError(
                "P8 small-M FC2 supports K2, K3, K4, K5 or p25 pair streams"
            )
        if (
            bool(per_expert_rates)
            and rate.operands_per_symbol == 1
            and rate.symbol_bits == 5
        ):
            raise ValueError(
                "P8 small-M FC2 per-expert rates support only K2, p25, K3, and K4 "
                "(rate codes 0..3); K5 requires a uniform-rate stream"
            )
        self.source_halves = 1
        self.deterministic_output = True
        self.w4a8_trellis = True
        self.trellis_rate = rate
        self.trellis_symbol_bits = rate.symbol_bits
        self.trellis_operands_per_symbol = rate.operands_per_symbol
        self.trellis_tile_u32 = rate.tile_u32
        self.trellis_bits = rate.symbol_bits
        self.per_expert_rates = bool(per_expert_rates)
        self.trellis_direct_lut = False
        self.trellis_codebook = "procedural_npk"
        self.trellis_scaled = True
        self.scale_sandwich = bool(scale_sandwich)
        self.full_coupled = bool(full_coupled)
        self.trellis_identity_boundary = not self.full_coupled
        if self.full_coupled and not self.scale_sandwich:
            raise ValueError("full-coupled P8 FC2 requires scale sandwich")
        # One staged K128xN128 trellis B tile holds 8 k16 x 8 n16 windows of
        # 8*bits u32 words = 2048*bits bytes; the inherited class constants
        # equal 128*128//2 only for K4.  Rescale B and everything after it.
        self.b_stage_bytes = 256 * self.trellis_tile_u32
        self.b_storage_bytes = 2 * self.b_stage_bytes
        self.sfb_storage_offset = self.b_storage_offset + self.b_storage_bytes
        self.shared_bytes = self.sfb_storage_offset + 2 * self.sfb_stage_bytes
        self.shared_words = (self.shared_bytes + 3) // 4
        self.trellis_lut_offset = self.shared_bytes

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """Extend the 16-argument parent launch ABI with scale_component."""

        self.kernel(
            intermediate_u32,
            down_rp,
            down_sfb_rp,
            scatter_output,
            token_map,
            token_weights,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            down_alpha,
            global_scale,
            trellis_lut,
            scale_component,
            intermediate_tiles,
            packed_output_tiles,
        ).launch(
            grid=(1, 1, max_active_clusters * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
            stream=stream,
        )

    @cute.jit
    def _scale_down_after_h128(
        self,
        value: cutlass.Float32,
        scale_component: cute.Tensor,
        output_col: Int32,
    ) -> cutlass.Float32:
        """Apply shared down svh after output H128 and before route sum."""

        down_svh_base = Int32(
            self.p8_hidden + self.p8_experts * 3 * self.p8_intermediate
        )
        return value * scale_component[down_svh_base + output_col].to(cutlass.Float32)

    @cute.jit
    def _stage_slice_grouped_fc2_fixed_rate(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        physical_row_base: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        stage: Int32,
        intermediate_slice: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        task_expert_base: Int64,
        rate_tile_u32: cutlass.Constexpr[int],
    ):
        rate_b_bytes = 256 * int(rate_tile_u32)
        sfb_off = self.a_stage_bytes + rate_b_bytes
        rate_stage_bytes = sfb_off + self.sfb_stage_bytes
        stage_base = smem_base + stage * Int32(rate_stage_bytes)
        a_base = stage_base
        sfa_base = stage_base + Int32(self.a_payload_bytes)
        b_base = stage_base + Int32(self.a_stage_bytes)
        sfb_base = stage_base + Int32(sfb_off)
        words_per_row = intermediate_tiles * Int32(32)
        for i in cutlass.range_constexpr(
            (self.tile_m * 8 + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(self.tile_m * 8):
                row = idx >> Int32(3)
                if cutlass.const_expr(self.mma_m_blocks != 2) or row < valid_rows:
                    vec = idx & Int32(7)
                    physical_vec = vec ^ (row & Int32(7))
                    src_word = (
                        (physical_row_base + row) * words_per_row
                        + intermediate_slice * Int32(32)
                        + (vec << Int32(2))
                    )
                    cp_async4_shared_global(
                        a_base + row * Int32(self.tile_k) + (physical_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                    )
        if tid < (
            Int32(self.tile_m)
            if cutlass.const_expr(self.mma_m_blocks != 2)
            else valid_rows
        ):
            sf_src = (
                rows_capacity * words_per_row
                + intermediate_slice * rows_capacity
                + physical_row_base
                + tid
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_src),
            )
        tr_k16_stride = packed_output_tiles * Int32(16 * int(rate_tile_u32))
        tr_base = (
            Int64(task_expert_base)
            + Int64(intermediate_slice * Int32(8)) * Int64(tr_k16_stride)
            + Int64(output_tile) * Int64(8 * int(rate_tile_u32))
        )
        w4a8_stage_trellis_b_tile_fixed_rate(
            down_rp,
            b_base,
            tr_base,
            tr_k16_stride,
            rate_tile_u32,
            tid,
            self.threads_per_cta,
            8,
        )
        if cutlass.const_expr(self.trellis_scaled):
            packed_tile = output_tile >> Int32(1)
            packed_half = output_tile & Int32(1)
            b_tile = (
                expert_idx * packed_output_tiles + packed_tile
            ) * intermediate_tiles + intermediate_slice
            sfb_word_base = Int64(b_tile) * Int64(256)
            if tid < Int32(32):
                src_word = sfb_word_base + Int64(
                    packed_half * Int32(128) + tid * Int32(4)
                )
                cp_async4_shared_global_l2hint(
                    sfb_base + (tid << Int32(4)),
                    get_ptr_as_int64(down_sfb_rp, src_word),
                    create_l2_evict_first_policy(),
                )

    @cute.jit
    def _run_k_loop_grouped_fc2_fixed_rate(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        facc,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        lane: Int32,
        q: Int32,
        c: Int32,
        physical_row_base: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        task_expert_base: Int64,
        rate_code_const: cutlass.Constexpr[int],
        rate_tile_u32: cutlass.Constexpr[int],
    ):
        tr_ia, tr_ib, tr_s2, tr_s2_b, tr_from_hi = (
            w4a8_trellis_lane_geom_fast_fixed_rate(lane, rate_code_const)
        )
        rate_b_bytes = 256 * int(rate_tile_u32)
        sfb_off = self.a_stage_bytes + rate_b_bytes
        rate_stage_bytes = sfb_off + self.sfb_stage_bytes
        eff_stages = (
            3
            if (
                self.p8_pipeline_stages >= 3
                and 3 * rate_stage_bytes <= self.shared_bytes
            )
            else 2
        )
        self._stage_slice_grouped_fc2_fixed_rate(
            intermediate_u32,
            down_rp,
            down_sfb_rp,
            smem_base,
            tid,
            physical_row_base,
            expert_idx,
            output_tile,
            valid_rows,
            Int32(0),
            Int32(0),
            rows_capacity,
            intermediate_tiles,
            packed_output_tiles,
            task_expert_base,
            rate_tile_u32,
        )
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(eff_stages == 3):
            if intermediate_tiles > Int32(1):
                self._stage_slice_grouped_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    tid,
                    physical_row_base,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    Int32(1),
                    Int32(1),
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    task_expert_base,
                    rate_tile_u32,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
        intermediate_slice = Int32(0)
        stage = Int32(0)
        own_off = (c >> Int32(1)) * Int32(8 * int(rate_tile_u32))
        send_off = Int32(8 * int(rate_tile_u32)) - own_off
        while intermediate_slice < intermediate_tiles:
            stage_base = smem_base + stage * Int32(rate_stage_bytes)
            a_base = stage_base
            sfa_base = stage_base + Int32(self.a_payload_bytes)
            b_base = stage_base + Int32(self.a_stage_bytes)
            sfb_base = stage_base + Int32(sfb_off)
            next_slice = intermediate_slice + Int32(eff_stages - 1)
            if next_slice < intermediate_tiles:
                if cutlass.const_expr(eff_stages == 3):
                    wr_stage = stage + Int32(2)
                    if wr_stage >= Int32(3):
                        wr_stage -= Int32(3)
                else:
                    wr_stage = stage ^ Int32(1)
                self._stage_slice_grouped_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    tid,
                    physical_row_base,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    wr_stage,
                    next_slice,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    task_expert_base,
                    rate_tile_u32,
                )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(eff_stages != 3):
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
            asc = cute.make_rmem_tensor((self.mma_m_blocks,), Uint32)
            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                if cutlass.const_expr(
                    blk == 0 or self.mma_m_blocks != 2
                ) or valid_rows > Int32(blk * 16):
                    sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                    asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))
            for kb in cutlass.range_constexpr(4):
                u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ q
                a_frag = cute.make_rmem_tensor((self.mma_m_blocks, 4), Uint32)
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    if cutlass.const_expr(
                        blk == 0 or self.mma_m_blocks != 2
                    ) or valid_rows > Int32(blk * 16):
                        a_lo = (
                            a_base
                            + Int32(blk * 16 * self.tile_k)
                            + (q << Int32(7))
                            + (u_phys << Int32(4))
                            + ((c & Int32(1)) << Int32(3))
                        )
                        a0, a2 = ld_shared_v2_u32(a_lo)
                        a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * self.tile_k))
                        a_frag[blk, 0] = a0
                        a_frag[blk, 1] = a1
                        a_frag[blk, 2] = a2
                        a_frag[blk, 3] = a3
                tr_n16_0 = warp_idx * Int32(2)
                tr_n16_1 = tr_n16_0 + Int32(1)
                tr_base_0 = (Int32(kb * 16) + tr_n16_0) * Int32(int(rate_tile_u32))
                tr_base_1 = (Int32(kb * 16) + tr_n16_1) * Int32(int(rate_tile_u32))
                da0_0, db0_0, da1_0, db1_0 = w4a8_trellis_prefetch_pair_u32(
                    b_base,
                    tr_base_0 + own_off,
                    tr_base_0 + send_off,
                    tr_ia,
                    tr_ib,
                )
                da0_1, db0_1, da1_1, db1_1 = w4a8_trellis_prefetch_pair_u32(
                    b_base,
                    tr_base_1 + own_off,
                    tr_base_1 + send_off,
                    tr_ia,
                    tr_ib,
                )
                n8_00 = warp_idx * Int32(4)
                sfb0_0 = Uint32(0x7F7F7F7F)
                sfb1_0 = Uint32(0x7F7F7F7F)
                sfb0_1 = Uint32(0x7F7F7F7F)
                sfb1_1 = Uint32(0x7F7F7F7F)
                if cutlass.const_expr(self.trellis_scaled):
                    sfb0_0 = ld_shared_u32(
                        sfb_base + ((n8_00 * Int32(8) + q) << Int32(2))
                    )
                    sfb1_0 = ld_shared_u32(
                        sfb_base + (((n8_00 + Int32(1)) * Int32(8) + q) << Int32(2))
                    )
                    sfb0_1 = ld_shared_u32(
                        sfb_base + (((n8_00 + Int32(2)) * Int32(8) + q) << Int32(2))
                    )
                    sfb1_1 = ld_shared_u32(
                        sfb_base + (((n8_00 + Int32(3)) * Int32(8) + q) << Int32(2))
                    )
                d_lo0, d_lo1, d_hi0, d_hi1 = w4a8_trellis_decode_prefetched_fixed_rate(
                    da0_0,
                    db0_0,
                    da1_0,
                    db1_0,
                    lane,
                    tr_s2,
                    tr_s2_b,
                    tr_from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    if cutlass.const_expr(
                        blk == 0 or self.mma_m_blocks != 2
                    ) or valid_rows > Int32(blk * 16):
                        f0 = facc[blk][0]
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            f0[0],
                            f0[1],
                            f0[2],
                            f0[3],
                            a_frag[blk, 0],
                            a_frag[blk, 1],
                            a_frag[blk, 2],
                            a_frag[blk, 3],
                            d_lo0,
                            d_lo1,
                            asc[blk],
                            sfb0_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        f0[0] = d0
                        f0[1] = d1
                        f0[2] = d2
                        f0[3] = d3
                        f1 = facc[blk][1]
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            f1[0],
                            f1[1],
                            f1[2],
                            f1[3],
                            a_frag[blk, 0],
                            a_frag[blk, 1],
                            a_frag[blk, 2],
                            a_frag[blk, 3],
                            d_hi0,
                            d_hi1,
                            asc[blk],
                            sfb1_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        f1[0] = d0
                        f1[1] = d1
                        f1[2] = d2
                        f1[3] = d3
                d_lo0_1, d_lo1_1, d_hi0_1, d_hi1_1 = (
                    w4a8_trellis_decode_prefetched_fixed_rate(
                        da0_1,
                        db0_1,
                        da1_1,
                        db1_1,
                        lane,
                        tr_s2,
                        tr_s2_b,
                        tr_from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                )
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    if cutlass.const_expr(
                        blk == 0 or self.mma_m_blocks != 2
                    ) or valid_rows > Int32(blk * 16):
                        f2 = facc[blk][2]
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            f2[0],
                            f2[1],
                            f2[2],
                            f2[3],
                            a_frag[blk, 0],
                            a_frag[blk, 1],
                            a_frag[blk, 2],
                            a_frag[blk, 3],
                            d_lo0_1,
                            d_lo1_1,
                            asc[blk],
                            sfb0_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        f2[0] = d0
                        f2[1] = d1
                        f2[2] = d2
                        f2[3] = d3
                        f3 = facc[blk][3]
                        d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            f3[0],
                            f3[1],
                            f3[2],
                            f3[3],
                            a_frag[blk, 0],
                            a_frag[blk, 1],
                            a_frag[blk, 2],
                            a_frag[blk, 3],
                            d_hi0_1,
                            d_hi1_1,
                            asc[blk],
                            sfb1_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        f3[0] = d0
                        f3[1] = d1
                        f3[2] = d2
                        f3[3] = d3
            if cutlass.const_expr(eff_stages == 3):
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                stage += Int32(1)
                if stage == Int32(3):
                    stage = Int32(0)
            else:
                stage ^= Int32(1)
            cute.arch.sync_threads()
            intermediate_slice += Int32(1)

    @cute.jit
    def _run_task(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        scale_component: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
        expert_rate: cute.Tensor | None = None,
        expert_base: cute.Tensor | None = None,
    ):
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        # Same physical row origin as the inherited _stage_slice loader.
        # Define before staged branches; grouped FC2 scatters via token_map.
        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        # Each warp owns M16xN32: one M16 block and four N8 fragments.
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(self.mma_m_blocks)
        )
        for blk in cutlass.range_constexpr(self.mma_m_blocks):
            for nt in cutlass.range_constexpr(4):
                facc[blk][nt].fill(0.0)

        if cutlass.const_expr(
            getattr(self, "per_expert_rates", False)
            and self.trellis_operands_per_symbol == 1
            and self.trellis_symbol_bits == 5
        ):
            raise ValueError(
                "P8 small-M FC2 per-expert rates support only K2, p25, K3, and K4 "
                "(rate codes 0..3); K5 requires a uniform-rate stream"
            )

        if cutlass.const_expr(
            self.w4a8_trellis
            and getattr(self, "per_expert_rates", False)
            and self.scale_sandwich
            and not getattr(self, "p8_down_remainder", False)
        ):
            rate_code = expert_rate[expert_idx].to(Int32)
            task_expert_base = expert_base[expert_idx].to(Int64)
            if rate_code == Int32(0):
                self._run_k_loop_grouped_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    facc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    physical_row_base,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    task_expert_base,
                    0,
                    16,
                )
            elif rate_code == Int32(1):
                self._run_k_loop_grouped_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    facc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    physical_row_base,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    task_expert_base,
                    1,
                    20,
                )
            elif rate_code == Int32(2):
                self._run_k_loop_grouped_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    facc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    physical_row_base,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    task_expert_base,
                    2,
                    24,
                )
            else:
                self._run_k_loop_grouped_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    facc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    physical_row_base,
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    task_expert_base,
                    3,
                    32,
                )
        else:
            if cutlass.const_expr(self.w4a8_trellis):
                if cutlass.const_expr(getattr(self, "per_expert_rates", False)):
                    rate_code = expert_rate[expert_idx].to(Int32)
                    task_tile_u32 = w4a8_trellis_task_tile_u32(rate_code)
                    staged_tile_u32 = task_tile_u32
                    tr_ia, tr_ib, tr_s2 = w4a8_trellis_task_lane_geom(lane, rate_code)
                elif cutlass.const_expr(self.trellis_operands_per_symbol == 2):
                    staged_tile_u32 = Int32(self.trellis_tile_u32)
                    tr_ia, tr_ib, tr_s2 = trellis128_pair_lane_geom(lane, 0, 4)
                else:
                    staged_tile_u32 = Int32(self.trellis_tile_u32)
                    tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(
                        lane, self.trellis_bits
                    )
                trellis_lut_addr = Int64(smem_base + Int32(self.trellis_lut_offset))
                if cutlass.const_expr(self.trellis_direct_lut):
                    trellis_lut_addr = trellis_lut.iterator.toint()

            self._stage_slice(
                intermediate_u32,
                down_rp,
                down_sfb_rp,
                smem_base,
                tid,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                Int32(0),
                rows_capacity,
                intermediate_tiles,
                packed_output_tiles,
                valid_rows,
                expert_rate,
                expert_base,
            )
            cute.arch.cp_async_commit_group()

            intermediate_slice = Int32(0)
            while intermediate_slice < intermediate_tiles:
                # The serving M1 monolithic path restarts its FC2 accumulator for
                # every K128 slice and rounds the ordered running output to BF16.
                if cutlass.const_expr(not self.scale_sandwich):
                    for nt in cutlass.range_constexpr(4):
                        facc[0][nt].fill(0.0)
                stage = intermediate_slice & Int32(1)
                a_base = smem_base + stage * Int32(self.a_stage_bytes)
                sfa_base = a_base + Int32(self.a_payload_bytes)
                b_base = (
                    smem_base
                    + Int32(self.b_storage_offset)
                    + stage * Int32(self.b_stage_bytes)
                )
                sfb_base = (
                    smem_base
                    + Int32(self.sfb_storage_offset)
                    + stage * Int32(self.sfb_stage_bytes)
                )

                next_slice = intermediate_slice + Int32(1)
                if next_slice < intermediate_tiles:
                    self._stage_slice(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        next_slice,
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                        valid_rows,
                        expert_rate,
                        expert_base,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()

                asc = cute.make_rmem_tensor((self.mma_m_blocks,), Uint32)
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                    asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2)))
                if cutlass.const_expr(getattr(self, "p8_down_remainder", False)):
                    dx2_a_base = (
                        smem_base
                        + Int32(self.dx2_a_offset)
                        + stage * Int32(self.a_stage_bytes)
                    )
                    dx2_sfa_base = dx2_a_base + Int32(self.a_payload_bytes)
                    dx2_asc = cute.make_rmem_tensor((self.mma_m_blocks,), Uint32)
                    for blk in cutlass.range_constexpr(self.mma_m_blocks):
                        sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                        dx2_asc[blk] = ld_shared_u32(
                            dx2_sfa_base + (sf_row << Int32(2))
                        )

                for kb in cutlass.range_constexpr(4):
                    u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ q
                    a_frag = cute.make_rmem_tensor((self.mma_m_blocks, 4), Uint32)
                    for blk in cutlass.range_constexpr(self.mma_m_blocks):
                        a_lo = (
                            a_base
                            + Int32(blk * 16 * self.tile_k)
                            + (q << Int32(7))
                            + (u_phys << Int32(4))
                            + ((c & Int32(1)) << Int32(3))
                        )
                        a0, a2 = ld_shared_v2_u32(a_lo)
                        a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * self.tile_k))
                        a_frag[blk, 0] = a0
                        a_frag[blk, 1] = a1
                        a_frag[blk, 2] = a2
                        a_frag[blk, 3] = a3
                    if cutlass.const_expr(getattr(self, "p8_down_remainder", False)):
                        dx2_frag = cute.make_rmem_tensor((self.mma_m_blocks, 4), Uint32)
                        for blk in cutlass.range_constexpr(self.mma_m_blocks):
                            dx2_a_lo = (
                                dx2_a_base
                                + Int32(blk * 16 * self.tile_k)
                                + (q << Int32(7))
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                            dx2_z0, dx2_z2 = ld_shared_v2_u32(dx2_a_lo)
                            dx2_z1, dx2_z3 = ld_shared_v2_u32(
                                dx2_a_lo + Int32(8 * self.tile_k)
                            )
                            dx2_frag[blk, 0] = dx2_z0
                            dx2_frag[blk, 1] = dx2_z1
                            dx2_frag[blk, 2] = dx2_z2
                            dx2_frag[blk, 3] = dx2_z3

                    b0_arr = cute.make_rmem_tensor((4,), Uint32)
                    b1_arr = cute.make_rmem_tensor((4,), Uint32)
                    if cutlass.const_expr(self.w4a8_trellis):
                        for th in cutlass.range_constexpr(2):
                            tr_n16 = warp_idx * Int32(2) + Int32(th)
                            if cutlass.const_expr(
                                getattr(self, "per_expert_rates", False)
                            ):
                                row_stride_u32 = Int32(8 * self.trellis_tile_u32)
                                tr_b0 = (
                                    Int32(kb * 2) * row_stride_u32
                                    + tr_n16 * task_tile_u32
                                )
                                base1 = tr_b0 + row_stride_u32
                                d_lo0, d_lo1, d_hi0, d_hi1 = (
                                    w4a8_trellis_task_pair_words(
                                        b_base,
                                        lane,
                                        tr_b0,
                                        base1,
                                        tr_ia,
                                        tr_ib,
                                        tr_s2,
                                        rate_code,
                                        alphabet=self.trellis_alphabet,
                                    )
                                )
                            else:
                                tr_b0 = (Int32(kb * 16) + tr_n16) * staged_tile_u32
                                d_lo0, d_lo1, d_hi0, d_hi1 = (
                                    w4a8_trellis_pair_words_rate_dispatch(
                                        b_base,
                                        lane,
                                        tr_b0,
                                        tr_b0 + Int32(8 * self.trellis_tile_u32),
                                        tr_ia,
                                        tr_ib,
                                        tr_s2,
                                        self.trellis_symbol_bits,
                                        self.trellis_operands_per_symbol,
                                        alphabet=self.trellis_alphabet,
                                    )
                                )
                            b0_arr[th * 2] = d_lo0
                            b1_arr[th * 2] = d_lo1
                            b0_arr[th * 2 + 1] = d_hi0
                            b1_arr[th * 2 + 1] = d_hi1
                        for nt in cutlass.range_constexpr(4):
                            n8 = warp_idx * Int32(4) + Int32(nt)
                            b0 = b0_arr[nt]
                            b1 = b1_arr[nt]
                            sfb_word = Uint32(0x7F7F7F7F)
                            if cutlass.const_expr(self.trellis_scaled):
                                sfb_word = ld_shared_u32(
                                    sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                                )
                            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                                fragment = facc[blk][nt]
                                d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    fragment[0],
                                    fragment[1],
                                    fragment[2],
                                    fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    b0,
                                    b1,
                                    asc[blk],
                                    sfb_word,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                if cutlass.const_expr(
                                    getattr(self, "p8_down_remainder", False)
                                ):
                                    d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                        d0,
                                        d1,
                                        d2,
                                        d3,
                                        dx2_frag[blk, 0],
                                        dx2_frag[blk, 1],
                                        dx2_frag[blk, 2],
                                        dx2_frag[blk, 3],
                                        b0,
                                        b1,
                                        dx2_asc[blk],
                                        sfb_word,
                                        bid_a=kb,
                                        bid_b=kb,
                                    )
                                fragment[0] = d0
                                fragment[1] = d1
                                fragment[2] = d2
                                fragment[3] = d3

                if cutlass.const_expr(not self.scale_sandwich):
                    # Preserve the identity serving boundary exactly:
                    # BF16(down_scale * slice_dot), route weight, ordered BF16 sum.
                    down_scale = down_alpha[expert_idx].to(
                        cutlass.Float32
                    ) * global_scale[expert_idx].to(cutlass.Float32)
                    weight = token_weights[source_m_tile * Int32(16)].to(
                        cutlass.Float32
                    )
                    col_base = (
                        output_tile * Int32(128) + warp_idx * Int32(32) + c * Int32(2)
                    )
                    if q == Int32(0):
                        for nt in cutlass.range_constexpr(4):
                            col = col_base + Int32(nt * 8)
                            for element in cutlass.range_constexpr(2):
                                partial = cutlass.Float32(
                                    cutlass.BFloat16(down_scale * facc[0][nt][element])
                                )
                                previous = cutlass.Float32(0.0)
                                if intermediate_slice > Int32(0):
                                    previous = cutlass.Float32(
                                        scatter_output[
                                            source_m_tile, col + Int32(element)
                                        ]
                                    )
                                weighted = weight * partial
                                scatter_output[source_m_tile, col + Int32(element)] = (
                                    cutlass.BFloat16(previous + weighted)
                                )
                cute.arch.sync_threads()
                intermediate_slice += Int32(1)

        if cutlass.const_expr(self.scale_sandwich):
            # The complete K=512 result remains FP32 until one N128 CTA owns
            # its exact output block.  Store the physical projection as FP16,
            # run H128, then apply shared down_svh before route weighting.
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            down_scale = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
                expert_idx
            ].to(cutlass.Float32)
            physical_base = smem_base
            col_in_tile = warp_idx * Int32(32) + c * Int32(2)
            for nt in cutlass.range_constexpr(4):
                col = col_in_tile + Int32(nt * 8)
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    fragment = facc[blk][nt]
                    row_lo = Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    if cutlass.const_expr(getattr(self, "p8_dx2_rowpack", False)):
                        # D-x2-RP: row q+8 carries lo*B for the route in row q.
                        fragment[0] = fragment[0] + fragment[2]
                        fragment[1] = fragment[1] + fragment[3]
                    if row_lo < valid_rows:
                        st_shared_u32(
                            physical_base
                            + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                            _p8_pack_f32x2_to_half2(
                                down_scale * fragment[0],
                                down_scale * fragment[1],
                            ),
                        )
                    if row_hi < valid_rows:
                        st_shared_u32(
                            physical_base
                            + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                            _p8_pack_f32x2_to_half2(
                                down_scale * fragment[2],
                                down_scale * fragment[3],
                            ),
                        )
            cute.arch.sync_threads()
            for row_group in cutlass.range_constexpr(self.owned_row_groups):
                hrow = warp_idx + Int32(row_group * self.num_warps)
                if hrow < valid_rows:
                    hcol = lane * Int32(4)
                    addr = physical_base + (hrow * Int32(self.tile_n) + hcol) * Int32(2)
                    h0 = _p8_ld_shared_f16_to_f32(addr)
                    h1 = _p8_ld_shared_f16_to_f32(addr + Int32(2))
                    h2 = _p8_ld_shared_f16_to_f32(addr + Int32(4))
                    h3 = _p8_ld_shared_f16_to_f32(addr + Int32(6))
                    h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, lane)
                    output_col = output_tile * Int32(128) + hcol
                    h0 = self._scale_down_after_h128(h0, scale_component, output_col)
                    h1 = self._scale_down_after_h128(
                        h1, scale_component, output_col + Int32(1)
                    )
                    h2 = self._scale_down_after_h128(
                        h2, scale_component, output_col + Int32(2)
                    )
                    h3 = self._scale_down_after_h128(
                        h3, scale_component, output_col + Int32(3)
                    )
                    output_row = source_m_tile
                    if cutlass.const_expr(self.prefill_grouped):
                        physical_row = physical_row_base + hrow
                        output_row = token_map[physical_row].to(Int32)
                    if cutlass.const_expr(self.full_coupled):
                        # Keep route values unweighted and FP32: route
                        # weighting, top-k sum and final H512 belong to the
                        # replacement reducer. Grouped prefill scatters by the
                        # deterministic pair index in token_map.
                        _p8_st_global_v4_f32(
                            get_ptr_as_int64(
                                scatter_output,
                                output_row * Int32(scatter_output.shape[1])
                                + output_col,
                            ),
                            h0,
                            h1,
                            h2,
                            h3,
                        )
                    else:
                        weight = token_weights[source_m_tile * Int32(16)].to(
                            cutlass.Float32
                        )
                        scatter_output[output_row, output_col] = cutlass.BFloat16(
                            weight * h0
                        )
                        scatter_output[output_row, output_col + Int32(1)] = (
                            cutlass.BFloat16(weight * h1)
                        )
                        scatter_output[output_row, output_col + Int32(2)] = (
                            cutlass.BFloat16(weight * h2)
                        )
                        scatter_output[output_row, output_col + Int32(3)] = (
                            cutlass.BFloat16(weight * h3)
                        )
            cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
    ):
        # task_expert is the original topk_ids, not grouped metadata.
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        rows_capacity = Int32(token_map.shape[0])
        routes = Int32(scatter_output.shape[0])
        experts = Int32(down_alpha.shape[0])
        task_slot = Int32(bidz)
        while task_slot < routes * packed_output_tiles:
            if cutlass.const_expr(self.p8_tile_major):
                route = task_slot % routes
                output_pair = task_slot // routes
            else:
                route = task_slot // packed_output_tiles
                output_pair = task_slot % packed_output_tiles
            expert = task_expert[route].to(Int32)
            if expert >= Int32(0) and expert < experts:
                # One arithmetic route x N256 task, two N128 MMA halves.
                for half in cutlass.range_constexpr(2):
                    self._run_task(
                        intermediate_u32,
                        down_rp,
                        down_sfb_rp,
                        scatter_output,
                        token_map,
                        token_weights,
                        down_alpha,
                        global_scale,
                        trellis_lut,
                        scale_component,
                        smem_base,
                        tid,
                        warp_idx,
                        route,
                        Int32(0),
                        expert,
                        output_pair * Int32(2) + Int32(half),
                        Int32(1),
                        rows_capacity,
                        intermediate_tiles,
                        packed_output_tiles,
                    )
            else:
                # Invalid routes also overwrite their entire output row.
                for part in cutlass.range_constexpr(2):
                    scatter_output[
                        route, output_pair * Int32(256) + tid + Int32(part * 128)
                    ] = cutlass.BFloat16(0.0)
            cute.arch.sync_threads()
            task_slot += Int32(gdimz)
