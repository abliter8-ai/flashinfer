"""Opt-in P8 M1 N128 owner for the H128 scale-sandwich boundary.
Donor image c9eddeca0d9dedf210eaaff918f1bf44d5338202902143f7d646d2325ad475ed.
Donor w4a8_phase1.py sha256
7222df68bb6ad7ec5ca69cf7c4ffd5c3d6b1ddc240e6375c4b1e77bcc151909c.

N64/N32 tasks preserve full ordered K4096 and complete output K32 groups.
Only owned B/SFB spans are staged at their original N128 shared offsets.
This changes copy traffic without changing MMA, scale, or output arithmetic.
Device arithmetic closure and graph replay validation are required.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from b12x._lib.intrinsics.conversion import cvt_e4m3x4_to_f32x4

from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics.atomics import (
    atomic_add_global_i32,
    ld_shared_bf16_to_f32,
    ld_shared_f32,
    ld_shared_u32,
    st_shared_u32,
    st_shared_f32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    mxfp8_mma_m16n8k32_f32_e2m1,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.quantization import quantize_block_fp8_mx
from b12x._lib.intrinsics.conversion import (
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
    cvt_f32x4_to_e4m3x4,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.trellis_ring import (
    TRELLIS_RATE_P25,
    TrellisRateDescriptor,
    trellis128_pair_lane_geom,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_stage_trellis_b_tile,
    _w4a8_stage_trellis_b_tile_per_expert,
    _w4a8_stage_trellis_b_tile_rate,
    _w4a8_trellis_lane_geom,
    _w4a8_trellis_permute_k32,
)
from b12x.moe._shared.kernels.activations import (
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.p8.kernels.npk_decode import (
    w4a8_stage_trellis_b_tile_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate_e2m1,
    w4a8_trellis_lane_geom_fast_fixed_rate,
    w4a8_trellis_lane_geom_fixed_rate,
    w4a8_trellis_pair_words_dispatch,
    w4a8_trellis_pair_words_fixed_rate,
    w4a8_trellis_pair_words_rate_dispatch,
    w4a8_trellis_prefetch_pair_u32,
    w4a8_trellis_task_lane_geom,
    w4a8_trellis_task_tile_u32,
)


from b12x.moe._shared.p8.kernels.w4a8_phase1 import (
    P8W4A8MaterializedPhase1Kernel,
)


@dsl_user_op
def _p8_pack_f32x2_to_half2(x0, x1, *, loc=None, ip=None):
    """Pack FP32 to FP16x2 with the FP16-store-before-Hadamard reference in p8_coupled_scales.py's RN storage cast."""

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
    """Load one shared FP16 element and widen exactly to FP32."""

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


@dsl_user_op
def _p8_membar_gl(*, loc=None, ip=None):
    """Device-scope memory barrier ensuring global stores reach L2 before atomic release."""

    llvm.inline_asm(
        None,
        [],
        "membar.gl;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fence_acq_rel_gpu(*, loc=None, ip=None):
    """GPU-scope acquire-release fence ordering CTA partial-sum stores before arrival release."""

    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_atomic_add_acq_rel_gpu_i32(addr, val, *, loc=None, ip=None) -> Int32:
    """GPU-scope acquire-release atomic add on a 32-bit arrival counter."""

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.s32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_st_global_cg_v2_f32(addr, v0, v1, *, loc=None, ip=None):
    """Cache-global (L2-coherent, bypassing L1) store of two FP32 values."""

    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cg.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_ld_global_cg_v2_f32(addr, *, loc=None, ip=None):
    """Cache-global (L2-coherent, bypassing L1) load of two FP32 values."""

    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


class P8H128NarrowFC1Kernel(P8W4A8MaterializedPhase1Kernel):
    p8_tile_major = False
    p8_pipeline_stages = 2
    p8_n8_per_warp = 4
    p8_a_swizzle_rotate = False
    p8_warp_quant = False
    p8_exact_staging = False
    p8_broadcast_a = False
    p8_grouped_rp2 = False
    p8_grouped_1plane = False
    p8_cold_m16_from_m64 = False
    p8_use_pdl = False
    # Set by the owning runtime before compilation. TP4 remains the default.
    p8_intermediate = 512
    p8_hidden = 4096
    p8_experts = 288
    trellis_alphabet = "e4m3"
    csf_inline = False
    csf_reader = None
    tile_m = 16
    source_tile_m = 16
    mma_m_blocks = 1
    owned_row_groups = 4
    scale_sandwich = False
    diagnostic_raw_fc1 = False

    def __init__(
        self,
        tile_n: int,
        *,
        trellis_bits: int | TrellisRateDescriptor = 4,
        per_expert_rates: bool = False,
    ):
        if tile_n not in (32, 64):
            raise ValueError("P8 narrow FC1 supports N32/N64 only")
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = TrellisRateDescriptor.scalar(trellis_bits)
        if rate != TRELLIS_RATE_P25 and rate.symbol_bits not in (2, 3, 4, 5):
            raise ValueError("P8 narrow FC1 supports K2, K3, K4, K5 or p25 streams")
        if (
            bool(per_expert_rates)
            and rate.operands_per_symbol == 1
            and rate.symbol_bits == 5
        ):
            raise ValueError(
                "P8 per-expert rates support only K2, p25, K3, and K4 "
                "(rate codes 0..3); K5 requires a uniform-rate stream"
            )
        self.trellis_rate = rate
        self.trellis_symbol_bits = rate.symbol_bits
        self.trellis_operands_per_symbol = rate.operands_per_symbol
        self.trellis_tile_u32 = rate.tile_u32
        self.trellis_bits = rate.symbol_bits
        self.per_expert_rates = bool(per_expert_rates)
        # A staged N128xK64 trellis B half is 4 k16 x 8 n16 windows of tile_u32
        # u32 words = 128*tile_u32 bytes; the inherited constant is the K4 value.
        self.b_payload_bytes = 128 * rate.tile_u32
        self.owned_n = int(tile_n)
        self.num_warps = self.owned_n // 32
        self.threads_per_cta = self.num_warps * 32
        self.subtiles = 128 // self.owned_n
        # Preserve the donor's N128 carrier and shared-memory address layout.
        self.a_payload_bytes = self.tile_m * 128
        self.a_scale_bytes = self.tile_m * 4
        self.sfa_offset = self.a_payload_bytes
        self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
        self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
        self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
        self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
        self.stage_bytes = self.up_sfb_offset + self.sfb_bytes
        self.shared_bytes = max(2 * self.stage_bytes, self.tile_m * 128 * 2)
        self.shared_words = (self.shared_bytes + 3) // 4
        self.fast_math = False
        self.source_halves = 1
        self.deterministic_output = True
        self.num_topk = 8
        self.is_situ = False
        self.w4a8_trellis = True
        self.trellis_intermediate_hadamard = False
        self.trellis_direct_lut = False
        self.trellis_codebook = "procedural_npk"
        self.trellis_scaled = True
        self.trellis_identity_boundary = True
        self.trellis_lut_offset = self.shared_bytes

    def _split_k_supported(self) -> bool:
        return bool(
            getattr(self, "full_coupled", False)
            and getattr(self, "per_expert_rates", False)
            and self.owned_n == 128
            and self.subtiles == 1
            and self.mma_m_blocks == 1
            and getattr(self, "p8_input_rowpack", False)
            and not getattr(self, "diagnostic_raw_fc1", False)
        )

    def _use_fast_warp_rp2_epilogue(self) -> bool:
        return bool(
            getattr(self, "full_coupled", False)
            and getattr(self, "p8_dx2_rowpack", False)
            and not getattr(self, "p8_down_remainder", False)
            and self.owned_n == 128
            and self.subtiles == 1
            and self.w4a8_trellis
            and not getattr(self, "diagnostic_raw_fc1", False)
        )

    def _use_fast_warp_1plane_epilogue(self) -> bool:
        return bool(
            getattr(self, "full_coupled", False)
            and getattr(self, "p8_grouped_1plane", False)
            and not getattr(self, "p8_dx2_rowpack", False)
            and not getattr(self, "p8_down_remainder", False)
            and self.owned_n == 128
            and self.subtiles == 1
            and self.w4a8_trellis
            and not getattr(self, "diagnostic_raw_fc1", False)
        )

    @cute.jit
    def _split_k_partials_base(
        self,
        num_routes: Int32,
        input_k128_tiles: Int32,
    ) -> Int64:
        num_tokens = (num_routes + Int32(self.num_topk) - Int32(1)) // Int32(
            self.num_topk
        )
        rp2_stride = Int32(int(getattr(self, "p8_input_rowpack_stride", 192)))
        active_scale_bytes = Int64(rp2_stride + num_tokens) * Int64(
            input_k128_tiles * Int32(4)
        )
        aligned = ((active_scale_bytes + Int64(1023)) // Int64(1024)) * Int64(1024)
        base = Int64(65536)
        if aligned > base:
            base = aligned
        return base

    def _grouped_rp2_wave_ctas_per_sm(self) -> int:
        """CTAs per SM in one resident wave of the grouped RP2 FC1 kernel."""
        if (
            self.num_warps == 4
            and self.p8_pipeline_stages == 2
            and self._use_fast_warp_rp2_epilogue()
            and getattr(self, "p8_grouped_rp2", False)
        ):
            return 4
        if getattr(self, "p8_grouped_rp2", False):
            return 2
        return 4

    @cute.jit
    def _choose_split_k(
        self,
        num_routes: Int32,
        base_tasks: Int32,
        input_k128_tiles: Int32,
        allocated_scale_bytes: Int64,
        sm_budget: Int32 | None = None,
    ) -> Int32:
        split_k = Int32(1)
        if cutlass.const_expr(self._split_k_supported()):
            eff_sm = Int32(188)
            if cutlass.const_expr(sm_budget is not None):
                eff_sm = sm_budget
            if eff_sm < Int32(1):
                eff_sm = Int32(1)
            cand = Int32(1)
            if eff_sm >= Int32(188):
                if base_tasks <= Int32(64) and (input_k128_tiles % Int32(10)) == Int32(
                    0
                ):
                    cand = Int32(10)
                elif base_tasks <= Int32(64) and (input_k128_tiles & Int32(3)) == Int32(
                    0
                ):
                    cand = Int32(8)
                elif base_tasks <= Int32(144) and (
                    input_k128_tiles % Int32(5)
                ) == Int32(0):
                    cand = Int32(5)
                elif base_tasks <= Int32(640) and (
                    input_k128_tiles & Int32(3)
                ) == Int32(0):
                    cand = Int32(4)
                elif base_tasks <= Int32(1024) and (
                    input_k128_tiles & Int32(3)
                ) == Int32(0):
                    cand = Int32(2)
            else:
                wave_ctas = eff_sm * Int32(self._grouped_rp2_wave_ctas_per_sm())
                single_wave_cap = wave_ctas
                if single_wave_cap > Int32(144):
                    single_wave_cap = Int32(144)
                if base_tasks <= single_wave_cap:
                    # Single-wave small-task regime on smaller SM budgets: cap
                    # split_k so base_tasks * split_k stays within one resident
                    # wave (preserving single_wave=1 early PDL and avoiding
                    # work-stealing loop overhead). Bounding to <= 144 keeps
                    # base_tasks in [145, 640] on the multi-wave split_k=4 rung
                    # so 148-187 active-SM budgets have no 4 -> 1 cliff.
                    if (
                        base_tasks * Int32(10) <= wave_ctas
                        and base_tasks <= Int32(64)
                        and (input_k128_tiles % Int32(10)) == Int32(0)
                    ):
                        cand = Int32(10)
                    elif (
                        base_tasks * Int32(8) <= wave_ctas
                        and base_tasks <= Int32(64)
                        and (input_k128_tiles & Int32(3)) == Int32(0)
                    ):
                        cand = Int32(8)
                    elif (
                        base_tasks * Int32(5) <= wave_ctas
                        and base_tasks <= Int32(144)
                        and (input_k128_tiles % Int32(5)) == Int32(0)
                    ):
                        cand = Int32(5)
                    elif base_tasks * Int32(4) <= wave_ctas and (
                        input_k128_tiles & Int32(3)
                    ) == Int32(0):
                        cand = Int32(4)
                    elif base_tasks * Int32(2) <= wave_ctas and (
                        input_k128_tiles & Int32(3)
                    ) == Int32(0):
                        cand = Int32(2)
                elif base_tasks <= Int32(640) and (
                    input_k128_tiles & Int32(3)
                ) == Int32(0):
                    # Multi-wave regime: retain split-K tail smoothing across
                    # heterogeneous per-expert rates and work-stealing waves.
                    cand = Int32(4)
                elif base_tasks <= Int32(1024) and (
                    input_k128_tiles & Int32(3)
                ) == Int32(0):
                    cand = Int32(2)
            if cand > Int32(1):
                partials_base = self._split_k_partials_base(
                    num_routes, input_k128_tiles
                )
                need_bytes = partials_base + Int64(base_tasks * cand) * Int64(1024)
                if need_bytes <= allocated_scale_bytes:
                    split_k = cand
        return split_k

    @cute.jit
    def __call__(
        self,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        trellis_rotations: cute.Tensor,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        packed_w13_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        work_counter: cute.Tensor | None = None,
    ):
        counter = expert_tile_base if work_counter is None else work_counter
        sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        grid_z = sm_budget * Int32(self.cta_budget)
        min_blocks = self.cta_budget
        if cutlass.const_expr(self._split_k_supported()):
            num_routes = Int32(task_expert.shape[0])
            base_tasks = num_routes * intermediate_tiles
            allocated_scale_bytes = (
                Int64(Int32(alpha.shape[0]) + Int32(1) + num_routes)
                * Int64(self.tile_m)
                * Int64(input_k128_tiles * Int32(16))
            )
            split_k = self._choose_split_k(
                num_routes,
                base_tasks,
                input_k128_tiles,
                allocated_scale_bytes,
                sm_budget,
            )
            grid_z = base_tasks * split_k
            if cutlass.const_expr(self.num_warps == 4 and self.p8_pipeline_stages == 2):
                if cutlass.const_expr(
                    self._use_fast_warp_rp2_epilogue()
                    and getattr(self, "p8_grouped_rp2", False)
                ):
                    min_blocks = 4
                    max_grid = sm_budget * Int32(self._grouped_rp2_wave_ctas_per_sm())
                    if grid_z > max_grid:
                        grid_z = max_grid
                else:
                    min_blocks = 3
            elif cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                max_grid = sm_budget * Int32(self._grouped_rp2_wave_ctas_per_sm())
                if grid_z > max_grid:
                    grid_z = max_grid
            self.kernel(
                cute.recast_tensor(packed_a_storage, cutlass.Uint32),
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                counter,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                expert_base,
                trellis_rotations,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
                sm_budget,
            ).launch(
                grid=(1, 1, grid_z),
                block=[self.threads_per_cta, 1, 1],
                min_blocks_per_mp=min_blocks,
                preferred_smem_carveout=100,
                use_pdl=bool(getattr(self, "p8_use_pdl", False)),
                stream=stream,
            )
        else:
            if cutlass.const_expr(getattr(self, "p8_grouped_1plane", False)):
                grid_z = sm_budget * Int32(4)
                min_blocks = 4
            self.kernel(
                cute.recast_tensor(packed_a_storage, cutlass.Uint32),
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                counter,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                expert_base,
                trellis_rotations,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
                sm_budget,
            ).launch(
                grid=(1, 1, grid_z),
                block=[self.threads_per_cta, 1, 1],
                min_blocks_per_mp=min_blocks,
                preferred_smem_carveout=100,
                use_pdl=bool(getattr(self, "p8_use_pdl", False)),
                stream=stream,
            )

    @cute.jit
    def _scale_fc1_after_h128(
        self,
        value: cutlass.Float32,
        scale_component: cute.Tensor,
        expert_idx: Int32,
        local_col: Int32,
        projection_slot: Int32,
    ) -> cutlass.Float32:
        """Apply private gate/up svh after the owning H128 transform.

        Packed layout is ``gate_up_suh[H] | [E,gate_svh|up_svh|down_suh] |
        down_svh[H]``.  The N128 kernel owns the adjacent halves and performs
        H128 immediately before this helper.
        """

        hidden = Int32(self.p8_hidden)
        intermediate = Int32(self.p8_intermediate)
        scale_idx = (
            hidden
            + expert_idx * Int32(3 * self.p8_intermediate)
            + projection_slot * intermediate
            + local_col
        )
        return value * scale_component[scale_idx].to(cutlass.Float32)

    @cute.jit
    def _scale_down_before_h128(
        self,
        value: cutlass.Float32,
        scale_component: cute.Tensor,
        expert_idx: Int32,
        local_col: Int32,
    ) -> cutlass.Float32:
        """Apply private down suh with FP32 multiply followed by FP16 store before H128 (p8_coupled_scales.py)."""

        scale_idx = (
            Int32(self.p8_hidden)
            + expert_idx * Int32(3 * self.p8_intermediate)
            + Int32(2 * self.p8_intermediate)
            + local_col
        )
        scaled = value * scale_component[scale_idx].to(cutlass.Float32)
        # The following H128 owner must consume this rounded FP16 value.  The
        # E4M3 block amax is computed only after that H128.
        return cutlass.Float16(scaled).to(cutlass.Float32)

    @cute.jit
    def _stage_owned_trellis_b(
        self,
        tr_u32: cute.Tensor,
        smem_base: Int32,
        tile_base: Int64,
        k16_stride_u32: Int32,
        bits: cutlass.Constexpr,
        tidx: Int32,
        tcnt: cutlass.Constexpr,
        k16_rows: cutlass.Constexpr,
        subtile: Int32,
    ):
        # One vector copies four u32 words (16 bytes). Retain the full N128
        # row stride so the existing decoder's logical warp addresses agree.
        full_chunks = 16 * bits
        owned_chunks = (self.owned_n // 16) * (2 * bits)
        transfers = k16_rows * owned_chunks
        limit = Int64(tr_u32.shape[0]) - Int64(4)
        evict_first = create_l2_evict_first_policy()
        for i in cutlass.range_constexpr((transfers + tcnt - 1) // tcnt):
            idx = tidx + Int32(i * tcnt)
            if idx < Int32(transfers):
                k16_local = idx // Int32(owned_chunks)
                local_chunk = idx - k16_local * Int32(owned_chunks)
                chunk = subtile * Int32(owned_chunks) + local_chunk
                src = (
                    tile_base
                    + Int64(k16_local) * Int64(k16_stride_u32)
                    + Int64(chunk * Int32(4))
                )
                if cutlass.const_expr(self.p8_exact_staging):
                    # Opt-in only after host validation of the complete
                    # E288/H4096/I512 TP4 stream extent and N128 ownership.
                    cp_async4_shared_global_l2hint(
                        smem_base
                        + (k16_local * Int32(full_chunks) + chunk) * Int32(16),
                        get_ptr_as_int64(tr_u32, src),
                        evict_first,
                    )
                elif src >= Int64(0) and src <= limit:
                    cp_async4_shared_global_l2hint(
                        smem_base
                        + (k16_local * Int32(full_chunks) + chunk) * Int32(16),
                        get_ptr_as_int64(tr_u32, src),
                        evict_first,
                    )

    @cute.jit
    def _stage_owned_sfb(
        self,
        scales: cute.Tensor,
        dst_base: Int32,
        tile_word_base: Int64,
        packed_half: Int32,
        tid: Int32,
        subtile: Int32,
    ):
        # Each owned N8 needs eight u32 scale words. The K128 word remains
        # intact: the consumer still selects its original K32 byte.
        owned_vectors = self.owned_n // 4
        evict_first = create_l2_evict_first_policy()
        for i in cutlass.range_constexpr(
            (owned_vectors + self.threads_per_cta - 1) // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32(owned_vectors):
                vector = subtile * Int32(owned_vectors) + idx
                src_word = (
                    tile_word_base
                    + Int64(packed_half * Int32(128))
                    + Int64(vector * Int32(4))
                )
                cp_async4_shared_global_l2hint(
                    dst_base + vector * Int32(16),
                    get_ptr_as_int64(scales, src_word),
                    evict_first,
                )

    @cute.jit
    def _cache_route_tokens(
        self,
        token_map: cute.Tensor,
        source_m_tile: Int32,
        m_half: Int32,
        valid_rows: Int32,
        tid: Int32,
    ):
        count = (
            (1 if self.p8_broadcast_a else self.tile_m) * 4 + self.threads_per_cta - 1
        ) // self.threads_per_cta
        cached = cute.make_rmem_tensor((count,), Int32)
        base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(self.tile_m)
        for i in cutlass.range_constexpr(count):
            idx = tid + Int32(i * self.threads_per_cta)
            tok = Int32(0)
            if idx < Int32((1 if self.p8_broadcast_a else self.tile_m) * 4):
                row = idx >> Int32(2)
                if row < valid_rows:
                    tok = token_map[base + row].to(Int32)
                    if cutlass.const_expr(self.deterministic_output):
                        tok = tok // Int32(self.num_topk)
            cached[i] = tok
        scale_tok = Int32(0)
        if tid < Int32(1 if self.p8_broadcast_a else self.tile_m):
            if tid < valid_rows:
                scale_tok = token_map[base + tid].to(Int32)
                if cutlass.const_expr(self.deterministic_output):
                    scale_tok = scale_tok // Int32(self.num_topk)
        return cached, scale_tok

    @cute.jit
    def _stage_slice(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        token_map: cute.Tensor,
        cached_payload_tokens: cute.Tensor,
        cached_scale_token: Int32,
        smem_base: Int32,
        tid: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        k64_slice: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        subtile: Int32,
        task_tile: Int32 | None = None,
        task_gate_base: Int64 | None = None,
        task_up_base: Int64 | None = None,
    ):
        stage = k64_slice % Int32(self.p8_pipeline_stages)
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base + Int32(self.a_offset)
        sfa_base = stage_base + Int32(self.sfa_offset)
        gate_b_base = stage_base + Int32(self.gate_b_offset)
        up_b_base = stage_base + Int32(self.up_b_offset)
        gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
        up_sfb_base = stage_base + Int32(self.up_sfb_offset)
        physical_row_base = source_m_tile * Int32(self.source_tile_m) + m_half * Int32(
            self.tile_m
        )
        words_per_token = input_k128_tiles * Int32(32)
        for i in cutlass.range_constexpr(
            ((1 if self.p8_broadcast_a else self.tile_m) * 4 + self.threads_per_cta - 1)
            // self.threads_per_cta
        ):
            idx = tid + Int32(i * self.threads_per_cta)
            if idx < Int32((1 if self.p8_broadcast_a else self.tile_m) * 4):
                row = idx >> Int32(2)
                vec = idx & Int32(3)
                tok = Int32(0)
                tok = cached_payload_tokens[i]
                physical_vec = vec ^ row & Int32(7)
                if cutlass.const_expr(self.p8_a_swizzle_rotate):
                    physical_vec = vec ^ (
                        (row & Int32(3)) << Int32(1) | row >> Int32(2) & Int32(1)
                    )
                src_word = (
                    tok * words_per_token + k64_slice * Int32(16) + (vec << Int32(2))
                )
                cp_async4_shared_global(
                    a_base + row * Int32(128) + (physical_vec << Int32(4)),
                    get_ptr_as_int64(packed_a_u32, src_word),
                )
        if tid < Int32(1 if self.p8_broadcast_a else self.tile_m):
            tok = Int32(0)
            tok = cached_scale_token
            sf_src = tok * input_k128_tiles * Int32(4) + (
                k64_slice >> Int32(1)
            ) * Int32(4)
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)), get_ptr_as_int64(scale_storage, sf_src)
            )
        if cutlass.const_expr(getattr(self, "p8_input_rowpack", False)):
            # D-x2-RP2: stage x_lo (token row + 16) into A row 8 and its scale word into SFA row 8.
            if tid < Int32(4):
                rp2_tok = cached_payload_tokens[0] + Int32(
                    getattr(self, "p8_input_rowpack_stride", 16)
                )
                rp2_src = (
                    rp2_tok * words_per_token
                    + k64_slice * Int32(16)
                    + (tid << Int32(2))
                )
                cp_async4_shared_global(
                    a_base + Int32(8 * 128) + (tid << Int32(4)),
                    get_ptr_as_int64(packed_a_u32, rp2_src),
                )
            if tid == Int32(0):
                rp2_stok = cached_scale_token + Int32(
                    getattr(self, "p8_input_rowpack_stride", 16)
                )
                rp2_sf = rp2_stok * input_k128_tiles * Int32(4) + (
                    k64_slice >> Int32(1)
                ) * Int32(4)
                cp_async_u32_shared_global(
                    sfa_base + Int32(8 * 4), get_ptr_as_int64(scale_storage, rp2_sf)
                )
        k128_slice = k64_slice >> Int32(1)
        k_half = k64_slice & Int32(1)
        input_k128_count = input_k128_tiles
        up_packed_tile = output_tile >> Int32(1)
        up_packed_half = output_tile & Int32(1)
        gate_tile = output_tile + intermediate_tiles
        gate_packed_tile = gate_tile >> Int32(1)
        gate_packed_half = gate_tile & Int32(1)
        up_tile = (
            expert_idx * packed_w13_tiles + up_packed_tile
        ) * input_k128_count + k128_slice
        gate_tile_idx = (
            expert_idx * packed_w13_tiles + gate_packed_tile
        ) * input_k128_count + k128_slice
        if cutlass.const_expr(self.w4a8_trellis):
            tr_n16_cnt = intermediate_tiles * Int32(8)
            if cutlass.const_expr(getattr(self, "per_expert_rates", False)):
                tr_k16_stride = tr_n16_cnt * task_tile
                slice_off = Int64(k64_slice * Int32(4)) * Int64(tr_k16_stride) + Int64(
                    output_tile * Int32(8)
                ) * Int64(task_tile)
                gate_src = Int64(task_gate_base) + slice_off
                up_src = Int64(task_up_base) + slice_off
                _w4a8_stage_trellis_b_tile_per_expert(
                    w13_rp,
                    gate_b_base,
                    gate_src,
                    tr_k16_stride,
                    self.trellis_tile_u32,
                    task_tile,
                    tid,
                    self.threads_per_cta,
                    4,
                )
                _w4a8_stage_trellis_b_tile_per_expert(
                    w13_rp,
                    up_b_base,
                    up_src,
                    tr_k16_stride,
                    self.trellis_tile_u32,
                    task_tile,
                    tid,
                    self.threads_per_cta,
                    4,
                )
            else:
                tile_u32 = Int32(self.trellis_tile_u32)
                tr_k16_stride = tr_n16_cnt * tile_u32
                tr_eu = Int64(input_k128_tiles * Int32(8)) * Int64(tr_k16_stride)
                tr_w13_half = Int64(w13_rp.shape[0]) >> Int64(1)
                tr_common = (
                    Int64(expert_idx) * tr_eu
                    + Int64(k64_slice * Int32(4)) * Int64(tr_k16_stride)
                    + Int64(output_tile * Int32(8)) * Int64(tile_u32)
                )
                if cutlass.const_expr(self.trellis_operands_per_symbol == 1):
                    self._stage_owned_trellis_b(
                        w13_rp,
                        gate_b_base,
                        tr_common,
                        tr_k16_stride,
                        self.trellis_bits,
                        tid,
                        self.threads_per_cta,
                        4,
                        subtile,
                    )
                    self._stage_owned_trellis_b(
                        w13_rp,
                        up_b_base,
                        tr_common + tr_w13_half,
                        tr_k16_stride,
                        self.trellis_bits,
                        tid,
                        self.threads_per_cta,
                        4,
                        subtile,
                    )
                else:
                    _w4a8_stage_trellis_b_tile_rate(
                        w13_rp,
                        gate_b_base,
                        tr_common,
                        tr_k16_stride,
                        self.trellis_symbol_bits,
                        self.trellis_operands_per_symbol,
                        tid,
                        self.threads_per_cta,
                        4,
                    )
                    _w4a8_stage_trellis_b_tile_rate(
                        w13_rp,
                        up_b_base,
                        tr_common + tr_w13_half,
                        tr_k16_stride,
                        self.trellis_symbol_bits,
                        self.trellis_operands_per_symbol,
                        tid,
                        self.threads_per_cta,
                        4,
                    )
            if cutlass.const_expr(self.trellis_scaled):
                if cutlass.const_expr(self.csf_inline):
                    cg_csf = Int32(self.csf_reader.plane.storage.column_groups)
                    if tid < Int32(32):
                        gate_grp = (
                            Int32(self.csf_reader.plane.storage.groups)
                            + output_tile * cg_csf
                            + k128_slice
                        )
                        self.csf_reader.stage_compressed(
                            w13_sfb_rp.iterator,
                            expert_idx,
                            gate_grp,
                            cute.make_ptr(
                                cutlass.Uint8,
                                gate_sfb_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            tid,
                        )
                    elif tid < Int32(64):
                        up_grp = output_tile * cg_csf + k128_slice
                        self.csf_reader.stage_compressed(
                            w13_sfb_rp.iterator,
                            expert_idx,
                            up_grp,
                            cute.make_ptr(
                                cutlass.Uint8,
                                up_sfb_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            tid - Int32(32),
                        )
                else:
                    self._stage_owned_sfb(
                        w13_sfb_rp,
                        gate_sfb_base,
                        Int64(gate_tile_idx) * Int64(256),
                        gate_packed_half,
                        tid,
                        subtile,
                    )
                    self._stage_owned_sfb(
                        w13_sfb_rp,
                        up_sfb_base,
                        Int64(up_tile) * Int64(256),
                        up_packed_half,
                        tid,
                        subtile,
                    )

    @cute.jit
    def _stage_slice_fixed_rate(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        cached_payload_tokens: cute.Tensor,
        cached_scale_token: Int32,
        grouped_a_token: Int32,
        smem_base: Int32,
        tid: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        stage: Int32,
        k64_slice: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        subtile: Int32,
        task_gate_base: Int64,
        task_up_base: Int64,
        rate_tile_u32: cutlass.Constexpr[int],
        csf_stage_sfb: Int32 = Int32(1),
        gate_bounds_smem=None,
        up_bounds_smem=None,
        csf_l2_policy=None,
        prefetch_bounds: cutlass.Constexpr = False,
    ):
        grouped_rp2 = bool(
            getattr(self, "p8_grouped_rp2", False)
            or getattr(self, "p8_grouped_1plane", False)
        )
        rate_b_bytes = 128 * int(rate_tile_u32)
        use_compact_1bit = bool(
            self.csf_inline
            and self.trellis_scaled
            and self.owned_n == 128
            and self.p8_n8_per_warp == 4
            and self.threads_per_cta == 128
            and self.csf_reader.plane.destination == 3
            and self.csf_reader.plane.storage.bits == 1
            and (
                (
                    2 * (1600 + 2 * rate_b_bytes)
                    + 2 * self.csf_reader.compact_1bit_bounds_bytes
                    <= self.shared_bytes
                )
                if grouped_rp2
                else (self.csf_reader.compact_1bit_bounds_bytes <= self.sfb_bytes)
            )
        )
        rate_stage_bytes = (
            (1600 if use_compact_1bit else 2112) + 2 * rate_b_bytes
            if grouped_rp2
            else self.stage_bytes
        )
        stage_base = smem_base + stage * Int32(rate_stage_bytes)
        a_base = stage_base + Int32(0 if grouped_rp2 else self.a_offset)
        sfa_base = stage_base + Int32(1024 if grouped_rp2 else self.sfa_offset)
        gate_b_base = stage_base + Int32(1088 if grouped_rp2 else self.gate_b_offset)
        up_b_base = stage_base + Int32(
            1088 + rate_b_bytes if grouped_rp2 else self.up_b_offset
        )
        sfb_stage_base = (
            smem_base + ((k64_slice >> Int32(1)) & Int32(1)) * Int32(rate_stage_bytes)
            if cutlass.const_expr(self.csf_inline)
            else stage_base
        )
        gate_sfb_base = sfb_stage_base + Int32(
            1088 + 2 * rate_b_bytes if grouped_rp2 else self.gate_sfb_offset
        )
        up_sfb_base = sfb_stage_base + Int32(
            (1344 if use_compact_1bit else 1600) + 2 * rate_b_bytes
            if grouped_rp2
            else (
                self.gate_sfb_offset + 256 if use_compact_1bit else self.up_sfb_offset
            )
        )
        words_per_token = input_k128_tiles << Int32(5)
        if cutlass.const_expr(grouped_rp2):
            if grouped_a_token >= Int32(0):
                if tid < Int32(64):
                    row = tid >> Int32(2)
                    vec = tid & Int32(3)
                    physical_vec = vec ^ (row & Int32(3))
                    src_word = (
                        grouped_a_token * words_per_token
                        + (k64_slice << Int32(4))
                        + (vec << Int32(2))
                    )
                    cp_async4_shared_global(
                        a_base + (row << Int32(6)) + (physical_vec << Int32(4)),
                        get_ptr_as_int64(packed_a_u32, src_word),
                    )
                else:
                    sf_slot = tid - Int32(64)
                    sf_src = (
                        grouped_a_token * input_k128_tiles + (k64_slice >> Int32(1))
                    ) << Int32(2)
                    cp_async_u32_shared_global(
                        sfa_base + (sf_slot << Int32(2)),
                        get_ptr_as_int64(scale_storage, sf_src),
                    )
        else:
            for i in cutlass.range_constexpr(
                (
                    (1 if self.p8_broadcast_a else self.tile_m) * 4
                    + self.threads_per_cta
                    - 1
                )
                // self.threads_per_cta
            ):
                idx = tid + Int32(i * self.threads_per_cta)
                if idx < Int32((1 if self.p8_broadcast_a else self.tile_m) * 4):
                    row = idx >> Int32(2)
                    vec = idx & Int32(3)
                    tok = cached_payload_tokens[i]
                    physical_vec = vec ^ row & Int32(7)
                    if cutlass.const_expr(self.p8_a_swizzle_rotate):
                        physical_vec = vec ^ (
                            (row & Int32(3)) << Int32(1) | row >> Int32(2) & Int32(1)
                        )
                    src_word = (
                        tok * words_per_token
                        + k64_slice * Int32(16)
                        + (vec << Int32(2))
                    )
                    cp_async4_shared_global(
                        a_base + row * Int32(128) + (physical_vec << Int32(4)),
                        get_ptr_as_int64(packed_a_u32, src_word),
                    )
            if tid < Int32(1 if self.p8_broadcast_a else self.tile_m):
                tok = cached_scale_token
                sf_src = tok * input_k128_tiles * Int32(4) + (
                    k64_slice >> Int32(1)
                ) * Int32(4)
                cp_async_u32_shared_global(
                    sfa_base + (tid << Int32(2)),
                    get_ptr_as_int64(scale_storage, sf_src),
                )
            if cutlass.const_expr(getattr(self, "p8_input_rowpack", False)):
                if tid < Int32(4):
                    rp2_tok = cached_payload_tokens[0] + Int32(
                        getattr(self, "p8_input_rowpack_stride", 16)
                    )
                    rp2_src = (
                        rp2_tok * words_per_token
                        + k64_slice * Int32(16)
                        + (tid << Int32(2))
                    )
                    cp_async4_shared_global(
                        a_base + Int32(8 * 128) + (tid << Int32(4)),
                        get_ptr_as_int64(packed_a_u32, rp2_src),
                    )
                if tid == Int32(0):
                    rp2_stok = cached_scale_token + Int32(
                        getattr(self, "p8_input_rowpack_stride", 16)
                    )
                    rp2_sf = rp2_stok * input_k128_tiles * Int32(4) + (
                        k64_slice >> Int32(1)
                    ) * Int32(4)
                    cp_async_u32_shared_global(
                        sfa_base + Int32(8 * 4), get_ptr_as_int64(scale_storage, rp2_sf)
                    )
        k128_slice = k64_slice >> Int32(1)
        up_packed_tile = output_tile >> Int32(1)
        up_packed_half = output_tile & Int32(1)
        gate_tile = output_tile + intermediate_tiles
        gate_packed_tile = gate_tile >> Int32(1)
        gate_packed_half = gate_tile & Int32(1)
        up_tile = (
            expert_idx * packed_w13_tiles + up_packed_tile
        ) * input_k128_tiles + k128_slice
        gate_tile_idx = (
            expert_idx * packed_w13_tiles + gate_packed_tile
        ) * input_k128_tiles + k128_slice
        tr_k16_stride = intermediate_tiles * Int32(8 * int(rate_tile_u32))
        slice_off = Int64(k64_slice * Int32(4)) * Int64(tr_k16_stride) + Int64(
            output_tile
        ) * Int64(8 * int(rate_tile_u32))
        gate_src = Int64(task_gate_base) + slice_off
        up_src = Int64(task_up_base) + slice_off
        w4a8_stage_trellis_b_tile_fixed_rate(
            w13_rp,
            gate_b_base,
            gate_src,
            tr_k16_stride,
            rate_tile_u32,
            tid,
            self.threads_per_cta,
            4,
        )
        w4a8_stage_trellis_b_tile_fixed_rate(
            w13_rp,
            up_b_base,
            up_src,
            tr_k16_stride,
            rate_tile_u32,
            tid,
            self.threads_per_cta,
            4,
        )
        if cutlass.const_expr(self.trellis_scaled):
            if cutlass.const_expr(use_compact_1bit):
                if cutlass.const_expr(prefetch_bounds):
                    if tid < Int32(32):
                        self.csf_reader.stage_compact_1bit_codes(
                            w13_sfb_rp.iterator,
                            expert_idx,
                            gate_sfb_base,
                            tid,
                            (Int32(1), output_tile, k128_slice),
                            l2_policy=csf_l2_policy,
                        )
                        self.csf_reader.prefetch_column_bounds_smem(
                            w13_sfb_rp.iterator,
                            expert_idx * Int32(self.csf_reader.plane.sections)
                            + Int32(1),
                            output_tile,
                            gate_bounds_smem,
                            tid,
                            num_threads=32,
                            sync_warp_after=True,
                        )
                        self.csf_reader.stage_compact_1bit_exceptions(
                            w13_sfb_rp.iterator,
                            gate_sfb_base,
                            tid,
                            k128_slice,
                            bounds_smem=gate_bounds_smem,
                            l2_policy=csf_l2_policy,
                        )
                    elif tid < Int32(64):
                        csf_lane = tid - Int32(32)
                        self.csf_reader.stage_compact_1bit_codes(
                            w13_sfb_rp.iterator,
                            expert_idx,
                            up_sfb_base,
                            csf_lane,
                            (Int32(0), output_tile, k128_slice),
                            l2_policy=csf_l2_policy,
                        )
                        self.csf_reader.prefetch_column_bounds_smem(
                            w13_sfb_rp.iterator,
                            expert_idx * Int32(self.csf_reader.plane.sections),
                            output_tile,
                            up_bounds_smem,
                            csf_lane,
                            num_threads=32,
                            sync_warp_after=True,
                        )
                        self.csf_reader.stage_compact_1bit_exceptions(
                            w13_sfb_rp.iterator,
                            up_sfb_base,
                            csf_lane,
                            k128_slice,
                            bounds_smem=up_bounds_smem,
                            l2_policy=csf_l2_policy,
                        )
                else:
                    if csf_stage_sfb != Int32(0) and tid < Int32(64):
                        is_gate = tid < Int32(32)
                        csf_lane = tid if is_gate else tid - Int32(32)
                        sec_id = Int32(1) if is_gate else Int32(0)
                        dst_addr = gate_sfb_base if is_gate else up_sfb_base
                        b_smem = gate_bounds_smem if is_gate else up_bounds_smem
                        self.csf_reader.stage_compact_1bit(
                            w13_sfb_rp.iterator,
                            expert_idx,
                            dst_addr,
                            csf_lane,
                            (sec_id, output_tile, k128_slice),
                            bounds_smem=b_smem,
                            l2_policy=csf_l2_policy,
                        )
            elif cutlass.const_expr(self.csf_inline):
                if csf_stage_sfb != Int32(0) and tid < Int32(64):
                    cg_csf = Int32(self.csf_reader.plane.storage.column_groups)
                    is_gate = tid < Int32(32)
                    csf_lane = tid if is_gate else tid - Int32(32)
                    sec_id = Int32(1) if is_gate else Int32(0)
                    grp = (
                        sec_id * Int32(self.csf_reader.plane.storage.groups)
                        + output_tile * cg_csf
                        + k128_slice
                    )
                    dst_addr = gate_sfb_base if is_gate else up_sfb_base
                    self.csf_reader.stage_compressed(
                        w13_sfb_rp.iterator,
                        expert_idx,
                        grp,
                        cute.make_ptr(
                            cutlass.Uint8,
                            dst_addr,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        csf_lane,
                        coordinates=(sec_id, output_tile, k128_slice),
                    )
            else:
                self._stage_owned_sfb(
                    w13_sfb_rp,
                    gate_sfb_base,
                    Int64(gate_tile_idx) * Int64(256),
                    gate_packed_half,
                    tid,
                    subtile,
                )
                self._stage_owned_sfb(
                    w13_sfb_rp,
                    up_sfb_base,
                    Int64(up_tile) * Int64(256),
                    up_packed_half,
                    tid,
                    subtile,
                )

    @cute.jit
    def _run_k_loop_fixed_rate(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        cached_payload_tokens: cute.Tensor,
        cached_scale_token: Int32,
        grouped_a_token: Int32,
        gate_acc,
        up_acc,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        lane: Int32,
        q: Int32,
        c: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        k_start: Int32,
        k_end: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        subtile: Int32,
        task_gate_base: Int64,
        task_up_base: Int64,
        rate_code_const: cutlass.Constexpr[int],
        rate_tile_u32: cutlass.Constexpr[int],
        valid_rows: Int32 = Int32(1),
    ):
        tr_ia, tr_ib, tr_s2, tr_s2_b, tr_from_hi = (
            w4a8_trellis_lane_geom_fast_fixed_rate(lane, rate_code_const)
        )
        grouped_rp2 = bool(
            getattr(self, "p8_grouped_rp2", False)
            or getattr(self, "p8_grouped_1plane", False)
        )
        rate_b_bytes = 128 * int(rate_tile_u32)
        use_compact_1bit = bool(
            self.csf_inline
            and self.trellis_scaled
            and self.owned_n == 128
            and self.p8_n8_per_warp == 4
            and self.threads_per_cta == 128
            and self.csf_reader.plane.destination == 3
            and self.csf_reader.plane.storage.bits == 1
            and (
                (
                    2 * (1600 + 2 * rate_b_bytes)
                    + 2 * self.csf_reader.compact_1bit_bounds_bytes
                    <= self.shared_bytes
                )
                if grouped_rp2
                else (self.csf_reader.compact_1bit_bounds_bytes <= self.sfb_bytes)
            )
        )
        csf_bounds_bytes = (
            self.csf_reader.compact_1bit_bounds_bytes if use_compact_1bit else 0
        )
        rate_stage_bytes = (
            (1600 if use_compact_1bit else 2112) + 2 * rate_b_bytes
            if grouped_rp2
            else self.stage_bytes
        )
        eff_stages = (
            3
            if (
                grouped_rp2
                and self.p8_pipeline_stages == 2
                and 3 * rate_stage_bytes + 2 * csf_bounds_bytes <= self.shared_bytes
            )
            else self.p8_pipeline_stages
        )
        if cutlass.const_expr(getattr(self, "p8_grouped_1plane", False)):
            z_row = tid >> Int32(3)
            if z_row >= valid_rows:
                for stg in cutlass.range_constexpr(eff_stages):
                    za = smem_base + Int32(stg * rate_stage_bytes)
                    st_shared_u32(za + (tid << Int32(3)), Uint32(0))
                    st_shared_u32(za + (tid << Int32(3)) + Int32(4), Uint32(0))
            if tid < Int32(16) and tid >= valid_rows:
                for stg in cutlass.range_constexpr(eff_stages):
                    zs = smem_base + Int32(stg * rate_stage_bytes + 1024)
                    st_shared_u32(zs + (tid << Int32(2)), Uint32(0))
        elif cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
            if tid < Int32(64):
                z_row = tid >> Int32(3)
                if z_row >= valid_rows:
                    for stg in cutlass.range_constexpr(eff_stages):
                        za = smem_base + Int32(stg * rate_stage_bytes)
                        st_shared_u32(za + (tid << Int32(3)), Uint32(0))
                        st_shared_u32(za + (tid << Int32(3)) + Int32(4), Uint32(0))
                        st_shared_u32(za + Int32(512) + (tid << Int32(3)), Uint32(0))
                        st_shared_u32(
                            za + Int32(512) + (tid << Int32(3)) + Int32(4),
                            Uint32(0),
                        )
            if tid < Int32(8) and tid >= valid_rows:
                for stg in cutlass.range_constexpr(eff_stages):
                    zs = smem_base + Int32(stg * rate_stage_bytes + 1024)
                    st_shared_u32(zs + (tid << Int32(2)), Uint32(0))
                    st_shared_u32(zs + ((Int32(8) + tid) << Int32(2)), Uint32(0))
        gate_bounds_smem, up_bounds_smem, csf_l2_policy = None, None, None
        if cutlass.const_expr(use_compact_1bit):
            if cutlass.const_expr(grouped_rp2):
                gate_bounds_smem = smem_base + Int32(
                    self.shared_bytes - 2 * csf_bounds_bytes
                )
                up_bounds_smem = smem_base + Int32(self.shared_bytes - csf_bounds_bytes)
            else:
                gate_bounds_smem = smem_base + Int32(self.up_sfb_offset)
                up_bounds_smem = smem_base + Int32(
                    self.stage_bytes + self.up_sfb_offset
                )
                csf_l2_policy = create_l2_evict_first_policy()
        num_slices = k_end - k_start
        self._stage_slice_fixed_rate(
            packed_a_u32,
            scale_storage,
            w13_rp,
            w13_sfb_rp,
            cached_payload_tokens,
            cached_scale_token,
            grouped_a_token,
            smem_base,
            tid,
            expert_idx,
            output_tile,
            Int32(0),
            k_start,
            input_k128_tiles,
            intermediate_tiles,
            packed_w13_tiles,
            subtile,
            task_gate_base,
            task_up_base,
            rate_tile_u32,
            Int32(1),
            gate_bounds_smem,
            up_bounds_smem,
            csf_l2_policy,
            True,
        )
        cute.arch.cp_async_commit_group()
        csf_r0 = (warp_idx << Int32(5)) + q
        gate_bases_packed, up_bases_packed = None, None
        if cutlass.const_expr(use_compact_1bit):
            gate_bases_packed = self.csf_reader.load_lane_bases_packed(
                w13_sfb_rp.iterator,
                expert_idx * Int32(self.csf_reader.plane.sections) + Int32(1),
                output_tile,
                csf_r0,
                row_stride=8,
                n_fragments=4,
            )
            up_bases_packed = self.csf_reader.load_lane_bases_packed(
                w13_sfb_rp.iterator,
                expert_idx * Int32(self.csf_reader.plane.sections),
                output_tile,
                csf_r0,
                row_stride=8,
                n_fragments=4,
            )
        if cutlass.const_expr(eff_stages == 3):
            if num_slices > Int32(1):
                k1_next = k_start + Int32(1)
                self._stage_slice_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    cached_payload_tokens,
                    cached_scale_token,
                    grouped_a_token,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    Int32(1),
                    k1_next,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    subtile,
                    task_gate_base,
                    task_up_base,
                    rate_tile_u32,
                    Int32(1) - (k1_next & Int32(1)),
                    gate_bounds_smem,
                    up_bounds_smem,
                    csf_l2_policy,
                    False,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
        local_step = Int32(0)
        stage = Int32(0)
        while local_step < num_slices:
            k64_slice = k_start + local_step
            stage_base = smem_base + stage * Int32(rate_stage_bytes)
            a_base = stage_base + Int32(0 if grouped_rp2 else self.a_offset)
            sfa_base = stage_base + Int32(1024 if grouped_rp2 else self.sfa_offset)
            gate_b_base = stage_base + Int32(
                1088 if grouped_rp2 else self.gate_b_offset
            )
            up_b_base = stage_base + Int32(
                1088 + rate_b_bytes if grouped_rp2 else self.up_b_offset
            )
            sfb_stage_base = (
                smem_base
                + ((k64_slice >> Int32(1)) & Int32(1)) * Int32(rate_stage_bytes)
                if cutlass.const_expr(self.csf_inline)
                else stage_base
            )
            gate_sfb_base = sfb_stage_base + Int32(
                1088 + 2 * rate_b_bytes if grouped_rp2 else self.gate_sfb_offset
            )
            up_sfb_base = sfb_stage_base + Int32(
                (1344 if use_compact_1bit else 1600) + 2 * rate_b_bytes
                if grouped_rp2
                else (
                    self.gate_sfb_offset + 256
                    if use_compact_1bit
                    else self.up_sfb_offset
                )
            )
            next_step = local_step + Int32(eff_stages - 1)
            if next_step < num_slices:
                if cutlass.const_expr(eff_stages == 3):
                    wr_stage = stage + Int32(2)
                    if wr_stage >= Int32(3):
                        wr_stage -= Int32(3)
                else:
                    wr_stage = stage ^ Int32(1)
                k_next = k_start + next_step
                self._stage_slice_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    cached_payload_tokens,
                    cached_scale_token,
                    grouped_a_token,
                    smem_base,
                    tid,
                    expert_idx,
                    output_tile,
                    wr_stage,
                    k_next,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    subtile,
                    task_gate_base,
                    task_up_base,
                    rate_tile_u32,
                    Int32(1) - (k_next & Int32(1)),
                    gate_bounds_smem,
                    up_bounds_smem,
                    csf_l2_policy,
                    False,
                )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(eff_stages != 3):
                cute.arch.cp_async_wait_group(eff_stages - 1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
            if cutlass.const_expr(self.csf_inline and not use_compact_1bit):
                if (k64_slice & Int32(1)) == Int32(0) or k64_slice == k_start:
                    k128_cur = k64_slice >> Int32(1)
                    cg_csf = Int32(self.csf_reader.plane.storage.column_groups)
                    if warp_idx == Int32(0):
                        gate_grp = (
                            Int32(self.csf_reader.plane.storage.groups)
                            + output_tile * cg_csf
                            + k128_cur
                        )
                        self.csf_reader.expand_compressed(
                            w13_sfb_rp.iterator,
                            gate_grp,
                            cute.make_ptr(
                                cutlass.Uint8,
                                gate_sfb_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            lane,
                        )
                    elif warp_idx == Int32(1):
                        up_grp = output_tile * cg_csf + k128_cur
                        self.csf_reader.expand_compressed(
                            w13_sfb_rp.iterator,
                            up_grp,
                            cute.make_ptr(
                                cutlass.Uint8,
                                up_sfb_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            lane,
                        )
                    cute.arch.sync_threads()
            scale_shift = Uint32(k64_slice & Int32(1)) * Uint32(16)
            gsfb_r = cute.make_rmem_tensor((4,), Uint32)
            usfb_r = cute.make_rmem_tensor((4,), Uint32)
            if cutlass.const_expr(use_compact_1bit):
                k128_cur = k64_slice >> Int32(1)
                self.csf_reader.decode_compact_1bit_words(
                    w13_sfb_rp.iterator,
                    gate_sfb_base,
                    gate_bounds_smem,
                    k128_cur,
                    gate_bases_packed,
                    csf_r0,
                    gsfb_r,
                    row_stride=8,
                    n_fragments=4,
                    aligned_v4_codes=True,
                )
                self.csf_reader.decode_compact_1bit_words(
                    w13_sfb_rp.iterator,
                    up_sfb_base,
                    up_bounds_smem,
                    k128_cur,
                    up_bases_packed,
                    csf_r0,
                    usfb_r,
                    row_stride=8,
                    n_fragments=4,
                    aligned_v4_codes=True,
                )
                for ni in cutlass.range_constexpr(4):
                    gsfb_r[ni] = gsfb_r[ni] >> scale_shift
                    usfb_r[ni] = usfb_r[ni] >> scale_shift
            elif cutlass.const_expr(self.trellis_scaled and self.p8_n8_per_warp == 4):
                n8_base = warp_idx * Int32(4)
                for ni in cutlass.range_constexpr(4):
                    sfb_off = ((n8_base + Int32(ni)) * Int32(8) + q) << Int32(2)
                    gsfb_r[ni] = ld_shared_u32(gate_sfb_base + sfb_off) >> scale_shift
                    usfb_r[ni] = ld_shared_u32(up_sfb_base + sfb_off) >> scale_shift
            else:
                for ni in cutlass.range_constexpr(4):
                    gsfb_r[ni] = Uint32(0x7F7F7F7F)
                    usfb_r[ni] = Uint32(0x7F7F7F7F)
            asc = cute.make_rmem_tensor((self.mma_m_blocks,), Uint32)
            bcast_a = bool(self.p8_broadcast_a and not grouped_rp2)
            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                if cutlass.const_expr(bcast_a):
                    sf_row = Int32(0)
                if cutlass.const_expr(
                    getattr(self, "p8_input_rowpack", False) and not grouped_rp2
                ):
                    sf_row = (lane & Int32(1)) << Int32(3)
                asc[blk] = ld_shared_u32(sfa_base + (sf_row << Int32(2))) >> scale_shift
            for kb in cutlass.range_constexpr(2):
                if cutlass.const_expr(grouped_rp2):
                    u_phys = (Int32(kb * 2) + (c >> Int32(1))) ^ (q & Int32(3))
                else:
                    u_phys = Int32(kb * 2) + (c >> Int32(1)) ^ q
                    if cutlass.const_expr(self.p8_a_swizzle_rotate):
                        u_phys = Int32(kb * 2) + (c >> Int32(1)) ^ (
                            (q & Int32(3)) << Int32(1) | q >> Int32(2)
                        )
                    if cutlass.const_expr(bcast_a):
                        u_phys = Int32(kb * 2) + (c >> Int32(1))
                a_frag = cute.make_rmem_tensor((self.mma_m_blocks, 4), Uint32)
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    if cutlass.const_expr(grouped_rp2):
                        a_lo = (
                            a_base
                            + Int32(blk * 16 * 64)
                            + (q << Int32(6))
                            + (u_phys << Int32(4))
                            + ((c & Int32(1)) << Int32(3))
                        )
                        a0, a2 = ld_shared_v2_u32(a_lo)
                        a1, a3 = ld_shared_v2_u32(a_lo + Int32(512))
                    else:
                        a_lo = (
                            a_base
                            + Int32(blk * 16 * 128)
                            + (q << Int32(7))
                            + (u_phys << Int32(4))
                            + ((c & Int32(1)) << Int32(3))
                        )
                        if cutlass.const_expr(bcast_a):
                            a_lo = (
                                a_base
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                        a0, a2 = ld_shared_v2_u32(a_lo)
                        if cutlass.const_expr(bcast_a):
                            a1, a3 = (a0, a2)
                            if cutlass.const_expr(
                                getattr(self, "p8_input_rowpack", False)
                            ):
                                a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 128))
                        else:
                            a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 128))
                    a_frag[blk, 0] = a0
                    a_frag[blk, 1] = a1
                    a_frag[blk, 2] = a2
                    a_frag[blk, 3] = a3
                if cutlass.const_expr(
                    self.p8_n8_per_warp == 4
                    and self.mma_m_blocks == 1
                    and self.trellis_scaled
                ):
                    tr_n16_0 = warp_idx * Int32(2)
                    tr_n16_1 = tr_n16_0 + Int32(1)
                    own_off = (c >> Int32(1)) * Int32(8 * int(rate_tile_u32))
                    send_off = Int32(8 * int(rate_tile_u32)) - own_off
                    tr_base_0 = (Int32(kb * 16) + tr_n16_0) * Int32(int(rate_tile_u32))
                    tr_base_1 = (Int32(kb * 16) + tr_n16_1) * Int32(int(rate_tile_u32))
                    tr_b0_0 = tr_base_0 + own_off
                    tr_b1_0 = tr_base_0 + send_off
                    tr_b0_1 = tr_base_1 + own_off
                    tr_b1_1 = tr_base_1 + send_off
                    gsfb0_0 = gsfb_r[0]
                    gsfb1_0 = gsfb_r[1]
                    gsfb0_1 = gsfb_r[2]
                    gsfb1_1 = gsfb_r[3]
                    usfb0_0 = usfb_r[0]
                    usfb1_0 = usfb_r[1]
                    usfb0_1 = usfb_r[2]
                    usfb1_1 = usfb_r[3]
                    # Stage 1: batch th=0 gate + up SMEM loads together to hide MIO latency.
                    ga0_0, gb0_0, ga1_0, gb1_0 = w4a8_trellis_prefetch_pair_u32(
                        gate_b_base, tr_b0_0, tr_b1_0, tr_ia, tr_ib
                    )
                    ua0_0, ub0_0, ua1_0, ub1_0 = w4a8_trellis_prefetch_pair_u32(
                        up_b_base, tr_b0_0, tr_b1_0, tr_ia, tr_ib
                    )
                    # Decode gate(th=0) and issue QMMA while prefetching gate(th=1).
                    if cutlass.const_expr(
                        str(self.trellis_alphabet) == "e2m1"
                        or (
                            str(self.trellis_alphabet) == "hybrid"
                            and int(rate_code_const) != 3
                        )
                    ):
                        g_lo0, g_lo1, g_hi0, g_hi1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
                                ga0_0,
                                gb0_0,
                                ga1_0,
                                gb1_0,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                            )
                        )
                        gf0 = gate_acc[0][0]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            gf0[0],
                            gf0[1],
                            gf0[2],
                            gf0[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_lo0,
                            g_lo1,
                            asc[0],
                            gsfb0_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf0[0], gf0[1], gf0[2], gf0[3] = g0, g1, g2, g3
                        gf1 = gate_acc[0][1]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            gf1[0],
                            gf1[1],
                            gf1[2],
                            gf1[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_hi0,
                            g_hi1,
                            asc[0],
                            gsfb1_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf1[0], gf1[1], gf1[2], gf1[3] = g0, g1, g2, g3
                        ga0_1, gb0_1, ga1_1, gb1_1 = w4a8_trellis_prefetch_pair_u32(
                            gate_b_base, tr_b0_1, tr_b1_1, tr_ia, tr_ib
                        )
                        u_lo0, u_lo1, u_hi0, u_hi1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
                                ua0_0,
                                ub0_0,
                                ua1_0,
                                ub1_0,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                            )
                        )
                        uf0 = up_acc[0][0]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            uf0[0],
                            uf0[1],
                            uf0[2],
                            uf0[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_lo0,
                            u_lo1,
                            asc[0],
                            usfb0_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf0[0], uf0[1], uf0[2], uf0[3] = u0, u1, u2, u3
                        uf1 = up_acc[0][1]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            uf1[0],
                            uf1[1],
                            uf1[2],
                            uf1[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_hi0,
                            u_hi1,
                            asc[0],
                            usfb1_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf1[0], uf1[1], uf1[2], uf1[3] = u0, u1, u2, u3
                        ua0_1, ub0_1, ua1_1, ub1_1 = w4a8_trellis_prefetch_pair_u32(
                            up_b_base, tr_b0_1, tr_b1_1, tr_ia, tr_ib
                        )
                        g_lo0_1, g_lo1_1, g_hi0_1, g_hi1_1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
                                ga0_1,
                                gb0_1,
                                ga1_1,
                                gb1_1,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                            )
                        )
                        gf2 = gate_acc[0][2]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            gf2[0],
                            gf2[1],
                            gf2[2],
                            gf2[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_lo0_1,
                            g_lo1_1,
                            asc[0],
                            gsfb0_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf2[0], gf2[1], gf2[2], gf2[3] = g0, g1, g2, g3
                        gf3 = gate_acc[0][3]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            gf3[0],
                            gf3[1],
                            gf3[2],
                            gf3[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_hi0_1,
                            g_hi1_1,
                            asc[0],
                            gsfb1_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf3[0], gf3[1], gf3[2], gf3[3] = g0, g1, g2, g3
                        u_lo0_1, u_lo1_1, u_hi0_1, u_hi1_1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
                                ua0_1,
                                ub0_1,
                                ua1_1,
                                ub1_1,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                            )
                        )
                        uf2 = up_acc[0][2]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            uf2[0],
                            uf2[1],
                            uf2[2],
                            uf2[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_lo0_1,
                            u_lo1_1,
                            asc[0],
                            usfb0_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf2[0], uf2[1], uf2[2], uf2[3] = u0, u1, u2, u3
                        uf3 = up_acc[0][3]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            uf3[0],
                            uf3[1],
                            uf3[2],
                            uf3[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_hi0_1,
                            u_hi1_1,
                            asc[0],
                            usfb1_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf3[0], uf3[1], uf3[2], uf3[3] = u0, u1, u2, u3
                    else:
                        g_lo0, g_lo1, g_hi0, g_hi1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate(
                                ga0_0,
                                gb0_0,
                                ga1_0,
                                gb1_0,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                                alphabet=self.trellis_alphabet,
                            )
                        )
                        gf0 = gate_acc[0][0]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            gf0[0],
                            gf0[1],
                            gf0[2],
                            gf0[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_lo0,
                            g_lo1,
                            asc[0],
                            gsfb0_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf0[0], gf0[1], gf0[2], gf0[3] = g0, g1, g2, g3
                        gf1 = gate_acc[0][1]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            gf1[0],
                            gf1[1],
                            gf1[2],
                            gf1[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_hi0,
                            g_hi1,
                            asc[0],
                            gsfb1_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf1[0], gf1[1], gf1[2], gf1[3] = g0, g1, g2, g3
                        ga0_1, gb0_1, ga1_1, gb1_1 = w4a8_trellis_prefetch_pair_u32(
                            gate_b_base, tr_b0_1, tr_b1_1, tr_ia, tr_ib
                        )
                        u_lo0, u_lo1, u_hi0, u_hi1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate(
                                ua0_0,
                                ub0_0,
                                ua1_0,
                                ub1_0,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                                alphabet=self.trellis_alphabet,
                            )
                        )
                        uf0 = up_acc[0][0]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            uf0[0],
                            uf0[1],
                            uf0[2],
                            uf0[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_lo0,
                            u_lo1,
                            asc[0],
                            usfb0_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf0[0], uf0[1], uf0[2], uf0[3] = u0, u1, u2, u3
                        uf1 = up_acc[0][1]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            uf1[0],
                            uf1[1],
                            uf1[2],
                            uf1[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_hi0,
                            u_hi1,
                            asc[0],
                            usfb1_0,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf1[0], uf1[1], uf1[2], uf1[3] = u0, u1, u2, u3
                        ua0_1, ub0_1, ua1_1, ub1_1 = w4a8_trellis_prefetch_pair_u32(
                            up_b_base, tr_b0_1, tr_b1_1, tr_ia, tr_ib
                        )
                        g_lo0_1, g_lo1_1, g_hi0_1, g_hi1_1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate(
                                ga0_1,
                                gb0_1,
                                ga1_1,
                                gb1_1,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                                alphabet=self.trellis_alphabet,
                            )
                        )
                        gf2 = gate_acc[0][2]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            gf2[0],
                            gf2[1],
                            gf2[2],
                            gf2[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_lo0_1,
                            g_lo1_1,
                            asc[0],
                            gsfb0_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf2[0], gf2[1], gf2[2], gf2[3] = g0, g1, g2, g3
                        gf3 = gate_acc[0][3]
                        g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            gf3[0],
                            gf3[1],
                            gf3[2],
                            gf3[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            g_hi0_1,
                            g_hi1_1,
                            asc[0],
                            gsfb1_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        gf3[0], gf3[1], gf3[2], gf3[3] = g0, g1, g2, g3
                        u_lo0_1, u_lo1_1, u_hi0_1, u_hi1_1 = (
                            w4a8_trellis_decode_prefetched_fixed_rate(
                                ua0_1,
                                ub0_1,
                                ua1_1,
                                ub1_1,
                                lane,
                                tr_s2,
                                tr_s2_b,
                                tr_from_hi,
                                rate_code_const,
                                alphabet=self.trellis_alphabet,
                            )
                        )
                        uf2 = up_acc[0][2]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            uf2[0],
                            uf2[1],
                            uf2[2],
                            uf2[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_lo0_1,
                            u_lo1_1,
                            asc[0],
                            usfb0_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf2[0], uf2[1], uf2[2], uf2[3] = u0, u1, u2, u3
                        uf3 = up_acc[0][3]
                        u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                            uf3[0],
                            uf3[1],
                            uf3[2],
                            uf3[3],
                            a_frag[0, 0],
                            a_frag[0, 1],
                            a_frag[0, 2],
                            a_frag[0, 3],
                            u_hi0_1,
                            u_hi1_1,
                            asc[0],
                            usfb1_1,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        uf3[0], uf3[1], uf3[2], uf3[3] = u0, u1, u2, u3
                else:
                    own_off = (c >> Int32(1)) * Int32(8 * int(rate_tile_u32))
                    send_off = Int32(8 * int(rate_tile_u32)) - own_off
                    for th in cutlass.range_constexpr(self.p8_n8_per_warp // 2):
                        tr_n16 = warp_idx * Int32(self.p8_n8_per_warp // 2) + Int32(th)
                        tr_base = (Int32(kb * 16) + tr_n16) * Int32(int(rate_tile_u32))
                        tr_b0 = tr_base + own_off
                        tr_b1 = tr_base + send_off
                        ga0, gb0, ga1, gb1 = w4a8_trellis_prefetch_pair_u32(
                            gate_b_base, tr_b0, tr_b1, tr_ia, tr_ib
                        )
                        ua0, ub0, ua1, ub1 = w4a8_trellis_prefetch_pair_u32(
                            up_b_base, tr_b0, tr_b1, tr_ia, tr_ib
                        )
                        n8_0 = warp_idx * Int32(self.p8_n8_per_warp) + Int32(th * 2)
                        n8_1 = n8_0 + Int32(1)
                        if cutlass.const_expr(self.p8_n8_per_warp == 4):
                            gsfb0 = gsfb_r[th * 2]
                            gsfb1 = gsfb_r[th * 2 + 1]
                            usfb0 = usfb_r[th * 2]
                            usfb1 = usfb_r[th * 2 + 1]
                        else:
                            gsfb0 = Uint32(2139062143)
                            gsfb1 = Uint32(2139062143)
                            usfb0 = Uint32(2139062143)
                            usfb1 = Uint32(2139062143)
                            if cutlass.const_expr(self.trellis_scaled):
                                gsfb0 = (
                                    ld_shared_u32(
                                        gate_sfb_base
                                        + (n8_0 * Int32(8) + q << Int32(2))
                                    )
                                    >> scale_shift
                                )
                                gsfb1 = (
                                    ld_shared_u32(
                                        gate_sfb_base
                                        + (n8_1 * Int32(8) + q << Int32(2))
                                    )
                                    >> scale_shift
                                )
                                usfb0 = (
                                    ld_shared_u32(
                                        up_sfb_base + (n8_0 * Int32(8) + q << Int32(2))
                                    )
                                    >> scale_shift
                                )
                                usfb1 = (
                                    ld_shared_u32(
                                        up_sfb_base + (n8_1 * Int32(8) + q << Int32(2))
                                    )
                                    >> scale_shift
                                )
                        if cutlass.const_expr(
                            str(self.trellis_alphabet) == "e2m1"
                            or (
                                str(self.trellis_alphabet) == "hybrid"
                                and int(rate_code_const) != 3
                            )
                        ):
                            g_lo0, g_lo1, g_hi0, g_hi1 = (
                                w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
                                    ga0,
                                    gb0,
                                    ga1,
                                    gb1,
                                    lane,
                                    tr_s2,
                                    tr_s2_b,
                                    tr_from_hi,
                                    rate_code_const,
                                )
                            )
                            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                                gf0 = gate_acc[blk][th * 2]
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    gf0[0],
                                    gf0[1],
                                    gf0[2],
                                    gf0[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    g_lo0,
                                    g_lo1,
                                    asc[blk],
                                    gsfb0,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                gf0[0], gf0[1], gf0[2], gf0[3] = g0, g1, g2, g3
                                gf1 = gate_acc[blk][th * 2 + 1]
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    gf1[0],
                                    gf1[1],
                                    gf1[2],
                                    gf1[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    g_hi0,
                                    g_hi1,
                                    asc[blk],
                                    gsfb1,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                gf1[0], gf1[1], gf1[2], gf1[3] = g0, g1, g2, g3
                            u_lo0, u_lo1, u_hi0, u_hi1 = (
                                w4a8_trellis_decode_prefetched_fixed_rate_e2m1(
                                    ua0,
                                    ub0,
                                    ua1,
                                    ub1,
                                    lane,
                                    tr_s2,
                                    tr_s2_b,
                                    tr_from_hi,
                                    rate_code_const,
                                )
                            )
                            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                                uf0 = up_acc[blk][th * 2]
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    uf0[0],
                                    uf0[1],
                                    uf0[2],
                                    uf0[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    u_lo0,
                                    u_lo1,
                                    asc[blk],
                                    usfb0,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                uf0[0], uf0[1], uf0[2], uf0[3] = u0, u1, u2, u3
                                uf1 = up_acc[blk][th * 2 + 1]
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    uf1[0],
                                    uf1[1],
                                    uf1[2],
                                    uf1[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    u_hi0,
                                    u_hi1,
                                    asc[blk],
                                    usfb1,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                uf1[0], uf1[1], uf1[2], uf1[3] = u0, u1, u2, u3
                        else:
                            g_lo0, g_lo1, g_hi0, g_hi1 = (
                                w4a8_trellis_decode_prefetched_fixed_rate(
                                    ga0,
                                    gb0,
                                    ga1,
                                    gb1,
                                    lane,
                                    tr_s2,
                                    tr_s2_b,
                                    tr_from_hi,
                                    rate_code_const,
                                    alphabet=self.trellis_alphabet,
                                )
                            )
                            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                                gf0 = gate_acc[blk][th * 2]
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    gf0[0],
                                    gf0[1],
                                    gf0[2],
                                    gf0[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    g_lo0,
                                    g_lo1,
                                    asc[blk],
                                    gsfb0,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                gf0[0], gf0[1], gf0[2], gf0[3] = g0, g1, g2, g3
                                gf1 = gate_acc[blk][th * 2 + 1]
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    gf1[0],
                                    gf1[1],
                                    gf1[2],
                                    gf1[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    g_hi0,
                                    g_hi1,
                                    asc[blk],
                                    gsfb1,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                gf1[0], gf1[1], gf1[2], gf1[3] = g0, g1, g2, g3
                            u_lo0, u_lo1, u_hi0, u_hi1 = (
                                w4a8_trellis_decode_prefetched_fixed_rate(
                                    ua0,
                                    ub0,
                                    ua1,
                                    ub1,
                                    lane,
                                    tr_s2,
                                    tr_s2_b,
                                    tr_from_hi,
                                    rate_code_const,
                                    alphabet=self.trellis_alphabet,
                                )
                            )
                            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                                uf0 = up_acc[blk][th * 2]
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    uf0[0],
                                    uf0[1],
                                    uf0[2],
                                    uf0[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    u_lo0,
                                    u_lo1,
                                    asc[blk],
                                    usfb0,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                uf0[0], uf0[1], uf0[2], uf0[3] = u0, u1, u2, u3
                                uf1 = up_acc[blk][th * 2 + 1]
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    uf1[0],
                                    uf1[1],
                                    uf1[2],
                                    uf1[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    u_hi0,
                                    u_hi1,
                                    asc[blk],
                                    usfb1,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                                uf1[0], uf1[1], uf1[2], uf1[3] = u0, u1, u2, u3
            if cutlass.const_expr(eff_stages == 3):
                cute.arch.cp_async_wait_group(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                stage += Int32(1)
                if stage == Int32(3):
                    stage = Int32(0)
            else:
                stage ^= Int32(1)
            cute.arch.sync_threads()
            local_step += Int32(1)
        cute.arch.cp_async_wait_group(0)

    @cute.jit
    def _activated_value(self, gate, up, alpha_value):
        # Match dynamic.py _gated_activation_value, including comparisons and
        # the post-activation BF16 store in _run_task.
        gate = alpha_value * gate
        up = alpha_value * up
        if gate > cutlass.Float32(10.0):
            gate = cutlass.Float32(10.0)
        if up > cutlass.Float32(10.0):
            up = cutlass.Float32(10.0)
        if up < cutlass.Float32(-10.0):
            up = cutlass.Float32(-10.0)
        sigmoid = cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=False)
        )
        return gate * sigmoid * up

    @cute.jit
    def _run_task(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        trellis_rotations: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        subtile: Int32,
        expert_rate: cute.Tensor | None = None,
        expert_base: cute.Tensor | None = None,
        task_valid_rows: cute.Tensor | None = None,
        base_task: Int32 = Int32(0),
        k_split: Int32 = Int32(0),
        split_k: Int32 = Int32(1),
        signal_pdl_before_epilogue: Int32 = Int32(0),
        partials_base: Int64 = Int64(65536),
    ):
        grouped_compact = bool(
            getattr(self, "p8_grouped_rp2", False)
            or getattr(self, "p8_grouped_1plane", False)
        )
        if cutlass.const_expr(grouped_compact):
            cached_payload_tokens = cute.make_rmem_tensor((1,), Int32)
            cached_payload_tokens[0] = Int32(0)
            cached_scale_token = Int32(0)
        else:
            cached_payload_tokens, cached_scale_token = self._cache_route_tokens(
                token_map, source_m_tile, m_half, valid_rows, tid
            )
        grouped_a_token = Int32(-1)
        if cutlass.const_expr(getattr(self, "p8_grouped_1plane", False)):
            tile_base = source_m_tile * Int32(self.source_tile_m)
            if tid < Int32(64):
                r_idx = tid >> Int32(2)
                if r_idx < valid_rows:
                    orig_r = token_map[tile_base + r_idx].to(Int32)
                    if cutlass.const_expr(self.num_topk == 8):
                        grouped_a_token = orig_r >> Int32(3)
                    else:
                        grouped_a_token = orig_r // Int32(self.num_topk)
            elif tid < Int32(80):
                r_idx = tid - Int32(64)
                if r_idx < valid_rows:
                    orig_r = token_map[tile_base + r_idx].to(Int32)
                    if cutlass.const_expr(self.num_topk == 8):
                        grouped_a_token = orig_r >> Int32(3)
                    else:
                        grouped_a_token = orig_r // Int32(self.num_topk)
        elif cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
            rp2_stride = Int32(int(getattr(self, "p8_input_rowpack_stride", 192)))
            tile_base = source_m_tile * Int32(16)
            if tid < Int32(64):
                r_idx = (tid & Int32(31)) >> Int32(2)
                if r_idx < valid_rows:
                    orig_r = token_map[tile_base + r_idx].to(Int32)
                    if cutlass.const_expr(self.num_topk == 8):
                        tok = orig_r >> Int32(3)
                    else:
                        tok = orig_r // Int32(self.num_topk)
                    if tid >= Int32(32):
                        tok = tok + rp2_stride
                    grouped_a_token = tok
            elif tid < Int32(80):
                r_idx = (tid - Int32(64)) & Int32(7)
                if r_idx < valid_rows:
                    orig_r = token_map[tile_base + r_idx].to(Int32)
                    if cutlass.const_expr(self.num_topk == 8):
                        tok = orig_r >> Int32(3)
                    else:
                        tok = orig_r // Int32(self.num_topk)
                    if tid >= Int32(72):
                        tok = tok + rp2_stride
                    grouped_a_token = tok
        warp_idx = warp_idx + subtile * Int32(self.num_warps)
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        rate_code = Int32(0)
        task_tile_u32 = Int32(max(1, self.trellis_tile_u32))
        task_gate_base = Int64(0)
        task_up_base = Int64(0)
        if cutlass.const_expr(self.w4a8_trellis):
            if cutlass.const_expr(getattr(self, "per_expert_rates", False)):
                rate_code = expert_rate[expert_idx].to(Int32)
                gate_table_index = Int32(2) * expert_idx
                task_gate_base = expert_base[gate_table_index].to(Int64)
                task_up_base = expert_base[gate_table_index + Int32(1)].to(Int64)
            elif cutlass.const_expr(self.trellis_operands_per_symbol == 2):
                staged_tile_u32 = Int32(self.trellis_tile_u32)
                tr_ia, tr_ib, tr_s2 = trellis128_pair_lane_geom(lane, 0, 4)
            else:
                staged_tile_u32 = Int32(self.trellis_tile_u32)
                tr_ia, tr_ib, tr_s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
            trellis_lut_addr = Int64(smem_base + Int32(self.trellis_lut_offset))
            if cutlass.const_expr(self.trellis_direct_lut):
                trellis_lut_addr = trellis_lut.iterator.toint()
        gate_acc = tuple(
            (
                tuple(
                    (
                        cute.make_rmem_tensor((4,), cutlass.Float32)
                        for _nt in range(self.p8_n8_per_warp)
                    )
                )
                for _blk in range(self.mma_m_blocks)
            )
        )
        up_acc = tuple(
            (
                tuple(
                    (
                        cute.make_rmem_tensor((4,), cutlass.Float32)
                        for _nt in range(self.p8_n8_per_warp)
                    )
                )
                for _blk in range(self.mma_m_blocks)
            )
        )
        for blk in cutlass.range_constexpr(self.mma_m_blocks):
            for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                gate_acc[blk][nt].fill(0.0)
                up_acc[blk][nt].fill(0.0)
        input_k64_tiles = input_k128_tiles * Int32(2)
        k_start = Int32(0)
        k_end = input_k64_tiles
        if cutlass.const_expr(self._split_k_supported()):
            slices_per_split = input_k64_tiles // split_k
            k_start = k_split * slices_per_split
            k_end = k_start + slices_per_split
        if cutlass.const_expr(
            self.w4a8_trellis and getattr(self, "per_expert_rates", False)
        ):
            if rate_code == Int32(0):
                self._run_k_loop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    cached_payload_tokens,
                    cached_scale_token,
                    grouped_a_token,
                    gate_acc,
                    up_acc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    expert_idx,
                    output_tile,
                    k_start,
                    k_end,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    subtile,
                    task_gate_base,
                    task_up_base,
                    0,
                    16,
                    valid_rows,
                )
            elif rate_code == Int32(1):
                self._run_k_loop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    cached_payload_tokens,
                    cached_scale_token,
                    grouped_a_token,
                    gate_acc,
                    up_acc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    expert_idx,
                    output_tile,
                    k_start,
                    k_end,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    subtile,
                    task_gate_base,
                    task_up_base,
                    1,
                    20,
                    valid_rows,
                )
            elif rate_code == Int32(2):
                self._run_k_loop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    cached_payload_tokens,
                    cached_scale_token,
                    grouped_a_token,
                    gate_acc,
                    up_acc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    expert_idx,
                    output_tile,
                    k_start,
                    k_end,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    subtile,
                    task_gate_base,
                    task_up_base,
                    2,
                    24,
                    valid_rows,
                )
            else:
                self._run_k_loop_fixed_rate(
                    packed_a_u32,
                    scale_storage,
                    w13_rp,
                    w13_sfb_rp,
                    cached_payload_tokens,
                    cached_scale_token,
                    grouped_a_token,
                    gate_acc,
                    up_acc,
                    smem_base,
                    tid,
                    warp_idx,
                    lane,
                    q,
                    c,
                    expert_idx,
                    output_tile,
                    k_start,
                    k_end,
                    input_k128_tiles,
                    intermediate_tiles,
                    packed_w13_tiles,
                    subtile,
                    task_gate_base,
                    task_up_base,
                    3,
                    32,
                    valid_rows,
                )
        else:
            self._stage_slice(
                packed_a_u32,
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                token_map,
                cached_payload_tokens,
                cached_scale_token,
                smem_base,
                tid,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                valid_rows,
                k_start,
                input_k128_tiles,
                intermediate_tiles,
                packed_w13_tiles,
                subtile,
                task_tile_u32,
                task_gate_base,
                task_up_base,
            )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(self.p8_pipeline_stages == 3):
                if k_start + Int32(1) < k_end:
                    self._stage_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_rp,
                        w13_sfb_rp,
                        token_map,
                        cached_payload_tokens,
                        cached_scale_token,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        valid_rows,
                        k_start + Int32(1),
                        input_k128_tiles,
                        intermediate_tiles,
                        packed_w13_tiles,
                        subtile,
                        task_tile_u32,
                        task_gate_base,
                        task_up_base,
                    )
                cute.arch.cp_async_commit_group()
            k64_slice = k_start
            while k64_slice < k_end:
                stage = k64_slice % Int32(self.p8_pipeline_stages)
                stage_base = smem_base + stage * Int32(self.stage_bytes)
                a_base = stage_base + Int32(self.a_offset)
                sfa_base = stage_base + Int32(self.sfa_offset)
                gate_b_base = stage_base + Int32(self.gate_b_offset)
                up_b_base = stage_base + Int32(self.up_b_offset)
                gate_sfb_base = stage_base + Int32(self.gate_sfb_offset)
                up_sfb_base = stage_base + Int32(self.up_sfb_offset)
                next_slice = k64_slice + Int32(self.p8_pipeline_stages - 1)
                if next_slice < k_end:
                    self._stage_slice(
                        packed_a_u32,
                        scale_storage,
                        w13_rp,
                        w13_sfb_rp,
                        token_map,
                        cached_payload_tokens,
                        cached_scale_token,
                        smem_base,
                        tid,
                        source_m_tile,
                        m_half,
                        expert_idx,
                        output_tile,
                        valid_rows,
                        next_slice,
                        input_k128_tiles,
                        intermediate_tiles,
                        packed_w13_tiles,
                        subtile,
                        task_tile_u32,
                        task_gate_base,
                        task_up_base,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(self.p8_pipeline_stages - 1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                if cutlass.const_expr(self.csf_inline):
                    k128_cur = k64_slice >> Int32(1)
                    cg_csf = Int32(self.csf_reader.plane.storage.column_groups)
                    if warp_idx == Int32(0):
                        gate_grp = (
                            Int32(self.csf_reader.plane.storage.groups)
                            + output_tile * cg_csf
                            + k128_cur
                        )
                        self.csf_reader.expand_compressed(
                            w13_sfb_rp.iterator,
                            gate_grp,
                            cute.make_ptr(
                                cutlass.Uint8,
                                gate_sfb_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            lane,
                        )
                    elif warp_idx == Int32(1):
                        up_grp = output_tile * cg_csf + k128_cur
                        self.csf_reader.expand_compressed(
                            w13_sfb_rp.iterator,
                            up_grp,
                            cute.make_ptr(
                                cutlass.Uint8,
                                up_sfb_base,
                                cute.AddressSpace.smem,
                                assumed_align=16,
                            ),
                            lane,
                        )
                    cute.arch.sync_threads()
                scale_shift = Uint32(k64_slice & Int32(1)) * Uint32(16)
                asc = cute.make_rmem_tensor((self.mma_m_blocks,), Uint32)
                for blk in cutlass.range_constexpr(self.mma_m_blocks):
                    sf_row = Int32(blk * 16) + q + ((lane & Int32(1)) << Int32(3))
                    if cutlass.const_expr(self.p8_broadcast_a):
                        sf_row = Int32(0)
                    if cutlass.const_expr(getattr(self, "p8_input_rowpack", False)):
                        sf_row = (lane & Int32(1)) << Int32(
                            3
                        )  # odd lanes feed rows q+8 = x_lo's scale
                    asc[blk] = (
                        ld_shared_u32(sfa_base + (sf_row << Int32(2))) >> scale_shift
                    )
                for kb in cutlass.range_constexpr(2):
                    u_phys = Int32(kb * 2) + (c >> Int32(1)) ^ q
                    if cutlass.const_expr(self.p8_a_swizzle_rotate):
                        u_phys = Int32(kb * 2) + (c >> Int32(1)) ^ (
                            (q & Int32(3)) << Int32(1) | q >> Int32(2)
                        )
                    if cutlass.const_expr(self.p8_broadcast_a):
                        u_phys = Int32(kb * 2) + (c >> Int32(1))
                    a_frag = cute.make_rmem_tensor((self.mma_m_blocks, 4), Uint32)
                    for blk in cutlass.range_constexpr(self.mma_m_blocks):
                        a_lo = (
                            a_base
                            + Int32(blk * 16 * 128)
                            + (q << Int32(7))
                            + (u_phys << Int32(4))
                            + ((c & Int32(1)) << Int32(3))
                        )
                        if cutlass.const_expr(self.p8_broadcast_a):
                            a_lo = (
                                a_base
                                + (u_phys << Int32(4))
                                + ((c & Int32(1)) << Int32(3))
                            )
                        a0, a2 = ld_shared_v2_u32(a_lo)
                        if cutlass.const_expr(self.p8_broadcast_a):
                            a1, a3 = (a0, a2)
                            if cutlass.const_expr(
                                getattr(self, "p8_input_rowpack", False)
                            ):
                                a1, a3 = ld_shared_v2_u32(
                                    a_lo + Int32(8 * 128)
                                )  # rows q+8 = staged x_lo row 8
                        else:
                            a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 128))
                        a_frag[blk, 0] = a0
                        a_frag[blk, 1] = a1
                        a_frag[blk, 2] = a2
                        a_frag[blk, 3] = a3
                    gate_b0 = cute.make_rmem_tensor((self.p8_n8_per_warp,), Uint32)
                    gate_b1 = cute.make_rmem_tensor((self.p8_n8_per_warp,), Uint32)
                    up_b0 = cute.make_rmem_tensor((self.p8_n8_per_warp,), Uint32)
                    up_b1 = cute.make_rmem_tensor((self.p8_n8_per_warp,), Uint32)
                    if cutlass.const_expr(self.w4a8_trellis):
                        for th in cutlass.range_constexpr(self.p8_n8_per_warp // 2):
                            tr_n16 = warp_idx * Int32(self.p8_n8_per_warp // 2) + Int32(
                                th
                            )
                            tr_b0 = (Int32(kb * 16) + tr_n16) * staged_tile_u32
                            g_lo0, g_lo1, g_hi0, g_hi1 = (
                                w4a8_trellis_pair_words_rate_dispatch(
                                    gate_b_base,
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
                            u_lo0, u_lo1, u_hi0, u_hi1 = (
                                w4a8_trellis_pair_words_rate_dispatch(
                                    up_b_base,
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
                            gate_b0[th * 2] = g_lo0
                            gate_b1[th * 2] = g_lo1
                            gate_b0[th * 2 + 1] = g_hi0
                            gate_b1[th * 2 + 1] = g_hi1
                            up_b0[th * 2] = u_lo0
                            up_b1[th * 2] = u_lo1
                            up_b0[th * 2 + 1] = u_hi0
                            up_b1[th * 2 + 1] = u_hi1
                    else:
                        gw0, gw1, gw2, gw3 = ld_shared_v4_u32(
                            gate_b_base
                            + (
                                (Int32(kb * 4) + warp_idx) * Int32(32) + lane
                                << Int32(4)
                            )
                        )
                        uw0, uw1, uw2, uw3 = ld_shared_v4_u32(
                            up_b_base
                            + (
                                (Int32(kb * 4) + warp_idx) * Int32(32) + lane
                                << Int32(4)
                            )
                        )
                        gate_words = cute.make_rmem_tensor((4,), Uint32)
                        up_words = cute.make_rmem_tensor((4,), Uint32)
                        gate_words[0] = gw0
                        gate_words[1] = gw1
                        gate_words[2] = gw2
                        gate_words[3] = gw3
                        up_words[0] = uw0
                        up_words[1] = uw1
                        up_words[2] = uw2
                        up_words[3] = uw3
                        for nt in cutlass.range_constexpr(4):
                            wb0, wb1 = e2m1x8_to_qmma_e2m1x8(gate_words[nt])
                            gate_b0[nt] = wb0
                            gate_b1[nt] = wb1
                            wb0, wb1 = e2m1x8_to_qmma_e2m1x8(up_words[nt])
                            up_b0[nt] = wb0
                            up_b1[nt] = wb1
                    for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                        n8 = warp_idx * Int32(self.p8_n8_per_warp) + Int32(nt)
                        gb0 = gate_b0[nt]
                        gb1 = gate_b1[nt]
                        ub0 = up_b0[nt]
                        ub1 = up_b1[nt]
                        gate_sfb = Uint32(2139062143)
                        up_sfb = Uint32(2139062143)
                        if cutlass.const_expr(
                            not self.w4a8_trellis or self.trellis_scaled
                        ):
                            gate_sfb = (
                                ld_shared_u32(
                                    gate_sfb_base + (n8 * Int32(8) + q << Int32(2))
                                )
                                >> scale_shift
                            )
                            up_sfb = (
                                ld_shared_u32(
                                    up_sfb_base + (n8 * Int32(8) + q << Int32(2))
                                )
                                >> scale_shift
                            )
                        for blk in cutlass.range_constexpr(self.mma_m_blocks):
                            gate_fragment = gate_acc[blk][nt]
                            if cutlass.const_expr(self.w4a8_trellis):
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    gate_fragment[0],
                                    gate_fragment[1],
                                    gate_fragment[2],
                                    gate_fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    gb0,
                                    gb1,
                                    asc[blk],
                                    gate_sfb,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            else:
                                g0, g1, g2, g3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    gate_fragment[0],
                                    gate_fragment[1],
                                    gate_fragment[2],
                                    gate_fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    gb0,
                                    gb1,
                                    asc[blk],
                                    gate_sfb,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            gate_fragment[0] = g0
                            gate_fragment[1] = g1
                            gate_fragment[2] = g2
                            gate_fragment[3] = g3
                            up_fragment = up_acc[blk][nt]
                            if cutlass.const_expr(self.w4a8_trellis):
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e4m3(
                                    up_fragment[0],
                                    up_fragment[1],
                                    up_fragment[2],
                                    up_fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    ub0,
                                    ub1,
                                    asc[blk],
                                    up_sfb,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            else:
                                u0, u1, u2, u3 = mxfp8_mma_m16n8k32_f32_e2m1(
                                    up_fragment[0],
                                    up_fragment[1],
                                    up_fragment[2],
                                    up_fragment[3],
                                    a_frag[blk, 0],
                                    a_frag[blk, 1],
                                    a_frag[blk, 2],
                                    a_frag[blk, 3],
                                    ub0,
                                    ub1,
                                    asc[blk],
                                    up_sfb,
                                    bid_a=kb,
                                    bid_b=kb,
                                )
                            up_fragment[0] = u0
                            up_fragment[1] = u1
                            up_fragment[2] = u2
                            up_fragment[3] = u3
                cute.arch.sync_threads()
                k64_slice += Int32(1)
        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            if signal_pdl_before_epilogue != Int32(0):
                cute.arch.griddepcontrol_launch_dependents()
        col_base = warp_idx * Int32(8 * self.p8_n8_per_warp) + (c << Int32(1))
        run_epilogue = Int32(1)
        if cutlass.const_expr(self._split_k_supported()):
            if split_k > Int32(1):
                if cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                    if q < valid_rows:
                        orig_route = token_map[source_m_tile * Int32(16) + q].to(Int32)
                        route_base_task = orig_route * intermediate_tiles + output_tile
                        slot_byte_base = partials_base + (
                            Int64(route_base_task) * Int64(split_k) + Int64(k_split)
                        ) * Int64(1024)
                        for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                            col = col_base + Int32(nt * 8)
                            gf = gate_acc[0][nt]
                            uf = up_acc[0][nt]
                            g0 = gf[0] + gf[2]
                            g1 = gf[1] + gf[3]
                            u0 = uf[0] + uf[2]
                            u1 = uf[1] + uf[3]
                            _p8_st_global_cg_v2_f32(
                                get_ptr_as_int64(
                                    scale_storage,
                                    slot_byte_base + Int64(col * Int32(4)),
                                ),
                                g0,
                                g1,
                            )
                            _p8_st_global_cg_v2_f32(
                                get_ptr_as_int64(
                                    scale_storage,
                                    slot_byte_base + Int64(512) + Int64(col * Int32(4)),
                                ),
                                u0,
                                u1,
                            )
                else:
                    slot_byte_base = partials_base + (
                        Int64(base_task) * Int64(split_k) + Int64(k_split)
                    ) * Int64(1024)
                    if q == Int32(0):
                        for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                            col = col_base + Int32(nt * 8)
                            gf = gate_acc[0][nt]
                            uf = up_acc[0][nt]
                            g0 = gf[0] + gf[2]
                            g1 = gf[1] + gf[3]
                            u0 = uf[0] + uf[2]
                            u1 = uf[1] + uf[3]
                            _p8_st_global_cg_v2_f32(
                                get_ptr_as_int64(
                                    scale_storage,
                                    slot_byte_base + Int64(col * Int32(4)),
                                ),
                                g0,
                                g1,
                            )
                            _p8_st_global_cg_v2_f32(
                                get_ptr_as_int64(
                                    scale_storage,
                                    slot_byte_base + Int64(512) + Int64(col * Int32(4)),
                                ),
                                u0,
                                u1,
                            )
                cute.arch.sync_threads()
                _p8_fence_acq_rel_gpu()
                if tid == Int32(0):
                    prev = _p8_atomic_add_acq_rel_gpu_i32(
                        get_ptr_as_int64(task_valid_rows, base_task), Int32(1)
                    )
                    st_shared_u32(smem_base, Uint32(prev))
                cute.arch.sync_threads()
                arrived = Int32(ld_shared_u32(smem_base))
                if arrived == split_k - Int32(1):
                    if tid == Int32(0):
                        task_valid_rows[base_task] = Int32(0)
                    if cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                        if q < valid_rows:
                            orig_route = token_map[source_m_tile * Int32(16) + q].to(
                                Int32
                            )
                            route_base_task = (
                                orig_route * intermediate_tiles + output_tile
                            )
                            for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                                gate_acc[0][nt][0] = cutlass.Float32(0.0)
                                gate_acc[0][nt][1] = cutlass.Float32(0.0)
                                gate_acc[0][nt][2] = cutlass.Float32(0.0)
                                gate_acc[0][nt][3] = cutlass.Float32(0.0)
                                up_acc[0][nt][0] = cutlass.Float32(0.0)
                                up_acc[0][nt][1] = cutlass.Float32(0.0)
                                up_acc[0][nt][2] = cutlass.Float32(0.0)
                                up_acc[0][nt][3] = cutlass.Float32(0.0)
                            task_slot_base = partials_base + (
                                Int64(route_base_task) * Int64(split_k)
                            ) * Int64(1024)
                            if split_k == Int32(10):
                                for s_idx in cutlass.range_constexpr(10):
                                    rd_base = task_slot_base + Int64(s_idx * 1024)
                                    for nt in cutlass.range_constexpr(
                                        self.p8_n8_per_warp
                                    ):
                                        col = col_base + Int32(nt * 8)
                                        rg0, rg1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base + Int64(col * Int32(4)),
                                            )
                                        )
                                        ru0, ru1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base
                                                + Int64(512)
                                                + Int64(col * Int32(4)),
                                            )
                                        )
                                        gate_acc[0][nt][0] = gate_acc[0][nt][0] + rg0
                                        gate_acc[0][nt][1] = gate_acc[0][nt][1] + rg1
                                        up_acc[0][nt][0] = up_acc[0][nt][0] + ru0
                                        up_acc[0][nt][1] = up_acc[0][nt][1] + ru1
                            elif split_k == Int32(8):
                                for s_idx in cutlass.range_constexpr(8):
                                    rd_base = task_slot_base + Int64(s_idx * 1024)
                                    for nt in cutlass.range_constexpr(
                                        self.p8_n8_per_warp
                                    ):
                                        col = col_base + Int32(nt * 8)
                                        rg0, rg1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base + Int64(col * Int32(4)),
                                            )
                                        )
                                        ru0, ru1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base
                                                + Int64(512)
                                                + Int64(col * Int32(4)),
                                            )
                                        )
                                        gate_acc[0][nt][0] = gate_acc[0][nt][0] + rg0
                                        gate_acc[0][nt][1] = gate_acc[0][nt][1] + rg1
                                        up_acc[0][nt][0] = up_acc[0][nt][0] + ru0
                                        up_acc[0][nt][1] = up_acc[0][nt][1] + ru1
                            elif split_k == Int32(5):
                                for s_idx in cutlass.range_constexpr(5):
                                    rd_base = task_slot_base + Int64(s_idx * 1024)
                                    for nt in cutlass.range_constexpr(
                                        self.p8_n8_per_warp
                                    ):
                                        col = col_base + Int32(nt * 8)
                                        rg0, rg1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base + Int64(col * Int32(4)),
                                            )
                                        )
                                        ru0, ru1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base
                                                + Int64(512)
                                                + Int64(col * Int32(4)),
                                            )
                                        )
                                        gate_acc[0][nt][0] = gate_acc[0][nt][0] + rg0
                                        gate_acc[0][nt][1] = gate_acc[0][nt][1] + rg1
                                        up_acc[0][nt][0] = up_acc[0][nt][0] + ru0
                                        up_acc[0][nt][1] = up_acc[0][nt][1] + ru1
                            elif split_k == Int32(4):
                                for s_idx in cutlass.range_constexpr(4):
                                    rd_base = task_slot_base + Int64(s_idx * 1024)
                                    for nt in cutlass.range_constexpr(
                                        self.p8_n8_per_warp
                                    ):
                                        col = col_base + Int32(nt * 8)
                                        rg0, rg1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base + Int64(col * Int32(4)),
                                            )
                                        )
                                        ru0, ru1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base
                                                + Int64(512)
                                                + Int64(col * Int32(4)),
                                            )
                                        )
                                        gate_acc[0][nt][0] = gate_acc[0][nt][0] + rg0
                                        gate_acc[0][nt][1] = gate_acc[0][nt][1] + rg1
                                        up_acc[0][nt][0] = up_acc[0][nt][0] + ru0
                                        up_acc[0][nt][1] = up_acc[0][nt][1] + ru1
                            else:
                                s_idx = Int32(0)
                                while s_idx < split_k:
                                    rd_base = task_slot_base + Int64(s_idx) * Int64(
                                        1024
                                    )
                                    for nt in cutlass.range_constexpr(
                                        self.p8_n8_per_warp
                                    ):
                                        col = col_base + Int32(nt * 8)
                                        rg0, rg1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base + Int64(col * Int32(4)),
                                            )
                                        )
                                        ru0, ru1 = _p8_ld_global_cg_v2_f32(
                                            get_ptr_as_int64(
                                                scale_storage,
                                                rd_base
                                                + Int64(512)
                                                + Int64(col * Int32(4)),
                                            )
                                        )
                                        gate_acc[0][nt][0] = gate_acc[0][nt][0] + rg0
                                        gate_acc[0][nt][1] = gate_acc[0][nt][1] + rg1
                                        up_acc[0][nt][0] = up_acc[0][nt][0] + ru0
                                        up_acc[0][nt][1] = up_acc[0][nt][1] + ru1
                                    s_idx += Int32(1)
                    else:
                        if q == Int32(0):
                            for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                                gate_acc[0][nt][0] = cutlass.Float32(0.0)
                                gate_acc[0][nt][1] = cutlass.Float32(0.0)
                                gate_acc[0][nt][2] = cutlass.Float32(0.0)
                                gate_acc[0][nt][3] = cutlass.Float32(0.0)
                                up_acc[0][nt][0] = cutlass.Float32(0.0)
                                up_acc[0][nt][1] = cutlass.Float32(0.0)
                                up_acc[0][nt][2] = cutlass.Float32(0.0)
                                up_acc[0][nt][3] = cutlass.Float32(0.0)
                            s_idx = Int32(0)
                            while s_idx < split_k:
                                rd_base = partials_base + (
                                    Int64(base_task) * Int64(split_k) + Int64(s_idx)
                                ) * Int64(1024)
                                for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
                                    col = col_base + Int32(nt * 8)
                                    rg0, rg1 = _p8_ld_global_cg_v2_f32(
                                        get_ptr_as_int64(
                                            scale_storage,
                                            rd_base + Int64(col * Int32(4)),
                                        )
                                    )
                                    ru0, ru1 = _p8_ld_global_cg_v2_f32(
                                        get_ptr_as_int64(
                                            scale_storage,
                                            rd_base
                                            + Int64(512)
                                            + Int64(col * Int32(4)),
                                        )
                                    )
                                    gate_acc[0][nt][0] = gate_acc[0][nt][0] + rg0
                                    gate_acc[0][nt][1] = gate_acc[0][nt][1] + rg1
                                    up_acc[0][nt][0] = up_acc[0][nt][0] + ru0
                                    up_acc[0][nt][1] = up_acc[0][nt][1] + ru1
                                s_idx += Int32(1)
                    cute.arch.sync_threads()
                else:
                    run_epilogue = Int32(0)
        if run_epilogue != Int32(0):
            self._run_epilogue(
                intermediate_u32,
                alpha,
                input_global_scale,
                trellis_rotations,
                gate_acc,
                up_acc,
                smem_base,
                tid,
                warp_idx,
                lane,
                q,
                c,
                col_base,
                source_m_tile,
                m_half,
                expert_idx,
                output_tile,
                valid_rows,
                rows_capacity,
                intermediate_tiles,
                subtile,
            )

    @cute.jit
    def _run_epilogue(
        self,
        intermediate_u32: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_rotations: cute.Tensor,
        gate_acc,
        up_acc,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        lane: Int32,
        q: Int32,
        c: Int32,
        col_base: Int32,
        source_m_tile: Int32,
        m_half: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        subtile: Int32,
    ):
        alpha_value = alpha[expert_idx].to(cutlass.Float32) * input_global_scale[
            expert_idx
        ].to(cutlass.Float32)
        epilogue_base = smem_base
        up_epilogue_base = epilogue_base + Int32(self.tile_m * self.tile_n * 2)
        full_output_base = up_epilogue_base + Int32(self.tile_m * self.tile_n * 2)
        for nt in cutlass.range_constexpr(self.p8_n8_per_warp):
            col = col_base + Int32(nt * 8)
            for blk in cutlass.range_constexpr(self.mma_m_blocks):
                gate_fragment = gate_acc[blk][nt]
                up_fragment = up_acc[blk][nt]
                row_lo = Int32(blk * 16) + q
                row_hi = row_lo + Int32(8)
                if cutlass.const_expr(getattr(self, "p8_input_rowpack", False)):
                    # D-x2-RP2: rows q+8 carry x_lo * W for the route in row q.
                    gate_fragment[0] = gate_fragment[0] + gate_fragment[2]
                    gate_fragment[1] = gate_fragment[1] + gate_fragment[3]
                    up_fragment[0] = up_fragment[0] + up_fragment[2]
                    up_fragment[1] = up_fragment[1] + up_fragment[3]
                if cutlass.const_expr(self.scale_sandwich):
                    if row_lo < valid_rows:
                        st_shared_u32(
                            epilogue_base
                            + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                            _p8_pack_f32x2_to_half2(
                                alpha_value * gate_fragment[0],
                                alpha_value * gate_fragment[1],
                            ),
                        )
                        st_shared_u32(
                            up_epilogue_base
                            + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                            _p8_pack_f32x2_to_half2(
                                alpha_value * up_fragment[0],
                                alpha_value * up_fragment[1],
                            ),
                        )
                    if cutlass.const_expr(not getattr(self, "p8_input_rowpack", False)):
                        if row_hi < valid_rows:
                            st_shared_u32(
                                epilogue_base
                                + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                                _p8_pack_f32x2_to_half2(
                                    alpha_value * gate_fragment[2],
                                    alpha_value * gate_fragment[3],
                                ),
                            )
                            st_shared_u32(
                                up_epilogue_base
                                + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                                _p8_pack_f32x2_to_half2(
                                    alpha_value * up_fragment[2],
                                    alpha_value * up_fragment[3],
                                ),
                            )
                else:
                    act0 = self._activated_value(
                        gate_fragment[0], up_fragment[0], alpha_value
                    )
                    act1 = self._activated_value(
                        gate_fragment[1], up_fragment[1], alpha_value
                    )
                    act2 = self._activated_value(
                        gate_fragment[2], up_fragment[2], alpha_value
                    )
                    act3 = self._activated_value(
                        gate_fragment[3], up_fragment[3], alpha_value
                    )
                    st_shared_u32(
                        epilogue_base + (row_lo * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(act0, act1),
                    )
                    st_shared_u32(
                        epilogue_base + (row_hi * Int32(self.tile_n) + col) * Int32(2),
                        pack_f32x2_to_bfloat2(act2, act3),
                    )
        cute.arch.sync_threads()
        if cutlass.const_expr(self.diagnostic_raw_fc1):
            capture_words_per_row = intermediate_tiles * Int32(32)
            if tid < Int32(64) and valid_rows > Int32(0):
                capture_row = source_m_tile * Int32(self.source_tile_m) + output_tile
                capture_base = capture_row * capture_words_per_row
                gate_pair = ld_shared_u32(epilogue_base + tid * Int32(4))
                up_pair = ld_shared_u32(up_epilogue_base + tid * Int32(4))
                intermediate_u32[capture_base + tid] = gate_pair
                intermediate_u32[capture_base + Int32(64) + tid] = up_pair
            if tid == Int32(0):
                trace_slot = source_m_tile * Int32(4) + output_tile
                trace_base = rows_capacity * capture_words_per_row
                trace_value = (
                    expert_idx & Int32(511)
                    | (source_m_tile & Int32(7)) << Int32(9)
                    | (output_tile & Int32(3)) << Int32(12)
                )
                intermediate_u32[trace_base + trace_slot] = trace_value
                intermediate_u32[
                    trace_base + Int32(256) + source_m_tile * Int32(8) + output_tile
                ] = Int32(self.p8_intermediate)
                atomic_add_global_i32(
                    get_ptr_as_int64(
                        intermediate_u32, trace_base + Int32(32) + trace_slot
                    ),
                    Int32(1),
                )
            cute.arch.sync_threads()
        if cutlass.const_expr(not self.diagnostic_raw_fc1):
            if cutlass.const_expr(self.full_coupled):
                epi_groups = (
                    self.owned_row_groups
                    if getattr(self, "p8_grouped_1plane", False)
                    else (
                        (2 if self.num_warps == 4 else 1)
                        if getattr(self, "p8_grouped_rp2", False)
                        else (
                            1
                            if self._use_fast_warp_rp2_epilogue()
                            else self.owned_row_groups
                        )
                    )
                )
                for row_group in cutlass.range_constexpr(epi_groups):
                    hrow = warp_idx + Int32(row_group * (16 // self.p8_n8_per_warp))
                    if hrow < valid_rows:
                        activated = cute.make_rmem_tensor((4,), cutlass.Float32)
                        for segment in cutlass.range_constexpr(2):
                            raw_idx = lane * Int32(4)
                            raw_values = cute.make_rmem_tensor((4,), cutlass.Float32)
                            for component in cutlass.range_constexpr(4):
                                index = raw_idx + Int32(component)
                                atom = index >> Int32(5)
                                within = index & Int32(31)
                                source_col = (
                                    Int32(segment * 64)
                                    + (atom >> Int32(1)) * Int32(32)
                                    + within
                                )
                                source_addr = epilogue_base + (
                                    hrow * Int32(128) + source_col
                                ) * Int32(2)
                                if atom & Int32(1) != Int32(0):
                                    source_addr = up_epilogue_base + (
                                        hrow * Int32(128) + source_col
                                    ) * Int32(2)
                                raw_values[component] = _p8_ld_shared_f16_to_f32(
                                    source_addr
                                )
                            p0, p1, p2, p3 = _w4a8_had128_quad(
                                raw_values[0],
                                raw_values[1],
                                raw_values[2],
                                raw_values[3],
                                lane,
                            )
                            first = raw_idx >> Int32(5) & Int32(1)
                            second = raw_idx + Int32(1) >> Int32(5) & Int32(1)
                            third = raw_idx + Int32(2) >> Int32(5) & Int32(1)
                            fourth = raw_idx + Int32(3) >> Int32(5) & Int32(1)
                            base_col = (
                                output_tile * Int32(128)
                                + Int32(segment * 64)
                                + (raw_idx >> Int32(6)) * Int32(32)
                                + (raw_idx & Int32(31))
                            )
                            p0 = self._scale_fc1_after_h128(
                                p0, trellis_rotations, expert_idx, base_col, first
                            )
                            p1 = self._scale_fc1_after_h128(
                                p1,
                                trellis_rotations,
                                expert_idx,
                                base_col + Int32(1),
                                second,
                            )
                            p2 = self._scale_fc1_after_h128(
                                p2,
                                trellis_rotations,
                                expert_idx,
                                base_col + Int32(2),
                                third,
                            )
                            p3 = self._scale_fc1_after_h128(
                                p3,
                                trellis_rotations,
                                expert_idx,
                                base_col + Int32(3),
                                fourth,
                            )
                            p0, p1, p2, p3 = _w4a8_had128_quad(p0, p1, p2, p3, lane)
                            pre_base = (
                                output_tile * Int32(256)
                                + Int32(segment * 128)
                                + raw_idx
                            )
                            p0 *= self._coupled_sign(trellis_rotations, pre_base)
                            p1 *= self._coupled_sign(
                                trellis_rotations, pre_base + Int32(1)
                            )
                            p2 *= self._coupled_sign(
                                trellis_rotations, pre_base + Int32(2)
                            )
                            p3 *= self._coupled_sign(
                                trellis_rotations, pre_base + Int32(3)
                            )
                            a0 = self._coupled_activation(p0, p1)
                            a1 = self._coupled_activation(p2, p3)
                            activation_col = Int32(segment * 64) + lane * Int32(2)
                            post_base = (
                                Int32(2 * self.p8_intermediate)
                                + output_tile * Int32(128)
                                + activation_col
                            )
                            a0 *= self._coupled_sign(trellis_rotations, post_base)
                            a1 *= self._coupled_sign(
                                trellis_rotations, post_base + Int32(1)
                            )
                            activated[segment * 2] = a0
                            activated[segment * 2 + 1] = a1
                        hcol = lane * Int32(4)
                        src0 = (lane & Int32(15)) << Int32(1)
                        src1 = src0 + Int32(1)
                        first0 = cute.arch.shuffle_sync(activated[0], src0)
                        first1 = cute.arch.shuffle_sync(activated[1], src0)
                        first2 = cute.arch.shuffle_sync(activated[0], src1)
                        first3 = cute.arch.shuffle_sync(activated[1], src1)
                        second0 = cute.arch.shuffle_sync(activated[2], src0)
                        second1 = cute.arch.shuffle_sync(activated[3], src0)
                        second2 = cute.arch.shuffle_sync(activated[2], src1)
                        second3 = cute.arch.shuffle_sync(activated[3], src1)
                        a0 = first0
                        a1 = first1
                        a2 = first2
                        a3 = first3
                        if lane >= Int32(16):
                            a0 = second0
                            a1 = second1
                            a2 = second2
                            a3 = second3
                        a0, a1, a2, a3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                        local_col = output_tile * Int32(128) + hcol
                        a0 *= trellis_rotations[
                            Int32(self.p8_hidden)
                            + expert_idx * Int32(3 * self.p8_intermediate)
                            + Int32(2 * self.p8_intermediate)
                            + local_col
                        ].to(cutlass.Float32)
                        a1 *= trellis_rotations[
                            Int32(self.p8_hidden)
                            + expert_idx * Int32(3 * self.p8_intermediate)
                            + Int32(2 * self.p8_intermediate)
                            + local_col
                            + Int32(1)
                        ].to(cutlass.Float32)
                        a2 *= trellis_rotations[
                            Int32(self.p8_hidden)
                            + expert_idx * Int32(3 * self.p8_intermediate)
                            + Int32(2 * self.p8_intermediate)
                            + local_col
                            + Int32(2)
                        ].to(cutlass.Float32)
                        a3 *= trellis_rotations[
                            Int32(self.p8_hidden)
                            + expert_idx * Int32(3 * self.p8_intermediate)
                            + Int32(2 * self.p8_intermediate)
                            + local_col
                            + Int32(3)
                        ].to(cutlass.Float32)
                        a0, a1, a2, a3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                        if cutlass.const_expr(self._use_fast_warp_rp2_epilogue()):
                            warp_scratch = full_output_base + warp_idx * Int32(512)
                            st_shared_f32(warp_scratch + hcol * Int32(4), a0)
                            st_shared_f32(warp_scratch + hcol * Int32(4) + Int32(4), a1)
                            st_shared_f32(warp_scratch + hcol * Int32(4) + Int32(8), a2)
                            st_shared_f32(
                                warp_scratch + hcol * Int32(4) + Int32(12), a3
                            )
                            cute.arch.sync_warp()
                            block = lane >> Int32(3)
                            word = lane & Int32(7)
                            values4 = cute.make_rmem_tensor((4,), cutlass.Float32)
                            block_max = cutlass.Float32(0.0)
                            for elem in cutlass.range_constexpr(4):
                                i = word * Int32(4) + Int32(elem)
                                pi = (
                                    (i & Int32(1))
                                    | ((i >> Int32(2)) & Int32(2))
                                    | ((i & Int32(4)) ^ ((i >> Int32(2)) & Int32(4)))
                                    | ((i & Int32(2)) << Int32(2))
                                    | (i & Int32(16))
                                )
                                val = ld_shared_f32(
                                    warp_scratch + (block * Int32(32) + pi) * Int32(4)
                                )
                                values4[elem] = val
                                mag = fabs_f32(val)
                                if mag > block_max:
                                    block_max = mag
                            cute.arch.sync_warp()
                            for offset in cutlass.range_constexpr(3):
                                other = cute.arch.shuffle_sync_bfly(
                                    block_max, offset=1 << offset
                                )
                                if other > block_max:
                                    block_max = other
                            rp_scale, scale_byte = pow2_ceil_ue8m0(
                                block_max * cutlass.Float32(1.0 / 448.0)
                            )
                            inv_scale = ue8m0_to_output_scale(scale_byte)
                            hi_payload = cvt_f32x4_to_e4m3x4(
                                values4[0] * inv_scale,
                                values4[1] * inv_scale,
                                values4[2] * inv_scale,
                                values4[3] * inv_scale,
                            )
                            dq0, dq1, dq2, dq3 = cvt_e4m3x4_to_f32x4(hi_payload)
                            lo0 = values4[0] - dq0 * rp_scale
                            lo1 = values4[1] - dq1 * rp_scale
                            lo2 = values4[2] - dq2 * rp_scale
                            lo3 = values4[3] - dq3 * rp_scale
                            rp_max = fabs_f32(lo0)
                            m1 = fabs_f32(lo1)
                            if m1 > rp_max:
                                rp_max = m1
                            m2 = fabs_f32(lo2)
                            if m2 > rp_max:
                                rp_max = m2
                            m3 = fabs_f32(lo3)
                            if m3 > rp_max:
                                rp_max = m3
                            for offset in cutlass.range_constexpr(3):
                                other = cute.arch.shuffle_sync_bfly(
                                    rp_max, offset=1 << offset
                                )
                                if other > rp_max:
                                    rp_max = other
                            _, rp_byte = pow2_ceil_ue8m0(
                                rp_max * cutlass.Float32(1.0 / 448.0)
                            )
                            rp_inv = ue8m0_to_output_scale(rp_byte)
                            lo_payload = cvt_f32x4_to_e4m3x4(
                                lo0 * rp_inv,
                                lo1 * rp_inv,
                                lo2 * rp_inv,
                                lo3 * rp_inv,
                            )
                            physical_row_base_f = source_m_tile * Int32(
                                self.source_tile_m
                            ) + m_half * Int32(self.tile_m)
                            words_per_row_f = intermediate_tiles * Int32(32)
                            dst_f = (
                                (physical_row_base_f + hrow) * words_per_row_f
                                + output_tile * Int32(32)
                                + lane
                            )
                            intermediate_u32[dst_f] = hi_payload
                            intermediate_u32[dst_f + Int32(8) * words_per_row_f] = (
                                lo_payload
                            )
                            hi_sb0 = cute.arch.shuffle_sync(
                                scale_byte, Int32(0)
                            ) & Uint32(0xFF)
                            hi_sb1 = cute.arch.shuffle_sync(
                                scale_byte, Int32(8)
                            ) & Uint32(0xFF)
                            hi_sb2 = cute.arch.shuffle_sync(
                                scale_byte, Int32(16)
                            ) & Uint32(0xFF)
                            hi_sb3 = cute.arch.shuffle_sync(
                                scale_byte, Int32(24)
                            ) & Uint32(0xFF)
                            lo_sb0 = cute.arch.shuffle_sync(rp_byte, Int32(0)) & Uint32(
                                0xFF
                            )
                            lo_sb1 = cute.arch.shuffle_sync(rp_byte, Int32(8)) & Uint32(
                                0xFF
                            )
                            lo_sb2 = cute.arch.shuffle_sync(
                                rp_byte, Int32(16)
                            ) & Uint32(0xFF)
                            lo_sb3 = cute.arch.shuffle_sync(
                                rp_byte, Int32(24)
                            ) & Uint32(0xFF)
                            if lane == Int32(0):
                                sf_word_idx = (
                                    rows_capacity * words_per_row_f
                                    + output_tile * rows_capacity
                                    + physical_row_base_f
                                    + hrow
                                )
                                intermediate_u32[sf_word_idx] = (
                                    hi_sb0
                                    | (hi_sb1 << Uint32(8))
                                    | (hi_sb2 << Uint32(16))
                                    | (hi_sb3 << Uint32(24))
                                )
                                intermediate_u32[sf_word_idx + Int32(8)] = (
                                    lo_sb0
                                    | (lo_sb1 << Uint32(8))
                                    | (lo_sb2 << Uint32(16))
                                    | (lo_sb3 << Uint32(24))
                                )
                        elif cutlass.const_expr(self._use_fast_warp_1plane_epilogue()):
                            warp_scratch = full_output_base + warp_idx * Int32(512)
                            st_shared_f32(warp_scratch + hcol * Int32(4), a0)
                            st_shared_f32(warp_scratch + hcol * Int32(4) + Int32(4), a1)
                            st_shared_f32(warp_scratch + hcol * Int32(4) + Int32(8), a2)
                            st_shared_f32(
                                warp_scratch + hcol * Int32(4) + Int32(12), a3
                            )
                            cute.arch.sync_warp()
                            block = lane >> Int32(3)
                            word = lane & Int32(7)
                            values4 = cute.make_rmem_tensor((4,), cutlass.Float32)
                            block_max = cutlass.Float32(0.0)
                            for elem in cutlass.range_constexpr(4):
                                i = word * Int32(4) + Int32(elem)
                                pi = (
                                    (i & Int32(1))
                                    | ((i >> Int32(2)) & Int32(2))
                                    | ((i & Int32(4)) ^ ((i >> Int32(2)) & Int32(4)))
                                    | ((i & Int32(2)) << Int32(2))
                                    | (i & Int32(16))
                                )
                                val = ld_shared_f32(
                                    warp_scratch + (block * Int32(32) + pi) * Int32(4)
                                )
                                values4[elem] = val
                                mag = fabs_f32(val)
                                if mag > block_max:
                                    block_max = mag
                            cute.arch.sync_warp()
                            for offset in cutlass.range_constexpr(3):
                                other = cute.arch.shuffle_sync_bfly(
                                    block_max, offset=1 << offset
                                )
                                if other > block_max:
                                    block_max = other
                            _, scale_byte = pow2_ceil_ue8m0(
                                block_max * cutlass.Float32(1.0 / 448.0)
                            )
                            inv_scale = ue8m0_to_output_scale(scale_byte)
                            hi_payload = cvt_f32x4_to_e4m3x4(
                                values4[0] * inv_scale,
                                values4[1] * inv_scale,
                                values4[2] * inv_scale,
                                values4[3] * inv_scale,
                            )
                            physical_row_base_f = source_m_tile * Int32(
                                self.source_tile_m
                            ) + m_half * Int32(self.tile_m)
                            words_per_row_f = intermediate_tiles * Int32(32)
                            dst_f = (
                                (physical_row_base_f + hrow) * words_per_row_f
                                + output_tile * Int32(32)
                                + lane
                            )
                            intermediate_u32[dst_f] = hi_payload
                            hi_sb0 = cute.arch.shuffle_sync(
                                scale_byte, Int32(0)
                            ) & Uint32(0xFF)
                            hi_sb1 = cute.arch.shuffle_sync(
                                scale_byte, Int32(8)
                            ) & Uint32(0xFF)
                            hi_sb2 = cute.arch.shuffle_sync(
                                scale_byte, Int32(16)
                            ) & Uint32(0xFF)
                            hi_sb3 = cute.arch.shuffle_sync(
                                scale_byte, Int32(24)
                            ) & Uint32(0xFF)
                            if lane == Int32(0):
                                sf_word_idx = (
                                    rows_capacity * words_per_row_f
                                    + output_tile * rows_capacity
                                    + physical_row_base_f
                                    + hrow
                                )
                                intermediate_u32[sf_word_idx] = (
                                    hi_sb0
                                    | (hi_sb1 << Uint32(8))
                                    | (hi_sb2 << Uint32(16))
                                    | (hi_sb3 << Uint32(24))
                                )
                        else:
                            addr = full_output_base + (
                                hrow * Int32(128) + hcol
                            ) * Int32(4)
                            st_shared_f32(addr, a0)
                            st_shared_f32(addr + Int32(4), a1)
                            st_shared_f32(addr + Int32(8), a2)
                            st_shared_f32(addr + Int32(12), a3)
                cute.arch.sync_threads()
            elif cutlass.const_expr(self.scale_sandwich):
                for row_group in cutlass.range_constexpr(self.owned_row_groups):
                    hrow = warp_idx + Int32(row_group * 4)
                    if hrow < valid_rows:
                        hcol = lane * Int32(4)
                        goff = epilogue_base + (hrow * Int32(128) + hcol) * Int32(2)
                        uoff = up_epilogue_base + (hrow * Int32(128) + hcol) * Int32(2)
                        g0 = _p8_ld_shared_f16_to_f32(goff)
                        g1 = _p8_ld_shared_f16_to_f32(goff + Int32(2))
                        g2 = _p8_ld_shared_f16_to_f32(goff + Int32(4))
                        g3 = _p8_ld_shared_f16_to_f32(goff + Int32(6))
                        u0 = _p8_ld_shared_f16_to_f32(uoff)
                        u1 = _p8_ld_shared_f16_to_f32(uoff + Int32(2))
                        u2 = _p8_ld_shared_f16_to_f32(uoff + Int32(4))
                        u3 = _p8_ld_shared_f16_to_f32(uoff + Int32(6))
                        g0, g1, g2, g3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
                        u0, u1, u2, u3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)
                        local_col = output_tile * Int32(128) + hcol
                        g0 = self._scale_fc1_after_h128(
                            g0, trellis_rotations, expert_idx, local_col, Int32(0)
                        )
                        g1 = self._scale_fc1_after_h128(
                            g1,
                            trellis_rotations,
                            expert_idx,
                            local_col + Int32(1),
                            Int32(0),
                        )
                        g2 = self._scale_fc1_after_h128(
                            g2,
                            trellis_rotations,
                            expert_idx,
                            local_col + Int32(2),
                            Int32(0),
                        )
                        g3 = self._scale_fc1_after_h128(
                            g3,
                            trellis_rotations,
                            expert_idx,
                            local_col + Int32(3),
                            Int32(0),
                        )
                        u0 = self._scale_fc1_after_h128(
                            u0, trellis_rotations, expert_idx, local_col, Int32(1)
                        )
                        u1 = self._scale_fc1_after_h128(
                            u1,
                            trellis_rotations,
                            expert_idx,
                            local_col + Int32(1),
                            Int32(1),
                        )
                        u2 = self._scale_fc1_after_h128(
                            u2,
                            trellis_rotations,
                            expert_idx,
                            local_col + Int32(2),
                            Int32(1),
                        )
                        u3 = self._scale_fc1_after_h128(
                            u3,
                            trellis_rotations,
                            expert_idx,
                            local_col + Int32(3),
                            Int32(1),
                        )
                        g0 = cutlass.Float16(g0).to(cutlass.Float32)
                        g1 = cutlass.Float16(g1).to(cutlass.Float32)
                        g2 = cutlass.Float16(g2).to(cutlass.Float32)
                        g3 = cutlass.Float16(g3).to(cutlass.Float32)
                        u0 = cutlass.Float16(u0).to(cutlass.Float32)
                        u1 = cutlass.Float16(u1).to(cutlass.Float32)
                        u2 = cutlass.Float16(u2).to(cutlass.Float32)
                        u3 = cutlass.Float16(u3).to(cutlass.Float32)
                        one = cutlass.Float32(1.0)
                        a0 = self._activated_value(g0, u0, one)
                        a1 = self._activated_value(g1, u1, one)
                        a2 = self._activated_value(g2, u2, one)
                        a3 = self._activated_value(g3, u3, one)
                        a0 = cutlass.Float16(a0).to(cutlass.Float32)
                        a1 = cutlass.Float16(a1).to(cutlass.Float32)
                        a2 = cutlass.Float16(a2).to(cutlass.Float32)
                        a3 = cutlass.Float16(a3).to(cutlass.Float32)
                        a0 = self._scale_down_before_h128(
                            a0, trellis_rotations, expert_idx, local_col
                        )
                        a1 = self._scale_down_before_h128(
                            a1, trellis_rotations, expert_idx, local_col + Int32(1)
                        )
                        a2 = self._scale_down_before_h128(
                            a2, trellis_rotations, expert_idx, local_col + Int32(2)
                        )
                        a3 = self._scale_down_before_h128(
                            a3, trellis_rotations, expert_idx, local_col + Int32(3)
                        )
                        a0, a1, a2, a3 = _w4a8_had128_quad(a0, a1, a2, a3, lane)
                        st_shared_u32(goff, _p8_pack_f32x2_to_half2(a0, a1))
                        st_shared_u32(goff + Int32(4), _p8_pack_f32x2_to_half2(a2, a3))
                cute.arch.sync_threads()
            physical_row_base = source_m_tile * Int32(
                self.source_tile_m
            ) + m_half * Int32(self.tile_m)
            words_per_row = intermediate_tiles * Int32(32)
            if cutlass.const_expr(
                self._use_fast_warp_rp2_epilogue()
                or self._use_fast_warp_1plane_epilogue()
            ):
                pass
            elif cutlass.const_expr(self.p8_warp_quant):
                block = lane >> Int32(3)
                word = lane & Int32(7)
                for row_group in cutlass.range_constexpr(self.owned_row_groups):
                    row = warp_idx + Int32(row_group * self.num_warps)
                    if row < valid_rows:
                        values4 = cute.make_rmem_tensor((4,), cutlass.Float32)
                        block_max = cutlass.Float32(0.0)
                        for elem in cutlass.range_constexpr(4):
                            i = word * Int32(4) + Int32(elem)
                            pi = (
                                i & Int32(1)
                                | i >> Int32(2) & Int32(2)
                                | i & Int32(4) ^ i >> Int32(2) & Int32(4)
                                | (i & Int32(2)) << Int32(2)
                                | i & Int32(16)
                            )
                            value = ld_shared_f32(
                                full_output_base
                                + (row * Int32(128) + block * Int32(32) + pi) * Int32(4)
                            )
                            values4[elem] = value
                            magnitude = fabs_f32(value)
                            if magnitude > block_max:
                                block_max = magnitude
                        for offset in cutlass.range_constexpr(3):
                            other = cute.arch.shuffle_sync_bfly(
                                block_max, offset=1 << offset
                            )
                            if other > block_max:
                                block_max = other
                        _, scale_byte = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / 448.0)
                        )
                        inv_scale = ue8m0_to_output_scale(scale_byte)
                        payload = cvt_f32x4_to_e4m3x4(
                            values4[0] * inv_scale,
                            values4[1] * inv_scale,
                            values4[2] * inv_scale,
                            values4[3] * inv_scale,
                        )
                        dst = (
                            (physical_row_base + row) * words_per_row
                            + output_tile * Int32(32)
                            + block * Int32(8)
                            + word
                        )
                        intermediate_u32[dst] = payload
                        if word == Int32(0):
                            scale_bytes = cute.recast_tensor(
                                intermediate_u32, cutlass.Uint8
                            )
                            sf_base = rows_capacity * words_per_row
                            scale_bytes[
                                (
                                    sf_base
                                    + output_tile * rows_capacity
                                    + physical_row_base
                                    + row
                                )
                                * Int32(4)
                                + block
                            ] = cutlass.Uint8(scale_byte & Uint32(255))
            elif cutlass.const_expr(getattr(self, "p8_epi_par", False)):
                # EPI-PAR: one thread per (row, 32-block) instead of one thread per row.
                # Per-block math is the serial path's text with tid -> epi_row, so outputs are bit-identical.
                if tid < valid_rows * Int32(self.owned_n // 32):
                    epi_row = tid >> Int32((self.owned_n // 32).bit_length() - 1)
                    block = (tid & Int32(self.owned_n // 32 - 1)) + subtile * Int32(
                        self.owned_n // 32
                    )
                    scale_word = Uint32(0)
                    values = cute.make_rmem_tensor((32,), cutlass.Float32)
                    block_max = cutlass.Float32(0.0)
                    for elem in cutlass.range_constexpr(32):
                        element_index = epi_row * Int32(self.tile_n) + Int32(
                            block * 32 + elem
                        )
                        value_addr = epilogue_base + element_index * Int32(2)
                        if cutlass.const_expr(self.full_coupled):
                            value_addr = full_output_base + element_index * Int32(4)
                        value = ld_shared_bf16_to_f32(value_addr)
                        if cutlass.const_expr(self.full_coupled):
                            value = ld_shared_f32(value_addr)
                        elif cutlass.const_expr(self.scale_sandwich):
                            value = _p8_ld_shared_f16_to_f32(value_addr)
                        values[elem] = value
                        abs_value = fabs_f32(value)
                        if abs_value > block_max:
                            block_max = abs_value
                    if cutlass.const_expr(self.w4a8_trellis):
                        payload, scale_byte = quantize_block_fp8_mx(
                            _w4a8_trellis_permute_k32(values), block_max
                        )
                    else:
                        payload, scale_byte = quantize_block_fp8_mx(values, block_max)
                    dst_word = (
                        (physical_row_base + epi_row) * words_per_row
                        + output_tile * Int32(32)
                        + Int32(block * 8)
                    )
                    for word in cutlass.range_constexpr(8):
                        intermediate_u32[dst_word + Int32(word)] = payload[word]
                    sf_base = rows_capacity * words_per_row
                    scale_bytes = cute.recast_tensor(intermediate_u32, cutlass.Uint8)
                    scale_bytes[
                        (
                            sf_base
                            + output_tile * rows_capacity
                            + physical_row_base
                            + epi_row
                        )
                        * Int32(4)
                        + block
                    ] = cutlass.Uint8(scale_byte & Uint32(255))
                    if cutlass.const_expr(getattr(self, "p8_down_remainder", False)):
                        # D-x2: second E4M3/UE8M0-K32 plane, lo = v - dq(hi), after the whole hi region.
                        dx2_vals = values
                        if cutlass.const_expr(self.w4a8_trellis):
                            dx2_vals = _w4a8_trellis_permute_k32(values)
                        dx2_scale, _ = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / 448.0)
                        )
                        dx2_lo = cute.make_rmem_tensor((32,), cutlass.Float32)
                        dx2_max = cutlass.Float32(0.0)
                        for dx2_w in cutlass.range_constexpr(8):
                            dx2_h0, dx2_h1, dx2_h2, dx2_h3 = cvt_e4m3x4_to_f32x4(
                                payload[dx2_w]
                            )
                            dx2_lo[dx2_w * 4 + 0] = (
                                dx2_vals[dx2_w * 4 + 0] - dx2_h0 * dx2_scale
                            )
                            dx2_lo[dx2_w * 4 + 1] = (
                                dx2_vals[dx2_w * 4 + 1] - dx2_h1 * dx2_scale
                            )
                            dx2_lo[dx2_w * 4 + 2] = (
                                dx2_vals[dx2_w * 4 + 2] - dx2_h2 * dx2_scale
                            )
                            dx2_lo[dx2_w * 4 + 3] = (
                                dx2_vals[dx2_w * 4 + 3] - dx2_h3 * dx2_scale
                            )
                        for dx2_e in cutlass.range_constexpr(32):
                            dx2_abs = fabs_f32(dx2_lo[dx2_e])
                            if dx2_abs > dx2_max:
                                dx2_max = dx2_abs
                        dx2_payload, dx2_byte = quantize_block_fp8_mx(dx2_lo, dx2_max)
                        dx2_off = rows_capacity * (words_per_row + intermediate_tiles)
                        for dx2_w in cutlass.range_constexpr(8):
                            intermediate_u32[dx2_off + dst_word + Int32(dx2_w)] = (
                                dx2_payload[dx2_w]
                            )
                        scale_bytes[
                            (
                                dx2_off
                                + sf_base
                                + output_tile * rows_capacity
                                + physical_row_base
                                + epi_row
                            )
                            * Int32(4)
                            + block
                        ] = cutlass.Uint8(dx2_byte & Uint32(255))
                    if cutlass.const_expr(getattr(self, "p8_dx2_rowpack", False)):
                        # D-x2-RP: lo = v - dq(hi) into row +8 of this route's own tile (direct tiles hold one route).
                        rp_vals = values
                        if cutlass.const_expr(self.w4a8_trellis):
                            rp_vals = _w4a8_trellis_permute_k32(values)
                        rp_scale, _ = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / 448.0)
                        )
                        rp_lo = cute.make_rmem_tensor((32,), cutlass.Float32)
                        rp_max = cutlass.Float32(0.0)
                        for rp_w in cutlass.range_constexpr(8):
                            rp_h0, rp_h1, rp_h2, rp_h3 = cvt_e4m3x4_to_f32x4(
                                payload[rp_w]
                            )
                            rp_lo[rp_w * 4 + 0] = (
                                rp_vals[rp_w * 4 + 0] - rp_h0 * rp_scale
                            )
                            rp_lo[rp_w * 4 + 1] = (
                                rp_vals[rp_w * 4 + 1] - rp_h1 * rp_scale
                            )
                            rp_lo[rp_w * 4 + 2] = (
                                rp_vals[rp_w * 4 + 2] - rp_h2 * rp_scale
                            )
                            rp_lo[rp_w * 4 + 3] = (
                                rp_vals[rp_w * 4 + 3] - rp_h3 * rp_scale
                            )
                        for rp_e in cutlass.range_constexpr(32):
                            rp_abs = fabs_f32(rp_lo[rp_e])
                            if rp_abs > rp_max:
                                rp_max = rp_abs
                        rp_payload, rp_byte = quantize_block_fp8_mx(rp_lo, rp_max)
                        rp_dst = dst_word + Int32(8) * words_per_row
                        for rp_w in cutlass.range_constexpr(8):
                            intermediate_u32[rp_dst + Int32(rp_w)] = rp_payload[rp_w]
                        scale_bytes[
                            (
                                sf_base
                                + output_tile * rows_capacity
                                + physical_row_base
                                + epi_row
                                + Int32(8)
                            )
                            * Int32(4)
                            + block
                        ] = cutlass.Uint8(rp_byte & Uint32(255))
            elif tid < valid_rows:
                scale_word = Uint32(0)
                for local_block in cutlass.range_constexpr(self.owned_n // 32):
                    block = Int32(local_block) + subtile * Int32(self.owned_n // 32)
                    values = cute.make_rmem_tensor((32,), cutlass.Float32)
                    block_max = cutlass.Float32(0.0)
                    for elem in cutlass.range_constexpr(32):
                        element_index = tid * Int32(self.tile_n) + Int32(
                            block * 32 + elem
                        )
                        value_addr = epilogue_base + element_index * Int32(2)
                        if cutlass.const_expr(self.full_coupled):
                            value_addr = full_output_base + element_index * Int32(4)
                        value = ld_shared_bf16_to_f32(value_addr)
                        if cutlass.const_expr(self.full_coupled):
                            value = ld_shared_f32(value_addr)
                        elif cutlass.const_expr(self.scale_sandwich):
                            value = _p8_ld_shared_f16_to_f32(value_addr)
                        values[elem] = value
                        abs_value = fabs_f32(value)
                        if abs_value > block_max:
                            block_max = abs_value
                    if cutlass.const_expr(self.w4a8_trellis):
                        payload, scale_byte = quantize_block_fp8_mx(
                            _w4a8_trellis_permute_k32(values), block_max
                        )
                    else:
                        payload, scale_byte = quantize_block_fp8_mx(values, block_max)
                    dst_word = (
                        (physical_row_base + tid) * words_per_row
                        + output_tile * Int32(32)
                        + Int32(block * 8)
                    )
                    for word in cutlass.range_constexpr(8):
                        intermediate_u32[dst_word + Int32(word)] = payload[word]
                    sf_base = rows_capacity * words_per_row
                    scale_bytes = cute.recast_tensor(intermediate_u32, cutlass.Uint8)
                    scale_bytes[
                        (
                            sf_base
                            + output_tile * rows_capacity
                            + physical_row_base
                            + tid
                        )
                        * Int32(4)
                        + block
                    ] = cutlass.Uint8(scale_byte & Uint32(255))
                    if cutlass.const_expr(getattr(self, "p8_down_remainder", False)):
                        # D-x2: second E4M3/UE8M0-K32 plane, lo = v - dq(hi), after the whole hi region.
                        dx2_vals = values
                        if cutlass.const_expr(self.w4a8_trellis):
                            dx2_vals = _w4a8_trellis_permute_k32(values)
                        dx2_scale, _ = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / 448.0)
                        )
                        dx2_lo = cute.make_rmem_tensor((32,), cutlass.Float32)
                        dx2_max = cutlass.Float32(0.0)
                        for dx2_w in cutlass.range_constexpr(8):
                            dx2_h0, dx2_h1, dx2_h2, dx2_h3 = cvt_e4m3x4_to_f32x4(
                                payload[dx2_w]
                            )
                            dx2_lo[dx2_w * 4 + 0] = (
                                dx2_vals[dx2_w * 4 + 0] - dx2_h0 * dx2_scale
                            )
                            dx2_lo[dx2_w * 4 + 1] = (
                                dx2_vals[dx2_w * 4 + 1] - dx2_h1 * dx2_scale
                            )
                            dx2_lo[dx2_w * 4 + 2] = (
                                dx2_vals[dx2_w * 4 + 2] - dx2_h2 * dx2_scale
                            )
                            dx2_lo[dx2_w * 4 + 3] = (
                                dx2_vals[dx2_w * 4 + 3] - dx2_h3 * dx2_scale
                            )
                        for dx2_e in cutlass.range_constexpr(32):
                            dx2_abs = fabs_f32(dx2_lo[dx2_e])
                            if dx2_abs > dx2_max:
                                dx2_max = dx2_abs
                        dx2_payload, dx2_byte = quantize_block_fp8_mx(dx2_lo, dx2_max)
                        dx2_off = rows_capacity * (words_per_row + intermediate_tiles)
                        for dx2_w in cutlass.range_constexpr(8):
                            intermediate_u32[dx2_off + dst_word + Int32(dx2_w)] = (
                                dx2_payload[dx2_w]
                            )
                        scale_bytes[
                            (
                                dx2_off
                                + sf_base
                                + output_tile * rows_capacity
                                + physical_row_base
                                + tid
                            )
                            * Int32(4)
                            + block
                        ] = cutlass.Uint8(dx2_byte & Uint32(255))
                    if cutlass.const_expr(getattr(self, "p8_dx2_rowpack", False)):
                        # D-x2-RP: lo = v - dq(hi) into row +8 of this route's own tile (direct tiles hold one route).
                        rp_vals = values
                        if cutlass.const_expr(self.w4a8_trellis):
                            rp_vals = _w4a8_trellis_permute_k32(values)
                        rp_scale, _ = pow2_ceil_ue8m0(
                            block_max * cutlass.Float32(1.0 / 448.0)
                        )
                        rp_lo = cute.make_rmem_tensor((32,), cutlass.Float32)
                        rp_max = cutlass.Float32(0.0)
                        for rp_w in cutlass.range_constexpr(8):
                            rp_h0, rp_h1, rp_h2, rp_h3 = cvt_e4m3x4_to_f32x4(
                                payload[rp_w]
                            )
                            rp_lo[rp_w * 4 + 0] = (
                                rp_vals[rp_w * 4 + 0] - rp_h0 * rp_scale
                            )
                            rp_lo[rp_w * 4 + 1] = (
                                rp_vals[rp_w * 4 + 1] - rp_h1 * rp_scale
                            )
                            rp_lo[rp_w * 4 + 2] = (
                                rp_vals[rp_w * 4 + 2] - rp_h2 * rp_scale
                            )
                            rp_lo[rp_w * 4 + 3] = (
                                rp_vals[rp_w * 4 + 3] - rp_h3 * rp_scale
                            )
                        for rp_e in cutlass.range_constexpr(32):
                            rp_abs = fabs_f32(rp_lo[rp_e])
                            if rp_abs > rp_max:
                                rp_max = rp_abs
                        rp_payload, rp_byte = quantize_block_fp8_mx(rp_lo, rp_max)
                        rp_dst = dst_word + Int32(8) * words_per_row
                        for rp_w in cutlass.range_constexpr(8):
                            intermediate_u32[rp_dst + Int32(rp_w)] = rp_payload[rp_w]
                        scale_bytes[
                            (
                                sf_base
                                + output_tile * rows_capacity
                                + physical_row_base
                                + tid
                                + Int32(8)
                            )
                            * Int32(4)
                            + block
                        ] = cutlass.Uint8(rp_byte & Uint32(255))
            cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        packed_a_u32: cute.Tensor,
        scale_storage: cute.Tensor,
        w13_rp: cute.Tensor,
        w13_sfb_rp: cute.Tensor,
        intermediate_u32: cute.Tensor,
        token_map: cute.Tensor,
        # Routed weights are applied by the scatter; the P8 arms read them
        # from the fused route output, so the shared front end's operand is
        # unused here.
        token_weights: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        work_counter: cute.Tensor,
        alpha: cute.Tensor,
        input_global_scale: cute.Tensor,
        trellis_lut: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        trellis_rotations: cute.Tensor,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        packed_w13_tiles: Int32,
        sm_budget: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, _, bidz = cute.arch.block_idx()
        _, _, gdimz = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        rows_capacity = Int32(token_map.shape[0])
        experts_count = Int32(alpha.shape[0])
        pdl_signaled = Int32(0)
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(getattr(self, "p8_grouped_1plane", False)):
            max_tasks = Int32(task_valid_rows.shape[0])
            if cutlass.const_expr(getattr(self, "p8_cold_m16_from_m64", False)):
                num_tiles = task_valid_rows[max_tasks - Int32(1)].to(Int32)
            else:
                num_tiles = expert_tile_base[
                    Int32(expert_tile_base.shape[0]) - Int32(1)
                ].to(Int32)
            total_tasks = num_tiles * intermediate_tiles
            tiles_pow2 = (
                intermediate_tiles & (intermediate_tiles - Int32(1))
            ) == Int32(0)
            tiles_mask = intermediate_tiles - Int32(1)
            tiles_shift = Int32(3)
            if intermediate_tiles == Int32(4):
                tiles_shift = Int32(2)
            elif intermediate_tiles == Int32(16):
                tiles_shift = Int32(4)
            elif intermediate_tiles == Int32(2):
                tiles_shift = Int32(1)
            elif intermediate_tiles == Int32(1):
                tiles_shift = Int32(0)
            single_wave = Int32(0)
            if total_tasks <= Int32(gdimz):
                single_wave = Int32(1)
            task = Int32(bidz)
            while task < total_tasks:
                route = Int32(0)
                output_tile = Int32(0)
                if tiles_pow2 and intermediate_tiles <= Int32(16):
                    route = task >> tiles_shift
                    output_tile = task & tiles_mask
                else:
                    route = task // intermediate_tiles
                    output_tile = task - route * intermediate_tiles
                if cutlass.const_expr(getattr(self, "p8_cold_m16_from_m64", False)):
                    meta_base = route * intermediate_tiles
                    source_tile = task_expert[meta_base + Int32(1)].to(Int32)
                    expert = task_expert[meta_base + Int32(2)].to(Int32)
                    vrows = task_valid_rows[meta_base + Int32(1)].to(Int32)
                else:
                    source_tile = route
                    expert = task_expert[route].to(Int32)
                    vrows = task_valid_rows[route].to(Int32)
                if expert >= Int32(0) and expert < experts_count:
                    self._run_task(
                        packed_a_u32,
                        scale_storage,
                        w13_rp,
                        w13_sfb_rp,
                        intermediate_u32,
                        token_map,
                        alpha,
                        input_global_scale,
                        trellis_lut,
                        trellis_rotations,
                        smem_base,
                        tid,
                        warp_idx,
                        source_tile,
                        Int32(0),
                        expert,
                        output_tile,
                        vrows,
                        rows_capacity,
                        input_k128_tiles,
                        intermediate_tiles,
                        packed_w13_tiles,
                        Int32(0),
                        expert_rate,
                        expert_base,
                        task_valid_rows,
                        task,
                        Int32(0),
                        Int32(1),
                        single_wave,
                    )
                    if single_wave != Int32(0):
                        pdl_signaled = Int32(1)
                if Int32(gdimz) < total_tasks:
                    if tid == Int32(0):
                        if cutlass.const_expr(
                            getattr(self, "p8_cold_m16_from_m64", False)
                        ):
                            next_t = Int32(gdimz) + atomic_add_global_i32(
                                get_ptr_as_int64(task_valid_rows, max_tasks - Int32(2)),
                                Int32(1),
                            )
                        else:
                            next_t = Int32(gdimz) + atomic_add_global_i32(
                                get_ptr_as_int64(work_counter, Int32(0)),
                                Int32(1),
                            )
                        st_shared_u32(smem_base, Uint32(next_t))
                    cute.arch.sync_threads()
                    task = Int32(ld_shared_u32(smem_base))
                    if task < total_tasks:
                        cute.arch.sync_threads()
                else:
                    task = total_tasks
        elif cutlass.const_expr(self._split_k_supported()):
            num_routes = Int32(task_expert.shape[0])
            base_tasks = num_routes * intermediate_tiles
            allocated_scale_bytes = (
                Int64(Int32(alpha.shape[0]) + Int32(1) + num_routes)
                * Int64(self.tile_m)
                * Int64(input_k128_tiles * Int32(16))
            )
            partials_base = self._split_k_partials_base(num_routes, input_k128_tiles)
            split_k = self._choose_split_k(
                num_routes,
                base_tasks,
                input_k128_tiles,
                allocated_scale_bytes,
                sm_budget,
            )
            active_base_tasks = base_tasks
            if cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                num_tiles = expert_tile_base[
                    Int32(expert_tile_base.shape[0]) - Int32(1)
                ].to(Int32)
                active_base_tasks = num_tiles * intermediate_tiles
            split_pow2 = (split_k & (split_k - Int32(1))) == Int32(0)
            split_mask = split_k - Int32(1)
            split_shift = Int32(0)
            if split_k == Int32(2):
                split_shift = Int32(1)
            elif split_k == Int32(4):
                split_shift = Int32(2)
            elif split_k == Int32(8):
                split_shift = Int32(3)
            tiles_pow2 = (
                intermediate_tiles & (intermediate_tiles - Int32(1))
            ) == Int32(0)
            tiles_mask = intermediate_tiles - Int32(1)
            tiles_shift = Int32(3)
            if intermediate_tiles == Int32(4):
                tiles_shift = Int32(2)
            elif intermediate_tiles == Int32(16):
                tiles_shift = Int32(4)
            elif intermediate_tiles == Int32(2):
                tiles_shift = Int32(1)
            elif intermediate_tiles == Int32(1):
                tiles_shift = Int32(0)
            total_tasks = active_base_tasks * split_k
            single_wave = Int32(0)
            if cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                if total_tasks <= Int32(gdimz):
                    single_wave = Int32(1)
            task = Int32(bidz)
            while task < total_tasks:
                base_task = Int32(0)
                k_split = Int32(0)
                if split_pow2:
                    base_task = task >> split_shift
                    k_split = task & split_mask
                elif split_k == Int32(10):
                    base_task = task // Int32(10)
                    k_split = task - base_task * Int32(10)
                else:
                    base_task = task // Int32(5)
                    k_split = task - base_task * Int32(5)
                route = Int32(0)
                output_tile = Int32(0)
                if tiles_pow2 and intermediate_tiles <= Int32(16):
                    route = base_task >> tiles_shift
                    output_tile = base_task & tiles_mask
                else:
                    route = base_task // intermediate_tiles
                    output_tile = base_task - route * intermediate_tiles
                expert = task_expert[route].to(Int32)
                vrows = Int32(1)
                if cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                    vrows = token_map[route * Int32(16) + Int32(8)].to(Int32)
                if expert >= Int32(0) and expert < experts_count:
                    self._run_task(
                        packed_a_u32,
                        scale_storage,
                        w13_rp,
                        w13_sfb_rp,
                        intermediate_u32,
                        token_map,
                        alpha,
                        input_global_scale,
                        trellis_lut,
                        trellis_rotations,
                        smem_base,
                        tid,
                        warp_idx,
                        route,
                        Int32(0),
                        expert,
                        output_tile,
                        vrows,
                        rows_capacity,
                        input_k128_tiles,
                        intermediate_tiles,
                        packed_w13_tiles,
                        Int32(0),
                        expert_rate,
                        expert_base,
                        task_valid_rows,
                        base_task,
                        k_split,
                        split_k,
                        single_wave,
                        partials_base,
                    )
                    if single_wave != Int32(0):
                        pdl_signaled = Int32(1)
                if cutlass.const_expr(getattr(self, "p8_grouped_rp2", False)):
                    if Int32(gdimz) < total_tasks:
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            next_t = Int32(gdimz) + atomic_add_global_i32(
                                get_ptr_as_int64(work_counter, Int32(0)),
                                Int32(1),
                            )
                            st_shared_u32(smem_base, Uint32(next_t))
                        cute.arch.sync_threads()
                        task = Int32(ld_shared_u32(smem_base))
                        if task < total_tasks:
                            cute.arch.sync_threads()
                    else:
                        task = total_tasks
                else:
                    task += Int32(gdimz)
        else:
            tasks_per_route = intermediate_tiles * Int32(self.subtiles)
            task = Int32(bidz)
            # task_expert is the flattened top-k routing tensor. MTP verification
            # needs all token routes, not just the first token's eight routes.
            while task < Int32(task_expert.shape[0]) * tasks_per_route:
                if cutlass.const_expr(self.p8_tile_major):
                    route = task % Int32(task_expert.shape[0])
                    tile = task // Int32(task_expert.shape[0])
                else:
                    route = task // tasks_per_route
                    tile = task % tasks_per_route
                output_tile = tile // Int32(self.subtiles)
                subtile = tile % Int32(self.subtiles)
                expert = task_expert[route].to(Int32)
                if expert >= Int32(0) and expert < experts_count:
                    self._run_task(
                        packed_a_u32,
                        scale_storage,
                        w13_rp,
                        w13_sfb_rp,
                        intermediate_u32,
                        token_map,
                        alpha,
                        input_global_scale,
                        trellis_lut,
                        trellis_rotations,
                        smem_base,
                        tid,
                        warp_idx,
                        route,
                        Int32(0),
                        expert,
                        output_tile,
                        Int32(1),
                        rows_capacity,
                        input_k128_tiles,
                        intermediate_tiles,
                        packed_w13_tiles,
                        subtile,
                        expert_rate,
                        expert_base,
                    )
                task += Int32(gdimz)
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            if pdl_signaled == Int32(0):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()


class P8H128FC1Kernel(P8H128NarrowFC1Kernel):
    """One-CTA N128 owner for the H128 scale-sandwich boundary."""

    def __init__(
        self,
        *,
        full_coupled: bool = False,
        trellis_bits: int | TrellisRateDescriptor = 4,
        per_expert_rates: bool = False,
    ):
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = TrellisRateDescriptor.scalar(trellis_bits)
        if rate != TRELLIS_RATE_P25 and rate.symbol_bits not in (2, 3, 4, 5):
            raise ValueError("P8 H128 FC1 supports K2, K3, K4, K5 or p25 streams")
        if (
            bool(per_expert_rates)
            and rate.operands_per_symbol == 1
            and rate.symbol_bits == 5
        ):
            raise ValueError(
                "P8 per-expert rates support only K2, p25, K3, and K4 "
                "(rate codes 0..3); K5 requires a uniform-rate stream"
            )
        self.trellis_rate = rate
        self.trellis_symbol_bits = rate.symbol_bits
        self.trellis_operands_per_symbol = rate.operands_per_symbol
        self.trellis_tile_u32 = rate.tile_u32
        self.trellis_bits = rate.symbol_bits
        self.per_expert_rates = bool(per_expert_rates)
        self.b_payload_bytes = 128 * rate.tile_u32
        self.scale_sandwich = True
        self.full_coupled = bool(full_coupled)
        self.owned_n = 128
        self.num_warps = 4
        self.threads_per_cta = 128
        self.subtiles = 1
        self.a_payload_bytes = self.tile_m * 128
        self.a_scale_bytes = self.tile_m * 4
        self.sfa_offset = self.a_payload_bytes
        self.gate_b_offset = self.sfa_offset + self.a_scale_bytes
        self.up_b_offset = self.gate_b_offset + self.b_payload_bytes
        self.gate_sfb_offset = self.up_b_offset + self.b_payload_bytes
        self.up_sfb_offset = self.gate_sfb_offset + self.sfb_bytes
        self.stage_bytes = self.up_sfb_offset + self.sfb_bytes
        self.shared_bytes = max(
            2 * self.stage_bytes,
            # Full coupling keeps gate FP16, up FP16 and transformed FP32
            # disjoint. An in-place FP32 row spans two physical FP16 rows and
            # races neighboring warps that have not consumed them yet.
            self.tile_m * 128 * (8 if self.full_coupled else 4),
            # 24 KiB (24,576 B) is the exact SM120 dynamic SMEM ceiling for
            # 4 CTAs/SM (752 active CTAs), fitting 3-stage cp.async on K2 & p25.
            24576
            if (self.full_coupled and self.per_expert_rates and self.tile_m == 16)
            else 0,
        )
        self.shared_words = (self.shared_bytes + 3) // 4
        self.fast_math = False
        self.source_halves = 1
        self.deterministic_output = True
        self.num_topk = 8
        self.is_situ = False
        self.w4a8_trellis = True
        self.trellis_intermediate_hadamard = False
        self.trellis_direct_lut = False
        self.trellis_codebook = "procedural_npk"
        self.trellis_scaled = True
        self.trellis_identity_boundary = not self.full_coupled
        self.trellis_lut_offset = self.shared_bytes

    @cute.jit
    def _coupled_sign(
        self,
        scale_component: cute.Tensor,
        sign_idx: Int32,
    ) -> cutlass.Float32:
        # Packed scales occupy H + E*3I + H FP16 elements. Fixed signs are
        # shared by every expert on this TP rank and occupy pre[2I]|post[I].
        sign_base = Int32(
            self.p8_hidden + self.p8_experts * 3 * self.p8_intermediate + self.p8_hidden
        )
        return scale_component[sign_base + sign_idx].to(cutlass.Float32)

    @cute.jit
    def _coupled_activation(self, gate, up):
        # GLM-5.3 Flash target activation: capped SiLU, not the archived
        # synthetic SiTU fixture. The draw-0 coupled candidate still owns the
        # joint H128 boundary around this target nonlinearity.
        if gate > cutlass.Float32(10.0):
            gate = cutlass.Float32(10.0)
        if up > cutlass.Float32(10.0):
            up = cutlass.Float32(10.0)
        if up < cutlass.Float32(-10.0):
            up = cutlass.Float32(-10.0)
        sigmoid = cute.arch.rcp_approx(
            cutlass.Float32(1.0) + cute.math.exp(-gate, fastmath=False)
        )
        return gate * sigmoid * up


class P8H128FC1KernelDX2(P8H128FC1Kernel):
    """D-x2 down-hop remainder."""

    p8_down_remainder = True


class P8H128FC1KernelRP(P8H128FC1Kernel):
    """D-x2-RP row-packed down-hop remainder."""

    p8_dx2_rowpack = True


class P8H128FC1KernelRP2(P8H128FC1Kernel):
    """D-x2-RP2: row-packed remainder at both hops."""

    p8_dx2_rowpack = True
    p8_input_rowpack = True
