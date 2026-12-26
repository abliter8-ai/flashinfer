"""Exact full-coupled P8 6-warp warp-specialized adaptive M64/M128 FC2 at 2 CTAs/SM (`<=47.5 KiB`).

Two CTAs per SM (`6` warps = `192` threads/CTA, `<=168` registers/thread,
`min_blocks_per_mp=2`, `46,592 B` SMEM at K2..K4 and `48,640 B` at K5 fitting
inside the default `48 KiB` per-block static SMEM limit without L1 carveout
reconfiguration, zero register or predicate spills) pair consecutive M64 physical
tiles of each expert into adaptive M128xN128 super-tiles with dynamic `valid1 == 0`
(`M64`) warp rebalancing:
  - For dual-sub-tile (`M128`, `valid1 > 0`) super-tiles, 2 Producer Warps (`warps 4..5`)
    maintain a 3-stage `A+SFA+SFB` / 2-stage `raw_B` `cp.async` pipeline and decode
    `2.375-bpw` W2 procedural NPK weights per `K=32` sub-slice while 4 Consumer Warps
    (`warps 0..3`, `N32` each) execute `QMMA.SF.16832` on Tensor Cores.
  - For single-sub-tile (`M64`, `valid1 == 0`) super-tiles, the CTA rebalances to
    4 Producer Warps (`warps 2..5`, doubling procedural NPK decode throughput) and
    2 Consumer Warps (`warps 0..1`, `N64` each), followed by the 6-warp scatter epilogue.
  - Wave-bounded grids with per-strip dynamic atomic work-stealing balance mixed
    `M64`/`M128` and `K2..K4` workloads across SMs while retiring CTAs cleanly so
    concurrent secondary CUDA streams (`ConcurrentSharedExpert` and `DmaAllReduce`)
    co-schedule onto SMs without persistent lockout.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics.atomics import (
    ld_shared_u32,
    st_shared_u32,
)
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    create_l2_evict_first_policy,
    cp_async4_shared_global_zfill,
    cp_async_u32_shared_global_zfill,
    get_ptr_as_int64,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
    st_global_v4_f32,
)
from b12x._lib.intrinsics.mma import (
    e2m1x8_to_qmma_e2m1x8,
    mxfp8_mma_m16n8k32_f32_e2m1,
    mxfp8_mma_m16n8k32_f32_e4m3,
)
from b12x.moe._shared.kernels.trellis_ring import (
    TRELLIS_RATE_P25,
    TrellisRateDescriptor,
    trellis128_pair_lane_geom,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_stage_trellis_b_tile_rate,
    _w4a8_trellis_lane_geom,
)
from b12x.moe._shared.p8.kernels.npk_decode import (
    _p8_cp_async4_l2_evict_first,
    _p8_create_l2_evict_first_policy,
    w4a8_stage_trellis_b_tile_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate,
    w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed,
    w4a8_trellis_lane_geom_fast_fixed_rate,
    w4a8_trellis_pair_words_rate_dispatch,
    w4a8_trellis_prefetch_pair_u32,
)
from b12x.moe._shared.p8.kernels.p8_small_m import (
    P8SmallMPhase2Kernel,
    _p8_pack_f32x2_to_half2,
)


@dsl_user_op
def _p8_fc2_bar_sync(bar_id: int, count: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(count)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fc2_bar_arrive(bar_id: int, count: int, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        f"bar.arrive {int(bar_id)}, {int(count)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fc2_atomic_add_global_u32(
    ptr: Int64, val: Uint32, *, loc=None, ip=None
) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [Int64(ptr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "atom.global.gpu.add.u32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _p8_fc2_lt_i32(a: Int32, b: Int32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.lt.s32 p, $1, $2; selp.b32 $0, 1, 0, p; }",
        "=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_fc2_f32_as_u32(val: cutlass.Float32, *, loc=None, ip=None) -> Uint32:
    res = llvm.inline_asm(
        T.i32(),
        [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(res)


@dsl_user_op
def _p8_fc2_u32_as_f32(val: Uint32, *, loc=None, ip=None) -> cutlass.Float32:
    res = llvm.inline_asm(
        T.f32(),
        [Uint32(val).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@dsl_user_op
def _p8_fc2_tid_x(*, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [],
        "mov.u32 $0, %tid.x;",
        "=r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_fc2_laneid(*, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [],
        "mov.u32 $0, %laneid;",
        "=r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_fc2_cp_async16_srcsize(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fc2_cp_async4_srcsize(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fc2_laneid_dep(dep: Uint32, *, loc=None, ip=None) -> Int32:
    res = llvm.inline_asm(
        T.i32(),
        [Uint32(dep).ir_value(loc=loc, ip=ip)],
        "mov.u32 $0, %laneid;",
        "=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_fc2_licm_fence_i32(val: Int32, *, loc=None, ip=None):
    """Zero-instruction opaque value fence preventing LICM across K-loops."""

    res = llvm.inline_asm(
        T.i32(),
        [Int32(val).ir_value(loc=loc, ip=ip)],
        "",
        "=r,0",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(res)


@dsl_user_op
def _p8_fc2_st_shared_v4_u32(
    addr: Int32, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fc2_st_shared_v2_u32(addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _p8_fc2_ld_dec_b_pair(addr: Int32, use_e2m1: cutlass.Constexpr[bool]):
    if cutlass.const_expr(use_e2m1):
        p0, p1 = ld_shared_v2_u32(addr)
        lo0, hi0 = e2m1x8_to_qmma_e2m1x8(p0)
        lo1, hi1 = e2m1x8_to_qmma_e2m1x8(p1)
        return lo0, lo1, hi0, hi1
    return _p8_fc2_ld_shared_v4_u32(addr)


@dsl_user_op
def _p8_fc2_ld_shared_v4_u32(addr: Int32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_fc2_st_global_v4_u32(
    ptr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int64(ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _p8_fc2_ld_shared_f16x4_to_f32x4(addr: Int32, *, loc=None, ip=None):
    """Load 4 contiguous shared FP16 values (8 bytes) and widen exactly to FP32."""

    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 p0, p1;
            .reg .b16 h0, h1, h2, h3;
            ld.shared.v2.b32 {p0, p1}, [$4];
            mov.b32 {h0, h1}, p0;
            mov.b32 {h2, h3}, p1;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
            cvt.f32.f16 $2, h2;
            cvt.f32.f16 $3, h3;
        }
        """,
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _p8_fc2_stage_trellis_b_n64_fixed_rate(
    tr_u32: cute.Tensor,
    smem_base: Int32,
    tile_base: Int64,
    k16_stride_u32: Int32,
    tile_u32_const: cutlass.Constexpr[int],
    tidx: Int32,
    tcnt: cutlass.Constexpr[int],
    k16_rows: cutlass.Constexpr[int],
):
    """Stage N=64 (4 N16-tiles/row) compact trellis B tiles via L2::evict_first 16B cp.async4."""

    l2_policy = _p8_create_l2_evict_first_policy()
    span_chunks = int(tile_u32_const)
    transfers = int(k16_rows) * span_chunks
    for i in cutlass.range_constexpr((transfers + int(tcnt) - 1) // int(tcnt)):
        idx = tidx + Int32(i * int(tcnt))
        if cutlass.const_expr((i + 1) * int(tcnt) <= transfers):
            if cutlass.const_expr(span_chunks == 16):
                k16_local = idx >> Int32(4)
                chunk = idx & Int32(15)
            elif cutlass.const_expr(span_chunks == 32):
                k16_local = idx >> Int32(5)
                chunk = idx & Int32(31)
            elif cutlass.const_expr(span_chunks == 20):
                k16_local = (idx * Int32(3277)) >> Int32(16)
                chunk = idx - k16_local * Int32(20)
            elif cutlass.const_expr(span_chunks == 24):
                k16_local = (idx * Int32(1366)) >> Int32(15)
                chunk = idx - k16_local * Int32(24)
            else:
                k16_local = idx // Int32(span_chunks)
                chunk = idx - k16_local * Int32(span_chunks)
            src = (
                tile_base
                + Int64(k16_local) * Int64(k16_stride_u32)
                + Int64(chunk << Int32(2))
            )
            _p8_cp_async4_l2_evict_first(
                smem_base + (idx << Int32(4)),
                get_ptr_as_int64(tr_u32, src),
                l2_policy,
            )
        elif idx < Int32(transfers):
            if cutlass.const_expr(span_chunks == 16):
                k16_local = idx >> Int32(4)
                chunk = idx & Int32(15)
            elif cutlass.const_expr(span_chunks == 32):
                k16_local = idx >> Int32(5)
                chunk = idx & Int32(31)
            elif cutlass.const_expr(span_chunks == 20):
                k16_local = (idx * Int32(3277)) >> Int32(16)
                chunk = idx - k16_local * Int32(20)
            elif cutlass.const_expr(span_chunks == 24):
                k16_local = (idx * Int32(1366)) >> Int32(15)
                chunk = idx - k16_local * Int32(24)
            else:
                k16_local = idx // Int32(span_chunks)
                chunk = idx - k16_local * Int32(span_chunks)
            src = (
                tile_base
                + Int64(k16_local) * Int64(k16_stride_u32)
                + Int64(chunk << Int32(2))
            )
            _p8_cp_async4_l2_evict_first(
                smem_base + (idx << Int32(4)),
                get_ptr_as_int64(tr_u32, src),
                l2_policy,
            )


class P8CoupledPrefillFC2Kernel(P8SmallMPhase2Kernel):
    """6-warp warp-specialized (4 QMMA + 2 NPK) M256/N64 + M128/N128 FC2 owner at 2 CTAs/SM."""

    tile_m = 64
    source_tile_m = 64
    mma_m_blocks = 4
    owned_row_groups = 16
    prefill_grouped = True
    fp16_route_output = False
    p8_use_pdl = True

    coop_threads = 192
    tasks_per_cta = 0

    a_payload_bytes = tile_m * 128
    a_scale_bytes = tile_m * 4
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
        trellis_bits: int | TrellisRateDescriptor = 4,
        per_expert_rates: bool = False,
    ) -> None:
        if isinstance(trellis_bits, TrellisRateDescriptor):
            rate = trellis_bits
        else:
            rate = TrellisRateDescriptor.scalar(trellis_bits)
        if rate != TRELLIS_RATE_P25 and not (
            rate.operands_per_symbol == 1 and rate.symbol_bits in (2, 3, 4, 5)
        ):
            raise ValueError(
                "coupled P8 prefill FC2 supports K2, K3, K4, K5 or p25 streams"
            )
        if (
            bool(per_expert_rates)
            and rate.operands_per_symbol == 1
            and rate.symbol_bits == 5
        ):
            raise ValueError(
                "coupled P8 prefill FC2 per-expert rates support only K2, p25, K3, "
                "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
            )
        super().__init__(
            scale_sandwich=True,
            full_coupled=True,
            trellis_bits=rate,
            per_expert_rates=bool(per_expert_rates),
        )
        self.fp16_route_output = False
        if (self.tile_m, self.tile_n, self.source_tile_m) != (64, 128, 64):
            raise ValueError("coupled P8 prefill FC2 requires M64/N128 physical tiles")
        self.shared_words = (self.shared_bytes + 3) // 4

        self.coop_etb_offset = 0
        self.coop_super_offset = 1552
        self.coop_eorder_offset = 3104
        self.coop_task_meta_offset = 4656
        self.coop_epi_offset = 4864
        self.coop_asfa_start = 4864

        self.coop_asfa_stages = 3
        self.coop_a_bytes = 128 * 64
        self.coop_sfa_offset = self.coop_a_bytes
        self.coop_sfb_offset = self.coop_sfa_offset + 512
        self.coop_asfa_bytes = self.coop_sfb_offset + 512  # 9,216 B

        self.coop_raw_b_start = (
            self.coop_asfa_start + self.coop_asfa_stages * self.coop_asfa_bytes
        )
        self.coop_b_bytes = 128 * rate.tile_u32
        self.coop_dec_b_start = self.coop_raw_b_start + 2 * self.coop_b_bytes
        self.coop_dec_b_slot_bytes = 4096

        # M256/N64 2-stage K64 ASFA + 2-slot K32 raw_B + 2-slot K32 dec_B
        # (<= 46.6 KiB, fits 2 CTAs/SM in 99 KiB dynamic SMEM)
        self.coop_n64_a_bytes = 256 * 64
        self.coop_n64_sfa_offset = self.coop_n64_a_bytes
        self.coop_n64_sfb_offset = self.coop_n64_sfa_offset + 1024
        self.coop_n64_asfa_bytes = (
            self.coop_n64_sfb_offset + 512
        )  # 17,920 B (fits N=128 CSF slot)
        self.coop_n64_raw_b_start = self.coop_asfa_start + 2 * self.coop_n64_asfa_bytes
        self.coop_n64_b_k32_bytes = 32 * rate.tile_u32  # 1,024 B at K4
        self.coop_n64_dec_b_start = (
            self.coop_n64_raw_b_start + 2 * self.coop_n64_b_k32_bytes
        )
        self.coop_n64_dec_b_slot_bytes = 2048

        self.coop_shared_bytes = max(
            self.coop_dec_b_start + 2 * self.coop_dec_b_slot_bytes,
            self.coop_n64_dec_b_start + 2 * self.coop_n64_dec_b_slot_bytes,
            self.coop_epi_offset + 32768,
        )
        self.coop_shared_words = (self.coop_shared_bytes + 3) // 4
        self.cold_m16_kernel = None
        if self.per_expert_rates and not getattr(self, "p8_down_remainder", False):
            from b12x.moe._shared.p8.kernels.policy_m32_fc2 import (
                P8GroupedM16CoupledFC2Kernel,
            )

            class _P8ColdM16FromM64FC2Kernel(P8GroupedM16CoupledFC2Kernel):
                source_tile_m = 64
                p8_cold_m16_from_m64 = True
                p8_use_pdl = True

            self.cold_m16_kernel = _P8ColdM16FromM64FC2Kernel(
                scale_sandwich=True,
                full_coupled=True,
                trellis_bits=rate,
                per_expert_rates=True,
            )

    @cute.jit
    def _build_fc2_row_valid_mask(self, lane: Int32, my_valid_rows: Int32) -> Int32:
        base_row = lane >> Int32(2)
        vm = Int32(0)
        for i in cutlass.range_constexpr(8):
            vm = vm | (
                _p8_fc2_lt_i32(base_row + Int32(i * 8), my_valid_rows) << Int32(i)
            )
        vm = vm | (_p8_fc2_lt_i32(lane, my_valid_rows) << Int32(8))
        vm = vm | (_p8_fc2_lt_i32(lane + Int32(32), my_valid_rows) << Int32(9))
        return vm

    @cute.jit
    def _stage_fc2_asfa_slice_masked(
        self,
        intermediate_u32: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        p_warp: Int32,
        lane: Int32,
        my_phys_row_base: Int32,
        my_valid_rows: Int32,
        valid_mask: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        sfb_tile_base: Int64,
        k64_slice: Int32,
        asfa_stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_row_group=None,
    ):
        asfa_base = cute.arch.make_warp_uniform(
            smem_base
            + Int32(self.coop_asfa_start)
            + asfa_stage * Int32(self.coop_asfa_bytes)
        )
        sfb_base = cute.arch.make_warp_uniform(asfa_base + Int32(self.coop_sfb_offset))

        my_a_base = cute.arch.make_warp_uniform(asfa_base + (p_warp << Int32(12)))
        my_sfa_base = cute.arch.make_warp_uniform(
            asfa_base + Int32(self.coop_sfa_offset) + (p_warp << Int32(8))
        )
        vec = lane & Int32(3)
        base_row = lane >> Int32(2)
        k_word_off = (k64_slice << Int32(4)) + (vec << Int32(2))
        for i in cutlass.range_constexpr(2):
            row = base_row + Int32(i * 8)
            phys_vec = vec ^ (row & Int32(3))
            src_word = row_base_word + row * words_per_row + k_word_off
            _p8_fc2_cp_async16_srcsize(
                my_a_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                get_ptr_as_int64(intermediate_u32, src_word),
                ((valid_mask >> Int32(i)) & Int32(1)) << Int32(4),
            )
        if my_valid_rows > Int32(16):
            for i in cutlass.range_constexpr(2, 4):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_word + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((valid_mask >> Int32(i)) & Int32(1)) << Int32(4),
                )
        if my_valid_rows > Int32(32):
            for i in cutlass.range_constexpr(4, 6):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_word + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((valid_mask >> Int32(i)) & Int32(1)) << Int32(4),
                )
        if my_valid_rows > Int32(48):
            for i in cutlass.range_constexpr(6, 8):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_word + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((valid_mask >> Int32(i)) & Int32(1)) << Int32(4),
                )
        sf_row_base = cute.arch.make_warp_uniform(
            rows_capacity * words_per_row
            + (k64_slice >> Int32(1)) * rows_capacity
            + my_phys_row_base
        )
        _p8_fc2_cp_async4_srcsize(
            my_sfa_base + (lane << Int32(2)),
            get_ptr_as_int64(intermediate_u32, sf_row_base + lane),
            ((valid_mask >> Int32(8)) & Int32(1)) << Int32(2),
        )
        lane_hi = lane + Int32(32)
        _p8_fc2_cp_async4_srcsize(
            my_sfa_base + (lane_hi << Int32(2)),
            get_ptr_as_int64(intermediate_u32, sf_row_base + lane_hi),
            ((valid_mask >> Int32(9)) & Int32(1)) << Int32(2),
        )

        if cute.arch.warp_idx() == Int32(4):
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0):
                    csf_sfb_base = cute.arch.make_warp_uniform(
                        smem_base
                        + Int32(self.coop_asfa_start)
                        + ((k64_slice >> Int32(1)) & Int32(1))
                        * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    k128_idx = k64_slice >> Int32(1)
                    csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(
                        Int32
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + k128_idx
                    cached_bounds = None
                    if cutlass.const_expr(csf_bounds is not None):
                        bf, be = Uint32(0), Uint32(0)
                        k128_lane = k128_idx & Int32(31)
                        k128_chunk = k128_idx >> Int32(5)
                        for chunk in cutlass.range_constexpr(
                            cute.size(csf_bounds, mode=[0])
                        ):
                            sf = cute.arch.shuffle_sync(csf_bounds[chunk, 0], k128_lane)
                            se = cute.arch.shuffle_sync(csf_bounds[chunk, 1], k128_lane)
                            if k128_chunk == Int32(chunk):
                                bf, be = sf, se
                        cached_bounds = (bf, be)
                    coords = (
                        (Int32(0), csf_row_group, k128_idx)
                        if cutlass.const_expr(csf_row_group is not None)
                        else None
                    )
                    self.csf_reader.stage_compressed(
                        down_sfb_rp.iterator,
                        csf_expert,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            csf_sfb_base,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                        bounds=cached_bounds,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                        coordinates=coords,
                    )
            else:
                sfb_src_word = sfb_tile_base + Int64(k64_slice >> Int32(1)) * Int64(256)
                cp_async4_shared_global_l2hint(
                    sfb_base + (lane << Int32(4)),
                    get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                    create_l2_evict_first_policy(),
                )

    @cute.jit
    def _stage_fc2_asfa_slice(
        self,
        intermediate_u32: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_warp: Int32,
        lane: Int32,
        my_phys_row_base: Int32,
        my_valid_rows: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        sfb_tile_base: Int64,
        k64_slice: Int32,
        asfa_stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_row_group=None,
    ):
        asfa_base = (
            smem_base
            + Int32(self.coop_asfa_start)
            + asfa_stage * Int32(self.coop_asfa_bytes)
        )
        sfb_base = asfa_base + Int32(self.coop_sfb_offset)

        if my_valid_rows > Int32(0):
            my_a_base = asfa_base + (p_warp << Int32(12))
            my_sfa_base = asfa_base + Int32(self.coop_sfa_offset) + (p_warp << Int32(8))
            vec = lane & Int32(3)
            base_row = lane >> Int32(2)
            k_word_off = (k64_slice << Int32(4)) + (vec << Int32(2))
            for i in cutlass.range_constexpr(4):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_word + row * words_per_row + k_word_off
                is_valid = _p8_fc2_lt_i32(row, my_valid_rows)
                cp_async4_shared_global_zfill(
                    my_a_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    is_valid,
                )
            if my_valid_rows > Int32(32):
                for i in cutlass.range_constexpr(4, 8):
                    row = base_row + Int32(i * 8)
                    phys_vec = vec ^ (row & Int32(3))
                    src_word = row_base_word + row * words_per_row + k_word_off
                    is_valid = _p8_fc2_lt_i32(row, my_valid_rows)
                    cp_async4_shared_global_zfill(
                        my_a_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                        is_valid,
                    )
            sf_row_base = (
                rows_capacity * words_per_row
                + (k64_slice >> Int32(1)) * rows_capacity
                + my_phys_row_base
            )
            is_vsf0 = _p8_fc2_lt_i32(lane, my_valid_rows)
            cp_async_u32_shared_global_zfill(
                my_sfa_base + (lane << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_row_base + lane),
                is_vsf0,
            )
            lane_hi = lane + Int32(32)
            is_vsf1 = _p8_fc2_lt_i32(lane_hi, my_valid_rows)
            cp_async_u32_shared_global_zfill(
                my_sfa_base + (lane_hi << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_row_base + lane_hi),
                is_vsf1,
            )

        if ptid < Int32(32):
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0):
                    csf_sfb_base = (
                        smem_base
                        + Int32(self.coop_asfa_start)
                        + ((k64_slice >> Int32(1)) & Int32(1))
                        * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(
                        Int32
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + (
                        k64_slice >> Int32(1)
                    )
                    self.csf_reader.stage_compressed(
                        down_sfb_rp.iterator,
                        csf_expert,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            csf_sfb_base,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        ptid,
                    )
            else:
                sfb_src_word = sfb_tile_base + Int64(k64_slice >> Int32(1)) * Int64(256)
                cp_async4_shared_global_l2hint(
                    sfb_base + (ptid << Int32(4)),
                    get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                    create_l2_evict_first_policy(),
                )

    @cute.jit
    def _producer_kloop_fc2_fixed_rate(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_warp: Int32,
        lane: Int32,
        c: Int32,
        pair_base: Int32,
        my_phys_row_base: Int32,
        my_valid_rows: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        b_tile_base: Int64,
        tr_k16_stride: Int32,
        sfb_tile_base: Int64,
        intermediate_k64_tiles: Int32,
        rate_code_const: cutlass.Constexpr[int],
        tile_u32_const: cutlass.Constexpr[int],
    ):
        smem_u = cute.arch.make_warp_uniform(smem_base)
        p_warp_u = cute.arch.make_warp_uniform(p_warp)
        pair_base_u = cute.arch.make_warp_uniform(pair_base)
        phys_row_u = cute.arch.make_warp_uniform(my_phys_row_base)
        valid_u = cute.arch.make_warp_uniform(my_valid_rows)
        rows_cap_u = cute.arch.make_warp_uniform(rows_capacity)
        wpr_u = cute.arch.make_warp_uniform(words_per_row)
        rbw_u = cute.arch.make_warp_uniform(row_base_word)
        tr_stride_u = cute.arch.make_warp_uniform(tr_k16_stride)
        k64_end_u = cute.arch.make_warp_uniform(intermediate_k64_tiles)

        # Hoist lane geometry and butterfly offsets ONCE outside the K-loop
        ia, ib, s2, s2_b, from_hi = w4a8_trellis_lane_geom_fast_fixed_rate(
            lane, rate_code_const
        )
        own_off = Int32(0)
        send_off = Int32(8 * int(tile_u32_const))
        if c >= Int32(2):
            own_off = Int32(8 * int(tile_u32_const))
            send_off = Int32(0)
        p0 = cute.arch.make_warp_uniform(pair_base_u)
        p1 = cute.arch.make_warp_uniform(pair_base_u + Int32(1))
        p2 = cute.arch.make_warp_uniform(pair_base_u + Int32(2))
        p3 = cute.arch.make_warp_uniform(pair_base_u + Int32(3))
        lane16 = lane << Int32(4)
        st_off0 = (p0 << Int32(9)) + lane16
        st_off1 = (p1 << Int32(9)) + lane16
        st_off2 = (p2 << Int32(9)) + lane16
        st_off3 = (p3 << Int32(9)) + lane16

        valid_mask = self._build_fc2_row_valid_mask(lane, valid_u)

        raw_b0 = cute.arch.make_warp_uniform(smem_u + Int32(self.coop_raw_b_start))
        raw_b1 = cute.arch.make_warp_uniform(raw_b0 + Int32(self.coop_b_bytes))

        csf_bounds = None
        csf_vo = None
        csf_base_word = None
        csf_row_group = None
        if cutlass.const_expr(self.csf_inline):
            csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(Int32)
            csf_row_group = (sfb_tile_base >> Int64(48)).to(Int32)
            csf_n_chunks = (self.csf_reader.plane.storage.column_groups + 31) // 32
            csf_bounds = cute.make_rmem_tensor(
                cute.make_layout((csf_n_chunks, 2)), Uint32
            )
            csf_vo = Int64(0)
            csf_base_word = Uint32(0)
            if cute.arch.warp_idx() == Int32(4):
                csf_vo = self.csf_reader.plane.group_value_offset(
                    down_sfb_rp.iterator, coherent=self.csf_reader.coherent
                )
                csf_base_word = self.csf_reader.prefetch_row_bases(
                    down_sfb_rp.iterator, csf_expert, csf_row_group, lane
                )
                csf_storage_u8 = cute.recast_ptr(
                    down_sfb_rp.iterator, dtype=cutlass.Uint8
                )
                for chunk in cutlass.range_constexpr(csf_n_chunks):
                    col = lane + Int32(chunk * 32)
                    if col < Int32(self.csf_reader.plane.storage.column_groups):
                        grp = (
                            csf_row_group
                            * Int32(self.csf_reader.plane.storage.column_groups)
                            + col
                        )
                        bf, be = self.csf_reader.plane.group_record_bounds(
                            csf_storage_u8,
                            csf_expert,
                            grp,
                            coherent=self.csf_reader.coherent,
                        )
                        csf_bounds[chunk, 0] = bf
                        csf_bounds[chunk, 1] = be

        self._stage_fc2_asfa_slice_masked(
            intermediate_u32,
            down_sfb_rp,
            smem_u,
            p_warp_u,
            lane,
            phys_row_u,
            valid_u,
            valid_mask,
            rows_cap_u,
            wpr_u,
            rbw_u,
            sfb_tile_base,
            Int32(0),
            Int32(0),
            csf_bounds,
            csf_vo,
            csf_base_word,
            csf_row_group,
        )
        w4a8_stage_trellis_b_tile_fixed_rate(
            down_rp, raw_b0, b_tile_base, tr_stride_u, tile_u32_const, ptid, 64, 4
        )
        cute.arch.cp_async_commit_group()

        if k64_end_u > Int32(1):
            self._stage_fc2_asfa_slice_masked(
                intermediate_u32,
                down_sfb_rp,
                smem_u,
                p_warp_u,
                lane,
                phys_row_u,
                valid_u,
                valid_mask,
                rows_cap_u,
                wpr_u,
                rbw_u,
                sfb_tile_base,
                Int32(1),
                Int32(1),
                csf_bounds,
                csf_vo,
                csf_base_word,
                csf_row_group,
            )
            w4a8_stage_trellis_b_tile_fixed_rate(
                down_rp,
                raw_b1,
                b_tile_base + Int64(4) * Int64(tr_stride_u),
                tr_stride_u,
                tile_u32_const,
                ptid,
                64,
                4,
            )
        cute.arch.cp_async_commit_group()

        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        load_asfa_stage = cute.arch.make_warp_uniform(Int32(2))
        while k64_slice < k64_end_u:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_fc2_bar_sync(5, 64)
            if cutlass.const_expr(self.csf_inline):
                if cute.arch.warp_idx() == Int32(4) and (k64_slice & Int32(1)) == Int32(
                    0
                ):
                    cur_sfb = (k64_slice >> Int32(1)) & Int32(1)
                    sfb_dst = (
                        smem_u
                        + Int32(self.coop_asfa_start)
                        + cur_sfb * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + (
                        k64_slice >> Int32(1)
                    )
                    self.csf_reader.expand_compressed(
                        down_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                    )

            b_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_raw_b_start)
                + (k64_slice & Int32(1)) * Int32(self.coop_b_bytes)
            )
            for kb in cutlass.range_constexpr(2):
                dec_slot_base = cute.arch.make_warp_uniform(
                    smem_u
                    + Int32(self.coop_dec_b_start + kb * self.coop_dec_b_slot_bytes)
                )
                kb16 = Int32(kb * 16)
                b0 = cute.arch.make_warp_uniform(
                    (kb16 + p0) * Int32(int(tile_u32_const))
                )
                b1 = cute.arch.make_warp_uniform(
                    (kb16 + p1) * Int32(int(tile_u32_const))
                )
                b2 = cute.arch.make_warp_uniform(
                    (kb16 + p2) * Int32(int(tile_u32_const))
                )
                b3 = cute.arch.make_warp_uniform(
                    (kb16 + p3) * Int32(int(tile_u32_const))
                )
                if cutlass.const_expr(
                    bool(self.per_expert_rates)
                    and (
                        str(self.trellis_alphabet) == "e2m1"
                        or (
                            str(self.trellis_alphabet) == "hybrid"
                            and int(rate_code_const) != 3
                        )
                    )
                ):
                    da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b0 + own_off, b0 + send_off, ia, ib
                    )
                    da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b1 + own_off, b1 + send_off, ia, ib
                    )
                    d0_p0, d0_p1 = (
                        w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                            da0, db0, dc0, dd0, lane, s2, s2_b, from_hi, rate_code_const
                        )
                    )
                    d1_p0, d1_p1 = (
                        w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                            da1, db1, dc1, dd1, lane, s2, s2_b, from_hi, rate_code_const
                        )
                    )
                    da2, db2, dc2, dd2 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b2 + own_off, b2 + send_off, ia, ib
                    )
                    da3, db3, dc3, dd3 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b3 + own_off, b3 + send_off, ia, ib
                    )
                    d2_p0, d2_p1 = (
                        w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                            da2, db2, dc2, dd2, lane, s2, s2_b, from_hi, rate_code_const
                        )
                    )
                    d3_p0, d3_p1 = (
                        w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                            da3, db3, dc3, dd3, lane, s2, s2_b, from_hi, rate_code_const
                        )
                    )
                    if k64_slice >= Int32(1):
                        _p8_fc2_bar_sync(3 + kb, 192)
                    _p8_fc2_st_shared_v2_u32(dec_slot_base + st_off0, d0_p0, d0_p1)
                    _p8_fc2_st_shared_v2_u32(dec_slot_base + st_off1, d1_p0, d1_p1)
                    _p8_fc2_st_shared_v2_u32(dec_slot_base + st_off2, d2_p0, d2_p1)
                    _p8_fc2_st_shared_v2_u32(dec_slot_base + st_off3, d3_p0, d3_p1)
                else:
                    if k64_slice >= Int32(1):
                        _p8_fc2_bar_sync(3 + kb, 192)
                    da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b0 + own_off, b0 + send_off, ia, ib
                    )
                    da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b1 + own_off, b1 + send_off, ia, ib
                    )
                    d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                        da0,
                        db0,
                        dc0,
                        dd0,
                        lane,
                        s2,
                        s2_b,
                        from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + st_off0, d0_0, d0_1, d0_2, d0_3
                    )
                    d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                        da1,
                        db1,
                        dc1,
                        dd1,
                        lane,
                        s2,
                        s2_b,
                        from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + st_off1, d1_0, d1_1, d1_2, d1_3
                    )
                    da2, db2, dc2, dd2 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b2 + own_off, b2 + send_off, ia, ib
                    )
                    da3, db3, dc3, dd3 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b3 + own_off, b3 + send_off, ia, ib
                    )
                    d2_0, d2_1, d2_2, d2_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                        da2,
                        db2,
                        dc2,
                        dd2,
                        lane,
                        s2,
                        s2_b,
                        from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + st_off2, d2_0, d2_1, d2_2, d2_3
                    )
                    d3_0, d3_1, d3_2, d3_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                        da3,
                        db3,
                        dc3,
                        dd3,
                        lane,
                        s2,
                        s2_b,
                        from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + st_off3, d3_0, d3_1, d3_2, d3_3
                    )
                _p8_fc2_bar_arrive(1 + kb, 192)

            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                if k64_slice == Int32(0):
                    _p8_fc2_bar_sync(5, 64)
            else:
                _p8_fc2_bar_sync(5, 64)
            load_slice = cute.arch.make_warp_uniform(k64_slice + Int32(2))
            if load_slice < k64_end_u:
                self._stage_fc2_asfa_slice_masked(
                    intermediate_u32,
                    down_sfb_rp,
                    smem_u,
                    p_warp_u,
                    lane,
                    phys_row_u,
                    valid_u,
                    valid_mask,
                    rows_cap_u,
                    wpr_u,
                    rbw_u,
                    sfb_tile_base,
                    load_slice,
                    load_asfa_stage,
                    csf_bounds,
                    csf_vo,
                    csf_base_word,
                    csf_row_group,
                )
                w4a8_stage_trellis_b_tile_fixed_rate(
                    down_rp,
                    b_base,
                    b_tile_base + Int64(load_slice << Int32(2)) * Int64(tr_stride_u),
                    tr_stride_u,
                    tile_u32_const,
                    ptid,
                    64,
                    4,
                )
            cute.arch.cp_async_commit_group()

            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))
            next_stage = cute.arch.make_warp_uniform(load_asfa_stage + Int32(1))
            if next_stage == Int32(3):
                next_stage = cute.arch.make_warp_uniform(Int32(0))
            load_asfa_stage = next_stage

    @cute.jit
    def _producer_kloop_fc2_generic(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_warp: Int32,
        lane: Int32,
        pair_base: Int32,
        my_phys_row_base: Int32,
        my_valid_rows: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        b_tile_base: Int64,
        tr_k16_stride: Int32,
        sfb_tile_base: Int64,
        intermediate_k64_tiles: Int32,
    ):
        if cutlass.const_expr(self.trellis_operands_per_symbol == 2):
            ia, ib, s2 = trellis128_pair_lane_geom(lane, 0, 4)
        else:
            ia, ib, s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
        tile_u32 = self.trellis_tile_u32
        lane16 = lane << Int32(4)
        raw_b0 = smem_base + Int32(self.coop_raw_b_start)
        raw_b1 = raw_b0 + Int32(self.coop_b_bytes)

        self._stage_fc2_asfa_slice(
            intermediate_u32,
            down_sfb_rp,
            smem_base,
            ptid,
            p_warp,
            lane,
            my_phys_row_base,
            my_valid_rows,
            rows_capacity,
            words_per_row,
            row_base_word,
            sfb_tile_base,
            Int32(0),
            Int32(0),
        )
        _w4a8_stage_trellis_b_tile_rate(
            down_rp,
            raw_b0,
            b_tile_base,
            tr_k16_stride,
            self.trellis_symbol_bits,
            self.trellis_operands_per_symbol,
            ptid,
            64,
            4,
        )
        cute.arch.cp_async_commit_group()

        if intermediate_k64_tiles > Int32(1):
            self._stage_fc2_asfa_slice(
                intermediate_u32,
                down_sfb_rp,
                smem_base,
                ptid,
                p_warp,
                lane,
                my_phys_row_base,
                my_valid_rows,
                rows_capacity,
                words_per_row,
                row_base_word,
                sfb_tile_base,
                Int32(1),
                Int32(1),
            )
            _w4a8_stage_trellis_b_tile_rate(
                down_rp,
                raw_b1,
                b_tile_base + Int64(4) * Int64(tr_k16_stride),
                tr_k16_stride,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                ptid,
                64,
                4,
            )
        cute.arch.cp_async_commit_group()

        k64_slice = Int32(0)
        load_asfa_stage = Int32(2)
        while k64_slice < intermediate_k64_tiles:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_fc2_bar_sync(5, 64)
            if cutlass.const_expr(self.csf_inline):
                if ptid < Int32(32) and (k64_slice & Int32(1)) == Int32(0):
                    cur_sfb = (k64_slice >> Int32(1)) & Int32(1)
                    sfb_dst = (
                        smem_base
                        + Int32(self.coop_asfa_start)
                        + cur_sfb * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + (
                        k64_slice >> Int32(1)
                    )
                    self.csf_reader.expand_compressed(
                        down_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        ptid,
                    )
            b_base = (
                smem_base
                + Int32(self.coop_raw_b_start)
                + (k64_slice & Int32(1)) * Int32(self.coop_b_bytes)
            )
            for kb in cutlass.range_constexpr(2):
                if k64_slice >= Int32(1):
                    _p8_fc2_bar_sync(3 + kb, 192)
                dec_slot_base = smem_base + Int32(
                    self.coop_dec_b_start + kb * self.coop_dec_b_slot_bytes
                )
                kb16 = Int32(kb * 16)
                for j in cutlass.range_constexpr(4):
                    pj = pair_base + Int32(j)
                    bj = (kb16 + pj) * Int32(tile_u32)
                    d0, d1, d2, d3 = w4a8_trellis_pair_words_rate_dispatch(
                        b_base,
                        lane,
                        bj,
                        bj + Int32(8 * tile_u32),
                        ia,
                        ib,
                        s2,
                        self.trellis_symbol_bits,
                        self.trellis_operands_per_symbol,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + (pj << Int32(9)) + lane16, d0, d1, d2, d3
                    )
                _p8_fc2_bar_arrive(1 + kb, 192)

            _p8_fc2_bar_sync(5, 64)
            load_slice = k64_slice + Int32(2)
            if load_slice < intermediate_k64_tiles:
                self._stage_fc2_asfa_slice(
                    intermediate_u32,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    sfb_tile_base,
                    load_slice,
                    load_asfa_stage,
                )
                _w4a8_stage_trellis_b_tile_rate(
                    down_rp,
                    b_base,
                    b_tile_base + Int64(load_slice << Int32(2)) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    self.trellis_symbol_bits,
                    self.trellis_operands_per_symbol,
                    ptid,
                    64,
                    4,
                )
            cute.arch.cp_async_commit_group()

            k64_slice += Int32(1)
            load_asfa_stage += Int32(1)
            if load_asfa_stage == Int32(3):
                load_asfa_stage = Int32(0)

    @cute.jit
    def _producer_run_fc2(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
    ):
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_base + Int32(self.coop_task_meta_offset) + z
        )
        tile0 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base)))
        tile1 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base + Int32(4))))
        expert_idx = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(16)))
        )
        output_tile = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(20)))
        )
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(28)))
        )
        valid1 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(32)))
        )
        intermediate_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(72)))
        )
        packed_output_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(76)))
        )
        rows_capacity = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(80)))
        )

        ptid = tid - Int32(128)
        p_warp = cute.arch.make_warp_uniform(warp_idx - Int32(4))
        lane = tid & Int32(31)
        c = lane & Int32(3)
        pair_base = cute.arch.make_warp_uniform(p_warp << Int32(2))
        intermediate_k64_tiles = cute.arch.make_warp_uniform(
            intermediate_tiles << Int32(1)
        )
        words_per_row = cute.arch.make_warp_uniform(intermediate_tiles * Int32(32))

        my_tile = tile0
        my_valid_rows = valid0
        if p_warp != Int32(0):
            my_tile = tile1
            my_valid_rows = valid1
        my_phys_row_base = cute.arch.make_warp_uniform(my_tile * Int32(64))
        row_base_word = cute.arch.make_warp_uniform(my_phys_row_base * words_per_row)

        sfb_tile_base = Int64(0)
        if p_warp == Int32(0):
            if cutlass.const_expr(self.csf_inline):
                base_grp = output_tile * Int32(
                    self.csf_reader.plane.storage.column_groups
                )
                sfb_tile_base = (
                    (Int64(output_tile) << Int64(48))
                    | (Int64(expert_idx) << Int64(32))
                    | Int64(base_grp)
                )
            else:
                packed_tile = cute.arch.make_warp_uniform(output_tile >> Int32(1))
                packed_half = cute.arch.make_warp_uniform(output_tile & Int32(1))
                sfb_tile_base = Int64(
                    (expert_idx * packed_output_tiles + packed_tile)
                    * intermediate_tiles
                    * Int32(256)
                    + packed_half * Int32(128)
                    + (lane << Int32(2))
                )

        # Dispatch rate_code ONCE outside the K-loop
        if cutlass.const_expr(self.per_expert_rates):
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_symbol_bits == 5
            ):
                raise ValueError(
                    "coupled P8 prefill FC2 per-expert rates support only K2, p25, K3, "
                    "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
                )
            rate_code = cute.arch.make_warp_uniform(expert_rate[expert_idx].to(Int32))
            task_expert_base = expert_base[expert_idx].to(Int64)
            if rate_code == Int32(0):
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    16
                )
                tr_k16_stride = packed_output_tiles * Int32(256)
                self._producer_kloop_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    0,
                    16,
                )
            elif rate_code == Int32(1):
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    20
                )
                tr_k16_stride = packed_output_tiles * Int32(320)
                self._producer_kloop_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    1,
                    20,
                )
            elif rate_code == Int32(2):
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    24
                )
                tr_k16_stride = packed_output_tiles * Int32(384)
                self._producer_kloop_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    2,
                    24,
                )
            else:
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    32
                )
                tr_k16_stride = packed_output_tiles * Int32(512)
                self._producer_kloop_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    3,
                    32,
                )
        else:
            tile_u32 = Int32(self.trellis_tile_u32)
            tr_k16_stride = packed_output_tiles * Int32(16) * tile_u32
            tr_eu = Int64(intermediate_tiles * Int32(8)) * Int64(tr_k16_stride)
            b_tile_base = Int64(expert_idx) * tr_eu + Int64(
                output_tile * Int32(8)
            ) * Int64(tile_u32)
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_bits in (2, 3, 4)
            ):
                rc_const = (
                    0
                    if self.trellis_bits == 2
                    else (2 if self.trellis_bits == 3 else 3)
                )
                self._producer_kloop_fc2_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    rc_const,
                    self.trellis_tile_u32,
                )
            else:
                self._producer_kloop_fc2_generic(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    pair_base,
                    my_phys_row_base,
                    my_valid_rows,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                )

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        if intermediate_k64_tiles >= Int32(1):
            _p8_fc2_bar_sync(3, 192)
            _p8_fc2_bar_sync(4, 192)
        _p8_fc2_bar_arrive(6, 192)

    @cute.jit
    def _stage_fc2_asfa_slice_m64_masked(
        self,
        intermediate_u32: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        lane: Int32,
        my_phys_row_base: Int32,
        valid0: Int32,
        b_a0: Int32,
        b_a1: Int32,
        b_sfa: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        sfb_tile_base: Int64,
        k64_slice: Int32,
        asfa_stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_row_group=None,
    ):
        asfa_base = cute.arch.make_warp_uniform(
            smem_base
            + Int32(self.coop_asfa_start)
            + asfa_stage * Int32(self.coop_asfa_bytes)
        )
        sfb_base = cute.arch.make_warp_uniform(asfa_base + Int32(self.coop_sfb_offset))

        vec = ptid & Int32(3)
        r0 = ptid >> Int32(2)
        r1 = r0 + Int32(32)
        phys_vec = vec ^ (r0 & Int32(3))
        k_word_off = (k64_slice << Int32(4)) + (vec << Int32(2))
        w_idx = cute.arch.warp_idx()
        if w_idx < Int32(4) or valid0 > Int32(16):
            _p8_fc2_cp_async16_srcsize(
                asfa_base + (r0 << Int32(6)) + (phys_vec << Int32(4)),
                get_ptr_as_int64(
                    intermediate_u32, row_base_word + r0 * words_per_row + k_word_off
                ),
                b_a0,
            )
        if valid0 > Int32(32):
            if w_idx < Int32(4) or valid0 > Int32(48):
                _p8_fc2_cp_async16_srcsize(
                    asfa_base + (r1 << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(
                        intermediate_u32,
                        row_base_word + r1 * words_per_row + k_word_off,
                    ),
                    b_a1,
                )

        if w_idx < Int32(4):
            my_sfa_base = cute.arch.make_warp_uniform(
                asfa_base + Int32(self.coop_sfa_offset)
            )
            sf_row_base = cute.arch.make_warp_uniform(
                rows_capacity * words_per_row
                + (k64_slice >> Int32(1)) * rows_capacity
                + my_phys_row_base
            )
            _p8_fc2_cp_async4_srcsize(
                my_sfa_base + (ptid << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_row_base + ptid),
                b_sfa,
            )

        if w_idx == Int32(3):
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0):
                    csf_sfb_base = cute.arch.make_warp_uniform(
                        smem_base
                        + Int32(self.coop_asfa_start)
                        + ((k64_slice >> Int32(1)) & Int32(1))
                        * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    k128_idx = k64_slice >> Int32(1)
                    csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(
                        Int32
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + k128_idx
                    cached_bounds = None
                    if cutlass.const_expr(csf_bounds is not None):
                        bf, be = Uint32(0), Uint32(0)
                        k128_lane = k128_idx & Int32(31)
                        k128_chunk = k128_idx >> Int32(5)
                        for chunk in cutlass.range_constexpr(
                            cute.size(csf_bounds, mode=[0])
                        ):
                            sf = cute.arch.shuffle_sync(csf_bounds[chunk, 0], k128_lane)
                            se = cute.arch.shuffle_sync(csf_bounds[chunk, 1], k128_lane)
                            if k128_chunk == Int32(chunk):
                                bf, be = sf, se
                        cached_bounds = (bf, be)
                    coords = (
                        (Int32(0), csf_row_group, k128_idx)
                        if cutlass.const_expr(csf_row_group is not None)
                        else None
                    )
                    self.csf_reader.stage_compressed(
                        down_sfb_rp.iterator,
                        csf_expert,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            csf_sfb_base,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                        bounds=cached_bounds,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                        coordinates=coords,
                    )
            else:
                sfb_src_word = sfb_tile_base + Int64(k64_slice >> Int32(1)) * Int64(256)
                cp_async4_shared_global_l2hint(
                    sfb_base + (lane << Int32(4)),
                    get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                    create_l2_evict_first_policy(),
                )

    @cute.jit
    def _stage_fc2_asfa_slice_m64(
        self,
        intermediate_u32: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        p_warp: Int32,
        lane: Int32,
        my_phys_row_base: Int32,
        valid0: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        sfb_tile_base: Int64,
        k64_slice: Int32,
        asfa_stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_row_group=None,
    ):
        asfa_base = (
            smem_base
            + Int32(self.coop_asfa_start)
            + asfa_stage * Int32(self.coop_asfa_bytes)
        )
        sfb_base = asfa_base + Int32(self.coop_sfb_offset)

        if p_warp == Int32(0) and valid0 > Int32(0):
            my_sfa_base = asfa_base + Int32(self.coop_sfa_offset)
            vec = lane & Int32(3)
            base_row = lane >> Int32(2)
            k_word_off = (k64_slice << Int32(4)) + (vec << Int32(2))
            for i in cutlass.range_constexpr(4):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_word + row * words_per_row + k_word_off
                is_valid = _p8_fc2_lt_i32(row, valid0)
                cp_async4_shared_global_zfill(
                    asfa_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    is_valid,
                )
            if valid0 > Int32(32):
                for i in cutlass.range_constexpr(4, 8):
                    row = base_row + Int32(i * 8)
                    phys_vec = vec ^ (row & Int32(3))
                    src_word = row_base_word + row * words_per_row + k_word_off
                    is_valid = _p8_fc2_lt_i32(row, valid0)
                    cp_async4_shared_global_zfill(
                        asfa_base + (row << Int32(6)) + (phys_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                        is_valid,
                    )
            sf_row_base = (
                rows_capacity * words_per_row
                + (k64_slice >> Int32(1)) * rows_capacity
                + my_phys_row_base
            )
            is_vsf0 = _p8_fc2_lt_i32(lane, valid0)
            cp_async_u32_shared_global_zfill(
                my_sfa_base + (lane << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_row_base + lane),
                is_vsf0,
            )
            lane_hi = lane + Int32(32)
            is_vsf1 = _p8_fc2_lt_i32(lane_hi, valid0)
            cp_async_u32_shared_global_zfill(
                my_sfa_base + (lane_hi << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_row_base + lane_hi),
                is_vsf1,
            )

        if p_warp == Int32(1):
            if cutlass.const_expr(self.csf_inline):
                if (k64_slice & Int32(1)) == Int32(0):
                    csf_sfb_base = (
                        smem_base
                        + Int32(self.coop_asfa_start)
                        + ((k64_slice >> Int32(1)) & Int32(1))
                        * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    k128_idx = k64_slice >> Int32(1)
                    csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(
                        Int32
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + k128_idx
                    cached_bounds = None
                    if cutlass.const_expr(csf_bounds is not None):
                        bf, be = Uint32(0), Uint32(0)
                        k128_lane = k128_idx & Int32(31)
                        k128_chunk = k128_idx >> Int32(5)
                        for chunk in cutlass.range_constexpr(
                            cute.size(csf_bounds, mode=[0])
                        ):
                            sf = cute.arch.shuffle_sync(csf_bounds[chunk, 0], k128_lane)
                            se = cute.arch.shuffle_sync(csf_bounds[chunk, 1], k128_lane)
                            if k128_chunk == Int32(chunk):
                                bf, be = sf, se
                        cached_bounds = (bf, be)
                    coords = (
                        (Int32(0), csf_row_group, k128_idx)
                        if cutlass.const_expr(csf_row_group is not None)
                        else None
                    )
                    self.csf_reader.stage_compressed(
                        down_sfb_rp.iterator,
                        csf_expert,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            csf_sfb_base,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                        bounds=cached_bounds,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                        coordinates=coords,
                    )
            else:
                sfb_src_word = sfb_tile_base + Int64(k64_slice >> Int32(1)) * Int64(256)
                cp_async4_shared_global_l2hint(
                    sfb_base + (lane << Int32(4)),
                    get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                    create_l2_evict_first_policy(),
                )

    @cute.jit
    def _producer_kloop_fc2_m64_fixed_rate(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_warp: Int32,
        lane: Int32,
        c: Int32,
        pair_base: Int32,
        my_phys_row_base: Int32,
        valid0: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        b_tile_base: Int64,
        tr_k16_stride: Int32,
        sfb_tile_base: Int64,
        intermediate_k64_tiles: Int32,
        rate_code_const: cutlass.Constexpr[int],
        tile_u32_const: cutlass.Constexpr[int],
    ):
        smem_u = cute.arch.make_warp_uniform(smem_base)
        p_warp_u = cute.arch.make_warp_uniform(p_warp)
        pair_base_u = cute.arch.make_warp_uniform(pair_base)
        phys_row_u = cute.arch.make_warp_uniform(my_phys_row_base)
        valid0_u = cute.arch.make_warp_uniform(valid0)
        rows_cap_u = cute.arch.make_warp_uniform(rows_capacity)
        wpr_u = cute.arch.make_warp_uniform(words_per_row)
        rbw_u = cute.arch.make_warp_uniform(row_base_word)
        tr_stride_u = cute.arch.make_warp_uniform(tr_k16_stride)
        k64_end_u = cute.arch.make_warp_uniform(intermediate_k64_tiles)

        ia, ib, s2, s2_b, from_hi = w4a8_trellis_lane_geom_fast_fixed_rate(
            lane, rate_code_const
        )
        own_off = Int32(0)
        send_off = Int32(8 * int(tile_u32_const))
        if c >= Int32(2):
            own_off = Int32(8 * int(tile_u32_const))
            send_off = Int32(0)
        p0 = cute.arch.make_warp_uniform(pair_base_u)
        p1 = cute.arch.make_warp_uniform(pair_base_u + Int32(1))
        lane16 = lane << Int32(4)
        st_off0 = (p0 << Int32(9)) + lane16
        st_off1 = (p1 << Int32(9)) + lane16

        r0_m64 = ptid >> Int32(2)
        b_a0 = _p8_fc2_licm_fence_i32(_p8_fc2_lt_i32(r0_m64, valid0_u) << Int32(4))
        b_a1 = _p8_fc2_licm_fence_i32(
            _p8_fc2_lt_i32(r0_m64 + Int32(32), valid0_u) << Int32(4)
        )
        b_sfa = _p8_fc2_licm_fence_i32(_p8_fc2_lt_i32(ptid, valid0_u) << Int32(2))
        raw_b0 = cute.arch.make_warp_uniform(smem_u + Int32(self.coop_raw_b_start))
        raw_b1 = cute.arch.make_warp_uniform(raw_b0 + Int32(self.coop_b_bytes))

        csf_bounds = None
        csf_vo = None
        csf_base_word = None
        csf_row_group = None
        if cutlass.const_expr(self.csf_inline):
            csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(Int32)
            csf_row_group = (sfb_tile_base >> Int64(48)).to(Int32)
            csf_n_chunks = (self.csf_reader.plane.storage.column_groups + 31) // 32
            csf_bounds = cute.make_rmem_tensor(
                cute.make_layout((csf_n_chunks, 2)), Uint32
            )
            csf_vo = Int64(0)
            csf_base_word = Uint32(0)
            if p_warp_u == Int32(1):
                csf_vo = self.csf_reader.plane.group_value_offset(
                    down_sfb_rp.iterator, coherent=self.csf_reader.coherent
                )
                csf_base_word = self.csf_reader.prefetch_row_bases(
                    down_sfb_rp.iterator, csf_expert, csf_row_group, lane
                )
                csf_storage_u8 = cute.recast_ptr(
                    down_sfb_rp.iterator, dtype=cutlass.Uint8
                )
                for chunk in cutlass.range_constexpr(csf_n_chunks):
                    col = lane + Int32(chunk * 32)
                    if col < Int32(self.csf_reader.plane.storage.column_groups):
                        grp = (
                            csf_row_group
                            * Int32(self.csf_reader.plane.storage.column_groups)
                            + col
                        )
                        bf, be = self.csf_reader.plane.group_record_bounds(
                            csf_storage_u8,
                            csf_expert,
                            grp,
                            coherent=self.csf_reader.coherent,
                        )
                        csf_bounds[chunk, 0] = bf
                        csf_bounds[chunk, 1] = be

        self._stage_fc2_asfa_slice_m64_masked(
            intermediate_u32,
            down_sfb_rp,
            smem_u,
            ptid,
            lane,
            phys_row_u,
            valid0_u,
            b_a0,
            b_a1,
            b_sfa,
            rows_cap_u,
            wpr_u,
            rbw_u,
            sfb_tile_base,
            Int32(0),
            Int32(0),
            csf_bounds,
            csf_vo,
            csf_base_word,
            csf_row_group,
        )
        w4a8_stage_trellis_b_tile_fixed_rate(
            down_rp, raw_b0, b_tile_base, tr_stride_u, tile_u32_const, ptid, 128, 4
        )
        cute.arch.cp_async_commit_group()

        if k64_end_u > Int32(1):
            self._stage_fc2_asfa_slice_m64_masked(
                intermediate_u32,
                down_sfb_rp,
                smem_u,
                ptid,
                lane,
                phys_row_u,
                valid0_u,
                b_a0,
                b_a1,
                b_sfa,
                rows_cap_u,
                wpr_u,
                rbw_u,
                sfb_tile_base,
                Int32(1),
                Int32(1),
                csf_bounds,
                csf_vo,
                csf_base_word,
                csf_row_group,
            )
            w4a8_stage_trellis_b_tile_fixed_rate(
                down_rp,
                raw_b1,
                b_tile_base + Int64(4) * Int64(tr_stride_u),
                tr_stride_u,
                tile_u32_const,
                ptid,
                128,
                4,
            )
        cute.arch.cp_async_commit_group()

        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        load_asfa_stage = cute.arch.make_warp_uniform(Int32(2))
        while k64_slice < k64_end_u:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_fc2_bar_sync(5, 128)
            if cutlass.const_expr(self.csf_inline):
                if p_warp_u == Int32(1) and (k64_slice & Int32(1)) == Int32(0):
                    cur_sfb = (k64_slice >> Int32(1)) & Int32(1)
                    sfb_dst = (
                        smem_u
                        + Int32(self.coop_asfa_start)
                        + cur_sfb * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + (
                        k64_slice >> Int32(1)
                    )
                    self.csf_reader.expand_compressed(
                        down_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                    )

            b_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_raw_b_start)
                + (k64_slice & Int32(1)) * Int32(self.coop_b_bytes)
            )
            for kb in cutlass.range_constexpr(2):
                dec_slot_base = cute.arch.make_warp_uniform(
                    smem_u
                    + Int32(self.coop_dec_b_start + kb * self.coop_dec_b_slot_bytes)
                )
                kb16 = Int32(kb * 16)
                b0 = cute.arch.make_warp_uniform(
                    (kb16 + p0) * Int32(int(tile_u32_const))
                )
                b1 = cute.arch.make_warp_uniform(
                    (kb16 + p1) * Int32(int(tile_u32_const))
                )
                if cutlass.const_expr(
                    bool(self.per_expert_rates)
                    and (
                        str(self.trellis_alphabet) == "e2m1"
                        or (
                            str(self.trellis_alphabet) == "hybrid"
                            and int(rate_code_const) != 3
                        )
                    )
                ):
                    da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b0 + own_off, b0 + send_off, ia, ib
                    )
                    da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b1 + own_off, b1 + send_off, ia, ib
                    )
                    d0_p0, d0_p1 = (
                        w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                            da0, db0, dc0, dd0, lane, s2, s2_b, from_hi, rate_code_const
                        )
                    )
                    d1_p0, d1_p1 = (
                        w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                            da1, db1, dc1, dd1, lane, s2, s2_b, from_hi, rate_code_const
                        )
                    )
                    if k64_slice >= Int32(1):
                        _p8_fc2_bar_sync(3 + kb, 192)
                    _p8_fc2_st_shared_v2_u32(dec_slot_base + st_off0, d0_p0, d0_p1)
                    _p8_fc2_st_shared_v2_u32(dec_slot_base + st_off1, d1_p0, d1_p1)
                else:
                    if k64_slice >= Int32(1):
                        _p8_fc2_bar_sync(3 + kb, 192)
                    da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b0 + own_off, b0 + send_off, ia, ib
                    )
                    da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                        b_base, b1 + own_off, b1 + send_off, ia, ib
                    )
                    d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                        da0,
                        db0,
                        dc0,
                        dd0,
                        lane,
                        s2,
                        s2_b,
                        from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + st_off0, d0_0, d0_1, d0_2, d0_3
                    )
                    d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                        da1,
                        db1,
                        dc1,
                        dd1,
                        lane,
                        s2,
                        s2_b,
                        from_hi,
                        rate_code_const,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + st_off1, d1_0, d1_1, d1_2, d1_3
                    )
                _p8_fc2_bar_arrive(1 + kb, 192)

            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                if k64_slice == Int32(0):
                    _p8_fc2_bar_sync(5, 128)
            else:
                _p8_fc2_bar_sync(5, 128)
            load_slice = cute.arch.make_warp_uniform(k64_slice + Int32(2))
            if load_slice < k64_end_u:
                self._stage_fc2_asfa_slice_m64_masked(
                    intermediate_u32,
                    down_sfb_rp,
                    smem_u,
                    ptid,
                    lane,
                    phys_row_u,
                    valid0_u,
                    b_a0,
                    b_a1,
                    b_sfa,
                    rows_cap_u,
                    wpr_u,
                    rbw_u,
                    sfb_tile_base,
                    load_slice,
                    load_asfa_stage,
                    csf_bounds,
                    csf_vo,
                    csf_base_word,
                    csf_row_group,
                )
                w4a8_stage_trellis_b_tile_fixed_rate(
                    down_rp,
                    b_base,
                    b_tile_base + Int64(load_slice << Int32(2)) * Int64(tr_stride_u),
                    tr_stride_u,
                    tile_u32_const,
                    ptid,
                    128,
                    4,
                )
            cute.arch.cp_async_commit_group()

            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))
            next_stage = cute.arch.make_warp_uniform(load_asfa_stage + Int32(1))
            if next_stage == Int32(3):
                next_stage = cute.arch.make_warp_uniform(Int32(0))
            load_asfa_stage = next_stage

    @cute.jit
    def _producer_kloop_fc2_m64_generic(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_warp: Int32,
        lane: Int32,
        pair_base: Int32,
        my_phys_row_base: Int32,
        valid0: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_word: Int32,
        b_tile_base: Int64,
        tr_k16_stride: Int32,
        sfb_tile_base: Int64,
        intermediate_k64_tiles: Int32,
    ):
        if cutlass.const_expr(self.trellis_operands_per_symbol == 2):
            ia, ib, s2 = trellis128_pair_lane_geom(lane, 0, 4)
        else:
            ia, ib, s2 = _w4a8_trellis_lane_geom(lane, self.trellis_bits)
        tile_u32 = self.trellis_tile_u32
        lane16 = lane << Int32(4)
        raw_b0 = smem_base + Int32(self.coop_raw_b_start)
        raw_b1 = raw_b0 + Int32(self.coop_b_bytes)

        self._stage_fc2_asfa_slice_m64(
            intermediate_u32,
            down_sfb_rp,
            smem_base,
            p_warp,
            lane,
            my_phys_row_base,
            valid0,
            rows_capacity,
            words_per_row,
            row_base_word,
            sfb_tile_base,
            Int32(0),
            Int32(0),
        )
        if ptid < Int32(64):
            _w4a8_stage_trellis_b_tile_rate(
                down_rp,
                raw_b0,
                b_tile_base,
                tr_k16_stride,
                self.trellis_symbol_bits,
                self.trellis_operands_per_symbol,
                ptid,
                64,
                4,
            )
        cute.arch.cp_async_commit_group()

        if intermediate_k64_tiles > Int32(1):
            self._stage_fc2_asfa_slice_m64(
                intermediate_u32,
                down_sfb_rp,
                smem_base,
                p_warp,
                lane,
                my_phys_row_base,
                valid0,
                rows_capacity,
                words_per_row,
                row_base_word,
                sfb_tile_base,
                Int32(1),
                Int32(1),
            )
            if ptid < Int32(64):
                _w4a8_stage_trellis_b_tile_rate(
                    down_rp,
                    raw_b1,
                    b_tile_base + Int64(4) * Int64(tr_k16_stride),
                    tr_k16_stride,
                    self.trellis_symbol_bits,
                    self.trellis_operands_per_symbol,
                    ptid,
                    64,
                    4,
                )
        cute.arch.cp_async_commit_group()

        k64_slice = Int32(0)
        load_asfa_stage = Int32(2)
        while k64_slice < intermediate_k64_tiles:
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_fc2_bar_sync(5, 128)
            if cutlass.const_expr(self.csf_inline):
                if p_warp == Int32(1) and (k64_slice & Int32(1)) == Int32(0):
                    cur_sfb = (k64_slice >> Int32(1)) & Int32(1)
                    sfb_dst = (
                        smem_base
                        + Int32(self.coop_asfa_start)
                        + cur_sfb * Int32(self.coop_asfa_bytes)
                        + Int32(self.coop_sfb_offset)
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + (
                        k64_slice >> Int32(1)
                    )
                    self.csf_reader.expand_compressed(
                        down_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                    )
            b_base = (
                smem_base
                + Int32(self.coop_raw_b_start)
                + (k64_slice & Int32(1)) * Int32(self.coop_b_bytes)
            )
            for kb in cutlass.range_constexpr(2):
                if k64_slice >= Int32(1):
                    _p8_fc2_bar_sync(3 + kb, 192)
                dec_slot_base = smem_base + Int32(
                    self.coop_dec_b_start + kb * self.coop_dec_b_slot_bytes
                )
                kb16 = Int32(kb * 16)
                for j in cutlass.range_constexpr(2):
                    pj = pair_base + Int32(j)
                    bj = (kb16 + pj) * Int32(tile_u32)
                    d0, d1, d2, d3 = w4a8_trellis_pair_words_rate_dispatch(
                        b_base,
                        lane,
                        bj,
                        bj + Int32(8 * tile_u32),
                        ia,
                        ib,
                        s2,
                        self.trellis_symbol_bits,
                        self.trellis_operands_per_symbol,
                        alphabet=self.trellis_alphabet,
                    )
                    _p8_fc2_st_shared_v4_u32(
                        dec_slot_base + (pj << Int32(9)) + lane16, d0, d1, d2, d3
                    )
                _p8_fc2_bar_arrive(1 + kb, 192)

            _p8_fc2_bar_sync(5, 128)
            load_slice = k64_slice + Int32(2)
            if load_slice < intermediate_k64_tiles:
                self._stage_fc2_asfa_slice_m64(
                    intermediate_u32,
                    down_sfb_rp,
                    smem_base,
                    p_warp,
                    lane,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    sfb_tile_base,
                    load_slice,
                    load_asfa_stage,
                )
                if ptid < Int32(64):
                    _w4a8_stage_trellis_b_tile_rate(
                        down_rp,
                        b_base,
                        b_tile_base
                        + Int64(load_slice << Int32(2)) * Int64(tr_k16_stride),
                        tr_k16_stride,
                        self.trellis_symbol_bits,
                        self.trellis_operands_per_symbol,
                        ptid,
                        64,
                        4,
                    )
            cute.arch.cp_async_commit_group()

            k64_slice += Int32(1)
            load_asfa_stage += Int32(1)
            if load_asfa_stage == Int32(3):
                load_asfa_stage = Int32(0)

    @cute.jit
    def _producer_run_fc2_m64(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        packed_output_tiles: Int32,
    ):
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_base + Int32(self.coop_task_meta_offset) + z
        )
        tile0 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base)))
        expert_idx = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(16)))
        )
        output_tile = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(20)))
        )
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(28)))
        )
        intermediate_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(72)))
        )
        packed_output_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(76)))
        )
        rows_capacity = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(80)))
        )

        ptid = tid - Int32(64)
        p_warp = cute.arch.make_warp_uniform(warp_idx - Int32(2))
        lane = tid & Int32(31)
        c = lane & Int32(3)
        pair_base = cute.arch.make_warp_uniform(p_warp << Int32(1))
        intermediate_k64_tiles = cute.arch.make_warp_uniform(
            intermediate_tiles << Int32(1)
        )
        words_per_row = cute.arch.make_warp_uniform(intermediate_tiles * Int32(32))

        my_phys_row_base = cute.arch.make_warp_uniform(tile0 * Int32(64))
        row_base_word = cute.arch.make_warp_uniform(my_phys_row_base * words_per_row)

        sfb_tile_base = Int64(0)
        if p_warp == Int32(1):
            if cutlass.const_expr(self.csf_inline):
                base_grp = output_tile * Int32(
                    self.csf_reader.plane.storage.column_groups
                )
                sfb_tile_base = (
                    (Int64(output_tile) << Int64(48))
                    | (Int64(expert_idx) << Int64(32))
                    | Int64(base_grp)
                )
            else:
                packed_tile = cute.arch.make_warp_uniform(output_tile >> Int32(1))
                packed_half = cute.arch.make_warp_uniform(output_tile & Int32(1))
                sfb_tile_base = Int64(
                    (expert_idx * packed_output_tiles + packed_tile)
                    * intermediate_tiles
                    * Int32(256)
                    + packed_half * Int32(128)
                    + (lane << Int32(2))
                )

        if cutlass.const_expr(self.per_expert_rates):
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_symbol_bits == 5
            ):
                raise ValueError(
                    "coupled P8 prefill FC2 per-expert rates support only K2, p25, K3, "
                    "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
                )
            rate_code = cute.arch.make_warp_uniform(expert_rate[expert_idx].to(Int32))
            task_expert_base = expert_base[expert_idx].to(Int64)
            if rate_code == Int32(0):
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    16
                )
                tr_k16_stride = packed_output_tiles * Int32(256)
                self._producer_kloop_fc2_m64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    0,
                    16,
                )
            elif rate_code == Int32(1):
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    20
                )
                tr_k16_stride = packed_output_tiles * Int32(320)
                self._producer_kloop_fc2_m64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    1,
                    20,
                )
            elif rate_code == Int32(2):
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    24
                )
                tr_k16_stride = packed_output_tiles * Int32(384)
                self._producer_kloop_fc2_m64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    2,
                    24,
                )
            else:
                b_tile_base = task_expert_base + Int64(output_tile * Int32(8)) * Int64(
                    32
                )
                tr_k16_stride = packed_output_tiles * Int32(512)
                self._producer_kloop_fc2_m64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    3,
                    32,
                )
        else:
            tile_u32 = Int32(self.trellis_tile_u32)
            tr_k16_stride = packed_output_tiles * Int32(16) * tile_u32
            tr_eu = Int64(intermediate_tiles * Int32(8)) * Int64(tr_k16_stride)
            b_tile_base = Int64(expert_idx) * tr_eu + Int64(
                output_tile * Int32(8)
            ) * Int64(tile_u32)
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_bits in (2, 3, 4)
            ):
                rc_const = (
                    0
                    if self.trellis_bits == 2
                    else (2 if self.trellis_bits == 3 else 3)
                )
                self._producer_kloop_fc2_m64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    rc_const,
                    self.trellis_tile_u32,
                )
            else:
                self._producer_kloop_fc2_m64_generic(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    pair_base,
                    my_phys_row_base,
                    valid0,
                    rows_capacity,
                    words_per_row,
                    row_base_word,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                )

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        if intermediate_k64_tiles >= Int32(1):
            _p8_fc2_bar_sync(3, 192)
            _p8_fc2_bar_sync(4, 192)
        _p8_fc2_bar_arrive(6, 192)

    @cute.jit
    def _mma_fc2_m16_n32_nt(
        self,
        facc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        d0_0: Uint32,
        d0_1: Uint32,
        d1_0: Uint32,
        d1_1: Uint32,
        d2_0: Uint32,
        d2_1: Uint32,
        d3_0: Uint32,
        d3_1: Uint32,
        sfb0: Uint32,
        sfb1: Uint32,
        sfb2: Uint32,
        sfb3: Uint32,
        blk_const: cutlass.Constexpr[int],
        nt_base_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        nt0 = int(nt_base_const)
        nt1 = int(nt_base_const) + 1
        nt2 = int(nt_base_const) + 2
        nt3 = int(nt_base_const) + 3
        blk = int(blk_const)
        asc = ld_shared_u32(sfa_lane_ptr + Int32(blk * 64)) >> scale_shift
        a_lo = a_lane_ptr + Int32(blk * 1024)
        a0, a2 = ld_shared_v2_u32(a_lo)
        a1, a3 = ld_shared_v2_u32(a_lo + Int32(512))

        mma_fn = (
            mxfp8_mma_m16n8k32_f32_e2m1
            if cutlass.const_expr(use_e2m1)
            else mxfp8_mma_m16n8k32_f32_e4m3
        )
        f0 = facc[blk][nt0]
        r0, r1, r2, r3 = mma_fn(
            f0[0],
            f0[1],
            f0[2],
            f0[3],
            a0,
            a1,
            a2,
            a3,
            d0_0,
            d0_1,
            asc,
            sfb0,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f0[0], f0[1], f0[2], f0[3] = r0, r1, r2, r3

        f1 = facc[blk][nt1]
        r0, r1, r2, r3 = mma_fn(
            f1[0],
            f1[1],
            f1[2],
            f1[3],
            a0,
            a1,
            a2,
            a3,
            d1_0,
            d1_1,
            asc,
            sfb1,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f1[0], f1[1], f1[2], f1[3] = r0, r1, r2, r3

        f2 = facc[blk][nt2]
        r0, r1, r2, r3 = mma_fn(
            f2[0],
            f2[1],
            f2[2],
            f2[3],
            a0,
            a1,
            a2,
            a3,
            d2_0,
            d2_1,
            asc,
            sfb2,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f2[0], f2[1], f2[2], f2[3] = r0, r1, r2, r3

        f3 = facc[blk][nt3]
        r0, r1, r2, r3 = mma_fn(
            f3[0],
            f3[1],
            f3[2],
            f3[3],
            a0,
            a1,
            a2,
            a3,
            d3_0,
            d3_1,
            asc,
            sfb3,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f3[0], f3[1], f3[2], f3[3] = r0, r1, r2, r3

    @cute.jit
    def _mma_fc2_m64_masked_n32_nt(
        self,
        facc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        d0_0: Uint32,
        d0_1: Uint32,
        d1_0: Uint32,
        d1_1: Uint32,
        d2_0: Uint32,
        d2_1: Uint32,
        d3_0: Uint32,
        d3_1: Uint32,
        sfb0: Uint32,
        sfb1: Uint32,
        sfb2: Uint32,
        sfb3: Uint32,
        m_mask: Int32,
        nt_base_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        self._mma_fc2_m16_n32_nt(
            facc,
            a_lane_ptr,
            sfa_lane_ptr,
            scale_shift,
            d0_0,
            d0_1,
            d1_0,
            d1_1,
            d2_0,
            d2_1,
            d3_0,
            d3_1,
            sfb0,
            sfb1,
            sfb2,
            sfb3,
            0,
            nt_base_const,
            kb_const,
            use_e2m1,
        )
        if (m_mask & Int32(1)) != Int32(0):
            self._mma_fc2_m16_n32_nt(
                facc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                1,
                nt_base_const,
                kb_const,
                use_e2m1,
            )
        if (m_mask & Int32(2)) != Int32(0):
            self._mma_fc2_m16_n32_nt(
                facc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                2,
                nt_base_const,
                kb_const,
                use_e2m1,
            )
        if (m_mask & Int32(4)) != Int32(0):
            self._mma_fc2_m16_n32_nt(
                facc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                3,
                nt_base_const,
                kb_const,
                use_e2m1,
            )

    @cute.jit
    def _consumer_kloop_fc2_m64(
        self,
        facc,
        smem_u: Int32,
        warp_u: Int32,
        m_mask: Int32,
        dec_b0_u: Int32,
        dec_b1_u: Int32,
        k64_end: Int32,
        use_e2m1: cutlass.Constexpr[bool],
    ):
        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        asfa_stage = cute.arch.make_warp_uniform(Int32(0))
        while k64_slice < k64_end:
            _p8_fc2_bar_sync(1, 192)

            asfa_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_asfa_start)
                + asfa_stage * Int32(self.coop_asfa_bytes)
            )
            sfa_base_u = cute.arch.make_warp_uniform(
                asfa_base + Int32(self.coop_sfa_offset)
            )
            sfb_asfa_base = (
                cute.arch.make_warp_uniform(
                    smem_u
                    + Int32(self.coop_asfa_start)
                    + ((k64_slice >> Int32(1)) & Int32(1)) * Int32(self.coop_asfa_bytes)
                )
                if cutlass.const_expr(self.csf_inline)
                else asfa_base
            )
            sfb_base_u = cute.arch.make_warp_uniform(
                sfb_asfa_base + Int32(self.coop_sfb_offset) + (warp_u << Int32(8))
            )
            scale_shift = cute.arch.make_warp_uniform(
                Uint32(k64_slice & Int32(1)) * Uint32(16)
            )

            ln = _p8_fc2_laneid_dep(Uint32(k64_slice))
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            sfb0 = ld_shared_u32(sfb_ptr0) >> scale_shift
            sfb1 = ld_shared_u32(sfb_ptr0 + Int32(32)) >> scale_shift
            sfb2 = ld_shared_u32(sfb_ptr0 + Int32(64)) >> scale_shift
            sfb3 = ld_shared_u32(sfb_ptr0 + Int32(96)) >> scale_shift
            d0_0, d0_1, d1_0, d1_1 = _p8_fc2_ld_dec_b_pair(dec_ptr0, use_e2m1)
            d2_0, d2_1, d3_0, d3_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr0 + Int32(512), use_e2m1
            )
            ln_a = _p8_fc2_laneid_dep(sfb0)
            sfa_ptr0 = sfa_base_u + (ln_a & Int32(28)) + ((ln_a & Int32(1)) << Int32(5))
            u_phys0 = ((ln_a >> Int32(1)) & Int32(1)) ^ ((ln_a >> Int32(2)) & Int32(3))
            a_ptr0 = (
                asfa_base
                + ((ln_a & Int32(28)) << Int32(4))
                + ((ln_a & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            self._mma_fc2_m64_masked_n32_nt(
                facc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                m_mask,
                0,
                0,
                use_e2m1,
            )

            ln = _p8_fc2_laneid_dep(d0_0)
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            sfb4 = ld_shared_u32(sfb_ptr0 + Int32(128)) >> scale_shift
            sfb5 = ld_shared_u32(sfb_ptr0 + Int32(160)) >> scale_shift
            sfb6 = ld_shared_u32(sfb_ptr0 + Int32(192)) >> scale_shift
            sfb7 = ld_shared_u32(sfb_ptr0 + Int32(224)) >> scale_shift
            d4_0, d4_1, d5_0, d5_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr0 + Int32(1024), use_e2m1
            )
            d6_0, d6_1, d7_0, d7_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr0 + Int32(1536), use_e2m1
            )
            ln_a = _p8_fc2_laneid_dep(sfb4)
            sfa_ptr0 = sfa_base_u + (ln_a & Int32(28)) + ((ln_a & Int32(1)) << Int32(5))
            u_phys0 = ((ln_a >> Int32(1)) & Int32(1)) ^ ((ln_a >> Int32(2)) & Int32(3))
            a_ptr0 = (
                asfa_base
                + ((ln_a & Int32(28)) << Int32(4))
                + ((ln_a & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            self._mma_fc2_m64_masked_n32_nt(
                facc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                d4_0,
                d4_1,
                d5_0,
                d5_1,
                d6_0,
                d6_1,
                d7_0,
                d7_1,
                sfb4,
                sfb5,
                sfb6,
                sfb7,
                m_mask,
                4,
                0,
                use_e2m1,
            )
            _p8_fc2_bar_arrive(3, 192)

            _p8_fc2_bar_sync(2, 192)
            ln = _p8_fc2_laneid_dep(d4_0)
            sfb_ptr1 = sfb_base_u + (ln & Int32(28))
            dec_ptr1 = dec_b1_u + (ln << Int32(4))
            sfb0 = ld_shared_u32(sfb_ptr1) >> scale_shift
            sfb1 = ld_shared_u32(sfb_ptr1 + Int32(32)) >> scale_shift
            sfb2 = ld_shared_u32(sfb_ptr1 + Int32(64)) >> scale_shift
            sfb3 = ld_shared_u32(sfb_ptr1 + Int32(96)) >> scale_shift
            d0_0, d0_1, d1_0, d1_1 = _p8_fc2_ld_dec_b_pair(dec_ptr1, use_e2m1)
            d2_0, d2_1, d3_0, d3_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr1 + Int32(512), use_e2m1
            )
            ln_a = _p8_fc2_laneid_dep(sfb0)
            sfa_ptr1 = sfa_base_u + (ln_a & Int32(28)) + ((ln_a & Int32(1)) << Int32(5))
            u_phys0 = ((ln_a >> Int32(1)) & Int32(1)) ^ ((ln_a >> Int32(2)) & Int32(3))
            a_ptr1 = (
                asfa_base
                + ((ln_a & Int32(28)) << Int32(4))
                + ((ln_a & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            ) ^ Int32(32)
            self._mma_fc2_m64_masked_n32_nt(
                facc,
                a_ptr1,
                sfa_ptr1,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                m_mask,
                0,
                1,
                use_e2m1,
            )

            ln = _p8_fc2_laneid_dep(d0_0)
            sfb_ptr1 = sfb_base_u + (ln & Int32(28))
            dec_ptr1 = dec_b1_u + (ln << Int32(4))
            sfb4 = ld_shared_u32(sfb_ptr1 + Int32(128)) >> scale_shift
            sfb5 = ld_shared_u32(sfb_ptr1 + Int32(160)) >> scale_shift
            sfb6 = ld_shared_u32(sfb_ptr1 + Int32(192)) >> scale_shift
            sfb7 = ld_shared_u32(sfb_ptr1 + Int32(224)) >> scale_shift
            d4_0, d4_1, d5_0, d5_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr1 + Int32(1024), use_e2m1
            )
            d6_0, d6_1, d7_0, d7_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr1 + Int32(1536), use_e2m1
            )
            ln_a = _p8_fc2_laneid_dep(sfb4)
            sfa_ptr1 = sfa_base_u + (ln_a & Int32(28)) + ((ln_a & Int32(1)) << Int32(5))
            u_phys0 = ((ln_a >> Int32(1)) & Int32(1)) ^ ((ln_a >> Int32(2)) & Int32(3))
            a_ptr1 = (
                asfa_base
                + ((ln_a & Int32(28)) << Int32(4))
                + ((ln_a & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            ) ^ Int32(32)
            self._mma_fc2_m64_masked_n32_nt(
                facc,
                a_ptr1,
                sfa_ptr1,
                scale_shift,
                d4_0,
                d4_1,
                d5_0,
                d5_1,
                d6_0,
                d6_1,
                d7_0,
                d7_1,
                sfb4,
                sfb5,
                sfb6,
                sfb7,
                m_mask,
                4,
                1,
                use_e2m1,
            )
            _p8_fc2_bar_arrive(4, 192)

            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))
            next_stage = cute.arch.make_warp_uniform(asfa_stage + Int32(1))
            if next_stage == Int32(3):
                next_stage = cute.arch.make_warp_uniform(Int32(0))
            asfa_stage = next_stage

    @cute.jit
    def _consumer_run_fc2_m64(
        self,
        smem_base: Int32,
        warp_idx: Int32,
        intermediate_k64_tiles: Int32,
    ):
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(8))
            for _blk in range(4)
        )
        for blk in cutlass.range_constexpr(4):
            for nt in cutlass.range_constexpr(8):
                facc[blk][nt].fill(0.0)

        smem_u = cute.arch.make_warp_uniform(smem_base)
        warp_u = cute.arch.make_warp_uniform(warp_idx)
        m_mask = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 44)))
        )
        dec_b0_u = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_dec_b_start) + (warp_u << Int32(11))
        )
        dec_b1_u = cute.arch.make_warp_uniform(
            dec_b0_u + Int32(self.coop_dec_b_slot_bytes)
        )
        k64_end = cute.arch.make_warp_uniform(intermediate_k64_tiles)
        if cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "e2m1"
        ):
            self._consumer_kloop_fc2_m64(
                facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, True
            )
        elif cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "hybrid"
        ):
            is_e2m1 = cute.arch.make_warp_uniform(
                Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 92)))
            )
            if is_e2m1 != Int32(0):
                self._consumer_kloop_fc2_m64(
                    facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, True
                )
            else:
                self._consumer_kloop_fc2_m64(
                    facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, False
                )
        else:
            self._consumer_kloop_fc2_m64(
                facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, False
            )

        _p8_fc2_bar_sync(6, 192)
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_task_meta_offset) + z
        )
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(28)))
        )
        down_scale_u32 = ld_shared_u32(meta_base + Int32(68))
        down_scale = _p8_fc2_u32_as_f32(down_scale_u32)
        physical_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_epi_offset)
        )
        ln_epi = _p8_fc2_laneid_dep(down_scale_u32)
        q_epi = ln_epi >> Int32(2)
        col_in_tile = warp_u * Int32(64) + ((ln_epi & Int32(3)) << Int32(1))
        for blk in cutlass.range_constexpr(4):
            if cutlass.const_expr(blk == 0):
                for nt in cutlass.range_constexpr(8):
                    col = col_in_tile + Int32(nt * 8)
                    fragment = facc[0][nt]
                    local_lo = q_epi
                    local_hi = local_lo + Int32(8)
                    if local_lo < valid0:
                        st_shared_u32(
                            physical_base
                            + (((local_lo << Int32(7)) + col) << Int32(1)),
                            _p8_pack_f32x2_to_half2(
                                down_scale * fragment[0],
                                down_scale * fragment[1],
                            ),
                        )
                    if local_hi < valid0:
                        st_shared_u32(
                            physical_base
                            + (((local_hi << Int32(7)) + col) << Int32(1)),
                            _p8_pack_f32x2_to_half2(
                                down_scale * fragment[2],
                                down_scale * fragment[3],
                            ),
                        )
            else:
                if valid0 > Int32(blk * 16):
                    for nt in cutlass.range_constexpr(8):
                        col = col_in_tile + Int32(nt * 8)
                        fragment = facc[blk][nt]
                        local_lo = Int32(blk * 16) + q_epi
                        local_hi = local_lo + Int32(8)
                        if local_lo < valid0:
                            st_shared_u32(
                                physical_base
                                + (((local_lo << Int32(7)) + col) << Int32(1)),
                                _p8_pack_f32x2_to_half2(
                                    down_scale * fragment[0],
                                    down_scale * fragment[1],
                                ),
                            )
                        if local_hi < valid0:
                            st_shared_u32(
                                physical_base
                                + (((local_hi << Int32(7)) + col) << Int32(1)),
                                _p8_pack_f32x2_to_half2(
                                    down_scale * fragment[2],
                                    down_scale * fragment[3],
                                ),
                            )

    @cute.jit
    def _mma_fc2_m16_n32(
        self,
        facc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        d0_0: Uint32,
        d0_1: Uint32,
        d1_0: Uint32,
        d1_1: Uint32,
        d2_0: Uint32,
        d2_1: Uint32,
        d3_0: Uint32,
        d3_1: Uint32,
        sfb0: Uint32,
        sfb1: Uint32,
        sfb2: Uint32,
        sfb3: Uint32,
        blk_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        blk = int(blk_const)
        asc = ld_shared_u32(sfa_lane_ptr + Int32(blk * 64)) >> scale_shift
        a_lo = a_lane_ptr + Int32(blk * 1024)
        a0, a2 = ld_shared_v2_u32(a_lo)
        a1, a3 = ld_shared_v2_u32(a_lo + Int32(512))

        mma_fn = (
            mxfp8_mma_m16n8k32_f32_e2m1
            if cutlass.const_expr(use_e2m1)
            else mxfp8_mma_m16n8k32_f32_e4m3
        )
        f0 = facc[blk][0]
        r0, r1, r2, r3 = mma_fn(
            f0[0],
            f0[1],
            f0[2],
            f0[3],
            a0,
            a1,
            a2,
            a3,
            d0_0,
            d0_1,
            asc,
            sfb0,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f0[0], f0[1], f0[2], f0[3] = r0, r1, r2, r3

        f1 = facc[blk][1]
        r0, r1, r2, r3 = mma_fn(
            f1[0],
            f1[1],
            f1[2],
            f1[3],
            a0,
            a1,
            a2,
            a3,
            d1_0,
            d1_1,
            asc,
            sfb1,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f1[0], f1[1], f1[2], f1[3] = r0, r1, r2, r3

        f2 = facc[blk][2]
        r0, r1, r2, r3 = mma_fn(
            f2[0],
            f2[1],
            f2[2],
            f2[3],
            a0,
            a1,
            a2,
            a3,
            d2_0,
            d2_1,
            asc,
            sfb2,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f2[0], f2[1], f2[2], f2[3] = r0, r1, r2, r3

        f3 = facc[blk][3]
        r0, r1, r2, r3 = mma_fn(
            f3[0],
            f3[1],
            f3[2],
            f3[3],
            a0,
            a1,
            a2,
            a3,
            d3_0,
            d3_1,
            asc,
            sfb3,
            bid_a=kb_const,
            bid_b=kb_const,
        )
        f3[0], f3[1], f3[2], f3[3] = r0, r1, r2, r3

    @cute.jit
    def _mma_fc2_m32_n32(
        self,
        facc,
        a_lane_ptr: Int32,
        sfa_lane_ptr: Int32,
        scale_shift: Uint32,
        d0_0: Uint32,
        d0_1: Uint32,
        d1_0: Uint32,
        d1_1: Uint32,
        d2_0: Uint32,
        d2_1: Uint32,
        d3_0: Uint32,
        d3_1: Uint32,
        sfb0: Uint32,
        sfb1: Uint32,
        sfb2: Uint32,
        sfb3: Uint32,
        blk_base_const: cutlass.Constexpr[int],
        kb_const: cutlass.Constexpr[int],
        use_e2m1: cutlass.Constexpr[bool] = False,
    ):
        for local_blk in cutlass.range_constexpr(2):
            self._mma_fc2_m16_n32(
                facc,
                a_lane_ptr,
                sfa_lane_ptr,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                int(blk_base_const) + local_blk,
                kb_const,
                use_e2m1,
            )

    @cute.jit
    def _store_fc2_epilogue_m16_n32(
        self,
        facc,
        physical_base: Int32,
        col_in_tile: Int32,
        q: Int32,
        down_scale: cutlass.Float32,
        row_limit: Int32,
        smem_row_off_const: cutlass.Constexpr[int],
        blk_const: cutlass.Constexpr[int],
        local_row_off_const: cutlass.Constexpr[int],
    ):
        blk = int(blk_const)
        for nt in cutlass.range_constexpr(4):
            col = col_in_tile + Int32(nt * 8)
            fragment = facc[blk][nt]
            local_lo = Int32(int(local_row_off_const)) + q
            local_hi = local_lo + Int32(8)
            if local_lo < row_limit:
                smem_lo = local_lo + Int32(int(smem_row_off_const))
                st_shared_u32(
                    physical_base + (((smem_lo << Int32(7)) + col) << Int32(1)),
                    _p8_pack_f32x2_to_half2(
                        down_scale * fragment[0],
                        down_scale * fragment[1],
                    ),
                )
            if local_hi < row_limit:
                smem_hi = local_hi + Int32(int(smem_row_off_const))
                st_shared_u32(
                    physical_base + (((smem_hi << Int32(7)) + col) << Int32(1)),
                    _p8_pack_f32x2_to_half2(
                        down_scale * fragment[2],
                        down_scale * fragment[3],
                    ),
                )

    @cute.jit
    def _store_fc2_epilogue_m32_n32(
        self,
        facc,
        physical_base: Int32,
        col_in_tile: Int32,
        q: Int32,
        down_scale: cutlass.Float32,
        row_limit: Int32,
        smem_row_off_const: cutlass.Constexpr[int],
        blk_base_const: cutlass.Constexpr[int],
        local_row_off_const: cutlass.Constexpr[int],
    ):
        for lb in cutlass.range_constexpr(2):
            self._store_fc2_epilogue_m16_n32(
                facc,
                physical_base,
                col_in_tile,
                q,
                down_scale,
                row_limit,
                smem_row_off_const,
                int(blk_base_const) + lb,
                int(local_row_off_const) + lb * 16,
            )

    @cute.jit
    def _consumer_kloop_fc2(
        self,
        facc,
        smem_u: Int32,
        warp_u: Int32,
        m_mask: Int32,
        dec_b0_u: Int32,
        dec_b1_u: Int32,
        k64_end: Int32,
        use_e2m1: cutlass.Constexpr[bool],
    ):
        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        asfa_stage = cute.arch.make_warp_uniform(Int32(0))
        while k64_slice < k64_end:
            _p8_fc2_bar_sync(1, 192)

            asfa_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_asfa_start)
                + asfa_stage * Int32(self.coop_asfa_bytes)
            )
            sfa_base_u = cute.arch.make_warp_uniform(
                asfa_base + Int32(self.coop_sfa_offset)
            )
            sfb_asfa_base = (
                cute.arch.make_warp_uniform(
                    smem_u
                    + Int32(self.coop_asfa_start)
                    + ((k64_slice >> Int32(1)) & Int32(1)) * Int32(self.coop_asfa_bytes)
                )
                if cutlass.const_expr(self.csf_inline)
                else asfa_base
            )
            sfb_base_u = cute.arch.make_warp_uniform(
                sfb_asfa_base + Int32(self.coop_sfb_offset) + (warp_u << Int32(7))
            )
            scale_shift = cute.arch.make_warp_uniform(
                Uint32(k64_slice & Int32(1)) * Uint32(16)
            )

            # kb = 0 from dec_b slot 0 (`valid1 > 0` guarantees `valid0 == 64`, so `blk 0..4` are unconditional)
            ln = _p8_fc2_laneid_dep(Uint32(k64_slice))
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            sfb0 = ld_shared_u32(sfb_ptr0) >> scale_shift
            sfb1 = ld_shared_u32(sfb_ptr0 + Int32(32)) >> scale_shift
            sfb2 = ld_shared_u32(sfb_ptr0 + Int32(64)) >> scale_shift
            sfb3 = ld_shared_u32(sfb_ptr0 + Int32(96)) >> scale_shift
            d0_0, d0_1, d1_0, d1_1 = _p8_fc2_ld_dec_b_pair(dec_ptr0, use_e2m1)
            d2_0, d2_1, d3_0, d3_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr0 + Int32(512), use_e2m1
            )
            ln_a0 = _p8_fc2_laneid_dep(sfb0)
            sfa_ptr0 = (
                sfa_base_u + (ln_a0 & Int32(28)) + ((ln_a0 & Int32(1)) << Int32(5))
            )
            u_phys0 = ((ln_a0 >> Int32(1)) & Int32(1)) ^ (
                (ln_a0 >> Int32(2)) & Int32(3)
            )
            a_ptr0 = (
                asfa_base
                + ((ln_a0 & Int32(28)) << Int32(4))
                + ((ln_a0 & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            self._mma_fc2_m32_n32(
                facc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                0,
                0,
                use_e2m1,
            )
            self._mma_fc2_m32_n32(
                facc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                2,
                0,
                use_e2m1,
            )
            self._mma_fc2_m16_n32(
                facc,
                a_ptr0,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                4,
                0,
                use_e2m1,
            )
            if (m_mask & Int32(16)) != Int32(0):
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    5,
                    0,
                    use_e2m1,
                )
            if (m_mask & Int32(32)) != Int32(0):
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    6,
                    0,
                    use_e2m1,
                )
            if (m_mask & Int32(64)) != Int32(0):
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    7,
                    0,
                    use_e2m1,
                )
            _p8_fc2_bar_arrive(3, 192)

            # kb = 1 from dec_b slot 1 (reuses sfb0..sfb3, sfa_ptr0, and a_ptr0 ^ 32)
            _p8_fc2_bar_sync(2, 192)
            ln = _p8_fc2_laneid_dep(d0_0)
            dec_ptr1 = dec_b1_u + (ln << Int32(4))
            d0_0, d0_1, d1_0, d1_1 = _p8_fc2_ld_dec_b_pair(dec_ptr1, use_e2m1)
            d2_0, d2_1, d3_0, d3_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr1 + Int32(512), use_e2m1
            )
            a_ptr1 = a_ptr0 ^ Int32(32)
            self._mma_fc2_m32_n32(
                facc,
                a_ptr1,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                0,
                1,
                use_e2m1,
            )
            self._mma_fc2_m32_n32(
                facc,
                a_ptr1,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                2,
                1,
                use_e2m1,
            )
            self._mma_fc2_m16_n32(
                facc,
                a_ptr1,
                sfa_ptr0,
                scale_shift,
                d0_0,
                d0_1,
                d1_0,
                d1_1,
                d2_0,
                d2_1,
                d3_0,
                d3_1,
                sfb0,
                sfb1,
                sfb2,
                sfb3,
                4,
                1,
                use_e2m1,
            )
            if (m_mask & Int32(16)) != Int32(0):
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    5,
                    1,
                    use_e2m1,
                )
            if (m_mask & Int32(32)) != Int32(0):
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    6,
                    1,
                    use_e2m1,
                )
            if (m_mask & Int32(64)) != Int32(0):
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    7,
                    1,
                    use_e2m1,
                )
            _p8_fc2_bar_arrive(4, 192)

            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))
            next_stage = cute.arch.make_warp_uniform(asfa_stage + Int32(1))
            if next_stage == Int32(3):
                next_stage = cute.arch.make_warp_uniform(Int32(0))
            asfa_stage = next_stage

    @cute.jit
    def _consumer_run_fc2(
        self,
        smem_base: Int32,
        warp_idx: Int32,
        intermediate_k64_tiles: Int32,
    ):
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(8)
        )
        for blk in cutlass.range_constexpr(8):
            for nt in cutlass.range_constexpr(4):
                facc[blk][nt].fill(0.0)

        smem_u = cute.arch.make_warp_uniform(smem_base)
        warp_u = cute.arch.make_warp_uniform(warp_idx)
        m_mask = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 44)))
        )
        dec_b0_u = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_dec_b_start) + (warp_u << Int32(10))
        )
        dec_b1_u = cute.arch.make_warp_uniform(
            dec_b0_u + Int32(self.coop_dec_b_slot_bytes)
        )
        k64_end = cute.arch.make_warp_uniform(intermediate_k64_tiles)
        if cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "e2m1"
        ):
            self._consumer_kloop_fc2(
                facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, True
            )
        elif cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "hybrid"
        ):
            is_e2m1 = cute.arch.make_warp_uniform(
                Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 92)))
            )
            if is_e2m1 != Int32(0):
                self._consumer_kloop_fc2(
                    facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, True
                )
            else:
                self._consumer_kloop_fc2(
                    facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, False
                )
        else:
            self._consumer_kloop_fc2(
                facc, smem_u, warp_u, m_mask, dec_b0_u, dec_b1_u, k64_end, False
            )

        _p8_fc2_bar_sync(6, 192)
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_task_meta_offset) + z
        )
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(28)))
        )
        valid1 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(32)))
        )
        down_scale_u32 = ld_shared_u32(meta_base + Int32(68))
        down_scale = _p8_fc2_u32_as_f32(down_scale_u32)
        physical_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_epi_offset)
        )
        ln_epi = _p8_fc2_laneid_dep(down_scale_u32)
        q_epi = ln_epi >> Int32(2)
        col_in_tile = warp_u * Int32(32) + ((ln_epi & Int32(3)) << Int32(1))
        self._store_fc2_epilogue_m32_n32(
            facc,
            physical_base,
            col_in_tile,
            q_epi,
            down_scale,
            valid0,
            0,
            0,
            0,
        )
        if valid0 > Int32(32):
            self._store_fc2_epilogue_m32_n32(
                facc,
                physical_base,
                col_in_tile,
                q_epi,
                down_scale,
                valid0,
                0,
                2,
                32,
            )
        if valid1 > Int32(0):
            self._store_fc2_epilogue_m16_n32(
                facc,
                physical_base,
                col_in_tile,
                q_epi,
                down_scale,
                valid1,
                64,
                4,
                0,
            )
            if valid1 > Int32(16):
                self._store_fc2_epilogue_m16_n32(
                    facc,
                    physical_base,
                    col_in_tile,
                    q_epi,
                    down_scale,
                    valid1,
                    64,
                    5,
                    16,
                )
            if valid1 > Int32(32):
                self._store_fc2_epilogue_m16_n32(
                    facc,
                    physical_base,
                    col_in_tile,
                    q_epi,
                    down_scale,
                    valid1,
                    64,
                    6,
                    32,
                )
            if valid1 > Int32(48):
                self._store_fc2_epilogue_m16_n32(
                    facc,
                    physical_base,
                    col_in_tile,
                    q_epi,
                    down_scale,
                    valid1,
                    64,
                    7,
                    48,
                )

    @cute.jit
    def _stage_fc2_asfa_slice_m256_n64(
        self,
        intermediate_u32: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        p_warp: Int32,
        lane: Int32,
        phys_row_a: Int32,
        phys_row_b: Int32,
        valid_a: Int32,
        valid_b: Int32,
        mask_a: Int32,
        mask_b: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_a: Int32,
        row_base_b: Int32,
        sfb_tile_base: Int64,
        k64_slice: Int32,
        asfa_stage: Int32,
        csf_bounds=None,
        csf_vo=None,
        csf_base_word=None,
        csf_row_group=None,
    ):
        asfa_base = cute.arch.make_warp_uniform(
            smem_base
            + Int32(self.coop_asfa_start)
            + asfa_stage * Int32(self.coop_n64_asfa_bytes)
        )
        sfb_base = cute.arch.make_warp_uniform(
            asfa_base + Int32(self.coop_n64_sfb_offset)
        )
        my_a0 = cute.arch.make_warp_uniform(asfa_base + (p_warp << Int32(13)))
        my_sfa0 = cute.arch.make_warp_uniform(
            asfa_base + Int32(self.coop_n64_sfa_offset) + (p_warp << Int32(9))
        )
        vec = lane & Int32(3)
        base_row = lane >> Int32(2)
        k_word_off = (k64_slice << Int32(4)) + (vec << Int32(2))
        sf_slice_base = cute.arch.make_warp_uniform(
            rows_capacity * words_per_row + (k64_slice >> Int32(1)) * rows_capacity
        )
        for i in cutlass.range_constexpr(2):
            row = base_row + Int32(i * 8)
            phys_vec = vec ^ (row & Int32(3))
            src_word = row_base_a + row * words_per_row + k_word_off
            _p8_fc2_cp_async16_srcsize(
                my_a0 + (row << Int32(6)) + (phys_vec << Int32(4)),
                get_ptr_as_int64(intermediate_u32, src_word),
                ((mask_a >> Int32(i)) & Int32(1)) << Int32(4),
            )
        if valid_a > Int32(16):
            for i in cutlass.range_constexpr(2, 4):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_a + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a0 + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((mask_a >> Int32(i)) & Int32(1)) << Int32(4),
                )
        if valid_a > Int32(32):
            for i in cutlass.range_constexpr(4, 6):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_a + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a0 + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((mask_a >> Int32(i)) & Int32(1)) << Int32(4),
                )
        if valid_a > Int32(48):
            for i in cutlass.range_constexpr(6, 8):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_a + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a0 + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((mask_a >> Int32(i)) & Int32(1)) << Int32(4),
                )
        sf_a = cute.arch.make_warp_uniform(sf_slice_base + phys_row_a)
        _p8_fc2_cp_async4_srcsize(
            my_sfa0 + (lane << Int32(2)),
            get_ptr_as_int64(intermediate_u32, sf_a + lane),
            ((mask_a >> Int32(8)) & Int32(1)) << Int32(2),
        )
        lane_hi = lane + Int32(32)
        _p8_fc2_cp_async4_srcsize(
            my_sfa0 + (lane_hi << Int32(2)),
            get_ptr_as_int64(intermediate_u32, sf_a + lane_hi),
            ((mask_a >> Int32(9)) & Int32(1)) << Int32(2),
        )
        if valid_b > Int32(0):
            my_a1 = cute.arch.make_warp_uniform(my_a0 + Int32(4096))
            my_sfa1 = cute.arch.make_warp_uniform(my_sfa0 + Int32(256))
            for i in cutlass.range_constexpr(2):
                row = base_row + Int32(i * 8)
                phys_vec = vec ^ (row & Int32(3))
                src_word = row_base_b + row * words_per_row + k_word_off
                _p8_fc2_cp_async16_srcsize(
                    my_a1 + (row << Int32(6)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                    ((mask_b >> Int32(i)) & Int32(1)) << Int32(4),
                )
            if valid_b > Int32(16):
                for i in cutlass.range_constexpr(2, 4):
                    row = base_row + Int32(i * 8)
                    phys_vec = vec ^ (row & Int32(3))
                    src_word = row_base_b + row * words_per_row + k_word_off
                    _p8_fc2_cp_async16_srcsize(
                        my_a1 + (row << Int32(6)) + (phys_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                        ((mask_b >> Int32(i)) & Int32(1)) << Int32(4),
                    )
            if valid_b > Int32(32):
                for i in cutlass.range_constexpr(4, 6):
                    row = base_row + Int32(i * 8)
                    phys_vec = vec ^ (row & Int32(3))
                    src_word = row_base_b + row * words_per_row + k_word_off
                    _p8_fc2_cp_async16_srcsize(
                        my_a1 + (row << Int32(6)) + (phys_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                        ((mask_b >> Int32(i)) & Int32(1)) << Int32(4),
                    )
            if valid_b > Int32(48):
                for i in cutlass.range_constexpr(6, 8):
                    row = base_row + Int32(i * 8)
                    phys_vec = vec ^ (row & Int32(3))
                    src_word = row_base_b + row * words_per_row + k_word_off
                    _p8_fc2_cp_async16_srcsize(
                        my_a1 + (row << Int32(6)) + (phys_vec << Int32(4)),
                        get_ptr_as_int64(intermediate_u32, src_word),
                        ((mask_b >> Int32(i)) & Int32(1)) << Int32(4),
                    )
            sf_b = cute.arch.make_warp_uniform(sf_slice_base + phys_row_b)
            _p8_fc2_cp_async4_srcsize(
                my_sfa1 + (lane << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_b + lane),
                ((mask_b >> Int32(8)) & Int32(1)) << Int32(2),
            )
            _p8_fc2_cp_async4_srcsize(
                my_sfa1 + (lane_hi << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_b + lane_hi),
                ((mask_b >> Int32(9)) & Int32(1)) << Int32(2),
            )
        if cutlass.const_expr(self.csf_inline):
            if p_warp == Int32(0) and (k64_slice & Int32(1)) == Int32(0):
                csf_sfb_base = cute.arch.make_warp_uniform(
                    smem_base
                    + Int32(self.coop_asfa_start)
                    + ((k64_slice >> Int32(1)) & Int32(1))
                    * Int32(self.coop_n64_asfa_bytes)
                    + Int32(self.coop_n64_sfb_offset)
                )
                k128_idx = k64_slice >> Int32(1)
                csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(Int32)
                csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + k128_idx
                cached_bounds = None
                if cutlass.const_expr(csf_bounds is not None):
                    bf, be = Uint32(0), Uint32(0)
                    k128_lane = k128_idx & Int32(31)
                    k128_chunk = k128_idx >> Int32(5)
                    for chunk in cutlass.range_constexpr(
                        cute.size(csf_bounds, mode=[0])
                    ):
                        sf = cute.arch.shuffle_sync(csf_bounds[chunk, 0], k128_lane)
                        se = cute.arch.shuffle_sync(csf_bounds[chunk, 1], k128_lane)
                        if k128_chunk == Int32(chunk):
                            bf, be = sf, se
                    cached_bounds = (bf, be)
                coords = (
                    (Int32(0), csf_row_group, k128_idx)
                    if cutlass.const_expr(csf_row_group is not None)
                    else None
                )
                self.csf_reader.stage_compressed(
                    down_sfb_rp.iterator,
                    csf_expert,
                    csf_group,
                    cute.make_ptr(
                        cutlass.Uint8,
                        csf_sfb_base,
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    ),
                    lane,
                    bounds=cached_bounds,
                    value_offset=csf_vo,
                    base_word=csf_base_word,
                    coordinates=coords,
                )
        elif p_warp == Int32(0) and lane < Int32(16):
            sfb_src_word = sfb_tile_base + Int64(k64_slice >> Int32(1)) * Int64(256)
            cp_async4_shared_global_l2hint(
                sfb_base + (lane << Int32(4)),
                get_ptr_as_int64(down_sfb_rp, sfb_src_word),
                create_l2_evict_first_policy(),
            )

    @cute.jit
    def _producer_kloop_fc2_m256_n64_fixed_rate(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        smem_base: Int32,
        ptid: Int32,
        p_warp: Int32,
        lane: Int32,
        c: Int32,
        pair_base: Int32,
        phys_row_a: Int32,
        phys_row_b: Int32,
        valid_a: Int32,
        valid_b: Int32,
        rows_capacity: Int32,
        words_per_row: Int32,
        row_base_a: Int32,
        row_base_b: Int32,
        b_tile_base: Int64,
        tr_k16_stride: Int32,
        sfb_tile_base: Int64,
        intermediate_k64_tiles: Int32,
        rate_code_const: cutlass.Constexpr[int],
        tile_u32_const: cutlass.Constexpr[int],
    ):
        smem_u = cute.arch.make_warp_uniform(smem_base)
        p_warp_u = cute.arch.make_warp_uniform(p_warp)
        pair_base_u = cute.arch.make_warp_uniform(pair_base)
        phys_a_u = cute.arch.make_warp_uniform(phys_row_a)
        phys_b_u = cute.arch.make_warp_uniform(phys_row_b)
        valid_a_u = cute.arch.make_warp_uniform(valid_a)
        valid_b_u = cute.arch.make_warp_uniform(valid_b)
        rows_cap_u = cute.arch.make_warp_uniform(rows_capacity)
        wpr_u = cute.arch.make_warp_uniform(words_per_row)
        rba_u = cute.arch.make_warp_uniform(row_base_a)
        rbb_u = cute.arch.make_warp_uniform(row_base_b)
        tr_stride_u = cute.arch.make_warp_uniform(tr_k16_stride)
        k64_end_u = cute.arch.make_warp_uniform(intermediate_k64_tiles)

        ia, ib, s2, s2_b, from_hi = w4a8_trellis_lane_geom_fast_fixed_rate(
            lane, rate_code_const
        )
        own_off = Int32(0)
        send_off = Int32(4 * int(tile_u32_const))
        if c >= Int32(2):
            own_off = Int32(4 * int(tile_u32_const))
            send_off = Int32(0)
        p0 = cute.arch.make_warp_uniform(pair_base_u)
        p1 = cute.arch.make_warp_uniform(pair_base_u + Int32(1))
        b0 = cute.arch.make_warp_uniform(p0 * Int32(int(tile_u32_const)))
        b1 = cute.arch.make_warp_uniform(p1 * Int32(int(tile_u32_const)))
        lane16 = lane << Int32(4)
        st_off0 = (p0 << Int32(9)) + lane16
        st_off1 = (p1 << Int32(9)) + lane16

        mask_a = self._build_fc2_row_valid_mask(lane, valid_a)
        mask_b = self._build_fc2_row_valid_mask(lane, valid_b_u)

        raw_b0 = cute.arch.make_warp_uniform(smem_u + Int32(self.coop_n64_raw_b_start))
        raw_b1 = cute.arch.make_warp_uniform(raw_b0 + Int32(self.coop_n64_b_k32_bytes))
        dec_b0 = cute.arch.make_warp_uniform(smem_u + Int32(self.coop_n64_dec_b_start))
        dec_b1 = cute.arch.make_warp_uniform(
            dec_b0 + Int32(self.coop_n64_dec_b_slot_bytes)
        )

        csf_bounds = None
        csf_vo = None
        csf_base_word = None
        csf_row_group = None
        if cutlass.const_expr(self.csf_inline):
            csf_expert = ((sfb_tile_base >> Int64(32)) & Int64(0xFFFF)).to(Int32)
            csf_row_group = (sfb_tile_base >> Int64(48)).to(Int32)
            csf_n_chunks = (self.csf_reader.plane.storage.column_groups + 31) // 32
            csf_bounds = cute.make_rmem_tensor(
                cute.make_layout((csf_n_chunks, 2)), Uint32
            )
            csf_vo = Int64(0)
            csf_base_word = Uint32(0)
            if p_warp_u == Int32(0):
                csf_vo = self.csf_reader.plane.group_value_offset(
                    down_sfb_rp.iterator, coherent=self.csf_reader.coherent
                )
                csf_base_word = self.csf_reader.prefetch_row_bases(
                    down_sfb_rp.iterator, csf_expert, csf_row_group, lane
                )
                csf_storage_u8 = cute.recast_ptr(
                    down_sfb_rp.iterator, dtype=cutlass.Uint8
                )
                for chunk in cutlass.range_constexpr(csf_n_chunks):
                    col = lane + Int32(chunk * 32)
                    if col < Int32(self.csf_reader.plane.storage.column_groups):
                        grp = (
                            csf_row_group
                            * Int32(self.csf_reader.plane.storage.column_groups)
                            + col
                        )
                        bf, be = self.csf_reader.plane.group_record_bounds(
                            csf_storage_u8,
                            csf_expert,
                            grp,
                            coherent=self.csf_reader.coherent,
                        )
                        csf_bounds[chunk, 0] = bf
                        csf_bounds[chunk, 1] = be

        # Prologue G0: asfa[0](k=0) + raw_b0(k=0, kb=0)
        self._stage_fc2_asfa_slice_m256_n64(
            intermediate_u32,
            down_sfb_rp,
            smem_u,
            p_warp_u,
            lane,
            phys_a_u,
            phys_b_u,
            valid_a_u,
            valid_b_u,
            mask_a,
            mask_b,
            rows_cap_u,
            wpr_u,
            rba_u,
            rbb_u,
            sfb_tile_base,
            Int32(0),
            Int32(0),
            csf_bounds,
            csf_vo,
            csf_base_word,
            csf_row_group,
        )
        _p8_fc2_stage_trellis_b_n64_fixed_rate(
            down_rp, raw_b0, b_tile_base, tr_stride_u, tile_u32_const, ptid, 64, 2
        )
        cute.arch.cp_async_commit_group()

        # Prologue G1: asfa[1](k=1) + raw_b1(k=0, kb=1)
        if k64_end_u > Int32(1):
            self._stage_fc2_asfa_slice_m256_n64(
                intermediate_u32,
                down_sfb_rp,
                smem_u,
                p_warp_u,
                lane,
                phys_a_u,
                phys_b_u,
                valid_a_u,
                valid_b_u,
                mask_a,
                mask_b,
                rows_cap_u,
                wpr_u,
                rba_u,
                rbb_u,
                sfb_tile_base,
                Int32(1),
                Int32(1),
                csf_bounds,
                csf_vo,
                csf_base_word,
                csf_row_group,
            )
        _p8_fc2_stage_trellis_b_n64_fixed_rate(
            down_rp,
            raw_b1,
            b_tile_base + Int64(2) * Int64(tr_stride_u),
            tr_stride_u,
            tile_u32_const,
            ptid,
            64,
            2,
        )
        cute.arch.cp_async_commit_group()

        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        while k64_slice < k64_end_u:
            # --- kb = 0 ---
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_fc2_bar_sync(5, 64)
            if cutlass.const_expr(self.csf_inline):
                if p_warp_u == Int32(0) and (k64_slice & Int32(1)) == Int32(0):
                    csf_sfb_dst = (
                        smem_u
                        + Int32(self.coop_asfa_start)
                        + ((k64_slice >> Int32(1)) & Int32(1))
                        * Int32(self.coop_n64_asfa_bytes)
                        + Int32(self.coop_n64_sfb_offset)
                    )
                    csf_group = (sfb_tile_base & Int64(0xFFFFFFFF)).to(Int32) + (
                        k64_slice >> Int32(1)
                    )
                    self.csf_reader.expand_compressed(
                        down_sfb_rp.iterator,
                        csf_group,
                        cute.make_ptr(
                            cutlass.Uint8,
                            csf_sfb_dst,
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        lane,
                        value_offset=csf_vo,
                        base_word=csf_base_word,
                    )
            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0, b0 + own_off, b0 + send_off, ia, ib
                )
                da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0, b1 + own_off, b1 + send_off, ia, ib
                )
                d0_p0, d0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    da0, db0, dc0, dd0, lane, s2, s2_b, from_hi, rate_code_const
                )
                d1_p0, d1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    da1, db1, dc1, dd1, lane, s2, s2_b, from_hi, rate_code_const
                )
                if k64_slice >= Int32(1):
                    _p8_fc2_bar_sync(3, 192)
                _p8_fc2_st_shared_v2_u32(dec_b0 + st_off0, d0_p0, d0_p1)
                _p8_fc2_st_shared_v2_u32(dec_b0 + st_off1, d1_p0, d1_p1)
            else:
                if k64_slice >= Int32(1):
                    _p8_fc2_bar_sync(3, 192)
                da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0, b0 + own_off, b0 + send_off, ia, ib
                )
                da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                    raw_b0, b1 + own_off, b1 + send_off, ia, ib
                )
                d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    da0,
                    db0,
                    dc0,
                    dd0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_fc2_st_shared_v4_u32(dec_b0 + st_off0, d0_0, d0_1, d0_2, d0_3)
                d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    da1,
                    db1,
                    dc1,
                    dd1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_fc2_st_shared_v4_u32(dec_b0 + st_off1, d1_0, d1_1, d1_2, d1_3)
            _p8_fc2_bar_arrive(1, 192)

            if k64_slice >= Int32(1):
                _p8_fc2_bar_sync(4, 192)
            else:
                _p8_fc2_bar_sync(5, 64)
            next_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))
            if next_slice < k64_end_u:
                if k64_slice >= Int32(1):
                    self._stage_fc2_asfa_slice_m256_n64(
                        intermediate_u32,
                        down_sfb_rp,
                        smem_u,
                        p_warp_u,
                        lane,
                        phys_a_u,
                        phys_b_u,
                        valid_a_u,
                        valid_b_u,
                        mask_a,
                        mask_b,
                        rows_cap_u,
                        wpr_u,
                        rba_u,
                        rbb_u,
                        sfb_tile_base,
                        next_slice,
                        next_slice & Int32(1),
                        csf_bounds,
                        csf_vo,
                        csf_base_word,
                        csf_row_group,
                    )
                _p8_fc2_stage_trellis_b_n64_fixed_rate(
                    down_rp,
                    raw_b0,
                    b_tile_base + Int64(next_slice << Int32(2)) * Int64(tr_stride_u),
                    tr_stride_u,
                    tile_u32_const,
                    ptid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()

            # --- kb = 1 ---
            cute.arch.cp_async_wait_group(1)
            cute.arch.fence_proxy("async.shared", space="cta")
            _p8_fc2_bar_sync(5, 64)
            da0, db0, dc0, dd0 = w4a8_trellis_prefetch_pair_u32(
                raw_b1, b0 + own_off, b0 + send_off, ia, ib
            )
            da1, db1, dc1, dd1 = w4a8_trellis_prefetch_pair_u32(
                raw_b1, b1 + own_off, b1 + send_off, ia, ib
            )
            if cutlass.const_expr(
                bool(self.per_expert_rates)
                and (
                    str(self.trellis_alphabet) == "e2m1"
                    or (
                        str(self.trellis_alphabet) == "hybrid"
                        and int(rate_code_const) != 3
                    )
                )
            ):
                d0_p0, d0_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    da0, db0, dc0, dd0, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_fc2_st_shared_v2_u32(dec_b1 + st_off0, d0_p0, d0_p1)
                d1_p0, d1_p1 = w4a8_trellis_decode_prefetched_fixed_rate_e2m1_packed(
                    da1, db1, dc1, dd1, lane, s2, s2_b, from_hi, rate_code_const
                )
                _p8_fc2_st_shared_v2_u32(dec_b1 + st_off1, d1_p0, d1_p1)
            else:
                d0_0, d0_1, d0_2, d0_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    da0,
                    db0,
                    dc0,
                    dd0,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_fc2_st_shared_v4_u32(dec_b1 + st_off0, d0_0, d0_1, d0_2, d0_3)
                d1_0, d1_1, d1_2, d1_3 = w4a8_trellis_decode_prefetched_fixed_rate(
                    da1,
                    db1,
                    dc1,
                    dd1,
                    lane,
                    s2,
                    s2_b,
                    from_hi,
                    rate_code_const,
                    alphabet=self.trellis_alphabet,
                )
                _p8_fc2_st_shared_v4_u32(dec_b1 + st_off1, d1_0, d1_1, d1_2, d1_3)
            _p8_fc2_bar_arrive(2, 192)

            _p8_fc2_bar_sync(5, 64)
            if next_slice < k64_end_u:
                _p8_fc2_stage_trellis_b_n64_fixed_rate(
                    down_rp,
                    raw_b1,
                    b_tile_base
                    + Int64((next_slice << Int32(2)) + Int32(2)) * Int64(tr_stride_u),
                    tr_stride_u,
                    tile_u32_const,
                    ptid,
                    64,
                    2,
                )
            cute.arch.cp_async_commit_group()
            k64_slice = next_slice

    @cute.jit
    def _producer_run_fc2_m256_n64(
        self,
        intermediate_u32: cute.Tensor,
        down_rp: cute.Tensor,
        down_sfb_rp: cute.Tensor,
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        half_n: Int32,
    ):
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_base + Int32(self.coop_task_meta_offset) + z
        )
        tile0 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base)))
        tile1 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base + Int32(4))))
        tile2 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base + Int32(8))))
        tile3 = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_base + Int32(12))))
        expert_idx = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(16)))
        )
        output_tile = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(20)))
        )
        valid0 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(28)))
        )
        valid1 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(32)))
        )
        valid2 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(36)))
        )
        valid3 = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(40)))
        )
        intermediate_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(72)))
        )
        packed_output_tiles = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(76)))
        )
        rows_capacity = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(80)))
        )

        ptid = tid - Int32(128)
        p_warp = cute.arch.make_warp_uniform(warp_idx - Int32(4))
        lane = tid & Int32(31)
        c = lane & Int32(3)
        pair_base = cute.arch.make_warp_uniform(p_warp << Int32(1))
        intermediate_k64_tiles = cute.arch.make_warp_uniform(
            intermediate_tiles << Int32(1)
        )
        words_per_row = cute.arch.make_warp_uniform(intermediate_tiles * Int32(32))

        tile_a = tile0
        tile_b = tile1
        valid_a = valid0
        valid_b = valid1
        if p_warp != Int32(0):
            tile_a = tile2
            tile_b = tile3
            valid_a = valid2
            valid_b = valid3
        phys_row_a = cute.arch.make_warp_uniform(tile_a * Int32(64))
        phys_row_b = cute.arch.make_warp_uniform(tile_b * Int32(64))
        row_base_a = cute.arch.make_warp_uniform(phys_row_a * words_per_row)
        row_base_b = cute.arch.make_warp_uniform(phys_row_b * words_per_row)

        sfb_tile_base = Int64(0)
        if cutlass.const_expr(self.csf_inline):
            sfb_tile_base = (
                (Int64(output_tile) << Int64(48))
                | (Int64(expert_idx) << Int64(32))
                | Int64(
                    output_tile * Int32(self.csf_reader.plane.storage.column_groups)
                )
            )
        elif p_warp == Int32(0) and lane < Int32(16):
            packed_tile = cute.arch.make_warp_uniform(output_tile >> Int32(1))
            packed_half = cute.arch.make_warp_uniform(output_tile & Int32(1))
            sfb_tile_base = Int64(
                (expert_idx * packed_output_tiles + packed_tile)
                * intermediate_tiles
                * Int32(256)
                + packed_half * Int32(128)
                + half_n * Int32(64)
                + (lane << Int32(2))
            )

        n16_off = output_tile * Int32(8) + half_n * Int32(4)
        if cutlass.const_expr(self.per_expert_rates):
            if cutlass.const_expr(
                self.trellis_operands_per_symbol == 1 and self.trellis_symbol_bits == 5
            ):
                raise ValueError(
                    "coupled P8 prefill FC2 per-expert rates support only K2, p25, K3, "
                    "and K4 (rate codes 0..3); K5 requires a uniform-rate stream"
                )
            rate_code = cute.arch.make_warp_uniform(expert_rate[expert_idx].to(Int32))
            task_expert_base = expert_base[expert_idx].to(Int64)
            if rate_code == Int32(0):
                b_tile_base = task_expert_base + Int64(n16_off) * Int64(16)
                tr_k16_stride = packed_output_tiles * Int32(256)
                self._producer_kloop_fc2_m256_n64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    phys_row_a,
                    phys_row_b,
                    valid_a,
                    valid_b,
                    rows_capacity,
                    words_per_row,
                    row_base_a,
                    row_base_b,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    0,
                    16,
                )
            elif rate_code == Int32(1):
                b_tile_base = task_expert_base + Int64(n16_off) * Int64(20)
                tr_k16_stride = packed_output_tiles * Int32(320)
                self._producer_kloop_fc2_m256_n64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    phys_row_a,
                    phys_row_b,
                    valid_a,
                    valid_b,
                    rows_capacity,
                    words_per_row,
                    row_base_a,
                    row_base_b,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    1,
                    20,
                )
            elif rate_code == Int32(2):
                b_tile_base = task_expert_base + Int64(n16_off) * Int64(24)
                tr_k16_stride = packed_output_tiles * Int32(384)
                self._producer_kloop_fc2_m256_n64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    phys_row_a,
                    phys_row_b,
                    valid_a,
                    valid_b,
                    rows_capacity,
                    words_per_row,
                    row_base_a,
                    row_base_b,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    2,
                    24,
                )
            else:
                b_tile_base = task_expert_base + Int64(n16_off) * Int64(32)
                tr_k16_stride = packed_output_tiles * Int32(512)
                self._producer_kloop_fc2_m256_n64_fixed_rate(
                    intermediate_u32,
                    down_rp,
                    down_sfb_rp,
                    smem_base,
                    ptid,
                    p_warp,
                    lane,
                    c,
                    pair_base,
                    phys_row_a,
                    phys_row_b,
                    valid_a,
                    valid_b,
                    rows_capacity,
                    words_per_row,
                    row_base_a,
                    row_base_b,
                    b_tile_base,
                    tr_k16_stride,
                    sfb_tile_base,
                    intermediate_k64_tiles,
                    3,
                    32,
                )
        else:
            tile_u32 = Int32(self.trellis_tile_u32)
            tr_k16_stride = packed_output_tiles * Int32(16) * tile_u32
            tr_eu = Int64(intermediate_tiles * Int32(8)) * Int64(tr_k16_stride)
            b_tile_base = Int64(expert_idx) * tr_eu + Int64(n16_off) * Int64(tile_u32)
            rc_const = (
                0 if self.trellis_bits == 2 else (2 if self.trellis_bits == 3 else 3)
            )
            self._producer_kloop_fc2_m256_n64_fixed_rate(
                intermediate_u32,
                down_rp,
                down_sfb_rp,
                smem_base,
                ptid,
                p_warp,
                lane,
                c,
                pair_base,
                phys_row_a,
                phys_row_b,
                valid_a,
                valid_b,
                rows_capacity,
                words_per_row,
                row_base_a,
                row_base_b,
                b_tile_base,
                tr_k16_stride,
                sfb_tile_base,
                intermediate_k64_tiles,
                rc_const,
                self.trellis_tile_u32,
            )

        cute.arch.cp_async_wait_group(0)
        cute.arch.fence_proxy("async.shared", space="cta")
        if intermediate_k64_tiles >= Int32(1):
            _p8_fc2_bar_sync(3, 192)
            _p8_fc2_bar_sync(4, 192)
        _p8_fc2_bar_arrive(6, 192)

    @cute.jit
    def _store_fc2_epilogue_m16_n32_n64(
        self,
        facc,
        physical_base: Int32,
        col_in_tile: Int32,
        q: Int32,
        down_scale: cutlass.Float32,
        row_limit: Int32,
        smem_row_off_const: cutlass.Constexpr[int],
        blk_const: cutlass.Constexpr[int],
        local_row_off_const: cutlass.Constexpr[int],
    ):
        blk = int(blk_const)
        for nt in cutlass.range_constexpr(4):
            col = col_in_tile + Int32(nt * 8)
            fragment = facc[blk][nt]
            local_lo = Int32(int(local_row_off_const)) + q
            local_hi = local_lo + Int32(8)
            if local_lo < row_limit:
                smem_lo = local_lo + Int32(int(smem_row_off_const))
                st_shared_u32(
                    physical_base + (((smem_lo << Int32(6)) + col) << Int32(1)),
                    _p8_pack_f32x2_to_half2(
                        down_scale * fragment[0],
                        down_scale * fragment[1],
                    ),
                )
            if local_hi < row_limit:
                smem_hi = local_hi + Int32(int(smem_row_off_const))
                st_shared_u32(
                    physical_base + (((smem_hi << Int32(6)) + col) << Int32(1)),
                    _p8_pack_f32x2_to_half2(
                        down_scale * fragment[2],
                        down_scale * fragment[3],
                    ),
                )

    @cute.jit
    def _consumer_kloop_fc2_m256_n64(
        self,
        facc,
        smem_u: Int32,
        n_warp: Int32,
        local_mask: Int32,
        dec_b0_u: Int32,
        dec_b1_u: Int32,
        a_half_off: Int32,
        sfa_half_off: Int32,
        half_n: Int32,
        k64_end: Int32,
        use_e2m1: cutlass.Constexpr[bool],
    ):
        k64_slice = cute.arch.make_warp_uniform(Int32(0))
        while k64_slice < k64_end:
            _p8_fc2_bar_sync(1, 192)
            asfa_base = cute.arch.make_warp_uniform(
                smem_u
                + Int32(self.coop_asfa_start)
                + (k64_slice & Int32(1)) * Int32(self.coop_n64_asfa_bytes)
            )
            a_my_base = cute.arch.make_warp_uniform(asfa_base + a_half_off)
            sfa_base_u = cute.arch.make_warp_uniform(
                asfa_base + Int32(self.coop_n64_sfa_offset) + sfa_half_off
            )
            sfb_asfa_base = (
                cute.arch.make_warp_uniform(
                    smem_u
                    + Int32(self.coop_asfa_start)
                    + ((k64_slice >> Int32(1)) & Int32(1))
                    * Int32(self.coop_n64_asfa_bytes)
                )
                if cutlass.const_expr(self.csf_inline)
                else asfa_base
            )
            sfb_half_off = (
                (half_n << Int32(8))
                if cutlass.const_expr(self.csf_inline)
                else Int32(0)
            )
            sfb_base_u = cute.arch.make_warp_uniform(
                sfb_asfa_base
                + Int32(self.coop_n64_sfb_offset)
                + sfb_half_off
                + (n_warp << Int32(7))
            )
            scale_shift = cute.arch.make_warp_uniform(
                Uint32(k64_slice & Int32(1)) * Uint32(16)
            )

            ln = _p8_fc2_laneid_dep(Uint32(k64_slice))
            sfb_ptr0 = sfb_base_u + (ln & Int32(28))
            dec_ptr0 = dec_b0_u + (ln << Int32(4))
            sfb0 = ld_shared_u32(sfb_ptr0) >> scale_shift
            sfb1 = ld_shared_u32(sfb_ptr0 + Int32(32)) >> scale_shift
            sfb2 = ld_shared_u32(sfb_ptr0 + Int32(64)) >> scale_shift
            sfb3 = ld_shared_u32(sfb_ptr0 + Int32(96)) >> scale_shift
            d0_0, d0_1, d1_0, d1_1 = _p8_fc2_ld_dec_b_pair(dec_ptr0, use_e2m1)
            d2_0, d2_1, d3_0, d3_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr0 + Int32(512), use_e2m1
            )
            ln_a0 = _p8_fc2_laneid_dep(sfb0)
            sfa_ptr0 = (
                sfa_base_u + (ln_a0 & Int32(28)) + ((ln_a0 & Int32(1)) << Int32(5))
            )
            u_phys0 = ((ln_a0 >> Int32(1)) & Int32(1)) ^ (
                (ln_a0 >> Int32(2)) & Int32(3)
            )
            a_ptr0 = (
                a_my_base
                + ((ln_a0 & Int32(28)) << Int32(4))
                + ((ln_a0 & Int32(1)) << Int32(3))
                + (u_phys0 << Int32(4))
            )
            if (local_mask & Int32(8)) != Int32(0):
                self._mma_fc2_m32_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    0,
                    0,
                    use_e2m1,
                )
                self._mma_fc2_m32_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    2,
                    0,
                    use_e2m1,
                )
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    4,
                    0,
                    use_e2m1,
                )
                if (local_mask & Int32(16)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr0,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        5,
                        0,
                        use_e2m1,
                    )
                if (local_mask & Int32(32)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr0,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        6,
                        0,
                        use_e2m1,
                    )
                if (local_mask & Int32(64)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr0,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        7,
                        0,
                        use_e2m1,
                    )
            else:
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr0,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    0,
                    0,
                    use_e2m1,
                )
                if (local_mask & Int32(1)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr0,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        1,
                        0,
                        use_e2m1,
                    )
                if (local_mask & Int32(2)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr0,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        2,
                        0,
                        use_e2m1,
                    )
                if (local_mask & Int32(4)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr0,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        3,
                        0,
                        use_e2m1,
                    )
            _p8_fc2_bar_arrive(3, 192)

            _p8_fc2_bar_sync(2, 192)
            ln = _p8_fc2_laneid_dep(d0_0)
            dec_ptr1 = dec_b1_u + (ln << Int32(4))
            d0_0, d0_1, d1_0, d1_1 = _p8_fc2_ld_dec_b_pair(dec_ptr1, use_e2m1)
            d2_0, d2_1, d3_0, d3_1 = _p8_fc2_ld_dec_b_pair(
                dec_ptr1 + Int32(512), use_e2m1
            )
            a_ptr1 = a_ptr0 ^ Int32(32)
            if (local_mask & Int32(8)) != Int32(0):
                self._mma_fc2_m32_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    0,
                    1,
                    use_e2m1,
                )
                self._mma_fc2_m32_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    2,
                    1,
                    use_e2m1,
                )
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    4,
                    1,
                    use_e2m1,
                )
                if (local_mask & Int32(16)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr1,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        5,
                        1,
                        use_e2m1,
                    )
                if (local_mask & Int32(32)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr1,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        6,
                        1,
                        use_e2m1,
                    )
                if (local_mask & Int32(64)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr1,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        7,
                        1,
                        use_e2m1,
                    )
            else:
                self._mma_fc2_m16_n32(
                    facc,
                    a_ptr1,
                    sfa_ptr0,
                    scale_shift,
                    d0_0,
                    d0_1,
                    d1_0,
                    d1_1,
                    d2_0,
                    d2_1,
                    d3_0,
                    d3_1,
                    sfb0,
                    sfb1,
                    sfb2,
                    sfb3,
                    0,
                    1,
                    use_e2m1,
                )
                if (local_mask & Int32(1)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr1,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        1,
                        1,
                        use_e2m1,
                    )
                if (local_mask & Int32(2)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr1,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        2,
                        1,
                        use_e2m1,
                    )
                if (local_mask & Int32(4)) != Int32(0):
                    self._mma_fc2_m16_n32(
                        facc,
                        a_ptr1,
                        sfa_ptr0,
                        scale_shift,
                        d0_0,
                        d0_1,
                        d1_0,
                        d1_1,
                        d2_0,
                        d2_1,
                        d3_0,
                        d3_1,
                        sfb0,
                        sfb1,
                        sfb2,
                        sfb3,
                        3,
                        1,
                        use_e2m1,
                    )
            _p8_fc2_bar_arrive(4, 192)
            k64_slice = cute.arch.make_warp_uniform(k64_slice + Int32(1))

    @cute.jit
    def _consumer_run_fc2_m256_n64(
        self,
        smem_base: Int32,
        warp_idx: Int32,
        intermediate_k64_tiles: Int32,
        half_n: Int32 = Int32(0),
    ):
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _nt in range(4))
            for _blk in range(8)
        )
        for blk in cutlass.range_constexpr(8):
            for nt in cutlass.range_constexpr(4):
                facc[blk][nt].fill(0.0)

        smem_u = cute.arch.make_warp_uniform(smem_base)
        warp_u = cute.arch.make_warp_uniform(warp_idx)
        m_half = cute.arch.make_warp_uniform(warp_u >> Int32(1))
        n_warp = cute.arch.make_warp_uniform(warp_u & Int32(1))
        meta_u = cute.arch.make_warp_uniform(smem_u + Int32(self.coop_task_meta_offset))
        m_mask = cute.arch.make_warp_uniform(Int32(ld_shared_u32(meta_u + Int32(44))))
        local_mask = Int32(127)
        if m_half != Int32(0):
            local_mask = m_mask >> Int32(7)
        local_mask = cute.arch.make_warp_uniform(local_mask)

        dec_b0_u = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_n64_dec_b_start) + (n_warp << Int32(10))
        )
        dec_b1_u = cute.arch.make_warp_uniform(
            dec_b0_u + Int32(self.coop_n64_dec_b_slot_bytes)
        )
        a_half_off = cute.arch.make_warp_uniform(m_half << Int32(13))
        sfa_half_off = cute.arch.make_warp_uniform(m_half << Int32(9))
        k64_end = cute.arch.make_warp_uniform(intermediate_k64_tiles)
        if cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "e2m1"
        ):
            self._consumer_kloop_fc2_m256_n64(
                facc,
                smem_u,
                n_warp,
                local_mask,
                dec_b0_u,
                dec_b1_u,
                a_half_off,
                sfa_half_off,
                half_n,
                k64_end,
                True,
            )
        elif cutlass.const_expr(
            bool(self.per_expert_rates) and str(self.trellis_alphabet) == "hybrid"
        ):
            is_e2m1 = cute.arch.make_warp_uniform(
                Int32(ld_shared_u32(smem_u + Int32(self.coop_task_meta_offset + 92)))
            )
            if is_e2m1 != Int32(0):
                self._consumer_kloop_fc2_m256_n64(
                    facc,
                    smem_u,
                    n_warp,
                    local_mask,
                    dec_b0_u,
                    dec_b1_u,
                    a_half_off,
                    sfa_half_off,
                    half_n,
                    k64_end,
                    True,
                )
            else:
                self._consumer_kloop_fc2_m256_n64(
                    facc,
                    smem_u,
                    n_warp,
                    local_mask,
                    dec_b0_u,
                    dec_b1_u,
                    a_half_off,
                    sfa_half_off,
                    half_n,
                    k64_end,
                    False,
                )
        else:
            self._consumer_kloop_fc2_m256_n64(
                facc,
                smem_u,
                n_warp,
                local_mask,
                dec_b0_u,
                dec_b1_u,
                a_half_off,
                sfa_half_off,
                half_n,
                k64_end,
                False,
            )

        _p8_fc2_bar_sync(6, 192)
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_task_meta_offset) + z
        )
        v_lo = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(28) + (m_half << Int32(3))))
        )
        v_hi = cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(meta_base + Int32(32) + (m_half << Int32(3))))
        )
        down_scale_u32 = ld_shared_u32(meta_base + Int32(68))
        down_scale = _p8_fc2_u32_as_f32(down_scale_u32)
        physical_base = cute.arch.make_warp_uniform(
            smem_u + Int32(self.coop_epi_offset) + (m_half << Int32(14))
        )
        ln_epi = _p8_fc2_laneid_dep(down_scale_u32)
        q_epi = ln_epi >> Int32(2)
        col_in_tile = n_warp * Int32(32) + ((ln_epi & Int32(3)) << Int32(1))
        self._store_fc2_epilogue_m16_n32_n64(
            facc,
            physical_base,
            col_in_tile,
            q_epi,
            down_scale,
            v_lo,
            0,
            0,
            0,
        )
        if v_lo > Int32(16):
            self._store_fc2_epilogue_m16_n32_n64(
                facc,
                physical_base,
                col_in_tile,
                q_epi,
                down_scale,
                v_lo,
                0,
                1,
                16,
            )
        if v_lo > Int32(32):
            self._store_fc2_epilogue_m16_n32_n64(
                facc,
                physical_base,
                col_in_tile,
                q_epi,
                down_scale,
                v_lo,
                0,
                2,
                32,
            )
        if v_lo > Int32(48):
            self._store_fc2_epilogue_m16_n32_n64(
                facc,
                physical_base,
                col_in_tile,
                q_epi,
                down_scale,
                v_lo,
                0,
                3,
                48,
            )
        if v_hi > Int32(0):
            self._store_fc2_epilogue_m16_n32_n64(
                facc,
                physical_base,
                col_in_tile,
                q_epi,
                down_scale,
                v_hi,
                64,
                4,
                0,
            )
            if v_hi > Int32(16):
                self._store_fc2_epilogue_m16_n32_n64(
                    facc,
                    physical_base,
                    col_in_tile,
                    q_epi,
                    down_scale,
                    v_hi,
                    64,
                    5,
                    16,
                )
            if v_hi > Int32(32):
                self._store_fc2_epilogue_m16_n32_n64(
                    facc,
                    physical_base,
                    col_in_tile,
                    q_epi,
                    down_scale,
                    v_hi,
                    64,
                    6,
                    32,
                )
            if v_hi > Int32(48):
                self._store_fc2_epilogue_m16_n32_n64(
                    facc,
                    physical_base,
                    col_in_tile,
                    q_epi,
                    down_scale,
                    v_hi,
                    64,
                    7,
                    48,
                )

    @cute.jit
    def _epilogue_scatter_fc2_m256_n64(
        self,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        scatter_stride: Int32,
        half_n: Int32,
    ):
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = smem_base + Int32(self.coop_task_meta_offset) + z
        tile0 = Int32(ld_shared_u32(meta_base))
        tile1 = Int32(ld_shared_u32(meta_base + Int32(4)))
        tile2 = Int32(ld_shared_u32(meta_base + Int32(8)))
        tile3 = Int32(ld_shared_u32(meta_base + Int32(12)))
        scatter_col_tile = Int32(ld_shared_u32(meta_base + Int32(24))) + z
        valid0 = Int32(ld_shared_u32(meta_base + Int32(28)))
        valid1 = Int32(ld_shared_u32(meta_base + Int32(32)))
        valid2 = Int32(ld_shared_u32(meta_base + Int32(36)))
        valid3 = Int32(ld_shared_u32(meta_base + Int32(40)))

        lane = tid & Int32(31)
        physical_base = smem_base + Int32(self.coop_epi_offset)
        scatter_u32 = cute.recast_tensor(scatter_output, cutlass.Uint32)
        col_lane = lane & Int32(7)
        row_sel = lane >> Int32(3)
        col_u32 = (
            scatter_col_tile * Int32(64) + half_n * Int32(32) + (col_lane << Int32(2))
        )
        smem_col_bytes = col_lane << Int32(4)

        sub = _p8_fc2_licm_fence_i32(Int32(0))
        while sub < Int32(4):
            row_limit = valid0
            out_row_base = tile0 * Int32(64)
            smem_row_off = Int32(0)
            if sub == Int32(1):
                row_limit = valid1
                out_row_base = tile1 * Int32(64)
                smem_row_off = Int32(64)
            elif sub == Int32(2):
                row_limit = valid2
                out_row_base = tile2 * Int32(64)
                smem_row_off = Int32(128)
            elif sub == Int32(3):
                row_limit = valid3
                out_row_base = tile3 * Int32(64)
                smem_row_off = Int32(192)
            base_row = warp_idx
            while base_row < row_limit:
                cur_row = base_row + row_sel * Int32(6)
                if cur_row < row_limit:
                    smem_row = smem_row_off + cur_row
                    u0, u1, u2, u3 = _p8_fc2_ld_shared_v4_u32(
                        physical_base + (smem_row << Int32(7)) + smem_col_bytes
                    )
                    output_row = token_map[out_row_base + cur_row + z].to(Int32)
                    dst_ptr = get_ptr_as_int64(
                        scatter_u32,
                        Int64(output_row) * Int64(scatter_stride) + Int64(col_u32),
                    )
                    _p8_fc2_st_global_v4_u32(dst_ptr, u0, u1, u2, u3)
                base_row += Int32(24)
            sub = _p8_fc2_licm_fence_i32(sub + Int32(1))

    @cute.jit
    def _epilogue_scatter_fc2(
        self,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        scale_component: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        scatter_stride: Int32,
    ):
        z = _p8_fc2_licm_fence_i32(Int32(0))
        meta_base = smem_base + Int32(self.coop_task_meta_offset) + z
        tile0 = Int32(ld_shared_u32(meta_base))
        tile1 = Int32(ld_shared_u32(meta_base + Int32(4)))
        output_tile = Int32(ld_shared_u32(meta_base + Int32(20))) + z
        scatter_col_tile = Int32(ld_shared_u32(meta_base + Int32(24))) + z
        valid0 = Int32(ld_shared_u32(meta_base + Int32(28)))
        valid1 = Int32(ld_shared_u32(meta_base + Int32(32)))

        lane = tid & Int32(31)
        physical_base = smem_base + Int32(self.coop_epi_offset)

        if cutlass.const_expr(self.fp16_route_output):
            scatter_u32 = cute.recast_tensor(scatter_output, cutlass.Uint32)
            half_lane = lane & Int32(15)
            row_sel = lane >> Int32(4)
            col_u32 = scatter_col_tile * Int32(64) + (half_lane << Int32(2))
            smem_col_bytes = half_lane << Int32(4)

            sub = _p8_fc2_licm_fence_i32(Int32(0))
            while sub < Int32(2):
                row_limit = valid0
                out_row_base = tile0 * Int32(64)
                smem_row_off = Int32(0)
                if sub != Int32(0):
                    row_limit = valid1
                    out_row_base = tile1 * Int32(64)
                    smem_row_off = Int32(64)
                base_row = warp_idx
                while base_row < row_limit:
                    cur_row = base_row + row_sel * Int32(6)
                    if cur_row < row_limit:
                        smem_row = smem_row_off + cur_row
                        u0, u1, u2, u3 = _p8_fc2_ld_shared_v4_u32(
                            physical_base + (smem_row << Int32(8)) + smem_col_bytes
                        )
                        output_row = token_map[out_row_base + cur_row + z].to(Int32)
                        dst_ptr = get_ptr_as_int64(
                            scatter_u32,
                            Int64(output_row) * Int64(scatter_stride) + Int64(col_u32),
                        )
                        _p8_fc2_st_global_v4_u32(dst_ptr, u0, u1, u2, u3)
                    base_row += Int32(12)
                sub = _p8_fc2_licm_fence_i32(sub + Int32(1))
        else:
            hcol = lane << Int32(2)
            output_col = output_tile * Int32(128) + hcol
            scatter_col = scatter_col_tile * Int32(128) + hcol
            down_svh_base = (
                Int32(self.p8_hidden + self.p8_experts * 3 * self.p8_intermediate)
                + output_col
            )
            svh0 = scale_component[down_svh_base].to(cutlass.Float32)
            svh1 = scale_component[down_svh_base + Int32(1)].to(cutlass.Float32)
            svh2 = scale_component[down_svh_base + Int32(2)].to(cutlass.Float32)
            svh3 = scale_component[down_svh_base + Int32(3)].to(cutlass.Float32)

            sub = Int32(0)
            while sub < Int32(2):
                row_limit = valid0
                out_row_base = tile0 * Int32(64)
                smem_row_off = Int32(0)
                if sub != Int32(0):
                    row_limit = valid1
                    out_row_base = tile1 * Int32(64)
                    smem_row_off = Int32(64)
                local_row = warp_idx
                while local_row < row_limit:
                    smem_row = smem_row_off + local_row
                    addr = physical_base + (((smem_row << Int32(7)) + hcol) << Int32(1))
                    h0, h1, h2, h3 = _p8_fc2_ld_shared_f16x4_to_f32x4(addr)
                    h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, lane)
                    h0 = h0 * svh0
                    h1 = h1 * svh1
                    h2 = h2 * svh2
                    h3 = h3 * svh3
                    output_row = token_map[out_row_base + local_row + z].to(Int32)
                    dst_ptr = get_ptr_as_int64(
                        scatter_output,
                        Int64(output_row) * Int64(scatter_stride) + Int64(scatter_col),
                    )
                    st_global_v4_f32(dst_ptr, h0, h1, h2, h3)
                    local_row += Int32(6)
                sub += Int32(1)

    @cute.jit
    def _compute_grid_z(
        self,
        token_map: cute.Tensor,
        expert_tile_base: cute.Tensor,
        tiles_per_m: Int32,
        max_active_clusters: Int32,
    ) -> Int32:
        sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        min_grid_z = sm_budget * Int32(2)
        if cutlass.const_expr(self.tasks_per_cta > 0):
            rows_cap = Int32(token_map.shape[0])
            num_e = Int32(expert_tile_base.shape[0] - 1)
            max_m64 = (rows_cap + Int32(63)) >> Int32(6)
            routed_m64 = max_m64
            if max_m64 > num_e:
                routed_m64 = max_m64 - num_e
            max_super = ((routed_m64 + Int32(1)) >> Int32(1)) + num_e
            max_tasks = max_super * tiles_per_m
            grid_z = (max_tasks + Int32(self.tasks_per_cta - 1)) // Int32(
                self.tasks_per_cta
            )
            max_grid_z = sm_budget * Int32(6)
            if grid_z > max_grid_z:
                grid_z = max_grid_z
            if grid_z < min_grid_z:
                grid_z = min_grid_z
            return grid_z
        return min_grid_z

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
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        full_stride = (
            packed_output_tiles * Int32(128)
            if cutlass.const_expr(self.fp16_route_output)
            else packed_output_tiles * Int32(256)
        )
        tiles_per_m = packed_output_tiles * Int32(2)
        grid_z = self._compute_grid_z(
            token_map, expert_tile_base, tiles_per_m, max_active_clusters
        )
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
            expert_rate,
            expert_base,
            scale_component,
            intermediate_tiles,
            packed_output_tiles,
            Int32(0),
            tiles_per_m,
            full_stride,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.coop_threads, 1, 1],
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
            use_pdl=bool(getattr(self, "p8_use_pdl", False)),
            stream=stream,
        )
        if cutlass.const_expr(self.cold_m16_kernel is not None):
            self.cold_m16_kernel.p8_intermediate = int(self.p8_intermediate)
            self.cold_m16_kernel.p8_hidden = int(getattr(self, "p8_hidden", 4096))
            self.cold_m16_kernel.p8_experts = int(self.p8_experts)
            self.cold_m16_kernel.num_topk = int(getattr(self, "num_topk", 8))
            self.cold_m16_kernel.csf_inline = bool(getattr(self, "csf_inline", False))
            self.cold_m16_kernel.csf_reader = getattr(self, "csf_reader", None)
            self.cold_m16_kernel.trellis_alphabet = str(
                getattr(self, "trellis_alphabet", "e4m3")
            )
            self.cold_m16_kernel.fp16_route_output = bool(self.fp16_route_output)
            self.cold_m16_kernel(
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
                expert_rate,
                expert_base,
                scale_component,
                intermediate_tiles,
                packed_output_tiles,
                max_active_clusters,
                stream,
            )

    @cute.jit
    def launch_strip(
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
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        strip_idx: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        strip_stride = (
            Int32(256) if cutlass.const_expr(self.fp16_route_output) else Int32(512)
        )
        grid_z = self._compute_grid_z(
            token_map, expert_tile_base, Int32(4), max_active_clusters
        )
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
            expert_rate,
            expert_base,
            scale_component,
            intermediate_tiles,
            packed_output_tiles,
            strip_idx * Int32(4),
            Int32(4),
            strip_stride,
        ).launch(
            grid=(1, 1, grid_z),
            block=[self.coop_threads, 1, 1],
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
            use_pdl=bool(getattr(self, "p8_use_pdl", False)),
            stream=stream,
        )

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
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        tile_begin: cutlass.Int32,
        tiles_per_m: cutlass.Int32,
        scatter_stride: cutlass.Int32,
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
                cute.struct.MemRange[cutlass.Uint32, self.coop_shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = cute.arch.make_warp_uniform(
            shared_ptr_to_u32(storage.words.data_ptr())
        )
        num_experts = cute.arch.make_warp_uniform(Int32(expert_tile_base.shape[0] - 1))

        smem_etb_base = smem_base + Int32(self.coop_etb_offset)
        smem_super_base = smem_base + Int32(self.coop_super_offset)
        smem_eorder_base = smem_base + Int32(self.coop_eorder_offset)
        smem_eff_base = smem_base + Int32(self.coop_asfa_start)
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_wait()
        e_load = tid
        while e_load <= num_experts:
            st_shared_u32(
                smem_etb_base + (e_load << Int32(2)),
                Uint32(expert_tile_base[e_load].to(Int32)),
            )
            e_load += Int32(192)
        cute.arch.sync_threads()

        # Parallel effective M64 tile count per expert (excludes offloaded cold-M16 odd tails)
        e_eff = tid
        while e_eff < num_experts:
            b0 = Int32(ld_shared_u32(smem_etb_base + (e_eff << Int32(2))))
            b1 = Int32(ld_shared_u32(smem_etb_base + ((e_eff + Int32(1)) << Int32(2))))
            nt = b1 - b0
            if cutlass.const_expr(self.cold_m16_kernel is not None):
                if nt == Int32(1):
                    if task_valid_rows[(b1 - Int32(1)) * intermediate_tiles].to(
                        Int32
                    ) == Int32(0):
                        nt = nt - Int32(1)
            st_shared_u32(smem_eff_base + (e_eff << Int32(2)), Uint32(nt))
            e_eff += Int32(192)
        cute.arch.sync_threads()

        use_m256 = self.fp16_route_output and (
            self.per_expert_rates
            or (
                self.trellis_operands_per_symbol == 1 and self.trellis_bits in (2, 3, 4)
            )
        )

        # 1-warp rate-bucketed LPT ordering + M256/M128 super-tile prefix scan
        if warp_idx == Int32(0):
            lane = tid & Int32(31)
            out_pos = Int32(0)
            for target_bkt in cutlass.range_constexpr(6):
                e_base = Int32(0)
                while e_base < num_experts:
                    e_idx = e_base + lane
                    match = Int32(0)
                    if e_idx < num_experts:
                        n_m64 = Int32(
                            ld_shared_u32(smem_eff_base + (e_idx << Int32(2)))
                        )
                        bkt = Int32(-1)
                        if n_m64 >= Int32(4):
                            if cutlass.const_expr(self.per_expert_rates):
                                rc = Int32(3) - expert_rate[e_idx].to(Int32)
                                if rc < Int32(0):
                                    rc = Int32(0)
                                if rc > Int32(3):
                                    rc = Int32(3)
                                bkt = rc
                            else:
                                bkt = Int32(0)
                        elif n_m64 >= Int32(2):
                            bkt = Int32(4)
                        elif n_m64 == Int32(1):
                            bkt = Int32(5)
                        if bkt == Int32(target_bkt):
                            match = Int32(1)
                    incl = match
                    for sh in cutlass.range_constexpr(5):
                        off = 1 << sh
                        prev = cute.arch.shuffle_sync_up(
                            incl, offset=off, mask_and_clamp=0
                        )
                        if lane >= Int32(off):
                            incl = incl + prev
                    excl = incl - match
                    if match != Int32(0):
                        st_shared_u32(
                            smem_eorder_base + ((out_pos + excl) << Int32(2)),
                            Uint32(e_idx),
                        )
                    out_pos = out_pos + cute.arch.shuffle_sync(incl, Int32(31))
                    e_base += Int32(32)

            n_active = out_pos
            run_acc = Int32(0)
            p_base = Int32(0)
            while p_base < n_active:
                pos = p_base + lane
                c_super = Int32(0)
                if pos < n_active:
                    e_ord = Int32(ld_shared_u32(smem_eorder_base + (pos << Int32(2))))
                    n_m64_e = Int32(ld_shared_u32(smem_eff_base + (e_ord << Int32(2))))
                    if cutlass.const_expr(use_m256):
                        if n_m64_e >= Int32(4):
                            c_super = (n_m64_e + Int32(3)) >> Int32(2)
                        else:
                            c_super = (n_m64_e + Int32(1)) >> Int32(1)
                    else:
                        c_super = (n_m64_e + Int32(1)) >> Int32(1)
                incl = c_super
                for sh in cutlass.range_constexpr(5):
                    off = 1 << sh
                    prev = cute.arch.shuffle_sync_up(incl, offset=off, mask_and_clamp=0)
                    if lane >= Int32(off):
                        incl = incl + prev
                excl = incl - c_super
                if pos < n_active:
                    st_shared_u32(
                        smem_super_base + (pos << Int32(2)),
                        Uint32(run_acc + excl),
                    )
                run_acc = run_acc + cute.arch.shuffle_sync(incl, Int32(31))
                p_base += Int32(32)
            if lane == Int32(0):
                st_shared_u32(
                    smem_super_base + (n_active << Int32(2)),
                    Uint32(run_acc),
                )
                meta_init = smem_base + Int32(self.coop_task_meta_offset)
                st_shared_u32(meta_init + Int32(48), Uint32(Int32(bidz)))
                st_shared_u32(
                    meta_init + Int32(52),
                    Uint32(run_acc * tiles_per_m),
                )
                st_shared_u32(meta_init + Int32(56), Uint32(Int32(gdimz)))
                c_slot = Int64(task_expert.shape[0] - 2) - Int64(tile_begin >> Int32(2))
                c_ptr = get_ptr_as_int64(task_expert, c_slot)
                st_shared_u32(
                    meta_init + Int32(60),
                    Uint32(Int32(c_ptr & Int64(0xFFFFFFFF))),
                )
                st_shared_u32(
                    meta_init + Int32(64),
                    Uint32(Int32((c_ptr >> Int64(32)) & Int64(0xFFFFFFFF))),
                )
                st_shared_u32(meta_init + Int32(72), Uint32(intermediate_tiles))
                st_shared_u32(meta_init + Int32(76), Uint32(packed_output_tiles))
                st_shared_u32(meta_init + Int32(80), Uint32(Int32(token_map.shape[0])))
                st_shared_u32(meta_init + Int32(84), Uint32(scatter_stride))
                st_shared_u32(meta_init + Int32(88), Uint32(n_active))
        cute.arch.sync_threads()

        while cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 48)))
        ) < cute.arch.make_warp_uniform(
            Int32(ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 52)))
        ):
            if _p8_fc2_tid_x() == Int32(0):
                z0 = _p8_fc2_licm_fence_i32(Int32(0))
                meta_ptr = smem_base + Int32(self.coop_task_meta_offset)
                task_slot = Int32(ld_shared_u32(meta_ptr + Int32(48)))
                local_tile = task_slot % tiles_per_m
                super_m_tile = task_slot // tiles_per_m
                output_tile = tile_begin + local_tile
                lo_e = Int32(0)
                hi_e = Int32(ld_shared_u32(meta_ptr + Int32(88))) + z0
                sb_super = smem_base + Int32(self.coop_super_offset)
                sb_etb = smem_base + Int32(self.coop_etb_offset)
                sb_eorder = smem_base + Int32(self.coop_eorder_offset)
                for _bs in cutlass.range_constexpr(10):
                    mid_e = (lo_e + hi_e) >> Int32(1)
                    mid_val = Int32(ld_shared_u32(sb_super + (mid_e << Int32(2))))
                    if mid_val <= super_m_tile:
                        lo_e = mid_e
                    else:
                        hi_e = mid_e
                expert_idx = Int32(ld_shared_u32(sb_eorder + (lo_e << Int32(2))))
                super_start = Int32(ld_shared_u32(sb_super + (lo_e << Int32(2))))
                local_super = super_m_tile - super_start
                etb_start = Int32(ld_shared_u32(sb_etb + (expert_idx << Int32(2))))
                etb_end = Int32(
                    ld_shared_u32(sb_etb + ((expert_idx + Int32(1)) << Int32(2)))
                )
                inter_t0 = Int32(ld_shared_u32(meta_ptr + Int32(72)))
                n_m64_cur = etb_end - etb_start
                is_m256_e = Int32(0)
                if cutlass.const_expr(use_m256):
                    if n_m64_cur >= Int32(4):
                        is_m256_e = Int32(1)
                tile0 = etb_start + (local_super << Int32(1))
                if is_m256_e != Int32(0):
                    tile0 = etb_start + (local_super << Int32(2))
                tile1 = tile0 + Int32(1)
                tile2 = tile0 + Int32(2)
                tile3 = tile0 + Int32(3)
                valid0 = task_valid_rows[(tile0 + z0) * inter_t0].to(Int32)
                if valid0 > Int32(64):
                    valid0 = Int32(64)
                valid1 = Int32(0)
                if tile1 < etb_end:
                    valid1 = task_valid_rows[(tile1 + z0) * inter_t0].to(Int32)
                    if valid1 > Int32(64):
                        valid1 = Int32(64)
                else:
                    tile1 = tile0
                if valid1 == Int32(0):
                    tile1 = tile0
                valid2 = Int32(0)
                valid3 = Int32(0)
                if is_m256_e != Int32(0):
                    if tile2 < etb_end:
                        valid2 = task_valid_rows[(tile2 + z0) * inter_t0].to(Int32)
                        if valid2 > Int32(64):
                            valid2 = Int32(64)
                    if valid2 == Int32(0):
                        tile2 = tile0
                    if tile3 < etb_end:
                        valid3 = task_valid_rows[(tile3 + z0) * inter_t0].to(Int32)
                        if valid3 > Int32(64):
                            valid3 = Int32(64)
                    if valid3 == Int32(0):
                        tile3 = tile0
                else:
                    tile2 = tile0
                    tile3 = tile0
                m_mask = Int32(0)
                if valid0 > Int32(16):
                    m_mask = m_mask | Int32(1)
                if valid0 > Int32(32):
                    m_mask = m_mask | Int32(2)
                if valid0 > Int32(48):
                    m_mask = m_mask | Int32(4)
                if valid1 > Int32(0):
                    m_mask = m_mask | Int32(8)
                if valid1 > Int32(16):
                    m_mask = m_mask | Int32(16)
                if valid1 > Int32(32):
                    m_mask = m_mask | Int32(32)
                if valid1 > Int32(48):
                    m_mask = m_mask | Int32(64)
                if valid2 > Int32(16):
                    m_mask = m_mask | Int32(128)
                if valid2 > Int32(32):
                    m_mask = m_mask | Int32(256)
                if valid2 > Int32(48):
                    m_mask = m_mask | Int32(512)
                if valid3 > Int32(0):
                    m_mask = m_mask | Int32(1024)
                if valid3 > Int32(16):
                    m_mask = m_mask | Int32(2048)
                if valid3 > Int32(32):
                    m_mask = m_mask | Int32(4096)
                if valid3 > Int32(48):
                    m_mask = m_mask | Int32(8192)
                st_shared_u32(meta_ptr, Uint32(tile0))
                st_shared_u32(meta_ptr + Int32(4), Uint32(tile1))
                st_shared_u32(meta_ptr + Int32(8), Uint32(tile2))
                st_shared_u32(meta_ptr + Int32(12), Uint32(tile3))
                st_shared_u32(meta_ptr + Int32(16), Uint32(expert_idx))
                st_shared_u32(meta_ptr + Int32(20), Uint32(output_tile))
                st_shared_u32(meta_ptr + Int32(24), Uint32(local_tile))
                st_shared_u32(meta_ptr + Int32(28), Uint32(valid0))
                st_shared_u32(meta_ptr + Int32(32), Uint32(valid1))
                st_shared_u32(meta_ptr + Int32(36), Uint32(valid2))
                st_shared_u32(meta_ptr + Int32(40), Uint32(valid3))
                st_shared_u32(meta_ptr + Int32(44), Uint32(m_mask))
                d_val = down_alpha[expert_idx].to(cutlass.Float32) * global_scale[
                    expert_idx
                ].to(cutlass.Float32)
                st_shared_u32(meta_ptr + Int32(68), _p8_fc2_f32_as_u32(d_val))
                if cutlass.const_expr(
                    bool(self.per_expert_rates)
                    and str(self.trellis_alphabet) == "hybrid"
                ):
                    rc_e = expert_rate[expert_idx].to(Int32)
                    is_e2m1_u = Int32(0)
                    if rc_e < Int32(3):
                        is_e2m1_u = Int32(1)
                    st_shared_u32(meta_ptr + Int32(92), Uint32(is_e2m1_u))
            cute.arch.sync_threads()

            has_rows = cute.arch.make_warp_uniform(
                Int32(
                    ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 28))
                    | ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 32))
                    | ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 36))
                    | ld_shared_u32(smem_base + Int32(self.coop_task_meta_offset + 40))
                )
            )
            if has_rows != Int32(0):
                inter_k64_u = cute.arch.make_warp_uniform(
                    cute.arch.make_warp_uniform(intermediate_tiles) << Int32(1)
                )
                valid1_u = cute.arch.make_warp_uniform(
                    Int32(
                        ld_shared_u32(
                            smem_base + Int32(self.coop_task_meta_offset + 32)
                        )
                    )
                )
                valid2_u = cute.arch.make_warp_uniform(
                    Int32(
                        ld_shared_u32(
                            smem_base + Int32(self.coop_task_meta_offset + 36)
                        )
                    )
                )
                sc_stride_u = cute.arch.make_warp_uniform(
                    Int32(
                        ld_shared_u32(
                            smem_base + Int32(self.coop_task_meta_offset + 84)
                        )
                    )
                )
                if cutlass.const_expr(use_m256) and valid2_u != Int32(0):
                    for half_n in cutlass.range_constexpr(2):
                        if warp_idx < Int32(4):
                            self._consumer_run_fc2_m256_n64(
                                smem_base,
                                warp_idx,
                                inter_k64_u,
                                Int32(half_n),
                            )
                        else:
                            self._producer_run_fc2_m256_n64(
                                intermediate_u32,
                                down_rp,
                                down_sfb_rp,
                                expert_rate,
                                expert_base,
                                smem_base,
                                _p8_fc2_tid_x(),
                                warp_idx,
                                Int32(half_n),
                            )
                        cute.arch.sync_threads()
                        self._epilogue_scatter_fc2_m256_n64(
                            scatter_output,
                            token_map,
                            smem_base,
                            _p8_fc2_tid_x(),
                            warp_idx,
                            sc_stride_u,
                            Int32(half_n),
                        )
                        cute.arch.sync_threads()
                else:
                    if valid1_u == Int32(0):
                        if warp_idx < Int32(2):
                            self._consumer_run_fc2_m64(
                                smem_base,
                                warp_idx,
                                inter_k64_u,
                            )
                        else:
                            self._producer_run_fc2_m64(
                                intermediate_u32,
                                down_rp,
                                down_sfb_rp,
                                expert_rate,
                                expert_base,
                                smem_base,
                                _p8_fc2_tid_x(),
                                warp_idx,
                                Int32(0),
                                Int32(0),
                                Int32(0),
                            )
                    else:
                        if warp_idx < Int32(4):
                            self._consumer_run_fc2(
                                smem_base,
                                warp_idx,
                                inter_k64_u,
                            )
                        else:
                            self._producer_run_fc2(
                                intermediate_u32,
                                down_rp,
                                down_sfb_rp,
                                expert_rate,
                                expert_base,
                                smem_base,
                                _p8_fc2_tid_x(),
                                warp_idx,
                                Int32(0),
                                Int32(0),
                                Int32(0),
                            )
                    cute.arch.sync_threads()
                    self._epilogue_scatter_fc2(
                        scatter_output,
                        token_map,
                        scale_component,
                        smem_base,
                        _p8_fc2_tid_x(),
                        warp_idx,
                        sc_stride_u,
                    )
                    cute.arch.sync_threads()
            if _p8_fc2_tid_x() == Int32(0):
                meta_ptr = smem_base + Int32(self.coop_task_meta_offset)
                gd = Int32(ld_shared_u32(meta_ptr + Int32(56)))
                clo = Int64(ld_shared_u32(meta_ptr + Int32(60))) & Int64(0xFFFFFFFF)
                chi = Int64(ld_shared_u32(meta_ptr + Int32(64))) & Int64(0xFFFFFFFF)
                c_ptr = clo | (chi << Int64(32))
                next_k = Int32(_p8_fc2_atomic_add_global_u32(c_ptr, Uint32(1)))
                st_shared_u32(meta_ptr + Int32(48), Uint32(gd + next_k))
            cute.arch.sync_threads()
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_launch_dependents()


__all__ = ["P8CoupledPrefillFC2Kernel"]


class P8CoupledPrefillFC2KernelDX2(P8CoupledPrefillFC2Kernel):
    """D-x2 down-hop remainder diagnostic M64 fallback."""

    p8_down_remainder = True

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
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        self.kernel_dx2(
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
            expert_rate,
            expert_base,
            scale_component,
            intermediate_tiles,
            packed_output_tiles,
        ).launch(
            grid=(1, 1, sm_budget * Int32(2)),
            block=[self.threads_per_cta, 1, 1],
            min_blocks_per_mp=2,
            preferred_smem_carveout=100,
            use_pdl=bool(getattr(self, "p8_use_pdl", False)),
            stream=stream,
        )

    @cute.kernel
    def kernel_dx2(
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
        expert_rate: cute.Tensor,
        expert_base: cute.Tensor,
        scale_component: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        packed_output_tiles: cutlass.Int32,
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
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.griddepcontrol_wait()
        rows_capacity = Int32(token_map.shape[0])
        num_experts = Int32(expert_tile_base.shape[0] - 1)
        source_m_tiles = expert_tile_base[num_experts].to(Int32)
        output_tiles = packed_output_tiles * Int32(2)
        task_tail = source_m_tiles * output_tiles
        task_slot = Int32(bidz)
        while task_slot < task_tail:
            output_tile = task_slot % output_tiles
            source_m_tile = task_slot // output_tiles
            phase1_meta = source_m_tile * intermediate_tiles
            expert_idx = task_expert[phase1_meta].to(Int32)
            valid_rows = task_valid_rows[phase1_meta].to(Int32)
            if valid_rows > Int32(self.tile_m):
                valid_rows = Int32(self.tile_m)
            if valid_rows > Int32(0):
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
                    source_m_tile,
                    Int32(0),
                    expert_idx,
                    output_tile,
                    valid_rows,
                    rows_capacity,
                    intermediate_tiles,
                    packed_output_tiles,
                    expert_rate,
                    expert_base,
                )
            task_slot += Int32(gdimz)
        if cutlass.const_expr(getattr(self, "p8_use_pdl", False)):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


__all__.append("P8CoupledPrefillFC2KernelDX2")
