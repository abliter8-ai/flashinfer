"""P8 specialization of b12x's shared dynamic MoE kernel.

The kernel body is :class:`b12x.moe._shared.kernels.dynamic.kernel.MoEDynamicKernelBackend`;
this module holds only what the P8 arms add on top of it:

* the exact input boundary (BF16 -> FP16 -> H512 -> signed suh -> H128, then
  K32 amax/E4M3/UE8M0) for the M1 and grouped producers, including the D-x2
  and D-x2-RP variants a diagnostic subclass turns on;
* the phase-1/phase-2 owner classes that implement that boundary in the
  materialized arms;
* the two class-level selections that pin the P8 routing contract and the
  two-input-warp producer split.

Everything else - routing, task publication, the mainloop, the epilogue, the
scatter, the work sources - is the shared module's code, so a fix there
reaches the P8 arms without a hand port. The P8 programs' bytes are pinned by
the serving digests in the runtime tests, and this module is named in the
launch's ``__b12x_source_dependencies__`` so editing it invalidates them.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import (
    Int32,
    Int64,
    T,
    Uint8,
    Uint32,
    Uint64,
    dsl_user_op,
)

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_u32,
    st_shared_f32,
    st_shared_u32,
)
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_u64,
)
from b12x._lib.intrinsics.quantization import quantize_block_fp8_mx
from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.w4a8_trellis_decode import (
    _w4a8_had128_quad,
    _w4a8_trellis_permute_k32,
)

from b12x.moe._shared.p8.plan import supports_grouped_m16_1plane
from b12x.moe._shared.p8.kernels.w4a8_phase1 import (
    P8W4A8MaterializedPhase1Kernel,
)
from b12x.moe._shared.p8.kernels.w4a8_phase2 import (
    P8W4A8MaterializedPhase2Kernel,
)

# The phase owners are imported inside ``_owner_phase_kernels`` so a recipe
# that is not a P8 arm never loads them; name them for the compile cache's
# dependency tracer.
__b12x_source_dependencies__ = (
    "b12x.moe._shared.p8.kernels.fc2_k5_funnel",
    "b12x.moe._shared.p8.kernels.direct_m32_fc2",
    "b12x.moe._shared.p8.kernels.npk_decode",
    "b12x.moe._shared.p8.kernels.p8_small_m",
    "b12x.moe._shared.p8.kernels.policy_m32_fc1",
    "b12x.moe._shared.p8.kernels.policy_m32_fc2",
    "b12x.moe._shared.p8.kernels.row_alias376_fc1",
    "b12x.moe._shared.p8.kernels.route_hoist_prefill",
    "b12x.moe._shared.p8.kernels.grouped_fc2_grid376",
    "b12x.moe._shared.p8.kernels.route_hoist_k5",
    "b12x.moe._shared.p8.kernels.route_hoist_direct32",
    "b12x.moe._shared.p8.kernels.route_hoist_fc1",
    "b12x.moe._shared.p8.kernels.p8_narrow_fc1",
)

# Exact float32 encodings used by torch's terminal ``/ sqrt(N)`` in the
# full-coupled CPU reference.  Multiplying by the reciprocal twice (H128 then
# H4) is algebraically equivalent but can move an E4M3 tie by one code, so keep
# these as divisors and use div.rn.f32.
_P8_SQRT128_F32 = 11.313708305358887  # 0x413504f3
_P8_SQRT512_F32 = 22.627416610717773  # 0x41b504f3


@dsl_user_op
def _p8_ballot_eq_i32(lhs: Int32, rhs: Int32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide ballot of ``lhs == rhs`` across all 32 active lanes."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(lhs).ir_value(loc=loc, ip=ip), Int32(rhs).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_popc_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """Population count of a 32-bit lane mask."""

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_match_any_sync_i32(val: Int32, *, loc=None, ip=None) -> Uint32:
    """Warp-wide hardware CAM returning the 32-bit mask of lanes sharing ``val``."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_clz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    """Count leading zeros in a 32-bit unsigned mask."""

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "clz.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _p8_atomic_add_shared_u32(addr: Int32, val: Uint32, *, loc=None, ip=None) -> Uint32:
    """Shared-memory atomic add returning the previous 32-bit unsigned value."""

    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(addr).ir_value(loc=loc, ip=ip),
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
def _p8_warp_excl_scan_and_sum_i32(val: Int32, *, loc=None, ip=None):
    """Warp-wide Kogge-Stone exclusive prefix sum and total sum across all 32 lanes."""

    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(val).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .s32 x, t;\n"
        "  .reg .pred p;\n"
        "  mov.s32 x, $2;\n"
        "  shfl.sync.up.b32 t|p, x, 1, 0, 0xffffffff;  @p add.s32 x, x, t;\n"
        "  shfl.sync.up.b32 t|p, x, 2, 0, 0xffffffff;  @p add.s32 x, x, t;\n"
        "  shfl.sync.up.b32 t|p, x, 4, 0, 0xffffffff;  @p add.s32 x, x, t;\n"
        "  shfl.sync.up.b32 t|p, x, 8, 0, 0xffffffff;  @p add.s32 x, x, t;\n"
        "  shfl.sync.up.b32 t|p, x, 16, 0, 0xffffffff; @p add.s32 x, x, t;\n"
        "  sub.s32 $0, x, $2;\n"
        "  shfl.sync.idx.b32 $1, x, 31, 31, 0xffffffff;\n"
        "}",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_bf16x4_to_f16_f32x4(addr: Int64, *, loc=None, ip=None):
    """64-bit coherent load of four BF16 elements with exact FP16 storage rounding."""

    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 w0, w1;\n"
        "  .reg .b16 b0, b1, b2, b3, h0, h1, h2, h3;\n"
        "  .reg .f32 t0, t1, t2, t3;\n"
        "  ld.global.v2.b32 {w0, w1}, [$4];\n"
        "  mov.b32 {b0, b1}, w0;\n"
        "  mov.b32 {b2, b3}, w1;\n"
        "  cvt.f32.bf16 t0, b0; cvt.rn.f16.f32 h0, t0; cvt.f32.f16 $0, h0;\n"
        "  cvt.f32.bf16 t1, b1; cvt.rn.f16.f32 h1, t1; cvt.f32.f16 $1, h1;\n"
        "  cvt.f32.bf16 t2, b2; cvt.rn.f16.f32 h2, t2; cvt.f32.f16 $2, h2;\n"
        "  cvt.f32.bf16 t3, b3; cvt.rn.f16.f32 h3, t3; cvt.f32.f16 $3, h3;\n"
        "}",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_nc_bf16x4_to_f16_f32x4(addr: Int64, *, loc=None, ip=None):
    """64-bit non-coherent load of four BF16 elements with exact FP16 storage rounding."""

    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 w0, w1;\n"
        "  .reg .b16 b0, b1, b2, b3, h0, h1, h2, h3;\n"
        "  .reg .f32 t0, t1, t2, t3;\n"
        "  ld.global.nc.v2.b32 {w0, w1}, [$4];\n"
        "  mov.b32 {b0, b1}, w0;\n"
        "  mov.b32 {b2, b3}, w1;\n"
        "  cvt.f32.bf16 t0, b0; cvt.rn.f16.f32 h0, t0; cvt.f32.f16 $0, h0;\n"
        "  cvt.f32.bf16 t1, b1; cvt.rn.f16.f32 h1, t1; cvt.f32.f16 $1, h1;\n"
        "  cvt.f32.bf16 t2, b2; cvt.rn.f16.f32 h2, t2; cvt.f32.f16 $2, h2;\n"
        "  cvt.f32.bf16 t3, b3; cvt.rn.f16.f32 h3, t3; cvt.f32.f16 $3, h3;\n"
        "}",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_ld_global_nc_f16x4_to_f32x4(addr: Int64, *, loc=None, ip=None):
    """64-bit non-coherent load of four FP16 elements widened to FP32."""

    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{\n"
        "  .reg .b32 w0, w1;\n"
        "  .reg .b16 h0, h1, h2, h3;\n"
        "  ld.global.nc.v2.b32 {w0, w1}, [$4];\n"
        "  mov.b32 {h0, h1}, w0;\n"
        "  mov.b32 {h2, h3}, w1;\n"
        "  cvt.f32.f16 $0, h0;\n"
        "  cvt.f32.f16 $1, h1;\n"
        "  cvt.f32.f16 $2, h2;\n"
        "  cvt.f32.f16 $3, h3;\n"
        "}",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _p8_mul_rn_f32(
    a: cutlass.Float32,
    b: cutlass.Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Float32:
    """One separately rounded FP32 multiply, opaque to FMA contraction."""

    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _p8_had128_quad_unnormalized(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    lane: Int32,
):
    """Natural-order Sylvester H128 without terminal normalization."""

    s0 = v0 + v1
    d0 = v0 - v1
    s1 = v2 + v3
    d1 = v2 - v3
    h0 = s0 + s1
    h1 = d0 + d1
    h2 = s0 - s1
    h3 = d0 - d1
    for i in cutlass.range_constexpr(5):
        stride = 1 << i
        p0 = cute.arch.shuffle_sync_bfly(h0, offset=stride)
        p1 = cute.arch.shuffle_sync_bfly(h1, offset=stride)
        p2 = cute.arch.shuffle_sync_bfly(h2, offset=stride)
        p3 = cute.arch.shuffle_sync_bfly(h3, offset=stride)
        if (lane & Int32(stride)) != Int32(0):
            h0 = p0 - h0
            h1 = p1 - h1
            h2 = p2 - h2
            h3 = p3 - h3
        else:
            h0 = p0 + h0
            h1 = p1 + h1
            h2 = p2 + h2
            h3 = p3 + h3
    return h0, h1, h2, h3


@cute.jit
def _p8_had128_quad_reference_order(
    v0: cutlass.Float32,
    v1: cutlass.Float32,
    v2: cutlass.Float32,
    v3: cutlass.Float32,
    lane: Int32,
):
    """H128 with the CPU reference's one correctly-rounded terminal divide."""

    h0, h1, h2, h3 = _p8_had128_quad_unnormalized(v0, v1, v2, v3, lane)
    divisor = cutlass.Float32(_P8_SQRT128_F32)
    return (
        div_rn_f32(h0, divisor),
        div_rn_f32(h1, divisor),
        div_rn_f32(h2, divisor),
        div_rn_f32(h3, divisor),
    )


@cute.jit
def _p8_h512_mix_reference_order(
    x0: cutlass.Float32,
    x1: cutlass.Float32,
    x2: cutlass.Float32,
    x3: cutlass.Float32,
):
    """Finish H512 exactly as CPU butterfly strides 128 then 256."""

    r0 = x0 + x1
    r1 = x0 - x1
    r2 = x2 + x3
    r3 = x2 - x3
    divisor = cutlass.Float32(_P8_SQRT512_F32)
    return (
        div_rn_f32(r0 + r2, divisor),
        div_rn_f32(r1 + r3, divisor),
        div_rn_f32(r0 - r2, divisor),
        div_rn_f32(r1 - r3, divisor),
    )


@cute.jit
def _p8_scale_input_before_h128(
    value: cutlass.Float32,
    scale_component: cute.Tensor,
    input_col: Int32,
) -> cutlass.Float32:
    """Apply shared gate/up suh at Luke's exact pre-H128 FP16 boundary.

    This helper must run before both ``_w4a8_had128_quad`` and the E4M3 K32
    amax.  The scale component occupies the first H=4096 FP16 elements of the
    packed transform operand.  H512, when enabled by the coupled owner, runs
    before this helper and is not part of the scale component.
    """

    scaled = value * scale_component[input_col].to(cutlass.Float32)
    return cutlass.Float16(scaled).to(cutlass.Float32)


class P8DecodePrologueRP2Kernel:
    """Lightweight non-cooperative decode prologue for Grouped-RP2 small-M execution.

    Blocks ``0 .. num_tokens * 8 - 1`` execute one ``(token, H512)`` block per CTA
    across four warps (one H128 quarter per warp) for the exact full-coupled input
    boundary (BF16 -> FP16 -> H512 -> signed suh -> H128 -> two-term E4M3/UE8M0-K32
    RP2). Block ``num_tokens * 8`` groups equal routed expert IDs into tiles of up to
    8 routes, orders tiles longest-processing-time first, writes ``token_map``,
    ``task_expert``, and ``expert_tile_base``, and zeroes ``task_valid_rows``.
    """

    threads_per_cta = 128
    shared_words = 1536
    rp2_stride = 192

    @cute.jit
    def __call__(
        self,
        a_input: cute.Tensor,
        topk_ids: cute.Tensor,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        trellis_rotations: cute.Tensor,
        expert_rate: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        fc1_work_counter: cute.Tensor,
        fc2_work_counter: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
        stream: cuda.CUstream,
        *,
        skip_input_prep: cutlass.Int32 | None = None,
    ):
        num_tokens = Int32(a_input.shape[0])
        h512_per_row = Int32(a_input.shape[1]) >> Int32(9)
        grid_x = num_tokens * h512_per_row + Int32(1)
        if cutlass.const_expr(skip_input_prep is not None):
            if skip_input_prep != Int32(0):
                grid_x = Int32(1)
        self.kernel(
            a_input,
            topk_ids,
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            cute.recast_tensor(scale_storage, cutlass.Uint32),
            trellis_rotations,
            expert_rate,
            token_map,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            fc1_work_counter,
            fc2_work_counter,
            intermediate_tiles,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            preferred_smem_carveout=100,
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_input: cute.Tensor,
        topk_ids: cute.Tensor,
        packed_a_u32: cute.Tensor,
        scale_u32: cute.Tensor,
        trellis_rotations: cute.Tensor,
        expert_rate: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        fc1_work_counter: cute.Tensor,
        fc2_work_counter: cute.Tensor,
        intermediate_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid & Int32(31)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        cute.arch.griddepcontrol_wait()
        num_tokens = Int32(a_input.shape[0])
        hidden_cols = Int32(a_input.shape[1])
        h512_per_row = hidden_cols >> Int32(9)
        input_blocks = num_tokens * h512_per_row
        if Int32(bidx) > Int32(0) and Int32(bidx) <= input_blocks:
            b_idx = Int32(bidx) - Int32(1)
            tok = Int32(0)
            h512 = Int32(0)
            if h512_per_row == Int32(8):
                tok = b_idx >> Int32(3)
                h512 = b_idx & Int32(7)
            else:
                tok = b_idx // h512_per_row
                h512 = b_idx - tok * h512_per_row
            mx_blocks_per_row = hidden_cols >> Int32(5)
            words_per_row = hidden_cols >> Int32(2)
            scale_words_per_row = mx_blocks_per_row >> Int32(2)
            rp2_stride = Int32(self.rp2_stride)
            quarter = warp_idx
            warp_smem = smem_base + quarter * Int32(512)
            col = h512 * Int32(512) + quarter * Int32(128) + lane * Int32(4)
            x0, x1, x2, x3 = _p8_ld_global_bf16x4_to_f16_f32x4(
                get_ptr_as_int64(
                    a_input,
                    Int64(tok) * Int64(hidden_cols) + Int64(col),
                )
            )
            q0, q1, q2, q3 = _p8_had128_quad_unnormalized(x0, x1, x2, x3, lane)
            st_shared_f32(warp_smem + lane * Int32(16), q0)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(4), q1)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(8), q2)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(12), q3)
            cute.arch.sync_threads()
            mixed = cute.make_rmem_tensor((4,), cutlass.Float32)
            for component in cutlass.range_constexpr(4):
                c_off = lane * Int32(16) + Int32(component * 4)
                v0 = ld_shared_f32(smem_base + c_off)
                v1 = ld_shared_f32(smem_base + Int32(512) + c_off)
                v2 = ld_shared_f32(smem_base + Int32(1024) + c_off)
                v3 = ld_shared_f32(smem_base + Int32(1536) + c_off)
                y0, y1, y2, y3 = _p8_h512_mix_reference_order(v0, v1, v2, v3)
                ym = y0
                if quarter == Int32(1):
                    ym = y1
                elif quarter == Int32(2):
                    ym = y2
                elif quarter == Int32(3):
                    ym = y3
                mixed[component] = ym
            cute.arch.sync_threads()
            su0, su1, su2, su3 = _p8_ld_global_nc_f16x4_to_f32x4(
                get_ptr_as_int64(trellis_rotations, col)
            )
            h0 = _p8_mul_rn_f32(mixed[0], su0)
            h1 = _p8_mul_rn_f32(mixed[1], su1)
            h2 = _p8_mul_rn_f32(mixed[2], su2)
            h3 = _p8_mul_rn_f32(mixed[3], su3)
            h0, h1, h2, h3 = _p8_had128_quad_reference_order(h0, h1, h2, h3, lane)
            st_shared_f32(warp_smem + lane * Int32(16), h0)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(4), h1)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(8), h2)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(12), h3)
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
                val = ld_shared_f32(warp_smem + (block * Int32(32) + pi) * Int32(4))
                values4[elem] = val
                block_max = fmax_f32(block_max, fabs_f32(val))
            cute.arch.sync_warp()
            for offset in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                block_max = fmax_f32(block_max, other)
            rp2_scale, hi_byte = pow2_ceil_ue8m0(
                block_max * cutlass.Float32(1.0 / 448.0)
            )
            hi_inv = ue8m0_to_output_scale(hi_byte)
            hi_u32 = cvt_f32x4_to_e4m3x4(
                values4[0] * hi_inv,
                values4[1] * hi_inv,
                values4[2] * hi_inv,
                values4[3] * hi_inv,
            )
            dq0, dq1, dq2, dq3 = cvt_e4m3x4_to_f32x4(hi_u32)
            lo0 = values4[0] - dq0 * rp2_scale
            lo1 = values4[1] - dq1 * rp2_scale
            lo2 = values4[2] - dq2 * rp2_scale
            lo3 = values4[3] - dq3 * rp2_scale
            lo_max = fmax_f32(
                fmax_f32(fabs_f32(lo0), fabs_f32(lo1)),
                fmax_f32(fabs_f32(lo2), fabs_f32(lo3)),
            )
            for offset in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(lo_max, offset=1 << offset)
                lo_max = fmax_f32(lo_max, other)
            _, lo_byte = pow2_ceil_ue8m0(lo_max * cutlass.Float32(1.0 / 448.0))
            lo_inv = ue8m0_to_output_scale(lo_byte)
            lo_u32 = cvt_f32x4_to_e4m3x4(
                lo0 * lo_inv,
                lo1 * lo_inv,
                lo2 * lo_inv,
                lo3 * lo_inv,
            )
            col_word = h512 * Int32(128) + quarter * Int32(32) + lane
            packed_a_u32[tok * words_per_row + col_word] = hi_u32
            packed_a_u32[(tok + rp2_stride) * words_per_row + col_word] = lo_u32
            hi_sb0 = cute.arch.shuffle_sync(hi_byte, Int32(0)) & Uint32(0xFF)
            hi_sb1 = cute.arch.shuffle_sync(hi_byte, Int32(8)) & Uint32(0xFF)
            hi_sb2 = cute.arch.shuffle_sync(hi_byte, Int32(16)) & Uint32(0xFF)
            hi_sb3 = cute.arch.shuffle_sync(hi_byte, Int32(24)) & Uint32(0xFF)
            lo_sb0 = cute.arch.shuffle_sync(lo_byte, Int32(0)) & Uint32(0xFF)
            lo_sb1 = cute.arch.shuffle_sync(lo_byte, Int32(8)) & Uint32(0xFF)
            lo_sb2 = cute.arch.shuffle_sync(lo_byte, Int32(16)) & Uint32(0xFF)
            lo_sb3 = cute.arch.shuffle_sync(lo_byte, Int32(24)) & Uint32(0xFF)
            if lane == Int32(0):
                scale_col_word = h512 * Int32(4) + quarter
                scale_u32[tok * scale_words_per_row + scale_col_word] = (
                    hi_sb0
                    | (hi_sb1 << Uint32(8))
                    | (hi_sb2 << Uint32(16))
                    | (hi_sb3 << Uint32(24))
                )
                scale_u32[(tok + rp2_stride) * scale_words_per_row + scale_col_word] = (
                    lo_sb0
                    | (lo_sb1 << Uint32(8))
                    | (lo_sb2 << Uint32(16))
                    | (lo_sb3 << Uint32(24))
                )
        else:
            num_routes = Int32(topk_ids.shape[0])
            num_experts = Int32(expert_tile_base.shape[0]) - Int32(1)
            if num_routes <= Int32(32):
                if warp_idx == Int32(0):
                    my_e = Int32(-2) - lane
                    match_key = my_e
                    if lane < num_routes:
                        my_e = topk_ids[lane].to(Int32)
                        if my_e < Int32(0) or my_e >= num_experts:
                            match_key = Int32(-100) - lane
                        else:
                            match_key = my_e
                    eq_mask = _p8_match_any_sync_i32(match_key)
                    lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    incl_mask = (lane_mask << Uint32(1)) | Uint32(1)
                    rank_before = _p8_popc_u32(eq_mask & lane_mask)
                    total_same = _p8_popc_u32(eq_mask)
                    my_q = rank_before & Int32(7)
                    my_starts = Int32(0)
                    my_bucket = Int32(4)
                    my_vrows = Int32(1)
                    if lane < num_routes and my_q == Int32(0):
                        my_starts = Int32(1)
                        if my_e < Int32(0) or my_e >= num_experts:
                            my_bucket = Int32(3)
                            my_vrows = Int32(1)
                        else:
                            bkt = Int32(3) - expert_rate[my_e].to(Int32)
                            if bkt < Int32(0):
                                bkt = Int32(0)
                            if bkt > Int32(3):
                                bkt = Int32(3)
                            my_bucket = bkt
                            rem = total_same - rank_before
                            if rem > Int32(8):
                                rem = Int32(8)
                            my_vrows = rem
                    leader_mask = _p8_ballot_eq_i32(my_starts, Int32(1))
                    leaders_le = eq_mask & leader_mask & incl_mask
                    leader_lane = Int32(31) - _p8_clz_u32(leaders_le)
                    m0 = _p8_ballot_eq_i32(my_bucket, Int32(0))
                    m1 = _p8_ballot_eq_i32(my_bucket, Int32(1))
                    m2 = _p8_ballot_eq_i32(my_bucket, Int32(2))
                    m3 = _p8_ballot_eq_i32(my_bucket, Int32(3))
                    off0 = Int32(0)
                    off1 = _p8_popc_u32(m0)
                    off2 = off1 + _p8_popc_u32(m1)
                    off3 = off2 + _p8_popc_u32(m2)
                    total_tiles = off3 + _p8_popc_u32(m3)
                    own_tile = Int32(0)
                    if my_bucket == Int32(0):
                        own_tile = off0 + _p8_popc_u32(m0 & lane_mask)
                    elif my_bucket == Int32(1):
                        own_tile = off1 + _p8_popc_u32(m1 & lane_mask)
                    elif my_bucket == Int32(2):
                        own_tile = off2 + _p8_popc_u32(m2 & lane_mask)
                    elif my_bucket == Int32(3):
                        own_tile = off3 + _p8_popc_u32(m3 & lane_mask)
                    my_tile = cute.arch.shuffle_sync(own_tile, leader_lane)
                    if lane < num_routes:
                        token_map[my_tile * Int32(16) + my_q] = lane
                        if my_starts != Int32(0):
                            task_expert[my_tile] = my_e
                            token_map[my_tile * Int32(16) + Int32(8)] = my_vrows
                    if lane == Int32(0):
                        fc1_work_counter[Int32(0)] = Int32(0)
                        fc2_work_counter[Int32(0)] = Int32(0)
                        expert_tile_base[num_experts] = total_tiles
                    z = lane
                    while z < total_tiles * intermediate_tiles:
                        task_valid_rows[z] = Int32(0)
                        z += Int32(32)
            elif num_routes <= Int32(128):
                s_exp_base = smem_base
                s_starts_base = smem_base + Int32(512)
                s_prefix_base = smem_base + Int32(1024)
                exp_init = Int32(-1)
                if tid < num_routes:
                    exp_init = topk_ids[tid].to(Int32)
                st_shared_u32(
                    s_exp_base + (tid << Int32(2)),
                    Uint32(exp_init),
                )
                cute.arch.sync_threads()
                my_e = exp_init
                my_starts = Int32(0)
                my_bucket = Int32(4)
                my_q = Int32(0)
                my_vrows = Int32(1)
                leader_j = tid
                if tid < num_routes:
                    if my_e < Int32(0) or my_e >= num_experts:
                        my_starts = Int32(1)
                        my_bucket = Int32(3)
                        my_q = Int32(0)
                        my_vrows = Int32(1)
                        leader_j = tid
                    else:
                        seen = Int32(0)
                        rank_before = Int32(0)
                        j4_end = (num_routes + Int32(3)) & Int32(-4)
                        j = Int32(0)
                        while j < j4_end:
                            e0, e1, e2, e3 = ld_shared_v4_u32(
                                s_exp_base + (j << Int32(2))
                            )
                            if Int32(e0) == my_e:
                                if j <= tid and (seen & Int32(7)) == Int32(0):
                                    leader_j = j
                                if j == tid:
                                    rank_before = seen
                                seen += Int32(1)
                            j1 = j + Int32(1)
                            if Int32(e1) == my_e:
                                if j1 <= tid and (seen & Int32(7)) == Int32(0):
                                    leader_j = j1
                                if j1 == tid:
                                    rank_before = seen
                                seen += Int32(1)
                            j2 = j + Int32(2)
                            if Int32(e2) == my_e:
                                if j2 <= tid and (seen & Int32(7)) == Int32(0):
                                    leader_j = j2
                                if j2 == tid:
                                    rank_before = seen
                                seen += Int32(1)
                            j3 = j + Int32(3)
                            if Int32(e3) == my_e:
                                if j3 <= tid and (seen & Int32(7)) == Int32(0):
                                    leader_j = j3
                                if j3 == tid:
                                    rank_before = seen
                                seen += Int32(1)
                            j += Int32(4)
                        my_q = rank_before & Int32(7)
                        if my_q == Int32(0):
                            my_starts = Int32(1)
                            bkt = Int32(3) - expert_rate[my_e].to(Int32)
                            if bkt < Int32(0):
                                bkt = Int32(0)
                            if bkt > Int32(3):
                                bkt = Int32(3)
                            my_bucket = bkt
                            rem = seen - rank_before
                            if rem > Int32(8):
                                rem = Int32(8)
                            my_vrows = rem
                st_shared_u32(s_starts_base + (tid << Int32(2)), Uint32(my_bucket))
                cute.arch.sync_threads()
                # Order grouped tiles longest-processing-time first (k4 -> k3 -> p25 -> k2)
                # via warp-wide ballot + popc across 32-route chunks so dynamic work-stealing tails hold k2 tiles.
                if warp_idx == Int32(0):
                    c0 = Int32(0)
                    c1 = Int32(0)
                    c2 = Int32(0)
                    c3 = Int32(0)
                    base = Int32(0)
                    while base < num_routes:
                        bval = Int32(
                            ld_shared_u32(s_starts_base + ((base + lane) << Int32(2)))
                        )
                        c0 += _p8_popc_u32(_p8_ballot_eq_i32(bval, Int32(0)))
                        c1 += _p8_popc_u32(_p8_ballot_eq_i32(bval, Int32(1)))
                        c2 += _p8_popc_u32(_p8_ballot_eq_i32(bval, Int32(2)))
                        c3 += _p8_popc_u32(_p8_ballot_eq_i32(bval, Int32(3)))
                        base += Int32(32)
                    off0 = Int32(0)
                    off1 = c0
                    off2 = c0 + c1
                    off3 = off2 + c2
                    total_tiles = off3 + c3
                    lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    base = Int32(0)
                    while base < num_routes:
                        idx = base + lane
                        bval = Int32(ld_shared_u32(s_starts_base + (idx << Int32(2))))
                        m0 = _p8_ballot_eq_i32(bval, Int32(0))
                        m1 = _p8_ballot_eq_i32(bval, Int32(1))
                        m2 = _p8_ballot_eq_i32(bval, Int32(2))
                        m3 = _p8_ballot_eq_i32(bval, Int32(3))
                        if bval == Int32(0):
                            st_shared_u32(
                                s_prefix_base + (idx << Int32(2)),
                                Uint32(off0 + _p8_popc_u32(m0 & lane_mask)),
                            )
                        elif bval == Int32(1):
                            st_shared_u32(
                                s_prefix_base + (idx << Int32(2)),
                                Uint32(off1 + _p8_popc_u32(m1 & lane_mask)),
                            )
                        elif bval == Int32(2):
                            st_shared_u32(
                                s_prefix_base + (idx << Int32(2)),
                                Uint32(off2 + _p8_popc_u32(m2 & lane_mask)),
                            )
                        elif bval == Int32(3):
                            st_shared_u32(
                                s_prefix_base + (idx << Int32(2)),
                                Uint32(off3 + _p8_popc_u32(m3 & lane_mask)),
                            )
                        off0 += _p8_popc_u32(m0)
                        off1 += _p8_popc_u32(m1)
                        off2 += _p8_popc_u32(m2)
                        off3 += _p8_popc_u32(m3)
                        base += Int32(32)
                    if lane == Int32(0):
                        st_shared_u32(
                            s_prefix_base + (num_routes << Int32(2)),
                            Uint32(total_tiles),
                        )
                        fc1_work_counter[Int32(0)] = Int32(0)
                        fc2_work_counter[Int32(0)] = Int32(0)
                        expert_tile_base[num_experts] = total_tiles
                cute.arch.sync_threads()
                num_tiles = Int32(
                    ld_shared_u32(s_prefix_base + (num_routes << Int32(2)))
                )
                if tid < num_routes:
                    my_tile = Int32(
                        ld_shared_u32(s_prefix_base + (leader_j << Int32(2)))
                    )
                    token_map[my_tile * Int32(16) + my_q] = tid
                    if my_starts != Int32(0):
                        task_expert[my_tile] = my_e
                        token_map[my_tile * Int32(16) + Int32(8)] = my_vrows
                z = tid
                while z < num_tiles * intermediate_tiles:
                    task_valid_rows[z] = Int32(0)
                    z += Int32(128)
            else:
                r = tid
                while r < num_routes:
                    token_map[r * Int32(16)] = r
                    token_map[r * Int32(16) + Int32(8)] = Int32(1)
                    task_expert[r] = topk_ids[r].to(Int32)
                    r += Int32(128)
                if tid == Int32(0):
                    fc1_work_counter[Int32(0)] = Int32(0)
                    fc2_work_counter[Int32(0)] = Int32(0)
                    expert_tile_base[num_experts] = num_routes
                z = tid
                while z < num_routes * intermediate_tiles:
                    task_valid_rows[z] = Int32(0)
                    z += Int32(128)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class P8GroupedM16PrologueKernel:
    """Non-cooperative 1-plane grouped prologue for M16 expert tiling at M > 16.

    Blocks ``0 .. num_tokens * 8 - 1`` execute one ``(token, H512)`` block per CTA
    across four warps (one H128 quarter per warp) for the exact full-coupled 1-plane
    input boundary (BF16 -> FP16 -> H512 -> signed suh -> H128 -> E4M3/UE8M0-K32).
    Block ``num_tokens * 8`` histograms routed expert IDs in shared memory, orders
    M16 tiles longest-processing-time first (``k4 -> k3 -> p25 -> k2``), writes
    ``task_expert``, ``task_valid_rows``, ``token_map``, and ``expert_tile_base``,
    and resets the FC1/FC2 work-stealing counters in ``fc1_work_counter[0]`` and
    ``fc2_work_counter[0]``.
    """

    threads_per_cta = 128
    shared_words = 1536

    @cute.jit
    def __call__(
        self,
        a_input: cute.Tensor,
        topk_ids: cute.Tensor,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        trellis_rotations: cute.Tensor,
        expert_rate: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        fc1_work_counter: cute.Tensor,
        fc2_work_counter: cute.Tensor,
        stream: cuda.CUstream,
        *,
        skip_input_prep: cutlass.Int32 | None = None,
    ):
        num_tokens = Int32(a_input.shape[0])
        h512_per_row = Int32(a_input.shape[1]) >> Int32(9)
        grid_x = num_tokens * h512_per_row + Int32(1)
        if cutlass.const_expr(skip_input_prep is not None):
            if skip_input_prep != Int32(0):
                grid_x = Int32(1)
        self.kernel(
            a_input,
            topk_ids,
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            cute.recast_tensor(scale_storage, cutlass.Uint32),
            trellis_rotations,
            expert_rate,
            token_map,
            task_expert,
            task_valid_rows,
            expert_tile_base,
            fc1_work_counter,
            fc2_work_counter,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            preferred_smem_carveout=100,
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_input: cute.Tensor,
        topk_ids: cute.Tensor,
        packed_a_u32: cute.Tensor,
        scale_u32: cute.Tensor,
        trellis_rotations: cute.Tensor,
        expert_rate: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        fc1_work_counter: cute.Tensor,
        fc2_work_counter: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid & Int32(31)
        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        cute.arch.griddepcontrol_wait()
        num_tokens = Int32(a_input.shape[0])
        hidden_cols = Int32(a_input.shape[1])
        h512_per_row = hidden_cols >> Int32(9)
        input_blocks = num_tokens * h512_per_row
        if Int32(bidx) > Int32(0) and Int32(bidx) <= input_blocks:
            b_idx = Int32(bidx) - Int32(1)
            tok = Int32(0)
            h512 = Int32(0)
            if h512_per_row == Int32(8):
                tok = b_idx >> Int32(3)
                h512 = b_idx & Int32(7)
            else:
                tok = b_idx // h512_per_row
                h512 = b_idx - tok * h512_per_row
            mx_blocks_per_row = hidden_cols >> Int32(5)
            words_per_row = hidden_cols >> Int32(2)
            scale_words_per_row = mx_blocks_per_row >> Int32(2)
            quarter = warp_idx
            warp_smem = smem_base + quarter * Int32(512)
            col = h512 * Int32(512) + quarter * Int32(128) + lane * Int32(4)
            x0, x1, x2, x3 = _p8_ld_global_bf16x4_to_f16_f32x4(
                get_ptr_as_int64(
                    a_input,
                    Int64(tok) * Int64(hidden_cols) + Int64(col),
                )
            )
            q0, q1, q2, q3 = _p8_had128_quad_unnormalized(x0, x1, x2, x3, lane)
            st_shared_f32(warp_smem + lane * Int32(16), q0)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(4), q1)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(8), q2)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(12), q3)
            cute.arch.sync_threads()
            mixed = cute.make_rmem_tensor((4,), cutlass.Float32)
            for component in cutlass.range_constexpr(4):
                c_off = lane * Int32(16) + Int32(component * 4)
                v0 = ld_shared_f32(smem_base + c_off)
                v1 = ld_shared_f32(smem_base + Int32(512) + c_off)
                v2 = ld_shared_f32(smem_base + Int32(1024) + c_off)
                v3 = ld_shared_f32(smem_base + Int32(1536) + c_off)
                y0, y1, y2, y3 = _p8_h512_mix_reference_order(v0, v1, v2, v3)
                ym = y0
                if quarter == Int32(1):
                    ym = y1
                elif quarter == Int32(2):
                    ym = y2
                elif quarter == Int32(3):
                    ym = y3
                mixed[component] = ym
            cute.arch.sync_threads()
            su0, su1, su2, su3 = _p8_ld_global_nc_f16x4_to_f32x4(
                get_ptr_as_int64(trellis_rotations, col)
            )
            h0 = _p8_mul_rn_f32(mixed[0], su0)
            h1 = _p8_mul_rn_f32(mixed[1], su1)
            h2 = _p8_mul_rn_f32(mixed[2], su2)
            h3 = _p8_mul_rn_f32(mixed[3], su3)
            h0, h1, h2, h3 = _p8_had128_quad_reference_order(h0, h1, h2, h3, lane)
            st_shared_f32(warp_smem + lane * Int32(16), h0)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(4), h1)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(8), h2)
            st_shared_f32(warp_smem + lane * Int32(16) + Int32(12), h3)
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
                val = ld_shared_f32(warp_smem + (block * Int32(32) + pi) * Int32(4))
                values4[elem] = val
                block_max = fmax_f32(block_max, fabs_f32(val))
            for offset in cutlass.range_constexpr(3):
                other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                block_max = fmax_f32(block_max, other)
            _, hi_byte = pow2_ceil_ue8m0(block_max * cutlass.Float32(1.0 / 448.0))
            hi_inv = ue8m0_to_output_scale(hi_byte)
            hi_u32 = cvt_f32x4_to_e4m3x4(
                values4[0] * hi_inv,
                values4[1] * hi_inv,
                values4[2] * hi_inv,
                values4[3] * hi_inv,
            )
            col_word = h512 * Int32(128) + quarter * Int32(32) + lane
            packed_a_u32[tok * words_per_row + col_word] = hi_u32
            hi_sb0 = cute.arch.shuffle_sync(hi_byte, Int32(0)) & Uint32(0xFF)
            hi_sb1 = cute.arch.shuffle_sync(hi_byte, Int32(8)) & Uint32(0xFF)
            hi_sb2 = cute.arch.shuffle_sync(hi_byte, Int32(16)) & Uint32(0xFF)
            hi_sb3 = cute.arch.shuffle_sync(hi_byte, Int32(24)) & Uint32(0xFF)
            if lane == Int32(0):
                scale_col_word = h512 * Int32(4) + quarter
                scale_u32[tok * scale_words_per_row + scale_col_word] = (
                    hi_sb0
                    | (hi_sb1 << Uint32(8))
                    | (hi_sb2 << Uint32(16))
                    | (hi_sb3 << Uint32(24))
                )
        else:
            num_routes = Int32(topk_ids.shape[0])
            num_experts = Int32(expert_tile_base.shape[0]) - Int32(1)
            s_count_base = smem_base
            s_tile_base = smem_base + Int32(2048)
            s_cursor_base = smem_base + Int32(4096)
            i_init = tid
            while i_init <= num_experts:
                st_shared_u32(s_count_base + (i_init << Int32(2)), Uint32(0))
                st_shared_u32(s_cursor_base + (i_init << Int32(2)), Uint32(0))
                i_init += Int32(128)
            cute.arch.sync_threads()
            r_idx = tid
            while r_idx < num_routes:
                exp_v = topk_ids[r_idx].to(Int32)
                b_slot = exp_v
                if b_slot < Int32(0) or b_slot >= num_experts:
                    b_slot = num_experts
                _ = _p8_atomic_add_shared_u32(
                    s_count_base + (b_slot << Int32(2)), Uint32(1)
                )
                r_idx += Int32(128)
            cute.arch.sync_threads()
            if warp_idx == Int32(0):
                c0 = Int32(0)
                c1 = Int32(0)
                c2 = Int32(0)
                c3 = Int32(0)
                base = Int32(0)
                while base < num_experts:
                    idx = base + lane
                    cnt = Int32(0)
                    bkt = Int32(4)
                    if idx < num_experts:
                        cnt = Int32(ld_shared_u32(s_count_base + (idx << Int32(2))))
                        if cnt > Int32(0):
                            rc = Int32(3) - expert_rate[idx].to(Int32)
                            if rc < Int32(0):
                                rc = Int32(0)
                            if rc > Int32(3):
                                rc = Int32(3)
                            bkt = rc
                    tiles_e = (cnt + Int32(15)) >> Int32(4)
                    v0 = Int32(0)
                    v1 = Int32(0)
                    v2 = Int32(0)
                    v3 = Int32(0)
                    if bkt == Int32(0):
                        v0 = tiles_e
                    elif bkt == Int32(1):
                        v1 = tiles_e
                    elif bkt == Int32(2):
                        v2 = tiles_e
                    elif bkt == Int32(3):
                        v3 = tiles_e
                    _, sum0 = _p8_warp_excl_scan_and_sum_i32(v0)
                    _, sum1 = _p8_warp_excl_scan_and_sum_i32(v1)
                    _, sum2 = _p8_warp_excl_scan_and_sum_i32(v2)
                    _, sum3 = _p8_warp_excl_scan_and_sum_i32(v3)
                    c0 += sum0
                    c1 += sum1
                    c2 += sum2
                    c3 += sum3
                    base += Int32(32)
                off0 = Int32(0)
                off1 = c0
                off2 = off1 + c1
                off3 = off2 + c2
                off4 = off3 + c3
                base = Int32(0)
                while base < num_experts:
                    idx = base + lane
                    cnt = Int32(0)
                    bkt = Int32(4)
                    if idx < num_experts:
                        cnt = Int32(ld_shared_u32(s_count_base + (idx << Int32(2))))
                        if cnt > Int32(0):
                            rc = Int32(3) - expert_rate[idx].to(Int32)
                            if rc < Int32(0):
                                rc = Int32(0)
                            if rc > Int32(3):
                                rc = Int32(3)
                            bkt = rc
                    tiles_e = (cnt + Int32(15)) >> Int32(4)
                    v0 = Int32(0)
                    v1 = Int32(0)
                    v2 = Int32(0)
                    v3 = Int32(0)
                    if bkt == Int32(0):
                        v0 = tiles_e
                    elif bkt == Int32(1):
                        v1 = tiles_e
                    elif bkt == Int32(2):
                        v2 = tiles_e
                    elif bkt == Int32(3):
                        v3 = tiles_e
                    ex0, sum0 = _p8_warp_excl_scan_and_sum_i32(v0)
                    ex1, sum1 = _p8_warp_excl_scan_and_sum_i32(v1)
                    ex2, sum2 = _p8_warp_excl_scan_and_sum_i32(v2)
                    ex3, sum3 = _p8_warp_excl_scan_and_sum_i32(v3)
                    if bkt == Int32(0):
                        st_shared_u32(
                            s_tile_base + (idx << Int32(2)), Uint32(off0 + ex0)
                        )
                    elif bkt == Int32(1):
                        st_shared_u32(
                            s_tile_base + (idx << Int32(2)), Uint32(off1 + ex1)
                        )
                    elif bkt == Int32(2):
                        st_shared_u32(
                            s_tile_base + (idx << Int32(2)), Uint32(off2 + ex2)
                        )
                    elif bkt == Int32(3):
                        st_shared_u32(
                            s_tile_base + (idx << Int32(2)), Uint32(off3 + ex3)
                        )
                    off0 += sum0
                    off1 += sum1
                    off2 += sum2
                    off3 += sum3
                    base += Int32(32)
                if lane == Int32(0):
                    inv_cnt = Int32(
                        ld_shared_u32(s_count_base + (num_experts << Int32(2)))
                    )
                    inv_tiles = (inv_cnt + Int32(15)) >> Int32(4)
                    st_shared_u32(s_tile_base + (num_experts << Int32(2)), Uint32(off4))
                    total_tiles = off4 + inv_tiles
                    fc1_work_counter[Int32(0)] = Int32(0)
                    fc2_work_counter[Int32(0)] = Int32(0)
                    expert_tile_base[num_experts] = total_tiles
            cute.arch.sync_threads()
            e_idx = tid
            while e_idx <= num_experts:
                cnt = Int32(ld_shared_u32(s_count_base + (e_idx << Int32(2))))
                if cnt > Int32(0):
                    t_base = Int32(ld_shared_u32(s_tile_base + (e_idx << Int32(2))))
                    exp_out = e_idx
                    if e_idx == num_experts:
                        exp_out = Int32(-1)
                    rem = cnt
                    t_off = Int32(0)
                    while rem > Int32(0):
                        vr = rem
                        if vr > Int32(16):
                            vr = Int32(16)
                        task_expert[t_base + t_off] = exp_out
                        task_valid_rows[t_base + t_off] = vr
                        rem -= Int32(16)
                        t_off += Int32(1)
                e_idx += Int32(128)
            r_out = tid
            while r_out < num_routes:
                exp_v = topk_ids[r_out].to(Int32)
                b_slot = exp_v
                if b_slot < Int32(0) or b_slot >= num_experts:
                    b_slot = num_experts
                pos = Int32(
                    _p8_atomic_add_shared_u32(
                        s_cursor_base + (b_slot << Int32(2)), Uint32(1)
                    )
                )
                t_base = Int32(ld_shared_u32(s_tile_base + (b_slot << Int32(2))))
                tile_idx = t_base + (pos >> Int32(4))
                row_in_tile = pos & Int32(15)
                token_map[tile_idx * Int32(16) + row_in_tile] = r_out
                r_out += Int32(128)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


@dsl_user_op
def _p8_atomic_add_global_u32(ptr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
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


class P8GroupedM64PrologueKernel:
    """Non-cooperative full-grid H512->H128->MXFP8 input + multi-CTA M64 routing prologue.

    Phase 1 runs the exact 4-warp H512 -> signed ``suh`` -> H128 -> P8-permuted
    E4M3/UE8M0 input boundary across all SMs while block 0 zeroes ``row_counts``,
    ``expert_write_rows``, and the work-stealing counters at the tail of
    ``task_expert``. Phase 2 histograms ``topk_ids`` across up to 64 CTAs
    (clamped to the active SM budget) via SMEM reduction + per-expert global
    atomicAdd. Phase 3 runs the 1-warp M64 prefix scan in SMEM and scatters
    ``token_map`` across the same routing grid using per-CTA block reservation
    (at most one global atomic per active expert per CTA).
    """

    route_ctas = 64

    @cute.jit
    def __call__(
        self,
        a_input: cute.Tensor,
        topk_ids: cute.Tensor,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        trellis_rotations: cute.Tensor,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        token_map: cute.Tensor,
        task_expert: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        gate_tile_cnt: Int32,
        stream: cuda.CUstream,
        *,
        skip_input_prep: cutlass.Int32 | None = None,
        max_active_clusters: cutlass.Int32 | None = None,
    ):
        sm_budget = Int32(188)
        if cutlass.const_expr(max_active_clusters is not None):
            sm_budget = max_active_clusters
        if sm_budget < Int32(1):
            sm_budget = Int32(1)
        max_input_grid = sm_budget * Int32(5)
        route_grid = Int32(self.route_ctas)
        if sm_budget < route_grid:
            route_grid = sm_budget
        num_tokens = Int32(a_input.shape[0])
        h512_per_row = Int32(a_input.shape[1]) >> Int32(9)
        total_units = num_tokens * h512_per_row
        grid_x = (total_units + Int32(7)) >> Int32(3)
        if grid_x > max_input_grid:
            grid_x = max_input_grid
        if grid_x < Int32(1):
            grid_x = Int32(1)
        skip_flag = Int32(0)
        if cutlass.const_expr(skip_input_prep is not None):
            if skip_input_prep != Int32(0):
                grid_x = Int32(1)
                skip_flag = Int32(1)
        self.kernel_input_and_zero(
            a_input,
            cute.recast_tensor(packed_a_storage, cutlass.Uint32),
            cute.recast_tensor(scale_storage, cutlass.Uint32),
            trellis_rotations,
            row_counts,
            expert_write_rows,
            task_expert,
            expert_tile_base,
            skip_flag,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            use_pdl=True,
            stream=stream,
        )
        self.kernel_hist(
            topk_ids,
            row_counts,
            expert_tile_base,
        ).launch(
            grid=(route_grid, 1, 1),
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            use_pdl=True,
            stream=stream,
        )
        self.kernel_scan_scatter(
            topk_ids,
            row_counts,
            expert_write_rows,
            token_map,
            task_valid_rows,
            expert_tile_base,
            gate_tile_cnt,
        ).launch(
            grid=(route_grid, 1, 1),
            block=[256, 1, 1],
            cluster=[1, 1, 1],
            use_pdl=True,
            stream=stream,
        )

    @cute.kernel
    def kernel_input_and_zero(
        self,
        a_input: cute.Tensor,
        packed_a_u32: cute.Tensor,
        scale_u32: cute.Tensor,
        trellis_rotations: cute.Tensor,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        task_expert: cute.Tensor,
        expert_tile_base: cute.Tensor,
        skip_input_prep: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        bid = Int32(bidx)
        warp_idx = tid >> Int32(5)
        lane = tid & Int32(31)
        cute.arch.griddepcontrol_wait()

        if bid == Int32(0):
            num_experts = Int32(expert_tile_base.shape[0]) - Int32(1)
            te_len = Int32(task_expert.shape[0])
            if tid < Int32(16) and tid < te_len:
                task_expert[te_len - Int32(1) - tid] = Int32(0)
            e_idx = tid
            while e_idx < num_experts:
                row_counts[e_idx] = Int32(0)
                expert_write_rows[e_idx] = Int32(0)
                e_idx += Int32(256)

        num_tokens = Int32(a_input.shape[0])
        hidden_cols = Int32(a_input.shape[1])
        h512_per_row = hidden_cols >> Int32(9)
        total_units = num_tokens * h512_per_row
        mx_blocks_per_row = hidden_cols >> Int32(5)
        words_per_row = hidden_cols >> Int32(2)
        scale_words_per_row = mx_blocks_per_row >> Int32(2)

        block = lane >> Int32(3)
        word = lane & Int32(7)
        src_lo = (
            (block << Int32(3))
            | (word & Int32(4))
            | ((word & Int32(1)) ^ ((word >> Int32(2)) & Int32(1)))
        )
        src_hi = src_lo | Int32(2)

        total_warps = Int32(gdimx) << Int32(3)
        unit = (bid << Int32(3)) + warp_idx
        if skip_input_prep != Int32(0):
            unit = total_units
        while unit < total_units:
            tok = Int32(0)
            h512 = Int32(0)
            if h512_per_row == Int32(8):
                tok = unit >> Int32(3)
                h512 = unit & Int32(7)
            elif h512_per_row == Int32(10):
                tok = ((Int64(unit) * Int64(0xCCCCCCCD)) >> Int64(35)).to(Int32)
                h512 = unit - tok * Int32(10)
            else:
                tok = unit // h512_per_row
                h512 = unit - tok * h512_per_row
            row_elem_base = Int64(tok) * Int64(hidden_cols)
            quarters = tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32) for _q in range(4)
            )
            for quarter in cutlass.range_constexpr(4):
                col = h512 * Int32(512) + Int32(quarter * 128) + (lane << Int32(2))
                if cutlass.const_expr(a_input.element_type == cutlass.BFloat16):
                    x0, x1, x2, x3 = _p8_ld_global_nc_bf16x4_to_f16_f32x4(
                        get_ptr_as_int64(a_input, row_elem_base + Int64(col))
                    )
                else:
                    x0, x1, x2, x3 = _p8_ld_global_nc_f16x4_to_f32x4(
                        get_ptr_as_int64(a_input, row_elem_base + Int64(col))
                    )
                q0, q1, q2, q3 = _p8_had128_quad_unnormalized(x0, x1, x2, x3, lane)
                quarters[quarter][0] = q0
                quarters[quarter][1] = q1
                quarters[quarter][2] = q2
                quarters[quarter][3] = q3
            for component in cutlass.range_constexpr(4):
                y0, y1, y2, y3 = _p8_h512_mix_reference_order(
                    quarters[0][component],
                    quarters[1][component],
                    quarters[2][component],
                    quarters[3][component],
                )
                quarters[0][component] = y0
                quarters[1][component] = y1
                quarters[2][component] = y2
                quarters[3][component] = y3
            for quarter in cutlass.range_constexpr(4):
                col = h512 * Int32(512) + Int32(quarter * 128) + (lane << Int32(2))
                su0, su1, su2, su3 = _p8_ld_global_nc_f16x4_to_f32x4(
                    get_ptr_as_int64(trellis_rotations, Int64(col))
                )
                h0 = _p8_mul_rn_f32(quarters[quarter][0], su0)
                h1 = _p8_mul_rn_f32(quarters[quarter][1], su1)
                h2 = _p8_mul_rn_f32(quarters[quarter][2], su2)
                h3 = _p8_mul_rn_f32(quarters[quarter][3], su3)
                h0, h1, h2, h3 = _p8_had128_quad_reference_order(h0, h1, h2, h3, lane)
                u0 = cute.arch.shuffle_sync(h0, src_lo)
                u1 = cute.arch.shuffle_sync(h1, src_lo)
                u2 = cute.arch.shuffle_sync(h2, src_lo)
                u3 = cute.arch.shuffle_sync(h3, src_lo)
                v0 = cute.arch.shuffle_sync(h0, src_hi)
                v1 = cute.arch.shuffle_sync(h1, src_hi)
                v2 = cute.arch.shuffle_sync(h2, src_hi)
                v3 = cute.arch.shuffle_sync(h3, src_hi)
                p0, p1, p2, p3 = u0, u1, v0, v1
                if (word & Int32(2)) != Int32(0):
                    p0, p1, p2, p3 = u2, u3, v2, v3
                block_max = fmax_f32(
                    fmax_f32(fabs_f32(p0), fabs_f32(p1)),
                    fmax_f32(fabs_f32(p2), fabs_f32(p3)),
                )
                for offset in cutlass.range_constexpr(3):
                    other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                    block_max = fmax_f32(block_max, other)
                _, hi_byte = pow2_ceil_ue8m0(block_max * cutlass.Float32(1.0 / 448.0))
                hi_inv = ue8m0_to_output_scale(hi_byte)
                hi_u32 = cvt_f32x4_to_e4m3x4(
                    p0 * hi_inv,
                    p1 * hi_inv,
                    p2 * hi_inv,
                    p3 * hi_inv,
                )
                col_word = h512 * Int32(128) + Int32(quarter * 32) + lane
                packed_a_u32[tok * words_per_row + col_word] = hi_u32
                hi_sb0 = cute.arch.shuffle_sync(hi_byte, Int32(0)) & Uint32(0xFF)
                hi_sb1 = cute.arch.shuffle_sync(hi_byte, Int32(8)) & Uint32(0xFF)
                hi_sb2 = cute.arch.shuffle_sync(hi_byte, Int32(16)) & Uint32(0xFF)
                hi_sb3 = cute.arch.shuffle_sync(hi_byte, Int32(24)) & Uint32(0xFF)
                if lane == Int32(0):
                    scale_col_word = h512 * Int32(4) + Int32(quarter)
                    scale_u32[tok * scale_words_per_row + scale_col_word] = (
                        hi_sb0
                        | (hi_sb1 << Uint32(8))
                        | (hi_sb2 << Uint32(16))
                        | (hi_sb3 << Uint32(24))
                    )
            unit += total_warps
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_hist(
        self,
        topk_ids: cute.Tensor,
        row_counts: cute.Tensor,
        expert_tile_base: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        bid = Int32(bidx)
        route_ctas = Int32(gdimx)
        num_routes = Int32(topk_ids.shape[0])
        num_experts = Int32(expert_tile_base.shape[0]) - Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 512], 16]

        storage = smem.allocate(Storage)
        s_cnt = shared_ptr_to_u32(storage.words.data_ptr())

        e_init = tid
        while e_init < num_experts:
            st_shared_u32(s_cnt + (e_init << Int32(2)), Uint32(0))
            e_init += Int32(256)
        cute.arch.sync_threads()

        chunk = (num_routes + route_ctas - Int32(1)) // route_ctas
        r_begin = bid * chunk
        r_end = r_begin + chunk
        if r_end > num_routes:
            r_end = num_routes
        r_idx = r_begin + tid
        while r_idx < r_end:
            exp_v = topk_ids[r_idx].to(Int32)
            if exp_v >= Int32(0) and exp_v < num_experts:
                _ = _p8_atomic_add_shared_u32(s_cnt + (exp_v << Int32(2)), Uint32(1))
            r_idx += Int32(256)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_wait()

        e_out = tid
        while e_out < num_experts:
            c = ld_shared_u32(s_cnt + (e_out << Int32(2)))
            if c != Uint32(0):
                _ = _p8_atomic_add_global_u32(
                    get_ptr_as_int64(row_counts, Int64(e_out)), c
                )
            e_out += Int32(256)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def kernel_scan_scatter(
        self,
        topk_ids: cute.Tensor,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        token_map: cute.Tensor,
        task_valid_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        gate_tile_cnt: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        bid = Int32(bidx)
        route_ctas = Int32(gdimx)
        warp_idx = tid >> Int32(5)
        lane = tid & Int32(31)
        num_routes = Int32(topk_ids.shape[0])
        num_experts = Int32(expert_tile_base.shape[0]) - Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[cute.struct.MemRange[cutlass.Uint32, 2048], 16]

        storage = smem.allocate(Storage)
        s_rc = shared_ptr_to_u32(storage.words.data_ptr())
        s_tile_base = s_rc + Int32(2048)
        s_local_cnt = s_tile_base + Int32(2048)
        s_local_cur = s_local_cnt + Int32(2048)
        cute.arch.griddepcontrol_wait()

        e_init = tid
        while e_init < num_experts:
            st_shared_u32(
                s_rc + (e_init << Int32(2)), Uint32(row_counts[e_init].to(Int32))
            )
            st_shared_u32(s_local_cnt + (e_init << Int32(2)), Uint32(0))
            e_init += Int32(256)
        cute.arch.sync_threads()

        if warp_idx == Int32(0):
            run_acc = Int32(0)
            base = Int32(0)
            while base < num_experts:
                idx = base + lane
                tiles_e = Int32(0)
                if idx < num_experts:
                    cnt = Int32(ld_shared_u32(s_rc + (idx << Int32(2))))
                    tiles_e = (cnt + Int32(63)) >> Int32(6)
                excl, sum_w = _p8_warp_excl_scan_and_sum_i32(tiles_e)
                if idx < num_experts:
                    t_start = run_acc + excl
                    st_shared_u32(s_tile_base + (idx << Int32(2)), Uint32(t_start))
                    if bid == Int32(0):
                        expert_tile_base[idx] = t_start
                run_acc += sum_w
                base += Int32(32)
            if bid == Int32(0) and lane == Int32(0):
                expert_tile_base[num_experts] = run_acc
        cute.arch.sync_threads()

        if bid == Int32(0):
            e_idx = tid
            while e_idx < num_experts:
                cnt = Int32(ld_shared_u32(s_rc + (e_idx << Int32(2))))
                if cnt > Int32(0):
                    t_base = Int32(ld_shared_u32(s_tile_base + (e_idx << Int32(2))))
                    rem = cnt
                    t_off = Int32(0)
                    while rem > Int32(0):
                        vr = rem
                        if vr > Int32(64):
                            vr = Int32(64)
                        task_valid_rows[(t_base + t_off) * gate_tile_cnt] = vr
                        rem -= Int32(64)
                        t_off += Int32(1)
                e_idx += Int32(256)

        chunk = (num_routes + route_ctas - Int32(1)) // route_ctas
        r_begin = bid * chunk
        r_end = r_begin + chunk
        if r_end > num_routes:
            r_end = num_routes

        r_idx = r_begin + tid
        while r_idx < r_end:
            exp_v = topk_ids[r_idx].to(Int32)
            if exp_v >= Int32(0) and exp_v < num_experts:
                _ = _p8_atomic_add_shared_u32(
                    s_local_cnt + (exp_v << Int32(2)), Uint32(1)
                )
            r_idx += Int32(256)
        cute.arch.sync_threads()

        e_res = tid
        while e_res < num_experts:
            lc = ld_shared_u32(s_local_cnt + (e_res << Int32(2)))
            if lc != Uint32(0):
                g_off = _p8_atomic_add_global_u32(
                    get_ptr_as_int64(expert_write_rows, Int64(e_res)), lc
                )
                st_shared_u32(s_local_cur + (e_res << Int32(2)), g_off)
            e_res += Int32(256)
        cute.arch.sync_threads()

        r_out = r_begin + tid
        while r_out < r_end:
            exp_v = topk_ids[r_out].to(Int32)
            if exp_v >= Int32(0) and exp_v < num_experts:
                pos = Int32(
                    _p8_atomic_add_shared_u32(
                        s_local_cur + (exp_v << Int32(2)), Uint32(1)
                    )
                )
                t_base = Int32(ld_shared_u32(s_tile_base + (exp_v << Int32(2))))
                token_map[(t_base << Int32(6)) + pos] = r_out
            r_out += Int32(256)
        cute.arch.sync_threads()
        cute.arch.griddepcontrol_launch_dependents()


class P8DynamicKernelBackend(MoEDynamicKernelBackend):
    """The shared dynamic kernel with the P8 input boundary and phase owners.

    The P8 runtime builds this class; every flag it adds defaults off in the
    shared module, so the shared recipes keep the code they already ran.
    """

    # The P8 programs resolve routed ids in the raw form (the caller range-tests
    # them) and keep two input warps per shared-input token.
    p8_route_ids = True
    p8_producer_split = True

    def __init__(
        self, *args, trellis_rate_set: tuple[str, ...] | str = ("k4",), **kwargs
    ):
        from b12x.moe._shared.p8.rates import (
            max_tile_u32,
            normalize_rate_set,
            rate_set_bits,
        )

        self.trellis_rate_set = normalize_rate_set(trellis_rate_set)
        self.p8_per_expert_rates = len(self.trellis_rate_set) > 1
        if self.p8_per_expert_rates and "k5" in self.trellis_rate_set:
            raise ValueError(
                "P8 per-expert rates support only K2, p25, K3, and K4 "
                f"(rate codes 0..3); K5 requires a uniform-rate stream, got {self.trellis_rate_set!r}"
            )
        scalar_bits = rate_set_bits(self.trellis_rate_set)
        layout_bits = (
            (max_tile_u32(self.trellis_rate_set) + 7) // 8
            if scalar_bits is None
            else scalar_bits
        )
        if self.trellis_rate_set == ("p25",):
            from b12x.moe._shared.kernels.trellis_ring import TRELLIS_RATE_P25

            self.trellis_layout_rate = TRELLIS_RATE_P25
        else:
            self.trellis_layout_rate = layout_bits
        self.p8_decode_prologue_kernel = P8DecodePrologueRP2Kernel()
        self.p8_grouped_m16_prologue_kernel = P8GroupedM16PrologueKernel()
        self.p8_grouped_m64_prologue_kernel = P8GroupedM64PrologueKernel()
        self.p8_m16_phase1_kernel = None
        self.p8_m16_phase2_kernel = None
        super().__init__(*args, trellis_bits=layout_bits, **kwargs)

    _parent_call = MoEDynamicKernelBackend.__call__

    def _use_grouped_rp2_decode(self) -> bool:
        return bool(
            self.p8_small_m
            and self.p8_full_coupled
            and self.p8_per_expert_rates
            and getattr(self, "p8_input_rowpack", False)
            and self.mma_tiler_mn == (16, 128)
            and self.p8_fc1_tile_n == 128
            and self.deterministic_output
            and not getattr(
                self.materialized_phase1_kernel, "p8_a_swizzle_rotate", False
            )
            and not getattr(
                self.materialized_phase1_kernel, "diagnostic_raw_fc1", False
            )
        )

    def _use_grouped_m16_1plane(self) -> bool:
        return bool(
            self.p8_grouped_m32
            and not self.p8_small_m
            and self.p8_m16_phase1_kernel is not None
            and self.p8_m16_phase2_kernel is not None
            and supports_grouped_m16_1plane(
                full_coupled=bool(self.p8_full_coupled),
                deterministic_output=bool(self.deterministic_output),
                p8_down_remainder=bool(
                    getattr(self, "p8_down_remainder", False)
                    or getattr(
                        self.materialized_phase1_kernel, "p8_down_remainder", False
                    )
                    or getattr(
                        self.materialized_phase2_kernel, "p8_down_remainder", False
                    )
                ),
                per_expert_rates=bool(self.p8_per_expert_rates),
                intermediate=int(
                    getattr(self.materialized_phase1_kernel, "p8_intermediate", 0)
                ),
            )
            and not getattr(
                self.materialized_phase1_kernel, "diagnostic_raw_fc1", False
            )
        )

    def _use_grouped_m64_prefill(self) -> bool:
        return bool(
            self.p8_full_coupled
            and self.w4a8_m64_materialized
            and not self.p8_small_m
            and not self.p8_grouped_m32
            and self.deterministic_output
            and self.external_materialized_fc1
            and self.external_materialized_fc2
            and not self.nvfp4_split_materialized
            and not getattr(self, "p8_down_remainder", False)
            and not getattr(self.materialized_phase1_kernel, "p8_down_remainder", False)
            and not getattr(self.materialized_phase2_kernel, "p8_down_remainder", False)
            and not getattr(
                self.materialized_phase1_kernel, "diagnostic_raw_fc1", False
            )
        )

    def _supports_csf_inline(self) -> bool:
        """Whether every weight-scale consumer launched by this backend decodes inline CSF."""
        if (
            self._use_grouped_rp2_decode()
            or self._use_grouped_m16_1plane()
            or self._use_grouped_m64_prefill()
        ):
            return True
        if not (self.external_materialized_fc1 and self.external_materialized_fc2):
            return False
        if (
            self.p8_grouped_m32
            or getattr(self, "p8_down_remainder", False)
            or getattr(self.materialized_phase1_kernel, "p8_down_remainder", False)
            or getattr(self.materialized_phase2_kernel, "p8_down_remainder", False)
            or self.p8_fc1_tile_n != 128
            or self.mma_tiler_mn == (32, 128)
        ):
            return False
        return bool(
            self.p8_small_m
            and self.p8_scale_sandwich
            and self.mma_tiler_mn == (16, 128)
        )

    @cute.jit
    def __call__(
        self,
        a_input: cute.Tensor,
        topk_ids: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_a: cute.Tensor,
        sfa_ptr: cute.Pointer,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        intermediate_u32: cute.Tensor,
        barrier_count: cute.Tensor,
        barrier_epoch: cute.Tensor,
        pair_head: cute.Tensor,
        producers_done_count: cute.Tensor,
        all_work_published: cute.Tensor,
        task_head: cute.Tensor,
        task_tail: cute.Tensor,
        task_ready: cute.Tensor,
        task_expert: cute.Tensor,
        task_m_tile: cute.Tensor,
        task_slice_begin: cute.Tensor,
        task_slice_count: cute.Tensor,
        task_valid_rows: cute.Tensor,
        tile_write_count: cute.Tensor,
        b_w13: cute.Tensor,
        sfb_w13_ptr: cute.Pointer,
        b_down: cute.Tensor,
        sfb_down_ptr: cute.Pointer,
        row_counts: cute.Tensor,
        expert_write_rows: cute.Tensor,
        expert_tile_base: cute.Tensor,
        input_global_scale: cute.Tensor,
        alpha: cute.Tensor,
        down_alpha: cute.Tensor,
        global_scale: cute.Tensor,
        scatter_output: cute.Tensor,
        token_map: cute.Tensor,
        token_weights: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
        *,
        b_w13_gate: cute.Tensor | None = None,
        sfb_w13_gate_ptr: cute.Pointer | None = None,
        sfb_w13_mx: cute.Tensor | None = None,
        sfb_down_mx: cute.Tensor | None = None,
        w13_residual: cute.Tensor | None = None,
        down_residual: cute.Tensor | None = None,
        w13_rp: cute.Tensor | None = None,
        w13_sfb_rp: cute.Tensor | None = None,
        down_rp: cute.Tensor | None = None,
        down_sfb_rp: cute.Tensor | None = None,
        reserve_sms: cutlass.Int32 | None = None,
        skip_zero_scatter: cutlass.Int32 | None = None,
        a_row_stride_bytes: cutlass.Int32 | None = None,
        sfa_row_stride_bytes: cutlass.Int32 | None = None,
        trellis_lut: cute.Tensor | None = None,
        trellis_rotations: cute.Tensor | None = None,
        expert_rate: cute.Tensor | None = None,
        w13_expert_base: cute.Tensor | None = None,
        w2_expert_base: cute.Tensor | None = None,
    ):
        effective_mac = max_active_clusters
        if cutlass.const_expr(reserve_sms is not None):
            if reserve_sms > Int32(0):
                if effective_mac > reserve_sms:
                    effective_mac = effective_mac - reserve_sms
                else:
                    effective_mac = Int32(1)
        skip_input_prep = (
            (skip_zero_scatter & Int32(4))
            if cutlass.const_expr(skip_zero_scatter is not None)
            else Int32(0)
        )
        if cutlass.const_expr(self._use_grouped_rp2_decode()):
            assert trellis_rotations is not None
            assert expert_rate is not None
            assert (
                w13_rp is not None
                and w13_sfb_rp is not None
                and down_rp is not None
                and down_sfb_rp is not None
            )
            if cutlass.const_expr(trellis_lut is None):
                trellis_lut = row_counts
            self.p8_decode_prologue_kernel.rp2_stride = int(
                getattr(self, "p8_input_rowpack_stride", 192)
            )
            self.materialized_phase1_kernel.p8_grouped_rp2 = True
            self.materialized_phase1_kernel.p8_use_pdl = True
            self.materialized_phase2_kernel.p8_grouped_rp2 = True
            self.materialized_phase2_kernel.p8_use_pdl = True
            n_int = Int32(b_w13.shape[0]) // Int32(2)
            gate_tile_cnt = (n_int + Int32(self.tile_shape_mnk[1]) - Int32(1)) // Int32(
                self.tile_shape_mnk[1]
            )
            grouped_experts = cute.make_tensor(
                task_expert.iterator,
                cute.make_layout((Int32(topk_ids.shape[0]),), stride=(1,)),
            )
            self.p8_decode_prologue_kernel(
                a_input,
                topk_ids,
                packed_a_storage,
                scale_storage,
                trellis_rotations,
                expert_rate,
                token_map,
                grouped_experts,
                task_valid_rows,
                expert_tile_base,
                task_head,
                task_tail,
                gate_tile_cnt,
                stream,
                skip_input_prep=skip_input_prep,
            )
            self.materialized_phase1_kernel(
                packed_a_storage,
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                grouped_experts,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                w13_expert_base,
                trellis_rotations,
                Int32(a_input.shape[1]) // Int32(128),
                gate_tile_cnt,
                Int32(b_w13.shape[0]) // Int32(256),
                effective_mac,
                stream,
                work_counter=task_head,
            )
            self.materialized_phase2_kernel(
                intermediate_u32,
                down_rp,
                down_sfb_rp,
                scatter_output,
                token_map,
                token_weights,
                grouped_experts,
                task_valid_rows,
                expert_tile_base,
                down_alpha,
                global_scale,
                trellis_lut,
                expert_rate,
                w2_expert_base,
                trellis_rotations,
                gate_tile_cnt,
                Int32(b_down.shape[0]) // Int32(256),
                effective_mac,
                stream,
                work_counter=task_tail,
            )
        elif cutlass.const_expr(self._use_grouped_m16_1plane()):
            assert trellis_rotations is not None
            assert expert_rate is not None
            assert (
                w13_rp is not None
                and w13_sfb_rp is not None
                and down_rp is not None
                and down_sfb_rp is not None
            )
            if cutlass.const_expr(trellis_lut is None):
                trellis_lut = row_counts
            self.p8_m16_phase1_kernel.p8_use_pdl = True
            self.p8_m16_phase1_kernel.p8_intermediate = int(
                self.materialized_phase1_kernel.p8_intermediate
            )
            self.p8_m16_phase1_kernel.p8_hidden = int(
                getattr(self.materialized_phase1_kernel, "p8_hidden", 4096)
            )
            self.p8_m16_phase1_kernel.p8_experts = int(
                self.materialized_phase1_kernel.p8_experts
            )
            self.p8_m16_phase1_kernel.trellis_alphabet = str(
                getattr(self.materialized_phase1_kernel, "trellis_alphabet", "e4m3")
            )
            self.p8_m16_phase2_kernel.p8_use_pdl = True
            self.p8_m16_phase2_kernel.p8_intermediate = int(
                self.materialized_phase2_kernel.p8_intermediate
            )
            self.p8_m16_phase2_kernel.p8_hidden = int(
                getattr(self.materialized_phase2_kernel, "p8_hidden", 4096)
            )
            self.p8_m16_phase2_kernel.p8_experts = int(
                self.materialized_phase2_kernel.p8_experts
            )
            self.p8_m16_phase2_kernel.trellis_alphabet = str(
                getattr(self.materialized_phase2_kernel, "trellis_alphabet", "e4m3")
            )
            self.p8_m16_phase2_kernel.fp16_route_output = bool(
                getattr(self.materialized_phase2_kernel, "fp16_route_output", False)
            )
            n_int = Int32(b_w13.shape[0]) // Int32(2)
            gate_tile_cnt = (n_int + Int32(self.tile_shape_mnk[1]) - Int32(1)) // Int32(
                self.tile_shape_mnk[1]
            )
            self.p8_grouped_m16_prologue_kernel(
                a_input,
                topk_ids,
                packed_a_storage,
                scale_storage,
                trellis_rotations,
                expert_rate,
                token_map,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                task_head,
                task_tail,
                stream,
                skip_input_prep=skip_input_prep,
            )
            self.p8_m16_phase1_kernel(
                packed_a_storage,
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                w13_expert_base,
                trellis_rotations,
                Int32(a_input.shape[1]) // Int32(128),
                gate_tile_cnt,
                Int32(b_w13.shape[0]) // Int32(256),
                effective_mac,
                stream,
                work_counter=task_head,
            )
            self.p8_m16_phase2_kernel(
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
                w2_expert_base,
                trellis_rotations,
                gate_tile_cnt,
                Int32(b_down.shape[0]) // Int32(256),
                effective_mac,
                stream,
                work_counter=task_tail,
            )
        elif cutlass.const_expr(self._use_grouped_m64_prefill()):
            assert trellis_rotations is not None
            assert (
                w13_rp is not None
                and w13_sfb_rp is not None
                and down_rp is not None
                and down_sfb_rp is not None
            )
            if cutlass.const_expr(trellis_lut is None):
                trellis_lut = row_counts
            self.materialized_phase1_kernel.p8_use_pdl = True
            self.materialized_phase2_kernel.p8_use_pdl = True
            n_int = Int32(b_w13.shape[0]) // Int32(2)
            gate_tile_cnt = (n_int + Int32(self.tile_shape_mnk[1]) - Int32(1)) // Int32(
                self.tile_shape_mnk[1]
            )
            self.p8_grouped_m64_prologue_kernel(
                a_input,
                topk_ids,
                packed_a_storage,
                scale_storage,
                trellis_rotations,
                row_counts,
                expert_write_rows,
                token_map,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                gate_tile_cnt,
                stream,
                skip_input_prep=skip_input_prep,
                max_active_clusters=effective_mac,
            )
            self.materialized_phase1_kernel(
                packed_a_storage,
                scale_storage,
                w13_rp,
                w13_sfb_rp,
                intermediate_u32,
                token_map,
                token_weights,
                task_expert,
                task_valid_rows,
                expert_tile_base,
                alpha,
                input_global_scale,
                trellis_lut,
                expert_rate,
                w13_expert_base,
                trellis_rotations,
                Int32(a_input.shape[1]) // Int32(128),
                gate_tile_cnt,
                Int32(b_w13.shape[0]) // Int32(256),
                effective_mac,
                stream,
            )
            self.materialized_phase2_kernel(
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
                w2_expert_base,
                trellis_rotations,
                gate_tile_cnt,
                Int32(b_down.shape[0]) // Int32(256),
                effective_mac,
                stream,
            )
        else:
            if cutlass.const_expr(
                (
                    getattr(self.materialized_phase1_kernel, "csf_inline", False)
                    or getattr(self.materialized_phase2_kernel, "csf_inline", False)
                )
                and not self._supports_csf_inline()
            ):
                raise ValueError(
                    "inline CSF weight scales are unsupported on the fallback dynamic P8 arm"
                )
            self._parent_call(
                a_input,
                topk_ids,
                topk_weights,
                packed_a,
                sfa_ptr,
                packed_a_storage,
                scale_storage,
                intermediate_u32,
                barrier_count,
                barrier_epoch,
                pair_head,
                producers_done_count,
                all_work_published,
                task_head,
                task_tail,
                task_ready,
                task_expert,
                task_m_tile,
                task_slice_begin,
                task_slice_count,
                task_valid_rows,
                tile_write_count,
                b_w13,
                sfb_w13_ptr,
                b_down,
                sfb_down_ptr,
                row_counts,
                expert_write_rows,
                expert_tile_base,
                input_global_scale,
                alpha,
                down_alpha,
                global_scale,
                scatter_output,
                token_map,
                token_weights,
                max_active_clusters,
                stream,
                b_w13_gate=b_w13_gate,
                sfb_w13_gate_ptr=sfb_w13_gate_ptr,
                sfb_w13_mx=sfb_w13_mx,
                sfb_down_mx=sfb_down_mx,
                w13_residual=w13_residual,
                down_residual=down_residual,
                w13_rp=w13_rp,
                w13_sfb_rp=w13_sfb_rp,
                down_rp=down_rp,
                down_sfb_rp=down_sfb_rp,
                reserve_sms=reserve_sms,
                skip_zero_scatter=skip_zero_scatter,
                a_row_stride_bytes=a_row_stride_bytes,
                sfa_row_stride_bytes=sfa_row_stride_bytes,
                trellis_lut=trellis_lut,
                trellis_rotations=trellis_rotations,
                expert_rate=expert_rate,
                w13_expert_base=w13_expert_base,
                w2_expert_base=w2_expert_base,
            )

    @cute.jit
    def _store_p8_m1_full_coupled_input(
        self,
        a_input: cute.Tensor,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        trellis_rotations: cute.Tensor,
        trellis_lut: cute.Tensor,
        m1_lane_id: Int32,
        flat_tid: Int32,
        flat_stride: Int32,
        num_tokens: Int32,
        mx_blocks_per_row: Int32,
    ):
        """Materialize the exact H512*suh->H128 input for the M1 owners."""

        # Full Luke/QSRT input boundary. One warp owns all four
        # H128 quarters of a complete H512 block, so the outer
        # normalized H4 coupling happens in registers with no
        # cross-CTA dependency. The order is exactly:
        # BF16 -> FP16 -> H512 -> signed suh -> H128 (FP32),
        # followed by K32 amax/E4M3/UE8M0 packing.
        m1_warp = flat_tid >> Int32(5)
        m1_warp_stride = flat_stride >> Int32(5)
        m1_h512 = m1_warp
        while m1_h512 < num_tokens * (mx_blocks_per_row // Int32(16)):
            # One H512 unit per input row. Preserve the M1 order
            # while permitting multiple direct-route tokens.
            p8_input_row = m1_h512 // (mx_blocks_per_row // Int32(16))
            p8_local_h512 = m1_h512 % (mx_blocks_per_row // Int32(16))
            quarters = tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32) for _quarter in range(4)
            )
            for quarter in cutlass.range_constexpr(4):
                m1_col = (
                    p8_local_h512 * Int32(512)
                    + Int32(quarter * 128)
                    + m1_lane_id * Int32(4)
                )
                quarters[quarter][0] = cutlass.Float16(
                    a_input[p8_input_row, m1_col].to(cutlass.Float32)
                ).to(cutlass.Float32)
                quarters[quarter][1] = cutlass.Float16(
                    a_input[p8_input_row, m1_col + Int32(1)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                quarters[quarter][2] = cutlass.Float16(
                    a_input[p8_input_row, m1_col + Int32(2)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                quarters[quarter][3] = cutlass.Float16(
                    a_input[p8_input_row, m1_col + Int32(3)].to(cutlass.Float32)
                ).to(cutlass.Float32)
                q0, q1, q2, q3 = _p8_had128_quad_unnormalized(
                    quarters[quarter][0],
                    quarters[quarter][1],
                    quarters[quarter][2],
                    quarters[quarter][3],
                    m1_lane_id,
                )
                quarters[quarter][0] = q0
                quarters[quarter][1] = q1
                quarters[quarter][2] = q2
                quarters[quarter][3] = q3
            for component in cutlass.range_constexpr(4):
                x0 = quarters[0][component]
                x1 = quarters[1][component]
                x2 = quarters[2][component]
                x3 = quarters[3][component]
                y0, y1, y2, y3 = _p8_h512_mix_reference_order(x0, x1, x2, x3)
                quarters[0][component] = y0
                quarters[1][component] = y1
                quarters[2][component] = y2
                quarters[3][component] = y3
            for quarter in cutlass.range_constexpr(4):
                output_col = (
                    p8_local_h512 * Int32(512)
                    + Int32(quarter * 128)
                    + m1_lane_id * Int32(4)
                )
                h0 = _p8_mul_rn_f32(
                    quarters[quarter][0],
                    trellis_rotations[output_col].to(cutlass.Float32),
                )
                h1 = _p8_mul_rn_f32(
                    quarters[quarter][1],
                    trellis_rotations[output_col + Int32(1)].to(cutlass.Float32),
                )
                h2 = _p8_mul_rn_f32(
                    quarters[quarter][2],
                    trellis_rotations[output_col + Int32(2)].to(cutlass.Float32),
                )
                h3 = _p8_mul_rn_f32(
                    quarters[quarter][3],
                    trellis_rotations[output_col + Int32(3)].to(cutlass.Float32),
                )
                h0, h1, h2, h3 = _p8_had128_quad_reference_order(
                    h0, h1, h2, h3, m1_lane_id
                )
                m1_group = m1_lane_id >> Int32(3)
                m1_values = cute.make_rmem_tensor((32,), cutlass.Float32)
                m1_block_max = cutlass.Float32(0.0)
                for m1_elem in cutlass.range_constexpr(32):
                    m1_component = m1_elem & Int32(3)
                    m1_own = h0
                    if m1_component == Int32(1):
                        m1_own = h1
                    elif m1_component == Int32(2):
                        m1_own = h2
                    elif m1_component == Int32(3):
                        m1_own = h3
                    m1_source_lane = m1_group * Int32(8) + m1_elem // Int32(4)
                    m1_value = cute.arch.shuffle_sync(m1_own, m1_source_lane)
                    m1_values[m1_elem] = m1_value
                    m1_block_max = fmax_f32(m1_block_max, fabs_f32(m1_value))
                m1_payload, m1_scale_byte = quantize_block_fp8_mx(
                    _w4a8_trellis_permute_k32(m1_values), m1_block_max
                )
                if (m1_lane_id & Int32(7)) == Int32(0):
                    m1_blk_idx = m1_h512 * Int32(16) + Int32(quarter * 4) + m1_group
                    m1_block_start = m1_blk_idx * Int32(32)
                    for pair in cutlass.range_constexpr(4):
                        packed64 = (
                            Uint64(m1_payload[pair * 2 + 1]) << Uint64(32)
                        ) | Uint64(m1_payload[pair * 2])
                        st_global_u64(
                            get_ptr_as_int64(
                                packed_a_storage,
                                m1_block_start + Int32(pair * 8),
                            ),
                            packed64,
                        )
                    scale_storage[m1_blk_idx] = Uint8(m1_scale_byte & Uint32(0xFF))
                    if cutlass.const_expr(getattr(self, "p8_input_rowpack", False)):
                        # D-x2-RP2: x_lo = v - dq(x_hi) into token row + 16 (payload + UE8M0) for FC1 MMA rows q+8.
                        rp2_vals = _w4a8_trellis_permute_k32(m1_values)
                        rp2_scale, _ = pow2_ceil_ue8m0(
                            m1_block_max * cutlass.Float32(1.0 / 448.0)
                        )
                        rp2_lo = cute.make_rmem_tensor((32,), cutlass.Float32)
                        rp2_max = cutlass.Float32(0.0)
                        for rp2_w in cutlass.range_constexpr(8):
                            rp2_h0, rp2_h1, rp2_h2, rp2_h3 = cvt_e4m3x4_to_f32x4(
                                m1_payload[rp2_w]
                            )
                            rp2_lo[rp2_w * 4 + 0] = (
                                rp2_vals[rp2_w * 4 + 0] - rp2_h0 * rp2_scale
                            )
                            rp2_lo[rp2_w * 4 + 1] = (
                                rp2_vals[rp2_w * 4 + 1] - rp2_h1 * rp2_scale
                            )
                            rp2_lo[rp2_w * 4 + 2] = (
                                rp2_vals[rp2_w * 4 + 2] - rp2_h2 * rp2_scale
                            )
                            rp2_lo[rp2_w * 4 + 3] = (
                                rp2_vals[rp2_w * 4 + 3] - rp2_h3 * rp2_scale
                            )
                        for rp2_e in cutlass.range_constexpr(32):
                            rp2_max = fmax_f32(rp2_max, fabs_f32(rp2_lo[rp2_e]))
                        rp2_payload, rp2_byte = quantize_block_fp8_mx(rp2_lo, rp2_max)
                        rp2_blk = (
                            m1_blk_idx
                            + Int32(getattr(self, "p8_input_rowpack_stride", 16))
                            * mx_blocks_per_row
                        )
                        for rp2_pair in cutlass.range_constexpr(4):
                            rp2_packed = (
                                Uint64(rp2_payload[rp2_pair * 2 + 1]) << Uint64(32)
                            ) | Uint64(rp2_payload[rp2_pair * 2])
                            st_global_u64(
                                get_ptr_as_int64(
                                    packed_a_storage,
                                    rp2_blk * Int32(32) + Int32(rp2_pair * 8),
                                ),
                                rp2_packed,
                            )
                        scale_storage[rp2_blk] = Uint8(rp2_byte & Uint32(0xFF))
            m1_h512 += m1_warp_stride

    @cute.jit
    def _store_p8_m1_scaled_input(
        self,
        a_input: cute.Tensor,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        trellis_rotations: cute.Tensor,
        m1_lane_id: Int32,
        flat_tid: Int32,
        flat_stride: Int32,
        mx_blocks_per_row: Int32,
    ):
        """Materialize the M1 scale-sandwich input (suh before H128)."""

        # One warp owns one complete H128 input block.  Each lane
        # loads four adjacent BF16 channels, applies signed suh in
        # FP32, rounds to FP16, then participates in normalized
        # H128.  K32 amax is therefore computed only from the final
        # transformed values, never from the pre-suh input.
        m1_warp = flat_tid >> Int32(5)
        m1_warp_stride = flat_stride >> Int32(5)
        m1_h128 = m1_warp
        while m1_h128 < mx_blocks_per_row // Int32(4):
            m1_col = m1_h128 * Int32(128) + m1_lane_id * Int32(4)
            h0 = _p8_scale_input_before_h128(
                a_input[m1_col].to(cutlass.Float32),
                trellis_rotations,
                m1_col,
            )
            h1 = _p8_scale_input_before_h128(
                a_input[m1_col + Int32(1)].to(cutlass.Float32),
                trellis_rotations,
                m1_col + Int32(1),
            )
            h2 = _p8_scale_input_before_h128(
                a_input[m1_col + Int32(2)].to(cutlass.Float32),
                trellis_rotations,
                m1_col + Int32(2),
            )
            h3 = _p8_scale_input_before_h128(
                a_input[m1_col + Int32(3)].to(cutlass.Float32),
                trellis_rotations,
                m1_col + Int32(3),
            )
            h0, h1, h2, h3 = _w4a8_had128_quad(h0, h1, h2, h3, m1_lane_id)
            m1_group = m1_lane_id >> Int32(3)
            m1_values = cute.make_rmem_tensor((32,), cutlass.Float32)
            m1_block_max = cutlass.Float32(0.0)
            for m1_elem in cutlass.range_constexpr(32):
                m1_component = m1_elem & Int32(3)
                m1_own = h0
                if m1_component == Int32(1):
                    m1_own = h1
                elif m1_component == Int32(2):
                    m1_own = h2
                elif m1_component == Int32(3):
                    m1_own = h3
                m1_source_lane = m1_group * Int32(8) + m1_elem // Int32(4)
                m1_value = cute.arch.shuffle_sync(m1_own, m1_source_lane)
                m1_values[m1_elem] = m1_value
                m1_block_max = fmax_f32(m1_block_max, fabs_f32(m1_value))
            m1_payload, m1_mx_scale_byte = quantize_block_fp8_mx(
                _w4a8_trellis_permute_k32(m1_values),
                m1_block_max,
            )
            if (m1_lane_id & Int32(7)) == Int32(0):
                m1_blk_idx = m1_h128 * Int32(4) + m1_group
                m1_block_start = m1_blk_idx * Int32(32)
                for m1_payload_pair in cutlass.range_constexpr(4):
                    m1_packed64 = (
                        Uint64(m1_payload[m1_payload_pair * 2 + 1]) << Uint64(32)
                    ) | Uint64(m1_payload[m1_payload_pair * 2])
                    st_global_u64(
                        get_ptr_as_int64(
                            packed_a_storage,
                            m1_block_start + Int32(m1_payload_pair * 8),
                        ),
                        m1_packed64,
                    )
                scale_storage[m1_blk_idx] = Uint8(m1_mx_scale_byte & Uint32(0xFF))
            m1_h128 += m1_warp_stride

    @cute.jit
    def _store_p8_full_coupled_input_row(
        self,
        a_input: cute.Tensor,
        packed_a_storage: cute.Tensor,
        scale_storage: cute.Tensor,
        scale_component: cute.Tensor,
        token_idx: Int32,
        warp_partition: Int32,
        lane: Int32,
        mx_blocks_per_row: Int32,
    ):
        """Materialize one token's exact H512*suh->H128 P8 input.

        Each of the two producer warps owns alternating H512 units.  A unit is
        complete in one warp, so neither normalized H128 nor the outer H4
        crosses a CTA/warp boundary.  FP32 is retained from H512 through signed
        suh and H128 until the E4M3/UE8M0/32 quantizer.
        """

        # A scalar CuTe coordinate on rank-2 input is colexicographic, not
        # a row-major storage offset. Use explicit row-major element offsets.
        hidden_cols = Int32(a_input.shape[1])
        row_elem_base = Int64(token_idx) * Int64(hidden_cols)
        sf_row_base = Int64(token_idx) * Int64(mx_blocks_per_row)
        block_in_q = lane >> Int32(3)
        word = lane & Int32(7)
        src_lo = (
            (block_in_q << Int32(3))
            | (word & Int32(4))
            | ((word & Int32(1)) ^ ((word >> Int32(2)) & Int32(1)))
        )
        src_hi = src_lo | Int32(2)
        h512 = warp_partition
        while h512 < mx_blocks_per_row // Int32(16):
            quarters = tuple(
                cute.make_rmem_tensor((4,), cutlass.Float32) for _quarter in range(4)
            )
            for quarter in cutlass.range_constexpr(4):
                col = h512 * Int32(512) + Int32(quarter * 128) + lane * Int32(4)
                if cutlass.const_expr(a_input.element_type == cutlass.BFloat16):
                    x0, x1, x2, x3 = _p8_ld_global_nc_bf16x4_to_f16_f32x4(
                        get_ptr_as_int64(a_input, row_elem_base + Int64(col))
                    )
                elif cutlass.const_expr(a_input.element_type == cutlass.Float16):
                    x0, x1, x2, x3 = _p8_ld_global_nc_f16x4_to_f32x4(
                        get_ptr_as_int64(a_input, row_elem_base + Int64(col))
                    )
                else:
                    x0 = cutlass.Float16(
                        a_input[token_idx, col].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    x1 = cutlass.Float16(
                        a_input[token_idx, col + Int32(1)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    x2 = cutlass.Float16(
                        a_input[token_idx, col + Int32(2)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                    x3 = cutlass.Float16(
                        a_input[token_idx, col + Int32(3)].to(cutlass.Float32)
                    ).to(cutlass.Float32)
                q0, q1, q2, q3 = _p8_had128_quad_unnormalized(x0, x1, x2, x3, lane)
                quarters[quarter][0] = q0
                quarters[quarter][1] = q1
                quarters[quarter][2] = q2
                quarters[quarter][3] = q3
            for component in cutlass.range_constexpr(4):
                x0 = quarters[0][component]
                x1 = quarters[1][component]
                x2 = quarters[2][component]
                x3 = quarters[3][component]
                y0, y1, y2, y3 = _p8_h512_mix_reference_order(x0, x1, x2, x3)
                quarters[0][component] = y0
                quarters[1][component] = y1
                quarters[2][component] = y2
                quarters[3][component] = y3
            for quarter in cutlass.range_constexpr(4):
                output_col = h512 * Int32(512) + Int32(quarter * 128) + lane * Int32(4)
                if cutlass.const_expr(scale_component.element_type == cutlass.Float16):
                    su0, su1, su2, su3 = _p8_ld_global_nc_f16x4_to_f32x4(
                        get_ptr_as_int64(scale_component, Int64(output_col))
                    )
                else:
                    su0 = scale_component[output_col].to(cutlass.Float32)
                    su1 = scale_component[output_col + Int32(1)].to(cutlass.Float32)
                    su2 = scale_component[output_col + Int32(2)].to(cutlass.Float32)
                    su3 = scale_component[output_col + Int32(3)].to(cutlass.Float32)
                h0 = _p8_mul_rn_f32(quarters[quarter][0], su0)
                h1 = _p8_mul_rn_f32(quarters[quarter][1], su1)
                h2 = _p8_mul_rn_f32(quarters[quarter][2], su2)
                h3 = _p8_mul_rn_f32(quarters[quarter][3], su3)
                h0, h1, h2, h3 = _p8_had128_quad_reference_order(h0, h1, h2, h3, lane)

                # Warp-parallel exact P8 K32 permute + MXFP8 quantization (1 coalesced 128B store/warp)
                u0 = cute.arch.shuffle_sync(h0, src_lo)
                u1 = cute.arch.shuffle_sync(h1, src_lo)
                u2 = cute.arch.shuffle_sync(h2, src_lo)
                u3 = cute.arch.shuffle_sync(h3, src_lo)
                v0 = cute.arch.shuffle_sync(h0, src_hi)
                v1 = cute.arch.shuffle_sync(h1, src_hi)
                v2 = cute.arch.shuffle_sync(h2, src_hi)
                v3 = cute.arch.shuffle_sync(h3, src_hi)
                p0, p1, p2, p3 = u0, u1, v0, v1
                if (word & Int32(2)) != Int32(0):
                    p0, p1, p2, p3 = u2, u3, v2, v3
                block_max = fmax_f32(
                    fmax_f32(fabs_f32(p0), fabs_f32(p1)),
                    fmax_f32(fabs_f32(p2), fabs_f32(p3)),
                )
                for offset in cutlass.range_constexpr(3):
                    other = cute.arch.shuffle_sync_bfly(block_max, offset=1 << offset)
                    block_max = fmax_f32(block_max, other)
                _, scale_byte = pow2_ceil_ue8m0(
                    block_max * cutlass.Float32(1.0 / 448.0)
                )
                inv_scale = ue8m0_to_output_scale(scale_byte)
                payload_u32 = cvt_f32x4_to_e4m3x4(
                    p0 * inv_scale,
                    p1 * inv_scale,
                    p2 * inv_scale,
                    p3 * inv_scale,
                )
                q_block_base = h512 * Int32(16) + Int32(quarter * 4)
                st_global_u32(
                    get_ptr_as_int64(
                        packed_a_storage,
                        row_elem_base
                        + Int64(
                            (q_block_base + block_in_q) * Int32(32) + (word << Int32(2))
                        ),
                    ),
                    payload_u32,
                )
                sb0 = cute.arch.shuffle_sync(scale_byte, Int32(0)) & Uint32(0xFF)
                sb1 = cute.arch.shuffle_sync(scale_byte, Int32(8)) & Uint32(0xFF)
                sb2 = cute.arch.shuffle_sync(scale_byte, Int32(16)) & Uint32(0xFF)
                sb3 = cute.arch.shuffle_sync(scale_byte, Int32(24)) & Uint32(0xFF)
                if lane == Int32(0):
                    st_global_u32(
                        get_ptr_as_int64(
                            scale_storage, sf_row_base + Int64(q_block_base)
                        ),
                        sb0
                        | (sb1 << Uint32(8))
                        | (sb2 << Uint32(16))
                        | (sb3 << Uint32(24)),
                    )
            h512 += Int32(self.input_warps_per_token)

    def _owner_phase_kernels(
        self,
        materialized_source_tile_m,
        trellis_bits,
        deterministic_output,
        phase1_split,
        phase2_split,
    ):
        """Install the P8 phase-1/phase-2 owners.

        The base kernel body is the shared one, so every recipe that is not a
        P8 arm keeps the phase kernels ``__init__`` already built. The base
        kernels constructed here are replaced by a P8 owner whenever one of the
        P8 paths is active, and a discarded instance is never launched.
        """

        self.materialized_phase1_kernel = P8W4A8MaterializedPhase1Kernel(
            fast_math=self.fast_math,
            source_tile_m=materialized_source_tile_m,
            deterministic_output=bool(deterministic_output),
            num_topk=self.num_topk,
            trellis_bits=(
                self.trellis_layout_rate if self.w4a8_trellis and phase1_split else None
            ),
            trellis_intermediate_hadamard=(
                self.trellis_intermediate_hadamard and phase1_split
            ),
            trellis_direct_lut=(self.trellis_direct_lut and phase1_split),
            # This helper is gated-only and is never launched unless the split
            # materialized path is active.  Use a valid inert specialization for
            # non-split activations (notably ReLU2) instead of rejecting them
            # during otherwise valid monolithic-kernel construction.
            activation=self.activation if phase1_split else "silu",
            swiglu_limit=self.swiglu_limit if self.has_swiglu_limit else None,
            trellis_codebook=(self.trellis_codebook if phase1_split else "lut_e4m3"),
            trellis_scaled=self.trellis_scaled and phase1_split,
            trellis_identity_boundary=(self.trellis_identity_boundary and phase1_split),
        )
        self.materialized_phase2_kernel = P8W4A8MaterializedPhase2Kernel(
            source_tile_m=materialized_source_tile_m,
            deterministic_output=bool(deterministic_output),
            trellis_bits=(
                self.trellis_layout_rate if self.w4a8_trellis and phase2_split else None
            ),
            trellis_direct_lut=(self.trellis_direct_lut and phase2_split),
            trellis_codebook=(self.trellis_codebook if phase2_split else "lut_e4m3"),
            trellis_scaled=self.trellis_scaled and phase2_split,
            trellis_identity_boundary=(self.trellis_identity_boundary and phase2_split),
        )
        if self.p8_small_m:
            from b12x.moe._shared.p8.kernels.fc2_k5_funnel import P8SmallMPhase2Kernel

            if self.mma_tiler_mn == (32, 128):
                from b12x.moe._shared.p8.kernels.direct_m32_fc2 import (
                    P8DirectM32FC2Kernel as P8SmallMPhase2Kernel,
                )
            self.materialized_phase2_kernel = P8SmallMPhase2Kernel(
                trellis_bits=self.trellis_layout_rate,
                per_expert_rates=self.p8_per_expert_rates,
            )
            if self.p8_scale_sandwich:
                self.materialized_phase2_kernel = P8SmallMPhase2Kernel(
                    scale_sandwich=True,
                    full_coupled=self.p8_full_coupled,
                    trellis_bits=self.trellis_layout_rate,
                    per_expert_rates=self.p8_per_expert_rates,
                )
        if self.p8_grouped_m32:
            from b12x.moe._shared.p8.kernels.policy_m32_fc1 import (
                P8CoupledPrefillFC1Kernel as P8GroupedM16FC1Kernel,
                P8GroupedM16CoupledFC1Kernel,
            )
            from b12x.moe._shared.p8.kernels.policy_m32_fc2 import (
                P8CoupledPrefillFC2Kernel as P8GroupedM16FC2Kernel,
                P8GroupedM16CoupledFC2Kernel,
            )

            self.materialized_phase1_kernel = P8GroupedM16FC1Kernel(
                trellis_bits=self.trellis_layout_rate,
                per_expert_rates=self.p8_per_expert_rates,
            )
            self.materialized_phase2_kernel = P8GroupedM16FC2Kernel(
                trellis_bits=self.trellis_layout_rate,
                per_expert_rates=self.p8_per_expert_rates,
            )
            if self.p8_per_expert_rates and self.p8_full_coupled:
                self.p8_m16_phase1_kernel = P8GroupedM16CoupledFC1Kernel(
                    full_coupled=True,
                    trellis_bits=self.trellis_layout_rate,
                    per_expert_rates=True,
                )
                self.p8_m16_phase2_kernel = P8GroupedM16CoupledFC2Kernel(
                    scale_sandwich=True,
                    full_coupled=True,
                    trellis_bits=self.trellis_layout_rate,
                    per_expert_rates=True,
                )
        elif self.p8_full_coupled and self.w4a8_m64_materialized:
            from b12x.moe._shared.p8.kernels.route_hoist_prefill import (
                P8CoupledPrefillFC1Kernel,
            )
            from b12x.moe._shared.p8.kernels.grouped_fc2_grid376 import (
                P8CoupledPrefillFC2Kernel,
            )

            self.materialized_phase1_kernel = P8CoupledPrefillFC1Kernel(
                trellis_bits=self.trellis_layout_rate,
                per_expert_rates=self.p8_per_expert_rates,
            )
            self.materialized_phase2_kernel = P8CoupledPrefillFC2Kernel(
                trellis_bits=self.trellis_layout_rate,
                per_expert_rates=self.p8_per_expert_rates,
            )
        elif self.p8_scale_sandwich:
            from b12x.moe._shared.p8.kernels.route_hoist_k5 import P8H128FC1Kernel

            if self.mma_tiler_mn == (32, 128):
                from b12x.moe._shared.p8.kernels.route_hoist_direct32 import (
                    P8DirectM32FC1Kernel as P8H128FC1Kernel,
                )
            self.materialized_phase1_kernel = P8H128FC1Kernel(
                full_coupled=self.p8_full_coupled,
                trellis_bits=self.trellis_layout_rate,
                per_expert_rates=self.p8_per_expert_rates,
            )
        elif self.p8_fc1_tile_n != 128:
            from b12x.moe._shared.p8.kernels.p8_narrow_fc1 import P8NarrowFC1Kernel

            if (
                self.p8_per_expert_rates
                or type(self.trellis_layout_rate) is not int
                or self.trellis_layout_rate not in (3, 4, 5)
            ):
                raise ValueError(
                    "P8 narrow FC1 supports uniform K3, K4, or K5 streams only"
                )
            self.materialized_phase1_kernel = P8NarrowFC1Kernel(
                self.p8_fc1_tile_n, trellis_bits=self.trellis_layout_rate
            )
        for _sub in (
            self.materialized_phase1_kernel,
            self.materialized_phase2_kernel,
            getattr(self, "p8_m16_phase1_kernel", None),
            getattr(self, "p8_m16_phase2_kernel", None),
        ):
            if _sub is not None:
                _sub.num_topk = self.num_topk
        if self.p8_small_m and self.p8_scale_sandwich:
            # Constructor invariant for the exact M1 boundary.  Keep this
            # fail-closed because falling back to the monolithic FC1 changes
            # the quantization transform while still producing finite output.
            if not self.external_materialized_fc1 or not isinstance(
                self.materialized_phase1_kernel, P8H128FC1Kernel
            ):
                raise AssertionError(
                    "P8 M1 scale sandwich requires external P8H128FC1Kernel"
                )
        return self.materialized_phase1_kernel, self.materialized_phase2_kernel


__all__ = ["P8DynamicKernelBackend"]
