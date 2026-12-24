"""Warp-MMA Mamba-2 scan with an FP32 state resident across 16-token tiles."""

from dataclasses import dataclass
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_cute,
    run_compiled,
)
from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.memory import (
    ld_global_v4_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_u16,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@dsl_user_op
def bf16x2_to_f32x2(bf2: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Unpack packed bfloat16x2 in u32 to exact (f32, f32) via bit shift."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            and.b32 lo, $2, 0xFFFF;
            shr.b32 hi, $2, 16;
            shl.b32 lo, lo, 16;
            shl.b32 hi, hi, 16;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    f0 = llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)
    f1 = llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)
    return Float32(f0), Float32(f1)


@cute.jit
def split_f32x2_to_bf16x2_pair(v0: Float32, v1: Float32) -> Tuple[Uint32, Uint32]:
    """Split two FP32 values into packed (high, residual) BF16x2 u32 words."""
    hi_u32 = pack_f32x2_to_bf16x2(v0, v1)
    h0, h1 = bf16x2_to_f32x2(hi_u32)
    lo_u32 = pack_f32x2_to_bf16x2(v0 - h0, v1 - h1)
    return hi_u32, lo_u32


@dsl_user_op
def _ld_global_cs_v4_u32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Coherent 128-bit streaming global load (ld.global.cs.v4.u32)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Coherent 128-bit streaming global store (st.global.cs.v4.u32)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cs_v2_u32(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """Coherent 64-bit streaming global load (ld.global.cs.v2.u32)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_cs_v2_u32(
    addr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    """Coherent 64-bit streaming global store (st.global.cs.v2.u32)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v2_f32(
    addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    """Coherent 64-bit streaming global store (st.global.cs.v2.f32)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cs_v4_f32(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Coherent 128-bit streaming global load (ld.global.cs.v4.f32)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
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
def _st_global_cs_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Coherent 128-bit streaming global store (st.global.cs.v4.f32)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _Scan:
    def __init__(self, q):
        self.h, self.g, self.d, self.n = q.heads, q.groups, q.head_dim, q.dstate
        self.softplus = q.dt_softplus
        self.threads = q.head_dim * 2
        self.state_type = BFloat16 if q.state_dtype == "bfloat16" else Float32

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        dt: cute.Pointer,
        A: cute.Pointer,
        B: cute.Pointer,
        C: cute.Pointer,
        D: cute.Pointer,
        bias: cute.Pointer,
        state: cute.Pointer,
        cu: cute.Pointer,
        src: cute.Pointer,
        dst: cute.Pointer,
        fresh: cute.Pointer,
        num_seqs: cute.Pointer,
        num_tokens: cute.Pointer,
        out: cute.Pointer,
        seq_capacity: Int32,
        token_capacity: Int32,
        slot_capacity: Int64,
        xs: Int64,
        bs: Int64,
        cs: Int64,
        dts: Int64,
        ss: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x,
            dt,
            A,
            B,
            C,
            D,
            bias,
            state,
            cu,
            src,
            dst,
            fresh,
            num_seqs,
            num_tokens,
            out,
            seq_capacity,
            token_capacity,
            slot_capacity,
            xs,
            bs,
            cs,
            dts,
            ss,
        ).launch(
            grid=(seq_capacity, self.h, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.jit
    def offset(self, row: Int32, col: Int32, width: cutlass.Constexpr):
        return row * width + (col ^ ((row & min(7, width // 8 - 1)) * 8))

    @cute.jit
    def _store_v4_transposed_bf16(
        self,
        smem_addr: Int32,
        row0: Int32,
        col: Int32,
        width: cutlass.Constexpr,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
    ):
        """Scatter 8 packed BF16 elements (4x u32) into swizzled [row0..row0+7, col]."""
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(0), col, width) * Int32(2),
            w0 & Uint32(0xFFFF),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(1), col, width) * Int32(2),
            w0 >> Uint32(16),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(2), col, width) * Int32(2),
            w1 & Uint32(0xFFFF),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(3), col, width) * Int32(2),
            w1 >> Uint32(16),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(4), col, width) * Int32(2),
            w2 & Uint32(0xFFFF),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(5), col, width) * Int32(2),
            w2 >> Uint32(16),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(6), col, width) * Int32(2),
            w3 & Uint32(0xFFFF),
        )
        st_shared_u16(
            smem_addr + self.offset(row0 + Int32(7), col, width) * Int32(2),
            w3 >> Uint32(16),
        )

    @cute.jit
    def mma(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        ar: Int32,
        bc: Int32,
        k: Int32,
        width: cutlass.Constexpr,
        lane: Int32,
        c0: Float32,
        c1: Float32,
        c2: Float32,
        c3: Float32,
    ):
        ap, bp = shared_ptr_to_u32(a.iterator), shared_ptr_to_u32(b.iterator)
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
            ap + self.offset(ar + lane % 16, k + (lane // 16) * 8, width) * 2
        )
        b0, b1 = ldmatrix_m8n8x2_b16(
            bp + self.offset(bc + lane % 8, k + ((lane // 8) % 2) * 8, width) * 2
        )
        return bf16_mma_m16n8k16_f32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1)

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        dt: cute.Pointer,
        A: cute.Pointer,
        B: cute.Pointer,
        C: cute.Pointer,
        D: cute.Pointer,
        bias: cute.Pointer,
        state: cute.Pointer,
        cu: cute.Pointer,
        src: cute.Pointer,
        dst: cute.Pointer,
        fresh: cute.Pointer,
        num_seqs: cute.Pointer,
        num_tokens: cute.Pointer,
        out: cute.Pointer,
        seq_capacity: Int32,
        token_capacity: Int32,
        slot_capacity: Int64,
        xs: Int64,
        bs: Int64,
        cs: Int64,
        dts: Int64,
        ss: Int64,
    ):
        seq, head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        seq, head, tid = Int32(seq), Int32(head), Int32(tid)
        warp, lane = tid // 32, tid % 32
        if seq < num_seqs[0] and seq < seq_capacity:
            start, end = Int32(cu[seq]), Int32(cu[seq + 1])
            source, destination = Int64(src[seq]), Int64(dst[seq])
            if (
                start >= 0
                and end > start
                and end <= num_tokens[0]
                and end <= token_capacity
                and source >= 0
                and source < slot_capacity
                and destination >= 0
                and destination < slot_capacity
            ):
                smem = cutlass.utils.SmemAllocator()
                sb = smem.allocate_tensor(
                    BFloat16, cute.make_layout((16 * self.n,)), byte_alignment=16
                )
                sc = smem.allocate_tensor(
                    BFloat16, cute.make_layout((16 * self.n,)), byte_alignment=16
                )
                sx = smem.allocate_tensor(
                    BFloat16, cute.make_layout((self.d * 16,)), byte_alignment=16
                )
                score = smem.allocate_tensor(
                    BFloat16, cute.make_layout((32 * 16,)), byte_alignment=16
                )
                shadow = smem.allocate_tensor(
                    BFloat16, cute.make_layout((self.d * self.n,)), byte_alignment=16
                )
                residual = smem.allocate_tensor(
                    BFloat16, cute.make_layout((self.d * self.n,)), byte_alignment=16
                )
                factors = smem.allocate_tensor(
                    Float32, cute.make_layout((48,)), byte_alignment=16
                )
                sb_addr = shared_ptr_to_u32(sb.iterator)
                sc_addr = shared_ptr_to_u32(sc.iterator)
                sx_addr = shared_ptr_to_u32(sx.iterator)
                score_addr = shared_ptr_to_u32(score.iterator)
                shadow_addr = shared_ptr_to_u32(shadow.iterator)
                residual_addr = shared_ptr_to_u32(residual.iterator)

                x_base = Int64(x.toint())
                b_base = Int64(B.toint())
                c_base = Int64(C.toint())
                state_base = Int64(state.toint())
                out_base = Int64(out.toint())
                x_aligned = ((x_base & Int64(15)) == Int64(0)) and (
                    (xs & Int64(7)) == Int64(0)
                )
                b_aligned = ((b_base & Int64(15)) == Int64(0)) and (
                    (bs & Int64(7)) == Int64(0)
                )
                c_aligned = ((c_base & Int64(15)) == Int64(0)) and (
                    (cs & Int64(7)) == Int64(0)
                )
                out_aligned = (out_base & Int64(3)) == Int64(0)
                if cutlass.const_expr(self.state_type is BFloat16):
                    state_aligned = ((state_base & Int64(15)) == Int64(0)) and (
                        (ss & Int64(7)) == Int64(0)
                    )
                else:
                    state_aligned = ((state_base & Int64(7)) == Int64(0)) and (
                        (ss & Int64(1)) == Int64(0)
                    )

                acc = cute.make_rmem_tensor((self.n // 8, 4), Float32)
                acc.fill(0)
                r, col = warp * 16 + lane // 4, (lane % 4) * 2
                group = head // (self.h // self.g)
                state_head = Int64(head) * (self.d * self.n)
                d_val = Float32(D[head])

                if not fresh[seq]:
                    if cutlass.const_expr(self.state_type is BFloat16):
                        if state_aligned:
                            st_vecs: cutlass.Constexpr = (self.d * self.n) // 8
                            src_head_bytes = state_base + (
                                source * ss + state_head
                            ) * Int64(2)
                            for i in cutlass.range_constexpr(st_vecs // self.threads):
                                vidx = tid + Int32(i * self.threads)
                                sr = vidx // Int32(self.n // 8)
                                sc0 = (vidx % Int32(self.n // 8)) * Int32(8)
                                w0, w1, w2, w3 = _ld_global_cs_v4_u32(
                                    src_head_bytes + Int64(vidx) * Int64(16)
                                )
                                st_shared_v4_u32(
                                    shadow_addr
                                    + self.offset(sr, sc0, self.n) * Int32(2),
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                )
                            cute.arch.sync_threads()
                            for j in cutlass.range_constexpr(self.n // 8):
                                cc = col + Int32(j * 8)
                                w_top = ld_shared_u32(
                                    shadow_addr + self.offset(r, cc, self.n) * Int32(2)
                                )
                                w_bot = ld_shared_u32(
                                    shadow_addr
                                    + self.offset(r + Int32(8), cc, self.n) * Int32(2)
                                )
                                f0, f1 = bf16x2_to_f32x2(w_top)
                                f2, f3 = bf16x2_to_f32x2(w_bot)
                                acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3] = (
                                    f0,
                                    f1,
                                    f2,
                                    f3,
                                )
                            cute.arch.sync_threads()
                        else:
                            for j in cutlass.range_constexpr(self.n // 8):
                                for z in cutlass.range_constexpr(4):
                                    rr, cc = r + (z // 2) * 8, col + j * 8 + z % 2
                                    acc[j, z] = Float32(
                                        state[
                                            source * ss
                                            + state_head
                                            + Int64(rr) * self.n
                                            + Int64(cc)
                                        ]
                                    )
                    else:
                        if state_aligned:
                            src_head_bytes = state_base + (
                                source * ss + state_head
                            ) * Int64(4)
                            for j in cutlass.range_constexpr(self.n // 8):
                                cc = col + Int32(j * 8)
                                u0, u1 = _ld_global_cs_v2_u32(
                                    src_head_bytes
                                    + (Int64(r) * Int64(self.n) + Int64(cc)) * Int64(4)
                                )
                                u2, u3 = _ld_global_cs_v2_u32(
                                    src_head_bytes
                                    + (Int64(r + Int32(8)) * Int64(self.n) + Int64(cc))
                                    * Int64(4)
                                )
                                acc[j, 0] = u32_as_f32(u0)
                                acc[j, 1] = u32_as_f32(u1)
                                acc[j, 2] = u32_as_f32(u2)
                                acc[j, 3] = u32_as_f32(u3)
                        else:
                            for j in cutlass.range_constexpr(self.n // 8):
                                for z in cutlass.range_constexpr(4):
                                    rr, cc = r + (z // 2) * 8, col + j * 8 + z % 2
                                    acc[j, z] = Float32(
                                        state[
                                            source * ss
                                            + state_head
                                            + Int64(rr) * self.n
                                            + Int64(cc)
                                        ]
                                    )

                bc_vecs: cutlass.Constexpr = 16 * (self.n // 8)
                bc_iters: cutlass.Constexpr = (
                    bc_vecs + self.threads - 1
                ) // self.threads
                x_vecs_per_row: cutlass.Constexpr = self.d // 8
                n_vecs_per_row: cutlass.Constexpr = self.n // 8

                for tile in range(start, end, 16):
                    rows = cutlass.min(Int32(16), end - tile)
                    # Warp 0 computes step, inclusive prefix sum, and per-row B scale
                    # in registers using warp shuffles (eliminating an extra CTA barrier
                    # and 128x redundant exp() calls).
                    if warp == Int32(0):
                        step = Float32(0)
                        if lane < rows:
                            step = Float32(
                                dt[Int64(tile + lane) * dts + Int64(head)]
                            ) + Float32(bias[head])
                            if cutlass.const_expr(self.softplus):
                                if step <= Float32(20):
                                    step = cute.math.log1p(
                                        cute.math.exp(step, fastmath=True),
                                        fastmath=True,
                                    )
                        delta = step * Float32(A[head])
                        prefix = Float32(0)
                        for j in cutlass.range_constexpr(16):
                            dj = cute.arch.shuffle_sync(delta, Int32(j))
                            if lane >= Int32(j):
                                prefix = prefix + dj
                        last_lane = rows - Int32(1)
                        total_prefix = cute.arch.shuffle_sync(prefix, last_lane)
                        if lane < Int32(16):
                            lane_prefix = total_prefix if lane >= rows else prefix
                            factors[lane] = step
                            factors[Int32(16) + lane] = cute.math.exp(
                                total_prefix - lane_prefix, fastmath=True
                            )
                            factors[Int32(32) + lane] = lane_prefix

                    # Coalesced 128-bit B & C loads directly into swizzled SMEM.
                    for i in cutlass.range_constexpr(bc_iters):
                        vidx = tid + Int32(i * self.threads)
                        if vidx < Int32(bc_vecs):
                            t = vidx // Int32(n_vecs_per_row)
                            n0 = (vidx % Int32(n_vecs_per_row)) * Int32(8)
                            smem_off = self.offset(t, n0, self.n) * Int32(2)
                            if t < rows:
                                if b_aligned:
                                    b0, b1, b2, b3 = ld_global_v4_u32(
                                        b_base
                                        + (
                                            Int64(tile + t) * bs
                                            + Int64(group * self.n + n0)
                                        )
                                        * Int64(2)
                                    )
                                    st_shared_v4_u32(sb_addr + smem_off, b0, b1, b2, b3)
                                else:
                                    for k in cutlass.range_constexpr(8):
                                        sb[self.offset(t, n0 + Int32(k), self.n)] = B[
                                            Int64(tile + t) * bs
                                            + Int64(group * self.n + n0 + Int32(k))
                                        ]
                                if c_aligned:
                                    c0, c1, c2, c3 = ld_global_v4_u32(
                                        c_base
                                        + (
                                            Int64(tile + t) * cs
                                            + Int64(group * self.n + n0)
                                        )
                                        * Int64(2)
                                    )
                                    st_shared_v4_u32(sc_addr + smem_off, c0, c1, c2, c3)
                                else:
                                    for k in cutlass.range_constexpr(8):
                                        sc[self.offset(t, n0 + Int32(k), self.n)] = C[
                                            Int64(tile + t) * cs
                                            + Int64(group * self.n + n0 + Int32(k))
                                        ]
                            else:
                                st_shared_v4_u32(
                                    sb_addr + smem_off,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                st_shared_v4_u32(
                                    sc_addr + smem_off,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )

                    # Coalesced 128-bit x load (fixing 16 KiB inter-lane stride!) -> transposed sx.
                    xt = tid // Int32(x_vecs_per_row)
                    xd0 = (tid % Int32(x_vecs_per_row)) * Int32(8)
                    if xt < rows:
                        if x_aligned:
                            xw0, xw1, xw2, xw3 = ld_global_v4_u32(
                                x_base
                                + (Int64(tile + xt) * xs + Int64(head * self.d + xd0))
                                * Int64(2)
                            )
                            self._store_v4_transposed_bf16(
                                sx_addr, xd0, xt, 16, xw0, xw1, xw2, xw3
                            )
                        else:
                            for k in cutlass.range_constexpr(8):
                                sx[self.offset(xd0 + Int32(k), xt, 16)] = x[
                                    Int64(tile + xt) * xs
                                    + Int64(head * self.d + xd0 + Int32(k))
                                ]
                    else:
                        self._store_v4_transposed_bf16(
                            sx_addr,
                            xd0,
                            xt,
                            16,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )

                    # Stage state high/residual into SMEM before barrier #1 so all warps
                    # overlap this with score/B/C/x staging and eliminate a barrier.
                    for j in cutlass.range_constexpr(self.n // 8):
                        cc = col + Int32(j * 8)
                        off_top = self.offset(r, cc, self.n) * Int32(2)
                        off_bot = self.offset(r + Int32(8), cc, self.n) * Int32(2)
                        hi_top, lo_top = split_f32x2_to_bf16x2_pair(
                            acc[j, 0], acc[j, 1]
                        )
                        hi_bot, lo_bot = split_f32x2_to_bf16x2_pair(
                            acc[j, 2], acc[j, 3]
                        )
                        st_shared_u32(shadow_addr + off_top, hi_top)
                        st_shared_u32(residual_addr + off_top, lo_top)
                        st_shared_u32(shadow_addr + off_bot, hi_bot)
                        st_shared_u32(residual_addr + off_bot, lo_bot)

                    cute.arch.sync_threads()

                    # Warps 0..1 compute causal score = lower_tri(C @ B^T);
                    # all warps immediately compute state contribution C @ (shadow + residual)
                    # before barrier #2 so warps 2..N do useful work in parallel and sc becomes free!
                    if warp < Int32(2):
                        s0, s1, s2, s3 = Float32(0), Float32(0), Float32(0), Float32(0)
                        for k in cutlass.range_constexpr(0, self.n, 16):
                            s0, s1, s2, s3 = self.mma(
                                sc,
                                sb,
                                Int32(0),
                                warp * Int32(8),
                                Int32(k),
                                self.n,
                                lane,
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                        t_top = lane // Int32(4)
                        t_bot = t_top + Int32(8)
                        j0 = warp * Int32(8) + col
                        j1 = j0 + Int32(1)
                        v0, v1, v2, v3 = Float32(0), Float32(0), Float32(0), Float32(0)
                        f_top = factors[Int32(32) + t_top]
                        f_bot = factors[Int32(32) + t_bot]
                        if j0 <= t_top:
                            v0 = (
                                s0
                                * factors[j0]
                                * cute.math.exp(
                                    f_top - factors[Int32(32) + j0], fastmath=True
                                )
                            )
                        if j1 <= t_top:
                            v1 = (
                                s1
                                * factors[j1]
                                * cute.math.exp(
                                    f_top - factors[Int32(32) + j1], fastmath=True
                                )
                            )
                        if j0 <= t_bot:
                            v2 = (
                                s2
                                * factors[j0]
                                * cute.math.exp(
                                    f_bot - factors[Int32(32) + j0], fastmath=True
                                )
                            )
                        if j1 <= t_bot:
                            v3 = (
                                s3
                                * factors[j1]
                                * cute.math.exp(
                                    f_bot - factors[Int32(32) + j1], fastmath=True
                                )
                            )
                        hi_top, lo_top = split_f32x2_to_bf16x2_pair(v0, v1)
                        hi_bot, lo_bot = split_f32x2_to_bf16x2_pair(v2, v3)
                        st_shared_u32(
                            score_addr + self.offset(t_top, j0, 16) * Int32(2), hi_top
                        )
                        st_shared_u32(
                            score_addr
                            + self.offset(t_top + Int32(16), j0, 16) * Int32(2),
                            lo_top,
                        )
                        st_shared_u32(
                            score_addr + self.offset(t_bot, j0, 16) * Int32(2), hi_bot
                        )
                        st_shared_u32(
                            score_addr
                            + self.offset(t_bot + Int32(16), j0, 16) * Int32(2),
                            lo_bot,
                        )

                    o_acc = cute.make_rmem_tensor((2, 4), Float32)
                    for v in cutlass.range_constexpr(2):
                        o0, o1, o2, o3 = Float32(0), Float32(0), Float32(0), Float32(0)
                        for k in cutlass.range_constexpr(0, self.n, 16):
                            o0, o1, o2, o3 = self.mma(
                                sc,
                                shadow,
                                Int32(0),
                                warp * Int32(16) + Int32(v * 8),
                                Int32(k),
                                self.n,
                                lane,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                            o0, o1, o2, o3 = self.mma(
                                sc,
                                residual,
                                Int32(0),
                                warp * Int32(16) + Int32(v * 8),
                                Int32(k),
                                self.n,
                                lane,
                                o0,
                                o1,
                                o2,
                                o3,
                            )
                        o_acc[v, 0], o_acc[v, 1], o_acc[v, 2], o_acc[v, 3] = (
                            o0,
                            o1,
                            o2,
                            o3,
                        )

                    cute.arch.sync_threads()

                    # Finish output with hoisted decays + vectorized BF16x2 stores.
                    t_top = lane // Int32(4)
                    t_bot = t_top + Int32(8)
                    decay0 = cute.math.exp(factors[Int32(32) + t_top], fastmath=True)
                    decay1 = cute.math.exp(factors[Int32(32) + t_bot], fastmath=True)
                    for v in cutlass.range_constexpr(2):
                        o0, o1, o2, o3 = self.mma(
                            score,
                            sx,
                            Int32(0),
                            warp * Int32(16) + Int32(v * 8),
                            Int32(0),
                            16,
                            lane,
                            o_acc[v, 0] * decay0,
                            o_acc[v, 1] * decay0,
                            o_acc[v, 2] * decay1,
                            o_acc[v, 3] * decay1,
                        )
                        o0, o1, o2, o3 = self.mma(
                            score,
                            sx,
                            Int32(16),
                            warp * Int32(16) + Int32(v * 8),
                            Int32(0),
                            16,
                            lane,
                            o0,
                            o1,
                            o2,
                            o3,
                        )
                        d0 = warp * Int32(16) + Int32(v * 8) + col
                        d1 = d0 + Int32(1)
                        if t_top < rows:
                            y0 = o0 + d_val * Float32(sx[self.offset(d0, t_top, 16)])
                            y1 = o1 + d_val * Float32(sx[self.offset(d1, t_top, 16)])
                            out_idx = Int64(tile + t_top) * Int64(
                                self.h * self.d
                            ) + Int64(head * self.d + d0)
                            if out_aligned:
                                st_global_u32(
                                    out_base + out_idx * Int64(2),
                                    pack_f32x2_to_bf16x2(y0, y1),
                                )
                            else:
                                out[out_idx] = y0.to(BFloat16)
                                out[out_idx + Int64(1)] = y1.to(BFloat16)
                        if t_bot < rows:
                            y2 = o2 + d_val * Float32(sx[self.offset(d0, t_bot, 16)])
                            y3 = o3 + d_val * Float32(sx[self.offset(d1, t_bot, 16)])
                            out_idx = Int64(tile + t_bot) * Int64(
                                self.h * self.d
                            ) + Int64(head * self.d + d0)
                            if out_aligned:
                                st_global_u32(
                                    out_base + out_idx * Int64(2),
                                    pack_f32x2_to_bf16x2(y2, y3),
                                )
                            else:
                                out[out_idx] = y2.to(BFloat16)
                                out[out_idx + Int64(1)] = y3.to(BFloat16)

                    # Fuse B scaling (using precomputed factors[16 + t]) and transpose
                    # sb[t, n] -> sc[n, t] in one vectorized pass (sc is free after barrier #2).
                    sb_pairs: cutlass.Constexpr = 16 * (self.n // 2)
                    sb_pair_iters: cutlass.Constexpr = (
                        sb_pairs + self.threads - 1
                    ) // self.threads
                    for i in cutlass.range_constexpr(sb_pair_iters):
                        pidx = tid + Int32(i * self.threads)
                        if pidx < Int32(sb_pairs):
                            t = pidx // Int32(self.n // 2)
                            n0 = (pidx % Int32(self.n // 2)) * Int32(2)
                            b_word = ld_shared_u32(
                                sb_addr + self.offset(t, n0, self.n) * Int32(2)
                            )
                            b_step = factors[t]
                            b_decay = factors[Int32(16) + t]
                            f0, f1 = bfloat2_to_float2_scaled(b_word, b_step)
                            f0 = f0 * b_decay
                            f1 = f1 * b_decay
                            scaled_word = pack_f32x2_to_bf16x2(f0, f1)
                            st_shared_u16(
                                sc_addr + self.offset(n0, t, 16) * Int32(2),
                                scaled_word & Uint32(0xFFFF),
                            )
                            st_shared_u16(
                                sc_addr + self.offset(n0 + Int32(1), t, 16) * Int32(2),
                                scaled_word >> Uint32(16),
                            )

                    cute.arch.sync_threads()

                    decay = cute.math.exp(factors[47], fastmath=True)
                    for j in cutlass.range_constexpr(self.n // 8):
                        a0, a1, a2, a3 = self.mma(
                            sx,
                            sc,
                            warp * Int32(16),
                            Int32(j * 8),
                            Int32(0),
                            16,
                            lane,
                            acc[j, 0] * decay,
                            acc[j, 1] * decay,
                            acc[j, 2] * decay,
                            acc[j, 3] * decay,
                        )
                        acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3] = a0, a1, a2, a3

                    if end - tile > Int32(16):
                        cute.arch.sync_threads()

                # Vectorized final state writeback (shadow is free after barrier #2/#3).
                if cutlass.const_expr(self.state_type is BFloat16):
                    if state_aligned:
                        for j in cutlass.range_constexpr(self.n // 8):
                            cc = col + Int32(j * 8)
                            st_shared_u32(
                                shadow_addr + self.offset(r, cc, self.n) * Int32(2),
                                pack_f32x2_to_bf16x2(acc[j, 0], acc[j, 1]),
                            )
                            st_shared_u32(
                                shadow_addr
                                + self.offset(r + Int32(8), cc, self.n) * Int32(2),
                                pack_f32x2_to_bf16x2(acc[j, 2], acc[j, 3]),
                            )
                        cute.arch.sync_threads()
                        st_vecs: cutlass.Constexpr = (self.d * self.n) // 8
                        dst_head_bytes = state_base + (
                            destination * ss + state_head
                        ) * Int64(2)
                        for i in cutlass.range_constexpr(st_vecs // self.threads):
                            vidx = tid + Int32(i * self.threads)
                            sr = vidx // Int32(self.n // 8)
                            sc0 = (vidx % Int32(self.n // 8)) * Int32(8)
                            w0, w1, w2, w3 = ld_shared_v4_u32(
                                shadow_addr + self.offset(sr, sc0, self.n) * Int32(2)
                            )
                            _st_global_cs_v4_u32(
                                dst_head_bytes + Int64(vidx) * Int64(16),
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                    else:
                        for j in cutlass.range_constexpr(self.n // 8):
                            for z in cutlass.range_constexpr(4):
                                rr, cc = r + (z // 2) * 8, col + j * 8 + z % 2
                                state[
                                    destination * ss
                                    + state_head
                                    + Int64(rr) * self.n
                                    + Int64(cc)
                                ] = acc[j, z].to(self.state_type)
                else:
                    if state_aligned:
                        dst_head_bytes = state_base + (
                            destination * ss + state_head
                        ) * Int64(4)
                        for j in cutlass.range_constexpr(self.n // 8):
                            cc = col + Int32(j * 8)
                            _st_global_cs_v2_f32(
                                dst_head_bytes
                                + (Int64(r) * Int64(self.n) + Int64(cc)) * Int64(4),
                                acc[j, 0],
                                acc[j, 1],
                            )
                            _st_global_cs_v2_f32(
                                dst_head_bytes
                                + (Int64(r + Int32(8)) * Int64(self.n) + Int64(cc))
                                * Int64(4),
                                acc[j, 2],
                                acc[j, 3],
                            )
                    else:
                        for j in cutlass.range_constexpr(self.n // 8):
                            for z in cutlass.range_constexpr(4):
                                rr, cc = r + (z // 2) * 8, col + j * 8 + z % 2
                                state[
                                    destination * ss
                                    + state_head
                                    + Int64(rr) * self.n
                                    + Int64(cc)
                                ] = acc[j, z].to(self.state_type)


@dataclass(frozen=True)
class Program:
    raw: object
    types: tuple


@program_cache
def compile_scan(geometry, ordinal):
    from ._tuning import MambaQuery

    q = MambaQuery(**dict(geometry))
    types = (
        BFloat16,
        getattr(cutlass, "BFloat16" if q.dt_dtype == "bfloat16" else "Float32"),
        Float32,
        BFloat16,
        BFloat16,
        BFloat16 if q.d_dtype == "bfloat16" else Float32,
        BFloat16 if q.bias_dtype == "bfloat16" else Float32,
        BFloat16 if q.state_dtype == "bfloat16" else Float32,
        Int32,
        Int64 if q.index_dtype == "int64" else Int32,
        Int64 if q.index_dtype == "int64" else Int32,
        Boolean,
        Int32,
        Int32,
        BFloat16,
    )
    entry = _Scan(q)
    key = (geometry,)
    raise_if_kernel_resolution_frozen("cute.compile", target=entry, cache_key=key)
    pointers = tuple(
        make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=max(1, t.width // 8))
        for t in types
    )
    with torch.cuda.device(ordinal):
        raw = compile_cute(
            entry,
            *pointers,
            Int32(1),
            Int32(1),
            Int64(1),
            *[Int64(1) for _ in range(5)],
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("sequence.mamba_ssd", 3, key),
        )
    return attach_programs(Program(raw, types), raw)


def launch(program, q, tensors):
    pointers = tuple(
        make_ptr(
            t, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=max(1, t.width // 8)
        )
        for t, x in zip(program.types, tensors, strict=True)
    )
    with torch.cuda.device(tensors[0].device):
        run_compiled(
            program.raw,
            (
                *pointers,
                Int32(q.max_seqs),
                Int32(q.max_tokens),
                Int64(q.max_slots),
                Int64(q.x_stride),
                Int64(q.b_stride),
                Int64(q.c_stride),
                Int64(q.dt_stride),
                Int64(q.state_stride),
                current_cuda_stream(),
            ),
        )
