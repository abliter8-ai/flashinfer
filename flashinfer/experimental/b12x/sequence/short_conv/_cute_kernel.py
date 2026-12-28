"""CuTe DSL speculative-decode short convolution kernel for SM120/SM121."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass import Float32, Int32, Int64, Uint16, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.memory import (
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_global_u16,
    ld_global_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u16,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_u16,
)


@dsl_user_op
def _ptr_to_i64(ptr: cute.Pointer, *, loc=None, ip=None) -> Int64:
    return Int64(llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _bf16_u16_to_f32(bits_u32: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits_u32).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; cvt.u16.u32 b, $1; cvt.f32.bf16 $0, b; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 b0, b1; mov.b32 {b0, b1}, $2; cvt.f32.bf16 $0, b0; cvt.f32.bf16 $1, b1; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _round_bf16_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; cvt.f32.bf16 $0, b; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _silu_to_bf16_u16(x: Float32, *, loc=None, ip=None) -> Uint32:
    """Compute SiLU and round to BF16 using the same PTX sequence as Triton."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            """{
                .reg .f32 t0, t1, t2, t3, t4;
                .reg .b16 b0;
                mul.f32         t0, $1, 0fBFB8AA3B;
                ex2.approx.f32  t1, t0;
                add.f32         t2, t1, 0f3F800000;
                div.full.f32    t3, 0f3F800000, t2;
                mul.f32         t4, t3, $1;
                cvt.rn.bf16.f32 b0, t4;
                cvt.u32.u16     $0, b0;
            }""",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_b16(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 v; ld.global.nc.u16 v, [$1]; cvt.u32.u16 $0, v; }",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_i32(base_ptr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v2_i32(base_ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.s32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def _ld_global_nc_i64(base_ptr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.s64 $0, [$1];",
            "=l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u8(base_ptr: Int64, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u8 v; ld.global.nc.u8 v, [$1]; cvt.u32.u8 $0, v; }",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class SpeculativeDecodeShortConvKernel:
    """Coalesced speculative-decode depthwise short convolution (one thread per channel).

    Each CTA processes ``block_c`` contiguous channels for one sequence slot.
    Read-only request metadata, convolution weights, and optional bias are
    issued at thread entry. For single-sequence multi-token decode
    (``max_seqs == 1`` and ``max_q_len > 1``), input tokens ``x[0..max_q_len-1]``
    are also prefetched in the initial burst because ``max_q_len <= max_tokens``
    guarantees in-bounds access, with a fallback reload if ``query_start != 0``
    or ``query_length < max_q_len``. Updated ``conv_state`` is transposed
    through shared memory into coalesced 128-bit stores (or written directly
    with 64-bit stores and zero shared memory when ``state_capacity == 4`` and
    ``state_length == 3``) before computing the depthwise convolution and SiLU
    outputs.
    """

    def __init__(
        self,
        *,
        channels: int,
        kernel_size: int,
        dilation: int,
        state_length: int,
        state_capacity: int,
        stride_state_slot: int,
        max_speculative: int,
        input_row_stride: int,
        max_seqs: int,
        max_tokens: int,
        round_before_silu: bool,
        weight_is_fp32: bool,
        has_bias: bool,
        bias_is_fp32: bool,
        state_align16: bool,
        w_align16: bool,
        qsl_align8: bool,
        block_c: int = 32,
    ):
        assert block_c % 32 == 0
        assert int(state_capacity) >= int(state_length) + int(max_speculative)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.state_length = int(state_length)
        self.state_capacity = int(state_capacity)
        self.stride_state_slot = int(stride_state_slot)
        self.max_speculative = int(max_speculative)
        self.max_q_len = int(min(max_tokens, max_speculative + 1))
        self.input_row_stride = int(input_row_stride)
        self.max_seqs = int(max_seqs)
        self.max_tokens = int(max_tokens)
        self.round_before_silu = bool(round_before_silu)
        self.weight_is_fp32 = bool(weight_is_fp32)
        self.has_bias = bool(has_bias)
        self.bias_is_fp32 = bool(bias_is_fp32)
        self.qsl_align8 = bool(qsl_align8)
        self.block_c = int(block_c)
        self.num_threads = int(block_c)
        self.channel_blocks = (self.channels + self.block_c - 1) // self.block_c
        self.exact_channels = (self.channels % self.block_c) == 0
        self.spec_prefetch_x = self.max_seqs == 1 and self.max_q_len > 1
        self.direct_cap4 = (
            self.state_capacity == 4
            and self.state_length == 3
            and bool(state_align16)
            and (self.stride_state_slot % 4 == 0)
        )
        self.state_block_bytes = self.block_c * self.state_capacity * 2
        self.state_vec16_ok = (
            (not self.direct_cap4)
            and bool(state_align16)
            and (self.stride_state_slot % 8 == 0)
            and (self.state_block_bytes % 16 == 0)
        )
        self.w_k4_bf16_vec = (
            (not self.weight_is_fp32) and self.kernel_size == 4 and bool(w_align16)
        )

    def _get_shared_storage_cls(self):
        class SharedStorage:
            pass

        smem_elems = (
            int(self.block_c * self.state_capacity) if self.state_vec16_ok else 1
        )
        SharedStorage.__annotations__ = {
            "state": cute.struct.Align[cute.struct.MemRange[Uint16, smem_elems], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        qsl_ptr: cute.Pointer,
        slot_ptr: cute.Pointer,
        fresh_ptr: cute.Pointer,
        acc_ptr: cute.Pointer,
        num_seqs_ptr: cute.Pointer,
        num_tokens_ptr: cute.Pointer,
        state_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_ptr,
            w_ptr,
            qsl_ptr,
            slot_ptr,
            fresh_ptr,
            acc_ptr,
            num_seqs_ptr,
            num_tokens_ptr,
            state_ptr,
            out_ptr,
            bias_ptr,
        ).launch(
            grid=(self.channel_blocks, self.max_seqs, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        qsl_ptr: cute.Pointer,
        slot_ptr: cute.Pointer,
        fresh_ptr: cute.Pointer,
        acc_ptr: cute.Pointer,
        num_seqs_ptr: cute.Pointer,
        num_tokens_ptr: cute.Pointer,
        state_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        bias_ptr: cute.Pointer,
    ):
        c_block, request, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        c_base = c_block * Int32(self.block_c)
        ch = c_base + tid
        c_ok = True if const_expr(self.exact_channels) else (ch < Int32(self.channels))
        full_block = (
            True
            if const_expr(self.exact_channels)
            else (c_base + Int32(self.block_c) <= Int32(self.channels))
        )

        x_base_addr = _ptr_to_i64(x_ptr)
        w_base_addr = _ptr_to_i64(w_ptr)
        state_base_addr = _ptr_to_i64(state_ptr)
        out_base_addr = _ptr_to_i64(out_ptr)
        bias_base_addr = _ptr_to_i64(bias_ptr)

        # Issue read-only metadata, weights, and bias at thread entry.
        # Metadata for request >= num_seqs is allocated across [0, max_seqs)
        # and is never dereferenced when request >= num_seqs.
        num_seqs = _ld_global_nc_i32(_ptr_to_i64(num_seqs_ptr))
        slot = _ld_global_nc_i64(_ptr_to_i64(slot_ptr) + Int64(request) * Int64(8))
        fresh_i = _ld_global_nc_u8(_ptr_to_i64(fresh_ptr) + Int64(request))
        accepted = _ld_global_nc_i32(_ptr_to_i64(acc_ptr) + Int64(request) * Int64(4))
        qsl_addr = _ptr_to_i64(qsl_ptr)
        if const_expr(self.max_seqs == 1 and self.qsl_align8):
            query_start, query_end = _ld_global_nc_v2_i32(qsl_addr)
            num_tokens = _ld_global_nc_i32(_ptr_to_i64(num_tokens_ptr))
        elif const_expr(self.max_seqs == 1):
            query_start = _ld_global_nc_i32(qsl_addr)
            query_end = _ld_global_nc_i32(qsl_addr + Int64(4))
            num_tokens = _ld_global_nc_i32(_ptr_to_i64(num_tokens_ptr))
        else:
            query_start = _ld_global_nc_i32(qsl_addr + Int64(request) * Int64(4))
            query_end = _ld_global_nc_i32(
                qsl_addr + Int64(request + Int32(1)) * Int64(4)
            )
            num_tokens = Int32(self.max_tokens)
            if request == Int32(0):
                num_tokens = _ld_global_nc_i32(_ptr_to_i64(num_tokens_ptr))

        w0_raw = Uint32(0)
        w1_raw = Uint32(0)
        weights = cute.make_rmem_tensor(
            cute.make_layout((self.kernel_size,), stride=(1,)), Float32
        )
        if const_expr(self.w_k4_bf16_vec):
            if const_expr(self.exact_channels) or c_ok:
                w0_raw, w1_raw = ld_global_nc_v2_u32(w_base_addr + Int64(ch) * Int64(8))
        else:
            for tap in cutlass.range_constexpr(self.kernel_size):
                wf = Float32(0.0)
                if const_expr(self.exact_channels) or c_ok:
                    if const_expr(self.weight_is_fp32):
                        wf = ld_global_nc_f32(
                            w_base_addr
                            + (Int64(ch) * Int64(self.kernel_size) + Int64(tap))
                            * Int64(4)
                        )
                    else:
                        wf = _bf16_u16_to_f32(
                            _ld_global_nc_b16(
                                w_base_addr
                                + (Int64(ch) * Int64(self.kernel_size) + Int64(tap))
                                * Int64(2)
                            )
                        )
                weights[tap] = wf

        bias_raw_u16 = Uint32(0)
        bias_val = Float32(0.0)
        if const_expr(self.has_bias):
            if const_expr(self.exact_channels) or c_ok:
                if const_expr(self.bias_is_fp32):
                    bias_val = ld_global_nc_f32(bias_base_addr + Int64(ch) * Int64(4))
                else:
                    bias_raw_u16 = _ld_global_nc_b16(
                        bias_base_addr + Int64(ch) * Int64(2)
                    )

        query = cute.make_rmem_tensor(
            cute.make_layout((self.max_q_len,), stride=(1,)), Uint32
        )
        if const_expr(self.spec_prefetch_x):
            x0_base = x_base_addr + Int64(ch) * Int64(2)
            for rel in cutlass.range_constexpr(self.max_q_len):
                px = Uint32(0)
                if const_expr(self.exact_channels) or c_ok:
                    px = _ld_global_nc_b16(
                        x0_base + Int64(rel * self.input_row_stride * 2)
                    )
                query[rel] = px

        if request < num_seqs:
            fresh = fresh_i != Int32(0)
            live = slot >= Int64(0)
            rollback = Int32(0)
            if accepted > Int32(1):
                rollback = accepted - Int32(1)
            if rollback > Int32(self.max_speculative):
                rollback = Int32(self.max_speculative)
            query_length = query_end - query_start
            full_q = query_length == Int32(self.max_q_len)

            hist = cute.make_rmem_tensor(
                cute.make_layout((self.state_length,), stride=(1,)), Uint32
            )
            if const_expr(self.direct_cap4):
                st_lo = Uint32(0)
                st_hi = Uint32(0)
                if live and (not fresh) and (const_expr(self.exact_channels) or c_ok):
                    st_lo, st_hi = ld_global_v2_u32(
                        state_base_addr
                        + (slot * Int64(self.stride_state_slot) + Int64(ch) * Int64(4))
                        * Int64(2)
                    )
                s0 = st_lo & Uint32(0xFFFF)
                s1 = st_lo >> Uint32(16)
                s2 = st_hi & Uint32(0xFFFF)
                s3 = st_hi >> Uint32(16)
                for pos in cutlass.range_constexpr(self.state_length):
                    src_pos = Int32(pos) + rollback
                    v = Uint32(0)
                    v = cutlass.select_(src_pos == Int32(0), s0, v)
                    v = cutlass.select_(src_pos == Int32(1), s1, v)
                    v = cutlass.select_(src_pos == Int32(2), s2, v)
                    v = cutlass.select_(src_pos == Int32(3), s3, v)
                    hist[pos] = v
            else:
                ch_state_base = (
                    slot * Int64(self.stride_state_slot)
                    + Int64(ch) * Int64(self.state_capacity)
                ) * Int64(2)
                if live and (not fresh):
                    h_base = (
                        state_base_addr + ch_state_base + Int64(rollback) * Int64(2)
                    )
                    for pos in cutlass.range_constexpr(self.state_length):
                        hval = Uint32(0)
                        if const_expr(self.exact_channels) or c_ok:
                            hval = Uint32(ld_global_u16(h_base + Int64(pos * 2)))
                        hist[pos] = hval
                else:
                    for pos in cutlass.range_constexpr(self.state_length):
                        hist[pos] = Uint32(0)

            if const_expr(self.spec_prefetch_x):
                if query_start != Int32(0):
                    q_row_base = (
                        Int64(query_start) * Int64(self.input_row_stride) + Int64(ch)
                    ) * Int64(2)
                    for rel in cutlass.range_constexpr(self.max_q_len):
                        qx = Uint32(0)
                        if Int32(rel) < query_length and (
                            const_expr(self.exact_channels) or c_ok
                        ):
                            qx = _ld_global_nc_b16(
                                x_base_addr
                                + q_row_base
                                + Int64(rel * self.input_row_stride * 2)
                            )
                        query[rel] = qx
                elif not full_q:
                    for rel in cutlass.range_constexpr(self.max_q_len):
                        if Int32(rel) >= query_length:
                            query[rel] = Uint32(0)
            else:
                q_row_base = (
                    Int64(query_start) * Int64(self.input_row_stride) + Int64(ch)
                ) * Int64(2)
                qval = Uint32(0)
                if full_q:
                    for rel in cutlass.range_constexpr(self.max_q_len):
                        qval = Uint32(0)
                        if const_expr(self.exact_channels) or c_ok:
                            qval = _ld_global_nc_b16(
                                x_base_addr
                                + q_row_base
                                + Int64(rel * self.input_row_stride * 2)
                            )
                        query[rel] = qval
                else:
                    for rel in cutlass.range_constexpr(self.max_q_len):
                        qval = Uint32(0)
                        if Int32(rel) < query_length and (
                            const_expr(self.exact_channels) or c_ok
                        ):
                            qval = _ld_global_nc_b16(
                                x_base_addr
                                + q_row_base
                                + Int64(rel * self.input_row_stride * 2)
                            )
                        query[rel] = qval

            # Unpack weights and bias while history and input loads complete.
            if const_expr(self.w_k4_bf16_vec):
                f0, f1 = _bf16x2_to_f32x2(w0_raw)
                f2, f3 = _bf16x2_to_f32x2(w1_raw)
                weights[0] = f0
                weights[1] = f1
                weights[2] = f2
                weights[3] = f3
            if const_expr(self.has_bias and (not self.bias_is_fp32)):
                bias_val = _bf16_u16_to_f32(bias_raw_u16)

            # Write updated conv_state before conv+SiLU so state stores overlap with math.
            sval = Uint32(0)
            scval = Uint32(0)
            if live and query_length > Int32(0):
                if const_expr(self.direct_cap4):
                    if const_expr(self.exact_channels) or c_ok:
                        n0 = hist[1]
                        n1 = hist[2]
                        n2 = query[0]
                        n3 = query[1] if const_expr(1 < self.max_q_len) else Uint32(0)
                        st_global_v2_u32(
                            state_base_addr
                            + (
                                slot * Int64(self.stride_state_slot)
                                + Int64(ch) * Int64(4)
                            )
                            * Int64(2),
                            (n0 & Uint32(0xFFFF)) | (n1 << Uint32(16)),
                            (n2 & Uint32(0xFFFF)) | (n3 << Uint32(16)),
                        )
                elif const_expr(self.state_vec16_ok) and (
                    const_expr(self.exact_channels) or full_block
                ):
                    SharedStorage = self._get_shared_storage_cls()
                    smem = cutlass.utils.SmemAllocator()
                    storage = smem.allocate(SharedStorage)
                    s_state_addr = shared_ptr_to_u32(storage.state.data_ptr())
                    base_s = s_state_addr + tid * Int32(self.state_capacity * 2)
                    for pos in cutlass.range_constexpr(self.state_length):
                        if const_expr(pos + 1 < self.state_length):
                            sval = hist[pos + 1]
                        else:
                            sval = query[pos + 1 - self.state_length]
                        st_shared_u16(base_s + Int32(pos * 2), sval)
                    for cand in cutlass.range_constexpr(self.max_speculative):
                        if const_expr(cand + 1 < self.max_q_len):
                            scval = query[cand + 1]
                        else:
                            scval = Uint32(0)
                        st_shared_u16(
                            base_s + Int32((self.state_length + cand) * 2), scval
                        )
                    if const_expr(self.num_threads > 32):
                        cute.arch.sync_threads()
                    else:
                        cute.arch.sync_warp()
                    slot_byte_base = (
                        slot * Int64(self.stride_state_slot)
                        + Int64(c_base) * Int64(self.state_capacity)
                    ) * Int64(2)
                    n_vec16 = self.state_block_bytes // 16
                    for idx in cutlass.range_constexpr(
                        (n_vec16 + self.num_threads - 1) // self.num_threads
                    ):
                        v_idx = tid + Int32(idx * self.num_threads)
                        if v_idx < Int32(n_vec16):
                            off_b = v_idx * Int32(16)
                            r0, r1, r2, r3 = ld_shared_v4_u32(s_state_addr + off_b)
                            st_global_v4_u32(
                                state_base_addr + slot_byte_base + Int64(off_b),
                                r0,
                                r1,
                                r2,
                                r3,
                            )
                else:
                    if const_expr(self.exact_channels) or c_ok:
                        ch_base = (
                            slot * Int64(self.stride_state_slot)
                            + Int64(ch) * Int64(self.state_capacity)
                        ) * Int64(2)
                        for pos in cutlass.range_constexpr(self.state_length):
                            if const_expr(pos + 1 < self.state_length):
                                sval = hist[pos + 1]
                            else:
                                sval = query[pos + 1 - self.state_length]
                            st_global_u16(
                                state_base_addr + ch_base + Int64(pos * 2), sval
                            )
                        for cand in cutlass.range_constexpr(self.max_speculative):
                            if const_expr(cand + 1 < self.max_q_len):
                                scval = query[cand + 1]
                            else:
                                scval = Uint32(0)
                            st_global_u16(
                                state_base_addr
                                + ch_base
                                + Int64((self.state_length + cand) * 2),
                                scval,
                            )

            # Widen history and query once, compute depthwise conv + SiLU, store outputs.
            hist_f = cute.make_rmem_tensor(
                cute.make_layout((self.state_length,), stride=(1,)), Float32
            )
            for pos in cutlass.range_constexpr(self.state_length):
                hist_f[pos] = _bf16_u16_to_f32(hist[pos])
            query_f = cute.make_rmem_tensor(
                cute.make_layout((self.max_q_len,), stride=(1,)), Float32
            )
            for rel in cutlass.range_constexpr(self.max_q_len):
                query_f[rel] = _bf16_u16_to_f32(query[rel])

            o_row_base = (
                Int64(query_start) * Int64(self.channels) + Int64(ch)
            ) * Int64(2)
            if full_q:
                for rel in cutlass.range_constexpr(self.max_q_len):
                    if const_expr(self.exact_channels) or c_ok:
                        acc = Float32(0.0)
                        for tap in cutlass.range_constexpr(self.kernel_size):
                            dist = (self.kernel_size - 1 - tap) * self.dilation
                            if const_expr(rel >= dist):
                                src_f = query_f[rel - dist]
                            elif const_expr(self.state_length + rel >= dist):
                                src_f = hist_f[self.state_length + rel - dist]
                            else:
                                src_f = Float32(0.0)
                            acc = _fma_rn_f32(src_f, weights[tap], acc)
                        if const_expr(self.has_bias):
                            acc = acc + bias_val
                        if const_expr(self.round_before_silu):
                            acc = _round_bf16_f32(acc)
                        act_u16 = _silu_to_bf16_u16(acc)
                        out_val = cutlass.select_(live, act_u16, Uint32(0))
                        st_global_u16(
                            out_base_addr + o_row_base + Int64(rel * self.channels * 2),
                            out_val,
                        )
            else:
                for rel in cutlass.range_constexpr(self.max_q_len):
                    if Int32(rel) < query_length and (
                        const_expr(self.exact_channels) or c_ok
                    ):
                        acc = Float32(0.0)
                        for tap in cutlass.range_constexpr(self.kernel_size):
                            dist = (self.kernel_size - 1 - tap) * self.dilation
                            if const_expr(rel >= dist):
                                src_f = query_f[rel - dist]
                            elif const_expr(self.state_length + rel >= dist):
                                src_f = hist_f[self.state_length + rel - dist]
                            else:
                                src_f = Float32(0.0)
                            acc = _fma_rn_f32(src_f, weights[tap], acc)
                        if const_expr(self.has_bias):
                            acc = acc + bias_val
                        if const_expr(self.round_before_silu):
                            acc = _round_bf16_f32(acc)
                        act_u16 = _silu_to_bf16_u16(acc)
                        out_val = cutlass.select_(live, act_u16, Uint32(0))
                        st_global_u16(
                            out_base_addr + o_row_base + Int64(rel * self.channels * 2),
                            out_val,
                        )

        # Request 0 zeroes any padded output rows beyond num_tokens.
        if request == Int32(0) and num_tokens < Int32(self.max_tokens):
            tok = num_tokens
            while tok < Int32(self.max_tokens):
                if const_expr(self.exact_channels) or c_ok:
                    st_global_u16(
                        out_base_addr
                        + (Int64(tok) * Int64(self.channels) + Int64(ch)) * Int64(2),
                        Uint32(0),
                    )
                tok += Int32(1)
