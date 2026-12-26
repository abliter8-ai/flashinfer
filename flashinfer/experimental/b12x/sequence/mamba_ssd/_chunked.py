"""Parallel SSD chunk states, state propagation, and tensor-core outputs."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute
from b12x._lib.intrinsics.conversion import pack_f32x2_to_bf16x2
from b12x._lib.intrinsics.memory import (
    ld_global_v4_f32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v4_f32,
    st_shared_u64,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

from ._kernel import (
    Program,
    _Scan,
    _ld_global_cs_v2_u32,
    _ld_global_cs_v4_f32,
    _st_global_cs_v2_u32,
    _st_global_cs_v4_f32,
    bf16x2_to_f32x2,
    split_f32x2_to_bf16x2_pair,
)

CHUNK = 128


def chunk_capacity(q):
    return q.max_tokens // CHUNK + q.max_seqs


def workspace_elements(q):
    return chunk_capacity(q) * (
        q.heads * (q.head_dim * q.dstate + 2 * CHUNK) + q.groups * CHUNK * CHUNK
    )


class _Chunked(_Scan):
    def __init__(self, q, config, *, use_pdl: bool = False):
        super().__init__(q)
        assert self.d in (64, 128) and self.n in (64, 128)
        self.chunks = chunk_capacity(q)
        self.prepare_threads = config.prepare_warps * 32
        self.prepare_column_warps = config.prepare_warps // 4
        self.carry_elements = config.carry_elements
        self.output_rows = config.output_rows
        self.output_threads = self.output_rows * 8
        self.partial_elements = self.chunks * self.h * self.d * self.n
        self.cb_offset = self.partial_elements + self.chunks * self.h * 2 * CHUNK
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def partial_index(self, chunk: Int32, head: Int32, element: Int32):
        return (Int64(chunk) * self.h + Int64(head)) * (self.d * self.n) + Int64(
            element
        )

    @cute.jit
    def locate(self, chunk: Int32, cu: cute.Pointer, ns: cute.Pointer):
        lo, hi = Int32(0), Int32(ns[0])
        while lo + Int32(1) < hi:
            mid = lo + (hi - lo) // Int32(2)
            if Int64(Int32(cu[mid]) // Int32(CHUNK)) + Int64(mid) <= Int64(chunk):
                lo = mid
            else:
                hi = mid
        start = Int32(cu[lo])
        next_start = Int32(cu[lo + Int32(1)])
        local = Int64(chunk) - (Int64(start // Int32(CHUNK)) + Int64(lo))
        tile64 = Int64(start) + local * Int64(CHUNK)
        next64 = Int64(next_start)
        tile = Int32(0)
        end = Int32(0)
        if local >= Int64(0) and tile64 < next64:
            tile = Int32(tile64)
            end = tile + Int32(cutlass.min(next64 - tile64, Int64(CHUNK)))
        return lo, tile, end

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
        work: cute.Pointer,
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
        self.prepare(
            x,
            dt,
            A,
            B,
            bias,
            cu,
            src,
            dst,
            num_seqs,
            num_tokens,
            work,
            token_capacity,
            slot_capacity,
            xs,
            bs,
            dts,
        ).launch(
            grid=(self.chunks, self.h, 1),
            block=(self.prepare_threads, 1, 1),
            stream=stream,
        )
        self.carry(
            state,
            cu,
            src,
            dst,
            fresh,
            num_seqs,
            num_tokens,
            work,
            token_capacity,
            slot_capacity,
            ss,
        ).launch(
            grid=(seq_capacity, self.h, self.d * self.n // (256 * self.carry_elements)),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        self.grouped_cb(
            B,
            C,
            cu,
            src,
            dst,
            num_seqs,
            num_tokens,
            work,
            token_capacity,
            slot_capacity,
            bs,
            cs,
        ).launch(
            grid=(self.chunks, self.g, 1),
            block=(512, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )
        self.output(
            x,
            C,
            D,
            cu,
            src,
            dst,
            num_seqs,
            num_tokens,
            out,
            work,
            token_capacity,
            slot_capacity,
            xs,
            cs,
        ).launch(
            grid=(self.chunks, self.h, CHUNK // self.output_rows),
            block=(self.output_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def prepare(
        self,
        x: cute.Pointer,
        dt: cute.Pointer,
        A: cute.Pointer,
        B: cute.Pointer,
        bias: cute.Pointer,
        cu: cute.Pointer,
        src: cute.Pointer,
        dst: cute.Pointer,
        ns: cute.Pointer,
        nt: cute.Pointer,
        work: cute.Pointer,
        token_capacity: Int32,
        slot_capacity: Int64,
        xs: Int64,
        bs: Int64,
        dts: Int64,
    ):
        chunk, head, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        chunk, head, tid = Int32(chunk), Int32(head), Int32(tid)
        warp, lane = tid // 32, tid % 32
        if ns[0] > 0:
            seq, tile, end = self.locate(chunk, cu, ns)
            if (
                tile >= 0
                and end > tile
                and end <= nt[0]
                and end <= token_capacity
                and src[seq] >= 0
                and src[seq] < slot_capacity
                and dst[seq] >= 0
                and dst[seq] < slot_capacity
            ):
                smem = cutlass.utils.SmemAllocator()
                sb = smem.allocate_tensor(
                    BFloat16, cute.make_layout((self.n * CHUNK,)), byte_alignment=16
                )
                sx = smem.allocate_tensor(
                    BFloat16, cute.make_layout((self.d * CHUNK,)), byte_alignment=16
                )
                factors = smem.allocate_tensor(
                    Float32, cute.make_layout((2 * CHUNK + 4,)), byte_alignment=16
                )
                sb_addr = shared_ptr_to_u32(sb.iterator)
                sx_addr = shared_ptr_to_u32(sx.iterator)

                x_base = Int64(x.toint())
                b_base = Int64(B.toint())
                work_base = Int64(work.toint())
                x_aligned = ((x_base & Int64(15)) == Int64(0)) and (
                    (xs & Int64(7)) == Int64(0)
                )
                b_aligned = ((b_base & Int64(15)) == Int64(0)) and (
                    (bs & Int64(7)) == Int64(0)
                )
                work_aligned_8 = (work_base & Int64(7)) == Int64(0)

                rows = end - tile
                step = Float32(0)
                if tid < rows:
                    step = Float32(
                        dt[(Int64(tile) + Int64(tid)) * dts + Int64(head)]
                    ) + Float32(bias[head])
                    if cutlass.const_expr(self.softplus):
                        if step <= Float32(20):
                            step = cute.math.log1p(
                                cute.math.exp(step, fastmath=True), fastmath=True
                            )
                prefix = Float32(0)
                if tid < CHUNK:
                    delta = step * Float32(A[head])
                    for j in cutlass.range_constexpr(32):
                        dj = cute.arch.shuffle_sync(delta, Int32(j))
                        if lane >= Int32(j):
                            prefix = prefix + dj
                    live_in_warp = cutlass.min(
                        Int32(32), cutlass.max(Int32(0), rows - warp * Int32(32))
                    )
                    last_in_warp = cutlass.max(Int32(0), live_in_warp - Int32(1))
                    warp_total = cute.arch.shuffle_sync(prefix, last_in_warp)
                    if live_in_warp == Int32(0):
                        warp_total = Float32(0)
                    if lane == Int32(31):
                        factors[2 * CHUNK + warp] = warp_total
                cute.arch.sync_threads()
                base = (Int64(chunk) * self.h + Int64(head)) * (
                    2 * CHUNK
                ) + self.partial_elements
                if tid < CHUNK:
                    # Compute warp prefix offsets and chunk total in identical left-to-right
                    # FP32 order so prefix is monotone and total == prefix[last_live] == prefix[127],
                    # and cache b_decay[t] = exp(total - prefix) to avoid dstate-fold redundant exp().
                    w0 = factors[2 * CHUNK + 0]
                    w1 = factors[2 * CHUNK + 1]
                    w2 = factors[2 * CHUNK + 2]
                    w3 = factors[2 * CHUNK + 3]
                    w01 = w0 + w1
                    w012 = w01 + w2
                    total = w012 + w3
                    if warp == Int32(1):
                        prefix = w0 + prefix
                    elif warp == Int32(2):
                        prefix = w01 + prefix
                    elif warp == Int32(3):
                        prefix = w012 + prefix
                    if tid >= rows:
                        prefix = total
                    factors[tid] = step
                    factors[CHUNK + tid] = cute.math.exp(total - prefix, fastmath=True)
                    work[base + Int64(tid)] = step
                    work[base + CHUNK + Int64(tid)] = prefix
                cute.arch.sync_threads()

                group = head // (self.h // self.g)
                n_vecs_per_row: cutlass.Constexpr = self.n // 8
                b_vecs: cutlass.Constexpr = CHUNK * n_vecs_per_row
                b_iters: cutlass.Constexpr = (
                    b_vecs + self.prepare_threads - 1
                ) // self.prepare_threads
                for i in cutlass.range_constexpr(b_iters):
                    vidx = tid + Int32(i * self.prepare_threads)
                    if vidx < Int32(b_vecs):
                        t = vidx // Int32(n_vecs_per_row)
                        n0 = (vidx % Int32(n_vecs_per_row)) * Int32(8)
                        if t < rows:
                            b_step = factors[t]
                            b_decay = factors[CHUNK + t]
                            if b_aligned:
                                w0, w1, w2, w3 = ld_global_v4_u32(
                                    b_base
                                    + (
                                        (Int64(tile) + Int64(t)) * bs
                                        + Int64(group * self.n + n0)
                                    )
                                    * Int64(2)
                                )
                                f0, f1 = bfloat2_to_float2_scaled(w0, b_step)
                                f2, f3 = bfloat2_to_float2_scaled(w1, b_step)
                                f4, f5 = bfloat2_to_float2_scaled(w2, b_step)
                                f6, f7 = bfloat2_to_float2_scaled(w3, b_step)
                                self._store_v4_transposed_bf16(
                                    sb_addr,
                                    n0,
                                    t,
                                    CHUNK,
                                    pack_f32x2_to_bf16x2(f0 * b_decay, f1 * b_decay),
                                    pack_f32x2_to_bf16x2(f2 * b_decay, f3 * b_decay),
                                    pack_f32x2_to_bf16x2(f4 * b_decay, f5 * b_decay),
                                    pack_f32x2_to_bf16x2(f6 * b_decay, f7 * b_decay),
                                )
                            else:
                                for k in cutlass.range_constexpr(8):
                                    val = (
                                        Float32(
                                            B[
                                                (Int64(tile) + Int64(t)) * bs
                                                + Int64(group * self.n + n0 + Int32(k))
                                            ]
                                        )
                                        * b_step
                                    ) * b_decay
                                    sb[self.offset(n0 + Int32(k), t, CHUNK)] = val.to(
                                        BFloat16
                                    )
                        else:
                            self._store_v4_transposed_bf16(
                                sb_addr,
                                n0,
                                t,
                                CHUNK,
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )

                d_vecs_per_row: cutlass.Constexpr = self.d // 8
                x_vecs: cutlass.Constexpr = CHUNK * d_vecs_per_row
                for i in cutlass.range_constexpr(x_vecs // self.prepare_threads):
                    vidx = tid + Int32(i * self.prepare_threads)
                    t = vidx // Int32(d_vecs_per_row)
                    d0 = (vidx % Int32(d_vecs_per_row)) * Int32(8)
                    if t < rows:
                        if x_aligned:
                            w0, w1, w2, w3 = ld_global_v4_u32(
                                x_base
                                + (
                                    (Int64(tile) + Int64(t)) * xs
                                    + Int64(head * self.d + d0)
                                )
                                * Int64(2)
                            )
                            self._store_v4_transposed_bf16(
                                sx_addr, d0, t, CHUNK, w0, w1, w2, w3
                            )
                        else:
                            for k in cutlass.range_constexpr(8):
                                sx[self.offset(d0 + Int32(k), t, CHUNK)] = x[
                                    (Int64(tile) + Int64(t)) * xs
                                    + Int64(head * self.d + d0 + Int32(k))
                                ]
                    else:
                        self._store_v4_transposed_bf16(
                            sx_addr,
                            d0,
                            t,
                            CHUNK,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )

                cute.arch.sync_threads()
                part_head_base = (Int64(chunk) * self.h + Int64(head)) * Int64(
                    self.d * self.n
                )
                for v in cutlass.range_constexpr(self.d // 64):
                    for j in cutlass.range_constexpr(
                        self.n // (8 * self.prepare_column_warps)
                    ):
                        a0, a1, a2, a3 = Float32(0), Float32(0), Float32(0), Float32(0)
                        for k in cutlass.range_constexpr(0, CHUNK, 16):
                            a0, a1, a2, a3 = self.mma(
                                sx,
                                sb,
                                (warp // self.prepare_column_warps) * 16 + v * 64,
                                (warp % self.prepare_column_warps)
                                * (self.n // self.prepare_column_warps)
                                + j * 8,
                                Int32(k),
                                CHUNK,
                                lane,
                                a0,
                                a1,
                                a2,
                                a3,
                            )
                        r_top = (
                            (warp // self.prepare_column_warps) * 16
                            + v * 64
                            + lane // 4
                        )
                        c0 = (
                            (warp % self.prepare_column_warps)
                            * (self.n // self.prepare_column_warps)
                            + j * 8
                            + (lane % 4) * 2
                        )
                        idx_top = part_head_base + Int64(r_top * self.n + c0)
                        idx_bot = part_head_base + Int64(
                            (r_top + Int32(8)) * self.n + c0
                        )
                        if work_aligned_8:
                            st_global_v2_f32(work_base + idx_top * Int64(4), a0, a1)
                            st_global_v2_f32(work_base + idx_bot * Int64(4), a2, a3)
                        else:
                            work[idx_top] = a0
                            work[idx_top + Int64(1)] = a1
                            work[idx_bot] = a2
                            work[idx_bot + Int64(1)] = a3
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def carry(
        self,
        state: cute.Pointer,
        cu: cute.Pointer,
        src: cute.Pointer,
        dst: cute.Pointer,
        fresh: cute.Pointer,
        ns: cute.Pointer,
        nt: cute.Pointer,
        work: cute.Pointer,
        token_capacity: Int32,
        slot_capacity: Int64,
        ss: Int64,
    ):
        seq, head, block = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        seq, head, tid = Int32(seq), Int32(head), Int32(tid)

        valid_seq = Boolean(False)
        start = Int32(0)
        end = Int32(0)
        source = Int64(0)
        destination = Int64(0)
        if seq < ns[0]:
            start, end = Int32(cu[seq]), Int32(cu[seq + 1])
            source, destination = Int64(src[seq]), Int64(dst[seq])
            valid_seq = (
                start >= 0
                and end > start
                and end <= nt[0]
                and end <= token_capacity
                and source >= 0
                and source < slot_capacity
                and destination >= 0
                and destination < slot_capacity
            )

        state_base = Int64(state.toint())
        work_base = Int64(work.toint())

        if cutlass.const_expr(self.carry_elements % 4 == 0):
            v_iters: cutlass.Constexpr = self.carry_elements // 4
            element = Int32(block) * Int32(256 * self.carry_elements) + tid * Int32(4)
            offset = Int64(head) * Int64(self.d * self.n) + Int64(element)
            work_aligned_16 = (work_base & Int64(15)) == Int64(0)
            if cutlass.const_expr(self.state_type is BFloat16):
                state_aligned = ((state_base & Int64(7)) == Int64(0)) and (
                    (ss & Int64(3)) == Int64(0)
                )
            else:
                state_aligned = ((state_base & Int64(15)) == Int64(0)) and (
                    (ss & Int64(3)) == Int64(0)
                )

            acc = cute.make_rmem_tensor((v_iters, 4), Float32)
            acc.fill(0)
            # Overlap initial state[source] HBM prefetch BEFORE waiting on prepare!
            if valid_seq:
                if not fresh[seq]:
                    if cutlass.const_expr(self.state_type is BFloat16):
                        if state_aligned:
                            src_bytes = state_base + (source * ss + offset) * Int64(2)
                            for j in cutlass.range_constexpr(v_iters):
                                w0, w1 = _ld_global_cs_v2_u32(
                                    src_bytes + Int64(j * 1024 * 2)
                                )
                                f0, f1 = bf16x2_to_f32x2(w0)
                                f2, f3 = bf16x2_to_f32x2(w1)
                                acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3] = (
                                    f0,
                                    f1,
                                    f2,
                                    f3,
                                )
                        else:
                            for j in cutlass.range_constexpr(v_iters):
                                for k in cutlass.range_constexpr(4):
                                    acc[j, k] = Float32(
                                        state[
                                            source * ss + offset + Int64(j * 1024 + k)
                                        ]
                                    )
                    else:
                        if state_aligned:
                            src_bytes = state_base + (source * ss + offset) * Int64(4)
                            for j in cutlass.range_constexpr(v_iters):
                                f0, f1, f2, f3 = _ld_global_cs_v4_f32(
                                    src_bytes + Int64(j * 1024 * 4)
                                )
                                acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3] = (
                                    f0,
                                    f1,
                                    f2,
                                    f3,
                                )
                        else:
                            for j in cutlass.range_constexpr(v_iters):
                                for k in cutlass.range_constexpr(4):
                                    acc[j, k] = Float32(
                                        state[
                                            source * ss + offset + Int64(j * 1024 + k)
                                        ]
                                    )

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            if valid_seq:
                first = start // CHUNK + seq
                count = (end - start - Int32(1)) // Int32(CHUNK) + Int32(1)
                upd_cur = cute.make_rmem_tensor((v_iters, 4), Float32)
                upd_nxt = cute.make_rmem_tensor((v_iters, 4), Float32)
                if count > Int32(0):
                    if work_aligned_16:
                        pos0_bytes = work_base + self.partial_index(
                            first, head, element
                        ) * Int64(4)
                        for j in cutlass.range_constexpr(v_iters):
                            u0, u1, u2, u3 = ld_global_v4_f32(
                                pos0_bytes + Int64(j * 1024 * 4)
                            )
                            (
                                upd_cur[j, 0],
                                upd_cur[j, 1],
                                upd_cur[j, 2],
                                upd_cur[j, 3],
                            ) = (u0, u1, u2, u3)
                    else:
                        pos0 = self.partial_index(first, head, element)
                        for j in cutlass.range_constexpr(v_iters):
                            for k in cutlass.range_constexpr(4):
                                upd_cur[j, k] = work[pos0 + Int64(j * 1024 + k)]
                    idx0 = Int64(first) * self.h + Int64(head)
                    decay_cur = cute.math.exp(
                        work[
                            self.partial_elements + idx0 * (2 * CHUNK) + 2 * CHUNK - 1
                        ],
                        fastmath=True,
                    )
                    for i in range(count):
                        pos = self.partial_index(first + i, head, element)
                        decay_nxt = Float32(0)
                        if i + Int32(1) < count:
                            pos_nxt = self.partial_index(
                                first + i + Int32(1), head, element
                            )
                            idx_nxt = Int64(first + i + Int32(1)) * self.h + Int64(head)
                            if work_aligned_16:
                                pos_nxt_bytes = work_base + pos_nxt * Int64(4)
                                for j in cutlass.range_constexpr(v_iters):
                                    u0, u1, u2, u3 = ld_global_v4_f32(
                                        pos_nxt_bytes + Int64(j * 1024 * 4)
                                    )
                                    (
                                        upd_nxt[j, 0],
                                        upd_nxt[j, 1],
                                        upd_nxt[j, 2],
                                        upd_nxt[j, 3],
                                    ) = (u0, u1, u2, u3)
                            else:
                                for j in cutlass.range_constexpr(v_iters):
                                    for k in cutlass.range_constexpr(4):
                                        upd_nxt[j, k] = work[
                                            pos_nxt + Int64(j * 1024 + k)
                                        ]
                            decay_nxt = cute.math.exp(
                                work[
                                    self.partial_elements
                                    + idx_nxt * (2 * CHUNK)
                                    + 2 * CHUNK
                                    - 1
                                ],
                                fastmath=True,
                            )
                        if work_aligned_16:
                            pos_bytes = work_base + pos * Int64(4)
                            for j in cutlass.range_constexpr(v_iters):
                                st_global_v4_f32(
                                    pos_bytes + Int64(j * 1024 * 4),
                                    acc[j, 0],
                                    acc[j, 1],
                                    acc[j, 2],
                                    acc[j, 3],
                                )
                                acc[j, 0] = acc[j, 0] * decay_cur + upd_cur[j, 0]
                                acc[j, 1] = acc[j, 1] * decay_cur + upd_cur[j, 1]
                                acc[j, 2] = acc[j, 2] * decay_cur + upd_cur[j, 2]
                                acc[j, 3] = acc[j, 3] * decay_cur + upd_cur[j, 3]
                        else:
                            for j in cutlass.range_constexpr(v_iters):
                                for k in cutlass.range_constexpr(4):
                                    work[pos + Int64(j * 1024 + k)] = acc[j, k]
                                    acc[j, k] = acc[j, k] * decay_cur + upd_cur[j, k]
                        if i + Int32(1) < count:
                            for j in cutlass.range_constexpr(v_iters):
                                for k in cutlass.range_constexpr(4):
                                    upd_cur[j, k] = upd_nxt[j, k]
                            decay_cur = decay_nxt

                if cutlass.const_expr(self.state_type is BFloat16):
                    if state_aligned:
                        dst_bytes = state_base + (destination * ss + offset) * Int64(2)
                        for j in cutlass.range_constexpr(v_iters):
                            _st_global_cs_v2_u32(
                                dst_bytes + Int64(j * 1024 * 2),
                                pack_f32x2_to_bf16x2(acc[j, 0], acc[j, 1]),
                                pack_f32x2_to_bf16x2(acc[j, 2], acc[j, 3]),
                            )
                    else:
                        for j in cutlass.range_constexpr(v_iters):
                            for k in cutlass.range_constexpr(4):
                                state[
                                    destination * ss + offset + Int64(j * 1024 + k)
                                ] = acc[j, k].to(self.state_type)
                else:
                    if state_aligned:
                        dst_bytes = state_base + (destination * ss + offset) * Int64(4)
                        for j in cutlass.range_constexpr(v_iters):
                            _st_global_cs_v4_f32(
                                dst_bytes + Int64(j * 1024 * 4),
                                acc[j, 0],
                                acc[j, 1],
                                acc[j, 2],
                                acc[j, 3],
                            )
                    else:
                        for j in cutlass.range_constexpr(v_iters):
                            for k in cutlass.range_constexpr(4):
                                state[
                                    destination * ss + offset + Int64(j * 1024 + k)
                                ] = acc[j, k].to(self.state_type)
        else:
            element = Int32(block) * Int32(256 * self.carry_elements) + tid
            offset = Int64(head) * Int64(self.d * self.n) + Int64(element)
            acc = cute.make_rmem_tensor((self.carry_elements,), Float32)
            acc.fill(0)
            if valid_seq:
                if not fresh[seq]:
                    for j in cutlass.range_constexpr(self.carry_elements):
                        acc[j] = Float32(state[source * ss + offset + j * 256])
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if valid_seq:
                first = start // CHUNK + seq
                count = (end - start - Int32(1)) // Int32(CHUNK) + Int32(1)
                for i in range(count):
                    index = Int64(first + i) * self.h + Int64(head)
                    pos = self.partial_index(first + i, head, element)
                    decay = cute.math.exp(
                        work[
                            self.partial_elements + index * (2 * CHUNK) + 2 * CHUNK - 1
                        ],
                        fastmath=True,
                    )
                    update = cute.make_rmem_tensor((self.carry_elements,), Float32)
                    for j in cutlass.range_constexpr(self.carry_elements):
                        update[j] = work[pos + j * 256]
                    for j in cutlass.range_constexpr(self.carry_elements):
                        work[pos + j * 256] = acc[j]
                        acc[j] = acc[j] * decay + update[j]
                for j in cutlass.range_constexpr(self.carry_elements):
                    state[destination * ss + offset + j * 256] = acc[j].to(
                        self.state_type
                    )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def grouped_cb(
        self,
        B: cute.Pointer,
        C: cute.Pointer,
        cu: cute.Pointer,
        src: cute.Pointer,
        dst: cute.Pointer,
        ns: cute.Pointer,
        nt: cute.Pointer,
        work: cute.Pointer,
        token_capacity: Int32,
        slot_capacity: Int64,
        bs: Int64,
        cs: Int64,
    ):
        chunk, group, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        chunk, group, tid = Int32(chunk), Int32(group), Int32(tid)
        warp, lane = tid // 32, tid % 32
        query_warp, value_warp = warp // 2, warp % 2
        if ns[0] > 0:
            seq, tile, end = self.locate(chunk, cu, ns)
            if (
                tile >= 0
                and end > tile
                and end <= nt[0]
                and end <= token_capacity
                and src[seq] >= 0
                and src[seq] < slot_capacity
                and dst[seq] >= 0
                and dst[seq] < slot_capacity
            ):
                smem = cutlass.utils.SmemAllocator()
                sb = smem.allocate_tensor(
                    BFloat16, cute.make_layout((CHUNK * self.n,)), byte_alignment=16
                )
                sc = smem.allocate_tensor(
                    BFloat16, cute.make_layout((CHUNK * self.n,)), byte_alignment=16
                )
                sb_addr = shared_ptr_to_u32(sb.iterator)
                sc_addr = shared_ptr_to_u32(sc.iterator)

                b_base = Int64(B.toint())
                c_base = Int64(C.toint())
                work_base = Int64(work.toint())
                b_aligned = ((b_base & Int64(15)) == Int64(0)) and (
                    (bs & Int64(7)) == Int64(0)
                )
                c_aligned = ((c_base & Int64(15)) == Int64(0)) and (
                    (cs & Int64(7)) == Int64(0)
                )
                work_aligned_8 = (work_base & Int64(7)) == Int64(0)

                rows = end - tile
                n_vecs_per_row: cutlass.Constexpr = self.n // 8
                bc_vecs: cutlass.Constexpr = CHUNK * n_vecs_per_row
                bc_iters: cutlass.Constexpr = (bc_vecs + 511) // 512
                for i in cutlass.range_constexpr(bc_iters):
                    vidx = tid + Int32(i * 512)
                    if vidx < Int32(bc_vecs):
                        t = vidx // Int32(n_vecs_per_row)
                        n0 = (vidx % Int32(n_vecs_per_row)) * Int32(8)
                        smem_off = self.offset(t, n0, self.n) * Int32(2)
                        if t < rows:
                            if b_aligned:
                                b0, b1, b2, b3 = ld_global_v4_u32(
                                    b_base
                                    + (
                                        (Int64(tile) + Int64(t)) * bs
                                        + Int64(group * self.n + n0)
                                    )
                                    * Int64(2)
                                )
                                st_shared_v4_u32(sb_addr + smem_off, b0, b1, b2, b3)
                            else:
                                for k in cutlass.range_constexpr(8):
                                    sb[self.offset(t, n0 + Int32(k), self.n)] = B[
                                        (Int64(tile) + Int64(t)) * bs
                                        + Int64(group * self.n + n0 + Int32(k))
                                    ]
                            if c_aligned:
                                c0, c1, c2, c3 = ld_global_v4_u32(
                                    c_base
                                    + (
                                        (Int64(tile) + Int64(t)) * cs
                                        + Int64(group * self.n + n0)
                                    )
                                    * Int64(2)
                                )
                                st_shared_v4_u32(sc_addr + smem_off, c0, c1, c2, c3)
                            else:
                                for k in cutlass.range_constexpr(8):
                                    sc[self.offset(t, n0 + Int32(k), self.n)] = C[
                                        (Int64(tile) + Int64(t)) * cs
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
                cute.arch.sync_threads()

                base = (
                    self.cb_offset
                    + (Int64(chunk) * self.g + Int64(group)) * CHUNK * CHUNK
                )
                row_tile_end = (query_warp + Int32(1)) * Int32(16)
                for j in cutlass.range_constexpr(CHUNK // 16):
                    col_tile_start = value_warp * Int32(64) + Int32(j * 8)
                    # Output only reads column <= row; skip the 43.75% strictly
                    # upper-triangular 16x8 tiles (zero MMAs and zero HBM writes).
                    if col_tile_start < row_tile_end:
                        a0, a1, a2, a3 = Float32(0), Float32(0), Float32(0), Float32(0)
                        for k in cutlass.range_constexpr(0, self.n, 16):
                            a0, a1, a2, a3 = self.mma(
                                sc,
                                sb,
                                query_warp * 16,
                                col_tile_start,
                                Int32(k),
                                self.n,
                                lane,
                                a0,
                                a1,
                                a2,
                                a3,
                            )
                        row_top = query_warp * Int32(16) + lane // Int32(4)
                        col0 = col_tile_start + (lane % Int32(4)) * Int32(2)
                        idx_top = base + Int64(row_top * CHUNK + col0)
                        idx_bot = base + Int64((row_top + Int32(8)) * CHUNK + col0)
                        if work_aligned_8:
                            st_global_v2_f32(work_base + idx_top * Int64(4), a0, a1)
                            st_global_v2_f32(work_base + idx_bot * Int64(4), a2, a3)
                        else:
                            work[idx_top] = a0
                            work[idx_top + Int64(1)] = a1
                            work[idx_bot] = a2
                            work[idx_bot + Int64(1)] = a3
        if cutlass.const_expr(self.use_pdl):
            # Transitive barrier: ensure carry has flushed all partial states before
            # grouped_cb exits and output consumes both partial states and grouped CB.
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.kernel
    def output(
        self,
        x: cute.Pointer,
        C: cute.Pointer,
        D: cute.Pointer,
        cu: cute.Pointer,
        src: cute.Pointer,
        dst: cute.Pointer,
        ns: cute.Pointer,
        nt: cute.Pointer,
        out: cute.Pointer,
        work: cute.Pointer,
        token_capacity: Int32,
        slot_capacity: Int64,
        xs: Int64,
        cs: Int64,
    ):
        chunk, head, half = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        chunk, head, half, tid = Int32(chunk), Int32(head), Int32(half), Int32(tid)
        warp, lane = tid // 32, tid % 32
        query_warp, value_warp = warp // 4, warp % 4

        smem = cutlass.utils.SmemAllocator()
        sb = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((max(self.d * self.n, self.d * CHUNK),)),
            byte_alignment=16,
        )
        sc = smem.allocate_tensor(
            BFloat16,
            cute.make_layout(
                (max(self.output_rows * self.n, 2 * self.output_rows * CHUNK),)
            ),
            byte_alignment=16,
        )
        score = sc
        factors = smem.allocate_tensor(
            Float32, cute.make_layout((2 * CHUNK,)), byte_alignment=16
        )
        sb_addr = shared_ptr_to_u32(sb.iterator)
        sc_addr = shared_ptr_to_u32(sc.iterator)

        valid_tile = Boolean(False)
        tile = Int32(0)
        end = Int32(0)
        if ns[0] > 0:
            seq, tile, end = self.locate(chunk, cu, ns)
            valid_tile = (
                tile >= 0
                and end - tile > half * Int32(self.output_rows)
                and end <= nt[0]
                and end <= token_capacity
                and src[seq] >= 0
                and src[seq] < slot_capacity
                and dst[seq] >= 0
                and dst[seq] < slot_capacity
            )

        group = head // (self.h // self.g)
        c_base = Int64(C.toint())
        c_aligned = ((c_base & Int64(15)) == Int64(0)) and ((cs & Int64(7)) == Int64(0))

        rows = end - tile
        # Stage C into sc SMEM BEFORE griddepcontrol_wait() (independent of carry/grouped_cb).
        if valid_tile:
            n_vecs_per_row: cutlass.Constexpr = self.n // 8
            c_vecs: cutlass.Constexpr = self.output_rows * n_vecs_per_row
            c_iters: cutlass.Constexpr = (
                c_vecs + self.output_threads - 1
            ) // self.output_threads
            for i in cutlass.range_constexpr(c_iters):
                vidx = tid + Int32(i * self.output_threads)
                if vidx < Int32(c_vecs):
                    t = vidx // Int32(n_vecs_per_row)
                    n0 = (vidx % Int32(n_vecs_per_row)) * Int32(8)
                    smem_off = self.offset(t, n0, self.n) * Int32(2)
                    if half * Int32(self.output_rows) + t < rows:
                        if c_aligned:
                            c0, c1, c2, c3 = ld_global_v4_u32(
                                c_base
                                + (
                                    (
                                        Int64(tile)
                                        + Int64(half * Int32(self.output_rows) + t)
                                    )
                                    * cs
                                    + Int64(group * self.n + n0)
                                )
                                * Int64(2)
                            )
                            st_shared_v4_u32(sc_addr + smem_off, c0, c1, c2, c3)
                        else:
                            for k in cutlass.range_constexpr(8):
                                sc[self.offset(t, n0 + Int32(k), self.n)] = C[
                                    (
                                        Int64(tile)
                                        + Int64(half * Int32(self.output_rows) + t)
                                    )
                                    * cs
                                    + Int64(group * self.n + n0 + Int32(k))
                                ]
                    else:
                        st_shared_v4_u32(
                            sc_addr + smem_off,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if valid_tile:
            x_base = Int64(x.toint())
            out_base = Int64(out.toint())
            work_base = Int64(work.toint())
            x_aligned = ((x_base & Int64(15)) == Int64(0)) and (
                (xs & Int64(7)) == Int64(0)
            )
            out_aligned = (out_base & Int64(3)) == Int64(0)
            work_aligned_16 = (work_base & Int64(15)) == Int64(0)

            index = Int64(chunk) * self.h + Int64(head)
            fbase = self.partial_elements + index * (2 * CHUNK)
            if tid < CHUNK:
                factors[tid], factors[CHUNK + tid] = (
                    work[fbase + Int64(tid)],
                    work[fbase + CHUNK + Int64(tid)],
                )

            # Read chunk state from work ONCE (128-bit v4_f32), write BF16 high to sb
            # and keep BF16 residual in registers -> cuts work state HBM reads in half!
            state_vecs: cutlass.Constexpr = (self.d * self.n) // 4
            state_iters: cutlass.Constexpr = state_vecs // self.output_threads
            low_u64 = cute.make_rmem_tensor((state_iters,), Uint64)
            part_base = self.partial_index(chunk, head, Int32(0))
            for i in cutlass.range_constexpr(state_iters):
                vidx = tid + Int32(i * self.output_threads)
                elem0 = vidx * Int32(4)
                d_row = elem0 // Int32(self.n)
                n0 = elem0 % Int32(self.n)
                v0, v1, v2, v3 = Float32(0), Float32(0), Float32(0), Float32(0)
                if work_aligned_16:
                    v0, v1, v2, v3 = ld_global_v4_f32(
                        work_base + (part_base + Int64(elem0)) * Int64(4)
                    )
                else:
                    v0 = work[part_base + Int64(elem0)]
                    v1 = work[part_base + Int64(elem0 + Int32(1))]
                    v2 = work[part_base + Int64(elem0 + Int32(2))]
                    v3 = work[part_base + Int64(elem0 + Int32(3))]
                hi0, lo0 = split_f32x2_to_bf16x2_pair(v0, v1)
                hi1, lo1 = split_f32x2_to_bf16x2_pair(v2, v3)
                hi_pack = (Uint64(hi1) << Uint64(32)) | Uint64(hi0)
                low_u64[i] = (Uint64(lo1) << Uint64(32)) | Uint64(lo0)
                st_shared_u64(
                    sb_addr + self.offset(d_row, n0, self.n) * Int32(2), hi_pack
                )

            cute.arch.sync_threads()
            acc = cute.make_rmem_tensor((self.d // 32, 4), Float32)
            acc.fill(0)
            for j in cutlass.range_constexpr(self.d // 32):
                a0, a1, a2, a3 = acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3]
                for k in cutlass.range_constexpr(0, self.n, 16):
                    a0, a1, a2, a3 = self.mma(
                        sc,
                        sb,
                        query_warp * 16,
                        value_warp * (self.d // 4) + j * 8,
                        Int32(k),
                        self.n,
                        lane,
                        a0,
                        a1,
                        a2,
                        a3,
                    )
                acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3] = a0, a1, a2, a3
            cute.arch.sync_threads()

            # Stage cached residual BF16 words into sb from registers (zero global reads!).
            for i in cutlass.range_constexpr(state_iters):
                vidx = tid + Int32(i * self.output_threads)
                elem0 = vidx * Int32(4)
                d_row = elem0 // Int32(self.n)
                n0 = elem0 % Int32(self.n)
                st_shared_u64(
                    sb_addr + self.offset(d_row, n0, self.n) * Int32(2), low_u64[i]
                )
            cute.arch.sync_threads()

            for j in cutlass.range_constexpr(self.d // 32):
                a0, a1, a2, a3 = acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3]
                for k in cutlass.range_constexpr(0, self.n, 16):
                    a0, a1, a2, a3 = self.mma(
                        sc,
                        sb,
                        query_warp * 16,
                        value_warp * (self.d // 4) + j * 8,
                        Int32(k),
                        self.n,
                        lane,
                        a0,
                        a1,
                        a2,
                        a3,
                    )
                acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3] = a0, a1, a2, a3
            cute.arch.sync_threads()

            # Hoist decay0 / decay1 out of the j loop (2x-4x fewer exp() calls).
            row_q0 = half * self.output_rows + query_warp * 16 + lane // 4
            decay0 = cute.math.exp(factors[CHUNK + row_q0], fastmath=True)
            decay1 = cute.math.exp(factors[CHUNK + row_q0 + 8], fastmath=True)
            for j in cutlass.range_constexpr(self.d // 32):
                acc[j, 0] *= decay0
                acc[j, 1] *= decay0
                acc[j, 2] *= decay1
                acc[j, 3] *= decay1

            # Vectorized lower-triangular work[cb] load + score high/low staging.
            cb = self.cb_offset + (Int64(chunk) * self.g + Int64(group)) * CHUNK * CHUNK
            cb_vecs: cutlass.Constexpr = (self.output_rows * CHUNK) // 4
            for i in cutlass.range_constexpr(cb_vecs // self.output_threads):
                vidx = tid + Int32(i * self.output_threads)
                elem0 = vidx * Int32(4)
                t = elem0 // Int32(CHUNK)
                col0 = elem0 % Int32(CHUNK)
                row = half * Int32(self.output_rows) + t
                smem_hi_off = self.offset(t, col0, CHUNK) * Int32(2)
                smem_lo_off = self.offset(
                    t + Int32(self.output_rows), col0, CHUNK
                ) * Int32(2)
                if col0 > row:
                    # Strictly upper-triangular: zero global load!
                    st_shared_u64(sc_addr + smem_hi_off, Uint64(0))
                    st_shared_u64(sc_addr + smem_lo_off, Uint64(0))
                else:
                    cb0, cb1, cb2, cb3 = Float32(0), Float32(0), Float32(0), Float32(0)
                    if work_aligned_16:
                        cb0, cb1, cb2, cb3 = ld_global_v4_f32(
                            work_base + (cb + Int64(row * CHUNK + col0)) * Int64(4)
                        )
                    else:
                        cb0 = work[cb + Int64(row * CHUNK + col0)]
                        cb1 = work[cb + Int64(row * CHUNK + col0 + Int32(1))]
                        cb2 = work[cb + Int64(row * CHUNK + col0 + Int32(2))]
                        cb3 = work[cb + Int64(row * CHUNK + col0 + Int32(3))]
                    f_row = factors[CHUNK + row]
                    v0 = (
                        cb0
                        * factors[col0]
                        * cute.math.exp(f_row - factors[CHUNK + col0], fastmath=True)
                    )
                    v1 = Float32(0)
                    if col0 + Int32(1) <= row:
                        v1 = (
                            cb1
                            * factors[col0 + Int32(1)]
                            * cute.math.exp(
                                f_row - factors[CHUNK + col0 + Int32(1)], fastmath=True
                            )
                        )
                    v2 = Float32(0)
                    if col0 + Int32(2) <= row:
                        v2 = (
                            cb2
                            * factors[col0 + Int32(2)]
                            * cute.math.exp(
                                f_row - factors[CHUNK + col0 + Int32(2)], fastmath=True
                            )
                        )
                    v3 = Float32(0)
                    if col0 + Int32(3) <= row:
                        v3 = (
                            cb3
                            * factors[col0 + Int32(3)]
                            * cute.math.exp(
                                f_row - factors[CHUNK + col0 + Int32(3)], fastmath=True
                            )
                        )
                    hi0, lo0 = split_f32x2_to_bf16x2_pair(v0, v1)
                    hi1, lo1 = split_f32x2_to_bf16x2_pair(v2, v3)
                    st_shared_u64(
                        sc_addr + smem_hi_off,
                        (Uint64(hi1) << Uint64(32)) | Uint64(hi0),
                    )
                    st_shared_u64(
                        sc_addr + smem_lo_off,
                        (Uint64(lo1) << Uint64(32)) | Uint64(lo0),
                    )

            # Vectorized 128-bit x load; half == 0 only needs t < output_rows
            # (strictly causal score is zero for t >= (half + 1) * output_rows).
            active_t = (half + Int32(1)) * Int32(self.output_rows)
            d_vecs_per_row: cutlass.Constexpr = self.d // 8
            x_vecs: cutlass.Constexpr = CHUNK * d_vecs_per_row
            for i in cutlass.range_constexpr(x_vecs // self.output_threads):
                vidx = tid + Int32(i * self.output_threads)
                t = vidx // Int32(d_vecs_per_row)
                d0 = (vidx % Int32(d_vecs_per_row)) * Int32(8)
                if t < active_t:
                    if t < rows:
                        if x_aligned:
                            w0, w1, w2, w3 = ld_global_v4_u32(
                                x_base
                                + (
                                    (Int64(tile) + Int64(t)) * xs
                                    + Int64(head * self.d + d0)
                                )
                                * Int64(2)
                            )
                            self._store_v4_transposed_bf16(
                                sb_addr, d0, t, CHUNK, w0, w1, w2, w3
                            )
                        else:
                            for k in cutlass.range_constexpr(8):
                                sb[self.offset(d0 + Int32(k), t, CHUNK)] = x[
                                    (Int64(tile) + Int64(t)) * xs
                                    + Int64(head * self.d + d0 + Int32(k))
                                ]
                    else:
                        self._store_v4_transposed_bf16(
                            sb_addr,
                            d0,
                            t,
                            CHUNK,
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                            Uint32(0),
                        )

            cute.arch.sync_threads()

            # Causal score @ x MMAs: across the 8 16-row tiles x 8 16-col k-tiles,
            # skip 28/64 (43.75%) strictly upper-triangular k-tiles where score is zero.
            k_limit = half * Int32(self.output_rows) + (query_warp + Int32(1)) * Int32(
                16
            )
            d_val = Float32(D[head])
            t_top = (
                half * Int32(self.output_rows)
                + query_warp * Int32(16)
                + lane // Int32(4)
            )
            t_bot = t_top + Int32(8)
            for j in cutlass.range_constexpr(self.d // 32):
                a0, a1, a2, a3 = acc[j, 0], acc[j, 1], acc[j, 2], acc[j, 3]
                for k in cutlass.range_constexpr(0, CHUNK, 16):
                    if Int32(k) < k_limit:
                        a0, a1, a2, a3 = self.mma(
                            score,
                            sb,
                            query_warp * 16,
                            value_warp * (self.d // 4) + j * 8,
                            Int32(k),
                            CHUNK,
                            lane,
                            a0,
                            a1,
                            a2,
                            a3,
                        )
                        a0, a1, a2, a3 = self.mma(
                            score,
                            sb,
                            query_warp * 16 + self.output_rows,
                            value_warp * (self.d // 4) + j * 8,
                            Int32(k),
                            CHUNK,
                            lane,
                            a0,
                            a1,
                            a2,
                            a3,
                        )
                d0 = (
                    value_warp * Int32(self.d // 4)
                    + Int32(j * 8)
                    + (lane % Int32(4)) * Int32(2)
                )
                d1 = d0 + Int32(1)
                if t_top < rows:
                    y0 = a0 + d_val * Float32(sb[self.offset(d0, t_top, CHUNK)])
                    y1 = a1 + d_val * Float32(sb[self.offset(d1, t_top, CHUNK)])
                    out_idx = (Int64(tile) + Int64(t_top)) * Int64(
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
                    y2 = a2 + d_val * Float32(sb[self.offset(d0, t_bot, CHUNK)])
                    y3 = a3 + d_val * Float32(sb[self.offset(d1, t_bot, CHUNK)])
                    out_idx = (Int64(tile) + Int64(t_bot)) * Int64(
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


def _mamba_pdl_context_key(geometry, config_payload, ordinal):
    del geometry, config_payload
    return sm120_consumer_pdl_enabled(
        ordinal, env_var="B12X_MAMBA_SSD_PDL", default=True
    )


@program_cache(context_key=_mamba_pdl_context_key)
def compile_chunked(geometry, config_payload, ordinal):
    from ._tuning import MambaQuery, MambaConfig

    q = MambaQuery(**dict(geometry))
    use_pdl = sm120_consumer_pdl_enabled(
        ordinal, env_var="B12X_MAMBA_SSD_PDL", default=True
    )
    types = (
        BFloat16,
        BFloat16 if q.dt_dtype == "bfloat16" else Float32,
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
        Float32,
    )
    entry = _Chunked(q, MambaConfig(**dict(config_payload)), use_pdl=use_pdl)
    key = (geometry, config_payload, use_pdl)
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
            compile_spec=KernelCompileSpec.from_key(
                "sequence.mamba_ssd.chunked", 4, key
            ),
        )
    return attach_programs(Program(raw, types), raw)
