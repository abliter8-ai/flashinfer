"""SM120 CuTe-DSL kernels for Gated DeltaProduct (GDP) decode and speculative recovery.

Provides three compiled kernels over ``[slot, head, 64, 128]`` FP32 recurrent state:

- ``_GdpDecodeKernel``: packed single-token decode (in-place state update) and
  multi-token speculative verification (read-only state plus per-token FP32
  ``delta_cache``, normalized ``k_cache``, and ``decay_cache`` records).
- ``_GdpCommitKernel``: single-layer replay of accepted verification records
  into the destination state slot, bitwise identical to running only the
  accepted prefix of single-token decodes.
- ``_GdpMultiLayerCommitKernel``: multi-layer replay committing all GDP layers
  in one launch using device base-address and slot-stride tables.
"""

from __future__ import annotations

from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.atomics import ld_shared_v4_f32, st_shared_v4_f32
from b12x._lib.intrinsics.memory import (
    ld_global_v2_u32,
    shared_ptr_to_u32,
    st_global_v4_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from ._tuning import KEY_HEAD_DIM, VALUE_HEAD_DIM

_KEY_LANES = 8
_KEYS_PER_THREAD = KEY_HEAD_DIM // _KEY_LANES

_DECODE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_COMMIT_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_MULTI_COMMIT_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_DECODE_CACHE)
register_program_cache(_COMMIT_CACHE)
register_program_cache(_MULTI_COMMIT_CACHE)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack two packed BF16 values from a Uint32 to exact Float32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{\n"
        ".reg .b32 r_lo, r_hi;\n"
        "shl.b32 r_lo, $2, 16;\n"
        "and.b32 r_hi, $2, 0xffff0000;\n"
        "mov.b32 $0, r_lo;\n"
        "mov.b32 $1, r_hi;\n"
        "}",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo = llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)
    hi = llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    return Float32(lo), Float32(hi)


def _numeric_type(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float32:
        return Float32
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    raise TypeError(f"unsupported GDP decode dtype {dtype}")


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


@dsl_user_op
def _ld_global_cs_v4_f32(
    addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32, Float32, Float32]:
    """Coherent 128-bit cache-streaming (evict-first) global load for recurrent state."""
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
    """Coherent 128-bit cache-streaming (evict-first) global store for recurrent state."""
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


class _GdpDecodeKernel:
    """Packed GDP decode and speculative-verify recurrence kernel."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        max_width: int,
        block_v: int,
        qk_l2norm: bool,
        fused_gate: bool,
        recover_speculative_state: bool,
        null_state_index: int | None,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.max_width = int(max_width)
        self.block_v = int(block_v)
        self.tiles_v = VALUE_HEAD_DIM // self.block_v
        self.threads = self.block_v * _KEY_LANES
        self.warps = self.threads // 32
        self.qk_l2norm = bool(qk_l2norm)
        self.fused_gate = bool(fused_gate)
        self.recover_speculative_state = bool(recover_speculative_state)
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)

    @cute.jit
    def _is_null(self, slot: Int64) -> Boolean:
        result = slot < Int64(0)
        if cutlass.const_expr(self.has_null):
            result = result | (slot == Int64(self.null_state_index))
        return result

    @cute.jit
    def _load_state_row(
        self,
        state_ptr: cute.Pointer,
        state_base_bytes: Int64,
        state_base_elem: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state_reg,
    ):
        if state_aligned:
            row_bytes = state_base_bytes + state_base_elem * Int64(4)
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                v0, v1, v2, v3 = _ld_global_cs_v4_f32(
                    row_bytes + col0.to(Int64) * Int64(4)
                )
                state_reg[chunk * 4 + 0] = v0
                state_reg[chunk * 4 + 1] = v1
                state_reg[chunk * 4 + 2] = v2
                state_reg[chunk * 4 + 3] = v3
        else:
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                for e in cutlass.range_constexpr(4):
                    state_reg[chunk * 4 + e] = Float32(
                        state_ptr[state_base_elem + (col0 + Int32(e)).to(Int64)]
                    )

    @cute.jit
    def _store_state_row(
        self,
        state_ptr: cute.Pointer,
        state_base_bytes: Int64,
        state_base_elem: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state_reg,
    ):
        if state_aligned:
            row_bytes = state_base_bytes + state_base_elem * Int64(4)
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                _st_global_cs_v4_f32(
                    row_bytes + col0.to(Int64) * Int64(4),
                    state_reg[chunk * 4 + 0],
                    state_reg[chunk * 4 + 1],
                    state_reg[chunk * 4 + 2],
                    state_reg[chunk * 4 + 3],
                )
        else:
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                for e in cutlass.range_constexpr(4):
                    state_ptr[state_base_elem + (col0 + Int32(e)).to(Int64)] = (
                        state_reg[chunk * 4 + e]
                    )

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        recurrent_state: cute.Pointer,
        query_start_loc: cute.Pointer,
        state_indices: cute.Pointer,
        final_state_indices: cute.Pointer,
        num_seqs: cute.Pointer,
        output: cute.Pointer,
        delta_cache: cute.Pointer,
        k_cache: cute.Pointer,
        decay_cache: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        v_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        out_tok_stride: Int64,
        state_slot_stride: Int64,
        src_idx_stride: Int64,
        dst_idx_stride: Int64,
        delta_row_stride: Int64,
        k_cache_row_stride: Int64,
        decay_row_stride: Int64,
        seq_capacity: Int32,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            recurrent_state,
            query_start_loc,
            state_indices,
            final_state_indices,
            num_seqs,
            output,
            delta_cache,
            k_cache,
            decay_cache,
            q_tok_stride,
            k_tok_stride,
            v_tok_stride,
            a_tok_stride,
            b_tok_stride,
            out_tok_stride,
            state_slot_stride,
            src_idx_stride,
            dst_idx_stride,
            delta_row_stride,
            k_cache_row_stride,
            decay_row_stride,
            seq_capacity,
            scale,
            eps,
            has_lower_bound,
            decay_lower_bound,
        ).launch(
            grid=(seq_capacity * Int32(self.heads) * Int32(self.tiles_v), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        recurrent_state: cute.Pointer,
        query_start_loc: cute.Pointer,
        state_indices: cute.Pointer,
        final_state_indices: cute.Pointer,
        num_seqs: cute.Pointer,
        output: cute.Pointer,
        delta_cache: cute.Pointer,
        k_cache: cute.Pointer,
        decay_cache: cute.Pointer,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        v_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        out_tok_stride: Int64,
        state_slot_stride: Int64,
        src_idx_stride: Int64,
        dst_idx_stride: Int64,
        delta_row_stride: Int64,
        k_cache_row_stride: Int64,
        decay_row_stride: Int64,
        seq_capacity: Int32,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
    ):
        work_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        work_idx = Int32(work_idx)
        tile = work_idx % Int32(self.tiles_v)
        req_head = work_idx // Int32(self.tiles_v)
        tid = Int32(tid)
        request = req_head // Int32(self.heads)
        head = req_head % Int32(self.heads)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        key_lane = tid % Int32(_KEY_LANES)
        row_leader = lane - key_lane
        row = tile * Int32(self.block_v) + tid // Int32(_KEY_LANES)

        live_seqs = cutlass.max(
            Int32(0), cutlass.min(Int32(num_seqs[Int32(0)]), seq_capacity)
        )
        if request < live_seqs:
            start = Int32(query_start_loc[request])
            end = Int32(query_start_loc[request + Int32(1)])
            count = cutlass.max(
                Int32(0), cutlass.min(end - start, Int32(self.max_width))
            )
            src_slot = Int64(state_indices[request.to(Int64) * src_idx_stride])
            if self._is_null(src_slot):
                if key_lane == Int32(0):
                    for pos in cutlass.range_constexpr(self.max_width):
                        if Int32(pos) < count:
                            tok = (start + Int32(pos)).to(Int64)
                            out_off = (
                                tok * out_tok_stride
                                + head.to(Int64) * Int64(VALUE_HEAD_DIM)
                                + row.to(Int64)
                            )
                            output[out_off] = BFloat16(0.0)
            else:
                state_base_bytes = Int64(recurrent_state.toint())
                state_aligned = ((state_base_bytes & Int64(15)) == Int64(0)) & (
                    (state_slot_stride & Int64(3)) == Int64(0)
                )
                q_base_bytes = Int64(q.toint())
                q_aligned = ((q_base_bytes & Int64(7)) == Int64(0)) & (
                    (q_tok_stride & Int64(3)) == Int64(0)
                )
                k_base_bytes = Int64(k.toint())
                k_aligned = ((k_base_bytes & Int64(7)) == Int64(0)) & (
                    (k_tok_stride & Int64(3)) == Int64(0)
                )
                k_cache_base_bytes = Int64(k_cache.toint())
                k_cache_aligned = ((k_cache_base_bytes & Int64(15)) == Int64(0)) & (
                    (k_cache_row_stride & Int64(3)) == Int64(0)
                )

                head_row_off = head.to(Int64) * Int64(
                    VALUE_HEAD_DIM * KEY_HEAD_DIM
                ) + row.to(Int64) * Int64(KEY_HEAD_DIM)
                state_reg = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
                self._load_state_row(
                    recurrent_state,
                    state_base_bytes,
                    src_slot * state_slot_stride + head_row_off,
                    key_lane,
                    state_aligned,
                    state_reg,
                )

                # Preload V scalars for every token and Householder step into
                # registers of each row leader before the single CTA barrier.
                v_vals = cute.make_rmem_tensor(
                    (self.max_width * self.num_householder,), Float32
                )
                for pos in cutlass.range_constexpr(self.max_width):
                    for h in cutlass.range_constexpr(self.num_householder):
                        v_vals[pos * self.num_householder + h] = Float32(0.0)
                        if (key_lane == Int32(0)) & (Int32(pos) < count):
                            tok = (start + Int32(pos)).to(Int64)
                            v_off = (
                                tok * v_tok_stride
                                + (head * Int32(self.num_householder) + Int32(h)).to(
                                    Int64
                                )
                                * Int64(VALUE_HEAD_DIM)
                                + row.to(Int64)
                            )
                            v_vals[pos * self.num_householder + h] = Float32(v[v_off])

                allocator = cutlass.memory.SmemAllocator()
                s_q = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (self.max_width * KEY_HEAD_DIM,), stride=(1,)
                    ),
                    byte_alignment=16,
                )
                s_k = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (self.max_width * self.num_householder * KEY_HEAD_DIM,),
                        stride=(1,),
                    ),
                    byte_alignment=16,
                )
                s_alpha = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((self.max_width,), stride=(1,)),
                    byte_alignment=16,
                )
                s_beta = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout(
                        (self.max_width * self.num_householder,), stride=(1,)
                    ),
                    byte_alignment=16,
                )
                s_q_addr = shared_ptr_to_u32(s_q.iterator)
                s_k_addr = shared_ptr_to_u32(s_k.iterator)

                # Stage and L2-normalize all window Q and K vectors in parallel across warps.
                vecs_per_tok = 1 + self.num_householder
                total_vecs = self.max_width * vecs_per_tok
                vec_steps = (total_vecs + self.warps - 1) // self.warps
                col0 = lane * Int32(4)
                for step in cutlass.range_constexpr(vec_steps):
                    vec = warp + Int32(step * self.warps)
                    if vec < Int32(total_vecs):
                        pos = vec // Int32(vecs_per_tok)
                        kind = vec % Int32(vecs_per_tok)
                        if pos < count:
                            tok = (start + pos).to(Int64)
                            x0, x1, x2, x3 = (
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            if kind == Int32(0):
                                q_off = (
                                    tok * q_tok_stride
                                    + head.to(Int64) * Int64(KEY_HEAD_DIM)
                                    + col0.to(Int64)
                                )
                                if q_aligned:
                                    lo, hi = ld_global_v2_u32(
                                        q_base_bytes + q_off * Int64(2)
                                    )
                                    x0, x1 = _bf16x2_to_f32x2(lo)
                                    x2, x3 = _bf16x2_to_f32x2(hi)
                                else:
                                    x0 = Float32(q[q_off + Int64(0)])
                                    x1 = Float32(q[q_off + Int64(1)])
                                    x2 = Float32(q[q_off + Int64(2)])
                                    x3 = Float32(q[q_off + Int64(3)])
                                factor = scale
                                if cutlass.const_expr(self.qk_l2norm):
                                    sq = warp_reduce(
                                        x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, _add
                                    )
                                    factor = (
                                        cute.math.rsqrt(sq + eps, fastmath=False)
                                        * scale
                                    )
                                st_shared_v4_f32(
                                    s_q_addr
                                    + (pos * Int32(KEY_HEAD_DIM) + col0) * Int32(4),
                                    x0 * factor,
                                    x1 * factor,
                                    x2 * factor,
                                    x3 * factor,
                                )
                            else:
                                h = kind - Int32(1)
                                k_off = (
                                    tok * k_tok_stride
                                    + (head * Int32(self.num_householder) + h).to(Int64)
                                    * Int64(KEY_HEAD_DIM)
                                    + col0.to(Int64)
                                )
                                if k_aligned:
                                    lo, hi = ld_global_v2_u32(
                                        k_base_bytes + k_off * Int64(2)
                                    )
                                    x0, x1 = _bf16x2_to_f32x2(lo)
                                    x2, x3 = _bf16x2_to_f32x2(hi)
                                else:
                                    x0 = Float32(k[k_off + Int64(0)])
                                    x1 = Float32(k[k_off + Int64(1)])
                                    x2 = Float32(k[k_off + Int64(2)])
                                    x3 = Float32(k[k_off + Int64(3)])
                                factor = Float32(1.0)
                                if cutlass.const_expr(self.qk_l2norm):
                                    sq = warp_reduce(
                                        x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, _add
                                    )
                                    factor = cute.math.rsqrt(sq + eps, fastmath=False)
                                y0, y1, y2, y3 = (
                                    x0 * factor,
                                    x1 * factor,
                                    x2 * factor,
                                    x3 * factor,
                                )
                                kh_idx = pos * Int32(self.num_householder) + h
                                st_shared_v4_f32(
                                    s_k_addr
                                    + (kh_idx * Int32(KEY_HEAD_DIM) + col0) * Int32(4),
                                    y0,
                                    y1,
                                    y2,
                                    y3,
                                )
                                if cutlass.const_expr(self.recover_speculative_state):
                                    if tile == Int32(0):
                                        kc_off = request.to(
                                            Int64
                                        ) * k_cache_row_stride + (
                                            (
                                                (head * Int32(self.max_width) + pos)
                                                * Int32(self.num_householder)
                                                + h
                                            )
                                            * Int32(KEY_HEAD_DIM)
                                            + col0
                                        ).to(Int64)
                                        if k_cache_aligned:
                                            st_global_v4_f32(
                                                k_cache_base_bytes + kc_off * Int64(4),
                                                y0,
                                                y1,
                                                y2,
                                                y3,
                                            )
                                        else:
                                            k_cache[kc_off + Int64(0)] = y0
                                            k_cache[kc_off + Int64(1)] = y1
                                            k_cache[kc_off + Int64(2)] = y2
                                            k_cache[kc_off + Int64(3)] = y3

                # Compute FP32 decays (alpha) and strictly FP32 update gates (beta).
                if tid < Int32(self.max_width):
                    pos = tid
                    alpha_val = Float32(1.0)
                    if pos < count:
                        tok = (start + pos).to(Int64)
                        g_val = Float32(a[tok * a_tok_stride + head.to(Int64)])
                        if cutlass.const_expr(self.fused_gate):
                            rate = cute.math.exp(Float32(A_log[head]), fastmath=False)
                            bias = Float32(dt_bias[head])
                            x = g_val + bias
                            sp = x
                            if x <= Float32(20.0):
                                sp = cute.math.log1p(
                                    cute.math.exp(x, fastmath=False), fastmath=False
                                )
                            g_val = -rate * sp
                        if has_lower_bound != Int32(0):
                            g_val = cutlass.max(g_val, decay_lower_bound)
                        alpha_val = cute.math.exp(g_val, fastmath=False)
                    s_alpha[pos] = alpha_val
                    if cutlass.const_expr(self.recover_speculative_state):
                        if (tile == Int32(0)) & (pos < count):
                            dc_off = request.to(Int64) * decay_row_stride + (
                                head * Int32(self.max_width) + pos
                            ).to(Int64)
                            decay_cache[dc_off] = alpha_val

                total_betas = self.max_width * self.num_householder
                if tid < Int32(total_betas):
                    pos = tid // Int32(self.num_householder)
                    h = tid % Int32(self.num_householder)
                    beta_val = Float32(0.0)
                    if pos < count:
                        tok = (start + pos).to(Int64)
                        b_off = tok * b_tok_stride + (
                            head * Int32(self.num_householder) + h
                        ).to(Int64)
                        raw_b = Float32(b[b_off])
                        if cutlass.const_expr(self.fused_gate):
                            beta_val = Float32(1.0) / (
                                Float32(1.0) + cute.math.exp(-raw_b, fastmath=False)
                            )
                        else:
                            beta_val = raw_b
                    s_beta[tid] = beta_val

                cute.arch.sync_threads()

                # Recurrence over the window: strictly register + SMEM arithmetic.
                k_reg = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
                for pos in cutlass.range_constexpr(self.max_width):
                    if Int32(pos) < count:
                        alpha = Float32(s_alpha[Int32(pos)])
                        for j in cutlass.range_constexpr(_KEYS_PER_THREAD):
                            state_reg[j] = state_reg[j] * alpha
                        for h in cutlass.range_constexpr(self.num_householder):
                            kh_idx = pos * self.num_householder + h
                            beta_h = Float32(s_beta[Int32(kh_idx)])
                            v_h = Float32(
                                cute.arch.shuffle_sync(v_vals[kh_idx], row_leader)
                            )
                            dot = Float32(0.0)
                            k_row_addr = s_k_addr + Int32(kh_idx * KEY_HEAD_DIM * 4)
                            for chunk in cutlass.range_constexpr(4):
                                col_off = (
                                    key_lane * Int32(4) + Int32(chunk * 32)
                                ) * Int32(4)
                                k0, k1, k2, k3 = ld_shared_v4_f32(k_row_addr + col_off)
                                k_reg[chunk * 4 + 0] = k0
                                k_reg[chunk * 4 + 1] = k1
                                k_reg[chunk * 4 + 2] = k2
                                k_reg[chunk * 4 + 3] = k3
                                dot += state_reg[chunk * 4 + 0] * k0
                                dot += state_reg[chunk * 4 + 1] * k1
                                dot += state_reg[chunk * 4 + 2] * k2
                                dot += state_reg[chunk * 4 + 3] * k3
                            dot = warp_reduce(dot, _add, _KEY_LANES)
                            delta = (v_h - dot) * beta_h
                            for j in cutlass.range_constexpr(_KEYS_PER_THREAD):
                                state_reg[j] = state_reg[j] + delta * k_reg[j]
                            if cutlass.const_expr(self.recover_speculative_state):
                                if key_lane == Int32(0):
                                    d_off = request.to(Int64) * delta_row_stride + (
                                        (
                                            (head * Int32(self.max_width) + Int32(pos))
                                            * Int32(self.num_householder)
                                            + Int32(h)
                                        )
                                        * Int32(VALUE_HEAD_DIM)
                                        + row
                                    ).to(Int64)
                                    delta_cache[d_off] = delta
                        decoded = Float32(0.0)
                        q_row_addr = s_q_addr + Int32(pos * KEY_HEAD_DIM * 4)
                        for chunk in cutlass.range_constexpr(4):
                            col_off = (key_lane * Int32(4) + Int32(chunk * 32)) * Int32(
                                4
                            )
                            q0, q1, q2, q3 = ld_shared_v4_f32(q_row_addr + col_off)
                            decoded += state_reg[chunk * 4 + 0] * q0
                            decoded += state_reg[chunk * 4 + 1] * q1
                            decoded += state_reg[chunk * 4 + 2] * q2
                            decoded += state_reg[chunk * 4 + 3] * q3
                        decoded = warp_reduce(decoded, _add, _KEY_LANES)
                        if key_lane == Int32(0):
                            tok = (start + Int32(pos)).to(Int64)
                            out_off = (
                                tok * out_tok_stride
                                + head.to(Int64) * Int64(VALUE_HEAD_DIM)
                                + row.to(Int64)
                            )
                            output[out_off] = BFloat16(decoded)

                if cutlass.const_expr(not self.recover_speculative_state):
                    dst_slot = Int64(
                        final_state_indices[request.to(Int64) * dst_idx_stride]
                    )
                    if not self._is_null(dst_slot):
                        self._store_state_row(
                            recurrent_state,
                            state_base_bytes,
                            dst_slot * state_slot_stride + head_row_off,
                            key_lane,
                            state_aligned,
                            state_reg,
                        )


class _GdpCommitKernel:
    """Single-layer commit replaying accepted verification records into FP32 state."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        max_width: int,
        block_v: int,
        null_state_index: int | None,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.max_width = int(max_width)
        self.block_v = int(block_v)
        self.tiles_v = VALUE_HEAD_DIM // self.block_v
        self.threads = self.block_v * _KEY_LANES
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)

    @cute.jit
    def _is_null(self, slot: Int64) -> Boolean:
        result = slot < Int64(0)
        if cutlass.const_expr(self.has_null):
            result = result | (slot == Int64(self.null_state_index))
        return result

    @cute.jit
    def _load_state_row(
        self,
        state_ptr: cute.Pointer,
        state_base_bytes: Int64,
        state_base_elem: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state_reg,
    ):
        if state_aligned:
            row_bytes = state_base_bytes + state_base_elem * Int64(4)
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                v0, v1, v2, v3 = _ld_global_cs_v4_f32(
                    row_bytes + col0.to(Int64) * Int64(4)
                )
                state_reg[chunk * 4 + 0] = v0
                state_reg[chunk * 4 + 1] = v1
                state_reg[chunk * 4 + 2] = v2
                state_reg[chunk * 4 + 3] = v3
        else:
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                for e in cutlass.range_constexpr(4):
                    state_reg[chunk * 4 + e] = Float32(
                        state_ptr[state_base_elem + (col0 + Int32(e)).to(Int64)]
                    )

    @cute.jit
    def _store_state_row(
        self,
        state_ptr: cute.Pointer,
        state_base_bytes: Int64,
        state_base_elem: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state_reg,
    ):
        if state_aligned:
            row_bytes = state_base_bytes + state_base_elem * Int64(4)
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                _st_global_cs_v4_f32(
                    row_bytes + col0.to(Int64) * Int64(4),
                    state_reg[chunk * 4 + 0],
                    state_reg[chunk * 4 + 1],
                    state_reg[chunk * 4 + 2],
                    state_reg[chunk * 4 + 3],
                )
        else:
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                for e in cutlass.range_constexpr(4):
                    state_ptr[state_base_elem + (col0 + Int32(e)).to(Int64)] = (
                        state_reg[chunk * 4 + e]
                    )

    @cute.jit
    def __call__(
        self,
        recurrent_state: cute.Pointer,
        delta_cache: cute.Pointer,
        k_cache: cute.Pointer,
        decay_cache: cute.Pointer,
        source_indices: cute.Pointer,
        final_indices: cute.Pointer,
        accepted_lens: cute.Pointer,
        boundary_indices: cute.Pointer,
        boundary_lens: cute.Pointer,
        num_seqs: cute.Pointer,
        state_slot_stride: Int64,
        delta_row_stride: Int64,
        k_cache_row_stride: Int64,
        decay_row_stride: Int64,
        src_idx_stride: Int64,
        dst_idx_stride: Int64,
        bnd_idx_stride: Int64,
        has_boundary: Int32,
        batch: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            recurrent_state,
            delta_cache,
            k_cache,
            decay_cache,
            source_indices,
            final_indices,
            accepted_lens,
            boundary_indices,
            boundary_lens,
            num_seqs,
            state_slot_stride,
            delta_row_stride,
            k_cache_row_stride,
            decay_row_stride,
            src_idx_stride,
            dst_idx_stride,
            bnd_idx_stride,
            has_boundary,
            batch,
        ).launch(
            grid=(batch * Int32(self.heads) * Int32(self.tiles_v), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        recurrent_state: cute.Pointer,
        delta_cache: cute.Pointer,
        k_cache: cute.Pointer,
        decay_cache: cute.Pointer,
        source_indices: cute.Pointer,
        final_indices: cute.Pointer,
        accepted_lens: cute.Pointer,
        boundary_indices: cute.Pointer,
        boundary_lens: cute.Pointer,
        num_seqs: cute.Pointer,
        state_slot_stride: Int64,
        delta_row_stride: Int64,
        k_cache_row_stride: Int64,
        decay_row_stride: Int64,
        src_idx_stride: Int64,
        dst_idx_stride: Int64,
        bnd_idx_stride: Int64,
        has_boundary: Int32,
        batch: Int32,
    ):
        work_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        work_idx, tid = Int32(work_idx), Int32(tid)
        tile = work_idx % Int32(self.tiles_v)
        req_head = work_idx // Int32(self.tiles_v)
        request = req_head // Int32(self.heads)
        head = req_head % Int32(self.heads)
        lane = tid % Int32(32)
        key_lane = tid % Int32(_KEY_LANES)
        row_leader = lane - key_lane
        row = tile * Int32(self.block_v) + tid // Int32(_KEY_LANES)

        live_seqs = cutlass.max(Int32(0), cutlass.min(Int32(num_seqs[Int32(0)]), batch))
        if request < live_seqs:
            src_slot = Int64(source_indices[request.to(Int64) * src_idx_stride])
            dst_slot = Int64(final_indices[request.to(Int64) * dst_idx_stride])
            acc_len = Int32(accepted_lens[request])
            steps = cutlass.max(Int32(0), cutlass.min(acc_len, Int32(self.max_width)))
            if (not self._is_null(src_slot)) & (not self._is_null(dst_slot)):
                if (steps > Int32(0)) | (dst_slot != src_slot):
                    state_base_bytes = Int64(recurrent_state.toint())
                    state_aligned = ((state_base_bytes & Int64(15)) == Int64(0)) & (
                        (state_slot_stride & Int64(3)) == Int64(0)
                    )
                    head_row_off = head.to(Int64) * Int64(
                        VALUE_HEAD_DIM * KEY_HEAD_DIM
                    ) + row.to(Int64) * Int64(KEY_HEAD_DIM)
                    state_reg = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
                    self._load_state_row(
                        recurrent_state,
                        state_base_bytes,
                        src_slot * state_slot_stride + head_row_off,
                        key_lane,
                        state_aligned,
                        state_reg,
                    )
                    if steps > Int32(0):
                        allocator = cutlass.memory.SmemAllocator()
                        s_k = allocator.allocate_tensor(
                            element_type=Float32,
                            layout=cute.make_layout(
                                (self.num_householder * KEY_HEAD_DIM,), stride=(1,)
                            ),
                            byte_alignment=16,
                        )
                        s_k_addr = shared_ptr_to_u32(s_k.iterator)
                        bnd_slot = Int64(-1)
                        bnd_len = Int32(0)
                        if has_boundary != Int32(0):
                            bnd_slot = Int64(
                                boundary_indices[request.to(Int64) * bnd_idx_stride]
                            )
                            bnd_len = Int32(boundary_lens[request])
                        k_reg = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
                        k_elems = self.num_householder * KEY_HEAD_DIM
                        for pos in cutlass.range(steps, unroll=1):
                            alpha = Float32(
                                decay_cache[
                                    request.to(Int64) * decay_row_stride
                                    + (head * Int32(self.max_width) + pos).to(Int64)
                                ]
                            )
                            k_tok_base = request.to(Int64) * k_cache_row_stride + (
                                (head * Int32(self.max_width) + pos)
                                * Int32(self.num_householder)
                                * Int32(KEY_HEAD_DIM)
                            ).to(Int64)
                            elem = tid
                            while elem < Int32(k_elems):
                                s_k[elem] = Float32(
                                    k_cache[k_tok_base + elem.to(Int64)]
                                )
                                elem += Int32(self.threads)
                            cute.arch.sync_threads()
                            for j in cutlass.range_constexpr(_KEYS_PER_THREAD):
                                state_reg[j] = state_reg[j] * alpha
                            for h in cutlass.range_constexpr(self.num_householder):
                                delta = Float32(0.0)
                                if key_lane == Int32(0):
                                    d_off = request.to(Int64) * delta_row_stride + (
                                        (
                                            (head * Int32(self.max_width) + pos)
                                            * Int32(self.num_householder)
                                            + Int32(h)
                                        )
                                        * Int32(VALUE_HEAD_DIM)
                                        + row
                                    ).to(Int64)
                                    delta = Float32(delta_cache[d_off])
                                delta = Float32(
                                    cute.arch.shuffle_sync(delta, row_leader)
                                )
                                k_row_addr = s_k_addr + Int32(h * KEY_HEAD_DIM * 4)
                                for chunk in cutlass.range_constexpr(4):
                                    col_off = (
                                        key_lane * Int32(4) + Int32(chunk * 32)
                                    ) * Int32(4)
                                    k0, k1, k2, k3 = ld_shared_v4_f32(
                                        k_row_addr + col_off
                                    )
                                    k_reg[chunk * 4 + 0] = k0
                                    k_reg[chunk * 4 + 1] = k1
                                    k_reg[chunk * 4 + 2] = k2
                                    k_reg[chunk * 4 + 3] = k3
                                for j in cutlass.range_constexpr(_KEYS_PER_THREAD):
                                    state_reg[j] = state_reg[j] + delta * k_reg[j]
                            if (
                                (has_boundary != Int32(0))
                                & (not self._is_null(bnd_slot))
                                & (pos + Int32(1) == bnd_len)
                            ):
                                self._store_state_row(
                                    recurrent_state,
                                    state_base_bytes,
                                    bnd_slot * state_slot_stride + head_row_off,
                                    key_lane,
                                    state_aligned,
                                    state_reg,
                                )
                            cute.arch.sync_threads()
                    self._store_state_row(
                        recurrent_state,
                        state_base_bytes,
                        dst_slot * state_slot_stride + head_row_off,
                        key_lane,
                        state_aligned,
                        state_reg,
                    )


class _GdpMultiLayerCommitKernel:
    """Multi-layer commit replaying accepted verification records across all GDP layers."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        max_width: int,
        block_v: int,
        null_state_index: int | None,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        self.max_width = int(max_width)
        self.block_v = int(block_v)
        self.tiles_v = VALUE_HEAD_DIM // self.block_v
        self.threads = self.block_v * _KEY_LANES
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)

    @cute.jit
    def _is_null(self, slot: Int64) -> Boolean:
        result = slot < Int64(0)
        if cutlass.const_expr(self.has_null):
            result = result | (slot == Int64(self.null_state_index))
        return result

    @cute.jit
    def _load_state_row(
        self,
        state_ptr: cute.Pointer,
        state_base_bytes: Int64,
        state_base_elem: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state_reg,
    ):
        if state_aligned:
            row_bytes = state_base_bytes + state_base_elem * Int64(4)
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                v0, v1, v2, v3 = _ld_global_cs_v4_f32(
                    row_bytes + col0.to(Int64) * Int64(4)
                )
                state_reg[chunk * 4 + 0] = v0
                state_reg[chunk * 4 + 1] = v1
                state_reg[chunk * 4 + 2] = v2
                state_reg[chunk * 4 + 3] = v3
        else:
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                for e in cutlass.range_constexpr(4):
                    state_reg[chunk * 4 + e] = Float32(
                        state_ptr[state_base_elem + (col0 + Int32(e)).to(Int64)]
                    )

    @cute.jit
    def _store_state_row(
        self,
        state_ptr: cute.Pointer,
        state_base_bytes: Int64,
        state_base_elem: Int64,
        key_lane: Int32,
        state_aligned: Boolean,
        state_reg,
    ):
        if state_aligned:
            row_bytes = state_base_bytes + state_base_elem * Int64(4)
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                _st_global_cs_v4_f32(
                    row_bytes + col0.to(Int64) * Int64(4),
                    state_reg[chunk * 4 + 0],
                    state_reg[chunk * 4 + 1],
                    state_reg[chunk * 4 + 2],
                    state_reg[chunk * 4 + 3],
                )
        else:
            for chunk in cutlass.range_constexpr(4):
                col0 = key_lane * Int32(4) + Int32(chunk * 32)
                for e in cutlass.range_constexpr(4):
                    state_ptr[state_base_elem + (col0 + Int32(e)).to(Int64)] = (
                        state_reg[chunk * 4 + e]
                    )

    @cute.jit
    def __call__(
        self,
        state_base_addrs: cute.Pointer,
        state_slot_strides: cute.Pointer,
        delta_cache: cute.Pointer,
        k_cache: cute.Pointer,
        decay_cache: cute.Pointer,
        source_indices: cute.Pointer,
        final_indices: cute.Pointer,
        accepted_lens: cute.Pointer,
        boundary_indices: cute.Pointer,
        boundary_lens: cute.Pointer,
        num_seqs: cute.Pointer,
        delta_layer_stride: Int64,
        delta_row_stride: Int64,
        k_layer_stride: Int64,
        k_row_stride: Int64,
        decay_layer_stride: Int64,
        decay_row_stride: Int64,
        src_idx_stride: Int64,
        dst_idx_stride: Int64,
        bnd_idx_stride: Int64,
        has_boundary: Int32,
        batch: Int32,
        layers: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            state_base_addrs,
            state_slot_strides,
            delta_cache,
            k_cache,
            decay_cache,
            source_indices,
            final_indices,
            accepted_lens,
            boundary_indices,
            boundary_lens,
            num_seqs,
            delta_layer_stride,
            delta_row_stride,
            k_layer_stride,
            k_row_stride,
            decay_layer_stride,
            decay_row_stride,
            src_idx_stride,
            dst_idx_stride,
            bnd_idx_stride,
            has_boundary,
            batch,
            layers,
        ).launch(
            grid=(batch * layers * Int32(self.heads) * Int32(self.tiles_v), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        state_base_addrs: cute.Pointer,
        state_slot_strides: cute.Pointer,
        delta_cache: cute.Pointer,
        k_cache: cute.Pointer,
        decay_cache: cute.Pointer,
        source_indices: cute.Pointer,
        final_indices: cute.Pointer,
        accepted_lens: cute.Pointer,
        boundary_indices: cute.Pointer,
        boundary_lens: cute.Pointer,
        num_seqs: cute.Pointer,
        delta_layer_stride: Int64,
        delta_row_stride: Int64,
        k_layer_stride: Int64,
        k_row_stride: Int64,
        decay_layer_stride: Int64,
        decay_row_stride: Int64,
        src_idx_stride: Int64,
        dst_idx_stride: Int64,
        bnd_idx_stride: Int64,
        has_boundary: Int32,
        batch: Int32,
        layers: Int32,
    ):
        work_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        work_idx, tid = Int32(work_idx), Int32(tid)
        tile = work_idx % Int32(self.tiles_v)
        req_layer_head = work_idx // Int32(self.tiles_v)
        layer_heads = layers * Int32(self.heads)
        request = req_layer_head // layer_heads
        layer_head = req_layer_head % layer_heads
        layer = layer_head // Int32(self.heads)
        head = layer_head % Int32(self.heads)
        lane = tid % Int32(32)
        key_lane = tid % Int32(_KEY_LANES)
        row_leader = lane - key_lane
        row = tile * Int32(self.block_v) + tid // Int32(_KEY_LANES)

        live_seqs = cutlass.max(Int32(0), cutlass.min(Int32(num_seqs[Int32(0)]), batch))
        if request < live_seqs:
            src_slot = Int64(source_indices[request.to(Int64) * src_idx_stride])
            dst_slot = Int64(final_indices[request.to(Int64) * dst_idx_stride])
            acc_len = Int32(accepted_lens[request])
            steps = cutlass.max(Int32(0), cutlass.min(acc_len, Int32(self.max_width)))
            if (not self._is_null(src_slot)) & (not self._is_null(dst_slot)):
                if (steps > Int32(0)) | (dst_slot != src_slot):
                    state_base_bytes = Int64(state_base_addrs[layer])
                    state_slot_stride = Int64(state_slot_strides[layer])
                    state_ptr = cute.make_ptr(
                        Float32,
                        state_base_bytes,
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    state_aligned = ((state_base_bytes & Int64(15)) == Int64(0)) & (
                        (state_slot_stride & Int64(3)) == Int64(0)
                    )
                    head_row_off = head.to(Int64) * Int64(
                        VALUE_HEAD_DIM * KEY_HEAD_DIM
                    ) + row.to(Int64) * Int64(KEY_HEAD_DIM)
                    state_reg = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
                    self._load_state_row(
                        state_ptr,
                        state_base_bytes,
                        src_slot * state_slot_stride + head_row_off,
                        key_lane,
                        state_aligned,
                        state_reg,
                    )
                    if steps > Int32(0):
                        allocator = cutlass.memory.SmemAllocator()
                        s_k = allocator.allocate_tensor(
                            element_type=Float32,
                            layout=cute.make_layout(
                                (self.num_householder * KEY_HEAD_DIM,), stride=(1,)
                            ),
                            byte_alignment=16,
                        )
                        s_k_addr = shared_ptr_to_u32(s_k.iterator)
                        bnd_slot = Int64(-1)
                        bnd_len = Int32(0)
                        if has_boundary != Int32(0):
                            bnd_slot = Int64(
                                boundary_indices[request.to(Int64) * bnd_idx_stride]
                            )
                            bnd_len = Int32(boundary_lens[request])
                        k_reg = cute.make_rmem_tensor((_KEYS_PER_THREAD,), Float32)
                        k_elems = self.num_householder * KEY_HEAD_DIM
                        layer_d_base = (
                            layer.to(Int64) * delta_layer_stride
                            + request.to(Int64) * delta_row_stride
                        )
                        layer_k_base = (
                            layer.to(Int64) * k_layer_stride
                            + request.to(Int64) * k_row_stride
                        )
                        layer_g_base = (
                            layer.to(Int64) * decay_layer_stride
                            + request.to(Int64) * decay_row_stride
                        )
                        for pos in cutlass.range(steps, unroll=1):
                            alpha = Float32(
                                decay_cache[
                                    layer_g_base
                                    + (head * Int32(self.max_width) + pos).to(Int64)
                                ]
                            )
                            k_tok_base = layer_k_base + (
                                (head * Int32(self.max_width) + pos)
                                * Int32(self.num_householder)
                                * Int32(KEY_HEAD_DIM)
                            ).to(Int64)
                            elem = tid
                            while elem < Int32(k_elems):
                                s_k[elem] = Float32(
                                    k_cache[k_tok_base + elem.to(Int64)]
                                )
                                elem += Int32(self.threads)
                            cute.arch.sync_threads()
                            for j in cutlass.range_constexpr(_KEYS_PER_THREAD):
                                state_reg[j] = state_reg[j] * alpha
                            for h in cutlass.range_constexpr(self.num_householder):
                                delta = Float32(0.0)
                                if key_lane == Int32(0):
                                    d_off = layer_d_base + (
                                        (
                                            (head * Int32(self.max_width) + pos)
                                            * Int32(self.num_householder)
                                            + Int32(h)
                                        )
                                        * Int32(VALUE_HEAD_DIM)
                                        + row
                                    ).to(Int64)
                                    delta = Float32(delta_cache[d_off])
                                delta = Float32(
                                    cute.arch.shuffle_sync(delta, row_leader)
                                )
                                k_row_addr = s_k_addr + Int32(h * KEY_HEAD_DIM * 4)
                                for chunk in cutlass.range_constexpr(4):
                                    col_off = (
                                        key_lane * Int32(4) + Int32(chunk * 32)
                                    ) * Int32(4)
                                    k0, k1, k2, k3 = ld_shared_v4_f32(
                                        k_row_addr + col_off
                                    )
                                    k_reg[chunk * 4 + 0] = k0
                                    k_reg[chunk * 4 + 1] = k1
                                    k_reg[chunk * 4 + 2] = k2
                                    k_reg[chunk * 4 + 3] = k3
                                for j in cutlass.range_constexpr(_KEYS_PER_THREAD):
                                    state_reg[j] = state_reg[j] + delta * k_reg[j]
                            if (
                                (has_boundary != Int32(0))
                                & (not self._is_null(bnd_slot))
                                & (pos + Int32(1) == bnd_len)
                            ):
                                self._store_state_row(
                                    state_ptr,
                                    state_base_bytes,
                                    bnd_slot * state_slot_stride + head_row_off,
                                    key_lane,
                                    state_aligned,
                                    state_reg,
                                )
                            cute.arch.sync_threads()
                    self._store_state_row(
                        state_ptr,
                        state_base_bytes,
                        dst_slot * state_slot_stride + head_row_off,
                        key_lane,
                        state_aligned,
                        state_reg,
                    )


def compile_decode_kernels(query, config, ordinal: int) -> dict[str, object]:
    """Compile the GDP decode kernel and, when recovery is enabled, its commit kernels."""
    a_type = _numeric_type(getattr(torch, query.a_dtype))
    b_type = _numeric_type(getattr(torch, query.b_dtype))
    a_log_type = _numeric_type(getattr(torch, query.a_log_dtype))
    dt_bias_type = _numeric_type(getattr(torch, query.dt_bias_dtype))
    idx_type = _numeric_type(getattr(torch, query.state_indices_dtype))

    decode_key = (
        query.heads,
        query.num_householder,
        query.max_width,
        config.block_v,
        query.qk_l2norm,
        query.fused_gate,
        query.recover_speculative_state,
        query.null_state_index,
        query.a_dtype,
        query.b_dtype,
        query.a_log_dtype,
        query.dt_bias_dtype,
        query.state_indices_dtype,
    )
    cache_key = (ordinal, *decode_key)
    decode_launcher = _DECODE_CACHE.get(cache_key)
    if decode_launcher is None:
        kernel = _GdpDecodeKernel(
            heads=query.heads,
            num_householder=query.num_householder,
            max_width=query.max_width,
            block_v=config.block_v,
            qk_l2norm=query.qk_l2norm,
            fused_gate=query.fused_gate,
            recover_speculative_state=query.recover_speculative_state,
            null_state_index=query.null_state_index,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=kernel, cache_key=cache_key
        )
        raw_decode = b12x_compile(
            kernel,
            _fake_pointer(BFloat16),
            _fake_pointer(BFloat16),
            _fake_pointer(BFloat16),
            _fake_pointer(a_type),
            _fake_pointer(b_type),
            _fake_pointer(a_log_type),
            _fake_pointer(dt_bias_type),
            _fake_pointer(Float32),
            _fake_pointer(Int32),
            _fake_pointer(idx_type),
            _fake_pointer(idx_type),
            _fake_pointer(Int32),
            _fake_pointer(BFloat16),
            _fake_pointer(Float32),
            _fake_pointer(Float32),
            _fake_pointer(Float32),
            *(Int64(1) for _ in range(12)),
            Int32(1),
            Float32(1.0),
            Float32(1e-6),
            Int32(0),
            Float32(0.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_decode.recurrent", 2, decode_key
            ),
        )

        def launch_decode(
            binding, *, scale: float, eps: float, decay_lower_bound: float | None
        ) -> None:
            has_lb = 1 if decay_lower_bound is not None else 0
            lb_val = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
            a_log_ptr = (
                _pointer(binding.A_log, a_log_type)
                if binding.A_log is not None
                else _fake_pointer(a_log_type)
            )
            dt_bias_ptr = (
                _pointer(binding.dt_bias, dt_bias_type)
                if binding.dt_bias is not None
                else _fake_pointer(dt_bias_type)
            )
            delta_ptr = (
                _pointer(binding.delta_cache, Float32)
                if binding.delta_cache is not None
                else _fake_pointer(Float32)
            )
            k_cache_ptr = (
                _pointer(binding.k_cache, Float32)
                if binding.k_cache is not None
                else _fake_pointer(Float32)
            )
            decay_ptr = (
                _pointer(binding.decay_cache, Float32)
                if binding.decay_cache is not None
                else _fake_pointer(Float32)
            )
            delta_stride = (
                binding.delta_cache.stride(0) if binding.delta_cache is not None else 0
            )
            k_cache_stride = (
                binding.k_cache.stride(0) if binding.k_cache is not None else 0
            )
            decay_stride = (
                binding.decay_cache.stride(0) if binding.decay_cache is not None else 0
            )
            raw_decode(
                _pointer(binding.q, BFloat16),
                _pointer(binding.k, BFloat16),
                _pointer(binding.v, BFloat16),
                _pointer(binding.a, a_type),
                _pointer(binding.b, b_type),
                a_log_ptr,
                dt_bias_ptr,
                _pointer(binding.recurrent_state, Float32),
                _pointer(binding.query_start_loc, Int32),
                _pointer(binding.state_indices, idx_type),
                _pointer(binding.final_state_indices, idx_type),
                _pointer(binding.num_seqs, Int32),
                _pointer(binding.output, BFloat16),
                delta_ptr,
                k_cache_ptr,
                decay_ptr,
                binding.q.stride(0),
                binding.k.stride(0),
                binding.v.stride(0),
                binding.a.stride(0),
                binding.b.stride(0),
                binding.output.stride(0),
                binding.recurrent_state.stride(0),
                binding.state_indices.stride(0),
                binding.final_state_indices.stride(0),
                delta_stride,
                k_cache_stride,
                decay_stride,
                binding.state_indices.shape[0],
                float(scale),
                float(eps),
                has_lb,
                lb_val,
                current_cuda_stream(),
            )

        attach_programs(launch_decode, raw_decode)
        _DECODE_CACHE[cache_key] = launch_decode
        decode_launcher = launch_decode

    commit_launcher = None
    multi_commit_launcher = None
    if query.recover_speculative_state:
        commit_key = (
            query.heads,
            query.num_householder,
            query.max_width,
            config.block_v,
            query.null_state_index,
            query.state_indices_dtype,
        )
        c_cache_key = (ordinal, *commit_key)
        commit_launcher = _COMMIT_CACHE.get(c_cache_key)
        if commit_launcher is None:
            ckernel = _GdpCommitKernel(
                heads=query.heads,
                num_householder=query.num_householder,
                max_width=query.max_width,
                block_v=config.block_v,
                null_state_index=query.null_state_index,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=ckernel, cache_key=c_cache_key
            )
            raw_commit = b12x_compile(
                ckernel,
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(idx_type),
                _fake_pointer(idx_type),
                _fake_pointer(Int32),
                _fake_pointer(idx_type),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                *(Int64(1) for _ in range(7)),
                Int32(0),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdp_decode.commit", 2, commit_key
                ),
            )

            def launch_commit(binding) -> None:
                has_bnd = 1 if binding.boundary_state_indices is not None else 0
                bnd_idx_ptr = (
                    _pointer(binding.boundary_state_indices, idx_type)
                    if binding.boundary_state_indices is not None
                    else _fake_pointer(idx_type)
                )
                bnd_len_ptr = (
                    _pointer(binding.boundary_lens, Int32)
                    if binding.boundary_lens is not None
                    else _fake_pointer(Int32)
                )
                bnd_stride = (
                    binding.boundary_state_indices.stride(0)
                    if binding.boundary_state_indices is not None
                    else 1
                )
                raw_commit(
                    _pointer(binding.recurrent_state, Float32),
                    _pointer(binding.delta_cache, Float32),
                    _pointer(binding.k_cache, Float32),
                    _pointer(binding.decay_cache, Float32),
                    _pointer(binding.source_state_indices, idx_type),
                    _pointer(binding.final_state_indices, idx_type),
                    _pointer(binding.accepted_lens, Int32),
                    bnd_idx_ptr,
                    bnd_len_ptr,
                    _pointer(binding.num_seqs, Int32),
                    binding.recurrent_state.stride(0),
                    binding.delta_cache.stride(0),
                    binding.k_cache.stride(0),
                    binding.decay_cache.stride(0),
                    binding.source_state_indices.stride(0),
                    binding.final_state_indices.stride(0),
                    bnd_stride,
                    has_bnd,
                    binding.batch,
                    current_cuda_stream(),
                )

            attach_programs(launch_commit, raw_commit)
            _COMMIT_CACHE[c_cache_key] = launch_commit
            commit_launcher = launch_commit

        multi_commit_launcher = _MULTI_COMMIT_CACHE.get(c_cache_key)
        if multi_commit_launcher is None:
            mkernel = _GdpMultiLayerCommitKernel(
                heads=query.heads,
                num_householder=query.num_householder,
                max_width=query.max_width,
                block_v=config.block_v,
                null_state_index=query.null_state_index,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=mkernel, cache_key=c_cache_key
            )
            raw_multi = b12x_compile(
                mkernel,
                _fake_pointer(Int64),
                _fake_pointer(Int64),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(idx_type),
                _fake_pointer(idx_type),
                _fake_pointer(Int32),
                _fake_pointer(idx_type),
                _fake_pointer(Int32),
                _fake_pointer(Int32),
                *(Int64(1) for _ in range(9)),
                Int32(0),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "sequence.gdp_decode.multi_layer_commit", 2, commit_key
                ),
            )

            def launch_multi_commit(binding) -> None:
                has_bnd = 1 if binding.boundary_state_indices is not None else 0
                bnd_idx_ptr = (
                    _pointer(binding.boundary_state_indices, idx_type)
                    if binding.boundary_state_indices is not None
                    else _fake_pointer(idx_type)
                )
                bnd_len_ptr = (
                    _pointer(binding.boundary_lens, Int32)
                    if binding.boundary_lens is not None
                    else _fake_pointer(Int32)
                )
                bnd_stride = (
                    binding.boundary_state_indices.stride(0)
                    if binding.boundary_state_indices is not None
                    else 1
                )
                raw_multi(
                    _pointer(binding.state_base_addrs, Int64),
                    _pointer(binding.state_slot_strides, Int64),
                    _pointer(binding.delta_cache, Float32),
                    _pointer(binding.k_cache, Float32),
                    _pointer(binding.decay_cache, Float32),
                    _pointer(binding.source_state_indices, idx_type),
                    _pointer(binding.final_state_indices, idx_type),
                    _pointer(binding.accepted_lens, Int32),
                    bnd_idx_ptr,
                    bnd_len_ptr,
                    _pointer(binding.num_seqs, Int32),
                    binding.delta_cache.stride(0),
                    binding.delta_cache.stride(1),
                    binding.k_cache.stride(0),
                    binding.k_cache.stride(1),
                    binding.decay_cache.stride(0),
                    binding.decay_cache.stride(1),
                    binding.source_state_indices.stride(0),
                    binding.final_state_indices.stride(0),
                    bnd_stride,
                    has_bnd,
                    binding.batch,
                    binding.layers,
                    current_cuda_stream(),
                )

            attach_programs(launch_multi_commit, raw_multi)
            _MULTI_COMMIT_CACHE[c_cache_key] = launch_multi_commit
            multi_commit_launcher = launch_multi_commit

    return {
        "decode": decode_launcher,
        "commit": commit_launcher,
        "multi_commit": multi_commit_launcher,
    }


def clear_caches() -> None:
    _DECODE_CACHE.clear()
    _COMMIT_CACHE.clear()
    _MULTI_COMMIT_CACHE.clear()


__all__ = ["clear_caches", "compile_decode_kernels"]
