"""SM120 CuTe-DSL kernels for chunked WY Gated DeltaProduct (GDP) prefill.

Three compiled kernels execute sequentially on the caller's stream per invocation:

- ``_PrologueKernel`` (1 CTA): builds banded 16-token chunk tile tables and
  window boundaries from device ``cu_seqlens`` and ``num_seqs`` with zero host sync.
- ``_PrepareKernel`` (grid ``(heads, window_tiles)``): L2-normalizes 16-token Q
  and ``16 * H``-substep K tiles, computes strictly FP32 per-token decays and
  post-sigmoid beta, computes block-16 ``K @ K^T`` and ``Q @ K^T`` on tensor
  cores, and computes the exact FP32 block-16 triangular inverse
  ``A = (I + L)^{-1}``.
- ``_RecurrenceKernel`` (grid ``(heads * (64 // v_split), recurrence_rows)``):
  walks each sequence's tiles with the FP32 master state ``S [64, 128]`` and
  its BF16 shadow resident in registers, streaming prepared tiles through a
  multi-stage TMA/cp.async shared-memory pipeline.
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
from b12x._lib.intrinsics.atomics import ld_shared_f32, ld_shared_v4_f32
from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.packed import pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

from ._tuning import CHUNK_TOKENS, KEY_HEAD_DIM, RecordLayout, VALUE_HEAD_DIM

_PROLOGUE_THREADS = 256
_PREPARE_THREADS = 128

_PROLOGUE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_PREPARE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_RECURRENCE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_PROLOGUE_CACHE)
register_program_cache(_PREPARE_CACHE)
register_program_cache(_RECURRENCE_CACHE)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


def _pdl_enabled(ordinal: int) -> bool:
    return sm120_consumer_pdl_enabled(
        ordinal, env_var="B12X_GDP_PREFILL_PDL", default=False
    )


def _swiz16(row: Int32, col: Int32) -> Int32:
    """Bank-conflict-free bijection for 16x16 FP32 shared tiles."""
    mask = ((row >> Int32(1)) & Int32(1)) | (((row >> Int32(2)) & Int32(1)) << Int32(3))
    return row * Int32(16) + (col ^ mask)


@dsl_user_op
def _cp_async_16_zfill(
    smem_addr: Int32, gmem_addr: Int64, src_bytes: Int32, *, loc=None, ip=None
):
    """16-byte ``cp.async.cg`` that zero-fills bytes past ``src_bytes``."""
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
def _cp_async_mbarrier_arrive_noinc(mbar_addr: Int32, *, loc=None, ip=None):
    """Arrive on ``mbar`` once prior cp.async transfers of this thread complete."""
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v2_f32(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from shared memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack packed bf16x2 into (low, high) FP32 values."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 t; shl.b32 t, $2, 16; mov.b32 $0, t; and.b32 t, $2, 0xffff0000; mov.b32 $1, t; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _stmatrix_x4_trans(
    smem_addr: Int32,
    r0: Uint32,
    r1: Uint32,
    r2: Uint32,
    r3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """``stmatrix.sync.aligned.m8n8.x4.trans.shared.b16``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(r0).ir_value(loc=loc, ip=ip),
            Uint32(r1).ir_value(loc=loc, ip=ip),
            Uint32(r2).ir_value(loc=loc, ip=ip),
            Uint32(r3).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_bf16(smem_addr: Int32, value: BFloat16, *, loc=None, ip=None):
    """Store one BF16 to shared memory at a 32-bit byte address."""
    bits = llvm.bitcast(
        T.i16(), BFloat16(value).ir_value(loc=loc, ip=ip), loc=loc, ip=ip
    )
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), bits],
        "st.shared.b16 [$0], $1;",
        "r,h",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_f32(
    gmem_addr: Int64, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Load two consecutive FP32 values from global memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _pointer_address(ptr: cute.Pointer, offset, *, loc=None, ip=None) -> Int64:
    """Return global byte address of ``ptr[offset]`` as Int64."""
    element = ptr + offset
    return Int64(llvm.ptrtoint(T.i64(), element.llvm_ptr, loc=loc, ip=ip))

@dsl_user_op
def _ld_global_v4_u32(gmem_addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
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
def _st_global_v4_u32_wb(gmem_addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b64 %pol; createpolicy.fractional.L2::evict_last.b64 %pol, 1.0; st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, %pol; }",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

@dsl_user_op
def _bf16x2_fma_f32x2(
    a0: Float32, a1: Float32, xw: Uint32, ww: Uint32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            Float32(a0).ir_value(loc=loc, ip=ip),
            Float32(a1).ir_value(loc=loc, ip=ip),
            Uint32(xw).ir_value(loc=loc, ip=ip),
            Uint32(ww).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 xlo, xhi, wlo, whi; .reg .f32 fx0, fx1, fw0, fw1; "
        "shl.b32 xlo, $4, 16; and.b32 xhi, $4, 0xffff0000; "
        "shl.b32 wlo, $5, 16; and.b32 whi, $5, 0xffff0000; "
        "mov.b32 fx0, xlo; mov.b32 fx1, xhi; mov.b32 fw0, wlo; mov.b32 fw1, whi; "
        "fma.rn.f32 $0, fx0, fw0, $2; fma.rn.f32 $1, fx1, fw1, $3; }",
        "=f,=f,f,f,r,r",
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
def _silu_f32x2_to_bf16x2(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 t0, t1, e0, e1, d0, d1, y0, y1; "
        "mul.f32 t0, $1, -1.4426950408889634; mul.f32 t1, $2, -1.4426950408889634; "
        "ex2.approx.ftz.f32 e0, t0; ex2.approx.ftz.f32 e1, t1; "
        "add.f32 d0, e0, 1.0; add.f32 d1, e1, 1.0; "
        "rcp.approx.ftz.f32 e0, d0; rcp.approx.ftz.f32 e1, d1; "
        "mul.f32 y0, $1, e0; mul.f32 y1, $2, e1; "
        "cvt.rn.bf16x2.f32 $0, y1, y0; }",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))

@cute.jit
def _conv4_silu_step(
    x0: tuple[Uint32, Uint32, Uint32, Uint32],
    x1: tuple[Uint32, Uint32, Uint32, Uint32],
    x2: tuple[Uint32, Uint32, Uint32, Uint32],
    x3: tuple[Uint32, Uint32, Uint32, Uint32],
    w0: tuple[Uint32, Uint32, Uint32, Uint32],
    w1: tuple[Uint32, Uint32, Uint32, Uint32],
    w2: tuple[Uint32, Uint32, Uint32, Uint32],
    w3: tuple[Uint32, Uint32, Uint32, Uint32],
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    out_w = []
    for k in cutlass.range_constexpr(4):
        a0, a1 = _bf16x2_fma_f32x2(Float32(0.0), Float32(0.0), x0[k], w0[k])
        a0, a1 = _bf16x2_fma_f32x2(a0, a1, x1[k], w1[k])
        a0, a1 = _bf16x2_fma_f32x2(a0, a1, x2[k], w2[k])
        a0, a1 = _bf16x2_fma_f32x2(a0, a1, x3[k], w3[k])
        out_w.append(_silu_f32x2_to_bf16x2(a0, a1))
    return (out_w[0], out_w[1], out_w[2], out_w[3])

@cute.jit
def _conv4_silu_bf16_slow(
    x: cute.Pointer,
    cw_t: cute.Pointer,
    cstate: cute.Pointer,
    seq_start: Int32,
    tok_rel: Int32,
    x_stride: Int64,
    x_col: Int64,
    c_idx: Int64,
    C_dim: Int64,
    c_slot: Int64,
    has_hist: Boolean,
    c_stride_slot: Int64,
    c_chan_stride: Int64,
) -> BFloat16:
    res = BFloat16(0.0)
    if c_slot >= Int64(0):
        acc = Float32(0.0)
        for tap in cutlass.range_constexpr(4):
            src_rel = tok_rel - Int32(3 - tap)
            tval = Float32(0.0)
            if src_rel >= Int32(0):
                tval = Float32(x[(seq_start + src_rel).to(Int64) * x_stride + x_col])
            else:
                if has_hist:
                    hp = Int32(3) + src_rel
                    if hp >= Int32(0):
                        tval = Float32(cstate[c_slot * c_stride_slot + c_idx * c_chan_stride + hp.to(Int64)])
            wv = Float32(cw_t[Int64(tap) * C_dim + c_idx])
            acc = acc + tval * wv
        res = BFloat16(acc / (Float32(1.0) + cute.math.exp(-acc, fastmath=False)))
    return res


def _numeric_type(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return BFloat16
    if dtype == torch.float32:
        return Float32
    if dtype == torch.int32:
        return Int32
    if dtype == torch.int64:
        return Int64
    if dtype == torch.int8:
        return cutlass.Int8
    raise TypeError(f"unsupported GDP prefill dtype {dtype}")


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8)
    )


def _pointer(tensor: torch.Tensor, dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _tri_block_id(bi: int, bj: int) -> int:
    return bi * (bi + 1) // 2 + bj


class _PrologueKernel:
    """Build banded 16-token tile tables and window start metadata in one CTA."""

    def __init__(
        self,
        *,
        max_seqs: int,
        tiles_capacity: int,
        window_tiles: int,
        max_windows: int,
        use_pdl: bool = False,
    ) -> None:
        self.max_seqs = int(max_seqs)
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.max_windows = int(max_windows)
        self.use_pdl = bool(use_pdl)
        self.band_entries = self.tiles_capacity + 2
        self.band_block = (
            self.band_entries + _PROLOGUE_THREADS - 1
        ) // _PROLOGUE_THREADS

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        # Prologue is the entry stage of GDP prefill and signals dependents for
        # _PrepareKernel; keep use_pdl=False on its launch so it never overlaps
        # with upstream kernels outside this operator.
        self.kernel(
            cu_seqlens,
            num_seqs,
            band_base,
            sorted_seq,
            rank_of,
            pos_seq,
            pos_local,
            window_table,
            seq_capacity,
        ).launch(
            grid=(1, 1, 1),
            block=(_PROLOGUE_THREADS, 1, 1),
            use_pdl=False,
            stream=stream,
        )

    @cute.jit
    def _exclusive_scan(
        self, values: cute.Tensor, block_sums: cute.Tensor, thread: Int32, length: Int32
    ) -> Int32:
        running = Int32(0)
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                current = values[index]
                values[index] = running
                running += current
        block_sums[thread] = running
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(8):
            distance = Int32(1 << step)
            addend = Int32(0)
            if thread >= distance:
                addend = block_sums[thread - distance]
            cute.arch.sync_threads()
            block_sums[thread] = block_sums[thread] + addend
            cute.arch.sync_threads()
        offset = block_sums[thread] - running
        for item in cutlass.range_constexpr(self.band_block):
            index = thread * Int32(self.band_block) + Int32(item)
            if index < length:
                values[index] = values[index] + offset
        total = block_sums[Int32(_PROLOGUE_THREADS - 1)]
        cute.arch.sync_threads()
        return total

    @cute.kernel
    def kernel(
        self,
        cu_seqlens: cute.Pointer,
        num_seqs: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        rank_of: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        window_table: cute.Pointer,
        seq_capacity: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        thread = Int32(thread)
        allocator = cutlass.memory.SmemAllocator()
        counts = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.max_seqs,), stride=(1,)),
            byte_alignment=16,
        )
        hist = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        more = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        bands = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        cursor = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.band_entries,), stride=(1,)),
            byte_alignment=16,
        )
        block_sums = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((_PROLOGUE_THREADS + 1,), stride=(1,)),
            byte_alignment=16,
        )
        entry = thread
        while entry < Int32(self.band_entries):
            hist[entry] = Int32(0)
            cursor[entry] = Int32(0)
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        live_seqs = num_seqs[Int32(0)].to(Int32)
        bounded_seqs = cutlass.max(Int32(0), cutlass.min(live_seqs, seq_capacity))

        seq = thread
        while seq < Int32(self.max_seqs):
            count = Int32(0)
            if seq < bounded_seqs:
                start = cu_seqlens[seq].to(Int32)
                end = cu_seqlens[seq + Int32(1)].to(Int32)
                length = cutlass.max(Int32(0), end - start)
                count = cutlass.min(
                    (length + Int32(CHUNK_TOKENS - 1)) // Int32(CHUNK_TOKENS),
                    Int32(self.tiles_capacity),
                )
                cute.arch.atomic_add(hist.iterator + count, Int32(1))
            counts[seq] = count
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        self._exclusive_scan(hist, block_sums, thread, Int32(self.tiles_capacity + 1))
        entry = thread
        while entry < Int32(self.band_entries):
            value = Int32(0)
            if entry < Int32(self.tiles_capacity):
                value = bounded_seqs - hist[entry + Int32(1)]
            more[entry] = value
            bands[entry] = value
            entry += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()
        total_tiles = self._exclusive_scan(
            bands, block_sums, thread, Int32(self.band_entries)
        )
        entry = thread
        while entry < Int32(self.band_entries):
            band_base[entry] = bands[entry]
            entry += Int32(_PROLOGUE_THREADS)

        seq = thread
        while seq < bounded_seqs:
            count = counts[seq]
            rank = more[count] + cute.arch.atomic_add(cursor.iterator + count, Int32(1))
            rank_of[seq] = rank
            sorted_seq[rank] = seq
            seq += Int32(_PROLOGUE_THREADS)
        cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        window = thread
        while window < Int32(self.max_windows):
            window_begin = window * Int32(self.window_tiles)
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= window_begin:
                    low = mid
                else:
                    high = mid
            window_table[window * Int32(2)] = low
            window_table[window * Int32(2) + Int32(1)] = window_begin - bands[low]
            window += Int32(_PROLOGUE_THREADS)

        bounded_tiles = cutlass.min(total_tiles, Int32(self.tiles_capacity))
        tile = thread
        while tile < bounded_tiles:
            low = Int32(0)
            high = Int32(self.tiles_capacity)
            while high - low > Int32(1):
                mid = (low + high) >> Int32(1)
                if bands[mid] <= tile:
                    low = mid
                else:
                    high = mid
            pos_seq[tile] = sorted_seq[tile - bands[low]]
            pos_local[tile] = low
            tile += Int32(_PROLOGUE_THREADS)
        tile = bounded_tiles + thread
        while tile < Int32(self.tiles_capacity):
            pos_seq[tile] = Int32(-1)
            tile += Int32(_PROLOGUE_THREADS)


class _PrepareKernel:
    """Per ``(tile, head)``: L2-norm Q/K, FP32 gates, tensor-core L/Mqk, FP32 WY inverse."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        tiles_capacity: int,
        window_tiles: int,
        qk_l2norm: bool,
        fused_gate: bool,
        use_pdl: bool = False,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        _r = RecordLayout.for_householder(self.num_householder)
        self.v_hat_bytes = int(self.num_householder) * CHUNK_TOKENS * VALUE_HEAD_DIM * 2
        self.rec = RecordLayout(
            num_householder=_r.num_householder, tri_blocks=_r.tri_blocks,
            q_hat=_r.q_hat, k_hat=_r.k_hat, inv=_r.inv, mqk=_r.mqk,
            beta=_r.beta, lam_sub=_r.lam_sub, lam_r_sub=_r.lam_r_sub,
            lam_tok=_r.lam_tok, lambda_c=_r.lambda_c, head_bytes=_r.head_bytes,
            record_bytes=_r.head_bytes + self.v_hat_bytes,
        )
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        if not 1 <= self.window_tiles <= 65535:
            raise ValueError(
                f"GDP prefill prepare grid.y requires 1 <= window_tiles <= 65535, got {self.window_tiles}"
            )
        self.qk_l2norm = bool(qk_l2norm)
        self.fused_gate = bool(fused_gate)
        self.use_pdl = bool(use_pdl)
        # Compile-time list of (is_mqk, blk_i, blk_j) tensor-core 16x16x128 blocks.
        tasks: list[tuple[bool, int, int]] = []
        for bi in range(self.num_householder):
            for bj in range(bi + 1):
                tasks.append((False, bi, bj))
        for bj in range(self.num_householder):
            tasks.append((True, 0, bj))
        self.mma_tasks = tuple(tasks)

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        v_raw: cute.Pointer,
        conv_w_t: cute.Pointer,
        conv_state: cute.Pointer,
        state_slot_ids: cute.Pointer,
        state_is_fresh: cute.Pointer,
        c_slot_stride: Int64,
        c_chan_stride: Int64,
        c_dim: Int64,
        q_c_off: Int64,
        k_c_off: Int64,
        v_c_off: Int64,
        v_tok_stride: Int64,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        window: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q,
            k,
            a,
            b,
            A_log,
            dt_bias,
            cu_seqlens,
            pos_seq,
            pos_local,
            ws_bf16,
            ws_f32,
            v_raw,
            conv_w_t,
            conv_state,
            state_slot_ids,
            state_is_fresh,
            c_slot_stride,
            c_chan_stride,
            c_dim,
            q_c_off,
            k_c_off,
            v_c_off,
            v_tok_stride,
            q_tok_stride,
            k_tok_stride,
            a_tok_stride,
            b_tok_stride,
            scale,
            eps,
            has_lower_bound,
            decay_lower_bound,
            window,
        ).launch(
            grid=(self.heads, self.window_tiles, 1),
            block=(_PREPARE_THREADS, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        a: cute.Pointer,
        b: cute.Pointer,
        A_log: cute.Pointer,
        dt_bias: cute.Pointer,
        cu_seqlens: cute.Pointer,
        pos_seq: cute.Pointer,
        pos_local: cute.Pointer,
        ws_bf16: cute.Pointer,
        ws_f32: cute.Pointer,
        v_raw: cute.Pointer,
        conv_w_t: cute.Pointer,
        conv_state: cute.Pointer,
        state_slot_ids: cute.Pointer,
        state_is_fresh: cute.Pointer,
        c_slot_stride: Int64,
        c_chan_stride: Int64,
        c_dim: Int64,
        q_c_off: Int64,
        k_c_off: Int64,
        v_c_off: Int64,
        v_tok_stride: Int64,
        q_tok_stride: Int64,
        k_tok_stride: Int64,
        a_tok_stride: Int64,
        b_tok_stride: Int64,
        scale: Float32,
        eps: Float32,
        has_lower_bound: Int32,
        decay_lower_bound: Float32,
        window: Int32,
    ):
        head, local_tile, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        head = Int32(head)
        local_tile = Int32(local_tile)
        tid = Int32(tid)
        tile = window * Int32(self.window_tiles) + local_tile
        warp = tid // Int32(32)
        lane = tid % Int32(32)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        seq = Int32(-1)
        local = Int32(0)
        if tile < Int32(self.tiles_capacity):
            seq = pos_seq[tile].to(Int32)
            local = pos_local[tile].to(Int32)
        if seq >= Int32(0):
            H = self.num_householder
            M = CHUNK_TOKENS * H
            tri_blocks = self.rec.tri_blocks
            tile_elems = CHUNK_TOKENS * KEY_HEAD_DIM

            allocator = cutlass.memory.SmemAllocator()
            s_raw = allocator.allocate_tensor(
                element_type=BFloat16,
                layout=cute.make_layout(((1 + H) * tile_elems,), stride=(1,)),
                byte_alignment=128,
            )
            s_L = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((tri_blocks * 256,), stride=(1,)),
                byte_alignment=128,
            )
            s_decay = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS * CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=128,
            )
            s_g = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_lam = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_lam_r = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((CHUNK_TOKENS,), stride=(1,)),
                byte_alignment=16,
            )
            s_beta = allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout((M,), stride=(1,)),
                byte_alignment=16,
            )
            raw_addr = shared_ptr_to_u32(s_raw.iterator)

            start = cu_seqlens[seq].to(Int32) + local * Int32(CHUNK_TOKENS)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            rows = cutlass.min(Int32(CHUNK_TOKENS), end - start)

            q_base_bytes = Int64(q.toint())
            k_base_bytes = Int64(k.toint())
            q_aligned = ((q_base_bytes & Int64(15)) == Int64(0)) & (
                (q_tok_stride & Int64(7)) == Int64(0)
            )
            k_aligned = ((k_base_bytes & Int64(15)) == Int64(0)) & (
                (k_tok_stride & Int64(7)) == Int64(0)
            )

            seq_start = cu_seqlens[seq].to(Int32)
            c_slot = state_slot_ids[seq].to(Int64)
            has_hist = (c_slot >= Int64(0)) & (state_is_fresh[seq].to(Int32) == Int32(0))
            tok_base_rel = local * Int32(CHUNK_TOKENS)
            v_aligned = ((Int64(v_raw.toint()) & Int64(15)) == Int64(0)) & ((v_tok_stride & Int64(7)) == Int64(0))
            q_head_off = head.to(Int64) * Int64(KEY_HEAD_DIM)
            ws_vhat_base = (
                (local_tile * Int32(self.heads) + head).to(Int64) * Int64(self.rec.record_bytes)
                + Int64(self.rec.head_bytes)
            ) // Int64(2)
            tile_fast = (local > Int32(0)) & (rows == Int32(CHUNK_TOKENS)) & (c_slot >= Int64(0)) & q_aligned & k_aligned & v_aligned
            if tile_fast:
                qk_half = tid >> Int32(6)
                qk_col = tid & Int32(63)
                is_q = qk_col < Int32(16)
                k_col = qk_col - Int32(16)
                k_hh = k_col >> Int32(4)
                k_cc = k_col & Int32(15)
                src_ptr = q
                src_stride = q_tok_stride
                x_col = q_head_off + (qk_col * Int32(8)).to(Int64)
                c_off = q_c_off + x_col
                if not is_q:
                    src_ptr = k
                    src_stride = k_tok_stride
                    x_col = (head * Int32(H) + k_hh).to(Int64) * Int64(KEY_HEAD_DIM) + (k_cc * Int32(8)).to(Int64)
                    c_off = k_c_off + x_col
                w0 = _ld_global_v4_u32(_pointer_address(conv_w_t, c_off))
                w1 = _ld_global_v4_u32(_pointer_address(conv_w_t, c_dim + c_off))
                w2 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(2) * c_dim + c_off))
                w3 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(3) * c_dim + c_off))
                r0 = start + qk_half * Int32(8)
                x0 = _ld_global_v4_u32(_pointer_address(src_ptr, (r0 - Int32(3)).to(Int64) * src_stride + x_col))
                x1 = _ld_global_v4_u32(_pointer_address(src_ptr, (r0 - Int32(2)).to(Int64) * src_stride + x_col))
                x2 = _ld_global_v4_u32(_pointer_address(src_ptr, (r0 - Int32(1)).to(Int64) * src_stride + x_col))
                for step in cutlass.range_constexpr(8):
                    tok_rel = qk_half * Int32(8) + Int32(step)
                    x3 = _ld_global_v4_u32(_pointer_address(src_ptr, (start + tok_rel).to(Int64) * src_stride + x_col))
                    ow0, ow1, ow2, ow3 = _conv4_silu_step(x0, x1, x2, x3, w0, w1, w2, w3)
                    swiz = tok_rel * Int32(16) + (qk_col ^ (tok_rel & Int32(7)))
                    if not is_q:
                        sub = tok_rel * Int32(H) + k_hh
                        blk = sub >> Int32(4)
                        rr = sub & Int32(15)
                        swiz = (Int32(1) + blk) * Int32(256) + rr * Int32(16) + (k_cc ^ (rr & Int32(7)))
                    st_shared_v4_u32(raw_addr + swiz * Int32(16), ow0, ow1, ow2, ow3)
                    x0 = x1
                    x1 = x2
                    x2 = x3

                if tid < Int32(96):
                    vqtr = tid // Int32(24)
                    vcol = tid - vqtr * Int32(24)
                    vhh = vcol >> Int32(3)
                    vcc = vcol & Int32(7)
                    vx_col = (head * Int32(H) + vhh).to(Int64) * Int64(VALUE_HEAD_DIM) + (vcc * Int32(8)).to(Int64)
                    vc_off = v_c_off + vx_col
                    vw0 = _ld_global_v4_u32(_pointer_address(conv_w_t, vc_off))
                    vw1 = _ld_global_v4_u32(_pointer_address(conv_w_t, c_dim + vc_off))
                    vw2 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(2) * c_dim + vc_off))
                    vw3 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(3) * c_dim + vc_off))
                    vr0 = start + vqtr * Int32(4)
                    vx0 = _ld_global_v4_u32(_pointer_address(v_raw, (vr0 - Int32(3)).to(Int64) * v_tok_stride + vx_col))
                    vx1 = _ld_global_v4_u32(_pointer_address(v_raw, (vr0 - Int32(2)).to(Int64) * v_tok_stride + vx_col))
                    vx2 = _ld_global_v4_u32(_pointer_address(v_raw, (vr0 - Int32(1)).to(Int64) * v_tok_stride + vx_col))
                    for step in cutlass.range_constexpr(4):
                        vtok = vqtr * Int32(4) + Int32(step)
                        vx3 = _ld_global_v4_u32(_pointer_address(v_raw, (start + vtok).to(Int64) * v_tok_stride + vx_col))
                        ow0, ow1, ow2, ow3 = _conv4_silu_step(vx0, vx1, vx2, vx3, vw0, vw1, vw2, vw3)
                        vsub = vtok * Int32(H) + vhh
                        _st_global_v4_u32_wb(
                            _pointer_address(ws_bf16, ws_vhat_base + (vsub * Int32(VALUE_HEAD_DIM) + vcc * Int32(8)).to(Int64)),
                            ow0, ow1, ow2, ow3,
                        )
                        vx0 = vx1
                        vx1 = vx2
                        vx2 = vx3
            else:
                for item in cutlass.range_constexpr(2):
                    chunk = tid + Int32(item * _PREPARE_THREADS)
                    row = chunk // Int32(16)
                    col_chunk = chunk % Int32(16)
                    swiz = row * Int32(16) + (col_chunk ^ (row & Int32(7)))
                    for e in cutlass.range_constexpr(8):
                        cval = BFloat16(0.0)
                        if row < rows:
                            col_off = q_head_off + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                            cval = _conv4_silu_bf16_slow(
                                q, conv_w_t, conv_state, seq_start, tok_base_rel + row,
                                q_tok_stride, col_off, q_c_off + col_off, c_dim,
                                c_slot, has_hist, c_slot_stride, c_chan_stride,
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = cval
                for item in cutlass.range_constexpr(2 * H):
                    chunk = tid + Int32(item * _PREPARE_THREADS)
                    blk = chunk // Int32(256)
                    lchunk = chunk % Int32(256)
                    r = lchunk // Int32(16)
                    col_chunk = lchunk % Int32(16)
                    sub = blk * Int32(16) + r
                    tok_rel = sub // Int32(H)
                    h_idx = sub % Int32(H)
                    swiz = (Int32(1) + blk) * Int32(256) + r * Int32(16) + (col_chunk ^ (r & Int32(7)))
                    kh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(KEY_HEAD_DIM)
                    for e in cutlass.range_constexpr(8):
                        cval = BFloat16(0.0)
                        if tok_rel < rows:
                            col_off = kh_off + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                            cval = _conv4_silu_bf16_slow(
                                k, conv_w_t, conv_state, seq_start, tok_base_rel + tok_rel,
                                k_tok_stride, col_off, k_c_off + col_off, c_dim,
                                c_slot, has_hist, c_slot_stride, c_chan_stride,
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = cval
                for h_iter in cutlass.range_constexpr(H):
                    chunk = tid + Int32(h_iter * _PREPARE_THREADS)
                    sub = chunk // Int32(8)
                    col8 = chunk % Int32(8)
                    tok_rel = sub // Int32(H)
                    h_idx = sub % Int32(H)
                    vh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(VALUE_HEAD_DIM)
                    for e in cutlass.range_constexpr(8):
                        cval = BFloat16(0.0)
                        if tok_rel < rows:
                            col_off = vh_off + (col8 * Int32(8) + Int32(e)).to(Int64)
                            cval = _conv4_silu_bf16_slow(
                                v_raw, conv_w_t, conv_state, seq_start, tok_base_rel + tok_rel,
                                v_tok_stride, col_off, v_c_off + col_off, c_dim,
                                c_slot, has_hist, c_slot_stride, c_chan_stride,
                            )
                        ws_bf16[ws_vhat_base + (sub * Int32(VALUE_HEAD_DIM) + col8 * Int32(8) + Int32(e)).to(Int64)] = cval

            cute.arch.cp_async_commit_group()

            # Compute FP32 per-token log-decays and strictly FP32 post-sigmoid beta
            # while cp.async transfers Q and K.
            record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
            rec_bf16 = record * Int64(self.rec.record_bytes // 2)
            rec_f32 = record * Int64(self.rec.record_bytes // 4)

            if tid < Int32(CHUNK_TOKENS):
                g_val = Float32(0.0)
                if tid < rows:
                    raw_a = Float32(
                        a[(start + tid).to(Int64) * a_tok_stride + head.to(Int64)]
                    )
                    if cutlass.const_expr(self.fused_gate):
                        rate = cute.math.exp(Float32(A_log[head]), fastmath=False)
                        bias = Float32(dt_bias[head])
                        x = raw_a + bias
                        sp = x
                        if x <= Float32(20.0):
                            sp = cute.math.log1p(
                                cute.math.exp(x, fastmath=False), fastmath=False
                            )
                        g_val = -rate * sp
                    else:
                        g_val = raw_a
                    if has_lower_bound != Int32(0):
                        g_val = cutlass.max(g_val, decay_lower_bound)
                s_g[tid] = g_val

            if tid < Int32(M):
                tok_rel = tid // Int32(H)
                h_idx = tid % Int32(H)
                beta_val = Float32(0.0)
                if tok_rel < rows:
                    raw_b = Float32(
                        b[
                            (start + tok_rel).to(Int64) * b_tok_stride
                            + (head * Int32(H) + h_idx).to(Int64)
                        ]
                    )
                    if cutlass.const_expr(self.fused_gate):
                        beta_val = Float32(1.0) / (
                            Float32(1.0) + cute.math.exp(-raw_b, fastmath=False)
                        )
                    else:
                        beta_val = raw_b
                s_beta[tid] = beta_val
                ws_f32[rec_f32 + Int64(self.rec.beta // 4) + tid.to(Int64)] = beta_val

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Compute cumulative prefix/suffix decays in FP32 (summed directly to avoid
            # cancellation under strong decay).
            if tid < Int32(CHUNK_TOKENS):
                prefix = Float32(0.0)
                suffix = Float32(0.0)
                for t in cutlass.range_constexpr(CHUNK_TOKENS):
                    if Int32(t) <= tid:
                        prefix += Float32(s_g[Int32(t)])
                    if Int32(t) > tid:
                        suffix += Float32(s_g[Int32(t)])
                lam_v = cute.math.exp(prefix, fastmath=False)
                lam_r_v = cute.math.exp(suffix, fastmath=False)
                s_lam[tid] = lam_v
                s_lam_r[tid] = lam_r_v
                ws_f32[rec_f32 + Int64(self.rec.lam_tok // 4) + tid.to(Int64)] = lam_v
                if tid == Int32(CHUNK_TOKENS - 1):
                    ws_f32[rec_f32 + Int64(self.rec.lambda_c // 4)] = lam_v

            # Precompute the 16x16 lower-triangular direct-sum FP32 decay table
            # once per CTA across all 128 threads (at most 1 exp per thread).
            decay_r0 = tid >> Int32(4)
            decay_c0 = tid & Int32(15)
            if decay_c0 == decay_r0:
                s_decay[_swiz16(decay_r0, decay_r0)] = Float32(1.0)
                diag_hi = Int32(15) - decay_r0
                s_decay[_swiz16(diag_hi, diag_hi)] = Float32(1.0)
            else:
                decay_ti = decay_r0
                decay_tj = decay_c0
                if decay_c0 > decay_r0:
                    decay_ti = Int32(15) - decay_r0
                    decay_tj = Int32(15) - decay_c0
                log_iv = Float32(0.0)
                for tau in cutlass.range_constexpr(CHUNK_TOKENS):
                    if (Int32(tau) > decay_tj) & (Int32(tau) <= decay_ti):
                        log_iv += Float32(s_g[Int32(tau)])
                s_decay[_swiz16(decay_ti, decay_tj)] = cute.math.exp(
                    log_iv, fastmath=False
                )

            # Vectorized L2-norm of Q and K inside s_raw (8 lanes/row, 2 x 16B chunks/lane)
            # fused with 128-bit workspace writeback of Q_HAT and K_HAT.
            sum_row = tid >> Int32(3)
            sum_part = tid & Int32(7)
            swiz_col0 = sum_part ^ (sum_row & Int32(7))
            row_chunk_base = sum_row * Int32(16) + swiz_col0
            ws_qhat_base = rec_bf16 + Int64(self.rec.q_hat // 2)

            for norm_blk in cutlass.range_constexpr(1 + H):
                chunk0 = Int32(norm_blk * 256) + row_chunk_base
                off0_bytes = chunk0 * Int32(16)
                off1_bytes = off0_bytes + Int32(128)
                v0, v1, v2, v3 = ld_shared_v4_u32(raw_addr + off0_bytes)
                w0, w1, w2, w3 = ld_shared_v4_u32(raw_addr + off1_bytes)
                x0, x1 = _bf16x2_to_f32x2(v0)
                x2, x3 = _bf16x2_to_f32x2(v1)
                x4, x5 = _bf16x2_to_f32x2(v2)
                x6, x7 = _bf16x2_to_f32x2(v3)
                y0, y1 = _bf16x2_to_f32x2(w0)
                y2, y3 = _bf16x2_to_f32x2(w1)
                y4, y5 = _bf16x2_to_f32x2(w2)
                y6, y7 = _bf16x2_to_f32x2(w3)
                sq = (
                    x0 * x0
                    + x1 * x1
                    + x2 * x2
                    + x3 * x3
                    + x4 * x4
                    + x5 * x5
                    + x6 * x6
                    + x7 * x7
                    + y0 * y0
                    + y1 * y1
                    + y2 * y2
                    + y3 * y3
                    + y4 * y4
                    + y5 * y5
                    + y6 * y6
                    + y7 * y7
                )
                sq = warp_reduce(sq, _add, 8)
                if cutlass.const_expr(norm_blk == 0):
                    factor = scale
                    if cutlass.const_expr(self.qk_l2norm):
                        factor = cute.math.rsqrt(sq + eps, fastmath=False) * scale
                    if sum_row >= rows:
                        factor = Float32(0.0)
                else:
                    factor = Float32(1.0)
                    if cutlass.const_expr(self.qk_l2norm):
                        factor = cute.math.rsqrt(sq + eps, fastmath=False)
                    sub = Int32((norm_blk - 1) * CHUNK_TOKENS) + sum_row
                    if sub // Int32(H) >= rows:
                        factor = Float32(0.0)
                p0 = pack_f32x2_to_bfloat2(x0 * factor, x1 * factor)
                p1 = pack_f32x2_to_bfloat2(x2 * factor, x3 * factor)
                p2 = pack_f32x2_to_bfloat2(x4 * factor, x5 * factor)
                p3 = pack_f32x2_to_bfloat2(x6 * factor, x7 * factor)
                q0 = pack_f32x2_to_bfloat2(y0 * factor, y1 * factor)
                q1 = pack_f32x2_to_bfloat2(y2 * factor, y3 * factor)
                q2 = pack_f32x2_to_bfloat2(y4 * factor, y5 * factor)
                q3 = pack_f32x2_to_bfloat2(y6 * factor, y7 * factor)
                st_shared_v4_u32(raw_addr + off0_bytes, p0, p1, p2, p3)
                st_shared_v4_u32(raw_addr + off1_bytes, q0, q1, q2, q3)
                elem0 = (chunk0 * Int32(8)).to(Int64)
                st_global_v4_u32(
                    _pointer_address(ws_bf16, ws_qhat_base + elem0), p0, p1, p2, p3
                )
                st_global_v4_u32(
                    _pointer_address(ws_bf16, ws_qhat_base + elem0 + Int64(64)),
                    q0,
                    q1,
                    q2,
                    q3,
                )

            cute.arch.sync_threads()

            # Write expanded sub-step decay arrays LAM_SUB and LAM_R_SUB.
            if tid < Int32(M):
                tok_rel = tid // Int32(H)
                ws_f32[rec_f32 + Int64(self.rec.lam_sub // 4) + tid.to(Int64)] = s_lam[
                    tok_rel
                ]
                ws_f32[rec_f32 + Int64(self.rec.lam_r_sub // 4) + tid.to(Int64)] = (
                    s_lam_r[tok_rel]
                )

            # Tensor-core Gram products: lower-triangular L blocks and causal M_qk blocks
            # distributed statically across the 4 warps.
            gid = lane >> Int32(2)
            lid = lane & Int32(3)
            matrix = lane >> Int32(3)
            matrix_row = lane & Int32(7)
            a_row = (matrix & Int32(1)) * Int32(8) + matrix_row
            b_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
            prod = cute.make_rmem_tensor((2, 4), Float32)

            for task_id in cutlass.range_constexpr(len(self.mma_tasks)):
                is_mqk, blk_i, blk_j = self.mma_tasks[task_id]
                if warp == Int32(task_id % 4):
                    a_base = raw_addr + Int32(
                        0 if is_mqk else (1 + blk_i) * tile_elems * 2
                    )
                    b_base = raw_addr + Int32((1 + blk_j) * tile_elems * 2)
                    for half in cutlass.range_constexpr(2):
                        for item in cutlass.range_constexpr(4):
                            prod[half, item] = Float32(0.0)
                    for kb in cutlass.range_constexpr(8):
                        a_chunk = (Int32(kb * 2) + (matrix >> Int32(1))) ^ (
                            a_row & Int32(7)
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                            a_base + a_row * Int32(256) + a_chunk * Int32(16)
                        )
                        b_chunk = (Int32(kb * 2) + (matrix & Int32(1))) ^ (
                            b_row & Int32(7)
                        )
                        b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                            b_base + b_row * Int32(256) + b_chunk * Int32(16)
                        )
                        prod[0, 0], prod[0, 1], prod[0, 2], prod[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                prod[0, 0],
                                prod[0, 1],
                                prod[0, 2],
                                prod[0, 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b0,
                                b1,
                            )
                        )
                        prod[1, 0], prod[1, 1], prod[1, 2], prod[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                prod[1, 0],
                                prod[1, 1],
                                prod[1, 2],
                                prod[1, 3],
                                a0,
                                a1,
                                a2,
                                a3,
                                b2,
                                b3,
                            )
                        )
                    if cutlass.const_expr(is_mqk):
                        for half in cutlass.range_constexpr(2):
                            c_j0 = Int32(half * 8) + lid * Int32(2)
                            c_j1 = c_j0 + Int32(1)
                            t_j0 = (Int32(blk_j * 16) + c_j0) // Int32(H)
                            t_j1 = (Int32(blk_j * 16) + c_j1) // Int32(H)
                            for row_half in cutlass.range_constexpr(2):
                                r_i = gid + Int32(row_half * 8)
                                mqk0 = Float32(0.0)
                                if t_j0 <= r_i:
                                    mqk0 = prod[half, row_half * 2] * Float32(
                                        s_decay[_swiz16(r_i, t_j0)]
                                    )
                                mqk1 = Float32(0.0)
                                if t_j1 <= r_i:
                                    mqk1 = prod[half, row_half * 2 + 1] * Float32(
                                        s_decay[_swiz16(r_i, t_j1)]
                                    )
                                st_global_u32(
                                    _pointer_address(
                                        ws_bf16,
                                        rec_bf16
                                        + Int64(self.rec.mqk // 2 + blk_j * 256)
                                        + (r_i * Int32(16) + c_j0).to(Int64),
                                    ),
                                    pack_f32x2_to_bfloat2(mqk0, mqk1),
                                )
                    else:
                        l_blk_off = Int32(_tri_block_id(blk_i, blk_j) * 256)
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                r_i = gid + Int32((item >> 1) * 8)
                                c_j = Int32(half * 8) + lid * Int32(2) + Int32(item & 1)
                                j_sub = Int32(blk_j * 16) + c_j
                                i_sub = Int32(blk_i * 16) + r_i
                                l_val = Float32(0.0)
                                if j_sub < i_sub:
                                    t_j = j_sub // Int32(H)
                                    t_i = i_sub // Int32(H)
                                    l_val = (
                                        Float32(s_beta[i_sub])
                                        * prod[half, item]
                                        * Float32(s_decay[_swiz16(t_i, t_j)])
                                    )
                                s_L[l_blk_off + _swiz16(r_i, c_j)] = l_val

            cute.arch.sync_threads()

            # Reuse s_raw storage (dead after Gram products) for FP32 inverse A and scratch W.
            s_raw_f32_ptr = cute.recast_ptr(s_raw.iterator, dtype=Float32)
            s_A = cute.make_tensor(
                s_raw_f32_ptr,
                cute.make_layout((tri_blocks * 256,), stride=(1,)),
            )
            s_W = cute.make_tensor(
                s_raw_f32_ptr + Int32(tri_blocks * 256),
                cute.make_layout((max(1, H - 1) * 256,), stride=(1,)),
            )

            # Exact FP32 block-16 triangular inverse A = (I + L)^{-1}.
            # Step 1: invert all H diagonal 16x16 blocks in parallel across warps 0..H-1.
            a_col = cute.make_rmem_tensor((16,), Float32)
            for b_idx in cutlass.range_constexpr(H):
                if (warp == Int32(b_idx)) & (lane < Int32(16)):
                    diag_off = Int32(_tri_block_id(b_idx, b_idx) * 256)
                    for r in cutlass.range_constexpr(16):
                        val = Float32(0.0)
                        if Int32(r) == lane:
                            val = Float32(1.0)
                        elif Int32(r) > lane:
                            acc_v = Float32(0.0)
                            for m in cutlass.range_constexpr(r):
                                acc_v -= (
                                    Float32(s_L[diag_off + _swiz16(Int32(r), Int32(m))])
                                    * a_col[m]
                                )
                            val = acc_v
                        a_col[r] = val
                    for r in cutlass.range_constexpr(16):
                        s_A[diag_off + Int32(r * 16) + lane] = a_col[r]
            cute.arch.sync_threads()

            # Step 2: off-diagonal blocks A[b, c] = -A[b, b] @ (sum_{m=c}^{b-1} L[b, m] @ A[m, c]).
            # Fuse rows (row0, row0 + 8) per thread to reuse each column load of s_A and s_W.
            inv_row0 = tid >> Int32(4)
            inv_row1 = inv_row0 + Int32(8)
            inv_col = tid & Int32(15)
            idx_lo = inv_row0 * Int32(16) + inv_col
            idx_hi = inv_row1 * Int32(16) + inv_col
            for b_idx in cutlass.range_constexpr(1, H):
                for c_idx in cutlass.range_constexpr(b_idx):
                    acc_w0 = Float32(0.0)
                    acc_w1 = Float32(0.0)
                    for m_idx in cutlass.range_constexpr(c_idx, b_idx):
                        l_base = Int32(_tri_block_id(b_idx, m_idx) * 256)
                        a_base_off = Int32(_tri_block_id(m_idx, c_idx) * 256)
                        for k_inner in cutlass.range_constexpr(16):
                            a_val = Float32(
                                s_A[a_base_off + Int32(k_inner * 16) + inv_col]
                            )
                            acc_w0 += (
                                Float32(s_L[l_base + _swiz16(inv_row0, Int32(k_inner))])
                                * a_val
                            )
                            acc_w1 += (
                                Float32(s_L[l_base + _swiz16(inv_row1, Int32(k_inner))])
                                * a_val
                            )
                    s_W[Int32(c_idx * 256) + idx_lo] = acc_w0
                    s_W[Int32(c_idx * 256) + idx_hi] = acc_w1
                cute.arch.sync_threads()
                diag_base = Int32(_tri_block_id(b_idx, b_idx) * 256)
                for c_idx in cutlass.range_constexpr(b_idx):
                    dst_base = Int32(_tri_block_id(b_idx, c_idx) * 256)
                    acc_a0 = Float32(0.0)
                    acc_a1 = Float32(0.0)
                    for k_inner in cutlass.range_constexpr(16):
                        w_val = Float32(
                            s_W[Int32(c_idx * 256 + k_inner * 16) + inv_col]
                        )
                        acc_a0 -= (
                            Float32(
                                s_A[diag_base + inv_row0 * Int32(16) + Int32(k_inner)]
                            )
                            * w_val
                        )
                        acc_a1 -= (
                            Float32(
                                s_A[diag_base + inv_row1 * Int32(16) + Int32(k_inner)]
                            )
                            * w_val
                        )
                    s_A[dst_base + idx_lo] = acc_a0
                    s_A[dst_base + idx_hi] = acc_a1
                cute.arch.sync_threads()

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            # Store BF16 packed lower-triangular blocks of A to workspace (64-bit stores).
            total_inv_vec4 = tri_blocks * 64
            inv_iters = (total_inv_vec4 + _PREPARE_THREADS - 1) // _PREPARE_THREADS
            ws_inv_base = rec_bf16 + Int64(self.rec.inv // 2)
            for entry in cutlass.range_constexpr(inv_iters):
                vec_idx = tid + Int32(entry * _PREPARE_THREADS)
                if cutlass.const_expr(total_inv_vec4 % _PREPARE_THREADS == 0):
                    f0, f1, f2, f3 = ld_shared_v4_f32(raw_addr + vec_idx * Int32(16))
                    st_global_v2_u32(
                        _pointer_address(
                            ws_bf16, ws_inv_base + (vec_idx * Int32(4)).to(Int64)
                        ),
                        pack_f32x2_to_bfloat2(f0, f1),
                        pack_f32x2_to_bfloat2(f2, f3),
                    )
                else:
                    if vec_idx < Int32(total_inv_vec4):
                        f0, f1, f2, f3 = ld_shared_v4_f32(
                            raw_addr + vec_idx * Int32(16)
                        )
                        st_global_v2_u32(
                            _pointer_address(
                                ws_bf16, ws_inv_base + (vec_idx * Int32(4)).to(Int64)
                            ),
                            pack_f32x2_to_bfloat2(f0, f1),
                            pack_f32x2_to_bfloat2(f2, f3),
                        )


class _RecurrenceKernel:
    """Per ``(window, sequence, head, value split)``: tensor-core WY recurrence."""

    def __init__(
        self,
        *,
        heads: int,
        num_householder: int,
        tiles_capacity: int,
        window_tiles: int,
        rows: int,
        v_split: int,
        stages: int,
        checkpoint_export: bool,
        null_state_index: int | None,
        use_pdl: bool = False,
    ) -> None:
        self.heads = int(heads)
        self.num_householder = int(num_householder)
        _r = RecordLayout.for_householder(self.num_householder)
        self.v_hat_bytes = int(self.num_householder) * CHUNK_TOKENS * VALUE_HEAD_DIM * 2
        self.rec = RecordLayout(
            num_householder=_r.num_householder, tri_blocks=_r.tri_blocks,
            q_hat=_r.q_hat, k_hat=_r.k_hat, inv=_r.inv, mqk=_r.mqk,
            beta=_r.beta, lam_sub=_r.lam_sub, lam_r_sub=_r.lam_r_sub,
            lam_tok=_r.lam_tok, lambda_c=_r.lambda_c, head_bytes=_r.head_bytes,
            record_bytes=_r.head_bytes + self.v_hat_bytes,
        )
        self.tiles_capacity = int(tiles_capacity)
        self.window_tiles = int(window_tiles)
        self.rows = int(rows)
        self.v_split = int(v_split)
        self.stages = int(stages)
        self.splits = VALUE_HEAD_DIM // self.v_split
        self.row_groups = self.v_split // 16
        self.mma_warps = self.row_groups
        self.mma_threads = 32 * self.mma_warps
        self.threads = self.mma_threads + 32
        self.stage_bytes = self.rec.stage_bytes(self.v_split)
        self.v_chunks_per_row = self.v_split // 8
        self.checkpoint_export = bool(checkpoint_export)
        self.has_null = null_state_index is not None
        self.null_state_index = 0 if null_state_index is None else int(null_state_index)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _is_null(self, slot: Int64) -> Boolean:
        result = slot < Int64(0)
        if cutlass.const_expr(self.has_null):
            result = result | (slot == Int64(self.null_state_index))
        return result

    @cute.jit
    def _load_state(
        self,
        source: cute.Pointer,
        source_bytes: Int64,
        state_aligned: Boolean,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        tid: Int32,
    ):
        for nb in cutlass.range_constexpr(16):
            kcol = Int32(nb * 8) + tid * Int32(2)
            off0 = base + row0.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            off1 = base + row1.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            if state_aligned:
                acc[nb, 0], acc[nb, 1] = _ld_global_v2_f32(
                    source_bytes + off0 * Int64(4)
                )
                acc[nb, 2], acc[nb, 3] = _ld_global_v2_f32(
                    source_bytes + off1 * Int64(4)
                )
            else:
                acc[nb, 0] = Float32(source[off0])
                acc[nb, 1] = Float32(source[off0 + Int64(1)])
                acc[nb, 2] = Float32(source[off1])
                acc[nb, 3] = Float32(source[off1 + Int64(1)])

    @cute.jit
    def _store_state(
        self,
        target: cute.Pointer,
        target_bytes: Int64,
        state_aligned: Boolean,
        acc: cute.Tensor,
        base: Int64,
        row0: Int32,
        row1: Int32,
        tid: Int32,
    ):
        for nb in cutlass.range_constexpr(16):
            kcol = Int32(nb * 8) + tid * Int32(2)
            off0 = base + row0.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            off1 = base + row1.to(Int64) * Int64(KEY_HEAD_DIM) + kcol.to(Int64)
            if state_aligned:
                st_global_v2_f32(target_bytes + off0 * Int64(4), acc[nb, 0], acc[nb, 1])
                st_global_v2_f32(target_bytes + off1 * Int64(4), acc[nb, 2], acc[nb, 3])
            else:
                target[off0] = acc[nb, 0]
                target[off0 + Int64(1)] = acc[nb, 1]
                target[off1] = acc[nb, 2]
                target[off1 + Int64(1)] = acc[nb, 3]

    @cute.jit
    def _refresh_shadow(self, acc: cute.Tensor, shadow: cute.Tensor):
        for kb in cutlass.range_constexpr(8):
            shadow[kb, 0] = pack_f32x2_to_bfloat2(acc[2 * kb, 0], acc[2 * kb, 1])
            shadow[kb, 1] = pack_f32x2_to_bfloat2(acc[2 * kb, 2], acc[2 * kb, 3])
            shadow[kb, 2] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 0], acc[2 * kb + 1, 1]
            )
            shadow[kb, 3] = pack_f32x2_to_bfloat2(
                acc[2 * kb + 1, 2], acc[2 * kb + 1, 3]
            )

    @cute.jit
    def _issue_tile(
        self,
        ws: cute.Pointer,
        v: cute.Pointer,
        v_aligned: Boolean,
        stage_addr: Int32,
        local_tile: Int32,
        head: Int32,
        token_base: Int32,
        rows_live: Int32,
        split_elements: Int64,
        v_stride: Int64,
        full_bar_u32: Int32,
        full_bar_ptr: cute.Pointer,
        lane: Int32,
    ):
        H = self.num_householder
        chunks_per_row = self.v_chunks_per_row
        total_v_chunks = CHUNK_TOKENS * H * chunks_per_row
        v_addr = stage_addr + Int32(self.rec.head_bytes)
        if True:
            for item in cutlass.range_constexpr(total_v_chunks // 32):
                chunk = lane + Int32(item * 32)
                sub = chunk // Int32(chunks_per_row)
                col8 = chunk % Int32(chunks_per_row)
                blk = sub // Int32(CHUNK_TOKENS)
                r = sub % Int32(CHUNK_TOKENS)
                t_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                src_bytes = Int32(16)
                if t_rel >= rows_live:
                    src_bytes = Int32(0)
                live_t = cutlass.min(t_rel, cutlass.max(rows_live - Int32(1), Int32(0)))
                ws_vhat_byte = (
                    (local_tile * Int32(self.heads) + head).to(Int64) * Int64(self.rec.record_bytes)
                    + Int64(self.rec.head_bytes)
                    + (sub * Int32(VALUE_HEAD_DIM)).to(Int64) * Int64(2)
                    + split_elements * Int64(2)
                    + (col8 * Int32(8)).to(Int64) * Int64(2)
                )
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                _cp_async_16_zfill(dst, _pointer_address(ws, ws_vhat_byte), src_bytes)
            _cp_async_mbarrier_arrive_noinc(full_bar_u32)
        else:
            for item in cutlass.range_constexpr(total_v_chunks // 32):
                chunk = lane + Int32(item * 32)
                sub = chunk // Int32(chunks_per_row)
                col8 = chunk % Int32(chunks_per_row)
                blk = sub // Int32(CHUNK_TOKENS)
                r = sub % Int32(CHUNK_TOKENS)
                t_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                for e in cutlass.range_constexpr(8):
                    val = BFloat16(0.0)
                    if t_rel < rows_live:
                        elem = (
                            (token_base + t_rel).to(Int64) * v_stride
                            + (head * Int32(H) + h_idx).to(Int64)
                            * Int64(VALUE_HEAD_DIM)
                            + split_elements
                            + (col8 * Int32(8) + Int32(e)).to(Int64)
                        )
                        val = BFloat16(v[elem])
                    _st_shared_bf16(dst + Int32(e * 2), val)
            cute.arch.sync_warp()
            cute.arch.mbarrier_arrive(full_bar_ptr)

        if lane == Int32(0):
            record = local_tile.to(Int64) * Int64(self.heads) + head.to(Int64)
            record_base = record * Int64(self.rec.record_bytes)
            cute.arch.fence_acq_rel_cta()
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_bar_ptr, Int32(self.rec.head_bytes)
            )
            cute.arch.fence_proxy("async.global")
            cp_async_bulk_g2s_mbar(
                stage_addr,
                _pointer_address(ws, record_base),
                Int32(self.rec.head_bytes),
                full_bar_u32,
            )

    @cute.jit
    def __call__(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        init_stride: Int64,
        final_stride: Int64,
        cp_stride: Int64,
        window: Int32,
        seq_capacity: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            v,
            cu_seqlens,
            band_base,
            sorted_seq,
            window_table,
            initial_indices,
            final_indices,
            checkpoint_indices,
            checkpoint_offsets,
            num_seqs,
            ws,
            recurrent_state,
            output,
            v_stride,
            out_stride,
            slot_stride,
            init_stride,
            final_stride,
            cp_stride,
            window,
            seq_capacity,
        ).launch(
            grid=(self.heads * self.splits, self.rows, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        v: cute.Pointer,
        cu_seqlens: cute.Pointer,
        band_base: cute.Pointer,
        sorted_seq: cute.Pointer,
        window_table: cute.Pointer,
        initial_indices: cute.Pointer,
        final_indices: cute.Pointer,
        checkpoint_indices: cute.Pointer,
        checkpoint_offsets: cute.Pointer,
        num_seqs: cute.Pointer,
        ws: cute.Pointer,
        recurrent_state: cute.Pointer,
        output: cute.Pointer,
        v_stride: Int64,
        out_stride: Int64,
        slot_stride: Int64,
        init_stride: Int64,
        final_stride: Int64,
        cp_stride: Int64,
        window: Int32,
        seq_capacity: Int32,
    ):
        bx, by, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        bx, by, thread = Int32(bx), Int32(by), Int32(thread)
        head = bx // Int32(self.splits)
        split = bx % Int32(self.splits)
        warp = thread // Int32(32)
        lane = thread % Int32(32)
        gid = lane >> Int32(2)
        tid = lane & Int32(3)
        matrix = lane >> Int32(3)
        matrix_row = lane & Int32(7)
        is_producer = warp == Int32(self.mma_warps)
        group = cutlass.min(warp, Int32(self.mma_warps - 1))

        H = self.num_householder
        vd = self.v_split
        # Pre-wait setup and _load_state reads are ordered after _PrologueKernel
        # and the prior window's _RecurrenceKernel because _PrepareKernel
        # unconditionally executes griddepcontrol_wait() at entry before
        # emitting launch_dependents() or exiting, while writing only ``ws``
        # (which this kernel does not read until after its own wait).
        live_seqs = cutlass.max(
            Int32(0), cutlass.min(num_seqs[Int32(0)].to(Int32), seq_capacity)
        )
        window_begin = window * Int32(self.window_tiles)
        window_end = window_begin + Int32(self.window_tiles)
        total_tiles = band_base[Int32(self.tiles_capacity + 1)].to(Int32)
        tiled_seqs = band_base[Int32(1)].to(Int32)

        band_a = window_table[window * Int32(2)].to(Int32)
        first_rank = window_table[window * Int32(2) + Int32(1)].to(Int32)
        seg1 = band_base[band_a + Int32(1)].to(Int32) - window_begin
        if window_begin >= total_tiles:
            first_rank = Int32(0)
            seg1 = Int32(0)
        rank = Int32(-1)
        l_begin = Int32(0)
        if by < seg1:
            rank = first_rank + by
            l_begin = band_a
        elif by - seg1 < first_rank:
            rank = by - seg1
            l_begin = band_a + Int32(1)

        seq = Int32(0)
        start = Int32(0)
        end = Int32(0)
        tiles_s = Int32(0)
        if rank >= Int32(0):
            seq = sorted_seq[rank].to(Int32)
            start = cu_seqlens[seq].to(Int32)
            end = cu_seqlens[seq + Int32(1)].to(Int32)
            tiles_s = cutlass.min(
                (cutlass.max(Int32(0), end - start) + Int32(CHUNK_TOKENS - 1))
                // Int32(CHUNK_TOKENS),
                Int32(self.tiles_capacity),
            )
            l_begin = cutlass.min(l_begin, tiles_s)

        allocator = cutlass.memory.SmemAllocator()
        s_band = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.window_tiles + 1,), stride=(1,)),
            byte_alignment=16,
        )
        s_stage = allocator.allocate_tensor(
            element_type=cutlass.Int8,
            layout=cute.make_layout((self.stages * self.stage_bytes,), stride=(1,)),
            byte_alignment=128,
        )
        mbar = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((2 * self.stages,), stride=(1,)),
            byte_alignment=8,
        )
        stage_base = shared_ptr_to_u32(s_stage.iterator)
        full_bar = mbar.iterator
        empty_bar = mbar.iterator + self.stages
        if thread == Int32(0):
            for stage_idx in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(full_bar + stage_idx, Int32(33))
                cute.arch.mbarrier_init(empty_bar + stage_idx, Int32(self.mma_warps))
        cute.arch.mbarrier_init_fence()
        if rank >= Int32(0):
            entry = thread
            while entry < Int32(self.window_tiles + 1):
                band = cutlass.min(l_begin + entry, Int32(self.tiles_capacity + 1))
                s_band[entry] = band_base[band].to(Int32)
                entry += Int32(self.threads)
        cute.arch.sync_threads()

        l_end = l_begin
        if rank >= Int32(0):
            span = cutlass.min(tiles_s - l_begin, Int32(self.window_tiles))
            low = Int32(0)
            high = span
            while high > low:
                mid = (low + high) >> Int32(1)
                if s_band[mid] + rank >= window_end:
                    high = mid
                else:
                    low = mid + Int32(1)
            l_end = l_begin + low
        has_tiles = l_end > l_begin

        split_elements = (split * Int32(vd)).to(Int64)
        head_base = head.to(Int64) * Int64(VALUE_HEAD_DIM * KEY_HEAD_DIM)
        head_v_off = head.to(Int64) * Int64(VALUE_HEAD_DIM)
        state_base_bytes = Int64(recurrent_state.toint())
        state_aligned = ((state_base_bytes & Int64(7)) == Int64(0)) & (
            (slot_stride & Int64(1)) == Int64(0)
        )
        v_base_bytes = Int64(v.toint())
        v_aligned = ((v_base_bytes & Int64(15)) == Int64(0)) & (
            (v_stride & Int64(7)) == Int64(0)
        )
        out_base_bytes = Int64(output.toint())
        out_aligned = ((out_base_bytes & Int64(15)) == Int64(0)) & (
            (out_stride & Int64(7)) == Int64(0)
        )

        if is_producer:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            prod_phase = Int32(1)
            count = Int32(0)
            if has_tiles:
                step = Int32(0)
                while step < l_end - l_begin:
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    local_tile = s_band[step] + rank - window_begin
                    if lane == Int32(0):
                        cute.arch.mbarrier_wait(empty_bar + stage, phase=prod_phase)
                    cute.arch.sync_warp()
                    token_base = start + local * Int32(CHUNK_TOKENS)
                    rows_live = cutlass.min(Int32(CHUNK_TOKENS), end - token_base)
                    self._issue_tile(
                        ws,
                        v,
                        v_aligned,
                        stage_base + stage * Int32(self.stage_bytes),
                        local_tile,
                        head,
                        token_base,
                        rows_live,
                        split_elements,
                        v_stride,
                        shared_ptr_to_u32(full_bar + stage),
                        full_bar + stage,
                        lane,
                    )
                    if stage == Int32(self.stages - 1):
                        prod_phase = prod_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)
        else:
            row_local0 = group * Int32(16) + gid
            row0 = split * Int32(vd) + row_local0
            row1 = row0 + Int32(8)
            acc = cute.make_rmem_tensor((16, 4), Float32)
            shadow = cute.make_rmem_tensor((8, 4), Uint32)
            a_vp = cute.make_rmem_tensor((H, 4), Uint32)
            u_blk = cute.make_rmem_tensor((2, 4), Float32)
            parts = cute.make_rmem_tensor((2, 4), Float32)
            cons_phase = Int32(0)
            count = Int32(0)
            final = Int64(-1)
            checkpoint = Int64(-1)
            cp_offset = Int32(0)

            if has_tiles:
                initial = Int64(initial_indices[seq.to(Int64) * init_stride])
                final = Int64(final_indices[seq.to(Int64) * final_stride])
                if cutlass.const_expr(self.checkpoint_export):
                    checkpoint = Int64(checkpoint_indices[seq.to(Int64) * cp_stride])
                    cp_offset = checkpoint_offsets[seq].to(Int32)

                for nb in cutlass.range_constexpr(16):
                    acc[nb, 0] = Float32(0.0)
                    acc[nb, 1] = Float32(0.0)
                    acc[nb, 2] = Float32(0.0)
                    acc[nb, 3] = Float32(0.0)

                if l_begin == Int32(0):
                    if not self._is_null(initial):
                        self._load_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            initial * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )
                else:
                    if not self._is_null(final):
                        self._load_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            final * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            if has_tiles:
                tok_a = (matrix >> Int32(1)) * Int32(8) + matrix_row
                v_tok = (matrix & Int32(1)) * Int32(8) + matrix_row
                square_row = (matrix >> Int32(1)) * Int32(8) + matrix_row
                square_addr = square_row * Int32(32) + (matrix & Int32(1)) * Int32(16)
                tok_d = (matrix & Int32(1)) * Int32(8) + matrix_row

                step = Int32(0)
                while step < l_end - l_begin:
                    local = l_begin + step
                    stage = count % Int32(self.stages)
                    token_base = start + local * Int32(CHUNK_TOKENS)
                    rows_live = cutlass.min(Int32(CHUNK_TOKENS), end - token_base)
                    self._refresh_shadow(acc, shadow)
                    cute.arch.mbarrier_wait(full_bar + stage, phase=cons_phase)

                    stage_addr = stage_base + stage * Int32(self.stage_bytes)
                    q_hat_addr = stage_addr + Int32(self.rec.q_hat)
                    k_hat_addr = stage_addr + Int32(self.rec.k_hat)
                    inv_addr = stage_addr + Int32(self.rec.inv)
                    mqk_addr = stage_addr + Int32(self.rec.mqk)
                    beta_addr = stage_addr + Int32(self.rec.beta)
                    lam_sub_addr = stage_addr + Int32(self.rec.lam_sub)
                    lam_r_sub_addr = stage_addr + Int32(self.rec.lam_r_sub)
                    lam_tok_addr = stage_addr + Int32(self.rec.lam_tok)
                    lam_c_addr = stage_addr + Int32(self.rec.lambda_c)
                    v_addr = stage_addr + Int32(self.rec.head_bytes)

                    # Phase A: V'[blk]^T = (V[blk]^T - (S @ K_HAT[blk]^T) * lam_sub) * beta
                    for blk in cutlass.range_constexpr(H):
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                parts[half, item] = Float32(0.0)
                        k_blk_addr = k_hat_addr + Int32(blk * 4096)
                        for kb in cutlass.range_constexpr(8):
                            logical_chunk = Int32(kb * 2) + (matrix & Int32(1))
                            physical = logical_chunk ^ (tok_a & Int32(7))
                            b0, b1, b2, b3 = ldmatrix_m8n8x4_b16(
                                k_blk_addr + tok_a * Int32(256) + physical * Int32(16)
                            )
                            parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    parts[0, 0],
                                    parts[0, 1],
                                    parts[0, 2],
                                    parts[0, 3],
                                    shadow[kb, 0],
                                    shadow[kb, 1],
                                    shadow[kb, 2],
                                    shadow[kb, 3],
                                    b0,
                                    b1,
                                )
                            )
                            parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    parts[1, 0],
                                    parts[1, 1],
                                    parts[1, 2],
                                    parts[1, 3],
                                    shadow[kb, 0],
                                    shadow[kb, 1],
                                    shadow[kb, 2],
                                    shadow[kb, 3],
                                    b2,
                                    b3,
                                )
                            )
                        r0, r1, r2, r3 = ldmatrix_m8n8x4_trans_b16(
                            v_addr
                            + (Int32(blk * self.row_groups) + group) * Int32(512)
                            + v_tok * Int32(32)
                            + (matrix >> Int32(1)) * Int32(16)
                        )
                        v00, v01 = _bf16x2_to_f32x2(r0)
                        v10, v11 = _bf16x2_to_f32x2(r1)
                        v02, v03 = _bf16x2_to_f32x2(r2)
                        v12, v13 = _bf16x2_to_f32x2(r3)
                        blk_f32_off = Int32(blk * 64) + tid * Int32(8)
                        beta00, beta01 = _ld_shared_v2_f32(beta_addr + blk_f32_off)
                        beta10, beta11 = _ld_shared_v2_f32(
                            beta_addr + blk_f32_off + Int32(32)
                        )
                        lam00, lam01 = _ld_shared_v2_f32(lam_sub_addr + blk_f32_off)
                        lam10, lam11 = _ld_shared_v2_f32(
                            lam_sub_addr + blk_f32_off + Int32(32)
                        )
                        vp00 = (v00 - parts[0, 0] * lam00) * beta00
                        vp01 = (v01 - parts[0, 1] * lam01) * beta01
                        vp02 = (v02 - parts[0, 2] * lam00) * beta00
                        vp03 = (v03 - parts[0, 3] * lam01) * beta01
                        vp10 = (v10 - parts[1, 0] * lam10) * beta10
                        vp11 = (v11 - parts[1, 1] * lam11) * beta11
                        vp12 = (v12 - parts[1, 2] * lam10) * beta10
                        vp13 = (v13 - parts[1, 3] * lam11) * beta11
                        a_vp[blk, 0] = pack_f32x2_to_bfloat2(vp00, vp01)
                        a_vp[blk, 1] = pack_f32x2_to_bfloat2(vp02, vp03)
                        a_vp[blk, 2] = pack_f32x2_to_bfloat2(vp10, vp11)
                        a_vp[blk, 3] = pack_f32x2_to_bfloat2(vp12, vp13)

                    # Phase C1: O_base^T = (S @ Q_HAT^T) * diag(lam_tok).
                    # Hoisted immediately after Phase A so shadow dies before Phase B/D.
                    for half in cutlass.range_constexpr(2):
                        for item in cutlass.range_constexpr(4):
                            parts[half, item] = Float32(0.0)
                    for kb in cutlass.range_constexpr(8):
                        logical_chunk = Int32(kb * 2) + (matrix & Int32(1))
                        physical = logical_chunk ^ (tok_a & Int32(7))
                        q0, q1, q2, q3 = ldmatrix_m8n8x4_b16(
                            q_hat_addr + tok_a * Int32(256) + physical * Int32(16)
                        )
                        parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[0, 0],
                                parts[0, 1],
                                parts[0, 2],
                                parts[0, 3],
                                shadow[kb, 0],
                                shadow[kb, 1],
                                shadow[kb, 2],
                                shadow[kb, 3],
                                q0,
                                q1,
                            )
                        )
                        parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[1, 0],
                                parts[1, 1],
                                parts[1, 2],
                                parts[1, 3],
                                shadow[kb, 0],
                                shadow[kb, 1],
                                shadow[kb, 2],
                                shadow[kb, 3],
                                q2,
                                q3,
                            )
                        )
                    lt00, lt01 = _ld_shared_v2_f32(lam_tok_addr + tid * Int32(8))
                    lt10, lt11 = _ld_shared_v2_f32(
                        lam_tok_addr + tid * Int32(8) + Int32(32)
                    )
                    parts[0, 0] = parts[0, 0] * lt00
                    parts[0, 1] = parts[0, 1] * lt01
                    parts[0, 2] = parts[0, 2] * lt00
                    parts[0, 3] = parts[0, 3] * lt01
                    parts[1, 0] = parts[1, 0] * lt10
                    parts[1, 1] = parts[1, 1] * lt11
                    parts[1, 2] = parts[1, 2] * lt10
                    parts[1, 3] = parts[1, 3] * lt11

                    # Phase D scale: S <- lambda_c * S.
                    scalar_lambda = ld_shared_f32(lam_c_addr)
                    for nb in cutlass.range_constexpr(16):
                        acc[nb, 0] = acc[nb, 0] * scalar_lambda
                        acc[nb, 1] = acc[nb, 1] * scalar_lambda
                        acc[nb, 2] = acc[nb, 2] * scalar_lambda
                        acc[nb, 3] = acc[nb, 3] * scalar_lambda

                    # Fused Phase B + C2 + D per Householder block:
                    # U[blk_i]^T = sum_{blk_j <= blk_i} V'[blk_j]^T @ A[blk_i, blk_j]^T
                    # O^T += U[blk_i]^T @ M_qk[blk_i]^T
                    # S += (U[blk_i]^T * diag(lam_r_sub)) @ K_HAT[blk_i]
                    for blk_i in cutlass.range_constexpr(H):
                        for half in cutlass.range_constexpr(2):
                            for item in cutlass.range_constexpr(4):
                                u_blk[half, item] = Float32(0.0)
                        for blk_j in cutlass.range_constexpr(blk_i + 1):
                            inv_blk_addr = inv_addr + Int32(
                                _tri_block_id(blk_i, blk_j) * 512
                            )
                            i0, i1, i2, i3 = ldmatrix_m8n8x4_b16(
                                inv_blk_addr + square_addr
                            )
                            u_blk[0, 0], u_blk[0, 1], u_blk[0, 2], u_blk[0, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    u_blk[0, 0],
                                    u_blk[0, 1],
                                    u_blk[0, 2],
                                    u_blk[0, 3],
                                    a_vp[blk_j, 0],
                                    a_vp[blk_j, 1],
                                    a_vp[blk_j, 2],
                                    a_vp[blk_j, 3],
                                    i0,
                                    i1,
                                )
                            )
                            u_blk[1, 0], u_blk[1, 1], u_blk[1, 2], u_blk[1, 3] = (
                                bf16_mma_m16n8k16_f32(
                                    u_blk[1, 0],
                                    u_blk[1, 1],
                                    u_blk[1, 2],
                                    u_blk[1, 3],
                                    a_vp[blk_j, 0],
                                    a_vp[blk_j, 1],
                                    a_vp[blk_j, 2],
                                    a_vp[blk_j, 3],
                                    i2,
                                    i3,
                                )
                            )
                        au0 = pack_f32x2_to_bfloat2(u_blk[0, 0], u_blk[0, 1])
                        au1 = pack_f32x2_to_bfloat2(u_blk[0, 2], u_blk[0, 3])
                        au2 = pack_f32x2_to_bfloat2(u_blk[1, 0], u_blk[1, 1])
                        au3 = pack_f32x2_to_bfloat2(u_blk[1, 2], u_blk[1, 3])
                        m0, m1, m2, m3 = ldmatrix_m8n8x4_b16(
                            mqk_addr + Int32(blk_i * 512) + square_addr
                        )
                        parts[0, 0], parts[0, 1], parts[0, 2], parts[0, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[0, 0],
                                parts[0, 1],
                                parts[0, 2],
                                parts[0, 3],
                                au0,
                                au1,
                                au2,
                                au3,
                                m0,
                                m1,
                            )
                        )
                        parts[1, 0], parts[1, 1], parts[1, 2], parts[1, 3] = (
                            bf16_mma_m16n8k16_f32(
                                parts[1, 0],
                                parts[1, 1],
                                parts[1, 2],
                                parts[1, 3],
                                au0,
                                au1,
                                au2,
                                au3,
                                m2,
                                m3,
                            )
                        )
                        if cutlass.const_expr(blk_i == H - 1):
                            # Reuse group's block-0 V tile (already consumed in Phase A)
                            # to transpose and store output while overlapping with the
                            # final block's state update.
                            out_tile_addr = (
                                v_addr
                                + group * Int32(512)
                                + v_tok * Int32(32)
                                + (matrix >> Int32(1)) * Int32(16)
                            )
                            _stmatrix_x4_trans(
                                out_tile_addr,
                                pack_f32x2_to_bfloat2(parts[0, 0], parts[0, 1]),
                                pack_f32x2_to_bfloat2(parts[1, 0], parts[1, 1]),
                                pack_f32x2_to_bfloat2(parts[0, 2], parts[0, 3]),
                                pack_f32x2_to_bfloat2(parts[1, 2], parts[1, 3]),
                            )
                            cute.arch.sync_warp()
                            store_row = lane >> Int32(1)
                            store_chunk = group * Int32(2) + (lane & Int32(1))
                            if store_row < rows_live:
                                copy_addr = (
                                    v_addr
                                    + group * Int32(512)
                                    + store_row * Int32(32)
                                    + (lane & Int32(1)) * Int32(16)
                                )
                                c0, c1, c2, c3 = ld_shared_v4_u32(copy_addr)
                                o_elem = (
                                    (token_base + store_row).to(Int64) * out_stride
                                    + head_v_off
                                    + split_elements
                                    + (store_chunk * Int32(8)).to(Int64)
                                )
                                if out_aligned:
                                    st_global_v4_u32(
                                        _pointer_address(output, o_elem), c0, c1, c2, c3
                                    )
                                else:
                                    f0, f1 = _bf16x2_to_f32x2(c0)
                                    f2, f3 = _bf16x2_to_f32x2(c1)
                                    f4, f5 = _bf16x2_to_f32x2(c2)
                                    f6, f7 = _bf16x2_to_f32x2(c3)
                                    output[o_elem + Int64(0)] = BFloat16(f0)
                                    output[o_elem + Int64(1)] = BFloat16(f1)
                                    output[o_elem + Int64(2)] = BFloat16(f2)
                                    output[o_elem + Int64(3)] = BFloat16(f3)
                                    output[o_elem + Int64(4)] = BFloat16(f4)
                                    output[o_elem + Int64(5)] = BFloat16(f5)
                                    output[o_elem + Int64(6)] = BFloat16(f6)
                                    output[o_elem + Int64(7)] = BFloat16(f7)

                        blk_f32_off = Int32(blk_i * 64) + tid * Int32(8)
                        lr00, lr01 = _ld_shared_v2_f32(lam_r_sub_addr + blk_f32_off)
                        lr10, lr11 = _ld_shared_v2_f32(
                            lam_r_sub_addr + blk_f32_off + Int32(32)
                        )
                        ur0 = pack_f32x2_to_bfloat2(
                            u_blk[0, 0] * lr00, u_blk[0, 1] * lr01
                        )
                        ur1 = pack_f32x2_to_bfloat2(
                            u_blk[0, 2] * lr00, u_blk[0, 3] * lr01
                        )
                        ur2 = pack_f32x2_to_bfloat2(
                            u_blk[1, 0] * lr10, u_blk[1, 1] * lr11
                        )
                        ur3 = pack_f32x2_to_bfloat2(
                            u_blk[1, 2] * lr10, u_blk[1, 3] * lr11
                        )
                        k_blk_addr = k_hat_addr + Int32(blk_i * 4096)
                        for pair in cutlass.range_constexpr(8):
                            logical_chunk = Int32(pair * 2) + (matrix >> Int32(1))
                            physical = logical_chunk ^ (tok_d & Int32(7))
                            k0, k1, k2, k3 = ldmatrix_m8n8x4_trans_b16(
                                k_blk_addr + tok_d * Int32(256) + physical * Int32(16)
                            )
                            (
                                acc[2 * pair, 0],
                                acc[2 * pair, 1],
                                acc[2 * pair, 2],
                                acc[2 * pair, 3],
                            ) = bf16_mma_m16n8k16_f32(
                                acc[2 * pair, 0],
                                acc[2 * pair, 1],
                                acc[2 * pair, 2],
                                acc[2 * pair, 3],
                                ur0,
                                ur1,
                                ur2,
                                ur3,
                                k0,
                                k1,
                            )
                            (
                                acc[2 * pair + 1, 0],
                                acc[2 * pair + 1, 1],
                                acc[2 * pair + 1, 2],
                                acc[2 * pair + 1, 3],
                            ) = bf16_mma_m16n8k16_f32(
                                acc[2 * pair + 1, 0],
                                acc[2 * pair + 1, 1],
                                acc[2 * pair + 1, 2],
                                acc[2 * pair + 1, 3],
                                ur0,
                                ur1,
                                ur2,
                                ur3,
                                k2,
                                k3,
                            )

                    # Fence generic SMEM reads before releasing stage to producer.
                    cute.arch.fence_view_async_shared()
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive(empty_bar + stage)
                    if stage == Int32(self.stages - 1):
                        cons_phase = cons_phase ^ Int32(1)
                    count += Int32(1)
                    step += Int32(1)

                    if cutlass.const_expr(self.checkpoint_export):
                        if (
                            (cp_offset > Int32(0))
                            & (rows_live == Int32(CHUNK_TOKENS))
                            & ((local + Int32(1)) * Int32(CHUNK_TOKENS) == cp_offset)
                        ):
                            if not self._is_null(checkpoint):
                                self._store_state(
                                    recurrent_state,
                                    state_base_bytes,
                                    state_aligned,
                                    acc,
                                    checkpoint * slot_stride + head_base,
                                    row0,
                                    row1,
                                    tid,
                                )

            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()

            if has_tiles:
                if not self._is_null(final):
                    self._store_state(
                        recurrent_state,
                        state_base_bytes,
                        state_aligned,
                        acc,
                        final * slot_stride + head_base,
                        row0,
                        row1,
                        tid,
                    )

            # Empty sequences (zero length) copy initial state to final state in window 0.
            if window == Int32(0):
                empty_rank = tiled_seqs + by
                while empty_rank < live_seqs:
                    empty_seq = sorted_seq[empty_rank].to(Int32)
                    e_init = Int64(initial_indices[empty_seq.to(Int64) * init_stride])
                    e_final = Int64(final_indices[empty_seq.to(Int64) * final_stride])
                    if not self._is_null(e_final):
                        for nb in cutlass.range_constexpr(16):
                            acc[nb, 0] = Float32(0.0)
                            acc[nb, 1] = Float32(0.0)
                            acc[nb, 2] = Float32(0.0)
                            acc[nb, 3] = Float32(0.0)
                        if not self._is_null(e_init):
                            self._load_state(
                                recurrent_state,
                                state_base_bytes,
                                state_aligned,
                                acc,
                                e_init * slot_stride + head_base,
                                row0,
                                row1,
                                tid,
                            )
                        self._store_state(
                            recurrent_state,
                            state_base_bytes,
                            state_aligned,
                            acc,
                            e_final * slot_stride + head_base,
                            row0,
                            row1,
                            tid,
                        )
                    empty_rank += Int32(self.rows)


def compile_prefill_kernels(
    layout,
    query,
    ordinal: int,
    *,
    use_pdl: bool | None = None,
) -> tuple:
    """Compile prologue, prepare, and recurrence kernels for one GDP prefill plan."""
    caps = layout.caps
    pdl = _pdl_enabled(ordinal) if use_pdl is None else bool(use_pdl)
    a_type = _numeric_type(getattr(torch, query.a_dtype))
    b_type = _numeric_type(getattr(torch, query.b_dtype))
    a_log_type = _numeric_type(getattr(torch, query.a_log_dtype))
    dt_bias_type = _numeric_type(getattr(torch, query.dt_bias_dtype))
    idx_type = _numeric_type(getattr(torch, query.state_indices_dtype))

    # 1. Prologue
    p_key = (
        caps.max_seqs,
        caps.tiles_capacity,
        layout.window_tiles,
        layout.max_windows,
        pdl,
    )
    p_cache = (ordinal, *p_key)
    prologue_fn = _PROLOGUE_CACHE.get(p_cache)
    if prologue_fn is None:
        pk = _PrologueKernel(
            max_seqs=caps.max_seqs,
            tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles,
            max_windows=layout.max_windows,
            use_pdl=pdl,
        )
        raise_if_kernel_resolution_frozen("cute.compile", target=pk, cache_key=p_cache)
        raw_p = b12x_compile(
            pk,
            *(_fake_pointer(Int32) for _ in range(8)),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.prologue", 2, p_key
            ),
        )

        def launch_prologue(binding) -> None:
            raw_p(
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.num_seqs, Int32),
                _pointer(binding.band_base, Int32),
                _pointer(binding.sorted_seq, Int32),
                _pointer(binding.rank_of, Int32),
                _pointer(binding.pos_seq, Int32),
                _pointer(binding.pos_local, Int32),
                _pointer(binding.window_table, Int32),
                binding.seq_capacity,
                current_cuda_stream(),
            )

        attach_programs(launch_prologue, raw_p)
        _PROLOGUE_CACHE[p_cache] = launch_prologue
        prologue_fn = launch_prologue

    # 2. Prepare
    prep_key = (
        caps.heads,
        caps.num_householder,
        caps.tiles_capacity,
        layout.window_tiles,
        caps.qk_l2norm,
        caps.fused_gate,
        query.a_dtype,
        query.b_dtype,
        query.a_log_dtype,
        query.dt_bias_dtype,
        pdl,
    )
    prep_cache = (ordinal, *prep_key)
    prepare_fn = _PREPARE_CACHE.get(prep_cache)
    if prepare_fn is None:
        prepk = _PrepareKernel(
            heads=caps.heads,
            num_householder=caps.num_householder,
            tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles,
            qk_l2norm=caps.qk_l2norm,
            fused_gate=caps.fused_gate,
            use_pdl=pdl,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=prepk, cache_key=prep_cache
        )
        raw_prep = b12x_compile(
            prepk,
            _fake_pointer(BFloat16),
            _fake_pointer(BFloat16),
            _fake_pointer(a_type),
            _fake_pointer(b_type),
            _fake_pointer(a_log_type),
            _fake_pointer(dt_bias_type),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(BFloat16),
            _fake_pointer(Float32),
            *(Int64(1) for _ in range(4)),
            Float32(1.0),
            Float32(1e-6),
            Int32(0),
            Float32(0.0),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.prepare", 2, prep_key
            ),
        )

        def launch_prepare(
            binding,
            *,
            scale: float,
            eps: float,
            decay_lower_bound: float | None,
            window: int,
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
            raw_prep(
                _pointer(binding.q, BFloat16),
                _pointer(binding.k, BFloat16),
                _pointer(binding.a, a_type),
                _pointer(binding.b, b_type),
                a_log_ptr,
                dt_bias_ptr,
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.pos_seq, Int32),
                _pointer(binding.pos_local, Int32),
                _pointer(binding.ws, BFloat16),
                _pointer(binding.ws, Float32),
                binding.q.stride(0),
                binding.k.stride(0),
                binding.a.stride(0),
                binding.b.stride(0),
                float(scale),
                float(eps),
                has_lb,
                lb_val,
                int(window),
                current_cuda_stream(),
            )

        attach_programs(launch_prepare, raw_prep)
        _PREPARE_CACHE[prep_cache] = launch_prepare
        prepare_fn = launch_prepare

    # 3. Recurrence
    rec_key = (
        caps.heads,
        caps.num_householder,
        caps.tiles_capacity,
        layout.window_tiles,
        layout.recurrence_rows,
        layout.v_split,
        layout.stages,
        caps.checkpoint_export,
        caps.null_state_index,
        query.state_indices_dtype,
        pdl,
    )
    rec_cache = (ordinal, *rec_key)
    recurrence_fn = _RECURRENCE_CACHE.get(rec_cache)
    if recurrence_fn is None:
        rk = _RecurrenceKernel(
            heads=caps.heads,
            num_householder=caps.num_householder,
            tiles_capacity=caps.tiles_capacity,
            window_tiles=layout.window_tiles,
            rows=layout.recurrence_rows,
            v_split=layout.v_split,
            stages=layout.stages,
            checkpoint_export=caps.checkpoint_export,
            null_state_index=caps.null_state_index,
            use_pdl=pdl,
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile", target=rk, cache_key=rec_cache
        )
        raw_rec = b12x_compile(
            rk,
            _fake_pointer(BFloat16),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(idx_type),
            _fake_pointer(idx_type),
            _fake_pointer(idx_type),
            _fake_pointer(Int32),
            _fake_pointer(Int32),
            _fake_pointer(cutlass.Int8),
            _fake_pointer(Float32),
            _fake_pointer(BFloat16),
            *(Int64(1) for _ in range(6)),
            Int32(0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "sequence.gdp_prefill.recurrence", 2, rec_key
            ),
        )

        def launch_recurrence(binding, *, window: int) -> None:
            cp_idx_ptr = (
                _pointer(binding.checkpoint_state_indices, idx_type)
                if binding.checkpoint_state_indices is not None
                else _fake_pointer(idx_type)
            )
            cp_off_ptr = (
                _pointer(binding.checkpoint_offsets, Int32)
                if binding.checkpoint_offsets is not None
                else _fake_pointer(Int32)
            )
            cp_stride = (
                binding.checkpoint_state_indices.stride(0)
                if binding.checkpoint_state_indices is not None
                else 1
            )
            raw_rec(
                _pointer(binding.v, BFloat16),
                _pointer(binding.cu_seqlens, Int32),
                _pointer(binding.band_base, Int32),
                _pointer(binding.sorted_seq, Int32),
                _pointer(binding.window_table, Int32),
                _pointer(binding.initial_state_indices, idx_type),
                _pointer(binding.final_state_indices, idx_type),
                cp_idx_ptr,
                cp_off_ptr,
                _pointer(binding.num_seqs, Int32),
                _pointer(binding.ws, cutlass.Int8),
                _pointer(binding.recurrent_state, Float32),
                _pointer(binding.output, BFloat16),
                binding.v.stride(0),
                binding.output.stride(0),
                binding.recurrent_state.stride(0),
                binding.initial_state_indices.stride(0),
                binding.final_state_indices.stride(0),
                cp_stride,
                int(window),
                binding.seq_capacity,
                current_cuda_stream(),
            )

        attach_programs(launch_recurrence, raw_rec)
        _RECURRENCE_CACHE[rec_cache] = launch_recurrence
        recurrence_fn = launch_recurrence

    return (prologue_fn, prepare_fn, recurrence_fn)


def run_prefill(
    binding,
    *,
    programs: tuple,
    scale: float,
    eps: float,
    decay_lower_bound: float | None,
    windows: int,
) -> None:
    prologue, prepare, recurrence = programs
    prologue(binding)
    for window in range(windows):
        prepare(
            binding,
            scale=scale,
            eps=eps,
            decay_lower_bound=decay_lower_bound,
            window=window,
        )
        recurrence(binding, window=window)


def clear_caches() -> None:
    _PROLOGUE_CACHE.clear()
    _PREPARE_CACHE.clear()
    _RECURRENCE_CACHE.clear()


__all__ = ["clear_caches", "compile_prefill_kernels", "run_prefill"]
