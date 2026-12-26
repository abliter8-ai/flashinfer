"""Tensor-core GEMV for up to 32 BF16 rows.

Three complementary single-launch kernels share the ``tc`` backend:

- ``SingleRowTCGemvKernel`` (used for narrow projections with ``split_k == 1``,
  ``max_rows <= 8``, ``N < 1024``, and ``K % 256 == 0``): assigns 1 output
  feature per CTA with up to 16 warps (512 threads), streaming 512 contiguous
  weight bytes per warp via ``L1::no_allocate.L2::evict_first`` 128-bit loads
  and shuffling into ``m16n8k16`` MMA.  Only 16-byte alignment is required.

- ``WarpContigTCGemvKernel`` (used for narrow projections with ``split_k == 1``,
  ``8 < max_rows <= 32``, ``N < 1024``, and ``K % 256 == 0``): assigns 2 output
  features per CTA with up to 16 warps (512 threads), streaming 128-bit
  ``L1::no_allocate.L2::evict_first`` weights, 256-bit cached activation loads
  when 32-byte aligned (128-bit otherwise), and parallel 16-lane butterfly
  reduction across warps.

- ``TensorCoreGemvKernel`` (used for wider projections, ``K % 256 != 0``, or
  ``split_k > 1``): owns 16 output features per CTA with 64-wide (or 32-wide
  for ``K % 64 == 32`` or ``K < 256``) chunks, streaming weights with
  ``L1::no_allocate`` and ``L2::evict_first``.  When ``split_k > 1``, partials
  are written and reduced inside the same launch via coalesced 128-bit
  L2-coherent vector loads/stores and an atomic arrival counter reset by the
  last CTA before exit (CUDA-graph safe).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_evict_v4_u32,
    ld_global_evict_v8_u32,
    ld_global_nc_noalloc_evict_first_v4_u32,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import current_cuda_stream, zero_u32_async
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    dsmem_partials_smem_bytes,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr


TC_DEFAULT_MAX_ROWS = 64
TC_MAX_ROWS = TC_DEFAULT_MAX_ROWS
_TC_HARD_MAX_ROWS = 64
TC_MAX_WARPS = 8
TC_K_MULTIPLE = 32
TC_SMALL_K = 16
TC_SMALL_K_MAX_ROWS = 256
TC_SMALL_K_N_MULTIPLE = 64
TC_WARP_CONTIG_MAX_N = 1024
TC_WARP_CONTIG_K_MULTIPLE = 256
TC_SPLIT_K_VALUES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 28, 40, 56, 80)
_LANES = 32


def bf16_tc_gemv_persistent_flags_enabled() -> bool:
    """Return True when BF16 TC split-K uses a per-call self-resetting zero flags buffer.

    The kernel self-resets ``flags[n_tile] = 0`` via ``st.global.release.gpu.u32``
    before exit, so reusing a dedicated per-call pre-zeroed 128 B buffer
    eliminates per-launch ``zero_u32_async`` (``cudaMemsetAsync``) graph nodes
    without aliasing across concurrent calls sharing a ``Plan(shared=True)``.
    """
    return True


def bf16_tc_gemv_max_rows() -> int:
    """Return active row limit for BF16 TensorCoreGemvKernel."""
    return TC_MAX_ROWS


def tc_chunk_k(k: int) -> int:
    """Return K-elements per warp chunk (64 when K >= 256 and K % 64 == 0, else 32)."""
    return 64 if (int(k) >= 256 and int(k) % 64 == 0) else 32


def tc_warp_contig_eligible(n: int, k: int) -> bool:
    return int(n) < TC_WARP_CONTIG_MAX_N and int(k) % TC_WARP_CONTIG_K_MULTIPLE == 0


def tc_splitk_partials_bytes(max_rows: int, n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    n_blocks = (int(n) + 15) // 16
    m_tiles = (int(max_rows) + 7) // 8
    return align_up(n_blocks * int(split_k) * m_tiles * 128 * 4, SCRATCH_ALIGN_BYTES)


def tc_splitk_scratch_bytes(max_rows: int, n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    n_blocks = (int(n) + 15) // 16
    m_tiles = (int(max_rows) + 7) // 8
    return n_blocks * int(split_k) * m_tiles * 128 * 4


def tc_splitk_flags_bytes(n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    return ((int(n) + 15) // 16) * 4


def tc_splitk_workspace_bytes(max_rows: int, n: int, split_k: int) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return tc_splitk_partials_bytes(max_rows, n, split_k) + align_up(
        tc_splitk_flags_bytes(n, split_k), SCRATCH_ALIGN_BYTES
    )


@dsl_user_op
def _createpolicy_evict_first(*, loc=None, ip=None) -> Uint64:
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_v8_b32(ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_v8_b32(ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_f32(val: Float32, offset: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(offset)}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_wb_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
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
def _atomic_add_gpu_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_release_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.release.gpu.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


class SingleRowTCGemvKernel:
    """Single-row-per-CTA BF16 TC-GEMV for up to 8 rows, narrow N, and K % 256 == 0."""

    def __init__(
        self,
        n: int,
        k: int,
        has_alpha: bool = False,
        use_pdl: bool = False,
        *,
        has_bias: bool = False,
    ):
        if k <= 0 or k % TC_WARP_CONTIG_K_MULTIPLE:
            raise ValueError(
                f"single-row TC-GEMV requires K divisible by {TC_WARP_CONTIG_K_MULTIPLE}"
            )
        self.n = int(n)
        self.k = int(k)
        self.has_alpha = bool(has_alpha)
        self.use_pdl = bool(use_pdl)
        self.has_bias = bool(has_bias)
        self.total_steps = self.k // 256
        self.warps = max(1, min(16, self.total_steps))
        self.exact_div = (self.total_steps % self.warps) == 0
        self.iters = self.total_steps // self.warps if self.exact_div else 0

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[Float32, self.warps * 8],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
            alpha,
        ).launch(
            grid=(self.n, 1, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _mma_step(self, a0, wv, kb, x_row_base, quad):
        for sub in cutlass.range_constexpr(8):
            src = Int32(sub * 4) + quad
            bw0 = _shfl_idx_u32(wv[0], src)
            bw1 = _shfl_idx_u32(wv[1], src)
            bw2 = _shfl_idx_u32(wv[2], src)
            bw3 = _shfl_idx_u32(wv[3], src)
            x_off = Int64((kb + Int32(sub * 32)) * Int32(2) + quad * Int32(16))
            if cutlass.const_expr(self.use_pdl):
                xa0, xa1, xa2, xa3 = ld_global_v4_u32(x_row_base + x_off)
            else:
                xa0, xa1, xa2, xa3 = ld_global_nc_v4_u32(x_row_base + x_off)
            a1 = Float32(0.0)
            a2 = Float32(0.0)
            a3 = Float32(0.0)
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, xa0, xa0, xa1, xa1, bw0, bw1
            )
            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                a0, a1, a2, a3, xa2, xa2, xa3, xa3, bw2, bw3
            )
        return a0

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
    ):
        result_dtype = output.element_type
        tid, _, _ = cute.arch.thread_idx()
        row_n, _, _ = cute.arch.block_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)

        tok = cutlass.min(group, rows - Int32(1))
        x_row_base = get_ptr_as_int64(source, Int64(0)) + Int64(tok) * x_stride * Int64(
            2
        )
        w_row_base = (
            get_ptr_as_int64(weight, Int64(0))
            + Int64(row_n) * weight_stride * Int64(2)
            + Int64(lane * 16)
        )
        policy = _createpolicy_evict_first()

        a0 = Float32(0.0)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.exact_div):
            for it in cutlass.range_constexpr(self.iters):
                kb = (Int32(it * self.warps) + warp) * Int32(256)
                if cutlass.const_expr(self.use_pdl):
                    wv = ld_global_evict_v4_u32(w_row_base + Int64(kb) * Int64(2))
                else:
                    wv = ld_global_nc_noalloc_evict_first_v4_u32(
                        w_row_base + Int64(kb) * Int64(2), policy
                    )
                a0 = self._mma_step(a0, wv, kb, x_row_base, quad)
        else:
            step = warp
            while step < Int32(self.total_steps):
                kb = step * Int32(256)
                if cutlass.const_expr(self.use_pdl):
                    wv = ld_global_evict_v4_u32(w_row_base + Int64(kb) * Int64(2))
                else:
                    wv = ld_global_nc_noalloc_evict_first_v4_u32(
                        w_row_base + Int64(kb) * Int64(2), policy
                    )
                a0 = self._mma_step(a0, wv, kb, x_row_base, quad)
                step += Int32(self.warps)

        if cutlass.const_expr(self.warps == 1):
            if quad == Int32(0) and group < rows:
                total = a0
                if cutlass.const_expr(self.has_alpha):
                    total = total * alpha
                if cutlass.const_expr(self.has_bias):
                    total = total + Float32(bias[Int64(row_n)])
                output[Int64(group) * output_stride + Int64(row_n)] = total.to(
                    result_dtype
                )
        else:
            storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
            partials = storage.partials.get_tensor(cute.make_layout((self.warps * 8,)))
            if quad == Int32(0):
                partials[warp * Int32(8) + group] = a0
            cute.arch.sync_threads()
            if warp == Int32(0) and quad == Int32(0) and group < rows:
                total = Float32(0.0)
                for wi in cutlass.range_constexpr(self.warps):
                    total = total + partials[wi * Int32(8) + group]
                if cutlass.const_expr(self.has_alpha):
                    total = total * alpha
                if cutlass.const_expr(self.has_bias):
                    total = total + Float32(bias[Int64(row_n)])
                output[Int64(group) * output_stride + Int64(row_n)] = total.to(
                    result_dtype
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class WarpContigTCGemvKernel:
    """Two-row-per-CTA BF16 TC-GEMV for 9..32 rows, narrow N, and K % 256 == 0."""

    def __init__(
        self,
        n: int,
        k: int,
        max_rows: int = 16,
        x_aligned32: bool = True,
        has_alpha: bool = False,
        use_pdl: bool = False,
        *,
        has_bias: bool = False,
    ):
        if k <= 0 or k % TC_WARP_CONTIG_K_MULTIPLE:
            raise ValueError(
                f"warp-contiguous TC-GEMV requires K divisible by {TC_WARP_CONTIG_K_MULTIPLE}"
            )
        if not 1 <= max_rows <= TC_MAX_ROWS:
            raise ValueError(f"warp-contiguous TC-GEMV supports 1..{TC_MAX_ROWS} rows")
        self.n = int(n)
        self.k = int(k)
        self.max_rows = int(max_rows)
        self.max_m_tiles = (self.max_rows + 15) // 16
        self.tile_n = 2
        self.total_steps = self.k // 128
        self.warps = max(1, min(16, self.total_steps))
        self.x_aligned32 = bool(x_aligned32)
        self.has_alpha = bool(has_alpha)
        self.use_pdl = bool(use_pdl)
        self.has_bias = bool(has_bias)
        self.exact_div = (self.total_steps % self.warps) == 0
        self.iters = self.total_steps // self.warps if self.exact_div else 0

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[Float32, self.max_m_tiles * 32 * self.warps],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
            alpha,
        ).launch(
            grid=((self.n + self.tile_n - 1) // self.tile_n, 1, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _mma_step(self, acc, wv, kb, x_base, x_stride_bytes, group, quad, rows):
        if cutlass.const_expr(self.x_aligned32):
            for sub2 in cutlass.range_constexpr(2):
                src0 = (
                    (group & Int32(1)) * Int32(16) + Int32(sub2 * 8) + quad * Int32(2)
                ) & Int32(31)
                src1 = src0 + Int32(1)
                b0 = _shfl_idx_u32(wv[0], src0)
                b1 = _shfl_idx_u32(wv[1], src0)
                b2 = _shfl_idx_u32(wv[2], src0)
                b3 = _shfl_idx_u32(wv[3], src0)
                b4 = _shfl_idx_u32(wv[0], src1)
                b5 = _shfl_idx_u32(wv[1], src1)
                b6 = _shfl_idx_u32(wv[2], src1)
                b7 = _shfl_idx_u32(wv[3], src1)
                x_off = Int64((kb + Int32(sub2 * 64)) * Int32(2) + quad * Int32(32))
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    tok_a = cutlass.min(Int32(mt * 16) + group, rows - Int32(1))
                    if cutlass.const_expr(self.use_pdl):
                        xa = _ld_global_v8_b32(
                            x_base + Int64(tok_a) * x_stride_bytes + x_off
                        )
                    else:
                        xa = _ld_global_nc_v8_b32(
                            x_base + Int64(tok_a) * x_stride_bytes + x_off
                        )
                    if cutlass.const_expr(self.max_rows > 8):
                        tok_b = cutlass.min(
                            Int32(mt * 16) + group + Int32(8), rows - Int32(1)
                        )
                        if cutlass.const_expr(self.use_pdl):
                            xb = _ld_global_v8_b32(
                                x_base + Int64(tok_b) * x_stride_bytes + x_off
                            )
                        else:
                            xb = _ld_global_nc_v8_b32(
                                x_base + Int64(tok_b) * x_stride_bytes + x_off
                            )
                    else:
                        xb = xa
                    a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa[0], xb[0], xa[1], xb[1], b0, b1
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa[2], xb[2], xa[3], xb[3], b2, b3
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa[4], xb[4], xa[5], xb[5], b4, b5
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa[6], xb[6], xa[7], xb[7], b6, b7
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3
        else:
            for sub in cutlass.range_constexpr(4):
                src = ((group & Int32(1)) * Int32(16) + Int32(sub * 4) + quad) & Int32(
                    31
                )
                b0 = _shfl_idx_u32(wv[0], src)
                b1 = _shfl_idx_u32(wv[1], src)
                b2 = _shfl_idx_u32(wv[2], src)
                b3 = _shfl_idx_u32(wv[3], src)
                x_off = Int64((kb + Int32(sub * 32)) * Int32(2) + quad * Int32(16))
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    tok_a = cutlass.min(Int32(mt * 16) + group, rows - Int32(1))
                    if cutlass.const_expr(self.use_pdl):
                        xa = ld_global_v4_u32(
                            x_base + Int64(tok_a) * x_stride_bytes + x_off
                        )
                    else:
                        xa = ld_global_nc_v4_u32(
                            x_base + Int64(tok_a) * x_stride_bytes + x_off
                        )
                    if cutlass.const_expr(self.max_rows > 8):
                        tok_b = cutlass.min(
                            Int32(mt * 16) + group + Int32(8), rows - Int32(1)
                        )
                        if cutlass.const_expr(self.use_pdl):
                            xb = ld_global_v4_u32(
                                x_base + Int64(tok_b) * x_stride_bytes + x_off
                            )
                        else:
                            xb = ld_global_nc_v4_u32(
                                x_base + Int64(tok_b) * x_stride_bytes + x_off
                            )
                    else:
                        xb = xa
                    a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa[0], xb[0], xa[1], xb[1], b0, b1
                    )
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0, a1, a2, a3, xa[2], xb[2], xa[3], xb[3], b2, b3
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
    ):
        result_dtype = output.element_type
        tid, _, _ = cute.arch.thread_idx()
        tile_id, _, _ = cute.arch.block_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        group = lane >> Int32(2)
        quad = lane & Int32(3)
        ld_row_in_pair = lane >> Int32(4)
        ld_k_lane = lane & Int32(15)

        first = Int32(tile_id) * Int32(self.tile_n)
        my_row = cutlass.min(first + ld_row_in_pair, Int32(self.n - 1))
        x_base = get_ptr_as_int64(source, Int64(0))
        x_stride_bytes = x_stride * Int64(2)
        w_row_base = (
            get_ptr_as_int64(weight, Int64(0))
            + Int64(my_row) * weight_stride * Int64(2)
            + Int64(ld_k_lane * 16)
        )
        policy = _createpolicy_evict_first()

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.exact_div):
            for it in cutlass.range_constexpr(self.iters):
                kb = (Int32(it * self.warps) + warp) * Int32(128)
                if cutlass.const_expr(self.use_pdl):
                    wv = ld_global_evict_v4_u32(w_row_base + Int64(kb) * Int64(2))
                else:
                    wv = ld_global_nc_noalloc_evict_first_v4_u32(
                        w_row_base + Int64(kb) * Int64(2), policy
                    )
                self._mma_step(acc, wv, kb, x_base, x_stride_bytes, group, quad, rows)
        else:
            step = warp
            while step < Int32(self.total_steps):
                kb = step * Int32(128)
                if cutlass.const_expr(self.use_pdl):
                    wv = ld_global_evict_v4_u32(w_row_base + Int64(kb) * Int64(2))
                else:
                    wv = ld_global_nc_noalloc_evict_first_v4_u32(
                        w_row_base + Int64(kb) * Int64(2), policy
                    )
                self._mma_step(acc, wv, kb, x_base, x_stride_bytes, group, quad, rows)
                step += Int32(self.warps)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.max_m_tiles * 32 * self.warps,))
        )
        if cutlass.const_expr(self.warps == 16):
            if quad == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    partials[
                        (mt * 32 + group * Int32(2) + Int32(0)) * Int32(16) + warp
                    ] = acc[mt, 0]
                    partials[
                        (mt * 32 + group * Int32(2) + Int32(1)) * Int32(16) + warp
                    ] = acc[mt, 1]
                    partials[
                        (mt * 32 + (group + Int32(8)) * Int32(2) + Int32(0)) * Int32(16)
                        + warp
                    ] = acc[mt, 2]
                    partials[
                        (mt * 32 + (group + Int32(8)) * Int32(2) + Int32(1)) * Int32(16)
                        + warp
                    ] = acc[mt, 3]
            cute.arch.sync_threads()
            out_idx = Int32(tid) >> Int32(4)
            wi = Int32(tid) & Int32(15)
            row_in_mt = out_idx >> Int32(1)
            col_in = out_idx & Int32(1)
            feature = first + col_in
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                v = partials[(mt * 32 + out_idx) * Int32(16) + wi]
                v = v + _shfl_bfly_f32(v, 8)
                v = v + _shfl_bfly_f32(v, 4)
                v = v + _shfl_bfly_f32(v, 2)
                v = v + _shfl_bfly_f32(v, 1)
                row = Int32(mt * 16) + row_in_mt
                if wi == Int32(0) and feature < Int32(self.n) and row < rows:
                    if cutlass.const_expr(self.has_alpha):
                        v = v * alpha
                    if cutlass.const_expr(self.has_bias):
                        v = v + Float32(bias[Int64(feature)])
                    output[Int64(row) * output_stride + Int64(feature)] = v.to(
                        result_dtype
                    )
        else:
            if cutlass.const_expr(self.warps > 1):
                if quad == Int32(0):
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        b0 = ((mt * self.warps + warp) * 8 + group) * 4
                        for e in cutlass.range_constexpr(4):
                            partials[b0 + e] = acc[mt, e]
                cute.arch.sync_threads()
            if warp == Int32(0) and quad == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    for e in cutlass.range_constexpr(4):
                        total = (
                            acc[mt, e]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for wi in cutlass.range_constexpr(self.warps):
                                total = (
                                    total
                                    + partials[
                                        ((mt * self.warps + wi) * 8 + group) * 4 + e
                                    ]
                                )
                        row = Int32(mt * 16) + group + (8 if e >= 2 else 0)
                        feature = first + Int32(e % 2)
                        if feature < Int32(self.n) and row < rows:
                            if cutlass.const_expr(self.has_alpha):
                                total = total * alpha
                            if cutlass.const_expr(self.has_bias):
                                total = total + Float32(bias[Int64(feature)])
                            output[Int64(row) * output_stride + Int64(feature)] = (
                                total.to(result_dtype)
                            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class TensorCoreGemvKernel:
    """``out[m, n] = alpha * sum_k x[m, k] * w[n, k] (+ bias[n])`` for up to 64 live rows."""

    def __init__(
        self,
        n: int,
        k: int,
        max_rows: int = 8,
        split_k: int = 1,
        has_alpha: bool = False,
        use_pdl: bool = False,
        use_dsmem: bool = False,
        *,
        has_bias: bool = False,
        w_aligned32: bool = True,
    ):
        if k <= 0 or k % TC_K_MULTIPLE:
            raise ValueError(
                f"tensor-core GEMV requires K to be a positive multiple of {TC_K_MULTIPLE}"
            )
        if not 1 <= max_rows <= _TC_HARD_MAX_ROWS:
            raise ValueError(f"tensor-core GEMV supports 1..{_TC_HARD_MAX_ROWS} rows")
        self.chunk_k = tc_chunk_k(k)
        chunks = int(k) // self.chunk_k
        if split_k <= 0 or chunks % int(split_k):
            raise ValueError(f"split_k={split_k} must divide K/{self.chunk_k}={chunks}")
        self.n, self.k = int(n), int(k)
        self.has_alpha = bool(has_alpha)
        self.has_bias = bool(has_bias)
        self.max_m_tiles = (int(max_rows) + 7) // 8
        self.split_k = int(split_k)
        self.use_pdl = bool(use_pdl)
        self.use_dsmem = bool(use_dsmem)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        self.chunks_per_split = chunks // self.split_k
        self.warps = min(TC_MAX_WARPS, self.chunks_per_split)
        self.w_aligned32 = bool(w_aligned32)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            scratch,
            flags,
            rows,
            x_stride,
            weight_stride,
            output_stride,
            alpha,
        )
        n_tiles = (self.n + 15) // 16
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=(n_tiles, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            grid = (self.split_k, n_tiles, 1) if self.split_k > 1 else (n_tiles, 1, 1)
            launch_call.launch(
                grid=grid,
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _load_w8(self, ptr: Int64, policy: Uint64):
        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(self.w_aligned32):
                return ld_global_evict_v8_u32(ptr)
            w0, w1, w2, w3 = ld_global_evict_v4_u32(ptr)
            w4, w5, w6, w7 = ld_global_evict_v4_u32(ptr + Int64(16))
            return (w0, w1, w2, w3, w4, w5, w6, w7)
        if cutlass.const_expr(self.w_aligned32):
            return ld_global_nc_noalloc_evict_first_v8_b32(ptr)
        w0, w1, w2, w3 = ld_global_nc_noalloc_evict_first_v4_u32(ptr, policy)
        w4, w5, w6, w7 = ld_global_nc_noalloc_evict_first_v4_u32(
            ptr + Int64(16), policy
        )
        return (w0, w1, w2, w3, w4, w5, w6, w7)

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        alpha: Float32,
    ):
        result_dtype = output.element_type
        thread, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_dsmem):
            n_tile = Int32(bx)
            k_split = Int32(by)
        elif cutlass.const_expr(self.split_k > 1):
            k_split = Int32(bx)
            n_tile = Int32(by)
        else:
            k_split = Int32(0)
            n_tile = Int32(bx)
        warp = Int32(thread) // Int32(_LANES)
        lane = Int32(thread) % Int32(_LANES)
        group = lane // Int32(4)
        quad = lane % Int32(4)
        first = n_tile * Int32(16)

        row_lo = cutlass.min(first + group, Int32(self.n - 1))
        row_hi = cutlass.min(first + group + Int32(8), Int32(self.n - 1))
        w_base = get_ptr_as_int64(weight, Int64(0))
        x_base = get_ptr_as_int64(source, Int64(0))
        w_stride_bytes = weight_stride * Int64(2)
        x_stride_bytes = x_stride * Int64(2)
        quad_bytes = Int64(quad * (32 if self.chunk_k == 64 else 16))
        w_ptr_lo = w_base + Int64(row_lo) * w_stride_bytes + quad_bytes
        w_ptr_hi = w_base + Int64(row_hi) * w_stride_bytes + quad_bytes
        policy = _createpolicy_evict_first()

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        chunk_start = k_split * Int32(self.chunks_per_split)
        chunk_end = chunk_start + Int32(self.chunks_per_split)
        chunk = chunk_start + warp
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        while chunk < chunk_end:
            if cutlass.const_expr(self.chunk_k == 64):
                k_off_bytes = Int64(chunk) * Int64(128)
                a_lo = self._load_w8(w_ptr_lo + k_off_bytes, policy)
                a_hi = self._load_w8(w_ptr_hi + k_off_bytes, policy)
                x_off_bytes = k_off_bytes + Int64(quad * 32)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    row_x = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                    x_ptr = x_base + Int64(row_x) * x_stride_bytes + x_off_bytes
                    if cutlass.const_expr(self.use_pdl):
                        b0, b1, b2, b3 = ld_global_v4_u32(x_ptr)
                        b4, b5, b6, b7 = ld_global_v4_u32(x_ptr + Int64(16))
                    else:
                        b0, b1, b2, b3 = ld_global_nc_v4_u32(x_ptr)
                        b4, b5, b6, b7 = ld_global_nc_v4_u32(x_ptr + Int64(16))
                    d0, d1, d2, d3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, a_lo[0], a_hi[0], a_lo[1], a_hi[1], b0, b1
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, a_lo[2], a_hi[2], a_lo[3], a_hi[3], b2, b3
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, a_lo[4], a_hi[4], a_lo[5], a_hi[5], b4, b5
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, a_lo[6], a_hi[6], a_lo[7], a_hi[7], b6, b7
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = d0, d1, d2, d3
            else:
                k_off_bytes = Int64(chunk) * Int64(64)
                if cutlass.const_expr(self.use_pdl):
                    a0, a1, a2, a3 = ld_global_evict_v4_u32(w_ptr_lo + k_off_bytes)
                    ah0, ah1, ah2, ah3 = ld_global_evict_v4_u32(w_ptr_hi + k_off_bytes)
                else:
                    a0, a1, a2, a3 = ld_global_nc_noalloc_evict_first_v4_u32(
                        w_ptr_lo + k_off_bytes, policy
                    )
                    ah0, ah1, ah2, ah3 = ld_global_nc_noalloc_evict_first_v4_u32(
                        w_ptr_hi + k_off_bytes, policy
                    )
                x_off_bytes = k_off_bytes + Int64(quad * 16)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    row_x = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
                    x_ptr = x_base + Int64(row_x) * x_stride_bytes + x_off_bytes
                    if cutlass.const_expr(self.use_pdl):
                        b0, b1, b2, b3 = ld_global_v4_u32(x_ptr)
                    else:
                        b0, b1, b2, b3 = ld_global_nc_v4_u32(x_ptr)
                    d0, d1, d2, d3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, a0, ah0, a1, ah1, b0, b1
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, a2, ah2, a3, ah3, b2, b3
                    )
                    acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = d0, d1, d2, d3
            chunk += Int32(self.warps)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        if cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                base = ((mt * self.warps + warp) * _LANES + lane) * 4
                for e in cutlass.range_constexpr(4):
                    partials[base + e] = acc[mt, e]
            cute.arch.sync_threads()

        if cutlass.const_expr(self.split_k == 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    for e in cutlass.range_constexpr(4):
                        total = (
                            acc[mt, e]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w in cutlass.range_constexpr(self.warps):
                                total = (
                                    total
                                    + partials[
                                        ((mt * self.warps + w) * _LANES + lane) * 4 + e
                                    ]
                                )
                        feature = first + group + (8 if e >= 2 else 0)
                        row = Int32(mt * 8) + quad * 2 + (e % 2)
                        if feature < self.n and row < rows:
                            if cutlass.const_expr(self.has_alpha):
                                total = total * alpha
                            if cutlass.const_expr(self.has_bias):
                                total = total + Float32(bias[Int64(feature)])
                            output[Int64(row) * output_stride + Int64(feature)] = (
                                total.to(result_dtype)
                            )
        elif cutlass.const_expr(self.use_dsmem):
            # SM120 hardware DSMEM cluster reduction across cluster=(1, split_k, 1):
            # zero L2 scratch traffic, zero atomic contention, exact sp=0..split_k-1 FP32 order.
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    p_out = (mt * self.warps * _LANES + lane) * 4
                    partials[p_out + 0] = t0
                    partials[p_out + 1] = t1
                    partials[p_out + 2] = t2
                    partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        dsm_off = partials_addr + Int32(
                            (mt * self.warps * _LANES + lane) * 16
                        )
                        for sp in cutlass.range_constexpr(self.split_k):
                            v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        if cutlass.const_expr(self.has_alpha):
                            s0 = s0 * alpha
                            s1 = s1 * alpha
                            s2 = s2 * alpha
                            s3 = s3 * alpha
                        f_lo = first + group
                        f_hi = first + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if f_lo < self.n:
                            if cutlass.const_expr(self.has_bias):
                                b_lo = Float32(bias[Int64(f_lo)])
                                s0 = s0 + b_lo
                                s1 = s1 + b_lo
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_lo)] = s0.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_lo)] = s1.to(
                                    result_dtype
                                )
                        if f_hi < self.n:
                            if cutlass.const_expr(self.has_bias):
                                b_hi = Float32(bias[Int64(f_hi)])
                                s2 = s2 + b_hi
                                s3 = s3 + b_hi
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_hi)] = s2.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_hi)] = s3.to(
                                    result_dtype
                                )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = (
                        acc[mt, 0]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t1 = (
                        acc[mt, 1]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t2 = (
                        acc[mt, 2]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    t3 = (
                        acc[mt, 3]
                        if cutlass.const_expr(self.warps == 1)
                        else Float32(0.0)
                    )
                    if cutlass.const_expr(self.warps > 1):
                        for w in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    vaddr = scratch_base + (
                        sbase + Int64((mt * _LANES + lane) * 4)
                    ) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(thread) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * Int64(self.split_k) * Int64(tile_elems)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        lane_off = Int64((mt * _LANES + lane) * 4)
                        for sp in cutlass.range_constexpr(self.split_k):
                            raddr = scratch_base + (
                                tbase + Int64(sp) * Int64(tile_elems) + lane_off
                            ) * Int64(4)
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        if cutlass.const_expr(self.has_alpha):
                            s0 = s0 * alpha
                            s1 = s1 * alpha
                            s2 = s2 * alpha
                            s3 = s3 * alpha
                        f_lo = first + group
                        f_hi = first + group + Int32(8)
                        r0 = Int32(mt * 8) + quad * Int32(2)
                        r1 = r0 + Int32(1)
                        if f_lo < Int32(self.n):
                            if cutlass.const_expr(self.has_bias):
                                b_lo = Float32(bias[Int64(f_lo)])
                                s0 = s0 + b_lo
                                s1 = s1 + b_lo
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_lo)] = s0.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_lo)] = s1.to(
                                    result_dtype
                                )
                        if f_hi < Int32(self.n):
                            if cutlass.const_expr(self.has_bias):
                                b_hi = Float32(bias[Int64(f_hi)])
                                s2 = s2 + b_hi
                                s3 = s3 + b_hi
                            if r0 < rows:
                                output[Int64(r0) * output_stride + Int64(f_hi)] = s2.to(
                                    result_dtype
                                )
                            if r1 < rows:
                                output[Int64(r1) * output_stride + Int64(f_hi)] = s3.to(
                                    result_dtype
                                )
                cute.arch.sync_threads()
                if Int32(thread) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class SmallK16GemmKernel:
    """Single-step ``m16n8k16`` BF16 GEMM for ``K == 16``, ``N % 64 == 0``."""

    def __init__(self, n: int):
        if n <= 0 or n % TC_SMALL_K_N_MULTIPLE:
            raise ValueError(
                f"small-K16 GEMM requires N to be a positive multiple of {TC_SMALL_K_N_MULTIPLE}"
            )
        self.n = int(n)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
        ).launch(
            grid=((rows + Int32(15)) // Int32(16), self.n // 64, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bm, bn, _ = cute.arch.block_idx()
        warp = Int32(tid) // Int32(32)
        lane = Int32(tid) % Int32(32)
        group = lane // Int32(4)
        quad = lane % Int32(4)

        m0 = Int32(bm) * Int32(16)
        n0 = Int32(bn) * Int32(64) + warp * Int32(16)

        x_base = get_ptr_as_int64(x, Int64(0))
        w_base = get_ptr_as_int64(weight, Int64(0))

        rm_a = cutlass.min(m0 + group, rows - Int32(1))
        rm_b = cutlass.min(m0 + group + Int32(8), rows - Int32(1))
        x_row_bytes = x_stride * Int64(2)
        w_row_bytes = weight_stride * Int64(2)
        q_off = Int64(quad * Int32(4))

        a0 = ld_global_nc_u32(x_base + Int64(rm_a) * x_row_bytes + q_off)
        a2 = ld_global_nc_u32(x_base + Int64(rm_a) * x_row_bytes + q_off + Int64(16))
        a1 = ld_global_nc_u32(x_base + Int64(rm_b) * x_row_bytes + q_off)
        a3 = ld_global_nc_u32(x_base + Int64(rm_b) * x_row_bytes + q_off + Int64(16))

        rn0 = n0 + group
        b00 = ld_global_nc_u32(w_base + Int64(rn0) * w_row_bytes + q_off)
        b01 = ld_global_nc_u32(w_base + Int64(rn0) * w_row_bytes + q_off + Int64(16))
        rn1 = n0 + Int32(8) + group
        b10 = ld_global_nc_u32(w_base + Int64(rn1) * w_row_bytes + q_off)
        b11 = ld_global_nc_u32(w_base + Int64(rn1) * w_row_bytes + q_off + Int64(16))

        z = Float32(0.0)
        c00, c01, c02, c03 = bf16_mma_m16n8k16_f32(z, z, z, z, a0, a1, a2, a3, b00, b01)
        c10, c11, c12, c13 = bf16_mma_m16n8k16_f32(z, z, z, z, a0, a1, a2, a3, b10, b11)

        r0 = m0 + group
        r1 = m0 + group + Int32(8)
        col0 = n0 + quad * Int32(2)
        col1 = n0 + Int32(8) + quad * Int32(2)
        if r0 < rows:
            base0 = Int64(r0) * output_stride
            output[base0 + Int64(col0)] = c00.to(BFloat16)
            output[base0 + Int64(col0 + Int32(1))] = c01.to(BFloat16)
            output[base0 + Int64(col1)] = c10.to(BFloat16)
            output[base0 + Int64(col1 + Int32(1))] = c11.to(BFloat16)
        if r1 < rows:
            base1 = Int64(r1) * output_stride
            output[base1 + Int64(col0)] = c02.to(BFloat16)
            output[base1 + Int64(col0 + Int32(1))] = c03.to(BFloat16)
            output[base1 + Int64(col1)] = c12.to(BFloat16)
            output[base1 + Int64(col1 + Int32(1))] = c13.to(BFloat16)


@program_cache
def compile_small_k16_projection(ordinal: int, n: int):
    """Compile one SmallK16GemmKernel for BF16 K=16 projections."""
    kernel = SmallK16GemmKernel(n)
    key = (int(n),)
    fake_x = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_w = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_y = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=2)
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            fake_x,
            fake_w,
            fake_y,
            Int32(1),
            Int64(TC_SMALL_K),
            Int64(TC_SMALL_K),
            Int64(n),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.bf16_projection.small_k16", 1, key
            ),
        )

    def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
        if bias is not None:
            raise ValueError("small-K16 GEMM does not support bias")
        if float(alpha) != 1.0:
            raise ValueError("small-K16 GEMM does not support alpha != 1.0")
        del scratch, flags
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    make_ptr(
                        BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(
                        BFloat16,
                        weight.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        BFloat16,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=2,
                    ),
                    Int32(x.shape[0]),
                    Int64(x.stride(0)),
                    Int64(weight.stride(0)),
                    Int64(out.stride(0)),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@program_cache
def _compile_tc_projection_cached(
    ordinal: int,
    max_rows: int,
    split_k: int,
    n: int,
    k: int,
    output_dtype: str,
    has_alpha: bool,
    use_pdl: bool,
    use_dsmem: bool,
    bias_dtype: str | None = None,
):
    """Compile one Tensor-Core GEMV for up to 64 rows and optional split-K."""
    y_type = getattr(torch, output_dtype)
    ct_y = Float32 if y_type == torch.float32 else BFloat16
    b_type = torch.bfloat16 if bias_dtype is None else getattr(torch, bias_dtype)
    ct_b = Float32 if b_type == torch.float32 else BFloat16
    has_alpha = bool(has_alpha)
    use_pdl = bool(use_pdl)
    use_dsmem = bool(use_dsmem)
    has_bias = bias_dtype is not None
    fake_x = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_w = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_b = make_ptr(ct_b, 16, cute.AddressSpace.gmem, assumed_align=b_type.itemsize)
    fake_y = make_ptr(ct_y, 16, cute.AddressSpace.gmem, assumed_align=y_type.itemsize)

    if int(split_k) == 1 and tc_warp_contig_eligible(n, k):
        if int(max_rows) <= 8:
            with torch.cuda.device(ordinal):
                raw = b12x_compile(
                    SingleRowTCGemvKernel(
                        n, k, has_alpha=has_alpha, use_pdl=use_pdl, has_bias=has_bias
                    ),
                    fake_x,
                    fake_w,
                    fake_b,
                    fake_y,
                    Int32(1),
                    Int64(k),
                    Int64(k),
                    Int64(n),
                    Float32(1.0),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "gemm.bf16_projection.tc_single_row",
                        3,
                        (int(n), int(k), output_dtype, bias_dtype, has_alpha, use_pdl),
                    ),
                )

            def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
                del scratch, flags
                b_tensor = x if bias is None else bias
                with torch.cuda.device(ordinal):
                    run_compiled(
                        raw,
                        (
                            make_ptr(
                                BFloat16,
                                x.data_ptr(),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            make_ptr(
                                BFloat16,
                                weight.data_ptr(),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            make_ptr(
                                ct_b,
                                b_tensor.data_ptr(),
                                cute.AddressSpace.gmem,
                                assumed_align=b_type.itemsize,
                            ),
                            make_ptr(
                                ct_y,
                                out.data_ptr(),
                                cute.AddressSpace.gmem,
                                assumed_align=y_type.itemsize,
                            ),
                            Int32(x.shape[0]),
                            Int64(x.stride(0)),
                            Int64(weight.stride(0)),
                            Int64(out.stride(0)),
                            Float32(float(alpha)),
                            current_cuda_stream(),
                        ),
                    )

            run.use_dsmem = False
            return attach_programs(run, raw)

        bucket_rows = ((int(max_rows) + 15) // 16) * 16
        with torch.cuda.device(ordinal):
            raw_a32 = b12x_compile(
                WarpContigTCGemvKernel(
                    n,
                    k,
                    max_rows=bucket_rows,
                    x_aligned32=True,
                    has_alpha=has_alpha,
                    use_pdl=use_pdl,
                    has_bias=has_bias,
                ),
                fake_x,
                fake_w,
                fake_b,
                fake_y,
                Int32(1),
                Int64(k),
                Int64(k),
                Int64(n),
                Float32(1.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.bf16_projection.tc_warp_contig",
                    4,
                    (
                        bucket_rows,
                        int(n),
                        int(k),
                        output_dtype,
                        bias_dtype,
                        has_alpha,
                        use_pdl,
                        True,
                    ),
                ),
            )
            raw_a16 = b12x_compile(
                WarpContigTCGemvKernel(
                    n,
                    k,
                    max_rows=bucket_rows,
                    x_aligned32=False,
                    has_alpha=has_alpha,
                    use_pdl=use_pdl,
                    has_bias=has_bias,
                ),
                fake_x,
                fake_w,
                fake_b,
                fake_y,
                Int32(1),
                Int64(k),
                Int64(k),
                Int64(n),
                Float32(1.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.bf16_projection.tc_warp_contig",
                    4,
                    (
                        bucket_rows,
                        int(n),
                        int(k),
                        output_dtype,
                        bias_dtype,
                        has_alpha,
                        use_pdl,
                        False,
                    ),
                ),
            )

        def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
            del scratch, flags
            b_tensor = x if bias is None else bias
            x_stride = int(x.stride(0))
            target = (
                raw_a32 if (x.data_ptr() % 32 == 0 and x_stride % 16 == 0) else raw_a16
            )
            with torch.cuda.device(ordinal):
                run_compiled(
                    target,
                    (
                        make_ptr(
                            BFloat16,
                            x.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        make_ptr(
                            BFloat16,
                            weight.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        make_ptr(
                            ct_b,
                            b_tensor.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=b_type.itemsize,
                        ),
                        make_ptr(
                            ct_y,
                            out.data_ptr(),
                            cute.AddressSpace.gmem,
                            assumed_align=y_type.itemsize,
                        ),
                        Int32(x.shape[0]),
                        Int64(x_stride),
                        Int64(weight.stride(0)),
                        Int64(out.stride(0)),
                        Float32(float(alpha)),
                        current_cuda_stream(),
                    ),
                )

        run.use_dsmem = False
        return attach_programs(run, raw_a32, raw_a16)

    max_m_tiles = (int(max_rows) + 7) // 8
    base_key = (
        max_m_tiles,
        int(split_k),
        int(n),
        int(k),
        output_dtype,
        bias_dtype,
        has_alpha,
        use_pdl,
        use_dsmem,
    )
    fake_sc = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_fl = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    uses_v8 = tc_chunk_k(k) == 64
    with torch.cuda.device(ordinal):
        raw_a16 = b12x_compile(
            TensorCoreGemvKernel(
                n,
                k,
                max_rows=max_m_tiles * 8,
                split_k=split_k,
                has_alpha=has_alpha,
                use_pdl=use_pdl,
                use_dsmem=use_dsmem,
                has_bias=has_bias,
                w_aligned32=False,
            ),
            fake_x,
            fake_w,
            fake_b,
            fake_y,
            fake_sc,
            fake_fl,
            Int32(1),
            Int64(k),
            Int64(k),
            Int64(n),
            Float32(1.0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.bf16_projection.tc_multirow", 10, (*base_key, False)
            ),
        )
        raw_a32 = (
            b12x_compile(
                TensorCoreGemvKernel(
                    n,
                    k,
                    max_rows=max_m_tiles * 8,
                    split_k=split_k,
                    has_alpha=has_alpha,
                    use_pdl=use_pdl,
                    use_dsmem=use_dsmem,
                    has_bias=has_bias,
                    w_aligned32=True,
                ),
                fake_x,
                fake_w,
                fake_b,
                fake_y,
                fake_sc,
                fake_fl,
                Int32(1),
                Int64(k),
                Int64(k),
                Int64(n),
                Float32(1.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.bf16_projection.tc_multirow", 10, (*base_key, True)
                ),
            )
            if uses_v8
            else raw_a16
        )

    partials_bytes = tc_splitk_partials_bytes(max_m_tiles * 8, n, split_k)
    flags_bytes = tc_splitk_flags_bytes(n, split_k)
    required_workspace = tc_splitk_workspace_bytes(max_m_tiles * 8, n, split_k)

    def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
        b_tensor = x if bias is None else bias
        w_stride = int(weight.stride(0))
        target = (
            raw_a32
            if (uses_v8 and weight.data_ptr() % 32 == 0 and w_stride % 16 == 0)
            else raw_a16
        )
        with torch.cuda.device(ordinal):
            cu_stream = current_cuda_stream()
            if split_k > 1 and not use_dsmem:
                if scratch is None:
                    raise ValueError(
                        "split_k > 1 without DSMEM requires scratch and flags buffers "
                        "(or a combined workspace)"
                    )
                if flags is None:
                    scratch_u8 = scratch.view(-1).view(torch.uint8)
                    if scratch_u8.numel() < required_workspace:
                        raise ValueError(
                            "split_k > 1 without DSMEM requires scratch and flags buffers "
                            f"(or a combined workspace of {required_workspace} bytes, got {scratch_u8.numel()})"
                        )
                    flags = scratch_u8[
                        partials_bytes : partials_bytes + flags_bytes
                    ].view(torch.uint32)
                    zero_u32_async(flags, cu_stream)
                else:
                    if scratch.numel() * scratch.element_size() < partials_bytes:
                        raise ValueError(
                            f"split_k > 1 without DSMEM requires at least {partials_bytes} scratch bytes, "
                            f"got {scratch.numel() * scratch.element_size()}"
                        )
                    if flags.dtype != torch.uint32 or not flags.is_contiguous():
                        raise ValueError(
                            "split_k > 1 flags must be a contiguous uint32 tensor"
                        )
                    if flags.numel() * flags.element_size() < flags_bytes:
                        raise ValueError(
                            f"split_k > 1 requires at least {flags_bytes} flag bytes, "
                            f"got {flags.numel() * flags.element_size()}"
                        )
            sc_ptr = (
                make_ptr(
                    Float32,
                    scratch.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                if scratch is not None
                else make_ptr(
                    Float32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            fl_ptr = (
                make_ptr(
                    Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
                if flags is not None
                else make_ptr(
                    Uint32, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            )
            run_compiled(
                target,
                (
                    make_ptr(
                        BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(
                        BFloat16,
                        weight.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        ct_b,
                        b_tensor.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=b_type.itemsize,
                    ),
                    make_ptr(
                        ct_y,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=y_type.itemsize,
                    ),
                    sc_ptr,
                    fl_ptr,
                    Int32(x.shape[0]),
                    Int64(x.stride(0)),
                    Int64(w_stride),
                    Int64(out.stride(0)),
                    Float32(float(alpha)),
                    cu_stream,
                ),
            )

    run.use_dsmem = use_dsmem
    if uses_v8:
        return attach_programs(run, raw_a32, raw_a16)
    return attach_programs(run, raw_a16)


def _tc_warps(k: int, split_k: int) -> int:
    if int(k) <= 0 or int(k) % TC_K_MULTIPLE != 0 or int(split_k) <= 0:
        return 1
    chunk_k = tc_chunk_k(k)
    chunks = int(k) // chunk_k
    if chunks % int(split_k) != 0:
        return 1
    chunks_per_split = chunks // int(split_k)
    return min(TC_MAX_WARPS, chunks_per_split)


def tc_gemv_auto_dsmem(
    ordinal: int,
    max_rows: int,
    split_k: int,
    n: int,
    k: int,
) -> bool:
    warps = _tc_warps(k, split_k)
    max_m_tiles = (int(max_rows) + 7) // 8
    n_blocks = (int(n) + 15) // 16
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=warps,
        max_rows=max_rows,
        n_tiles=1,
        estimated_regs_per_thread=44 + 10 * max_m_tiles,
        max_rows_for_split4=8,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def compile_tc_projection(
    ordinal: int,
    max_rows: int,
    split_k: int,
    n: int,
    k: int,
    output_dtype: str,
    bias_dtype: str | None = None,
    *,
    has_alpha: bool = False,
    use_pdl: bool | None = None,
    use_dsmem: bool | None = None,
):
    if int(k) == TC_SMALL_K:
        if (
            output_dtype != "bfloat16"
            or bias_dtype is not None
            or int(split_k) != 1
            or bool(has_alpha)
        ):
            raise ValueError(
                "small-K16 GEMM requires BF16 output without bias, alpha, or split_k"
            )
        return compile_small_k16_projection(ordinal, n)
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_BF16_GEMV_PDL", default=True)
        if use_pdl is None
        else bool(use_pdl)
    )
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = tc_gemv_auto_dsmem(ordinal, max_rows, split_k, n, k)
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem:
            from b12x._lib.compile_plan import planning
            from b12x._lib.utils.dsmem import sm120_dsmem_split_eligible

            if not sm120_dsmem_split_eligible(split_k):
                raise ValueError(
                    f"DSMEM cluster split-K requires split_k in (2, 4, 8), got {split_k}"
                )
            if not planning() and not sm120_dsmem_cluster_feasible(
                ordinal, num_splits=split_k
            ):
                from b12x.preparation.types import CandidateResourceIneligibleError

                raise CandidateResourceIneligibleError(
                    f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
                )
    launcher = _compile_tc_projection_cached(
        ordinal,
        max_rows,
        split_k,
        n,
        k,
        output_dtype,
        bool(has_alpha),
        resolved_pdl,
        resolved_dsmem,
        bias_dtype,
    )
    if resolved_dsmem:
        warps = _tc_warps(k, split_k)
        n_blocks = (int(n) + 15) // 16
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=warps * _LANES,
            dynamic_smem_bytes=dsmem_partials_smem_bytes(warps, max_rows, 1),
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_tc_projection_cached(
                    ordinal,
                    max_rows,
                    split_k,
                    n,
                    k,
                    output_dtype,
                    bool(has_alpha),
                    resolved_pdl,
                    False,
                    bias_dtype,
                )
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled TensorCoreGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_tc_projection.cache_clear = _compile_tc_projection_cached.cache_clear
compile_tc_projection.cache_info = _compile_tc_projection_cached.cache_info
