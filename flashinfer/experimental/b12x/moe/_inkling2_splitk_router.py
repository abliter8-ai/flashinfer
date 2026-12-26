"""Split-K tensor-core BF16 router GEMV kernel for small-batch MoE routing."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_v4_u32_pure,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@dsl_user_op
def _ld_global_nc_noalloc_evict_first_v4_u32(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load 128 bits read-only with L1::no_allocate and L2::cache_hint."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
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
def _ld_global_nc_noalloc_evict_first_v8_b32(
    base_ptr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    """Load 256 bits read-only with L1::no_allocate and L2::evict_first."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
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


class SplitKRouterGemvKernel:
    """Split-K ``m16n8k16`` GEMV writing FP32 ``[splits, rows, N]`` partials."""

    MAX_ROWS = 8

    def __init__(self, n: int, k: int, splits: int):
        self.n, self.k, self.splits = int(n), int(k), int(splits)
        if self.n <= 0 or self.n % 16 != 0:
            raise ValueError(f"n must be a positive multiple of 16, got {self.n}")
        if self.k <= 0 or self.k % 64 != 0:
            raise ValueError(f"k must be a positive multiple of 64, got {self.k}")
        if self.splits <= 0 or (self.k // 64) % self.splits != 0:
            raise ValueError(
                f"splits must be a positive divisor of k // 64 ({self.k // 64}), got {self.splits}"
            )
        self.chunks = (self.k // 64) // self.splits

    @classmethod
    def validate_rows(cls, rows: int) -> None:
        rows_i = int(rows)
        if not 1 <= rows_i <= cls.MAX_ROWS:
            raise ValueError(
                f"SplitKRouterGemvKernel requires 1 <= rows <= {cls.MAX_ROWS}, got {rows_i}"
            )

    def launch(self, compiled, x, w, partials, *, stream=None) -> None:
        for name, tensor in (("x", x), ("w", w), ("partials", partials)):
            if not tensor.is_cuda:
                raise ValueError(
                    f"{name} must be a CUDA tensor, got device {tensor.device}"
                )
        if w.device != x.device or partials.device != x.device:
            raise ValueError(
                f"x, w, and partials must reside on the same CUDA device, got "
                f"{x.device}, {w.device}, {partials.device}"
            )
        if x.dtype != torch.bfloat16:
            raise ValueError(f"x must have dtype torch.bfloat16, got {x.dtype}")
        if w.dtype != torch.bfloat16:
            raise ValueError(f"w must have dtype torch.bfloat16, got {w.dtype}")
        if partials.dtype != torch.float32:
            raise ValueError(
                f"partials must have dtype torch.float32, got {partials.dtype}"
            )
        if x.ndim != 2:
            raise ValueError(f"x must be 2-D, got shape {tuple(x.shape)}")
        rows = int(x.shape[0])
        self.validate_rows(rows)
        if tuple(x.shape) != (rows, self.k):
            raise ValueError(
                f"x must have shape ({rows}, {self.k}), got {tuple(x.shape)}"
            )
        if tuple(w.shape) != (self.n, self.k):
            raise ValueError(
                f"w must have shape ({self.n}, {self.k}), got {tuple(w.shape)}"
            )
        if tuple(partials.shape) != (self.splits, rows, self.n):
            raise ValueError(
                f"partials must have shape ({self.splits}, {rows}, {self.n}), got {tuple(partials.shape)}"
            )
        if x.stride(1) != 1:
            raise ValueError(
                f"x must have unit inner stride, got stride {tuple(x.stride())}"
            )
        if w.stride(1) != 1:
            raise ValueError(
                f"w must have unit inner stride, got stride {tuple(w.stride())}"
            )
        if not partials.is_contiguous():
            raise ValueError("partials must be contiguous")
        for name, tensor in (("x", x), ("w", w), ("partials", partials)):
            if tensor.data_ptr() % 16 != 0:
                raise ValueError(f"{name} base pointer must be 16-byte aligned")
        if x.stride(0) % 8 != 0:
            raise ValueError(
                f"x row stride must be a multiple of 8 elements (16 bytes), got {x.stride(0)}"
            )
        if w.stride(0) % 8 != 0:
            raise ValueError(
                f"w row stride must be a multiple of 8 elements (16 bytes), got {w.stride(0)}"
            )
        cu_stream = current_cuda_stream() if stream is None else stream
        run_compiled(
            compiled,
            (
                make_ptr(
                    BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Float32,
                    partials.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(rows),
                Int64(x.stride(0)),
                Int64(w.stride(0)),
                cu_stream,
            ),
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w: cute.Pointer,
        partials: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        w_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x), _flat(w), _flat(partials), rows, x_stride, w_stride
        ).launch(grid=(self.n // 16, self.splits, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        partials: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        w_stride: Int64,
    ):
        if rows >= Int32(1) and rows <= Int32(self.MAX_ROWS):
            lane, _, _ = cute.arch.thread_idx()
            bn, split, _ = cute.arch.block_idx()
            lane = Int32(lane)
            group = lane // Int32(4)
            quad = lane % Int32(4)
            first = Int32(bn) * Int32(16)
            row_a = first + group
            row_b = first + group + Int32(8)
            token = cutlass.min(group, rows - Int32(1))
            w_base = get_ptr_as_int64(w, Int64(0))
            x_base = get_ptr_as_int64(x, Int64(0))
            acc0 = Float32(0.0)
            acc1 = Float32(0.0)
            acc2 = Float32(0.0)
            acc3 = Float32(0.0)
            w_aligned_32 = ((w_base | (w_stride * Int64(2))) & Int64(31)) == Int64(0)
            if w_aligned_32:
                for step in cutlass.range_constexpr(self.chunks):
                    chunk = Int32(split) * Int32(self.chunks) + Int32(step)
                    offset = Int64(chunk * Int32(128) + quad * Int32(32))
                    pa = w_base + Int64(row_a) * w_stride * Int64(2) + offset
                    pb = w_base + Int64(row_b) * w_stride * Int64(2) + offset
                    px = x_base + Int64(token) * x_stride * Int64(2) + offset
                    wa = _ld_global_nc_noalloc_evict_first_v8_b32(pa)
                    wb = _ld_global_nc_noalloc_evict_first_v8_b32(pb)
                    x0, x1, x2, x3 = ld_global_nc_v4_u32_pure(px)
                    x4, x5, x6, x7 = ld_global_nc_v4_u32_pure(px + Int64(16))
                    xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                    for s in cutlass.range_constexpr(4):
                        acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                            acc0,
                            acc1,
                            acc2,
                            acc3,
                            wa[2 * s],
                            wb[2 * s],
                            wa[2 * s + 1],
                            wb[2 * s + 1],
                            xs[2 * s],
                            xs[2 * s + 1],
                        )
            else:
                evict_policy = create_l2_evict_first_policy()
                for step in cutlass.range_constexpr(self.chunks):
                    chunk = Int32(split) * Int32(self.chunks) + Int32(step)
                    offset = Int64(chunk * Int32(128) + quad * Int32(32))
                    pa = w_base + Int64(row_a) * w_stride * Int64(2) + offset
                    pb = w_base + Int64(row_b) * w_stride * Int64(2) + offset
                    px = x_base + Int64(token) * x_stride * Int64(2) + offset
                    wa0, wa1, wa2, wa3 = _ld_global_nc_noalloc_evict_first_v4_u32(
                        pa, evict_policy
                    )
                    wa4, wa5, wa6, wa7 = _ld_global_nc_noalloc_evict_first_v4_u32(
                        pa + Int64(16), evict_policy
                    )
                    wb0, wb1, wb2, wb3 = _ld_global_nc_noalloc_evict_first_v4_u32(
                        pb, evict_policy
                    )
                    wb4, wb5, wb6, wb7 = _ld_global_nc_noalloc_evict_first_v4_u32(
                        pb + Int64(16), evict_policy
                    )
                    x0, x1, x2, x3 = ld_global_nc_v4_u32_pure(px)
                    x4, x5, x6, x7 = ld_global_nc_v4_u32_pure(px + Int64(16))
                    wa = (wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7)
                    wb = (wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7)
                    xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                    for s in cutlass.range_constexpr(4):
                        acc0, acc1, acc2, acc3 = bf16_mma_m16n8k16_f32(
                            acc0,
                            acc1,
                            acc2,
                            acc3,
                            wa[2 * s],
                            wb[2 * s],
                            wa[2 * s + 1],
                            wb[2 * s + 1],
                            xs[2 * s],
                            xs[2 * s + 1],
                        )
            accs = (acc0, acc1, acc2, acc3)
            for e in cutlass.range_constexpr(4):
                feature = first + group + (Int32(8) if e >= 2 else Int32(0))
                row = quad * Int32(2) + Int32(e % 2)
                if row < rows:
                    partials[
                        (Int64(split) * Int64(rows) + Int64(row)) * Int64(self.n)
                        + Int64(feature)
                    ] = accs[e]
