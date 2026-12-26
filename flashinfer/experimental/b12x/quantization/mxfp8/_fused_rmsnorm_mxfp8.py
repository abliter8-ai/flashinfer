"""SM120 single-launch fused [Residual-Add] + RMSNorm + block-32 MXFP8 quantization.

``FusedRmsNormMxfp8Kernel`` fuses:
1. Optional residual addition (``h = x + residual``, storing ``residual_out``
   either in-place or out-of-place).
2. RMSNorm with FP32 reduction by default (``fp64_norm=False``). Rows at risk
   of overflow or underflow are reduced again in FP64 from registers, without
   rereading activations. ``fp64_norm=True`` uses FP64 reduction and normalization
   for every row. All-zero rows stay zero even with ``eps=0``.
3. Optional BF16/FP16 normed activation output (``normed_out``) and Gemma-style
   ``weight_offset``.
4. Inline block-32 MXFP8 E4M3 quantization (``cvt.rn.satfinite.e4m3x2.f32``)
   with bit-exact UE8M0 power-of-two ceil scaling into either canonical SM120
   ``swizzled_128x4`` MMA layout (matching ``b12x.quantization.mxfp8`` with
   deterministic ``0x7F`` UE8M0 1.0 padding on padded K-chunks and padded rows
   ``[runtime_m, align_up(runtime_m, 128))``) or compact ``linear`` layout (plus
   optional simultaneous compact ``scale_rows_out``).
5. SM120 Programmatic Dependent Launch (PDL) consumer wait before any global
   access and producer launch-dependents at exit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Literal

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Float64, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.gating import default_is_supported
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pack_f32x2_to_bf16x2,
    pack_f32x2_to_f16x2,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_global_v2_u32,
    st_global_u32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

FUSED_RMSNORM_MXFP8_MIN_K = 64
FUSED_RMSNORM_MXFP8_MAX_K = 8192
FUSED_RMSNORM_MXFP8_K_ALIGN = 64
FUSED_RMSNORM_MXFP8_BLOCK_SIZE = 32
FUSED_RMSNORM_MXFP8_ROW_TILE = 128
FUSED_RMSNORM_MXFP8_MAX_M = 1_048_576
FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
ScaleLayout = Literal["swizzled_128x4", "linear"]
ActDtypeName = Literal["bfloat16", "float16"]
WeightDtypeName = Literal["bfloat16", "float16", "float32"]

_THREADS = 256
_WARPS = _THREADS // 32  # 8 warps = 32 block-32 groups = 1024 elements/iter
_ELEMS_PER_ITER = _THREADS * 4  # 1024
_FP8_E4M3_MAX = 448.0
_UE8M0_ONE = 127
_UE8M0_ONE_X4 = 0x7F7F7F7F
# Grid-strided CTA cap. Safe up to FUSED_RMSNORM_MXFP8_MAX_M because both the
# active-row and swizzled padding loops are grid-strided and ROW_TILE (128) <= _MAX_GRID_CTAS.
_MAX_GRID_CTAS = 1024
_COMPILE_VERSION = 1

_DTYPES = {
    torch.bfloat16: BFloat16,
    torch.float16: Float16,
    torch.float32: Float32,
    torch.uint8: Uint8,
    torch.float8_e4m3fn: Uint8,
    torch.float8_e8m0fnu: Uint8,
}


# =============================================================================
# Pure Register PTX Bit-Level Intrinsics
# =============================================================================


@dsl_user_op
def _f32_to_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_fma_f32_sq_ptx(h_val: Float32, acc: Float64, *, loc=None, ip=None) -> Float64:
    """Exact FP64 ``acc + float64(h_val)^2`` (48-bit product fits exactly in 53-bit FP64)."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float32(h_val).ir_value(loc=loc, ip=ip),
                Float64(acc).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_h;
                cvt.f64.f32 d_h, $1;
                fma.rn.f64 $0, d_h, d_h, $2;
            }""",
            "=d,f,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_add_ptx(a: Float64, b: Float64, *, loc=None, ip=None) -> Float64:
    """IEEE 754 FP64 addition ``add.rn.f64``."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float64(a).ir_value(loc=loc, ip=ip),
                Float64(b).ir_value(loc=loc, ip=ip),
            ],
            "add.rn.f64 $0, $1, $2;",
            "=d,d,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_lo_u32_ptx(val: Float64, *, loc=None, ip=None) -> Uint32:
    """Low 32 bits of an IEEE 754 FP64 value for warp shuffle / SMEM staging."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 r_lo, r_hi;
                mov.b64 {r_lo, r_hi}, $1;
                mov.b32 $0, r_lo;
            }""",
            "=r,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_hi_u32_ptx(val: Float64, *, loc=None, ip=None) -> Uint32:
    """High 32 bits of an IEEE 754 FP64 value for warp shuffle / SMEM staging."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float64(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b32 r_lo, r_hi;
                mov.b64 {r_lo, r_hi}, $1;
                mov.b32 $0, r_hi;
            }""",
            "=r,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32x2_to_f64_ptx(lo: Uint32, hi: Uint32, *, loc=None, ip=None) -> Float64:
    """Recombine two 32-bit words into an IEEE 754 FP64 value."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Uint32(lo).ir_value(loc=loc, ip=ip),
                Uint32(hi).ir_value(loc=loc, ip=ip),
            ],
            "mov.b64 $0, {$1, $2};",
            "=d,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _inv_rms_from_sum_sq_f64_ptx(
    sum_sq: Float64,
    k_f32: Float32,
    eps: Float32,
    *,
    loc=None,
    ip=None,
) -> Float64:
    """Exact FP64 ``1.0 / sqrt(sum_sq / k + eps)`` (1 op/row, full FP64 dynamic range)."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float64(sum_sq).ir_value(loc=loc, ip=ip),
                Float32(k_f32).ir_value(loc=loc, ip=ip),
                Float32(eps).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_k, d_e, d_m, d_r;
                cvt.f64.f32 d_k, $2;
                cvt.f64.f32 d_e, $3;
                div.rn.f64 d_m, $1, d_k;
                add.rn.f64 d_m, d_m, d_e;
                sqrt.rn.f64 d_r, d_m;
                div.rn.f64 $0, 0d3FF0000000000000, d_r;
            }""",
            "=d,d,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_f32_f64_to_f32_ptx(
    h_val: Float32,
    inv_rms_f64: Float64,
    *,
    loc=None,
    ip=None,
) -> Float32:
    """Single-rounding FP64 ``float32(float64(h_val) * inv_rms_f64)`` normalization."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(h_val).ir_value(loc=loc, ip=ip),
                Float64(inv_rms_f64).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_h, d_p;
                cvt.f64.f32 d_h, $1;
                mul.rn.f64 d_p, d_h, $2;
                cvt.rn.f32.f64 $0, d_p;
            }""",
            "=f,f,d",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _is_nan_f32(val: Float32) -> Int32:
    bits = _f32_to_u32(val)
    return Int32(1) if (bits & Uint32(0x7FFFFFFF)) > Uint32(0x7F800000) else Int32(0)


@cute.jit
def _is_inf_f32(val: Float32) -> Int32:
    bits = _f32_to_u32(val)
    return Int32(1) if (bits & Uint32(0x7FFFFFFF)) == Uint32(0x7F800000) else Int32(0)


@cute.jit
def _ue8m0_from_amax_exact(block_amax: Float32, has_nan: Int32) -> Uint32:
    """Exact integer-bit UE8M0 ceil scale byte directly from FP32 ``block_amax`` bits.

    Since ``448.0 * 2^E == 1.75 * 2^(E + 8)`` and ``1.75`` has exact FP32 mantissa
    ``0x600000``, the minimal ``E in [-127, 127]`` with ``block_amax <= 448 * 2^E``
    is determined with zero rounding error across all 2^31 positive FP32 values
    (including ``nextafter(448 * 2^-127, +inf)`` and all subnormals).
    """
    scale_byte = Uint32(_UE8M0_ONE)
    if has_nan != Int32(0) or block_amax == Float32(0.0):
        scale_byte = Uint32(_UE8M0_ONE)
    elif _is_inf_f32(block_amax) != Int32(0):
        scale_byte = Uint32(254)
    else:
        bits = _f32_to_u32(block_amax)
        biased_exp = (bits >> Uint32(23)) & Uint32(0xFF)
        mant = bits & Uint32(0x007FFFFF)
        bump = Uint32(1) if mant > Uint32(0x600000) else Uint32(0)
        raw_sb = biased_exp + bump
        if raw_sb <= Uint32(8):
            scale_byte = Uint32(0)
        else:
            # Finite FP32: biased_exp <= 254 and bump <= 1, so sb <= 247.
            scale_byte = raw_sb - Uint32(8)
    return scale_byte


@cute.jit
def _inv_scale_from_ue8m0_exact(scale_byte: Uint32) -> Float32:
    """Exact bit-level ``1 / 2^(scale_byte - 127)`` in FP32 (zero ``ex2.approx`` drift)."""
    inv_bits = Uint32(0x3F800000)
    if scale_byte == Uint32(254):
        inv_bits = Uint32(0x00400000)  # exact 2^-127 subnormal
    elif scale_byte == Uint32(0):
        inv_bits = Uint32(0x7F000000)  # exact 2^+127
    else:
        inv_bits = (Uint32(254) - scale_byte) << Uint32(23)
    return _u32_to_f32(inv_bits)


@cute.jit
def _unpack_act4(w0: Uint32, w1: Uint32, is_bf16: cutlass.Constexpr[bool]):
    """Unpack 4 contiguous BF16 or FP16 values from two u32 words into FP32."""
    if cutlass.const_expr(is_bf16):
        v0 = u32_as_f32(w0 << Uint32(16))
        v1 = u32_as_f32(w0 & Uint32(0xFFFF0000))
        v2 = u32_as_f32(w1 << Uint32(16))
        v3 = u32_as_f32(w1 & Uint32(0xFFFF0000))
        return v0, v1, v2, v3
    v0, v1 = f16x2_to_f32x2(w0)
    v2, v3 = f16x2_to_f32x2(w1)
    return v0, v1, v2, v3


@cute.jit
def _pack_act4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    is_bf16: cutlass.Constexpr[bool],
):
    """Pack 4 FP32 values into two u32 words of BF16 or FP16."""
    if cutlass.const_expr(is_bf16):
        return pack_f32x2_to_bf16x2(v0, v1), pack_f32x2_to_bf16x2(v2, v3)
    return pack_f32x2_to_f16x2(v0, v1), pack_f32x2_to_f16x2(v2, v3)


# =============================================================================
# SM120 Single-Launch Fused RMSNorm + Block-32 MXFP8 Quantization Kernel
# =============================================================================


class FusedRmsNormMxfp8Kernel:
    """Single-launch SM120 CuTe-DSL fused [Residual-Add] + RMSNorm + MXFP8 kernel.

    Block layout: 256 threads (8 warps, 32 quarter-warp subgroups of 8 lanes).
    Each lane owns 4 contiguous elements per pass (1024 elements/pass across CTA);
    each 8-lane subgroup owns one block-32 MXFP8 group; each 32-lane warp owns
    one 4-group ``k_tile`` (128 elements) and emits a single 32-bit packed UE8M0
    scale word. Keeps activations 100% in registers across ``K in [64, 8192]``
    with 72 bytes payload (80 bytes 16-byte-aligned) of static shared memory.
    """

    def __init__(
        self,
        k: int,
        act_dtype: ActDtypeName = "bfloat16",
        weight_dtype: WeightDtypeName = "bfloat16",
        *,
        scale_layout: ScaleLayout = "swizzled_128x4",
        fuse_residual: bool = False,
        emit_normed: bool = False,
        emit_scale_rows: bool = False,
        fp64_norm: bool = False,
        use_pdl: bool = False,
    ):
        k_int = int(k)
        if not (
            FUSED_RMSNORM_MXFP8_MIN_K <= k_int <= FUSED_RMSNORM_MXFP8_MAX_K
            and k_int % FUSED_RMSNORM_MXFP8_K_ALIGN == 0
        ):
            raise ValueError(
                f"k must be in [{FUSED_RMSNORM_MXFP8_MIN_K}, {FUSED_RMSNORM_MXFP8_MAX_K}] "
                f"and divisible by {FUSED_RMSNORM_MXFP8_K_ALIGN}, got {k}"
            )
        if act_dtype not in ("bfloat16", "float16"):
            raise ValueError(
                f"act_dtype must be 'bfloat16' or 'float16', got {act_dtype!r}"
            )
        if weight_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(
                f"weight_dtype must be 'bfloat16', 'float16', or 'float32', got {weight_dtype!r}"
            )
        if scale_layout not in FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS:
            raise ValueError(
                f"scale_layout must be in {FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS}, "
                f"got {scale_layout!r}"
            )
        self.k = k_int
        self.groups_k = k_int // FUSED_RMSNORM_MXFP8_BLOCK_SIZE
        self.k_tiles = (self.groups_k + 3) // 4
        self.iters = (k_int + _ELEMS_PER_ITER - 1) // _ELEMS_PER_ITER
        self.act_dtype = str(act_dtype)
        self.is_act_bf16 = self.act_dtype == "bfloat16"
        self.weight_dtype = str(weight_dtype)
        self.scale_layout = str(scale_layout)
        self.is_swizzled = self.scale_layout == "swizzled_128x4"
        self.fuse_residual = bool(fuse_residual)
        self.emit_normed = bool(emit_normed)
        if bool(emit_scale_rows) and self.scale_layout == "linear":
            raise ValueError(
                "emit_scale_rows=True is redundant with scale_layout='linear'; "
                "use scale_out directly"
            )
        self.emit_scale_rows = bool(emit_scale_rows)
        self.fp64_norm = bool(fp64_norm)
        self.use_pdl = bool(use_pdl)
        self.is_weight_f32 = self.weight_dtype == "float32"
        self.is_weight_bf16 = self.weight_dtype == "bfloat16"

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "warp_sum_lo": cute.struct.Align[cute.struct.MemRange[Uint32, _WARPS], 16],
            "warp_sum_hi": cute.struct.Align[cute.struct.MemRange[Uint32, _WARPS], 16],
            "inv_rms_u32": cute.struct.Align[cute.struct.MemRange[Uint32, 2], 16],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        weight: cute.Pointer,
        residual_out: cute.Pointer,
        normed_out: cute.Pointer,
        q_out: cute.Pointer,
        scale_out: cute.Pointer,
        scale_rows_out: cute.Pointer,
        runtime_m: Int32,
        eps: Float32,
        weight_offset: Float32,
        min_amax: Float32,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        flat = cute.make_layout((Int64(1) << Int64(40),))
        self.kernel(
            cute.make_tensor(x, flat),
            cute.make_tensor(residual, flat),
            cute.make_tensor(weight, flat),
            cute.make_tensor(residual_out, flat),
            cute.make_tensor(normed_out, flat),
            cute.make_tensor(q_out, flat),
            cute.make_tensor(scale_out, flat),
            cute.make_tensor(scale_rows_out, flat),
            runtime_m,
            eps,
            weight_offset,
            min_amax,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        weight: cute.Tensor,
        residual_out: cute.Tensor,
        normed_out: cute.Tensor,
        q_out: cute.Tensor,
        scale_out: cute.Tensor,
        scale_rows_out: cute.Tensor,
        runtime_m: Int32,
        eps: Float32,
        weight_offset: Float32,
        min_amax: Float32,
    ):
        # Strictly wait on upstream producer before ANY global load or store.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        gx, _, _ = cute.arch.grid_dim()
        tid = Int32(tx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        sub_in_warp = lane >> Int32(3)  # 0..3 (4 block-32 groups per warp = 1 k_tile)
        lane_in_sub = lane & Int32(7)  # 0..7 (8 lanes * 4 elems = 32 elems/group)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        warp_sum_lo = storage.warp_sum_lo.get_tensor(cute.make_layout((_WARPS,)))
        warp_sum_hi = storage.warp_sum_hi.get_tensor(cute.make_layout((_WARPS,)))
        inv_rms_u32 = storage.inv_rms_u32.get_tensor(cute.make_layout((2,)))

        # Keep activations in registers and defer weight loads until normalization.
        h_reg = cute.make_rmem_tensor((self.iters * 4,), Float32)

        k_f32 = Float32(float(self.k))
        row = Int32(bx)
        step = Int32(gx)
        while row < runtime_m:
            row_i64 = Int64(row)
            row_elem_base = row_i64 * Int64(self.k)

            # 1. Accumulate FP32 squares while loading unless every row uses FP64.
            # Keep the rounded residual in h_reg for the range fallback as well.
            local_sum_sq_f32 = Float32(0.0)
            for it in cutlass.range_constexpr(self.iters):
                col0 = Int32(it * _ELEMS_PER_ITER) + tid * Int32(4)
                if col0 < Int32(self.k):
                    x_ptr = get_ptr_as_int64(x, row_elem_base + Int64(col0))
                    # A PDL producer can write x while this grid is resident.
                    if cutlass.const_expr(self.use_pdl):
                        xw0, xw1 = ld_global_v2_u32(x_ptr)
                    else:
                        xw0, xw1 = ld_global_nc_v2_u32(x_ptr)
                    h0, h1, h2, h3 = _unpack_act4(xw0, xw1, self.is_act_bf16)
                    if cutlass.const_expr(self.fuse_residual):
                        # Coherent global load (not .nc) because residual may alias residual_out in-place.
                        rw0, rw1 = ld_global_v2_u32(
                            get_ptr_as_int64(residual, row_elem_base + Int64(col0))
                        )
                        r0, r1, r2, r3 = _unpack_act4(rw0, rw1, self.is_act_bf16)
                        h0 = h0 + r0
                        h1 = h1 + r1
                        h2 = h2 + r2
                        h3 = h3 + r3
                        ow0, ow1 = _pack_act4(h0, h1, h2, h3, self.is_act_bf16)
                        st_global_v2_u32(
                            get_ptr_as_int64(residual_out, row_elem_base + Int64(col0)),
                            ow0,
                            ow1,
                        )
                        # Match PyTorch residual_out -> RMSNorm semantics (BF16/FP16 seam).
                        h0, h1, h2, h3 = _unpack_act4(ow0, ow1, self.is_act_bf16)
                    h_reg[it * 4 + 0] = h0
                    h_reg[it * 4 + 1] = h1
                    h_reg[it * 4 + 2] = h2
                    h_reg[it * 4 + 3] = h3

                    if cutlass.const_expr(not self.fp64_norm):
                        local_sum_sq_f32 = (
                            local_sum_sq_f32 + h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3
                        )
                else:
                    for j in cutlass.range_constexpr(4):
                        h_reg[it * 4 + j] = Float32(0.0)

            # 2. Use the existing CTA broadcast to select the precision uniformly.
            # A safe FP32 inverse is always positive; zero requests FP64 instead.
            inv_rms_f32 = Float32(0.0)
            if cutlass.const_expr(not self.fp64_norm):
                for shift in (16, 8, 4, 2, 1):
                    local_sum_sq_f32 = local_sum_sq_f32 + cute.arch.shuffle_sync_bfly(
                        local_sum_sq_f32, offset=shift
                    )
                if lane == Int32(0):
                    warp_sum_lo[warp] = _f32_to_u32(local_sum_sq_f32)
                cute.arch.sync_threads()
                if warp == Int32(0):
                    w_sq_f32 = Float32(0.0)
                    if lane < Int32(_WARPS):
                        w_sq_f32 = _u32_to_f32(warp_sum_lo[lane])
                    for shift in (4, 2, 1):
                        w_sq_f32 = w_sq_f32 + cute.arch.shuffle_sync_bfly(
                            w_sq_f32, offset=shift
                        )
                    if lane == Int32(0):
                        mean_sq = div_rn_f32(w_sq_f32, k_f32) + eps
                        inv_rms_val = Float32(0.0)
                        if mean_sq >= Float32(1.0e-30) and mean_sq <= Float32(1.0e30):
                            inv_rms_val = cute.math.rsqrt(mean_sq, fastmath=False)
                        inv_rms_u32[0] = _f32_to_u32(inv_rms_val)
                cute.arch.sync_threads()
                inv_rms_f32 = _u32_to_f32(inv_rms_u32[0])

            if inv_rms_f32 == Float32(0.0):
                # IEEE FMA and addition preserve NaNs and positive infinity. Even
                # the largest finite BF16 square times K fits comfortably in FP64.
                local_sum_sq = Float64(0.0)
                for j in cutlass.range_constexpr(self.iters * 4):
                    local_sum_sq = _f64_fma_f32_sq_ptx(h_reg[j], local_sum_sq)
                for shift in (16, 8, 4, 2, 1):
                    peer_lo = cute.arch.shuffle_sync_bfly(
                        _f64_lo_u32_ptx(local_sum_sq), offset=shift
                    )
                    peer_hi = cute.arch.shuffle_sync_bfly(
                        _f64_hi_u32_ptx(local_sum_sq), offset=shift
                    )
                    local_sum_sq = _f64_add_ptx(
                        local_sum_sq, _u32x2_to_f64_ptx(peer_lo, peer_hi)
                    )
                if lane == Int32(0):
                    warp_sum_lo[warp] = _f64_lo_u32_ptx(local_sum_sq)
                    warp_sum_hi[warp] = _f64_hi_u32_ptx(local_sum_sq)
                cute.arch.sync_threads()

                if warp == Int32(0):
                    w_sq = Float64(0.0)
                    if lane < Int32(_WARPS):
                        w_sq = _u32x2_to_f64_ptx(warp_sum_lo[lane], warp_sum_hi[lane])
                    for shift in (4, 2, 1):
                        p_lo = cute.arch.shuffle_sync_bfly(
                            _f64_lo_u32_ptx(w_sq), offset=shift
                        )
                        p_hi = cute.arch.shuffle_sync_bfly(
                            _f64_hi_u32_ptx(w_sq), offset=shift
                        )
                        w_sq = _f64_add_ptx(w_sq, _u32x2_to_f64_ptx(p_lo, p_hi))
                    if lane == Int32(0):
                        row_inv_rms = Float64(0.0)
                        if not (w_sq == Float64(0.0) and eps == Float32(0.0)):
                            row_inv_rms = _inv_rms_from_sum_sq_f64_ptx(w_sq, k_f32, eps)
                        inv_rms_u32[0] = _f64_lo_u32_ptx(row_inv_rms)
                        inv_rms_u32[1] = _f64_hi_u32_ptx(row_inv_rms)
                cute.arch.sync_threads()
                inv_rms_f64 = _u32x2_to_f64_ptx(inv_rms_u32[0], inv_rms_u32[1])
                for j in cutlass.range_constexpr(self.iters * 4):
                    h_reg[j] = _mul_f32_f64_to_f32_ptx(h_reg[j], inv_rms_f64)
            else:
                for j in cutlass.range_constexpr(self.iters * 4):
                    h_reg[j] = h_reg[j] * inv_rms_f32

            # 3. Apply weight, optional BF16/FP16 normed_out, and inline block-32 MXFP8 quant!
            row32 = row & Int32(31)
            row4 = (row >> Int32(5)) & Int32(3)
            tile_m = row >> Int32(7)
            swizzle_row_base = Int64(tile_m) * Int64(self.k_tiles * 512) + Int64(
                row32 * 16 + row4 * 4
            )
            q_row_u32_base = row_i64 * Int64(self.k // 4)
            sr_row_base = row_i64 * Int64(self.groups_k)

            for it in cutlass.range_constexpr(self.iters):
                col0 = Int32(it * _ELEMS_PER_ITER) + tid * Int32(4)
                group = (
                    Int32(it * (_ELEMS_PER_ITER // FUSED_RMSNORM_MXFP8_BLOCK_SIZE))
                    + warp * Int32(4)
                    + sub_in_warp
                )
                in_k = col0 < Int32(self.k)
                y0 = Float32(0.0)
                y1 = Float32(0.0)
                y2 = Float32(0.0)
                y3 = Float32(0.0)
                if in_k:
                    if cutlass.const_expr(self.is_weight_f32):
                        w0 = Float32(weight[Int64(col0 + Int32(0))]) + weight_offset
                        w1 = Float32(weight[Int64(col0 + Int32(1))]) + weight_offset
                        w2 = Float32(weight[Int64(col0 + Int32(2))]) + weight_offset
                        w3 = Float32(weight[Int64(col0 + Int32(3))]) + weight_offset
                    else:
                        ww0, ww1 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(weight, Int64(col0))
                        )
                        w0, w1, w2, w3 = _unpack_act4(ww0, ww1, self.is_weight_bf16)
                        w0 = w0 + weight_offset
                        w1 = w1 + weight_offset
                        w2 = w2 + weight_offset
                        w3 = w3 + weight_offset
                    y0 = h_reg[it * 4 + 0] * w0
                    y1 = h_reg[it * 4 + 1] * w1
                    y2 = h_reg[it * 4 + 2] * w2
                    y3 = h_reg[it * 4 + 3] * w3
                    if cutlass.const_expr(self.emit_normed):
                        nw0, nw1 = _pack_act4(y0, y1, y2, y3, self.is_act_bf16)
                        st_global_v2_u32(
                            get_ptr_as_int64(normed_out, row_elem_base + Int64(col0)),
                            nw0,
                            nw1,
                        )

                # Width-8 quarter-warp butterfly amax + NaN-safe flag reduction (uniform across warp).
                blk_nan = (
                    _is_nan_f32(y0)
                    | _is_nan_f32(y1)
                    | _is_nan_f32(y2)
                    | _is_nan_f32(y3)
                )
                blk_amax = Float32(0.0)
                if in_k:
                    a0 = fabs_f32(y0) if _is_nan_f32(y0) == Int32(0) else Float32(0.0)
                    a1 = fabs_f32(y1) if _is_nan_f32(y1) == Int32(0) else Float32(0.0)
                    a2 = fabs_f32(y2) if _is_nan_f32(y2) == Int32(0) else Float32(0.0)
                    a3 = fabs_f32(y3) if _is_nan_f32(y3) == Int32(0) else Float32(0.0)
                    blk_amax = fmax_f32(fmax_f32(a0, a1), fmax_f32(a2, a3))
                for shift in (4, 2, 1):
                    blk_amax = fmax_f32(
                        blk_amax, cute.arch.shuffle_sync_bfly(blk_amax, offset=shift)
                    )
                    blk_nan = blk_nan | cute.arch.shuffle_sync_bfly(
                        blk_nan, offset=shift
                    )

                if in_k and blk_nan == Int32(0) and min_amax > Float32(0.0):
                    blk_amax = fmax_f32(blk_amax, min_amax)

                scale_byte = Uint32(_UE8M0_ONE)
                if in_k:
                    scale_byte = _ue8m0_from_amax_exact(blk_amax, blk_nan)
                    inv_scale = _inv_scale_from_ue8m0_exact(scale_byte)
                    q_word = cvt_f32x4_to_e4m3x4(
                        y0 * inv_scale,
                        y1 * inv_scale,
                        y2 * inv_scale,
                        y3 * inv_scale,
                    )
                    st_global_u32(
                        get_ptr_as_int64(
                            q_out, q_row_u32_base + Int64(col0 >> Int32(2))
                        ),
                        q_word,
                    )

                # Pack 4 consecutive group scale bytes across the 32-lane warp -> 1 u32 store!
                sb_u = scale_byte & Uint32(0xFF)
                sb0 = cute.arch.shuffle_sync(sb_u, Int32(0))
                sb1 = cute.arch.shuffle_sync(sb_u, Int32(8))
                sb2 = cute.arch.shuffle_sync(sb_u, Int32(16))
                sb3 = cute.arch.shuffle_sync(sb_u, Int32(24))
                packed_sf = (
                    sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
                )
                warp_tile_k = Int32(it * _WARPS) + warp
                if warp_tile_k < Int32(self.k_tiles):
                    if cutlass.const_expr(self.is_swizzled):
                        if lane == Int32(0):
                            st_global_u32(
                                get_ptr_as_int64(
                                    scale_out,
                                    swizzle_row_base + Int64(warp_tile_k * 512),
                                ),
                                packed_sf,
                            )
                        if cutlass.const_expr(self.emit_scale_rows):
                            if in_k and lane_in_sub == Int32(0):
                                scale_rows_out[sr_row_base + Int64(group)] = Uint8(sb_u)
                    else:
                        if cutlass.const_expr(self.groups_k % 4 == 0):
                            if lane == Int32(0):
                                st_global_u32(
                                    get_ptr_as_int64(
                                        scale_out,
                                        sr_row_base + Int64(warp_tile_k * 4),
                                    ),
                                    packed_sf,
                                )
                        else:
                            if in_k and lane_in_sub == Int32(0):
                                scale_out[sr_row_base + Int64(group)] = Uint8(sb_u)

            row = row + step
            if row < runtime_m:
                cute.arch.sync_threads()

        # 4. Deterministic UE8M0 1.0 (0x7F) row-padding fill for [runtime_m, align_up(runtime_m, 128)).
        if cutlass.const_expr(self.is_swizzled):
            padded_m = (
                (runtime_m + Int32(FUSED_RMSNORM_MXFP8_ROW_TILE - 1))
                // Int32(FUSED_RMSNORM_MXFP8_ROW_TILE)
            ) * Int32(FUSED_RMSNORM_MXFP8_ROW_TILE)
            pad_row = runtime_m + Int32(bx)
            while pad_row < padded_m:
                p_row32 = pad_row & Int32(31)
                p_row4 = (pad_row >> Int32(5)) & Int32(3)
                p_tile_m = pad_row >> Int32(7)
                p_row_base = Int64(p_tile_m) * Int64(self.k_tiles * 512) + Int64(
                    p_row32 * 16 + p_row4 * 4
                )
                if tid < Int32(self.k_tiles):
                    st_global_u32(
                        get_ptr_as_int64(scale_out, p_row_base + Int64(tid * 512)),
                        Uint32(_UE8M0_ONE_X4),
                    )
                pad_row = pad_row + step

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# Output Shapes, Allocation, Validation, Compile Cache, and Public Launcher
# =============================================================================


def mxfp8_scale_shape(
    m: int, k: int, *, scale_layout: ScaleLayout = "swizzled_128x4"
) -> tuple[int, ...]:
    """Return canonical MXFP8 scale tensor shape for ``(m, k, scale_layout)``."""
    m_i = int(m)
    k_i = int(k)
    if m_i < 0 or m_i > FUSED_RMSNORM_MXFP8_MAX_M:
        raise ValueError(f"m must be in [0, {FUSED_RMSNORM_MXFP8_MAX_M}], got {m}")
    if not (
        FUSED_RMSNORM_MXFP8_MIN_K <= k_i <= FUSED_RMSNORM_MXFP8_MAX_K
        and k_i % FUSED_RMSNORM_MXFP8_K_ALIGN == 0
    ):
        raise ValueError(
            f"k must be in [{FUSED_RMSNORM_MXFP8_MIN_K}, {FUSED_RMSNORM_MXFP8_MAX_K}] "
            f"and divisible by {FUSED_RMSNORM_MXFP8_K_ALIGN}, got {k}"
        )
    if scale_layout == "linear":
        return (m_i, k_i // FUSED_RMSNORM_MXFP8_BLOCK_SIZE)
    if scale_layout == "swizzled_128x4":
        if m_i == 0:
            return (1, 0, (k_i + 127) // 128, 32, 4, 4)
        from .api import dense_rows_storage_shapes

        return dense_rows_storage_shapes(m_i, k_i, k_alignment=64)[2]
    raise ValueError(
        f"scale_layout must be in {FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS}, got {scale_layout!r}"
    )


@dataclass
class FusedRmsNormMxfp8Outputs:
    """Caller-owned output buffers populated by ``fused_rmsnorm_mxfp8``."""

    q_out: torch.Tensor  # [max_m, K] float8_e4m3fn
    scale_out: torch.Tensor  # swizzled_128x4 or [max_m, K//32] uint8/float8_e8m0fnu
    residual_out: torch.Tensor | None = None  # [max_m, K] bf16/fp16
    normed_out: torch.Tensor | None = None  # [max_m, K] bf16/fp16
    scale_rows_out: torch.Tensor | None = None  # [max_m, K//32] uint8/float8_e8m0fnu


def allocate_fused_rmsnorm_mxfp8_outputs(
    m: int,
    k: int,
    *,
    device: torch.device | str,
    act_dtype: torch.dtype = torch.bfloat16,
    scale_layout: ScaleLayout = "swizzled_128x4",
    scale_dtype: torch.dtype = torch.uint8,
    fuse_residual: bool = False,
    emit_normed: bool = False,
    emit_scale_rows: bool = False,
) -> FusedRmsNormMxfp8Outputs:
    """Allocate caller-owned contiguous buffers for ``fused_rmsnorm_mxfp8``."""
    if act_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"act_dtype must be bf16 or fp16, got {act_dtype}")
    if scale_dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError(
            f"scale_dtype must be uint8 or float8_e8m0fnu, got {scale_dtype}"
        )
    if emit_scale_rows and scale_layout == "linear":
        raise ValueError(
            "emit_scale_rows=True is redundant with scale_layout='linear'; "
            "use scale_out directly"
        )
    s_shape = mxfp8_scale_shape(m, k, scale_layout=scale_layout)
    m_i, k_i = int(m), int(k)
    groups_k = k_i // FUSED_RMSNORM_MXFP8_BLOCK_SIZE
    return FusedRmsNormMxfp8Outputs(
        q_out=torch.empty((m_i, k_i), dtype=torch.float8_e4m3fn, device=device),
        scale_out=torch.empty(s_shape, dtype=scale_dtype, device=device),
        residual_out=(
            torch.empty((m_i, k_i), dtype=act_dtype, device=device)
            if fuse_residual
            else None
        ),
        normed_out=(
            torch.empty((m_i, k_i), dtype=act_dtype, device=device)
            if emit_normed
            else None
        ),
        scale_rows_out=(
            torch.empty((m_i, groups_k), dtype=scale_dtype, device=device)
            if emit_scale_rows
            else None
        ),
    )


def _narrow_f32(val: float, name: str) -> float:
    f64 = float(val)
    if not math.isfinite(f64):
        raise ValueError(f"{name} must be finite, got {val}")
    try:
        f32 = float(struct.unpack("<f", struct.pack("<f", f64))[0])
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float32, got {val}") from exc
    if not math.isfinite(f32):
        raise ValueError(f"{name} overflows float32, got {val}")
    return f32


def _pointer(tensor: torch.Tensor, *, override_dtype=None, align: int | None = None):
    if tensor.is_neg() or tensor.is_conj():
        raise ValueError("raw device pointer operand must not have lazy neg/conj flags")
    if not tensor.is_contiguous():
        raise ValueError("raw device pointer operand must be contiguous")
    dt = _DTYPES[tensor.dtype] if override_dtype is None else override_dtype
    assumed = tensor.element_size() if align is None else int(align)
    if int(tensor.data_ptr()) % assumed != 0:
        raise ValueError(
            f"tensor pointer {hex(int(tensor.data_ptr()))} is not {assumed}-byte aligned"
        )
    return make_ptr(
        dt, int(tensor.data_ptr()), cute.AddressSpace.gmem, assumed_align=assumed
    )


def _dummy_pointer(cute_dtype, align: int = 16):
    return make_ptr(cute_dtype, 16, cute.AddressSpace.gmem, assumed_align=align)


def _tensor_byte_range(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    return start, start + nbytes


def _check_aliasing(
    write_tensors: tuple[tuple[str, torch.Tensor], ...],
    readonly_tensors: tuple[tuple[str, torch.Tensor], ...],
    *,
    allow_inplace_residual: bool = False,
) -> None:
    """Reject destructive aliasing; permit ONLY exact ``outputs.residual_out is residual``."""
    write_ranges = [(name, t, *_tensor_byte_range(t)) for name, t in write_tensors]
    for i, (name_a, _, sa, ea) in enumerate(write_ranges):
        if sa == ea:
            continue
        for name_b, _, sb, eb in write_ranges[i + 1 :]:
            if sb == eb:
                continue
            if sa < eb and sb < ea:
                raise ValueError(
                    f"fused_rmsnorm_mxfp8 written buffers {name_a!r} and {name_b!r} must not overlap"
                )
    for name_w, tw, sw, ew in write_ranges:
        if sw == ew:
            continue
        for name_r, tr in readonly_tensors:
            sr, er = _tensor_byte_range(tr)
            if sr == er:
                continue
            if sw < er and sr < ew:
                if (
                    allow_inplace_residual
                    and name_w == "outputs.residual_out"
                    and name_r == "residual"
                    and tw is tr
                ):
                    continue
                raise ValueError(
                    f"fused_rmsnorm_mxfp8 written buffer {name_w!r} must not overlap input {name_r!r}"
                )


def _require_tensor(
    t: torch.Tensor,
    name: str,
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    *,
    min_align: int = 1,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} must reside on {device}, got {t.device}")
    if t.dtype not in dtypes:
        raise ValueError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if t.is_neg() or t.is_conj():
        raise ValueError(f"{name} must not have lazy neg/conj metadata flags")
    if t.numel() > 0 and int(t.data_ptr()) % min_align != 0:
        raise ValueError(f"{name} must be {min_align}-byte aligned")


def _forbid_cold_compile_during_capture(ordinal: int, target: str) -> None:
    if torch.cuda.is_available():
        with torch.cuda.device(ordinal):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"cold compilation of {target} is forbidden during CUDA stream capture; "
                    "warm or call compile_fused_rmsnorm_mxfp8() before capture"
                )


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True for consumer Blackwell (SM120/SM121) with a supported CUTLASS DSL."""
    if isinstance(device, bool):
        raise ValueError(
            f"device must be torch.device, str, int, or None, got {device!r}"
        )
    dev = torch.device("cuda", device) if type(device) is int else device
    return bool(default_is_supported(device=dev))


@program_cache
def _compile_fused_rmsnorm_mxfp8_cached(
    ordinal: int,
    k: int,
    act_dtype: ActDtypeName,
    weight_dtype: WeightDtypeName,
    scale_layout: ScaleLayout,
    fuse_residual: bool,
    emit_normed: bool,
    emit_scale_rows: bool,
    fp64_norm: bool,
    use_pdl: bool,
):
    key = (
        int(k),
        str(act_dtype),
        str(weight_dtype),
        str(scale_layout),
        bool(fuse_residual),
        bool(emit_normed),
        bool(emit_scale_rows),
        bool(fp64_norm),
        bool(use_pdl),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target="quantization.fused_rmsnorm_mxfp8",
        cache_key=key,
    )
    _forbid_cold_compile_during_capture(ordinal, "quantization.fused_rmsnorm_mxfp8")
    if not is_supported(torch.device("cuda", int(ordinal))):
        raise RuntimeError(
            f"FusedRmsNormMxfp8Kernel requires consumer Blackwell (SM120/SM121) on cuda:{ordinal}"
        )
    kernel = FusedRmsNormMxfp8Kernel(
        k=k,
        act_dtype=act_dtype,
        weight_dtype=weight_dtype,
        scale_layout=scale_layout,
        fuse_residual=fuse_residual,
        emit_normed=emit_normed,
        emit_scale_rows=emit_scale_rows,
        fp64_norm=fp64_norm,
        use_pdl=use_pdl,
    )
    act_cute = BFloat16 if act_dtype == "bfloat16" else Float16
    w_cute = (
        BFloat16
        if weight_dtype == "bfloat16"
        else Float16
        if weight_dtype == "float16"
        else Float32
    )
    scale_align = 4 if (scale_layout == "swizzled_128x4" or (k // 32) % 4 == 0) else 1
    fake = (
        _dummy_pointer(act_cute, 8),  # x
        _dummy_pointer(act_cute, 8),  # residual
        _dummy_pointer(w_cute, 4 if w_cute is Float32 else 8),  # weight
        _dummy_pointer(act_cute, 8),  # residual_out
        _dummy_pointer(act_cute, 8),  # normed_out
        _dummy_pointer(Uint32, 4),  # q_out (u32-packed e4m3x4)
        _dummy_pointer(Uint8, scale_align),  # scale_out (matches launch & validation!)
        _dummy_pointer(Uint8, 1),  # scale_rows_out
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Float32(1e-6),
            Float32(0.0),
            Float32(0.0),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "quantization.fused_rmsnorm_mxfp8", _COMPILE_VERSION, key
            ),
        )

    def run(
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        residual_out: torch.Tensor | None,
        normed_out: torch.Tensor | None,
        q_out: torch.Tensor,
        scale_out: torch.Tensor,
        scale_rows_out: torch.Tensor | None,
        *,
        runtime_m: int,
        eps: float,
        weight_offset: float,
        min_amax: float,
        grid_x: int,
    ) -> None:
        if fuse_residual and (residual is None or residual_out is None):
            raise ValueError(
                "residual and residual_out are required when fuse_residual=True"
            )
        if emit_normed and normed_out is None:
            raise ValueError("normed_out is required when emit_normed=True")
        if emit_scale_rows and scale_rows_out is None:
            raise ValueError("scale_rows_out is required when emit_scale_rows=True")
        ptrs = (
            _pointer(x, align=8),
            _pointer(residual, align=8)
            if fuse_residual and residual is not None
            else _dummy_pointer(act_cute, 8),
            _pointer(weight, align=4 if w_cute is Float32 else 8),
            _pointer(residual_out, align=8)
            if fuse_residual and residual_out is not None
            else _dummy_pointer(act_cute, 8),
            _pointer(normed_out, align=8)
            if emit_normed and normed_out is not None
            else _dummy_pointer(act_cute, 8),
            _pointer(q_out, override_dtype=Uint32, align=4),
            _pointer(
                scale_out,
                override_dtype=Uint8,
                align=4
                if (scale_layout == "swizzled_128x4" or (k // 32) % 4 == 0)
                else 1,
            ),
            _pointer(scale_rows_out, override_dtype=Uint8, align=1)
            if emit_scale_rows and scale_rows_out is not None
            else _dummy_pointer(Uint8, 1),
        )
        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    *ptrs,
                    Int32(runtime_m),
                    Float32(eps),
                    Float32(weight_offset),
                    Float32(min_amax),
                    Int32(grid_x),
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)


@dataclass(frozen=True)
class PreparedFusedRmsNormMxfp8:
    """Validated pre-compiled handle returned by ``compile_fused_rmsnorm_mxfp8``."""

    ordinal: int
    k: int
    act_dtype: ActDtypeName
    weight_dtype: WeightDtypeName
    scale_layout: ScaleLayout
    fuse_residual: bool
    emit_normed: bool
    emit_scale_rows: bool
    fp64_norm: bool
    use_pdl: bool
    _compiled: object

    @property
    def __b12x_programs__(self):
        return getattr(self._compiled, "__b12x_programs__", ())

    @property
    def __b12x_dependencies__(self):
        return (self._compiled,)

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
        eps: float = 1e-6,
        weight_offset: float = 0.0,
        min_amax: float = 0.0,
        scale_dtype: torch.dtype = torch.uint8,
        runtime_m: int | None = None,
        outputs: FusedRmsNormMxfp8Outputs | None = None,
    ) -> FusedRmsNormMxfp8Outputs:
        """Execute this prepared specialization with full shape/dtype/device/aliasing checks."""
        if x.ndim != 2 or int(x.shape[1]) != self.k:
            raise ValueError(f"x must have shape [M, {self.k}], got {tuple(x.shape)}")
        if x.dtype != getattr(torch, self.act_dtype):
            raise ValueError(
                f"x dtype {x.dtype} does not match prepared {self.act_dtype}"
            )
        if weight.dtype != getattr(torch, self.weight_dtype):
            raise ValueError(
                f"weight dtype {weight.dtype} does not match prepared {self.weight_dtype}"
            )
        if x.device != torch.device("cuda", self.ordinal):
            raise ValueError(
                f"x device {x.device} does not match prepared cuda:{self.ordinal}"
            )
        if (residual is not None) != self.fuse_residual:
            raise ValueError(
                f"residual presence ({residual is not None}) does not match "
                f"prepared fuse_residual={self.fuse_residual}"
            )
        return _validate_and_launch_fused_rmsnorm_mxfp8(
            x,
            weight,
            residual=residual,
            eps=eps,
            weight_offset=weight_offset,
            min_amax=min_amax,
            scale_layout=self.scale_layout,
            scale_dtype=scale_dtype,
            emit_normed=self.emit_normed,
            emit_scale_rows=self.emit_scale_rows,
            runtime_m=runtime_m,
            outputs=outputs,
            prepared=self,
        )


def compile_fused_rmsnorm_mxfp8(
    ordinal: int,
    k: int,
    *,
    act_dtype: ActDtypeName = "bfloat16",
    weight_dtype: WeightDtypeName = "bfloat16",
    scale_layout: ScaleLayout = "swizzled_128x4",
    fuse_residual: bool = False,
    emit_normed: bool = False,
    emit_scale_rows: bool = False,
    fp64_norm: bool = False,
    use_pdl: bool | None = None,
) -> PreparedFusedRmsNormMxfp8:
    """Compile or fetch a validated SM120 ``FusedRmsNormMxfp8Kernel`` handle."""
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_FUSED_RMSNORM_MXFP8_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    compiled = _compile_fused_rmsnorm_mxfp8_cached(
        int(ordinal),
        int(k),
        str(act_dtype),  # type: ignore[arg-type]
        str(weight_dtype),  # type: ignore[arg-type]
        str(scale_layout),  # type: ignore[arg-type]
        bool(fuse_residual),
        bool(emit_normed),
        bool(emit_scale_rows),
        bool(fp64_norm),
        bool(resolved_pdl),
    )
    return PreparedFusedRmsNormMxfp8(
        ordinal=int(ordinal),
        k=int(k),
        act_dtype=str(act_dtype),  # type: ignore[arg-type]
        weight_dtype=str(weight_dtype),  # type: ignore[arg-type]
        scale_layout=str(scale_layout),  # type: ignore[arg-type]
        fuse_residual=bool(fuse_residual),
        emit_normed=bool(emit_normed),
        emit_scale_rows=bool(emit_scale_rows),
        fp64_norm=bool(fp64_norm),
        use_pdl=bool(resolved_pdl),
        _compiled=compiled,
    )


def _validate_and_launch_fused_rmsnorm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    min_amax: float,
    scale_layout: ScaleLayout,
    scale_dtype: torch.dtype,
    emit_normed: bool,
    emit_scale_rows: bool,
    runtime_m: int | None,
    outputs: FusedRmsNormMxfp8Outputs | None,
    prepared: PreparedFusedRmsNormMxfp8 | None = None,
    fp64_norm: bool = False,
    use_pdl: bool | None = None,
) -> FusedRmsNormMxfp8Outputs:
    """Validate runtime operands and launch the prepared or cached specialization."""
    max_m, k = (int(s) for s in x.shape)
    if not 0 <= max_m <= FUSED_RMSNORM_MXFP8_MAX_M:
        raise ValueError(
            f"max_m must be in [0, {FUSED_RMSNORM_MXFP8_MAX_M}], got {max_m}"
        )
    if not (
        FUSED_RMSNORM_MXFP8_MIN_K <= k <= FUSED_RMSNORM_MXFP8_MAX_K
        and k % FUSED_RMSNORM_MXFP8_K_ALIGN == 0
    ):
        raise ValueError(
            f"K must be in [{FUSED_RMSNORM_MXFP8_MIN_K}, {FUSED_RMSNORM_MXFP8_MAX_K}] "
            f"and divisible by {FUSED_RMSNORM_MXFP8_K_ALIGN}, got {k}"
        )
    if scale_layout not in FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS:
        raise ValueError(
            f"scale_layout must be in {FUSED_RMSNORM_MXFP8_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    if emit_scale_rows and scale_layout == "linear":
        raise ValueError(
            "emit_scale_rows=True is redundant with scale_layout='linear'; "
            "use scale_out directly"
        )
    eff_m = max_m if runtime_m is None else int(runtime_m)
    if not 0 <= eff_m <= max_m:
        raise ValueError(f"runtime_m must be in [0, {max_m}], got {eff_m}")

    eps_f32 = _narrow_f32(eps, "eps")
    if eps_f32 < 0.0:
        raise ValueError(f"eps must be nonnegative in float32, got {eps}")
    woff_f32 = _narrow_f32(weight_offset, "weight_offset")
    min_amax_f32 = _narrow_f32(min_amax, "min_amax")
    if min_amax_f32 < 0.0:
        raise ValueError(f"min_amax must be >= 0.0, got {min_amax}")

    device = x.device
    _require_tensor(x, "x", (torch.bfloat16, torch.float16), device, min_align=8)
    _require_tensor(
        weight,
        "weight",
        (torch.bfloat16, torch.float16, torch.float32),
        device,
        min_align=4 if weight.dtype == torch.float32 else 8,
    )
    if tuple(weight.shape) != (k,):
        raise ValueError(f"weight must have shape ({k},), got {tuple(weight.shape)}")
    if prepared is None and device.type != "cuda":
        raise ValueError(f"fused_rmsnorm_mxfp8 requires CUDA tensors, got {device}")

    fuse_residual = residual is not None
    if fuse_residual:
        assert residual is not None
        _require_tensor(residual, "residual", (x.dtype,), device, min_align=8)
        if tuple(residual.shape) != (max_m, k):
            raise ValueError(
                f"residual must have shape {(max_m, k)}, got {tuple(residual.shape)}"
            )

    if outputs is None:
        outputs = allocate_fused_rmsnorm_mxfp8_outputs(
            max_m,
            k,
            device=device,
            act_dtype=x.dtype,
            scale_layout=scale_layout,
            scale_dtype=scale_dtype,
            fuse_residual=fuse_residual,
            emit_normed=emit_normed,
            emit_scale_rows=emit_scale_rows,
        )
    else:
        _require_tensor(
            outputs.q_out, "outputs.q_out", (torch.float8_e4m3fn,), device, min_align=4
        )
        if tuple(outputs.q_out.shape) != (max_m, k):
            raise ValueError(
                f"outputs.q_out must have shape {(max_m, k)}, got {tuple(outputs.q_out.shape)}"
            )
        groups_k = k // FUSED_RMSNORM_MXFP8_BLOCK_SIZE
        expected_scale_shape = mxfp8_scale_shape(max_m, k, scale_layout=scale_layout)
        expected_scale_numel = math.prod(expected_scale_shape)
        scale_align = 4 if scale_layout == "swizzled_128x4" or groups_k % 4 == 0 else 1
        _require_tensor(
            outputs.scale_out,
            "outputs.scale_out",
            (torch.uint8, torch.float8_e8m0fnu),
            device,
            min_align=scale_align,
        )
        # Allow either canonical 6D (1, row_tiles, k_tiles, 32, 4, 4) or flat 1D buffer of exact size.
        if tuple(outputs.scale_out.shape) != expected_scale_shape and not (
            scale_layout == "swizzled_128x4"
            and outputs.scale_out.ndim == 1
            and int(outputs.scale_out.numel()) == expected_scale_numel
        ):
            raise ValueError(
                f"outputs.scale_out must have shape {expected_scale_shape} "
                f"(or flat ({expected_scale_numel},)), got {tuple(outputs.scale_out.shape)}"
            )
        if fuse_residual:
            if outputs.residual_out is None:
                raise ValueError(
                    "outputs.residual_out must be provided when residual is not None"
                )
            _require_tensor(
                outputs.residual_out,
                "outputs.residual_out",
                (x.dtype,),
                device,
                min_align=8,
            )
            if tuple(outputs.residual_out.shape) != (max_m, k):
                raise ValueError(
                    f"outputs.residual_out must have shape {(max_m, k)}, "
                    f"got {tuple(outputs.residual_out.shape)}"
                )
        if emit_normed:
            if outputs.normed_out is None:
                raise ValueError(
                    "outputs.normed_out must be provided when emit_normed=True"
                )
            _require_tensor(
                outputs.normed_out,
                "outputs.normed_out",
                (x.dtype,),
                device,
                min_align=8,
            )
            if tuple(outputs.normed_out.shape) != (max_m, k):
                raise ValueError(
                    f"outputs.normed_out must have shape {(max_m, k)}, "
                    f"got {tuple(outputs.normed_out.shape)}"
                )
        if emit_scale_rows:
            if outputs.scale_rows_out is None:
                raise ValueError(
                    "outputs.scale_rows_out must be provided when emit_scale_rows=True"
                )
            _require_tensor(
                outputs.scale_rows_out,
                "outputs.scale_rows_out",
                (torch.uint8, torch.float8_e8m0fnu),
                device,
                min_align=1,
            )
            if tuple(outputs.scale_rows_out.shape) != (max_m, groups_k):
                raise ValueError(
                    f"outputs.scale_rows_out must have shape {(max_m, groups_k)}, "
                    f"got {tuple(outputs.scale_rows_out.shape)}"
                )

    write_list: list[tuple[str, torch.Tensor]] = [
        ("outputs.q_out", outputs.q_out),
        ("outputs.scale_out", outputs.scale_out),
    ]
    if fuse_residual and outputs.residual_out is not None:
        write_list.append(("outputs.residual_out", outputs.residual_out))
    if emit_normed and outputs.normed_out is not None:
        write_list.append(("outputs.normed_out", outputs.normed_out))
    if emit_scale_rows and outputs.scale_rows_out is not None:
        write_list.append(("outputs.scale_rows_out", outputs.scale_rows_out))

    readonly_list: list[tuple[str, torch.Tensor]] = [("x", x), ("weight", weight)]
    if fuse_residual and residual is not None:
        readonly_list.append(("residual", residual))
    _check_aliasing(
        tuple(write_list),
        tuple(readonly_list),
        allow_inplace_residual=fuse_residual,
    )

    if eff_m == 0:
        return outputs

    if prepared is None:
        act_dtype_name: ActDtypeName = (
            "bfloat16" if x.dtype == torch.bfloat16 else "float16"
        )
        weight_dtype_name: WeightDtypeName = (
            "bfloat16"
            if weight.dtype == torch.bfloat16
            else "float16"
            if weight.dtype == torch.float16
            else "float32"
        )
        prepared = compile_fused_rmsnorm_mxfp8(
            int(device.index),
            k,
            act_dtype=act_dtype_name,
            weight_dtype=weight_dtype_name,
            scale_layout=scale_layout,
            fuse_residual=fuse_residual,
            emit_normed=emit_normed,
            emit_scale_rows=emit_scale_rows,
            fp64_norm=fp64_norm,
            use_pdl=use_pdl,
        )
    grid_x = min(
        max(
            eff_m,
            ((eff_m + FUSED_RMSNORM_MXFP8_ROW_TILE - 1) // FUSED_RMSNORM_MXFP8_ROW_TILE)
            * FUSED_RMSNORM_MXFP8_ROW_TILE
            if scale_layout == "swizzled_128x4"
            else eff_m,
        ),
        _MAX_GRID_CTAS,
    )
    prepared._compiled(  # type: ignore[operator]
        x,
        residual,
        weight,
        outputs.residual_out,
        outputs.normed_out,
        outputs.q_out,
        outputs.scale_out,
        outputs.scale_rows_out,
        runtime_m=eff_m,
        eps=eps_f32,
        weight_offset=woff_f32,
        min_amax=min_amax_f32,
        grid_x=grid_x,
    )
    return outputs


def fused_rmsnorm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    min_amax: float = 0.0,
    scale_layout: ScaleLayout = "swizzled_128x4",
    scale_dtype: torch.dtype = torch.uint8,
    emit_normed: bool = False,
    emit_scale_rows: bool = False,
    runtime_m: int | None = None,
    outputs: FusedRmsNormMxfp8Outputs | None = None,
    fp64_norm: bool = False,
    use_pdl: bool | None = None,
) -> FusedRmsNormMxfp8Outputs:
    """Run SM120 single-launch fused [Residual-Add] + RMSNorm + MXFP8 quantization.

    CUDA-graph safe with zero host sync and zero dynamic allocation once
    ``outputs`` are preallocated and the exact specialization is warmed/compiled
    before stream capture. Supports sub-capacity execution ``runtime_m <= max_m``
    and clean early return when ``runtime_m == 0``.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got {tuple(x.shape)}")
    return _validate_and_launch_fused_rmsnorm_mxfp8(
        x,
        weight,
        residual=residual,
        eps=eps,
        weight_offset=weight_offset,
        min_amax=min_amax,
        scale_layout=scale_layout,
        scale_dtype=scale_dtype,
        emit_normed=emit_normed,
        emit_scale_rows=emit_scale_rows,
        runtime_m=runtime_m,
        outputs=outputs,
        fp64_norm=fp64_norm,
        use_pdl=use_pdl,
    )


__all__ = [
    "FUSED_RMSNORM_MXFP8_BLOCK_SIZE",
    "FUSED_RMSNORM_MXFP8_MAX_K",
    "FUSED_RMSNORM_MXFP8_MAX_M",
    "FUSED_RMSNORM_MXFP8_MIN_K",
    "FUSED_RMSNORM_MXFP8_ROW_TILE",
    "FusedRmsNormMxfp8Kernel",
    "FusedRmsNormMxfp8Outputs",
    "PreparedFusedRmsNormMxfp8",
    "allocate_fused_rmsnorm_mxfp8_outputs",
    "compile_fused_rmsnorm_mxfp8",
    "fused_rmsnorm_mxfp8",
    "is_supported",
    "mxfp8_scale_shape",
]
