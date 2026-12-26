"""Single-launch SM120 CuTe-DSL Fused Gated RMSNorm + NVFP4 Quantization kernel.

Fuses the recurrent/linear-attention output normalization boundary (Qwen3.8/Qwen4
GDN, GLM-5.3/Kimi-3 KDA, Nemotron-H Mamba-2 SSD) into a single GPU launch with
one HBM read per row, eliminating the full-width BF16 intermediate write+read
between gated per-head/per-group RMSNorm and NVFP4 quantization before o_proj:

1. Optional device-side ``live_rows`` liveness mask (CUDA-Graph variable-batch
   serving): rows ``row >= live_rows[0]`` emit deterministic zeros for
   ``normed_out``, ``fp4_out``, and ``scale_out``, and ``1.0`` for
   ``global_scale_out``, without reading ``hidden`` or ``gate``.
2. Gate activation in FP32 with IEEE RN division:
   - ``silu``: ``gate * sigmoid(gate)``
   - ``sigmoid``: ``sigmoid(gate)``
   Supports contiguous ``gate`` or strided 2D/3D ``gate`` slices (for example
   views into a fused QKVZ projection buffer with 16-byte-aligned row stride).
3. Per-head/per-group RMSNorm (``D in {64, 128, 256, 512}``). The default
   (``fp64_norm=False``) uses FP32 with FP64 recovery for overflow/underflow.
   Set ``fp64_norm=True`` for FP64 normalization on every head.
   - ``norm_before_gate=True``: ``y = weight * rmsnorm(hidden) * act(gate)``
   - ``norm_before_gate=False``: ``y = weight * rmsnorm(hidden * act(gate))``
   Supports shared ``[D]`` or per-head ``[H, D]`` weights in BF16 or FP32,
   optional additive ``weight_offset``, and optional exact BF16 intermediate
   rounding parity (``round_normalized`` / ``bf16_weight``). When both the
   head sum-of-squares and ``eps`` are identically zero, inverse RMS is defined
   as ``0.0`` so all-zero heads emit deterministic zeros rather than ``NaN``.
4. Exact non-saturating BF16 intermediate rounding (preserving ``+/-Inf`` and
   ``NaN``) with optional BF16 ``normed_out`` emission (inference-only; supports
   race-free exact in-place ``normed_out is hidden``).
5. Static scalar/per-row ``global_scale`` OR dynamic per-row
   ``global_scale_out[row] = (448 * 6) / row_amax`` (fallback ``1.0`` on zero,
   non-finite, or overflowing-ratio rows).
6. Inline block-16 NVFP4 E2M1/UE4M3 quantization writing 64-bit packed FP4
   words directly to ``fp4_out`` and 32-bit packed 4-byte UE4M3 scale words
   directly into SM120 128x4 swizzled MMA layout (with deterministic 32-bit
   zero-padding of padded rows ``[m, align_up(m, 128))``) or linear layout.
7. When SM120 Programmatic Dependent Launch (PDL) is enabled, wait at entry
   before any global access and trigger dependents after ``sync_threads()`` at exit.

Memory hierarchy (256 threads / 8 warps per CTA, 1 thread = 16 elements = 1 NVFP4 block):
- Per-head RMSNorm uses warp-local FP32 or FP64 butterfly reductions with no
  SMEM or CTA barriers. Extreme FP32 heads repeat the reduction from registers.
- Static ``global_scale`` (``64 <= H * D <= 32768``): 0 bytes static SMEM,
  pure register streaming, single HBM read per row.
- Dynamic per-row ``global_scale`` (``64 <= H * D <= 8192``): 80 B static SMEM
  (register-resident) for ``H * D <= 4096``, and <= 16,464 B static SMEM
  (BF16x2 row staging) for ``4096 < H * D <= 8192``, preserving a single HBM
  read per row.
"""

from __future__ import annotations

import math
import struct
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Float64, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import (
    DeferredCuTeKernel,
    attach_programs,
    planning,
    program_keys,
    record_program,
    retain_program_carriers,
)
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.gating import has_cutlass_dsl, is_b12x
from b12x._lib.intrinsics.constants import FLOAT4_E2M1_MAX, FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e2m1x8_f32,
    cvt_f32_to_e4m3,
    fp8_e4m3_to_f32_and_rcp,
)
from b12x._lib.intrinsics.math import (
    align_up,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    rcp_approx_ftz,
)
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u32,
    st_global_u64,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.quantization import quantize_block_fp4
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

FUSED_GATED_RMSNORM_NVFP4_GATE_ACTIVATIONS = ("silu", "sigmoid")
FUSED_GATED_RMSNORM_NVFP4_HEAD_DIMS = (64, 128, 256, 512)
FUSED_GATED_RMSNORM_NVFP4_SCALE_LAYOUTS = ("swizzled_128x4", "linear")
FUSED_GATED_RMSNORM_NVFP4_WEIGHT_DTYPES = ("bfloat16", "float32")
FUSED_GATED_RMSNORM_NVFP4_MIN_K = 64
FUSED_GATED_RMSNORM_NVFP4_MAX_K_DYNAMIC = 8192
FUSED_GATED_RMSNORM_NVFP4_MAX_K_STATIC = 32768
FUSED_GATED_RMSNORM_NVFP4_THREADS = 256
FUSED_GATED_RMSNORM_NVFP4_WARPS = 8
FUSED_GATED_RMSNORM_NVFP4_MAX_GRID_CTAS = 4096
FUSED_GATED_RMSNORM_NVFP4_MAX_M = (
    (1 << 31) - 1 - 128 - FUSED_GATED_RMSNORM_NVFP4_MAX_GRID_CTAS
)
_NVFP4_MAX_PRODUCT = 448.0 * 6.0  # 2688.0

_CACHE_LOCK = threading.RLock()
_EXEC_CACHE: dict[tuple[Any, ...], object] = {}
_KERNEL_CACHE: dict[tuple[Any, ...], "_FusedGatedRmsNormNvfp4Bundle"] = {}
register_program_cache(_KERNEL_CACHE, lock=_CACHE_LOCK)
register_program_cache(_EXEC_CACHE, lock=_CACHE_LOCK)


# ---------------------------------------------------------------------------
# Pure PTX Helpers (all has_side_effects=False) and Convergent Shuffles
# ---------------------------------------------------------------------------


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
def _pack_f32x2_to_bf16x2_exact(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two FP32 values to BF16x2 with IEEE RN (preserving +/-Inf and NaN)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _unpack_bf16x2_to_f32x2(
    bf2: Uint32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    """Exact bit-preserving promotion of packed BF16x2 to (f0, f1) in FP32."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xFFFF0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }""",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)), Float32(
        llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)
    )


@dsl_user_op
def _round_f32_to_bf16_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Round FP32 to BF16 (IEEE RN) and widen back to FP32, preserving Inf/NaN."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 bf;
                .reg .b32 bits;
                cvt.rn.bf16.f32 bf, $1;
                cvt.u32.u16 bits, bf;
                shl.b32 bits, bits, 16;
                mov.b32 $0, bits;
            }""",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f64_fma_f32_sq_ptx(h_val: Float32, acc: Float64, *, loc=None, ip=None) -> Float64:
    """Exact FP64 ``acc + float64(h_val)^2``."""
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
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [Float64(a).ir_value(loc=loc, ip=ip), Float64(b).ir_value(loc=loc, ip=ip)],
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
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [Uint32(lo).ir_value(loc=loc, ip=ip), Uint32(hi).ir_value(loc=loc, ip=ip)],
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
    dim_f32: Float32,
    eps: Float32,
    *,
    loc=None,
    ip=None,
) -> Float64:
    """Exact FP64 ``1.0 / sqrt(sum_sq / dim + eps)`` (returns 0.0 when sum_sq == 0 and eps == 0)."""
    return Float64(
        llvm.inline_asm(
            T.f64(),
            [
                Float64(sum_sq).ir_value(loc=loc, ip=ip),
                Float32(dim_f32).ir_value(loc=loc, ip=ip),
                Float32(eps).ir_value(loc=loc, ip=ip),
            ],
            """{
                .reg .f64 d_k, d_e, d_m, d_r, d_inv;
                .reg .pred p_zero;
                cvt.f64.f32 d_k, $2;
                cvt.f64.f32 d_e, $3;
                div.rn.f64 d_m, $1, d_k;
                add.rn.f64 d_m, d_m, d_e;
                setp.eq.f64 p_zero, d_m, 0d0000000000000000;
                sqrt.rn.f64 d_r, d_m;
                div.rn.f64 d_inv, 0d3FF0000000000000, d_r;
                selp.f64 $0, 0d0000000000000000, d_inv, p_zero;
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
    """Single-rounding FP64 ``float32(float64(h_val) * inv_rms_f64)``."""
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
def _shfl_xor_u32(val: Uint32, offset: Int32) -> Uint32:
    """Convergent NVVM full-warp butterfly shuffle on Uint32."""
    return Uint32(
        cute.arch.shuffle_sync_bfly(
            Uint32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31
        )
    )


@cute.jit
def _shfl_xor_f32_conv(val: Float32, offset: Int32) -> Float32:
    """Convergent NVVM full-warp butterfly shuffle on Float32."""
    return Float32(
        cute.arch.shuffle_sync_bfly(
            Float32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31
        )
    )


@cute.jit
def _shfl_xor_f64(val: Float64, offset: Int32, mask: Uint32) -> Float64:
    lo = cute.arch.shuffle_sync_bfly(_f64_lo_u32_ptx(val), offset, mask=mask)
    hi = cute.arch.shuffle_sync_bfly(_f64_hi_u32_ptx(val), offset, mask=mask)
    return _u32x2_to_f64_ptx(lo, hi)


@cute.jit
def _is_nonfinite_f32(val: Float32) -> Uint32:
    bits = _f32_to_u32(val)
    return Uint32(1) if (bits & Uint32(0x7F800000)) == Uint32(0x7F800000) else Uint32(0)


@cute.jit
def _quantize_block_fp4_fast_safe(
    values: cute.Tensor,
    max_abs: Float32,
    global_scale_val: Float32,
) -> tuple[Uint64, Uint8]:
    """Overflow-safe fast FP4 block quantization."""
    scale_byte = Uint8(0)
    packed64 = Uint64(0)
    if global_scale_val > Float32(0.0) and _is_nonfinite_f32(
        global_scale_val
    ) == Uint32(0):
        fp4_max_rcp = rcp_approx_ftz(Float32(FLOAT4_E2M1_MAX))
        scale_float = (max_abs * global_scale_val) * fp4_max_rcp
        scale_float = fmin_f32(scale_float, Float32(FLOAT8_E4M3_MAX))
        scale_u32 = cvt_f32_to_e4m3(scale_float)
        scale_byte = Uint8(scale_u32 & Uint32(0xFF))
        inv_quantized_scale = fp8_e4m3_to_f32_and_rcp(scale_u32)
        if inv_quantized_scale != Float32(0.0):
            q = cute.make_rmem_tensor((16,), Float32)
            for i in cutlass.range_constexpr(16):
                q[i] = (values[i] * global_scale_val) * inv_quantized_scale
            packed_lo = cvt_e2m1x8_f32(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7])
            packed_hi = cvt_e2m1x8_f32(
                q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]
            )
            packed64 = (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)
    return packed64, scale_byte


# ---------------------------------------------------------------------------
# Host Validation Helpers
# ---------------------------------------------------------------------------


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _require_pdl_bool(use_pdl: object) -> bool:
    if not isinstance(use_pdl, bool):
        raise TypeError(f"use_pdl must be a bool, got {type(use_pdl).__name__}")
    return use_pdl


def _validate_float_param(
    name: str, val: object, *, require_nonnegative: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Fused Gated RMSNorm NVFP4 {name} must be a real number, "
            f"got {type(val).__name__}"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 {name} overflows float, got {val!r}"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 {name} must be finite, got {val!r}"
        )
    if require_nonnegative and fval < 0.0:
        raise ValueError(f"Fused Gated RMSNorm NVFP4 {name} must be >= 0, got {val!r}")
    try:
        narrowed = struct.unpack("f", struct.pack("f", fval))[0]
    except OverflowError as exc:
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 {name} overflows float32, got {val!r}"
        ) from exc
    if not math.isfinite(narrowed):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 {name} is non-finite in float32, got {val!r}"
        )
    return float(narrowed)


def _validate_params(
    *,
    num_heads: int,
    head_dim: int,
    gate_activation: str,
    weight_dtype: str,
    scale_layout: str,
    round_normalized: bool,
    bf16_weight: bool,
    dynamic_global_scale: bool,
    per_row_global_scale: bool,
) -> tuple[int, int, str, str, str]:
    if (
        not _is_valid_int(head_dim)
        or head_dim not in FUSED_GATED_RMSNORM_NVFP4_HEAD_DIMS
    ):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 requires head_dim in "
            f"{FUSED_GATED_RMSNORM_NVFP4_HEAD_DIMS}, got {head_dim!r}"
        )
    if not _is_valid_int(num_heads) or num_heads < 1:
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 requires num_heads >= 1, got {num_heads!r}"
        )
    total_k = int(num_heads) * int(head_dim)
    max_k = (
        FUSED_GATED_RMSNORM_NVFP4_MAX_K_DYNAMIC
        if dynamic_global_scale
        else FUSED_GATED_RMSNORM_NVFP4_MAX_K_STATIC
    )
    if (
        total_k < FUSED_GATED_RMSNORM_NVFP4_MIN_K
        or total_k > max_k
        or total_k % 64 != 0
    ):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 requires {FUSED_GATED_RMSNORM_NVFP4_MIN_K} <= "
            f"num_heads * head_dim <= {max_k} (divisible by 64), got {total_k}"
        )
    if (
        not isinstance(gate_activation, str)
        or gate_activation not in FUSED_GATED_RMSNORM_NVFP4_GATE_ACTIVATIONS
    ):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 gate_activation must be one of "
            f"{FUSED_GATED_RMSNORM_NVFP4_GATE_ACTIVATIONS}, got {gate_activation!r}"
        )
    if (
        not isinstance(weight_dtype, str)
        or weight_dtype not in FUSED_GATED_RMSNORM_NVFP4_WEIGHT_DTYPES
    ):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 weight_dtype must be one of "
            f"{FUSED_GATED_RMSNORM_NVFP4_WEIGHT_DTYPES}, got {weight_dtype!r}"
        )
    if (
        not isinstance(scale_layout, str)
        or scale_layout not in FUSED_GATED_RMSNORM_NVFP4_SCALE_LAYOUTS
    ):
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 scale_layout must be one of "
            f"{FUSED_GATED_RMSNORM_NVFP4_SCALE_LAYOUTS}, got {scale_layout!r}"
        )
    if bool(bf16_weight) and not bool(round_normalized):
        raise ValueError(
            "Fused Gated RMSNorm NVFP4 requires round_normalized=True when bf16_weight=True"
        )
    if bool(dynamic_global_scale) and bool(per_row_global_scale):
        raise ValueError(
            "Fused Gated RMSNorm NVFP4 cannot enable both dynamic_global_scale "
            "and per_row_global_scale"
        )
    return int(num_heads), int(head_dim), gate_activation, weight_dtype, scale_layout


def is_supported(device=None) -> bool:
    """Return True when the target device is Blackwell SM12x with CUTLASS DSL."""
    if isinstance(device, bool):
        return False
    if isinstance(device, int):
        if device < 0 or (
            torch.cuda.is_available() and device >= torch.cuda.device_count()
        ):
            return False
        device = torch.device("cuda", device)
    elif isinstance(device, torch.device):
        if device.type != "cuda":
            return False
        if (
            device.index is not None
            and torch.cuda.is_available()
            and (device.index < 0 or device.index >= torch.cuda.device_count())
        ):
            return False
    try:
        return bool(is_b12x(device) and has_cutlass_dsl())
    except (RuntimeError, ValueError):
        return False


def _check_blackwell_capability(device_ordinal: int) -> None:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(device_ordinal)
        if major != 12:
            raise RuntimeError(
                f"FusedGatedRmsNormNvfp4Kernel requires Blackwell SM12x (major=12), "
                f"got sm_{major}x on cuda:{device_ordinal}"
            )


def fused_gated_rmsnorm_nvfp4_supported(
    *,
    m: int,
    num_heads: int,
    head_dim: int,
    gate_activation: str = "silu",
    weight_dtype: str = "bfloat16",
    scale_layout: str = "swizzled_128x4",
    round_normalized: bool = False,
    bf16_weight: bool = False,
    dynamic_global_scale: bool = False,
    per_row_global_scale: bool = False,
) -> bool:
    """Return True iff the fused gated RMSNorm + NVFP4 configuration is supported."""
    if not _is_valid_int(m) or m < 1 or m > FUSED_GATED_RMSNORM_NVFP4_MAX_M:
        return False
    try:
        _validate_params(
            num_heads=num_heads,
            head_dim=head_dim,
            gate_activation=gate_activation,
            weight_dtype=weight_dtype,
            scale_layout=scale_layout,
            round_normalized=round_normalized,
            bf16_weight=bf16_weight,
            dynamic_global_scale=dynamic_global_scale,
            per_row_global_scale=per_row_global_scale,
        )
    except (TypeError, ValueError):
        return False
    return True


def fused_gated_rmsnorm_nvfp4_scale_shape(
    m: int,
    num_heads: int,
    head_dim: int,
    *,
    scale_layout: str = "swizzled_128x4",
) -> tuple[int, int]:
    """Return required 2D UE4M3 scale tensor shape for ``(m, num_heads, head_dim)``."""
    if not _is_valid_int(m) or m < 0 or m > FUSED_GATED_RMSNORM_NVFP4_MAX_M:
        raise ValueError(
            f"m must be an int in [0, {FUSED_GATED_RMSNORM_NVFP4_MAX_M}], got {m!r}"
        )
    if (
        not _is_valid_int(head_dim)
        or head_dim not in FUSED_GATED_RMSNORM_NVFP4_HEAD_DIMS
    ):
        raise ValueError(
            f"head_dim must be in {FUSED_GATED_RMSNORM_NVFP4_HEAD_DIMS}, got {head_dim!r}"
        )
    if not _is_valid_int(num_heads) or num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads!r}")
    total_k = int(num_heads) * int(head_dim)
    if (
        total_k < FUSED_GATED_RMSNORM_NVFP4_MIN_K
        or total_k > FUSED_GATED_RMSNORM_NVFP4_MAX_K_STATIC
        or total_k % 64 != 0
    ):
        raise ValueError(
            f"num_heads * head_dim must be in [{FUSED_GATED_RMSNORM_NVFP4_MIN_K}, "
            f"{FUSED_GATED_RMSNORM_NVFP4_MAX_K_STATIC}] and divisible by 64, got {total_k}"
        )
    if scale_layout == "swizzled_128x4":
        rows = 0 if m == 0 else align_up(m, 128)
        return (rows, total_k // 16)
    if scale_layout == "linear":
        return (m, total_k // 16)
    raise ValueError(
        f"scale_layout must be one of {FUSED_GATED_RMSNORM_NVFP4_SCALE_LAYOUTS}, "
        f"got {scale_layout!r}"
    )


# ---------------------------------------------------------------------------
# CuTe-DSL Kernel
# ---------------------------------------------------------------------------


class FusedGatedRmsNormNvfp4Kernel:
    """Single-launch SM120 CuTe-DSL Fused Gated RMSNorm + NVFP4 quantization kernel."""

    def __init__(
        self,
        *,
        max_m: int,
        num_heads: int,
        head_dim: int,
        gate_activation: str = "silu",
        norm_before_gate: bool = True,
        weight_per_head: bool = False,
        weight_dtype: str = "bfloat16",
        round_normalized: bool = False,
        bf16_weight: bool = False,
        has_weight_offset: bool = False,
        scale_layout: str = "swizzled_128x4",
        emit_normed: bool = False,
        dynamic_global_scale: bool = False,
        per_row_global_scale: bool = False,
        has_live_rows: bool = False,
        fp64_norm: bool = False,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        if (
            not _is_valid_int(max_m)
            or max_m < 1
            or max_m > FUSED_GATED_RMSNORM_NVFP4_MAX_M
        ):
            raise ValueError(
                f"Fused Gated RMSNorm NVFP4 requires 1 <= max_m <= "
                f"{FUSED_GATED_RMSNORM_NVFP4_MAX_M}, got {max_m!r}"
            )
        nh, hd, gact, wdt, slayout = _validate_params(
            num_heads=num_heads,
            head_dim=head_dim,
            gate_activation=gate_activation,
            weight_dtype=weight_dtype,
            scale_layout=scale_layout,
            round_normalized=round_normalized,
            bf16_weight=bf16_weight,
            dynamic_global_scale=dynamic_global_scale,
            per_row_global_scale=per_row_global_scale,
        )
        self.max_m = int(max_m)
        self.num_heads = nh
        self.head_dim = hd
        self.total_k = nh * hd
        self.k_blocks = self.total_k // 16
        self.num_k_groups = self.total_k // 64

        # 1 thread = 16 elements = 1 NVFP4 block; head reduction is always warp-local.
        self.threads = FUSED_GATED_RMSNORM_NVFP4_THREADS
        self.warps = FUSED_GATED_RMSNORM_NVFP4_WARPS
        self.threads_per_head = self.head_dim // 16  # 4, 8, 16, or 32
        self.heads_per_pass = self.threads // self.threads_per_head
        self.num_passes = (
            self.num_heads + self.heads_per_pass - 1
        ) // self.heads_per_pass

        self.gate_activation = gact
        self.is_silu_gate = gact == "silu"
        self.norm_before_gate = bool(norm_before_gate)
        self.weight_per_head = bool(weight_per_head)
        self.weight_dtype = wdt
        self.weight_is_bf16 = wdt == "bfloat16"
        self.round_normalized = bool(round_normalized)
        self.bf16_weight = bool(bf16_weight)
        self.has_weight_offset = bool(has_weight_offset)
        self.scale_layout = slayout
        self.is_swizzled = slayout == "swizzled_128x4"
        self.emit_normed = bool(emit_normed)
        self.dynamic_global_scale = bool(dynamic_global_scale)
        self.per_row_global_scale = bool(per_row_global_scale)
        self.has_live_rows = bool(has_live_rows)
        self.fp64_norm = bool(fp64_norm)
        self.fast_math = bool(fast_math)
        self.use_pdl = _require_pdl_bool(use_pdl)
        self.split_k_grid = (not self.dynamic_global_scale) and (self.num_passes > 1)
        self.grid_y = self.num_passes if self.split_k_grid else 1

        # Static global_scale uses 0 B SMEM. Dynamic global_scale uses 80 B SMEM
        # when total_k <= 4096 (num_passes == 1, register-resident) and stages
        # packed BF16x2 words in SMEM (<= 16,464 B) when 4096 < total_k <= 8192.
        self.use_smem_row = self.dynamic_global_scale and (self.num_passes > 1)

        # Upper bound for max_m; runtime launches pass dynamic grid_x = grid_ctas_for(m).
        self.grid_ctas = self.grid_ctas_for(self.max_m)

    def grid_ctas_for(self, m: int) -> int:
        """Return the exact dynamic CTA count for a runtime batch size ``m``."""
        rows_work = align_up(int(m), 128) if self.is_swizzled else int(m)
        return min(rows_work, FUSED_GATED_RMSNORM_NVFP4_MAX_GRID_CTAS)

    def smem_bytes(self) -> int:
        """Return static shared memory footprint in bytes (0 B..16,464 B)."""
        if not self.dynamic_global_scale:
            return 0
        base = 8 * 4 + 8 * 4 + 4 * 4  # red_amax[8] + red_bad[8] + scalar[4] = 80 B
        return base + ((self.total_k // 2) * 4 if self.use_smem_row else 0)

    def _smem_cls(self):
        class S:
            pass

        ann: dict[str, Any] = {
            "red_amax": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
            "red_bad": cute.struct.Align[cute.struct.MemRange[Uint32, 8], 16],
            "scalar": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
        }
        if self.use_smem_row:
            ann["row_bf16x2"] = cute.struct.Align[
                cute.struct.MemRange[Uint32, self.total_k // 2], 16
            ]
        S.__annotations__ = ann
        return cute.struct(S)

    @cute.jit
    def _gate_act_f32(self, g: Float32) -> Float32:
        exp_neg = cute.math.exp(-g, fastmath=False)
        sig = div_rn_f32(Float32(1.0), Float32(1.0) + exp_neg)
        if cutlass.const_expr(self.is_silu_gate):
            return g * sig
        return sig

    @cute.jit
    def _normalize_head_f64(
        self, h_vals: cute.Tensor, out: cute.Tensor, eps: Float32, mask: Uint32
    ) -> None:
        # Keep the original numerators and the full inverse RMS, which can
        # exceed FLT_MAX for subnormal inputs with eps == 0.
        total = Float64(0.0)
        for i in cutlass.range_constexpr(16):
            total = _f64_fma_f32_sq_ptx(h_vals[i], total)
        for step in cutlass.range_constexpr(5):
            if cutlass.const_expr((1 << step) < self.threads_per_head):
                total = _f64_add_ptx(
                    total, _shfl_xor_f64(total, Int32(1 << step), mask)
                )
        inv_rms = _inv_rms_from_sum_sq_f64_ptx(total, Float32(self.head_dim), eps)
        for i in cutlass.range_constexpr(16):
            out[i] = _mul_f32_f64_to_f32_ptx(h_vals[i], inv_rms)

    @cute.jit
    def _apply_weight_f32(self, normed: Float32, w: Float32) -> Float32:
        if cutlass.const_expr(self.round_normalized):
            n_bf = _round_f32_to_bf16_f32(normed)
            if cutlass.const_expr(self.bf16_weight):
                w_bf = _round_f32_to_bf16_f32(w)
                return _round_f32_to_bf16_f32(n_bf * w_bf)
            return w * n_bf
        return w * normed

    @cute.jit
    def _swizzled_scale_row_off(self, row: Int32) -> Int64:
        row_tile = Int64(row // Int32(128))
        row_in_tile = row % Int32(128)
        lane32 = row_in_tile % Int32(32)
        quarter = row_in_tile // Int32(32)
        return row_tile * Int64(self.num_k_groups * 512) + Int64(
            lane32 * Int32(16) + quarter * Int32(4)
        )

    @cute.jit
    def _scale_word_off(self, row: Int32, block_idx: Int32) -> Int64:
        if cutlass.const_expr(self.is_swizzled):
            k_group = Int64(block_idx // Int32(4))
            return self._swizzled_scale_row_off(row) + k_group * Int64(512)
        return Int64(row) * Int64(self.k_blocks) + Int64(block_idx)

    @cute.jit
    def _store_quantized_block(
        self,
        vals: cute.Tensor,
        block_amax: Float32,
        block_bad: Uint32,
        gs_val: Float32,
        fp4_row_ptr: Int64,
        scale_base_ptr: Int64,
        row: Int32,
        block_idx: Int32,
        active: cutlass.Boolean,
        lane4: Int32,
    ) -> None:
        packed64 = Uint64(0)
        scale_u32 = Uint32(0)
        if active:
            if block_bad == Uint32(0):
                p64 = Uint64(0)
                sb = Uint8(0)
                if cutlass.const_expr(self.fast_math):
                    p64, sb = _quantize_block_fp4_fast_safe(vals, block_amax, gs_val)
                else:
                    if gs_val > Float32(0.0) and _is_nonfinite_f32(gs_val) == Uint32(0):
                        p64, sb = quantize_block_fp4(vals, block_amax, gs_val)
                packed64 = p64
                scale_u32 = Uint32(sb)
            st_global_u64(fp4_row_ptr + Int64(block_idx) * Int64(8), packed64)

        # Pack 4 adjacent UE4M3 scale bytes (k4=0..3) via convergent NVVM warp shuffles.
        b1 = _shfl_xor_u32(scale_u32, Int32(1))
        pair = scale_u32 | (b1 << Uint32(8))
        pair_hi = _shfl_xor_u32(pair, Int32(2))
        packed4 = pair | (pair_hi << Uint32(16))

        if active and lane4 == Int32(0):
            sf_off = self._scale_word_off(row, block_idx)
            st_global_u32(scale_base_ptr + sf_off, packed4)

    @cute.jit
    def __call__(
        self,
        hidden_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        gs_in_ptr: cute.Pointer,
        gs_out_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        normed_out_ptr: cute.Pointer,
        fp4_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        gate_row_stride_elems: Int64,
        eps: Float32,
        weight_offset: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
        runtime_grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            hidden_ptr,
            gate_ptr,
            weight_ptr,
            gs_in_ptr,
            gs_out_ptr,
            live_rows_ptr,
            normed_out_ptr,
            fp4_out_ptr,
            scale_out_ptr,
            gate_row_stride_elems,
            eps,
            weight_offset,
            runtime_m,
            runtime_rows_padded,
        ).launch(
            grid=(runtime_grid_ctas, self.grid_y, 1),
            block=(self.threads, 1, 1),
            smem=self.smem_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        hidden_ptr: cute.Pointer,
        gate_ptr: cute.Pointer,
        weight_ptr: cute.Pointer,
        gs_in_ptr: cute.Pointer,
        gs_out_ptr: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        normed_out_ptr: cute.Pointer,
        fp4_out_ptr: cute.Pointer,
        scale_out_ptr: cute.Pointer,
        gate_row_stride_elems: Int64,
        eps: Float32,
        weight_offset: Float32,
        runtime_m: Int32,
        runtime_rows_padded: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        cta_row, pass_y, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        warp_id = tid // Int32(32)
        lane_id = tid % Int32(32)
        lane4 = tid % Int32(4)
        local_head = tid // Int32(self.threads_per_head)
        local_in_head = tid % Int32(self.threads_per_head)
        elem_in_head = local_in_head * Int32(16)

        if cutlass.const_expr(self.dynamic_global_scale):
            smem = (
                cutlass.memory.SmemAllocator()
                if hasattr(cutlass, "memory")
                else cutlass.utils.SmemAllocator()
            )
            s = smem.allocate(self._smem_cls())
            s_red_amax = s.red_amax.get_tensor(cute.make_layout((8,)))
            s_red_bad = s.red_bad.get_tensor(cute.make_layout((8,)))
            s_scalar = s.scalar.get_tensor(cute.make_layout((4,)))
            if cutlass.const_expr(self.use_smem_row):
                s_row = s.row_bf16x2.get_tensor(cute.make_layout((self.total_k // 2,)))

        hidden_base = hidden_ptr.toint()
        gate_base = gate_ptr.toint()
        weight_base = weight_ptr.toint()
        gs_in_base = gs_in_ptr.toint()
        gs_out_base = gs_out_ptr.toint()
        live_base = live_rows_ptr.toint()
        normed_base = normed_out_ptr.toint()
        fp4_base = fp4_out_ptr.toint()
        scale_base = scale_out_ptr.toint()

        live_limit = runtime_m
        if cutlass.const_expr(self.has_live_rows):
            live_raw = Int32(ld_global_u32(live_base))
            if live_raw < live_limit:
                live_limit = live_raw

        static_scalar_gs = Float32(1.0)
        if cutlass.const_expr(
            (not self.dynamic_global_scale) and (not self.per_row_global_scale)
        ):
            static_scalar_gs = ld_global_f32(gs_in_base)

        row_limit = runtime_rows_padded if self.is_swizzled else runtime_m
        row = cta_row
        while row < row_limit:
            if row < runtime_m:
                row_is_live = row < live_limit
                fp4_row_ptr = fp4_base + Int64(row) * Int64(self.total_k // 2)
                normed_row_ptr = normed_base + Int64(row) * Int64(self.total_k * 2)

                if row_is_live:
                    hidden_row_ptr = hidden_base + Int64(row) * Int64(self.total_k * 2)
                    gate_row_ptr = gate_base + Int64(
                        row
                    ) * gate_row_stride_elems * Int64(2)

                    gs_val = static_scalar_gs
                    if cutlass.const_expr(
                        (not self.dynamic_global_scale) and self.per_row_global_scale
                    ):
                        gs_val = ld_global_f32(gs_in_base + Int64(row) * Int64(4))

                    # Register-resident dynamic GS cache (num_passes == 1, K <= 4096).
                    if cutlass.const_expr(
                        self.dynamic_global_scale and (not self.use_smem_row)
                    ):
                        reg_bf16x2 = cute.make_rmem_tensor((8,), Uint32)
                        reg_block_amax = Float32(0.0)
                        reg_block_bad = Uint32(0)

                    thread_row_amax = Float32(0.0)
                    thread_row_bad = Uint32(0)

                    for p in cutlass.range_constexpr(
                        1 if self.split_k_grid else self.num_passes
                    ):
                        eff_p = Int32(pass_y) if self.split_k_grid else Int32(p)
                        head_idx = eff_p * Int32(self.heads_per_pass) + local_head
                        active = head_idx < Int32(self.num_heads)
                        elem_base = head_idx * Int32(self.head_dim) + elem_in_head
                        block_idx = elem_base // Int32(16)

                        h_vals = cute.make_rmem_tensor((16,), Float32)
                        g_vals = cute.make_rmem_tensor((16,), Float32)
                        w_vals = cute.make_rmem_tensor((16,), Float32)

                        if active:
                            h_addr = hidden_row_ptr + Int64(elem_base) * Int64(2)
                            g_addr = gate_row_ptr + Int64(elem_base) * Int64(2)
                            h0, h1, h2, h3 = ld_global_v4_u32(h_addr)
                            h4, h5, h6, h7 = ld_global_v4_u32(h_addr + Int64(16))
                            g0, g1, g2, g3 = ld_global_v4_u32(g_addr)
                            g4, g5, g6, g7 = ld_global_v4_u32(g_addr + Int64(16))

                            h_vals[0], h_vals[1] = _unpack_bf16x2_to_f32x2(h0)
                            h_vals[2], h_vals[3] = _unpack_bf16x2_to_f32x2(h1)
                            h_vals[4], h_vals[5] = _unpack_bf16x2_to_f32x2(h2)
                            h_vals[6], h_vals[7] = _unpack_bf16x2_to_f32x2(h3)
                            h_vals[8], h_vals[9] = _unpack_bf16x2_to_f32x2(h4)
                            h_vals[10], h_vals[11] = _unpack_bf16x2_to_f32x2(h5)
                            h_vals[12], h_vals[13] = _unpack_bf16x2_to_f32x2(h6)
                            h_vals[14], h_vals[15] = _unpack_bf16x2_to_f32x2(h7)

                            g_vals[0], g_vals[1] = _unpack_bf16x2_to_f32x2(g0)
                            g_vals[2], g_vals[3] = _unpack_bf16x2_to_f32x2(g1)
                            g_vals[4], g_vals[5] = _unpack_bf16x2_to_f32x2(g2)
                            g_vals[6], g_vals[7] = _unpack_bf16x2_to_f32x2(g3)
                            g_vals[8], g_vals[9] = _unpack_bf16x2_to_f32x2(g4)
                            g_vals[10], g_vals[11] = _unpack_bf16x2_to_f32x2(g5)
                            g_vals[12], g_vals[13] = _unpack_bf16x2_to_f32x2(g6)
                            g_vals[14], g_vals[15] = _unpack_bf16x2_to_f32x2(g7)

                            w_elem = elem_base if self.weight_per_head else elem_in_head
                            if cutlass.const_expr(self.weight_is_bf16):
                                w_addr = weight_base + Int64(w_elem) * Int64(2)
                                w0, w1, w2, w3 = ld_global_v4_u32(w_addr)
                                w4, w5, w6, w7 = ld_global_v4_u32(w_addr + Int64(16))
                                w_vals[0], w_vals[1] = _unpack_bf16x2_to_f32x2(w0)
                                w_vals[2], w_vals[3] = _unpack_bf16x2_to_f32x2(w1)
                                w_vals[4], w_vals[5] = _unpack_bf16x2_to_f32x2(w2)
                                w_vals[6], w_vals[7] = _unpack_bf16x2_to_f32x2(w3)
                                w_vals[8], w_vals[9] = _unpack_bf16x2_to_f32x2(w4)
                                w_vals[10], w_vals[11] = _unpack_bf16x2_to_f32x2(w5)
                                w_vals[12], w_vals[13] = _unpack_bf16x2_to_f32x2(w6)
                                w_vals[14], w_vals[15] = _unpack_bf16x2_to_f32x2(w7)
                            else:
                                w_addr = weight_base + Int64(w_elem) * Int64(4)
                                w_vals[0], w_vals[1], w_vals[2], w_vals[3] = (
                                    ld_global_v4_f32(w_addr)
                                )
                                w_vals[4], w_vals[5], w_vals[6], w_vals[7] = (
                                    ld_global_v4_f32(w_addr + Int64(16))
                                )
                                w_vals[8], w_vals[9], w_vals[10], w_vals[11] = (
                                    ld_global_v4_f32(w_addr + Int64(32))
                                )
                                w_vals[12], w_vals[13], w_vals[14], w_vals[15] = (
                                    ld_global_v4_f32(w_addr + Int64(48))
                                )

                            for i in cutlass.range_constexpr(16):
                                g_vals[i] = self._gate_act_f32(g_vals[i])
                                if cutlass.const_expr(self.has_weight_offset):
                                    w_vals[i] = w_vals[i] + weight_offset
                                if cutlass.const_expr(not self.norm_before_gate):
                                    h_vals[i] = h_vals[i] * g_vals[i]

                        q_vals = cute.make_rmem_tensor((16,), Float32)
                        block_amax = Float32(0.0)
                        block_bad = Uint32(0)

                        if active:
                            # Both activity and recovery are head-uniform, not
                            # warp-uniform. Name only this head in every reduction.
                            first_lane = lane_id - local_in_head
                            mask = Uint32((1 << self.threads_per_head) - 1) << Uint32(
                                first_lane
                            )
                            y_vals = cute.make_rmem_tensor((16,), Float32)
                            if cutlass.const_expr(self.fp64_norm):
                                self._normalize_head_f64(h_vals, y_vals, eps, mask)
                            else:
                                total = Float32(0.0)
                                for i in cutlass.range_constexpr(16):
                                    hv = h_vals[i]
                                    total = total + hv * hv
                                for step in cutlass.range_constexpr(5):
                                    if cutlass.const_expr(
                                        (1 << step) < self.threads_per_head
                                    ):
                                        total = total + cute.arch.shuffle_sync_bfly(
                                            total, offset=Int32(1 << step), mask=mask
                                        )
                                mean_sq_f32 = (
                                    total * Float32(1.0 / float(self.head_dim)) + eps
                                )
                                # Ordered comparisons leave NaNs on the rsqrt path.
                                if mean_sq_f32 < Float32(
                                    1.17549435e-38
                                ) or mean_sq_f32 > Float32(3.4028235e38):
                                    self._normalize_head_f64(h_vals, y_vals, eps, mask)
                                else:
                                    inv_rms = cute.math.rsqrt(
                                        mean_sq_f32, fastmath=False
                                    )
                                    for i in cutlass.range_constexpr(16):
                                        y_vals[i] = h_vals[i] * inv_rms

                            for i in cutlass.range_constexpr(16):
                                weighted = self._apply_weight_f32(y_vals[i], w_vals[i])
                                if cutlass.const_expr(self.norm_before_gate):
                                    y_vals[i] = weighted * g_vals[i]
                                else:
                                    y_vals[i] = weighted

                            b0 = _pack_f32x2_to_bf16x2_exact(y_vals[0], y_vals[1])
                            b1 = _pack_f32x2_to_bf16x2_exact(y_vals[2], y_vals[3])
                            b2 = _pack_f32x2_to_bf16x2_exact(y_vals[4], y_vals[5])
                            b3 = _pack_f32x2_to_bf16x2_exact(y_vals[6], y_vals[7])
                            b4 = _pack_f32x2_to_bf16x2_exact(y_vals[8], y_vals[9])
                            b5 = _pack_f32x2_to_bf16x2_exact(y_vals[10], y_vals[11])
                            b6 = _pack_f32x2_to_bf16x2_exact(y_vals[12], y_vals[13])
                            b7 = _pack_f32x2_to_bf16x2_exact(y_vals[14], y_vals[15])

                            if cutlass.const_expr(self.emit_normed):
                                out_addr = normed_row_ptr + Int64(elem_base) * Int64(2)
                                st_global_v4_u32(out_addr, b0, b1, b2, b3)
                                st_global_v4_u32(out_addr + Int64(16), b4, b5, b6, b7)

                            q_vals[0], q_vals[1] = _unpack_bf16x2_to_f32x2(b0)
                            q_vals[2], q_vals[3] = _unpack_bf16x2_to_f32x2(b1)
                            q_vals[4], q_vals[5] = _unpack_bf16x2_to_f32x2(b2)
                            q_vals[6], q_vals[7] = _unpack_bf16x2_to_f32x2(b3)
                            q_vals[8], q_vals[9] = _unpack_bf16x2_to_f32x2(b4)
                            q_vals[10], q_vals[11] = _unpack_bf16x2_to_f32x2(b5)
                            q_vals[12], q_vals[13] = _unpack_bf16x2_to_f32x2(b6)
                            q_vals[14], q_vals[15] = _unpack_bf16x2_to_f32x2(b7)

                            for i in cutlass.range_constexpr(16):
                                nf = _is_nonfinite_f32(q_vals[i])
                                block_bad = block_bad | nf
                                if nf == Uint32(0):
                                    block_amax = fmax_f32(
                                        block_amax, fabs_f32(q_vals[i])
                                    )

                            if cutlass.const_expr(self.dynamic_global_scale):
                                thread_row_bad = thread_row_bad | block_bad
                                thread_row_amax = fmax_f32(thread_row_amax, block_amax)
                                if cutlass.const_expr(self.use_smem_row):
                                    smem_off = block_idx * Int32(8)
                                    s_row[smem_off + Int32(0)] = b0
                                    s_row[smem_off + Int32(1)] = b1
                                    s_row[smem_off + Int32(2)] = b2
                                    s_row[smem_off + Int32(3)] = b3
                                    s_row[smem_off + Int32(4)] = b4
                                    s_row[smem_off + Int32(5)] = b5
                                    s_row[smem_off + Int32(6)] = b6
                                    s_row[smem_off + Int32(7)] = b7
                                else:
                                    reg_bf16x2[0] = b0
                                    reg_bf16x2[1] = b1
                                    reg_bf16x2[2] = b2
                                    reg_bf16x2[3] = b3
                                    reg_bf16x2[4] = b4
                                    reg_bf16x2[5] = b5
                                    reg_bf16x2[6] = b6
                                    reg_bf16x2[7] = b7
                                    reg_block_amax = block_amax
                                    reg_block_bad = block_bad

                        if cutlass.const_expr(not self.dynamic_global_scale):
                            self._store_quantized_block(
                                q_vals,
                                block_amax,
                                block_bad,
                                gs_val,
                                fp4_row_ptr,
                                scale_base,
                                row,
                                block_idx,
                                active,
                                lane4,
                            )

                    # Dynamic global_scale CTA reduction + Pass 2 quantization.
                    if cutlass.const_expr(self.dynamic_global_scale):
                        w_amax = thread_row_amax
                        w_bad = thread_row_bad
                        for sh in cutlass.range_constexpr(5):
                            off = Int32(16 >> sh)
                            w_amax = fmax_f32(w_amax, _shfl_xor_f32_conv(w_amax, off))
                            w_bad = w_bad | _shfl_xor_u32(w_bad, off)
                        if lane_id == Int32(0):
                            s_red_amax[warp_id] = w_amax
                            s_red_bad[warp_id] = w_bad
                        cute.arch.sync_threads()

                        if tid == Int32(0):
                            row_amax = s_red_amax[0]
                            row_bad = s_red_bad[0]
                            for w_i in cutlass.range_constexpr(1, 8):
                                row_amax = fmax_f32(row_amax, s_red_amax[w_i])
                                row_bad = row_bad | s_red_bad[w_i]
                            gs_row = Float32(1.0)
                            if row_bad == Uint32(0) and row_amax > Float32(0.0):
                                cand = div_rn_f32(Float32(_NVFP4_MAX_PRODUCT), row_amax)
                                if _is_nonfinite_f32(cand) == Uint32(
                                    0
                                ) and cand > Float32(0.0):
                                    gs_row = cand
                            s_scalar[0] = gs_row
                            st_global_f32(gs_out_base + Int64(row) * Int64(4), gs_row)
                        cute.arch.sync_threads()
                        gs_val = s_scalar[0]

                        if cutlass.const_expr(self.use_smem_row):
                            for p in cutlass.range_constexpr(self.num_passes):
                                head_idx = Int32(p * self.heads_per_pass) + local_head
                                active = head_idx < Int32(self.num_heads)
                                elem_base = (
                                    head_idx * Int32(self.head_dim) + elem_in_head
                                )
                                block_idx = elem_base // Int32(16)
                                q_vals = cute.make_rmem_tensor((16,), Float32)
                                block_amax = Float32(0.0)
                                block_bad = Uint32(0)
                                if active:
                                    smem_off = block_idx * Int32(8)
                                    q_vals[0], q_vals[1] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(0)]
                                    )
                                    q_vals[2], q_vals[3] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(1)]
                                    )
                                    q_vals[4], q_vals[5] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(2)]
                                    )
                                    q_vals[6], q_vals[7] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(3)]
                                    )
                                    q_vals[8], q_vals[9] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(4)]
                                    )
                                    q_vals[10], q_vals[11] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(5)]
                                    )
                                    q_vals[12], q_vals[13] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(6)]
                                    )
                                    q_vals[14], q_vals[15] = _unpack_bf16x2_to_f32x2(
                                        s_row[smem_off + Int32(7)]
                                    )
                                    for i in cutlass.range_constexpr(16):
                                        nf = _is_nonfinite_f32(q_vals[i])
                                        block_bad = block_bad | nf
                                        if nf == Uint32(0):
                                            block_amax = fmax_f32(
                                                block_amax, fabs_f32(q_vals[i])
                                            )
                                self._store_quantized_block(
                                    q_vals,
                                    block_amax,
                                    block_bad,
                                    gs_val,
                                    fp4_row_ptr,
                                    scale_base,
                                    row,
                                    block_idx,
                                    active,
                                    lane4,
                                )
                        else:
                            head_idx = local_head
                            active = head_idx < Int32(self.num_heads)
                            elem_base = head_idx * Int32(self.head_dim) + elem_in_head
                            block_idx = elem_base // Int32(16)
                            q_vals = cute.make_rmem_tensor((16,), Float32)
                            if active:
                                q_vals[0], q_vals[1] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[0]
                                )
                                q_vals[2], q_vals[3] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[1]
                                )
                                q_vals[4], q_vals[5] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[2]
                                )
                                q_vals[6], q_vals[7] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[3]
                                )
                                q_vals[8], q_vals[9] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[4]
                                )
                                q_vals[10], q_vals[11] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[5]
                                )
                                q_vals[12], q_vals[13] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[6]
                                )
                                q_vals[14], q_vals[15] = _unpack_bf16x2_to_f32x2(
                                    reg_bf16x2[7]
                                )
                            self._store_quantized_block(
                                q_vals,
                                reg_block_amax,
                                reg_block_bad,
                                gs_val,
                                fp4_row_ptr,
                                scale_base,
                                row,
                                block_idx,
                                active,
                                lane4,
                            )
                        # Barrier before next grid-stride row reuses SMEM.
                        cute.arch.sync_threads()
                else:
                    # Inactive row (row >= live_rows): emit deterministic zeros.
                    if cutlass.const_expr(self.dynamic_global_scale):
                        if tid == Int32(0):
                            st_global_f32(
                                gs_out_base + Int64(row) * Int64(4), Float32(1.0)
                            )
                    for p in cutlass.range_constexpr(
                        1 if self.split_k_grid else self.num_passes
                    ):
                        eff_p = Int32(pass_y) if self.split_k_grid else Int32(p)
                        head_idx = eff_p * Int32(self.heads_per_pass) + local_head
                        active = head_idx < Int32(self.num_heads)
                        if active:
                            elem_base = head_idx * Int32(self.head_dim) + elem_in_head
                            block_idx = elem_base // Int32(16)
                            if cutlass.const_expr(self.emit_normed):
                                out_addr = normed_row_ptr + Int64(elem_base) * Int64(2)
                                st_global_v4_u32(
                                    out_addr,
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                st_global_v4_u32(
                                    out_addr + Int64(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                            st_global_u64(
                                fp4_row_ptr + Int64(block_idx) * Int64(8), Uint64(0)
                            )
                            if lane4 == Int32(0):
                                sf_off = self._scale_word_off(row, block_idx)
                                st_global_u32(scale_base + sf_off, Uint32(0))
            else:
                # Padded scale rows [runtime_m, runtime_rows_padded) for swizzled_128x4.
                if cutlass.const_expr(self.is_swizzled):
                    tile_base = scale_base + self._swizzled_scale_row_off(row)
                    # Four block scales per word. Dynamic GS owns all passes
                    # in one CTA, while static GS assigns one pass per grid Y.
                    groups_per_cta = (
                        self.threads // 4 if self.split_k_grid else self.num_k_groups
                    )
                    g = pass_y * Int32(groups_per_cta) + tid
                    if tid < Int32(groups_per_cta) and g < Int32(self.num_k_groups):
                        st_global_u32(tile_base + Int64(g) * Int64(512), Uint32(0))

            row = row + grid_x

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Immutable Bundle, Thread-Safe Cache, and Validated Launch API
# ---------------------------------------------------------------------------


def _restore_fused_gated_rmsnorm_nvfp4_bundle(
    kernels: tuple[object, ...],
    metadata: dict[str, object],
) -> "_FusedGatedRmsNormNvfp4Bundle":
    bundle = _FusedGatedRmsNormNvfp4Bundle(
        _kernels=tuple(kernels),
        max_m=int(metadata["max_m"]),
        num_heads=int(metadata["num_heads"]),
        head_dim=int(metadata["head_dim"]),
        gate_activation=str(metadata["gate_activation"]),
        norm_before_gate=bool(metadata["norm_before_gate"]),
        weight_per_head=bool(metadata["weight_per_head"]),
        weight_dtype=str(metadata["weight_dtype"]),
        round_normalized=bool(metadata["round_normalized"]),
        bf16_weight=bool(metadata["bf16_weight"]),
        has_weight_offset=bool(metadata["has_weight_offset"]),
        scale_layout=str(metadata["scale_layout"]),
        emit_normed=bool(metadata["emit_normed"]),
        dynamic_global_scale=bool(metadata["dynamic_global_scale"]),
        per_row_global_scale=bool(metadata["per_row_global_scale"]),
        has_live_rows=bool(metadata["has_live_rows"]),
        fp64_norm=bool(metadata.get("fp64_norm", False)),
        fast_math=bool(metadata["fast_math"]),
        use_pdl=_require_pdl_bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )
    attach_programs(bundle, *bundle._kernels)
    return bundle


@dataclass(frozen=True)
class _FusedGatedRmsNormNvfp4Bundle:
    """Immutable compiled kernel handle with validated specialization metadata."""

    _kernels: tuple[object, ...]
    max_m: int
    num_heads: int
    head_dim: int
    gate_activation: str
    norm_before_gate: bool
    weight_per_head: bool
    weight_dtype: str
    round_normalized: bool
    bf16_weight: bool
    has_weight_offset: bool
    scale_layout: str
    emit_normed: bool
    dynamic_global_scale: bool
    per_row_global_scale: bool
    has_live_rows: bool
    fast_math: bool
    use_pdl: bool
    device_ordinal: int
    fp64_norm: bool = False

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels

    def __reduce_ex__(self, protocol):
        return (
            _restore_fused_gated_rmsnorm_nvfp4_bundle,
            (
                self._kernels,
                {
                    "max_m": self.max_m,
                    "num_heads": self.num_heads,
                    "head_dim": self.head_dim,
                    "gate_activation": self.gate_activation,
                    "norm_before_gate": self.norm_before_gate,
                    "weight_per_head": self.weight_per_head,
                    "weight_dtype": self.weight_dtype,
                    "round_normalized": self.round_normalized,
                    "bf16_weight": self.bf16_weight,
                    "has_weight_offset": self.has_weight_offset,
                    "scale_layout": self.scale_layout,
                    "emit_normed": self.emit_normed,
                    "dynamic_global_scale": self.dynamic_global_scale,
                    "per_row_global_scale": self.per_row_global_scale,
                    "has_live_rows": self.has_live_rows,
                    "fp64_norm": self.fp64_norm,
                    "fast_math": self.fast_math,
                    "use_pdl": self.use_pdl,
                    "device_ordinal": self.device_ordinal,
                },
            ),
        )


def _tensor_span_bytes(t: torch.Tensor) -> tuple[int, int]:
    """Conservative physical byte span [start, end) covering non-contiguous views."""
    if t.numel() == 0:
        ptr = int(t.data_ptr())
        return ptr, ptr
    start = int(t.data_ptr())
    max_elem_off = 0
    for dim_size, dim_stride in zip(t.shape, t.stride()):
        if dim_size > 1:
            if dim_stride < 0:
                raise ValueError("Negative tensor strides are not supported")
            max_elem_off += (int(dim_size) - 1) * int(dim_stride)
    end = start + (max_elem_off + 1) * int(t.element_size())
    return start, end


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < a[1] and b[0] < b[1] and a[0] < b[1] and b[0] < a[1]


def _check_view_bits(name: str, t: torch.Tensor) -> None:
    if t.is_neg() or t.is_conj():
        raise ValueError(f"{name} must not have neg or conj view bits")


def _ptr_gmem(t: torch.Tensor, ctype=Uint8, *, align: int = 16):
    return make_ptr(
        ctype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=align
    )


def _is_unresolved_deferred_kernel(kernel: object) -> bool:
    return (
        isinstance(kernel, DeferredCuTeKernel)
        and object.__getattribute__(kernel, "_resolved") is None
    )


def _forbid_cold_compile_during_capture(device_ordinal: int) -> None:
    if torch.cuda.is_available():
        with torch.cuda.device(device_ordinal):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "compile_fused_gated_rmsnorm_nvfp4 cannot cold-compile during "
                    "CUDA graph capture; precompile before capture"
                )


def clear_fused_gated_rmsnorm_nvfp4_cache() -> None:
    """Clear the process-local compiled kernel and executable caches."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
        _EXEC_CACHE.clear()


def compile_fused_gated_rmsnorm_nvfp4(
    *,
    max_m: int,
    num_heads: int,
    head_dim: int,
    gate_activation: str = "silu",
    norm_before_gate: bool = True,
    weight_per_head: bool = False,
    weight_dtype: str = "bfloat16",
    round_normalized: bool = False,
    bf16_weight: bool = False,
    has_weight_offset: bool = False,
    scale_layout: str = "swizzled_128x4",
    emit_normed: bool = False,
    dynamic_global_scale: bool = False,
    per_row_global_scale: bool = False,
    has_live_rows: bool = False,
    fp64_norm: bool = False,
    fast_math: bool = False,
    use_pdl: bool | None = None,
    device_ordinal: int | None = None,
) -> _FusedGatedRmsNormNvfp4Bundle:
    """Compile and cache a specialization, honoring B12X_SM120_CONSUMER_PDL by default."""
    if use_pdl is not None:
        _require_pdl_bool(use_pdl)
    if not _is_valid_int(max_m) or max_m < 1 or max_m > FUSED_GATED_RMSNORM_NVFP4_MAX_M:
        raise ValueError(
            f"Fused Gated RMSNorm NVFP4 requires 1 <= max_m <= "
            f"{FUSED_GATED_RMSNORM_NVFP4_MAX_M}, got {max_m!r}"
        )
    nh, hd, gact, wdt, slayout = _validate_params(
        num_heads=num_heads,
        head_dim=head_dim,
        gate_activation=gate_activation,
        weight_dtype=weight_dtype,
        scale_layout=scale_layout,
        round_normalized=round_normalized,
        bf16_weight=bf16_weight,
        dynamic_global_scale=dynamic_global_scale,
        per_row_global_scale=per_row_global_scale,
    )

    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_gated_rmsnorm_nvfp4 requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)

    if use_pdl is None:
        use_pdl = sm120_consumer_pdl_enabled(device_ordinal, default=True)
    kernel = FusedGatedRmsNormNvfp4Kernel(
        max_m=max_m,
        num_heads=nh,
        head_dim=hd,
        gate_activation=gact,
        norm_before_gate=norm_before_gate,
        weight_per_head=weight_per_head,
        weight_dtype=wdt,
        round_normalized=round_normalized,
        bf16_weight=bf16_weight,
        has_weight_offset=has_weight_offset,
        scale_layout=slayout,
        emit_normed=emit_normed,
        dynamic_global_scale=dynamic_global_scale,
        per_row_global_scale=per_row_global_scale,
        has_live_rows=has_live_rows,
        fp64_norm=fp64_norm,
        fast_math=fast_math,
        use_pdl=use_pdl,
    )

    exec_key = (
        nh,
        hd,
        gact,
        bool(norm_before_gate),
        bool(weight_per_head),
        wdt,
        bool(round_normalized),
        bool(bf16_weight),
        bool(has_weight_offset),
        slayout,
        bool(emit_normed),
        bool(dynamic_global_scale),
        bool(per_row_global_scale),
        bool(has_live_rows),
        bool(fp64_norm),
        bool(fast_math),
        kernel.use_pdl,
        device_ordinal,
    )
    cache_key = (int(max_m), *exec_key)

    def _record_and_retain(
        bundle: _FusedGatedRmsNormNvfp4Bundle,
    ) -> _FusedGatedRmsNormNvfp4Bundle:
        for key in program_keys(bundle):
            record_program(key)
        retain_program_carriers(bundle)
        return bundle

    with _CACHE_LOCK:
        cached = _KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return _record_and_retain(cached)

        c_kernel = _EXEC_CACHE.get(exec_key)
        if c_kernel is None:
            raise_if_kernel_resolution_frozen(
                "cute.compile", target=kernel, cache_key=exec_key
            )
            _check_blackwell_capability(device_ordinal)
            _forbid_cold_compile_during_capture(device_ordinal)

            gmem = cute.AddressSpace.gmem
            p_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=16)
            p_weight = (
                make_ptr(BFloat16, 16, gmem, assumed_align=16)
                if kernel.weight_is_bf16
                else make_ptr(Float32, 16, gmem, assumed_align=16)
            )
            p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
            p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
            p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)

            spec_key = (
                kernel.num_heads,
                kernel.head_dim,
                kernel.gate_activation,
                kernel.norm_before_gate,
                kernel.weight_per_head,
                kernel.weight_dtype,
                kernel.round_normalized,
                kernel.bf16_weight,
                kernel.has_weight_offset,
                kernel.scale_layout,
                kernel.emit_normed,
                kernel.dynamic_global_scale,
                kernel.per_row_global_scale,
                kernel.has_live_rows,
                kernel.fp64_norm,
                kernel.fast_math,
                kernel.use_pdl,
            )
            compile_spec = KernelCompileSpec.from_key(
                "quantization.fused_gated_rmsnorm_nvfp4",
                2,
                spec_key,
                labels=(
                    "num_heads",
                    "head_dim",
                    "gate_activation",
                    "norm_before_gate",
                    "weight_per_head",
                    "weight_dtype",
                    "round_normalized",
                    "bf16_weight",
                    "has_weight_offset",
                    "scale_layout",
                    "emit_normed",
                    "dynamic_global_scale",
                    "per_row_global_scale",
                    "has_live_rows",
                    "fp64_norm",
                    "fast_math",
                    "use_pdl",
                ),
            )

            dev_ctx = (
                torch.cuda.device(device_ordinal)
                if torch.cuda.is_available()
                else nullcontext()
            )
            with dev_ctx:
                c_kernel = b12x_compile(
                    kernel,
                    p_bf16,
                    p_bf16,
                    p_weight,
                    p_f32,
                    p_f32,
                    p_i32,
                    p_bf16,
                    p_u8,
                    p_u8,
                    Int64(kernel.total_k),
                    Float32(1e-6),
                    Float32(0.0),
                    Int32(1),
                    Int32(128 if kernel.is_swizzled else 1),
                    Int32(128 if kernel.is_swizzled else 1),
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0),
                    compile_spec=compile_spec,
                )
            if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
                _EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedGatedRmsNormNvfp4Bundle(
            _kernels=(c_kernel,),
            max_m=kernel.max_m,
            num_heads=kernel.num_heads,
            head_dim=kernel.head_dim,
            gate_activation=kernel.gate_activation,
            norm_before_gate=kernel.norm_before_gate,
            weight_per_head=kernel.weight_per_head,
            weight_dtype=kernel.weight_dtype,
            round_normalized=kernel.round_normalized,
            bf16_weight=kernel.bf16_weight,
            has_weight_offset=kernel.has_weight_offset,
            scale_layout=kernel.scale_layout,
            emit_normed=kernel.emit_normed,
            dynamic_global_scale=kernel.dynamic_global_scale,
            per_row_global_scale=kernel.per_row_global_scale,
            has_live_rows=kernel.has_live_rows,
            fp64_norm=kernel.fp64_norm,
            fast_math=kernel.fast_math,
            use_pdl=kernel.use_pdl,
            device_ordinal=device_ordinal,
        )
        attach_programs(bundle, c_kernel)
        if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
            _KERNEL_CACHE[cache_key] = bundle
        return _record_and_retain(bundle)


def _validate_and_extract_geometry(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[int, int, int, int, bool, str]:
    """Validate shapes/strides of hidden, gate, weight and return geometry."""
    if hidden.dtype != torch.bfloat16:
        raise ValueError(f"hidden must be bfloat16, got {hidden.dtype}")
    if gate.dtype != torch.bfloat16:
        raise ValueError(f"gate must be bfloat16, got {gate.dtype}")
    if not hidden.is_contiguous():
        raise ValueError("hidden must be contiguous")

    if weight.dtype == torch.bfloat16:
        w_dtype = "bfloat16"
    elif weight.dtype == torch.float32:
        w_dtype = "float32"
    else:
        raise ValueError(f"weight must be bfloat16 or float32, got {weight.dtype}")
    if not weight.is_contiguous():
        raise ValueError("weight must be contiguous")

    if hidden.ndim == 3:
        m, num_heads, head_dim = (int(s) for s in hidden.shape)
    elif hidden.ndim == 2:
        m, total_k = (int(s) for s in hidden.shape)
        if weight.ndim == 1:
            head_dim = int(weight.shape[0])
            if head_dim <= 0 or total_k % head_dim != 0:
                raise ValueError(
                    f"hidden width {total_k} is not divisible by weight dim {head_dim}"
                )
            num_heads = total_k // head_dim
        elif weight.ndim == 2:
            num_heads, head_dim = (int(s) for s in weight.shape)
            if num_heads * head_dim != total_k:
                raise ValueError(
                    f"hidden width {total_k} != weight shape {tuple(weight.shape)}"
                )
        else:
            raise ValueError(
                f"weight must be 1D [D] or 2D [H, D], got shape {tuple(weight.shape)}"
            )
    else:
        raise ValueError(
            f"hidden must be 3D [M, H, D] or 2D [M, H*D], got shape {tuple(hidden.shape)}"
        )

    total_k = num_heads * head_dim

    if weight.ndim == 1:
        if tuple(weight.shape) != (head_dim,):
            raise ValueError(
                f"1D weight must have shape ({head_dim},), got {tuple(weight.shape)}"
            )
        weight_per_head = False
    elif weight.ndim == 2:
        if tuple(weight.shape) != (num_heads, head_dim):
            raise ValueError(
                f"2D weight must have shape ({num_heads}, {head_dim}), "
                f"got {tuple(weight.shape)}"
            )
        weight_per_head = True
    else:
        raise ValueError(
            f"weight must be 1D [D] or 2D [H, D], got shape {tuple(weight.shape)}"
        )

    # Validate gate shape & row stride (contiguous or strided slice).
    if gate.ndim == 3:
        if tuple(gate.shape) != (m, num_heads, head_dim):
            raise ValueError(
                f"3D gate must have shape ({m}, {num_heads}, {head_dim}), "
                f"got {tuple(gate.shape)}"
            )
        if gate.stride(2) != 1 or (num_heads > 1 and gate.stride(1) != head_dim):
            raise ValueError(
                f"3D gate must be contiguous within each row (strides (*, {head_dim}, 1)), "
                f"got strides {tuple(gate.stride())}"
            )
        gate_row_stride = int(gate.stride(0))
    elif gate.ndim == 2:
        if tuple(gate.shape) != (m, total_k):
            raise ValueError(
                f"2D gate must have shape ({m}, {total_k}), got {tuple(gate.shape)}"
            )
        if gate.stride(1) != 1:
            raise ValueError(
                f"2D gate must have stride(1) == 1, got strides {tuple(gate.stride())}"
            )
        gate_row_stride = int(gate.stride(0))
    else:
        raise ValueError(
            f"gate must be 3D [M, H, D] or 2D [M, H*D], got shape {tuple(gate.shape)}"
        )

    if m > 1:
        if gate_row_stride < total_k:
            raise ValueError(
                f"gate row stride {gate_row_stride} must be >= {total_k} for M > 1"
            )
        if (gate_row_stride % 8) != 0:
            raise ValueError(
                f"gate row stride {gate_row_stride} must be divisible by 8 (16-byte aligned)"
            )
    else:
        # Row 1 is never addressed when M <= 1.
        gate_row_stride = total_k

    return m, num_heads, head_dim, gate_row_stride, weight_per_head, w_dtype


def launch_fused_gated_rmsnorm_nvfp4(
    hidden: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    fp4_out: torch.Tensor,
    scale_out: torch.Tensor,
    *,
    global_scale: torch.Tensor | None = None,
    global_scale_out: torch.Tensor | None = None,
    normed_out: torch.Tensor | None = None,
    live_rows: torch.Tensor | None = None,
    eps: float = 1e-6,
    gate_activation: str = "silu",
    norm_before_gate: bool = True,
    round_normalized: bool = False,
    bf16_weight: bool = False,
    weight_offset: float = 0.0,
    scale_layout: str = "swizzled_128x4",
    fp64_norm: bool = False,
    fast_math: bool = False,
    use_pdl: bool | None = None,
    max_m: int | None = None,
    compiled: _FusedGatedRmsNormNvfp4Bundle | None = None,
) -> None:
    """Launch for inference, inheriting the prepared bundle's PDL mode if omitted."""
    if use_pdl is not None:
        _require_pdl_bool(use_pdl)
    if max_m is not None:
        if not _is_valid_int(max_m):
            raise TypeError(f"max_m must be an int or None, got {type(max_m).__name__}")
        if max_m < 1 or max_m > FUSED_GATED_RMSNORM_NVFP4_MAX_M:
            raise ValueError(
                f"max_m={max_m} must be in [1, {FUSED_GATED_RMSNORM_NVFP4_MAX_M}]"
            )

    if compiled is not None and not isinstance(compiled, _FusedGatedRmsNormNvfp4Bundle):
        raise TypeError(
            f"compiled must be a bundle from compile_fused_gated_rmsnorm_nvfp4, "
            f"got {type(compiled).__name__}"
        )

    for name, tensor in (
        ("hidden", hidden),
        ("gate", gate),
        ("weight", weight),
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
    ):
        _check_view_bits(name, tensor)
    for name, opt_t in (
        ("global_scale", global_scale),
        ("global_scale_out", global_scale_out),
        ("normed_out", normed_out),
        ("live_rows", live_rows),
    ):
        if opt_t is not None:
            _check_view_bits(name, opt_t)

    m, num_heads, head_dim, gate_row_stride, weight_per_head, w_dtype = (
        _validate_and_extract_geometry(hidden, gate, weight)
    )
    total_k = num_heads * head_dim

    eps_f = _validate_float_param("eps", eps, require_nonnegative=True)
    w_off_f = _validate_float_param("weight_offset", weight_offset)
    has_w_off = w_off_f != 0.0

    if (global_scale is None) == (global_scale_out is None):
        raise ValueError(
            "Exactly one of global_scale (static) or global_scale_out (dynamic) "
            "must be provided"
        )
    dynamic_gs = global_scale_out is not None
    emit_normed = normed_out is not None
    has_live = live_rows is not None

    per_row_gs = False
    if global_scale is not None:
        if global_scale.dtype != torch.float32 or not global_scale.is_contiguous():
            raise ValueError("global_scale must be contiguous float32")
        if global_scale.ndim == 0:
            per_row_gs = False
        elif tuple(global_scale.shape) == (1,):
            # When M == 1, shape (1,) is compatible with both scalar and per-row bundles.
            if m == 1 and compiled is not None:
                per_row_gs = compiled.per_row_global_scale
            else:
                per_row_gs = False
        elif tuple(global_scale.shape) == (m,):
            per_row_gs = True
        else:
            raise ValueError(
                f"global_scale must have shape (), (1,), or ({m},), "
                f"got {tuple(global_scale.shape)}"
            )
        if global_scale.numel() > 0 and (global_scale.data_ptr() % 4) != 0:
            raise ValueError("global_scale data_ptr must be 4-byte aligned")

    nh, hd, gact, wdt, slayout = _validate_params(
        num_heads=num_heads,
        head_dim=head_dim,
        gate_activation=gate_activation,
        weight_dtype=w_dtype,
        scale_layout=scale_layout,
        round_normalized=round_normalized,
        bf16_weight=bf16_weight,
        dynamic_global_scale=dynamic_gs,
        per_row_global_scale=per_row_gs,
    )

    device = hidden.device
    all_tensors: list[tuple[str, torch.Tensor]] = [
        ("gate", gate),
        ("weight", weight),
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
    ]
    if global_scale is not None:
        all_tensors.append(("global_scale", global_scale))
    if global_scale_out is not None:
        all_tensors.append(("global_scale_out", global_scale_out))
    if normed_out is not None:
        all_tensors.append(("normed_out", normed_out))
    if live_rows is not None:
        all_tensors.append(("live_rows", live_rows))

    for name, tensor in all_tensors:
        if tensor.device != device:
            raise ValueError(
                f"All tensors must be on device {device}, got {name} on {tensor.device}"
            )

    if fp4_out.dtype != torch.uint8 or not fp4_out.is_contiguous():
        raise ValueError("fp4_out must be contiguous uint8")
    if tuple(fp4_out.shape) != (m, total_k // 2):
        raise ValueError(
            f"fp4_out must have shape ({m}, {total_k // 2}), got {tuple(fp4_out.shape)}"
        )

    if scale_out.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError(
            f"scale_out must be uint8 or float8_e4m3fn, got {scale_out.dtype}"
        )
    if not scale_out.is_contiguous():
        raise ValueError("scale_out must be contiguous")
    expected_sf_shape = fused_gated_rmsnorm_nvfp4_scale_shape(
        m, nh, hd, scale_layout=slayout
    )
    expected_sf_numel = expected_sf_shape[0] * expected_sf_shape[1]
    if scale_out.ndim == 2:
        if tuple(scale_out.shape) != expected_sf_shape:
            raise ValueError(
                f"scale_out must have shape {expected_sf_shape}, "
                f"got {tuple(scale_out.shape)}"
            )
    elif scale_out.ndim == 1:
        if scale_out.numel() != expected_sf_numel:
            raise ValueError(
                f"1D scale_out must have numel {expected_sf_numel}, "
                f"got {scale_out.numel()}"
            )
    else:
        raise ValueError(
            f"scale_out must be 1D or 2D, got shape {tuple(scale_out.shape)}"
        )

    if global_scale_out is not None:
        if (
            global_scale_out.dtype != torch.float32
            or not global_scale_out.is_contiguous()
            or tuple(global_scale_out.shape) != (m,)
        ):
            raise ValueError(
                f"global_scale_out must be contiguous float32 with shape ({m},), "
                f"got {global_scale_out.dtype} {tuple(global_scale_out.shape)}"
            )
        if global_scale_out.numel() > 0 and (global_scale_out.data_ptr() % 4) != 0:
            raise ValueError("global_scale_out data_ptr must be 4-byte aligned")

    if live_rows is not None:
        if live_rows.dtype != torch.int32 or not live_rows.is_contiguous():
            raise ValueError("live_rows must be contiguous int32")
        if live_rows.ndim != 0 and tuple(live_rows.shape) != (1,):
            raise ValueError(
                f"live_rows must have shape () or (1,), got {tuple(live_rows.shape)}"
            )
        if (live_rows.data_ptr() % 4) != 0:
            raise ValueError("live_rows data_ptr must be 4-byte aligned")

    if normed_out is not None:
        if normed_out.dtype != torch.bfloat16 or not normed_out.is_contiguous():
            raise ValueError("normed_out must be contiguous bfloat16")
        if tuple(normed_out.shape) not in ((m, nh, hd), (m, total_k)):
            raise ValueError(
                f"normed_out must have shape ({m}, {nh}, {hd}) or ({m}, {total_k}), "
                f"got {tuple(normed_out.shape)}"
            )

    # 16-byte alignment checks for vectorized 128-bit loads/stores.
    for name, tensor in (
        ("hidden", hidden),
        ("gate", gate),
        ("weight", weight),
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
    ):
        if tensor.numel() > 0 and (tensor.data_ptr() % 16) != 0:
            raise ValueError(f"{name} data_ptr must be 16-byte aligned")
    if normed_out is not None and normed_out.numel() > 0:
        if (normed_out.data_ptr() % 16) != 0:
            raise ValueError("normed_out data_ptr must be 16-byte aligned")

    # Destructive buffer aliasing checks (bounding span reserves strided gate gaps).
    # Exact in-place normed_out sharing identical storage with hidden is allowed
    # because each thread reads its 16 hidden elements before writing normed_out.
    hidden_span = _tensor_span_bytes(hidden)
    inputs_ro: list[tuple[str, torch.Tensor]] = [
        ("hidden", hidden),
        ("gate", gate),
        ("weight", weight),
    ]
    if global_scale is not None:
        inputs_ro.append(("global_scale", global_scale))
    if live_rows is not None:
        inputs_ro.append(("live_rows", live_rows))

    outputs: list[tuple[str, torch.Tensor]] = [
        ("fp4_out", fp4_out),
        ("scale_out", scale_out),
    ]
    if normed_out is not None:
        outputs.append(("normed_out", normed_out))
    if global_scale_out is not None:
        outputs.append(("global_scale_out", global_scale_out))

    for idx_a, (name_a, t_a) in enumerate(outputs):
        rng_a = _tensor_span_bytes(t_a)
        for name_b, t_b in outputs[idx_a + 1 :]:
            if _ranges_overlap(rng_a, _tensor_span_bytes(t_b)):
                raise ValueError(f"Output buffers {name_a} and {name_b} must not alias")
        for name_in, t_in in inputs_ro:
            if name_a == "normed_out" and name_in == "hidden":
                if rng_a == hidden_span:
                    continue
            if _ranges_overlap(rng_a, _tensor_span_bytes(t_in)):
                raise ValueError(
                    f"Output buffer {name_a} must not alias input buffer {name_in}"
                )

    if compiled is not None:
        if use_pdl is None:
            use_pdl = compiled.use_pdl
        if max_m is not None and max_m != compiled.max_m:
            raise ValueError(
                f"max_m={max_m} does not match compiled.max_m={compiled.max_m}"
            )
        if compiled.num_heads != nh or compiled.head_dim != hd:
            raise ValueError(
                f"compiled geometry ({compiled.num_heads}, {compiled.head_dim}) != ({nh}, {hd})"
            )
        if m > compiled.max_m:
            raise ValueError(f"runtime m={m} exceeds compiled max_m={compiled.max_m}")
        if (
            compiled.gate_activation != gact
            or compiled.norm_before_gate != bool(norm_before_gate)
            or compiled.weight_per_head != weight_per_head
            or compiled.weight_dtype != wdt
            or compiled.round_normalized != bool(round_normalized)
            or compiled.bf16_weight != bool(bf16_weight)
            or compiled.has_weight_offset != has_w_off
            or compiled.scale_layout != slayout
            or compiled.emit_normed != emit_normed
            or compiled.dynamic_global_scale != dynamic_gs
            or compiled.per_row_global_scale != per_row_gs
            or compiled.has_live_rows != has_live
            or compiled.fp64_norm != bool(fp64_norm)
            or compiled.fast_math != bool(fast_math)
            or compiled.use_pdl != use_pdl
        ):
            raise ValueError("compiled bundle mode flags do not match launch arguments")
        if device.type == "cuda" and (
            device.index is not None and compiled.device_ordinal != int(device.index)
        ):
            raise ValueError(
                f"compiled bundle device_ordinal={compiled.device_ordinal} != {device.index}"
            )

    if max_m is not None and max_m < m:
        raise ValueError(f"max_m={max_m} must be >= runtime m={m}")

    if m == 0:
        return

    if device.type != "cuda":
        raise ValueError(
            f"launch_fused_gated_rmsnorm_nvfp4 requires CUDA tensors, got {device}"
        )

    dev_ord = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    _check_blackwell_capability(dev_ord)

    if compiled is None:
        plan_m = m if max_m is None else int(max_m)
        compiled = compile_fused_gated_rmsnorm_nvfp4(
            max_m=plan_m,
            num_heads=nh,
            head_dim=hd,
            gate_activation=gact,
            norm_before_gate=norm_before_gate,
            weight_per_head=weight_per_head,
            weight_dtype=wdt,
            round_normalized=round_normalized,
            bf16_weight=bf16_weight,
            has_weight_offset=has_w_off,
            scale_layout=slayout,
            emit_normed=emit_normed,
            dynamic_global_scale=dynamic_gs,
            per_row_global_scale=per_row_gs,
            has_live_rows=has_live,
            fp64_norm=fp64_norm,
            fast_math=fast_math,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

    c_kernel = compiled._kernels[0]
    if _is_unresolved_deferred_kernel(c_kernel):
        with torch.cuda.device(dev_ord):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "launch_fused_gated_rmsnorm_nvfp4 cannot lazily resolve a "
                    "DeferredCuTeKernel during CUDA graph capture; materialize first"
                )

    # Dummy pointers for disabled optional arguments (never dereferenced).
    gs_in_src = global_scale if global_scale is not None else global_scale_out
    assert gs_in_src is not None
    gs_in_ptr = _ptr_gmem(gs_in_src, Float32, align=4)
    gs_out_ptr = (
        _ptr_gmem(global_scale_out, Float32, align=4)
        if global_scale_out is not None
        else gs_in_ptr
    )
    live_ptr = (
        _ptr_gmem(live_rows, Int32, align=4)
        if live_rows is not None
        else _ptr_gmem(gs_in_src, Int32, align=4)
    )
    normed_ptr = (
        _ptr_gmem(normed_out, BFloat16)
        if normed_out is not None
        else _ptr_gmem(hidden, BFloat16)
    )
    weight_ptr = (
        _ptr_gmem(weight, BFloat16) if wdt == "bfloat16" else _ptr_gmem(weight, Float32)
    )

    runtime_rows_padded = align_up(m, 128) if slayout == "swizzled_128x4" else m
    runtime_grid_ctas = min(
        runtime_rows_padded, FUSED_GATED_RMSNORM_NVFP4_MAX_GRID_CTAS
    )

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(hidden, BFloat16),
                _ptr_gmem(gate, BFloat16),
                weight_ptr,
                gs_in_ptr,
                gs_out_ptr,
                live_ptr,
                normed_ptr,
                _ptr_gmem(fp4_out, Uint8),
                _ptr_gmem(scale_out, Uint8),
                Int64(gate_row_stride),
                Float32(eps_f),
                Float32(w_off_f),
                Int32(m),
                Int32(runtime_rows_padded),
                Int32(runtime_grid_ctas),
                current_cuda_stream(),
            ),
        )


__all__ = [
    "FUSED_GATED_RMSNORM_NVFP4_GATE_ACTIVATIONS",
    "FUSED_GATED_RMSNORM_NVFP4_HEAD_DIMS",
    "FUSED_GATED_RMSNORM_NVFP4_MAX_GRID_CTAS",
    "FUSED_GATED_RMSNORM_NVFP4_MAX_K_DYNAMIC",
    "FUSED_GATED_RMSNORM_NVFP4_MAX_K_STATIC",
    "FUSED_GATED_RMSNORM_NVFP4_MAX_M",
    "FUSED_GATED_RMSNORM_NVFP4_MIN_K",
    "FUSED_GATED_RMSNORM_NVFP4_SCALE_LAYOUTS",
    "FUSED_GATED_RMSNORM_NVFP4_WEIGHT_DTYPES",
    "FusedGatedRmsNormNvfp4Kernel",
    "clear_fused_gated_rmsnorm_nvfp4_cache",
    "compile_fused_gated_rmsnorm_nvfp4",
    "fused_gated_rmsnorm_nvfp4_scale_shape",
    "fused_gated_rmsnorm_nvfp4_supported",
    "is_supported",
    "launch_fused_gated_rmsnorm_nvfp4",
]
