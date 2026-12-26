"""Single-launch SM120 CuTe-DSL Fused QK(V)-RMSNorm + RoPE + FP8/BF16 Paged KV Write.

This experimental, inference-only module targets SM12x and is not registered
in ``b12x._OPS``. Opt in by calling ``launch_fused_rope_fp8_kv_write`` directly.
Clear its caches with ``clear_fused_rope_fp8_kv_write_cache()`` or evict
unretained programs across b12x with ``program_cache.evict_unretained(keep=())``.

``fp64_norm: bool = False`` selects FP32 RMSNorm by default. Set it to True
at both compile and launch for FP64 accumulation and normalization. In either
mode a zero mean square with zero epsilon gives a zero inverse RMS.

Fuses the full attention preparation boundary for FP8 and BF16 paged KV-cache
models (Qwen3.8/Qwen4, Gemma-4, Llama-4, MiMo-V2, Step-5, Nemotron-H) into a
single GPU launch with 0 bytes static shared memory and 0 compute CTA barriers:

1. Optional per-head Q-RMSNorm and K-RMSNorm with BF16 or FP32 weights of
   shape ``[Dk]`` and an optional additive ``weight_offset`` such as ``+1.0``
   for Gemma-4.
2. Optional parameterless V-RMSNorm (``v_norm=True`` for Gemma-4).
3. Exact FP32 Rotary Positional Embedding (RoPE) on Q and K:
   - ``rope_style="neox"``: half-split ``(x[i], x[i + R/2])`` for
     ``R in {0, 32, 64, 128, 256}`` with ``R <= Dk`` (full, partial, or NoPE).
   - ``rope_style="interleaved"``: GPT-J interleaved ``(x[2i], x[2i + 1])`` for
     any even ``0 <= R <= Dk``.
   Reads ``cos_sin_cache [max_pos, R]`` FP32 (FlashInfer half-split
   ``[cos(R/2) | sin(R/2)]`` layout) indexed by signed ``int32`` or
   ``int64`` ``positions [T]``; negative or ``>= max_pos`` positions safely skip
   rotation without out-of-bounds reads into ``cos_sin_cache``.
4. Exact non-saturating BF16 intermediate rounding (``cvt.rn.bf16x2.f32``,
   preserving ``+/-Inf`` and ``NaN``; true bit-preserving passthrough when both
   norm and RoPE are disabled on a head) applied before any FP8 quantization:
   - Optional BF16 ``q_out`` (supports exact in-place ``q_out is q``) and/or
     static-FP8 ``q_fp8_out`` (multiplying by ``1.0f / q_scale[0]`` to match
     ``b12x.attention._shared.static_fp8_quant`` bit-for-bit).
   - Optional BF16 ``k_out`` / ``v_out`` (supports exact in-place).
   - Direct scatter into paged ``k_cache`` / ``v_cache``
     (``[num_pages, page_size, Hkv, Dk/Dv]``, contiguous or non-overlapping
     rank-4 strided views) in either ``"float8_e4m3fn"`` (direct FP32 division
     ``x / scale[0]`` matching ``b12x.attention.paged_decode._kv_write``
     bit-for-bit) or ``"bfloat16"``.
5. Signed ``int32`` or ``int64`` ``slot_mapping [T]``: negative (``< 0``) or
   out-of-capacity (``>= num_pages * page_size``) slots safely skip cache
   writes (CUDA-graph padded rows). Caller precondition: live valid slots in
   one launch must be distinct.
6. Direct strided ``q`` / ``k`` / ``v`` slices (e.g. from fused QKV projection
   output) with independent per-tensor alignment checks and exact overlap
   validation for supported pitched layouts.
7. SM120 Programmatic Dependent Launch (PDL) wait at entry before any global
   access (``cute.arch.griddepcontrol_wait()``) and dependent launch trigger
   after ``sync_threads()`` at exit (``cute.arch.griddepcontrol_launch_dependents()``).

Memory hierarchy (256 threads / 8 warps per CTA, 1 warp = 32 lanes = 1 head):
- Supports all 9 ``(Dk, Dv)`` combinations in ``{64, 128, 256} x {64, 128, 256}``.
- Each normalized head uses 5 convergent FP32 or FP64 butterfly reduction stages.
- NeoX RoPE uses one convergent exchange stage (2/4/8 scalar shuffles per lane).
  Interleaved RoPE needs no exchange.
- Loads and stores are coalesced (4B/8B/16B BF16, 2B/4B/8B FP8 per lane).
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
from b12x._lib.gating import default_is_supported, is_b12x
from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.memory import (
    ld_global_f32,
    ld_global_u32,
    ld_global_u64,
    ld_global_v2_u32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_u32,
    st_global_u64,
    st_global_v2_u32,
    st_global_v4_u32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

FUSED_ROPE_FP8_KV_HEAD_DIMS = (64, 128, 256)
FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS = (0, 32, 64, 128, 256)
FUSED_ROPE_FP8_KV_ROPE_STYLES = ("neox", "interleaved")
FUSED_ROPE_FP8_KV_DTYPES = ("float8_e4m3fn", "bfloat16")
FUSED_ROPE_FP8_KV_WEIGHT_DTYPES = ("bfloat16", "float32")
FUSED_ROPE_FP8_KV_THREADS = 256
FUSED_ROPE_FP8_KV_WARPS = 8
FUSED_ROPE_FP8_KV_MAX_GRID_CTAS = 4096
FUSED_ROPE_FP8_KV_MAX_TOKENS = (1 << 30) - 1

_CACHE_LOCK = threading.RLock()
_EXEC_CACHE: dict[tuple[Any, ...], object] = {}
_KERNEL_CACHE: dict[tuple[Any, ...], "_FusedRopeFp8KvWriteBundle"] = {}
register_program_cache(_KERNEL_CACHE, lock=_CACHE_LOCK)
register_program_cache(_EXEC_CACHE, lock=_CACHE_LOCK)


# ---------------------------------------------------------------------------
# Pure PTX Helpers (all has_side_effects=False) and Convergent Shuffles
# ---------------------------------------------------------------------------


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
def _f32_mul_rn_ptx(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE-754 FP32 round-to-nearest multiply (prevents FMA contraction)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_add_rn_ptx(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE-754 FP32 round-to-nearest add (prevents FMA contraction)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_sub_rn_ptx(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE-754 FP32 round-to-nearest subtract (prevents FMA contraction)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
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
def _u32_sext_i64_ptx(val: Uint32, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "cvt.s64.s32 $0, $1;",
            "=l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u64_as_i64_ptx(val: Uint64, *, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Uint64(val).ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, $1;",
            "=l,l",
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
    """Exact FP64 ``1.0 / sqrt(sum_sq / dim + eps)`` (0.0 when sum_sq == 0 and eps == 0)."""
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
    return Uint32(
        cute.arch.shuffle_sync_bfly(
            Uint32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31
        )
    )


@cute.jit
def _shfl_xor_f32(val: Float32, offset: Int32) -> Float32:
    return Float32(
        cute.arch.shuffle_sync_bfly(
            Float32(val), offset, mask=0xFFFFFFFF, mask_and_clamp=31
        )
    )


@cute.jit
def _shfl_xor_f64(val: Float64, offset: Int32) -> Float64:
    lo = _shfl_xor_u32(_f64_lo_u32_ptx(val), offset)
    hi = _shfl_xor_u32(_f64_hi_u32_ptx(val), offset)
    return _u32x2_to_f64_ptx(lo, hi)


# ---------------------------------------------------------------------------
# Host Validation Helpers
# ---------------------------------------------------------------------------


def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_bool_param(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise TypeError(
            f"Fused RoPE FP8 KV Write {name} must be a bool, got {type(val).__name__}"
        )
    return val


def _validate_float_param(
    name: str, val: object, *, require_nonnegative: bool = False
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(
            f"Fused RoPE FP8 KV Write {name} must be a real number, got {type(val).__name__}"
        )
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(
            f"Fused RoPE FP8 KV Write {name} overflows float, got {val!r}"
        ) from exc
    if not math.isfinite(fval):
        raise ValueError(f"Fused RoPE FP8 KV Write {name} must be finite, got {val!r}")
    if require_nonnegative and fval < 0.0:
        raise ValueError(f"Fused RoPE FP8 KV Write {name} must be >= 0, got {val!r}")
    try:
        narrowed = struct.unpack("f", struct.pack("f", fval))[0]
    except OverflowError as exc:
        raise ValueError(
            f"Fused RoPE FP8 KV Write {name} overflows float32, got {val!r}"
        ) from exc
    if not math.isfinite(narrowed):
        raise ValueError(
            f"Fused RoPE FP8 KV Write {name} is non-finite in float32, got {val!r}"
        )
    return float(narrowed)


_CAPABILITY_OK_DEVICES: set[int] = set()


def is_supported(device: torch.device | str | int | None = None) -> bool:
    """Return True when ``device`` supports SM12x b12x execution and CuTe-DSL >= 4.6.0."""
    if isinstance(device, bool):
        raise TypeError("device must not be a bool")
    dev = torch.device("cuda", device) if isinstance(device, int) else device
    return bool(default_is_supported(dev))


def _check_blackwell_capability(device_ordinal: int) -> None:
    with _CACHE_LOCK:
        if device_ordinal in _CAPABILITY_OK_DEVICES:
            return
    if torch.cuda.is_available():
        if not is_b12x(torch.device("cuda", device_ordinal)):
            major, minor = torch.cuda.get_device_capability(device_ordinal)
            raise RuntimeError(
                f"FusedRopeFp8KvWriteKernel requires Blackwell SM12x (b12x), "
                f"got sm_{major}{minor} on cuda:{device_ordinal}"
            )
        with _CACHE_LOCK:
            _CAPABILITY_OK_DEVICES.add(device_ordinal)


def _compute_runtime_grid_ctas(
    num_tokens: int, num_q_heads: int, num_kv_heads: int
) -> int:
    """Compute dynamic runtime CTA count capped by FUSED_ROPE_FP8_KV_MAX_GRID_CTAS."""
    runtime_tasks = int(num_tokens) * (int(num_q_heads) + 2 * int(num_kv_heads))
    if runtime_tasks <= 0:
        return 0
    return min(
        (runtime_tasks + FUSED_ROPE_FP8_KV_WARPS - 1) // FUSED_ROPE_FP8_KV_WARPS,
        FUSED_ROPE_FP8_KV_MAX_GRID_CTAS,
    )


def _bf16_align_for_dim(head_dim: int) -> int:
    """Per-lane BF16 vector access alignment in bytes (4 for D=64, 8 for D=128, 16 for D=256)."""
    return (head_dim // 32) * 2


def _fp8_align_for_dim(head_dim: int) -> int:
    """Per-lane FP8 vector access alignment in bytes (2 for D=64, 4 for D=128, 8 for D=256)."""
    return head_dim // 32


def _validate_params(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_k: int,
    head_dim_v: int,
    page_size: int,
    rotary_dim: int,
    rope_style: str,
    kv_dtype: str,
    q_norm_weight_dtype: str,
    k_norm_weight_dtype: str,
) -> tuple[int, int, int, int, int, int, str, str, str, str]:
    if not _is_valid_int(num_q_heads) or num_q_heads < 1:
        raise ValueError(f"num_q_heads must be a positive int, got {num_q_heads!r}")
    if not _is_valid_int(num_kv_heads) or num_kv_heads < 1:
        raise ValueError(f"num_kv_heads must be a positive int, got {num_kv_heads!r}")
    if int(num_q_heads) + 2 * int(num_kv_heads) > (1 << 31) - 1:
        raise ValueError(
            "Per-token task count (num_q_heads + 2 * num_kv_heads) exceeds "
            f"signed 32-bit range: {int(num_q_heads) + 2 * int(num_kv_heads)}"
        )
    if not _is_valid_int(head_dim_k) or head_dim_k not in FUSED_ROPE_FP8_KV_HEAD_DIMS:
        raise ValueError(
            f"head_dim_k must be one of {FUSED_ROPE_FP8_KV_HEAD_DIMS}, got {head_dim_k!r}"
        )
    if not _is_valid_int(head_dim_v) or head_dim_v not in FUSED_ROPE_FP8_KV_HEAD_DIMS:
        raise ValueError(
            f"head_dim_v must be one of {FUSED_ROPE_FP8_KV_HEAD_DIMS}, got {head_dim_v!r}"
        )
    if not _is_valid_int(page_size) or page_size < 1:
        raise ValueError(f"page_size must be a positive int, got {page_size!r}")
    if (
        not isinstance(rope_style, str)
        or rope_style not in FUSED_ROPE_FP8_KV_ROPE_STYLES
    ):
        raise ValueError(
            f"rope_style must be one of {FUSED_ROPE_FP8_KV_ROPE_STYLES}, got {rope_style!r}"
        )
    if not _is_valid_int(rotary_dim) or rotary_dim < 0 or rotary_dim > head_dim_k:
        raise ValueError(
            f"rotary_dim must be an int in [0, {head_dim_k}], got {rotary_dim!r}"
        )
    if rope_style == "neox":
        if rotary_dim not in FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS:
            raise ValueError(
                f"neox rope_style requires rotary_dim in {FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS}, "
                f"got {rotary_dim!r}"
            )
    else:
        if (rotary_dim % 2) != 0:
            raise ValueError(
                f"interleaved rope_style requires even rotary_dim, got {rotary_dim!r}"
            )
    if not isinstance(kv_dtype, str) or kv_dtype not in FUSED_ROPE_FP8_KV_DTYPES:
        raise ValueError(
            f"kv_dtype must be one of {FUSED_ROPE_FP8_KV_DTYPES}, got {kv_dtype!r}"
        )
    for wname, wdt in (
        ("q_norm_weight_dtype", q_norm_weight_dtype),
        ("k_norm_weight_dtype", k_norm_weight_dtype),
    ):
        if not isinstance(wdt, str) or wdt not in FUSED_ROPE_FP8_KV_WEIGHT_DTYPES:
            raise ValueError(
                f"{wname} must be one of {FUSED_ROPE_FP8_KV_WEIGHT_DTYPES}, got {wdt!r}"
            )
    return (
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim_k),
        int(head_dim_v),
        int(page_size),
        int(rotary_dim),
        rope_style,
        kv_dtype,
        q_norm_weight_dtype,
        k_norm_weight_dtype,
    )


def fused_rope_fp8_kv_write_supported(
    *,
    num_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_k: int,
    head_dim_v: int | None = None,
    page_size: int = 16,
    rotary_dim: int | None = None,
    rope_style: str = "neox",
    kv_dtype: str = "float8_e4m3fn",
    q_norm_weight_dtype: str = "bfloat16",
    k_norm_weight_dtype: str = "bfloat16",
) -> bool:
    """Return True iff the fused QK(V)-RMSNorm + RoPE + FP8/BF16 KV write config is supported."""
    if (
        not _is_valid_int(num_tokens)
        or num_tokens < 0
        or num_tokens > FUSED_ROPE_FP8_KV_MAX_TOKENS
    ):
        return False
    dv = head_dim_k if head_dim_v is None else head_dim_v
    rd = head_dim_k if rotary_dim is None else rotary_dim
    try:
        _validate_params(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim_k,
            head_dim_v=dv,
            page_size=page_size,
            rotary_dim=rd,
            rope_style=rope_style,
            kv_dtype=kv_dtype,
            q_norm_weight_dtype=q_norm_weight_dtype,
            k_norm_weight_dtype=k_norm_weight_dtype,
        )
    except (TypeError, ValueError):
        return False
    return True


# ---------------------------------------------------------------------------
# CuTe-DSL Kernel
# ---------------------------------------------------------------------------


class FusedRopeFp8KvWriteKernel:
    """Single-launch SM120 CuTe-DSL Fused QK(V)-RMSNorm + RoPE + FP8/BF16 KV Write kernel."""

    def __init__(
        self,
        *,
        max_tokens: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim_k: int,
        head_dim_v: int,
        page_size: int,
        rotary_dim: int,
        rope_style: str = "neox",
        kv_dtype: str = "float8_e4m3fn",
        has_q_norm: bool = True,
        has_k_norm: bool = True,
        has_v_norm: bool = False,
        q_norm_weight_dtype: str = "bfloat16",
        k_norm_weight_dtype: str = "bfloat16",
        emit_q_bf16: bool = True,
        emit_q_fp8: bool = False,
        emit_k_bf16: bool = False,
        emit_v_bf16: bool = False,
        positions_i64: bool = True,
        slot_mapping_i64: bool = True,
        fp64_norm: bool = False,
        use_pdl: bool = True,
    ):
        if (
            not _is_valid_int(max_tokens)
            or max_tokens < 1
            or max_tokens > FUSED_ROPE_FP8_KV_MAX_TOKENS
        ):
            raise ValueError(
                f"max_tokens must be in [1, {FUSED_ROPE_FP8_KV_MAX_TOKENS}], got {max_tokens!r}"
            )
        (
            hq,
            hkv,
            dk,
            dv,
            ps,
            rd,
            rstyle,
            kvdt,
            qwdt,
            kwdt,
        ) = _validate_params(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim_k=head_dim_k,
            head_dim_v=head_dim_v,
            page_size=page_size,
            rotary_dim=rotary_dim,
            rope_style=rope_style,
            kv_dtype=kv_dtype,
            q_norm_weight_dtype=q_norm_weight_dtype,
            k_norm_weight_dtype=k_norm_weight_dtype,
        )
        self.has_q_norm = _validate_bool_param("has_q_norm", has_q_norm)
        self.has_k_norm = _validate_bool_param("has_k_norm", has_k_norm)
        self.has_v_norm = _validate_bool_param("has_v_norm", has_v_norm)
        self.emit_q_bf16 = _validate_bool_param("emit_q_bf16", emit_q_bf16)
        self.emit_q_fp8 = _validate_bool_param("emit_q_fp8", emit_q_fp8)
        self.emit_k_bf16 = _validate_bool_param("emit_k_bf16", emit_k_bf16)
        self.emit_v_bf16 = _validate_bool_param("emit_v_bf16", emit_v_bf16)
        pos_i64 = _validate_bool_param("positions_i64", positions_i64)
        self.positions_i64 = pos_i64 if rd > 0 else False
        self.slot_mapping_i64 = _validate_bool_param(
            "slot_mapping_i64", slot_mapping_i64
        )
        self.fp64_norm = _validate_bool_param("fp64_norm", fp64_norm)
        self.use_pdl = _validate_bool_param("use_pdl", use_pdl)
        if not self.emit_q_bf16 and not self.emit_q_fp8:
            raise ValueError("At least one of emit_q_bf16 or emit_q_fp8 must be True")
        rstyle = rstyle if rd > 0 else "neox"
        qwdt = qwdt if self.has_q_norm else "bfloat16"
        kwdt = kwdt if self.has_k_norm else "bfloat16"

        self.max_tokens = int(max_tokens)
        self.num_q_heads = hq
        self.num_kv_heads = hkv
        self.head_dim_k = dk
        self.head_dim_v = dv
        self.v_k = dk // 32  # 2, 4, or 8
        self.v_v = dv // 32  # 2, 4, or 8
        self.words_k = self.v_k // 2  # 1, 2, or 4 Uint32 BF16x2 words
        self.words_v = self.v_v // 2  # 1, 2, or 4 Uint32 BF16x2 words
        self.page_size = ps
        self.rotary_dim = rd
        self.half_rotary = rd // 2
        self.rope_style = rstyle
        self.is_neox = rstyle == "neox"
        self.neox_shfl_delta = (
            (self.half_rotary // self.v_k)
            if (self.is_neox and self.rotary_dim > 0)
            else 0
        )
        self.kv_dtype = kvdt
        self.kv_is_fp8 = kvdt == "float8_e4m3fn"
        self.q_norm_weight_dtype = qwdt
        self.q_w_is_f32 = qwdt == "float32"
        self.k_norm_weight_dtype = kwdt
        self.k_w_is_f32 = kwdt == "float32"

        self.threads = FUSED_ROPE_FP8_KV_THREADS
        self.warps = FUSED_ROPE_FP8_KV_WARPS
        self.tasks_per_token = hq + 2 * hkv

    @cute.jit
    def _load_bf16_words(self, addr: Int64, n_words: cutlass.Constexpr[int]):
        buf = cute.make_rmem_tensor((n_words,), Uint32)
        if cutlass.const_expr(n_words == 1):
            buf[0] = ld_global_u32(addr)
        elif cutlass.const_expr(n_words == 2):
            w0, w1 = ld_global_v2_u32(addr)
            buf[0] = w0
            buf[1] = w1
        else:
            w0, w1, w2, w3 = ld_global_v4_u32(addr)
            buf[0] = w0
            buf[1] = w1
            buf[2] = w2
            buf[3] = w3
        return buf

    @cute.jit
    def _store_bf16_words(self, addr: Int64, buf, n_words: cutlass.Constexpr[int]):
        if cutlass.const_expr(n_words == 1):
            st_global_u32(addr, buf[0])
        elif cutlass.const_expr(n_words == 2):
            st_global_v2_u32(addr, buf[0], buf[1])
        else:
            st_global_v4_u32(addr, buf[0], buf[1], buf[2], buf[3])

    @cute.jit
    def _load_weight_vec(
        self,
        w_base: Int64,
        elem_base: Int32,
        weight_offset: Float32,
        vec_elems: cutlass.Constexpr[int],
        is_f32: cutlass.Constexpr[bool],
    ):
        w_vals = cute.make_rmem_tensor((vec_elems,), Float32)
        if cutlass.const_expr(is_f32):
            w_addr = w_base + Int64(elem_base) * Int64(4)
            if cutlass.const_expr(vec_elems == 2):
                w_vals[0] = ld_global_f32(w_addr) + weight_offset
                w_vals[1] = ld_global_f32(w_addr + Int64(4)) + weight_offset
            elif cutlass.const_expr(vec_elems == 4):
                f0, f1, f2, f3 = ld_global_v4_f32(w_addr)
                w_vals[0] = f0 + weight_offset
                w_vals[1] = f1 + weight_offset
                w_vals[2] = f2 + weight_offset
                w_vals[3] = f3 + weight_offset
            else:
                f0, f1, f2, f3 = ld_global_v4_f32(w_addr)
                f4, f5, f6, f7 = ld_global_v4_f32(w_addr + Int64(16))
                w_vals[0] = f0 + weight_offset
                w_vals[1] = f1 + weight_offset
                w_vals[2] = f2 + weight_offset
                w_vals[3] = f3 + weight_offset
                w_vals[4] = f4 + weight_offset
                w_vals[5] = f5 + weight_offset
                w_vals[6] = f6 + weight_offset
                w_vals[7] = f7 + weight_offset
        else:
            n_words = vec_elems // 2
            w_addr = w_base + Int64(elem_base) * Int64(2)
            wb = self._load_bf16_words(w_addr, n_words)
            for i in cutlass.range_constexpr(n_words):
                vw0, vw1 = _unpack_bf16x2_to_f32x2(wb[i])
                w_vals[2 * i] = vw0 + weight_offset
                w_vals[2 * i + 1] = vw1 + weight_offset
        return w_vals

    @cute.jit
    def _warp_rmsnorm_f32(
        self,
        vals,
        vec_elems: cutlass.Constexpr[int],
        head_dim: cutlass.Constexpr[int],
        eps: Float32,
    ):
        local_sq = Float32(0.0)
        for i in cutlass.range_constexpr(vec_elems):
            v = vals[i]
            local_sq = local_sq + v * v
        sum_sq = local_sq
        for s in cutlass.range_constexpr(5):
            peer = cute.arch.shuffle_sync_bfly(sum_sq, offset=Int32(1 << s))
            sum_sq = sum_sq + peer
        mean_sq = sum_sq * Float32(1.0 / float(head_dim)) + eps
        # CuTe needs the result bound before the staged branch.
        inv_rms = Float32(0.0)
        if mean_sq == Float32(0.0):
            inv_rms = Float32(0.0)
        else:
            inv_rms = cute.math.rsqrt(mean_sq, fastmath=False)
        out = cute.make_rmem_tensor((vec_elems,), Float32)
        for i in cutlass.range_constexpr(vec_elems):
            out[i] = vals[i] * inv_rms
        return out

    @cute.jit
    def _warp_rmsnorm(
        self,
        vals,
        vec_elems: cutlass.Constexpr[int],
        head_dim: cutlass.Constexpr[int],
        eps: Float32,
    ):
        if cutlass.const_expr(self.fp64_norm):
            return self._warp_rmsnorm_f64(vals, vec_elems, head_dim, eps)
        return self._warp_rmsnorm_f32(vals, vec_elems, head_dim, eps)

    @cute.jit
    def _warp_rmsnorm_f64(
        self,
        vals,
        vec_elems: cutlass.Constexpr[int],
        head_dim: cutlass.Constexpr[int],
        eps: Float32,
    ):
        local_sq = Float64(0.0)
        for i in cutlass.range_constexpr(vec_elems):
            local_sq = _f64_fma_f32_sq_ptx(vals[i], local_sq)
        sum_sq = local_sq
        for s in cutlass.range_constexpr(5):
            peer = _shfl_xor_f64(sum_sq, Int32(1 << s))
            sum_sq = _f64_add_ptx(sum_sq, peer)
        inv_rms = _inv_rms_from_sum_sq_f64_ptx(sum_sq, Float32(head_dim), eps)
        out = cute.make_rmem_tensor((vec_elems,), Float32)
        for i in cutlass.range_constexpr(vec_elems):
            out[i] = _mul_f32_f64_to_f32_ptx(vals[i], inv_rms)
        return out

    @cute.jit
    def _apply_rope_k(
        self,
        vals,
        lane: Int32,
        pos_valid,
        cs_row_ptr: Int64,
    ):
        out = cute.make_rmem_tensor((self.v_k,), Float32)
        for j in cutlass.range_constexpr(self.v_k):
            out[j] = vals[j]
        elem_base = lane * Int32(self.v_k)

        if cutlass.const_expr(self.is_neox):
            # Unconditional full-warp partner exchange before predicating rotary dims.
            partners = cute.make_rmem_tensor((self.v_k,), Float32)
            for j in cutlass.range_constexpr(self.v_k):
                partners[j] = _shfl_xor_f32(vals[j], Int32(self.neox_shfl_delta))
            if pos_valid and elem_base < Int32(self.rotary_dim):
                is_first = elem_base < Int32(self.half_rotary)
                for j in cutlass.range_constexpr(self.v_k):
                    elem_i = elem_base + Int32(j)
                    p_idx = elem_i if is_first else elem_i - Int32(self.half_rotary)
                    c = ld_global_f32(cs_row_ptr + Int64(p_idx) * Int64(4))
                    s = ld_global_f32(
                        cs_row_ptr + Int64(Int32(self.half_rotary) + p_idx) * Int64(4)
                    )
                    vc = _f32_mul_rn_ptx(vals[j], c)
                    ps = _f32_mul_rn_ptx(partners[j], s)
                    if is_first:
                        out[j] = _f32_sub_rn_ptx(vc, ps)
                    else:
                        out[j] = _f32_add_rn_ptx(vc, ps)
        else:
            # GPT-J interleaved pairs (2j, 2j+1) live in the same lane; predicate each pair.
            if pos_valid:
                for j in cutlass.range_constexpr(self.words_k):
                    e0 = elem_base + Int32(2 * j)
                    if e0 < Int32(self.rotary_dim):
                        p_idx = e0 // Int32(2)
                        c = ld_global_f32(cs_row_ptr + Int64(p_idx) * Int64(4))
                        s = ld_global_f32(
                            cs_row_ptr
                            + Int64(Int32(self.half_rotary) + p_idx) * Int64(4)
                        )
                        x0 = vals[2 * j]
                        x1 = vals[2 * j + 1]
                        out[2 * j] = _f32_sub_rn_ptx(
                            _f32_mul_rn_ptx(x0, c), _f32_mul_rn_ptx(x1, s)
                        )
                        out[2 * j + 1] = _f32_add_rn_ptx(
                            _f32_mul_rn_ptx(x1, c), _f32_mul_rn_ptx(x0, s)
                        )
        return out

    @cute.jit
    def _store_fp8_mul_inv(
        self,
        addr: Int64,
        bf_words,
        inv_scale: Float32,
        n_words: cutlass.Constexpr[int],
    ):
        """Quantize BF16x2 words via multiply-by-reciprocal (matches static_fp8_quant bit-for-bit)."""
        if cutlass.const_expr(n_words == 1):
            f0, f1 = bfloat2_to_float2_scaled(bf_words[0], inv_scale)
            p0 = cvt_f32x4_to_e4m3x4(f0, f1, Float32(0.0), Float32(0.0))
            st_global_u16(addr, p0)
        elif cutlass.const_expr(n_words == 2):
            f0, f1 = bfloat2_to_float2_scaled(bf_words[0], inv_scale)
            f2, f3 = bfloat2_to_float2_scaled(bf_words[1], inv_scale)
            p0 = cvt_f32x4_to_e4m3x4(f0, f1, f2, f3)
            st_global_u32(addr, p0)
        else:
            f0, f1 = bfloat2_to_float2_scaled(bf_words[0], inv_scale)
            f2, f3 = bfloat2_to_float2_scaled(bf_words[1], inv_scale)
            f4, f5 = bfloat2_to_float2_scaled(bf_words[2], inv_scale)
            f6, f7 = bfloat2_to_float2_scaled(bf_words[3], inv_scale)
            p0 = cvt_f32x4_to_e4m3x4(f0, f1, f2, f3)
            p1 = cvt_f32x4_to_e4m3x4(f4, f5, f6, f7)
            st_global_u64(addr, (Uint64(p1) << Uint64(32)) | Uint64(p0))

    @cute.jit
    def _store_fp8_div_scale(
        self,
        addr: Int64,
        bf_words,
        scale: Float32,
        n_words: cutlass.Constexpr[int],
    ):
        """Quantize BF16x2 words via direct FP32 division (matches paged_kv_write bit-for-bit)."""
        if cutlass.const_expr(n_words == 1):
            f0, f1 = _unpack_bf16x2_to_f32x2(bf_words[0])
            p0 = cvt_f32x4_to_e4m3x4(f0 / scale, f1 / scale, Float32(0.0), Float32(0.0))
            st_global_u16(addr, p0)
        elif cutlass.const_expr(n_words == 2):
            f0, f1 = _unpack_bf16x2_to_f32x2(bf_words[0])
            f2, f3 = _unpack_bf16x2_to_f32x2(bf_words[1])
            p0 = cvt_f32x4_to_e4m3x4(f0 / scale, f1 / scale, f2 / scale, f3 / scale)
            st_global_u32(addr, p0)
        else:
            f0, f1 = _unpack_bf16x2_to_f32x2(bf_words[0])
            f2, f3 = _unpack_bf16x2_to_f32x2(bf_words[1])
            f4, f5 = _unpack_bf16x2_to_f32x2(bf_words[2])
            f6, f7 = _unpack_bf16x2_to_f32x2(bf_words[3])
            p0 = cvt_f32x4_to_e4m3x4(f0 / scale, f1 / scale, f2 / scale, f3 / scale)
            p1 = cvt_f32x4_to_e4m3x4(f4 / scale, f5 / scale, f6 / scale, f7 / scale)
            st_global_u64(addr, (Uint64(p1) << Uint64(32)) | Uint64(p0))

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        q_norm_w_ptr: cute.Pointer,
        k_norm_w_ptr: cute.Pointer,
        cos_sin_ptr: cute.Pointer,
        positions_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        q_fp8_out_ptr: cute.Pointer,
        k_out_ptr: cute.Pointer,
        v_out_ptr: cute.Pointer,
        k_cache_ptr: cute.Pointer,
        v_cache_ptr: cute.Pointer,
        q_scale_ptr: cute.Pointer,
        k_scale_ptr: cute.Pointer,
        v_scale_ptr: cute.Pointer,
        q_row_stride_b: Int64,
        q_head_stride_b: Int64,
        k_row_stride_b: Int64,
        k_head_stride_b: Int64,
        v_row_stride_b: Int64,
        v_head_stride_b: Int64,
        q_out_row_stride_b: Int64,
        q_out_head_stride_b: Int64,
        q_fp8_row_stride_b: Int64,
        q_fp8_head_stride_b: Int64,
        k_out_row_stride_b: Int64,
        k_out_head_stride_b: Int64,
        v_out_row_stride_b: Int64,
        v_out_head_stride_b: Int64,
        kc_page_stride_b: Int64,
        kc_slot_stride_b: Int64,
        kc_head_stride_b: Int64,
        vc_page_stride_b: Int64,
        vc_slot_stride_b: Int64,
        vc_head_stride_b: Int64,
        eps: Float32,
        weight_offset: Float32,
        max_pos: Int64,
        kv_capacity: Int64,
        runtime_tokens: Int64,
        grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            q_ptr,
            k_ptr,
            v_ptr,
            q_norm_w_ptr,
            k_norm_w_ptr,
            cos_sin_ptr,
            positions_ptr,
            slot_mapping_ptr,
            q_out_ptr,
            q_fp8_out_ptr,
            k_out_ptr,
            v_out_ptr,
            k_cache_ptr,
            v_cache_ptr,
            q_scale_ptr,
            k_scale_ptr,
            v_scale_ptr,
            q_row_stride_b,
            q_head_stride_b,
            k_row_stride_b,
            k_head_stride_b,
            v_row_stride_b,
            v_head_stride_b,
            q_out_row_stride_b,
            q_out_head_stride_b,
            q_fp8_row_stride_b,
            q_fp8_head_stride_b,
            k_out_row_stride_b,
            k_out_head_stride_b,
            v_out_row_stride_b,
            v_out_head_stride_b,
            kc_page_stride_b,
            kc_slot_stride_b,
            kc_head_stride_b,
            vc_page_stride_b,
            vc_slot_stride_b,
            vc_head_stride_b,
            eps,
            weight_offset,
            max_pos,
            kv_capacity,
            runtime_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            smem=0,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        q_norm_w_ptr: cute.Pointer,
        k_norm_w_ptr: cute.Pointer,
        cos_sin_ptr: cute.Pointer,
        positions_ptr: cute.Pointer,
        slot_mapping_ptr: cute.Pointer,
        q_out_ptr: cute.Pointer,
        q_fp8_out_ptr: cute.Pointer,
        k_out_ptr: cute.Pointer,
        v_out_ptr: cute.Pointer,
        k_cache_ptr: cute.Pointer,
        v_cache_ptr: cute.Pointer,
        q_scale_ptr: cute.Pointer,
        k_scale_ptr: cute.Pointer,
        v_scale_ptr: cute.Pointer,
        q_row_stride_b: Int64,
        q_head_stride_b: Int64,
        k_row_stride_b: Int64,
        k_head_stride_b: Int64,
        v_row_stride_b: Int64,
        v_head_stride_b: Int64,
        q_out_row_stride_b: Int64,
        q_out_head_stride_b: Int64,
        q_fp8_row_stride_b: Int64,
        q_fp8_head_stride_b: Int64,
        k_out_row_stride_b: Int64,
        k_out_head_stride_b: Int64,
        v_out_row_stride_b: Int64,
        v_out_head_stride_b: Int64,
        kc_page_stride_b: Int64,
        kc_slot_stride_b: Int64,
        kc_head_stride_b: Int64,
        vc_page_stride_b: Int64,
        vc_slot_stride_b: Int64,
        vc_head_stride_b: Int64,
        eps: Float32,
        weight_offset: Float32,
        max_pos: Int64,
        kv_capacity: Int64,
        runtime_tokens: Int64,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()

        warp_in_cta = tid // Int32(32)
        lane = tid % Int32(32)

        q_base = q_ptr.toint()
        k_base = k_ptr.toint()
        v_base = v_ptr.toint()
        qw_base = q_norm_w_ptr.toint()
        kw_base = k_norm_w_ptr.toint()
        cs_base = cos_sin_ptr.toint()
        pos_base = positions_ptr.toint()
        slot_base = slot_mapping_ptr.toint()
        q_out_base = q_out_ptr.toint()
        q_fp8_base = q_fp8_out_ptr.toint()
        k_out_base = k_out_ptr.toint()
        v_out_base = v_out_ptr.toint()
        kc_base = k_cache_ptr.toint()
        vc_base = v_cache_ptr.toint()

        inv_q_s = Float32(1.0)
        if cutlass.const_expr(self.emit_q_fp8):
            inv_q_s = Float32(1.0) / ld_global_f32(q_scale_ptr.toint())
        k_s = Float32(1.0)
        v_s = Float32(1.0)
        if cutlass.const_expr(self.kv_is_fp8):
            k_s = ld_global_f32(k_scale_ptr.toint())
            v_s = ld_global_f32(v_scale_ptr.toint())

        elem_base_k = lane * Int32(self.v_k)
        elem_base_v = lane * Int32(self.v_v)

        total_tasks = runtime_tokens * Int64(self.tasks_per_token)
        total_warps = Int64(gdim) * Int64(self.warps)
        task = Int64(bid) * Int64(self.warps) + Int64(warp_in_cta)

        while task < total_tasks:
            tok = task // Int64(self.tasks_per_token)
            head_task = task - tok * Int64(self.tasks_per_token)

            if head_task < Int64(self.num_q_heads):
                # ---------------- Q head ----------------
                h_idx = head_task
                src_addr = (
                    q_base
                    + tok * q_row_stride_b
                    + h_idx * q_head_stride_b
                    + Int64(elem_base_k) * Int64(2)
                )
                bf_words = self._load_bf16_words(src_addr, self.words_k)

                if cutlass.const_expr(self.has_q_norm or self.rotary_dim > 0):
                    vals = cute.make_rmem_tensor((self.v_k,), Float32)
                    for i in cutlass.range_constexpr(self.words_k):
                        f0, f1 = _unpack_bf16x2_to_f32x2(bf_words[i])
                        vals[2 * i] = f0
                        vals[2 * i + 1] = f1

                    if cutlass.const_expr(self.has_q_norm):
                        vals = self._warp_rmsnorm(vals, self.v_k, self.head_dim_k, eps)
                        w_vals = self._load_weight_vec(
                            qw_base,
                            elem_base_k,
                            weight_offset,
                            self.v_k,
                            self.q_w_is_f32,
                        )
                        for i in cutlass.range_constexpr(self.v_k):
                            vals[i] = vals[i] * w_vals[i]

                    if cutlass.const_expr(self.rotary_dim > 0):
                        pos = Int64(0)
                        if cutlass.const_expr(self.positions_i64):
                            pos = _u64_as_i64_ptx(
                                ld_global_u64(pos_base + tok * Int64(8))
                            )
                        else:
                            pos = _u32_sext_i64_ptx(
                                ld_global_u32(pos_base + tok * Int64(4))
                            )
                        pos_valid = (pos >= Int64(0)) & (pos < max_pos)
                        cs_row = (
                            cs_base + pos * Int64(self.rotary_dim * 4)
                            if pos_valid
                            else cs_base
                        )
                        vals = self._apply_rope_k(vals, lane, pos_valid, cs_row)

                    for i in cutlass.range_constexpr(self.words_k):
                        bf_words[i] = _pack_f32x2_to_bf16x2_exact(
                            vals[2 * i], vals[2 * i + 1]
                        )

                if cutlass.const_expr(self.emit_q_bf16):
                    dst_q = (
                        q_out_base
                        + tok * q_out_row_stride_b
                        + h_idx * q_out_head_stride_b
                        + Int64(elem_base_k) * Int64(2)
                    )
                    self._store_bf16_words(dst_q, bf_words, self.words_k)

                if cutlass.const_expr(self.emit_q_fp8):
                    dst_qf = (
                        q_fp8_base
                        + tok * q_fp8_row_stride_b
                        + h_idx * q_fp8_head_stride_b
                        + Int64(elem_base_k)
                    )
                    self._store_fp8_mul_inv(dst_qf, bf_words, inv_q_s, self.words_k)

            elif head_task < Int64(self.num_q_heads + self.num_kv_heads):
                # ---------------- K head ----------------
                h_idx = head_task - Int64(self.num_q_heads)
                slot = Int64(0)
                if cutlass.const_expr(self.slot_mapping_i64):
                    slot = _u64_as_i64_ptx(ld_global_u64(slot_base + tok * Int64(8)))
                else:
                    slot = _u32_sext_i64_ptx(ld_global_u32(slot_base + tok * Int64(4)))
                slot_valid = (slot >= Int64(0)) & (slot < kv_capacity)

                if slot_valid or cutlass.const_expr(self.emit_k_bf16):
                    src_addr = (
                        k_base
                        + tok * k_row_stride_b
                        + h_idx * k_head_stride_b
                        + Int64(elem_base_k) * Int64(2)
                    )
                    bf_words = self._load_bf16_words(src_addr, self.words_k)

                    if cutlass.const_expr(self.has_k_norm or self.rotary_dim > 0):
                        vals = cute.make_rmem_tensor((self.v_k,), Float32)
                        for i in cutlass.range_constexpr(self.words_k):
                            f0, f1 = _unpack_bf16x2_to_f32x2(bf_words[i])
                            vals[2 * i] = f0
                            vals[2 * i + 1] = f1

                        if cutlass.const_expr(self.has_k_norm):
                            vals = self._warp_rmsnorm(
                                vals, self.v_k, self.head_dim_k, eps
                            )
                            w_vals = self._load_weight_vec(
                                kw_base,
                                elem_base_k,
                                weight_offset,
                                self.v_k,
                                self.k_w_is_f32,
                            )
                            for i in cutlass.range_constexpr(self.v_k):
                                vals[i] = vals[i] * w_vals[i]

                        if cutlass.const_expr(self.rotary_dim > 0):
                            pos = Int64(0)
                            if cutlass.const_expr(self.positions_i64):
                                pos = _u64_as_i64_ptx(
                                    ld_global_u64(pos_base + tok * Int64(8))
                                )
                            else:
                                pos = _u32_sext_i64_ptx(
                                    ld_global_u32(pos_base + tok * Int64(4))
                                )
                            pos_valid = (pos >= Int64(0)) & (pos < max_pos)
                            cs_row = (
                                cs_base + pos * Int64(self.rotary_dim * 4)
                                if pos_valid
                                else cs_base
                            )
                            vals = self._apply_rope_k(vals, lane, pos_valid, cs_row)

                        for i in cutlass.range_constexpr(self.words_k):
                            bf_words[i] = _pack_f32x2_to_bf16x2_exact(
                                vals[2 * i], vals[2 * i + 1]
                            )

                    if cutlass.const_expr(self.emit_k_bf16):
                        dst_k = (
                            k_out_base
                            + tok * k_out_row_stride_b
                            + h_idx * k_out_head_stride_b
                            + Int64(elem_base_k) * Int64(2)
                        )
                        self._store_bf16_words(dst_k, bf_words, self.words_k)

                    if slot_valid:
                        page = slot // Int64(self.page_size)
                        off_in_page = slot - page * Int64(self.page_size)
                        dst_kc = (
                            kc_base
                            + page * kc_page_stride_b
                            + off_in_page * kc_slot_stride_b
                            + h_idx * kc_head_stride_b
                            + Int64(elem_base_k)
                            * Int64(1 if cutlass.const_expr(self.kv_is_fp8) else 2)
                        )
                        if cutlass.const_expr(self.kv_is_fp8):
                            self._store_fp8_div_scale(
                                dst_kc, bf_words, k_s, self.words_k
                            )
                        else:
                            self._store_bf16_words(dst_kc, bf_words, self.words_k)

            else:
                # ---------------- V head ----------------
                h_idx = head_task - Int64(self.num_q_heads + self.num_kv_heads)
                slot = Int64(0)
                if cutlass.const_expr(self.slot_mapping_i64):
                    slot = _u64_as_i64_ptx(ld_global_u64(slot_base + tok * Int64(8)))
                else:
                    slot = _u32_sext_i64_ptx(ld_global_u32(slot_base + tok * Int64(4)))
                slot_valid = (slot >= Int64(0)) & (slot < kv_capacity)

                if slot_valid or cutlass.const_expr(self.emit_v_bf16):
                    src_addr = (
                        v_base
                        + tok * v_row_stride_b
                        + h_idx * v_head_stride_b
                        + Int64(elem_base_v) * Int64(2)
                    )
                    bf_words = self._load_bf16_words(src_addr, self.words_v)

                    if cutlass.const_expr(self.has_v_norm):
                        vals = cute.make_rmem_tensor((self.v_v,), Float32)
                        for i in cutlass.range_constexpr(self.words_v):
                            f0, f1 = _unpack_bf16x2_to_f32x2(bf_words[i])
                            vals[2 * i] = f0
                            vals[2 * i + 1] = f1
                        vals = self._warp_rmsnorm(vals, self.v_v, self.head_dim_v, eps)
                        for i in cutlass.range_constexpr(self.words_v):
                            bf_words[i] = _pack_f32x2_to_bf16x2_exact(
                                vals[2 * i], vals[2 * i + 1]
                            )

                    if cutlass.const_expr(self.emit_v_bf16):
                        dst_v = (
                            v_out_base
                            + tok * v_out_row_stride_b
                            + h_idx * v_out_head_stride_b
                            + Int64(elem_base_v) * Int64(2)
                        )
                        self._store_bf16_words(dst_v, bf_words, self.words_v)

                    if slot_valid:
                        page = slot // Int64(self.page_size)
                        off_in_page = slot - page * Int64(self.page_size)
                        dst_vc = (
                            vc_base
                            + page * vc_page_stride_b
                            + off_in_page * vc_slot_stride_b
                            + h_idx * vc_head_stride_b
                            + Int64(elem_base_v)
                            * Int64(1 if cutlass.const_expr(self.kv_is_fp8) else 2)
                        )
                        if cutlass.const_expr(self.kv_is_fp8):
                            self._store_fp8_div_scale(
                                dst_vc, bf_words, v_s, self.words_v
                            )
                        else:
                            self._store_bf16_words(dst_vc, bf_words, self.words_v)

            task = task + total_warps

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


# ---------------------------------------------------------------------------
# Immutable Bundle, Thread-Safe Two-Level Cache, and Validated Launch API
# ---------------------------------------------------------------------------


def _restore_fused_rope_fp8_kv_write_bundle(
    kernels: tuple[object, ...],
    metadata: dict[str, object],
) -> "_FusedRopeFp8KvWriteBundle":
    bundle = _FusedRopeFp8KvWriteBundle(
        _kernels=tuple(kernels),
        max_tokens=int(metadata["max_tokens"]),
        num_q_heads=int(metadata["num_q_heads"]),
        num_kv_heads=int(metadata["num_kv_heads"]),
        head_dim_k=int(metadata["head_dim_k"]),
        head_dim_v=int(metadata["head_dim_v"]),
        page_size=int(metadata["page_size"]),
        rotary_dim=int(metadata["rotary_dim"]),
        rope_style=str(metadata["rope_style"]),
        kv_dtype=str(metadata["kv_dtype"]),
        has_q_norm=bool(metadata["has_q_norm"]),
        has_k_norm=bool(metadata["has_k_norm"]),
        has_v_norm=bool(metadata["has_v_norm"]),
        q_norm_weight_dtype=str(metadata["q_norm_weight_dtype"]),
        k_norm_weight_dtype=str(metadata["k_norm_weight_dtype"]),
        emit_q_bf16=bool(metadata["emit_q_bf16"]),
        emit_q_fp8=bool(metadata["emit_q_fp8"]),
        emit_k_bf16=bool(metadata["emit_k_bf16"]),
        emit_v_bf16=bool(metadata["emit_v_bf16"]),
        positions_i64=bool(metadata["positions_i64"]),
        slot_mapping_i64=bool(metadata["slot_mapping_i64"]),
        fp64_norm=bool(metadata.get("fp64_norm", False)),
        use_pdl=bool(metadata["use_pdl"]),
        device_ordinal=int(metadata["device_ordinal"]),
    )
    attach_programs(bundle, *bundle._kernels)
    return bundle


@dataclass(frozen=True)
class _FusedRopeFp8KvWriteBundle:
    """Immutable compiled kernel handle with validated specialization metadata."""

    _kernels: tuple[object, ...]
    max_tokens: int
    num_q_heads: int
    num_kv_heads: int
    head_dim_k: int
    head_dim_v: int
    page_size: int
    rotary_dim: int
    rope_style: str
    kv_dtype: str
    has_q_norm: bool
    has_k_norm: bool
    has_v_norm: bool
    q_norm_weight_dtype: str
    k_norm_weight_dtype: str
    emit_q_bf16: bool
    emit_q_fp8: bool
    emit_k_bf16: bool
    emit_v_bf16: bool
    positions_i64: bool
    slot_mapping_i64: bool
    fp64_norm: bool
    use_pdl: bool
    device_ordinal: int

    @property
    def programs(self) -> tuple[object, ...]:
        return self._kernels

    def __reduce_ex__(self, protocol):
        return (
            _restore_fused_rope_fp8_kv_write_bundle,
            (
                self._kernels,
                {
                    "max_tokens": self.max_tokens,
                    "num_q_heads": self.num_q_heads,
                    "num_kv_heads": self.num_kv_heads,
                    "head_dim_k": self.head_dim_k,
                    "head_dim_v": self.head_dim_v,
                    "page_size": self.page_size,
                    "rotary_dim": self.rotary_dim,
                    "rope_style": self.rope_style,
                    "kv_dtype": self.kv_dtype,
                    "has_q_norm": self.has_q_norm,
                    "has_k_norm": self.has_k_norm,
                    "has_v_norm": self.has_v_norm,
                    "q_norm_weight_dtype": self.q_norm_weight_dtype,
                    "k_norm_weight_dtype": self.k_norm_weight_dtype,
                    "emit_q_bf16": self.emit_q_bf16,
                    "emit_q_fp8": self.emit_q_fp8,
                    "emit_k_bf16": self.emit_k_bf16,
                    "emit_v_bf16": self.emit_v_bf16,
                    "positions_i64": self.positions_i64,
                    "slot_mapping_i64": self.slot_mapping_i64,
                    "fp64_norm": self.fp64_norm,
                    "use_pdl": self.use_pdl,
                    "device_ordinal": self.device_ordinal,
                },
            ),
        )


def _tensor_span_bytes(t: torch.Tensor) -> tuple[int, int]:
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


def _is_internally_nonoverlapping(t: torch.Tensor) -> bool:
    """Conservative sorted-stride injectivity certificate for writable destinations.

    Sufficient (though not necessary for arbitrary interleaved layouts) to prove
    every distinct logical index maps to a disjoint byte address. Rejects expanded
    stride-0 dims and overlapping ``as_strided`` views.
    """
    if t.numel() <= 1:
        return True
    eb = int(t.element_size())
    dims: list[tuple[int, int]] = []
    for sz, st in zip(t.shape, t.stride()):
        sz_i = int(sz)
        st_i = int(st)
        if sz_i > 1:
            if st_i <= 0:
                return False
            dims.append((st_i * eb, sz_i))
    dims.sort(key=lambda pair: pair[0])
    span = eb
    for stride_b, size in dims:
        if stride_b < span:
            return False
        span = (size - 1) * stride_b + span
    return True


def _pitched_views_disjoint(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    span_a: tuple[int, int] | None = None,
    span_b: tuple[int, int] | None = None,
) -> bool:
    """O(1) conservative check proving two tensors share no physical byte addresses.

    Handles:
    1. Empty tensors or disjoint bounding byte ranges.
    2. Shared-period modular disjointness across any outer dimension ``d`` where
       both tensors share a positive byte stride ``p`` and all coarser non-singleton
       strides are integer multiples of ``p`` -- covering fused QKV slices
       ``[T, Hq+2*Hkv, D]`` and hybrid rank-4 KV caches ``[P, 2, B, H, D]``,
       ``[P, B, 2, H, D]``, and ``[P, B, H, 2, D]``.
    """
    if a.numel() == 0 or b.numel() == 0:
        return True
    a_start, a_end = _tensor_span_bytes(a) if span_a is None else span_a
    b_start, b_end = _tensor_span_bytes(b) if span_b is None else span_b
    if a_end <= b_start or b_end <= a_start:
        return True
    if a.ndim != b.ndim or a.ndim < 2:
        return False
    eb_a = int(a.element_size())
    eb_b = int(b.element_size())
    for d in range(a.ndim - 1):
        p_a = int(a.stride(d)) * eb_a
        p_b = int(b.stride(d)) * eb_b
        if p_a <= 0 or p_a != p_b:
            continue
        p = p_a
        outer_ok = True
        for k in range(d):
            if int(a.shape[k]) > 1 and (int(a.stride(k)) * eb_a) % p != 0:
                outer_ok = False
                break
            if int(b.shape[k]) > 1 and (int(b.stride(k)) * eb_b) % p != 0:
                outer_ok = False
                break
        if not outer_ok:
            continue
        sub_a = eb_a + sum(
            max(int(a.shape[m]) - 1, 0) * int(a.stride(m)) * eb_a
            for m in range(d + 1, a.ndim)
        )
        sub_b = eb_b + sum(
            max(int(b.shape[m]) - 1, 0) * int(b.stride(m)) * eb_b
            for m in range(d + 1, b.ndim)
        )
        if sub_a <= p and sub_b <= p:
            delta = (b_start - a_start) % p
            if delta >= sub_a and (p - delta) >= sub_b:
                return True
    return False


def _check_view_bits(name: str, t: torch.Tensor) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
    if t.is_conj() or t.is_neg():
        raise ValueError(f"{name} must not have conjugate or negative view bits set")
    if t.requires_grad:
        raise ValueError(f"{name} requires_grad=True is unsupported (inference-only)")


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
                    "compile_fused_rope_fp8_kv_write cannot cold-compile during "
                    "CUDA graph capture; precompile before capture"
                )


def clear_fused_rope_fp8_kv_write_cache() -> None:
    """Clear the process-local compiled kernel and bundle caches."""
    with _CACHE_LOCK:
        _KERNEL_CACHE.clear()
        _EXEC_CACHE.clear()


def compile_fused_rope_fp8_kv_write(
    *,
    max_tokens: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_k: int,
    head_dim_v: int | None = None,
    page_size: int = 16,
    rotary_dim: int | None = None,
    rope_style: str = "neox",
    kv_dtype: str = "float8_e4m3fn",
    has_q_norm: bool = True,
    has_k_norm: bool = True,
    has_v_norm: bool = False,
    q_norm_weight_dtype: str = "bfloat16",
    k_norm_weight_dtype: str = "bfloat16",
    emit_q_bf16: bool = True,
    emit_q_fp8: bool = False,
    emit_k_bf16: bool = False,
    emit_v_bf16: bool = False,
    positions_i64: bool = True,
    slot_mapping_i64: bool = True,
    fp64_norm: bool = False,
    use_pdl: bool = True,
    device_ordinal: int | None = None,
) -> _FusedRopeFp8KvWriteBundle:
    """Compile and cache an immutable ``FusedRopeFp8KvWriteKernel`` specialization."""
    dv = head_dim_k if head_dim_v is None else head_dim_v
    rd = head_dim_k if rotary_dim is None else rotary_dim
    has_q_norm = _validate_bool_param("has_q_norm", has_q_norm)
    has_k_norm = _validate_bool_param("has_k_norm", has_k_norm)
    has_v_norm = _validate_bool_param("has_v_norm", has_v_norm)
    emit_q_bf16 = _validate_bool_param("emit_q_bf16", emit_q_bf16)
    emit_q_fp8 = _validate_bool_param("emit_q_fp8", emit_q_fp8)
    emit_k_bf16 = _validate_bool_param("emit_k_bf16", emit_k_bf16)
    emit_v_bf16 = _validate_bool_param("emit_v_bf16", emit_v_bf16)
    positions_i64 = _validate_bool_param("positions_i64", positions_i64)
    slot_mapping_i64 = _validate_bool_param("slot_mapping_i64", slot_mapping_i64)
    fp64_norm = _validate_bool_param("fp64_norm", fp64_norm)
    use_pdl = _validate_bool_param("use_pdl", use_pdl)

    if device_ordinal is None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "compile_fused_rope_fp8_kv_write requires CUDA or explicit device_ordinal"
            )
        device_ordinal = int(torch.cuda.current_device())
    else:
        if not _is_valid_int(device_ordinal) or device_ordinal < 0:
            raise ValueError(
                f"device_ordinal must be a non-negative int, got {device_ordinal!r}"
            )
        device_ordinal = int(device_ordinal)

    _validate_params(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_k=head_dim_k,
        head_dim_v=dv,
        page_size=page_size,
        rotary_dim=rd,
        rope_style=rope_style,
        kv_dtype=kv_dtype,
        q_norm_weight_dtype=q_norm_weight_dtype,
        k_norm_weight_dtype=k_norm_weight_dtype,
    )
    eff_qwdt = q_norm_weight_dtype if has_q_norm else "bfloat16"
    eff_kwdt = k_norm_weight_dtype if has_k_norm else "bfloat16"
    eff_pos_i64 = positions_i64 if rd > 0 else False
    eff_rstyle = rope_style if rd > 0 else "neox"

    kernel = FusedRopeFp8KvWriteKernel(
        max_tokens=max_tokens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_k=head_dim_k,
        head_dim_v=dv,
        page_size=page_size,
        rotary_dim=rd,
        rope_style=eff_rstyle,
        kv_dtype=kv_dtype,
        has_q_norm=has_q_norm,
        has_k_norm=has_k_norm,
        has_v_norm=has_v_norm,
        q_norm_weight_dtype=eff_qwdt,
        k_norm_weight_dtype=eff_kwdt,
        emit_q_bf16=emit_q_bf16,
        emit_q_fp8=emit_q_fp8,
        emit_k_bf16=emit_k_bf16,
        emit_v_bf16=emit_v_bf16,
        positions_i64=eff_pos_i64,
        slot_mapping_i64=slot_mapping_i64,
        fp64_norm=fp64_norm,
        use_pdl=use_pdl,
    )

    exec_key = (
        kernel.num_q_heads,
        kernel.num_kv_heads,
        kernel.head_dim_k,
        kernel.head_dim_v,
        kernel.page_size,
        kernel.rotary_dim,
        kernel.rope_style,
        kernel.kv_dtype,
        kernel.has_q_norm,
        kernel.has_k_norm,
        kernel.has_v_norm,
        kernel.q_norm_weight_dtype,
        kernel.k_norm_weight_dtype,
        kernel.emit_q_bf16,
        kernel.emit_q_fp8,
        kernel.emit_k_bf16,
        kernel.emit_v_bf16,
        kernel.positions_i64,
        kernel.slot_mapping_i64,
        kernel.fp64_norm,
        kernel.use_pdl,
        device_ordinal,
    )
    cache_key = (int(max_tokens), *exec_key)

    def _record_and_retain(
        bundle: _FusedRopeFp8KvWriteBundle,
    ) -> _FusedRopeFp8KvWriteBundle:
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
            ak_bf16 = _bf16_align_for_dim(kernel.head_dim_k)
            av_bf16 = _bf16_align_for_dim(kernel.head_dim_v)
            ak_fp8 = _fp8_align_for_dim(kernel.head_dim_k)
            av_fp8 = _fp8_align_for_dim(kernel.head_dim_v)

            p_qk_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=ak_bf16)
            p_v_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=av_bf16)
            w_f32_align = 16 if kernel.head_dim_k >= 128 else 4
            p_w_f32 = make_ptr(Float32, 16, gmem, assumed_align=w_f32_align)
            p_w_bf16 = make_ptr(BFloat16, 16, gmem, assumed_align=ak_bf16)
            p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
            p_pos = make_ptr(
                Uint64 if kernel.positions_i64 else Uint32,
                16,
                gmem,
                assumed_align=8 if kernel.positions_i64 else 4,
            )
            p_slot = make_ptr(
                Uint64 if kernel.slot_mapping_i64 else Uint32,
                16,
                gmem,
                assumed_align=8 if kernel.slot_mapping_i64 else 4,
            )
            p_q_fp8 = make_ptr(Uint8, 16, gmem, assumed_align=ak_fp8)
            p_kc = make_ptr(
                Uint8 if kernel.kv_is_fp8 else BFloat16,
                16,
                gmem,
                assumed_align=ak_fp8 if kernel.kv_is_fp8 else ak_bf16,
            )
            p_vc = make_ptr(
                Uint8 if kernel.kv_is_fp8 else BFloat16,
                16,
                gmem,
                assumed_align=av_fp8 if kernel.kv_is_fp8 else av_bf16,
            )

            spec_key = exec_key[:-1]
            compile_spec = KernelCompileSpec.from_key(
                "attention.fused_rope_fp8_kv_write",
                1,
                spec_key,
                labels=(
                    "num_q_heads",
                    "num_kv_heads",
                    "head_dim_k",
                    "head_dim_v",
                    "page_size",
                    "rotary_dim",
                    "rope_style",
                    "kv_dtype",
                    "has_q_norm",
                    "has_k_norm",
                    "has_v_norm",
                    "q_norm_weight_dtype",
                    "k_norm_weight_dtype",
                    "emit_q_bf16",
                    "emit_q_fp8",
                    "emit_k_bf16",
                    "emit_v_bf16",
                    "positions_i64",
                    "slot_mapping_i64",
                    "fp64_norm",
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
                    p_qk_bf16,
                    p_qk_bf16,
                    p_v_bf16,
                    p_w_f32 if (kernel.has_q_norm and kernel.q_w_is_f32) else p_w_bf16,
                    p_w_f32 if (kernel.has_k_norm and kernel.k_w_is_f32) else p_w_bf16,
                    p_f32,
                    p_pos,
                    p_slot,
                    p_qk_bf16,
                    p_q_fp8,
                    p_qk_bf16,
                    p_v_bf16,
                    p_kc,
                    p_vc,
                    p_f32,
                    p_f32,
                    p_f32,
                    Int64(kernel.num_q_heads * kernel.head_dim_k * 2),
                    Int64(kernel.head_dim_k * 2),
                    Int64(kernel.num_kv_heads * kernel.head_dim_k * 2),
                    Int64(kernel.head_dim_k * 2),
                    Int64(kernel.num_kv_heads * kernel.head_dim_v * 2),
                    Int64(kernel.head_dim_v * 2),
                    Int64(kernel.num_q_heads * kernel.head_dim_k * 2),
                    Int64(kernel.head_dim_k * 2),
                    Int64(kernel.num_q_heads * kernel.head_dim_k),
                    Int64(kernel.head_dim_k),
                    Int64(kernel.num_kv_heads * kernel.head_dim_k * 2),
                    Int64(kernel.head_dim_k * 2),
                    Int64(kernel.num_kv_heads * kernel.head_dim_v * 2),
                    Int64(kernel.head_dim_v * 2),
                    Int64(kernel.page_size * kernel.num_kv_heads * kernel.head_dim_k),
                    Int64(kernel.num_kv_heads * kernel.head_dim_k),
                    Int64(kernel.head_dim_k),
                    Int64(kernel.page_size * kernel.num_kv_heads * kernel.head_dim_v),
                    Int64(kernel.num_kv_heads * kernel.head_dim_v),
                    Int64(kernel.head_dim_v),
                    Float32(1e-6),
                    Float32(0.0),
                    Int64(4096),
                    Int64(1024),
                    Int64(kernel.max_tokens),
                    Int32(1),
                    current_cuda_stream()
                    if torch.cuda.is_available()
                    else cuda.CUstream(0),
                    compile_spec=compile_spec,
                )
            if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
                _EXEC_CACHE[exec_key] = c_kernel

        bundle = _FusedRopeFp8KvWriteBundle(
            _kernels=(c_kernel,),
            max_tokens=kernel.max_tokens,
            num_q_heads=kernel.num_q_heads,
            num_kv_heads=kernel.num_kv_heads,
            head_dim_k=kernel.head_dim_k,
            head_dim_v=kernel.head_dim_v,
            page_size=kernel.page_size,
            rotary_dim=kernel.rotary_dim,
            rope_style=kernel.rope_style,
            kv_dtype=kernel.kv_dtype,
            has_q_norm=kernel.has_q_norm,
            has_k_norm=kernel.has_k_norm,
            has_v_norm=kernel.has_v_norm,
            q_norm_weight_dtype=kernel.q_norm_weight_dtype,
            k_norm_weight_dtype=kernel.k_norm_weight_dtype,
            emit_q_bf16=kernel.emit_q_bf16,
            emit_q_fp8=kernel.emit_q_fp8,
            emit_k_bf16=kernel.emit_k_bf16,
            emit_v_bf16=kernel.emit_v_bf16,
            positions_i64=kernel.positions_i64,
            slot_mapping_i64=kernel.slot_mapping_i64,
            fp64_norm=kernel.fp64_norm,
            use_pdl=kernel.use_pdl,
            device_ordinal=device_ordinal,
        )
        attach_programs(bundle, c_kernel)
        if not planning() and not _is_unresolved_deferred_kernel(c_kernel):
            _KERNEL_CACHE[cache_key] = bundle
        return _record_and_retain(bundle)


def _validate_3d_tensor(
    name: str,
    t: torch.Tensor,
    *,
    expected_shape: tuple[int, int, int],
    allowed_dtypes: tuple[torch.dtype, ...],
    align_bytes: int,
) -> tuple[int, int]:
    """Validate 3D [T, H, D] tensor dtype, unit inner stride, alignment, and return byte strides."""
    if t.dtype not in allowed_dtypes:
        raise ValueError(f"{name} must have dtype in {allowed_dtypes}, got {t.dtype}")
    if t.ndim != 3 or tuple(t.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, got {tuple(t.shape)}"
        )
    if t.stride(2) != 1:
        raise ValueError(f"{name} innermost stride must be 1, got {t.stride(2)}")
    if t.stride(0) < 0 or t.stride(1) < 0:
        raise ValueError(f"{name} must not have negative strides: {t.stride()}")
    eb = int(t.element_size())
    row_stride_b = int(t.stride(0)) * eb
    head_stride_b = int(t.stride(1)) * eb
    t_dim, h_dim, _ = expected_shape
    if t_dim > 0:
        if (t.data_ptr() % align_bytes) != 0:
            raise ValueError(f"{name} data_ptr must be {align_bytes}-byte aligned")
        if t_dim > 1 and (row_stride_b % align_bytes) != 0:
            raise ValueError(
                f"{name} row byte stride ({row_stride_b}) must be {align_bytes}-byte aligned"
            )
        if h_dim > 1 and (head_stride_b % align_bytes) != 0:
            raise ValueError(
                f"{name} head byte stride ({head_stride_b}) must be {align_bytes}-byte aligned"
            )
    return row_stride_b, head_stride_b


def _validate_4d_cache(
    name: str,
    cache: torch.Tensor,
    *,
    expected_hkv: int,
    expected_dim: int,
    allowed_dtypes: tuple[torch.dtype, ...],
    align_bytes: int,
) -> tuple[int, int, int, int, int]:
    """Validate 4D [num_pages, page_size, Hkv, D] paged cache and return geometry & byte strides."""
    if cache.dtype not in allowed_dtypes:
        raise ValueError(
            f"{name} must have dtype in {allowed_dtypes}, got {cache.dtype}"
        )
    if cache.ndim != 4:
        raise ValueError(
            f"{name} must be 4D [num_pages, page_size, Hkv, D], got {cache.ndim}D"
        )
    num_pages, page_size, hkv, dim = (int(x) for x in cache.shape)
    if hkv != expected_hkv or dim != expected_dim:
        raise ValueError(
            f"{name} trailing dims ({hkv}, {dim}) != expected ({expected_hkv}, {expected_dim})"
        )
    if page_size < 1:
        raise ValueError(f"{name} page_size must be >= 1, got {page_size}")
    if cache.stride(3) != 1:
        raise ValueError(f"{name} innermost stride must be 1, got {cache.stride(3)}")
    if any(st < 0 for st in cache.stride()):
        raise ValueError(f"{name} must not have negative strides: {cache.stride()}")
    eb = int(cache.element_size())
    page_stride_b = int(cache.stride(0)) * eb
    slot_stride_b = int(cache.stride(1)) * eb
    head_stride_b = int(cache.stride(2)) * eb
    if cache.numel() > 0:
        if (cache.data_ptr() % align_bytes) != 0:
            raise ValueError(f"{name} data_ptr must be {align_bytes}-byte aligned")
        if num_pages > 1 and (page_stride_b % align_bytes) != 0:
            raise ValueError(
                f"{name} page byte stride ({page_stride_b}) must be {align_bytes}-byte aligned"
            )
        if page_size > 1 and (slot_stride_b % align_bytes) != 0:
            raise ValueError(
                f"{name} slot byte stride ({slot_stride_b}) must be {align_bytes}-byte aligned"
            )
        if hkv > 1 and (head_stride_b % align_bytes) != 0:
            raise ValueError(
                f"{name} head byte stride ({head_stride_b}) must be {align_bytes}-byte aligned"
            )
    return num_pages, page_size, page_stride_b, slot_stride_b, head_stride_b


def launch_fused_rope_fp8_kv_write(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    q_out: torch.Tensor | None = None,
    q_fp8_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    q_norm_weight: torch.Tensor | None = None,
    k_norm_weight: torch.Tensor | None = None,
    v_norm: bool = False,
    cos_sin_cache: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    rotary_dim: int | None = None,
    rope_style: str = "neox",
    eps: float = 1e-6,
    weight_offset: float = 0.0,
    fp64_norm: bool = False,
    use_pdl: bool = True,
    max_tokens: int | None = None,
    compiled: _FusedRopeFp8KvWriteBundle | None = None,
) -> None:
    """Launch ``FusedRopeFp8KvWriteKernel`` (inference-only) with strict validation."""
    v_norm = _validate_bool_param("v_norm", v_norm)
    fp64_norm = _validate_bool_param("fp64_norm", fp64_norm)
    use_pdl = _validate_bool_param("use_pdl", use_pdl)
    if max_tokens is not None:
        if not _is_valid_int(max_tokens):
            raise TypeError(
                f"max_tokens must be an int or None, got {type(max_tokens).__name__}"
            )
        if max_tokens < 1 or max_tokens > FUSED_ROPE_FP8_KV_MAX_TOKENS:
            raise ValueError(
                f"max_tokens={max_tokens} must be in [1, {FUSED_ROPE_FP8_KV_MAX_TOKENS}]"
            )
    if compiled is not None and not isinstance(compiled, _FusedRopeFp8KvWriteBundle):
        raise TypeError(
            f"compiled must be a bundle from compile_fused_rope_fp8_kv_write, "
            f"got {type(compiled).__name__}"
        )

    for name, t in (
        ("q", q),
        ("k", k),
        ("v", v),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("slot_mapping", slot_mapping),
    ):
        _check_view_bits(name, t)
    for name, opt in (
        ("q_out", q_out),
        ("q_fp8_out", q_fp8_out),
        ("k_out", k_out),
        ("v_out", v_out),
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
        ("cos_sin_cache", cos_sin_cache),
        ("positions", positions),
        ("q_scale", q_scale),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
    ):
        if opt is not None:
            _check_view_bits(name, opt)

    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError(
            f"q, k, v must be 3D [T, H, D], got {q.ndim}D, {k.ndim}D, {v.ndim}D"
        )
    num_tokens, hq, dk = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    if int(k.shape[0]) != num_tokens or int(v.shape[0]) != num_tokens:
        raise ValueError(
            f"q/k/v token mismatch: {num_tokens}, {k.shape[0]}, {v.shape[0]}"
        )
    hkv = int(k.shape[1])
    if int(v.shape[1]) != hkv:
        raise ValueError(f"k/v num_kv_heads mismatch: {hkv} vs {v.shape[1]}")
    if int(k.shape[2]) != dk:
        raise ValueError(f"q/k head_dim_k mismatch: {dk} vs {k.shape[2]}")
    dv = int(v.shape[2])
    if num_tokens > FUSED_ROPE_FP8_KV_MAX_TOKENS:
        raise ValueError(
            f"num_tokens={num_tokens} exceeds max {FUSED_ROPE_FP8_KV_MAX_TOKENS}"
        )

    if k_cache.dtype in (torch.float8_e4m3fn, torch.uint8):
        kv_dtype = "float8_e4m3fn"
        kv_allowed: tuple[torch.dtype, ...] = (torch.float8_e4m3fn, torch.uint8)
    elif k_cache.dtype == torch.bfloat16:
        kv_dtype = "bfloat16"
        kv_allowed = (torch.bfloat16,)
    else:
        raise ValueError(
            f"k_cache must be float8_e4m3fn, uint8, or bfloat16, got {k_cache.dtype}"
        )
    if v_cache.dtype not in kv_allowed:
        raise ValueError(
            f"v_cache dtype {v_cache.dtype} does not match k_cache kv_dtype {kv_dtype!r}"
        )

    if rotary_dim is None:
        if cos_sin_cache is None:
            rd = 0
        else:
            if cos_sin_cache.ndim != 2:
                raise ValueError(
                    f"cos_sin_cache must be 2D (max_pos, rotary_dim), got {cos_sin_cache.ndim}D"
                )
            rd = int(cos_sin_cache.shape[1])
    else:
        rd = rotary_dim

    has_q_norm = q_norm_weight is not None
    has_k_norm = k_norm_weight is not None
    qwdt = (
        "float32"
        if (q_norm_weight is not None and q_norm_weight.dtype == torch.float32)
        else "bfloat16"
    )
    kwdt = (
        "float32"
        if (k_norm_weight is not None and k_norm_weight.dtype == torch.float32)
        else "bfloat16"
    )

    if k_cache.ndim != 4:
        raise ValueError(
            f"k_cache must be 4D [num_pages, page_size, Hkv, Dk], got {k_cache.ndim}D"
        )
    page_size = int(k_cache.shape[1])

    hq, hkv, dk, dv, page_size, rd, rstyle, kv_dtype, qwdt, kwdt = _validate_params(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_k=dk,
        head_dim_v=dv,
        page_size=page_size,
        rotary_dim=rd,
        rope_style=rope_style,
        kv_dtype=kv_dtype,
        q_norm_weight_dtype=qwdt,
        k_norm_weight_dtype=kwdt,
    )
    eps_f = _validate_float_param("eps", eps, require_nonnegative=True)
    woff_f = _validate_float_param("weight_offset", weight_offset)

    emit_q_bf16 = q_out is not None
    emit_q_fp8 = q_fp8_out is not None
    emit_k_bf16 = k_out is not None
    emit_v_bf16 = v_out is not None
    if not emit_q_bf16 and not emit_q_fp8:
        raise ValueError("At least one of q_out or q_fp8_out must be provided")

    ak_bf16 = _bf16_align_for_dim(dk)
    av_bf16 = _bf16_align_for_dim(dv)
    ak_fp8 = _fp8_align_for_dim(dk)
    av_fp8 = _fp8_align_for_dim(dv)

    device = q.device
    all_tensors: list[tuple[str, torch.Tensor]] = [
        ("k", k),
        ("v", v),
        ("k_cache", k_cache),
        ("v_cache", v_cache),
        ("slot_mapping", slot_mapping),
    ]
    for name, opt in (
        ("q_out", q_out),
        ("q_fp8_out", q_fp8_out),
        ("k_out", k_out),
        ("v_out", v_out),
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
        ("cos_sin_cache", cos_sin_cache),
        ("positions", positions),
        ("q_scale", q_scale),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
    ):
        if opt is not None:
            all_tensors.append((name, opt))
    for name, t in all_tensors:
        if t.device != device:
            raise ValueError(
                f"All tensors must be on device {device}, got {name} on {t.device}"
            )

    q_rs, q_hs = _validate_3d_tensor(
        "q",
        q,
        expected_shape=(num_tokens, hq, dk),
        allowed_dtypes=(torch.bfloat16,),
        align_bytes=ak_bf16,
    )
    k_rs, k_hs = _validate_3d_tensor(
        "k",
        k,
        expected_shape=(num_tokens, hkv, dk),
        allowed_dtypes=(torch.bfloat16,),
        align_bytes=ak_bf16,
    )
    v_rs, v_hs = _validate_3d_tensor(
        "v",
        v,
        expected_shape=(num_tokens, hkv, dv),
        allowed_dtypes=(torch.bfloat16,),
        align_bytes=av_bf16,
    )

    kc_pages, kc_ps, kc_pg_s, kc_sl_s, kc_h_s = _validate_4d_cache(
        "k_cache",
        k_cache,
        expected_hkv=hkv,
        expected_dim=dk,
        allowed_dtypes=kv_allowed,
        align_bytes=ak_fp8 if kv_dtype == "float8_e4m3fn" else ak_bf16,
    )
    vc_pages, vc_ps, vc_pg_s, vc_sl_s, vc_h_s = _validate_4d_cache(
        "v_cache",
        v_cache,
        expected_hkv=hkv,
        expected_dim=dv,
        allowed_dtypes=kv_allowed,
        align_bytes=av_fp8 if kv_dtype == "float8_e4m3fn" else av_bf16,
    )
    if kc_pages != vc_pages or kc_ps != vc_ps:
        raise ValueError(
            f"k_cache ({kc_pages}, {kc_ps}) and v_cache ({vc_pages}, {vc_ps}) page geometry mismatch"
        )
    kv_capacity = kc_pages * kc_ps

    q_out_rs, q_out_hs = (
        _validate_3d_tensor(
            "q_out",
            q_out,
            expected_shape=(num_tokens, hq, dk),
            allowed_dtypes=(torch.bfloat16,),
            align_bytes=ak_bf16,
        )
        if q_out is not None
        else (0, 0)
    )
    q_fp8_rs, q_fp8_hs = (
        _validate_3d_tensor(
            "q_fp8_out",
            q_fp8_out,
            expected_shape=(num_tokens, hq, dk),
            allowed_dtypes=(torch.float8_e4m3fn, torch.uint8),
            align_bytes=ak_fp8,
        )
        if q_fp8_out is not None
        else (0, 0)
    )
    k_out_rs, k_out_hs = (
        _validate_3d_tensor(
            "k_out",
            k_out,
            expected_shape=(num_tokens, hkv, dk),
            allowed_dtypes=(torch.bfloat16,),
            align_bytes=ak_bf16,
        )
        if k_out is not None
        else (0, 0)
    )
    v_out_rs, v_out_hs = (
        _validate_3d_tensor(
            "v_out",
            v_out,
            expected_shape=(num_tokens, hkv, dv),
            allowed_dtypes=(torch.bfloat16,),
            align_bytes=av_bf16,
        )
        if v_out is not None
        else (0, 0)
    )

    for wname, wt in (
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
    ):
        if wt is not None:
            if wt.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"{wname} must be bfloat16 or float32, got {wt.dtype}")
            if not wt.is_contiguous() or tuple(wt.shape) != (dk,):
                raise ValueError(
                    f"{wname} must be contiguous of shape ({dk},), got {tuple(wt.shape)}"
                )
            w_align = (16 if dk >= 128 else 4) if wt.dtype == torch.float32 else ak_bf16
            if wt.numel() > 0 and (wt.data_ptr() % w_align) != 0:
                raise ValueError(f"{wname} data_ptr must be {w_align}-byte aligned")

    if slot_mapping.dtype == torch.int64:
        slot_mapping_i64 = True
    elif slot_mapping.dtype == torch.int32:
        slot_mapping_i64 = False
    else:
        raise ValueError(
            f"slot_mapping must be int64 or int32, got {slot_mapping.dtype}"
        )
    if not slot_mapping.is_contiguous() or tuple(slot_mapping.shape) != (num_tokens,):
        raise ValueError(
            f"slot_mapping must be contiguous of shape ({num_tokens},), got {tuple(slot_mapping.shape)}"
        )
    slot_align = 8 if slot_mapping_i64 else 4
    if slot_mapping.numel() > 0 and (slot_mapping.data_ptr() % slot_align) != 0:
        raise ValueError(f"slot_mapping data_ptr must be {slot_align}-byte aligned")

    if rd > 0:
        if cos_sin_cache is None or positions is None:
            raise ValueError(
                f"rotary_dim={rd} requires both cos_sin_cache and positions"
            )
        if cos_sin_cache.dtype != torch.float32 or not cos_sin_cache.is_contiguous():
            raise ValueError("cos_sin_cache must be contiguous float32")
        if cos_sin_cache.ndim != 2 or int(cos_sin_cache.shape[1]) != rd:
            raise ValueError(
                f"cos_sin_cache must have shape (max_pos, {rd}), got {tuple(cos_sin_cache.shape)}"
            )
        if cos_sin_cache.numel() > 0 and (cos_sin_cache.data_ptr() % 4) != 0:
            raise ValueError("cos_sin_cache data_ptr must be 4-byte aligned")
        max_pos = int(cos_sin_cache.shape[0])
        if positions.dtype == torch.int64:
            positions_i64 = True
        elif positions.dtype == torch.int32:
            positions_i64 = False
        else:
            raise ValueError(f"positions must be int64 or int32, got {positions.dtype}")
        if not positions.is_contiguous() or tuple(positions.shape) != (num_tokens,):
            raise ValueError(
                f"positions must be contiguous of shape ({num_tokens},), got {tuple(positions.shape)}"
            )
        pos_align = 8 if positions_i64 else 4
        if positions.numel() > 0 and (positions.data_ptr() % pos_align) != 0:
            raise ValueError(f"positions data_ptr must be {pos_align}-byte aligned")
    else:
        if cos_sin_cache is not None or positions is not None:
            raise ValueError(
                "cos_sin_cache and positions must be None when rotary_dim == 0"
            )
        max_pos = 0
        positions_i64 = False

    def _validate_scalar_scale(name: str, sc: torch.Tensor | None, required: bool):
        if required:
            if sc is None:
                raise ValueError(f"{name} is required for FP8 output")
            if sc.dtype != torch.float32 or sc.numel() != 1 or not sc.is_contiguous():
                raise ValueError(
                    f"{name} must be a contiguous 1-element float32 tensor"
                )
            if (sc.data_ptr() % 4) != 0:
                raise ValueError(f"{name} data_ptr must be 4-byte aligned")
        elif sc is not None:
            raise ValueError(f"{name} must be None when FP8 output is disabled")

    _validate_scalar_scale("q_scale", q_scale, emit_q_fp8)
    _validate_scalar_scale("k_scale", k_scale, kv_dtype == "float8_e4m3fn")
    _validate_scalar_scale("v_scale", v_scale, kv_dtype == "float8_e4m3fn")

    # Destructive aliasing checks: allow exact in-place q_out==q, k_out==k, v_out==v,
    # and provably disjoint shared-period pitched slices (e.g. fused QKV & hybrid KV cache).
    inputs: list[tuple[str, torch.Tensor]] = [
        ("q", q),
        ("k", k),
        ("v", v),
        ("slot_mapping", slot_mapping),
    ]
    for in_name, in_t in (
        ("q_norm_weight", q_norm_weight),
        ("k_norm_weight", k_norm_weight),
        ("cos_sin_cache", cos_sin_cache),
        ("positions", positions),
        ("q_scale", q_scale),
        ("k_scale", k_scale),
        ("v_scale", v_scale),
    ):
        if in_t is not None:
            inputs.append((in_name, in_t))

    outputs: list[tuple[str, torch.Tensor]] = [
        ("k_cache", k_cache),
        ("v_cache", v_cache),
    ]
    for out_name, out_t in (
        ("q_out", q_out),
        ("q_fp8_out", q_fp8_out),
        ("k_out", k_out),
        ("v_out", v_out),
    ):
        if out_t is not None:
            outputs.append((out_name, out_t))

    for out_name, out_t in outputs:
        if not _is_internally_nonoverlapping(out_t):
            raise ValueError(
                f"Output buffer {out_name} must be internally non-overlapping "
                f"(shape={tuple(out_t.shape)}, stride={tuple(out_t.stride())})"
            )

    allowed_inplace = {("q_out", "q"), ("k_out", "k"), ("v_out", "v")}
    out_spans = [_tensor_span_bytes(out_t) for _, out_t in outputs]
    in_spans = [_tensor_span_bytes(in_t) for _, in_t in inputs]
    for idx_a, (out_name, out_t) in enumerate(outputs):
        span_a = out_spans[idx_a]
        for idx_in, (in_name, in_t) in enumerate(inputs):
            if not _pitched_views_disjoint(
                out_t, in_t, span_a=span_a, span_b=in_spans[idx_in]
            ):
                if (
                    (out_name, in_name) in allowed_inplace
                    and int(out_t.data_ptr()) == int(in_t.data_ptr())
                    and tuple(out_t.shape) == tuple(in_t.shape)
                    and tuple(out_t.stride()) == tuple(in_t.stride())
                    and out_t.dtype == in_t.dtype
                ):
                    continue
                raise ValueError(
                    f"Output buffer {out_name} must not alias input buffer {in_name}"
                )
        for offset_b, (out_b_name, out_b_t) in enumerate(
            outputs[idx_a + 1 :], start=idx_a + 1
        ):
            if not _pitched_views_disjoint(
                out_t, out_b_t, span_a=span_a, span_b=out_spans[offset_b]
            ):
                raise ValueError(
                    f"Output buffers {out_name} and {out_b_name} must not alias"
                )

    if max_tokens is not None and max_tokens < num_tokens:
        raise ValueError(
            f"max_tokens={max_tokens} must be >= runtime num_tokens={num_tokens}"
        )

    eff_rstyle = rstyle if rd > 0 else "neox"
    if compiled is not None:
        if max_tokens is not None and max_tokens != compiled.max_tokens:
            raise ValueError(
                f"max_tokens={max_tokens} does not match compiled.max_tokens={compiled.max_tokens}"
            )
        if num_tokens > compiled.max_tokens:
            raise ValueError(
                f"runtime num_tokens={num_tokens} exceeds compiled max_tokens={compiled.max_tokens}"
            )
        if (
            compiled.num_q_heads != hq
            or compiled.num_kv_heads != hkv
            or compiled.head_dim_k != dk
            or compiled.head_dim_v != dv
            or compiled.page_size != page_size
            or compiled.rotary_dim != rd
            or compiled.rope_style != eff_rstyle
            or compiled.kv_dtype != kv_dtype
            or compiled.has_q_norm != has_q_norm
            or compiled.has_k_norm != has_k_norm
            or compiled.has_v_norm != v_norm
            or compiled.q_norm_weight_dtype != (qwdt if has_q_norm else "bfloat16")
            or compiled.k_norm_weight_dtype != (kwdt if has_k_norm else "bfloat16")
            or compiled.emit_q_bf16 != emit_q_bf16
            or compiled.emit_q_fp8 != emit_q_fp8
            or compiled.emit_k_bf16 != emit_k_bf16
            or compiled.emit_v_bf16 != emit_v_bf16
            or compiled.positions_i64 != positions_i64
            or compiled.slot_mapping_i64 != slot_mapping_i64
            or compiled.fp64_norm != fp64_norm
            or compiled.use_pdl != use_pdl
        ):
            raise ValueError(
                "compiled bundle specialization does not match launch arguments"
            )
        if device.type == "cuda" and (
            device.index is not None and compiled.device_ordinal != int(device.index)
        ):
            raise ValueError(
                f"compiled bundle device_ordinal={compiled.device_ordinal} != {device.index}"
            )

    if device.type != "cuda":
        raise ValueError(
            f"launch_fused_rope_fp8_kv_write requires CUDA tensors, got {device}"
        )

    if num_tokens == 0:
        return

    dev_ord = (
        int(device.index)
        if device.index is not None
        else int(torch.cuda.current_device())
    )
    _check_blackwell_capability(dev_ord)

    if compiled is None:
        plan_t = FUSED_ROPE_FP8_KV_MAX_TOKENS if max_tokens is None else int(max_tokens)
        compiled = compile_fused_rope_fp8_kv_write(
            max_tokens=plan_t,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_k=dk,
            head_dim_v=dv,
            page_size=page_size,
            rotary_dim=rd,
            rope_style=rstyle,
            kv_dtype=kv_dtype,
            has_q_norm=has_q_norm,
            has_k_norm=has_k_norm,
            has_v_norm=v_norm,
            q_norm_weight_dtype=qwdt,
            k_norm_weight_dtype=kwdt,
            emit_q_bf16=emit_q_bf16,
            emit_q_fp8=emit_q_fp8,
            emit_k_bf16=emit_k_bf16,
            emit_v_bf16=emit_v_bf16,
            positions_i64=positions_i64,
            slot_mapping_i64=slot_mapping_i64,
            fp64_norm=fp64_norm,
            use_pdl=use_pdl,
            device_ordinal=dev_ord,
        )

    c_kernel = compiled._kernels[0]
    if _is_unresolved_deferred_kernel(c_kernel):
        with torch.cuda.device(dev_ord):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "launch_fused_rope_fp8_kv_write cannot lazily resolve a "
                    "DeferredCuTeKernel during CUDA graph capture; materialize first"
                )

    qw_ctype = Float32 if qwdt == "float32" else BFloat16
    kw_ctype = Float32 if kwdt == "float32" else BFloat16
    qw_align = (16 if dk >= 128 else 4) if qwdt == "float32" else ak_bf16
    kw_align = (16 if dk >= 128 else 4) if kwdt == "float32" else ak_bf16
    pos_ctype = Uint64 if positions_i64 else Uint32
    slot_ctype = Uint64 if slot_mapping_i64 else Uint32
    kv_ctype = Uint8 if kv_dtype == "float8_e4m3fn" else BFloat16
    kc_ptr_t = k_cache if kv_capacity > 0 else q
    vc_ptr_t = v_cache if kv_capacity > 0 else v
    runtime_grid_ctas = _compute_runtime_grid_ctas(num_tokens, hq, hkv)

    with torch.cuda.device(dev_ord):
        run_compiled(
            c_kernel,
            (
                _ptr_gmem(q, BFloat16, align=ak_bf16),
                _ptr_gmem(k, BFloat16, align=ak_bf16),
                _ptr_gmem(v, BFloat16, align=av_bf16),
                _ptr_gmem(
                    q_norm_weight if q_norm_weight is not None else q,
                    qw_ctype,
                    align=qw_align,
                ),
                _ptr_gmem(
                    k_norm_weight if k_norm_weight is not None else k,
                    kw_ctype,
                    align=kw_align,
                ),
                _ptr_gmem(
                    cos_sin_cache if (cos_sin_cache is not None and max_pos > 0) else q,
                    Float32,
                    align=4,
                ),
                _ptr_gmem(
                    positions if positions is not None else slot_mapping,
                    pos_ctype,
                    align=8 if positions_i64 else 4,
                ),
                _ptr_gmem(slot_mapping, slot_ctype, align=8 if slot_mapping_i64 else 4),
                _ptr_gmem(q_out if q_out is not None else q, BFloat16, align=ak_bf16),
                _ptr_gmem(
                    q_fp8_out if q_fp8_out is not None else q, Uint8, align=ak_fp8
                ),
                _ptr_gmem(k_out if k_out is not None else k, BFloat16, align=ak_bf16),
                _ptr_gmem(v_out if v_out is not None else v, BFloat16, align=av_bf16),
                _ptr_gmem(
                    kc_ptr_t,
                    kv_ctype,
                    align=ak_fp8 if kv_dtype == "float8_e4m3fn" else ak_bf16,
                ),
                _ptr_gmem(
                    vc_ptr_t,
                    kv_ctype,
                    align=av_fp8 if kv_dtype == "float8_e4m3fn" else av_bf16,
                ),
                _ptr_gmem(q_scale if q_scale is not None else q, Float32, align=4),
                _ptr_gmem(k_scale if k_scale is not None else k, Float32, align=4),
                _ptr_gmem(v_scale if v_scale is not None else v, Float32, align=4),
                Int64(q_rs),
                Int64(q_hs),
                Int64(k_rs),
                Int64(k_hs),
                Int64(v_rs),
                Int64(v_hs),
                Int64(q_out_rs),
                Int64(q_out_hs),
                Int64(q_fp8_rs),
                Int64(q_fp8_hs),
                Int64(k_out_rs),
                Int64(k_out_hs),
                Int64(v_out_rs),
                Int64(v_out_hs),
                Int64(kc_pg_s),
                Int64(kc_sl_s),
                Int64(kc_h_s),
                Int64(vc_pg_s),
                Int64(vc_sl_s),
                Int64(vc_h_s),
                Float32(eps_f),
                Float32(woff_f),
                Int64(max_pos),
                Int64(kv_capacity),
                Int64(num_tokens),
                Int32(runtime_grid_ctas),
                current_cuda_stream(),
            ),
        )


__all__ = [
    "FUSED_ROPE_FP8_KV_DTYPES",
    "FUSED_ROPE_FP8_KV_HEAD_DIMS",
    "FUSED_ROPE_FP8_KV_MAX_GRID_CTAS",
    "FUSED_ROPE_FP8_KV_MAX_TOKENS",
    "FUSED_ROPE_FP8_KV_NEOX_ROTARY_DIMS",
    "FUSED_ROPE_FP8_KV_ROPE_STYLES",
    "FUSED_ROPE_FP8_KV_THREADS",
    "FUSED_ROPE_FP8_KV_WARPS",
    "FUSED_ROPE_FP8_KV_WEIGHT_DTYPES",
    "FusedRopeFp8KvWriteKernel",
    "clear_fused_rope_fp8_kv_write_cache",
    "compile_fused_rope_fp8_kv_write",
    "fused_rope_fp8_kv_write_supported",
    "is_supported",
    "launch_fused_rope_fp8_kv_write",
]
