"""W4A16 MoE configuration and device helpers."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import hashlib
import hmac

from b12x._lib.quant.block_codec import BLOCK_CODECS
from b12x.moe._shared.trellis_codebooks import LUT_E4M3
from b12x.moe._shared.trellis_codebooks import LUT_FP16
from b12x.moe._shared.trellis_codebooks import MCG
from b12x.moe._shared.trellis_codebooks import MUL1
from b12x.moe._shared.trellis_codebooks import PROCEDURAL_NPK
from b12x.moe._shared.trellis_codebooks import TRELLIS256_BITS
from b12x.moe._shared.trellis_codebooks import trellis_tile_u32
from b12x.moe._shared.kernels.trellis_ring import _exact_trellis_int
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import Uint32
from b12x.moe._shared.kernels.w4a16.host import _W4A16_ALLOWED_ROUTED_SIZES
from b12x._lib.quant.block_codec import block_codec
import cutlass
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from b12x._lib.quant.lut_e4m3 import lut_e4m3_direct_table
from b12x._lib.quant.lut_e4m3 import lut_e4m3_value_table
from b12x._lib.quant.lut_fp16 import lut_fp16_segment_table
from b12x.moe._shared.kernels.activations import normalize_moe_activation
from b12x.moe._shared.kernels.activations import normalize_swiglu_alpha_for_activation
from b12x.moe._shared.kernels.activations import normalize_swiglu_beta_for_activation
from b12x.moe._shared.kernels.activations import normalize_swiglu_limit_for_activation
import os
import torch


_ALLOWED_ROUTED_SIZES = _W4A16_ALLOWED_ROUTED_SIZES

_PACK_FACTOR = 8

_STAGES = 4


def _w4a16_small_m_occupancy() -> int:
    """Resolve the W4A16 small-M schedule: one CTA/four stages or two/three."""
    value = os.environ.get("B12X_W4A16_SMALL_M_OCCUPANCY", "1")
    if value not in ("1", "2"):
        raise ValueError("B12X_W4A16_SMALL_M_OCCUPANCY must be 1 or 2")
    return int(value)


def _resolve_trellis_small_m_occupancy(
    *,
    weight_layout: str,
    small_m_occupancy: int | None,
    intermediate_hadamard: bool,
    fc1_trellis_pair_kind: str | None,
    fc2_trellis_pair_kind: str | None,
    trellis_decode_table: str,
    default_from_env: bool = False,
) -> int | None:
    """Validate and resolve ``small_m_occupancy`` for ``trellis_t256`` MoE launches."""
    if weight_layout != "trellis_t256":
        if small_m_occupancy is None and default_from_env:
            return _w4a16_small_m_occupancy()
        return small_m_occupancy
    trellis_double_occ_allowed = (
        not bool(intermediate_hadamard)
        and fc1_trellis_pair_kind is None
        and fc2_trellis_pair_kind is None
        and trellis_decode_table != "full"
    )
    if small_m_occupancy is None:
        if not trellis_double_occ_allowed:
            return 1
        return _w4a16_small_m_occupancy() if default_from_env else None
    if int(small_m_occupancy) == 2 and not trellis_double_occ_allowed:
        raise ValueError(
            "small_m_occupancy=2 is only supported for uniform trellis_t256 "
            "without intermediate_hadamard, pair extents, or full decode tables"
        )
    return small_m_occupancy


def _w4a16_small_m_double_occupancy(
    *,
    weight_layout: str,
    scale_format: str,
    uses_m_block_8: bool,
    small_m_occupancy: int | None = None,
    dense_route_fast_path: bool = False,
) -> bool:
    """Whether a small-M plan runs two CTAs per SM with three stages: opted in,
    not dense-routed, and packed NVFP4 (E4M3 K16) or native Trellis (E4M3 K32) weights."""
    if dense_route_fast_path:
        return False
    supported_layout = (weight_layout == "packed" and scale_format == "e4m3_k16") or (
        weight_layout == "trellis_t256" and scale_format == "e4m3_k32"
    )
    return (
        uses_m_block_8
        and supported_layout
        and (
            _w4a16_small_m_occupancy()
            if small_m_occupancy is None
            else small_m_occupancy
        )
        == 2
    )


def _w4a16_small_m_splitk_enabled() -> bool:
    """Experimental small-M split-K schedule toggle.  NOT yet correct.

    The m8 TC-decode schedule normally assigns one whole-K mn-tile per CTA
    when the grid is larger than the tile count, idling the remaining CTAs.
    That is the right call for cheap decoders (MCG/MUL1), where the stripe
    split-K finalize costs more than it recovers, but it leaves ~5/6 of the
    GPU idle through the FC1 phase of expensive decoders: at TP12 decode
    the lookup-table codebook path drops from 210.5/263.7 us to 81.5/99.9 us
    (P33/P24) under this flag, and MCG from 54.8/58.9 us to 34.4/38.5 us.

    Pair-rate correctness under the stripe partition requires the decode
    and pair window loads to see ABSOLUTE k-tile indices
    (``reduce_k_tile + tile_idx``); the pipelines' ``tile_idx`` is
    slice-local and only the staging bases carry the slice offset.  The
    K-axis K2/K4 boundary (``logical_k16 < 8``) mis-selects rates on every
    mid-column slice otherwise (P33 is rate-uniform and immune).  Fixed and
    validated: the full pair reference suite passes with this flag on and
    off.  The flag participates in every affected kernel cache key.
    """

    return os.environ.get("B12X_W4A16_SMALL_M_SPLITK", "0") == "1"


def _lut_e4m3_smem_enabled() -> bool:
    """Stage the 4 KiB ``lut_e4m3`` value table once per fused CTA.

    The dynamic switch exists to compare the staged table against the direct
    L1/L2 path under an otherwise identical compiled split-K schedule.
    """

    return os.environ.get("B12X_LUT_E4M3_SMEM", "1") == "1"


_E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT = 64

_DEVICE_MAX_REG_BYTES = 256 * 1024

_DEFAULT_MAX_SHARED_MEM = 101_376

_DEFAULT_SHARED_MEM_PER_SM = 102_400

# Shared memory the driver reserves per resident CTA.
_CTA_RESERVED_SHARED_MEM = 1024


def _resident_cta_shared_bytes(shared_bytes: int) -> int:
    """Shared memory one resident CTA occupies: its 1 KiB-aligned allocation and the reservation."""
    return _covering_count(int(shared_bytes), 1024) * 1024 + _CTA_RESERVED_SHARED_MEM


def _device_shared_mem_per_sm() -> int:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return int(
            getattr(
                props, "shared_memory_per_multiprocessor", _DEFAULT_SHARED_MEM_PER_SM
            )
        )
    return _DEFAULT_SHARED_MEM_PER_SM


def _cooperative_smem_carveout(
    *, blocks_per_sm: int, shared_bytes: int, shared_mem_per_sm: int
) -> int:
    """Preferred shared-memory carveout (percent) that admits ``blocks_per_sm`` CTAs.

    CUTLASS derives the automatic carveout from the CTAs' dynamic shared
    memory alone, without the per-CTA reservation: two CTAs of just under
    32 KiB get a 64 KiB carveout they do not fit in, and the cooperative
    launch is rejected (CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE). Wherever
    the automatic carveout admits the CTAs this selects the same carveout
    size, since the driver rounds a preference up to a supported size.
    """
    needed = int(blocks_per_sm) * _resident_cta_shared_bytes(shared_bytes)
    return min(100, _covering_count(100 * needed, int(shared_mem_per_sm)))


_SCALAR_ACC_FRAGMENT_WIDTH = 1

_WEIGHT_LAYOUTS = {
    "packed",
    "modelopt",
    "trellis_t256",
    "iq2_xs",
    "iq2_xxs",
    "q8_0",
    "nrv1",
    "nrv2",
}
_COMPACT_BLOCK_LAYOUTS = (*BLOCK_CODECS, "nrv1", "nrv2")

_MODEL_OPT_W13_LAYOUTS = {"w13", "w31"}

_TRELLIS256_W13_LAYOUTS = {"packed", "trellis_t256_proj"}

# Native t256 tiles contain 256 tail-biting codes at one compile-time
# bitrate. Storage is [8*half_bits] int16 == [4*half_bits] uint32 per tile.
_TRELLIS256_BITS = TRELLIS256_BITS

# ``procedural_npk`` is the TrellisMX release law. It decodes through the
# released E4M3 alphabet (the same law as ``mcg`` plus the alpha-2 compander,
# quantized to E4M3) and, unlike every other W4A16 codebook, the released
# container also carries a UE8M0/K32 weight-scale plane. The W4A16 decode
# widens the E4M3 codes to fp16 and applies that plane per K32 block
# (``TRELLIS256_BLOCK_SCALE_CODEBOOKS``); the other ids keep their existing
# no-block-scale arithmetic.
_TRELLIS256_CODEBOOKS = {MCG, MUL1, LUT_E4M3, LUT_FP16, PROCEDURAL_NPK}

#: Codebooks whose released weights carry a UE8M0/K32 block-scale plane.
TRELLIS256_BLOCK_SCALE_CODEBOOKS = frozenset({PROCEDURAL_NPK})

_LUT_E4M3_VALUE_TABLE_ENTRIES = 1 << 12

_LUT_E4M3_SMEM_REGION_BYTES = _LUT_E4M3_VALUE_TABLE_ENTRIES

_NRV2_ROWS_SCALE_FORMAT = "nrv2_r128"
_NRV2_ROWS_SLOT_BYTES = 128

_SCALE_FORMATS = {
    "e4m3_k16": "e4m3_k16",
    "e8m0_k32": "e8m0_k32",
    "e4m3_k32": "e4m3_k32",
    "iq2_xs": "iq2_xs",
    "iq2_xxs": "iq2_xxs",
    "q8_0": "q8_0",
    "nrv1_g128": "nrv1_g128",
    **{f"nrv2_g{g}": f"nrv2_g{g}" for g in (16, 32, 64, 128)},
    # Row-major A4 planes ([E,N,K/16] seeds, [E,N,K/128] scales) read in place.
    _NRV2_ROWS_SCALE_FORMAT: _NRV2_ROWS_SCALE_FORMAT,
}

_E8M0_K32_FP16_GLOBAL_COMPENSATION = float(2.0**7)

# BF16 E8M0 path: FP4 unpack (2^-126) x scale materialized as 2^(e + 71 - 127)
# gives true_weight * 2^-55 in the MMA; the epilogue restores 2^55.  Keep in
# sync with the bias in intrinsics.packed_dequant_e8m0x4_to_bfloat2x2 and
# _E8M0_K32_BF16_MAX_SCALE_BYTE (= 254 - 71) in prepare.py / reference.py.
_E8M0_K32_BF16_SCALE_BIAS = 71
_E8M0_K32_BF16_GLOBAL_COMPENSATION = float(2.0 ** (126 - _E8M0_K32_BF16_SCALE_BIAS))

# Router-weight precision of the top-k combine.  By default FC2 multiplies each
# routed row by its router weight in the epilogue *after* the BF16 store
# (weight rounded to BF16, product rounded to BF16).  With
# B12X_W4A16_FP32_TOPK_WEIGHTS=1, FC2 stores the unweighted BF16 expert output
# and the top-k sum applies the FP32 router weight in its FP32 accumulation:
# out = bf16(sum_k w_k * bf16(y_k)), the reference MoE combine (for example
# HF ``index_add_(expert_output * w)`` into an FP32 buffer, one final cast).
_FP32_TOPK_WEIGHTS = os.environ.get("B12X_W4A16_FP32_TOPK_WEIGHTS", "0") == "1"

_MAX_DIRECT_TOPK_ROUTE_M = 6

_W4A16_SMALL_M_DIRECT_MAX_M = 8

_TOPK_SUM_PREFILL_MIN_M = 128

_TOPK_SUM_PREFILL_VEC8_TILES_H = 2

_FC2_DIRECT_MIN_EXPERT_CAPACITY = 1024

_TC_DECODE_PACK_COLLIDING_PAIRS = 3

_TC_DECODE_PACK_SM_COVERAGE_CAP = 64

_TC_DECODE_PACK_SM_COVERAGE_NUMERATOR = 7

_TC_DECODE_PACK_SM_COVERAGE_DENOMINATOR = 8


@dsl_user_op
def _pack_f32x2_to_bf16x2_rn(
    x0: cutlass.Float32, x1: cutlass.Float32, *, loc=None, ip=None
) -> Uint32:
    """Pack two float32 values as bf16x2 (x0 in the low half), RN, unsaturated."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(x0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(x1).ir_value(loc=loc, ip=ip),
            ],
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
def _pack_modelopt_words(
    a0: Uint32,
    a1: Uint32,
    b0: Uint32,
    b1: Uint32,
    byte_index: Uint32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [value.ir_value(loc=loc, ip=ip) for value in (a0, a1, b0, b1, byte_index)],
            """
        {
            .reg .b32 sel, a, b, q, t, u;
            mad.lo.u32 sel, $5, 17, 64;
            prmt.b32 a, $1, $2, sel;
            prmt.b32 b, $3, $4, sel;
            prmt.b32 q, a, b, 0x5410;
            shr.u32 t, q, 4;
            xor.b32 t, t, q;
            and.b32 t, t, 0x00f000f0;
            shl.b32 u, t, 4;
            xor.b32 q, q, t;
            xor.b32 q, q, u;
            prmt.b32 $0, q, q, 0x3120;
        }
        """,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _dequant_native_fp4_word(
    packed: Uint32,
    is_fp16: cutlass.Constexpr[bool],
    *,
    loc=None,
    ip=None,
):
    dtype = "f16" if is_fp16 else "bf16"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [packed.ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 h0, h1, h2, h3, tmp;
            .reg .b8 q0, q1, q2, q3;
            cvt.u8.u32 q0, $4;
            shr.u32 tmp, $4, 8;
            cvt.u8.u32 q1, tmp;
            shr.u32 tmp, $4, 16;
            cvt.u8.u32 q2, tmp;
            shr.u32 tmp, $4, 24;
            cvt.u8.u32 q3, tmp;
        """
        + "\n".join(f"cvt.rn.{dtype}x2.e2m1x2 h{i}, q{i};" for i in range(4))
        + """
            prmt.b32 $0, h0, h2, 0x5410;
            prmt.b32 $1, h0, h2, 0x7632;
            prmt.b32 $2, h1, h3, 0x5410;
            prmt.b32 $3, h1, h3, 0x7632;
        }
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _gather_native_scale_bytes(
    a: Uint32, b: Uint32, c: Uint32, d: Uint32, byte: Uint32, *, loc=None, ip=None
):
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [v.ir_value(loc=loc, ip=ip) for v in (a, b, c, d, byte)],
            """
        {
            .reg .b32 selector, lo, hi;
            mad.lo.u32 selector, $5, 17, 64;
            prmt.b32 lo, $1, $2, selector;
            prmt.b32 hi, $3, $4, selector;
            prmt.b32 $0, lo, hi, 0x5410;
        }
        """,
            "=r,r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _trellis256_execution_lut(
    device: torch.device | str, codebook: str, *, direct_lut: bool = False
) -> torch.Tensor:
    if codebook == LUT_FP16:
        return lut_fp16_segment_table(device)
    if direct_lut:
        return lut_e4m3_direct_table(device)
    return lut_e4m3_value_table(device)


# TC-decode runs on the packed W4A16 object and folds the top-k sum into the FC2
# store epilogue. It is available across the small-M direct-topk range; the
# planner switches to expert-packed routing when route reuse amortizes packing.
# _TC_DECODE_M is retained for callers and tests that enumerate the range.
_TC_DECODE_MAX_M = _W4A16_SMALL_M_DIRECT_MAX_M

_TC_DECODE_M = tuple(range(1, _TC_DECODE_MAX_M + 1))


def _w4a16_tc_decode_preferred(
    *,
    m: int,
    topk: int,
    num_experts: int,
    sms: int,
) -> bool:
    """Choose direct TC-decode until expert packing has useful reuse.

    With ``r`` uniformly distributed routes over ``E`` experts, the birthday
    approximation predicts ``r * (r - 1) / (2 * E)`` colliding route pairs.
    Route packing starts to amortize its histogram/sort and separate top-k sum
    once it predicts several reusable expert rows and enough routed rows to
    cover the machine. The coverage proxy saturates because every routed row
    fans out into multiple FC tiles.
    """

    m = int(m)
    topk = int(topk)
    num_experts = max(int(num_experts), 1)
    sms = max(int(sms), 1)
    if m < 1 or m > _TC_DECODE_MAX_M:
        return False
    routed_rows = m * topk
    coverage_sms = min(sms, _TC_DECODE_PACK_SM_COVERAGE_CAP)
    pack_has_reuse = (
        routed_rows * _TC_DECODE_PACK_SM_COVERAGE_DENOMINATOR
        >= coverage_sms * _TC_DECODE_PACK_SM_COVERAGE_NUMERATOR
        and routed_rows * (routed_rows - 1)
        >= 2 * _TC_DECODE_PACK_COLLIDING_PAIRS * num_experts
    )
    return not pack_has_reuse


@dsl_user_op
def _materialize_w4a16_topk_route_f32(value, *, loc=None, ip=None):
    """Keep the BF16-to-F32 conversion outside the unrolled reduction add.

    NVVM 23 otherwise folds the conversion into ``add.rn.f32.bf16``.  On
    SM120, ptxas assigns the six live BF16 sources to a sparse register span
    for that instruction sequence, increasing this kernel from 15 to 18 GPRs.
    The identity ``mov.b32`` is an opaque precision/lifetime boundary in NVVM;
    ptxas removes it and emits the spill-free 15-GPR CVT/FADD sequence.
    """
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _m_specialization_key(size_m: int) -> int:
    """M bucket for branches that genuinely specialize on token count."""
    return 1 if int(size_m) == 1 else 0


def _fake_m_for_specialization(size_m: int) -> int:
    return 1 if _m_specialization_key(size_m) == 1 else 2


# The W4A16 launch model chooses blocks/SM from static resource usage
# for each specialization. Most entries are measured from the local SM121 JIT
# output; conservative caps keep supported intermediate route tiles launchable
# when their exact count cannot change the resulting occupancy.
_W4A16_REGS_SM121 = {
    (256, 1, 8, 8, True): 118,
    (256, 1, 16, 4, True): 118,
    (256, 1, 16, 8, True): 118,
    (256, 1, 32, 2, True): 118,
    (128, 1, 4, 8, True): 118,
    (128, 1, 8, 4, True): 120,
    # K32 FC2 tile of intermediate sizes 32 mod 64 (2048/TP6 = 352): one warp
    # row of four 64-column warps, the per-warp work of the N64/K128 tile.
    (128, 1, 16, 2, True): 128,
    (256, 1, 8, 8, False): 158,
    # The wide-N single-route tile is already above the one-CTA/SM register
    # threshold in the narrower N=128 schedule. The architectural cap keeps
    # the same launch contract until this specialization is measured directly.
    (256, 1, 16, 4, False): 255,
    (128, 1, 4, 8, False): 154,
    (128, 1, 8, 4, False): 143,
    (128, 1, 16, 2, False): 160,
    (128, 2, 16, 2, False): 220,
    (128, 3, 16, 2, False): 255,
    (128, 4, 16, 2, False): 255,
    (256, 2, 16, 4, False): 212,
    (128, 2, 4, 8, False): 215,
    (128, 2, 8, 4, False): 214,
    # Measured from the spill-free mixed-Trellis block-32 prefill kernel.
    # FC2 keeps the paired-M8 schedule qualified by mixed_trellis.py.
    (256, 2, 8, 8, False): 175,
    (256, 3, 16, 4, False): 249,
    # Block-48 is already above the one-CTA/SM register threshold at block-32.
    # Use the architectural cap until it has its own measured resource entry;
    # both values produce the same one-CTA/SM launch contract.
    (256, 3, 8, 8, False): 255,
    (128, 3, 4, 8, False): 249,
    (128, 3, 8, 4, False): 250,
    (256, 4, 16, 4, False): 255,
    # Measured by the mixed-Trellis block-64 qualification gate. This is the
    # stock one-grid prefill tile geometry (N=128, K=128) with four 16-row
    # route blocks per CTA. Keeping the measured entry permits block-64
    # routing without changing the K3/K4 accumulation geometry.
    (256, 4, 8, 8, False): 255,
    (128, 4, 4, 8, False): 255,
    (128, 4, 8, 4, False): 255,
}

# Unmeasured specializations fall back to the packed table (a conservative
# upper bound).
_SMALL_BATCH_TILE_CONFIGS = (
    (128, 128, 256),
    (64, 128, 128),
    (128, 64, 128),
)

_LARGE_BATCH_TILE_CONFIGS = (
    (64, 256, 256),
    (64, 128, 128),
    (128, 64, 128),
)

# Packed NVFP4 shards whose K is 32 mod 64 (FC2 of 2048/TP6 = 352 channels)
# have no dividing K64/K128 tile. They fall back to whole K32 stages; the
# 128-thread tile pairs with the N64/K128 FC1 tile of the same shard.
_K32_FALLBACK_TILE_CONFIGS = ((32, 256, 128),)


def _covering_count(total: int, quantum: int) -> int:
    return (total + quantum - 1) // quantum


def _e8m0_logical_tail_scale_n(size_n: int) -> int:
    return (
        (int(size_n) + _E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT - 1)
        // _E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT
    ) * _E8M0_LOGICAL_TAIL_SCALE_N_ALIGNMENT


def _normalize_swiglu_limit(swiglu_limit: float | None) -> float | None:
    return normalize_swiglu_limit_for_activation("silu", swiglu_limit)


def _normalize_activation_swiglu_params(
    activation: str,
    swiglu_limit: float | None,
    swiglu_alpha: float | None,
    swiglu_beta: float | None,
) -> tuple[float | None, float, float]:
    activation = normalize_moe_activation(activation)
    return (
        normalize_swiglu_limit_for_activation(activation, swiglu_limit),
        normalize_swiglu_alpha_for_activation(activation, swiglu_alpha),
        normalize_swiglu_beta_for_activation(activation, swiglu_beta),
    )


def _w4a16_num_regs(
    *,
    cta_threads: int,
    cta_m_blocks: int,
    cta_n_blocks: int,
    cta_k_blocks: int,
    uses_m_block_8: bool,
    weight_layout: str = "packed",
    scale_format: str = "e4m3_k16",
    pipeline_stages: int | None = None,
) -> int:
    key = (
        int(cta_threads),
        int(cta_m_blocks),
        int(cta_n_blocks),
        int(cta_k_blocks),
        bool(uses_m_block_8),
    )
    if weight_layout in ("nrv1", "nrv2"):
        # GB10 G128 M1/M8 kernels use 96-102 registers with two stages, and
        # NRV1 fits within 128 registers at three stages as well.
        if key == (256, 1, 8, 8, True) and (
            pipeline_stages in (None, 2)
            or (weight_layout == "nrv1" and pipeline_stages == 3)
        ):
            return 128
        # Small-M NRV1/NRV2 decode compiles within 128 registers/thread
        # with zero spills, supporting 3-4 resident blocks/SM on GB10.
        if key == (128, 1, 4, 8, True) and pipeline_stages in (None, 2, 3, 4, 5):
            return 128
        return 255
    if weight_layout in _COMPACT_BLOCK_LAYOUTS:
        if uses_m_block_8 and (
            cta_threads == 256 or (cta_n_blocks == 4 and cta_k_blocks == 8)
        ):
            return 128
        return 255
    try:
        return _W4A16_REGS_SM121[key]
    except KeyError as exc:
        raise ValueError(
            f"missing W4A16 register count for NVFP4 BF16 specialization {key}"
        ) from exc


def _iq2_xs_stage_bytes(tile_k: int, tile_n: int, codec: str = "iq2_xs") -> int:
    return (
        tile_k * tile_n // block_codec(codec).pack_factor
        + _covering_count(tile_k, block_codec(codec).block_weights) * tile_n * 2
        + tile_k // 32 * tile_n * (block_codec(codec).subscale_bytes // 8)
    )


def _w4a16_pipeline_stages(
    *,
    weight_layout: str,
    tile_n: int,
    tile_k: int,
    uses_m_block_8: bool,
    pipeline_stages: int | None = None,
    scale_format: str = "e4m3_k16",
    small_m_occupancy: int | None = None,
    dense_route_fast_path: bool = False,
) -> int:
    if pipeline_stages is not None:
        if type(pipeline_stages) is not int or pipeline_stages not in (2, 3, 4, 5):
            raise ValueError("W4A16 pipeline_stages must be 2, 3, 4 or 5")
        return pipeline_stages
    if weight_layout == "nrv1" and tile_n == 128 and tile_k == 128:
        return 3
    if weight_layout in _COMPACT_BLOCK_LAYOUTS and tile_n == 128 and tile_k == 128:
        return 2
    if (
        weight_layout in _COMPACT_BLOCK_LAYOUTS
        and uses_m_block_8
        and tile_n == 64
        and tile_k == 128
    ):
        return 3
    if _w4a16_small_m_double_occupancy(
        weight_layout=weight_layout,
        scale_format=scale_format,
        uses_m_block_8=uses_m_block_8,
        small_m_occupancy=small_m_occupancy,
        dense_route_fast_path=dense_route_fast_path,
    ):
        # Three stages leave room for two resident CTAs per SM.
        return 3
    return _STAGES


def _reduction_shared_bytes(tile_n: int, tile_k: int, uses_m_block_8: bool) -> int:
    """Extent of the FP32 stores in the CTA partial reduction.

    M8 uses four vec4 stores with a two-vector stride; larger M uses eight
    contiguous vec4 stores. The K128 first pass also uses a second row eight
    strides away. This is larger than the dense BF16 output tile and may
    extend into the dead activation staging region.
    It must never overlap a codec LUT appended after the GEMM's shared region.
    """
    reduction_rows = int(tile_k) // 64
    if reduction_rows == 0:
        return 0
    vectors = (7 if uses_m_block_8 else 8) + (8 if reduction_rows == 2 else 0)
    return (int(tile_n) // 2) * vectors * 16


def _shared_memory_footprint(
    *,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    uses_m_block_8: bool = False,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
    problem_k: int = 0,
    dense_route_fast_path: bool = False,
) -> int:
    cta_m = int(cta_m_blocks) * 16
    cta_n = int(tile_n)
    cta_k = int(tile_k)
    stages = _w4a16_pipeline_stages(
        weight_layout=weight_layout,
        tile_n=cta_n,
        tile_k=cta_k,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        scale_format=scale_format,
        small_m_occupancy=small_m_occupancy,
        dense_route_fast_path=dense_route_fast_path,
    )
    activation_rows = (
        8
        if uses_m_block_8 and (stages == 3 or weight_layout in ("nrv1", "nrv2"))
        else cta_m
    )
    sh_block_meta_size = activation_rows * 16
    sh_a_size = stages * (activation_rows * cta_k) * 2
    staged_weight_bits = int(weight_bits)
    sh_b_size = stages * (cta_k * cta_n * staged_weight_bits // 8)
    if weight_layout == "nrv1":
        sh_b_size = stages * _nrv1_stage_bytes(cta_k, cta_n, scale_format)
    elif weight_layout == "nrv2":
        if scale_format == _NRV2_ROWS_SCALE_FORMAT:
            sh_b_size = _nrv2_rows_smem_bytes(cta_k, cta_n, problem_k)
        else:
            sh_b_size = stages * _nrv2_stage_bytes(cta_k, cta_n, scale_format)
    elif weight_layout in BLOCK_CODECS:
        sh_b_size = stages * _iq2_xs_stage_bytes(cta_k, cta_n, weight_layout)
    sh_red_size = cta_m * (cta_n + 8) * 2
    sh_bias_size = cta_n * 2
    tmp_size = min(sh_b_size, sh_red_size) + sh_bias_size
    tmp_size = max(max(sh_b_size, sh_red_size), tmp_size)
    sh_s_size = 0
    if weight_layout not in _COMPACT_BLOCK_LAYOUTS:
        sh_s_size = (
            _covering_count(cta_k, _scale_group_size(scale_format)) * cta_n * 2 * stages
        )
    lut_size = (
        block_codec(weight_layout).lut_bytes(selectors=True)
        if weight_layout in BLOCK_CODECS
        else 0
    )
    gemm_size = tmp_size + sh_a_size + sh_s_size + sh_block_meta_size
    route_rows = 8 if uses_m_block_8 else cta_m
    gemm_size = max(
        gemm_size,
        route_rows * 16 + _reduction_shared_bytes(cta_n, cta_k, uses_m_block_8),
    )
    return gemm_size + lut_size


def _determine_blocks_per_sm(
    *,
    problem_m: int,
    problem_n: int,
    top_k: int,
    cta_threads: int,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    uses_m_block_8: bool,
    sms: int,
    max_shared_mem: int,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
    problem_k: int = 0,
    dense_route_fast_path: bool = False,
) -> int:
    num_regs = _w4a16_num_regs(
        cta_threads=cta_threads,
        cta_m_blocks=cta_m_blocks,
        cta_n_blocks=tile_n // 16,
        cta_k_blocks=tile_k // 16,
        uses_m_block_8=uses_m_block_8,
        weight_layout=weight_layout,
        scale_format=scale_format,
        pipeline_stages=pipeline_stages,
    )
    register_bytes = max(num_regs, 1) * int(cta_threads) * 4
    smem_bytes = _shared_memory_footprint(
        cta_m_blocks=cta_m_blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        scale_format=scale_format,
        weight_layout=weight_layout,
        weight_bits=weight_bits,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        small_m_occupancy=small_m_occupancy,
        problem_k=problem_k,
        dense_route_fast_path=dense_route_fast_path,
    )
    blocks_per_sm_limit = min(
        _DEVICE_MAX_REG_BYTES // register_bytes,
        int(max_shared_mem) // (smem_bytes + 1536),
    )
    if (
        os.environ.get("IP652_TRELLIS_BPS3", "0").strip() == "1"
        and weight_layout == "trellis_t256"
        and (int(max_shared_mem) // (smem_bytes + 1536)) >= 3
        and (
            (pipeline_stages == 2 and uses_m_block_8)
            or (pipeline_stages == 3 and tile_n == 64 and uses_m_block_8)
        )
    ):
        blocks_per_sm_limit = 3
    elif uses_m_block_8 and weight_layout == "modelopt" and scale_format == "e8m0_k32":
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 2), 1)
    elif uses_m_block_8 and weight_layout not in _COMPACT_BLOCK_LAYOUTS:
        # Small-M (moe_block_size==8) TC-decode is weight-bandwidth/overhead
        # bound, not parallelism bound (only m*top_k route-blocks of GEMM work).
        # The fused FC1->activation->FC2 path crosses several grid barriers whose
        # tid==0 atomic-counter increment serializes across all grid_x CTAs, so an
        # oversized grid pays barrier-atomic latency proportional to grid_x for no
        # extra GEMM throughput. Pin one persistent CTA per SM to minimize the
        # barrier participant count while still covering the machine for the
        # I_tp=1024 GEMMs. The split-K persistent loop is grid_x-agnostic, so this
        # is numerically identical. Narrow NVFP4 experts may opt into two
        # CTAs per SM (see _w4a16_small_m_occupancy).
        blocks_per_sm_limit = (
            min(blocks_per_sm_limit, 2)
            if _w4a16_small_m_double_occupancy(
                weight_layout=weight_layout,
                scale_format=scale_format,
                uses_m_block_8=uses_m_block_8,
                small_m_occupancy=small_m_occupancy,
                dense_route_fast_path=dense_route_fast_path,
            )
            else 1
        )
    elif uses_m_block_8:
        block_limit = 4 if tile_n == 64 and tile_k == 128 else 2
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, block_limit), 1)
    elif cta_m_blocks == 1:
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 4), 1)
    else:
        blocks_per_sm_limit = max(min(blocks_per_sm_limit, 2), 1)

    work_cta_count = (int(problem_n) // int(tile_n)) * int(problem_m) * int(top_k) * 4
    if (
        not (weight_layout in _COMPACT_BLOCK_LAYOUTS and uses_m_block_8)
        and work_cta_count < int(sms) * blocks_per_sm_limit
    ):
        blocks_per_sm_limit = max(work_cta_count // int(sms), 1)
    return int(blocks_per_sm_limit)


def _nrv2_tile_supported(tile_k: int, tile_n: int, scale_format: str) -> bool:
    return (int(tile_k), int(tile_n)) in ((128, 64), (128, 128), (64, 256))


def _nrv2_rows_seed_pool_bytes(tile_n: int) -> int:
    # Two alternating 128-byte-per-row seed slots shared across all pipeline stages.
    return 2 * _NRV2_ROWS_SLOT_BYTES * int(tile_n)


def _nrv2_rows_scale_bytes(tile_k: int, tile_n: int, problem_k: int = 0) -> int:
    # Full [tile_n, K/128] scale slice for one output N tile, staged once per mn-tile.
    scale_groups = max(int(problem_k), int(tile_k)) // 128
    return int(tile_n) * scale_groups


def _nrv2_rows_smem_bytes(tile_k: int, tile_n: int, problem_k: int = 0) -> int:
    return _nrv2_rows_seed_pool_bytes(tile_n) + _nrv2_rows_scale_bytes(
        tile_k, tile_n, problem_k
    )


def _nrv1_stage_bytes(tile_k: int, tile_n: int, scale_format: str) -> int:
    groups = _covering_count(int(tile_k), _scale_group_size(scale_format))
    return int(tile_k) * int(tile_n) // 8 + groups * int(tile_n)


def _nrv2_stage_bytes(tile_k: int, tile_n: int, scale_format: str) -> int:
    groups = _covering_count(int(tile_k), _scale_group_size(scale_format))
    if scale_format == _NRV2_ROWS_SCALE_FORMAT:
        return 0
    return int(tile_k) * int(tile_n) // 4 + groups * int(tile_n)


def _candidate_tile_fits(
    *,
    problem_n: int,
    problem_k: int,
    cta_m_blocks: int,
    tile_n: int,
    tile_k: int,
    cta_threads: int,
    max_shared_mem: int,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    allow_logical_tail: bool = False,
    allow_qualified_fc2_tile: bool = False,
    allow_k32_tile: bool = False,
    uses_m_block_8: bool = False,
    pipeline_stages: int | None = None,
    small_m_occupancy: int | None = None,
    dense_route_fast_path: bool = False,
) -> bool:
    if int(tile_k) == -1 or int(tile_n) == -1 or int(cta_threads) == -1:
        return False
    if weight_layout in _COMPACT_BLOCK_LAYOUTS and int(tile_k) > 128:
        return False
    if weight_layout in ("nrv1", "nrv2") and not _nrv2_tile_supported(
        tile_k, tile_n, scale_format
    ):
        return False
    scale_group_size = _scale_group_size(scale_format)
    exact_n = int(problem_n) % int(tile_n) == 0
    exact_k = int(problem_k) % int(tile_k) == 0
    exact_scale_k = int(problem_k) % scale_group_size == 0
    if not allow_logical_tail:
        if not exact_n or not exact_k:
            return False
        if not exact_scale_k or (
            int(tile_k) % scale_group_size != 0
            and weight_layout not in ("nrv1", "nrv2")
        ):
            return False
    elif (
        _normalize_scale_format(scale_format) != "e8m0_k32"
        or int(problem_n) % 16 != 0
        or int(problem_k) % 8 != 0
        or int(tile_n) % 16 != 0
        or int(tile_k) % scale_group_size != 0
    ):
        return False
    # The FC2 wave-balanced decode schedule uses one qualified 32x512 tile.
    # Keep the generic tile floor while allowing that exact geometry to pass
    # through the explicit-pin path used by the Torch custom-op boundary.
    wide_n_fc2_tile = (
        allow_qualified_fc2_tile
        and int(tile_k) == 32
        and int(tile_n) == 512
        and int(cta_threads) == 256
    )
    # Packed NVFP4 K that is 32 mod 64 has no dividing K64 tile; whole K32
    # stages with two K16 steps per warp (N = 2 x cta_threads) cover it.
    k32_tile = (
        allow_k32_tile
        and weight_layout == "packed"
        and _normalize_scale_format(scale_format) == "e4m3_k16"
        and int(tile_k) == 32
        and int(problem_k) % 64 == 32
        and int(tile_n) == 2 * int(cta_threads)
    )
    if (
        int(tile_n) < 64
        or int(cta_threads) < 128
        or (int(tile_k) < 64 and not (wide_n_fc2_tile or k32_tile))
    ):
        return False
    smem_bytes = _shared_memory_footprint(
        cta_m_blocks=cta_m_blocks,
        tile_n=tile_n,
        tile_k=tile_k,
        scale_format=scale_format,
        weight_layout=weight_layout,
        weight_bits=weight_bits,
        uses_m_block_8=uses_m_block_8,
        pipeline_stages=pipeline_stages,
        small_m_occupancy=small_m_occupancy,
        problem_k=problem_k,
        dense_route_fast_path=dense_route_fast_path,
    )
    return smem_bytes <= int(max_shared_mem)


def _select_tile_config(
    *,
    problem_m: int,
    problem_n: int,
    problem_k: int,
    top_k: int,
    moe_block_size: int,
    sms: int,
    max_shared_mem: int,
    required_cta_threads: int | None = None,
    scale_format: str = "e4m3_k16",
    weight_layout: str = "packed",
    weight_bits: int = 4,
    allow_logical_tail: bool = False,
    small_m_occupancy: int | None = None,
    dense_route_fast_path: bool = False,
) -> tuple[int, int, int, int]:
    cta_m_blocks = _covering_count(moe_block_size, 16)
    uses_m_block_8 = moe_block_size == 8
    configs = (
        _LARGE_BATCH_TILE_CONFIGS if cta_m_blocks > 1 else _SMALL_BATCH_TILE_CONFIGS
    )
    best_occupancy = 0
    best_tile_config: tuple[int, int, int, int] | None = None
    candidates = tuple((config, False) for config in configs)
    if (
        weight_layout == "packed"
        and not allow_logical_tail
        and int(problem_k) % 64 == 32
    ):
        candidates += tuple((config, True) for config in _K32_FALLBACK_TILE_CONFIGS)
    for (tile_k, tile_n, cta_threads), k32_fallback in candidates:
        if required_cta_threads is not None and int(cta_threads) != int(
            required_cta_threads
        ):
            continue
        if not _candidate_tile_fits(
            problem_n=problem_n,
            problem_k=problem_k,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            cta_threads=cta_threads,
            max_shared_mem=int(max_shared_mem) - 512,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            allow_logical_tail=allow_logical_tail,
            small_m_occupancy=small_m_occupancy,
            allow_k32_tile=k32_fallback,
            dense_route_fast_path=dense_route_fast_path,
        ):
            continue
        occupancy_problem_n = (
            _covering_count(int(problem_n), int(tile_n)) * int(tile_n)
            if allow_logical_tail
            else int(problem_n)
        )
        blocks_per_sm_limit = _determine_blocks_per_sm(
            problem_m=problem_m,
            problem_n=occupancy_problem_n,
            top_k=top_k,
            cta_threads=cta_threads,
            cta_m_blocks=cta_m_blocks,
            tile_n=tile_n,
            tile_k=tile_k,
            uses_m_block_8=uses_m_block_8,
            sms=sms,
            max_shared_mem=max_shared_mem,
            scale_format=scale_format,
            weight_layout=weight_layout,
            weight_bits=weight_bits,
            small_m_occupancy=small_m_occupancy,
            problem_k=problem_k,
            dense_route_fast_path=dense_route_fast_path,
        )
        occupancy = blocks_per_sm_limit * (
            cta_threads if weight_layout in _COMPACT_BLOCK_LAYOUTS else 1
        )
        if occupancy > best_occupancy:
            best_occupancy = occupancy
            best_tile_config = (tile_k, tile_n, cta_threads, blocks_per_sm_limit)
    if best_tile_config is None:
        cta_thread_msg = (
            ""
            if required_cta_threads is None
            else f", required_cta_threads={required_cta_threads}"
        )
        raise ValueError(
            "no valid W4A16 tile config for "
            f"M/N/K={problem_m}/{problem_n}/{problem_k}, moe_block_size={moe_block_size}"
            f"{cta_thread_msg}"
        )
    return best_tile_config


def _normalize_element_dtype(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "bf16"
    if dtype == torch.float16:
        return "fp16"
    raise TypeError(f"unsupported W4A16 activation dtype {dtype}")


def _normalize_scale_format(scale_format: str) -> str:
    try:
        return _SCALE_FORMATS[scale_format.lower()]
    except KeyError as exc:
        raise ValueError(
            "scale_format must be one of 'e4m3_k16', 'e8m0_k32', "
            "'e4m3_k32', or 'iq2_xs', "
            f"got {scale_format!r}"
        ) from exc


def _scale_group_size(scale_format: str) -> int:
    scale_format = _normalize_scale_format(scale_format)
    if scale_format == _NRV2_ROWS_SCALE_FORMAT:
        return 128
    if scale_format == "nrv1_g128":
        return 128
    if scale_format.startswith("nrv2_g"):
        return int(scale_format.removeprefix("nrv2_g"))
    return (
        32
        if scale_format
        in (
            "e8m0_k32",
            "e4m3_k32",
        )
        else 16
    )


def _scale_fake_int32_elements(
    *,
    num_experts: int,
    size_k: int,
    size_n: int,
    scale_format: str,
    allow_k_tail: bool = False,
    allow_n_tail: bool = False,
) -> int:
    group_size = _scale_group_size(scale_format)
    if int(size_n) % 16 != 0:
        raise ValueError(f"W4A16 {scale_format} scales require size_n divisible by 16")
    if int(size_k) % group_size != 0 and not allow_k_tail:
        raise ValueError(
            f"W4A16 {scale_format} scales require size_k divisible by {group_size}, "
            f"got {size_k}"
        )
    groups_k = (
        _covering_count(int(size_k), group_size)
        if allow_k_tail
        else int(size_k) // group_size
    )
    scale_size_n = (
        _e8m0_logical_tail_scale_n(int(size_n)) if allow_n_tail else int(size_n)
    )
    return int(num_experts) * groups_k * (scale_size_n // 4)


def _cutlass_element_dtype(element_dtype: str):
    if element_dtype == "bf16":
        return cutlass.BFloat16
    if element_dtype == "fp16":
        return cutlass.Float16
    raise ValueError(f"unsupported element_dtype {element_dtype!r}")


_TRELLIS256_FIXED_PAIR_BIT_SUMS: dict[str, int] = {
    "P24": 6,
    "P33": 6,
    "P43": 7,
    "P44": 8,
    "PDYNAMIC": 6,
}


def _trellis256_payload_byte_bounds(
    *,
    num_experts: int,
    size_k: int,
    size_n: int,
    trellis_bits: int | float,
    pair_kind: str | None = None,
) -> tuple[int, int, int]:
    """Return ``(min_bytes, max_bytes, step_bytes)`` for a trellis_t256 payload.

    Uniform and fixed-sum pair layouts (P24, P33, P43, P44, PDYNAMIC) return an
    exact byte size (``min_bytes == max_bytes``). Variable-rate P33_P43 pools
    return the tight per-expert range and step between all-P33 and all-P43.
    """

    experts = int(num_experts)
    k = int(size_k)
    n = int(size_n)
    if experts <= 0 or k <= 0 or k % 16 != 0 or n <= 0 or n % 16 != 0:
        raise ValueError(
            f"invalid trellis_t256 geometry: num_experts={experts}, size_k={k}, size_n={n}"
        )
    tiles_per_expert = (k // 16) * (n // 16)
    if pair_kind is None:
        exact = experts * tiles_per_expert * trellis_tile_u32(trellis_bits) * 4
        return exact, exact, exact
    norm_pair = str(pair_kind).upper()
    if norm_pair in _TRELLIS256_FIXED_PAIR_BIT_SUMS:
        bit_sum = _TRELLIS256_FIXED_PAIR_BIT_SUMS[norm_pair]
        exact = experts * tiles_per_expert * (4 * bit_sum) * 4
        return exact, exact, exact
    if norm_pair == "P33_P43":
        min_bytes = experts * tiles_per_expert * (4 * 6) * 4
        max_bytes = experts * tiles_per_expert * (4 * 7) * 4
        step_bytes = tiles_per_expert * 4 * 4
        return min_bytes, max_bytes, step_bytes
    raise ValueError(f"unsupported trellis pair kind {pair_kind!r}")


def _validate_trellis256_payload_u32(
    tensor: torch.Tensor,
    *,
    name: str,
    expected_bytes: int | None = None,
    min_bytes: int | None = None,
    max_bytes: int | None = None,
    step_bytes: int | None = None,
    expected_device: torch.device | None = None,
) -> torch.Tensor:
    """Validate contiguous 16-byte-aligned backing storage and return a 1D int32 view.

    Rejects non-contiguous/expanded views, non-32-bit element dtypes (such as
    ``int16`` views whose element count doubles the word count), pointers that
    are not 16-byte aligned for ``cp.async``, out-of-bounds storage spans, and
    byte sizes outside the declared uniform or paired payload contract.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if expected_device is not None and tensor.device != expected_device:
        raise ValueError(
            f"{name} must reside on {expected_device}, got {tensor.device}"
        )
    if tensor.dtype not in (torch.int32, torch.uint32):
        raise ValueError(
            f"{name} must have 32-bit integer dtype (int32/uint32), got {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    if nbytes % 4 != 0:
        raise ValueError(f"{name} byte size ({nbytes}) must be divisible by 4")
    if expected_bytes is not None:
        if nbytes != int(expected_bytes):
            raise ValueError(
                f"{name} byte size ({nbytes}B) does not match expected {int(expected_bytes)}B"
            )
    elif min_bytes is not None or max_bytes is not None:
        lo = 0 if min_bytes is None else int(min_bytes)
        hi = nbytes if max_bytes is None else int(max_bytes)
        if lo == hi:
            if nbytes != lo:
                raise ValueError(
                    f"{name} byte size ({nbytes}B) does not match expected {lo}B"
                )
        elif nbytes < lo or nbytes > hi:
            raise ValueError(
                f"{name} byte size ({nbytes}B) must be within [{lo}B, {hi}B]"
            )
        elif step_bytes is not None and int(step_bytes) > 0:
            if (nbytes - lo) % int(step_bytes) != 0:
                raise ValueError(
                    f"{name} byte size ({nbytes}B) does not align to pair step "
                    f"{int(step_bytes)}B from {lo}B"
                )
    if not tensor.is_meta:
        offset_bytes = int(tensor.storage_offset()) * int(tensor.element_size())
        storage_nbytes = int(tensor.untyped_storage().nbytes())
        if offset_bytes < 0 or offset_bytes + nbytes > storage_nbytes:
            raise ValueError(
                f"{name} backing storage ({storage_nbytes}B) cannot cover "
                f"[{offset_bytes}, {offset_bytes + nbytes})"
            )
        if nbytes > 0 and int(tensor.data_ptr()) % 16 != 0:
            raise ValueError(f"{name} data pointer must be 16-byte aligned")
    return tensor.reshape(-1).view(torch.int32)


def _normalize_row_rotation(value: object) -> int | None:
    if value is None:
        return None
    return _exact_trellis_int(value, name="trellis_weight_scale_row_rotation")


_COMPACT_SPAN_SECRET = os.urandom(32)


def _compact_span_tag(
    *,
    tensor_id: int,
    data_ptr: int,
    version: int,
    handle_id: int,
    acquire_id: int,
    exec_data_ptr: int,
    exec_version: int,
    required_bytes: int,
    num_experts: int,
    size_k: int,
    size_n: int,
    pair_kind: str,
    projection_major: bool,
    nonce: bytes,
) -> bytes:
    payload = (
        f"{tensor_id}:{data_ptr}:{version}:"
        f"{handle_id}:{acquire_id}:{exec_data_ptr}:{exec_version}:"
        f"{required_bytes}:{num_experts}:{size_k}:{size_n}:"
        f"{pair_kind}:{int(projection_major)}:"
    ).encode("ascii") + nonce
    return hashlib.blake2s(payload, key=_COMPACT_SPAN_SECRET).digest()


class _OpaqueCompactDescriptor:
    """Immutable opaque handle owning a private validated P33_P43 descriptor tensor."""

    __slots__ = ("_acquire", "_device")

    def __init__(
        self,
        exec_desc: torch.Tensor,
        *,
        expected_ptr: int,
        expected_version: int,
    ) -> None:
        object.__setattr__(self, "_device", exec_desc.device)

        def _acquire(stream_int: int) -> int:
            if (
                exec_desc.is_inference()
                or int(exec_desc.data_ptr()) != expected_ptr
                or int(exec_desc._version) != expected_version
            ):
                raise ValueError(
                    "compact span execution descriptor failed integrity verification"
                )
            _record_cuda_launch_stream(exec_desc, int(stream_int))
            return expected_ptr

        object.__setattr__(self, "_acquire", _acquire)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("_OpaqueCompactDescriptor is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("_OpaqueCompactDescriptor is immutable")

    @property
    def device(self) -> torch.device:
        return self._device

    def acquire_launch_ptr(self, stream_int: int) -> int:
        return self._acquire(int(stream_int))


@dataclass(frozen=True)
class TrellisCompactSpanBinding:
    """Authenticated compact P33_P43 descriptor span and geometry binding.

    Instances are minted only by ``_bind_p33_p43_descriptor_span`` after
    validating descriptor offsets, alignment, and payload requirements.
    Each binding owns an opaque ``_exec_handle`` that encapsulates the private
    unshared execution descriptor tensor without exposing a writable tensor
    attribute; its handle identity, storage pointer, and version are sealed
    into the per-process MAC tag alongside the caller-exposed tensor binding
    and launch geometry.
    """

    tensor_id: int
    data_ptr: int
    version: int
    required_bytes: int
    num_experts: int
    size_k: int
    size_n: int
    pair_kind: str
    projection_major: bool
    _exec_handle: _OpaqueCompactDescriptor = field(repr=False, compare=False)
    _exec_data_ptr: int = field(repr=False, compare=False)
    _exec_version: int = field(repr=False, compare=False)
    _nonce: bytes = field(repr=False, compare=False)
    _tag: bytes = field(repr=False, compare=False)


def _materialize_versioned_descriptor(modes: torch.Tensor) -> torch.Tensor:
    """Ensure compact pair-mode descriptors are version-tracked tensors."""

    if modes.is_inference():
        with torch.inference_mode(False):
            return modes.clone()
    return modes


def _trellis_pair_modes_binding(modes: torch.Tensor) -> tuple[int, int, int]:
    """Return an identity/storage/version token for a prepared pair-mode tensor."""

    if modes.is_inference():
        raise ValueError(
            "P33_P43 descriptor binding requires a version-tracked tensor "
            "materialized outside torch.inference_mode()"
        )
    return (id(modes), int(modes.data_ptr()), int(modes._version))


def _w4a16_stream_int_is_capturing(
    stream_int: int,
    *,
    device: torch.device,
    current_stream_handle: int | None = None,
) -> bool:
    """Observe capture on the current Torch stream or an explicit CUDA stream handle."""

    if device.type != "cuda":
        return False
    if torch.cuda.is_current_stream_capturing():
        return True
    import cuda.bindings.driver as cuda

    current_handle = (
        int(torch.cuda.current_stream(device).cuda_stream)
        if current_stream_handle is None
        else int(current_stream_handle)
    )
    selected_handle = int(stream_int)
    if selected_handle == current_handle:
        return False
    result, status = cuda.cuStreamIsCapturing(cuda.CUstream(selected_handle))
    if result == cuda.CUresult.CUDA_ERROR_STREAM_CAPTURE_IMPLICIT:
        return True
    if result != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuStreamIsCapturing failed for the selected W4A16 stream: {result}"
        )
    return int(status) != 0


@contextlib.contextmanager
def _w4a16_launch_stream_context(
    device: torch.device,
    stream_int: int | None,
):
    """Run CUDA tensor work on the selected launch stream handle when provided."""

    if device.type != "cuda" or stream_int is None:
        yield
        return
    target_stream = (
        torch.cuda.default_stream(device)
        if int(stream_int) == 0
        else torch.cuda.ExternalStream(int(stream_int), device=device)
    )
    with torch.cuda.stream(target_stream):
        yield


def _record_cuda_launch_stream(tensor: torch.Tensor, stream_int: int) -> None:
    """Record consumption of ``tensor`` on ``stream_int`` before passing its raw pointer."""

    if tensor.device.type != "cuda":
        return
    launch_stream = (
        torch.cuda.default_stream(tensor.device)
        if int(stream_int) == 0
        else torch.cuda.ExternalStream(int(stream_int), device=tensor.device)
    )
    tensor.record_stream(launch_stream)


def _p33_p43_descriptor_required_bytes(
    descriptors: torch.Tensor,
    *,
    num_experts: int,
    size_k: int,
    size_n: int,
    projection_major: bool,
    name: str,
    stream_int: int | None = None,
) -> int:
    """Compute the exact minimum payload byte span addressed by P33_P43 descriptors."""

    experts = int(num_experts)
    k = int(size_k)
    n = int(size_n)
    if (
        not isinstance(descriptors, torch.Tensor)
        or descriptors.dtype != torch.int64
        or not descriptors.is_contiguous()
        or tuple(descriptors.shape) != (experts,)
    ):
        raise ValueError(
            f"{name} must be contiguous int64[{experts}], got "
            f"{type(descriptors).__name__}"
            + (
                f" {descriptors.dtype}{tuple(descriptors.shape)}"
                if isinstance(descriptors, torch.Tensor)
                else ""
            )
        )
    if experts <= 0 or k <= 0 or k % 16 != 0 or n <= 0 or n % 16 != 0:
        raise ValueError(
            f"invalid P33_P43 geometry: num_experts={experts}, size_k={k}, size_n={n}"
        )
    if projection_major and n % 32 != 0:
        raise ValueError(f"projection-major P33_P43 requires size_n % 32 == 0, got {n}")
    plane_n = n // 2 if projection_major else n
    tiles_per_plane = (k // 16) * (plane_n // 16)
    with _w4a16_launch_stream_context(descriptors.device, stream_int):
        desc_values = descriptors.detach().to(device="cpu", non_blocking=False).tolist()
    max_end_u32 = 0
    for expert, desc in enumerate(desc_values):
        if desc < 0:
            raise ValueError(f"{name}[{expert}] must be non-negative, got {desc}")
        offset_u32 = desc >> 1
        if offset_u32 % 4 != 0:
            raise ValueError(
                f"{name}[{expert}] offset ({offset_u32} u32 words) must be a "
                "multiple of 4 for 16-byte cp.async alignment"
            )
        bit_sum = 7 if (desc & 1) else 6
        end_u32 = offset_u32 + tiles_per_plane * (4 * bit_sum)
        if end_u32 > max_end_u32:
            max_end_u32 = end_u32
    return (2 if projection_major else 1) * max_end_u32 * 4


def _bind_p33_p43_descriptor_span(
    descriptors: torch.Tensor,
    *,
    num_experts: int,
    size_k: int,
    size_n: int,
    projection_major: bool,
    name: str,
    cpu_descriptors: torch.Tensor | None = None,
    stream_int: int | None = None,
) -> tuple[torch.Tensor, TrellisCompactSpanBinding]:
    """Validate descriptors, snapshot a private execution copy, and mint a binding."""

    versioned = _materialize_versioned_descriptor(descriptors)
    if cpu_descriptors is not None:
        req_bytes = _p33_p43_descriptor_required_bytes(
            cpu_descriptors,
            num_experts=num_experts,
            size_k=size_k,
            size_n=size_n,
            projection_major=projection_major,
            name=name,
        )
        with _w4a16_launch_stream_context(versioned.device, stream_int):
            with torch.inference_mode(False):
                exec_desc = (
                    cpu_descriptors.detach()
                    .to(device=versioned.device, dtype=torch.int64)
                    .clone()
                    .contiguous()
                )
    else:
        with _w4a16_launch_stream_context(versioned.device, stream_int):
            with torch.inference_mode(False):
                exec_desc = versioned.detach().clone().contiguous()
        req_bytes = _p33_p43_descriptor_required_bytes(
            exec_desc,
            num_experts=num_experts,
            size_k=size_k,
            size_n=size_n,
            projection_major=projection_major,
            name=name,
            stream_int=stream_int,
        )
    tid, ptr, ver = _trellis_pair_modes_binding(versioned)
    _, exec_ptr, exec_ver = _trellis_pair_modes_binding(exec_desc)
    exec_handle = _OpaqueCompactDescriptor(
        exec_desc,
        expected_ptr=exec_ptr,
        expected_version=exec_ver,
    )
    experts = int(num_experts)
    k = int(size_k)
    n = int(size_n)
    proj = bool(projection_major)
    nonce = os.urandom(16)
    tag = _compact_span_tag(
        tensor_id=tid,
        data_ptr=ptr,
        version=ver,
        handle_id=id(exec_handle),
        acquire_id=id(exec_handle._acquire),
        exec_data_ptr=exec_ptr,
        exec_version=exec_ver,
        required_bytes=req_bytes,
        num_experts=experts,
        size_k=k,
        size_n=n,
        pair_kind="P33_P43",
        projection_major=proj,
        nonce=nonce,
    )
    binding = TrellisCompactSpanBinding(
        tensor_id=tid,
        data_ptr=ptr,
        version=ver,
        required_bytes=req_bytes,
        num_experts=experts,
        size_k=k,
        size_n=n,
        pair_kind="P33_P43",
        projection_major=proj,
        _exec_handle=exec_handle,
        _exec_data_ptr=exec_ptr,
        _exec_version=exec_ver,
        _nonce=nonce,
        _tag=tag,
    )
    return versioned, binding


def _verify_p33_p43_compact_span(
    binding: object,
    descriptors: torch.Tensor,
    *,
    num_experts: int,
    size_k: int,
    size_n: int,
    pair_kind: str,
    projection_major: bool,
    name: str,
) -> tuple[int, _OpaqueCompactDescriptor]:
    """Authenticate a compact P33_P43 span and return ``(required_bytes, exec_handle)``."""

    if not isinstance(binding, TrellisCompactSpanBinding):
        raise ValueError(
            f"{name} compact span binding must be a TrellisCompactSpanBinding"
        )
    exec_handle = binding._exec_handle
    if not isinstance(exec_handle, _OpaqueCompactDescriptor):
        raise ValueError(f"{name} compact span binding failed authentication")
    if not isinstance(binding._nonce, bytes) or len(binding._nonce) != 16:
        raise ValueError(f"{name} compact span binding failed authentication")
    expected_tag = _compact_span_tag(
        tensor_id=binding.tensor_id,
        data_ptr=binding.data_ptr,
        version=binding.version,
        handle_id=id(exec_handle),
        acquire_id=id(exec_handle._acquire),
        exec_data_ptr=binding._exec_data_ptr,
        exec_version=binding._exec_version,
        required_bytes=binding.required_bytes,
        num_experts=binding.num_experts,
        size_k=binding.size_k,
        size_n=binding.size_n,
        pair_kind=binding.pair_kind,
        projection_major=binding.projection_major,
        nonce=binding._nonce,
    )
    if not isinstance(binding._tag, bytes) or not hmac.compare_digest(
        binding._tag, expected_tag
    ):
        raise ValueError(f"{name} compact span binding failed authentication")
    norm_pair = str(pair_kind).upper()
    if (
        binding.num_experts,
        binding.size_k,
        binding.size_n,
        binding.pair_kind,
        binding.projection_major,
    ) != (
        int(num_experts),
        int(size_k),
        int(size_n),
        norm_pair,
        bool(projection_major),
    ):
        raise ValueError(
            f"{name} compact span binding geometry/layout does not match launch: "
            f"bound={(binding.num_experts, binding.size_k, binding.size_n, binding.pair_kind, binding.projection_major)}, "
            f"requested={(int(num_experts), int(size_k), int(size_n), norm_pair, bool(projection_major))}"
        )
    if (
        binding.tensor_id,
        binding.data_ptr,
        binding.version,
    ) != _trellis_pair_modes_binding(descriptors):
        raise ValueError(
            f"{name} P33_P43 descriptors were replaced or mutated after binding"
        )
    if exec_handle.device != descriptors.device:
        raise ValueError(
            f"{name} compact span execution descriptor resides on {exec_handle.device}, "
            f"expected {descriptors.device}"
        )
    return int(binding.required_bytes), exec_handle
