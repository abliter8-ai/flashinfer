"""NVFP4-activation (A4) prefill MoE GEMMs over the W4A16 packed weights.

Large prefill calls of a W4A16 MoE can trade activation precision for speed
without a second weight copy: these kernels contract NVFP4-quantized
activations with the W4A16 packed FP4 weights through the SM120 block-scaled
QMMA (``kind::mxf4nvf4`` ``scale_vec::4X`` m16n8k64), so decode keeps the exact
W4A16 path while prefill runs at A4 speed.

Operand plumbing
----------------
W4A16 packs each (K16, N64) tile as 32 lane words per column group ``jj``:
the word of BF16 lane ``(tc_col, r)`` holds nibbles ``[c1 k0, c1 k8, c2 k0,
c2 k8, c1 k1, c1 k9, c2 k1, c2 k9]`` of rows ``2r + {0, 1, 8, 9}``, columns
``c1 = 16 jj + tc_col`` and ``c2 = c1 + 8``. Activations are stored with the
K order inside every 16-group permuted by

    pi(8 h + i) = 4 h + [0, 8, 1, 9, 2, 10, 3, 11][i]

so that QMMA lane ``(q, c)`` (``h = c & 1``) finds its B register for column
``c1`` (``c2``) as one ``PRMT`` of the words of BF16 lanes ``(q, 2h)`` and
``(q, 2h + 1)``: bytes ``{0, 2}`` (``{1, 3}``) of each. The permutation stays
inside each 16-group, so block scales are unchanged.

The W4A16 scales are lifted E4M3 bytes (``s * f * 2**7`` as FP16 bits 14..7, so
``lifted = e4m3(s * f) + 120`` for every kept scale, 0 for flushed ones); the
kernels restore ``e4m3(s * f)`` per byte and fold ``1 / f`` back through the
packed global scale (``g * 2**119 / f``) into the per-expert alpha.


Activation layout (``x_q`` for FC1, the intermediate for FC2): per row and
K64 slice, eight u32 words of eight permuted positions each, stored in the
order ``[w0, w4, w1, w5, w2, w6, w3, w7]`` so QMMA lane ``c`` loads its two
registers of a row with one 8-byte access; one u32 of four E4M3 block scales
per row and K64 slice (byte ``g`` = 16-group ``g``).

FC1 runs the gate and up halves of a 128-column intermediate tile in one K
sweep, applies gated activation (``silu(alpha g) * (alpha u)`` by default, or
opt-in ``situ`` with default softcap constants ``beta=4.0`` and
``linear_beta=25.0``), and requantizes the BF16-rounded intermediate to NVFP4
with the per-expert intermediate global scale. FC2
stores unweighted per-route BF16 rows for the FP32 top-k sum by default, or
scales each route by ``topk_weights`` in the epilogue and scatter-adds BF16x2
directly into ``[tokens, H]`` ``output`` when ``fused_topk_sum=True``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import torch
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, pack_f32x2_to_bfloat2
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async4_shared_global_l2hint,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    create_l2_evict_last_policy,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.conversion import fp8_e4m3_to_f32
from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_u32,
    red_add_global_bf16x2,
    red_add_global_v4_bf16x2,
    st_shared_f32,
    st_shared_u32,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.quantization import (
    quantize_block_fp4,
    quantize_block_fp4_fast,
)
from b12x.moe._shared.kernels.activations import (
    SITU,
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.kernels.w4a16.kernel.config import _DEFAULT_MAX_SHARED_MEM
from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
    B_STAGE_BYTES,
    BLOCK_M,
    DEFAULT_STAGES,
    EPI_ROW_BYTES,
    S_STAGE_BYTES,
    TILE_K,
    a4_prefill_block_m,
    a4_prefill_shared_bytes,
    a4_prefill_enabled,
    a4_prefill_fused_sum_enabled,
    a4_prefill_supported,
    a4_prefill_terms as a4_prefill_terms,
    a4_prefill_warps as a4_prefill_warps,
    tensors_overlap,
    validate_prequant_a4_inputs,
)

# Position m of a 16-group holds physical K offset PI[m].
PI = (0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15)
# Stored word order of a row's K64 slice.
WORD_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
# Global scale of the W4A16 packed weights: g * 2**119 / f (BF16 activations).
PACKED_GLOBAL_LIFT = 2.0**-119

NUM_WARPS = 8
A_STAGE_BYTES = BLOCK_M * 32
SFA_STAGE_BYTES = BLOCK_M * 4
# One activation plane per stage: payload rows then their scale words.
PLANE_STAGE_BYTES = A_STAGE_BYTES + SFA_STAGE_BYTES
ROUTE_BYTES = BLOCK_M * 4
# E2M1 magnitudes in half units, bytes [0, 1, 2, 3] and [4, 6, 8, 12].
_E2M1_HALF_LO = 0x03020100
_E2M1_HALF_HI = 0x0C080604


@dsl_user_op
def prmt_b32(a: Uint32, b: Uint32, sel: Uint32, *, loc=None, ip=None) -> Uint32:
    """``prmt.b32`` with an immediate selector."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Uint32(sel).ir_value(loc=loc, ip=ip),
            ],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,n",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def prmt_b32_reg(a: Uint32, b: Uint32, sel: Uint32, *, loc=None, ip=None) -> Uint32:
    """``prmt.b32`` with a register selector (byte LUT lookups)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Uint32(sel).ir_value(loc=loc, ip=ip),
            ],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_v4_u32_l2hint(
    base_ptr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    cache_policy: Uint64,
    *,
    loc=None,
    ip=None,
):
    """Store 128 bits (4 x uint32) to global memory with an L2 cache policy."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "st.global.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, $5;",
        "l,r,r,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _lifted_to_e4m3(word: Uint32) -> Uint32:
    """Bytewise ``lifted - 120`` for kept (bit 7 set) scales, 0 for flushed ones."""
    return (word & Uint32(0x7F7F7F7F)) + ((word >> Uint32(4)) & Uint32(0x08080808))


@cute.jit
def _quantize_terms(
    vals, gs: Float32, terms: cutlass.Constexpr[int], fast: cutlass.Constexpr[bool]
):
    """NVFP4-quantize 16 values (``quantize_block_fp4`` semantics) in the
    permuted position order; with ``terms == 2`` also quantize the residual
    against the first term's dequantized values with the same global scale.

    Returns ((lo_word, hi_word, scale_byte) per term).
    """
    perm = cute.make_rmem_tensor((16,), Float32)
    block_max = Float32(0.0)
    for m in cutlass.range_constexpr(16):
        perm[m] = vals[PI[m]]
        block_max = fmax_f32(block_max, fabs_f32(vals[m]))
    if cutlass.const_expr(fast):
        packed, scale_byte = quantize_block_fp4_fast(perm, block_max, gs)
    else:
        packed, scale_byte = quantize_block_fp4(perm, block_max, gs)
    out = [
        (
            Uint32(packed & Uint64(0xFFFFFFFF)),
            Uint32(packed >> Uint64(32)),
            Uint32(scale_byte) & Uint32(0xFF),
        )
    ]
    if cutlass.const_expr(terms == 2):
        # Residual of the dequantized first term: e2m1(code) * scale / gs.
        half_scale = Float32(0.0)
        if gs != Float32(0.0):
            half_scale = (
                fp8_e4m3_to_f32(Uint32(scale_byte) & Uint32(0xFF)) * Float32(0.5) / gs
            )
        res = cute.make_rmem_tensor((16,), Float32)
        res_max = Float32(0.0)
        for m in cutlass.range_constexpr(16):
            code = Uint32(packed >> Uint64(4 * m)) & Uint32(0xF)
            half = prmt_b32_reg(
                Uint32(_E2M1_HALF_LO), Uint32(_E2M1_HALF_HI), code & Uint32(7)
            ) & Uint32(0xFF)
            deq = Float32(half) * half_scale
            if (code & Uint32(8)) != Uint32(0):
                deq = -deq
            res[m] = perm[m] - deq
            res_max = fmax_f32(res_max, fabs_f32(res[m]))
        if cutlass.const_expr(fast):
            packed2, scale_byte2 = quantize_block_fp4_fast(res, res_max, gs)
        else:
            packed2, scale_byte2 = quantize_block_fp4(res, res_max, gs)
        out.append(
            (
                Uint32(packed2 & Uint64(0xFFFFFFFF)),
                Uint32(packed2 >> Uint64(32)),
                Uint32(scale_byte2) & Uint32(0xFF),
            )
        )
    return out


@cute.jit
def _store_slice(q_ptr: Int64, sf_ptr: Int64, words, scale_word: Uint32):
    """One row K64 slice: eight payload words in WORD_ORDER and its scale word."""
    st_global_v4_u32(
        q_ptr,
        words[WORD_ORDER[0]],
        words[WORD_ORDER[1]],
        words[WORD_ORDER[2]],
        words[WORD_ORDER[3]],
    )
    st_global_v4_u32(
        q_ptr + Int64(16),
        words[WORD_ORDER[4]],
        words[WORD_ORDER[5]],
        words[WORD_ORDER[6]],
        words[WORD_ORDER[7]],
    )
    st_global_u32(sf_ptr, scale_word)


class A4PackedQuantize:
    """BF16 ``[rows, K]`` -> permuted NVFP4 ``x_q`` + per-K64 scale words.

    One thread per (row, K64 slice); ``global_scale[0]`` is the shared input
    global scale (``quantize_block_fp4`` semantics). ``terms=2`` also writes the
    residual term (``x_q2``/``x_sf2``, same layout): ``x ~ q1 + q2``.
    """

    THREADS = 256

    def __init__(self, *, size_k: int, fast_math: bool = False, terms: int = 1):
        if size_k % 64:
            raise ValueError("A4 packed quantization needs K % 64 == 0")
        if terms not in (1, 2):
            raise ValueError("terms must be 1 or 2")
        self.size_k = int(size_k)
        self.slices = self.size_k // 64
        self.fast_math = bool(fast_math)
        self.terms = int(terms)

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (self.size_k, self.fast_math, self.terms)

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Tensor,
        global_scale: cute.Tensor,
        x_q: cute.Tensor,
        x_sf: cute.Tensor,
        x_q2: cute.Tensor,
        x_sf2: cute.Tensor,
        rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        items = rows * Int32(self.slices)
        self.kernel(x_bf16, global_scale, x_q, x_sf, x_q2, x_sf2, rows).launch(
            grid=((items + Int32(self.THREADS - 1)) // Int32(self.THREADS), 1, 1),
            block=[self.THREADS, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Tensor,
        global_scale: cute.Tensor,
        x_q: cute.Tensor,
        x_sf: cute.Tensor,
        x_q2: cute.Tensor,
        x_sf2: cute.Tensor,
        rows: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        item = Int32(bidx) * Int32(self.THREADS) + Int32(tidx)
        if item < rows * Int32(self.slices):
            row = item // Int32(self.slices)
            sl = item - row * Int32(self.slices)
            gs = global_scale[0].to(Float32)
            src = get_ptr_as_int64(
                x_bf16, Int64(row) * Int64(self.size_k) + Int64(sl * Int32(64))
            )
            words = cute.make_rmem_tensor((8,), Uint32)
            words2 = cute.make_rmem_tensor((8,), Uint32)
            scale_word = Uint32(0)
            scale_word2 = Uint32(0)
            for g in cutlass.range_constexpr(4):
                v0 = ld_global_nc_v4_u32(src + Int64(32 * g))
                v1 = ld_global_nc_v4_u32(src + Int64(32 * g + 16))
                raw = (v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3])
                vals = cute.make_rmem_tensor((16,), Float32)
                for i in cutlass.range_constexpr(8):
                    lo, hi = bfloat2_to_float2_scaled(raw[i], Float32(1.0))
                    vals[2 * i] = lo
                    vals[2 * i + 1] = hi
                out = _quantize_terms(vals, gs, self.terms, self.fast_math)
                words[2 * g] = out[0][0]
                words[2 * g + 1] = out[0][1]
                scale_word = scale_word | (out[0][2] << Uint32(8 * g))
                if cutlass.const_expr(self.terms == 2):
                    words2[2 * g] = out[1][0]
                    words2[2 * g + 1] = out[1][1]
                    scale_word2 = scale_word2 | (out[1][2] << Uint32(8 * g))
            q_off = Int64(row) * Int64(self.size_k // 8) + Int64(sl * Int32(8))
            sf_off = Int64(row) * Int64(self.slices) + Int64(sl)
            _store_slice(
                get_ptr_as_int64(x_q, q_off),
                get_ptr_as_int64(x_sf, sf_off),
                words,
                scale_word,
            )
            if cutlass.const_expr(self.terms == 2):
                _store_slice(
                    get_ptr_as_int64(x_q2, q_off),
                    get_ptr_as_int64(x_sf2, sf_off),
                    words2,
                    scale_word2,
                )


class A4PackedPrefillGemm:
    """One FC phase of the A4 prefill MoE over W4A16 packed weights.

    Tiles are (``block_m``-route block, N tile of four packed N64 chunks); warp
    ``w`` owns ``block_m // (warps // 4)`` rows of chunk slot ``w % 4``.

    ``phase='fc1'``: chunk slots 0/1 are gate chunks ``2j, 2j+1`` and 2/3 the up
    chunks ``I/64 + 2j, +1``; A rows are gathered by token from ``x_q``; the
    NVFP4 intermediate is written by route id. ``phase='fc2'``: N tile = 256
    hidden columns, A rows gathered by route id, BF16 output ``[routes, H]``
    (or weighted BF16x2 scatter-add into ``[tokens, H]`` when
    ``fused_topk_sum=True``).

    ``terms=2`` contracts two activation planes (``q1 + q2``: NVFP4 value and
    NVFP4 residual) into the same accumulators, and FC1 writes the intermediate
    the same way.

    """

    def __init__(
        self,
        *,
        phase: str,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        stages: int = DEFAULT_STAGES,
        fast_math: bool = True,
        fast_quant: bool = False,
        terms: int = 1,
        warps: int = NUM_WARPS,
        activation: str = "silu",
        swiglu_limit: float | None = None,
        swiglu_clamp_after_silu: bool = False,
        block_m: int = BLOCK_M,
        csf_inline_scales: bool = False,
        num_experts: int = 0,
        min_blocks_per_mp: int = 1,
        fused_topk_sum: bool = False,
    ):
        if phase not in ("fc1", "fc2"):
            raise ValueError(f"unknown A4 prefill phase {phase!r}")
        if hidden_size % 256 or intermediate_size % 64:
            raise ValueError("A4 prefill needs H % 256 == 0 and I % 64 == 0")
        if terms not in (1, 2):
            raise ValueError("terms must be 1 or 2")
        if warps not in (8, 16):
            raise ValueError("warps must be 8 or 16")
        if activation not in ("silu", SITU):
            raise ValueError(
                f"A4 prefill supports 'silu' or 'situ', got {activation!r}"
            )
        if activation == SITU and (swiglu_limit is not None or swiglu_clamp_after_silu):
            raise ValueError(
                "swiglu_limit and swiglu_clamp_after_silu are invalid for situ"
            )
        if block_m not in (64, 128):
            raise ValueError("block_m must be 64 or 128")
        if csf_inline_scales and num_experts <= 0:
            raise ValueError("csf_inline_scales requires positive num_experts")
        if int(min_blocks_per_mp) < 1:
            raise ValueError("min_blocks_per_mp must be >= 1")
        if fused_topk_sum and phase != "fc2":
            raise ValueError("fused_topk_sum applies only to A4 prefill FC2")
        self.phase = phase
        self.fc1 = phase == "fc1"
        self.fused_topk_sum = bool(fused_topk_sum)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.fc1_half_slab = self.fc1 and self.intermediate_size % 128 != 0
        self.top_k = int(top_k)
        self.stages = int(stages)
        self.fast_math = bool(fast_math)
        self.fast_quant = bool(fast_quant)
        self.terms = int(terms)
        self.activation = str(activation) if self.fc1 else "silu"
        self.is_situ = self.fc1 and self.activation == SITU
        self.has_swiglu_limit = swiglu_limit is not None
        self.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.swiglu_limit = 0.0 if swiglu_limit is None else float(swiglu_limit)
        self.block_m = int(block_m)
        self.csf_inline_scales = bool(csf_inline_scales)
        self.num_experts = int(num_experts) if self.csf_inline_scales else 0
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        # Four warps per row group, one per N64 chunk slot.
        self.warps = int(warps)
        self.threads = self.warps * 32
        self.m_warps = self.warps // 4
        if self.block_m % (self.m_warps * 16) != 0:
            raise ValueError(
                f"block_m={self.block_m} incompatible with warps={self.warps}"
            )
        self.rows_per_warp = self.block_m // self.m_warps
        self.mb_per_warp = self.rows_per_warp // 16
        self.acc_size = self.mb_per_warp * 8 * 4
        self.size_k = self.hidden_size if self.fc1 else self.intermediate_size
        self.size_n = 2 * self.intermediate_size if self.fc1 else self.hidden_size
        self.n_tiles = (
            (self.intermediate_size + 127) // 128
            if self.fc1
            else self.hidden_size // 256
        )
        self.k_tiles = self.size_k // TILE_K
        self.a_stage_bytes = self.block_m * 32
        self.sfa_stage_bytes = self.block_m * 4
        self.plane_stage_bytes = self.a_stage_bytes + self.sfa_stage_bytes
        self.route_bytes = self.block_m * 4
        if self.csf_inline_scales:
            from b12x._lib.quant.csf_inline import CsfInlineReader

            self.csf_row_groups = 3 if self.fc1_half_slab else 2
            self.csf_total_row_groups = (self.size_n + 127) // 128
            self.s_stage_bytes = self.csf_row_groups * 512
            self.csf_bounds_bytes = (
                (self.csf_row_groups * self.k_tiles * 8 + 15) // 16
            ) * 16
            self.csf_block_reader = CsfInlineReader(
                (
                    self.size_n,
                    self.size_k // 16,
                    4,
                    9,
                    self.size_n,
                    self.size_k // 16,
                    self.num_experts,
                    8,
                    1,
                    1,
                    1,
                )
            )
        else:
            self.csf_row_groups = 0
            self.csf_total_row_groups = 0
            self.s_stage_bytes = S_STAGE_BYTES
            self.csf_bounds_bytes = 0
            self.csf_block_reader = None
        # Stage: activation planes, then the B chunks and their scales.
        self.b_off = self.terms * self.plane_stage_bytes
        self.s_off = self.b_off + B_STAGE_BYTES
        self.stage_bytes = self.s_off + self.s_stage_bytes
        self.pipeline_bytes = self.stages * self.stage_bytes
        epi_end = max(self.pipeline_bytes, self.block_m * EPI_ROW_BYTES)
        self.weight_off = epi_end
        self.route_off = (
            self.weight_off + self.route_bytes if self.fused_topk_sum else epi_end
        )
        self.csf_bounds_off = self.route_off + self.route_bytes
        self.shared_bytes = self.csf_bounds_off + self.csf_bounds_bytes
        self.disjoint_aux_copy = (
            self.block_m == 64
            and self.terms == 1
            and self.threads == 256
            and not self.csf_inline_scales
            and (TILE_K // 16) * 4 * 4 == 64
        )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            self.phase,
            self.hidden_size,
            self.intermediate_size,
            self.top_k,
            self.stages,
            self.fast_math,
            self.fast_quant,
            self.terms,
            self.activation,
            self.has_swiglu_limit,
            self.swiglu_limit,
            self.swiglu_clamp_after_silu,
            self.fused_topk_sum,
            self.block_m,
            TILE_K,
            self.warps,
            self.csf_inline_scales,
            self.num_experts,
            self.min_blocks_per_mp,
        )

    @cute.jit
    def __call__(
        self,
        a_q: cute.Tensor,
        a_sf: cute.Tensor,
        a_q2: cute.Tensor,
        a_sf2: cute.Tensor,
        weights_i32: cute.Tensor,
        scales_u8: cute.Tensor,
        w_global: cute.Tensor,
        a_gscale: cute.Tensor,
        q_gscale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        out_q: cute.Tensor,
        out_sf: cute.Tensor,
        out_q2: cute.Tensor,
        out_sf2: cute.Tensor,
        out_bf16: cute.Tensor,
        live_routes: cutlass.Int32,
        gs_stride: cutlass.Int32,
        grid_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_q,
            a_sf,
            a_q2,
            a_sf2,
            weights_i32,
            scales_u8,
            w_global,
            a_gscale,
            q_gscale,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            out_q,
            out_sf,
            out_q2,
            out_sf2,
            out_bf16,
            live_routes,
            gs_stride,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=[self.threads, 1, 1],
            min_blocks_per_mp=self.min_blocks_per_mp,
            stream=stream,
        )

    @cute.jit
    def _chunk_n64(self, n_tile: Int32, chunk: Int32) -> Int32:
        """Packed N64 chunk index of tile ``n_tile`` slot ``chunk`` (0..3)."""
        result = n_tile * Int32(4) + chunk
        if cutlass.const_expr(self.fc1):
            result = n_tile * Int32(2) + (chunk & Int32(1))
            if chunk >= Int32(2):
                result += Int32(self.intermediate_size // 64)
        return result

    # -- staging -------------------------------------------------------------------

    @cute.jit
    def _copy_chunk(self, dst, src, n_tile, chunk, l2_policy=None):
        if cutlass.const_expr(self.fc1_half_slab):
            if n_tile * Int32(2) + (chunk & Int32(1)) < Int32(
                self.intermediate_size // 64
            ):
                cp_async4_shared_global(dst, src)
            else:
                st_shared_v4_u32(dst, Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        else:
            if cutlass.const_expr(l2_policy is not None):
                cp_async4_shared_global_l2hint(dst, src, l2_policy)
            else:
                cp_async4_shared_global(dst, src)

    @cute.jit
    def _csf_row_group(self, n_tile: Int32, rg_idx: Int32) -> Int32:
        rg = n_tile * Int32(2) + rg_idx
        if cutlass.const_expr(self.fc1):
            up_rg = (Int32(self.intermediate_size // 64) + n_tile * Int32(2)) >> Int32(
                1
            )
            rg = n_tile
            if rg_idx == Int32(1):
                rg = up_rg
            elif rg_idx == Int32(2):
                rg = up_rg + Int32(1)
        return rg

    @cute.jit
    def _csf_prefetch_bounds(
        self, scales_u8, smem_base: Int32, tid: Int32, expert: Int32, n_tile: Int32
    ):
        total_items = self.csf_row_groups * self.k_tiles
        bounds_base = smem_base + Int32(self.csf_bounds_off)
        for i in cutlass.range_constexpr(
            (total_items + self.threads - 1) // self.threads
        ):
            idx = tid + Int32(i * self.threads)
            if idx < Int32(total_items):
                rg_idx = idx // Int32(self.k_tiles)
                kt = idx - rg_idx * Int32(self.k_tiles)
                rg = self._csf_row_group(n_tile, rg_idx)
                first = Uint32(0)
                end = Uint32(0)
                if rg < Int32(self.csf_total_row_groups):
                    group = rg * Int32(self.k_tiles) + kt
                    first, end = self.csf_block_reader.plane.group_record_bounds(
                        scales_u8.iterator, expert, group
                    )
                dst = bounds_base + (idx << Int32(3))
                st_shared_u32(dst, first)
                st_shared_u32(dst + Int32(4), end)

    @cute.jit
    def _csf_stage(
        self,
        scales_u8,
        smem_base: Int32,
        stage_base: Int32,
        tid: Int32,
        k_tile: Int32,
        expert: Int32,
        n_tile: Int32,
        csf_val_off: Int64,
        csf_base_word: Uint32,
        csf_sec: Int32,
        csf_rg_local: Int32,
    ):
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        if warp < Int32(self.csf_row_groups):
            rg = self._csf_row_group(n_tile, warp)
            if rg < Int32(self.csf_total_row_groups):
                group = rg * Int32(self.k_tiles) + k_tile
                b_off = (
                    smem_base
                    + Int32(self.csf_bounds_off)
                    + ((warp * Int32(self.k_tiles) + k_tile) << Int32(3))
                )
                bounds = (ld_shared_u32(b_off), ld_shared_u32(b_off + Int32(4)))
                target = cute.make_ptr(
                    cutlass.Uint8,
                    stage_base + Int32(self.s_off) + warp * Int32(512),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                self.csf_block_reader.stage_compressed(
                    scales_u8.iterator,
                    expert,
                    group,
                    target,
                    lane,
                    bounds=bounds,
                    value_offset=csf_val_off,
                    base_word=csf_base_word,
                    coordinates=(csf_sec, csf_rg_local, k_tile),
                )

    @cute.jit
    def _csf_expand(
        self,
        scales_u8,
        rd_base: Int32,
        tid: Int32,
        k_tile: Int32,
        n_tile: Int32,
    ):
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        if warp < Int32(self.csf_row_groups):
            rg = self._csf_row_group(n_tile, warp)
            if rg < Int32(self.csf_total_row_groups):
                group = rg * Int32(self.k_tiles) + k_tile
                target = cute.make_ptr(
                    cutlass.Uint8,
                    rd_base + Int32(self.s_off) + warp * Int32(512),
                    cute.AddressSpace.smem,
                    assumed_align=16,
                )
                self.csf_block_reader.expand_compressed(
                    scales_u8.iterator, group, target, lane
                )
        cute.arch.sync_threads()

    @cute.jit
    def _gather_src_row(
        self, route_base: Int32, row: Int32, live_routes: Int32
    ) -> Int32:
        """Map raw packed route id staged in SMEM to gather row (token for FC1, route for FC2)."""
        raw_route = Int32(ld_shared_u32(route_base + (row << Int32(2))))
        src_row = Int32(0)
        if raw_route < live_routes:
            src_row = raw_route
            if cutlass.const_expr(self.fc1):
                src_row = raw_route // Int32(self.top_k)
        return src_row

    @cute.jit
    def _issue(
        self,
        tid: Int32,
        smem_base: Int32,
        stage_base: Int32,
        k_tile: Int32,
        a_desc,
        sf_desc,
        aux_src: Int64,
        aux_live: Int32,
        b_desc,
        s_src: Int64,
        s_dst: Int32,
        scales_u8,
        expert: Int32,
        n_tile: Int32,
        csf_val_off: Int64,
        csf_base_word: Uint32,
        csf_sec: Int32,
        csf_rg_local: Int32,
    ):
        """Stage one K64 slice of live activations, packed weights, and scales."""
        l2_policy = None
        if cutlass.const_expr(not self.fc1):
            l2_policy = create_l2_evict_first_policy()
        if cutlass.const_expr(self.disjoint_aux_copy):
            aux_step = Int32(32)
            if tid >= Int32(192):
                aux_step = Int32((TILE_K // 16) * self.size_n)
            elif tid >= Int32(128):
                aux_step = Int32(4)
            aux_ptr = aux_src + Int64(k_tile) * Int64(aux_step)
            if tid < Int32(128):
                if aux_live != Int32(0):
                    cp_async4_shared_global(stage_base + (tid << Int32(4)), aux_ptr)
            elif tid < Int32(192):
                if aux_live != Int32(0):
                    cp_async_u32_shared_global(
                        stage_base
                        + Int32(self.a_stage_bytes)
                        + ((tid - Int32(128)) << Int32(2)),
                        aux_ptr,
                    )
            else:
                s_tid = tid - Int32(192)
                self._copy_chunk(
                    stage_base + Int32(self.s_off) + (s_tid << Int32(4)),
                    aux_ptr,
                    n_tile,
                    (s_tid >> Int32(2)) & Int32(3),
                    l2_policy=l2_policy,
                )
        else:
            for src, dst, live in a_desc:
                if live != Int32(0):
                    cp_async4_shared_global(
                        stage_base + dst, src + Int64(k_tile) * Int64(32)
                    )
            for src, dst, live in sf_desc:
                if live != Int32(0):
                    cp_async_u32_shared_global(
                        stage_base + dst, src + Int64(k_tile) * Int64(4)
                    )
        b_src, b_dst, b_chunk = b_desc
        b_k_src = b_src + Int64(k_tile) * Int64(
            (TILE_K // 16) * (self.size_n // 64) * 512
        )
        for i in cutlass.range_constexpr(512 // self.threads):
            self._copy_chunk(
                stage_base + b_dst + Int32(i * 4096),
                b_k_src + Int64(i * 2 * (self.size_n // 64) * 512),
                n_tile,
                b_chunk,
                l2_policy=l2_policy,
            )
        if cutlass.const_expr(self.csf_inline_scales):
            self._csf_stage(
                scales_u8,
                smem_base,
                stage_base,
                tid,
                k_tile,
                expert,
                n_tile,
                csf_val_off,
                csf_base_word,
                csf_sec,
                csf_rg_local,
            )
        elif cutlass.const_expr(not self.disjoint_aux_copy):
            if tid < Int32((TILE_K // 16) * 4 * 4):
                self._copy_chunk(
                    stage_base + s_dst,
                    s_src + Int64(k_tile) * Int64((TILE_K // 16) * self.size_n),
                    n_tile,
                    (tid >> Int32(2)) & Int32(3),
                    l2_policy=l2_policy,
                )

    # -- mainloop ------------------------------------------------------------------

    @cute.jit
    def _mainloop(
        self,
        a_q,
        a_sf,
        a_q2,
        a_sf2,
        weights_i32,
        scales_u8,
        smem_base: Int32,
        tid: Int32,
        lane: Int32,
        m_warp: Int32,
        slot: Int32,
        expert: Int32,
        n_tile: Int32,
        live_routes: Int32,
        live_blocks: Int32,
        acc,
    ):
        route_base = smem_base + Int32(self.route_off)
        k16_rows = self.size_k // 16
        n64_chunks = self.size_n // 64
        q = lane >> Int32(2)
        c = lane & Int32(3)
        h = c & Int32(1)
        live_rows = live_blocks * Int32(16)
        a_vecs_per_plane = self.block_m * 2
        a_vec_shift = 8 if self.block_m == 128 else 7
        sf_row_shift = 7 if self.block_m == 128 else 6
        # A, SFA, and (when disjoint) expanded S copies spread over the CTA's threads.
        a_desc = None
        sf_desc = None
        aux_src = Int64(0)
        aux_live = Int32(0)
        if cutlass.const_expr(self.disjoint_aux_copy):
            # Disjoint warp roles (0..127 A, 128..191 SFA, 192..255 expanded S)
            # collapse three loop-carried 64-bit GMEM pointers into one per thread.
            if tid < Int32(128):
                row = tid >> Int32(1)
                vec = tid & Int32(1)
                if row < live_rows:
                    aux_live = Int32(1)
                src_row = self._gather_src_row(route_base, row, live_routes)
                aux_src = get_ptr_as_int64(
                    a_q,
                    Int64(src_row) * Int64(self.size_k // 8) + Int64(vec * Int32(4)),
                )
            elif tid < Int32(192):
                row = tid - Int32(128)
                if row < live_rows:
                    aux_live = Int32(1)
                src_row = self._gather_src_row(route_base, row, live_routes)
                aux_src = get_ptr_as_int64(
                    a_sf, Int64(src_row) * Int64(self.size_k // 64)
                )
            else:
                s_tid = tid - Int32(192)
                s_k16 = (s_tid >> Int32(4)) & Int32(3)
                s_chunk = (s_tid >> Int32(2)) & Int32(3)
                s_part = s_tid & Int32(3)
                aux_src = get_ptr_as_int64(
                    scales_u8,
                    (Int64(expert) * Int64(k16_rows) + Int64(s_k16))
                    * Int64(self.size_n)
                    + Int64(self._chunk_n64(n_tile, s_chunk) * Int32(64))
                    + Int64(s_part * Int32(16)),
                )
        else:
            a_desc = []
            for i in cutlass.range_constexpr(
                (self.terms * a_vecs_per_plane + self.threads - 1) // self.threads
            ):
                idx = tid + Int32(i * self.threads)
                plane = idx >> Int32(a_vec_shift)
                row = (idx & Int32(a_vecs_per_plane - 1)) >> Int32(1)
                vec = idx & Int32(1)
                live = Int32(0)
                if idx < Int32(self.terms * a_vecs_per_plane):
                    if row < live_rows:
                        live = Int32(1)
                src_row = self._gather_src_row(route_base, row, live_routes)
                elem = Int64(src_row) * Int64(self.size_k // 8) + Int64(vec * Int32(4))
                src = get_ptr_as_int64(a_q, elem)
                if cutlass.const_expr(self.terms == 2):
                    if plane != Int32(0):
                        src = get_ptr_as_int64(a_q2, elem)
                dst = (
                    plane * Int32(self.plane_stage_bytes)
                    + row * Int32(32)
                    + (vec << Int32(4))
                )
                a_desc.append((src, dst, live))
            sf_desc = []
            for i in cutlass.range_constexpr(
                (self.terms * self.block_m + self.threads - 1) // self.threads
            ):
                # Offset so that one plane's scale words use the threads A leaves idle.
                idx = (tid + Int32(i * self.threads + a_vecs_per_plane)) & Int32(
                    self.threads - 1
                )
                if cutlass.const_expr(self.terms * self.block_m > self.threads):
                    idx = tid + Int32(i * self.threads)
                plane = idx >> Int32(sf_row_shift)
                row = idx & Int32(self.block_m - 1)
                live = Int32(0)
                if idx < Int32(self.terms * self.block_m):
                    if row < live_rows:
                        live = Int32(1)
                src_row = self._gather_src_row(route_base, row, live_routes)
                elem = Int64(src_row) * Int64(self.size_k // 64)
                src = get_ptr_as_int64(a_sf, elem)
                if cutlass.const_expr(self.terms == 2):
                    if plane != Int32(0):
                        src = get_ptr_as_int64(a_sf2, elem)
                dst = (
                    plane * Int32(self.plane_stage_bytes)
                    + Int32(self.a_stage_bytes)
                    + (row << Int32(2))
                )
                sf_desc.append((src, dst, live))
        # B copies: (K16 row, chunk slot, lane vector); the vector lands at slot
        # (v ^ (k16 & 1)) so the fragment loads below are conflict free. For 8 warps
        # (256 threads), the second copy (tid + 256) shifts k16 by +2 with unchanged
        # (chunk, vec, k16 & 1), so _issue derives it via constant offsets.
        b_k16 = tid >> Int32(7)
        b_chunk = (tid >> Int32(5)) & Int32(3)
        b_vec = tid & Int32(31)
        b_src = get_ptr_as_int64(
            weights_i32,
            (
                (Int64(expert) * Int64(k16_rows) + Int64(b_k16)) * Int64(n64_chunks)
                + Int64(self._chunk_n64(n_tile, b_chunk))
            )
            * Int64(128)
            + Int64(b_vec * Int32(4)),
        )
        b_dst = (
            Int32(self.b_off)
            + ((b_k16 * Int32(4) + b_chunk) << Int32(9))
            + ((b_vec ^ (b_k16 & Int32(1))) << Int32(4))
        )
        b_desc = (b_src, b_dst, b_chunk)
        s_src = Int64(0)
        s_dst = Int32(0)
        csf_val_off = Int64(0)
        csf_base_word = Uint32(0)
        csf_sec = Int32(0)
        csf_rg_local = Int32(0)
        if cutlass.const_expr(
            not self.csf_inline_scales and not self.disjoint_aux_copy
        ):
            s_k16 = (tid >> Int32(4)) & Int32(3)
            s_chunk = (tid >> Int32(2)) & Int32(3)
            s_part = tid & Int32(3)
            s_src = get_ptr_as_int64(
                scales_u8,
                (Int64(expert) * Int64(k16_rows) + Int64(s_k16)) * Int64(self.size_n)
                + Int64(self._chunk_n64(n_tile, s_chunk) * Int32(64))
                + Int64(s_part * Int32(16)),
            )
            s_dst = (
                Int32(self.s_off)
                + ((s_k16 * Int32(4) + s_chunk) << Int32(6))
                + (s_part << Int32(4))
            )
        elif cutlass.const_expr(self.csf_inline_scales):
            self._csf_prefetch_bounds(scales_u8, smem_base, tid, expert, n_tile)
            csf_val_off = self.csf_block_reader.plane.group_value_offset(
                scales_u8.iterator, coherent=self.csf_block_reader.coherent
            )
            warp_csf = tid >> Int32(5)
            if warp_csf < Int32(self.csf_row_groups):
                rg_csf = self._csf_row_group(n_tile, warp_csf)
                if rg_csf < Int32(self.csf_total_row_groups):
                    rg_per_sec = Int32(
                        self.csf_block_reader.plane.storage.groups
                        // self.csf_block_reader.plane.storage.column_groups
                    )
                    if cutlass.const_expr(self.csf_block_reader.plane.sections > 1):
                        csf_sec = rg_csf // rg_per_sec
                        csf_rg_local = rg_csf - csf_sec * rg_per_sec
                    else:
                        csf_rg_local = rg_csf
                    csf_base_word = self.csf_block_reader.prefetch_row_bases(
                        scales_u8.iterator,
                        expert * Int32(self.csf_block_reader.plane.sections) + csf_sec,
                        csf_rg_local,
                        lane,
                    )
            cute.arch.sync_threads()

        # Fragment offsets inside a stage. B: lane (q, c) reads the vectors of BF16
        # lanes 4q + 2h + e of K16 rows 2j + c/2.
        b_frag = []
        for j in cutlass.range_constexpr(2):
            g = Int32(2 * j) + (c >> Int32(1))
            row_base = Int32(self.b_off) + ((g * Int32(4) + slot) << Int32(9))
            pair = []
            for e in cutlass.range_constexpr(2):
                vec = (q << Int32(2)) + (h << Int32(1)) + Int32(e)
                pair.append(row_base + ((vec ^ (g & Int32(1))) << Int32(4)))
            b_frag.append(pair)
        if cutlass.const_expr(self.csf_inline_scales):
            if cutlass.const_expr(self.fc1_half_slab):
                rg_idx = Int32(0)
                half64 = slot & Int32(1)
                if slot == Int32(2):
                    rg_idx = Int32(1)
                    half64 = Int32(1)
                elif slot == Int32(3):
                    rg_idx = Int32(2)
                    half64 = Int32(0)
            else:
                rg_idx = slot >> Int32(1)
                half64 = slot & Int32(1)
            s_frag = (
                Int32(self.s_off)
                + rg_idx * Int32(512)
                + (half64 << Int32(6))
                + (q << Int32(3))
            )
        else:
            s_frag = Int32(self.s_off) + (slot << Int32(6)) + (q << Int32(3))
        row0 = m_warp * Int32(self.rows_per_warp) + q
        a_frag = row0 * Int32(32) + (c << Int32(3))
        sfa_frag = Int32(self.a_stage_bytes) + ((row0 + (h << Int32(3))) << Int32(2))
        # Live 16-row blocks among this warp's (warp-uniform).
        warp_live = live_blocks - m_warp * Int32(self.mb_per_warp)
        if cutlass.const_expr(self.fc1_half_slab):
            # On the final 64-col FC1 half-slab (e.g. I=320 n_tile=2), odd slots
            # (slot 1 gate / slot 3 up) fall past intermediate_size and have no
            # staged CSF scale row group; skip their dead MMA tiles entirely.
            if n_tile == Int32(self.n_tiles - 1) and ((slot & Int32(1)) != Int32(0)):
                warp_live = Int32(0)

        for p in cutlass.range_constexpr(self.stages - 1):
            if Int32(p) < Int32(self.k_tiles):
                self._issue(
                    tid,
                    smem_base,
                    smem_base + Int32(p * self.stage_bytes),
                    Int32(p),
                    a_desc,
                    sf_desc,
                    aux_src,
                    aux_live,
                    b_desc,
                    s_src,
                    s_dst,
                    scales_u8,
                    expert,
                    n_tile,
                    csf_val_off,
                    csf_base_word,
                    csf_sec,
                    csf_rg_local,
                )
            cute.arch.cp_async_commit_group()
        rd_base = smem_base
        wr_base = smem_base + Int32((self.stages - 1) * self.stage_bytes)
        stage_end = smem_base + Int32(self.stages * self.stage_bytes)
        k_tile = Int32(0)
        while k_tile < Int32(self.k_tiles):
            cute.arch.cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()
            if cutlass.const_expr(self.csf_inline_scales):
                self._csf_expand(scales_u8, rd_base, tid, k_tile, n_tile)
            nxt = k_tile + Int32(self.stages - 1)
            if nxt < Int32(self.k_tiles):
                self._issue(
                    tid,
                    smem_base,
                    wr_base,
                    nxt,
                    a_desc,
                    sf_desc,
                    aux_src,
                    aux_live,
                    b_desc,
                    s_src,
                    s_dst,
                    scales_u8,
                    expert,
                    n_tile,
                    csf_val_off,
                    csf_base_word,
                    csf_sec,
                    csf_rg_local,
                )
            cute.arch.cp_async_commit_group()
            if warp_live > Int32(0):
                self._compute_stage(
                    rd_base, b_frag, s_frag, a_frag, sfa_frag, warp_live, acc
                )
            rd_base += Int32(self.stage_bytes)
            if rd_base == stage_end:
                rd_base = smem_base
            wr_base += Int32(self.stage_bytes)
            if wr_base == stage_end:
                wr_base = smem_base
            k_tile += Int32(1)

    @cute.jit
    def _compute_stage(
        self,
        rd_base: Int32,
        b_frag,
        s_frag: Int32,
        a_frag: Int32,
        sfa_frag: Int32,
        warp_live: Int32,
        acc,
    ):
        # B registers [jj][t][j]: one PRMT of the e = 0 / 1 words per register.
        breg = cute.make_rmem_tensor((16,), Uint32)
        for j in cutlass.range_constexpr(2):
            w0 = ld_shared_v4_u32(rd_base + b_frag[j][0])
            w1 = ld_shared_v4_u32(rd_base + b_frag[j][1])
            for jj in cutlass.range_constexpr(4):
                breg[(jj * 2 + 0) * 2 + j] = prmt_b32(w0[jj], w1[jj], Uint32(0x6420))
                breg[(jj * 2 + 1) * 2 + j] = prmt_b32(w0[jj], w1[jj], Uint32(0x7531))
        # SFB [jj][t]: byte g of K16 row g, column 16 jj + 8 t + q. Row g's 8 bytes
        # at 8 q are [jj0 c1, jj1 c1, jj0 c2, jj1 c2 | jj2 c1, jj3 c1, jj2 c2, jj3 c2].
        sfb = cute.make_rmem_tensor((8,), Uint32)
        lo = cute.make_rmem_tensor((4,), Uint32)
        hi = cute.make_rmem_tensor((4,), Uint32)
        s_row_stride = 128 if self.csf_inline_scales else 256
        for g in cutlass.range_constexpr(4):
            w_lo, w_hi = ld_shared_v2_u32(rd_base + s_frag + Int32(g * s_row_stride))
            lo[g] = _lifted_to_e4m3(w_lo)
            hi[g] = _lifted_to_e4m3(w_hi)
        for half in cutlass.range_constexpr(2):
            src = lo if half == 0 else hi
            p01_lo = prmt_b32(src[0], src[1], Uint32(0x5140))
            p01_hi = prmt_b32(src[0], src[1], Uint32(0x7362))
            p23_lo = prmt_b32(src[2], src[3], Uint32(0x5140))
            p23_hi = prmt_b32(src[2], src[3], Uint32(0x7362))
            # Byte m = (jj & 1) + 2 t of the half's words.
            sfb[(2 * half + 0) * 2 + 0] = prmt_b32(p01_lo, p23_lo, Uint32(0x5410))
            sfb[(2 * half + 1) * 2 + 0] = prmt_b32(p01_lo, p23_lo, Uint32(0x7632))
            sfb[(2 * half + 0) * 2 + 1] = prmt_b32(p01_hi, p23_hi, Uint32(0x5410))
            sfb[(2 * half + 1) * 2 + 1] = prmt_b32(p01_hi, p23_hi, Uint32(0x7632))
        self._mma_block(rd_base, a_frag, sfa_frag, breg, sfb, acc, 0)
        for mb in cutlass.range_constexpr(1, self.mb_per_warp):
            if warp_live > Int32(mb):
                self._mma_block(rd_base, a_frag, sfa_frag, breg, sfb, acc, mb)

    @cute.jit
    def _mma_block(
        self,
        rd_base: Int32,
        a_frag: Int32,
        sfa_frag: Int32,
        breg,
        sfb,
        acc,
        mb: cutlass.Constexpr[int],
    ):
        for plane in cutlass.range_constexpr(self.terms):
            base = (
                rd_base + a_frag + Int32(plane * self.plane_stage_bytes + mb * 16 * 32)
            )
            a0, a2 = ld_shared_v2_u32(base)
            a1, a3 = ld_shared_v2_u32(base + Int32(8 * 32))
            sfa = ld_shared_u32(
                rd_base + sfa_frag + Int32(plane * self.plane_stage_bytes + mb * 16 * 4)
            )
            for jj in cutlass.range_constexpr(4):
                for t in cutlass.range_constexpr(2):
                    idx = ((mb * 4 + jj) * 2 + t) * 4
                    d0, d1, d2, d3 = nvfp4_mma_m16n8k64_f32_e2m1(
                        acc[idx],
                        acc[idx + 1],
                        acc[idx + 2],
                        acc[idx + 3],
                        a0,
                        a1,
                        a2,
                        a3,
                        breg[(jj * 2 + t) * 2 + 0],
                        breg[(jj * 2 + t) * 2 + 1],
                        sfa,
                        sfb[jj * 2 + t],
                    )
                    acc[idx] = d0
                    acc[idx + 1] = d1
                    acc[idx + 2] = d2
                    acc[idx + 3] = d3

    # -- epilogues -----------------------------------------------------------------

    @cute.jit
    def _stage_epilogue(
        self,
        acc,
        smem_base: Int32,
        lane: Int32,
        m_warp: Int32,
        slot: Int32,
        alpha: Float32,
    ):
        """[block_m, 256] BF16 tile of ``acc * alpha`` (columns in chunk-slot order)."""
        q = lane >> Int32(2)
        col0 = (slot << Int32(6)) + ((lane & Int32(3)) << Int32(1))
        weight_base = smem_base + Int32(self.weight_off)
        for mb in cutlass.range_constexpr(self.mb_per_warp):
            for half_row in cutlass.range_constexpr(2):
                row = (
                    m_warp * Int32(self.rows_per_warp)
                    + Int32(16 * mb + 8 * half_row)
                    + q
                )
                row_scale = alpha
                if cutlass.const_expr(self.fused_topk_sum):
                    row_scale = alpha * ld_shared_f32(weight_base + (row << Int32(2)))
                for jj in cutlass.range_constexpr(4):
                    for t in cutlass.range_constexpr(2):
                        idx = ((mb * 4 + jj) * 2 + t) * 4 + 2 * half_row
                        col = col0 + Int32(16 * jj + 8 * t)
                        st_shared_u32(
                            smem_base + row * Int32(EPI_ROW_BYTES) + (col << Int32(1)),
                            pack_f32x2_to_bfloat2(
                                acc[idx] * row_scale, acc[idx + 1] * row_scale
                            ),
                        )
        cute.arch.sync_threads()

    @cute.jit
    def _store_fc2(
        self,
        acc,
        out_bf16,
        smem_base: Int32,
        tid: Int32,
        lane: Int32,
        m_warp: Int32,
        slot: Int32,
        n_tile: Int32,
        live_routes: Int32,
        alpha: Float32,
    ):
        route_base = smem_base + Int32(self.route_off)
        if cutlass.const_expr(self.fused_topk_sum):
            # Convert staged raw route ids to tok = route // top_k (or live_routes
            # sentinel) before _stage_epilogue's sync_threads() publishes them.
            if tid < Int32(self.block_m):
                route = Int32(ld_shared_u32(route_base + (tid << Int32(2))))
                dst_row = live_routes
                if route < live_routes:
                    dst_row = route // Int32(self.top_k)
                st_shared_u32(route_base + (tid << Int32(2)), Uint32(dst_row))
        self._stage_epilogue(acc, smem_base, lane, m_warp, slot, alpha)
        # A warp stores one 512-byte output row as 32 x 16 bytes.
        if cutlass.const_expr(self.fused_topk_sum):
            # Fused FC2 stages tok = route // top_k (or live_routes sentinel) in route_base.
            vec16_aligned = (get_ptr_as_int64(out_bf16, Int64(0)) & Int64(15)) == Int64(
                0
            )
            if vec16_aligned:
                for i in cutlass.range_constexpr(self.block_m * 32 // self.threads):
                    idx = tid + Int32(i * self.threads)
                    row = idx >> Int32(5)
                    vec = idx & Int32(31)
                    tok = Int32(ld_shared_u32(route_base + (row << Int32(2))))
                    if tok < live_routes:
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            smem_base + row * Int32(EPI_ROW_BYTES) + (vec << Int32(4))
                        )
                        dst = Int64(tok) * Int64(self.hidden_size) + Int64(
                            n_tile * Int32(256) + (vec << Int32(3))
                        )
                        red_add_global_v4_bf16x2(
                            get_ptr_as_int64(out_bf16, dst), v0, v1, v2, v3
                        )
            else:
                for i in cutlass.range_constexpr(self.block_m * 32 // self.threads):
                    idx = tid + Int32(i * self.threads)
                    row = idx >> Int32(5)
                    vec = idx & Int32(31)
                    tok = Int32(ld_shared_u32(route_base + (row << Int32(2))))
                    if tok < live_routes:
                        v0, v1, v2, v3 = ld_shared_v4_u32(
                            smem_base + row * Int32(EPI_ROW_BYTES) + (vec << Int32(4))
                        )
                        dst = Int64(tok) * Int64(self.hidden_size) + Int64(
                            n_tile * Int32(256) + (vec << Int32(3))
                        )
                        addr = get_ptr_as_int64(out_bf16, dst)
                        red_add_global_bf16x2(addr, v0)
                        red_add_global_bf16x2(addr + Int64(4), v1)
                        red_add_global_bf16x2(addr + Int64(8), v2)
                        red_add_global_bf16x2(addr + Int64(12), v3)
        else:
            out_l2_policy = create_l2_evict_last_policy()
            for i in cutlass.range_constexpr(self.block_m * 32 // self.threads):
                idx = tid + Int32(i * self.threads)
                row = idx >> Int32(5)
                vec = idx & Int32(31)
                route = Int32(ld_shared_u32(route_base + (row << Int32(2))))
                if route < live_routes:
                    v0, v1, v2, v3 = ld_shared_v4_u32(
                        smem_base + row * Int32(EPI_ROW_BYTES) + (vec << Int32(4))
                    )
                    dst = Int64(route) * Int64(self.hidden_size) + Int64(
                        n_tile * Int32(256) + (vec << Int32(3))
                    )
                    _st_global_v4_u32_l2hint(
                        get_ptr_as_int64(out_bf16, dst),
                        v0,
                        v1,
                        v2,
                        v3,
                        out_l2_policy,
                    )

    @cute.jit
    def _store_fc1(
        self,
        acc,
        out_q,
        out_sf,
        out_q2,
        out_sf2,
        smem_base: Int32,
        tid: Int32,
        lane: Int32,
        m_warp: Int32,
        slot: Int32,
        n_tile: Int32,
        live_routes: Int32,
        alpha: Float32,
        quant_gs: Float32,
    ):
        # Stage BF16 gate (cols 0..127) and up (128..255) after alpha.
        self._stage_epilogue(acc, smem_base, lane, m_warp, slot, alpha)
        route_base = smem_base + Int32(self.route_off)
        if cutlass.const_expr(self.block_m == 64 and self.threads >= 256):
            # Parallelize across all 256 threads (8 warps): paired lanes (2k, 2k+1)
            # quantize g in (0, 2) and (1, 3) matching WORD_ORDER=(0,4,1,5,2,6,3,7)
            # for disjoint 16B stores, then combine scale bytes via 1-cycle butterfly.
            row = (tid >> Int32(1)) & Int32(63)
            half = (tid >> Int32(7)) & Int32(1)
            g_pair = tid & Int32(1)
            route = Int32(ld_shared_u32(route_base + (row << Int32(2))))
            live = (tid < Int32(256)) and (route < live_routes)
            if cutlass.const_expr(self.fc1_half_slab):
                live = live and n_tile * Int32(2) + half < Int32(
                    self.intermediate_size // 64
                )
            scale_part = Uint32(0)
            scale_part2 = Uint32(0)
            w0 = Uint32(0)
            w1 = Uint32(0)
            w2 = Uint32(0)
            w3 = Uint32(0)
            w0_2 = Uint32(0)
            w1_2 = Uint32(0)
            w2_2 = Uint32(0)
            w3_2 = Uint32(0)
            if live:
                row_base = smem_base + row * Int32(EPI_ROW_BYTES) + (half << Int32(7))
                for idx_g in cutlass.range_constexpr(2):
                    g = g_pair + Int32(idx_g * 2)
                    vals = cute.make_rmem_tensor((16,), Float32)
                    for v in cutlass.range_constexpr(2):
                        gw = ld_shared_v4_u32(row_base + Int32(32) * g + Int32(16 * v))
                        uw = ld_shared_v4_u32(
                            row_base + Int32(256) + Int32(32) * g + Int32(16 * v)
                        )
                        for i in cutlass.range_constexpr(4):
                            g0, g1 = bfloat2_to_float2_scaled(gw[i], Float32(1.0))
                            u0, u1 = bfloat2_to_float2_scaled(uw[i], Float32(1.0))
                            vals[8 * v + 2 * i] = self._activate(g0, u0)
                            vals[8 * v + 2 * i + 1] = self._activate(g1, u1)
                    out = _quantize_terms(vals, quant_gs, self.terms, self.fast_quant)
                    if cutlass.const_expr(idx_g == 0):
                        w0, w1 = out[0][0], out[0][1]
                        scale_part = scale_part | (out[0][2] << Uint32(8 * g))
                        if cutlass.const_expr(self.terms == 2):
                            w0_2, w1_2 = out[1][0], out[1][1]
                            scale_part2 = scale_part2 | (out[1][2] << Uint32(8 * g))
                    else:
                        w2, w3 = out[0][0], out[0][1]
                        scale_part = scale_part | (out[0][2] << Uint32(8 * g))
                        if cutlass.const_expr(self.terms == 2):
                            w2_2, w3_2 = out[1][0], out[1][1]
                            scale_part2 = scale_part2 | (out[1][2] << Uint32(8 * g))
            scale_other = cute.arch.shuffle_sync_bfly(scale_part, offset=1)
            scale_other2 = Uint32(0)
            if cutlass.const_expr(self.terms == 2):
                scale_other2 = cute.arch.shuffle_sync_bfly(scale_part2, offset=1)
            if live:
                k64 = n_tile * Int32(2) + half
                q_off = Int64(route) * Int64(self.intermediate_size // 8) + Int64(
                    k64 * Int32(8) + g_pair * Int32(4)
                )
                st_global_v4_u32(get_ptr_as_int64(out_q, q_off), w0, w2, w1, w3)
                if g_pair == Int32(0):
                    sf_off = Int64(route) * Int64(self.intermediate_size // 64) + Int64(
                        k64
                    )
                    st_global_u32(
                        get_ptr_as_int64(out_sf, sf_off), scale_part | scale_other
                    )
                if cutlass.const_expr(self.terms == 2):
                    st_global_v4_u32(
                        get_ptr_as_int64(out_q2, q_off), w0_2, w2_2, w1_2, w3_2
                    )
                    if g_pair == Int32(0):
                        sf_off = Int64(route) * Int64(
                            self.intermediate_size // 64
                        ) + Int64(k64)
                        st_global_u32(
                            get_ptr_as_int64(out_sf2, sf_off),
                            scale_part2 | scale_other2,
                        )
        else:
            half_shift = 7 if self.block_m == 128 else 6
            # Thread -> (row, K64 half of the 128 intermediate columns).
            if tid < Int32(2 * self.block_m):
                row = tid & Int32(self.block_m - 1)
                half = tid >> Int32(half_shift)
                route = Int32(ld_shared_u32(route_base + (row << Int32(2))))
                live = route < live_routes
                if cutlass.const_expr(self.fc1_half_slab):
                    live = live and n_tile * Int32(2) + half < Int32(
                        self.intermediate_size // 64
                    )
                if live:
                    row_base = (
                        smem_base + row * Int32(EPI_ROW_BYTES) + (half << Int32(7))
                    )
                    words = cute.make_rmem_tensor((8,), Uint32)
                    words2 = cute.make_rmem_tensor((8,), Uint32)
                    scale_word = Uint32(0)
                    scale_word2 = Uint32(0)
                    for g in cutlass.range_constexpr(4):
                        vals = cute.make_rmem_tensor((16,), Float32)
                        for v in cutlass.range_constexpr(2):
                            gw = ld_shared_v4_u32(row_base + Int32(32 * g + 16 * v))
                            uw = ld_shared_v4_u32(
                                row_base + Int32(256 + 32 * g + 16 * v)
                            )
                            for i in cutlass.range_constexpr(4):
                                g0, g1 = bfloat2_to_float2_scaled(gw[i], Float32(1.0))
                                u0, u1 = bfloat2_to_float2_scaled(uw[i], Float32(1.0))
                                vals[8 * v + 2 * i] = self._activate(g0, u0)
                                vals[8 * v + 2 * i + 1] = self._activate(g1, u1)
                        out = _quantize_terms(
                            vals, quant_gs, self.terms, self.fast_quant
                        )
                        words[2 * g] = out[0][0]
                        words[2 * g + 1] = out[0][1]
                        scale_word = scale_word | (out[0][2] << Uint32(8 * g))
                        if cutlass.const_expr(self.terms == 2):
                            words2[2 * g] = out[1][0]
                            words2[2 * g + 1] = out[1][1]
                            scale_word2 = scale_word2 | (out[1][2] << Uint32(8 * g))
                    k64 = n_tile * Int32(2) + half
                    q_off = Int64(route) * Int64(self.intermediate_size // 8) + Int64(
                        k64 * Int32(8)
                    )
                    sf_off = Int64(route) * Int64(self.intermediate_size // 64) + Int64(
                        k64
                    )
                    _store_slice(
                        get_ptr_as_int64(out_q, q_off),
                        get_ptr_as_int64(out_sf, sf_off),
                        words,
                        scale_word,
                    )
                    if cutlass.const_expr(self.terms == 2):
                        _store_slice(
                            get_ptr_as_int64(out_q2, q_off),
                            get_ptr_as_int64(out_sf2, sf_off),
                            words2,
                            scale_word2,
                        )

    @cute.jit
    def _round(self, x: Float32) -> Float32:
        lo, _ = bfloat2_to_float2_scaled(pack_f32x2_to_bfloat2(x, x), Float32(1.0))
        return lo

    @cute.jit
    def _activate(self, gate: Float32, up: Float32) -> Float32:
        if cutlass.const_expr(self.has_swiglu_limit):
            limit = Float32(self.swiglu_limit)
            neg_limit = Float32(-self.swiglu_limit)
            if cutlass.const_expr(not self.swiglu_clamp_after_silu):
                if gate > limit:
                    gate = limit
            if up > limit:
                up = limit
            if up < neg_limit:
                up = neg_limit
        sigmoid = cute.arch.rcp_approx(
            Float32(1.0) + cute.math.exp(-gate, fastmath=self.fast_math)
        )
        if cutlass.const_expr(self.is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            situ_gate = (
                beta * cute.math.tanh(gate / beta, fastmath=self.fast_math) * sigmoid
            )
            situ_up = linear_beta * cute.math.tanh(
                up / linear_beta, fastmath=self.fast_math
            )
            return self._round(situ_gate * situ_up)
        activated = gate * sigmoid
        if cutlass.const_expr(self.has_swiglu_limit and self.swiglu_clamp_after_silu):
            if activated > Float32(self.swiglu_limit):
                activated = Float32(self.swiglu_limit)
        return self._round(self._round(activated) * self._round(up))

    # -- kernel --------------------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        a_q: cute.Tensor,
        a_sf: cute.Tensor,
        a_q2: cute.Tensor,
        a_sf2: cute.Tensor,
        weights_i32: cute.Tensor,
        scales_u8: cute.Tensor,
        w_global: cute.Tensor,
        a_gscale: cute.Tensor,
        q_gscale: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        out_q: cute.Tensor,
        out_sf: cute.Tensor,
        out_q2: cute.Tensor,
        out_sf2: cute.Tensor,
        out_bf16: cute.Tensor,
        live_routes: cutlass.Int32,
        gs_stride: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        m_warp = warp >> Int32(2)
        slot = warp & Int32(3)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_bytes // 4], 1024
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        route_base = smem_base + Int32(self.route_off)

        blocks = packed_route_count[0].to(Int32) // Int32(self.block_m)
        tiles = blocks * Int32(self.n_tiles)
        tile = Int32(bidx)
        while tile < tiles:
            block = tile // Int32(self.n_tiles)
            n_tile = tile - block * Int32(self.n_tiles)
            expert = block_expert_ids[block].to(Int32)
            if expert >= Int32(0):
                # Stage raw route ids once per tile; _mainloop maps them to gather
                # rows and the epilogue reuses route_base without a second global load.
                # For fused FC2 scatter-add, also stage topk_weights (q_gscale) once
                # into disjoint weight_base so packed_route_indices and q_gscale stay
                # dead across _mainloop.
                if tid < Int32(self.block_m):
                    route = packed_route_indices[block * Int32(self.block_m) + tid].to(
                        Int32
                    )
                    st_shared_u32(route_base + (tid << Int32(2)), Uint32(route))
                    if cutlass.const_expr(self.fused_topk_sum):
                        w = Float32(0.0)
                        if route < live_routes:
                            w = q_gscale[route].to(Float32)
                        st_shared_f32(
                            smem_base + Int32(self.weight_off) + (tid << Int32(2)),
                            w,
                        )
                cute.arch.sync_threads()
                live_blocks = Int32(0)
                for probe in cutlass.range_constexpr(self.block_m // 16):
                    r = Int32(ld_shared_u32(route_base + Int32(16 * probe * 4)))
                    if r < live_routes:
                        live_blocks = Int32(probe + 1)
                # alpha = g / f / a_gscale: the packed global scale carries 2**119 / f.
                # FC1 reads the shared input scale; FC2 and the FC1 requant read the
                # intermediate scale per expert (gs_stride 1) or shared (0).
                a_gs_idx = Int32(0)
                if cutlass.const_expr(not self.fc1):
                    a_gs_idx = expert * gs_stride
                alpha = (
                    w_global[expert].to(Float32)
                    * Float32(PACKED_GLOBAL_LIFT)
                    / a_gscale[a_gs_idx].to(Float32)
                )

                acc = cute.make_rmem_tensor((self.acc_size,), Float32)
                acc.fill(0.0)
                self._mainloop(
                    a_q,
                    a_sf,
                    a_q2,
                    a_sf2,
                    weights_i32,
                    scales_u8,
                    smem_base,
                    tid,
                    lane,
                    m_warp,
                    slot,
                    expert,
                    n_tile,
                    live_routes,
                    live_blocks,
                    acc,
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
                if cutlass.const_expr(self.fc1):
                    self._store_fc1(
                        acc,
                        out_q,
                        out_sf,
                        out_q2,
                        out_sf2,
                        smem_base,
                        tid,
                        lane,
                        m_warp,
                        slot,
                        n_tile,
                        live_routes,
                        alpha,
                        q_gscale[expert * gs_stride].to(Float32),
                    )
                else:
                    self._store_fc2(
                        acc,
                        out_bf16,
                        smem_base,
                        tid,
                        lane,
                        m_warp,
                        slot,
                        n_tile,
                        live_routes,
                        alpha,
                    )
                cute.arch.sync_threads()
            tile += Int32(gdimx)


# -- host: plan-time launch set and the per-call pipeline ------------------------

A4_PREFILL_ROUTE_BLOCK = BLOCK_M
_FAKE_ELEMENTS = 1 << 30


@dataclass(frozen=True)
class W4A16A4PrefillLaunches:
    """Compiled A4 prefill pipeline for one W4A16 capacity."""

    tokens: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    topk: int
    grid: int
    terms: int
    quant: object
    fc1: object
    fc2: object
    topk_sum: dict[torch.dtype, object]
    route_pack: object
    block_m: int = BLOCK_M
    csf_inline_scales: bool = False
    fused_topk_sum: bool = False

    def carriers(self) -> tuple[object, ...]:
        return (
            self.quant,
            self.fc1,
            self.fc2,
            *self.topk_sum.values(),
            *self.route_pack.carriers(),
        )

    def scratch_bytes(self, tokens: int) -> int:
        """Bytes of ``intermediate_cache2`` the pipeline carves for ``tokens``."""
        return _carve_layout(self, int(tokens))[-1]

    def fits_buffers(self, tokens: int, cache13_bytes: int, cache2_bytes: int) -> bool:
        c13_ok = (
            self.fused_topk_sum
            or cache13_bytes >= int(tokens) * self.topk * self.hidden_size * 2
        )
        return c13_ok and cache2_bytes >= self.scratch_bytes(tokens)


def _fake(dtype, align=16):
    return cute.runtime.make_fake_compact_tensor(
        dtype, (_FAKE_ELEMENTS,), assumed_align=align
    )


def _compile_a4_kernels(
    *,
    hidden_size: int,
    intermediate_size: int,
    topk: int,
    fast_math: bool,
    terms: int,
    warps: int,
    activation: str = "silu",
    swiglu_limit: float | None,
    swiglu_clamp_after_silu: bool = False,
    block_m: int = BLOCK_M,
    csf_inline_scales: bool = False,
    num_experts: int = 0,
    min_blocks_per_mp: int = 1,
    fused_topk_sum: bool = False,
):
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils.device import current_cuda_stream

    if activation not in ("silu", SITU):
        raise ValueError(f"A4 prefill supports 'silu' or 'situ', got {activation!r}")
    if activation == SITU and (swiglu_limit is not None or swiglu_clamp_after_silu):
        raise ValueError(
            "swiglu_limit and swiglu_clamp_after_silu are invalid for situ"
        )

    key = (
        int(hidden_size),
        int(intermediate_size),
        int(topk),
        bool(fast_math),
        11,
        int(terms),
        warps,
        swiglu_limit,
        swiglu_clamp_after_silu,
        int(block_m),
        bool(csf_inline_scales),
        int(num_experts) if csf_inline_scales else 0,
        int(min_blocks_per_mp),
    )
    quant_key = (int(hidden_size), int(terms))
    stream = current_cuda_stream()
    quant = b12x_compile(
        A4PackedQuantize(size_k=hidden_size, terms=terms),
        _fake(cutlass.BFloat16),
        _fake(cutlass.Float32, 4),
        _fake(cutlass.Uint32),
        _fake(cutlass.Uint32, 4),
        _fake(cutlass.Uint32),
        _fake(cutlass.Uint32, 4),
        Int32(1),
        stream,
        compile_spec=KernelCompileSpec.from_key(
            "moe.w4a16.a4_prefill.quant", 3, quant_key
        ),
    )
    gemms = []
    for phase in ("fc1", "fc2"):
        phase_fused = bool(fused_topk_sum) and phase == "fc2"
        phase_activation = str(activation) if phase == "fc1" else "silu"
        phase_key = (*key, phase_activation) if phase == "fc1" else (*key, phase_fused)
        gemms.append(
            b12x_compile(
                A4PackedPrefillGemm(
                    phase=phase,
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    top_k=topk,
                    fast_math=fast_math,
                    terms=terms,
                    warps=warps,
                    activation=phase_activation,
                    swiglu_limit=swiglu_limit,
                    swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                    block_m=block_m,
                    csf_inline_scales=csf_inline_scales,
                    num_experts=num_experts,
                    min_blocks_per_mp=min_blocks_per_mp,
                    fused_topk_sum=phase_fused,
                ),
                _fake(cutlass.Uint32),
                _fake(cutlass.Uint32, 4),
                _fake(cutlass.Uint32),
                _fake(cutlass.Uint32, 4),
                _fake(cutlass.Int32),
                _fake(cutlass.Uint8),
                _fake(cutlass.Float32, 4),
                _fake(cutlass.Float32, 4),
                _fake(cutlass.Float32, 4),
                _fake(cutlass.Int32, 4),
                _fake(cutlass.Int32, 4),
                _fake(cutlass.Int32, 4),
                _fake(cutlass.Uint32),
                _fake(cutlass.Uint32, 4),
                _fake(cutlass.Uint32),
                _fake(cutlass.Uint32, 4),
                _fake(cutlass.BFloat16, 4 if phase_fused else 16),
                Int32(1),
                Int32(1),
                Int32(1),
                stream,
                compile_spec=KernelCompileSpec.from_key(
                    f"moe.w4a16.a4_prefill.{phase}", 11, phase_key
                ),
            )
        )
    return quant, gemms[0], gemms[1]


def compile_w4a16_a4_prefill(
    *,
    tokens: int,
    topk: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    sms: int,
    ordinal: int,
    fast_math: bool,
    terms: int = 1,
    warps: int = NUM_WARPS,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    block_m: int | None = None,
    csf_inline_scales: bool = False,
    min_blocks_per_mp: int | None = None,
    max_shared_mem: int = _DEFAULT_MAX_SHARED_MEM,
    fused_topk_sum: bool = False,
) -> W4A16A4PrefillLaunches:
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import compile_w4a16_topk_sum
    from b12x.moe._shared.kernels.w4a16.route_pack import (
        compile_w4a16_route_pack_launches,
    )

    resolved_block_m = (
        a4_prefill_block_m(tokens, topk, num_experts)
        if block_m is None
        else int(block_m)
    )
    fc1_smem = a4_prefill_shared_bytes(
        "fc1",
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        block_m=resolved_block_m,
        terms=terms,
        csf_inline_scales=csf_inline_scales,
        fused_topk_sum=False,
        stages=DEFAULT_STAGES,
    )
    fc2_smem = a4_prefill_shared_bytes(
        "fc2",
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        block_m=resolved_block_m,
        terms=terms,
        csf_inline_scales=csf_inline_scales,
        fused_topk_sum=fused_topk_sum,
        stages=DEFAULT_STAGES,
    )
    max_smem = max(fc1_smem, fc2_smem)
    if max_smem > int(max_shared_mem):
        raise ValueError(
            f"W4A16 A4 prefill shared memory ({max_smem} B; fc1={fc1_smem} B, "
            f"fc2={fc2_smem} B) exceeds device limit ({int(max_shared_mem)} B)"
        )
    if min_blocks_per_mp is None:
        # Account for SM120 1 KiB CTA SMEM allocation granularity + 1 KiB driver reservation.
        smem_per_cta_aligned = ((int(max_smem) + 1023) // 1024) * 1024 + 1024
        resolved_min_blocks = (
            2
            if (
                resolved_block_m == 64
                and int(terms) == 1
                and int(warps) == 8
                and smem_per_cta_aligned * 2 <= int(max_shared_mem)
            )
            else 1
        )
    else:
        resolved_min_blocks = int(min_blocks_per_mp)
        if resolved_min_blocks < 1:
            raise ValueError("min_blocks_per_mp must be >= 1")

    quant, fc1, fc2 = _compile_a4_kernels(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        topk=topk,
        fast_math=fast_math,
        terms=terms,
        warps=warps,
        activation=activation,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        block_m=resolved_block_m,
        csf_inline_scales=csf_inline_scales,
        num_experts=num_experts,
        min_blocks_per_mp=resolved_min_blocks,
        fused_topk_sum=fused_topk_sum,
    )
    topk_sum = (
        {}
        if fused_topk_sum
        else {
            ids_dtype: compile_w4a16_topk_sum(
                m=tokens,
                topk=topk,
                hidden_size=hidden_size,
                element_dtype="bf16",
                apply_topk_weights=True,
                route_ids_dtype=ids_dtype,
                discard_input=True,
            )
            for ids_dtype in (torch.int32, torch.int64)
        }
    )
    route_pack = compile_w4a16_route_pack_launches(
        tokens=tokens,
        topk=topk,
        block_size=resolved_block_m,
        num_experts=num_experts,
        ordinal=ordinal,
    )
    return W4A16A4PrefillLaunches(
        tokens=int(tokens),
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_experts=int(num_experts),
        topk=int(topk),
        grid=int(sms) * resolved_min_blocks,
        terms=int(terms),
        quant=quant,
        fc1=fc1,
        fc2=fc2,
        topk_sum=topk_sum,
        route_pack=route_pack,
        block_m=resolved_block_m,
        csf_inline_scales=bool(csf_inline_scales),
        fused_topk_sum=bool(fused_topk_sum),
    )


def _carve_sizes(
    *,
    tokens: int,
    topk: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    terms: int,
    max_packed_routes: int,
    max_route_blocks: int,
):
    """Byte offsets and total scratch size inside ``intermediate_cache2``."""
    routes = int(tokens) * int(topk)
    planes = int(terms)
    sizes = (
        planes * int(tokens) * int(hidden_size) // 2,  # x_q (per plane)
        planes * int(tokens) * int(hidden_size) // 16,  # x_sf
        planes * routes * int(intermediate_size) // 2,  # act_q
        planes * routes * int(intermediate_size) // 16,  # act_sf
        int(max_packed_routes) * 4,  # packed_route_indices
        int(max_route_blocks) * 4,  # block_expert_ids
        4,  # packed_route_count
        (int(num_experts) + 1) * 4,  # expert_offsets
        int(num_experts) * 4,  # expert_counts
    )
    offsets = []
    offset = 0
    for size in sizes:
        offsets.append(offset)
        offset = (offset + size + 255) // 256 * 256
    return tuple(zip(offsets, sizes, strict=True)), offset


def a4_prefill_scratch_bytes(
    *,
    tokens: int,
    topk: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    terms: int = 1,
    block_m: int | None = None,
) -> int:
    """Bytes of ``intermediate_cache2`` required by the A4 prefill pipeline."""
    from b12x.moe._shared.kernels.w4a16.route_pack import route_pack_capacity

    resolved_block_m = (
        a4_prefill_block_m(tokens, topk, num_experts)
        if block_m is None
        else int(block_m)
    )
    _, max_packed_routes, max_route_blocks = route_pack_capacity(
        int(tokens) * int(topk),
        resolved_block_m,
        int(num_experts),
        topk=int(topk),
        bucket_tokens=True,
    )
    _, total = _carve_sizes(
        tokens=tokens,
        topk=topk,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        terms=terms,
        max_packed_routes=max(int(max_packed_routes), 1),
        max_route_blocks=max(int(max_route_blocks), 1),
    )
    return total


def _carve_layout(launches: W4A16A4PrefillLaunches, tokens: int):
    """Byte offsets of the pipeline buffers inside ``intermediate_cache2``."""
    return _carve_sizes(
        tokens=tokens,
        topk=launches.topk,
        hidden_size=launches.hidden_size,
        intermediate_size=launches.intermediate_size,
        num_experts=launches.num_experts,
        terms=launches.terms,
        max_packed_routes=launches.route_pack.max_packed_routes,
        max_route_blocks=launches.route_pack.max_route_blocks,
    )


def _planes(region: torch.Tensor, terms: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an activation region into its planes (plane 2 aliases plane 1 when
    there is a single term; the kernels never touch it then)."""
    if terms == 1:
        return region, region
    half = region.numel() // 2
    return region.narrow(0, 0, half), region.narrow(0, half, half)


def a4_prefill_fits(
    launches: W4A16A4PrefillLaunches,
    *,
    tokens: int,
    intermediate_cache13: torch.Tensor,
    intermediate_cache2: torch.Tensor,
) -> bool:
    return launches.fits_buffers(
        tokens,
        intermediate_cache13.numel() * intermediate_cache13.element_size(),
        intermediate_cache2.numel() * intermediate_cache2.element_size(),
    )


def run_w4a16_a4_quant(
    a: torch.Tensor,
    *,
    a1_gscale: torch.Tensor,
    x_q: torch.Tensor,
    x_sf: torch.Tensor,
    launches: W4A16A4PrefillLaunches,
) -> None:
    """Quantize BF16 ``[rows, K]`` into A4-packed ``x_q`` and ``x_sf`` (``terms == 1``)."""
    from cutlass.cute.runtime import make_ptr

    from b12x._lib.utils.device import current_cuda_stream

    if launches.terms != 1:
        raise ValueError("standalone A4 packed quantization requires terms == 1")
    if (
        not a.is_cuda
        or a.ndim != 2
        or a.dtype != torch.bfloat16
        or not a.is_contiguous()
    ):
        raise ValueError("run_w4a16_a4_quant requires contiguous 2D CUDA BF16 input")
    rows, hidden = int(a.shape[0]), int(a.shape[1])
    if hidden != launches.hidden_size:
        raise ValueError(
            f"A4 packed quantization hidden mismatch: expected {launches.hidden_size}, got {hidden}"
        )
    if (
        x_q.shape != (rows, hidden // 8)
        or x_q.dtype != torch.int32
        or not x_q.is_contiguous()
        or x_q.device != a.device
    ):
        raise ValueError(
            f"x_q must be contiguous int32 [{rows}, {hidden // 8}] on {a.device}"
        )
    if (
        x_sf.shape != (rows, hidden // 64)
        or x_sf.dtype != torch.int32
        or not x_sf.is_contiguous()
        or x_sf.device != a.device
    ):
        raise ValueError(
            f"x_sf must be contiguous int32 [{rows}, {hidden // 64}] on {a.device}"
        )
    if (
        a1_gscale.dtype != torch.float32
        or not a1_gscale.is_contiguous()
        or a1_gscale.device != a.device
        or a1_gscale.numel() == 0
    ):
        raise ValueError(
            f"a1_gscale must be a contiguous non-empty float32 tensor on {a.device}"
        )
    if rows == 0:
        return
    if a.data_ptr() % 16 != 0 or x_q.data_ptr() % 16 != 0:
        raise ValueError("run_w4a16_a4_quant requires 16-byte aligned a and x_q")
    if (
        tensors_overlap(a, x_q)
        or tensors_overlap(a, x_sf)
        or tensors_overlap(x_q, x_sf)
        or tensors_overlap(a1_gscale, x_q)
        or tensors_overlap(a1_gscale, x_sf)
    ):
        raise ValueError("run_w4a16_a4_quant buffers must not overlap in storage")
    stream = current_cuda_stream()
    a1 = a1_gscale.view(-1)
    u32 = cutlass.Uint32
    launches.quant(
        make_ptr(
            cutlass.BFloat16, a.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        make_ptr(
            cutlass.Float32, a1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
        ),
        make_ptr(u32, x_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(u32, x_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(u32, x_q.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(u32, x_sf.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        Int32(rows),
        stream,
    )


def run_w4a16_a4_prefill(
    a: torch.Tensor,
    prepared,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    intermediate_cache13: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    output: torch.Tensor,
    launches: W4A16A4PrefillLaunches,
    prequant_x_q: torch.Tensor | None = None,
    prequant_x_sf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Route pack (block_m) -> NVFP4 quant -> A4 FC1 -> A4 FC2 [-> FP32 top-k sum].

    Every buffer is a view of caller scratch: ``intermediate_cache2`` holds the
    NVFP4 activations and the route pack, and ``intermediate_cache13`` holds
    per-route BF16 FC2 rows when ``launches.fused_topk_sum`` is False. When
    ``launches.fused_topk_sum`` is True, FC2 scales each route in the epilogue
    and scatter-adds directly into ``output`` without touching
    ``intermediate_cache13``.
    """
    from cutlass.cute.runtime import make_ptr

    from b12x._lib.utils.device import current_cuda_stream
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
        _w4a16_topk_sum_launch_flat,
    )
    from b12x.moe._shared.kernels.w4a16.route_pack import pack_topk_routes_by_expert

    if launches.fused_topk_sum:
        if topk_weights.dtype != torch.float32:
            raise ValueError("fused A4 prefill top-k sum requires FP32 topk_weights")
        if not topk_weights.is_contiguous():
            raise ValueError(
                "fused A4 prefill top-k sum requires contiguous topk_weights"
            )
    tokens = int(a.shape[0])
    use_prequant = validate_prequant_a4_inputs(
        tokens=tokens,
        hidden_size=launches.hidden_size,
        device=output.device,
        terms=launches.terms,
        prequant_x_q=prequant_x_q,
        prequant_x_sf=prequant_x_sf,
        forbidden_buffers=(intermediate_cache2, intermediate_cache13, output),
    )
    if tokens == 0:
        return output
    if launches.fused_topk_sum:
        if output.data_ptr() % 4 != 0:
            raise ValueError(
                "fused A4 prefill top-k sum requires 4-byte-aligned output"
            )
        if tensors_overlap(output, intermediate_cache2):
            raise ValueError(
                "fused A4 prefill output must not alias intermediate_cache2"
            )
        if tensors_overlap(output, topk_weights):
            raise ValueError("fused A4 prefill output must not alias topk_weights")

    routes = tokens * launches.topk
    regions, _ = _carve_layout(launches, tokens)
    raw = intermediate_cache2.view(-1).view(torch.uint8)
    views = [raw.narrow(0, off, size) for off, size in regions]
    x_q, x_sf, act_q, act_sf, pir, beid, prc, offsets, counts = (
        v.view(torch.int32) for v in views
    )
    # Plane 2 (residual) follows plane 1 inside each activation region.
    x_q, x_q2 = _planes(x_q, launches.terms)
    x_sf, x_sf2 = _planes(x_sf, launches.terms)
    act_q, act_q2 = _planes(act_q, launches.terms)
    act_sf, act_sf2 = _planes(act_sf, launches.terms)
    y = (
        output.view(-1).narrow(0, 0, tokens * launches.hidden_size)
        if launches.fused_topk_sum
        else intermediate_cache13.view(-1).narrow(0, 0, routes * launches.hidden_size)
    )
    pack_topk_routes_by_expert(
        topk_ids,
        launches.block_m,
        launches.num_experts,
        packed_route_indices=pir,
        block_expert_ids=beid,
        packed_route_count=prc,
        expert_offsets=offsets,
        expert_counts=counts,
        launches=launches.route_pack,
    )

    def ptr(dtype, tensor, align=16):
        return make_ptr(
            dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align
        )

    stream = current_cuda_stream()
    a1 = a1_gscale.view(-1)
    a2 = a2_gscale.view(-1)
    gs_stride = Int32(0 if a2.numel() == 1 else 1)
    w13 = prepared.w13.view(torch.int32)
    w2 = prepared.w2.view(torch.int32)
    s13 = prepared.w13_scale.view(torch.uint8)
    s2 = prepared.w2_scale.view(torch.uint8)
    u32 = cutlass.Uint32
    if use_prequant:
        x_q = prequant_x_q
        x_sf = prequant_x_sf
        x_q2 = x_q
        x_sf2 = x_sf
    else:
        launches.quant(
            ptr(cutlass.BFloat16, a),
            ptr(cutlass.Float32, a1, 4),
            ptr(u32, x_q),
            ptr(u32, x_sf, 4),
            ptr(u32, x_q2),
            ptr(u32, x_sf2, 4),
            Int32(tokens),
            stream,
        )
    launches.fc1(
        ptr(u32, x_q),
        ptr(u32, x_sf, 4),
        ptr(u32, x_q2),
        ptr(u32, x_sf2, 4),
        ptr(cutlass.Int32, w13),
        ptr(cutlass.Uint8, s13),
        ptr(cutlass.Float32, prepared.w13_global_scale, 4),
        ptr(cutlass.Float32, a1, 4),
        ptr(cutlass.Float32, a2, 4),
        ptr(cutlass.Int32, pir, 4),
        ptr(cutlass.Int32, beid, 4),
        ptr(cutlass.Int32, prc, 4),
        ptr(u32, act_q),
        ptr(u32, act_sf, 4),
        ptr(u32, act_q2),
        ptr(u32, act_sf2, 4),
        ptr(cutlass.BFloat16, act_q),
        Int32(routes),
        gs_stride,
        Int32(launches.grid),
        stream,
    )
    if launches.fused_topk_sum:
        fc2_epilogue_scale = topk_weights.view(-1)
        y.zero_()
    else:
        fc2_epilogue_scale = a2
    launches.fc2(
        ptr(u32, act_q),
        ptr(u32, act_sf, 4),
        ptr(u32, act_q2),
        ptr(u32, act_sf2, 4),
        ptr(cutlass.Int32, w2),
        ptr(cutlass.Uint8, s2),
        ptr(cutlass.Float32, prepared.w2_global_scale, 4),
        ptr(cutlass.Float32, a2, 4),
        ptr(cutlass.Float32, fc2_epilogue_scale, 4),
        ptr(cutlass.Int32, pir, 4),
        ptr(cutlass.Int32, beid, 4),
        ptr(cutlass.Int32, prc, 4),
        ptr(u32, act_q),
        ptr(u32, act_sf, 4),
        ptr(u32, act_q2),
        ptr(u32, act_sf2, 4),
        ptr(cutlass.BFloat16, y, 4 if launches.fused_topk_sum else 16),
        Int32(routes),
        gs_stride,
        Int32(launches.grid),
        stream,
    )
    if not launches.fused_topk_sum:
        _w4a16_topk_sum_launch_flat(
            y,
            output.view(-1),
            tokens,
            launches.topk,
            launches.hidden_size,
            "bf16",
            torch.cuda.current_stream().cuda_stream,
            topk_weights=topk_weights.view(-1),
            route_expert_ids=topk_ids.view(-1),
            num_experts=launches.num_experts,
            launcher=launches.topk_sum[topk_ids.dtype],
            allow_discard_input=True,
        )
    return output


__all__ = [
    "A4PackedPrefillGemm",
    "A4PackedQuantize",
    "PI",
    "WORD_ORDER",
    "W4A16A4PrefillLaunches",
    "a4_prefill_block_m",
    "a4_prefill_enabled",
    "a4_prefill_fits",
    "a4_prefill_fused_sum_enabled",
    "a4_prefill_scratch_bytes",
    "a4_prefill_supported",
    "compile_w4a16_a4_prefill",
    "run_w4a16_a4_prefill",
    "run_w4a16_a4_quant",
]
