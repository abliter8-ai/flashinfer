"""SM120 quantized MLA cache record writers.

``concat_and_cache_glm_next_mla`` writes the GLM-5.3-Flash absorbed-MLA
record consumed by the explicit ``ModelType.GLM_NEXT`` sparse-MLA recipe.
The cache view selects either the 528-byte FP8 record:

    [   0, 512)  512 x E4M3 latent values (four consecutive 128-dim groups)
    [ 512, 528)  4 x fp32 group scales (group amax / 448.0)

The record has no RoPE payload.  The cache may have a padded page stride so a
selector-only pooled-K tail can share each physical allocation; only the
semantic row is written. The 304-byte NVFP4 record uses the common packed
latent layout in bytes [0, 288), zeroes [288, 292), stores its per-token outer
scale at [292, 296), and zero-pads [296, 304). Slot-to-page arithmetic stays in
Int64, including the products by page and record stride.

``concat_and_cache_glm_nsa_mla`` specializes the same writer with
``has_rope=True`` to emit the 656-byte FP8 ``ModelType.GLM_NSA`` record
(``ScaleFormat.ARBITRARY_FP32``):

    [   0, 512)  512 x E4M3 latent values (four consecutive 128-dim groups)
    [ 512, 528)  4 x fp32 group scales (group amax / 448.0; 1.0 when amax is 0)
    [ 528, 656)  64 x BF16 RoPE values copied verbatim

Warp 0 copies the 128-byte BF16 RoPE tail directly (32 lanes x 4 bytes) using
no additional threads or shared memory.

``concat_and_cache_nvfp4_mla_fp8_rope`` quantizes the MLA compressed latent
(512 16-bit dims) plus the decoupled RoPE key (64 dims) into the compact
368 B/token ``nvfp4_ds_mla`` record that this package's fp8-RoPE sparse-MLA
readers consume (``traits.kv_gmem_stride == 368``; offsets anchored by
``prefill_mg._NVFP4_FP8_ROPE_SCALE_OFFSET == 288`` and
``prefill_mg._NVFP4_ROPE_GMEM_OFFSET == 304``):

    [   0, 256)  packed E2M1 NoPE (512 x 4-bit, 32 group-16 blocks)
    [ 256, 288)  32 x E4M3 group scale bytes (group amax / 6.0)
    [ 288, 292)  fp32 RoPE scale (rope amax / 448.0)
    [ 292, 304)  zero pad
    [ 304, 368)  64 x E4M3 RoPE

This is the KV_FP8_ROPE=1 layout: the stock 432 B record's [288, 304) pad
carries the fp32 RoPE scale and the RoPE bytes stay at their stock offset,
re-encoded E4M3 (128 B BF16 -> 64 B E4M3), so the record shrinks in place.

One CTA per token; ``slot_mapping`` entries < 0 are skipped (padded CUDA
graph slots). The quantization recipe is the standard NVFP4 one at an
implicit global scale of 1.0, spelled with the same PTX conversions the
rest of this package uses: ``amax * rcp.approx.ftz(6.0)`` ->
``cvt.rn.satfinite.e4m3x2`` scale byte -> hardware-exact E4M3 decode
(``cvt.rn.f16x2.e4m3x2`` -- denormal-correct, the same decode the read
path applies) -> ``rcp.approx.ftz`` inverse ->
``cvt.rn.satfinite.e2m1x2`` packing (``quantize_and_pack_16_fast``).

The RoPE lane stores ``scale = amax / 448.0`` as fp32 at [288, 292) and
``cvt.rn.satfinite.e4m3x2(v / scale)`` bytes at [304, 368); the readers
reconstruct ``e4m3_decode(byte) * scale``
(``prefill_mg._ld_global_nvfp4_fp8_rope_bfloat2``).

``per_token_scale=True`` selects the inline-scale two-level variant: the
NoPE lane derives its own per-token second-level scale instead of assuming
the implicit global 1.0 (which parks small-magnitude tokens' group scales in
E4M3 subnormals -- the defect the static per-layer
``VLLM_NVFP4_MLA_SCALES_FILE`` calibration papers over).  Warp 0 reduces the
32 group amaxes to the token amax (butterfly shuffle), stores

    s_t = token_amax / (6.0 * 448.0)

as fp32 at [292, 296) (the first 4 bytes of the pad; [296, 304) stays zero),
and every group scale byte is encoded relative to ``s_t`` so the largest
group's E4M3 scale lands at the top of the E4M3 range by construction.  The
readers reconstruct ``e2m1 * e4m3_decode(scale_byte) * s_t`` -- the same
expression as the static path with ``latent_scale := s_t`` sourced from the
record instead of the launch.  The record width, RoPE lane, and all offsets
are unchanged; legacy records (zero at [292, 296)) are NOT readable in this
mode, so the mode is server-static and joins the kernel compile identity.
"""

from __future__ import annotations

import math
from functools import lru_cache
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_cute,
    run_compiled,
    tensor_compile_fact,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3_to_f32_via_f16,
    cvt_f32_to_e4m3,
    cvt_f32x4_to_e4m3x4,
    f16x2_to_f32x2,
    pow2_ceil_ue8m0,
)
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32, rcp_approx_ftz
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v4_u32,
    st_global_f32,
    st_global_u32,
    st_global_u64,
    st_global_u8,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.quantization import (
    max_abs_16,
    quantize_and_pack_16_div_rn,
    quantize_and_pack_16_fast,
)
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_small_grid_pdl_enabled


_CACHE_WRITER_PDL_MAX_TOKENS = 256


def _cache_writer_pdl_enabled(device, *, num_tokens: int | None = None) -> bool:
    """Gate SM120 consumer PDL on small decode grids so large prefill grids avoid PDL overhead."""
    return sm120_small_grid_pdl_enabled(
        device,
        num_tokens=num_tokens,
        max_tokens=_CACHE_WRITER_PDL_MAX_TOKENS,
    )


def cache_writer_uses_pdl(
    *,
    cache_format: str | None,
    cache_kind: str | None,
    snapshot_tokens: int = 0,
) -> bool:
    """Return whether a compressed/snapshot cache writer configuration uses a PDL-capable kernel."""
    return int(snapshot_tokens) > 0 or (
        cache_format == "deepseek_v41" and cache_kind in ("swa", "indexed")
    )


_KV_LORA_RANK = 512
_PE_DIM = 64
_GROUP_SIZE = 16
_NUM_GROUPS = _KV_LORA_RANK // _GROUP_SIZE  # 32
_NOPE_BYTES = _KV_LORA_RANK // 2  # 256
_SCALE_BYTES = _NUM_GROUPS  # 32
# KV_FP8_ROPE=1 record geometry (matches the shipped readers: fp32 scale in
# the stock record's pad, E4M3 RoPE at the stock RoPE offset).
_ROPE_SCALE_OFFSET = _NOPE_BYTES + _SCALE_BYTES  # 288
_PAD_OFFSET = _ROPE_SCALE_OFFSET + 4  # 292
_PAD_BYTES = 12
_ROPE_OFFSET = _PAD_OFFSET + _PAD_BYTES  # 304
_RECORD_BYTES = _ROPE_OFFSET + _PE_DIM  # 368
_THREADS = 128
# E4M3 rope scale: exact compile-time f32 constant (double 1/448 rounded to
# f32 once), NOT a runtime rcp.approx -- torch references must mirror this.
_E4M3_MAX_RCP = 1.0 / 448.0
# Per-token second-level (NVFP4 two-level) scale: fp32 at [292, 296), value
# token_amax / (E2M1_MAX * E4M3_MAX).  Same exact-constant contract as
# _E4M3_MAX_RCP -- torch references must mirror this.
_LATENT_SCALE_OFFSET = _PAD_OFFSET  # 292
_LATENT_SCALE_BYTES = 4
_TWO_LEVEL_RCP = 1.0 / (6.0 * 448.0)

# GLM-5.3-Flash absorbed-MLA cache geometry.  Keep these names distinct from
# the nvfp4_ds_mla constants above: both writers intentionally live here, but
# their records are unrelated ABIs.
_GLM_NEXT_LATENT_DIM = 512
_GLM_NEXT_GROUP_SIZE = 128
_GLM_NEXT_NUM_GROUPS = _GLM_NEXT_LATENT_DIM // _GLM_NEXT_GROUP_SIZE
_GLM_NEXT_SCALE_OFFSET = _GLM_NEXT_LATENT_DIM
_GLM_NEXT_RECORD_BYTES = _GLM_NEXT_LATENT_DIM + _GLM_NEXT_NUM_GROUPS * 4
_GLM_NEXT_NVFP4_RECORD_BYTES = 304
_GLM_NEXT_E4M3_MAX_RCP = 1.0 / 448.0
_GLM_NEXT_WRITER_LOCK = RLock()
_GLM_NEXT_WRITER_COMPILED: dict[tuple[int, int, torch.dtype, bool], object] = {}
# GLM_NSA FP8 latent + BF16 RoPE cache geometry (ModelType.GLM_NSA,
# ScaleFormat.ARBITRARY_FP32): 512 E4M3 bytes, 4 inline fp32 group scales, and
# 64 verbatim BF16 RoPE values.
_GLM_NSA_ROPE_DIM = 64
_GLM_NSA_ROPE_OFFSET = _GLM_NEXT_RECORD_BYTES  # 528
_GLM_NSA_ROPE_BYTES = _GLM_NSA_ROPE_DIM * 2  # 128
_GLM_NSA_RECORD_BYTES = _GLM_NSA_ROPE_OFFSET + _GLM_NSA_ROPE_BYTES  # 656
_GLM_NSA_WRITER_COMPILED: dict[tuple[int, int, torch.dtype, bool], object] = {}
_NVFP4_WRITER_COMPILED: dict[
    tuple[int, int, torch.dtype, torch.dtype, bool, bool, bool], object
] = {}
register_program_cache(_GLM_NEXT_WRITER_COMPILED, lock=_GLM_NEXT_WRITER_LOCK)
register_program_cache(_GLM_NSA_WRITER_COMPILED, lock=_GLM_NEXT_WRITER_LOCK)
register_program_cache(_NVFP4_WRITER_COMPILED, lock=_GLM_NEXT_WRITER_LOCK)


@dsl_user_op
def _ld_global_v8_u32(base_ptr: Int64, *, loc=None, ip=None):
    """Load 256 bits (8 x uint32) from 32-byte-aligned coherent global memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_v8_u32(base_ptr: Int64, *, loc=None, ip=None):
    """Load 256 bits (8 x uint32) from 32-byte-aligned global memory via .nc."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def _bf16x2_to_f32x2(bf2: Uint32, *, loc=None, ip=None):
    """Exact promotion of packed bfloat16x2 to two float32 (no scaling)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(bf2).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            and.b32 lo, $2, 0xFFFF;
            shr.b32 hi, $2, 16;
            shl.b32 lo, lo, 16;
            shl.b32 hi, hi, 16;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    f0 = llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)
    f1 = llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)
    return Float32(f0), Float32(f1)


@cute.jit
def _glm_next_cache_record_address(
    base: Int64,
    slot: Int64,
    block_stride: Int64,
    entry_stride: Int64,
    *,
    block_size: cutlass.Constexpr,
) -> Int64:
    """Resolve a flat slot without narrowing either scaled offset."""
    block_size64 = Int64(block_size)
    block_idx = slot // block_size64
    block_off = slot - block_idx * block_size64
    return base + block_idx * block_stride + block_off * entry_stride


class ConcatAndCacheNvfp4MlaFp8RopeKernel:
    """Per-token packed MLA record writer, including V4.1 indexed records.

    With ``has_rope=True``, each token uses the 368-byte KV_FP8_ROPE=1
    nvfp4_ds_mla record. With ``has_rope=False``, each token uses the 304-byte
    GLM_NEXT record and omits the RoPE lane. ``dsv41=True`` instead specializes
    the single-level group scales with their minimum floor and omits all bytes
    after the 288-byte E2M1-plus-E4M3 record.

    Thread mapping (128 threads/CTA): when ``dsv41=True, has_rope=False,
    per_token_scale=False``, four tokens share a CTA (1 warp/token, 32 lanes =
    32 groups) with 256-bit (32B-aligned), 128-bit (16B-aligned), or 32-bit
    global loads (coherent under active SM120 PDL). Otherwise one CTA writes
    one token: threads 0-31 quantize one 16-dim group each (eight coherent
    32-bit loads -> exact f32 promote -> E2M1 pack + E4M3 scale byte);
    threads 0-11 zero the [292, 304) pad; thread 32 quantizes the RoPE lane
    to E4M3 with one fp32 per-token scale.
    """

    def __init__(
        self,
        block_size: int,
        is_bf16: bool,
        per_token_scale: bool = False,
        has_rope: bool = True,
        dsv41: bool = False,
        *,
        use_pdl: bool = False,
    ):
        self.block_size = int(block_size)
        self.is_bf16 = bool(is_bf16)
        self.per_token_scale = bool(per_token_scale)
        self.has_rope = bool(has_rope)
        self.dsv41 = bool(dsv41)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        kv_c: cute.Tensor,  # (num_tokens, 512) bf16/f16
        k_pe: cute.Tensor,  # (num_tokens, 64) bf16/f16
        kv_cache: cute.Tensor,  # (num_blocks, block_size, 368) u8
        slot_mapping: cute.Tensor,  # (num_tokens, 1) int64
        kv_c_stride: Int64,  # kv_c.stride(0), elements
        k_pe_stride: Int64,  # k_pe.stride(0), elements
        block_stride: Int64,  # kv_cache.stride(0), bytes
        entry_stride: Int64,  # kv_cache.stride(1), bytes
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (
            ((num_tokens.to(Int64) + Int64(3)) // Int64(4)).to(Int32)
            if cutlass.const_expr(
                self.dsv41 and not self.has_rope and not self.per_token_scale
            )
            else num_tokens
        )
        self.kernel(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            kv_c_stride,
            k_pe_stride,
            block_stride,
            entry_stride,
            slot_capacity,
            num_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        kv_c: cute.Tensor,
        k_pe: cute.Tensor,
        kv_cache: cute.Tensor,
        slot_mapping: cute.Tensor,
        kv_c_stride: Int64,
        k_pe_stride: Int64,
        block_stride: Int64,
        entry_stride: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        if cutlass.const_expr(
            self.dsv41 and not self.has_rope and not self.per_token_scale
        ):
            # 4 tokens per 128-thread CTA (1 warp per token, 32 lanes = 32 groups).
            warp_id = tid >> Int32(5)
            lane = tid & Int32(31)
            token = Int32(bidx) * Int32(4) + warp_id
            if token < num_tokens:
                slot = Int64(slot_mapping[token])
                if (slot >= Int64(0)) & (slot < slot_capacity):
                    dst = _glm_next_cache_record_address(
                        get_ptr_as_int64(kv_cache, 0),
                        slot,
                        block_stride,
                        entry_stride,
                        block_size=self.block_size,
                    )
                    src_elem = token.to(Int64) * kv_c_stride + lane.to(Int64) * Int64(
                        _GROUP_SIZE
                    )
                    src_addr = get_ptr_as_int64(kv_c, src_elem)
                    vals = cute.make_rmem_tensor((_GROUP_SIZE,), Float32)
                    if (src_addr & Int64(31)) == Int64(0):
                        if cutlass.const_expr(self.use_pdl):
                            w0, w1, w2, w3, w4, w5, w6, w7 = _ld_global_v8_u32(src_addr)
                        else:
                            w0, w1, w2, w3, w4, w5, w6, w7 = _ld_global_nc_v8_u32(
                                src_addr
                            )
                        pairs = (w0, w1, w2, w3, w4, w5, w6, w7)
                        for i in cutlass.range_constexpr(_GROUP_SIZE // 2):
                            if cutlass.const_expr(self.is_bf16):
                                f0, f1 = _bf16x2_to_f32x2(pairs[i])
                            else:
                                f0, f1 = f16x2_to_f32x2(pairs[i])
                            vals[2 * i] = f0
                            vals[2 * i + 1] = f1
                    elif (src_addr & Int64(15)) == Int64(0):
                        if cutlass.const_expr(self.use_pdl):
                            w0, w1, w2, w3 = ld_global_v4_u32(src_addr)
                            w4, w5, w6, w7 = ld_global_v4_u32(src_addr + Int64(16))
                        else:
                            w0, w1, w2, w3 = ld_global_nc_v4_u32(src_addr)
                            w4, w5, w6, w7 = ld_global_nc_v4_u32(src_addr + Int64(16))
                        pairs = (w0, w1, w2, w3, w4, w5, w6, w7)
                        for i in cutlass.range_constexpr(_GROUP_SIZE // 2):
                            if cutlass.const_expr(self.is_bf16):
                                f0, f1 = _bf16x2_to_f32x2(pairs[i])
                            else:
                                f0, f1 = f16x2_to_f32x2(pairs[i])
                            vals[2 * i] = f0
                            vals[2 * i + 1] = f1
                    else:
                        for i in cutlass.range_constexpr(_GROUP_SIZE // 2):
                            pair = ld_global_u32(src_addr + Int64(4 * i))
                            if cutlass.const_expr(self.is_bf16):
                                f0, f1 = _bf16x2_to_f32x2(pair)
                            else:
                                f0, f1 = f16x2_to_f32x2(pair)
                            vals[2 * i] = f0
                            vals[2 * i + 1] = f1
                    group_amax = max_abs_16(vals)
                    group_amax = fmax_f32(group_amax, Float32(6.0 * 2.0**-9))
                    scale_f32 = div_rn_f32(group_amax, Float32(6.0))
                    scale_u32 = cvt_f32_to_e4m3(scale_f32)
                    decoded_scale = cvt_e4m3_to_f32_via_f16(scale_u32)
                    packed64 = Uint64(0)
                    if decoded_scale != Float32(0.0):
                        packed64 = quantize_and_pack_16_div_rn(vals, decoded_scale)
                    st_global_u64(dst + lane.to(Int64) * Int64(8), packed64)
                    st_global_u8(
                        dst + Int64(_NOPE_BYTES) + lane.to(Int64),
                        cutlass.Uint8(scale_u32 & Uint32(0xFF)),
                    )
            if cutlass.const_expr(self.use_pdl):
                cute.arch.sync_threads()
                cute.arch.griddepcontrol_launch_dependents()
            return

        token = Int32(bidx)

        slot = Int64(slot_mapping[token])
        if (slot >= Int64(0)) & (slot < slot_capacity):
            dst = _glm_next_cache_record_address(
                get_ptr_as_int64(kv_cache, 0),
                slot,
                block_stride,
                entry_stride,
                block_size=self.block_size,
            )

            # --- NoPE: one 16-dim group per thread -> 8 B E2M1 + 1 scale byte.
            if tid < Int32(_NUM_GROUPS):
                src_elem = token.to(Int64) * kv_c_stride + tid.to(Int64) * Int64(
                    _GROUP_SIZE
                )
                vals = cute.make_rmem_tensor((_GROUP_SIZE,), Float32)
                for i in cutlass.range_constexpr(_GROUP_SIZE // 2):
                    pair = ld_global_u32(
                        get_ptr_as_int64(kv_c, src_elem + Int64(2 * i))
                    )
                    if cutlass.const_expr(self.is_bf16):
                        f0, f1 = _bf16x2_to_f32x2(pair)
                    else:
                        f0, f1 = f16x2_to_f32x2(pair)
                    vals[2 * i] = f0
                    vals[2 * i + 1] = f1

                group_amax = max_abs_16(vals)
                if cutlass.const_expr(self.per_token_scale):
                    # Two-level NVFP4: warp-reduce the 32 group amaxes to the
                    # token amax (threads 0-31 are exactly warp 0), derive
                    # s_t = token_amax/(6*448) so the largest group's E4M3
                    # scale byte encodes 448 (top of range, no subnormals),
                    # and quantize every group relative to s_t.  Lane 0
                    # stores s_t fp32 at [292, 296) for the readers.
                    token_amax = group_amax
                    tmp = cute.arch.shuffle_sync_bfly(token_amax, offset=1)
                    token_amax = fmax_f32(token_amax, tmp)
                    tmp = cute.arch.shuffle_sync_bfly(token_amax, offset=2)
                    token_amax = fmax_f32(token_amax, tmp)
                    tmp = cute.arch.shuffle_sync_bfly(token_amax, offset=4)
                    token_amax = fmax_f32(token_amax, tmp)
                    tmp = cute.arch.shuffle_sync_bfly(token_amax, offset=8)
                    token_amax = fmax_f32(token_amax, tmp)
                    tmp = cute.arch.shuffle_sync_bfly(token_amax, offset=16)
                    token_amax = fmax_f32(token_amax, tmp)
                    latent_scale = token_amax * Float32(_TWO_LEVEL_RCP)
                    if tid == Int32(0):
                        st_global_f32(dst + Int64(_LATENT_SCALE_OFFSET), latent_scale)
                    scale_u32 = Uint32(0)
                    packed64 = Uint64(0)
                    if latent_scale != Float32(0.0):
                        inv_latent = rcp_approx_ftz(latent_scale)
                        scale_f32 = (group_amax * inv_latent) * rcp_approx_ftz(
                            Float32(6.0)
                        )
                        scale_u32 = cvt_f32_to_e4m3(scale_f32)
                        decoded_scale = cvt_e4m3_to_f32_via_f16(scale_u32)
                        if decoded_scale != Float32(0.0):
                            packed64 = quantize_and_pack_16_fast(
                                vals, rcp_approx_ftz(decoded_scale) * inv_latent
                            )
                    st_global_u64(dst + tid.to(Int64) * Int64(8), packed64)
                    st_global_u8(
                        dst + Int64(_NOPE_BYTES) + tid.to(Int64),
                        cutlass.Uint8(scale_u32 & Uint32(0xFF)),
                    )
                else:
                    # NVFP4 block quant at global scale 1.0: scale byte =
                    # e4m3(amax/6); values scaled by rcp.approx.ftz of the
                    # hardware-exact decode of that byte (what the reader
                    # multiplies back), then satfinite E2M1.
                    if cutlass.const_expr(self.dsv41):
                        # DeepSeek-V4.1 reference fp4_quant_kernel: IEEE amax/6.
                        group_amax = fmax_f32(group_amax, Float32(6.0 * 2.0**-9))
                        scale_f32 = div_rn_f32(group_amax, Float32(6.0))
                    else:
                        scale_f32 = group_amax * rcp_approx_ftz(Float32(6.0))
                    scale_u32 = cvt_f32_to_e4m3(scale_f32)
                    decoded_scale = cvt_e4m3_to_f32_via_f16(scale_u32)
                    packed64 = Uint64(0)
                    if decoded_scale != Float32(0.0):
                        if cutlass.const_expr(self.dsv41):
                            # x / s, not x * (1/s): the rounded reciprocal moves
                            # exact E2M1 midpoints off their ties-to-even.
                            packed64 = quantize_and_pack_16_div_rn(vals, decoded_scale)
                        else:
                            inv_scale = rcp_approx_ftz(decoded_scale)
                            packed64 = quantize_and_pack_16_fast(vals, inv_scale)
                    st_global_u64(dst + tid.to(Int64) * Int64(8), packed64)
                    st_global_u8(
                        dst + Int64(_NOPE_BYTES) + tid.to(Int64),
                        cutlass.Uint8(scale_u32 & Uint32(0xFF)),
                    )

            # --- Zero pad: [292, 304) in static mode; [296, 304) when the
            # per-token latent scale occupies [292, 296).
            if cutlass.const_expr(self.per_token_scale and not self.dsv41):
                if tid < Int32(_PAD_BYTES - _LATENT_SCALE_BYTES):
                    st_global_u8(
                        dst + Int64(_PAD_OFFSET + _LATENT_SCALE_BYTES) + tid.to(Int64),
                        cutlass.Uint8(0),
                    )
            elif cutlass.const_expr(not self.dsv41):
                if tid < Int32(_PAD_BYTES):
                    st_global_u8(
                        dst + Int64(_PAD_OFFSET) + tid.to(Int64),
                        cutlass.Uint8(0),
                    )

            if cutlass.const_expr(not self.has_rope and not self.dsv41):
                if tid == Int32(_NUM_GROUPS):
                    st_global_u32(dst + Int64(_ROPE_SCALE_OFFSET), Uint32(0))

            # --- RoPE lane: amax -> fp32 scale at [288, 292) -> satfinite
            # E4M3 bytes at [304, 368).
            if cutlass.const_expr(self.has_rope) and tid == Int32(_NUM_GROUPS):
                rope_vals = cute.make_rmem_tensor((_PE_DIM,), Float32)
                for i in cutlass.range_constexpr(_PE_DIM // 2):
                    pair = ld_global_u32(
                        get_ptr_as_int64(
                            k_pe,
                            token.to(Int64) * k_pe_stride + Int64(2 * i),
                        )
                    )
                    if cutlass.const_expr(self.is_bf16):
                        f0, f1 = _bf16x2_to_f32x2(pair)
                    else:
                        f0, f1 = f16x2_to_f32x2(pair)
                    rope_vals[2 * i] = f0
                    rope_vals[2 * i + 1] = f1
                rope_amax = Float32(0.0)
                for i in cutlass.range_constexpr(_PE_DIM):
                    rope_amax = fmax_f32(rope_amax, fabs_f32(rope_vals[i]))
                rope_scale = rope_amax * Float32(_E4M3_MAX_RCP)
                st_global_f32(dst + Int64(_ROPE_SCALE_OFFSET), rope_scale)
                for w in cutlass.range_constexpr(_PE_DIM // 8):
                    q8 = Uint64(0)
                    if rope_scale != Float32(0.0):
                        inv = rcp_approx_ftz(rope_scale)
                        lo = cvt_f32x4_to_e4m3x4(
                            rope_vals[8 * w + 0] * inv,
                            rope_vals[8 * w + 1] * inv,
                            rope_vals[8 * w + 2] * inv,
                            rope_vals[8 * w + 3] * inv,
                        )
                        hi = cvt_f32x4_to_e4m3x4(
                            rope_vals[8 * w + 4] * inv,
                            rope_vals[8 * w + 5] * inv,
                            rope_vals[8 * w + 6] * inv,
                            rope_vals[8 * w + 7] * inv,
                        )
                        q8 = lo.to(Uint64) | (hi.to(Uint64) << Uint64(32))
                    st_global_u64(dst + Int64(_ROPE_OFFSET + 8 * w), q8)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class DeepSeekV4CacheWriter:
    """Write FP8 noPE, BF16 RoPE, and the page-local UE8M0 footer."""

    def __init__(self, page_size: int):
        self.page_size = int(page_size)

    @cute.jit
    def __call__(
        self,
        values: cute.Tensor,
        cache: cute.Tensor,
        slots: cute.Tensor,
        value_stride: Int64,
        page_stride: Int64,
        entry_stride: Int64,
        capacity: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(values, cache, slots, value_stride, page_stride, capacity).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        values: cute.Tensor,
        cache: cute.Tensor,
        slots: cute.Tensor,
        value_stride: Int64,
        page_stride: Int64,
        capacity: Int64,
    ):
        token, _, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        slot = Int64(slots[token])
        if slot >= Int64(0) and slot < capacity:
            group, lane = Int32(thread) // 16, Int32(thread) % 16
            column = Int64(group * 64 + lane * 4)
            source = get_ptr_as_int64(values, Int64(token) * value_stride + column)
            pair01, pair23 = ld_global_u32(source), ld_global_u32(source + 4)
            page = get_ptr_as_int64(cache, 0) + (slot // self.page_size) * page_stride
            offset = slot % self.page_size
            payload = page + offset * 576
            scales = page + Int64(self.page_size * 576) + offset * 8
            if group < 7:
                v0, v1 = _bf16x2_to_f32x2(pair01)
                v2, v3 = _bf16x2_to_f32x2(pair23)
                maximum = fmax_f32(
                    fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                    fmax_f32(fabs_f32(v2), fabs_f32(v3)),
                )
                for distance in cutlass.range_constexpr(4):
                    maximum = fmax_f32(
                        maximum,
                        cute.arch.shuffle_sync_bfly(maximum, offset=1 << distance),
                    )
                scale, encoded = pow2_ceil_ue8m0(
                    fmax_f32(maximum, Float32(1e-4)) * Float32(_E4M3_MAX_RCP)
                )
                inverse = rcp_approx_ftz(scale)
                packed = cvt_f32x4_to_e4m3x4(
                    v0 * inverse, v1 * inverse, v2 * inverse, v3 * inverse
                )
                st_global_u32(payload + column, packed)
                if lane == 0:
                    st_global_u8(
                        scales + Int64(group), cutlass.Uint8(encoded & Uint32(0xFF))
                    )
            else:
                destination = payload + Int64(448) + Int64(lane) * 8
                st_global_u32(destination, pair01)
                st_global_u32(destination + 4, pair23)
                if lane == 0:
                    st_global_u8(scales + 7, cutlass.Uint8(0))


class ConcatAndCacheGlmNextMlaKernel:
    """BF16 to GLM_NEXT FP8, GLM_NSA FP8+RoPE, or V4.1 SWA E4M3+UE8M0 cache writer.

    Each warp owns one consecutive 128-dim quantization group.  Its 32 lanes
    load and store four adjacent values, reduce amax within the warp, and lane
    zero writes the group's FP32 scale. With ``has_rope=True`` (used by
    ``ConcatAndCacheGlmNsaMlaKernel``), warp 0 also copies 64 BF16 RoPE values
    verbatim into bytes [528, 656). V4.1 specializes this to 8-lane, 32-value
    groups and one pow2-ceil UE8M0 byte per group. There is one CTA per source
    token.
    """

    def __init__(
        self,
        block_size: int,
        dsv41: bool = False,
        *,
        use_pdl: bool = False,
        has_rope: bool = False,
    ):
        self.block_size = int(block_size)
        self.dsv41 = bool(dsv41)
        self.use_pdl = bool(use_pdl)
        self.has_rope = bool(has_rope)
        if self.has_rope and self.dsv41:
            raise ValueError("has_rope is unsupported for dsv41 SWA records")
        self.snapshot_tokens = 0
        self.group_size = 32 if dsv41 else _GLM_NEXT_GROUP_SIZE
        self.lanes_per_group = self.group_size // 4

    @cute.jit
    def __call__(
        self,
        kv_c: cute.Tensor,  # (num_tokens, 512) bf16
        kv_cache: cute.Tensor,  # (num_blocks, block_size, 528) u8
        slot_mapping: cute.Tensor,  # (num_tokens,) int32/int64
        kv_c_stride: Int64,  # kv_c.stride(0), elements
        block_stride: Int64,  # kv_cache.stride(0), bytes
        entry_stride: Int64,  # kv_cache.stride(1), bytes
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            kv_c,
            kv_cache,
            slot_mapping,
            kv_c_stride,
            block_stride,
            entry_stride,
            slot_capacity,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        kv_c: cute.Tensor,
        kv_cache: cute.Tensor,
        slot_mapping: cute.Tensor,
        kv_c_stride: Int64,
        block_stride: Int64,
        entry_stride: Int64,
        slot_capacity: Int64,
    ):
        token_idx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        self._write_record(
            kv_c,
            kv_cache,
            slot_mapping,
            kv_c_stride,
            block_stride,
            entry_stride,
            slot_capacity,
            Int32(token_idx),
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def _write_record(
        self,
        kv_c: cute.Tensor,
        kv_cache: cute.Tensor,
        slot_mapping: cute.Tensor,
        kv_c_stride: Int64,
        block_stride: Int64,
        entry_stride: Int64,
        slot_capacity: Int64,
        token: Int32,
        k_pe: cute.Tensor | None = None,
        k_pe_stride: Int64 | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        token64 = token.to(Int64)

        slot = Int64(slot_mapping[token])
        valid = (slot >= Int64(0)) & (slot < slot_capacity)
        if cutlass.const_expr(self.snapshot_tokens > 0):
            valid = valid & (
                slot % Int64(self.block_size) >= Int64(self.snapshot_tokens)
            )
        if valid:
            dst = _glm_next_cache_record_address(
                get_ptr_as_int64(kv_cache, 0),
                slot,
                block_stride,
                entry_stride,
                block_size=self.block_size,
            )

            group = tid // Int32(self.lanes_per_group)
            lane = tid - group * Int32(self.lanes_per_group)
            src_elem = (
                token64 * kv_c_stride
                + group.to(Int64) * Int64(self.group_size)
                + lane.to(Int64) * Int64(4)
            )
            pair01 = ld_global_u32(get_ptr_as_int64(kv_c, src_elem))
            pair23 = ld_global_u32(get_ptr_as_int64(kv_c, src_elem + Int64(2)))
            v0, v1 = _bf16x2_to_f32x2(pair01)
            v2, v3 = _bf16x2_to_f32x2(pair23)

            group_amax = fabs_f32(v0)
            group_amax = fmax_f32(group_amax, fabs_f32(v1))
            group_amax = fmax_f32(group_amax, fabs_f32(v2))
            group_amax = fmax_f32(group_amax, fabs_f32(v3))
            group_amax = fmax_f32(
                group_amax,
                cute.arch.shuffle_sync_bfly(group_amax, offset=1),
            )
            group_amax = fmax_f32(
                group_amax,
                cute.arch.shuffle_sync_bfly(group_amax, offset=2),
            )
            group_amax = fmax_f32(
                group_amax,
                cute.arch.shuffle_sync_bfly(group_amax, offset=4),
            )
            if cutlass.const_expr(not self.dsv41):
                group_amax = fmax_f32(
                    group_amax,
                    cute.arch.shuffle_sync_bfly(group_amax, offset=8),
                )
                group_amax = fmax_f32(
                    group_amax,
                    cute.arch.shuffle_sync_bfly(group_amax, offset=16),
                )

            if cutlass.const_expr(self.dsv41):
                scale, scale_byte = pow2_ceil_ue8m0(
                    fmax_f32(group_amax, Float32(1e-4)) * Float32(_E4M3_MAX_RCP)
                )
            else:
                # Preserve the GLM_NEXT zero-group unit scale.
                scale = Float32(1.0)
                if group_amax != Float32(0.0):
                    scale = group_amax * Float32(_GLM_NEXT_E4M3_MAX_RCP)
            inv_scale = rcp_approx_ftz(scale)
            packed = cvt_f32x4_to_e4m3x4(
                v0 * inv_scale,
                v1 * inv_scale,
                v2 * inv_scale,
                v3 * inv_scale,
            )
            st_global_u32(
                dst
                + group.to(Int64) * Int64(self.group_size)
                + lane.to(Int64) * Int64(4),
                packed,
            )
            if lane == Int32(0):
                if cutlass.const_expr(self.dsv41):
                    st_global_u8(
                        dst + Int64(_GLM_NEXT_SCALE_OFFSET) + group.to(Int64),
                        cutlass.Uint8(scale_byte & Uint32(0xFF)),
                    )
                else:
                    st_global_f32(
                        dst
                        + Int64(_GLM_NEXT_SCALE_OFFSET)
                        + group.to(Int64) * Int64(4),
                        scale,
                    )
            if cutlass.const_expr(self.has_rope):
                if tid < Int32(_GLM_NSA_ROPE_DIM // 2):
                    rope_pair = ld_global_u32(
                        get_ptr_as_int64(
                            k_pe,
                            token64 * k_pe_stride + tid.to(Int64) * Int64(2),
                        )
                    )
                    st_global_u32(
                        dst + Int64(_GLM_NSA_ROPE_OFFSET) + tid.to(Int64) * Int64(4),
                        rope_pair,
                    )


class ConcatAndCacheGlmNsaMlaKernel(ConcatAndCacheGlmNextMlaKernel):
    """BF16 latent and BF16 RoPE writer for 656-byte GLM_NSA FP8 records.

    Specializes ``ConcatAndCacheGlmNextMlaKernel`` with ``has_rope=True``.
    All four warps quantize the 512-dim latent and write its four inline FP32
    group scales into bytes [0, 528); warp 0 copies the 64 BF16 RoPE values
    verbatim into bytes [528, 656) (32 lanes x 4 bytes, zero extra threads or
    shared memory).
    """

    def __init__(self, block_size: int, *, use_pdl: bool = False):
        super().__init__(block_size, dsv41=False, use_pdl=use_pdl, has_rope=True)

    @cute.jit
    def __call__(
        self,
        kv_c: cute.Tensor,  # (num_tokens, 512) bf16
        k_pe: cute.Tensor,  # (num_tokens, 64) bf16
        kv_cache: cute.Tensor,  # (num_blocks, block_size, 656) u8
        slot_mapping: cute.Tensor,  # (num_tokens,) int32/int64
        kv_c_stride: Int64,  # kv_c.stride(0), elements
        k_pe_stride: Int64,  # k_pe.stride(0), elements
        block_stride: Int64,  # kv_cache.stride(0), bytes
        entry_stride: Int64,  # kv_cache.stride(1), bytes
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel_with_rope(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            kv_c_stride,
            k_pe_stride,
            block_stride,
            entry_stride,
            slot_capacity,
        ).launch(
            grid=(num_tokens, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel_with_rope(
        self,
        kv_c: cute.Tensor,
        k_pe: cute.Tensor,
        kv_cache: cute.Tensor,
        slot_mapping: cute.Tensor,
        kv_c_stride: Int64,
        k_pe_stride: Int64,
        block_stride: Int64,
        entry_stride: Int64,
        slot_capacity: Int64,
    ):
        token_idx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        self._write_record(
            kv_c,
            kv_cache,
            slot_mapping,
            kv_c_stride,
            block_stride,
            entry_stride,
            slot_capacity,
            Int32(token_idx),
            k_pe=k_pe,
            k_pe_stride=k_pe_stride,
        )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class SnapshotAndCacheDsv41SwaKernel(ConcatAndCacheGlmNextMlaKernel):
    """Copy immutable ring bytes and encode appended records into disjoint ranges."""

    def __init__(self, block_size: int, snapshot_tokens: int, *, use_pdl: bool = False):
        super().__init__(block_size, dsv41=True, use_pdl=use_pdl)
        self.snapshot_tokens = snapshot_tokens
        total_bytes = snapshot_tokens * 528
        self.wide_copy = (total_bytes % 2048) == 0
        self.copy_tiles = total_bytes // (2048 if self.wide_copy else 1024)

    @cute.jit
    def __call__(
        self,
        kv_c: cute.Tensor,
        cache: cute.Tensor,
        slots: cute.Tensor,
        history: cute.Tensor,
        history_rows: cute.Tensor,
        kv_stride: Int64,
        cache_stride: Int64,
        history_stride: Int64,
        history_capacity: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
        num_requests: Int32,
        stream: cuda.CUstream,
    ):
        self.snapshot_append(
            kv_c,
            cache,
            slots,
            history,
            history_rows,
            kv_stride,
            cache_stride,
            history_stride,
            history_capacity,
            slot_capacity,
            num_requests,
        ).launch(
            grid=(num_requests * Int32(self.copy_tiles) + num_tokens, 1, 1),
            block=[_THREADS, 1, 1],
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def snapshot_append(
        self,
        kv_c: cute.Tensor,
        cache: cute.Tensor,
        slots: cute.Tensor,
        history: cute.Tensor,
        history_rows: cute.Tensor,
        kv_stride: Int64,
        cache_stride: Int64,
        history_stride: Int64,
        history_capacity: Int64,
        slot_capacity: Int64,
        num_requests: Int32,
    ):
        task, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        copies = num_requests * Int32(self.copy_tiles)
        if cutlass.const_expr(self.use_pdl):
            # Must wait before writing destination ``cache`` (and reading ``history_rows``):
            # under compiled memory pooling (e.g. Inductor pool0), ``cache`` may alias the
            # immediately preceding PDL producer's dead workspace/inputs (such as mla_qkv_reduce_norm
            # split-K partials), causing a WAR race if copy CTAs store before the producer finishes.
            cute.arch.griddepcontrol_wait()
        if task < copies:
            request = task // Int32(self.copy_tiles)
            tile = task % Int32(self.copy_tiles)
            state = Int64(history_rows[request])
            if (state >= Int64(0)) & (state < history_capacity):
                if cutlass.const_expr(self.wide_copy):
                    offset = Int64(tile) * Int64(2048) + Int64(tid) * Int64(16)
                    source = (
                        get_ptr_as_int64(history, 0) + state * history_stride + offset
                    )
                    destination = (
                        get_ptr_as_int64(cache, 0)
                        + Int64(request) * cache_stride
                        + offset
                    )
                    v0, v1, v2, v3 = ld_global_v4_u32(source)
                    st_global_v4_u32(destination, v0, v1, v2, v3)
                else:
                    if Int32(tid) < Int32(64):
                        offset = Int64(tile) * Int64(1024) + Int64(tid) * Int64(16)
                        source = (
                            get_ptr_as_int64(history, 0)
                            + state * history_stride
                            + offset
                        )
                        destination = (
                            get_ptr_as_int64(cache, 0)
                            + Int64(request) * cache_stride
                            + offset
                        )
                        v0, v1, v2, v3 = ld_global_v4_u32(source)
                        st_global_v4_u32(destination, v0, v1, v2, v3)
        else:
            self._write_record(
                kv_c,
                cache,
                slots,
                kv_stride,
                cache_stride,
                Int64(528),
                slot_capacity,
                Int32(task - copies),
            )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@lru_cache(maxsize=None)
def _build_concat_and_cache_nvfp4_mla_fp8_rope_kernel(
    block_size: int,
    is_bf16: bool,
    per_token_scale: bool = False,
    has_rope: bool = True,
    *,
    use_pdl: bool = False,
) -> ConcatAndCacheNvfp4MlaFp8RopeKernel:
    return ConcatAndCacheNvfp4MlaFp8RopeKernel(
        block_size, is_bf16, per_token_scale, has_rope, use_pdl=use_pdl
    )


def clear_nvfp4_mla_fp8_rope_kv_cache_kernel_cache() -> None:
    _build_concat_and_cache_nvfp4_mla_fp8_rope_kernel.cache_clear()
    _build_compressed_cache_writer.cache_clear()
    _build_snapshot_cache_writer.cache_clear()
    with _GLM_NEXT_WRITER_LOCK:
        _NVFP4_WRITER_COMPILED.clear()


@lru_cache(maxsize=None)
def _build_concat_and_cache_glm_next_mla_kernel(
    block_size: int,
    *,
    use_pdl: bool = False,
) -> ConcatAndCacheGlmNextMlaKernel:
    return ConcatAndCacheGlmNextMlaKernel(block_size, use_pdl=use_pdl)


@lru_cache(maxsize=None)
def _build_concat_and_cache_glm_nsa_mla_kernel(
    block_size: int,
    *,
    use_pdl: bool = False,
) -> ConcatAndCacheGlmNsaMlaKernel:
    return ConcatAndCacheGlmNsaMlaKernel(block_size, use_pdl=use_pdl)


def clear_glm_nsa_mla_kv_cache_kernel_cache() -> None:
    _build_concat_and_cache_glm_nsa_mla_kernel.cache_clear()
    with _GLM_NEXT_WRITER_LOCK:
        _GLM_NSA_WRITER_COMPILED.clear()


def clear_glm_next_mla_kv_cache_kernel_cache() -> None:
    _build_concat_and_cache_glm_next_mla_kernel.cache_clear()
    _build_concat_and_cache_glm_nsa_mla_kernel.cache_clear()
    _build_concat_and_cache_nvfp4_mla_fp8_rope_kernel.cache_clear()
    _build_compressed_cache_writer.cache_clear()
    _build_snapshot_cache_writer.cache_clear()
    with _GLM_NEXT_WRITER_LOCK:
        _GLM_NEXT_WRITER_COMPILED.clear()
        _GLM_NSA_WRITER_COMPILED.clear()
        _NVFP4_WRITER_COMPILED.clear()


def _torch_to_cutlass_dtype(dtype: torch.dtype) -> type[cutlass.Numeric]:
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    if dtype == torch.uint8:
        return cutlass.Uint8
    if dtype == torch.int32:
        return cutlass.Int32
    if dtype == torch.int64:
        return cutlass.Int64
    raise TypeError(f"unsupported dtype {dtype}")


def _to_kernel_tensor(
    tensor: torch.Tensor,
    *,
    assumed_align: int,
    leading_dim: int,
) -> cute.Tensor:
    if hasattr(tensor, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            _torch_to_cutlass_dtype(tensor.dtype),
            tuple(cute.sym_int(32) for _ in tensor.shape),
            tuple(
                1 if index == leading_dim else cute.sym_int(64)
                for index in range(tensor.ndim)
            ),
            assumed_align=assumed_align,
        )
    cute_tensor = from_dlpack(tensor, assumed_align=assumed_align)
    cute_tensor.element_type = _torch_to_cutlass_dtype(tensor.dtype)
    return cute_tensor.mark_layout_dynamic(leading_dim=leading_dim)


def _glm_next_cache_byte_offset(
    slot: int,
    *,
    block_size: int,
    block_stride: int,
    entry_stride: int = _GLM_NEXT_RECORD_BYTES,
) -> int:
    """Host mirror of the writer's Int64 slot-to-byte address calculation."""
    if slot < 0:
        raise ValueError("slot must be non-negative")
    if block_size <= 0 or block_stride <= 0 or entry_stride <= 0:
        raise ValueError("cache strides and block_size must be positive")
    block_idx, block_off = divmod(int(slot), int(block_size))
    return block_idx * int(block_stride) + block_off * int(entry_stride)


def _glm_next_cache_writer_signature(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    max_tokens: int | None = None,
) -> tuple[int, int, torch.dtype, bool]:
    device_index = kv_c.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return (
        int(device_index),
        int(kv_cache.shape[1]),
        slot_mapping.dtype,
        _cache_writer_pdl_enabled(kv_c.device, num_tokens=max_tokens),
    )


def _glm_next_cache_writer_args(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[object, ...]:
    num_tokens = int(slot_mapping.shape[0])
    block_size = int(kv_cache.shape[1])
    slot_capacity = int(kv_cache.shape[0]) * block_size
    return (
        _to_kernel_tensor(kv_c, assumed_align=4, leading_dim=1),
        _to_kernel_tensor(kv_cache, assumed_align=16, leading_dim=2),
        _to_kernel_tensor(
            slot_mapping,
            assumed_align=8 if slot_mapping.dtype == torch.int64 else 4,
            leading_dim=0,
        ),
        Int64(int(kv_c.stride(0))),
        Int64(int(kv_cache.stride(0))),
        Int64(int(kv_cache.stride(1))),
        Int64(slot_capacity),
        Int32(num_tokens),
        current_cuda_stream(),
    )


def _glm_next_cache_writer_launch(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    use_pdl: bool | None = None,
) -> tuple[object, tuple[object, ...], KernelCompileSpec]:
    num_tokens = int(slot_mapping.shape[0])
    block_size = int(kv_cache.shape[1])
    resolved_pdl = (
        _cache_writer_pdl_enabled(kv_c.device, num_tokens=num_tokens)
        if use_pdl is None
        else bool(use_pdl)
    )
    kernel = _build_concat_and_cache_glm_next_mla_kernel(
        block_size, use_pdl=resolved_pdl
    )
    args = _glm_next_cache_writer_args(kv_c, kv_cache, slot_mapping)
    cache_key = (
        tensor_compile_fact("kv_c", kv_c, dynamic_dims=(0,), dynamic_strides=(0,)),
        tensor_compile_fact(
            "kv_cache",
            kv_cache,
            dynamic_dims=(0,),
            dynamic_strides=(0,),
        ),
        tensor_compile_fact("slot_mapping", slot_mapping, dynamic_dims=(0,)),
        block_size,
        int(resolved_pdl),
    )
    spec = KernelCompileSpec.from_key(
        "attention.mla.glm_next_kv_cache",
        2,
        cache_key,
        labels=("kv_c", "kv_cache", "slot_mapping", "block_size", "use_pdl"),
    )
    return kernel, args, spec


def _compile_glm_next_mla_cache_writer(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    max_tokens: int | None = None,
) -> object:
    signature = _glm_next_cache_writer_signature(
        kv_c, kv_cache, slot_mapping, max_tokens=max_tokens
    )
    with _GLM_NEXT_WRITER_LOCK:
        compiled = _GLM_NEXT_WRITER_COMPILED.get(signature)
    if compiled is None:
        kernel, args, spec = _glm_next_cache_writer_launch(
            kv_c, kv_cache, slot_mapping, use_pdl=signature[3]
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _GLM_NEXT_WRITER_LOCK:
            _GLM_NEXT_WRITER_COMPILED[signature] = compiled
    return compiled


def _concat_and_cache_glm_next_mla_flat_launch(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    if int(slot_mapping.shape[0]) == 0:
        return
    # Flat op keeps use_pdl device-constant (max_tokens=None) so warming up on
    # one batch size and capturing a CUDA graph at another never misses cache.
    signature = _glm_next_cache_writer_signature(
        kv_c, kv_cache, slot_mapping, max_tokens=None
    )
    with _GLM_NEXT_WRITER_LOCK:
        compiled = _GLM_NEXT_WRITER_COMPILED.get(signature)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GLM_NEXT cache-writer compile miss during CUDA graph capture; "
                "prepare its exact writer specialization before capture"
            )
        compiled = _compile_glm_next_mla_cache_writer(
            kv_c, kv_cache, slot_mapping, max_tokens=None
        )
    args = _glm_next_cache_writer_args(kv_c, kv_cache, slot_mapping)
    run_compiled(compiled, args)


@torch.library.custom_op(
    "b12x::concat_and_cache_glm_next_mla",
    mutates_args=("kv_cache",),
)
def _concat_and_cache_glm_next_mla_op(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _validate_glm_next_mla_cache_writer_args(
        kv_c, kv_cache, slot_mapping, expected_record_bytes=_GLM_NEXT_RECORD_BYTES
    )
    _concat_and_cache_glm_next_mla_flat_launch(kv_c, kv_cache, slot_mapping)


@_concat_and_cache_glm_next_mla_op.register_fake
def _concat_and_cache_glm_next_mla_fake(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _validate_glm_next_mla_cache_writer_args(
        kv_c,
        kv_cache,
        slot_mapping,
        expected_record_bytes=_GLM_NEXT_RECORD_BYTES,
        metadata_only=True,
    )


def _concrete_int(value: object) -> int | None:
    """Return a concrete Python int, or None for symbolic SymInt values."""
    if isinstance(value, torch.SymInt):
        return None
    return int(value)


def _base_aligned(value: torch.Tensor, alignment: int) -> bool:
    if hasattr(value, "fake_mode") or value.is_meta:
        offset = _concrete_int(value.storage_offset())
        return offset is None or offset * value.element_size() % alignment == 0
    return value.data_ptr() % alignment == 0


def _tensor_byte_span(value: torch.Tensor) -> tuple[int, int] | None:
    """Return the half-open byte bounds of a view with addressable elements."""
    if hasattr(value, "fake_mode") or value.is_meta or value.numel() == 0:
        return None
    base = value.data_ptr()
    elem = value.element_size()
    min_off = max_off = 0
    for size, stride in zip(value.shape, value.stride(), strict=True):
        if size > 1:
            delta = (size - 1) * stride
            if delta < 0:
                min_off += delta
            else:
                max_off += delta
    return base + min_off * elem, base + (max_off + 1) * elem


def _cache_operand_disjoint(
    cache_span: tuple[int, int],
    operand: torch.Tensor,
    *,
    page_stride: int,
    written_page_bytes: int,
) -> bool:
    operand_span = _tensor_byte_span(operand)
    if operand_span is None:
        return True
    c_start, c_end = cache_span
    o_start, o_end = operand_span
    if o_end <= c_start or c_end <= o_start:
        return True
    if not 0 < written_page_bytes < page_stride:
        return False

    if o_start >= c_start:
        rel_start = o_start - c_start
        rel_last = o_end - 1 - c_start
        if (
            rel_start // page_stride == rel_last // page_stride
            and rel_start % page_stride >= written_page_bytes
        ):
            return True

    if (
        operand.ndim in (2, 3)
        and operand.stride(-1) == 1
        and (operand.ndim == 2 or operand.stride(1) == operand.shape[2])
        and operand.stride(0) != 0
    ):
        # All row starts have the same offset from page starts modulo the
        # pitch gcd. A row must fit between the payload and the next period.
        elem = operand.element_size()
        row_bytes = math.prod(operand.shape[1:]) * elem
        pitch = abs(int(operand.stride(0)) * elem)
        period = math.gcd(page_stride, pitch)
        offset = (operand.data_ptr() - c_start) % period
        return written_page_bytes <= offset <= period - row_bytes
    return False


def _validate_cache_operand_disjointness(
    cache: torch.Tensor,
    *operands: torch.Tensor,
    page_stride: int = 0,
    written_page_bytes: int = 0,
    label: str = "kv_cache",
) -> None:
    cache_span = _tensor_byte_span(cache)
    if cache_span is None:
        return
    if written_page_bytes and cache.shape[0] == 1:
        # A single page has no next page, regardless of its stored stride.
        cache_span = (cache_span[0], cache_span[0] + written_page_bytes)
    for operand in operands:
        if not _cache_operand_disjoint(
            cache_span,
            operand,
            page_stride=page_stride,
            written_page_bytes=written_page_bytes,
        ):
            raise ValueError(
                f"{label} destination must not overlap its read-only operands"
            )


def _validate_paged_cache_layout(
    kv_cache: torch.Tensor, num_tokens: int | None, *, packed: bool
) -> tuple[int, int]:
    """Return the page pitch and the span through the last record."""
    num_pages, page_size, record_bytes = (_concrete_int(dim) for dim in kv_cache.shape)
    page_stride, record_stride, inner_stride = (
        _concrete_int(stride) for stride in kv_cache.stride()
    )
    if inner_stride is not None and inner_stride != 1:
        raise ValueError("kv_cache records must be innermost-contiguous")
    if (
        packed
        and page_size is not None
        and record_stride is not None
        and record_bytes is not None
        and page_size > 1
        and record_stride != record_bytes
    ):
        raise ValueError("kv_cache must have packed semantic records")
    # Singleton axes never contribute to a slot address.
    bad_page_align = (
        num_pages is not None
        and page_stride is not None
        and num_pages > 1
        and page_stride % 16 != 0
    )
    bad_record_align = (
        page_size is not None
        and record_stride is not None
        and page_size > 1
        and record_stride % 16 != 0
    )
    if not _base_aligned(kv_cache, 16) or bad_page_align or bad_record_align:
        raise ValueError("kv_cache records must be 16-byte aligned")
    if (
        page_size is not None
        and record_stride is not None
        and record_bytes is not None
        and page_size > 1
        and record_stride < record_bytes
    ):
        raise ValueError("kv_cache record stride must cover the entire record")
    if num_tokens is not None and num_tokens >= 2**31:
        raise ValueError("slot_mapping token count must fit in int32 launch geometry")
    if (
        num_pages is None
        or page_size is None
        or record_bytes is None
        or page_stride is None
        or record_stride is None
    ):
        return 0, 0
    written_page_bytes = (page_size - 1) * record_stride + record_bytes
    if num_pages > 1 and page_stride < written_page_bytes:
        raise ValueError("kv_cache page stride must cover every record in the page")
    if num_pages * page_size >= 2**63 or (
        num_pages > 1 and num_pages * page_stride >= 2**63
    ):
        raise ValueError("kv_cache slot capacity and byte offsets must fit in int64")
    return (page_stride if num_pages > 1 else written_page_bytes), written_page_bytes


def _validate_glm_next_mla_cache_writer_args(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    expected_record_bytes: int | None = None,
    metadata_only: bool = False,
) -> None:
    """Validate the fixed-buffer GLM_NEXT cache-writer contract."""
    kv_c_dim = _concrete_int(kv_c.shape[1]) if kv_c.ndim == 2 else None
    if kv_c.ndim != 2 or (kv_c_dim is not None and kv_c_dim != _GLM_NEXT_LATENT_DIM):
        raise ValueError(
            "kv_c must be (num_tokens, "
            f"{_GLM_NEXT_LATENT_DIM}), got {tuple(kv_c.shape)}"
        )
    if kv_c.dtype != torch.bfloat16:
        raise TypeError(f"kv_c must be BF16, got {kv_c.dtype}")
    record_bytes = _concrete_int(kv_cache.shape[-1]) if kv_cache.ndim == 3 else -1
    if (
        kv_cache.ndim == 3
        and expected_record_bytes is not None
        and record_bytes is not None
        and record_bytes != expected_record_bytes
    ):
        fmt = "FP8" if expected_record_bytes == _GLM_NEXT_RECORD_BYTES else "NVFP4"
        raise ValueError(
            f"GLM_NEXT {fmt} writer requires {expected_record_bytes}-byte records, got {record_bytes}"
        )
    if kv_cache.ndim != 3 or (
        record_bytes is not None
        and record_bytes
        not in (
            _GLM_NEXT_RECORD_BYTES,
            _GLM_NEXT_NVFP4_RECORD_BYTES,
        )
    ):
        raise ValueError(
            "kv_cache must be (num_pages, page_size, "
            f"{_GLM_NEXT_RECORD_BYTES}|{_GLM_NEXT_NVFP4_RECORD_BYTES}) uint8, "
            f"got {tuple(kv_cache.shape)}"
        )
    num_pages = _concrete_int(kv_cache.shape[0])
    page_size = _concrete_int(kv_cache.shape[1])
    if (num_pages is not None and num_pages <= 0) or (
        page_size is not None and page_size <= 0
    ):
        raise ValueError("kv_cache num_pages and page_size must be positive")
    if kv_cache.dtype != torch.uint8:
        raise TypeError(f"kv_cache must be uint8, got {kv_cache.dtype}")
    if slot_mapping.ndim != 1 or slot_mapping.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "slot_mapping must be a 1-D int32 or int64 tensor, got "
            f"{tuple(slot_mapping.shape)} {slot_mapping.dtype}"
        )
    if not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be contiguous")
    num_tokens = _concrete_int(slot_mapping.shape[0])
    kv_c_rows = _concrete_int(kv_c.shape[0])
    if num_tokens is not None and kv_c_rows is not None and kv_c_rows < num_tokens:
        raise ValueError(
            f"kv_c must cover slot_mapping's {num_tokens} tokens, got {kv_c_rows} rows"
        )
    kv_c_s0 = _concrete_int(kv_c.stride(0))
    kv_c_s1 = _concrete_int(kv_c.stride(1))
    if kv_c_s1 is not None and kv_c_s1 != 1:
        raise ValueError("kv_c rows must be innermost-contiguous")
    if (kv_c_s0 is not None and kv_c_s0 % 2 != 0) or not _base_aligned(kv_c, 4):
        raise ValueError("kv_c rows must be 4-byte aligned (even row stride)")
    page_stride, written_page_bytes = _validate_paged_cache_layout(
        kv_cache, num_tokens, packed=True
    )
    if metadata_only:
        return
    live_tokens = int(slot_mapping.shape[0])
    _validate_cache_operand_disjointness(
        kv_cache,
        kv_c[:live_tokens],
        slot_mapping,
        page_stride=page_stride,
        written_page_bytes=written_page_bytes,
    )
    if not (kv_c.is_cuda and kv_cache.is_cuda and slot_mapping.is_cuda):
        raise ValueError("all tensors must be on CUDA")
    if len({kv_c.device, kv_cache.device, slot_mapping.device}) != 1:
        raise ValueError("all tensors must be on the same device")


def concat_and_cache_glm_next_mla(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    plan,
) -> None:
    """Write GLM_NEXT cache records through a prepared plan."""
    from b12x.attention.sparse_mla._preparation import writer_state

    writer_state(plan, device=kv_cache.device).run(kv_c, kv_cache, slot_mapping)


def concat_and_cache_glm_next_mla_fp8(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    plan,
) -> None:
    """Write the fixed 528-byte GLM_NEXT FP8 recipe through preparation."""
    if int(kv_cache.shape[-1]) != _GLM_NEXT_RECORD_BYTES:
        raise ValueError(
            "GLM_NEXT FP8 writer requires 528-byte records, got "
            f"{int(kv_cache.shape[-1])}"
        )
    concat_and_cache_glm_next_mla(kv_c, kv_cache, slot_mapping, plan=plan)


def concat_and_cache_glm_next_mla_nvfp4(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    plan,
) -> None:
    """Write the fixed 304-byte GLM_NEXT NVFP4 recipe through preparation."""
    if int(kv_cache.shape[-1]) != _GLM_NEXT_NVFP4_RECORD_BYTES:
        raise ValueError(
            "GLM_NEXT NVFP4 writer requires 304-byte records, got "
            f"{int(kv_cache.shape[-1])}"
        )
    concat_and_cache_glm_next_mla(kv_c, kv_cache, slot_mapping, plan=plan)


def _glm_nsa_cache_writer_signature(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    max_tokens: int | None = None,
) -> tuple[int, int, torch.dtype, bool]:
    del k_pe
    device_index = kv_c.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return (
        int(device_index),
        int(kv_cache.shape[1]),
        slot_mapping.dtype,
        _cache_writer_pdl_enabled(kv_c.device, num_tokens=max_tokens),
    )


def _glm_nsa_cache_writer_args(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[object, ...]:
    num_tokens = int(slot_mapping.shape[0])
    block_size = int(kv_cache.shape[1])
    slot_capacity = int(kv_cache.shape[0]) * block_size
    return (
        _to_kernel_tensor(kv_c, assumed_align=4, leading_dim=1),
        _to_kernel_tensor(k_pe, assumed_align=4, leading_dim=1),
        _to_kernel_tensor(kv_cache, assumed_align=16, leading_dim=2),
        _to_kernel_tensor(
            slot_mapping,
            assumed_align=8 if slot_mapping.dtype == torch.int64 else 4,
            leading_dim=0,
        ),
        Int64(int(kv_c.stride(0))),
        Int64(int(k_pe.stride(0))),
        Int64(int(kv_cache.stride(0))),
        Int64(int(kv_cache.stride(1))),
        Int64(slot_capacity),
        Int32(num_tokens),
        current_cuda_stream(),
    )


def _glm_nsa_cache_writer_launch(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    use_pdl: bool | None = None,
) -> tuple[object, tuple[object, ...], KernelCompileSpec]:
    num_tokens = int(slot_mapping.shape[0])
    block_size = int(kv_cache.shape[1])
    resolved_pdl = (
        _cache_writer_pdl_enabled(kv_c.device, num_tokens=num_tokens)
        if use_pdl is None
        else bool(use_pdl)
    )
    kernel = _build_concat_and_cache_glm_nsa_mla_kernel(
        block_size, use_pdl=resolved_pdl
    )
    args = _glm_nsa_cache_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
    cache_key = (
        tensor_compile_fact("kv_c", kv_c, dynamic_dims=(0,), dynamic_strides=(0,)),
        tensor_compile_fact("k_pe", k_pe, dynamic_dims=(0,), dynamic_strides=(0,)),
        tensor_compile_fact(
            "kv_cache",
            kv_cache,
            dynamic_dims=(0,),
            dynamic_strides=(0,),
        ),
        tensor_compile_fact("slot_mapping", slot_mapping, dynamic_dims=(0,)),
        block_size,
        int(resolved_pdl),
    )
    spec = KernelCompileSpec.from_key(
        "attention.mla.glm_nsa_kv_cache",
        1,
        cache_key,
        labels=(
            "kv_c",
            "k_pe",
            "kv_cache",
            "slot_mapping",
            "block_size",
            "use_pdl",
        ),
    )
    return kernel, args, spec


def _compile_glm_nsa_mla_cache_writer(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    max_tokens: int | None = None,
) -> object:
    signature = _glm_nsa_cache_writer_signature(
        kv_c, k_pe, kv_cache, slot_mapping, max_tokens=max_tokens
    )
    with _GLM_NEXT_WRITER_LOCK:
        compiled = _GLM_NSA_WRITER_COMPILED.get(signature)
    if compiled is None:
        kernel, args, spec = _glm_nsa_cache_writer_launch(
            kv_c, k_pe, kv_cache, slot_mapping, use_pdl=signature[3]
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _GLM_NEXT_WRITER_LOCK:
            _GLM_NSA_WRITER_COMPILED[signature] = compiled
    return compiled


def _concat_and_cache_glm_nsa_mla_flat_launch(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    if int(slot_mapping.shape[0]) == 0:
        return
    # Keep use_pdl device-constant (max_tokens=None) on the flat op so warming up
    # on one batch size and capturing a CUDA graph at another never misses cache.
    signature = _glm_nsa_cache_writer_signature(
        kv_c, k_pe, kv_cache, slot_mapping, max_tokens=None
    )
    with _GLM_NEXT_WRITER_LOCK:
        compiled = _GLM_NSA_WRITER_COMPILED.get(signature)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GLM_NSA cache-writer compile miss during CUDA graph capture; "
                "prepare its exact writer specialization before capture"
            )
        compiled = _compile_glm_nsa_mla_cache_writer(
            kv_c, k_pe, kv_cache, slot_mapping, max_tokens=None
        )
    args = _glm_nsa_cache_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
    run_compiled(compiled, args)


@torch.library.custom_op(
    "b12x::concat_and_cache_glm_nsa_mla",
    mutates_args=("kv_cache",),
)
def _concat_and_cache_glm_nsa_mla_op(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _validate_glm_nsa_mla_cache_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
    _concat_and_cache_glm_nsa_mla_flat_launch(kv_c, k_pe, kv_cache, slot_mapping)


@_concat_and_cache_glm_nsa_mla_op.register_fake
def _concat_and_cache_glm_nsa_mla_fake(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _validate_glm_nsa_mla_cache_writer_args(
        kv_c, k_pe, kv_cache, slot_mapping, metadata_only=True
    )


def _validate_glm_nsa_mla_cache_writer_args(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    metadata_only: bool = False,
) -> None:
    """Validate the fixed-buffer 656-byte GLM_NSA cache-writer contract."""
    kv_c_dim = _concrete_int(kv_c.shape[1]) if kv_c.ndim == 2 else None
    if kv_c.ndim != 2 or (kv_c_dim is not None and kv_c_dim != _GLM_NEXT_LATENT_DIM):
        raise ValueError(
            "kv_c must be (num_tokens, "
            f"{_GLM_NEXT_LATENT_DIM}), got {tuple(kv_c.shape)}"
        )
    if kv_c.dtype != torch.bfloat16:
        raise TypeError(f"kv_c must be BF16, got {kv_c.dtype}")
    k_pe_dim = _concrete_int(k_pe.shape[1]) if k_pe.ndim == 2 else None
    if k_pe.ndim != 2 or (k_pe_dim is not None and k_pe_dim != _GLM_NSA_ROPE_DIM):
        raise ValueError(
            f"k_pe must be (num_tokens, {_GLM_NSA_ROPE_DIM}), got {tuple(k_pe.shape)}"
        )
    if k_pe.dtype != torch.bfloat16:
        raise TypeError(f"k_pe must be BF16, got {k_pe.dtype}")
    record_bytes = _concrete_int(kv_cache.shape[2]) if kv_cache.ndim == 3 else None
    if kv_cache.ndim != 3 or (
        record_bytes is not None and record_bytes != _GLM_NSA_RECORD_BYTES
    ):
        raise ValueError(
            "kv_cache must be (num_pages, page_size, "
            f"{_GLM_NSA_RECORD_BYTES}) uint8, got {tuple(kv_cache.shape)}"
        )
    num_pages = _concrete_int(kv_cache.shape[0])
    page_size = _concrete_int(kv_cache.shape[1])
    if (num_pages is not None and num_pages <= 0) or (
        page_size is not None and page_size <= 0
    ):
        raise ValueError("kv_cache num_pages and page_size must be positive")
    if kv_cache.dtype != torch.uint8:
        raise TypeError(f"kv_cache must be uint8, got {kv_cache.dtype}")
    if slot_mapping.ndim != 1 or slot_mapping.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "slot_mapping must be a 1-D int32 or int64 tensor, got "
            f"{tuple(slot_mapping.shape)} {slot_mapping.dtype}"
        )
    if not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be contiguous")
    num_tokens = _concrete_int(slot_mapping.shape[0])
    kv_c_rows = _concrete_int(kv_c.shape[0])
    if num_tokens is not None and kv_c_rows is not None and kv_c_rows < num_tokens:
        raise ValueError(
            f"kv_c must cover slot_mapping's {num_tokens} tokens, got {kv_c_rows} rows"
        )
    k_pe_rows = _concrete_int(k_pe.shape[0])
    if num_tokens is not None and k_pe_rows is not None and k_pe_rows < num_tokens:
        raise ValueError(
            f"k_pe must cover slot_mapping's {num_tokens} tokens, got {k_pe_rows} rows"
        )
    kv_c_s0 = _concrete_int(kv_c.stride(0))
    kv_c_s1 = _concrete_int(kv_c.stride(1))
    if kv_c_s1 is not None and kv_c_s1 != 1:
        raise ValueError("kv_c rows must be innermost-contiguous")
    if (kv_c_s0 is not None and kv_c_s0 % 2 != 0) or not _base_aligned(kv_c, 4):
        raise ValueError("kv_c rows must be 4-byte aligned (even row stride)")
    k_pe_s0 = _concrete_int(k_pe.stride(0))
    k_pe_s1 = _concrete_int(k_pe.stride(1))
    if k_pe_s1 is not None and k_pe_s1 != 1:
        raise ValueError("k_pe rows must be innermost-contiguous")
    if (k_pe_s0 is not None and k_pe_s0 % 2 != 0) or not _base_aligned(k_pe, 4):
        raise ValueError("k_pe rows must be 4-byte aligned (even row stride)")
    page_stride, written_page_bytes = _validate_paged_cache_layout(
        kv_cache, num_tokens, packed=True
    )
    if metadata_only:
        return
    live_tokens = int(slot_mapping.shape[0])
    _validate_cache_operand_disjointness(
        kv_cache,
        kv_c[:live_tokens],
        k_pe[:live_tokens],
        slot_mapping,
        page_stride=page_stride,
        written_page_bytes=written_page_bytes,
    )
    if not (
        kv_c.is_cuda and k_pe.is_cuda and kv_cache.is_cuda and slot_mapping.is_cuda
    ):
        raise ValueError("all tensors must be on CUDA")
    if len({kv_c.device, k_pe.device, kv_cache.device, slot_mapping.device}) != 1:
        raise ValueError("all tensors must be on the same device")


def concat_and_cache_glm_nsa_mla(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write 656-byte FP8 + BF16 RoPE GLM_NSA cache records.

    :param kv_c: MLA compressed latent, ``(>= num_tokens, 512)`` BF16.
    :param k_pe: decoupled RoPE key, ``(>= num_tokens, 64)`` BF16.
    :param kv_cache: paged cache viewed ``(num_pages, page_size, 656)`` uint8;
        mutated in place.
    :param slot_mapping: ``(num_tokens,)`` contiguous int32 or int64 flat slot
        indices; entries outside ``[0, num_pages * page_size)`` are skipped.
    """
    torch.ops.b12x.concat_and_cache_glm_nsa_mla(kv_c, k_pe, kv_cache, slot_mapping)


def _nvfp4_mla_writer_signature(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    per_token_scale: bool,
    has_rope: bool,
    *,
    max_tokens: int | None = None,
) -> tuple[int, int, torch.dtype, torch.dtype, bool, bool, bool]:
    device_index = kv_c.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return (
        int(device_index),
        int(kv_cache.shape[1]),
        kv_c.dtype,
        slot_mapping.dtype,
        bool(per_token_scale),
        bool(has_rope),
        _cache_writer_pdl_enabled(kv_c.device, num_tokens=max_tokens),
    )


def _nvfp4_mla_writer_args(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[object, ...]:
    num_tokens = int(slot_mapping.shape[0])
    block_size = int(kv_cache.shape[1])
    slot_capacity = int(kv_cache.shape[0]) * block_size
    return (
        _to_kernel_tensor(kv_c, assumed_align=4, leading_dim=1),
        _to_kernel_tensor(k_pe, assumed_align=4, leading_dim=1),
        _to_kernel_tensor(kv_cache, assumed_align=16, leading_dim=2),
        _to_kernel_tensor(
            slot_mapping,
            assumed_align=8 if slot_mapping.dtype == torch.int64 else 4,
            leading_dim=0,
        ),
        Int64(int(kv_c.stride(0))),
        Int64(int(k_pe.stride(0))),
        Int64(int(kv_cache.stride(0))),
        Int64(int(kv_cache.stride(1))),
        Int64(slot_capacity),
        Int32(num_tokens),
        current_cuda_stream(),
    )


def _nvfp4_mla_writer_launch(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    per_token_scale: bool,
    has_rope: bool,
    *,
    use_pdl: bool | None = None,
) -> tuple[object, tuple[object, ...], KernelCompileSpec]:
    num_tokens = int(slot_mapping.shape[0])
    block_size = int(kv_cache.shape[1])
    is_bf16 = kv_c.dtype == torch.bfloat16
    resolved_pdl = (
        _cache_writer_pdl_enabled(kv_c.device, num_tokens=num_tokens)
        if use_pdl is None
        else bool(use_pdl)
    )
    kernel = _build_concat_and_cache_nvfp4_mla_fp8_rope_kernel(
        block_size, is_bf16, per_token_scale, has_rope, use_pdl=resolved_pdl
    )
    args = _nvfp4_mla_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
    cache_key = (
        tensor_compile_fact("kv_c", kv_c, dynamic_dims=(0,), dynamic_strides=(0,)),
        tensor_compile_fact("k_pe", k_pe, dynamic_dims=(0,), dynamic_strides=(0,)),
        tensor_compile_fact(
            "kv_cache",
            kv_cache,
            dynamic_dims=(0,),
            dynamic_strides=(0, 1),
        ),
        tensor_compile_fact("slot_mapping", slot_mapping, dynamic_dims=(0,)),
        str(kv_c.dtype),
        block_size,
        bool(per_token_scale),
        bool(has_rope),
        int(resolved_pdl),
    )
    op_name = (
        "attention.mla.nvfp4_fp8_rope_kv_cache"
        if has_rope
        else "attention.mla.glm_next_nvfp4_kv_cache"
    )
    version = 4 if has_rope else 2
    spec = KernelCompileSpec.from_key(
        op_name,
        version,
        cache_key,
        labels=(
            "kv_c",
            "k_pe",
            "kv_cache",
            "slot_mapping",
            "kv_dtype",
            "block_size",
            "per_token_scale",
            "has_rope",
            "use_pdl",
        ),
    )
    return kernel, args, spec


def _compile_nvfp4_mla_writer(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    per_token_scale: bool,
    has_rope: bool,
    *,
    max_tokens: int | None = None,
) -> object:
    signature = _nvfp4_mla_writer_signature(
        kv_c,
        kv_cache,
        slot_mapping,
        per_token_scale,
        has_rope,
        max_tokens=max_tokens,
    )
    with _GLM_NEXT_WRITER_LOCK:
        compiled = _NVFP4_WRITER_COMPILED.get(signature)
    if compiled is None:
        kernel, args, spec = _nvfp4_mla_writer_launch(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            per_token_scale,
            has_rope,
            use_pdl=signature[6],
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _GLM_NEXT_WRITER_LOCK:
            _NVFP4_WRITER_COMPILED[signature] = compiled
    return compiled


def _concat_and_cache_nvfp4_mla_fp8_rope_flat_launch(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    per_token_scale: bool = False,
    has_rope: bool = True,
) -> None:
    if int(slot_mapping.shape[0]) == 0:
        return
    # Flat op keeps use_pdl device-constant (max_tokens=None) so warming up on
    # one batch size and capturing a CUDA graph at another never misses cache.
    signature = _nvfp4_mla_writer_signature(
        kv_c, kv_cache, slot_mapping, per_token_scale, has_rope, max_tokens=None
    )
    with _GLM_NEXT_WRITER_LOCK:
        compiled = _NVFP4_WRITER_COMPILED.get(signature)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "NVFP4 MLA cache-writer compile miss during CUDA graph capture; "
                "warm the exact specialization before capture"
            )
        compiled = _compile_nvfp4_mla_writer(
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            per_token_scale,
            has_rope,
            max_tokens=None,
        )
    args = _nvfp4_mla_writer_args(kv_c, k_pe, kv_cache, slot_mapping)
    run_compiled(compiled, args)


@torch.library.custom_op(
    "b12x::concat_and_cache_nvfp4_mla_fp8_rope",
    mutates_args=("kv_cache",),
)
def _concat_and_cache_nvfp4_mla_fp8_rope_op(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    per_token_scale: bool = False,
) -> None:
    _validate_nvfp4_mla_fp8_rope_args(kv_c, k_pe, kv_cache, slot_mapping)
    _concat_and_cache_nvfp4_mla_fp8_rope_flat_launch(
        kv_c, k_pe, kv_cache, slot_mapping, per_token_scale
    )


@torch.library.custom_op(
    "b12x::concat_and_cache_glm_next_nvfp4_mla",
    mutates_args=("kv_cache",),
)
def _concat_and_cache_glm_next_nvfp4_mla_op(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _validate_glm_next_mla_cache_writer_args(
        kv_c, kv_cache, slot_mapping, expected_record_bytes=_GLM_NEXT_NVFP4_RECORD_BYTES
    )
    _concat_and_cache_nvfp4_mla_fp8_rope_flat_launch(
        kv_c,
        kv_c,
        kv_cache,
        slot_mapping,
        per_token_scale=True,
        has_rope=False,
    )


@_concat_and_cache_glm_next_nvfp4_mla_op.register_fake
def _concat_and_cache_glm_next_nvfp4_mla_fake(
    kv_c: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    _validate_glm_next_mla_cache_writer_args(
        kv_c,
        kv_cache,
        slot_mapping,
        expected_record_bytes=_GLM_NEXT_NVFP4_RECORD_BYTES,
        metadata_only=True,
    )


@_concat_and_cache_nvfp4_mla_fp8_rope_op.register_fake
def _concat_and_cache_nvfp4_mla_fp8_rope_fake(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    per_token_scale: bool = False,
) -> None:
    _validate_nvfp4_mla_fp8_rope_args(
        kv_c, k_pe, kv_cache, slot_mapping, metadata_only=True
    )


def concat_and_cache_nvfp4_mla_fp8_rope(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    scale: torch.Tensor | None = None,
    per_token_scale: bool = False,
) -> None:
    """Write ``num_tokens`` KV_FP8_ROPE=1 nvfp4_ds_mla records.

    Destination alias checks inspect only live source rows (``[:num_tokens]``)
    and conservatively reject operands in inter-record padding.

    :param kv_c: MLA compressed latent, ``(>= num_tokens, 512)`` bf16/f16.
    :param k_pe: decoupled RoPE key, ``(>= num_tokens, 64)``, same dtype.
    :param kv_cache: paged cache viewed ``(num_blocks, block_size, 368)``
        uint8; mutated in place.
    :param slot_mapping: ``(num_tokens,)`` int64 flat slot ids; entries outside
        ``[0, num_blocks * block_size)`` are skipped.
    :param scale: accepted for signature parity with the fp8 cache-op
        family; the nvfp4_ds_mla record has an implicit global scale of 1.0
        (group scales carry all magnitude), so it is unused.
    :param per_token_scale: write inline-scale two-level records: the
        per-token second-level scale ``token_amax/(6*448)`` is stored fp32 at
        record bytes [292, 296) and group scales are encoded relative to it.
        Readers must run in the matching ``latent_scale_per_token`` mode.
    """
    del scale
    torch.ops.b12x.concat_and_cache_nvfp4_mla_fp8_rope(
        kv_c, k_pe, kv_cache, slot_mapping, per_token_scale
    )


def _validate_nvfp4_mla_fp8_rope_args(
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    metadata_only: bool = False,
) -> None:
    kv_c_dim = _concrete_int(kv_c.shape[1]) if kv_c.ndim == 2 else None
    if kv_c.ndim != 2 or (kv_c_dim is not None and kv_c_dim != _KV_LORA_RANK):
        raise ValueError(
            f"kv_c must be (num_tokens, {_KV_LORA_RANK}), got {tuple(kv_c.shape)}"
        )
    k_pe_dim = _concrete_int(k_pe.shape[1]) if k_pe.ndim == 2 else None
    if k_pe.ndim != 2 or (k_pe_dim is not None and k_pe_dim != _PE_DIM):
        raise ValueError(
            f"k_pe must be (num_tokens, {_PE_DIM}), got {tuple(k_pe.shape)}"
        )
    if kv_c.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"kv_c must be bf16/f16, got {kv_c.dtype}")
    if k_pe.dtype != kv_c.dtype:
        raise TypeError(f"k_pe dtype {k_pe.dtype} must match kv_c dtype {kv_c.dtype}")
    record_bytes = _concrete_int(kv_cache.shape[2]) if kv_cache.ndim == 3 else None
    if kv_cache.ndim != 3 or (
        record_bytes is not None and record_bytes != _RECORD_BYTES
    ):
        raise ValueError(
            "kv_cache must be (num_blocks, block_size, "
            f"{_RECORD_BYTES}) uint8, got {tuple(kv_cache.shape)}"
        )
    num_blocks = _concrete_int(kv_cache.shape[0])
    block_size = _concrete_int(kv_cache.shape[1])
    if (num_blocks is not None and num_blocks <= 0) or (
        block_size is not None and block_size <= 0
    ):
        raise ValueError("kv_cache num_blocks and block_size must be positive")
    if kv_cache.dtype != torch.uint8:
        raise TypeError(f"kv_cache must be uint8, got {kv_cache.dtype}")
    if slot_mapping.ndim != 1 or slot_mapping.dtype != torch.int64:
        raise TypeError(
            "slot_mapping must be a 1-D int64 tensor, got "
            f"{tuple(slot_mapping.shape)} {slot_mapping.dtype}"
        )
    if not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be contiguous")
    num_tokens = _concrete_int(slot_mapping.shape[0])
    kv_c_rows = _concrete_int(kv_c.shape[0])
    k_pe_rows = _concrete_int(k_pe.shape[0])
    if num_tokens is not None and (
        (kv_c_rows is not None and kv_c_rows < num_tokens)
        or (k_pe_rows is not None and k_pe_rows < num_tokens)
    ):
        raise ValueError(
            f"kv_c/k_pe must cover slot_mapping's {num_tokens} tokens, got "
            f"{kv_c_rows}/{k_pe_rows} rows"
        )
    kv_c_s0 = _concrete_int(kv_c.stride(0))
    kv_c_s1 = _concrete_int(kv_c.stride(1))
    k_pe_s0 = _concrete_int(k_pe.stride(0))
    k_pe_s1 = _concrete_int(k_pe.stride(1))
    if (kv_c_s1 is not None and kv_c_s1 != 1) or (k_pe_s1 is not None and k_pe_s1 != 1):
        raise ValueError("kv_c/k_pe rows must be innermost-contiguous")
    if (kv_c_s0 is not None and kv_c_s0 % 2 != 0) or not _base_aligned(kv_c, 4):
        # The group loads are 32-bit (element pairs), same as the CUDA writer.
        raise ValueError("kv_c rows must be 4-byte aligned (even row stride)")
    if (k_pe_s0 is not None and k_pe_s0 % 2 != 0) or not _base_aligned(k_pe, 4):
        raise ValueError("k_pe rows must be 4-byte aligned (even row stride)")
    page_stride, written_page_bytes = _validate_paged_cache_layout(
        kv_cache, num_tokens, packed=False
    )
    if metadata_only:
        return
    live_tokens = int(slot_mapping.shape[0])
    _validate_cache_operand_disjointness(
        kv_cache,
        kv_c[:live_tokens],
        k_pe[:live_tokens],
        slot_mapping,
        page_stride=page_stride,
        written_page_bytes=written_page_bytes,
    )
    if not (
        kv_c.is_cuda and k_pe.is_cuda and kv_cache.is_cuda and slot_mapping.is_cuda
    ):
        raise ValueError("all tensors must be on CUDA")
    if len({kv_c.device, k_pe.device, kv_cache.device, slot_mapping.device}) != 1:
        raise ValueError("all tensors must be on the same device")


def page_nbytes(
    page_size: int,
    *,
    cache_format: str = "deepseek_v4",
    cache_kind: str = "swa",
) -> int:
    """Size a compressed MLA byte page (V4.1 has no page-local tail).

    V4 retains its grouped-footer and existing padded page ABI. V4.1 stores
    contiguous token records: SWA is 512 E4M3 bytes + 16 UE8M0 bytes, indexed
    is 256 packed E2M1 bytes + 32 E4M3 scale bytes.
    """
    if not isinstance(page_size, int) or isinstance(page_size, bool) or page_size <= 0:
        raise ValueError("page_size must be a positive integer")
    if cache_kind not in ("swa", "indexed"):
        raise ValueError("cache_kind must be 'swa' or 'indexed'")
    if cache_format == "deepseek_v4":
        from .compressed_reference import compressed_sparse_mla_page_nbytes

        return compressed_sparse_mla_page_nbytes(page_size)
    if cache_format != "deepseek_v41":
        raise ValueError("cache_format must be 'deepseek_v4' or 'deepseek_v41'")
    return page_size * (528 if cache_kind == "swa" else 288)


@lru_cache(maxsize=None)
def _build_compressed_cache_writer(
    page_size: int,
    cache_kind: str,
    cache_format: str,
    *,
    use_pdl: bool = False,
):
    if cache_format == "deepseek_v4":
        return DeepSeekV4CacheWriter(page_size)
    if cache_kind == "swa":
        return ConcatAndCacheGlmNextMlaKernel(page_size, dsv41=True, use_pdl=use_pdl)
    return ConcatAndCacheNvfp4MlaFp8RopeKernel(
        page_size, is_bf16=True, has_rope=False, dsv41=True, use_pdl=use_pdl
    )


def _validate_compressed_cache_writer(
    kv: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    page_size: int,
    cache_kind: str,
    cache_format: str,
) -> None:
    payload_bytes = page_nbytes(
        page_size, cache_format=cache_format, cache_kind=cache_kind
    )
    if kv.ndim != 2 or int(kv.shape[1]) != 512:
        raise ValueError("kv must have shape [rows, 512]")
    if kv.dtype != torch.bfloat16:
        raise TypeError("kv must be BF16")
    if cache.ndim != 2 or int(cache.shape[1]) < payload_bytes:
        raise ValueError(f"cache must have shape [pages, >= {payload_bytes}]")
    if cache.dtype != torch.uint8:
        raise TypeError("cache must be uint8")
    if slot_mapping.ndim != 1 or slot_mapping.dtype not in (torch.int32, torch.int64):
        raise TypeError("slot_mapping must be a 1-D int32 or int64 tensor")
    if not slot_mapping.is_contiguous():
        raise ValueError("slot_mapping must be contiguous")
    rows = int(slot_mapping.shape[0])
    if int(kv.shape[0]) < rows:
        raise ValueError("kv must cover every slot_mapping row")
    if kv.stride(1) != 1 or kv.stride(0) % 2 or not _base_aligned(kv, 4):
        raise ValueError("kv rows must be contiguous and 4-byte aligned")
    num_pages = int(cache.shape[0])
    page_stride = int(cache.stride(0)) if num_pages > 1 else int(cache.shape[1])
    if (
        cache.stride(1) != 1
        or (num_pages > 1 and (page_stride < int(cache.shape[1]) or page_stride % 16))
        or not _base_aligned(cache, 16)
    ):
        raise ValueError(
            "cache requires contiguous byte rows and 16-byte aligned pages"
        )
    if num_pages <= 0:
        raise ValueError("cache must contain at least one page")
    if rows >= 2**31:
        raise ValueError("slot_mapping row count must fit in int32 launch geometry")
    if num_pages * page_size >= 2**63 or num_pages * page_stride >= 2**63:
        raise ValueError("cache capacity and byte offsets must fit in int64")
    if cache_format == "deepseek_v4":
        from .compressed_reference import COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN

        written_page_bytes = page_size * COMPRESSED_SPARSE_MLA_BYTES_PER_TOKEN
    else:
        written_page_bytes = payload_bytes
    _validate_cache_operand_disjointness(
        cache,
        kv[:rows],
        slot_mapping,
        page_stride=page_stride,
        written_page_bytes=written_page_bytes,
    )
    if not (kv.is_cuda and cache.is_cuda and slot_mapping.is_cuda):
        raise ValueError("all tensors must be on CUDA")
    if len({kv.device, cache.device, slot_mapping.device}) != 1:
        raise ValueError("all tensors must be on the same device")


def _compressed_cache_writer_args(
    kv, cache, slot_mapping, page_size, cache_kind, cache_format
):
    kv_arg = _to_kernel_tensor(kv, assumed_align=4, leading_dim=1)
    cache_arg = _to_kernel_tensor(cache, assumed_align=16, leading_dim=1)
    slots_arg = _to_kernel_tensor(
        slot_mapping,
        assumed_align=8 if slot_mapping.dtype == torch.int64 else 4,
        leading_dim=0,
    )
    record_bytes = 528 if cache_kind == "swa" else 288
    tail_args = (
        Int64(int(cache.stride(0))),
        Int64(record_bytes),
        Int64(int(cache.shape[0]) * page_size),
        Int32(int(slot_mapping.shape[0])),
        current_cuda_stream(),
    )
    if cache_kind == "swa" or cache_format == "deepseek_v4":
        args = (kv_arg, cache_arg, slots_arg, Int64(int(kv.stride(0))), *tail_args)
    else:
        args = (
            kv_arg,
            kv_arg,
            cache_arg,
            slots_arg,
            Int64(int(kv.stride(0))),
            Int64(int(kv.stride(0))),
            *tail_args,
        )
    return args


def _compressed_cache_writer_launch(
    kv, cache, slot_mapping, page_size, cache_kind, cache_format
):
    use_pdl = (
        _cache_writer_pdl_enabled(kv.device, num_tokens=int(slot_mapping.shape[0]))
        if cache_writer_uses_pdl(cache_format=cache_format, cache_kind=cache_kind)
        else False
    )
    kernel = _build_compressed_cache_writer(
        page_size, cache_kind, cache_format, use_pdl=use_pdl
    )
    args = _compressed_cache_writer_args(
        kv, cache, slot_mapping, page_size, cache_kind, cache_format
    )
    spec = KernelCompileSpec.from_key(
        "attention.compressed_sparse_mla.kv_cache",
        4,
        (
            tensor_compile_fact("kv", kv, dynamic_dims=(0,), dynamic_strides=(0,)),
            tensor_compile_fact(
                "cache", cache, dynamic_dims=(0, 1), dynamic_strides=(0,)
            ),
            tensor_compile_fact("slot_mapping", slot_mapping, dynamic_dims=(0,)),
            page_size,
            cache_kind,
            cache_format,
            int(use_pdl),
        ),
        labels=(
            "kv",
            "cache",
            "slot_mapping",
            "page_size",
            "cache_kind",
            "cache_format",
            "use_pdl",
        ),
    )
    return kernel, args, spec


def _validate_cache_snapshot(
    history, history_rows, kv, cache, slots, *, snapshot_tokens, max_requests
):
    if not isinstance(history, torch.Tensor) or not isinstance(
        history_rows, torch.Tensor
    ):
        raise ValueError("snapshot writers require history and history_rows tensors")
    if (
        history.ndim != 2
        or history.dtype != torch.uint8
        or history.shape[0] <= 0
        or history.shape[1] < snapshot_tokens * 528
        or history.stride(1) != 1
        or history.stride(0) < history.shape[1]
        or history.stride(0) % 16
        or not _base_aligned(history, 16)
    ):
        raise ValueError(
            "history requires aligned byte rows covering the snapshot prefix"
        )
    if (
        history_rows.ndim != 1
        or history_rows.dtype != torch.int64
        or not history_rows.is_contiguous()
        or not 0 < history_rows.numel() <= max_requests
        or cache.shape[0] != history_rows.numel()
    ):
        raise ValueError(
            "history_rows requires one contiguous int64 row ID per destination page"
        )
    if history.device != cache.device or history_rows.device != cache.device:
        raise ValueError("snapshot operands must share the cache device")
    if history.shape[0] * history.stride(0) >= 2**63:
        raise ValueError("history byte offsets must fit in int64")
    # Snapshots reserve the entire destination span, including page padding.
    _validate_cache_operand_disjointness(
        cache,
        history,
        history_rows,
        kv[: int(slots.shape[0])],
        slots,
        label="snapshot",
    )


@lru_cache(maxsize=None)
def _build_snapshot_cache_writer(page_size, snapshot_tokens, *, use_pdl: bool = False):
    return SnapshotAndCacheDsv41SwaKernel(page_size, snapshot_tokens, use_pdl=use_pdl)


def _snapshot_cache_writer_args(kv, cache, slots, history, history_rows, page_size):
    return (
        _to_kernel_tensor(kv, assumed_align=4, leading_dim=1),
        _to_kernel_tensor(cache, assumed_align=16, leading_dim=1),
        _to_kernel_tensor(
            slots, assumed_align=8 if slots.dtype == torch.int64 else 4, leading_dim=0
        ),
        _to_kernel_tensor(history, assumed_align=16, leading_dim=1),
        _to_kernel_tensor(history_rows, assumed_align=8, leading_dim=0),
        Int64(kv.stride(0)),
        Int64(cache.stride(0)),
        Int64(history.stride(0)),
        Int64(history.shape[0]),
        Int64(cache.shape[0] * page_size),
        Int32(slots.shape[0]),
        Int32(history_rows.shape[0]),
        current_cuda_stream(),
    )


def _snapshot_cache_writer_launch(
    kv, cache, slots, history, history_rows, page_size, snapshot_tokens
):
    use_pdl = _cache_writer_pdl_enabled(kv.device, num_tokens=int(slots.shape[0]))
    kernel = _build_snapshot_cache_writer(page_size, snapshot_tokens, use_pdl=use_pdl)
    args = _snapshot_cache_writer_args(
        kv, cache, slots, history, history_rows, page_size
    )
    spec = KernelCompileSpec.from_facts(
        "attention.compressed_sparse_mla.snapshot_cache",
        6,
        tensor_compile_fact("kv", kv, dynamic_dims=(0,), dynamic_strides=(0,)),
        tensor_compile_fact("cache", cache, dynamic_dims=(0, 1), dynamic_strides=(0,)),
        tensor_compile_fact("slots", slots, dynamic_dims=(0,)),
        tensor_compile_fact(
            "history", history, dynamic_dims=(0, 1), dynamic_strides=(0,)
        ),
        tensor_compile_fact("history_rows", history_rows, dynamic_dims=(0,)),
        {
            "page_size": page_size,
            "snapshot_tokens": snapshot_tokens,
            "use_pdl": int(use_pdl),
        },
    )
    return kernel, args, spec
