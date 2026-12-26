"""Single-launch SM120a MXFP8 A16 Tensor-Core GEMV for up to 64 BF16 rows.

Streams packed E4M3 weights + F8_128x4 UE8M0 block scales directly from global
memory, dequantizes 8 weights per half-step on-the-fly with native SM120a PTX
(``cvt.rn.bf16x2.e4m3x2`` + ``cvt.rn.bf16x2.ue8m0x2`` + ``mul.bf16x2`` —
lossless in BF16 and sharing 1 scale byte across all 16 weights), and contracts
against up to 8×8 = 64 contiguous BF16 activation rows (up to 32 for strided
inputs) via ``bf16_mma_m16n8k16_f32``.

When ``split_k > 1``, partials are written to caller-provided workspace scratch
with coalesced 128-bit L2-coherent vector stores/loads and reduced inside the
same launch by the last arriving CTA per 16-row N-tile, eliminating a separate
SplitKReduce kernel.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.dsmem import ld_dsm_v4_f32
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    zero_u32_async,
)
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    sm120_dsmem_auto_enabled,
    sm120_dsmem_auto_requires_single_wave,
    sm120_dsmem_cluster_feasible,
    validate_explicit_dsmem_cluster,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr

MXFP8_TC_GEMV_MAX_ROWS = 64
_LANES = 32


def mxfp8_tc_gemv_persistent_flags_enabled() -> bool:
    """Return True when MXFP8 TC split-K supports per-call self-resetting zero flags.

    The kernel self-resets ``flags[n_tile] = 0`` via ``st.global.release.gpu.u32``
    before exit, so binding a dedicated per-call pre-zeroed flags buffer eliminates
    per-launch ``zero_u32_async`` (``cudaMemsetAsync``) graph nodes without aliasing
    across concurrent calls sharing a ``Plan(shared=True)``.
    """
    return True


def mxfp8_tc_gemv_dynamic_smem_bytes(
    warps: int,
    max_rows: int,
    n_tiles: int = 1,
) -> int:
    """Return dynamic SMEM bytes allocated by MXFP8/WO-A TC-GEMV SharedStorage."""
    eff_warps = int(warps)
    max_m_tiles = (int(max_rows) + 7) // 8
    n_tiles_i = int(n_tiles)
    use_half_smem = (
        max_m_tiles == 1 and n_tiles_i == 1 and eff_warps >= 2 and eff_warps % 2 == 0
    )
    smem_warp_slots = eff_warps // 2 if use_half_smem else eff_warps
    return smem_warp_slots * _LANES * 4 * max_m_tiles * n_tiles_i * 4


def mxfp8_tc_gemv_partials_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    n_tiles = n_per_cta // 16
    n_blocks = (int(out_features) + n_per_cta - 1) // n_per_cta
    m_tiles = (int(num_tokens) + 7) // 8
    return align_up(
        n_blocks * int(split_k) * n_tiles * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def mxfp8_tc_gemv_flags_bytes(
    out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    if int(split_k) <= 1:
        return 0
    n_per_cta = int(n_per_cta)
    return ((int(out_features) + n_per_cta - 1) // n_per_cta) * 4


def mxfp8_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, split_k: int, n_per_cta: int = 16
) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return mxfp8_tc_gemv_partials_bytes(
        num_tokens, out_features, split_k, n_per_cta
    ) + align_up(
        mxfp8_tc_gemv_flags_bytes(out_features, split_k, n_per_cta),
        SCRATCH_ALIGN_BYTES,
    )


def mxfp8_tc_gemv_active_k(in_features: int, padded_k: int) -> int:
    """Return the 64-aligned active K width needed by MXFP8 TC-GEMV.

    Physical weights stay padded to K128 for CUTLASS TMA DenseGemm callers,
    but TC-GEMV only needs 64-element K chunks covering ``in_features``.
    """
    return min(int(padded_k), ((int(in_features) + 63) // 64) * 64)


def effective_mxfp8_tc_gemv_warps(padded_k: int, split_k: int, mma_warps: int) -> int:
    chunks_per_split = (int(padded_k) // 64) // int(split_k)
    w = min(int(mma_warps), chunks_per_split)
    while chunks_per_split % w != 0:
        w -= 1
    return w


@dsl_user_op
def _ue8m0_to_bf16x2_sm120(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """{
                .reg .b16 sf;
                .reg .b32 sf_pair;
                shl.b32 sf_pair, $1, 8;
                or.b32 sf_pair, $1, sf_pair;
                cvt.u16.u32 sf, sf_pair;
                cvt.rn.bf16x2.ue8m0x2 $0, sf;
            }""",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _e4m3x4_scaled_to_bf16x2x2_sm120(
    packed4: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed4).ir_value(loc=loc, ip=ip),
            Uint32(factors_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b16 e01, e23;
            .reg .b32 v0, v1;
            mov.b32 {e01, e23}, $2;
            cvt.rn.bf16x2.e4m3x2 v0, e01;
            cvt.rn.bf16x2.e4m3x2 v1, e23;
            mul.bf16x2 $0, v0, $3;
            mul.bf16x2 $1, v1, $3;
        }""",
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_nc_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u8 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u8(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v4_u32_ro(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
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
def _ld_global_nc_evict_v4_u32_ro(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_first.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def _ld_global_evict_v4_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::evict_first.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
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
def _ld_global_nc_l2_evict_v4_u32_ro(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
        "=r,=r,=r,=r,l,l",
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
def _ld_global_l2_evict_v4_u32(addr: Int64, cache_policy: Uint64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.L1::evict_first.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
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


@cute.jit
def _load_weight_v4_u32(
    addr: Int64,
    coherent: cutlass.Constexpr[bool] = False,
    l2_policy=None,
):
    if cutlass.const_expr(l2_policy is not None):
        if cutlass.const_expr(coherent):
            return _ld_global_l2_evict_v4_u32(addr, l2_policy)
        return _ld_global_nc_l2_evict_v4_u32_ro(addr, l2_policy)
    if cutlass.const_expr(coherent):
        return _ld_global_evict_v4_u32(addr)
    return _ld_global_nc_evict_v4_u32_ro(addr)


@dsl_user_op
def _ld_global_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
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
def _ld_global_nc_evict_v8_u32(addr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L2::evict_first.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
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


@cute.jit
def _load_weight_v8_u32_checked(
    w_base: Int64, addr: Int64, coherent: cutlass.Constexpr[bool] = False
):
    p0 = Uint32(0)
    p1 = Uint32(0)
    p2 = Uint32(0)
    p3 = Uint32(0)
    p4 = Uint32(0)
    p5 = Uint32(0)
    p6 = Uint32(0)
    p7 = Uint32(0)
    if (w_base & Int64(31)) == Int64(0):
        if cutlass.const_expr(coherent):
            p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_evict_v8_u32(addr)
        else:
            p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_nc_evict_v8_u32(addr)
    else:
        p0, p1, p2, p3 = _load_v4_u32(addr, coherent)
        p4, p5, p6, p7 = _load_v4_u32(addr + Int64(16), coherent)
    return (p0, p1, p2, p3, p4, p5, p6, p7)


@cute.jit
def _load_weight_v8_u32(addr: Int64, coherent: cutlass.Constexpr[bool] = False):
    if cutlass.const_expr(coherent):
        return _ld_global_evict_v8_u32(addr)
    return _ld_global_nc_evict_v8_u32(addr)


@dsl_user_op
def _pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert two FP32 values to a packed BF16x2 word (lo in bits 0..15, hi in 16..31)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(hi).ir_value(loc=loc, ip=ip),
                Float32(lo).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _store_tile_f32_to_bf16_vec128(
    out_base: Int64,
    out_cols: cutlass.Constexpr[int],
    col_limit: cutlass.Constexpr[int],
    col_offset: Int32,
    first_col: Int32,
    row_base: Int32,
    rows: Int32,
    group: Int32,
    quad: Int32,
    lane: Int32,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
):
    """Transpose one 8x16 MMA output tile in registers via 5 shuffles and issue STG.E.128."""
    is_odd = (group & Int32(1)) != Int32(0)
    send_lo = s0 if is_odd else s1
    peer_lo = cute.arch.shuffle_sync_bfly(send_lo, offset=4)
    u_lo = _pack_f32x2_to_bf16x2(
        peer_lo if is_odd else s0,
        s1 if is_odd else peer_lo,
    )
    send_hi = s2 if is_odd else s3
    peer_hi = cute.arch.shuffle_sync_bfly(send_hi, offset=4)
    u_hi = _pack_f32x2_to_bf16x2(
        peer_hi if is_odd else s2,
        s3 if is_odd else peer_hi,
    )
    is_hi_half = (group & Int32(2)) != Int32(0)
    send_s2 = u_lo if is_hi_half else u_hi
    peer_s2 = cute.arch.shuffle_sync_bfly(send_s2, offset=8)
    w0 = peer_s2 if is_hi_half else u_lo
    w1 = u_hi if is_hi_half else peer_s2
    w2 = cute.arch.shuffle_sync_bfly(w0, offset=16)
    w3 = cute.arch.shuffle_sync_bfly(w1, offset=16)
    if lane < Int32(16):
        r_lane = row_base + quad * Int32(2) + (group & Int32(1))
        c_lane = first_col + (group >> Int32(1)) * Int32(8)
        if c_lane < Int32(col_limit) and r_lane < rows:
            st_global_v4_u32(
                out_base
                + (Int64(r_lane) * Int64(out_cols) + Int64(col_offset + c_lane))
                * Int64(2),
                w0,
                w1,
                w2,
                w3,
            )


@cute.jit
def _load_v4_u32(addr: Int64, coherent: cutlass.Constexpr[bool]):
    if cutlass.const_expr(coherent):
        return ld_global_v4_u32(addr)
    return _ld_global_nc_v4_u32_ro(addr)


@cute.jit
def _load_u8(addr: Int64, coherent: cutlass.Constexpr[bool]) -> Uint32:
    if cutlass.const_expr(coherent):
        return _ld_global_u8(addr)
    return _ld_global_nc_u8(addr)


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
def _f8_128x4_offset(row: Int32, g: Int32, k_blocks4: cutlass.Constexpr[int]) -> Int64:
    tile_r = row >> Int32(7)
    tile_k = g >> Int32(2)
    r_in = row & Int32(127)
    return (
        (Int64(tile_r) * Int64(k_blocks4) + Int64(tile_k)) * Int64(32)
        + Int64(r_in & Int32(31))
    ) * Int64(16) + Int64((r_in >> Int32(5)) * Int32(4) + (g & Int32(3)))


class MXFP8MultiRowTCGemvKernel:
    """Single-launch SM120a MXFP8 A16 Tensor-Core GEMV for up to 64 contiguous / 32 strided rows (N=16 or N=32 per CTA)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        max_m_tiles: int,
        split_k: int = 1,
        warps: int = 8,
        n_per_cta: int = 16,
        rope_head_dim: int = 0,
        rope_dim: int = 64,
        use_pdl: bool = False,
        rhs_prefetch_ready: bool = False,
        use_dsmem: bool = False,
    ):
        """Initialize kernel parameters.

        Set ``rhs_prefetch_ready=True`` only when RHS weight and scale tensors
        are ready before a dependent launch and remain unchanged until completion.
        """
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        self.max_m_tiles = int(max_m_tiles)
        self.split_k = int(split_k)
        self.n_per_cta = int(n_per_cta)
        self.use_pdl = bool(use_pdl)
        if type(rhs_prefetch_ready) is not bool:
            raise TypeError("rhs_prefetch_ready must be a boolean")
        self.rhs_prefetch_ready = rhs_prefetch_ready and self.use_pdl
        self.use_dsmem = bool(use_dsmem)
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        if self.n_per_cta not in (16, 32):
            raise ValueError(
                f"MXFP8 TC-GEMV requires n_per_cta in (16, 32), got {self.n_per_cta}"
            )
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        if self.rope_head_dim != 0:
            if (
                self.rope_head_dim < 128
                or (self.rope_head_dim & (self.rope_head_dim - 1)) != 0
                or self.rope_dim != 64
            ):
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires power-of-two head_dim >= 128 and rope_dim == 64, "
                    f"got head_dim={self.rope_head_dim}, rope_dim={self.rope_dim}"
                )
            if self.n <= 0 or self.n % 2 != 0:
                raise ValueError(
                    f"MXFP8 TC-GEMV fused RoPE requires positive even n so rotary pairs are complete, got n={self.n}"
                )
        self.nope_dim = self.rope_head_dim - self.rope_dim
        self.n_tiles = self.n_per_cta // 16
        self.k_blocks4 = (self.k // 32 + 3) // 4
        if self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "MXFP8 TC-GEMV requires 16-aligned in_features <= padded_k"
            )
        self.active_k = mxfp8_tc_gemv_active_k(self.in_features, self.k)
        if self.active_k % (64 * self.split_k) != 0:
            raise ValueError(
                f"MXFP8 TC-GEMV requires active_k={self.active_k} divisible by 64*split_k"
            )
        self.chunks_per_split = (self.active_k // 64) // self.split_k
        self.warps = effective_mxfp8_tc_gemv_warps(self.active_k, self.split_k, warps)
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self.pair_steps = (
            self.chunks_per_warp // 2
            if (
                self.n_tiles == 1
                and self.in_features == self.active_k
                and self.k % 128 == 0
                and self.chunks_per_warp >= 2
            )
            else 0
        )
        self._use_half_smem = (
            self.max_m_tiles == 1
            and self.n_tiles == 1
            and self.warps >= 2
            and self.warps % 2 == 0
        )
        self.smem_warp_slots = self.warps // 2 if self._use_half_smem else self.warps
        self.dynamic_smem_bytes = mxfp8_tc_gemv_dynamic_smem_bytes(
            self.warps, self.max_m_tiles * 8, self.n_tiles
        )

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32,
                    self.smem_warp_slots * _LANES * 4 * self.max_m_tiles * self.n_tiles,
                ],
                16,
            ],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            None,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def launch_rope(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        cos_sin: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            cute.make_tensor(cos_sin, cute.make_layout((Int64(1) << Int64(30),))),
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )
        else:
            launch_call.launch(
                grid=((self.n + self.n_per_cta - 1) // self.n_per_cta, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
                use_pdl=self.use_pdl,
            )

    @cute.jit
    def _maybe_rope(
        self,
        total: Float32,
        feature: Int32,
        row: Int32,
        rows: Int32,
        is_odd,
        in_rope,
        cos_sin,
    ) -> BFloat16:
        bf_val = total.to(BFloat16)
        if cutlass.const_expr(self.rope_head_dim > 0):
            if in_rope:
                val_f = Float32(bf_val)
                partner_f = cute.arch.shuffle_sync_bfly(val_f, offset=4)
                pair_idx = (
                    (feature & Int32(self.rope_head_dim - 1)) - Int32(self.nope_dim)
                ) >> Int32(1)
                r_safe = cutlass.min(row, rows - 1)
                c = Float32(cos_sin[Int64(r_safe) * Int64(64) + Int64(pair_idx)])
                s = Float32(
                    cos_sin[Int64(r_safe) * Int64(64) + Int64(32) + Int64(pair_idx)]
                )
                rot = (
                    (partner_f * s + val_f * c)
                    if is_odd
                    else (val_f * c - partner_f * s)
                )
                bf_val = rot.to(BFloat16)
        return bf_val

    @cute.jit
    def _store_epilogue_tile(
        self,
        out: cute.Tensor,
        out_base: Int64,
        nt: cutlass.Constexpr[int],
        mt: cutlass.Constexpr[int],
        first_n: Int32,
        rows: Int32,
        group: Int32,
        quad: Int32,
        lane: Int32,
        is_odd,
        in_rope,
        cos_sin,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
    ):
        if cutlass.const_expr(self.rope_head_dim > 0):
            f_lo = first_n + Int32(nt * 16) + group
            f_hi = first_n + Int32(nt * 16) + group + Int32(8)
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            b0 = self._maybe_rope(s0, f_lo, r0, rows, is_odd, in_rope, cos_sin)
            b1 = self._maybe_rope(s1, f_lo, r1, rows, is_odd, in_rope, cos_sin)
            b2 = self._maybe_rope(s2, f_hi, r0, rows, is_odd, in_rope, cos_sin)
            b3 = self._maybe_rope(s3, f_hi, r1, rows, is_odd, in_rope, cos_sin)
            if cutlass.const_expr(self.n % 8 == 0 and self.max_m_tiles == 1):
                _store_tile_f32_to_bf16_vec128(
                    out_base,
                    self.n,
                    self.n,
                    Int32(0),
                    first_n + Int32(nt * 16),
                    Int32(mt * 8),
                    rows,
                    group,
                    quad,
                    lane,
                    Float32(b0),
                    Float32(b1),
                    Float32(b2),
                    Float32(b3),
                )
            else:
                if f_lo < self.n:
                    if r0 < rows:
                        out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = b0
                    if r1 < rows:
                        out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = b1
                if f_hi < self.n:
                    if r0 < rows:
                        out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = b2
                    if r1 < rows:
                        out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = b3
        elif cutlass.const_expr(self.n % 8 == 0 and self.max_m_tiles == 1):
            _store_tile_f32_to_bf16_vec128(
                out_base,
                self.n,
                self.n,
                Int32(0),
                first_n + Int32(nt * 16),
                Int32(mt * 8),
                rows,
                group,
                quad,
                lane,
                s0,
                s1,
                s2,
                s3,
            )
        else:
            f_lo = first_n + Int32(nt * 16) + group
            f_hi = first_n + Int32(nt * 16) + group + Int32(8)
            r0 = Int32(mt * 8) + quad * Int32(2)
            r1 = r0 + Int32(1)
            if f_lo < self.n:
                if r0 < rows:
                    out[Int64(r0) * Int64(self.n) + Int64(f_lo)] = s0.to(BFloat16)
                if r1 < rows:
                    out[Int64(r1) * Int64(self.n) + Int64(f_lo)] = s1.to(BFloat16)
            if f_hi < self.n:
                if r0 < rows:
                    out[Int64(r0) * Int64(self.n) + Int64(f_hi)] = s2.to(BFloat16)
                if r1 < rows:
                    out[Int64(r1) * Int64(self.n) + Int64(f_hi)] = s3.to(BFloat16)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        cos_sin,
    ):
        tid, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        group = lane // 4
        quad = lane % 4
        first_n = Int32(n_tile) * self.n_per_cta
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        out_base = get_ptr_as_int64(out, Int64(0))

        acc = cute.make_rmem_tensor((self.n_tiles, self.max_m_tiles, 4), Float32)
        for nt in cutlass.range_constexpr(self.n_tiles):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                for e in cutlass.range_constexpr(4):
                    acc[nt, mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if cutlass.const_expr(self.n_tiles == 1):
            row_a = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            pair_steps = self.pair_steps
            if cutlass.const_expr(pair_steps > 0):
                chunk0 = split_chunk_base + warp * self.chunks_per_warp
                k_col0 = chunk0 * Int32(64) + quad * Int32(32)
                g0 = chunk0 * Int32(2) + quad
                wa_base = w_base + Int64(row_a) * Int64(self.k) + Int64(k_col0)
                wb_base = w_base + Int64(row_b) * Int64(self.k) + Int64(k_col0)
                sa_base = s_base + _f8_128x4_offset(row_a, g0, self.k_blocks4)
                sb_base = s_base + _f8_128x4_offset(row_b, g0, self.k_blocks4)
            # When rhs_prefetch_ready is set, weights and scales are immutable
            # prior to launch, so pair-step 0 weight and scale loads execute
            # before griddepcontrol_wait() to overlap DRAM/L2 fetch with the
            # preceding producer tail while activation loads stay post-wait.
            if cutlass.const_expr(
                self.use_pdl and self.rhs_prefetch_ready and pair_steps > 0
            ):
                if cutlass.const_expr(self.max_m_tiles == 1):
                    pre_pa = _load_weight_v8_u32(wa_base, True)
                    pre_pb = _load_weight_v8_u32(wb_base, True)
                else:
                    pre_pa = _load_weight_v8_u32_checked(w_base, wa_base, True)
                    pre_pb = _load_weight_v8_u32_checked(w_base, wb_base, True)
                pre_sa_u8 = _load_u8(sa_base, True)
                pre_sb_u8 = _load_u8(sb_base, True)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(pair_steps > 0):
                if cutlass.const_expr(self.max_m_tiles == 1):
                    x_row_stride_bytes = x_stride_elems * Int64(2)
                    x_ptr0 = (
                        x_base
                        + Int64(cutlass.min(group, rows - 1)) * x_row_stride_bytes
                        + Int64(k_col0) * Int64(2)
                    )
                    if cutlass.const_expr(pair_steps >= 2):
                        if cutlass.const_expr(self.rhs_prefetch_ready):
                            cur_pa = pre_pa
                            cur_pb = pre_pb
                            cur_sa_u8 = pre_sa_u8
                            cur_sb_u8 = pre_sb_u8
                        else:
                            cur_pa = _load_weight_v8_u32(wa_base, self.use_pdl)
                            cur_pb = _load_weight_v8_u32(wb_base, self.use_pdl)
                            cur_sa_u8 = _load_u8(sa_base, self.use_pdl)
                            cur_sb_u8 = _load_u8(sb_base, self.use_pdl)
                        for pstep in cutlass.range_constexpr(pair_steps):
                            if cutlass.const_expr(pstep + 1 < pair_steps):
                                next_pa = _load_weight_v8_u32(
                                    wa_base + Int64((pstep + 1) * 128), self.use_pdl
                                )
                                next_pb = _load_weight_v8_u32(
                                    wb_base + Int64((pstep + 1) * 128), self.use_pdl
                                )
                                next_sa_u8 = _load_u8(
                                    sa_base + Int64((pstep + 1) * 512), self.use_pdl
                                )
                                next_sb_u8 = _load_u8(
                                    sb_base + Int64((pstep + 1) * 512), self.use_pdl
                                )
                            sa = _ue8m0_to_bf16x2_sm120(cur_sa_u8)
                            sb = _ue8m0_to_bf16x2_sm120(cur_sb_u8)
                            for quarter in cutlass.range_constexpr(4):
                                wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pa[quarter * 2], sa
                                )
                                wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pa[quarter * 2 + 1], sa
                                )
                                wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pb[quarter * 2], sb
                                )
                                wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                    cur_pb[quarter * 2 + 1], sb
                                )
                                px = x_ptr0 + Int64(pstep * 256 + quarter * 16)
                                x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                    wa0,
                                    wb0,
                                    wa1,
                                    wb1,
                                    x0,
                                    x1,
                                )
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    wa2,
                                    wb2,
                                    wa3,
                                    wb3,
                                    x2,
                                    x3,
                                )
                                (
                                    acc[0, 0, 0],
                                    acc[0, 0, 1],
                                    acc[0, 0, 2],
                                    acc[0, 0, 3],
                                ) = (a0, a1, a2, a3)
                            if cutlass.const_expr(pstep + 1 < pair_steps):
                                cur_pa = next_pa
                                cur_pb = next_pb
                                cur_sa_u8 = next_sa_u8
                                cur_sb_u8 = next_sb_u8
                    else:
                        if cutlass.const_expr(self.rhs_prefetch_ready):
                            pa_words = pre_pa
                            pb_words = pre_pb
                            sa = _ue8m0_to_bf16x2_sm120(pre_sa_u8)
                            sb = _ue8m0_to_bf16x2_sm120(pre_sb_u8)
                        else:
                            pa_words = _load_weight_v8_u32(wa_base, self.use_pdl)
                            pb_words = _load_weight_v8_u32(wb_base, self.use_pdl)
                            sa = _ue8m0_to_bf16x2_sm120(_load_u8(sa_base, self.use_pdl))
                            sb = _ue8m0_to_bf16x2_sm120(_load_u8(sb_base, self.use_pdl))
                        for quarter in cutlass.range_constexpr(4):
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2 + 1], sb
                            )
                            px = x_ptr0 + Int64(quarter * 16)
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[0, 0, 0],
                                acc[0, 0, 1],
                                acc[0, 0, 2],
                                acc[0, 0, 3],
                                wa0,
                                wb0,
                                wa1,
                                wb1,
                                x0,
                                x1,
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa2,
                                wb2,
                                wa3,
                                wb3,
                                x2,
                                x3,
                            )
                            (
                                acc[0, 0, 0],
                                acc[0, 0, 1],
                                acc[0, 0, 2],
                                acc[0, 0, 3],
                            ) = (a0, a1, a2, a3)
                else:
                    for pstep in cutlass.range_constexpr(pair_steps):
                        chunk = (
                            split_chunk_base + warp * self.chunks_per_warp + pstep * 2
                        )
                        k_col = chunk * Int32(64) + quad * Int32(32)
                        g = chunk * Int32(2) + quad
                        w_off = Int64(k_col)
                        x_off = Int64(k_col) * Int64(2)
                        if cutlass.const_expr(self.rhs_prefetch_ready and pstep == 0):
                            pa_words = pre_pa
                            pb_words = pre_pb
                            sa = _ue8m0_to_bf16x2_sm120(pre_sa_u8)
                            sb = _ue8m0_to_bf16x2_sm120(pre_sb_u8)
                        else:
                            pa_words = _load_weight_v8_u32_checked(
                                w_base,
                                w_base + Int64(row_a) * Int64(self.k) + w_off,
                                self.use_pdl,
                            )
                            pb_words = _load_weight_v8_u32_checked(
                                w_base,
                                w_base + Int64(row_b) * Int64(self.k) + w_off,
                                self.use_pdl,
                            )
                            sa = _ue8m0_to_bf16x2_sm120(
                                _load_u8(
                                    s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                                    self.use_pdl,
                                )
                            )
                            sb = _ue8m0_to_bf16x2_sm120(
                                _load_u8(
                                    s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                                    self.use_pdl,
                                )
                            )
                        for quarter in cutlass.range_constexpr(4):
                            wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2], sa
                            )
                            wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pa_words[quarter * 2 + 1], sa
                            )
                            wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2], sb
                            )
                            wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                                pb_words[quarter * 2 + 1], sb
                            )
                            h_off = x_off + Int64(quarter * 16)
                            for mt in cutlass.range_constexpr(self.max_m_tiles):
                                token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                                px = (
                                    x_base
                                    + Int64(token) * (x_stride_elems * Int64(2))
                                    + h_off
                                )
                                x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    acc[0, mt, 0],
                                    acc[0, mt, 1],
                                    acc[0, mt, 2],
                                    acc[0, mt, 3],
                                    wa0,
                                    wb0,
                                    wa1,
                                    wb1,
                                    x0,
                                    x1,
                                )
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    wa2,
                                    wb2,
                                    wa3,
                                    wb3,
                                    x2,
                                    x3,
                                )
                                (
                                    acc[0, mt, 0],
                                    acc[0, mt, 1],
                                    acc[0, mt, 2],
                                    acc[0, mt, 3],
                                ) = (a0, a1, a2, a3)
            if cutlass.const_expr(pair_steps * 2 < self.chunks_per_warp):
                tail_l2_policy = create_l2_evict_first_policy()
                for step in cutlass.range_constexpr(
                    pair_steps * 2, self.chunks_per_warp
                ):
                    chunk = split_chunk_base + warp * self.chunks_per_warp + step
                    k_col = chunk * Int32(64) + quad * Int32(16)
                    g = chunk * Int32(2) + (quad >> Int32(1))
                    w_off = Int64(k_col)
                    x_off = Int64(k_col) * Int64(2)
                    pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                        w_base + Int64(row_a) * Int64(self.k) + w_off,
                        self.use_pdl,
                        tail_l2_policy,
                    )
                    pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                        w_base + Int64(row_b) * Int64(self.k) + w_off,
                        self.use_pdl,
                        tail_l2_policy,
                    )
                    sa = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_a, g, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    sb = _ue8m0_to_bf16x2_sm120(
                        _load_u8(
                            s_base + _f8_128x4_offset(row_b, g, self.k_blocks4),
                            self.use_pdl,
                        )
                    )
                    for half in cutlass.range_constexpr(2):
                        wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa0 if cutlass.const_expr(half == 0) else pa2, sa
                        )
                        wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pa1 if cutlass.const_expr(half == 0) else pa3, sa
                        )
                        wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb0 if cutlass.const_expr(half == 0) else pb2, sb
                        )
                        wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                            pb1 if cutlass.const_expr(half == 0) else pb3, sb
                        )
                        h_off = x_off + Int64(half * 16)
                        for mt in cutlass.range_constexpr(self.max_m_tiles):
                            token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                            px = (
                                x_base
                                + Int64(token) * (x_stride_elems * Int64(2))
                                + h_off
                            )
                            x0 = Uint32(0)
                            x1 = Uint32(0)
                            x2 = Uint32(0)
                            x3 = Uint32(0)
                            if cutlass.const_expr(
                                self.in_features == self.active_k
                            ) or k_col < Int32(self.in_features):
                                x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
                                wa0,
                                wb0,
                                wa1,
                                wb1,
                                x0,
                                x1,
                            )
                            a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                a0,
                                a1,
                                a2,
                                a3,
                                wa2,
                                wb2,
                                wa3,
                                wb3,
                                x2,
                                x3,
                            )
                            (
                                acc[0, mt, 0],
                                acc[0, mt, 1],
                                acc[0, mt, 2],
                                acc[0, mt, 3],
                            ) = (
                                a0,
                                a1,
                                a2,
                                a3,
                            )
        else:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
                cute.arch.griddepcontrol_launch_dependents()
            row_a0 = cutlass.min(first_n + group, Int32(self.n - 1))
            row_b0 = cutlass.min(first_n + group + 8, Int32(self.n - 1))
            row_a1 = cutlass.min(first_n + 16 + group, Int32(self.n - 1))
            row_b1 = cutlass.min(first_n + 16 + group + 8, Int32(self.n - 1))
            x_buf = cute.make_rmem_tensor((self.max_m_tiles, 4), Uint32)
            nt2_l2_policy = create_l2_evict_first_policy()
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                k_col = chunk * Int32(64) + quad * Int32(16)
                g = chunk * Int32(2) + (quad >> Int32(1))
                w_off = Int64(k_col)
                x_off = Int64(k_col) * Int64(2)
                pa0, pa1, pa2, pa3 = _load_weight_v4_u32(
                    w_base + Int64(row_a0) * Int64(self.k) + w_off,
                    self.use_pdl,
                    nt2_l2_policy,
                )
                pb0, pb1, pb2, pb3 = _load_weight_v4_u32(
                    w_base + Int64(row_b0) * Int64(self.k) + w_off,
                    self.use_pdl,
                    nt2_l2_policy,
                )
                pc0, pc1, pc2, pc3 = _load_weight_v4_u32(
                    w_base + Int64(row_a1) * Int64(self.k) + w_off,
                    self.use_pdl,
                    nt2_l2_policy,
                )
                pd0, pd1, pd2, pd3 = _load_weight_v4_u32(
                    w_base + Int64(row_b1) * Int64(self.k) + w_off,
                    self.use_pdl,
                    nt2_l2_policy,
                )
                sa0 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a0, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb0 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b0, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sa1 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_a1, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                sb1 = _ue8m0_to_bf16x2_sm120(
                    _load_u8(
                        s_base + _f8_128x4_offset(row_b1, g, self.k_blocks4),
                        self.use_pdl,
                    )
                )
                for half in cutlass.range_constexpr(2):
                    h_off = x_off + Int64(half * 16)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        token = cutlass.min(Int32(mt * 8) + group, rows - 1)
                        px = x_base + Int64(token) * (x_stride_elems * Int64(2)) + h_off
                        x0 = Uint32(0)
                        x1 = Uint32(0)
                        x2 = Uint32(0)
                        x3 = Uint32(0)
                        if cutlass.const_expr(
                            self.in_features == self.active_k
                        ) or k_col < Int32(self.in_features):
                            x0, x1, x2, x3 = _load_v4_u32(px, self.use_pdl)
                        x_buf[mt, 0], x_buf[mt, 1], x_buf[mt, 2], x_buf[mt, 3] = (
                            x0,
                            x1,
                            x2,
                            x3,
                        )
                    # N-tile 0
                    wa0, wa1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa0 if cutlass.const_expr(half == 0) else pa2, sa0
                    )
                    wa2, wa3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pa1 if cutlass.const_expr(half == 0) else pa3, sa0
                    )
                    wb0, wb1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb0 if cutlass.const_expr(half == 0) else pb2, sb0
                    )
                    wb2, wb3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pb1 if cutlass.const_expr(half == 0) else pb3, sb0
                    )
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[0, mt, 0],
                            acc[0, mt, 1],
                            acc[0, mt, 2],
                            acc[0, mt, 3],
                            wa0,
                            wb0,
                            wa1,
                            wb1,
                            x_buf[mt, 0],
                            x_buf[mt, 1],
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wa2,
                            wb2,
                            wa3,
                            wb3,
                            x_buf[mt, 2],
                            x_buf[mt, 3],
                        )
                        acc[0, mt, 0], acc[0, mt, 1], acc[0, mt, 2], acc[0, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )
                    # N-tile 1
                    wc0, wc1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pc0 if cutlass.const_expr(half == 0) else pc2, sa1
                    )
                    wc2, wc3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pc1 if cutlass.const_expr(half == 0) else pc3, sa1
                    )
                    wd0, wd1 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pd0 if cutlass.const_expr(half == 0) else pd2, sb1
                    )
                    wd2, wd3 = _e4m3x4_scaled_to_bf16x2x2_sm120(
                        pd1 if cutlass.const_expr(half == 0) else pd3, sb1
                    )
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            acc[1, mt, 0],
                            acc[1, mt, 1],
                            acc[1, mt, 2],
                            acc[1, mt, 3],
                            wc0,
                            wd0,
                            wc1,
                            wd1,
                            x_buf[mt, 0],
                            x_buf[mt, 1],
                        )
                        a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                            a0,
                            a1,
                            a2,
                            a3,
                            wc2,
                            wd2,
                            wc3,
                            wd3,
                            x_buf[mt, 2],
                            x_buf[mt, 3],
                        )
                        acc[1, mt, 0], acc[1, mt, 1], acc[1, mt, 2], acc[1, mt, 3] = (
                            a0,
                            a1,
                            a2,
                            a3,
                        )

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout(
                (self.smem_warp_slots * _LANES * 4 * self.max_m_tiles * self.n_tiles,)
            )
        )
        if cutlass.const_expr(self._use_half_smem):
            half_w = self.warps // 2
            if warp >= Int32(half_w):
                base = ((warp - Int32(half_w)) * _LANES + lane) * 4
                partials[base + 0] = acc[0, 0, 0]
                partials[base + 1] = acc[0, 0, 1]
                partials[base + 2] = acc[0, 0, 2]
                partials[base + 3] = acc[0, 0, 3]
            cute.arch.sync_threads()
            h0 = acc[0, 0, 0]
            h1 = acc[0, 0, 1]
            h2 = acc[0, 0, 2]
            h3 = acc[0, 0, 3]
            if warp < Int32(half_w):
                pbase = (warp * _LANES + lane) * 4
                h0 = h0 + partials[pbase + 0]
                h1 = h1 + partials[pbase + 1]
                h2 = h2 + partials[pbase + 2]
                h3 = h3 + partials[pbase + 3]
                if cutlass.const_expr(half_w > 1):
                    if warp > Int32(0):
                        partials[pbase + 0] = h0
                        partials[pbase + 1] = h1
                        partials[pbase + 2] = h2
                        partials[pbase + 3] = h3
            if cutlass.const_expr(half_w > 1):
                cute.arch.sync_threads()
                if warp == Int32(0):
                    for w_i in cutlass.range_constexpr(1, half_w):
                        pbase = (w_i * _LANES + lane) * 4
                        h0 = h0 + partials[pbase + 0]
                        h1 = h1 + partials[pbase + 1]
                        h2 = h2 + partials[pbase + 2]
                        h3 = h3 + partials[pbase + 3]
            acc[0, 0, 0], acc[0, 0, 1], acc[0, 0, 2], acc[0, 0, 3] = h0, h1, h2, h3
        elif cutlass.const_expr(self.warps > 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    base = ((slot_idx * self.warps + warp) * _LANES + lane) * 4
                    for e in cutlass.range_constexpr(4):
                        partials[base + e] = acc[nt, mt, e]
            cute.arch.sync_threads()

        is_odd = (group & Int32(1)) != Int32(0)
        t0 = Float32(0.0)
        t1 = Float32(0.0)
        t2 = Float32(0.0)
        t3 = Float32(0.0)
        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        if cutlass.const_expr(self.split_k == 1):
            for nt in cutlass.range_constexpr(self.n_tiles):
                in_rope = False
                if cutlass.const_expr(self.rope_head_dim > 0):
                    in_rope = (
                        (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                    ) >= Int32(self.nope_dim)
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                            t0 = acc[nt, mt, 0]
                            t1 = acc[nt, mt, 1]
                            t2 = acc[nt, mt, 2]
                            t3 = acc[nt, mt, 3]
                        else:
                            pbase0 = ((slot_idx * self.warps) * _LANES + lane) * 4
                            t0 = partials[pbase0 + 0]
                            t1 = partials[pbase0 + 1]
                            t2 = partials[pbase0 + 2]
                            t3 = partials[pbase0 + 3]
                            for w_i in cutlass.range_constexpr(1, self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        self._store_epilogue_tile(
                            out,
                            out_base,
                            nt,
                            mt,
                            first_n,
                            rows,
                            group,
                            quad,
                            lane,
                            is_odd,
                            in_rope,
                            cos_sin,
                            t0,
                            t1,
                            t2,
                            t3,
                        )
        elif cutlass.const_expr(self.use_dsmem):
            partials_addr = shared_ptr_to_u32(storage.partials.data_ptr())
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                            t0 = acc[nt, mt, 0]
                            t1 = acc[nt, mt, 1]
                            t2 = acc[nt, mt, 2]
                            t3 = acc[nt, mt, 3]
                        else:
                            pbase0 = ((slot_idx * self.warps) * _LANES + lane) * 4
                            t0 = partials[pbase0 + 0]
                            t1 = partials[pbase0 + 1]
                            t2 = partials[pbase0 + 2]
                            t3 = partials[pbase0 + 3]
                            for w_i in cutlass.range_constexpr(1, self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        p_out = (slot_idx * self.smem_warp_slots * _LANES + lane) * 4
                        partials[p_out + 0] = t0
                        partials[p_out + 1] = t1
                        partials[p_out + 2] = t2
                        partials[p_out + 3] = t3
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            dsm_off = partials_addr + Int32(
                                (slot_idx * self.smem_warp_slots * _LANES + lane) * 16
                            )
                            s0, s1, s2, s3 = ld_dsm_v4_f32(dsm_off, Int32(0))
                            for sp in cutlass.range_constexpr(1, self.split_k):
                                v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            self._store_epilogue_tile(
                                out,
                                out_base,
                                nt,
                                mt,
                                first_n,
                                rows,
                                group,
                                quad,
                                lane,
                                is_odd,
                                in_rope,
                                cos_sin,
                                s0,
                                s1,
                                s2,
                                s3,
                            )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems = self.n_tiles * self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for nt in cutlass.range_constexpr(self.n_tiles):
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    slot_idx = nt * self.max_m_tiles + mt
                    if warp == Int32(slot_idx % self.warps):
                        if cutlass.const_expr(self._use_half_smem or self.warps == 1):
                            t0 = acc[nt, mt, 0]
                            t1 = acc[nt, mt, 1]
                            t2 = acc[nt, mt, 2]
                            t3 = acc[nt, mt, 3]
                        else:
                            pbase0 = ((slot_idx * self.warps) * _LANES + lane) * 4
                            t0 = partials[pbase0 + 0]
                            t1 = partials[pbase0 + 1]
                            t2 = partials[pbase0 + 2]
                            t3 = partials[pbase0 + 3]
                            for w_i in cutlass.range_constexpr(1, self.warps):
                                pbase = (
                                    (slot_idx * self.warps + w_i) * _LANES + lane
                                ) * 4
                                t0 = t0 + partials[pbase + 0]
                                t1 = t1 + partials[pbase + 1]
                                t2 = t2 + partials[pbase + 2]
                                t3 = t3 + partials[pbase + 3]
                        vaddr = scratch_base + (
                            sbase + Int64((slot_idx * _LANES + lane) * 4)
                        ) * Int64(4)
                        _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                partials[Int32(0)] = (
                    Float32(1.0) if old == Uint32(self.split_k - 1) else Float32(0.0)
                )
            cute.arch.sync_threads()
            if partials[Int32(0)] != Float32(0.0):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for nt in cutlass.range_constexpr(self.n_tiles):
                    in_rope = False
                    if cutlass.const_expr(self.rope_head_dim > 0):
                        in_rope = (
                            (first_n + nt * 16) & Int32(self.rope_head_dim - 1)
                        ) >= Int32(self.nope_dim)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        slot_idx = nt * self.max_m_tiles + mt
                        if warp == Int32(slot_idx % self.warps):
                            lane_off = Int64((slot_idx * _LANES + lane) * 4)
                            raddr0 = scratch_base + (tbase + lane_off) * Int64(4)
                            s0, s1, s2, s3 = _ld_global_cg_v4_f32(raddr0)
                            for sp in cutlass.range_constexpr(1, self.split_k):
                                raddr = scratch_base + (
                                    tbase + Int64(sp) * tile_elems + lane_off
                                ) * Int64(4)
                                v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                                s0 = s0 + v0
                                s1 = s1 + v1
                                s2 = s2 + v2
                                s3 = s3 + v3
                            self._store_epilogue_tile(
                                out,
                                out_base,
                                nt,
                                mt,
                                first_n,
                                rows,
                                group,
                                quad,
                                lane,
                                is_odd,
                                in_rope,
                                cos_sin,
                                s0,
                                s1,
                                s2,
                                s3,
                            )
                cute.arch.sync_threads()
                if Int32(tid) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))


@program_cache
def _compile_mxfp8_tc_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    use_pdl: bool,
    rhs_prefetch_ready: bool,
    use_dsmem: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    use_pdl = bool(use_pdl)
    if type(rhs_prefetch_ready) is not bool:
        raise TypeError("rhs_prefetch_ready must be a boolean")
    rhs_prefetch_ready = rhs_prefetch_ready and use_pdl
    use_dsmem = bool(use_dsmem)
    kernel = MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        use_pdl=use_pdl,
        rhs_prefetch_ready=rhs_prefetch_ready,
        use_dsmem=use_dsmem,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
        use_pdl,
        rhs_prefetch_ready,
        use_dsmem,
    )
    w_align = 32 if (kernel.pair_steps > 0 and max_m_tiles == 1) else 16
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            Uint8,
            32 if w_align == 32 else 16,
            cute.AddressSpace.gmem,
            assumed_align=w_align,
        ),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_tc_gemv", 22, key
            ),
        )

    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    require_w_align32 = kernel.pair_steps > 0 and max_m_tiles == 1
    require_out_align16 = kernel.n % 8 == 0 and max_m_tiles == 1

    def run(source, values, scale_bytes, output, scratch, flags, stream):
        if flags is not None and flags.device != source.device:
            raise ValueError(
                f"split_k > 1 flags must reside on {source.device}, got {flags.device}"
            )
        if require_w_align32 and int(values.data_ptr()) % 32 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV paired 256-bit weight loads require 32-byte-aligned weight storage"
            )
        if require_out_align16 and int(output.data_ptr()) % 16 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV vectorized output stores require 16-byte-aligned output storage"
            )
        if source.shape[0] == 0:
            return
        cu_stream = cuda_stream_from_int_or_current(stream)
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
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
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
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=w_align,
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    run.dynamic_smem_bytes = kernel.dynamic_smem_bytes
    return attach_programs(run, raw)


def _mxfp8_tc_gemv_auto_dsmem(
    ordinal: int,
    n: int,
    split_k: int,
    n_per_cta: int,
    max_rows: int = 8,
    warps: int = 4,
    in_features: int | None = None,
    padded_k: int | None = None,
) -> bool:
    n_per_cta = int(n_per_cta)
    n_tiles = max(1, n_per_cta // 16)
    n_blocks = (int(n) + n_per_cta - 1) // n_per_cta
    if in_features is not None and padded_k is not None:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    else:
        eff_warps = max(1, int(warps))
    max_m_tiles = (int(max_rows) + 7) // 8
    est_regs = (48 + 14 * max_m_tiles) if n_tiles == 1 else (64 + 24 * max_m_tiles)
    return sm120_dsmem_auto_enabled(
        ordinal,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=eff_warps,
        max_rows=max_rows,
        n_tiles=n_tiles,
        estimated_regs_per_thread=est_regs,
        max_rows_for_split4=None,
        env_var="B12X_TC_GEMV_DSMEM_SPLIT",
    )


def compile_mxfp8_tc_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    *,
    use_pdl: bool | None = None,
    rhs_prefetch_ready: bool = False,
    use_dsmem: bool | None = None,
):
    """Compile MXFP8 TC-GEMV; set ``rhs_prefetch_ready=True`` only for pre-launch-immutable RHS."""
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MXFP8_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    if type(rhs_prefetch_ready) is not bool:
        raise TypeError("rhs_prefetch_ready must be a boolean")
    resolved_rhs_prefetch = rhs_prefetch_ready and resolved_pdl
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            n_per_cta,
            max_rows=max_rows,
            warps=warps,
            in_features=in_features,
            padded_k=padded_k,
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem:
            validate_explicit_dsmem_cluster(
                ordinal,
                num_splits=split_k,
                feasible_fn=sm120_dsmem_cluster_feasible,
            )
    launcher = _compile_mxfp8_tc_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        resolved_pdl,
        resolved_rhs_prefetch,
        resolved_dsmem,
    )
    if resolved_dsmem:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
        n_blocks = (int(n) + int(n_per_cta) - 1) // int(n_per_cta)
        n_tiles = int(n_per_cta) // 16
        dynamic_smem = getattr(
            launcher,
            "dynamic_smem_bytes",
            mxfp8_tc_gemv_dynamic_smem_bytes(eff_warps, max_rows, n_tiles),
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dynamic_smem,
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_mxfp8_tc_gemv_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    n_per_cta,
                    resolved_pdl,
                    resolved_rhs_prefetch,
                    False,
                )
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled MXFP8MultiRowTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_mxfp8_tc_gemv.cache_clear = _compile_mxfp8_tc_gemv_cached.cache_clear
compile_mxfp8_tc_gemv.cache_info = _compile_mxfp8_tc_gemv_cached.cache_info


@program_cache
def _compile_mxfp8_tc_gemv_rope_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int,
    head_dim: int,
    rope_dim: int,
    use_pdl: bool,
    rhs_prefetch_ready: bool,
    use_dsmem: bool,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
    eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
    n_per_cta = int(n_per_cta)
    head_dim = int(head_dim)
    rope_dim = int(rope_dim)
    use_pdl = bool(use_pdl)
    if type(rhs_prefetch_ready) is not bool:
        raise TypeError("rhs_prefetch_ready must be a boolean")
    rhs_prefetch_ready = rhs_prefetch_ready and use_pdl
    use_dsmem = bool(use_dsmem)
    kernel = MXFP8MultiRowTCGemvKernel(
        n,
        in_features,
        padded_k,
        max_m_tiles,
        split_k=split_k,
        warps=eff_warps,
        n_per_cta=n_per_cta,
        rope_head_dim=head_dim,
        rope_dim=rope_dim,
        use_pdl=use_pdl,
        rhs_prefetch_ready=rhs_prefetch_ready,
        use_dsmem=use_dsmem,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        max_m_tiles,
        int(split_k),
        eff_warps,
        n_per_cta,
        head_dim,
        rope_dim,
        use_pdl,
        rhs_prefetch_ready,
        use_dsmem,
    )
    w_align = 32 if (kernel.pair_steps > 0 and max_m_tiles == 1) else 16
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(
            Uint8,
            32 if w_align == 32 else 16,
            cute.AddressSpace.gmem,
            assumed_align=w_align,
        ),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel.launch_rope,
            *fake,
            Int32(1),
            Int64(in_features),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_tc_gemv_rope", 16, key
            ),
        )

    partials_bytes = mxfp8_tc_gemv_partials_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    flags_bytes = mxfp8_tc_gemv_flags_bytes(n, split_k, n_per_cta)
    required_workspace = mxfp8_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, split_k, n_per_cta
    )
    require_w_align32 = kernel.pair_steps > 0 and max_m_tiles == 1
    require_out_align16 = kernel.n % 8 == 0 and max_m_tiles == 1

    def run(source, values, scale_bytes, output, cos_sin, scratch, flags, stream):
        if flags is not None and flags.device != source.device:
            raise ValueError(
                f"split_k > 1 flags must reside on {source.device}, got {flags.device}"
            )
        if require_w_align32 and int(values.data_ptr()) % 32 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV paired 256-bit weight loads require 32-byte-aligned weight storage"
            )
        if require_out_align16 and int(output.data_ptr()) % 16 != 0:
            raise ValueError(
                "MXFP8 TC-GEMV vectorized output stores require 16-byte-aligned output storage"
            )
        if source.shape[0] == 0:
            return
        cu_stream = cuda_stream_from_int_or_current(stream)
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
                flags = scratch_u8[partials_bytes : partials_bytes + flags_bytes].view(
                    torch.uint32
                )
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
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if scratch is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if flags is not None
            else make_ptr(
                Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8,
                    values.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=w_align,
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Float32,
                    cos_sin.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    run.dynamic_smem_bytes = kernel.dynamic_smem_bytes
    return attach_programs(run, raw)


def compile_mxfp8_tc_gemv_rope(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    n_per_cta: int = 16,
    head_dim: int = 512,
    rope_dim: int = 64,
    *,
    use_pdl: bool | None = None,
    rhs_prefetch_ready: bool = False,
    use_dsmem: bool | None = None,
):
    """Compile fused-RoPE MXFP8 TC-GEMV; set ``rhs_prefetch_ready=True`` only for pre-launch-immutable RHS."""
    resolved_pdl = (
        sm120_consumer_pdl_enabled(ordinal, env_var="B12X_MXFP8_TC_GEMV_PDL")
        if use_pdl is None
        else bool(use_pdl)
    )
    if type(rhs_prefetch_ready) is not bool:
        raise TypeError("rhs_prefetch_ready must be a boolean")
    resolved_rhs_prefetch = rhs_prefetch_ready and resolved_pdl
    auto_dsmem = use_dsmem is None
    if auto_dsmem:
        resolved_dsmem = _mxfp8_tc_gemv_auto_dsmem(
            ordinal,
            n,
            split_k,
            n_per_cta,
            max_rows=max_rows,
            warps=warps,
            in_features=in_features,
            padded_k=padded_k,
        )
    else:
        resolved_dsmem = bool(use_dsmem)
        if resolved_dsmem:
            validate_explicit_dsmem_cluster(
                ordinal,
                num_splits=split_k,
                feasible_fn=sm120_dsmem_cluster_feasible,
            )
    launcher = _compile_mxfp8_tc_gemv_rope_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        head_dim,
        rope_dim,
        resolved_pdl,
        resolved_rhs_prefetch,
        resolved_dsmem,
    )
    if resolved_dsmem:
        active_k = mxfp8_tc_gemv_active_k(in_features, padded_k)
        eff_warps = effective_mxfp8_tc_gemv_warps(active_k, split_k, warps)
        n_blocks = (int(n) + int(n_per_cta) - 1) // int(n_per_cta)
        n_tiles = int(n_per_cta) // 16
        dynamic_smem = getattr(
            launcher,
            "dynamic_smem_bytes",
            mxfp8_tc_gemv_dynamic_smem_bytes(eff_warps, max_rows, n_tiles),
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=eff_warps * _LANES,
            dynamic_smem_bytes=dynamic_smem,
            require_single_wave=auto_dsmem
            and sm120_dsmem_auto_requires_single_wave(ordinal),
            ordinal=ordinal,
        ):
            if auto_dsmem:
                return _compile_mxfp8_tc_gemv_rope_cached(
                    ordinal,
                    n,
                    in_features,
                    padded_k,
                    max_rows,
                    split_k,
                    warps,
                    n_per_cta,
                    head_dim,
                    rope_dim,
                    resolved_pdl,
                    resolved_rhs_prefetch,
                    False,
                )
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled MXFP8MultiRowTCGemvKernel (rope) cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_mxfp8_tc_gemv_rope.cache_clear = _compile_mxfp8_tc_gemv_rope_cached.cache_clear
compile_mxfp8_tc_gemv_rope.cache_info = _compile_mxfp8_tc_gemv_rope_cached.cache_info
