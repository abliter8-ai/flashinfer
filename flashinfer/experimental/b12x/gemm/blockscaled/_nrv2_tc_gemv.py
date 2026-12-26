"""Single-launch SM120a NRV2 (PRQ2) A16 Tensor-Core GEMV for up to 32 BF16 rows.

Streams compact NRV2 seeds directly from ``BlockQuantLinearWeight`` storage
(``[N/B, K/256, B, 64]`` uint8 where ``B = 128`` if ``N % 128 == 0`` else ``8``)
and signed E4M3 scales (``[K/256, N, 256/G]`` uint8 for ``G in {16, 32, 64, 128}``)
without duplicating weights. Seed loads use read-only ``L1::no_allocate`` with an
``L2::evict_first`` cache policy so weight streaming does not evict live BF16
activations from L1/L2.

Each warp owns 16 output features and decodes 8 uint16 seeds (64 E2M1 weights)
per K=256 chunk via native SM120a PTX (``mad.lo.u32`` LCG expansion,
``cvt.rn.bf16x2.e2m1x2``, ``cvt.rn.bf16x2.e4m3x2``, and ``mul.bf16x2`` — exact
in BF16 for all finite E2M1 x E4M3 products), contracting against up to 4x8 = 32
BF16 activation rows through ``bf16_mma_m16n8k16_f32``.

When ``N % 128 == 0``, rows ``first_n + 0..7`` and ``first_n + 8..15`` reside
in the same contiguous ``B = 128`` weight tile at fixed byte offset +512 and
fixed scale offset ``+8 * (256 / G)``, allowing a single base pointer per warp
for seeds and scales to keep register usage at or below 64 registers/thread.
Fine-grained G=16 scales stay packed in two 32-bit registers until each pair of
quarter-chunks consumes them, and warp partials transpose through bank-conflict-free
shared memory for parallel reduction and coalesced global BF16 stores.

Multi-chunk K=256 loops software-pipeline seed and scale loads one K=256 step
ahead of BF16 dequantization and Tensor-Core MMA to hide global memory latency.
2D warp tiling (``warps_n = tile_n // 16`` x ``warps_k``) lets multiple N-warps
share the same K=256 activation slice in L1 for multi-row decode (M > 8) while
keeping per-warp accumulator register pressure constant.  When ``split_k > 1``,
K=256 blocks are partitioned evenly across CTAs (supporting arbitrary K % 256 ==
0, including non-power-of-two K such as 5376 = 21 x 256) and reduced either
through SM120/SM121 Distributed Shared Memory (DSMEM) clusters
(``cluster=(1, split_k, 1)``, zero scratch workspace and zero flag memset) or
via L2-coherent global scratch loads and an atomic arrival counter reset by the
last CTA before exit (CUDA-graph safe).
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
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    require_min_compute_sms,
    zero_u32_async,
)
from b12x._lib.utils.dsmem import (
    SM120_DSMEM_CLUSTER_SIZES,
    SM120_DSMEM_MAX_CLUSTER_CTAS_PER_SM,
    estimate_dsmem_ctas_per_sm,
    sm120_dsmem_auto_policy,
    sm120_dsmem_cluster_feasible,
    validate_launcher_dsmem_cluster,
)
from b12x._lib.utils.pointers import make_ptr

NRV2_TC_GEMV_MAX_ROWS = 32
_LANES = 32


def nrv2_tc_gemv_partials_bytes(
    num_tokens: int, out_features: int, tile_n: int, split_k: int
) -> int:
    if int(split_k) <= 1:
        return 0
    n_tiles = (int(out_features) + int(tile_n) - 1) // int(tile_n)
    warps_n = int(tile_n) // 16
    m_tiles = (int(num_tokens) + 7) // 8
    return align_up(
        n_tiles * int(split_k) * warps_n * m_tiles * 128 * 4,
        SCRATCH_ALIGN_BYTES,
    )


def nrv2_tc_gemv_flags_bytes(out_features: int, tile_n: int, split_k: int) -> int:
    if int(split_k) <= 1:
        return 0
    return ((int(out_features) + int(tile_n) - 1) // int(tile_n)) * 4


def nrv2_tc_gemv_workspace_bytes(
    num_tokens: int, out_features: int, tile_n: int, split_k: int
) -> int:
    """Return total caller-owned scratch bytes (256B-aligned partials + flags)."""
    if int(split_k) <= 1:
        return 0
    return nrv2_tc_gemv_partials_bytes(
        num_tokens, out_features, tile_n, split_k
    ) + align_up(
        nrv2_tc_gemv_flags_bytes(out_features, tile_n, split_k),
        SCRATCH_ALIGN_BYTES,
    )


def effective_nrv2_tc_gemv_warps(padded_k: int, split_k: int, warps_k: int) -> int:
    kb_total = int(padded_k) // 256
    max_chunks_per_split = (kb_total + int(split_k) - 1) // int(split_k)
    return max(1, min(int(warps_k), max_chunks_per_split))


def nrv2_tc_gemv_dynamic_smem_bytes(
    max_rows: int,
    tile_n: int,
    padded_k: int,
    split_k: int,
    warps_k: int,
    *,
    use_dsmem: bool = False,
) -> int:
    """Return dynamic shared-memory bytes required by ``NRV2MultiRowTCGemvKernel``."""
    max_m_tiles = (int(max_rows) + 7) // 8
    warps_n = int(tile_n) // 16
    eff_warps_k = effective_nrv2_tc_gemv_warps(padded_k, split_k, warps_k)
    tile_elems = max_m_tiles * 128
    warp_stride = tile_elems + 1
    raw_partials_bytes = warps_n * eff_warps_k * warp_stride * 4
    if use_dsmem:
        return align_up(raw_partials_bytes, 16) + warps_n * tile_elems * 4
    return align_up(raw_partials_bytes + 4, 16)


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
def ld_global_nc_noalloc_evict_first_v4_u32(
    base_ptr: Int64, cache_policy: Uint64, *, loc=None, ip=None
):
    """Load 128 bits via the read-only path with L1::no_allocate and L2 cache policy."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$4], $5;",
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
def _ld_global_nc_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nrv2_pair_g16_fused(
    va_addr: Int64, sa_addr: Int64, pol: Uint64, *, loc=None, ip=None
):
    """Issue paired row-a and row-b (+512B seeds, +128B G=16 scales) loads with L2::256B in one burst."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 10),
        [
            Int64(va_addr).ir_value(loc=loc, ip=ip),
            Int64(sa_addr).ir_value(loc=loc, ip=ip),
            Uint64(pol).ir_value(loc=loc, ip=ip),
        ],
        """{
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$10], $12;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$4, $5, $6, $7}, [$10+512], $12;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 $8, [$11], $12;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 $9, [$11+128], $12;
        }""",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(10)
    )


@dsl_user_op
def _ld_nrv2_pair_g16_burst(
    va_addr: Int64,
    vb_addr: Int64,
    sa_addr: Int64,
    sb_addr: Int64,
    pol: Uint64,
    *,
    loc=None,
    ip=None,
):
    """Issue row-a and row-b seed and G=16 scale loads with L2::256B for separate row addresses."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 10),
        [
            Int64(va_addr).ir_value(loc=loc, ip=ip),
            Int64(vb_addr).ir_value(loc=loc, ip=ip),
            Int64(sa_addr).ir_value(loc=loc, ip=ip),
            Int64(sb_addr).ir_value(loc=loc, ip=ip),
            Uint64(pol).ir_value(loc=loc, ip=ip),
        ],
        """{
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$10], $14;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$4, $5, $6, $7}, [$11], $14;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 $8, [$12], $14;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 $9, [$13], $14;
        }""",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(10)
    )


@dsl_user_op
def _ld_nrv2_pair_g32_fused(
    va_addr: Int64, sa_addr: Int64, pol: Uint64, *, loc=None, ip=None
):
    """Issue paired row-a and row-b (+512B seeds L2::256B, +64B G=32 scales L2::128B) loads in one burst."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 10),
        [
            Int64(va_addr).ir_value(loc=loc, ip=ip),
            Int64(sa_addr).ir_value(loc=loc, ip=ip),
            Uint64(pol).ir_value(loc=loc, ip=ip),
        ],
        """{
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$10], $12;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$4, $5, $6, $7}, [$10+512], $12;
            ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 $8, [$11], $12;
            ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 $9, [$11+64], $12;
        }""",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(10)
    )


@dsl_user_op
def _ld_nrv2_pair_g32_burst(
    va_addr: Int64,
    vb_addr: Int64,
    sa_addr: Int64,
    sb_addr: Int64,
    pol: Uint64,
    *,
    loc=None,
    ip=None,
):
    """Issue row-a and row-b seed (L2::256B) and G=32 scale (L2::128B) loads for separate row addresses."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 10),
        [
            Int64(va_addr).ir_value(loc=loc, ip=ip),
            Int64(vb_addr).ir_value(loc=loc, ip=ip),
            Int64(sa_addr).ir_value(loc=loc, ip=ip),
            Int64(sb_addr).ir_value(loc=loc, ip=ip),
            Uint64(pol).ir_value(loc=loc, ip=ip),
        ],
        """{
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$0, $1, $2, $3}, [$10], $14;
            ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {$4, $5, $6, $7}, [$11], $14;
            ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 $8, [$12], $14;
            ld.global.nc.L1::no_allocate.L2::128B.L2::cache_hint.u16 $9, [$13], $14;
        }""",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,l,l,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(10)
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
def _e4m3_to_bf16x2_sm120(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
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
                cvt.rn.bf16x2.e4m3x2 $0, sf;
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
def _e4m3x2_to_bf16x2x2_sm120(scale_pair: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(scale_pair).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 sf16;
            .reg .b32 bf01;
            cvt.u16.u32 sf16, $2;
            cvt.rn.bf16x2.e4m3x2 bf01, sf16;
            prmt.b32 $0, bf01, bf01, 0x1010;
            prmt.b32 $1, bf01, bf01, 0x3232;
        }""",
        "=r,=r,r",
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
def _e4m3x4_hi_to_bf16x2x2_sm120(scale_quad: Uint32, *, loc=None, ip=None):
    """Convert bytes 2 and 3 of a packed E4M3 quad into two replicated bf16x2 scales."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(scale_quad).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 e01, e23;
            .reg .b32 b23;
            mov.b32 {e01, e23}, $2;
            cvt.rn.bf16x2.e4m3x2 b23, e23;
            prmt.b32 $0, b23, b23, 0x1010;
            prmt.b32 $1, b23, b23, 0x3232;
        }""",
        "=r,=r,r",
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
def _e4m3x4_to_bf16x2x4_sm120(scale_quad: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(scale_quad).ir_value(loc=loc, ip=ip)],
        """{
            .reg .b16 e01, e23;
            .reg .b32 b01, b23;
            mov.b32 {e01, e23}, $4;
            cvt.rn.bf16x2.e4m3x2 b01, e01;
            cvt.rn.bf16x2.e4m3x2 b23, e23;
            prmt.b32 $0, b01, b01, 0x1010;
            prmt.b32 $1, b01, b01, 0x3232;
            prmt.b32 $2, b23, b23, 0x1010;
            prmt.b32 $3, b23, b23, 0x3232;
        }""",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _nrv2_seed_pair_to_bf16x2x8_sm120(
    seed_pair: Uint32, sf_bf16x2: Uint32, *, loc=None, ip=None
):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [
            Uint32(seed_pair).ir_value(loc=loc, ip=ip),
            Uint32(sf_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """{
            .reg .b32 s0, s1, w0, w1, v0, v1, v2, v3, v4, v5, v6, v7;
            .reg .b16 h01, h23, h45, h67;
            .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;
            and.b32 s0, $8, 0xffff;
            shr.u32 s1, $8, 16;
            mad.lo.u32 w0, s0, 1664525, 1013904223;
            mad.lo.u32 w1, s1, 1664525, 1013904223;
            mov.b32 {h01, h23}, w0;
            mov.b16 {q0, q1}, h01;
            mov.b16 {q2, q3}, h23;
            mov.b32 {h45, h67}, w1;
            mov.b16 {q4, q5}, h45;
            mov.b16 {q6, q7}, h67;
            cvt.rn.bf16x2.e2m1x2 v0, q0;
            cvt.rn.bf16x2.e2m1x2 v1, q1;
            cvt.rn.bf16x2.e2m1x2 v2, q2;
            cvt.rn.bf16x2.e2m1x2 v3, q3;
            cvt.rn.bf16x2.e2m1x2 v4, q4;
            cvt.rn.bf16x2.e2m1x2 v5, q5;
            cvt.rn.bf16x2.e2m1x2 v6, q6;
            cvt.rn.bf16x2.e2m1x2 v7, q7;
            mul.bf16x2 $0, v0, $9;
            mul.bf16x2 $1, v1, $9;
            mul.bf16x2 $2, v2, $9;
            mul.bf16x2 $3, v3, $9;
            mul.bf16x2 $4, v4, $9;
            mul.bf16x2 $5, v5, $9;
            mul.bf16x2 $6, v6, $9;
            mul.bf16x2 $7, v7, $9;
        }""",
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r",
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
def _ld_global_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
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


class NRV2MultiRowTCGemvKernel:
    """Single-launch SM120a NRV2 (PRQ2) A16 Tensor-Core GEMV for M <= 32."""

    def __init__(
        self,
        n: int,
        k: int,
        max_m_tiles: int,
        tile_n: int = 16,
        split_k: int = 1,
        warps_k: int = 8,
        x_aligned32: bool = True,
        source_contiguous: bool = True,
        group_size: int = 128,
        has_global_scale: bool = False,
        use_dsmem: bool = False,
    ):
        self.n = int(n)
        self.k = int(k)
        self.max_m_tiles = int(max_m_tiles)
        self.tile_n = int(tile_n)
        self.split_k = int(split_k)
        self.x_aligned32 = bool(x_aligned32)
        self.source_contiguous = bool(source_contiguous)
        self.group_size = int(group_size)
        self.has_global_scale = bool(has_global_scale)
        self.use_dsmem = bool(use_dsmem)
        if self.group_size not in (16, 32, 64, 128):
            raise ValueError(
                f"NRV2 TC-GEMV group_size={self.group_size} must be 16, 32, 64, or 128"
            )
        self.scales_per_block = 256 // self.group_size
        if self.k <= 0 or self.k % 256 != 0:
            raise ValueError(f"NRV2 TC-GEMV requires K={self.k} divisible by 256")
        if self.n <= 0 or self.n % 8 != 0:
            raise ValueError(f"NRV2 TC-GEMV requires N={self.n} divisible by 8")
        if self.tile_n not in (16, 32, 64):
            raise ValueError(f"NRV2 TC-GEMV tile_n={self.tile_n} must be 16, 32, or 64")
        self.kb_total = self.k // 256
        if self.split_k <= 0 or self.split_k > self.kb_total:
            raise ValueError(
                f"NRV2 TC-GEMV split_k={self.split_k} must be in 1..{self.kb_total}"
            )
        self.b_tile = 128 if self.n % 128 == 0 else 8
        self.fused_ab = self.b_tile == 128 and self.group_size in (16, 32)
        self.warps_n = self.tile_n // 16
        self.warps_k = effective_nrv2_tc_gemv_warps(self.k, self.split_k, warps_k)
        self.warps = self.warps_n * self.warps_k
        if self.warps > 16:
            raise ValueError("NRV2 TC-GEMV supports at most 16 warps per CTA")
        if self.use_dsmem and self.split_k not in SM120_DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"NRV2 TC-GEMV DSMEM cluster split-K requires split_k in {SM120_DSMEM_CLUSTER_SIZES}, got {self.split_k}"
            )
        max_chunks_per_split = (self.kb_total + self.split_k - 1) // self.split_k
        self.max_chunks_per_warp = (
            max_chunks_per_split + self.warps_k - 1
        ) // self.warps_k
        self.pipeline_k256 = self.max_chunks_per_warp >= 4 and (
            self.group_size in (16, 32) or self.max_m_tiles >= 2
        )
        self.tile_elems = self.max_m_tiles * 128
        # Odd stride avoids 32-bank shared-memory conflicts during parallel warp reduction.
        self.warp_stride = self.tile_elems + 1
        self.dynamic_smem_bytes = nrv2_tc_gemv_dynamic_smem_bytes(
            self.max_m_tiles * 8,
            self.tile_n,
            self.k,
            self.split_k,
            self.warps_k,
            use_dsmem=self.use_dsmem,
        )

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        if self.use_dsmem:
            SharedStorage.__annotations__ = {
                "partials": cute.struct.Align[
                    cute.struct.MemRange[
                        Float32, self.warps_n * self.warps_k * self.warp_stride
                    ],
                    16,
                ],
                "dsmem_partials": cute.struct.Align[
                    cute.struct.MemRange[Float32, self.warps_n * self.tile_elems],
                    16,
                ],
            }
        else:
            SharedStorage.__annotations__ = {
                "partials": cute.struct.Align[
                    cute.struct.MemRange[
                        Float32, self.warps_n * self.warps_k * self.warp_stride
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
        v_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        global_scale: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        stream: cuda.CUstream,
    ):
        n_tiles = (self.n + self.tile_n - 1) // self.tile_n
        launch_call = self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            v_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            global_scale,
            rows,
            x_stride_elems,
        )
        if cutlass.const_expr(self.use_dsmem):
            launch_call.launch(
                grid=(n_tiles, self.split_k, 1),
                block=(self.warps * _LANES, 1, 1),
                cluster=(1, self.split_k, 1),
                stream=stream,
            )
        else:
            grid = (self.split_k, n_tiles, 1) if self.split_k > 1 else (n_tiles, 1, 1)
            launch_call.launch(
                grid=grid,
                block=(self.warps * _LANES, 1, 1),
                stream=stream,
            )

    @cute.jit
    def _issue_k256_chunk(
        self,
        va_0: Int64,
        vb_0: Int64,
        sa_0: Int64,
        sb_0: Int64,
        kb_v_stride: Int64,
        kb_s_stride: Int64,
        policy: Uint64,
        kb: Int32,
    ):
        kb = cutlass.min(kb, Int32(self.kb_total - 1))
        va_addr = va_0 + Int64(kb) * kb_v_stride
        sa_addr = sa_0 + Int64(kb) * kb_s_stride
        if cutlass.const_expr(self.group_size == 16):
            if cutlass.const_expr(self.fused_ab):
                return _ld_nrv2_pair_g16_fused(va_addr, sa_addr, policy)
            return _ld_nrv2_pair_g16_burst(
                va_addr,
                vb_0 + Int64(kb) * kb_v_stride,
                sa_addr,
                sb_0 + Int64(kb) * kb_s_stride,
                policy,
            )
        elif cutlass.const_expr(self.group_size == 32):
            if cutlass.const_expr(self.fused_ab):
                return _ld_nrv2_pair_g32_fused(va_addr, sa_addr, policy)
            return _ld_nrv2_pair_g32_burst(
                va_addr,
                vb_0 + Int64(kb) * kb_v_stride,
                sa_addr,
                sb_0 + Int64(kb) * kb_s_stride,
                policy,
            )
        pa0, pa1, pa2, pa3 = ld_global_nc_noalloc_evict_first_v4_u32(va_addr, policy)
        pb0, pb1, pb2, pb3 = ld_global_nc_noalloc_evict_first_v4_u32(
            vb_0 + Int64(kb) * kb_v_stride, policy
        )
        sa_raw = _ld_global_nc_u8(sa_addr)
        sb_raw = _ld_global_nc_u8(sb_0 + Int64(kb) * kb_s_stride)
        return (pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3, sa_raw, sb_raw)

    @cute.jit
    def _compute_k256_chunk(
        self,
        acc: cute.Tensor,
        kb: Int32,
        pa0: Uint32,
        pa1: Uint32,
        pa2: Uint32,
        pa3: Uint32,
        pb0: Uint32,
        pb1: Uint32,
        pb2: Uint32,
        pb3: Uint32,
        sa_raw: Uint32,
        sb_raw: Uint32,
        x_row_ptrs,
    ):
        if cutlass.const_expr(self.group_size in (128, 64)):
            sa_lo0 = _e4m3_to_bf16x2_sm120(sa_raw)
            sb_lo0 = _e4m3_to_bf16x2_sm120(sb_raw)
            sa_lo1, sb_lo1 = sa_lo0, sb_lo0
            sa_hi0, sa_hi1 = sa_lo0, sa_lo0
            sb_hi0, sb_hi1 = sb_lo0, sb_lo0
        elif cutlass.const_expr(self.group_size == 32):
            sa_lo0, sa_hi0 = _e4m3x2_to_bf16x2x2_sm120(sa_raw)
            sb_lo0, sb_hi0 = _e4m3x2_to_bf16x2x2_sm120(sb_raw)
            sa_lo1, sb_lo1 = sa_lo0, sb_lo0
            sa_hi1, sb_hi1 = sa_hi0, sb_hi0
        else:
            sa_lo0, sa_lo1 = _e4m3x2_to_bf16x2x2_sm120(sa_raw)
            sb_lo0, sb_lo1 = _e4m3x2_to_bf16x2x2_sm120(sb_raw)
            sa_hi0, sa_hi1 = sa_lo0, sa_lo1
            sb_hi0, sb_hi1 = sb_lo0, sb_lo1

        kb_x_off = Int64(kb) * Int64(512)
        for p_idx in cutlass.range_constexpr(4):
            x_off = kb_x_off + Int64(p_idx * 32)
            ux = []
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                px = x_row_ptrs[mt] + x_off
                if cutlass.const_expr(self.x_aligned32):
                    ux.append(_ld_global_nc_v8_b32(px))
                else:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                    x4, x5, x6, x7 = ld_global_nc_v4_u32(px + Int64(16))
                    ux.append((x0, x1, x2, x3, x4, x5, x6, x7))

            if cutlass.const_expr(p_idx == 2 and self.group_size == 16):
                sa_hi0, sa_hi1 = _e4m3x4_hi_to_bf16x2x2_sm120(sa_raw)
                sb_hi0, sb_hi1 = _e4m3x4_hi_to_bf16x2x2_sm120(sb_raw)

            if cutlass.const_expr(p_idx == 0):
                wa = _nrv2_seed_pair_to_bf16x2x8_sm120(pa0, sa_lo0)
                wb = _nrv2_seed_pair_to_bf16x2x8_sm120(pb0, sb_lo0)
            elif cutlass.const_expr(p_idx == 1):
                wa = _nrv2_seed_pair_to_bf16x2x8_sm120(pa1, sa_lo1)
                wb = _nrv2_seed_pair_to_bf16x2x8_sm120(pb1, sb_lo1)
            elif cutlass.const_expr(p_idx == 2):
                wa = _nrv2_seed_pair_to_bf16x2x8_sm120(pa2, sa_hi0)
                wb = _nrv2_seed_pair_to_bf16x2x8_sm120(pb2, sb_hi0)
            else:
                wa = _nrv2_seed_pair_to_bf16x2x8_sm120(pa3, sa_hi1)
                wb = _nrv2_seed_pair_to_bf16x2x8_sm120(pb3, sb_hi1)

            for mt in cutlass.range_constexpr(self.max_m_tiles):
                xs = ux[mt]
                a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                for s in cutlass.range_constexpr(4):
                    a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                        a0,
                        a1,
                        a2,
                        a3,
                        wa[2 * s],
                        wb[2 * s],
                        wa[2 * s + 1],
                        wb[2 * s + 1],
                        xs[2 * s],
                        xs[2 * s + 1],
                    )
                acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        v_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        global_scale: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_dsmem):
            n_tile = Int32(bx)
            k_split = Int32(by)
        elif cutlass.const_expr(self.split_k > 1):
            k_split = Int32(bx)
            n_tile = Int32(by)
        else:
            n_tile = Int32(bx)
            k_split = Int32(0)

        warp = Int32(tid) // _LANES
        lane = Int32(tid) % _LANES
        wn = warp // self.warps_k
        wk = warp % self.warps_k
        group = lane // 4
        quad = lane % 4
        half = quad >> Int32(1)

        first_n = n_tile * self.tile_n + wn * 16
        ra = cutlass.min(first_n + group, Int32(self.n - 1))
        rb = cutlass.min(first_n + group + 8, Int32(self.n - 1))

        v_base = Int64(v_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(x, Int64(0))
        x_stride_bytes = (
            Int64(self.k * 2)
            if cutlass.const_expr(self.source_contiguous)
            else x_stride_elems * Int64(2)
        )
        policy = _createpolicy_evict_first()

        va_0 = (
            v_base
            + (
                (Int64(ra // self.b_tile) * Int64(self.kb_total)) * Int64(self.b_tile)
                + Int64(ra % self.b_tile)
            )
            * Int64(64)
            + Int64(quad * 16)
        )
        vb_0 = (
            va_0
            if cutlass.const_expr(self.fused_ab)
            else (
                v_base
                + (
                    (Int64(rb // self.b_tile) * Int64(self.kb_total))
                    * Int64(self.b_tile)
                    + Int64(rb % self.b_tile)
                )
                * Int64(64)
                + Int64(quad * 16)
            )
        )
        kb_v_stride = Int64(self.b_tile * 64)
        if cutlass.const_expr(self.group_size == 128):
            quad_s_off = Int64(half)
        elif cutlass.const_expr(self.group_size == 64):
            quad_s_off = Int64(quad)
        elif cutlass.const_expr(self.group_size == 32):
            quad_s_off = Int64(quad * 2)
        else:
            quad_s_off = Int64(quad * 4)
        sa_0 = s_base + Int64(ra) * Int64(self.scales_per_block) + quad_s_off
        sb_0 = (
            sa_0
            if cutlass.const_expr(self.fused_ab)
            else s_base + Int64(rb) * Int64(self.scales_per_block) + quad_s_off
        )
        kb_s_stride = Int64(self.n * self.scales_per_block)

        quad_x_off = Int64(quad * 128)
        x_row_ptrs = []
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            tok = cutlass.min(Int32(mt * 8) + group, rows - Int32(1))
            x_row_ptrs.append(x_base + Int64(tok) * x_stride_bytes + quad_x_off)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        if cutlass.const_expr(
            self.kb_total % self.split_k == 0
            and (self.kb_total // self.split_k) == self.warps_k
        ):
            kb_only = k_split * Int32(self.warps_k) + wk
            cur = self._issue_k256_chunk(
                va_0, vb_0, sa_0, sb_0, kb_v_stride, kb_s_stride, policy, kb_only
            )
            self._compute_k256_chunk(acc, kb_only, *cur, x_row_ptrs)
        elif cutlass.const_expr(
            self.split_k == 1
            and self.group_size in (16, 32)
            and (self.kb_total // self.warps_k) <= 6
        ):
            full_steps = self.kb_total // self.warps_k
            rem_k = self.kb_total % self.warps_k
            for step in cutlass.range_constexpr(full_steps):
                kb_s = wk + Int32(step * self.warps_k)
                cur = self._issue_k256_chunk(
                    va_0, vb_0, sa_0, sb_0, kb_v_stride, kb_s_stride, policy, kb_s
                )
                self._compute_k256_chunk(acc, kb_s, *cur, x_row_ptrs)
            if cutlass.const_expr(rem_k > 0):
                if wk < Int32(rem_k):
                    kb_tail = wk + Int32(full_steps * self.warps_k)
                    tail = self._issue_k256_chunk(
                        va_0,
                        vb_0,
                        sa_0,
                        sb_0,
                        kb_v_stride,
                        kb_s_stride,
                        policy,
                        kb_tail,
                    )
                    self._compute_k256_chunk(acc, kb_tail, *tail, x_row_ptrs)
        else:
            if cutlass.const_expr(self.split_k == 1):
                start_kb = Int32(0)
                end_kb = Int32(self.kb_total)
            else:
                base_c = Int32(self.kb_total // self.split_k)
                rem_c = Int32(self.kb_total % self.split_k)
                start_kb = k_split * base_c + cutlass.min(k_split, rem_c)
                end_kb = start_kb + base_c + (Int32(1) if k_split < rem_c else Int32(0))
            kb = start_kb + wk
            if cutlass.const_expr(self.pipeline_k256):
                if kb < end_kb:
                    cur_buf = cute.make_rmem_tensor((10,), Uint32)
                    c0 = self._issue_k256_chunk(
                        va_0, vb_0, sa_0, sb_0, kb_v_stride, kb_s_stride, policy, kb
                    )
                    for ci in cutlass.range_constexpr(10):
                        cur_buf[ci] = c0[ci]
                    next_kb = kb + Int32(self.warps_k)
                    while next_kb < end_kb:
                        nxt = self._issue_k256_chunk(
                            va_0,
                            vb_0,
                            sa_0,
                            sb_0,
                            kb_v_stride,
                            kb_s_stride,
                            policy,
                            next_kb,
                        )
                        self._compute_k256_chunk(
                            acc,
                            kb,
                            cur_buf[0],
                            cur_buf[1],
                            cur_buf[2],
                            cur_buf[3],
                            cur_buf[4],
                            cur_buf[5],
                            cur_buf[6],
                            cur_buf[7],
                            cur_buf[8],
                            cur_buf[9],
                            x_row_ptrs,
                        )
                        for ci in cutlass.range_constexpr(10):
                            cur_buf[ci] = nxt[ci]
                        kb = next_kb
                        next_kb = kb + Int32(self.warps_k)
                    self._compute_k256_chunk(
                        acc,
                        kb,
                        cur_buf[0],
                        cur_buf[1],
                        cur_buf[2],
                        cur_buf[3],
                        cur_buf[4],
                        cur_buf[5],
                        cur_buf[6],
                        cur_buf[7],
                        cur_buf[8],
                        cur_buf[9],
                        x_row_ptrs,
                    )
            else:
                while kb < end_kb:
                    cur = self._issue_k256_chunk(
                        va_0, vb_0, sa_0, sb_0, kb_v_stride, kb_s_stride, policy, kb
                    )
                    self._compute_k256_chunk(acc, kb, *cur, x_row_ptrs)
                    kb += Int32(self.warps_k)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps_n * self.warps_k * self.warp_stride,))
        )

        w_smem_base = (wn * Int32(self.warps_k) + wk) * Int32(self.warp_stride)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                local_row = Int32(mt * 8) + quad * Int32(2) + Int32(e % 2)
                local_col = group + Int32(8 if e >= 2 else 0)
                partials[w_smem_base + local_row * Int32(16) + local_col] = acc[mt, e]
        cute.arch.sync_threads()

        wn_smem_base = wn * Int32(self.warps_k * self.warp_stride)
        if cutlass.const_expr(self.split_k == 1):
            gs = (
                ld_global_f32(Int64(global_scale.toint()))
                if cutlass.const_expr(self.has_global_scale)
                else Float32(1.0)
            )
            elem = wk * Int32(_LANES) + lane
            while elem < Int32(self.tile_elems):
                total = Float32(0.0)
                for wi in cutlass.range_constexpr(self.warps_k):
                    total = (
                        total
                        + partials[wn_smem_base + Int32(wi * self.warp_stride) + elem]
                    )
                if cutlass.const_expr(self.has_global_scale):
                    total = total * gs
                local_row = elem // Int32(16)
                local_col = elem % Int32(16)
                feature = first_n + local_col
                if feature < Int32(self.n) and local_row < rows:
                    out[Int64(local_row) * Int64(self.n) + Int64(feature)] = total.to(
                        BFloat16
                    )
                elem = elem + Int32(self.warps_k * _LANES)
        elif cutlass.const_expr(self.use_dsmem):
            dsmem_partials = storage.dsmem_partials.get_tensor(
                cute.make_layout((self.warps_n * self.tile_elems,))
            )
            elem4 = (wk * Int32(_LANES) + lane) * Int32(4)
            while elem4 < Int32(self.tile_elems):
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                for wi in cutlass.range_constexpr(self.warps_k):
                    bi = wn_smem_base + Int32(wi * self.warp_stride) + elem4
                    t0 = t0 + partials[bi]
                    t1 = t1 + partials[bi + Int32(1)]
                    t2 = t2 + partials[bi + Int32(2)]
                    t3 = t3 + partials[bi + Int32(3)]
                dst = wn * Int32(self.tile_elems) + elem4
                dsmem_partials[dst] = t0
                dsmem_partials[dst + Int32(1)] = t1
                dsmem_partials[dst + Int32(2)] = t2
                dsmem_partials[dst + Int32(3)] = t3
                elem4 = elem4 + Int32(self.warps_k * _LANES * 4)
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if Int32(k_split) == Int32(0):
                gs = (
                    ld_global_f32(Int64(global_scale.toint()))
                    if cutlass.const_expr(self.has_global_scale)
                    else Float32(1.0)
                )
                dsm_base = shared_ptr_to_u32(storage.dsmem_partials.data_ptr())
                elem4 = (wk * Int32(_LANES) + lane) * Int32(4)
                while elem4 < Int32(self.tile_elems):
                    lane_off = wn * Int32(self.tile_elems) + elem4
                    dsm_off = dsm_base + lane_off * Int32(4)
                    s0, s1, s2, s3 = ld_dsm_v4_f32(dsm_off, Int32(0))
                    for sp in cutlass.range_constexpr(1, self.split_k):
                        v0, v1, v2, v3 = ld_dsm_v4_f32(dsm_off, Int32(sp))
                        s0 = s0 + v0
                        s1 = s1 + v1
                        s2 = s2 + v2
                        s3 = s3 + v3
                    if cutlass.const_expr(self.has_global_scale):
                        s0 = s0 * gs
                        s1 = s1 * gs
                        s2 = s2 * gs
                        s3 = s3 * gs
                    local_row = elem4 // Int32(16)
                    local_col = elem4 % Int32(16)
                    feature = first_n + local_col
                    if feature < Int32(self.n) and local_row < rows:
                        row_base = Int64(local_row) * Int64(self.n) + Int64(feature)
                        out[row_base] = s0.to(BFloat16)
                        out[row_base + Int64(1)] = s1.to(BFloat16)
                        out[row_base + Int64(2)] = s2.to(BFloat16)
                        out[row_base + Int64(3)] = s3.to(BFloat16)
                    elem4 = elem4 + Int32(self.warps_k * _LANES * 4)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        else:
            tile_elems_cta = self.warps_n * self.tile_elems
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * Int64(self.split_k) + Int64(k_split)) * Int64(
                tile_elems_cta
            )
            elem4 = (wk * Int32(_LANES) + lane) * Int32(4)
            while elem4 < Int32(self.tile_elems):
                t0 = Float32(0.0)
                t1 = Float32(0.0)
                t2 = Float32(0.0)
                t3 = Float32(0.0)
                for wi in cutlass.range_constexpr(self.warps_k):
                    bi = wn_smem_base + Int32(wi * self.warp_stride) + elem4
                    t0 = t0 + partials[bi]
                    t1 = t1 + partials[bi + Int32(1)]
                    t2 = t2 + partials[bi + Int32(2)]
                    t3 = t3 + partials[bi + Int32(3)]
                lane_off = wn * Int32(self.tile_elems) + elem4
                _st_global_wb_v4_f32(
                    scratch_base + (sbase + Int64(lane_off)) * Int64(4),
                    t0,
                    t1,
                    t2,
                    t3,
                )
                elem4 = elem4 + Int32(self.warps_k * _LANES * 4)
            cute.arch.sync_threads()
            last_flag = storage.last.get_tensor(cute.make_layout((1,)))
            flag_addr = Int64(flags.toint()) + Int64(n_tile) * Int64(4)
            if Int32(tid) == Int32(0):
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                gs = (
                    ld_global_f32(Int64(global_scale.toint()))
                    if cutlass.const_expr(self.has_global_scale)
                    else Float32(1.0)
                )
                tbase = Int64(n_tile) * Int64(self.split_k) * Int64(tile_elems_cta)
                elem = wk * Int32(_LANES) + lane
                while elem < Int32(self.tile_elems):
                    total = Float32(0.0)
                    lane_off = wn * Int32(self.tile_elems) + elem
                    for sp in cutlass.range_constexpr(self.split_k):
                        idx = (
                            tbase + Int64(sp) * Int64(tile_elems_cta) + Int64(lane_off)
                        )
                        total = total + _ld_global_cg_f32(scratch_base + idx * Int64(4))
                    if cutlass.const_expr(self.has_global_scale):
                        total = total * gs
                    local_row = elem // Int32(16)
                    local_col = elem % Int32(16)
                    feature = first_n + local_col
                    if feature < Int32(self.n) and local_row < rows:
                        out[Int64(local_row) * Int64(self.n) + Int64(feature)] = (
                            total.to(BFloat16)
                        )
                    elem = elem + Int32(self.warps_k * _LANES)
                cute.arch.sync_threads()
                if Int32(tid) == Int32(0):
                    _st_global_release_u32(flag_addr, Uint32(0))


@program_cache
def _compile_nrv2_tc_gemv_cached(
    ordinal: int,
    n: int,
    k: int,
    max_rows: int,
    tile_n: int,
    split_k: int,
    warps_k: int,
    source_contiguous: bool = True,
    group_size: int = 128,
    has_global_scale: bool = False,
    use_dsmem: bool = False,
):
    max_m_tiles = (int(max_rows) + 7) // 8
    eff_warps_k = effective_nrv2_tc_gemv_warps(k, split_k, warps_k)
    src_contig = bool(source_contiguous)
    group_size = int(group_size)
    has_gs = bool(has_global_scale)
    use_dsmem = bool(use_dsmem)
    kernel_a32 = NRV2MultiRowTCGemvKernel(
        n,
        k,
        max_m_tiles,
        tile_n=tile_n,
        split_k=split_k,
        warps_k=eff_warps_k,
        x_aligned32=True,
        source_contiguous=src_contig,
        group_size=group_size,
        has_global_scale=has_gs,
        use_dsmem=use_dsmem,
    )
    kernel_a16 = NRV2MultiRowTCGemvKernel(
        n,
        k,
        max_m_tiles,
        tile_n=tile_n,
        split_k=split_k,
        warps_k=eff_warps_k,
        x_aligned32=False,
        source_contiguous=src_contig,
        group_size=group_size,
        has_global_scale=has_gs,
        use_dsmem=use_dsmem,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw_a32 = b12x_compile(
            kernel_a32,
            *fake,
            Int32(1),
            Int64(k),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.nrv2_tc_gemv",
                7,
                (
                    int(n),
                    int(k),
                    max_m_tiles,
                    int(tile_n),
                    int(split_k),
                    eff_warps_k,
                    True,
                    src_contig,
                    group_size,
                    has_gs,
                    use_dsmem,
                ),
            ),
        )
        raw_a16 = b12x_compile(
            kernel_a16,
            *fake,
            Int32(1),
            Int64(k),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.nrv2_tc_gemv",
                7,
                (
                    int(n),
                    int(k),
                    max_m_tiles,
                    int(tile_n),
                    int(split_k),
                    eff_warps_k,
                    False,
                    src_contig,
                    group_size,
                    has_gs,
                    use_dsmem,
                ),
            ),
        )

    partials_bytes = nrv2_tc_gemv_partials_bytes(max_m_tiles * 8, n, tile_n, split_k)
    flags_bytes = nrv2_tc_gemv_flags_bytes(n, tile_n, split_k)
    required_workspace = nrv2_tc_gemv_workspace_bytes(
        max_m_tiles * 8, n, tile_n, split_k
    )

    def run(
        source, values, scale_bytes, output, scratch, flags, stream, global_scale=None
    ):
        if source.shape[0] == 0:
            return
        cu_stream = cuda_stream_from_int_or_current(stream)
        if has_gs and global_scale is None:
            raise ValueError("NRV2 TC-GEMV requires a global_scale tensor")
        if use_dsmem:
            require_min_compute_sms(
                split_k,
                device=ordinal,
                stream=cu_stream,
                owner="NRV2 TC-GEMV DSMEM cluster",
            )
        elif split_k > 1:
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
        sc_ptr = (
            make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            if (scratch is not None and not use_dsmem)
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        fl_ptr = (
            make_ptr(Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
            if (flags is not None and not use_dsmem)
            else make_ptr(
                Uint32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        gs_ptr = (
            make_ptr(
                Float32,
                global_scale.data_ptr(),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            if global_scale is not None
            else make_ptr(
                Float32, source.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        )
        x_stride = int(source.stride(0))
        target = (
            raw_a32 if (source.data_ptr() % 32 == 0 and x_stride % 16 == 0) else raw_a16
        )
        run_compiled(
            target,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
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
                gs_ptr,
                Int32(source.shape[0]),
                Int64(x_stride),
                cu_stream,
            ),
        )

    run.use_dsmem = use_dsmem
    run.dynamic_smem_bytes = kernel_a32.dynamic_smem_bytes
    return attach_programs(run, raw_a32, raw_a16)


def prq_dsmem_single_wave_eligible(
    *,
    compute_capability: tuple[int, int] | None,
    active_sm_count: int,
    n: int,
    k: int,
    max_rows: int,
    tile_n: int,
    split_k: int,
    warps_k: int,
    base_regs: int,
    smem_bytes: int,
    allowed_split_k: tuple[int, ...] = (2, 4),
    env_var: str | None = "B12X_TC_GEMV_DSMEM_SPLIT",
    env_override: bool | None = None,
    global_env_override: bool | None = None,
    smem_per_sm: int = 102400,
    regs_per_sm: int = 65536,
) -> bool:
    """Device-free single-wave SM12x DSMEM eligibility predicate for PRQ2/PRQ3 TC-GEMV.

    Compact PRQ CTAs sustain 4-10 CTAs/SM unclustered, whereas clustered launches
    cap at ``SM120_DSMEM_MAX_CLUSTER_CTAS_PER_SM`` (2 CTAs/SM). Bounding DSMEM
    candidates to a single hardware cluster wave on both SM120 and SM121 avoids
    turning a 1-wave unclustered launch into a 2-wave clustered launch.
    """
    split_k = int(split_k)
    if split_k not in allowed_split_k:
        return False
    tile_n = int(tile_n)
    warps_n = max(1, tile_n // 16)
    n_blocks = (int(n) + tile_n - 1) // tile_n
    eff_warps_k = effective_nrv2_tc_gemv_warps(k, split_k, warps_k)
    total_warps = warps_n * eff_warps_k
    max_m_tiles = (int(max_rows) + 7) // 8
    est_regs = int(base_regs) + 16 * max_m_tiles
    if not sm120_dsmem_auto_policy(
        compute_capability=compute_capability,
        active_sm_count=active_sm_count,
        physical_sm_count=active_sm_count,
        n_blocks=n_blocks,
        split_k=split_k,
        warps=total_warps,
        max_rows=max_rows,
        n_tiles=warps_n,
        estimated_regs_per_thread=est_regs,
        max_rows_for_split4=None,
        env_var=env_var,
        env_override=env_override,
        global_env_override=global_env_override,
        smem_per_sm=smem_per_sm,
        regs_per_sm=regs_per_sm,
    ):
        return False
    ctas_per_sm = estimate_dsmem_ctas_per_sm(
        None,
        threads_per_block=total_warps * _LANES,
        smem_bytes=smem_bytes,
        estimated_regs_per_thread=est_regs,
        smem_per_sm=smem_per_sm,
        regs_per_sm=regs_per_sm,
    )
    if ctas_per_sm < 1:
        return False
    max_clusters_per_wave = (int(active_sm_count) // split_k) * min(
        ctas_per_sm, SM120_DSMEM_MAX_CLUSTER_CTAS_PER_SM
    )
    return n_blocks <= max_clusters_per_wave


def nrv2_tc_gemv_dsmem_single_wave_eligible(
    *,
    compute_capability: tuple[int, int] | None,
    active_sm_count: int,
    n: int,
    k: int,
    max_rows: int,
    tile_n: int,
    split_k: int,
    warps_k: int,
    env_var: str | None = "B12X_TC_GEMV_DSMEM_SPLIT",
    env_override: bool | None = None,
    global_env_override: bool | None = None,
    smem_per_sm: int = 102400,
    regs_per_sm: int = 65536,
) -> bool:
    """Device-free single-wave SM12x DSMEM eligibility predicate for NRV2 TC-GEMV."""
    smem_bytes = nrv2_tc_gemv_dynamic_smem_bytes(
        max_rows, tile_n, k, split_k, warps_k, use_dsmem=True
    )
    return prq_dsmem_single_wave_eligible(
        compute_capability=compute_capability,
        active_sm_count=active_sm_count,
        n=n,
        k=k,
        max_rows=max_rows,
        tile_n=tile_n,
        split_k=split_k,
        warps_k=warps_k,
        base_regs=48,
        smem_bytes=smem_bytes,
        allowed_split_k=(2, 4),
        env_var=env_var,
        env_override=env_override,
        global_env_override=global_env_override,
        smem_per_sm=smem_per_sm,
        regs_per_sm=regs_per_sm,
    )


def compile_nrv2_tc_gemv(
    ordinal: int,
    n: int,
    k: int,
    max_rows: int,
    tile_n: int,
    split_k: int,
    warps_k: int,
    source_contiguous: bool = True,
    group_size: int = 128,
    has_global_scale: bool = False,
    *,
    use_dsmem: bool | None = False,
):
    """Compile NRV2 TC-GEMV; defaults to GMEM split-K unless ``use_dsmem=True`` is requested."""
    resolved_dsmem = bool(use_dsmem)
    if resolved_dsmem and not sm120_dsmem_cluster_feasible(ordinal, num_splits=split_k):
        raise ValueError(
            f"DSMEM cluster split-K (split_k={split_k}) is not supported on device {ordinal} / active stream context"
        )
    launcher = _compile_nrv2_tc_gemv_cached(
        ordinal,
        n,
        k,
        max_rows,
        tile_n,
        split_k,
        warps_k,
        source_contiguous,
        group_size,
        has_global_scale,
        resolved_dsmem,
    )
    if resolved_dsmem:
        eff_warps_k = effective_nrv2_tc_gemv_warps(k, split_k, warps_k)
        warps_n = max(1, int(tile_n) // 16)
        n_blocks = (int(n) + int(tile_n) - 1) // int(tile_n)
        dynamic_smem = getattr(
            launcher,
            "dynamic_smem_bytes",
            nrv2_tc_gemv_dynamic_smem_bytes(
                max_rows, tile_n, k, split_k, warps_k, use_dsmem=True
            ),
        )
        if not validate_launcher_dsmem_cluster(
            launcher,
            grid_x=n_blocks,
            cluster_size=split_k,
            threads_per_block=warps_n * eff_warps_k * _LANES,
            dynamic_smem_bytes=dynamic_smem,
            require_single_wave=False,
            ordinal=ordinal,
        ):
            from b12x.preparation.types import CandidateResourceIneligibleError

            raise CandidateResourceIneligibleError(
                f"Compiled NRV2MultiRowTCGemvKernel cannot launch cluster_size={split_k} on device {ordinal}"
            )
    return launcher


compile_nrv2_tc_gemv.cache_clear = _compile_nrv2_tc_gemv_cached.cache_clear
compile_nrv2_tc_gemv.cache_info = _compile_nrv2_tc_gemv_cached.cache_info
