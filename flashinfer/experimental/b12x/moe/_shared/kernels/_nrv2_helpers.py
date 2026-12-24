"""Shared NRV2 compact seed-ring and W2-s scale helpers for materialized NVFP4 phases."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import (
    Int32,
    Int64,
    T,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    dsl_user_op,
)

from b12x._lib.intrinsics.atomics import ld_shared_u32, st_shared_u32
from b12x._lib.intrinsics.memory import (
    cp_async_u32_shared_global_l2hint,
    get_ptr_as_int64,
    ld_shared_u8,
    ld_shared_u16_zx,
)
from b12x._lib.intrinsics.quantization import (
    nrv2_fp4_word,
    nrv2_rescale_e4m3_mag,
)


@dsl_user_op
def select_weight_l2_policy(stream_evict_first: Int32, *, loc=None, ip=None) -> Uint64:
    """Return L2::evict_first policy when stream_evict_first != 0, else L2::evict_normal."""
    return Uint64(
        llvm.inline_asm(
            T.i64(),
            [Int32(stream_evict_first).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .b64 ef; .reg .b64 en; "
            "setp.ne.b32 p, $1, 0; "
            "createpolicy.fractional.L2::evict_first.b64 ef, 1.0; "
            "createpolicy.fractional.L2::evict_normal.b64 en, 1.0; "
            "selp.b64 $0, ef, en, p; }",
            "=l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_l2_hint_u8(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Uint8:
    """8-bit read-only global load with L2 cache-policy hint (preserving L1)."""
    val = llvm.inline_asm(
        T.i32(),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "ld.global.nc.L2::cache_hint.u8 $0, [$1], $2;",
        "=r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint8(Uint32(val))


@dsl_user_op
def ld_global_nc_l2_hint_u16(
    addr: Int64, cache_policy: Uint64, *, loc=None, ip=None
) -> Uint16:
    """16-bit read-only global load with L2 cache-policy hint (preserving L1)."""
    return Uint16(
        llvm.inline_asm(
            T.i16(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Uint64(cache_policy).ir_value(loc=loc, ip=ip),
            ],
            "ld.global.nc.L2::cache_hint.u16 $0, [$1], $2;",
            "=h,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async4_shared_global_pred_l2hint(
    smem_addr: Int32,
    gmem_addr: Int64,
    pred: Int32,
    cache_policy: Uint64,
    *,
    loc=None,
    ip=None,
):
    """Predicated 16-byte cp.async.cg.shared.global.L2::cache_hint copy.

    Masks smem_addr to 20 bits to avoid ptxas 13.x uniform-register desc[UR1]
    mis-encoding on sm_120a (matching cp_async4_shared_global_l2hint).
    """
    llvm.inline_asm(
        None,
        [
            Int32(pred).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint64(cache_policy).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; .reg .u32 sm; setp.ne.b32 p, $0, 0; "
        "and.b32 sm, $1, 0x000fffff; "
        "@p cp.async.cg.shared.global.L2::cache_hint [sm], [$2], 16, $3; }",
        "r,r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


NRV2_SCALE_SLOT_BYTES = 128 * 8  # two aligned 4-byte scale words per weight row
W2S_TABLE_BYTES = 128 * 4  # one u32 per 7-bit E4M3 magnitude byte


def _nrv2_pipeline(gated: bool, tile_m: int):
    """Return (chunks, slots, a_stages) fitting two CTAs per SM in 100 KiB SMEM."""
    if gated:
        return 4, 2, 4
    return 4, 3, 3 if tile_m == 128 else 4


def nrv2_slot_bytes(chunks: int) -> int:
    """One compact seed slot: 128 weight rows x chunks x 16 bytes + scale words."""
    return 128 * 16 * chunks + NRV2_SCALE_SLOT_BYTES


@cute.jit
def nrv2_slot_offset(row: Int32, chunk: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Byte offset of a 16-byte seed chunk, XOR-swizzled to avoid bank conflicts."""
    swizzle = (row // Int32(8 // chunks)) & Int32(chunks - 1)
    return row * Int32(16 * chunks) + ((chunk ^ swizzle) << Int32(4))


@cute.jit
def nrv2_row_shift(
    row: Int32, k128_tiles: Int32, chunks: cutlass.Constexpr[int]
) -> Int32:
    """16-byte units by which a weight row starts after an aligned window boundary."""
    return (row * k128_tiles * Int32(2)) & Int32(chunks - 1)


@cute.jit
def nrv2_window_count(k128_tiles: Int32, chunks: cutlass.Constexpr[int]) -> Int32:
    """Number of aligned row windows covering K for every row shift."""
    units = k128_tiles * Int32(2)
    lowbit = cutlass.min(units & (Int32(0) - units), Int32(chunks))
    max_shift = Int32(chunks) - lowbit
    return (units + max_shift + Int32(chunks - 1)) // Int32(chunks)


@cute.jit
def stage_nrv2_seed_block(
    packed_u32: cute.Tensor,
    signed_scales: cute.Tensor,
    slot_base: Int32,
    row_base: Int64,
    k128_tiles: Int32,
    block: Int32,
    chunks: cutlass.Constexpr[int],
    tid: Int32,
    weight_l2_policy: Uint64,
):
    """Stage one aligned row window of compact NRV2 seeds and scale words via cp.async."""
    units = k128_tiles * Int32(2)
    for i in cutlass.range_constexpr(chunks):
        idx = tid + Int32(i * 128)
        row = idx // Int32(chunks)
        chunk = idx % Int32(chunks)
        unit = block * Int32(chunks) + chunk - nrv2_row_shift(row, k128_tiles, chunks)
        src_word = (row_base + Int64(row)) * Int64(k128_tiles * Int32(8)) + Int64(
            unit * Int32(4)
        )
        _cp_async4_shared_global_pred_l2hint(
            slot_base + nrv2_slot_offset(row, chunk, chunks),
            get_ptr_as_int64(packed_u32, src_word),
            (unit >= Int32(0)).to(Int32) * (unit < units).to(Int32),
            weight_l2_policy,
        )
    scale_words = cute.make_tensor(
        cute.recast_ptr(signed_scales.iterator, dtype=cutlass.Uint32),
        cute.make_layout((1,)),
    )
    start = block * Int32(chunks) - nrv2_row_shift(tid, k128_tiles, chunks)
    first_unit = cutlass.max(start, Int32(0))
    last_unit = cutlass.min(start + Int32(chunks), units) - Int32(1)
    first = first_unit >> Int32(1)
    needed = (last_unit >> Int32(1)) - first + Int32(1)
    byte = (row_base + Int64(tid)) * Int64(k128_tiles) + Int64(first)
    scale_base = slot_base + Int32(128 * 16 * chunks) + tid * Int32(8)
    if last_unit >= first_unit:
        cp_async_u32_shared_global_l2hint(
            scale_base,
            get_ptr_as_int64(scale_words, byte >> Int64(2)),
            weight_l2_policy,
        )
        if (byte & Int64(3)).to(Int32) + needed > Int32(4):
            cp_async_u32_shared_global_l2hint(
                scale_base + Int32(4),
                get_ptr_as_int64(scale_words, (byte >> Int64(2)) + Int64(1)),
                weight_l2_policy,
            )


@cute.jit
def nrv2_b_fragments(
    slots_base: Int32,
    slots: cutlass.Constexpr[int],
    slot_bytes: cutlass.Constexpr[int],
    k128_tiles: Int32,
    k64_slice: Int32,
    chunks: cutlass.Constexpr[int],
    warp_idx: Int32,
    lane: Int32,
    b_lo: cute.Tensor,
    b_hi: cute.Tensor,
    sfb_w: cute.Tensor,
):
    """Decode m16n8k64 B fragments directly into registers from the SMEM seed ring."""
    q = lane >> Int32(2)
    c = lane & Int32(3)
    for g in cutlass.range_constexpr(4):
        b_row = Int32(8) * (warp_idx * Int32(4) + Int32(g)) + q
        unit = k64_slice + nrv2_row_shift(b_row, k128_tiles, chunks)
        window = unit // Int32(chunks)
        chunk = unit % Int32(chunks)
        slot_base = slots_base + (window % Int32(slots)) * Int32(slot_bytes)
        first = cutlass.max(
            window * Int32(chunks) + k64_slice - unit, Int32(0)
        ) >> Int32(1)
        scale_byte = ((b_row * k128_tiles + first) & Int32(3)) + (
            (k64_slice >> Int32(1)) - first
        )
        scale = ld_shared_u8(
            slot_base + Int32(128 * 16 * chunks) + b_row * Int32(8) + scale_byte
        ).to(Uint32)
        seeds = slot_base + nrv2_slot_offset(b_row, chunk, chunks) + c * Int32(2)
        b_lo[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds), scale)
        b_hi[g] = nrv2_fp4_word(ld_shared_u16_zx(seeds + Int32(8)), scale)
        sfb_w[g] = (scale & Uint32(127)) * Uint32(0x01010101)


@cute.jit
def nrv_w2s_build_table(
    table: Int32, tid: Int32, threads: cutlass.Constexpr[int], g_global: cutlass.Float32
):
    """Populate the 128-entry SMEM W2-s lookup table T_G[|g|]; caller syncs before use."""
    for r in cutlass.range_constexpr((128 + threads - 1) // threads):
        idx = tid + Int32(r * threads)
        if idx < Int32(128):
            st_shared_u32(
                table + idx * Int32(4),
                nrv2_rescale_e4m3_mag(Uint32(idx), g_global),
            )


@cute.jit
def nrv_w2s_map_word(
    w: Uint32, table: Int32, uniform: cutlass.Constexpr[bool]
) -> Uint32:
    """Map the four |g| bytes of a block-scale word through the SMEM table T_G."""
    out = ld_shared_u32(table + Int32(w & Uint32(0x7F)) * Int32(4))
    if cutlass.const_expr(uniform):
        out = out * Uint32(0x01010101)
    else:
        for b in cutlass.range_constexpr(1, 4):
            out = out | (
                ld_shared_u32(
                    table + Int32((w >> Uint32(8 * b)) & Uint32(0x7F)) * Int32(4)
                )
                << Uint32(8 * b)
            )
    return out


@cute.jit
def nrv_w2s_sfb(sfb_w: cute.Tensor, table: Int32, uniform: cutlass.Constexpr[bool]):
    """Apply nrv_w2s_map_word to the four SFB words of a decoded B fragment."""
    for g in cutlass.range_constexpr(4):
        sfb_w[g] = nrv_w2s_map_word(sfb_w[g], table, uniform)
