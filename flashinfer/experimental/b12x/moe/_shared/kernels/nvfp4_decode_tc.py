# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 native NVFP4 Tensor-Core direct decode MoE kernels.

Uses SM120 ``mma.sync.aligned.block_scale.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3``
with transposed operands (weights as A[16, 64] and grouped token activations as
B[8, 64]) across a 4-kernel SM120 PDL chain:

1. ``Nvfp4DecodeRouteGroupAndZero``: deterministic SMEM route grouping into
   8/16/32-token expert chunks (``chunk_groups`` 1/2/4, supporting up to 2560
   routed rows) and BF16 output zeroing.
2. ``Nvfp4DecodeQuantA``: per-group FP4 E2M1 + UE4M3 activation quantization.
3. ``Nvfp4DecodeTcFc1``: FC1 with fused SiLU, SwiGLUOAI (alpha/beta/limit),
   or ungated ReLU2 activation and inline 16-element NVFP4 intermediate
   quantization.
4. ``Nvfp4DecodeTcFc2``: zero-split-K FC2 with early weight prefetch before PDL
   wait and BF16x2 atomic scatter-add into the token output buffer.

Both standard contiguous expert tensors and arbitrary-stride slab-pool storage
(via indirect ``active_expert_ids`` / ``gather_src_slots`` tables) share the
same FC1 and FC2 kernels without cooperative grid barriers.
"""

from __future__ import annotations

from contextlib import nullcontext
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import DeferredCuTeKernel, planning
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.atomics import scatter_add_bf16x2
from b12x._lib.intrinsics.math import fabs_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u8,
    ld_global_nc_u16,
    ld_global_nc_u32,
    ld_global_nc_u64,
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v4_u32,
    st_global_u64,
)
from b12x._lib.intrinsics.mma import nvfp4_mma_m16n8k64_f32_e2m1
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled, byte_perm
from b12x._lib.intrinsics.quantization import (
    quantize_block_fp4,
    quantize_block_fp4_fast,
    quantize_lane_fp4,
    quantize_lane_fp4_fast,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.quant.csf_blocks import BlockStorageLayout, csf_group_bounds_nc
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.blockscaled._mxfp8_tc_gemv import _ld_global_nc_evict_v8_u32
from b12x.moe._shared.kernels.activations import (
    SWIGLUOAI_UNINTERLEAVE,
    is_gated_moe_activation,
    moe_activation_w1_rows,
    normalize_swiglu_alpha_for_activation,
    normalize_swiglu_beta_for_activation,
    normalize_swiglu_limit_for_activation,
)

_LANES = 32
NVFP4_DECODE_TC_MAX_ROUTED_ROWS = 2560
NVFP4_DECODE_TC_MAX_EXPERTS = 8192
NVFP4_DECODE_TC_CHUNK_GROUPS = (1, 2, 4)
NVFP4_DECODE_TC_MAX_K = 16384
NVFP4_DECODE_TC_SUPPORTED_ACTIVATIONS = frozenset(
    {"silu", SWIGLUOAI_UNINTERLEAVE, "relu2"}
)


@dsl_user_op
def _shfl_up_i32(val: Int32, delta: int, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.up.b32 $0, $1, {int(delta)}, 0x0, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _match_any_sync_i32(val: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            "match.any.sync.b32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sync_warp(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_xor_u32(val: Uint32, mask: int, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32(val: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_u32_masked(
    val: Uint32, mask: int, membermask: Uint32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Uint32(membermask).ir_value(loc=loc, ip=ip),
            ],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_f32_masked(
    val: Float32, mask: int, membermask: Uint32, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Uint32(membermask).ir_value(loc=loc, ip=ip),
            ],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, $2;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_u32_convergent(
    val: Uint32, src_lane: Int32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(val).ir_value(loc=loc, ip=ip),
                Int32(src_lane).ir_value(loc=loc, ip=ip),
            ],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_u8(addr: Int64, val: Uint8, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pdl_wait(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.wait;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pdl_launch(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "griddepcontrol.launch_dependents;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _flat(p: cute.Pointer):
    return cute.make_tensor(p, cute.make_layout((Int64(1) << Int64(50),)))


@cute.jit
def _transpose4x4_quad(r0: Uint32, r1: Uint32, r2: Uint32, r3: Uint32, c: Int32):
    c0 = c & Int32(1)
    send1 = r0 if c0 == Int32(1) else r1
    send3 = r2 if c0 == Int32(1) else r3
    t1 = _shfl_xor_u32(send1, 1)
    t3 = _shfl_xor_u32(send3, 1)
    u0 = t1 if c0 == Int32(1) else r0
    u1 = r1 if c0 == Int32(1) else t1
    u2 = t3 if c0 == Int32(1) else r2
    u3 = r3 if c0 == Int32(1) else t3
    c1 = (c >> Int32(1)) & Int32(1)
    send_a = u0 if c1 == Int32(1) else u2
    send_b = u1 if c1 == Int32(1) else u3
    s0 = _shfl_xor_u32(send_a, 2)
    s1 = _shfl_xor_u32(send_b, 2)
    v0 = s0 if c1 == Int32(1) else u0
    v1 = s1 if c1 == Int32(1) else u1
    v2 = u2 if c1 == Int32(1) else s0
    v3 = u3 if c1 == Int32(1) else s1
    return v0, v1, v2, v3


@dsl_user_op
def _vote_ballot_sync(pred_i32: Int32, *, loc=None, ip=None) -> Uint32:
    # Mark has_side_effects=True so LLVM does not hoist or sink this full-warp
    # collective across preceding lane-divergent control flow.
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred_i32).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.s32 p, $1, 0; vote.sync.ballot.b32 $0, p, 0xffffffff; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(mask: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(mask).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sfb_addr_f8_128x4(
    base: Int64,
    slot_idx: Int32,
    sfb_expert_stride: Int64,
    sfb_atom_bytes: Int64,
    n_local: Int32,
    k64_slice: Int32,
) -> Int64:
    return (
        base
        + Int64(slot_idx) * sfb_expert_stride
        + Int64(n_local >> Int32(7)) * sfb_atom_bytes
        + Int64(k64_slice * Int32(512))
        + Int64(((n_local & Int32(127)) % Int32(32)) * Int32(16))
        + Int64(((n_local & Int32(127)) >> Int32(5)) * Int32(4))
    )


@cute.jit
def _csf_quad_bounds_same_page_nc(
    csf_base: Int64,
    eid: Int32,
    group_base: Int32,
    *,
    page_bases_off: cutlass.Constexpr,
    offsets_off: cutlass.Constexpr,
    pages: cutlass.Constexpr,
    prefixes: cutlass.Constexpr,
):
    """Load (first, end) bounds for 4 consecutive same-page groups in one batch."""
    page = group_base >> Int32(5)
    origin = ld_global_nc_u32(
        csf_base
        + Int64(page_bases_off)
        + (Int64(eid) * Int64(pages) + Int64(page)) * Int64(4)
    )
    prefix_idx = Int64(eid) * Int64(prefixes) + Int64(group_base) + Int64(page)
    addr = csf_base + Int64(offsets_off) + prefix_idx * Int64(2)
    o0 = Uint32(0)
    o1 = Uint32(0)
    o2 = Uint32(0)
    o3 = Uint32(0)
    o4 = Uint32(0)
    if (addr & Int64(3)) == Int64(0):
        w0 = ld_global_nc_u32(addr)
        w1 = ld_global_nc_u32(addr + Int64(4))
        o4 = ld_global_nc_u16(addr + Int64(8)).to(Uint32)
        o0 = w0 & Uint32(0xFFFF)
        o1 = w0 >> Uint32(16)
        o2 = w1 & Uint32(0xFFFF)
        o3 = w1 >> Uint32(16)
    else:
        o0 = ld_global_nc_u16(addr).to(Uint32)
        w0 = ld_global_nc_u32(addr + Int64(2))
        w1 = ld_global_nc_u32(addr + Int64(6))
        o1 = w0 & Uint32(0xFFFF)
        o2 = w0 >> Uint32(16)
        o3 = w1 & Uint32(0xFFFF)
        o4 = w1 >> Uint32(16)
    return (
        origin + o0,
        origin + o1,
        origin + o2,
        origin + o3,
        origin + o4,
    )


@cute.jit
def _decode_csf_inline_sfa_bounded(
    csf_base: Int64,
    code16: Uint32,
    base_u32: Uint32,
    val_off: Int64,
    first: Uint32,
    end: Uint32,
    sub_row: Int32,
    tile_in_128: Int32,
    lane: Int32,
    *,
    source_records_off: cutlass.Constexpr,
) -> Uint32:
    """Decode 4 UE4M3 scales for one (sub_row, k64_slice) from destination=0 CSF.

    Warp-uniformity invariant: all 32 lanes must enter active with identical
    ``(first, end, tile_in_128)`` (guaranteed because ``k % 256 == 0``,
    ``inter % 128 == 0``, and every warp owns a 16-row slice inside one
    128-row CSF group). Per-row bases are clamped to <= 240 at encode time so
    ``base_u32 + offsets`` (offset <= 15) never carries across byte lanes.
    """
    offsets = byte_perm(code16, code16 >> Uint32(4), Int32(0x5140)) & Uint32(0x0F0F0F0F)
    sfa = base_u32 + offsets
    first_i64 = first.to(Int64)
    end_i64 = end.to(Int64)
    if first_i64 < end_i64:
        pos_base = csf_base + Int64(source_records_off)
        val_base = csf_base + val_off
        chunk = first_i64
        while chunk < end_i64:
            entry_i64 = chunk + Int64(lane)
            in_tile = Int32(0)
            p_lane = Uint32(0)
            v_lane = Uint32(0)
            if entry_i64 < end_i64:
                p_u32 = ld_global_nc_u16(pos_base + entry_i64 * Int64(2)).to(Uint32)
                p_lane = p_u32
                if Int32(p_u32 >> Uint32(6)) == tile_in_128:
                    in_tile = Int32(1)
                    v_lane = ld_global_nc_u8(val_base + entry_i64).to(Uint32)
            mask = _vote_ballot_sync(in_tile)
            while mask != Uint32(0):
                src = _ctz_u32(mask)
                mask = mask & (mask - Uint32(1))
                p_b = _shfl_idx_u32_convergent(p_lane, src)
                v_b = _shfl_idx_u32_convergent(v_lane, src)
                if Int32(p_b >> Uint32(2)) == sub_row:
                    shift = (p_b & Uint32(3)) << Uint32(3)
                    clear_mask = Uint32(0xFFFFFFFF) ^ (Uint32(0xFF) << shift)
                    sfa = (sfa & clear_mask) | (v_b << shift)
            chunk = chunk + Int64(32)
    return sfa


@cute.jit
def _load_csf_inline_sfa(
    csf_base: Int64,
    code_row_base: Int64,
    base_u32: Uint32,
    val_off: Int64,
    eid: Int32,
    row_group: Int32,
    sub_row: Int32,
    tile_in_128: Int32,
    ks: Int32,
    lane: Int32,
    *,
    col_groups: cutlass.Constexpr,
    page_bases_off: cutlass.Constexpr,
    offsets_off: cutlass.Constexpr,
    source_records_off: cutlass.Constexpr,
    pages: cutlass.Constexpr,
    prefixes: cutlass.Constexpr,
) -> Uint32:
    code16 = ld_global_nc_u16(code_row_base + Int64(ks) * Int64(256)).to(Uint32)
    group = row_group * Int32(col_groups) + ks
    first, end = csf_group_bounds_nc(
        csf_base,
        eid,
        group,
        page_bases_off=page_bases_off,
        offsets_off=offsets_off,
        pages=pages,
        prefixes=prefixes,
    )
    return _decode_csf_inline_sfa_bounded(
        csf_base,
        code16,
        base_u32,
        val_off,
        first,
        end,
        sub_row,
        tile_in_128,
        lane,
        source_records_off=source_records_off,
    )


NVFP4_DECODE_TC_FC1_WARPS: tuple[int, ...] = (1, 2, 4, 5, 6, 8)


def _select_fc1_warps(k: int) -> int:
    k_blocks256 = k // 256
    for w in (8, 6, 5, 4, 2, 1):
        if k_blocks256 % w == 0:
            return w
    return 1


def _validate_fc1_warps(k: int, fc1_warps: int | None) -> int:
    if fc1_warps is None:
        return _select_fc1_warps(int(k))
    if type(fc1_warps) is not int or fc1_warps not in NVFP4_DECODE_TC_FC1_WARPS:
        raise ValueError(
            "NVFP4 decode TC fc1_warps must be None or one of "
            f"{NVFP4_DECODE_TC_FC1_WARPS}, got {fc1_warps!r}"
        )
    k_int = int(k)
    if k_int <= 0 or k_int % 256 != 0 or (k_int // 256) % fc1_warps != 0:
        raise ValueError(
            f"NVFP4 decode TC fc1_warps={fc1_warps} must divide k // 256 for k={k_int}"
        )
    return fc1_warps


def _normalize_nvfp4_decode_tc_activation_params(
    *,
    activation: str = "silu",
    swiglu_limit: object = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: object = None,
    swiglu_beta: object = None,
) -> tuple[str, float | None, float, float]:
    act = str(activation)
    if act not in NVFP4_DECODE_TC_SUPPORTED_ACTIVATIONS:
        raise ValueError(
            "NVFP4 decode TC supports activations "
            f"{sorted(NVFP4_DECODE_TC_SUPPORTED_ACTIVATIONS)}, got {activation!r}"
        )
    if type(swiglu_clamp_after_silu) is not bool:
        raise TypeError("swiglu_clamp_after_silu must be a boolean")
    if swiglu_clamp_after_silu and act != "silu":
        raise ValueError("post-SiLU clamping requires SiLU activation")
    raw_limit: float | None
    if swiglu_limit is None:
        raw_limit = None
    else:
        if isinstance(swiglu_limit, bool) or not isinstance(swiglu_limit, (int, float)):
            raise ValueError(
                f"swiglu_limit must be a positive finite float or None, got {swiglu_limit!r}"
            )
        lim_f = float(swiglu_limit)
        if not math.isfinite(lim_f):
            raise ValueError(
                f"swiglu_limit must be a positive finite float or None, got {swiglu_limit!r}"
            )
        # Preserve explicit finite SwiGLUOAI limits (including >= 1e30) so callers
        # requesting an effectively unclamped SwiGLUOAI activation do not silently
        # fall back to SWIGLUOAI_DEFAULT_LIMIT; keep the legacy >= 1e30 sentinel
        # for SiLU callers.
        raw_limit = None if (act == "silu" and lim_f >= 1.0e30) else lim_f
    if swiglu_alpha is not None and (
        isinstance(swiglu_alpha, bool) or not isinstance(swiglu_alpha, (int, float))
    ):
        raise ValueError(
            f"swiglu_alpha must be a finite float or None, got {swiglu_alpha!r}"
        )
    if swiglu_beta is not None and (
        isinstance(swiglu_beta, bool) or not isinstance(swiglu_beta, (int, float))
    ):
        raise ValueError(
            f"swiglu_beta must be a finite float or None, got {swiglu_beta!r}"
        )
    norm_limit = normalize_swiglu_limit_for_activation(act, raw_limit)
    norm_alpha = normalize_swiglu_alpha_for_activation(act, swiglu_alpha)
    norm_beta = normalize_swiglu_beta_for_activation(act, swiglu_beta)
    return act, norm_limit, norm_alpha, norm_beta


def _nvfp4_decode_tc_geometry_supported(
    *, k: int, inter: int, w13_layout: str, activation: str = "silu"
) -> bool:
    act = str(activation)
    if act not in NVFP4_DECODE_TC_SUPPORTED_ACTIVATIONS:
        return False
    valid_layouts = ("w13", "w31") if is_gated_moe_activation(act) else ("w13",)
    return (
        256 <= int(k) <= NVFP4_DECODE_TC_MAX_K
        and int(k) % 256 == 0
        and int(inter) >= 128
        and int(inter) % 128 == 0
        and str(w13_layout) in valid_layouts
    )


def nvfp4_decode_tc_supported(
    *,
    k: int,
    inter: int,
    m: int,
    top_k: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    io_dtype: str = "bfloat16",
    apply_router_weight_on_input: bool = False,
    collect_activation_amax: bool = False,
    # Retained for caller compatibility; both expanded and inline CSF scales are supported.
    csf_inline_scales: bool = False,
    split_fc1_scales: bool = False,
    output_layout: str = "token",
    deterministic_output: bool = False,
    swiglu_limit: object = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: object = None,
    swiglu_beta: object = None,
    num_experts: int | None = None,
) -> bool:
    del csf_inline_scales
    try:
        norm_act, _, _, _ = _normalize_nvfp4_decode_tc_activation_params(
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    except (TypeError, ValueError):
        return False
    routed_rows = int(m) * int(top_k)
    return bool(
        _nvfp4_decode_tc_geometry_supported(
            k=k, inter=inter, w13_layout=w13_layout, activation=norm_act
        )
        and io_dtype == "bfloat16"
        and int(m) >= 1
        and int(top_k) >= 1
        and 0 < routed_rows <= NVFP4_DECODE_TC_MAX_ROUTED_ROWS
        and (num_experts is None or 0 < int(num_experts) <= NVFP4_DECODE_TC_MAX_EXPERTS)
        and not apply_router_weight_on_input
        and not collect_activation_amax
        and not split_fc1_scales
        and output_layout == "token"
        and not deterministic_output
    )


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _validate_chunk_groups(chunk_groups: int) -> int:
    if (
        type(chunk_groups) is not int
        or chunk_groups not in NVFP4_DECODE_TC_CHUNK_GROUPS
    ):
        raise ValueError(
            f"NVFP4 decode TC chunk_groups must be one of "
            f"{NVFP4_DECODE_TC_CHUNK_GROUPS}, got {chunk_groups!r}"
        )
    return chunk_groups


def nvfp4_decode_tc_max_chunks(
    m: int,
    top_k: int,
    num_experts: int | None = None,
    chunk_groups: int = 1,
) -> int:
    cg = _validate_chunk_groups(chunk_groups)
    r_max = int(m) * int(top_k)
    if cg == 1 or num_experts is None or int(num_experts) <= 0:
        return r_max
    chunk_cap = 8 * cg
    active_ub = min(r_max, int(num_experts))
    return active_ub + (r_max - active_ub) // chunk_cap


def nvfp4_decode_tc_scratch_layout(
    m: int,
    k: int,
    inter: int,
    top_k: int,
    *,
    chunk_groups: int = 1,
    num_experts: int | None = None,
) -> tuple[dict[str, tuple[int, int]], int]:
    cg = _validate_chunk_groups(chunk_groups)
    chunk_cap = 8 * cg
    u_max = nvfp4_decode_tc_max_chunks(
        m, top_k, num_experts=num_experts, chunk_groups=cg
    )
    cursor = 0
    layout: dict[str, tuple[int, int]] = {}
    for name, nbytes in (
        ("u_expert", u_max * 4),
        ("u_slot", u_max * 4),
        ("u_count", u_max * 4),
        ("u_num", 16),
        ("u_tok", u_max * chunk_cap * 4),
        ("u_wt", u_max * chunk_cap * 4),
        ("a_fp4", u_max * chunk_cap * (int(k) // 2)),
        ("a_sf", u_max * chunk_cap * (int(k) // 16)),
        ("inter_fp4", u_max * chunk_cap * (int(inter) // 2)),
        ("inter_sf", u_max * chunk_cap * (int(inter) // 16)),
    ):
        off = _align256(cursor)
        layout[name] = (off, nbytes)
        cursor = off + nbytes
    return layout, _align256(cursor)


def nvfp4_decode_tc_scratch_nbytes(
    m: int,
    k: int,
    inter: int,
    top_k: int,
    *,
    chunk_groups: int = 1,
    num_experts: int | None = None,
) -> int:
    return nvfp4_decode_tc_scratch_layout(
        m, k, inter, top_k, chunk_groups=chunk_groups, num_experts=num_experts
    )[1]


class Nvfp4DecodeRouteGroupAndZero:
    """8-warp parallel SMEM histogram route grouper (<= 2560 routed rows, 8/16/32 tokens/chunk) + BF16 output zero."""

    def __init__(
        self,
        m: int,
        k: int,
        top_k: int,
        num_experts: int,
        *,
        chunk_groups: int = 1,
        use_slot_map: bool = False,
        use_pdl: bool = True,
    ):
        cg = _validate_chunk_groups(chunk_groups)
        assert 0 < m * top_k <= NVFP4_DECODE_TC_MAX_ROUTED_ROWS
        assert 0 < int(num_experts) <= NVFP4_DECODE_TC_MAX_EXPERTS
        self.m = int(m)
        self.k = int(k)
        self.top_k = int(top_k)
        self.r_max = self.m * self.top_k
        self.num_experts = int(num_experts)
        self.e_pad = ((self.num_experts + 31) // 32) * 32
        self.chunk_groups = cg
        self.chunk_cap = 8 * cg
        self.chunk_shift = 3 if cg == 1 else (4 if cg == 2 else 5)
        self.use_slot_map = bool(use_slot_map)
        self.use_pdl = bool(use_pdl)
        self.zero_ctas = max(1, (self.m * self.k // 2 + 255) // 256)

    def _smem_cls(self):
        class S:
            pass

        r_pad = ((self.r_max + 15) // 16) * 16
        S.__annotations__ = {
            "eids": cute.struct.Align[cute.struct.MemRange[Int32, r_pad], 16],
            "pos": cute.struct.Align[cute.struct.MemRange[Int32, r_pad], 16],
            "counts": cute.struct.Align[cute.struct.MemRange[Int32, self.e_pad], 16],
            "chunk_base": cute.struct.Align[
                cute.struct.MemRange[Int32, self.e_pad], 16
            ],
            "warp_totals": cute.struct.Align[cute.struct.MemRange[Int32, 32], 16],
        }
        return cute.struct(S)

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_u32: cute.Pointer,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            topk_ids,
            topk_weights,
            active_count_ptr,
            active_expert_ids,
            slot_map,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            u_num,
            out_u32,
            runtime_m,
            runtime_routed_rows,
        ).launch(
            grid=(1 + self.zero_ctas, 1, 1),
            block=(256, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        active_count_ptr: cute.Pointer,
        active_expert_ids: cute.Pointer,
        slot_map: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_u32: cute.Pointer,
        runtime_m: Int32,
        runtime_routed_rows: Int32,
    ):
        cta_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        cta = Int32(cta_x)
        tid = Int32(tid_x)
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()
        if cta > Int32(0):
            idx = (cta - Int32(1)) * Int32(256) + tid
            if idx < runtime_m * Int32(self.k // 2):
                _flat(out_u32)[Int64(idx)] = Uint32(0)
        else:
            ids_t = _flat(topk_ids)
            wts_t = _flat(topk_weights)
            ac_t = _flat(active_count_ptr)
            ae_t = _flat(active_expert_ids)
            smap_t = _flat(slot_map)
            ue_t = _flat(u_expert)
            us_t = _flat(u_slot)
            uc_t = _flat(u_count)
            ut_t = _flat(u_tok)
            uw_t = _flat(u_wt)
            un_t = _flat(u_num)

            raw_limit = (
                Int32(ac_t[Int64(0)])
                if cutlass.const_expr(self.use_slot_map)
                else Int32(self.num_experts)
            )
            id_limit = (
                raw_limit
                if raw_limit <= Int32(self.num_experts)
                else Int32(self.num_experts)
            )

            if cutlass.const_expr(self.m == 1 and self.chunk_groups == 1):
                r = tid
                while r < runtime_routed_rows:
                    raw_eid = Int64(ids_t[Int64(r)])
                    wt = Float32(wts_t[Int64(r)])
                    valid = (
                        raw_eid >= Int64(0)
                        and raw_eid < Int64(id_limit)
                        and wt != Float32(0.0)
                    )
                    loc_or_eid = Int32(raw_eid)
                    if valid:
                        if cutlass.const_expr(self.use_slot_map):
                            ue_t[Int64(r)] = Int32(ae_t[Int64(loc_or_eid)])
                            us_t[Int64(r)] = Int32(smap_t[Int64(loc_or_eid)])
                        else:
                            ue_t[Int64(r)] = loc_or_eid
                            us_t[Int64(r)] = loc_or_eid
                        uc_t[Int64(r)] = Int32(1)
                        ut_t[Int64(r * Int32(8))] = Int32(0)
                        uw_t[Int64(r * Int32(8))] = wt
                    else:
                        ue_t[Int64(r)] = Int32(0)
                        us_t[Int64(r)] = Int32(0)
                        uc_t[Int64(r)] = Int32(0)
                        ut_t[Int64(r * Int32(8))] = Int32(0)
                        uw_t[Int64(r * Int32(8))] = Float32(0.0)
                    r += Int32(256)
                if tid == Int32(0):
                    un_t[Int64(0)] = runtime_routed_rows
            else:
                r_pad = ((self.r_max + 15) // 16) * 16
                storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
                s_eids = storage.eids.get_tensor(cute.make_layout((r_pad,)))
                s_pos = storage.pos.get_tensor(cute.make_layout((r_pad,)))
                s_counts = storage.counts.get_tensor(cute.make_layout((self.e_pad,)))
                s_chunk_base = storage.chunk_base.get_tensor(
                    cute.make_layout((self.e_pad,))
                )
                s_warp_totals = storage.warp_totals.get_tensor(cute.make_layout((32,)))
                e_init = tid
                while e_init < Int32(self.e_pad):
                    s_counts[e_init] = Int32(0)
                    e_init += Int32(256)

                r = tid
                while r < runtime_routed_rows:
                    raw_eid = Int64(ids_t[Int64(r)])
                    wt = Float32(wts_t[Int64(r)])
                    valid = (
                        raw_eid >= Int64(0)
                        and raw_eid < Int64(id_limit)
                        and wt != Float32(0.0)
                    )
                    s_eids[r] = Int32(raw_eid) if valid else Int32(-1)
                    r += Int32(256)
                cute.arch.sync_threads()

                warp = tid >> Int32(5)
                lane = tid & Int32(31)
                if warp == Int32(0):
                    r_base = Int32(0)
                    lane_lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                    while r_base < runtime_routed_rows:
                        r_cur = r_base + lane
                        eid = (
                            s_eids[r_cur] if r_cur < runtime_routed_rows else Int32(-1)
                        )
                        same_mask = _match_any_sync_i32(eid)
                        rank = _popc_u32(same_mask & lane_lt_mask)
                        cnt = _popc_u32(same_mask)
                        base_c = Int32(0)
                        if eid >= Int32(0):
                            base_c = s_counts[eid]
                            s_pos[r_cur] = base_c + rank
                        _sync_warp()
                        if eid >= Int32(0) and rank == Int32(0):
                            s_counts[eid] = base_c + cnt
                        _sync_warp()
                        r_base += Int32(32)
                cute.arch.sync_threads()

                running_base = Int32(0)
                tile_base = Int32(0)
                while tile_base < Int32(self.num_experts):
                    e = tile_base + tid
                    n_chunks = Int32(0)
                    if e < Int32(self.num_experts):
                        c_e = s_counts[e]
                        if c_e > Int32(0):
                            n_chunks = (c_e + Int32(self.chunk_cap - 1)) >> Int32(
                                self.chunk_shift
                            )
                    x = n_chunks
                    up1 = _shfl_up_i32(x, 1)
                    if lane >= Int32(1):
                        x = x + up1
                    up2 = _shfl_up_i32(x, 2)
                    if lane >= Int32(2):
                        x = x + up2
                    up4 = _shfl_up_i32(x, 4)
                    if lane >= Int32(4):
                        x = x + up4
                    up8 = _shfl_up_i32(x, 8)
                    if lane >= Int32(8):
                        x = x + up8
                    up16 = _shfl_up_i32(x, 16)
                    if lane >= Int32(16):
                        x = x + up16
                    excl_in_warp = x - n_chunks
                    if lane == Int32(31):
                        s_warp_totals[warp] = x
                    cute.arch.sync_threads()

                    if warp == Int32(0):
                        w_val = s_warp_totals[lane] if lane < Int32(8) else Int32(0)
                        w_sum = w_val
                        w_u1 = _shfl_up_i32(w_sum, 1)
                        if lane >= Int32(1):
                            w_sum = w_sum + w_u1
                        w_u2 = _shfl_up_i32(w_sum, 2)
                        if lane >= Int32(2):
                            w_sum = w_sum + w_u2
                        w_u4 = _shfl_up_i32(w_sum, 4)
                        if lane >= Int32(4):
                            w_sum = w_sum + w_u4
                        if lane < Int32(8):
                            s_warp_totals[lane] = w_sum - w_val
                        if lane == Int32(7):
                            s_warp_totals[Int32(8)] = w_sum
                    cute.arch.sync_threads()

                    if e < Int32(self.num_experts):
                        s_chunk_base[e] = (
                            running_base + s_warp_totals[warp] + excl_in_warp
                        )
                    running_base = running_base + s_warp_totals[Int32(8)]
                    cute.arch.sync_threads()
                    tile_base += Int32(256)

                if tid == Int32(0):
                    un_t[Int64(0)] = running_base

                e_hdr = tid
                while e_hdr < Int32(self.num_experts):
                    cnt_e = s_counts[e_hdr]
                    if cnt_e > Int32(0):
                        base_u = s_chunk_base[e_hdr]
                        n_chunks = (cnt_e + Int32(self.chunk_cap - 1)) >> Int32(
                            self.chunk_shift
                        )
                        phys_e = (
                            Int32(ae_t[Int64(e_hdr)])
                            if cutlass.const_expr(self.use_slot_map)
                            else e_hdr
                        )
                        phys_s = (
                            Int32(smap_t[Int64(e_hdr)])
                            if cutlass.const_expr(self.use_slot_map)
                            else e_hdr
                        )
                        ci = Int32(0)
                        while ci < n_chunks:
                            u = base_u + ci
                            rem = cnt_e - (ci << Int32(self.chunk_shift))
                            ue_t[Int64(u)] = phys_e
                            us_t[Int64(u)] = phys_s
                            uc_t[Int64(u)] = (
                                rem
                                if rem < Int32(self.chunk_cap)
                                else Int32(self.chunk_cap)
                            )
                            ci += Int32(1)
                    e_hdr += Int32(256)

                r_out = tid
                while r_out < runtime_routed_rows:
                    eid = s_eids[r_out]
                    if eid >= Int32(0):
                        pos_in_e = s_pos[r_out]
                        u = s_chunk_base[eid] + (pos_in_e >> Int32(self.chunk_shift))
                        slot_in_chunk = pos_in_e & Int32(self.chunk_cap - 1)
                        out_slot = Int64((u << Int32(self.chunk_shift)) + slot_in_chunk)
                        ut_t[out_slot] = r_out // Int32(self.top_k)
                        uw_t[out_slot] = Float32(wts_t[Int64(r_out)])
                    r_out += Int32(256)
        if cutlass.const_expr(self.use_pdl):
            _pdl_launch()


class Nvfp4DecodeQuantA:
    """Quantize grouped BF16 token activations into NVFP4 E2M1 + UE4M3 scales."""

    def __init__(
        self,
        k: int,
        r_max: int,
        *,
        chunk_groups: int = 1,
        per_expert_a1: bool = True,
        fast_math: bool = False,
        use_pdl: bool = True,
    ):
        cg = _validate_chunk_groups(chunk_groups)
        self.k = int(k)
        self.k_blocks = self.k // 16
        self.r_max = int(r_max)
        self.chunk_groups = cg
        self.chunk_cap = 8 * cg
        self.per_expert_a1 = bool(per_expert_a1)
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)
        self.threads = ((self.k_blocks + 31) // 32) * 32

    @cute.jit
    def __call__(
        self,
        x_bf16: cute.Pointer,
        a1_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_num: cute.Pointer,
        a_fp4: cute.Pointer,
        a_sf_u8: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16, a1_gscale, u_expert, u_count, u_tok, u_num, a_fp4, a_sf_u8
        ).launch(
            grid=(self.r_max, 1, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_bf16: cute.Pointer,
        a1_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_num: cute.Pointer,
        a_fp4: cute.Pointer,
        a_sf_u8: cute.Pointer,
    ):
        u_x, _, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        u = Int32(u_x)
        tid = Int32(tid_x)
        if cutlass.const_expr(self.use_pdl):
            _pdl_wait()
            # RouteGroupAndZero is now retired and u_* metadata is globally visible;
            # release Fc1 early so its cold W13 DRAM prefetch overlaps QuantA.
            _pdl_launch()
        num_u = Int32(_flat(u_num)[Int64(0)])
        if u < num_u and tid < Int32(self.k_blocks):
            cnt = Int32(_flat(u_count)[Int64(u)])
            if cnt > Int32(0):
                eid = (
                    Int32(_flat(u_expert)[Int64(u)])
                    if cutlass.const_expr(self.per_expert_a1)
                    else Int32(0)
                )
                gs = Float32(_flat(a1_gscale)[Int64(eid)])
                x_base = Int64(x_bf16.toint())
                a_base = Int64(a_fp4.toint())
                sf_base = Int64(a_sf_u8.toint())
                ut_t = _flat(u_tok)
                j = Int32(0)
                while j < cnt:
                    tok = Int32(ut_t[Int64(u * Int32(self.chunk_cap) + j)])
                    px = x_base + (
                        Int64(tok) * Int64(self.k) + Int64(tid * Int32(16))
                    ) * Int64(2)
                    w0, w1, w2, w3 = ld_global_v4_u32(px)
                    w4, w5, w6, w7 = ld_global_v4_u32(px + Int64(16))
                    ws = (w0, w1, w2, w3, w4, w5, w6, w7)
                    vals = cute.make_rmem_tensor((16,), Float32)
                    amax = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        v0, v1 = bfloat2_to_float2_scaled(ws[i], Float32(1.0))
                        vals[2 * i] = v0
                        vals[2 * i + 1] = v1
                        a0 = fabs_f32(v0)
                        a1 = fabs_f32(v1)
                        if a0 > amax:
                            amax = a0
                        if a1 > amax:
                            amax = a1
                    if cutlass.const_expr(self.fast_math):
                        packed64, scale_b = quantize_block_fp4_fast(vals, amax, gs)
                    else:
                        packed64, scale_b = quantize_block_fp4(vals, amax, gs)
                    dst_idx = Int64(u * Int32(self.chunk_cap) + j) * Int64(
                        self.k_blocks
                    ) + Int64(tid)
                    st_global_u64(a_base + dst_idx * Int64(8), packed64)
                    _st_global_u8(sf_base + dst_idx, scale_b)
                    j += Int32(1)


class Nvfp4DecodeTcFc1:
    """FC1 NVFP4 Tensor-Core GEMM with fused SiLU/SwiGLUOAI/ReLU2 + FP4 requant."""

    def __init__(
        self,
        k: int,
        inter: int,
        r_max: int,
        *,
        num_experts: int = 1,
        activation: str = "silu",
        w13_layout: str = "w13",
        per_expert_a2: bool = True,
        swiglu_limit: float | None = None,
        swiglu_clamp_after_silu: bool = False,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        fast_math: bool = False,
        use_pdl: bool = True,
        csf_inline_scales: bool = False,
        chunk_groups: int = 1,
        warps: int | None = None,
    ):
        norm_act, norm_limit, norm_alpha, norm_beta = (
            _normalize_nvfp4_decode_tc_activation_params(
                activation=activation,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
            )
        )
        self.k = int(k)
        self.inter = int(inter)
        self.activation = norm_act
        self.is_gated = is_gated_moe_activation(norm_act)
        self.is_swigluoai = norm_act == SWIGLUOAI_UNINTERLEAVE
        self.w13_rows = moe_activation_w1_rows(norm_act, self.inter)
        self.warps = _validate_fc1_warps(self.k, warps)
        self.k64 = self.k // 64
        self.k_steps_per_warp = (self.k // 256) // self.warps
        self.n_tiles = self.inter // 16
        self.chunk_groups = _validate_chunk_groups(chunk_groups)
        self.chunk_cap = 8 * self.chunk_groups
        self.r_max = int(r_max)
        self.threads = self.warps * _LANES
        self.w13_layout = str(w13_layout)
        self.up_row_offset = (
            0 if (not self.is_gated or self.w13_layout == "w13") else self.inter
        )
        self.gt_row_offset = (
            0 if not self.is_gated else (self.inter if self.w13_layout == "w13" else 0)
        )
        self.per_expert_a2 = bool(per_expert_a2)
        self.has_limit = norm_limit is not None
        self.limit_val = float(norm_limit) if self.has_limit else 0.0
        self.swiglu_alpha = float(norm_alpha)
        self.swiglu_beta = float(norm_beta)
        self.clamp_after_silu = bool(swiglu_clamp_after_silu)
        self.red_stride = 256 if self.is_gated else 128
        self.fast_math = bool(fast_math)
        self.use_pdl = bool(use_pdl)
        self.csf_inline_scales = bool(csf_inline_scales)
        self.w13_row_bytes = self.k // 2
        self.sfb13_atom_bytes = self.k64 * 512
        if self.csf_inline_scales:
            csf13 = BlockStorageLayout(
                self.w13_rows,
                self.k // 16,
                int(num_experts),
                "nvfp4",
                group_records=True,
            )
            self.csf13_rows = csf13.rows
            self.csf13_col_groups = csf13.column_groups
            self.csf13_code_bytes = csf13.code_bytes
            self.csf13_bases = csf13.bases
            self.csf13_codes = csf13.codes
            self.csf13_page_bases = csf13.page_bases
            self.csf13_offsets = csf13.offsets
            self.csf13_source_records = csf13.source_records
            self.csf13_pages = csf13.pages
            self.csf13_prefixes = csf13.prefixes
        else:
            self.csf13_rows = 0
            self.csf13_col_groups = 0
            self.csf13_code_bytes = 0
            self.csf13_bases = 0
            self.csf13_codes = 0
            self.csf13_page_bases = 0
            self.csf13_offsets = 0
            self.csf13_source_records = 0
            self.csf13_pages = 0
            self.csf13_prefixes = 0

    def _smem_cls(self):
        class S:
            pass

        S.__annotations__ = {
            "red": cute.struct.Align[
                cute.struct.MemRange[Float32, self.warps * self.red_stride], 16
            ],
        }
        return cute.struct(S)

    @cute.jit
    def _apply_activation(
        self, alpha: Float32, up_v: Float32, gt_v: Float32
    ) -> Float32:
        if cutlass.const_expr(not self.is_gated):
            val_a = alpha * up_v
            relu_v = cutlass.max(val_a, Float32(0.0))
            return Float32(BFloat16(relu_v * relu_v))
        gt_a = alpha * gt_v
        up_a = alpha * up_v
        if cutlass.const_expr(self.has_limit and not self.clamp_after_silu):
            lim = Float32(self.limit_val)
            gt_a = cutlass.min(gt_a, lim)
            up_a = cutlass.max(-lim, cutlass.min(up_a, lim))
        sigmoid_arg = gt_a
        up_term = up_a
        if cutlass.const_expr(self.is_swigluoai):
            sigmoid_arg = Float32(self.swiglu_alpha) * gt_a
            up_term = up_a + Float32(self.swiglu_beta)
        sig = cute.arch.rcp_approx(
            Float32(1.0) + cute.math.exp(-sigmoid_arg, fastmath=False)
        )
        silu_gt = gt_a * sig
        if cutlass.const_expr(self.has_limit and self.clamp_after_silu):
            lim = Float32(self.limit_val)
            silu_gt = cutlass.min(silu_gt, lim)
            up_term = cutlass.max(-lim, cutlass.min(up_term, lim))
        return Float32(BFloat16(silu_gt * up_term))

    @cute.jit
    def __call__(
        self,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        g1_alphas: cute.Pointer,
        a2_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_num: cute.Pointer,
        inter_fp4: cute.Pointer,
        inter_sf_u8: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_fp4_u32,
            a_sf_u32,
            w13,
            sfb13,
            g1_alphas,
            a2_gscale,
            u_expert,
            u_slot,
            u_count,
            u_num,
            inter_fp4,
            inter_sf_u8,
            w13_base_off,
            sfb13_base_off,
            w13_expert_stride,
            sfb13_expert_stride,
        ).launch(
            grid=(self.n_tiles, self.r_max, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        a_fp4_u32: cute.Pointer,
        a_sf_u32: cute.Pointer,
        w13: cute.Pointer,
        sfb13: cute.Pointer,
        g1_alphas: cute.Pointer,
        a2_gscale: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_num: cute.Pointer,
        inter_fp4: cute.Pointer,
        inter_sf_u8: cute.Pointer,
        w13_base_off: Int64,
        sfb13_base_off: Int64,
        w13_expert_stride: Int64,
        sfb13_expert_stride: Int64,
    ):
        n_tile_x, u_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        n_tile = Int32(n_tile_x)
        u = Int32(u_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        q = lane >> Int32(2)
        c = lane & Int32(3)

        # QuantA waits for RouteGroupAndZero to retire before releasing Fc1,
        # so u_* route metadata is already globally visible ahead of _pdl_wait().
        num_u = Int32(_flat(u_num)[Int64(0)])
        if u < num_u:
            cnt = Int32(_flat(u_count)[Int64(u)])
            if cnt > Int32(0):
                eid = Int32(_flat(u_expert)[Int64(u)])
                slot = Int32(_flat(u_slot)[Int64(u)])
                w_slot_base = (
                    Int64(w13.toint()) + w13_base_off + Int64(slot) * w13_expert_stride
                )
                sfb_base = Int64(sfb13.toint()) + sfb13_base_off
                a_base = Int64(a_fp4_u32.toint()) + Int64(
                    u * Int32(self.chunk_cap)
                ) * Int64(self.k // 2)
                asf_base = Int64(a_sf_u32.toint()) + Int64(
                    u * Int32(self.chunk_cap)
                ) * Int64(self.k64 * 4)
                sfb_atom = Int64(self.sfb13_atom_bytes)
                tok_valid = q < cnt
                a_row_addr = a_base + Int64(q) * Int64(self.k // 2)
                asf_row_addr = asf_base + Int64(q) * Int64(self.k64 * 4)

                ch_base = n_tile * Int32(16)
                up_r0 = Int32(self.up_row_offset) + ch_base + q
                up_r1 = up_r0 + Int32(8)
                sf_up_n = (
                    Int32(self.up_row_offset) + ch_base + q + Int32(8) * (c & Int32(1))
                )
                if cutlass.const_expr(self.is_gated):
                    gt_r0 = Int32(self.gt_row_offset) + ch_base + q
                    gt_r1 = gt_r0 + Int32(8)
                    sf_gt_n = (
                        Int32(self.gt_row_offset)
                        + ch_base
                        + q
                        + Int32(8) * (c & Int32(1))
                    )
                csf_val_off = Int64(0)
                csf_up_rg = Int32(0)
                csf_up_sub = Int32(0)
                csf_tile_in_128 = Int32(0)
                csf_up_base_u32 = Uint32(0)
                csf_up_code_row = Int64(0)
                if cutlass.const_expr(self.is_gated):
                    csf_gt_rg = Int32(0)
                    csf_gt_sub = Int32(0)
                    csf_gt_base_u32 = Uint32(0)
                    csf_gt_code_row = Int64(0)
                if cutlass.const_expr(self.csf_inline_scales):
                    csf_val_off = ld_global_nc_u64(sfb_base).to(Int64)
                    csf_up_rg = sf_up_n >> Int32(7)
                    csf_up_sub = sf_up_n & Int32(127)
                    csf_tile_in_128 = (ch_base & Int32(127)) >> Int32(4)
                    up_lane32 = csf_up_sub & Int32(31)
                    up_quarter = csf_up_sub >> Int32(5)
                    eid_bases_base = (
                        sfb_base
                        + Int64(self.csf13_bases)
                        + Int64(eid) * Int64(self.csf13_rows)
                    )
                    csf_up_base_u32 = ld_global_nc_u8(
                        eid_bases_base
                        + Int64(
                            csf_up_rg * Int32(128) + up_lane32 * Int32(4) + up_quarter
                        )
                    ).to(Uint32) * Uint32(0x01010101)
                    eid_codes_base = (
                        sfb_base
                        + Int64(self.csf13_codes)
                        + Int64(eid) * Int64(self.csf13_code_bytes)
                    )
                    csf_up_code_row = (
                        eid_codes_base
                        + Int64(csf_up_rg * Int32(self.csf13_col_groups)) * Int64(256)
                        + Int64(up_lane32 * Int32(8) + up_quarter * Int32(2))
                    )
                    if cutlass.const_expr(self.is_gated):
                        csf_gt_rg = sf_gt_n >> Int32(7)
                        csf_gt_sub = sf_gt_n & Int32(127)
                        gt_lane32 = csf_gt_sub & Int32(31)
                        gt_quarter = csf_gt_sub >> Int32(5)
                        csf_gt_base_u32 = ld_global_nc_u8(
                            eid_bases_base
                            + Int64(
                                csf_gt_rg * Int32(128)
                                + gt_lane32 * Int32(4)
                                + gt_quarter
                            )
                        ).to(Uint32) * Uint32(0x01010101)
                        csf_gt_code_row = (
                            eid_codes_base
                            + Int64(csf_gt_rg * Int32(self.csf13_col_groups))
                            * Int64(256)
                            + Int64(gt_lane32 * Int32(8) + gt_quarter * Int32(2))
                        )

                # Prefetch step-0 cold W13 weights before waiting for QuantA activations.
                k64_pre = (warp * Int32(self.k_steps_per_warp)) * Int32(4)
                k_byte_pre = Int64(k64_pre * Int32(32) + c * Int32(32))
                wu0_pre = _ld_global_nc_evict_v8_u32(
                    w_slot_base + Int64(up_r0) * Int64(self.w13_row_bytes) + k_byte_pre
                )
                wu1_pre = _ld_global_nc_evict_v8_u32(
                    w_slot_base + Int64(up_r1) * Int64(self.w13_row_bytes) + k_byte_pre
                )
                if cutlass.const_expr(self.is_gated):
                    wg0_pre = _ld_global_nc_evict_v8_u32(
                        w_slot_base
                        + Int64(gt_r0) * Int64(self.w13_row_bytes)
                        + k_byte_pre
                    )
                    wg1_pre = _ld_global_nc_evict_v8_u32(
                        w_slot_base
                        + Int64(gt_r1) * Int64(self.w13_row_bytes)
                        + k_byte_pre
                    )
                if cutlass.const_expr(self.use_pdl):
                    _pdl_wait()

                u0s = [Float32(0.0) for _ in range(self.chunk_groups)]
                u1s = [Float32(0.0) for _ in range(self.chunk_groups)]
                u2s = [Float32(0.0) for _ in range(self.chunk_groups)]
                u3s = [Float32(0.0) for _ in range(self.chunk_groups)]
                if cutlass.const_expr(self.is_gated):
                    g0s = [Float32(0.0) for _ in range(self.chunk_groups)]
                    g1s = [Float32(0.0) for _ in range(self.chunk_groups)]
                    g2s = [Float32(0.0) for _ in range(self.chunk_groups)]
                    g3s = [Float32(0.0) for _ in range(self.chunk_groups)]

                for step in cutlass.range_constexpr(self.k_steps_per_warp):
                    k64_base = (
                        warp * Int32(self.k_steps_per_warp) + Int32(step)
                    ) * Int32(4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(32))
                    if cutlass.const_expr(step == 0):
                        wu0, wu1 = wu0_pre, wu1_pre
                        if cutlass.const_expr(self.is_gated):
                            wg0, wg1 = wg0_pre, wg1_pre
                    else:
                        wu0 = _ld_global_nc_evict_v8_u32(
                            w_slot_base
                            + Int64(up_r0) * Int64(self.w13_row_bytes)
                            + k_byte
                        )
                        wu1 = _ld_global_nc_evict_v8_u32(
                            w_slot_base
                            + Int64(up_r1) * Int64(self.w13_row_bytes)
                            + k_byte
                        )
                        if cutlass.const_expr(self.is_gated):
                            wg0 = _ld_global_nc_evict_v8_u32(
                                w_slot_base
                                + Int64(gt_r0) * Int64(self.w13_row_bytes)
                                + k_byte
                            )
                            wg1 = _ld_global_nc_evict_v8_u32(
                                w_slot_base
                                + Int64(gt_r1) * Int64(self.w13_row_bytes)
                                + k_byte
                            )
                    if cutlass.const_expr(self.csf_inline_scales):
                        up_code_step = csf_up_code_row + Int64(k64_base) * Int64(256)
                        up_codes = (
                            ld_global_nc_u16(up_code_step).to(Uint32),
                            ld_global_nc_u16(up_code_step + Int64(256)).to(Uint32),
                            ld_global_nc_u16(up_code_step + Int64(512)).to(Uint32),
                            ld_global_nc_u16(up_code_step + Int64(768)).to(Uint32),
                        )
                        up_bounds = _csf_quad_bounds_same_page_nc(
                            sfb_base,
                            eid,
                            csf_up_rg * Int32(self.csf13_col_groups) + k64_base,
                            page_bases_off=self.csf13_page_bases,
                            offsets_off=self.csf13_offsets,
                            pages=self.csf13_pages,
                            prefixes=self.csf13_prefixes,
                        )
                        if cutlass.const_expr(self.is_gated):
                            gt_code_step = csf_gt_code_row + Int64(k64_base) * Int64(
                                256
                            )
                            gt_codes = (
                                ld_global_nc_u16(gt_code_step).to(Uint32),
                                ld_global_nc_u16(gt_code_step + Int64(256)).to(Uint32),
                                ld_global_nc_u16(gt_code_step + Int64(512)).to(Uint32),
                                ld_global_nc_u16(gt_code_step + Int64(768)).to(Uint32),
                            )
                            gt_bounds = _csf_quad_bounds_same_page_nc(
                                sfb_base,
                                eid,
                                csf_gt_rg * Int32(self.csf13_col_groups) + k64_base,
                                page_bases_off=self.csf13_page_bases,
                                offsets_off=self.csf13_offsets,
                                pages=self.csf13_pages,
                                prefixes=self.csf13_prefixes,
                            )
                    ua0 = _transpose4x4_quad(wu0[0], wu0[1], wu0[2], wu0[3], c)
                    ua2 = _transpose4x4_quad(wu0[4], wu0[5], wu0[6], wu0[7], c)
                    ua1 = _transpose4x4_quad(wu1[0], wu1[1], wu1[2], wu1[3], c)
                    ua3 = _transpose4x4_quad(wu1[4], wu1[5], wu1[6], wu1[7], c)
                    if cutlass.const_expr(self.is_gated):
                        ga0 = _transpose4x4_quad(wg0[0], wg0[1], wg0[2], wg0[3], c)
                        ga2 = _transpose4x4_quad(wg0[4], wg0[5], wg0[6], wg0[7], c)
                        ga1 = _transpose4x4_quad(wg1[0], wg1[1], wg1[2], wg1[3], c)
                        ga3 = _transpose4x4_quad(wg1[4], wg1[5], wg1[6], wg1[7], c)
                    for s in cutlass.range_constexpr(4):
                        ks = k64_base + Int32(s)
                        if cutlass.const_expr(self.csf_inline_scales):
                            sfa_up = _decode_csf_inline_sfa_bounded(
                                sfb_base,
                                up_codes[s],
                                csf_up_base_u32,
                                csf_val_off,
                                up_bounds[s],
                                up_bounds[s + 1],
                                csf_up_sub,
                                csf_tile_in_128,
                                lane,
                                source_records_off=self.csf13_source_records,
                            )
                            if cutlass.const_expr(self.is_gated):
                                sfa_gt = _decode_csf_inline_sfa_bounded(
                                    sfb_base,
                                    gt_codes[s],
                                    csf_gt_base_u32,
                                    csf_val_off,
                                    gt_bounds[s],
                                    gt_bounds[s + 1],
                                    csf_gt_sub,
                                    csf_tile_in_128,
                                    lane,
                                    source_records_off=self.csf13_source_records,
                                )
                        else:
                            sfa_up = ld_global_nc_u32(
                                _sfb_addr_f8_128x4(
                                    sfb_base,
                                    slot,
                                    sfb13_expert_stride,
                                    sfb_atom,
                                    sf_up_n,
                                    ks,
                                )
                            )
                            if cutlass.const_expr(self.is_gated):
                                sfa_gt = ld_global_nc_u32(
                                    _sfb_addr_f8_128x4(
                                        sfb_base,
                                        slot,
                                        sfb13_expert_stride,
                                        sfb_atom,
                                        sf_gt_n,
                                        ks,
                                    )
                                )
                        b_off = Int64(ks * Int32(32) + c * Int32(4))
                        sf_off = Int64(ks * Int32(4))
                        for g in cutlass.range_constexpr(self.chunk_groups):
                            if cutlass.const_expr(g == 0) or Int32(g * 8) < cnt:
                                b0 = Uint32(0)
                                b1 = Uint32(0)
                                sfb = Uint32(0)
                                if (Int32(g * 8) + q) < cnt:
                                    g_a_addr = a_row_addr + Int64(g * 8) * Int64(
                                        self.k // 2
                                    )
                                    g_asf_addr = asf_row_addr + Int64(g * 8) * Int64(
                                        self.k64 * 4
                                    )
                                    b0 = ld_global_u32(g_a_addr + b_off)
                                    b1 = ld_global_u32(g_a_addr + b_off + Int64(16))
                                    sfb = ld_global_u32(g_asf_addr + sf_off)
                                u0s[g], u1s[g], u2s[g], u3s[g] = (
                                    nvfp4_mma_m16n8k64_f32_e2m1(
                                        u0s[g],
                                        u1s[g],
                                        u2s[g],
                                        u3s[g],
                                        ua0[s],
                                        ua1[s],
                                        ua2[s],
                                        ua3[s],
                                        b0,
                                        b1,
                                        sfa_up,
                                        sfb,
                                    )
                                )
                                if cutlass.const_expr(self.is_gated):
                                    g0s[g], g1s[g], g2s[g], g3s[g] = (
                                        nvfp4_mma_m16n8k64_f32_e2m1(
                                            g0s[g],
                                            g1s[g],
                                            g2s[g],
                                            g3s[g],
                                            ga0[s],
                                            ga1[s],
                                            ga2[s],
                                            ga3[s],
                                            b0,
                                            b1,
                                            sfa_gt,
                                            sfb,
                                        )
                                    )

                storage = cutlass.memory.SmemAllocator().allocate(self._smem_cls())
                smem_red = storage.red.get_tensor(
                    cute.make_layout((self.warps * self.red_stride,))
                )
                m0 = c * Int32(2)
                m1 = m0 + Int32(1)
                wb = warp * Int32(self.red_stride)
                if cutlass.const_expr(self.use_pdl):
                    _pdl_launch()
                for g in cutlass.range_constexpr(self.chunk_groups):
                    g_base = Int32(g * 8)
                    if cutlass.const_expr(g == 0) or g_base < cnt:
                        if cutlass.const_expr(g > 0):
                            cute.arch.sync_threads()
                        smem_red[wb + m0 * Int32(16) + q] = u0s[g]
                        smem_red[wb + m1 * Int32(16) + q] = u1s[g]
                        smem_red[wb + m0 * Int32(16) + q + Int32(8)] = u2s[g]
                        smem_red[wb + m1 * Int32(16) + q + Int32(8)] = u3s[g]
                        if cutlass.const_expr(self.is_gated):
                            smem_red[wb + Int32(128) + m0 * Int32(16) + q] = g0s[g]
                            smem_red[wb + Int32(128) + m1 * Int32(16) + q] = g1s[g]
                            smem_red[
                                wb + Int32(128) + m0 * Int32(16) + q + Int32(8)
                            ] = g2s[g]
                            smem_red[
                                wb + Int32(128) + m1 * Int32(16) + q + Int32(8)
                            ] = g3s[g]
                        cute.arch.sync_threads()

                        if cutlass.const_expr(self.threads >= 128):
                            tok_in_g = tid >> Int32(4)
                            ch_idx = tid & Int32(15)
                            half_mask = Uint32(0x0000FFFF) << Uint32(lane & Int32(16))
                            if tok_in_g < Int32(8) and (g_base + tok_in_g) < cnt:
                                alpha = Float32(_flat(g1_alphas)[Int64(eid)])
                                a2_idx = (
                                    eid
                                    if cutlass.const_expr(self.per_expert_a2)
                                    else Int32(0)
                                )
                                a2_gs = Float32(_flat(a2_gscale)[Int64(a2_idx)])
                                up_v = Float32(0.0)
                                gt_v = Float32(0.0)
                                for ww in cutlass.range_constexpr(self.warps):
                                    off = (
                                        Int32(ww * self.red_stride)
                                        + tok_in_g * Int32(16)
                                        + ch_idx
                                    )
                                    up_v += smem_red[off]
                                    if cutlass.const_expr(self.is_gated):
                                        gt_v += smem_red[off + Int32(128)]
                                act = self._apply_activation(alpha, up_v, gt_v)
                                amax = fabs_f32(act)
                                for shift in cutlass.range_constexpr(4):
                                    other = _shfl_xor_f32_masked(
                                        amax, 8 >> shift, half_mask
                                    )
                                    if other > amax:
                                        amax = other

                                if cutlass.const_expr(self.fast_math):
                                    nib, scale_b = quantize_lane_fp4_fast(
                                        act, amax, a2_gs
                                    )
                                else:
                                    nib, scale_b = quantize_lane_fp4(act, amax, a2_gs)

                                word = nib << Uint32((ch_idx & Int32(7)) * Int32(4))
                                word = word | _shfl_xor_u32_masked(word, 1, half_mask)
                                word = word | _shfl_xor_u32_masked(word, 2, half_mask)
                                word = word | _shfl_xor_u32_masked(word, 4, half_mask)
                                word_hi = _shfl_xor_u32_masked(word, 8, half_mask)
                                if ch_idx == Int32(0):
                                    packed64 = (Uint64(word_hi) << Uint64(32)) | Uint64(
                                        word
                                    )
                                    dst = Int64(
                                        u * Int32(self.chunk_cap) + g_base + tok_in_g
                                    ) * Int64(self.inter // 16) + Int64(n_tile)
                                    st_global_u64(
                                        Int64(inter_fp4.toint()) + dst * Int64(8),
                                        packed64,
                                    )
                                    _st_global_u8(
                                        Int64(inter_sf_u8.toint()) + dst, scale_b
                                    )
                        else:
                            if tid < Int32(8) and (g_base + tid) < cnt:
                                alpha = Float32(_flat(g1_alphas)[Int64(eid)])
                                a2_idx = (
                                    eid
                                    if cutlass.const_expr(self.per_expert_a2)
                                    else Int32(0)
                                )
                                a2_gs = Float32(_flat(a2_gscale)[Int64(a2_idx)])
                                vals = cute.make_rmem_tensor((16,), Float32)
                                amax = Float32(0.0)
                                for ch in cutlass.range_constexpr(16):
                                    up_v = Float32(0.0)
                                    gt_v = Float32(0.0)
                                    for ww in cutlass.range_constexpr(self.warps):
                                        off = (
                                            Int32(ww * self.red_stride)
                                            + tid * Int32(16)
                                            + Int32(ch)
                                        )
                                        up_v += smem_red[off]
                                        if cutlass.const_expr(self.is_gated):
                                            gt_v += smem_red[off + Int32(128)]
                                    act = self._apply_activation(alpha, up_v, gt_v)
                                    vals[ch] = act
                                    av = fabs_f32(act)
                                    if av > amax:
                                        amax = av
                                if cutlass.const_expr(self.fast_math):
                                    packed64, scale_b = quantize_block_fp4_fast(
                                        vals, amax, a2_gs
                                    )
                                else:
                                    packed64, scale_b = quantize_block_fp4(
                                        vals, amax, a2_gs
                                    )
                                dst = Int64(
                                    u * Int32(self.chunk_cap) + g_base + tid
                                ) * Int64(self.inter // 16) + Int64(n_tile)
                                st_global_u64(
                                    Int64(inter_fp4.toint()) + dst * Int64(8), packed64
                                )
                                _st_global_u8(Int64(inter_sf_u8.toint()) + dst, scale_b)
            elif cutlass.const_expr(self.use_pdl):
                _pdl_launch()
        elif cutlass.const_expr(self.use_pdl):
            _pdl_launch()


class Nvfp4DecodeTcFc2:
    """Zero-split-K NVFP4 Tensor-Core FC2 with early weight prefetch before PDL wait."""

    def __init__(
        self,
        k: int,
        inter: int,
        r_max: int,
        *,
        num_experts: int = 1,
        warps: int = 4,
        use_pdl: bool = True,
        csf_inline_scales: bool = False,
        chunk_groups: int = 1,
    ):
        self.k = int(k)
        self.inter = int(inter)
        self.i64 = self.inter // 64
        self.full_v8_steps = self.i64 // 4
        self.tail_k64 = self.i64 % 4
        self.warps = int(warps)
        self.n_per_cta = self.warps * 16
        self.n_tiles = self.k // self.n_per_cta
        self.chunk_groups = _validate_chunk_groups(chunk_groups)
        self.chunk_cap = 8 * self.chunk_groups
        self.r_max = int(r_max)
        self.threads = self.warps * _LANES
        self.use_pdl = bool(use_pdl)
        self.csf_inline_scales = bool(csf_inline_scales)
        self.w2_row_bytes = self.inter // 2
        self.sfb2_atom_bytes = self.i64 * 512
        if self.csf_inline_scales:
            csf2 = BlockStorageLayout(
                self.k,
                self.inter // 16,
                int(num_experts),
                "nvfp4",
                group_records=True,
            )
            self.csf2_rows = csf2.rows
            self.csf2_col_groups = csf2.column_groups
            self.csf2_code_bytes = csf2.code_bytes
            self.csf2_bases = csf2.bases
            self.csf2_codes = csf2.codes
            self.csf2_page_bases = csf2.page_bases
            self.csf2_offsets = csf2.offsets
            self.csf2_source_records = csf2.source_records
            self.csf2_pages = csf2.pages
            self.csf2_prefixes = csf2.prefixes
        else:
            self.csf2_rows = 0
            self.csf2_col_groups = 0
            self.csf2_code_bytes = 0
            self.csf2_bases = 0
            self.csf2_codes = 0
            self.csf2_page_bases = 0
            self.csf2_offsets = 0
            self.csf2_source_records = 0
            self.csf2_pages = 0
            self.csf2_prefixes = 0

    @cute.jit
    def __call__(
        self,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g2_alphas: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_bf16: cute.Pointer,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            inter_fp4_u32,
            inter_sf_u32,
            w2,
            sfb2,
            g2_alphas,
            u_expert,
            u_slot,
            u_count,
            u_tok,
            u_wt,
            u_num,
            out_bf16,
            w2_base_off,
            sfb2_base_off,
            w2_expert_stride,
            sfb2_expert_stride,
        ).launch(
            grid=(self.n_tiles, self.r_max, 1),
            block=(self.threads, 1, 1),
            use_pdl=self.use_pdl,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        inter_fp4_u32: cute.Pointer,
        inter_sf_u32: cute.Pointer,
        w2: cute.Pointer,
        sfb2: cute.Pointer,
        g2_alphas: cute.Pointer,
        u_expert: cute.Pointer,
        u_slot: cute.Pointer,
        u_count: cute.Pointer,
        u_tok: cute.Pointer,
        u_wt: cute.Pointer,
        u_num: cute.Pointer,
        out_bf16: cute.Pointer,
        w2_base_off: Int64,
        sfb2_base_off: Int64,
        w2_expert_stride: Int64,
        sfb2_expert_stride: Int64,
    ):
        n_tile_x, u_x, _ = cute.arch.block_idx()
        tid_x, _, _ = cute.arch.thread_idx()
        n_tile = Int32(n_tile_x)
        u = Int32(u_x)
        tid = Int32(tid_x)
        warp = tid // _LANES
        lane = tid % _LANES
        q = lane >> Int32(2)
        c = lane & Int32(3)

        num_u = Int32(_flat(u_num)[Int64(0)])
        if u < num_u:
            cnt = Int32(_flat(u_count)[Int64(u)])
            if cnt > Int32(0):
                eid = Int32(_flat(u_expert)[Int64(u)])
                slot = Int32(_flat(u_slot)[Int64(u)])
                w_slot_base = (
                    Int64(w2.toint()) + w2_base_off + Int64(slot) * w2_expert_stride
                )
                sfb_base = Int64(sfb2.toint()) + sfb2_base_off
                a_base = Int64(inter_fp4_u32.toint()) + Int64(
                    u * Int32(self.chunk_cap)
                ) * Int64(self.inter // 2)
                asf_base = Int64(inter_sf_u32.toint()) + Int64(
                    u * Int32(self.chunk_cap)
                ) * Int64(self.i64 * 4)
                row_base = n_tile * Int32(self.n_per_cta) + warp * Int32(16)
                r0 = row_base + q
                r1 = r0 + Int32(8)
                r0_addr = w_slot_base + Int64(r0) * Int64(self.w2_row_bytes)
                r1_addr = w_slot_base + Int64(r1) * Int64(self.w2_row_bytes)
                sf_n = row_base + q + Int32(8) * (c & Int32(1))
                sfb_atom = Int64(self.sfb2_atom_bytes)
                tok_valid = q < cnt
                a_row_addr = a_base + Int64(q) * Int64(self.inter // 2)
                asf_row_addr = asf_base + Int64(q) * Int64(self.i64 * 4)

                # Prefetch step 0 weights (and constant CSF headers/bases) before waiting for FC1.
                if cutlass.const_expr(self.full_v8_steps > 0):
                    w0_pre = _ld_global_nc_evict_v8_u32(r0_addr + Int64(c * Int32(32)))
                    w1_pre = _ld_global_nc_evict_v8_u32(r1_addr + Int64(c * Int32(32)))
                csf_val_off = Int64(0)
                csf_rg = Int32(0)
                csf_sub = Int32(0)
                csf_tile_in_128 = Int32(0)
                csf_base_u32 = Uint32(0)
                csf_code_row = Int64(0)
                if cutlass.const_expr(self.csf_inline_scales):
                    csf_val_off = ld_global_nc_u64(sfb_base).to(Int64)
                    csf_rg = row_base >> Int32(7)
                    csf_sub = sf_n & Int32(127)
                    csf_tile_in_128 = (row_base & Int32(127)) >> Int32(4)
                    w2_lane32 = csf_sub & Int32(31)
                    w2_quarter = csf_sub >> Int32(5)
                    csf_base_u32 = ld_global_nc_u8(
                        sfb_base
                        + Int64(self.csf2_bases)
                        + Int64(eid) * Int64(self.csf2_rows)
                        + Int64(csf_rg * Int32(128) + w2_lane32 * Int32(4) + w2_quarter)
                    ).to(Uint32) * Uint32(0x01010101)
                    csf_code_row = (
                        sfb_base
                        + Int64(self.csf2_codes)
                        + Int64(eid) * Int64(self.csf2_code_bytes)
                        + Int64(csf_rg * Int32(self.csf2_col_groups)) * Int64(256)
                        + Int64(w2_lane32 * Int32(8) + w2_quarter * Int32(2))
                    )
                if cutlass.const_expr(self.use_pdl):
                    _pdl_wait()

                d0s = [Float32(0.0) for _ in range(self.chunk_groups)]
                d1s = [Float32(0.0) for _ in range(self.chunk_groups)]
                d2s = [Float32(0.0) for _ in range(self.chunk_groups)]
                d3s = [Float32(0.0) for _ in range(self.chunk_groups)]
                for step in cutlass.range_constexpr(self.full_v8_steps):
                    k64_base = Int32(step * 4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(32))
                    if cutlass.const_expr(step == 0):
                        w0, w1 = w0_pre, w1_pre
                    else:
                        w0 = _ld_global_nc_evict_v8_u32(r0_addr + k_byte)
                        w1 = _ld_global_nc_evict_v8_u32(r1_addr + k_byte)
                    if cutlass.const_expr(self.csf_inline_scales):
                        code_step = csf_code_row + Int64(k64_base) * Int64(256)
                        w2_codes = (
                            ld_global_nc_u16(code_step).to(Uint32),
                            ld_global_nc_u16(code_step + Int64(256)).to(Uint32),
                            ld_global_nc_u16(code_step + Int64(512)).to(Uint32),
                            ld_global_nc_u16(code_step + Int64(768)).to(Uint32),
                        )
                        if cutlass.const_expr(self.csf2_col_groups % 4 == 0):
                            w2_bounds = _csf_quad_bounds_same_page_nc(
                                sfb_base,
                                eid,
                                csf_rg * Int32(self.csf2_col_groups) + k64_base,
                                page_bases_off=self.csf2_page_bases,
                                offsets_off=self.csf2_offsets,
                                pages=self.csf2_pages,
                                prefixes=self.csf2_prefixes,
                            )
                    a0 = _transpose4x4_quad(w0[0], w0[1], w0[2], w0[3], c)
                    a2 = _transpose4x4_quad(w0[4], w0[5], w0[6], w0[7], c)
                    a1 = _transpose4x4_quad(w1[0], w1[1], w1[2], w1[3], c)
                    a3 = _transpose4x4_quad(w1[4], w1[5], w1[6], w1[7], c)
                    for s in cutlass.range_constexpr(4):
                        ks = k64_base + Int32(s)
                        if cutlass.const_expr(self.csf_inline_scales):
                            if cutlass.const_expr(self.csf2_col_groups % 4 == 0):
                                sfa = _decode_csf_inline_sfa_bounded(
                                    sfb_base,
                                    w2_codes[s],
                                    csf_base_u32,
                                    csf_val_off,
                                    w2_bounds[s],
                                    w2_bounds[s + 1],
                                    csf_sub,
                                    csf_tile_in_128,
                                    lane,
                                    source_records_off=self.csf2_source_records,
                                )
                            else:
                                grp = csf_rg * Int32(self.csf2_col_groups) + ks
                                f_s, e_s = csf_group_bounds_nc(
                                    sfb_base,
                                    eid,
                                    grp,
                                    page_bases_off=self.csf2_page_bases,
                                    offsets_off=self.csf2_offsets,
                                    pages=self.csf2_pages,
                                    prefixes=self.csf2_prefixes,
                                )
                                sfa = _decode_csf_inline_sfa_bounded(
                                    sfb_base,
                                    w2_codes[s],
                                    csf_base_u32,
                                    csf_val_off,
                                    f_s,
                                    e_s,
                                    csf_sub,
                                    csf_tile_in_128,
                                    lane,
                                    source_records_off=self.csf2_source_records,
                                )
                        else:
                            sfa = ld_global_nc_u32(
                                _sfb_addr_f8_128x4(
                                    sfb_base,
                                    slot,
                                    sfb2_expert_stride,
                                    sfb_atom,
                                    sf_n,
                                    ks,
                                )
                            )
                        b_off = Int64(ks * Int32(32) + c * Int32(4))
                        sf_off = Int64(ks * Int32(4))
                        for g in cutlass.range_constexpr(self.chunk_groups):
                            if cutlass.const_expr(g == 0) or Int32(g * 8) < cnt:
                                b0 = Uint32(0)
                                b1 = Uint32(0)
                                sfb = Uint32(0)
                                if (Int32(g * 8) + q) < cnt:
                                    g_a_addr = a_row_addr + Int64(g * 8) * Int64(
                                        self.inter // 2
                                    )
                                    g_asf_addr = asf_row_addr + Int64(g * 8) * Int64(
                                        self.i64 * 4
                                    )
                                    b0 = ld_global_u32(g_a_addr + b_off)
                                    b1 = ld_global_u32(g_a_addr + b_off + Int64(16))
                                    sfb = ld_global_u32(g_asf_addr + sf_off)
                                d0s[g], d1s[g], d2s[g], d3s[g] = (
                                    nvfp4_mma_m16n8k64_f32_e2m1(
                                        d0s[g],
                                        d1s[g],
                                        d2s[g],
                                        d3s[g],
                                        a0[s],
                                        a1[s],
                                        a2[s],
                                        a3[s],
                                        b0,
                                        b1,
                                        sfa,
                                        sfb,
                                    )
                                )

                if cutlass.const_expr(self.tail_k64 == 2):
                    k64_base = Int32(self.full_v8_steps * 4)
                    k_byte = Int64(k64_base * Int32(32) + c * Int32(16))
                    tw0 = ld_global_nc_v4_u32(r0_addr + k_byte)
                    tw1 = ld_global_nc_v4_u32(r1_addr + k_byte)
                    for s in cutlass.range_constexpr(2):
                        ks = k64_base + Int32(s)
                        src_lo = (q << Int32(2)) | Int32(2 * s)
                        src_hi = (q << Int32(2)) | Int32(2 * s + 1)
                        p0_0 = _shfl_idx_u32(tw0[0], src_lo)
                        p0_1 = _shfl_idx_u32(tw0[1], src_lo)
                        p0_2 = _shfl_idx_u32(tw0[2], src_lo)
                        p0_3 = _shfl_idx_u32(tw0[3], src_lo)
                        p2_0 = _shfl_idx_u32(tw0[0], src_hi)
                        p2_1 = _shfl_idx_u32(tw0[1], src_hi)
                        p2_2 = _shfl_idx_u32(tw0[2], src_hi)
                        p2_3 = _shfl_idx_u32(tw0[3], src_hi)
                        p1_0 = _shfl_idx_u32(tw1[0], src_lo)
                        p1_1 = _shfl_idx_u32(tw1[1], src_lo)
                        p1_2 = _shfl_idx_u32(tw1[2], src_lo)
                        p1_3 = _shfl_idx_u32(tw1[3], src_lo)
                        p3_0 = _shfl_idx_u32(tw1[0], src_hi)
                        p3_1 = _shfl_idx_u32(tw1[1], src_hi)
                        p3_2 = _shfl_idx_u32(tw1[2], src_hi)
                        p3_3 = _shfl_idx_u32(tw1[3], src_hi)
                        ta0 = (
                            p0_0
                            if c == Int32(0)
                            else (
                                p0_1
                                if c == Int32(1)
                                else (p0_2 if c == Int32(2) else p0_3)
                            )
                        )
                        ta2 = (
                            p2_0
                            if c == Int32(0)
                            else (
                                p2_1
                                if c == Int32(1)
                                else (p2_2 if c == Int32(2) else p2_3)
                            )
                        )
                        ta1 = (
                            p1_0
                            if c == Int32(0)
                            else (
                                p1_1
                                if c == Int32(1)
                                else (p1_2 if c == Int32(2) else p1_3)
                            )
                        )
                        ta3 = (
                            p3_0
                            if c == Int32(0)
                            else (
                                p3_1
                                if c == Int32(1)
                                else (p3_2 if c == Int32(2) else p3_3)
                            )
                        )
                        if cutlass.const_expr(self.csf_inline_scales):
                            sfa = _load_csf_inline_sfa(
                                sfb_base,
                                csf_code_row,
                                csf_base_u32,
                                csf_val_off,
                                eid,
                                csf_rg,
                                csf_sub,
                                csf_tile_in_128,
                                ks,
                                lane,
                                col_groups=self.csf2_col_groups,
                                page_bases_off=self.csf2_page_bases,
                                offsets_off=self.csf2_offsets,
                                source_records_off=self.csf2_source_records,
                                pages=self.csf2_pages,
                                prefixes=self.csf2_prefixes,
                            )
                        else:
                            sfa = ld_global_nc_u32(
                                _sfb_addr_f8_128x4(
                                    sfb_base,
                                    slot,
                                    sfb2_expert_stride,
                                    sfb_atom,
                                    sf_n,
                                    ks,
                                )
                            )
                        b_off = Int64(ks * Int32(32) + c * Int32(4))
                        sf_off = Int64(ks * Int32(4))
                        for g in cutlass.range_constexpr(self.chunk_groups):
                            if cutlass.const_expr(g == 0) or Int32(g * 8) < cnt:
                                b0 = Uint32(0)
                                b1 = Uint32(0)
                                sfb = Uint32(0)
                                if (Int32(g * 8) + q) < cnt:
                                    g_a_addr = a_row_addr + Int64(g * 8) * Int64(
                                        self.inter // 2
                                    )
                                    g_asf_addr = asf_row_addr + Int64(g * 8) * Int64(
                                        self.i64 * 4
                                    )
                                    b0 = ld_global_u32(g_a_addr + b_off)
                                    b1 = ld_global_u32(g_a_addr + b_off + Int64(16))
                                    sfb = ld_global_u32(g_asf_addr + sf_off)
                                d0s[g], d1s[g], d2s[g], d3s[g] = (
                                    nvfp4_mma_m16n8k64_f32_e2m1(
                                        d0s[g],
                                        d1s[g],
                                        d2s[g],
                                        d3s[g],
                                        ta0,
                                        ta1,
                                        ta2,
                                        ta3,
                                        b0,
                                        b1,
                                        sfa,
                                        sfb,
                                    )
                                )

                alpha2 = Float32(_flat(g2_alphas)[Int64(eid)])
                ut_t = _flat(u_tok)
                uw_t = _flat(u_wt)
                out_base = Int64(out_bf16.toint())
                for g in cutlass.range_constexpr(self.chunk_groups):
                    g_base = Int32(g * 8)
                    if cutlass.const_expr(g == 0) or g_base < cnt:
                        m0 = g_base + c * Int32(2)
                        m1 = m0 + Int32(1)
                        w_m0 = alpha2 * (
                            Float32(uw_t[Int64(u * Int32(self.chunk_cap) + m0)])
                            if m0 < cnt
                            else Float32(0.0)
                        )
                        w_m1 = alpha2 * (
                            Float32(uw_t[Int64(u * Int32(self.chunk_cap) + m1)])
                            if m1 < cnt
                            else Float32(0.0)
                        )
                        v0 = d0s[g] * w_m0
                        v1 = d1s[g] * w_m1
                        v2 = d2s[g] * w_m0
                        v3 = d3s[g] * w_m1
                        v0_p = _shfl_xor_f32(v0, 4)
                        v1_p = _shfl_xor_f32(v1, 4)
                        v2_p = _shfl_xor_f32(v2, 4)
                        v3_p = _shfl_xor_f32(v3, 4)
                        if (q & Int32(1)) == Int32(0):
                            if m0 < cnt:
                                t0 = Int32(ut_t[Int64(u * Int32(self.chunk_cap) + m0)])
                                scatter_add_bf16x2(
                                    out_base
                                    + (Int64(t0) * Int64(self.k) + Int64(r0))
                                    * Int64(2),
                                    v0,
                                    v0_p,
                                )
                                scatter_add_bf16x2(
                                    out_base
                                    + (Int64(t0) * Int64(self.k) + Int64(r1))
                                    * Int64(2),
                                    v2,
                                    v2_p,
                                )
                            if m1 < cnt:
                                t1 = Int32(ut_t[Int64(u * Int32(self.chunk_cap) + m1)])
                                scatter_add_bf16x2(
                                    out_base
                                    + (Int64(t1) * Int64(self.k) + Int64(r0))
                                    * Int64(2),
                                    v1,
                                    v1_p,
                                )
                                scatter_add_bf16x2(
                                    out_base
                                    + (Int64(t1) * Int64(self.k) + Int64(r1))
                                    * Int64(2),
                                    v3,
                                    v3_p,
                                )


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def _validate_nvfp4_decode_tc_expert_buffer(
    buf: torch.Tensor,
    *,
    name: str,
    offset: int,
    stride: int,
    expert_bytes: int,
    num_experts: int,
    use_slot_map: bool,
    align_bytes: int,
) -> int:
    if not buf.is_contiguous():
        raise ValueError(f"NVFP4 decode TC requires contiguous {name}")
    if int(buf.data_ptr()) % 16 != 0:
        raise ValueError(f"NVFP4 decode TC requires 16-byte aligned {name}")
    if int(offset) < 0:
        raise ValueError(f"NVFP4 decode TC {name} offset must be >= 0, got {offset}")
    if int(stride) < int(expert_bytes):
        raise ValueError(
            f"NVFP4 decode TC {name} expert stride {stride} is smaller than "
            f"per-expert payload {expert_bytes}"
        )
    if (int(buf.data_ptr()) + int(offset)) % int(align_bytes) != 0 or int(stride) % int(
        align_bytes
    ) != 0:
        raise ValueError(
            f"NVFP4 decode TC {name} effective base and stride must be "
            f"{align_bytes}-byte aligned"
        )
    if use_slot_map:
        if int(offset) + int(expert_bytes) > int(stride):
            raise ValueError(
                f"NVFP4 decode TC {name} section [{offset}, {int(offset) + int(expert_bytes)}) "
                f"exceeds slab stride {stride}"
            )
        min_bytes = int(offset) + int(expert_bytes)
        if int(buf.nbytes) < min_bytes:
            raise ValueError(
                f"NVFP4 decode TC {name} requires at least {min_bytes} bytes, "
                f"got {int(buf.nbytes)}"
            )
        return (int(buf.nbytes) - int(offset) - int(expert_bytes)) // int(stride) + 1
    last_byte = int(offset) + (int(num_experts) - 1) * int(stride) + int(expert_bytes)
    if int(buf.nbytes) < last_byte:
        raise ValueError(
            f"NVFP4 decode TC {name} requires at least {last_byte} bytes, "
            f"got {int(buf.nbytes)}"
        )
    return int(num_experts)


def _validate_nvfp4_decode_tc_geometry(
    *,
    k: int,
    inter: int,
    num_experts: int,
    w13_layout: str,
    activation: str = "silu",
) -> None:
    act = str(activation)
    if act not in NVFP4_DECODE_TC_SUPPORTED_ACTIVATIONS:
        raise ValueError(
            "NVFP4 decode TC supports activations "
            f"{sorted(NVFP4_DECODE_TC_SUPPORTED_ACTIVATIONS)}, got {activation!r}"
        )
    valid_layouts = ("w13", "w31") if is_gated_moe_activation(act) else ("w13",)
    if str(w13_layout) not in valid_layouts:
        raise ValueError(
            f"NVFP4 decode TC requires w13_layout in {valid_layouts!r} for "
            f"activation={act!r}, got {w13_layout!r}"
        )
    if not _nvfp4_decode_tc_geometry_supported(
        k=k, inter=inter, w13_layout=w13_layout, activation=act
    ) or not (0 < int(num_experts) <= NVFP4_DECODE_TC_MAX_EXPERTS):
        raise ValueError(
            f"NVFP4 decode TC requires 256 <= k <= {NVFP4_DECODE_TC_MAX_K} "
            f"(k % 256 == 0), inter >= 128 (inter % 128 == 0), and "
            f"0 < num_experts <= {NVFP4_DECODE_TC_MAX_EXPERTS}, "
            f"got k={k}, inter={inter}, num_experts={num_experts}"
        )


def validate_nvfp4_decode_tc_csf_storage(
    buf: torch.Tensor,
    *,
    rows: int,
    columns: int,
    num_experts: int,
    device: torch.device,
    name: str,
    check_header: bool = True,
) -> None:
    """Validate a destination=0 4-bit compact CSF storage buffer for nvfp4_decode_tc.

    When ``check_header`` is True (outside CUDA graph capture), also verifies:

    1. The 8-byte ``value_offset`` header defines a non-negative even delta with
       ``record_count < 2**31`` and both the 2-byte exception position array and
       1-byte exception value array fit within ``buf``.
    2. Every reachable ``(expert, group)`` interval satisfies
       ``0 <= first_rel <= end_rel`` and
       ``origin + end_rel <= record_count < 2**31`` in 64-bit arithmetic, which
       guarantees that the device kernel Uint32 ``origin + prefix`` addition
       cannot wrap and every exception read is strictly in-bounds.

    Callers that pass ``csf_scales_validated=True`` (including across CUDA graph
    capture and replay) must treat validated CSF header and index storage as
    immutable through the final replay; mutating validated storage in place
    requires re-validation and CUDA graph recapture.
    """
    layout = BlockStorageLayout(
        int(rows), int(columns), int(num_experts), "nvfp4", group_records=True
    )
    if (
        buf.dtype != torch.uint8
        or buf.ndim != 1
        or not buf.is_contiguous()
        or buf.device != device
        or int(buf.numel()) < layout.source_records
        or int(buf.data_ptr()) % 16 != 0
    ):
        raise ValueError(
            f"NVFP4 decode TC inline CSF {name} must be a 16-byte aligned "
            f"contiguous uint8 buffer of at least {layout.source_records} bytes on {device}"
        )
    if check_header:
        val_off = int(buf[:8].view(torch.int64).item())
        if (
            val_off < layout.source_records
            or (val_off - layout.source_records) % 2 != 0
        ):
            raise ValueError(
                f"NVFP4 decode TC inline CSF {name} has invalid value_offset={val_off} "
                f"(expected >= {layout.source_records} and even delta)"
            )
        record_count = (val_off - layout.source_records) // 2
        if record_count >= (1 << 31):
            raise ValueError(
                f"NVFP4 decode TC inline CSF {name} has record_count={record_count} "
                "exceeding 2^31 - 1"
            )
        required_bytes = val_off + record_count
        if int(buf.numel()) < required_bytes:
            raise ValueError(
                f"NVFP4 decode TC inline CSF {name} is truncated: buffer has "
                f"{int(buf.numel())} bytes but header requires at least {required_bytes} "
                f"bytes ({record_count} exception records)"
            )
        page_bases = (
            buf[
                layout.page_bases : layout.page_bases
                + int(num_experts) * layout.pages * 4
            ]
            .view(torch.int32)
            .reshape(int(num_experts), layout.pages)
            .to(torch.int64)
            & 0xFFFFFFFF
        )
        offsets = (
            buf[
                layout.offsets : layout.offsets + int(num_experts) * layout.prefixes * 2
            ]
            .view(torch.int16)
            .reshape(int(num_experts), layout.prefixes)
            .to(torch.int64)
            & 0xFFFF
        )
        groups = torch.arange(layout.groups, device=buf.device, dtype=torch.int64)
        group_pages = groups // 32
        prefix_idx = groups + group_pages
        origins = page_bases.index_select(1, group_pages)
        first_rel = offsets.index_select(1, prefix_idx)
        end_rel = offsets.index_select(1, prefix_idx + 1)
        bad_bounds = (
            (first_rel > end_rel) | ((origins + end_rel) > record_count)
        ).any()
        if record_count > 0:
            positions = (
                buf[layout.source_records : val_off].view(torch.int16).to(torch.int32)
                & 0xFFFF
            )
            bad_pos = (positions >= 512).any()
            has_bad_bounds, has_bad_pos = torch.stack((bad_bounds, bad_pos)).tolist()
            if has_bad_bounds:
                raise ValueError(
                    f"NVFP4 decode TC inline CSF {name} has out-of-bounds or "
                    f"non-monotonic group exception bounds (record_count={record_count})"
                )
            if has_bad_pos:
                raise ValueError(
                    f"NVFP4 decode TC inline CSF {name} has out-of-bounds "
                    "exception position (>= 512)"
                )
        elif bool(bad_bounds.item()):
            raise ValueError(
                f"NVFP4 decode TC inline CSF {name} has out-of-bounds or "
                f"non-monotonic group exception bounds (record_count={record_count})"
            )


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        return (0, 0)
    start = int(t.data_ptr())
    if t.is_contiguous():
        nbytes = int(t.numel()) * int(t.element_size())
    else:
        max_elem = sum(
            (size - 1) * stride
            for size, stride in zip(t.shape, t.stride())
            if size > 0 and stride > 0
        )
        nbytes = (max_elem + 1) * int(t.element_size())
    return (start, start + nbytes)


def _tensors_overlap_bytes(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    lhs_start, lhs_end = _tensor_byte_span(lhs)
    rhs_start, rhs_end = _tensor_byte_span(rhs)
    if lhs_start == lhs_end or rhs_start == rhs_end:
        return False
    return lhs_start < rhs_end and rhs_start < lhs_end


def _validate_csf_tensor_pair(
    csf_w1s: torch.Tensor | None,
    csf_w2s: torch.Tensor | None,
) -> bool:
    if (csf_w1s is None) != (csf_w2s is None):
        raise ValueError("csf_w1s and csf_w2s must both be provided or both omitted")
    return csf_w1s is not None


def validate_nvfp4_csf_inline_pair(
    csf_w1s: torch.Tensor | None,
    csf_w2s: torch.Tensor | None,
    *,
    k: int,
    inter: int,
    num_experts: int,
    device: torch.device,
    activation: str = "silu",
    csf_scales_validated: bool = False,
    caller_name: str = "NVFP4 decode TC",
    w1s_name: str = "csf_w1s",
    w2s_name: str = "csf_w2s",
) -> bool:
    """Validate optional paired resident destination=0 NVFP4 CSF scale buffers.

    Returns True when resident CSF planes were provided and validated, and False
    when both planes were omitted.
    """
    if not _validate_csf_tensor_pair(csf_w1s, csf_w2s):
        return False
    assert csf_w1s is not None and csf_w2s is not None
    if not csf_scales_validated and _is_cuda_stream_capturing(device):
        raise ValueError(
            f"{caller_name} inline CSF scales must be validated before CUDA graph capture"
        )
    check_hdr = not csf_scales_validated
    w1_rows = moe_activation_w1_rows(activation, int(inter))
    validate_nvfp4_decode_tc_csf_storage(
        csf_w1s,
        rows=w1_rows,
        columns=int(k) // 16,
        num_experts=int(num_experts),
        device=device,
        name=w1s_name,
        check_header=check_hdr,
    )
    validate_nvfp4_decode_tc_csf_storage(
        csf_w2s,
        rows=int(k),
        columns=int(inter) // 16,
        num_experts=int(num_experts),
        device=device,
        name=w2s_name,
        check_header=check_hdr,
    )
    return True


def validate_nvfp4_decode_tc_csf_plane(
    plane: object,
    *,
    rows: int,
    columns: int,
    num_experts: int,
    device: torch.device,
    name: str,
    check_header: bool = True,
) -> torch.Tensor:
    """Validate CSF plane contract metadata and backing storage for inline decode TC."""
    if (
        getattr(plane, "destination", None) != 0
        or getattr(plane, "native_codes", None) is not True
        or getattr(plane, "group_record_bytes", None) != 3
        or getattr(plane, "sections", None) != 1
        or getattr(plane, "quantization", None) != "nvfp4"
        or getattr(plane, "rows", None) != int(rows)
        or getattr(plane, "columns", None) != int(columns)
        or getattr(plane, "num_experts", None) != int(num_experts)
    ):
        raise ValueError(
            f"nvfp4_decode_tc inline CSF {name} requires destination=0 4-bit "
            "native-code group-record planes matching expert geometry"
        )
    storage = getattr(plane, "storage", None)
    if not isinstance(storage, torch.Tensor):
        raise TypeError(
            f"nvfp4_decode_tc inline CSF {name} plane must expose a Tensor storage"
        )
    validate_nvfp4_decode_tc_csf_storage(
        storage,
        rows=rows,
        columns=columns,
        num_experts=num_experts,
        device=device,
        name=name,
        check_header=check_header,
    )
    return storage


def _restore_nvfp4_decode_tc_bundle(
    kernels,
    max_m: int,
    top_k: int,
    k: int,
    inter: int,
    num_experts: int = 1,
    ids_dtype: torch.dtype | None = None,
    weights_dtype: torch.dtype | None = None,
    w13_layout: str = "w13",
    per_expert_a1: bool = True,
    per_expert_a2: bool = True,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    fast_math: bool = False,
    use_slot_map: bool = False,
    csf_inline_scales: bool = False,
    device_ordinal: int | None = None,
    activation: str = "silu",
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    chunk_groups: int = 1,
    fc1_warps: int | None = None,
) -> "_Nvfp4DecodeTcBundle":
    return _Nvfp4DecodeTcBundle(
        kernels,
        max_m=max_m,
        top_k=top_k,
        k=k,
        inter=inter,
        num_experts=num_experts,
        ids_dtype=ids_dtype,
        weights_dtype=weights_dtype,
        activation=activation,
        w13_layout=w13_layout,
        per_expert_a1=per_expert_a1,
        per_expert_a2=per_expert_a2,
        swiglu_limit=swiglu_limit,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        fast_math=fast_math,
        use_slot_map=use_slot_map,
        csf_inline_scales=csf_inline_scales,
        device_ordinal=device_ordinal,
        chunk_groups=chunk_groups,
        fc1_warps=fc1_warps,
    )


class _Nvfp4DecodeTcBundle(tuple):
    """Compiled 4-kernel NVFP4 decode TC bundle carrying compiled capacity metadata."""

    def __new__(
        cls,
        kernels,
        *,
        max_m: int,
        top_k: int,
        k: int,
        inter: int,
        num_experts: int = 1,
        ids_dtype: torch.dtype | None = None,
        weights_dtype: torch.dtype | None = None,
        activation: str = "silu",
        w13_layout: str = "w13",
        per_expert_a1: bool = True,
        per_expert_a2: bool = True,
        swiglu_limit: float | None = None,
        swiglu_clamp_after_silu: bool = False,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        fast_math: bool = False,
        use_slot_map: bool = False,
        csf_inline_scales: bool = False,
        device_ordinal: int | None = None,
        chunk_groups: int = 1,
        fc1_warps: int | None = None,
    ):
        norm_act, norm_limit, norm_alpha, norm_beta = (
            _normalize_nvfp4_decode_tc_activation_params(
                activation=activation,
                swiglu_limit=swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
            )
        )
        obj = super().__new__(cls, kernels)
        obj.max_m = int(max_m)
        obj.top_k = int(top_k)
        obj.k = int(k)
        obj.inter = int(inter)
        obj.num_experts = int(num_experts)
        obj.ids_dtype = ids_dtype
        obj.weights_dtype = weights_dtype
        obj.activation = norm_act
        obj.w13_layout = str(w13_layout)
        obj.per_expert_a1 = bool(per_expert_a1)
        obj.per_expert_a2 = bool(per_expert_a2)
        obj.swiglu_limit = norm_limit
        obj.swiglu_clamp_after_silu = bool(swiglu_clamp_after_silu)
        obj.swiglu_alpha = norm_alpha
        obj.swiglu_beta = norm_beta
        obj.fast_math = bool(fast_math)
        obj.use_slot_map = bool(use_slot_map)
        obj.csf_inline_scales = bool(csf_inline_scales)
        obj.device_ordinal = None if device_ordinal is None else int(device_ordinal)
        obj.chunk_groups = _validate_chunk_groups(chunk_groups)
        obj.fc1_warps = _validate_fc1_warps(obj.k, fc1_warps)
        return obj

    def __reduce__(self):
        return _restore_nvfp4_decode_tc_bundle, (
            tuple(self),
            self.max_m,
            self.top_k,
            self.k,
            self.inter,
            self.num_experts,
            self.ids_dtype,
            self.weights_dtype,
            self.w13_layout,
            self.per_expert_a1,
            self.per_expert_a2,
            self.swiglu_limit,
            self.swiglu_clamp_after_silu,
            self.fast_math,
            self.use_slot_map,
            self.csf_inline_scales,
            self.device_ordinal,
            self.activation,
            self.swiglu_alpha,
            self.swiglu_beta,
            self.chunk_groups,
            self.fc1_warps,
        )


_COMPILED_CACHE: dict[tuple[object, ...], _Nvfp4DecodeTcBundle] = {}
register_program_cache(_COMPILED_CACHE)


def _validate_nvfp4_decode_tc_routing_dtypes(
    ids_dtype: torch.dtype, weights_dtype: torch.dtype
) -> None:
    if ids_dtype not in (torch.int32, torch.int64):
        raise TypeError(
            f"NVFP4 decode TC requires int32 or int64 topk_ids, got {ids_dtype}"
        )
    if weights_dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(
            f"NVFP4 decode TC requires float32 or bfloat16 topk_weights, got {weights_dtype}"
        )


def _dtype_to_cute(dt: torch.dtype):
    if dt == torch.int32:
        return Int32
    if dt == torch.int64:
        return Int64
    if dt == torch.float32:
        return Float32
    if dt == torch.bfloat16:
        return BFloat16
    raise TypeError(f"unsupported dtype for NVFP4 decode TC MoE: {dt}")


def compile_nvfp4_decode_tc(
    *,
    m: int,
    k: int,
    inter: int,
    top_k: int,
    num_experts: int,
    ids_dtype: torch.dtype = torch.int32,
    weights_dtype: torch.dtype = torch.float32,
    activation: str = "silu",
    w13_layout: str = "w13",
    per_expert_a1: bool = True,
    per_expert_a2: bool = True,
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    fast_math: bool = False,
    use_slot_map: bool = False,
    csf_inline_scales: bool = False,
    device_ordinal: int | None = None,
    chunk_groups: int = 1,
    fc1_warps: int | None = None,
) -> _Nvfp4DecodeTcBundle:
    cg = _validate_chunk_groups(chunk_groups)
    norm_act, lim_key, norm_alpha, norm_beta = (
        _normalize_nvfp4_decode_tc_activation_params(
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    )
    _validate_nvfp4_decode_tc_geometry(
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout=w13_layout,
        activation=norm_act,
    )
    if (
        int(m) < 1
        or int(top_k) < 1
        or int(m) * int(top_k) > NVFP4_DECODE_TC_MAX_ROUTED_ROWS
    ):
        raise ValueError(
            f"NVFP4 decode TC requires 0 < m * top_k <= {NVFP4_DECODE_TC_MAX_ROUTED_ROWS}, "
            f"got m={m}, top_k={top_k}"
        )
    _validate_nvfp4_decode_tc_routing_dtypes(ids_dtype, weights_dtype)
    resolved_fc1_warps = _validate_fc1_warps(k, fc1_warps)
    default_fc1_warps = _select_fc1_warps(int(k))
    fc1_warps_tag = (
        (("fc1_warps", resolved_fc1_warps),)
        if resolved_fc1_warps != default_fc1_warps
        else ()
    )
    dev_idx = (
        torch.cuda.current_device() if device_ordinal is None else int(device_ordinal)
    )
    use_pdl = sm120_consumer_pdl_enabled(torch.device("cuda", dev_idx), default=True)
    w1_rows = moe_activation_w1_rows(norm_act, int(inter))
    act_spec_tail = () if norm_act == "silu" else (norm_act, norm_alpha, norm_beta)
    grp_spec_key = (
        int(m),
        int(k),
        int(inter),
        int(top_k),
        int(num_experts),
        str(ids_dtype),
        str(weights_dtype),
        str(w13_layout),
        bool(per_expert_a1),
        bool(per_expert_a2),
        lim_key,
        bool(swiglu_clamp_after_silu),
        bool(fast_math),
        bool(use_slot_map),
        bool(use_pdl),
        *(("csf_inline_scales",) if csf_inline_scales else ()),
        *(("chunk_groups", cg) if cg != 1 else ()),
        *act_spec_tail,
    )
    spec_key = (*grp_spec_key, *fc1_warps_tag)
    key = (dev_idx, *spec_key)
    cached = None if planning() else _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached
    gmem = cute.AddressSpace.gmem
    c_id = _dtype_to_cute(ids_dtype)
    c_wt = _dtype_to_cute(weights_dtype)
    id_align = 8 if ids_dtype == torch.int64 else 4
    wt_align = 4 if weights_dtype == torch.float32 else 2
    p_id = make_ptr(c_id, 16, gmem, assumed_align=id_align)
    p_wt = make_ptr(c_wt, 16, gmem, assumed_align=wt_align)
    p_i32 = make_ptr(Int32, 16, gmem, assumed_align=4)
    p_f32 = make_ptr(Float32, 16, gmem, assumed_align=4)
    p_u32 = make_ptr(Uint32, 16, gmem, assumed_align=16)
    p_u8 = make_ptr(Uint8, 16, gmem, assumed_align=16)
    p_bf = make_ptr(BFloat16, 16, gmem, assumed_align=16)
    r_max = int(m) * int(top_k)
    u_max = nvfp4_decode_tc_max_chunks(
        m, top_k, num_experts=num_experts, chunk_groups=cg
    )
    with torch.cuda.device(dev_idx):
        st = current_cuda_stream()
        k_grp = b12x_compile(
            Nvfp4DecodeRouteGroupAndZero(
                m,
                k,
                top_k,
                num_experts,
                chunk_groups=cg,
                use_slot_map=use_slot_map,
                use_pdl=use_pdl,
            ),
            p_id,
            p_wt,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_i32,
            p_u32,
            Int32(m),
            Int32(r_max),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.group", 5, grp_spec_key
            ),
        )
        k_qa = b12x_compile(
            Nvfp4DecodeQuantA(
                k,
                u_max,
                chunk_groups=cg,
                per_expert_a1=per_expert_a1,
                fast_math=fast_math,
                use_pdl=use_pdl,
            ),
            p_bf,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u8,
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.quanta",
                3,
                (
                    int(k),
                    u_max,
                    bool(per_expert_a1),
                    bool(fast_math),
                    bool(use_pdl),
                    *(("chunk_groups", cg) if cg != 1 else ()),
                ),
            ),
        )
        k_fc1 = b12x_compile(
            Nvfp4DecodeTcFc1(
                k,
                inter,
                u_max,
                num_experts=num_experts,
                activation=norm_act,
                w13_layout=w13_layout,
                per_expert_a2=per_expert_a2,
                swiglu_limit=lim_key,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=norm_alpha,
                swiglu_beta=norm_beta,
                fast_math=fast_math,
                use_pdl=use_pdl,
                csf_inline_scales=csf_inline_scales,
                chunk_groups=cg,
                warps=resolved_fc1_warps,
            ),
            p_u32,
            p_u32,
            p_u8,
            p_u8,
            p_f32,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u8,
            Int64(0),
            Int64(0),
            Int64(w1_rows * (k // 2)),
            Int64(w1_rows * (k // 16)),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.fc1",
                4,
                (
                    int(k),
                    int(inter),
                    u_max,
                    norm_act,
                    str(w13_layout),
                    bool(per_expert_a2),
                    lim_key,
                    bool(swiglu_clamp_after_silu),
                    norm_alpha,
                    norm_beta,
                    bool(fast_math),
                    bool(use_pdl),
                    *(
                        ("csf_inline_scales", int(num_experts))
                        if csf_inline_scales
                        else ()
                    ),
                    *(("chunk_groups", cg) if cg != 1 else ()),
                    *fc1_warps_tag,
                ),
            ),
        )
        k_fc2 = b12x_compile(
            Nvfp4DecodeTcFc2(
                k,
                inter,
                u_max,
                num_experts=num_experts,
                warps=4,
                use_pdl=use_pdl,
                csf_inline_scales=csf_inline_scales,
                chunk_groups=cg,
            ),
            p_u32,
            p_u32,
            p_u8,
            p_u8,
            p_f32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_f32,
            p_i32,
            p_bf,
            Int64(0),
            Int64(0),
            Int64(k * (inter // 2)),
            Int64(k * (inter // 16)),
            st,
            compile_spec=KernelCompileSpec.from_key(
                "moe.nvfp4_decode_tc.fc2",
                2,
                (
                    int(k),
                    int(inter),
                    u_max,
                    bool(use_pdl),
                    *(
                        ("csf_inline_scales", int(num_experts))
                        if csf_inline_scales
                        else ()
                    ),
                    *(("chunk_groups", cg) if cg != 1 else ()),
                ),
            ),
        )
    bundle = _Nvfp4DecodeTcBundle(
        (k_grp, k_qa, k_fc1, k_fc2),
        max_m=int(m),
        top_k=int(top_k),
        k=int(k),
        inter=int(inter),
        num_experts=int(num_experts),
        ids_dtype=ids_dtype,
        weights_dtype=weights_dtype,
        activation=norm_act,
        w13_layout=str(w13_layout),
        per_expert_a1=bool(per_expert_a1),
        per_expert_a2=bool(per_expert_a2),
        swiglu_limit=lim_key,
        swiglu_clamp_after_silu=bool(swiglu_clamp_after_silu),
        swiglu_alpha=norm_alpha,
        swiglu_beta=norm_beta,
        fast_math=bool(fast_math),
        use_slot_map=bool(use_slot_map),
        csf_inline_scales=bool(csf_inline_scales),
        device_ordinal=dev_idx,
        chunk_groups=cg,
        fc1_warps=resolved_fc1_warps,
    )
    if not planning() and not any(
        isinstance(kernel_fn, DeferredCuTeKernel) for kernel_fn in bundle
    ):
        _COMPILED_CACHE[key] = bundle
    return bundle


def launch_nvfp4_decode_tc(
    *,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_base: torch.Tensor,
    w1s_base: torch.Tensor,
    w2_base: torch.Tensor,
    w2s_base: torch.Tensor,
    w1_alphas: torch.Tensor,
    w2_alphas: torch.Tensor,
    a1_gscale: torch.Tensor,
    a2_gscale: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    activation: str = "silu",
    w13_layout: str = "w13",
    swiglu_limit: float | None = None,
    swiglu_clamp_after_silu: bool = False,
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
    fast_math: bool = False,
    off_w1: int = 0,
    off_w1s: int = 0,
    off_w2: int = 0,
    off_w2s: int = 0,
    w1_expert_stride: int = 0,
    w1s_expert_stride: int = 0,
    w2_expert_stride: int = 0,
    w2s_expert_stride: int = 0,
    active_count: torch.Tensor | None = None,
    active_expert_ids: torch.Tensor | None = None,
    gather_src_slots: torch.Tensor | None = None,
    csf_inline_scales: bool = False,
    csf_scales_validated: bool = False,
    compiled: tuple[object, object, object, object] | None = None,
    max_tokens: int | None = None,
    chunk_groups: int = 1,
    fc1_warps: int | None = None,
) -> torch.Tensor:
    if a.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2 or output.ndim != 2:
        raise ValueError(
            "NVFP4 decode TC requires 2D tensors for a, topk_ids, topk_weights, and output"
        )
    if a.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        raise TypeError(
            f"NVFP4 decode TC requires bfloat16 a and output, "
            f"got a={a.dtype}, output={output.dtype}"
        )
    _validate_nvfp4_decode_tc_routing_dtypes(topk_ids.dtype, topk_weights.dtype)
    if (
        not a.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or not output.is_contiguous()
    ):
        raise ValueError(
            "NVFP4 decode TC requires contiguous a, topk_ids, topk_weights, and output"
        )
    m, k = int(a.shape[0]), int(a.shape[1])
    top_k = int(topk_ids.shape[1])
    if (
        int(topk_ids.shape[0]) != m
        or tuple(topk_weights.shape) != (m, top_k)
        or tuple(output.shape) != (m, k)
    ):
        raise ValueError(
            f"NVFP4 decode TC shape mismatch: a={tuple(a.shape)}, "
            f"topk_ids={tuple(topk_ids.shape)}, topk_weights={tuple(topk_weights.shape)}, "
            f"output={tuple(output.shape)}"
        )
    norm_act, norm_swiglu_limit, norm_swiglu_alpha, norm_swiglu_beta = (
        _normalize_nvfp4_decode_tc_activation_params(
            activation=activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=swiglu_clamp_after_silu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
        )
    )
    _validate_nvfp4_decode_tc_geometry(
        k=k,
        inter=inter,
        num_experts=num_experts,
        w13_layout=w13_layout,
        activation=norm_act,
    )
    for scale_name, scale_t in (
        ("a1_gscale", a1_gscale),
        ("a2_gscale", a2_gscale),
        ("w1_alphas", w1_alphas),
        ("w2_alphas", w2_alphas),
    ):
        if scale_t.dtype != torch.float32:
            raise TypeError(
                f"NVFP4 decode TC requires float32 {scale_name}, got {scale_t.dtype}"
            )
        if (
            not scale_t.is_contiguous()
            or scale_t.device != a.device
            or int(scale_t.data_ptr()) % 4 != 0
        ):
            raise ValueError(
                f"NVFP4 decode TC requires 4-byte aligned contiguous {scale_name} on {a.device}"
            )
    a1_numel = int(a1_gscale.numel())
    a2_numel = int(a2_gscale.numel())
    per_expert_a1 = a1_numel > 1
    per_expert_a2 = a2_numel > 1
    if a1_numel < 1 or (per_expert_a1 and a1_numel < int(num_experts)):
        raise ValueError(
            f"NVFP4 decode TC a1_gscale must have 1 or >= {int(num_experts)} elements, "
            f"got {a1_numel}"
        )
    if a2_numel < 1 or (per_expert_a2 and a2_numel < int(num_experts)):
        raise ValueError(
            f"NVFP4 decode TC a2_gscale must have 1 or >= {int(num_experts)} elements, "
            f"got {a2_numel}"
        )
    if int(w1_alphas.numel()) < int(num_experts) or int(w2_alphas.numel()) < int(
        num_experts
    ):
        raise ValueError(
            f"NVFP4 decode TC w1_alphas/w2_alphas must have >= {int(num_experts)} elements, "
            f"got w1_alphas={int(w1_alphas.numel())}, w2_alphas={int(w2_alphas.numel())}"
        )
    use_slot_map = gather_src_slots is not None
    if compiled is not None:
        if not isinstance(compiled, _Nvfp4DecodeTcBundle):
            raise TypeError(
                "NVFP4 decode TC compiled must be a bundle returned by "
                "compile_nvfp4_decode_tc()"
            )
        compiled_max_m = compiled.max_m
    else:
        compiled_max_m = None
    if compiled_max_m is not None:
        if (
            int(compiled.k) != k
            or int(compiled.inter) != int(inter)
            or int(compiled.top_k) != top_k
        ):
            raise ValueError(
                "NVFP4 decode TC compiled bundle geometry "
                f"(k={compiled.k}, inter={compiled.inter}, top_k={compiled.top_k}) "
                f"does not match invocation (k={k}, inter={inter}, top_k={top_k})"
            )
        if int(compiled.num_experts) != int(num_experts):
            raise ValueError(
                f"NVFP4 decode TC compiled bundle num_experts={compiled.num_experts} "
                f"does not match invocation num_experts={int(num_experts)}"
            )
        cg = _validate_chunk_groups(chunk_groups)
        compiled_cg = int(getattr(compiled, "chunk_groups", 1))
        if compiled_cg != cg:
            raise ValueError(
                f"NVFP4 decode TC compiled bundle chunk_groups={compiled_cg} "
                f"does not match invocation chunk_groups={cg}"
            )
        resolved_fc1_warps = _validate_fc1_warps(k, fc1_warps)
        compiled_fc1_warps = int(
            getattr(compiled, "fc1_warps", _select_fc1_warps(int(k)))
        )
        if compiled_fc1_warps != resolved_fc1_warps:
            invoked_desc = (
                f"None (default={resolved_fc1_warps})"
                if fc1_warps is None
                else str(resolved_fc1_warps)
            )
            raise ValueError(
                f"NVFP4 decode TC compiled bundle fc1_warps={compiled_fc1_warps} "
                f"does not match invocation fc1_warps={invoked_desc}"
            )
        compiled_csf = bool(getattr(compiled, "csf_inline_scales", False))
        if compiled_csf != bool(csf_inline_scales):
            raise ValueError(
                f"NVFP4 decode TC compiled bundle csf_inline_scales={compiled_csf} "
                f"does not match invocation csf_inline_scales={bool(csf_inline_scales)}"
            )
        compiled_layout = getattr(compiled, "w13_layout", None)
        if compiled_layout is not None and str(compiled_layout) != str(w13_layout):
            raise ValueError(
                f"NVFP4 decode TC compiled bundle w13_layout={compiled_layout!r} "
                f"does not match invocation w13_layout={str(w13_layout)!r}"
            )
        if compiled.ids_dtype is not None and compiled.ids_dtype != topk_ids.dtype:
            raise TypeError(
                f"NVFP4 decode TC compiled bundle ids_dtype={compiled.ids_dtype} "
                f"does not match invocation topk_ids.dtype={topk_ids.dtype}"
            )
        if (
            compiled.weights_dtype is not None
            and compiled.weights_dtype != topk_weights.dtype
        ):
            raise TypeError(
                f"NVFP4 decode TC compiled bundle weights_dtype={compiled.weights_dtype} "
                f"does not match invocation topk_weights.dtype={topk_weights.dtype}"
            )
        if int(num_experts) > 1:
            if bool(compiled.per_expert_a1) != per_expert_a1:
                raise ValueError(
                    f"NVFP4 decode TC compiled bundle per_expert_a1={compiled.per_expert_a1} "
                    f"does not match a1_gscale numel={a1_numel}"
                )
            if bool(compiled.per_expert_a2) != per_expert_a2:
                raise ValueError(
                    f"NVFP4 decode TC compiled bundle per_expert_a2={compiled.per_expert_a2} "
                    f"does not match a2_gscale numel={a2_numel}"
                )
        compiled_act = getattr(compiled, "activation", "silu")
        if str(compiled_act) != norm_act:
            raise ValueError(
                f"NVFP4 decode TC compiled bundle activation={compiled_act!r} "
                f"does not match invocation activation={norm_act!r}"
            )
        if compiled.swiglu_limit != norm_swiglu_limit:
            raise ValueError(
                f"NVFP4 decode TC compiled bundle swiglu_limit={compiled.swiglu_limit} "
                f"does not match invocation swiglu_limit={norm_swiglu_limit}"
            )
        if bool(compiled.swiglu_clamp_after_silu) != bool(swiglu_clamp_after_silu):
            raise ValueError(
                "NVFP4 decode TC compiled bundle "
                f"swiglu_clamp_after_silu={compiled.swiglu_clamp_after_silu} "
                f"does not match invocation swiglu_clamp_after_silu={bool(swiglu_clamp_after_silu)}"
            )
        compiled_alpha = float(getattr(compiled, "swiglu_alpha", 1.0))
        if compiled_alpha != norm_swiglu_alpha:
            raise ValueError(
                f"NVFP4 decode TC compiled bundle swiglu_alpha={compiled_alpha} "
                f"does not match invocation swiglu_alpha={norm_swiglu_alpha}"
            )
        compiled_beta = float(getattr(compiled, "swiglu_beta", 0.0))
        if compiled_beta != norm_swiglu_beta:
            raise ValueError(
                f"NVFP4 decode TC compiled bundle swiglu_beta={compiled_beta} "
                f"does not match invocation swiglu_beta={norm_swiglu_beta}"
            )
        if bool(compiled.fast_math) != bool(fast_math):
            raise ValueError(
                f"NVFP4 decode TC compiled bundle fast_math={compiled.fast_math} "
                f"does not match invocation fast_math={bool(fast_math)}"
            )
        if bool(compiled.use_slot_map) != bool(use_slot_map):
            raise ValueError(
                f"NVFP4 decode TC compiled bundle use_slot_map={compiled.use_slot_map} "
                f"does not match invocation use_slot_map={bool(use_slot_map)}"
            )
        if (
            compiled.device_ordinal is not None
            and a.device.type == "cuda"
            and int(compiled.device_ordinal) != int(a.device.index)
        ):
            raise ValueError(
                f"NVFP4 decode TC compiled bundle device_ordinal={compiled.device_ordinal} "
                f"does not match invocation device {a.device}"
            )
        if max_tokens is not None and int(max_tokens) != int(compiled_max_m):
            raise ValueError(
                f"NVFP4 decode TC max_tokens={int(max_tokens)} does not match "
                f"compiled capacity {int(compiled_max_m)}"
            )
        plan_m = int(compiled_max_m)
    elif max_tokens is not None:
        plan_m = int(max_tokens)
    else:
        plan_m = m
    cg = _validate_chunk_groups(chunk_groups)
    if m == 0:
        if plan_m > 0:
            _, req_bytes = nvfp4_decode_tc_scratch_layout(
                plan_m, k, inter, top_k, chunk_groups=cg, num_experts=num_experts
            )
            if not scratch.is_contiguous() or int(scratch.data_ptr()) % 16 != 0:
                raise ValueError(
                    "NVFP4 decode TC scratch must be 16-byte aligned and contiguous"
                )
            if scratch.nbytes < req_bytes:
                raise ValueError(
                    f"NVFP4 decode TC scratch requires {req_bytes} bytes, got {scratch.nbytes}"
                )
        return output
    if plan_m < 1 or m > plan_m:
        raise ValueError(
            f"NVFP4 decode TC runtime tokens {m} exceeds planned capacity {plan_m}"
        )
    if top_k < 1 or int(plan_m) * top_k > NVFP4_DECODE_TC_MAX_ROUTED_ROWS:
        raise ValueError(
            f"NVFP4 decode TC requires 0 < plan_m * top_k <= {NVFP4_DECODE_TC_MAX_ROUTED_ROWS}, "
            f"got plan_m={plan_m}, top_k={top_k}"
        )
    if int(a.data_ptr()) % 16 != 0:
        raise ValueError("NVFP4 decode TC requires 16-byte aligned a")
    if int(output.data_ptr()) % 4 != 0:
        raise ValueError("NVFP4 decode TC requires 4-byte aligned output")
    if not scratch.is_contiguous() or int(scratch.data_ptr()) % 16 != 0:
        raise ValueError(
            "NVFP4 decode TC scratch must be 16-byte aligned and contiguous"
        )
    device_ctx = (
        torch.cuda.device(a.device) if a.device.type == "cuda" else nullcontext()
    )
    with device_ctx:
        if csf_inline_scales:
            if use_slot_map and any(
                _tensors_overlap_bytes(s_buf, w_buf)
                for s_buf in (w1s_base, w2s_base)
                for w_buf in (w1_base, w2_base)
            ):
                raise ValueError(
                    "NVFP4 decode TC direct-pool inline CSF scales require dedicated "
                    "CSF scale planes separate from weight slab storage"
                )
            if off_w1s != 0 or off_w2s != 0:
                raise ValueError(
                    "NVFP4 decode TC inline CSF scales require zero scale base offsets"
                )
            validate_nvfp4_csf_inline_pair(
                w1s_base,
                w2s_base,
                k=k,
                inter=int(inter),
                num_experts=int(num_experts),
                device=a.device,
                activation=norm_act,
                csf_scales_validated=bool(csf_scales_validated),
                caller_name="NVFP4 decode TC",
                w1s_name="w1s_base",
                w2s_name="w2s_base",
            )
        w1_rows = moe_activation_w1_rows(norm_act, int(inter))
        w1_expert_bytes = w1_rows * (k // 2)
        w2_expert_bytes = k * (int(inter) // 2)
        eff_w1_stride = (
            w1_expert_bytes if w1_expert_stride == 0 else int(w1_expert_stride)
        )
        eff_w2_stride = (
            w2_expert_bytes if w2_expert_stride == 0 else int(w2_expert_stride)
        )
        _validate_nvfp4_decode_tc_expert_buffer(
            w1_base,
            name="w1_base",
            offset=int(off_w1),
            stride=eff_w1_stride,
            expert_bytes=w1_expert_bytes,
            num_experts=int(num_experts),
            use_slot_map=use_slot_map,
            align_bytes=32,
        )
        _validate_nvfp4_decode_tc_expert_buffer(
            w2_base,
            name="w2_base",
            offset=int(off_w2),
            stride=eff_w2_stride,
            expert_bytes=w2_expert_bytes,
            num_experts=int(num_experts),
            use_slot_map=use_slot_map,
            align_bytes=32,
        )
        if not csf_inline_scales:
            w1s_expert_bytes = w1_rows * (k // 16)
            w2s_expert_bytes = k * (int(inter) // 16)
            eff_w1s_stride = (
                int(w1s_base.nbytes) // int(num_experts)
                if w1s_expert_stride == 0
                else int(w1s_expert_stride)
            )
            eff_w2s_stride = (
                int(w2s_base.nbytes) // int(num_experts)
                if w2s_expert_stride == 0
                else int(w2s_expert_stride)
            )
            _validate_nvfp4_decode_tc_expert_buffer(
                w1s_base,
                name="w1s_base",
                offset=int(off_w1s),
                stride=eff_w1s_stride,
                expert_bytes=w1s_expert_bytes,
                num_experts=int(num_experts),
                use_slot_map=use_slot_map,
                align_bytes=16,
            )
            _validate_nvfp4_decode_tc_expert_buffer(
                w2s_base,
                name="w2s_base",
                offset=int(off_w2s),
                stride=eff_w2s_stride,
                expert_bytes=w2s_expert_bytes,
                num_experts=int(num_experts),
                use_slot_map=use_slot_map,
                align_bytes=16,
            )
        if use_slot_map:
            for sm_name, sm_t in (
                ("active_count", active_count),
                ("active_expert_ids", active_expert_ids),
                ("gather_src_slots", gather_src_slots),
            ):
                if sm_t is None:
                    raise ValueError(
                        f"NVFP4 decode TC slot-map mode requires {sm_name}"
                    )
                if sm_t.dtype != torch.int32:
                    raise TypeError(
                        f"NVFP4 decode TC requires int32 {sm_name}, got {sm_t.dtype}"
                    )
                if not sm_t.is_contiguous() or int(sm_t.data_ptr()) % 4 != 0:
                    raise ValueError(
                        f"NVFP4 decode TC requires 4-byte aligned contiguous {sm_name}"
                    )
            if int(active_count.numel()) < 1:
                raise ValueError("NVFP4 decode TC active_count must be nonempty")
        if a.device.type != "cuda":
            raise ValueError(
                f"NVFP4 decode TC requires CUDA tensors, got a.device={a.device}"
            )
        for op_name, op_t in (
            ("topk_ids", topk_ids),
            ("topk_weights", topk_weights),
            ("output", output),
            ("w1_base", w1_base),
            ("w1s_base", w1s_base),
            ("w2_base", w2_base),
            ("w2s_base", w2s_base),
            ("scratch", scratch),
            ("active_count", active_count),
            ("active_expert_ids", active_expert_ids),
            ("gather_src_slots", gather_src_slots),
        ):
            if op_t is not None and op_t.device != a.device:
                raise ValueError(
                    f"NVFP4 decode TC requires {op_name} on {a.device}, got {op_t.device}"
                )
        if compiled is None:
            compiled = compile_nvfp4_decode_tc(
                m=plan_m,
                k=k,
                inter=inter,
                top_k=top_k,
                num_experts=num_experts,
                ids_dtype=topk_ids.dtype,
                weights_dtype=topk_weights.dtype,
                activation=norm_act,
                w13_layout=w13_layout,
                per_expert_a1=per_expert_a1,
                per_expert_a2=per_expert_a2,
                swiglu_limit=norm_swiglu_limit,
                swiglu_clamp_after_silu=swiglu_clamp_after_silu,
                swiglu_alpha=norm_swiglu_alpha,
                swiglu_beta=norm_swiglu_beta,
                fast_math=fast_math,
                use_slot_map=use_slot_map,
                csf_inline_scales=csf_inline_scales,
                device_ordinal=a.device.index,
                chunk_groups=cg,
                fc1_warps=fc1_warps,
            )
        k_grp, k_qa, k_fc1, k_fc2 = compiled
        layout, req_bytes = nvfp4_decode_tc_scratch_layout(
            plan_m, k, inter, top_k, chunk_groups=cg, num_experts=num_experts
        )
        if scratch.nbytes < req_bytes:
            raise ValueError(
                f"NVFP4 decode TC scratch requires {req_bytes} bytes, got {scratch.nbytes}"
            )
        sb = int(scratch.data_ptr())
        gmem = cute.AddressSpace.gmem
        c_id = _dtype_to_cute(topk_ids.dtype)
        c_wt = _dtype_to_cute(topk_weights.dtype)
        id_align = 8 if topk_ids.dtype == torch.int64 else 4
        wt_align = 4 if topk_weights.dtype == torch.float32 else 2

        u_expert_p = make_ptr(Int32, sb + layout["u_expert"][0], gmem, assumed_align=16)
        u_slot_p = make_ptr(Int32, sb + layout["u_slot"][0], gmem, assumed_align=16)
        u_count_p = make_ptr(Int32, sb + layout["u_count"][0], gmem, assumed_align=16)
        u_num_p = make_ptr(Int32, sb + layout["u_num"][0], gmem, assumed_align=16)
        u_tok_p = make_ptr(Int32, sb + layout["u_tok"][0], gmem, assumed_align=16)
        u_wt_p = make_ptr(Float32, sb + layout["u_wt"][0], gmem, assumed_align=16)
        a_fp4_u8 = make_ptr(Uint8, sb + layout["a_fp4"][0], gmem, assumed_align=16)
        a_fp4_u32 = make_ptr(Uint32, sb + layout["a_fp4"][0], gmem, assumed_align=16)
        a_sf_u8 = make_ptr(Uint8, sb + layout["a_sf"][0], gmem, assumed_align=16)
        a_sf_u32 = make_ptr(Uint32, sb + layout["a_sf"][0], gmem, assumed_align=16)
        inter_fp4_u8 = make_ptr(
            Uint8, sb + layout["inter_fp4"][0], gmem, assumed_align=16
        )
        inter_fp4_u32 = make_ptr(
            Uint32, sb + layout["inter_fp4"][0], gmem, assumed_align=16
        )
        inter_sf_u8 = make_ptr(
            Uint8, sb + layout["inter_sf"][0], gmem, assumed_align=16
        )
        inter_sf_u32 = make_ptr(
            Uint32, sb + layout["inter_sf"][0], gmem, assumed_align=16
        )

        dummy_i32 = u_num_p
        ac_p = (
            make_ptr(Int32, active_count.data_ptr(), gmem, assumed_align=4)
            if active_count is not None
            else dummy_i32
        )
        ae_p = (
            make_ptr(Int32, active_expert_ids.data_ptr(), gmem, assumed_align=4)
            if active_expert_ids is not None
            else dummy_i32
        )
        sm_p = (
            make_ptr(Int32, gather_src_slots.data_ptr(), gmem, assumed_align=4)
            if gather_src_slots is not None
            else dummy_i32
        )

        if w1_expert_stride == 0:
            w1_expert_stride = w1_rows * (k // 2)
        if csf_inline_scales:
            w1s_expert_stride = 0
            w2s_expert_stride = 0
        else:
            if w1s_expert_stride == 0:
                w1s_expert_stride = int(w1s_base.nbytes) // num_experts
            if w2s_expert_stride == 0:
                w2s_expert_stride = int(w2s_base.nbytes) // num_experts
        if w2_expert_stride == 0:
            w2_expert_stride = k * (inter // 2)

        st = current_cuda_stream()
        run_compiled(
            k_grp,
            (
                make_ptr(c_id, topk_ids.data_ptr(), gmem, assumed_align=id_align),
                make_ptr(c_wt, topk_weights.data_ptr(), gmem, assumed_align=wt_align),
                ac_p,
                ae_p,
                sm_p,
                u_expert_p,
                u_slot_p,
                u_count_p,
                u_tok_p,
                u_wt_p,
                u_num_p,
                make_ptr(Uint32, output.data_ptr(), gmem, assumed_align=4),
                Int32(m),
                Int32(m * top_k),
                st,
            ),
        )
        run_compiled(
            k_qa,
            (
                make_ptr(BFloat16, a.data_ptr(), gmem, assumed_align=16),
                make_ptr(Float32, a1_gscale.data_ptr(), gmem, assumed_align=4),
                u_expert_p,
                u_count_p,
                u_tok_p,
                u_num_p,
                a_fp4_u8,
                a_sf_u8,
                st,
            ),
        )
        run_compiled(
            k_fc1,
            (
                a_fp4_u32,
                a_sf_u32,
                make_ptr(Uint8, w1_base.data_ptr(), gmem, assumed_align=16),
                make_ptr(Uint8, w1s_base.data_ptr(), gmem, assumed_align=16),
                make_ptr(Float32, w1_alphas.data_ptr(), gmem, assumed_align=4),
                make_ptr(Float32, a2_gscale.data_ptr(), gmem, assumed_align=4),
                u_expert_p,
                u_slot_p,
                u_count_p,
                u_num_p,
                inter_fp4_u8,
                inter_sf_u8,
                Int64(off_w1),
                Int64(off_w1s),
                Int64(w1_expert_stride),
                Int64(w1s_expert_stride),
                st,
            ),
        )
        run_compiled(
            k_fc2,
            (
                inter_fp4_u32,
                inter_sf_u32,
                make_ptr(Uint8, w2_base.data_ptr(), gmem, assumed_align=16),
                make_ptr(Uint8, w2s_base.data_ptr(), gmem, assumed_align=16),
                make_ptr(Float32, w2_alphas.data_ptr(), gmem, assumed_align=4),
                u_expert_p,
                u_slot_p,
                u_count_p,
                u_tok_p,
                u_wt_p,
                u_num_p,
                make_ptr(BFloat16, output.data_ptr(), gmem, assumed_align=4),
                Int64(off_w2),
                Int64(off_w2s),
                Int64(w2_expert_stride),
                Int64(w2s_expert_stride),
                st,
            ),
        )
    return output


@torch.library.custom_op(
    "b12x::nvfp4_decode_tc_direct_pool",
    mutates_args=("scratch", "output"),
)
def nvfp4_decode_tc_direct_pool(
    a: torch.Tensor,
    local_ids: torch.Tensor,
    local_weights: torch.Tensor,
    device_pool: torch.Tensor,
    active_count: torch.Tensor,
    active_expert_ids: torch.Tensor,
    gather_src_slots: torch.Tensor,
    a1_gscale: torch.Tensor,
    w1_alphas: torch.Tensor,
    a2_gscale: torch.Tensor,
    w2_alphas: torch.Tensor,
    scratch: torch.Tensor,
    output: torch.Tensor,
    num_experts: int,
    inter: int,
    slab_bytes: int,
    off_w1: int,
    off_w2: int,
    off_w1s: int,
    off_w2s: int,
    w13_layout: str,
    swiglu_limit: float,
    swiglu_clamp_after_silu: bool,
    fast_math: bool = True,
    csf_w1s: torch.Tensor | None = None,
    csf_w2s: torch.Tensor | None = None,
    csf_scales_validated: bool = False,
    activation: str = "silu",
    swiglu_alpha: float | None = None,
    swiglu_beta: float | None = None,
) -> None:
    """Legacy un-planned direct-pool custom op (deprecated).

    Prefer ``b12x.moe.fused_moe.plan_nvfp4_decode_tc_direct_pool`` with
    ``b12x::prepared_nvfp4_decode_tc_direct_pool`` so kernel compilation stays
    inside ``PreparationSession`` instead of lazily compiling on invocation.

    When resident destination=0 CSF scale planes ``csf_w1s`` and ``csf_w2s``
    are supplied, slab scale offsets ``off_w1s`` and ``off_w2s`` are ignored.
    ``csf_scales_validated`` defaults to False (fail-closed outside and during
    CUDA graph capture); callers that pre-validate immutable CSF buffers once
    before capture/hot decode may pass ``csf_scales_validated=True``.
    """
    use_csf = _validate_csf_tensor_pair(csf_w1s, csf_w2s)
    lim = (
        None
        if (
            str(activation) != SWIGLUOAI_UNINTERLEAVE
            and math.isfinite(float(swiglu_limit))
            and float(swiglu_limit) >= 1.0e30
        )
        else float(swiglu_limit)
    )
    launch_nvfp4_decode_tc(
        a=a,
        topk_ids=local_ids,
        topk_weights=local_weights,
        w1_base=device_pool,
        w1s_base=csf_w1s if use_csf else device_pool,
        w2_base=device_pool,
        w2s_base=csf_w2s if use_csf else device_pool,
        w1_alphas=w1_alphas,
        w2_alphas=w2_alphas,
        a1_gscale=a1_gscale,
        a2_gscale=a2_gscale,
        scratch=scratch,
        output=output,
        num_experts=int(num_experts),
        inter=int(inter),
        activation=activation,
        w13_layout=w13_layout,
        swiglu_limit=lim,
        swiglu_clamp_after_silu=swiglu_clamp_after_silu,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        fast_math=bool(fast_math),
        off_w1=int(off_w1),
        off_w1s=0 if use_csf else int(off_w1s),
        off_w2=int(off_w2),
        off_w2s=0 if use_csf else int(off_w2s),
        w1_expert_stride=int(slab_bytes),
        w1s_expert_stride=0 if use_csf else int(slab_bytes),
        w2_expert_stride=int(slab_bytes),
        w2s_expert_stride=0 if use_csf else int(slab_bytes),
        active_count=active_count,
        active_expert_ids=active_expert_ids,
        gather_src_slots=gather_src_slots,
        csf_inline_scales=use_csf,
        csf_scales_validated=bool(csf_scales_validated),
    )


@nvfp4_decode_tc_direct_pool.register_fake
def _fake_nvfp4_decode_tc_direct_pool(
    a,
    local_ids,
    local_weights,
    device_pool,
    active_count,
    active_expert_ids,
    gather_src_slots,
    a1_gscale,
    w1_alphas,
    a2_gscale,
    w2_alphas,
    scratch,
    output,
    num_experts,
    inter,
    slab_bytes,
    off_w1,
    off_w2,
    off_w1s,
    off_w2s,
    w13_layout,
    swiglu_limit,
    swiglu_clamp_after_silu,
    fast_math=True,
    csf_w1s=None,
    csf_w2s=None,
    csf_scales_validated=False,
    activation="silu",
    swiglu_alpha=None,
    swiglu_beta=None,
):
    pass
