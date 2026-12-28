# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CuTeDSL SM120/SM121 kernels for IsoCast v3 paged KV attention.

Ported from ``repne/isocast`` (commit ``4ffdb4a``, Apache-2.0) into ``b12x`` with
all workspace ownership, compilation caching, device scoping, and split-K/tiling
selection managed by :mod:`b12x.attention.isocast._preparation` and
:mod:`b12x.attention.isocast._tuning`.
"""

from __future__ import annotations

import math
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

PAGE_CELLS = 16
PAGE_TOKENS = 512
CELL_TOKENS = 32

# Frozen KERNEL_ABI.md v3 codebook & striping constants.
S_ACC = 16
FP8_2B_PALETTE = 0x4234B4C2  # {-2.5, -0.75, +0.75, +2.5} in FP8 E4M3
ALPHA_2B = 1.6553
COARSE_EDGE = 0.981599  # Exact 4-level N(0,1) Lloyd-Max threshold
INV_ALPHA_2 = 1.0 / ALPHA_2B
K_MSB_FP8_LUT = FP8_2B_PALETTE
K4_LUT_LO = 0x36312B1F  # {0.1171875, 0.34375, 0.5625, 0.875}
K4_LUT_HI = 0x43403C39  # {1.125, 1.50, 2.00, 2.75}
V4_LUT_LO = 0x37322C20  # {0.125, 0.375, 0.625, 0.9375}
V4_LUT_HI = 0x43403D3A  # {1.25, 1.625, 2.00, 2.75}
LOG2_E = 1.4426950408889634
LN_2 = 0.6931471805599453


def default_align(ctype) -> int:
    if ctype is Uint8:
        return 16
    if ctype in (BFloat16, Float16, Uint16):
        return 2
    if ctype in (Float32, Int32, Uint32):
        return 4
    if ctype is Int64:
        return 8
    return 16


def compile_ptr(ctype, *, align: int | None = None):
    """Return an aligned opaque global-memory pointer for offline/AOT CuTe compilation."""
    resolved_align = default_align(ctype) if align is None else int(align)
    return make_ptr(
        ctype,
        16,
        cutlass.AddressSpace.gmem,
        assumed_align=resolved_align,
    )


def tensor_ptr(tensor, ctype, *, align: int | None = None):
    """Return a typed CuTe global-memory pointer for a live CUDA tensor."""
    resolved_align = default_align(ctype) if align is None else int(align)
    return make_ptr(
        ctype,
        tensor.data_ptr(),
        cutlass.AddressSpace.gmem,
        assumed_align=resolved_align,
    )


@dsl_user_op
def smem_ptr_to_u32(ptr: cute.Pointer, *, loc=None, ip=None) -> Int32:
    """Convert an address-space-3 shared-memory pointer to a 32-bit byte offset."""
    return Int32(llvm.ptrtoint(T.i32(), ptr.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def atomic_add_global_u64(addr: Int64, val: Int64, *, loc=None, ip=None) -> Int64:
    """Global 64-bit atomic add (relaxed device scope). Returns old value."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.u64 $0, [$1], $2;",
            "=l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def red_add_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    """No-return global fp32 add reduction."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "red.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_u32(addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_v2_u32(smem_addr: Int32, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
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
def st_shared_v2_u32(
    smem_addr: Int32, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        T.i32(),
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0;",
        "=r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_shared_v4_f32(
    addr: Int32, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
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
def st_shared_f16_from_f32(addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 tmp; cvt.rn.f16.f32 tmp, $1; st.shared.b16 [$0], tmp; }",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v4_f32(
    addr: Int32,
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
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_f32(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u32(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cs_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cs.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_v2_u32(base_ptr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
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
def ld_global_v4_f32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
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
def ld_global_v4_u32(
    base_ptr: Int64, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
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
def st_global_f32(base_ptr: Int64, value: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u16(base_ptr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u32(base_ptr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_cs_u32(base_ptr: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    """Streaming evict-first 32-bit global store (preserves L2 residency for ws_meta)."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v2_u32(
    base_ptr: Int64, v0: Uint32, v1: Uint32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v4_f32(
    base_ptr: Int64,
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
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def u32_as_f32(value: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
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
def fp8_e4m3_to_f32(fp8_val: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(fp8_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 source, low, high;
                .reg .b32 pair;
                cvt.u16.u32 source, $1;
                cvt.rn.f16x2.e4m3x2 pair, source;
                mov.b32 {low, high}, pair;
                cvt.f32.f16 $0, low;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32_to_bf16_bits(x: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.u32.u16 $0, t; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fabs_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fmin_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "min.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ex2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f16_mma_m16n8k16_f32(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(d0).ir_value(loc=loc, ip=ip),
            Float32(d1).ir_value(loc=loc, ip=ip),
            Float32(d2).ir_value(loc=loc, ip=ip),
            Float32(d3).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {$0, $1, $2, $3},
        {$4, $5, $6, $7},
        {$8, $9},
        {$10, $11, $12, $13};
        """,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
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
def byte_perm(a: Uint32, b: Uint32, selector: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Int32(selector).ir_value(loc=loc, ip=ip),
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
def fp8x4_e4m3_to_half2x2(
    packed: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 e01, e23;
            mov.b32 {e01, e23}, $2;
            cvt.rn.f16x2.e4m3x2 $0, e01;
            cvt.rn.f16x2.e4m3x2 $1, e23;
        }
        """,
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
def pack_f32x2_to_half2(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(x0).ir_value(loc=loc, ip=ip),
                Float32(x1).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_half2_to_f32x2(
    packed: Uint32, *, loc=None, ip=None
) -> Tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even fused multiply-add (a * b + c)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cs_u16_zext(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Streaming 16-bit load zero-extended to u32 (has_side_effects=True)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 v; ld.global.cs.u16 v, [$1]; cvt.u32.u16 $0, v; }",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u16_zext(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Coherent 16-bit load zero-extended to u32 (has_side_effects=True)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 v; ld.global.u16 v, [$1]; cvt.u32.u16 $0, v; }",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_cs_v2_u32(addr: Int64, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """Streaming 64-bit load (2 x u32, has_side_effects=True)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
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
def ld_global_v2_f32(addr: Int64, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Coherent 64-bit load (2 x f32, has_side_effects=True)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_global_nc_f32_safe(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Non-coherent cached f32 load with has_side_effects=True (safe under bounds guards)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_v4_f32_safe(
    addr: Int64, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Non-coherent cached 128-bit float4 load with has_side_effects=True."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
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
def bfloat2_to_float2(bf2: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Exact bit-shift BF16x2 -> FP32x2 unpack (zero redundant mul.f32)."""
    res = llvm.inline_asm(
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
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def store_bf16x2_rn(
    addr: Int64, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    """Non-saturating IEEE RN FP32x2 -> BF16x2 global store (bit-exact to __floats2bfloat162_rn)."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 packed; cvt.rn.bf16x2.f32 packed, $2, $1; st.global.b32 [$0], packed; }",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lg2_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sqrt_rn_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE round-to-nearest-even sqrtf (matches CUDA C++ sqrtf)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_u32_rn(a: Float32, *, loc=None, ip=None) -> Uint32:
    """Round float32 to nearest-even uint32 (matches __float2uint_rn)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "cvt.rni.u32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_f16_bits(a: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert float32 to IEEE FP16 (RN) and return raw 16 bits zero-extended to u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f16_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert low 16 bits of u32 (IEEE FP16) to float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.u16.u32 h, $1; cvt.f32.f16 $0, h; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def is_finite_f32(a: Float32, *, loc=None, ip=None) -> Int32:
    """Returns 1 iff a is finite (not Inf and not NaN), else 0."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; testp.finite.f32 p, $1; selp.s32 $0, 1, 0, p; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ptx_trap(*, loc=None, ip=None) -> None:
    """PTX trap instruction (matches CUDA __trap())."""
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ============================================================================
# Shared @cute.jit Building Blocks
# ============================================================================


@cute.jit
def exp_fast_f32(x: Float32) -> Float32:
    return ex2_approx_ftz(x * Float32(LOG2_E))


@cute.jit
def log_fast_f32(x: Float32) -> Float32:
    return lg2_approx_ftz(x) * Float32(LN_2)


@cute.jit
def bf16_bits_to_f32(bits: Uint32) -> Float32:
    return u32_as_f32((bits & Uint32(0xFFFF)) << Uint32(16))


@cute.jit
def warp_sum_f32(v: Float32) -> Float32:
    for sh in cutlass.range_constexpr(5):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=16 >> sh)
    return v


@cute.jit
def warp_max_f32(v: Float32) -> Float32:
    for sh in cutlass.range_constexpr(5):
        v = fmax_f32(v, cute.arch.shuffle_sync_bfly(v, offset=16 >> sh))
    return v


@cute.jit
def warp_fwht_h64(v0: Float32, v1: Float32, lane: Int32) -> Tuple[Float32, Float32]:
    """Exact normalized 64-point Walsh-Hadamard butterfly across one warp (matches IsoQuant & CUDA v3)."""
    a = v0 + v1
    b = v0 - v1
    v0 = a
    v1 = b
    for sh in cutlass.range_constexpr(5):
        off = 1 << sh
        o0 = cute.arch.shuffle_sync_bfly(v0, offset=off)
        o1 = cute.arch.shuffle_sync_bfly(v1, offset=off)
        hi = (lane & Int32(off)) != Int32(0)
        v0 = (o0 - v0) if hi else (v0 + o0)
        v1 = (o1 - v1) if hi else (v1 + o1)
    return v0 * Float32(0.125), v1 * Float32(0.125)


@cute.jit
def warp_transform_fwd_to_smem(
    x_raw_addr: Int64,
    signs_addr: Int64,
    s_mult_addr: Int64,
    has_smult: Int32,
    stride_m: Int32,
    scale_out: Float32,
    out_sm,
    out_sm_off: Int32,
    lane: Int32,
    D_val: cutlass.Constexpr,
) -> Float32:
    """Warp-level forward transform ((x * s_mult) Pi) W -> SMEM float32; returns warp-reduced ||y||_2^2."""
    M_BLKS = D_val // 64
    sm_addr = s_mult_addr if (has_smult != Int32(0)) else signs_addr
    n2 = Float32(0.0)
    if cutlass.const_expr(M_BLKS == 1):
        idx = lane
        x_u32 = ld_global_u32(x_raw_addr + idx.to(Int64) * Int64(4))
        v0, v1 = bfloat2_to_float2(x_u32)
        s0, s1 = ld_global_v2_f32(sm_addr + idx.to(Int64) * Int64(8))
        v0 = v0 * s0
        v1 = v1 * s1
        v0, v1 = warp_fwht_h64(v0, v1, lane)
        v0 = v0 * scale_out
        v1 = v1 * scale_out
        out_sm[out_sm_off + Int32(2) * idx] = v0
        out_sm[out_sm_off + Int32(2) * idx + Int32(1)] = v1
        n2 = n2 + fma_rn_f32(v1, v1, v0 * v0)
    else:
        if stride_m <= Int32(1):
            for b in cutlass.range_constexpr(M_BLKS):
                idx = Int32(b * 32) + lane
                x_u32 = ld_global_u32(x_raw_addr + idx.to(Int64) * Int64(4))
                v0, v1 = bfloat2_to_float2(x_u32)
                s0, s1 = ld_global_v2_f32(sm_addr + idx.to(Int64) * Int64(8))
                v0 = v0 * s0
                v1 = v1 * s1
                v0, v1 = warp_fwht_h64(v0, v1, lane)
                v0 = v0 * scale_out
                v1 = v1 * scale_out
                out_sm[out_sm_off + Int32(2) * idx] = v0
                out_sm[out_sm_off + Int32(2) * idx + Int32(1)] = v1
                n2 = n2 + fma_rn_f32(v1, v1, v0 * v0)
        else:
            for b in cutlass.range_constexpr(M_BLKS):
                k0 = Int32(2) * lane
                k1 = k0 + Int32(1)
                j_out0 = Int32(b * 64) + k0
                j_out1 = j_out0 + Int32(1)
                j_in0 = k0 * stride_m + Int32(b)
                j_in1 = k1 * stride_m + Int32(b)
                x0 = bf16_bits_to_f32(
                    ld_global_u16_zext(x_raw_addr + j_in0.to(Int64) * Int64(2))
                )
                x1 = bf16_bits_to_f32(
                    ld_global_u16_zext(x_raw_addr + j_in1.to(Int64) * Int64(2))
                )
                s0 = ld_global_f32(sm_addr + j_out0.to(Int64) * Int64(4))
                s1 = ld_global_f32(sm_addr + j_out1.to(Int64) * Int64(4))
                v0, v1 = warp_fwht_h64(x0 * s0, x1 * s1, lane)
                v0 = v0 * scale_out
                v1 = v1 * scale_out
                out_sm[out_sm_off + j_out0] = v0
                out_sm[out_sm_off + j_out1] = v1
                n2 = n2 + fma_rn_f32(v1, v1, v0 * v0)
    return warp_sum_f32(n2)


@cute.jit
def warp_transform_fwd_to_gmem_bf16(
    x_raw_addr: Int64,
    signs_addr: Int64,
    s_mult_addr: Int64,
    has_smult: Int32,
    stride_m: Int32,
    out_bf16_addr: Int64,
    lane: Int32,
    D_val: cutlass.Constexpr,
) -> None:
    """Warp-level forward transform ((x * s_mult) Pi) W -> GMEM BF16."""
    M_BLKS = D_val // 64
    sm_addr = s_mult_addr if (has_smult != Int32(0)) else signs_addr
    if cutlass.const_expr(M_BLKS == 1):
        idx = lane
        x_u32 = ld_global_u32(x_raw_addr + idx.to(Int64) * Int64(4))
        v0, v1 = bfloat2_to_float2(x_u32)
        s0, s1 = ld_global_v2_f32(sm_addr + idx.to(Int64) * Int64(8))
        v0, v1 = warp_fwht_h64(v0 * s0, v1 * s1, lane)
        store_bf16x2_rn(out_bf16_addr + idx.to(Int64) * Int64(4), v0, v1)
    else:
        if stride_m <= Int32(1):
            for b in cutlass.range_constexpr(M_BLKS):
                idx = Int32(b * 32) + lane
                x_u32 = ld_global_u32(x_raw_addr + idx.to(Int64) * Int64(4))
                v0, v1 = bfloat2_to_float2(x_u32)
                s0, s1 = ld_global_v2_f32(sm_addr + idx.to(Int64) * Int64(8))
                v0, v1 = warp_fwht_h64(v0 * s0, v1 * s1, lane)
                store_bf16x2_rn(out_bf16_addr + idx.to(Int64) * Int64(4), v0, v1)
        else:
            for b in cutlass.range_constexpr(M_BLKS):
                k0 = Int32(2) * lane
                k1 = k0 + Int32(1)
                j_out0 = Int32(b * 64) + k0
                j_out1 = j_out0 + Int32(1)
                j_in0 = k0 * stride_m + Int32(b)
                j_in1 = k1 * stride_m + Int32(b)
                x0 = bf16_bits_to_f32(
                    ld_global_u16_zext(x_raw_addr + j_in0.to(Int64) * Int64(2))
                )
                x1 = bf16_bits_to_f32(
                    ld_global_u16_zext(x_raw_addr + j_in1.to(Int64) * Int64(2))
                )
                s0 = ld_global_f32(sm_addr + j_out0.to(Int64) * Int64(4))
                s1 = ld_global_f32(sm_addr + j_out1.to(Int64) * Int64(4))
                v0, v1 = warp_fwht_h64(x0 * s0, x1 * s1, lane)
                store_bf16x2_rn(
                    out_bf16_addr + (Int32(b * 32) + lane).to(Int64) * Int64(4), v0, v1
                )


@cute.jit
def warp_transform_inv_from_smem_to_bf16(
    in_sm,
    signs_addr: Int64,
    stride_m: Int32,
    out_bf16_addr: Int64,
    lane: Int32,
    D_val: cutlass.Constexpr,
) -> None:
    """Warp-level inverse transform (o_h W^T) Pi^{-1} -> GMEM BF16."""
    M_BLKS = D_val // 64
    if cutlass.const_expr(M_BLKS == 1):
        idx = lane
        v0 = Float32(in_sm[Int32(2) * idx])
        v1 = Float32(in_sm[Int32(2) * idx + Int32(1)])
        v0, v1 = warp_fwht_h64(v0, v1, lane)
        s0, s1 = ld_global_v2_f32(signs_addr + idx.to(Int64) * Int64(8))
        store_bf16x2_rn(out_bf16_addr + idx.to(Int64) * Int64(4), v0 * s0, v1 * s1)
    else:
        if stride_m <= Int32(1):
            for b in cutlass.range_constexpr(M_BLKS):
                idx = Int32(b * 32) + lane
                v0 = Float32(in_sm[Int32(2) * idx])
                v1 = Float32(in_sm[Int32(2) * idx + Int32(1)])
                v0, v1 = warp_fwht_h64(v0, v1, lane)
                s0, s1 = ld_global_v2_f32(signs_addr + idx.to(Int64) * Int64(8))
                store_bf16x2_rn(
                    out_bf16_addr + idx.to(Int64) * Int64(4), v0 * s0, v1 * s1
                )
        else:
            for b in cutlass.range_constexpr(M_BLKS):
                k0 = Int32(2) * lane
                k1 = k0 + Int32(1)
                j0 = Int32(b * 64) + k0
                j1 = j0 + Int32(1)
                v0 = Float32(in_sm[j0])
                v1 = Float32(in_sm[j1])
                v0, v1 = warp_fwht_h64(v0, v1, lane)
                s0 = ld_global_f32(signs_addr + j0.to(Int64) * Int64(4))
                s1 = ld_global_f32(signs_addr + j1.to(Int64) * Int64(4))
                o0 = k0 * stride_m + Int32(b)
                o1 = k1 * stride_m + Int32(b)
                st_global_u16(
                    out_bf16_addr + o0.to(Int64) * Int64(2),
                    cvt_f32_to_bf16_bits(v0 * s0),
                )
                st_global_u16(
                    out_bf16_addr + o1.to(Int64) * Int64(2),
                    cvt_f32_to_bf16_bits(v1 * s1),
                )


@cute.jit
def load_vec_bf16_to_rmem(
    row_addr: Int64, lane: Int32, out_rmem, E_val: cutlass.Constexpr
) -> None:
    """Coalesced 32/64/128-bit BF16 row load -> register float32 array of length E_val."""
    if cutlass.const_expr(E_val == 2):
        u0 = ld_global_u32(row_addr + lane.to(Int64) * Int64(4))
        f0, f1 = bfloat2_to_float2(u0)
        out_rmem[0] = f0
        out_rmem[1] = f1
    elif cutlass.const_expr(E_val == 4):
        u0, u1 = ld_global_v2_u32(row_addr + lane.to(Int64) * Int64(8))
        f0, f1 = bfloat2_to_float2(u0)
        f2, f3 = bfloat2_to_float2(u1)
        out_rmem[0] = f0
        out_rmem[1] = f1
        out_rmem[2] = f2
        out_rmem[3] = f3
    else:
        u0, u1, u2, u3 = ld_global_v4_u32(row_addr + lane.to(Int64) * Int64(16))
        f0, f1 = bfloat2_to_float2(u0)
        f2, f3 = bfloat2_to_float2(u1)
        f4, f5 = bfloat2_to_float2(u2)
        f6, f7 = bfloat2_to_float2(u3)
        out_rmem[0] = f0
        out_rmem[1] = f1
        out_rmem[2] = f2
        out_rmem[3] = f3
        out_rmem[4] = f4
        out_rmem[5] = f5
        out_rmem[6] = f6
        out_rmem[7] = f7


@cute.jit
def unpack_v4_fp8x4(c4: Uint32) -> Uint32:
    """Unpack 4 four-bit centered V codes into 4 signed FP8 E4M3 bytes (bit-3 masked safe)."""
    mag = byte_perm(
        Uint32(V4_LUT_LO), Uint32(V4_LUT_HI), (c4 & Uint32(0x7777)).to(Int32)
    )
    sgn = byte_perm(
        Uint32(0x00000080), Uint32(0), ((c4 >> Uint32(3)) & Uint32(0x1111)).to(Int32)
    )
    return mag | sgn


@cute.jit
def unpack_k4_fp8x4(c0_nib: Uint32, c1_nib: Uint32) -> Uint32:
    """Combine 4 coarse 2b MSB + 4 fine 2b LSB codes into 4 signed FP8 E4M3 bytes."""
    outer_b0 = ((c0_nib ^ (c0_nib >> Uint32(1))) ^ Uint32(0xFFFFFFFF)) & Uint32(0x1111)
    sel = ((outer_b0 << Uint32(2)) | c1_nib).to(Int32)
    mag = byte_perm(Uint32(K4_LUT_LO), Uint32(K4_LUT_HI), sel)
    sgn = byte_perm(
        Uint32(0x00000080),
        Uint32(0),
        ((c0_nib >> Uint32(1)) & Uint32(0x1111)).to(Int32),
    )
    return mag | sgn


@cute.jit
def v4_pos_lut(mag: Int32) -> Float32:
    """Exact FP8-snapped 4-bit V positive codebook lookup via prmt + cvt (0 stack, 0 branches)."""
    fp8_byte = byte_perm(Uint32(V4_LUT_LO), Uint32(V4_LUT_HI), mag) & Uint32(0xFF)
    return fp8_e4m3_to_f32(fp8_byte)


@cute.jit
def quantize_k_2p2_scalar(
    dv: Float32, inv_reff: Float32, sk_f: Float32
) -> Tuple[Int32, Int32, Float32]:
    """Quantize one centered K residual into monotone c0 in 0..3, fine c1 in 0..3, and squared error."""
    u = dv * inv_reff
    sgn = Int32(1) if (u >= Float32(0.0)) else Int32(0)
    au = fabs_f32(u)
    outer = Int32(1) if (au >= Float32(COARSE_EDGE)) else Int32(0)
    c0 = (
        (Int32(3) if (outer != Int32(0)) else Int32(2))
        if (sgn != Int32(0))
        else (Int32(0) if (outer != Int32(0)) else Int32(1))
    )
    c1_in = (
        (Int32(1) if (au >= Float32(0.23046875)) else Int32(0))
        + (Int32(1) if (au >= Float32(0.453125)) else Int32(0))
        + (Int32(1) if (au >= Float32(0.71875)) else Int32(0))
    )
    c1_out = (
        (Int32(1) if (au >= Float32(1.3125)) else Int32(0))
        + (Int32(1) if (au >= Float32(1.75)) else Int32(0))
        + (Int32(1) if (au >= Float32(2.375)) else Int32(0))
    )
    c1 = c1_in if (outer == Int32(0)) else c1_out
    k2v = (
        (Float32(2.5) if (sgn != Int32(0)) else Float32(-2.5))
        if (outer != Int32(0))
        else (Float32(0.75) if (sgn != Int32(0)) else Float32(-0.75))
    )
    diff = dv - sk_f * k2v
    return c0, c1, diff * diff


@cute.jit
def quantize_v_4b_scalar(dv: Float32, inv_rv: Float32) -> Tuple[Int32, Float32]:
    """Quantize one centered V residual into code4 = (sgn<<3)|mag and exact FP8 codebook value mu."""
    u = dv * inv_rv
    sgn = Int32(1) if (u >= Float32(0.0)) else Int32(0)
    au = fabs_f32(u)
    mag = (
        (Int32(1) if (au >= Float32(0.25)) else Int32(0))
        + (Int32(1) if (au >= Float32(0.50)) else Int32(0))
        + (Int32(1) if (au >= Float32(0.78125)) else Int32(0))
        + (Int32(1) if (au >= Float32(1.09375)) else Int32(0))
        + (Int32(1) if (au >= Float32(1.4375)) else Int32(0))
        + (Int32(1) if (au >= Float32(1.8125)) else Int32(0))
        + (Int32(1) if (au >= Float32(2.375)) else Int32(0))
    )
    code4 = (sgn << Int32(3)) | mag
    pos_v = v4_pos_lut(mag)
    mu = pos_v if (sgn != Int32(0)) else (-pos_v)
    return code4, mu


# ============================================================================
# KERNEL 0: Pack Bisected Cells into 128B-Aligned Plane-Major SoA Layout
#   Grid: (B * H_kv * C, 1, 1), Block: (32, 1, 1) (1 warp/cell)
# ============================================================================


class FinalizeVrefV3Kernel:
    def __init__(self, paged: bool = False):
        self.paged = bool(paged)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        C: Int32,
        cells_per_sb: Int32,
        prev_sb_cnt: Int32,
        max_pages: Int32,
        page_off: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs, H_kv, C, cells_per_sb, prev_sb_cnt, max_pages, page_off
        ).launch(grid=(BH, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        C: Int32,
        cells_per_sb: Int32,
        prev_sb_cnt: Int32,
        max_pages: Int32,
        page_off: Int32,
    ):
        (raw_stats, v_tot2, cell_stats, prev_vref_sum, out_vref_sum, page_table) = ptrs

        bh = Int32(cute.arch.block_idx()[0])
        b = bh // H_kv
        h = bh - b * H_kv
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        num_sb = C // cells_per_sb

        alloc = cutlass.memory.SmemAllocator()
        sm_sb = alloc.allocate_tensor(
            Float32, cute.make_layout((8,)), byte_alignment=16
        )

        cum = ld_global_f32(prev_vref_sum.toint() + bh.to(Int64) * Int64(4))
        sb0 = Int32(0)
        while sb0 < num_sb:
            sb = sb0 + warp_id
            sb_mean = Float32(0.0)
            if sb < num_sb:
                c0 = sb * cells_per_sb
                val = Float32(0.0)
                i = lane
                while i < cells_per_sb:
                    vt_idx = bh.to(Int64) * C.to(Int64) + (c0 + i).to(Int64)
                    val = val + ld_global_f32(v_tot2.toint() + vt_idx * Int64(4))
                    i = i + Int32(32)
                sb_mean = div_rn_f32(warp_sum_f32(val), cells_per_sb.to(Float32))
            if lane == Int32(0):
                sm_sb[warp_id] = sb_mean
            cute.arch.sync_threads()

            cum_w = cum
            cum_next = cum
            for k in cutlass.range_constexpr(8):
                v = Float32(sm_sb[Int32(k)])
                if Int32(k) <= warp_id:
                    cum_w = cum_w + v
                cum_next = cum_next + v

            if sb < num_sb:
                denom_sb = (prev_sb_cnt + sb + Int32(1)).to(Float32)
                inv_vr = div_rn_f32(
                    Float32(1.0),
                    fmax_f32(sqrt_rn_f32(div_rn_f32(cum_w, denom_sb)), Float32(1e-6)),
                )
                c0 = sb * cells_per_sb
                if cutlass.const_expr(self.paged):
                    pt_idx = b.to(Int64) * max_pages.to(Int64) + (page_off + sb).to(
                        Int64
                    )
                    pp = ld_global_u32(page_table.toint() + pt_idx * Int64(4)).to(Int32)
                    out_base = (
                        pp.to(Int64) * H_kv.to(Int64) + h.to(Int64)
                    ) * cells_per_sb.to(Int64)
                else:
                    out_base = bh.to(Int64) * C.to(Int64) + c0.to(Int64)
                i = lane
                while i < cells_per_sb:
                    cf = bh.to(Int64) * C.to(Int64) + (c0 + i).to(Int64)
                    rs_addr = raw_stats.toint() + cf * Int64(12)
                    r0 = ld_global_f32(rs_addr + Int64(0))
                    r1 = ld_global_f32(rs_addr + Int64(4))
                    r2 = ld_global_f32(rs_addr + Int64(8))
                    h01 = pack_f32x2_to_half2(r0 * inv_vr, r1 * inv_vr)
                    h23 = pack_f32x2_to_half2(r2, Float32(0.0))
                    st_global_v2_u32(
                        cell_stats.toint() + (out_base + i.to(Int64)) * Int64(8),
                        h01,
                        h23,
                    )
                    i = i + Int32(32)
            cum = cum_next
            cute.arch.sync_threads()
            sb0 = sb0 + Int32(8)

        if tid == Int32(0):
            st_global_f32(out_vref_sum.toint() + bh.to(Int64) * Int64(4), cum)


# ============================================================================
# KERNEL 4: Fast Vectorized 16/8-Warp Super-Block PCA Bisection
#   Grid: (B * H_kv, num_sb, 1), Block: (NW * 32, 1, 1) (NW=16 for D<=128, 8 for D=256)
# ============================================================================


class BisectSuperblockV3Kernel:
    def __init__(self, D: int, cap_1cta_sm: bool = False):
        assert D in (64, 128, 256)
        self.D = int(D)
        self.NW = 16 if D <= 128 else 8
        self.cap_1cta_sm = bool(cap_1cta_sm)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        num_sb: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        v_b_str: Int32,
        v_h_str: Int32,
        v_t_str: Int32,
        has_lam: Int32,
        has_wd: Int32,
        lam_v: Float32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.cap_1cta_sm and self.D == 128):
            self.kernel(
                ptrs,
                H_kv,
                num_sb,
                k_b_str,
                k_h_str,
                k_t_str,
                v_b_str,
                v_h_str,
                v_t_str,
                has_lam,
                has_wd,
                lam_v,
            ).launch(
                grid=(BH, num_sb, 1),
                block=(self.NW * 32, 1, 1),
                smem=65536,
                stream=stream,
            )
        elif cutlass.const_expr(self.D <= 128):
            self.kernel(
                ptrs,
                H_kv,
                num_sb,
                k_b_str,
                k_h_str,
                k_t_str,
                v_b_str,
                v_h_str,
                v_t_str,
                has_lam,
                has_wd,
                lam_v,
            ).launch(
                grid=(BH, num_sb, 1),
                block=(self.NW * 32, 1, 1),
                min_blocks_per_mp=2,
                stream=stream,
            )
        else:
            self.kernel(
                ptrs,
                H_kv,
                num_sb,
                k_b_str,
                k_h_str,
                k_t_str,
                v_b_str,
                v_h_str,
                v_t_str,
                has_lam,
                has_wd,
                lam_v,
            ).launch(grid=(BH, num_sb, 1), block=(self.NW * 32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        num_sb: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        v_b_str: Int32,
        v_h_str: Int32,
        v_t_str: Int32,
        has_lam: Int32,
        has_wd: Int32,
        lam_v: Float32,
    ):
        (k_far, v_far, lam_d, w_d, ax_base, perm_out) = ptrs

        D = self.D
        NW = self.NW
        E = D // 32
        NTHREADS = NW * 32

        bh = Int32(cute.arch.block_idx()[0])
        b = bh // H_kv
        h = bh - b * H_kv
        sb = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        d_base = lane * Int32(E)
        use_v = lam_v > Float32(0.0)

        alloc = cutlass.memory.SmemAllocator()
        sm_vec = alloc.allocate_tensor(
            Float32, cute.make_layout((NW * 2 * D,)), byte_alignment=16
        )
        sm_mu = alloc.allocate_tensor(
            Float32, cute.make_layout((8 * 2 * D,)), byte_alignment=16
        )
        sm_sk = alloc.allocate_tensor(
            Float32, cute.make_layout((D,)), byte_alignment=16
        )
        sm_ax0 = alloc.allocate_tensor(
            Float32, cute.make_layout((2 * D,)), byte_alignment=16
        )
        sm_proj = alloc.allocate_tensor(
            Float32, cute.make_layout((512,)), byte_alignment=16
        )
        sm_red = alloc.allocate_tensor(
            Float32, cute.make_layout((2 * NW,)), byte_alignment=16
        )
        sm_perm = alloc.allocate_tensor(
            Int32, cute.make_layout((512,)), byte_alignment=16
        )

        k_t_bytes = k_t_str.to(Int64) * Int64(D * 2)
        v_t_bytes = v_t_str.to(Int64) * Int64(D * 2)
        k_sb_addr = k_far.toint() + (
            b.to(Int64) * k_b_str.to(Int64)
            + h.to(Int64) * k_h_str.to(Int64)
            + sb.to(Int64) * Int64(512) * k_t_str.to(Int64)
        ) * Int64(D * 2)
        v_sb_addr = v_far.toint() + (
            b.to(Int64) * v_b_str.to(Int64)
            + h.to(Int64) * v_h_str.to(Int64)
            + sb.to(Int64) * Int64(512) * v_t_str.to(Int64)
        ) * Int64(D * 2)

        idx_p = tid
        while idx_p < Int32(512):
            sm_perm[idx_p] = idx_p
            idx_p = idx_p + Int32(NTHREADS)
        idx_d = tid
        while idx_d < Int32(D):
            w_val = Float32(1.0)
            if has_wd != Int32(0):
                w_val = ld_global_f32(w_d.toint() + idx_d.to(Int64) * Int64(4))
            lm_val = Float32(1.0)
            if has_lam != Int32(0):
                lm_val = ld_global_f32(
                    lam_d.toint()
                    + (bh.to(Int64) * Int64(D) + idx_d.to(Int64)) * Int64(4)
                )
            sm_sk[idx_d] = div_rn_f32(w_val, lm_val)
            sm_ax0[idx_d] = ld_global_f32(ax_base.toint() + idx_d.to(Int64) * Int64(4))
            ax_v0 = Float32(0.0)
            if use_v:
                ax_v0 = ld_global_f32(
                    ax_base.toint() + (Int32(D) + idx_d).to(Int64) * Int64(4)
                )
            sm_ax0[Int32(D) + idx_d] = ax_v0
            idx_d = idx_d + Int32(NTHREADS)
        cute.arch.sync_threads()

        # Register work arrays
        xk0 = cute.make_rmem_tensor((E,), Float32)
        xk1 = cute.make_rmem_tensor((E,), Float32)
        xv0 = cute.make_rmem_tensor((E,), Float32)
        xv1 = cute.make_rmem_tensor((E,), Float32)
        sum_k = cute.make_rmem_tensor((E,), Float32)
        sum_v = cute.make_rmem_tensor((E,), Float32)
        sxxa_k = cute.make_rmem_tensor((E,), Float32)
        sxxa_v = cute.make_rmem_tensor((E,), Float32)
        ax_k = cute.make_rmem_tensor((E,), Float32)
        ax_v = cute.make_rmem_tensor((E,), Float32)

        # 0. Vectorized 2x-prefetched super-block k_rms & v_rms
        k_sq = Float32(0.0)
        v_sq = Float32(0.0)
        i_rms = warp_id
        while i_rms < Int32(512):
            load_vec_bf16_to_rmem(k_sb_addr + i_rms.to(Int64) * k_t_bytes, lane, xk0, E)
            load_vec_bf16_to_rmem(
                k_sb_addr + (i_rms + Int32(NW)).to(Int64) * k_t_bytes, lane, xk1, E
            )
            if use_v:
                load_vec_bf16_to_rmem(
                    v_sb_addr + i_rms.to(Int64) * v_t_bytes, lane, xv0, E
                )
                load_vec_bf16_to_rmem(
                    v_sb_addr + (i_rms + Int32(NW)).to(Int64) * v_t_bytes, lane, xv1, E
                )
            for e in cutlass.range_constexpr(E):
                ske = Float32(sm_sk[d_base + Int32(e)])
                kv0 = xk0[e] * ske
                kv1 = xk1[e] * ske
                k_sq = k_sq + kv0 * kv0 + kv1 * kv1
                if use_v:
                    v_sq = v_sq + xv0[e] * xv0[e] + xv1[e] * xv1[e]
            i_rms = i_rms + Int32(2 * NW)

        k_sq = warp_sum_f32(k_sq)
        v_sq = warp_sum_f32(v_sq)
        if lane == Int32(0):
            sm_red[warp_id] = k_sq
            sm_red[Int32(NW) + warp_id] = v_sq
        cute.arch.sync_threads()

        k_tot = Float32(sm_red[lane & Int32(NW - 1)])
        v_tot = Float32(sm_red[Int32(NW) + (lane & Int32(NW - 1))])
        RED_STAGES = 4 if NW == 16 else 3
        for sh in cutlass.range_constexpr(RED_STAGES):
            off = (NW >> 1) >> sh
            k_tot = k_tot + cute.arch.shuffle_sync_bfly(k_tot, offset=off)
            v_tot = v_tot + cute.arch.shuffle_sync_bfly(v_tot, offset=off)
        inv_k_rms = div_rn_f32(
            Float32(1.0),
            fmax_f32(
                sqrt_rn_f32(k_tot * Float32(1.0 / (512.0 * float(D)))), Float32(1e-6)
            ),
        )
        sv = (
            div_rn_f32(
                lam_v,
                fmax_f32(
                    sqrt_rn_f32(v_tot * Float32(1.0 / (512.0 * float(D)))),
                    Float32(1e-6),
                ),
            )
            if use_v
            else Float32(0.0)
        )
        idx_s = tid
        while idx_s < Int32(D):
            sm_sk[idx_s] = Float32(sm_sk[idx_s]) * inv_k_rms
            idx_s = idx_s + Int32(NTHREADS)
        cute.arch.sync_threads()

        # 1. Four-level parallel recursive PCA bisection (512 -> 256 -> 128 -> 64 -> 32)
        for lvl in cutlass.range_constexpr(4):
            seg_len = 512 >> lvl
            w_per_seg = NW >> lvl
            inv_seg = 1.0 / float(seg_len)
            seg = warp_id // Int32(w_per_seg)
            local_w = warp_id - seg * Int32(w_per_seg)
            off = seg * Int32(seg_len)

            for e in cutlass.range_constexpr(E):
                sum_k[e] = Float32(0.0)
                sum_v[e] = Float32(0.0)
                sxxa_k[e] = Float32(0.0)
                sxxa_v[e] = Float32(0.0)

            # Pass 1: Fused mean + algebraic power iter 0
            i_p1 = local_w
            while i_p1 < Int32(seg_len):
                tok0 = Int32(sm_perm[off + i_p1])
                tok1 = Int32(sm_perm[off + i_p1 + Int32(w_per_seg)])
                load_vec_bf16_to_rmem(
                    k_sb_addr + tok0.to(Int64) * k_t_bytes, lane, xk0, E
                )
                load_vec_bf16_to_rmem(
                    k_sb_addr + tok1.to(Int64) * k_t_bytes, lane, xk1, E
                )
                if use_v:
                    load_vec_bf16_to_rmem(
                        v_sb_addr + tok0.to(Int64) * v_t_bytes, lane, xv0, E
                    )
                    load_vec_bf16_to_rmem(
                        v_sb_addr + tok1.to(Int64) * v_t_bytes, lane, xv1, E
                    )
                ya0 = Float32(0.0)
                ya1 = Float32(0.0)
                for e in cutlass.range_constexpr(E):
                    ske = Float32(sm_sk[d_base + Int32(e)])
                    ak = Float32(sm_ax0[d_base + Int32(e)])
                    xk0[e] = xk0[e] * ske
                    xk1[e] = xk1[e] * ske
                    ya0 = ya0 + xk0[e] * ak
                    ya1 = ya1 + xk1[e] * ak
                    if use_v:
                        av = Float32(sm_ax0[Int32(D) + d_base + Int32(e)])
                        xv0[e] = xv0[e] * sv
                        xv1[e] = xv1[e] * sv
                        ya0 = ya0 + xv0[e] * av
                        ya1 = ya1 + xv1[e] * av
                ya0 = warp_sum_f32(ya0)
                ya1 = warp_sum_f32(ya1)
                for e in cutlass.range_constexpr(E):
                    sum_k[e] = sum_k[e] + xk0[e] + xk1[e]
                    sxxa_k[e] = sxxa_k[e] + xk0[e] * ya0 + xk1[e] * ya1
                    if use_v:
                        sum_v[e] = sum_v[e] + xv0[e] + xv1[e]
                        sxxa_v[e] = sxxa_v[e] + xv0[e] * ya0 + xv1[e] * ya1
                i_p1 = i_p1 + Int32(2 * w_per_seg)

            if cutlass.const_expr(w_per_seg > 1):
                w_dst_off = warp_id * Int32(2 * D) + d_base
                for e in cutlass.range_constexpr(E):
                    sm_vec[w_dst_off + Int32(e)] = sum_k[e]
                    if use_v:
                        sm_vec[w_dst_off + Int32(D + e)] = sum_v[e]
                cute.arch.sync_threads()
                for e in cutlass.range_constexpr(E):
                    tk = Float32(0.0)
                    tv = Float32(0.0)
                    for w in cutlass.range_constexpr(w_per_seg):
                        w_src_off = (seg * Int32(w_per_seg) + Int32(w)) * Int32(
                            2 * D
                        ) + d_base
                        tk = tk + Float32(sm_vec[w_src_off + Int32(e)])
                        if use_v:
                            tv = tv + Float32(sm_vec[w_src_off + Int32(D + e)])
                    sum_k[e] = tk
                    sum_v[e] = tv
                cute.arch.sync_threads()
                for e in cutlass.range_constexpr(E):
                    sm_vec[w_dst_off + Int32(e)] = sxxa_k[e]
                    if use_v:
                        sm_vec[w_dst_off + Int32(D + e)] = sxxa_v[e]
                cute.arch.sync_threads()
                for e in cutlass.range_constexpr(E):
                    tk = Float32(0.0)
                    tv = Float32(0.0)
                    for w in cutlass.range_constexpr(w_per_seg):
                        w_src_off = (seg * Int32(w_per_seg) + Int32(w)) * Int32(
                            2 * D
                        ) + d_base
                        tk = tk + Float32(sm_vec[w_src_off + Int32(e)])
                        if use_v:
                            tv = tv + Float32(sm_vec[w_src_off + Int32(D + e)])
                    sxxa_k[e] = tk
                    sxxa_v[e] = tv
                cute.arch.sync_threads()

            seg_mu_k_off = seg * Int32(2 * D) + d_base
            seg_mu_v_off = seg_mu_k_off + Int32(D)
            s_xa = Float32(0.0)
            for e in cutlass.range_constexpr(E):
                mk = sum_k[e] * Float32(inv_seg)
                mv = sum_v[e] * Float32(inv_seg)
                if local_w == Int32(0):
                    sm_mu[seg_mu_k_off + Int32(e)] = mk
                    if use_v:
                        sm_mu[seg_mu_v_off + Int32(e)] = mv
                s_xa = s_xa + sum_k[e] * Float32(sm_ax0[d_base + Int32(e)])
                if use_v:
                    s_xa = s_xa + sum_v[e] * Float32(
                        sm_ax0[Int32(D) + d_base + Int32(e)]
                    )
            s_xa = warp_sum_f32(s_xa)
            n2 = Float32(0.0)
            for e in cutlass.range_constexpr(E):
                ak_e = sxxa_k[e] - (sum_k[e] * Float32(inv_seg)) * s_xa
                ax_k[e] = ak_e
                n2 = n2 + ak_e * ak_e
                if use_v:
                    av_e = sxxa_v[e] - (sum_v[e] * Float32(inv_seg)) * s_xa
                    ax_v[e] = av_e
                    n2 = n2 + av_e * av_e
                else:
                    ax_v[e] = Float32(0.0)
            inv_n = div_rn_f32(
                Float32(1.0), fmax_f32(sqrt_rn_f32(warp_sum_f32(n2)), Float32(1e-12))
            )
            for e in cutlass.range_constexpr(E):
                ax_k[e] = ax_k[e] * inv_n
                if use_v:
                    ax_v[e] = ax_v[e] * inv_n
            if cutlass.const_expr(w_per_seg > 1):
                cute.arch.sync_threads()

            # Pass 2: Power iter 1
            for e in cutlass.range_constexpr(E):
                sum_k[e] = Float32(0.0)
                sum_v[e] = Float32(0.0)
            i_p2 = local_w
            while i_p2 < Int32(seg_len):
                tok0 = Int32(sm_perm[off + i_p2])
                tok1 = Int32(sm_perm[off + i_p2 + Int32(w_per_seg)])
                load_vec_bf16_to_rmem(
                    k_sb_addr + tok0.to(Int64) * k_t_bytes, lane, xk0, E
                )
                load_vec_bf16_to_rmem(
                    k_sb_addr + tok1.to(Int64) * k_t_bytes, lane, xk1, E
                )
                if use_v:
                    load_vec_bf16_to_rmem(
                        v_sb_addr + tok0.to(Int64) * v_t_bytes, lane, xv0, E
                    )
                    load_vec_bf16_to_rmem(
                        v_sb_addr + tok1.to(Int64) * v_t_bytes, lane, xv1, E
                    )
                dot0 = Float32(0.0)
                dot1 = Float32(0.0)
                for e in cutlass.range_constexpr(E):
                    ske = Float32(sm_sk[d_base + Int32(e)])
                    mk = Float32(sm_mu[seg_mu_k_off + Int32(e)])
                    xk0[e] = xk0[e] * ske - mk
                    xk1[e] = xk1[e] * ske - mk
                    dot0 = dot0 + xk0[e] * ax_k[e]
                    dot1 = dot1 + xk1[e] * ax_k[e]
                    if use_v:
                        mv = Float32(sm_mu[seg_mu_v_off + Int32(e)])
                        xv0[e] = xv0[e] * sv - mv
                        xv1[e] = xv1[e] * sv - mv
                        dot0 = dot0 + xv0[e] * ax_v[e]
                        dot1 = dot1 + xv1[e] * ax_v[e]
                dot0 = warp_sum_f32(dot0)
                dot1 = warp_sum_f32(dot1)
                for e in cutlass.range_constexpr(E):
                    sum_k[e] = sum_k[e] + xk0[e] * dot0 + xk1[e] * dot1
                    if use_v:
                        sum_v[e] = sum_v[e] + xv0[e] * dot0 + xv1[e] * dot1
                i_p2 = i_p2 + Int32(2 * w_per_seg)

            if cutlass.const_expr(w_per_seg > 1):
                w_dst_off = warp_id * Int32(2 * D) + d_base
                for e in cutlass.range_constexpr(E):
                    sm_vec[w_dst_off + Int32(e)] = sum_k[e]
                    if use_v:
                        sm_vec[w_dst_off + Int32(D + e)] = sum_v[e]
                cute.arch.sync_threads()
                for e in cutlass.range_constexpr(E):
                    tk = Float32(0.0)
                    tv = Float32(0.0)
                    for w in cutlass.range_constexpr(w_per_seg):
                        w_src_off = (seg * Int32(w_per_seg) + Int32(w)) * Int32(
                            2 * D
                        ) + d_base
                        tk = tk + Float32(sm_vec[w_src_off + Int32(e)])
                        if use_v:
                            tv = tv + Float32(sm_vec[w_src_off + Int32(D + e)])
                    sum_k[e] = tk
                    sum_v[e] = tv
                cute.arch.sync_threads()

            n2 = Float32(0.0)
            for e in cutlass.range_constexpr(E):
                n2 = n2 + sum_k[e] * sum_k[e]
                if use_v:
                    n2 = n2 + sum_v[e] * sum_v[e]
            inv_n = div_rn_f32(
                Float32(1.0), fmax_f32(sqrt_rn_f32(warp_sum_f32(n2)), Float32(1e-12))
            )
            for e in cutlass.range_constexpr(E):
                ax_k[e] = sum_k[e] * inv_n
                if use_v:
                    ax_v[e] = sum_v[e] * inv_n

            # Pass 3: Final projection proj = cent @ ax
            i_p3 = local_w
            while i_p3 < Int32(seg_len):
                tok0 = Int32(sm_perm[off + i_p3])
                tok1 = Int32(sm_perm[off + i_p3 + Int32(w_per_seg)])
                load_vec_bf16_to_rmem(
                    k_sb_addr + tok0.to(Int64) * k_t_bytes, lane, xk0, E
                )
                load_vec_bf16_to_rmem(
                    k_sb_addr + tok1.to(Int64) * k_t_bytes, lane, xk1, E
                )
                if use_v:
                    load_vec_bf16_to_rmem(
                        v_sb_addr + tok0.to(Int64) * v_t_bytes, lane, xv0, E
                    )
                    load_vec_bf16_to_rmem(
                        v_sb_addr + tok1.to(Int64) * v_t_bytes, lane, xv1, E
                    )
                dot0 = Float32(0.0)
                dot1 = Float32(0.0)
                for e in cutlass.range_constexpr(E):
                    ske = Float32(sm_sk[d_base + Int32(e)])
                    mk = Float32(sm_mu[seg_mu_k_off + Int32(e)])
                    dot0 = dot0 + (xk0[e] * ske - mk) * ax_k[e]
                    dot1 = dot1 + (xk1[e] * ske - mk) * ax_k[e]
                    if use_v:
                        mv = Float32(sm_mu[seg_mu_v_off + Int32(e)])
                        dot0 = dot0 + (xv0[e] * sv - mv) * ax_v[e]
                        dot1 = dot1 + (xv1[e] * sv - mv) * ax_v[e]
                dot0 = warp_sum_f32(dot0)
                dot1 = warp_sum_f32(dot1)
                if lane == Int32(0):
                    sm_proj[off + i_p3] = dot0
                    sm_proj[off + i_p3 + Int32(w_per_seg)] = dot1
                i_p3 = i_p3 + Int32(2 * w_per_seg)

            # Hybrid warp-local + block bitonic sort (bit-identical tie-breaking on sm_perm!)
            cute.arch.sync_threads()
            if warp_id < Int32(8):
                blk_off = warp_id * Int32(64)
                blk_in_seg = (blk_off & Int32(seg_len - 1)) >> Int32(6)
                asc64 = (blk_in_seg & Int32(1)) == Int32(0)
                k_val = Int32(2)
                while k_val <= Int32(64):
                    j_val = k_val >> Int32(1)
                    while j_val > Int32(0):
                        for s_i in cutlass.range_constexpr(2):
                            idx_b = lane + Int32(s_i * 32)
                            ixj = idx_b ^ j_val
                            if ixj > idx_b:
                                asc = (
                                    asc64
                                    if (k_val == Int32(64))
                                    else ((idx_b & k_val) == Int32(0))
                                )
                                pa = Float32(sm_proj[blk_off + idx_b])
                                pb = Float32(sm_proj[blk_off + ixj])
                                ia = Int32(sm_perm[blk_off + idx_b])
                                ib = Int32(sm_perm[blk_off + ixj])
                                do_swap = (
                                    ((pa > pb) | ((pa == pb) & (ia > ib)))
                                    if asc
                                    else ((pa < pb) | ((pa == pb) & (ia < ib)))
                                )
                                if do_swap:
                                    sm_proj[blk_off + idx_b] = pb
                                    sm_proj[blk_off + ixj] = pa
                                    sm_perm[blk_off + idx_b] = ib
                                    sm_perm[blk_off + ixj] = ia
                        cute.arch.sync_warp()
                        j_val = j_val >> Int32(1)
                    k_val = k_val << Int32(1)

            if cutlass.const_expr(seg_len > 64):
                cute.arch.sync_threads()
                t_per_seg = NTHREADS >> lvl
                s_seg = tid // Int32(t_per_seg)
                ltid = tid - s_seg * Int32(t_per_seg)
                s_off = s_seg * Int32(seg_len)
                k_val = Int32(128)
                while k_val <= Int32(seg_len):
                    j_val = k_val >> Int32(1)
                    while j_val >= Int32(64):
                        idx_b = ltid
                        while idx_b < Int32(seg_len):
                            ixj = idx_b ^ j_val
                            if ixj > idx_b:
                                asc = (idx_b & k_val) == Int32(0)
                                pa = Float32(sm_proj[s_off + idx_b])
                                pb = Float32(sm_proj[s_off + ixj])
                                ia = Int32(sm_perm[s_off + idx_b])
                                ib = Int32(sm_perm[s_off + ixj])
                                do_swap = (
                                    ((pa > pb) | ((pa == pb) & (ia > ib)))
                                    if asc
                                    else ((pa < pb) | ((pa == pb) & (ia < ib)))
                                )
                                if do_swap:
                                    sm_proj[s_off + idx_b] = pb
                                    sm_proj[s_off + ixj] = pa
                                    sm_perm[s_off + idx_b] = ib
                                    sm_perm[s_off + ixj] = ia
                            idx_b = idx_b + Int32(t_per_seg)
                        cute.arch.sync_threads()
                        j_val = j_val >> Int32(1)
                    if warp_id < Int32(8):
                        blk_off = warp_id * Int32(64)
                        seg_local_blk = blk_off & Int32(seg_len - 1)
                        asc = (seg_local_blk & k_val) == Int32(0)
                        j_lo = Int32(32)
                        while j_lo > Int32(0):
                            for s_i in cutlass.range_constexpr(2):
                                idx_b = lane + Int32(s_i * 32)
                                ixj = idx_b ^ j_lo
                                if ixj > idx_b:
                                    pa = Float32(sm_proj[blk_off + idx_b])
                                    pb = Float32(sm_proj[blk_off + ixj])
                                    ia = Int32(sm_perm[blk_off + idx_b])
                                    ib = Int32(sm_perm[blk_off + ixj])
                                    do_swap = (
                                        ((pa > pb) | ((pa == pb) & (ia > ib)))
                                        if asc
                                        else ((pa < pb) | ((pa == pb) & (ia < ib)))
                                    )
                                    if do_swap:
                                        sm_proj[blk_off + idx_b] = pb
                                        sm_proj[blk_off + ixj] = pa
                                        sm_perm[blk_off + idx_b] = ib
                                        sm_perm[blk_off + ixj] = ia
                            cute.arch.sync_warp()
                            j_lo = j_lo >> Int32(1)
                    cute.arch.sync_threads()
                    k_val = k_val << Int32(1)
            else:
                cute.arch.sync_threads()

        dst_base = perm_out.toint() + (
            bh.to(Int64) * num_sb.to(Int64) + sb.to(Int64)
        ) * Int64(512 * 2)
        idx_w = tid
        while idx_w < Int32(512):
            st_global_u16(
                dst_base + idx_w.to(Int64) * Int64(2), Int32(sm_perm[idx_w]).to(Uint32)
            )
            idx_w = idx_w + Int32(NTHREADS)


# ============================================================================
# KERNEL 5: 4-Warp/Cell Fused Perm-Gather + Gauge/Stride/H_64 + Plane-Major Packer
#   Grid: (B * H_kv * C, 1, 1), Block: (128, 1, 1) (4 warps)
# ============================================================================


class PackCellsFusedV3Kernel:
    def __init__(self, D: int, paged: bool = False):
        assert D in (64, 128, 256)
        self.D = int(D)
        self.paged = bool(paged)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        total_cells: Int32,
        H_kv: Int32,
        C: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        v_b_str: Int32,
        v_h_str: Int32,
        v_t_str: Int32,
        has_sk: Int32,
        stride_m: Int32,
        max_pages: Int32,
        page_off: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs,
            H_kv,
            C,
            k_b_str,
            k_h_str,
            k_t_str,
            v_b_str,
            v_h_str,
            v_t_str,
            has_sk,
            stride_m,
            max_pages,
            page_off,
        ).launch(grid=(total_cells, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        C: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        v_b_str: Int32,
        v_h_str: Int32,
        v_t_str: Int32,
        has_sk: Int32,
        stride_m: Int32,
        max_pages: Int32,
        page_off: Int32,
    ):
        (
            k_far,
            v_far,
            perm,
            signs,
            signs_k,
            page_table,
            plane_p1,
            plane_mo,
            plane_v,
            s_V_out,
            plane_k_lsb,
            raw_stats,
            v_tot2_out,
        ) = ptrs

        D = self.D
        K_TILES = D // 32
        D_TILES = D // 16
        P1_STRIDE = 2 * D + 8 * D + 64 + 64

        cell_flat = Int32(cute.arch.block_idx()[0])
        bh = cell_flat // C
        c = cell_flat - bh * C
        b = bh // H_kv
        h = bh - b * H_kv
        sb = c >> Int32(4)
        c_in_sb = c & Int32(15)
        num_sb = C >> Int32(4)

        if cutlass.const_expr(self.paged):
            pt_idx = b.to(Int64) * max_pages.to(Int64) + (page_off + sb).to(Int64)
            pp = ld_global_u32(page_table.toint() + pt_idx * Int64(4)).to(Int32)
            out_cf = (pp.to(Int64) * H_kv.to(Int64) + h.to(Int64)) * Int64(
                16
            ) + c_in_sb.to(Int64)
        else:
            out_cf = cell_flat.to(Int64)

        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        tg = lane & Int32(3)

        alloc = cutlass.memory.SmemAllocator()
        s_buf = alloc.allocate_tensor(
            Float32, cute.make_layout((32 * D,)), byte_alignment=16
        )
        s_c01 = alloc.allocate_tensor(
            Uint8, cute.make_layout((32 * D,)), byte_alignment=16
        )
        s_kerr2 = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )
        s_vn2 = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )
        s_dvn2 = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )

        perm_cell_addr = perm.toint() + (
            (bh.to(Int64) * num_sb.to(Int64) + sb.to(Int64)) * Int64(512)
            + c_in_sb.to(Int64) * Int64(32)
        ) * Int64(2)
        k_t_bytes = k_t_str.to(Int64) * Int64(D * 2)
        v_t_bytes = v_t_str.to(Int64) * Int64(D * 2)
        k_sb_addr = k_far.toint() + (
            b.to(Int64) * k_b_str.to(Int64)
            + h.to(Int64) * k_h_str.to(Int64)
            + sb.to(Int64) * Int64(512) * k_t_str.to(Int64)
        ) * Int64(D * 2)
        v_sb_addr = v_far.toint() + (
            b.to(Int64) * v_b_str.to(Int64)
            + h.to(Int64) * v_h_str.to(Int64)
            + sb.to(Int64) * Int64(512) * v_t_str.to(Int64)
        ) * Int64(D * 2)
        signs_addr = signs.toint()
        sk_addr = signs_k.toint() + bh.to(Int64) * Int64(D * 4)

        p1_base = plane_p1.toint() + out_cf * Int64(P1_STRIDE)
        k_bar_addr = p1_base
        k_msb_addr = p1_base + Int64(2 * D)
        s_K_addr = p1_base + Int64(10 * D)
        k_err_addr = p1_base + Int64(10 * D + 64)

        # ---- PASS A: Fused K perm-gather + gauge/stride/H_64 + 2+2b quantize ----
        for step in cutlass.range_constexpr(8):
            i = warp_id + Int32(step * 4)
            tok = ld_global_u16_zext(perm_cell_addr + i.to(Int64) * Int64(2)).to(Int32)
            _ = warp_transform_fwd_to_smem(
                k_sb_addr + tok.to(Int64) * k_t_bytes,
                signs_addr,
                sk_addr,
                has_sk,
                stride_m,
                Float32(1.0),
                s_buf,
                i * Int32(D),
                lane,
                D,
            )
        cute.arch.sync_threads()

        d = tid
        while d < Int32(D):
            ksum = Float32(0.0)
            for i in cutlass.range_constexpr(32):
                ksum = ksum + Float32(s_buf[Int32(i * D) + d])
            cb_bits = cvt_f32_to_bf16_bits(ksum * Float32(1.0 / 32.0))
            st_global_u16(k_bar_addr + d.to(Int64) * Int64(2), cb_bits)
            cbf = bf16_bits_to_f32(cb_bits)
            for i in cutlass.range_constexpr(32):
                s_buf[Int32(i * D) + d] = Float32(s_buf[Int32(i * D) + d]) - cbf
            d = d + Int32(128)
        cute.arch.sync_threads()

        for step in cutlass.range_constexpr(8):
            i = warp_id + Int32(step * 4)
            row_off = i * Int32(D)
            sq_sum = Float32(0.0)
            for ds in cutlass.range_constexpr(D // 32):
                v = Float32(s_buf[row_off + Int32(ds * 32) + lane])
                sq_sum = sq_sum + v * v
            sq_sum = warp_sum_f32(sq_sum)
            r_i = fmax_f32(sqrt_rn_f32(sq_sum * Float32(1.0 / float(D))), Float32(1e-7))
            sk_bits = f32_to_f16_bits(r_i * Float32(INV_ALPHA_2))
            if lane == Int32(0):
                st_global_u16(s_K_addr + i.to(Int64) * Int64(2), sk_bits)
            sk_f = f16_bits_to_f32(sk_bits)
            inv_reff = div_rn_f32(
                Float32(1.0), fmax_f32(sk_f * Float32(ALPHA_2B), Float32(1e-7))
            )

            err_sq = Float32(0.0)
            for ds in cutlass.range_constexpr(D // 32):
                d_i = Int32(ds * 32) + lane
                dv = Float32(s_buf[row_off + d_i])
                c0, c1, e2 = quantize_k_2p2_scalar(dv, inv_reff, sk_f)
                s_c01[row_off + d_i] = ((c0 << Int32(2)) | c1).to(Uint8)
                err_sq = err_sq + e2
            err_sq = warp_sum_f32(err_sq)
            if lane == Int32(0):
                kerr_bits = f32_to_f16_bits(
                    sqrt_rn_f32(err_sq * Float32(1.0 / float(D)))
                )
                st_global_u16(k_err_addr + i.to(Int64) * Int64(2), kerr_bits)
                ke_f = f16_bits_to_f32(kerr_bits)
                s_kerr2[i] = ke_f * ke_f
        cute.arch.sync_threads()

        # 4-warp parallel K bit-packing
        k_lsb_base = plane_k_lsb.toint() + out_cf * Int64(2 * K_TILES * 32 * 4)
        t_k = warp_id
        while t_k < Int32(2 * K_TILES):
            mt = t_k // Int32(K_TILES)
            kt = t_k - mt * Int32(K_TILES)
            r0 = mt * Int32(16) + gid
            r1 = r0 + Int32(8)
            k0 = kt * Int32(32) + Int32(4) * tg
            k1 = k0 + Int32(16)
            wm = Uint32(0)
            wl = Uint32(0)
            for j in cutlass.range_constexpr(4):
                p00 = Uint32(s_c01[r0 * Int32(D) + k0 + Int32(j)])
                p10 = Uint32(s_c01[r1 * Int32(D) + k0 + Int32(j)])
                p01 = Uint32(s_c01[r0 * Int32(D) + k1 + Int32(j)])
                p11 = Uint32(s_c01[r1 * Int32(D) + k1 + Int32(j)])
                wm = wm | ((p00 >> Uint32(2)) << Uint32(4 * j))
                wm = wm | ((p10 >> Uint32(2)) << Uint32(4 * j + 2))
                wm = wm | ((p01 >> Uint32(2)) << Uint32(16 + 4 * j))
                wm = wm | ((p11 >> Uint32(2)) << Uint32(16 + 4 * j + 2))
                wl = wl | ((p00 & Uint32(3)) << Uint32(4 * j))
                wl = wl | ((p10 & Uint32(3)) << Uint32(4 * j + 2))
                wl = wl | ((p01 & Uint32(3)) << Uint32(16 + 4 * j))
                wl = wl | ((p11 & Uint32(3)) << Uint32(16 + 4 * j + 2))
            tile_off_b = (t_k * Int32(32) + lane).to(Int64) * Int64(4)
            st_global_u32(k_msb_addr + tile_off_b, wm)
            st_global_u32(k_lsb_base + tile_off_b, wl)
            t_k = t_k + Int32(4)
        cute.arch.sync_threads()

        # ---- PASS B: Fused V perm-gather + stride/H_64 + 4b quantize ----
        for step in cutlass.range_constexpr(8):
            i = warp_id + Int32(step * 4)
            tok = ld_global_u16_zext(perm_cell_addr + i.to(Int64) * Int64(2)).to(Int32)
            vn2 = warp_transform_fwd_to_smem(
                v_sb_addr + tok.to(Int64) * v_t_bytes,
                signs_addr,
                signs_addr,
                Int32(0),
                stride_m,
                Float32(1.0),
                s_buf,
                i * Int32(D),
                lane,
                D,
            )
            if lane == Int32(0):
                s_vn2[i] = vn2
        cute.arch.sync_threads()

        v_bar_addr = plane_mo.toint() + out_cf * Int64(D * 2)
        d = tid
        while d < Int32(D):
            vsum = Float32(0.0)
            for i in cutlass.range_constexpr(32):
                vsum = vsum + Float32(s_buf[Int32(i * D) + d])
            vb_bits = cvt_f32_to_bf16_bits(vsum * Float32(1.0 / 32.0))
            st_global_u16(v_bar_addr + d.to(Int64) * Int64(2), vb_bits)
            vbf = bf16_bits_to_f32(vb_bits)
            for i in cutlass.range_constexpr(32):
                s_buf[Int32(i * D) + d] = Float32(s_buf[Int32(i * D) + d]) - vbf
            d = d + Int32(128)
        cute.arch.sync_threads()

        for step in cutlass.range_constexpr(8):
            i = warp_id + Int32(step * 4)
            row_off = i * Int32(D)
            dv_n2 = Float32(0.0)
            for ds in cutlass.range_constexpr(D // 32):
                dv = Float32(s_buf[row_off + Int32(ds * 32) + lane])
                dv_n2 = dv_n2 + dv * dv
            dv_n2 = warp_sum_f32(dv_n2)
            inv_rv = div_rn_f32(
                Float32(1.0),
                fmax_f32(sqrt_rn_f32(dv_n2 * Float32(1.0 / float(D))), Float32(1e-7)),
            )

            dot_dv_mu = Float32(0.0)
            mu2 = Float32(0.0)
            for ds in cutlass.range_constexpr(D // 32):
                d_i = Int32(ds * 32) + lane
                dv = Float32(s_buf[row_off + d_i])
                code4, mu = quantize_v_4b_scalar(dv, inv_rv)
                s_c01[row_off + d_i] = code4.to(Uint8)
                dot_dv_mu = dot_dv_mu + dv * mu
                mu2 = mu2 + mu * mu
            dot_dv_mu = warp_sum_f32(dot_dv_mu)
            mu2 = warp_sum_f32(mu2)
            if lane == Int32(0):
                sv_f = fmax_f32(
                    Float32(0.0), div_rn_f32(dot_dv_mu, fmax_f32(mu2, Float32(1e-7)))
                )
                st_global_u16(
                    s_V_out.toint() + (out_cf * Int64(32) + i.to(Int64)) * Int64(2),
                    f32_to_f16_bits(sv_f),
                )
                s_dvn2[i] = dv_n2
        cute.arch.sync_threads()

        if warp_id == Int32(0):
            vn2_i = Float32(s_vn2[lane])
            v_max_norm = warp_max_f32(sqrt_rn_f32(vn2_i))
            v_n2_sum = warp_sum_f32(vn2_i)
            dv_n2_sum = warp_sum_f32(Float32(s_dvn2[lane]))
            ke2_sum = warp_sum_f32(Float32(s_kerr2[lane]))
            if lane == Int32(0):
                rs_base = raw_stats.toint() + cell_flat.to(Int64) * Int64(12)
                st_global_f32(rs_base + Int64(0), v_max_norm)
                st_global_f32(
                    rs_base + Int64(4), sqrt_rn_f32(dv_n2_sum * Float32(1.0 / 32.0))
                )
                st_global_f32(
                    rs_base + Int64(8), sqrt_rn_f32(ke2_sum * Float32(1.0 / 32.0))
                )
                st_global_f32(
                    v_tot2_out.toint() + cell_flat.to(Int64) * Int64(4),
                    v_n2_sum * Float32(1.0 / 32.0),
                )

        # 4-warp parallel V bit-packing
        pv_base = plane_v.toint() + out_cf * Int64(D_TILES * 2 * 32 * 4)
        t_v = warp_id
        while t_v < Int32(D_TILES * 2):
            dt = t_v >> Int32(1)
            tt = t_v & Int32(1)
            d0 = dt * Int32(16) + gid
            d1 = d0 + Int32(8)
            i0 = tt * Int32(16) + Int32(4) * tg
            lo16 = (
                Uint32(s_c01[(i0 + Int32(0)) * Int32(D) + d0])
                | (Uint32(s_c01[(i0 + Int32(1)) * Int32(D) + d0]) << Uint32(4))
                | (Uint32(s_c01[(i0 + Int32(2)) * Int32(D) + d0]) << Uint32(8))
                | (Uint32(s_c01[(i0 + Int32(3)) * Int32(D) + d0]) << Uint32(12))
            )
            hi16 = (
                Uint32(s_c01[(i0 + Int32(0)) * Int32(D) + d1])
                | (Uint32(s_c01[(i0 + Int32(1)) * Int32(D) + d1]) << Uint32(4))
                | (Uint32(s_c01[(i0 + Int32(2)) * Int32(D) + d1]) << Uint32(8))
                | (Uint32(s_c01[(i0 + Int32(3)) * Int32(D) + d1]) << Uint32(12))
            )
            st_global_u32(
                pv_base + (t_v * Int32(32) + lane).to(Int64) * Int64(4),
                lo16 | (hi16 << Uint32(16)),
            )
            t_v = t_v + Int32(4)


# ============================================================================
# KERNEL 6: Fused SB0 Cauchy-Schwarz Dual Gauge (512T = 16 warps)
#   Grid: (B * H_kv, 1, 1), Block: (512, 1, 1)
# ============================================================================


class ComputeSb0GaugeV3Kernel:
    def __init__(self, D: int):
        assert D in (64, 128, 256)
        self.D = int(D)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        G: Int32,
        SB: Int32,
        d_rot: Int32,
        stride_m: Int32,
        has_q_sb0: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        q_b_str: Int32,
        q_h_str: Int32,
        q_t_str: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs,
            H_kv,
            G,
            SB,
            d_rot,
            stride_m,
            has_q_sb0,
            k_b_str,
            k_h_str,
            k_t_str,
            q_b_str,
            q_h_str,
            q_t_str,
        ).launch(grid=(BH, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        G: Int32,
        SB: Int32,
        d_rot: Int32,
        stride_m: Int32,
        has_q_sb0: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        q_b_str: Int32,
        q_h_str: Int32,
        q_t_str: Int32,
    ):
        (k_sb0, q_sb0, signs, lam_out, sq_out, sk_out) = ptrs

        D = self.D
        E = D // 32

        bh = Int32(cute.arch.block_idx()[0])
        b = bh // H_kv
        h = bh - b * H_kv
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        d_base = lane * Int32(E)
        inv_sb = div_rn_f32(Float32(1.0), SB.to(Float32))

        alloc = cutlass.memory.SmemAllocator()
        sm_vec = alloc.allocate_tensor(
            Float32, cute.make_layout((16 * D,)), byte_alignment=16
        )
        sm_sk2 = alloc.allocate_tensor(
            Float32, cute.make_layout((D,)), byte_alignment=16
        )
        sm_sq2 = alloc.allocate_tensor(
            Float32, cute.make_layout((D,)), byte_alignment=16
        )
        sm_raw = alloc.allocate_tensor(
            Float32, cute.make_layout((D,)), byte_alignment=16
        )

        k_t_bytes = k_t_str.to(Int64) * Int64(D * 2)
        k_ptr_addr = k_sb0.toint() + (
            b.to(Int64) * k_b_str.to(Int64) + h.to(Int64) * k_h_str.to(Int64)
        ) * Int64(D * 2)

        xk = cute.make_rmem_tensor((E,), Float32)
        ks = cute.make_rmem_tensor((E,), Float32)
        mu_k = cute.make_rmem_tensor((E,), Float32)
        kv2 = cute.make_rmem_tensor((E,), Float32)

        # Pass 1: mean(k_sb0)
        for e in cutlass.range_constexpr(E):
            ks[e] = Float32(0.0)
        t = warp_id
        while t < SB:
            load_vec_bf16_to_rmem(k_ptr_addr + t.to(Int64) * k_t_bytes, lane, xk, E)
            for e in cutlass.range_constexpr(E):
                ks[e] = ks[e] + xk[e]
            t = t + Int32(16)
        for e in cutlass.range_constexpr(E):
            sm_vec[warp_id * Int32(D) + d_base + Int32(e)] = ks[e]
        cute.arch.sync_threads()
        for e in cutlass.range_constexpr(E):
            s = Float32(0.0)
            for w in cutlass.range_constexpr(16):
                s = s + Float32(sm_vec[Int32(w * D) + d_base + Int32(e)])
            mu_k[e] = s * inv_sb
        cute.arch.sync_threads()

        # Pass 2: centered variance E[(k - mu_k)^2]
        for e in cutlass.range_constexpr(E):
            kv2[e] = Float32(0.0)
        t = warp_id
        while t < SB:
            load_vec_bf16_to_rmem(k_ptr_addr + t.to(Int64) * k_t_bytes, lane, xk, E)
            for e in cutlass.range_constexpr(E):
                diff = xk[e] - mu_k[e]
                kv2[e] = kv2[e] + diff * diff
            t = t + Int32(16)
        for e in cutlass.range_constexpr(E):
            sm_vec[warp_id * Int32(D) + d_base + Int32(e)] = kv2[e]
        cute.arch.sync_threads()
        if tid < Int32(D):
            s = Float32(0.0)
            for w in cutlass.range_constexpr(16):
                s = s + Float32(sm_vec[Int32(w * D) + tid])
            sm_sk2[tid] = s * inv_sb
        cute.arch.sync_threads()

        # Pass 3: E[q^2] across G heads x SB tokens (or 1.0 if q_sb0 is None)
        if has_q_sb0 != Int32(0):
            q_t_bytes = q_t_str.to(Int64) * Int64(D * 2)
            q_h_bytes = q_h_str.to(Int64) * Int64(D * 2)
            q_base_addr = q_sb0.toint() + (
                b.to(Int64) * q_b_str.to(Int64) + (h * G).to(Int64) * q_h_str.to(Int64)
            ) * Int64(D * 2)
            for e in cutlass.range_constexpr(E):
                kv2[e] = Float32(0.0)
            tot_q = G * SB
            idx = warp_id
            while idx < tot_q:
                g_i = idx // SB
                t_i = idx - g_i * SB
                load_vec_bf16_to_rmem(
                    q_base_addr + g_i.to(Int64) * q_h_bytes + t_i.to(Int64) * q_t_bytes,
                    lane,
                    xk,
                    E,
                )
                for e in cutlass.range_constexpr(E):
                    kv2[e] = kv2[e] + xk[e] * xk[e]
                idx = idx + Int32(16)
            for e in cutlass.range_constexpr(E):
                sm_vec[warp_id * Int32(D) + d_base + Int32(e)] = kv2[e]
            cute.arch.sync_threads()
            inv_q = div_rn_f32(Float32(1.0), tot_q.to(Float32))
            if tid < Int32(D):
                s = Float32(0.0)
                for w in cutlass.range_constexpr(16):
                    s = s + Float32(sm_vec[Int32(w * D) + tid])
                sm_sq2[tid] = s * inv_q
        else:
            if tid < Int32(D):
                sm_sq2[tid] = Float32(1.0)
        cute.arch.sync_threads()

        # Tie NeoX rotary pairs (r, r + d_rot/2) and compute log(raw_lam)
        hr = d_rot >> Int32(1)
        log_sum = Float32(0.0)
        if tid < Int32(D):
            sk2_d = Float32(sm_sk2[tid])
            sq2_d = Float32(sm_sq2[tid])
            if tid < d_rot:
                r = tid if (tid < hr) else (tid - hr)
                sk2_d = Float32(0.5) * (Float32(sm_sk2[r]) + Float32(sm_sk2[r + hr]))
                sq2_d = Float32(0.5) * (Float32(sm_sq2[r]) + Float32(sm_sq2[r + hr]))
            rl = sqrt_rn_f32(
                div_rn_f32(
                    sqrt_rn_f32(fmax_f32(sk2_d, Float32(1e-12))),
                    sqrt_rn_f32(fmax_f32(sq2_d, Float32(1e-12))),
                )
            )
            sm_raw[tid] = rl
            log_sum = cute.math.log(fmax_f32(rl, Float32(1e-6)), fastmath=False)
        log_sum = warp_sum_f32(log_sum)
        if lane == Int32(0):
            sm_vec[warp_id] = log_sum
        cute.arch.sync_threads()
        tot_log = Float32(sm_vec[lane & Int32(15)])
        for sh in cutlass.range_constexpr(4):
            tot_log = tot_log + cute.arch.shuffle_sync_bfly(tot_log, offset=8 >> sh)
        inv_gm = cute.math.exp(-tot_log * Float32(1.0 / float(D)), fastmath=False)

        if tid < Int32(D):
            lam = fmin_f32(
                fmax_f32(Float32(sm_raw[tid]) * inv_gm, Float32(0.25)), Float32(4.0)
            )
            bh_off = bh.to(Int64) * Int64(D)
            st_global_f32(lam_out.toint() + (bh_off + tid.to(Int64)) * Int64(4), lam)
            j_out = (
                ((tid % stride_m) * Int32(64) + (tid // stride_m))
                if (stride_m > Int32(1))
                else tid
            )
            sg = ld_global_f32(signs.toint() + j_out.to(Int64) * Int64(4))
            st_global_f32(
                sq_out.toint() + (bh_off + j_out.to(Int64)) * Int64(4), sg * lam
            )
            st_global_f32(
                sk_out.toint() + (bh_off + j_out.to(Int64)) * Int64(4),
                div_rn_f32(sg, lam),
            )


# ============================================================================
# KERNEL 7: Fused Exact Sink+Tail FWHT Transform (+ optional raw copy)
#   Grid: (B * H_kv, (T_ex + 3) // 4, 1), Block: (128, 1, 1) (4 warps)
# ============================================================================


class TransformExactV3Kernel:
    def __init__(self, D: int):
        assert D in (64, 128, 256)
        self.D = int(D)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        T_ex: Int32,
        has_sk: Int32,
        has_raw: Int32,
        stride_m: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        v_b_str: Int32,
        v_h_str: Int32,
        v_t_str: Int32,
        out_tok_stride: Int32,
        out_tok_off: Int32,
        raw_tok_stride: Int32,
        raw_tok_off: Int32,
        stream: cuda.CUstream,
    ):
        grid_y = (T_ex + Int32(3)) >> Int32(2)
        self.kernel(
            ptrs,
            H_kv,
            T_ex,
            has_sk,
            has_raw,
            stride_m,
            k_b_str,
            k_h_str,
            k_t_str,
            v_b_str,
            v_h_str,
            v_t_str,
            out_tok_stride,
            out_tok_off,
            raw_tok_stride,
            raw_tok_off,
        ).launch(grid=(BH, grid_y, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        T_ex: Int32,
        has_sk: Int32,
        has_raw: Int32,
        stride_m: Int32,
        k_b_str: Int32,
        k_h_str: Int32,
        k_t_str: Int32,
        v_b_str: Int32,
        v_h_str: Int32,
        v_t_str: Int32,
        out_tok_stride: Int32,
        out_tok_off: Int32,
        raw_tok_stride: Int32,
        raw_tok_off: Int32,
    ):
        (k_in, v_in, signs, signs_k, k_out, v_out, k_raw_out, v_raw_out) = ptrs

        D = self.D
        VEC2 = D // 64

        bh = Int32(cute.arch.block_idx()[0])
        b = bh // H_kv
        h = bh - b * H_kv
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        t = Int32(cute.arch.block_idx()[1]) * Int32(4) + warp_id

        if t < T_ex:
            ki_addr = k_in.toint() + (
                b.to(Int64) * k_b_str.to(Int64)
                + h.to(Int64) * k_h_str.to(Int64)
                + t.to(Int64) * k_t_str.to(Int64)
            ) * Int64(D * 2)
            vi_addr = v_in.toint() + (
                b.to(Int64) * v_b_str.to(Int64)
                + h.to(Int64) * v_h_str.to(Int64)
                + t.to(Int64) * v_t_str.to(Int64)
            ) * Int64(D * 2)
            out_off_b = (
                bh.to(Int64) * out_tok_stride.to(Int64) + (out_tok_off + t).to(Int64)
            ) * Int64(D * 2)
            ko_addr = k_out.toint() + out_off_b
            vo_addr = v_out.toint() + out_off_b

            if has_raw != Int32(0):
                raw_off_b = (
                    bh.to(Int64) * raw_tok_stride.to(Int64)
                    + (raw_tok_off + t).to(Int64)
                ) * Int64(D * 2)
                kr_addr = k_raw_out.toint() + raw_off_b
                vr_addr = v_raw_out.toint() + raw_off_b
                for vi in cutlass.range_constexpr(VEC2):
                    j = lane + Int32(vi * 32)
                    st_global_u32(
                        kr_addr + j.to(Int64) * Int64(4),
                        ld_global_u32(ki_addr + j.to(Int64) * Int64(4)),
                    )
                    st_global_u32(
                        vr_addr + j.to(Int64) * Int64(4),
                        ld_global_u32(vi_addr + j.to(Int64) * Int64(4)),
                    )

            signs_addr = signs.toint()
            sk_addr = signs_k.toint() + bh.to(Int64) * Int64(D * 4)
            warp_transform_fwd_to_gmem_bf16(
                ki_addr, signs_addr, sk_addr, has_sk, stride_m, ko_addr, lane, D
            )
            warp_transform_fwd_to_gmem_bf16(
                vi_addr, signs_addr, signs_addr, Int32(0), stride_m, vo_addr, lane, D
            )


# ============================================================================
# KERNEL 1: Fused Q/K/V Transform + Split-K Exact Local + SW-Pipelined Pass-1
#   Grid: (B * H_kv, M_splits, 1), Block: (128, 1, 1) (4 warps)
# ============================================================================


class Pass1V3Kernel:
    def __init__(self, D: int, paged: bool = False):
        assert D in (64, 128, 256)
        self.D = int(D)
        self.paged = bool(paged)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        G: Int32,
        C: Int32,
        max_pages: Int32,
        T_ex_host: Int32,
        k_ex_tok_stride: Int32,
        num_ex_slots: Int32,
        M_splits: Int32,
        M_far: Int32,
        ex_start_split: Int32,
        K_loc: Int32,
        stride_m: Int32,
        has_sq: Int32,
        has_sk: Int32,
        has_knew: Int32,
        has_texd: Int32,
        has_exsl: Int32,
        q_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs,
            BH,
            H_kv,
            G,
            C,
            max_pages,
            T_ex_host,
            k_ex_tok_stride,
            num_ex_slots,
            M_splits,
            M_far,
            ex_start_split,
            K_loc,
            stride_m,
            has_sq,
            has_sk,
            has_knew,
            has_texd,
            has_exsl,
            q_scale,
        ).launch(
            grid=(BH, M_splits, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=(4 if self.D == 256 else 5),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        G: Int32,
        C: Int32,
        max_pages: Int32,
        T_ex_host: Int32,
        k_ex_tok_stride: Int32,
        num_ex_slots: Int32,
        M_splits: Int32,
        M_far: Int32,
        ex_start_split: Int32,
        K_loc: Int32,
        stride_m: Int32,
        has_sq: Int32,
        has_sk: Int32,
        has_knew: Int32,
        has_texd: Int32,
        has_exsl: Int32,
        q_scale: Float32,
    ):
        (
            q_raw,
            k_ex,
            v_ex,
            plane_p1,
            signs,
            signs_q,
            signs_k,
            k_new_raw,
            v_new_raw,
            t_ex_dev,
            page_table,
            num_cells_per_req,
            k_ex_slot_ids,
            ws_q_g,
            ws_q_norm,
            ws_m_chunk,
            ws_l_chunk,
            ws_u_chunk,
            ws_m_ex,
            ws_l_ex,
            ws_o_ex,
            ws_meta,
            ws_q_u8,
            ws_l_acc,
            ws_o_acc,
        ) = ptrs

        D = self.D
        K_TILES = D // 32
        PAIRS = D // 64
        MERGE_HEADS = 2 if D == 256 else 4
        P1_STRIDE = 2 * D + 8 * D + 64 + 64

        alloc = cutlass.memory.SmemAllocator()
        sm_q = alloc.allocate_tensor(
            Float32, cute.make_layout((8 * D,)), byte_alignment=16
        )
        sm_merge = alloc.allocate_tensor(
            Float32, cute.make_layout((MERGE_HEADS * 4 * D,)), byte_alignment=16
        )
        sm_qn = alloc.allocate_tensor(
            Float32, cute.make_layout((8,)), byte_alignment=16
        )
        sm_ex_m = alloc.allocate_tensor(
            Float32, cute.make_layout((8,)), byte_alignment=16
        )
        sm_ex_l = alloc.allocate_tensor(
            Float32, cute.make_layout((8,)), byte_alignment=16
        )
        sm_wm = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )
        sm_wl = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )
        sm_wu = alloc.allocate_tensor(
            Float32, cute.make_layout((32,)), byte_alignment=16
        )

        sm_q_addr = smem_ptr_to_u32(sm_q.iterator)
        sm_merge_addr = smem_ptr_to_u32(sm_merge.iterator)

        # Entry-block register allocations (guarantees LLVM entry-block SROA / 0 B local-memory spills)
        # For D=256, stage CTA-shared B_q in dead sm_merge to free 32 regs/thread and eliminate lmem spills.
        if cutlass.const_expr(D != 256):
            B_q = cute.make_rmem_tensor((K_TILES * 4,), Uint32)
        kb_v = cute.make_rmem_tensor((2 * PAIRS,), Float32)
        if cutlass.const_expr(D == 128):
            m_arr = cute.make_rmem_tensor((8,), Float32)
            l_arr = cute.make_rmem_tensor((8,), Float32)
            o_arr = cute.make_rmem_tensor((32,), Float32)
            q_arr = cute.make_rmem_tensor((16,), Float32)
        else:
            EL = 2 * PAIRS
            m_arr = cute.make_rmem_tensor((4,), Float32)
            l_arr = cute.make_rmem_tensor((4,), Float32)
            o_arr = cute.make_rmem_tensor((4 * EL,), Float32)
            q_arr = cute.make_rmem_tensor((4 * EL,), Float32)
            kv_r = cute.make_rmem_tensor((EL,), Float32)
            vv_r = cute.make_rmem_tensor((EL,), Float32)

        bh = Int32(cute.arch.block_idx()[0])
        split_id = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        tg = lane & Int32(3)

        b_req = bh // H_kv
        h_kv = bh - b_req * H_kv

        T_ex = T_ex_host
        C_b = C
        ex_b = b_req
        if cutlass.const_expr(self.paged):
            if has_texd != Int32(0):
                T_ex = ld_global_u32(t_ex_dev.toint() + b_req.to(Int64) * Int64(4)).to(
                    Int32
                )
            C_b = ld_global_u32(
                num_cells_per_req.toint() + b_req.to(Int64) * Int64(4)
            ).to(Int32)
            if has_exsl != Int32(0):
                ex_b = ld_global_u32(
                    k_ex_slot_ids.toint() + b_req.to(Int64) * Int64(4)
                ).to(Int32)
                if (ex_b < Int32(0)) | (ex_b >= num_ex_slots):
                    ptx_trap()
        else:
            if has_texd != Int32(0):
                T_ex = ld_global_u32(t_ex_dev.toint()).to(Int32)
        if T_ex < Int32(0):
            T_ex = Int32(0)
        if T_ex > T_ex_host:
            T_ex = T_ex_host
        if C_b < Int32(0):
            C_b = Int32(0)
        if C_b > C:
            C_b = C

        ex_bh = ex_b.to(Int64) * H_kv.to(Int64) + h_kv.to(Int64)
        signs_addr = signs.toint()
        sq_addr = signs_q.toint() + ex_bh * Int64(D * 4)
        sk_addr = signs_k.toint() + ex_bh * Int64(D * 4)

        # Distribute striped L2 accumulator zeroing across splits 0..S_ACC-1
        if split_id < Int32(S_ACC):
            o_stripe4 = (G * Int32(D)) >> Int32(2)
            s = split_id
            while s < Int32(S_ACC):
                lbase = (bh.to(Int64) * Int64(S_ACC) + s.to(Int64)) * G.to(Int64)
                if tid < G:
                    st_global_f32(
                        ws_l_acc.toint() + (lbase + tid.to(Int64)) * Int64(4),
                        Float32(0.0),
                    )
                o_acc_base = ws_o_acc.toint() + lbase * Int64(D * 4)
                idx = tid
                while idx < o_stripe4:
                    st_global_v4_f32(
                        o_acc_base + idx.to(Int64) * Int64(16),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    idx = idx + Int32(128)
                s = s + M_splits

        # 1. Prologue: Fused Q transform + race-free KV append on tail exact split
        for gw in cutlass.range_constexpr(2):
            g = warp_id + Int32(gw * 4)
            if g < G:
                q_row_addr = q_raw.toint() + (
                    bh.to(Int64) * G.to(Int64) + g.to(Int64)
                ) * Int64(D * 2)
                n2 = warp_transform_fwd_to_smem(
                    q_row_addr,
                    signs_addr,
                    sq_addr,
                    has_sq,
                    stride_m,
                    q_scale,
                    sm_q,
                    g * Int32(D),
                    lane,
                    D,
                )
                if lane == Int32(0):
                    sm_qn[g] = sqrt_rn_f32(n2)
            else:
                for ds in cutlass.range_constexpr(D // 32):
                    sm_q[g * Int32(D) + Int32(ds * 32) + lane] = Float32(0.0)
                if lane == Int32(0):
                    sm_qn[g] = Float32(0.0)
        if tid < Int32(8):
            sm_ex_m[tid] = Float32(-1e30)
            sm_ex_l[tid] = Float32(0.0)

        ex_id = split_id - ex_start_split
        if (has_knew != Int32(0)) & (ex_id == (K_loc - Int32(1))) & (T_ex > Int32(0)):
            tok_dst_off = (
                ex_bh * k_ex_tok_stride.to(Int64) + (T_ex - Int32(1)).to(Int64)
            ) * Int64(D * 2)
            if warp_id == Int32(0):
                warp_transform_fwd_to_gmem_bf16(
                    k_new_raw.toint() + bh.to(Int64) * Int64(D * 2),
                    signs_addr,
                    sk_addr,
                    has_sk,
                    stride_m,
                    k_ex.toint() + tok_dst_off,
                    lane,
                    D,
                )
            else:
                if warp_id == Int32(1):
                    warp_transform_fwd_to_gmem_bf16(
                        v_new_raw.toint() + bh.to(Int64) * Int64(D * 2),
                        signs_addr,
                        signs_addr,
                        Int32(0),
                        stride_m,
                        v_ex.toint() + tok_dst_off,
                        lane,
                        D,
                    )
        cute.arch.sync_threads()

        if split_id == Int32(0):
            qg_base = ws_q_g.toint() + bh.to(Int64) * Int64(8 * D * 2)
            for idx_s in cutlass.range_constexpr((8 * D) // 128):
                idx = Int32(idx_s * 128) + tid
                st_global_u16(
                    qg_base + idx.to(Int64) * Int64(2),
                    f32_to_f16_bits(Float32(sm_q[idx])),
                )
            if tid < Int32(8):
                st_global_f32(
                    ws_q_norm.toint()
                    + (bh.to(Int64) * Int64(8) + tid.to(Int64)) * Int64(4),
                    Float32(sm_qn[tid]),
                )

        # 2. All-Register Split-K Exact Sink+Local
        if (ex_id >= Int32(0)) & (ex_id < K_loc):
            if T_ex > Int32(0):
                ex_s = (T_ex * ex_id) // K_loc
                ex_e = (T_ex * (ex_id + Int32(1))) // K_loc
                k_bh_addr = k_ex.toint() + ex_bh * k_ex_tok_stride.to(Int64) * Int64(
                    D * 2
                )
                v_bh_addr = v_ex.toint() + ex_bh * k_ex_tok_stride.to(Int64) * Int64(
                    D * 2
                )

                if cutlass.const_expr(D == 128):
                    d4 = Int32(4) * lane
                    if G > Int32(4):
                        # Single-pass G=5..8 exact-local (0 B stack, loads k_ex/v_ex once)
                        for gi in cutlass.range_constexpr(8):
                            m_arr[gi] = Float32(-1e30)
                            l_arr[gi] = Float32(0.0)
                        for oi in cutlass.range_constexpr(32):
                            o_arr[oi] = Float32(0.0)

                        t = ex_s + warp_id
                        while t < ex_e:
                            ku0, ku1 = ld_global_v2_u32(
                                k_bh_addr
                                + t.to(Int64) * Int64(256)
                                + lane.to(Int64) * Int64(8)
                            )
                            vu0, vu1 = ld_global_v2_u32(
                                v_bh_addr
                                + t.to(Int64) * Int64(256)
                                + lane.to(Int64) * Int64(8)
                            )
                            k0, k1 = bfloat2_to_float2(ku0)
                            k2, k3 = bfloat2_to_float2(ku1)
                            v0, v1 = bfloat2_to_float2(vu0)
                            v2, v3 = bfloat2_to_float2(vu1)
                            for gi in cutlass.range_constexpr(8):
                                if Int32(gi) < G:
                                    qx, qy, qz, qw = ld_shared_v4_f32(
                                        sm_q_addr + (Int32(gi * 128) + d4) * Int32(4)
                                    )
                                    dot = warp_sum_f32(
                                        k0 * qx + k1 * qy + k2 * qz + k3 * qw
                                    )
                                    mg = m_arr[gi]
                                    mn = fmax_f32(mg, dot)
                                    fc = exp_fast_f32(mg - mn)
                                    ww = exp_fast_f32(dot - mn)
                                    l_arr[gi] = l_arr[gi] * fc + ww
                                    m_arr[gi] = mn
                                    o_arr[gi * 4 + 0] = o_arr[gi * 4 + 0] * fc + ww * v0
                                    o_arr[gi * 4 + 1] = o_arr[gi * 4 + 1] * fc + ww * v1
                                    o_arr[gi * 4 + 2] = o_arr[gi * 4 + 2] * fc + ww * v2
                                    o_arr[gi * 4 + 3] = o_arr[gi * 4 + 3] * fc + ww * v3
                            t = t + Int32(4)

                        if lane == Int32(0):
                            for gi in cutlass.range_constexpr(8):
                                if Int32(gi) < G:
                                    sm_wm[warp_id * Int32(8) + Int32(gi)] = m_arr[gi]
                                    sm_wl[warp_id * Int32(8) + Int32(gi)] = l_arr[gi]

                        # Merge heads 0..3
                        for gi in cutlass.range_constexpr(4):
                            st_shared_v4_f32(
                                sm_merge_addr
                                + ((Int32(gi * 4) + warp_id) * Int32(128) + d4)
                                * Int32(4),
                                o_arr[gi * 4 + 0],
                                o_arr[gi * 4 + 1],
                                o_arr[gi * 4 + 2],
                                o_arr[gi * 4 + 3],
                            )
                        cute.arch.sync_threads()
                        g = warp_id
                        mw0 = Float32(sm_wm[Int32(0) + g])
                        mw1 = Float32(sm_wm[Int32(8) + g])
                        mw2 = Float32(sm_wm[Int32(16) + g])
                        mw3 = Float32(sm_wm[Int32(24) + g])
                        lw0 = Float32(sm_wl[Int32(0) + g])
                        lw1 = Float32(sm_wl[Int32(8) + g])
                        lw2 = Float32(sm_wl[Int32(16) + g])
                        lw3 = Float32(sm_wl[Int32(24) + g])
                        mg = fmax_f32(fmax_f32(mw0, mw1), fmax_f32(mw2, mw3))
                        fx0 = (
                            exp_fast_f32(mw0 - mg)
                            if (lw0 > Float32(0.0))
                            else Float32(0.0)
                        )
                        fx1 = (
                            exp_fast_f32(mw1 - mg)
                            if (lw1 > Float32(0.0))
                            else Float32(0.0)
                        )
                        fx2 = (
                            exp_fast_f32(mw2 - mg)
                            if (lw2 > Float32(0.0))
                            else Float32(0.0)
                        )
                        fx3 = (
                            exp_fast_f32(mw3 - mg)
                            if (lw3 > Float32(0.0))
                            else Float32(0.0)
                        )
                        lg = lw0 * fx0 + lw1 * fx1 + lw2 * fx2 + lw3 * fx3
                        ex_off = (
                            bh.to(Int64) * K_loc.to(Int64) + ex_id.to(Int64)
                        ) * G.to(Int64) + g.to(Int64)
                        if lane == Int32(0):
                            sm_ex_m[g] = mg
                            sm_ex_l[g] = lg
                            st_global_f32(ws_m_ex.toint() + ex_off * Int64(4), mg)
                            st_global_f32(ws_l_ex.toint() + ex_off * Int64(4), lg)
                        a0x, a0y, a0z, a0w = ld_shared_v4_f32(
                            sm_merge_addr
                            + ((g * Int32(4) + Int32(0)) * Int32(128) + d4) * Int32(4)
                        )
                        a1x, a1y, a1z, a1w = ld_shared_v4_f32(
                            sm_merge_addr
                            + ((g * Int32(4) + Int32(1)) * Int32(128) + d4) * Int32(4)
                        )
                        a2x, a2y, a2z, a2w = ld_shared_v4_f32(
                            sm_merge_addr
                            + ((g * Int32(4) + Int32(2)) * Int32(128) + d4) * Int32(4)
                        )
                        a3x, a3y, a3z, a3w = ld_shared_v4_f32(
                            sm_merge_addr
                            + ((g * Int32(4) + Int32(3)) * Int32(128) + d4) * Int32(4)
                        )
                        st_global_v4_f32(
                            ws_o_ex.toint()
                            + ex_off * Int64(128 * 4)
                            + lane.to(Int64) * Int64(16),
                            a0x * fx0 + a1x * fx1 + a2x * fx2 + a3x * fx3,
                            a0y * fx0 + a1y * fx1 + a2y * fx2 + a3y * fx3,
                            a0z * fx0 + a1z * fx1 + a2z * fx2 + a3z * fx3,
                            a0w * fx0 + a1w * fx1 + a2w * fx2 + a3w * fx3,
                        )
                        cute.arch.sync_threads()

                        # Merge heads 4..G-1
                        for k_i in cutlass.range_constexpr(4):
                            if Int32(4 + k_i) < G:
                                st_shared_v4_f32(
                                    sm_merge_addr
                                    + ((Int32(k_i * 4) + warp_id) * Int32(128) + d4)
                                    * Int32(4),
                                    o_arr[(4 + k_i) * 4 + 0],
                                    o_arr[(4 + k_i) * 4 + 1],
                                    o_arr[(4 + k_i) * 4 + 2],
                                    o_arr[(4 + k_i) * 4 + 3],
                                )
                        cute.arch.sync_threads()
                        if warp_id < (G - Int32(4)):
                            k_w = warp_id
                            g = Int32(4) + k_w
                            mw0 = Float32(sm_wm[Int32(0) + g])
                            mw1 = Float32(sm_wm[Int32(8) + g])
                            mw2 = Float32(sm_wm[Int32(16) + g])
                            mw3 = Float32(sm_wm[Int32(24) + g])
                            lw0 = Float32(sm_wl[Int32(0) + g])
                            lw1 = Float32(sm_wl[Int32(8) + g])
                            lw2 = Float32(sm_wl[Int32(16) + g])
                            lw3 = Float32(sm_wl[Int32(24) + g])
                            mg = fmax_f32(fmax_f32(mw0, mw1), fmax_f32(mw2, mw3))
                            fx0 = (
                                exp_fast_f32(mw0 - mg)
                                if (lw0 > Float32(0.0))
                                else Float32(0.0)
                            )
                            fx1 = (
                                exp_fast_f32(mw1 - mg)
                                if (lw1 > Float32(0.0))
                                else Float32(0.0)
                            )
                            fx2 = (
                                exp_fast_f32(mw2 - mg)
                                if (lw2 > Float32(0.0))
                                else Float32(0.0)
                            )
                            fx3 = (
                                exp_fast_f32(mw3 - mg)
                                if (lw3 > Float32(0.0))
                                else Float32(0.0)
                            )
                            lg = lw0 * fx0 + lw1 * fx1 + lw2 * fx2 + lw3 * fx3
                            ex_off = (
                                bh.to(Int64) * K_loc.to(Int64) + ex_id.to(Int64)
                            ) * G.to(Int64) + g.to(Int64)
                            if lane == Int32(0):
                                sm_ex_m[g] = mg
                                sm_ex_l[g] = lg
                                st_global_f32(ws_m_ex.toint() + ex_off * Int64(4), mg)
                                st_global_f32(ws_l_ex.toint() + ex_off * Int64(4), lg)
                            a0x, a0y, a0z, a0w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((k_w * Int32(4) + Int32(0)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            a1x, a1y, a1z, a1w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((k_w * Int32(4) + Int32(1)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            a2x, a2y, a2z, a2w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((k_w * Int32(4) + Int32(2)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            a3x, a3y, a3z, a3w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((k_w * Int32(4) + Int32(3)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            st_global_v4_f32(
                                ws_o_ex.toint()
                                + ex_off * Int64(128 * 4)
                                + lane.to(Int64) * Int64(16),
                                a0x * fx0 + a1x * fx1 + a2x * fx2 + a3x * fx3,
                                a0y * fx0 + a1y * fx1 + a2y * fx2 + a3y * fx3,
                                a0z * fx0 + a1z * fx1 + a2z * fx2 + a3z * fx3,
                                a0w * fx0 + a1w * fx1 + a2w * fx2 + a3w * fx3,
                            )
                        cute.arch.sync_threads()
                    else:
                        # Single-pass G<=4 exact-local with preloaded Q registers
                        for gi in cutlass.range_constexpr(4):
                            m_arr[gi] = Float32(-1e30)
                            l_arr[gi] = Float32(0.0)
                            for oi in cutlass.range_constexpr(4):
                                o_arr[gi * 4 + oi] = Float32(0.0)
                            if Int32(gi) < G:
                                qx, qy, qz, qw = ld_shared_v4_f32(
                                    sm_q_addr + (Int32(gi * 128) + d4) * Int32(4)
                                )
                                q_arr[gi * 4 + 0] = qx
                                q_arr[gi * 4 + 1] = qy
                                q_arr[gi * 4 + 2] = qz
                                q_arr[gi * 4 + 3] = qw
                            else:
                                for oi in cutlass.range_constexpr(4):
                                    q_arr[gi * 4 + oi] = Float32(0.0)

                        t = ex_s + warp_id
                        while t < ex_e:
                            ku0, ku1 = ld_global_v2_u32(
                                k_bh_addr
                                + t.to(Int64) * Int64(256)
                                + lane.to(Int64) * Int64(8)
                            )
                            vu0, vu1 = ld_global_v2_u32(
                                v_bh_addr
                                + t.to(Int64) * Int64(256)
                                + lane.to(Int64) * Int64(8)
                            )
                            k0, k1 = bfloat2_to_float2(ku0)
                            k2, k3 = bfloat2_to_float2(ku1)
                            v0, v1 = bfloat2_to_float2(vu0)
                            v2, v3 = bfloat2_to_float2(vu1)
                            for gi in cutlass.range_constexpr(4):
                                dot = warp_sum_f32(
                                    k0 * q_arr[gi * 4 + 0]
                                    + k1 * q_arr[gi * 4 + 1]
                                    + k2 * q_arr[gi * 4 + 2]
                                    + k3 * q_arr[gi * 4 + 3]
                                )
                                mg = m_arr[gi]
                                mn = fmax_f32(mg, dot)
                                fc = exp_fast_f32(mg - mn)
                                ww = exp_fast_f32(dot - mn)
                                l_arr[gi] = l_arr[gi] * fc + ww
                                m_arr[gi] = mn
                                o_arr[gi * 4 + 0] = o_arr[gi * 4 + 0] * fc + ww * v0
                                o_arr[gi * 4 + 1] = o_arr[gi * 4 + 1] * fc + ww * v1
                                o_arr[gi * 4 + 2] = o_arr[gi * 4 + 2] * fc + ww * v2
                                o_arr[gi * 4 + 3] = o_arr[gi * 4 + 3] * fc + ww * v3
                            t = t + Int32(4)

                        if lane == Int32(0):
                            for gi in cutlass.range_constexpr(4):
                                if Int32(gi) < G:
                                    sm_wm[warp_id * Int32(8) + Int32(gi)] = m_arr[gi]
                                    sm_wl[warp_id * Int32(8) + Int32(gi)] = l_arr[gi]
                        for gi in cutlass.range_constexpr(4):
                            st_shared_v4_f32(
                                sm_merge_addr
                                + ((Int32(gi * 4) + warp_id) * Int32(128) + d4)
                                * Int32(4),
                                o_arr[gi * 4 + 0],
                                o_arr[gi * 4 + 1],
                                o_arr[gi * 4 + 2],
                                o_arr[gi * 4 + 3],
                            )
                        cute.arch.sync_threads()
                        if warp_id < G:
                            g = warp_id
                            mw0 = Float32(sm_wm[Int32(0) + g])
                            mw1 = Float32(sm_wm[Int32(8) + g])
                            mw2 = Float32(sm_wm[Int32(16) + g])
                            mw3 = Float32(sm_wm[Int32(24) + g])
                            lw0 = Float32(sm_wl[Int32(0) + g])
                            lw1 = Float32(sm_wl[Int32(8) + g])
                            lw2 = Float32(sm_wl[Int32(16) + g])
                            lw3 = Float32(sm_wl[Int32(24) + g])
                            mg = fmax_f32(fmax_f32(mw0, mw1), fmax_f32(mw2, mw3))
                            fx0 = (
                                exp_fast_f32(mw0 - mg)
                                if (lw0 > Float32(0.0))
                                else Float32(0.0)
                            )
                            fx1 = (
                                exp_fast_f32(mw1 - mg)
                                if (lw1 > Float32(0.0))
                                else Float32(0.0)
                            )
                            fx2 = (
                                exp_fast_f32(mw2 - mg)
                                if (lw2 > Float32(0.0))
                                else Float32(0.0)
                            )
                            fx3 = (
                                exp_fast_f32(mw3 - mg)
                                if (lw3 > Float32(0.0))
                                else Float32(0.0)
                            )
                            lg = lw0 * fx0 + lw1 * fx1 + lw2 * fx2 + lw3 * fx3
                            ex_off = (
                                bh.to(Int64) * K_loc.to(Int64) + ex_id.to(Int64)
                            ) * G.to(Int64) + g.to(Int64)
                            if lane == Int32(0):
                                sm_ex_m[g] = mg
                                sm_ex_l[g] = lg
                                st_global_f32(ws_m_ex.toint() + ex_off * Int64(4), mg)
                                st_global_f32(ws_l_ex.toint() + ex_off * Int64(4), lg)
                            a0x, a0y, a0z, a0w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((g * Int32(4) + Int32(0)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            a1x, a1y, a1z, a1w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((g * Int32(4) + Int32(1)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            a2x, a2y, a2z, a2w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((g * Int32(4) + Int32(2)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            a3x, a3y, a3z, a3w = ld_shared_v4_f32(
                                sm_merge_addr
                                + ((g * Int32(4) + Int32(3)) * Int32(128) + d4)
                                * Int32(4)
                            )
                            st_global_v4_f32(
                                ws_o_ex.toint()
                                + ex_off * Int64(128 * 4)
                                + lane.to(Int64) * Int64(16),
                                a0x * fx0 + a1x * fx1 + a2x * fx2 + a3x * fx3,
                                a0y * fx0 + a1y * fx1 + a2y * fx2 + a3y * fx3,
                                a0z * fx0 + a1z * fx1 + a2z * fx2 + a3z * fx3,
                                a0w * fx0 + a1w * fx1 + a2w * fx2 + a3w * fx3,
                            )
                        cute.arch.sync_threads()
                else:
                    # General D in {64, 256} path
                    for gb_i in cutlass.range_constexpr(2):
                        g_base = Int32(gb_i * 4)
                        if g_base < G:
                            n_g = (
                                (G - g_base) if ((G - g_base) < Int32(4)) else Int32(4)
                            )
                            for gi in cutlass.range_constexpr(4):
                                m_arr[gi] = Float32(-1e30)
                                l_arr[gi] = Float32(0.0)
                                for p in cutlass.range_constexpr(PAIRS):
                                    d_p = Int32(p * 64) + Int32(2) * lane
                                    o_arr[gi * EL + 2 * p] = Float32(0.0)
                                    o_arr[gi * EL + 2 * p + 1] = Float32(0.0)
                                    if Int32(gi) < n_g:
                                        q_arr[gi * EL + 2 * p] = Float32(
                                            sm_q[(g_base + Int32(gi)) * Int32(D) + d_p]
                                        )
                                        q_arr[gi * EL + 2 * p + 1] = Float32(
                                            sm_q[
                                                (g_base + Int32(gi)) * Int32(D)
                                                + d_p
                                                + Int32(1)
                                            ]
                                        )
                                    else:
                                        q_arr[gi * EL + 2 * p] = Float32(0.0)
                                        q_arr[gi * EL + 2 * p + 1] = Float32(0.0)

                            t = ex_s + warp_id
                            while t < ex_e:
                                kt_addr = k_bh_addr + t.to(Int64) * Int64(D * 2)
                                vt_addr = v_bh_addr + t.to(Int64) * Int64(D * 2)
                                for p in cutlass.range_constexpr(PAIRS):
                                    ku = ld_global_u32(
                                        kt_addr
                                        + (Int32(p * 32) + lane).to(Int64) * Int64(4)
                                    )
                                    vu = ld_global_u32(
                                        vt_addr
                                        + (Int32(p * 32) + lane).to(Int64) * Int64(4)
                                    )
                                    kf0, kf1 = bfloat2_to_float2(ku)
                                    vf0, vf1 = bfloat2_to_float2(vu)
                                    kv_r[2 * p] = kf0
                                    kv_r[2 * p + 1] = kf1
                                    vv_r[2 * p] = vf0
                                    vv_r[2 * p + 1] = vf1
                                for gi in cutlass.range_constexpr(4):
                                    dot = Float32(0.0)
                                    for e in cutlass.range_constexpr(EL):
                                        dot = dot + kv_r[e] * q_arr[gi * EL + e]
                                    dot = warp_sum_f32(dot)
                                    mg = m_arr[gi]
                                    mn = fmax_f32(mg, dot)
                                    fc = exp_fast_f32(mg - mn)
                                    ww = exp_fast_f32(dot - mn)
                                    l_arr[gi] = l_arr[gi] * fc + ww
                                    m_arr[gi] = mn
                                    for e in cutlass.range_constexpr(EL):
                                        o_arr[gi * EL + e] = (
                                            o_arr[gi * EL + e] * fc + ww * vv_r[e]
                                        )
                                t = t + Int32(4)

                            if lane == Int32(0):
                                for gi in cutlass.range_constexpr(4):
                                    if Int32(gi) < n_g:
                                        sm_wm[
                                            warp_id * Int32(8) + g_base + Int32(gi)
                                        ] = m_arr[gi]
                                        sm_wl[
                                            warp_id * Int32(8) + g_base + Int32(gi)
                                        ] = l_arr[gi]

                            if cutlass.const_expr(MERGE_HEADS == 4):
                                for gi in cutlass.range_constexpr(4):
                                    for p in cutlass.range_constexpr(PAIRS):
                                        d_p = Int32(p * 64) + Int32(2) * lane
                                        sm_merge[
                                            (Int32(gi * 4) + warp_id) * Int32(D) + d_p
                                        ] = o_arr[gi * EL + 2 * p]
                                        sm_merge[
                                            (Int32(gi * 4) + warp_id) * Int32(D)
                                            + d_p
                                            + Int32(1)
                                        ] = o_arr[gi * EL + 2 * p + 1]
                                cute.arch.sync_threads()
                                if warp_id < n_g:
                                    k_w = warp_id
                                    g = g_base + k_w
                                    mw0 = Float32(sm_wm[Int32(0) + g])
                                    mw1 = Float32(sm_wm[Int32(8) + g])
                                    mw2 = Float32(sm_wm[Int32(16) + g])
                                    mw3 = Float32(sm_wm[Int32(24) + g])
                                    lw0 = Float32(sm_wl[Int32(0) + g])
                                    lw1 = Float32(sm_wl[Int32(8) + g])
                                    lw2 = Float32(sm_wl[Int32(16) + g])
                                    lw3 = Float32(sm_wl[Int32(24) + g])
                                    mg = fmax_f32(
                                        fmax_f32(mw0, mw1), fmax_f32(mw2, mw3)
                                    )
                                    fx0 = (
                                        exp_fast_f32(mw0 - mg)
                                        if (lw0 > Float32(0.0))
                                        else Float32(0.0)
                                    )
                                    fx1 = (
                                        exp_fast_f32(mw1 - mg)
                                        if (lw1 > Float32(0.0))
                                        else Float32(0.0)
                                    )
                                    fx2 = (
                                        exp_fast_f32(mw2 - mg)
                                        if (lw2 > Float32(0.0))
                                        else Float32(0.0)
                                    )
                                    fx3 = (
                                        exp_fast_f32(mw3 - mg)
                                        if (lw3 > Float32(0.0))
                                        else Float32(0.0)
                                    )
                                    lg = lw0 * fx0 + lw1 * fx1 + lw2 * fx2 + lw3 * fx3
                                    ex_off = (
                                        bh.to(Int64) * K_loc.to(Int64) + ex_id.to(Int64)
                                    ) * G.to(Int64) + g.to(Int64)
                                    if lane == Int32(0):
                                        sm_ex_m[g] = mg
                                        sm_ex_l[g] = lg
                                        st_global_f32(
                                            ws_m_ex.toint() + ex_off * Int64(4), mg
                                        )
                                        st_global_f32(
                                            ws_l_ex.toint() + ex_off * Int64(4), lg
                                        )
                                    o_dst_addr = ws_o_ex.toint() + ex_off * Int64(D * 4)
                                    for ds in cutlass.range_constexpr(D // 32):
                                        d_i = Int32(ds * 32) + lane
                                        ov = (
                                            Float32(
                                                sm_merge[
                                                    (k_w * Int32(4) + Int32(0))
                                                    * Int32(D)
                                                    + d_i
                                                ]
                                            )
                                            * fx0
                                            + Float32(
                                                sm_merge[
                                                    (k_w * Int32(4) + Int32(1))
                                                    * Int32(D)
                                                    + d_i
                                                ]
                                            )
                                            * fx1
                                            + Float32(
                                                sm_merge[
                                                    (k_w * Int32(4) + Int32(2))
                                                    * Int32(D)
                                                    + d_i
                                                ]
                                            )
                                            * fx2
                                            + Float32(
                                                sm_merge[
                                                    (k_w * Int32(4) + Int32(3))
                                                    * Int32(D)
                                                    + d_i
                                                ]
                                            )
                                            * fx3
                                        )
                                        st_global_f32(
                                            o_dst_addr + d_i.to(Int64) * Int64(4), ov
                                        )
                                cute.arch.sync_threads()
                            else:
                                for sub_i in cutlass.range_constexpr(2):
                                    sub = Int32(sub_i * 2)
                                    if sub < n_g:
                                        for p in cutlass.range_constexpr(PAIRS):
                                            d_p = Int32(p * 64) + Int32(2) * lane
                                            sm_merge[
                                                (Int32(0) + warp_id) * Int32(D) + d_p
                                            ] = o_arr[(sub_i * 2 + 0) * EL + 2 * p]
                                            sm_merge[
                                                (Int32(0) + warp_id) * Int32(D)
                                                + d_p
                                                + Int32(1)
                                            ] = o_arr[(sub_i * 2 + 0) * EL + 2 * p + 1]
                                            sm_merge[
                                                (Int32(4) + warp_id) * Int32(D) + d_p
                                            ] = o_arr[(sub_i * 2 + 1) * EL + 2 * p]
                                            sm_merge[
                                                (Int32(4) + warp_id) * Int32(D)
                                                + d_p
                                                + Int32(1)
                                            ] = o_arr[(sub_i * 2 + 1) * EL + 2 * p + 1]
                                        cute.arch.sync_threads()
                                        n_sub = (
                                            (n_g - sub)
                                            if ((n_g - sub) < Int32(2))
                                            else Int32(2)
                                        )
                                        if warp_id < n_sub:
                                            k_w = warp_id
                                            g = g_base + sub + k_w
                                            mw0 = Float32(sm_wm[Int32(0) + g])
                                            mw1 = Float32(sm_wm[Int32(8) + g])
                                            mw2 = Float32(sm_wm[Int32(16) + g])
                                            mw3 = Float32(sm_wm[Int32(24) + g])
                                            lw0 = Float32(sm_wl[Int32(0) + g])
                                            lw1 = Float32(sm_wl[Int32(8) + g])
                                            lw2 = Float32(sm_wl[Int32(16) + g])
                                            lw3 = Float32(sm_wl[Int32(24) + g])
                                            mg = fmax_f32(
                                                fmax_f32(mw0, mw1), fmax_f32(mw2, mw3)
                                            )
                                            fx0 = (
                                                exp_fast_f32(mw0 - mg)
                                                if (lw0 > Float32(0.0))
                                                else Float32(0.0)
                                            )
                                            fx1 = (
                                                exp_fast_f32(mw1 - mg)
                                                if (lw1 > Float32(0.0))
                                                else Float32(0.0)
                                            )
                                            fx2 = (
                                                exp_fast_f32(mw2 - mg)
                                                if (lw2 > Float32(0.0))
                                                else Float32(0.0)
                                            )
                                            fx3 = (
                                                exp_fast_f32(mw3 - mg)
                                                if (lw3 > Float32(0.0))
                                                else Float32(0.0)
                                            )
                                            lg = (
                                                lw0 * fx0
                                                + lw1 * fx1
                                                + lw2 * fx2
                                                + lw3 * fx3
                                            )
                                            ex_off = (
                                                bh.to(Int64) * K_loc.to(Int64)
                                                + ex_id.to(Int64)
                                            ) * G.to(Int64) + g.to(Int64)
                                            if lane == Int32(0):
                                                sm_ex_m[g] = mg
                                                sm_ex_l[g] = lg
                                                st_global_f32(
                                                    ws_m_ex.toint() + ex_off * Int64(4),
                                                    mg,
                                                )
                                                st_global_f32(
                                                    ws_l_ex.toint() + ex_off * Int64(4),
                                                    lg,
                                                )
                                            o_dst_addr = (
                                                ws_o_ex.toint() + ex_off * Int64(D * 4)
                                            )
                                            for ds in cutlass.range_constexpr(D // 32):
                                                d_i = Int32(ds * 32) + lane
                                                ov = (
                                                    Float32(
                                                        sm_merge[
                                                            (k_w * Int32(4) + Int32(0))
                                                            * Int32(D)
                                                            + d_i
                                                        ]
                                                    )
                                                    * fx0
                                                    + Float32(
                                                        sm_merge[
                                                            (k_w * Int32(4) + Int32(1))
                                                            * Int32(D)
                                                            + d_i
                                                        ]
                                                    )
                                                    * fx1
                                                    + Float32(
                                                        sm_merge[
                                                            (k_w * Int32(4) + Int32(2))
                                                            * Int32(D)
                                                            + d_i
                                                        ]
                                                    )
                                                    * fx2
                                                    + Float32(
                                                        sm_merge[
                                                            (k_w * Int32(4) + Int32(3))
                                                            * Int32(D)
                                                            + d_i
                                                        ]
                                                    )
                                                    * fx3
                                                )
                                                st_global_f32(
                                                    o_dst_addr
                                                    + d_i.to(Int64) * Int64(4),
                                                    ov,
                                                )
                                        cute.arch.sync_threads()
            else:
                if tid < G:
                    ex_off = (bh.to(Int64) * K_loc.to(Int64) + ex_id.to(Int64)) * G.to(
                        Int64
                    ) + tid.to(Int64)
                    st_global_f32(ws_m_ex.toint() + ex_off * Int64(4), Float32(-1e30))
                    st_global_f32(ws_l_ex.toint() + ex_off * Int64(4), Float32(0.0))

        g0 = Int32(2) * tg
        g1 = g0 + Int32(1)
        qn0 = Float32(sm_qn[g0])
        qn1 = Float32(sm_qn[g1])
        m_far0, l_far0, u_far0 = Float32(-1e30), Float32(0.0), Float32(-1e30)
        m_far1, l_far1, u_far1 = Float32(-1e30), Float32(0.0), Float32(-1e30)

        # 3. Strided 4-Cell Round-Robin Far Pass-1 Loop
        if (split_id < M_far) & (split_id * Int32(4) < C_b):
            q_gid_off = gid * Int32(D)
            if cutlass.const_expr(D == 256):
                if warp_id == Int32(0):
                    for kt in cutlass.range_constexpr(K_TILES):
                        kb0 = Int32(kt * 32) + Int32(4) * tg
                        kb1 = kb0 + Int32(16)
                        bq0 = pack_f32x2_to_half2(
                            Float32(sm_q[q_gid_off + kb0 + Int32(0)]),
                            Float32(sm_q[q_gid_off + kb0 + Int32(1)]),
                        )
                        bq1 = pack_f32x2_to_half2(
                            Float32(sm_q[q_gid_off + kb0 + Int32(2)]),
                            Float32(sm_q[q_gid_off + kb0 + Int32(3)]),
                        )
                        bq2 = pack_f32x2_to_half2(
                            Float32(sm_q[q_gid_off + kb1 + Int32(0)]),
                            Float32(sm_q[q_gid_off + kb1 + Int32(1)]),
                        )
                        bq3 = pack_f32x2_to_half2(
                            Float32(sm_q[q_gid_off + kb1 + Int32(2)]),
                            Float32(sm_q[q_gid_off + kb1 + Int32(3)]),
                        )
                        st_shared_v2_u32(
                            sm_merge_addr
                            + (Int32((kt * 2 + 0) * 32) + lane) * Int32(8),
                            bq0,
                            bq1,
                        )
                        st_shared_v2_u32(
                            sm_merge_addr
                            + (Int32((kt * 2 + 1) * 32) + lane) * Int32(8),
                            bq2,
                            bq3,
                        )
                cute.arch.sync_threads()
            else:
                for kt in cutlass.range_constexpr(K_TILES):
                    kb0 = Int32(kt * 32) + Int32(4) * tg
                    kb1 = kb0 + Int32(16)
                    B_q[kt * 4 + 0] = pack_f32x2_to_half2(
                        Float32(sm_q[q_gid_off + kb0 + Int32(0)]),
                        Float32(sm_q[q_gid_off + kb0 + Int32(1)]),
                    )
                    B_q[kt * 4 + 1] = pack_f32x2_to_half2(
                        Float32(sm_q[q_gid_off + kb0 + Int32(2)]),
                        Float32(sm_q[q_gid_off + kb0 + Int32(3)]),
                    )
                    B_q[kt * 4 + 2] = pack_f32x2_to_half2(
                        Float32(sm_q[q_gid_off + kb1 + Int32(0)]),
                        Float32(sm_q[q_gid_off + kb1 + Int32(1)]),
                    )
                    B_q[kt * 4 + 3] = pack_f32x2_to_half2(
                        Float32(sm_q[q_gid_off + kb1 + Int32(2)]),
                        Float32(sm_q[q_gid_off + kb1 + Int32(3)]),
                    )

            cache_kmsb = (BH.to(Int64) * C.to(Int64) * Int64(8 * D)) <= Int64(72 << 20)
            qu8_w_off = (((gid & Int32(3)) << Int32(1)) | (gid >> Int32(2))).to(
                Int64
            ) * Int64(4)
            qu8_lo1 = (gid & Int32(1)) != Int32(0)
            qu8_hi1 = (gid & Int32(2)) != Int32(0)

            base = split_id * Int32(4)
            while base < C_b:
                c = base + warp_id
                if c < C_b:
                    cf = bh.to(Int64) * C.to(Int64) + c.to(Int64)
                    if cutlass.const_expr(self.paged):
                        pp = ld_global_u32(
                            page_table.toint()
                            + (
                                b_req.to(Int64) * max_pages.to(Int64)
                                + (c >> Int32(4)).to(Int64)
                            )
                            * Int64(4)
                        ).to(Int32)
                        phys_cf = (
                            pp.to(Int64) * H_kv.to(Int64) + h_kv.to(Int64)
                        ) * Int64(16) + (c & Int32(15)).to(Int64)
                    else:
                        phys_cf = cf

                    p1_addr = plane_p1.toint() + phys_cf * Int64(P1_STRIDE)
                    k_msb_addr = p1_addr + Int64(2 * D)
                    s_K_addr = p1_addr + Int64(10 * D)
                    k_err_addr = p1_addr + Int64(10 * D + 64)

                    w_pref0 = Uint32(0)
                    w_pref1 = Uint32(0)
                    if cache_kmsb:
                        w_pref0 = ld_global_u32(k_msb_addr + lane.to(Int64) * Int64(4))
                        w_pref1 = ld_global_u32(
                            k_msb_addr + (Int32(32) + lane).to(Int64) * Int64(4)
                        )
                    else:
                        w_pref0 = ld_global_cs_u32(
                            k_msb_addr + lane.to(Int64) * Int64(4)
                        )
                        w_pref1 = ld_global_cs_u32(
                            k_msb_addr + (Int32(32) + lane).to(Int64) * Int64(4)
                        )

                    if cutlass.const_expr(D == 128):
                        u2x, u2y = ld_global_cs_v2_u32(
                            p1_addr + lane.to(Int64) * Int64(8)
                        )
                        kf0, kf1 = bfloat2_to_float2(u2x)
                        kf2, kf3 = bfloat2_to_float2(u2y)
                        kb_v[0], kb_v[1], kb_v[2], kb_v[3] = kf0, kf1, kf2, kf3
                    else:
                        for p in cutlass.range_constexpr(PAIRS):
                            u32_k = ld_global_cs_u32(
                                p1_addr + (Int32(p * 32) + lane).to(Int64) * Int64(4)
                            )
                            kf0, kf1 = bfloat2_to_float2(u32_k)
                            kb_v[2 * p] = kf0
                            kb_v[2 * p + 1] = kf1

                    sc_g0 = Float32(0.0)
                    sc_g1 = Float32(0.0)
                    g_it = Int32(0)
                    while g_it < G:
                        if cutlass.const_expr(D == 128):
                            qx, qy, qz, qw = ld_shared_v4_f32(
                                sm_q_addr
                                + (g_it * Int32(128) + Int32(4) * lane) * Int32(4)
                            )
                            dot_kb = warp_sum_f32(
                                kb_v[0] * qx
                                + kb_v[1] * qy
                                + kb_v[2] * qz
                                + kb_v[3] * qw
                            )
                        else:
                            dot_kb = Float32(0.0)
                            for p in cutlass.range_constexpr(PAIRS):
                                d_p = Int32(p * 64) + Int32(2) * lane
                                dot_kb = dot_kb + fma_rn_f32(
                                    kb_v[2 * p + 1],
                                    Float32(sm_q[g_it * Int32(D) + d_p + Int32(1)]),
                                    kb_v[2 * p] * Float32(sm_q[g_it * Int32(D) + d_p]),
                                )
                            dot_kb = warp_sum_f32(dot_kb)
                        if g_it == g0:
                            sc_g0 = dot_kb
                        if g_it == g1:
                            sc_g1 = dot_kb
                        g_it = g_it + Int32(1)

                    st00, st01, st02, st03 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    st10, st11, st12, st13 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    u_g0 = Float32(-1e30)
                    u_g1 = Float32(-1e30)

                    for mt in cutlass.range_constexpr(2):
                        d0, d1, d2, d3 = (
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                            Float32(0.0),
                        )
                        for kt in cutlass.range_constexpr(K_TILES):
                            w = w_pref0
                            w_pref0 = w_pref1
                            next2 = mt * K_TILES + kt + 2
                            if cutlass.const_expr(next2 < 2 * K_TILES):
                                next_addr = k_msb_addr + (Int32(next2 * 32) + lane).to(
                                    Int64
                                ) * Int64(4)
                                if cache_kmsb:
                                    w_pref1 = ld_global_u32(next_addr)
                                else:
                                    w_pref1 = ld_global_cs_u32(next_addr)
                            a0 = byte_perm(
                                Uint32(K_MSB_FP8_LUT),
                                Uint32(0),
                                (w & Uint32(0x3333)).to(Int32),
                            )
                            a1 = byte_perm(
                                Uint32(K_MSB_FP8_LUT),
                                Uint32(0),
                                ((w >> Uint32(2)) & Uint32(0x3333)).to(Int32),
                            )
                            a2 = byte_perm(
                                Uint32(K_MSB_FP8_LUT),
                                Uint32(0),
                                ((w >> Uint32(16)) & Uint32(0x3333)).to(Int32),
                            )
                            a3 = byte_perm(
                                Uint32(K_MSB_FP8_LUT),
                                Uint32(0),
                                ((w >> Uint32(18)) & Uint32(0x3333)).to(Int32),
                            )
                            a0_lo, a0_hi = fp8x4_e4m3_to_half2x2(a0)
                            a1_lo, a1_hi = fp8x4_e4m3_to_half2x2(a1)
                            if cutlass.const_expr(D == 256):
                                bq0, bq1 = ld_shared_v2_u32(
                                    sm_merge_addr
                                    + (Int32((kt * 2 + 0) * 32) + lane) * Int32(8)
                                )
                                bq2, bq3 = ld_shared_v2_u32(
                                    sm_merge_addr
                                    + (Int32((kt * 2 + 1) * 32) + lane) * Int32(8)
                                )
                            else:
                                bq0, bq1 = B_q[kt * 4 + 0], B_q[kt * 4 + 1]
                                bq2, bq3 = B_q[kt * 4 + 2], B_q[kt * 4 + 3]
                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                d0, d1, d2, d3, a0_lo, a1_lo, a0_hi, a1_hi, bq0, bq1
                            )
                            a2_lo, a2_hi = fp8x4_e4m3_to_half2x2(a2)
                            a3_lo, a3_hi = fp8x4_e4m3_to_half2x2(a3)
                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                d0, d1, d2, d3, a2_lo, a3_lo, a2_hi, a3_hi, bq2, bq3
                            )

                        tok0 = Int32(mt * 16) + gid
                        tok1 = tok0 + Int32(8)
                        sk0 = f16_bits_to_f32(
                            ld_global_cs_u16_zext(s_K_addr + tok0.to(Int64) * Int64(2))
                        )
                        sk1 = f16_bits_to_f32(
                            ld_global_cs_u16_zext(s_K_addr + tok1.to(Int64) * Int64(2))
                        )
                        ke0 = f16_bits_to_f32(
                            ld_global_cs_u16_zext(
                                k_err_addr + tok0.to(Int64) * Int64(2)
                            )
                        )
                        ke1 = f16_bits_to_f32(
                            ld_global_cs_u16_zext(
                                k_err_addr + tok1.to(Int64) * Int64(2)
                            )
                        )

                        s00 = sc_g0 + d0 * sk0
                        s01 = sc_g1 + d1 * sk0
                        s10 = sc_g0 + d2 * sk1
                        s11 = sc_g1 + d3 * sk1
                        sig00, sig01 = qn0 * ke0, qn1 * ke0
                        sig10, sig11 = qn0 * ke1, qn1 * ke1

                        t0 = s00 + fmin_f32(Float32(0.5) * sig00 * sig00, Float32(1.0))
                        t1 = s10 + fmin_f32(Float32(0.5) * sig10 * sig10, Float32(1.0))
                        t2 = s01 + fmin_f32(Float32(0.5) * sig01 * sig01, Float32(1.0))
                        t3 = s11 + fmin_f32(Float32(0.5) * sig11 * sig11, Float32(1.0))
                        if cutlass.const_expr(mt == 0):
                            st00, st01, st10, st11 = t0, t1, t2, t3
                        else:
                            st02, st03, st12, st13 = t0, t1, t2, t3

                        u_g0 = fmax_f32(
                            u_g0,
                            fmax_f32(
                                s00 + Float32(3.5) * sig00, s10 + Float32(3.5) * sig10
                            ),
                        )
                        u_g1 = fmax_f32(
                            u_g1,
                            fmax_f32(
                                s01 + Float32(3.5) * sig01, s11 + Float32(3.5) * sig11
                            ),
                        )

                    mc0 = fmax_f32(fmax_f32(st00, st01), fmax_f32(st02, st03))
                    mc1 = fmax_f32(fmax_f32(st10, st11), fmax_f32(st12, st13))
                    for sh in cutlass.range_constexpr(3):
                        mask = 4 << sh
                        mc0 = fmax_f32(
                            mc0, cute.arch.shuffle_sync_bfly(mc0, offset=mask)
                        )
                        mc1 = fmax_f32(
                            mc1, cute.arch.shuffle_sync_bfly(mc1, offset=mask)
                        )
                        u_g0 = fmax_f32(
                            u_g0, cute.arch.shuffle_sync_bfly(u_g0, offset=mask)
                        )
                        u_g1 = fmax_f32(
                            u_g1, cute.arch.shuffle_sync_bfly(u_g1, offset=mask)
                        )

                    e00, e01 = exp_fast_f32(st00 - mc0), exp_fast_f32(st01 - mc0)
                    e02, e03 = exp_fast_f32(st02 - mc0), exp_fast_f32(st03 - mc0)
                    e10, e11 = exp_fast_f32(st10 - mc1), exp_fast_f32(st11 - mc1)
                    e12, e13 = exp_fast_f32(st12 - mc1), exp_fast_f32(st13 - mc1)

                    sum0 = e00 + e01 + e02 + e03
                    sum1 = e10 + e11 + e12 + e13
                    sq0 = e00 * e00 + e01 * e01 + e02 * e02 + e03 * e03
                    sq1 = e10 * e10 + e11 * e11 + e12 * e12 + e13 * e13
                    for sh in cutlass.range_constexpr(3):
                        mask = 4 << sh
                        sum0 = sum0 + cute.arch.shuffle_sync_bfly(sum0, offset=mask)
                        sum1 = sum1 + cute.arch.shuffle_sync_bfly(sum1, offset=mask)
                        sq0 = sq0 + cute.arch.shuffle_sync_bfly(sq0, offset=mask)
                        sq1 = sq1 + cute.arch.shuffle_sync_bfly(sq1, offset=mask)

                    sum0_c = fmax_f32(sum0, Float32(1e-30))
                    sum1_c = fmax_f32(sum1, Float32(1e-30))
                    inv_s0 = div_rn_f32(Float32(1.0), sum0_c)
                    inv_s1 = div_rn_f32(Float32(1.0), sum1_c)
                    ell0 = mc0 + log_fast_f32(sum0_c)
                    ell1 = mc1 + log_fast_f32(sum1_c)
                    d2_0 = fmax_f32(
                        Float32(32.0) * sq0 * (inv_s0 * inv_s0) - Float32(1.0),
                        Float32(0.0),
                    )
                    d2_1 = fmax_f32(
                        Float32(32.0) * sq1 * (inv_s1 * inv_s1) - Float32(1.0),
                        Float32(0.0),
                    )

                    # Zero-SMEM, zero-bank-conflict 2-step warp-shuffle prmt.b32 transpose for ws_q_u8!
                    p0 = (
                        f32_to_u32_rn(fmin_f32(Float32(255.0) * e00, Float32(255.0)))
                        | (
                            f32_to_u32_rn(
                                fmin_f32(Float32(255.0) * e01, Float32(255.0))
                            )
                            << Uint32(8)
                        )
                        | (
                            f32_to_u32_rn(
                                fmin_f32(Float32(255.0) * e02, Float32(255.0))
                            )
                            << Uint32(16)
                        )
                        | (
                            f32_to_u32_rn(
                                fmin_f32(Float32(255.0) * e03, Float32(255.0))
                            )
                            << Uint32(24)
                        )
                    )
                    q0_s = cute.arch.shuffle_sync_bfly(p0.to(Int32), offset=4).to(
                        Uint32
                    )
                    r0_s = byte_perm(
                        q0_s if qu8_lo1 else p0,
                        p0 if qu8_lo1 else q0_s,
                        Int32(0x7351) if qu8_lo1 else Int32(0x6240),
                    )
                    s0_s = cute.arch.shuffle_sync_bfly(r0_s.to(Int32), offset=8).to(
                        Uint32
                    )
                    w0_u = byte_perm(
                        s0_s if qu8_hi1 else r0_s,
                        r0_s if qu8_hi1 else s0_s,
                        Int32(0x7632) if qu8_hi1 else Int32(0x5410),
                    )
                    p1 = (
                        f32_to_u32_rn(fmin_f32(Float32(255.0) * e10, Float32(255.0)))
                        | (
                            f32_to_u32_rn(
                                fmin_f32(Float32(255.0) * e11, Float32(255.0))
                            )
                            << Uint32(8)
                        )
                        | (
                            f32_to_u32_rn(
                                fmin_f32(Float32(255.0) * e12, Float32(255.0))
                            )
                            << Uint32(16)
                        )
                        | (
                            f32_to_u32_rn(
                                fmin_f32(Float32(255.0) * e13, Float32(255.0))
                            )
                            << Uint32(24)
                        )
                    )
                    q1_s = cute.arch.shuffle_sync_bfly(p1.to(Int32), offset=4).to(
                        Uint32
                    )
                    r1_s = byte_perm(
                        q1_s if qu8_lo1 else p1,
                        p1 if qu8_lo1 else q1_s,
                        Int32(0x7351) if qu8_lo1 else Int32(0x6240),
                    )
                    s1_s = cute.arch.shuffle_sync_bfly(r1_s.to(Int32), offset=8).to(
                        Uint32
                    )
                    w1_u = byte_perm(
                        s1_s if qu8_hi1 else r1_s,
                        r1_s if qu8_hi1 else s1_s,
                        Int32(0x7632) if qu8_hi1 else Int32(0x5410),
                    )
                    qu8_dst_addr = ws_q_u8.toint() + cf * G.to(Int64) * Int64(32)
                    if g0 < G:
                        st_global_cs_u32(
                            qu8_dst_addr + g0.to(Int64) * Int64(32) + qu8_w_off, w0_u
                        )
                    if g1 < G:
                        st_global_cs_u32(
                            qu8_dst_addr + g1.to(Int64) * Int64(32) + qu8_w_off, w1_u
                        )

                    if gid == Int32(0):
                        if g0 < G:
                            st_global_v4_f32(
                                ws_meta.toint()
                                + (cf * G.to(Int64) + g0.to(Int64)) * Int64(16),
                                ell0,
                                u_g0,
                                f16_bits_to_f32(f32_to_f16_bits(d2_0)),
                                sc_g0,
                            )
                            mn0 = fmax_f32(m_far0, ell0)
                            l_far0 = l_far0 * exp_fast_f32(m_far0 - mn0) + exp_fast_f32(
                                ell0 - mn0
                            )
                            m_far0 = mn0
                            u_far0 = fmax_f32(u_far0, u_g0)
                        if g1 < G:
                            st_global_v4_f32(
                                ws_meta.toint()
                                + (cf * G.to(Int64) + g1.to(Int64)) * Int64(16),
                                ell1,
                                u_g1,
                                f16_bits_to_f32(f32_to_f16_bits(d2_1)),
                                sc_g1,
                            )
                            mn1 = fmax_f32(m_far1, ell1)
                            l_far1 = l_far1 * exp_fast_f32(m_far1 - mn1) + exp_fast_f32(
                                ell1 - mn1
                            )
                            m_far1 = mn1
                            u_far1 = fmax_f32(u_far1, u_g1)
                base = base + M_far * Int32(4)

        if gid == Int32(0):
            sm_wm[warp_id * Int32(8) + g0] = m_far0
            sm_wl[warp_id * Int32(8) + g0] = l_far0
            sm_wu[warp_id * Int32(8) + g0] = u_far0
            sm_wm[warp_id * Int32(8) + g1] = m_far1
            sm_wl[warp_id * Int32(8) + g1] = l_far1
            sm_wu[warp_id * Int32(8) + g1] = u_far1
        cute.arch.sync_threads()

        if tid < G:
            g = tid
            mg = Float32(sm_ex_m[g])
            lg = Float32(sm_ex_l[g])
            ug = mg
            for w in cutlass.range_constexpr(4):
                mw = Float32(sm_wm[Int32(w * 8) + g])
                lw = Float32(sm_wl[Int32(w * 8) + g])
                ug = fmax_f32(ug, Float32(sm_wu[Int32(w * 8) + g]))
                if lw > Float32(0.0):
                    mn = fmax_f32(mg, mw)
                    lg = lg * exp_fast_f32(mg - mn) + lw * exp_fast_f32(mw - mn)
                    mg = mn
            ch_off = (
                (bh.to(Int64) * G.to(Int64) + g.to(Int64)) * M_splits.to(Int64)
                + split_id.to(Int64)
            ) * Int64(4)
            st_global_f32(ws_m_chunk.toint() + ch_off, mg)
            st_global_f32(ws_l_chunk.toint() + ch_off, lg)
            st_global_f32(ws_u_chunk.toint() + ch_off, ug)


# ============================================================================
# KERNEL 1.5: Adaptive 32/256-Thread Coalesced Online-Softmax Head Stats Reducer
#   Grid: (B * H_kv, G, 1), Block: (32, 1, 1) or (256, 1, 1)
# ============================================================================


class ReduceP1V3Kernel:
    def __init__(self, block_size: int = 32):
        assert block_size in (32, 256)
        self.block_size = int(block_size)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        G: Int32,
        M1: Int32,
        has_om: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, H_kv, G, M1, has_om).launch(
            grid=(BH, G, 1), block=(self.block_size, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        G: Int32,
        M1: Int32,
        has_om: Int32,
    ):
        (
            ws_m_chunk,
            ws_l_chunk,
            ws_u_chunk,
            ws_q_norm,
            omega_rms,
            ws_head_stats,
            ws_head_om,
        ) = ptrs

        BS = self.block_size
        bh = Int32(cute.arch.block_idx()[0])
        g = Int32(cute.arch.block_idx()[1])
        h_kv = bh - (bh // H_kv) * H_kv
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        base = (bh.to(Int64) * G.to(Int64) + g.to(Int64)) * M1.to(Int64)

        mg = Float32(-1e30)
        lg = Float32(0.0)
        ug = Float32(-1e30)
        s = tid
        while s < M1:
            off_b = (base + s.to(Int64)) * Int64(4)
            ls = ld_global_f32(ws_l_chunk.toint() + off_b)
            if ls != Float32(0.0):
                ms = ld_global_f32(ws_m_chunk.toint() + off_b)
                us = ld_global_f32(ws_u_chunk.toint() + off_b)
                if lg != Float32(0.0):
                    mn = fmax_f32(mg, ms)
                    lg = lg * exp_fast_f32(mg - mn) + ls * exp_fast_f32(ms - mn)
                    mg = mn
                    ug = fmax_f32(ug, us)
                else:
                    mg = ms
                    lg = ls
                    ug = us
            s = s + Int32(BS)

        for sh in cutlass.range_constexpr(5):
            off = 16 >> sh
            mo = cute.arch.shuffle_sync_bfly(mg, offset=off)
            lo = cute.arch.shuffle_sync_bfly(lg, offset=off)
            uo = cute.arch.shuffle_sync_bfly(ug, offset=off)
            if lo != Float32(0.0):
                if lg != Float32(0.0):
                    mn = fmax_f32(mg, mo)
                    lg = lg * exp_fast_f32(mg - mn) + lo * exp_fast_f32(mo - mn)
                    mg = mn
                    ug = fmax_f32(ug, uo)
                else:
                    mg = mo
                    lg = lo
                    ug = uo

        if cutlass.const_expr(BS == 32):
            if lane == Int32(0):
                m_ref = (
                    (mg + fmin_f32(fmax_f32(ug - mg, Float32(0.0)), Float32(60.0)))
                    if (lg != Float32(0.0))
                    else Float32(0.0)
                )
                idx8 = bh.to(Int64) * Int64(8) + g.to(Int64)
                qn = ld_global_f32(ws_q_norm.toint() + idx8 * Int64(4))
                st_global_v4_f32(
                    ws_head_stats.toint() + idx8 * Int64(16), mg, lg, m_ref, qn
                )
                om = Float32(1.0)
                if has_om != Int32(0):
                    om = ld_global_f32(
                        omega_rms.toint() + (h_kv * G + g).to(Int64) * Int64(4)
                    )
                st_global_f32(ws_head_om.toint() + idx8 * Int64(4), om)
        else:
            alloc = cutlass.memory.SmemAllocator()
            sm_m = alloc.allocate_tensor(
                Float32, cute.make_layout((8,)), byte_alignment=16
            )
            sm_l = alloc.allocate_tensor(
                Float32, cute.make_layout((8,)), byte_alignment=16
            )
            sm_u = alloc.allocate_tensor(
                Float32, cute.make_layout((8,)), byte_alignment=16
            )
            if lane == Int32(0):
                sm_m[warp_id] = mg
                sm_l[warp_id] = lg
                sm_u[warp_id] = ug
            cute.arch.sync_threads()
            if warp_id == Int32(0):
                mg = Float32(-1e30)
                lg = Float32(0.0)
                ug = Float32(-1e30)
                if lane < Int32(8):
                    mg = Float32(sm_m[lane])
                    lg = Float32(sm_l[lane])
                    ug = Float32(sm_u[lane])
                for sh in cutlass.range_constexpr(3):
                    off = 4 >> sh
                    mo = cute.arch.shuffle_sync_bfly(mg, offset=off)
                    lo = cute.arch.shuffle_sync_bfly(lg, offset=off)
                    uo = cute.arch.shuffle_sync_bfly(ug, offset=off)
                    if lo != Float32(0.0):
                        if lg != Float32(0.0):
                            mn = fmax_f32(mg, mo)
                            lg = lg * exp_fast_f32(mg - mn) + lo * exp_fast_f32(mo - mn)
                            mg = mn
                            ug = fmax_f32(ug, uo)
                        else:
                            mg = mo
                            lg = lo
                            ug = uo
                if lane == Int32(0):
                    m_ref = (
                        (mg + fmin_f32(fmax_f32(ug - mg, Float32(0.0)), Float32(60.0)))
                        if (lg != Float32(0.0))
                        else Float32(0.0)
                    )
                    idx8 = bh.to(Int64) * Int64(8) + g.to(Int64)
                    qn = ld_global_f32(ws_q_norm.toint() + idx8 * Int64(4))
                    st_global_v4_f32(
                        ws_head_stats.toint() + idx8 * Int64(16), mg, lg, m_ref, qn
                    )
                    om = Float32(1.0)
                    if has_om != Int32(0):
                        om = ld_global_f32(
                            omega_rms.toint() + (h_kv * G + g).to(Int64) * Int64(4)
                        )
                    st_global_f32(ws_head_om.toint() + idx8 * Int64(4), om)


# ============================================================================
# KERNEL 2: Zero-o_acc Multi-Wave Fixed-Exponent Striped-Atomic Pass-2 (1 cell/warp!)
#   Grid: (B * H_kv, M2, 1), Block: (128, 1, 1) (4 warps)
# ============================================================================


@cute.jit
def _pass2_eval_cell_tiers(
    D_val: cutlass.Constexpr,
    page_tiled: cutlass.Constexpr,
    plane_p1,
    plane_mo,
    plane_v,
    s_V,
    plane_k_lsb,
    ws_q_g,
    ws_meta,
    ws_q_u8,
    ws_l_acc,
    ws_o_acc,
    ws_tier_cnt,
    sm_vb,
    sm_vb_addr: Int32,
    sm_p2_addr: Int32,
    sm_meta_addr: Int32,
    bh: Int32,
    G: Int32,
    warp_id: Int32,
    lane: Int32,
    gid: Int32,
    tg: Int32,
    g0: Int32,
    g1: Int32,
    cf: Int64,
    phys_cf: Int64,
    c_in_cta: Int32,
    stripe: Int32,
    m_ref_lane: Float32,
    ell_lane: Float32,
    ell_g0: Float32,
    ell_g1: Float32,
    tier: Int32,
    record_tiers: Int32,
):
    D = D_val
    D_TILES = D // 16
    K_TILES = D // 32
    PAIRS = D // 64
    CH = D // 32
    P1_STRIDE = 2 * D + 8 * D + 64 + 64

    if (record_tiers != Int32(0)) & (lane == Int32(0)):
        _ = atomic_add_global_u64(
            ws_tier_cnt.toint() + tier.to(Int64) * Int64(8), Int64(1)
        )

    if tier <= Int32(1):
        # ---- TIER 0 (Pruned) & TIER 1 (Monopole): preserve Pass-1 coarse denominator mass ----
        # Tier 0 skips all V-plane loads and ws_o_acc atomics while retaining softmax denominator
        # normalization (critical for high-mass / low-V cells such as V ~= 0 and return_lse parity).
        w_lane = (
            exp_fast_f32(fmin_f32(ell_lane - m_ref_lane, Float32(75.0)))
            if (lane < G)
            else Float32(0.0)
        )
        if (lane < G) & (w_lane > Float32(0.0)):
            l_idx = (bh.to(Int64) * Int64(S_ACC) + stripe.to(Int64)) * G.to(
                Int64
            ) + lane.to(Int64)
            red_add_global_f32(ws_l_acc.toint() + l_idx * Int64(4), w_lane)
        if tier == Int32(1):
            # ---- TIER 1: Monopole -> unit-stride coalesced REDG v_bar reduction ----
            vb16_addr = plane_mo.toint() + phys_cf * Int64(D * 2)
            my_vb_off_t1 = warp_id * Int32(D)
            for k_i in cutlass.range_constexpr(CH):
                sm_vb[my_vb_off_t1 + Int32(k_i * 32) + lane] = bf16_bits_to_f32(
                    ld_global_cs_u16_zext(
                        vb16_addr + (Int32(k_i * 32) + lane).to(Int64) * Int64(2)
                    )
                )
            g_it = Int32(0)
            while g_it < G:
                wg = cute.arch.shuffle_sync(w_lane, g_it)
                o_idx = (bh.to(Int64) * Int64(S_ACC) + stripe.to(Int64)) * G.to(
                    Int64
                ) + g_it.to(Int64)
                odst_addr = ws_o_acc.toint() + o_idx * Int64(D * 4)
                for k_i in cutlass.range_constexpr(CH):
                    red_add_global_f32(
                        odst_addr + (Int32(k_i * 32) + lane).to(Int64) * Int64(4),
                        wg * Float32(sm_vb[my_vb_off_t1 + Int32(k_i * 32) + lane]),
                    )
                g_it = g_it + Int32(1)
    else:
        if tier >= Int32(2):
            # ---- UNIFIED TIER-1 (tier==2) & TIER-2 (tier==3) -> Exact FP16 K-Permuted V^T @ P^T ----
            my_vb_off = warp_id * Int32(D)
            pv_addr = plane_v.toint() + phys_cf * Int64(D_TILES * 2 * 32 * 4)

            wv0_a, wv1_a = Uint32(0), Uint32(0)
            wv0_b, wv1_b = Uint32(0), Uint32(0)
            B_p00, B_p01, B_p10, B_p11 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)

            if tier == Int32(2):
                wv0_a = ld_global_cs_u32(pv_addr + lane.to(Int64) * Int64(4))
                wv1_a = ld_global_cs_u32(
                    pv_addr + (Int32(32) + lane).to(Int64) * Int64(4)
                )
                if cutlass.const_expr(D_TILES > 1):
                    wv0_b = ld_global_cs_u32(
                        pv_addr + (Int32(64) + lane).to(Int64) * Int64(4)
                    )
                    wv1_b = ld_global_cs_u32(
                        pv_addr + (Int32(96) + lane).to(Int64) * Int64(4)
                    )

                vb32_addr = plane_mo.toint() + phys_cf * Int64(D * 2)
                if cutlass.const_expr(D == 128):
                    u2x, u2y = ld_global_cs_v2_u32(
                        vb32_addr + lane.to(Int64) * Int64(8)
                    )
                    f0, f1 = bfloat2_to_float2(u2x)
                    f2, f3 = bfloat2_to_float2(u2y)
                    st_shared_v4_f32(
                        sm_vb_addr + (my_vb_off + Int32(4) * lane) * Int32(4),
                        f0,
                        f1,
                        f2,
                        f3,
                    )
                else:
                    for p in cutlass.range_constexpr(PAIRS):
                        fa, fb = bfloat2_to_float2(
                            ld_global_cs_u32(
                                vb32_addr + (Int32(p * 32) + lane).to(Int64) * Int64(4)
                            )
                        )
                        sm_vb[
                            my_vb_off + Int32(p * 64) + Int32(2) * lane + Int32(0)
                        ] = fa
                        sm_vb[
                            my_vb_off + Int32(p * 64) + Int32(2) * lane + Int32(1)
                        ] = fb

                qa = Uint32(0)
                qb = Uint32(0)
                sva_x, sva_y = Uint32(0), Uint32(0)
                svb_x, svb_y = Uint32(0), Uint32(0)
                qs = Float32(0.0)
                if gid < G:
                    qu32_addr = ws_q_u8.toint() + (
                        cf * G.to(Int64) + gid.to(Int64)
                    ) * Int64(32)
                    qa = ld_global_cs_u32(qu32_addr + tg.to(Int64) * Int64(4))
                    qb = ld_global_cs_u32(
                        qu32_addr + (Int32(4) + tg).to(Int64) * Int64(4)
                    )
                    sv64_addr = s_V.toint() + phys_cf * Int64(64)
                    sva_x, sva_y = ld_global_cs_v2_u32(
                        sv64_addr + tg.to(Int64) * Int64(8)
                    )
                    svb_x, svb_y = ld_global_cs_v2_u32(
                        sv64_addr + (Int32(4) + tg).to(Int64) * Int64(8)
                    )
                    qs = (
                        (qa & Uint32(0xFF)).to(Float32)
                        + ((qa >> Uint32(8)) & Uint32(0xFF)).to(Float32)
                        + ((qa >> Uint32(16)) & Uint32(0xFF)).to(Float32)
                        + ((qa >> Uint32(24)) & Uint32(0xFF)).to(Float32)
                        + (qb & Uint32(0xFF)).to(Float32)
                        + ((qb >> Uint32(8)) & Uint32(0xFF)).to(Float32)
                        + ((qb >> Uint32(16)) & Uint32(0xFF)).to(Float32)
                        + ((qb >> Uint32(24)) & Uint32(0xFF)).to(Float32)
                    )
                qs = qs + cute.arch.shuffle_sync_bfly(qs, offset=1)
                qs = qs + cute.arch.shuffle_sync_bfly(qs, offset=2)
                if gid < G:
                    inv_qs = div_rn_f32(Float32(1.0), fmax_f32(qs, Float32(1.0)))
                    s0, s1 = unpack_half2_to_f32x2(sva_x)
                    B_p00 = pack_f32x2_to_half2(
                        (qa & Uint32(0xFF)).to(Float32) * inv_qs * s0,
                        ((qa >> Uint32(8)) & Uint32(0xFF)).to(Float32) * inv_qs * s1,
                    )
                    s2, s3 = unpack_half2_to_f32x2(sva_y)
                    B_p01 = pack_f32x2_to_half2(
                        ((qa >> Uint32(16)) & Uint32(0xFF)).to(Float32) * inv_qs * s2,
                        ((qa >> Uint32(24)) & Uint32(0xFF)).to(Float32) * inv_qs * s3,
                    )
                    s4, s5 = unpack_half2_to_f32x2(svb_x)
                    B_p10 = pack_f32x2_to_half2(
                        (qb & Uint32(0xFF)).to(Float32) * inv_qs * s4,
                        ((qb >> Uint32(8)) & Uint32(0xFF)).to(Float32) * inv_qs * s5,
                    )
                    s6, s7 = unpack_half2_to_f32x2(svb_y)
                    B_p11 = pack_f32x2_to_half2(
                        ((qb >> Uint32(16)) & Uint32(0xFF)).to(Float32) * inv_qs * s6,
                        ((qb >> Uint32(24)) & Uint32(0xFF)).to(Float32) * inv_qs * s7,
                    )
                cute.arch.sync_warp()
            else:
                # Tier-2: Reuse <q_g, k_bar_c> from sm_meta.w (page-tiled) or L1-hot ws_meta.w + 2-tile-ahead k_msb/k_lsb
                sc_lane = Float32(0.0)
                if lane < G:
                    if cutlass.const_expr(page_tiled):
                        sc_lane = u32_as_f32(
                            ld_shared_u32(
                                sm_meta_addr
                                + ((c_in_cta * G + lane) * Int32(4) + Int32(3))
                                * Int32(4)
                            )
                        )
                    else:
                        sc_lane = ld_global_nc_f32_safe(
                            ws_meta.toint()
                            + (cf * G.to(Int64) + lane.to(Int64)) * Int64(16)
                            + Int64(12)
                        )
                sc_g0 = cute.arch.shuffle_sync(sc_lane, g0)
                sc_g1 = cute.arch.shuffle_sync(sc_lane, g1)

                my_p2_addr = sm_p2_addr + warp_id * Int32(512)
                p1_addr = plane_p1.toint() + phys_cf * Int64(P1_STRIDE)
                k_msb_addr = p1_addr + Int64(2 * D)
                s_K_addr = p1_addr + Int64(10 * D)
                k_lsb_addr = plane_k_lsb.toint() + phys_cf * Int64(2 * K_TILES * 32 * 4)
                q_gid_addr = ws_q_g.toint() + (
                    bh.to(Int64) * Int64(8 * D) + gid.to(Int64) * Int64(D)
                ) * Int64(2)

                wm_p0 = ld_global_cs_u32(k_msb_addr + lane.to(Int64) * Int64(4))
                wl_p0 = ld_global_cs_u32(k_lsb_addr + lane.to(Int64) * Int64(4))
                wm_p1 = ld_global_cs_u32(
                    k_msb_addr + (Int32(32) + lane).to(Int64) * Int64(4)
                )
                wl_p1 = ld_global_cs_u32(
                    k_lsb_addr + (Int32(32) + lane).to(Int64) * Int64(4)
                )

                # Stage v_bar_c concurrently while first 2 k_msb/k_lsb tiles are in flight
                vb32_addr = plane_mo.toint() + phys_cf * Int64(D * 2)
                if cutlass.const_expr(D == 128):
                    u2x, u2y = ld_global_cs_v2_u32(
                        vb32_addr + lane.to(Int64) * Int64(8)
                    )
                    f0, f1 = bfloat2_to_float2(u2x)
                    f2, f3 = bfloat2_to_float2(u2y)
                    st_shared_v4_f32(
                        sm_vb_addr + (my_vb_off + Int32(4) * lane) * Int32(4),
                        f0,
                        f1,
                        f2,
                        f3,
                    )
                else:
                    for p in cutlass.range_constexpr(PAIRS):
                        fa, fb = bfloat2_to_float2(
                            ld_global_cs_u32(
                                vb32_addr + (Int32(p * 32) + lane).to(Int64) * Int64(4)
                            )
                        )
                        sm_vb[
                            my_vb_off + Int32(p * 64) + Int32(2) * lane + Int32(0)
                        ] = fa
                        sm_vb[
                            my_vb_off + Int32(p * 64) + Int32(2) * lane + Int32(1)
                        ] = fb

                s2_00, s2_01, s2_02, s2_03 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                s2_10, s2_11, s2_12, s2_13 = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                for mt in cutlass.range_constexpr(2):
                    d0, d1, d2, d3 = (
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                    )
                    for kt in cutlass.range_constexpr(K_TILES):
                        wm = wm_p0
                        wl = wl_p0
                        wm_p0 = wm_p1
                        wl_p0 = wl_p1
                        next2 = mt * K_TILES + kt + 2
                        if cutlass.const_expr(next2 < 2 * K_TILES):
                            n_off_b = (Int32(next2 * 32) + lane).to(Int64) * Int64(4)
                            wm_p1 = ld_global_cs_u32(k_msb_addr + n_off_b)
                            wl_p1 = ld_global_cs_u32(k_lsb_addr + n_off_b)
                        a0 = unpack_k4_fp8x4(wm & Uint32(0x3333), wl & Uint32(0x3333))
                        a1 = unpack_k4_fp8x4(
                            (wm >> Uint32(2)) & Uint32(0x3333),
                            (wl >> Uint32(2)) & Uint32(0x3333),
                        )
                        a2 = unpack_k4_fp8x4(
                            (wm >> Uint32(16)) & Uint32(0x3333),
                            (wl >> Uint32(16)) & Uint32(0x3333),
                        )
                        a3 = unpack_k4_fp8x4(
                            (wm >> Uint32(18)) & Uint32(0x3333),
                            (wl >> Uint32(18)) & Uint32(0x3333),
                        )
                        kb0_b = Int64(kt * 64) + tg.to(Int64) * Int64(8)
                        b00, b01 = ld_global_v2_u32(q_gid_addr + kb0_b)
                        b10, b11 = ld_global_v2_u32(q_gid_addr + kb0_b + Int64(32))
                        a0_lo, a0_hi = fp8x4_e4m3_to_half2x2(a0)
                        a1_lo, a1_hi = fp8x4_e4m3_to_half2x2(a1)
                        d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                            d0, d1, d2, d3, a0_lo, a1_lo, a0_hi, a1_hi, b00, b01
                        )
                        a2_lo, a2_hi = fp8x4_e4m3_to_half2x2(a2)
                        a3_lo, a3_hi = fp8x4_e4m3_to_half2x2(a3)
                        d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                            d0, d1, d2, d3, a2_lo, a3_lo, a2_hi, a3_hi, b10, b11
                        )
                    tok0 = Int32(mt * 16) + gid
                    tok1 = tok0 + Int32(8)
                    sck0 = f16_bits_to_f32(
                        ld_global_u16_zext(s_K_addr + tok0.to(Int64) * Int64(2))
                    ) * Float32(ALPHA_2B)
                    sck1 = f16_bits_to_f32(
                        ld_global_u16_zext(s_K_addr + tok1.to(Int64) * Int64(2))
                    ) * Float32(ALPHA_2B)
                    if cutlass.const_expr(mt == 0):
                        s2_00, s2_01 = sc_g0 + d0 * sck0, sc_g0 + d2 * sck1
                        s2_10, s2_11 = sc_g1 + d1 * sck0, sc_g1 + d3 * sck1
                    else:
                        s2_02, s2_03 = sc_g0 + d0 * sck0, sc_g0 + d2 * sck1
                        s2_12, s2_13 = sc_g1 + d1 * sck0, sc_g1 + d3 * sck1

                # Early plane_v prefetch overlapping with s2 softmax
                wv0_a = ld_global_cs_u32(pv_addr + lane.to(Int64) * Int64(4))
                wv1_a = ld_global_cs_u32(
                    pv_addr + (Int32(32) + lane).to(Int64) * Int64(4)
                )
                if cutlass.const_expr(D_TILES > 1):
                    wv0_b = ld_global_cs_u32(
                        pv_addr + (Int32(64) + lane).to(Int64) * Int64(4)
                    )
                    wv1_b = ld_global_cs_u32(
                        pv_addr + (Int32(96) + lane).to(Int64) * Int64(4)
                    )

                mc0 = fmax_f32(fmax_f32(s2_00, s2_01), fmax_f32(s2_02, s2_03))
                mc1 = fmax_f32(fmax_f32(s2_10, s2_11), fmax_f32(s2_12, s2_13))
                for sh in cutlass.range_constexpr(3):
                    mask = 4 << sh
                    mc0 = fmax_f32(mc0, cute.arch.shuffle_sync_bfly(mc0, offset=mask))
                    mc1 = fmax_f32(mc1, cute.arch.shuffle_sync_bfly(mc1, offset=mask))

                e00, e01 = exp_fast_f32(s2_00 - mc0), exp_fast_f32(s2_01 - mc0)
                e02, e03 = exp_fast_f32(s2_02 - mc0), exp_fast_f32(s2_03 - mc0)
                e10, e11 = exp_fast_f32(s2_10 - mc1), exp_fast_f32(s2_11 - mc1)
                e12, e13 = exp_fast_f32(s2_12 - mc1), exp_fast_f32(s2_13 - mc1)
                sum0 = e00 + e01 + e02 + e03
                sum1 = e10 + e11 + e12 + e13
                for sh in cutlass.range_constexpr(3):
                    mask = 4 << sh
                    sum0 = sum0 + cute.arch.shuffle_sync_bfly(sum0, offset=mask)
                    sum1 = sum1 + cute.arch.shuffle_sync_bfly(sum1, offset=mask)

                sum0_c = fmax_f32(sum0, Float32(1e-30))
                sum1_c = fmax_f32(sum1, Float32(1e-30))
                ell_g0 = mc0 + log_fast_f32(sum0_c)
                ell_g1 = mc1 + log_fast_f32(sum1_c)
                inv_s0 = div_rn_f32(Float32(1.0), sum0_c)
                inv_s1 = div_rn_f32(Float32(1.0), sum1_c)

                sv_addr = s_V.toint() + phys_cf * Int64(64)
                sv0 = f16_bits_to_f32(
                    ld_global_u16_zext(sv_addr + (gid + Int32(0)).to(Int64) * Int64(2))
                )
                sv1 = f16_bits_to_f32(
                    ld_global_u16_zext(sv_addr + (gid + Int32(8)).to(Int64) * Int64(2))
                )
                sv2 = f16_bits_to_f32(
                    ld_global_u16_zext(sv_addr + (gid + Int32(16)).to(Int64) * Int64(2))
                )
                sv3 = f16_bits_to_f32(
                    ld_global_u16_zext(sv_addr + (gid + Int32(24)).to(Int64) * Int64(2))
                )

                if g0 < G:
                    p2_g0 = my_p2_addr + g0 * Int32(64)
                    st_shared_f16_from_f32(
                        p2_g0 + (gid + Int32(0)) * Int32(2), e00 * inv_s0 * sv0
                    )
                    st_shared_f16_from_f32(
                        p2_g0 + (gid + Int32(8)) * Int32(2), e01 * inv_s0 * sv1
                    )
                    st_shared_f16_from_f32(
                        p2_g0 + (gid + Int32(16)) * Int32(2), e02 * inv_s0 * sv2
                    )
                    st_shared_f16_from_f32(
                        p2_g0 + (gid + Int32(24)) * Int32(2), e03 * inv_s0 * sv3
                    )
                if g1 < G:
                    p2_g1 = my_p2_addr + g1 * Int32(64)
                    st_shared_f16_from_f32(
                        p2_g1 + (gid + Int32(0)) * Int32(2), e10 * inv_s1 * sv0
                    )
                    st_shared_f16_from_f32(
                        p2_g1 + (gid + Int32(8)) * Int32(2), e11 * inv_s1 * sv1
                    )
                    st_shared_f16_from_f32(
                        p2_g1 + (gid + Int32(16)) * Int32(2), e12 * inv_s1 * sv2
                    )
                    st_shared_f16_from_f32(
                        p2_g1 + (gid + Int32(24)) * Int32(2), e13 * inv_s1 * sv3
                    )
                cute.arch.sync_warp()

                if gid < G:
                    p2_gid = my_p2_addr + gid * Int32(64)
                    B_p00, B_p01 = ld_shared_v2_u32(p2_gid + tg * Int32(8))
                    B_p10, B_p11 = ld_shared_v2_u32(p2_gid + (Int32(4) + tg) * Int32(8))

            mref0 = cute.arch.shuffle_sync(m_ref_lane, g0)
            mref1 = cute.arch.shuffle_sync(m_ref_lane, g1)
            w0 = (
                exp_fast_f32(fmin_f32(ell_g0 - mref0, Float32(75.0)))
                if (g0 < G)
                else Float32(0.0)
            )
            w1 = (
                exp_fast_f32(fmin_f32(ell_g1 - mref1, Float32(75.0)))
                if (g1 < G)
                else Float32(0.0)
            )
            stripe_base = (bh.to(Int64) * Int64(S_ACC) + stripe.to(Int64)) * G.to(Int64)
            if gid == Int32(0):
                if g0 < G:
                    red_add_global_f32(
                        ws_l_acc.toint() + (stripe_base + g0.to(Int64)) * Int64(4), w0
                    )
                if g1 < G:
                    red_add_global_f32(
                        ws_l_acc.toint() + (stripe_base + g1.to(Int64)) * Int64(4), w1
                    )

            g0_c = g0 if (g0 < G) else (G - Int32(1))
            g1_c = g1 if (g1 < G) else (G - Int32(1))
            o_g0_addr = ws_o_acc.toint() + (stripe_base + g0_c.to(Int64)) * Int64(D * 4)
            o_g1_addr = ws_o_acc.toint() + (stripe_base + g1_c.to(Int64)) * Int64(D * 4)

            for dt in cutlass.range_constexpr(D_TILES):
                wv0 = wv0_a
                wv1 = wv1_a
                wv0_a = wv0_b
                wv1_a = wv1_b
                if cutlass.const_expr(dt + 2 < D_TILES):
                    wv0_b = ld_global_cs_u32(
                        pv_addr
                        + (Int32(((dt + 2) * 2 + 0) * 32) + lane).to(Int64) * Int64(4)
                    )
                    wv1_b = ld_global_cs_u32(
                        pv_addr
                        + (Int32(((dt + 2) * 2 + 1) * 32) + lane).to(Int64) * Int64(4)
                    )

                d0, d1, d2, d3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                a0 = unpack_v4_fp8x4(wv0 & Uint32(0xFFFF))
                a1 = unpack_v4_fp8x4(wv0 >> Uint32(16))
                a0_lo, a0_hi = fp8x4_e4m3_to_half2x2(a0)
                a1_lo, a1_hi = fp8x4_e4m3_to_half2x2(a1)
                d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                    d0, d1, d2, d3, a0_lo, a1_lo, a0_hi, a1_hi, B_p00, B_p01
                )
                a2 = unpack_v4_fp8x4(wv1 & Uint32(0xFFFF))
                a3 = unpack_v4_fp8x4(wv1 >> Uint32(16))
                a2_lo, a2_hi = fp8x4_e4m3_to_half2x2(a2)
                a3_lo, a3_hi = fp8x4_e4m3_to_half2x2(a3)
                d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                    d0, d1, d2, d3, a2_lo, a3_lo, a2_hi, a3_hi, B_p10, B_p11
                )

                d_idx0 = Int32(dt * 16) + gid
                d_idx1 = d_idx0 + Int32(8)
                vb0 = Float32(sm_vb[my_vb_off + d_idx0])
                vb1 = Float32(sm_vb[my_vb_off + d_idx1])
                if g0 < G:
                    red_add_global_f32(
                        o_g0_addr + d_idx0.to(Int64) * Int64(4), w0 * (vb0 + d0)
                    )
                    red_add_global_f32(
                        o_g0_addr + d_idx1.to(Int64) * Int64(4), w0 * (vb1 + d2)
                    )
                if g1 < G:
                    red_add_global_f32(
                        o_g1_addr + d_idx0.to(Int64) * Int64(4), w1 * (vb0 + d1)
                    )
                    red_add_global_f32(
                        o_g1_addr + d_idx1.to(Int64) * Int64(4), w1 * (vb1 + d3)
                    )


class Pass2V3Kernel:
    def __init__(self, D: int, paged: bool = False, page_tiled: bool = False):
        assert D in (64, 128, 256)
        self.D = int(D)
        self.paged = bool(paged)
        self.page_tiled = bool(page_tiled)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        H_kv: Int32,
        G: Int32,
        C: Int32,
        max_pages: Int32,
        M2: Int32,
        M2_far: Int32,
        ex_start_p2: Int32,
        K_loc: Int32,
        p2_step: Int32,
        eps: Float32,
        kappa_t2: Float32,
        alpha_mo: Float32,
        eps_mo_mult: Float32,
        record_tiers: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            ptrs,
            H_kv,
            G,
            C,
            max_pages,
            M2_far,
            ex_start_p2,
            K_loc,
            p2_step,
            eps,
            kappa_t2,
            alpha_mo,
            eps_mo_mult,
            record_tiers,
        ).launch(
            grid=(BH, M2, 1),
            block=(128, 1, 1),
            min_blocks_per_mp=(6 if self.D == 256 else 8),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        H_kv: Int32,
        G: Int32,
        C: Int32,
        max_pages: Int32,
        M2_far: Int32,
        ex_start_p2: Int32,
        K_loc: Int32,
        p2_step: Int32,
        eps: Float32,
        kappa_t2: Float32,
        alpha_mo: Float32,
        eps_mo_mult: Float32,
        record_tiers: Int32,
    ):
        (
            plane_p1,
            cell_stats,
            plane_mo,
            plane_v,
            s_V,
            plane_k_lsb,
            page_table,
            num_cells_per_req,
            ws_q_g,
            ws_head_stats,
            ws_head_om,
            ws_m_ex,
            ws_l_ex,
            ws_o_ex,
            ws_meta,
            ws_q_u8,
            ws_l_acc,
            ws_o_acc,
            ws_tier_cnt,
        ) = ptrs

        D = self.D

        alloc = cutlass.memory.SmemAllocator()
        sm_vb = alloc.allocate_tensor(
            Float32, cute.make_layout((4 * D,)), byte_alignment=16
        )
        sm_vb_addr = smem_ptr_to_u32(sm_vb.iterator)
        sm_p2 = alloc.allocate_tensor(
            Uint32, cute.make_layout((4 * 128,)), byte_alignment=16
        )
        sm_p2_addr = smem_ptr_to_u32(sm_p2.iterator)
        if cutlass.const_expr(self.page_tiled):
            sm_hs = alloc.allocate_tensor(
                Float32, cute.make_layout((8 * 4,)), byte_alignment=16
            )
            sm_hs_addr = smem_ptr_to_u32(sm_hs.iterator)
            sm_om = alloc.allocate_tensor(
                Float32, cute.make_layout((8,)), byte_alignment=16
            )
            sm_cs = alloc.allocate_tensor(
                Uint32, cute.make_layout((16 * 2,)), byte_alignment=16
            )
            sm_cs_addr = smem_ptr_to_u32(sm_cs.iterator)
            sm_meta = alloc.allocate_tensor(
                Float32, cute.make_layout((16 * 8 * 4,)), byte_alignment=16
            )
            sm_meta_addr = smem_ptr_to_u32(sm_meta.iterator)
            sm_hdr_f = alloc.allocate_tensor(
                Float32, cute.make_layout((4,)), byte_alignment=16
            )
            sm_hdr_i = alloc.allocate_tensor(
                Int32, cute.make_layout((4,)), byte_alignment=16
            )

        bh = Int32(cute.arch.block_idx()[0])
        b_req = bh // H_kv
        h_kv = bh - b_req * H_kv
        split_id = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)
        gid = lane >> Int32(2)
        tg = lane & Int32(3)
        g0 = Int32(2) * tg
        g1 = g0 + Int32(1)

        # 1. Exact-local accumulation
        ex_id = split_id - ex_start_p2
        if (ex_id >= Int32(0)) & (ex_id < K_loc):
            ex_stripe = ex_id & Int32(S_ACC - 1)
            for gw in cutlass.range_constexpr(2):
                g = warp_id + Int32(gw * 4)
                if g < G:
                    ex_off = (bh.to(Int64) * K_loc.to(Int64) + ex_id.to(Int64)) * G.to(
                        Int64
                    ) + g.to(Int64)
                    lex = ld_global_f32(ws_l_ex.toint() + ex_off * Int64(4))
                    if lex > Float32(0.0):
                        m_ref_g = ld_global_f32(
                            ws_head_stats.toint()
                            + (bh.to(Int64) * Int64(8) + g.to(Int64)) * Int64(16)
                            + Int64(8)
                        )
                        mex = ld_global_f32(ws_m_ex.toint() + ex_off * Int64(4))
                        fac = exp_fast_f32(fmin_f32(mex - m_ref_g, Float32(75.0)))
                        l_idx = (
                            bh.to(Int64) * Int64(S_ACC) + ex_stripe.to(Int64)
                        ) * G.to(Int64) + g.to(Int64)
                        if lane == Int32(0):
                            red_add_global_f32(
                                ws_l_acc.toint() + l_idx * Int64(4), lex * fac
                            )
                        oex_addr = ws_o_ex.toint() + ex_off * Int64(D * 4)
                        odst_addr = ws_o_acc.toint() + l_idx * Int64(D * 4)
                        for ds in cutlass.range_constexpr(D // 32):
                            d_i = Int32(ds * 32) + lane
                            red_add_global_f32(
                                odst_addr + d_i.to(Int64) * Int64(4),
                                ld_global_f32(oex_addr + d_i.to(Int64) * Int64(4))
                                * fac,
                            )

        # 2. Far Pass-2: barrier-free 1-cell/warp (page_tiled=False) OR 16-cell/page CTA (page_tiled=True)
        if cutlass.const_expr(not self.page_tiled):
            if cutlass.const_expr(self.paged):
                C_b = ld_global_u32(
                    num_cells_per_req.toint() + b_req.to(Int64) * Int64(4)
                ).to(Int32)
            else:
                C_b = C
            if C_b < Int32(0):
                C_b = Int32(0)
            if C_b > C:
                C_b = C
            c = split_id * Int32(4) + warp_id
            if (split_id < M2_far) & (c < C_b):
                cf = bh.to(Int64) * C.to(Int64) + c.to(Int64)
                if cutlass.const_expr(self.paged):
                    pp = ld_global_u32(
                        page_table.toint()
                        + (
                            b_req.to(Int64) * max_pages.to(Int64)
                            + (c >> Int32(4)).to(Int64)
                        )
                        * Int64(4)
                    ).to(Int32)
                    phys_cf = (pp.to(Int64) * H_kv.to(Int64) + h_kv.to(Int64)) * Int64(
                        16
                    ) + (c & Int32(15)).to(Int64)
                else:
                    phys_cf = cf
                stripe = c & Int32(S_ACC - 1)

                inv_C = div_rn_f32(Float32(1.0), C_b.to(Float32))
                inv_G = div_rn_f32(Float32(1.0), G.to(Float32))
                eps_prn = Float32(0.25) * eps
                eps_prn_C = eps_prn * inv_C
                eps_mo = eps_mo_mult * eps

                hs_x, hs_y, hs_z, hs_w = (
                    Float32(0.0),
                    Float32(1.0),
                    Float32(0.0),
                    Float32(0.0),
                )
                if lane < G:
                    hs_x, hs_y, hs_z, hs_w = ld_global_v4_f32(
                        ws_head_stats.toint()
                        + (bh.to(Int64) * Int64(8) + lane.to(Int64)) * Int64(16)
                    )
                m_ref_lane = hs_z

                ell_lane = Float32(0.0)
                ell_g0 = Float32(0.0)
                ell_g1 = Float32(0.0)
                tier = Int32(3)

                if eps > Float32(0.0):
                    cs_x = Uint32(0)
                    cs_y = Uint32(0)
                    if lane == Int32(0):
                        cs_x, cs_y = ld_global_v2_u32(
                            cell_stats.toint() + phys_cf * Int64(8)
                        )
                    cs_x = cute.arch.shuffle_sync(cs_x.to(Int32), Int32(0)).to(Uint32)
                    cs_y = cute.arch.shuffle_sync(cs_y.to(Int32), Int32(0)).to(Uint32)
                    nu_max, nu1 = unpack_half2_to_f32x2(cs_x)
                    rho1, _ = unpack_half2_to_f32x2(cs_y)

                    om_p2, om_p, om_m2 = Float32(0.0), Float32(0.0), Float32(0.0)
                    om_pt, t2_g = Float32(0.0), Float32(0.0)
                    if lane < G:
                        m_x, m_y, m_z, _ = ld_global_nc_v4_f32_safe(
                            ws_meta.toint()
                            + (cf * G.to(Int64) + lane.to(Int64)) * Int64(16)
                        )
                        ell_lane = m_x
                        ug = m_y
                        d2 = m_z
                        me = hs_x
                        le = hs_y
                        qn = hs_w
                        om = ld_global_f32(
                            ws_head_om.toint()
                            + (bh.to(Int64) * Int64(8) + lane.to(Int64)) * Int64(4)
                        )

                        a_v = ell_lane - me
                        b_v = ug - me
                        p_hat = div_rn_f32(
                            exp_fast_f32(fmax_f32(a_v, Float32(-80.0))),
                            le + Float32(1e-12),
                        )

                        m_loc = fmax_f32(b_v, Float32(0.0))
                        ea = exp_fast_f32(fmax_f32(a_v - m_loc, Float32(-80.0)))
                        eb = exp_fast_f32(fmax_f32(b_v - m_loc, Float32(-80.0)))
                        el_s = le * exp_fast_f32(fmax_f32(-m_loc, Float32(-80.0)))
                        p_tight = div_rn_f32(ea + eb, el_s + eb + Float32(1e-12))

                        sig1 = qn * rho1
                        gamma = fmin_f32(
                            sqrt_rn_f32(fmax_f32(d2 + sig1 * sig1, Float32(0.0))),
                            Float32(1.0),
                        )
                        om_p = om * p_hat
                        om_p2 = om_p * om_p
                        om_m = om_p * gamma
                        om_m2 = om_m * om_m
                        om_pt = om * p_tight
                        t2_g = (
                            om_pt
                            * sig1
                            * (nu1 + Float32(2.0) * (Float32(1.0) - p_hat) * nu_max)
                        )

                    ell_g0 = cute.arch.shuffle_sync(ell_lane, g0)
                    ell_g1 = cute.arch.shuffle_sync(ell_lane, g1)

                    p2_sum, pt_sum, m2_sum = om_p2, om_p, om_m2
                    max_om_pt, t2_max = om_pt, t2_g
                    for sh in cutlass.range_constexpr(3):
                        mask = 1 << sh
                        p2_sum = p2_sum + cute.arch.shuffle_sync_bfly(
                            p2_sum, offset=mask
                        )
                        pt_sum = pt_sum + cute.arch.shuffle_sync_bfly(
                            pt_sum, offset=mask
                        )
                        m2_sum = m2_sum + cute.arch.shuffle_sync_bfly(
                            m2_sum, offset=mask
                        )
                        max_om_pt = fmax_f32(
                            max_om_pt,
                            cute.arch.shuffle_sync_bfly(max_om_pt, offset=mask),
                        )
                        t2_max = fmax_f32(
                            t2_max, cute.arch.shuffle_sync_bfly(t2_max, offset=mask)
                        )

                    tier0 = Int32(2)
                    if lane == Int32(0):
                        p_gqa = sqrt_rn_f32(p2_sum * inv_G)
                        p_tilde = pt_sum * inv_G
                        m_gqa = sqrt_rn_f32(m2_sum * inv_G)
                        if ((p_gqa * nu_max) <= eps_prn_C) & (
                            (max_om_pt * nu_max) <= eps_prn
                        ):
                            tier0 = Int32(0)
                        else:
                            if (kappa_t2 * t2_max) > eps:
                                tier0 = Int32(3)
                            else:
                                if (m_gqa * nu1) <= (
                                    eps_mo
                                    * (
                                        alpha_mo * p_tilde
                                        + (Float32(1.0) - alpha_mo) * inv_C
                                    )
                                ):
                                    tier0 = Int32(1)
                                else:
                                    tier0 = Int32(2)
                    tier = cute.arch.shuffle_sync(tier0, Int32(0))

                _pass2_eval_cell_tiers(
                    D,
                    False,
                    plane_p1,
                    plane_mo,
                    plane_v,
                    s_V,
                    plane_k_lsb,
                    ws_q_g,
                    ws_meta,
                    ws_q_u8,
                    ws_l_acc,
                    ws_o_acc,
                    ws_tier_cnt,
                    sm_vb,
                    sm_vb_addr,
                    sm_p2_addr,
                    Int32(0),
                    bh,
                    G,
                    warp_id,
                    lane,
                    gid,
                    tg,
                    g0,
                    g1,
                    cf,
                    phys_cf,
                    Int32(0),
                    stripe,
                    m_ref_lane,
                    ell_lane,
                    ell_g0,
                    ell_g1,
                    tier,
                    record_tiers,
                )
        else:
            if split_id < M2_far:
                if cutlass.const_expr(self.paged):
                    C_b = ld_global_u32(
                        num_cells_per_req.toint() + b_req.to(Int64) * Int64(4)
                    ).to(Int32)
                else:
                    C_b = C
                if C_b < Int32(0):
                    C_b = Int32(0)
                if C_b > C:
                    C_b = C
                p2_cta_cells = p2_step << Int32(2)
                page_c0 = split_id * p2_cta_cells
                if page_c0 < C_b:
                    # CTA-shared prologue: 128-thread coalesced ws_meta + 1x page_table/head_stats/head_om/cell_stats
                    n_valid = C_b - page_c0
                    if n_valid > p2_cta_cells:
                        n_valid = p2_cta_cells
                    if tid < n_valid * G:
                        meta_base = (
                            bh.to(Int64) * C.to(Int64) + page_c0.to(Int64)
                        ) * G.to(Int64)
                        mx, my, mz, mw = ld_global_nc_v4_f32_safe(
                            ws_meta.toint() + (meta_base + tid.to(Int64)) * Int64(16)
                        )
                        st_shared_v4_f32(sm_meta_addr + tid * Int32(16), mx, my, mz, mw)
                    pp_u = Int32(0)
                    if tid < Int32(16):
                        if cutlass.const_expr(self.paged):
                            pp_u = ld_global_u32(
                                page_table.toint()
                                + (
                                    b_req.to(Int64) * max_pages.to(Int64)
                                    + (page_c0 >> Int32(4)).to(Int64)
                                )
                                * Int64(4)
                            ).to(Int32)
                        if tid == Int32(0):
                            inv_C_0 = div_rn_f32(Float32(1.0), C_b.to(Float32))
                            inv_G_0 = div_rn_f32(Float32(1.0), G.to(Float32))
                            sm_hdr_f[Int32(0)] = inv_C_0
                            sm_hdr_f[Int32(1)] = inv_G_0
                            sm_hdr_f[Int32(2)] = Float32(0.25) * eps * inv_C_0
                            sm_hdr_f[Int32(3)] = eps_mo_mult * eps
                            sm_hdr_i[Int32(0)] = pp_u
                        if tid < G:
                            hx, hy, hz, hw = ld_global_v4_f32(
                                ws_head_stats.toint()
                                + (bh.to(Int64) * Int64(8) + tid.to(Int64)) * Int64(16)
                            )
                            st_shared_v4_f32(
                                sm_hs_addr + tid * Int32(16), hx, hy, hz, hw
                            )
                            sm_om[tid] = ld_global_f32(
                                ws_head_om.toint()
                                + (bh.to(Int64) * Int64(8) + tid.to(Int64)) * Int64(4)
                            )
                        if (
                            (eps > Float32(0.0))
                            & (tid < p2_cta_cells)
                            & ((page_c0 + tid) < C_b)
                        ):
                            if cutlass.const_expr(self.paged):
                                phys_p0 = (
                                    pp_u.to(Int64) * H_kv.to(Int64) + h_kv.to(Int64)
                                ) * Int64(16) + (page_c0 & Int32(15)).to(Int64)
                            else:
                                phys_p0 = bh.to(Int64) * C.to(Int64) + page_c0.to(Int64)
                            csx, csy = ld_global_cs_v2_u32(
                                cell_stats.toint()
                                + (phys_p0 + tid.to(Int64)) * Int64(8)
                            )
                            st_shared_v2_u32(sm_cs_addr + tid * Int32(8), csx, csy)
                    cute.arch.sync_threads()

                    k_it = Int32(0)
                    while k_it < p2_step:
                        c_in_cta = (k_it << Int32(2)) + warp_id
                        c = page_c0 + c_in_cta
                        if c < C_b:
                            cf = bh.to(Int64) * C.to(Int64) + c.to(Int64)
                            if cutlass.const_expr(self.paged):
                                pp = Int32(sm_hdr_i[Int32(0)])
                                phys_cf = (
                                    pp.to(Int64) * H_kv.to(Int64) + h_kv.to(Int64)
                                ) * Int64(16) + (c & Int32(15)).to(Int64)
                            else:
                                phys_cf = cf
                            stripe = c & Int32(S_ACC - 1)

                            inv_C = Float32(sm_hdr_f[Int32(0)])
                            inv_G = Float32(sm_hdr_f[Int32(1)])
                            eps_prn = Float32(0.25) * eps
                            eps_prn_C = Float32(sm_hdr_f[Int32(2)])
                            eps_mo = Float32(sm_hdr_f[Int32(3)])

                            hs_x, hs_y, hs_z, hs_w = (
                                Float32(0.0),
                                Float32(1.0),
                                Float32(0.0),
                                Float32(0.0),
                            )
                            if lane < G:
                                hs_x, hs_y, hs_z, hs_w = ld_shared_v4_f32(
                                    sm_hs_addr + lane * Int32(16)
                                )
                            m_ref_lane = hs_z

                            ell_lane = Float32(0.0)
                            ell_g0 = Float32(0.0)
                            ell_g1 = Float32(0.0)
                            tier = Int32(3)

                            if eps > Float32(0.0):
                                cs_x, cs_y = ld_shared_v2_u32(
                                    sm_cs_addr + c_in_cta * Int32(8)
                                )
                                nu_max, nu1 = unpack_half2_to_f32x2(cs_x)
                                rho1, _ = unpack_half2_to_f32x2(cs_y)

                                om_p2, om_p, om_m2 = (
                                    Float32(0.0),
                                    Float32(0.0),
                                    Float32(0.0),
                                )
                                om_pt, t2_g = Float32(0.0), Float32(0.0)
                                if lane < G:
                                    m_x, m_y, m_z, _ = ld_shared_v4_f32(
                                        sm_meta_addr + (c_in_cta * G + lane) * Int32(16)
                                    )
                                    ell_lane = m_x
                                    ug = m_y
                                    d2 = m_z
                                    me = hs_x
                                    le = hs_y
                                    qn = hs_w
                                    om = Float32(sm_om[lane])

                                    a_v = ell_lane - me
                                    b_v = ug - me
                                    p_hat = div_rn_f32(
                                        exp_fast_f32(fmax_f32(a_v, Float32(-80.0))),
                                        le + Float32(1e-12),
                                    )

                                    m_loc = fmax_f32(b_v, Float32(0.0))
                                    ea = exp_fast_f32(
                                        fmax_f32(a_v - m_loc, Float32(-80.0))
                                    )
                                    eb = exp_fast_f32(
                                        fmax_f32(b_v - m_loc, Float32(-80.0))
                                    )
                                    el_s = le * exp_fast_f32(
                                        fmax_f32(-m_loc, Float32(-80.0))
                                    )
                                    p_tight = div_rn_f32(
                                        ea + eb, el_s + eb + Float32(1e-12)
                                    )

                                    sig1 = qn * rho1
                                    gamma = fmin_f32(
                                        sqrt_rn_f32(
                                            fmax_f32(d2 + sig1 * sig1, Float32(0.0))
                                        ),
                                        Float32(1.0),
                                    )
                                    om_p = om * p_hat
                                    om_p2 = om_p * om_p
                                    om_m = om_p * gamma
                                    om_m2 = om_m * om_m
                                    om_pt = om * p_tight
                                    t2_g = (
                                        om_pt
                                        * sig1
                                        * (
                                            nu1
                                            + Float32(2.0)
                                            * (Float32(1.0) - p_hat)
                                            * nu_max
                                        )
                                    )

                                ell_g0 = cute.arch.shuffle_sync(ell_lane, g0)
                                ell_g1 = cute.arch.shuffle_sync(ell_lane, g1)

                                p2_sum, pt_sum, m2_sum = om_p2, om_p, om_m2
                                max_om_pt, t2_max = om_pt, t2_g
                                for sh in cutlass.range_constexpr(3):
                                    mask = 1 << sh
                                    p2_sum = p2_sum + cute.arch.shuffle_sync_bfly(
                                        p2_sum, offset=mask
                                    )
                                    pt_sum = pt_sum + cute.arch.shuffle_sync_bfly(
                                        pt_sum, offset=mask
                                    )
                                    m2_sum = m2_sum + cute.arch.shuffle_sync_bfly(
                                        m2_sum, offset=mask
                                    )
                                    max_om_pt = fmax_f32(
                                        max_om_pt,
                                        cute.arch.shuffle_sync_bfly(
                                            max_om_pt, offset=mask
                                        ),
                                    )
                                    t2_max = fmax_f32(
                                        t2_max,
                                        cute.arch.shuffle_sync_bfly(
                                            t2_max, offset=mask
                                        ),
                                    )

                                tier0 = Int32(2)
                                if lane == Int32(0):
                                    p_gqa = sqrt_rn_f32(p2_sum * inv_G)
                                    p_tilde = pt_sum * inv_G
                                    m_gqa = sqrt_rn_f32(m2_sum * inv_G)
                                    if ((p_gqa * nu_max) <= eps_prn_C) & (
                                        (max_om_pt * nu_max) <= eps_prn
                                    ):
                                        tier0 = Int32(0)
                                    else:
                                        if (kappa_t2 * t2_max) > eps:
                                            tier0 = Int32(3)
                                        else:
                                            if (m_gqa * nu1) <= (
                                                eps_mo
                                                * (
                                                    alpha_mo * p_tilde
                                                    + (Float32(1.0) - alpha_mo) * inv_C
                                                )
                                            ):
                                                tier0 = Int32(1)
                                            else:
                                                tier0 = Int32(2)
                                tier = cute.arch.shuffle_sync(tier0, Int32(0))

                            _pass2_eval_cell_tiers(
                                D,
                                True,
                                plane_p1,
                                plane_mo,
                                plane_v,
                                s_V,
                                plane_k_lsb,
                                ws_q_g,
                                ws_meta,
                                ws_q_u8,
                                ws_l_acc,
                                ws_o_acc,
                                ws_tier_cnt,
                                sm_vb,
                                sm_vb_addr,
                                sm_p2_addr,
                                sm_meta_addr,
                                bh,
                                G,
                                warp_id,
                                lane,
                                gid,
                                tg,
                                g0,
                                g1,
                                cf,
                                phys_cf,
                                c_in_cta,
                                stripe,
                                m_ref_lane,
                                ell_lane,
                                ell_g0,
                                ell_g1,
                                tier,
                                record_tiers,
                            )

                        k_it = k_it + Int32(1)


# ============================================================================
# KERNEL 3: Striped Finalize (Reduces S_ACC=16 L2-hot stripes + inverse FWHT)
#   Grid: (B * H_kv, G, 1), Block: (128, 1, 1) (4 warps per query head)
# ============================================================================


class MergeV3Kernel:
    def __init__(self, D: int):
        assert D in (64, 128, 256)
        self.D = int(D)

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        BH: Int32,
        G: Int32,
        stride_m: Int32,
        has_lse: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(ptrs, G, stride_m, has_lse).launch(
            grid=(BH, G, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        ptrs: tuple,
        G: Int32,
        stride_m: Int32,
        has_lse: Int32,
    ):
        (ws_l_acc, ws_o_acc, ws_head_stats, signs, out, out_lse) = ptrs

        D = self.D
        bh = Int32(cute.arch.block_idx()[0])
        g = Int32(cute.arch.block_idx()[1])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid >> Int32(5)
        lane = tid & Int32(31)

        alloc = cutlass.memory.SmemAllocator()
        sm_o = alloc.allocate_tensor(
            Float32, cute.make_layout((4 * D,)), byte_alignment=16
        )
        sm_l = alloc.allocate_tensor(Float32, cute.make_layout((4,)), byte_alignment=16)
        sm_o_addr = smem_ptr_to_u32(sm_o.iterator)

        if lane == Int32(0):
            l_w = Float32(0.0)
            for s_i in cutlass.range_constexpr(S_ACC // 4):
                s = warp_id + Int32(s_i * 4)
                l_idx = (bh.to(Int64) * Int64(S_ACC) + s.to(Int64)) * G.to(
                    Int64
                ) + g.to(Int64)
                l_w = l_w + ld_global_f32(ws_l_acc.toint() + l_idx * Int64(4))
            sm_l[warp_id] = l_w

        if cutlass.const_expr(D >= 128):
            V4 = D // 128
            o_wx = cute.make_rmem_tensor((V4,), Float32)
            o_wy = cute.make_rmem_tensor((V4,), Float32)
            o_wz = cute.make_rmem_tensor((V4,), Float32)
            o_ww = cute.make_rmem_tensor((V4,), Float32)
            for v in cutlass.range_constexpr(V4):
                o_wx[v], o_wy[v], o_wz[v], o_ww[v] = (
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                    Float32(0.0),
                )
            for s_i in cutlass.range_constexpr(S_ACC // 4):
                s = warp_id + Int32(s_i * 4)
                o_idx = (bh.to(Int64) * Int64(S_ACC) + s.to(Int64)) * G.to(
                    Int64
                ) + g.to(Int64)
                op_addr = ws_o_acc.toint() + o_idx * Int64(D * 4)
                for v in cutlass.range_constexpr(V4):
                    fx, fy, fz, fw = ld_global_v4_f32(
                        op_addr + (Int32(v * 32) + lane).to(Int64) * Int64(16)
                    )
                    o_wx[v] = o_wx[v] + fx
                    o_wy[v] = o_wy[v] + fy
                    o_wz[v] = o_wz[v] + fz
                    o_ww[v] = o_ww[v] + fw
            sm_w_addr = sm_o_addr + warp_id * Int32(D * 4)
            for v in cutlass.range_constexpr(V4):
                st_shared_v4_f32(
                    sm_w_addr + (Int32(v * 32) + lane) * Int32(16),
                    o_wx[v],
                    o_wy[v],
                    o_wz[v],
                    o_ww[v],
                )
        else:
            o0 = Float32(0.0)
            o1 = Float32(0.0)
            for s_i in cutlass.range_constexpr(S_ACC // 4):
                s = warp_id + Int32(s_i * 4)
                o_idx = (bh.to(Int64) * Int64(S_ACC) + s.to(Int64)) * G.to(
                    Int64
                ) + g.to(Int64)
                op_addr = ws_o_acc.toint() + o_idx * Int64(D * 4)
                o0 = o0 + ld_global_f32(op_addr + lane.to(Int64) * Int64(4))
                o1 = o1 + ld_global_f32(
                    op_addr + (lane + Int32(32)).to(Int64) * Int64(4)
                )
            sm_o[warp_id * Int32(D) + lane] = o0
            sm_o[warp_id * Int32(D) + lane + Int32(32)] = o1
        cute.arch.sync_threads()

        if warp_id == Int32(0):
            lg = (
                Float32(sm_l[Int32(0)])
                + Float32(sm_l[Int32(1)])
                + Float32(sm_l[Int32(2)])
                + Float32(sm_l[Int32(3)])
            )
            if (has_lse != Int32(0)) & (lane == Int32(0)):
                m_ref_g = ld_global_f32(
                    ws_head_stats.toint()
                    + (bh.to(Int64) * Int64(8) + g.to(Int64)) * Int64(16)
                    + Int64(8)
                )
                lg_fin = is_finite_f32(lg) != Int32(0)
                mr_fin = is_finite_f32(m_ref_g) != Int32(0)
                lse_val = Float32(-1e30)
                if (lg > Float32(0.0)) & lg_fin & mr_fin:
                    lse_val = m_ref_g + cute.math.log(lg, fastmath=False)
                else:
                    if (lg > Float32(0.0)) & (is_finite_f32(lg) == Int32(0)):
                        lse_val = Float32(1e30)
                st_global_f32(
                    out_lse.toint()
                    + (bh.to(Int64) * G.to(Int64) + g.to(Int64)) * Int64(4),
                    lse_val,
                )

            inv_lg = div_rn_f32(Float32(1.0), fmax_f32(lg, Float32(1e-37)))
            for ds in cutlass.range_constexpr(D // 32):
                d_i = Int32(ds * 32) + lane
                sm_o[d_i] = (
                    Float32(sm_o[Int32(0 * D) + d_i])
                    + Float32(sm_o[Int32(1 * D) + d_i])
                    + Float32(sm_o[Int32(2 * D) + d_i])
                    + Float32(sm_o[Int32(3 * D) + d_i])
                ) * inv_lg
            cute.arch.sync_warp()
            warp_transform_inv_from_smem_to_bf16(
                sm_o,
                signs.toint(),
                stride_m,
                out.toint() + (bh.to(Int64) * G.to(Int64) + g.to(Int64)) * Int64(D * 2),
                lane,
                D,
            )


# ============================================================================
# Safe Pointer Helpers
# ============================================================================
