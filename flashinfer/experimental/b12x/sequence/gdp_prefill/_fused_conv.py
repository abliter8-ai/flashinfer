"""Opt-in fused short_conv (k=4, d=1, round_before_silu=False) + chunked GDP prefill (v4).

Gated by ``IP652_FUSE_CONV_GDP=1``. Leaves ``_cute_kernels.py`` completely untouched.
Computes q_hat, k_hat, and v_hat via a sliding 4-tap BF16x2 register window inside
``_PrepareKernel`` (storing v_hat in L2-resident ``ws_bf16`` right after ``head_bytes``),
streams v_hat via ``cp.async`` inside ``_RecurrenceKernel``, and updates ``conv_state``
after all windows complete using a Triton kernel matching ``short_conv`` bit-exact.
"""

from __future__ import annotations

from pathlib import Path
import importlib.util
import sys

import torch
import triton
import triton.language as tl
import cutlass
import cutlass.cute as cute

from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr as _mp
from ._tuning import CHUNK_TOKENS, KEY_HEAD_DIM, RecordLayout, VALUE_HEAD_DIM

_KERNEL_CACHE: dict[tuple, tuple] = {}
_SCRATCH_CACHE: dict[tuple, dict] = {}
_MOD_CACHE = None
_MOD_CACHE_LAST = None

_HELPERS = """
@dsl_user_op
def _ld_global_v4_u32(gmem_addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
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
def _st_global_v4_u32_wb(gmem_addr: Int64, v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )

@dsl_user_op
def _bf16x2_fma_f32x2(
    a0: Float32, a1: Float32, xw: Uint32, ww: Uint32, *, loc=None, ip=None
) -> tuple[Float32, Float32]:
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [
            Float32(a0).ir_value(loc=loc, ip=ip),
            Float32(a1).ir_value(loc=loc, ip=ip),
            Uint32(xw).ir_value(loc=loc, ip=ip),
            Uint32(ww).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 xlo, xhi, wlo, whi; .reg .f32 fx0, fx1, fw0, fw1; "
        "shl.b32 xlo, $4, 16; and.b32 xhi, $4, 0xffff0000; "
        "shl.b32 wlo, $5, 16; and.b32 whi, $5, 0xffff0000; "
        "mov.b32 fx0, xlo; mov.b32 fx1, xhi; mov.b32 fw0, wlo; mov.b32 fw1, whi; "
        "fma.rn.f32 $0, fx0, fw0, $2; fma.rn.f32 $1, fx1, fw1, $3; }",
        "=f,=f,f,f,r,r",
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
def _silu_f32x2_to_bf16x2(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(),
        [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 t0, t1, e0, e1, d0, d1, y0, y1; "
        "mul.f32 t0, $1, -1.4426950408889634; mul.f32 t1, $2, -1.4426950408889634; "
        "ex2.approx.ftz.f32 e0, t0; ex2.approx.ftz.f32 e1, t1; "
        "add.f32 d0, e0, 1.0; add.f32 d1, e1, 1.0; "
        "rcp.approx.ftz.f32 e0, d0; rcp.approx.ftz.f32 e1, d1; "
        "mul.f32 y0, $1, e0; mul.f32 y1, $2, e1; "
        "cvt.rn.bf16x2.f32 $0, y1, y0; }",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    ))

@cute.jit
def _conv4_silu_step(
    x0: tuple[Uint32, Uint32, Uint32, Uint32],
    x1: tuple[Uint32, Uint32, Uint32, Uint32],
    x2: tuple[Uint32, Uint32, Uint32, Uint32],
    x3: tuple[Uint32, Uint32, Uint32, Uint32],
    w0: tuple[Uint32, Uint32, Uint32, Uint32],
    w1: tuple[Uint32, Uint32, Uint32, Uint32],
    w2: tuple[Uint32, Uint32, Uint32, Uint32],
    w3: tuple[Uint32, Uint32, Uint32, Uint32],
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    out_w = []
    for k in cutlass.range_constexpr(4):
        a0, a1 = _bf16x2_fma_f32x2(Float32(0.0), Float32(0.0), x0[k], w0[k])
        a0, a1 = _bf16x2_fma_f32x2(a0, a1, x1[k], w1[k])
        a0, a1 = _bf16x2_fma_f32x2(a0, a1, x2[k], w2[k])
        a0, a1 = _bf16x2_fma_f32x2(a0, a1, x3[k], w3[k])
        out_w.append(_silu_f32x2_to_bf16x2(a0, a1))
    return (out_w[0], out_w[1], out_w[2], out_w[3])

@cute.jit
def _conv4_silu_bf16_slow(
    x: cute.Pointer,
    cw_t: cute.Pointer,
    cstate: cute.Pointer,
    seq_start: Int32,
    tok_rel: Int32,
    x_stride: Int64,
    x_col: Int64,
    c_idx: Int64,
    C_dim: Int64,
    c_slot: Int64,
    has_hist: Boolean,
    c_stride_slot: Int64,
    c_chan_stride: Int64,
) -> BFloat16:
    res = BFloat16(0.0)
    if c_slot >= Int64(0):
        acc = Float32(0.0)
        for tap in cutlass.range_constexpr(4):
            src_rel = tok_rel - Int32(3 - tap)
            tval = Float32(0.0)
            if src_rel >= Int32(0):
                tval = Float32(x[(seq_start + src_rel).to(Int64) * x_stride + x_col])
            else:
                if has_hist:
                    hp = Int32(3) + src_rel
                    if hp >= Int32(0):
                        tval = Float32(cstate[c_slot * c_stride_slot + c_idx * c_chan_stride + hp.to(Int64)])
            wv = Float32(cw_t[Int64(tap) * C_dim + c_idx])
            acc = acc + tval * wv
        res = BFloat16(acc / (Float32(1.0) + cute.math.exp(-acc, fastmath=False)))
    return res
"""


def _load_mod(ws_last: bool = False):
    global _MOD_CACHE, _MOD_CACHE_LAST
    if ws_last and _MOD_CACHE_LAST is not None:
        return _MOD_CACHE_LAST
    if not ws_last and _MOD_CACHE is not None:
        return _MOD_CACHE
    from . import _cute_kernels
    src_path = Path(_cute_kernels.__file__)
    gen_path = src_path.with_name("_cute_kernels_fused_conv_gen.py")
    src = src_path.read_text()

    marker = (
        "def _pointer_address(ptr: cute.Pointer, offset, *, loc=None, ip=None) -> Int64:\n"
        "    \"\"\"Return global byte address of ``ptr[offset]`` as Int64.\"\"\"\n"
        "    element = ptr + offset\n"
        "    return Int64(llvm.ptrtoint(T.i64(), element.llvm_ptr, loc=loc, ip=ip))\n"
    )
    assert marker in src, "marker missing in _cute_kernels.py"
    src = src.replace(marker, marker + _HELPERS, 1)

    rec_line = "        self.rec = RecordLayout.for_householder(self.num_householder)"
    assert src.count(rec_line) == 2, f"expected 2 RecordLayout lines, got {src.count(rec_line)}"
    src = src.replace(
        rec_line,
        "        _r = RecordLayout.for_householder(self.num_householder)\n"
        "        self.v_hat_bytes = int(self.num_householder) * CHUNK_TOKENS * VALUE_HEAD_DIM * 2\n"
        "        self.rec = RecordLayout(\n"
        "            num_householder=_r.num_householder, tri_blocks=_r.tri_blocks,\n"
        "            q_hat=_r.q_hat, k_hat=_r.k_hat, inv=_r.inv, mqk=_r.mqk,\n"
        "            beta=_r.beta, lam_sub=_r.lam_sub, lam_r_sub=_r.lam_r_sub,\n"
        "            lam_tok=_r.lam_tok, lambda_c=_r.lambda_c, head_bytes=_r.head_bytes,\n"
        "            record_bytes=_r.head_bytes + self.v_hat_bytes,\n"
        "        )",
    )

    old_pcall = "        ws_f32: cute.Pointer,\n        q_tok_stride: Int64,"
    new_pcall = (
        "        ws_f32: cute.Pointer,\n"
        "        v_raw: cute.Pointer,\n"
        "        conv_w_t: cute.Pointer,\n"
        "        conv_state: cute.Pointer,\n"
        "        state_slot_ids: cute.Pointer,\n"
        "        state_is_fresh: cute.Pointer,\n"
        "        c_slot_stride: Int64,\n"
        "        c_chan_stride: Int64,\n"
        "        c_dim: Int64,\n"
        "        q_c_off: Int64,\n"
        "        k_c_off: Int64,\n"
        "        v_c_off: Int64,\n"
        "        v_tok_stride: Int64,\n"
        "        q_tok_stride: Int64,"
    )
    assert src.count(old_pcall) == 2
    src = src.replace(old_pcall, new_pcall)
    src = src.replace(
        "            ws_f32,\n            q_tok_stride,",
        "            ws_f32,\n            v_raw,\n            conv_w_t,\n            conv_state,\n            state_slot_ids,\n            state_is_fresh,\n            c_slot_stride,\n            c_chan_stride,\n            c_dim,\n            q_c_off,\n            k_c_off,\n            v_c_off,\n            v_tok_stride,\n            q_tok_stride,",
        1,
    )

    old_qstage = """            # Stage Q (16 x 128) into s_raw[0 : 2048], XOR-swizzled by row & 7.
            q_head_off = head.to(Int64) * Int64(KEY_HEAD_DIM)
            for item in cutlass.range_constexpr(2):
                chunk = tid + Int32(item * _PREPARE_THREADS)
                row = chunk // Int32(16)
                col_chunk = chunk % Int32(16)
                live_row = cutlass.min(row, cutlass.max(rows - Int32(1), Int32(0)))
                swiz = row * Int32(16) + (col_chunk ^ (row & Int32(7)))
                if q_aligned:
                    src_bytes = Int32(16)
                    if row >= rows:
                        src_bytes = Int32(0)
                    _cp_async_16_zfill(
                        raw_addr + swiz * Int32(16),
                        _pointer_address(
                            q,
                            (start + live_row).to(Int64) * q_tok_stride
                            + q_head_off
                            + (col_chunk * Int32(8)).to(Int64),
                        ),
                        src_bytes,
                    )
                else:
                    for e in cutlass.range_constexpr(8):
                        val = BFloat16(0.0)
                        if row < rows:
                            val = BFloat16(
                                q[
                                    (start + row).to(Int64) * q_tok_stride
                                    + q_head_off
                                    + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                                ]
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = val

            # Stage K (16*H x 128) into s_raw[2048 : (1+H)*2048], block-swizzled by r & 7.
            for item in cutlass.range_constexpr(2 * H):
                chunk = tid + Int32(item * _PREPARE_THREADS)
                blk = chunk // Int32(256)
                lchunk = chunk % Int32(256)
                r = lchunk // Int32(16)
                col_chunk = lchunk % Int32(16)
                sub = blk * Int32(16) + r
                tok_rel = sub // Int32(H)
                h_idx = sub % Int32(H)
                live_t = cutlass.min(tok_rel, cutlass.max(rows - Int32(1), Int32(0)))
                swiz = (
                    (Int32(1) + blk) * Int32(256)
                    + r * Int32(16)
                    + (col_chunk ^ (r & Int32(7)))
                )
                kh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(KEY_HEAD_DIM)
                if k_aligned:
                    src_bytes = Int32(16)
                    if tok_rel >= rows:
                        src_bytes = Int32(0)
                    _cp_async_16_zfill(
                        raw_addr + swiz * Int32(16),
                        _pointer_address(
                            k,
                            (start + live_t).to(Int64) * k_tok_stride
                            + kh_off
                            + (col_chunk * Int32(8)).to(Int64),
                        ),
                        src_bytes,
                    )
                else:
                    for e in cutlass.range_constexpr(8):
                        val = BFloat16(0.0)
                        if tok_rel < rows:
                            val = BFloat16(
                                k[
                                    (start + tok_rel).to(Int64) * k_tok_stride
                                    + kh_off
                                    + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                                ]
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = val"""

    new_qstage = """            seq_start = cu_seqlens[seq].to(Int32)
            c_slot = state_slot_ids[seq].to(Int64)
            has_hist = (c_slot >= Int64(0)) & (state_is_fresh[seq].to(Int32) == Int32(0))
            tok_base_rel = local * Int32(CHUNK_TOKENS)
            v_aligned = ((Int64(v_raw.toint()) & Int64(15)) == Int64(0)) & ((v_tok_stride & Int64(7)) == Int64(0))
            q_head_off = head.to(Int64) * Int64(KEY_HEAD_DIM)
            ws_vhat_base = (
                (local_tile * Int32(self.heads) + head).to(Int64) * Int64(self.rec.record_bytes)
                + Int64(self.rec.head_bytes)
            ) // Int64(2)
            tile_fast = (local > Int32(0)) & (rows == Int32(CHUNK_TOKENS)) & (c_slot >= Int64(0)) & q_aligned & k_aligned & v_aligned
            if tile_fast:
                qk_half = tid >> Int32(6)
                qk_col = tid & Int32(63)
                is_q = qk_col < Int32(16)
                k_col = qk_col - Int32(16)
                k_hh = k_col >> Int32(4)
                k_cc = k_col & Int32(15)
                src_ptr = q
                src_stride = q_tok_stride
                x_col = q_head_off + (qk_col * Int32(8)).to(Int64)
                c_off = q_c_off + x_col
                if not is_q:
                    src_ptr = k
                    src_stride = k_tok_stride
                    x_col = (head * Int32(H) + k_hh).to(Int64) * Int64(KEY_HEAD_DIM) + (k_cc * Int32(8)).to(Int64)
                    c_off = k_c_off + x_col
                w0 = _ld_global_v4_u32(_pointer_address(conv_w_t, c_off))
                w1 = _ld_global_v4_u32(_pointer_address(conv_w_t, c_dim + c_off))
                w2 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(2) * c_dim + c_off))
                w3 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(3) * c_dim + c_off))
                r0 = start + qk_half * Int32(8)
                x0 = _ld_global_v4_u32(_pointer_address(src_ptr, (r0 - Int32(3)).to(Int64) * src_stride + x_col))
                x1 = _ld_global_v4_u32(_pointer_address(src_ptr, (r0 - Int32(2)).to(Int64) * src_stride + x_col))
                x2 = _ld_global_v4_u32(_pointer_address(src_ptr, (r0 - Int32(1)).to(Int64) * src_stride + x_col))
                for step in cutlass.range_constexpr(8):
                    tok_rel = qk_half * Int32(8) + Int32(step)
                    x3 = _ld_global_v4_u32(_pointer_address(src_ptr, (start + tok_rel).to(Int64) * src_stride + x_col))
                    ow0, ow1, ow2, ow3 = _conv4_silu_step(x0, x1, x2, x3, w0, w1, w2, w3)
                    swiz = tok_rel * Int32(16) + (qk_col ^ (tok_rel & Int32(7)))
                    if not is_q:
                        sub = tok_rel * Int32(H) + k_hh
                        blk = sub >> Int32(4)
                        rr = sub & Int32(15)
                        swiz = (Int32(1) + blk) * Int32(256) + rr * Int32(16) + (k_cc ^ (rr & Int32(7)))
                    st_shared_v4_u32(raw_addr + swiz * Int32(16), ow0, ow1, ow2, ow3)
                    x0 = x1
                    x1 = x2
                    x2 = x3

                if tid < Int32(96):
                    vqtr = tid // Int32(24)
                    vcol = tid - vqtr * Int32(24)
                    vhh = vcol >> Int32(3)
                    vcc = vcol & Int32(7)
                    vx_col = (head * Int32(H) + vhh).to(Int64) * Int64(VALUE_HEAD_DIM) + (vcc * Int32(8)).to(Int64)
                    vc_off = v_c_off + vx_col
                    vw0 = _ld_global_v4_u32(_pointer_address(conv_w_t, vc_off))
                    vw1 = _ld_global_v4_u32(_pointer_address(conv_w_t, c_dim + vc_off))
                    vw2 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(2) * c_dim + vc_off))
                    vw3 = _ld_global_v4_u32(_pointer_address(conv_w_t, Int64(3) * c_dim + vc_off))
                    vr0 = start + vqtr * Int32(4)
                    vx0 = _ld_global_v4_u32(_pointer_address(v_raw, (vr0 - Int32(3)).to(Int64) * v_tok_stride + vx_col))
                    vx1 = _ld_global_v4_u32(_pointer_address(v_raw, (vr0 - Int32(2)).to(Int64) * v_tok_stride + vx_col))
                    vx2 = _ld_global_v4_u32(_pointer_address(v_raw, (vr0 - Int32(1)).to(Int64) * v_tok_stride + vx_col))
                    for step in cutlass.range_constexpr(4):
                        vtok = vqtr * Int32(4) + Int32(step)
                        vx3 = _ld_global_v4_u32(_pointer_address(v_raw, (start + vtok).to(Int64) * v_tok_stride + vx_col))
                        ow0, ow1, ow2, ow3 = _conv4_silu_step(vx0, vx1, vx2, vx3, vw0, vw1, vw2, vw3)
                        vsub = vtok * Int32(H) + vhh
                        _st_global_v4_u32_wb(
                            _pointer_address(ws_bf16, ws_vhat_base + (vsub * Int32(VALUE_HEAD_DIM) + vcc * Int32(8)).to(Int64)),
                            ow0, ow1, ow2, ow3,
                        )
                        vx0 = vx1
                        vx1 = vx2
                        vx2 = vx3
            else:
                for item in cutlass.range_constexpr(2):
                    chunk = tid + Int32(item * _PREPARE_THREADS)
                    row = chunk // Int32(16)
                    col_chunk = chunk % Int32(16)
                    swiz = row * Int32(16) + (col_chunk ^ (row & Int32(7)))
                    for e in cutlass.range_constexpr(8):
                        cval = BFloat16(0.0)
                        if row < rows:
                            col_off = q_head_off + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                            cval = _conv4_silu_bf16_slow(
                                q, conv_w_t, conv_state, seq_start, tok_base_rel + row,
                                q_tok_stride, col_off, q_c_off + col_off, c_dim,
                                c_slot, has_hist, c_slot_stride, c_chan_stride,
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = cval
                for item in cutlass.range_constexpr(2 * H):
                    chunk = tid + Int32(item * _PREPARE_THREADS)
                    blk = chunk // Int32(256)
                    lchunk = chunk % Int32(256)
                    r = lchunk // Int32(16)
                    col_chunk = lchunk % Int32(16)
                    sub = blk * Int32(16) + r
                    tok_rel = sub // Int32(H)
                    h_idx = sub % Int32(H)
                    swiz = (Int32(1) + blk) * Int32(256) + r * Int32(16) + (col_chunk ^ (r & Int32(7)))
                    kh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(KEY_HEAD_DIM)
                    for e in cutlass.range_constexpr(8):
                        cval = BFloat16(0.0)
                        if tok_rel < rows:
                            col_off = kh_off + (col_chunk * Int32(8) + Int32(e)).to(Int64)
                            cval = _conv4_silu_bf16_slow(
                                k, conv_w_t, conv_state, seq_start, tok_base_rel + tok_rel,
                                k_tok_stride, col_off, k_c_off + col_off, c_dim,
                                c_slot, has_hist, c_slot_stride, c_chan_stride,
                            )
                        s_raw[swiz * Int32(8) + Int32(e)] = cval
                for h_iter in cutlass.range_constexpr(H):
                    chunk = tid + Int32(h_iter * _PREPARE_THREADS)
                    sub = chunk // Int32(8)
                    col8 = chunk % Int32(8)
                    tok_rel = sub // Int32(H)
                    h_idx = sub % Int32(H)
                    vh_off = (head * Int32(H) + h_idx).to(Int64) * Int64(VALUE_HEAD_DIM)
                    for e in cutlass.range_constexpr(8):
                        cval = BFloat16(0.0)
                        if tok_rel < rows:
                            col_off = vh_off + (col8 * Int32(8) + Int32(e)).to(Int64)
                            cval = _conv4_silu_bf16_slow(
                                v_raw, conv_w_t, conv_state, seq_start, tok_base_rel + tok_rel,
                                v_tok_stride, col_off, v_c_off + col_off, c_dim,
                                c_slot, has_hist, c_slot_stride, c_chan_stride,
                            )
                        ws_bf16[ws_vhat_base + (sub * Int32(VALUE_HEAD_DIM) + col8 * Int32(8) + Int32(e)).to(Int64)] = cval"""
    assert old_qstage in src
    src = src.replace(old_qstage, new_qstage, 1)

    old_elem = """                elem = (
                    (token_base + live_t).to(Int64) * v_stride
                    + (head * Int32(H) + h_idx).to(Int64) * Int64(VALUE_HEAD_DIM)
                    + split_elements
                    + (col8 * Int32(8)).to(Int64)
                )
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                _cp_async_16_zfill(dst, _pointer_address(v, elem), src_bytes)"""
    new_elem = """                ws_vhat_byte = (
                    (local_tile * Int32(self.heads) + head).to(Int64) * Int64(self.rec.record_bytes)
                    + Int64(self.rec.head_bytes)
                    + (sub * Int32(VALUE_HEAD_DIM)).to(Int64) * Int64(2)
                    + split_elements * Int64(2)
                    + (col8 * Int32(8)).to(Int64) * Int64(2)
                )
                dst = (
                    v_addr
                    + (blk * Int32(self.row_groups) + (col8 >> Int32(1))) * Int32(512)
                    + r * Int32(32)
                    + (col8 & Int32(1)) * Int32(16)
                )
                _cp_async_16_zfill(dst, _pointer_address(ws, ws_vhat_byte), src_bytes)"""
    assert old_elem in src
    src = src.replace(old_elem, new_elem, 1)
    src = src.replace(
        "        if v_aligned:\n            for item in cutlass.range_constexpr(total_v_chunks // 32):",
        "        if True:\n            for item in cutlass.range_constexpr(total_v_chunks // 32):",
        1,
    )
    if ws_last:
        src = src.replace(
            '"st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};",',
            '"{ .reg .b64 %pol; createpolicy.fractional.L2::evict_last.b64 %pol, 1.0; st.global.L1::no_allocate.L2::cache_hint.v4.u32 [$0], {$1, $2, $3, $4}, %pol; }",',
            1,
        )
    gen_path = gen_path.with_name("_cute_kernels_fused_conv_last_gen.py") if ws_last else gen_path
    gen_path.write_text(src)
    mod_name = "b12x.sequence.gdp_prefill._cute_kernels_fused_conv_last_gen" if ws_last else "b12x.sequence.gdp_prefill._cute_kernels_fused_conv_gen"
    spec = importlib.util.spec_from_file_location(mod_name, gen_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if ws_last:
        _MOD_CACHE_LAST = mod
    else:
        _MOD_CACHE = mod
    return mod


@triton.jit
def _update_conv_state_k(
    x_ptr, cu_ptr, slot_ptr, fresh_ptr, num_seqs_ptr, cstate_ptr,
    x_stride, c_slot_stride, c_chan_stride,
    C: tl.constexpr, K_MINUS_1: tl.constexpr, STATE_CAP: tl.constexpr, BLOCK_C: tl.constexpr,
):
    seq = tl.program_id(0)
    if seq >= tl.load(num_seqs_ptr):
        return
    cb = tl.program_id(1)
    slot = tl.load(slot_ptr + seq).to(tl.int64)
    if slot < 0:
        return
    start = tl.load(cu_ptr + seq).to(tl.int32)
    end = tl.load(cu_ptr + seq + 1).to(tl.int32)
    slen = end - start
    if slen <= 0:
        return
    is_fresh = tl.load(fresh_ptr + seq) != 0
    offs_c = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    s_base = cstate_ptr + slot * c_slot_stride + offs_c.to(tl.int64) * c_chan_stride
    for hp in tl.static_range(K_MINUS_1):
        src_rel = slen - K_MINUS_1 + hp
        if src_rel >= 0:
            val = tl.load(x_ptr + (start + src_rel).to(tl.int64) * x_stride + offs_c.to(tl.int64), mask=mask_c, other=0.0)
        else:
            if is_fresh:
                val = tl.zeros((BLOCK_C,), dtype=tl.bfloat16)
            else:
                old_hp = K_MINUS_1 + src_rel
                val = tl.load(s_base + old_hp, mask=mask_c, other=0.0)
        tl.store(s_base + hp, val, mask=mask_c)
    if STATE_CAP > K_MINUS_1:
        z = tl.zeros((BLOCK_C,), dtype=tl.bfloat16)
        for tp in tl.static_range(K_MINUS_1, STATE_CAP):
            tl.store(s_base + tp, z, mask=mask_c)


def _ptr(t: torch.Tensor):
    dt = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.int32: cutlass.Int32,
        torch.int64: cutlass.Int64,
        torch.uint8: cutlass.Uint8,
    }[t.dtype]
    return _mp(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def get_scratch(device, max_tokens: int, max_seqs: int, heads: int, num_householder: int, wt: int | None = None):
    if wt is None:
        import os as _os_wt
        wt = int(_os_wt.environ.get("IP652_GDP_OVL_WT", "8"))
    key = (device.index, int(max_tokens), int(max_seqs), int(heads), int(num_householder), int(wt))
    if key in _SCRATCH_CACHE:
        return _SCRATCH_CACHE[key]
    tiles_cap = (max_tokens + CHUNK_TOKENS - 1) // CHUNK_TOKENS + max_seqs
    max_win = (tiles_cap + wt - 1) // wt
    rec_base = RecordLayout.for_householder(num_householder)
    rb = rec_base.head_bytes + num_householder * CHUNK_TOKENS * VALUE_HEAD_DIM * 2
    ws = torch.empty((wt * heads * rb,), dtype=torch.uint8, device=device)
    buf = {
        "wt": wt,
        "tiles_cap": tiles_cap,
        "max_win": max_win,
        "ws": ws,
        "ws_bf16": ws.view(torch.bfloat16),
        "ws_f32": ws.view(torch.float32),
        "pos_seq": torch.empty((tiles_cap,), dtype=torch.int32, device=device),
        "pos_loc": torch.empty((tiles_cap,), dtype=torch.int32, device=device),
        "band_base": torch.empty((tiles_cap + 2,), dtype=torch.int32, device=device),
        "sorted_seq": torch.empty((max_seqs,), dtype=torch.int32, device=device),
        "rank_of": torch.empty((max_seqs,), dtype=torch.int32, device=device),
        "win_tab": torch.empty((max_win * 2,), dtype=torch.int32, device=device),  # ip652-fix-wintab-v1
        "dummy": torch.zeros((1,), dtype=torch.int32, device=device),
    }
    _SCRATCH_CACHE[key] = buf
    return buf


def fused_short_conv_gdp_prefill(
    *,
    qkv_gate: torch.Tensor,
    conv_w_t: torch.Tensor,
    conv_state: torch.Tensor,
    state_slot_ids: torch.Tensor,
    state_is_fresh: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    num_seqs: torch.Tensor,
    output: torch.Tensor,
    heads: int,
    num_householder: int,
    scale: float,
    eps: float = 1e-6,
    decay_lower_bound: float | None = None,
    wt: int | None = None,
    use_pdl: bool = True,
) -> torch.Tensor:
    T = int(qkv_gate.shape[0])
    MS = int(cu_seqlens.shape[0]) - 1
    H = int(heads)
    HH = int(num_householder)
    assert HH == 3, "fused v4 sliding window currently specialized for num_householder=3"
    qd = H * KEY_HEAD_DIM
    kd = H * HH * KEY_HEAD_DIM
    vd = H * HH * VALUE_HEAD_DIM
    C = qd + kd + vd
    stride = int(qkv_gate.stride(0))
    dev = qkv_gate.device
    buf = get_scratch(dev, T, MS, H, HH, wt=wt)
    eff_wt = buf["wt"]
    tiles_cap = buf["tiles_cap"]
    max_win = buf["max_win"]
    n_win = max_win
    fresh_u8 = state_is_fresh.view(torch.uint8) if state_is_fresh.dtype == torch.bool else state_is_fresh
    q_raw = qkv_gate[:, :qd]
    k_raw = qkv_gate[:, qd : qd + kd]
    v_raw = qkv_gate[:, qd + kd : C]
    stream = current_cuda_stream()
    assert int(conv_state.stride(2)) == 1
    c_chan_stride_i = int(conv_state.stride(1))
    c_cap = int(conv_state.shape[2])
    import os as _os_wsl
    ws_last = _os_wsl.environ.get("IP652_GDP_WS_LAST", "0") == "1"
    ckey = (dev.index, T, MS, H, HH, eff_wt, bool(use_pdl), ws_last, stride, int(output.stride(0)), int(a.stride(0)), int(b.stride(0)), int(conv_state.stride(0)), c_chan_stride_i, int(recurrent_state.stride(0)))
    if ckey not in _KERNEL_CACHE:
        mod = _load_mod(ws_last=ws_last)
        k_pro = mod._PrologueKernel(max_seqs=MS, tiles_capacity=tiles_cap, window_tiles=eff_wt, max_windows=max_win, use_pdl=use_pdl)
        k_prep = mod._PrepareKernel(heads=H, num_householder=HH, tiles_capacity=tiles_cap, window_tiles=eff_wt, qk_l2norm=True, fused_gate=True, use_pdl=use_pdl)
        k_rec = mod._RecurrenceKernel(heads=H, num_householder=HH, tiles_capacity=tiles_cap, window_tiles=eff_wt, rows=MS, v_split=32, stages=2, checkpoint_export=False, null_state_index=0, use_pdl=use_pdl)
        c_pro = cute.compile(k_pro, _ptr(cu_seqlens), _ptr(num_seqs), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["rank_of"]), _ptr(buf["pos_seq"]), _ptr(buf["pos_loc"]), _ptr(buf["win_tab"]), cutlass.Int32(MS), stream)
        c_prep = cute.compile(k_prep, _ptr(q_raw), _ptr(k_raw), _ptr(a), _ptr(b), _ptr(A_log), _ptr(dt_bias), _ptr(cu_seqlens), _ptr(buf["pos_seq"]), _ptr(buf["pos_loc"]), _ptr(buf["ws_bf16"]), _ptr(buf["ws_f32"]), _ptr(v_raw), _ptr(conv_w_t), _ptr(conv_state), _ptr(state_slot_ids), _ptr(fresh_u8), cutlass.Int64(conv_state.stride(0)), cutlass.Int64(c_chan_stride_i), cutlass.Int64(C), cutlass.Int64(0), cutlass.Int64(qd), cutlass.Int64(qd + kd), cutlass.Int64(stride), cutlass.Int64(stride), cutlass.Int64(stride), cutlass.Int64(a.stride(0)), cutlass.Int64(b.stride(0)), cutlass.Float32(scale), cutlass.Float32(eps), cutlass.Int32(0), cutlass.Float32(0.0), cutlass.Int32(0), stream)
        c_rec = cute.compile(k_rec, _ptr(v_raw), _ptr(cu_seqlens), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["win_tab"]), _ptr(initial_state_indices), _ptr(final_state_indices), _ptr(buf["dummy"]), _ptr(buf["dummy"]), _ptr(num_seqs), _ptr(buf["ws"]), _ptr(recurrent_state), _ptr(output), cutlass.Int64(stride), cutlass.Int64(output.stride(0)), cutlass.Int64(recurrent_state.stride(0)), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int32(0), cutlass.Int32(MS), stream)
        _KERNEL_CACHE[ckey] = (c_pro, c_prep, c_rec)
    c_pro, c_prep, c_rec = _KERNEL_CACHE[ckey]
    has_lb = 1 if decay_lower_bound is not None else 0
    lb_val = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
    c_slot_stride = cutlass.Int64(conv_state.stride(0))
    c_chan_stride = cutlass.Int64(c_chan_stride_i)
    import os as _os_ovl
    _use_ovl = _os_ovl.environ.get("IP652_GDP_OVL", "0") == "1" and n_win >= 2
    if _use_ovl:
        if "ws_b" not in buf:
            ws_b = torch.empty_like(buf["ws"])
            buf["ws_b"] = ws_b
            buf["ws_b_bf16"] = ws_b.view(torch.bfloat16)
            buf["ws_b_f32"] = ws_b.view(torch.float32)
            buf["ovl_stream"] = torch.cuda.Stream(device=dev)
            buf["ev_pro"] = torch.cuda.Event()
            buf["ev_prep"] = [torch.cuda.Event(), torch.cuda.Event()]
            buf["ev_rec"] = [torch.cuda.Event(), torch.cuda.Event()]
        c_pro(_ptr(cu_seqlens), _ptr(num_seqs), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["rank_of"]), _ptr(buf["pos_seq"]), _ptr(buf["pos_loc"]), _ptr(buf["win_tab"]), cutlass.Int32(MS), stream)
        cur_tstream = torch.cuda.current_stream(dev)
        ovl_tstream = buf["ovl_stream"]
        ev_pro = buf["ev_pro"]
        ev_prep = buf["ev_prep"]
        ev_rec = buf["ev_rec"]
        ws_list = (buf["ws"], buf["ws_b"])
        ws_bf16_list = (buf["ws_bf16"], buf["ws_b_bf16"])
        ws_f32_list = (buf["ws_f32"], buf["ws_b_f32"])
        ev_pro.record(cur_tstream)
        ovl_tstream.wait_event(ev_pro)
        ovl_raw = current_cuda_stream()
        with torch.cuda.stream(ovl_tstream):
            ovl_raw = current_cuda_stream()
        # Note: launch window 0 prep on ovl_tstream, then pipeline prep[w+1] alongside rec[w]!
        for w in range(n_win):
            s = w & 1
            if w >= 2:
                with torch.cuda.stream(ovl_tstream):
                    ovl_tstream.wait_event(ev_rec[s])
            with torch.cuda.stream(ovl_tstream):
                c_prep(_ptr(q_raw), _ptr(k_raw), _ptr(a), _ptr(b), _ptr(A_log), _ptr(dt_bias), _ptr(cu_seqlens), _ptr(buf["pos_seq"]), _ptr(buf["pos_loc"]), _ptr(ws_bf16_list[s]), _ptr(ws_f32_list[s]), _ptr(v_raw), _ptr(conv_w_t), _ptr(conv_state), _ptr(state_slot_ids), _ptr(fresh_u8), c_slot_stride, c_chan_stride, cutlass.Int64(C), cutlass.Int64(0), cutlass.Int64(qd), cutlass.Int64(qd + kd), cutlass.Int64(stride), cutlass.Int64(stride), cutlass.Int64(stride), cutlass.Int64(a.stride(0)), cutlass.Int64(b.stride(0)), cutlass.Float32(scale), cutlass.Float32(eps), cutlass.Int32(has_lb), cutlass.Float32(lb_val), cutlass.Int32(w), ovl_raw)
                ev_prep[s].record(ovl_tstream)
            if w >= 1:
                sp = (w - 1) & 1
                cur_tstream.wait_event(ev_prep[sp])
                c_rec(_ptr(v_raw), _ptr(cu_seqlens), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["win_tab"]), _ptr(initial_state_indices), _ptr(final_state_indices), _ptr(buf["dummy"]), _ptr(buf["dummy"]), _ptr(num_seqs), _ptr(ws_list[sp]), _ptr(recurrent_state), _ptr(output), cutlass.Int64(stride), cutlass.Int64(output.stride(0)), cutlass.Int64(recurrent_state.stride(0)), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int32(w - 1), cutlass.Int32(MS), stream)
                ev_rec[sp].record(cur_tstream)
        sl = (n_win - 1) & 1
        cur_tstream.wait_event(ev_prep[sl])
        c_rec(_ptr(v_raw), _ptr(cu_seqlens), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["win_tab"]), _ptr(initial_state_indices), _ptr(final_state_indices), _ptr(buf["dummy"]), _ptr(buf["dummy"]), _ptr(num_seqs), _ptr(ws_list[sl]), _ptr(recurrent_state), _ptr(output), cutlass.Int64(stride), cutlass.Int64(output.stride(0)), cutlass.Int64(recurrent_state.stride(0)), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int32(n_win - 1), cutlass.Int32(MS), stream)
    else:
        c_pro(_ptr(cu_seqlens), _ptr(num_seqs), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["rank_of"]), _ptr(buf["pos_seq"]), _ptr(buf["pos_loc"]), _ptr(buf["win_tab"]), cutlass.Int32(MS), stream)
        for w in range(n_win):
            c_prep(_ptr(q_raw), _ptr(k_raw), _ptr(a), _ptr(b), _ptr(A_log), _ptr(dt_bias), _ptr(cu_seqlens), _ptr(buf["pos_seq"]), _ptr(buf["pos_loc"]), _ptr(buf["ws_bf16"]), _ptr(buf["ws_f32"]), _ptr(v_raw), _ptr(conv_w_t), _ptr(conv_state), _ptr(state_slot_ids), _ptr(fresh_u8), c_slot_stride, c_chan_stride, cutlass.Int64(C), cutlass.Int64(0), cutlass.Int64(qd), cutlass.Int64(qd + kd), cutlass.Int64(stride), cutlass.Int64(stride), cutlass.Int64(stride), cutlass.Int64(a.stride(0)), cutlass.Int64(b.stride(0)), cutlass.Float32(scale), cutlass.Float32(eps), cutlass.Int32(has_lb), cutlass.Float32(lb_val), cutlass.Int32(w), stream)
            c_rec(_ptr(v_raw), _ptr(cu_seqlens), _ptr(buf["band_base"]), _ptr(buf["sorted_seq"]), _ptr(buf["win_tab"]), _ptr(initial_state_indices), _ptr(final_state_indices), _ptr(buf["dummy"]), _ptr(buf["dummy"]), _ptr(num_seqs), _ptr(buf["ws"]), _ptr(recurrent_state), _ptr(output), cutlass.Int64(stride), cutlass.Int64(output.stride(0)), cutlass.Int64(recurrent_state.stride(0)), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int64(1), cutlass.Int32(w), cutlass.Int32(MS), stream)
    BLOCK_C = 256
    _update_conv_state_k[(MS, (C + BLOCK_C - 1) // BLOCK_C)](
        qkv_gate, cu_seqlens, state_slot_ids, fresh_u8, num_seqs, conv_state,
        stride, conv_state.stride(0), c_chan_stride_i, C=C, K_MINUS_1=3, STATE_CAP=c_cap, BLOCK_C=BLOCK_C, num_warps=4,
    )
    return output
