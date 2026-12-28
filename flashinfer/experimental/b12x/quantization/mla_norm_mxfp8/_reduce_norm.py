# SPDX-License-Identifier: Apache-2.0
"""Fused split-K QKV_a reduction + Q/KV RMSNorm + MXFP8 quant + RoPE + SWA cache writer."""

from __future__ import annotations

from dataclasses import replace

import torch
import triton
import triton.language as tl

from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x.gemm.blockscaled._quantize import _scale_offset
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.quantization.mxfp8 import (
    dense_rows_storage_shapes,
    dense_scale_view_from_storage,
)
from ._preparation import (
    _check_aligned_contiguous,
    _check_outputs_disjoint,
    _has_real_storage,
    _tensor_byte_span,
    _validate_kv_rope_angles,
)

SUPPORTED_SPLIT_K_SLICES = (4, 5, 8)
_TRIM_Q_MAX_ROWS = 96
_Q_FEATURES = 1280
_KV_FEATURES = 512
_TOTAL_FEATURES = _Q_FEATURES + _KV_FEATURES


@triton.jit
def _sum_slices(partials, offsets, total, mask, SLICES: tl.constexpr = 4):
    accum = tl.load(partials + offsets, mask=mask, other=0)
    for s in tl.static_range(1, SLICES):
        accum += tl.load(partials + s * total + offsets, mask=mask, other=0)
    # Preserve the original QKV projection output rounding.
    return accum.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _quantize_mxfp8_group(grouped, MIN_AMAX: tl.constexpr):
    amax = tl.maximum(tl.max(tl.abs(grouped), 1), MIN_AMAX)
    bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    exponent = (
        ((bits >> 23) & 255).to(tl.int32) - 127 + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    )
    exponent = tl.minimum(tl.maximum(exponent, -127), 127)
    inv_scale_bits = tl.where(
        exponent == 127,
        bits * 0 + 0x00400000,
        (127 - exponent).to(tl.uint32) << 23,
    )
    inv_scale = inv_scale_bits.to(tl.float32, bitcast=True)
    quant = tl.minimum(tl.maximum(grouped * inv_scale[:, None], -448.0), 448.0).to(
        tl.float8e4nv
    )
    scale_byte = (exponent + 127).to(tl.uint8)
    return quant, scale_byte


@triton.jit(do_not_specialize=["swa_block_stride", "swa_slot_capacity"])
def reduce_norm_mxfp8_kernel(
    PARTIALS,
    PROJECTED,
    TOTAL: tl.constexpr,
    QW,
    KW,
    ANGLES,
    QBF,
    KV,
    Q8,
    ROWS,
    S,
    SWA_CACHE,
    SWA_SLOTS,
    swa_block_stride,
    swa_slot_capacity,
    Q_FEATURES: tl.constexpr,
    KV_FEATURES: tl.constexpr,
    EPSILON: tl.constexpr,
    MIN_AMAX: tl.constexpr,
    INCOMING_PDL: tl.constexpr,
    RELEASE_DEPENDENTS: tl.constexpr,
    WRITE_PROJECTED: tl.constexpr,
    WRITE_QBF: tl.constexpr,
    FUSE_KV_ROPE: tl.constexpr,
    SPLIT_ANGLES: tl.constexpr = False,
    WRITE_SCALE_ROWS: tl.constexpr = True,
    FUSE_SWA_WRITE: tl.constexpr = False,
    SWA_PAGE_SIZE: tl.constexpr = 128,
    WRITE_KV: tl.constexpr = True,
    SLICES: tl.constexpr = 4,
    SKIP_Q8: tl.constexpr = False,
    TRIM_Q: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    if RELEASE_DEPENDENTS:
        # The dependent GEMM may load its immutable RHS now; it waits before
        # consuming QBF or (Q8, S), which are written below.
        tl.extra.cuda.gdc_launch_dependents()
    if task == 0:
        if TRIM_Q and Q_FEATURES == 1280:
            # Trim 37.5% padded Q lanes (2048 -> 1024 + 256 exact power-of-two chunks).
            c0 = tl.arange(0, 1024)
            c1 = 1024 + tl.arange(0, 256)
            w0 = tl.load(QW + c0).to(tl.float32)
            w1 = tl.load(QW + c1).to(tl.float32)
            if INCOMING_PDL:
                tl.extra.cuda.gdc_wait()
            row_off = row * (Q_FEATURES + KV_FEATURES)
            x0 = _sum_slices(
                PARTIALS, row_off + c0, TOTAL, c0 < Q_FEATURES, SLICES=SLICES
            )
            x1 = _sum_slices(
                PARTIALS, row_off + c1, TOTAL, c1 < Q_FEATURES, SLICES=SLICES
            )
            if WRITE_PROJECTED:
                tl.store(PROJECTED + row_off + c0, x0)
                tl.store(PROJECTED + row_off + c1, x1)
            variance = (tl.sum(x0 * x0, 0) + tl.sum(x1 * x1, 0)) / Q_FEATURES
            inv_rms_q = tl.rsqrt(variance + EPSILON)
            y0 = (x0 * inv_rms_q * w0).to(QBF.dtype.element_ty)
            y1 = (x1 * inv_rms_q * w1).to(QBF.dtype.element_ty)
            if WRITE_QBF:
                tl.store(QBF + row * Q_FEATURES + c0, y0)
                tl.store(QBF + row * Q_FEATURES + c1, y1)
            if not SKIP_Q8:
                groups: tl.constexpr = Q_FEATURES // 32
                q0, byte0 = _quantize_mxfp8_group(
                    tl.reshape(y0.to(tl.float32), (32, 32)), MIN_AMAX
                )
                tl.store(Q8 + row * Q_FEATURES + c0, tl.reshape(q0, (1024,)))
                grp0 = tl.arange(0, 32)
                if WRITE_SCALE_ROWS:
                    tl.store(ROWS + row * groups + grp0, byte0)
                tl.store(S + _scale_offset(row, grp0, groups), byte0)

                q1, byte1 = _quantize_mxfp8_group(
                    tl.reshape(y1.to(tl.float32), (8, 32)), MIN_AMAX
                )
                tl.store(Q8 + row * Q_FEATURES + c1, tl.reshape(q1, (256,)))
                grp1 = 32 + tl.arange(0, 8)
                if WRITE_SCALE_ROWS:
                    tl.store(ROWS + row * groups + grp1, byte1)
                tl.store(S + _scale_offset(row, grp1, groups), byte1)
        else:
            c = tl.arange(0, 2048)
            w = tl.load(QW + c, c < Q_FEATURES, 0).to(tl.float32)
            if INCOMING_PDL:
                tl.extra.cuda.gdc_wait()
            offsets = row * (Q_FEATURES + KV_FEATURES) + c
            x = _sum_slices(PARTIALS, offsets, TOTAL, c < Q_FEATURES, SLICES=SLICES)
            if WRITE_PROJECTED:
                tl.store(PROJECTED + offsets, x, c < Q_FEATURES)
            variance = tl.sum(x * x, 0) / Q_FEATURES
            y = (x * tl.rsqrt(variance + EPSILON) * w).to(QBF.dtype.element_ty)
            if WRITE_QBF:
                tl.store(QBF + row * Q_FEATURES + c, y, c < Q_FEATURES)
            if not SKIP_Q8:
                quant, byte = _quantize_mxfp8_group(
                    tl.reshape(y.to(tl.float32), (64, 32)), MIN_AMAX
                )
                tl.store(
                    Q8 + row * Q_FEATURES + c,
                    tl.reshape(quant, (2048,)),
                    c < Q_FEATURES,
                )
                group = tl.arange(0, 64)
                groups: tl.constexpr = Q_FEATURES // 32
                if WRITE_SCALE_ROWS:
                    tl.store(ROWS + row * groups + group, byte, group < groups)
                tl.store(S + _scale_offset(row, group, groups), byte, group < groups)
    else:
        kc = tl.arange(0, 512)
        kw = tl.load(KW + kc).to(tl.float32)
        if INCOMING_PDL:
            tl.extra.cuda.gdc_wait()
        kv_base = row * (Q_FEATURES + KV_FEATURES) + Q_FEATURES
        kv_offsets = kv_base + kc
        kx = _sum_slices(PARTIALS, kv_offsets, TOTAL, kc < KV_FEATURES, SLICES=SLICES)
        if WRITE_PROJECTED:
            tl.store(PROJECTED + kv_offsets, kx)
        inv_rms = tl.rsqrt(tl.sum(kx * kx, 0) / KV_FEATURES + EPSILON)
        ky = (kx * inv_rms * kw).to(KV.dtype.element_ty)
        if FUSE_KV_ROPE:
            if WRITE_KV:
                tl.store(KV + row * KV_FEATURES + kc, ky, kc < KV_FEATURES - 64)
            pair = tl.arange(0, 32)
            ro = KV_FEATURES - 64 + 2 * pair
            if TRIM_Q and KV_FEATURES == 512:
                # Direct 64-col RoPE loads avoid masked (8, 32, 2) reduction.
                kx_e = _sum_slices(
                    PARTIALS, kv_base + ro, TOTAL, pair < 32, SLICES=SLICES
                )
                kx_o = _sum_slices(
                    PARTIALS, kv_base + ro + 1, TOTAL, pair < 32, SLICES=SLICES
                )
                kw_e = tl.load(KW + ro).to(tl.float32)
                kw_o = tl.load(KW + ro + 1).to(tl.float32)
                a = (kx_e * inv_rms * kw_e).to(KV.dtype.element_ty).to(tl.float32)
                b = (kx_o * inv_rms * kw_o).to(KV.dtype.element_ty).to(tl.float32)
            else:
                ky_bits = tl.reshape(
                    ky.to(tl.float32).to(tl.uint32, bitcast=True), (8, 32, 2)
                )
                even_bits, odd_bits = tl.split(ky_bits)
                blk = tl.arange(0, 8)[:, None]
                a = tl.sum(tl.where(blk == 7, even_bits, 0), axis=0).to(
                    tl.float32, bitcast=True
                )
                b = tl.sum(tl.where(blk == 7, odd_bits, 0), axis=0).to(
                    tl.float32, bitcast=True
                )
            if SPLIT_ANGLES:
                cos = tl.load(ANGLES + row * 64 + pair)
                sin = tl.load(ANGLES + row * 64 + 32 + pair)
            else:
                cos = tl.load(ANGLES + row * 64 + 2 * pair)
                sin = tl.load(ANGLES + row * 64 + 2 * pair + 1)
            r_even = (a * cos - b * sin).to(KV.dtype.element_ty)
            r_odd = (a * sin + b * cos).to(KV.dtype.element_ty)
            if WRITE_KV:
                base = KV + row * KV_FEATURES + ro
                tl.store(base, r_even)
                tl.store(base + 1, r_odd)
            if FUSE_SWA_WRITE and not (TRIM_Q and KV_FEATURES == 512):
                r_even_bits = r_even.to(tl.float32).to(tl.uint32, bitcast=True)[None, :]
                r_odd_bits = r_odd.to(tl.float32).to(tl.uint32, bitcast=True)[None, :]
                new_even = tl.where(blk == 7, r_even_bits, even_bits)
                new_odd = tl.where(blk == 7, r_odd_bits, odd_bits)
                ky_rot = tl.reshape(tl.join(new_even, new_odd), (512,)).to(
                    tl.float32, bitcast=True
                )
        else:
            if WRITE_KV:
                tl.store(KV + row * KV_FEATURES + kc, ky)
            if FUSE_SWA_WRITE:
                ky_rot = ky.to(tl.float32)
        if FUSE_SWA_WRITE:
            slot = tl.load(SWA_SLOTS + row).to(tl.int64)
            cap = tl.cast(swa_slot_capacity, tl.int64)
            if (slot >= 0) & (slot < cap):
                page_idx = slot // SWA_PAGE_SIZE
                page_off = slot - page_idx * SWA_PAGE_SIZE
                dst = (
                    SWA_CACHE
                    + page_idx * tl.cast(swa_block_stride, tl.int64)
                    + page_off * 528
                )
                if FUSE_KV_ROPE and TRIM_Q and KV_FEATURES == 512:
                    k_q, k_scale_byte = _quantize_mxfp8_group(
                        tl.reshape(ky.to(tl.float32), (16, 32)), MIN_AMAX
                    )
                    tl.store(
                        dst + kc,
                        tl.reshape(k_q, (512,)).to(tl.uint8, bitcast=True),
                        kc < 448,
                    )
                    k_group = tl.arange(0, 16)
                    tl.store(dst + 512 + k_group, k_scale_byte, k_group < 14)

                    r_pair = tl.reshape(
                        tl.join(r_even.to(tl.float32), r_odd.to(tl.float32)), (2, 32)
                    )
                    r_q, r_scale_byte = _quantize_mxfp8_group(r_pair, MIN_AMAX)
                    rc = tl.arange(0, 64)
                    tl.store(
                        dst + 448 + rc,
                        tl.reshape(r_q, (64,)).to(tl.uint8, bitcast=True),
                    )
                    rg = tl.arange(0, 2)
                    tl.store(dst + 512 + 14 + rg, r_scale_byte)
                else:
                    k_quant, k_scale_byte = _quantize_mxfp8_group(
                        tl.reshape(ky_rot, (16, 32)), MIN_AMAX
                    )
                    tl.store(
                        dst + kc,
                        tl.reshape(k_quant, (512,)).to(tl.uint8, bitcast=True),
                    )
                    k_group = tl.arange(0, 16)
                    tl.store(dst + 512 + k_group, k_scale_byte)


def _should_trim_q(rows: int) -> bool:
    """Enable 4-warp trimmed Q (1024+256) and direct 64-col RoPE for decode/verify rows."""
    return int(rows) <= _TRIM_Q_MAX_ROWS


def supports_reduce_norm(projection, norm) -> bool:
    """Return True if prepared ``gemm.mm`` and ``mla_norm_mxfp8`` states can fuse split-K reduction."""
    p = projection.core.lowering
    q = projection.query
    norm_query = norm.query
    return (
        q.recipe == "mxfp8"
        and q.workspace_form == "provided"
        and q.output_mode == "provided"
        and q.alpha_mode == "unit"
        and p.n == _TOTAL_FEATURES
        and p.l == 1
        and p.c_dtype == "bfloat16"
        and p.policy.split_k_slices in SUPPORTED_SPLIT_K_SLICES
        and not p.policy.split_k_atomic_bf16
        and projection.core.reduction is not None
        and (norm_query.query_features, norm_query.kv_features)
        == (_Q_FEATURES, _KV_FEATURES)
        and norm_query.kv_rope_dim == 0
        and not norm_query.quantize_swa_kv
        and norm_query.epsilon == 1e-20
        and norm_query.min_amax == 1e-4
        and norm.programmatic_serialization == p.programmatic_serialization
    )


def _check_placeholder_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.device != device:
        raise ValueError(f"{name} device {tensor.device} differs from {device}")
    if tensor.dtype not in dtypes:
        raise ValueError(f"{name} dtype {tensor.dtype} not in {dtypes}")


def _validate_reduce_norm_operands(
    *,
    device: torch.device,
    rows: int,
    qw: torch.Tensor,
    kw: torch.Tensor,
    projected: torch.Tensor,
    query_low: torch.Tensor,
    kv: torch.Tensor,
    encoded: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    partials: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    extra_inputs: tuple[tuple[str, torch.Tensor], ...] = (),
    angles: torch.Tensor | None = None,
    write_projected: bool = False,
    write_qbf: bool = True,
    write_kv: bool = True,
    write_scale_rows: bool = True,
    skip_q8: bool = False,
    swa_cache: torch.Tensor | None = None,
    swa_slots: torch.Tensor | None = None,
    swa_page_size: int = 128,
) -> tuple[bool, bool, bool]:
    if device.type != "cuda" or rows <= 0:
        raise ValueError("MLA reduce-norm requires positive rows on a CUDA device")
    weight_dtypes = (torch.bfloat16, torch.float32)
    scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)

    _check_aligned_contiguous(
        qw, name="qw", device=device, shape=(_Q_FEATURES,), dtypes=weight_dtypes
    )
    _check_aligned_contiguous(
        kw, name="kw", device=device, shape=(_KV_FEATURES,), dtypes=weight_dtypes
    )

    if workspace is not None:
        if (
            not isinstance(workspace, torch.Tensor)
            or workspace.device != device
            or not workspace.is_contiguous()
            or (_has_real_storage(workspace) and workspace.data_ptr() % 16)
        ):
            raise ValueError(
                "workspace must be a 16-byte aligned contiguous CUDA tensor on the same device"
            )

    if write_projected or workspace is not None:
        _check_aligned_contiguous(
            projected,
            name="projected",
            device=device,
            shape=(rows, _TOTAL_FEATURES),
            dtypes=(torch.bfloat16,),
        )
    else:
        _check_placeholder_tensor(
            projected, name="projected", device=device, dtypes=(torch.bfloat16,)
        )

    if write_qbf:
        _check_aligned_contiguous(
            query_low,
            name="query_low",
            device=device,
            shape=(rows, _Q_FEATURES),
            dtypes=(torch.bfloat16,),
        )
    else:
        _check_placeholder_tensor(
            query_low, name="query_low", device=device, dtypes=(torch.bfloat16,)
        )

    if write_kv:
        _check_aligned_contiguous(
            kv,
            name="kv",
            device=device,
            shape=(rows, _KV_FEATURES),
            dtypes=(torch.bfloat16,),
        )
    else:
        _check_placeholder_tensor(
            kv, name="kv", device=device, dtypes=(torch.bfloat16,)
        )

    values_shape, rows_shape, mma_shape = dense_rows_storage_shapes(rows, _Q_FEATURES)
    mma_nbytes = ((rows + 127) // 128) * ((_Q_FEATURES // 32 + 3) // 4) * 512
    if not skip_q8:
        _check_aligned_contiguous(
            encoded,
            name="encoded",
            device=device,
            shape=values_shape,
            dtypes=(torch.float8_e4m3fn,),
        )
        if write_scale_rows:
            if not isinstance(scale_rows, torch.Tensor):
                raise ValueError("scale_rows must be a torch.Tensor")
            valid_sr_shapes = (rows_shape, (rows, _Q_FEATURES // 32))
            if scale_rows.device != device:
                raise ValueError(
                    f"scale_rows device {scale_rows.device} differs from {device}"
                )
            if scale_rows.dtype not in scale_dtypes:
                raise ValueError(
                    f"scale_rows dtype {scale_rows.dtype} not in {scale_dtypes}"
                )
            if tuple(scale_rows.shape) not in valid_sr_shapes:
                raise ValueError(
                    f"scale_rows shape {tuple(scale_rows.shape)} not in {valid_sr_shapes}"
                )
            if not scale_rows.is_contiguous():
                raise ValueError("scale_rows must be contiguous")
            if _has_real_storage(scale_rows) and scale_rows.data_ptr() % 16:
                raise ValueError("scale_rows must be 16-byte aligned")
        else:
            _check_placeholder_tensor(
                scale_rows, name="scale_rows", device=device, dtypes=scale_dtypes
            )
        if not isinstance(scale_mma, torch.Tensor):
            raise ValueError("scale_mma must be a torch.Tensor")
        if scale_mma.device != device:
            raise ValueError(
                f"scale_mma device {scale_mma.device} differs from {device}"
            )
        if scale_mma.dtype not in scale_dtypes:
            raise ValueError(f"scale_mma dtype {scale_mma.dtype} not in {scale_dtypes}")
        if not scale_mma.is_contiguous():
            raise ValueError("scale_mma must be contiguous")
        if _has_real_storage(scale_mma) and scale_mma.data_ptr() % 16:
            raise ValueError("scale_mma must be 16-byte aligned")
        if tuple(scale_mma.shape) != mma_shape and not (
            scale_mma.ndim == 1 and scale_mma.numel() >= mma_nbytes
        ):
            raise ValueError(
                f"scale_mma shape {tuple(scale_mma.shape)} differs from {mma_shape}"
            )
    else:
        _check_placeholder_tensor(
            encoded, name="encoded", device=device, dtypes=(torch.float8_e4m3fn,)
        )
        _check_placeholder_tensor(
            scale_rows, name="scale_rows", device=device, dtypes=scale_dtypes
        )
        _check_placeholder_tensor(
            scale_mma, name="scale_mma", device=device, dtypes=scale_dtypes
        )

    fuse_kv_rope = angles is not None
    split_angles = False
    if fuse_kv_rope:
        split_angles = _validate_kv_rope_angles(angles, rows=rows, device=device)

    fuse_swa_write = swa_cache is not None
    if fuse_swa_write:
        if swa_slots is None:
            raise ValueError("MLA fused SWA write requires swa_slots")
        if type(swa_page_size) is not int or swa_page_size <= 0:
            raise ValueError("MLA fused SWA write requires positive swa_page_size")
        if (
            not isinstance(swa_cache, torch.Tensor)
            or swa_cache.device != device
            or swa_cache.ndim != 2
            or swa_cache.dtype != torch.uint8
            or swa_cache.stride(1) != 1
            or swa_cache.stride(0) < swa_cache.shape[1]
            or swa_cache.shape[1] < swa_page_size * 528
            or (_has_real_storage(swa_cache) and swa_cache.data_ptr() % 16)
            or (int(swa_cache.shape[0]) > 1 and int(swa_cache.stride(0)) % 16)
        ):
            raise ValueError(
                "MLA fused SWA cache requires 16-byte aligned [pages, >= page_size * 528] uint8 storage"
            )
        if (
            not isinstance(swa_slots, torch.Tensor)
            or swa_slots.device != device
            or swa_slots.ndim != 1
            or swa_slots.dtype not in (torch.int32, torch.int64)
            or not swa_slots.is_contiguous()
            or swa_slots.shape[0] < rows
        ):
            raise ValueError(
                "MLA fused SWA slots require contiguous 1D int32/int64 tensor covering rows on the same device"
            )
    elif swa_slots is not None:
        raise ValueError("MLA fused SWA slots require swa_cache")

    input_spans: list[tuple[int, int, str]] = [
        (*_tensor_byte_span(qw), "qw"),
        (*_tensor_byte_span(kw), "kw"),
    ]
    if partials is not None:
        input_spans.append((*_tensor_byte_span(partials), "partials"))
    for name, tensor in extra_inputs:
        input_spans.append((*_tensor_byte_span(tensor), name))
    if fuse_kv_rope:
        assert angles is not None
        input_spans.append((*_tensor_byte_span(angles), "angles"))
    if fuse_swa_write:
        assert swa_slots is not None
        input_spans.append((*_tensor_byte_span(swa_slots), "swa_slots"))

    output_spans: list[tuple[int, int, str]] = []
    if workspace is not None:
        output_spans.append((*_tensor_byte_span(workspace), "workspace"))
    if write_projected:
        output_spans.append((*_tensor_byte_span(projected), "projected"))
    if write_qbf:
        output_spans.append((*_tensor_byte_span(query_low), "query_low"))
    if write_kv:
        output_spans.append((*_tensor_byte_span(kv), "kv"))
    if not skip_q8:
        output_spans.append((*_tensor_byte_span(encoded), "encoded"))
        if write_scale_rows:
            output_spans.append((*_tensor_byte_span(scale_rows), "scale_rows"))
        if _has_real_storage(scale_mma):
            sm_start = int(scale_mma.data_ptr())
            output_spans.append((sm_start, sm_start + mma_nbytes, "scale_mma"))
    if fuse_swa_write:
        assert swa_cache is not None
        output_spans.append((*_tensor_byte_span(swa_cache), "swa_cache"))

    _check_outputs_disjoint(
        output_spans,
        input_spans,
        output_message="MLA reduce-norm outputs must not overlap each other",
        input_message="MLA reduce-norm outputs must not overlap inputs",
    )
    return fuse_kv_rope, split_angles, fuse_swa_write


@program_cache
def _program(
    device_ordinal: int,
    rows: int,
    query_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    pdl: bool,
    release: bool,
    write_projected: bool = False,
    write_qbf: bool = True,
    fuse_kv_rope: bool = False,
    split_angles: bool = False,
    write_scale_rows: bool = True,
    fuse_swa_write: bool = False,
    swa_page_size: int = 128,
    swa_slot_dtype: torch.dtype = torch.int64,
    write_kv: bool = True,
    split_k_slices: int = 4,
    skip_q8: bool = False,
    trim_q: bool = False,
):
    if not fuse_swa_write:
        swa_page_size = 128
        swa_slot_dtype = torch.int64
    write_kv = bool(write_kv)
    split_k_slices = int(split_k_slices)
    skip_q8 = bool(skip_q8)
    trim_q = bool(trim_q)
    if split_k_slices not in SUPPORTED_SPLIT_K_SLICES:
        raise ValueError(f"unsupported MLA split-K slice count: {split_k_slices}")
    raise_if_kernel_resolution_frozen(
        "triton.warmup",
        target=reduce_norm_mxfp8_kernel,
        cache_key=(
            device_ordinal,
            rows,
            query_dtype,
            kv_dtype,
            pdl,
            release,
            write_projected,
            write_qbf,
            fuse_kv_rope,
            split_angles,
            write_scale_rows,
            fuse_swa_write,
            swa_page_size,
            swa_slot_dtype,
            write_kv,
            split_k_slices,
            skip_q8,
            trim_q,
        ),
    )
    warps = 4 if trim_q else 8
    with torch.cuda.device(device_ordinal):
        result = reduce_norm_mxfp8_kernel.warmup(
            torch.float32,
            torch.bfloat16,
            rows * _TOTAL_FEATURES,
            query_dtype,
            kv_dtype,
            torch.float32,
            torch.bfloat16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
            torch.uint8,
            torch.uint8,
            swa_slot_dtype,
            1 << 33,
            1 << 33,
            _Q_FEATURES,
            _KV_FEATURES,
            1e-20,
            1e-4,
            pdl,
            release,
            write_projected,
            write_qbf,
            fuse_kv_rope,
            split_angles,
            write_scale_rows,
            fuse_swa_write,
            swa_page_size,
            write_kv,
            split_k_slices,
            skip_q8,
            trim_q,
            grid=(rows, 2, 1),
            num_warps=warps,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )
        result._init_handles()
        return result


def prepare_reduce_norm(
    projection,
    norm,
    *,
    write_projected: bool = False,
    write_qbf: bool = True,
    fuse_kv_rope: bool | None = None,
    split_angles: bool | None = None,
    write_scale_rows: bool = True,
    fuse_swa_write: bool = False,
    swa_page_size: int = 128,
    swa_slot_dtype: torch.dtype = torch.int64,
    write_kv: bool | None = None,
    skip_q8: bool = False,
) -> bool:
    """Warm up the fused split-K reduce-norm Triton program if compatible."""
    if not supports_reduce_norm(projection, norm):
        return False
    spec = norm.query
    split_k_slices = int(projection.core.lowering.policy.split_k_slices)
    trim_q = _should_trim_q(spec.rows)
    device = torch.device(projection.core.device)
    if device.type != "cuda" or device.index is None:
        raise RuntimeError("MLA reduce-norm preparation requires a CUDA device")
    effective_fuse_kv_rope = (
        bool(spec.fuse_kv_rope) if fuse_kv_rope is None else bool(fuse_kv_rope)
    )
    effective_split_angles = effective_fuse_kv_rope and (
        bool(spec.split_angles) if split_angles is None else bool(split_angles)
    )
    effective_write_kv = (not fuse_swa_write) if write_kv is None else bool(write_kv)
    effective_swa_page_size = int(swa_page_size) if fuse_swa_write else 128
    effective_swa_slot_dtype = swa_slot_dtype if fuse_swa_write else torch.int64
    with torch.cuda.device(device):
        _program(
            device.index,
            spec.rows,
            getattr(torch, spec.query_weight_dtype),
            getattr(torch, spec.kv_weight_dtype),
            norm.programmatic_serialization,
            spec.release_dependents,
            bool(write_projected),
            bool(write_qbf),
            effective_fuse_kv_rope,
            effective_split_angles,
            bool(write_scale_rows),
            bool(fuse_swa_write),
            effective_swa_page_size,
            effective_swa_slot_dtype,
            effective_write_kv,
            split_k_slices,
            bool(skip_q8),
            trim_q,
        )
    return True


def reduce_norm_partials(
    partials: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    projected: torch.Tensor,
    query_low: torch.Tensor,
    kv: torch.Tensor,
    encoded: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    *,
    angles: torch.Tensor | None = None,
    write_projected: bool = False,
    write_qbf: bool = True,
    write_scale_rows: bool = True,
    swa_cache: torch.Tensor | None = None,
    swa_slots: torch.Tensor | None = None,
    swa_page_size: int = 128,
    write_kv: bool = True,
    skip_q8: bool = False,
    pdl: bool = False,
    release_dependents: bool = False,
    trim_q: bool | None = None,
) -> None:
    """Directly reduce ``[S, rows, 1792]`` FP32 partials and run fused Q/KV RMSNorm + MXFP8 + SWA write."""
    if (
        not isinstance(partials, torch.Tensor)
        or partials.ndim != 3
        or not partials.is_cuda
        or partials.dtype != torch.float32
        or not partials.is_contiguous()
        or (_has_real_storage(partials) and partials.data_ptr() % 16)
    ):
        raise ValueError(
            "reduce_norm_partials requires 16-byte aligned contiguous CUDA FP32 [slices, rows, 1792] partials"
        )
    split_k_slices, rows, cols = map(int, partials.shape)
    if (
        split_k_slices not in SUPPORTED_SPLIT_K_SLICES
        or rows <= 0
        or cols != _TOTAL_FEATURES
    ):
        raise ValueError(
            f"unsupported partials shape {tuple(partials.shape)}; "
            f"expected slices in {SUPPORTED_SPLIT_K_SLICES}, rows>0, and cols={_TOTAL_FEATURES}"
        )
    fuse_kv_rope, split_angles, fuse_swa_write = _validate_reduce_norm_operands(
        device=partials.device,
        rows=rows,
        qw=qw,
        kw=kw,
        projected=projected,
        query_low=query_low,
        kv=kv,
        encoded=encoded,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        partials=partials,
        angles=angles,
        write_projected=bool(write_projected),
        write_qbf=bool(write_qbf),
        write_kv=bool(write_kv),
        write_scale_rows=bool(write_scale_rows),
        skip_q8=bool(skip_q8),
        swa_cache=swa_cache,
        swa_slots=swa_slots,
        swa_page_size=swa_page_size,
    )
    if fuse_swa_write:
        assert swa_cache is not None and swa_slots is not None
        swa_cache_arg = swa_cache
        swa_slots_arg = swa_slots
        swa_block_stride = int(swa_cache.stride(0))
        swa_slot_capacity = int(swa_cache.shape[0]) * int(swa_page_size)
        swa_slot_dtype = swa_slots.dtype
        effective_swa_page_size = int(swa_page_size)
    else:
        swa_cache_arg = scale_mma
        swa_slots_arg = scale_mma
        swa_block_stride = 0
        swa_slot_capacity = 0
        swa_slot_dtype = torch.int64
        effective_swa_page_size = 128
    use_trim_q = _should_trim_q(rows) if trim_q is None else bool(trim_q)
    angles_arg = partials if angles is None else angles
    total = rows * _TOTAL_FEATURES
    with torch.cuda.device(partials.device):
        launch = _program(
            partials.device.index,
            rows,
            qw.dtype,
            kw.dtype,
            bool(pdl),
            bool(release_dependents),
            bool(write_projected),
            bool(write_qbf),
            bool(fuse_kv_rope),
            bool(split_angles),
            bool(write_scale_rows),
            bool(fuse_swa_write),
            effective_swa_page_size,
            swa_slot_dtype,
            bool(write_kv),
            split_k_slices,
            bool(skip_q8),
            use_trim_q,
        )
        launch[(rows, 2, 1)](
            partials,
            projected,
            total,
            qw,
            kw,
            angles_arg,
            query_low,
            kv,
            encoded,
            scale_rows,
            scale_mma,
            swa_cache_arg,
            swa_slots_arg,
            swa_block_stride,
            swa_slot_capacity,
            _Q_FEATURES,
            _KV_FEATURES,
            1e-20,
            1e-4,
            bool(pdl),
            bool(release_dependents),
            bool(write_projected),
            bool(write_qbf),
            bool(fuse_kv_rope),
            bool(split_angles),
            bool(write_scale_rows),
            bool(fuse_swa_write),
            effective_swa_page_size,
            bool(write_kv),
            split_k_slices,
            bool(skip_q8),
            use_trim_q,
        )


class _NormalizePartials:
    def __init__(
        self,
        rows,
        arguments,
        pdl,
        release,
        write_projected,
        write_qbf,
        fuse_kv_rope,
        split_angles,
        write_scale_rows=True,
        fuse_swa_write=False,
        swa_cache=None,
        swa_slots=None,
        swa_page_size=128,
        write_kv=True,
        split_k_slices=4,
        skip_q8=False,
    ):
        self.rows = rows
        self.arguments = arguments
        self.pdl = pdl
        self.release = release
        self.write_projected = bool(write_projected)
        self.write_qbf = bool(write_qbf)
        self.fuse_kv_rope = bool(fuse_kv_rope)
        self.split_angles = bool(split_angles)
        self.write_scale_rows = bool(write_scale_rows)
        self.fuse_swa_write = bool(fuse_swa_write)
        self.swa_cache = swa_cache
        self.swa_slots = swa_slots
        self.swa_page_size = int(swa_page_size)
        self.write_kv = bool(write_kv)
        self.split_k_slices = int(split_k_slices)
        self.skip_q8 = bool(skip_q8)
        self.trim_q = _should_trim_q(rows)

    def __getitem__(self, _grid):
        return self.run

    def run(self, partials, projected, total, _block, pdl):
        if (
            total != self.rows * _TOTAL_FEATURES
            or tuple(partials.shape)
            != (self.split_k_slices, self.rows, _TOTAL_FEATURES)
            or not partials.is_contiguous()
            or (_has_real_storage(partials) and partials.data_ptr() % 16)
            or pdl != self.pdl
        ):
            raise ValueError(
                f"MLA normalization requires prepared 16-byte aligned contiguous {self.split_k_slices}-way QKV partials"
            )
        qw, kw, angles, *rest = self.arguments
        angles_arg = partials if angles is None else angles
        if self.fuse_swa_write:
            swa_cache = self.swa_cache
            swa_slots = self.swa_slots
            swa_block_stride = int(swa_cache.stride(0))
            swa_slot_capacity = int(swa_cache.shape[0]) * self.swa_page_size
            swa_slot_dtype = swa_slots.dtype
            effective_swa_page_size = self.swa_page_size
        else:
            swa_cache = rest[-1]
            swa_slots = rest[-1]
            swa_block_stride = 0
            swa_slot_capacity = 0
            swa_slot_dtype = torch.int64
            effective_swa_page_size = 128
        with torch.cuda.device(partials.device):
            launch = _program(
                partials.device.index,
                self.rows,
                qw.dtype,
                kw.dtype,
                pdl,
                self.release,
                self.write_projected,
                self.write_qbf,
                self.fuse_kv_rope,
                self.split_angles,
                self.write_scale_rows,
                self.fuse_swa_write,
                effective_swa_page_size,
                swa_slot_dtype,
                self.write_kv,
                self.split_k_slices,
                self.skip_q8,
                self.trim_q,
            )
            launch[(self.rows, 2, 1)](
                partials,
                projected,
                total,
                qw,
                kw,
                angles_arg,
                *rest,
                swa_cache,
                swa_slots,
                swa_block_stride,
                swa_slot_capacity,
                _Q_FEATURES,
                _KV_FEATURES,
                1e-20,
                1e-4,
                pdl,
                self.release,
                self.write_projected,
                self.write_qbf,
                self.fuse_kv_rope,
                self.split_angles,
                self.write_scale_rows,
                self.fuse_swa_write,
                effective_swa_page_size,
                self.write_kv,
                self.split_k_slices,
                self.skip_q8,
                self.trim_q,
            )


def _run_impl(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    projected: torch.Tensor,
    workspace: torch.Tensor,
    query_low: torch.Tensor,
    kv: torch.Tensor,
    encoded: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    projection_handle: int,
    norm_handle: int,
    angles: torch.Tensor | None = None,
    write_projected: bool = False,
    write_qbf: bool = True,
    write_scale_rows: bool = True,
    swa_cache: torch.Tensor | None = None,
    swa_slots: torch.Tensor | None = None,
    swa_page_size: int = 128,
    write_kv: bool = True,
    skip_q8: bool = False,
) -> None:
    projection = require_prepared(
        plan_from_handle(projection_handle), "gemm.mm", a.device
    )
    norm = require_prepared(
        plan_from_handle(norm_handle), "quantization.mla_norm_mxfp8", a.device
    )
    if not supports_reduce_norm(projection, norm):
        raise ValueError(
            "MLA projection and normalization plans no longer support fused split-K reduction"
        )
    rows, columns = a.shape
    spec = norm.query
    if (
        rows != spec.rows
        or tuple(b.shape) != (_TOTAL_FEATURES, columns)
        or qw.dtype != getattr(torch, spec.query_weight_dtype)
        or kw.dtype != getattr(torch, spec.kv_weight_dtype)
    ):
        raise ValueError(
            "MLA projection operands differ from the normalization geometry"
        )
    fuse_kv_rope, split_angles, fuse_swa_write = _validate_reduce_norm_operands(
        device=a.device,
        rows=rows,
        qw=qw,
        kw=kw,
        projected=projected,
        query_low=query_low,
        kv=kv,
        encoded=encoded,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        workspace=workspace,
        extra_inputs=(
            ("a", a),
            ("a_scale", a_scale),
            ("b", b),
            ("b_scale", b_scale),
        ),
        angles=angles,
        write_projected=bool(write_projected),
        write_qbf=bool(write_qbf),
        write_kv=bool(write_kv),
        write_scale_rows=bool(write_scale_rows),
        skip_q8=bool(skip_q8),
        swa_cache=swa_cache,
        swa_slots=swa_slots,
        swa_page_size=swa_page_size,
    )
    if spec.fuse_kv_rope and not fuse_kv_rope:
        raise ValueError(
            "MLA normalization plan with fuse_kv_rope=True requires angles"
        )
    if spec.fuse_kv_rope and split_angles != bool(spec.split_angles):
        raise ValueError(
            "MLA fused KV rotary angles layout differs from prepared normalization plan"
        )
    sfa = dense_scale_view_from_storage(a_scale, rows, columns)
    sfb = dense_scale_view_from_storage(b_scale, _TOTAL_FEATURES, columns)
    split_k_slices = int(projection.core.lowering.policy.split_k_slices)
    reduction = _NormalizePartials(
        rows,
        (qw, kw, angles, query_low, kv, encoded, scale_rows, scale_mma),
        norm.programmatic_serialization,
        spec.release_dependents,
        write_projected,
        write_qbf,
        fuse_kv_rope,
        split_angles,
        write_scale_rows=write_scale_rows,
        fuse_swa_write=fuse_swa_write,
        swa_cache=swa_cache,
        swa_slots=swa_slots,
        swa_page_size=swa_page_size,
        write_kv=write_kv,
        split_k_slices=split_k_slices,
        skip_q8=skip_q8,
    )
    execution = replace(projection, core=replace(projection.core, reduction=reduction))
    with torch.cuda.device(a.device):
        execution.run(
            a.view(rows, columns, 1),
            sfa,
            b.view(_TOTAL_FEATURES, columns, 1),
            sfb,
            None,
            projected.view(rows, _TOTAL_FEATURES, 1),
            workspace.view(torch.float32),
            torch.bfloat16,
            None,
        )


@torch.library.custom_op(
    "b12x::mla_qkv_reduce_norm",
    mutates_args=(
        "projected",
        "workspace",
        "query_low",
        "kv",
        "encoded",
        "scale_rows",
        "scale_mma",
    ),
)
def run_reduce_norm(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    projected: torch.Tensor,
    workspace: torch.Tensor,
    query_low: torch.Tensor,
    kv: torch.Tensor,
    encoded: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    projection_handle: int,
    norm_handle: int,
    angles: torch.Tensor | None = None,
    write_projected: bool = False,
    write_qbf: bool = True,
    write_scale_rows: bool = True,
    skip_q8: bool = False,
) -> None:
    _run_impl(
        a,
        a_scale,
        b,
        b_scale,
        qw,
        kw,
        projected,
        workspace,
        query_low,
        kv,
        encoded,
        scale_rows,
        scale_mma,
        projection_handle,
        norm_handle,
        angles=angles,
        write_projected=write_projected,
        write_qbf=write_qbf,
        write_scale_rows=write_scale_rows,
        skip_q8=skip_q8,
    )


@run_reduce_norm.register_fake
def _run_reduce_norm_fake(
    a,
    a_scale,
    b,
    b_scale,
    qw,
    kw,
    projected,
    workspace,
    query_low,
    kv,
    encoded,
    scale_rows,
    scale_mma,
    projection_handle,
    norm_handle,
    angles=None,
    write_projected=False,
    write_qbf=True,
    write_scale_rows=True,
    skip_q8=False,
):
    pass


@torch.library.custom_op(
    "b12x::mla_qkv_reduce_norm_swa",
    mutates_args=(
        "projected",
        "workspace",
        "query_low",
        "kv",
        "encoded",
        "scale_rows",
        "scale_mma",
        "swa_cache",
    ),
)
def run_reduce_norm_with_swa(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    qw: torch.Tensor,
    kw: torch.Tensor,
    projected: torch.Tensor,
    workspace: torch.Tensor,
    query_low: torch.Tensor,
    kv: torch.Tensor,
    encoded: torch.Tensor,
    scale_rows: torch.Tensor,
    scale_mma: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_slots: torch.Tensor,
    projection_handle: int,
    norm_handle: int,
    swa_page_size: int = 128,
    angles: torch.Tensor | None = None,
    write_projected: bool = False,
    write_qbf: bool = True,
    write_scale_rows: bool = True,
    write_kv: bool = False,
    skip_q8: bool = False,
) -> None:
    _run_impl(
        a,
        a_scale,
        b,
        b_scale,
        qw,
        kw,
        projected,
        workspace,
        query_low,
        kv,
        encoded,
        scale_rows,
        scale_mma,
        projection_handle,
        norm_handle,
        angles=angles,
        write_projected=write_projected,
        write_qbf=write_qbf,
        write_scale_rows=write_scale_rows,
        swa_cache=swa_cache,
        swa_slots=swa_slots,
        swa_page_size=swa_page_size,
        write_kv=write_kv,
        skip_q8=skip_q8,
    )


@run_reduce_norm_with_swa.register_fake
def _run_reduce_norm_with_swa_fake(
    a,
    a_scale,
    b,
    b_scale,
    qw,
    kw,
    projected,
    workspace,
    query_low,
    kv,
    encoded,
    scale_rows,
    scale_mma,
    swa_cache,
    swa_slots,
    projection_handle,
    norm_handle,
    swa_page_size=128,
    angles=None,
    write_projected=False,
    write_qbf=True,
    write_scale_rows=True,
    write_kv=False,
    skip_q8=False,
):
    pass
