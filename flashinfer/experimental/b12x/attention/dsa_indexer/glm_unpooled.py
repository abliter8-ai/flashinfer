# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared unpooled GLM-5.4 DSA indexer key writer and query quantizer.

Each token key passes through FP32 LayerNorm rounded to BF16, optional
interleaved 1D or 3D MRoPE on the leading rotary channels, optional orthonormal
128-channel Walsh-Hadamard rotation rounded to BF16, and FP8 E4M3 quantization
into caller-owned planar 64-record uint8 pages. Query rows apply optional
interleaved MRoPE, optional Hadamard rotation, and FP8 E4M3 quantization while
folding query row scales and head/dimension normalization into FP32 head
weights for ``b12x.attention.dsa_indexer``.

Compile-time specialization is restricted to static geometry and transform
switches (head/rotary/page dimensions, Hadamard, MRoPE enablement, axis count,
packed 64-bit axis schedule, power-of-two scaling, and key-norm weight dtype).
Token count, head count, tensor strides, page byte stride, slot capacity,
LayerNorm epsilon, inverse frequencies, and head weight normalization remain
runtime arguments so a model configuration compiles one key-write cubin and one
query-preparation cubin across all batch sizes and layers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x.preparation import (
    FrozenMapping,
    MemoryRequirements,
    Plan,
    make_fixed_contract,
)
from b12x.preparation.types import plan_from_handle, require_prepared

from .._shared.mrope import compute_mrope_axes, pack_mrope_axes_mask
from ._glm_pool_kernels import _fwht128, _write_pool

INDEX_HEAD_DIM = 128
INDEX_ROPE_DIM = 64
INDEX_PAGE_SIZE = 64
FP8_E4M3_MAX = 448.0
GLM54_MROPE_SECTION: tuple[int, int, int] = (8, 12, 12)
GLM54_MROPE_AXES_MASK: int = pack_mrope_axes_mask(GLM54_MROPE_SECTION)


@triton.jit
def _decode_mrope_axis(pair, HALF_ROPE: tl.constexpr, AXES_MASK: tl.constexpr):
    lo: tl.constexpr = AXES_MASK & 0xFFFFFFFF
    hi: tl.constexpr = (AXES_MASK >> 32) & 0xFFFFFFFF
    word = tl.where(
        pair >= 16,
        tl.full((HALF_ROPE,), hi, tl.uint32),
        tl.full((HALF_ROPE,), lo, tl.uint32),
    )
    shift = ((pair & 15) * 2).to(tl.uint32)
    return ((word >> shift) & 3).to(tl.int32)


@triton.jit
def _apply_interleaved_mrope(
    x,
    position_ids_ptr,
    inv_freq_ptr,
    token,
    pos_axis_stride,
    pos_token_stride,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    AXES_MASK: tl.constexpr,
):
    half_rope: tl.constexpr = ROPE_DIM // 2
    pair = tl.arange(0, half_rope)
    base = token * pos_token_stride
    if POSITION_AXES == 3:
        p0 = tl.load(position_ids_ptr + base).to(tl.float32)
        p1 = tl.load(position_ids_ptr + pos_axis_stride + base).to(tl.float32)
        p2 = tl.load(position_ids_ptr + 2 * pos_axis_stride + base).to(tl.float32)
        axis = _decode_mrope_axis(pair, half_rope, AXES_MASK)
        pos = tl.where(axis == 0, p0, tl.where(axis == 1, p1, p2))
    else:
        pos = tl.load(position_ids_ptr + base).to(tl.float32)
    inv_f = tl.load(inv_freq_ptr + pair).to(tl.float32)
    angle = pos * inv_f
    cos = libdevice.cos(angle).to(tl.bfloat16).to(tl.float32)
    sin = libdevice.sin(angle).to(tl.bfloat16).to(tl.float32)

    # Interleaved rotary inputs pair adjacent even/odd channels and emit
    # de-interleaved [rot_even, rot_odd] matching apply_rotary_pos_emb_interleave.
    x_rot, x_pass = tl.split(tl.trans(tl.reshape(x, (2, ROPE_DIM))))
    x1, x2 = tl.split(tl.reshape(x_rot, (half_rope, 2)))
    rot_even = (
        (
            (x1 * cos).to(tl.bfloat16).to(tl.float32)
            - (x2 * sin).to(tl.bfloat16).to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    rot_odd = (
        (
            (x2 * cos).to(tl.bfloat16).to(tl.float32)
            + (x1 * sin).to(tl.bfloat16).to(tl.float32)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    rot = tl.reshape(tl.trans(tl.join(rot_even, rot_odd)), (ROPE_DIM,))
    return tl.reshape(tl.trans(tl.join(rot, x_pass)), (HEAD_DIM,))


@triton.jit(
    do_not_specialize=[
        "k_stride_0",
        "pos_axis_stride",
        "pos_token_stride",
        "page_stride_bytes",
        "slot_capacity",
        "eps",
    ]
)
def _write_unpooled_keys_kernel(
    k_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    position_ids_ptr,
    inv_freq_ptr,
    cache_fp8_ptr,
    cache_fp32_ptr,
    slot_mapping_ptr,
    k_stride_0,
    pos_axis_stride,
    pos_token_stride,
    page_stride_bytes,
    slot_capacity,
    eps,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HADAMARD: tl.constexpr,
    APPLY_MROPE: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    AXES_MASK: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    valid = (slot >= 0) & (slot < slot_capacity.to(tl.int64))
    if valid:
        dim = tl.arange(0, HEAD_DIM)
        k_row_stride = tl.multiple_of(k_stride_0.to(tl.int64), 8)
        x = tl.load(k_ptr + token * k_row_stride + dim).to(tl.float32)
        mean = tl.sum(x, axis=0) * (1.0 / HEAD_DIM)
        centered = x - mean
        var = tl.sum(centered * centered, axis=0) * (1.0 / HEAD_DIM)
        inv_std = tl.rsqrt(var + eps)
        w = tl.load(norm_weight_ptr + dim).to(tl.float32)
        b = tl.load(norm_bias_ptr + dim).to(tl.float32)
        x = (centered * inv_std * w + b).to(tl.bfloat16).to(tl.float32)
        if APPLY_MROPE:
            x = _apply_interleaved_mrope(
                x,
                position_ids_ptr,
                inv_freq_ptr,
                token,
                pos_axis_stride.to(tl.int64),
                pos_token_stride.to(tl.int64),
                HEAD_DIM,
                ROPE_DIM,
                POSITION_AXES,
                AXES_MASK,
            )
        page_stride = tl.multiple_of(page_stride_bytes.to(tl.int64), 16)
        _write_pool(
            cache_fp8_ptr,
            cache_fp32_ptr,
            slot,
            x,
            dim,
            dim < HEAD_DIM,
            valid,
            page_stride,
            PAGE_SIZE,
            HEAD_DIM,
            FP8_MAX,
            HADAMARD=HADAMARD,
            POWER_OF_TWO_SCALE=POWER_OF_TWO_SCALE,
        )


@triton.jit(
    do_not_specialize=[
        "q_stride_0",
        "q_stride_1",
        "q_out_stride_0",
        "q_out_stride_1",
        "scale_stride_0",
        "weights_in_stride_0",
        "weights_out_stride_0",
        "pos_axis_stride",
        "pos_token_stride",
        "weight_norm",
    ]
)
def _prepare_unpooled_queries_kernel(
    q_ptr,
    weights_in_ptr,
    position_ids_ptr,
    inv_freq_ptr,
    q_fp8_ptr,
    q_scales_ptr,
    weights_out_ptr,
    q_stride_0,
    q_stride_1,
    q_out_stride_0,
    q_out_stride_1,
    scale_stride_0,
    weights_in_stride_0,
    weights_out_stride_0,
    pos_axis_stride,
    pos_token_stride,
    weight_norm,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HADAMARD: tl.constexpr,
    APPLY_MROPE: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    AXES_MASK: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    dim = tl.arange(0, HEAD_DIM)
    q_s0 = tl.multiple_of(q_stride_0.to(tl.int64), 8)
    q_s1 = tl.multiple_of(q_stride_1.to(tl.int64), 8)
    x = tl.load(q_ptr + token * q_s0 + head * q_s1 + dim).to(tl.float32)
    if APPLY_MROPE:
        x = _apply_interleaved_mrope(
            x,
            position_ids_ptr,
            inv_freq_ptr,
            token,
            pos_axis_stride.to(tl.int64),
            pos_token_stride.to(tl.int64),
            HEAD_DIM,
            ROPE_DIM,
            POSITION_AXES,
            AXES_MASK,
        )
    if HADAMARD:
        x = _fwht128(x).to(tl.bfloat16).to(tl.float32)
    absmax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    if POWER_OF_TWO_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(absmax / FP8_MAX)))
        quantized = tl.minimum(tl.maximum(x / scale, -FP8_MAX), FP8_MAX)
    else:
        scale = tl.div_rn(absmax, FP8_MAX)
        inverse_scale = tl.div_rn(1.0, scale)
        quantized = tl.minimum(tl.maximum(x * inverse_scale, -FP8_MAX), FP8_MAX)
    q_out_s0 = tl.multiple_of(q_out_stride_0.to(tl.int64), 16)
    q_out_s1 = tl.multiple_of(q_out_stride_1.to(tl.int64), 16)
    tl.store(q_fp8_ptr + token * q_out_s0 + head * q_out_s1 + dim, quantized)
    tl.store(q_scales_ptr + token * scale_stride_0.to(tl.int64) + head, scale)
    w = tl.load(weights_in_ptr + token * weights_in_stride_0.to(tl.int64) + head).to(
        tl.float32
    )
    w_out = (w * scale) * weight_norm
    tl.store(weights_out_ptr + token * weights_out_stride_0.to(tl.int64) + head, w_out)


def _validate_axes_mask(axes_mask: int, rope_dim: int) -> None:
    if type(axes_mask) is not int or not (0 <= axes_mask < (1 << 64)):
        raise ValueError("axes_mask must be an unsigned 64-bit integer")
    half_rope = rope_dim // 2
    for pair in range(half_rope):
        axis = (axes_mask >> (2 * pair)) & 0x3
        if axis not in (0, 1, 2):
            raise ValueError(
                f"axes_mask contains invalid axis {axis} at rotary pair {pair}"
            )


def _normalize_norm_dtype(dtype: torch.dtype | str) -> str:
    if isinstance(dtype, torch.dtype):
        name = str(dtype).removeprefix("torch.")
    elif isinstance(dtype, str):
        name = dtype.removeprefix("torch.")
    else:
        raise TypeError(
            "norm_dtype must be torch.float32, torch.bfloat16, or dtype name"
        )
    if name not in ("float32", "bfloat16"):
        raise ValueError(f"norm_dtype must be float32 or bfloat16, got {name!r}")
    return name


def _normalize_device(device: torch.device | str) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


@dataclass(frozen=True, kw_only=True)
class UnpooledQuery:
    """Static compile-time specialization key for unpooled GLM-5.4 indexer kernels."""

    mode: str
    head_dim: int = INDEX_HEAD_DIM
    rope_dim: int = INDEX_ROPE_DIM
    page_size: int = INDEX_PAGE_SIZE
    hadamard: bool = True
    apply_mrope: bool = True
    position_axes: int = 3
    axes_mask: int = GLM54_MROPE_AXES_MASK
    power_of_two_scale: bool = True
    norm_dtype: str = "float32"

    def __post_init__(self):
        if self.mode not in ("write_keys", "prepare_queries"):
            raise ValueError("mode must be 'write_keys' or 'prepare_queries'")
        if type(self.head_dim) is not int or self.head_dim != INDEX_HEAD_DIM:
            raise ValueError(f"head_dim must be {INDEX_HEAD_DIM}")
        if type(self.rope_dim) is not int or self.rope_dim != INDEX_ROPE_DIM:
            raise ValueError(f"rope_dim must be {INDEX_ROPE_DIM}")
        if type(self.page_size) is not int or self.page_size != INDEX_PAGE_SIZE:
            raise ValueError(f"page_size must be {INDEX_PAGE_SIZE}")
        for flag_name in ("hadamard", "apply_mrope", "power_of_two_scale"):
            if type(getattr(self, flag_name)) is not bool:
                raise TypeError(f"{flag_name} must be a boolean")
        if type(self.position_axes) is not int or self.position_axes not in (1, 3):
            raise ValueError("position_axes must be 1 or 3")
        if self.apply_mrope and self.position_axes == 3:
            _validate_axes_mask(self.axes_mask, self.rope_dim)
        elif type(self.axes_mask) is not int or not (0 <= self.axes_mask < (1 << 64)):
            raise ValueError("axes_mask must be an unsigned 64-bit integer")
        if self.norm_dtype not in ("float32", "bfloat16"):
            raise ValueError("norm_dtype must be 'float32' or 'bfloat16'")


_CONTRACT = make_fixed_contract(
    component_id="attention.dsa_indexer.glm_unpooled",
    query_type=UnpooledQuery,
    backend="triton",
)


@dataclass(frozen=True)
class _Pointer:
    dtype: torch.dtype
    align: int = 16

    def data_ptr(self) -> int:
        return self.align


@program_cache(scope="preparation")
def compile_unpooled(payload, ordinal):
    """Compile and cache one Triton program for the declared static query."""
    query = UnpooledQuery(**dict(payload))
    bf16_16 = _Pointer(torch.bfloat16, 16)
    fp8_16 = _Pointer(torch.float8_e4m3fn, 16)
    fp32_16 = _Pointer(torch.float32, 16)
    fp32_4 = _Pointer(torch.float32, 4)
    i64_8 = _Pointer(torch.int64, 8)
    norm_ptr = _Pointer(
        torch.float32 if query.norm_dtype == "float32" else torch.bfloat16, 16
    )
    with torch.cuda.device(ordinal):
        if query.mode == "write_keys":
            return (
                _write_unpooled_keys_kernel.warmup(
                    bf16_16,
                    norm_ptr,
                    norm_ptr,
                    i64_8,
                    fp32_16,
                    fp8_16,
                    fp32_16,
                    i64_8,
                    query.head_dim,
                    3,
                    3,
                    query.page_size * (query.head_dim + 4),
                    3,
                    1e-6,
                    query.head_dim,
                    query.rope_dim,
                    query.page_size,
                    FP8_E4M3_MAX,
                    query.hadamard,
                    query.apply_mrope,
                    query.position_axes,
                    query.axes_mask,
                    query.power_of_two_scale,
                    num_warps=1,
                    grid=(1,),
                ),
            )
        return (
            _prepare_unpooled_queries_kernel.warmup(
                bf16_16,
                fp32_4,
                i64_8,
                fp32_16,
                fp8_16,
                fp32_4,
                fp32_4,
                query.head_dim,
                query.head_dim,
                query.head_dim,
                query.head_dim,
                3,
                3,
                3,
                3,
                3,
                1.0 / 64.0,
                query.head_dim,
                query.rope_dim,
                FP8_E4M3_MAX,
                query.hadamard,
                query.apply_mrope,
                query.position_axes,
                query.axes_mask,
                query.power_of_two_scale,
                num_warps=1,
                grid=(1, 1),
            ),
        )


def _check_aligned(
    tensors: tuple[torch.Tensor, ...], device: torch.device, align: int
) -> None:
    if any(t.device != device or t.data_ptr() % align for t in tensors):
        raise ValueError(
            f"unpooled indexer operands must share device {device} and be {align}-byte aligned"
        )


def _validate_mrope_inputs(
    position_ids: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    *,
    tokens: int,
    query: UnpooledQuery,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int, int]:
    if not query.apply_mrope:
        return None, None, 0, 0
    if position_ids is None or inv_freq is None:
        raise ValueError("position_ids and inv_freq are required when apply_mrope=True")
    if position_ids.dtype != torch.int64:
        raise ValueError(f"position_ids must be torch.int64, got {position_ids.dtype}")
    if query.position_axes == 3:
        if position_ids.ndim != 2 or tuple(position_ids.shape) != (3, tokens):
            raise ValueError(
                f"3-axis position_ids must have shape (3, {tokens}), got {tuple(position_ids.shape)}"
            )
        pos_axis_stride = int(position_ids.stride(0))
        pos_token_stride = int(position_ids.stride(1))
    else:
        if position_ids.ndim == 2:
            if tuple(position_ids.shape) != (1, tokens):
                raise ValueError(
                    f"1-axis position_ids must have shape (1, {tokens}) or ({tokens},), "
                    f"got {tuple(position_ids.shape)}"
                )
            pos_axis_stride = int(position_ids.stride(0))
            pos_token_stride = int(position_ids.stride(1))
        elif position_ids.ndim == 1:
            if tuple(position_ids.shape) != (tokens,):
                raise ValueError(
                    f"1-axis position_ids must have shape ({tokens},), got {tuple(position_ids.shape)}"
                )
            pos_axis_stride = 0
            pos_token_stride = int(position_ids.stride(0))
        else:
            raise ValueError(
                f"1-axis position_ids must be rank-1 or rank-2, got {tuple(position_ids.shape)}"
            )
    half_rope = query.rope_dim // 2
    if (
        inv_freq.ndim != 1
        or inv_freq.shape != (half_rope,)
        or inv_freq.dtype != torch.float32
        or not inv_freq.is_contiguous()
    ):
        raise ValueError(
            f"inv_freq must be contiguous float32 ({half_rope},), "
            f"got {tuple(inv_freq.shape)} {inv_freq.dtype}"
        )
    _check_aligned((position_ids,), device, 8)
    _check_aligned((inv_freq,), device, 16)
    return position_ids, inv_freq, pos_axis_stride, pos_token_stride


def _validate_index_k_cache(
    index_k_cache: torch.Tensor, *, query: UnpooledQuery
) -> tuple[int, int]:
    page_bytes = query.page_size * (query.head_dim + 4)
    if index_k_cache.dtype != torch.uint8:
        raise ValueError(
            f"index_k_cache must be torch.uint8, got {index_k_cache.dtype}"
        )
    if index_k_cache.ndim == 3:
        if tuple(index_k_cache.shape[1:]) != (query.page_size, query.head_dim + 4):
            raise ValueError(
                f"3D index_k_cache must have shape (num_pages, {query.page_size}, "
                f"{query.head_dim + 4}), got {tuple(index_k_cache.shape)}"
            )
        if tuple(index_k_cache.stride()[1:]) != (query.head_dim + 4, 1):
            raise ValueError(
                "3D index_k_cache pages must have contiguous inner strides "
                f"({query.head_dim + 4}, 1)"
            )
    elif index_k_cache.ndim == 2:
        if index_k_cache.shape[1] != page_bytes or index_k_cache.stride(1) != 1:
            raise ValueError(
                f"2D index_k_cache must have contiguous width {page_bytes}, "
                f"got shape={tuple(index_k_cache.shape)} stride={tuple(index_k_cache.stride())}"
            )
    else:
        raise ValueError(
            f"index_k_cache must be rank-2 or rank-3, got {tuple(index_k_cache.shape)}"
        )
    num_pages = int(index_k_cache.shape[0])
    page_stride_bytes = int(index_k_cache.stride(0))
    if num_pages <= 0:
        raise ValueError("index_k_cache must contain at least one page")
    if page_stride_bytes < page_bytes or page_stride_bytes % 16 != 0:
        raise ValueError(
            f"index_k_cache page stride {page_stride_bytes} must be >= {page_bytes} "
            "and 16-byte aligned"
        )
    return page_stride_bytes, num_pages * query.page_size


def _byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    if tensor.numel() == 0:
        return start, start
    span_elems = 1 + sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return start, start + span_elems * tensor.element_size()


def _check_weights_aliasing(weights: torch.Tensor, weights_out: torch.Tensor) -> None:
    if weights_out is weights:
        return
    if (
        weights.data_ptr() == weights_out.data_ptr()
        and weights.shape == weights_out.shape
        and weights.stride() == weights_out.stride()
        and weights.dtype == weights_out.dtype
    ):
        return
    a0, a1 = _byte_span(weights)
    b0, b1 = _byte_span(weights_out)
    if a0 < b1 and b0 < a1:
        raise ValueError("weights and weights_out must not partially overlap")


@dataclass(frozen=True)
class _State:
    query: UnpooledQuery
    programs: tuple

    def write_keys(
        self,
        k: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        index_k_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        inv_freq: torch.Tensor | None = None,
        eps: float = 1e-6,
        slot_capacity: int | None = None,
    ) -> None:
        q = self.query
        if q.mode != "write_keys":
            raise ValueError("prepared plan is for query preparation, not key writes")
        if (
            k.ndim != 2
            or k.shape[0] <= 0
            or k.shape[1] != q.head_dim
            or k.dtype != torch.bfloat16
            or k.stride(1) != 1
            or k.stride(0) % 8 != 0
        ):
            raise ValueError(
                f"k must be BF16 [tokens, {q.head_dim}] with unit inner stride and "
                "16-byte-aligned row stride"
            )
        tokens = int(k.shape[0])
        expected_norm_dtype = (
            torch.float32 if q.norm_dtype == "float32" else torch.bfloat16
        )
        for name, param in (("norm_weight", norm_weight), ("norm_bias", norm_bias)):
            if (
                param.ndim != 1
                or param.shape != (q.head_dim,)
                or param.dtype != expected_norm_dtype
                or not param.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be contiguous {expected_norm_dtype} ({q.head_dim},), "
                    f"got {tuple(param.shape)} {param.dtype}"
                )
        page_stride_bytes, cache_slots = _validate_index_k_cache(index_k_cache, query=q)
        if slot_capacity is None:
            resolved_capacity = cache_slots
        else:
            if type(slot_capacity) is not int or not (
                0 <= slot_capacity <= cache_slots
            ):
                raise ValueError(
                    f"slot_capacity must be an integer in [0, {cache_slots}], "
                    f"got {slot_capacity}"
                )
            resolved_capacity = slot_capacity
        if (
            slot_mapping.ndim != 1
            or slot_mapping.shape != (tokens,)
            or slot_mapping.dtype != torch.int64
            or not slot_mapping.is_contiguous()
        ):
            raise ValueError(
                f"slot_mapping must be contiguous int64 ({tokens},), "
                f"got {tuple(slot_mapping.shape)} {slot_mapping.dtype}"
            )
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val < 0.0:
            raise ValueError(f"eps must be a finite non-negative float, got {eps}")
        device = k.device
        _check_aligned((k, norm_weight, norm_bias, index_k_cache), device, 16)
        _check_aligned((slot_mapping,), device, 8)
        pos, freq, pos_axis_stride, pos_token_stride = _validate_mrope_inputs(
            position_ids, inv_freq, tokens=tokens, query=q, device=device
        )
        cache_fp8 = index_k_cache.view(torch.float8_e4m3fn)
        cache_fp32 = index_k_cache.view(torch.float32)
        pos_arg = slot_mapping if pos is None else pos
        freq_arg = cache_fp32 if freq is None else freq
        self.programs[0][(tokens, 1, 1)](
            k,
            norm_weight,
            norm_bias,
            pos_arg,
            freq_arg,
            cache_fp8,
            cache_fp32,
            slot_mapping,
            int(k.stride(0)),
            pos_axis_stride,
            pos_token_stride,
            page_stride_bytes,
            resolved_capacity,
            eps_val,
            q.head_dim,
            q.rope_dim,
            q.page_size,
            FP8_E4M3_MAX,
            q.hadamard,
            q.apply_mrope,
            q.position_axes,
            q.axes_mask,
            q.power_of_two_scale,
        )

    def prepare_queries(
        self,
        q: torch.Tensor,
        weights: torch.Tensor,
        q_fp8: torch.Tensor,
        q_scales: torch.Tensor,
        weights_out: torch.Tensor | None = None,
        *,
        position_ids: torch.Tensor | None = None,
        inv_freq: torch.Tensor | None = None,
        weight_scale: float | None = None,
    ) -> None:
        spec = self.query
        if spec.mode != "prepare_queries":
            raise ValueError("prepared plan is for key writes, not query preparation")
        if (
            q.ndim != 3
            or q.shape[0] <= 0
            or q.shape[1] <= 0
            or q.shape[2] != spec.head_dim
            or q.dtype != torch.bfloat16
            or q.stride(2) != 1
            or q.stride(1) % 8 != 0
            or q.stride(0) % 8 != 0
        ):
            raise ValueError(
                f"q must be BF16 [tokens, num_heads, {spec.head_dim}] with unit inner "
                "stride and 16-byte-aligned head/token strides"
            )
        tokens, num_heads, _ = (int(v) for v in q.shape)
        if (
            q_fp8.ndim != 3
            or tuple(q_fp8.shape) != (tokens, num_heads, spec.head_dim)
            or q_fp8.dtype != torch.float8_e4m3fn
            or q_fp8.stride(2) != 1
            or q_fp8.stride(1) % 16 != 0
            or q_fp8.stride(0) % 16 != 0
        ):
            raise ValueError(
                f"q_fp8 must be float8_e4m3fn ({tokens}, {num_heads}, {spec.head_dim}) "
                "with unit inner stride and 16-byte-aligned head/token strides"
            )
        target_weights = weights if weights_out is None else weights_out
        for name, tensor in (
            ("weights", weights),
            ("q_scales", q_scales),
            ("weights_out", target_weights),
        ):
            if (
                tensor.ndim != 2
                or tuple(tensor.shape) != (tokens, num_heads)
                or tensor.dtype != torch.float32
                or tensor.stride(1) != 1
            ):
                raise ValueError(
                    f"{name} must be float32 ({tokens}, {num_heads}) with unit inner stride, "
                    f"got {tuple(tensor.shape)} {tensor.dtype}"
                )
        device = q.device
        _check_aligned((q, q_fp8), device, 16)
        _check_aligned((weights, q_scales, target_weights), device, 4)
        _check_weights_aliasing(weights, target_weights)
        if weight_scale is None:
            resolved_weight_norm = float((num_heads * spec.head_dim) ** -0.5)
        else:
            resolved_weight_norm = float(weight_scale)
            if not math.isfinite(resolved_weight_norm):
                raise ValueError(f"weight_scale must be finite, got {weight_scale}")
        pos, freq, pos_axis_stride, pos_token_stride = _validate_mrope_inputs(
            position_ids, inv_freq, tokens=tokens, query=spec, device=device
        )
        # Unused pointer arguments are statically elided when APPLY_MROPE is False.
        pos_arg = q if pos is None else pos
        freq_arg = q_fp8 if freq is None else freq
        self.programs[0][(tokens, num_heads, 1)](
            q,
            weights,
            pos_arg,
            freq_arg,
            q_fp8,
            q_scales,
            target_weights,
            int(q.stride(0)),
            int(q.stride(1)),
            int(q_fp8.stride(0)),
            int(q_fp8.stride(1)),
            int(q_scales.stride(0)),
            int(weights.stride(0)),
            int(target_weights.stride(0)),
            pos_axis_stride,
            pos_token_stride,
            resolved_weight_norm,
            spec.head_dim,
            spec.rope_dim,
            FP8_E4M3_MAX,
            spec.hadamard,
            spec.apply_mrope,
            spec.position_axes,
            spec.axes_mask,
            spec.power_of_two_scale,
        )


def _resolve_mrope_fields(
    *,
    rope_dim: int,
    apply_mrope: bool,
    position_axes: int,
    mrope_section: tuple[int, int, int] | None,
    axes_mask: int | None,
) -> tuple[int, int]:
    if type(apply_mrope) is not bool:
        raise TypeError("apply_mrope must be a boolean")
    if not apply_mrope:
        return 1, 0
    if type(position_axes) is not int or position_axes not in (1, 3):
        raise ValueError("position_axes must be 1 or 3")
    if position_axes == 1:
        if mrope_section is not None or axes_mask not in (None, 0):
            raise ValueError("mrope_section and axes_mask require position_axes=3")
        return 1, 0
    if mrope_section is not None and axes_mask is not None:
        raise ValueError("pass either mrope_section or axes_mask, not both")
    if axes_mask is not None:
        _validate_axes_mask(axes_mask, rope_dim)
        return 3, axes_mask
    section = GLM54_MROPE_SECTION if mrope_section is None else mrope_section
    axes = compute_mrope_axes(section)
    if len(axes) * 2 != rope_dim:
        raise ValueError(
            f"mrope_section sum {len(axes)} must equal rope_dim // 2 ({rope_dim // 2})"
        )
    return 3, pack_mrope_axes_mask(section)


def _plan(query: UnpooledQuery, device: torch.device) -> Plan:
    payload = _CONTRACT.encode_query(query)
    return Plan(
        contract=_CONTRACT,
        query=query,
        invocation=FrozenMapping(),
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.attention.dsa_indexer.glm_unpooled:compile_unpooled",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=lambda selection, detected: _State(
            query, load_programs(compile_unpooled(payload, detected.ordinal))
        ),
        _device=device,
    )


def plan_write_keys(
    device: torch.device | str,
    *,
    head_dim: int = INDEX_HEAD_DIM,
    rope_dim: int = INDEX_ROPE_DIM,
    page_size: int = INDEX_PAGE_SIZE,
    hadamard: bool = True,
    apply_mrope: bool = True,
    position_axes: int = 3,
    mrope_section: tuple[int, int, int] | None = None,
    axes_mask: int | None = None,
    power_of_two_scale: bool = True,
    norm_dtype: torch.dtype | str = torch.float32,
) -> Plan:
    """Declare a prepared plan for unpooled FP8 index-key normalization, rotation, and cache write."""
    resolved_axes, resolved_mask = _resolve_mrope_fields(
        rope_dim=rope_dim,
        apply_mrope=apply_mrope,
        position_axes=position_axes,
        mrope_section=mrope_section,
        axes_mask=axes_mask,
    )
    query = UnpooledQuery(
        mode="write_keys",
        head_dim=head_dim,
        rope_dim=rope_dim,
        page_size=page_size,
        hadamard=hadamard,
        apply_mrope=apply_mrope,
        position_axes=resolved_axes,
        axes_mask=resolved_mask,
        power_of_two_scale=power_of_two_scale,
        norm_dtype=_normalize_norm_dtype(norm_dtype),
    )
    return _plan(query, _normalize_device(device))


def plan_prepare_queries(
    device: torch.device | str,
    *,
    head_dim: int = INDEX_HEAD_DIM,
    rope_dim: int = INDEX_ROPE_DIM,
    hadamard: bool = True,
    apply_mrope: bool = True,
    position_axes: int = 3,
    mrope_section: tuple[int, int, int] | None = None,
    axes_mask: int | None = None,
    power_of_two_scale: bool = True,
) -> Plan:
    """Declare a prepared plan for unpooled FP8 index-query rotation, quantization, and weight scaling."""
    resolved_axes, resolved_mask = _resolve_mrope_fields(
        rope_dim=rope_dim,
        apply_mrope=apply_mrope,
        position_axes=position_axes,
        mrope_section=mrope_section,
        axes_mask=axes_mask,
    )
    query = UnpooledQuery(
        mode="prepare_queries",
        head_dim=head_dim,
        rope_dim=rope_dim,
        page_size=INDEX_PAGE_SIZE,
        hadamard=hadamard,
        apply_mrope=apply_mrope,
        position_axes=resolved_axes,
        axes_mask=resolved_mask,
        power_of_two_scale=power_of_two_scale,
        norm_dtype="float32",
    )
    return _plan(query, _normalize_device(device))


@torch.library.custom_op(
    "b12x::glm_unpooled_write_keys", mutates_args=("index_k_cache",)
)
def _write_keys_op(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    position_ids: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    eps: float,
    slot_capacity: int | None,
    handle: int,
) -> None:
    require_prepared(
        plan_from_handle(handle), _CONTRACT.component_id, k.device
    ).write_keys(
        k,
        norm_weight,
        norm_bias,
        index_k_cache,
        slot_mapping,
        position_ids=position_ids,
        inv_freq=inv_freq,
        eps=eps,
        slot_capacity=slot_capacity,
    )


@_write_keys_op.register_fake
def _fake_write_keys_op(
    k,
    norm_weight,
    norm_bias,
    index_k_cache,
    slot_mapping,
    position_ids,
    inv_freq,
    eps,
    slot_capacity,
    handle,
):
    pass


@torch.library.custom_op(
    "b12x::glm_unpooled_prepare_queries",
    mutates_args=("q_fp8", "q_scales", "weights_out"),
)
def _prepare_queries_op(
    q: torch.Tensor,
    weights: torch.Tensor,
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    weights_out: torch.Tensor,
    position_ids: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    weight_scale: float | None,
    handle: int,
) -> None:
    require_prepared(
        plan_from_handle(handle), _CONTRACT.component_id, q.device
    ).prepare_queries(
        q,
        weights,
        q_fp8,
        q_scales,
        weights_out,
        position_ids=position_ids,
        inv_freq=inv_freq,
        weight_scale=weight_scale,
    )


@_prepare_queries_op.register_fake
def _fake_prepare_queries_op(
    q,
    weights,
    q_fp8,
    q_scales,
    weights_out,
    position_ids,
    inv_freq,
    weight_scale,
    handle,
):
    pass


@torch.library.custom_op(
    "b12x::glm_unpooled_prepare_queries_inplace",
    mutates_args=("q_fp8", "q_scales", "weights"),
)
def _prepare_queries_inplace_op(
    q: torch.Tensor,
    weights: torch.Tensor,
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    position_ids: torch.Tensor | None,
    inv_freq: torch.Tensor | None,
    weight_scale: float | None,
    handle: int,
) -> None:
    require_prepared(
        plan_from_handle(handle), _CONTRACT.component_id, q.device
    ).prepare_queries(
        q,
        weights,
        q_fp8,
        q_scales,
        weights,
        position_ids=position_ids,
        inv_freq=inv_freq,
        weight_scale=weight_scale,
    )


@_prepare_queries_inplace_op.register_fake
def _fake_prepare_queries_inplace_op(
    q,
    weights,
    q_fp8,
    q_scales,
    position_ids,
    inv_freq,
    weight_scale,
    handle,
):
    pass


def write_unpooled_keys(
    k: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    index_k_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    eps: float = 1e-6,
    slot_capacity: int | None = None,
    plan: Plan,
) -> None:
    """LayerNorm, rotate, quantize, and store unpooled index keys into paged FP8 cache.

    Inactive rows with ``slot_mapping[token] < 0`` or ``>= slot_capacity`` perform
    zero writes to ``index_k_cache``.
    """
    _write_keys_op(
        k,
        norm_weight,
        norm_bias,
        index_k_cache,
        slot_mapping,
        position_ids,
        inv_freq,
        float(eps),
        slot_capacity,
        plan.handle,
    )


def prepare_unpooled_queries(
    q: torch.Tensor,
    weights: torch.Tensor,
    q_fp8: torch.Tensor,
    q_scales: torch.Tensor,
    weights_out: torch.Tensor | None = None,
    *,
    position_ids: torch.Tensor | None = None,
    inv_freq: torch.Tensor | None = None,
    weight_scale: float | None = None,
    plan: Plan,
) -> None:
    """Rotate and quantize index queries to FP8 and scale head weights for ``dsa_indexer``.

    Each output weight receives ``weights * q_scales * weight_scale``, where
    ``weight_scale`` defaults to ``(num_heads * head_dim) ** -0.5`` (exact
    ``1 / 64`` for 32 heads of width 128). Pass ``weights_out=None`` (or
    ``weights_out=weights``) to update ``weights`` in place (safe inside CUDA
    graphs when ``weights`` is freshly produced upstream in the same graph), or
    pass a distinct ``weights_out`` buffer when ``weights`` is a static graph
    input reused across replays.
    """
    if weights_out is None or weights_out is weights:
        _prepare_queries_inplace_op(
            q,
            weights,
            q_fp8,
            q_scales,
            position_ids,
            inv_freq,
            weight_scale,
            plan.handle,
        )
    else:
        _prepare_queries_op(
            q,
            weights,
            q_fp8,
            q_scales,
            weights_out,
            position_ids,
            inv_freq,
            weight_scale,
            plan.handle,
        )


__all__ = [
    "FP8_E4M3_MAX",
    "GLM54_MROPE_AXES_MASK",
    "GLM54_MROPE_SECTION",
    "INDEX_HEAD_DIM",
    "INDEX_PAGE_SIZE",
    "INDEX_ROPE_DIM",
    "UnpooledQuery",
    "compile_unpooled",
    "compute_mrope_axes",
    "pack_mrope_axes_mask",
    "plan_prepare_queries",
    "plan_write_keys",
    "prepare_unpooled_queries",
    "write_unpooled_keys",
]
