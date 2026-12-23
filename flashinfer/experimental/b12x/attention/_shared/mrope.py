# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared interleaved 3D MRoPE Triton kernel for multimodal attention and indexers.

Implements the rotary position embedding contract used by GLM-5.4
(``GlmLoopRotaryEmbedding`` paired with ``apply_rotary_pos_emb_interleave``):

- Round-robin 3-axis frequency assignment over ``mrope_section`` (for example,
  ``(8, 12, 12)`` for ``rope_dim = 64``), packed at 2 bits per frequency pair
  into a compile-time bitmask so axis lookup requires zero memory traffic.
- FP32 angle computation ``float(pos) * inv_freq[p]`` with full-range
  ``libdevice.cos`` / ``libdevice.sin`` reduction for positions up to and beyond
  one million, followed by dtype-matched rounding.
- Adjacent-pair input ``(x[2 * p], x[2 * p + 1])`` when ``mrope_interleaved`` is
  true (or half-split input ``(x[p], x[half + p])`` when false), written in
  real/imaginary halves ``(out[p], out[half + p])``. All elements of a head are
  loaded into registers before storing, so in-place rotation on strided slices
  (such as ``q[..., 192:]`` or ``q[..., :64]``) requires no copies or
  allocations.
- Inactive rows marked by negative positions (``pos < 0`` on any active axis)
  return without reading or writing output storage.

Kernel compilation specializes only on ``(ROPE_DIM, MROPE_INTERLEAVED,
POSITION_AXES, AXES_MASK)`` plus pointer dtypes. Token counts, head counts,
strides, and ``inv_freq`` remain runtime values so a single model configuration
compiles one 3D multimodal cubin and one 1D text cubin.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from b12x._lib.compile_plan import launch_triton as _launch_triton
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

DEFAULT_ROPE_DIM: int = 64
DEFAULT_ROPE_THETA: float = 8_000_000.0
DEFAULT_MROPE_SECTION: tuple[int, int, int] = (8, 12, 12)
MAX_ROPE_DIM: int = 128

_SUPPORTED_DATA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SUPPORTED_POS_DTYPES = (torch.int64, torch.int32)
_DTYPE_TO_NAME = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.int64: "int64",
    torch.int32: "int32",
}
_NAME_TO_DTYPE = {name: dtype for dtype, name in _DTYPE_TO_NAME.items()}


def _validate_rope_dim(rope_dim: int) -> int:
    if (
        type(rope_dim) is not int
        or rope_dim < 2
        or rope_dim > MAX_ROPE_DIM
        or (rope_dim & (rope_dim - 1)) != 0
    ):
        raise ValueError(
            f"rope_dim must be a power of two in [2, {MAX_ROPE_DIM}], got {rope_dim!r}"
        )
    return rope_dim


def _validate_mrope_section(
    mrope_section: tuple[int, int, int] | list[int],
    *,
    rope_dim: int | None = None,
) -> tuple[int, int, int]:
    if not isinstance(mrope_section, (tuple, list)) or len(mrope_section) != 3:
        raise ValueError(
            f"mrope_section must be a 3-element sequence of ints, got {mrope_section!r}"
        )
    normalized = tuple(mrope_section)
    if any(type(v) is not int or v < 0 for v in normalized):
        raise ValueError(
            f"mrope_section entries must be nonnegative integers, got {mrope_section!r}"
        )
    total_pairs = sum(normalized)
    if total_pairs <= 0:
        raise ValueError(
            f"mrope_section must sum to a positive pair count, got {mrope_section!r}"
        )
    if rope_dim is not None and total_pairs * 2 != rope_dim:
        raise ValueError(
            f"sum(mrope_section) * 2 must equal rope_dim ({rope_dim}), "
            f"got {normalized!r} (sum={total_pairs})"
        )
    return normalized


def compute_mrope_axes(
    mrope_section: tuple[int, int, int] | list[int] = DEFAULT_MROPE_SECTION,
) -> tuple[int, ...]:
    """Return the per-pair MRoPE axis index ``(0=T, 1=H, 2=W)`` for ``mrope_section``.

    Each frequency pair ``p`` starts at ``p % 3`` and advances modulo 3 until an
    axis with remaining quota is found, matching ``GlmLoopRotaryEmbedding.compute_mrope_axes``.
    """
    sections = _validate_mrope_section(mrope_section)
    remaining = list(sections)
    axes: list[int] = []
    for pair in range(sum(remaining)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return tuple(axes)


def pack_mrope_axes_mask(
    mrope_section: tuple[int, int, int] | list[int] = DEFAULT_MROPE_SECTION,
) -> int:
    """Pack per-pair MRoPE axis indices at 2 bits per pair into an integer bitmask.

    Pair ``p`` occupies bits ``[2 * p, 2 * p + 1]``, so axis decoding inside a
    kernel is ``(mask >> (2 * p)) & 3``. Supports up to 64 pairs
    (``rope_dim <= 128``); for ``rope_dim <= 64`` the result fits in 64 bits.
    """
    axes = compute_mrope_axes(mrope_section)
    if len(axes) > MAX_ROPE_DIM // 2:
        raise ValueError(
            f"pack_mrope_axes_mask supports at most {MAX_ROPE_DIM // 2} pairs "
            f"(rope_dim <= {MAX_ROPE_DIM}), got {len(axes)} pairs"
        )
    mask = 0
    for pair, axis in enumerate(axes):
        mask |= (axis & 3) << (2 * pair)
    return mask


def compute_inv_freq(
    rope_dim: int = DEFAULT_ROPE_DIM,
    rope_theta: float = DEFAULT_ROPE_THETA,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute default FP32 RoPE inverse frequencies ``theta ** (-2i / rope_dim)``."""
    if type(rope_dim) is not int or rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be a positive even integer, got {rope_dim!r}")
    theta = float(rope_theta)
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"rope_theta must be finite and positive, got {rope_theta!r}")
    exponents = torch.arange(
        0, rope_dim, 2, dtype=torch.float32, device=device
    ) / float(rope_dim)
    return 1.0 / (theta**exponents)


@triton.jit
def _round_fp32_to_bf16(value):
    """Round FP32 to BF16 (round-to-nearest-even) and widen without fusion."""
    bits = value.to(tl.uint32, bitcast=True)
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    rounded_bits = (bits + rounding_bias) & 0xFFFF0000
    return rounded_bits.to(tl.float32, bitcast=True)


@triton.jit
def _rotate_head_range(
    in_row_ptr,
    out_row_ptr,
    in_head_stride,
    out_head_stride,
    h_start,
    h_limit,
    heads_per_cta,
    p,
    c,
    s,
    HALF: tl.constexpr,
    MROPE_INTERLEAVED: tl.constexpr,
):
    for h_off in range(heads_per_cta):
        h = h_start + h_off
        if h < h_limit:
            h64 = h.to(tl.int64)
            src = in_row_ptr + h64 * in_head_stride
            dst = out_row_ptr + h64 * out_head_stride
            if MROPE_INTERLEAVED:
                x0 = tl.load(src + 2 * p).to(tl.float32)
                x1 = tl.load(src + 2 * p + 1).to(tl.float32)
            else:
                x0 = tl.load(src + p).to(tl.float32)
                x1 = tl.load(src + HALF + p).to(tl.float32)
            if in_row_ptr.dtype.element_ty == tl.bfloat16:
                y0 = _round_fp32_to_bf16(
                    _round_fp32_to_bf16(x0 * c) - _round_fp32_to_bf16(x1 * s)
                ).to(tl.bfloat16)
                y1 = _round_fp32_to_bf16(
                    _round_fp32_to_bf16(x1 * c) + _round_fp32_to_bf16(x0 * s)
                ).to(tl.bfloat16)
            elif in_row_ptr.dtype.element_ty == tl.float16:
                y0 = (
                    (x0 * c).to(tl.float16).to(tl.float32)
                    - (x1 * s).to(tl.float16).to(tl.float32)
                ).to(tl.float16)
                y1 = (
                    (x1 * c).to(tl.float16).to(tl.float32)
                    + (x0 * s).to(tl.float16).to(tl.float32)
                ).to(tl.float16)
            else:
                y0 = x0 * c - x1 * s
                y1 = x1 * c + x0 * s
            # Store real/imaginary halves after loading both inputs into registers
            # so in-place rotation over strided slices is race-free.
            tl.store(dst + p, y0)
            tl.store(dst + HALF + p, y1)


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_q_heads",
        "num_k_heads",
        "q_blocks",
        "heads_per_cta",
        "q_in_row_stride",
        "q_in_head_stride",
        "q_out_row_stride",
        "q_out_head_stride",
        "k_in_row_stride",
        "k_in_head_stride",
        "k_out_row_stride",
        "k_out_head_stride",
        "pos_axis_stride",
        "pos_tok_stride",
    ],
    do_not_specialize_on_alignment=[
        "q_in_ptr",
        "q_out_ptr",
        "k_in_ptr",
        "k_out_ptr",
        "pos_ptr",
        "inv_freq_ptr",
    ],
)
def _mrope_qk_kernel(
    q_in_ptr,
    q_out_ptr,
    k_in_ptr,
    k_out_ptr,
    pos_ptr,
    inv_freq_ptr,
    num_tokens,
    num_q_heads,
    num_k_heads,
    q_blocks,
    heads_per_cta,
    q_in_row_stride,
    q_in_head_stride,
    q_out_row_stride,
    q_out_head_stride,
    k_in_row_stride,
    k_in_head_stride,
    k_out_row_stride,
    k_out_head_stride,
    pos_axis_stride,
    pos_tok_stride,
    ROPE_DIM: tl.constexpr,
    MROPE_INTERLEAVED: tl.constexpr,
    POSITION_AXES: tl.constexpr,
    AXES_MASK: tl.constexpr,
):
    HALF: tl.constexpr = ROPE_DIM // 2
    tok = tl.program_id(0)
    block_y = tl.program_id(1)
    if tok >= num_tokens:
        return
    tok64 = tok.to(tl.int64)
    p = tl.arange(0, HALF)

    if POSITION_AXES == 1:
        pos0 = tl.load(pos_ptr + tok64 * pos_tok_stride).to(tl.int64)
        if pos0 < 0:
            return
        pos = tl.full((HALF,), 0.0, tl.float32) + pos0.to(tl.float32)
    else:
        pos_t = tl.load(pos_ptr + tok64 * pos_tok_stride).to(tl.int64)
        pos_h = tl.load(pos_ptr + pos_axis_stride + tok64 * pos_tok_stride).to(tl.int64)
        pos_w = tl.load(pos_ptr + 2 * pos_axis_stride + tok64 * pos_tok_stride).to(
            tl.int64
        )
        if (pos_t < 0) | (pos_h < 0) | (pos_w < 0):
            return
        if HALF <= 32:
            mask_u64 = tl.full((), AXES_MASK, tl.uint64)
            axis = ((mask_u64 >> (2 * p).to(tl.uint64)) & tl.full((), 3, tl.uint64)).to(
                tl.int32
            )
        else:
            MASK_LO: tl.constexpr = AXES_MASK & 0xFFFFFFFFFFFFFFFF
            MASK_HI: tl.constexpr = (AXES_MASK >> 64) & 0xFFFFFFFFFFFFFFFF
            lo_u64 = tl.full((), MASK_LO, tl.uint64)
            hi_u64 = tl.full((), MASK_HI, tl.uint64)
            shift = (2 * (p & 31)).to(tl.uint64)
            word = tl.where(p < 32, lo_u64, hi_u64)
            axis = ((word >> shift) & tl.full((), 3, tl.uint64)).to(tl.int32)
        pos = tl.where(
            axis == 0,
            pos_t.to(tl.float32),
            tl.where(axis == 1, pos_h.to(tl.float32), pos_w.to(tl.float32)),
        )

    inv_f = tl.load(inv_freq_ptr + p).to(tl.float32)
    angle = pos * inv_f
    cos_f32 = libdevice.cos(angle)
    sin_f32 = libdevice.sin(angle)
    if q_in_ptr.dtype.element_ty == tl.bfloat16:
        c = _round_fp32_to_bf16(cos_f32)
        s = _round_fp32_to_bf16(sin_f32)
    elif q_in_ptr.dtype.element_ty == tl.float16:
        c = cos_f32.to(tl.float16).to(tl.float32)
        s = sin_f32.to(tl.float16).to(tl.float32)
    else:
        c = cos_f32
        s = sin_f32

    if block_y < q_blocks:
        _rotate_head_range(
            q_in_ptr + tok64 * q_in_row_stride,
            q_out_ptr + tok64 * q_out_row_stride,
            q_in_head_stride,
            q_out_head_stride,
            block_y * heads_per_cta,
            num_q_heads,
            heads_per_cta,
            p,
            c,
            s,
            HALF=HALF,
            MROPE_INTERLEAVED=MROPE_INTERLEAVED,
        )
    else:
        _rotate_head_range(
            k_in_ptr + tok64 * k_in_row_stride,
            k_out_ptr + tok64 * k_out_row_stride,
            k_in_head_stride,
            k_out_head_stride,
            (block_y - q_blocks) * heads_per_cta,
            num_k_heads,
            heads_per_cta,
            p,
            c,
            s,
            HALF=HALF,
            MROPE_INTERLEAVED=MROPE_INTERLEAVED,
        )


def _select_heads_per_cta(num_tokens: int, num_q_heads: int, num_k_heads: int) -> int:
    max_heads = max(num_q_heads, num_k_heads, 1)
    if num_tokens >= 512:
        return min(16, max_heads)
    if num_tokens >= 32:
        return min(8, max_heads)
    return min(4, max_heads) if max_heads >= 16 else 1


def _normalize_3d_layout(
    tensor: torch.Tensor,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(base_bytes, tokens, row_stride_bytes, heads, head_stride_bytes, width_bytes)``."""
    elem_bytes = tensor.element_size()
    tokens = int(tensor.shape[0])
    if tensor.ndim == 3:
        heads = int(tensor.shape[1])
        head_stride = int(tensor.stride(1))
    else:
        heads = 1
        head_stride = 0
    row_stride = int(tensor.stride(0))
    width = int(tensor.shape[-1])
    return (
        int(tensor.data_ptr()),
        tokens,
        row_stride * elem_bytes if tokens > 1 else 0,
        heads,
        head_stride * elem_bytes if heads > 1 else 0,
        width * elem_bytes,
    )


def _bounding_byte_span(tensor: torch.Tensor) -> tuple[int, int]:
    start = int(tensor.data_ptr())
    if tensor.numel() == 0:
        return start, start
    span_elems = 1 + sum(
        (int(size) - 1) * int(stride)
        for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
    )
    return start, start + span_elems * tensor.element_size()


def _check_output_no_self_overlap(tensor: torch.Tensor, name: str) -> None:
    """Reject output views whose distinct (token, head) elements overlap in storage."""
    if int(tensor.shape[0]) == 0:
        return
    _base, tokens, rs_b, heads, hs_b, w_b = _normalize_3d_layout(tensor)
    if rs_b < 0 or hs_b < 0:
        raise ValueError(f"{name} must have non-negative strides")
    if tokens > 1 and rs_b < w_b:
        raise ValueError(
            f"{name} must not self-overlap across tokens "
            f"(row stride {rs_b} bytes < width {w_b} bytes)"
        )
    if heads > 1 and hs_b < w_b:
        raise ValueError(
            f"{name} must not self-overlap across heads "
            f"(head stride {hs_b} bytes < width {w_b} bytes)"
        )
    if tokens > 1 and heads > 1:
        small_s, small_n, big_s = (
            (rs_b, tokens, hs_b) if rs_b <= hs_b else (hs_b, heads, rs_b)
        )
        if big_s < (small_n - 1) * small_s + w_b:
            raise ValueError(f"{name} must not self-overlap across tokens and heads")


def _same_tensor_layout(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    if a.dtype != b.dtype:
        return False
    return _normalize_3d_layout(a) == _normalize_3d_layout(b)


def _axis_intervals_disjoint(
    rel_bytes: int,
    count_a: int,
    stride_a: int,
    count_b: int,
    stride_b: int,
    width_bytes: int,
) -> bool:
    """Return True if ``{i * stride_a + [0, width)}`` and ``{rel + j * stride_b + [0, width)}`` are disjoint."""
    a_hi = (count_a - 1) * stride_a + width_bytes
    b_lo = rel_bytes
    b_hi = rel_bytes + (count_b - 1) * stride_b + width_bytes
    if a_hi <= b_lo or b_hi <= 0:
        return True
    if count_a == 1 and count_b == 1:
        return False
    if count_a == 1 and stride_b >= width_bytes:
        stride = stride_b
        k_lo, k_hi = 0, count_b - 1
    elif count_b == 1 and stride_a >= width_bytes:
        stride = stride_a
        k_lo, k_hi = -(count_a - 1), 0
    elif stride_a == stride_b and stride_a >= width_bytes:
        stride = stride_a
        k_lo, k_hi = -(count_a - 1), count_b - 1
    else:
        return False
    k0 = (-rel_bytes) // stride
    for k in (k0, k0 + 1):
        if k_lo <= k <= k_hi:
            diff = rel_bytes + k * stride
            if -width_bytes < diff < width_bytes:
                return False
    return True


def _rotary_tensors_disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when all addressed byte intervals of ``a`` and ``b`` are disjoint."""
    if a.numel() == 0 or b.numel() == 0:
        return True
    base_a, n_a, rs_a, h_a, hs_a, w_a = _normalize_3d_layout(a)
    base_b, n_b, rs_b, h_b, hs_b, w_b = _normalize_3d_layout(b)
    if w_a != w_b or rs_a < 0 or hs_a < 0 or rs_b < 0 or hs_b < 0:
        return False
    row_span_a = (h_a - 1) * hs_a + w_a
    row_span_b = (h_b - 1) * hs_b + w_b
    a_hi = base_a + (n_a - 1) * rs_a + row_span_a
    b_hi = base_b + (n_b - 1) * rs_b + row_span_b
    if a_hi <= base_b or b_hi <= base_a:
        return True
    offset = base_b - base_a
    if n_a == 1 and n_b == 1:
        return _axis_intervals_disjoint(offset, h_a, hs_a, h_b, hs_b, w_a)
    if n_a == n_b and rs_a == rs_b and rs_a >= max(row_span_a, row_span_b):
        k0 = (-offset) // rs_a
        for k in (k0, k0 + 1):
            if -(n_a - 1) <= k <= n_b - 1:
                if not _axis_intervals_disjoint(
                    offset + k * rs_a, h_a, hs_a, h_b, hs_b, w_a
                ):
                    return False
        return True
    col_span_a = (n_a - 1) * rs_a + w_a
    col_span_b = (n_b - 1) * rs_b + w_b
    if h_a > 1 and h_b > 1 and hs_a == hs_b and hs_a >= max(col_span_a, col_span_b):
        k0 = (-offset) // hs_a
        for k in (k0, k0 + 1):
            if -(h_a - 1) <= k <= h_b - 1:
                if not _axis_intervals_disjoint(
                    offset + k * hs_a, n_a, rs_a, n_b, rs_b, w_a
                ):
                    return False
        return True
    return False


def _validate_mrope_aliasing(
    q_rot: torch.Tensor,
    q_out: torch.Tensor,
    k_rot: torch.Tensor | None,
    k_out: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
) -> None:
    """Reject partial overlap, cross Q/K overlap, or self-overlapping outputs."""
    if int(q_rot.shape[0]) == 0:
        return
    _check_output_no_self_overlap(q_out, "q_out")
    if not _same_tensor_layout(q_rot, q_out) and not _rotary_tensors_disjoint(
        q_rot, q_out
    ):
        raise ValueError("q_rot and q_out must not partially overlap")

    q_out_span = _bounding_byte_span(q_out)
    for aux_name, aux in (("position_ids", position_ids), ("inv_freq", inv_freq)):
        aux_span = _bounding_byte_span(aux)
        if q_out_span[0] < aux_span[1] and aux_span[0] < q_out_span[1]:
            raise ValueError(f"q_out and {aux_name} must not overlap")

    if k_rot is not None:
        assert k_out is not None
        _check_output_no_self_overlap(k_out, "k_out")
        if not _same_tensor_layout(k_rot, k_out) and not _rotary_tensors_disjoint(
            k_rot, k_out
        ):
            raise ValueError("k_rot and k_out must not partially overlap")
        if not _rotary_tensors_disjoint(q_out, k_rot):
            raise ValueError("q_out and k_rot must not overlap")
        if not _rotary_tensors_disjoint(k_out, q_rot):
            raise ValueError("k_out and q_rot must not overlap")
        if not _rotary_tensors_disjoint(q_out, k_out):
            raise ValueError("q_out and k_out must not overlap")
        k_out_span = _bounding_byte_span(k_out)
        for aux_name, aux in (("position_ids", position_ids), ("inv_freq", inv_freq)):
            aux_span = _bounding_byte_span(aux)
            if k_out_span[0] < aux_span[1] and aux_span[0] < k_out_span[1]:
                raise ValueError(f"k_out and {aux_name} must not overlap")


def _validate_and_unpack_operands(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor | None,
    mrope_section: tuple[int, int, int],
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    torch.Tensor,
    torch.Tensor,
]:
    if q_rot.device.type != "cuda":
        raise ValueError(f"q_rot must reside on a CUDA device, got {q_rot.device}")
    device = q_rot.device
    if q_rot.dtype not in _SUPPORTED_DATA_DTYPES:
        raise ValueError(
            f"q_rot dtype must be one of {_SUPPORTED_DATA_DTYPES}, got {q_rot.dtype}"
        )
    if q_rot.ndim not in (2, 3):
        raise ValueError(
            f"q_rot must have shape [tokens, q_heads, rope_dim] or [tokens, rope_dim], "
            f"got {tuple(q_rot.shape)}"
        )
    if q_rot.stride(-1) != 1:
        raise ValueError(
            f"q_rot must have unit inner stride, got strides {tuple(q_rot.stride())}"
        )
    num_tokens = int(q_rot.shape[0])
    num_q_heads = int(q_rot.shape[1]) if q_rot.ndim == 3 else 1
    rope_dim = _validate_rope_dim(int(q_rot.shape[-1]))
    if num_q_heads <= 0:
        raise ValueError(f"q_rot must have positive head count, got {num_q_heads}")

    if (
        q_out.device != device
        or q_out.dtype != q_rot.dtype
        or tuple(q_out.shape) != tuple(q_rot.shape)
        or q_out.stride(-1) != 1
    ):
        raise ValueError(
            f"q_out must match q_rot device ({device}), dtype ({q_rot.dtype}), "
            f"shape ({tuple(q_rot.shape)}), and unit inner stride"
        )

    q_in_row_stride = int(q_rot.stride(0))
    q_in_head_stride = int(q_rot.stride(1)) if q_rot.ndim == 3 else 0
    q_out_row_stride = int(q_out.stride(0))
    q_out_head_stride = int(q_out.stride(1)) if q_out.ndim == 3 else 0

    if k_rot is None:
        if k_out is not None:
            raise ValueError("k_out must be None when k_rot is None")
        num_k_heads = 0
        k_in_tensor = q_rot
        k_out_tensor = q_out
        k_in_row_stride = 0
        k_in_head_stride = 0
        k_out_row_stride = 0
        k_out_head_stride = 0
    else:
        if k_out is None:
            raise ValueError("k_out must be provided when k_rot is provided")
        if k_rot.device != device or k_rot.dtype != q_rot.dtype:
            raise ValueError(
                f"k_rot must match q_rot device ({device}) and dtype ({q_rot.dtype}), "
                f"got {k_rot.device}, {k_rot.dtype}"
            )
        if (
            k_rot.ndim not in (2, 3)
            or int(k_rot.shape[0]) != num_tokens
            or int(k_rot.shape[-1]) != rope_dim
        ):
            raise ValueError(
                f"k_rot must have shape ({num_tokens}, [k_heads,] {rope_dim}), "
                f"got {tuple(k_rot.shape)}"
            )
        if k_rot.stride(-1) != 1:
            raise ValueError(
                f"k_rot must have unit inner stride, got strides {tuple(k_rot.stride())}"
            )
        num_k_heads = int(k_rot.shape[1]) if k_rot.ndim == 3 else 1
        if num_k_heads <= 0:
            raise ValueError(f"k_rot must have positive head count, got {num_k_heads}")
        if (
            k_out.device != device
            or k_out.dtype != k_rot.dtype
            or tuple(k_out.shape) != tuple(k_rot.shape)
            or k_out.stride(-1) != 1
        ):
            raise ValueError(
                f"k_out must match k_rot device ({device}), dtype ({k_rot.dtype}), "
                f"shape ({tuple(k_rot.shape)}), and unit inner stride"
            )
        k_in_tensor = k_rot
        k_out_tensor = k_out
        k_in_row_stride = int(k_rot.stride(0))
        k_in_head_stride = int(k_rot.stride(1)) if k_rot.ndim == 3 else 0
        k_out_row_stride = int(k_out.stride(0))
        k_out_head_stride = int(k_out.stride(1)) if k_out.ndim == 3 else 0

    if position_ids.device != device:
        raise ValueError(
            f"position_ids must reside on {device}, got {position_ids.device}"
        )
    if position_ids.dtype not in _SUPPORTED_POS_DTYPES:
        raise ValueError(
            f"position_ids dtype must be int64 or int32, got {position_ids.dtype}"
        )
    if position_ids.ndim == 1:
        if int(position_ids.shape[0]) != num_tokens:
            raise ValueError(
                f"1D position_ids must have shape ({num_tokens},), "
                f"got {tuple(position_ids.shape)}"
            )
        position_axes = 1
        pos_axis_stride = 0
        pos_tok_stride = int(position_ids.stride(0))
    elif position_ids.ndim == 2:
        if (
            int(position_ids.shape[0]) not in (1, 3)
            or int(position_ids.shape[1]) != num_tokens
        ):
            raise ValueError(
                f"2D position_ids must have shape (1, {num_tokens}) or (3, {num_tokens}), "
                f"got {tuple(position_ids.shape)}"
            )
        position_axes = int(position_ids.shape[0])
        pos_axis_stride = int(position_ids.stride(0)) if position_axes == 3 else 0
        pos_tok_stride = int(position_ids.stride(1))
    else:
        raise ValueError(
            f"position_ids must have shape [tokens], [1, tokens], or [3, tokens], "
            f"got {tuple(position_ids.shape)}"
        )

    if (
        inv_freq.device != device
        or inv_freq.dtype != torch.float32
        or tuple(inv_freq.shape) != (rope_dim // 2,)
        or inv_freq.stride(0) != 1
    ):
        raise ValueError(
            f"inv_freq must be contiguous float32 of shape ({rope_dim // 2},) on {device}, "
            f"got shape={tuple(inv_freq.shape)}, dtype={inv_freq.dtype}, device={inv_freq.device}"
        )

    if position_axes == 3:
        sections = _validate_mrope_section(mrope_section, rope_dim=rope_dim)
        axes_mask = pack_mrope_axes_mask(sections)
    else:
        axes_mask = 0

    _validate_mrope_aliasing(q_rot, q_out, k_rot, k_out, position_ids, inv_freq)

    return (
        num_tokens,
        num_q_heads,
        num_k_heads,
        rope_dim,
        position_axes,
        axes_mask,
        q_in_row_stride,
        q_in_head_stride,
        q_out_row_stride,
        q_out_head_stride,
        k_in_row_stride,
        k_in_head_stride,
        k_out_row_stride,
        k_out_head_stride,
        pos_axis_stride,
        pos_tok_stride,
        k_in_tensor,
        k_out_tensor,
    )


def _normalize_cuda_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"MRoPE preparation requires a CUDA device, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


@dataclass(frozen=True, kw_only=True)
class MRoPEQuery:
    """Compile-time specialization key for prepared MRoPE kernels."""

    rope_dim: int = DEFAULT_ROPE_DIM
    mrope_interleaved: bool = True
    position_axes: int = 3
    mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION
    dtype: str = "bfloat16"
    position_dtype: str = "int64"

    def __post_init__(self) -> None:
        _validate_rope_dim(self.rope_dim)
        if type(self.mrope_interleaved) is not bool:
            raise TypeError("mrope_interleaved must be a bool")
        if type(self.position_axes) is not int or self.position_axes not in (1, 3):
            raise ValueError(
                f"position_axes must be 1 or 3, got {self.position_axes!r}"
            )
        if self.position_axes == 3:
            normalized = _validate_mrope_section(
                self.mrope_section, rope_dim=self.rope_dim
            )
            object.__setattr__(self, "mrope_section", normalized)
        else:
            object.__setattr__(self, "mrope_section", (0, 0, 0))
        if self.dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"unsupported data dtype {self.dtype!r}")
        if self.position_dtype not in ("int64", "int32"):
            raise ValueError(f"unsupported position_dtype {self.position_dtype!r}")


_CONTRACT = make_fixed_contract(
    component_id="attention._shared.mrope",
    query_type=MRoPEQuery,
    backend="triton",
)


@dataclass(frozen=True)
class _MockPointer:
    dtype: torch.dtype

    def data_ptr(self) -> int:
        return 16


@program_cache(scope="preparation")
def compile_mrope(payload, ordinal: int):
    """Compile one Triton MRoPE cubin for the specialized query tuple."""
    query = MRoPEQuery(**dict(payload))
    data_ptr = _MockPointer(_NAME_TO_DTYPE[query.dtype])
    pos_ptr = _MockPointer(_NAME_TO_DTYPE[query.position_dtype])
    freq_ptr = _MockPointer(torch.float32)
    axes_mask = (
        pack_mrope_axes_mask(query.mrope_section) if query.position_axes == 3 else 0
    )
    with torch.cuda.device(ordinal):
        compiled = _mrope_qk_kernel.warmup(
            data_ptr,
            data_ptr,
            data_ptr,
            data_ptr,
            pos_ptr,
            freq_ptr,
            1,
            1,
            0,
            1,
            1,
            query.rope_dim,
            query.rope_dim,
            query.rope_dim,
            query.rope_dim,
            0,
            0,
            0,
            0,
            1 if query.position_axes == 3 else 0,
            1,
            ROPE_DIM=query.rope_dim,
            MROPE_INTERLEAVED=query.mrope_interleaved,
            POSITION_AXES=query.position_axes,
            AXES_MASK=axes_mask,
            num_warps=1,
            enable_fp_fusion=False,
            grid=(1, 1),
        )
    return (compiled,)


@dataclass(frozen=True)
class PreparedMRoPE:
    """Prepared, zero-allocation MRoPE launcher holding a pre-loaded cubin."""

    query: MRoPEQuery
    device: torch.device
    program: object

    @property
    def __b12x_dependencies__(self):
        return (self.program,)

    def run(
        self,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor | None,
        position_ids: torch.Tensor,
        inv_freq: torch.Tensor,
        *,
        q_out: torch.Tensor | None = None,
        k_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply MRoPE using the pre-loaded cubin without compilation or allocation."""
        dst_q = q_rot if q_out is None else q_out
        if k_rot is None:
            if k_out is not None:
                raise ValueError("k_out must be None when k_rot is None")
            dst_k = None
        else:
            dst_k = k_rot if k_out is None else k_out

        section = (
            self.query.mrope_section
            if self.query.position_axes == 3
            else DEFAULT_MROPE_SECTION
        )
        (
            num_tokens,
            num_q_heads,
            num_k_heads,
            rope_dim,
            position_axes,
            _axes_mask,
            q_in_row_stride,
            q_in_head_stride,
            q_out_row_stride,
            q_out_head_stride,
            k_in_row_stride,
            k_in_head_stride,
            k_out_row_stride,
            k_out_head_stride,
            pos_axis_stride,
            pos_tok_stride,
            k_in_tensor,
            k_out_tensor,
        ) = _validate_and_unpack_operands(
            q_rot, k_rot, position_ids, inv_freq, dst_q, dst_k, section
        )
        if q_rot.device != self.device:
            raise ValueError(
                f"prepared MRoPE expects device {self.device}, got {q_rot.device}"
            )
        if rope_dim != self.query.rope_dim:
            raise ValueError(
                f"prepared MRoPE expects rope_dim={self.query.rope_dim}, got {rope_dim}"
            )
        if position_axes != self.query.position_axes:
            raise ValueError(
                f"prepared MRoPE expects position_axes={self.query.position_axes}, "
                f"got {position_axes}"
            )
        if _DTYPE_TO_NAME[q_rot.dtype] != self.query.dtype:
            raise ValueError(
                f"prepared MRoPE expects dtype={self.query.dtype}, got {q_rot.dtype}"
            )
        if _DTYPE_TO_NAME[position_ids.dtype] != self.query.position_dtype:
            raise ValueError(
                f"prepared MRoPE expects position_dtype={self.query.position_dtype}, "
                f"got {position_ids.dtype}"
            )
        if num_tokens == 0:
            return dst_q, dst_k

        heads_per_cta = _select_heads_per_cta(num_tokens, num_q_heads, num_k_heads)
        q_blocks = triton.cdiv(num_q_heads, heads_per_cta)
        k_blocks = triton.cdiv(num_k_heads, heads_per_cta) if num_k_heads > 0 else 0
        self.program[(num_tokens, q_blocks + k_blocks, 1)](
            q_rot,
            dst_q,
            k_in_tensor,
            k_out_tensor,
            position_ids,
            inv_freq,
            num_tokens,
            num_q_heads,
            num_k_heads,
            q_blocks,
            heads_per_cta,
            q_in_row_stride,
            q_in_head_stride,
            q_out_row_stride,
            q_out_head_stride,
            k_in_row_stride,
            k_in_head_stride,
            k_out_row_stride,
            k_out_head_stride,
            pos_axis_stride,
            pos_tok_stride,
        )
        return dst_q, dst_k


def plan_mrope(
    *,
    device: torch.device | str,
    rope_dim: int = DEFAULT_ROPE_DIM,
    position_axes: int = 3,
    mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
    mrope_interleaved: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    position_dtype: torch.dtype = torch.int64,
) -> Plan:
    """Declare a ``PreparationSession`` plan for one MRoPE specialization."""
    dev = _normalize_cuda_device(device)
    if dtype not in _SUPPORTED_DATA_DTYPES:
        raise ValueError(
            f"dtype must be one of {_SUPPORTED_DATA_DTYPES}, got {dtype!r}"
        )
    if position_dtype not in _SUPPORTED_POS_DTYPES:
        raise ValueError(
            f"position_dtype must be one of {_SUPPORTED_POS_DTYPES}, got {position_dtype!r}"
        )
    query = MRoPEQuery(
        rope_dim=rope_dim,
        mrope_interleaved=bool(mrope_interleaved),
        position_axes=position_axes,
        mrope_section=tuple(mrope_section) if position_axes == 3 else (0, 0, 0),
        dtype=_DTYPE_TO_NAME[dtype],
        position_dtype=_DTYPE_TO_NAME[position_dtype],
    )
    payload = _CONTRACT.encode_query(query)
    return Plan(
        contract=_CONTRACT,
        query=query,
        invocation=FrozenMapping(),
        _compile_jobs=lambda config, detected: (
            CompileJob.create(
                "b12x.attention._shared.mrope:compile_mrope",
                payload,
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, detected: MemoryRequirements(),
        _materialize=lambda selection, detected: PreparedMRoPE(
            query=query,
            device=torch.device("cuda", detected.ordinal),
            program=load_programs(compile_mrope(payload, detected.ordinal))[0],
        ),
        _device=dev,
    )


def _direct_launch_mrope(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor | None,
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool,
) -> None:
    (
        num_tokens,
        num_q_heads,
        num_k_heads,
        rope_dim,
        position_axes,
        axes_mask,
        q_in_row_stride,
        q_in_head_stride,
        q_out_row_stride,
        q_out_head_stride,
        k_in_row_stride,
        k_in_head_stride,
        k_out_row_stride,
        k_out_head_stride,
        pos_axis_stride,
        pos_tok_stride,
        k_in_tensor,
        k_out_tensor,
    ) = _validate_and_unpack_operands(
        q_rot, k_rot, position_ids, inv_freq, q_out, k_out, mrope_section
    )
    if num_tokens == 0:
        return
    heads_per_cta = _select_heads_per_cta(num_tokens, num_q_heads, num_k_heads)
    q_blocks = triton.cdiv(num_q_heads, heads_per_cta)
    k_blocks = triton.cdiv(num_k_heads, heads_per_cta) if num_k_heads > 0 else 0
    _launch_triton(
        _mrope_qk_kernel,
        (num_tokens, q_blocks + k_blocks),
        q_rot,
        q_out,
        k_in_tensor,
        k_out_tensor,
        position_ids,
        inv_freq,
        num_tokens,
        num_q_heads,
        num_k_heads,
        q_blocks,
        heads_per_cta,
        q_in_row_stride,
        q_in_head_stride,
        q_out_row_stride,
        q_out_head_stride,
        k_in_row_stride,
        k_in_head_stride,
        k_out_row_stride,
        k_out_head_stride,
        pos_axis_stride,
        pos_tok_stride,
        ROPE_DIM=rope_dim,
        MROPE_INTERLEAVED=bool(mrope_interleaved),
        POSITION_AXES=position_axes,
        AXES_MASK=axes_mask,
        num_warps=1,
        enable_fp_fusion=False,
    )


@torch.library.custom_op(
    "b12x::apply_interleaved_mrope",
    mutates_args=("q_out", "k_out"),
)
def apply_interleaved_mrope_op(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor | None,
    mrope_section_0: int,
    mrope_section_1: int,
    mrope_section_2: int,
    mrope_interleaved: bool,
    plan_handle: int = 0,
) -> None:
    if plan_handle != 0:
        prepared = require_prepared(
            plan_from_handle(plan_handle), _CONTRACT.component_id, q_rot.device
        )
        if bool(mrope_interleaved) != prepared.query.mrope_interleaved:
            raise ValueError(
                f"prepared MRoPE expects mrope_interleaved={prepared.query.mrope_interleaved}, "
                f"got {mrope_interleaved}"
            )
        if (
            prepared.query.position_axes == 3
            and (
                mrope_section_0,
                mrope_section_1,
                mrope_section_2,
            )
            != prepared.query.mrope_section
        ):
            raise ValueError(
                f"prepared MRoPE expects mrope_section={prepared.query.mrope_section}, "
                f"got {(mrope_section_0, mrope_section_1, mrope_section_2)}"
            )
        prepared.run(
            q_rot,
            k_rot,
            position_ids,
            inv_freq,
            q_out=q_out,
            k_out=k_out,
        )
        return
    _direct_launch_mrope(
        q_rot,
        k_rot,
        position_ids,
        inv_freq,
        q_out,
        k_out,
        (int(mrope_section_0), int(mrope_section_1), int(mrope_section_2)),
        bool(mrope_interleaved),
    )


@apply_interleaved_mrope_op.register_fake
def _apply_interleaved_mrope_fake(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor | None,
    mrope_section_0: int,
    mrope_section_1: int,
    mrope_section_2: int,
    mrope_interleaved: bool,
    plan_handle: int = 0,
) -> None:
    pass


def apply_interleaved_mrope_qk(
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    mrope_section: tuple[int, int, int] = DEFAULT_MROPE_SECTION,
    mrope_interleaved: bool = True,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    plan: Plan | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply 1D or 3D interleaved MRoPE to query and optional key rotary slices.

    When ``q_out`` (or ``k_out``) is omitted, rotation executes in place into
    ``q_rot`` (or ``k_rot``) with zero allocations. Strided non-contiguous row
    and head layouts (such as ``q[..., -64:]`` or ``q[..., :64]``) are supported
    directly as long as the innermost dimension has unit stride. Passing a
    prepared ``plan`` from :func:`plan_mrope` dispatches through the pre-loaded
    cubin via ``torch.ops.b12x.apply_interleaved_mrope``.
    """
    dst_q = q_rot if q_out is None else q_out
    if k_rot is None:
        if k_out is not None:
            raise ValueError("k_out must be None when k_rot is None")
        dst_k = None
    else:
        dst_k = k_rot if k_out is None else k_out

    if position_ids.ndim == 2 and int(position_ids.shape[0]) == 3:
        s0, s1, s2 = _validate_mrope_section(mrope_section)
    else:
        s0, s1, s2 = 0, 0, 0

    handle = 0 if plan is None else int(plan.handle)
    apply_interleaved_mrope_op(
        q_rot,
        k_rot,
        position_ids,
        inv_freq,
        dst_q,
        dst_k,
        s0,
        s1,
        s2,
        bool(mrope_interleaved),
        handle,
    )
    return dst_q, dst_k


def run_mrope(
    plan: Plan,
    q_rot: torch.Tensor,
    k_rot: torch.Tensor | None,
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute a prepared MRoPE ``Plan`` through its custom op boundary."""
    query: MRoPEQuery = plan.query
    return apply_interleaved_mrope_qk(
        q_rot,
        k_rot,
        position_ids,
        inv_freq,
        mrope_section=query.mrope_section
        if query.position_axes == 3
        else DEFAULT_MROPE_SECTION,
        mrope_interleaved=query.mrope_interleaved,
        q_out=q_out,
        k_out=k_out,
        plan=plan,
    )


__all__ = [
    "DEFAULT_MROPE_SECTION",
    "DEFAULT_ROPE_DIM",
    "DEFAULT_ROPE_THETA",
    "MAX_ROPE_DIM",
    "MRoPEQuery",
    "PreparedMRoPE",
    "apply_interleaved_mrope_op",
    "apply_interleaved_mrope_qk",
    "compile_mrope",
    "compute_inv_freq",
    "compute_mrope_axes",
    "pack_mrope_axes_mask",
    "plan_mrope",
    "run_mrope",
]
