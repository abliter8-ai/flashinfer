"""Pure-Python configuration and validation helpers for W4A16 A4 prefill.

Kept free of ``cutlass`` and ``cuda.bindings`` imports so CPU-only tuning and
contract tests can query A4 prefill geometry without GPU compiler dependencies.
"""

from __future__ import annotations

import math
import os

from b12x.moe._shared.kernels.activations import SITU

DEFAULT_MAX_SHARED_MEM = 101_376
BLOCK_M = 128
TILE_K = 64
DEFAULT_STAGES = 4
B_STAGE_BYTES = (TILE_K // 16) * 4 * 512
S_STAGE_BYTES = (TILE_K // 16) * 4 * 64
# The epilogue stages a [128, 256] BF16 tile with padded rows.
EPI_ROW_BYTES = 256 * 2 + 16


def a4_prefill_shared_bytes(
    phase: str,
    *,
    hidden_size: int,
    intermediate_size: int,
    block_m: int,
    terms: int = 1,
    csf_inline_scales: bool = False,
    fused_topk_sum: bool = False,
    stages: int = DEFAULT_STAGES,
) -> int:
    """Return static shared memory in bytes for an A4 prefill phase kernel."""
    if phase not in ("fc1", "fc2"):
        raise ValueError(f"unknown A4 prefill phase {phase!r}")
    fc1 = phase == "fc1"
    h = int(hidden_size)
    inter = int(intermediate_size)
    bm = int(block_m)
    size_k = h if fc1 else inter
    k_tiles = size_k // TILE_K
    plane_stage_bytes = bm * 32 + bm * 4
    route_bytes = bm * 4
    if csf_inline_scales:
        fc1_half_slab = fc1 and (inter % 128 != 0)
        csf_row_groups = 3 if fc1_half_slab else 2
        s_stage_bytes = csf_row_groups * 512
        csf_bounds_bytes = ((csf_row_groups * k_tiles * 8 + 15) // 16) * 16
    else:
        s_stage_bytes = S_STAGE_BYTES
        csf_bounds_bytes = 0
    stage_bytes = int(terms) * plane_stage_bytes + B_STAGE_BYTES + s_stage_bytes
    pipeline_bytes = int(stages) * stage_bytes
    epi_end = max(pipeline_bytes, bm * EPI_ROW_BYTES)
    route_off = epi_end + route_bytes if (fused_topk_sum and not fc1) else epi_end
    return route_off + route_bytes + csf_bounds_bytes


def a4_prefill_csf_inline_fits_smem(
    *,
    tokens: int,
    topk: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    terms: int = 1,
    fused_topk_sum: bool = False,
    max_shared_mem: int = DEFAULT_MAX_SHARED_MEM,
    block_m: int | None = None,
    stages: int = DEFAULT_STAGES,
) -> bool:
    """Return whether both FC1 and FC2 A4 prefill inline-CSF kernels fit in SMEM."""
    resolved_block_m = (
        a4_prefill_block_m(tokens, topk, num_experts)
        if block_m is None
        else int(block_m)
    )
    limit = int(max_shared_mem)
    for phase in ("fc1", "fc2"):
        smem = a4_prefill_shared_bytes(
            phase,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            block_m=resolved_block_m,
            terms=terms,
            csf_inline_scales=True,
            fused_topk_sum=(fused_topk_sum and phase == "fc2"),
            stages=stages,
        )
        if smem > limit:
            return False
    return True


def a4_prefill_block_m(tokens: int, topk: int, num_experts: int) -> int:
    """Choose M-tile height: 64 (targeting 2 CTAs/SM when SMEM fits) when avg rows/expert <= 64, else 128."""
    return 64 if int(tokens) * int(topk) <= 64 * max(int(num_experts), 1) else 128


def a4_prefill_enabled() -> bool:
    """Whether calibrated weights prepare explicit A4-prefill capability."""
    value = os.environ.get("B12X_W4A16_A4_PREFILL", "0")
    if value not in ("0", "1"):
        raise ValueError("B12X_W4A16_A4_PREFILL must be 0 or 1")
    return value == "1"


def a4_prefill_terms() -> int:
    """Activation planes of the A4 prefill path: 1 = NVFP4, 2 = NVFP4 value +
    NVFP4 residual; ``B12X_W4A16_A4_PREFILL_TERMS``.
    """
    value = int(os.environ.get("B12X_W4A16_A4_PREFILL_TERMS", "1") or 1)
    if value not in (1, 2):
        raise ValueError("B12X_W4A16_A4_PREFILL_TERMS must be 1 or 2")
    return value


def a4_prefill_warps() -> int:
    """GEMM CTA size of the A4 prefill path (``B12X_W4A16_A4_PREFILL_WARPS``): 8
    warps with 64-row warp tiles (the default) or 16 warps with 32-row tiles.
    """
    value = int(os.environ.get("B12X_W4A16_A4_PREFILL_WARPS", "8") or 8)
    if value not in (8, 16):
        raise ValueError("B12X_W4A16_A4_PREFILL_WARPS must be 8 or 16")
    return value


def a4_prefill_fused_sum_enabled() -> bool:
    """Whether A4 prefill FC2 fuses weighted BF16x2 scatter-add into ``output``
    (``B12X_W4A16_A4_PREFILL_FUSED_SUM``).
    """
    value = os.environ.get("B12X_W4A16_A4_PREFILL_FUSED_SUM", "0")
    if value not in ("0", "1"):
        raise ValueError("B12X_W4A16_A4_PREFILL_FUSED_SUM must be 0 or 1")
    return value == "1"


def a4_prefill_supported(
    *,
    prepared_layout: str,
    scale_format: str,
    activation: str,
    swiglu_limit: float | None,
    dtype,
    hidden_size: int,
    intermediate_size: int,
) -> bool:
    dtype_name = str(dtype).removeprefix("torch.")
    return (
        prepared_layout == "packed"
        and scale_format == "e4m3_k16"
        and activation in ("silu", SITU)
        and dtype_name == "bfloat16"
        and (
            swiglu_limit is None
            or (
                activation != SITU
                and isinstance(swiglu_limit, (int, float))
                and not isinstance(swiglu_limit, bool)
                and math.isfinite(swiglu_limit)
                and swiglu_limit > 0
            )
        )
        and int(hidden_size) % 256 == 0
        and int(intermediate_size) % 64 == 0
    )


def _tensor_byte_span(tensor) -> tuple[int, int, int] | None:
    if tensor.numel() == 0:
        return None
    storage_ptr = int(tensor.untyped_storage().data_ptr())
    start = int(tensor.data_ptr())
    if tensor.is_contiguous():
        end = start + tensor.numel() * tensor.element_size()
    else:
        max_offset = sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride())
            if size > 0
        )
        end = start + (max_offset + 1) * tensor.element_size()
    return storage_ptr, start, end


def tensors_overlap(a, b) -> bool:
    """Return True if two tensors share overlapping byte ranges in the same storage."""
    span_a = _tensor_byte_span(a)
    span_b = _tensor_byte_span(b)
    if span_a is None or span_b is None:
        return False
    return span_a[0] == span_b[0] and span_a[1] < span_b[2] and span_b[1] < span_a[2]


def validate_prequant_a4_inputs(
    *,
    tokens: int,
    hidden_size: int,
    device,
    terms: int,
    prequant_x_q,
    prequant_x_sf,
    forbidden_buffers: tuple = (),
) -> bool:
    """Validate optional pre-quantized A4 activation buffers fail-closed.

    Returns True when pre-quantized inputs are active, False when both are None.
    """
    use_prequant = prequant_x_q is not None or prequant_x_sf is not None
    if not use_prequant:
        return False
    if prequant_x_q is None or prequant_x_sf is None:
        raise ValueError("prequant_x_q and prequant_x_sf must both be provided")
    if int(terms) != 1:
        raise ValueError("prequantized A4 prefill requires terms == 1")

    import torch

    tokens = int(tokens)
    hidden_size = int(hidden_size)
    exp_q = (tokens, hidden_size // 8)
    exp_sf = (tokens, hidden_size // 64)
    if (
        not prequant_x_q.is_cuda
        or prequant_x_q.shape != exp_q
        or prequant_x_q.dtype != torch.int32
        or not prequant_x_q.is_contiguous()
        or prequant_x_q.device != device
    ):
        raise ValueError(
            f"prequant_x_q must be contiguous CUDA int32 {exp_q} on {device}"
        )
    if (
        not prequant_x_sf.is_cuda
        or prequant_x_sf.shape != exp_sf
        or prequant_x_sf.dtype != torch.int32
        or not prequant_x_sf.is_contiguous()
        or prequant_x_sf.device != device
    ):
        raise ValueError(
            f"prequant_x_sf must be contiguous CUDA int32 {exp_sf} on {device}"
        )
    if tokens > 0:
        if prequant_x_q.data_ptr() % 16 != 0:
            raise ValueError("prequant_x_q must be 16-byte aligned")
        if tensors_overlap(prequant_x_q, prequant_x_sf):
            raise ValueError("prequant_x_q and prequant_x_sf must not overlap")
        for buf in forbidden_buffers:
            if buf is None:
                continue
            if tensors_overlap(prequant_x_q, buf) or tensors_overlap(
                prequant_x_sf, buf
            ):
                raise ValueError(
                    "prequantized A4 inputs must not overlap output or scratch buffers"
                )
    return True


__all__ = [
    "BLOCK_M",
    "B_STAGE_BYTES",
    "DEFAULT_MAX_SHARED_MEM",
    "DEFAULT_STAGES",
    "EPI_ROW_BYTES",
    "S_STAGE_BYTES",
    "TILE_K",
    "a4_prefill_block_m",
    "a4_prefill_csf_inline_fits_smem",
    "a4_prefill_enabled",
    "a4_prefill_fused_sum_enabled",
    "a4_prefill_shared_bytes",
    "a4_prefill_supported",
    "a4_prefill_terms",
    "a4_prefill_warps",
    "tensors_overlap",
    "validate_prequant_a4_inputs",
]
