"""Shared preparation helpers for SM120 4D-TMA relative attention ops."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.core import make_swizzle
from cutlass.cute.runtime import from_dlpack

from b12x._lib.device_constants import allocate_constant
from b12x._lib.scratch import ScratchBufferSpec

LAUNCH_ONLY_FIELDS = frozenset(("max_batch", "max_total_q", "sm_count", "max_splits"))

_CUTLASS_TO_TORCH_DTYPES = {
    cutlass.BFloat16: (torch.bfloat16,),
    cutlass.Float32: (torch.float32,),
    cutlass.Int32: (torch.int32,),
    cutlass.Int64: (torch.int64,),
    cutlass.Uint8: (torch.float8_e4m3fn, torch.uint8),
}


def fake_operand(dtype, rank: int, align: int):
    """Compile-time dynamic-shape operand placeholder with unit inner stride."""
    from cutlass.cute.runtime import make_fake_tensor

    shape = tuple(cute.sym_int(32) for _ in range(rank))
    strides = tuple(1 if idx == rank - 1 else cute.sym_int(64) for idx in range(rank))
    return make_fake_tensor(dtype, shape, strides, assumed_align=align)


def kernel_operand(tensor: torch.Tensor, dtype, align: int):
    """Convert a runtime tensor into a dynamic-layout CuTe operand."""
    storage = (
        tensor.view(torch.uint8) if tensor.dtype == torch.float8_e4m3fn else tensor
    )
    converted = from_dlpack(storage, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def validate_operand(
    name: str,
    tensor: torch.Tensor,
    *,
    device: torch.device,
    rank: int,
    dtype,
    align: int,
    aligned_strides: bool = False,
) -> None:
    """Validate device, dtype, rank, unit inner stride, and byte alignment."""
    if tensor.device != device:
        raise ValueError(f"{name} must be on {device}, got {tensor.device}")
    expected_dtypes = _CUTLASS_TO_TORCH_DTYPES.get(dtype)
    if expected_dtypes is not None and tensor.dtype not in expected_dtypes:
        expected_str = "/".join(str(dt) for dt in expected_dtypes)
        raise ValueError(f"{name} must have dtype {expected_str}, got {tensor.dtype}")
    if tensor.ndim != rank or tensor.stride(-1) != 1:
        raise ValueError(f"{name} must have rank {rank} and a unit inner stride")
    if tensor.data_ptr() % align:
        raise ValueError(f"{name} must be {align}-byte aligned")
    if aligned_strides and any(
        stride * tensor.element_size() % align for stride in tensor.stride()[:-1]
    ):
        raise ValueError(f"{name} outer strides must be {align}-byte aligned")


def validate_and_normalize_sink(
    sink: torch.Tensor, *, total_q: int, num_q_heads: int
) -> torch.Tensor:
    """Validate 1-D ``[Hq]`` or 2-D ``[1|T, Hq]`` sink tensor and normalize to 2-D."""
    if sink.ndim == 1:
        if tuple(sink.shape) != (num_q_heads,):
            raise ValueError(
                f"1-D sink must have shape ({num_q_heads},), got {tuple(sink.shape)}"
            )
        return sink.view(1, num_q_heads)
    if sink.ndim == 2:
        if sink.shape[0] not in (1, total_q) or sink.shape[1] != num_q_heads:
            raise ValueError(
                f"2-D sink must have shape (1 or {total_q}, {num_q_heads}), got {tuple(sink.shape)}"
            )
        return sink
    raise ValueError(f"sink must be 1-D or 2-D, got rank {sink.ndim}")


def compile_key(contract, query, config) -> tuple:
    """Deterministic compile cache key excluding launch-only geometry fields."""
    fields = {**dict(contract.encode_query(query)), **config.to_dict()}
    excluded = LAUNCH_ONLY_FIELDS | {"autotune_effort"}
    return tuple(sorted((k, v) for k, v in fields.items() if k not in excluded))


def fixed_kv_tma_plane_layout(stage_tile_rows: int, kv_tma_plane_head_dim: int):
    """Pinned 128-byte swizzled plane layout matching consumer addressing."""
    return cute.make_composed_layout(
        make_swizzle(3, 4, 3),
        0,
        cute.make_layout(
            (stage_tile_rows, kv_tma_plane_head_dim),
            stride=(kv_tma_plane_head_dim, 1),
        ),
    )


def fixed_kv_tma_plane_stage_layout(
    stage_tile_rows: int, kv_tma_plane_head_dim: int, num_stages: int
):
    return cute.tile_to_shape(
        fixed_kv_tma_plane_layout(stage_tile_rows, kv_tma_plane_head_dim),
        (stage_tile_rows, kv_tma_plane_head_dim, num_stages),
        (0, 1, 2),
    )


def relative_scratch_specs(
    prefix: str,
    *,
    split_kv: bool,
    max_total_q: int,
    num_q_heads: int,
    max_splits: int,
    head_dim: int,
    device: torch.device,
    o_alignment: int = 1,
    lse_alignment: int = 1,
) -> tuple[ScratchBufferSpec, ...]:
    """FP32 split-KV partial buffer specifications sized for planned row capacity."""
    if not split_kv:
        return ()
    return (
        ScratchBufferSpec(
            name=f"{prefix}.o_part",
            shape=(max_total_q, num_q_heads, max_splits, head_dim),
            dtype=torch.float32,
            device=device,
            alignment=o_alignment,
        ),
        ScratchBufferSpec(
            name=f"{prefix}.lse_part",
            shape=(max_total_q, num_q_heads, max_splits),
            dtype=torch.float32,
            device=device,
            alignment=lse_alignment,
        ),
    )


def make_dummy_part(
    num_q_heads: int, head_dim: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Minimal FP32 partial-buffer stand-ins used when split_kv is disabled."""
    return (
        allocate_constant(
            (1, num_q_heads, 1, head_dim), dtype=torch.float32, device=device
        ).zero_(),
        allocate_constant(
            (1, num_q_heads, 1), dtype=torch.float32, device=device
        ).zero_(),
    )


__all__ = [
    "LAUNCH_ONLY_FIELDS",
    "compile_key",
    "fake_operand",
    "fixed_kv_tma_plane_layout",
    "fixed_kv_tma_plane_stage_layout",
    "kernel_operand",
    "make_dummy_part",
    "relative_scratch_specs",
    "validate_and_normalize_sink",
    "validate_operand",
]
