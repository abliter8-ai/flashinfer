"""Lightweight dispatch contract for the MTP CuTe projection GEMMs."""

from __future__ import annotations

import torch


TMA_ALIGNMENT_BYTES = 16
PROJECTION_ROW_ALIGNMENT = 16
QWEN_STREAMS = 4
QWEN_HIDDEN_SIZE = 2_560
QWEN_HIDDEN_SIZES = (2_048, 2_560)
_MAX_TILE_M = 128
MAX_MTP_TOKENS = (
    (1 << 31) - 1 - _MAX_TILE_M - (PROJECTION_ROW_ALIGNMENT - 1)
) // QWEN_STREAMS


def _require_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return value


def _padded_rows(rows: int) -> int:
    row_count = _require_int("rows", rows)
    return (
        (row_count + PROJECTION_ROW_ALIGNMENT - 1) // PROJECTION_ROW_ALIGNMENT
    ) * PROJECTION_ROW_ALIGNMENT


def is_qwen_projection_contract(*, streams: int, hidden_size: int) -> bool:
    """Return whether the logical shape is a supported Qwen MTP contract."""
    if (
        isinstance(streams, bool)
        or not isinstance(streams, int)
        or isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
    ):
        return False
    return streams == QWEN_STREAMS and hidden_size in QWEN_HIDDEN_SIZES


def supports_prefill(
    *,
    tokens: int,
    streams: int,
    hidden_size: int,
) -> bool:
    """Return whether the mandatory Qwen CuTe projection path applies."""
    if isinstance(tokens, bool) or not isinstance(tokens, int):
        return False
    if (
        tokens <= 0
        or tokens > MAX_MTP_TOKENS
        or not is_qwen_projection_contract(
            streams=streams,
            hidden_size=hidden_size,
        )
    ):
        return False
    return True


def projection_capacity_rows(
    *,
    max_tokens: int,
    streams: int,
    hidden_size: int,
) -> tuple[int, int]:
    """Return capacity-shaped rows for the two mandatory CuTe projections."""
    capacity = _require_int("max_tokens", max_tokens)
    stream_count = _require_int("streams", streams)
    hidden = _require_int("hidden_size", hidden_size)
    if capacity <= 0:
        raise ValueError(f"max_tokens must be positive, got {capacity}")
    if capacity > MAX_MTP_TOKENS:
        raise ValueError(
            f"max_tokens must be <= {MAX_MTP_TOKENS} to stay within int32 "
            f"projection bounds, got {capacity}"
        )
    if not is_qwen_projection_contract(
        streams=stream_count,
        hidden_size=hidden,
    ):
        raise ValueError(
            "MTP feedback only implements the Qwen CuTe projection "
            f"contract S={QWEN_STREAMS},H in {QWEN_HIDDEN_SIZES}; got "
            f"S={stream_count},H={hidden}"
        )

    return _padded_rows(capacity), _padded_rows(capacity * stream_count)


def tensors_support_prefill(*tensors: torch.Tensor) -> bool:
    """Return whether tensors satisfy the contiguous TMA pointer contract."""
    return all(
        isinstance(tensor, torch.Tensor)
        and tensor.is_cuda
        and tensor.is_contiguous()
        and int(tensor.data_ptr()) % TMA_ALIGNMENT_BYTES == 0
        for tensor in tensors
    )


def require_qwen_cute_tensors(**tensors: torch.Tensor) -> None:
    """Validate the contiguous TMA tensor contract for Qwen projections."""
    invalid = [
        name for name, tensor in tensors.items() if not tensors_support_prefill(tensor)
    ]
    if invalid:
        raise ValueError(
            "Qwen MTP CuTe projection contract violation: "
            + ", ".join(invalid)
            + " must be contiguous CUDA tensors with 16-byte-aligned TMA "
            "pointers"
        )


__all__ = [
    "MAX_MTP_TOKENS",
    "PROJECTION_ROW_ALIGNMENT",
    "QWEN_HIDDEN_SIZE",
    "QWEN_HIDDEN_SIZES",
    "QWEN_STREAMS",
    "TMA_ALIGNMENT_BYTES",
    "is_qwen_projection_contract",
    "projection_capacity_rows",
    "require_qwen_cute_tensors",
    "supports_prefill",
    "tensors_support_prefill",
]
