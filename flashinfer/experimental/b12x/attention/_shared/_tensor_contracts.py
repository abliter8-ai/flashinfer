"""Shared FakeTensor, alignment, address, and cached disjointness helpers."""

from __future__ import annotations

from collections.abc import Callable

import torch


def is_fake_tensor(tensor: torch.Tensor) -> bool:
    return getattr(tensor, "fake_mode", None) is not None


def fake_storage_key(tensor: torch.Tensor) -> int:
    storage = tensor.untyped_storage()
    cdata = getattr(storage, "_cdata", None)
    return int(cdata) if cdata is not None else id(storage)


def tensor_byte_offset(tensor: torch.Tensor) -> int:
    return int(tensor.storage_offset()) * int(tensor.element_size())


def tensor_alignment_ok(tensor: torch.Tensor, alignment: int) -> bool:
    if is_fake_tensor(tensor):
        return tensor_byte_offset(tensor) % alignment == 0
    return int(tensor.data_ptr()) % alignment == 0


def same_tensor_address(a: torch.Tensor, b: torch.Tensor) -> bool:
    if is_fake_tensor(a) or is_fake_tensor(b):
        return (
            is_fake_tensor(a)
            and is_fake_tensor(b)
            and fake_storage_key(a) == fake_storage_key(b)
            and tensor_byte_offset(a) == tensor_byte_offset(b)
        )
    return int(a.data_ptr()) == int(b.data_ptr())


def check_disjoint_cached(
    cache: list[object] | None,
    snapshot: object,
    check_fn: Callable[[], None],
) -> None:
    if cache is not None and len(cache) == 1 and cache[0] == snapshot:
        return
    try:
        check_fn()
    except BaseException:
        if cache is not None:
            cache.clear()
        raise
    if cache is not None:
        cache[:] = [snapshot]


__all__ = [
    "check_disjoint_cached",
    "fake_storage_key",
    "is_fake_tensor",
    "same_tensor_address",
    "tensor_alignment_ok",
    "tensor_byte_offset",
]
