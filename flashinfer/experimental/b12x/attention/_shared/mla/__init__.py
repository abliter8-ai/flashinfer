"""Shared MLA kernels, traits, decode policies, and entry points."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MLASparseDecodeMetadata": (".api", "MLASparseDecodeMetadata"),
    "MLASparseExtendMetadata": (".api", "MLASparseExtendMetadata"),
    "clear_mla_caches": (".api", "clear_mla_caches"),
    "compressed_sparse_mla_decode_forward": (
        ".compressed_api",
        "compressed_sparse_mla_decode_forward",
    ),
    "compressed_sparse_mla_split_chunks_for_contract": (
        ".compressed_config",
        "compressed_sparse_mla_split_chunks_for_contract",
    ),
    "sparse_mla_decode_forward": (".api", "sparse_mla_decode_forward"),
    "sparse_mla_extend_forward": (".api", "sparse_mla_extend_forward"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr = target
        value = getattr(importlib.import_module(module_name, __name__), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
