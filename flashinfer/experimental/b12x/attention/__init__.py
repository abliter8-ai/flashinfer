"""Attention ops for b12x.

- ``paged``: paged-KV self-attention (decode + extend, FP8 KV, MSA
  block-sparse variant) with on-device graph-replay metadata staging.
- ``paged_decode``: warp-specialized split-KV paged decode/verify (256/256,
  192/128, 128/128 or 64/64 heads; BF16, FP8, or NVFP4 4-or-6 MAE K KV; sinks,
  windows, non-causal, ragged verify).
- ``paged_kv_write``: prepared BF16/FP8/NVFP4 cache writes with independent head dimensions.
- ``isocast``: SM120/SM121 IsoCast v3 compressed paged KV decode and super-block packing (~3.4x smaller KV).
- ``paged_nvfp4``: SM120 FP8-MMA chunked prefill attention over paged block-16
  NVFP4 (4-or-6 MAE K, max/6 V) caches (KV writes and decode/verify live in
  ``paged_kv_write`` and ``paged_decode``).
- ``dense_mla``: dense compressed-cache MLA with strided physical records and
  optional causal sliding-window masking.
- ``sparse_mla``: top-k-selected MLA, including strided physical records.
- ``compressed_sparse_mla``: sparse MLA directly from compressed KV pages
  (DSV4).
- ``dsa_indexer``: the DSA index stage — quantize -> score -> select.
- ``qsa``: grouped-selector sparse GQA over caller-populated, read-only main
  BF16 paged K/V.
- ``varlen``: contiguous batched/varlen attention (reduced-assurance tier).
- ``mla_compress``: nonoverlapping CSA latent pooling before index-key projection.
"""

from __future__ import annotations

import importlib
from typing import Any

_OP_MODULES = (
    "paged",
    "paged_decode",
    "paged_kv_write",
    "paged_nvfp4",
    "isocast",
    "fused_rope_nvfp4_kv",
    "dense_mla",
    "sparse_mla",
    "compressed_sparse_mla",
    "dsa_indexer",
    "row_topk",
    "qsa",
    "relative_decode",
    "relative_prefill",
    "varlen",
    "mla_compress",
)


def __getattr__(name: str) -> Any:
    if name in _OP_MODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(_OP_MODULES)


__all__ = list(_OP_MODULES)
