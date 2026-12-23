"""DeepSeek Sparse Attention indexer for SM12x.

A three-stage pipeline whose outputs feed ``attention.sparse_mla`` /
``attention.compressed_sparse_mla``:

1. quantize — ``quantize_q_fp8`` (index-Q to FP8 e4m3, MXFP8 tiling;
   INDEX_HEAD_DIM 128).
2. score — MQA logits between index-Q and the FP8 index-K cache:
   ``logits_paged`` / ``logits_contiguous``, block-score reduction via
   ``block_scores_paged`` / ``block_scores_contiguous``.
3. select — ``topk_blocks`` / ``topk_tiled`` and the q2k index builders
   ``q2k_indices_decode`` / ``q2k_indices_prefill`` (+ query-position
   helpers).

The production paged DSA lifecycle is ``plan(Caps(...), invocation=...)`` →
``PreparationSession.prepare`` → ``bind(Plan, ...)`` → ``run``.
Declarations carry no executable layout, CUDA allocation, or policy result.
Lower-level scorer and selector stages are private implementation facets.
Prepared FP8 execution is opaque to ``torch.compile`` with explicit input,
output and scratch operands. Fused selection resets merge counters each call
so caller-owned scratch can be reused by serialized operators. Its unused
score output occupies planned scratch without a per-call allocation.
FP8 bindings may omit ``active_width`` to use the page-table extent directly.
Dynamic width caps are caller-owned device inputs; scratch holds no initialized
width parameter that must survive reuse or package export.

MXFP4 execution fuses packed scoring and top-512 selection through the same
prepared lifecycle. Hierarchical sources also publish bounded block candidates;
neither path materializes a context-sized score matrix.

Pure-torch semantics live in ``reference.py`` and ``msa_reference.py``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="dsa_indexer",
    group="attention",
    api_style="planned",
    entry_points=(
        "MSACaps",
        "plan_msa",
        "run_msa",
        "Caps",
        "Plan",
        "Binding",
        "plan",
        "bind",
        "run",
        "quantize_q_mxfp4",
        "quantize_write_index_k_mxfp4",
        "scratch_specs",
        "merge_state_numel",
        "invocation_from_descriptors",
        "invocation_from_tensors",
        "index_mxfp4_page_bytes",
        "filter_expand_dcp_blocks",
        "global_to_local_dcp_index",
        "local_to_global_dcp_index",
        "MXFP4_INDEX_PAGE_BYTES",
        "INDEX_HEAD_DIM",
        "PAGED_INDEX_PAGE_SIZE",
        "write_glm_pool",
        "glm_unpooled",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16", "fp8_e4m3"),
    recipes=("dsv4", "glm_nsa", "msa"),
    requires=("triton",),
    provenance=Provenance(
        repo="https://github.com/lukealonso/b12x",
        commit="6627d342",
        paths=("b12x/attention/dsa_indexer/",),
    ),
    test_path="tests/experimental/b12x/attention/test_dsa_indexer.py",
    since="0.7.0",
    notes=(
        "With --autotune-effort off, SM121 (48 SMs) FP8 host dispatch caps "
        "top-k-512 fused decode at 6 rows and top-k-2048 fused decode at 12 rows, "
        "uses wave-aligned per-row CTA counts in the streamed paged_tiled scorer, "
        "and enables prefill block_k=512 from 384 query rows for 32-head and "
        "64-head packed-contiguous prefill. With --autotune-effort default/audit, "
        "preparation races fp8_route (paged_fused/paged_tiled or "
        "packed_contiguous/prefill_fused) and fp8_ctas_per_group on SM120/SM121."
    ),
)

if TYPE_CHECKING:  # static analysis only; runtime resolution is lazy
    from . import glm_unpooled as glm_unpooled  # noqa: F401
    from .api import *  # noqa: F401,F403

install_lazy_api(globals(), META)

_BASE_GETATTR = __getattr__  # noqa: F821


def __getattr__(name: str) -> Any:
    if name == "glm_unpooled":
        value = importlib.import_module(".glm_unpooled", __name__)
        globals()[name] = value
        return value
    return _BASE_GETATTR(name)
