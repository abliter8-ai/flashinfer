"""Declaration-scoped host controls shared by paged planning and lowering."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import os

DECODE_GRAPH_CHUNK_POLICY_CONTROLS = (
    "B12X_PAGED_DECODE_GRAPH_CHUNK_PAGES",
    "B12X_PAGED_DECODE_GRAPH_MIN_CHUNK_PAGES",
)

_NAMES = (
    "B12X_TURBO_ATTN",
    "B12X_PAGED_KV_TMA_PLANE_SWIZZLE",
    "B12X_PAGED_KV_TMA",
    "B12X_PAGED_KV_TMA_FORCE_PAGE0",
    "B12X_PAGED_KV_TMA_DEBUG_DUMP",
    "B12X_PAGED_KV_DEBUG_DUMP",
    "B12X_PAGED_EXTEND_QWEN_FP8_QK_QUARTER_REPACK",
    "B12X_PAGED_EXTEND_QWEN_FP8_PV_REPACK",
    "B12X_PAGED_EXTEND_COMPACT_MASK",
    "B12X_PAGED_BF16_MINIMAX_ROLE_SPECIALIZED",
    "B12X_PAGED_LAGUNA_DECODE_N128",
    "B12X_PAGED_LAGUNA_HEAD_PAIR_DECODE",
    "B12X_PAGED_LAGUNA_HEAD_PAIR_WIDE_TMA",
    "B12X_PAGED_LAGUNA_HEAD_PAIR_WIDE_HEADLOCAL",
    "B12X_PAGED_GQA6_COMPACT_SYNC",
    "B12X_PAGED_EXTEND_BF16_N32",
    "B12X_PAGED_EXTEND_BF16_N16",
    "B12X_PAGED_MSA",
    "B12X_PAGED_MSA_UNION_PREFILL",
    "B12X_PAGED_DECODE_FP8_PV_M16N16_B8",
    "B12X_PAGED_LAGUNA_HEAD_PAIR_WIDE_NOSWIZZLE",
    "B12X_PAGED_LAGUNA_DEBUG_PRINT_HEAD_PAIR_LAYOUT",
    "B12X_DEBUG_BF16_EXTEND_DIRECT_STORE",
    *DECODE_GRAPH_CHUNK_POLICY_CONTROLS,
    "B12X_DEBUG_PAGED_POLICY",
)
_CURRENT: ContextVar[Mapping[str, str | None] | None] = ContextVar(
    "paged_controls", default=None
)


def snapshot_paged_controls() -> dict[str, str | None]:
    # None and an explicitly empty environment value have distinct semantics.
    controls = _CURRENT.get()
    if controls is None:
        return {name: os.environ.get(name) for name in _NAMES}
    return {name: controls.get(name) for name in _NAMES}


def paged_control(name: str, default=None):
    controls = _CURRENT.get()
    if controls is None:
        return os.environ.get(name, default)
    value = controls.get(name)
    return default if value is None else value


@contextmanager
def paged_controls(controls: Mapping[str, str | None]):
    token = _CURRENT.set(controls)
    try:
        yield
    finally:
        _CURRENT.reset(token)


# A selected-forward tile covers 32 positions, equivalent to two 16-position warps.
FP8_DIRECT_KV_WARPS = 2


def use_selected_forward_fp8(
    *,
    fp8_kv: bool,
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    enabled: bool | None = None,
) -> bool:
    """Resolve the direct kernel choice at declaration or for an unprepared call."""
    if not fp8_kv or head_dim != 256 or q_heads // kv_heads > 16:
        return False
    return (
        paged_control("B12X_SELECTED_FORWARD_FP8", "0") == "1"
        if enabled is None
        else enabled
    )
