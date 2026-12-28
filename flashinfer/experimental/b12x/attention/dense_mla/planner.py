"""Capture-static launch planning for dense Kimi-K3 MLA."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Sequence

import torch

Mode = Literal["decode", "extend", "verify"]

_CANDIDATES_PER_CHUNK = 64
_MAX_CEIL_WAVES = 3
_MAX_INT32 = (1 << 31) - 1
_MAX_GRID_YZ = 65_535
_MAX_Q_ROWS = 65_536
_MAX_CACHE_TOKENS = 1_048_576


def _require_exact_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass(frozen=True, kw_only=True)
class Budget:
    """Optional caller capacity clamps; B12X still chooses launch policy."""

    max_splits: int | None = None
    max_partial_rows: int | None = None

    def __post_init__(self) -> None:
        if self.max_splits is not None:
            ms = _require_exact_int("max_splits", self.max_splits)
            if ms <= 0 or ms > _MAX_GRID_YZ:
                raise ValueError(f"max_splits must be in [1, {_MAX_GRID_YZ}]")
        if self.max_partial_rows is not None:
            mpr = _require_exact_int("max_partial_rows", self.max_partial_rows)
            if mpr < 0 or mpr > _MAX_INT32:
                raise ValueError(f"max_partial_rows must be in [0, {_MAX_INT32}]")


def _host_i32_values(values: torch.Tensor | Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError("sequence metadata must be rank-1")
        if values.dtype != torch.int32:
            raise TypeError("sequence metadata must be torch.int32")
        values = values.detach().cpu().tolist()
    return tuple(_require_exact_int("cu_seqlens_q element", value) for value in values)


def infer_dense_mla_mode(
    cu_seqlens_q: torch.Tensor | Sequence[int],
) -> Literal["decode", "extend"]:
    """Infer decode versus extend from host-visible cumulative Q lengths."""
    cu = _host_i32_values(cu_seqlens_q)
    if len(cu) < 2 or cu[0] != 0:
        raise ValueError("cu_seqlens_q must start at zero and contain a request")
    q_lens = tuple(right - left for left, right in itertools.pairwise(cu))
    if any(length <= 0 for length in q_lens):
        raise ValueError("every request must contain at least one query row")
    return "decode" if all(length == 1 for length in q_lens) else "extend"


# Planning revisits the same capacities for every layer and candidate config; the search is pure.
@lru_cache(maxsize=None)
def _wave_balanced_splits(
    *,
    num_chunks: int,
    independent_tiles: int,
    sm_count: int,
) -> int:
    """Choose contiguous chunk ranges with at most three active CTA waves.

    This is a structural occupancy calculation, not a guessed dense-vs-MHA
    crossover table.  It searches the chunks-per-CTA choices and minimizes the
    last-wave tail; ties choose fewer CTAs.
    """
    num_chunks = max(1, int(num_chunks))
    independent_tiles = max(1, int(independent_tiles))
    sm_count = max(1, int(sm_count))
    best_chunks_per_cta = num_chunks
    best_gap = 2.0
    for chunks_per_cta in range(1, num_chunks + 1):
        splits = (num_chunks + chunks_per_cta - 1) // chunks_per_cta
        active = independent_tiles * splits
        ceil_waves = (active + sm_count - 1) // sm_count
        if ceil_waves > _MAX_CEIL_WAVES:
            continue
        gap = ceil_waves - active / sm_count
        if gap < best_gap - 1e-6 or (
            gap < best_gap + 1e-6 and chunks_per_cta > best_chunks_per_cta
        ):
            best_gap = gap
            best_chunks_per_cta = chunks_per_cta
    return (num_chunks + best_chunks_per_cta - 1) // best_chunks_per_cta


def choose_num_splits(
    *,
    max_cache_tokens: int,
    max_total_q: int,
    num_q_heads: int,
    query_tile: int,
    sm_count: int,
    budget: Budget | None,
) -> int:
    """Return the capture-static split count for the planned capacity."""
    max_cache_tokens = _require_exact_int("max_cache_tokens", max_cache_tokens)
    max_total_q = _require_exact_int("max_total_q", max_total_q)
    num_q_heads = _require_exact_int("num_q_heads", num_q_heads)
    query_tile = _require_exact_int("query_tile", query_tile)
    sm_count = _require_exact_int("sm_count", sm_count)
    if not 1 <= max_cache_tokens <= _MAX_CACHE_TOKENS:
        raise ValueError(
            f"max_cache_tokens must be in [1, {_MAX_CACHE_TOKENS}], got {max_cache_tokens}"
        )
    if not 1 <= max_total_q <= _MAX_Q_ROWS:
        raise ValueError(
            f"max_total_q must be in [1, {_MAX_Q_ROWS}], got {max_total_q}"
        )
    if not 1 <= query_tile <= _MAX_Q_ROWS:
        raise ValueError(f"query_tile must be in [1, {_MAX_Q_ROWS}], got {query_tile}")
    if not 1 <= num_q_heads <= _MAX_GRID_YZ:
        raise ValueError(f"num_q_heads must be in [1, {_MAX_GRID_YZ}]")
    if not 1 <= sm_count <= _MAX_INT32:
        raise ValueError(f"sm_count must be in [1, {_MAX_INT32}], got {sm_count}")
    if budget is not None and not isinstance(budget, Budget):
        raise TypeError("budget must be dense_mla.Budget or None")
    num_chunks = (
        max(max_cache_tokens, 1) + _CANDIDATES_PER_CHUNK - 1
    ) // _CANDIDATES_PER_CHUNK
    query_tiles = (max(max_total_q, 1) + query_tile - 1) // query_tile
    head_tiles = max(1, (num_q_heads + 7) // 8)
    splits = _wave_balanced_splits(
        num_chunks=num_chunks,
        independent_tiles=query_tiles * head_tiles,
        sm_count=sm_count,
    )
    if budget is not None and budget.max_splits is not None:
        splits = min(splits, int(budget.max_splits))
    if budget is not None and budget.max_partial_rows is not None:
        split_capacity = int(budget.max_partial_rows) // max(
            max_total_q,
            1,
        )
        # A one-split launch writes the final output directly and consumes no
        # partial rows, so even a zero-row merge budget remains executable.
        splits = 1 if split_capacity < 2 else min(splits, split_capacity)
    return max(1, min(splits, num_chunks, _MAX_GRID_YZ))


__all__ = [
    "Budget",
    "Mode",
    "choose_num_splits",
    "infer_dense_mla_mode",
]
