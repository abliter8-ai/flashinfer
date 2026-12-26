"""Pure-Python geometry and schedule policy for rowwise-MXFP8 BMM.

This module carries no CuTe, CUDA, or PyTorch top-level imports so host tuning
contracts can validate queries, enumerate legal schedules, and compute source
fingerprints without pulling runtime compiler modules into the closure.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

TILE_N = 128
TILE_K = 64
TINY_STAGES = 3
TINY_CTA_THREADS = 128
MAX_M = 4096
PREFILL_MIN_M = 64

QUALIFIED_BATCHES = frozenset((8, 16, 32, 64))
QUALIFIED_GEOMETRIES = {
    "n": frozenset(((192, 512), (256, 512))),
    "k": frozenset(((512, 256),)),
}


@dataclass(frozen=True, kw_only=True)
class BmmScheduleSpec:
    """Static tiling metadata for one native rowwise-MXFP8 BMM kernel schedule."""

    name: str
    variant: str
    tile_m: Optional[int]
    tile_n: int
    tile_k: int
    stages: int
    m_warps: int


ALL_SCHEDULES = (
    "tiny",
    "prefill_64x128",
    "prefill_128x128",
    "prefill_128x256",
)
SCHEDULE_SPECS: dict[str, BmmScheduleSpec] = {
    "tiny": BmmScheduleSpec(
        name="tiny",
        variant="tiny",
        tile_m=None,
        tile_n=TILE_N,
        tile_k=TILE_K,
        stages=TINY_STAGES,
        m_warps=1,
    ),
    "prefill_64x128": BmmScheduleSpec(
        name="prefill_64x128",
        variant="prefill",
        tile_m=64,
        tile_n=128,
        tile_k=TILE_K,
        stages=2,
        m_warps=1,
    ),
    "prefill_128x128": BmmScheduleSpec(
        name="prefill_128x128",
        variant="prefill",
        tile_m=128,
        tile_n=128,
        tile_k=TILE_K,
        stages=2,
        m_warps=2,
    ),
    "prefill_128x256": BmmScheduleSpec(
        name="prefill_128x256",
        variant="prefill",
        tile_m=128,
        tile_n=256,
        tile_k=TILE_K,
        stages=2,
        m_warps=2,
    ),
}
_PREFILL_TUPLE_TO_SCHEDULE: dict[tuple[int, int, int, int, int], str] = {
    (
        int(spec.tile_m),
        int(spec.tile_n),
        int(spec.tile_k),
        int(spec.stages),
        int(spec.m_warps),
    ): name
    for name, spec in SCHEDULE_SPECS.items()
    if spec.variant == "prefill" and spec.tile_m is not None
}


def tiny_tile_m_for_m(m: int) -> int:
    """Return the M tile height used by the tiny-M BMM kernel."""
    return 16 if int(m) <= 16 else 32


def is_qualified_geometry(*, b_major: str, groups: int, m: int, n: int, k: int) -> bool:
    """Return whether (b_major, groups, m, n, k) is in the qualified BMM domain."""
    return (
        b_major in QUALIFIED_GEOMETRIES
        and 1 <= int(m) <= MAX_M
        and int(groups) in QUALIFIED_BATCHES
        and (int(k), int(n)) in QUALIFIED_GEOMETRIES[b_major]
    )


def can_implement_geometry(
    *,
    batch: int,
    max_m: int,
    n: int,
    k: int,
    b_major: str,
    sf_axis: str,
) -> bool:
    """Return whether the native rowwise-MXFP8 BMM covers a query geometry."""
    if not isinstance(b_major, str) or b_major not in ("k", "n") or sf_axis != b_major:
        return False
    return is_qualified_geometry(
        b_major=b_major,
        groups=int(batch),
        m=int(max_m),
        n=int(n),
        k=int(k),
    )


@lru_cache(maxsize=1)
def supports_ptx92_e4m3_to_bf16() -> bool:
    """Return True when the active CUDA/PTX toolchain supports PTX 9.2 (CUDA >= 13.2)
    ``cvt.rn.bf16x2.e4m3x2`` on SM120a."""
    try:
        from cuda.bindings import nvrtc

        status, major, minor = nvrtc.nvrtcVersion()
        if int(status) == 0:
            return (int(major), int(minor)) >= (13, 2)
    except Exception:
        pass
    try:
        import torch

        cuda_ver = getattr(torch.version, "cuda", None) or ""
        parts = cuda_ver.split(".")
        if len(parts) >= 2:
            return (int(parts[0]), int(parts[1])) >= (13, 2)
    except Exception:
        pass
    return False


def default_prefill_tile_config(
    *,
    b_major: str,
    groups: int,
    m: int,
    n: int,
    k: int,
    ptx92_supported: bool,
) -> Optional[tuple[int, int, int, int, int]]:
    """Return the heuristic prefill tile tuple or None for the tiny-M kernel."""
    del k
    m_i = int(m)
    if m_i < PREFILL_MIN_M or not ptx92_supported:
        return None
    groups_i = int(groups)
    n_i = int(n)
    m_tiles_128 = (m_i + 127) // 128
    if (
        b_major == "k"
        and m_i >= 128
        and n_i % 256 == 0
        and groups_i * (n_i // 256) * m_tiles_128 >= 256
    ):
        return (128, 256, TILE_K, 2, 2)
    if m_i >= 128 and groups_i * (n_i // 128) * m_tiles_128 >= 256:
        return (128, 128, TILE_K, 2, 2)
    return (64, 128, TILE_K, 2, 1)


def default_schedule(
    *,
    b_major: str,
    groups: int,
    m: int,
    n: int,
    k: int,
    ptx92_supported: bool,
) -> str:
    """Return the conservative default schedule name matching the heuristic policy."""
    cfg = default_prefill_tile_config(
        b_major=b_major,
        groups=groups,
        m=m,
        n=n,
        k=k,
        ptx92_supported=ptx92_supported,
    )
    if cfg is None:
        return "tiny"
    return _PREFILL_TUPLE_TO_SCHEDULE[cfg]


def schedule_tile_count(*, groups: int, m: int, n: int, schedule: str) -> int:
    """Return total output CTA tiles launched for a schedule on (groups, m, n)."""
    spec = SCHEDULE_SPECS[schedule]
    tile_m = tiny_tile_m_for_m(m) if spec.tile_m is None else spec.tile_m
    m_tiles = (int(m) + tile_m - 1) // tile_m
    n_tiles = int(n) // spec.tile_n
    return int(groups) * n_tiles * m_tiles


def schedule_is_legal(
    *,
    n: int,
    k: int,
    schedule: str,
    ptx92_supported: bool,
) -> bool:
    """Return whether a schedule satisfies toolchain and tile divisibility rules."""
    spec = SCHEDULE_SPECS.get(schedule)
    if spec is None:
        return False
    if spec.variant == "prefill" and not ptx92_supported:
        return False
    return int(n) % spec.tile_n == 0 and int(k) % spec.tile_k == 0


__all__ = [
    "ALL_SCHEDULES",
    "BmmScheduleSpec",
    "MAX_M",
    "PREFILL_MIN_M",
    "QUALIFIED_BATCHES",
    "QUALIFIED_GEOMETRIES",
    "SCHEDULE_SPECS",
    "TILE_K",
    "TILE_N",
    "TINY_CTA_THREADS",
    "TINY_STAGES",
    "can_implement_geometry",
    "default_prefill_tile_config",
    "default_schedule",
    "is_qualified_geometry",
    "schedule_is_legal",
    "schedule_tile_count",
    "supports_ptx92_e4m3_to_bf16",
    "tiny_tile_m_for_m",
]
