"""Startup selection for unquantized BF16 and FP32 projections."""

import math
from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import (
    AutotuneEffort,
    capture_autotune_effort,
)


@dataclass(frozen=True, kw_only=True)
class GemvQuery:
    source_dtype: str
    weight_dtype: str
    max_rows: int
    in_features: int
    out_features: int
    source_contiguous: bool
    source_aligned: bool
    weight_contiguous: bool
    weight_aligned: bool
    output_dtype: str = "bfloat16"
    output_contiguous: bool = True
    output_aligned: bool = True
    bias_dtype: str | None = None
    alpha: float = 1.0
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if type(self.alpha) in (int, float):
            object.__setattr__(self, "alpha", float(self.alpha))


_PREFILL_TK128_TILES = (
    (16, 64, 128, 1, 2),
    (48, 64, 128, 3, 2),
    (64, 64, 128, 4, 2),
    (128, 64, 128, 4, 2),
)

_PREFILL_ROUTER_TILES = (
    (64, 64, 64, 2, 2),
    (64, 64, 64, 4, 2),
    (64, 128, 64, 4, 2),
    (64, 128, 64, 2, 4),
    (48, 64, 64, 3, 2),
    (48, 64, 128, 3, 2),
    (64, 64, 128, 4, 2),
    (128, 64, 128, 4, 2),
)

_PREFILL_VALID_TILES = tuple(
    dict.fromkeys((*_PREFILL_TK128_TILES, *_PREFILL_ROUTER_TILES))
)
_CUDA_MAX_GRID_Y = 65535
_PREFILL_DEFAULT_TILE_N = 64
_BF16_PREFILL_L2_SIZE_BYTES = 96 << 20
_BF16_PREFILL_SM121_L2_SIZE_BYTES = 24 << 20


def _prefill_tile_fits_grid_y(
    out_features: int, prefill_tile: tuple[int, int, int, int, int] | None
) -> bool:
    tile_n = _PREFILL_DEFAULT_TILE_N if prefill_tile is None else int(prefill_tile[1])
    return (out_features + tile_n - 1) // tile_n <= _CUDA_MAX_GRID_Y


@dataclass(frozen=True, kw_only=True)
class GemvConfig:
    backend: str
    rows_per_tile: int = 8
    block_threads: int = 128
    split_k: int = 1
    prefill_tile: tuple[int, int, int, int, int] | None = None
    prefill_evict_b: bool | None = None
    tc_gemv_dsmem: bool | None = None

    def __post_init__(self):
        if self.prefill_tile is not None and not isinstance(self.prefill_tile, tuple):
            object.__setattr__(
                self, "prefill_tile", tuple(int(v) for v in self.prefill_tile)
            )


def validate_query(query):
    if not isinstance(query, GemvQuery):
        raise TypeError("projection query must be GemvQuery")
    if any(
        dtype not in ("bfloat16", "float32")
        for dtype in (
            query.source_dtype,
            query.weight_dtype,
            query.output_dtype,
        )
    ) or query.bias_dtype not in (None, "bfloat16", "float32"):
        raise ValueError("unquantized projection requires BF16 or FP32 operands")
    if (
        not 0 < query.max_rows < 2**31
        or min(query.in_features, query.out_features) <= 0
    ):
        raise ValueError(
            "projection geometry must be positive and row capacity fit Int32"
        )
    for name in (
        "source_contiguous",
        "source_aligned",
        "weight_contiguous",
        "weight_aligned",
        "output_contiguous",
        "output_aligned",
    ):
        if type(getattr(query, name)) is not bool:
            raise TypeError(f"projection {name} must be a boolean")
    if type(query.alpha) is not float or not math.isfinite(query.alpha):
        raise ValueError("projection alpha must be a finite float")


def _mma_eligible(query):
    return (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and (query.out_features + _PREFILL_DEFAULT_TILE_N - 1)
        // _PREFILL_DEFAULT_TILE_N
        <= _CUDA_MAX_GRID_Y
    )


def _mma_preferred(query):
    return query.out_features >= 256 and query.in_features >= 16


def _tc_eligible(query):
    from ._tensor_core import (
        TC_K_MULTIPLE,
        TC_SMALL_K,
        TC_SMALL_K_MAX_ROWS,
        TC_SMALL_K_N_MULTIPLE,
        bf16_tc_gemv_max_rows,
    )

    if not (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
    ):
        return False
    if (
        query.in_features == TC_SMALL_K
        and query.out_features % TC_SMALL_K_N_MULTIPLE == 0
        and query.max_rows <= TC_SMALL_K_MAX_ROWS
        and query.output_dtype == "bfloat16"
        and query.bias_dtype is None
        and query.alpha == 1.0
    ):
        return True
    return (
        query.output_dtype in ("bfloat16", "float32")
        and query.bias_dtype in (None, "bfloat16", "float32")
        and query.max_rows <= bf16_tc_gemv_max_rows()
        and query.in_features % TC_K_MULTIPLE == 0
    )


def _torch_eligible(query):
    if query.source_dtype != "bfloat16" or query.weight_dtype != "bfloat16":
        return False
    if query.output_dtype == "bfloat16":
        return query.bias_dtype in (None, "bfloat16")
    import torch

    return (
        query.output_dtype == "float32"
        and query.bias_dtype is None
        and hasattr(torch.ops.aten.mm, "dtype_out")
    )


def _prefill_eligible(query):
    return (
        query.bias_dtype is None
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.in_features % 64 == 0
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.output_contiguous
        and query.output_aligned
        and any(
            _prefill_tile_fits_grid_y(query.out_features, tile)
            for tile in (None, *_PREFILL_VALID_TILES)
        )
    )


def _device_sm_count(device) -> int | None:
    if device is None:
        return None
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if isinstance(sm_count, bool) or not isinstance(sm_count, int) or sm_count <= 0:
        return None
    return sm_count


def _device_compute_capability(device) -> tuple[int, int] | None:
    if device is None:
        return None
    cap = getattr(device, "compute_capability", None)
    if cap is None:
        identity = getattr(device, "identity", None)
        cap = getattr(identity, "compute_capability", None)
    if (
        isinstance(cap, (tuple, list))
        and len(cap) == 2
        and all(type(v) is int and v >= 0 for v in cap)
    ):
        return (cap[0], cap[1])
    return None


def _tc_dsmem_env_disabled() -> bool:
    """Return True when DSMEM cluster split-K is explicitly disabled via env kill switch."""
    import os
    from b12x._lib.utils.pdl import parse_pdl_env

    specific = parse_pdl_env(os.environ.get("B12X_TC_GEMV_DSMEM_SPLIT"))
    if specific is not None:
        return not specific
    global_override = parse_pdl_env(os.environ.get("B12X_SM120_DSMEM_SPLIT"))
    if global_override is not None:
        return not global_override
    return False


def bf16_prefill_l2_size_bytes(device=None) -> int:
    """Return the L2 cache byte size used for automatic BF16 prefill weight eviction.

    SM121 (GB10, 24 MiB L2) uses 24 MiB; SM120, SM103, other architectures, and
    unspecified devices keep the 96 MiB L2 size.
    """
    if device is None:
        return _BF16_PREFILL_L2_SIZE_BYTES
    cap = _device_compute_capability(device)
    if cap is not None:
        return (
            _BF16_PREFILL_SM121_L2_SIZE_BYTES
            if cap == (12, 1)
            else _BF16_PREFILL_L2_SIZE_BYTES
        )
    ordinal: int | None = None
    if type(device) is int and device >= 0:
        ordinal = device
    elif getattr(device, "type", None) == "cuda":
        idx = getattr(device, "index", None)
        if type(idx) is int and idx >= 0:
            ordinal = idx
    if ordinal is None:
        return _BF16_PREFILL_L2_SIZE_BYTES
    from b12x._lib.compiler import _device_arch_key

    arch_key = _device_arch_key(ordinal)
    if arch_key is not None and arch_key[1] == (12, 1):
        return _BF16_PREFILL_SM121_L2_SIZE_BYTES
    return _BF16_PREFILL_L2_SIZE_BYTES


def bf16_prefill_default_evict_b(
    out_features: int,
    in_features: int,
    *,
    prefill_tile: tuple[int, int, int, int, int] | None = None,
    device=None,
) -> bool:
    """Resolve automatic ``evict_b`` policy for ``Bf16PrefillKernel``.

    Default-tile launches (``prefill_tile is None``) preserve the 4 MiB
    threshold. Explicit tiles use ``l2_bytes // 2`` (12 MiB) on <= 24 MiB L2
    devices (SM121) and preserve 32 MiB on larger L2 devices (SM120, SM103) and
    unspecified devices.
    """
    weight_bytes = int(out_features) * int(in_features) * 2
    if prefill_tile is None:
        return weight_bytes >= (4 << 20)
    l2_bytes = bf16_prefill_l2_size_bytes(device)
    evict_thresh = (l2_bytes // 2) if l2_bytes <= (24 << 20) else (32 << 20)
    return weight_bytes >= evict_thresh


def _tc_dsmem_default_race_eligible(
    query: GemvQuery,
    split_k: int,
    sm121: bool,
    sm_count: int | None,
) -> bool:
    from b12x._lib.utils.dsmem import SM120_DSMEM_AUTO_CLUSTER_SIZES

    return (
        sm121
        and sm_count is not None
        and sm_count >= split_k
        and split_k in SM120_DSMEM_AUTO_CLUSTER_SIZES
        and (split_k != 4 or query.max_rows <= 8)
    )


def _preferred_split(tc_splits: tuple[int, ...], *preferred: int) -> int:
    return next((sk for sk in preferred if sk in tc_splits), tc_splits[0])


def _weight_bytes(query) -> int:
    elem_bytes = 4 if query.weight_dtype == "float32" else 2
    return query.in_features * query.out_features * elem_bytes


def _sm121_medium_m_torch_preferred(query, sm121: bool, weight_bytes: int) -> bool:
    """Keep cuBLAS reachable on SM121 for wide-N (1024..4096, >=8 MiB) M=9..16
    BF16 projections, and default K>5120 shapes to cuBLAS."""
    return (
        sm121
        and _torch_eligible(query)
        and query.output_dtype == "bfloat16"
        and 9 <= query.max_rows <= 16
        and 1024 <= query.out_features <= 4096
        and weight_bytes >= (8 << 20)
    )


def _sm121_medium_m_wide_tc_split2_searchable(query, sm121: bool) -> bool:
    """SM121 search-space extension allowing split_k=2 TC-GEMV to race against
    cuBLAS and Bf16PrefillKernel on medium-M shapes up to K=8192 and N>=1024
    (e.g. DFlash-2 N=1664, K=6656, M=16) without altering default_config."""
    return (
        sm121
        and _tc_eligible(query)
        and 9 <= query.max_rows <= 16
        and 1024 <= query.out_features <= 8192
        and 1024 <= query.in_features <= 8192
        and query.in_features % 128 == 0
    )


def _sm121_medium_m_wide_tc_split2(query, sm121: bool) -> bool:
    """On SM121, 2-CTA DSMEM split-K TC-GEMV beats cuBLAS and split_k=1 across
    M=9..16, N=2048..8192, K=1024..5120 (K % 128 == 0) in cold DRAM."""
    return (
        _sm121_medium_m_wide_tc_split2_searchable(query, sm121)
        and query.out_features >= 2048
        and query.in_features <= 5120
    )


def _sm121_wide_lm_tc_split2(query, sm121: bool) -> bool:
    """On SM121 (48 SMs, 24 MiB L2), 2-CTA DSMEM split-K TC-GEMV uses zero
    caller scratch when auto-DSMEM is active on full-device SM121 (falling back
    to split-K workspace when B12X_TC_GEMV_DSMEM_SPLIT=0 or under a partitioned
    green context) and beats cuBLAS (M=9..16) and Bf16PrefillKernel (bias-free
    M=17..64) across measured vocab-scale heads (131072 <= N <= 1048560,
    2048 <= K <= 4096, K % 128 == 0)."""
    if not (sm121 and _tc_eligible(query) and query.in_features % 128 == 0):
        return False
    if (query.out_features + 15) // 16 > _CUDA_MAX_GRID_Y:
        return False
    if not (query.out_features >= 131072 and 2048 <= query.in_features <= 4096):
        return False
    if 9 <= query.max_rows <= 16:
        return True
    return query.bias_dtype is None and 17 <= query.max_rows <= 64


def _sm121_dense_prefill_default(
    query, sm121: bool, weight_bytes: int
) -> GemvConfig | None:
    """On SM121 (48 SMs, 24 MiB L2, LPDDR5X), DRAM-bound M=17..256 BF16
    projections beat cuBLAS through Bf16PrefillKernel:
    - weight_bytes >= 32 MiB (N >= 4096, K >= 1024, K % 128 == 0, M=17..256):
      explicit tk=128 TMA tiles enable evict-first weight streaming.
    - 8 MiB <= weight_bytes < 32 MiB (1024 <= N <= 8192, K >= 1024, M=17..192):
      default prefill_tile=None enables evict-first streaming below the 32 MiB
      explicit-tile threshold."""
    if not (sm121 and _prefill_eligible(query) and query.in_features >= 1024):
        return None
    if (
        weight_bytes >= (32 << 20)
        and query.out_features >= 4096
        and 17 <= query.max_rows <= 256
        and query.in_features % 128 == 0
    ):
        opt_tile = (
            (48, 64, 128, 3, 2)
            if query.max_rows <= 48
            else (
                (64, 64, 128, 4, 2) if query.max_rows <= 128 else (128, 64, 128, 4, 2)
            )
        )
        if _prefill_tile_fits_grid_y(query.out_features, opt_tile):
            return GemvConfig(backend="prefill", prefill_tile=opt_tile)
        return None
    if (
        (8 << 20) <= weight_bytes < (32 << 20)
        and 1024 <= query.out_features <= 8192
        and 17 <= query.max_rows <= 192
        and _prefill_tile_fits_grid_y(query.out_features, None)
    ):
        return GemvConfig(backend="prefill", prefill_tile=None)
    return None


def _sm121_mixed_vector_default(
    query, sm121: bool, weight_bytes: int
) -> GemvConfig | None:
    """On SM121, BF16-source x FP32-weight projections vectorize 128-bit weight
    and 64-bit source loads through MixedVectorGemvKernel when K % 8 == 0.
    Weights above 16 MiB keep rows_per_tile=8 to avoid extra L2-cold passes."""
    if not (
        sm121
        and query.source_dtype == "bfloat16"
        and query.weight_dtype == "float32"
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and query.in_features % 8 == 0
        and (
            query.in_features >= 1024
            or (query.max_rows >= 2 and query.in_features >= 512)
        )
    ):
        return None
    if weight_bytes > (16 << 20):
        return GemvConfig(backend="mixed_vector", rows_per_tile=8, block_threads=256)
    return GemvConfig(
        backend="mixed_vector",
        rows_per_tile=4,
        block_threads=256 if query.max_rows <= 4 else 128,
    )


def _small_n_excludes_torch(query, weight_bytes: int, sm_count: int | None) -> bool:
    """Block cuBLASLt 2-kernel split-K on small-N BF16 shapes where single-launch tc is eligible (SM120 >=128 SMs, M<=64)."""
    from ._tensor_core import bf16_tc_gemv_max_rows

    return (
        sm_count is not None
        and sm_count >= 128
        and _tc_eligible(query)
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.out_features <= 512
        and query.max_rows <= bf16_tc_gemv_max_rows()
        and weight_bytes <= (16 << 20)
    )


def _wide_lm_head_excludes_torch(query, sm_count: int | None) -> bool:
    """Prune cuBLASLt Kernel2 for wide-N LM head M=17..64 when Bf16PrefillKernel is eligible (SM120 >=128 SMs)."""
    return (
        sm_count is not None
        and sm_count >= 128
        and _prefill_eligible(query)
        and _prefill_tile_fits_grid_y(query.out_features, None)
        and query.out_features >= 32768
        and 17 <= query.max_rows <= 64
        and query.in_features >= 1024
    )


def default_config(query, device):
    sm_count = _device_sm_count(device)
    sm121 = _device_compute_capability(device) == (12, 1)
    k5120_router = query.in_features == 5120 and query.out_features in (32, 384, 512)
    weight_bytes = _weight_bytes(query)
    small_n_no_torch = _small_n_excludes_torch(query, weight_bytes, sm_count)
    wide_lm_no_torch = _wide_lm_head_excludes_torch(query, sm_count)
    small_m_tc_bounds = (
        weight_bytes <= (128 << 20)
        if (sm_count is not None and sm_count >= 128)
        else query.out_features <= 4096
    )
    tc_excludes_torch = _tc_eligible(query) and (
        (
            query.max_rows <= 16
            and small_m_tc_bounds
            and not _sm121_medium_m_torch_preferred(query, sm121, weight_bytes)
        )
        or small_n_no_torch
    )
    mixed_vector_cfg = _sm121_mixed_vector_default(query, sm121, weight_bytes)
    if mixed_vector_cfg is not None:
        return mixed_vector_cfg
    if _sm121_medium_m_wide_tc_split2(query, sm121) or _sm121_wide_lm_tc_split2(
        query, sm121
    ):
        return GemvConfig(backend="tc", split_k=2)
    if (
        sm121
        and _tc_eligible(query)
        and 9 <= query.max_rows <= 16
        and 1024 <= query.out_features < 2048
        and 1024 <= query.in_features <= 5120
    ):
        return GemvConfig(backend="tc", split_k=1)
    if tc_excludes_torch:
        n_blocks = (query.out_features + 15) // 16
        tc_splits = _tc_split_k_candidates(query, device)
        if (
            sm_count is not None
            and sm_count >= 96
            and n_blocks < sm_count // 2
            and any(sk > 1 for sk in tc_splits)
        ):
            dram_floor = (
                96
                if (
                    weight_bytes >= (1 << 20)
                    and any(n_blocks * sk >= 96 for sk in tc_splits if sk > 1)
                )
                else 0
            )
            sparse_wave2_max_ctas = (
                (sm_count * 5) // 4
                if (
                    sm_count >= 128
                    and any(dram_floor <= n_blocks * sk <= sm_count for sk in tc_splits)
                )
                else 0
            )
            eligible_splits = tuple(
                sk
                for sk in tc_splits
                if not (n_blocks >= 96 and sk > 1)
                and not (sk > 1 and dram_floor > 0 and n_blocks * sk < dram_floor)
                and not (
                    sparse_wave2_max_ctas > 0
                    and sm_count < n_blocks * sk < sparse_wave2_max_ctas
                )
            )
            target_ctas = max(min(96, sm_count // 2), dram_floor)
            if eligible_splits:
                best_sk = next(
                    (sk for sk in eligible_splits if n_blocks * sk >= target_ctas),
                    eligible_splits[-1],
                )
                return GemvConfig(backend="tc", split_k=best_sk)
        if sm121:
            if (
                not k5120_router
                and 32 <= query.out_features <= 128
                and 4 <= query.max_rows <= 8
            ):
                return GemvConfig(backend="tc", split_k=_preferred_split(tc_splits, 4))
            if k5120_router and 5 <= query.max_rows <= 8:
                return GemvConfig(
                    backend="tc", split_k=_preferred_split(tc_splits, 4, 2, 1)
                )
            if (
                not k5120_router
                and 129 <= query.out_features <= 4096
                and 6 <= query.max_rows <= 8
                and not (
                    query.output_dtype == "bfloat16"
                    and query.out_features >= 1024
                    and weight_bytes >= (8 << 20)
                )
            ):
                order = (
                    (1,)
                    if n_blocks >= 96
                    else (
                        (4, 2, 1)
                        if query.in_features >= 2048
                        else ((2, 1) if query.in_features >= 1024 else (1,))
                    )
                )
                return GemvConfig(
                    backend="tc", split_k=_preferred_split(tc_splits, *order)
                )
        if query.max_rows > 8:
            return GemvConfig(backend="tc", split_k=tc_splits[0])
    if wide_lm_no_torch:
        if query.in_features % 128 == 0:
            opt_tile = (
                (48, 64, 128, 3, 2) if query.max_rows <= 48 else (64, 64, 128, 4, 2)
            )
            return GemvConfig(backend="prefill", prefill_tile=opt_tile)
        return GemvConfig(backend="prefill", prefill_tile=None)
    sm121_prefill_cfg = _sm121_dense_prefill_default(query, sm121, weight_bytes)
    if sm121_prefill_cfg is not None:
        return sm121_prefill_cfg
    # On SM121 (48 SMs), single-launch TC-GEMV beats 2-kernel cuBLASLt on
    # narrow router-width projections (32..256 outputs, M=17..48) while keeping
    # backend="torch" unpruned in TUNING.choices.
    if (
        sm121
        and _tc_eligible(query)
        and 32 <= query.out_features <= 256
        and query.in_features >= 2048
        and (query.out_features >= 128 or query.in_features >= 4096)
        and 17 <= query.max_rows <= 48
    ):
        tc_splits = _tc_split_k_candidates(query, device)
        return GemvConfig(backend="tc", split_k=_preferred_split(tc_splits, 4, 2, 1))
    # On high-SM SM120 GPUs (>=128 SMs), wide BF16 projections whose weights
    # exceed the 128 MiB L2 threshold remain bandwidth-bound in SIMT at M=1..2
    # while losing SIMT efficiency at higher decode batch sizes:
    # - For N >= 64640 at M=4..8, single-launch TC-GEMV (split_k=1) saturates
    #   DRAM with flat single-tile latency across M=4..8 and outperforms both
    #   SIMT and cuBLAS in cold-L2 measurements.
    # - For M=8 across qualifying wide outputs (N >= 8192) when not routed to
    #   TC-GEMV, cuBLAS outperforms SIMT across all measured vocab shapes.
    # TUNING.choices remains unchanged.
    if (
        _device_compute_capability(device) == (12, 0)
        and sm_count is not None
        and sm_count >= 128
        and query.out_features >= 8192
        and query.in_features >= 1024
        and weight_bytes > (128 << 20)
    ):
        if (
            4 <= query.max_rows <= 8
            and query.out_features >= 64640
            and _tc_eligible(query)
        ):
            return GemvConfig(backend="tc", split_k=1)
        if query.max_rows == 8 and _torch_eligible(query):
            return GemvConfig(backend="torch")
    if (
        _torch_eligible(query)
        and query.max_rows > 8
        and not tc_excludes_torch
        and not small_n_no_torch
    ):
        return GemvConfig(backend="torch")
    n_tiles = (query.out_features + 63) // 64
    minimum_mma_rows = 24 if n_tiles >= 64 else ((64 + n_tiles - 1) // n_tiles) * 32
    if (
        _mma_eligible(query)
        and _mma_preferred(query)
        and query.max_rows >= minimum_mma_rows
    ):
        return GemvConfig(backend="mma")
    rows_per_tile = 8
    if (
        query.source_dtype == query.weight_dtype == "bfloat16"
        and k5120_router
        and query.max_rows <= 8
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
    ):
        rows_per_tile = 2 if query.out_features == 32 else 4
    elif (
        sm121
        and query.source_dtype == query.weight_dtype == "bfloat16"
        and query.max_rows <= 8
        and query.source_contiguous
        and query.source_aligned
        and query.weight_contiguous
        and query.weight_aligned
        and (
            query.out_features <= 16
            or (17 <= query.out_features <= 128 and query.max_rows <= 3)
        )
    ):
        rows_per_tile = 1
    block_threads = 128
    if (
        rows_per_tile == 8
        and query.max_rows <= 8
        and query.in_features >= 1024
        and sm_count is not None
        and sm_count <= 64
        and query.out_features // 8 >= sm_count
        and (
            query.out_features >= 16384
            or (
                sm121
                and query.output_dtype == "bfloat16"
                and 6 <= query.max_rows <= 8
                and 1024 <= query.out_features <= 4096
                and weight_bytes >= (8 << 20)
            )
        )
    ):
        block_threads = 256
    return GemvConfig(
        backend="simt", rows_per_tile=rows_per_tile, block_threads=block_threads
    )


def _tc_split_k_candidates(query, device=None):
    from ._tensor_core import (
        TC_SMALL_K,
        TC_SPLIT_K_VALUES,
        tc_chunk_k,
        tc_warp_contig_eligible,
    )

    if query.in_features == TC_SMALL_K:
        return (1,)
    sm_count = _device_sm_count(device)
    n_blocks = (query.out_features + 15) // 16
    chunks = query.in_features // tc_chunk_k(query.in_features)
    # Allow up to 4*SM CTAs (floor 64 for small green-context partitions) on
    # <=64-SM GPUs so 40/44/48-SM SM121 variants and green contexts scale
    # split-K occupancy cleanly without oversubscribing SMs.
    max_ctas = 1024 if sm_count is None or sm_count > 64 else max(64, 4 * sm_count)
    cands = []
    min_single_wave_blocks = min(32, sm_count) if sm_count is not None else 32
    if n_blocks >= min_single_wave_blocks:
        cands.append(1)
    min_ctas = (
        16 if n_blocks < 8 else (min(32, sm_count) if sm_count is not None else 32)
    )
    if n_blocks <= 256:
        for sk in TC_SPLIT_K_VALUES:
            if sk == 1:
                continue
            if chunks % sk == 0 and min_ctas <= n_blocks * sk <= max_ctas:
                cands.append(sk)
    sm121_dev = _device_compute_capability(device) == (12, 1)
    if (
        (
            _sm121_medium_m_wide_tc_split2_searchable(query, sm121_dev)
            or _sm121_wide_lm_tc_split2(query, sm121_dev)
        )
        and chunks % 2 == 0
        and 2 not in cands
    ):
        cands.append(2)
    if (
        tc_warp_contig_eligible(query.out_features, query.in_features)
        and 1 not in cands
    ):
        cands.append(1)
    if not cands:
        cands.append(1)
    return tuple(cands)


def _validate_query(query, device):
    validate_query(query)


def validate_config(query, config, device):
    from b12x._lib.utils.dsmem import SM120_DSMEM_CLUSTER_SIZES
    from ._tensor_core import TC_SMALL_K, TC_SPLIT_K_VALUES, tc_chunk_k

    if not isinstance(config, GemvConfig):
        raise TypeError("projection config must be GemvConfig")
    if config.backend != "prefill" and config.prefill_tile is not None:
        raise ValueError("prefill_tile only configures prefill projection")
    if config.backend != "prefill" and config.prefill_evict_b is not None:
        raise ValueError("prefill_evict_b only configures prefill projection")
    if config.backend != "tc" and config.tc_gemv_dsmem is not None:
        raise ValueError("tc_gemv_dsmem only configures tensor-core projection")
    if config.backend in ("simt", "mixed_vector"):
        if config.backend == "mixed_vector" and not (
            query.source_dtype == "bfloat16" and query.weight_dtype == "float32"
        ):
            raise ValueError(
                "mixed vector projection requires BF16 source and FP32 weights"
            )
        if type(config.rows_per_tile) is not int or config.rows_per_tile not in (
            1,
            2,
            4,
            8,
        ):
            raise ValueError("SIMT projection rows_per_tile must be 1, 2, 4 or 8")
        if type(config.block_threads) is not int or config.block_threads not in (
            128,
            256,
        ):
            raise ValueError("SIMT projection block_threads must be 128 or 256")
        if config.split_k != 1:
            raise ValueError("split_k only configures tensor-core projection")
        return
    if config.rows_per_tile != 8:
        raise ValueError("rows_per_tile only configures SIMT projection")
    if config.block_threads != 128:
        raise ValueError("block_threads only configures SIMT projection")
    if config.backend == "tc":
        if not _tc_eligible(query):
            raise ValueError("projection backend 'tc' is ineligible for this query")
        if config.tc_gemv_dsmem is not None and type(config.tc_gemv_dsmem) is not bool:
            raise ValueError("tc_gemv_dsmem must be a boolean or None")
        if query.in_features == TC_SMALL_K:
            if type(config.split_k) is not int or config.split_k != 1:
                raise ValueError("invalid split_k for small-K16 tensor-core projection")
            if config.tc_gemv_dsmem is not None:
                raise ValueError("tc_gemv_dsmem requires split_k in (2, 4, 8)")
            return
        chunks = query.in_features // tc_chunk_k(query.in_features)
        if (
            type(config.split_k) is not int
            or config.split_k not in TC_SPLIT_K_VALUES
            or chunks % config.split_k != 0
        ):
            raise ValueError("invalid split_k for tensor-core projection")
        if (
            config.tc_gemv_dsmem is not None
            and config.split_k not in SM120_DSMEM_CLUSTER_SIZES
        ):
            raise ValueError("tc_gemv_dsmem requires split_k in (2, 4, 8)")
        return
    if config.split_k != 1:
        raise ValueError("split_k only configures tensor-core projection")
    if config.backend == "mma" and _mma_eligible(query):
        return
    if config.backend == "torch" and _torch_eligible(query):
        return
    if config.backend == "prefill" and _prefill_eligible(query):
        if (
            config.prefill_evict_b is not None
            and type(config.prefill_evict_b) is not bool
        ):
            raise ValueError("prefill_evict_b must be a boolean or None")
        if config.prefill_tile is not None and (
            config.prefill_tile not in _PREFILL_VALID_TILES
            or query.in_features % config.prefill_tile[2] != 0
        ):
            raise ValueError("invalid prefill_tile for BF16 prefill projection")
        if not _prefill_tile_fits_grid_y(query.out_features, config.prefill_tile):
            raise ValueError(
                f"BF16 prefill n_tiles exceeds CUDA grid.y limit {_CUDA_MAX_GRID_Y}"
            )
        return
    raise ValueError(
        f"projection backend {config.backend!r} is ineligible for this query"
    )


def _parameters(query, device):
    from b12x._lib.utils.dsmem import SM120_DSMEM_CLUSTER_SIZES

    backends = ["simt"]
    if query.source_dtype == "bfloat16" and query.weight_dtype == "float32":
        backends.append("mixed_vector")
    if _mma_eligible(query):
        backends.append("mma")
    tc_splits = (1,)
    if _tc_eligible(query):
        backends.append("tc")
        tc_splits = _tc_split_k_candidates(query, device)
    sm_count = _device_sm_count(device)
    cap = _device_compute_capability(device)
    sm121 = cap == (12, 1)
    sm120_plus = cap is not None and cap[0] >= 12
    prefill_large = (
        query.max_rows >= (9 if sm121 else 17)
        and query.out_features >= (1024 if sm121 else 8192)
        and query.in_features >= 1024
    )
    if prefill_large and query.in_features % 128 == 0:
        if sm121 and query.max_rows <= 16:
            candidate_prefill_tiles = (None, _PREFILL_TK128_TILES[0])
        else:
            candidate_prefill_tiles = (None, *_PREFILL_TK128_TILES)
    else:
        candidate_prefill_tiles = (None,)
    prefill_tiles = tuple(
        tile
        for tile in candidate_prefill_tiles
        if _prefill_tile_fits_grid_y(query.out_features, tile)
    )
    if _prefill_eligible(query) and prefill_tiles:
        backends.append("prefill")
    if _torch_eligible(query):
        backends.append("torch")
    split_values = tuple(dict.fromkeys((1, *tc_splits)))
    dsmem_env_disabled = _tc_dsmem_env_disabled()
    dsmem_splits_present = (
        sm120_plus
        and sm_count is not None
        and any(sk in SM120_DSMEM_CLUSTER_SIZES and sm_count >= sk for sk in tc_splits)
    )
    if not dsmem_splits_present:
        tc_dsmem_values = (None,)
    elif dsmem_env_disabled:
        tc_dsmem_values = (None, False)
    else:
        tc_dsmem_values = (None, False, True)

    def eligible(choice):
        if choice["backend"] in ("simt", "mixed_vector"):
            return choice["split_k"] == 1
        if choice["backend"] == "tc":
            if not (
                choice["rows_per_tile"] == 8
                and choice["block_threads"] == 128
                and choice["split_k"] in tc_splits
            ):
                return False
            if choice["tc_gemv_dsmem"] is not None:
                if choice["tc_gemv_dsmem"] is True and dsmem_env_disabled:
                    return False
                return (
                    sm120_plus
                    and sm_count is not None
                    and choice["split_k"] in SM120_DSMEM_CLUSTER_SIZES
                    and sm_count >= choice["split_k"]
                )
            return True
        return (
            choice["rows_per_tile"] == 8
            and choice["block_threads"] == 128
            and choice["split_k"] == 1
        )

    n_blocks = (query.out_features + 15) // 16
    weight_bytes = _weight_bytes(query)
    l2_bytes = bf16_prefill_l2_size_bytes(device)
    in_prefill_evict_band = (l2_bytes // 4) <= weight_bytes <= (2 * l2_bytes)
    prefill_evict_values = (
        (None, False, True) if (prefill_large and in_prefill_evict_band) else (None,)
    )
    min_dram_ctas = (
        96
        if (
            sm_count is not None
            and sm_count >= 96
            and weight_bytes >= (1 << 20)
            and any(n_blocks * sk >= 96 for sk in tc_splits if sk > 1)
        )
        else 0
    )

    sparse_wave2_max_ctas = (
        (sm_count * 5) // 4
        if (
            sm_count is not None
            and sm_count >= 128
            and any(min_dram_ctas <= n_blocks * sk <= sm_count for sk in tc_splits)
        )
        else 0
    )

    small_n_no_torch = _small_n_excludes_torch(query, weight_bytes, sm_count)
    wide_lm_no_torch = _wide_lm_head_excludes_torch(query, sm_count)
    small_m_tc_bounds = (
        weight_bytes <= (128 << 20)
        if (sm_count is not None and sm_count >= 128)
        else query.out_features <= 4096
    )
    smalln_prefer_tc = (
        sm_count is not None
        and sm_count >= 96
        and _tc_eligible(query)
        and 4 <= query.max_rows <= 8
        and query.in_features >= 4096
        and query.out_features <= 64
        and any(sk > 1 for sk in tc_splits)
    )
    sm121_wide_tc_split2 = _sm121_medium_m_wide_tc_split2_searchable(
        query, sm121
    ) or _sm121_wide_lm_tc_split2(query, sm121)
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": tuple(backends),
            "split_k": split_values,
            "prefill_tile": prefill_tiles or (None,),
            "prefill_evict_b": prefill_evict_values,
            "tc_gemv_dsmem": tc_dsmem_values,
        },
        predicates=(eligible,),
        efficiency_predicates=(
            lambda choice: (
                (choice["backend"] != "mma" or _mma_preferred(query))
                and (
                    choice["backend"] != "prefill"
                    or (
                        prefill_large
                        and (
                            (
                                choice["prefill_tile"] is not None
                                or weight_bytes < (32 << 20)
                            )
                            if (sm121 and query.in_features % 128 == 0)
                            else (
                                choice["prefill_tile"] is not None
                                if query.in_features % 128 == 0
                                else choice["prefill_tile"] is None
                            )
                        )
                        and (
                            choice["prefill_evict_b"] is None
                            if not (sm121 and in_prefill_evict_band)
                            else choice["prefill_evict_b"]
                            != bf16_prefill_default_evict_b(
                                query.out_features,
                                query.in_features,
                                prefill_tile=choice["prefill_tile"],
                                device=device,
                            )
                        )
                    )
                )
                and (
                    choice["backend"] != "tc"
                    or choice["tc_gemv_dsmem"] is None
                    or (
                        choice["tc_gemv_dsmem"] is False
                        and _tc_dsmem_default_race_eligible(
                            query, choice["split_k"], sm121, sm_count
                        )
                    )
                )
                and not (smalln_prefer_tc and choice["backend"] == "simt")
                and not (
                    choice["backend"] == "torch"
                    and (
                        (
                            _tc_eligible(query)
                            and query.max_rows <= 16
                            and small_m_tc_bounds
                            and not _sm121_medium_m_torch_preferred(
                                query, sm121, weight_bytes
                            )
                        )
                        or small_n_no_torch
                        or wide_lm_no_torch
                    )
                )
                and not (
                    choice["backend"] == "tc"
                    and n_blocks >= 96
                    and choice["split_k"] > 1
                    and not (sm121_wide_tc_split2 and choice["split_k"] == 2)
                )
                and not (
                    choice["backend"] == "tc"
                    and choice["split_k"] > 1
                    and min_dram_ctas > 0
                    and n_blocks * choice["split_k"] < min_dram_ctas
                )
                and not (
                    choice["backend"] == "tc"
                    and sparse_wave2_max_ctas > 0
                    and sm_count < n_blocks * choice["split_k"] < sparse_wave2_max_ctas
                    and not (sm121_wide_tc_split2 and choice["split_k"] == 2)
                )
                and not (
                    choice["backend"] == "mixed_vector"
                    and query.max_rows <= 8
                    and weight_bytes > (16 << 20)
                    and choice["rows_per_tile"] < min(8, query.max_rows)
                )
            ),
        ),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bf16_gemv",
    query_schema_version=24,
    config_schema_version=26,
    query_fields=frozenset(field.name for field in fields(GemvQuery)),
    config_fields=frozenset(field.name for field in fields(GemvConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: GemvConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="backend", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="rows_per_tile", values=(1, 2, 4, 8), binding=ParameterBinding.COMPILE
        ),
        Knob(name="block_threads", values=(128, 256), binding=ParameterBinding.COMPILE),
        Knob(
            name="split_k",
            values=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 28, 40, 56, 80),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="prefill_tile",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "prefill"}),
        ),
        Knob(
            name="prefill_evict_b",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "prefill"}),
        ),
        Knob(
            name="tc_gemv_dsmem",
            values=(None,),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tc"}),
        ),
    ),
    candidate_contract_version=40,
    parameters=_parameters,
    materialize=lambda query, device, choice: GemvConfig(**dict(choice)),
)
