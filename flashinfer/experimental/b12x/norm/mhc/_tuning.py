"""Complete per-invocation mHC defaults and legal projection choices."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.preparation._efficiency import AutotuneEffort
from b12x.preparation.tuning import (
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)

_MHC_L2_SIZE_BYTES = 96 << 20
_MHC_SM121_L2_SIZE_BYTES = 24 << 20
_MHC_MULT = 4
_MIXES = 24
_DECODE_SPLIT_THREADS = 256
# Off-effort fallback only. The native/TF32 crossover is measured by the race
# at default and audit effort, so this single-part constant never decides a
# tuned plan; it exists for `effort=off`, which runs no race at all.
_TF32_MIN_TOKENS = 52
_LONG_M_TOKENS = 384
_LAGGED_TMA_MIN_TOKENS = 256
# Measured SM121 (GB10, 48 SMs) fused-TF32 thresholds across H in {4096, 5120, 7168}.
_SM121_FUSED_RACE_MIN_TOKENS = 4
_SM121_FUSED_MIN_TOKENS = 8
_SM121_FUSED_WAVE_MIN_K_SPLITS = 4


@dataclass(frozen=True, kw_only=True)
class MhcQuery:
    dtype: str
    max_tokens: int
    hidden_size: int
    split_k: int
    operation: str
    has_norm_weight: bool = False
    norm_weight_dtype: str = "bfloat16"
    has_fn_bf16: bool = False
    collapse_weighted: bool = False
    # V4.1 feeds the coefficients predicted by one sublayer into the next.
    # This changes both the producer and finalizer ABI; it is not a runtime
    # optional operand on an ordinary MHC execution.
    lagged_mix: bool = False
    expanded_residual: bool = False
    bf16x2_eligible: bool = True
    output_mode: str = "provided"
    rms_eps: float = 1.0e-6
    hc_eps: float = 1.0e-6
    sinkhorn_iters: int = 20
    norm_eps: float = 0.0
    block_k: int = 256
    block_h: int = 512
    smem_limit: int = 0
    controls: FrozenMapping = FrozenMapping()
    codegen: FrozenMapping = FrozenMapping()


@dataclass(frozen=True, kw_only=True)
class MhcConfig:
    backend: str
    projection_tile_m: int
    projection_tile_n: int
    projection_tile_k: int
    projection_num_stages: int
    projection_num_m_warps: int
    projection_num_n_warps: int
    projection_k_splits: int
    lagged_prepare: bool = False
    partials_per_cta: int = 4
    fused_res_cs_store: int = -1

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "MhcConfig":
        expected = frozenset(cls.__dataclass_fields__)
        keys = frozenset(payload)
        if not (expected - {"fused_res_cs_store"} <= keys <= expected):
            raise ValueError(f"mHC config fields must be {sorted(expected)}")
        return cls(
            backend=str(payload["backend"]),
            projection_tile_m=int(payload["projection_tile_m"]),
            projection_tile_n=int(payload["projection_tile_n"]),
            projection_tile_k=int(payload["projection_tile_k"]),
            projection_num_stages=int(payload["projection_num_stages"]),
            projection_num_m_warps=int(payload["projection_num_m_warps"]),
            projection_num_n_warps=int(payload["projection_num_n_warps"]),
            projection_k_splits=int(payload["projection_k_splits"]),
            lagged_prepare=payload["lagged_prepare"],
            partials_per_cta=int(payload["partials_per_cta"]),
            fused_res_cs_store=int(payload.get("fused_res_cs_store", -1)),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "projection_tile_m": self.projection_tile_m,
            "projection_tile_n": self.projection_tile_n,
            "projection_tile_k": self.projection_tile_k,
            "projection_num_stages": self.projection_num_stages,
            "projection_num_m_warps": self.projection_num_m_warps,
            "projection_num_n_warps": self.projection_num_n_warps,
            "projection_k_splits": self.projection_k_splits,
            "lagged_prepare": self.lagged_prepare,
            "partials_per_cta": self.partials_per_cta,
            "fused_res_cs_store": self.fused_res_cs_store,
        }


def _tf32_config(
    *,
    backend: str = "tf32_tma",
    tile_m: int,
    tile_n: int,
    tile_k: int,
    num_stages: int,
    num_m_warps: int,
    num_n_warps: int,
    k_splits: int,
) -> MhcConfig:
    return MhcConfig(
        backend=backend,
        projection_tile_m=tile_m,
        projection_tile_n=tile_n,
        projection_tile_k=tile_k,
        projection_num_stages=num_stages,
        projection_num_m_warps=num_m_warps,
        projection_num_n_warps=num_n_warps,
        projection_k_splits=k_splits,
    )


def _enough_split_work(query, splits):
    """Long M keeps at least 2048 K columns per split."""
    return query.max_tokens < 2048 or _MHC_MULT * query.hidden_size // splits >= 2048


def _grid_filling_splits(query, device, *, m_warps, tile_n, tile_k):
    """Largest legal K split whose grid fits the resident SMs."""
    if device is None:
        return 1
    total_k = _MHC_MULT * query.hidden_size
    sms = device.sm_count
    m_tiles = (query.max_tokens + 16 * m_warps - 1) // (16 * m_warps)
    n_tiles = (_MIXES + tile_n - 1) // tile_n
    legal = [
        splits
        for splits in range(1, max(2, query.split_k))
        if (total_k // tile_k) % splits == 0 and _enough_split_work(query, splits)
    ]
    fitting = [splits for splits in legal if m_tiles * n_tiles * splits <= sms]
    return max(fitting) if fitting else min(legal)


def _projection_default_config(
    query: MhcQuery,
    device: DeviceIdentity | None,
) -> MhcConfig:
    tokens = int(query.max_tokens)
    eligible = _tf32_eligible(query)
    pin = _tf32_pin(query)
    tf32 = eligible and (
        pin is True
        or (
            pin is None
            and not _native_decode_pinned(query, device)
            and tokens >= _TF32_MIN_TOKENS
        )
    )
    if not tf32:
        return _tf32_config(
            backend="native",
            tile_m=16,
            tile_n=8,
            tile_k=256,
            num_stages=1,
            num_m_warps=1,
            num_n_warps=1,
            k_splits=1,
        )
    # Short M splits the N tile across two warps over 16- or 32-row M tiles;
    # long M keeps one N warp over whole-quad M tiles covering every mix. Both
    # keep three TMA stages in flight and fill the SMs through the K split.
    if tokens < _LONG_M_TOKENS:
        m_warps = 1 if tokens <= 64 else 2
        tile_n, n_warps, tile_k = 16, 2, 128
    else:
        m_warps = 4 if tokens < 2048 else 8
        tile_n, n_warps, tile_k = _MIXES, 1, 64
    return _tf32_config(
        tile_m=16 * m_warps,
        tile_n=tile_n,
        tile_k=tile_k,
        num_stages=3,
        num_m_warps=m_warps,
        num_n_warps=n_warps,
        k_splits=_grid_filling_splits(
            query, device, m_warps=m_warps, tile_n=tile_n, tile_k=tile_k
        ),
    )


def _tf32_eligible(query):
    return (
        query.has_norm_weight
        and query.hidden_size in (4096, 5120, 7168)
        and (
            query.operation == "post_pre"
            or (
                query.operation == "pre"
                and query.expanded_residual
                and query.lagged_mix
            )
        )
    )


def _gram_proj_eligible(query: MhcQuery) -> bool:
    return _tf32_eligible(query) and query.hidden_size % 64 == 0


def _gram_proj_config(tile_m: int = 16, k_splits: int = 1) -> MhcConfig:
    tile_m = int(tile_m)
    k_splits = int(k_splits)
    if tile_m not in (16, 32, 64):
        raise ValueError(
            f"tf32_gram_proj requires tile_m in (16, 32, 64), got {tile_m}"
        )
    if k_splits not in (1, 2):
        raise ValueError(f"tf32_gram_proj requires k_splits in (1, 2), got {k_splits}")
    return MhcConfig(
        backend="tf32_gram_proj",
        projection_tile_m=tile_m,
        projection_tile_n=24,
        projection_tile_k=32,
        projection_num_stages=4,
        projection_num_m_warps=tile_m // 16,
        projection_num_n_warps=3,
        projection_k_splits=k_splits,
    )


def _is_sm121(device: DeviceIdentity | None) -> bool:
    return getattr(device, "compute_capability", None) == (12, 1)


def _device_sm_count(device: DeviceIdentity | None) -> int | None:
    raw = None if device is None else getattr(device, "sm_count", None)
    return raw if type(raw) is int and raw > 0 else None


def _sm121_fused_g4_k_splits(total_steps: int) -> tuple[int, ...]:
    """Return legal k_splits >= 4 that keep steps_per_split divisible by 4 (g_steps=4)."""
    if total_steps % 4 != 0:
        return ()
    g4_units = total_steps // 4
    return tuple(
        ks
        for ks in range(_SM121_FUSED_WAVE_MIN_K_SPLITS, g4_units + 1)
        if g4_units % ks == 0
    )


def _sm121_fused_default_config(
    query: MhcQuery,
    device: DeviceIdentity | None,
) -> MhcConfig:
    total_steps = query.hidden_size // 32
    g4_splits = _sm121_fused_g4_k_splits(total_steps)
    sms = _device_sm_count(device) or 0
    if sms > 0 and g4_splits and query.max_tokens < 1024:
        m_tiles = (query.max_tokens + 63) // 64
        budget = sms // m_tiles
        fitting = [ks for ks in g4_splits if ks <= budget]
        if fitting:
            return _fused_config(query, tile_m=64, k_splits=max(fitting), device=device)
    fallback_ks = 8 if total_steps % 8 == 0 else total_steps
    return _fused_config(query, tile_m=64, k_splits=fallback_ks, device=device)


def _default_config(query, device):
    if (
        _fused_eligible(query)
        and _tf32_pin(query) is None
        and not _native_decode_pinned(query, device)
    ):
        if _is_sm121(device):
            if query.lagged_mix or query.max_tokens >= _SM121_FUSED_MIN_TOKENS:
                return _sm121_fused_default_config(query, device)
        else:
            if query.lagged_mix and (
                not _tf32_eligible(query)
                or query.max_tokens < _LAGGED_TMA_MIN_TOKENS
                or (query.max_tokens >= 1024 and mhc_wave_align_enabled(query, device))
            ):
                tile_m = 64 if query.max_tokens >= 1024 else 16
                return _fused_config(query, tile_m=tile_m)
            if not query.lagged_mix and query.max_tokens >= _TF32_MIN_TOKENS:
                tile_m = (
                    64
                    if query.max_tokens >= 256
                    else 32
                    if query.max_tokens >= 128
                    else 16
                )
                return _fused_config(query, tile_m=tile_m)
    config = _projection_default_config(query, device)
    threshold = int(query.controls.get("B12X_MHC_PREFILL_MIN_TOKENS", "96"))
    prepared = query.lagged_mix and config.backend == "native"
    if query.operation == "pre":
        prepared = prepared and query.max_tokens < threshold
    else:
        prepared = prepared and (
            not query.has_norm_weight or query.max_tokens < threshold
        )
        if _native_decode_pinned(query, device) or _has_sm121_default_decode_splits(
            query, device
        ):
            prepared = False
    partials = 4
    if prepared:
        raw = query.controls.get("B12X_MHC_PARTIALS_PER_CTA")
        if raw not in (None, ""):
            partials = int(raw)
        elif (
            query.operation == "pre"
            and device is not None
            and device.compute_capability == (12, 1)
            and query.hidden_size == 4096
        ):
            partials = (
                25 if query.max_tokens >= 8 else 9 if query.max_tokens >= 4 else 4
            )
    return replace(config, lagged_prepare=prepared, partials_per_cta=partials)


def _encode(query: MhcQuery) -> dict[str, object]:
    return {name: getattr(query, name) for name in query.__dataclass_fields__}


def _validate(
    query: MhcQuery,
    config: MhcConfig,
    device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, MhcConfig):
        raise TypeError("config must be MhcConfig")
    if any(
        type(getattr(config, field)) is not int
        for field in config.__dataclass_fields__
        if field not in ("backend", "lagged_prepare")
    ):
        raise TypeError("projection geometry fields must be integers")
    if config.backend not in {"native", "tf32_tma", "tf32_fused", "tf32_gram_proj"}:
        raise ValueError(f"unsupported mHC backend {config.backend!r}")
    if type(config.lagged_prepare) is not bool:
        raise TypeError("lagged_prepare must be a boolean")
    if config.lagged_prepare and (not query.lagged_mix or config.backend != "native"):
        raise ValueError("lagged preparation requires the native lagged route")
    if not 1 <= config.partials_per_cta <= 25:
        raise ValueError("partials_per_cta must be in [1, 25]")
    if not config.lagged_prepare and config.partials_per_cta != 4:
        raise ValueError("partial grouping requires the fused lagged producer")
    if config.fused_res_cs_store not in (-1, 0, 1):
        raise ValueError("fused_res_cs_store must be in (-1, 0, 1)")
    if config.backend != "tf32_fused" and config.fused_res_cs_store != -1:
        raise ValueError("fused_res_cs_store only applies to the tf32_fused backend")
    if config.backend == "tf32_gram_proj":
        if not _gram_proj_eligible(query):
            raise ValueError(
                "tf32_gram_proj requires post_pre or expanded lagged pre mHC "
                "with norm and hidden_size % 64 == 0"
            )
        if (
            config.projection_tile_m not in (16, 32, 64)
            or config.projection_k_splits not in (1, 2)
            or config
            != _gram_proj_config(config.projection_tile_m, config.projection_k_splits)
        ):
            raise ValueError(
                "tf32_gram_proj requires its canonical register-lean TMA-pipelined "
                "fused Gram+Proj geometry (tile_m in {16, 32, 64}, k_splits in {1, 2})"
            )
        return
    if config.backend == "tf32_fused":
        total_steps = query.hidden_size // 32
        if (
            config.projection_tile_m not in (16, 32, 64)
            or config.projection_k_splits <= 0
            or not _fused_k_splits_legal(
                total_steps,
                config.projection_k_splits,
                config.projection_tile_m,
                device=device,
            )
            or config
            != _fused_config(
                query,
                config.projection_tile_m,
                config.projection_k_splits,
                config.fused_res_cs_store,
            )
        ):
            raise ValueError(
                "fused TF32 requires its declared row-tile projection geometry"
            )
        if query.hidden_size % 512:
            raise ValueError("fused TF32 requires hidden size divisible by 512")
        if not _fused_eligible(query):
            raise ValueError("fused TF32 requires post_pre or expanded pre mHC")
        return
    if config.backend == "native":
        if config.lagged_prepare and _native_decode_pinned(query, device):
            raise ValueError(
                "explicit MHC decode controls require lagged_prepare=False"
            )
        return
    if not _tf32_eligible(query):
        raise ValueError(
            "TF32 requires post-pre with norm or expanded lagged pre with norm"
        )
    if config.projection_num_stages not in range(1, 9):
        raise ValueError("projection_num_stages must be in [1, 8]")
    if config.projection_num_m_warps <= 0 or config.projection_num_n_warps <= 0:
        raise ValueError("projection warp counts must be positive")
    if config.projection_tile_m != 16 * config.projection_num_m_warps:
        raise ValueError("projection_tile_m must equal 16 * projection_num_m_warps")
    if config.projection_tile_n <= 0 or config.projection_tile_n % 8:
        raise ValueError("projection_tile_n must be a positive multiple of 8")
    if config.projection_tile_n == 48:
        raise ValueError("TF32 TMA shared-memory layout cannot slice tile_n=48")
    n_mma_tiles = config.projection_tile_n // 8
    if n_mma_tiles % config.projection_num_n_warps:
        raise ValueError("projection_num_n_warps must divide projection_tile_n / 8")
    total_k = _MHC_MULT * query.hidden_size
    if config.projection_tile_k <= 0 or config.projection_tile_k % 8:
        raise ValueError("projection_tile_k must be a positive multiple of 8")
    if config.projection_tile_k < 32:
        raise ValueError(
            "TF32 TMA projection requires at least 32 FP32 weights per row"
        )
    if total_k % config.projection_tile_k:
        raise ValueError("projection_tile_k must divide the flattened hidden width")
    k_tiles = total_k // config.projection_tile_k
    if config.projection_k_splits <= 0 or k_tiles % config.projection_k_splits:
        raise ValueError("projection_k_splits must divide the projection K tiles")
    if config.projection_k_splits >= query.split_k:
        raise ValueError("projection_k_splits must be smaller than scratch split_k")
    compute_warps = config.projection_num_m_warps * config.projection_num_n_warps
    if (compute_warps + 1) * 32 > 1_024:
        raise ValueError("projection geometry exceeds the CUDA thread-block limit")


def _fused_eligible(query):
    return query.operation == "post_pre" or (
        query.operation == "pre" and query.expanded_residual
    )


def mhc_wave_align_enabled(query: MhcQuery | None = None, device=None) -> bool:
    """Return True when prefill fused mHC races wave-aligned k_splits on >=128-SM GPUs."""
    if query is not None and query.max_tokens < 1024:
        return False
    sms = None if device is None else getattr(device, "sm_count", None)
    if sms is not None and int(sms) < 128:
        return False
    return True


def _wave_aligned_k_splits(
    query: MhcQuery,
    sm_count: int | None = None,
    *,
    min_ks: int = 8,
    max_ks: int = 17,
    min_tokens: int = 1024,
    waves_grid: tuple[int, ...] = (1, 2, 3, 4),
) -> tuple[int, ...]:
    """Compute SM-relative wave-aligned non-uniform k_splits for tile_m=64 prefill.

    For 188 SMs at H=5120 (total_steps=160, g_steps=4 -> 40 macro units):
      - M=1024 (16 M-tiles): ks=11 -> 176 CTAs (0.94 waves)
      - M=2048 (32 M-tiles): ks=11 (352=1.87w), ks=17 (544=2.89w)
      - M=2560 (40 M-tiles): ks=9  (360=1.91w), ks=14 (560=2.98w)
      - M=3072 (48 M-tiles): ks=11 (528=2.81w), ks=15 (720=3.83w)
    """
    total_steps = query.hidden_size // 32
    if query.max_tokens < min_tokens or total_steps % 4 != 0:
        return ()
    if type(sm_count) is not int or sm_count <= 0:
        return ()
    limit = min(int(max_ks), total_steps // 4)
    if limit < min_ks:
        return ()
    m_tiles = (query.max_tokens + 63) // 64
    found: set[int] = set()
    for waves in waves_grid:
        ks = (waves * sm_count) // m_tiles
        if min_ks <= ks <= limit:
            found.add(ks)
    return tuple(sorted(found))


def mhc_l2_size_bytes(device: DeviceIdentity | object | None = None) -> int:
    """Return the L2 cache byte threshold for fused mHC streaming ``.cs`` stores.

    SM121 (GB10, 24 MiB L2) uses 24 MiB; SM120, SM103, and unspecified devices
    keep the 96 MiB threshold.
    """
    if device is None:
        return _MHC_L2_SIZE_BYTES
    identity = getattr(device, "identity", None)
    if isinstance(identity, DeviceIdentity):
        device = identity
    if isinstance(device, DeviceIdentity):
        return _MHC_SM121_L2_SIZE_BYTES if _is_sm121(device) else _MHC_L2_SIZE_BYTES
    capability = getattr(device, "compute_capability", None)
    if capability is not None:
        return _MHC_SM121_L2_SIZE_BYTES if capability == (12, 1) else _MHC_L2_SIZE_BYTES
    from b12x._lib.intrinsics.arch import get_sm_version
    from b12x._lib.utils.pdl import _normalize_cuda_ordinal

    try:
        ordinal = _normalize_cuda_ordinal(device)
    except (RuntimeError, TypeError, ValueError):
        return _MHC_L2_SIZE_BYTES
    if ordinal is None:
        return _MHC_L2_SIZE_BYTES
    try:
        sm = get_sm_version(ordinal)
    except (RuntimeError, TypeError, ValueError):
        return _MHC_L2_SIZE_BYTES
    return _MHC_SM121_L2_SIZE_BYTES if sm == 121 else _MHC_L2_SIZE_BYTES


def _fused_residual_bytes(query: MhcQuery) -> int:
    return int(query.max_tokens) * _MHC_MULT * int(query.hidden_size) * 2


def _fused_res_cs_store_in_sm121_race_band(
    query: MhcQuery,
    device: DeviceIdentity | None,
) -> bool:
    """Return True when SM121 lagged prefill residual bytes lie in [L2/2, 4*L2]."""
    if not _is_sm121(device) or not query.lagged_mix:
        return False
    l2_bytes = mhc_l2_size_bytes(device)
    residual_bytes = _fused_residual_bytes(query)
    return (l2_bytes // 2) <= residual_bytes <= (4 * l2_bytes)


def _fused_res_cs_store_candidates(
    query: MhcQuery,
    device: DeviceIdentity | None = None,
) -> tuple[int, ...]:
    """Return default-effort fused_res_cs_store knob values (-1=auto, 0=off, 1=on).

    The first element defines `_fused_config(..., res_cs_store=None)`:
    - On SM121 (24 MiB L2), `-1` (auto, enabling `.cs` once
      `residual_bytes > 24 MiB`) stays first so `default_config` is unchanged
      under `autotune_effort="off"`. For lagged prefill in the `[12 MiB, 96 MiB]`
      L2 crossover band, the opposite explicit policy (`1` when auto is `.wb`,
      `0` when auto is `.cs`) is paired with `-1` so `autotune_effort="default"`
      races both `.wb` and `.cs` without duplicate trials.
    - On non-SM121 devices (96 MiB threshold), `T >= 1024` with
      `residual_bytes <= 96 MiB` races `(0, 1)` (default `0`), and otherwise
      returns `(-1,)`.
    """
    l2_bytes = mhc_l2_size_bytes(device)
    residual_bytes = _fused_residual_bytes(query)
    if _is_sm121(device):
        if query.lagged_mix and (l2_bytes // 2) <= residual_bytes <= (4 * l2_bytes):
            return (-1, 0 if residual_bytes > l2_bytes else 1)
        return (-1,)
    if query.max_tokens >= 1024 and residual_bytes <= l2_bytes:
        return (0, 1)
    return (-1,)


def _fused_k_splits_legal(
    total_steps: int,
    k_splits: int,
    tile_m: int,
    *,
    device: DeviceIdentity | None = None,
) -> bool:
    del tile_m, device
    if k_splits <= 0 or k_splits > total_steps:
        return False
    if total_steps % k_splits == 0:
        return True
    # Non-uniform k_splits when macro units (g_steps=4) cover every split.
    if total_steps % 4 == 0 and k_splits <= total_steps // 4:
        return True
    return False


def _fused_k_splits_legal_values(total_steps: int) -> tuple[int, ...]:
    """Return every legal fused TF32 k_splits value in [1, total_steps]."""
    return tuple(
        ks
        for ks in range(1, total_steps + 1)
        if _fused_k_splits_legal(total_steps, ks, 64)
    )


def _fused_k_splits_candidates(query, device=None):
    total_steps = query.hidden_size // 32
    if _is_sm121(device):
        sms = _device_sm_count(device)
        if query.max_tokens < 1024:
            g4_splits = _sm121_fused_g4_k_splits(total_steps)
            pool = (8, 10, 16, 20)
            extra = _wave_aligned_k_splits(
                query,
                sms,
                min_ks=1,
                max_ks=total_steps // 4,
                min_tokens=128,
                waves_grid=(1, 2),
            )
            cands = tuple(
                sorted(
                    {ks for ks in pool if total_steps % ks == 0}.union(g4_splits).union(
                        extra
                    )
                )
            )
            return (*cands, total_steps) if cands else (total_steps,)
        # At M >= 1024 on SM121, race SM-relative 1..4 wave k_splits plus
        # bounded uniform g_steps=4 divisors <= 20 (avoiding ks=40/80 scratch
        # thrash on 24 MiB L2) while retaining the M >= 1024 default fallback.
        m_tiles = (query.max_tokens + 63) // 64
        fallback_ks = 8 if total_steps % 8 == 0 else total_steps
        wave = _wave_aligned_k_splits(
            query,
            sms,
            min_ks=1,
            max_ks=20,
            min_tokens=1024,
            waves_grid=(1, 2, 3, 4),
        )
        if sms is not None:
            lo = max(1, sms // m_tiles)
            hi = max(
                fallback_ks if fallback_ks <= 20 else 8,
                min(20, (4 * sms) // m_tiles),
            )
            uniform = {
                ks for ks in _sm121_fused_g4_k_splits(total_steps) if lo <= ks <= hi
            }
        else:
            uniform = {ks for ks in (8, 10, 16, 20) if total_steps % ks == 0}
        cands = tuple(sorted(uniform.union(wave).union({fallback_ks})))
        return cands if cands else (total_steps,)
    if query.max_tokens < 512:
        return (total_steps,)
    # At M >= 1024 on >=128-SM GPUs, cap k_splits <= 20 so hot-L2 Stage 1 never picks ks=40/80
    # (12.8-25.6 MB partial scratch that thrashes cold L2 and inflates scratch).
    if query.max_tokens >= 1024 and mhc_wave_align_enabled(query, device):
        pool = (8, 10, 16, 20)
    else:
        pool = (8, 10, 16, 20, 40, 80)
    cands = tuple(ks for ks in pool if total_steps % ks == 0)
    extra_non_sm121: list[int] = []
    if query.max_tokens >= 1024 and mhc_wave_align_enabled(query, device):
        sms = _device_sm_count(device)
        extra_non_sm121.extend(_wave_aligned_k_splits(query, sm_count=sms))
    if query.max_tokens >= 1024 and total_steps == 160:
        extra_non_sm121.append(15)
    if extra_non_sm121:
        cands = tuple(sorted(set(cands).union(extra_non_sm121)))
    if query.max_tokens < 1024:
        return (*cands, total_steps) if cands else (total_steps,)
    return cands if cands else (total_steps,)


def _fused_config(query, tile_m=16, k_splits=None, res_cs_store=None, device=None):
    total_steps = query.hidden_size // 32
    if query.max_tokens >= 1024 and total_steps % 10 == 0:
        default_ks = 10
    elif query.max_tokens >= 1024:
        default_ks = 16
    else:
        default_ks = total_steps
    resolved_splits = default_ks if k_splits is None else int(k_splits)
    resolved_cs = (
        _fused_res_cs_store_candidates(query, device)[0]
        if res_cs_store is None
        else int(res_cs_store)
    )
    return MhcConfig(
        backend="tf32_fused",
        projection_tile_m=tile_m,
        projection_tile_n=24,
        projection_tile_k=128,
        projection_num_stages=2 if resolved_splits < total_steps else 1,
        projection_num_m_warps=tile_m // 16,
        projection_num_n_warps=3,
        projection_k_splits=resolved_splits,
        fused_res_cs_store=resolved_cs,
    )


def _tf32_pin(query):
    value = query.controls.get("B12X_MHC_PREFILL_TF32_MMA")
    if value is None:
        value = query.controls.get("B12X_MHC_PREFILL_BF16_MMA")
    return None if value is None else value != "0"


def _has_sm121_default_decode_splits(
    query: MhcQuery, device: DeviceIdentity | None
) -> bool:
    return _is_sm121(device) and query.hidden_size == 4096 and query.max_tokens >= 8


def _parse_int_control(raw, message: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(message)
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(message) from exc
    raise ValueError(message)


def _parse_decode_splits(controls: FrozenMapping, hidden_size: int) -> int | None:
    raw = controls.get("B12X_MHC_DECODE_SPLITS")
    if raw in (None, ""):
        return None
    message = (
        "decode source splits must be 0 or divide hidden size with "
        "256-aligned slices in [1, 32]"
    )
    splits = _parse_int_control(raw, message)
    if splits == 0:
        return 0
    if (
        splits < 0
        or splits > 32
        or hidden_size % splits != 0
        or (hidden_size // splits) % _DECODE_SPLIT_THREADS != 0
    ):
        raise ValueError(message)
    return splits


def _parse_decode_tile_n(controls: FrozenMapping) -> int | None:
    raw = controls.get("B12X_MHC_DECODE_TILE_N")
    if raw in (None, ""):
        return None
    tile_n = _parse_int_control(raw, "decode tile_n must divide 24")
    if tile_n <= 0 or _MIXES % tile_n:
        raise ValueError("decode tile_n must divide 24")
    return tile_n


def _default_decode_finalize_groups(
    hidden_size: int, threads: int, max_tokens: int
) -> int:
    if threads == 128 and max_tokens >= 10:
        for groups in (8, 4, 2, 1):
            if hidden_size % (2 * threads * groups) == 0:
                return groups
    return 1


def _resolve_decode_finalize_geometry(
    controls: FrozenMapping,
    *,
    hidden_size: int,
    max_tokens: int,
    has_norm_weight: bool,
    capability: tuple[int, int] | None,
) -> tuple[int, int]:
    raw_threads = controls.get("B12X_MHC_DECODE_FINALIZE_THREADS")
    if raw_threads not in (None, ""):
        threads = _parse_int_control(
            raw_threads,
            "finalizer threads must evenly vectorize hidden size",
        )
    elif capability == (12, 1) and hidden_size == 4096:
        threads = (
            128
            if max_tokens >= 16
            else 512
            if max_tokens >= 13
            else 128
            if max_tokens >= 10
            else 512
            if max_tokens >= 8
            else 0
        )
    else:
        threads = 0
    if threads and (
        threads <= 0 or threads > 1024 or threads % 32 or hidden_size % (2 * threads)
    ):
        raise ValueError("finalizer threads must evenly vectorize hidden size")
    if threads and has_norm_weight and threads < 64:
        raise ValueError("normalized single-CTA finalizer requires at least 64 threads")
    raw_groups = controls.get("B12X_MHC_DECODE_FINALIZE_CTAS")
    if not threads:
        if raw_groups not in (None, ""):
            groups = _parse_int_control(
                raw_groups, "finalizer CTA groups must be a positive integer"
            )
            if groups <= 0:
                raise ValueError("finalizer CTA groups must be a positive integer")
        return 0, 1
    if raw_groups not in (None, ""):
        groups = _parse_int_control(
            raw_groups, "finalizer CTA groups must be a positive integer"
        )
        if groups <= 0:
            raise ValueError("finalizer CTA groups must be a positive integer")
        if hidden_size % (2 * threads * groups) != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by "
                f"2 * finalizer threads * groups={2 * threads * groups}"
            )
        return threads, groups
    return threads, _default_decode_finalize_groups(hidden_size, threads, max_tokens)


def _native_decode_pinned(query: MhcQuery, device: DeviceIdentity | None) -> bool:
    """Return True when explicit decode controls apply to the native decode route.

    Explicit TF32 pins (`B12X_MHC_PREFILL_TF32_MMA` or `B12X_MHC_PREFILL_BF16_MMA`
    set to a nonzero value) take precedence on TF32-eligible queries; whenever the
    native backend is selected, active decode controls require
    `lagged_prepare=False` and lower to the native decode kernel.
    """
    if query.operation != "post_pre":
        return False
    if query.controls.get("B12X_MHC_DECODE_SPLITS") not in (None, ""):
        return True
    return query.controls.get("B12X_MHC_DECODE_TILE_N") not in (
        None,
        "",
    ) and _has_sm121_default_decode_splits(query, device)


def _validate_query(query, device):
    if not isinstance(query, MhcQuery):
        raise TypeError("query must be MhcQuery")
    _autotune_effort(query)
    if query.operation not in ("pre", "post", "post_pre", "collapse"):
        raise ValueError("unknown mHC operation")
    if query.dtype != "bfloat16":
        raise ValueError("mHC requires bfloat16 state")
    if any(
        type(value) is not int or value <= 0
        for value in (
            query.max_tokens,
            query.hidden_size,
            query.split_k,
            query.block_k,
            query.block_h,
        )
    ):
        raise ValueError("mHC dimensions must be positive integers")
    hidden_sizes = (4096, 5120, 7168)
    if query.hidden_size not in hidden_sizes:
        raise ValueError(f"{query.operation} supports hidden sizes {hidden_sizes}")
    if query.operation in ("pre", "post_pre"):
        if (
            4 * query.hidden_size % query.block_k
            or query.split_k != 4 * query.hidden_size // query.block_k
            or query.block_k != 256
            or query.block_h != 512
        ):
            raise ValueError("mHC requires the production fused Gram geometry")
        if type(query.sinkhorn_iters) is not int or query.sinkhorn_iters != 20:
            raise ValueError("mHC production kernels require 20 Sinkhorn iterations")
        if query.rms_eps not in (1.0e-20, 1.0e-6, 1.0e-5) or query.hc_eps != 1.0e-6:
            raise ValueError(
                "mHC epsilon values differ from the production numerical contract"
            )
    if query.has_norm_weight and (
        not math.isfinite(query.norm_eps)
        or query.norm_eps < 0
        or query.norm_weight_dtype not in ("bfloat16", "float32")
    ):
        raise ValueError(
            "normalization requires BF16/FP32 weights and nonnegative epsilon"
        )
    if query.output_mode not in ("functional", "provided"):
        raise ValueError("unknown mHC output form")
    if any(
        type(value) is not bool
        for value in (
            query.has_norm_weight,
            query.has_fn_bf16,
            query.collapse_weighted,
            query.bf16x2_eligible,
            query.lagged_mix,
            query.expanded_residual,
        )
    ):
        raise TypeError("operand-presence and layout flags must be boolean")
    if query.expanded_residual and query.operation != "pre":
        raise ValueError("expanded pre layout only applies to the pre operation")
    if query.lagged_mix and query.operation not in ("pre", "post_pre"):
        raise ValueError("lagged MHC supports only pre and post_pre operations")
    _parse_decode_tile_n(query.controls)
    if query.operation == "post_pre":
        splits = _parse_decode_splits(query.controls, query.hidden_size)
        raw_bf16x2 = query.controls.get("B12X_MHC_DECODE_BF16X2")
        if (
            splits is not None
            and splits > 0
            and raw_bf16x2 not in (None, "", "0")
            and query.bf16x2_eligible
            and (query.hidden_size // splits) % (2 * _DECODE_SPLIT_THREADS) != 0
        ):
            raise ValueError(
                "decode bf16x2 requires hidden_size/source_splits divisible by 512"
            )
    if query.operation in ("pre", "post_pre") and not query.lagged_mix:
        _resolve_decode_finalize_geometry(
            query.controls,
            hidden_size=query.hidden_size,
            max_tokens=query.max_tokens,
            has_norm_weight=query.has_norm_weight,
            capability=None if device is None else device.compute_capability,
        )


def _autotune_effort(query: MhcQuery) -> AutotuneEffort:
    value = query.controls.get("B12X_AUTOTUNE_EFFORT")
    return AutotuneEffort.DEFAULT if value is None else AutotuneEffort(value)


def _tuning_parameters(query: MhcQuery, device: DeviceIdentity | None):
    operation = query.operation
    total_k = _MHC_MULT * query.hidden_size
    tf32 = _tf32_eligible(query)
    pin = _tf32_pin(query)
    decode_pin = _native_decode_pinned(query, device)
    gram_proj_ok = _gram_proj_eligible(query)
    if _fused_eligible(query) and pin is None and not decode_pin:
        if query.lagged_mix:
            backends = ("tf32_fused",)
            if tf32 and query.max_tokens >= _LAGGED_TMA_MIN_TOKENS:
                backends += ("tf32_tma",)
                if gram_proj_ok:
                    backends += ("tf32_gram_proj",)
        elif query.max_tokens >= _TF32_MIN_TOKENS:
            backends = (
                ("native", "tf32_tma", "tf32_fused")
                if tf32
                else ("native", "tf32_fused")
            )
            if gram_proj_ok:
                backends += ("tf32_gram_proj",)
        elif _is_sm121(device) and query.max_tokens >= _SM121_FUSED_RACE_MIN_TOKENS:
            backends = (
                ("native", "tf32_tma", "tf32_fused")
                if tf32
                else ("native", "tf32_fused")
            )
        else:
            backends = ("native", "tf32_tma") if tf32 else ("native",)
    else:
        backends = ("native", "tf32_tma") if tf32 else ("native",)
        if tf32 and gram_proj_ok and query.max_tokens >= _TF32_MIN_TOKENS:
            backends += ("tf32_gram_proj",)
        if tf32 and pin is not None:
            if pin:
                backends = (
                    ("tf32_tma", "tf32_gram_proj")
                    if gram_proj_ok and query.max_tokens >= _TF32_MIN_TOKENS
                    else ("tf32_tma",)
                )
            else:
                backends = ("native",)
        elif decode_pin:
            backends = ("native",)
    total_steps = query.hidden_size // 32
    partials = query.controls.get("B12X_MHC_PARTIALS_PER_CTA")
    default_fused_k_splits = frozenset(_fused_k_splits_candidates(query, device))
    default_res_cs_candidates = _fused_res_cs_store_candidates(query, device)
    default_fused_res_cs = frozenset(default_res_cs_candidates)
    sm121_cs_race_band = _fused_res_cs_store_in_sm121_race_band(query, device)
    # Place the default-effort representative first so CandidateIterator
    # equivalence_key deduplication keeps default_config and preserves
    # default_cfgs < audit_cfgs while still exposing {-1, 0, 1} in space.knobs.
    res_cs_values = (0, 1, -1) if default_res_cs_candidates[0] == 0 else (-1, 0, 1)
    values = {
        "backend": backends,
        "fused_tile_m": (16, 32, 64),
        "fused_k_splits": _fused_k_splits_legal_values(total_steps),
        "fused_res_cs_store": res_cs_values,
        "lagged_prepare": (
            (False, True) if (query.lagged_mix and not decode_pin) else (False,)
        ),
        "partials_per_cta": (int(partials),)
        if partials not in (None, "")
        else (4, 9, 13, 25),
        "projection_tile_k": tuple(
            k for k in (8, 16, 32, 64, 128, 256) if total_k % k == 0
        ),
        "projection_k_splits": tuple(
            splits
            for splits in range(1, max(2, query.split_k))
            if total_k % splits == 0
        ),
    }

    def fused_tile_m_policy(p):
        # Default-effort M-tile pruning for tf32_fused; audit lifts this predicate
        # to explore all legal (16, 32, 64) M tiles.
        if p["backend"] != "tf32_fused":
            return True
        if _is_sm121(device):
            return query.max_tokens < 1024 or p["fused_tile_m"] == 64
        if query.max_tokens < 128:
            return p["fused_tile_m"] == 16
        if query.max_tokens < 256:
            return p["fused_tile_m"] in (16, 32)
        if query.max_tokens >= 1024 and mhc_wave_align_enabled(query, device):
            return p["fused_tile_m"] == 64
        return True

    def fused_k_splits_policy(p):
        # Default-effort SM-relative k_splits subset; audit lifts this predicate
        # to explore every legal k_splits value in [1, total_steps].
        if p["backend"] != "tf32_fused":
            return True
        return p["fused_k_splits"] in default_fused_k_splits

    def fused_res_cs_store_policy(p):
        # Default-effort .cs/.wb store policy racing; audit lifts this predicate
        # to explore (-1, 0, 1) across all fused configurations.
        if p["backend"] != "tf32_fused":
            return True
        if _is_sm121(device):
            if (
                sm121_cs_race_band
                and p["fused_tile_m"] == 64
                and p["fused_k_splits"] < total_steps
            ):
                return p["fused_res_cs_store"] in default_fused_res_cs
            return p["fused_res_cs_store"] == -1
        return p["fused_res_cs_store"] in default_fused_res_cs

    fused_efficiency_predicates = (
        fused_tile_m_policy,
        fused_k_splits_policy,
        fused_res_cs_store_policy,
    )

    if "tf32_tma" not in backends:
        return ParameterSpace.create(
            TUNING.knobs,
            values=values,
            efficiency_predicates=fused_efficiency_predicates,
            autotune_effort=_autotune_effort(query),
        )

    from ._kernels import MHCPrefillTf32ProjectTmaKernel

    smem_limit = query.smem_limit
    if type(smem_limit) is not int or smem_limit <= 0:
        raise ValueError(
            "TF32 preparation requires the declared device's shared-memory limit"
        )
    alignment = MHCPrefillTf32ProjectTmaKernel.buffer_align_bytes
    n_cover = 1 << (_MIXES - 1).bit_length()

    def shared_bytes(p):
        # Both TMA stage buffers and the barrier prefix are independently aligned.
        return sum(
            ((size + alignment - 1) // alignment) * alignment
            for size in (
                16 * p["projection_num_stages"],
                32
                * p["projection_num_m_warps"]
                * p["projection_tile_k"]
                * p["projection_num_stages"],
                4
                * p["projection_tile_n"]
                * p["projection_tile_k"]
                * p["projection_num_stages"],
            )
        )

    m_warp_values = next(
        knob.values for knob in TUNING.knobs if knob.name == "projection_num_m_warps"
    )

    def compact_m_grid(p):
        if p["backend"] != "tf32_tma":
            return True
        warps = p["projection_num_m_warps"]
        grid = (query.max_tokens + 16 * warps - 1) // (16 * warps)
        return not any(
            smaller < warps
            and (query.max_tokens + 16 * smaller - 1) // (16 * smaller) == grid
            for smaller in m_warp_values
        )

    sms = _device_sm_count(device)

    def resident_grid(p):
        # Winning grids fill at least 40% of the SMs unless no legal K split
        # for the tile reaches that, and a K split never extends the grid
        # past one wave.
        if p["backend"] != "tf32_tma" or sms is None:
            return True
        tile_m = 16 * p["projection_num_m_warps"]
        grid = (
            ((query.max_tokens + tile_m - 1) // tile_m)
            * ((_MIXES + p["projection_tile_n"] - 1) // p["projection_tile_n"])
            * p["projection_k_splits"]
        )
        splits = p["projection_k_splits"]
        k_tiles = total_k // p["projection_tile_k"]
        largest = max(
            candidate
            for candidate in values["projection_k_splits"]
            if k_tiles % candidate == 0 and _enough_split_work(query, candidate)
        )
        filled = 2 * sms <= 5 * grid or splits == largest
        return filled and (splits == 1 or grid <= sms)

    def warp_layout(p):
        # Short M splits the N tile one MMA tile per warp; long M keeps one N
        # warp and draws its parallelism from M warps.
        if p["backend"] != "tf32_tma":
            return True
        if query.max_tokens >= _LONG_M_TOKENS:
            return p["projection_num_n_warps"] == 1
        return p["projection_num_n_warps"] == p["projection_tile_n"] // 8

    def tile_shape(p):
        # Short M favors small M tiles and N tiles without padding; long M
        # favors M tiles of whole warp quads and one N tile covering all mixes.
        if p["backend"] != "tf32_tma":
            return True
        m_warps = p["projection_num_m_warps"]
        if query.max_tokens >= _LONG_M_TOKENS:
            return m_warps % 4 == 0 and p["projection_tile_n"] >= _MIXES
        return m_warps <= 4 and p["projection_tile_n"] <= _MIXES

    def pipeline(p):
        # Overlap TMA with at least two stages; short M keeps more K columns
        # in flight per CTA because it has fewer M tiles to spread them over.
        if p["backend"] != "tf32_tma":
            return True
        stages = p["projection_num_stages"]
        buffered = stages * p["projection_tile_k"]
        floor = 128 if query.max_tokens >= _LONG_M_TOKENS else 192
        return p["projection_tile_k"] >= 64 and stages >= 2 and floor <= buffered <= 512

    def prefill_split_work(p):
        return p["backend"] != "tf32_tma" or _enough_split_work(
            query, p["projection_k_splits"]
        )

    def lagged_prefill_fused(p):
        # On prefill M >= 1024, single-pass tf32_fused beats 3-kernel tf32_tma
        # under cold L2, enables FusedFinalizeMxfp8, and uses less scratch.
        if (
            query.lagged_mix
            and pin is None
            and query.max_tokens >= 1024
            and (mhc_wave_align_enabled(query, device) or _is_sm121(device))
        ):
            return p["backend"] == "tf32_fused"
        return True

    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        autotune_effort=_autotune_effort(query),
        predicates=(
            # TMA alignment, complete MMA tiles, CTA limits and scratch bounds.
            lambda p: p["backend"] != "tf32_tma" or p["projection_tile_k"] >= 32,
            # CuTe aborts when slicing the FP32 swizzled layout with 48 rows.
            lambda p: p["backend"] != "tf32_tma" or p["projection_tile_n"] != 48,
            lambda p: (
                p["backend"] != "tf32_tma"
                or (p["projection_num_m_warps"] * p["projection_num_n_warps"] + 1) * 32
                <= 1024
            ),
            lambda p: (
                p["backend"] != "tf32_tma"
                or p["projection_tile_n"] % (8 * p["projection_num_n_warps"]) == 0
            ),
            lambda p: (
                p["backend"] != "tf32_tma"
                or (total_k // p["projection_tile_k"]) % p["projection_k_splits"] == 0
            ),
            lambda p: p["backend"] != "tf32_tma" or shared_bytes(p) <= smem_limit,
            # Larger M tiles with the same grid only add padding and storage.
            compact_m_grid,
            # Keep exact and power-of-two N coverage and avoid wholly masked warps.
            lambda p: p["backend"] != "tf32_tma" or p["projection_tile_n"] <= n_cover,
            lambda p: (
                p["backend"] != "tf32_tma"
                or p["projection_num_n_warps"]
                <= min(p["projection_tile_n"], _MIXES) // 8
            ),
            # More stages than iterations cannot buffer additional work.
            lambda p: (
                p["backend"] != "tf32_tma"
                or p["projection_num_stages"]
                <= total_k // (p["projection_tile_k"] * p["projection_k_splits"])
            ),
        ),
        # Scheduling, warp layout and pipeline guesses; the audit lifts them.
        # The native/TF32 crossover is deliberately not here: it is a measured
        # decision, and a token-count guess pruned the winning backend on
        # devices whose SM count differs from the reference part.
        efficiency_predicates=(
            lagged_prefill_fused,
            *fused_efficiency_predicates,
            resident_grid,
            warp_layout,
            tile_shape,
            pipeline,
            prefill_split_work,
        ),
    )


def _materialize_tuning(query, device, choice):
    if choice["backend"] == "tf32_gram_proj":
        return _gram_proj_config(
            choice["gram_proj_tile_m"], choice["gram_proj_k_splits"]
        )
    if choice["backend"] == "tf32_fused":
        return _fused_config(
            query,
            choice["fused_tile_m"],
            choice["fused_k_splits"],
            choice["fused_res_cs_store"],
            device=device,
        )
    values = dict(choice)
    values.pop("gram_proj_tile_m", None)
    values.pop("gram_proj_k_splits", None)
    values.pop("fused_tile_m", None)
    values.pop("fused_k_splits", None)
    values["fused_res_cs_store"] = -1
    # The production M tile is fixed by its MMA warp layout.
    values["projection_tile_m"] = 16 * values["projection_num_m_warps"]
    config = MhcConfig.from_config(FrozenMapping(values))
    return config


def _equivalence_key(
    query: MhcQuery,
    device: DeviceIdentity | None,
    config: MhcConfig,
) -> tuple[object, ...]:
    """Fold fused_res_cs_store assignments that lower to identical store policy."""
    if config.backend != "tf32_fused":
        return (
            config.backend,
            config.projection_tile_m,
            config.projection_tile_n,
            config.projection_tile_k,
            config.projection_num_stages,
            config.projection_num_m_warps,
            config.projection_num_n_warps,
            config.projection_k_splits,
            config.lagged_prepare,
            config.partials_per_cta,
            config.fused_res_cs_store,
        )
    total_steps = query.hidden_size // 32
    if config.projection_k_splits == total_steps or not query.lagged_mix:
        effective_cs: bool | None = None
    elif config.fused_res_cs_store < 0:
        effective_cs = _fused_residual_bytes(query) > mhc_l2_size_bytes(device)
    else:
        effective_cs = bool(config.fused_res_cs_store)
    return (
        config.backend,
        config.projection_tile_m,
        config.projection_k_splits,
        effective_cs,
    )


TUNING = TuningContract(
    component_id="norm.mhc",
    query_schema_version=23,
    config_schema_version=24,
    query_fields=frozenset(MhcQuery.__dataclass_fields__),
    config_fields=frozenset(MhcConfig.__dataclass_fields__),
    encode_query=_encode,
    encode_config=MhcConfig.to_dict,
    decode_config=MhcConfig.from_config,
    default_config=_default_config,
    validate_query=_validate_query,
    validate_config=_validate,
    candidate_contract_version=48,
    knobs=(
        Knob(
            name="backend",
            values=("native", "tf32_tma", "tf32_fused", "tf32_gram_proj"),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="gram_proj_tile_m",
            values=(16, 32, 64),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_gram_proj"}),
            otherwise=16,
        ),
        Knob(
            name="gram_proj_k_splits",
            values=(1, 2),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_gram_proj"}),
            otherwise=1,
        ),
        Knob(
            name="fused_tile_m",
            values=(16, 32, 64),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_fused"}),
            otherwise=16,
        ),
        Knob(
            name="fused_k_splits",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_fused"}),
            otherwise=16,
        ),
        Knob(
            name="fused_res_cs_store",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_fused"}),
            otherwise=-1,
        ),
        Knob(
            name="lagged_prepare",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "native"}),
            otherwise=False,
        ),
        Knob(
            name="partials_per_cta",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "native", "lagged_prepare": True}),
            otherwise=4,
        ),
        Knob(
            name="projection_tile_n",
            values=(8, 16, 24, 32, 48, 64),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_tma"}),
            otherwise=8,
        ),
        Knob(
            name="projection_tile_k",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_tma"}),
            otherwise=256,
        ),
        Knob(
            name="projection_num_stages",
            values=(1, 2, 3, 4),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_tma"}),
            otherwise=1,
        ),
        Knob(
            name="projection_num_m_warps",
            values=(1, 2, 3, 4, 6, 8, 12, 16),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_tma"}),
            otherwise=1,
        ),
        Knob(
            name="projection_num_n_warps",
            values=(1, 2, 3, 4),
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_tma"}),
            otherwise=1,
        ),
        Knob(
            name="projection_k_splits",
            values=None,
            binding=ParameterBinding.COMPILE,
            when=FrozenMapping({"backend": "tf32_tma"}),
            otherwise=1,
        ),
    ),
    equivalence_key=_equivalence_key,
    parameters=_tuning_parameters,
    materialize=_materialize_tuning,
)


__all__ = ["MhcConfig", "MhcQuery", "TUNING"]
