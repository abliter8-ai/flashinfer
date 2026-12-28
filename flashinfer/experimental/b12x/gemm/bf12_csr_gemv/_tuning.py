"""Configuration contract for BF12 + CSR GEMV preparation."""

from __future__ import annotations

from dataclasses import dataclass, field

from b12x.preparation import (
    DeviceIdentity,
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

from ._weight import (
    BF12_CHUNK_K,
    BF12_MAX_K,
    BF12_MAX_N,
    BF12_MAX_STATIC_SMEM_BYTES,
    BF12_MAX_WARPS_PER_CTA,
    BF12_TILE_N,
    MAX_SINGLE_LAUNCH_M as _MAX_SINGLE_LAUNCH_M,
    _normalize_exp_lut,
    _require_exact_int,
    effective_schedule as _effective_schedule,
    schedule_smem_bytes as _schedule_smem_bytes,
    select_schedule as _default_schedule,
)

_VALID_OUTPUT_DTYPES = frozenset(("bfloat16", "float32"))
_WARPS_PER_N_VALUES: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
_N_GROUPS_VALUES: tuple[int, ...] = (1, 2, 3, 4, 6, 8)
_SMEM_M_TILES_VALUES: tuple[int, ...] = (1, 2, 4)
_MAX_DEFAULT_CANDIDATES = 8


@dataclass(frozen=True, kw_only=True)
class BF12CSRGemvQuery:
    max_rows: int
    in_features: int
    out_features: int
    output_dtype: str = "bfloat16"
    exp_lut: tuple[int, ...] | None = None
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_rows", _require_exact_int("max_rows", self.max_rows)
        )
        object.__setattr__(
            self, "in_features", _require_exact_int("in_features", self.in_features)
        )
        object.__setattr__(
            self, "out_features", _require_exact_int("out_features", self.out_features)
        )
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )
        if self.exp_lut is not None:
            object.__setattr__(self, "exp_lut", _normalize_exp_lut(self.exp_lut))


@dataclass(frozen=True, kw_only=True)
class BF12CSRGemvConfig:
    warps_per_n: int
    n_groups: int
    smem_m_tiles: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "BF12CSRGemvConfig":
        expected = {"warps_per_n", "n_groups", "smem_m_tiles"}
        if set(payload) != expected:
            raise ValueError(
                "BF12 + CSR GEMV configs require warps_per_n, n_groups, and smem_m_tiles"
            )
        return cls(
            warps_per_n=_require_exact_int("warps_per_n", payload["warps_per_n"]),
            n_groups=_require_exact_int("n_groups", payload["n_groups"]),
            smem_m_tiles=_require_exact_int("smem_m_tiles", payload["smem_m_tiles"]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "warps_per_n": self.warps_per_n,
            "n_groups": self.n_groups,
            "smem_m_tiles": self.smem_m_tiles,
        }


def _encode_query(query: BF12CSRGemvQuery) -> dict[str, object]:
    return {
        name: getattr(query, name) for name in BF12CSRGemvQuery.__dataclass_fields__
    }


def _device_sm_count(device: DeviceIdentity | None) -> int | None:
    raw = None if device is None else getattr(device, "sm_count", None)
    return raw if type(raw) is int and raw > 0 else None


def _default_config(
    query: BF12CSRGemvQuery,
    _device: DeviceIdentity | None,
) -> BF12CSRGemvConfig:
    wpn, ng, smt = _default_schedule(query.max_rows)
    return BF12CSRGemvConfig(
        warps_per_n=wpn,
        n_groups=ng,
        smem_m_tiles=smt,
    )


def _validate_query(
    query: BF12CSRGemvQuery,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(query, BF12CSRGemvQuery):
        raise TypeError("query must be BF12CSRGemvQuery")
    max_rows = _require_exact_int("max_rows", query.max_rows)
    in_features = _require_exact_int("in_features", query.in_features)
    out_features = _require_exact_int("out_features", query.out_features)
    if query.output_dtype not in _VALID_OUTPUT_DTYPES:
        raise ValueError(
            f"BF12 + CSR GEMV output_dtype must be bfloat16 or float32, got {query.output_dtype!r}"
        )
    if not 0 < max_rows < (1 << 31):
        raise ValueError("max_rows must be positive and fit Int32")
    if (
        out_features <= 0
        or out_features % BF12_TILE_N != 0
        or out_features > BF12_MAX_N
    ):
        raise ValueError(
            f"out_features must be positive, divisible by {BF12_TILE_N}, "
            f"and <= {BF12_MAX_N}, got {out_features}"
        )
    if in_features <= 0 or in_features % BF12_CHUNK_K != 0 or in_features > BF12_MAX_K:
        raise ValueError(
            f"in_features must be positive, divisible by {BF12_CHUNK_K}, "
            f"and <= {BF12_MAX_K}, got {in_features}"
        )
    if query.exp_lut is not None:
        _normalize_exp_lut(query.exp_lut)


def _is_legal_tuple(
    query: BF12CSRGemvQuery,
    warps_per_n: int,
    n_groups: int,
    smem_m_tiles: int,
) -> bool:
    if warps_per_n <= 0 or n_groups <= 0 or smem_m_tiles <= 0:
        return False
    if warps_per_n * n_groups > BF12_MAX_WARPS_PER_CTA:
        return False
    smem_bytes = _schedule_smem_bytes(
        query.max_rows, query.in_features, warps_per_n, n_groups, smem_m_tiles
    )
    return smem_bytes <= BF12_MAX_STATIC_SMEM_BYTES


def _validate_config(
    query: BF12CSRGemvQuery,
    config: BF12CSRGemvConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, BF12CSRGemvConfig):
        raise TypeError("config must be BF12CSRGemvConfig")
    warps_per_n = _require_exact_int("warps_per_n", config.warps_per_n)
    n_groups = _require_exact_int("n_groups", config.n_groups)
    smem_m_tiles = _require_exact_int("smem_m_tiles", config.smem_m_tiles)
    if warps_per_n <= 0 or n_groups <= 0 or smem_m_tiles <= 0:
        raise ValueError("BF12 + CSR GEMV config parameters must be positive")
    if warps_per_n * n_groups > BF12_MAX_WARPS_PER_CTA:
        raise ValueError(f"warps_per_n * n_groups must be <= {BF12_MAX_WARPS_PER_CTA}")
    smem_bytes = _schedule_smem_bytes(
        query.max_rows,
        query.in_features,
        warps_per_n,
        n_groups,
        smem_m_tiles,
    )
    if smem_bytes > BF12_MAX_STATIC_SMEM_BYTES:
        raise ValueError(
            f"BF12 + CSR GEMV config requires {smem_bytes} bytes of static SMEM, "
            f"exceeding {BF12_MAX_STATIC_SMEM_BYTES}"
        )


def _equivalence_key(
    query: BF12CSRGemvQuery,
    _device: DeviceIdentity | None,
    config: BF12CSRGemvConfig,
) -> tuple[int, int, int]:
    """Identify configs that compile to the identical clamped kernel schedule."""
    return _effective_schedule(
        query.max_rows,
        query.in_features,
        config.warps_per_n,
        config.n_groups,
        config.smem_m_tiles,
    )


def _ordered_values(default_value: int, domain: tuple[int, ...]) -> tuple[int, ...]:
    return (default_value, *(value for value in domain if value != default_value))


def _ranked_wpns(chunks: int, pool: tuple[int, ...]) -> tuple[int, ...]:
    """Rank candidate ``warps_per_n`` values by K-chunk load balance."""
    eligible = [w for w in pool if w <= chunks]
    if not eligible:
        eligible = list(pool)

    def _score(item: tuple[int, int]) -> tuple[float, int]:
        idx, w = item
        eff_w = min(w, chunks)
        iters = (chunks + eff_w - 1) // eff_w
        efficiency = chunks / (eff_w * iters)
        return (-efficiency, idx)

    return tuple(w for _, w in sorted(enumerate(eligible), key=_score))


def _default_candidate_effective_keys(
    query: BF12CSRGemvQuery,
    device: DeviceIdentity | None,
) -> frozenset[tuple[int, int, int]]:
    """Build a compact SM- and geometry-aware default-effort candidate set."""
    capped_rows = min(query.max_rows, _MAX_SINGLE_LAUNCH_M)
    max_m_tiles = (capped_rows + 7) // 8
    chunks = query.in_features // BF12_CHUNK_K
    n_tiles = query.out_features // BF12_TILE_N
    sms = _device_sm_count(device)

    selected: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()

    def _fits_wave(n_groups: int) -> bool:
        if n_groups == 1:
            return True
        if n_tiles < n_groups:
            return False
        if sms is None:
            return True
        grid_x = (n_tiles + n_groups - 1) // n_groups
        return grid_x >= sms

    def _add(wpn: int, ng: int, smt: int) -> bool:
        if len(selected) >= _MAX_DEFAULT_CANDIDATES:
            return False
        if (
            wpn not in _WARPS_PER_N_VALUES
            or ng not in _N_GROUPS_VALUES
            or smt not in _SMEM_M_TILES_VALUES
        ):
            return False
        if not _is_legal_tuple(query, wpn, ng, smt):
            return False
        eff = _effective_schedule(query.max_rows, query.in_features, wpn, ng, smt)
        if eff in seen:
            return False
        seen.add(eff)
        selected.append(eff)
        return True

    def _add_ranked(
        ng: int,
        pool: tuple[int, ...],
        smt: int,
        limit: int,
    ) -> None:
        added = 0
        for wpn in _ranked_wpns(chunks, pool):
            if added >= limit or len(selected) >= _MAX_DEFAULT_CANDIDATES:
                break
            if _add(wpn, ng, smt):
                added += 1

    default_wpn, default_ng, default_smt = _default_schedule(query.max_rows)
    _add(default_wpn, default_ng, default_smt)

    if capped_rows <= 16:
        smt = min(2, max_m_tiles)
        _add_ranked(1, (8, 16, 12, 4, 32, 6), smt, limit=2)
        if _fits_wave(2):
            _add_ranked(2, (8, 4, 12, 16, 6, 2), smt, limit=2)
        if _fits_wave(4):
            _add_ranked(4, (4, 8, 2, 6, 3), smt, limit=2)
        if _fits_wave(8):
            _add_ranked(8, (4, 2, 1), smt, limit=1)
        if len(selected) < 6:
            _add_ranked(1, (32, 16, 12, 8, 6, 4, 2, 1), smt, limit=6 - len(selected))
        if len(selected) < 6 and n_tiles >= 2:
            _add_ranked(2, (8, 4, 6, 2), smt, limit=6 - len(selected))
    elif capped_rows <= 32:
        _add_ranked(1, (16, 12, 4, 6), 2, limit=1)
        _add_ranked(1, (12, 4, 6, 16), 4, limit=1)
        if _fits_wave(2):
            _add_ranked(2, (8, 4, 6, 12, 2), 4, limit=2)
        if _fits_wave(4):
            _add_ranked(4, (4, 2, 6, 3), 4, limit=2)
            _add(4, 4, 2)
        if _fits_wave(8):
            _add(1, 8, 1)
        elif _fits_wave(6):
            _add(1, 6, 1)
        if len(selected) < 6:
            _add_ranked(1, (16, 12, 6, 4, 2, 1), 4, limit=6 - len(selected))
            if n_tiles >= 2:
                _add_ranked(2, (8, 4, 2), 4, limit=6 - len(selected))
    elif capped_rows <= 64:
        if _fits_wave(4) or n_tiles >= 4:
            _add_ranked(4, (4, 2, 6, 3), 2, limit=1)
            _add(2, 4, 4)
        if _fits_wave(2) or not _fits_wave(4):
            _add_ranked(2, (4, 8, 6, 2), 4, limit=2)
        if not _fits_wave(4):
            _add_ranked(1, (8, 4, 12, 6), 4, limit=2)
        if _fits_wave(6):
            _add(1, 6, 1)
            _add(2, 6, 2)
        if _fits_wave(8):
            _add(1, 8, 1)
            _add(2, 8, 2)
        if len(selected) < 6:
            _add(4, 2, 4)
            _add(8, 1, 4)
            _add(4, 1, 4)
            _add(1, 4, 1)
    elif capped_rows <= 96:
        _add(2, 4, 4)
        _add(4, 4, 2)
        if _fits_wave(2) or not _fits_wave(4):
            _add(4, 2, 4)
            _add(2, 2, 4)
        if not _fits_wave(4):
            _add(4, 1, 4)
            _add(8, 1, 4)
        if _fits_wave(6):
            _add(1, 6, 1)
            _add(2, 6, 2)
        if _fits_wave(8):
            _add(1, 8, 1)
            _add(2, 8, 2)
        if len(selected) < 6:
            _add(1, 4, 1)
            _add(1, 2, 1)
    else:
        if _fits_wave(4) or n_tiles >= 4:
            _add(1, 4, 1)
        if _fits_wave(8):
            _add(1, 8, 1)
        if _fits_wave(2) or not _fits_wave(4):
            _add(1, 2, 1)
        if not _fits_wave(2):
            _add(1, 1, 1)
        if _fits_wave(4) or n_tiles >= 4:
            _add(2, 4, 2)
            _add(2, 4, 4)
        if _fits_wave(6):
            _add(2, 6, 2)
        if _fits_wave(2) or not _fits_wave(4):
            _add(4, 2, 2)
            _add(2, 2, 4)
        if not _fits_wave(2):
            _add(4, 1, 4)

    return frozenset(selected)


def _tuning_parameters(query: BF12CSRGemvQuery, device: DeviceIdentity | None):
    default_wpn, default_ng, default_smt = _default_schedule(query.max_rows)
    default_effective_keys = _default_candidate_effective_keys(query, device)

    def _is_legal_schedule(choice) -> bool:
        return _is_legal_tuple(
            query,
            choice["warps_per_n"],
            choice["n_groups"],
            choice["smem_m_tiles"],
        )

    def _is_efficient(choice) -> bool:
        eff = _effective_schedule(
            query.max_rows,
            query.in_features,
            choice["warps_per_n"],
            choice["n_groups"],
            choice["smem_m_tiles"],
        )
        return eff in default_effective_keys

    # Place default_config's knob values first so CandidateIterator visits
    # default_config first and retains it under equivalence_key deduplication
    # across both DEFAULT and AUDIT efforts, guaranteeing default <= audit.
    values = {
        "warps_per_n": _ordered_values(default_wpn, _WARPS_PER_N_VALUES),
        "n_groups": _ordered_values(default_ng, _N_GROUPS_VALUES),
        "smem_m_tiles": _ordered_values(default_smt, _SMEM_M_TILES_VALUES),
    }

    return ParameterSpace.create(
        TUNING.knobs,
        values=values,
        predicates=(_is_legal_schedule,),
        efficiency_predicates=(_is_efficient,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bf12_csr_gemv",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=frozenset(BF12CSRGemvQuery.__dataclass_fields__),
    config_fields=frozenset(BF12CSRGemvConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=BF12CSRGemvConfig.to_dict,
    decode_config=BF12CSRGemvConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    equivalence_key=_equivalence_key,
    candidate_contract_version=2,
    knobs=(
        Knob(
            name="warps_per_n",
            values=_WARPS_PER_N_VALUES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="n_groups",
            values=_N_GROUPS_VALUES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="smem_m_tiles",
            values=_SMEM_M_TILES_VALUES,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
)

__all__ = [
    "BF12CSRGemvConfig",
    "BF12CSRGemvQuery",
    "TUNING",
]
