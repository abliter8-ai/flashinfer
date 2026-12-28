# SPDX-FileCopyrightText: Copyright (c) 2026 Antonio Fiumano (@repne, https://github.com/repne/isocast)
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Any-Slipper tuning contract and split/plane geometry for IsoCast v3."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort

HEAD_DIMS = (64, 128, 256)
MODES = ("ceiling", "accurate", "balanced", "fast")
M_FAR_MULTS = ("half", "default", "double")
REDUCE_BLOCK_SIZES = (32, 256)

PAGE_CELLS = 16
CELL_TOKENS = 32
PAGE_TOKENS = PAGE_CELLS * CELL_TOKENS  # 512 tokens per super-block page

# Frozen KERNEL_ABI.md v3 routing parameters per mode preset.
_V3_KAPPA_T2 = 2.0 * math.sqrt(2.0 * math.log(32.0))
_V3_MONO_ALPHA = 0.50
_V3_MONO_EPS_MULT = 2.0
_MODE_EPS: dict[str, float] = {
    "ceiling": 0.0,
    "accurate": 0.03,
    "balanced": 0.10,
    "fast": 0.20,
}

_M_FAR_SCALE: dict[str, tuple[int, int]] = {
    "half": (1, 2),
    "default": (1, 1),
    "double": (2, 1),
}

_MAX_M1_SPLITS = 384
_MAX_K_LOC = 64


def mode_routing_params(mode: str) -> tuple[float, float, float, float]:
    """Return ``(eps, kappa_t2, mono_alpha, mono_eps_mult)`` for a v3 preset."""
    if mode not in _MODE_EPS:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return (_MODE_EPS[mode], _V3_KAPPA_T2, _V3_MONO_ALPHA, _V3_MONO_EPS_MULT)


def plane_specs(
    num_pages: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    """Return the 6 contiguous 128 B-aligned SoA plane specs for ``PagedIsoCastPool``.

    Each element is ``(name, shape, dtype_name)`` where ``dim 0 == num_pages``
    and each page stores ``PAGE_CELLS == 16`` cells (``PAGE_TOKENS == 512``
    tokens), compatible directly with Helios opaque ``PAGED_KEY_VALUE`` regions.
    """
    if num_pages <= 0:
        raise ValueError(f"num_pages must be positive, got {num_pages}")
    if num_kv_heads <= 0:
        raise ValueError(f"num_kv_heads must be positive, got {num_kv_heads}")
    if head_dim not in HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {HEAD_DIMS}, got {head_dim}")
    p1_stride = 2 * head_dim + 8 * head_dim + 64 + 64
    return (
        ("plane_p1", (num_pages, num_kv_heads, PAGE_CELLS, p1_stride), "uint8"),
        ("cell_stats", (num_pages, num_kv_heads, PAGE_CELLS, 4), "float16"),
        ("plane_mo", (num_pages, num_kv_heads, PAGE_CELLS, head_dim), "bfloat16"),
        (
            "plane_v",
            (num_pages, num_kv_heads, PAGE_CELLS, head_dim // 16, 2, 32),
            "int32",
        ),
        ("s_V", (num_pages, num_kv_heads, PAGE_CELLS, 32), "float16"),
        (
            "plane_k_lsb",
            (num_pages, num_kv_heads, PAGE_CELLS, 2, head_dim // 32, 32),
            "int32",
        ),
    )


def bytes_per_page(num_kv_heads: int, head_dim: int) -> int:
    """Return exact packed bytes per 512-token super-block page across all 6 planes."""
    elem_sizes = {"uint8": 1, "float16": 2, "bfloat16": 2, "int32": 4}
    total = 0
    for _, shape, dt in plane_specs(1, num_kv_heads, head_dim):
        n = 1
        for dim in shape:
            n *= dim
        total += n * elem_sizes[dt]
    return total


def _device_sm_count(device) -> int | None:
    """Resolve SM count from DetectedDevice/DeviceIdentity or active CUDA device, else None."""
    if device is None:
        return None
    sm = getattr(device, "sm_count", None)
    if sm is None:
        ident = getattr(device, "identity", None)
        sm = getattr(ident, "sm_count", None) if ident is not None else None
    if sm is not None and int(sm) > 0:
        return int(sm)
    try:
        from b12x.preparation import get_active_sm_count

        sm = int(get_active_sm_count(device))
        if sm > 0:
            return sm
    except Exception:
        pass
    return None


@dataclass(frozen=True, kw_only=True)
class IsoCastQuery:
    """Geometry and contract for one prepared IsoCast v3 attention family."""

    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    max_batch: int
    max_pages_per_req: int
    max_exact_tokens: int
    mode: str = "balanced"
    paged: bool = True
    stride_m: int = 1
    return_lse: bool = False
    include_pack: bool = True
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def max_cells_per_req(self) -> int:
        return self.max_pages_per_req * PAGE_CELLS

    @property
    def max_bh(self) -> int:
        return self.max_batch * self.num_kv_heads


@dataclass(frozen=True, kw_only=True)
class IsoCastConfig:
    """Tunable launch and compile knobs for IsoCast v3 decode and packing."""

    m_far_mult: str = "default"
    decouple_exact: bool = False
    page_tiled: bool = False
    reduce_block_size: int = 32
    bisect_cap_1cta_sm: bool = False

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "IsoCastConfig":
        expected = {f.name for f in fields(cls)}
        if set(payload) != expected:
            raise ValueError(
                f"isocast config fields must be {sorted(expected)}, got {sorted(payload)}"
            )
        return cls(**dict(payload))

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_query(query: IsoCastQuery) -> None:
    if not isinstance(query, IsoCastQuery):
        raise TypeError("query must be IsoCastQuery")
    if query.head_dim not in HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {HEAD_DIMS}, got {query.head_dim}")
    if (
        query.num_kv_heads <= 0
        or query.num_q_heads <= 0
        or query.num_q_heads % query.num_kv_heads != 0
    ):
        raise ValueError("num_q_heads must be a positive multiple of num_kv_heads")
    if not (1 <= query.group_size <= 8):
        raise ValueError(
            f"IsoCast v3 requires 1 <= group_size <= 8, got {query.group_size}"
        )
    if query.max_batch <= 0:
        raise ValueError(f"max_batch must be positive, got {query.max_batch}")
    if query.max_pages_per_req <= 0:
        raise ValueError(
            f"max_pages_per_req must be positive, got {query.max_pages_per_req}"
        )
    if query.max_exact_tokens < 0:
        raise ValueError(
            f"max_exact_tokens must be nonnegative, got {query.max_exact_tokens}"
        )
    if query.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {query.mode!r}")
    if not isinstance(query.paged, bool):
        raise TypeError("paged must be bool")
    if not query.paged:
        raise ValueError(
            "b12x.attention.isocast currently requires paged=True (PagedIsoCastPool ABI)"
        )
    if not isinstance(query.return_lse, bool):
        raise TypeError("return_lse must be bool")
    if not isinstance(query.include_pack, bool):
        raise TypeError("include_pack must be bool")
    valid_strides = (1, query.head_dim // 64)
    if query.stride_m not in valid_strides:
        raise ValueError(
            f"stride_m must be one of {sorted(set(valid_strides))}, got {query.stride_m}"
        )


def _baseline_splits(
    bh: int,
    cells: int,
    t_ex: int,
    head_dim: int,
    num_sms: int,
) -> tuple[int, int, int, int, bool]:
    """Compute baseline ``(m1, m_far, ex_start_split, k_loc, decoupled)``."""
    sms = max(1, int(num_sms))
    bh_safe = max(1, int(bh))
    c_safe = max(1, int(cells))
    ctas_per_sm = 4 if head_dim == 256 else 5
    wave_ctas = sms * ctas_per_sm
    max_far = max(1, (c_safe + 3) // 4)
    min_far = 1 if bh_safe >= sms else (4 if bh_safe >= (sms * 2) // 3 else 8)
    m_far = min(max_far, max(min_far, wave_ctas // bh_safe))
    m_far = max(1, min(m_far, sms))

    if t_ex > 0:
        k_loc_want = min(_MAX_K_LOC, max(1, (t_ex + 7) // 8))
        budget_k = min(_MAX_M1_SPLITS - m_far, (wave_ctas // bh_safe) - m_far)
        if budget_k >= 1:
            k_loc_dec = min(k_loc_want, budget_k)
            return m_far + k_loc_dec, m_far, m_far, k_loc_dec, True
        k_loc_fb = (
            max(1, (t_ex + 7) // 8) if bh_safe <= 16 else max(1, (t_ex + 15) // 16)
        )
        k_loc = min(max(m_far, min(_MAX_K_LOC, wave_ctas // bh_safe)), k_loc_fb)
        k_loc = max(1, min(k_loc, _MAX_K_LOC))
        m1 = max(m_far, k_loc)
        return m1, m_far, m1 - k_loc, k_loc, False
    return m_far, m_far, m_far, 0, False


def resolve_splits(
    *,
    bh: int,
    cells: int,
    t_ex: int,
    head_dim: int,
    num_sms: int,
    config: IsoCastConfig,
) -> tuple[int, int, int, int]:
    """Resolve concrete Pass-1 ``(m1, m_far, ex_start_split, k_loc)`` for ``config``."""
    sms = max(1, int(num_sms))
    bh_safe = max(1, int(bh))
    c_safe = max(1, int(cells))
    _, base_far, _, base_kloc, _ = _baseline_splits(
        bh_safe, c_safe, t_ex, head_dim, sms
    )
    num, den = _M_FAR_SCALE[config.m_far_mult]
    max_far = max(1, (c_safe + 3) // 4)
    scaled_far = max(1, (base_far * num + den - 1) // den)
    m_far = max(1, min(scaled_far, max_far, _MAX_M1_SPLITS))

    if t_ex <= 0:
        return m_far, m_far, m_far, 0

    k_loc = max(1, min(base_kloc, _MAX_K_LOC))
    if config.decouple_exact:
        m_far = min(m_far, _MAX_M1_SPLITS - 1)
        if m_far + k_loc > _MAX_M1_SPLITS:
            k_loc = max(1, _MAX_M1_SPLITS - m_far)
        m1 = m_far + k_loc
        ex_start_split = m_far
    else:
        m1 = max(m_far, k_loc)
        ex_start_split = m1 - k_loc
    return m1, m_far, ex_start_split, k_loc


def max_split_caps(
    query: IsoCastQuery,
    config: IsoCastConfig,
    num_sms: int | None,
) -> tuple[int, int]:
    """Return envelope-safe ``(m_cap, k_cap)`` covering every legal ``(batch, cells, t_ex)``."""
    k_cap = (
        min(_MAX_K_LOC, max(1, (query.max_exact_tokens + 7) // 8))
        if query.max_exact_tokens > 0
        else 1
    )
    if num_sms is None or int(num_sms) <= 0:
        return _MAX_M1_SPLITS, k_cap
    sms = int(num_sms)
    c_cap = max(1, query.max_cells_per_req)
    # m_far is non-increasing in bh and non-decreasing in cells; evaluating b=1
    # and b=max_batch at c_cap bounds m_far across all legal runtime calls.
    m1_b1, m_far_b1, _, _ = resolve_splits(
        bh=query.num_kv_heads,
        cells=c_cap,
        t_ex=query.max_exact_tokens,
        head_dim=query.head_dim,
        num_sms=sms,
        config=config,
    )
    m1_bmax, _, _, _ = resolve_splits(
        bh=query.max_bh,
        cells=c_cap,
        t_ex=query.max_exact_tokens,
        head_dim=query.head_dim,
        num_sms=sms,
        config=config,
    )
    worst = max(m1_b1, m1_bmax, m_far_b1 + (k_cap if query.max_exact_tokens > 0 else 0))
    m_cap = max(1, min(_MAX_M1_SPLITS, worst))
    return m_cap, k_cap


def resolve_pass2_grid(
    *,
    bh: int,
    cells: int,
    head_dim: int,
    num_sms: int,
    k_loc: int,
    page_tiled: bool,
) -> tuple[int, int, int, int]:
    """Resolve Pass-2 ``(m2, m2_far, ex_start_p2, p2_step)``."""
    sms = max(1, int(num_sms))
    c_safe = max(1, int(cells))
    p2_wave = (sms * 6) if head_dim == 256 else (sms * 8)
    p2_step = 4 if page_tiled else 1
    p2_cta_cells = 4 * p2_step
    m2_far = (c_safe + p2_cta_cells - 1) // p2_cta_cells
    if k_loc > 0 and max(1, int(bh)) * (m2_far + k_loc) <= p2_wave:
        return m2_far + k_loc, m2_far, m2_far, p2_step
    return max(1, max(m2_far, k_loc)), m2_far, 0, p2_step


def default_config(query: IsoCastQuery, device=None) -> IsoCastConfig:
    validate_query(query)
    # 48-SM fallback is CPU/offline-only when no device identity or CUDA runtime is available.
    sms = _device_sm_count(device) or 48
    m1, _, _, _, decoupled = _baseline_splits(
        query.max_bh,
        query.max_cells_per_req,
        query.max_exact_tokens,
        query.head_dim,
        sms,
    )
    eps, _, _, _ = mode_routing_params(query.mode)
    p2_wave = (sms * 6) if query.head_dim == 256 else (sms * 8)
    min_p2_waves = 12 if query.group_size > 4 else 5
    page_tiled = (eps > 0.0) and (
        query.max_bh * ((query.max_cells_per_req + 15) // 16) >= min_p2_waves * p2_wave
    )
    reduce_block_size = 32 if m1 <= 32 else 256
    bisect_cap = (
        query.include_pack
        and query.head_dim == 128
        and (query.max_bh * query.max_pages_per_req > 2 * sms)
    )
    return IsoCastConfig(
        m_far_mult="default",
        decouple_exact=decoupled if query.max_exact_tokens > 0 else False,
        page_tiled=page_tiled,
        reduce_block_size=reduce_block_size,
        bisect_cap_1cta_sm=bisect_cap,
    )


def validate_config(
    query: IsoCastQuery,
    config: IsoCastConfig,
    device=None,
) -> None:
    del device
    validate_query(query)
    if not isinstance(config, IsoCastConfig):
        raise TypeError("config must be IsoCastConfig")
    if config.m_far_mult not in M_FAR_MULTS:
        raise ValueError(
            f"m_far_mult must be one of {M_FAR_MULTS}, got {config.m_far_mult!r}"
        )
    if not isinstance(config.decouple_exact, bool):
        raise TypeError("decouple_exact must be bool")
    if query.max_exact_tokens == 0 and config.decouple_exact:
        raise ValueError("decouple_exact=True requires max_exact_tokens > 0")
    if not isinstance(config.page_tiled, bool):
        raise TypeError("page_tiled must be bool")
    eps, _, _, _ = mode_routing_params(query.mode)
    if eps == 0.0 and config.page_tiled:
        raise ValueError("page_tiled=True is invalid in ceiling mode (eps == 0.0)")
    if config.reduce_block_size not in REDUCE_BLOCK_SIZES:
        raise ValueError(
            f"reduce_block_size must be one of {REDUCE_BLOCK_SIZES}, got {config.reduce_block_size}"
        )
    if not isinstance(config.bisect_cap_1cta_sm, bool):
        raise TypeError("bisect_cap_1cta_sm must be bool")
    if not query.include_pack and config.bisect_cap_1cta_sm:
        raise ValueError("bisect_cap_1cta_sm=True requires include_pack=True")


def _validate_query(query, device):
    del device
    validate_query(query)


def _parameters(query: IsoCastQuery, device):
    validate_query(query)
    default = default_config(query, device)
    eps, _, _, _ = mode_routing_params(query.mode)
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "m_far_mult": M_FAR_MULTS,
            "decouple_exact": (False, True),
            "page_tiled": (False, True),
            "reduce_block_size": REDUCE_BLOCK_SIZES,
            "bisect_cap_1cta_sm": (False, True),
        },
        predicates=(
            lambda p: query.max_exact_tokens > 0 or not p["decouple_exact"],
            lambda p: eps > 0.0 or not p["page_tiled"],
            lambda p: query.include_pack or not p["bisect_cap_1cta_sm"],
        ),
        efficiency_predicates=(
            lambda p: p["reduce_block_size"] == default.reduce_block_size,
            lambda p: p["bisect_cap_1cta_sm"] == default.bisect_cap_1cta_sm,
        ),
        autotune_effort=query.autotune_effort,
    )


def _materialize(query: IsoCastQuery, device, choice) -> IsoCastConfig:
    base = default_config(query, device)
    return IsoCastConfig(
        m_far_mult=choice.get("m_far_mult", base.m_far_mult),
        decouple_exact=choice.get("decouple_exact", base.decouple_exact),
        page_tiled=choice.get("page_tiled", base.page_tiled),
        reduce_block_size=choice.get("reduce_block_size", base.reduce_block_size),
        bisect_cap_1cta_sm=choice.get("bisect_cap_1cta_sm", base.bisect_cap_1cta_sm),
    )


TUNING = TuningContract(
    component_id="attention.isocast",
    query_schema_version=1,
    config_schema_version=1,
    query_fields=frozenset(f.name for f in fields(IsoCastQuery)),
    config_fields=frozenset(f.name for f in fields(IsoCastConfig)),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=lambda payload: IsoCastConfig(**dict(payload)),
    validate_query=_validate_query,
    validate_config=validate_config,
    default_config=default_config,
    knobs=(
        Knob(name="m_far_mult", values=M_FAR_MULTS, binding=ParameterBinding.RUNTIME),
        Knob(
            name="decouple_exact",
            values=(False, True),
            binding=ParameterBinding.RUNTIME,
        ),
        Knob(
            name="page_tiled",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="reduce_block_size",
            values=REDUCE_BLOCK_SIZES,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="bisect_cap_1cta_sm",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
    ),
    candidate_contract_version=1,
    parameters=_parameters,
    materialize=_materialize,
)

ISOCAST_TUNING = TUNING

__all__ = [
    "CELL_TOKENS",
    "HEAD_DIMS",
    "ISOCAST_TUNING",
    "MODES",
    "M_FAR_MULTS",
    "PAGE_CELLS",
    "PAGE_TOKENS",
    "REDUCE_BLOCK_SIZES",
    "TUNING",
    "IsoCastConfig",
    "IsoCastQuery",
    "bytes_per_page",
    "default_config",
    "mode_routing_params",
    "plane_specs",
    "resolve_pass2_grid",
    "resolve_splits",
    "validate_config",
    "validate_query",
]
