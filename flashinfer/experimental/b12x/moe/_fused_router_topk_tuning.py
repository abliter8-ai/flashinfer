# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-Python tuning contract and SM-budget policy for ``FusedRouterTopKKernel``."""

from __future__ import annotations

import os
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

FUSED_ROUTER_TOPK_MAX_ROWS = 32
FUSED_ROUTER_TOPK_MAX_EXPERTS = 1024
FUSED_ROUTER_TOPK_MAX_K = 32
CHUNK_K = 64
LANES = 32
MAX_WARPS = 8
DSMEM_MAX_WARPS = 10
MAX_TUNABLE_WARPS = 16
DSMEM_CLUSTER_SIZES = (2, 4, 8)
DSMEM_AUTO_CLUSTER_SIZES = (2, 4)
_DSMEM_MAX_CLUSTER_CTAS_PER_SM = 2
_DEFAULT_SMEM_PER_SM_BYTES = 102400
_DEFAULT_REGS_PER_SM = 65536
_DEFAULT_FALLBACK_SM_COUNT = 48
_VALID_SCORE_FUNCS = frozenset(("sigmoid", "softmax", "sqrtsoftplus"))
_VALID_BIAS_DTYPES = frozenset(("float32", "bfloat16"))
_VALID_EFFORTS = frozenset(effort.value for effort in AutotuneEffort)
_TRUE_ENV_VALUES = frozenset(("1", "true", "yes", "on"))
_FALSE_ENV_VALUES = frozenset(("0", "false", "no", "off"))


def _parse_bool_env(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized in _TRUE_ENV_VALUES:
        return True
    if normalized in _FALSE_ENV_VALUES:
        return False
    raise ValueError(
        f"invalid boolean env value: {value!r}; expected one of 0/1/true/false/yes/no/on/off"
    )


def _dsmem_env_disabled() -> bool:
    """Return True when SM120 DSMEM cluster split-K is disabled via env kill switch."""
    override = _parse_bool_env(os.environ.get("B12X_SM120_DSMEM_SPLIT"))
    return override is False


def _capture_dsmem_allowed() -> bool:
    return not _dsmem_env_disabled()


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


def _device_sm_count(device) -> int | None:
    if device is None:
        return None
    sm_count = getattr(device, "sm_count", None)
    if sm_count is None:
        identity = getattr(device, "identity", None)
        sm_count = getattr(identity, "sm_count", None)
    if type(sm_count) is int and sm_count > 0:
        return sm_count
    return None


def _positive_divisors(n: int, *, limit: int | None = None) -> tuple[int, ...]:
    n = int(n)
    if n <= 0:
        return ()
    cap = n if limit is None else min(n, int(limit))
    return tuple(d for d in range(1, cap + 1) if n % d == 0)


def _select_warps(chunks_per_split: int, *, use_dsmem: bool = False) -> int:
    """Pick the largest warp count dividing ``chunks_per_split`` within the path limit."""
    max_warps = DSMEM_MAX_WARPS if use_dsmem else MAX_WARPS
    warps = min(max_warps, int(chunks_per_split))
    while warps > 1 and int(chunks_per_split) % warps != 0:
        warps -= 1
    return warps


def _fused_router_dsmem_smem_bytes(warps: int, max_rows: int) -> int:
    """Return dynamic shared-memory bytes for ``FusedRouterTopKKernel`` with ``use_dsmem=True``."""
    max_m_tiles = (int(max_rows) + 7) // 8
    partials_bytes = int(warps) * LANES * 4 * max_m_tiles * 4 + 16
    return partials_bytes + int(max_rows) * 16 * 4


def _estimated_dsmem_ctas_per_sm(experts: int, max_rows: int, warps: int) -> int:
    """Estimate resident CTAs/SM for ``FusedRouterTopKKernel`` with ``use_dsmem=True``."""
    max_m_tiles = (int(max_rows) + 7) // 8
    experts_per_lane = (int(experts) + 31) // 32
    est_regs = max(48 + 10 * max_m_tiles, 48 + 4 * experts_per_lane)
    smem_bytes = _fused_router_dsmem_smem_bytes(warps, max_rows)
    max_by_smem = _DEFAULT_SMEM_PER_SM_BYTES // max(smem_bytes, 1)
    regs_per_warp = ((est_regs * LANES + 255) // 256) * 256
    regs_per_cta = int(warps) * regs_per_warp
    max_by_regs = _DEFAULT_REGS_PER_SM // max(regs_per_cta, 1)
    return max(0, min(max_by_smem, max_by_regs))


def fused_router_topk_sm_budget(experts: int, sm_count: int) -> int:
    """Return a proportional, monotonic co-resident SM budget for ``FusedRouterTopKKernel``.

    Reserves ``min(16, sm_count // 8)`` SMs (12.5% of active SMs, capped at 16)
    so ``FusedRouterTopKKernel`` co-resides with upstream PDL producers
    (4..16 CTAs) while remaining monotonically non-decreasing across every SM
    count and Green Context partition size.
    """
    n_blocks = (int(experts) + 15) // 16
    if n_blocks <= 0:
        return 0
    sms = max(0, int(sm_count))
    pdl_reserve = min(16, sms // 8)
    return max(n_blocks, sms - pdl_reserve)


def fused_router_topk_split_k(
    hidden: int, experts: int, sm_count: int, *, allow_dsmem: bool = False
) -> int:
    """Select split-K maximizing SM occupancy while keeping single-wave co-residency.

    Uses :func:`fused_router_topk_sm_budget` (reserving ``min(16, sm_count // 8)``
    SMs so ``FusedRouterTopKKernel`` co-resides with upstream PDL producers without
    a discontinuity at 128 SMs). When ``allow_dsmem=True``, prefers SM120 hardware
    DSMEM cluster sizes ``(4, 2)`` that allow 100% register weight prefetch
    (``chunks_per_warp <= 2``) with zero global split-K partials. For
    ``H=5120, E=384`` on 170/188-SM SM120, ``allow_dsmem=True`` selects
    ``split_k=4`` (``24 * 4 = 96`` CTAs, ``cluster=(1, 4, 1)``, 10 warps,
    ``chunks_per_warp=2`` -> 100% of the 3.93 MB router weight matrix prefetched
    into registers before ``griddepcontrol_wait()``); when ``allow_dsmem=False``,
    selects ``split_k=5`` (120 CTAs, 8 warps) for global-scratch fallback.
    """
    hidden = int(hidden)
    experts = int(experts)
    sm_count = int(sm_count)
    total_chunks = hidden // CHUNK_K
    n_blocks = (experts + 15) // 16
    if total_chunks <= 0 or n_blocks <= 0:
        return 1
    sm_budget = fused_router_topk_sm_budget(experts, sm_count)
    max_split = max(1, sm_budget // n_blocks)
    if allow_dsmem:
        # Prefer DSMEM cluster sizes (4, 2) with full register weight prefetch (chunks_per_warp <= 2).
        for sk in sorted(DSMEM_AUTO_CLUSTER_SIZES, reverse=True):
            if sk <= max_split and total_chunks % sk == 0:
                chunks_per_split = total_chunks // sk
                warps = _select_warps(chunks_per_split, use_dsmem=True)
                if chunks_per_split // warps <= 2:
                    return sk
        # Next prefer any DSMEM cluster size (4, 2) that divides total_chunks.
        for sk in sorted(DSMEM_AUTO_CLUSTER_SIZES, reverse=True):
            if sk <= max_split and total_chunks % sk == 0:
                return sk
    best = 1
    for sk in range(min(max_split, total_chunks), 0, -1):
        if total_chunks % sk == 0:
            chunks_per_split = total_chunks // sk
            # Prefer warps=8 (chunks_per_split divisible by 8) for full CTA width
            # and parallel 8-warp Top-K finalization on the global-partials path.
            if chunks_per_split >= MAX_WARPS and chunks_per_split % MAX_WARPS == 0:
                best = sk
                break
    return best


def _fused_router_topk_compile_key(
    *,
    hidden: int,
    experts: int,
    top_k: int,
    max_rows: int,
    split_k: int,
    warps: int,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
    bias_is_bf16: bool,
    use_pdl: bool,
    use_dsmem: bool,
) -> tuple[object, ...]:
    """Return the canonical compile-specialization key for ``FusedRouterTopKKernel``."""
    return (
        int(hidden),
        int(experts),
        int(top_k),
        int(max_rows),
        int(split_k),
        int(warps),
        str(score_func),
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
        "bf16" if bias_is_bf16 else "fp32",
        bool(use_pdl),
        bool(use_dsmem),
    )


@dataclass(frozen=True, kw_only=True)
class FusedRouterTopKQuery:
    hidden: int
    experts: int
    top_k: int
    max_rows: int = 16
    score_func: str = "sigmoid"
    renormalize: bool = True
    has_correction_bias: bool = True
    has_image_bias: bool = False
    has_valid_tokens: bool = False
    bias_dtype: str = "float32"
    use_pdl: bool = True
    dsmem_allowed: bool = field(default_factory=_capture_dsmem_allowed)
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class FusedRouterTopKConfig:
    split_k: int
    use_dsmem: bool
    warps: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "FusedRouterTopKConfig":
        expected = {"split_k", "use_dsmem", "warps"}
        if set(payload) != expected:
            raise ValueError(
                "FusedRouterTopK configs require split_k, use_dsmem, and warps"
            )
        split_k = payload["split_k"]
        use_dsmem = payload["use_dsmem"]
        warps = payload["warps"]
        if type(split_k) is not int or type(warps) is not int:
            raise TypeError("split_k and warps must be integers")
        if type(use_dsmem) is not bool:
            raise TypeError("use_dsmem must be a bool")
        return cls(split_k=split_k, use_dsmem=use_dsmem, warps=warps)

    def to_dict(self) -> dict[str, object]:
        return {
            "split_k": self.split_k,
            "use_dsmem": self.use_dsmem,
            "warps": self.warps,
        }


def _encode_query(query: FusedRouterTopKQuery) -> dict[str, object]:
    return {
        name: getattr(query, name) for name in FusedRouterTopKQuery.__dataclass_fields__
    }


def _dsmem_enabled_for_query(query: FusedRouterTopKQuery) -> bool:
    return bool(query.dsmem_allowed) and not _dsmem_env_disabled()


def _dsmem_sm120_auto_eligible(
    query: FusedRouterTopKQuery,
    device: DeviceIdentity | None,
    split_k: int,
    warps: int,
) -> bool:
    """Pure-Python single-wave SM120 automatic DSMEM predicate matching runtime gating."""
    if not _dsmem_enabled_for_query(query):
        return False
    cap = _device_compute_capability(device)
    if cap != (12, 0):
        return False
    if split_k not in DSMEM_AUTO_CLUSTER_SIZES:
        return False
    sm_count = _device_sm_count(device)
    if sm_count is None or sm_count < split_k:
        return False
    ctas_per_sm = _estimated_dsmem_ctas_per_sm(query.experts, query.max_rows, warps)
    if ctas_per_sm < 1:
        return False
    n_blocks = (query.experts + 15) // 16
    effective_ctas_per_sm = min(ctas_per_sm, _DSMEM_MAX_CLUSTER_CTAS_PER_SM)
    max_clusters_per_wave = (sm_count // split_k) * effective_ctas_per_sm
    return n_blocks <= max_clusters_per_wave


def _dsmem_default_race_eligible(
    query: FusedRouterTopKQuery,
    device: DeviceIdentity | None,
    split_k: int,
    warps: int,
    *,
    base_split_k: int = 1,
) -> bool:
    """Return True when ``use_dsmem=True`` is admitted to ``autotune_effort=default``."""
    if not _dsmem_enabled_for_query(query):
        return False
    if split_k not in DSMEM_AUTO_CLUSTER_SIZES:
        return False
    cap = _device_compute_capability(device)
    sm_count = _device_sm_count(device)
    if cap is None or cap[0] < 12 or sm_count is None or sm_count < split_k:
        return False
    ctas_per_sm = _estimated_dsmem_ctas_per_sm(query.experts, query.max_rows, warps)
    if ctas_per_sm < 1:
        return False
    n_blocks = (query.experts + 15) // 16
    if cap == (12, 0):
        if n_blocks * split_k > _DSMEM_MAX_CLUSTER_CTAS_PER_SM * sm_count:
            return False
        effective_ctas_per_sm = min(ctas_per_sm, _DSMEM_MAX_CLUSTER_CTAS_PER_SM)
        max_clusters_per_wave = (sm_count // split_k) * effective_ctas_per_sm
        return n_blocks <= max_clusters_per_wave
    # On non-SM120 SM12x devices (e.g. SM121 GB10), 4-CTA clusters require
    # multi-CTA Top-K finalization (max_rows > warps) and strict headroom below
    # 2 CTAs/SM; 2-CTA clusters over a split_k==1 baseline likewise require
    # multi-CTA Top-K finalization so small-M cold-DRAM decode stays single-split.
    if split_k == 4:
        return (
            query.max_rows > warps
            and n_blocks * split_k < _DSMEM_MAX_CLUSTER_CTAS_PER_SM * sm_count
        )
    if n_blocks * split_k > _DSMEM_MAX_CLUSTER_CTAS_PER_SM * sm_count:
        return False
    if base_split_k <= 1 and query.max_rows <= warps:
        return False
    if (
        base_split_k <= 1
        and n_blocks * split_k > sm_count
        and query.max_rows <= MAX_TUNABLE_WARPS
    ):
        return False
    return True


def _validate_query(
    query: FusedRouterTopKQuery,
    device: DeviceIdentity | None,
) -> None:
    if not isinstance(query, FusedRouterTopKQuery):
        raise TypeError("query must be FusedRouterTopKQuery")
    for name in ("hidden", "experts", "top_k", "max_rows"):
        if type(getattr(query, name)) is not int:
            raise TypeError(f"{name} must be an int")
    for name in (
        "renormalize",
        "has_correction_bias",
        "has_image_bias",
        "has_valid_tokens",
        "use_pdl",
        "dsmem_allowed",
    ):
        if type(getattr(query, name)) is not bool:
            raise TypeError(f"{name} must be a bool")
    if query.hidden <= 0 or query.hidden % CHUNK_K != 0:
        raise ValueError(
            f"hidden must be a positive multiple of {CHUNK_K}, got {query.hidden}"
        )
    if not 1 <= query.experts <= FUSED_ROUTER_TOPK_MAX_EXPERTS:
        raise ValueError(
            f"experts must be in [1, {FUSED_ROUTER_TOPK_MAX_EXPERTS}], got {query.experts}"
        )
    if not 1 <= query.top_k <= min(FUSED_ROUTER_TOPK_MAX_K, query.experts):
        raise ValueError(
            f"top_k must be in [1, {min(FUSED_ROUTER_TOPK_MAX_K, query.experts)}], got {query.top_k}"
        )
    if not 1 <= query.max_rows <= FUSED_ROUTER_TOPK_MAX_ROWS:
        raise ValueError(
            f"max_rows must be in [1, {FUSED_ROUTER_TOPK_MAX_ROWS}], got {query.max_rows}"
        )
    if type(query.score_func) is not str or query.score_func not in _VALID_SCORE_FUNCS:
        raise ValueError(f"unsupported score_func: {query.score_func!r}")
    if type(query.bias_dtype) is not str or query.bias_dtype not in _VALID_BIAS_DTYPES:
        raise ValueError(
            f"correction bias dtype must be float32 or bfloat16, got {query.bias_dtype!r}"
        )
    if (
        type(query.autotune_effort) is not str
        or query.autotune_effort not in _VALID_EFFORTS
    ):
        raise ValueError(f"unsupported autotune_effort: {query.autotune_effort!r}")
    cap = _device_compute_capability(device)
    if cap is not None and cap[0] < 12:
        raise ValueError(
            f"FusedRouterTopK requires SM120 or newer, got SM{cap[0]}{cap[1]}"
        )


def _validate_config(
    query: FusedRouterTopKQuery,
    config: FusedRouterTopKConfig,
    device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, FusedRouterTopKConfig):
        raise TypeError("config must be FusedRouterTopKConfig")
    if type(config.split_k) is not int or type(config.warps) is not int:
        raise TypeError("split_k and warps must be integers")
    if type(config.use_dsmem) is not bool:
        raise TypeError("use_dsmem must be a bool")
    total_chunks = query.hidden // CHUNK_K
    if config.split_k < 1 or total_chunks % config.split_k != 0:
        raise ValueError(
            f"split_k={config.split_k} must divide hidden//{CHUNK_K}={total_chunks}"
        )
    chunks_per_split = total_chunks // config.split_k
    if (
        config.warps < 1
        or config.warps > MAX_TUNABLE_WARPS
        or chunks_per_split % config.warps != 0
    ):
        raise ValueError(
            f"warps={config.warps} must lie in [1, {MAX_TUNABLE_WARPS}] and divide chunks_per_split={chunks_per_split}"
        )
    if config.use_dsmem:
        if not _dsmem_enabled_for_query(query):
            raise ValueError(
                "DSMEM cluster split-K is disabled by query.dsmem_allowed / B12X_SM120_DSMEM_SPLIT=0"
            )
        if config.split_k not in DSMEM_CLUSTER_SIZES:
            raise ValueError(
                f"DSMEM cluster split-K requires split_k in {DSMEM_CLUSTER_SIZES}, got {config.split_k}"
            )
        sm_count = _device_sm_count(device)
        if sm_count is not None and sm_count < config.split_k:
            raise ValueError(
                f"DSMEM cluster split_k={config.split_k} exceeds device sm_count={sm_count}"
            )
        if (
            _estimated_dsmem_ctas_per_sm(query.experts, query.max_rows, config.warps)
            < 1
        ):
            raise ValueError(
                f"DSMEM cluster config (warps={config.warps}, max_rows={query.max_rows}) exceeds SM resources"
            )


def _default_config(
    query: FusedRouterTopKQuery,
    device: DeviceIdentity | None,
) -> FusedRouterTopKConfig:
    """Return the conservative baseline config matching eager ``compile_fused_router_topk``."""
    total_chunks = query.hidden // CHUNK_K
    sm_count = _device_sm_count(device)
    eff_sms = _DEFAULT_FALLBACK_SM_COUNT if sm_count is None else sm_count
    if _dsmem_enabled_for_query(query) and _device_compute_capability(device) == (
        12,
        0,
    ):
        cand_sk = fused_router_topk_split_k(
            query.hidden, query.experts, eff_sms, allow_dsmem=True
        )
        cand_warps = _select_warps(total_chunks // cand_sk, use_dsmem=True)
        if _dsmem_sm120_auto_eligible(query, device, cand_sk, cand_warps):
            return FusedRouterTopKConfig(
                split_k=cand_sk,
                use_dsmem=True,
                warps=cand_warps,
            )
    sk = fused_router_topk_split_k(
        query.hidden, query.experts, eff_sms, allow_dsmem=False
    )
    warps = _select_warps(total_chunks // sk, use_dsmem=False)
    return FusedRouterTopKConfig(
        split_k=sk,
        use_dsmem=False,
        warps=warps,
    )


def _default_warps_for(
    chunks_per_split: int, *, use_dsmem: bool, max_rows: int
) -> frozenset[int]:
    """Return the compact default-effort warp ladder for ``(chunks_per_split, use_dsmem)``."""
    base = _select_warps(chunks_per_split, use_dsmem=use_dsmem)
    candidates = {base}
    if not use_dsmem and max_rows > base:
        highest = max(
            _positive_divisors(chunks_per_split, limit=MAX_TUNABLE_WARPS),
            default=base,
        )
        candidates.add(highest)
    return frozenset(candidates)


def _default_candidate_set(
    query: FusedRouterTopKQuery,
    device: DeviceIdentity | None,
) -> frozenset[tuple[int, bool, int]]:
    """Return the compact, regression-free default-effort candidate set."""
    total_chunks = query.hidden // CHUNK_K
    sm_count = _device_sm_count(device)
    eff_sms = _DEFAULT_FALLBACK_SM_COUNT if sm_count is None else sm_count
    cap = _device_compute_capability(device)

    default_cfg = _default_config(query, device)
    base_global_sk = fused_router_topk_split_k(
        query.hidden, query.experts, eff_sms, allow_dsmem=False
    )
    allowed: set[tuple[int, bool, int]] = {
        (default_cfg.split_k, default_cfg.use_dsmem, default_cfg.warps)
    }

    global_splits: set[int] = {default_cfg.split_k, base_global_sk}
    if base_global_sk > 2 and total_chunks % 2 == 0:
        global_splits.add(2)

    for sk in DSMEM_AUTO_CLUSTER_SIZES:
        if total_chunks % sk != 0:
            continue
        chunks_per_split = total_chunks // sk
        dsmem_warps = _select_warps(chunks_per_split, use_dsmem=True)
        if _dsmem_default_race_eligible(
            query, device, sk, dsmem_warps, base_split_k=base_global_sk
        ):
            allowed.add((sk, True, dsmem_warps))
            if cap == (12, 0) or sk <= base_global_sk:
                global_splits.add(sk)

    for sk in sorted(global_splits):
        if total_chunks % sk != 0:
            continue
        chunks_per_split = total_chunks // sk
        for w in _default_warps_for(
            chunks_per_split, use_dsmem=False, max_rows=query.max_rows
        ):
            allowed.add((sk, False, w))

    return frozenset(allowed)


def _tuning_parameters(
    query: FusedRouterTopKQuery,
    device: DeviceIdentity | None,
) -> ParameterSpace:
    total_chunks = query.hidden // CHUNK_K
    split_k_values = _positive_divisors(total_chunks)
    warp_values = _positive_divisors(total_chunks, limit=MAX_TUNABLE_WARPS)
    dsmem_allowed = _dsmem_enabled_for_query(query)
    sm_count = _device_sm_count(device)
    use_dsmem_values = (
        (False, True)
        if dsmem_allowed and (sm_count is None or sm_count >= min(DSMEM_CLUSTER_SIZES))
        else (False,)
    )
    default_candidates = _default_candidate_set(query, device)

    def _is_legal(choice) -> bool:
        sk = choice["split_k"]
        use_dsmem = choice["use_dsmem"]
        warps = choice["warps"]
        chunks_per_split = total_chunks // sk
        if chunks_per_split % warps != 0:
            return False
        if not use_dsmem:
            return True
        if sk not in DSMEM_CLUSTER_SIZES:
            return False
        if sm_count is not None and sm_count < sk:
            return False
        return _estimated_dsmem_ctas_per_sm(query.experts, query.max_rows, warps) >= 1

    def _is_efficient(choice) -> bool:
        return (
            choice["split_k"],
            choice["use_dsmem"],
            choice["warps"],
        ) in default_candidates

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "split_k": split_k_values,
            "use_dsmem": use_dsmem_values,
            "warps": warp_values,
        },
        predicates=(_is_legal,),
        efficiency_predicates=(_is_efficient,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="moe.fused_router_topk",
    query_schema_version=22,
    config_schema_version=22,
    query_fields=frozenset(FusedRouterTopKQuery.__dataclass_fields__),
    config_fields=frozenset(FusedRouterTopKConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=FusedRouterTopKConfig.to_dict,
    decode_config=FusedRouterTopKConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    candidate_contract_version=1,
    knobs=(
        Knob(
            name="split_k",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="use_dsmem",
            values=(False, True),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="warps",
            values=None,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
)

__all__ = [
    "CHUNK_K",
    "DSMEM_AUTO_CLUSTER_SIZES",
    "DSMEM_CLUSTER_SIZES",
    "DSMEM_MAX_WARPS",
    "FUSED_ROUTER_TOPK_MAX_EXPERTS",
    "FUSED_ROUTER_TOPK_MAX_K",
    "FUSED_ROUTER_TOPK_MAX_ROWS",
    "FusedRouterTopKConfig",
    "FusedRouterTopKQuery",
    "LANES",
    "MAX_TUNABLE_WARPS",
    "MAX_WARPS",
    "TUNING",
    "_dsmem_env_disabled",
    "_fused_router_dsmem_smem_bytes",
    "_fused_router_topk_compile_key",
    "_select_warps",
    "fused_router_topk_sm_budget",
    "fused_router_topk_split_k",
]
