"""Host execution and tuning contract for native rowwise-MXFP8 BMM."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from b12x.gemm._shared._mxfp8_bmm_policy import (
    ALL_SCHEDULES,
    PREFILL_MIN_M,
    SCHEDULE_SPECS,
    can_implement_geometry,
    default_schedule,
    schedule_is_legal,
    schedule_tile_count,
    supports_ptx92_e4m3_to_bf16,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort

_supports_ptx92_e4m3_to_bf16 = supports_ptx92_e4m3_to_bf16
_TINY_RACE_MIN_M = 32


@dataclass(frozen=True, kw_only=True)
class BmmQuery:
    batch: int
    max_rows: int
    in_features: int
    out_features: int
    b_major: str
    sf_axis: str
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort).value
        )


@dataclass(frozen=True, kw_only=True)
class BmmConfig:
    backend: str = "cutedsl"
    schedule: str = "tiny"

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> BmmConfig:
        if set(payload) != {"backend", "schedule"}:
            raise ValueError("BMM configs require exactly backend and schedule")
        backend = payload["backend"]
        schedule = payload["schedule"]
        if not isinstance(backend, str) or not isinstance(schedule, str):
            raise ValueError("BMM config backend and schedule must be strings")
        return cls(backend=backend, schedule=schedule)

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "schedule": self.schedule,
        }


def _encode_query(query: BmmQuery) -> dict[str, object]:
    return {name: getattr(query, name) for name in BmmQuery.__dataclass_fields__}


def _device_sm_count(device: DeviceIdentity | None) -> int | None:
    raw = None if device is None else getattr(device, "sm_count", None)
    return raw if type(raw) is int and raw > 0 else None


def validate_query(query: BmmQuery) -> None:
    if not isinstance(query, BmmQuery):
        raise TypeError("query must be BmmQuery")
    if (
        not isinstance(query.b_major, str)
        or query.b_major not in ("k", "n")
        or query.sf_axis != query.b_major
    ):
        raise ValueError(
            "BMM plan requires canonical lowercase b_major and matching sf_axis ('k' or 'n')"
        )
    if not can_implement_geometry(
        batch=query.batch,
        max_m=query.max_rows,
        n=query.out_features,
        k=query.in_features,
        b_major=query.b_major,
        sf_axis=query.sf_axis,
    ):
        raise ValueError("BMM plan requires a supported BF16 x MXFP8 geometry")


def _validate_query(query: BmmQuery, _device: DeviceIdentity | None) -> None:
    validate_query(query)


def _validate_config(
    query: BmmQuery,
    config: BmmConfig,
    _device: DeviceIdentity | None,
) -> None:
    if not isinstance(config, BmmConfig):
        raise TypeError("config must be BmmConfig")
    if config.backend != "cutedsl":
        raise ValueError(f"unsupported gemm.bmm backend {config.backend!r}")
    if config.schedule not in SCHEDULE_SPECS:
        raise ValueError(f"unsupported gemm.bmm schedule {config.schedule!r}")
    ptx92 = _supports_ptx92_e4m3_to_bf16()
    if not schedule_is_legal(
        n=query.out_features,
        k=query.in_features,
        schedule=config.schedule,
        ptx92_supported=ptx92,
    ):
        if SCHEDULE_SPECS[config.schedule].variant == "prefill" and not ptx92:
            raise ValueError(
                f"gemm.bmm schedule {config.schedule!r} requires PTX 9.2 (CUDA/NVRTC >= 13.2)"
            )
        raise ValueError(
            f"gemm.bmm schedule {config.schedule!r} is incompatible with "
            f"N={query.out_features}, K={query.in_features}"
        )


def _default_config(
    query: BmmQuery,
    _device: DeviceIdentity | None,
) -> BmmConfig:
    return BmmConfig(
        backend="cutedsl",
        schedule=default_schedule(
            b_major=query.b_major,
            groups=query.batch,
            m=query.max_rows,
            n=query.out_features,
            k=query.in_features,
            ptx92_supported=_supports_ptx92_e4m3_to_bf16(),
        ),
    )


def _tuning_parameters(
    query: BmmQuery,
    device: DeviceIdentity | None,
) -> ParameterSpace:
    ptx92 = _supports_ptx92_e4m3_to_bf16()
    legal_schedules = ALL_SCHEDULES if ptx92 else ("tiny",)
    default_sched = default_schedule(
        b_major=query.b_major,
        groups=query.batch,
        m=query.max_rows,
        n=query.out_features,
        k=query.in_features,
        ptx92_supported=ptx92,
    )
    sms = _device_sm_count(device)
    m = int(query.max_rows)

    def _schedule_is_valid(choice: Mapping[str, object]) -> bool:
        return schedule_is_legal(
            n=query.out_features,
            k=query.in_features,
            schedule=str(choice["schedule"]),
            ptx92_supported=ptx92,
        )

    def _schedule_is_efficient(choice: Mapping[str, object]) -> bool:
        sched = str(choice["schedule"])
        if sched == default_sched:
            return True
        if not ptx92:
            return sched == "tiny"
        if m < _TINY_RACE_MIN_M:
            return sched == "tiny"
        if sched == "tiny":
            return m < PREFILL_MIN_M
        if sched == "prefill_64x128":
            return True
        # prefill_128x128 and prefill_128x256 use m_warps=2 (warp_m=64);
        # at M <= 64 the second M-warp computes only zero-padded rows.
        if m <= PREFILL_MIN_M:
            return False
        tiles = schedule_tile_count(
            groups=query.batch,
            m=m,
            n=query.out_features,
            schedule=sched,
        )
        if sms is None:
            return True
        half_wave = (sms + 1) // 2
        return tiles >= half_wave

    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": ("cutedsl",),
            "schedule": legal_schedules,
        },
        predicates=(_schedule_is_valid,),
        efficiency_predicates=(_schedule_is_efficient,),
        autotune_effort=query.autotune_effort,
    )


TUNING = TuningContract(
    component_id="gemm.bmm",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(BmmQuery.__dataclass_fields__),
    config_fields=frozenset(BmmConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=BmmConfig.to_dict,
    decode_config=BmmConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    candidate_contract_version=2,
    knobs=(
        Knob(
            name="backend",
            values=("cutedsl",),
            binding=ParameterBinding.COMPILE,
        ),
        Knob(
            name="schedule",
            values=ALL_SCHEDULES,
            binding=ParameterBinding.COMPILE,
        ),
    ),
    parameters=_tuning_parameters,
)

__all__ = [
    "ALL_SCHEDULES",
    "BmmConfig",
    "BmmQuery",
    "TUNING",
    "validate_query",
]
