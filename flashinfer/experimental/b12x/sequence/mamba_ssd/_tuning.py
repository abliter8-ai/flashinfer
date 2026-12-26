"""Immutable geometry, capacity, and tuning contract for packed Mamba-2 scans."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import AutotuneEffort, capture_autotune_effort

CHUNK_TOKENS = 128
PREPARE_WARP_CHOICES = (4, 8, 16, 32)
CARRY_ELEMENT_CHOICES = (1, 2, 4, 8, 16, 32, 64)
OUTPUT_ROW_CHOICES = (16, 32, 64, 128)

_DEFAULT_PREPARE_WARPS = frozenset((8, 16, 32))
_DEFAULT_CARRY_ELEMENTS = frozenset((4, 8, 16))
_DEFAULT_OUTPUT_ROWS = frozenset((64, 128))
_CANONICAL_EFFORTS = frozenset(effort.value for effort in AutotuneEffort)


def _validate_effort(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Mamba autotune_effort must be a string")
    canonical = value.value if isinstance(value, AutotuneEffort) else value
    if canonical not in _CANONICAL_EFFORTS:
        raise ValueError("Mamba autotune_effort must be off, default, or audit")
    return canonical


@dataclass(frozen=True, kw_only=True)
class MambaQuery:
    heads: int
    groups: int
    head_dim: int
    dstate: int
    max_tokens: int
    max_seqs: int
    max_slots: int
    x_stride: int
    b_stride: int
    c_stride: int
    dt_stride: int
    state_stride: int
    state_dtype: str
    dt_dtype: str
    d_dtype: str
    bias_dtype: str
    index_dtype: str
    dt_softplus: bool = True
    autotune_effort: str = field(default_factory=capture_autotune_effort)

    def __post_init__(self):
        for name in ("heads", "groups", "max_tokens", "max_seqs", "max_slots"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"Mamba {name} must be a positive integer")
        if (
            self.heads % self.groups
            or self.head_dim not in (64, 128)
            or self.dstate not in (64, 128)
        ):
            raise ValueError(
                "Mamba requires grouped heads and head/state dimensions of 64 or 128"
            )
        for name, minimum in (
            ("x_stride", self.heads * self.head_dim),
            ("b_stride", self.groups * self.dstate),
            ("c_stride", self.groups * self.dstate),
            ("dt_stride", self.heads),
            ("state_stride", self.heads * self.head_dim * self.dstate),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Mamba {name} must cover its complete row")
        for name in ("state_dtype", "dt_dtype", "d_dtype", "bias_dtype"):
            if getattr(self, name) not in ("bfloat16", "float32"):
                raise TypeError(f"Mamba {name} must be bfloat16 or float32")
        if (
            self.index_dtype not in ("int32", "int64")
            or type(self.dt_softplus) is not bool
        ):
            raise TypeError(
                "Mamba requires integer state indices and a boolean dt_softplus"
            )
        object.__setattr__(
            self, "autotune_effort", _validate_effort(self.autotune_effort)
        )
        if self.heads > 65535:
            raise ValueError("Mamba heads exceed CUDA grid.y limit")
        if (
            max(self.max_tokens, self.max_seqs, self.heads) >= 2**31
            or self.max_tokens // CHUNK_TOKENS + self.max_seqs >= 2**31
        ):
            raise ValueError("Mamba launch capacities exceed Int32")
        if (
            max(
                self.max_slots * self.state_stride,
                self.max_tokens
                * max(self.x_stride, self.b_stride, self.c_stride, self.dt_stride),
            )
            >= 2**63
        ):
            raise ValueError("Mamba storage offsets exceed Int64")


@dataclass(frozen=True)
class MambaConfig:
    prepare_warps: int
    carry_elements: int
    output_rows: int

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> MambaConfig:
        expected = frozenset(("prepare_warps", "carry_elements", "output_rows"))
        if set(payload.keys()) != expected:
            raise ValueError(
                "Mamba configs require exactly prepare_warps, carry_elements, and output_rows"
            )
        values: dict[str, int] = {}
        for name in ("prepare_warps", "carry_elements", "output_rows"):
            value = payload[name]
            if type(value) is not int:
                raise TypeError(f"Mamba {name} must be an integer")
            values[name] = value
        return cls(**values)


_SCAN_CONFIG = MambaConfig(prepare_warps=4, carry_elements=1, output_rows=16)


def _legal_carry_elements(query: MambaQuery) -> tuple[int, ...]:
    # Carry launches 256 threads per block across head_dim * dstate elements.
    max_carry = (query.head_dim * query.dstate) // 256
    return tuple(value for value in CARRY_ELEMENT_CHOICES if value <= max_carry)


def _default_config(query: MambaQuery, device) -> MambaConfig:
    del device
    if query.max_tokens >= 256:
        return MambaConfig(16, 8, 128)
    if query.max_tokens >= CHUNK_TOKENS:
        return MambaConfig(16, 8, 64)
    return _SCAN_CONFIG


def _parameters(query: MambaQuery, device) -> ParameterSpace:
    del device
    if query.max_tokens < CHUNK_TOKENS:
        return ParameterSpace.create(
            TUNING.knobs,
            values={
                "prepare_warps": (_SCAN_CONFIG.prepare_warps,),
                "carry_elements": (_SCAN_CONFIG.carry_elements,),
                "output_rows": (_SCAN_CONFIG.output_rows,),
            },
            autotune_effort=query.autotune_effort,
        )
    # Every power-of-two carry_elements dividing (head_dim * dstate) // 256,
    # prepare_warps in (4, 8, 16, 32), and output_rows in (16, 32, 64, 128) is
    # legal in _Chunked. Default effort keeps the 18-config frontier
    # (prepare_warps in 8..32, vectorized carry_elements in 4..16, output_rows
    # in 64..128) while audit lifts the efficiency predicates to the full legal
    # domain.
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "prepare_warps": PREPARE_WARP_CHOICES,
            "carry_elements": _legal_carry_elements(query),
            "output_rows": OUTPUT_ROW_CHOICES,
        },
        autotune_effort=query.autotune_effort,
        efficiency_predicates=(
            lambda p: p["prepare_warps"] in _DEFAULT_PREPARE_WARPS,
            lambda p: p["carry_elements"] in _DEFAULT_CARRY_ELEMENTS,
            lambda p: p["output_rows"] in _DEFAULT_OUTPUT_ROWS,
        ),
    )


def _validate_query(query: MambaQuery, device) -> None:
    del device
    if not isinstance(query, MambaQuery):
        raise TypeError("Mamba scans require MambaQuery")
    _validate_effort(query.autotune_effort)
    if (
        query.head_dim not in (64, 128)
        or query.dstate not in (64, 128)
        or query.heads % query.groups != 0
    ):
        raise ValueError(
            "Mamba requires grouped heads and head/state dimensions of 64 or 128"
        )
    for name in ("state_dtype", "dt_dtype", "d_dtype", "bias_dtype"):
        if getattr(query, name) not in ("bfloat16", "float32"):
            raise TypeError(f"Mamba {name} must be bfloat16 or float32")
    if (
        query.index_dtype not in ("int32", "int64")
        or type(query.dt_softplus) is not bool
    ):
        raise TypeError(
            "Mamba requires integer state indices and a boolean dt_softplus"
        )


def _validate_config(query: MambaQuery, config: MambaConfig, device) -> None:
    del device
    if not isinstance(config, MambaConfig):
        raise TypeError("Mamba scans require MambaConfig")
    for name in ("prepare_warps", "carry_elements", "output_rows"):
        if type(getattr(config, name)) is not int:
            raise TypeError(f"Mamba {name} must be an integer")
    if query.max_tokens < CHUNK_TOKENS:
        if config != _SCAN_CONFIG:
            raise ValueError(
                f"Mamba scan with max_tokens < {CHUNK_TOKENS} requires {_SCAN_CONFIG}, got {config}"
            )
        return
    legal = {
        "prepare_warps": PREPARE_WARP_CHOICES,
        "carry_elements": _legal_carry_elements(query),
        "output_rows": OUTPUT_ROW_CHOICES,
    }
    for name, values in legal.items():
        if getattr(config, name) not in values:
            raise ValueError(f"invalid Mamba {name}: {getattr(config, name)}")


TUNING = TuningContract(
    component_id="sequence.mamba_ssd",
    query_schema_version=2,
    config_schema_version=1,
    semantic_version=3,
    query_fields=frozenset(MambaQuery.__dataclass_fields__),
    config_fields=frozenset(MambaConfig.__dataclass_fields__),
    encode_query=asdict,
    encode_config=asdict,
    decode_config=MambaConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=tuple(
        Knob(name=name, values=None, binding=ParameterBinding.COMPILE)
        for name in MambaConfig.__dataclass_fields__
    ),
    candidate_contract_version=2,
    parameters=_parameters,
)

__all__ = [
    "CARRY_ELEMENT_CHOICES",
    "CHUNK_TOKENS",
    "MambaConfig",
    "MambaQuery",
    "OUTPUT_ROW_CHOICES",
    "PREPARE_WARP_CHOICES",
    "TUNING",
]
