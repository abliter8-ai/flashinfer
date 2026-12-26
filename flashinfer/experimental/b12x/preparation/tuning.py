"""Per-query defaults and finite legal kernel parameter spaces."""

from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import json
import pickle
import re
import textwrap
import types
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from typing import Generic, TypeVar

from .types import DeviceIdentity, FrozenMapping
from ._efficiency import AutotuneEffort

QueryT = TypeVar("QueryT")
ConfigT = TypeVar("ConfigT")

_SCORING_PHYSICAL_SM_COUNT: ContextVar[int | None] = ContextVar(
    "b12x_scoring_physical_sm_count", default=None
)


def scoring_physical_sm_count() -> int | None:
    """Return the physical SM count active during ``candidate_score_us`` evaluation."""
    return _SCORING_PHYSICAL_SM_COUNT.get()


@contextmanager
def _scoring_physical_sm_count_scope(physical_sm_count: int | None):
    if physical_sm_count is None:
        yield
        return
    token = _SCORING_PHYSICAL_SM_COUNT.set(int(physical_sm_count))
    try:
        yield
    finally:
        _SCORING_PHYSICAL_SM_COUNT.reset(token)


class ParameterBinding(str, Enum):
    COMPILE = "compile"
    RUNTIME = "runtime"


def _identity(value: object) -> str:
    if isinstance(value, FrozenMapping):
        value = value.to_dict()
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _same_value(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right


@dataclass(frozen=True, kw_only=True)
class Knob:
    """One parameter dimension, with its binding time and conditional values.

    A component may supply shape-dependent values through ``parameters`` on its
    tuning contract. Runtime binding is a contract: varying that parameter must
    not change the actual compiled-program keys for a fixed compile assignment.
    """

    name: str
    values: tuple[object, ...] | None
    binding: ParameterBinding = ParameterBinding.COMPILE
    when: FrozenMapping = FrozenMapping()
    otherwise: object = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.isidentifier():
            raise ValueError("kernel parameters require an identifier name")
        object.__setattr__(self, "binding", ParameterBinding(self.binding))
        if not isinstance(self.when, FrozenMapping):
            object.__setattr__(self, "when", FrozenMapping(self.when))
        if self.values is not None:
            object.__setattr__(self, "values", tuple(self.values))
            identities = tuple(_identity(value) for value in self.values)
            if not identities or len(identities) != len(set(identities)):
                raise ValueError("parameter values must be nonempty and unique")
        _identity(self.otherwise)

    def active(self, assignment: Mapping[str, object]) -> bool:
        return all(
            name in assignment and _same_value(assignment[name], value)
            for name, value in self.when.items()
        )


@dataclass(frozen=True, kw_only=True)
class ParameterSpace:
    """Finite axes with correctness and efficiency predicates.

    ``predicates`` always apply: correctness, resource limits, and dominance
    rules whose excluded assignments cannot win. ``efficiency_predicates`` are
    performance guesses that prune the default search; the audit effort lifts
    them.
    """

    knobs: tuple[Knob, ...]
    predicates: tuple[Callable[[Mapping[str, object]], bool], ...] = ()
    efficiency_predicates: tuple[Callable[[Mapping[str, object]], bool], ...] = ()
    autotune_effort: AutotuneEffort | str = AutotuneEffort.DEFAULT

    def __post_init__(self) -> None:
        object.__setattr__(self, "knobs", tuple(self.knobs))
        object.__setattr__(self, "predicates", tuple(self.predicates))
        object.__setattr__(
            self, "efficiency_predicates", tuple(self.efficiency_predicates)
        )
        object.__setattr__(
            self, "autotune_effort", AutotuneEffort(self.autotune_effort)
        )
        names = set()
        for knob in self.knobs:
            if knob.name in names or set(knob.when) - names:
                raise ValueError(
                    "conditional parameters must uniquely follow their dependencies"
                )
            if knob.values is None:
                raise ValueError(
                    f"plan did not resolve values for parameter {knob.name!r}"
                )
            names.add(knob.name)
        if not names:
            raise ValueError(
                "parameter spaces must identify at least their implementation"
            )
        object.__setattr__(
            self,
            "_active_efficiency",
            ()
            if self.autotune_effort is AutotuneEffort.AUDIT
            else self.efficiency_predicates,
        )

    @classmethod
    def create(
        cls,
        knobs: Iterable[Knob],
        *,
        values: Mapping[str, Iterable[object]] = FrozenMapping(),
        predicates: Iterable[Callable[[Mapping[str, object]], bool]] = (),
        efficiency_predicates: Iterable[Callable[[Mapping[str, object]], bool]] = (),
        autotune_effort: AutotuneEffort | str = AutotuneEffort.DEFAULT,
    ) -> ParameterSpace:
        """Resolve planner ranges while preserving the declared binding times."""
        knobs = tuple(knobs)
        if set(values) - {knob.name for knob in knobs}:
            raise ValueError("parameter-space provider returned undeclared dimensions")
        return cls(
            knobs=tuple(
                replace(knob, values=tuple(values[knob.name]))
                if knob.name in values
                else knob
                for knob in knobs
            ),
            predicates=tuple(predicates),
            efficiency_predicates=tuple(efficiency_predicates),
            autotune_effort=autotune_effort,
        )

    def _passes_predicates(self, assignment: Mapping[str, object]) -> bool:
        # Predicates must not mutate or retain the enumeration's working mapping.
        # An exception is a planner defect, not a reason to silently drop a choice.
        return all(predicate(assignment) for predicate in self.predicates) and all(
            predicate(assignment) for predicate in self._active_efficiency
        )

    def _passes_efficiency(self, assignment: Mapping[str, object]) -> bool:
        return all(predicate(assignment) for predicate in self._active_efficiency)

    def validate(self, assignment: Mapping[str, object]) -> None:
        if set(assignment) != {knob.name for knob in self.knobs}:
            raise ValueError(
                "assignment fields differ from the plan's parameter dimensions"
            )
        for knob in self.knobs:
            values = knob.values if knob.active(assignment) else (knob.otherwise,)
            if not any(_same_value(assignment[knob.name], value) for value in values):
                raise ValueError(
                    f"parameter {knob.name!r} is outside its eligible values"
                )
        if not all(predicate(assignment) for predicate in self.predicates):
            raise ValueError("assignment fails the plan's correctness predicates")
        if not self._passes_efficiency(assignment):
            raise ValueError("assignment fails the plan's efficiency predicates")

    def _product(
        self, index: int, assignment: dict[str, object]
    ) -> Iterator[dict[str, object]]:
        if index == len(self.knobs):
            yield assignment
            return
        knob = self.knobs[index]
        values = knob.values if knob.active(assignment) else (knob.otherwise,)
        for value in values:
            assignment[knob.name] = value
            yield from self._product(index + 1, assignment)
        del assignment[knob.name]

    def configurations(self) -> Iterator[FrozenMapping]:
        for assignment in self._product(0, {}):
            if self._passes_predicates(assignment):
                yield FrozenMapping(assignment)

    def compile_assignment(self, assignment: Mapping[str, object]) -> FrozenMapping:
        return FrozenMapping(
            {
                knob.name: assignment[knob.name]
                for knob in self.knobs
                if knob.binding is ParameterBinding.COMPILE
            }
        )

    def runtime_assignment(self, assignment: Mapping[str, object]) -> FrozenMapping:
        return FrozenMapping(
            {
                knob.name: assignment[knob.name]
                for knob in self.knobs
                if knob.binding is ParameterBinding.RUNTIME
            }
        )


@dataclass(frozen=True, kw_only=True)
class EligiblePlan(Generic[ConfigT]):
    space: ParameterSpace
    candidates: tuple[tuple[FrozenMapping, ConfigT], ...]
    cartesian_count: int
    legal_count: int

    @property
    def equivalent_count(self) -> int:
        return self.legal_count - len(self.candidates)


@dataclass(frozen=True, kw_only=True)
class TuningConfiguration(Generic[QueryT, ConfigT]):
    query: QueryT
    encoded_query: FrozenMapping
    device: DeviceIdentity | None
    space: ParameterSpace | None
    default: ConfigT
    pinned: ConfigT | None
    contract: TuningContract[QueryT, ConfigT]


@dataclass(frozen=True, kw_only=True)
class CollectiveGrid:
    """A payload interval and the coarse size band containing its representative."""

    upper_bytes: int
    band: int

    def __post_init__(self) -> None:
        if type(self.upper_bytes) is not int or self.upper_bytes <= 0:
            raise ValueError("collective grid upper_bytes must be a positive integer")
        if type(self.band) is not int or self.band < 0:
            raise ValueError("collective grid band must be a nonnegative integer")


@dataclass(frozen=True, kw_only=True)
class CollectiveBucket:
    """Compatible collective queries sharing a complete interval-winning configuration."""

    identity: Mapping[str, object]
    size_bytes: int
    limit: int
    grid: CollectiveGrid

    def __post_init__(self) -> None:
        if not isinstance(self.identity, Mapping) or not self.identity:
            raise ValueError("collective bucket identity must be a nonempty mapping")
        object.__setattr__(self, "identity", FrozenMapping(self.identity))
        _identity(self.identity)
        for name in ("size_bytes", "limit"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"collective bucket {name} must be a positive integer")
        if not isinstance(self.grid, CollectiveGrid):
            raise TypeError("collective bucket grid must be a CollectiveGrid")
        if self.size_bytes > self.grid.upper_bytes:
            raise ValueError("collective payload exceeds its grid interval")


_CONTRACT_CALLABLE_FIELDS = (
    "encode_query",
    "encode_config",
    "decode_config",
    "validate_query",
    "validate_config",
    "default_config",
    "parameters",
    "materialize",
    "equivalence_key",
    "collective_signature",
    "collective_bucket",
    "candidate_score_us",
)


def _encode_ast_value(value: object, seen: set[int]) -> object:
    """Serialize a constant or closure binding without addresses or host paths."""
    if value is None or type(value) in (bool, int, str):
        return (type(value).__name__, value)
    if type(value) is float:
        return ("float", repr(value))
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", bytes(value).hex())
    if isinstance(value, FrozenMapping):
        value = value.to_dict()
    if isinstance(value, Mapping):
        if id(value) in seen:
            return ("cycle", type(value).__qualname__)
        seen.add(id(value))
        try:
            items = [
                (_encode_ast_value(k, seen), _encode_ast_value(v, seen))
                for k, v in value.items()
            ]
            items.sort(key=lambda pair: json.dumps(pair[0], sort_keys=True))
            return ("mapping", items)
        finally:
            seen.remove(id(value))
    if isinstance(value, (tuple, list)):
        if id(value) in seen:
            return ("cycle", type(value).__qualname__)
        seen.add(id(value))
        try:
            return (
                type(value).__name__,
                [_encode_ast_value(item, seen) for item in value],
            )
        finally:
            seen.remove(id(value))
    if isinstance(value, (set, frozenset)):
        if id(value) in seen:
            return ("cycle", type(value).__qualname__)
        seen.add(id(value))
        try:
            items = [_encode_ast_value(item, seen) for item in value]
            items.sort(key=lambda item: json.dumps(item, sort_keys=True))
            return (type(value).__name__, items)
        finally:
            seen.remove(id(value))
    if isinstance(value, types.CodeType):
        return (
            "code",
            value.co_argcount,
            value.co_kwonlyargcount,
            value.co_varnames,
            value.co_names,
            value.co_freevars,
            value.co_code.hex(),
            _encode_ast_value(value.co_consts, seen),
        )
    if isinstance(value, Enum):
        return (
            "enum",
            type(value).__module__,
            type(value).__qualname__,
            _encode_ast_value(value.value, seen),
        )
    if (
        inspect.isfunction(value)
        or inspect.ismethod(value)
        or isinstance(value, functools.partial)
    ):
        if id(value) in seen:
            return ("cycle", getattr(value, "__qualname__", type(value).__qualname__))
        seen.add(id(value))
        try:
            return _describe_external_callable(value, seen)
        finally:
            seen.remove(id(value))
    return ("object", type(value).__module__, type(value).__qualname__)


def _describe_external_callable(target: object, seen: set[int]) -> object:
    """Fingerprint a callable outside the b12x package by AST or bytecode."""
    if isinstance(target, functools.partial):
        return (
            "partial",
            _describe_external_callable(target.func, seen),
            _encode_ast_value(target.args, seen),
            _encode_ast_value(target.keywords, seen),
        )
    if inspect.ismethod(target):
        owner = (
            target.__self__
            if inspect.isclass(target.__self__)
            else type(target.__self__)
        )
        return (
            "method",
            owner.__module__,
            owner.__qualname__,
            _describe_external_callable(target.__func__, seen),
        )
    unwrapped = inspect.unwrap(target)
    defaults = _encode_ast_value(getattr(unwrapped, "__defaults__", None), seen)
    kwdefaults = _encode_ast_value(getattr(unwrapped, "__kwdefaults__", None), seen)
    closure = []
    for cell in getattr(unwrapped, "__closure__", None) or ():
        try:
            closure.append(_encode_ast_value(cell.cell_contents, seen))
        except ValueError:
            closure.append(("empty_cell",))
    ast_dump = None
    if inspect.isfunction(unwrapped) or inspect.isclass(unwrapped):
        try:
            source = textwrap.dedent(inspect.getsource(unwrapped))
            ast_dump = ast.dump(ast.parse(source), include_attributes=False)
        except (OSError, TypeError, SyntaxError, IndentationError):
            ast_dump = None
    if ast_dump is not None:
        return (
            "ast",
            getattr(unwrapped, "__module__", None),
            getattr(unwrapped, "__qualname__", None),
            ast_dump,
            defaults,
            kwdefaults,
            closure,
        )
    code = getattr(unwrapped, "__code__", None)
    if isinstance(code, types.CodeType):
        return (
            "bytecode",
            getattr(unwrapped, "__module__", None),
            getattr(unwrapped, "__qualname__", None),
            _encode_ast_value(code, seen),
            defaults,
            kwdefaults,
            closure,
        )
    return (
        "callable",
        getattr(unwrapped, "__module__", type(unwrapped).__module__),
        getattr(unwrapped, "__qualname__", type(unwrapped).__qualname__),
    )


def _contract_source_fingerprint(contract: TuningContract) -> str:
    """Compute a deterministic AST and structure digest for a tuning contract."""
    from b12x._lib.source_dependencies import source_dependencies

    b12x_root = Path(__file__).resolve().parents[1]
    deps = source_dependencies(b12x_root)
    b12x_roots: set[tuple[str, Path]] = set()
    callable_records = []
    seen: set[int] = set()
    for field_name in _CONTRACT_CALLABLE_FIELDS:
        target = getattr(contract, field_name)
        if target is None:
            continue
        discovered: tuple[tuple[str, Path], ...] = ()
        try:
            discovered = deps.callable_sources(target)
        except (OSError, TypeError, ValueError):
            discovered = ()
        in_b12x = tuple(
            (module, path)
            for module, path in discovered
            if path.is_relative_to(b12x_root)
        )
        if in_b12x:
            b12x_roots.update(in_b12x)
            callable_records.append(
                (
                    field_name,
                    "b12x",
                    tuple(module for module, _ in in_b12x),
                    getattr(target, "__qualname__", type(target).__qualname__),
                )
            )
        else:
            callable_records.append(
                (field_name, _describe_external_callable(target, seen))
            )
    payload = {
        "component_id": contract.component_id,
        "query_schema_version": contract.query_schema_version,
        "config_schema_version": contract.config_schema_version,
        "semantic_version": contract.semantic_version,
        "candidate_contract_version": contract.candidate_contract_version,
        "query_fields": sorted(contract.query_fields),
        "config_fields": sorted(contract.config_fields),
        "knobs": [
            (
                knob.name,
                None if knob.values is None else _identity(knob.values),
                knob.binding.value,
                _identity(knob.when),
                _identity(knob.otherwise),
            )
            for knob in contract.knobs
        ],
        "callables": callable_records,
        "b12x_ast": deps.ast_fingerprint(tuple(sorted(b12x_roots)))
        if b12x_roots
        else None,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class TuningContract(Generic[QueryT, ConfigT]):
    component_id: str
    query_schema_version: int
    config_schema_version: int
    query_fields: frozenset[str]
    config_fields: frozenset[str]
    encode_query: Callable[[QueryT], Mapping[str, object]]
    encode_config: Callable[[ConfigT], Mapping[str, object]]
    decode_config: Callable[[FrozenMapping], ConfigT]
    validate_query: Callable[[QueryT, DeviceIdentity | None], None]
    validate_config: Callable[[QueryT, ConfigT, DeviceIdentity | None], None]
    default_config: Callable[[QueryT, DeviceIdentity | None], ConfigT]
    knobs: tuple[Knob, ...]
    semantic_version: int = 1
    candidate_contract_version: int = 1
    parameters: (
        Callable[
            [QueryT, DeviceIdentity | None],
            Mapping[str, Iterable[object]] | ParameterSpace,
        ]
        | None
    ) = None
    materialize: (
        Callable[[QueryT, DeviceIdentity | None, FrozenMapping], ConfigT] | None
    ) = None
    equivalence_key: (
        Callable[[QueryT, DeviceIdentity | None, ConfigT], object] | None
    ) = None
    collective_signature: Callable[[QueryT], Mapping[str, object]] | None = None
    collective_bucket: Callable[[QueryT], CollectiveBucket | None] | None = None
    candidate_score_us: (
        Callable[[QueryT, DeviceIdentity | None, ConfigT, float], float] | None
    ) = None
    _source_fingerprint: str | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def source_fingerprint(self) -> str:
        """Deterministic AST/source content digest of this contract and its b12x closure."""
        value = self._source_fingerprint
        if value is None:
            value = _contract_source_fingerprint(self)
            object.__setattr__(self, "_source_fingerprint", value)
        return value

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_.-]*", self.component_id):
            raise ValueError(f"invalid component ID {self.component_id!r}")
        for version in (
            self.query_schema_version,
            self.config_schema_version,
            self.semantic_version,
            self.candidate_contract_version,
        ):
            if type(version) is not int or version <= 0:
                raise ValueError("contract versions must be positive integers")
        for name in ("query_fields", "config_fields"):
            value = frozenset(getattr(self, name))
            if not value or any(
                not isinstance(item, str) or not item for item in value
            ):
                raise ValueError("contract fields must be nonempty strings")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "knobs", tuple(self.knobs))
        if not self.knobs:
            raise ValueError("contracts require at least an implementation knob")
        if self.parameters is None and any(knob.values is None for knob in self.knobs):
            raise ValueError("dynamic axes require a parameter-space provider")
        if self.candidate_score_us is not None and (
            self.collective_signature is not None or self.collective_bucket is not None
        ):
            raise ValueError(
                "candidate_score_us is not supported on collective tuning contracts"
            )

    def parameter_space(self, query, device) -> ParameterSpace:
        values = {} if self.parameters is None else self.parameters(query, device)
        if isinstance(values, ParameterSpace):
            return values
        return ParameterSpace.create(self.knobs, values=values)

    def configure(
        self, query, *, device, override=None, search=True
    ) -> TuningConfiguration:
        self.validate_query(query, device)
        encoded = FrozenMapping(self.encode_query(query))
        # A complete pin is authoritative; an unused default may not reject it.
        default = (
            override if override is not None else self.default_config(query, device)
        )
        self.validate_config(query, default, device)
        return TuningConfiguration(
            query=query,
            encoded_query=encoded,
            device=device,
            space=self.parameter_space(query, device) if search else None,
            default=default,
            pinned=override,
            contract=self,
        )

    def config_payload(self, config) -> FrozenMapping:
        return FrozenMapping(self.encode_config(config))

    def _lower(self, query, device, assignment):
        payload = FrozenMapping(assignment)
        config = (
            self.decode_config(payload)
            if self.materialize is None
            else self.materialize(query, device, payload)
        )
        self.validate_config(query, config, device)
        return config

    def lower(self, query, device, assignment):
        self.validate_query(query, device)
        self.parameter_space(query, device).validate(assignment)
        return self._lower(query, device, assignment)

    def iterate(self, configuration: TuningConfiguration) -> CandidateIterator:
        if configuration.contract is not self:
            raise ValueError("configuration belongs to another contract")
        if configuration.space is None:
            raise ValueError("candidate enumeration requires a search configuration")
        return CandidateIterator(configuration)

    def eligible_plan(self, query, device, *, eligible=None) -> EligiblePlan:
        configuration = self.configure(query, device=device)
        iterator = self.iterate(configuration)
        candidates = tuple(
            candidate
            for candidate in iterator
            if eligible is None or eligible(*candidate)
        )
        if not candidates:
            raise ValueError(f"no eligible configurations for {self.component_id}")
        return EligiblePlan(
            space=configuration.space,
            candidates=candidates,
            cartesian_count=iterator.cartesian_count,
            legal_count=iterator.legal_count,
        )

    def choices(self, query, device):
        yield from self.eligible_plan(query, device).candidates


class CandidateIterator:
    """A resumable product; each step performs at most one metadata action."""

    def __init__(self, configuration: TuningConfiguration):
        self.configuration = configuration
        self._product = configuration.space._product(0, {})
        self._seen = set()
        self.cartesian_count = 0
        self.legal_count = 0
        self.effective_count = 0
        self.payloads = {}
        self.done = False

    def step(self):
        if self.done:
            raise StopIteration
        cfg = self.configuration
        heuristic_only = cfg.space.autotune_effort is AutotuneEffort.OFF
        try:
            raw = next(self._product)
        except StopIteration:
            self.done = True
            if heuristic_only:
                raise ValueError(
                    f"heuristic default is excluded by {cfg.contract.component_id} parameter space"
                ) from None
            raise
        self.cartesian_count += 1
        if not cfg.space._passes_predicates(raw):
            return None
        assignment = FrozenMapping(raw)
        try:
            config = cfg.contract._lower(cfg.query, cfg.device, assignment)
        except ValueError:
            return None
        if heuristic_only:
            if config != cfg.default:
                return None
            self.done = True
        self.legal_count += 1
        payload = cfg.contract.config_payload(config)
        effective = (
            payload
            if cfg.contract.equivalence_key is None
            else cfg.contract.equivalence_key(cfg.query, cfg.device, config)
        )
        key = (
            pickle.dumps(effective, protocol=5)
            if type(effective) is FrozenMapping
            else _identity(effective)
        )
        if key in self._seen:
            return None
        self._seen.add(key)
        self.effective_count += 1
        self.payloads[id(config)] = payload
        return assignment, config

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            value = self.step()
            if value is not None:
                return value


@dataclass(frozen=True, kw_only=True)
class BackendConfig:
    backend: str

    @classmethod
    def from_config(cls, payload: FrozenMapping):
        if set(payload) != {"backend"} or not isinstance(payload["backend"], str):
            raise ValueError("fixed configs require exactly a string backend")
        return cls(backend=payload["backend"])

    def to_dict(self):
        return {"backend": self.backend}


def make_fixed_contract(*, component_id, query_type, backend) -> TuningContract:
    query_fields = frozenset(item.name for item in fields(query_type))

    def validate_query(query, device):
        if not isinstance(query, query_type):
            raise TypeError(f"query must be {query_type.__name__}")

    def validate_config(query, config, device):
        if not isinstance(config, BackendConfig):
            raise TypeError("config must be BackendConfig")
        if config.backend != backend:
            raise ValueError(f"unsupported {component_id} backend {config.backend!r}")

    return TuningContract(
        component_id=component_id,
        query_schema_version=22,
        config_schema_version=22,
        query_fields=query_fields,
        config_fields=frozenset({"backend"}),
        encode_query=lambda query: {
            name: getattr(query, name) for name in query_fields
        },
        encode_config=BackendConfig.to_dict,
        decode_config=BackendConfig.from_config,
        validate_query=validate_query,
        validate_config=validate_config,
        default_config=lambda query, device: BackendConfig(backend=backend),
        knobs=(Knob(name="backend", values=(backend,)),),
    )
