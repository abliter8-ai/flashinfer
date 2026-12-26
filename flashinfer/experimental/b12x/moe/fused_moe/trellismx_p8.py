"""Serve a prepared TrellisMX bundle through b12x's in-tree P8 runtime.

The P8 kernels (trellis stream decoded to E4M3 inside the MMA, UE8M0/32 scales
consumed by the tensor core) live in ``b12x.moe._shared.p8`` and are served by
``trellismx_p8_runtime.P8NativeTPMoE``. A consumer pins the in-tree backend
with :func:`trellismx_p8_runtime.in_tree_p8_backend` (the default) and attaches
the runtime to a prepared bundle with :func:`attach_trellismx_p8_runtime`,
which returns a new bundle that owns the runtime. External or out-of-tree
backends and compilers are not accepted. There is no module-level registry: the
runtime lives exactly as long as the attached bundle and what references it.

Attachment verifies the execution contract before anything runs:

* the pinned in-tree ``b12x.moe._shared.p8`` files hash to their pinned values
  (read and hashed on every attach) and contain the runtime's class and compile
  job factory;
* geometry, bitrate, SwiGLU limit 10, BF16 I/O and the coupled, deterministic
  reducer configuration, against the prepared record and the owning bundle's
  plan;
* every tensor the runtime hands its kernels as a raw pointer is contiguous,
  16-byte aligned, on the bundle's device and exactly as long as expected;
* the runtime reads the bundle's own W13/W2 carriers and logical UE8M0 planes in
  place (same storage, byte offset and length);
* its private repacked scale planes and its packed coupled-boundary vectors are
  byte-equal to the bundle's.

The runtime's resolved behavior settings (the attributes named by
``P8_OPTION_ATTRIBUTES``: RP2 row packing, direct-kernel limit and tile, FC1
schedule, grid policy and the rest) are recorded as
:class:`TrellisMxP8Options`. They are part of the attachment's identity and of
the P8 plan's query, so runtimes built from identical files under different
settings never share a plan identity. File hashes alone do not identify them.

Immutability. While attached, the verified tensors, the runtime's tensor
handles and its settings must not change. ``dataclasses.replace`` of the record
or of the expert bundle keeps the runtime only while every verified tensor,
record field and owner-plan field is unchanged; planning, binding and dispatch
reject a runtime whose handles or settings changed (host-side checks, no device
synchronization). In-place writes to tensor *contents* are not visible without
reading device memory: :func:`verify_trellismx_p8_attachment` re-checks them on
request. To change weights, scales or boundary vectors, detach the runtime,
prepare again, attach again and recapture every graph made from the bundle.

Serialization. An attachment owns live device programs and never leaves its
process. Pickling (or deep-copying) an attached bundle, a binding or a prepared
P8 state yields a :class:`TrellisMxP8Descriptor` in the attachment's place: it
keeps the backend declaration, contract, options, identity and program
declaration, owns no runtime and no programs, plans the same P8 plan with the
same compile jobs, and raises :class:`TrellisMxP8Unavailable` on any launch
instead of falling back to this package's arms. Attaching a runtime to a bundle
that carries a descriptor rebinds it and requires the same identity.

``fused_moe.plan_execution`` on an attached bundle plans and races P8 launch
configurations through b12x's tuning contract. The runtime states a required
``program_declaration``: a compile-job factory in the pinned in-tree P8 package
and the ``P8ProgramSpec`` it compiles from. Each capacity of the plan carries
that compile job, so preparation compiles the runtime's programs and checks
that every program a call launches was declared, as for any b12x plan, and a
compile needed after kernel resolution is frozen raises. Install every program
before capturing graphs that launch it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType

import torch

from b12x._lib.compile_plan import load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.scratch import scratch_buffer_spec, scratch_tensor
from b12x.preparation import (
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)
from b12x.preparation._efficiency import capture_autotune_effort
from b12x.preparation.types import (
    MemoryRequirements,
    PersistentMemory,
    Plan,
    _CompositePlan,
)

from b12x.moe._shared.p8.launch import (
    P8LaunchConfig,
    default_rp2_stride,
)
from b12x.moe._shared.p8.p8_coupled_scales import packed_boundary_views
from b12x.moe._shared.p8.plan import (
    P8ProgramSpec,
    launch_spec,
    p8_capacity_scratch_nbytes,
    supports_grouped_m16_1plane,
    validate_direct_arm_request,
)
from b12x.moe._shared.p8.rates import (
    decode_csf_block_payload_expert_chunk,
    decode_csf_block_payload_storage,
    expert_rate_sha256,
    per_expert_assignment_sha256,
    uniform_rate_assignment_sha256,
    validate_csf_block_payload_storage,
)
from b12x.moe._shared.p8.scratch import P8_ARENA_ALIGNMENT

from ._impl import (
    B12XFP4ExpertWeights,
    TPMoEFP4Binding,
    _e8m0_scale_to_w4a8_sfb_inplace,
    _PreparedW4A8TrellisWeights,
    _PreparedWeightRepresentation,
)
from .weights import PreparedExperts

__all__ = [
    "P8_BACKEND",
    "P8_OPTION_ATTRIBUTES",
    "P8_TUNING",
    "TrellisMxP8Attachment",
    "TrellisMxP8Backend",
    "TrellisMxP8Contract",
    "TrellisMxP8Descriptor",
    "TrellisMxP8IncompatibleError",
    "TrellisMxP8Options",
    "TrellisMxP8Query",
    "TrellisMxP8Unavailable",
    "attach_trellismx_p8_runtime",
    "detach_trellismx_p8_runtime",
    "prepare_trellismx_p8_external_experts",
    "release_trellismx_execution_state",
    "trellismx_p8_attachment",
    "verify_trellismx_p8_attachment",
]

#: Backend name of the fixed execution contract.
P8_BACKEND = "trellismx_p8"
#: GLM-5.3 ``silu-cap10``: the only activation the TrellisMX release declares.
_SWIGLU_LIMIT = 10.0
_REATTACH = (
    "detach it, prepare and attach again, and recapture every graph made from "
    "the bundle"
)


class TrellisMxP8IncompatibleError(ValueError):
    """A P8 runtime, backend or replacement does not match the prepared bundle."""


class TrellisMxP8Unavailable(RuntimeError):
    """A bundle deserialized from an attached one was asked to launch."""


def _digest(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# backend declaration
# --------------------------------------------------------------------------- #


_IN_TREE_P8_PACKAGE = "b12x"
_IN_TREE_P8_PREFIX = "moe/_shared/p8/"


@dataclass(frozen=True)
class TrellisMxP8Backend:
    """The in-tree P8 backend (``b12x.moe._shared.p8``), pinned by file content.

    ``package`` must be ``"b12x"`` and ``files`` maps package-relative paths
    under ``moe/_shared/p8/`` to the SHA-256 of their bytes; it must include
    the module that defines the runtime's class and its compile-job factory.
    ``upstream`` records provenance metadata and is not interpreted.
    """

    package: str
    files: Mapping[str, str] | tuple[tuple[str, str], ...]
    upstream: str = ""

    def __post_init__(self) -> None:
        package = self.package
        if (
            not isinstance(package, str)
            or not package
            or not all(part.isidentifier() for part in package.split("."))
        ):
            raise ValueError(f"backend package must be a module path; got {package!r}")
        if package != _IN_TREE_P8_PACKAGE:
            raise ValueError(
                f"P8 backend must be the in-tree {_IN_TREE_P8_PACKAGE!r} package; "
                f"external backend package {package!r} is not supported"
            )
        items = self.files.items() if isinstance(self.files, Mapping) else self.files
        pinned = {}
        for path, digest in items:
            text = str(path)
            relative = PurePosixPath(text)
            if (
                not text
                or "\\" in text
                or relative.is_absolute()
                or any(part in ("", ".", "..") for part in relative.parts)
            ):
                raise ValueError(
                    f"backend file paths must be package-relative; got {text!r}"
                )
            posix = relative.as_posix()
            if not posix.startswith(_IN_TREE_P8_PREFIX):
                raise ValueError(
                    f"P8 backend file {text!r} must live under {_IN_TREE_P8_PREFIX!r}"
                )
            digest = str(digest).lower()
            if len(digest) != 64 or any(
                char not in "0123456789abcdef" for char in digest
            ):
                raise ValueError(f"backend file {text!r} needs a SHA-256 hex digest")
            pinned[posix] = digest
        if not pinned:
            raise ValueError("a backend pins at least the runtime's own module")
        object.__setattr__(self, "files", tuple(sorted(pinned.items())))
        object.__setattr__(self, "upstream", str(self.upstream))

    @property
    def identity(self) -> str:
        """SHA-256 of the canonical ``{package, files}`` declaration.

        The file pin only: the runtime's resolved settings are part of the
        attachment's identity (:attr:`TrellisMxP8Attachment.identity`).
        """

        return _digest(
            {"package": self.package, "files": [list(item) for item in self.files]}
        )

    def root(self) -> Path:
        """The backend package's directory."""

        try:
            spec = importlib.util.find_spec(self.package)
        except (ImportError, ValueError) as error:
            raise TrellisMxP8IncompatibleError(
                f"P8 backend package {self.package!r} is not importable: {error}"
            ) from error
        locations = None if spec is None else spec.submodule_search_locations
        if not locations:
            raise TrellisMxP8IncompatibleError(
                f"P8 backend {self.package!r} is not an importable package"
            )
        return Path(next(iter(locations))).resolve()

    def verify(self, *, digests: Mapping[str, str] | None = None) -> None:
        """Read and hash every pinned file now; raise naming the first mismatch.

        Nothing is cached between calls, so a file replaced after one attach
        (whatever its size or modification time) fails the next. When
        ``digests`` provides SHA-256 digests freshly computed during the same
        attach, those entries are checked without re-reading disk; any path
        absent from ``digests`` is read and hashed from disk.
        """

        root = self.root()
        for path, expected in self.files:
            if digests is not None and path in digests:
                actual = digests[path]
            else:
                try:
                    data = (root / path).read_bytes()
                except OSError as error:
                    raise TrellisMxP8IncompatibleError(
                        f"P8 backend file {path!r} is missing under {root}"
                    ) from error
                actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise TrellisMxP8IncompatibleError(
                    f"P8 backend file {path!r} hashes to {actual}, but the "
                    f"declaration pins {expected}"
                )

    def relative_path(self, module_name: str) -> str:
        """The package-relative source file of ``module_name``."""

        module = sys.modules.get(module_name)
        source = getattr(module, "__file__", None)
        if source is None:
            raise TrellisMxP8IncompatibleError(
                f"the runtime's module {module_name!r} has no source file to pin"
            )
        try:
            return Path(source).resolve().relative_to(self.root()).as_posix()
        except ValueError as error:
            raise TrellisMxP8IncompatibleError(
                f"the runtime's module {module_name!r} ({source}) is not part of the "
                f"declared backend package {self.package!r}"
            ) from error


# --------------------------------------------------------------------------- #
# options, contract and identities
# --------------------------------------------------------------------------- #


#: Runtime attributes that select the P8 runtime's kernels, schedules and
#: storage. b12x's ``P8NativeTPMoE`` resolves them at construction from its
#: ``P8RuntimeOptions``; the runtime of local-inference-lab/b12x#342 resolved
#: them from its arguments and its environment. ``rp2_direct_tile_m``,
#: ``fc1_pipeline_stages`` and ``fc1_warps`` are not options: they are the
#: serving launch configuration's geometry, which a call that names no
#: ``P8LaunchConfig`` uses.
P8_OPTION_ATTRIBUTES = (
    "p8_down_remainder",
    "_dx2_phases",
    "p8_dx2_rowpack",
    "p8_input_rowpack",
    "rp2_direct_max_tokens",
    "rp2_direct_tile_m",
    "rp2_skip_input_clear",
    "p8_epi_par",
    "small_m_scheduler",
    "fc1_tile_n",
    "fc1_pipeline_stages",
    "fc1_warps",
    "fc1_broadcast_a",
    "prefill_chunk_tokens",
    "grid_policy",
    "compact_input_storage",
    "csf_inline_scales",
    "force_materialized",
    "mac_override",
)
_OPTION_TYPES = (bool, int, float, str, type(None))


def _check_option_type(
    name: str, value: object, *, error_cls: type[Exception], label: str
) -> None:
    if type(value) not in _OPTION_TYPES:
        raise error_cls(
            f"{label} {name} must be a bool, int, float, str or None; "
            f"got {type(value).__name__}"
        )


@dataclass(frozen=True)
class TrellisMxP8Options:
    """Resolved behavior settings of a P8 runtime, by attribute name.

    ``values`` maps names from ``P8_OPTION_ATTRIBUTES`` to plain values (bool,
    int, float, str or None). The attachment records the complete set read from
    the runtime; a consumer may pass a subset to
    :func:`attach_trellismx_p8_runtime` as the values it requires.
    """

    values: Mapping[str, object] | tuple[tuple[str, object], ...]

    def __post_init__(self) -> None:
        items = dict(
            self.values.items() if isinstance(self.values, Mapping) else self.values
        )
        unknown = sorted(set(items) - set(P8_OPTION_ATTRIBUTES))
        if unknown:
            raise ValueError(
                f"unknown P8 options {unknown}; the recorded ones are "
                f"{list(P8_OPTION_ATTRIBUTES)}"
            )
        for name, value in items.items():
            _check_option_type(name, value, error_cls=TypeError, label="P8 option")
        object.__setattr__(self, "values", tuple(sorted(items.items())))

    @classmethod
    def from_runtime(cls, runtime: object) -> "TrellisMxP8Options":
        """Every option in ``P8_OPTION_ATTRIBUTES`` as ``runtime`` resolved it."""

        values = {}
        for name in P8_OPTION_ATTRIBUTES:
            if name == "csf_inline_scales" and not hasattr(runtime, name):
                value: object = False
            else:
                value = _attribute(runtime, name)
            _check_option_type(
                name,
                value,
                error_cls=TrellisMxP8IncompatibleError,
                label="the P8 runtime's",
            )
            values[name] = value
        return cls(values)

    def as_dict(self) -> dict[str, object]:
        return dict(self.values)

    @property
    def identity(self) -> str:
        """SHA-256 of the canonical option values."""

        return _digest([list(item) for item in self.values])


@dataclass(frozen=True)
class TrellisMxP8Contract:
    """What the attached runtime executes; checked at attach, plan and dispatch."""

    device: torch.device
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    bits: int
    rate_set: tuple[str, ...] = ()
    io_dtype: torch.dtype = torch.bfloat16
    activation: str = "silu"
    swiglu_limit: float = _SWIGLU_LIMIT
    swiglu_clamp_after_silu: bool = False
    codebook: str = "procedural_npk"
    alphabet: str = "e4m3"
    scale_format: str = "e8m0_k32"

    def computation(self) -> dict[str, object]:
        """Every field but the device (a descriptor may be relocated)."""

        return {
            "num_experts": int(self.num_experts),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "top_k": int(self.top_k),
            "bits": int(self.bits),
            "rate_set": list(self.rate_set),
            "io_dtype": str(self.io_dtype).removeprefix("torch."),
            "activation": self.activation,
            "swiglu_limit": float(self.swiglu_limit),
            "swiglu_clamp_after_silu": bool(self.swiglu_clamp_after_silu),
            "codebook": self.codebook,
            "alphabet": self.alphabet,
            "scale_format": self.scale_format,
        }


@dataclass(frozen=True)
class _TensorIdentity:
    storage: int
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def of(cls, tensor: torch.Tensor) -> "_TensorIdentity":
        size = tensor.element_size()
        return cls(
            storage=tensor.untyped_storage().data_ptr(),
            offset=tensor.storage_offset() * size,
            nbytes=tensor.numel() * size,
            shape=tuple(tensor.shape),
            stride=tuple(tensor.stride()),
            dtype=tensor.dtype,
            device=tensor.device,
        )

    def extent(self) -> tuple[int, int, int, torch.device]:
        return (self.storage, self.offset, self.nbytes, self.device)

    def geometry(self) -> tuple:
        """What stays meaningful in another process: no address, no device."""

        return (self.offset, self.nbytes, self.shape, self.stride, self.dtype)


#: Prepared-record tensors the runtime depends on (directly or by value).
_RECORD_TENSORS = (
    "w13",
    "w2",
    "w13_scale",
    "w2_scale",
    "w13_sfb",
    "w2_sfb",
    "intermediate_rotations",
    "gate_suh",
    "up_suh",
    "down_svh",
)
#: Prepared-record fields that define the computation.
_RECORD_FIELDS = (
    "num_experts",
    "hidden_size",
    "intermediate_size",
    "params_dtype",
    "trellis_bits",
    "trellis_codebook",
    "trellis_alphabet",
    "per_expert_rates",
    "per_expert_assignment_digest",
    "trellis_exact_hadamard",
    "trellis_fp32_boundary",
    "trellis_pre_quantized_a",
    "source_format",
    "scale_format",
    "weight_layout",
    "w13_layout",
)
#: Bundle fields that must stay the prepared record's tensors.
_BUNDLE_ALIASES = (
    ("w1_fp4", "w13"),
    ("w2_fp4", "w2"),
    ("w1_blockscale", "w13_sfb"),
    ("w2_blockscale", "w2_sfb"),
)
#: Runtime tensors its kernels receive as raw 16-byte aligned pointers.
_RUNTIME_TENSORS = (
    "w13_stream",
    "w2_stream",
    "w13_scale_mx",
    "w2_scale_mx",
    "w13_sfb",
    "w2_sfb",
    "scale_component_packed",
)
#: Runtime launch-table tensors read as raw pointers for per-expert codec and address lookup.
_RUNTIME_TABLE_HANDLES = (
    "expert_rate",
    "w13_expert_base_upload",
    "w2_expert_base",
)
#: Runtime settings the attachment verifies and then holds fixed.
_RUNTIME_SETTINGS = (
    "device",
    "experts",
    "hidden",
    "intermediate",
    "topk",
    "trellis_bits",
    "rate_set",
    "alphabet",
    "per_expert_rates",
    "swiglu_limit",
    "full_coupled",
    "deterministic_output",
    "debug_capture",
    "compact_scale_storage",
)
_MISSING = object()


def _same_setting(current: object, recorded: object) -> bool:
    return type(current) is type(recorded) and bool(current == recorded)


def _entry_identity(
    backend: TrellisMxP8Backend,
    contract: TrellisMxP8Contract,
    options: TrellisMxP8Options,
) -> str:
    """Canonical identity digest for an attachment or descriptor."""

    resolved = dict(options.values)
    resolved.setdefault("csf_inline_scales", False)
    return _digest(
        {
            "backend": backend.identity,
            "contract": contract.computation(),
            "options": [list(item) for item in sorted(resolved.items())],
        }
    )


class _P8Entry:
    """What a live attachment and its deserialized descriptor share."""

    backend: TrellisMxP8Backend
    contract: TrellisMxP8Contract
    options: TrellisMxP8Options
    _fields: tuple[tuple[str, object], ...]
    programs: tuple[str, object]

    def program_spec(self) -> P8ProgramSpec:
        """The declaration a capacity's programs, arms and arena are derived from."""

        return self.programs[1]

    def compile_jobs(
        self, tokens: int, config: P8LaunchConfig | None = None
    ) -> tuple[CompileJob, ...]:
        """The compile job declaring the programs any call with 1 to ``tokens``
        rows launches under ``config``."""

        factory, metadata = self.programs
        return (
            CompileJob.create(
                factory,
                launch_spec(metadata, config),
                int(tokens),
                CompileJob.DEVICE_ORDINAL,
            ),
        )

    @property
    def identity(self) -> str:
        """SHA-256 of the backend pin, the contract (less the device) and the
        resolved options: equal identities execute the same computation with
        the same kernel selection."""

        return _entry_identity(self.backend, self.contract, self.options)

    def _check_fields(self, record: _PreparedW4A8TrellisWeights) -> None:
        for name, expected in self._fields:
            if getattr(record, name, None) != expected:
                raise TrellisMxP8IncompatibleError(
                    f"the attached P8 runtime was verified for {name}={expected!r}; got "
                    f"{getattr(record, name, None)!r}"
                )
        actual_alphabet = getattr(record, "trellis_alphabet", "e4m3")
        if actual_alphabet != self.contract.alphabet:
            raise TrellisMxP8IncompatibleError(
                "the attached P8 runtime was verified for "
                f"trellis_alphabet={self.contract.alphabet!r}; got {actual_alphabet!r}"
            )

    def check_owner(
        self, owner: B12XFP4ExpertWeights, record: _PreparedW4A8TrellisWeights
    ) -> None:
        """Raise unless the expert bundle and its plan execute this record."""

        plan = owner.plan
        contract = self.contract
        for name, actual, required in (
            ("source_format", owner.source_format, "trellismx"),
            ("io_dtype", plan.io_dtype, "bfloat16"),
            ("activation", plan.activation, contract.activation),
            ("quant_modes", plan.quant_modes, frozenset({"w4a8_mx"})),
            ("trellis_bits", plan.trellis_bits, contract.bits),
            ("trellis_codebook", plan.trellis_codebook, contract.codebook),
            ("num_experts", plan.num_experts, contract.num_experts),
            ("hidden_size", plan.hidden_size, contract.hidden_size),
            ("intermediate_size", plan.intermediate_size, contract.intermediate_size),
            ("intermediate_hadamard", plan.intermediate_hadamard, True),
            (
                "intermediate_hadamard_blocks",
                plan.intermediate_hadamard_blocks,
                (128, 128),
            ),
            ("w13_layout", plan.w13_layout, record.w13_layout),
        ):
            if actual != required:
                raise TrellisMxP8IncompatibleError(
                    f"the attached P8 runtime executes {name}={required!r}; the "
                    f"expert bundle's plan declares {actual!r}"
                )
        for bundle_name, record_name in _BUNDLE_ALIASES:
            if _TensorIdentity.of(getattr(owner, bundle_name)) != _TensorIdentity.of(
                getattr(record, record_name)
            ):
                raise TrellisMxP8IncompatibleError(
                    f"expert bundle field {bundle_name!r} is not the prepared "
                    f"{record_name!r} the P8 runtime was verified against"
                )


@dataclass(frozen=True, eq=False)
class TrellisMxP8Attachment(_P8Entry):
    """A verified runtime owned by one prepared TrellisMX record (live)."""

    runtime: object = field(repr=False)
    backend: TrellisMxP8Backend
    contract: TrellisMxP8Contract
    options: TrellisMxP8Options
    _tensors: tuple[tuple[str, _TensorIdentity], ...] = field(repr=False)
    _fields: tuple[tuple[str, object], ...] = field(repr=False)
    _handles: tuple[tuple[str, torch.Tensor], ...] = field(repr=False)
    _settings: tuple[tuple[str, object], ...] = field(repr=False)
    #: Device bytes the runtime holds beyond the bundle's own storage (its
    #: packed boundary vectors).
    resident_nbytes: int = 0
    #: Unique per attach, kept by its descriptors; keys the runtime's resident
    #: memory in every plan made from the bundle.
    token: str = ""
    #: ``(factory, metadata)`` of the compile job declaring the runtime's
    #: programs.
    programs: tuple[str, object] = ()  # type: ignore[assignment]
    #: Independent SHA-256 content digests for packed/adopted runtime storage.
    _content_digests: tuple[tuple[str, str], ...] = field(default=(), repr=False)

    #: A launchable attachment (a :class:`TrellisMxP8Descriptor` is not).
    live = True

    def require_live(self) -> "TrellisMxP8Attachment":
        return self

    def check_record(self, record: _PreparedW4A8TrellisWeights) -> None:
        """Raise unless ``record`` still holds every verified tensor and field."""

        for name, identity in self._tensors:
            value = getattr(record, name, None)
            if (
                not isinstance(value, torch.Tensor)
                or _TensorIdentity.of(value) != identity
            ):
                raise TrellisMxP8IncompatibleError(
                    f"the attached P8 runtime was verified against a different {name!r}; "
                    "detach it before replacing the prepared tensors"
                )
        self._check_fields(record)

    def check_runtime(self) -> None:
        """Raise unless the runtime still holds its verified handles and settings.

        Host-side attribute reads only (no device access, no synchronization).
        """

        runtime = self.runtime
        for name, handle in self._handles:
            if getattr(runtime, name, None) is not handle:
                raise TrellisMxP8IncompatibleError(
                    f"the attached P8 runtime's {name} was replaced after attachment; "
                    f"{_REATTACH}"
                )
        for name, recorded in self._settings:
            current = getattr(runtime, name, _MISSING)
            if current is _MISSING and name in (
                "csf_inline_scales",
                "per_expert_rates",
            ):
                current = False
            if not _same_setting(current, recorded):
                raise TrellisMxP8IncompatibleError(
                    f"the attached P8 runtime's {name} changed from {recorded!r} to "
                    f"{'<missing>' if current is _MISSING else repr(current)} after "
                    f"attachment; {_REATTACH}"
                )

    def __reduce__(self):
        # Never the runtime or its programs: another process gets the inert
        # descriptor (``__copy__`` keeps a shallow copy live in this process).
        return (
            TrellisMxP8Descriptor,
            (
                self.backend,
                self.contract,
                self.options,
                tuple((name, ident.geometry()) for name, ident in self._tensors),
                self._fields,
                self.resident_nbytes,
                self.token,
                self.programs,
                self._content_digests,
            ),
        )

    def __copy__(self) -> "TrellisMxP8Attachment":
        return self


@dataclass(frozen=True, eq=False)
class TrellisMxP8Descriptor(_P8Entry):
    """An attachment as it exists outside its process: identity, no runtime.

    Produced by pickling or deep-copying a :class:`TrellisMxP8Attachment` (and
    so anything that holds one). It plans the attached bundle's fixed-backend
    P8 plan, with the attachment's compile jobs, and binds. Planning fails at
    materialization with :class:`TrellisMxP8Unavailable`, because the runtime
    lives only in the process that attached it. It never falls back to this
    package's arms.
    """

    backend: TrellisMxP8Backend
    contract: TrellisMxP8Contract
    options: TrellisMxP8Options
    _geometry: tuple[tuple[str, tuple], ...] = field(repr=False)
    _fields: tuple[tuple[str, object], ...] = field(repr=False)
    resident_nbytes: int = 0
    token: str = ""
    programs: tuple[str, object] | None = None
    _content_digests: tuple[tuple[str, str], ...] = field(default=(), repr=False)

    live = False

    def _unavailable(self) -> TrellisMxP8Unavailable:
        return TrellisMxP8Unavailable(
            "this TrellisMX bundle was deserialized from one whose P8 runtime lives "
            "in the process that attached it; the descriptor it carries plans and "
            "binds but never launches. Run the call in that process, or attach a "
            "runtime here with attach_trellismx_p8_runtime (the same identity is "
            "required)"
        )

    @property
    def runtime(self):
        raise self._unavailable()

    def require_live(self):
        raise self._unavailable()

    def check_runtime(self) -> None:
        """Nothing to check: the descriptor owns no runtime and never launches."""

    def check_record(self, record: _PreparedW4A8TrellisWeights) -> None:
        """Raise unless ``record`` keeps the verified tensor layouts and fields."""

        for name, geometry in self._geometry:
            value = getattr(record, name, None)
            if (
                not isinstance(value, torch.Tensor)
                or _TensorIdentity.of(value).geometry() != geometry
            ):
                raise TrellisMxP8IncompatibleError(
                    f"the P8 descriptor was made for a different {name!r}"
                )
        self._check_fields(record)

    def __reduce__(self):
        return (
            TrellisMxP8Descriptor,
            (
                self.backend,
                self.contract,
                self.options,
                self._geometry,
                self._fields,
                self.resident_nbytes,
                self.token,
                self.programs,
                self._content_digests,
            ),
        )


def trellismx_p8_attachment(
    experts: PreparedExperts | B12XFP4ExpertWeights | None,
) -> TrellisMxP8Attachment | TrellisMxP8Descriptor | None:
    """What serves ``experts`` through P8: the live attachment, the inert
    descriptor of a deserialized bundle (``.live`` is False), or ``None``."""

    impl = experts._impl if isinstance(experts, PreparedExperts) else experts
    representation = getattr(impl, "representation", None)
    value = getattr(representation, "value", None)
    return getattr(value, "p8", None)


# --------------------------------------------------------------------------- #
# attach / detach / verify / release
# --------------------------------------------------------------------------- #


def _record(experts: PreparedExperts) -> _PreparedW4A8TrellisWeights:
    if not isinstance(experts, PreparedExperts):
        raise TypeError("a P8 runtime attaches to PreparedExperts from prepare_weights")
    impl = experts._impl
    if impl.source_format != "trellismx":
        raise TrellisMxP8IncompatibleError(
            "a P8 runtime serves prepared TrellisMX experts only; got "
            f"source_format={impl.source_format!r}"
        )
    record = getattr(impl.representation, "value", None)
    if not isinstance(record, _PreparedW4A8TrellisWeights):
        raise TrellisMxP8IncompatibleError(
            "the bundle does not carry the prepared TrellisMX W4A8 record"
        )
    return record


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrellisMxP8IncompatibleError(message)


def _attribute(runtime: object, name: str):
    try:
        return getattr(runtime, name)
    except AttributeError as error:
        raise TrellisMxP8IncompatibleError(
            f"the P8 runtime lacks the required attribute {name!r}"
        ) from error


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _launch_tensor(runtime: object, name: str, device: torch.device) -> torch.Tensor:
    """A runtime tensor its kernels read through a raw pointer, layout-checked."""

    tensor = _attribute(runtime, name)
    _require(
        isinstance(tensor, torch.Tensor), f"the P8 runtime's {name} must be a tensor"
    )
    _require(
        tensor.device == device,
        f"the P8 runtime's {name} lives on {tensor.device}, the bundle on {device}",
    )
    _require(
        tensor.is_contiguous(),
        f"the P8 runtime's {name} must be contiguous: its kernels read it through "
        "a raw pointer",
    )
    _require(
        tensor.data_ptr() % 16 == 0,
        f"the P8 runtime's {name} must start 16-byte aligned; it starts "
        f"{tensor.data_ptr() % 16} bytes past a boundary",
    )
    return tensor


def _launch_table(
    runtime: object,
    name: str,
    device: torch.device,
    *,
    expected_shape: tuple[int, ...],
    allowed_dtypes: tuple[torch.dtype, ...],
) -> torch.Tensor:
    """A runtime launch-table tensor read as a raw pointer, layout- and shape-checked."""

    tensor = _attribute(runtime, name)
    _require(
        isinstance(tensor, torch.Tensor), f"the P8 runtime's {name} must be a tensor"
    )
    _require(
        tensor.device == device,
        f"the P8 runtime's {name} lives on {tensor.device}, the bundle on {device}",
    )
    _require(
        tensor.is_contiguous(),
        f"the P8 runtime's {name} must be contiguous: its kernels read it through "
        "a raw pointer",
    )
    _require(
        tensor.dtype in allowed_dtypes,
        f"the P8 runtime's {name} must have dtype in {allowed_dtypes}; got {tensor.dtype}",
    )
    _require(
        tuple(tensor.shape) == expected_shape,
        f"the P8 runtime's {name} must have shape {expected_shape}; "
        f"got {tuple(tensor.shape)}",
    )
    align = tensor.element_size()
    _require(
        tensor.data_ptr() % align == 0,
        f"the P8 runtime's {name} must be {align}-byte aligned; it starts "
        f"{tensor.data_ptr() % align} bytes past a boundary",
    )
    return tensor


def _nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _same_extent(
    name: str, runtime_tensor: torch.Tensor, bundle_tensor: torch.Tensor
) -> None:
    _require(
        _TensorIdentity.of(runtime_tensor).extent()
        == _TensorIdentity.of(bundle_tensor).extent(),
        f"the P8 runtime's {name} does not read the bundle's own bytes in place "
        "(storage, byte offset and length must match)",
    )


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


def _same_bytes(
    name: str, runtime_tensor: torch.Tensor, expected: torch.Tensor
) -> None:
    # The runtime tensor is contiguous (``_launch_tensor``), so its linear bytes
    # are exactly what its kernels read. Compare in 16 MiB chunks so CUDA
    # torch.equal() does not allocate a full-size temporary boolean tensor when
    # verifying multi-hundred-MiB expert banks under tight VRAM budgets.
    msg = f"the P8 runtime's {name} differs from the prepared bundle's bytes"
    _require(_nbytes(runtime_tensor) == _nbytes(expected), msg)
    a = _bytes(runtime_tensor)
    b = _bytes(expected)
    _require(
        a.device == b.device,
        f"the P8 runtime's {name} lives on {a.device}, the bundle on {b.device}",
    )
    chunk = 16 * 1024 * 1024
    total = int(a.numel())
    for start in range(0, total, chunk):
        stop = min(total, start + chunk)
        _require(torch.equal(a[start:stop], b[start:stop]), msg)


def _tensor_bytes_sha256(
    tensor: torch.Tensor, *, chunk_bytes: int = 4 * 1024 * 1024
) -> str:
    """SHA-256 of ``tensor``'s linear bytes, hashed in bounded host chunks."""

    flat = _bytes(tensor)
    total = int(flat.numel())
    hasher = hashlib.sha256()
    for start in range(0, total, chunk_bytes):
        stop = min(total, start + chunk_bytes)
        hasher.update(memoryview(flat[start:stop].cpu().numpy()))
    return hasher.hexdigest()


def _packed_boundary(record: _PreparedW4A8TrellisWeights) -> torch.Tensor:
    """``cat(gate_up_suh, intermediate_scales, down_svh, coupled_signs)`` (fp16)."""

    local = int(record.intermediate_size)
    rotations = record.intermediate_rotations
    _require(
        rotations.ndim == 2
        and tuple(rotations.shape) == (int(record.num_experts), 6 * local),
        "the prepared bundle's intermediate_rotations must be unpacked 2D "
        f"[{(int(record.num_experts), 6 * local)}]; got {tuple(rotations.shape)}",
    )
    signs = rotations[:, 3 * local :]
    _require(
        bool(torch.equal(signs, signs[:1].expand_as(signs))),
        "the P8 runtime applies one coupled sign vector to every expert; the "
        "bundle's per-expert sign rows differ",
    )
    _require(
        bool(torch.equal(_bytes(record.gate_suh), _bytes(record.up_suh))),
        "the P8 runtime shares gate_up_suh between gate and up; the bundle's differ",
    )
    return torch.cat(
        (
            record.gate_suh.reshape(-1),
            rotations[:, : 3 * local].reshape(-1),
            record.down_svh.reshape(-1),
            signs[0].reshape(-1),
        )
    ).to(torch.float16)


def _verify_packed_boundary_slices(
    packed: torch.Tensor, record: _PreparedW4A8TrellisWeights
) -> None:
    """Verify a 1D packed coupled boundary against the record's separate suh/svh vectors."""

    try:
        gate_up_suh, _, down_svh, _ = packed_boundary_views(
            packed,
            experts=int(record.num_experts),
            hidden=int(record.hidden_size),
            intermediate=int(record.intermediate_size),
        )
    except ValueError as exc:
        raise TrellisMxP8IncompatibleError(
            f"the P8 runtime's scale_component_packed is invalid: {exc}"
        ) from exc
    _require(
        bool(torch.equal(_bytes(record.gate_suh), _bytes(record.up_suh))),
        "the P8 runtime shares gate_up_suh between gate and up; the bundle's differ",
    )
    _same_bytes("scale_component_packed", gate_up_suh, record.gate_suh)
    _same_bytes("scale_component_packed", down_svh, record.down_svh)


def _unpack_boundary_rotations(
    packed: torch.Tensor, *, experts: int, hidden: int, intermediate: int
) -> torch.Tensor:
    """Reconstruct ``[E, 6 * I]`` fp16 ``intermediate_rotations`` from packed boundary storage."""

    experts = int(experts)
    intermediate = int(intermediate)
    _, inter, _, signs_vec = packed_boundary_views(
        packed, experts=experts, hidden=hidden, intermediate=intermediate
    )
    signs = signs_vec.reshape(1, 3 * intermediate).expand(experts, 3 * intermediate)
    return torch.cat((inter, signs), dim=1).contiguous()


def _w4a8_sfb_to_logical_e8m0(
    sfb: torch.Tensor,
    *,
    weight_E: int,
    rows: int,
    k_dim: int,
    gated_half_rows: int | None = None,
) -> torch.Tensor:
    """Reconstruct logical ``uint8 [E, rows, k_dim // 32]`` UE8M0 scales from W4A8 SFB."""

    experts = int(weight_E)
    rows = int(rows)
    k_dim = int(k_dim)
    scale_cols = k_dim // 32
    nt = -(-rows // 256)
    kt = -(-k_dim // 128)
    full = (
        sfb.detach()
        .contiguous()
        .view(torch.uint8)
        .reshape(experts, nt, kt, 32, 8, 4)
        .permute(0, 1, 3, 4, 2, 5)
        .reshape(experts, nt * 256, kt * 4)
    )
    has_tail = nt * 256 != rows or kt * 4 != scale_cols
    if has_tail and gated_half_rows is not None:
        half = int(gated_half_rows)
        half_pad = -(-half // 128) * 128
        return torch.cat(
            (
                full[:, :half, :scale_cols],
                full[:, half_pad : half_pad + half, :scale_cols],
            ),
            dim=1,
        ).contiguous()
    return full[:, :rows, :scale_cols].contiguous()


def _validate_runtime_csf_payload(
    runtime: object,
    *,
    attr: str,
    name: str,
    tensor: torch.Tensor,
    experts: int,
    section_rows: int,
    columns: int,
    sections: int,
    device: torch.device,
) -> tuple[object, tuple[object, int, int]]:
    """Validate an inline-CSF runtime payload object and its backing storage."""

    from b12x._lib.quant.csf_blocks import CsfBlockPayload

    payload = getattr(runtime, attr, None)
    _require(
        isinstance(payload, CsfBlockPayload),
        f"csf_inline_scales requires runtime.{attr} to be a CsfBlockPayload",
    )
    _require(
        payload.quantization == "mxfp4"
        and payload.native_codes is True
        and int(payload.group_record_bytes) == 3
        and int(payload.destination) == 3
        and int(payload.sections) == int(sections)
        and int(payload.rows) == int(section_rows)
        and int(payload.columns) == int(columns)
        and int(payload.num_experts) == int(experts) * int(sections),
        f"the P8 runtime's {attr} geometry does not match the prepared bundle",
    )
    _require(
        isinstance(payload.storage, torch.Tensor) and payload.storage.device == device,
        f"the P8 runtime's {attr}.storage lives on "
        f"{getattr(payload.storage, 'device', None)}, the bundle on {device}",
    )
    try:
        validated = validate_csf_block_payload_storage(
            payload.storage,
            experts=experts,
            section_rows=section_rows,
            columns=columns,
            sections=sections,
        )
    except ValueError as error:
        raise TrellisMxP8IncompatibleError(
            f"the P8 runtime's {attr} has invalid CSF storage: {error}"
        ) from error
    _same_bytes(name, tensor, payload.storage)
    return payload, validated


def _verify_csf_scales_match_logical(
    name: str,
    storage: torch.Tensor,
    expected_scale: torch.Tensor,
    *,
    experts: int,
    section_rows: int,
    columns: int,
    sections: int,
    validated: tuple[object, int, int],
    chunk_experts: int = 16,
) -> None:
    """Decode inline CSF payload storage in bounded expert chunks and compare against logical scales."""

    expected_shape = (int(experts), int(sections) * int(section_rows), int(columns))
    _require(
        expected_scale.dtype == torch.uint8
        and tuple(expected_scale.shape) == expected_shape,
        f"the prepared bundle's logical scale plane for {name} must be uint8 "
        f"{expected_shape}; got {expected_scale.dtype} {tuple(expected_scale.shape)}",
    )
    step = max(1, int(chunk_experts))
    for e0 in range(0, int(experts), step):
        e1 = min(int(experts), e0 + step)
        try:
            decoded = decode_csf_block_payload_expert_chunk(
                storage,
                experts=experts,
                section_rows=section_rows,
                columns=columns,
                sections=sections,
                expert_start=e0,
                expert_end=e1,
                validated=validated,
            )
        except ValueError as error:
            raise TrellisMxP8IncompatibleError(
                f"the P8 runtime's {name} CSF payload failed decode: {error}"
            ) from error
        _require(
            bool(torch.equal(decoded, expected_scale[e0:e1])),
            f"the P8 runtime's {name} decoded CSF scales differ from the prepared bundle's bytes",
        )


def _check_content_digests(
    tensors: Mapping[str, torch.Tensor],
    expected_digests: Mapping[str, str] | None,
    names: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    """Hash ``names`` in bounded chunks and check against ``expected_digests`` when provided."""

    actual = tuple((name, _tensor_bytes_sha256(tensors[name])) for name in names)
    if expected_digests:
        for name, digest in actual:
            expected = expected_digests.get(name)
            if expected is not None:
                _require(
                    digest == expected,
                    f"the P8 runtime's {name} bytes changed after attachment; {_REATTACH}",
                )
    return actual


def _repacked(record: _PreparedW4A8TrellisWeights, name: str) -> torch.Tensor:
    """The W4A8 repack of the record's logical UE8M0 plane, computed again."""

    experts, hidden = int(record.num_experts), int(record.hidden_size)
    local = int(record.intermediate_size)
    if name == "w13_sfb":
        return _e8m0_scale_to_w4a8_sfb_inplace(
            record.w13_scale.clone(),
            weight_E=experts,
            rows=2 * local,
            k_dim=hidden,
            gated_half_rows=local,
        )
    return _e8m0_scale_to_w4a8_sfb_inplace(
        record.w2_scale.clone(), weight_E=experts, rows=hidden, k_dim=local
    )


def _verify_contents(
    runtime: object,
    record: _PreparedW4A8TrellisWeights,
    device: torch.device,
    *,
    repack: bool,
    packed_record: bool = False,
    content_digests: Mapping[str, str] | None = None,
) -> tuple[dict[str, torch.Tensor], tuple[tuple[str, str], ...]]:
    """Layout-check the runtime's raw-pointer tensors and compare their bytes.

    ``repack`` recomputes the repacked planes from the logical ones instead of
    trusting the record's (after attach the record holds the runtime's own).
    ``packed_record`` indicates that ``record`` already holds the adopted
    packed scales and 1D boundary (on descriptor rebind or explicit re-verify).
    Returns ``(tensors, content_digests)``.
    """

    tensors = {name: _launch_tensor(runtime, name, device) for name in _RUNTIME_TENSORS}
    compact_scales = bool(getattr(runtime, "compact_scale_storage", False))
    csf_inline = bool(getattr(runtime, "csf_inline_scales", False))
    experts = int(record.num_experts)
    hidden = int(record.hidden_size)
    local = int(record.intermediate_size)
    digests: tuple[tuple[str, str], ...] = ()
    runtime_per_expert = bool(getattr(runtime, "per_expert_rates", False))
    record_per_expert = bool(getattr(record, "per_expert_rates", False))
    _require(
        runtime_per_expert == record_per_expert,
        f"the P8 runtime has per_expert_rates={runtime_per_expert}, "
        f"the prepared bundle has per_expert_rates={record_per_expert}",
    )
    external_pool = bool(getattr(runtime, "external_stream_pool", False))
    has_any_table = any(hasattr(runtime, name) for name in _RUNTIME_TABLE_HANDLES)
    assignment_digest_entry: tuple[tuple[str, str], ...] = ()
    if runtime_per_expert or has_any_table:
        table_specs = (
            ("expert_rate", (experts,), (torch.int32,)),
            ("w13_expert_base_upload", (2 * experts,), (torch.int64,)),
            ("w2_expert_base", (experts,), (torch.int64,)),
        )
        for t_name, expected_shape, allowed_dtypes in table_specs:
            tensors[t_name] = _launch_table(
                runtime,
                t_name,
                device,
                expected_shape=expected_shape,
                allowed_dtypes=allowed_dtypes,
            )
        if external_pool:
            # Dynamic external-pool offloaders update w13_expert_base_upload
            # and w2_expert_base in-place per step/layer while keeping the
            # int64 table handles and immutable expert_rate codes fixed.
            for base_name in ("w13_expert_base_upload", "w2_expert_base"):
                base_tbl = tensors[base_name]
                misaligned = (base_tbl >= 0) & ((base_tbl & 3) != 0)
                _require(
                    not bool(misaligned.any().item()),
                    f"the P8 runtime's {base_name} offsets must be multiples of 4 "
                    "uint32 words (16-byte aligned) for cp.async loads",
                )
            actual_rate_digest = expert_rate_sha256(tensors["expert_rate"])
            expected_rate_digest = getattr(record, "per_expert_assignment_digest", None)
            _require(
                isinstance(expected_rate_digest, str)
                and len(expected_rate_digest) == 64,
                "external-pool P8 attachment requires a canonical expert-rate digest "
                "on the prepared bundle; prepare the bundle via "
                "prepare_trellismx_p8_external_experts",
            )
            _require(
                actual_rate_digest == expected_rate_digest,
                "the P8 runtime's expert_rate digest does not match the prepared "
                "external-pool bundle (expert_rate mismatch or external-vs-resident "
                "bundle mismatch)",
            )
            if content_digests and "expert_rate" in content_digests:
                _require(
                    actual_rate_digest == content_digests["expert_rate"],
                    "the P8 runtime's expert_rate table changed after attachment; "
                    f"{_REATTACH}",
                )
            assignment_digest_entry = (("expert_rate", actual_rate_digest),)
        else:
            actual_assignment = per_expert_assignment_sha256(
                tensors["expert_rate"],
                tensors["w13_expert_base_upload"],
                tensors["w2_expert_base"],
            )
            if runtime_per_expert:
                expected_assignment = getattr(
                    record, "per_expert_assignment_digest", None
                )
                _require(
                    isinstance(expected_assignment, str)
                    and len(expected_assignment) == 64,
                    "per-expert P8 attachment requires a canonical assignment digest on "
                    "the prepared bundle; prepare the bundle again",
                )
            else:
                expected_assignment = uniform_rate_assignment_sha256(
                    experts=experts,
                    hidden=hidden,
                    intermediate=local,
                    trellis_bits=int(record.trellis_bits),
                )
            _require(
                actual_assignment == expected_assignment,
                "the P8 runtime's per-expert rate/base tables do not match the prepared "
                "bundle's expert-to-weight assignment",
            )
            if content_digests and "per_expert_assignment" in content_digests:
                _require(
                    actual_assignment == content_digests["per_expert_assignment"],
                    "the P8 runtime's expert assignment tables changed after attachment; "
                    f"{_REATTACH}",
                )
            assignment_digest_entry = (("per_expert_assignment", actual_assignment),)
    if external_pool:
        _same_extent("w13_stream", tensors["w13_stream"], record.w13)
        _same_extent("w2_stream", tensors["w2_stream"], record.w2)
    elif runtime_per_expert:
        _same_bytes("w13_stream", tensors["w13_stream"], record.w13)
        _same_bytes("w2_stream", tensors["w2_stream"], record.w2)
    else:
        _same_extent("w13_stream", tensors["w13_stream"], record.w13)
        _same_extent("w2_stream", tensors["w2_stream"], record.w2)
    if csf_inline:
        _require(
            _TensorIdentity.of(tensors["w13_scale_mx"]).extent()
            == _TensorIdentity.of(tensors["w13_sfb"]).extent()
            and _TensorIdentity.of(tensors["w2_scale_mx"]).extent()
            == _TensorIdentity.of(tensors["w2_sfb"]).extent(),
            "the P8 runtime's csf_inline_scales requires w13_scale_mx and "
            "w2_scale_mx to alias w13_sfb and w2_sfb",
        )
        csf_specs = (
            ("w13_csf_payload", "w13_sfb", "w13_scale", local, hidden // 32, 2),
            ("w2_csf_payload", "w2_sfb", "w2_scale", hidden, local // 32, 1),
        )
        validated_payloads = []
        for p_attr, t_name, s_name, sec_rows, cols, sections in csf_specs:
            payload, validated = _validate_runtime_csf_payload(
                runtime,
                attr=p_attr,
                name=t_name,
                tensor=tensors[t_name],
                experts=experts,
                section_rows=sec_rows,
                columns=cols,
                sections=sections,
                device=device,
            )
            validated_payloads.append(
                (t_name, s_name, payload, validated, sec_rows, cols, sections)
            )
        if repack or packed_record or external_pool:
            _same_bytes("w13_sfb", tensors["w13_sfb"], record.w13_sfb)
            _same_bytes("w13_sfb", tensors["w13_sfb"], record.w13_scale)
            _same_bytes("w2_sfb", tensors["w2_sfb"], record.w2_sfb)
            _same_bytes("w2_sfb", tensors["w2_sfb"], record.w2_scale)
            _same_bytes(
                "scale_component_packed",
                tensors["scale_component_packed"],
                record.intermediate_rotations,
            )
            _verify_packed_boundary_slices(tensors["scale_component_packed"], record)
            digests = _check_content_digests(
                tensors,
                content_digests,
                ("w13_sfb", "w2_sfb", "scale_component_packed"),
            )
        else:
            for (
                t_name,
                s_name,
                payload,
                validated,
                sec_rows,
                cols,
                sections,
            ) in validated_payloads:
                _verify_csf_scales_match_logical(
                    t_name,
                    payload.storage,
                    getattr(record, s_name),
                    experts=experts,
                    section_rows=sec_rows,
                    columns=cols,
                    sections=sections,
                    validated=validated,
                )
            _same_bytes(
                "scale_component_packed",
                tensors["scale_component_packed"],
                _packed_boundary(record),
            )
            digests = _check_content_digests(
                tensors, None, ("w13_sfb", "w2_sfb", "scale_component_packed")
            )
    elif compact_scales:
        _require(
            _TensorIdentity.of(tensors["w13_scale_mx"]).extent()
            == _TensorIdentity.of(tensors["w13_sfb"]).extent()
            and _TensorIdentity.of(tensors["w2_scale_mx"]).extent()
            == _TensorIdentity.of(tensors["w2_sfb"]).extent(),
            "the P8 runtime's compact_scale_storage requires w13_scale_mx and "
            "w2_scale_mx to alias w13_sfb and w2_sfb",
        )
        if repack or packed_record or external_pool:
            _same_bytes("w13_sfb", tensors["w13_sfb"], record.w13_sfb)
            _same_bytes("w13_sfb", tensors["w13_sfb"], record.w13_scale)
            _same_bytes("w2_sfb", tensors["w2_sfb"], record.w2_sfb)
            _same_bytes("w2_sfb", tensors["w2_sfb"], record.w2_scale)
            _same_bytes(
                "scale_component_packed",
                tensors["scale_component_packed"],
                record.intermediate_rotations,
            )
            _verify_packed_boundary_slices(tensors["scale_component_packed"], record)
            digests = _check_content_digests(
                tensors,
                content_digests,
                ("w13_sfb", "w2_sfb", "scale_component_packed"),
            )
        else:
            for name in ("w13_sfb", "w2_sfb"):
                _same_bytes(name, tensors[name], getattr(record, name))
                _same_bytes(name, tensors[name], _repacked(record, name))
            _same_bytes(
                "scale_component_packed",
                tensors["scale_component_packed"],
                _packed_boundary(record),
            )
            digests = _check_content_digests(
                tensors, None, ("w13_sfb", "w2_sfb", "scale_component_packed")
            )
    else:
        if bool(getattr(runtime, "per_expert_rates", False)):
            _same_bytes("w13_scale_mx", tensors["w13_scale_mx"], record.w13_scale)
            _same_bytes("w2_scale_mx", tensors["w2_scale_mx"], record.w2_scale)
        else:
            _same_extent("w13_scale_mx", tensors["w13_scale_mx"], record.w13_scale)
            _same_extent("w2_scale_mx", tensors["w2_scale_mx"], record.w2_scale)
        for name in ("w13_sfb", "w2_sfb"):
            expected = _repacked(record, name) if repack else getattr(record, name)
            _same_bytes(name, tensors[name], expected)
        _same_bytes(
            "scale_component_packed",
            tensors["scale_component_packed"],
            _packed_boundary(record),
        )
    return tensors, digests + assignment_digest_entry


def _check_activation(experts: PreparedExperts) -> None:
    activation = experts.plan.activation
    _require(
        activation.nonlinearity == "silu"
        and activation.swiglu_limit == _SWIGLU_LIMIT
        and not activation.swiglu_clamp_after_silu
        and activation.swiglu_alpha in (None, 1.0)
        and activation.swiglu_beta in (None, 0.0)
        and activation.io_dtype == torch.bfloat16,
        "a P8 runtime serves BF16 silu-cap10 TrellisMX plans; the bundle declares "
        f"{activation}",
    )


def _check_declared_options(
    declared: TrellisMxP8Options | Mapping[str, object],
    resolved: TrellisMxP8Options,
) -> None:
    if not isinstance(declared, TrellisMxP8Options):
        declared = TrellisMxP8Options(declared)
    actual = resolved.as_dict()
    for name, value in declared.values:
        _require(
            _same_setting(actual[name], value),
            f"the P8 runtime resolved {name}={actual[name]!r}; the consumer "
            f"declares {value!r}",
        )


def attach_trellismx_p8_runtime(
    experts: PreparedExperts,
    runtime: object,
    *,
    backend: TrellisMxP8Backend | None = None,
    options: TrellisMxP8Options | Mapping[str, object] | None = None,
) -> PreparedExperts:
    """Return a copy of ``experts`` that owns ``runtime`` and executes through it.

    ``experts`` is not modified. ``backend`` defaults to
    :func:`trellismx_p8_runtime.in_tree_p8_backend`; only the in-tree
    ``b12x.moe._shared.p8`` backend is accepted. ``options``, when given, are
    runtime settings (names from ``P8_OPTION_ATTRIBUTES``) the runtime must
    have resolved; the complete resolved set is recorded either way. A bundle
    that carries the descriptor of a deserialized attachment is rebound, and
    the new attachment must have the descriptor's identity. Raises
    :class:`TrellisMxP8IncompatibleError` naming the first mismatch. Compares
    device tensors once, so it must run outside CUDA graph capture.
    """

    fresh_digests: Mapping[str, str] | None = None
    if backend is None:
        from .trellismx_p8_runtime import _in_tree_p8_backend_for_attach

        backend, fresh_digests = _in_tree_p8_backend_for_attach()
    if not isinstance(backend, TrellisMxP8Backend):
        raise TypeError("backend must be a TrellisMxP8Backend")
    record = _record(experts)
    impl = experts._impl
    previous = record.p8
    if isinstance(previous, TrellisMxP8Attachment):
        raise TrellisMxP8IncompatibleError(
            "the bundle already owns a P8 runtime; detach it first"
        )
    if _capturing():
        raise RuntimeError("attach a P8 runtime outside CUDA graph capture")
    _check_activation(experts)

    backend.verify(digests=fresh_digests)
    module_path = backend.relative_path(type(runtime).__module__)
    _require(
        module_path in dict(backend.files),
        f"the runtime's module {module_path!r} is not among the pinned backend files",
    )

    device = impl.w1_fp4.device
    runtime_rate_set = (
        tuple(_attribute(runtime, "rate_set"))
        if hasattr(runtime, "rate_set")
        else (f"k{int(record.trellis_bits)}",)
    )
    runtime_alphabet = str(getattr(runtime, "alphabet", "e4m3"))
    contract = TrellisMxP8Contract(
        device=device,
        num_experts=impl.num_experts,
        hidden_size=impl.hidden_size,
        intermediate_size=impl.intermediate_size,
        top_k=int(_attribute(runtime, "topk")),
        bits=int(record.trellis_bits),
        rate_set=runtime_rate_set,
        alphabet=runtime_alphabet,
    )
    _require(
        getattr(record, "trellis_alphabet", "e4m3") == runtime_alphabet,
        f"the P8 runtime's alphabet={runtime_alphabet!r} does not match the "
        f"bundle's {getattr(record, 'trellis_alphabet', 'e4m3')!r}",
    )
    _require(
        torch.device(_attribute(runtime, "device")) == device,
        f"the P8 runtime lives on {_attribute(runtime, 'device')}, the bundle on {device}",
    )
    for name, expected in (
        ("experts", contract.num_experts),
        ("hidden", contract.hidden_size),
        ("intermediate", contract.intermediate_size),
        ("trellis_bits", contract.bits),
    ):
        actual = _attribute(runtime, name)
        _require(
            int(actual) == int(expected),
            f"the P8 runtime's {name}={actual} does not match the bundle's {expected}",
        )
    _require(
        float(_attribute(runtime, "swiglu_limit")) == _SWIGLU_LIMIT,
        "the P8 runtime must clamp SwiGLU at 10.0 (silu-cap10); got "
        f"{_attribute(runtime, 'swiglu_limit')}",
    )
    for name, expected in (
        ("full_coupled", True),
        ("deterministic_output", True),
        ("debug_capture", False),
    ):
        _require(
            bool(_attribute(runtime, name)) is expected,
            f"the P8 runtime needs {name}={expected} to serve fused_moe bindings",
        )
    compact_scales = _attribute(runtime, "compact_scale_storage")
    _require(
        type(compact_scales) is bool,
        f"the P8 runtime's compact_scale_storage must be a bool; got {compact_scales!r}",
    )
    csf_inline = getattr(runtime, "csf_inline_scales", False)
    _require(
        type(csf_inline) is bool,
        f"the P8 runtime's csf_inline_scales must be a bool; got {csf_inline!r}",
    )
    _require(callable(runtime), "the P8 runtime must be callable")
    resolved = TrellisMxP8Options.from_runtime(runtime)
    if options is not None:
        _check_declared_options(options, resolved)
    programs = _program_declaration(runtime, backend)

    expected_identity = _entry_identity(backend, contract, resolved)
    if isinstance(previous, TrellisMxP8Descriptor):
        previous.check_record(record)
        _require(
            previous.identity == expected_identity,
            "the runtime differs from the one this deserialized bundle was attached "
            f"to (identity {expected_identity}, the descriptor's "
            f"{previous.identity})",
        )
        previous_packed = csf_inline or compact_scales
        _require(
            (record.intermediate_rotations.ndim == 1) == previous_packed,
            "the runtime's scale/boundary packing mode differs from the "
            "deserialized bundle's saved representation",
        )
        previous_digests = dict(previous._content_digests)
    else:
        previous_packed = False
        previous_digests = None

    tensors, content_digests = _verify_contents(
        runtime,
        record,
        device,
        repack=False,
        packed_record=previous_packed,
        content_digests=previous_digests,
    )

    # The runtime repacked its own copy of both UE8M0 planes, byte-identical to
    # the bundle's (checked above). The attached bundle holds the runtime's
    # copies instead of its own, so one copy stays resident once the caller
    # drops the unattached bundle. When compact_scale_storage is active on a
    # full-coupled runtime, the unreferenced logical UE8M0 planes and unpacked
    # rotation matrix also alias the runtime's repacked SFB and packed boundary
    # storage so no duplicate device allocations remain resident.
    external_pool = bool(getattr(runtime, "external_stream_pool", False))
    if csf_inline:
        adopted = {
            "w13_sfb": tensors["w13_sfb"],
            "w2_sfb": tensors["w2_sfb"],
            "w13_scale": tensors["w13_sfb"],
            "w2_scale": tensors["w2_sfb"],
            "intermediate_rotations": tensors["scale_component_packed"],
        }
        if bool(getattr(runtime, "per_expert_rates", False)) and not external_pool:
            adopted["w13"] = _adopt("w13_stream", tensors["w13_stream"], record.w13)
            adopted["w2"] = _adopt("w2_stream", tensors["w2_stream"], record.w2)
    else:
        adopted = {
            name: _adopt(name, tensors[name], getattr(record, name))
            for name in ("w13_sfb", "w2_sfb")
        }
        if bool(getattr(runtime, "per_expert_rates", False)) and not external_pool:
            adopted["w13"] = _adopt("w13_stream", tensors["w13_stream"], record.w13)
            adopted["w2"] = _adopt("w2_stream", tensors["w2_stream"], record.w2)
            if not compact_scales:
                adopted["w13_scale"] = _adopt(
                    "w13_scale_mx", tensors["w13_scale_mx"], record.w13_scale
                )
                adopted["w2_scale"] = _adopt(
                    "w2_scale_mx", tensors["w2_scale_mx"], record.w2_scale
                )
        if compact_scales:
            adopted["w13_scale"] = _adopt(
                "w13_sfb", tensors["w13_sfb"], record.w13_scale
            )
            adopted["w2_scale"] = _adopt("w2_sfb", tensors["w2_sfb"], record.w2_scale)
            adopted["intermediate_rotations"] = tensors["scale_component_packed"]
    final_tensors = {
        name: adopted.get(name, getattr(record, name)) for name in _RECORD_TENSORS
    }
    shared = {_TensorIdentity.of(tensor).storage for tensor in final_tensors.values()}
    private = {}
    for name in ("w13_sfb", "w2_sfb", "scale_component_packed"):
        storage = tensors[name].untyped_storage()
        if storage.data_ptr() not in shared:
            private[storage.data_ptr()] = storage.nbytes()

    attachment = TrellisMxP8Attachment(
        runtime=runtime,
        backend=backend,
        contract=contract,
        options=resolved,
        _tensors=tuple(
            (name, _TensorIdentity.of(final_tensors[name])) for name in _RECORD_TENSORS
        ),
        _fields=tuple((name, getattr(record, name)) for name in _RECORD_FIELDS),
        _handles=tuple((name, tensors[name]) for name in _RUNTIME_TENSORS)
        + tuple(
            (name, tensors[name]) for name in _RUNTIME_TABLE_HANDLES if name in tensors
        ),
        _settings=tuple(
            (name, _attribute(runtime, name))
            for name in _RUNTIME_SETTINGS
            if name not in ("rate_set", "alphabet", "per_expert_rates")
            or hasattr(runtime, name)
        )
        + (
            ()
            if hasattr(runtime, "per_expert_rates")
            else (("per_expert_rates", False),)
        )
        + resolved.values,
        resident_nbytes=sum(private.values()),
        token=uuid.uuid4().hex,
        programs=programs,
        _content_digests=content_digests,
    )
    return _with_record(experts, replace(record, p8=attachment, **adopted))


def prepare_trellismx_p8_external_experts(
    runtime: object,
    metadata: Mapping[str, object],
    *,
    top_k: int,
    global_intermediate_size: int | None = None,
    backend: TrellisMxP8Backend | None = None,
    options: TrellisMxP8Options | Mapping[str, object] | None = None,
) -> PreparedExperts:
    """Build and attach a ``PreparedExperts`` bundle directly from an external-pool P8 runtime.

    Avoids materializing multi-gigabyte trellis streams or unpacked UE8M0 planes on device:
    trellis weights alias ``runtime.w13_stream`` / ``runtime.w2_stream`` (e.g. a Helios
    ``DEVICE_POOL``), while inline-CSF or compact scales and coupled boundary vectors alias
    ``runtime``'s already-resident buffers.

    External-pool mode requires ``per_expert_rates=True`` (uniform-rate stagers remain
    single-layer clamped) and ``csf_inline_scales=True`` or ``compact_scale_storage=True``.
    :func:`verify_trellismx_p8_attachment` pins the external pool handle/extent, ``int64``
    base-table handles and 4-``uint32``-word (16-byte) offset alignment, the immutable
    ``expert_rate`` digest, and SFB/boundary content digests — not dynamically paged pool
    payload bytes.
    """
    from ._impl import (
        PreparedWeightLayout,
        _TRELLISMX_PRE_QUANTIZED_A,
    )
    from .trellismx import TrellisMxBoundaryOps, TrellisMxMetadata, plan_trellismx

    if not bool(getattr(runtime, "external_stream_pool", False)):
        raise ValueError(
            "prepare_trellismx_p8_external_experts requires a P8 runtime with external_stream_pool=True"
        )
    csf_inline = bool(getattr(runtime, "csf_inline_scales", False))
    compact_scales = bool(getattr(runtime, "compact_scale_storage", False))
    if not (csf_inline or compact_scales):
        raise ValueError(
            "prepare_trellismx_p8_external_experts requires "
            "runtime.csf_inline_scales=True or runtime.compact_scale_storage=True"
        )
    experts = int(_attribute(runtime, "experts"))
    hidden = int(_attribute(runtime, "hidden"))
    local = int(_attribute(runtime, "intermediate"))
    runtime_topk = int(_attribute(runtime, "topk"))
    if int(top_k) != runtime_topk:
        raise ValueError(
            f"top_k={int(top_k)} does not match P8 runtime topk={runtime_topk}"
        )
    meta = TrellisMxMetadata.from_sidecar(
        metadata,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=local,
        top_k=top_k,
        global_intermediate_size=global_intermediate_size,
    )
    outer_plan = plan_trellismx(meta)
    impl_plan = outer_plan._impl
    packed = _attribute(runtime, "scale_component_packed")
    gate_up_suh_vec, _, down_svh_vec, _ = packed_boundary_views(
        packed, experts=experts, hidden=hidden, intermediate=local
    )
    gate_suh = gate_up_suh_vec
    up_suh = gate_up_suh_vec
    down_svh = down_svh_vec
    boundary = TrellisMxBoundaryOps(
        hidden_size=hidden,
        intermediate_size=local,
        bits=int(meta.bits),
        gate_up_suh=gate_up_suh_vec,
        down_svh=down_svh_vec,
    )
    unit = _attribute(runtime, "ones")
    w13_stream = _attribute(runtime, "w13_stream").view(torch.int16)
    w2_stream = _attribute(runtime, "w2_stream").view(torch.int16)
    w13_sfb = _attribute(runtime, "w13_sfb")
    w2_sfb = _attribute(runtime, "w2_sfb")
    runtime_per_expert = bool(getattr(runtime, "per_expert_rates", False))
    # External-pool base tables are mutated in-place dynamically; pin only the
    # immutable expert_rate digest so verify_trellismx_p8_attachment() remains
    # valid after dynamic pool offsets are populated.
    assignment_digest = (
        expert_rate_sha256(_attribute(runtime, "expert_rate"))
        if runtime_per_expert
        else None
    )
    value = _PreparedW4A8TrellisWeights(
        w13=w13_stream,
        w2=w2_stream,
        w13_scale=w13_sfb,
        w2_scale=w2_sfb,
        w13_sfb=w13_sfb,
        w2_sfb=w2_sfb,
        intermediate_rotations=packed,
        gate_suh=gate_suh,
        up_suh=up_suh,
        down_svh=down_svh,
        w13_global_scale=unit,
        w2_global_scale=unit,
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=local,
        params_dtype=torch.bfloat16,
        trellis_bits=int(meta.bits),
        trellis_codebook=impl_plan.trellis_codebook,
        trellis_alphabet=meta.alphabet,
        per_expert_rates=runtime_per_expert,
        per_expert_assignment_digest=assignment_digest,
        trellis_pre_quantized_a=_TRELLISMX_PRE_QUANTIZED_A,
        boundary=boundary,
        w13_layout=impl_plan.w13_layout,
        smallm_exact_scales=None,
    )
    representation = _PreparedWeightRepresentation(
        quant_mode="w4a8_mx",
        layout=PreparedWeightLayout.TRELLIS_NATIVE,
        value=value,
    )
    impl = B12XFP4ExpertWeights(
        plan=impl_plan,
        a1_gscale=unit,
        w1_fp4=value.w13,
        w1_blockscale=value.w13_sfb,
        w1_alphas=value.w13_global_scale,
        a2_gscale=unit,
        w2_fp4=value.w2,
        w2_blockscale=value.w2_sfb,
        w2_alphas=value.w2_global_scale,
        representation=representation,
    )
    prepared = PreparedExperts(plan=outer_plan, _impl=impl)
    return attach_trellismx_p8_runtime(
        prepared, runtime, backend=backend, options=options
    )


def _program_declaration(
    runtime: object, backend: TrellisMxP8Backend
) -> tuple[str, object]:
    """The compile job by which ``runtime`` declares its programs.

    b12x preparation records every program compiled through b12x's compiler
    that a call launches, and rejects one its plan did not declare. The in-tree
    P8 runtime must state ``program_declaration``, a ``(factory, metadata)``
    pair whose factory lives in the pinned in-tree ``b12x.moe._shared.p8``
    files and whose metadata is a ``P8ProgramSpec``.
    """

    declaration = getattr(runtime, "program_declaration", None)
    _require(
        declaration is not None,
        "the P8 runtime must declare program_declaration; runtimes without a "
        "b12x compile-job declaration are not supported",
    )
    _require(
        isinstance(declaration, tuple)
        and len(declaration) == 2
        and isinstance(declaration[0], str)
        and isinstance(declaration[1], P8ProgramSpec),
        "the P8 runtime's program_declaration must be a (factory, P8ProgramSpec) pair",
    )
    factory, metadata = declaration
    try:
        CompileJob.create(factory, metadata, 1, CompileJob.DEVICE_ORDINAL)
    except (TypeError, ValueError) as error:
        raise TrellisMxP8IncompatibleError(
            f"the P8 runtime's program declaration is not a compile job: {error}"
        ) from error
    _require(
        backend.relative_path(factory.partition(":")[0]) in dict(backend.files),
        f"the P8 runtime's program factory {factory!r} is not among the pinned "
        "backend files",
    )
    return (factory, metadata)


def _adopt(
    name: str, runtime_tensor: torch.Tensor, bundle_tensor: torch.Tensor
) -> torch.Tensor:
    """``runtime_tensor`` viewed as ``bundle_tensor`` (same dtype and shape)."""

    _require(
        bundle_tensor.is_contiguous(),
        f"the bundle's {name} must be contiguous to share the runtime's copy",
    )
    try:
        view = runtime_tensor.reshape(-1).view(torch.uint8)
        return view.view(bundle_tensor.dtype).view(bundle_tensor.shape)
    except RuntimeError as error:
        raise TrellisMxP8IncompatibleError(
            f"the P8 runtime's {name} cannot stand in for the bundle's: {error}"
        ) from error


def _with_record(
    experts: PreparedExperts, record: _PreparedW4A8TrellisWeights
) -> PreparedExperts:
    impl = experts._impl
    representation = _PreparedWeightRepresentation(
        quant_mode=impl.representation.quant_mode,
        layout=impl.representation.layout,
        value=record,
    )
    # The bundle's canonical scale handles are the record's repacked planes.
    return replace(
        experts,
        _impl=replace(
            impl,
            representation=representation,
            w1_fp4=record.w13,
            w2_fp4=record.w2,
            w1_blockscale=record.w13_sfb,
            w2_blockscale=record.w2_sfb,
        ),
    )


def detach_trellismx_p8_runtime(experts: PreparedExperts) -> PreparedExperts:
    """Return a copy of ``experts`` without its P8 runtime (or descriptor).

    When the attached runtime adopted compact or inline-CSF scale/boundary
    storage, detaching reconstructs the standard unpacked logical UE8M0 scale
    planes, W4A8 SFB planes, and 2D ``intermediate_rotations`` required by
    ordinary fallback planning and execution.
    """

    record = _record(experts)
    if record.p8 is None:
        return experts
    entry = record.p8
    csf_inline = bool(entry.options.as_dict().get("csf_inline_scales", False))
    num_experts = int(record.num_experts)
    hidden = int(record.hidden_size)
    local = int(record.intermediate_size)
    restored: dict[str, torch.Tensor] = {}
    if csf_inline:
        w13_scale = decode_csf_block_payload_storage(
            record.w13_sfb.detach().contiguous().view(torch.uint8).reshape(-1),
            experts=num_experts,
            section_rows=local,
            columns=hidden // 32,
            sections=2,
        )
        w2_scale = decode_csf_block_payload_storage(
            record.w2_sfb.detach().contiguous().view(torch.uint8).reshape(-1),
            experts=num_experts,
            section_rows=hidden,
            columns=local // 32,
            sections=1,
        )
        restored["w13_scale"] = w13_scale
        restored["w2_scale"] = w2_scale
        restored["w13_sfb"] = _e8m0_scale_to_w4a8_sfb_inplace(
            w13_scale.clone(),
            weight_E=num_experts,
            rows=2 * local,
            k_dim=hidden,
            gated_half_rows=local,
        )
        restored["w2_sfb"] = _e8m0_scale_to_w4a8_sfb_inplace(
            w2_scale.clone(),
            weight_E=num_experts,
            rows=hidden,
            k_dim=local,
        )
        restored["intermediate_rotations"] = _unpack_boundary_rotations(
            record.intermediate_rotations,
            experts=num_experts,
            hidden=hidden,
            intermediate=local,
        )
    elif record.intermediate_rotations.ndim == 1:
        restored["w13_scale"] = _w4a8_sfb_to_logical_e8m0(
            record.w13_sfb,
            weight_E=num_experts,
            rows=2 * local,
            k_dim=hidden,
            gated_half_rows=local,
        )
        restored["w2_scale"] = _w4a8_sfb_to_logical_e8m0(
            record.w2_sfb,
            weight_E=num_experts,
            rows=hidden,
            k_dim=local,
        )
        restored["intermediate_rotations"] = _unpack_boundary_rotations(
            record.intermediate_rotations,
            experts=num_experts,
            hidden=hidden,
            intermediate=local,
        )
    return _with_record(experts, replace(record, p8=None, **restored))


def verify_trellismx_p8_attachment(experts: PreparedExperts) -> None:
    """Verify an attached runtime against its bundle again, reading device memory.

    Checks the runtime's handles and settings, the record and owner, every
    raw-pointer layout and extent, the repacked planes recomputed from the
    logical ones (or independent digests for packed inline-CSF/compact storage),
    and the packed boundary vectors. Synchronizing: call it outside CUDA graph
    capture, after anything that may have written the bundle's or the runtime's
    tensors in place, and before capturing graphs that launch the runtime.
    Raises :class:`TrellisMxP8IncompatibleError` naming the first difference.
    """

    record = _record(experts)
    if record.p8 is None:
        raise TrellisMxP8IncompatibleError("the bundle owns no P8 runtime")
    attachment = record.p8.require_live()
    if _capturing():
        raise RuntimeError("verify a P8 attachment outside CUDA graph capture")
    attachment.check_runtime()
    attachment.check_record(record)
    attachment.check_owner(experts._impl, record)
    csf_inline = bool(getattr(attachment.runtime, "csf_inline_scales", False))
    compact_scales = bool(getattr(attachment.runtime, "compact_scale_storage", False))
    _verify_contents(
        attachment.runtime,
        record,
        attachment.contract.device,
        repack=True,
        packed_record=csf_inline or compact_scales,
        content_digests=dict(attachment._content_digests),
    )


def release_trellismx_execution_state(
    experts: PreparedExperts | B12XFP4ExpertWeights,
) -> None:
    """Drop the small-M plans cached on this bundle.

    A plan holds no mutable buffer: every binding carves its own views out of
    the caller's scratch, and a captured graph keeps the plan it was built from
    alive. Releasing the cache therefore only makes the next call plan afresh;
    graphs captured earlier keep replaying against the plan they captured.
    """

    impl = experts._impl if isinstance(experts, PreparedExperts) else experts
    if not isinstance(impl, B12XFP4ExpertWeights):
        raise TypeError("expected prepared experts")
    impl._trellismx_smallm_plans.clear()


# --------------------------------------------------------------------------- #
# execution plan
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, kw_only=True)
class TrellisMxP8Query:
    """Identity of one P8-served capacity: the backend, its resolved options and
    what it computes.

    ``direct_tokens`` is the largest row count the runtime keeps on its RP2
    direct arm; the launch axes that only specialize that arm are raced for a
    capacity whose own call reaches it, and kept at their serving values
    otherwise. ``mac_pin`` is a resident-grid cap the runtime pins at
    construction: such a runtime's calls never use a raced cap, so the race
    leaves the cap axis at ``0`` (the runtime's own cap) and rejects a
    configuration that names another. ``grouped_tile_pin`` is a grouped-owner
    tile M pinned at construction (``0`` keeps the row-count tile policy): when
    non-zero, the default and race keep ``grouped_tile_m`` at ``0`` (the
    runtime's own pin) and reject a configuration that names another.
    """

    backend: str
    package: str
    options: str
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    num_tokens: int
    bits: int
    rate_set: tuple[str, ...] = ()
    direct_tokens: int
    mac_pin: int = 0
    grouped_tile_pin: int = 0
    csf_inline_scales: bool = False
    alphabet: str = "e4m3"
    io_dtype: str = "bfloat16"
    activation: str = "silu"
    swiglu_limit: float = _SWIGLU_LIMIT
    autotune_effort: str = field(
        default_factory=lambda: capture_autotune_effort().value
    )


#: Largest token count where preparation races the RP2 direct arm against the
#: grouped arm when the runtime's serving ``direct_tokens`` cutoff is smaller.
#: Caps the search and compile budget to the small-M crossover band (``M <= 32``);
#: larger batches can still select ``arm="direct"`` via an explicit config override.
_P8_DIRECT_ARM_RACE_MAX_TOKENS = 32

#: The launch axes a P8 capacity races, at their policy values. ``parameters``
#: widens the axes that can change the call a capacity is measured at.
_P8_KNOBS = (
    Knob(name="backend", values=(P8_BACKEND,)),
    Knob(name="arm", values=("auto",), binding=ParameterBinding.COMPILE),
    Knob(
        name="direct_tile_m",
        values=(0,),
        binding=ParameterBinding.COMPILE,
    ),
    Knob(
        name="grouped_tile_m",
        values=(0,),
        binding=ParameterBinding.COMPILE,
    ),
    Knob(
        name="fc1_pipeline_stages",
        values=(2,),
        binding=ParameterBinding.COMPILE,
    ),
    Knob(name="fc1_warps", values=(4,), binding=ParameterBinding.COMPILE),
    Knob(name="rp2_stride", values=(192,), binding=ParameterBinding.COMPILE),
    Knob(name="mac", values=(0,), binding=ParameterBinding.RUNTIME),
)


def _mac_ladder(sm_count: int) -> tuple[int, ...]:
    """The resident-grid caps a race may try: the policy and rungs of the bound."""

    if type(sm_count) is not int or sm_count <= 0:
        return (0,)
    rungs = {1 << exponent for exponent in range(sm_count.bit_length())}
    rungs |= {
        max(1, sm_count // 2),
        max(1, 3 * sm_count // 4),
        max(1, 7 * sm_count // 8),
        sm_count,
    }
    return tuple(sorted({0, *(rung for rung in rungs if rung <= sm_count)}))


def _p8_default_macs(sm_count: int, macs: tuple[int, ...]) -> frozenset[int]:
    """Resident-grid caps kept by DEFAULT effort from the full legal ladder.

    On GPUs with sm_count > 128, mac=0 selects the 128-SM policy at
    M > 16 while top selects full residency. On 0 < sm_count <= 128,
    direct_grid_capacity (128 or 188) clamps to sm_count, so DEFAULT
    also includes the SM-relative sub-grid rungs sm_count // 2 and
    3 * sm_count // 4.
    """

    top = macs[-1]
    if sm_count <= 0 or top == 0:
        return frozenset((0,))
    if sm_count <= 128:
        return frozenset(
            {
                0,
                max(1, sm_count // 2),
                max(1, 3 * sm_count // 4),
                top,
            }
            & set(macs)
        )
    return frozenset((0, top))


def _p8_equivalence_key(
    query: TrellisMxP8Query, device, config: P8LaunchConfig
) -> FrozenMapping:
    """Deduplicate mac encodings that resolve to the same runtime grid cap.

    On 0 < sm_count <= 64 (including 40-, 44-, and 48-SM SM121 variants and
    small Green Context partitions), every mac=0 fallback (direct_grid_capacity
    of 128/188, the 64-SM materialized arm default, and non-cooperative full-SM
    launch) clamps to effective_sms, matching mac=sm_count identically.
    """

    sm_count = 0 if device is None else int(device.sm_count)
    effective_mac = int(config.mac)
    if not int(query.mac_pin) and 0 < sm_count <= 64 and effective_mac in (0, sm_count):
        effective_mac = sm_count
    payload = config.to_dict()
    payload["mac"] = effective_mac
    return FrozenMapping(payload)


# Measured SM121 (GB10, 48 SMs) direct-arm and grouped-arm default bounds.
_SM121_DIRECT_CSF_MAX_TOKENS = 24
_SM121_DIRECT_CSF_MIN_EXPERTS = 256
_SM121_DIRECT_CSF_MAX_EXPERTS = 384
_SM121_DIRECT_CSF_MIN_HIDDEN = 2048
_SM121_DIRECT_CSF_MAX_HIDDEN = 7168
_SM121_DIRECT_CSF_MIN_INTERMEDIATE = 512
_SM121_DIRECT_CSF_MAX_INTERMEDIATE = 2048

_SM121_GROUPED_M64_MAX_TOKENS = 256
_SM121_GROUPED_M64_MIN_EXPERTS = 64
_SM121_GROUPED_M64_MAX_EXPERTS = 128
_SM121_GROUPED_M64_MIN_HIDDEN = 4096
_SM121_GROUPED_M64_MAX_HIDDEN = 7168
_SM121_GROUPED_M64_MIN_INTERMEDIATE = 512
_SM121_GROUPED_M64_MAX_INTERMEDIATE = 2048
_SM121_GROUPED_M64_MIN_ROUTES_PER_EXPERT = 20


def _is_sm121(device) -> bool:
    return getattr(device, "compute_capability", None) == (12, 1)


def _query_grouped_m32_supported(query: TrellisMxP8Query) -> bool:
    """Whether grouped M32 is supported for ``query``."""

    if not query.csf_inline_scales and query.alphabet == "e4m3":
        return True
    # P8ProgramSpec enforces full_coupled=True, deterministic_output=True, and
    # p8_down_remainder=False whenever csf_inline_scales or alphabet != "e4m3".
    return supports_grouped_m16_1plane(
        full_coupled=True,
        deterministic_output=True,
        p8_down_remainder=False,
        per_expert_rates=len(query.rate_set) > 1,
        intermediate=int(query.intermediate_size),
    )


def _sm121_direct_csf_prefers_8_warps(query: TrellisMxP8Query) -> bool:
    """Whether SM121 direct inline-CSF decode prefers 8-warp FC1 over 4-warp compact 1-bit."""

    tokens = int(query.num_tokens)
    direct_tokens = int(query.direct_tokens)
    experts = int(query.num_experts)
    hidden = int(query.hidden_size)
    intermediate = int(query.intermediate_size)
    return bool(
        query.csf_inline_scales
        and len(query.rate_set) > 1
        and 0 < tokens <= min(direct_tokens, _SM121_DIRECT_CSF_MAX_TOKENS)
        and _SM121_DIRECT_CSF_MIN_EXPERTS <= experts <= _SM121_DIRECT_CSF_MAX_EXPERTS
        and _SM121_DIRECT_CSF_MIN_HIDDEN <= hidden <= _SM121_DIRECT_CSF_MAX_HIDDEN
        and _SM121_DIRECT_CSF_MIN_INTERMEDIATE
        <= intermediate
        <= _SM121_DIRECT_CSF_MAX_INTERMEDIATE
    )


def _sm121_grouped_prefers_m64(query: TrellisMxP8Query) -> bool:
    """Whether SM121 grouped execution at M <= 256 prefers tile M=64 over policy M=32."""

    tokens = int(query.num_tokens)
    direct_tokens = int(query.direct_tokens)
    experts = int(query.num_experts)
    hidden = int(query.hidden_size)
    intermediate = int(query.intermediate_size)
    top_k = int(query.top_k)
    return bool(
        tokens > 0
        and direct_tokens < tokens <= _SM121_GROUPED_M64_MAX_TOKENS
        and _query_grouped_m32_supported(query)
        and _SM121_GROUPED_M64_MIN_EXPERTS <= experts <= _SM121_GROUPED_M64_MAX_EXPERTS
        and _SM121_GROUPED_M64_MIN_HIDDEN <= hidden <= _SM121_GROUPED_M64_MAX_HIDDEN
        and _SM121_GROUPED_M64_MIN_INTERMEDIATE
        <= intermediate
        <= _SM121_GROUPED_M64_MAX_INTERMEDIATE
        and tokens * top_k >= _SM121_GROUPED_M64_MIN_ROUTES_PER_EXPERT * experts
    )


def _p8_default_config(query: TrellisMxP8Query, device) -> P8LaunchConfig:
    """Serving P8 launch configuration with a legal RP2 carrier stride for ``query``."""

    routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
    rp2_stride = default_rp2_stride(routed)
    if _is_sm121(device):
        if _sm121_direct_csf_prefers_8_warps(query):
            return P8LaunchConfig(fc1_warps=8, rp2_stride=rp2_stride)
        if not int(query.grouped_tile_pin) and _sm121_grouped_prefers_m64(query):
            return P8LaunchConfig(grouped_tile_m=64, rp2_stride=rp2_stride)
    return P8LaunchConfig(rp2_stride=rp2_stride)


def _p8_parameter_space(query: TrellisMxP8Query, device) -> ParameterSpace:
    """The launch configurations one capacity races.

    The direct arm's axes are raced when the capacity's own call lands on that
    arm. In the crossover band above ``direct_tokens`` up to
    ``_P8_DIRECT_ARM_RACE_MAX_TOKENS`` (when the runtime supports multi-token
    RP2 direct), preparation also races ``arm="direct"`` against ``arm="auto"``
    (grouped), keeping each arm's inactive axes pinned to their serving values
    so the search space stays a disjoint union rather than a cartesian product.
    The grouped tile races the policy against one alternative, which is the
    other tile the kernels accept for that row count. A runtime that pins its
    resident-grid cap keeps the cap axis at ``0`` (the runtime's own cap),
    because a raced cap could not change what such a runtime launches.
    """

    tokens = int(query.num_tokens)
    direct_tokens = int(query.direct_tokens)
    top_k = int(query.top_k)
    direct = 0 < tokens <= direct_tokens
    race_direct_arm = bool(
        not direct
        and direct_tokens > 1
        and 1 < tokens <= _P8_DIRECT_ARM_RACE_MAX_TOKENS
        and top_k > 0
        and int(query.hidden_size) % 512 == 0
        and int(query.intermediate_size) % 128 == 0
    )
    direct_capable = direct or race_direct_arm
    grouped_m32_supported = _query_grouped_m32_supported(query)
    if direct or int(query.grouped_tile_pin) or not grouped_m32_supported:
        grouped_tiles: tuple[int, ...] = (0,)
    else:
        grouped_tile = 32 if tokens > 256 else 64
        grouped_tiles = (0, grouped_tile)
    sm_count = 0 if device is None else int(device.sm_count)
    macs = (0,) if int(query.mac_pin) else _mac_ladder(sm_count)
    default_macs = _p8_default_macs(sm_count, macs)
    auto_routed = min(tokens, direct_tokens) * top_k
    default_stride = default_rp2_stride(auto_routed)
    direct_routed = tokens * top_k
    direct_default_stride = default_rp2_stride(direct_routed)

    if direct:
        arms: tuple[str, ...] = ("auto",)
        rp2_strides: tuple[int, ...] = (
            (192, 128) if default_stride == 192 else (default_stride,)
        )
    elif race_direct_arm:
        arms = ("auto", "direct")
        rp2_strides = (
            (default_stride,)
            if direct_default_stride == default_stride
            else (default_stride, direct_default_stride)
        )
    else:
        arms = ("auto",)
        rp2_strides = (default_stride,)

    def stride_fits(assignment) -> bool:
        # A direct call's high and residual carriers must not overlap.
        if assignment["arm"] == "direct":
            return assignment["rp2_stride"] > direct_routed
        return auto_routed <= 0 or assignment["rp2_stride"] > auto_routed

    def arm_axes_consistent(assignment) -> bool:
        # Keep inactive arm axes pinned in the crossover band so direct and
        # grouped candidates do not form a cross product.
        if not race_direct_arm:
            return True
        if assignment["arm"] == "direct":
            return (
                assignment["grouped_tile_m"] == 0
                and assignment["rp2_stride"] == direct_default_stride
            )
        return (
            assignment["direct_tile_m"] == 0
            and assignment["fc1_pipeline_stages"] == 2
            and assignment["fc1_warps"] == 4
            and assignment["rp2_stride"] == default_stride
        )

    return ParameterSpace.create(
        _P8_KNOBS,
        values={
            "backend": (P8_BACKEND,),
            "arm": arms,
            "direct_tile_m": (
                (0, 32)
                if (
                    direct_capable
                    and not query.csf_inline_scales
                    and query.alphabet == "e4m3"
                )
                else (0,)
            ),
            "grouped_tile_m": grouped_tiles,
            "fc1_pipeline_stages": (2, 3) if direct_capable else (2,),
            "fc1_warps": (4, 8) if direct_capable else (4,),
            "rp2_stride": rp2_strides,
            "mac": macs,
        },
        predicates=(stride_fits, arm_axes_consistent),
        efficiency_predicates=(
            # The serving grid policy, full residency bound, and SM-relative
            # sub-grid rungs when sm_count <= 128; audit races the full ladder
            # (modulo mac=0/sm_count deduplication on sm_count <= 64).
            lambda p: p["mac"] in default_macs,
        ),
        autotune_effort=query.autotune_effort,
    )


def _validate_p8_query(query, device) -> None:
    del device
    if not isinstance(query, TrellisMxP8Query):
        raise TypeError("query must be a TrellisMxP8Query")
    if query.grouped_tile_pin not in (0, 32, 64):
        raise ValueError(
            "grouped_tile_pin must be one of (0, 32, 64); "
            f"got {query.grouped_tile_pin!r}"
        )


def _validate_p8_config(query, config, device) -> None:
    del device
    if not isinstance(config, P8LaunchConfig):
        raise TypeError("config must be a P8LaunchConfig")
    if config.backend != P8_BACKEND:
        raise ValueError(f"unsupported moe.decode backend {config.backend!r}")
    if config.arm == "direct":
        validate_direct_arm_request(
            rows=int(query.num_tokens),
            small_m_scheduler=int(query.direct_tokens) > 0,
            rp2_enabled=int(query.direct_tokens) > 1,
            rp2_stride=int(config.rp2_stride),
            topk=int(query.top_k),
            hidden=int(query.hidden_size),
            intermediate=int(query.intermediate_size),
        )
    elif config.arm == "auto":
        routed = min(int(query.num_tokens), int(query.direct_tokens)) * int(query.top_k)
        if routed and config.rp2_stride <= routed:
            raise ValueError(
                f"the RP2 carrier stride {config.rp2_stride} must exceed the {routed} "
                "routed rows of a direct call"
            )
    if int(query.mac_pin) and config.mac:
        raise ValueError(
            f"the runtime pins its resident-grid cap to {int(query.mac_pin)}; a "
            f"launch configuration cannot name another ({config.mac})"
        )
    if int(query.grouped_tile_pin) and config.grouped_tile_m:
        raise ValueError(
            f"the runtime pins its grouped tile M to {int(query.grouped_tile_pin)}; a "
            f"launch configuration cannot name another ({config.grouped_tile_m})"
        )
    if config.direct_tile_m == 32 and (
        query.csf_inline_scales or query.alphabet != "e4m3"
    ):
        raise ValueError(
            "direct_tile_m=32 is unsupported when csf_inline_scales is enabled "
            f"or alphabet != 'e4m3' (got alphabet={query.alphabet!r})"
        )
    if config.grouped_tile_m == 32 and not _query_grouped_m32_supported(query):
        raise ValueError(
            "grouped_tile_m=32 is unsupported when csf_inline_scales is enabled "
            "or alphabet != 'e4m3' without per-expert rates and intermediate_size >= 256"
        )


#: The P8 component's tuning contract: the launch configuration a capacity
#: races, measured on the complete invocation like every other b12x component.
P8_TUNING = TuningContract(
    component_id="moe.decode",
    query_schema_version=39,
    config_schema_version=33,
    candidate_contract_version=3,
    query_fields=frozenset(field.name for field in fields(TrellisMxP8Query)),
    config_fields=frozenset(field.name for field in fields(P8LaunchConfig)),
    encode_query=lambda query: {
        field.name: getattr(query, field.name) for field in fields(TrellisMxP8Query)
    },
    encode_config=P8LaunchConfig.to_dict,
    decode_config=P8LaunchConfig.from_config,
    validate_query=_validate_p8_query,
    validate_config=_validate_p8_config,
    default_config=_p8_default_config,
    knobs=_P8_KNOBS,
    parameters=_p8_parameter_space,
    equivalence_key=_p8_equivalence_key,
)


@dataclass(frozen=True)
class _P8Scratch:
    specs: tuple

    def scratch_specs(self) -> tuple:
        return self.specs


def _scratch_specs(
    device: torch.device,
    spec: P8ProgramSpec,
    tokens: int,
    config: P8LaunchConfig | None,
) -> tuple:
    """The caller-owned arena one capacity's calls need, from the runtime's layout."""

    return (
        scratch_buffer_spec(
            "trellismx_p8",
            nbytes=p8_capacity_scratch_nbytes(launch_spec(spec, config), int(tokens)),
            device=device,
            alignment=P8_ARENA_ALIGNMENT,
        ),
    )


_BIND_ARGUMENTS = frozenset(
    {
        "experts",
        "a",
        "topk_ids",
        "topk_weights",
        "output",
        "scratch",
        "input_scales_static",
        "fast_math",
        "activation_amax",
        "layer_idx",
        "route_expert_map",
        "output_expert_map",
        "scales_expanded",
        "skip_w1_csf_decode",
        "a4_prefill",
        "skip_zero_scatter",
        "pre_phase2_event",
        "pre_phase2_stream",
        "_scale_buffers",
        "_weight_views_cache",
    }
)


@dataclass(frozen=True, eq=False)
class _TrellisMxP8State:
    """Prepared state of one P8-served capacity.

    ``config`` is the launch configuration the race selected (the serving one
    when the plan is not tuned), and ``scratch`` is the caller-owned arena every
    call of this capacity carves its buffers out of.
    """

    experts: PreparedExperts
    max_tokens: int
    config: P8LaunchConfig
    scratch: _P8Scratch
    reserve_sms: int = 0
    skip_zero_scatter: bool = False

    @property
    def attachment(self) -> TrellisMxP8Attachment | TrellisMxP8Descriptor:
        return trellismx_p8_attachment(self.experts)

    def bind(self, **kwargs) -> TPMoEFP4Binding:
        unknown = set(kwargs) - _BIND_ARGUMENTS
        if unknown:
            raise TypeError(f"unexpected P8 binding arguments: {sorted(unknown)}")
        experts = kwargs.get("experts", self.experts)
        if experts is not self.experts and experts is not self.experts._impl:
            raise ValueError("prepared experts differ from the plan declaration")
        if kwargs.get("a4_prefill") is True:
            raise ValueError("the P8 runtime has no A4 prefill precision")
        if kwargs.get("skip_w1_csf_decode") is True:
            raise ValueError("the P8 runtime does not support skip_w1_csf_decode")
        if kwargs.get("fast_math") is False:
            raise ValueError(
                "the P8 runtime's arithmetic is fixed; fast_math=False cannot be honored"
            )
        for name in ("activation_amax", "route_expert_map", "output_expert_map"):
            if kwargs.get(name) is not None:
                raise ValueError(f"the P8 runtime does not accept {name}")
        entry = self.attachment
        if entry is None:
            raise RuntimeError("the prepared P8 state's experts own no P8 runtime")
        entry.check_runtime()
        contract = entry.contract
        a = kwargs["a"]
        if not isinstance(a, torch.Tensor) or a.ndim != 2:
            raise TypeError("fused MoE binding requires a rank-two activation tensor")
        if int(a.shape[0]) > self.max_tokens:
            raise ValueError(
                f"input tokens {int(a.shape[0])} exceed the planned P8 capacity "
                f"{self.max_tokens}"
            )
        if kwargs.get("scratch") is None:
            raise ValueError(
                "the P8 runtime takes its scratch from the caller: bind the "
                "plan's scratch buffer"
            )
        arena = scratch_tensor(
            kwargs["scratch"], self.scratch.scratch_specs(), owner="TrellisMX P8"
        )
        impl = self.experts._impl
        resolved_skip_zero_scatter = (
            bool(self.skip_zero_scatter)
            if kwargs.get("skip_zero_scatter") is None
            else bool(kwargs["skip_zero_scatter"])
        )
        binding = TPMoEFP4Binding(
            a=a,
            experts=impl,
            topk_weights=kwargs["topk_weights"],
            topk_ids=kwargs["topk_ids"],
            implementation=P8_BACKEND,
            state_E=impl.num_experts,
            weight_E=impl.num_experts,
            max_rows=self.max_tokens * contract.top_k,
            k=impl.hidden_size,
            n=impl.intermediate_size,
            num_topk=contract.top_k,
            device=a.device,
            dtype=torch.bfloat16,
            output=kwargs.get("output"),
            input_scales_static=bool(kwargs.get("input_scales_static", False)),
            fast_math=kwargs.get("fast_math"),
            quant_mode="w4a8_mx",
            swiglu_limit=_SWIGLU_LIMIT,
            layer_idx=kwargs.get("layer_idx"),
            routed_rows_capacity=self.max_tokens * contract.top_k,
            scales_expanded=bool(kwargs.get("scales_expanded", False)),
            compiler_scratch=arena,
            skip_zero_scatter=resolved_skip_zero_scatter,
            pre_phase2_event=kwargs.get("pre_phase2_event"),
            pre_phase2_stream=int(kwargs.get("pre_phase2_stream") or 0),
            p8_launch=self.config,
            p8_reserve_sms=int(self.reserve_sms),
        )
        from ._impl import _validate_trellismx_binding

        _validate_trellismx_binding(binding, top_k=contract.top_k)
        return binding

    def run(self, binding, *, pre_phase2_event: torch.cuda.Event | None = None):
        return binding.run(pre_phase2_event=pre_phase2_event)

    def uses_asym_csf_phase2(self, **kwargs) -> bool:
        if not 0 < int(kwargs.get("num_tokens", 0)) <= self.max_tokens:
            raise ValueError("token count exceeds prepared MoE capacity")
        return False

    def uses_split_materialized_dynamic(self, **kwargs) -> bool:
        num_tokens = kwargs.get("num_tokens")
        if num_tokens is not None and not 0 < int(num_tokens) <= self.max_tokens:
            raise ValueError("token count exceeds prepared MoE capacity")
        return False

    def uses_expanded_nvfp4_scales(self, **kwargs) -> bool:
        if not 0 < int(kwargs.get("num_tokens", 0)) <= self.max_tokens:
            raise ValueError("token count exceeds prepared MoE capacity")
        return False

    def route(self, binding):
        raise NotImplementedError("the P8 runtime serves fused_moe.run bindings only")

    def run_sparse(self, binding):
        raise NotImplementedError("the P8 runtime serves fused_moe.run bindings only")


@dataclass(frozen=True, eq=False)
class _TrellisMxP8CapacityState:
    variants: MappingProxyType

    def for_tokens(self, tokens, **kwargs):
        from ._preparation import variant_for

        return variant_for(self.variants, tokens)

    def bind(self, **kwargs):
        activations = kwargs.get("a")
        if not isinstance(activations, torch.Tensor) or activations.ndim != 2:
            raise TypeError("fused MoE binding requires a rank-two activation tensor")
        return self.for_tokens(activations.shape[0]).bind(**kwargs)

    def run(self, binding, *, pre_phase2_event: torch.cuda.Event | None = None):
        return binding.run(pre_phase2_event=pre_phase2_event)


def _direct_tokens(spec: P8ProgramSpec) -> int:
    """The largest row count the runtime keeps on its RP2 direct arm."""

    if not spec.small_m_scheduler:
        return 0
    if spec.p8_input_rowpack:
        return max(1, int(spec.rp2_direct_max_tokens))
    return 1


def plan_p8_execution(
    experts: PreparedExperts,
    *,
    capacity,
    routing,
    invocation: FrozenMapping,
    override,
    scale_expansion,
):
    """``fused_moe.plan_execution`` for a bundle served by a P8 runtime.

    The same plan for a live attachment and for the descriptor of a
    deserialized bundle: one compile job per raced launch configuration, the
    caller-owned scratch each capacity's calls need (sized from the runtime's
    own layout), the runtime's resident memory keyed by its attach token, and a
    query carrying the backend pin and the resolved options. ``override`` is a
    :class:`P8LaunchConfig` pinning the launch configuration, which skips the
    race.
    """

    entry = trellismx_p8_attachment(experts)
    if entry is None:
        raise ValueError("the bundle owns no P8 runtime")
    entry.check_runtime()
    contract = entry.contract
    spec = entry.program_spec()
    if override is not None and not isinstance(override, P8LaunchConfig):
        raise ValueError(
            "MoE decode configs do not apply to a P8-served bundle; pass a "
            f"P8LaunchConfig (got {type(override).__name__})"
        )
    if scale_expansion is not None:
        raise ValueError("a P8-served bundle has no compressed scales to expand")
    if capacity.top_k != contract.top_k:
        raise ValueError(
            f"the P8 runtime was built for top_k={contract.top_k}; the capacity "
            f"declares {capacity.top_k}"
        )
    if capacity.route_num_experts not in (None, 0, contract.num_experts):
        raise ValueError("the P8 runtime does not accept expert route maps")
    if routing is not None:
        if routing.apply_router_weight_on_input:
            raise ValueError(
                "the P8 runtime applies router weights in its reducer only"
            )
        if routing.collect_activation_amax:
            raise ValueError("the P8 runtime cannot collect activation amax")
    if invocation.get("a4_prefill") is True:
        raise ValueError("the P8 runtime has no A4 prefill precision")
    if invocation.get("fast_math", True) is False:
        raise ValueError(
            "the P8 runtime's arithmetic is fixed; fast_math=False cannot be honored"
        )
    activation = experts.plan.activation
    if (
        activation.nonlinearity != contract.activation
        or activation.swiglu_limit != contract.swiglu_limit
        or activation.swiglu_clamp_after_silu != contract.swiglu_clamp_after_silu
        or activation.swiglu_alpha not in (None, 1.0)
        or activation.swiglu_beta not in (None, 0.0)
        or activation.io_dtype != contract.io_dtype
    ):
        raise ValueError(
            "the bundle's activation contract differs from the attached P8 runtime"
        )

    counts = tuple(sorted({capacity.max_tokens, *capacity.warmup_token_counts}))
    direct_tokens = _direct_tokens(spec)

    def child(tokens: int) -> Plan:
        query = TrellisMxP8Query(
            backend=entry.backend.identity,
            package=entry.backend.package,
            options=entry.options.identity,
            num_experts=contract.num_experts,
            hidden_size=contract.hidden_size,
            intermediate_size=contract.intermediate_size,
            top_k=contract.top_k,
            num_tokens=int(tokens),
            bits=contract.bits,
            rate_set=contract.rate_set,
            direct_tokens=direct_tokens,
            mac_pin=0 if spec.mac_override is None else int(spec.mac_override),
            grouped_tile_pin=int(spec.grouped_tile_m),
            csf_inline_scales=bool(spec.csf_inline_scales),
            alphabet=contract.alphabet,
        )

        def default_for(device) -> P8LaunchConfig:
            return _p8_default_config(query, getattr(device, "identity", device))

        def jobs(config, device):
            return entry.compile_jobs(
                tokens, default_for(device) if config is None else config
            )

        def memory(config, device):
            resident = entry.resident_nbytes
            resolved_cfg = default_for(device) if config is None else config
            return MemoryRequirements(
                # The arena lives where the runtime executes: on the bundle's
                # device, which is the one the attachment verified.
                scratch=_scratch_specs(contract.device, spec, tokens, resolved_cfg),
                # Already allocated by the runtime; one key per attachment, so
                # every capacity planned for this layer counts it once.
                persistent=(
                    PersistentMemory(
                        ("moe.trellismx_p8", entry.backend.identity, entry.token),
                        resident,
                        resident,
                    ),
                ),
            )

        def materialize(selection, device):
            config = default_for(device) if selection is None else selection.config
            if not isinstance(config, P8LaunchConfig):
                raise TypeError("a P8 plan materializes a P8LaunchConfig")
            attachment = entry.require_live()
            factory = attachment.programs[0]
            ordinal = device.ordinal
            programs = CompileJob.create(
                factory,
                launch_spec(spec, config),
                int(tokens),
                CompileJob.DEVICE_ORDINAL if ordinal is None else int(ordinal),
            ).invoke()
            load_programs(programs)
            attachment.runtime.install_compiled_programs(programs, tokens, config)
            return _TrellisMxP8State(
                experts=experts,
                max_tokens=int(tokens),
                config=config,
                scratch=_P8Scratch(
                    _scratch_specs(contract.device, spec, tokens, config)
                ),
                reserve_sms=int(capacity.reserve_sms),
                skip_zero_scatter=bool(capacity.skip_zero_scatter),
            )

        return Plan(
            contract=P8_TUNING,
            query=query,
            invocation=invocation,
            _compile_jobs=jobs,
            _memory_requirements=memory,
            _materialize=materialize,
            override=override,
            _device=experts.device,
        )

    children = {tokens: child(tokens) for tokens in counts}
    if len(counts) == 1:
        return children[counts[0]]

    def assemble(states, device):
        del device
        return _TrellisMxP8CapacityState(
            MappingProxyType({tokens: states[tokens] for tokens in counts})
        )

    return _CompositePlan(
        component_id="moe.decode",
        capacity_metadata=FrozenMapping(
            {
                "token_counts": counts,
                "top_k": capacity.top_k,
                "backend": P8_BACKEND,
                "invocation": invocation,
            }
        ),
        variants=children,
        _assemble=assemble,
    )
