"""Compile production program-key groups in device-pinned spawned workers."""

from __future__ import annotations

import importlib
import multiprocessing
import os
import pickle
import time
from collections import deque
from contextlib import contextmanager
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from multiprocessing.pool import Pool
from threading import Condition, Lock
from typing import Any, ClassVar, Iterable

# Job factories select entrypoints whose source dependencies are keyed separately.
__b12x_source_dependencies__ = ()

from .compile_plan import (
    ProgramKey,
    _planning_artifacts,
    observe_programs,
    plan_compilations,
    program_keys,
    record_program,
    serialized_compilations,
)


class _DeviceArgument(Enum):
    ORDINAL = "device_ordinal"


@dataclass(frozen=True, kw_only=True)
class CompileJob:
    """An importable metadata factory, not itself a compiled-program identity."""

    DEVICE_ORDINAL: ClassVar = _DeviceArgument.ORDINAL

    factory: str
    args: tuple[object, ...] = ()
    kwargs: tuple[tuple[str, object], ...] = ()

    @classmethod
    def create(cls, factory: str, *args: object, **kwargs: object):
        return cls(
            factory=factory, args=tuple(args), kwargs=tuple(sorted(kwargs.items()))
        )

    def invoke(self):
        """Bind execution placement to the caller's selected device."""

        def bind(value):
            if value is self.DEVICE_ORDINAL:
                import torch

                return torch.cuda.current_device()
            return value

        return _factory(self.factory)(
            *(bind(value) for value in self.args),
            **{key: bind(value) for key, value in self.kwargs},
        )


def _factory(reference):
    module, _, attribute = reference.partition(":")
    value = importlib.import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    if not callable(value):
        raise TypeError(f"compile factory is not callable: {reference}")
    return value


@dataclass(frozen=True)
class CompilationPlan:
    job: CompileJob
    programs: tuple[ProgramKey, ...]


def describe_compilation(job: CompileJob) -> CompilationPlan:
    """Run only the factory's metadata construction, without lowering or launch."""
    with plan_compilations() as observed:
        value = job.invoke()
        returned = program_keys(value)
    if not returned:
        raise ValueError(
            f"compile factory must return its program carriers: {job.factory}"
        )
    if not observed <= set(returned):
        raise ValueError(f"compile factory discarded required programs: {job.factory}")
    return CompilationPlan(
        job, tuple(sorted(set(returned), key=lambda p: (p.dialect, p.key)))
    )


def compile_in_process(plans: Iterable[CompilationPlan]) -> None:
    """Run each plan's factory in this process so its programs reach the compile cache.

    This is how a plan compiles on first use without compiler workers. The
    deferred programs that planning left in the kernel memos and in Triton's
    per-function caches are evicted first, so the factories lower their
    programs instead of being handed a planning artifact; the caller checks
    artifact availability afterwards as it does for pool jobs.
    """
    from .compile_plan import evict_planning_artifacts

    plans = tuple(plans)
    evict_planning_artifacts(program for plan in plans for program in plan.programs)
    for plan in plans:
        job = plan.job
        with serialized_compilations():
            job.invoke()


_WORKER_TRITON_COMPILES = 0
_WORKER_RUNTIME_LIBRARIES = ()
_SPAWN_ENVIRONMENT_LOCK = Lock()
_WORKER_INITIALIZERS_LOCK = Lock()
_WORKER_INITIALIZERS: list[str] = []


def _initializer_ref(initializer: Any) -> str:
    if isinstance(initializer, str):
        module, sep, attr = initializer.partition(":")
        if not sep or not module or not attr:
            raise ValueError(
                f"worker initializer reference must be 'module:qualname', got {initializer!r}"
            )
        return initializer
    if not callable(initializer):
        raise TypeError(
            "worker initializer must be a callable or 'module:qualname' string"
        )
    module = getattr(initializer, "__module__", None)
    qualname = getattr(initializer, "__qualname__", None)
    if not module or not qualname or "<locals>" in qualname:
        raise ValueError("worker initializer must be a top-level importable callable")
    return f"{module}:{qualname}"


def register_worker_initializer(initializer: Any) -> str:
    """Register a top-level callable to run at startup in spawned compile workers."""
    ref = _initializer_ref(initializer)
    with _WORKER_INITIALIZERS_LOCK:
        if ref not in _WORKER_INITIALIZERS:
            _WORKER_INITIALIZERS.append(ref)
    return ref


def unregister_worker_initializer(initializer: Any) -> None:
    """Remove a previously registered compile-worker initializer if present."""
    ref = _initializer_ref(initializer)
    with _WORKER_INITIALIZERS_LOCK:
        if ref in _WORKER_INITIALIZERS:
            _WORKER_INITIALIZERS.remove(ref)


def worker_initializers() -> tuple[str, ...]:
    """Return registered compile-worker initializer references in registration order."""
    with _WORKER_INITIALIZERS_LOCK:
        return tuple(_WORKER_INITIALIZERS)


def _configure_offline_cutlass_device_attributes(
    cuda_helpers: Any,
    max_shared_memory_per_multiprocessor: int,
):
    max_smem_per_mp_attribute = getattr(
        cuda_helpers.cuda.CUdevice_attribute,
        "CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR",
    )

    def get_device_attribute(attribute):
        if attribute == max_smem_per_mp_attribute:
            return max_shared_memory_per_multiprocessor
        raise RuntimeError(
            "compiler target metadata does not provide CUDA device attribute "
            f"{attribute!r}"
        )

    cuda_helpers.get_device_attribute = get_device_attribute


@contextmanager
def _offline_compiler_spawn_environment():
    """Hide CUDA devices from children before their Python interpreter starts."""
    with _SPAWN_ENVIRONMENT_LOCK:
        missing = object()
        previous = os.environ.get("CUDA_VISIBLE_DEVICES", missing)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            yield
        finally:
            if previous is missing:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous


def _initialize_worker(
    device_ordinal: int,
    compute_capability: tuple[int, int],
    device_uuid: str,
    product_name: str,
    sm_count: int,
    max_shared_memory_per_block: int,
    max_shared_memory_per_multiprocessor: int,
    activity: Any,
    extra_initializers: tuple[str, ...] = (),
    physical_sm_count: int | None = None,
    l2_cache_size: int | None = None,
):
    # Compiler children receive a complete target description from the parent.
    # Hiding devices before importing CUDA-aware libraries prevents an
    # accidental runtime or driver call from retaining a device context.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for ref in extra_initializers:
        _factory(ref)()
    import torch
    from triton import knobs
    from . import compiler
    from .race_fuzz import install_from_environment

    install_from_environment()
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("compiler worker inherited an initialized CUDA runtime")
    resolved_physical_sm_count = (
        sm_count if physical_sm_count is None else int(physical_sm_count)
    )
    if resolved_physical_sm_count < sm_count:
        raise ValueError(
            f"offline compile target physical_sm_count ({resolved_physical_sm_count}) "
            f"must be >= sm_count ({sm_count})"
        )
    compiler._configure_offline_compile_target(
        device_ordinal,
        compute_capability,
        sm_count,
    )

    def target_ordinal(device=None):
        if device is None:
            return device_ordinal
        if type(device) is int:
            ordinal = device
        else:
            resolved = torch.device(device)
            if resolved.type != "cuda":
                raise ValueError(f"compiler target must be CUDA, got {resolved}")
            ordinal = device_ordinal if resolved.index is None else resolved.index
        if ordinal != device_ordinal:
            raise ValueError(
                f"compiler target ordinal changed from {device_ordinal} to {ordinal}"
            )
        return ordinal

    @contextmanager
    def device_scope(device):
        target_ordinal(device)
        yield

    class OfflineStream:
        cuda_stream = 0
        device = torch.device("cuda", device_ordinal)

        def synchronize(self):
            raise RuntimeError("compiler workers cannot synchronize CUDA")

    from .utils.l2 import default_l2_cache_bytes_for_capability

    resolved_l2_cache_size = (
        default_l2_cache_bytes_for_capability(compute_capability)
        if l2_cache_size is None
        else int(l2_cache_size)
    )
    properties = type(
        "OfflineCudaDeviceProperties",
        (),
        {
            "major": compute_capability[0],
            "minor": compute_capability[1],
            "multi_processor_count": resolved_physical_sm_count,
            "shared_memory_per_block": max_shared_memory_per_block,
            "shared_memory_per_block_optin": max_shared_memory_per_block,
            "shared_memory_per_multiprocessor": max_shared_memory_per_multiprocessor,
            "L2_cache_size": resolved_l2_cache_size,
            "name": product_name,
            "uuid": device_uuid,
        },
    )()
    offline_stream = OfflineStream()

    def get_device_properties(device=None):
        target_ordinal(device)
        return properties

    def get_device_capability(device=None):
        target_ordinal(device)
        return compute_capability

    def current_stream(device=None):
        target_ordinal(device)
        return offline_stream

    def reject_cuda_initialization(*_args, **_kwargs):
        raise RuntimeError("compiler workers cannot initialize CUDA")

    # Compile factories use these calls only to describe their target. Keep
    # those operations pure and fail closed on every execution-side entrypoint.
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: max(1, device_ordinal + 1)
    torch.cuda.current_device = lambda: device_ordinal
    torch.cuda.set_device = target_ordinal
    torch.cuda.device = device_scope
    torch.cuda.get_device_capability = get_device_capability
    torch.cuda.get_device_properties = get_device_properties
    torch.cuda.get_device_name = lambda device=None: get_device_properties(device).name
    torch.cuda.current_stream = current_stream
    torch.cuda.default_stream = current_stream
    torch.cuda.is_current_stream_capturing = lambda: False
    torch.cuda.synchronize = reject_cuda_initialization
    torch.cuda.init = reject_cuda_initialization
    torch.cuda._lazy_init = reject_cuda_initialization
    if sm_count < resolved_physical_sm_count:
        from .utils.device import _pin_offline_active_sm_limit

        _pin_offline_active_sm_limit(device_ordinal, sm_count)

    from torch._subclasses.fake_tensor import FakeTensor
    from torch.utils._mode_utils import no_dispatch

    def has_advanced_index(value):
        if isinstance(value, (FakeTensor, list)):
            return True
        if isinstance(value, tuple):
            return any(has_advanced_index(item) for item in value)
        return False

    def meta_index(value):
        if isinstance(value, FakeTensor):
            return torch.empty_strided(
                tuple(value.shape),
                tuple(value.stride()),
                dtype=value.dtype,
                device="meta",
            ).as_strided(
                tuple(value.shape), tuple(value.stride()), value.storage_offset()
            )
        if isinstance(value, tuple):
            return tuple(meta_index(item) for item in value)
        if isinstance(value, list):
            return [meta_index(item) for item in value]
        return value

    original_getitem = torch.Tensor.__getitem__
    original_setitem = torch.Tensor.__setitem__

    def fake_geometry(tensor, index):
        with no_dispatch():
            return original_getitem(meta_index(tensor), meta_index(index))

    def fake_getitem(tensor, index):
        if not isinstance(tensor, FakeTensor):
            return original_getitem(tensor, index)
        geometry = fake_geometry(tensor, index)
        if has_advanced_index(index):
            return torch.empty_strided(
                tuple(geometry.shape),
                tuple(geometry.stride()),
                dtype=tensor.dtype,
                device=tensor.device,
            )
        return tensor.as_strided(
            tuple(geometry.shape),
            tuple(geometry.stride()),
            geometry.storage_offset(),
        )

    def fake_setitem(tensor, index, value):
        if not isinstance(tensor, FakeTensor):
            return original_setitem(tensor, index, value)
        with no_dispatch():
            meta = meta_index(tensor)
            index = meta_index(index)
            value = meta_index(value)
            original_setitem(meta, index, value)
            # Meta index_put_ skips broadcasting checks. Basic assignment to
            # the selected region validates them, including leading ones.
            destination = original_getitem(meta, index)
            original_setitem(destination, Ellipsis, value)

    torch.Tensor.__getitem__ = fake_getitem
    torch.Tensor.__setitem__ = fake_setitem

    # CuTe's PIC object writer resolves the host launch shim while exporting.
    # Loading the shim supplies symbols only; CUDA remains invisible and any
    # execution-side Torch entrypoint above still fails closed.
    import ctypes
    from cutlass.runtime import find_runtime_libraries

    global _WORKER_RUNTIME_LIBRARIES
    _WORKER_RUNTIME_LIBRARIES = tuple(
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        for path in find_runtime_libraries(enable_tvm_ffi=False)
    )

    major, minor = compute_capability
    arch_suffix = "a" if major >= 9 else ""
    from cutlass.cutlass_dsl import CuTeDSL

    CuTeDSL._get_dsl().envar.arch = f"sm_{major}{minor}{arch_suffix}"

    from cutlass.base_dsl.runtime import cuda as cuda_helpers

    _configure_offline_cutlass_device_attributes(
        cuda_helpers, max_shared_memory_per_multiprocessor
    )

    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver

    triton_target = GPUTarget("cuda", major * 10 + minor, 32)

    class OfflineTritonDriver:
        def get_current_device(self):
            return device_ordinal

        def get_device_capability(self, device):
            target_ordinal(device)
            return compute_capability

        def get_current_target(self):
            return triton_target

        def get_current_stream(self, device):
            target_ordinal(device)
            return 0

    driver.set_active(OfflineTritonDriver())
    if torch.cuda.is_initialized():
        raise RuntimeError("compiler worker initialized CUDA during setup")
    original = compiler._call_cute_compile

    def compile_counted(*args, **kwargs):
        with activity.get_lock():
            activity[0] += 1
            activity[1] = max(activity[1], activity[0])
        try:
            return original(*args, **kwargs)
        finally:
            with activity.get_lock():
                activity[0] -= 1

    compiler._call_cute_compile = compile_counted
    previous = knobs.compilation.listener

    def listener(*args, **kwargs):
        global _WORKER_TRITON_COMPILES
        metadata = kwargs.get("metadata", args[1] if len(args) > 1 else {})
        record_program(ProgramKey("triton", metadata["hash"], metadata.get("name", "")))
        if not kwargs.get("cache_hit", args[4] if len(args) > 4 else False):
            _WORKER_TRITON_COMPILES += 1
        if previous is not None:
            previous(*args, **kwargs)

    knobs.compilation.listener = listener


def _run_job(payload: bytes, expected: tuple[ProgramKey, ...]):
    import torch
    from .compiler import compile_cache_info
    from .program_cache import evict_unretained

    job = pickle.loads(payload)
    before_cute = int(compile_cache_info()["compile_misses"])
    before_triton = _WORKER_TRITON_COMPILES
    try:
        with observe_programs() as observed, serialized_compilations():
            result = job.invoke()
            if any(True for _ in _planning_artifacts(result)):
                raise RuntimeError(
                    f"compile factory returned an unresolved planning stub: {job.factory}"
                )
            actual = set(program_keys(result))
        if not observed <= actual or actual != set(expected):

            def descriptions(keys):
                return sorted(f"{key.dialect}:{key.name} ({key.key})" for key in keys)

            raise RuntimeError(
                f"factory program keys changed between planning and compilation: {job.factory}; "
                f"planned-only {descriptions(set(expected) - actual)}, "
                f"compiled-only {descriptions(actual - set(expected))}, "
                f"observed {descriptions(observed - actual)} outside the carriers; args {job.args!r:.600}"
            )
        if torch.cuda.is_initialized():
            raise RuntimeError(
                "compiler worker initialized CUDA while compiling artifacts"
            )
    except Exception as error:
        # Many compiler-specific exception constructors are not pickle-safe.
        raise RuntimeError(f"{job.factory}: {type(error).__name__}: {error}") from error
    completed = (
        os.getpid(),
        int(compile_cache_info()["compile_misses"]) - before_cute,
        _WORKER_TRITON_COMPILES - before_triton,
        expected,
    )
    del result
    evict_unretained(())
    return completed


def _describe_jobs(payloads: tuple[bytes, ...]):
    import torch
    from .compile_plan import evict_planning_artifacts
    from .program_cache import PreparationProgramCache

    cache = PreparationProgramCache()
    try:
        with cache.activate():
            result = tuple(
                (payload, describe_compilation(pickle.loads(payload)).programs)
                for payload in payloads
            )
        if torch.cuda.is_initialized():
            raise RuntimeError(
                "compiler worker initialized CUDA while planning artifacts"
            )
        return result
    except Exception as error:
        raise RuntimeError(
            f"program discovery: {type(error).__name__}: {error}"
        ) from error
    finally:
        cache.clear()
        evict_planning_artifacts()


@dataclass(frozen=True, kw_only=True)
class CompilationSummary:
    jobs: int
    requested_jobs: int
    cute_programs: int
    triton_programs: int
    workers_used: int
    cute_compilations: int
    triton_compilations: int
    peak_parallel_cute_compilations: int
    elapsed_seconds: float


class CompilePool:
    """Deduplicate exact program keys, then pipeline ready complete plan sets."""

    def __init__(
        self,
        *,
        device_ordinal: int,
        compute_capability: tuple[int, int],
        device_uuid: str,
        product_name: str,
        sm_count: int,
        max_shared_memory_per_block: int,
        max_shared_memory_per_multiprocessor: int,
        workers: int,
        physical_sm_count: int | None = None,
        l2_cache_size: int | None = None,
    ):
        if type(device_ordinal) is not int or device_ordinal < 0:
            raise ValueError("compiler pool needs a nonnegative visible device ordinal")
        if type(workers) is not int or workers <= 0:
            raise ValueError("compiler worker count must be positive")
        compute_capability = tuple(compute_capability)
        if len(compute_capability) != 2 or any(
            type(value) is not int or value < 0 for value in compute_capability
        ):
            raise ValueError("compiler pool needs a two-part compute capability")
        device_uuid = str(device_uuid).strip()
        if not device_uuid:
            raise ValueError("compiler pool needs a device UUID")
        product_name = str(product_name).strip()
        if not product_name:
            raise ValueError("compiler pool needs a device product name")
        if type(sm_count) is not int or sm_count <= 0:
            raise ValueError("compiler pool needs a positive SM count")
        if physical_sm_count is None:
            physical_sm_count = sm_count
        elif type(physical_sm_count) is not int or physical_sm_count < sm_count:
            raise ValueError(
                "compiler pool physical_sm_count must be an integer >= sm_count"
            )
        if (
            type(max_shared_memory_per_block) is not int
            or max_shared_memory_per_block <= 0
        ):
            raise ValueError("compiler pool needs a positive shared-memory limit")
        if (
            type(max_shared_memory_per_multiprocessor) is not int
            or max_shared_memory_per_multiprocessor <= 0
        ):
            raise ValueError(
                "compiler pool needs a positive multiprocessor shared-memory limit"
            )
        if l2_cache_size is not None and (
            type(l2_cache_size) is not int or l2_cache_size <= 0
        ):
            raise ValueError("compiler pool l2_cache_size must be a positive integer")
        self._started = time.monotonic()
        self._condition = Condition()
        self._plans: dict[bytes, CompilationPlan] = {}
        self._planning_jobs: dict[bytes, CompileJob] = {}
        self._descriptions = deque()
        self._submitted: set[ProgramKey] = set()
        self._cute_programs = self._triton_programs = 0
        self._completed: set[ProgramKey] = set()
        self._required: deque[CompilationPlan] = deque()
        self._optional: deque[CompilationPlan] = deque()
        # Each queued program maps to the plan that produces it, so coverage
        # checks and promotion stay constant time however deep the queues grow.
        # A promoted plan also remains in the optional queue; dispatch skips it.
        self._queued: dict[ProgramKey, CompilationPlan] = {}
        self._required_ids: set[int] = set()
        self._inflight = 0
        self._inflight_descriptions = 0
        self._limit = workers
        self._optional_cancelled = False
        self._errors: list[BaseException] = []
        self._pids = set()
        self._cute_count = self._triton_count = self._requested_jobs = self._jobs = 0
        self._peak_parallel_cute_compilations = 0
        context = multiprocessing.get_context("spawn")
        self._activity = context.Array("q", (0, 0))
        self._pool: Pool | None = None
        self._workers: tuple = ()
        initializers = worker_initializers()
        try:
            with _offline_compiler_spawn_environment():
                self._pool = context.Pool(
                    processes=workers,
                    initializer=_initialize_worker,
                    initargs=(
                        device_ordinal,
                        compute_capability,
                        device_uuid,
                        product_name,
                        sm_count,
                        max_shared_memory_per_block,
                        max_shared_memory_per_multiprocessor,
                        self._activity,
                        initializers,
                        physical_sm_count,
                        l2_cache_size,
                    ),
                )
            self._workers = tuple(self._pool._pool)
        except BaseException:
            self.close(terminate=True)
            raise

    def _finish(self, result):
        pid, cute, triton, programs = result
        with self._condition:
            self._pids.add(pid)
            self._cute_count += cute
            self._triton_count += triton
            self._completed.update(programs)
            self._inflight -= 1
            self._dispatch()
            self._condition.notify_all()

    def _fail(self, error):
        with self._condition:
            self._errors.append(error)
            self._inflight -= 1
            self._condition.notify_all()

    def describe(self, jobs: Iterable[CompileJob]) -> tuple[bytes, ...]:
        """Queue metadata discovery once per factory invocation."""
        keys = []
        with self._condition:
            if self._pool is None:
                raise RuntimeError("compiler pool is closed")
            self._raise_errors(workers=False)
            for job in jobs:
                payload = pickle.dumps(job, protocol=5)
                keys.append(payload)
                if payload not in self._plans and payload not in self._planning_jobs:
                    self._planning_jobs[payload] = job
                    self._descriptions.append(payload)
            self._dispatch()
        return tuple(keys)

    def descriptions(
        self, keys: tuple[bytes, ...]
    ) -> tuple[CompilationPlan, ...] | None:
        with self._condition:
            self._raise_errors()
            if any(key not in self._plans for key in keys):
                return None
            return tuple(self._plans[key] for key in keys)

    def _finish_descriptions(self, result):
        with self._condition:
            for payload, programs in result:
                self._plans[payload] = CompilationPlan(
                    self._planning_jobs.pop(payload), programs
                )
            self._inflight -= 1
            self._inflight_descriptions -= 1
            self._dispatch()
            self._condition.notify_all()

    def _fail_descriptions(self, error):
        with self._condition:
            self._errors.append(error)
            self._inflight -= 1
            self._inflight_descriptions -= 1
            self._condition.notify_all()

    def plan(self, jobs: Iterable[CompileJob]) -> tuple[CompilationPlan, ...]:
        keys = self.describe(jobs)
        while (result := self.descriptions(keys)) is None:
            self.wait_for_progress()
        return result

    def _dispatch(self):
        # Called under the Condition. Pool.apply_async's queue is bounded here,
        # not merely by the number of worker processes consuming that queue.
        while (
            self._pool is not None and self._inflight < self._limit and not self._errors
        ):
            # Dedicate at most one worker to fast metadata discovery while
            # required compiles are queued (when limit > 1) so future races do
            # not starve behind the current race's compile queue.
            if self._descriptions and (
                not self._required
                or (self._limit > 1 and self._inflight_descriptions == 0)
            ):
                payloads = tuple(
                    self._descriptions.popleft()
                    for _ in range(min(32, len(self._descriptions)))
                )
                self._inflight += 1
                self._inflight_descriptions += 1
                self._pool.apply_async(
                    _describe_jobs,
                    (payloads,),
                    callback=self._finish_descriptions,
                    error_callback=self._fail_descriptions,
                )
                continue
            queue = self._required if self._required else self._optional
            if not queue:
                break
            plan = queue.popleft()
            if queue is self._required:
                self._required_ids.discard(id(plan))
            added = set(plan.programs) - self._submitted
            if not added:
                continue
            self._submitted.update(added)
            for program in added:
                self._queued.pop(program, None)
            self._cute_programs += sum(p.dialect == "cute" for p in added)
            self._triton_programs += sum(p.dialect == "triton" for p in added)
            self._jobs += 1
            self._inflight += 1
            self._pool.apply_async(
                _run_job,
                (pickle.dumps(plan.job, protocol=5), plan.programs),
                callback=self._finish,
                error_callback=self._fail,
            )

    def submit_plans(
        self, plans: Iterable[CompilationPlan], *, required=True
    ) -> tuple[ProgramKey, ...]:
        programs = set()
        with self._condition:
            if self._pool is None:
                raise RuntimeError("compiler pool is closed")
            self._raise_errors(workers=False)
            for plan in plans:
                self._requested_jobs += 1
                programs.update(plan.programs)
                if not required and self._optional_cancelled:
                    continue
                missing = [p for p in plan.programs if p not in self._submitted]
                if not missing:
                    continue
                if required:
                    for program in missing:
                        queued = self._queued.get(program)
                        if queued is not None and id(queued) not in self._required_ids:
                            self._required_ids.add(id(queued))
                            self._required.append(queued)
                if any(program not in self._queued for program in missing):
                    for program in missing:
                        self._queued.setdefault(program, plan)
                    if required:
                        self._required_ids.add(id(plan))
                        self._required.append(plan)
                    else:
                        self._optional.append(plan)
            self._dispatch()
        return tuple(sorted(programs, key=lambda p: (p.dialect, p.key)))

    def submit(
        self, jobs: Iterable[CompileJob], *, required=True
    ) -> tuple[ProgramKey, ...]:
        return self.submit_plans(self.plan(jobs), required=required)

    def cancel_optional(self):
        with self._condition:
            self._optional_cancelled = True
            self._optional.clear()
            self._queued = {
                program: plan
                for program, plan in self._queued.items()
                if id(plan) in self._required_ids
            }
            self._condition.notify_all()

    def wake(self):
        with self._condition:
            self._condition.notify_all()

    def _raise_errors(self, *, workers=True):
        if self._errors:
            raise self._errors[0]
        # Exit checks cost a waitpid per worker. Submissions arrive once per
        # candidate and skip them; every wait path still polls.
        if not workers:
            return
        if self._pool is None:
            raise RuntimeError("compiler pool is closed")
        exited = [
            (worker.pid, worker.exitcode)
            for worker in self._workers
            if worker.exitcode is not None
        ]
        if exited:
            raise RuntimeError(f"preparation compiler worker exited: {exited}")

    @property
    def pending(self):
        with self._condition:
            self._raise_errors()
            return bool(
                self._required or self._optional or self._descriptions or self._inflight
            )

    def wait_for_progress(self, timeout=0.05):
        with self._condition:
            self._raise_errors()
            if self._inflight:
                self._condition.wait(timeout=min(0.05, max(0.0, timeout)))
            self._raise_errors()

    def ready(self, batch: tuple[ProgramKey, ...]) -> bool:
        with self._condition:
            self._raise_errors()
            return all(program in self._completed for program in batch)

    def wait_any(self, batches: Iterable[tuple[ProgramKey, ...]], *, deadline=None):
        batches = tuple(batches)
        with self._condition:
            while True:
                if self._pool is None:
                    raise RuntimeError("compiler pool is closed")
                exited = [
                    (worker.pid, worker.exitcode)
                    for worker in self._workers
                    if worker.exitcode is not None
                ]
                if exited:
                    raise RuntimeError(f"startup compiler worker exited: {exited}")
                if self._errors:
                    raise self._errors[0]
                if any(
                    all(program in self._completed for program in batch)
                    for batch in batches
                ):
                    return
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise TimeoutError("explicit compilation deadline exceeded")
                self._condition.wait(
                    timeout=0.1 if remaining is None else min(0.1, remaining)
                )

    def wait(self, batch, *, deadline=None):
        self.wait_any((batch,), deadline=deadline)

    @property
    def active_compilations(self):
        activity = self._activity
        if activity is None:
            return 0
        with activity.get_lock():
            return int(activity[0])

    @property
    def programs(self):
        return frozenset(self._submitted)

    def summary(self):
        with self._condition:
            activity = self._activity
            peak = (
                self._peak_parallel_cute_compilations
                if activity is None
                else int(activity[1])
            )
            return CompilationSummary(
                jobs=self._jobs,
                requested_jobs=self._requested_jobs,
                cute_programs=self._cute_programs,
                triton_programs=self._triton_programs,
                workers_used=len(self._pids),
                cute_compilations=self._cute_count,
                triton_compilations=self._triton_count,
                peak_parallel_cute_compilations=peak,
                elapsed_seconds=time.monotonic() - self._started,
            )

    def compile(self, jobs, *, deadline=None):
        required = self.submit(jobs)
        self.wait(required, deadline=deadline)
        return self.summary()

    def _release_activity(self):
        activity, self._activity = self._activity, None
        if activity is not None:
            try:
                self._peak_parallel_cute_compilations = int(activity[1])
            except Exception:
                pass
        self._workers = ()

    def close(self, *, terminate=False):
        with self._condition:
            if self._pool is None:
                self._release_activity()
                self._condition.notify_all()
                return
        try:
            if not terminate:
                while self.pending:
                    self.wait_for_progress()
        except BaseException:
            with self._condition:
                pool, self._pool = self._pool, None
                self._release_activity()
                self._condition.notify_all()
            if pool is not None:
                try:
                    pool.terminate()
                    pool.join()
                finally:
                    del pool
            raise
        with self._condition:
            pool, self._pool = self._pool, None
            self._release_activity()
            self._condition.notify_all()
        if pool is not None:
            try:
                pool.terminate() if terminate else pool.close()
                pool.join()
            finally:
                del pool

    def __enter__(self):
        return self

    def __exit__(self, kind, _value, _traceback):
        self.close(terminate=kind is not None)


__all__ = [
    "CompilationPlan",
    "CompilationSummary",
    "CompileJob",
    "CompilePool",
    "describe_compilation",
]
