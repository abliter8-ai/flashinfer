"""One serial preparation lifecycle with cooperative compilation and tuning.

The session fills each plan's prepared slot in place. Plans that are already
prepared are skipped unless a job supplies a different selected configuration.
Plan handles remain stable when their prepared payloads change. Candidate races are
timed in bounded batches; the running best candidate is carried into every
later batch so each candidate is compared head to head with it.
Completed batches checkpoint their measurements and champion before releasing
trials. Restarts resume the same race and tuning shard from that checkpoint.
"""

from __future__ import annotations

import logging
import gc
import hashlib
import math
import os
import pickle
import re
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import Timeout

from b12x._lib.compile_plan import (
    _RESIDENT_PROGRAMS,
    compiled_program_available,
    load_materialized_programs,
    observe_programs,
    retain_compiled_programs,
    unloaded_retained_programs,
)
from b12x._lib.compile_pool import CompilePool, describe_compilation, compile_in_process
from b12x._lib.compiler import discard_prefetched_cute_objects, prefetch_cute_objects
from b12x._lib.program_cache import (
    PreparationProgramCache,
    discard_added_programs,
    evict_unretained,
    program_cache_snapshot,
)
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from ._cache import SelectionCache, _json, cache_identity, digest
from ._efficiency import AutotuneEffort, capture_autotune_effort
from ._discovery import discovery_key, discovery_record, restore_discovery
from ._measurement import (
    COLLECTIVE_MAX_ROUNDS,
    DEFAULT_SAMPLES,
    SURVIVOR_ROUNDS,
    rounds_for_race,
)
from ._ledger import RaceLedger
from ._race_cache import RaceCache, RaceCheckpoint
from ._timing import PreparationTiming
from .device import DetectedDevice, detect_device
from .tuning import _scoring_physical_sm_count_scope
from .types import (
    CandidateResourceIneligibleError,
    CollectiveRequirement,
    CollectiveTuningRequirement,
    FixedMemoryRequirements,
    FrozenMapping,
    MemoryRequirements,
    Plan,
    PreparationProgress,
    PreparationRequest,
    PreparationResult,
    PreparedCall,
    Selection,
    TuningCacheRequirement,
    TuningRequirement,
    _CompositePlan,
    _Prepared,
    _close_all,
    _plan_scope,
    _prime,
    _set_lazy_preparer,
    call_scope,
)

if TYPE_CHECKING:
    from ._collective import _CollectiveCalibration, _CollectiveCalibrationRecord


logger = logging.getLogger("b12x.preparation")

# Local races spanning at least four batches run a matched-clock playoff over
# at most four finalists (carried champion, measured contract default, fastest
# batch winners, and fastest remaining measured candidates) so mid-race thermal
# or clock drift cannot crown a slower late-batch configuration.
_PLAYOFF_MIN_BATCHES = 4
_PLAYOFF_MAX_CANDIDATES = 4


class _CandidateLaunchRejected(Exception):
    """A trial could not launch, but its resources were safely released."""


def _cooperative_launch_rejected(error):
    from cutlass.base_dsl.common import DSLCudaRuntimeError

    return isinstance(error, DSLCudaRuntimeError) and error.error_code == 720


@dataclass
class _Obligation:
    request: PreparationRequest
    configuration: object
    requests: tuple = ()
    candidates: list = field(default_factory=list)
    coverage: dict = field(default_factory=dict)
    selection: Selection | None = None
    key: str | None = None
    candidate_program_identity: str | None = None
    programs: dict = field(default_factory=dict)
    compiled: dict = field(default_factory=dict)
    jobs: dict = field(default_factory=dict)
    compile_assignments: dict = field(default_factory=dict)
    cache_pending: bool = False
    cache_overwrite: bool = True
    collective_calibration: _CollectiveCalibration | None = None
    collective_record: _CollectiveCalibrationRecord | None = None
    ready: bool = False
    planned_candidates: int = 0
    discovery: _Discovery | None = None
    compiles_submitted: bool = False
    payloads: dict = field(default_factory=dict)

    @cached_property
    def memory_requests(self):
        return _memory_requests(self.requests or (self.request,))


@dataclass
class _Discovery:
    """Program discovery for one obligation, advanced in non-blocking steps."""

    candidates: tuple
    key: str | None
    cache: object | None
    cache_checked: bool = False
    lock: object | None = None
    batches: list = field(default_factory=list)
    submitted: bool = False
    done: bool = False


@dataclass(frozen=True)
class _TuningBatch:
    contributions: tuple[TuningRequirement, ...]


class _CallGuard:
    """Run a prepared call's restore and close callbacks at most once each."""

    def __init__(self, call):
        if not isinstance(call, PreparedCall):
            raise TypeError("call factory must return PreparedCall")
        self.call = call
        self._restored = self._closed = False

    def restore(self):
        if not self._restored:
            self._restored = True
            if self.call.restore is not None:
                with call_scope():
                    self.call.restore()

    def close(self):
        if not self._closed:
            self._closed = True
            if self.call.close is not None:
                self.call.close()

    def finish(self):
        try:
            _close_all((self.restore, self.close))
        finally:
            self.call = None


@dataclass
class _Trial:
    index: int
    assignment: object
    config: object
    call: PreparedCall
    guard: _CallGuard
    retained: object
    state: object
    latency_us: float | None = None

    def close(self):
        try:
            self.guard.finish()
        finally:
            self.call = self.state = self.retained = None


# Local metadata and GPU steps share one time slice. Collective readiness and
# pending compilation always return control before more work is admitted.
_ADVANCE_SECONDS = 0.1


# Cross-rank priming assumes co-scheduled ranks: a collective authorization is
# consumed in the round after the exchange, and the local work before the launch
# (autotune rounds) is unbounded, so the barrier converts the shared
# authorization into a launch lockstep. Generous by default: it only ever waits
# during preparation, and must cover the slowest rank's pre-launch round.
def _barrier_timeout_seconds():
    """Return the finite positive collective-barrier deadline from the environment."""
    try:
        timeout = float(os.environ.get("B12X_COLLECTIVE_BARRIER_TIMEOUT", "120"))
    except ValueError as error:
        raise ValueError(
            "B12X_COLLECTIVE_BARRIER_TIMEOUT must be a finite positive number of seconds"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            "B12X_COLLECTIVE_BARRIER_TIMEOUT must be a finite positive number of seconds"
        )
    return timeout


class CollectiveBarrierTimeout(RuntimeError):
    """A collective barrier callback exceeded its deadline."""

    def __init__(
        self,
        key: str,
        ranks: tuple[int, ...],
        arrived: tuple[int, ...] | None = None,
        *,
        timeout: float = 120.0,
    ):
        """Record verified arrivals when the barrier backend supplies them."""
        if arrived is None:
            message = (
                f"collective barrier callback timed out for {key!r} after {timeout:g}s"
            )
        else:
            waiting = tuple(sorted(set(ranks) - set(arrived)))
            message = (
                f"collective barrier timed out for {key!r} after "
                f"{timeout:g}s: ranks {waiting} never entered "
                f"(arrived: {tuple(sorted(arrived))})"
            )
        super().__init__(message)
        self.key = key
        self.ranks = ranks
        self.arrived = None if arrived is None else tuple(sorted(arrived))
        self.timeout = timeout


def _declaration_key(plan):
    """Return the immutable declaration identity used to coalesce requests."""
    if isinstance(plan, _CompositePlan):
        return (
            plan.component_id,
            plan.composite_semantic_version,
            plan.capacity_metadata,
            tuple(
                (count, _declaration_key(child))
                for count, child in plan.variants.items()
            ),
        )
    contract = plan.contract
    return (
        contract.component_id,
        contract.query_schema_version,
        contract.config_schema_version,
        contract.semantic_version,
        contract.candidate_contract_version,
        contract.source_fingerprint,
        FrozenMapping(contract.encode_query(plan.query)),
        plan.invocation,
        None if plan.override is None else contract.config_payload(plan.override),
        plan._device,
    )


def _topological(requests):
    by_name = {}
    for request in requests:
        if not isinstance(request, PreparationRequest):
            raise TypeError("preparation batches contain PreparationRequest values")
        if request.name in by_name:
            raise ValueError(f"duplicate preparation name {request.name!r}")
        by_name[request.name] = request
    missing = {
        name for request in requests for name in request.dependencies
    } - by_name.keys()
    if missing:
        raise ValueError(f"unknown preparation dependencies: {sorted(missing)}")
    ordered, visiting, visited = [], set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError("preparation dependencies contain a cycle")
        if name in visited:
            return
        visiting.add(name)
        for dependency in by_name[name].dependencies:
            visit(dependency)
        visiting.remove(name)
        visited.add(name)
        ordered.append(by_name[name])

    for name in by_name:
        visit(name)
    return ordered


def _child_requests(request):
    plan = request.plan
    return {
        count: child.request(
            name=f"{request.name}/m{count}",
            prepare_call=request.prepare_call[count],
            benchmark_call=None
            if request.benchmark_call is None
            else request.benchmark_call[count],
            dependencies=request.dependencies,
            collective=request.collective,
            retain_benchmark_call=request.retain_benchmark_call,
        )
        for count, child in plan.variants.items()
    }


def _expand_requests(requests):
    requests = list(_topological(requests))
    expanded, composites = [], {}
    for request in requests:
        if request.plan.shared and (
            request.dependencies or request.collective is not None
        ):
            raise ValueError(
                f"shared plan {request.name!r} cannot declare dependencies or collectives"
            )
        if isinstance(request.plan, _CompositePlan):
            children = _child_requests(request)
            composites[request.name] = (request, children)
            expanded.extend(children.values())
        else:
            expanded.append(request)

    from dataclasses import replace

    normalized = []
    for request in expanded:
        dependencies = []
        for name in request.dependencies:
            if name in composites:
                dependencies.extend(
                    child.name for child in composites[name][1].values()
                )
            else:
                dependencies.append(name)
        normalized.append(
            replace(request, dependencies=tuple(dict.fromkeys(dependencies)))
        )
    return _topological(normalized), composites


def _coalesce_requests(requests):
    """Group declaration-equivalent work while preserving its runtime bindings."""
    groups, keys, ranks_by_plan = {}, {}, {}
    for request in requests:
        ranks = None if request.collective is None else request.collective.ranks
        if request.plan in ranks_by_plan and ranks_by_plan[request.plan] != ranks:
            raise ValueError(
                "requests for the same Plan must agree on collective ranks"
            )
        ranks_by_plan[request.plan] = ranks
        prepared = request.plan.prepared
        if prepared is not None and prepared.collective_tuning is not None:
            if ranks != prepared.collective_tuning.ranks:
                raise ValueError(
                    f"retained collective {request.name} cannot use ranks {ranks}; "
                    f"prepared ranks are {prepared.collective_tuning.ranks}"
                )
        key = (
            _declaration_key(request.plan),
            tuple(dict.fromkeys(keys[name] for name in request.dependencies)),
            ranks,
        )
        keys[request.name] = key
        groups.setdefault(key, []).append(request)
    return tuple(tuple(group) for group in groups.values())


def _memory_requests(requests):
    """Keep one representative for each fixed memory binding or dynamic plan."""
    distinct = {}
    for request in requests:
        plan = request.plan
        memory = plan._memory_requirements
        key = (memory, plan.shared) if type(memory) is FixedMemoryRequirements else plan
        distinct.setdefault(key, request)
    return tuple(distinct.values())


def _plans_of(request):
    """Return a request plan and every child plan of a composite request."""
    plan = request.plan
    if isinstance(plan, _CompositePlan):
        return (plan, *plan.variants.values())
    return (plan,)


declaration_key = _declaration_key
expand_requests = _expand_requests
coalesce_requests = _coalesce_requests
iter_plans = _plans_of


_SPARK_DEFAULT_COMPILE_WORKERS = 4
_DISCRETE_BASE_COMPILE_WORKERS = 8
_DISCRETE_MAX_COMPILE_WORKERS = 16
_HOST_OS_HEADROOM_BYTES = 8 << 30
_COMPILE_WORKER_RAM_BYTES = 2 << 30
_LOW_VRAM_RECLAIM_MAX_BYTES = 2 << 30
_LOW_VRAM_RECLAIM_MIN_BYTES = 256 << 20


_MOUNTINFO_OCTAL_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape_mountinfo(field: str) -> str:
    return _MOUNTINFO_OCTAL_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), field)


def _read_lf_lines(path: Path) -> list[str]:
    return [
        raw.decode("utf-8", errors="surrogateescape")
        for raw in path.read_bytes().split(b"\n")
    ]


def _iter_cgroup_v2_dirs(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
):
    try:
        cgroup_lines = _read_lf_lines(cgroups)
        mount_lines = _read_lf_lines(mounts)
    except OSError:
        return
    group = next(
        (line.split(":", 2)[2] for line in cgroup_lines if line.startswith("0::")),
        None,
    )
    if group is None:
        return
    group_path = Path("/" + group.lstrip("/"))
    cgroup2_mounts: list[tuple[Path, Path]] = []
    for line in mount_lines:
        parts = line.split(" - ", 1)
        if len(parts) != 2:
            continue
        left, right = parts
        fs_type = right.split(" ", 1)[0]
        if fs_type != "cgroup2":
            continue
        fields = left.split(" ")
        if len(fields) < 5:
            continue
        subtree_root = Path("/" + _unescape_mountinfo(fields[3]).lstrip("/"))
        mount_point = Path(_unescape_mountinfo(fields[4]))
        cgroup2_mounts.append((subtree_root, mount_point))

    def _walk(start: Path, stop: Path):
        if not start.is_dir():
            return
        current = start
        while True:
            yield current
            if current == stop or current.parent == current:
                break
            current = current.parent

    # Private cgroup namespace: /proc/self/cgroup is namespace-relative while the
    # canonical container mount (/sys/fs/cgroup) reports a non-root host subtree_root.
    # Check it first and return immediately so an extra host-root mount with a
    # colliding child directory cannot misattribute unrelated host limits.
    ns_rel = group_path.relative_to("/")
    for subtree_root, mount_point in cgroup2_mounts:
        if subtree_root != Path("/") and mount_point == private_ns_mount:
            start = mount_point / ns_rel
            if start.is_dir():
                yield from _walk(start, mount_point)
                return

    for subtree_root, mount_point in cgroup2_mounts:
        try:
            rel = group_path.relative_to(subtree_root)
        except ValueError:
            continue
        start = mount_point / rel
        if not start.is_dir():
            continue
        yield from _walk(start, mount_point)


def _cgroup_v2_cpu_quota(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    limits: list[int] = []
    for current in _iter_cgroup_v2_dirs(
        cgroups, mounts, private_ns_mount=private_ns_mount
    ):
        try:
            fields = (current / "cpu.max").read_text().split()
            if len(fields) >= 2 and fields[0] != "max":
                quota = int(fields[0])
                period = int(fields[1])
                if quota > 0 and period > 0:
                    limits.append(max(1, (quota + period - 1) // period))
        except (OSError, ValueError):
            pass
    return min(limits) if limits else None


def _parse_cpuset_list(text: str) -> int | None:
    text = text.strip()
    if not text:
        return None
    total = 0
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            parts = token.split("-", 1)
            start, end = int(parts[0]), int(parts[1])
            if end < start or start < 0:
                return None
            total += end - start + 1
        else:
            if int(token) < 0:
                return None
            total += 1
    return total if total > 0 else None


def _cgroup_v2_cpuset_count(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    counts: list[int] = []
    for current in _iter_cgroup_v2_dirs(
        cgroups, mounts, private_ns_mount=private_ns_mount
    ):
        try:
            parsed = _parse_cpuset_list((current / "cpuset.cpus.effective").read_text())
            if parsed is not None:
                counts.append(parsed)
        except (OSError, ValueError):
            pass
    return min(counts) if counts else None


def _affinity_cpu_count() -> int | None:
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                return affinity
        except OSError:
            pass
    return None


def _effective_cpu_count() -> int:
    count = _affinity_cpu_count()
    if count is None:
        count = max(1, os.cpu_count() or 1)
    quota = _cgroup_v2_cpu_quota()
    if quota is not None:
        return max(1, min(count, quota))
    return count


def _cgroup_v2_inactive_file_bytes(directory: Path) -> int:
    try:
        lines = _read_lf_lines(directory / "memory.stat")
    except OSError:
        return 0
    for line in lines:
        if line.startswith("inactive_file "):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return max(0, int(parts[1]))
                except ValueError:
                    return 0
    return 0


def _cgroup_v2_available_bytes(
    cgroups: Path = Path("/proc/self/cgroup"),
    mounts: Path = Path("/proc/self/mountinfo"),
    *,
    private_ns_mount: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    remaining: list[int] = []
    for current in _iter_cgroup_v2_dirs(
        cgroups, mounts, private_ns_mount=private_ns_mount
    ):
        try:
            raw_max = (current / "memory.max").read_text().strip()
            if raw_max != "max":
                limit = int(raw_max)
                raw_cur = (current / "memory.current").read_text().strip()
                used = max(0, int(raw_cur) - _cgroup_v2_inactive_file_bytes(current))
                remaining.append(max(0, limit - used))
        except (OSError, ValueError):
            pass
    return min(remaining) if remaining else None


def _available_host_memory_bytes(meminfo: Path = Path("/proc/meminfo")) -> int | None:
    avail = None
    try:
        for line in _read_lf_lines(meminfo):
            if line.startswith("MemAvailable:"):
                fields = line.split()
                if len(fields) >= 2:
                    avail = int(fields[1]) * 1024
                break
    except (OSError, ValueError):
        avail = None
    cgroup_avail = _cgroup_v2_available_bytes()
    if avail is None:
        return cgroup_avail
    if cgroup_avail is None:
        return avail
    return min(avail, cgroup_avail)


def _is_integrated_device(device: DetectedDevice) -> bool:
    if device.ordinal is None:
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        return bool(torch.cuda.get_device_properties(device.ordinal).is_integrated)
    except Exception:
        return False


def _distributed_rank_info(session) -> tuple[int, int]:
    """Return ``(rank, world_size)`` for unsharded shared-cache coordination."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            world = int(dist.get_world_size())
            if world > 1:
                return int(dist.get_rank()), world
    except Exception:
        pass
    for rank_var, world_var in (
        ("RANK", "WORLD_SIZE"),
        ("LOCAL_RANK", "LOCAL_WORLD_SIZE"),
    ):
        raw_world = os.environ.get(world_var)
        raw_rank = os.environ.get(rank_var)
        if raw_world is None or raw_rank is None:
            continue
        try:
            world = int(raw_world)
            rank = int(raw_rank)
        except ValueError:
            continue
        if world > 1 and 0 <= rank < world:
            return rank, world
    if session._tuning_rank > 0:
        return session._tuning_rank, session._tuning_rank + 1
    return 0, 1


def _local_co_tenants() -> int:
    raw = os.environ.get("LOCAL_WORLD_SIZE")
    if raw is None:
        return 1
    try:
        value = int(raw)
    except ValueError:
        return 1
    return max(1, value)


def _per_rank_cpu_count(co_tenants: int) -> int:
    effective = _effective_cpu_count()
    if co_tenants <= 1:
        return effective
    affinity = _affinity_cpu_count()
    host_cpus = os.cpu_count() or 0
    cpuset_cpus = _cgroup_v2_cpuset_count()
    if host_cpus > 0 and cpuset_cpus is not None:
        pool_cpus = min(host_cpus, cpuset_cpus)
    else:
        pool_cpus = cpuset_cpus if cpuset_cpus is not None else host_cpus
    if (
        affinity is not None
        and pool_cpus > 0
        and 0 < affinity * co_tenants <= pool_cpus
    ):
        # Affinity is partitioned within the visible host/cpuset pool; keep per-rank
        # affinity, but still divide any shared cgroup cpu.max quota across co-tenants.
        per_rank = min(effective, affinity)
    else:
        per_rank = max(1, effective // co_tenants)
    quota = _cgroup_v2_cpu_quota()
    if quota is not None:
        per_rank = min(per_rank, max(1, quota // co_tenants))
    return max(1, per_rank)


def _default_compile_workers(device):
    override = os.environ.get("B12X_COMPILE_WORKERS")
    if override is not None:
        return int(override)
    identity = device.identity
    if identity is None:
        return _DISCRETE_BASE_COMPILE_WORKERS
    spark = identity.vendor == "nvidia" and identity.product_name in {
        "gb10",
        "nvidia gb10",
    }
    if spark or _is_integrated_device(device):
        return _SPARK_DEFAULT_COMPILE_WORKERS
    co_tenants = _local_co_tenants()
    cpus = _per_rank_cpu_count(co_tenants)
    if cpus >= _DISCRETE_BASE_COMPILE_WORKERS:
        cpu_cap = min(
            _DISCRETE_MAX_COMPILE_WORKERS,
            max(_DISCRETE_BASE_COMPILE_WORKERS, cpus // 4),
        )
    else:
        cpu_cap = cpus
    available_ram = _available_host_memory_bytes()
    if available_ram is not None:
        ram_cap = max(
            1,
            (available_ram - _HOST_OS_HEADROOM_BYTES)
            // (co_tenants * _COMPILE_WORKER_RAM_BYTES),
        )
        return max(1, min(cpu_cap, ram_cap))
    return max(1, cpu_cap)


class PreparationSession:
    def __init__(
        self,
        *,
        device=None,
        autotune=True,
        cache_dir=None,
        namespace=None,
        compile_workers=None,
        rounds=COLLECTIVE_MAX_ROUNDS,
        samples=DEFAULT_SAMPLES,
        cache_only=False,
        race_batch=32,
        race_budget=None,
        cache_policy="cold",
        collective_barrier=None,
        prime=True,
        reclaim_programs=True,
    ):
        """Initialize planning resources and an optional collective entry barrier.

        ``reclaim_programs=False`` disables global program-cache reclamation
        across job completion, autotuning races, pressure/OOM recovery, and
        ``release()``/``close()`` (failed jobs still roll back newly added
        programs via snapshot discard): a first-use (lazy) preparation can run
        after CUDA graph capture, and evicting then unloads executables that
        captured graphs still launch.

        ``collective_barrier(key, ranks)`` runs in a daemon thread and must be
        safe to call there. A timeout does not cancel that callback; another
        preparation job cannot begin until the callback exits.

        ``race_batch`` bounds the candidates timed together; ``race_budget`` is
        accepted for compatibility and no longer limits a batch.

        ``prime=False`` materializes and binds selected plans without running
        their prepare calls. The caller must warm every execution path before
        capture or freeze. Candidate and retained benchmark calls still prime.
        Prepare-call factories, synchronization, program checks, resource
        retention, and restore/close hooks run regardless of this setting.
        """
        if type(prime) is not bool:
            raise TypeError("prime must be a bool")
        self.prime = prime
        if cache_policy not in ("cold", "warm"):
            raise ValueError("cache_policy must be cold or warm")
        self._cache_policy = cache_policy
        self.device = (
            device if isinstance(device, DetectedDevice) else detect_device(device)
        )
        if compile_workers is None:
            compile_workers = _default_compile_workers(self.device)
        for name, value in (
            ("compile_workers", compile_workers),
            ("rounds", rounds),
            ("samples", samples),
            ("race_batch", race_batch),
        ):
            minimum = 0 if name == "compile_workers" else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if race_budget is not None and (
            type(race_budget) is not int or race_budget <= 0
        ):
            raise ValueError("race_budget must be a positive byte count or None")
        if type(autotune) is not bool or type(cache_only) is not bool:
            raise TypeError("autotune and cache_only must be boolean")
        if type(reclaim_programs) is not bool:
            raise TypeError("reclaim_programs must be a bool")
        self.reclaim_programs_enabled = reclaim_programs
        self._autotune_effort = capture_autotune_effort()
        self.autotune = autotune and self._autotune_effort is not AutotuneEffort.OFF
        self.cache_only = cache_only and self._autotune_effort is not AutotuneEffort.OFF
        self.compile_workers, self.rounds, self.samples = (
            compile_workers,
            rounds,
            samples,
        )
        self.race_batch, self.race_budget = race_batch, race_budget
        self.namespace = FrozenMapping(namespace or {})
        if collective_barrier is not None and not callable(collective_barrier):
            raise TypeError("collective_barrier must be callable")
        self.collective_barrier = collective_barrier
        self._barrier_timeout = (
            _barrier_timeout_seconds() if collective_barrier is not None else 120.0
        )
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self._cache = None
        self._race_cache = None
        self._stop = threading.Event()
        if os.environ.get("B12X_AUTOTUNE", "1") == "0":
            self._stop.set()
        self._thread = threading.get_ident()
        self._pool = None
        self._job = None
        self._pending_collective_barrier = None
        self._plans = {}
        self._scratch_limit = None
        self._scratch_limit_locked = False
        self._enumeration_cache = {}
        self._described_candidates = {}
        self._shared = {}
        self._guard = None
        self._tuning_rank = 0
        self._tuning_ranks = (0,)
        self._tuning_cache_synchronized = False
        self.session_id = uuid.uuid4().hex
        self.state = "OPEN"

    def configure_compile_workers(self, workers: int | None = None) -> None:
        """Change compiler concurrency between preparation jobs."""
        self._check_thread()
        if self._job is not None or self._pool is not None:
            raise RuntimeError("compiler concurrency can only change between jobs")
        if workers is None:
            workers = _default_compile_workers(self.device)
        if type(workers) is not int or workers < 0:
            raise ValueError("compile_workers must be an integer of at least 0")
        self.compile_workers = workers

    def configure_tuning_shard(self, rank: int, ranks: tuple[int, ...]) -> None:
        """Assign this process a disjoint share of non-collective candidates."""
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot change tuning ranks during preparation")
        ranks = tuple(ranks)
        if (
            type(rank) is not int
            or rank < 0
            or not ranks
            or any(type(item) is not int or item < 0 for item in ranks)
            or ranks != tuple(sorted(set(ranks)))
            or rank not in ranks
        ):
            raise ValueError(
                "tuning ranks must be sorted, unique, and include this rank"
            )
        self._tuning_rank = rank
        self._tuning_ranks = ranks
        self._tuning_cache_synchronized = False

    def configure_scratch_limit(self, max_bytes: int | None) -> None:
        """Limit each candidate's scratch before starting preparation jobs.

        Autotuning excludes configurations above this byte count. Explicit,
        default, and retained selections must fit. ``None`` removes the limit.
        """
        self._check_thread()
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("scratch limit must be a nonnegative byte count or None")
        if self._scratch_limit_locked and max_bytes != self._scratch_limit:
            raise RuntimeError(
                "scratch limit must be configured before preparation begins"
            )
        self._scratch_limit = max_bytes

    def _candidate_memory(self, requests, config):
        if (
            len(requests) == 1
            and type(requests[0].plan._memory_requirements) is FixedMemoryRequirements
        ):
            requirement = requests[0].plan._memory_requirements.requirements
        else:
            requirements, shared = [], False
            for request in requests:
                plan = request.plan
                if plan.shared and shared and self._scratch_limit is None:
                    continue
                memory = plan._memory_requirements
                if type(memory) is FixedMemoryRequirements:
                    requirement = memory.requirements
                else:
                    with _plan_scope(plan):
                        requirement = memory(config, self.device)
                requirements.append(
                    replace(requirement, persistent=())
                    if plan.shared and shared
                    else requirement
                )
                shared |= plan.shared
            requirement = MemoryRequirements.sequential(requirements)
        if (
            self._scratch_limit is not None
            and requirement.scratch_nbytes > self._scratch_limit
        ):
            raise CandidateResourceIneligibleError(
                f"{requests[0].plan.component_id} configuration {config!r} requires "
                f"{requirement.scratch_nbytes} scratch bytes, exceeding the session "
                f"scratch limit of {self._scratch_limit} bytes"
            )
        return requirement

    @property
    def cache_policy(self):
        """Whether tuning races evict L2 or retain warmed data between samples."""
        return self._cache_policy

    @property
    def scratch_limit(self) -> int | None:
        """Configured per-candidate scratch budget in bytes, or None when unbounded."""
        return self._scratch_limit

    def is_cancelled(self) -> bool:
        """Return True once ``cancel_tuning()`` has been requested on this session."""
        return self._stop.is_set()

    def check_thread(self) -> None:
        """Reject use from another thread or after the session closes."""
        self._check_thread()

    def _check_thread(self):
        """Reject use from another thread or after the session closes."""
        if threading.get_ident() != self._thread:
            raise RuntimeError("only cancel_tuning may run on another thread")
        if self.state == "CLOSED":
            raise RuntimeError("preparation session is closed")

    def selection_cache(self):
        """Return the session selection cache, creating it for CUDA devices."""
        return self._selection_cache()

    def _selection_cache(self):
        """Return the session selection cache, creating it for CUDA devices."""
        if self._cache is None:
            if self.device.ordinal is None:
                raise RuntimeError("selection caching requires a CUDA device")
            root = self.cache_dir
            if root is None:
                from b12x._lib.compiler import _cute_compile_cache_dir

                root = _cute_compile_cache_dir() / "preparation"
            self._cache = SelectionCache(
                root,
                cache_identity(
                    self.namespace.to_dict(),
                    self.device.ordinal,
                    cache_policy=self.cache_policy,
                ),
            )
        return self._cache

    def _race_progress_cache(self):
        if self._race_cache is None:
            path = self._selection_cache().path.with_suffix(".progress.sqlite3")
            self._race_cache = RaceCache(path)
        return self._race_cache

    def _gpu_scope(self):
        """Return the CUDA device context for preparation operations."""
        if self.device.ordinal is None:
            return nullcontext()
        import torch

        return torch.cuda.device(self.device.ordinal)

    def synchronize(self) -> None:
        """Synchronize the preparation device when it is CUDA-backed."""
        self._synchronize()

    def _synchronize(self):
        """Synchronize the preparation device when it is CUDA-backed."""
        if self.device.ordinal is not None:
            import torch

            torch.cuda.synchronize(self.device.ordinal)

    def begin(self, requests, *, autotune=None, selected_configs=None):
        """Start a job, optionally replacing scalar plans' selected configurations.

        ``selected_configs`` maps original scalar plans to validated configurations.
        Choices apply to declaration-equivalent aliases in this batch, preserve
        plan handles, and cannot replace an explicit declaration override.
        Composite children are scalar plans.
        """
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("one preparation job may be active")
        pending = self._pending_collective_barrier
        if pending is not None:
            if not pending.is_set():
                raise RuntimeError("previous collective barrier is still running")
            self._pending_collective_barrier = None
        if autotune is not None and type(autotune) is not bool:
            raise TypeError("job autotune override must be boolean or None")
        requests = tuple(requests)
        _topological(requests)
        selected_configs = dict(selected_configs or {})
        if selected_configs:
            if self.state == "FROZEN":
                raise KernelResolutionFrozenError(
                    "selected configurations cannot change after session freeze"
                )
            expanded, _ = _expand_requests(requests)
            if not selected_configs.keys() <= {item.plan for item in expanded}:
                raise ValueError(
                    "selected configurations must name scalar plans in this batch"
                )
            for group in _coalesce_requests(expanded):
                choices = [
                    (item.plan, selected_configs[item.plan])
                    for item in group
                    if item.plan in selected_configs
                ]
                if not choices:
                    continue
                plan, config = choices[0]
                payload = plan.contract.config_payload(config)
                if any(
                    other.contract.config_payload(value) != payload
                    for other, value in choices[1:]
                ):
                    raise ValueError(
                        "declaration-equivalent plans selected different configurations"
                    )
                for item in group:
                    plan = item.plan
                    plan.contract.configure(
                        plan.query,
                        device=self.device.identity,
                        override=config,
                        search=False,
                    )
                    if (
                        plan.override is not None
                        and plan.contract.config_payload(plan.override) != payload
                    ):
                        raise ValueError(
                            "selected configuration conflicts with the plan override"
                        )
                    selected_configs[plan] = config
        if self.state == "FROZEN":
            for request in requests:
                if any(plan.prepared is None for plan in _plans_of(request)):
                    raise KernelResolutionFrozenError(
                        "new preparation obligation after session freeze"
                    )
        job = PreparationJob(
            self,
            requests,
            autotune=(self.autotune if autotune is None else autotune)
            and self._autotune_effort is not AutotuneEffort.OFF,
            selected_configs=selected_configs,
        )
        self._scratch_limit_locked = True
        self._job = job
        if self.state != "FROZEN":
            self.state = "PREPARING"
        return job

    def prepare(
        self,
        requests,
        *,
        coordinator=None,
        progress=None,
        autotune=None,
        selected_configs=None,
    ):
        requests = tuple(requests)
        if coordinator is None and any(
            request.collective is not None for request in requests
        ):
            raise ValueError("collective preparation requires a coordinator")
        job = self.begin(requests, autotune=autotune, selected_configs=selected_configs)
        authorization = {}
        while True:
            state = job.advance(**authorization)
            if progress is not None:
                progress(state)
            if state.done:
                return job.result()
            if state.ready_collective_tuning is not None:
                authorization = {"collective_tuning": coordinator(state)}
            elif state.ready_cache is not None or state.ready_tuning:
                if coordinator is None:
                    raise ValueError("sharded preparation requires a coordinator")
                key = "cache" if state.ready_cache is not None else "tuning"
                authorization = {key: coordinator(state)}
            else:
                authorization = {
                    "collective_key": coordinator(state)
                    if coordinator is not None
                    else None
                }
            if state.pending_compilation and self._pool is not None:
                self._pool.wait_for_progress()

    def candidate_memory_envelope(self, requests):
        """Return the largest scratch envelope across eligible configurations."""
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot inspect memory while preparation is active")
        expanded, _ = _expand_requests(tuple(requests))
        requirements = []
        for requests in _coalesce_requests(expanded):
            requests = _memory_requests(requests)
            plan = requests[0].plan
            configuration = plan.contract.configure(
                plan.query,
                device=self.device.identity,
                override=plan.override,
                search=self._autotune_effort is not AutotuneEffort.OFF,
            )
            configs = (
                (configuration.pinned,)
                if configuration.pinned is not None
                else (configuration.default,)
                if self._autotune_effort is AutotuneEffort.OFF
                else (
                    configuration.default,
                    *(config for _, config in plan.contract.iterate(configuration)),
                )
            )
            seen = set()
            admitted = 0
            for config in configs:
                payload = plan.contract.config_payload(config)
                if payload in seen:
                    continue
                seen.add(payload)
                try:
                    requirement = self._candidate_memory(requests, config)
                except CandidateResourceIneligibleError:
                    if (
                        self._scratch_limit is None
                        or configuration.pinned is not None
                        or self._autotune_effort is AutotuneEffort.OFF
                    ):
                        raise
                    continue
                admitted += 1
                requirements.append(requirement)
            if not admitted:
                raise CandidateResourceIneligibleError(
                    f"no eligible configurations for {plan.component_id} within "
                    f"the session scratch limit of {self._scratch_limit} bytes"
                )
        return MemoryRequirements.sequential(requirements)

    def cancel_tuning(self):
        self._stop.set()
        pool = self._pool
        if pool is not None:
            pool.wake()

    def _compiler(self):
        if self._pool is None:
            if (
                self.device.ordinal is None
                or self.device.identity is None
                or self.device.uuid is None
                or self.device.max_shared_memory_per_block is None
                or self.device.max_shared_memory_per_multiprocessor is None
            ):
                raise RuntimeError("kernel compilation requires a CUDA device")
            self._pool = CompilePool(
                device_ordinal=self.device.ordinal,
                compute_capability=self.device.identity.compute_capability,
                device_uuid=self.device.uuid,
                product_name=self.device.identity.product_name,
                sm_count=self.device.identity.sm_count,
                max_shared_memory_per_block=self.device.max_shared_memory_per_block,
                max_shared_memory_per_multiprocessor=(
                    self.device.max_shared_memory_per_multiprocessor
                ),
                workers=self.compile_workers,
                physical_sm_count=self.device.physical_sm_count,
                l2_cache_size=self.device.l2_cache_size,
            )
        return self._pool

    def _drain(self):
        if self._pool is not None:
            if self._stop.is_set():
                pool, self._pool = self._pool, None
                summary = pool.summary()
                pool.close(terminate=True)
                return summary
            while self._pool.pending:
                yield "compile"
            summary = self._pool.summary()
            self._pool.close()
            self._pool = None
            return summary
        return None

    def _release_payload(self, plan, prepared):
        if plan in prepared.users:
            prepared.users.remove(plan)
        if plan._prepared is prepared:
            plan._clear()
        if plan._prepared is None:
            self._plans.pop(plan, None)
        if plan.shared:
            key = _declaration_key(plan)
            if self._shared.get(key) is plan and plan.prepared is not prepared:
                if plan.prepared is None:
                    replacement = next(
                        (user for user in prepared.users if user.shared), None
                    )
                    if replacement is None:
                        self._shared.pop(key)
                    else:
                        self._shared[key] = replacement
        if prepared.users or prepared.closed:
            return
        prepared.closed = True
        closers, prepared.closers = prepared.closers, ()
        try:
            _close_all(closers)
        finally:
            prepared.retained = None
            prepared.state = None
            prepared.owners = ()

    def release(self, plan):
        """Drop a plan's prepared state; destroy graphs that replay it first."""
        self.release_many((plan,))

    def release_many(self, plans) -> None:
        """Release a batch after graph teardown, then reclaim unused programs once.

        Global program-cache reclamation is skipped when ``reclaim_programs=False``.
        """
        self._check_thread()
        if self._job is not None:
            raise RuntimeError("cannot release resources during preparation")
        pending = {}

        def collect(plan):
            if plan in pending:
                return
            pending[plan] = plan._prepared
            if isinstance(plan, _CompositePlan):
                for child in plan.variants.values():
                    collect(child)

        for plan in plans:
            collect(plan)
        closers = [
            lambda plan=plan, prepared=prepared: self._release_payload(plan, prepared)
            for plan, prepared in pending.items()
            if prepared is not None
        ]
        if not closers:
            return
        try:
            _close_all((self._synchronize, *closers))
        finally:
            _close_all((self._reclaim_programs,))

    def _discard_added(self, snapshot, owned):
        """Drop programs added by a failed job while keeping live plans."""
        keep = frozenset(
            program
            for plan in self._plans
            if plan.prepared is not None
            for program in plan.prepared.programs
        )
        discard_added_programs(snapshot, owned, keep)
        gc.collect()

    def reclaim_programs(self):
        """Evict unretained compiled programs while keeping live session plans.

        No-op when ``reclaim_programs=False`` (including during ``release()``
        and ``close()``).
        """
        if not self.reclaim_programs_enabled:
            return
        timing = PreparationTiming("cleanup", rank=self._tuning_rank)
        keep = frozenset(
            program
            for plan in self._plans
            if plan.prepared is not None
            for program in plan.prepared.programs
        )
        with timing.span("program_reclamation"):
            removed = evict_unretained(keep)
            gc.collect()
        timing.record("complete", evicted_entries=removed)

    def _reclaim_programs(self):
        return self.reclaim_programs()

    @contextmanager
    def capture(self):
        """Refuse kernel resolution for the duration of a CUDA graph capture."""
        self._check_thread()
        if self._job is not None or self._pool is not None:
            raise RuntimeError("capture requires drained preparation")
        with kernel_resolution_guard("prepared CUDA graph capture"):
            yield

    def freeze(self):
        """Forbid later kernel resolution after all preparation work drains."""
        self._check_thread()
        if self._job is not None or self._pool is not None:
            raise RuntimeError("freeze requires drained preparation")
        if self._guard is None:
            self._guard = kernel_resolution_guard("prepared serving session")
            self._guard.__enter__()
        self.state = "FROZEN"

    def close(self):
        """Release preparation resources and mark the session closed."""
        if self.state == "CLOSED":
            return
        self._check_thread()
        synchronize = bool(self._plans) or self._job is not None
        closers = []
        if self._job is not None:
            closers.append(self._job.close)
        if self._pool is not None:
            pool, self._pool = self._pool, None
            pool.cancel_optional()
            closers.append(pool.close)
        for plan in reversed(tuple(self._plans)):
            prepared = plan._prepared
            if prepared is not None:
                closers.append(
                    lambda plan=plan, prepared=prepared: self._release_payload(
                        plan, prepared
                    )
                )
        if self._guard is not None:
            guard, self._guard = self._guard, None
            closers.append(lambda: guard.__exit__(None, None, None))
        if self._cache is not None:
            closers.append(self._cache.flush)
        if self._race_cache is not None:
            cache, self._race_cache = self._race_cache, None
            closers.append(cache.close)
        self.state = "CLOSED"
        try:
            _close_all(((self._synchronize,) if synchronize else ()) + tuple(closers))
        finally:
            self._plans.clear()
            self._shared.clear()
            self._enumeration_cache.clear()
            self._described_candidates.clear()
            _close_all((self._reclaim_programs,))

    def __enter__(self):
        """Enter the session after validating the owning thread."""
        self._check_thread()
        return self

    def __exit__(self, kind, value, traceback):
        """Close session resources and preserve a body exception if cleanup fails."""
        try:
            self.close()
        except BaseException as error:
            if value is None:
                raise
            value.add_note(f"session cleanup failed: {error!r}")


class PreparationJob:
    def __init__(self, session, requests, *, autotune, selected_configs=None):
        """Initialize state for one bounded sequence of preparation requests."""
        self.session, self.requests = session, requests
        self.autotune = autotune
        self._selected_configs = dict(selected_configs or {})
        self._steps = self._run()
        self._blocked = None
        self._result = None
        self._error = None
        self._closed = False
        self._temporaries = []
        self._new_plans = []
        self._benchmark_closers = []
        self._cache_hits = self._benchmarked = self._overlaps = 0
        self._restored = self._rejected = 0
        self._ran_playoff = False
        self._all_programs = set()
        self._dependency_programs = {}
        self._coverage = {}
        self._described_candidates = session._described_candidates
        self._described_jobs = {}
        self._discovery_locks = {}
        self._available_programs = set()
        self._pipeline = ()
        self._selections = {}
        self._benchmark_calls = {}
        self._plans_by_name = {}
        self._started = time.monotonic()
        self._timing = PreparationTiming("job", rank=session._tuning_rank)
        self._program_cache = PreparationProgramCache(self._timing)
        self._cache_snapshot = (
            None if session.reclaim_programs_enabled else program_cache_snapshot()
        )
        self._last_advance_end = None
        self._phase = "planning"
        self._active_request = None
        self._total_requests = len(requests)
        self._completed_requests = 0
        self._planned_requests = 0
        self._candidates_described = 0
        self._selection_counts = {}
        self._candidate_count = self._candidates_prepared = 0
        self._global_candidate_count = 0
        self._total_candidates = None
        self._candidate_sharded = False
        self._batch_index = self._batch_candidates = 0
        self._completed_rounds = self._total_rounds = self._active_count = 0
        self._latest_round_us = ()
        self._race_eviction = None
        self._compilations = 0
        self._stack_limit = None
        self._reclaimed_stack_limit = None
        self._direct_ready = False
        if session.device.ordinal is not None:
            from b12x._lib.program_cache import stack_limit_bytes

            with session._gpu_scope():
                self._stack_limit = stack_limit_bytes()
                self._reclaimed_stack_limit = self._stack_limit

    def _progress(
        self,
        running,
        pending_compilation,
        ready_collectives,
        done,
        ready_tuning=(),
        ready_cache=None,
        ready_collective_tuning=None,
    ):
        """Build a preparation progress snapshot from the live job state."""
        active_compilations = 0
        if self.session._pool is not None:
            summary = self.session._pool.summary()
            self._compilations = summary.cute_compilations + summary.triton_compilations
            active_compilations = self.session._pool.active_compilations
        phase = (
            "ready"
            if done
            else "waiting for ranks"
            if ready_collectives
            or ready_tuning
            or ready_cache
            or ready_collective_tuning
            else "compiling"
            if pending_compilation and self._phase != "planning programs"
            else self._phase
        )
        request = self._active_request
        return PreparationProgress(
            running,
            pending_compilation,
            ready_collectives,
            done,
            phase=phase,
            component_id="" if request is None else request.plan.component_id,
            request_name="" if request is None else request.name,
            completed_requests=self._completed_requests,
            total_requests=self._total_requests,
            candidate_count=self._candidate_count,
            candidates_prepared=self._candidates_prepared,
            measured_candidates=self._benchmarked,
            completed_rounds=self._completed_rounds,
            total_rounds=self._total_rounds if phase == "autotuning" else 0,
            active_count=self._active_count,
            latest_round_us=self._latest_round_us,
            cache_hits=self._cache_hits,
            compilations=self._compilations,
            active_compilations=active_compilations,
            elapsed_seconds=time.monotonic() - self._started,
            tuning_stopped=self._warmup_only and self.session._stop.is_set(),
            ready_tuning=tuple(ready_tuning),
            candidate_sharded=self._candidate_sharded,
            batch_index=self._batch_index,
            batch_candidates=self._batch_candidates,
            tuning_rank=self.session._tuning_rank,
            total_candidates=self._total_candidates,
            global_candidate_count=self._global_candidate_count,
            selection_counts=tuple(sorted(self._selection_counts.items())),
            ready_cache=ready_cache,
            planned_requests=self._planned_requests,
            candidates_described=self._candidates_described,
            restored_candidates=self._restored,
            rejected_candidates=self._rejected,
            ready_collective_tuning=ready_collective_tuning,
        )

    def _collective_barrier(self, requirement: CollectiveRequirement) -> None:
        """Convert a shared collective authorization into a launch lockstep.

        All participant ranks were authorized for the same requirement in the
        same exchange round, but the local work before any rank launches is
        unbounded (autotune races). The embedder-supplied barrier waits for
        every participant rank to enter before this rank proceeds to the
        launch, so the kernel-side spin window only covers launch jitter.
        """
        barrier = self.session.collective_barrier
        completed = threading.Event()
        errors = []

        def wait_for_peers():
            """Run the embedder barrier and publish its terminal state."""
            try:
                barrier(requirement.key, requirement.ranks)
            except BaseException as error:
                errors.append(error)
            finally:
                completed.set()

        try:
            thread = threading.Thread(target=wait_for_peers, daemon=True)
            self.session._pending_collective_barrier = completed
            try:
                thread.start()
            except BaseException:
                self.session._pending_collective_barrier = None
                raise
            if not completed.wait(self.session._barrier_timeout):
                raise CollectiveBarrierTimeout(
                    requirement.key,
                    requirement.ranks,
                    timeout=self.session._barrier_timeout,
                )
            if errors:
                raise errors[0]
        except CollectiveBarrierTimeout:
            raise
        except Exception as error:
            raise RuntimeError(
                f"collective barrier for {requirement.key!r} failed: {error}"
            ) from error

    def advance(
        self, *, collective_key=None, tuning=None, cache=None, collective_tuning=None
    ):
        """Advance preparation until work completes or reaches a readiness boundary.

        For each ready tuning key, ``tuning`` contains its consolidated winner.
        """
        started = time.perf_counter()
        if self._last_advance_end is not None:
            self._timing.add("between_advances", started - self._last_advance_end)
        try:
            with self._program_cache.activate():
                return self._advance(
                    collective_key=collective_key,
                    tuning=tuning,
                    cache=cache,
                    collective_tuning=collective_tuning,
                )
        finally:
            if self._result is not None or self._closed:
                self._program_cache.clear()
            self._timing.add("advance", time.perf_counter() - started)
            self._timing.record(
                "complete" if self._result is not None else "progress",
                periodic=self._result is None and self._error is None,
                phase=self._phase,
                failed=self._error is not None,
                request=None
                if self._active_request is None
                else self._active_request.name,
                completed_requests=self._completed_requests,
            )
            self._last_advance_end = time.perf_counter()

    def _advance(
        self, *, collective_key=None, tuning=None, cache=None, collective_tuning=None
    ):
        """Run work until it reaches a readiness boundary or time slice."""
        self.session._check_thread()
        if self._error is not None:
            raise self._error
        if self._result is not None:
            return self._progress(False, False, (), True)
        if self._closed:
            raise RuntimeError("preparation job is closed")
        if self._locally_stopped and self.session._pool is not None:
            pool, self.session._pool = self.session._pool, None
            pool.cancel_optional()
            pool.close(terminate=True)
        send_value = None
        if isinstance(self._blocked, CollectiveTuningRequirement):
            if collective_tuning is None:
                return self._progress(
                    False, False, (), False, ready_collective_tuning=self._blocked
                )
            peers = tuple(collective_tuning)
            expected = self._blocked
            if len(peers) != len(expected.ranks) or any(
                not isinstance(item, CollectiveTuningRequirement)
                or (item.key, item.ranks, item.step)
                != (expected.key, expected.ranks, expected.step)
                for item in peers
            ):
                raise ValueError("collective tuning exchange differs from ready work")
            self._blocked = None
            send_value = peers
        elif collective_tuning is not None:
            raise ValueError("collective tuning exchange does not match ready work")
        elif isinstance(self._blocked, TuningCacheRequirement):
            if cache is None:
                return self._progress(
                    False, False, (), False, ready_cache=self._blocked
                )
            snapshots = tuple(cache)
            if not snapshots and self.session._stop.is_set():
                pass
            elif len(snapshots) != len(self._blocked.ranks) or any(
                not isinstance(item, TuningCacheRequirement)
                or item.ranks != self._blocked.ranks
                for item in snapshots
            ):
                raise ValueError(
                    "tuning cache agreement does not match participating ranks"
                )
            self._blocked = None
            send_value = snapshots
        elif cache is not None:
            raise ValueError("tuning cache agreement does not match ready work")
        elif isinstance(self._blocked, CollectiveRequirement):
            if collective_key != self._blocked.key:
                return self._progress(False, False, (self._blocked,), False)
            if self.session.collective_barrier is not None:
                try:
                    self._collective_barrier(self._blocked)
                except BaseException as error:
                    self._error = error
                    try:
                        self.close()
                    except BaseException as cleanup:
                        error.add_note(f"job cleanup failed: {cleanup!r}")
                    raise
            self._blocked = None
        elif isinstance(self._blocked, _TuningBatch):
            required = self._blocked.contributions
            if tuning is None:
                return self._progress(False, False, (), False, required)
            contributions = (
                (tuning,) if isinstance(tuning, TuningRequirement) else tuple(tuning)
            )
            expected = {item.key: item for item in required}
            grouped = {key: [] for key in expected}
            if not contributions and self.session._stop.is_set():
                pass
            else:
                for item in contributions:
                    if (
                        not isinstance(item, TuningRequirement)
                        or item.key not in expected
                        or item.ranks != expected[item.key].ranks
                    ):
                        raise ValueError(
                            "tuning consolidation does not match pending races"
                        )
                    grouped[item.key].append(item)
                for items in grouped.values():
                    if len(items) != 1 or items[0].assignment is None:
                        raise ValueError(
                            "tuning consolidation does not match pending races"
                        )
            self._blocked = None
            send_value = contributions
        elif isinstance(self._blocked, TuningRequirement):
            if tuning is None:
                return self._progress(False, False, (), False, (self._blocked,))
            if (
                not isinstance(tuning, TuningRequirement)
                or tuning.key != self._blocked.key
                or tuning.ranks != self._blocked.ranks
                or tuning.assignment is None
            ):
                raise ValueError("tuning authorization does not match ready work")
            self._blocked = None
            send_value = tuning
        elif collective_key is not None:
            raise ValueError("collective authorization does not match ready work")
        elif tuning is not None:
            raise ValueError("tuning authorization does not match ready work")
        try:
            deadline = time.monotonic() + _ADVANCE_SECONDS
            while True:
                started = time.perf_counter()
                try:
                    signal = self._steps.send(send_value)
                finally:
                    self._timing.add(self._phase, time.perf_counter() - started)
                send_value = None
                if isinstance(signal, CollectiveTuningRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(
                        False, False, (), False, ready_collective_tuning=signal
                    )
                if isinstance(signal, TuningCacheRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (), False, ready_cache=signal)
                if isinstance(signal, CollectiveRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (signal,), False)
                if isinstance(signal, _TuningBatch):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (), False, signal.contributions)
                if isinstance(signal, TuningRequirement):
                    self._release_discovery_locks()
                    self._blocked = signal
                    return self._progress(False, False, (), False, (signal,))
                if signal == "compile":
                    return self._progress(False, True, (), False)
                if time.monotonic() >= deadline:
                    break
        except StopIteration as finished:
            self._result = finished.value
            self.session._job = None
            if self.session.state != "FROZEN":
                self.session.state = "READY"
            return self._progress(False, False, (), True)
        except BaseException as error:
            self._error = error
            try:
                self.close()
            except BaseException as cleanup:
                error.add_note(f"job cleanup failed: {cleanup!r}")
            raise
        return self._progress(True, False, (), False)

    def result(self):
        if self._error is not None:
            raise self._error
        if self._result is None:
            raise RuntimeError("preparation is not complete")
        return self._result

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._release_race_resources()
        closers = [self._steps.close, *reversed(self._temporaries)]
        self._temporaries.clear()
        closers.extend(lock.release for lock in list(self._discovery_locks))
        self._discovery_locks.clear()
        if self.session._cache is not None:
            closers.append(self.session._cache.flush)
        if self._result is None:
            closers.extend(reversed(self._benchmark_closers))
            self._benchmark_closers.clear()
            for plan in reversed(self._new_plans):
                prepared = plan._prepared
                if prepared is not None:
                    closers.append(
                        lambda plan=plan, prepared=prepared: (
                            self.session._release_payload(plan, prepared)
                        )
                    )
        if self.session._pool is not None:
            pool, self.session._pool = self.session._pool, None
            pool.cancel_optional()
            closers.append(lambda: pool.close(terminate=self._error is not None))
        self.session._job = None
        try:
            _close_all(closers)
        finally:
            self._program_cache.clear()
            snapshot, self._cache_snapshot = self._cache_snapshot, None
            if self._result is None:
                if snapshot is None:
                    _close_all((self.session._reclaim_programs,))
                else:
                    _close_all(
                        (
                            lambda: self.session._discard_added(
                                snapshot, self._all_programs
                            ),
                        )
                    )

    def _choice_key(self, obligation, selections):
        if obligation.candidate_program_identity is None:
            return None
        request, configuration = obligation.request, obligation.configuration
        dependencies = []
        for name in request.dependencies:
            if name not in selections:
                return None
            selection, contract = selections[name]
            dependencies.append(
                {
                    "component": selection.component_id,
                    "query": selection.query.to_dict(),
                    "config": contract.config_payload(selection.config).to_dict(),
                    "semantic_version": contract.semantic_version,
                }
            )
        contract = request.plan.contract
        selected_configs = getattr(self, "_selected_configs", ())
        pin = (
            request.plan.override
            if request.plan in selected_configs
            else configuration.pinned
        )
        identity = {
            "component": contract.component_id,
            "query_schema": contract.query_schema_version,
            "config_schema": contract.config_schema_version,
            "semantic_version": contract.semantic_version,
            "candidate_contract_version": contract.candidate_contract_version,
            "candidate_contract_fingerprint": contract.source_fingerprint,
            "query": configuration.encoded_query.to_dict(),
            "invocation": request.plan.invocation.to_dict(),
            "pin": None if pin is None else contract.config_payload(pin).to_dict(),
            "dependencies": dependencies,
            "candidate_programs": obligation.candidate_program_identity,
            "measurement": {
                "rounds": rounds_for_race(
                    self.session.rounds, collective=request.collective is not None
                ),
                "samples": self.session.samples,
            },
        }
        return digest(identity)

    def _score_candidate(self, obligation, config, latency_us: float) -> float:
        scorer = obligation.request.plan.contract.candidate_score_us
        if scorer is None:
            return float(latency_us)
        with _scoring_physical_sm_count_scope(self.session.device.physical_sm_count):
            raw = scorer(
                obligation.configuration.query,
                obligation.configuration.device,
                config,
                float(latency_us),
            )
        if isinstance(raw, bool):
            raise ValueError(
                "candidate_score_us must return a finite nonnegative float"
            )
        scored = float(raw)
        if not math.isfinite(scored) or scored < 0:
            raise ValueError(
                "candidate_score_us must return a finite nonnegative float"
            )
        return scored

    def _score_fns(self, obligation, trials):
        if obligation.request.plan.contract.candidate_score_us is None:
            return None
        return tuple(
            partial(self._score_candidate, obligation, trial.config) for trial in trials
        )

    def _resolve_selected_assignment(self, plan, configuration, target_config):
        """Recover the tuning-space assignment lowering to ``target_config``."""
        if (
            configuration.space is None
            or configuration.space.autotune_effort is AutotuneEffort.OFF
        ):
            return None
        target_payload = plan.contract.config_payload(target_config)
        effort = configuration.space.autotune_effort
        enum_key = (
            _declaration_key(plan),
            self.session.device.identity,
            effort,
        )
        enumerated = self.session._enumeration_cache.get(enum_key)
        if enumerated is not None:
            candidates, _, _ = enumerated
            for assignment, config in candidates:
                if plan.contract.config_payload(config) == target_payload:
                    return assignment
            return None
        for assignment, config in plan.contract.iterate(configuration):
            if plan.contract.config_payload(config) == target_payload:
                return assignment
        return None

    def _selection(self, obligation, config, source, assignment=None):
        if self.session._scratch_limit is not None:
            self.session._candidate_memory(obligation.memory_requests, config)
        return Selection(
            obligation.request.plan.component_id,
            obligation.configuration.encoded_query,
            config,
            source,
            assignment,
        )

    def _validate_retained_scratch(self, obligation, prepared):
        if self.session._scratch_limit is None:
            return
        self.session._candidate_memory(
            obligation.memory_requests, prepared.selection.config
        )

    def _lookup(self, obligation, selections):
        if obligation.selection is not None:
            return
        obligation.key = self._choice_key(obligation, selections)
        if obligation.key is None:
            return
        with self._timing.span("cache_lookup"):
            cache = self.session._selection_cache()
            record = cache.get(obligation.key)
        if record is None:
            return
        configuration, contract = (
            obligation.configuration,
            obligation.request.plan.contract,
        )
        assignment = FrozenMapping(record["assignment"])
        config = contract._lower(configuration.query, configuration.device, assignment)
        obligation.selection = self._selection(obligation, config, "cached", assignment)
        obligation.coverage = dict(record["coverage"])
        self._cache_hits += 1

    def _alias_shared(self, obligation):
        """Install an equal shared declaration's payload; True when aliased."""
        plan = obligation.request.plan
        if not plan.shared:
            return False
        owner = self.session._shared.get(_declaration_key(plan))
        if owner is None or owner is plan or owner.prepared is None:
            return False
        prepared = owner.prepared
        if obligation.selection is not None and plan.contract.config_payload(
            prepared.selection.config
        ) != plan.contract.config_payload(obligation.selection.config):
            return False
        if (
            prepared.selection.source == "default"
            and self.autotune
            and not self.session._stop.is_set()
        ):
            return False
        self._validate_retained_scratch(obligation, prepared)
        previous = plan._prepared
        prepared.users.append(plan)
        plan._install(prepared)
        if previous is not None and previous is not prepared:
            self.session._release_payload(plan, previous)
        self.session._plans[plan] = None
        self._new_plans.append(plan)
        obligation.selection = prepared.selection
        obligation.ready = True
        return True

    @property
    def _locally_stopped(self):
        request = self._active_request
        if (
            request is not None
            and request.collective is not None
            and request.plan.contract.collective_signature is not None
        ):
            # Collective cancellation is agreed at drained group boundaries.
            return False
        return self.session._stop.is_set()

    @property
    def _warmup_only(self):
        return not self.session.cache_only and (
            not self.autotune or self._locally_stopped
        )

    def _direct_compilation(self):
        if self._direct_ready:
            return
        if self.session._pool is not None:
            pool, self.session._pool = self.session._pool, None
            pool.close(terminate=True)
        from b12x._lib.compile_plan import evict_planning_artifacts

        evict_planning_artifacts()
        self._direct_ready = True

    def _configure(self, groups):
        obligations, requirements = [], []
        for requests in groups:
            request = next(
                (
                    item
                    for item in requests
                    if item.plan.prepared is not None
                    and (
                        not self.autotune
                        or self._locally_stopped
                        or item.plan.selection.source != "default"
                    )
                ),
                None,
            )
            if request is None:
                request = next(
                    (item for item in requests if item.benchmark_call is not None),
                    requests[0],
                )
            requests = (request, *(item for item in requests if item is not request))
            self._active_request = request
            self._candidate_count = self._candidates_prepared = 0
            self._candidate_sharded = False
            plan = request.plan
            caps_device = plan._device
            if caps_device is None:
                caps_device = getattr(plan.query, "device", None)
            if caps_device is not None:
                import torch

                resolved = torch.device(caps_device)
                if (
                    resolved.type != "cuda"
                    or resolved.index != self.session.device.ordinal
                ):
                    raise ValueError("declaration and session devices differ")
            configuration = plan.contract.configure(
                plan.query,
                device=self.session.device.identity,
                override=self._selected_configs.get(plan, plan.override),
                search=not self._warmup_only,
            )
            obligation = _Obligation(request, configuration, requests=requests)
            obligations.append(obligation)
            prepared = plan.prepared
            if plan in self._selected_configs:
                obligation.selection = self._selection(
                    obligation, configuration.pinned, "override"
                )
                same_payload = prepared is not None and plan.contract.config_payload(
                    prepared.selection.config
                ) == plan.contract.config_payload(obligation.selection.config)
                if same_payload:
                    self._validate_retained_scratch(obligation, prepared)
                    obligation.selection = prepared.selection
                    obligation.ready = True
                if (
                    self.autotune
                    and not self._warmup_only
                    and not self.session.cache_only
                    and request.collective is None
                    and prepared is not None
                    and prepared.cache_candidate_program_identity is not None
                    and configuration.space is not None
                    and configuration.space.autotune_effort is not AutotuneEffort.OFF
                    and (
                        self.session._cache is not None
                        or self.session.device.ordinal is not None
                    )
                ):
                    if same_payload:
                        if prepared.selection.assignment is not None:
                            obligation.candidate_program_identity = (
                                prepared.cache_candidate_program_identity
                            )
                            obligation.coverage = (
                                {}
                                if prepared.cache_coverage is None
                                else prepared.cache_coverage.to_dict()
                            )
                            obligation.cache_pending = True
                            obligation.cache_overwrite = True
                    else:
                        assignment = self._resolve_selected_assignment(
                            plan, configuration, configuration.pinned
                        )
                        if assignment is not None:
                            obligation.selection = self._selection(
                                obligation,
                                configuration.pinned,
                                "override",
                                assignment,
                            )
                            obligation.candidate_program_identity = (
                                prepared.cache_candidate_program_identity
                            )
                            obligation.coverage = (
                                {}
                                if prepared.cache_coverage is None
                                else prepared.cache_coverage.to_dict()
                            )
                            obligation.cache_pending = True
                            obligation.cache_overwrite = True
            elif prepared is not None and (
                not self.autotune
                or self._locally_stopped
                or prepared.selection.source != "default"
            ):
                self._validate_retained_scratch(obligation, prepared)
                obligation.selection = prepared.selection
                obligation.ready = True
            elif self._alias_shared(obligation):
                pass
            elif configuration.pinned is not None:
                obligation.selection = self._selection(
                    obligation, configuration.pinned, "override"
                )
            elif self._warmup_only or (
                configuration.space is not None
                and configuration.space.autotune_effort is AutotuneEffort.OFF
            ):
                obligation.selection = self._selection(
                    obligation, configuration.default, "default"
                )
            else:
                single_product = all(
                    len(knob.values) == 1 for knob in configuration.space.knobs
                )
                if (
                    obligation.selection is None
                    and not single_product
                    and not self.session.cache_only
                    and (not self.autotune or self._locally_stopped)
                ):
                    obligation.selection = self._selection(
                        obligation, configuration.default, "default"
                    )
                if obligation.selection is None:
                    effort = (
                        configuration.space.autotune_effort
                        if configuration.space is not None
                        else self.session._autotune_effort
                    )
                    enum_key = (
                        _declaration_key(plan),
                        self.session.device.identity,
                        effort,
                    )
                    enumerated = self.session._enumeration_cache.get(enum_key)
                    if enumerated is not None:
                        candidates, coverage, payloads = enumerated
                        coverage = dict(coverage)
                        obligation.candidates.extend(candidates)
                        obligation.payloads.update(payloads)
                        complete = True
                    else:
                        iterator = plan.contract.iterate(configuration)
                        while not iterator.done:
                            if (
                                not single_product
                                and self._locally_stopped
                                and not self.session.cache_only
                            ):
                                break
                            try:
                                candidate = iterator.step()
                            except StopIteration:
                                break
                            if candidate is not None:
                                obligation.candidates.append(candidate)
                            if iterator.cartesian_count % 256 == 0:
                                yield "metadata"
                        complete = iterator.done
                        coverage = {
                            "cartesian_count": iterator.cartesian_count,
                            "legal_count": iterator.legal_count,
                            "effective_count": iterator.effective_count,
                            "measured_count": 0,
                        }
                        # Equal declarations enumerate to the same candidates; an
                        # interrupted enumeration describes the stop, not the space.
                        obligation.payloads.update(iterator.payloads)
                        if complete:
                            self.session._enumeration_cache[enum_key] = (
                                tuple(obligation.candidates),
                                dict(coverage),
                                dict(iterator.payloads),
                            )
                    if self.session._scratch_limit is not None:
                        eligible = []
                        for candidate in obligation.candidates:
                            try:
                                self.session._candidate_memory(
                                    obligation.memory_requests, candidate[1]
                                )
                            except CandidateResourceIneligibleError:
                                continue
                            eligible.append(candidate)
                        excluded = len(obligation.candidates) - len(eligible)
                        obligation.candidates = eligible
                        coverage = dict(coverage)
                        coverage["scratch_ineligible_count"] = excluded
                        obligation.coverage = dict(coverage)
                    self._global_candidate_count = self._candidate_count = len(
                        obligation.candidates
                    )
                    if complete and not obligation.candidates:
                        if self.session._scratch_limit is not None and excluded:
                            raise CandidateResourceIneligibleError(
                                f"no eligible configurations for {plan.component_id} "
                                f"within the session scratch limit of "
                                f"{self.session._scratch_limit} bytes"
                            )
                        raise ValueError(
                            f"no eligible configurations for {plan.component_id}"
                        )
                    if complete and len(obligation.candidates) == 1:
                        assignment, config = obligation.candidates[0]
                        obligation.selection = self._selection(
                            obligation, config, "fixed", assignment
                        )
                    elif self._locally_stopped and not self.session.cache_only:
                        obligation.selection = self._selection(
                            obligation, configuration.default, "default"
                        )
                    if obligation.selection is None:
                        obligation.coverage = dict(coverage)
            if obligation.ready:
                record = plan.prepared.collective_tuning
                if record is not None:
                    obligation.collective_record = record
                    obligation.key = record.key
                    obligation.coverage = record.coverage.to_dict()
            for item in obligation.memory_requests:
                if (
                    item.plan.prepared is not None
                    and item.plan.selection == obligation.selection
                    or item is not request
                    and item.plan.shared
                    and plan.shared
                ):
                    continue
                config = (
                    configuration.default
                    if obligation.selection is None
                    else obligation.selection.config
                )
                memory = item.plan._memory_requirements
                if type(memory) is FixedMemoryRequirements:
                    requirements.append(memory.requirements)
                else:
                    with _plan_scope(item.plan):
                        requirements.append(memory(config, self.session.device))
            self._planned_requests += 1
            yield "metadata"
        MemoryRequirements.sequential(requirements)
        rank_index = self.session._tuning_ranks.index(self.session._tuning_rank)
        rank_count = len(self.session._tuning_ranks)
        for obligation in obligations:
            if obligation.selection is None:
                obligation.planned_candidates = len(
                    obligation.candidates
                    if obligation.request.collective is not None
                    else obligation.candidates[rank_index::rank_count]
                )
        self._total_candidates = sum(item.planned_candidates for item in obligations)
        return obligations

    def _describe_candidates(self, obligation):
        """Complete program discovery for an obligation, waiting as needed."""
        self._phase = "planning programs"
        yield from self._advance_discovery(obligation, wait=True)

    def _advance_discovery(self, obligation, *, wait):
        """Advance one obligation's discovery; with ``wait`` it runs to completion.

        Without ``wait`` the step never blocks on the pool or another rank's
        discovery lock, so later obligations can be described while the current
        race measures.
        """
        if obligation.candidate_program_identity is not None:
            return
        plan = obligation.request.plan
        contract = plan.contract
        state = obligation.discovery
        if state is None or state.done:
            catalog_key = self._candidate_catalog_key(obligation)
            cached = self._described_candidates.get(catalog_key)
            if cached is not None:
                (
                    obligation.candidate_program_identity,
                    compiled,
                    programs,
                ) = cached
                obligation.compiled = dict(compiled)
                obligation.programs = dict(programs)
                if wait:
                    self._candidates_described = len(obligation.candidates)
                return
            candidates = []
            for assignment, config in obligation.candidates:
                if self._warmup_only:
                    return
                payload = self._payload(obligation, config)
                jobs = tuple(plan._compile_jobs(config, self.session.device))
                obligation.jobs[payload] = jobs
                candidates.append((assignment, payload, jobs))
                if len(candidates) % 32 == 0:
                    yield "metadata"
            with self._timing.span("discovery_key"):
                key = discovery_key(candidates, self.session.device)
            cache = self.session._race_progress_cache() if key is not None else None
            state = obligation.discovery = _Discovery(tuple(candidates), key, cache)
        if wait:
            self._candidates_described = 0
        if state.cache is not None and state.lock is None:
            admitted = wait or len(self._discovery_locks) < max(
                1, self.session.compile_workers
            )
            if state.cache_checked and not admitted:
                return
            record = state.cache.load_discovery(state.key)
            state.cache_checked = True
            if record is None:
                # Bound open discovery descriptors while compiler work is pending.
                # Required discovery bypasses admission so the active race can progress.
                if not admitted:
                    return
                lock = state.cache.discovery_lock(state.key)
                while True:
                    if self._warmup_only:
                        return
                    try:
                        lock.acquire(timeout=0)
                        break
                    except Timeout:
                        if not wait:
                            return
                        self._release_discovery_locks(exclude=state)
                        yield "compile"
                record = state.cache.load_discovery(state.key)
                if record is None:
                    state.lock = lock
                    self._discovery_locks[lock] = state
                else:
                    lock.release()
            if record is not None:
                (
                    obligation.candidate_program_identity,
                    obligation.compiled,
                    obligation.programs,
                ) = restore_discovery(state.candidates, record)
                self._finish_discovery(obligation, state, publish=False)
                return
        try:
            completed = yield from self._discover_candidates(obligation, state, wait)
        except BaseException:
            self._release_discovery_lock(state)
            raise
        if not completed:
            if self._warmup_only:
                self._release_discovery_lock(state)
            return
        self._finish_discovery(obligation, state, publish=True)

    def _release_discovery_lock(self, state):
        lock, state.lock = state.lock, None
        if lock is not None:
            self._discovery_locks.pop(lock, None)
            lock.release()

    def _release_discovery_locks(self, *, exclude=None):
        """Release uncommitted discovery locks before waiting on peers or another lock."""
        for _, state in list(self._discovery_locks.items()):
            if state is exclude:
                continue
            self._release_discovery_lock(state)

    def _finish_discovery(self, obligation, state, *, publish):
        if publish and state.cache is not None:
            state.cache.save_discovery(
                state.key,
                discovery_record(
                    state.candidates,
                    obligation.compiled,
                    obligation.candidate_program_identity,
                ),
            )
        self._release_discovery_lock(state)
        state.done = True
        if obligation.request is self._active_request:
            self._candidates_described = len(obligation.candidates)
        self._described_candidates[self._candidate_catalog_key(obligation)] = (
            obligation.candidate_program_identity,
            dict(obligation.compiled),
            dict(obligation.programs),
        )

    def _dependency_configs(self, request, selections):
        return tuple(
            (
                selections[name][0].component_id,
                selections[name][0].query,
                selections[name][1].config_payload(selections[name][0].config),
            )
            for name in request.dependencies
            if name in selections
        )

    def _populate_candidates_for_discovery(self, obligation):
        """Populate candidate space for metadata-only discovery after dependency changes."""
        if obligation.candidates:
            return True
        plan = obligation.request.plan
        configuration = obligation.configuration
        if (
            configuration.space is None
            or configuration.space.autotune_effort is AutotuneEffort.OFF
        ):
            return False
        effort = configuration.space.autotune_effort
        enum_key = (
            _declaration_key(plan),
            self.session.device.identity,
            effort,
        )
        enumerated = self.session._enumeration_cache.get(enum_key)
        if enumerated is not None:
            candidates, _, payloads = enumerated
            obligation.candidates.extend(candidates)
            obligation.payloads.update(payloads)
            complete = True
        else:
            iterator = plan.contract.iterate(configuration)
            while not iterator.done:
                if self._warmup_only:
                    return False
                try:
                    candidate = iterator.step()
                except StopIteration:
                    break
                if candidate is not None:
                    obligation.candidates.append(candidate)
                if iterator.cartesian_count % 256 == 0:
                    yield "metadata"
            complete = iterator.done
            obligation.payloads.update(iterator.payloads)
            if complete:
                coverage = {
                    "cartesian_count": iterator.cartesian_count,
                    "legal_count": iterator.legal_count,
                    "effective_count": iterator.effective_count,
                    "measured_count": 0,
                }
                self.session._enumeration_cache[enum_key] = (
                    tuple(obligation.candidates),
                    dict(coverage),
                    dict(iterator.payloads),
                )
        if not complete:
            return False
        if self.session._scratch_limit is not None:
            eligible = []
            for candidate in obligation.candidates:
                try:
                    self.session._candidate_memory(
                        obligation.memory_requests, candidate[1]
                    )
                except CandidateResourceIneligibleError:
                    continue
                eligible.append(candidate)
            obligation.candidates = eligible
        return bool(obligation.candidates)

    def _candidate_catalog_key(self, obligation):
        declaration = _declaration_key(obligation.request.plan)
        space = obligation.configuration.space
        effort = (
            space.autotune_effort
            if space is not None
            else self.session._autotune_effort
        )
        dep_configs = self._dependency_configs(obligation.request, self._selections)
        base = (declaration, self.session.device.identity, effort, dep_configs)
        if self.session._scratch_limit is None:
            return base
        return (
            *base,
            tuple(
                (FrozenMapping(assignment), self._payload(obligation, config))
                for assignment, config in obligation.candidates
            ),
        )

    def _discover_candidates(self, obligation, state, wait):
        """Describe programs through the pool; True once every candidate is known."""
        contract = obligation.request.plan.contract
        if self.session.compile_workers and self.session.device.ordinal is not None:
            pool = self.session._compiler()
            if not state.submitted:
                batch_size = 32 * self.session.compile_workers
                for start in range(0, len(obligation.candidates), batch_size):
                    jobs, configs = [], []
                    for _, config in obligation.candidates[start : start + batch_size]:
                        payload = self._payload(obligation, config)
                        candidate_jobs = obligation.jobs[payload]
                        configs.append((payload, len(candidate_jobs)))
                        jobs.extend(candidate_jobs)
                    state.batches.append((pool.describe(jobs) if jobs else (), configs))
                state.submitted = True
            while state.batches:
                if self._warmup_only:
                    return False
                keys, configs = state.batches[0]
                descriptions = pool.descriptions(keys) if keys else ()
                if descriptions is None:
                    if not wait:
                        return False
                    yield from self._pump_pipeline(obligation)
                    yield "compile"
                    continue
                offset = 0
                for payload, count in configs:
                    compiled = descriptions[offset : offset + count]
                    offset += count
                    obligation.compiled[payload] = compiled
                    obligation.programs[payload] = frozenset(
                        p for item in compiled for p in item.programs
                    )
                    if wait:
                        self._candidates_described += 1
                state.batches.pop(0)
                yield "metadata"
        checksum = hashlib.sha256()
        for count, (assignment, config) in enumerate(obligation.candidates, 1):
            programs = yield from self._describe_programs(obligation, config)
            if self._warmup_only:
                return False
            checksum.update(
                _json(
                    (
                        assignment.to_dict(),
                        self._payload(obligation, config).to_dict(),
                        sorted((p.dialect, p.key) for p in programs),
                    )
                ).encode()
            )
            if wait:
                self._candidates_described = max(self._candidates_described, count)
        obligation.candidate_program_identity = checksum.hexdigest()
        return True

    def _pump_pipeline(self, current):
        """Run discovery, cache lookups and compile submission ahead of the race.

        Later obligations are described while the current one measures, looked
        up once their dependencies are selected, and their local candidates'
        programs are queued behind the current race's compiles so the pool stays
        busy. Nothing here blocks on the pool.
        """
        if (
            self._warmup_only
            or self.session.cache_only
            or not self.autotune
            or not self.session.compile_workers
        ):
            return
        remaining = []
        pipeline = self._pipeline
        for position, obligation in enumerate(pipeline):
            if self._locally_stopped:
                self._pipeline = remaining + list(pipeline[position:])
                return
            if (
                obligation.ready
                or obligation.selection is not None
                or obligation.compiles_submitted
            ):
                continue
            remaining.append(obligation)
            if obligation is current or any(
                name not in self._plans_by_name
                for name in obligation.request.dependencies
            ):
                continue
            yield from self._advance_discovery(obligation, wait=False)
            if (
                obligation.candidate_program_identity is None
                or obligation.request.collective is not None
            ):
                continue
            if obligation.key is None:
                self._lookup(obligation, self._selections)
            if obligation.selection is None and obligation.key is not None:
                self._submit_candidate_compiles(obligation)
        self._pipeline = [
            item
            for item in remaining
            if not (item.ready or item.selection is not None or item.compiles_submitted)
        ]

    def _checkpoint_key(self, obligation, rank_index, rank_count):
        payload = {
            "race": obligation.key,
            "shard_index": rank_index,
            "shard_count": rank_count,
            "rounds": rounds_for_race(
                self.session.rounds,
                collective=obligation.request.collective is not None,
            ),
            "samples": self.session.samples,
        }
        if rank_count == 1:
            dist_rank, dist_world = _distributed_rank_info(self.session)
            if dist_world > 1:
                payload["process_rank"] = dist_rank
        return digest(payload)

    def _submit_candidate_compiles(self, obligation):
        """Queue this shard's unmeasured candidates and a restored champion."""
        rank_index = self.session._tuning_ranks.index(self.session._tuning_rank)
        rank_count = len(self.session._tuning_ranks)
        checkpoint = self.session._race_progress_cache().load(
            self._checkpoint_key(obligation, rank_index, rank_count)
        )
        measured = (
            frozenset()
            if checkpoint is None
            else frozenset(checkpoint.measurements) - {checkpoint.champion}
        )
        plans = []
        for index in range(rank_index, len(obligation.candidates), rank_count):
            if index in measured:
                continue
            payload = self._payload(obligation, obligation.candidates[index][1])
            compiled = obligation.compiled.get(payload)
            if compiled is None:
                continue
            self._all_programs.update(obligation.programs[payload])
            plans.extend(
                item for item in compiled if not self._programs_available(item.programs)
            )
        if plans:
            self.session._compiler().submit_plans(plans, required=False)
        obligation.compiles_submitted = True

    def _ready_first(self, obligation, pending):
        """Order remaining candidates ready first; return the order and cold count."""
        contract = obligation.request.plan.contract
        ready, cold = [], []
        for item in pending:
            programs = obligation.programs.get(
                self._payload(obligation, item[1][1]), frozenset()
            )
            (ready if self._programs_available(programs) else cold).append(item)
        return ready + cold, len(cold)

    def _payload(self, obligation, config):
        """A candidate's payload from enumeration; other configs are encoded."""
        payload = obligation.payloads.get(id(config))
        if payload is None:
            payload = obligation.request.plan.contract.config_payload(config)
        return payload

    def _prefetch(self, obligation, items):
        """Queue object loads for the next batch of ready candidates."""
        keys = []
        for _, (_, config) in items[: self.session.race_batch]:
            for program in obligation.programs.get(
                self._payload(obligation, config), ()
            ):
                if program.dialect == "cute" and program not in _RESIDENT_PROGRAMS:
                    keys.append(program.key)
        if keys:
            prefetch_cute_objects(keys)

    def _programs_available(self, programs):
        """Availability with a job-lifetime memo; published programs stay published."""
        available = self._available_programs
        for program in programs:
            if program not in available:
                if not compiled_program_available(program):
                    return False
                available.add(program)
        return True

    def _active_own_programs(self, obligation, config, *, request=None):
        payload = self._payload(obligation, config)
        expected = obligation.programs[payload]
        plan = (obligation.request if request is None else request).plan
        active_jobs_fn = plan._active_compile_jobs
        if active_jobs_fn is None:
            return expected
        compiled = obligation.compiled.get(payload)
        if compiled is None:
            return expected
        by_job = {
            pickle.dumps(item.job, protocol=5): item.programs for item in compiled
        }
        active = set()
        for job in active_jobs_fn(config, self.session.device):
            programs = by_job.get(pickle.dumps(job, protocol=5))
            if programs is None:
                return expected
            active.update(programs)
        return frozenset(active)

    def _describe_programs(self, obligation, config):
        plan = obligation.request.plan
        payload = self._payload(obligation, config)
        if payload not in obligation.compiled:
            compiled = []
            if payload not in obligation.jobs:
                obligation.jobs[payload] = tuple(
                    plan._compile_jobs(config, self.session.device)
                )
            for job in obligation.jobs[payload]:
                if self._warmup_only:
                    return frozenset()
                key = pickle.dumps(job, protocol=5)
                description = self._described_jobs.get(key)
                if description is None:
                    with self.session._gpu_scope():
                        with self._timing.span("compile_plan"):
                            description = describe_compilation(job)
                    self._described_jobs[key] = description
                compiled.append(description)
                yield "metadata"
            obligation.compiled[payload] = tuple(compiled)
            obligation.programs[payload] = frozenset(
                p for item in compiled for p in item.programs
            )
        return obligation.programs[payload]

    def _compile(self, obligation, config, *, required):
        programs = yield from self._describe_programs(obligation, config)
        payload = self._payload(obligation, config)
        if payload not in obligation.compiled:
            return programs
        self._all_programs.update(programs)
        missing = [
            item
            for item in obligation.compiled[payload]
            if not self._programs_available(item.programs)
        ]
        if missing:
            if self._warmup_only:
                return programs
            if self.session.cache_only:
                raise LookupError(
                    f"missing required compiled artifact for {obligation.request.name}"
                )
            if self.session.compile_workers == 0:
                # No compiler workers: compile in this process, the way a
                # kernel compiles on first use without startup preparation.
                with self.session._gpu_scope(), observe_programs() as compiled:
                    try:
                        compile_in_process(missing)
                    finally:
                        self._all_programs.update(compiled)
            else:
                pool = self.session._compiler()
                pool.submit_plans(missing, required=required)
        return programs

    def _require_compile_pool(self):
        pool = self.session._pool
        if pool is None:
            raise LookupError("required compiler artifacts are unavailable")
        return pool

    def _check_pool_ready(self, pool, programs):
        if not pool.ready(tuple(programs)):
            return False
        if self._programs_available(programs):
            return True
        raise RuntimeError("compiler completed without publishing required artifacts")

    def _wait_for_programs(
        self,
        programs,
        current=None,
        *,
        stop_on_cancel=False,
        warmup_return=False,
        check_pending=False,
        recheck_ready=False,
    ):
        while not self._programs_available(programs):
            if warmup_return and self._warmup_only:
                return True
            if stop_on_cancel and self.session._stop.is_set():
                return False
            pool = self._require_compile_pool()
            if self._check_pool_ready(pool, programs) and recheck_ready:
                break
            yield from self._pump_pipeline(current)
            if stop_on_cancel and self.session._stop.is_set():
                return False
            if recheck_ready and self._programs_available(programs):
                break
            yield "compile"
        if stop_on_cancel and self.session._stop.is_set():
            return False
        if check_pending and self.session._pool is not None:
            # Surface a factory failure even if another job published shared code.
            self.session._pool.pending
        return True

    def _wait_programs(self, programs, current=None):
        yield from self._wait_for_programs(
            programs, current, warmup_return=True, check_pending=True
        )

    def _retained_programs(self):
        return frozenset(
            program
            for plan in self.session._plans
            if plan.prepared is not None
            for program in plan.prepared.programs
        )

    def _reclaim_device_pressure(
        self,
        *,
        release_eviction: bool = True,
        extra_keep: frozenset = frozenset(),
        clear_cache: bool = True,
    ) -> None:
        if not self.session.reclaim_programs_enabled:
            return
        from b12x._lib.program_cache import reclaim_device_memory

        if release_eviction:
            self._release_race_resources()
        # evict_unretained() and reclaim_device_memory() also union
        # retained_program_keys(), keeping live trials' programs and stack limits
        # intact even during mid-batch OOM recovery.
        keep = self._retained_programs() | extra_keep
        self.session._synchronize()
        if clear_cache:
            self._program_cache.clear()
        evict_unretained(keep)
        with self.session._gpu_scope():
            reclaim_device_memory(keep, stack_limit=self._stack_limit)
            if self._stack_limit is not None:
                from b12x._lib.program_cache import stack_limit_bytes

                self._reclaimed_stack_limit = stack_limit_bytes()

    def _maybe_reclaim_device_pressure(self) -> bool:
        ordinal = self.session.device.ordinal
        if (
            not self.session.reclaim_programs_enabled
            or ordinal is None
            or not (self._benchmarked or self._ran_playoff)
        ):
            return False
        stack_grown = False
        if self._reclaimed_stack_limit is not None:
            try:
                from b12x._lib.program_cache import stack_limit_bytes

                with self.session._gpu_scope():
                    stack_grown = stack_limit_bytes() > self._reclaimed_stack_limit
            except Exception:
                stack_grown = False
        if not stack_grown:
            try:
                import torch

                free_bytes, total_bytes = torch.cuda.mem_get_info(ordinal)
            except Exception:
                return False
            threshold = min(
                _LOW_VRAM_RECLAIM_MAX_BYTES,
                max(_LOW_VRAM_RECLAIM_MIN_BYTES, int(total_bytes) // 20),
            )
            if int(free_bytes) >= threshold:
                return False
        with self._timing.span("low_vram_reclamation"):
            self._reclaim_device_pressure(release_eviction=True)
        return True

    def _instantiate(
        self,
        request,
        selection,
        factory,
        expected,
        *,
        synchronize=True,
        compile_directly=False,
        reject_unlaunchable=False,
        prime=True,
    ):
        import torch

        from ._measurement import _is_cuda_oom, no_compilation

        def _wrap_error(error):
            message = (
                f"{request.name} failed to prepare with configuration "
                f"{selection.config!r} ({selection.source}): {error}"
            )
            try:
                return type(error)(message)
            except Exception:
                return RuntimeError(message)

        for attempt in range(2):
            guard = None
            state = call = None
            rejected = None
            reclaim_retry = False
            compilation = nullcontext() if compile_directly else no_compilation()
            with (
                _plan_scope(request.plan),
                self.session._gpu_scope(),
                compilation,
                retain_compiled_programs() as retained,
                observe_programs() as used,
            ):
                # Prepared resources outlive the caller's profiling scope and must
                # remain mutable during later serving warmup and graph replay.
                try:
                    with torch.inference_mode(False), torch.no_grad():
                        try:
                            with self._timing.span("materialize"):
                                state = request.plan._materialize(
                                    selection, self.session.device
                                )
                                load_materialized_programs(state)
                        except CandidateResourceIneligibleError as error:
                            if not reject_unlaunchable:
                                raise
                            rejected = error
                        if rejected is None:
                            with self._timing.span("bind"):
                                call = factory(state)
                                load_materialized_programs(state)
                            checked_programs = used if compile_directly else expected
                            require_resident = (
                                self.session.device.ordinal is not None
                                and self.session.device.identity is not None
                            )
                            unloaded = unloaded_retained_programs(
                                retained,
                                programs=checked_programs,
                                require_resident=require_resident,
                            )
                            if unloaded:
                                raise RuntimeError(
                                    f"preparation left unloaded programs for "
                                    f"{request.name}: {', '.join(unloaded)}"
                                )
                            guard = _CallGuard(call)
                            self._temporaries.append(guard.finish)
                    if rejected is None:
                        try:
                            if prime:
                                with self._timing.span("prime"):
                                    _prime(call)
                        except Exception as error:
                            if not reject_unlaunchable or not (
                                _cooperative_launch_rejected(error)
                                or isinstance(error, CandidateResourceIneligibleError)
                            ):
                                raise
                            rejected = error
                    if rejected is None and synchronize:
                        self.session._synchronize()
                except _CandidateLaunchRejected:
                    raise
                except Exception as error:
                    if (
                        attempt == 0
                        and self.session.reclaim_programs_enabled
                        and request.collective is None
                        and _is_cuda_oom(error)
                    ):
                        reclaim_retry = True
                    else:
                        raise _wrap_error(error) from error
                finally:
                    self._all_programs.update(used)
                if rejected is not None:
                    # Drain preceding launches before restoring scratch. Cleanup
                    # runs outside the retriable handler so its failures stay fatal
                    # while preserving prepare error context.
                    try:
                        self.session._synchronize()
                        if guard is not None:
                            guard.finish()
                            self._temporaries.remove(guard.finish)
                            guard = None
                    except Exception as cleanup_error:
                        raise _wrap_error(cleanup_error) from cleanup_error
                    reason = (
                        "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720)"
                        if _cooperative_launch_rejected(rejected)
                        else str(rejected)
                    )
                    raise _CandidateLaunchRejected(reason) from rejected
                if reclaim_retry:
                    # Clean up any partial guard inside _gpu_scope() before dropping
                    # retain_compiled_programs() and reclaiming device memory.
                    if guard is not None:
                        try:
                            self.session._synchronize()
                            guard.finish()
                            self._temporaries.remove(guard.finish)
                            guard = None
                        except Exception as cleanup_error:
                            raise _wrap_error(cleanup_error) from cleanup_error
                    state = call = None
            if reclaim_retry:
                # Release attempt 0's _RetainedPrograms handle before reclaiming so
                # its unshared modules, stack reservations, and (for direct compiles)
                # preparation memos are evicted. Under compile_directly=False,
                # no_compilation() still allows disk-artifact reload on retry while
                # self._retained_programs() and retained_program_keys() keep prepared
                # plans and live sibling trials pinned.
                retained = None
                used = None
                # _instantiate runs outside _measure (before batch measurement or on
                # finalization), so releasing _race_eviction cannot split a race batch.
                with self._timing.span("oom_reclamation"):
                    self._reclaim_device_pressure(
                        release_eviction=True,
                        extra_keep=frozenset(),
                        clear_cache=compile_directly,
                    )
                continue
            if compile_directly:
                expected.update(used)
            elif undeclared := sorted(
                used - expected,
                key=lambda program: (program.dialect, program.name, program.key),
            ):
                details = ", ".join(
                    f"{program.dialect}:{program.name} ({program.key})"
                    if program.name
                    else f"{program.dialect}:{program.key}"
                    for program in undeclared
                )
                raise RuntimeError(
                    f"preparation used undeclared programs for {request.name}: "
                    f"{details}"
                )
            return state, call, guard, retained
        raise AssertionError("unreachable")

    def _call(
        self,
        obligation,
        selection,
        factory,
        *,
        request=None,
        synchronize=True,
        reject_unlaunchable=False,
        prime=True,
    ):
        request = obligation.request if request is None else request
        plan = request.plan
        expected = self._active_own_programs(
            obligation, selection.config, request=request
        ) | frozenset(
            program
            for name in request.dependencies
            for program in self._dependency_programs[name]
        )
        with self._timing.span("materialize_prime" if prime else "materialize_bind"):
            return self._instantiate(
                request,
                selection,
                factory,
                expected,
                synchronize=synchronize,
                reject_unlaunchable=reject_unlaunchable,
                prime=prime,
            )

    def _trial(self, obligation, index, assignment, config):
        if self.session._stop.is_set():
            return None
        request = obligation.request
        programs = obligation.programs[self._payload(obligation, config)]
        if not self._programs_available(programs):
            yield from self._compile(obligation, config, required=True)
        if not (
            yield from self._wait_for_programs(
                programs, obligation, stop_on_cancel=True
            )
        ):
            return None
        selection = self._selection(obligation, config, "tuned", assignment)
        state, call, guard, retained = self._call(
            obligation,
            selection,
            request.benchmark_call,
            synchronize=False,
            reject_unlaunchable=True,
        )
        self._candidates_prepared += 1
        yield "gpu"
        self._temporaries.remove(guard.finish)
        return _Trial(index, assignment, config, call, guard, retained, state)

    def _observe(self, race):
        self._completed_rounds = race.completed_rounds
        self._total_rounds = race.planned_rounds
        self._latest_round_us = race.latest_round_us
        self._active_count = race.active_count

    def _release_race_resources(self):
        self._race_eviction = None

    def _measure(
        self,
        trials,
        *,
        champion=False,
        sample_exchange=None,
        launch_exchange=None,
        sample_observer=None,
        eliminate=True,
        adaptive_repeats=True,
        adaptive_collective_pair=False,
        repetitions=1,
        score_fns=None,
        rounds=None,
    ):
        from ._measurement import _l2_flush_fn, prepare_race_steps, measure_race_steps

        calls = [trial.call for trial in trials]
        race = None
        steps = measuring = None
        try:
            self._phase = "calibrating"
            if self._race_eviction is None and self.session.device.ordinal is not None:
                import torch

                with self.session._gpu_scope():
                    self._race_eviction = _l2_flush_fn(
                        torch.device("cuda", self.session.device.ordinal),
                        enabled=self.session.cache_policy == "cold",
                    )
            steps = prepare_race_steps(
                calls,
                device_ordinal=self.session.device.ordinal,
                samples=self.session.samples,
                primed=True,
                eviction=self._race_eviction,
                cache_policy=self.session.cache_policy,
                repetitions=repetitions,
            )
            while sample_exchange is not None or not self.session._stop.is_set():
                try:
                    next(steps)
                except StopIteration as finished:
                    race = finished.value
                    break
                yield "gpu"
            if race is None:
                return None
            self._phase = "autotuning"
            extra_measure_kwargs = {} if score_fns is None else {"score_fns": score_fns}
            planned_rounds = rounds_for_race(
                self.session.rounds,
                collective=adaptive_collective_pair or sample_exchange is not None,
            )
            if rounds is not None:
                planned_rounds = min(planned_rounds, rounds)
            measuring = measure_race_steps(
                race,
                device_ordinal=self.session.device.ordinal,
                rounds=planned_rounds,
                compilation_active=lambda: (
                    self.session._pool is not None
                    and self.session._pool.active_compilations
                ),
                eliminate=eliminate,
                adaptive_collective_pair=adaptive_collective_pair,
                champion=champion,
                adaptive_repeats=adaptive_repeats,
                sample_exchange=sample_exchange,
                launch_exchange=launch_exchange,
                sample_observer=sample_observer,
                **extra_measure_kwargs,
            )
            response = None
            while sample_exchange is not None or not self.session._stop.is_set():
                try:
                    signal = measuring.send(response)
                    self._observe(race)
                except StopIteration as finished:
                    self._observe(race)
                    return finished.value
                response = yield "gpu" if signal is None else signal
            return None
        finally:
            closers = []
            for generator in (steps, measuring):
                if generator is not None:
                    closers.append(generator.close)
            if race is not None:
                closers.append(race.close)
            with self._timing.span("race_cleanup"):
                _close_all(closers)

    def _race(self, obligation):
        request = obligation.request
        self._phase = "preparing candidates"
        rank_index = self.session._tuning_ranks.index(self.session._tuning_rank)
        rank_count = len(self.session._tuning_ranks)
        indexed_candidates = tuple(enumerate(obligation.candidates))
        local_candidates = indexed_candidates[rank_index::rank_count]
        self._candidate_count = len(local_candidates)
        self._candidate_sharded = rank_count > 1
        self._candidates_prepared = self._completed_rounds = self._active_count = 0
        self._total_rounds = 0
        self._latest_round_us = ()
        if request.benchmark_call is None:
            raise ValueError(
                f"multi-candidate preparation requires a representative benchmark: {request.name}"
            )
        cache = checkpoint = checkpoint_key = None
        if obligation.key is not None:
            cache = self.session._race_progress_cache()
            checkpoint_key = self._checkpoint_key(obligation, rank_index, rank_count)
            checkpoint = cache.load(checkpoint_key)
        measurements = {} if checkpoint is None else dict(checkpoint.measurements)
        if not set(measurements).issubset(index for index, _ in local_candidates):
            raise ValueError("race checkpoint contains candidates outside its shard")
        restored_indices = set(measurements)
        self._restored += len(measurements)
        self._candidates_prepared = len(measurements)
        if checkpoint is None or not measurements:
            restored_batches = 0
        elif checkpoint.batches_run is not None:
            restored_batches = max(0, checkpoint.batches_run)
        else:
            restored_batches = (
                len(measurements) + self.session.race_batch - 1
            ) // self.session.race_batch
        playoff_done = False if checkpoint is None else checkpoint.playoff_done
        remaining = [item for item in local_candidates if item[0] not in measurements]
        best_index = None if checkpoint is None else checkpoint.champion
        ledger = RaceLedger(
            job=self,
            obligation=obligation,
            kind="local",
            shard_index=rank_index,
            shard_count=rank_count,
            local_indices=[index for index, _ in local_candidates],
            restored=measurements,
        )
        compile_candidates = list(remaining)
        if remaining and best_index is not None:
            compile_candidates.append((best_index, obligation.candidates[best_index]))
        required_programs = ()
        compile_started = time.perf_counter()
        if rank_count == 1 and remaining:
            required_programs = yield from self._compile(
                obligation, obligation.configuration.default, required=True
            )
        for index, (assignment, config) in compile_candidates:
            if self.session._stop.is_set():
                return None
            ledger.note_precompiled(
                index,
                obligation.programs.get(self._payload(obligation, config), frozenset()),
            )
            yield from self._compile(obligation, config, required=False)
            if self.session._stop.is_set():
                return None
            compile_assignment = obligation.configuration.space.compile_assignment(
                assignment
            )
            actual = obligation.programs[self._payload(obligation, config)]
            previous = obligation.compile_assignments.setdefault(
                compile_assignment, actual
            )
            if previous != actual:
                raise ValueError(
                    f"runtime parameter changed actual compile keys for {request.name}"
                )
        yield from self._pump_pipeline(obligation)
        yield from self._wait_programs(required_programs, obligation)
        ledger.add_phase("compile", time.perf_counter() - compile_started)
        if not local_candidates:
            return TuningRequirement(
                obligation.key,
                self.session._tuning_ranks,
                None,
                None,
                None,
            )
        pending = remaining
        champion = None
        live = []
        rejected_count = 0
        completed = False
        promoted_required: set[int] = set()
        in_pending_promoted = 0
        batches_run = 0
        min_latencies_us: dict[int, float] = {
            index: float(latency) for index, latency in measurements.items()
        }
        batch_winners: list[int] = (
            []
            if checkpoint is None
            else [index for index in checkpoint.batch_winners if index in measurements]
        )
        if best_index is not None and best_index not in batch_winners:
            batch_winners.append(best_index)

        def _ensure_programs(config):
            cand_programs = obligation.programs[self._payload(obligation, config)]
            if self._programs_available(cand_programs):
                return True
            wait_started = time.perf_counter()
            try:
                yield from self._compile(obligation, config, required=True)
                ready = yield from self._wait_for_programs(
                    cand_programs,
                    obligation,
                    stop_on_cancel=True,
                    recheck_ready=True,
                )
            finally:
                ledger.add_phase("compile", time.perf_counter() - wait_started)
            return ready

        def _first_ready_pos(prefetched):
            if prefetched:
                for pos, (cand_index, (_, cand_config)) in enumerate(pending):
                    if cand_index not in prefetched:
                        continue
                    if self._programs_available(
                        obligation.programs[self._payload(obligation, cand_config)]
                    ):
                        return pos
            for pos, (_, (_, cand_config)) in enumerate(pending):
                if self._programs_available(
                    obligation.programs[self._payload(obligation, cand_config)]
                ):
                    return pos
            return None

        try:
            if pending and best_index is not None:
                assignment, config = obligation.candidates[best_index]
                if not (yield from _ensure_programs(config)):
                    return None
                if self.session._stop.is_set():
                    return None
                try:
                    champion = yield from self._trial(
                        obligation, best_index, assignment, config
                    )
                except _CandidateLaunchRejected:
                    # A resource-dependent launch rejection can invalidate the
                    # carried winner. Its eliminated competitors must race again.
                    cache.delete(checkpoint_key)
                    self._restored -= len(measurements)
                    return (yield from self._race(obligation))
                if champion is None:
                    return None
                live.append(champion)
                self._candidates_prepared -= 1
            while pending:
                if self.session._stop.is_set():
                    return None
                self._phase = "preparing candidates"
                self._batch_index += 1
                self._batch_candidates = 0
                self._completed_rounds = self._total_rounds = self._active_count = 0
                self._latest_round_us = ()
                pending, cold = self._ready_first(obligation, pending)
                ready_count = len(pending) - cold
                initial_ready = pending[: min(ready_count, self.session.race_batch)]
                self._prefetch(obligation, initial_ready)
                prefetched_indices = {cand_index for cand_index, _ in initial_ready}
                if cold and ready_count < self.session.race_batch:
                    deficit = self.session.race_batch - ready_count
                    compile_promote_started = time.perf_counter()
                    try:
                        promoted_now = 0
                        for cand_index, (_, config) in pending[ready_count:]:
                            if cand_index in promoted_required:
                                promoted_now += 1
                            else:
                                yield from self._compile(
                                    obligation, config, required=True
                                )
                                promoted_required.add(cand_index)
                                in_pending_promoted += 1
                                promoted_now += 1
                            if promoted_now >= deficit:
                                break
                    finally:
                        ledger.add_phase(
                            "compile", time.perf_counter() - compile_promote_started
                        )
                batch = []
                while pending and len(batch) < self.session.race_batch:
                    ready_pos = None
                    while ready_pos is None:
                        if self.session._stop.is_set():
                            return None
                        # Prefer candidates already prefetched for this batch so
                        # every prefetched load is consumed before race timing.
                        ready_pos = _first_ready_pos(prefetched_indices)
                        if ready_pos is not None:
                            break
                        # Ensure at least the remaining batch deficit is promoted
                        # (e.g. after launch rejections or when compile_workers == 0).
                        needed = self.session.race_batch - len(batch)
                        if in_pending_promoted < min(needed, len(pending)):
                            promote_started = time.perf_counter()
                            try:
                                for cand_index, (_, cand_config) in pending:
                                    if cand_index in promoted_required:
                                        continue
                                    yield from self._compile(
                                        obligation, cand_config, required=True
                                    )
                                    promoted_required.add(cand_index)
                                    in_pending_promoted += 1
                                    if in_pending_promoted >= min(needed, len(pending)):
                                        break
                            finally:
                                ledger.add_phase(
                                    "compile", time.perf_counter() - promote_started
                                )
                            continue
                        pool = self._require_compile_pool()
                        for pos, (cand_index, (_, cand_config)) in enumerate(pending):
                            if cand_index not in promoted_required:
                                continue
                            cand_programs = obligation.programs[
                                self._payload(obligation, cand_config)
                            ]
                            if self._check_pool_ready(pool, cand_programs):
                                ready_pos = pos
                                break
                        if ready_pos is not None:
                            break
                        wait_started = time.perf_counter()
                        try:
                            yield from self._pump_pipeline(obligation)
                            if self.session._stop.is_set():
                                return None
                            ready_pos = _first_ready_pos(prefetched_indices)
                            if ready_pos is not None:
                                break
                            yield "compile"
                        finally:
                            ledger.add_phase(
                                "compile", time.perf_counter() - wait_started
                            )
                    # Prefetch newly ready peers up to the remaining capacity
                    # of this batch so every prefetched candidate is consumed
                    # before race timing begins.
                    slots_after_current = self.session.race_batch - len(batch) - 1
                    if slots_after_current > 0:
                        selected_index = pending[ready_pos][0]
                        already_prefetched = len(prefetched_indices) - (
                            1 if selected_index in prefetched_indices else 0
                        )
                        need_prefetch = slots_after_current - already_prefetched
                        if need_prefetch > 0:
                            ready_peers = []
                            for idx, item in enumerate(pending):
                                if idx == ready_pos or item[0] in prefetched_indices:
                                    continue
                                if self._programs_available(
                                    obligation.programs[
                                        self._payload(obligation, item[1][1])
                                    ]
                                ):
                                    ready_peers.append(item)
                                    if len(ready_peers) >= need_prefetch:
                                        break
                            if ready_peers:
                                self._prefetch(obligation, ready_peers)
                                prefetched_indices.update(
                                    cand_index for cand_index, _ in ready_peers
                                )
                    index, (assignment, config) = pending.pop(ready_pos)
                    prefetched_indices.discard(index)
                    if index in promoted_required:
                        in_pending_promoted -= 1
                    trial_started = time.perf_counter()
                    try:
                        trial = yield from self._trial(
                            obligation, index, assignment, config
                        )
                    except _CandidateLaunchRejected as error:
                        rejected_count += 1
                        self._rejected += 1
                        ledger.reject(index, config, str(error))
                        logger.warning(
                            "Skipping %s candidate %d on rank %d: %r: %s",
                            request.name,
                            index,
                            self.session._tuning_rank,
                            config,
                            error,
                        )
                        self._timing.record(
                            "candidate_rejected",
                            request=request.name,
                            candidate_index=index,
                            reason=str(error),
                        )
                        continue
                    if trial is None:
                        return None
                    ledger.prepared(
                        trial,
                        seconds=time.perf_counter() - trial_started,
                        batch=self._batch_index,
                    )
                    live.append(trial)
                    batch.append(trial)
                if not batch:
                    continue
                trials = ([] if champion is None else [champion]) + batch
                self._batch_candidates = len(trials)
                self._timing.record(
                    "batch_begin",
                    request=request.name,
                    batch=self._batch_index,
                    candidate_indices=[trial.index for trial in trials],
                    carried_champion=None if champion is None else champion.index,
                    local_candidates=len(local_candidates),
                    remaining=len(pending),
                )
                measure_started = time.perf_counter()
                measurement = yield from self._measure(
                    trials,
                    champion=champion is not None,
                    sample_observer=ledger.observer(trials),
                    score_fns=self._score_fns(obligation, trials),
                )
                if measurement is None:
                    return None
                # Global enumeration order breaks exact scored timing ties without
                # adding a second policy to the distributed selection.
                scored_latencies = tuple(
                    self._score_candidate(obligation, trial.config, latency)
                    for trial, latency in zip(
                        trials, measurement.latencies_us, strict=True
                    )
                )
                best = min(
                    range(len(trials)),
                    key=lambda position: (
                        scored_latencies[position],
                        trials[position].index,
                    ),
                )
                best_index = trials[best].index
                measurements.update(
                    (trial.index, float(latency))
                    for trial, latency in zip(
                        trials, measurement.latencies_us, strict=True
                    )
                )
                batches_run += 1
                playoff_done = False
                for trial, latency in zip(
                    trials, measurement.latencies_us, strict=True
                ):
                    latency_f = float(latency)
                    previous = min_latencies_us.get(trial.index)
                    if previous is None or latency_f < previous:
                        min_latencies_us[trial.index] = latency_f
                batch_winners.append(best_index)
                ledger.batch(
                    self._batch_index,
                    trials,
                    measurement,
                    champion=champion,
                    winner=best_index,
                    seconds=time.perf_counter() - measure_started,
                )
                if cache is not None:
                    with self._timing.span("race_checkpoint"):
                        cache.save(
                            checkpoint_key,
                            RaceCheckpoint(
                                measurements,
                                best_index,
                                batches_run=restored_batches + batches_run,
                                playoff_done=False,
                                batch_winners=tuple(dict.fromkeys(batch_winners)),
                            ),
                        )
                self._benchmarked += len(batch)
                self._overlaps += measurement.overlapped_samples
                with self._timing.span("trial_release"):
                    for position, trial in enumerate(trials):
                        if position != best:
                            trial.close()
                            live.remove(trial)
                champion = trials[best]
                champion.latency_us = float(measurement.latencies_us[best])
                with self._timing.span("trial_reclamation"):
                    self._program_cache.clear()
                    if self.session.reclaim_programs_enabled:
                        evict_unretained(())
                self._timing.record(
                    "batch_end",
                    request=request.name,
                    batch=self._batch_index,
                    candidate_indices=[trial.index for trial in trials],
                    latencies_us=list(measurement.latencies_us),
                    winner=champion.index,
                )
                yield from self._pump_pipeline(obligation)
            total_batches = batches_run + restored_batches
            if (
                not playoff_done
                and total_batches >= _PLAYOFF_MIN_BATCHES
                and best_index is not None
                and not self.session._stop.is_set()
            ):
                default_payload = request.plan.contract.config_payload(
                    obligation.configuration.default
                )
                default_index = None
                for index, (_, cand_config) in local_candidates:
                    if self._payload(obligation, cand_config) == default_payload:
                        default_index = index
                        break
                playoff_limit = min(
                    _PLAYOFF_MAX_CANDIDATES, self.session.race_batch + 1
                )
                playoff_indices = [best_index]
                if (
                    default_index is not None
                    and default_index in measurements
                    and default_index not in playoff_indices
                    and len(playoff_indices) < playoff_limit
                ):
                    playoff_indices.append(default_index)
                if len(playoff_indices) < playoff_limit:
                    winner_set = set(batch_winners)
                    ranked = sorted(
                        (
                            index
                            for index in min_latencies_us
                            if index not in playoff_indices
                        ),
                        key=lambda index: (
                            0 if index in winner_set else 1,
                            min_latencies_us[index],
                            index,
                        ),
                    )
                    playoff_indices.extend(
                        ranked[: playoff_limit - len(playoff_indices)]
                    )
                if len(playoff_indices) >= 2:
                    self._phase = "preparing candidates"
                    self._batch_index += 1
                    self._batch_candidates = 0
                    self._completed_rounds = self._total_rounds = self._active_count = 0
                    self._latest_round_us = ()
                    if champion is None:
                        assignment, config = obligation.candidates[best_index]
                        if not (yield from _ensure_programs(config)):
                            return None
                        if self.session._stop.is_set():
                            return None
                        trial_started = time.perf_counter()
                        try:
                            champion = yield from self._trial(
                                obligation, best_index, assignment, config
                            )
                        except _CandidateLaunchRejected:
                            # A resource-dependent launch rejection can
                            # invalidate the carried winner. Its eliminated
                            # competitors must race again.
                            if cache is not None:
                                cache.delete(checkpoint_key)
                            self._restored -= len(measurements)
                            self._batch_index -= 1
                            return (yield from self._race(obligation))
                        if champion is None:
                            return None
                        self._ran_playoff = True
                        ledger.prepared(
                            champion,
                            seconds=time.perf_counter() - trial_started,
                            batch=self._batch_index,
                            playoff=True,
                        )
                        live.append(champion)
                        self._candidates_prepared -= 1
                    playoff_trials = [champion]
                    playoff_rejected = 0
                    for index in playoff_indices[1:]:
                        if self.session._stop.is_set():
                            return None
                        assignment, config = obligation.candidates[index]
                        if not (yield from _ensure_programs(config)):
                            return None
                        if self.session._stop.is_set():
                            return None
                        trial_started = time.perf_counter()
                        try:
                            trial = yield from self._trial(
                                obligation, index, assignment, config
                            )
                        except _CandidateLaunchRejected as error:
                            playoff_rejected += 1
                            rejected_count += 1
                            self._rejected += 1
                            measurements.pop(index, None)
                            if index in restored_indices:
                                restored_indices.discard(index)
                                self._restored -= 1
                            else:
                                self._benchmarked -= 1
                            self._candidates_prepared = max(
                                0, self._candidates_prepared - 1
                            )
                            ledger.reject(index, config, str(error))
                            logger.warning(
                                "Skipping %s playoff candidate %d on rank %d: %r: %s",
                                request.name,
                                index,
                                self.session._tuning_rank,
                                config,
                                error,
                            )
                            self._timing.record(
                                "candidate_rejected",
                                request=request.name,
                                candidate_index=index,
                                reason=str(error),
                                playoff=True,
                            )
                            continue
                        if trial is None:
                            return None
                        self._ran_playoff = True
                        ledger.prepared(
                            trial,
                            seconds=time.perf_counter() - trial_started,
                            batch=self._batch_index,
                            playoff=True,
                        )
                        live.append(trial)
                        self._candidates_prepared -= 1
                        playoff_trials.append(trial)
                    if len(playoff_trials) >= 2:
                        if self.session._stop.is_set():
                            return None
                        self._batch_candidates = len(playoff_trials)
                        self._completed_rounds = self._total_rounds = (
                            self._active_count
                        ) = 0
                        self._latest_round_us = ()
                        self._timing.record(
                            "batch_begin",
                            request=request.name,
                            batch=self._batch_index,
                            candidate_indices=[trial.index for trial in playoff_trials],
                            carried_champion=champion.index,
                            local_candidates=len(local_candidates),
                            remaining=0,
                            playoff=True,
                        )
                        measure_started = time.perf_counter()
                        measurement = yield from self._measure(
                            playoff_trials,
                            eliminate=False,
                            rounds=SURVIVOR_ROUNDS,
                            sample_observer=ledger.observer(
                                playoff_trials, playoff=True
                            ),
                            score_fns=self._score_fns(obligation, playoff_trials),
                        )
                        if measurement is None:
                            return None
                        scored_latencies = tuple(
                            self._score_candidate(obligation, trial.config, latency)
                            for trial, latency in zip(
                                playoff_trials, measurement.latencies_us, strict=True
                            )
                        )
                        best = min(
                            range(len(playoff_trials)),
                            key=lambda position: (
                                scored_latencies[position],
                                playoff_trials[position].index,
                            ),
                        )
                        best_index = playoff_trials[best].index
                        measurements.update(
                            (trial.index, float(latency))
                            for trial, latency in zip(
                                playoff_trials, measurement.latencies_us, strict=True
                            )
                        )
                        ledger.batch(
                            self._batch_index,
                            playoff_trials,
                            measurement,
                            champion=champion,
                            winner=best_index,
                            seconds=time.perf_counter() - measure_started,
                            playoff=True,
                        )
                        if cache is not None:
                            with self._timing.span("race_checkpoint"):
                                cache.save(
                                    checkpoint_key,
                                    RaceCheckpoint(
                                        measurements,
                                        best_index,
                                        batches_run=total_batches,
                                        playoff_done=(playoff_rejected == 0),
                                        batch_winners=tuple(
                                            dict.fromkeys(batch_winners)
                                        ),
                                    ),
                                )
                        self._overlaps += measurement.overlapped_samples
                        with self._timing.span("trial_release"):
                            for position, trial in enumerate(playoff_trials):
                                if position != best:
                                    trial.close()
                                    live.remove(trial)
                        champion = playoff_trials[best]
                        champion.latency_us = float(measurement.latencies_us[best])
                        with self._timing.span("trial_reclamation"):
                            self._program_cache.clear()
                            if self.session.reclaim_programs_enabled:
                                evict_unretained(())
                        self._timing.record(
                            "batch_end",
                            request=request.name,
                            batch=self._batch_index,
                            candidate_indices=[trial.index for trial in playoff_trials],
                            latencies_us=list(measurement.latencies_us),
                            winner=champion.index,
                            playoff=True,
                        )
            obligation.coverage["measured_count"] = len(measurements)
            if cache is not None and best_index is not None:
                ledger.commit(
                    lambda: cache,
                    measurements=measurements,
                    champion_index=best_index,
                    rejected_count=rejected_count,
                )
            if best_index is None:
                if rank_count > 1:
                    completed = True
                    return TuningRequirement(
                        obligation.key,
                        self.session._tuning_ranks,
                        None,
                        None,
                        None,
                        rejected_count=rejected_count,
                    )
                raise RuntimeError(
                    f"no launchable candidates for {request.name}: "
                    f"all {rejected_count} candidates rejected by resource or "
                    "cooperative launch limits"
                )
            assignment, config = obligation.candidates[best_index]
            candidate_index = best_index
            latency_us = self._score_candidate(
                obligation, config, measurements[best_index]
            )
            if rank_count > 1:
                completed = True
                return TuningRequirement(
                    obligation.key,
                    self.session._tuning_ranks,
                    assignment,
                    latency_us,
                    candidate_index,
                    rejected_count=rejected_count,
                    cute_programs=tuple(
                        program.key
                        for program in obligation.programs[
                            request.plan.contract.config_payload(config)
                        ]
                        if program.dialect == "cute"
                    ),
                )
            selection = self._selection(obligation, config, "tuned", assignment)
            obligation.cache_pending = rejected_count == 0
            dist_rank, dist_world = _distributed_rank_info(self.session)
            obligation.cache_overwrite = dist_world <= 1 or dist_rank == 0
            completed = True
            return selection
        finally:
            closers = [self.session._synchronize, discard_prefetched_cute_objects]
            closers.extend(trial.close for trial in live)
            _close_all(closers)
            if completed:
                self._maybe_reclaim_device_pressure()

    def _publish(
        self,
        request,
        selection,
        state,
        call,
        retained,
        programs,
        variants=None,
        *,
        cache_candidate_program_identity=None,
        cache_coverage=None,
        cache_programs=frozenset(),
        cache_dependency_configs=(),
    ):
        plan = request.plan
        prepared = _Prepared(
            state=state,
            selection=selection,
            programs=programs,
            retained=retained,
            owners=() if call is None else tuple(call.owners),
            closers=() if call is None or call.close is None else (call.close,),
            device=self.session.device,
            variants=variants,
            cache_candidate_program_identity=cache_candidate_program_identity,
            cache_coverage=cache_coverage,
            cache_programs=frozenset(cache_programs),
            cache_dependency_configs=tuple(cache_dependency_configs),
        )
        prepared.users.append(plan)
        previous = plan._prepared
        plan._install(prepared)
        self.session._plans[plan] = None
        if plan.shared:
            self.session._shared[_declaration_key(plan)] = plan
        self._new_plans.append(plan)
        self._plans_by_name[request.name] = plan
        if previous is not None and not previous.closed:
            self.session._release_payload(plan, previous)
        return prepared

    def _retain_benchmark(self, request, selection, expected):
        compile_directly = self._warmup_only and self.session.state != "FROZEN"
        if compile_directly:
            self._direct_compilation()
            expected = set(expected)
        state, call, guard, retained = self._instantiate(
            request,
            selection,
            request.benchmark_call,
            expected,
            compile_directly=compile_directly,
        )
        self._all_programs.update(expected)
        self._temporaries.remove(guard.finish)
        holder = (state, retained)
        self._benchmark_closers.append(lambda holder=holder: guard.finish())
        self._benchmark_calls[request.name] = call
        yield "gpu"

    def _install_obligation(self, obligation, selections):
        request, plan = obligation.request, obligation.request.plan
        selection = obligation.selection
        validated_scratch = set()
        default_selection = None

        def validate_scratch(selected):
            if self.session._scratch_limit is not None:
                payload = plan.contract.config_payload(selected.config)
                if payload not in validated_scratch:
                    self.session._candidate_memory(
                        obligation.memory_requests, selected.config
                    )
                    validated_scratch.add(payload)

        def warmup_selection(prepared):
            nonlocal default_selection
            if plan in self._selected_configs:
                return obligation.selection
            if prepared is not None:
                return prepared.selection
            if default_selection is None:
                configuration = obligation.configuration
                source = "override" if configuration.pinned is not None else "default"
                default_selection = self._selection(
                    obligation, configuration.default, source
                )
                if self.session._scratch_limit is not None:
                    validated_scratch.add(
                        plan.contract.config_payload(default_selection.config)
                    )
            return default_selection

        validate_scratch(selection)
        self._active_request = request
        deps_programs_changed = False
        if (
            obligation.cache_pending
            and not self._warmup_only
            and not self.session.cache_only
            and obligation.key is None
            and obligation.candidate_program_identity is not None
            and request.dependencies
            and plan.prepared is not None
            and self._dependency_configs(request, selections)
            != plan.prepared.cache_dependency_configs
        ):
            # Upstream dependency configs changed since this plan's discovery
            # identity was recorded; re-run metadata-only candidate discovery
            # against the installed post-consensus dependency state so the
            # cache key and compiled program closure match fresh reloads.
            obligation.candidate_program_identity = None
            obligation.discovery = None
            obligation.compiled.clear()
            obligation.jobs.clear()
            obligation.programs.clear()
            populated = yield from self._populate_candidates_for_discovery(obligation)
            if populated and not self._warmup_only:
                yield from self._describe_candidates(obligation)
            if (
                obligation.ready
                and not self._warmup_only
                and obligation.candidate_program_identity is not None
            ):
                selected_payload = self._payload(obligation, selection.config)
                if selected_payload in obligation.programs:
                    refreshed_own_programs = obligation.programs[selected_payload]
                else:
                    refreshed_own_programs = yield from self._describe_programs(
                        obligation, selection.config
                    )
                if refreshed_own_programs != plan.prepared.cache_programs:
                    deps_programs_changed = True
                    obligation.ready = False
        if obligation.ready:
            programs = plan.prepared.programs
            own_programs = plan.prepared.cache_programs
        else:
            programs = frozenset()
            if not self._warmup_only:
                programs = yield from self._compile(
                    obligation, selection.config, required=True
                )
                yield from self._wait_programs(programs, obligation)
            if self._warmup_only:
                selection = warmup_selection(None)
                obligation.selection = selection
                obligation.cache_pending = False
                obligation.coverage = {}
                programs = frozenset()
                self._direct_compilation()
            own_programs = programs
        if (
            obligation.cache_pending
            and not self._warmup_only
            and not self.session.cache_only
            and obligation.key is None
            and obligation.candidate_program_identity is not None
        ):
            obligation.key = self._choice_key(obligation, selections)
        if (
            obligation.cache_pending
            and not self._warmup_only
            and not self.session.cache_only
            and obligation.key is not None
            and selection.assignment is not None
        ):
            with self._timing.span("cache_save"):
                cache = self.session._selection_cache()
                cache.deferred = True
                cache.save(
                    obligation.key,
                    assignment=selection.assignment,
                    config=plan.contract.config_payload(selection.config),
                    coverage=obligation.coverage,
                    programs=own_programs,
                    overwrite=obligation.cache_overwrite,
                )
        published_cache_candidate_identity = (
            obligation.candidate_program_identity
            if not self._warmup_only
            and not self.session.cache_only
            and request.collective is None
            and obligation.key is not None
            and (obligation.cache_pending or selection.source == "cached")
            else None
        )
        published_cache_coverage = (
            FrozenMapping(obligation.coverage)
            if published_cache_candidate_identity is not None
            else None
        )
        for item in obligation.requests:
            self._active_request = item
            item_plan = item.plan
            prepared = item_plan.prepared
            dependencies = frozenset(
                program
                for name in item.dependencies
                for program in self._dependency_programs[name]
            )
            if self._warmup_only:
                selection = warmup_selection(prepared)
            validate_scratch(selection)
            if (
                prepared is None
                or prepared.selection != selection
                or deps_programs_changed
            ):
                alias = _Obligation(item, obligation.configuration, selection=selection)
                if not self._alias_shared(alias):
                    if item.collective is not None:
                        yield item.collective
                    if self._warmup_only:
                        selection = warmup_selection(prepared)
                        validate_scratch(selection)
                    if (
                        prepared is None
                        or prepared.selection != selection
                        or deps_programs_changed
                    ):
                        self._phase = (
                            ("warming heuristics" if self._warmup_only else "priming")
                            if self.session.prime
                            else "materializing"
                        )
                        if self._warmup_only:
                            self._direct_compilation()
                            with _plan_scope(item_plan):
                                item_plan._memory_requirements(
                                    selection.config, self.session.device
                                )
                            expected = set(dependencies)
                            try:
                                with self._timing.span(
                                    "materialize_prime"
                                    if self.session.prime
                                    else "materialize_bind"
                                ):
                                    state, call, guard, retained = self._instantiate(
                                        item,
                                        selection,
                                        item.prepare_call,
                                        expected,
                                        compile_directly=True,
                                        prime=self.session.prime,
                                    )
                            finally:
                                self._all_programs.update(expected)
                            expected = frozenset(expected)
                        else:
                            expected = (
                                self._active_own_programs(
                                    obligation, selection.config, request=item
                                )
                                | dependencies
                            )
                            state, call, guard, retained = self._call(
                                obligation,
                                selection,
                                item.prepare_call,
                                request=item,
                                prime=self.session.prime,
                            )
                        self._publish(
                            item,
                            selection,
                            state,
                            call,
                            retained,
                            expected,
                            cache_candidate_program_identity=(
                                published_cache_candidate_identity
                            ),
                            cache_coverage=published_cache_coverage,
                            cache_programs=own_programs,
                            cache_dependency_configs=(
                                self._dependency_configs(item, selections)
                                if published_cache_candidate_identity is not None
                                else ()
                            ),
                        )
                        self._temporaries.remove(guard.finish)
                        guard.restore()
                        del call, guard
                        yield "gpu"
            elif published_cache_candidate_identity is not None:
                prepared.cache_candidate_program_identity = (
                    published_cache_candidate_identity
                )
                prepared.cache_coverage = published_cache_coverage
                prepared.cache_programs = frozenset(own_programs)
                prepared.cache_dependency_configs = self._dependency_configs(
                    item, selections
                )
            if obligation.collective_record is not None:
                item_plan.prepared.collective_tuning = obligation.collective_record
            selection = item_plan.selection
            expected = item_plan.prepared.programs | dependencies
            selections[item.name] = (selection, item_plan.contract)
            self._dependency_programs[item.name] = expected
            self._plans_by_name[item.name] = item_plan
            self._coverage[item.name] = obligation.coverage
            if item.retain_benchmark_call:
                if item.collective is not None:
                    yield item.collective
                yield from self._retain_benchmark(item, selection, expected)
        self._timing.record(
            "request_end",
            request=request.name,
            source=selection.source,
            coverage=obligation.coverage,
        )
        source = plan.selection.source
        self._selection_counts[source] = self._selection_counts.get(source, 0) + 1
        self._completed_requests += 1

    def _consolidate(self, pending, selections):
        if not pending:
            return
        contributions = tuple(item[1] for item in pending)
        self._phase = "consolidating"
        received = yield _TuningBatch(contributions)
        by_key = {}
        for contribution in received:
            by_key.setdefault(contribution.key, []).append(contribution)
        for obligation, contribution in pending:
            configuration = obligation.configuration
            if self.session._stop.is_set():
                obligation.selection = self._selection(
                    obligation, configuration.default, "default"
                )
            else:
                (winner,) = by_key[contribution.key]
                configuration.space.validate(winner.assignment)
                config = obligation.request.plan.contract._lower(
                    configuration.query,
                    configuration.device,
                    winner.assignment,
                )
                obligation.selection = self._selection(
                    obligation, config, "tuned", winner.assignment
                )
                obligation.coverage["measured_count"] = (
                    len(obligation.candidates) - winner.rejected_count
                )
                obligation.cache_pending = winner.rejected_count == 0
                obligation.cache_overwrite = True
            self._timing.record("request_resume", request=obligation.request.name)
            yield from self._install_obligation(obligation, selections)
        pending.clear()

    def _run(self):
        if not self.requests:
            return PreparationResult(plans={})
        if (
            self.session.state != "FROZEN"
            and not self._warmup_only
            and len(self.session._tuning_ranks) > 1
            and not self.session._tuning_cache_synchronized
        ):
            cache = self.session._selection_cache()
            digest_snapshots = yield TuningCacheRequirement(
                self.session._tuning_ranks,
                cache.identity,
                {},
                digest=cache.snapshot_digest(),
            )
            if digest_snapshots:
                if cache.reconcile_if_matching_digests(digest_snapshots):
                    self.session._tuning_cache_synchronized = True
                else:
                    snapshots = yield TuningCacheRequirement(
                        self.session._tuning_ranks,
                        cache.identity,
                        cache.records,
                    )
                    if snapshots:
                        cache.reconcile(snapshots)
                        self.session._tuning_cache_synchronized = True
        if self.session.state == "FROZEN":
            requests, composites = self._expand()
            groups = _coalesce_requests(requests)
            self._total_requests = len(groups)
            for request in requests:
                plan = request.plan
                if self.session._scratch_limit is not None:
                    self._validate_retained_scratch(
                        _Obligation(request, None), plan.prepared
                    )
                self._plans_by_name[request.name] = plan
                if request.retain_benchmark_call:
                    if request.collective is not None:
                        yield request.collective
                    yield from self._retain_benchmark(
                        request, plan.selection, plan.prepared.programs
                    )
            for name, (request, children) in composites.items():
                self._plans_by_name[name] = request.plan
            for group in groups:
                source = group[0].plan.selection.source
                self._selection_counts[source] = (
                    self._selection_counts.get(source, 0) + 1
                )
            self._completed_requests = self._total_requests
            result = PreparationResult(
                plans=self._plans_by_name,
                benchmark_calls=self._benchmark_calls,
                benchmark_closers=self._benchmark_closers,
            )
            self._benchmark_closers = []
            closers, self._temporaries = self._temporaries, []
            _close_all(reversed(closers))
            return result
        requests, composites = self._expand()
        groups = _coalesce_requests(requests)
        self._total_requests = len(groups)
        obligations = yield from self._configure(groups)
        dependencies = {name for request in requests for name in request.dependencies}
        terminal_collectives = [
            obligation
            for obligation in obligations
            if obligation.request.collective is not None
            and not any(item.name in dependencies for item in obligation.requests)
        ]
        terminal_ids = {id(item) for item in terminal_collectives}
        from ._collective import calibration_order

        terminal_collectives = calibration_order(terminal_collectives)
        obligations = [
            item for item in obligations if id(item) not in terminal_ids
        ] + terminal_collectives
        selections = self._selections = {}
        self._pipeline = tuple(
            item for item in obligations if not item.ready and item.selection is None
        )
        yield from self._pump_pipeline(None)
        pending = []
        pending_names = set()
        for obligation in obligations:
            request = obligation.request
            plan = request.plan
            if pending_names.intersection(request.dependencies) or (
                pending and request.collective is not None
            ):
                yield from self._consolidate(pending, selections)
                pending_names.clear()
            self._active_request = request
            self._phase = "selecting"
            self._batch_index = self._batch_candidates = 0
            self._candidate_sharded = False
            self._timing.record(
                "request_begin",
                request=request.name,
                component=plan.component_id,
                candidates=len(obligation.candidates),
                ready=obligation.ready,
                query=obligation.configuration.encoded_query.to_dict(),
                bindings=len(obligation.requests),
            )
            self._global_candidate_count = self._candidate_count = len(
                obligation.candidates
            )
            self._candidates_prepared = self._completed_rounds = self._active_count = 0
            self._total_rounds = 0
            self._latest_round_us = ()
            if obligation.ready:
                from ._collective import validate_retained_calibration

                validate_retained_calibration(obligation)
                selection = obligation.selection
                programs = plan.prepared.programs
                obligation.programs[plan.contract.config_payload(selection.config)] = (
                    programs
                )
            else:
                if self._warmup_only:
                    configuration = obligation.configuration
                    source = (
                        "override" if configuration.pinned is not None else "default"
                    )
                    obligation.selection = self._selection(
                        obligation, configuration.default, source
                    )
                completed_before_selection = self._benchmarked + self._restored
                if obligation.selection is None:
                    yield from self._describe_candidates(obligation)
                    self._phase = "selecting"
                    if request.collective is not None:
                        from ._collective import select

                        obligation.selection = yield from select(
                            self, obligation, selections
                        )
                    else:
                        self._lookup(obligation, selections)
                if obligation.selection is not None and obligation.planned_candidates:
                    completed_during_selection = (
                        self._benchmarked + self._restored - completed_before_selection
                    )
                    self._total_candidates -= (
                        obligation.planned_candidates - completed_during_selection
                    )
                    obligation.planned_candidates = 0
                if obligation.selection is None:
                    if self.session.cache_only:
                        raise LookupError(f"no completed selection for {request.name}")
                    if not self.session._stop.is_set() and self.autotune:
                        result = yield from self._race(obligation)
                        if isinstance(result, TuningRequirement):
                            pending.append((obligation, result))
                            pending_names.update(
                                item.name for item in obligation.requests
                            )
                            self._timing.record("local_race_end", request=request.name)
                            continue
                        obligation.selection = result
                    if obligation.selection is None:
                        obligation.selection = self._selection(
                            obligation, obligation.configuration.default, "default"
                        )
            yield from self._install_obligation(obligation, selections)
        yield from self._consolidate(pending, selections)
        if self.session._cache is not None:
            with self._timing.span("cache_save"):
                self.session._cache.flush()
        for name, (request, children) in composites.items():
            plan = request.plan
            child_plans = {count: child.plan for count, child in children.items()}
            if (
                plan.prepared is not None
                and all(child.prepared is not None for child in child_plans.values())
                and plan.prepared.variants is not None
                and all(
                    plan.prepared.variants[count] is child
                    for count, child in child_plans.items()
                )
                and not any(child in self._new_plans for child in child_plans.values())
            ):
                self._plans_by_name[name] = plan
                continue
            states = {
                count: child.prepared.state for count, child in child_plans.items()
            }
            programs = frozenset(
                program
                for child in child_plans.values()
                for program in child.prepared.programs
            )
            state = plan._assemble(states, self.session.device)
            self._publish(
                request, None, state, None, None, programs, variants=plan.variants
            )
            yield "metadata"
        self._release_race_resources()
        self._phase = "finishing"
        summary = yield from self.session._drain()
        if summary is not None:
            self._compilations = summary.cute_compilations + summary.triton_compilations
        from b12x._lib.program_cache import evict_unretained

        keep = self._retained_programs()
        self.session._synchronize()
        self._program_cache.clear()
        if self.session.reclaim_programs_enabled:
            evict_unretained(keep)
        result = PreparationResult(
            plans=self._plans_by_name,
            coverage=self._coverage,
            benchmark_calls=self._benchmark_calls,
            benchmark_closers=self._benchmark_closers,
            cache_hits=self._cache_hits,
            benchmarked_candidates=self._benchmarked,
            restored_candidates=self._restored,
            rejected_candidates=self._rejected,
            elapsed_seconds=time.monotonic() - self._started,
            compilation=summary,
            overlapped_benchmark_samples=self._overlaps,
            program_counts={
                dialect: sum(
                    program.dialect == dialect for program in self._all_programs
                )
                for dialect in ("cute", "triton")
            },
        )
        self._benchmark_closers = []
        closers, self._temporaries = self._temporaries, []
        _close_all(reversed(closers))
        del closers
        if (
            self._benchmarked or self._ran_playoff
        ) and self.session.reclaim_programs_enabled:
            # Losing candidates were launched: their executables are now
            # unreferenced and their local memory growth is undone.
            from b12x._lib.program_cache import reclaim_device_memory

            self.session._synchronize()
            with self.session._gpu_scope():
                reclaim_device_memory(keep, stack_limit=self._stack_limit)
        return result

    def _expand(self):
        return _expand_requests(self.requests)


_LAZY_SESSIONS: dict[object, PreparationSession] = {}


def prepare_default(request):
    """Prepare one request with its default configuration, outside any driver.

    Allowed while no session is frozen and no stream is capturing. The
    request's own prepare call primes the state, so families whose state
    depends on the caller's storage (a KV cache, a pool) materialize it for
    that storage. Returns the plan's prepared payload.
    """
    from b12x._lib.runtime_control import kernel_resolution_frozen

    plan = request.plan
    name = plan.component_id
    if kernel_resolution_frozen():
        raise RuntimeError(
            f"{name} plan is not prepared and kernel resolution is frozen"
        )
    try:
        import torch

        capturing = (
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
    except Exception:
        capturing = False
    if capturing:
        raise RuntimeError(
            f"{name} plan {request.name!r} is not prepared; a shape used under CUDA "
            "graph capture must be declared and prepared before the capture"
        )
    first = plan if isinstance(plan, Plan) else next(iter(plan.variants.values()))
    device = (
        first._device
        if first._device is not None
        else getattr(first.query, "device", None)
    )
    detected = detect_device(device)
    lazy_key: object = (
        (detected.ordinal, detected.identity.sm_count)
        if (
            detected.ordinal is not None
            and detected.identity is not None
            and detected.physical_sm_count is not None
            and detected.identity.sm_count < detected.physical_sm_count
        )
        else detected.ordinal
    )
    session = _LAZY_SESSIONS.get(lazy_key)
    if (
        session is None
        or session.state == "CLOSED"
        or session._job is not None
        or session.device != detected
    ):
        # Compiles in this process: a first-use default is a JIT kernel, not a
        # startup pass with compiler workers. Keep compiled programs so lazy
        # preparation after CUDA graph capture cannot unload captured kernels.
        session = PreparationSession(
            device=detected,
            autotune=False,
            compile_workers=0,
            reclaim_programs=False,
        )
        _LAZY_SESSIONS[lazy_key] = session
    session.prepare((request,), autotune=False)
    return plan._prepared


@lru_cache(maxsize=256)
def _warn_unprepared_declaration(key, component_id, query_type, dimensions):
    shape = f" ({dimensions})" if dimensions else ""
    logger.warning(
        "%s: %s%s was not prepared before its first use; preparing its default "
        "configuration. Repeated matching declarations are logged at DEBUG.",
        component_id,
        query_type,
        shape,
    )


def _prepare_default(plan):
    """Materialize an unprepared plan with its default configuration, without priming.

    This is the path a plan takes when it is bound or run without having been
    prepared: the heuristic configuration, its scratch, and kernels that
    compile on first use. Warnings identify distinct declarations; layer-local
    plan handles and complete queries remain available at DEBUG.
    """
    if isinstance(plan, _CompositePlan):
        query_type, query = type(plan).__name__, plan.capacity_metadata
    else:
        query_type = type(plan.query).__name__
        query = plan.contract.encode_query(plan.query)
    fields = [
        (name, value)
        for name, value in query.items()
        if type(value) in (int, float, str)
        or isinstance(value, (tuple, list))
        and len(value) <= 8
        and all(type(item) is int for item in value)
    ]
    fields.sort(key=lambda item: not item[0].startswith(("max_", "planned_")))
    dimensions = ", ".join(f"{name}={value}" for name, value in fields[:8])
    if len(fields) > 8:
        dimensions += ", ..."
    _warn_unprepared_declaration(
        _declaration_key(plan),
        plan.component_id,
        query_type,
        dimensions,
    )
    logger.debug(
        "%s: unprepared plan %s#%s: %r",
        plan.component_id,
        query_type,
        plan.handle,
        query,
    )

    def noop(state):
        return PreparedCall(run=lambda: None)

    if isinstance(plan, _CompositePlan):
        request = plan.request(
            name=f"default:{plan.handle}",
            prepare_calls={count: noop for count in plan.token_counts},
        )
    else:
        request = plan.request(name=f"default:{plan.handle}", prepare_call=noop)
    return prepare_default(request)


_set_lazy_preparer(_prepare_default)
