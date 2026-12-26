"""Host state-machine boundaries, without substituting a serving kernel."""

import gc
from dataclasses import replace
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    CandidateResourceIneligibleError,
    CollectiveBarrierTimeout,
    CollectiveRequirement,
    DetectedDevice,
    MemoryRequirements,
    PersistentMemory,
    Plan,
    PreparationSession,
    PreparedCall,
    current_plan,
    current_prepared_state,
    plan_from_handle,
    require_prepared,
)
from b12x.preparation.session import PreparationJob
from b12x.preparation._cache import SelectionCache
from b12x.preparation.types import DeviceIdentity, _CompositePlan
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from .test_defaults import Config, Query, contract


def test_collective_barrier_dispatch_contract(tmp_path):
    """The barrier fires on authorization match only, with uniform error surfaces."""
    calls = []

    def barrier(key, ranks):
        """Record each collective barrier invocation."""
        calls.append((key, ranks))

    barrier_session = session(tmp_path, collective_barrier=barrier)
    job = PreparationJob.__new__(PreparationJob)
    job.session = barrier_session
    job._error = None
    job._result = None
    job._closed = False
    requirement = CollectiveRequirement(key="comm.roce:7", ranks=(0, 1))
    job._blocked = requirement
    job._phase = "priming"
    job._active_request = None
    job._completed_requests = 0

    def _gen():
        """Provide an exhausted synthetic job iterator."""
        return
        yield

    job._steps = _gen()
    job._progress = lambda *args, **kwargs: SimpleNamespace()
    job._timing = SimpleNamespace(add=lambda *a: None, record=lambda *a, **k: None)
    job._total_requests = 1

    job._advance(collective_key="other")
    assert calls == [] and job._blocked is requirement

    job._advance(collective_key="comm.roce:7")
    assert calls == [("comm.roce:7", (0, 1))]
    assert job._blocked is None

    def barrier_job():
        """Create a job shell for direct barrier callback checks."""
        job = PreparationJob.__new__(PreparationJob)
        job.session = barrier_session
        return job

    def refusing(key, ranks):
        """Report a barrier timeout for the authorized collective."""
        raise CollectiveBarrierTimeout(key, ranks, ())

    barrier_session.collective_barrier = refusing
    with pytest.raises(CollectiveBarrierTimeout) as info:
        barrier_job()._collective_barrier(requirement)
    assert info.value.key == "comm.roce:7"

    def broken(key, ranks):
        """Simulate a barrier backend store failure."""
        raise OSError("store down")

    barrier_session.collective_barrier = broken
    with pytest.raises(RuntimeError, match="collective barrier.*store down"):
        barrier_job()._collective_barrier(requirement)


def session(tmp_path, **kwargs):
    """Build a CPU preparation session with an isolated selection cache."""
    value = PreparationSession(device=DetectedDevice(None, None), **kwargs)
    value._cache = SelectionCache(
        tmp_path, {"schema_version": 23, "tuning_cache_version": 1}
    )
    return value


@pytest.mark.parametrize("workers", [0, 1, 4])
def test_compiler_process_budget_can_be_limited_without_disabling_tuning(
    tmp_path, monkeypatch, workers
):
    monkeypatch.setenv("B12X_COMPILE_WORKERS", str(workers))
    with session(tmp_path) as engine:
        assert engine.compile_workers == workers
        assert engine.autotune
    with session(tmp_path, compile_workers=2) as engine:
        assert engine.compile_workers == 2


@pytest.mark.parametrize("override", [None, True, False])
def test_off_effort_prepares_heuristic_without_racing_or_cache(
    tmp_path, monkeypatch, override
):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    item = request(name="heuristic", tuning=contract(default=2, values=(1, 2, 4)))
    with session(tmp_path, compile_workers=0) as engine:
        assert not engine.autotune
        monkeypatch.setattr(
            engine,
            "_selection_cache",
            lambda: pytest.fail("off effort must not consult tuned selections"),
        )
        engine.prepare((item,), autotune=override)
        assert item.plan.selection.config.width == 2
        assert item.plan.selection.source == "default"


@pytest.mark.parametrize(
    "identity, workers",
    [
        (DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"), 4),
        (DeviceIdentity("nvidia", (12, 1), 48, "GB10"), 4),
        (DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090"), 8),
        (None, 8),
    ],
)
def test_compiler_default_limits_spark_memory_across_stages(
    monkeypatch, identity, workers
):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: 16)
    monkeypatch.setattr(session_mod, "_available_host_memory_bytes", lambda: 64 << 30)
    with PreparationSession(device=DetectedDevice(None, identity)) as engine:
        assert engine.compile_workers == workers
        engine.configure_compile_workers(2)
        engine.configure_compile_workers()
        assert engine.compile_workers == workers


@pytest.mark.parametrize(
    "cpus, ram_gib, expected",
    [
        (128, 500, 16),
        (64, 256, 16),
        (48, 128, 12),
        (32, 128, 8),
        (16, 64, 8),
        (4, 64, 4),
        (128, 16, 4),
        (128, 6, 1),
        (128, None, 16),
    ],
)
def test_discrete_compiler_default_scales_with_host_cpu_and_memory(
    monkeypatch, cpus, ram_gib, expected
):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: cpus)
    monkeypatch.setattr(
        session_mod,
        "_available_host_memory_bytes",
        lambda: None if ram_gib is None else ram_gib << 30,
    )
    discrete = DetectedDevice(
        None, DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
    )
    with PreparationSession(device=discrete) as engine:
        assert engine.compile_workers == expected


def test_spark_and_integrated_defaults_stay_conservative_on_large_hosts(monkeypatch):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: 128)
    monkeypatch.setattr(session_mod, "_available_host_memory_bytes", lambda: 500 << 30)
    spark = DetectedDevice(None, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))
    with PreparationSession(device=spark) as engine:
        assert engine.compile_workers == 4

    monkeypatch.setattr(session_mod, "_is_integrated_device", lambda device: True)
    integrated = DetectedDevice(
        0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA Integrated Test")
    )
    assert session_mod._default_compile_workers(integrated) == 4
    # Synthetic devices (identity=None) keep the 8-worker baseline even on integrated hosts.
    synthetic = DetectedDevice(0, None)
    assert session_mod._default_compile_workers(synthetic) == 8


@pytest.mark.parametrize(
    "local_world_size, cpus, ram_gib, expected",
    [
        ("8", 64, 256, 8),
        ("8", 128, 500, 8),
        ("4", 128, 64, 7),
        ("2", 128, 500, 16),
        ("invalid", 128, 500, 16),
    ],
)
def test_discrete_compiler_default_divides_budget_across_local_world_size(
    monkeypatch, local_world_size, cpus, ram_gib, expected
):
    from b12x.preparation import session as session_mod

    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", local_world_size)
    monkeypatch.setattr(session_mod, "_effective_cpu_count", lambda: cpus)
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpu_quota", lambda: None)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: cpus)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cpus)))
    monkeypatch.setattr(
        session_mod, "_available_host_memory_bytes", lambda: ram_gib << 30
    )
    discrete = DetectedDevice(
        None, DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
    )
    assert session_mod._default_compile_workers(discrete) == expected


def test_discrete_compiler_default_does_not_double_divide_pinned_affinity(monkeypatch):
    from b12x.preparation import session as session_mod

    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("sched_getaffinity unavailable on this platform")
    monkeypatch.delenv("B12X_COMPILE_WORKERS", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    # 128-core host where launcher pinned each of 8 ranks to 16 disjoint cores.
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(16)))
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpu_quota", lambda: None)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: 128)
    monkeypatch.setattr(session_mod, "_available_host_memory_bytes", lambda: 500 << 30)
    discrete = DetectedDevice(
        None, DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
    )
    # Keeps per-rank 16-core slice -> 8 workers instead of double-dividing to 2.
    assert session_mod._default_compile_workers(discrete) == 8

    # Shared 16-CPU container cpuset (cpuset.cpus.effective = 0-15) with 8 ranks
    # still divides the shared cpuset (16 // 8 = 2 workers/rank).
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: 16)
    assert session_mod._default_compile_workers(discrete) == 2

    # Disjoint 16-core affinity under a shared 16-CPU cgroup cpu.max quota still
    # divides the shared quota across 8 ranks (16 // 8 = 2 workers/rank).
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpuset_count", lambda: 128)
    monkeypatch.setattr(session_mod, "_cgroup_v2_cpu_quota", lambda: 16)
    assert session_mod._default_compile_workers(discrete) == 2


def test_available_host_memory_clamps_to_cgroup_v2_ancestor_limit(
    tmp_path, monkeypatch
):
    from b12x.preparation import session as session_mod

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       524288000 kB\nMemAvailable:   400000000 kB\n")
    cg_root = tmp_path / "cgroup"
    leaf = cg_root / "kubepods" / "pod1"
    leaf.mkdir(parents=True)
    (cg_root / "kubepods" / "memory.max").write_text(str(20 << 30))
    (cg_root / "kubepods" / "memory.current").write_text(str(4 << 30))
    (leaf / "memory.max").write_text("max")
    (leaf / "memory.current").write_text(str(2 << 30))
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/kubepods/pod1\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(f"29 24 0:26 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n")
    real_cgroup = session_mod._cgroup_v2_available_bytes
    assert real_cgroup(cgroups, mounts) == 16 << 30
    monkeypatch.setattr(
        session_mod,
        "_cgroup_v2_available_bytes",
        lambda: real_cgroup(cgroups, mounts),
    )
    assert session_mod._available_host_memory_bytes(meminfo) == 16 << 30


def test_cgroup_v2_maps_subtree_mount_root_and_tolerates_non_utf8_mounts(tmp_path):
    from b12x.preparation import session as session_mod

    # Mount with an escaped space (\040) and reclaimable inactive_file page cache.
    full_root = tmp_path / "full cg"
    tenant_dir = full_root / "tenant"
    (tenant_dir / "job").mkdir(parents=True)
    (tenant_dir / "memory.max").write_text(str(24 << 30))
    (tenant_dir / "memory.current").write_text(str(14 << 30))
    (tenant_dir / "memory.stat").write_text(
        f"anon {4 << 30}\ninactive_file {10 << 30}\n"
    )
    (tenant_dir / "job" / "memory.max").write_text("max")

    sub_root = tmp_path / "sub cg"
    job_dir = sub_root / "job"
    job_dir.mkdir(parents=True)
    (sub_root / "memory.max").write_text("max")
    (job_dir / "memory.max").write_text(str(16 << 30))
    (job_dir / "memory.current").write_text(str(10 << 30))
    (job_dir / "memory.stat").write_text(f"inactive_file {4 << 30}\n")

    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/tenant/job\n")
    full_esc = str(full_root).replace(" ", r"\040")
    sub_esc = str(sub_root).replace(" ", r"\040")
    mounts = tmp_path / "mountinfo"
    mounts.write_bytes(
        b"20 1 0:19 / /mnt/bad\xffname rw - tmpfs tmpfs rw\n"
        + f"28 24 0:26 / {full_esc} rw,nosuid - cgroup2 cgroup2 rw\n".encode()
        + f"29 24 0:26 /tenant {sub_esc} rw,nosuid - cgroup2 cgroup2 rw\n".encode()
    )
    # Full mount ancestor has 24 - (14 - 10) = 20 GiB; subtree leaf has 16 - (10 - 4) = 10 GiB.
    assert session_mod._cgroup_v2_available_bytes(cgroups, mounts) == 10 << 30
    # If leaf becomes unlimited, full mount ancestor's 20 GiB limit is still observed.
    (job_dir / "memory.max").write_text("max")
    assert session_mod._cgroup_v2_available_bytes(cgroups, mounts) == 20 << 30


def test_effective_cpu_count_clamps_to_cgroup_v2_cpu_max_quota(tmp_path, monkeypatch):
    from b12x.preparation import session as session_mod

    cg_root = tmp_path / "cgroup"
    leaf = cg_root / "kubepods" / "pod1"
    leaf.mkdir(parents=True)
    (cg_root / "kubepods" / "cpu.max").write_text("400000 100000\n")
    (leaf / "cpu.max").write_text("200000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/kubepods/pod1\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(f"29 24 0:26 / {cg_root} rw,nosuid - cgroup2 cgroup2 rw\n")
    real_quota = session_mod._cgroup_v2_cpu_quota
    assert real_quota(cgroups, mounts) == 2
    monkeypatch.setattr(
        session_mod,
        "_cgroup_v2_cpu_quota",
        lambda: real_quota(cgroups, mounts),
    )
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(64)))
    else:
        monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert session_mod._effective_cpu_count() == 2
    # Fractional quota rounds up to at least 1 CPU.
    (leaf / "cpu.max").write_text("50000 100000\n")
    assert session_mod._effective_cpu_count() == 1
    # Unlimited leaf still respects the 4-CPU ancestor quota.
    (leaf / "cpu.max").write_text("max 100000\n")
    assert session_mod._effective_cpu_count() == 4


def test_cgroup_v2_private_namespace_root_uses_mount_point_quotas(tmp_path):
    from b12x.preparation import session as session_mod

    mount_root = tmp_path / "sys_fs_cgroup"
    mount_root.mkdir()
    (mount_root / "memory.max").write_text(str(12 << 30))
    (mount_root / "memory.current").write_text(str(2 << 30))
    (mount_root / "cpu.max").write_text("300000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/\n")
    mounts = tmp_path / "mountinfo"
    # Host-side subtree root (/kubepods/pod1) does not match namespace-relative 0::/.
    mounts.write_text(
        f"29 24 0:26 /kubepods/pod1 {mount_root} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert (
        session_mod._cgroup_v2_available_bytes(
            cgroups, mounts, private_ns_mount=mount_root
        )
        == 10 << 30
    )
    assert (
        session_mod._cgroup_v2_cpu_quota(cgroups, mounts, private_ns_mount=mount_root)
        == 3
    )


def test_cgroup_v2_ignores_nonexistent_path_on_unrelated_bind_mount(tmp_path):
    from b12x.preparation import session as session_mod

    unrelated = tmp_path / "mnt_kubepods"
    # Even a coincident relative directory on an unrelated bind mount is ignored.
    (unrelated / "user.slice" / "session-1").mkdir(parents=True)
    (unrelated / "memory.max").write_text(str(8 << 30))
    (unrelated / "memory.current").write_text(str(2 << 30))
    (unrelated / "cpu.max").write_text("100000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/user.slice/session-1\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(
        f"31 24 0:26 /kubepods {unrelated} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert session_mod._cgroup_v2_available_bytes(cgroups, mounts) is None
    assert session_mod._cgroup_v2_cpu_quota(cgroups, mounts) is None


def test_cgroup_v2_private_namespace_reads_container_mount_alongside_host_root(
    tmp_path,
):
    from b12x.preparation import session as session_mod

    host_root = tmp_path / "host_cgroup"
    host_root.mkdir()
    container_mount = tmp_path / "sys_fs_cgroup"
    container_mount.mkdir()
    (container_mount / "memory.max").write_text(str(16 << 30))
    (container_mount / "memory.current").write_text(str(4 << 30))
    (container_mount / "cpu.max").write_text("400000 100000\n")
    cgroups = tmp_path / "cgroups"
    cgroups.write_text("0::/\n")
    mounts = tmp_path / "mountinfo"
    mounts.write_text(
        f"28 24 0:26 / {host_root} rw,nosuid - cgroup2 cgroup2 rw\n"
        f"29 24 0:26 /kubepods/pod1 {container_mount} rw,nosuid - cgroup2 cgroup2 rw\n"
    )
    assert (
        session_mod._cgroup_v2_available_bytes(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 12 << 30
    )
    assert (
        session_mod._cgroup_v2_cpu_quota(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 4
    )

    # Private-namespace child cgroup (/worker) still observes the container mount's
    # limits even when an extra host-root mount has a colliding /worker directory.
    (host_root / "worker").mkdir()
    # Give the unrelated host /worker stricter limits to prove it is excluded.
    (host_root / "worker" / "memory.max").write_text(str(1 << 30))
    (host_root / "worker" / "memory.current").write_text("0")
    (host_root / "worker" / "cpu.max").write_text("100000 100000\n")
    (host_root / "worker" / "cpuset.cpus.effective").write_text("0\n")
    (container_mount / "worker").mkdir()
    (container_mount / "worker" / "cpuset.cpus.effective").write_text("0-3,8-11\n")
    cgroups.write_text("0::/worker\n")
    assert (
        session_mod._cgroup_v2_available_bytes(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 12 << 30
    )
    assert (
        session_mod._cgroup_v2_cpu_quota(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 4
    )
    assert (
        session_mod._cgroup_v2_cpuset_count(
            cgroups, mounts, private_ns_mount=container_mount
        )
        == 8
    )


def test_spark_compiler_budget_preserves_explicit_overrides(monkeypatch):
    monkeypatch.setenv("B12X_COMPILE_WORKERS", "6")
    device = DetectedDevice(None, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))
    with PreparationSession(device=device, compile_workers=1) as engine:
        assert engine.compile_workers == 1
        engine.configure_compile_workers()
        assert engine.compile_workers == 6
        engine.configure_compile_workers(0)
        assert engine.compile_workers == 0
    with PreparationSession(device=device) as engine:
        assert engine.compile_workers == 6


@pytest.mark.parametrize("autotune", [False, True])
def test_selected_configs_replace_shared_scratch_and_preserve_handles(
    tmp_path, autotune
):
    closed = []
    tuning = contract(values=(2,))

    def item(name):
        plan = replace(
            declaration(tuning=tuning, shared=True),
            _memory_requirements=lambda config, device: MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="workspace",
                        shape=(config.width,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            ),
        )
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.value, close=lambda: closed.append(state.value)
            ),
        )

    first, alias, private = item("first"), item("alias"), request(name="private")
    private = replace(private, plan=replace(private.plan, query=Query(4)))
    handles = first.plan.handle, alias.plan.handle, private.plan.handle
    with session(tmp_path) as engine:
        engine.prepare((first, alias, private))
        private_payload = private.plan.prepared
        assert first.plan.prepared is alias.plan.prepared
        assert first.plan.scratch_specs()[0].shape == (2,)
        shared_payload = first.plan.prepared
        engine.prepare(
            (first, alias, private),
            autotune=autotune,
            selected_configs={first.plan: Config(2)},
        )
        assert first.plan.prepared is shared_payload
        assert first.plan.selection.source == "fixed"
        result = engine.prepare(
            (first, alias, private),
            autotune=autotune,
            selected_configs={alias.plan: Config(3)},
        )
        assert first.plan.prepared is alias.plan.prepared
        assert first.plan.scratch_specs()[0].shape == (3,)
        assert require_prepared(first.plan, "test.arithmetic").value == 9
        assert first.plan.selection.source == "override"
        assert first.plan.override is alias.plan.override is None
        assert private.plan.prepared is private_payload
        assert (first.plan.handle, alias.plan.handle, private.plan.handle) == handles
        assert result.benchmarked_candidates == 0
        assert closed == [6]
    assert closed == [6, 9]


def test_selected_child_config_rebuilds_composite_state(tmp_path):
    children = {count: replace(declaration(), query=Query(count)) for count in (1, 2)}
    composite = _CompositePlan(
        component_id="test.arithmetic",
        capacity_metadata={},
        variants=children,
        _assemble=lambda states, device: dict(states),
    )
    req = composite.request(
        name="composite",
        prepare_calls={
            count: lambda state: PreparedCall(run=lambda: state.value)
            for count in children
        },
    )
    handle = composite.handle
    with session(tmp_path) as engine:
        engine.prepare((req,))
        original = composite.prepared
        unchanged = children[2].prepared
        engine.prepare((req,), selected_configs={children[1]: Config(3)})
        assert composite.handle == handle
        assert composite.prepared is not original and original.closed
        assert composite.prepared.state[1].value == 9
        assert composite.prepared.state[2] is unchanged.state
        assert children[2].prepared is unchanged
        assert composite.prepared.variants[1] is children[1]


@pytest.mark.parametrize("invalid", ["invalid", "pinned", "unknown", "conflicting"])
def test_selected_configs_reject_invalid_choices_before_replacing_payloads(
    tmp_path, invalid
):
    first = request(name="first", pin=Config(2) if invalid == "pinned" else None)
    second = replace(first, name="second", plan=replace(first.plan))
    with session(tmp_path) as engine:
        engine.prepare((first, second))
        original = first.plan.prepared, second.plan.prepared
        choices = {first.plan: Config(-1 if invalid == "invalid" else 3)}
        if invalid == "unknown":
            choices = {declaration(): Config(3)}
        elif invalid == "conflicting":
            choices[second.plan] = Config(4)
        with pytest.raises(ValueError):
            engine.begin((first, second), selected_configs=choices)
        assert (first.plan.prepared, second.plan.prepared) == original
        assert not any(payload.closed for payload in original)
        assert engine._job is None


def declaration(*, tuning=None, pin=None, shared=False):
    """Build a minimal arithmetic plan for preparation state-machine tests."""
    tuning = contract(values=(2,)) if tuning is None else tuning
    return Plan(
        contract=tuning,
        query=Query(3),
        override=pin,
        shared=shared,
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=lambda selection, device: SimpleNamespace(
            value=selection.config.width * 3
        ),
    )


def test_compiler_budget_changes_between_jobs_preserve_prepared_plans(tmp_path):
    with session(tmp_path) as engine:
        first = request(name="weights")
        engine.configure_compile_workers(16)
        engine.prepare((first,))
        prepared = first.plan.prepared
        engine.configure_compile_workers(4)
        job = engine.begin((request(name="state"),))
        with pytest.raises(RuntimeError, match="between jobs"):
            engine.configure_compile_workers(2)
        job.close()
        assert engine.compile_workers == 4
        assert first.plan.prepared is prepared
        assert require_prepared(first.plan, "test.arithmetic").value == 6


def request(
    *,
    name,
    tuning=None,
    pin=None,
    calls=None,
    close=None,
    benchmark=None,
    dependencies=(),
    collective=None,
    shared=False,
):
    calls = [] if calls is None else calls
    return declaration(tuning=tuning, pin=pin, shared=shared).request(
        name=name,
        prepare_call=lambda state: PreparedCall(
            run=lambda: calls.append(state.value), close=close
        ),
        benchmark_call=benchmark,
        dependencies=dependencies,
        collective=collective,
    )


def test_prepare_fills_plans_in_place_and_release_runs_closers(tmp_path):
    calls, closed = [], []
    a = request(name="a", calls=calls, close=lambda: closed.append("a"))
    b = request(name="b", calls=calls, close=lambda: closed.append("b"))
    engine = session(tmp_path)
    result = engine.prepare((a, b))
    assert calls == [6, 6]
    assert result.plans["a"] is a.plan
    assert require_prepared(a.plan, "test.arithmetic").value == 6
    assert a.plan.selection.source == "fixed"
    engine.freeze()
    engine.prepare((a, b))
    assert calls == [6, 6]
    engine.release(a.plan)
    assert closed == ["a"]
    assert a.plan.prepared is None
    with pytest.raises(RuntimeError, match="frozen"):
        require_prepared(a.plan, "test.arithmetic")
    engine.close()
    assert sorted(closed) == ["a", "b"]
    assert b.plan.prepared is None


def test_reprepared_plan_closes_in_reverse_acquisition_order(tmp_path):
    closed = []
    requests = tuple(
        request(name=name, close=lambda name=name: closed.append(name))
        for name in ("a", "b", "c")
    )
    with session(tmp_path) as engine:
        engine.prepare(requests)
        engine.release(requests[1].plan)
        assert closed == ["b"]
        engine.prepare(requests[:2])
        engine.prepare(requests)
    assert closed == ["b", "b", "c", "a"]
    assert all(item.plan.prepared is None for item in requests)


def test_job_bundle_memo_ends_at_completion_but_plan_programs_survive(tmp_path):
    import weakref
    from b12x._lib import compile_plan, program_cache

    built = []
    key = compile_plan.ProgramKey("cute", "7" * 64, "job-owned")

    @program_cache.program_cache
    def executable():
        return compile_plan.CompiledCuTeProgram(lambda: 23, key)

    @program_cache.program_cache(scope="preparation")
    def factory():
        built.append(1)
        return executable()

    def make(name):
        plan = replace(
            declaration(), _materialize=lambda *_: compile_plan.load_programs(factory())
        )
        return plan.request(
            name=name, prepare_call=lambda state: PreparedCall(run=state)
        )

    with session(tmp_path, autotune=False) as engine:
        requests = (make("a"), make("b"))
        job = engine.begin(requests)
        while not job.advance().done:
            pass
        assert not job._program_cache._caches
        assert built == [1]
        owner = weakref.ref(requests[0].plan.prepared.state)
        assert owner() is requests[1].plan.prepared.state
        engine.release_many((requests[0].plan,))
        assert requests[1].plan.prepared.state() == 23
        assert executable.cache_info().currsize == 1
        engine.release_many((requests[1].plan,))
        assert executable.cache_info().currsize == 0
        assert owner() is None
        engine.prepare((make("later"),))
        assert built == [1, 1]


def test_bulk_release_attempts_all_closers_and_reclaims_once(tmp_path, monkeypatch):
    closed, reclaimed = [], []

    def close(name):
        closed.append(name)
        if name == "a":
            raise RuntimeError("closer failed")

    with session(tmp_path) as engine:
        requests = tuple(
            request(name=name, close=lambda name=name: close(name))
            for name in ("a", "b")
        )
        engine.prepare(requests)
        reclaim = engine._reclaim_programs
        monkeypatch.setattr(
            engine, "_reclaim_programs", lambda: (reclaimed.append(1), reclaim())
        )
        with pytest.raises(RuntimeError, match="closer failed"):
            engine.release_many(item.plan for item in requests)
        assert closed == ["a", "b"]
        assert reclaimed == [1]
        assert all(item.plan.prepared is None for item in requests)
        engine.release_many(item.plan for item in requests)
        assert reclaimed == [1]


def test_closing_one_session_preserves_another_sessions_executable(tmp_path):
    from b12x._lib import compile_plan, program_cache

    @program_cache.program_cache
    def executable():
        return compile_plan.CompiledCuTeProgram(
            lambda: 41, compile_plan.ProgramKey("cute", "6" * 64)
        )

    def make(name):
        plan = replace(
            declaration(),
            _materialize=lambda *_: compile_plan.load_programs(executable()),
        )
        return plan.request(
            name=name, prepare_call=lambda state: PreparedCall(run=state)
        )

    with (
        session(tmp_path, autotune=False) as first,
        session(tmp_path, autotune=False) as second,
    ):
        a, b = make("a"), make("b")
        first.prepare((a,))
        second.prepare((b,))
        first.close()
        assert b.plan.prepared.state() == 41
        assert executable.cache_info().currsize == 1
        second.close()
        assert executable.cache_info().currsize == 0


@pytest.mark.parametrize("cancel", [False, True])
def test_job_factory_scope_clears_on_failure_or_early_close(tmp_path, cancel):
    from b12x._lib.program_cache import PreparationProgramCache, program_cache

    @program_cache(scope="preparation")
    def factory():
        return SimpleNamespace(value=3)

    def fail(state):
        raise RuntimeError("binding failed")

    plan = replace(declaration(), _materialize=lambda *_: factory())
    with session(tmp_path, autotune=False) as engine:
        job = engine.begin((plan.request(name="a", prepare_call=fail),))
        if cancel:
            with job._program_cache.activate():
                factory()
            job.close()
        else:
            with pytest.raises(RuntimeError, match="binding failed"):
                while not job.advance().done:
                    pass
        assert not job._program_cache._caches
        with PreparationProgramCache().activate():
            assert factory().value == 3


def test_plan_scoped_persistent_owners_reserve_independent_buffers(tmp_path):
    """Persistent allocations remain separate when their owner includes the plan."""
    buffers = {}

    def memory(config, device):
        return MemoryRequirements(
            persistent=(
                PersistentMemory(("scratch-owner", current_plan()), 16),
                PersistentMemory("shared-readonly", 8, 8),
            )
        )

    def materialize(selection, device):
        buffers[current_plan()] = bytearray(16)
        return SimpleNamespace(buffer=buffers[current_plan()])

    def make(name):
        plan = Plan(
            contract=contract(values=(2,)),
            query=Query(3),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=memory,
            _materialize=materialize,
        )
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(
                run=lambda: state.buffer.__setitem__(0, 1)
            ),
        )

    requests = (make("target"), make("draft"))
    with session(tmp_path) as engine:
        assert (
            engine.candidate_memory_envelope(requests).pending_persistent_nbytes == 32
        )
        job = engine.begin(requests)
        while True:
            progress = job.advance()
            with pytest.raises(RuntimeError):
                current_plan()
            if progress.done:
                break
        job.result()
        target = require_prepared(requests[0].plan, "test.arithmetic").buffer
        draft = require_prepared(requests[1].plan, "test.arithmetic").buffer
        target[0] = 9
        assert draft[0] == 1


def test_sticky_stop_before_enumeration_prepares_default_without_winner(tmp_path):
    """Stopped tuning installs defaults without enumerating optional candidates."""

    def no_optional(query, device, assignment):
        """Reject materialization if stopped tuning enumerates an optional choice."""
        raise AssertionError("stopped session enumerated an optional candidate")

    tuning = replace(contract(), materialize=no_optional)
    calls = []
    with session(tmp_path) as engine:
        engine.cancel_tuning()
        result = engine.prepare((request(name="a", tuning=tuning, calls=calls),))
        assert result.selections["a"].source == "default"
        result = engine.prepare((request(name="b", tuning=tuning, calls=calls),))
        assert result.selections["b"].source == "default"
        assert engine._cache.records == {}
    assert calls == [21, 21]


def test_cache_only_effective_singleton_and_explicit_pin_need_no_selection_record(
    tmp_path,
):
    """Cache-only mode permits fixed and explicit selections without cache records."""
    tuning = replace(
        contract(), equivalence_key=lambda query, device, config: {"same": True}
    )
    calls = []
    with session(tmp_path, cache_only=True) as engine:
        result = engine.prepare(
            (request(name="singleton", tuning=tuning, calls=calls),)
        )
        assert result.selections["singleton"].source == "fixed"
        result = engine.prepare(
            (request(name="pinned", tuning=contract(), pin=Config(9), calls=calls),)
        )
        assert result.selections["pinned"].source == "override"
        with pytest.raises(LookupError):
            engine.prepare((request(name="missing", tuning=contract()),))
    assert calls == [3, 27]


def test_collective_requires_explicit_matching_authorization(tmp_path):
    """Collective preparation resumes only after its exact key is authorized."""
    calls = []
    requirement = CollectiveRequirement("group/prime", (0, 1))
    req = request(name="collective", calls=calls, collective=requirement)
    with session(tmp_path) as engine:
        with pytest.raises(ValueError):
            engine.prepare((req,))
        job = engine.begin((req,))
        progress = job.advance()
        assert progress.ready_collectives == (requirement,)
        assert calls == []
        progress = job.advance(collective_key="wrong/group")
        assert progress.ready_collectives == (requirement,)
        assert calls == []
        progress = job.advance(collective_key=requirement.key)
        while not progress.done:
            progress = job.advance()
        assert calls == [6]
        job.result()


def test_collective_barrier_failure_closes_active_job(tmp_path):
    """Barrier callback failure clears the active job before propagation."""
    requirement = CollectiveRequirement("group/prime", (0, 1))

    def broken(key, ranks):
        """Simulate a collective backend failure after authorization."""
        raise OSError("store down")

    with session(tmp_path, collective_barrier=broken) as engine:
        job = engine.begin((request(name="collective", collective=requirement),))
        assert job.advance().ready_collectives == (requirement,)
        with pytest.raises(RuntimeError, match="collective barrier.*store down"):
            job.advance(collective_key=requirement.key)
        assert job._closed
        assert engine._job is None
        engine.begin(())


def test_collective_barrier_timeout_blocks_new_job_until_callback_returns(
    tmp_path,
    monkeypatch,
):
    """A timed-out callback holds the collective gate until it returns."""
    started, release = threading.Event(), threading.Event()
    requirement = CollectiveRequirement("group/prime", (0, 1))

    def stalled(key, ranks):
        """Block the embedder barrier until the test permits completion."""
        started.set()
        release.wait()

    monkeypatch.setenv("B12X_COLLECTIVE_BARRIER_TIMEOUT", "0.01")
    with session(tmp_path, collective_barrier=stalled) as engine:
        monkeypatch.setenv("B12X_COLLECTIVE_BARRIER_TIMEOUT", "120")
        job = engine.begin((request(name="collective", collective=requirement),))
        assert job.advance().ready_collectives == (requirement,)
        with pytest.raises(CollectiveBarrierTimeout) as error:
            job.advance(collective_key=requirement.key)
        assert "callback timed out" in str(error.value)
        assert "never entered" not in str(error.value)
        assert error.value.arrived is None
        assert error.value.timeout == 0.01
        assert "after 0.01s" in str(error.value)
        assert started.is_set() and job._closed and engine._job is None
        pending = engine._pending_collective_barrier
        with pytest.raises(RuntimeError, match="previous collective barrier"):
            engine.begin(())
        release.set()
        assert pending.wait(1)
        engine.begin(()).close()


def test_collective_barrier_start_failure_clears_pending_marker(tmp_path, monkeypatch):
    """Thread-start failure does not leave the session's collective gate set."""
    from b12x.preparation import session as session_module

    requirement = CollectiveRequirement("group/prime", (0, 1))

    def broken_start(self):
        """Fail the barrier thread before it can run its cleanup."""
        raise OSError("thread start failed")

    monkeypatch.setattr(session_module.threading.Thread, "start", broken_start)
    with session(tmp_path, collective_barrier=lambda key, ranks: None) as engine:
        job = engine.begin((request(name="collective", collective=requirement),))
        assert job.advance().ready_collectives == (requirement,)
        with pytest.raises(
            RuntimeError, match="collective barrier.*thread start failed"
        ):
            job.advance(collective_key=requirement.key)
        assert job._closed and engine._job is None
        assert engine._pending_collective_barrier is None
        engine.begin(())


@pytest.mark.parametrize("value", ("0", "-1", "inf", "nan", "abc"))
def test_collective_barrier_timeout_rejects_nonpositive_or_nonfinite_values(
    tmp_path,
    monkeypatch,
    value,
):
    """Only sessions enabling a barrier must validate its environment setting."""
    monkeypatch.setenv("B12X_COLLECTIVE_BARRIER_TIMEOUT", value)
    with session(tmp_path) as engine:
        engine.prepare((request(name="no-barrier"),))
    with pytest.raises(ValueError, match="finite positive"):
        session(tmp_path, collective_barrier=lambda key, ranks: None)


def test_preparation_import_ignores_unused_barrier_timeout():
    """An optional barrier setting cannot prevent unrelated library imports."""
    result = subprocess.run(
        [sys.executable, "-c", "import b12x.preparation"],
        env={**os.environ, "B12X_COLLECTIVE_BARRIER_TIMEOUT": "abc"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_new_obligation_fails_after_freeze(tmp_path):
    """Frozen sessions reject declarations that were not prepared beforehand."""
    with session(tmp_path) as engine:
        engine.prepare((request(name="ready"),))
        engine.freeze()
        with pytest.raises(KernelResolutionFrozenError):
            engine.prepare((request(name="not-ready"),))


def test_second_prepare_is_incremental_for_prepared_plans(tmp_path):
    calls = []
    a, b = request(name="a", calls=calls), request(name="b", calls=calls)
    with session(tmp_path) as engine:
        engine.prepare((a, b))
        first = a.plan.prepared
        c = request(name="c", calls=calls)
        engine.prepare((a, b, c))
        assert calls == [6, 6, 6]
        assert a.plan.prepared is first
        assert c.plan.prepared is not None


def test_failure_restores_and_closes_all_while_preserving_primary_error(tmp_path):
    restored = []

    def factory(state):
        def fail():
            raise ValueError("primary failure")

        def restore():
            restored.append("restore")
            raise RuntimeError("cleanup failure")

        return PreparedCall(
            run=fail, restore=restore, close=lambda: restored.append("close")
        )

    req = request(name="failed")
    req = replace(req, prepare_call=factory)
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match="primary failure"):
            engine.prepare((req,))
    assert restored == ["restore", "close"]
    assert req.plan.prepared is None


def test_persistent_memory_counts_shared_keys_once_and_rejects_conflicts():
    requirements = MemoryRequirements(
        persistent=(
            PersistentMemory("weights-side-state", 40, 10),
            PersistentMemory("weights-side-state", 40, 10),
        )
    )
    assert requirements.pending_persistent_nbytes == 30
    assert (
        MemoryRequirements(
            persistent=(PersistentMemory("state", 40, 40),)
        ).pending_persistent_nbytes
        == 0
    )
    with pytest.raises(ValueError):
        MemoryRequirements.sequential(
            (
                requirements,
                MemoryRequirements(
                    persistent=(PersistentMemory("weights-side-state", 40, 20),)
                ),
            )
        )


@pytest.mark.parametrize("sizes", [(257, 321), (321, 257)])
def test_sequential_scratch_covers_variants_with_equal_aligned_sizes(sizes):
    requirements = tuple(
        MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="workspace",
                    shape=(size,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            )
        )
        for size in sizes
    )
    combined = MemoryRequirements.sequential(requirements)
    assert combined.scratch_nbytes == 512
    assert sum(spec.nbytes for spec in combined.scratch) >= max(sizes)


def _deterministic_timer(monkeypatch, *, stop=None, batches=None):
    from b12x.preparation import _measurement

    def prepare(calls, **kwargs):
        if batches is not None:
            batches.append(tuple(call.output for call in calls))
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def measure(race, **kwargs):
        if stop is not None:
            stop()
        yield
        return _measurement.RaceMeasurements(
            tuple(abs(call.output - 6) + 1 for call in race.calls),
            0,
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", measure)


def test_complete_race_cached_restart_and_disabled_precedence(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    trial_closed, calls = [], []

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
            close=lambda: trial_closed.append(state.value),
        )

    with session(tmp_path) as engine:
        result = engine.prepare(
            (
                request(
                    name="first", tuning=contract(), calls=calls, benchmark=benchmark
                ),
            )
        )
        assert result.selections["first"].source == "tuned"
        assert result.selections["first"].config.width == 2
        assert result.benchmarked_candidates == 3
        assert sorted(trial_closed) == [3, 6, 12]
    with session(tmp_path) as engine:
        result = engine.prepare(
            (request(name="different-owner", tuning=contract(), calls=calls),)
        )
        assert result.selections["different-owner"].source == "cached"
    with session(tmp_path, autotune=False) as engine:
        result = engine.prepare(
            (request(name="heuristic", tuning=contract(), calls=calls),)
        )
        assert result.selections["heuristic"].source == "default"
        assert result.selections["heuristic"].config == Config(7)
        result = engine.prepare(
            (request(name="pin", tuning=contract(), pin=Config(9), calls=calls),)
        )
        assert result.selections["pin"].source == "override"
    assert calls == [6, 6, 21, 27]


@pytest.mark.parametrize("changed", ("rounds", "samples"))
def test_completed_choices_preserve_measurement_settings(
    tmp_path, monkeypatch, changed
):
    _deterministic_timer(monkeypatch)

    def req():
        return request(
            name="race",
            tuning=contract(),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

    settings = {"rounds": 3, "samples": 2}
    with session(tmp_path, **settings) as engine:
        assert engine.prepare((req(),)).selections["race"].source == "tuned"
    with session(tmp_path, **settings) as engine:
        assert engine.prepare((req(),)).selections["race"].source == "cached"
    settings[changed] += 1
    with session(tmp_path, **settings) as engine:
        result = engine.prepare((req(),))
        assert result.selections["race"].source == "tuned"
        assert result.benchmarked_candidates == 3
        assert result.restored_candidates == 0
    with session(tmp_path, **settings) as engine:
        assert engine.prepare((req(),)).selections["race"].source == "cached"


def test_race_batches_bound_residency_and_carry_the_champion(tmp_path, monkeypatch):
    batches, trial_closed = [], []
    _deterministic_timer(monkeypatch, batches=batches)

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
            close=lambda: trial_closed.append(state.value),
        )

    tuning = contract(values=(1, 2, 4, 8))
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(
            (request(name="batched", tuning=tuning, benchmark=benchmark),)
        )
        assert result.selections["batched"].config.width == 2
        assert result.benchmarked_candidates == 4
        assert result.coverage["batched"]["measured_count"] == 4
    assert batches == [(3, 6), (6, 12, 24)]
    assert sorted(trial_closed) == [3, 6, 12, 24]


def test_prefetched_candidates_are_materialized_before_race_timing(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    pending_loads = set()
    prefetched = []
    original_prefetch = PreparationJob._prefetch
    original_trial = PreparationJob._trial
    original_measure = PreparationJob._measure

    def prefetch(job, obligation, items):
        indices = [index for index, _ in items[: job.session.race_batch]]
        prefetched.extend(indices)
        pending_loads.update(indices)
        return original_prefetch(job, obligation, items)

    def trial(job, obligation, index, assignment, config):
        result = yield from original_trial(job, obligation, index, assignment, config)
        pending_loads.discard(index)
        return result

    def measure(job, trials, **kwargs):
        assert not pending_loads
        return (yield from original_measure(job, trials, **kwargs))

    monkeypatch.setattr(PreparationJob, "_prefetch", prefetch)
    monkeypatch.setattr(PreparationJob, "_trial", trial)
    monkeypatch.setattr(PreparationJob, "_measure", measure)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(
            (
                request(
                    name="batched",
                    tuning=contract(values=(1, 2, 4, 8)),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
            )
        )
    assert prefetched == [0, 1, 2, 3]
    assert result.benchmarked_candidates == 4
    assert result.selections["batched"].config.width == 2


def test_interrupted_race_restores_batches_and_retimes_the_champion(
    tmp_path, monkeypatch
):
    batches, attempted, compiled = [], [], []
    _deterministic_timer(monkeypatch, batches=batches)
    original_measure = PreparationJob._measure
    original_compile = PreparationJob._compile

    def interrupted(job, trials, **kwargs):
        if job._batch_index == 2:
            raise RuntimeError("interrupted batch")
        return (yield from original_measure(job, trials, **kwargs))

    def compile_candidate(job, obligation, config, **kwargs):
        compiled.append(config.width)
        return (yield from original_compile(job, obligation, config, **kwargs))

    def benchmark(state):
        attempted.append(state.value)
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    def requests():
        return (
            request(
                name="race",
                tuning=contract(values=(1, 2, 4, 8, 16)),
                benchmark=benchmark,
            ),
        )

    monkeypatch.setattr(PreparationJob, "_measure", interrupted)
    with session(tmp_path, race_batch=2) as engine:
        with pytest.raises(RuntimeError, match="interrupted batch"):
            engine.prepare(requests())
        assert not engine._cache.records
    assert batches == [(3, 6)]
    attempted.clear()
    batches.clear()
    monkeypatch.setattr(PreparationJob, "_measure", original_measure)
    monkeypatch.setattr(PreparationJob, "_compile", compile_candidate)
    from b12x.preparation import _measurement

    def changed_timings(race, **kwargs):
        yield
        return _measurement.RaceMeasurements(
            tuple(abs(call.output - 12) + 1 for call in race.calls), 0
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", changed_timings)
    snapshots = []
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(requests(), progress=snapshots.append)
        assert result.benchmarked_candidates == 3
        assert result.restored_candidates == 2
        assert result.coverage["race"]["measured_count"] == 5
        assert result.selections["race"].config.width == 4
        assert snapshots[-1].completed_candidates == snapshots[-1].total_candidates == 5
    assert batches == [(6, 12, 24), (12, 48)]
    assert attempted == [6, 12, 24, 48]
    assert 1 not in compiled


def test_completed_shard_restores_before_winner_consolidation(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)

    def requests():
        return tuple(
            replace(
                req := request(
                    name=f"race-{i}",
                    tuning=contract(values=(1, 2, 4, 8)),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
                plan=replace(req.plan, query=Query(i + 3)),
            )
            for i in range(2)
        )

    def advance_to_exchange(engine):
        engine.configure_tuning_shard(0, (0, 1))
        job = engine.begin(requests())
        snapshot = job.advance().ready_cache
        progress = job.advance(cache=(snapshot, snapshot))
        while not progress.ready_tuning:
            progress = job.advance()
        return job, progress

    with session(tmp_path) as engine:
        job, progress = advance_to_exchange(engine)
        contributions = progress.ready_tuning
        assert len(contributions) == 2
        assert not engine._cache.records
        job.close()

    monkeypatch.setattr(
        PreparationJob, "_trial", lambda *args: pytest.fail("completed shard retuned")
    )
    with session(tmp_path) as engine:
        job, progress = advance_to_exchange(engine)
        assert progress.ready_tuning == contributions
        assert progress.measured_candidates == 0
        assert progress.restored_candidates == 4
        progress = job.advance(tuning=contributions)
        while not progress.done:
            progress = job.advance()
        assert len(engine._cache.records) == 2
        assert job.result().restored_candidates == 4


@pytest.mark.parametrize("changed", ("query", "rounds", "samples", "shards"))
def test_race_checkpoint_identity_preserves_workload_and_measurement_contract(
    tmp_path, monkeypatch, changed
):
    _deterministic_timer(monkeypatch)
    measure = PreparationJob._measure

    def crash(job, trials, **kwargs):
        if job._batch_index == 2:
            raise RuntimeError("interrupted batch")
        return (yield from measure(job, trials, **kwargs))

    def req():
        return request(
            name="race",
            tuning=contract(values=(1, 2, 4, 8)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

    monkeypatch.setattr(PreparationJob, "_measure", crash)
    with session(tmp_path, race_batch=1) as engine:
        with pytest.raises(RuntimeError, match="interrupted batch"):
            engine.prepare((req(),))
    monkeypatch.setattr(PreparationJob, "_measure", measure)
    options = (
        {changed: getattr(engine, changed) + 1}
        if changed in ("rounds", "samples")
        else {}
    )
    with session(tmp_path, race_batch=1, **options) as engine:
        request_ = req()
        if changed == "query":
            request_ = replace(request_, plan=replace(request_.plan, query=Query(13)))
        if changed == "shards":
            engine.configure_tuning_shard(0, (0, 1))
            job = engine.begin((request_,))
            snapshot = job.advance().ready_cache
            progress = job.advance(cache=(snapshot, snapshot))
            while not progress.ready_tuning:
                progress = job.advance()
            assert progress.restored_candidates == 0
            job.close()
        else:
            assert engine.prepare((request_,)).restored_candidates == 0


def _cuda_error(monkeypatch, code=720):
    from cutlass.base_dsl import common

    # Construct the actual DSL exception without querying a CUDA context.
    monkeypatch.setattr(
        common,
        "_get_friendly_cuda_error_message",
        lambda code, name: (f"{name} ({code})", "", ""),
    )
    return common.DSLCudaRuntimeError(code, "test CUDA launch error")


def test_rejected_restored_champion_reconsiders_losers_and_retries_after_restart(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    measure = PreparationJob._measure
    error = _cuda_error(monkeypatch)
    attempted, rejected = [], set()

    def interrupt(job, trials, **kwargs):
        if job._batch_index == 2:
            raise RuntimeError("interrupted batch")
        return (yield from measure(job, trials, **kwargs))

    def benchmark(state):
        attempted.append(state.value)

        def run():
            if state.value in rejected:
                raise error
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    def req():
        return request(
            name="race", tuning=contract(values=(1, 2, 4, 8)), benchmark=benchmark
        )

    monkeypatch.setattr(PreparationJob, "_measure", interrupt)
    with session(tmp_path, race_batch=2) as engine:
        with pytest.raises(RuntimeError, match="interrupted batch"):
            engine.prepare((req(),))

    monkeypatch.setattr(PreparationJob, "_measure", measure)
    rejected.add(6)
    attempted.clear()
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((req(),))
        assert result.restored_candidates == 0
        assert result.benchmarked_candidates == 3
        assert result.rejected_candidates == 1
        assert result.coverage["race"]["measured_count"] == 3
        assert result.selections["race"].config.width == 1
        assert not engine._cache.records
    assert attempted == [6, 3, 6, 12, 24]

    rejected.clear()
    attempted.clear()
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare((req(),))
        assert result.restored_candidates == 3
        assert result.benchmarked_candidates == 1
        assert result.rejected_candidates == 0
        assert result.coverage["race"]["measured_count"] == 4
        assert result.selections["race"].config.width == 2
        assert engine._cache.records
    assert attempted == [3, 6]


@pytest.mark.parametrize("rejected", ((3,), (12,), (3, 6)))
def test_unlaunchable_trials_release_scratch_and_race_survivors(
    tmp_path,
    monkeypatch,
    caplog,
    rejected,
):
    batches, events = [], []
    _deterministic_timer(monkeypatch, batches=batches)
    error = _cuda_error(monkeypatch)

    def benchmark(state):
        def run():
            events.append(("run", state.value))
            if state.value in rejected:
                raise error
            return state.value

        return PreparedCall(
            run=run,
            produce=lambda: None,
            restore=lambda: events.append(("restore", state.value)),
            close=lambda: events.append(("close", state.value)),
        )

    with session(tmp_path, race_batch=1) as engine:
        monkeypatch.setattr(engine, "_synchronize", lambda: events.append("sync"))
        result = engine.prepare(
            (request(name="race", tuning=contract(), benchmark=benchmark),)
        )
        survivors = {3, 6, 12} - set(rejected)
        assert result.selections["race"].config.width * 3 in survivors
        assert result.benchmarked_candidates == len(survivors)
        assert result.coverage["race"]["measured_count"] == len(survivors)
        assert all(set(batch) <= survivors for batch in batches)
        # The cache accepts only fully measured races.
        assert not engine._cache.records
    for value in rejected:
        start = events.index(("run", value))
        assert events[start + 1 : start + 4] == [
            "sync",
            ("restore", value),
            ("close", value),
        ]
        assert events.count(("close", value)) == 1
    assert caplog.text.count("Skipping race candidate") == len(rejected)


def test_all_trials_rejected_fail_without_installing_a_default(tmp_path, monkeypatch):
    error = _cuda_error(monkeypatch)
    closed, prepared = [], []

    def benchmark(state):
        def run():
            raise error

        return PreparedCall(run=run, close=lambda: closed.append(state.value))

    req = request(name="race", tuning=contract(), calls=prepared, benchmark=benchmark)
    with session(tmp_path) as engine:
        with pytest.raises(
            RuntimeError, match="no launchable candidates for race: all 3"
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None
        assert not engine._cache.records
    assert closed == [3, 6, 12]
    assert not prepared


@pytest.mark.parametrize(
    "failure", ("cuda", "text", "factory", "restore", "sync", "selected")
)
def test_candidate_recovery_keeps_other_failures_fatal(tmp_path, monkeypatch, failure):
    _deterministic_timer(monkeypatch)
    error = (
        _cuda_error(monkeypatch, 700 if failure == "cuda" else 720)
        if failure != "text"
        else RuntimeError("CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720)")
    )
    attempted = []

    def fail():
        raise error

    def cleanup_failure():
        raise RuntimeError("cleanup failed")

    def benchmark(state):
        attempted.append(state.value)
        if failure == "factory":
            fail()
        return PreparedCall(
            run=(lambda: state.value) if failure == "selected" else fail,
            restore=cleanup_failure if failure == "restore" else None,
        )

    req = request(name="race", tuning=contract(), benchmark=benchmark)
    if failure == "selected":
        req = replace(req, prepare_call=lambda state: PreparedCall(run=fail))
    with session(tmp_path) as engine:
        if failure == "sync":
            monkeypatch.setattr(engine, "_synchronize", cleanup_failure)
        with pytest.raises(
            RuntimeError,
            match="cleanup failed"
            if failure in {"restore", "sync"}
            else "failed to prepare",
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None
    assert attempted == ([3, 6, 12] if failure == "selected" else [3])


def test_rejected_shard_accepts_a_peer_winner_without_claiming_full_measurement(
    tmp_path,
    monkeypatch,
):
    from b12x.preparation import TuningRequirement

    error = _cuda_error(monkeypatch)

    def benchmark(state):
        def run():
            raise error

        return PreparedCall(run=run)

    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        req = request(name="race", tuning=contract(values=(1, 2)), benchmark=benchmark)
        job = engine.begin((req,))
        snapshot = job.advance().ready_cache
        progress = job.advance(cache=(snapshot, snapshot))
        while not progress.ready_tuning:
            progress = job.advance()
        (contribution,) = progress.ready_tuning
        assert contribution.assignment is None and contribution.rejected_count == 1
        winner = TuningRequirement(contribution.key, (0, 1), {"width": 2}, 1.0, 1, 1)
        progress = job.advance(tuning=(winner,))
        while not progress.done:
            progress = job.advance()
        result = job.result()
        assert req.plan.selection.config.width == 2
        assert result.coverage["race"]["measured_count"] == 1
        assert result.benchmarked_candidates == 0
        assert not engine._cache.records


@pytest.mark.parametrize("cached_ranks", ((), (0,), (1,), (0, 1)))
def test_two_ranks_agree_on_cached_choices_and_shard_remaining_races(
    tmp_path,
    monkeypatch,
    cached_ranks,
):
    _deterministic_timer(monkeypatch)
    tuning = contract(values=(1, 2, 4, 8))
    for rank in cached_ranks:
        with session(tmp_path / f"rank-{rank}") as engine:
            engine.prepare(
                (
                    request(
                        name="cached",
                        tuning=tuning,
                        benchmark=lambda state: PreparedCall(
                            run=lambda: state.value, produce=lambda: None
                        ),
                    ),
                )
            )
            # Simulate another completed race choosing a different winner.
            if rank == 1 and len(cached_ranks) == 2:
                key, record = next(iter(engine._cache.records.items()))
                engine._cache.save(
                    key,
                    assignment={"width": 4},
                    config={"width": 4},
                    coverage=record["coverage"],
                    programs=(),
                )
    engines = [session(tmp_path / f"rank-{rank}") for rank in range(2)]
    requests = []
    jobs = []
    for rank, engine in enumerate(engines):
        engine.configure_tuning_shard(rank, (0, 1))
        req = request(
            name="shared",
            tuning=tuning,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value,
                produce=lambda: None,
            ),
        )
        fresh = replace(
            req,
            name="fresh",
            dependencies=("shared",),
            plan=replace(req.plan, query=Query(5)),
        )
        requests.append((req, fresh))
        jobs.append(engine.begin((req, fresh)))

    authorizations = [None, None]
    caches = [None, None]
    progress = [None, None]
    for _ in range(200):
        progress = [
            job.advance(tuning=authorization, cache=cache)
            for job, authorization, cache in zip(
                jobs, authorizations, caches, strict=True
            )
        ]
        authorizations = [None, None]
        caches = [None, None]
        assert not (
            any(state.done for state in progress)
            and any(
                state.ready_cache is not None or state.ready_tuning
                for state in progress
            )
        )
        if all(state.ready_cache is not None for state in progress):
            snapshots = tuple(state.ready_cache for state in progress)
            caches = [snapshots, snapshots]
        if all(state.ready_tuning for state in progress):
            contributions = [item for state in progress for item in state.ready_tuning]
            assert len(contributions) == 2
            assert {item.candidate_index for item in contributions} == {0, 1}
            winner = min(
                contributions,
                key=lambda item: (item.latency_us, item.candidate_index),
            )
            authorizations = [winner, winner]
        if all(state.done for state in progress):
            break
    else:
        pytest.fail("distributed tuning did not complete")

    results = [job.result() for job in jobs]
    try:
        assert [result.benchmarked_candidates for result in results] == (
            [2, 2] if cached_ranks else [4, 4]
        )
        assert [result.selections["shared"].config.width for result in results] == [
            2,
            2,
        ]
        assert [result.selections["shared"].source for result in results] == (
            ["cached"] * 2 if cached_ranks else ["tuned"] * 2
        )
        assert all(result.selections["fresh"].source == "tuned" for result in results)
        assert [result.coverage["shared"]["measured_count"] for result in results] == [
            4,
            4,
        ]
        assert [req[0].plan.selection.config.width for req in requests] == [2, 2]
        # Saving the fresh choice must not restore a conflicting local winner.
        for engine in engines:
            result = engine.prepare((request(name="again", tuning=tuning),))
            assert result.selections["again"].config.width == 2
    finally:
        for engine in engines:
            engine.close()


def test_job_autotune_override_upgrades_live_default_and_reuses_winner(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    calls = []

    def benchmark(state):
        return PreparedCall(
            run=lambda: state.value,
            produce=lambda: None,
        )

    with session(tmp_path) as engine:
        early = request(
            name="early",
            tuning=contract(),
            calls=calls,
            benchmark=benchmark,
        )
        result = engine.prepare((early,), autotune=False)
        assert result.selections["early"].source == "default"
        assert early.plan.selection.source == "default"

        result = engine.prepare((early,))
        assert result.selections["early"].source == "tuned"
        assert result.selections["early"].config.width == 2
        assert early.plan.selection.source == "tuned"

        result = engine.prepare((early,))
        assert result.selections["early"].source == "tuned"

    assert calls == [21, 6]


@pytest.mark.parametrize("effort", ["off", "default"])
@pytest.mark.parametrize("autotune", [True, False])
def test_candidate_memory_envelope_covers_eligible_configs(
    tmp_path, monkeypatch, effort, autotune
):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", effort)
    tuning = contract(default=1, values=(256, 512, 1024))
    plan = Plan(
        contract=tuning,
        query=Query(3),
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="candidate",
                    shape=(config.width,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            )
        ),
        _materialize=lambda selection, device: object(),
    )
    candidate = plan.request(
        name="candidate",
        prepare_call=lambda state: PreparedCall(run=lambda: None),
    )

    with session(tmp_path, autotune=autotune) as engine:
        envelope = engine.candidate_memory_envelope((candidate,))

    assert envelope.scratch[0].shape == ((1,) if effort == "off" else (1024,))
    assert plan.scratch_specs()[0].shape == (1,)


def test_prepared_scratch_reuses_selection_and_preserves_live_residency(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        "b12x.preparation.device.detect_device",
        lambda device=None: DetectedDevice(None, None),
    )
    sized = []

    def memory(config, device):
        state = current_prepared_state()
        sized.append((current_plan(), state))
        return MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="workspace",
                    shape=(config.width,),
                    dtype=torch.uint8,
                    device=torch.device("cpu"),
                ),
            ),
            persistent=(
                PersistentMemory(
                    current_plan(),
                    16,
                    0 if state is None else state.resident,
                ),
            ),
        )

    plan = Plan(
        contract=contract(),
        query=Query(3),
        _compile_jobs=lambda config, device: (),
        _memory_requirements=memory,
        _materialize=lambda selection, device: SimpleNamespace(
            value=selection.config.width * 3,
            resident=8,
        ),
    )
    req = plan.request(
        name="workspace",
        prepare_call=lambda state: PreparedCall(run=lambda: state.value),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    assert plan.scratch_specs()[0].shape == (7,)
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        default_specs = plan.scratch_specs()
        assert default_specs[0].shape == (7,)
        engine.prepare((req,))
        selected_specs = plan.scratch_specs()
        assert selected_specs[0].shape == (2,)
        assert selected_specs is not default_specs
        assert sized[-1] == (plan, plan.prepared.state)
        assert plan.memory_requirements().pending_persistent_nbytes == 8
        plan.prepared.state.resident = 16
        assert plan.memory_requirements().pending_persistent_nbytes == 0
        count = len(sized)
        engine.freeze()
        with engine.capture():
            for _ in range(10):
                assert plan.scratch_specs() is selected_specs
        assert len(sized) == count
    assert plan.scratch_specs()[0].shape == (7,)
    assert plan.memory_requirements().pending_persistent_nbytes == 16
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        assert plan.scratch_specs()[0].shape == (7,)
        assert plan.scratch_specs() is not selected_specs


def test_composite_scratch_retains_all_exact_variants_without_replanning(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        "b12x.preparation.device.detect_device",
        lambda device=None: DetectedDevice(None, None),
    )
    sized = []
    counts = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 4096)

    def child(rows):
        def memory(config, device):
            sized.append(rows)
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="workspace",
                        shape=(rows * config.width,),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            )

        return Plan(
            contract=contract(),
            query=Query(rows),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=memory,
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width * 3
            ),
        )

    children = {rows: child(rows) for rows in counts}
    plan = _CompositePlan(
        component_id="test.arithmetic",
        capacity_metadata={},
        variants=children,
        _assemble=lambda states, device: dict(states),
    )
    req = plan.request(
        name="workspace",
        prepare_calls={
            rows: lambda state: PreparedCall(run=lambda: state.value) for rows in counts
        },
        benchmark_calls={
            rows: lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            )
            for rows in counts
        },
    )
    assert plan.scratch_specs()[0].shape == (4096 * 7,)
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        assert plan.scratch_specs()[0].shape == (4096 * 7,)
        engine.prepare((req,))
        specs = plan.scratch_specs()
        assert specs[0].shape == (4096 * 2,)
        assert tuple(plan.prepared.state) == counts
        assert all(state.value == 6 for state in plan.prepared.state.values())
        count = len(sized)
        engine.freeze()
        with engine.capture():
            for _ in range(80):
                assert plan.scratch_specs() is specs
        assert len(sized) == count
    assert plan.scratch_specs()[0].shape == (4096 * 7,)


def test_failed_prepared_scratch_snapshot_preserves_previous_payload(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    closed = []

    def memory(config, device):
        state = current_prepared_state()
        if state is not None and state.value == 6:
            raise ValueError("selected workspace is invalid")
        return MemoryRequirements()

    plan = replace(declaration(tuning=contract()), _memory_requirements=memory)
    req = plan.request(
        name="workspace",
        prepare_call=lambda state: PreparedCall(
            run=lambda: state.value,
            close=lambda: closed.append(state.value),
        ),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: state.value, produce=lambda: None
        ),
    )
    with session(tmp_path) as engine:
        engine.prepare((req,), autotune=False)
        previous = plan.prepared
        with pytest.raises(ValueError, match="selected workspace is invalid"):
            engine.prepare((req,))
        assert plan.prepared is previous
        assert require_prepared(plan, "test.arithmetic").value == 21
        assert plan.scratch_specs() == ()
        assert closed == [6]
    assert closed == [6, 21]


def test_stop_mid_race_discards_partial_winner_and_restores_trials(
    tmp_path, monkeypatch
):
    calls, restored = [], []
    with session(tmp_path) as engine:
        _deterministic_timer(monkeypatch, stop=engine.cancel_tuning)

        def benchmark(state):
            return PreparedCall(
                run=lambda: state.value,
                produce=lambda: None,
                restore=lambda: restored.append(state.value),
            )

        result = engine.prepare(
            (
                request(
                    name="stopped", tuning=contract(), calls=calls, benchmark=benchmark
                ),
            )
        )
        assert result.selections["stopped"].source == "default"
        assert result.benchmarked_candidates == 0
        assert engine._cache.records == {}
    assert calls == [21]
    assert sorted(restored) == [3, 6, 12]


def test_equal_declarations_enumerate_their_candidates_once(tmp_path, monkeypatch):
    from b12x.preparation.tuning import TuningContract

    enumerated = []
    original = TuningContract.iterate

    def counting(self, configuration):
        enumerated.append(configuration.encoded_query)
        return original(self, configuration)

    monkeypatch.setattr(TuningContract, "iterate", counting)
    _deterministic_timer(monkeypatch)
    tuning = contract()

    def benchmark(state):
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    def duplicate(name, rows):
        plan = Plan(
            contract=tuning,
            query=Query(rows),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width
            ),
        )
        return plan.request(
            name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: None),
            benchmark_call=benchmark,
        )

    with session(tmp_path) as engine:
        result = engine.prepare(
            (
                duplicate("first", 3),
                duplicate("second", 3),
                duplicate("wider", 5),
            )
        )
    assert [query["rows"] for query in enumerated] == [3, 5]
    assert result.coverage["first"]["effective_count"] == 3
    assert result.coverage["second"]["effective_count"] == 3
    assert result.selections["second"].config == result.selections["first"].config


def test_duplicate_choice_dependency_order_still_prepares_both_plans(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    calls = []
    producer = request(name="producer", tuning=contract(), pin=Config(2))

    def benchmark(state):
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    a = request(
        name="a",
        tuning=contract(),
        calls=calls,
        benchmark=benchmark,
        dependencies=("producer",),
    )
    b = request(
        name="b",
        tuning=contract(),
        calls=calls,
        benchmark=benchmark,
        dependencies=("producer",),
    )
    with session(tmp_path) as engine:
        result = engine.prepare((b, a, producer))
        assert result.benchmarked_candidates == 3
        assert a.plan.prepared is not b.plan.prepared
    assert calls == [6, 6]


def test_shared_declarations_alias_one_prepared_state(tmp_path):
    calls, closed = [], []
    a = request(
        name="a", calls=calls, shared=True, close=lambda: closed.append("closed")
    )
    b = request(
        name="b", calls=calls, shared=True, close=lambda: closed.append("closed")
    )
    c = request(name="c", calls=calls, shared=True)
    with session(tmp_path) as engine:
        engine.prepare((a, b))
        assert calls == [6]
        assert a.plan.prepared is b.plan.prepared
        engine.prepare((c,))
        assert calls == [6]
        assert c.plan.prepared is a.plan.prepared
        engine.release(a.plan)
        assert a.plan.prepared is None
        assert b.plan.prepared is not None
        assert closed == []
        engine.release(b.plan)
        engine.release(c.plan)
        assert closed == ["closed"]
    with pytest.raises(ValueError, match="shared plan"):
        with session(tmp_path) as engine:
            engine.prepare(
                (request(name="d", shared=True, dependencies=("e",)), request(name="e"))
            )


def test_composite_prepares_children_and_assembles_their_states(tmp_path):
    assembled = []

    def child(width):
        return Plan(
            contract=contract(),
            query=Query(3),
            override=Config(width),
            _compile_jobs=lambda config, device: (),
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width * 3
            ),
        )

    children = {1: child(1), 2: child(2)}
    root = _CompositePlan(
        component_id="test.arithmetic",
        capacity_metadata={},
        variants=children,
        _assemble=lambda states, device: (
            assembled.append(dict(states)) or SimpleNamespace(states=dict(states))
        ),
    )
    calls = []
    req = root.request(
        name="root",
        prepare_calls={
            count: (lambda state: PreparedCall(run=lambda: calls.append(state.value)))
            for count in (1, 2)
        },
    )
    with session(tmp_path) as engine:
        result = engine.prepare((req,))
        assert result.plans["root"] is root
        assert sorted(calls) == [3, 6]
        state = require_prepared(root, "test.arithmetic")
        assert state.states == {
            1: children[1].prepared.state,
            2: children[2].prepared.state,
        }
        assert root.prepared.variants[2] is children[2]
        assert root.token_counts == (1, 2)
        engine.prepare((req,))
        assert len(assembled) == 1
        engine.release(root)
        assert root.prepared is None and children[1].prepared is None


def test_plan_handles_are_stable_and_resolve_only_live_plans():
    req = request(name="handle")
    handle = req.plan.handle
    assert plan_from_handle(handle) is req.plan
    with pytest.raises(RuntimeError):
        plan_from_handle(handle + 1_000_000)
    del req
    gc.collect()
    with pytest.raises(RuntimeError):
        plan_from_handle(handle)


def test_unprepared_plan_materializes_its_default_with_a_warning_before_freeze_only(
    tmp_path,
    caplog,
):
    from b12x.preparation.session import _warn_unprepared_declaration

    _warn_unprepared_declaration.cache_clear()
    calls = []
    req = request(name="lazy", calls=calls)
    with caplog.at_level("WARNING", logger="b12x"):
        state = require_prepared(req.plan, "test.arithmetic")
    assert state.value == 21
    assert req.plan.selection.source == "default"
    assert calls == []
    messages = [
        r.getMessage()
        for r in caplog.records
        if "not prepared before its first use" in r.getMessage()
    ]
    assert len(messages) == 1 and "test.arithmetic" in messages[0]
    with pytest.raises(ValueError, match="belongs to"):
        require_prepared(req.plan, "test.other")
    other = request(name="later")
    with session(tmp_path) as engine:
        engine.prepare((request(name="ready"),))
        engine.freeze()
        with pytest.raises(RuntimeError, match="frozen"):
            require_prepared(other.plan, "test.arithmetic")


@pytest.mark.parametrize("prime", [True, False])
def test_priming_closures_release_transients_and_restore_before_readiness(
    tmp_path, prime
):
    import weakref

    class Temporary:
        pass

    references, lifetime = [], []

    def factory(state):
        source = Temporary()
        references.append(weakref.ref(source))

        def run():
            assert source is not None
            output = Temporary()
            references.append(weakref.ref(output))
            return output

        return PreparedCall(
            run=run,
            restore=lambda: lifetime.append("restored"),
            close=lambda: lifetime.append("resources closed"),
        )

    req = replace(request(name="temporary"), prepare_call=factory)
    with session(tmp_path, prime=prime) as engine:
        engine.prepare((req,))
        gc.collect()
        assert lifetime == ["restored"]
        assert len(references) == (2 if prime else 1)
        assert all(reference() is None for reference in references)
    assert lifetime == ["restored", "resources closed"]


@pytest.mark.parametrize("autotune", [True, False])
@pytest.mark.parametrize("prime", [True, False])
def test_selected_plan_priming_preserves_binding_and_resource_lifecycle(
    tmp_path, autotune, prime
):
    events = []
    owner = object()

    def materialize(selection, device):
        events.append("materialize")
        return SimpleNamespace(value=selection.config.width)

    def bind(state):
        events.append("bind")
        assert state.value == 2
        if not prime:
            assert engine._job._phase == "materializing"
        return PreparedCall(
            reset=lambda: events.append("reset"),
            produce=lambda: events.append("produce"),
            run=lambda: events.append("run"),
            restore=lambda: events.append("restore"),
            owners=(owner,),
            close=lambda: events.append("close"),
        )

    plan = replace(
        declaration(tuning=contract(default=2, values=(2,))), _materialize=materialize
    )
    req = plan.request(name="resources", prepare_call=bind)
    with session(tmp_path, autotune=autotune, prime=prime) as engine:
        engine.prepare((req,))
        assert events == ["materialize", "bind"] + (
            ["reset", "produce", "run"] if prime else []
        ) + ["restore"]
        assert plan.prepared.owners == (owner,)
        assert require_prepared(plan, "test.arithmetic").value == 2
        engine.prepare((req,))
        assert events.count("bind") == 1
    assert events[-1] == "close" and events.count("close") == 1


def test_skipping_selected_priming_preserves_candidate_execution_and_cached_restart(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    candidates, selected = [], []

    def benchmark(state):
        def run():
            candidates.append(state.value)
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    for cache_only in (False, True):
        req = request(
            name="winner", tuning=contract(), calls=selected, benchmark=benchmark
        )
        with session(tmp_path, prime=False, cache_only=cache_only) as engine:
            result = engine.prepare((req,))
            assert result.selections["winner"].source == (
                "cached" if cache_only else "tuned"
            )
            assert require_prepared(req.plan, "test.arithmetic").value == 6
        assert selected == []
        assert sorted(candidates) == [3, 6, 12]


def test_skipping_priming_preserves_program_checks_and_failure_cleanup(
    tmp_path, monkeypatch
):
    from b12x._lib import compile_plan, compile_pool
    from b12x._lib.compile_plan import ProgramKey, record_program
    from b12x._lib.compile_pool import CompilationPlan, CompileJob
    from b12x.preparation import session as session_module

    events = []
    declared = ProgramKey("cute", "0" * 64, "declared_dep")
    undeclared_triton = ProgramKey("triton", "c" * 64, "route_plan")
    undeclared_cute_named = ProgramKey("cute", "b" * 64, "quant.nvfp4_csf_pair")
    undeclared_cute_unnamed = ProgramKey("cute", "a" * 64, "")

    dep_job = CompileJob.create("test:declared_dep")
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: CompilationPlan(job, (declared,)),
    )
    monkeypatch.setattr(
        compile_pool,
        "describe_compilation",
        lambda job: CompilationPlan(job, (declared,)),
    )
    monkeypatch.setattr(session_module, "compile_in_process", lambda plans: None)
    monkeypatch.setattr(compile_pool, "compile_in_process", lambda plans: None)
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda key: key == declared,
    )
    monkeypatch.setattr(
        compile_plan,
        "compiled_program_available",
        lambda key: key == declared,
    )

    def dep_bind(state):
        record_program(declared)
        return PreparedCall(run=lambda: None)

    def bind(state):
        record_program(declared)
        record_program(undeclared_triton)
        record_program(undeclared_cute_named)
        record_program(undeclared_cute_unnamed)
        return PreparedCall(
            run=lambda: pytest.fail("selected call must not prime"),
            restore=lambda: events.append("restore"),
            close=lambda: events.append("close"),
        )

    dep_base = request(name="dep")
    dep_plan = replace(dep_base.plan, _compile_jobs=lambda config, device: (dep_job,))
    dep_req = replace(dep_base, plan=dep_plan, prepare_call=dep_bind)
    req = replace(
        request(name="undeclared"),
        prepare_call=bind,
        dependencies=("dep",),
    )
    with session(tmp_path, prime=False, compile_workers=0) as engine:
        with pytest.raises(RuntimeError) as exc_info:
            engine.prepare((dep_req, req))
        message = str(exc_info.value)
        expected_details = (
            f"cute:{'a' * 64}, "
            f"cute:quant.nvfp4_csf_pair ({'b' * 64}), "
            f"triton:route_plan ({'c' * 64})"
        )
        assert (
            f"preparation used undeclared programs for undeclared: {expected_details}"
            in message
        )
        assert "declared_dep" not in message
        assert req.plan.prepared is None
        assert events == ["restore", "close"]
    assert events == ["restore", "close"]


def test_prepared_resources_remain_mutable_after_inference_mode_priming(tmp_path):
    observed = {}

    def materialize(selection, device):
        observed["materialize_inference"] = torch.is_inference_mode_enabled()
        return SimpleNamespace(buffer=torch.zeros(1))

    def factory(state):
        observed["factory_inference"] = torch.is_inference_mode_enabled()
        observed["buffer"] = state.buffer

        def produce():
            observed["prime_inference"] = torch.is_inference_mode_enabled()
            state.buffer.fill_(1)

        return PreparedCall(
            run=lambda: state.buffer.add_(1),
            produce=produce,
            owners=(state.buffer,),
        )

    plan = Plan(
        contract=contract(values=(2,)),
        query=Query(3),
        _compile_jobs=lambda config, device: (),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=materialize,
    )
    prepared = plan.request(
        name="inference-profile",
        prepare_call=factory,
    )

    with session(tmp_path) as engine, torch.inference_mode():
        engine.prepare((prepared,))
        assert observed["buffer"].item() == 2

    assert observed == {
        "materialize_inference": False,
        "factory_inference": False,
        "buffer": observed["buffer"],
        "prime_inference": True,
    }
    assert not observed["buffer"].is_inference()
    observed["buffer"].add_(1)
    assert observed["buffer"].item() == 3


@pytest.mark.parametrize("prime", [True, False])
def test_frozen_reuse_primes_independent_benchmark_trial(tmp_path, prime):
    production, trials, closed = [], [], []

    def benchmark(state):
        token = object()
        return PreparedCall(
            run=lambda: trials.append((token, state.value)),
            close=lambda: closed.append(token),
        )

    req = replace(
        request(name="retained", calls=production, benchmark=benchmark),
        retain_benchmark_call=True,
    )
    with session(tmp_path, prime=prime) as engine:
        with engine.prepare((req,)) as first:
            first.benchmark_calls["retained"].invoke()
        assert len(closed) == 1
        engine.freeze()
        with engine.prepare((req,)) as second:
            second.benchmark_calls["retained"].invoke()
            assert production == ([6] if prime else [])
            assert [value for _, value in trials] == [6, 6, 6, 6]
            assert trials[0][0] is not trials[2][0]
            assert len(closed) == 1
        assert len(closed) == 2


def test_frozen_reuse_rejects_changed_declared_device(tmp_path):
    req = request(name="device")
    with session(tmp_path) as engine:
        engine.prepare((req,))
        engine.freeze()
        changed = replace(req, plan=replace(req.plan, _device="cuda:1"))
        with pytest.raises(KernelResolutionFrozenError):
            engine.prepare((changed,))


def test_plan_state_omits_the_prepared_payload(tmp_path):
    """Compiler caches serialize closed-over plans; only the declaration travels."""
    req = request(name="pickled")
    plan = req.plan
    prepared_session = session(tmp_path, autotune=False)
    prepared_session.prepare((req,))
    assert plan.prepared is not None
    state = plan.__getstate__()
    assert state["_prepared"] is None
    copy = object.__new__(type(plan))
    copy.__setstate__(state)
    assert copy.prepared is None
    assert copy.handle == plan.handle
    assert copy.query == plan.query
    assert plan_from_handle(plan.handle) is plan
    assert plan.prepared is not None
    prepared_session.close()


def test_prepare_default_primes_with_the_request_call_and_refuses_after_freeze_or_under_capture(
    tmp_path,
    monkeypatch,
):
    import torch

    from b12x.preparation import prepare_default
    from b12x.preparation import session as session_module

    monkeypatch.setitem(
        session_module._LAZY_SESSIONS, None, session(tmp_path, autotune=False)
    )
    calls = []
    req = request(name="on-demand", tuning=contract(values=(1, 2, 4)), calls=calls)
    prepared = prepare_default(req)
    assert prepared is req.plan.prepared and prepared is not None
    assert calls == [prepared.selection.config.width * 3]
    assert req.plan.selection.source == "default"
    with kernel_resolution_guard("frozen"), pytest.raises(RuntimeError, match="frozen"):
        prepare_default(request(name="late"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="under CUDA graph capture"):
        prepare_default(request(name="captured"))


def test_gpu_steps_share_a_bounded_advance_without_changing_order(
    tmp_path, monkeypatch
):
    from b12x.preparation import session as implementation
    from b12x.preparation.types import PreparationResult

    clock = [implementation.time.monotonic()]
    monkeypatch.setattr(implementation.time, "monotonic", lambda: clock[0])
    seen = []

    def steps():
        for index in range(10):
            seen.append(index)
            clock[0] += 0.03
            yield "gpu"
        return PreparationResult(plans={})

    with session(tmp_path) as engine:
        job = engine.begin(())
        job._steps = steps()
        assert not job.advance().done
        assert seen == list(range(4))
        assert not job.advance().done
        assert seen == list(range(8))
        assert job.advance().done
        assert seen == list(range(10))
        job.result()


def test_tuning_contribution_preserves_rejected_candidate_count():
    from b12x.preparation import TuningRequirement

    winner = TuningRequirement("query", (0, 1), {"width": 2}, 1.0, 0)
    empty = TuningRequirement("query", (0, 1), None, None, None, rejected_count=2)
    consolidated = replace(winner, rejected_count=empty.rejected_count + 1)
    assert winner.rejected_count == 0
    assert consolidated.rejected_count == 3
    assert consolidated.assignment == winner.assignment
    assert consolidated.latency_us == winner.latency_us
    assert consolidated.candidate_index == winner.candidate_index


@pytest.mark.parametrize("count", (-1, True, 1.5, "2"))
def test_tuning_contribution_rejects_invalid_rejection_counts(count):
    from b12x.preparation import TuningRequirement

    with pytest.raises(ValueError, match="rejected candidate count"):
        TuningRequirement("query", (0, 1), None, None, None, rejected_count=count)


@pytest.mark.parametrize("boundary", ("compile", "collective", "tuning", "cache"))
def test_batched_gpu_steps_stop_before_unready_work(tmp_path, boundary):
    from b12x.preparation.types import (
        PreparationResult,
        TuningCacheRequirement,
        TuningRequirement,
    )

    seen = []
    collective = CollectiveRequirement("ready/collective", (0, 1))
    tuning = TuningRequirement("ready/tuning", (0, 1), {"width": 2}, 1.0, 0)
    cache = TuningCacheRequirement((0, 1), {}, {})
    signals = {
        "compile": "compile",
        "collective": collective,
        "tuning": tuning,
        "cache": cache,
    }

    def steps():
        for index in range(2):
            seen.append(index)
            yield "gpu"
        authorization = yield signals[boundary]
        seen.append(authorization)
        yield "gpu"
        return PreparationResult(plans={})

    with session(tmp_path) as engine:
        job = engine.begin(())
        job._steps = steps()
        progress = job.advance()
        assert seen == [0, 1]
        assert not progress.done
        if boundary == "collective":
            assert progress.ready_collectives == (collective,)
            assert job.advance().ready_collectives == (collective,)
            assert seen == [0, 1]
            progress = job.advance(collective_key=collective.key)
        elif boundary == "tuning":
            assert progress.ready_tuning == (tuning,)
            assert job.advance().ready_tuning == (tuning,)
            assert seen == [0, 1]
            progress = job.advance(tuning=tuning)
        elif boundary == "cache":
            assert progress.ready_cache == cache
            assert job.advance().ready_cache == cache
            assert seen == [0, 1]
            progress = job.advance(cache=(cache, cache))
        else:
            assert progress.pending_compilation
            progress = job.advance()
        assert progress.done
        expected = (
            tuning
            if boundary == "tuning"
            else (cache, cache)
            if boundary == "cache"
            else None
        )
        assert seen == [0, 1, expected]
        job.result()


def test_cancelled_cache_agreement_continues_with_required_defaults(tmp_path):
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        req = request(name="cancelled-cache", tuning=contract())
        job = engine.begin((req,))
        assert job.advance().ready_cache is not None
        engine.cancel_tuning()
        progress = job.advance(cache=())
        while not progress.done:
            progress = job.advance()
        assert req.plan.selection.source == "default"
        assert req.plan.selection.config.width == 7
        assert engine._cache.records == {}
        job.result()


def test_closed_trials_release_storage_before_the_next_batch(tmp_path, monkeypatch):
    import weakref
    from b12x.preparation import _measurement

    class TrialStorage:
        pass

    references, alive, allocation_peaks = [], [], []
    _deterministic_timer(monkeypatch)
    prepare = _measurement.prepare_race_steps

    def observe(calls, **kwargs):
        alive.append(sum(reference() is not None for reference in references))
        return (yield from prepare(calls, **kwargs))

    def benchmark(state):
        storage = TrialStorage()
        references.append(weakref.ref(storage))
        allocation_peaks.append(
            sum(reference() is not None for reference in references)
        )

        def run():
            _ = storage
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    monkeypatch.setattr(_measurement, "prepare_race_steps", observe)
    with session(tmp_path, race_batch=2) as engine:
        result = engine.prepare(
            (
                request(
                    name="trial-lifetime",
                    tuning=contract(values=(1, 2, 4, 8, 16, 32)),
                    benchmark=benchmark,
                ),
            )
        )
        assert result.benchmarked_candidates == 6
        assert result.selections["trial-lifetime"].config.width == 2
        assert alive == [2, 3, 3]
        assert allocation_peaks == [1, 2, 2, 3, 2, 3]
        assert all(reference() is None for reference in references)


@pytest.mark.parametrize("shared", [False, True])
def test_fifty_layer_bindings_are_one_preparation_request(
    tmp_path, monkeypatch, shared
):
    from b12x.preparation.tuning import TuningContract

    _deterministic_timer(monkeypatch)
    configured, compiled, primed, closed = [], [], [], []
    configure = TuningContract.configure

    def count_configuration(self, query, **kwargs):
        configured.append(query)
        return configure(self, query, **kwargs)

    monkeypatch.setattr(TuningContract, "configure", count_configuration)
    weights = [index + 1 for index in range(50)]

    def make(index):
        def compile_jobs(config, device):
            compiled.append(config.width)
            return ()

        plan = Plan(
            contract=contract(),
            query=Query(3),
            shared=shared,
            _compile_jobs=compile_jobs,
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=3 * selection.config.width
            ),
        )
        return plan.request(
            name=f"layer.{index}",
            prepare_call=lambda state: PreparedCall(
                run=lambda: primed.append((index, state.value * weights[index])),
                close=lambda: closed.append(index),
            ),
            benchmark_call=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )

    requests = tuple(make(index) for index in range(50))
    progress = []
    with session(tmp_path) as engine:
        result = engine.prepare(requests, progress=progress.append)
        assert len(configured) == 1
        assert sorted(compiled) == [1, 2, 4, 7]
        assert result.benchmarked_candidates == 3 and result.cache_hits == 0
        assert progress[-1].completed_requests == progress[-1].total_requests == 1
        assert len(result.plans) == 50
        assert len(primed) == (1 if shared else 50)
        assert len({id(item.plan.prepared) for item in requests}) == (
            1 if shared else 50
        )
        for index, item in enumerate(requests):
            assert require_prepared(item.plan, "test.arithmetic").value * weights[
                index
            ] == 6 * (index + 1)
        weights[27] = -3
        assert (
            require_prepared(requests[27].plan, "test.arithmetic").value * weights[27]
            == -18
        )
        engine.release(requests[0].plan)
        extra = make(0)
        if shared:
            engine.prepare((extra,))
            assert extra.plan.prepared is requests[1].plan.prepared
            assert len(primed) == 1 and closed == []
        engine.freeze()
        ready = tuple(item for item in requests if item.plan.prepared is not None)
        engine.prepare(ready, progress=progress.append)
        assert progress[-1].total_requests == progress[-1].completed_requests == 1
    assert len(closed) == (1 if shared else 50)


@pytest.mark.parametrize("prime", [True, False])
def test_coalesced_collectives_authorize_each_resource_binding(tmp_path, prime):
    calls, authorizations, progress = [], [], []
    requests = tuple(
        request(
            name=name,
            calls=calls,
            collective=CollectiveRequirement(name, (0, 1)),
        )
        for name in ("first-channel", "second-channel")
    )

    def coordinate(state):
        if not state.ready_collectives:
            return None
        key = state.ready_collectives[0].key
        authorizations.append(key)
        return key

    with session(tmp_path, prime=prime) as engine:
        engine.prepare(requests, coordinator=coordinate, progress=progress.append)
        assert calls == ([6, 6] if prime else [])
        assert authorizations == ["first-channel", "second-channel"]
        assert progress[-1].completed_requests == progress[-1].total_requests == 1
        assert requests[0].plan.prepared is not requests[1].plan.prepared


@pytest.mark.parametrize("dependent", (False, True))
def test_sharded_races_exchange_after_independent_work_and_release_trials(
    tmp_path,
    monkeypatch,
    dependent,
):
    _deterministic_timer(monkeypatch)
    closed = []
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        requests = []
        for i in range(2):
            req = request(
                name=f"query-{i}",
                tuning=contract(values=(1, 2, 4, 8)),
                dependencies=("query-0",) if dependent and i else (),
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value,
                    produce=lambda: None,
                    close=lambda: closed.append(state.value),
                ),
            )
            req = replace(req, plan=replace(req.plan, query=Query(i + 3)))
            requests.append(req)
        job = engine.begin(requests)
        snapshot = job.advance().ready_cache
        job.advance(cache=(snapshot, snapshot))
        exchanges = []
        tuning = None
        for _ in range(100):
            progress = job.advance(tuning=tuning)
            tuning = None
            if progress.ready_tuning:
                exchanges.append(len(progress.ready_tuning))
                assert len(closed) == sum(exchanges) * 2
                assert requests[1].plan.prepared is None
                tuning = progress.ready_tuning
            if progress.done:
                break
        else:
            pytest.fail("sharded job did not finish")
        assert exchanges == ([1, 1] if dependent else [2])
        assert progress.total_candidates == progress.measured_candidates == 4
        assert progress.global_candidate_count == 4
        assert progress.candidate_count == 2
        assert all(req.plan.selection.source == "tuned" for req in requests)
        job.result()


def test_cancelled_pending_races_prepare_defaults_without_caching(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        requests = tuple(
            replace(
                req := request(
                    name=f"query-{i}",
                    tuning=contract(),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value,
                        produce=lambda: None,
                    ),
                ),
                plan=replace(req.plan, query=Query(i + 3)),
            )
            for i in range(2)
        )
        job = engine.begin(requests)
        snapshot = job.advance().ready_cache
        job.advance(cache=(snapshot, snapshot))
        for _ in range(100):
            progress = job.advance()
            if progress.ready_tuning:
                break
        assert len(progress.ready_tuning) == 2
        keys = [item.key for item in progress.ready_tuning]
        with pytest.raises(ValueError, match="consolidation"):
            job.advance(tuning=(progress.ready_tuning[0],))
        assert all(req.plan.prepared is None for req in requests)
        engine.cancel_tuning()
        progress = job.advance(tuning=())
        while not progress.done:
            progress = job.advance()
        assert all(req.plan.selection.source == "default" for req in requests)
        assert all(engine._cache.get(key) is None for key in keys)
        job.result()


def test_fixed_collective_without_dependents_does_not_split_race_results(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    with session(tmp_path) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        races = []
        for i in range(2):
            req = request(
                name=f"race-{i}",
                tuning=contract(),
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value,
                    produce=lambda: None,
                ),
            )
            races.append(replace(req, plan=replace(req.plan, query=Query(i + 3))))
        collective = request(
            name="comm", collective=CollectiveRequirement("comm", (0, 1))
        )
        collective = replace(collective, plan=replace(collective.plan, query=Query(99)))
        job = engine.begin((races[0], collective, races[1]))
        snapshot = job.advance().ready_cache
        job.advance(cache=(snapshot, snapshot))
        tuning = key = None
        boundaries = []
        for _ in range(100):
            progress = job.advance(tuning=tuning, collective_key=key)
            tuning = key = None
            if progress.ready_tuning:
                boundaries.append(("tuning", len(progress.ready_tuning)))
                tuning = progress.ready_tuning
            if progress.ready_collectives:
                boundaries.append(("collective", 1))
                key = progress.ready_collectives[0].key
            if progress.done:
                break
        assert progress.done
        assert boundaries == [("tuning", 2), ("collective", 1)]
        job.result()


def test_candidate_progress_counts_races_and_excludes_fixed_or_cached_choices(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)

    def requests():
        return (
            request(
                name="race",
                tuning=contract(values=(1, 2, 4, 8, 16)),
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
            ),
            request(name="fixed", tuning=contract(values=(1,))),
        )

    for expected in (5, 0):
        snapshots = []
        with session(tmp_path, race_batch=2) as engine:
            result = engine.prepare(requests(), progress=snapshots.append)
        assert snapshots[-1].total_candidates == expected
        assert snapshots[-1].measured_candidates == expected
        assert result.benchmarked_candidates == expected
        assert all(
            p.measured_candidates <= p.total_candidates
            for p in snapshots
            if p.total_candidates is not None
        )


def test_first_use_warnings_group_equal_declarations_without_hiding_other_shapes(
    caplog,
):
    from b12x.preparation.session import _LAZY_SESSIONS, _warn_unprepared_declaration

    _warn_unprepared_declaration.cache_clear()
    plans = [declaration(shared=True) for _ in range(20)]
    plans.append(replace(declaration(shared=True), query=Query(5)))
    try:
        with caplog.at_level("DEBUG", logger="b12x.preparation"):
            states = [require_prepared(plan, "test.arithmetic") for plan in plans]
        assert all(state is states[0] for state in states[:20])
        assert states[-1] is not states[0]
        assert all(plan.prepared is not None for plan in plans)
        messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert len(messages) == 2
        assert "rows=3" in messages[0] and "rows=5" in messages[1]
        details = [
            r.getMessage()
            for r in caplog.records
            if "unprepared plan Query#" in r.getMessage()
        ]
        assert len(details) == 21
    finally:
        # Lazy sessions are keyed by device ordinal: None without CUDA, else the GPU.
        from b12x.preparation.device import detect_device

        session = _LAZY_SESSIONS[detect_device(None).ordinal]
        for plan in plans:
            session.release(plan)
        _warn_unprepared_declaration.cache_clear()


def test_progress_counts_prepared_selection_sources_once_per_shared_group(tmp_path):
    fixed = request(name="fixed", shared=True)
    alias = request(name="alias", shared=True)
    pinned = replace(request(name="pinned"), plan=declaration(pin=Config(9)))

    def finish(engine, requests):
        job = engine.begin(requests)
        try:
            while True:
                progress = job.advance()
                if progress.done:
                    break
            assert (
                sum(dict(progress.selection_counts).values())
                == progress.completed_requests
            )
            job.result().close()
            return dict(progress.selection_counts)
        finally:
            job.close()

    with session(tmp_path) as engine:
        assert finish(engine, (fixed, alias, pinned)) == {"fixed": 1, "override": 1}
        engine.cancel_tuning()
        default = replace(
            request(name="default"), plan=replace(declaration(), query=Query(5))
        )
        assert finish(engine, (fixed, default)) == {"fixed": 1, "default": 1}
        engine.freeze()
        assert finish(engine, (fixed, alias, pinned, default)) == {
            "fixed": 1,
            "override": 1,
            "default": 1,
        }


def test_missing_wo_warning_reports_shape_and_geometry_without_codegen_dump(caplog):
    from b12x.gemm import wo_projection
    from b12x.preparation import FrozenMapping
    from b12x.preparation.session import _prepare_default, _warn_unprepared_declaration
    from unittest.mock import patch

    plan = wo_projection.plan(
        wo_projection.Caps(
            device="cuda:0",
            max_tokens=1797,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
        ),
        invocation=FrozenMapping(
            {
                "operation": "inv_rope",
                "heads_per_group": 8,
                "nope_dim": 448,
                "rope_dim": 64,
                "positions_dtype": "int64",
                "cos_sin_dtype": "bfloat16",
            }
        ),
    )
    _warn_unprepared_declaration.cache_clear()
    try:
        with (
            patch("b12x.preparation.session.prepare_default"),
            caplog.at_level("WARNING"),
        ):
            _prepare_default(plan)
        (message,) = [record.getMessage() for record in caplog.records]
        for detail in (
            "gemm.wo_projection",
            "max_tokens=1797",
            "operation=inv_rope",
            "dtype=bfloat16",
            "groups=2",
            "group_width=4096",
            "rank=1024",
            "hidden=5120",
        ):
            assert detail in message
        assert "codegen" not in message and "positions_dtype" not in message
    finally:
        _warn_unprepared_declaration.cache_clear()


def test_missing_plan_warning_uses_component_query_fields(caplog):
    from dataclasses import dataclass
    from unittest.mock import patch
    from b12x.preparation.session import _prepare_default, _warn_unprepared_declaration

    @dataclass(frozen=True)
    class ShapeQuery:
        image_shape: tuple[int, ...]
        window_width: int
        max_rows: int

    tuning = replace(
        contract(),
        component_id="test.image",
        query_fields=frozenset(ShapeQuery.__dataclass_fields__),
        encode_query=lambda query: vars(query),
    )
    plan = replace(declaration(), contract=tuning, query=ShapeQuery((3, 16, 16), 7, 19))
    _warn_unprepared_declaration.cache_clear()
    try:
        with (
            patch("b12x.preparation.session.prepare_default"),
            caplog.at_level("WARNING"),
        ):
            _prepare_default(plan)
        (message,) = [record.getMessage() for record in caplog.records]
        assert "max_rows=19, image_shape=(3, 16, 16), window_width=7" in message
    finally:
        _warn_unprepared_declaration.cache_clear()


@pytest.mark.parametrize("cache_policy", ["cold", "warm"])
@pytest.mark.parametrize("phase", ["materialize", "prime"])
def test_resource_ineligible_candidate_continues_race(
    tmp_path, monkeypatch, phase, cache_policy
):
    batches, attempted, closed = [], [], []
    _deterministic_timer(monkeypatch, batches=batches)

    def materialize(selection, device):
        value = selection.config.width * 3
        attempted.append(value)
        if phase == "materialize" and value == 6:
            raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")
        return SimpleNamespace(value=value)

    def benchmark(state):
        def run():
            if phase == "prime" and state.value == 6:
                raise CandidateResourceIneligibleError(
                    "measured occupancy cannot fit grid"
                )
            return state.value

        return PreparedCall(run=run, close=lambda: closed.append(state.value))

    req = request(name="resource-race", tuning=contract(), benchmark=benchmark)
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path, race_batch=1, cache_policy=cache_policy) as engine:
        result = engine.prepare((req,))
        assert result.rejected_candidates == 1
        assert result.benchmarked_candidates == 2
        assert result.coverage["resource-race"]["measured_count"] == 2
        assert req.plan.selection.config.width in (1, 4)
        assert all(6 not in batch for batch in batches)
        assert not engine._cache.records
    assert {3, 6, 12} <= set(attempted)
    assert closed.count(6) == (1 if phase == "prime" else 0)


@pytest.mark.parametrize("cache_policy", ["cold", "warm"])
@pytest.mark.parametrize("phase", ["materialize", "prime"])
def test_all_resource_ineligible_candidates_surface_error(
    tmp_path, phase, cache_policy
):
    prepared = []

    def materialize(selection, device):
        if phase == "materialize":
            raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")
        return SimpleNamespace(value=selection.config.width * 3)

    def benchmark(state):
        def run():
            raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")

        return PreparedCall(run=run)

    req = request(
        name="resource-race", tuning=contract(), calls=prepared, benchmark=benchmark
    )
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path, cache_policy=cache_policy) as engine:
        with pytest.raises(
            RuntimeError, match="no launchable candidates for resource-race: all 3"
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None
        assert not engine._cache.records
    assert not prepared


@pytest.mark.parametrize("cache_policy", ["cold", "warm"])
@pytest.mark.parametrize("pinned", [False, True])
def test_resource_ineligible_sole_choice_remains_fatal(tmp_path, pinned, cache_policy):
    def materialize(selection, device):
        raise CandidateResourceIneligibleError("measured occupancy cannot fit grid")

    req = request(
        name="resource-fixed", tuning=contract(), pin=Config(2) if pinned else None
    )
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path, autotune=False, cache_policy=cache_policy) as engine:
        with pytest.raises(
            CandidateResourceIneligibleError, match="measured occupancy"
        ):
            engine.prepare((req,))
        assert req.plan.prepared is None


def test_unrelated_materialization_value_error_remains_fatal(tmp_path, monkeypatch):
    _deterministic_timer(monkeypatch)
    attempted = []

    def materialize(selection, device):
        attempted.append(selection.config.width)
        raise ValueError("unrelated materialization failure")

    req = request(
        name="resource-race",
        tuning=contract(),
        benchmark=lambda state: PreparedCall(run=lambda: None),
    )
    req = replace(req, plan=replace(req.plan, _materialize=materialize))
    with session(tmp_path) as engine:
        with pytest.raises(ValueError, match="unrelated materialization failure"):
            engine.prepare((req,))
    assert attempted == [1]


def test_session_reuses_enumeration_and_described_candidates_across_jobs(
    tmp_path, monkeypatch
):
    from b12x.preparation import session as session_module

    _deterministic_timer(monkeypatch)
    tuning = contract(values=(1, 2, 4))
    iterate_calls = []
    compile_job_calls = []
    describe_calls = []

    real_iterate = type(tuning).iterate
    monkeypatch.setattr(
        type(tuning),
        "iterate",
        lambda self, cfg: (iterate_calls.append(cfg), real_iterate(self, cfg))[1],
    )
    real_describe = session_module.describe_compilation
    monkeypatch.setattr(
        session_module,
        "describe_compilation",
        lambda job: (describe_calls.append(job), real_describe(job))[1],
    )

    def make_req():
        req = request(
            name="op",
            tuning=tuning,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        orig_jobs = req.plan._compile_jobs
        return replace(
            req,
            plan=replace(
                req.plan,
                _compile_jobs=lambda cfg, dev, fn=orig_jobs: (
                    compile_job_calls.append(cfg.width),
                    fn(cfg, dev),
                )[1],
            ),
        )

    with session(tmp_path) as engine:
        first = make_req()
        res1 = engine.prepare((first,))
        assert res1.selections["op"].config.width == 2
        assert len(iterate_calls) == 1
        first_job_calls = len(compile_job_calls)
        first_describe_calls = len(describe_calls)
        assert first_job_calls >= 3
        assert len(engine._enumeration_cache) == 1
        assert len(engine._described_candidates) == 1

        # A fresh unprepared Plan with the same declaration reuses both session caches.
        second = make_req()
        res2 = engine.prepare((second,))
        assert res2.selections["op"].source == "cached"
        assert res2.selections["op"].config.width == 2
        assert len(iterate_calls) == 1
        assert len(compile_job_calls) == first_job_calls
        assert len(describe_calls) == first_describe_calls

    assert engine._enumeration_cache == {}
    assert engine._described_candidates == {}


def test_tuning_cache_digest_sync_skips_full_records_on_match_and_falls_back_on_mismatch(
    tmp_path, monkeypatch
):
    _deterministic_timer(monkeypatch)
    tuning = contract(values=(1, 2, 4))

    # Matching caches across ranks complete sync in a single digest-only round-trip.
    engines = [session(tmp_path / f"same-{rank}") for rank in range(2)]
    try:
        jobs = []
        for rank, engine in enumerate(engines):
            engine.configure_tuning_shard(rank, (0, 1))
            req = request(
                name="op",
                tuning=tuning,
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
            )
            jobs.append(engine.begin((req,)))
        first_progress = [job.advance() for job in jobs]
        snapshots = tuple(state.ready_cache for state in first_progress)
        assert all(snap is not None and snap.digest is not None for snap in snapshots)
        assert all(snap.records.to_dict() == {} for snap in snapshots)
        second_progress = [job.advance(cache=snapshots) for job in jobs]
        assert all(state.ready_cache is None for state in second_progress)
        assert all(engine._tuning_cache_synchronized for engine in engines)
    finally:
        for engine in engines:
            engine.close()

    # Divergent caches fall back to a second TuningCacheRequirement carrying full records.
    with session(tmp_path / "diff-0") as warmup:
        warmup.prepare(
            (
                request(
                    name="op",
                    tuning=tuning,
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
            )
        )
    engines = [session(tmp_path / f"diff-{rank}") for rank in range(2)]
    try:
        jobs = []
        for rank, engine in enumerate(engines):
            engine.configure_tuning_shard(rank, (0, 1))
            req = request(
                name="op",
                tuning=tuning,
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
            )
            jobs.append(engine.begin((req,)))
        p1 = [job.advance() for job in jobs]
        digest_snaps = tuple(state.ready_cache for state in p1)
        assert all(
            snap is not None and snap.digest is not None for snap in digest_snaps
        )
        assert digest_snaps[0].digest != digest_snaps[1].digest

        p2 = [job.advance(cache=digest_snaps) for job in jobs]
        full_snaps = tuple(state.ready_cache for state in p2)
        assert all(snap is not None and snap.digest is None for snap in full_snaps)
        assert len(full_snaps[0].records) == 1
        assert len(full_snaps[1].records) == 0

        p3 = [job.advance(cache=full_snaps) for job in jobs]
        assert all(state.ready_cache is None for state in p3)
        assert all(engine._tuning_cache_synchronized for engine in engines)
        assert engines[1]._cache.get(next(iter(full_snaps[0].records))) is not None
    finally:
        for engine in engines:
            engine.close()


def test_effective_collective_rounds_consistent_across_measurement_collective_ledger_and_session(
    tmp_path, monkeypatch
):
    from b12x.preparation import _collective, _measurement

    assert (
        _measurement.effective_collective_rounds(20)
        == _measurement.COLLECTIVE_MAX_ROUNDS
    )
    assert _measurement.effective_collective_rounds(6) == 6

    _deterministic_timer(monkeypatch)
    monkeypatch.setattr(
        _collective,
        "capture_benchmark_call",
        lambda call, *, repetitions=1: call,
    )
    observed_measure_rounds = []
    real_measure_steps = _measurement.measure_race_steps

    def spy_measure_steps(*args, **kwargs):
        observed_measure_rounds.append(kwargs.get("rounds"))
        return real_measure_steps(*args, **kwargs)

    monkeypatch.setattr(_measurement, "measure_race_steps", spy_measure_steps)

    coll_contract = replace(
        contract(values=(1, 2)),
        collective_signature=lambda query: {"rows": query.rows},
    )
    catalog_rounds = []
    cache_keys = []
    choice_keys = []
    checkpoint_keys = []
    ledger_rounds = []

    for idx, requested_rounds in enumerate((15, 20)):
        plan = declaration(tuning=coll_contract)
        item = plan.request(
            name="comm",
            prepare_call=lambda state: PreparedCall(run=lambda: state.value),
            benchmark_call=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None, capture_safe=False
            ),
            collective=CollectiveRequirement(key="comm-rounds", ranks=(0,)),
        )

        def coordinator(state):
            if state.ready_collective_tuning is not None:
                if state.ready_collective_tuning.step == "catalog":
                    catalog_rounds.append(
                        state.ready_collective_tuning.payload["rounds"]
                    )
                return (state.ready_collective_tuning,)
            if state.ready_collectives:
                return state.ready_collectives[0].key
            return None

        sub_dir = tmp_path / f"run-{idx}"
        with session(sub_dir, rounds=requested_rounds) as engine:
            job = engine.begin((item,))
            orig_select = _collective.select

            def capture_keys(j, ob, sels, orig=orig_select):
                choice_keys.append(j._choice_key(ob, sels))
                result = yield from orig(j, ob, sels)
                cache_keys.append(ob.key)
                checkpoint_keys.append(j._checkpoint_key(ob, 0, 1))
                return result

            monkeypatch.setattr(_collective, "select", capture_keys)
            try:
                progress = job.advance()
                while not progress.done:
                    if progress.ready_collective_tuning is not None:
                        progress = job.advance(collective_tuning=coordinator(progress))
                    elif progress.ready_collectives:
                        progress = job.advance(collective_key=coordinator(progress))
                    else:
                        progress = job.advance()
                job.result()
            finally:
                monkeypatch.setattr(_collective, "select", orig_select)
            records = engine._race_progress_cache().ledger_records()
            ledger_rounds.append(records[-1]["record"]["protocol"]["rounds"])

    assert catalog_rounds == [15, 15]
    assert choice_keys[0] == choice_keys[1]
    assert cache_keys[0] == cache_keys[1]
    assert checkpoint_keys[0] == checkpoint_keys[1]
    assert ledger_rounds == [15, 15]
    assert observed_measure_rounds and all(r == 15 for r in observed_measure_rounds)


def test_multirank_shared_cache_persists_tp_consensus_when_nonleader_finishes_last(
    tmp_path, monkeypatch
):
    from b12x.preparation import _measurement

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    def install_latencies(latency_by_width):
        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            yield
            return _measurement.RaceMeasurements(
                tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    def make_req(name, query_value):
        base = request(
            name=name,
            tuning=contract(default=1, values=(1, 2, 4)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        return replace(base, plan=replace(base.plan, query=Query(query_value)))

    # Case 1: Rank 0 finishes first with width=1, then Rank 2 finishes LAST with
    # a divergent local winner width=4 against the same shared selection JSON.
    # Rank 2 must not clobber Rank 0's persisted selection on disk.
    cache_a = tmp_path / "case_a"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    install_latencies({1: 20.86, 2: 21.70, 4: 21.51})
    with session(cache_a, compile_workers=0) as eng0:
        r0 = make_req("wo_m6", 6)
        res0 = eng0.prepare((r0,))
        assert res0.selections["wo_m6"].config.width == 1
        assert res0.benchmarked_candidates == 3

    monkeypatch.setenv("LOCAL_RANK", "2")
    install_latencies({1: 21.16, 2: 21.70, 4: 20.85})
    with session(cache_a, compile_workers=0) as eng2:
        # Simulate Rank 2 having opened the cache before Rank 0 flushed (cold view).
        eng2._cache.records.clear()
        r2 = make_req("wo_m6", 6)
        res2 = eng2.prepare((r2,))
        assert res2.selections["wo_m6"].config.width == 4
        assert res2.benchmarked_candidates == 3

    # A fresh session reading the shared JSON must load Rank 0's width=1, not Rank 2's width=4.
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_a, compile_workers=0) as verify_eng:
        rv = make_req("wo_m6", 6)
        resv = verify_eng.prepare((rv,))
        assert resv.selections["wo_m6"].source == "cached"
        assert resv.selections["wo_m6"].config.width == 1
        assert resv.benchmarked_candidates == 0

    # Case 2: Rank 2 finishes FIRST with divergent width=4 (writing to disk while
    # absent) and also owns a rank-unique query. Rank 0 flushes an unrelated query
    # mid-session (must not absorb Rank 2's foreign write into its lookup table),
    # then races the shared query to width=1 and overwrites disk with width=1.
    cache_b = tmp_path / "case_b"
    eng0 = session(cache_b, compile_workers=0)
    eng2 = session(cache_b, compile_workers=0)
    try:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
        monkeypatch.setenv("LOCAL_RANK", "2")
        install_latencies({1: 21.16, 2: 21.70, 4: 20.85})
        r2_shared = make_req("wo_m6", 6)
        r2_unique = make_req("rank2_only", 99)
        res2 = eng2.prepare((r2_shared, r2_unique))
        assert res2.selections["wo_m6"].config.width == 4
        assert res2.selections["rank2_only"].config.width == 4

        monkeypatch.setenv("LOCAL_RANK", "0")
        install_latencies({1: 20.86, 2: 21.70, 4: 21.51})
        # Flush an unrelated query first on Rank 0; must not poison Rank 0's view of wo_m6.
        r0_other = make_req("other", 17)
        eng0.prepare((r0_other,))
        r0_shared = make_req("wo_m6", 6)
        res0 = eng0.prepare((r0_shared,))
        assert res0.selections["wo_m6"].source == "tuned"
        assert res0.selections["wo_m6"].config.width == 1
        assert res0.benchmarked_candidates == 3
    finally:
        eng0.close()
        eng2.close()

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_b, compile_workers=0) as verify_eng:
        rv_shared = make_req("wo_m6", 6)
        rv_unique = make_req("rank2_only", 99)
        resv = verify_eng.prepare((rv_shared, rv_unique))
        assert resv.selections["wo_m6"].source == "cached"
        assert resv.selections["wo_m6"].config.width == 1
        assert resv.selections["rank2_only"].source == "cached"
        assert resv.selections["rank2_only"].config.width == 4
        assert resv.benchmarked_candidates == 0

    # Case 3: Non-rank-0 cohort (Ranks 1 & 2) where Rank 2 finished first with
    # divergent width=4 and TP consensus reconciles Rank 2 to width=1 via
    # selected_configs (changed-payload path). Shared disk JSON must persist width=1.
    cache_c = tmp_path / "case_c"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    install_latencies({1: 21.16, 2: 21.70, 4: 20.85})
    with session(cache_c, compile_workers=0) as eng2:
        r2 = make_req("cohort_op", 7)
        res2 = eng2.prepare((r2,))
        assert res2.selections["cohort_op"].config.width == 4
        # Reconcile Rank 2 to TP-consensus Config(1).
        reconciled = eng2.prepare(
            (r2,),
            autotune=True,
            selected_configs={r2.plan: Config(1)},
        )
        assert reconciled.selections["cohort_op"].config.width == 1
        assert reconciled.benchmarked_candidates == 0

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_c, compile_workers=0) as verify_eng:
        rv = make_req("cohort_op", 7)
        resv = verify_eng.prepare((rv,))
        assert resv.selections["cohort_op"].source == "cached"
        assert resv.selections["cohort_op"].config.width == 1
        assert resv.benchmarked_candidates == 0

    # Case 4: Same-payload post-consensus selected_configs overwrites a stale
    # non-leader on-disk record without re-benchmarking.
    cache_d = tmp_path / "case_d"
    eng1 = session(cache_d, compile_workers=0)
    eng2 = session(cache_d, compile_workers=0)
    try:
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
        monkeypatch.setenv("LOCAL_RANK", "2")
        install_latencies({1: 21.16, 2: 21.70, 4: 20.85})
        r2 = make_req("same_payload_op", 8)
        res2 = eng2.prepare((r2,))
        assert res2.selections["same_payload_op"].config.width == 4

        monkeypatch.setenv("LOCAL_RANK", "1")
        install_latencies({1: 20.86, 2: 21.70, 4: 21.51})
        r1 = make_req("same_payload_op", 8)
        res1 = eng1.prepare((r1,))
        assert res1.selections["same_payload_op"].config.width == 1
        # Rank 1's unsharded non-leader save did not overwrite Rank 2's disk record yet;
        # confirming Rank 1's own Config(1) via selected_configs must overwrite disk.
        reconciled1 = eng1.prepare(
            (r1,),
            autotune=True,
            selected_configs={r1.plan: Config(1)},
        )
        assert reconciled1.selections["same_payload_op"].config.width == 1
        assert reconciled1.benchmarked_candidates == 0
    finally:
        eng1.close()
        eng2.close()

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_d, compile_workers=0) as verify_eng:
        rv = make_req("same_payload_op", 8)
        resv = verify_eng.prepare((rv,))
        assert resv.selections["same_payload_op"].source == "cached"
        assert resv.selections["same_payload_op"].config.width == 1
        assert resv.benchmarked_candidates == 0

    # Case 5: Unsharded multi-rank RaceCache checkpoint keys include process_rank
    # so concurrent ranks do not collide on progress checkpoints.
    cache_e = tmp_path / "case_e"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    with session(cache_e, compile_workers=0) as eng_ck:
        req_ck = make_req("ck_op", 11)
        job_ck = eng_ck.begin((req_ck,))
        ob_ck = SimpleNamespace(key="shared_race_key", request=req_ck)
        monkeypatch.setenv("LOCAL_RANK", "0")
        ck0 = job_ck._checkpoint_key(ob_ck, 0, 1)
        monkeypatch.setenv("LOCAL_RANK", "2")
        ck2 = job_ck._checkpoint_key(ob_ck, 0, 1)
        assert ck0 != ck2
        # Sharded races (rank_count > 1) stay keyed by shard_index without process_rank.
        monkeypatch.setenv("LOCAL_RANK", "0")
        ck_sharded0 = job_ck._checkpoint_key(ob_ck, 0, 4)
        monkeypatch.setenv("LOCAL_RANK", "2")
        ck_sharded2 = job_ck._checkpoint_key(ob_ck, 0, 4)
        assert ck_sharded0 == ck_sharded2


def test_selected_configs_dependent_requests_recompute_dependency_cache_key(
    tmp_path, monkeypatch
):
    """Post-consensus selected_configs for dependent requests writes under the post-consensus dependency key."""
    from b12x.preparation import _measurement

    def install_latencies(latency_by_width):
        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            yield
            return _measurement.RaceMeasurements(
                tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    def make_pair(query_a, query_b):
        base_a = request(
            name="req_a",
            tuning=contract(default=1, values=(1, 2, 4)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        req_a = replace(base_a, plan=replace(base_a.plan, query=Query(query_a)))
        base_b = request(
            name="req_b",
            tuning=contract(default=1, values=(1, 2, 4)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
            dependencies=("req_a",),
        )
        req_b = replace(base_b, plan=replace(base_b.plan, query=Query(query_b)))
        return req_a, req_b

    # Case 1: Both req_a and dependent req_b change config under selected_configs.
    # The pre-consensus key K(B | A=4) must keep width=4, and K(B | A=1) must
    # receive width=2 so a subsequent cold start hits cache for both requests.
    cache_changed = tmp_path / "dep_changed"
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    install_latencies({1: 25.0, 2: 24.0, 4: 20.0})
    with session(cache_changed, compile_workers=0) as eng:
        req_a, req_b = make_pair(6, 7)
        initial = eng.prepare((req_a, req_b))
        assert initial.selections["req_a"].config.width == 4
        assert initial.selections["req_b"].config.width == 4
        pre_records = dict(eng._cache.records)
        assert len(pre_records) == 2

        # Exercise the uncached plan.contract.iterate(configuration) path in
        # _resolve_selected_assignment as well as dependency key recomputation.
        eng._enumeration_cache.clear()
        reconciled = eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(1), req_b.plan: Config(2)},
        )
        assert reconciled.selections["req_a"].config.width == 1
        assert reconciled.selections["req_b"].config.width == 2
        assert reconciled.benchmarked_candidates == 0
        post_records, _, _ = eng._cache._read_disk()
        # K(A) was overwritten in place (4 -> 1), K(B | A=4) stayed untouched (width=4),
        # and K(B | A=1) was added with width=2.
        assert len(post_records) == 3
        old_b_keys = [
            key
            for key, rec in pre_records.items()
            if post_records[key]["assignment"]["width"] == 4
        ]
        assert len(old_b_keys) == 1
        new_b_keys = set(post_records) - set(pre_records)
        assert len(new_b_keys) == 1
        assert post_records[next(iter(new_b_keys))]["assignment"]["width"] == 2

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_changed, compile_workers=0) as verify_eng:
        fresh_a, fresh_b = make_pair(6, 7)
        reloaded = verify_eng.prepare((fresh_a, fresh_b))
        assert reloaded.selections["req_a"].source == "cached"
        assert reloaded.selections["req_a"].config.width == 1
        assert reloaded.selections["req_b"].source == "cached"
        assert reloaded.selections["req_b"].config.width == 2
        assert reloaded.benchmarked_candidates == 0

    # Case 2: Dependency req_a changes (4 -> 1) while dependent req_b keeps the
    # same payload (4 -> 4). K(B | A=1) must be persisted without poisoning K(B | A=4).
    cache_same_b = tmp_path / "dep_same_b"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    install_latencies({1: 25.0, 2: 24.0, 4: 20.0})
    with session(cache_same_b, compile_workers=0) as eng:
        req_a, req_b = make_pair(8, 9)
        initial = eng.prepare((req_a, req_b))
        assert initial.selections["req_a"].config.width == 4
        assert initial.selections["req_b"].config.width == 4
        pre_keys = set(eng._cache.records)

        reconciled = eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(1), req_b.plan: Config(4)},
        )
        assert reconciled.selections["req_a"].config.width == 1
        assert reconciled.selections["req_b"].config.width == 4
        assert reconciled.benchmarked_candidates == 0
        post_records, _, _ = eng._cache._read_disk()
        assert len(post_records) == 3
        assert len(set(post_records) - pre_keys) == 1

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_same_b, compile_workers=0) as verify_eng:
        fresh_a, fresh_b = make_pair(8, 9)
        reloaded = verify_eng.prepare((fresh_a, fresh_b))
        assert reloaded.selections["req_a"].source == "cached"
        assert reloaded.selections["req_a"].config.width == 1
        assert reloaded.selections["req_b"].source == "cached"
        assert reloaded.selections["req_b"].config.width == 4
        assert reloaded.benchmarked_candidates == 0

    # Case 3: Dependency req_a is unchanged (4 -> 4) while dependent req_b is
    # reconciled (4 -> 2). K(B | A=4) must overwrite cleanly to width=2.
    cache_unchanged_a = tmp_path / "dep_unchanged_a"
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "2")
    install_latencies({1: 25.0, 2: 24.0, 4: 20.0})
    with session(cache_unchanged_a, compile_workers=0) as eng:
        req_a, req_b = make_pair(10, 11)
        eng.prepare((req_a, req_b))
        reconciled = eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(4), req_b.plan: Config(2)},
        )
        assert reconciled.selections["req_b"].config.width == 2

    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with session(cache_unchanged_a, compile_workers=0) as verify_eng:
        fresh_a, fresh_b = make_pair(10, 11)
        reloaded = verify_eng.prepare((fresh_a, fresh_b))
        assert reloaded.selections["req_a"].source == "cached"
        assert reloaded.selections["req_a"].config.width == 4
        assert reloaded.selections["req_b"].source == "cached"
        assert reloaded.selections["req_b"].config.width == 2
        assert reloaded.benchmarked_candidates == 0


def test_distributed_rank_info_prefers_global_rank_and_honors_singleton_shard(
    tmp_path, monkeypatch
):
    """Global RANK/WORLD_SIZE takes precedence over node-local vars, and singleton non-zero tuning shards isolate rank."""
    from b12x.preparation import _measurement
    from b12x.preparation.session import _distributed_rank_info

    def install_latencies(latency_by_width):
        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            yield
            return _measurement.RaceMeasurements(
                tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    def make_req(name, query_value):
        base = request(
            name=name,
            tuning=contract(default=1, values=(1, 2, 4)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        return replace(base, plan=replace(base.plan, query=Query(query_value)))

    # Multi-node launch: both nodes have LOCAL_RANK=0, LOCAL_WORLD_SIZE=4, while
    # global RANK distinguishes node 0 (RANK=0) from node 1 (RANK=4).
    cache_multinode = tmp_path / "multinode"
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")

    monkeypatch.setenv("RANK", "0")
    install_latencies({1: 20.0, 2: 22.0, 4: 24.0})
    with session(cache_multinode, compile_workers=0) as node0:
        assert _distributed_rank_info(node0) == (0, 8)
        req0 = make_req("op", 12)
        job0 = node0.begin((req0,))
        ob0 = SimpleNamespace(key="shared_key", request=req0)
        ck_node0 = job0._checkpoint_key(ob0, 0, 1)
        job0.close()
        res0 = node0.prepare((req0,))
        assert res0.selections["op"].config.width == 1

    monkeypatch.setenv("RANK", "4")
    install_latencies({1: 24.0, 2: 22.0, 4: 20.0})
    with session(cache_multinode, compile_workers=0) as node1:
        assert _distributed_rank_info(node1) == (4, 8)
        req1 = make_req("op", 12)
        job1 = node1.begin((req1,))
        ob1 = SimpleNamespace(key="shared_key", request=req1)
        ck_node1 = job1._checkpoint_key(ob1, 0, 1)
        job1.close()
        assert ck_node0 != ck_node1
        node1._cache.records.clear()
        res1 = node1.prepare((req1,))
        assert res1.selections["op"].config.width == 4

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    with session(cache_multinode, compile_workers=0) as verify_eng:
        rv = make_req("op", 12)
        resv = verify_eng.prepare((rv,))
        assert resv.selections["op"].source == "cached"
        assert resv.selections["op"].config.width == 1

    # Explicit singleton non-zero configure_tuning_shard(rank=2, ranks=(2,)) without
    # env vars or torch.distributed must not clobber rank 0 or share its checkpoint key.
    cache_singleton = tmp_path / "singleton"
    install_latencies({1: 20.0, 2: 22.0, 4: 24.0})
    with session(cache_singleton, compile_workers=0) as eng0:
        eng0.configure_tuning_shard(rank=0, ranks=(0,))
        assert _distributed_rank_info(eng0) == (0, 1)
        req0 = make_req("op", 13)
        job0 = eng0.begin((req0,))
        ck0 = job0._checkpoint_key(SimpleNamespace(key="k", request=req0), 0, 1)
        job0.close()
        assert eng0.prepare((req0,)).selections["op"].config.width == 1

    install_latencies({1: 24.0, 2: 22.0, 4: 20.0})
    with session(cache_singleton, compile_workers=0) as eng2:
        eng2.configure_tuning_shard(rank=2, ranks=(2,))
        assert _distributed_rank_info(eng2) == (2, 3)
        req2 = make_req("op", 13)
        job2 = eng2.begin((req2,))
        ck2 = job2._checkpoint_key(SimpleNamespace(key="k", request=req2), 0, 1)
        job2.close()
        assert ck0 != ck2
        eng2._cache.records.clear()
        assert eng2.prepare((req2,)).selections["op"].config.width == 4

    with session(cache_singleton, compile_workers=0) as verify_eng:
        rv = make_req("op", 13)
        resv = verify_eng.prepare((rv,))
        assert resv.selections["op"].source == "cached"
        assert resv.selections["op"].config.width == 1


def test_cache_only_session_does_not_mutate_disk_on_selected_configs(
    tmp_path, monkeypatch
):
    """cache_only=True sessions must never write to SelectionCache on selected_configs."""
    from b12x.preparation import _measurement

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def measure(race, **kwargs):
        yield
        latency_by_width = {1: 25.0, 2: 24.0, 4: 20.0}
        return _measurement.RaceMeasurements(
            tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
            0,
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    def make_req():
        base = request(
            name="cache_only_op",
            tuning=contract(default=1, values=(1, 2, 4)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        return replace(base, plan=replace(base.plan, query=Query(14)))

    # Seed disk cache with width=4.
    with session(tmp_path, compile_workers=0) as seed_eng:
        seed_req = make_req()
        assert (
            seed_eng.prepare((seed_req,)).selections["cache_only_op"].config.width == 4
        )
        cache_path = seed_eng._cache.path
        before_stat = cache_path.stat()
        before_bytes = cache_path.read_bytes()

    # Changed-payload selected_configs inside cache_only=True must not mutate disk.
    with session(tmp_path, compile_workers=0, cache_only=True) as ro_changed:
        req_c = make_req()
        hit = ro_changed.prepare((req_c,))
        assert hit.selections["cache_only_op"].source == "cached"
        assert hit.selections["cache_only_op"].config.width == 4
        overridden = ro_changed.prepare(
            (req_c,),
            autotune=True,
            selected_configs={req_c.plan: Config(1)},
        )
        assert overridden.selections["cache_only_op"].config.width == 1
        assert overridden.selections["cache_only_op"].source == "override"

    after_changed_stat = cache_path.stat()
    assert (after_changed_stat.st_ino, after_changed_stat.st_mtime_ns) == (
        before_stat.st_ino,
        before_stat.st_mtime_ns,
    )
    assert cache_path.read_bytes() == before_bytes

    # Same-payload selected_configs inside cache_only=True must also leave disk untouched.
    with session(tmp_path, compile_workers=0, cache_only=True) as ro_same:
        req_s = make_req()
        ro_same.prepare((req_s,))
        reconfirmed = ro_same.prepare(
            (req_s,),
            autotune=True,
            selected_configs={req_s.plan: Config(4)},
        )
        assert reconfirmed.selections["cache_only_op"].config.width == 4

    after_same_stat = cache_path.stat()
    assert (after_same_stat.st_ino, after_same_stat.st_mtime_ns) == (
        before_stat.st_ino,
        before_stat.st_mtime_ns,
    )
    assert cache_path.read_bytes() == before_bytes

    with session(tmp_path, compile_workers=0) as verify_eng:
        rv = make_req()
        reloaded = verify_eng.prepare((rv,))
        assert reloaded.selections["cache_only_op"].source == "cached"
        assert reloaded.selections["cache_only_op"].config.width == 4


def test_selected_configs_dependent_compile_jobs_refresh_program_identity(
    tmp_path, monkeypatch
):
    """Dependent plans whose _compile_jobs read upstream prepared state refresh candidate_program_identity."""
    import hashlib

    from b12x._lib import compile_plan, compile_pool
    from b12x._lib.compile_plan import ProgramKey, record_program
    from b12x._lib.compile_pool import CompilationPlan, CompileJob
    from b12x.preparation import _measurement, session as session_module

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)

    def program_for(tag: str) -> ProgramKey:
        return ProgramKey("cute", hashlib.sha256(tag.encode()).hexdigest(), tag)

    compiled_programs: set[ProgramKey] = set()

    def fake_describe(job):
        return CompilationPlan(job, (program_for(job.factory),))

    def fake_compile(plans):
        for item in plans:
            compiled_programs.update(item.programs)

    monkeypatch.setattr(session_module, "describe_compilation", fake_describe)
    monkeypatch.setattr(compile_pool, "describe_compilation", fake_describe)
    monkeypatch.setattr(session_module, "compile_in_process", fake_compile)
    monkeypatch.setattr(compile_pool, "compile_in_process", fake_compile)
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda key: key in compiled_programs,
    )
    monkeypatch.setattr(
        compile_plan,
        "compiled_program_available",
        lambda key: key in compiled_programs,
    )

    def install_latencies(latency_by_width):
        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            yield
            return _measurement.RaceMeasurements(
                tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    def make_state_dependent_pair(
        query_a, query_b, *, scratch_bytes_by_width=None, compile_calls=None
    ):
        plan_a = Plan(
            contract=contract(default=1, values=(1, 2, 4)),
            query=Query(query_a),
            _compile_jobs=lambda config, device: (
                CompileJob.create(f"test:scale_w{config.width}"),
            ),
            _memory_requirements=lambda config, device: MemoryRequirements(),
            _materialize=lambda selection, device: SimpleNamespace(
                value=selection.config.width * 3,
                scale_tag=f"scale_w{selection.config.width}",
            ),
        )

        def bind_a(state):
            record_program(program_for(f"test:{state.scale_tag}"))
            return PreparedCall(
                run=lambda: state.value,
                produce=lambda: None,
                output=state.value,
            )

        req_a = plan_a.request(
            name="scale_expansion",
            prepare_call=bind_a,
            benchmark_call=bind_a,
        )

        def b_compile_jobs(config, device):
            if compile_calls is not None:
                compile_calls.append(config.width)
            dep_tag = (
                plan_a.prepared.state.scale_tag
                if plan_a.prepared is not None
                else "unprepared"
            )
            return (CompileJob.create(f"test:moe_w{config.width}_dep_{dep_tag}"),)

        def b_memory(config, device):
            if scratch_bytes_by_width is None:
                return MemoryRequirements()
            return MemoryRequirements(
                scratch=(
                    ScratchBufferSpec(
                        name="moe_scratch",
                        shape=(scratch_bytes_by_width[config.width],),
                        dtype=torch.uint8,
                        device=torch.device("cpu"),
                    ),
                )
            )

        def b_materialize(selection, device):
            dep_state = plan_a.prepared.state
            return SimpleNamespace(
                value=selection.config.width * 3,
                dep_tag=dep_state.scale_tag,
                program_tag=f"test:moe_w{selection.config.width}_dep_{dep_state.scale_tag}",
            )

        def bind_b(state):
            record_program(program_for(state.program_tag))
            return PreparedCall(
                run=lambda: state.value,
                produce=lambda: None,
                output=state.value,
            )

        plan_b = Plan(
            contract=contract(default=1, values=(1, 2, 4)),
            query=Query(query_b),
            _compile_jobs=b_compile_jobs,
            _memory_requirements=b_memory,
            _materialize=b_materialize,
        )
        req_b = plan_b.request(
            name="fused_moe",
            prepare_call=bind_b,
            benchmark_call=bind_b,
            dependencies=("scale_expansion",),
        )
        return req_a, req_b

    # Case 1: Both scale_expansion (4 -> 1) and fused_moe (4 -> 2) change config
    # under selected_configs; fused_moe._compile_jobs depends on scale_expansion.prepared.state.
    cache_changed = tmp_path / "dep_state_changed"
    install_latencies({1: 25.0, 2: 24.0, 4: 20.0})
    with session(cache_changed, compile_workers=0) as eng:
        req_a, req_b = make_state_dependent_pair(21, 22)
        initial = eng.prepare((req_a, req_b))
        assert initial.selections["scale_expansion"].config.width == 4
        assert initial.selections["fused_moe"].config.width == 4
        old_identity = req_b.plan.prepared.cache_candidate_program_identity
        assert old_identity is not None

        eng._enumeration_cache.clear()
        reconciled = eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(1), req_b.plan: Config(2)},
        )
        assert reconciled.selections["scale_expansion"].config.width == 1
        assert reconciled.selections["fused_moe"].config.width == 2
        assert reconciled.benchmarked_candidates == 0
        assert req_b.plan.prepared.state.dep_tag == "scale_w1"
        assert req_b.plan.prepared.cache_candidate_program_identity != old_identity

    for cache_only in (False, True):
        with session(cache_changed, compile_workers=0, cache_only=cache_only) as verify:
            fresh_a, fresh_b = make_state_dependent_pair(21, 22)
            reloaded = verify.prepare((fresh_a, fresh_b))
            assert reloaded.selections["scale_expansion"].source == "cached"
            assert reloaded.selections["scale_expansion"].config.width == 1
            assert reloaded.selections["fused_moe"].source == "cached"
            assert reloaded.selections["fused_moe"].config.width == 2
            assert reloaded.benchmarked_candidates == 0
            assert fresh_b.plan.prepared.state.dep_tag == "scale_w1"

    # Case 2: Upstream scale_expansion changes (4 -> 1) while fused_moe keeps the
    # same config payload (4 -> 4). Candidate discovery, compiled programs, and
    # prepared state must all refresh to scale_w1 so cache_only=True reload succeeds.
    cache_same = tmp_path / "dep_state_same_payload"
    install_latencies({1: 25.0, 2: 24.0, 4: 20.0})
    with session(cache_same, compile_workers=0) as eng:
        req_a, req_b = make_state_dependent_pair(23, 24)
        initial = eng.prepare((req_a, req_b))
        assert initial.selections["scale_expansion"].config.width == 4
        assert initial.selections["fused_moe"].config.width == 4
        old_identity = req_b.plan.prepared.cache_candidate_program_identity
        pre_keys = set(eng._cache.records)

        reconciled = eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(1), req_b.plan: Config(4)},
        )
        assert reconciled.selections["scale_expansion"].config.width == 1
        assert reconciled.selections["fused_moe"].config.width == 4
        assert reconciled.benchmarked_candidates == 0
        assert req_b.plan.prepared.state.dep_tag == "scale_w1"
        assert req_b.plan.prepared.cache_candidate_program_identity != old_identity
        expected_prog = program_for("test:moe_w4_dep_scale_w1")
        assert expected_prog in compiled_programs
        post_records, _, _ = eng._cache._read_disk()
        new_keys = set(post_records) - pre_keys
        assert len(new_keys) == 1
        assert post_records[next(iter(new_keys))]["programs"] == [
            [expected_prog.dialect, expected_prog.key]
        ]

    for cache_only in (False, True):
        with session(cache_same, compile_workers=0, cache_only=cache_only) as verify:
            fresh_a, fresh_b = make_state_dependent_pair(23, 24)
            reloaded = verify.prepare((fresh_a, fresh_b))
            assert reloaded.selections["scale_expansion"].source == "cached"
            assert reloaded.selections["scale_expansion"].config.width == 1
            assert reloaded.selections["fused_moe"].source == "cached"
            assert reloaded.selections["fused_moe"].config.width == 4
            assert reloaded.benchmarked_candidates == 0
            assert fresh_b.plan.prepared.state.dep_tag == "scale_w1"

    # Case 3: Unchanged upstream dependency preserves the O(1) fast path without
    # re-running full candidate discovery.
    cache_fast = tmp_path / "dep_state_unchanged_fast_path"
    compile_calls: list[int] = []
    with session(cache_fast, compile_workers=0) as eng:
        req_a, req_b = make_state_dependent_pair(25, 26, compile_calls=compile_calls)
        eng.prepare((req_a, req_b))
        compile_calls.clear()
        eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(4), req_b.plan: Config(4)},
        )
        assert compile_calls == []
        eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(4), req_b.plan: Config(2)},
        )
        assert compile_calls == [2]

    # Case 4: Session scratch_limit filtering applies consistently during
    # post-consensus dependency discovery refresh so cache_only=True reload hits.
    cache_scratch = tmp_path / "dep_state_scratch_limit"
    scratch_map = {1: 256, 2: 256, 4: 4096}
    install_latencies({1: 25.0, 2: 20.0, 4: 10.0})
    with session(cache_scratch, compile_workers=0) as eng:
        eng.configure_scratch_limit(512)
        req_a, req_b = make_state_dependent_pair(
            27, 28, scratch_bytes_by_width=scratch_map
        )
        initial = eng.prepare((req_a, req_b))
        assert initial.selections["scale_expansion"].config.width == 4
        assert initial.selections["fused_moe"].config.width == 2

        reconciled = eng.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(1), req_b.plan: Config(1)},
        )
        assert reconciled.selections["scale_expansion"].config.width == 1
        assert reconciled.selections["fused_moe"].config.width == 1
        assert reconciled.benchmarked_candidates == 0

    with session(cache_scratch, compile_workers=0, cache_only=True) as verify:
        verify.configure_scratch_limit(512)
        fresh_a, fresh_b = make_state_dependent_pair(
            27, 28, scratch_bytes_by_width=scratch_map
        )
        reloaded = verify.prepare((fresh_a, fresh_b))
        assert reloaded.selections["scale_expansion"].source == "cached"
        assert reloaded.selections["scale_expansion"].config.width == 1
        assert reloaded.selections["fused_moe"].source == "cached"
        assert reloaded.selections["fused_moe"].config.width == 1
        assert reloaded.benchmarked_candidates == 0
        assert fresh_b.plan.prepared.state.dep_tag == "scale_w1"


def test_small_m_candidate_score_blocks_noise_tie_and_keeps_genuine_win(
    tmp_path, monkeypatch
):
    from b12x.preparation import _measurement

    def score_split_k(_query, _device, config, latency_us):
        # Penalize width > 1 (representing split_k > 1) by max(2.0 us, 5%).
        if config.width > 1:
            return float(latency_us) + max(2.0, 0.05 * float(latency_us))
        return float(latency_us)

    def score_split_k_alt(_query, _device, config, latency_us):
        if config.width > 1:
            return float(latency_us) + max(1.0, 0.05 * float(latency_us))
        return float(latency_us)

    def install_latencies(latency_by_width):
        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            yield
            return _measurement.RaceMeasurements(
                tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    base_contract = contract(default=1, values=(1, 2, 4))
    scored_contract = replace(base_contract, candidate_score_us=score_split_k)
    alt_scored_contract = replace(base_contract, candidate_score_us=score_split_k_alt)
    # TuningContract.source_fingerprint tracks candidate_score_us changes.
    assert base_contract.source_fingerprint != scored_contract.source_fingerprint
    assert scored_contract.source_fingerprint != alt_scored_contract.source_fingerprint

    # 1. A 0.01 us noise win for width=4 (20.85 us vs 20.86 us) must NOT beat width=1,
    #    while ledger_v1 records unmodified raw measured latencies.
    install_latencies({1: 20.86, 2: 21.70, 4: 20.85})
    with session(tmp_path / "noise_tie", compile_workers=0) as engine:
        req = request(
            name="noise_tie",
            tuning=scored_contract,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        result = engine.prepare((req,))
        assert result.selections["noise_tie"].config.width == 1
        ledger_rows = engine._race_progress_cache().ledger_records()
        assert ledger_rows
        batch_measurements = ledger_rows[-1]["record"]["batches"][0]["latencies_us"]
        assert sorted(batch_measurements) == pytest.approx([20.85, 20.86, 21.70])

    # 2. A genuine >2 us / >10% win for width=4 (15.0 us vs 20.86 us) must STILL win.
    install_latencies({1: 20.86, 2: 19.50, 4: 15.00})
    with session(tmp_path / "genuine_win", compile_workers=0) as engine:
        req = request(
            name="genuine_win",
            tuning=scored_contract,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        result = engine.prepare((req,))
        assert result.selections["genuine_win"].config.width == 4

    # 3. Sharded multi-rank consolidation uses the same scored latency so a non-leader
    # shard's 0.01 us split_k > 1 noise tie cannot beat rank 0's split_k = 1.
    sharded_contract = replace(
        contract(default=1, values=(1, 4)),
        candidate_score_us=score_split_k,
    )
    install_latencies({1: 20.86, 4: 20.85})
    engines = [session(tmp_path / f"shard-{r}", compile_workers=0) for r in range(2)]
    try:
        jobs = []
        for rank, eng in enumerate(engines):
            eng.configure_tuning_shard(rank, (0, 1))
            req = request(
                name="sharded_scored",
                tuning=sharded_contract,
                benchmark=lambda state: PreparedCall(
                    run=lambda: state.value, produce=lambda: None
                ),
            )
            jobs.append(eng.begin((req,)))
        p1 = [job.advance() for job in jobs]
        snaps = tuple(state.ready_cache for state in p1)
        progress = [job.advance(cache=snaps) for job in jobs]
        while not all(state.ready_tuning for state in progress):
            progress = [
                state if state.ready_tuning else job.advance()
                for job, state in zip(jobs, progress, strict=True)
            ]
        contributions = [item for state in progress for item in state.ready_tuning]
        winner = min(
            contributions,
            key=lambda item: (item.latency_us, item.candidate_index),
        )
        assert winner.assignment["width"] == 1
        assert winner.latency_us == pytest.approx(20.86)
        # Verify the losing shard's width=4 contribution carries the penalized score.
        other = next(item for item in contributions if item is not winner)
        assert other.assignment["width"] == 4
        assert other.latency_us == pytest.approx(22.85)
    finally:
        for eng in engines:
            eng.close()


def test_measure_race_steps_score_fns_elimination_and_raw_latencies(monkeypatch):
    """Real measure_race_steps validates score_fns length, eliminates penalized
    candidates using scored latencies, and returns unmodified raw latencies."""
    from contextlib import contextmanager

    from b12x.preparation import _measurement

    class _FakeTimer:
        def __init__(self, *latencies_us: float):
            self.latencies_us = latencies_us
            self.replays = 0
            self.repetitions = 1
            self.call = SimpleNamespace(capture_safe=False)

        def replay(self):
            self.replays += 1

        def samples(self):
            index = min(self.replays - 1, len(self.latencies_us) - 1)
            return (self.latencies_us[index],)

    @contextmanager
    def _scope(*_args, **_kwargs):
        yield None

    monkeypatch.setattr(torch.cuda, "device", _scope)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_args: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(_measurement, "no_compilation", _scope)
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 0)

    def _run_measure(prepared, **kwargs):
        gen = _measurement.measure_race_steps(prepared, device_ordinal=0, **kwargs)
        while True:
            try:
                next(gen)
            except StopIteration as finished:
                return finished.value

    # Length mismatch between score_fns and timers must fail closed.
    bad_race = _measurement.PreparedRace((_FakeTimer(10.0), _FakeTimer(9.9)), None, 1)
    with pytest.raises(
        ValueError, match="score_fns length must match candidate timer count"
    ):
        _run_measure(bad_race, score_fns=(lambda x: x,))

    # Candidate 1 has faster raw latency (9.9 us vs 10.0 us) but a +2.5 us penalty
    # pushes its scored latency (12.4 us) past leader * ELIMINATION_MARGIN, so it is
    # eliminated after round 1 and does not trigger confirmation extension, while
    # RaceMeasurements still returns unmodified raw latencies (10.0, 9.9).
    unpenalized = _FakeTimer(10.0)
    penalized = _FakeTimer(9.9)
    prepared = _measurement.PreparedRace((unpenalized, penalized), None, 1)
    result = _run_measure(
        prepared,
        rounds=7,
        eliminate=True,
        score_fns=(lambda x: x, lambda x: x + 2.5),
    )
    assert unpenalized.replays == _measurement.SURVIVOR_ROUNDS
    assert penalized.replays == 1
    assert prepared.active_count == 1
    assert prepared.completed_rounds == _measurement.SURVIVOR_ROUNDS
    assert result.latencies_us == pytest.approx((10.0, 9.9))


@pytest.mark.parametrize("bad_value", (float("nan"), float("inf"), -1.0, True))
def test_candidate_score_us_rejects_invalid_scores(tmp_path, monkeypatch, bad_value):
    """candidate_score_us returning NaN, Inf, or negative scores must raise ValueError."""
    from b12x.preparation import _measurement

    def _bad_scorer(_query, _device, _config, _latency_us):
        return bad_value

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def measure(race, **kwargs):
        yield
        # Exercise both the score_fns validation wrapper and _score_candidate.
        score_fns = kwargs.get("score_fns")
        if score_fns is not None:
            score_fns[0](10.0)
        return _measurement.RaceMeasurements(
            tuple(10.0 for _ in race.calls),
            0,
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    bad_contract = replace(
        contract(default=1, values=(1, 2)), candidate_score_us=_bad_scorer
    )
    with session(tmp_path / "invalid_score", compile_workers=0) as engine:
        req = request(
            name="invalid_score",
            tuning=bad_contract,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        with pytest.raises(
            ValueError,
            match="candidate_score_us must return a finite nonnegative float",
        ):
            engine.prepare((req,))

    # Also verify _score_candidate rejects invalid scores even if measure ignores score_fns.
    def measure_no_score(race, **kwargs):
        yield
        return _measurement.RaceMeasurements(
            tuple(10.0 for _ in race.calls),
            0,
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", measure_no_score)
    with session(tmp_path / "invalid_score_post", compile_workers=0) as engine:
        req = request(
            name="invalid_score_post",
            tuning=bad_contract,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        with pytest.raises(
            ValueError,
            match="candidate_score_us must return a finite nonnegative float",
        ):
            engine.prepare((req,))


def test_distributed_rank_info_prefers_global_rank_and_guards_dependent_selected_configs(
    tmp_path, monkeypatch
):
    """Multi-node global RANK beats LOCAL_RANK, and dependent selected_configs never poison stale keys."""
    from b12x.preparation import _measurement
    from b12x.preparation.session import _distributed_rank_info

    def install_latencies(latency_by_width):
        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            yield
            return _measurement.RaceMeasurements(
                tuple(float(latency_by_width[call.output // 3]) for call in race.calls),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)

    def make_req(name, query_value, *, dependencies=()):
        base = request(
            name=name,
            tuning=contract(default=1, values=(1, 2, 4)),
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        return replace(
            base,
            plan=replace(base.plan, query=Query(query_value)),
            dependencies=dependencies,
        )

    # Multi-node torchrun environment on node 1 local rank 0 (RANK=8, WORLD_SIZE=16,
    # LOCAL_RANK=0, LOCAL_WORLD_SIZE=8) must resolve global (8, 16), never local (0, 8).
    cache_multi = tmp_path / "multinode"
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    install_latencies({1: 20.0, 2: 21.0, 4: 22.0})
    with session(cache_multi, compile_workers=0) as eng0:
        assert _distributed_rank_info(eng0) == (0, 16)
        r0 = make_req("mn_op", 6)
        res0 = eng0.prepare((r0,))
        assert res0.selections["mn_op"].config.width == 1
        job0 = eng0.begin((r0,))
        ck_global0 = job0._checkpoint_key(
            SimpleNamespace(key="mn_race_key", request=r0), 0, 1
        )

    monkeypatch.setenv("RANK", "8")
    monkeypatch.setenv("LOCAL_RANK", "0")
    install_latencies({1: 22.0, 2: 21.0, 4: 20.0})
    with session(cache_multi, compile_workers=0) as eng8:
        assert _distributed_rank_info(eng8) == (8, 16)
        eng8._cache.records.clear()
        r8 = make_req("mn_op", 6)
        res8 = eng8.prepare((r8,))
        assert res8.selections["mn_op"].config.width == 4
        job8 = eng8.begin((r8,))
        ck_global8 = job8._checkpoint_key(
            SimpleNamespace(key="mn_race_key", request=r8), 0, 1
        )
        assert ck_global0 != ck_global8

    # Global rank 8 (local rank 0 on node 1) must not have overwritten global rank 0's entry.
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(key, raising=False)
    with session(cache_multi, compile_workers=0) as verify:
        rv = make_req("mn_op", 6)
        resv = verify.prepare((rv,))
        assert resv.selections["mn_op"].source == "cached"
        assert resv.selections["mn_op"].config.width == 1

    # Reconciling a dependency A and dependent B via selected_configs must not
    # overwrite B's pre-consensus cache entry (keyed on old A) with B's new config.
    cache_dep = tmp_path / "dep_selected"
    install_latencies({1: 22.0, 2: 20.0, 4: 21.0})
    with session(cache_dep, compile_workers=0) as eng_dep:
        req_a = make_req("dep_a", 10)
        req_b = make_req("dep_b", 11, dependencies=("dep_a",))
        first = eng_dep.prepare((req_a, req_b))
        assert first.selections["dep_a"].config.width == 2
        assert first.selections["dep_b"].config.width == 2
        assert req_b.plan.prepared.cache_candidate_program_identity is not None
        pre_records = dict(eng_dep._cache.records)
        assert len(pre_records) == 2

        reconciled = eng_dep.prepare(
            (req_a, req_b),
            autotune=True,
            selected_configs={req_a.plan: Config(1), req_b.plan: Config(4)},
        )
        assert reconciled.selections["dep_a"].config.width == 1
        assert reconciled.selections["dep_b"].config.width == 4

    disk_cache = SelectionCache(
        cache_dep, {"schema_version": 23, "tuning_cache_version": 1}
    )
    post_records, _, _ = disk_cache._read_disk()
    # K(A) was overwritten in place (2 -> 1), K(B | A=2) kept width=2, and
    # K(B | A=1) was added under the recomputed dependency key with width=4.
    assert len(post_records) == 3
    old_b_keys = [
        key for key in pre_records if post_records[key]["assignment"]["width"] == 2
    ]
    assert len(old_b_keys) == 1
    new_b_keys = set(post_records) - set(pre_records)
    assert len(new_b_keys) == 1
    assert post_records[next(iter(new_b_keys))]["assignment"]["width"] == 4


def test_candidate_score_us_rejects_collective_contracts_and_propagates_physical_sm_count(
    tmp_path, monkeypatch
):
    """Collective contracts reject candidate_score_us, and session scoring propagates physical_sm_count."""
    from b12x._lib.utils.split_k_scoring import (
        small_m_split_k_penalty_us,
        split_k_needs_memset,
    )
    from b12x.preparation import _measurement
    from b12x.preparation.tuning import (
        CollectiveBucket,
        CollectiveGrid,
        scoring_physical_sm_count,
    )

    def _noop_score(_query, _device, _config, latency_us):
        return float(latency_us)

    base = contract(default=1, values=(1, 2))
    with pytest.raises(
        ValueError,
        match="candidate_score_us is not supported on collective tuning contracts",
    ):
        replace(
            base,
            collective_signature=lambda q: {"size": q.size},
            candidate_score_us=_noop_score,
        )
    with pytest.raises(
        ValueError,
        match="candidate_score_us is not supported on collective tuning contracts",
    ):
        replace(
            base,
            collective_bucket=lambda _q: CollectiveBucket(
                size_bytes=16,
                grid=CollectiveGrid(upper_bytes=64, band=1),
                limit=2,
            ),
            candidate_score_us=_noop_score,
        )

    # measure_race_steps fails closed when adaptive_collective_pair and score_fns are combined.
    fake_timer = SimpleNamespace(
        repetitions=1, call=SimpleNamespace(capture_safe=False)
    )
    fake_race = _measurement.PreparedRace((fake_timer, fake_timer), None, 1)
    gen = _measurement.measure_race_steps(
        fake_race,
        device_ordinal=0,
        adaptive_collective_pair=True,
        sample_exchange=lambda *_a, **_kw: None,
        score_fns=(lambda x: x, lambda x: x),
    )
    with pytest.raises(
        ValueError,
        match="score_fns is not supported with adaptive_collective_pair",
    ):
        next(gen)

    # PreparationSession on a partitioned SM121 device propagates physical_sm_count=48
    # during candidate_score_us evaluation (while keeping device as DeviceIdentity)
    # and resets the context immediately after scoring returns.
    sm121_part = DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10")
    observed: list[tuple[object, int | None]] = []

    def _partition_aware_score(_query, device, config, latency_us):
        phys = scoring_physical_sm_count()
        observed.append((device, phys))
        if config.width <= 1:
            return float(latency_us)
        needs_memset = split_k_needs_memset(
            split_k=config.width,
            explicit_dsmem=None,
            n_blocks=128,
            n_tiles=1,
            device=device,
            physical_sm_count=phys,
        )
        return float(latency_us) + small_m_split_k_penalty_us(
            latency_us, needs_memset=needs_memset
        )

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def measure(race, **kwargs):
        yield
        score_fns = kwargs.get("score_fns")
        assert score_fns is not None
        # Trigger both _score_fns wrapper and post-measure _score_candidate.
        for fn in score_fns:
            fn(20.0)
        return _measurement.RaceMeasurements(
            tuple(20.0 if call.output // 3 == 1 else 19.0 for call in race.calls),
            0,
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    monkeypatch.setattr(_measurement, "measure_race_steps", measure)
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    scored_part = replace(
        contract(default=1, values=(1, 2)),
        candidate_score_us=_partition_aware_score,
    )
    assert scoring_physical_sm_count() is None
    with PreparationSession(
        device=DetectedDevice(None, sm121_part, physical_sm_count=48),
        compile_workers=0,
    ) as eng_part:
        eng_part._cache = SelectionCache(
            tmp_path / "sm121_part", {"schema_version": 23, "tuning_cache_version": 1}
        )
        req = request(
            name="part_sm121",
            tuning=scored_part,
            benchmark=lambda state: PreparedCall(
                run=lambda: state.value, produce=lambda: None
            ),
        )
        # Raw width=2 is 1.0 us faster (19.0 vs 20.0), which would beat width=1 under
        # full-device SM121 DSMEM (+0.5 us -> 19.5 < 20.0), but loses under partitioned
        # SM121 single-wave memset (+2.0 us -> 21.0 > 20.0).
        result = eng_part.prepare((req,))
        assert result.selections["part_sm121"].config.width == 1
    assert observed
    assert all(dev == sm121_part and phys == 48 for dev, phys in observed)
    assert scoring_physical_sm_count() is None


def test_matched_clock_playoff_corrects_drift_and_skips_short_races(
    tmp_path, monkeypatch
):
    """Races with >=4 batches run a matched-clock playoff; <=3-batch races skip it."""
    from b12x.preparation import _measurement
    from b12x.tools import tuning_ledger

    def make_benchmark():
        return lambda state: PreparedCall(run=lambda: state.value, produce=lambda: None)

    def install_timer(latency_fn):
        recorded = []

        def prepare(calls, **kwargs):
            yield
            return SimpleNamespace(
                calls=calls,
                close=lambda: None,
                completed_rounds=0,
                planned_rounds=0,
                active_count=len(calls),
                latest_round_us=(),
            )

        def measure(race, **kwargs):
            batch_no = len(recorded) + 1
            widths = tuple(call.output // 3 for call in race.calls)
            eliminate = kwargs.get("eliminate", True)
            rounds = kwargs.get("rounds")
            champion = kwargs.get("champion")
            recorded.append((widths, eliminate, rounds, champion))
            yield
            return _measurement.RaceMeasurements(
                tuple(latency_fn(batch_no, w, eliminate) for w in widths),
                0,
            )

        monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
        monkeypatch.setattr(_measurement, "measure_race_steps", measure)
        return recorded

    # 1. Short race (3 batches, 6 candidates at race_batch=2): no playoff.
    short_batches = install_timer(lambda _b, w, _e: float(abs(w - 2) + 1))
    with session(tmp_path / "short", race_batch=2, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="short",
                    tuning=contract(default=3, values=(1, 2, 3, 4, 5, 6)),
                    benchmark=make_benchmark(),
                ),
            )
        )
        assert res.selections["short"].config.width == 2
        assert res.benchmarked_candidates == 6
        short_record = engine._race_progress_cache().ledger_records()[-1]["record"]
        assert all(batch["playoff"] is False for batch in short_record["batches"])
    assert len(short_batches) == 3
    assert all(elim is True for _, elim, _, _ in short_batches)

    # 2. Long race (4 batches, 12 candidates at race_batch=3): simulated
    # mid-race clock drift crowns width=10 after batch 4, then matched-clock
    # playoff re-races {champion=10, default=3, batch winners 1 and 4} with
    # bounded SURVIVOR_ROUNDS and restores the truly fastest width=1.
    def drift_latency(batch_no: int, width: int, eliminate: bool) -> float:
        if not eliminate:
            matched = {1: 9.5, 3: 11.5, 4: 10.5, 10: 10.8}
            return matched.get(width, 20.0 + width)
        if batch_no == 1:
            return {1: 10.0, 2: 14.0, 3: 13.0}[width]
        if batch_no == 2:
            # Mid-race clock drop slows carried width=1 so width=4 takes lead.
            return {1: 11.8, 4: 11.2, 5: 14.0, 6: 15.0}[width]
        if batch_no == 3:
            return {4: 11.0, 7: 13.5, 8: 14.5, 9: 15.5}[width]
        return {4: 11.1, 10: 10.8, 11: 14.0, 12: 15.0}[width]

    drift_batches = install_timer(drift_latency)
    with session(tmp_path / "drift", race_batch=3, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="drift",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=make_benchmark(),
                ),
            )
        )
        assert res.selections["drift"].config.width == 1
        assert res.benchmarked_candidates == 12
        assert res.coverage["drift"]["measured_count"] == 12
        drift_record = engine._race_progress_cache().ledger_records()[-1]["record"]
        assert [batch["playoff"] for batch in drift_record["batches"]] == [
            False,
            False,
            False,
            False,
            True,
        ]
        assert (
            tuning_ledger.analyze(drift_record)["winner_index"]
            == (drift_record["champion"]["index"])
        )
    assert len(drift_batches) == 5
    assert all(elim is True for _, elim, _, _ in drift_batches[:4])
    playoff_widths, playoff_elim, playoff_rounds, playoff_champ = drift_batches[4]
    assert playoff_elim is False
    assert playoff_rounds == _measurement.SURVIVOR_ROUNDS
    assert playoff_champ is False
    assert playoff_widths[0] == 10
    assert set(playoff_widths) == {1, 3, 4, 10}

    # 3. Exact ties in the playoff break by earliest global candidate index
    # (consistent with ordinary batches and tuning_ledger.analyze).
    def tie_lowest_index_latency(batch_no: int, width: int, eliminate: bool) -> float:
        if not eliminate:
            return 10.0 if width in (1, 3) else 15.0
        return drift_latency(batch_no, width, eliminate)

    tie_batches = install_timer(tie_lowest_index_latency)
    with session(tmp_path / "tie-low", race_batch=3, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="tie-low",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=make_benchmark(),
                ),
            )
        )
        # width=1 (index 0) beats default width=3 (index 2) on an exact tie.
        assert res.selections["tie-low"].config.width == 1
        tie_record = engine._race_progress_cache().ledger_records()[-1]["record"]
        assert tie_record["champion"]["index"] == 0
        assert tuning_ledger.analyze(tie_record)["winner_index"] == 0
    assert len(tie_batches) == 5
    assert tie_batches[4][1] is False

    def tie_default_earlier_latency(
        batch_no: int, width: int, eliminate: bool
    ) -> float:
        if not eliminate:
            return 10.0 if width in (3, 10) else 15.0
        return drift_latency(batch_no, width, eliminate)

    install_timer(tie_default_earlier_latency)
    with session(tmp_path / "tie-def", race_batch=3, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="tie-def",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=make_benchmark(),
                ),
            )
        )
        # width=3 (index 2) beats carried champion width=10 (index 9) on tie.
        assert res.selections["tie-def"].config.width == 3
        tie_record = engine._race_progress_cache().ledger_records()[-1]["record"]
        assert tie_record["champion"]["index"] == 2
        assert tuning_ledger.analyze(tie_record)["winner_index"] == 2

    # 4. Checkpoint-resumed race counts restored_batches toward the >=4 threshold:
    # stop after 3 batches (9 of 12 measured), then resume for the final 1 batch
    # (restored_batches=3 + batches_run=1 == 4) and confirm the playoff runs.
    resumed_dir = tmp_path / "resumed"
    interrupted_batches = []

    def stop_after_three_prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    with session(resumed_dir, race_batch=3, compile_workers=0) as engine:

        def stop_after_three_measure(race, **kwargs):
            batch_no = len(interrupted_batches) + 1
            widths = tuple(call.output // 3 for call in race.calls)
            eliminate = kwargs.get("eliminate", True)
            if batch_no == 4:
                engine.cancel_tuning()
                yield
                return _measurement.RaceMeasurements(tuple(1.0 for _ in widths), 0)
            interrupted_batches.append((widths, eliminate))
            yield
            return _measurement.RaceMeasurements(
                tuple(drift_latency(batch_no, w, eliminate) for w in widths),
                0,
            )

        monkeypatch.setattr(
            _measurement, "prepare_race_steps", stop_after_three_prepare
        )
        monkeypatch.setattr(
            _measurement, "measure_race_steps", stop_after_three_measure
        )
        engine.prepare(
            (
                request(
                    name="resumed",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=make_benchmark(),
                ),
            )
        )
    assert len(interrupted_batches) == 3

    resumed_batches = install_timer(
        lambda b, w, e: drift_latency(b + 3, w, e) if e else drift_latency(b, w, e)
    )
    with session(resumed_dir, race_batch=3, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="resumed",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=make_benchmark(),
                ),
            )
        )
        assert res.selections["resumed"].config.width == 1
        assert res.coverage["resumed"]["measured_count"] == 12
    assert len(resumed_batches) == 2
    assert resumed_batches[0][1] is True
    assert resumed_batches[1][1] is False
    assert resumed_batches[1][2] == _measurement.SURVIVOR_ROUNDS
    assert set(resumed_batches[1][0]) == {1, 3, 4, 10}


def test_matched_clock_playoff_real_measure_rounds_and_ledger_integrity(
    tmp_path, monkeypatch
):
    """Real measure_race_steps bounds playoff to SURVIVOR_ROUNDS and isolates ledger rounds."""
    from contextlib import contextmanager
    from b12x.preparation import _measurement
    from b12x.preparation import session as session_module
    from b12x.tools import tuning_ledger
    from .test_race_elimination import _Timer

    @contextmanager
    def _noop_scope(*_args, **_kwargs):
        yield None

    monkeypatch.setattr(torch.cuda, "device", _noop_scope)
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda *_args: SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(_measurement, "no_compilation", _noop_scope)
    monkeypatch.setattr(_measurement, "ROUND_BUDGET_US", 0)

    class _HostTimer(_Timer):
        def close(self):
            pass

    now = [100.0]
    monkeypatch.setattr(session_module.time, "perf_counter", lambda: now[0])

    batch_timers = []
    screening_latencies = {
        1: {1: 10.0, 2: 14.0, 3: 13.0},
        2: {1: 11.8, 4: 11.2, 5: 14.0, 6: 15.0},
        3: {4: 11.0, 7: 13.5, 8: 14.5, 9: 15.5},
        4: {4: 11.1, 10: 10.8, 11: 14.0, 12: 15.0},
    }
    playoff_latencies = {1: 9.5, 3: 11.5, 4: 10.5, 10: 10.8}

    def prepare(calls, **kwargs):
        batch_no = len(batch_timers) + 1
        table = screening_latencies.get(batch_no, playoff_latencies)
        timers = tuple(_HostTimer(table[call.output // 3]) for call in calls)
        batch_timers.append(
            (batch_no, tuple(call.output // 3 for call in calls), timers)
        )
        yield
        return _measurement.PreparedRace(timers, None, 1)

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)

    def benchmark(state):
        now[0] += 0.05
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    with session(
        tmp_path / "default-rounds", race_batch=3, compile_workers=0
    ) as engine:
        res = engine.prepare(
            (
                request(
                    name="real-playoff",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=benchmark,
                ),
            )
        )
        assert res.selections["real-playoff"].config.width == 1
        record = engine._race_progress_cache().ledger_records()[-1]["record"]

    assert len(batch_timers) == 5
    _, playoff_widths, playoff_timers = batch_timers[4]
    assert set(playoff_widths) == {1, 3, 4, 10}
    # Every finalist completes exactly SURVIVOR_ROUNDS (3), not COLLECTIVE_MAX_ROUNDS (15).
    assert all(
        timer.replays == _measurement.SURVIVOR_ROUNDS for timer in playoff_timers
    )

    assert [batch["playoff"] for batch in record["batches"]] == [
        False,
        False,
        False,
        False,
        True,
    ]
    assert record["batches"][4]["scoring_start_round"] == 0
    assert record["champion"]["index"] == 0
    assert record["champion"]["latency_us"] == pytest.approx(9.5)

    # Finalists' rounds hold isolated matched-clock playoff samples only.
    for width, expected_batch in ((1, 1), (3, 1), (4, 2), (10, 4)):
        cand = record["candidates"][width - 1]
        assert cand["batch"] == expected_batch
        assert cand["latency_us"] == pytest.approx(playoff_latencies[width])
        assert [row["round"] for row in cand["rounds"]] == [0, 1, 2]
        assert all(row["n"] == 1 and row["repetitions"] == 1 for row in cand["rounds"])
        assert all(
            row["mean_us"] == pytest.approx(playoff_latencies[width])
            and row["stdev_us"] == pytest.approx(0.0)
            for row in cand["rounds"]
        )
        assert cand["screening_rounds"]

    # Non-finalists carry no screening_rounds key and retain their original rounds.
    non_finalist = record["candidates"][1]  # width=2
    assert "screening_rounds" not in non_finalist
    assert non_finalist["latency_us"] == pytest.approx(14.0)

    # Playoff preparation (3 non-champion finalists * 0.05s) is booked to prepare phase
    # alongside the 12 ordinary candidates (15 * 0.05s = 0.75s).
    assert record["phase_seconds"]["prepare"] == pytest.approx(0.75, abs=1e-6)

    analysis = tuning_ledger.analyze(record)
    assert analysis["winner_index"] == 0
    assert analysis["winner_cv"] == pytest.approx(0.0)
    assert analysis["noise_cv"] == pytest.approx(0.0)

    # A smaller session.rounds budget (2 < SURVIVOR_ROUNDS) still bounds the playoff.
    batch_timers.clear()
    with session(
        tmp_path / "small-rounds", rounds=2, race_batch=3, compile_workers=0
    ) as engine:
        res = engine.prepare(
            (
                request(
                    name="small-rounds",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=benchmark,
                ),
            )
        )
        assert res.selections["small-rounds"].config.width == 1
    assert len(batch_timers) == 5
    assert all(timer.replays == 2 for timer in batch_timers[4][2])


def test_matched_clock_playoff_cancel_resume_and_reclaim(tmp_path, monkeypatch):
    """Cancel during playoff resumes the pending playoff on restart and arms reclaim."""
    from b12x.preparation import _measurement
    from b12x.preparation import session as session_module

    now = [200.0]
    monkeypatch.setattr(session_module.time, "perf_counter", lambda: now[0])

    def benchmark(state):
        now[0] += 0.02
        return PreparedCall(run=lambda: state.value, produce=lambda: None)

    def drift_latency(batch_no: int, width: int, eliminate: bool) -> float:
        if not eliminate:
            return {1: 9.5, 3: 11.5, 4: 10.5, 10: 10.8}.get(width, 20.0 + width)
        if batch_no == 1:
            # width=2 is faster than width=1's later drifted batch-2 timing (11.8),
            # verifying persisted batch_winners preserves early winner width=1 across resume.
            return {1: 10.0, 2: 11.4, 3: 13.0}[width]
        if batch_no == 2:
            return {1: 11.8, 4: 11.2, 5: 14.0, 6: 15.0}[width]
        if batch_no == 3:
            return {4: 11.0, 7: 13.5, 8: 14.5, 9: 15.5}[width]
        return {4: 11.1, 10: 10.8, 11: 14.0, 12: 15.0}[width]

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)
    cache_dir = tmp_path / "cancel-playoff"

    # Run 1: complete all 4 ordinary batches, then cancel when the playoff starts.
    run1_batches = []
    with session(cache_dir, race_batch=3, compile_workers=0) as engine:

        def cancel_on_playoff(race, **kwargs):
            batch_no = len(run1_batches) + 1
            widths = tuple(call.output // 3 for call in race.calls)
            eliminate = kwargs.get("eliminate", True)
            if not eliminate:
                engine.cancel_tuning()
                yield
                return _measurement.RaceMeasurements(tuple(1.0 for _ in widths), 0)
            run1_batches.append((widths, eliminate))
            yield
            return _measurement.RaceMeasurements(
                tuple(drift_latency(batch_no, w, eliminate) for w in widths), 0
            )

        monkeypatch.setattr(_measurement, "measure_race_steps", cancel_on_playoff)
        engine.prepare(
            (
                request(
                    name="cancel-playoff",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=benchmark,
                ),
            )
        )
        assert not engine._cache.records
        race_cache = engine._race_progress_cache()
        rows = race_cache.connection.execute("SELECT key FROM races_v1").fetchall()
        assert len(rows) == 1
        ckpt_key = rows[0][0]
        ckpt = race_cache.load(ckpt_key)
        assert ckpt is not None
        assert len(ckpt.measurements) == 12
        assert ckpt.champion == 9  # drifted pre-playoff width=10
        assert ckpt.batches_run == 4
        assert ckpt.playoff_done is False
        assert 0 in ckpt.batch_winners

    assert len(run1_batches) == 4

    # Run 2: resume with all 12 candidates restored (batches_run=0, remaining=[]),
    # even with a larger race_batch=32. The pending playoff must still run,
    # instantiate the carried champion, select width=1, cache it, and arm reclaim.
    run2_batches = []
    reclaim_calls = []

    def resume_measure(race, **kwargs):
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        run2_batches.append((widths, eliminate, kwargs.get("rounds")))
        yield
        return _measurement.RaceMeasurements(
            tuple(drift_latency(5, w, eliminate) for w in widths), 0
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", resume_measure)
    snapshots = []
    with session(cache_dir, race_batch=32, compile_workers=0) as engine:
        orig_reclaim = PreparationJob._maybe_reclaim_device_pressure

        def spy_reclaim(job):
            reclaim_calls.append((job._benchmarked, job._ran_playoff))
            return orig_reclaim(job)

        monkeypatch.setattr(
            PreparationJob, "_maybe_reclaim_device_pressure", spy_reclaim
        )
        res = engine.prepare(
            (
                request(
                    name="cancel-playoff",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=benchmark,
                ),
            ),
            progress=snapshots.append,
        )
        assert res.selections["cancel-playoff"].config.width == 1
        assert res.selections["cancel-playoff"].source == "tuned"
        assert res.benchmarked_candidates == 0
        assert res.restored_candidates == 12
        assert res.rejected_candidates == 0
        assert (
            snapshots[-1].completed_candidates == snapshots[-1].total_candidates == 12
        )
        assert snapshots[-1].candidates_prepared == 12
        assert engine._cache.records
        ckpt_after = engine._race_progress_cache().load(ckpt_key)
        assert ckpt_after is not None
        assert ckpt_after.playoff_done is True
        assert ckpt_after.champion == 0
        record = engine._race_progress_cache().ledger_records()[-1]["record"]
        assert len(record["batches"]) == 1
        assert record["batches"][0]["playoff"] is True
        assert record["phase_seconds"]["prepare"] == pytest.approx(0.08, abs=1e-6)
        for idx in (0, 2, 3, 9):
            assert record["candidates"][idx]["prepare_seconds"] == pytest.approx(
                0.02, abs=1e-6
            )

    assert len(run2_batches) == 1
    assert run2_batches[0][1] is False
    assert run2_batches[0][2] == _measurement.SURVIVOR_ROUNDS
    assert run2_batches[0][0][0] == 10
    assert set(run2_batches[0][0]) == {1, 3, 4, 10}
    assert reclaim_calls == [(0, True)]


def test_matched_clock_playoff_race_batch_one_and_sharded_tp(tmp_path, monkeypatch):
    """Playoff respects race_batch=1 cap and does not rerun on completed TP shards."""
    from b12x.preparation import _measurement
    from b12x.tools import tuning_ledger

    def make_benchmark():
        return lambda state: PreparedCall(run=lambda: state.value, produce=lambda: None)

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)

    # 1. race_batch=1 with 4 candidates -> 4 batches -> playoff capped at min(4, 1+1) = 2.
    rb1_batches = []

    def rb1_measure(race, **kwargs):
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        rb1_batches.append((widths, eliminate))
        yield
        if not eliminate:
            scores = {1: 8.0, 2: 9.0, 3: 10.0, 4: 9.5}
        else:
            scores = {1: 11.0, 2: 12.0, 3: 13.0, 4: 10.0}
        return _measurement.RaceMeasurements(tuple(scores[w] for w in widths), 0)

    monkeypatch.setattr(_measurement, "measure_race_steps", rb1_measure)
    with session(tmp_path / "rb1", race_batch=1, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="rb1",
                    tuning=contract(default=2, values=(1, 2, 3, 4)),
                    benchmark=make_benchmark(),
                ),
            )
        )
        assert res.selections["rb1"].config.width == 2
    assert len(rb1_batches) == 5
    assert rb1_batches[4][1] is False
    assert len(rb1_batches[4][0]) == 2
    assert set(rb1_batches[4][0]) == {4, 2}

    # 2. Sharded TP (2 ranks, 16 candidates -> 8 local per shard, race_batch=2 -> 4 batches):
    # each shard runs its local playoff and persists playoff_done=True; resuming a completed
    # shard before consolidation must not rerun _trial or _measure.
    tp_dir = tmp_path / "sharded-tp"
    shard_batches = {0: [], 1: []}

    def make_tp_measure(rank):
        def _measure(race, **kwargs):
            widths = tuple(call.output // 3 for call in race.calls)
            eliminate = kwargs.get("eliminate", True)
            batch_no = len(shard_batches[rank]) + 1
            shard_batches[rank].append((widths, eliminate))
            yield
            if not eliminate:
                latencies = tuple(
                    7.5 if w == 1 else (8.0 if w == 2 else 10.0 + 0.1 * w)
                    for w in widths
                )
            else:
                # Simulate late-batch candidates looking faster before playoff.
                latencies = tuple(12.0 - 0.1 * batch_no + 0.01 * w for w in widths)
            return _measurement.RaceMeasurements(latencies, 0)

        return _measure

    def make_tp_req():
        return request(
            name="tp-race",
            tuning=contract(default=3, values=tuple(range(1, 17))),
            benchmark=make_benchmark(),
        )

    contributions = []
    for rank in (0, 1):
        monkeypatch.setattr(_measurement, "measure_race_steps", make_tp_measure(rank))
        with session(tp_dir, race_batch=2, compile_workers=0) as engine:
            engine.configure_tuning_shard(rank, (0, 1))
            job = engine.begin((make_tp_req(),))
            snap = job.advance().ready_cache
            progress = job.advance(cache=(snap, snap))
            while not progress.ready_tuning:
                progress = job.advance()
            contributions.append(progress.ready_tuning[0])
            job.close()

    assert len(shard_batches[0]) == 5 and shard_batches[0][4][1] is False
    assert len(shard_batches[1]) == 5 and shard_batches[1][4][1] is False

    # Resuming completed shard 0 before winner consolidation must not rerun _trial.
    monkeypatch.setattr(
        PreparationJob, "_trial", lambda *args: pytest.fail("completed shard retuned")
    )
    winner = min(contributions, key=lambda c: (c.latency_us, c.candidate_index))
    with session(tp_dir, race_batch=2, compile_workers=0) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        job = engine.begin((make_tp_req(),))
        snap = job.advance().ready_cache
        progress = job.advance(cache=(snap, snap))
        while not progress.ready_tuning:
            progress = job.advance()
        assert progress.ready_tuning == (contributions[0],)
        assert progress.measured_candidates == 0
        assert progress.restored_candidates == 8
        progress = job.advance(tuning=(winner,))
        while not progress.done:
            progress = job.advance()
        res = job.result()
        assert res.selections["tp-race"].config.width == 1

    runs = tuning_ledger.merge_runs(tuning_ledger.load_records(tp_dir))
    complete_runs = [r for r in runs if r["_ledger"].get("shards_merged") == 2]
    assert complete_runs
    merged = complete_runs[0]
    assert merged["champion"]["index"] == 0
    assert sum(1 for b in merged["batches"] if b.get("playoff")) == 2
    assert tuning_ledger.analyze(merged)["winner_index"] == 0


def test_matched_clock_playoff_launch_rejection_handling(tmp_path, monkeypatch, caplog):
    """Playoff launch rejections log/record rejections, skip caching, and keep counters valid."""
    import json
    import logging
    from b12x.preparation import _measurement

    error = _cuda_error(monkeypatch)

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    def drift_latency(batch_no: int, width: int, eliminate: bool) -> float:
        if not eliminate:
            return {1: 9.5, 3: 11.5, 4: 10.5, 10: 10.8}.get(width, 20.0 + width)
        if batch_no == 1:
            return {1: 10.0, 2: 14.0, 3: 13.0}[width]
        if batch_no == 2:
            return {1: 11.8, 4: 11.2, 5: 14.0, 6: 15.0}[width]
        if batch_no == 3:
            return {4: 11.0, 7: 13.5, 8: 14.5, 9: 15.5}[width]
        return {4: 11.1, 10: 10.8, 11: 14.0, 12: 15.0}[width]

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)

    # Sub-case A: non-champion finalist (width=1) fails launch during playoff.
    trace_dir = tmp_path / "trace-reject"
    monkeypatch.setenv("B12X_PREPARATION_TRACE_DIR", str(trace_dir))
    batches_seen = []
    width1_calls = [0]

    def reject_playoff_benchmark(state):
        def run():
            if state.value // 3 == 1:
                width1_calls[0] += 1
                if width1_calls[0] >= 2:
                    raise error
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    def measure_a(race, **kwargs):
        batch_no = len(batches_seen) + 1
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        batches_seen.append((widths, eliminate))
        yield
        return _measurement.RaceMeasurements(
            tuple(drift_latency(batch_no, w, eliminate) for w in widths), 0
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", measure_a)
    snapshots = []
    with caplog.at_level(logging.WARNING, logger="b12x.preparation"):
        with session(tmp_path / "reject-a", race_batch=3, compile_workers=0) as engine:
            res = engine.prepare(
                (
                    request(
                        name="reject-playoff",
                        tuning=contract(default=3, values=tuple(range(1, 13))),
                        benchmark=reject_playoff_benchmark,
                    ),
                ),
                progress=snapshots.append,
            )
            # Remaining finalists {10, 3, 4} still race; width=4 wins, but selection is NOT cached.
            assert res.selections["reject-playoff"].config.width == 4
            assert not engine._cache.records
            assert res.benchmarked_candidates == 11
            assert res.rejected_candidates == 1
            assert res.coverage["reject-playoff"]["measured_count"] == 11
            assert (
                snapshots[-1].completed_candidates
                == snapshots[-1].total_candidates
                == 12
            )
            assert snapshots[-1].candidates_prepared == 11
            record = engine._race_progress_cache().ledger_records()[-1]["record"]
            assert record["rejected_count"] == 1
            assert [item["index"] for item in record["rejected"]] == [0]
            assert record["candidates"][0]["latency_us"] is None
            rows = (
                engine._race_progress_cache()
                .connection.execute("SELECT key FROM races_v1")
                .fetchall()
            )
            ckpt = engine._race_progress_cache().load(rows[0][0])
            assert ckpt is not None and ckpt.playoff_done is False

    assert any("playoff candidate 0" in rec.message for rec in caplog.records)
    trace_events = [
        json.loads(line)
        for path in trace_dir.glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert any(
        ev.get("event") == "candidate_rejected"
        and ev.get("candidate_index") == 0
        and ev.get("playoff") is True
        for ev in trace_events
    )
    monkeypatch.delenv("B12X_PREPARATION_TRACE_DIR", raising=False)

    # Sub-case B: resumed champion fails launch when resuming straight into a pending playoff.
    resume_dir = tmp_path / "reject-champ"
    run1_batches = []
    with session(resume_dir, race_batch=3, compile_workers=0) as engine:

        def cancel_playoff(race, **kwargs):
            batch_no = len(run1_batches) + 1
            widths = tuple(call.output // 3 for call in race.calls)
            eliminate = kwargs.get("eliminate", True)
            if not eliminate:
                engine.cancel_tuning()
                yield
                return _measurement.RaceMeasurements(tuple(1.0 for _ in widths), 0)
            run1_batches.append((widths, eliminate))
            yield
            return _measurement.RaceMeasurements(
                tuple(drift_latency(batch_no, w, eliminate) for w in widths), 0
            )

        monkeypatch.setattr(_measurement, "measure_race_steps", cancel_playoff)
        engine.prepare(
            (
                request(
                    name="reject-champ",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
            )
        )

    # On restart, carried champion width=10 fails launch -> checkpoint deleted and full re-race runs.
    run2_batches = []

    def measure_b(race, **kwargs):
        batch_no = len(run2_batches) + 1
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        run2_batches.append((widths, eliminate))
        yield
        if not eliminate:
            return _measurement.RaceMeasurements(
                tuple({1: 9.5, 3: 11.5, 4: 10.5}.get(w, 12.0 + w) for w in widths), 0
            )
        return _measurement.RaceMeasurements(tuple(10.0 + 0.1 * w for w in widths), 0)

    monkeypatch.setattr(_measurement, "measure_race_steps", measure_b)
    snapshots.clear()
    with session(resume_dir, race_batch=3, compile_workers=0) as engine:
        res = engine.prepare(
            (
                request(
                    name="reject-champ",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=lambda state: PreparedCall(
                        run=(lambda: (_ for _ in ()).throw(error))
                        if state.value // 3 == 10
                        else (lambda: state.value),
                        produce=lambda: None,
                    ),
                ),
            ),
            progress=snapshots.append,
        )
        assert res.selections["reject-champ"].config.width == 1
        assert res.restored_candidates == 0
        assert res.benchmarked_candidates == 11
        assert res.rejected_candidates == 1
        assert res.coverage["reject-champ"]["measured_count"] == 11
        assert (
            snapshots[-1].completed_candidates == snapshots[-1].total_candidates == 12
        )
        assert snapshots[-1].candidates_prepared == 11
        assert not engine._cache.records


def test_matched_clock_playoff_screening_rejection_resume_and_sharded_rejection(
    tmp_path, monkeypatch
):
    """Ordinary screening rejection still marks a clean playoff done, resets on retry success, and sharded playoff rejection blocks caching."""
    from b12x.preparation import _measurement

    error = _cuda_error(monkeypatch)

    def prepare(calls, **kwargs):
        yield
        return SimpleNamespace(
            calls=calls,
            close=lambda: None,
            completed_rounds=0,
            planned_rounds=0,
            active_count=len(calls),
            latest_round_us=(),
        )

    monkeypatch.setattr(_measurement, "prepare_race_steps", prepare)

    # 1. Ordinary screening batch rejects candidate width=12, then playoff finishes
    # cleanly with playoff_rejected == 0 -> checkpoint persists playoff_done=True.
    cache_dir = tmp_path / "screen-reject"
    run1_batches = []

    def measure_screen(race, **kwargs):
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        run1_batches.append((widths, eliminate))
        yield
        if not eliminate:
            scores = {1: 9.0, 3: 11.5, 4: 10.5, 10: 10.8, 12: 8.5}
            return _measurement.RaceMeasurements(
                tuple(scores.get(w, 20.0 + w) for w in widths), 0
            )
        return _measurement.RaceMeasurements(
            tuple(8.5 if w == 12 else (10.0 + 0.05 * w) for w in widths), 0
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", measure_screen)
    with session(cache_dir, race_batch=3, compile_workers=0) as engine:
        res1 = engine.prepare(
            (
                request(
                    name="screen-reject",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=lambda state: PreparedCall(
                        run=(lambda: (_ for _ in ()).throw(error))
                        if state.value // 3 == 12
                        else (lambda: state.value),
                        produce=lambda: None,
                    ),
                ),
            )
        )
        assert res1.rejected_candidates == 1
        assert res1.benchmarked_candidates == 11
        assert not engine._cache.records
        rows = (
            engine._race_progress_cache()
            .connection.execute("SELECT key FROM races_v1")
            .fetchall()
        )
        ckpt_key = rows[0][0]
        ckpt1 = engine._race_progress_cache().load(ckpt_key)
        assert ckpt1 is not None
        assert len(ckpt1.measurements) == 11
        assert ckpt1.playoff_done is True

    assert any(not elim for _, elim in run1_batches)

    # 2. Resume while width=12 still fails launch: batches_run == 0 and
    # playoff_done is True, so the already-completed playoff is NOT rerun.
    run2_batches = []

    def measure_still_rejected(race, **kwargs):
        widths = tuple(call.output // 3 for call in race.calls)
        run2_batches.append((widths, kwargs.get("eliminate", True)))
        yield
        return _measurement.RaceMeasurements(tuple(10.0 for _ in widths), 0)

    monkeypatch.setattr(_measurement, "measure_race_steps", measure_still_rejected)
    with session(cache_dir, race_batch=3, compile_workers=0) as engine:
        res2 = engine.prepare(
            (
                request(
                    name="screen-reject",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=lambda state: PreparedCall(
                        run=(lambda: (_ for _ in ()).throw(error))
                        if state.value // 3 == 12
                        else (lambda: state.value),
                        produce=lambda: None,
                    ),
                ),
            )
        )
        assert res2.rejected_candidates == 1
        assert res2.restored_candidates == 11
        assert res2.benchmarked_candidates == 0
        assert not engine._cache.records
    assert run2_batches == []

    # 3. Resume once width=12 launches cleanly: the new ordinary batch resets
    # playoff_done to False, triggers a fresh playoff, selects width=12, and caches.
    run3_batches = []

    def measure_recovered(race, **kwargs):
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        run3_batches.append((widths, eliminate))
        yield
        if not eliminate:
            scores = {1: 9.0, 3: 11.5, 4: 10.5, 10: 10.8, 12: 8.5}
            return _measurement.RaceMeasurements(
                tuple(scores.get(w, 20.0 + w) for w in widths), 0
            )
        return _measurement.RaceMeasurements(
            tuple(8.5 if w == 12 else 9.0 for w in widths), 0
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", measure_recovered)
    with session(cache_dir, race_batch=3, compile_workers=0) as engine:
        res3 = engine.prepare(
            (
                request(
                    name="screen-reject",
                    tuning=contract(default=3, values=tuple(range(1, 13))),
                    benchmark=lambda state: PreparedCall(
                        run=lambda: state.value, produce=lambda: None
                    ),
                ),
            )
        )
        assert res3.selections["screen-reject"].config.width == 12
        assert res3.rejected_candidates == 0
        assert res3.benchmarked_candidates == 1
        assert res3.restored_candidates == 11
        assert engine._cache.records
        ckpt3 = engine._race_progress_cache().load(ckpt_key)
        assert ckpt3 is not None and ckpt3.playoff_done is True
    assert len(run3_batches) == 2
    assert run3_batches[0][1] is True
    assert run3_batches[1][1] is False

    # 4. Sharded TP playoff finalist rejection propagates rejected_count == 1
    # on TuningRequirement and prevents SelectionCache publication on consolidation.
    tp_dir = tmp_path / "sharded-playoff-reject"
    width1_calls = [0]

    def sharded_reject_benchmark(state):
        def run():
            if state.value // 3 == 1:
                width1_calls[0] += 1
                if width1_calls[0] >= 2:
                    raise error
            return state.value

        return PreparedCall(run=run, produce=lambda: None)

    def sharded_measure(race, **kwargs):
        widths = tuple(call.output // 3 for call in race.calls)
        eliminate = kwargs.get("eliminate", True)
        yield
        if not eliminate:
            return _measurement.RaceMeasurements(
                tuple(8.0 if w == 3 else 10.0 + 0.1 * w for w in widths), 0
            )
        return _measurement.RaceMeasurements(
            tuple(
                9.0 if w == 15 else (9.5 if w == 1 else 10.0 + 0.05 * w) for w in widths
            ),
            0,
        )

    monkeypatch.setattr(_measurement, "measure_race_steps", sharded_measure)
    with session(tp_dir, race_batch=2, compile_workers=0) as engine:
        engine.configure_tuning_shard(0, (0, 1))
        job = engine.begin(
            (
                request(
                    name="tp-reject",
                    tuning=contract(default=3, values=tuple(range(1, 17))),
                    benchmark=sharded_reject_benchmark,
                ),
            )
        )
        snap = job.advance().ready_cache
        progress = job.advance(cache=(snap, snap))
        while not progress.ready_tuning:
            progress = job.advance()
        contrib0 = progress.ready_tuning[0]
        assert contrib0.rejected_count == 1
        progress = job.advance(tuning=(contrib0,))
        while not progress.done:
            progress = job.advance()
        res_tp = job.result()
        assert res_tp.rejected_candidates == 1
        assert not engine._cache.records
