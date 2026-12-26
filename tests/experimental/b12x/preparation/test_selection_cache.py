"""Tuning choices track candidate programs and explicit tuning schema versions."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import importlib
import json
import os

import pytest
import torch

from b12x._lib import compiler
from b12x._lib.compile_plan import ProgramKey, record_program
from b12x._lib.compile_pool import CompilationPlan, CompileJob
from b12x.preparation import (
    DetectedDevice,
    PreparationSession,
    PreparedCall,
    TuningCacheRequirement,
)
from b12x.preparation._cache import SelectionCache, cache_identity, digest
from b12x.preparation.catalog import list_tuning_components
from .test_defaults import contract
from .test_session import _deterministic_timer, declaration, request, session


# Ordinals 0 and 2 are the same part sold under two product labels, whose
# reported total memory differs by a few MiB; ordinal 3 is different silicon.
_TEST_GPU_A = SimpleNamespace(
    name="Test GPU A",
    major=12,
    minor=0,
    multi_processor_count=170,
    total_memory=32 * 1024**3,
)
_TEST_GPUS = {
    0: _TEST_GPU_A,
    1: _TEST_GPU_A,
    2: SimpleNamespace(
        name="Test GPU B",
        major=12,
        minor=0,
        multi_processor_count=170,
        total_memory=32 * 1024**3 - 10 * 1024**2,
    ),
    3: SimpleNamespace(
        name="Test GPU C",
        major=12,
        minor=1,
        multi_processor_count=148,
        total_memory=120 * 1024**3,
    ),
}


@pytest.fixture
def cache_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda ordinal: _TEST_GPUS[ordinal].name
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda ordinal: _TEST_GPUS[ordinal]
    )
    monkeypatch.setattr(
        compiler, "_device_arch_key", lambda ordinal: ("cuda", (12, 0), 170)
    )
    monkeypatch.delenv("B12X_TUNING_CACHE_VERSION", raising=False)


def _save_choice(cache):
    cache.save(
        "shape",
        assignment={"width": 2},
        config={"width": 2},
        coverage={
            "cartesian_count": 3,
            "legal_count": 3,
            "effective_count": 3,
            "measured_count": 3,
        },
        programs=(ProgramKey("cute", "selected-source-key"),),
    )


@pytest.mark.parametrize(
    "registration",
    list_tuning_components(),
    ids=lambda item: f"{item.op_qualname}:{item.variant}",
)
def test_builtin_contracts_use_schema_22_or_later(registration):
    tuning = registration.load()
    assert tuning.query_schema_version >= 22
    assert tuning.config_schema_version >= 22


@pytest.mark.parametrize("manual_version", [None, "41"])
def test_schema_23_retunes_without_deleting_schema_22_choices(
    cache_device,
    tmp_path,
    monkeypatch,
    manual_version,
):
    if manual_version is not None:
        monkeypatch.setenv("B12X_TUNING_CACHE_VERSION", manual_version)
    identity = cache_identity({}, 0)
    assert identity["schema_version"] == 23
    assert identity["tuning_cache_version"] == int(manual_version or "1")
    previous_identity = {**identity, "schema_version": 22}
    previous_path = tmp_path / f"{digest(previous_identity)}.json"
    previous_payload = json.dumps(
        {
            "identity": previous_identity,
            "records": {
                "shape": {
                    "assignment": {"width": 2},
                    "config": {"width": 2},
                    "coverage": {
                        "cartesian_count": 3,
                        "legal_count": 3,
                        "effective_count": 3,
                        "measured_count": 3,
                    },
                    "programs": [["cute", "selected-source-key"]],
                }
            },
        }
    )
    previous_path.write_text(previous_payload)

    cold = SelectionCache(tmp_path, identity)
    assert cold.path != previous_path
    assert cold.get("shape") is None
    _save_choice(cold)
    reused = SelectionCache(tmp_path, identity)
    assert reused.path == cold.path
    assert reused.get("shape") == cold.get("shape")
    assert previous_path.read_text() == previous_payload
    with pytest.raises(ValueError, match="requires schema 23"):
        SelectionCache(tmp_path, previous_identity)


@pytest.mark.parametrize("field", ["query_schema_version", "config_schema_version"])
def test_contract_schema_change_requires_a_fresh_selection(
    tmp_path,
    monkeypatch,
    field,
):
    _deterministic_timer(monkeypatch)

    def prepare(tuning):
        with session(tmp_path) as engine:
            result = engine.prepare(
                (
                    request(
                        name="query",
                        tuning=tuning,
                        benchmark=lambda state: PreparedCall(
                            run=lambda: state.value,
                            produce=lambda: None,
                        ),
                    ),
                )
            )
            assert result.selections["query"].config.width == 2
            return result.selections["query"].source, result.benchmarked_candidates

    original = contract()
    assert prepare(original) == ("tuned", 3)
    assert prepare(original) == ("cached", 0)
    changed = replace(original, **{field: getattr(original, field) + 1})
    assert prepare(changed) == ("tuned", 3)
    assert prepare(changed) == ("cached", 0)
    assert prepare(original) == ("cached", 0)


def test_manual_version_selects_a_distinct_decision_cache_without_deleting_choices(
    cache_device, tmp_path, monkeypatch
):
    original = SelectionCache(tmp_path, cache_identity({"model": "model-a"}, 0))
    _save_choice(original)
    assert original.identity["tuning_cache_version"] == 1
    assert (
        SelectionCache(tmp_path, cache_identity({"model": "model-a"}, 0)).get("shape")
        is not None
    )
    monkeypatch.setenv("B12X_TUNING_CACHE_VERSION", "2")
    retune = SelectionCache(tmp_path, cache_identity({"model": "model-a"}, 0))
    assert retune.path != original.path
    assert retune.get("shape") is None
    assert original.path.is_file()
    monkeypatch.setenv("B12X_TUNING_CACHE_VERSION", "1")
    assert (
        SelectionCache(tmp_path, cache_identity({"model": "model-a"}, 0)).get("shape")
        is not None
    )


@pytest.mark.parametrize("version", ["0", "-1", "", "1.5", "invalid"])
def test_invalid_tuning_version_fails_before_cache_access(
    cache_device, monkeypatch, version
):
    monkeypatch.setenv("B12X_TUNING_CACHE_VERSION", version)
    with pytest.raises(
        ValueError, match="B12X_TUNING_CACHE_VERSION must be a positive integer"
    ):
        cache_identity({}, 0)


def test_decisions_track_silicon_rather_than_product_label(cache_device):
    assert cache_identity({"model": "a"}, 0) != cache_identity({"model": "b"}, 0)
    assert cache_identity({"model": "a"}, 0) == cache_identity({"model": "a"}, 1)
    # Ordinal 2 is ordinal 0's part under a different product label, and its
    # reported total memory even differs by a few MiB.
    assert cache_identity({"model": "a"}, 0) == cache_identity({"model": "a"}, 2)
    # Different silicon still gets its own decisions.
    assert cache_identity({"model": "a"}, 0) != cache_identity({"model": "a"}, 3)


@pytest.mark.parametrize("cache_policy", ("cold", "warm"))
@pytest.mark.parametrize(
    "previous_method", (None, "stream_gated_events_v1", "stream_gated_events_v2")
)
def test_stream_gated_measurement_keeps_prior_choices_in_a_separate_cache(
    cache_device, tmp_path, previous_method, cache_policy
):
    from b12x.preparation._race_cache import RaceCheckpoint

    identity = cache_identity({}, 0, cache_policy=cache_policy)
    suffix = "_warm" if cache_policy == "warm" else ""
    assert identity["measurement"] == "stream_gated_events_v3" + suffix
    previous = {key: value for key, value in identity.items() if key != "measurement"}
    if previous_method is not None:
        previous["measurement"] = previous_method + suffix
    original = SelectionCache(tmp_path, previous)
    _save_choice(original)
    measured = SelectionCache(tmp_path, identity)
    assert measured.path != original.path
    assert measured.get("shape") is None
    assert original.path.is_file()
    with session(tmp_path) as engine:
        engine._cache = original
        progress = engine._race_progress_cache()
        progress.save("shape", RaceCheckpoint({0: 29.2256}, 0))
        original_progress_path = progress.path
    with session(tmp_path) as engine:
        engine._cache = measured
        progress = engine._race_progress_cache()
        assert progress.path != original_progress_path
        assert progress.load("shape") is None
    assert original_progress_path.is_file()


def test_cached_choices_survive_uuid_and_ordinal_changes(
    cache_device, tmp_path, monkeypatch
):
    original = SelectionCache(tmp_path, cache_identity({"model": "a"}, 0))
    _save_choice(original)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(
            **vars(_TEST_GPUS[ordinal]), uuid="replacement-gpu"
        ),
    )
    moved = SelectionCache(tmp_path, cache_identity({"model": "a"}, 1))
    assert moved.path == original.path
    assert moved.get("shape") == original.get("shape")


@pytest.mark.parametrize("name", ["", "   "])
def test_missing_device_name_fails_before_cache_access(cache_device, monkeypatch, name):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda ordinal: name)
    with pytest.raises(RuntimeError, match="CUDA device name is unavailable"):
        cache_identity({}, 0)


def test_source_and_toolchain_changes_preserve_the_selection_file_partition(
    cache_device, tmp_path, monkeypatch
):
    (tmp_path / "__init__.py").write_text("")
    source = tmp_path / "kernel.py"
    source.write_text("VALUE = 1\n")
    from b12x._lib.source_dependencies import SourceDependencies

    def source_key():
        return SourceDependencies(tmp_path).fingerprint((("b12x.kernel", source),))

    monkeypatch.setattr(compiler, "_runtime_toolchain_key", lambda: ("compiler-a",))

    def compile_context():
        return compiler._static_compile_cache_context.__wrapped__(object())

    compiler.clear_compile_cache()
    try:
        decision = cache_identity({}, 0)
        kernel = source_key()
        source.write_text("VALUE = 2\n")
        changed_source = source_key()
        assert changed_source != kernel
        assert cache_identity({}, 0) == decision
        monkeypatch.setattr(compiler, "_runtime_toolchain_key", lambda: ("compiler-b",))
        changed_toolchain = compile_context()
        assert changed_toolchain != ("compiler-a", ())
        assert cache_identity({}, 0) == decision
        monkeypatch.setenv("NVCC_APPEND_FLAGS", "-lineinfo")
        compiler.clear_compile_cache()
        assert compile_context() == changed_toolchain
        assert cache_identity({}, 0) == decision
    finally:
        compiler.clear_compile_cache()


def test_manual_tuning_version_does_not_change_kernel_compilation_context(
    cache_device, monkeypatch
):
    monkeypatch.setattr(compiler, "_runtime_toolchain_key", lambda: ("same-compiler",))
    compiler.clear_compile_cache()
    try:
        before = compiler._static_compile_cache_context.__wrapped__(object())
        decision = cache_identity({}, 0)
        monkeypatch.setenv("B12X_TUNING_CACHE_VERSION", "2")
        compiler.clear_compile_cache()
        assert compiler._static_compile_cache_context.__wrapped__(object()) == before
        assert cache_identity({}, 0) != decision
    finally:
        compiler.clear_compile_cache()


def test_cache_agreement_rejects_incompatible_peer_identity(cache_device, tmp_path):
    identity = cache_identity({}, 0)
    cache = SelectionCache(tmp_path, identity)
    _save_choice(cache)
    peer = json.loads(json.dumps(cache.records))
    identity = {**identity, "sm_count": identity["sm_count"] + 1}
    with pytest.raises(ValueError, match="identities differ"):
        cache.reconcile((TuningCacheRequirement((0, 1), identity, peer),))
    assert cache.get("shape")["assignment"]["width"] == 2


def test_ranks_share_decisions_when_one_part_carries_two_product_labels(
    cache_device,
    tmp_path,
):
    """A tensor-parallel group may mix product labels for the same part."""
    cache = SelectionCache(tmp_path, cache_identity({"model": "a"}, 0))
    _save_choice(cache)
    peer = SelectionCache(tmp_path, cache_identity({"model": "a"}, 2))
    assert peer.path == cache.path
    assert peer.get("shape") is not None
    cache.reconcile((TuningCacheRequirement((0, 2), peer.identity, peer.records),))
    assert cache.get("shape")["assignment"]["width"] == 2


def test_selection_cache_digest_reconcile_and_missing_vs_empty_parity(
    cache_device, tmp_path
):
    identity = cache_identity({"model": "digest"}, 0)
    missing = SelectionCache(tmp_path / "missing", identity)
    empty_file = SelectionCache(tmp_path / "empty", identity)
    empty_file.path.parent.mkdir(parents=True, exist_ok=True)
    empty_file.path.write_text(
        json.dumps(
            {"identity": empty_file.identity, "records": {}},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    empty_reloaded = SelectionCache(tmp_path / "empty", identity)

    missing_digest = missing.snapshot_digest()
    empty_digest = empty_reloaded.snapshot_digest()
    assert set(missing_digest) == {"version", "sha256", "record_count"}
    assert missing_digest == empty_digest
    assert missing.reconcile_if_matching_digests(
        (
            TuningCacheRequirement((0, 1), identity, {}, digest=missing_digest),
            TuningCacheRequirement((0, 1), identity, {}, digest=empty_digest),
        )
    )

    # Identical populated caches reconcile via digest alone (empty records payload).
    a = SelectionCache(tmp_path / "a", identity)
    b = SelectionCache(tmp_path / "b", identity)
    _save_choice(a)
    _save_choice(b)
    assert a.snapshot_digest() == b.snapshot_digest()
    assert a.reconcile_if_matching_digests(
        (
            TuningCacheRequirement((0, 1), identity, {}, digest=a.snapshot_digest()),
            TuningCacheRequirement((0, 1), identity, {}, digest=b.snapshot_digest()),
        )
    )
    assert a.get("shape")["assignment"]["width"] == 2

    # Divergent cache digest falls back cleanly to False.
    b.save(
        "other",
        assignment={"width": 4},
        config={"width": 4},
        coverage={"measured_count": 1},
        programs=(),
    )
    assert not a.reconcile_if_matching_digests(
        (
            TuningCacheRequirement((0, 1), identity, {}, digest=a.snapshot_digest()),
            TuningCacheRequirement((0, 1), identity, {}, digest=b.snapshot_digest()),
        )
    )

    # Missing digest returns False; mismatched identity raises ValueError.
    assert not a.reconcile_if_matching_digests(
        (TuningCacheRequirement((0, 1), identity, {}, digest=None),)
    )
    bad_identity = {**identity, "sm_count": identity["sm_count"] + 1}
    with pytest.raises(ValueError, match="identities differ"):
        a.reconcile_if_matching_digests(
            (
                TuningCacheRequirement(
                    (0, 1), bad_identity, {}, digest=a.snapshot_digest()
                ),
            )
        )


def test_changed_losing_candidate_retunes_and_reuses_unchanged_programs(
    cache_device, tmp_path, monkeypatch
):
    session_module = importlib.import_module("b12x.preparation.session")
    _deterministic_timer(monkeypatch)
    available, built = set(), []
    source_versions = {1: "a", 2: "a", 4: "a"}
    described = []

    def describe(job):
        width = job.args[0]
        described.append(width)
        return CompilationPlan(
            job, (ProgramKey("cute", f"{source_versions[width]}-{width}"),)
        )

    def build(plans):
        for plan in plans:
            for program in plan.programs:
                built.append(program.key)
                available.add(program)

    monkeypatch.setattr(session_module, "describe_compilation", describe)
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda program: program in available,
    )
    monkeypatch.setattr(session_module, "compile_in_process", build)

    def prepare(ordinal=0):
        def materialize(selection, device):
            width = selection.config.width
            program = ProgramKey("cute", f"{source_versions[width]}-{width}")
            return SimpleNamespace(value=selection.config.width * 3, program=program)

        def factory(state):
            def run():
                assert state.program in available
                record_program(state.program)
                return state.value

            return PreparedCall(run=run, produce=lambda: None)

        plan = replace(
            declaration(tuning=contract(default=2)),
            _compile_jobs=lambda config, device: (
                CompileJob.create("test.compiler:compile", config.width),
            ),
            _materialize=materialize,
        )
        with PreparationSession(
            device=DetectedDevice(None, None), compile_workers=0
        ) as session:
            session._cache = SelectionCache(tmp_path, cache_identity({}, ordinal))
            result = session.prepare(
                (
                    plan.request(
                        name="query", prepare_call=factory, benchmark_call=factory
                    ),
                )
            )
            return result.selections["query"].source, result.benchmarked_candidates

    assert prepare() == ("tuned", 3)
    assert set(built) == {"a-1", "a-2", "a-4"}
    assert sorted(described) == [1, 2, 4]
    built.clear()
    described.clear()
    assert prepare(ordinal=1) == ("cached", 0)
    assert built == []
    assert sorted(described) == [1, 2, 4]
    # Width 4 lost the first race; changing only its program must still retune.
    source_versions[4] = "b"
    built.clear()
    described.clear()
    assert prepare() == ("tuned", 3)
    assert built == ["b-4"]
    assert sorted(described) == [1, 2, 4]
    built.clear()
    monkeypatch.setenv("B12X_UNUSED_SETTING", "different")
    assert prepare() == ("cached", 0)
    assert built == []
    source_versions.update({1: "b", 2: "b"})
    assert prepare() == ("tuned", 3)
    assert set(built) == {"b-1", "b-2"}
    monkeypatch.setenv("B12X_TUNING_CACHE_VERSION", "2")
    built.clear()
    assert prepare() == ("tuned", 3)
    assert built == []


def test_selection_cache_overwrite_policy_and_peer_flush_isolation(
    cache_device, tmp_path
):
    identity = cache_identity({"model": "shared-sku"}, 0)
    rank0 = SelectionCache(tmp_path, identity)
    rank2 = SelectionCache(tmp_path, identity)

    # Rank 2 writes key "shared" with overwrite=False while absent on disk.
    rank2.save(
        "shared",
        assignment={"width": 4},
        config={"width": 4},
        coverage={"measured_count": 3},
        programs=(),
        overwrite=False,
    )
    # Rank 0 flushes an unrelated key; its in-memory lookup table must not absorb
    # Rank 2's concurrent mid-session write for "shared".
    rank0.save(
        "other",
        assignment={"width": 2},
        config={"width": 2},
        coverage={"measured_count": 3},
        programs=(),
        overwrite=True,
    )
    assert rank0.get("shared") is None

    # Rank 0 writes authoritative winner for "shared" (overwrite=True), replacing Rank 2.
    rank0.save(
        "shared",
        assignment={"width": 1},
        config={"width": 1},
        coverage={"measured_count": 3},
        programs=(),
        overwrite=True,
    )
    # Rank 2 attempting another overwrite=False flush must not clobber Rank 0's record.
    rank2.save(
        "shared",
        assignment={"width": 4},
        config={"width": 4},
        coverage={"measured_count": 3},
        programs=(),
        overwrite=False,
    )
    reloaded = SelectionCache(tmp_path, identity)
    assert reloaded.get("shared")["assignment"]["width"] == 1
    assert reloaded.get("other")["assignment"]["width"] == 2

    # Saving an identical record skips rewriting the file (mtime/inode unchanged).
    before_stat = reloaded.path.stat()
    reloaded.save(
        "shared",
        assignment={"width": 1},
        config={"width": 1},
        coverage={"measured_count": 3},
        programs=(),
        overwrite=True,
    )
    after_stat = reloaded.path.stat()
    assert (after_stat.st_ino, after_stat.st_mtime_ns) == (
        before_stat.st_ino,
        before_stat.st_mtime_ns,
    )

    # Tuple-valued collective coverage normalizes to JSON-compatible lists so
    # re-saving an identical record still skips rewriting and retains _content_sha256.
    reloaded.save(
        "collective",
        assignment={"width": 2},
        config={"width": 2},
        coverage={"bucket_choices": ({"a": 1},)},
        programs=(),
        overwrite=True,
    )
    tuple_before_stat = reloaded.path.stat()
    assert reloaded._content_sha256 is not None
    reloaded.save(
        "collective",
        assignment={"width": 2},
        config={"width": 2},
        coverage={"bucket_choices": ({"a": 1},)},
        programs=(),
        overwrite=True,
    )
    tuple_after_stat = reloaded.path.stat()
    assert (tuple_after_stat.st_ino, tuple_after_stat.st_mtime_ns) == (
        tuple_before_stat.st_ino,
        tuple_before_stat.st_mtime_ns,
    )
    assert reloaded._content_sha256 is not None


def test_selection_cache_flush_exception_restore_preserves_overwrite_precedence(
    cache_device, tmp_path, monkeypatch
):
    identity = cache_identity({"model": "flush-restore"}, 0)
    seed = SelectionCache(tmp_path, identity)
    seed.save(
        "shared",
        assignment={"width": 9},
        config={"width": 9},
        coverage={"measured_count": 1},
        programs=(),
        overwrite=True,
    )

    cache = SelectionCache(tmp_path, identity)
    cache.deferred = True
    cache.save(
        "shared",
        assignment={"width": 1},
        config={"width": 1},
        coverage={"measured_count": 1},
        programs=(),
        overwrite=True,
    )

    def _failing_replace(_src, _dst):
        # Queue a follow-up overwrite=False write during the failing flush so
        # exception restore must preserve the prior overwrite=True precedence.
        cache.save(
            "shared",
            assignment={"width": 2},
            config={"width": 2},
            coverage={"measured_count": 1},
            programs=(),
            overwrite=False,
        )
        raise OSError("simulated replace failure")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", _failing_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            cache.flush()

    assert cache._pending["shared"][1] is True
    assert cache._pending["shared"][0]["assignment"]["width"] == 2

    cache.flush()
    reloaded = SelectionCache(tmp_path, identity)
    assert reloaded.get("shared")["assignment"]["width"] == 2
