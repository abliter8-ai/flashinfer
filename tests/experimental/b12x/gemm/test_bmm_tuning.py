"""CPU unit tests for the tunable gemm.bmm schedule contract and lowering."""

from __future__ import annotations

import ast
import os
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from b12x import gemm
from b12x.gemm._bmm import _tuning as bmm_tuning
from b12x.gemm._bmm._tuning import ALL_SCHEDULES, BmmConfig, BmmQuery, TUNING
from b12x.gemm._shared import _mxfp8_bmm_policy as bmm_policy
from b12x.preparation import DeviceIdentity, FrozenMapping

DEVICES = (
    DeviceIdentity("nvidia", (12, 1), 16, "NVIDIA GB10 (Green Context 16 SM)"),
    DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10 (Green Context 24 SM)"),
    DeviceIdentity("nvidia", (12, 1), 33, "NVIDIA GB10 (Green Context 33 SM)"),
    DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 (40 SM)"),
    DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 (44 SM)"),
    DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 (48 SM)"),
    DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090"),
    DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000"),
    DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300"),
    None,
)

GB10_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 (40 SM)")
GB10_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 (44 SM)")
GB10_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 (48 SM)")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")

QUALIFIED_SHAPES = (
    ("n", 192, 512),
    ("n", 256, 512),
    ("k", 512, 256),
)
M_SWEEP = (1, 16, 17, 31, 32, 48, 63, 64, 65, 96, 127, 128, 256, 512, 1024, 2048, 4096)


def _query(
    *,
    batch: int,
    max_rows: int,
    in_features: int,
    out_features: int,
    b_major: str,
    effort: str = "default",
) -> BmmQuery:
    return BmmQuery(
        batch=batch,
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        b_major=b_major,
        sf_axis=b_major,
        autotune_effort=effort,
    )


def _choice_schedules(
    query: BmmQuery, device: DeviceIdentity | None
) -> tuple[str, ...]:
    choices = list(TUNING.choices(query, device))
    space = TUNING.parameter_space(query, device)
    schedules = []
    for assignment, config in choices:
        space.validate(assignment)
        TUNING.validate_config(query, config, device)
        schedules.append(config.schedule)
    assert len(schedules) == len(set(schedules)), f"duplicate schedules: {schedules}"
    return tuple(schedules)


@pytest.mark.parametrize("ptx92", (False, True))
def test_effort_off_preserves_legacy_default_config_across_devices_and_geometries(
    monkeypatch: pytest.MonkeyPatch, ptx92: bool
) -> None:
    """effort=off reproduces the exact legacy _prefill_tile_config heuristic everywhere."""
    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: ptx92)
    extra_devices = (
        *DEVICES,
        DeviceIdentity("nvidia", (12, 1), 1, "Synthetic 1 SM"),
        DeviceIdentity("nvidia", (12, 0), 1024, "Synthetic 1024 SM"),
    )

    for b_major, k, n in QUALIFIED_SHAPES:
        for batch in (8, 16, 32, 64):
            for m in M_SWEEP:
                expected_tuple = bmm_policy.default_prefill_tile_config(
                    b_major=b_major,
                    groups=batch,
                    m=m,
                    n=n,
                    k=k,
                    ptx92_supported=ptx92,
                )
                expected_schedule = (
                    "tiny"
                    if expected_tuple is None
                    else f"prefill_{expected_tuple[0]}x{expected_tuple[1]}"
                )
                q_off = _query(
                    batch=batch,
                    max_rows=m,
                    in_features=k,
                    out_features=n,
                    b_major=b_major,
                    effort="off",
                )
                q_def = replace(q_off, autotune_effort="default")
                q_aud = replace(q_off, autotune_effort="audit")
                for device in extra_devices:
                    default_cfg = TUNING.default_config(q_off, device)
                    assert default_cfg == BmmConfig(
                        backend="cutedsl", schedule=expected_schedule
                    )
                    TUNING.validate_query(q_off, device)
                    TUNING.validate_config(q_off, default_cfg, device)
                    assert _choice_schedules(q_off, device) == (expected_schedule,)
                    def_schedules = _choice_schedules(q_def, device)
                    aud_schedules = _choice_schedules(q_aud, device)
                    assert expected_schedule in def_schedules
                    assert expected_schedule in aud_schedules
                    assert set(def_schedules) <= set(aud_schedules)


def test_default_effort_unlocks_gb10_prefill_tiles_and_stays_compact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM-relative default effort unlocks 128x128/128x256 on 40-48 SM GB10 while staying compact."""
    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: True)

    # Very small decode M < 32 stays singleton tiny to avoid decode compile overhead.
    for m in (1, 16, 31):
        q = _query(batch=16, max_rows=m, in_features=512, out_features=256, b_major="k")
        for dev in (GB10_40, GB10_44, GB10_48, SM120_188):
            assert _choice_schedules(q, dev) == ("tiny",)

    # Transition band 32 <= M < 64 races tiny against prefill_64x128.
    for m in (32, 48, 63):
        q = _query(batch=16, max_rows=m, in_features=512, out_features=256, b_major="k")
        for dev in (GB10_40, GB10_44, GB10_48, SM120_188):
            assert _choice_schedules(q, dev) == ("tiny", "prefill_64x128")

    # At M=64 with PTX 9.2, tiny is pruned in default effort (stays reachable in audit)
    # because tiny reads B weights twice (tile_m=32) and lacks native PTX 9.2 conversion.
    q_m64_b16 = _query(
        batch=16, max_rows=64, in_features=512, out_features=256, b_major="k"
    )
    assert _choice_schedules(q_m64_b16, GB10_48) == ("prefill_64x128",)
    assert _choice_schedules(q_m64_b16, SM120_188) == ("prefill_64x128",)
    q_m64_b32 = _query(
        batch=32, max_rows=64, in_features=512, out_features=256, b_major="k"
    )
    assert _choice_schedules(q_m64_b32, GB10_48) == ("prefill_64x128",)
    assert _choice_schedules(q_m64_b32, SM120_188) == ("prefill_64x128",)

    # Moderate-M K-major prefill on GB10 (40/44/48 SM) unlocks 128x128 & 128x256
    # that were previously locked behind the hardcoded >=256 tile-count floor.
    q_k_m256 = _query(
        batch=16, max_rows=256, in_features=512, out_features=256, b_major="k"
    )
    for dev in (GB10_40, GB10_44, GB10_48):
        assert TUNING.default_config(q_k_m256, dev).schedule == "prefill_64x128"
        assert _choice_schedules(q_k_m256, dev) == (
            "prefill_64x128",
            "prefill_128x128",
            "prefill_128x256",
        )
    # On 188-SM SM120, 128x128 has only 64 tiles (< 94 half-wave), so it stays pruned.
    assert _choice_schedules(q_k_m256, SM120_188) == ("prefill_64x128",)

    # Moderate-M N-major prefill also unlocks 128x128 and 128x256 on GB10 and SM120.
    q_n_m256 = _query(
        batch=16, max_rows=256, in_features=192, out_features=512, b_major="n"
    )
    for dev in (GB10_40, GB10_44, GB10_48):
        assert _choice_schedules(q_n_m256, dev) == (
            "prefill_64x128",
            "prefill_128x128",
            "prefill_128x256",
        )
    q_n_b64_m256 = _query(
        batch=64, max_rows=256, in_features=256, out_features=512, b_major="n"
    )
    assert _choice_schedules(q_n_b64_m256, SM120_188) == (
        "prefill_64x128",
        "prefill_128x128",
        "prefill_128x256",
    )

    # Monotonicity across SM counts (including odd and <32-SM Green Context partitions):
    # as sm_count increases, larger-tile admission never turns on after turning off,
    # and tiny admission at M >= 64 never turns off after turning on.
    sm_ladder = (16, 20, 24, 32, 33, 40, 44, 48, 170, 188)
    for b_major, k, n in QUALIFIED_SHAPES:
        for batch in (8, 16, 32, 64):
            for m in (64, 96, 128, 256, 512, 1024):
                q = _query(
                    batch=batch,
                    max_rows=m,
                    in_features=k,
                    out_features=n,
                    b_major=b_major,
                )
                admitted_128 = []
                admitted_256 = []
                for sms in sm_ladder:
                    dev = DeviceIdentity("nvidia", (12, 1), sms, f"SM-{sms}")
                    scheds = _choice_schedules(q, dev)
                    assert 1 <= len(scheds) <= 3
                    assert "tiny" not in scheds
                    admitted_128.append("prefill_128x128" in scheds)
                    admitted_256.append("prefill_128x256" in scheds)
                for i in range(len(sm_ladder) - 1):
                    assert not (not admitted_128[i] and admitted_128[i + 1])
                    assert not (not admitted_256[i] and admitted_256[i + 1])


@pytest.mark.parametrize("ptx92", (False, True))
def test_audit_effort_reaches_full_legal_domain_without_duplicates(
    monkeypatch: pytest.MonkeyPatch, ptx92: bool
) -> None:
    """Audit exposes every legal schedule for the active toolchain with zero duplicates."""
    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: ptx92)
    expected = ALL_SCHEDULES if ptx92 else ("tiny",)
    for b_major, k, n in QUALIFIED_SHAPES:
        for m in (1, 32, 64, 256, 2048):
            q = _query(
                batch=16,
                max_rows=m,
                in_features=k,
                out_features=n,
                b_major=b_major,
                effort="audit",
            )
            for dev in (GB10_40, GB10_48, SM120_170, SM120_188, None):
                assert _choice_schedules(q, dev) == expected


def test_config_validation_serialization_and_public_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BmmConfig serialization, validation, and lazy export fail closed on bad inputs."""
    assert gemm.BmmConfig is BmmConfig

    for sched in ALL_SCHEDULES:
        cfg = BmmConfig(backend="cutedsl", schedule=sched)
        round_tripped = BmmConfig.from_config(FrozenMapping(cfg.to_dict()))
        assert round_tripped == cfg

    with pytest.raises(ValueError, match="backend and schedule"):
        BmmConfig.from_config(FrozenMapping({"backend": "cutedsl"}))
    with pytest.raises(ValueError, match="must be strings"):
        BmmConfig.from_config(FrozenMapping({"backend": "cutedsl", "schedule": 128}))

    q = _query(batch=16, max_rows=256, in_features=512, out_features=256, b_major="k")
    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: False)
    TUNING.validate_config(q, BmmConfig(schedule="tiny"), GB10_48)
    for sched in ("prefill_64x128", "prefill_128x128", "prefill_128x256"):
        with pytest.raises(ValueError, match="PTX 9.2"):
            TUNING.validate_config(q, BmmConfig(schedule=sched), GB10_48)

    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: True)
    with pytest.raises(ValueError, match="backend"):
        TUNING.validate_config(q, BmmConfig(backend="triton", schedule="tiny"), GB10_48)
    with pytest.raises(ValueError, match="schedule"):
        TUNING.validate_config(q, BmmConfig(schedule="prefill_256x256"), GB10_48)
    with pytest.raises(TypeError, match="BmmConfig"):
        TUNING.validate_config(q, object(), GB10_48)  # type: ignore[arg-type]

    space = TUNING.parameter_space(q, GB10_48)
    with pytest.raises(ValueError):
        space.validate(FrozenMapping({"backend": "cutedsl", "schedule": "bogus"}))


def test_plan_compile_jobs_distinguish_schedules_and_ignore_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CompileJob payloads vary by schedule and are invariant to autotune_effort."""
    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: True)
    q_off = _query(
        batch=16,
        max_rows=256,
        in_features=512,
        out_features=256,
        b_major="k",
        effort="off",
    )
    q_def = replace(q_off, autotune_effort="default")
    q_aud = replace(q_off, autotune_effort="audit")

    plan_off = gemm.plan_bmm(q_off)
    plan_def = gemm.plan_bmm(q_def)
    plan_aud = gemm.plan_bmm(q_aud)

    seen_jobs = set()
    for sched in ALL_SCHEDULES:
        cfg = BmmConfig(schedule=sched)
        jobs_off = plan_off._compile_jobs(cfg, GB10_48)
        jobs_def = plan_def._compile_jobs(cfg, GB10_48)
        jobs_aud = plan_aud._compile_jobs(cfg, GB10_48)
        assert jobs_off == jobs_def == jobs_aud
        assert len(jobs_off) == 1
        assert jobs_off[0].factory == "b12x.gemm._bmm._preparation:compile_bmm"
        assert "autotune_effort" not in jobs_off[0].args[0]
        assert jobs_off[0].args[1] == {"backend": "cutedsl", "schedule": sched}
        seen_jobs.add(pickle.dumps(jobs_off[0]))
    assert len(seen_jobs) == len(ALL_SCHEDULES)


def test_mxfp8_bmm_compile_schedule_resolution_and_distinct_compile_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit schedules in mxfp8_bmm._compile emit distinct kernels and compile specs."""
    from b12x.gemm._shared import mxfp8_bmm

    recorded: list[tuple[object, object]] = []

    def fake_compile(kernel, *args, compile_spec, **kwargs):
        del args, kwargs
        recorded.append((kernel, compile_spec))
        return compile_spec

    monkeypatch.setattr(mxfp8_bmm, "_supports_ptx92_e4m3_to_bf16", lambda: True)
    monkeypatch.setattr(mxfp8_bmm, "b12x_compile", fake_compile)
    monkeypatch.setattr(mxfp8_bmm, "attach_programs", lambda launch, compiled: None)
    monkeypatch.setattr(mxfp8_bmm, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mxfp8_bmm.clear_caches()

    try:
        for b_major, k, n in (
            (mxfp8_bmm._BMajor.K, 512, 256),
            (mxfp8_bmm._BMajor.N, 256, 512),
        ):
            recorded.clear()
            launches = {}
            for sched in ALL_SCHEDULES:
                launches[sched] = mxfp8_bmm._compile(
                    b_major=b_major,
                    groups=16,
                    m=256,
                    n=n,
                    k=k,
                    device=torch.device("cuda", 0),
                    schedule=sched,
                )
            assert len(recorded) == 4
            spec_keys = [spec.hash_key for _, spec in recorded]
            assert len(set(spec_keys)) == 4
            assert isinstance(launches["tiny"].kernel, mxfp8_bmm._Mxfp8Kernel)
            assert launches["tiny"].kernel.tile_m == 32
            assert launches["tiny"].kernel.tile_n == 128
            assert launches["tiny"].kernel.stages == 3
            for sched, expected in (
                ("prefill_64x128", (64, 128, 64, 2, 1, 128)),
                ("prefill_128x128", (128, 128, 64, 2, 2, 256)),
                ("prefill_128x256", (128, 256, 64, 2, 2, 512)),
            ):
                kern = launches[sched].kernel
                assert isinstance(kern, mxfp8_bmm._Mxfp8PrefillKernel)
                assert (
                    kern.tile_m,
                    kern.tile_n,
                    kern.tile_k,
                    kern.stages,
                    kern.m_warps,
                    kern.cta_threads,
                ) == expected

            # schedule=None matches legacy heuristic (prefill_64x128 for B=16, M=256).
            default_launch = mxfp8_bmm._compile(
                b_major=b_major,
                groups=16,
                m=256,
                n=n,
                k=k,
                device=torch.device("cuda", 0),
            )
            assert default_launch is launches["prefill_64x128"]

        # Fail closed on unsupported schedule or missing PTX 9.2.
        with pytest.raises(ValueError, match="unsupported MXFP8 BMM schedule"):
            mxfp8_bmm._compile(
                b_major=mxfp8_bmm._BMajor.K,
                groups=16,
                m=256,
                n=256,
                k=512,
                device=torch.device("cuda", 0),
                schedule="bogus",
            )
        monkeypatch.setattr(mxfp8_bmm, "_supports_ptx92_e4m3_to_bf16", lambda: False)
        with pytest.raises(ValueError, match="PTX 9.2"):
            mxfp8_bmm._compile(
                b_major=mxfp8_bmm._BMajor.K,
                groups=16,
                m=256,
                n=256,
                k=512,
                device=torch.device("cuda", 0),
                schedule="prefill_128x256",
            )
    finally:
        mxfp8_bmm.clear_caches()


def test_bmm_tuning_import_and_fingerprint_are_cutlass_free() -> None:
    """Importing gemm._bmm._tuning and evaluating TUNING stays cutlass- and torch-free."""
    forbidden_roots = {"cutlass", "cuda", "torch", "mxfp8_bmm"}
    for mod in (bmm_tuning, bmm_policy):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                assert root not in forbidden_roots
                for alias in node.names:
                    assert alias.name not in forbidden_roots

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys\n"
        "from dataclasses import replace\n"
        "sys.modules['cutlass'] = None\n"
        "sys.modules['cutlass.cute'] = None\n"
        "import b12x.preparation\n"
        "before = set(sys.modules)\n"
        "import b12x.gemm._bmm._tuning as t\n"
        "fp = t.TUNING.source_fingerprint\n"
        "assert isinstance(fp, str) and len(fp) == 64\n"
        "assert replace(t.TUNING).source_fingerprint == fp\n"
        "added = sorted(set(sys.modules) - before)\n"
        "assert 'b12x.gemm._shared.mxfp8_bmm' not in sys.modules\n"
        "bad = [m for m in added if m == 'cutlass' or m.startswith(('cutlass.', 'cuda.', 'torch'))]\n"
        "assert not bad, f'unexpected eager imports: {bad} (all added: {added})'\n"
        "t._supports_ptx92_e4m3_to_bf16 = lambda: True\n"
        "from b12x.preparation import DeviceIdentity\n"
        "dev = DeviceIdentity('nvidia', (12, 1), 48, 'NVIDIA GB10')\n"
        "for effort in ('off', 'default', 'audit'):\n"
        "    q = t.BmmQuery(batch=16, max_rows=256, in_features=512, out_features=256,\n"
        "                   b_major='k', sf_axis='k', autotune_effort=effort)\n"
        "    t.TUNING.validate_query(q, dev)\n"
        "    cfg = t.TUNING.default_config(q, dev)\n"
        "    t.TUNING.validate_config(q, cfg, dev)\n"
        "    choices = list(t.TUNING.choices(q, dev))\n"
        "    assert choices\n"
        "assert 'b12x.gemm._shared.mxfp8_bmm' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_plan_materialize_forwards_selected_schedule_and_loads_programs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """plan._materialize routes selection.config.schedule to compile_bmm and loads programs."""
    from types import SimpleNamespace
    from b12x.gemm._bmm import _preparation as bmm_prep
    from b12x.gemm._shared import mxfp8_bmm

    monkeypatch.setattr(bmm_tuning, "_supports_ptx92_e4m3_to_bf16", lambda: True)
    seen_compile: list[tuple[object, ...]] = []
    loaded: list[object] = []

    def fake_compile(*, b_major, groups, m, n, k, device, schedule=None):
        sentinel = SimpleNamespace(
            b_major=b_major,
            groups=groups,
            m=m,
            n=n,
            k=k,
            device=device,
            schedule=schedule,
        )
        seen_compile.append((b_major, groups, m, n, k, device, schedule))
        return sentinel

    monkeypatch.setattr(mxfp8_bmm, "_compile", fake_compile)
    monkeypatch.setattr(bmm_prep, "load_programs", lambda obj: loaded.append(obj))
    bmm_prep.compile_bmm.cache_clear()

    try:
        q = _query(
            batch=16,
            max_rows=256,
            in_features=512,
            out_features=256,
            b_major="k",
            effort="default",
        )
        bmm_plan = gemm.plan_bmm(q)
        fake_dev = SimpleNamespace(ordinal=0)
        for sched in ALL_SCHEDULES:
            cfg = BmmConfig(schedule=sched)
            state = bmm_plan._materialize(SimpleNamespace(config=cfg), fake_dev)
            assert state.config == cfg
            assert state.launch.schedule == sched
            assert state.__b12x_dependencies__ == (state.launch,)
        assert [row[-1] for row in seen_compile] == list(ALL_SCHEDULES)
        assert len(loaded) == len(ALL_SCHEDULES)
    finally:
        bmm_prep.compile_bmm.cache_clear()


@pytest.mark.parametrize(
    ("b_major", "sf_axis", "k", "n"),
    [
        (0, "k", 512, 256),
        (1, "n", 192, 512),
        ("K", "K", 512, 256),
        ("N", "N", 192, 512),
        ("K", "k", 512, 256),
        ("n", "N", 192, 512),
        ("k", "n", 512, 256),
        ("n", "k", 192, 512),
    ],
)
def test_validate_query_rejects_non_canonical_axes(
    b_major: object, sf_axis: object, k: int, n: int
) -> None:
    """validate_query and can_implement_geometry agree on canonical lowercase axes."""
    assert (
        bmm_policy.can_implement_geometry(
            batch=16,
            max_m=64,
            n=n,
            k=k,
            b_major=b_major,  # type: ignore[arg-type]
            sf_axis=sf_axis,  # type: ignore[arg-type]
        )
        is False
    )
    bad_query = BmmQuery(
        batch=16,
        max_rows=64,
        in_features=k,
        out_features=n,
        b_major=b_major,  # type: ignore[arg-type]
        sf_axis=sf_axis,  # type: ignore[arg-type]
        autotune_effort="default",
    )
    with pytest.raises(ValueError, match="canonical lowercase"):
        TUNING.validate_query(bad_query, GB10_48)


@pytest.mark.parametrize(
    ("b_major", "sf_axis", "k", "n"),
    [
        (0, "k", 512, 256),
        (1, "n", 192, 512),
        ("K", "K", 512, 256),
        ("N", "N", 192, 512),
        ("k", "n", 512, 256),
    ],
)
def test_mxfp8_bmm_can_implement_rejects_non_canonical_axes(
    b_major: object, sf_axis: object, k: int, n: int
) -> None:
    """mxfp8_bmm.can_implement agrees with can_implement_geometry on non-canonical axes."""
    from b12x.gemm._shared import mxfp8_bmm

    assert (
        mxfp8_bmm.can_implement(
            batch=16,
            max_m=64,
            n=n,
            k=k,
            b_major=b_major,  # type: ignore[arg-type]
            sf_axis=sf_axis,  # type: ignore[arg-type]
        )
        is False
    )
    assert (
        mxfp8_bmm.can_implement(
            batch=16,
            max_m=64,
            n=256,
            k=512,
            b_major="k",
            sf_axis="k",
        )
        is True
    )


def test_plan_benchmark_call_shares_refcounted_fixture_and_releases_on_close() -> None:
    """Concurrent trials share one refcounted fixture bundle and release all tensors on close."""
    import gc
    import weakref
    from types import SimpleNamespace

    q = _query(batch=8, max_rows=32, in_features=512, out_features=256, b_major="k")
    bmm_plan = gemm.plan_bmm(q)
    assert bmm_plan._benchmark_call is not None

    seen_runs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    class _FakeState:
        def __init__(self, device: torch.device) -> None:
            self.device = device

        def run(self, lhs, rhs, out, *, b_major, sf_axis):
            assert b_major == "k" and sf_axis == "k"
            seen_runs.append((lhs, rhs[0], rhs[1], out))
            return out

    fake_state = _FakeState(torch.device("cpu"))
    calls = [bmm_plan._benchmark_call(fake_state) for _ in range(3)]
    for call in calls:
        assert call.owners == ()
        assert call.produce is not None
        assert call.close is not None
        call.produce()
        call.run()

    # All 3 concurrent trials share the exact same underlying tensors.
    lhs0, vals0, scales0, out0 = seen_runs[0]
    for lhs_i, vals_i, scales_i, out_i in seen_runs[1:]:
        assert lhs_i is lhs0
        assert vals_i is vals0
        assert scales_i is scales0
        assert out_i is out0
    assert (
        calls[0].output is out0 and calls[1].output is out0 and calls[2].output is out0
    )

    # Capture weakrefs to the shared tensors plus seed_lhs via produce closure / entry.
    refs = [weakref.ref(t) for t in (lhs0, vals0, scales0, out0)]
    seen_runs.clear()
    del lhs0, vals0, scales0, out0, lhs_i, vals_i, scales_i, out_i

    # Closing trial 0 twice must be idempotent and keep the shared bundle alive for trials 1 and 2.
    calls[0].close()
    calls[0].close()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    calls[1].produce()
    calls[1].run()
    seen_runs.clear()

    # Closing trial 1 keeps the bundle alive for trial 2.
    calls[1].close()
    gc.collect()
    assert all(ref() is not None for ref in refs)
    calls[2].produce()
    calls[2].run()
    seen_runs.clear()

    # Closing the final trial drops the refcounted holder; once PreparedCalls are released,
    # zero fixture tensors remain attached to bmm_plan._benchmark_call.
    calls[2].close()
    calls[2].close()
    del call, calls
    gc.collect()
    assert all(ref() is None for ref in refs)

    # Dropping an unclosed PreparedCall (e.g. after a mid-trial exception) still
    # lets WeakValueDictionary + GC reclaim the entire shared fixture bundle.
    unclosed_call = bmm_plan._benchmark_call(
        SimpleNamespace(device=torch.device("cpu"), run=fake_state.run)
    )
    unclosed_call.produce()
    unclosed_call.run()
    unclosed_refs = [weakref.ref(t) for t in seen_runs[-1]]
    seen_runs.clear()
    del unclosed_call
    gc.collect()
    assert all(ref() is None for ref in unclosed_refs)

    # A subsequent benchmark_call allocates a fresh fixture cleanly and releases it on close.
    fresh_call = bmm_plan._benchmark_call(
        SimpleNamespace(device=torch.device("cpu"), run=fake_state.run)
    )
    fresh_ref = weakref.ref(fresh_call.output)
    fresh_call.close()
    del fresh_call
    gc.collect()
    assert fresh_ref() is None


def _require_bmm_cuda() -> torch.device:
    if not torch.cuda.is_available() or not gemm.is_bmm_supported():
        pytest.skip("requires a supported b12x CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    return device


def _make_cuda_bmm_fixture(
    device: torch.device,
    *,
    major: str,
    batch: int,
    m: int,
    k: int,
    n: int,
    seed: int = 0,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    lhs = torch.randn((batch, m, k), dtype=torch.bfloat16, device=device, generator=gen)
    if major == "n":
        vals = (
            torch.randn(
                (batch, k, n), dtype=torch.float32, device=device, generator=gen
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        scales = torch.randint(
            122,
            130,
            (batch, k, n // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        ).view(torch.float8_e8m0fnu)
        physical = vals.to(torch.bfloat16) * scales.to(
            torch.bfloat16
        ).repeat_interleave(32, dim=-1)
        logical = physical
    else:
        vals = (
            torch.randn(
                (batch, n, k), dtype=torch.float32, device=device, generator=gen
            )
            * 0.5
        ).to(torch.float8_e4m3fn)
        scales = torch.randint(
            122,
            130,
            (batch, n, k // 32),
            dtype=torch.uint8,
            device=device,
            generator=gen,
        ).view(torch.float8_e8m0fnu)
        physical = vals.to(torch.bfloat16) * scales.to(
            torch.bfloat16
        ).repeat_interleave(32, dim=-1)
        logical = physical.transpose(1, 2)
    out = torch.full((batch, m, n), float("nan"), dtype=torch.bfloat16, device=device)
    return lhs, (vals, scales), out, logical


def _bmm_spec(major: str) -> dict[str, object]:
    return {
        "a_dtype": "bfloat16",
        "b_dtype": "float8_e4m3fn",
        "sf_dtype": "float8_e8m0fnu",
        "c_dtype": "bfloat16",
        "sf_vec_size": 32,
        "b_major": major,
        "sf_axis": major,
    }


@pytest.mark.parametrize(
    ("major", "k", "n"),
    [("k", 512, 256), ("n", 192, 512), ("n", 256, 512)],
)
@pytest.mark.parametrize("m", [1, 32, 48, 63, 64, 96, 128, 256])
def test_bmm_all_legal_schedules_cuda_parity_and_graph_replay(
    major: str, k: int, n: int, m: int
) -> None:
    """Every legal schedule matches FP64 reference from NaN output and replays in CUDAGraph with 0 allocs."""
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_bmm_cuda()
    ptx92 = bmm_policy.supports_ptx92_e4m3_to_bf16()
    schedules = ALL_SCHEDULES if ptx92 else ("tiny",)
    batch = 16
    lhs, rhs, out, logical = _make_cuda_bmm_fixture(
        device, major=major, batch=batch, m=m, k=k, n=n, seed=m + k
    )
    reference = torch.bmm(lhs.double(), logical.double())
    torch_error = (torch.bmm(lhs, logical).double() - reference).abs().max().item()
    spec = _bmm_spec(major)

    for sched in schedules:
        q = _query(
            batch=batch,
            max_rows=m,
            in_features=k,
            out_features=n,
            b_major=major,
            effort="audit",
        )
        bmm_plan = gemm.plan_bmm(q, override=BmmConfig(schedule=sched))
        with PreparationSession(
            device=device, autotune=False, compile_workers=0
        ) as session:
            session.prepare(
                (
                    bmm_plan.request(
                        name=f"bmm_{major}_{m}_{sched}",
                        prepare_call=lambda state: PreparedCall(
                            run=lambda: state.run(
                                lhs, rhs, out, b_major=major, sf_axis=major
                            )
                        ),
                    ),
                )
            )
            assert bmm_plan.prepared.selection.config == BmmConfig(schedule=sched)
            assert bmm_plan.prepared.owners == ()
            out.fill_(float("nan"))
            gemm.bmm(lhs, rhs, out, plan=bmm_plan, **spec)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            err = (out.double() - reference).abs().max().item()
            assert err <= torch_error * 1.05 + 1e-12

            # Verify CUDA-graph capture & replay with zero dynamic allocations.
            if m in (48, 256):
                graph = torch.cuda.CUDAGraph()
                with session.capture(), torch.cuda.graph(graph):
                    gemm.bmm(lhs, rhs, out, plan=bmm_plan, **spec)
                session.freeze()
                out.fill_(float("nan"))
                before = torch.cuda.memory_stats(device)
                graph.replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                for counter in (
                    "allocation.all.allocated",
                    "allocation.all.freed",
                    "segment.all.allocated",
                    "segment.all.freed",
                ):
                    assert before[counter] == after[counter]
                assert torch.isfinite(out).all()
                err_graph = (out.double() - reference).abs().max().item()
                assert err_graph <= torch_error * 1.05 + 1e-12
                graph.reset()


@pytest.mark.parametrize("effort", ["default", "audit"])
@pytest.mark.parametrize(("major", "k", "n"), [("k", 512, 256), ("n", 192, 512)])
def test_bmm_preparation_session_autotune_cuda_parity_and_no_owner_leak(
    tmp_path: Path, effort: str, major: str, k: int, n: int
) -> None:
    """PreparationSession(autotune=True) tunes gemm.bmm via default _benchmark_call without leaking owners."""
    from b12x.preparation import PreparationSession, PreparedCall

    device = _require_bmm_cuda()
    batch, m = 16, 256
    lhs, rhs, out, logical = _make_cuda_bmm_fixture(
        device, major=major, batch=batch, m=m, k=k, n=n, seed=42
    )
    reference = torch.bmm(lhs.double(), logical.double())
    torch_error = (torch.bmm(lhs, logical).double() - reference).abs().max().item()
    spec = _bmm_spec(major)

    q = _query(
        batch=batch,
        max_rows=m,
        in_features=k,
        out_features=n,
        b_major=major,
        effort=effort,
    )
    bmm_plan = gemm.plan_bmm(q)
    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=str(tmp_path / f"cache_{effort}_{major}"),
    ) as session:
        session.prepare(
            (
                bmm_plan.request(
                    name="autotuned_bmm",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            lhs, rhs, out, b_major=major, sf_axis=major
                        )
                    ),
                ),
            )
        )
        selected = bmm_plan.prepared.selection.config
        assert selected.schedule in ALL_SCHEDULES
        # Published serving plan retains only prepare_call owners (none here).
        assert bmm_plan.prepared.owners == ()
        out.fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            gemm.bmm(lhs, rhs, out, plan=bmm_plan, **spec)
        session.freeze()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(device)
        assert torch.isfinite(out).all()
        err = (out.double() - reference).abs().max().item()
        assert err <= torch_error * 1.05 + 1e-12
        graph.reset()
