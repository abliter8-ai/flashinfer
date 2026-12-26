"""CPU contract, ParameterSpace, effort-tier, and compile-key tests for sequence.mamba_ssd."""

from __future__ import annotations

from dataclasses import asdict, replace
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import (
    AutotuneEffort,
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    autotune_effort,
)
from b12x.sequence import mamba_ssd
from b12x.sequence.mamba_ssd import _preparation as mamba_prep
from b12x.sequence.mamba_ssd._tuning import (
    CARRY_ELEMENT_CHOICES,
    CHUNK_TOKENS,
    OUTPUT_ROW_CHOICES,
    PREPARE_WARP_CHOICES,
    TUNING,
    MambaConfig,
    MambaQuery,
)

_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
_SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
_SM120_110 = DeviceIdentity("nvidia", (12, 0), 110, "NVIDIA RTX PRO 5000")
_SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
_SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")

_UNSET = object()

_ALL_DEVICES: tuple[DeviceIdentity | None, ...] = (
    _SM121_40,
    _SM121_44,
    _SM121_48,
    _SM120_110,
    _SM120_170,
    _SM120_188,
    _SM103_148,
    None,
)


def _query(
    *,
    heads: int = 64,
    groups: int = 8,
    head_dim: int = 64,
    dstate: int = 128,
    max_tokens: int = 512,
    max_seqs: int = 4,
    max_slots: int = 8,
    state_dtype: str = "bfloat16",
    dt_dtype: str = "bfloat16",
    d_dtype: str = "float32",
    bias_dtype: str = "float32",
    index_dtype: str = "int32",
    dt_softplus: bool = True,
    autotune_effort_value: object = _UNSET,
) -> MambaQuery:
    kwargs: dict[str, object] = dict(
        heads=heads,
        groups=groups,
        head_dim=head_dim,
        dstate=dstate,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_slots=max_slots,
        x_stride=heads * head_dim,
        b_stride=groups * dstate,
        c_stride=groups * dstate,
        dt_stride=heads,
        state_stride=heads * head_dim * dstate,
        state_dtype=state_dtype,
        dt_dtype=dt_dtype,
        d_dtype=d_dtype,
        bias_dtype=bias_dtype,
        index_dtype=index_dtype,
        dt_softplus=dt_softplus,
    )
    if autotune_effort_value is not _UNSET:
        kwargs["autotune_effort"] = autotune_effort_value
    return MambaQuery(**kwargs)


def test_mamba_tuning_contract_versions_and_metadata() -> None:
    assert TUNING.component_id == "sequence.mamba_ssd"
    assert TUNING.query_schema_version == 2
    assert TUNING.config_schema_version == 1
    assert TUNING.semantic_version == 3
    assert TUNING.candidate_contract_version == 2
    assert "autotune_effort" in TUNING.query_fields
    assert tuple(knob.name for knob in TUNING.knobs) == (
        "prepare_warps",
        "carry_elements",
        "output_rows",
    )
    assert all(knob.binding is ParameterBinding.COMPILE for knob in TUNING.knobs)


def test_mamba_autotune_effort_capture_and_selection_key_separation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    q_default = _query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    q_audit = _query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    q_off = _query()

    assert (
        q_off.autotune_effort,
        q_default.autotune_effort,
        q_audit.autotune_effort,
    ) == ("off", "default", "audit")
    assert type(q_default.autotune_effort) is str
    assert TUNING.encode_query(q_default) != TUNING.encode_query(q_audit)
    assert TUNING.encode_query(q_default) != TUNING.encode_query(q_off)

    for device in (_SM121_48, _SM120_188, None):
        assert TUNING.parameter_space(q_default, device).autotune_effort == "default"
        assert TUNING.parameter_space(q_audit, device).autotune_effort == "audit"
        assert TUNING.parameter_space(q_off, device).autotune_effort == "off"

    # Explicit context manager takes precedence over env var.
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    with autotune_effort("audit"):
        q_ctx = _query()
    assert q_ctx.autotune_effort == "audit"

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError, match="B12X_AUTOTUNE_EFFORT"):
        _query()


@pytest.mark.parametrize(
    "bad_effort, exc_type",
    [
        ("DEFAULT", ValueError),
        ("AUDIT", ValueError),
        ("fast", ValueError),
        ("", ValueError),
        (1, TypeError),
        (True, TypeError),
        (None, TypeError),
    ],
)
def test_mamba_validate_query_rejects_non_canonical_autotune_effort(
    bad_effort: object,
    exc_type: type[Exception],
) -> None:
    with pytest.raises(exc_type):
        _query(autotune_effort_value=bad_effort)  # type: ignore[arg-type]

    tampered = _query()
    object.__setattr__(tampered, "autotune_effort", bad_effort)
    with pytest.raises(exc_type):
        TUNING.validate_query(tampered, _SM121_48)


def test_mamba_decode_config_strict_validation() -> None:
    cfg = TUNING.decode_config(
        FrozenMapping(dict(prepare_warps=32, carry_elements=32, output_rows=32))
    )
    assert cfg == MambaConfig(32, 32, 32)

    with pytest.raises(ValueError, match="require exactly"):
        TUNING.decode_config(FrozenMapping(dict(prepare_warps=16, carry_elements=8)))
    with pytest.raises(ValueError, match="require exactly"):
        TUNING.decode_config(
            FrozenMapping(
                dict(prepare_warps=16, carry_elements=8, output_rows=64, extra=1)
            )
        )
    for bad in (True, 16.0, "16"):
        with pytest.raises(TypeError, match="must be an integer"):
            TUNING.decode_config(
                FrozenMapping(dict(prepare_warps=bad, carry_elements=8, output_rows=64))
            )


@pytest.mark.parametrize("device", _ALL_DEVICES)
@pytest.mark.parametrize(
    "head_dim, dstate", [(64, 64), (64, 128), (128, 64), (128, 128)]
)
@pytest.mark.parametrize("max_tokens", (1, 16, 127, 128, 255, 256, 2048))
def test_mamba_default_config_unchanged_and_in_all_effort_spaces(
    device: DeviceIdentity | None,
    head_dim: int,
    dstate: int,
    max_tokens: int,
) -> None:
    expected = (
        MambaConfig(16, 8, 128)
        if max_tokens >= 256
        else (
            MambaConfig(16, 8, 64)
            if max_tokens >= CHUNK_TOKENS
            else MambaConfig(4, 1, 16)
        )
    )
    for effort in ("off", "default", "audit"):
        query = _query(
            head_dim=head_dim,
            dstate=dstate,
            max_tokens=max_tokens,
            autotune_effort_value=effort,
        )
        default = TUNING.default_config(query, device)
        assert default == expected
        TUNING.validate_query(query, device)
        TUNING.validate_config(query, default, device)
        choices = {cfg for _, cfg in TUNING.choices(query, device)}
        assert default in choices
        if effort == "off":
            assert choices == {default}


@pytest.mark.parametrize(
    "device", (_SM121_40, _SM121_48, _SM120_170, _SM120_188, _SM103_148, None)
)
@pytest.mark.parametrize(
    "head_dim, dstate, legal_carries",
    [
        (64, 64, (1, 2, 4, 8, 16)),
        (64, 128, (1, 2, 4, 8, 16, 32)),
        (128, 64, (1, 2, 4, 8, 16, 32)),
        (128, 128, (1, 2, 4, 8, 16, 32, 64)),
    ],
)
def test_mamba_chunked_search_domains_and_efficiency_pruning(
    device: DeviceIdentity | None,
    head_dim: int,
    dstate: int,
    legal_carries: tuple[int, ...],
) -> None:
    q_default = _query(
        head_dim=head_dim,
        dstate=dstate,
        max_tokens=512,
        autotune_effort_value="default",
    )
    q_audit = replace(q_default, autotune_effort="audit")

    default_choices = {cfg for _, cfg in TUNING.choices(q_default, device)}
    audit_choices = {cfg for _, cfg in TUNING.choices(q_audit, device)}

    assert {cfg.prepare_warps for cfg in default_choices} == {8, 16, 32}
    assert {cfg.carry_elements for cfg in default_choices} == {4, 8, 16}
    assert {cfg.output_rows for cfg in default_choices} == {64, 128}
    assert len(default_choices) == 18

    assert {cfg.prepare_warps for cfg in audit_choices} == set(PREPARE_WARP_CHOICES)
    assert {cfg.carry_elements for cfg in audit_choices} == set(legal_carries)
    assert {cfg.output_rows for cfg in audit_choices} == set(OUTPUT_ROW_CHOICES)
    assert len(audit_choices) == (
        len(PREPARE_WARP_CHOICES) * len(legal_carries) * len(OUTPUT_ROW_CHOICES)
    )
    assert default_choices < audit_choices

    # Efficiency-pruned configs are rejected under default, accepted under audit and override.
    pruned_examples = [
        MambaConfig(4, 8, 64),
        MambaConfig(16, 1, 64),
        MambaConfig(16, 2, 64),
        MambaConfig(16, 8, 32),
        MambaConfig(16, 8, 16),
    ]
    if 32 in legal_carries:
        pruned_examples.append(MambaConfig(16, 32, 64))
    if 64 in legal_carries:
        pruned_examples.append(MambaConfig(16, 64, 64))
    for pruned in pruned_examples:
        with pytest.raises(ValueError, match="efficiency predicates"):
            TUNING.parameter_space(q_default, device).validate(asdict(pruned))
        assert TUNING.lower(q_audit, device, asdict(pruned)) == pruned
        TUNING.validate_config(q_default, pruned, device)
        assert (
            TUNING.configure(q_default, device=device, override=pruned).pinned == pruned
        )

    # Illegal configs fail validate_config even under audit.
    illegal_examples = [
        MambaConfig(64, 8, 64),
        MambaConfig(12, 8, 64),
        MambaConfig(16, 3, 64),
        MambaConfig(16, 8, 8),
        MambaConfig(16, 8, 256),
        MambaConfig(16, max(legal_carries) * 2, 64),
    ]
    for illegal in illegal_examples:
        with pytest.raises(ValueError, match="invalid Mamba"):
            TUNING.validate_config(q_audit, illegal, device)

    # Booleans are rejected (bool is a subclass of int).
    with pytest.raises(TypeError, match="must be an integer"):
        TUNING.validate_config(q_audit, MambaConfig(True, 8, 64), device)  # type: ignore[arg-type]


@pytest.mark.parametrize("max_tokens", (1, 16, 127))
@pytest.mark.parametrize("device", (_SM121_48, _SM120_188, None))
def test_mamba_short_scan_singleton_across_all_efforts(
    max_tokens: int,
    device: DeviceIdentity | None,
) -> None:
    expected = {MambaConfig(4, 1, 16)}
    for effort in ("off", "default", "audit"):
        query = _query(max_tokens=max_tokens, autotune_effort_value=effort)
        choices = {cfg for _, cfg in TUNING.choices(query, device)}
        assert choices == expected
        with pytest.raises(ValueError, match="max_tokens < 128"):
            TUNING.validate_config(query, MambaConfig(16, 8, 64), device)


def test_mamba_compile_jobs_and_compile_pipeline_ignore_autotune_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q_off = _query(max_tokens=512, autotune_effort_value="off")
    q_default = _query(max_tokens=512, autotune_effort_value="default")
    q_audit = _query(max_tokens=512, autotune_effort_value="audit")

    device = torch.device("cuda", 0)
    detected = SimpleNamespace(ordinal=0)
    cfg = MambaConfig(32, 32, 32)

    jobs_off = mamba_ssd.plan(q_off, device=device)._compile_jobs(cfg, detected)
    jobs_default = mamba_ssd.plan(q_default, device=device)._compile_jobs(cfg, detected)
    jobs_audit = mamba_ssd.plan(q_audit, device=device)._compile_jobs(cfg, detected)
    assert jobs_off == jobs_default == jobs_audit
    assert "autotune_effort" not in jobs_default[0].args[0]

    # Direct compile_pipeline calls with raw encode_query payloads strip autotune_effort
    # before invoking compile_chunked / compile_scan.
    seen_chunked: list[tuple] = []
    seen_scan: list[tuple] = []
    fake_program = SimpleNamespace(raw=())

    def fake_compile_chunked(geometry, config_payload, ordinal):
        seen_chunked.append((geometry, config_payload, ordinal))
        return fake_program

    def fake_compile_scan(geometry, ordinal):
        seen_scan.append((geometry, ordinal))
        return fake_program

    import b12x.sequence.mamba_ssd._chunked as chunked_mod
    import b12x.sequence.mamba_ssd._kernel as kernel_mod
    from b12x._lib.program_cache import PreparationProgramCache

    monkeypatch.setattr(chunked_mod, "compile_chunked", fake_compile_chunked)
    monkeypatch.setattr(kernel_mod, "compile_scan", fake_compile_scan)
    monkeypatch.setattr(mamba_prep, "sm120_consumer_pdl_enabled", lambda *a, **k: False)

    with PreparationProgramCache().activate():
        mamba_prep.compile_pipeline(
            FrozenMapping(TUNING.encode_query(q_default)),
            FrozenMapping(TUNING.encode_config(cfg)),
            0,
        )
        mamba_prep.compile_pipeline(
            FrozenMapping(TUNING.encode_query(q_audit)),
            FrozenMapping(TUNING.encode_config(cfg)),
            0,
        )
        assert len(seen_chunked) == 2
        assert seen_chunked[0] == seen_chunked[1]
        assert "autotune_effort" not in dict(seen_chunked[0][0])

        q_short = _query(max_tokens=16, autotune_effort_value="audit")
        mamba_prep.compile_pipeline(
            FrozenMapping(TUNING.encode_query(q_short)),
            FrozenMapping(TUNING.encode_config(MambaConfig(4, 1, 16))),
            0,
        )
        assert len(seen_scan) == 1
        assert "autotune_effort" not in dict(seen_scan[0][0])


def test_mamba_state_run_tolerates_effort_change_between_plan_and_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.sequence.mamba_ssd._kernel as kernel_mod
    import b12x.sequence.mamba_ssd.api as mamba_api

    prepared_query = _query(max_tokens=16, autotune_effort_value="default")
    fake_device = torch.device("cpu")
    state = mamba_prep._State(prepared_query, fake_device, program=SimpleNamespace())

    launched: list[tuple] = []
    monkeypatch.setattr(
        mamba_api,
        "query_from_call",
        lambda *args, **kwargs: _query(max_tokens=16, autotune_effort_value="audit"),
    )
    monkeypatch.setattr(mamba_api, "_validate_aliases", lambda operands: None)
    monkeypatch.setattr(
        kernel_mod,
        "launch",
        lambda program, query, operands: launched.append(
            (program, query, len(operands))
        ),
    )

    dummy = torch.empty((1,), device=fake_device)
    args = (dummy,) * 14
    out = state.run(*args, out=dummy)
    assert out is dummy
    assert len(launched) == 1


def test_mamba_tuning_import_is_cutlass_and_cuda_free_subprocess() -> None:
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
    )
    exp_root = os.path.join(repo_root, "flashinfer", "experimental")
    code = """
import sys
import torch
from b12x.preparation import DeviceIdentity

# Evict any cutlass/cuda modules imported by torch._native during torch startup
# so importing sequence.mamba_ssd._tuning is verified in a cutlass/cuda-absent state.
for name in list(sys.modules):
    if name.split(".", 1)[0] in ("cutlass", "cuda"):
        del sys.modules[name]

class _BlockRuntimeModules:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top in ("cutlass", "cuda"):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, _BlockRuntimeModules())

from b12x.sequence.mamba_ssd._tuning import MambaQuery, TUNING

q = MambaQuery(
    heads=64,
    groups=8,
    head_dim=64,
    dstate=128,
    max_tokens=512,
    max_seqs=4,
    max_slots=8,
    x_stride=4096,
    b_stride=1024,
    c_stride=1024,
    dt_stride=64,
    state_stride=524288,
    state_dtype="bfloat16",
    dt_dtype="bfloat16",
    d_dtype="float32",
    bias_dtype="float32",
    index_dtype="int32",
    autotune_effort="default",
)
dev = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
cfg = TUNING.default_config(q, dev)
assert cfg in {c for _, c in TUNING.choices(q, dev)}
for forbidden in (
    "cutlass",
    "cuda",
    "b12x.sequence.mamba_ssd._chunked",
    "b12x.sequence.mamba_ssd._kernel",
    "b12x.sequence.mamba_ssd._preparation",
):
    assert forbidden not in sys.modules, f"unexpected import: {forbidden}"
assert not torch.cuda.is_initialized()
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = os.pathsep.join([repo_root, exp_root])
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


def test_mamba_tuning_module_has_no_torch_or_cutlass_imports() -> None:
    import ast
    from pathlib import Path

    tuning_path = (
        Path(__file__).resolve().parents[4]
        / "flashinfer"
        / "experimental"
        / "b12x"
        / "sequence"
        / "mamba_ssd"
        / "_tuning.py"
    )
    tree = ast.parse(tuning_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert imported.isdisjoint({"torch", "cutlass", "cuda"})
