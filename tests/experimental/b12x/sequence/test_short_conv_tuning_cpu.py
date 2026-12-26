"""Host-only tuning contract, legality, effort-tier, and wiring checks for short_conv."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from enum import Enum
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x.preparation import DeviceIdentity, FrozenMapping
from b12x.sequence import short_conv
from b12x.sequence.short_conv import _preparation as prep
from b12x.sequence.short_conv._tuning import (
    ShortConvConfig,
    ShortConvQuery,
    TUNING,
    cute_speculative_legal,
    default_config,
)

DEVICES = (
    DeviceIdentity("nvidia", (12, 1), 48, "Synthetic SM121-48"),
    DeviceIdentity("nvidia", (12, 1), 40, "Synthetic SM121-40"),
    DeviceIdentity("nvidia", (12, 0), 148, "Synthetic SM120-148"),
    None,
)
SM121 = DEVICES[0]
SM121_40 = DEVICES[1]


class _StrSub(str, Enum):
    DECODE = "decode"
    TRITON = "triton"
    BF16 = "bfloat16"


def _query(**changes) -> ShortConvQuery:
    base = dict(
        mode="decode",
        channels=10240,
        kernel_size=4,
        dilation=1,
        max_tokens=4,
        max_seqs=1,
        max_state_slots=8,
        max_speculative_tokens=3,
        autotune_effort="default",
    )
    base.update(changes)
    return ShortConvQuery(**base)


def _choices(q: ShortConvQuery, device=SM121) -> set[ShortConvConfig]:
    return {cfg for _, cfg in TUNING.choices(q, device)}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "changes",
    [
        {
            "mode": "decode",
            "max_tokens": 1,
            "max_speculative_tokens": 0,
            "channels": 2048,
        },
        {
            "mode": "decode",
            "max_tokens": 8,
            "max_speculative_tokens": 0,
            "channels": 10240,
        },
        {
            "mode": "decode",
            "max_tokens": 4,
            "max_speculative_tokens": 3,
            "channels": 10240,
        },
        {
            "mode": "decode",
            "max_tokens": 8,
            "max_speculative_tokens": 7,
            "channels": 24576,
        },
        {
            "mode": "decode",
            "max_tokens": 4,
            "max_speculative_tokens": 3,
            "dilation": 3,
            "channels": 4096,
        },
        {
            "mode": "decode",
            "max_tokens": 8,
            "max_speculative_tokens": 1000,
            "channels": 10240,
        },
        {"mode": "prefill", "max_tokens": 1, "max_speculative_tokens": 0},
        {"mode": "prefill", "max_tokens": 4, "max_speculative_tokens": 0},
        {"mode": "prefill", "max_tokens": 16, "max_speculative_tokens": 3},
        {"mode": "prefill", "max_tokens": 64, "max_speculative_tokens": 3},
        {"mode": "prefill", "max_tokens": 128, "max_speculative_tokens": 3},
        {"mode": "prefill", "max_tokens": 512, "max_speculative_tokens": 3},
        {"mode": "mixed", "max_tokens": 32, "max_speculative_tokens": 3},
        {"mode": "mixed", "max_tokens": 256, "max_speculative_tokens": 3},
    ],
)
def test_nested_search_levels_and_default_membership(device, changes):
    q = _query(**changes)
    default = TUNING.default_config(q, device)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, device)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in tuple(space.configurations())
        selected = _choices(active, device)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        for cfg in selected:
            TUNING.validate_config(active, cfg, device)
            assert ShortConvConfig.from_config(FrozenMapping(cfg.to_dict())) == cfg
        previous = selected


def test_default_config_preserves_off_behavior():
    spec_q = _query(mode="decode", max_tokens=4, max_speculative_tokens=3)
    assert default_config(spec_q, SM121) == ShortConvConfig(
        backend="cute", block_c=32, token_block=1, num_warps=0
    )

    huge_spec_q = _query(mode="decode", max_tokens=4, max_speculative_tokens=1000)
    assert not cute_speculative_legal(huge_spec_q, 32)
    assert default_config(huge_spec_q, SM121) == ShortConvConfig(
        backend="triton", block_c=128, token_block=1, num_warps=4
    )

    dec_q = _query(mode="decode", max_tokens=4, max_speculative_tokens=0)
    assert default_config(dec_q, SM121) == ShortConvConfig(
        backend="triton", block_c=128, token_block=1, num_warps=4
    )

    assert default_config(
        _query(mode="prefill", max_tokens=128), SM121
    ) == ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=4)
    assert default_config(
        _query(mode="mixed", max_tokens=256), SM121
    ) == ShortConvConfig(backend="triton", block_c=128, token_block=32, num_warps=4)


def test_speculative_decode_default_keeps_cute32_and_audit_reaches_full_space():
    q = _query(mode="decode", max_tokens=4, max_speculative_tokens=3)
    default_set = _choices(q)
    audit_set = _choices(replace(q, autotune_effort="audit"))

    assert default_set == {
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0)
    }
    assert {cfg.block_c for cfg in audit_set if cfg.backend == "cute"} == {
        32,
        64,
        128,
        256,
    }
    assert len([cfg for cfg in audit_set if cfg.backend == "triton"]) == 16
    assert len(audit_set) == 20


def test_cute_smem_and_grid_limits_prune_only_infeasible_block_c():
    # state_capacity = 3 + 250 = 253 -> block_c=64 uses 32384 B (<= 48 KiB),
    # block_c=128 uses 64768 B (> 48 KiB).
    q = _query(mode="decode", max_tokens=4, max_speculative_tokens=250)
    audit_set = _choices(replace(q, autotune_effort="audit"))
    cute_blocks = {cfg.block_c for cfg in audit_set if cfg.backend == "cute"}
    assert cute_blocks == {32, 64}
    with pytest.raises(ValueError, match="shared-memory or grid limits"):
        TUNING.validate_config(
            q,
            ShortConvConfig(backend="cute", block_c=128, token_block=1, num_warps=0),
            SM121,
        )

    # max_seqs > 65535 exceeds CuTe grid.y limit, leaving Triton only.
    wide_seqs = _query(
        mode="decode", max_tokens=4, max_seqs=70_000, max_speculative_tokens=3
    )
    assert default_config(wide_seqs, SM121).backend == "triton"
    assert all(
        cfg.backend == "triton"
        for cfg in _choices(replace(wide_seqs, autotune_effort="audit"))
    )


def test_prefill_and_mixed_race_tiled_token_blocks_and_respect_sm_count():
    mid = _query(mode="mixed", max_tokens=128, max_speculative_tokens=3, channels=10240)
    mid_default = _choices(mid, SM121)
    mid_audit = _choices(replace(mid, autotune_effort="audit"), SM121)

    assert {cfg.token_block for cfg in mid_default} == {1, 16, 32}
    assert {cfg.token_block for cfg in mid_audit} == {1, 4, 8, 16, 32, 64}
    assert len(mid_audit) == 85
    # block_c=256, token_block=16 launches 40 * 8 = 320 >= 4 * 48 CTAs.
    assert (
        ShortConvConfig(backend="triton", block_c=256, token_block=16, num_warps=8)
        in mid_default
    )
    # Narrow channels (4096) at M=128 launch only 16 * 8 = 128 < 192 CTAs -> prunes block_c=256.
    narrow = _query(mode="prefill", max_tokens=128, channels=4096)
    narrow_default = _choices(narrow, SM121)
    assert all(cfg.block_c == 128 for cfg in narrow_default)
    assert {cfg.token_block for cfg in narrow_default} == {1, 16, 32}

    long_pf = _query(mode="prefill", max_tokens=1024, max_speculative_tokens=0)
    long_default = _choices(long_pf, SM121)
    assert {cfg.token_block for cfg in long_default} == {16, 32}
    assert len(long_default) == 4

    # 64 * 256 = 16384 > 8192 and per-thread spilling configs (> 64 elems/thread)
    # are rejected even in audit and explicit override.
    for bad in (
        ShortConvConfig(backend="triton", block_c=256, token_block=64, num_warps=8),
        ShortConvConfig(backend="triton", block_c=128, token_block=64, num_warps=1),
        ShortConvConfig(backend="triton", block_c=256, token_block=32, num_warps=2),
    ):
        assert bad not in mid_audit
        with pytest.raises(ValueError, match="element footprint"):
            TUNING.validate_config(mid, bad, SM121)

    # Boundary 64 elems/thread (8192 / 128 threads) stays legal in audit.
    boundary_ok = ShortConvConfig(
        backend="triton", block_c=128, token_block=64, num_warps=4
    )
    assert boundary_ok in mid_audit
    TUNING.validate_config(mid, boundary_ok, SM121)


def test_non_spec_decode_races_compact_triton_space_with_sm_fill_guard():
    # C=2048, M=1 -> block_c=256 launches 8 < 48 CTAs, so only (64,2),(128,2),(128,4).
    q_narrow = _query(
        mode="decode", max_tokens=1, max_speculative_tokens=0, channels=2048
    )
    assert _choices(q_narrow, SM121) == {
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
        ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=2),
        ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=4),
    }

    # C=10240, M=1 -> 40 CTAs at block_c=256: pruned on 48 SM, admitted on 40 SM.
    q_gdn = _query(
        mode="decode", max_tokens=1, max_speculative_tokens=0, channels=10240
    )
    assert all(cfg.block_c < 256 for cfg in _choices(q_gdn, SM121))
    assert any(cfg.block_c == 256 for cfg in _choices(q_gdn, SM121_40))

    # C=24576, M=1 -> 96 >= 48 CTAs: all 5 default decode configs admitted.
    q_kda = _query(
        mode="decode", max_tokens=1, max_speculative_tokens=0, channels=24576
    )
    assert len(_choices(q_kda, SM121)) == 5
    assert len(_choices(replace(q_kda, autotune_effort="audit"), SM121)) == 16

    # Policy-pruned legal config remains valid under explicit override.
    pruned = ShortConvConfig(backend="triton", block_c=32, token_block=1, num_warps=8)
    assert pruned not in _choices(q_kda, SM121)
    assert pruned in _choices(replace(q_kda, autotune_effort="audit"), SM121)
    pinned = TUNING.configure(q_kda, device=SM121, override=pruned)
    assert pinned.pinned == pruned


def test_canonical_str_validation_rejects_enum_subclasses():
    with pytest.raises(ValueError):
        _query(mode=_StrSub.DECODE)
    with pytest.raises(ValueError):
        _query(weight_dtype=_StrSub.BF16)
    with pytest.raises(ValueError):
        _query(bias_dtype=_StrSub.BF16)
    q = _query(mode="decode", max_speculative_tokens=0)
    with pytest.raises(TypeError, match="backend must be a string"):
        TUNING.validate_config(
            q,
            ShortConvConfig(
                backend=_StrSub.TRITON, block_c=128, token_block=1, num_warps=4
            ),
            SM121,
        )
    with pytest.raises(TypeError, match="backend must be a string"):
        ShortConvConfig.from_config(
            FrozenMapping(
                {
                    "backend": _StrSub.TRITON,
                    "block_c": 128,
                    "token_block": 1,
                    "num_warps": 4,
                }
            )
        )


@pytest.mark.parametrize(
    "changes,bad_config,exc_type",
    [
        (
            {"mode": "decode", "max_speculative_tokens": 0},
            ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
            ValueError,
        ),
        (
            {"mode": "prefill", "max_tokens": 64},
            ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
            ValueError,
        ),
        (
            {"mode": "decode", "max_speculative_tokens": 3},
            ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=4),
            ValueError,
        ),
        (
            {"mode": "decode", "max_speculative_tokens": 3},
            ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=0),
            ValueError,
        ),
        (
            {"mode": "decode", "max_speculative_tokens": 0},
            ShortConvConfig(backend="triton", block_c=128, token_block=4, num_warps=4),
            ValueError,
        ),
        (
            {"mode": "decode", "max_speculative_tokens": 0},
            ShortConvConfig(backend="triton", block_c=48, token_block=1, num_warps=4),
            ValueError,
        ),
        (
            {"mode": "decode", "max_speculative_tokens": 0},
            ShortConvConfig(backend="triton", block_c=True, token_block=1, num_warps=4),
            TypeError,
        ),
    ],
)
def test_invalid_configs_are_rejected(changes, bad_config, exc_type):
    q = _query(**changes)
    with pytest.raises(exc_type):
        TUNING.validate_config(q, bad_config, SM121)


def test_effort_in_selection_key_not_compile_key_and_distinct_compile_jobs(monkeypatch):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    q_default = _query(mode="prefill", max_tokens=128, autotune_effort="default")
    q_audit = _query(mode="prefill", max_tokens=128, autotune_effort="audit")

    assert TUNING.encode_query(q_default) != TUNING.encode_query(q_audit)
    assert prep._compile_query_payload(q_default) == prep._compile_query_payload(
        q_audit
    )
    assert "autotune_effort" not in prep._compile_query_payload(q_default)

    # Round-trip compatibility with gdn_decode._fused_verify ShortConvQuery(**dict(cq_payload)).
    assert ShortConvQuery(**dict(TUNING.encode_query(q_default))) == q_default

    plan = short_conv.plan(
        short_conv.Caps(
            device="cuda:0",
            mode="decode",
            channels=10240,
            kernel_size=4,
            max_tokens=4,
            max_seqs=1,
            max_state_slots=8,
            max_speculative_tokens=3,
        )
    )
    detected = SimpleNamespace(ordinal=0)
    job_cute_32 = plan._compile_jobs(
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        detected,
    )
    job_cute_128 = plan._compile_jobs(
        ShortConvConfig(backend="cute", block_c=128, token_block=1, num_warps=0),
        detected,
    )
    job_triton = plan._compile_jobs(
        ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=4),
        detected,
    )
    assert job_cute_32 != job_cute_128
    assert job_cute_128 != job_triton

    fp = TUNING.source_fingerprint
    assert isinstance(fp, str) and len(fp) == 64
    assert int(fp, 16) >= 0


def test_materialize_and_run_tensors_honor_selected_config_on_cpu(monkeypatch):
    compile_calls = []
    attached = []

    def fake_compile(query_payload, config_payload, ordinal):
        compile_calls.append((dict(query_payload), dict(config_payload), ordinal))
        return ("prog0",)

    monkeypatch.setattr(prep, "compile_pipeline", fake_compile)
    monkeypatch.setattr(prep, "load_programs", lambda programs: None)
    monkeypatch.setattr(
        prep,
        "attach_programs",
        lambda state, *programs: (attached.append((state.config, programs)), state)[1],
    )

    plan = short_conv.plan(
        short_conv.Caps(
            device="cuda:0",
            mode="decode",
            channels=256,
            kernel_size=4,
            max_tokens=4,
            max_seqs=1,
            max_state_slots=2,
            max_speculative_tokens=3,
        )
    )
    detected = SimpleNamespace(ordinal=0)

    cute_cfg = ShortConvConfig(backend="cute", block_c=128, token_block=1, num_warps=0)
    triton_cfg = ShortConvConfig(
        backend="triton", block_c=64, token_block=1, num_warps=2
    )

    state_cute = plan._materialize(SimpleNamespace(config=cute_cfg), detected)
    state_triton = plan._materialize(SimpleNamespace(config=triton_cfg), detected)

    assert state_cute.config == cute_cfg
    assert state_triton.config == triton_cfg
    assert [call[1] for call in compile_calls] == [
        cute_cfg.to_dict(),
        triton_cfg.to_dict(),
    ]
    assert [cfg for cfg, _ in attached] == [cute_cfg]

    launches = []

    class _FakeLauncher:
        def __init__(self, tag):
            self.tag = tag

        def __getitem__(self, grid):
            def _invoke(*args):
                launches.append((self.tag, grid, args))

            return _invoke

    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    prefill_cfg = ShortConvConfig(
        backend="triton", block_c=64, token_block=16, num_warps=2
    )
    tensors = dict(
        x=torch.empty((32, 256), dtype=torch.bfloat16),
        conv_weight=torch.empty((256, 4), dtype=torch.bfloat16),
        query_start_loc=torch.empty(3, dtype=torch.int32),
        state_slot_ids=torch.empty(2, dtype=torch.int64),
        state_is_fresh=torch.empty(2, dtype=torch.bool),
        num_accepted_tokens=torch.empty(2, dtype=torch.int32),
        request_is_prefill=torch.empty(2, dtype=torch.bool),
        num_seqs=torch.empty(1, dtype=torch.int32),
        num_tokens=torch.empty(1, dtype=torch.int32),
        conv_state=torch.empty((4, 256, 3), dtype=torch.bfloat16),
        out=torch.empty((32, 256), dtype=torch.bfloat16),
        gathered_state=torch.empty((2, 256, 3), dtype=torch.bfloat16),
        request_ids=torch.empty(32, dtype=torch.int32),
        conv_bias=None,
    )
    q_prefill = ShortConvQuery(
        mode="prefill",
        channels=256,
        kernel_size=4,
        dilation=1,
        max_tokens=32,
        max_seqs=2,
        max_state_slots=4,
        max_speculative_tokens=0,
        **prep.invocation_from_tensors(**tensors),
    )
    state_prefill = prep.PreparedShortConv(
        q_prefill,
        torch.device("cpu"),
        tuple(_FakeLauncher(tag) for tag in ("req", "prep", "conv", "upd")),
        config=prefill_cfg,
    )
    state_prefill.run_tensors(*(tensors[name] for name in prep.OPERANDS))

    assert launches[0][0] == "req" and launches[0][1] == (32, 1, 1)
    assert launches[1][0] == "prep" and launches[1][1] == (2, 4, 1)
    assert launches[1][2][-1] == 64
    assert launches[2][0] == "conv" and launches[2][1] == (2, 4, 1)
    assert launches[2][2][12] == 64
    assert launches[2][2][14] == 16
    assert launches[3][0] == "upd" and launches[3][1] == (2, 4, 1)
    assert launches[3][2][-2] == 64


def test_tuning_module_imports_cleanly_without_cutlass_or_cuda_init():
    repo_root = Path(__file__).resolve().parents[4]
    exp_root = repo_root / "flashinfer/experimental"
    script = """
import sys
class _BlockCutlass:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cutlass" or fullname.startswith("cutlass."):
            raise ModuleNotFoundError("cutlass blocked for CPU hygiene test")
        return None
sys.meta_path.insert(0, _BlockCutlass())
from b12x.preparation import DeviceIdentity
from b12x.sequence.short_conv._tuning import ShortConvQuery, TUNING
q = ShortConvQuery(
    mode="prefill",
    channels=10240,
    kernel_size=4,
    dilation=1,
    max_tokens=128,
    max_seqs=1,
    max_state_slots=8,
    max_speculative_tokens=3,
)
dev = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
choices = tuple(TUNING.choices(q, dev))
assert len(choices) == 4
assert len(TUNING.source_fingerprint) == 64
assert "cutlass" not in sys.modules
assert "triton" not in sys.modules
if "torch" in sys.modules:
    assert not sys.modules["torch"].cuda.is_initialized()
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{exp_root}:{repo_root}"
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_simulated_cpu_only_torch_raises_no_cuda_init(monkeypatch):
    def _fail_cuda(*args, **kwargs):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fail_cuda)
    monkeypatch.setattr(torch.cuda, "current_device", _fail_cuda)

    q = _query(mode="prefill", max_tokens=128, channels=10240)
    cfg = TUNING.default_config(q, None)
    assert cfg == ShortConvConfig(
        backend="triton", block_c=128, token_block=1, num_warps=4
    )
    assert len(tuple(TUNING.choices(q, None))) == 4
