"""CPU contract tests for FusedRouterTopK TuningContract, proportional sm_budget, DSMEM gating, and compile keys."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import attach_programs, plan_compilations
from b12x.moe import _fused_router_topk as mod
from b12x.moe import _fused_router_topk_tuning as tuning_mod
from b12x.moe._fused_router_topk_tuning import (
    FusedRouterTopKConfig,
    FusedRouterTopKQuery,
    TUNING,
    _fused_router_topk_compile_key,
    _select_warps,
    fused_router_topk_sm_budget,
    fused_router_topk_split_k,
)
from b12x.preparation import (
    CandidateResourceIneligibleError,
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    autotune_effort,
)


SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10-40")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10-44")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_84 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA RTX 5080")
SM120_128 = DeviceIdentity("nvidia", (12, 0), 128, "NVIDIA SM120-128")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000")
SM120_GC_16 = DeviceIdentity("nvidia", (12, 0), 16, "SM120 Green Context 16")
SM120_GC_24 = DeviceIdentity("nvidia", (12, 0), 24, "SM120 Green Context 24")
SM120_GC_32 = DeviceIdentity("nvidia", (12, 0), 32, "SM120 Green Context 32")


def test_tuning_module_imports_cleanly_without_cutlass_or_cuda_init() -> None:
    """_fused_router_topk_tuning must import without cutlass/cuda driver and never initialize CUDA."""
    code = """
import sys
import torch

sys.modules["cutlass"] = None
sys.modules["cutlass.cute"] = None
sys.modules["cuda"] = None
sys.modules["cuda.bindings"] = None
sys.modules["cuda.bindings.driver"] = None

from b12x.moe import _fused_router_topk_tuning as t

assert not torch.cuda.is_initialized()
fp = t.TUNING.source_fingerprint
assert isinstance(fp, str) and len(fp) == 64
assert t.fused_router_topk_sm_budget(384, 128) == 112
assert t.fused_router_topk_split_k(5120, 384, 170, allow_dsmem=True) == 4
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_proportional_sm_budget_and_split_k_monotonicity() -> None:
    """Proportional sm_budget eliminates the sm_count==128 cliff and stays monotonic across all SM counts."""
    key_sms = (16, 24, 32, 40, 44, 48, 64, 84, 96, 127, 128, 148, 170, 188)

    # Specifically verify no cliff at 127 -> 128 SMs.
    assert fused_router_topk_sm_budget(384, 127) == 112
    assert fused_router_topk_sm_budget(384, 128) == 112
    assert fused_router_topk_sm_budget(384, 127) <= fused_router_topk_sm_budget(
        384, 128
    )

    # Verify exact proportional reservation across representative SM counts.
    expected_e16 = {
        32: 28,
        40: 35,
        44: 39,
        48: 42,
        84: 74,
        128: 112,
        170: 154,
        188: 172,
    }
    for sms, expected in expected_e16.items():
        assert fused_router_topk_sm_budget(16, sms) == expected

    # Baseline split_k expectations preserved across representative SM12x SKUs.
    assert fused_router_topk_split_k(5120, 384, 188, allow_dsmem=False) == 5
    assert fused_router_topk_split_k(5120, 384, 170, allow_dsmem=True) == 4
    assert fused_router_topk_split_k(5120, 384, 170, allow_dsmem=False) == 5
    assert fused_router_topk_split_k(5120, 384, 84, allow_dsmem=True) == 2
    assert fused_router_topk_split_k(5120, 384, 48, allow_dsmem=True) == 1
    assert fused_router_topk_split_k(5120, 128, 48, allow_dsmem=True) == 4
    assert fused_router_topk_split_k(5120, 128, 48, allow_dsmem=False) == 5
    assert fused_router_topk_split_k(640, 384, 188, allow_dsmem=False) == 1

    # Strict non-decreasing monotonicity over 1..200 SMs across representative shapes.
    shapes = (
        (5120, 384),
        (5120, 128),
        (5120, 192),
        (4096, 256),
        (2560, 512),
        (2048, 256),
        (7168, 256),
        (640, 384),
        (384, 16),
    )
    for hidden, experts in shapes:
        prev_budget = 0
        prev_sk_false = 0
        prev_sk_true = 0
        for sms in range(1, 201):
            budget = fused_router_topk_sm_budget(experts, sms)
            sk_false = fused_router_topk_split_k(
                hidden, experts, sms, allow_dsmem=False
            )
            sk_true = fused_router_topk_split_k(hidden, experts, sms, allow_dsmem=True)
            assert budget >= prev_budget, (experts, sms, prev_budget, budget)
            assert sk_false >= prev_sk_false, (
                hidden,
                experts,
                sms,
                prev_sk_false,
                sk_false,
            )
            assert sk_true >= prev_sk_true, (
                hidden,
                experts,
                sms,
                prev_sk_true,
                sk_true,
            )
            prev_budget = budget
            prev_sk_false = sk_false
            prev_sk_true = sk_true

    # Verify monotonicity across the exact representative ladder as well.
    for hidden, experts in shapes:
        budgets = [fused_router_topk_sm_budget(experts, s) for s in key_sms]
        assert budgets == sorted(budgets)


def test_tuning_contract_metadata_fingerprint_and_validation() -> None:
    """Verify TuningContract schema versions, source_fingerprint, encode/decode, and error guards."""
    assert TUNING.component_id == "moe.fused_router_topk"
    assert TUNING.query_schema_version >= 22
    assert TUNING.config_schema_version >= 22
    fp = TUNING.source_fingerprint
    assert isinstance(fp, str) and len(fp) == 64
    assert replace(TUNING).source_fingerprint == fp

    cfg = FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10)
    roundtrip = TUNING.decode_config(FrozenMapping(TUNING.encode_config(cfg)))
    assert roundtrip == cfg

    with pytest.raises(ValueError, match="require split_k, use_dsmem, and warps"):
        FusedRouterTopKConfig.from_config(FrozenMapping({"split_k": 4}))
    with pytest.raises(TypeError, match="integers"):
        FusedRouterTopKConfig.from_config(
            FrozenMapping({"split_k": True, "use_dsmem": False, "warps": 8})
        )

    valid_q = FusedRouterTopKQuery(
        hidden=5120, experts=384, top_k=8, max_rows=32, dsmem_allowed=True
    )
    TUNING.validate_query(valid_q, SM120_170)
    TUNING.validate_query(valid_q, SM121_48)
    TUNING.validate_query(valid_q, None)

    # Reject pre-SM120 devices.
    sm100 = DeviceIdentity("nvidia", (10, 0), 148, "NVIDIA B200")
    with pytest.raises(ValueError, match="SM120 or newer"):
        TUNING.validate_query(valid_q, sm100)

    # Reject invalid geometry & bool-as-int traps.
    with pytest.raises(TypeError, match="hidden must be an int"):
        TUNING.validate_query(replace(valid_q, hidden=True), None)
    with pytest.raises(ValueError, match="positive multiple of 64"):
        TUNING.validate_query(replace(valid_q, hidden=5100), None)
    with pytest.raises(ValueError, match="experts must be in"):
        TUNING.validate_query(replace(valid_q, experts=2048), None)
    with pytest.raises(ValueError, match="top_k must be in"):
        TUNING.validate_query(replace(valid_q, top_k=33), None)
    with pytest.raises(ValueError, match="max_rows must be in"):
        TUNING.validate_query(replace(valid_q, max_rows=64), None)
    with pytest.raises(ValueError, match="unsupported score_func"):
        TUNING.validate_query(replace(valid_q, score_func="relu"), None)
    with pytest.raises(ValueError, match="correction bias dtype"):
        TUNING.validate_query(replace(valid_q, bias_dtype="float16"), None)

    # Reject illegal configs.
    with pytest.raises(ValueError, match="must divide"):
        TUNING.validate_config(
            valid_q,
            FusedRouterTopKConfig(split_k=3, use_dsmem=False, warps=1),
            SM120_170,
        )
    with pytest.raises(ValueError, match="warps="):
        TUNING.validate_config(
            valid_q,
            FusedRouterTopKConfig(split_k=4, use_dsmem=False, warps=8),
            SM120_170,
        )
    with pytest.raises(ValueError, match="warps="):
        TUNING.validate_config(
            valid_q,
            FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=20),
            SM120_170,
        )
    with pytest.raises(ValueError, match="DSMEM cluster split-K requires split_k"):
        TUNING.validate_config(
            valid_q,
            FusedRouterTopKConfig(split_k=5, use_dsmem=True, warps=8),
            SM120_170,
        )
    with pytest.raises(ValueError, match="exceeds device sm_count"):
        tiny_dev = DeviceIdentity("nvidia", (12, 0), 2, "tiny")
        TUNING.validate_config(
            valid_q,
            FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10),
            tiny_dev,
        )


@pytest.mark.parametrize(
    "device",
    [
        SM121_40,
        SM121_44,
        SM121_48,
        SM120_84,
        SM120_128,
        SM120_170,
        SM120_188,
        SM120_GC_16,
        SM120_GC_24,
        SM120_GC_32,
        None,
    ],
)
@pytest.mark.parametrize(
    "hidden,experts,top_k,max_rows",
    [
        (5120, 384, 8, 32),
        (5120, 128, 8, 16),
        (4096, 256, 6, 8),
        (2048, 256, 8, 24),
        (7168, 256, 8, 16),
        (640, 384, 8, 4),
        (64, 16, 2, 1),
    ],
)
def test_default_audit_off_invariants_across_devices_and_shapes(
    monkeypatch,
    device: DeviceIdentity | None,
    hidden: int,
    experts: int,
    top_k: int,
    max_rows: int,
) -> None:
    """default_config is valid, reachable in default and audit, and default <= audit everywhere."""
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    q_off = FusedRouterTopKQuery(
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        max_rows=max_rows,
        dsmem_allowed=True,
        autotune_effort="off",
    )
    q_default = replace(q_off, autotune_effort="default")
    q_audit = replace(q_off, autotune_effort="audit")

    cfg_off = TUNING.configure(q_off, device=device, search=False)
    default_cfg = cfg_off.default
    TUNING.validate_config(q_off, default_cfg, device)

    plan_default = TUNING.eligible_plan(q_default, device)
    plan_audit = TUNING.eligible_plan(q_audit, device)
    default_cfgs = [cfg for _, cfg in plan_default.candidates]
    audit_cfgs = [cfg for _, cfg in plan_audit.candidates]

    assert default_cfg in default_cfgs
    assert default_cfg in audit_cfgs
    assert set(default_cfgs).issubset(set(audit_cfgs))
    assert len(default_cfgs) == len(set(default_cfgs))
    assert len(audit_cfgs) == len(set(audit_cfgs))

    # Conservative off-mode invariants: SM121 and device=None never enable DSMEM by default.
    if device is None or device.compute_capability == (12, 1):
        assert default_cfg.use_dsmem is False


def test_effort_tiers_exact_behavior_sm120_and_sm121(monkeypatch) -> None:
    """Verify exact default vs audit vs off candidate behavior on SM120 and SM121."""
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    q_384 = FusedRouterTopKQuery(
        hidden=5120, experts=384, top_k=8, max_rows=32, autotune_effort="default"
    )
    q_384_audit = replace(q_384, autotune_effort="audit")

    # SM120 170-SM: baseline off default is (split_k=4, use_dsmem=True, warps=10).
    assert TUNING.default_config(q_384, SM120_170) == FusedRouterTopKConfig(
        split_k=4, use_dsmem=True, warps=10
    )
    sm120_default = [
        cfg for _, cfg in TUNING.eligible_plan(q_384, SM120_170).candidates
    ]
    sm120_audit = [
        cfg for _, cfg in TUNING.eligible_plan(q_384_audit, SM120_170).candidates
    ]
    assert len(sm120_default) < len(sm120_audit)
    assert len(sm120_default) <= 10
    # Default includes DSMEM split_k=4 and global-scratch split_k=5 (8 and 16 warps).
    assert FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10) in sm120_default
    assert FusedRouterTopKConfig(split_k=5, use_dsmem=False, warps=8) in sm120_default
    assert FusedRouterTopKConfig(split_k=5, use_dsmem=False, warps=16) in sm120_default
    # 8-CTA DSMEM clusters are audit-only (not default).
    assert all(not (c.use_dsmem and c.split_k == 8) for c in sm120_default)
    assert FusedRouterTopKConfig(split_k=8, use_dsmem=True, warps=10) in sm120_audit

    # SM121 48-SM GB10: off default stays conservative (split_k=1, use_dsmem=False, warps=8);
    # at max_rows=32 (> warps), default effort races warps=16 and 2-CTA DSMEM while pruning
    # 2-wave-saturating split_k=4 DSMEM (24*4 == 2*48) to audit.
    assert TUNING.default_config(q_384, SM121_48) == FusedRouterTopKConfig(
        split_k=1, use_dsmem=False, warps=8
    )
    sm121_default = [cfg for _, cfg in TUNING.eligible_plan(q_384, SM121_48).candidates]
    sm121_audit = [
        cfg for _, cfg in TUNING.eligible_plan(q_384_audit, SM121_48).candidates
    ]
    assert len(sm121_default) < len(sm121_audit)
    assert FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=8) in sm121_default
    assert FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=16) in sm121_default
    assert FusedRouterTopKConfig(split_k=2, use_dsmem=True, warps=10) in sm121_default
    assert (
        FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10) not in sm121_default
    )
    assert FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10) in sm121_audit

    # At small max_rows=8 on SM121 with split_k==1 baseline, default stays singleton (1, False, 8)
    # to prevent warm-L2 race selection of cold-DRAM-regressing multi-split or wide-warp schedules.
    q_384_m8 = replace(q_384, max_rows=8)
    assert [cfg for _, cfg in TUNING.eligible_plan(q_384_m8, SM121_48).candidates] == [
        FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=8)
    ]

    # On E=128 (n_blocks=8, split_k*4 = 32 < 2*SMs), SM121 admits 4-CTA DSMEM at max_rows=32
    # (> warps=10) and keeps max_rows=8 focused on split_k=2 without 4-CTA cluster overhead.
    q_128_m32 = FusedRouterTopKQuery(
        hidden=5120, experts=128, top_k=8, max_rows=32, autotune_effort="default"
    )
    q_128_m8 = replace(q_128_m32, max_rows=8)
    e128_m32 = [cfg for _, cfg in TUNING.eligible_plan(q_128_m32, SM121_48).candidates]
    e128_m8 = [cfg for _, cfg in TUNING.eligible_plan(q_128_m8, SM121_48).candidates]
    assert FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10) in e128_m32
    assert FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10) not in e128_m8
    assert FusedRouterTopKConfig(split_k=2, use_dsmem=True, warps=10) in e128_m8

    # SM121 40-SM and 44-SM stay conservative at off, prune split_k=4 DSMEM on E=384,
    # and require max_rows > 16 for multi-wave split_k=2 DSMEM over a split_k==1 baseline.
    q_384_m16 = replace(q_384, max_rows=16)
    for dev in (SM121_40, SM121_44):
        assert TUNING.default_config(q_384, dev) == FusedRouterTopKConfig(
            split_k=1, use_dsmem=False, warps=8
        )
        cfgs_m32 = [cfg for _, cfg in TUNING.eligible_plan(q_384, dev).candidates]
        cfgs_m16 = [cfg for _, cfg in TUNING.eligible_plan(q_384_m16, dev).candidates]
        assert FusedRouterTopKConfig(split_k=2, use_dsmem=True, warps=10) in cfgs_m32
        assert (
            FusedRouterTopKConfig(split_k=2, use_dsmem=True, warps=10) not in cfgs_m16
        )
        assert (
            FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10) not in cfgs_m32
        )

    # Small green context (16 SMs) with E=384 (24 n_blocks) excludes DSMEM from SM120 default.
    assert TUNING.default_config(q_384, SM120_GC_16) == FusedRouterTopKConfig(
        split_k=1, use_dsmem=False, warps=8
    )
    gc16_default = [
        cfg for _, cfg in TUNING.eligible_plan(q_384, SM120_GC_16).candidates
    ]
    assert all(not c.use_dsmem for c in gc16_default)

    # Context manager autotune_effort("audit") is captured by default_factory.
    with autotune_effort("audit"):
        q_ctx = FusedRouterTopKQuery(hidden=5120, experts=384, top_k=8, max_rows=32)
    assert q_ctx.autotune_effort == "audit"


def test_dsmem_kill_switch_in_tuning_and_compile(monkeypatch) -> None:
    """B12X_SM120_DSMEM_SPLIT=0 disables DSMEM in query capture, off, default, audit, and eager compile."""
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")

    q_killed = FusedRouterTopKQuery(
        hidden=5120, experts=384, top_k=8, max_rows=32, autotune_effort="default"
    )
    assert q_killed.dsmem_allowed is False
    assert TUNING.default_config(q_killed, SM120_170) == FusedRouterTopKConfig(
        split_k=5, use_dsmem=False, warps=8
    )

    for effort in ("default", "audit"):
        q = replace(q_killed, autotune_effort=effort)
        cfgs = [cfg for _, cfg in TUNING.eligible_plan(q, SM120_170).candidates]
        assert cfgs and all(not c.use_dsmem for c in cfgs)

    with pytest.raises(ValueError, match="disabled"):
        TUNING.validate_config(
            q_killed,
            FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10),
            SM120_170,
        )

    # Even if a query was constructed before the env var was set, the kill switch still wins.
    q_stale = FusedRouterTopKQuery(
        hidden=5120,
        experts=384,
        top_k=8,
        max_rows=32,
        dsmem_allowed=True,
        autotune_effort="audit",
    )
    cfgs_stale = [cfg for _, cfg in TUNING.eligible_plan(q_stale, SM120_170).candidates]
    assert cfgs_stale and all(not c.use_dsmem for c in cfgs_stale)

    # Eager compile_fused_router_topk(..., use_dsmem=True) also honors the kill switch.
    with pytest.raises(ValueError, match="B12X_SM120_DSMEM_SPLIT=0"):
        mod.compile_fused_router_topk(
            0, 5120, 384, 8, max_rows=32, split_k=4, use_dsmem=True
        )

    # Blank values treat the toggle as unset; unrecognized strings fail closed with ValueError.
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "   ")
    assert (
        FusedRouterTopKQuery(
            hidden=5120, experts=384, top_k=8, max_rows=32
        ).dsmem_allowed
        is True
    )
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "falsee")
    with pytest.raises(ValueError, match="invalid boolean env value"):
        FusedRouterTopKQuery(hidden=5120, experts=384, top_k=8, max_rows=32)
    with pytest.raises(ValueError, match="invalid boolean env value"):
        mod.compile_fused_router_topk(
            0, 5120, 384, 8, max_rows=32, split_k=4, use_dsmem=True
        )


def test_compile_key_and_cache_distinctness_across_knobs(monkeypatch) -> None:
    """Distinct (split_k, use_dsmem, warps, use_pdl, max_rows, bias_dtype) yield distinct keys."""
    base = dict(
        hidden=5120,
        experts=384,
        top_k=8,
        max_rows=32,
        split_k=4,
        warps=10,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_bias=False,
        has_valid_tokens=False,
        bias_is_bf16=False,
        use_pdl=True,
        use_dsmem=True,
    )
    k_base = _fused_router_topk_compile_key(**base)
    assert k_base != _fused_router_topk_compile_key(**{**base, "warps": 5})
    assert k_base != _fused_router_topk_compile_key(**{**base, "warps": 4})
    assert k_base != _fused_router_topk_compile_key(**{**base, "use_dsmem": False})
    assert k_base != _fused_router_topk_compile_key(**{**base, "split_k": 2})
    assert k_base != _fused_router_topk_compile_key(**{**base, "use_pdl": False})
    assert k_base != _fused_router_topk_compile_key(**{**base, "max_rows": 16})
    assert k_base != _fused_router_topk_compile_key(**{**base, "bias_is_bf16": True})
    assert k_base != _fused_router_topk_compile_key(**{**base, "score_func": "softmax"})

    # Verify compile_fused_router_topk passes resolved eff_warps to _compile_fused_router_topk_cached
    # so warps=None and explicit warps=default_warps share the same cache key, while different warps diverge.
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    recorded_keys: list[tuple[object, ...]] = []

    def _fake_cached(*args):
        recorded_keys.append(args)
        return SimpleNamespace(split_k=args[5], use_dsmem=args[13], warps=args[14])

    monkeypatch.setattr(mod, "_compile_fused_router_topk_cached", _fake_cached)
    monkeypatch.setattr(mod, "get_sm_version", lambda _ord: 120)
    monkeypatch.setattr(
        mod, "sm120_dsmem_cluster_feasible", lambda _ord, *, num_splits: True
    )
    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: True)

    r_auto_w = mod.compile_fused_router_topk(
        0, 5120, 384, 8, max_rows=32, split_k=4, use_dsmem=False
    )
    r_exp_w5 = mod.compile_fused_router_topk(
        0, 5120, 384, 8, max_rows=32, split_k=4, warps=5, use_dsmem=False
    )
    r_exp_w10 = mod.compile_fused_router_topk(
        0, 5120, 384, 8, max_rows=32, split_k=4, warps=10, use_dsmem=False
    )
    r_dsmem_w10 = mod.compile_fused_router_topk(
        0, 5120, 384, 8, max_rows=32, split_k=4, warps=10, use_dsmem=True
    )

    assert r_auto_w.warps == _select_warps(20, use_dsmem=False) == 5
    assert r_exp_w5.warps == 5
    assert r_exp_w10.warps == 10
    assert r_dsmem_w10.warps == 10
    assert recorded_keys[0] == recorded_keys[1]
    assert recorded_keys[1] != recorded_keys[2]
    assert recorded_keys[2] != recorded_keys[3]

    # FusedRouterTopKKernel validates explicit warps and sizes SharedStorage accurately.
    k16 = mod.FusedRouterTopKKernel(
        5120, 384, 8, max_rows=32, split_k=1, warps=16, use_dsmem=False
    )
    assert k16.warps == 16
    assert k16.chunks_per_warp == 5
    k_dsmem_5 = mod.FusedRouterTopKKernel(
        5120, 384, 8, max_rows=32, split_k=4, warps=5, use_dsmem=True
    )
    assert k_dsmem_5.warps == 5
    assert (
        mod._fused_router_dsmem_smem_bytes(5, 32)
        == k_dsmem_5._shared_storage_cls().size_in_bytes()
    )
    with pytest.raises(ValueError, match="warps="):
        mod.FusedRouterTopKKernel(5120, 384, 8, split_k=4, warps=8, use_dsmem=False)
    with pytest.raises(TypeError, match="warps must be an int"):
        mod.FusedRouterTopKKernel(5120, 384, 8, split_k=4, warps=True, use_dsmem=False)


def test_active_sm_count_and_cpu_safety(monkeypatch) -> None:
    """compile_fused_router_topk uses get_active_sm_count (green contexts) and supports_* is CPU-safe."""
    from b12x._lib.utils import device as device_utils

    # supports_fused_router_topk never crashes or initializes CUDA on CPU-only runs.
    assert (
        mod.supports_fused_router_topk(torch.device("cpu"), 16, 5120, 384, 8) is False
    )
    if not torch.cuda.is_available():
        assert (
            mod.supports_fused_router_topk(torch.device("cuda", 0), 16, 5120, 384, 8)
            is False
        )
        assert not torch.cuda.is_initialized()

    # Patch _device_utils.get_num_sm and _active_green_ctx_sm_count to verify active SM count flows cleanly.
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _dev: 170)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ord, stream=None: 48
    )
    monkeypatch.setattr(
        device_utils, "clamp_sm_count", lambda _ord, count, query_green_ctx=False: count
    )

    seen: list[tuple[int, bool, int]] = []

    def _fake_cached(*args):
        seen.append((args[5], args[13], args[14]))
        return SimpleNamespace(split_k=args[5], use_dsmem=args[13], warps=args[14])

    monkeypatch.setattr(mod, "_compile_fused_router_topk_cached", _fake_cached)
    r_gc = mod.compile_fused_router_topk(0, 5120, 384, 8, max_rows=32, use_dsmem=False)
    # Under a 48-SM green context (not physical 170 SMs), E=384 selects split_k=1 (not split_k=5).
    assert r_gc.split_k == 1
    assert r_gc.warps == 8
    assert seen == [(1, False, 8)]


def test_plan_fused_router_topk_compile_jobs_memory_and_ineligibility(
    monkeypatch,
) -> None:
    """Verify Plan compile_jobs, MemoryRequirements, zero-owner prepare_call, and DSMEM ineligibility."""
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)
    q = FusedRouterTopKQuery(
        hidden=5120, experts=384, top_k=8, max_rows=32, autotune_effort="default"
    )
    plan = mod.plan_fused_router_topk(q)
    detected = DetectedDevice(0, SM120_170)

    cfg_dsmem = FusedRouterTopKConfig(split_k=4, use_dsmem=True, warps=10)
    cfg_sk1 = FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=8)
    cfg_sk5 = FusedRouterTopKConfig(split_k=5, use_dsmem=False, warps=8)

    # Compile jobs normalize autotune_effort and dsmem_allowed and keep distinct config payloads.
    jobs_dsmem = plan._compile_jobs(cfg_dsmem, detected)
    jobs_sk5 = plan._compile_jobs(cfg_sk5, detected)
    assert len(jobs_dsmem) == 1
    assert len(jobs_sk5) == 1
    assert jobs_dsmem[0] != jobs_sk5[0]

    # MemoryRequirements: 0 bytes for DSMEM and split_k==1; exact partials bytes for global split_k>1.
    assert plan._memory_requirements(cfg_dsmem, detected).scratch_nbytes == 0
    assert plan._memory_requirements(cfg_sk1, detected).scratch_nbytes == 0
    expected_bytes = 24 * 5 * 32 * 16 * 4
    mem_sk5 = plan._memory_requirements(cfg_sk5, detected)
    assert len(mem_sk5.scratch) == 1
    assert mem_sk5.scratch[0].nbytes == expected_bytes
    assert mem_sk5.scratch[0].alignment == 16

    # SelectionCache query encoding separates dsmem_allowed=True vs False.
    q_disabled = replace(q, dsmem_allowed=False)
    assert TUNING.encode_query(q) != TUNING.encode_query(q_disabled)

    # Materialize converts infeasible DSMEM cluster checks into CandidateResourceIneligibleError.
    mod._compile_prepared_fused_router_topk.cache_clear()
    monkeypatch.setattr(
        mod, "sm120_dsmem_cluster_feasible", lambda _ord, *, num_splits: False
    )
    selection = SimpleNamespace(config=cfg_dsmem)
    with pytest.raises(CandidateResourceIneligibleError, match="not supported"):
        plan._materialize(selection, detected)

    # During planning(), compile_fused_router_topk defers live cluster feasibility checks.
    monkeypatch.setattr(
        mod,
        "_compile_fused_router_topk_cached",
        lambda *args: attach_programs(
            SimpleNamespace(split_k=args[5], use_dsmem=args[13], warps=args[14])
        ),
    )
    with plan_compilations():
        planned = mod._compile_prepared_fused_router_topk(
            TUNING.encode_query(
                replace(q, autotune_effort="default", dsmem_allowed=True)
            ),
            TUNING.encode_config(cfg_dsmem),
            0,
        )
    assert planned["router"].use_dsmem is True

    # Outside planning(), _prepared_dsmem_context_key separates live materialization from planning(),
    # so materialize re-checks live cluster feasibility and raises CandidateResourceIneligibleError.
    monkeypatch.setattr(mod, "get_active_sm_count", lambda _ord: 170)
    with pytest.raises(CandidateResourceIneligibleError, match="not supported"):
        plan._materialize(selection, detected)

    # Post-compile validate_launcher_dsmem_cluster failure also raises CandidateResourceIneligibleError.
    mod._compile_prepared_fused_router_topk.cache_clear()
    monkeypatch.setattr(
        mod, "sm120_dsmem_cluster_feasible", lambda _ord, *, num_splits: True
    )
    monkeypatch.setattr(
        mod, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: False
    )
    with pytest.raises(CandidateResourceIneligibleError, match="cannot launch"):
        plan._materialize(selection, detected)

    # Toggling B12X_SM120_DSMEM_SPLIT=0 mid-process invalidates cached DSMEM preparation entries.
    mod._compile_prepared_fused_router_topk.cache_clear()
    monkeypatch.setattr(mod, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: True)
    ok_dsmem = plan._materialize(selection, detected)
    assert ok_dsmem.use_dsmem is True
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")
    with pytest.raises(
        CandidateResourceIneligibleError, match="B12X_SM120_DSMEM_SPLIT=0"
    ):
        plan._materialize(selection, detected)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    # Successful materialization returns PreparedFusedRouterTopK with zero-owner prepare_call.
    mod._compile_prepared_fused_router_topk.cache_clear()
    state = plan._materialize(SimpleNamespace(config=cfg_sk5), detected)
    assert isinstance(state, mod.PreparedFusedRouterTopK)
    assert state.split_k == 5
    assert state.warps == 8
    assert state.use_dsmem is False
    assert state.partials_shape == (24, 5, 32, 16)
    assert state.counter_shape == (25,)
    dummy = torch.empty((1,), dtype=torch.float32)
    prepared_call = state.prepare_call(dummy, dummy, dummy, dummy, dummy, dummy, dummy)
    assert prepared_call.owners == ()


def test_validate_query_rejects_non_canonical_strings_and_enums() -> None:
    """validate_query strictly rejects uppercase, enum subclasses, and non-str values."""

    class _StrSub(str):
        pass

    valid_q = FusedRouterTopKQuery(hidden=5120, experts=384, top_k=8, max_rows=32)

    for bad_score in ("Sigmoid", "SOFTMAX", _StrSub("sigmoid"), 123):
        with pytest.raises(ValueError, match="unsupported score_func"):
            TUNING.validate_query(replace(valid_q, score_func=bad_score), None)

    for bad_bias in ("Float32", "bf16", _StrSub("float32"), None):
        with pytest.raises(ValueError, match="correction bias dtype"):
            TUNING.validate_query(replace(valid_q, bias_dtype=bad_bias), None)

    with pytest.raises(ValueError):
        FusedRouterTopKQuery(
            hidden=5120, experts=384, top_k=8, max_rows=32, autotune_effort="DEFAULT"
        )

    mutated = replace(valid_q)
    object.__setattr__(mutated, "autotune_effort", _StrSub("default"))
    with pytest.raises(ValueError, match="unsupported autotune_effort"):
        TUNING.validate_query(mutated, None)


def test_benchmark_call_weak_fixtures_and_cpu_only_torch_safety(monkeypatch) -> None:
    """Unclosed _fused_router_benchmark_call releases fixtures via WeakValueDictionary and supports_* survives CPU-only PyTorch."""
    import gc
    import weakref

    # Simulated CPU-only PyTorch: get_device_capability raises AssertionError if reached.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def _boom(_dev):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(torch.cuda, "get_device_capability", _boom)
    assert (
        mod.supports_fused_router_topk(torch.device("cuda", 0), 16, 5120, 384, 8)
        is False
    )

    # Unclosed _fused_router_benchmark_call on CPU synthetic state releases all tensors on GC.
    mod._BENCHMARK_FIXTURES.clear()
    q = FusedRouterTopKQuery(hidden=128, experts=16, top_k=4, max_rows=4)
    cfg = FusedRouterTopKConfig(split_k=1, use_dsmem=False, warps=2)
    fake_state = mod.PreparedFusedRouterTopK(
        query=q,
        config=cfg,
        device=torch.device("cpu"),
        runner=lambda *a, **kw: None,
    )
    call = mod._fused_router_benchmark_call(fake_state)
    assert call.owners == ()
    assert call.produce is not None
    assert len(mod._BENCHMARK_FIXTURES) == 1
    bundle = next(iter(mod._BENCHMARK_FIXTURES.values()))
    bundle_ref = weakref.ref(bundle)
    del bundle

    # Abandoning the call without calling call.close() still releases the fixture bundle.
    del call
    gc.collect()
    assert bundle_ref() is None
    assert len(mod._BENCHMARK_FIXTURES) == 0


@pytest.mark.parametrize(
    "hidden,experts,top_k,max_rows,rows,split_k,use_dsmem,warps",
    [
        (5120, 384, 8, 32, 1, 1, False, 16),
        (5120, 384, 8, 32, 32, 1, False, 16),
        (5120, 384, 8, 32, 16, 2, True, 10),
        (5120, 384, 8, 32, 32, 2, True, 10),
        (5120, 128, 8, 32, 24, 4, True, 10),
        (5120, 128, 8, 32, 32, 5, False, 16),
        (2048, 256, 8, 32, 32, 4, True, 8),
        (2560, 512, 10, 32, 24, 1, False, 10),
    ],
)
def test_gpu_explicit_warps_and_dsmem_parity_with_nan_prefill_and_cudagraph(
    hidden: int,
    experts: int,
    top_k: int,
    max_rows: int,
    rows: int,
    split_k: int,
    use_dsmem: bool,
    warps: int,
) -> None:
    """Verify GPU numerical parity (NaN-prefilled outputs vs FP32 ref) and 100x CUDAGraph replay."""
    from b12x._lib.compile_plan import load_programs
    from b12x.moe._shared.routing import route_topk

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    if not mod.supports_fused_router_topk(device, max_rows, hidden, experts, top_k):
        pytest.skip("SM12x required for fused router top-k")

    gen = torch.Generator(device=device).manual_seed(
        1000 + hidden + experts + rows + split_k + warps
    )
    x = (torch.randn((rows, hidden), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((experts, hidden), device=device, generator=gen) * 0.05).bfloat16()
    cb = (
        torch.randn((experts,), device=device, generator=gen, dtype=torch.float32) * 0.1
    )

    runner = mod.compile_fused_router_topk(
        device.index,
        hidden,
        experts,
        top_k,
        max_rows=max_rows,
        split_k=split_k,
        warps=warps,
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        bias_dtype=torch.float32,
        use_pdl=True,
        use_dsmem=use_dsmem,
    )
    load_programs(runner)
    assert runner.split_k == split_k
    assert runner.warps == warps
    assert runner.use_dsmem is use_dsmem

    partials = (
        torch.empty((0,), dtype=torch.float32, device=device)
        if (use_dsmem or split_k <= 1)
        else torch.empty(
            mod.fused_router_topk_partials_shape(max_rows, experts, split_k),
            dtype=torch.float32,
            device=device,
        )
    )
    counter = torch.zeros(
        mod.fused_router_topk_counter_shape(experts), dtype=torch.int32, device=device
    )
    logits = torch.full(
        (rows, experts), float("nan"), dtype=torch.float32, device=device
    )
    tl = torch.full((rows, top_k), float("nan"), dtype=torch.float32, device=device)
    ids = torch.full((rows, top_k), -1, dtype=torch.int32, device=device)
    rw = torch.full((rows, top_k), float("nan"), dtype=torch.float32, device=device)

    ref_logits = (x.float() @ w.float().T).contiguous()
    ref_tl = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    ref_ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
    ref_rw = torch.empty((rows, top_k), dtype=torch.float32, device=device)
    route_topk(
        ref_logits,
        ref_tl,
        ref_ids,
        ref_rw,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=cb,
        routed_scaling_factor=2.5,
    )

    def _call() -> None:
        runner(
            x,
            w,
            partials,
            counter,
            tl,
            ids,
            rw,
            router_logits=logits,
            correction_bias=cb,
            routed_scaling_factor=2.5,
        )

    _call()
    torch.cuda.synchronize(device)
    assert torch.all(counter == 0)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(tl).all()
    assert torch.isfinite(rw).all()
    torch.testing.assert_close(logits, ref_logits, atol=2e-3, rtol=2e-3)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(tl, ref_tl, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(rw, ref_rw, atol=2e-3, rtol=2e-3)

    # 100x CUDAGraph replay with zero allocations and counter self-reset.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call()
    torch.cuda.synchronize(device)
    alloc_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    for _ in range(100):
        ids.fill_(-1)
        tl.fill_(float("nan"))
        rw.fill_(float("nan"))
        graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == alloc_before
    assert torch.all(counter == 0)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(rw, ref_rw, atol=2e-3, rtol=2e-3)
    graph.reset()


def test_gpu_preparation_session_efforts_owners_and_active_sm_clamping(
    tmp_path,
) -> None:
    """Exercise PreparationSession.prepare() under off/default/audit, verify zero pinned owners, and clamp SMs."""
    import gc

    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.moe._shared.routing import route_topk
    from b12x.preparation import PreparationSession

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    if not mod.supports_fused_router_topk(device, 32, 2048, 256, 8):
        pytest.skip("SM12x required for fused router top-k")

    h, e, k, rows = 2048, 256, 8, 24
    gen = torch.Generator(device=device).manual_seed(4242)
    x = (torch.randn((rows, h), device=device, generator=gen) * 0.25).bfloat16()
    w = (torch.randn((e, h), device=device, generator=gen) * 0.05).bfloat16()
    cb = torch.randn((e,), device=device, generator=gen, dtype=torch.float32) * 0.1
    ref_logits = (x.float() @ w.float().T).contiguous()
    ref_tl = torch.empty((rows, k), dtype=torch.float32, device=device)
    ref_ids = torch.empty((rows, k), dtype=torch.int32, device=device)
    ref_rw = torch.empty((rows, k), dtype=torch.float32, device=device)
    route_topk(
        ref_logits,
        ref_tl,
        ref_ids,
        ref_rw,
        score_func="sigmoid",
        renormalize=True,
        correction_bias=cb,
        routed_scaling_factor=1.0,
    )

    for effort in ("off", "default", "audit"):
        q = FusedRouterTopKQuery(
            hidden=h,
            experts=e,
            top_k=k,
            max_rows=rows,
            autotune_effort=effort,
        )
        plan = mod.plan_fused_router_topk(q)
        counter = torch.zeros(
            mod.fused_router_topk_counter_shape(e), dtype=torch.int32, device=device
        )
        logits = torch.empty((rows, e), dtype=torch.float32, device=device)
        tl = torch.full((rows, k), float("nan"), dtype=torch.float32, device=device)
        ids = torch.full((rows, k), -1, dtype=torch.int32, device=device)
        rw = torch.full((rows, k), float("nan"), dtype=torch.float32, device=device)
        partials_by_shape: dict[tuple[int, ...], torch.Tensor] = {}

        def _make_call(state):
            buf = partials_by_shape.get(state.partials_shape)
            if buf is None:
                buf = torch.empty(
                    state.partials_shape, dtype=torch.float32, device=device
                )
                partials_by_shape[state.partials_shape] = buf
            counter.zero_()
            return state.prepare_call(
                x,
                w,
                buf,
                counter,
                tl,
                ids,
                rw,
                router_logits=logits,
                correction_bias=cb,
            )

        req = plan.request(name="router", prepare_call=_make_call)
        session = PreparationSession(device=device, cache_dir=tmp_path / effort)
        session.prepare((req,))
        assert plan.prepared.owners == ()
        state = plan.prepared.state
        partials = torch.empty(state.partials_shape, dtype=torch.float32, device=device)
        counter.zero_()
        ids.fill_(-1)
        rw.fill_(float("nan"))
        state.run(
            x,
            w,
            partials,
            counter,
            tl,
            ids,
            rw,
            router_logits=logits,
            correction_bias=cb,
        )
        torch.cuda.synchronize(device)
        assert torch.all(counter == 0)
        assert torch.equal(ids, ref_ids)
        torch.testing.assert_close(rw, ref_rw, atol=2e-3, rtol=2e-3)
        session.close()
        gc.collect()
        assert len(mod._BENCHMARK_FIXTURES) == 0

    # Clamped active SM counts (40, 44) flow cleanly through PreparationSession.
    for clamped_sms in (40, 44):
        with limit_active_sm_count(clamped_sms, device=device.index):
            q = FusedRouterTopKQuery(
                hidden=5120,
                experts=128,
                top_k=8,
                max_rows=16,
                autotune_effort="default",
            )
            plan = mod.plan_fused_router_topk(q)
            x_c = (
                torch.randn((16, 5120), device=device, generator=gen) * 0.25
            ).bfloat16()
            w_c = (
                torch.randn((128, 5120), device=device, generator=gen) * 0.05
            ).bfloat16()
            cb_c = (
                torch.randn((128,), device=device, generator=gen, dtype=torch.float32)
                * 0.1
            )
            counter_c = torch.zeros(
                mod.fused_router_topk_counter_shape(128),
                dtype=torch.int32,
                device=device,
            )
            logits_c = torch.empty((16, 128), dtype=torch.float32, device=device)
            tl_c = torch.empty((16, 8), dtype=torch.float32, device=device)
            ids_c = torch.empty((16, 8), dtype=torch.int32, device=device)
            rw_c = torch.empty((16, 8), dtype=torch.float32, device=device)
            req = plan.request(
                name="router",
                prepare_call=lambda st: st.prepare_call(
                    x_c,
                    w_c,
                    torch.empty(st.partials_shape, dtype=torch.float32, device=device),
                    counter_c,
                    tl_c,
                    ids_c,
                    rw_c,
                    router_logits=logits_c,
                    correction_bias=cb_c,
                ),
            )
            session = PreparationSession(
                device=device, cache_dir=tmp_path / f"sm_{clamped_sms}"
            )
            session.prepare((req,))
            assert plan.prepared.owners == ()
            assert plan.prepared.state.split_k in (2, 4, 5)
            session.close()
