# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-only tuning contract and search-level tests for paged NVFP4 prefill."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention import paged_nvfp4
from b12x.attention.paged_nvfp4 import _preparation, _tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    ParameterBinding,
    autotune_effort,
)

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_GREEN_24 = DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10 GreenCtx 24SM")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120 188SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA RTX 5090")
SM120_84 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA RTX 5080")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _query(**changes) -> _tuning.PagedNVFP4Query:
    return replace(
        _tuning.PagedNVFP4Query(
            kv_format="nvfp4_4o6k",
            num_q_heads=12,
            num_kv_heads=2,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            max_batch=1,
            max_q_per_req=256,
            window_left=-1,
            causal=True,
            has_sinks=False,
            sink_layout="head",
            has_factored_relative_bias=True,
            msa_block_sparse=False,
            autotune_effort="default",
        ),
        **changes,
    )


def test_paged_nvfp4_contract_knobs_and_version():
    assert _tuning.TUNING.candidate_contract_version == 3
    assert [(k.name, k.binding) for k in _tuning.TUNING.knobs] == [
        ("num_stages", ParameterBinding.COMPILE),
        ("split_kv", ParameterBinding.COMPILE),
    ]
    assert _tuning.TUNING.knobs[1].values == (False, True)


@pytest.mark.parametrize(
    "device",
    [
        SM121_40,
        SM121_44,
        SM121_48,
        SM121_GREEN_24,
        SM120_170,
        SM120_188,
        SM103_148,
        None,
    ],
)
@pytest.mark.parametrize(
    ("query_kwargs", "name"),
    [
        (
            {
                "num_q_heads": 12,
                "num_kv_heads": 2,
                "head_dim_qk": 128,
                "head_dim_vo": 128,
                "max_q_per_req": 256,
                "has_factored_relative_bias": True,
            },
            "d128_short_relbias",
        ),
        (
            {
                "num_q_heads": 12,
                "num_kv_heads": 2,
                "head_dim_qk": 128,
                "head_dim_vo": 128,
                "max_q_per_req": 4096,
                "has_factored_relative_bias": True,
            },
            "d128_wave_filled_relbias",
        ),
        (
            {
                "num_q_heads": 16,
                "num_kv_heads": 4,
                "head_dim_qk": 256,
                "head_dim_vo": 256,
                "max_q_per_req": 64,
                "has_factored_relative_bias": True,
                "has_sinks": True,
                "sink_layout": "row",
                "window_left": 1024,
            },
            "d256_swa_row_sinks_relbias",
        ),
        (
            {
                "kv_format": "nvfp4_4o6kv",
                "num_q_heads": 16,
                "num_kv_heads": 2,
                "head_dim_qk": 512,
                "head_dim_vo": 512,
                "page_size": 64,
                "max_q_per_req": 32,
                "has_factored_relative_bias": False,
            },
            "d512_short",
        ),
    ],
)
def test_paged_nvfp4_default_effort_races_stages_and_split_kv(
    device, query_kwargs, name
):
    del name
    q = _query(**query_kwargs)
    default = _tuning.default_config(q, device)
    sm_count = _tuning._device_sm_count(device)
    split_eligible, exp_work_slots, exp_partial_cap = _tuning.resolve_split_kv_config(
        q, sm_count
    )

    previous: set[_tuning.PagedNVFP4Config] = set()
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = _tuning.TUNING.parameter_space(active, device)
        default_assignment = FrozenMapping(
            {"num_stages": default.num_stages, "split_kv": default.split_kv}
        )
        space.validate(default_assignment)
        assert default_assignment in tuple(space.configurations())

        plan = _tuning.TUNING.eligible_plan(active, device)
        selected = [cfg for _, cfg in plan.candidates]
        assert default in selected
        assert previous <= set(selected)

        if effort == "off":
            assert selected == [default]
        else:
            expected_splits = (False, True) if split_eligible else (False,)
            assert len(selected) > 1
            assert len(selected) <= 6
            assert [(c.num_stages, c.split_kv) for c in selected] == [
                (stages, split)
                for stages in _tuning.STAGE_CHOICES
                for split in expected_splits
            ]

        for cfg in selected:
            _tuning.validate_config(active, cfg, device)
            assert (
                _tuning._stage_bytes(active, cfg.stage_rows, cfg.num_stages)
                + _tuning.SMEM_HEADROOM_BYTES
                <= _tuning.SMEM_LIMIT
            )
            specs = _preparation.scratch_specs(active, cfg, torch.device("cpu"))
            if cfg.split_kv:
                assert cfg.work_slots == exp_work_slots
                assert cfg.partial_rows_capacity == exp_partial_cap
                assert [s.name for s in specs] == [
                    "paged_nvfp4.split_o",
                    "paged_nvfp4.split_lse",
                ]
                assert specs[0].shape == (
                    exp_partial_cap,
                    active.num_q_heads,
                    active.head_dim_vo,
                )
            else:
                assert cfg.work_slots == 0
                assert cfg.partial_rows_capacity == 0
                assert specs == ()
        previous = set(selected)


def test_paged_nvfp4_off_effort_preserves_exact_defaults_and_dynamic_sm_scaling():
    # Verify exact default_config parity on SM121 variants, SM120, SM103, and device=None
    # with zero 48-SM hardcoding.
    q_split = _query(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        max_q_per_req=256,
        has_factored_relative_bias=False,
        autotune_effort="off",
    )
    for dev, expected_stages, expected_split, expected_slots in (
        (SM121_48, 3, True, 48),
        (SM121_44, 3, True, 44),
        (SM121_40, 3, True, 40),
        (SM121_GREEN_24, 3, True, 24),
        (SM120_84, 4, True, 84),
        (SM120_170, 4, True, 170),
        (SM120_188, 4, True, 188),
        (SM103_148, 4, True, 148),
        (None, 4, False, 0),
    ):
        cfg = _tuning.default_config(q_split, dev)
        assert cfg.num_stages == expected_stages
        assert cfg.split_kv is expected_split
        assert cfg.work_slots == expected_slots
        assert [c for _, c in _tuning.TUNING.choices(q_split, dev)] == [cfg]

    # Green Context 24-SM partition switches max_q=512 (32 q-tiles) to non-split
    # because 32 >= wave_slots(24), while 40/44/48-SM SM121 keep split_kv eligible.
    q_mid = replace(q_split, max_q_per_req=512, autotune_effort="default")
    assert _tuning.default_config(q_mid, SM121_GREEN_24).split_kv is False
    assert [c.split_kv for _, c in _tuning.TUNING.choices(q_mid, SM121_GREEN_24)] == [
        False,
        False,
        False,
    ]
    for sm121_dev in (SM121_40, SM121_44, SM121_48):
        cfg = _tuning.default_config(q_mid, sm121_dev)
        assert cfg.split_kv is True
        assert cfg.work_slots == sm121_dev.sm_count
        choices = [c for _, c in _tuning.TUNING.choices(q_mid, sm121_dev)]
        assert len(choices) == 6
        assert {c.split_kv for c in choices} == {False, True}


def test_paged_nvfp4_rejects_invalid_combos_and_smem_overflow(monkeypatch):
    # 1. MSA block-sparse rejects split_kv in validate_config, ParameterSpace, and choices.
    q_msa = _query(
        num_q_heads=16,
        num_kv_heads=4,
        max_q_per_req=64,
        has_factored_relative_bias=False,
        msa_block_sparse=True,
    )
    for effort in ("off", "default", "audit"):
        active = replace(q_msa, autotune_effort=effort)
        choices = [cfg for _, cfg in _tuning.TUNING.choices(active, SM121_48)]
        assert all(not cfg.split_kv for cfg in choices)
        with pytest.raises(ValueError, match="correctness"):
            _tuning.TUNING.parameter_space(active, SM121_48).validate(
                FrozenMapping({"num_stages": 3, "split_kv": True})
            )
    with pytest.raises(ValueError, match="MSA block-sparse"):
        _tuning.validate_config(
            q_msa,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=3,
                split_kv=True,
                work_slots=24,
                partial_rows_capacity=384,
            ),
            SM121_48,
        )

    # 2. Disallowed narrow sliding window (window_left + max_q_per_req <= page_size)
    # rejects split_kv in validate_config, ParameterSpace, and choices.
    q_narrow = _query(
        num_q_heads=16,
        num_kv_heads=2,
        page_size=128,
        max_q_per_req=64,
        window_left=63,
        has_factored_relative_bias=False,
    )
    for effort in ("off", "default", "audit"):
        active = replace(q_narrow, autotune_effort=effort)
        choices = [cfg for _, cfg in _tuning.TUNING.choices(active, SM120_188)]
        assert all(not cfg.split_kv for cfg in choices)
        with pytest.raises(ValueError, match="correctness"):
            _tuning.TUNING.parameter_space(active, SM120_188).validate(
                FrozenMapping({"num_stages": 4, "split_kv": True})
            )
    with pytest.raises(ValueError, match="sliding window"):
        _tuning.validate_config(
            q_narrow,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=True,
                work_slots=16,
                partial_rows_capacity=256,
            ),
            SM120_188,
        )

    # 3. Wave-filled query and device=None reject split_kv=True via ParameterSpace/_materialize.
    q_full = _query(max_q_per_req=4096)
    with pytest.raises(ValueError, match="correctness"):
        _tuning.TUNING.parameter_space(q_full, SM121_48).validate(
            FrozenMapping({"num_stages": 3, "split_kv": True})
        )
    with pytest.raises(ValueError, match="split_kv is not eligible"):
        _tuning._materialize(
            q_full, SM121_48, FrozenMapping({"num_stages": 3, "split_kv": True})
        )
    q_short = _query(max_q_per_req=256)
    with pytest.raises(ValueError, match="correctness"):
        _tuning.TUNING.parameter_space(q_short, None).validate(
            FrozenMapping({"num_stages": 4, "split_kv": True})
        )
    with pytest.raises(ValueError, match="split_kv is not eligible"):
        _tuning._materialize(
            q_short, None, FrozenMapping({"num_stages": 4, "split_kv": True})
        )

    # 4. Non-split config with non-zero work_slots / partial_rows_capacity is rejected.
    with pytest.raises(ValueError, match="non-split"):
        _tuning.validate_config(
            q_short,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=False,
                work_slots=16,
                partial_rows_capacity=256,
            ),
            SM121_48,
        )

    # 5. SMEM overflow prunes num_stages=4 from default_config, ParameterSpace, and choices.
    # For D=128 (stage_bytes=8192) + 2048 headroom: 3 stages = 26624 <= 28000 < 34816 (4 stages).
    monkeypatch.setattr(_tuning, "SMEM_LIMIT", 28_000)
    cfg_smem = _tuning.default_config(q_short, SM120_188)
    assert cfg_smem.num_stages == 3
    choices_smem = [cfg for _, cfg in _tuning.TUNING.choices(q_short, SM120_188)]
    assert {cfg.num_stages for cfg in choices_smem} == {2, 3}
    assert cfg_smem in choices_smem
    with pytest.raises(ValueError, match="correctness"):
        _tuning.TUNING.parameter_space(q_short, SM120_188).validate(
            FrozenMapping({"num_stages": 4, "split_kv": False})
        )
    with pytest.raises(ValueError, match="shared memory"):
        _tuning.validate_config(
            q_short,
            _tuning.PagedNVFP4Config(
                stage_rows=32,
                num_stages=4,
                split_kv=False,
                work_slots=0,
                partial_rows_capacity=0,
            ),
            SM120_188,
        )


def test_paged_nvfp4_compile_key_includes_knobs_and_excludes_effort():
    caps = paged_nvfp4.Caps(
        device="cuda:0",
        num_q_heads=12,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=256,
        has_factored_relative_bias=True,
    )
    plans = []
    for effort in ("off", "default", "audit"):
        with autotune_effort(effort):
            plans.append(paged_nvfp4.plan(caps))
    assert [p.query.autotune_effort for p in plans] == ["off", "default", "audit"]

    cfg_3_nosplit = _tuning.TUNING.lower(
        plans[1].query,
        SM121_48,
        FrozenMapping({"num_stages": 3, "split_kv": False}),
    )
    cfg_4_nosplit = _tuning.TUNING.lower(
        plans[1].query,
        SM121_48,
        FrozenMapping({"num_stages": 4, "split_kv": False}),
    )
    cfg_3_split = _tuning.TUNING.lower(
        plans[1].query,
        SM121_48,
        FrozenMapping({"num_stages": 3, "split_kv": True}),
    )
    assert _preparation._compile_key(
        plans[1].query, cfg_3_nosplit
    ) != _preparation._compile_key(plans[1].query, cfg_4_nosplit)
    assert _preparation._compile_key(
        plans[1].query, cfg_3_nosplit
    ) != _preparation._compile_key(plans[1].query, cfg_3_split)
    assert _preparation._compile_key(
        plans[0].query, cfg_3_split
    ) == _preparation._compile_key(plans[2].query, cfg_3_split)

    detected = SimpleNamespace(ordinal=0, identity=SM121_48)
    jobs = [p._compile_jobs(cfg_3_split, detected) for p in plans]
    assert all(job == jobs[0] for job in jobs)
