# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host-only contract tests for tunable paged_decode and relative_decode schedules."""

from __future__ import annotations

from dataclasses import replace
import os
import subprocess
import sys

import pytest
import torch

from b12x.attention._shared._relative_prep import compile_key as relative_compile_key
from b12x.attention.paged_decode import _preparation as pd_prep
from b12x.attention.paged_decode import _tuning as pd_tuning
from b12x.attention.relative_decode import _preparation as rd_prep
from b12x.attention.relative_decode import _tuning as rd_tuning
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    MemoryRequirements,
    ParameterBinding,
)
from b12x.preparation._ledger import LEGAL_COUNT_CARTESIAN_LIMIT

SM_DEVICES: tuple[tuple[DeviceIdentity, int], ...] = (
    (DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM"), 40),
    (DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM"), 44),
    (DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM"), 48),
    (DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080"), 84),
    (DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"), 170),
    (DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000"), 188),
)
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA SM103")


def _pd_query(**changes) -> pd_tuning.PagedDecodeQuery:
    return replace(
        pd_tuning.PagedDecodeQuery(
            kv_dtype="float8_e4m3fn",
            num_q_heads=32,
            num_kv_heads=4,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            max_batch=1,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            has_sinks=False,
            descale_layout="tensor",
            sm_count=48,
            autotune_effort="default",
        ),
        **changes,
    )


def _rd_query(**changes) -> rd_tuning.RelativeDecodeQuery:
    max_batch = changes.get("max_batch", 4)
    max_q_per_req = changes.get("max_q_per_req", 1)
    is_window = changes.get("is_window", True)
    page_or_window = changes.get("page_or_window", 1024 if is_window else 128)
    window_left = changes.get(
        "window_left", (page_or_window - max_q_per_req) if is_window else -1
    )
    return replace(
        rd_tuning.RelativeDecodeQuery(
            num_q_heads=32,
            num_kv_heads=4,
            head_dim=128,
            is_window=is_window,
            commit_ring=is_window,
            page_or_window=page_or_window,
            window_left=window_left,
            rel_extent=1024,
            max_batch=max_batch,
            max_q_per_req=max_q_per_req,
            max_total_q=max_batch * max_q_per_req,
            sm_count=48,
            autotune_effort="default",
        ),
        **changes,
    )


# ---------------------------------------------------------------------------
# paged_decode: runtime max_splits wave ladder + stage_rows (16, 32)
# ---------------------------------------------------------------------------


def test_paged_decode_knob_bindings_and_versions() -> None:
    assert pd_tuning.TUNING.candidate_contract_version == 12
    assert pd_tuning.TUNING.query_schema_version == 30
    assert pd_tuning.TUNING.config_schema_version == 22
    assert [(k.name, k.binding) for k in pd_tuning.TUNING.knobs] == [
        ("head_splits", ParameterBinding.COMPILE),
        ("split_kv", ParameterBinding.COMPILE),
        ("max_splits", ParameterBinding.RUNTIME),
        ("stage_rows", ParameterBinding.COMPILE),
        ("num_stages", ParameterBinding.COMPILE),
    ]
    max_splits_knob = next(k for k in pd_tuning.TUNING.knobs if k.name == "max_splits")
    assert max_splits_knob.when == FrozenMapping({"split_kv": True})
    assert max_splits_knob.otherwise == 1


@pytest.mark.parametrize("device,sm_count", SM_DEVICES)
def test_paged_decode_wave_ladder_and_stage_rows_across_sm_counts(
    device: DeviceIdentity, sm_count: int
) -> None:
    # Low-batch full-context decode: default effort races half-wave, 1-wave floor/ceil,
    # and 2-wave max_splits plus stage_rows=32 while keeping effort="off" invariant.
    q = _pd_query(max_batch=1, num_q_heads=32, num_kv_heads=4, sm_count=sm_count)
    base = pd_tuning.default_config(q, device)
    assert base.stage_rows == 16
    assert base.split_kv is True
    assert base.max_splits == sm_count // 4

    off_cfgs = [
        cfg
        for _, cfg in pd_tuning.TUNING.choices(
            replace(q, autotune_effort="off"), device
        )
    ]
    assert off_cfgs == [base]

    def_entries = tuple(pd_tuning.TUNING.choices(q, device))
    def_cfgs = [cfg for _, cfg in def_entries]
    assert base in def_cfgs
    assert {cfg.stage_rows for cfg in def_cfgs} == {16, 32}

    hs1_s16_splits = {
        cfg.max_splits
        for cfg in def_cfgs
        if cfg.head_splits == 1
        and cfg.stage_rows == 16
        and cfg.num_stages == base.num_stages
    }
    expected_rungs = {
        1,
        max(2, base.max_splits // 2),
        base.max_splits,
        min(pd_tuning.MAX_SPLITS, max(2, (sm_count + 3) // 4)),
        min(pd_tuning.MAX_SPLITS, max(2, (2 * sm_count) // 4)),
    }
    assert expected_rungs <= hs1_s16_splits

    # stage_rows=32 uses matched SMEM-legal num_stages (base.num_stages // 2 = 8)
    # and shares the same split-KV wave ladder on base.head_splits.
    s32_cfgs = [cfg for cfg in def_cfgs if cfg.stage_rows == 32]
    assert {cfg.head_splits for cfg in s32_cfgs} == {base.head_splits}
    assert {cfg.num_stages for cfg in s32_cfgs} == {8}
    assert {cfg.max_splits for cfg in s32_cfgs} == expected_rungs

    # Runtime max_splits variations must keep compiled cubin count <= 8.
    compile_keys = {pd_prep._compile_key(q, cfg) for cfg in def_cfgs}
    assert len(compile_keys) <= 8

    # All default assignments validate cleanly in audit space and satisfy 256 MiB cap.
    q_audit = replace(q, autotune_effort="audit")
    audit_space = pd_tuning.TUNING.parameter_space(q_audit, device)
    for assign, cfg in def_entries:
        audit_space.validate(assign)
        assert pd_tuning.TUNING.lower(q_audit, device, assign) == cfg
        specs = pd_prep.scratch_specs(q, cfg, torch.device("cpu"))
        assert MemoryRequirements(scratch=specs).scratch_nbytes <= 256 << 20


@pytest.mark.parametrize(
    "sm_count,batch,hkv,expected_orphan_splits",
    [
        (40, 6, 4, {1, 2, 3}),  # work=24 < 40, floor=1, 2*40//24=3
        (44, 6, 4, {1, 2, 3}),  # work=24 < 44, floor=1, 2*44//24=3
        (48, 8, 4, {1, 2, 3}),  # work=32 < 48, floor=1, 2*48//32=3
        (84, 32, 2, {1, 2}),  # work=64 < 84, floor=1, 2*84//64=2
        (170, 48, 2, {1, 2, 3}),  # work=96 < 170, floor=1, 2*170//96=3
        (188, 64, 2, {1, 2}),  # work=128 < 188, floor=1, 2*188//128=2
    ],
)
def test_paged_decode_orphan_zone_unlocks_multiwave_splits_without_changing_off(
    sm_count: int, batch: int, hkv: int, expected_orphan_splits: set[int]
) -> None:
    cc = (12, 1) if sm_count <= 48 else (12, 0)
    dev = DeviceIdentity("nvidia", cc, sm_count, f"sm{cc[0]}{cc[1]}-{sm_count}")
    q = _pd_query(
        num_q_heads=hkv * 8,
        num_kv_heads=hkv,
        max_batch=batch,
        sm_count=sm_count,
    )
    base = pd_tuning.default_config(q, dev)
    assert (base.split_kv, base.max_splits, base.head_splits) == (False, 1, 1)
    assert [
        cfg
        for _, cfg in pd_tuning.TUNING.choices(replace(q, autotune_effort="off"), dev)
    ] == [base]

    def_cfgs = [cfg for _, cfg in pd_tuning.TUNING.choices(q, dev)]
    hs1_s16_splits = {
        cfg.max_splits
        for cfg in def_cfgs
        if cfg.head_splits == 1
        and cfg.stage_rows == 16
        and cfg.num_stages == base.num_stages
    }
    assert hs1_s16_splits == expected_orphan_splits
    assert all(not cfg.split_kv or cfg.max_splits >= 2 for cfg in def_cfgs)


def test_paged_decode_ceil_wave_rung_on_non_divisible_sm_counts() -> None:
    # 44 SMs with work=16: floor(44/16)=2 (32 CTAs, 12 SMs idle), ceil(44/16)=3 (48 CTAs),
    # 2-wave floor = 2*44//16 = 5.
    dev_44 = SM_DEVICES[1][0]
    q = _pd_query(max_batch=4, num_q_heads=32, num_kv_heads=4, sm_count=44)
    base = pd_tuning.default_config(q, dev_44)
    assert (base.split_kv, base.max_splits) == (True, 2)
    def_cfgs = [cfg for _, cfg in pd_tuning.TUNING.choices(q, dev_44)]
    hs1_splits = {
        cfg.max_splits
        for cfg in def_cfgs
        if cfg.head_splits == 1
        and cfg.stage_rows == 16
        and cfg.num_stages == base.num_stages
    }
    assert hs1_splits == {1, 2, 3, 5}


def test_paged_decode_runtime_max_splits_preserves_compile_key_and_stage_rows_distinct() -> (
    None
):
    dev = SM_DEVICES[2][0]
    q = _pd_query(
        kv_dtype="bfloat16",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        max_batch=2,
        sm_count=48,
        autotune_effort="audit",
    )
    space = pd_tuning.TUNING.parameter_space(q, dev)
    by_compile_assign: dict[object, set[tuple]] = {}
    seen_equiv: set[tuple] = set()
    stage_rows_keys: dict[int, set[tuple]] = {16: set(), 32: set()}
    for assignment, cfg in pd_tuning.TUNING.choices(q, dev):
        ekey = pd_tuning._equivalence_key(q, dev, cfg)
        assert ekey not in seen_equiv
        seen_equiv.add(ekey)
        c_assign = space.compile_assignment(assignment)
        c_key = pd_prep._compile_key(q, cfg)
        by_compile_assign.setdefault(c_assign, set()).add(c_key)
        stage_rows_keys[cfg.stage_rows].add(c_key)

    assert by_compile_assign
    # Every RUNTIME max_splits variation for a fixed compile_assignment shares one compile_key.
    for c_assign, keys in by_compile_assign.items():
        assert len(keys) == 1, (
            f"compile_key drifted across runtime max_splits: {c_assign}"
        )

    # Distinct compile_assignments map to distinct compile_keys (no silent cubin aliasing).
    all_keys = [next(iter(keys)) for keys in by_compile_assign.values()]
    assert len(all_keys) == len(set(all_keys))
    # stage_rows=16 and stage_rows=32 never alias one cubin.
    assert stage_rows_keys[16] and stage_rows_keys[32]
    assert stage_rows_keys[16].isdisjoint(stage_rows_keys[32])


def test_paged_decode_msa_caps_audit_max_splits_and_exposes_stage_rows_32() -> None:
    dev = SM_DEVICES[5][0]
    q = _pd_query(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=1,
        sm_count=188,
        msa_block_sparse=True,
        autotune_effort="audit",
    )
    space = pd_tuning.TUNING.parameter_space(q, dev)
    max_useful = q.max_q_per_req * (
        pd_tuning.MSA_TOPK * pd_tuning.MSA_BLOCK_TOKENS // 64
    )
    knobs = {k.name: k for k in space.knobs}
    assert max(knobs["max_splits"].values) == max_useful
    assert knobs["stage_rows"].values == (16, 32)
    def_cfgs = [
        cfg
        for _, cfg in pd_tuning.TUNING.choices(
            replace(q, autotune_effort="default"), dev
        )
    ]
    assert {cfg.stage_rows for cfg in def_cfgs} == {16, 32}
    assert all(cfg.max_splits <= max_useful for cfg in def_cfgs)


# ---------------------------------------------------------------------------
# relative_decode: base // 2 + joint (warps, split_kv, max_splits) + full audit
# ---------------------------------------------------------------------------


def test_relative_decode_knob_bindings_and_versions() -> None:
    assert rd_tuning.TUNING.candidate_contract_version == 3
    assert rd_tuning.TUNING.query_schema_version == 1
    assert rd_tuning.TUNING.config_schema_version == 1
    assert [(k.name, k.binding) for k in rd_tuning.TUNING.knobs] == [
        ("num_consumer_warps", ParameterBinding.COMPILE),
        ("num_stages", ParameterBinding.COMPILE),
        ("split_kv", ParameterBinding.COMPILE),
        ("max_splits", ParameterBinding.RUNTIME),
        ("min_tiles_per_split", ParameterBinding.COMPILE),
    ]
    max_splits_knob = next(k for k in rd_tuning.TUNING.knobs if k.name == "max_splits")
    assert max_splits_knob.when == FrozenMapping({"split_kv": True})
    assert max_splits_knob.otherwise == 1
    min_tiles_knob = next(
        k for k in rd_tuning.TUNING.knobs if k.name == "min_tiles_per_split"
    )
    assert min_tiles_knob.when == FrozenMapping({"split_kv": True})
    assert min_tiles_knob.otherwise is None


@pytest.mark.parametrize("device,sm_count", SM_DEVICES)
@pytest.mark.parametrize("is_window", [True, False])
def test_relative_decode_base_half_rung_and_joint_warp_split_racing(
    device: DeviceIdentity, sm_count: int, is_window: bool
) -> None:
    q = _rd_query(is_window=is_window, max_batch=1, max_q_per_req=1, sm_count=sm_count)
    base = rd_tuning.TUNING.default_config(q, device)
    assert base.max_splits == min(rd_tuning.MAX_SPLITS, sm_count // 4)
    assert base.split_kv is True

    # effort="off" remains exact singleton default_config.
    off_cfgs = [
        cfg
        for _, cfg in rd_tuning.TUNING.choices(
            replace(q, autotune_effort="off"), device
        )
    ]
    assert off_cfgs == [base]

    def_entries = tuple(rd_tuning.TUNING.choices(q, device))
    def_cfgs = [cfg for _, cfg in def_entries]
    assert base in def_cfgs

    expected_half = max(2, base.max_splits // 2)
    expected_2x = min(rd_tuning.MAX_SPLITS, base.max_splits * 2)
    expected_ceil = min(rd_tuning.MAX_SPLITS, max(2, (sm_count + 3) // 4))
    expected_splits = {1, expected_half, base.max_splits, expected_ceil, expected_2x}

    # Joint (num_consumer_warps, split_kv, max_splits): every default warp in {1, 2, 4}
    # races every split rung (including unsplit and base // 2) at base.num_stages.
    for ncw in (1, 2, 4):
        ncw_splits = {
            cfg.max_splits
            for cfg in def_cfgs
            if cfg.num_consumer_warps == ncw and cfg.num_stages == base.num_stages
        }
        assert ncw_splits == expected_splits

    # Compiled cubins stay <= 7 despite racing all joint (warp, split_kv, max_splits) pairs.
    compile_keys = {relative_compile_key(rd_tuning.TUNING, q, cfg) for cfg in def_cfgs}
    assert len(compile_keys) <= 7

    # Every default assignment is legal under audit and stays <= 256 MiB scratch.
    q_audit = replace(q, autotune_effort="audit")
    audit_space = rd_tuning.TUNING.parameter_space(q_audit, device)
    for assign, cfg in def_entries:
        audit_space.validate(assign)
        assert rd_tuning.TUNING.lower(q_audit, device, assign) == cfg
        specs = rd_prep.scratch_specs(q, cfg, torch.device("cpu"))
        assert MemoryRequirements(scratch=specs).scratch_nbytes <= 256 << 20


def test_relative_decode_ceil_wave_and_orphan_zone_rungs() -> None:
    # 44-SM with batch=4, Hkv=4 (ctas=16): base=2, ceil(44/16)=3, 2*base=4.
    dev_44 = SM_DEVICES[1][0]
    q44 = _rd_query(is_window=True, max_batch=4, max_q_per_req=1, sm_count=44)
    base44 = rd_tuning.TUNING.default_config(q44, dev_44)
    assert (base44.split_kv, base44.max_splits) == (True, 2)
    cfgs44 = [cfg for _, cfg in rd_tuning.TUNING.choices(q44, dev_44)]
    assert {cfg.max_splits for cfg in cfgs44} == {1, 2, 3, 4}

    # 48-SM orphan zone with batch=8, Hkv=4 (ctas=32 < 48): base=1 (unsplit),
    # default races {1, 2, 3} jointly across warps {1, 2, 4}.
    dev_48 = SM_DEVICES[2][0]
    q_orphan = _rd_query(is_window=False, max_batch=8, max_q_per_req=1, sm_count=48)
    base_orphan = rd_tuning.TUNING.default_config(q_orphan, dev_48)
    assert (base_orphan.split_kv, base_orphan.max_splits) == (False, 1)
    cfgs_orphan = [cfg for _, cfg in rd_tuning.TUNING.choices(q_orphan, dev_48)]
    for ncw in (1, 2, 4):
        assert {
            cfg.max_splits
            for cfg in cfgs_orphan
            if cfg.num_consumer_warps == ncw
            and cfg.num_stages == base_orphan.num_stages
        } == {1, 2, 3}


def test_relative_decode_audit_full_domain_and_runtime_compile_key_invariance() -> None:
    dev = SM_DEVICES[2][0]
    q = _rd_query(
        is_window=True,
        max_batch=2,
        max_q_per_req=1,
        sm_count=48,
        autotune_effort="audit",
    )
    space = rd_tuning.TUNING.parameter_space(q, dev)
    by_compile_assign: dict[object, set[tuple]] = {}
    seen_equiv: set[tuple] = set()
    warps_seen: set[int] = set()
    stages_seen: set[int] = set()
    splits_seen: set[int] = set()
    unsplit_min_tiles: set[int] = set()
    split_min_tiles: set[int] = set()

    for assignment, cfg in rd_tuning.TUNING.choices(q, dev):
        rd_tuning.TUNING.validate_config(q, cfg, dev)
        ekey = rd_tuning._equivalence_key(q, dev, cfg)
        assert ekey not in seen_equiv
        seen_equiv.add(ekey)
        warps_seen.add(cfg.num_consumer_warps)
        stages_seen.add(cfg.num_stages)
        splits_seen.add(cfg.max_splits)
        if cfg.split_kv:
            split_min_tiles.add(cfg.min_tiles_per_split)
        else:
            unsplit_min_tiles.add(cfg.min_tiles_per_split)
        c_assign = space.compile_assignment(assignment)
        c_key = relative_compile_key(rd_tuning.TUNING, q, cfg)
        by_compile_assign.setdefault(c_assign, set()).add(c_key)

    plan = rd_tuning.TUNING.eligible_plan(q, dev)
    assert plan.cartesian_count <= LEGAL_COUNT_CARTESIAN_LIMIT
    assert plan.legal_count == len(seen_equiv)
    assert warps_seen == set(range(1, 9))
    assert stages_seen == set(range(2, 25))
    assert splits_seen == {1, *rd_tuning._AUDIT_SPLIT_GRID}
    assert unsplit_min_tiles == {2}
    assert split_min_tiles == {1, 2}

    # Every RUNTIME max_splits variation for a fixed compile_assignment shares one compile_key.
    for c_assign, keys in by_compile_assign.items():
        assert len(keys) == 1, (
            f"compile_key drifted across runtime max_splits: {c_assign}"
        )

    # Distinct compile_assignments map to distinct compile_keys (no silent cubin aliasing).
    all_keys = [next(iter(keys)) for keys in by_compile_assign.values()]
    assert len(all_keys) == len(set(all_keys))


@pytest.mark.parametrize(
    "device,sm_count",
    [
        (SM_DEVICES[3][0], 48),  # SM120 84-SM with sm_count=48 -> work=32, floor=1
        (SM_DEVICES[5][0], 48),  # SM120 188-SM with sm_count=48 -> work=32, floor=1
        (SM103_148, 48),  # SM103 with sm_count=48 -> work=32, floor=1
        (None, 48),  # device=None fallback -> work=32, floor=1
    ],
)
def test_paged_decode_base_single_split_preserves_1d_stage_search_on_unsplit_anchor(
    device: DeviceIdentity | None, sm_count: int
) -> None:
    q = _pd_query(
        kv_dtype="float8_e4m3fn",
        num_q_heads=32,
        num_kv_heads=4,
        max_batch=8,
        max_q_per_req=1,
        sm_count=sm_count,
    )
    base = pd_tuning.default_config(q, device)
    assert (base.split_kv, base.max_splits, base.stage_rows, base.num_stages) == (
        True,
        1,
        16,
        16,
    )

    off_cfgs = [
        cfg
        for _, cfg in pd_tuning.TUNING.choices(
            replace(q, autotune_effort="off"), device
        )
    ]
    assert off_cfgs == [base]

    def_cfgs = [cfg for _, cfg in pd_tuning.TUNING.choices(q, device)]
    assert base in def_cfgs
    assert {cfg.num_stages for cfg in def_cfgs if cfg.stage_rows == 16} == {8, 16, 24}
    assert {
        cfg.num_stages
        for cfg in def_cfgs
        if cfg.stage_rows == 16
        and cfg.head_splits == base.head_splits
        and not cfg.split_kv
    } == {8, 16, 24}


def test_paged_decode_materialize_recomputes_omitted_max_splits_and_honors_explicit() -> (
    None
):
    dev = SM_DEVICES[5][0]
    q = _pd_query(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=64,
        num_kv_heads=1,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=1,
        sm_count=188,
    )
    base = pd_tuning.default_config(q, dev)
    assert base.split_kv is True
    assert base.head_splits == 1

    # Partial choice overriding head_splits without max_splits recomputes _split_budget.
    recomputed = pd_tuning.TUNING.materialize(q, dev, {"head_splits": 4})
    assert recomputed.head_splits == 4
    assert recomputed.split_kv is True
    assert recomputed.max_splits == pd_tuning._split_budget(q, 4)
    assert recomputed.max_splits != base.max_splits

    # Explicit max_splits in the choice dict is preserved verbatim.
    explicit = pd_tuning.TUNING.materialize(q, dev, {"head_splits": 4, "max_splits": 6})
    assert explicit.head_splits == 4
    assert explicit.split_kv is True
    assert explicit.max_splits == 6

    # Unsplit choice always canonicalizes max_splits to 1.
    unsplit = pd_tuning.TUNING.materialize(
        q, dev, {"head_splits": 4, "split_kv": False}
    )
    assert unsplit.split_kv is False
    assert unsplit.max_splits == 1


def test_audit_cartesian_count_stays_within_ledger_limit() -> None:
    pd_cases = [
        # FP8 group_size=64 (5 head_splits), SM120 188-SM
        (
            SM_DEVICES[5][0],
            _pd_query(
                kv_dtype="float8_e4m3fn",
                num_q_heads=64,
                num_kv_heads=1,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=64,
                max_batch=1,
                sm_count=188,
                autotune_effort="audit",
            ),
        ),
        # NVFP4 D=128 group_size=64 (5 head_splits), 40-SM & 188-SM
        (
            SM_DEVICES[0][0],
            _pd_query(
                kv_dtype="nvfp4_4o6k",
                num_q_heads=64,
                num_kv_heads=1,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=1,
                sm_count=40,
                autotune_effort="audit",
            ),
        ),
        (
            SM_DEVICES[5][0],
            _pd_query(
                kv_dtype="nvfp4_4o6k",
                num_q_heads=64,
                num_kv_heads=1,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=1,
                sm_count=188,
                autotune_effort="audit",
            ),
        ),
        # BF16 D=64 group_size=64 (maximum SMEM-legal stages)
        (
            SM_DEVICES[4][0],
            _pd_query(
                kv_dtype="bfloat16",
                num_q_heads=64,
                num_kv_heads=1,
                head_dim_qk=64,
                head_dim_vo=64,
                page_size=64,
                max_batch=1,
                sm_count=170,
                autotune_effort="audit",
            ),
        ),
        # MSA block-sparse NVFP4
        (
            SM_DEVICES[5][0],
            _pd_query(
                kv_dtype="nvfp4_4o6k",
                num_q_heads=16,
                num_kv_heads=2,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=1,
                sm_count=188,
                msa_block_sparse=True,
                autotune_effort="audit",
            ),
        ),
    ]
    for dev, q_audit in pd_cases:
        plan = pd_tuning.TUNING.eligible_plan(q_audit, dev)
        assert plan.cartesian_count <= LEGAL_COUNT_CARTESIAN_LIMIT
        assert plan.legal_count is not None and plan.legal_count > 0
        q_default = replace(q_audit, autotune_effort="default")
        default_cfgs = {cfg for _, cfg in pd_tuning.TUNING.choices(q_default, dev)}
        audit_space = pd_tuning.TUNING.parameter_space(q_audit, dev)
        for assign, cfg in pd_tuning.TUNING.choices(q_default, dev):
            audit_space.validate(assign)
            assert pd_tuning.TUNING.lower(q_audit, dev, assign) == cfg
        assert pd_tuning.default_config(q_default, dev) in default_cfgs

    for dev, sm_count in SM_DEVICES:
        for is_window in (True, False):
            q_audit = _rd_query(
                is_window=is_window,
                num_q_heads=32,
                num_kv_heads=4,
                max_batch=1,
                max_q_per_req=1,
                sm_count=sm_count,
                autotune_effort="audit",
            )
            plan = rd_tuning.TUNING.eligible_plan(q_audit, dev)
            assert plan.cartesian_count <= LEGAL_COUNT_CARTESIAN_LIMIT
            assert plan.legal_count is not None and plan.legal_count > 0
            q_default = replace(q_audit, autotune_effort="default")
            audit_space = rd_tuning.TUNING.parameter_space(q_audit, dev)
            for assign, cfg in rd_tuning.TUNING.choices(q_default, dev):
                audit_space.validate(assign)
                assert rd_tuning.TUNING.lower(q_audit, dev, assign) == cfg


def test_source_fingerprints_are_stable_and_distinct() -> None:
    pd_fp = pd_tuning.TUNING.source_fingerprint
    rd_fp = rd_tuning.TUNING.source_fingerprint
    for fp in (pd_fp, rd_fp):
        assert isinstance(fp, str) and len(fp) == 64
        int(fp, 16)
    assert pd_fp != rd_fp
    assert replace(pd_tuning.TUNING).source_fingerprint == pd_fp
    assert replace(rd_tuning.TUNING).source_fingerprint == rd_fp


def test_no_lazy_cuda_init_and_cutlass_absent_relative_decode_import() -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    # 1. Importing and exercising both contracts on CPU must not initialize CUDA.
    script_cuda = (
        "import torch\n"
        "from b12x.preparation import DeviceIdentity\n"
        "from b12x.attention.paged_decode import _tuning as pd\n"
        "from b12x.attention.relative_decode import _tuning as rd\n"
        "dev = DeviceIdentity('nvidia', (12, 1), 44, 'GB10-44')\n"
        "q_pd = pd.PagedDecodeQuery(\n"
        "    kv_dtype='float8_e4m3fn', num_q_heads=32, num_kv_heads=4,\n"
        "    head_dim_qk=128, head_dim_vo=128, page_size=64, max_batch=4,\n"
        "    max_q_per_req=1, window_left=-1, causal=True, has_sinks=False,\n"
        "    descale_layout='tensor', sm_count=44, autotune_effort='default',\n"
        ")\n"
        "q_rd = rd.RelativeDecodeQuery(\n"
        "    num_q_heads=32, num_kv_heads=4, head_dim=128, is_window=True,\n"
        "    commit_ring=True, page_or_window=1024, window_left=1023,\n"
        "    rel_extent=1024, max_batch=4, max_q_per_req=1, max_total_q=4,\n"
        "    sm_count=44, autotune_effort='default',\n"
        ")\n"
        "assert len(list(pd.TUNING.choices(q_pd, dev))) >= 4\n"
        "assert len(list(rd.TUNING.choices(q_rd, dev))) >= 4\n"
        "assert len(pd.TUNING.source_fingerprint) == 64\n"
        "assert len(rd.TUNING.source_fingerprint) == 64\n"
        "assert not torch.cuda.is_initialized()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script_cuda],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # 2. relative_decode._tuning must remain importable without cutlass on sys.path.
    script_nocutlass = (
        "import sys\n"
        "sys.modules['cutlass'] = None\n"
        "from b12x.attention.relative_decode import _tuning as rd\n"
        "assert len(rd.TUNING.source_fingerprint) == 64\n"
    )
    proc_nocutlass = subprocess.run(
        [sys.executable, "-c", script_nocutlass],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_nocutlass.returncode == 0, (
        f"stdout:\n{proc_nocutlass.stdout}\nstderr:\n{proc_nocutlass.stderr}"
    )


# ---------------------------------------------------------------------------
# GPU parity, live PreparationSession autotune, and frozen CUDAGraph tests
# ---------------------------------------------------------------------------


def _dequant_nvfp4_block16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed.shape[:-1], -1)
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sf


def _nvfp4_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_cache: torch.Tensor,
    v_scales: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
) -> torch.Tensor:
    bsz = int(cache_seqlens.shape[0])
    _, hq, dqk = q.shape
    page_size = int(k_cache.shape[1])
    hkv = int(k_cache.shape[2])
    dvo = int(v_cache.shape[3]) * 2
    group = hq // hkv
    scale = dqk**-0.5
    out = torch.empty((q.shape[0], hq, dvo), device=q.device, dtype=torch.float32)
    for req in range(bsz):
        q0 = int(cu_seqlens_q[req].item())
        q1 = int(cu_seqlens_q[req + 1].item())
        q_len = q1 - q0
        seq_len = int(cache_seqlens[req].item())
        n_pages = (seq_len + page_size - 1) // page_size
        pids = page_table[req, :n_pages].long()
        k_req = _dequant_nvfp4_block16(k_cache[pids], k_scales[pids]).reshape(
            -1, hkv, dqk
        )[:seq_len]
        v_req = _dequant_nvfp4_block16(v_cache[pids], v_scales[pids]).reshape(
            -1, hkv, dvo
        )[:seq_len]
        k_rep = k_req.repeat_interleave(group, dim=1)
        v_rep = v_req.repeat_interleave(group, dim=1)
        q_req = q[q0:q1].float()
        scores = torch.einsum("qhd,khd->hqk", q_req, k_rep) * scale
        q_pos = torch.arange(seq_len - q_len, seq_len, device=q.device)[:, None]
        k_pos = torch.arange(seq_len, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", probs, v_rep)
    return out.to(torch.bfloat16)


def _make_pd_gpu_inputs(
    *,
    device: torch.device,
    kv_dtype: str,
    hq: int,
    hkv: int,
    dqk: int,
    dvo: int,
    page_size: int,
    batch: int,
    q_per_req: int,
    seq_len: int,
    seed: int = 123,
):
    from b12x.attention.paged.reference import paged_attention_reference

    torch.manual_seed(seed)
    total_q = batch * q_per_req
    pages_per_req = (seq_len + page_size - 1) // page_size
    num_pages = batch * pages_per_req
    q = torch.randn((total_q, hq, dqk), device=device, dtype=torch.bfloat16) * 0.25
    k_scales = v_scales = k_descale = v_descale = None
    if kv_dtype.startswith("nvfp4"):
        k_cache = torch.randint(
            0,
            256,
            (num_pages, page_size, hkv, dqk // 2),
            device=device,
            dtype=torch.uint8,
        )
        v_cache = torch.randint(
            0,
            256,
            (num_pages, page_size, hkv, dvo // 2),
            device=device,
            dtype=torch.uint8,
        )
        scale_vals = torch.tensor(
            [0x28, 0x30, 0x34, 0x38, 0x3C], device=device, dtype=torch.uint8
        )
        k_scales = scale_vals[
            torch.randint(
                0,
                scale_vals.numel(),
                (num_pages, page_size, hkv, dqk // 16),
                device=device,
            )
        ]
        v_scales = scale_vals[
            torch.randint(
                0,
                scale_vals.numel(),
                (num_pages, page_size, hkv, dvo // 16),
                device=device,
            )
        ]
    elif kv_dtype == "float8_e4m3fn":
        k_raw = torch.randn((num_pages, page_size, hkv, dqk), device=device) * 0.5
        v_raw = torch.randn((num_pages, page_size, hkv, dvo), device=device) * 0.5
        kd = float(k_raw.abs().amax()) / 448.0
        vd = float(v_raw.abs().amax()) / 448.0
        k_cache = (k_raw / kd).to(torch.float8_e4m3fn)
        v_cache = (v_raw / vd).to(torch.float8_e4m3fn)
        k_descale = torch.tensor([kd], device=device, dtype=torch.float32)
        v_descale = torch.tensor([vd], device=device, dtype=torch.float32)
    else:
        k_cache = (
            torch.randn((num_pages, page_size, hkv, dqk), device=device) * 0.5
        ).to(torch.bfloat16)
        v_cache = (
            torch.randn((num_pages, page_size, hkv, dvo), device=device) * 0.5
        ).to(torch.bfloat16)

    page_table = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        .view(batch, pages_per_req)
        .contiguous()
    )
    cache_seqlens = torch.full((batch,), seq_len, device=device, dtype=torch.int32)
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, device=device, dtype=torch.int32
    )
    out = torch.full(
        (total_q, hq, dvo), float("nan"), device=device, dtype=torch.bfloat16
    )

    def ref_fn(q_tensor: torch.Tensor) -> torch.Tensor:
        if kv_dtype.startswith("nvfp4"):
            return _nvfp4_reference(
                q_tensor,
                k_cache,
                k_scales,
                v_cache,
                v_scales,
                page_table,
                cache_seqlens,
                cu_seqlens_q,
            )
        kd_req = k_descale.expand(batch).contiguous() if k_descale is not None else None
        vd_req = v_descale.expand(batch).contiguous() if v_descale is not None else None
        ref, _ = paged_attention_reference(
            q_tensor.contiguous(),
            k_cache,
            v_cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            k_descale=kd_req,
            v_descale=vd_req,
            causal=True,
            window_left=-1,
            attention_sink_bias=None,
        )
        return ref

    bind_kwargs = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        k_descale=k_descale,
        v_descale=v_descale,
        k_scales=k_scales,
        v_scales=v_scales,
    )
    return bind_kwargs, out, ref_fn


def _reference_relative_decode_fp32(
    *,
    q: torch.Tensor,
    new_k: torch.Tensor,
    new_v: torch.Tensor,
    k_cache_before: torch.Tensor,
    v_cache_before: torch.Tensor,
    page_table: torch.Tensor | None,
    state_rows: torch.Tensor | None,
    starts: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    is_window: bool,
    window_left: int,
    softmax_scale: float,
) -> torch.Tensor:
    t_total, hq, d = q.shape
    hkv = int(new_k.shape[1])
    group = hq // hkv
    page_or_window = int(k_cache_before.shape[1])
    rel_extent = int(bias.shape[-1])
    sink_2d = sink.view(1, hq) if sink.ndim == 1 else sink
    out = torch.empty((t_total, hq, d), dtype=torch.bfloat16, device=q.device)
    bsz = int(starts.shape[0])
    for b in range(bsz):
        q0 = int(cu_seqlens_q[b].item())
        q1 = int(cu_seqlens_q[b + 1].item())
        if q1 <= q0:
            continue
        start = int(starts[b].item())
        new_k_fp8 = new_k[q0:q1].to(torch.float8_e4m3fn).float()
        new_v_fp8 = new_v[q0:q1].to(torch.float8_e4m3fn).float()
        if is_window:
            assert state_rows is not None
            srow = int(state_rows[b].item())
            k_ring = k_cache_before[srow].view(torch.float8_e4m3fn).float()
            v_ring = v_cache_before[srow].view(torch.float8_e4m3fn).float()
        else:
            assert page_table is not None
            n_pages = (start + page_or_window - 1) // page_or_window
            pids = page_table[b, :n_pages].long()
            k_hist = (
                k_cache_before[pids]
                .view(torch.float8_e4m3fn)
                .float()
                .reshape(-1, hkv, d)[:start]
            )
            v_hist = (
                v_cache_before[pids]
                .view(torch.float8_e4m3fn)
                .float()
                .reshape(-1, hkv, d)[:start]
            )
        for off in range(q1 - q0):
            row = q0 + off
            pos = start + off
            k_lo = max(0, pos - window_left) if is_window else 0
            positions = torch.arange(k_lo, pos + 1, device=q.device, dtype=torch.int64)
            is_hist = positions < start
            if is_window:
                slots = positions % page_or_window
                k_all = k_ring[slots]
                v_all = v_ring[slots]
                new_pos = positions[~is_hist] - start
                if new_pos.numel() > 0:
                    k_all = k_all.clone()
                    v_all = v_all.clone()
                    k_all[~is_hist] = new_k_fp8[new_pos]
                    v_all[~is_hist] = new_v_fp8[new_pos]
            else:
                k_all = torch.cat((k_hist, new_k_fp8[: off + 1]), dim=0)
                v_all = torch.cat((v_hist, new_v_fp8[: off + 1]), dim=0)
            dist = pos - positions
            in_rel = dist < rel_extent
            safe_dist = dist.clamp(max=rel_extent - 1)
            q_row = q[row].float()
            b_row = bias[row].float()
            g_row = torch.sigmoid(gate[row].float())
            s_row = sink_2d[0 if sink_2d.shape[0] == 1 else row].float()
            for h in range(hq):
                kh = h // group
                logits = (k_all[:, kh, :] @ q_row[h]) * softmax_scale
                rel = torch.where(in_rel, b_row[h, safe_dist], torch.zeros_like(logits))
                logits = logits + rel
                full_logits = torch.cat((logits, s_row[h : h + 1]), dim=0)
                probs = torch.softmax(full_logits, dim=0)[:-1]
                acc = probs @ v_all[:, kh, :]
                out[row, h] = (acc * g_row[h]).to(torch.bfloat16)
    return out


@pytest.mark.parametrize(
    (
        "kv_dtype",
        "hq",
        "hkv",
        "page_size",
        "batch",
        "q_per_req",
        "seq_len",
        "stage_rows",
        "num_stages",
        "split_kv",
        "max_splits",
    ),
    [
        ("bfloat16", 32, 4, 64, 4, 4, 1024, 32, 4, False, 1),
        ("float8_e4m3fn", 32, 4, 64, 4, 4, 1024, 32, 8, False, 1),
        ("float8_e4m3fn", 32, 4, 64, 8, 1, 1024, 32, 8, True, 3),
        ("nvfp4_4o6k", 16, 2, 128, 1, 8, 1024, 32, 6, True, 24),
    ],
)
@torch.no_grad()
def test_paged_decode_stage_rows_32_and_orphan_splits_parity_and_cudagraph_gpu(
    kv_dtype: str,
    hq: int,
    hkv: int,
    page_size: int,
    batch: int,
    q_per_req: int,
    seq_len: int,
    stage_rows: int,
    num_stages: int,
    split_kv: bool,
    max_splits: int,
) -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention import paged_decode
    from b12x.preparation import PreparationSession, PreparedCall

    from ..conftest import require_b12x

    device = require_b12x()
    kv_arg = kv_dtype if kv_dtype.startswith("nvfp4") else getattr(torch, kv_dtype)
    caps = paged_decode.Caps(
        device=device,
        kv_dtype=kv_arg,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_per_req,
        window_left=-1,
        causal=True,
    )
    cfg = pd_tuning.PagedDecodeConfig(
        split_kv=split_kv,
        max_splits=max_splits,
        head_splits=1,
        stage_rows=stage_rows,
        num_stages=num_stages,
        min_tiles_per_split=4,
    )
    bind_kwargs, out, ref_fn = _make_pd_gpu_inputs(
        device=device,
        kv_dtype=kv_dtype,
        hq=hq,
        hkv=hkv,
        dqk=128,
        dvo=128,
        page_size=page_size,
        batch=batch,
        q_per_req=q_per_req,
        seq_len=seq_len,
    )
    expected = ref_fn(bind_kwargs["q"])
    q_neg = -bind_kwargs["q"]
    expected_neg = ref_fn(q_neg)
    atol = 4e-2 if kv_dtype != "bfloat16" else 2e-2

    decl = paged_decode.plan(caps, override=cfg)
    holder: dict[str, object] = {}

    def prepare_call(state):
        scratch = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in decl.scratch_specs()
        ]
        binding = state.bind(plan=decl, scratch=scratch, output=out, **bind_kwargs)
        holder["state"] = state
        holder["binding"] = binding
        return PreparedCall(
            run=lambda: state.run(binding), output=out, owners=(scratch, binding)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((decl.request(name="pd_s32", prepare_call=prepare_call),))
        session.freeze()
        st = holder["state"]
        bd = holder["binding"]
        with kernel_resolution_guard(
            "paged_decode stage_rows=32 / orphan split replay"
        ):
            out.fill_(float("nan"))
            st.run(bd)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            torch.testing.assert_close(
                out.float(), expected.float(), rtol=2e-2, atol=atol
            )

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    st.run(bd)
                bind_kwargs["q"].copy_(q_neg)
                out.fill_(float("nan"))
                alloc_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
                assert torch.isfinite(out).all()
                torch.testing.assert_close(
                    out.float(), expected_neg.float(), rtol=2e-2, atol=atol
                )
            finally:
                graph.reset()


@pytest.mark.parametrize("sm_cap", [40, 44])
@torch.no_grad()
def test_paged_decode_live_autotune_and_cudagraph_under_active_sm_limit_gpu(
    tmp_path, sm_cap: int
) -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.attention import paged_decode
    from b12x.preparation import PreparationSession, PreparedCall, autotune_effort

    from ..conftest import require_b12x

    device = require_b12x()
    caps = paged_decode.Caps(
        device=device,
        kv_dtype=torch.float8_e4m3fn,
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        max_batch=6,
        max_q_per_req=1,
        window_left=-1,
        causal=True,
    )
    bind_kwargs, out, ref_fn = _make_pd_gpu_inputs(
        device=device,
        kv_dtype="float8_e4m3fn",
        hq=32,
        hkv=4,
        dqk=128,
        dvo=128,
        page_size=64,
        batch=6,
        q_per_req=1,
        seq_len=1024,
    )
    expected = ref_fn(bind_kwargs["q"])
    q_seed = bind_kwargs["q"].clone()

    with limit_active_sm_count(sm_cap), autotune_effort("default"):
        decl = paged_decode.plan(caps)
        assert decl.query.sm_count == sm_cap
        holder: dict[str, object] = {}

        def make_call(state):
            specs = pd_prep.scratch_specs(state.query, state.config, device)
            scratch = [
                torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs
            ]
            binding = state.bind(plan=decl, scratch=scratch, output=out, **bind_kwargs)
            holder["state"] = state
            holder["binding"] = binding
            return PreparedCall(
                run=lambda: state.run(binding),
                produce=lambda: bind_kwargs["q"].copy_(q_seed),
                output=out,
                owners=(scratch, binding, q_seed),
            )

        with PreparationSession(
            device=device,
            autotune=True,
            cache_dir=str(tmp_path),
            compile_workers=2,
            samples=5,
        ) as session:
            session.prepare(
                (
                    decl.request(
                        name=f"pd_sm{sm_cap}",
                        prepare_call=make_call,
                        benchmark_call=make_call,
                    ),
                )
            )
            session.freeze()
            assert decl.selection.source == "tuned"
            st = holder["state"]
            bd = holder["binding"]
            with kernel_resolution_guard(f"paged_decode sm={sm_cap} frozen replay"):
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        st.run(bd)
                    bind_kwargs["q"].copy_(q_seed)
                    out.fill_(float("nan"))
                    alloc_before = torch.cuda.memory_allocated(device)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.cuda.memory_allocated(device) == alloc_before
                    assert torch.isfinite(out).all()
                    torch.testing.assert_close(
                        out.float(), expected.float(), rtol=2e-2, atol=4e-2
                    )
                finally:
                    graph.reset()


@pytest.mark.parametrize(
    ("is_window", "batch", "q_per_req", "seq_len", "ncw", "split_kv", "max_splits"),
    [
        # Windowed: joint (ncw=4, max_splits=base//2=6) and orphan-zone (ncw=4, max_splits=3)
        (True, 1, 1, 1024, 4, True, 6),
        (True, 8, 1, 1024, 4, True, 3),
        # Paged full-attention: joint (ncw=4, max_splits=base//2=6) and orphan-zone (ncw=4, max_splits=3)
        (False, 1, 1, 1024, 4, True, 6),
        (False, 8, 1, 1024, 4, True, 3),
    ],
)
@torch.no_grad()
def test_relative_decode_joint_warp_split_parity_and_cudagraph_gpu(
    is_window: bool,
    batch: int,
    q_per_req: int,
    seq_len: int,
    ncw: int,
    split_kv: bool,
    max_splits: int,
) -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention import relative_decode
    from b12x.preparation import PreparationSession, PreparedCall

    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(202 + batch + int(is_window))
    hq, hkv, d = 32, 4, 128
    t = batch * q_per_req
    q = (torch.randn((t, hq, d), device=device) * 0.25).to(torch.bfloat16)
    new_k = (torch.randn((t, hkv, d), device=device) * 0.25).to(torch.bfloat16)
    new_v = (torch.randn((t, hkv, d), device=device) * 0.25).to(torch.bfloat16)
    if is_window:
        page_or_window = seq_len
        window_left = seq_len - q_per_req
        k_cache = (
            (torch.randn((batch, page_or_window, hkv, d), device=device) * 0.25)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        v_cache = (
            (torch.randn((batch, page_or_window, hkv, d), device=device) * 0.25)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        state_rows = torch.arange(batch, dtype=torch.int64, device=device)
        page_table = None
        starts = torch.full((batch,), page_or_window, dtype=torch.int64, device=device)
    else:
        page_or_window = 128
        window_left = -1
        pages_per_req = (seq_len + q_per_req + page_or_window - 1) // page_or_window
        num_pages = batch * pages_per_req
        k_cache = (
            (torch.randn((num_pages, page_or_window, hkv, d), device=device) * 0.25)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        v_cache = (
            (torch.randn((num_pages, page_or_window, hkv, d), device=device) * 0.25)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .contiguous()
        )
        state_rows = None
        page_table = (
            torch.arange(num_pages, dtype=torch.int32, device=device)
            .view(batch, pages_per_req)
            .contiguous()
        )
        starts = torch.full((batch,), seq_len, dtype=torch.int64, device=device)
    cu_seqlens_q = torch.arange(0, t + 1, q_per_req, dtype=torch.int32, device=device)
    rel_extent = 1024
    bias = (torch.randn((t, hq, rel_extent), device=device) * 0.1).to(torch.bfloat16)
    gate = (torch.randn((t, hq, d), device=device) * 0.5).to(torch.bfloat16)
    sink = (torch.randn((hq,), device=device) * 0.1).to(torch.bfloat16)
    gated = torch.full((t, hq, d), float("nan"), dtype=torch.bfloat16, device=device)

    k_before = k_cache.clone()
    v_before = v_cache.clone()
    sm_scale = d**-0.5
    expected = _reference_relative_decode_fp32(
        q=q,
        new_k=new_k,
        new_v=new_v,
        k_cache_before=k_before,
        v_cache_before=v_before,
        page_table=page_table,
        state_rows=state_rows,
        starts=starts,
        cu_seqlens_q=cu_seqlens_q,
        bias=bias,
        gate=gate,
        sink=sink,
        is_window=is_window,
        window_left=window_left,
        softmax_scale=sm_scale,
    )
    q_neg = -q
    expected_neg = _reference_relative_decode_fp32(
        q=q_neg,
        new_k=new_k,
        new_v=new_v,
        k_cache_before=k_before,
        v_cache_before=v_before,
        page_table=page_table,
        state_rows=state_rows,
        starts=starts,
        cu_seqlens_q=cu_seqlens_q,
        bias=bias,
        gate=gate,
        sink=sink,
        is_window=is_window,
        window_left=window_left,
        softmax_scale=sm_scale,
    )

    caps = relative_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        is_window=is_window,
        commit_ring=is_window,
        page_or_window=page_or_window,
        window_left=window_left,
        rel_extent=rel_extent,
        max_batch=batch,
        max_q_per_req=q_per_req,
        max_total_q=t,
    )
    cfg = rd_tuning.RelativeDecodeConfig(
        split_kv=split_kv,
        max_splits=max_splits,
        stage_rows=16,
        num_stages=4,
        num_consumer_warps=ncw,
        min_tiles_per_split=2,
    )
    decl = relative_decode.plan(caps, override=cfg)
    holder: dict[str, object] = {}

    def prepare_call(state):
        specs = rd_prep.scratch_specs(state.query, state.config, device)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = state.bind(
            plan=decl,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            state_rows=state_rows,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=gated,
            scratch=scratch,
        )
        holder["state"] = state
        holder["binding"] = binding
        return PreparedCall(
            run=lambda: state.run(binding), output=gated, owners=(scratch, binding)
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare((decl.request(name="rd_joint", prepare_call=prepare_call),))
        session.freeze()
        st = holder["state"]
        bd = holder["binding"]
        with kernel_resolution_guard("relative_decode joint warp/split replay"):
            k_cache.copy_(k_before)
            v_cache.copy_(v_before)
            gated.fill_(float("nan"))
            st.run(bd)
            torch.cuda.synchronize(device)
            assert torch.isfinite(gated).all()
            torch.testing.assert_close(
                gated.float(), expected.float(), rtol=2e-2, atol=3e-2
            )

            graph = torch.cuda.CUDAGraph()
            try:
                k_cache.copy_(k_before)
                v_cache.copy_(v_before)
                with torch.cuda.graph(graph):
                    st.run(bd)
                k_cache.copy_(k_before)
                v_cache.copy_(v_before)
                q.copy_(q_neg)
                gated.fill_(float("nan"))
                alloc_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
                assert torch.isfinite(gated).all()
                torch.testing.assert_close(
                    gated.float(), expected_neg.float(), rtol=2e-2, atol=3e-2
                )
            finally:
                graph.reset()


@torch.no_grad()
def test_relative_decode_live_autotune_and_cudagraph_gpu(tmp_path) -> None:
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention import relative_decode
    from b12x.preparation import PreparationSession, PreparedCall, autotune_effort

    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(303)
    batch, q_per_req, hq, hkv, d, seq_len = 4, 1, 32, 4, 128, 1024
    t = batch * q_per_req
    page_size = 128
    pages_per_req = (seq_len + q_per_req + page_size - 1) // page_size
    num_pages = batch * pages_per_req
    q = (torch.randn((t, hq, d), device=device) * 0.25).to(torch.bfloat16)
    q_seed = q.clone()
    new_k = (torch.randn((t, hkv, d), device=device) * 0.25).to(torch.bfloat16)
    new_v = (torch.randn((t, hkv, d), device=device) * 0.25).to(torch.bfloat16)
    k_cache = (
        (torch.randn((num_pages, page_size, hkv, d), device=device) * 0.25)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    v_cache = (
        (torch.randn((num_pages, page_size, hkv, d), device=device) * 0.25)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    page_table = (
        torch.arange(num_pages, dtype=torch.int32, device=device)
        .view(batch, pages_per_req)
        .contiguous()
    )
    starts = torch.full((batch,), seq_len, dtype=torch.int64, device=device)
    cu_seqlens_q = torch.arange(0, t + 1, q_per_req, dtype=torch.int32, device=device)
    bias = (torch.randn((t, hq, 1024), device=device) * 0.1).to(torch.bfloat16)
    gate = (torch.randn((t, hq, d), device=device) * 0.5).to(torch.bfloat16)
    sink = (torch.randn((hq,), device=device) * 0.1).to(torch.bfloat16)
    gated = torch.full((t, hq, d), float("nan"), dtype=torch.bfloat16, device=device)

    expected = _reference_relative_decode_fp32(
        q=q_seed,
        new_k=new_k,
        new_v=new_v,
        k_cache_before=k_cache,
        v_cache_before=v_cache,
        page_table=page_table,
        state_rows=None,
        starts=starts,
        cu_seqlens_q=cu_seqlens_q,
        bias=bias,
        gate=gate,
        sink=sink,
        is_window=False,
        window_left=-1,
        softmax_scale=d**-0.5,
    )

    caps = relative_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        is_window=False,
        commit_ring=False,
        page_or_window=page_size,
        window_left=-1,
        rel_extent=1024,
        max_batch=batch,
        max_q_per_req=q_per_req,
        max_total_q=t,
    )
    with autotune_effort("default"):
        decl = relative_decode.plan(caps)
    holder: dict[str, object] = {}

    def make_call(state):
        specs = rd_prep.scratch_specs(state.query, state.config, device)
        scratch = [torch.empty(s.shape, dtype=s.dtype, device=device) for s in specs]
        binding = state.bind(
            plan=decl,
            q=q,
            new_k=new_k,
            new_v=new_v,
            k_cache=k_cache,
            v_cache=v_cache,
            page_table=page_table,
            state_rows=None,
            starts=starts,
            cu_seqlens_q=cu_seqlens_q,
            bias=bias,
            gate=gate,
            sink=sink,
            gated=gated,
            scratch=scratch,
        )
        holder["state"] = state
        holder["binding"] = binding
        return PreparedCall(
            run=lambda: state.run(binding),
            produce=lambda: q.copy_(q_seed),
            output=gated,
            owners=(scratch, binding, q_seed),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=str(tmp_path),
        compile_workers=2,
        samples=5,
    ) as session:
        session.prepare(
            (
                decl.request(
                    name="rd_autotune",
                    prepare_call=make_call,
                    benchmark_call=make_call,
                ),
            )
        )
        session.freeze()
        assert decl.selection.source == "tuned"
        st = holder["state"]
        bd = holder["binding"]
        with kernel_resolution_guard("relative_decode live autotune replay"):
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    st.run(bd)
                q.copy_(q_seed)
                gated.fill_(float("nan"))
                alloc_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
                assert torch.isfinite(gated).all()
                torch.testing.assert_close(
                    gated.float(), expected.float(), rtol=2e-2, atol=3e-2
                )
            finally:
                graph.reset()
