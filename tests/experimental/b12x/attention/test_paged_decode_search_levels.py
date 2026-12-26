"""Host-only paged decode head-split legality and search effort."""

from dataclasses import replace

import pytest

from b12x.attention.paged_decode import _preparation, _tuning
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    autotune_effort,
)
from b12x.preparation._ledger import LEGAL_COUNT_CARTESIAN_LIMIT


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120")


def query(**changes):
    return replace(
        _tuning.PagedDecodeQuery(
            kv_dtype="float8_e4m3fn",
            num_q_heads=64,
            num_kv_heads=1,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=64,
            max_batch=1,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            has_sinks=False,
            descale_layout="tensor",
            sm_count=188,
            autotune_effort="default",
        ),
        **changes,
    )


@pytest.mark.parametrize("heads", [3, 8, 64, 256])
@pytest.mark.parametrize("max_q", [1, 8])
@pytest.mark.parametrize("window", [-1, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_nested_search_and_natural_default_membership(heads, max_q, window, causal):
    q = query(num_q_heads=heads, max_q_per_req=max_q, window_left=window, causal=causal)
    default = _tuning.default_config(q)
    previous = set()
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = _tuning.TUNING.parameter_space(active, DEVICE)
        assignment = FrozenMapping(
            {
                "head_splits": default.head_splits,
                "split_kv": default.split_kv,
                "max_splits": default.max_splits,
                "stage_rows": default.stage_rows,
                "num_stages": default.num_stages,
            }
        )
        space.validate(assignment)
        assert assignment in tuple(space.configurations())
        selected = {cfg for _, cfg in _tuning.TUNING.choices(active, DEVICE)}
        assert default in selected
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        elif effort == "default":
            compile_keys = {_preparation._compile_key(active, cfg) for cfg in selected}
            assert len(compile_keys) <= 10
            assert len(selected) <= 24
        else:
            plan = _tuning.TUNING.eligible_plan(active, DEVICE)
            assert plan.cartesian_count <= LEGAL_COUNT_CARTESIAN_LIMIT
            assert plan.legal_count == len(selected)
            assert {cfg.head_splits for cfg in selected} == {
                hs for hs in _tuning._head_split_choices(q) if _tuning._rows_fit(q, hs)
            }
            assert {cfg.stage_rows for cfg in selected} == {16, 32}
        for cfg in selected:
            _tuning.validate_config(active, cfg)
        previous = selected


def test_audit_restores_legal_slices_but_keeps_row_capacity():
    q = query(max_q_per_req=8, autotune_effort="audit")
    space = _tuning.TUNING.parameter_space(q, DEVICE)
    assert {choice["head_splits"] for choice in space.configurations()} == {4, 8, 16}
    default = _tuning.default_config(q, DEVICE)
    with pytest.raises(ValueError, match="correctness"):
        space.validate(
            FrozenMapping(
                {
                    "head_splits": 1,
                    "split_kv": True,
                    "max_splits": max(2, default.max_splits),
                    "stage_rows": default.stage_rows,
                    "num_stages": default.num_stages,
                }
            )
        )


def test_effort_is_captured_in_query_and_excluded_from_compile_key():
    base = query()
    config = _tuning.default_config(base)
    with autotune_effort("audit"):
        captured = _tuning.PagedDecodeQuery(
            **{
                k: v
                for k, v in _tuning.TUNING.encode_query(base).items()
                if k != "autotune_effort"
            }
        )
    assert captured.autotune_effort == "audit"
    assert _tuning.TUNING.encode_query(base) != _tuning.TUNING.encode_query(captured)
    assert _preparation._compile_key(base, config) == _preparation._compile_key(
        captured, config
    )


def test_sm121_defaults_avoid_redundant_kv_head_splits():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")

    # Sliding-window attention with B*kv_heads > 8 keeps head_splits=1 (no KV reread) on SM121,
    # while preserving SM120 (both 188-SM and 84-SM) and device=None defaults.
    for window in (128, 256, 512, 1024, 4096):
        q_swa = query(
            num_q_heads=32,
            num_kv_heads=4,
            max_batch=8,
            max_q_per_req=1,
            window_left=window,
            causal=True,
            kv_dtype="bfloat16",
            sm_count=48,
        )
        cfg_gb10 = _tuning.TUNING.default_config(q_swa, gb10)
        assert (cfg_gb10.split_kv, cfg_gb10.max_splits, cfg_gb10.head_splits) == (
            False,
            1,
            1,
        )
        _tuning.validate_config(q_swa, cfg_gb10, gb10)
        assert {
            c
            for _, c in _tuning.TUNING.choices(
                replace(q_swa, autotune_effort="off"), gb10
            )
        } == {cfg_gb10}
        assert cfg_gb10 in {c for _, c in _tuning.TUNING.choices(q_swa, gb10)}

        for other in (DEVICE, rtx_5080, None):
            cfg_other = _tuning.TUNING.default_config(q_swa, other)
            assert (cfg_other.split_kv, cfg_other.head_splits) == (False, 4)

    # Low-occupancy sliding window (B*kv_heads <= 8): split_kv boundary stays at window >= 1024,
    # while SM121 avoids head_splits=4 on window < 1024.
    q_swa1024_b2 = query(
        num_q_heads=32,
        num_kv_heads=4,
        max_batch=2,
        window_left=1024,
        causal=True,
        kv_dtype="bfloat16",
        sm_count=48,
    )
    cfg_1024 = _tuning.TUNING.default_config(q_swa1024_b2, gb10)
    assert (cfg_1024.split_kv, cfg_1024.max_splits, cfg_1024.head_splits) == (
        True,
        6,
        1,
    )

    q_swa512_b2 = replace(q_swa1024_b2, window_left=512)
    cfg_512 = _tuning.TUNING.default_config(q_swa512_b2, gb10)
    assert (cfg_512.split_kv, cfg_512.max_splits, cfg_512.head_splits) == (False, 1, 1)
    assert _tuning.TUNING.default_config(q_swa512_b2, DEVICE).head_splits == 4

    # Non-causal speculative drafter keeps head_splits=1 across low/mid/high batches on SM121.
    for batch, exp_split, sm120_hs in (
        (1, True, 4),
        (2, True, 4),
        (4, True, 1),
        (16, False, 2),
    ):
        q_nc = query(
            num_q_heads=16,
            num_kv_heads=2,
            max_batch=batch,
            max_q_per_req=8,
            window_left=-1,
            causal=False,
            kv_dtype="bfloat16",
            sm_count=48,
        )
        cfg_gb10 = _tuning.TUNING.default_config(q_nc, gb10)
        assert (cfg_gb10.split_kv, cfg_gb10.head_splits) == (exp_split, 1)
        _tuning.validate_config(q_nc, cfg_gb10, gb10)
        assert {
            c
            for _, c in _tuning.TUNING.choices(
                replace(q_nc, autotune_effort="off"), gb10
            )
        } == {cfg_gb10}
        assert cfg_gb10 in {c for _, c in _tuning.TUNING.choices(q_nc, gb10)}
        assert _tuning.TUNING.default_config(q_nc, DEVICE).head_splits == sm120_hs

    # DetectedDevice(.identity) wrapper is accepted identically to DeviceIdentity.
    assert (
        _tuning.TUNING.default_config(q_swa512_b2, DetectedDevice(0, gb10)) == cfg_512
    )

    # When head_splits=1 does not fit CTA row capacity in the changed else: (split_kv=False)
    # branch, SM121 falls back to the smallest legal slice (2) while SM120 still picks 4.
    q_wide = query(
        num_q_heads=32,
        num_kv_heads=1,
        max_batch=16,
        max_q_per_req=6,
        window_left=4096,
        causal=True,
        sm_count=48,
    )
    cfg_wide = _tuning.TUNING.default_config(q_wide, gb10)
    assert (cfg_wide.split_kv, cfg_wide.head_splits) == (False, 2)
    assert _tuning.TUNING.default_config(q_wide, DEVICE).head_splits == 4
    _tuning.validate_config(q_wide, cfg_wide, gb10)
    assert cfg_wide in {c for _, c in _tuning.TUNING.choices(q_wide, gb10)}

    # Full boundary sweep: default is valid, sole off/default choice, and inside audit choices.
    for kv_dtype in ("bfloat16", "float8_e4m3fn"):
        for heads, kv_heads, dim in (
            (16, 2, 256),
            (32, 4, 128),
            (32, 8, 128),
            (64, 1, 128),
        ):
            for batch in (1, 2, 4, 8, 16):
                for max_q in (1, 6, 8):
                    for window, causal in (
                        (-1, True),
                        (128, True),
                        (512, True),
                        (4096, True),
                        (-1, False),
                    ):
                        q_b = query(
                            kv_dtype=kv_dtype,
                            num_q_heads=heads,
                            num_kv_heads=kv_heads,
                            head_dim_qk=dim,
                            head_dim_vo=dim,
                            max_batch=batch,
                            max_q_per_req=max_q,
                            window_left=window,
                            causal=causal,
                            sm_count=48,
                        )
                        if not any(
                            _tuning._rows_fit(q_b, hs)
                            for hs in _tuning._head_split_choices(q_b)
                        ):
                            continue
                        default = _tuning.TUNING.default_config(q_b, gb10)
                        _tuning.validate_config(q_b, default, gb10)
                        off_set = {
                            c
                            for _, c in _tuning.TUNING.choices(
                                replace(q_b, autotune_effort="off"), gb10
                            )
                        }
                        def_entries = tuple(_tuning.TUNING.choices(q_b, gb10))
                        def_set = {c for _, c in def_entries}
                        audit_q = replace(q_b, autotune_effort="audit")
                        audit_space = _tuning.TUNING.parameter_space(audit_q, gb10)
                        assert off_set == {default}
                        assert default in def_set
                        compile_keys = {
                            _preparation._compile_key(q_b, c) for c in def_set
                        }
                        assert len(compile_keys) <= 10
                        assert len(def_set) <= 24
                        for assign, c in def_entries:
                            audit_space.validate(assign)
                            assert _tuning.TUNING.lower(audit_q, gb10, assign) == c


def test_sm120_fp8_single_split_budget_defaults_unsplit():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")

    # When max_splits >= 2 on 188-SM SM120 (work <= 94, e.g. 32 or 64),
    # full-context FP8 decode stays split so KV is read once across splits.
    for batch, hkv, exp_splits in ((16, 2, 5), (32, 2, 2), (47, 2, 2), (16, 4, 2)):
        q_split = query(
            kv_dtype="float8_e4m3fn",
            num_q_heads=hkv * 8,
            num_kv_heads=hkv,
            head_dim_qk=128,
            head_dim_vo=128,
            max_batch=batch,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            sm_count=188,
        )
        cfg = _tuning.TUNING.default_config(q_split, DEVICE)
        assert (cfg.split_kv, cfg.max_splits, cfg.head_splits) == (True, exp_splits, 1)

    # Once the split budget collapses to 1 with >= 64 KV-head work items
    # (work >= 95 on 188-SM SM120; work >= 64 on 84-SM SM120), FP8 head_dim_vo <= 128
    # switches to unsplit with hs=1, eliminating partial scratch and merge launches.
    for dqk, dvo in ((64, 64), (128, 128), (192, 128)):
        for batch, hkv, group, sms, dev in (
            (48, 2, 8, 188, DEVICE),
            (64, 2, 8, 188, DEVICE),
            (64, 2, 1, 188, DEVICE),
            (24, 4, 8, 188, DEVICE),
            (32, 4, 8, 188, DEVICE),
            (16, 8, 4, 188, DEVICE),
            (32, 2, 8, 84, rtx_5080),
        ):
            q_unsplit = query(
                kv_dtype="float8_e4m3fn",
                num_q_heads=hkv * group,
                num_kv_heads=hkv,
                head_dim_qk=dqk,
                head_dim_vo=dvo,
                max_batch=batch,
                max_q_per_req=1,
                window_left=-1,
                causal=True,
                sm_count=sms,
            )
            cfg = _tuning.TUNING.default_config(q_unsplit, dev)
            assert (cfg.split_kv, cfg.max_splits, cfg.head_splits) == (False, 1, 1)
            _tuning.validate_config(q_unsplit, cfg, dev)
            assert _preparation.scratch_specs(q_unsplit, cfg, dev) == ()
            assert {
                c
                for _, c in _tuning.TUNING.choices(
                    replace(q_unsplit, autotune_effort="off"), dev
                )
            } == {cfg}
            default_entries = tuple(_tuning.TUNING.choices(q_unsplit, dev))
            default_choices = {c for _, c in default_entries}
            assert cfg in default_choices
            # Dominated single-split merge plans (split_kv=True, max_splits=1) are
            # never admitted; under-subscribed orphan shapes (work < sm_count) may
            # race multi-wave split_kv=True with max_splits >= 2.
            assert all(not c.split_kv or c.max_splits >= 2 for c in default_choices)
            compile_keys = {
                _preparation._compile_key(q_unsplit, c) for c in default_choices
            }
            assert len(compile_keys) <= 10
            audit_q = replace(q_unsplit, autotune_effort="audit")
            audit_space = _tuning.TUNING.parameter_space(audit_q, dev)
            for assign, c in default_entries:
                audit_space.validate(assign)
                assert _tuning.TUNING.lower(audit_q, dev, assign) == c
            assert set({k.name: k for k in audit_space.knobs}["split_kv"].values) == {
                False,
                True,
            }

            # SM121 always retains head_splits=1 and unsplit.
            cfg_sm121 = _tuning.TUNING.default_config(
                replace(q_unsplit, sm_count=48), gb10
            )
            assert (
                cfg_sm121.split_kv,
                cfg_sm121.max_splits,
                cfg_sm121.head_splits,
            ) == (False, 1, 1)

    # Non-FP8 (BF16) and head_dim_vo > 128 keep split_kv=True on SM120.
    for kv_dtype, dqk, dvo in (
        ("bfloat16", 128, 128),
        ("float8_e4m3fn", 256, 256),
    ):
        q_other = query(
            kv_dtype=kv_dtype,
            num_q_heads=16,
            num_kv_heads=2,
            head_dim_qk=dqk,
            head_dim_vo=dvo,
            max_batch=64,
            max_q_per_req=1,
            window_left=-1,
            causal=True,
            sm_count=188,
        )
        cfg_other = _tuning.TUNING.default_config(q_other, DEVICE)
        assert cfg_other.split_kv is True

    # Non-causal high-batch FP8 (head_dim_vo <= 128) decode uses hs=2 below 128 work
    # items and hs=1 at >= 128, while BF16 and head_dim_vo=256 remain unchanged (hs=2).
    q_nc_low = query(
        kv_dtype="float8_e4m3fn",
        num_q_heads=16,
        num_kv_heads=2,
        max_batch=32,
        max_q_per_req=1,
        window_left=-1,
        causal=False,
        sm_count=188,
    )
    assert _tuning.TUNING.default_config(q_nc_low, DEVICE).head_splits == 2
    q_nc_high = replace(q_nc_low, max_batch=64)
    assert _tuning.TUNING.default_config(q_nc_high, DEVICE).head_splits == 1

    for kv_dtype, dqk, dvo in (
        ("bfloat16", 128, 128),
        ("float8_e4m3fn", 256, 256),
        ("bfloat16", 256, 256),
    ):
        q_nc_other = replace(
            q_nc_high, kv_dtype=kv_dtype, head_dim_qk=dqk, head_dim_vo=dvo
        )
        cfg_nc_other = _tuning.TUNING.default_config(q_nc_other, DEVICE)
        assert (cfg_nc_other.split_kv, cfg_nc_other.head_splits) == (False, 2)
