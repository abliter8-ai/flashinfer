"""Host checks for QSA direct KV warp search and declaration identity."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.attention.qsa._tuning import QsaConfig, QsaQuery, TUNING
from b12x.preparation import DeviceIdentity
from b12x.preparation._efficiency import AutotuneEffort
from b12x._lib.compile_pool import CompileJob


DEVICE = DeviceIdentity("nvidia", (12, 0), 148, "SM120")


def query(kv_dtype="bfloat16"):
    ranks = {
        "request_ids": ("int32", 1),
        "rope_positions": ("int64", 2),
        "index_query": ("bfloat16", 3),
        "raw_index_key": ("bfloat16", 2),
        "main_k_cache": (kv_dtype, 4),
        "main_v_cache": (kv_dtype, 4),
        "main_block_table": ("int32", 2),
        "compressed_k_cache": ("bfloat16", 3),
        "compressed_block_table": ("int32", 2),
        "raw_k_ring": ("bfloat16", 3),
        "raw_logical_positions": ("int64", 2),
        "raw_rope_positions": ("int64", 3),
        "raw_interval_start_positions": ("int64", 1),
        "raw_state_slot_ids": ("int32", 1),
        "index_q_norm_weight": ("bfloat16", 1),
        "index_k_norm_weight": ("bfloat16", 1),
        "rope_cos": ("bfloat16", 2),
        "rope_sin": ("bfloat16", 2),
    }
    return QsaQuery(
        q_dtype="bfloat16",
        kv_dtype=kv_dtype,
        q_heads=24,
        kv_heads=2,
        head_dim=256,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=64,
        main_page_size=3008,
        max_batch=1,
        max_q_rows=65,
        max_seq_len=3008,
        max_speculative_tokens=0,
        compress_ratio=4,
        budget=2048,
        position_axes=1,
        mrope_interleaved=False,
        max_raw_state_slots=1,
        num_main_cache_pages=4,
        num_compressed_cache_pages=4,
        compressed_page_size=752,
        mrope_sections=None,
        rms_norm_eps=1e-6,
        abi={
            "operands": {
                name: {"dtype": dtype, "strides": (1,) * rank}
                for name, (dtype, rank) in ranks.items()
            }
        },
    )


@pytest.mark.parametrize(
    "effort,warps",
    [("off", {4}), ("default", {4}), ("audit", {4})],
)
def test_legal_warps_and_natural_heuristic_membership(effort, warps):
    candidate_query = replace(query(), autotune_effort=effort)
    configs = {config for _, config in TUNING.choices(candidate_query, DEVICE)}
    assert {config.sparse_gqa_direct_kv_warps for config in configs} == warps
    assert TUNING.default_config(candidate_query, DEVICE) in configs
    for config in configs:
        TUNING.validate_config(candidate_query, config, DEVICE)


@pytest.mark.parametrize(
    "effort,warps",
    [("off", {2}), ("default", {1, 2, 4}), ("audit", {1, 2, 4})],
)
def test_split_only_warps_remain_unrestricted(effort, warps):
    candidate_query = replace(query(), max_q_rows=64, autotune_effort=effort)
    configs = {config for _, config in TUNING.choices(candidate_query, DEVICE)}
    assert {config.sparse_gqa_direct_kv_warps for config in configs} == warps
    assert TUNING.default_config(candidate_query, DEVICE) in configs
    for config in configs:
        TUNING.validate_config(candidate_query, config, DEVICE)


def test_pins_preserve_legal_warps():
    candidate_query = replace(query(), autotune_effort="off")
    for warps in (1, 4):
        config = QsaConfig(backend="cutedsl", sparse_gqa_direct_kv_warps=warps)
        assert (
            TUNING.configure(candidate_query, device=DEVICE, override=config).pinned
            == config
        )
    with pytest.raises(ValueError, match="must be 1, 2, or 4"):
        TUNING.validate_config(
            candidate_query, replace(config, sparse_gqa_direct_kv_warps=3), DEVICE
        )


def test_effort_capture_serialization_and_program_key_neutrality(monkeypatch):
    from b12x.attention.qsa import _contract
    from b12x.preparation.session import _declaration_key

    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low = query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    maximum = query()
    assert low.autotune_effort is AutotuneEffort.DEFAULT
    assert maximum.autotune_effort is AutotuneEffort.AUDIT
    assert QsaQuery(**low.to_dict()) == low
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    assert "autotune_effort" not in low.program_payload()
    assert low.program_payload() == maximum.program_payload()
    caps = _contract._caps_from_query(low, ordinal=0)
    monkeypatch.setattr(_contract, "_query_from_caps", lambda *_: low)
    low_plan = _contract.plan(caps)
    monkeypatch.setattr(_contract, "_query_from_caps", lambda *_: maximum)
    max_plan = _contract.plan(caps)
    assert _declaration_key(low_plan) != _declaration_key(max_plan)
    default = TUNING.default_config(low, DEVICE)
    compile_device = SimpleNamespace(ordinal=0)
    assert low_plan._compile_jobs(default, compile_device) == max_plan._compile_jobs(
        default, compile_device
    )
    config = TUNING.encode_config(TUNING.default_config(low, DEVICE))
    assert CompileJob.create(
        "b12x.attention.qsa._contract:compile_qsa", low.program_payload(), config, 0
    ) == CompileJob.create(
        "b12x.attention.qsa._contract:compile_qsa", maximum.program_payload(), config, 0
    )


def test_unset_environment_captures_the_default_tier(monkeypatch):
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)
    assert query().autotune_effort is AutotuneEffort.DEFAULT


def test_sm121_default_split_cta_cap_and_sm120_preservation():
    from b12x.attention.qsa import _contract as contract

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")

    base_q = query()
    sm121_cfg = TUNING.default_config(base_q, gb10)
    assert sm121_cfg == QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=4,
        sparse_gqa_split_cta_cap=256,
    )
    TUNING.validate_config(base_q, sm121_cfg, gb10)

    sm120_direct_cfg = QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=4,
        sparse_gqa_split_cta_cap=0,
    )
    other_cfg = QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=2,
        sparse_gqa_split_cta_cap=0,
    )
    for sm120_dev in (rtx_5090, rtx_5080):
        assert TUNING.default_config(base_q, sm120_dev) == sm120_direct_cfg
        TUNING.validate_config(base_q, sm120_direct_cfg, sm120_dev)
    assert TUNING.default_config(base_q, None) == other_cfg
    TUNING.validate_config(base_q, other_cfg, None)

    for effort in ("off", "default", "audit"):
        for q_variant, expected_sm120_caps, expected_sm120_count in (
            (
                replace(base_q, autotune_effort=effort),
                {0} if effort == "off" else {0, 340, 680},
                1 if effort == "off" else 3,
            ),
            (
                replace(base_q, autotune_effort=effort, max_q_rows=4),
                {0},
                1 if effort == "off" else 3,
            ),
            (
                replace(base_q, autotune_effort=effort, attention_splits=16),
                {0},
                1 if effort == "off" else 3,
            ),
        ):
            for dev in (gb10, rtx_5090):
                choices = {cfg for _, cfg in TUNING.choices(q_variant, dev)}
                assert TUNING.default_config(q_variant, dev) in choices
                for cfg in choices:
                    TUNING.validate_config(q_variant, cfg, dev)
                if dev == rtx_5090:
                    assert {
                        cfg.sparse_gqa_split_cta_cap for cfg in choices
                    } == expected_sm120_caps
                    assert len(choices) == expected_sm120_count

    # Small-row SM121 decode/verify plans (max_q_rows <= 4) default to 2 * sm_count.
    small_q = replace(base_q, max_q_rows=4)
    assert TUNING.default_config(small_q, gb10) == QsaConfig(
        backend="cutedsl",
        sparse_gqa_direct_kv_warps=2,
        sparse_gqa_split_cta_cap=96,
    )
    assert TUNING.default_config(small_q, rtx_5090) == other_cfg
    assert TUNING.candidate_contract_version == 10

    # Distinct cap deduplication prevents duplicate-schedule compiles on 48-SM SM121.
    for kv_heads, max_q_rows, expected_caps in (
        (1, 1, {96}),
        (1, 3, {96}),
        (1, 4, {0, 96}),
        (2, 1, {0, 96}),
        (2, 3, {0, 96}),
        (2, 4, {0, 96, 192}),
        (4, 1, {0, 96, 192}),
        (4, 2, {0, 96, 192}),
        (4, 3, {0, 96, 192}),
        (4, 4, {0, 96, 192}),
        (2, 16, {0, 192, 256}),
        (4, 8, {0, 192, 256}),
    ):
        q_case = replace(
            base_q,
            q_heads=12 * kv_heads,
            kv_heads=kv_heads,
            max_q_rows=max_q_rows,
            autotune_effort="default",
        )
        caps_seen = {
            cfg.sparse_gqa_split_cta_cap for _, cfg in TUNING.choices(q_case, gb10)
        }
        assert caps_seen == expected_caps

    for valid in (0, 64, 80, 88, 96, 128, 192, 256, 512):
        TUNING.validate_config(
            base_q,
            replace(sm121_cfg, sparse_gqa_split_cta_cap=valid),
            gb10,
        )

    for invalid in (-1, -96, True, False):
        with pytest.raises((TypeError, ValueError), match="sparse_gqa_split_cta_cap"):
            TUNING.validate_config(
                base_q,
                replace(sm121_cfg, sparse_gqa_split_cta_cap=invalid),
                gb10,
            )

    # Verify _target_splits CTA cap math across cap=256 and cap=96, explicit override, and scratch reduction.
    caps_kv2 = contract._caps_from_query(
        replace(base_q, max_q_rows=65, kv_heads=2), ordinal=0
    )
    expected_kv2 = {
        1: 64,
        4: 32,
        8: 16,
        12: 8,
        16: 8,
        24: 4,
        32: 4,
        48: 2,
        64: 2,
        65: 1,
    }
    for rows, splits in expected_kv2.items():
        assert contract._target_splits(caps_kv2, rows, split_cta_cap=256) == (
            16,
            splits,
        )
    for rows, splits in ((1, 32), (2, 16), (3, 16), (4, 8)):
        assert contract._target_splits(caps_kv2, rows, split_cta_cap=96) == (16, splits)

    caps_kv1 = contract._caps_from_query(
        replace(base_q, max_q_rows=129, q_heads=12, kv_heads=1), ordinal=0
    )
    expected_kv1 = {
        1: 64,
        4: 32,
        16: 16,
        24: 8,
        32: 8,
        48: 4,
        64: 4,
        96: 2,
        128: 2,
        129: 1,
    }
    for rows, splits in expected_kv1.items():
        assert contract._target_splits(caps_kv1, rows, split_cta_cap=256) == (
            16,
            splits,
        )
    for rows, splits in ((1, 64), (2, 32), (3, 32), (4, 16)):
        assert contract._target_splits(caps_kv1, rows, split_cta_cap=96) == (16, splits)

    caps_kv4 = contract._caps_from_query(
        replace(base_q, max_q_rows=4, q_heads=32, kv_heads=4), ordinal=0
    )
    for rows, splits in ((1, 16), (2, 8), (3, 8), (4, 4)):
        assert contract._target_splits(caps_kv4, rows, split_cta_cap=96) == (16, splits)
    assert contract._target_splits(caps_kv4, 4, split_cta_cap=256) == (16, 16)

    # Explicit attention_splits always overrides automatic split policy.
    fixed_caps = replace(caps_kv2, attention_splits=16)
    assert contract._target_splits(fixed_caps, 64, split_cta_cap=256) == (16, 16)
    assert contract._target_splits(fixed_caps, 4, split_cta_cap=96) == (16, 16)

    # Scratch partial buffer shrinks 8x on kv_heads=2 (product 1024 -> 128) for cap=256
    # and 8/3x on max_q_rows=4, kv_heads=2 (product 128 -> 48, peaked at rows=3, splits=16) for cap=96.
    legacy_layout = contract._scratch_layout(caps_kv2, split_cta_cap=0)
    capped_layout = contract._scratch_layout(caps_kv2, split_cta_cap=256)
    assert legacy_layout[4] == 1024
    assert capped_layout[4] == 128
    assert (
        capped_layout[0].partial_output_nbytes * 8
        == legacy_layout[0].partial_output_nbytes
    )

    caps_kv2_small = contract._caps_from_query(
        replace(base_q, max_q_rows=4, kv_heads=2), ordinal=0
    )
    legacy_small = contract._scratch_layout(caps_kv2_small, split_cta_cap=0)
    capped_small = contract._scratch_layout(caps_kv2_small, split_cta_cap=96)
    assert legacy_small[4] == 128
    assert capped_small[4] == 48
    assert (
        capped_small[0].partial_output_nbytes * 8
        == legacy_small[0].partial_output_nbytes * 3
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"selected_forward_fp8": 1},
        {"kv_dtype": "bfloat16"},
        {"dcp_size": 2, "cp_kv_cache_interleave_size": 4},
        {"q_heads": 34},
    ],
)
def test_selected_forward_fp8_rejects_invalid_queries(changes):
    stock = query(changes.get("kv_dtype", "float8_e4m3fn"))
    candidate = replace(stock, **{"selected_forward_fp8": True, **changes})
    TUNING.validate_query(replace(candidate, selected_forward_fp8=False), DEVICE)
    with pytest.raises(ValueError, match="selected_forward_fp8"):
        TUNING.validate_query(candidate, DEVICE)


def test_selected_forward_fp8_has_one_direct_tile():
    stock = replace(query("float8_e4m3fn"), autotune_effort="audit")
    fp8 = replace(stock, selected_forward_fp8=True)
    assert TUNING.encode_query(fp8) != TUNING.encode_query(stock)
    assert fp8.program_payload() != stock.program_payload()
    device = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
    assert TUNING.default_config(fp8, device).sparse_gqa_direct_kv_warps == 2
    assert {c.sparse_gqa_direct_kv_warps for _, c in TUNING.choices(fp8, device)} == {2}
