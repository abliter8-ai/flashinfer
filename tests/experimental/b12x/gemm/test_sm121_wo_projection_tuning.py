"""Host-only contract tests for SM121 WO projection decode and prefill tuning."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_PRO = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
SM120_128 = DeviceIdentity("nvidia", (12, 0), 128, "SM120 128-SM Boundary")
SM120_127 = DeviceIdentity("nvidia", (12, 0), 127, "SM120 127-SM Boundary")
SM120_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
SM120_LOW_SM = DeviceIdentity("nvidia", (12, 0), 48, "SM120 Green Context 48SM")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")
SM89 = DeviceIdentity("nvidia", (8, 9), 128, "Synthetic SM89")


def _query(
    *,
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    max_tokens: int,
    operation: str = "plain",
    dynamic_tokens: bool = False,
    dtype: str = "bfloat16",
    codegen: FrozenMapping = FrozenMapping(),
    autotune_effort: str = "default",
) -> WoProjectionQuery:
    inv_kw = (
        dict(
            heads_per_group=group_width // 512,
            nope_dim=448,
            rope_dim=64,
            cos_sin_dtype="float32",
        )
        if operation == "inv_rope"
        else {}
    )
    return WoProjectionQuery(
        dtype=dtype,
        max_tokens=max_tokens,
        dynamic_tokens=dynamic_tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        operation=operation,
        codegen=codegen,
        autotune_effort=autotune_effort,
        **inv_kw,
    )


def test_candidate_contract_version():
    assert TUNING.candidate_contract_version == 20


@pytest.mark.parametrize(
    (
        "groups",
        "group_width",
        "rank",
        "hidden",
        "max_tokens",
        "expected_wa",
        "expected_wb",
    ),
    [
        (8, 4096, 1024, 4096, 1, 8, 8),
        (8, 4096, 1024, 5120, 8, 8, 8),
        (4, 4096, 1024, 4096, 9, 8, 4),
        (4, 4096, 1024, 5120, 16, 8, 4),
        (2, 4096, 1024, 5120, 24, 8, 4),
        (2, 4096, 1024, 4096, 25, 4, 4),
        (4, 4096, 1024, 4096, 32, 4, 4),
        (1, 4096, 1024, 4096, 32, 8, 4),
        (2, 2048, 512, 2048, 1, 8, 8),
        (1, 2048, 1024, 2048, 16, 8, 4),
    ],
)
def test_sm121_plain_decode_admits_a16_tc_gemv_default_and_keeps_mxfp8_reachable(
    groups, group_width, rank, hidden, max_tokens, expected_wa, expected_wb
):
    q = _query(
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
        max_tokens=max_tokens,
        operation="plain",
    )
    k_b = groups * rank
    expected = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_b_split_k=2 if (k_b >= 2048 and (k_b // 64) % 2 == 0) else 1,
        wo_a_warps=expected_wa,
        wo_b_warps=expected_wb,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg == expected
    TUNING.validate_config(q, cfg, GB10)

    off_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    aud_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)}
    assert off_set == {expected}
    assert expected in def_set
    assert any(c.backend == "mxfp8" for c in def_set)
    assert def_set <= aud_set


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=2, group_width=1024, rank=512, hidden=2048, max_tokens=16),
        dict(groups=2, group_width=2048, rank=512, hidden=1024, max_tokens=16),
        dict(groups=1, group_width=2048, rank=512, hidden=2560, max_tokens=16),
        dict(groups=2, group_width=512, rank=256, hidden=512, max_tokens=16),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=16,
            dynamic_tokens=True,
        ),
        dict(
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=1,
            codegen=FrozenMapping({"wo_b_fused_tile": "16x64"}),
        ),
        dict(groups=4, group_width=4096, rank=1024, hidden=4096, max_tokens=33),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            dtype="float16",
        ),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            operation="prequantized",
        ),
    ],
)
def test_sm121_plain_decode_boundaries_retain_mxfp8_default(kwargs):
    q = _query(**kwargs)
    cfg = TUNING.default_config(q, GB10)
    assert cfg.backend == "mxfp8"
    TUNING.validate_config(q, cfg, GB10)
    off_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)}
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    assert off_set == {cfg}
    assert cfg in def_set
    assert all(c.backend != "a16_tc_gemv" for c in def_set)
    if q.codegen.get("wo_b_fused_tile", ""):
        audit_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)
        }
        assert all(c.backend != "a16_tc_gemv" for c in audit_set)
        with pytest.raises(ValueError, match="wo_b_fused_tile"):
            TUNING.validate_config(
                q,
                WoProjectionConfig(
                    backend="a16_tc_gemv",
                    decode_tile_n=16,
                    wo_a_split_k=1,
                    wo_a_warps=8,
                    wo_b_warps=8,
                ),
                GB10,
            )


@pytest.mark.parametrize(
    ("operation", "groups", "hidden", "max_tokens", "a_variant", "b_variant"),
    [
        ("prequantized", 8, 5120, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 8, 5120, 2048, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 8, 5120, 2560, "v15_241_sk", "v15_241_sk"),
        ("prequantized", 8, 5120, 3072, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 8, 5120, 4096, "v15_241_sk", "v15_241_sk"),
        ("prequantized", 4, 5120, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 4, 5120, 2048, "v15_241_sk", "v15_241_dp"),
        ("prequantized", 4, 5120, 2560, "v15_241_dp", "v15_241_sk"),
        ("prequantized", 4, 5120, 3072, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 4, 5120, 4096, "v15_241_dp", "v15_241_sk"),
        ("prequantized", 2, 5120, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 2, 5120, 3072, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 2, 5120, 4096, "v15_241_sk", "v15_241_dp"),
        ("prequantized", 8, 4096, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 8, 4096, 2048, "v15_241_dp", "v15_241_sk"),
        ("prequantized", 8, 4096, 3072, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 8, 4096, 4096, "v15_241_sk", "v15_241_dp"),
        ("prequantized", 4, 4096, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 4, 4096, 2048, "v15_241_sk", "v15_241_sk"),
        ("prequantized", 4, 4096, 3072, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 4, 4096, 4096, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 2, 4096, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 2, 4096, 3072, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 2, 4096, 4096, "v15_241_sk", "v15_241_dp"),
        ("prequantized", 4, 7168, 1536, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 4, 7168, 2048, "v15_241_sk", "v15_241_sk"),
        ("prequantized", 4, 7168, 4096, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 4, 3712, 2048, "v15_241_sk", "v15_241_dp"),
        ("prequantized", 4, 3712, 3072, "v15_241_dp", "v15_241_sk"),
        ("prequantized", 4, 3712, 4096, "v15_241_dp", "v15_241_dp"),
        ("prequantized", 2, 3712, 4096, "v15_241_sk", "v15_241_dp"),
        ("plain", 4, 5120, 1536, "v15_241_dp", "v15_241_dp"),
        ("plain", 4, 5120, 3072, "v15_241_dp", "v15_241_dp"),
        ("plain", 8, 4096, 4096, "v15_241_sk", "v15_241_dp"),
        ("inv_rope", 4, 5120, 3072, "v15_241_dp", "v15_241_dp"),
        ("inv_rope", 8, 4096, 4096, "v15_241_sk", "v15_241_dp"),
    ],
)
def test_sm121_prefill_128x256_default_and_reachability(
    operation, groups, hidden, max_tokens, a_variant, b_variant
):
    q = _query(
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=hidden,
        max_tokens=max_tokens,
        operation=operation,
    )
    expected = WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_b_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=False,
        wo_b_evict_first=False,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
        wo_a_prefill_variant=a_variant,
        wo_b_prefill_variant=b_variant,
        programmatic_serialization=False,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg == expected
    TUNING.validate_config(q, cfg, GB10)

    space = TUNING.parameter_space(q, GB10)
    space.validate(TUNING.config_payload(expected))
    if (groups, hidden, max_tokens) in (
        (4, 5120, 1536),
        (4, 5120, 2048),
        (4, 5120, 3072),
        (2, 5120, 4096),
        (8, 4096, 2048),
        (8, 4096, 4096),
    ) and operation == "prequantized":
        off_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)
        }
        assert off_set == {expected}
        def_set = {c for _, c in TUNING.choices(q, GB10)}
        assert expected in def_set
        assert any(
            c.wo_a_mma_tiler_mn == (128, 128)
            and c.wo_b_mma_tiler_mn == (128, 128)
            and c.wo_a_tile_k == 64
            and c.wo_b_tile_k == 64
            for c in def_set
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(groups=8, group_width=4096, rank=1024, hidden=5120, max_tokens=1024),
        dict(groups=8, group_width=4096, rank=1024, hidden=5120, max_tokens=1280),
        dict(groups=4, group_width=4096, rank=1024, hidden=4096, max_tokens=1024),
        dict(groups=4, group_width=4096, rank=1024, hidden=3712, max_tokens=1536),
        dict(groups=2, group_width=4096, rank=1024, hidden=5120, max_tokens=1792),
        dict(groups=2, group_width=4096, rank=1024, hidden=5120, max_tokens=2048),
        dict(groups=2, group_width=4096, rank=1024, hidden=5120, max_tokens=2560),
        dict(groups=2, group_width=4096, rank=1024, hidden=4096, max_tokens=2048),
        dict(groups=1, group_width=4096, rank=1024, hidden=5120, max_tokens=4096),
        dict(groups=4, group_width=2048, rank=1024, hidden=5120, max_tokens=4096),
        dict(groups=8, group_width=4096, rank=512, hidden=5120, max_tokens=4096),
        dict(groups=4, group_width=4096, rank=1024, hidden=3704, max_tokens=4096),
        dict(groups=8, group_width=4096, rank=1040, hidden=5120, max_tokens=4096),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            dynamic_tokens=True,
        ),
    ],
)
def test_sm121_prefill_128x256_boundaries_stay_on_128x128(kwargs):
    q = _query(operation="prequantized", **kwargs)
    cfg = TUNING.default_config(q, GB10)
    assert cfg.wo_a_mma_tiler_mn == (128, 128)
    assert cfg.wo_b_mma_tiler_mn == (128, 128)
    assert cfg.wo_a_tile_k == 64
    assert cfg.wo_b_tile_k == 64
    assert cfg.wo_a_prefill_variant is None
    assert cfg.wo_b_prefill_variant is None
    TUNING.validate_config(q, cfg, GB10)
    TUNING.parameter_space(q, GB10).validate(TUNING.config_payload(cfg))
    if kwargs.get("max_tokens") == 2048 or kwargs.get("dynamic_tokens"):
        assert {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), GB10)
        } == {cfg}


def test_sm121_prefill_128x256_default_vs_audit_effort_gating():
    for m_low in (512, 768):
        q = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=m_low,
            operation="prequantized",
        )
        def_set = {c for _, c in TUNING.choices(q, GB10)}
        assert not any(
            c.wo_a_mma_tiler_mn == (128, 256) or c.wo_b_mma_tiler_mn == (128, 256)
            for c in def_set
        )
        cand_256 = WoProjectionConfig(
            wo_a_mma_tiler_mn=(128, 256),
            wo_b_mma_tiler_mn=(128, 256),
            wo_a_tile_k=64,
            wo_b_tile_k=64,
            wo_a_large_m_unroll=True,
            wo_b_large_m_unroll=True,
            wo_a_preserve_raster=True,
            wo_b_preserve_raster=True,
            wo_a_prefill_variant="v15_241_dp",
            wo_b_prefill_variant="v15_241_dp",
        )
        TUNING.validate_config(q, cand_256, GB10)
        audit_space = TUNING.parameter_space(replace(q, autotune_effort="audit"), GB10)
        audit_space.validate(TUNING.config_payload(cand_256))

    for m_admit in (1024, 1536, 2048):
        q_admit = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=m_admit,
            operation="prequantized",
        )
        def_admit = {c for _, c in TUNING.choices(q_admit, GB10)}
        assert any(
            c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
            for c in def_admit
        )


def test_sm121_defensive_missing_or_zero_sm_count():
    for bad_dev in (
        SimpleNamespace(compute_capability=(12, 1)),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
    ):
        q_pf = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        )
        assert TUNING.default_config(q_pf, bad_dev) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, bad_dev)} == {WoProjectionConfig()}

        q_dec = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=4096,
            max_tokens=8,
            operation="plain",
        )
        cfg = TUNING.default_config(q_dec, bad_dev)
        assert cfg.backend == "a16_tc_gemv"
        TUNING.validate_config(q_dec, cfg, bad_dev)

    # SM120 profiles with missing, None, zero, or negative sm_count must retain
    # the conservative decode default and never enter high-SM decode or prefill paths.
    for bad_sm120 in (
        SimpleNamespace(compute_capability=(12, 0)),
        SimpleNamespace(compute_capability=(12, 0), sm_count=None),
        SimpleNamespace(compute_capability=(12, 0), sm_count=0),
        SimpleNamespace(compute_capability=(12, 0), sm_count=-1),
    ):
        q_pf = _query(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        )
        assert TUNING.default_config(q_pf, bad_sm120) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, bad_sm120)} == {WoProjectionConfig()}

        for tokens in (1, 8, 9, 16, 24, 25, 32):
            q_inv = _query(
                groups=2,
                group_width=4096,
                rank=1024,
                hidden=5120,
                max_tokens=tokens,
                operation="inv_rope",
            )
            warps = 8 if tokens <= 8 else 4
            expected = WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=32 if tokens >= 25 else 16,
                wo_a_split_k=1,
                wo_a_warps=warps,
                wo_b_warps=warps,
            )
            cfg = TUNING.default_config(q_inv, bad_sm120)
            assert cfg == expected
            TUNING.validate_config(q_inv, cfg, bad_sm120)
            assert cfg in {c for _, c in TUNING.choices(q_inv, bad_sm120)}


def test_non_sm121_device_defaults_and_sm120_prefill_gating():
    q_plain = _query(
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
        max_tokens=8,
        operation="plain",
    )
    for dev in (
        SM120_PRO,
        SM120_5090,
        SM120_128,
        SM120_127,
        SM120_5080,
        SM120_LOW_SM,
    ):
        assert TUNING.default_config(q_plain, dev) == WoProjectionConfig()
        dev_choices = [c for _, c in TUNING.choices(q_plain, dev)]
        assert any(c.backend == "mxfp8" for c in dev_choices)
        assert any(c.backend == "a16_tc_gemv" for c in dev_choices)
    for dev in (SM103, SM89, None):
        assert TUNING.default_config(q_plain, dev) == WoProjectionConfig()
        assert all(c.backend == "mxfp8" for _, c in TUNING.choices(q_plain, dev))

    q_pf = _query(
        groups=8,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=4096,
        operation="prequantized",
    )
    # High-SM SM120 devices (sm_count >= 128) promote large prefill to (128, 256, 64).
    for dev in (SM120_PRO, SM120_5090, SM120_128):
        cfg = TUNING.default_config(q_pf, dev)
        assert cfg.wo_a_mma_tiler_mn == (128, 256)
        assert cfg.wo_b_mma_tiler_mn == (128, 256)
        assert cfg.wo_a_tile_k == 64
        assert cfg.wo_b_tile_k == 64
        assert cfg.wo_a_prefill_variant in ("v15_241_sk", "v15_241_dp")
        assert cfg.wo_b_prefill_variant in ("v15_241_sk", "v15_241_dp")
        TUNING.validate_config(q_pf, cfg, dev)
        off_set = {
            c for _, c in TUNING.choices(replace(q_pf, autotune_effort="off"), dev)
        }
        def_set = {c for _, c in TUNING.choices(q_pf, dev)}
        assert off_set == {cfg}
        assert cfg in def_set

    # Mid-SM SM120 devices (65 <= sm_count < 128, including 84-SM RTX 5080) keep
    # standard non-(128, 256) defaults while leaving (128, 256) searchable.
    for dev in (SM120_5080, SM120_127):
        cfg = TUNING.default_config(q_pf, dev)
        assert cfg.wo_a_mma_tiler_mn != (128, 256)
        assert cfg.wo_b_mma_tiler_mn != (128, 256)
        assert cfg.wo_a_prefill_variant is None
        assert cfg.wo_b_prefill_variant is None
        TUNING.validate_config(q_pf, cfg, dev)
        def_set = {c for _, c in TUNING.choices(q_pf, dev)}
        assert cfg in def_set
        assert any(
            c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
            for c in def_set
        )

    # Low-SM SM120 (green-context 48 SMs) retains its non-(128, 256) default
    # while allowing autotune to race legal (128, 256) candidates.
    cfg_low120 = TUNING.default_config(q_pf, SM120_LOW_SM)
    assert cfg_low120.wo_a_mma_tiler_mn != (128, 256)
    assert cfg_low120.wo_b_mma_tiler_mn != (128, 256)
    assert cfg_low120.wo_a_prefill_variant is None
    assert cfg_low120.wo_b_prefill_variant is None
    assert any(
        c.wo_a_mma_tiler_mn == (128, 256) and c.wo_b_mma_tiler_mn == (128, 256)
        for _, c in TUNING.choices(q_pf, SM120_LOW_SM)
    )
    for dev in (SM103, SM89, None):
        assert TUNING.default_config(q_pf, dev) == WoProjectionConfig()
        assert {c for _, c in TUNING.choices(q_pf, dev)} == {WoProjectionConfig()}


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=1536,
            operation="prequantized",
            dynamic_tokens=True,
        ),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            operation="plain",
            dynamic_tokens=True,
        ),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=5120,
            max_tokens=1535,
            operation="prequantized",
        ),
        dict(
            groups=4,
            group_width=2048,
            rank=1024,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        ),
        dict(
            groups=4,
            group_width=4096,
            rank=1024,
            hidden=3712,
            max_tokens=4096,
            operation="prequantized",
        ),
        dict(
            groups=8,
            group_width=4096,
            rank=128,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        ),
        dict(
            groups=8,
            group_width=4096,
            rank=272,
            hidden=5120,
            max_tokens=4096,
            operation="prequantized",
        ),
    ],
)
def test_sm120_prefill_128x256_boundaries_retain_standard_default(kwargs):
    q = _query(**kwargs)
    for dev in (SM120_PRO, SM120_5090):
        cfg = TUNING.default_config(q, dev)
        assert cfg.wo_a_mma_tiler_mn != (128, 256)
        assert cfg.wo_b_mma_tiler_mn != (128, 256)
        assert cfg.wo_a_prefill_variant is None
        assert cfg.wo_b_prefill_variant is None
        TUNING.validate_config(q, cfg, dev)
        assert {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), dev)
        } == {cfg}
        assert cfg in {c for _, c in TUNING.choices(q, dev)}


@pytest.mark.parametrize(
    ("groups", "rank", "hidden", "max_tokens", "operation", "exp_a", "exp_b"),
    [
        # Partial tail waves within <= 8 full waves select Hybrid Stream-K.
        (4, 1024, 5120, 1536, "prequantized", "v15_241_sk", "v15_241_sk"),
        (4, 1024, 5120, 4096, "prequantized", "v15_241_sk", "v15_241_sk"),
        # Exact rank=256 boundary (rank >= 256 and rank % 32 == 0) is admitted.
        (4, 256, 4096, 1536, "plain", "v15_241_sk", "v15_241_sk"),
        # Exact wave multiple on 188 SMs (47 * 16 = 752 = 4 * 188) selects DP.
        (4, 1024, 4096, 6016, "plain", "v15_241_dp", "v15_241_dp"),
        # Huge-M tiny tail (> 8 full waves, 148 / 4096 = 3.61% < 4%) selects DP
        # via streamk_should_auto_enable even though streamk_required_bytes > 0.
        (4, 1024, 4096, 32768, "prequantized", "v15_241_dp", "v15_241_dp"),
    ],
)
def test_sm120_high_sm_prefill_128x256_sk_and_dp_selection(
    groups, rank, hidden, max_tokens, operation, exp_a, exp_b
):
    q = _query(
        groups=groups,
        group_width=4096,
        rank=rank,
        hidden=hidden,
        max_tokens=max_tokens,
        operation=operation,
    )
    cfg = TUNING.default_config(q, SM120_PRO)
    assert cfg == WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 256),
        wo_b_mma_tiler_mn=(128, 256),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_swap_ab=False,
        wo_b_swap_ab=False,
        wo_a_evict_first=False,
        wo_b_evict_first=False,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
        wo_a_prefill_variant=exp_a,
        wo_b_prefill_variant=exp_b,
        programmatic_serialization=False,
    )
    TUNING.validate_config(q, cfg, SM120_PRO)
    assert {
        c for _, c in TUNING.choices(replace(q, autotune_effort="off"), SM120_PRO)
    } == {cfg}
    assert cfg in {c for _, c in TUNING.choices(q, SM120_PRO)}


@pytest.mark.parametrize(
    ("hidden", "max_tokens", "operation"),
    [
        (3716, 64, "plain"),
        (3716, 4096, "prequantized"),
        (4098, 64, "plain"),
        (5121, 64, "plain"),
    ],
)
@pytest.mark.parametrize("dev", [GB10, SM120_PRO])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_dense_prefill_unaligned_hidden_leaves_wob_geometry_automatic(
    hidden, max_tokens, operation, dev, effort
):
    """When hidden * 2 % 16 != 0, dense autotuning leaves WO-B geometry automatic."""
    q = _query(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=hidden,
        max_tokens=max_tokens,
        operation=operation,
        autotune_effort=effort,
    )
    cfg = TUNING.default_config(q, dev)
    assert cfg == WoProjectionConfig()
    TUNING.validate_config(q, cfg, dev)
    choices = [c for _, c in TUNING.choices(q, dev)]
    assert choices == [WoProjectionConfig()]


@pytest.mark.parametrize("dev", [GB10, SM120_PRO, SM103, None])
def test_grouped_wo_a_unaligned_rank_rejected_at_query_and_caps(dev):
    """Grouped WO-A with rank * 2 % 16 != 0 (e.g. groups=32, rank=68) is rejected cleanly."""
    from b12x.gemm import wo_projection as wo

    q = _query(
        groups=32,
        group_width=4096,
        rank=68,
        hidden=5120,
        max_tokens=64,
        operation="plain",
        autotune_effort="default",
    )
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        TUNING.validate_query(q, dev)
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        TUNING.validate_config(q, WoProjectionConfig(), dev)
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        TUNING.default_config(q, dev)
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        list(TUNING.choices(q, dev))
    with pytest.raises(ValueError, match="16-byte-aligned rank row stride"):
        wo.Caps(
            device="cpu",
            max_tokens=64,
            groups=32,
            group_width=4096,
            rank=68,
            hidden=5120,
        )


def test_validate_a16_tc_gemv_source_strides_plain_and_inv_rope_cpu():
    """Host-side stride/shape contract covers plain, grouped inv_rope, and head-major inv_rope."""
    import torch

    from b12x.gemm.wo_projection._tc_gemv import validate_a16_tc_gemv_source_strides

    # Plain mode: contiguous and 16B-aligned padded views pass; narrow width [2, 2, 4088] fails.
    plain = torch.empty((2, 2, 4096), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        plain, groups=2, group_width=4096, max_tokens=2
    ) == (2 * 4096 * 2, 4096 * 2)
    padded = torch.empty((2, 2, 4224), dtype=torch.bfloat16)[..., :4096]
    assert validate_a16_tc_gemv_source_strides(
        padded, groups=2, group_width=4096, max_tokens=2
    ) == (2 * 4224 * 2, 4224 * 2)
    # tokens == 1 and groups == 1 boundaries ignore unused outer strides.
    single_tok = torch.empty((1, 1, 512), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        single_tok, groups=1, group_width=512, max_tokens=1
    ) == (512 * 2, 512 * 2)
    # Contiguous narrower width [2, 2, 4088] must be rejected against group_width=4096.
    narrow = torch.empty((2, 2, 4088), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="prepared geometry"):
        validate_a16_tc_gemv_source_strides(
            narrow, groups=2, group_width=4096, max_tokens=2
        )
    # Exceeding max_tokens must be rejected.
    with pytest.raises(ValueError, match="out of range"):
        validate_a16_tc_gemv_source_strides(
            plain, groups=2, group_width=4096, max_tokens=1
        )
    # Non-unit inner stride and unaligned group/token strides fail.
    bad_inner = plain.transpose(1, 2).contiguous().transpose(1, 2)
    with pytest.raises(ValueError, match="unit innermost stride"):
        validate_a16_tc_gemv_source_strides(bad_inner, groups=2, group_width=4096)
    bad_align = torch.empty((2, 2, 4097), dtype=torch.bfloat16)[..., :4096]
    with pytest.raises(ValueError, match="16-byte aligned"):
        validate_a16_tc_gemv_source_strides(bad_align, groups=2, group_width=4096)

    # fuse_inv_rope=True: grouped [m, groups, group_width] passes (direct kernel callers).
    grouped_inv = torch.empty((8, 2, 4096), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        grouped_inv, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
    ) == (2 * 4096 * 2, 4096 * 2)

    # fuse_inv_rope=True: head-major [m, heads, head_dim] contiguous and row-padded pass.
    head_major = torch.empty((2, 16, 512), dtype=torch.bfloat16)
    assert validate_a16_tc_gemv_source_strides(
        head_major, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
    ) == (16 * 512 * 2, 4096 * 2)
    row_padded = torch.empty((2, 18, 512), dtype=torch.bfloat16)[:, :16, :]
    assert validate_a16_tc_gemv_source_strides(
        row_padded, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
    ) == (18 * 512 * 2, 4096 * 2)

    # fuse_inv_rope=True with heads_per_group == 1 (group_width == head_dim) allows 16B-padded stride(1).
    hpg1_padded = torch.empty((2, 2, 576), dtype=torch.bfloat16)[..., :512]
    assert validate_a16_tc_gemv_source_strides(
        hpg1_padded, groups=2, group_width=512, fuse_inv_rope=True, head_dim=512
    ) == (2 * 576 * 2, 576 * 2)

    # fuse_inv_rope=True rejects head-strided views when heads_per_group > 1 and wrong shapes.
    head_strided = torch.empty((2, 16, 520), dtype=torch.bfloat16)[..., :512]
    with pytest.raises(ValueError, match="contiguous across heads"):
        validate_a16_tc_gemv_source_strides(
            head_strided, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
        )
    bad_head_shape = torch.empty((2, 16, 504), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="inverse-RoPE source shape"):
        validate_a16_tc_gemv_source_strides(
            bad_head_shape, groups=2, group_width=4096, fuse_inv_rope=True, head_dim=512
        )


def test_run_inv_rope_wo_a_rejects_invalid_positions_and_cos_sin_cache_cpu(monkeypatch):
    """bind_inv_rope and split run_inv_rope_wo_a validate positions and cos_sin_cache."""
    from types import SimpleNamespace

    import torch

    from b12x.gemm._shared import wo_mxfp8
    from b12x.gemm.wo_projection._preparation import _A16WOScratchState, _PreparedWO

    class _DummyScratchState:
        def scratch_specs(self):
            return (SimpleNamespace(device=torch.device("cpu")),)

    query = WoProjectionQuery(
        max_tokens=2,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        dtype="bfloat16",
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    wo_a = SimpleNamespace(
        values=torch.empty((2, 1024, 4096), dtype=torch.uint8),
        scale_mma=torch.empty((1,), dtype=torch.uint8),
    )

    def _never_called(*_args, **_kwargs):
        raise AssertionError(
            "kernel launcher must not be called on invalid aux tensors"
        )

    st_a16 = _PreparedWO(
        _scratch_state=_DummyScratchState(),
        query=query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=_never_called,
        a16_wo_b=None,
        a16_split_k=1,
    )
    st_ordinary = _PreparedWO(
        _scratch_state=_DummyScratchState(),
        query=query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=SimpleNamespace(quantize_a_inv_rope=_never_called),
        a16_wo_a=None,
        a16_wo_b=None,
        a16_split_k=1,
    )
    o = torch.empty((2, 16, 512), dtype=torch.bfloat16)
    good_pos = torch.arange(2, dtype=torch.int64)
    good_cs = torch.empty((8, 64), dtype=torch.float32)

    short_pos = torch.arange(1, dtype=torch.int64)
    strided_pos = torch.arange(4, dtype=torch.int64)[::2]
    zero_row_cs = torch.empty((0, 64), dtype=torch.float32)
    short_cs = torch.empty((8, 32), dtype=torch.float32)
    non_unit_cs = torch.empty((8, 128), dtype=torch.float32)[:, ::2]
    unaligned_row_cs = torch.empty((8, 66), dtype=torch.float32)[:, :64]

    for st in (st_a16, st_ordinary):
        for bad_pos in (short_pos, strided_pos):
            with pytest.raises(ValueError, match="WO inverse-RoPE positions"):
                st.run_inv_rope_wo_a(
                    o=o,
                    positions=bad_pos,
                    cos_sin_cache=good_cs,
                    wo_a=wo_a,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    scratch=(),
                )
        for bad_cs in (zero_row_cs, short_cs, non_unit_cs):
            with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
                st.run_inv_rope_wo_a(
                    o=o,
                    positions=good_pos,
                    cos_sin_cache=bad_cs,
                    wo_a=wo_a,
                    heads_per_group=8,
                    nope_dim=448,
                    rope_dim=64,
                    scratch=(),
                )

    with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
        st_a16.run_inv_rope_wo_a(
            o=o,
            positions=good_pos,
            cos_sin_cache=unaligned_row_cs,
            wo_a=wo_a,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            scratch=(),
        )

    caps = wo_mxfp8.WOProjectionScratchCaps(
        device=torch.device("cpu"),
        max_tokens=2,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    a16_scratch_state = _A16WOScratchState(caps, SimpleNamespace(wo_a_split_k=1))
    a16_scratch = torch.empty(
        a16_scratch_state.scratch_specs()[0].shape, dtype=torch.uint8
    )
    weights = SimpleNamespace(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        sfb_k_replicated=False,
        wo_a=wo_a,
        wo_b=None,
    )
    st_a16_bind = _PreparedWO(
        _scratch_state=a16_scratch_state,
        query=query,
        ordinary_a=None,
        ordinary_b=None,
        fused_b=None,
        quantizers=None,
        a16_wo_a=_never_called,
        a16_wo_b=None,
        a16_split_k=1,
    )
    monkeypatch.setattr(
        wo_mxfp8,
        "_validate_wo_projection_inv_rope_inputs",
        lambda *, o, **_kwargs: int(o.shape[0]),
    )
    binding = st_a16_bind.bind_inv_rope(
        scratch=a16_scratch,
        o=o,
        positions=good_pos,
        cos_sin_cache=good_cs,
        weights=weights,
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
    )
    assert binding.cos_sin_cache is good_cs
    for bad_cs in (zero_row_cs, short_cs, non_unit_cs, unaligned_row_cs):
        with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
            st_a16_bind.bind_inv_rope(
                scratch=a16_scratch,
                o=o,
                positions=good_pos,
                cos_sin_cache=bad_cs,
                weights=weights,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
            )


def test_a16_tc_gemv_plain_strided_source_gpu_parity_and_rejection():
    """Plain A16 TC-GEMV honors 16B-aligned source strides and rejects unaligned ones."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip(
            "SM121 A16 TC-GEMV default GPU test requires compute capability 12.1"
        )

    caps = wo.Caps(
        device=device, max_tokens=2, groups=2, group_width=4096, rank=1024, hidden=5120
    )
    plan = wo.plan(caps)
    assert TUNING.default_config(plan.query, identity).backend == "a16_tc_gemv"

    torch.manual_seed(20261213)
    w_a = (torch.randn((2, 1024, 4096), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((5120, 2048), device=device) * 0.02).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="a16-strided",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        # Fill padding columns with NaN to ensure the kernel never reads beyond group_width.
        backing = torch.full(
            (2, 2, 4224), float("nan"), dtype=torch.bfloat16, device=device
        )
        backing[..., :4096].normal_(0, 0.1)
        src_strided = backing[..., :4096]
        src_contig = src_strided.contiguous()
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out_strided = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )
        out_contig = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )
        b_s = st.bind(
            scratch=sc, source_tgd=src_strided, weights=weights, out=out_strided
        )
        st.run(b_s)
        b_c = st.bind(
            scratch=sc, source_tgd=src_contig, weights=weights, out=out_contig
        )
        st.run(b_c)
        torch.cuda.synchronize()

        assert torch.isfinite(out_strided).all()
        torch.testing.assert_close(out_strided, out_contig, rtol=0, atol=0)
        ref_mid = torch.einsum("tgd,grd->tgr", src_contig.float(), w_a.float()).reshape(
            2, 2048
        )
        ref = ref_mid @ w_b.float().T
        cos = torch.nn.functional.cosine_similarity(
            out_strided.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995

        # Unaligned row/group strides and non-unit inner stride fail fast at bind time.
        bad_stride = torch.empty((2, 2, 4097), dtype=torch.bfloat16, device=device)[
            ..., :4096
        ]
        with pytest.raises(ValueError, match="16-byte aligned"):
            st.bind(scratch=sc, source_tgd=bad_stride, weights=weights, out=out_strided)
        bad_inner = src_contig.transpose(1, 2).contiguous().transpose(1, 2)
        with pytest.raises(ValueError, match="unit innermost stride"):
            st.bind(scratch=sc, source_tgd=bad_inner, weights=weights, out=out_strided)

        # Split run_wo_a must enforce exact prepared shape (reject [2, 2, 4088] against group_width=4096).
        narrow_src = torch.empty((2, 2, 4088), dtype=torch.bfloat16, device=device)
        with pytest.raises(ValueError, match="prepared geometry"):
            st.run_wo_a(source_tgd=narrow_src, wo_a=weights.wo_a, scratch=sc)
        with pytest.raises(ValueError, match="dtype differs"):
            st.run_wo_a(source_tgd=src_contig.float(), wo_a=weights.wo_a, scratch=sc)
        with pytest.raises(ValueError, match="device differs"):
            st.run_wo_a(source_tgd=src_contig.cpu(), wo_a=weights.wo_a, scratch=sc)


def test_a16_tc_gemv_inv_rope_bind_and_run_wo_a_gpu():
    """inv_rope A16 TC-GEMV accepts contiguous/row-padded heads and rejects head-strided/wrong shapes."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability not in ((12, 0), (12, 1)):
        pytest.skip("A16 TC-GEMV inv_rope test requires SM120/SM121")

    caps = wo.Caps(
        device=device, max_tokens=2, groups=2, group_width=4096, rank=1024, hidden=5120
    )
    plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": 8,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int32",
            "cos_sin_dtype": "float32",
        },
    )
    assert TUNING.default_config(plan.query, identity).backend == "a16_tc_gemv"

    torch.manual_seed(20261214)
    w_a = (torch.randn((2, 1024, 4096), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((5120, 2048), device=device) * 0.02).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="a16-inv-rope",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        positions = torch.tensor([0, 3], dtype=torch.int32, device=device)
        cos_sin = torch.randn((16, 64), dtype=torch.float32, device=device)
        backing = torch.full(
            (2, 18, 512), float("nan"), dtype=torch.bfloat16, device=device
        )
        backing[:, :16, :].normal_(0, 0.1)
        o_padded = backing[:, :16, :]
        o_contig = o_padded.contiguous()
        out_padded = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )
        out_contig = torch.full(
            (2, 5120), float("nan"), dtype=torch.bfloat16, device=device
        )

        b_p = st.bind_inv_rope(
            scratch=sc,
            o=o_padded,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            out=out_padded,
        )
        st.run_inv_rope(b_p)
        b_c = st.bind_inv_rope(
            scratch=sc,
            o=o_contig,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
            out=out_contig,
        )
        st.run_inv_rope(b_c)
        torch.cuda.synchronize()
        assert torch.isfinite(out_padded).all()
        torch.testing.assert_close(out_padded, out_contig, rtol=0, atol=0)

        head_strided = torch.empty((2, 16, 520), dtype=torch.bfloat16, device=device)[
            ..., :512
        ]
        with pytest.raises(ValueError, match="contiguous across heads"):
            st.bind_inv_rope(
                scratch=sc,
                o=head_strided,
                positions=positions,
                cos_sin_cache=cos_sin,
                weights=weights,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                out=out_padded,
            )
        wrong_shape = torch.empty((2, 16, 504), dtype=torch.bfloat16, device=device)
        with pytest.raises(ValueError, match="prepared geometry"):
            st.run_inv_rope_wo_a(
                o=wrong_shape,
                positions=positions,
                cos_sin_cache=cos_sin,
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE positions"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=positions[:1],
                cos_sin_cache=cos_sin,
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE positions"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=torch.arange(4, device=device, dtype=torch.int32)[::2],
                cos_sin_cache=cos_sin,
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=positions,
                cos_sin_cache=cos_sin[:, :32].contiguous(),
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )
        with pytest.raises(ValueError, match="WO inverse-RoPE cos_sin_cache"):
            st.run_inv_rope_wo_a(
                o=o_contig,
                positions=positions,
                cos_sin_cache=torch.empty((8, 66), dtype=torch.float32, device=device)[
                    :, :64
                ],
                wo_a=weights.wo_a,
                heads_per_group=8,
                nope_dim=448,
                rope_dim=64,
                scratch=sc,
            )


def test_sm121_wob_unaligned_hidden_5121_prepares_and_runs():
    """hidden=5121 (10242B C-row stride) prepares with automatic swapped WO-B on SM121."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    caps = wo.Caps(
        device=device, max_tokens=64, groups=2, group_width=4096, rank=1024, hidden=5121
    )
    plan = wo.plan(caps)
    assert TUNING.default_config(plan.query, identity) == WoProjectionConfig()

    torch.manual_seed(20261214)
    w_a = (torch.randn((2, 1024, 4096), device=device) * 0.02).bfloat16()
    w_b = (torch.randn((5121, 2048), device=device) * 0.02).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="wob-h5121",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        src = (torch.randn((64, 2, 4096), device=device) * 0.1).bfloat16()
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        out = torch.full((64, 5121), float("nan"), dtype=torch.bfloat16, device=device)
        b = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
        st.run(b)
        torch.cuda.synchronize()

        assert torch.isfinite(out).all()
        ref_mid = torch.einsum("tgd,grd->tgr", src.float(), w_a.float()).reshape(
            64, 2048
        )
        ref = ref_mid @ w_b.float().T
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.flatten(), dim=0
        ).item()
        assert cos > 0.995


def test_grouped_woa_pstep_rope_info_compile_time_gating():
    """Compile-time pstep RoPE gating skips non-RoPE K pairs for aligned head_dim."""
    from b12x.gemm.wo_projection._tc_gemv import GroupedWoaTCGemvKernel

    # K=4096, sk=1, warps=8 -> 4 pair_steps of 128 elements within head_dim=512.
    # Only pstep=3 (head offsets 384..511) overlaps nope_dim=448..511.
    k_sk1 = GroupedWoaTCGemvKernel(
        groups=2,
        rank=1024,
        group_width=4096,
        max_m_tiles=1,
        split_k=1,
        warps=8,
        fuse_inv_rope=True,
        head_dim=512,
        nope_dim=448,
        rope_dim=64,
    )
    assert k_sk1.pair_steps == 4
    assert [k_sk1._pstep_rope_info(p) for p in range(4)] == [
        (False, 0),
        (False, 128),
        (False, 256),
        (True, 384),
    ]

    # sk=2, warps=8 -> 2 pair_steps per warp, stride_gcd=256: pstep=0 is always nope,
    # pstep=1 hits rope on half the warps (single_head_base=None -> runtime bitmask).
    k_sk2 = GroupedWoaTCGemvKernel(
        groups=2,
        rank=1024,
        group_width=4096,
        max_m_tiles=1,
        split_k=2,
        warps=8,
        fuse_inv_rope=True,
        head_dim=512,
        nope_dim=448,
        rope_dim=64,
    )
    assert k_sk2.pair_steps == 2
    assert [k_sk2._pstep_rope_info(p) for p in range(2)] == [
        (False, None),
        (True, None),
    ]

    # Plain mode never emits inverse-RoPE work.
    k_plain = GroupedWoaTCGemvKernel(
        groups=2,
        rank=1024,
        group_width=4096,
        max_m_tiles=1,
        split_k=1,
        warps=8,
        fuse_inv_rope=False,
    )
    assert all(k_plain._pstep_rope_info(p) == (False, None) for p in range(4))


def test_grouped_woa_alignment_validation_and_inv_rope_parity():
    """Validate WO-A alignment guards and pipelined/lifted inverse-RoPE GPU parity."""
    import torch

    from b12x.gemm._shared.wo_mxfp8 import (
        materialize_mxfp8_scale_rows,
        quantize_wo_projection_weights_mxfp8_torch,
    )
    from b12x.gemm.wo_projection._tc_gemv import (
        compile_grouped_woa_tc_gemv,
        wo_a16_tc_gemv_flags_bytes,
        wo_a16_tc_gemv_splitk_bytes,
    )
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    ordinal = int(device.index or 0)

    # Alignment guards for paired 256-bit weight loads and vectorized 128-bit tmp stores.
    groups_al, rank_al, k_al = 2, 64, 512
    fn_al = compile_grouped_woa_tc_gemv(
        ordinal, groups_al, rank_al, k_al, 8, 1, 2, use_pdl=False, use_dsmem=False
    )
    w_a_raw = (torch.randn((groups_al, rank_al, k_al), device=device) * 0.05).bfloat16()
    w_b_raw = (torch.randn((64, groups_al * rank_al), device=device) * 0.05).bfloat16()
    weights_al = quantize_wo_projection_weights_mxfp8_torch(w_a_raw, w_b_raw)
    src_al = (
        torch.randn((4, groups_al, k_al), device=device, dtype=torch.bfloat16) * 0.2
    )
    tmp_al = torch.empty((4, groups_al * rank_al), device=device, dtype=torch.bfloat16)

    w_backing = torch.empty(
        groups_al * rank_al * k_al + 16, device=device, dtype=torch.uint8
    )
    w_mis = w_backing[16:].view(groups_al, rank_al, k_al).view(torch.float8_e4m3fn)
    assert w_mis.data_ptr() % 32 == 16
    with pytest.raises(ValueError, match="32-byte-aligned weight storage"):
        fn_al(
            src_al,
            None,
            None,
            w_mis,
            weights_al.wo_a.scale_mma,
            tmp_al,
            None,
            None,
            None,
        )

    o_backing = torch.empty(
        4 * groups_al * rank_al + 1, device=device, dtype=torch.bfloat16
    )
    o_mis = o_backing[1:].view(4, groups_al * rank_al)
    assert o_mis.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte-aligned output storage"):
        fn_al(
            src_al,
            None,
            None,
            weights_al.wo_a.values,
            weights_al.wo_a.scale_mma,
            o_mis,
            None,
            None,
            None,
        )

    # Grouped WO-A 2g x (1024, 4096) parity for plain and lifted inv_rope across M and split-K.
    torch.manual_seed(9400)
    groups, rank, width = 2, 1024, 4096
    w_a = (torch.randn((groups, rank, width), device=device) * 0.03).bfloat16()
    w_b = (torch.randn((64, groups * rank), device=device) * 0.03).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)
    scale_rows = materialize_mxfp8_scale_rows(weights.wo_a)
    w_a_deq = weights.wo_a.values.permute(2, 0, 1).float() * torch.exp2(
        scale_rows.view(torch.uint8).float() - 127.0
    ).repeat_interleave(32, dim=-1)
    max_pos = 32
    ang = torch.randn((max_pos, 32), device=device, dtype=torch.float32) * 0.5
    cs = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).contiguous()

    for fuse_inv_rope in (False, True):
        for sk, warps, use_dsmem in ((1, 8, False), (2, 8, False), (2, 8, True)):
            for m in (1, 4, 7, 8, 16):
                if m == 16 and use_dsmem:
                    continue
                fn = compile_grouped_woa_tc_gemv(
                    ordinal,
                    groups,
                    rank,
                    width,
                    m,
                    sk,
                    warps,
                    fuse_inv_rope=fuse_inv_rope,
                    head_dim=512,
                    nope_dim=448,
                    rope_dim=64,
                    use_pdl=False,
                    use_dsmem=use_dsmem,
                )
                tmp = torch.full(
                    (m, groups * rank),
                    float("nan"),
                    device=device,
                    dtype=torch.bfloat16,
                )
                sc = fl = None
                if sk > 1 and not use_dsmem:
                    sc = torch.empty(
                        wo_a16_tc_gemv_splitk_bytes(m, groups, rank, sk) // 4,
                        device=device,
                        dtype=torch.float32,
                    )
                    fl = torch.zeros(
                        wo_a16_tc_gemv_flags_bytes(groups, rank, sk) // 4,
                        device=device,
                        dtype=torch.uint32,
                    )
                if fuse_inv_rope:
                    o = (
                        torch.randn(
                            (m, groups * 8, 512), device=device, dtype=torch.bfloat16
                        )
                        * 0.2
                    )
                    pos = torch.arange(m, device=device, dtype=torch.int64)
                    fn(
                        o,
                        pos,
                        cs,
                        weights.wo_a.values,
                        weights.wo_a.scale_mma,
                        tmp,
                        sc,
                        fl,
                        None,
                    )
                    torch.cuda.synchronize()
                    x_ref = o.float().clone()
                    c = cs[pos, :32][:, None, :]
                    s = cs[pos, 32:][:, None, :]
                    ev = x_ref[..., 448::2].clone()
                    od = x_ref[..., 449::2].clone()
                    x_ref[..., 448::2] = (ev * c + od * s).to(torch.bfloat16).float()
                    x_ref[..., 449::2] = (od * c - ev * s).to(torch.bfloat16).float()
                    x_ref = x_ref.view(m, groups, width)
                else:
                    src = (
                        torch.randn(
                            (m, groups, width), device=device, dtype=torch.bfloat16
                        )
                        * 0.2
                    )
                    fn(
                        src,
                        None,
                        None,
                        weights.wo_a.values,
                        weights.wo_a.scale_mma,
                        tmp,
                        sc,
                        fl,
                        None,
                    )
                    torch.cuda.synchronize()
                    x_ref = src.float()
                ref = torch.einsum("tgd,grd->tgr", x_ref, w_a_deq).reshape(
                    m, groups * rank
                )
                assert torch.isfinite(tmp).all()
                torch.testing.assert_close(tmp.float(), ref, rtol=2e-2, atol=2e-2)


def test_sm121_wo_projection_keeps_sk2_wob_default_and_exposes_sk1_and_non_dsmem_candidates():
    """SM121 WO tuning keeps WO-B split_k=2 default for K_b>=2048 and races sk=1 and non-DSMEM split-K."""
    from b12x.gemm import wo_projection as wo

    q = _query(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=8,
        operation="inv_rope",
    )
    default_cfg = TUNING.default_config(q, GB10)
    assert default_cfg.wo_b_split_k == 2
    assert default_cfg.wo_a_dsmem is None
    assert default_cfg.wo_b_dsmem is None

    # Smaller K_b (< 2048) retains wo_b_split_k=1 as default.
    q_small_kb = _query(
        groups=1,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=8,
        operation="inv_rope",
    )
    assert TUNING.default_config(q_small_kb, GB10).wo_b_split_k == 1

    # Verify _compile_jobs passes wo_b_split_k=2 for the default SM121 config and
    # supports explicit wo_b_split_k=1 / wo_b_dsmem=False selections.
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    decl = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": 8,
            "nope_dim": 448,
            "rope_dim": 64,
            "cos_sin_dtype": "float32",
        },
    )
    dev_gb10 = SimpleNamespace(identity=GB10, ordinal=0)
    jobs_def = decl._compile_jobs(default_cfg, dev_gb10)
    woa_job_def = next(j for j in jobs_def if j.factory.endswith(":compile_a16_wo_a"))
    wob_job_def = next(j for j in jobs_def if j.factory.endswith(":compile_a16_wo_b"))
    # Uniform compile-job arity: explicit use_dsmem at the final position.
    assert len(woa_job_def.args) == 13
    assert woa_job_def.args[12] is None
    assert len(wob_job_def.args) == 9
    assert wob_job_def.args[5] == 2
    assert wob_job_def.args[8] is None

    cfg_sk1 = replace(default_cfg, wo_b_split_k=1, wo_b_dsmem=None)
    TUNING.validate_config(q, cfg_sk1, GB10)
    jobs_sk1 = decl._compile_jobs(cfg_sk1, dev_gb10)
    wob_job_sk1 = next(j for j in jobs_sk1 if j.factory.endswith(":compile_a16_wo_b"))
    assert len(wob_job_sk1.args) == 9
    assert wob_job_sk1.args[5] == 1
    assert wob_job_sk1.args[8] is None

    cfg_sk2_nodsmem = replace(default_cfg, wo_b_split_k=2, wo_b_dsmem=False)
    TUNING.validate_config(q, cfg_sk2_nodsmem, GB10)
    jobs_sk2 = decl._compile_jobs(cfg_sk2_nodsmem, dev_gb10)
    wob_job_sk2 = next(j for j in jobs_sk2 if j.factory.endswith(":compile_a16_wo_b"))
    assert len(wob_job_sk2.args) == 9
    assert wob_job_sk2.args[5] == 2
    assert wob_job_sk2.args[8] is False

    # Default search races WO-B sk=1 warps=8 alongside sk=2 auto-DSMEM, and
    # races WO-A sk=2..4 auto-DSMEM alongside explicit high-occupancy non-DSMEM.
    def_set = {c for _, c in TUNING.choices(q, GB10)}
    aud_set = {c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), GB10)}
    assert default_cfg in def_set
    assert def_set <= aud_set
    assert any(
        c.backend == "a16_tc_gemv" and c.wo_b_split_k == 1 and c.wo_b_warps == 8
        for c in def_set
    )
    assert any(
        c.backend == "a16_tc_gemv"
        and c.wo_b_split_k == 2
        and c.wo_b_warps == 8
        and c.wo_b_dsmem is None
        for c in def_set
    )
    for sk_a in (2, 4):
        assert any(
            c.backend == "a16_tc_gemv"
            and c.wo_a_split_k == sk_a
            and c.wo_a_dsmem is False
            for c in def_set
        )
        assert any(
            c.backend == "a16_tc_gemv"
            and c.wo_a_split_k == sk_a
            and c.wo_a_dsmem is None
            for c in def_set
        )
        assert any(
            c.backend == "a16_tc_gemv"
            and c.wo_a_split_k == sk_a
            and c.wo_a_dsmem is True
            for c in aud_set
        )
    assert any(
        c.backend == "a16_tc_gemv" and c.wo_b_split_k == 2 and c.wo_b_dsmem is False
        for c in aud_set
    )

    # Non-SM121 devices keep wo_b_split_k=1 without DSMEM split-K overrides.
    sm120_set = {c for _, c in TUNING.choices(q, SM120_PRO)}
    assert all(
        c.wo_b_split_k == 1 and c.wo_a_dsmem is None and c.wo_b_dsmem is None
        for c in sm120_set
    )

    # Validation rejects mismatched DSMEM or split-K settings.
    for bad in (
        WoProjectionConfig(
            backend="a16_tc_gemv", decode_tile_n=16, wo_a_split_k=1, wo_a_dsmem=False
        ),
        WoProjectionConfig(
            backend="a16_tc_gemv", decode_tile_n=16, wo_b_split_k=1, wo_b_dsmem=True
        ),
        WoProjectionConfig(backend="mxfp8", wo_b_split_k=2),
        WoProjectionConfig(backend="mxfp8", wo_a_dsmem=False),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_config(q, bad, GB10)


def test_wo_projection_a16_non_dsmem_splitk_woa_and_wob_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    """Prepared WO projection runs non-DSMEM split-K via shared layout for run() and run_wo_b()."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import (
        materialize_mxfp8_scale_rows,
        quantize_wo_projection_weights_mxfp8_torch,
    )
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as bs_tc
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    wo_prep.compile_a16_wo_a.cache_clear()
    wo_prep.compile_a16_wo_b.cache_clear()
    wo_tc.compile_grouped_woa_tc_gemv.cache_clear()
    bs_tc.compile_mxfp8_tc_gemv.cache_clear()

    torch.manual_seed(9500)
    groups, rank, width, hidden, m = 2, 1024, 4096, 5120, 4
    w_a = (torch.randn((groups, rank, width), device=device) * 0.03).bfloat16()
    w_b = (torch.randn((hidden, groups * rank), device=device) * 0.03).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    sr_a = materialize_mxfp8_scale_rows(weights.wo_a)
    w_a_deq = weights.wo_a.values.permute(2, 0, 1).float() * torch.exp2(
        sr_a.view(torch.uint8).float() - 127.0
    ).repeat_interleave(32, dim=-1)
    sr_b = materialize_mxfp8_scale_rows(weights.wo_b)
    w_b_deq = weights.wo_b.values.float() * torch.exp2(
        sr_b.view(torch.uint8).squeeze(0).float() - 127.0
    ).repeat_interleave(32, dim=-1)

    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    cfg = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
        wo_a_dsmem=False,
        wo_b_dsmem=False,
    )
    plan = wo.plan(caps, override=cfg)
    src = (torch.randn((m, groups, width), device=device) * 0.2).bfloat16()
    out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    with PreparationSession(device=device, autotune=True, compile_workers=1) as sess:
        sess.prepare(
            (
                plan.request(
                    name="wo-sk2-nodsmem",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        assert getattr(st.a16_wo_a, "use_dsmem", True) is False
        assert getattr(st.a16_wo_b, "use_dsmem", True) is False
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        b = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
        assert b.wob_scratch is not None
        assert b.wob_flags is not None
        st.run(b)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        mid = torch.einsum("tgd,grd->tgr", src.float(), w_a_deq).reshape(
            m, groups * rank
        )
        ref = mid.to(torch.bfloat16).float() @ w_b_deq.T
        torch.testing.assert_close(out.float(), ref, rtol=3e-2, atol=3e-2)

        out_b = torch.full(
            (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
        )
        st.run_wo_b(wo_b=weights.wo_b, out=out_b, scratch=sc)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_b.float(), out.float(), rtol=0, atol=0)


def test_sm121_wo_audit_dsmem_sm_count_gating_and_planned_fallback_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    """WO audit DSMEM True candidates respect sm_count >= split_k and materialize guards insufficient scratch."""
    from b12x.gemm import wo_projection as wo
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as bs_tc
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc

    q = _query(
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        max_tokens=8,
        operation="inv_rope",
        autotune_effort="audit",
    )
    sm121_2sm = DeviceIdentity("nvidia", (12, 1), 2, "Synthetic SM121 2SM")
    choices_2sm = {c for _, c in TUNING.choices(q, sm121_2sm)}
    assert any(
        c.backend == "a16_tc_gemv" and c.wo_a_split_k == 2 and c.wo_a_dsmem is True
        for c in choices_2sm
    )
    assert any(
        c.backend == "a16_tc_gemv" and c.wo_b_split_k == 2 and c.wo_b_dsmem is True
        for c in choices_2sm
    )
    assert not any(
        c.backend == "a16_tc_gemv" and c.wo_a_split_k == 4 and c.wo_a_dsmem is True
        for c in choices_2sm
    )
    sm121_1sm = DeviceIdentity("nvidia", (12, 1), 1, "Synthetic SM121 1SM")
    choices_1sm = {c for _, c in TUNING.choices(q, sm121_1sm)}
    assert not any(
        c.backend == "a16_tc_gemv" and (c.wo_a_dsmem is True or c.wo_b_dsmem is True)
        for c in choices_1sm
    )

    # Guard fires when memory() plans DSMEM (no split-K scratch) and live compile falls back to non-DSMEM.
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=8,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    cfg = TUNING.default_config(q, GB10)
    assert cfg.wo_b_split_k == 2
    plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": 8,
            "nope_dim": 448,
            "rope_dim": 64,
            "cos_sin_dtype": "float32",
        },
        override=cfg,
    )
    dev = SimpleNamespace(identity=GB10, ordinal=0)
    monkeypatch.setattr(bs_tc, "_mxfp8_tc_gemv_auto_dsmem", lambda *_a, **_kw: True)
    monkeypatch.setattr(wo_tc, "grouped_woa_auto_dsmem", lambda *_a, **_kw: False)
    plan._memory_requirements(cfg, dev)
    fake_woa = SimpleNamespace(use_dsmem=False)
    fake_wob = SimpleNamespace(use_dsmem=False)
    monkeypatch.setattr(wo_prep, "compile_a16_wo_a", lambda *_a, **_kw: fake_woa)
    monkeypatch.setattr(wo_prep, "compile_a16_wo_b", lambda *_a, **_kw: fake_wob)
    monkeypatch.setattr(wo_prep, "load_programs", lambda *_a, **_kw: None)
    with pytest.raises(RuntimeError, match="B12X_TC_GEMV_DSMEM_SPLIT=0"):
        plan._materialize(SimpleNamespace(config=cfg), dev)


def test_wo_projection_sm121_default_runs_cleanly_under_dsmem_disabled_gpu(
    monkeypatch: pytest.MonkeyPatch,
):
    """SM121 default wo_b_split_k=2 resolves cleanly through aliased non-DSMEM scratch when DSMEM is disabled."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import (
        materialize_mxfp8_scale_rows,
        quantize_wo_projection_weights_mxfp8_torch,
    )
    from b12x.gemm.blockscaled import _mxfp8_tc_gemv as bs_tc
    from b12x.gemm.wo_projection import _preparation as wo_prep
    from b12x.gemm.wo_projection import _tc_gemv as wo_tc
    from b12x.preparation import PreparationSession, PreparedCall
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    wo_prep.compile_a16_wo_a.cache_clear()
    wo_prep.compile_a16_wo_b.cache_clear()
    wo_tc.compile_grouped_woa_tc_gemv.cache_clear()
    bs_tc.compile_mxfp8_tc_gemv.cache_clear()

    torch.manual_seed(9550)
    groups, rank, width, hidden, m = 2, 1024, 4096, 5120, 4
    w_a = (torch.randn((groups, rank, width), device=device) * 0.03).bfloat16()
    w_b = (torch.randn((hidden, groups * rank), device=device) * 0.03).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)

    sr_a = materialize_mxfp8_scale_rows(weights.wo_a)
    w_a_deq = weights.wo_a.values.permute(2, 0, 1).float() * torch.exp2(
        sr_a.view(torch.uint8).float() - 127.0
    ).repeat_interleave(32, dim=-1)
    sr_b = materialize_mxfp8_scale_rows(weights.wo_b)
    w_b_deq = weights.wo_b.values.float() * torch.exp2(
        sr_b.view(torch.uint8).squeeze(0).float() - 127.0
    ).repeat_interleave(32, dim=-1)

    q = _query(
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
        max_tokens=m,
        operation="plain",
    )
    default_cfg = TUNING.default_config(q, GB10)
    assert default_cfg.backend == "a16_tc_gemv"
    assert default_cfg.wo_b_split_k == 2
    assert default_cfg.wo_b_dsmem is None

    caps = wo.Caps(
        device=device,
        max_tokens=m,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    plan = wo.plan(caps, override=default_cfg)
    src = (torch.randn((m, groups, width), device=device) * 0.2).bfloat16()
    out = torch.full((m, hidden), float("nan"), dtype=torch.bfloat16, device=device)
    with PreparationSession(device=device, autotune=False) as sess:
        sess.prepare(
            (
                plan.request(
                    name="wo-sm121-default-nodsmem",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                ),
            )
        )
        st = plan.prepared.state
        assert getattr(st.a16_wo_b, "use_dsmem", True) is False
        sc = tuple(
            torch.empty(sp.shape, dtype=sp.dtype, device=device)
            for sp in st.scratch_specs()
        )
        b = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
        assert b.wob_scratch is not None
        assert b.wob_flags is not None
        st.run(b)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        mid = torch.einsum("tgd,grd->tgr", src.float(), w_a_deq).reshape(
            m, groups * rank
        )
        ref = mid.to(torch.bfloat16).float() @ w_b_deq.T
        torch.testing.assert_close(out.float(), ref, rtol=3e-2, atol=3e-2)

        out_b = torch.full(
            (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
        )
        st.run_wo_b(wo_b=weights.wo_b, out=out_b, scratch=sc)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_b.float(), out.float(), rtol=0, atol=0)


def test_sm121_prefill_128x256_sm_count_variants_and_effort_invariants():
    """SM121 prefill defaults remain valid and reachable across 16..48 SM partitions."""
    for sm_count in (16, 24, 32, 36, 40, 44, 48):
        dev = DeviceIdentity("nvidia", (12, 1), sm_count, f"SM121 {sm_count}-SM")
        for groups in (1, 2, 4, 8):
            for hidden in (3712, 4096, 5120, 7168):
                for max_tokens in (512, 1024, 1536, 2048, 3072, 4096):
                    for dynamic_tokens in (False, True):
                        q = _query(
                            groups=groups,
                            group_width=4096,
                            rank=1024,
                            hidden=hidden,
                            max_tokens=max_tokens,
                            operation="prequantized",
                            dynamic_tokens=dynamic_tokens,
                        )
                        cfg = TUNING.default_config(q, dev)
                        TUNING.validate_config(q, cfg, dev)
                        space = TUNING.parameter_space(q, dev)
                        payload = TUNING.config_payload(cfg)
                        space.validate(payload)
                        assert all(
                            pred(payload) for pred in space.efficiency_predicates
                        )
                        off_set = {
                            c
                            for _, c in TUNING.choices(
                                replace(q, autotune_effort="off"), dev
                            )
                        }
                        assert off_set == {cfg}

    # Enumerate full default-effort choices on representative Spark / Green-Context SM counts.
    for sm_count, groups, hidden, max_tokens in (
        (24, 2, 5120, 1536),
        (32, 4, 5120, 2048),
        (40, 4, 5120, 2048),
        (44, 8, 4096, 2048),
        (48, 2, 5120, 4096),
        (48, 4, 5120, 2048),
    ):
        dev = DeviceIdentity("nvidia", (12, 1), sm_count, f"SM121 {sm_count}-SM")
        q = _query(
            groups=groups,
            group_width=4096,
            rank=1024,
            hidden=hidden,
            max_tokens=max_tokens,
            operation="prequantized",
        )
        cfg = TUNING.default_config(q, dev)
        def_set = {c for _, c in TUNING.choices(q, dev)}
        assert cfg in def_set


def test_sm121_prefill_128x256_default_streamk_gpu_parity_and_cuda_graph():
    """Unmocked SM121 prefill defaults (DP and Stream-K) match FP32 reference and replay in CUDA graphs."""
    import torch

    from b12x.gemm import wo_projection as wo
    from b12x.gemm._shared.wo_mxfp8 import quantize_wo_projection_weights_mxfp8_torch
    from b12x.preparation import PreparationSession, PreparedCall, detect_device
    from tests.experimental.b12x.conftest import require_b12x

    device = require_b12x()
    identity = detect_device(device).identity
    if identity.compute_capability != (12, 1):
        pytest.skip("SM121-specific default prefill parity test")

    cases = [
        # (groups, hidden, max_tokens, operation, expected_a_var, expected_b_var)
        (4, 5120, 1536, "prequantized", "v15_241_dp", "v15_241_dp"),
        (4, 5120, 2048, "plain", "v15_241_sk", "v15_241_dp"),
        (2, 5120, 4096, "prequantized", "v15_241_sk", "v15_241_dp"),
        (8, 4096, 2048, "plain", "v15_241_dp", "v15_241_sk"),
    ]
    for idx, (groups, hidden, m, op, exp_a, exp_b) in enumerate(cases):
        torch.manual_seed(20261227 + idx)
        gw, rank = 4096, 1024
        caps = wo.Caps(
            device=device,
            max_tokens=m,
            groups=groups,
            group_width=gw,
            rank=rank,
            hidden=hidden,
        )
        inv = {"operation": op} if op != "plain" else {}
        plan = wo.plan(caps, invocation=inv)
        cfg = TUNING.default_config(plan.query, identity)
        if identity.sm_count == 48:
            assert cfg.wo_a_mma_tiler_mn == (128, 256)
            assert cfg.wo_b_mma_tiler_mn == (128, 256)
            assert cfg.wo_a_prefill_variant == exp_a
            assert cfg.wo_b_prefill_variant == exp_b

        w_a = (torch.randn((groups, rank, gw), device=device) * 0.02).bfloat16()
        w_b = (torch.randn((hidden, groups * rank), device=device) * 0.02).bfloat16()
        weights = quantize_wo_projection_weights_mxfp8_torch(w_a, w_b)
        src = (torch.randn((m, groups, gw), device=device) * 0.1).bfloat16()

        reqs = [
            plan.request(
                name=f"sm121-pf-{idx}",
                prepare_call=lambda _st: PreparedCall(run=lambda: None),
            )
        ]
        plain_plan = None
        if op == "prequantized":
            plain_plan = wo.plan(caps)
            reqs.append(
                plain_plan.request(
                    name=f"sm121-pf-q-{idx}",
                    prepare_call=lambda _st: PreparedCall(run=lambda: None),
                )
            )

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as sess:
            sess.prepare(tuple(reqs))
            st = plan.prepared.state
            sc = tuple(
                torch.empty(sp.shape, dtype=sp.dtype, device=device)
                for sp in st.scratch_specs()
            )
            out = torch.full(
                (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
            )
            if op == "prequantized":
                x_q = wo.quantize_input(src, plan=plain_plan)
                st.run_prequantized(x_q=x_q, weights=weights, out=out, scratch=sc)
            else:
                binding = st.bind(scratch=sc, source_tgd=src, weights=weights, out=out)
                st.run(binding)
            torch.cuda.synchronize()
            assert torch.isfinite(out).all()

            ref_mid = torch.einsum("tgd,grd->tgr", src.float(), w_a.float()).reshape(
                m, groups * rank
            )
            ref = ref_mid @ w_b.float().T
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.flatten(), dim=0
            ).item()
            assert cos > 0.995, f"case {idx} ({groups},{hidden},{m},{op}) cos={cos}"

            # Verify CUDA-graph capture and replay on a Stream-K shape.
            if idx == 1:
                out_graph = torch.full(
                    (m, hidden), float("nan"), dtype=torch.bfloat16, device=device
                )
                binding_g = st.bind(
                    scratch=sc, source_tgd=src, weights=weights, out=out_graph
                )
                # Warmup launch on side stream before capture
                s = torch.cuda.Stream(device=device)
                s.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(s):
                    st.run(binding_g, stream=s)
                torch.cuda.current_stream(device).wait_stream(s)
                out_graph.fill_(float("nan"))
                g = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(g, stream=s):
                        st.run(binding_g, stream=s)
                    g.replay()
                    torch.cuda.synchronize()
                    assert torch.isfinite(out_graph).all()
                    assert torch.equal(out_graph, out)
                finally:
                    g.reset()
