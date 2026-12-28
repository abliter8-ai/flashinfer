"""Host-only WO projection search policy and lowering contracts."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm import wo_projection as wo
from b12x.gemm.wo_projection._preparation import _compile_query_payload
from b12x.gemm.wo_projection._tuning import (
    TUNING,
    WoProjectionConfig,
    WoProjectionQuery,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


DEVICE = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120")


def query(**changes):
    return replace(
        WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=1,
            groups=2,
            group_width=4096,
            rank=1024,
            hidden=5120,
            autotune_effort="default",
        ),
        **changes,
    )


def choices(q):
    return {config for _, config in TUNING.choices(q, DEVICE)}


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 2, 8, 9])
@pytest.mark.parametrize("dynamic", [False, True])
def test_nested_efforts_and_natural_heuristic_membership(groups, tokens, dynamic):
    q = query(groups=groups, max_tokens=tokens, dynamic_tokens=dynamic)
    default = TUNING.default_config(q, DEVICE)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, DEVICE)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in tuple(space.configurations())
        selected = choices(active)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        previous = selected


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
@pytest.mark.parametrize("tokens", [1, 8])
def test_default_search_races_tp_decode_tiles_and_lowering(groups, tokens):
    q = query(groups=groups, max_tokens=tokens)
    selected = choices(q)
    assert {c.decode_tile_n for c in selected if c.backend == "mxfp8"} == {0, 64, 128}
    assert any(c.backend == "a16_tc_gemv" for c in selected)
    assert selected == choices(replace(q, autotune_effort="audit"))
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=tokens,
        groups=groups,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    declaration = wo.plan(caps)
    device = SimpleNamespace(identity=DEVICE, ordinal=0)
    for tile in (64, 128):
        config = WoProjectionConfig(decode_tile_n=tile)
        TUNING.validate_config(q, config, DEVICE)
        pinned = TUNING.configure(
            replace(q, autotune_effort="off"), device=DEVICE, override=config
        )
        assert pinned.pinned == pinned.default == config
        jobs = declaration._compile_jobs(config, device)
        fused = next(
            job.args[0]
            for job in jobs
            if job.factory.endswith(":_compile_dense_fused_quant_lowering")
        )
        assert fused["mma_tiler_mn"] == (16, tile)
        assert (fused["m"], fused["n"], fused["k"]) == (tokens, 5120, groups * 1024)


@pytest.mark.parametrize("tile", [64, 128])
def test_packed_weights_preserve_layout_and_selected_tile(tile):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=1,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "sfb_k_replicated": True,
            "wo_a_tiled": True,
            "wo_b_tiled": True,
        },
    )
    config = WoProjectionConfig(decode_tile_n=tile)
    TUNING.validate_config(declaration.query, config, DEVICE)
    jobs = declaration._compile_jobs(
        config, SimpleNamespace(identity=DEVICE, ordinal=0)
    )
    fused = next(
        job.args[0]
        for job in jobs
        if job.factory.endswith(":_compile_dense_fused_quant_lowering")
    )
    assert fused["b_tile_major"] and fused["sfb_k_replicated"]
    assert fused["mma_tiler_mn"] == (16, tile)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_tokens": 9},
        {"dynamic_tokens": True},
        {"dtype": "float16"},
        {"groups": 1, "rank": 96},
        {"groups": 8, "rank": 48},
    ],
)
def test_audit_preserves_fused_quantization_legality(changes):
    q = query(autotune_effort="audit", **changes)
    assert {c for c in choices(q) if c.backend == "mxfp8"} == {WoProjectionConfig()}
    with pytest.raises(ValueError, match="static BF16"):
        TUNING.validate_config(q, WoProjectionConfig(decode_tile_n=64), DEVICE)


@pytest.mark.parametrize(
    "changes",
    [
        {"wo_a_tiled": True},
        {"wo_b_tiled": True},
    ],
)
def test_audit_preserves_packed_weight_geometry(changes):
    with pytest.raises(ValueError, match="tiled WO"):
        TUNING.validate_query(query(autotune_effort="audit", **changes), DEVICE)


@pytest.mark.parametrize("tile", [64, 128])
def test_captured_tile_override_preserves_heuristic_and_conflict_checks(tile):
    q = query(codegen=FrozenMapping({"wo_b_fused_tile": f"16x{tile}"}))
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        default = TUNING.default_config(active, DEVICE)
        assert default in choices(active)
        TUNING.parameter_space(active, DEVICE).validate(TUNING.config_payload(default))
    assert {config.decode_tile_n for config in choices(q)} == {0, tile}
    with pytest.raises(ValueError, match="conflicts"):
        TUNING.validate_config(q, WoProjectionConfig(decode_tile_n=192 - tile), DEVICE)


def test_effort_selection_identity_excludes_compilation_payload(monkeypatch):
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=1,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low_plan = wo.plan(caps)
    low = low_plan.query
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    maximum_plan = wo.plan(caps)
    maximum = maximum_plan.query
    assert low.autotune_effort == "default"
    assert maximum.autotune_effort == "audit"
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    assert _compile_query_payload(low) == _compile_query_payload(maximum)
    assert "autotune_effort" not in _compile_query_payload(low)
    device = SimpleNamespace(identity=DEVICE, ordinal=0)
    config = WoProjectionConfig(decode_tile_n=64)
    assert low_plan._compile_jobs(config, device) == maximum_plan._compile_jobs(
        config, device
    )


def test_unset_effort_defaults_and_invalid_effort_is_rejected(monkeypatch):
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)
    q = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=1,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=5120,
    )
    assert q.autotune_effort == "default"
    assert {
        config.decode_tile_n for config in choices(q) if config.backend == "mxfp8"
    } == {0, 64, 128}
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError, match="B12X_AUTOTUNE_EFFORT"):
        wo.plan(
            wo.Caps(
                device="cpu",
                max_tokens=1,
                groups=4,
                group_width=4096,
                rank=1024,
                hidden=5120,
            )
        )


@pytest.mark.parametrize("method", ["run", "run_inv_rope"])
def test_a16_split_k_flags_zeroed_on_current_stream_when_stream_none(
    monkeypatch, method
):
    import torch

    from b12x.gemm.wo_projection._preparation import _PreparedWO

    def fail_external_stream(*_args, **_kwargs):
        raise AssertionError("ExternalStream must not be constructed when stream=None")

    monkeypatch.setattr(torch.cuda, "ExternalStream", fail_external_stream)

    zero_calls = []

    def fake_zero_u32_async(tensor, stream=None):
        zero_calls.append((tensor, stream))
        tensor.zero_()

    monkeypatch.setattr("b12x._lib.utils.device.zero_u32_async", fake_zero_u32_async)

    calls = []
    flags = torch.full((4,), 0xFFFFFFFF, dtype=torch.uint32)
    binding = SimpleNamespace(
        source_tgd=torch.empty((2, 1, 16), dtype=torch.bfloat16),
        o=torch.empty((2, 1, 16), dtype=torch.bfloat16),
        positions=torch.zeros((2,), dtype=torch.int64),
        cos_sin_cache=torch.zeros((4, 16), dtype=torch.float32),
        weights=SimpleNamespace(
            wo_a=SimpleNamespace(values=object(), scale_mma=object()),
            wo_b=SimpleNamespace(values=object(), scale_mma=object()),
        ),
        tmp=torch.empty((2, 16), dtype=torch.bfloat16),
        x_q=object(),
        tmp_q=flags,
        output=torch.empty((2, 16, 1), dtype=torch.bfloat16),
        return_3d=False,
    )
    state = _PreparedWO(
        None,
        None,
        None,
        None,
        None,
        None,
        a16_wo_a=lambda *args: calls.append(("a", flags.clone(), args[-1])),
        a16_wo_b=lambda *args: calls.append(("b", args[-1])),
        a16_split_k=2,
    )
    getattr(state, method)(binding)
    assert zero_calls == [(flags, None)]
    assert calls[0][0] == "a" and calls[0][2] is None
    assert torch.equal(calls[0][1], torch.zeros_like(flags))
    assert calls[1] == ("b", None)


def test_sm121_a16_tc_gemv_defaults_and_sm120_preservation():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    sm120_128 = DeviceIdentity("nvidia", (12, 0), 128, "SM120 128-SM Boundary")
    sm120_127 = DeviceIdentity("nvidia", (12, 0), 127, "SM120 127-SM Boundary")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
    sm120_low_sm = DeviceIdentity("nvidia", (12, 0), 48, "SM120 48-SM Green Context")

    def inv_q(groups, rank, hidden, max_tokens, group_width=4096):
        return WoProjectionQuery(
            dtype="bfloat16",
            max_tokens=max_tokens,
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            operation="inv_rope",
            heads_per_group=group_width // 512,
            nope_dim=448,
            rope_dim=64,
            cos_sin_dtype="float32",
            autotune_effort="default",
        )

    # M <= 8 uses wo_a_split_k=2 (auto-DSMEM for group_width>=4096, <=192 CTAs)
    # and wo_b_split_k=2 (K_b >= 2048) on SM121; SM120 stays (16, 1, 8, 8).
    q8 = inv_q(2, 1024, 5120, 8)
    assert TUNING.default_config(q8, gb10) == WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=8,
        wo_b_warps=8,
    )

    # M = 9..24 keeps wo_a_warps=8, wo_b_warps=4, and wo_b_split_k=2 (K_b >= 2048) on SM121;
    # high-SM SM120 (sm_count >= 128) uses decode_tile_n=16, wo_a_split_k=1, wo_a_warps=8,
    # wo_b_warps=4 across M = 9..24.
    for tokens in (9, 12, 16, 20, 24):
        q_mid = inv_q(2, 1024, 5120, tokens)
        assert TUNING.default_config(q_mid, gb10) == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_b_split_k=2,
            wo_a_warps=8,
            wo_b_warps=4,
        )
        for sm120 in (DEVICE, rtx_5090, sm120_128):
            expected_high = WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=16,
                wo_a_split_k=1,
                wo_a_warps=8,
                wo_b_warps=4,
            )
            got_high = TUNING.default_config(q_mid, sm120)
            assert got_high == expected_high
            TUNING.validate_config(q_mid, got_high, sm120)
            assert got_high in {c for _, c in TUNING.choices(q_mid, sm120)}

    # M = 25..32 keeps decode_tile_n=16 on SM121 (high-SM SM120 switches to 32 with
    # wo_a_split_k=2, wo_a_warps=8, wo_b_warps=8 when single-wave DSMEM split-K fits).
    # Low-CTA WO-A (groups * (rank // 16) <= 64) retains wo_a_warps=8; larger grids use 4.
    for tokens in (25, 28, 32):
        q_g1 = inv_q(1, 1024, 5120, tokens)
        assert TUNING.default_config(q_g1, gb10) == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_a_warps=8,
            wo_b_warps=4,
        )
        q_g2 = inv_q(2, 1024, 5120, tokens)
        assert TUNING.default_config(q_g2, gb10) == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=16,
            wo_a_split_k=1,
            wo_b_split_k=2,
            wo_a_warps=4,
            wo_b_warps=4,
        )
        for sm120 in (DEVICE, rtx_5090, sm120_128):
            expected_high = WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=32,
                wo_a_split_k=2,
                wo_a_warps=8,
                wo_b_warps=8,
            )
            got_high = TUNING.default_config(q_g2, sm120)
            assert got_high == expected_high
            TUNING.validate_config(q_g2, got_high, sm120)
            assert got_high in {c for _, c in TUNING.choices(q_g2, sm120)}

        # Shapes exceeding single-wave DSMEM cluster capacity on high-SM SM120 keep
        # wo_a_split_k=1 so default dispatch does not fall back to non-DSMEM split-K.
        q_g3 = inv_q(3, 1024, 5120, tokens)  # n_blocks=192 > 188
        got_g3 = TUNING.default_config(q_g3, DEVICE)
        assert got_g3 == WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=32,
            wo_a_split_k=1,
            wo_a_warps=8,
            wo_b_warps=8,
        )
        TUNING.validate_config(q_g3, got_g3, DEVICE)
        assert got_g3 in {c for _, c in TUNING.choices(q_g3, DEVICE)}

        q_r1280 = inv_q(
            2, 1280, 5120, tokens
        )  # n_blocks=160: <=170 on 5090, >128 on 128-SM
        assert TUNING.default_config(q_r1280, rtx_5090).wo_a_split_k == 2
        assert TUNING.default_config(q_r1280, sm120_128).wo_a_split_k == 1

    # Full boundary sweep: SM121 default is valid and nested in off/default/audit choices.
    for groups, rank, hidden, width in (
        (1, 512, 2560, 2048),
        (1, 1024, 5120, 4096),
        (2, 1024, 5120, 4096),
        (4, 1024, 4096, 4096),
    ):
        for tokens in (1, 8, 9, 16, 24, 25, 32):
            q_b = inv_q(groups, rank, hidden, tokens, group_width=width)
            default = TUNING.default_config(q_b, gb10)
            TUNING.validate_config(q_b, default, gb10)
            off_set = {
                c for _, c in TUNING.choices(replace(q_b, autotune_effort="off"), gb10)
            }
            def_set = {c for _, c in TUNING.choices(q_b, gb10)}
            audit_set = {
                c
                for _, c in TUNING.choices(replace(q_b, autotune_effort="audit"), gb10)
            }
            assert off_set == {default}
            assert default in def_set
            assert def_set <= audit_set

    # Non-high-SM SM120 profiles (48-SM green context, 84-SM RTX 5080, 127-SM boundary)
    # retain conservative inv_rope decode defaults so unmeasured mid-SM parts do not
    # fall off single-wave DSMEM split-K onto global-memory reduction.
    for sm120_non_high in (sm120_low_sm, rtx_5080, sm120_127):
        for tokens in (1, 8, 9, 16, 24, 25, 32):
            q_low = inv_q(2, 1024, 5120, tokens)
            warps = 8 if tokens <= 8 else 4
            expected_low = WoProjectionConfig(
                backend="a16_tc_gemv",
                decode_tile_n=32 if tokens >= 25 else 16,
                wo_a_split_k=1,
                wo_a_warps=warps,
                wo_b_warps=warps,
            )
            got_low = TUNING.default_config(q_low, sm120_non_high)
            assert got_low == expected_low
            TUNING.validate_config(q_low, got_low, sm120_non_high)
            assert got_low in {c for _, c in TUNING.choices(q_low, sm120_non_high)}


def test_sm121_dense_prefill_tuning_defaults_reachability_and_non_sm121_invariance():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "NVIDIA GeForce RTX 5080")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")

    def prefill_q(
        *,
        groups: int,
        rank: int,
        hidden: int,
        max_tokens: int,
        group_width: int = 4096,
        operation: str = "prequantized",
        dynamic_tokens: bool = False,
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
            dtype="bfloat16",
            max_tokens=max_tokens,
            dynamic_tokens=dynamic_tokens,
            groups=groups,
            group_width=group_width,
            rank=rank,
            hidden=hidden,
            operation=operation,
            autotune_effort="default",
            **inv_kw,
        )

    # Streaming regime (64 <= M < 1024): SM121 enables evict_first + PDL on
    # default tile_k=128 plans across plain, inv_rope, and prequantized ops,
    # while keeping the non-evict/non-PDL baseline reachable in default search.
    for operation in ("plain", "inv_rope", "prequantized"):
        for tokens in (64, 128, 256, 512):
            q = prefill_q(
                groups=2,
                rank=1024,
                hidden=5120,
                max_tokens=tokens,
                operation=operation,
            )
            cfg = TUNING.default_config(q, gb10)
            assert cfg.backend == "mxfp8"
            assert cfg.wo_a_mma_tiler_mn is not None
            assert cfg.wo_b_mma_tiler_mn is not None
            assert cfg.wo_a_tile_k == 128
            assert cfg.wo_b_tile_k == 128
            assert cfg.wo_a_evict_first is True
            assert cfg.wo_b_evict_first is True
            assert cfg.programmatic_serialization is True
            TUNING.validate_config(q, cfg, gb10)

            off_set = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="off"), gb10)
            }
            def_set = {c for _, c in TUNING.choices(q, gb10)}
            audit_set = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), gb10)
            }
            assert off_set == {cfg}
            assert len(def_set) > 1
            assert cfg in def_set
            assert def_set <= audit_set
            baseline = replace(
                cfg,
                wo_a_evict_first=False,
                wo_b_evict_first=False,
                programmatic_serialization=False,
            )
            assert baseline in def_set

    # Low-CTA M=1024 (groups=1, rank=1024 -> 64 < 96 CTAs) and M=2048
    # (groups=1, rank=512 -> 64 < 96 CTAs) stay off (128, 128)/k64, while
    # keeping (128, 128)/k64 reachable for autotuning.
    q_tp4_1024 = prefill_q(groups=1, rank=1024, hidden=5120, max_tokens=1024)
    cfg_tp4_1024 = TUNING.default_config(q_tp4_1024, gb10)
    assert cfg_tp4_1024.wo_a_mma_tiler_mn == (64, 128)
    assert cfg_tp4_1024.wo_a_evict_first is True
    assert cfg_tp4_1024.wo_b_evict_first is True
    assert cfg_tp4_1024.programmatic_serialization is True
    def_tp4_1024 = {c for _, c in TUNING.choices(q_tp4_1024, gb10)}
    assert cfg_tp4_1024 in def_tp4_1024
    assert any(
        c.wo_a_mma_tiler_mn == (128, 128)
        and c.wo_b_mma_tiler_mn == (128, 128)
        and c.wo_a_tile_k == 64
        and c.wo_b_tile_k == 64
        for c in def_tp4_1024
    )

    q_small_2048 = prefill_q(
        groups=1,
        rank=512,
        hidden=2560,
        group_width=2048,
        max_tokens=2048,
        operation="plain",
    )
    cfg_small_2048 = TUNING.default_config(q_small_2048, gb10)
    assert cfg_small_2048.wo_a_mma_tiler_mn != (128, 128)
    assert cfg_small_2048.wo_a_evict_first is False
    assert cfg_small_2048.wo_b_evict_first is False
    assert cfg_small_2048.programmatic_serialization is True

    # Compute-bound regime (M >= 1024 with >= 2 waves of 128x128 CTAs on both
    # WO-A and WO-B, outside the 128x256 regime): SM121 selects (128, 128)/k64.
    for groups, rank, hidden, width, tokens in (
        (2, 1024, 5120, 4096, 1024),
        (2, 1024, 5120, 4096, 2048),
        (1, 1024, 5120, 4096, 2048),
        (1, 512, 2560, 2048, 4096),
    ):
        q_big = prefill_q(
            groups=groups,
            rank=rank,
            hidden=hidden,
            group_width=width,
            max_tokens=tokens,
        )
        cfg_big = TUNING.default_config(q_big, gb10)
        assert cfg_big.wo_a_mma_tiler_mn == (128, 128)
        assert cfg_big.wo_b_mma_tiler_mn == (128, 128)
        assert cfg_big.wo_a_tile_k == 64
        assert cfg_big.wo_b_tile_k == 64
        assert cfg_big.wo_a_evict_first is False
        assert cfg_big.wo_b_evict_first is False
        assert cfg_big.wo_a_large_m_unroll is True
        assert cfg_big.wo_b_large_m_unroll is True
        assert cfg_big.wo_a_preserve_raster is True
        assert cfg_big.wo_b_preserve_raster is True
        assert cfg_big.programmatic_serialization is False
        TUNING.validate_config(q_big, cfg_big, gb10)
        def_big = {c for _, c in TUNING.choices(q_big, gb10)}
        assert cfg_big in def_big
        assert any(c.wo_a_mma_tiler_mn == (64, 128) for c in def_big)

    # TP4 M=4096 (groups=2, rank=1024 -> K_b=2048, >= 4 waves on WO-A and WO-B)
    # promotes to (128, 256)/k64 with Stream-K on WO-A (K_a=4096, rem=16) and
    # DP on WO-B (K_b=2048 < 3072).
    q_tp4_4096 = prefill_q(groups=2, rank=1024, hidden=5120, max_tokens=4096)
    cfg_tp4_4096 = TUNING.default_config(q_tp4_4096, gb10)
    assert cfg_tp4_4096.wo_a_mma_tiler_mn == (128, 256)
    assert cfg_tp4_4096.wo_b_mma_tiler_mn == (128, 256)
    assert cfg_tp4_4096.wo_a_prefill_variant == "v15_241_sk"
    assert cfg_tp4_4096.wo_b_prefill_variant == "v15_241_dp"
    TUNING.validate_config(q_tp4_4096, cfg_tp4_4096, gb10)
    assert cfg_tp4_4096 in {c for _, c in TUNING.choices(q_tp4_4096, gb10)}

    # Non-SM121 invariance: SM120 keeps evict_first=False, PDL=False defaults;
    # SM103 and device=None stay on the unmodified singleton default.
    for tokens in (64, 256, 1024, 2048):
        q_inv = prefill_q(groups=2, rank=1024, hidden=5120, max_tokens=tokens)
        for sm120 in (DEVICE, rtx_5080):
            cfg_120 = TUNING.default_config(q_inv, sm120)
            assert cfg_120.wo_a_evict_first is False
            assert cfg_120.wo_b_evict_first is False
            assert cfg_120.programmatic_serialization is False
        for non_sm12x in (sm103, None):
            assert TUNING.default_config(q_inv, non_sm12x) == WoProjectionConfig()
            assert {c for _, c in TUNING.choices(q_inv, non_sm12x)} == {
                WoProjectionConfig()
            }


def test_small_m_split_k_graph_capture_scoring_guard(monkeypatch):
    """Small-M (M <= 8) split_k > 1 noise ties must not beat split_k = 1 in WO or blockscaled."""
    from pathlib import Path

    from b12x._lib.source_dependencies import source_dependencies
    from b12x._lib.utils.split_k_scoring import split_k_needs_memset
    from b12x.gemm._tuning import TUNING as DENSE_TUNING
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        BlockscaledQuery,
        TUNING as BS_TUNING,
        quantized_expected_m,
        quantized_query,
    )
    from b12x.preparation import DetectedDevice

    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    # Verify wo_projection._tuning uses the leaf split_k_scoring module without
    # pulling blockscaled/_tuning into its source_fingerprint closure.
    b12x_root = (
        Path(TUNING.candidate_score_us.__code__.co_filename).resolve().parents[2]
    )
    deps = source_dependencies(b12x_root)
    wo_tuning_path = b12x_root / "gemm" / "wo_projection" / "_tuning.py"
    wo_closure_mods = {
        mod
        for mod, _ in deps.closure("b12x.gemm.wo_projection._tuning", wo_tuning_path)
    }
    assert "b12x._lib.utils.split_k_scoring" in wo_closure_mods
    assert not any(mod.startswith("b12x.gemm.blockscaled") for mod in wo_closure_mods)

    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    rtx5090 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm121_full = DetectedDevice(ordinal=0, identity=sm121, physical_sm_count=48)
    sm121_part46 = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 46, "NVIDIA GB10"),
        physical_sm_count=48,
    )
    sm121_part24 = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10"),
        physical_sm_count=48,
    )
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
    wo_score = TUNING.candidate_score_us
    bs_score = BS_TUNING.candidate_score_us
    assert wo_score is not None
    assert bs_score is not None

    # Exact M=6 TP4 WO shape (groups=2, rank=1024 -> 128 WO-A blocks; sk=4 -> 128 > (188//4)*2=94,
    # non-DSMEM cuMemsetD8Async path; sk=2 -> 128 <= (188//2)*2=188, DSMEM path).
    q_wo_m6 = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=6,
        groups=2,
        group_width=4096,
        rank=1024,
        hidden=5120,
        operation="inv_rope",
        heads_per_group=8,
        nope_dim=448,
        rope_dim=64,
        positions_dtype="int64",
        cos_sin_dtype="float32",
    )
    cfg_sk1 = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=1,
        wo_a_warps=8,
        wo_b_warps=4,
    )
    cfg_sk2 = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_a_warps=8,
        wo_b_warps=4,
    )
    cfg_sk4 = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=4,
        wo_a_warps=8,
        wo_b_warps=8,
    )

    # A 0.01 us (or 0.32 us) noise win for non-DSMEM sk=4 loses to sk=1.
    assert wo_score(q_wo_m6, sm120, cfg_sk1, 20.864) == pytest.approx(20.864)
    assert wo_score(q_wo_m6, sm120, cfg_sk4, 20.846) > wo_score(
        q_wo_m6, sm120, cfg_sk1, 21.163
    )
    # A 0.01 us noise win for DSMEM sk=2 loses to sk=1.
    assert wo_score(q_wo_m6, sm120, cfg_sk2, 20.854) > wo_score(
        q_wo_m6, sm120, cfg_sk1, 20.864
    )
    # Genuine >5% DSMEM sk=2 win (19.5 us vs 20.86 us) and >10% non-DSMEM sk=4 win
    # (17.0 us vs 20.86 us) remain winners.
    assert wo_score(q_wo_m6, sm120, cfg_sk2, 19.50) < wo_score(
        q_wo_m6, sm120, cfg_sk1, 20.864
    )
    assert wo_score(q_wo_m6, sm120, cfg_sk4, 17.00) < wo_score(
        q_wo_m6, sm120, cfg_sk1, 20.864
    )
    # M > 8 incurs zero penalty.
    q_wo_m24 = replace(q_wo_m6, max_tokens=24)
    assert wo_score(q_wo_m24, sm120, cfg_sk4, 20.846) == pytest.approx(20.846)
    assert wo_score(q_wo_m24, sm120, cfg_sk2, 20.854) == pytest.approx(20.854)

    # Dual split-K on WO (both wo_a_split_k > 1 and wo_b_split_k > 1) sums per-launch
    # absolute floors while applying a single relative noise margin on combined latency.
    cfg_dual_dsmem = WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=16,
        wo_a_split_k=2,
        wo_b_split_k=2,
        wo_a_warps=4,
        wo_b_warps=4,
    )
    assert wo_score(q_wo_m6, sm121_full, cfg_dual_dsmem, 20.0) == pytest.approx(21.0)
    assert wo_score(q_wo_m6, sm121_full, cfg_dual_dsmem, 60.0) == pytest.approx(61.5)
    cfg_dual_memset = replace(cfg_dual_dsmem, wo_a_dsmem=False, wo_b_dsmem=False)
    assert wo_score(q_wo_m6, sm121_full, cfg_dual_memset, 40.0) == pytest.approx(44.0)
    assert wo_score(q_wo_m6, sm121_full, cfg_dual_memset, 100.0) == pytest.approx(105.0)
    cfg_dual_mixed = replace(cfg_dual_dsmem, wo_a_dsmem=False, wo_b_dsmem=True)
    assert wo_score(q_wo_m6, sm121_full, cfg_dual_mixed, 20.0) == pytest.approx(22.5)
    assert wo_score(q_wo_m6, sm121_full, cfg_dual_mixed, 60.0) == pytest.approx(63.0)

    # Blockscaled MXFP8 TC-GEMV small-M (M <= 8) scoring:
    q_bs_wide = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=6,
        in_features=5120,
        padded_in_features=5120,
        out_features=4096,
    )
    bs_sk1 = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=1,
        mma_warps=8,
        a16_backend="tc_gemv",
    )
    bs_sk4 = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=4,
        mma_warps=4,
        a16_backend="tc_gemv",
    )
    # Wide N=4096 (256 blocks > (188//4)*2=94 -> non-DSMEM): 0.01 us noise tie loses to sk=1.
    assert bs_score(q_bs_wide, sm120, bs_sk4, 19.99) > bs_score(
        q_bs_wide, sm120, bs_sk1, 20.00
    )
    # Large-K / tiny-N (N=512, 32 blocks <= 94 -> DSMEM): genuine win (12 us vs 28 us) wins.
    q_bs_narrow = replace(q_bs_wide, out_features=512)
    assert bs_score(q_bs_narrow, sm120, bs_sk4, 12.0) < bs_score(
        q_bs_narrow, sm120, bs_sk1, 28.0
    )
    # Even on narrow N=512, a 0.01 us DSMEM noise tie loses to sk=1.
    assert bs_score(q_bs_narrow, sm120, bs_sk4, 19.99) > bs_score(
        q_bs_narrow, sm120, bs_sk1, 20.00
    )
    # M > 8 incurs zero penalty.
    q_bs_m16 = replace(q_bs_wide, num_tokens=16)
    assert bs_score(q_bs_m16, sm120, bs_sk4, 19.99) == pytest.approx(19.99)

    # Non-DSMEM TC-GEMV recipes (q8_0, nrv2, nrv3) always get the memset penalty
    # regardless of single-wave SM120/SM121 geometry or DSMEM env toggles.
    for recipe, tile_k in (
        ("q8_0", 32),
        ("nrv2", 256),
        ("nrv2_g64", 256),
        ("nrv3_g128", 256),
        ("nrv3_g64", 256),
    ):
        q_non_dsmem = BlockscaledQuery(
            recipe=recipe,
            num_tokens=4,
            in_features=4096,
            padded_in_features=4096,
            out_features=1024,
        )
        cfg_non_dsmem = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=tile_k,
            split_k=2,
            mma_warps=8,
            a16_backend="tc_gemv",
        )
        for env_pair in (
            (None, None),
            ("1", "1"),
            ("0", "0"),
            ("1", "0"),
            ("0", "1"),
        ):
            for key, val in zip(
                ("B12X_TC_GEMV_DSMEM_SPLIT", "B12X_SM120_DSMEM_SPLIT"),
                env_pair,
                strict=True,
            ):
                if val is None:
                    monkeypatch.delenv(key, raising=False)
                else:
                    monkeypatch.setenv(key, val)
            for dev in (sm120, sm121_full):
                assert bs_score(q_non_dsmem, dev, cfg_non_dsmem, 20.0) == pytest.approx(
                    22.0
                )
                assert bs_score(q_non_dsmem, dev, cfg_non_dsmem, 60.0) == pytest.approx(
                    63.0
                )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    # DSMEM-capable NVFP4/MXFP4 TC-GEMV recipes still use DSMEM tier when eligible.
    for recipe in ("nvfp4", "mxfp4"):
        q_fp4 = BlockscaledQuery(
            recipe=recipe,
            num_tokens=4,
            in_features=4096,
            padded_in_features=4096,
            out_features=1024,
        )
        cfg_fp4_sk2 = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=2,
            mma_warps=4,
            a16_backend="tc_gemv",
        )
        assert bs_score(q_fp4, sm120, cfg_fp4_sk2, 20.0) == pytest.approx(20.5)
        monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
        assert bs_score(q_fp4, sm120, cfg_fp4_sk2, 20.0) == pytest.approx(22.0)
        monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)

    # Mode="quantized" with dense_config=None must match the explicit default dense config
    # score (equivalence-invariant scoring across dense_config=None and default payload).
    for dev in (sm120, sm121):
        inner = quantized_query(q_bs_wide, expected_m=quantized_expected_m(q_bs_wide))
        default_dense = DENSE_TUNING.default_config(inner, dev)
        assert (default_dense.split_k_slices or 1) > 1
        cfg_q_default = BlockscaledConfig(mode="quantized", dense_config=None)
        cfg_q_explicit = BlockscaledConfig(
            mode="quantized",
            dense_config=DENSE_TUNING.config_payload(default_dense),
        )
        cfg_q_sk1 = BlockscaledConfig(
            mode="quantized",
            dense_config=FrozenMapping(
                {**DENSE_TUNING.config_payload(default_dense), "split_k_slices": 1}
            ),
        )
        assert bs_score(q_bs_wide, dev, cfg_q_default, 20.0) == pytest.approx(22.0)
        assert bs_score(q_bs_wide, dev, cfg_q_default, 20.0) == pytest.approx(
            bs_score(q_bs_wide, dev, cfg_q_explicit, 20.0)
        )
        assert bs_score(q_bs_wide, dev, cfg_q_sk1, 20.0) == pytest.approx(20.0)
    # Deviceless mode="quantized" with dense_config=None stays safe without raising.
    assert bs_score(
        q_bs_wide, None, BlockscaledConfig(mode="quantized", dense_config=None), 20.0
    ) == pytest.approx(20.0)

    # Non-tc_gemv mode="a16" honors effective_a16_config split-K clipping when K <= tile_k.
    q_short_k = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=64,
        padded_in_features=64,
        out_features=512,
    )
    cfg_a16_clipped = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=64,
        tile_k=64,
        split_k=2,
        a16_backend="auto",
    )
    assert bs_score(q_short_k, sm120, cfg_a16_clipped, 20.0) == pytest.approx(20.0)
    q_long_k = replace(q_short_k, in_features=512, padded_in_features=512)
    assert bs_score(q_long_k, sm120, cfg_a16_clipped, 20.0) == pytest.approx(22.0)

    # Exact integer wave boundary parity with sm120_dsmem_auto_enabled across SKUs:
    # RTX 5090 (170 SMs): (170 // 4) * 2 == 84 clusters per wave.
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=84,
            n_tiles=1,
            device=rtx5090,
        )
        is False
    )
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=85,
            n_tiles=1,
            device=rtx5090,
        )
        is True
    )
    # SM121 (GB10, full 48 SMs): multi-wave auto-DSMEM stays active.
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=128,
            n_tiles=1,
            device=sm121,
        )
        is False
    )
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=128,
            n_tiles=1,
            device=sm121_full,
        )
        is False
    )
    # Partitioned SM121 green context re-enables the single-wave cap (active_sms // sk) * 2:
    # 46/48 SMs at sk=4 -> (46 // 4) * 2 == 22; 24/48 SMs at sk=2 -> (24 // 2) * 2 == 24.
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=22,
            n_tiles=1,
            device=sm121_part46,
        )
        is False
    )
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=23,
            n_tiles=1,
            device=sm121_part46,
        )
        is True
    )
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=24,
            n_tiles=1,
            device=sm121_part24,
        )
        is False
    )
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=25,
            n_tiles=1,
            device=sm121_part24,
        )
        is True
    )
    # End-to-end WO/blockscaled scoring on partitioned SM121 classifies multi-wave as memset.
    assert wo_score(q_wo_m6, sm121_full, cfg_sk2, 20.0) == pytest.approx(20.5)
    assert wo_score(q_wo_m6, sm121_part24, cfg_sk2, 20.0) == pytest.approx(22.0)
    assert bs_score(q_bs_narrow, sm121_full, bs_sk4, 20.0) == pytest.approx(20.5)
    assert bs_score(q_bs_narrow, sm121_part46, bs_sk4, 20.0) == pytest.approx(22.0)

    # Non-SM12x (SM103) and deviceless fall back to non-DSMEM memset path.
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=32,
            n_tiles=1,
            device=sm103,
        )
        is True
    )
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=32,
            n_tiles=1,
            device=None,
        )
        is True
    )

    # Environment overrides disable auto-DSMEM and restore the memset penalty.
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "0")
    assert (
        split_k_needs_memset(
            split_k=4, explicit_dsmem=None, n_blocks=32, n_tiles=1, device=sm120
        )
        is True
    )
    assert (
        split_k_needs_memset(
            split_k=2, explicit_dsmem=None, n_blocks=64, n_tiles=1, device=sm120
        )
        is True
    )
    assert bs_score(q_bs_narrow, sm120, bs_sk4, 20.0) == pytest.approx(22.0)

    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.setenv("B12X_SM120_DSMEM_SPLIT", "0")
    assert (
        split_k_needs_memset(
            split_k=4, explicit_dsmem=None, n_blocks=32, n_tiles=1, device=sm121
        )
        is True
    )
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")
    assert (
        split_k_needs_memset(
            split_k=4, explicit_dsmem=None, n_blocks=32, n_tiles=1, device=sm121
        )
        is False
    )
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    # Occupancy-aware single-wave cap on partitioned SM121 (46/48 SMs) for
    # reachable DEFAULT-effort MXFP8 mma_warps=24 configs (est_regs=62 ->
    # 2048 regs/warp -> 49152 regs/CTA -> 1 CTA/SM, not 2 CTAs/SM):
    # Counterexample 1: K=3072, N=512 (32 blocks), split_k=2 -> cap (46//2)*1 = 23 < 32.
    q_sm121_w24_sk2 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=3072,
        padded_in_features=3072,
        out_features=512,
    )
    cfg_w24_sk2 = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=2,
        mma_warps=24,
        a16_backend="tc_gemv",
        tc_gemv_dsmem=None,
    )
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=32,
            n_tiles=1,
            device=sm121_part46,
            warps=24,
            max_rows=4,
            estimated_regs_per_thread=62,
        )
        is True
    )
    assert bs_score(q_sm121_w24_sk2, sm121_part46, cfg_w24_sk2, 20.0) == pytest.approx(
        22.0
    )
    assert bs_score(q_sm121_w24_sk2, sm121_part46, cfg_w24_sk2, 60.0) == pytest.approx(
        63.0
    )
    # Within the 1-CTA/SM single-wave cap (23 blocks <= 23), auto-DSMEM stays enabled.
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=23,
            n_tiles=1,
            device=sm121_part46,
            warps=24,
            max_rows=4,
            estimated_regs_per_thread=62,
        )
        is False
    )
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=24,
            n_tiles=1,
            device=sm121_part46,
            warps=24,
            max_rows=4,
            estimated_regs_per_thread=62,
        )
        is True
    )

    # Counterexample 2: K=6144, N=256 (16 blocks), split_k=4 -> cap (46//4)*1 = 11 < 16.
    q_sm121_w24_sk4 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=6144,
        padded_in_features=6144,
        out_features=256,
    )
    cfg_w24_sk4 = replace(cfg_w24_sk2, split_k=4)
    assert (
        split_k_needs_memset(
            split_k=4,
            explicit_dsmem=None,
            n_blocks=16,
            n_tiles=1,
            device=sm121_part46,
            warps=24,
            max_rows=4,
            estimated_regs_per_thread=62,
        )
        is True
    )
    assert bs_score(q_sm121_w24_sk4, sm121_part46, cfg_w24_sk4, 20.0) == pytest.approx(
        22.0
    )
    assert bs_score(q_sm121_w24_sk4, sm121_part46, cfg_w24_sk4, 60.0) == pytest.approx(
        63.0
    )

    # Full-device 48-SM SM121 relaxes the single-wave cap when ctas_per_sm >= 1.
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=32,
            n_tiles=1,
            device=sm121_full,
            warps=24,
            max_rows=4,
            estimated_regs_per_thread=62,
        )
        is False
    )
    assert bs_score(q_sm121_w24_sk2, sm121_full, cfg_w24_sk2, 20.0) == pytest.approx(
        20.5
    )
    assert bs_score(q_sm121_w24_sk4, sm121_full, cfg_w24_sk4, 20.0) == pytest.approx(
        20.5
    )

    # Zero-residency CTA (ctas_per_sm < 1: 32 warps * 2304 regs/warp = 73728 > 65536)
    # disables auto-DSMEM and falls back to memset even on full-device 48-SM SM121.
    assert (
        split_k_needs_memset(
            split_k=2,
            explicit_dsmem=None,
            n_blocks=4,
            n_tiles=1,
            device=sm121_full,
            warps=32,
            max_rows=4,
            estimated_regs_per_thread=72,
        )
        is True
    )

    # Direct parity with _mxfp8_tc_gemv_auto_dsmem / sm120_dsmem_auto_enabled
    # under mocked partitioned SM121 (46/48 SMs) vs full 48-SM SM121.
    from types import SimpleNamespace
    from b12x._lib.utils import dsmem
    from b12x.gemm.blockscaled._mxfp8_tc_gemv import _mxfp8_tc_gemv_auto_dsmem

    with monkeypatch.context() as patch:
        patch.setattr(dsmem, "device_cluster_launch_supported", lambda _ord=None: True)
        patch.setattr(dsmem, "get_sm_version", lambda _dev=None: 121)
        patch.setattr(
            dsmem.torch.cuda,
            "get_device_properties",
            lambda _ord=None: SimpleNamespace(
                multi_processor_count=48,
                shared_memory_per_multiprocessor=102400,
                regs_per_multiprocessor=65536,
            ),
        )
        patch.setattr(dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: 46)
        assert (
            _mxfp8_tc_gemv_auto_dsmem(
                0, 512, 2, 16, max_rows=4, warps=24, in_features=3072, padded_k=3072
            )
            is False
        )
        assert (
            _mxfp8_tc_gemv_auto_dsmem(
                0, 256, 4, 16, max_rows=4, warps=24, in_features=6144, padded_k=6144
            )
            is False
        )
        patch.setattr(
            dsmem, "_stream_green_ctx_sm_count", lambda _ord, stream=None: None
        )
        assert (
            _mxfp8_tc_gemv_auto_dsmem(
                0, 512, 2, 16, max_rows=4, warps=24, in_features=3072, padded_k=3072
            )
            is True
        )
        assert (
            _mxfp8_tc_gemv_auto_dsmem(
                0, 256, 4, 16, max_rows=4, warps=24, in_features=6144, padded_k=6144
            )
            is True
        )
