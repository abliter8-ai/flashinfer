"""Contract, cache-key, and gated CUDA parity tests for tunable fused_moe L2 strip groups, compact micro coalescing, and NVFP4 decode TC FC1 warps."""

from __future__ import annotations

import pickle
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch

from b12x.moe._shared.kernels.nvfp4_decode_tc import (
    NVFP4_DECODE_TC_FC1_WARPS,
    _Nvfp4DecodeTcBundle,
    _select_fc1_warps,
    _validate_fc1_warps,
    compile_nvfp4_decode_tc,
)
from b12x.moe._shared.kernels.w4a8_compact_micro import (
    _COALESCED_MAX_PAIRS,
    _COALESCED_MAX_TOKENS,
    _coalesced_eligible,
    _compiled_direct_w4a8_compact,
    compact_micro_fc1_min_blocks,
)
from b12x.moe.fused_moe import _impl, _tuning
from b12x.moe.fused_moe._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    TUNING,
    validate_moe_decode_config,
)
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.types import require_prepared
from tests.experimental.b12x.conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
GB10_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44-SM")
GB10_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40-SM")
GB10_32 = DeviceIdentity("nvidia", (12, 1), 32, "NVIDIA GB10 32-SM")
RTX5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
B300 = DeviceIdentity("nvidia", (10, 3), 160, "NVIDIA B300")
A100 = DeviceIdentity("nvidia", (8, 0), 108, "NVIDIA A100")


def _query(
    *,
    quant_mode: str = "w4a8_mx",
    source_format: str = "fp4_e8m0_k32",
    num_experts: int = 128,
    hidden_size: int = 4096,
    intermediate_size: int = 1536,
    top_k: int = 8,
    num_tokens: int = 512,
    activation: str = "silu",
    effort: str = "default",
    prequantized_input: bool = False,
    csf_inline_scales: bool = False,
    weight_layouts: tuple[str, ...] = ("qmma_repacked",),
    output_layout: str = "token",
    split_fc1_scales: bool = False,
    controls: dict[str, object] | None = None,
    relu2_clamp_scale: float | None = None,
) -> MoeDecodeQuery:
    return MoeDecodeQuery(
        quant_mode=quant_mode,
        quant_modes=(quant_mode,),
        source_format=source_format,
        num_experts=num_experts,
        route_num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        top_k=top_k,
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        io_dtype="bfloat16",
        route_logits_dtype=None,
        activation=activation,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        relu2_clamp_scale=relu2_clamp_scale,
        w13_layout="w13",
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=False,
        numerical_recipe="default",
        controls=FrozenMapping(controls or {}),
        weight_layouts=weight_layouts,
        csf_inline_scales=csf_inline_scales,
        output_layout=output_layout,
        split_fc1_scales=split_fc1_scales,
        autotune_effort=effort,
    )


def test_tuning_contract_versions_and_config_roundtrip() -> None:
    assert TUNING.config_schema_version == 40
    assert TUNING.candidate_contract_version == 94

    base = MoeDecodeConfig(
        "dynamic", "triton", None, dynamic_tile_m=128, dynamic_route_mode="grouped"
    )
    assert base.w4a8_p1_group_n == 12
    assert base.w4a8_p2_group_n == 8
    assert base.micro_fc1_coalesced is None
    assert base.nvfp4_decode_tc_fc1_warps is None
    assert MoeDecodeConfig.from_config(FrozenMapping(base.to_dict())) == base

    # Legacy payloads omitting the four optional fields decode to canonical defaults.
    legacy_payload = dict(base.to_dict())
    for key in (
        "w4a8_p1_group_n",
        "w4a8_p2_group_n",
        "micro_fc1_coalesced",
        "nvfp4_decode_tc_fc1_warps",
    ):
        del legacy_payload[key]
    assert MoeDecodeConfig.from_config(FrozenMapping(legacy_payload)) == base

    # Non-default values round-trip cleanly.
    custom = replace(
        base,
        w4a8_p1_group_n=6,
        w4a8_p2_group_n=16,
        micro_fc1_coalesced=True,
        nvfp4_decode_tc_fc1_warps=4,
    )
    assert MoeDecodeConfig.from_config(FrozenMapping(custom.to_dict())) == custom

    # Strict type and domain checks in from_config.
    for field, bad_val, exc in (
        ("w4a8_p1_group_n", True, TypeError),
        ("w4a8_p1_group_n", "6", TypeError),
        ("w4a8_p1_group_n", 8, ValueError),
        ("w4a8_p2_group_n", False, TypeError),
        ("w4a8_p2_group_n", 12, ValueError),
        ("micro_fc1_coalesced", 1, TypeError),
        ("micro_fc1_coalesced", "true", TypeError),
        ("nvfp4_decode_tc_fc1_warps", True, TypeError),
        ("nvfp4_decode_tc_fc1_warps", 3, ValueError),
    ):
        payload = dict(base.to_dict())
        payload[field] = bad_val
        with pytest.raises(exc):
            MoeDecodeConfig.from_config(FrozenMapping(payload))


def test_default_config_invariant_across_architectures_and_deviceless() -> None:
    queries = (
        _query(intermediate_size=192, num_tokens=1, effort="off"),
        _query(intermediate_size=192, num_tokens=4, effort="off"),
        _query(
            intermediate_size=192, num_tokens=512, prequantized_input=True, effort="off"
        ),
        _query(
            intermediate_size=1536,
            num_tokens=128,
            prequantized_input=True,
            effort="off",
        ),
        _query(
            intermediate_size=1536,
            num_tokens=512,
            prequantized_input=True,
            effort="off",
        ),
        _query(
            intermediate_size=1536,
            num_tokens=4096,
            prequantized_input=True,
            effort="off",
        ),
        _query(
            intermediate_size=1536,
            num_tokens=256,
            activation="clamped_relu2",
            relu2_clamp_scale=1.0,
            prequantized_input=True,
            effort="off",
        ),
        _query(
            quant_mode="nvfp4",
            source_format="modelopt_nvfp4",
            hidden_size=4096,
            intermediate_size=1536,
            num_tokens=4,
            weight_layouts=("nvfp4",),
            effort="off",
        ),
        _query(
            quant_mode="nvfp4",
            source_format="modelopt_nvfp4",
            hidden_size=6144,
            intermediate_size=1024,
            num_tokens=1,
            weight_layouts=("nvfp4",),
            effort="off",
        ),
    )

    for q_off in queries:
        for dev in (GB10, GB10_44, GB10_40, GB10_32, RTX5090, B300, A100, None):
            try:
                cfg = TUNING.default_config(q_off, dev)
            except ValueError:
                continue
            assert cfg.w4a8_p1_group_n == 12
            assert cfg.w4a8_p2_group_n == 8
            assert cfg.micro_fc1_coalesced is None
            assert cfg.nvfp4_decode_tc_fc1_warps is None
            validate_moe_decode_config(q_off, cfg, dev)
            if dev is not None:
                c_off = [c for _, c in TUNING.eligible_plan(q_off, dev).candidates]
                assert c_off == [cfg]
                q_def = replace(q_off, autotune_effort="default")
                c_def = [c for _, c in TUNING.eligible_plan(q_def, dev).candidates]
                assert cfg in c_def


def test_w4a8_l2_strip_group_search_space_validation_and_policy_encoding() -> None:
    # Default effort keeps canonical (12, 8); audit reaches all 18 (p1, p2) pairs.
    expected_all = {(p1, p2) for p1 in (4, 6, 12) for p2 in (4, 8, 10, 16, 20, 40)}
    for inter, act, clamp in (
        (1536, "silu", None),
        (1536, "situ", None),
        (1536, "clamped_relu2", 1.0),
        (192, "silu", None),
    ):
        q_def = _query(
            intermediate_size=inter,
            num_tokens=512,
            activation=act,
            relu2_clamp_scale=clamp,
            prequantized_input=True,
            effort="default",
        )
        c_def = [c for _, c in TUNING.eligible_plan(q_def, GB10).candidates]
        assert all((c.w4a8_p1_group_n, c.w4a8_p2_group_n) == (12, 8) for c in c_def)

        q_aud = replace(q_def, autotune_effort="audit")
        c_aud = [c for _, c in TUNING.eligible_plan(q_aud, GB10).candidates]
        m128_pairs_aud = {
            (c.w4a8_p1_group_n, c.w4a8_p2_group_n)
            for c in c_aud
            if c.backend == "dynamic" and c.dynamic_tile_m == 128
        }
        assert m128_pairs_aud == expected_all
        if inter % 128 == 0:
            pm32_pairs_aud = {
                (c.w4a8_p1_group_n, c.w4a8_p2_group_n)
                for c in c_aud
                if c.backend == "dynamic" and c.dynamic_tile_m == 32 and c.packed_m32
            }
            assert pm32_pairs_aud == expected_all

    # Decode M < 64 omits non-default L2 strips at default effort, but audit still reaches all 18.
    q_m4_def = _query(intermediate_size=1536, num_tokens=4, effort="default")
    c_m4_def = [c for _, c in TUNING.eligible_plan(q_m4_def, GB10).candidates]
    assert all((c.w4a8_p1_group_n, c.w4a8_p2_group_n) == (12, 8) for c in c_m4_def)
    q_m4_aud = replace(q_m4_def, autotune_effort="audit")
    c_m4_aud = [c for _, c in TUNING.eligible_plan(q_m4_aud, GB10).candidates]
    assert {
        (c.w4a8_p1_group_n, c.w4a8_p2_group_n)
        for c in c_m4_aud
        if c.backend == "dynamic" and c.dynamic_tile_m == 128
    } == {(p1, p2) for p1 in (4, 6, 12) for p2 in (4, 8, 10, 16, 20, 40)}

    # Ineligible dynamic tiles/modes reject non-default L2 strip overrides.
    q_w4a8 = _query(intermediate_size=1536, num_tokens=512, prequantized_input=True)
    for bad_cfg in (
        MoeDecodeConfig(
            "dynamic",
            "triton",
            None,
            dynamic_tile_m=16,
            dynamic_route_mode="grouped",
            w4a8_p1_group_n=4,
        ),
        MoeDecodeConfig(
            "dynamic",
            "triton",
            None,
            dynamic_tile_m=64,
            dynamic_route_mode="grouped",
            w4a8_p2_group_n=4,
        ),
        MoeDecodeConfig(
            "dynamic",
            "triton",
            None,
            dynamic_tile_m=32,
            dynamic_route_mode="grouped",
            packed_m32=False,
            w4a8_p1_group_n=6,
        ),
    ):
        with pytest.raises(ValueError, match="w4a8_p1_group_n/w4a8_p2_group_n"):
            validate_moe_decode_config(q_w4a8, bad_cfg, GB10)

    for bad_q in (
        _query(intermediate_size=1536, num_tokens=512, output_layout="routes"),
        _query(intermediate_size=1536, num_tokens=512, split_fc1_scales=True),
        _query(
            intermediate_size=1536,
            num_tokens=512,
            controls={"dynamic_work_source": "ready_queue"},
        ),
        _query(
            intermediate_size=1536,
            num_tokens=512,
            controls={"dynamic_tile_mn": (64, 128)},
        ),
        _query(
            quant_mode="nvfp4",
            source_format="modelopt_nvfp4",
            intermediate_size=1536,
            num_tokens=512,
            weight_layouts=("nvfp4",),
        ),
    ):
        cfg = MoeDecodeConfig(
            "dynamic",
            "internal",
            None,
            dynamic_tile_m=128,
            dynamic_route_mode="grouped",
            w4a8_p1_group_n=4,
        )
        with pytest.raises(ValueError):
            validate_moe_decode_config(bad_q, cfg, GB10)

    # Launch-policy bitpacking preserves default encoding and round-trips every (p1, p2) without collision.
    base_kwargs = dict(
        volatile_launch_state=True,
        external_route_plan_requested=True,
        policy_max_active_clusters=16_000_000,
        planned_tile_m=128,
        planned_direct_routing=False,
        w4a8_n64_repacked=True,
        csf_inline_phase2=True,
        prequantized_input=True,
        reserve_sms=12,
        split_phase_launch=2,
        skip_zero_scatter=True,
        precomputed_cta_counts=True,
        split_phase_pdl=True,
        packed_m32=True,
        w4a8_weight_pack="canonical_presplit",
    )
    default_pol = _impl._encode_dynamic_launch_policy(**base_kwargs)
    assert default_pol == _impl._encode_dynamic_launch_policy(
        **base_kwargs, w4a8_p1_group_n=12, w4a8_p2_group_n=8
    )
    seen_policies = set()
    for p1 in (4, 6, 12):
        for p2 in (4, 8, 10, 16, 20, 40):
            pol = _impl._encode_dynamic_launch_policy(
                **base_kwargs, w4a8_p1_group_n=p1, w4a8_p2_group_n=p2
            )
            seen_policies.add(pol)
            assert _impl._decode_dynamic_w4a8_p1_group_n(pol) == p1
            assert _impl._decode_dynamic_w4a8_p2_group_n(pol) == p2
            decoded = _impl._decode_dynamic_launch_policy(pol)
            assert decoded[2] == 128
            assert decoded[7] == 16_000_000
            assert _impl._decode_dynamic_packed_m32(pol) is True
            assert _impl._decode_dynamic_split_phase_pdl(pol) is True
            assert _impl._decode_dynamic_csf_inline_phase2(pol) is True
            assert _impl._decode_dynamic_w4a8_weight_pack(pol) == "canonical_presplit"
    assert len(seen_policies) == 18

    # Reserved launch-policy strip codes raise ValueError instead of IndexError.
    with pytest.raises(
        ValueError, match="reserved dynamic launch_policy w4a8_p1_group_n"
    ):
        _impl._decode_dynamic_w4a8_p1_group_n(3 << _impl._DYNAMIC_W4A8_P1_GROUP_N_SHIFT)
    for bad_p2_code in (6, 7):
        with pytest.raises(
            ValueError, match="reserved dynamic launch_policy w4a8_p2_group_n"
        ):
            _impl._decode_dynamic_w4a8_p2_group_n(
                bad_p2_code << _impl._DYNAMIC_W4A8_P2_GROUP_N_SHIFT
            )


def test_w4a8_l2_strip_group_compile_spec_keys_are_distinct(monkeypatch) -> None:
    captured_specs: list[tuple[int, int, str]] = []

    def fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del args, kwargs
        assert compile_spec is not None
        inner = kernel._kernel
        assert inner.materialized_phase1_kernel.p1_group_n == inner.w4a8_p1_group_n
        assert inner.materialized_phase2_kernel.p2_group_n == inner.w4a8_p2_group_n
        captured_specs.append(
            (inner.w4a8_p1_group_n, inner.w4a8_p2_group_n, compile_spec.hash_key)
        )
        return object()

    monkeypatch.setattr(_impl, "b12x_compile", fake_compile)
    monkeypatch.setattr(_impl, "attach_dynamic_cooperative_meta", lambda *a, **k: None)
    monkeypatch.setattr(_impl, "tag_compiled_w4a8_weight_pack", lambda *a, **k: None)
    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_impl, "_DYNAMIC_KERNEL_CACHE", {})
    monkeypatch.setattr(
        "b12x.moe._shared.kernels.w4a8_phase1.w4a8_pdl_enabled", lambda _d: False
    )

    for p1 in (4, 6, 12):
        for p2 in (4, 8, 10, 16, 20, 40):
            _impl._get_dynamic_kernel(
                E=8,
                m=128,
                k=512,
                n=256,
                num_topk=4,
                max_rows=512,
                topk_ids_dtype=torch.int32,
                fast_math=False,
                mac_override=48,
                activation="silu",
                quant_mode="w4a8_mx",
                w4a8_repacked=True,
                w4a8_n64_repacked=False,
                direct_routing=False,
                external_route_plan=True,
                share_input_across_experts=True,
                prequantized_input=True,
                planned_tile_m=128,
                w4a8_p1_group_n=p1,
                w4a8_p2_group_n=p2,
                device=None,
            )

    assert len(captured_specs) == 18
    assert {(p1, p2) for p1, p2, _ in captured_specs} == {
        (p1, p2) for p1 in (4, 6, 12) for p2 in (4, 8, 10, 16, 20, 40)
    }
    assert len({spec_key for _, _, spec_key in captured_specs}) == 18


def test_micro_fc1_coalesced_search_space_preconditions_and_compile_spec_keys(
    monkeypatch,
) -> None:
    # GB10 M=1: auto is False, default effort races {None, True} (no duplicate False), audit reaches all 3.
    q_m1_def = _query(intermediate_size=192, num_tokens=1, effort="default")
    c_m1_def = [
        c
        for _, c in TUNING.eligible_plan(q_m1_def, GB10).candidates
        if c.backend == "micro"
    ]
    assert {c.micro_fc1_coalesced for c in c_m1_def} == {None, True}
    # Verify exact wave-aligned grid for coalesced=True, tile_n=128, stages=1 (min_blocks=4 -> 12,24,36,48).
    coal_n128_s1_macs = {
        c.max_active_clusters
        for c in c_m1_def
        if c.micro_fc1_coalesced is True
        and c.micro_fc1_tile_n == 128
        and c.micro_fc1_pipeline_stages == 1
    }
    assert coal_n128_s1_macs == {12, 24, 36, 48}
    uncoal_n128_s1_macs = {
        c.max_active_clusters
        for c in c_m1_def
        if c.micro_fc1_coalesced is None
        and c.micro_fc1_tile_n == 128
        and c.micro_fc1_pipeline_stages == 1
    }
    assert uncoal_n128_s1_macs == {24, 48}
    assert (
        compact_micro_fc1_min_blocks(1, 8, 128, 1, k=4096, sm_count=48, coalesced=True)
        == 4
    )
    assert (
        compact_micro_fc1_min_blocks(1, 8, 128, 1, k=4096, sm_count=48, coalesced=False)
        == 2
    )

    q_m1_aud = replace(q_m1_def, autotune_effort="audit")
    c_m1_aud = [
        c
        for _, c in TUNING.eligible_plan(q_m1_aud, GB10).candidates
        if c.backend == "micro"
    ]
    assert {c.micro_fc1_coalesced for c in c_m1_aud} == {None, False, True}

    # GB10 M=4 and SM120 M=1/4: auto is True, default effort keeps {None}, audit reaches all 3.
    for dev, tokens in ((GB10, 4), (RTX5090, 1), (RTX5090, 4)):
        q_d = _query(intermediate_size=192, num_tokens=tokens, effort="default")
        c_d = [
            c
            for _, c in TUNING.eligible_plan(q_d, dev).candidates
            if c.backend == "micro"
        ]
        assert {c.micro_fc1_coalesced for c in c_d} == {None}
        q_a = replace(q_d, autotune_effort="audit")
        c_a = [
            c
            for _, c in TUNING.eligible_plan(q_a, dev).candidates
            if c.backend == "micro"
        ]
        assert {c.micro_fc1_coalesced for c in c_a} == {None, False, True}

    # Exceeding _COALESCED_MAX_TOKENS (170) or _COALESCED_MAX_PAIRS (1024) forbids coalesced=True.
    for tokens, top_k in ((_COALESCED_MAX_TOKENS + 1, 4), (160, 8)):
        assert tokens > _COALESCED_MAX_TOKENS or tokens * top_k > _COALESCED_MAX_PAIRS
        q_big = _query(
            intermediate_size=192, num_tokens=tokens, top_k=top_k, effort="audit"
        )
        bad_cfg = MoeDecodeConfig("micro", "internal", 48, micro_fc1_coalesced=True)
        with pytest.raises(ValueError, match="coalesced compact W4A8 requires"):
            validate_moe_decode_config(q_big, bad_cfg, GB10)
        c_big = [
            c
            for _, c in TUNING.eligible_plan(q_big, GB10).candidates
            if c.backend == "micro"
        ]
        assert all(c.micro_fc1_coalesced is not True for c in c_big)

    # Fused input quantization + coalesced=False is legal ONLY for M in [4, 8] with tile_n=128.
    for tokens, should_pass in (
        (2, False),
        (3, False),
        (4, True),
        (8, True),
        (16, False),
    ):
        q_fq = _query(intermediate_size=192, num_tokens=tokens, effort="audit")
        cfg_fq = MoeDecodeConfig(
            "micro",
            "internal",
            48,
            micro_fc1_tile_n=128,
            compact_fuse_input_quantization=True,
            micro_fc1_coalesced=False,
        )
        if should_pass:
            validate_moe_decode_config(q_fq, cfg_fq, GB10)
        else:
            with pytest.raises(ValueError, match="fused compact input quantization"):
                validate_moe_decode_config(q_fq, cfg_fq, GB10)
        c_fq = [
            c
            for _, c in TUNING.eligible_plan(q_fq, GB10).candidates
            if c.backend == "micro"
            and c.compact_fuse_input_quantization
            and c.micro_fc1_coalesced is False
        ]
        assert bool(c_fq) is should_pass

    # Non-compact or non-micro configs reject explicit micro_fc1_coalesced.
    q_noncompact = _query(intermediate_size=1536, num_tokens=4)
    with pytest.raises(ValueError, match="micro_fc1_coalesced requires"):
        validate_moe_decode_config(
            q_noncompact,
            MoeDecodeConfig("micro", "internal", None, micro_fc1_coalesced=True),
            GB10,
        )

    # Compile-spec distinctness for coalesced=False vs True, and cache sharing for None vs auto bool.
    import b12x.moe._shared.kernels.w4a8_compact_micro as cm

    captured: list[tuple[bool, str]] = []

    def fake_compile(launch, *args, compile_spec=None, **kwargs):
        del args, kwargs
        assert compile_spec is not None
        captured.append((bool(launch.coalesced), compile_spec.hash_key))
        return object()

    cm._compiled_direct_w4a8_compact.cache_clear()
    monkeypatch.setattr(cm, "b12x_compile", fake_compile)
    monkeypatch.setattr(cm, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(cm, "tag_compiled_w4a8_weight_pack", lambda *a, **k: None)
    monkeypatch.setattr(cm, "sm120_consumer_pdl_enabled", lambda *a, **k: True)

    common = dict(
        device_index=0,
        max_tokens=1,
        num_topk=8,
        k=4096,
        n=192,
        experts=128,
        ids_dtype=torch.int32,
        input_scale_count=128,
        down_scale_count=128,
        swiglu_limit=None,
        fast_math=False,
        fc1_tile_n=64,
        sm_count=48,
        use_pdl=True,
    )
    k_none = _compiled_direct_w4a8_compact(**common, coalesced=None)
    k_false = _compiled_direct_w4a8_compact(**common, coalesced=False)
    k_true = _compiled_direct_w4a8_compact(**common, coalesced=True)
    # On 48-SM M=1, auto is False, so None and False share the exact same cached compile entry!
    assert k_none is k_false
    assert k_true is not k_false
    assert len(captured) == 2
    assert captured[0][0] is False
    assert captured[1][0] is True
    assert captured[0][1] != captured[1][1]
    cm._compiled_direct_w4a8_compact.cache_clear()


def test_nvfp4_decode_tc_fc1_warps_search_space_validation_pickle_and_compile_spec_keys(
    monkeypatch,
) -> None:
    for k in (1024, 1280, 1536, 2048, 3072, 4096, 6144):
        q_def = _query(
            quant_mode="nvfp4",
            source_format="modelopt_nvfp4",
            hidden_size=k,
            intermediate_size=1024,
            num_tokens=4,
            weight_layouts=("nvfp4",),
            effort="default",
        )
        tc_def = [
            c
            for _, c in TUNING.eligible_plan(q_def, GB10).candidates
            if c.backend == "micro" and c.nvfp4_decode_tc
        ]
        assert tc_def
        assert {c.nvfp4_decode_tc_fc1_warps for c in tc_def} == {None}

        q_aud = replace(q_def, autotune_effort="audit")
        tc_aud = [
            c
            for _, c in TUNING.eligible_plan(q_aud, GB10).candidates
            if c.backend == "micro" and c.nvfp4_decode_tc
        ]
        expected_aud = {None} | {
            w for w in NVFP4_DECODE_TC_FC1_WARPS if (k // 256) % w == 0
        }
        assert {c.nvfp4_decode_tc_fc1_warps for c in tc_aud} == expected_aud

    # Validation rejects non-divisors and nvfp4_decode_tc=False.
    q_k4096 = _query(
        quant_mode="nvfp4",
        source_format="modelopt_nvfp4",
        hidden_size=4096,
        intermediate_size=1024,
        num_tokens=4,
        weight_layouts=("nvfp4",),
    )
    for bad_w in (5, 6):
        with pytest.raises(ValueError, match="must divide"):
            validate_moe_decode_config(
                q_k4096,
                MoeDecodeConfig(
                    "micro",
                    "internal",
                    None,
                    nvfp4_decode_tc=True,
                    nvfp4_decode_tc_fc1_warps=bad_w,
                ),
                GB10,
            )
        with pytest.raises(ValueError, match="must divide"):
            _validate_fc1_warps(4096, bad_w)
    with pytest.raises(ValueError, match="requires nvfp4_decode_tc=True"):
        validate_moe_decode_config(
            q_k4096,
            MoeDecodeConfig(
                "micro",
                "internal",
                None,
                nvfp4_decode_tc=False,
                nvfp4_decode_tc_fc1_warps=4,
            ),
            GB10,
        )

    # Pickle round-trip preserves fc1_warps on _Nvfp4DecodeTcBundle.
    bundle = _Nvfp4DecodeTcBundle(
        ("grp", "qa", "fc1", "fc2"),
        max_m=4,
        top_k=8,
        k=4096,
        inter=1024,
        num_experts=16,
        fc1_warps=4,
    )
    restored = pickle.loads(pickle.dumps(bundle))
    assert restored.fc1_warps == 4
    assert _Nvfp4DecodeTcBundle(
        ("grp", "qa", "fc1", "fc2"),
        max_m=4,
        top_k=8,
        k=4096,
        inter=1024,
        num_experts=16,
    ).fc1_warps == _select_fc1_warps(4096)

    # Compile-spec distinctness across fc1_warps=(1, 2, 4, 8) and identity for None vs 8.
    import b12x.moe._shared.kernels.nvfp4_decode_tc as tc_mod

    fc1_specs: dict[int | None, tuple[int, str]] = {}
    grp_specs: dict[int | None, str] = {}
    current_req: list[int | None] = [None]

    def fake_compile(kernel, *args, compile_spec=None, **kwargs):
        del args, kwargs
        assert compile_spec is not None
        if compile_spec.kernel_id == "moe.nvfp4_decode_tc.fc1":
            fc1_specs[current_req[0]] = (kernel.warps, compile_spec.hash_key)
        elif compile_spec.kernel_id == "moe.nvfp4_decode_tc.group":
            grp_specs[current_req[0]] = compile_spec.hash_key
        return object()

    monkeypatch.setattr(tc_mod, "b12x_compile", fake_compile)
    monkeypatch.setattr(tc_mod, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(tc_mod, "sm120_consumer_pdl_enabled", lambda *a, **k: True)
    monkeypatch.setattr(tc_mod, "_COMPILED_CACHE", {})
    monkeypatch.setattr(torch.cuda, "device", lambda _idx: nullcontext())

    for req in (None, 8, 4, 2, 1):
        current_req[0] = req
        tc_mod._COMPILED_CACHE.clear()
        b = compile_nvfp4_decode_tc(
            m=4,
            k=4096,
            inter=1024,
            top_k=8,
            num_experts=16,
            device_ordinal=0,
            fc1_warps=req,
        )
        assert b.fc1_warps == (8 if req is None else req)

    assert fc1_specs[None] == fc1_specs[8]
    assert len({fc1_specs[w][1] for w in (1, 2, 4, 8)}) == 4
    assert [fc1_specs[w][0] for w in (1, 2, 4, 8)] == [1, 2, 4, 8]
    # Group kernel does not depend on fc1_warps and shares one compile key across all warps.
    assert len(set(grp_specs.values())) == 1

    # Mismatch diagnostic identifies fc1_warps=None default resolution cleanly.
    dummy_a = torch.empty((4, 4096), dtype=torch.bfloat16)
    dummy_ids = torch.zeros((4, 8), dtype=torch.int32)
    dummy_wts = torch.zeros((4, 8), dtype=torch.float32)
    dummy_t = torch.empty((16,), dtype=torch.uint8)
    dummy_f32 = torch.empty((16,), dtype=torch.float32)
    dummy_out = torch.empty((4, 4096), dtype=torch.bfloat16)
    with pytest.raises(
        ValueError,
        match=r"compiled bundle fc1_warps=4 does not match invocation fc1_warps=None \(default=8\)",
    ):
        tc_mod.launch_nvfp4_decode_tc(
            a=dummy_a,
            topk_ids=dummy_ids,
            topk_weights=dummy_wts,
            w1_base=dummy_t,
            w1s_base=dummy_t,
            w2_base=dummy_t,
            w2s_base=dummy_t,
            w1_alphas=dummy_f32,
            w2_alphas=dummy_f32,
            a1_gscale=dummy_f32,
            a2_gscale=dummy_f32,
            scratch=dummy_t,
            output=dummy_out,
            num_experts=16,
            inter=1024,
            compiled=bundle,
            fc1_warps=None,
        )


# =========================================================================
# Gated CUDA Parity, CUDAGraph Replay, Distinct program_keys, and Live Autotune
# =========================================================================


def _assert_bf16_parity(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    min_cos: float = 0.9999,
    max_rel_l2: float = 0.01,
) -> None:
    assert torch.isfinite(actual).all()
    assert torch.isfinite(reference).all()
    a_f = actual.float().flatten()
    r_f = reference.float().flatten()
    cos = float(torch.nn.functional.cosine_similarity(a_f, r_f, dim=0).item())
    rel_l2 = float((a_f - r_f).norm().item() / (r_f.norm().item() + 1e-12))
    assert cos >= min_cos, f"cosine similarity {cos:.6f} < {min_cos}"
    assert rel_l2 <= max_rel_l2, f"relative L2 error {rel_l2:.6f} > {max_rel_l2}"


def _make_w4a8_mx_experts(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    activation: str,
    device: torch.device,
    gen: torch.Generator,
):
    from b12x.moe import fused_moe

    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * intermediate_size, hidden_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    s13 = torch.randint(
        124,
        129,
        (num_experts, 2 * intermediate_size, hidden_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden_size, intermediate_size // 2),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    s2 = torch.randint(
        124,
        129,
        (num_experts, hidden_size, intermediate_size // 32),
        generator=gen,
        dtype=torch.uint8,
    ).to(device)
    ones = torch.ones(num_experts, dtype=torch.float32, device=device)
    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity=activation, io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_block_scales=s13.clone(),
            w2_block_scales=s2.clone(),
            w13_global_scales=ones,
            w2_global_scales=ones.clone(),
        ),
    )
    return experts


def _prepare_and_run_fused_moe(
    *,
    experts,
    a: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    activation: str = "silu",
    quant_mode: str = "w4a8_mx",
    prequantized_input: bool = False,
    a_scales: torch.Tensor | None = None,
    decode_config: MoeDecodeConfig | None = None,
    autotune: bool = False,
    capture_graph: bool = False,
) -> tuple[torch.Tensor, tuple[str, ...], MoeDecodeConfig]:
    del activation
    from b12x.moe import fused_moe

    device = a.device
    num_tokens = int(a.shape[0])
    hidden_size = int(a.shape[1])
    top_k = int(topk_ids.shape[1])
    output = torch.full(
        (num_tokens, hidden_size),
        float("nan"),
        dtype=torch.bfloat16,
        device=device,
    )
    declaration = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(
            max_tokens=num_tokens,
            top_k=top_k,
        ),
        routing=fused_moe.RoutingSpec(
            apply_router_weight_on_input=False,
            deterministic_output=False if quant_mode == "w4a8_mx" else None,
        ),
        invocation=FrozenMapping({"fast_math": False}),
    )

    def _make_binding(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )
        bind_kwargs: dict[str, object] = dict(
            scratch=scratch,
            a=a,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
        )
        if quant_mode == "nvfp4":
            bind_kwargs["experts"] = experts
            bind_kwargs["fast_math"] = False
        else:
            bind_kwargs["input_scales_static"] = True
        if prequantized_input and a_scales is not None:
            bind_kwargs["a_scales"] = a_scales
        return state.bind(**bind_kwargs), scratch

    def prepare_call(state):
        binding, scratch = _make_binding(state)
        return PreparedCall(
            run=lambda state=state, binding=binding: state.run(binding),
            produce=lambda: None,
            owners=scratch,
        )

    request = declaration.request(
        name="wave6d-tunable-moe",
        prepare_call=prepare_call,
        benchmark_call=prepare_call if autotune else None,
    )
    selected = None
    if decode_config is not None:
        scalar_plans = getattr(declaration, "children", None) or (declaration,)
        selected = {p: decode_config for p in scalar_plans}
    session = PreparationSession(device=device, autotune=autotune, compile_workers=0)
    result = session.prepare((request,), selected_configs=selected)
    try:
        from b12x._lib import compile_plan

        prepared_state = require_prepared(request.plan, "moe.decode")
        program_keys = tuple(
            sorted(
                str(k)
                for k in compile_plan.program_keys(prepared_state.__b12x_dependencies__)
            )
        )
        assert program_keys, "prepared_state must retain compiled program keys"
        chosen_cfg = prepared_state.config
        binding, _scratch = _make_binding(prepared_state)
        if capture_graph:
            prepared_state.run(binding)
            torch.cuda.synchronize(device)
            output.fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                prepared_state.run(binding)
            output.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
        else:
            prepared_state.run(binding)
            torch.cuda.synchronize(device)
        return output.clone(), program_keys, chosen_cfg
    finally:
        torch.cuda.synchronize(device)
        result.close()
        session.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("tile_m", "packed_m32", "num_tokens"),
    [(128, False, 128), (32, True, 128)],
)
def test_w4a8_l2_strip_group_gpu_parity_cudagraph_and_distinct_program_keys(
    tile_m: int,
    packed_m32: bool,
    num_tokens: int,
) -> None:
    device = require_b12x()
    gen = torch.Generator(device="cpu").manual_seed(77)
    num_experts, hidden_size, intermediate_size, top_k = 8, 512, 256, 4
    experts = _make_w4a8_mx_experts(
        num_experts, hidden_size, intermediate_size, "silu", device, gen
    )
    a = (
        torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16)
        * 0.5
    ).to(device)
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    def _cfg(p1: int, p2: int) -> MoeDecodeConfig:
        return MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=tile_m,
            dynamic_route_mode="grouped",
            packed_m32=packed_m32,
            w4a8_p1_group_n=p1,
            w4a8_p2_group_n=p2,
        )

    ref_out, ref_keys, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        decode_config=_cfg(12, 8),
        capture_graph=True,
    )
    assert torch.isfinite(ref_out).all()
    seen_keys = {ref_keys}

    for p1, p2 in ((4, 8), (6, 8), (12, 4), (12, 16)):
        out, keys, _ = _prepare_and_run_fused_moe(
            experts=experts,
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            decode_config=_cfg(p1, p2),
            capture_graph=True,
        )
        assert torch.isfinite(out).all()
        assert keys not in seen_keys, f"program_keys aliased for ({p1}, {p2})"
        seen_keys.add(keys)
        _assert_bf16_parity(out, ref_out, min_cos=0.9999, max_rel_l2=0.01)

    # Live PreparationSession(autotune=True) completes cleanly without candidate aborts.
    auto_out, _, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        autotune=True,
    )
    assert torch.isfinite(auto_out).all()
    _assert_bf16_parity(auto_out, ref_out, min_cos=0.999, max_rel_l2=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_tokens", [1, 4])
def test_compact_micro_coalesced_gpu_parity_cudagraph_and_distinct_program_keys(
    num_tokens: int,
) -> None:
    device = require_b12x()
    gen = torch.Generator(device="cpu").manual_seed(91 + num_tokens)
    num_experts, hidden_size, intermediate_size, top_k = 8, 512, 192, 4
    experts = _make_w4a8_mx_experts(
        num_experts, hidden_size, intermediate_size, "silu", device, gen
    )
    a = (
        torch.randn((num_tokens, hidden_size), generator=gen, dtype=torch.bfloat16)
        * 0.5
    ).to(device)
    topk_ids = torch.randint(
        0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    out_false, keys_false, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            micro_fc1_tile_n=64,
            micro_fc1_coalesced=False,
        ),
        capture_graph=True,
    )
    out_true, keys_true, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            micro_fc1_tile_n=64,
            micro_fc1_coalesced=True,
        ),
        capture_graph=True,
    )
    assert torch.isfinite(out_false).all()
    assert torch.isfinite(out_true).all()
    assert keys_false != keys_true
    _assert_bf16_parity(out_true, out_false, min_cos=0.9999, max_rel_l2=0.01)

    auto_out, _, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        autotune=True,
    )
    assert torch.isfinite(auto_out).all()
    _assert_bf16_parity(auto_out, out_false, min_cos=0.999, max_rel_l2=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_decode_tc_fc1_warps_gpu_parity_cudagraph_and_distinct_program_keys() -> (
    None
):
    device = require_b12x()
    from b12x.testing.reference.helpers import prepare_tp_moe_fp4_experts
    from tests.experimental.b12x.moe.test_nvfp4_decode_tc import _make_nvfp4_weights

    num_experts, hidden_size, intermediate_size, num_tokens, top_k = 8, 2048, 256, 4, 4
    w1_fp4, w1_s, w1_alpha, a1_gs, w2_fp4, w2_s, w2_alpha, a2_gs = _make_nvfp4_weights(
        num_experts, hidden_size, intermediate_size, device, seed=31
    )
    gen = torch.Generator(device=device).manual_seed(37)
    a = (
        torch.randn(
            (num_tokens, hidden_size),
            device=device,
            dtype=torch.bfloat16,
            generator=gen,
        )
        * 0.5
    )
    experts = prepare_tp_moe_fp4_experts(
        a=a,
        a1_gscale=a1_gs,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_s,
        w1_alphas=w1_alpha,
        a2_gscale=a2_gs,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_s,
        w2_alphas=w2_alpha,
        activation="silu",
        quant_mode="nvfp4",
        w13_layout="w13",
    )
    topk_ids = torch.randint(
        0,
        num_experts,
        (num_tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=gen,
    )
    topk_weights = torch.softmax(
        torch.randn(
            (num_tokens, top_k), device=device, dtype=torch.float32, generator=gen
        ),
        dim=-1,
    )

    ref_out, ref_keys, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        quant_mode="nvfp4",
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=None,
            nvfp4_decode_tc=True,
            nvfp4_decode_tc_chunk_groups=1,
            nvfp4_decode_tc_fc1_warps=None,
        ),
        capture_graph=True,
    )
    assert torch.isfinite(ref_out).all()

    seen_keys = {ref_keys}
    # Test both parallel epilogue (warps=4) and scalar epilogue (warps=2, warps=1).
    for warps in (4, 2, 1):
        out, keys, _ = _prepare_and_run_fused_moe(
            experts=experts,
            a=a,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            quant_mode="nvfp4",
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=None,
                nvfp4_decode_tc=True,
                nvfp4_decode_tc_chunk_groups=1,
                nvfp4_decode_tc_fc1_warps=warps,
            ),
            capture_graph=True,
        )
        assert torch.isfinite(out).all()
        assert keys not in seen_keys, f"program_keys aliased for fc1_warps={warps}"
        seen_keys.add(keys)
        _assert_bf16_parity(out, ref_out, min_cos=0.9999, max_rel_l2=0.01)

    auto_out, _, _ = _prepare_and_run_fused_moe(
        experts=experts,
        a=a,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        quant_mode="nvfp4",
        autotune=True,
    )
    assert torch.isfinite(auto_out).all()
    _assert_bf16_parity(auto_out, ref_out, min_cos=0.999, max_rel_l2=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_compact_micro_coalesced_under_limit_active_sm_count_40() -> None:
    """Verify compact micro coalescing succeeds under a 40-SM budget."""
    device = require_b12x()
    from b12x._lib.utils.device import limit_active_sm_count

    gen = torch.Generator(device="cpu").manual_seed(141)
    compact_experts = _make_w4a8_mx_experts(8, 512, 192, "silu", device, gen)
    a_m1 = (torch.randn((1, 512), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    ids_m1 = torch.randint(0, 8, (1, 4), generator=gen, dtype=torch.int32).to(device)
    wts_m1 = torch.softmax(
        torch.randn((1, 4), generator=gen, dtype=torch.float32), dim=-1
    ).to(device)

    ref_m1, _, _ = _prepare_and_run_fused_moe(
        experts=compact_experts,
        a=a_m1,
        topk_ids=ids_m1,
        topk_weights=wts_m1,
        decode_config=MoeDecodeConfig(
            backend="micro",
            route_planner="internal",
            max_active_clusters=40,
            micro_fc1_tile_n=64,
            micro_fc1_coalesced=False,
        ),
    )

    with limit_active_sm_count(40, device=device):
        out_coal, _, _ = _prepare_and_run_fused_moe(
            experts=compact_experts,
            a=a_m1,
            topk_ids=ids_m1,
            topk_weights=wts_m1,
            decode_config=MoeDecodeConfig(
                backend="micro",
                route_planner="internal",
                max_active_clusters=40,
                micro_fc1_tile_n=64,
                micro_fc1_coalesced=True,
            ),
            capture_graph=True,
        )
        assert torch.isfinite(out_coal).all()
        _assert_bf16_parity(out_coal, ref_m1, min_cos=0.9999, max_rel_l2=0.01)

        auto_m1, _, chosen_m1 = _prepare_and_run_fused_moe(
            experts=compact_experts,
            a=a_m1,
            topk_ids=ids_m1,
            topk_weights=wts_m1,
            autotune=True,
        )
        assert torch.isfinite(auto_m1).all()
        if chosen_m1.max_active_clusters is not None:
            assert chosen_m1.max_active_clusters <= 80
        _assert_bf16_parity(auto_m1, ref_m1, min_cos=0.999, max_rel_l2=0.02)
