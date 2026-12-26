"""Scale reconstruction is a prepared choice without changing expert precision."""

from dataclasses import replace

import pytest

from b12x.moe.fused_moe._tuning import TUNING, MoeDecodeConfig
from b12x.preparation import FrozenMapping
from tests.experimental.b12x.preparation.test_precision_choices import (
    DEVICE,
    _nvfp4_query,
)


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("tokens", [1, 16, 128])
def test_tensor_planner_forwards_compressed_scales(compressed, tokens, monkeypatch):
    """``Caps`` forwards compressed-scale availability to the decode heuristic."""
    import torch

    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe import _compat

    from ..conftest import require_b12x

    device = require_b12x()
    weights = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=512, hidden_size=2560, intermediate_size=640
        ),
    )._impl
    queries = []
    tuning = _compat.TUNING

    class _Capture:
        def configure(self, query, **kwargs):
            queries.append(query)
            return tuning.configure(query, **kwargs)

    monkeypatch.setattr(_compat, "TUNING", _Capture())
    caps = moe.Caps(
        max_tokens=tokens,
        num_topk=10,
        device=device,
        quant_mode="nvfp4",
        weight_plan=replace(weights, csf_inline_scales=compressed),
    )
    assert [q.csf_inline_scales for q in queries] == [compressed]
    if not compressed:
        assert not caps.decode_config.csf_inline_scales


@pytest.mark.parametrize("capacity", [4, 32, 128])
def test_prepared_compressed_planes_race_both_scale_decoders(capacity):
    native = replace(_nvfp4_query(), num_tokens=capacity, routed_rows=capacity * 4)
    compressed = replace(native, csf_inline_scales=True)
    native_configs = [c for _, c in TUNING.eligible_plan(native, DEVICE).candidates]
    csf_configs = [c for _, c in TUNING.eligible_plan(compressed, DEVICE).candidates]
    assert all(not c.csf_inline_scales for c in native_configs)
    assert {c.csf_inline_scales for c in csf_configs} == {False, True}
    assert set(native_configs) <= set(csf_configs)
    assert TUNING.encode_query(native) != TUNING.encode_query(compressed)
    for config in csf_configs:
        assert MoeDecodeConfig.from_config(FrozenMapping(config.to_dict())) == config
        if config.csf_inline_scales:
            assert config.backend == "dynamic" or (
                config.backend == "micro" and config.nvfp4_decode_tc
            )
            assert not config.nvfp4_materialize_intermediate
            if config.backend == "dynamic":
                assert config.dynamic_tile_m in {16, 32}
            else:
                assert config.dynamic_tile_m is None


@pytest.mark.parametrize("mode", ["nvfp4", "w4a8_mx"])
@pytest.mark.parametrize("tile_m", [64, 128])
def test_wide_dynamic_tiles_reject_inline_override(mode, tile_m):
    query = replace(
        _nvfp4_query(),
        quant_mode=mode,
        quant_modes=(mode,),
        source_format="modelopt_nvfp4" if mode == "nvfp4" else "fp4_e8m0_k32",
        num_tokens=512,
        routed_rows=512 * _nvfp4_query().top_k,
        csf_inline_scales=True,
    )
    config = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped",
        csf_inline_scales=True,
    )
    with pytest.raises(ValueError, match="prepared compressed planes"):
        TUNING.configure(query, device=DEVICE, override=config)


@pytest.mark.parametrize(
    "changes",
    [
        {"csf_inline_scales": False},
        {"hidden_size": 192},
        {"intermediate_size": 96},
        {"activation": "relu2"},
        {"controls": FrozenMapping({"dynamic_tile_mn": (16, 64)})},
    ],
)
def test_inline_scale_override_rejects_incompatible_storage_or_geometry(changes):
    query = replace(
        _nvfp4_query(), num_tokens=4, routed_rows=16, csf_inline_scales=True
    )
    config = next(
        c
        for _, c in TUNING.eligible_plan(query, DEVICE).candidates
        if c.csf_inline_scales
        and c.backend == "dynamic"
        and c.dynamic_route_mode == "grouped"
    )
    with pytest.raises(ValueError, match="prepared compressed planes"):
        TUNING.configure(replace(query, **changes), device=DEVICE, override=config)


@pytest.mark.parametrize("mode", ["nvfp4", "w4a8_mx"])
@pytest.mark.parametrize("tokens", [128, 129, 256, 257])
def test_inline_tuning_races_repeated_expert_tiles(tokens, mode):
    # Inline scales are a raced choice. The old density predicate pruned them
    # above 16 rows/expert, which hid a measured GB10 win at 24-32 rows/expert.
    query = replace(
        _nvfp4_query(),
        quant_mode=mode,
        quant_modes=(mode,),
        source_format="modelopt_nvfp4" if mode == "nvfp4" else "fp4_e8m0_k32",
        num_tokens=tokens,
        routed_rows=tokens * 4,
        csf_inline_scales=True,
    )
    configs = [c for _, c in TUNING.eligible_plan(query, DEVICE).candidates]
    assert {
        c.dynamic_tile_m
        for c in configs
        if c.backend == "dynamic" and c.csf_inline_scales
    } == {16, 32}
    assert any(not c.csf_inline_scales for c in configs)
    override = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=16,
        dynamic_route_mode="grouped",
        csf_inline_scales=True,
    )
    assert TUNING.configure(query, device=DEVICE, override=override).pinned == override


@pytest.mark.parametrize(
    "mode,n,backend,materialized",
    [
        ("nvfp4", 512, "micro", False),
        ("w4a8_mx", 512, "micro", False),
        ("nvfp4", 512, "dynamic", True),
        ("w4a16", 512, "w4a16", False),
    ],
)
def test_expansion_only_families_reject_inline_override(mode, n, backend, materialized):
    query = replace(
        _nvfp4_query(),
        quant_mode=mode,
        quant_modes=(mode,),
        source_format="modelopt_nvfp4" if mode == "nvfp4" else "fp4_e8m0_k32",
        intermediate_size=n,
        num_tokens=4,
        routed_rows=16,
        csf_inline_scales=True,
        w4a16_weight_layout="modelopt" if mode == "w4a16" else None,
        w4a16_scale_format="e8m0_k32" if mode == "w4a16" else None,
    )
    configs = [c for _, c in TUNING.eligible_plan(query, DEVICE).candidates]
    expanded = next(
        c
        for c in configs
        if c.backend == backend
        and c.nvfp4_materialize_intermediate == materialized
        and not c.nvfp4_decode_tc
    )
    assert not expanded.csf_inline_scales
    with pytest.raises(ValueError, match="prepared compressed planes"):
        TUNING.configure(
            query, device=DEVICE, override=replace(expanded, csf_inline_scales=True)
        )


@pytest.mark.parametrize("tile_n", (64, 128))
def test_compact_n64_accepts_inline_override(tile_n):
    query = replace(
        _nvfp4_query(),
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        intermediate_size=576,
        num_tokens=4,
        routed_rows=16,
        csf_inline_scales=True,
    )
    config = MoeDecodeConfig(
        backend="micro",
        route_planner="internal",
        max_active_clusters=None,
        micro_fc1_tile_n=tile_n,
        csf_inline_scales=True,
    )
    assert TUNING.configure(query, device=DEVICE, override=config).pinned == config


@pytest.mark.parametrize("clusters", [-1, 0, 188])
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("clamp", [False, True])
def test_inline_launch_flag_preserves_warps_clamping_and_cluster_count(
    clusters, inline, clamp
):
    from b12x.moe.fused_moe._impl import (
        _decode_dynamic_launch_policy,
        _encode_dynamic_launch_policy,
    )

    policy = _encode_dynamic_launch_policy(
        volatile_launch_state=True,
        external_route_plan_requested=True,
        planned_tile_m=16,
        planned_direct_routing=False,
        w4a8_n64_repacked=False,
        mma_warps=4,
        swiglu_clamp_after_silu=clamp,
        csf_inline_scales=inline,
        policy_max_active_clusters=clusters,
    )
    assert bool(policy & 256) == clamp
    assert bool(policy & 512) == inline
    assert _decode_dynamic_launch_policy(policy) == (
        True,
        True,
        16,
        False,
        False,
        False,
        4,
        clusters,
    )


@pytest.mark.parametrize(
    "source,mode,n",
    [
        ("modelopt_nvfp4", "w4a16", 512),
        ("fp4_e8m0_k32", "w4a16", 512),
        ("fp4_e8m0_k32", "w4a8_mx", 512),
        ("fp4_e8m0_k32", "w4a8_mx", 576),
    ],
)
@pytest.mark.parametrize("capacity", [1, 8, 32])
def test_fp4_families_expose_inline_and_expansion_choices(source, mode, n, capacity):
    query = replace(
        _nvfp4_query(),
        source_format=source,
        quant_mode=mode,
        quant_modes=(mode,),
        num_tokens=capacity,
        routed_rows=capacity * 4,
        intermediate_size=n,
        csf_inline_scales=True,
        weight_layouts=("mma_packed",) if mode == "w4a16" else ("qmma_repacked",),
        w4a16_weight_layout="packed" if mode == "w4a16" else None,
        w4a16_scale_format=("e4m3_k16" if source == "modelopt_nvfp4" else "e8m0_k32")
        if mode == "w4a16"
        else None,
    )
    configs = [c for _, c in TUNING.eligible_plan(query, DEVICE).candidates]
    assert {c.csf_inline_scales for c in configs} == {False, True}
    assert TUNING.configure(query, device=DEVICE, search=False).default in configs
    for c in configs:
        if c.csf_inline_scales:
            assert (
                replace(c, csf_inline_scales=False, materialized_fc1_cta_budget=2)
                in configs
            )
            if c.materialized_fc1_cta_budget == 3:
                with pytest.raises(ValueError, match="materialized_fc1_cta_budget"):
                    TUNING.lower(
                        query,
                        DEVICE,
                        TUNING.config_payload(replace(c, csf_inline_scales=False)),
                    )


@pytest.mark.parametrize(
    "mode,n,tokens,backend,tile,inline,materialized",
    [
        ("nvfp4", 1024, 4, "dynamic", 16, False, False),
        ("nvfp4", 1024, 8, "dynamic", 16, False, False),
        ("nvfp4", 1024, 16, "dynamic", 16, True, False),
        ("nvfp4", 1024, 512, "dynamic", 32, True, False),
        ("nvfp4", 1024, 1024, "dynamic", 32, False, False),
        ("nvfp4", 1024, 2048, "dynamic", 128, False, True),
        ("w4a8_mx", 1152, 4, "micro", None, False, False),
        ("w4a8_mx", 1152, 8, "dynamic", 16, True, False),
        ("w4a8_mx", 1152, 512, "dynamic", 16, True, False),
        ("w4a8_mx", 1152, 1024, "dynamic", 32, True, False),
        ("w4a8_mx", 1152, 2048, "dynamic", 32, True, False),
        ("w4a8_mx", 1152, 4096, "dynamic", 64, False, False),
        ("w4a8_mx", 576, 8, "micro", None, True, False),
        ("w4a8_mx", 576, 128, "dynamic", 16, True, False),
        ("w4a8_mx", 576, 512, "dynamic", 16, True, False),
        ("w4a16", 1024, 4, "w4a16", None, False, False),
        ("w4a16", 1024, 8, "w4a16", None, False, False),
        ("w4a16", 1024, 16, "w4a16", None, True, False),
        ("w4a16", 1024, 64, "w4a16", None, True, False),
    ],
)
def test_csf_defaults_follow_measured_routing_bands(
    mode, n, tokens, backend, tile, inline, materialized
):
    mx = mode == "w4a8_mx"
    experts, top_k = (384, 6) if mx else (288, 8)
    query = replace(
        _nvfp4_query(),
        quant_mode=mode,
        quant_modes=(mode,),
        source_format="fp4_e8m0_k32" if mx else "modelopt_nvfp4",
        num_experts=experts,
        route_num_experts=experts,
        hidden_size=5120 if mx else 4096,
        intermediate_size=n,
        top_k=top_k,
        num_tokens=tokens,
        routed_rows=tokens * top_k,
        csf_inline_scales=True,
        weight_layouts=("mma_packed",) if mode == "w4a16" else ("qmma_repacked",),
        w4a16_weight_layout="packed" if mode == "w4a16" else None,
        w4a16_scale_format="e4m3_k16" if mode == "w4a16" else None,
    )
    config = TUNING.configure(query, device=DEVICE, search=False).default
    assert (
        config.backend,
        config.dynamic_tile_m,
        config.csf_inline_scales,
        config.nvfp4_materialize_intermediate,
    ) == (backend, tile, inline, materialized)


@pytest.mark.parametrize("capacity", [1, 2, 3, 4, 5, 7, 8, 9, 16, 24])
@pytest.mark.parametrize("compressed", [False, True])
def test_paired_projection_input_quantization_is_a_prepared_choice(
    capacity, compressed
):
    query = replace(
        _nvfp4_query(),
        source_format="fp4_e8m0_k32",
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        num_tokens=capacity,
        routed_rows=capacity * 4,
        hidden_size=5120,
        intermediate_size=576,
        csf_inline_scales=compressed,
        weight_layouts=("qmma_repacked",),
    )
    configs = [c for _, c in TUNING.eligible_plan(query, DEVICE).candidates]
    fused = [c for c in configs if c.compact_fuse_input_quantization]
    assert bool(fused) == (2 <= capacity <= 16)
    for config in configs:
        assert MoeDecodeConfig.from_config(FrozenMapping(config.to_dict())) == config
        if config.compact_fuse_input_quantization:
            assert config.backend == "micro"
            assert replace(config, compact_fuse_input_quantization=False) in configs
    if compressed and fused:
        assert {c.csf_inline_scales for c in fused} == {False, True}
    standalone = MoeDecodeConfig("micro", "internal", None)
    if capacity <= 16:
        fused_override = replace(standalone, compact_fuse_input_quantization=True)
        if 2 <= capacity <= 16:
            assert (
                TUNING.configure(query, device=DEVICE, override=fused_override).default
                == fused_override
            )
        else:
            with pytest.raises(ValueError, match="fused compact input"):
                TUNING.configure(query, device=DEVICE, override=fused_override)


def test_w4a16_a4_prefill_csf_and_block_m():
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import a4_prefill_block_m

    # Qwen3.8 TP2 prefill: E=512, topk=10 -> M<=3276 uses block_m=64, M>=3277 uses 128.
    assert a4_prefill_block_m(512, 10, 512) == 64
    assert a4_prefill_block_m(2048, 10, 512) == 64
    assert a4_prefill_block_m(3276, 10, 512) == 64
    assert a4_prefill_block_m(3277, 10, 512) == 128
    assert a4_prefill_block_m(4096, 10, 512) == 128

    for tokens in (512, 2048, 4096):
        q = replace(
            _nvfp4_query(),
            quant_mode="w4a16",
            quant_modes=("w4a16",),
            source_format="modelopt_nvfp4",
            num_experts=512,
            route_num_experts=512,
            hidden_size=2560,
            intermediate_size=320,
            top_k=10,
            num_tokens=tokens,
            routed_rows=tokens * 10,
            csf_inline_scales=True,
            a4_prefill=True,
            weight_layouts=("mma_packed",),
            w4a16_weight_layout="packed",
            w4a16_scale_format="e4m3_k16",
        )
        cfg = TUNING.configure(q, device=DEVICE, search=False).default
        assert cfg.backend == "w4a16"
        assert cfg.csf_inline_scales is True

    # Non-256-aligned hidden_size, non-e4m3_k16, or >128 routed rows/expert disables
    # a4_prefill inline CSF.
    q_bad_k = replace(q, hidden_size=2432)
    assert (
        TUNING.configure(q_bad_k, device=DEVICE, search=False).default.csf_inline_scales
        is False
    )
    q_bad_sf = replace(q, w4a16_scale_format="e8m0_k32", source_format="fp4_e8m0_k32")
    assert (
        TUNING.configure(
            q_bad_sf, device=DEVICE, search=False
        ).default.csf_inline_scales
        is False
    )
    q_over_cap = replace(q, num_tokens=6554, routed_rows=65540)
    assert (
        TUNING.configure(
            q_over_cap, device=DEVICE, search=False
        ).default.csf_inline_scales
        is False
    )
    # Optional A4 prefill (a4_prefill=None with w4a16_a4_prefill_enabled=True)
    # must not disable standard W4A16 inline CSF on non-A4 shapes.
    opt_controls = FrozenMapping({"w4a16_a4_prefill_enabled": True})
    q_opt_bad_k = replace(
        q,
        num_tokens=64,
        routed_rows=640,
        a4_prefill=None,
        hidden_size=2432,
        controls=opt_controls,
    )
    assert (
        TUNING.configure(
            q_opt_bad_k, device=DEVICE, search=False
        ).default.csf_inline_scales
        is True
    )
    q_opt_bad_sf = replace(
        q,
        num_tokens=64,
        routed_rows=640,
        a4_prefill=None,
        w4a16_scale_format="e8m0_k32",
        source_format="fp4_e8m0_k32",
        controls=opt_controls,
    )
    assert (
        TUNING.configure(
            q_opt_bad_sf, device=DEVICE, search=False
        ).default.csf_inline_scales
        is True
    )
    # Hybrid/env-enabled SiTU A4 prefill (a4_prefill=None, w4a16_a4_prefill_enabled=True)
    # must retain inline CSF above 16 routed rows/expert (up to 128) on SM120, while
    # SiTU with swiglu_limit falls back to standard W4A16 limits.
    q_opt_situ = replace(
        q,
        num_tokens=2048,
        routed_rows=2048 * 10,
        activation="situ",
        a4_prefill=None,
        controls=opt_controls,
    )
    assert (
        TUNING.configure(
            q_opt_situ, device=DEVICE, search=False
        ).default.csf_inline_scales
        is True
    )
    q_opt_situ_limited = replace(q_opt_situ, swiglu_limit=7.0)
    assert (
        TUNING.configure(
            q_opt_situ_limited, device=DEVICE, search=False
        ).default.csf_inline_scales
        is False
    )
