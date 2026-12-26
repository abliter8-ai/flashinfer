"""Host-only CPU contract, search-space, and wiring tests for moe.ep_moe tuning."""

from __future__ import annotations

from dataclasses import replace
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x.moe import ep_moe
from b12x.moe.ep_moe import _impl as ep_impl
from b12x.moe.ep_moe import _preparation as ep_prep
from b12x.moe.ep_moe import _tuning as ep_tuning
from b12x.moe.ep_moe._tuning import (
    TUNING,
    EpMoeConfig,
    EpMoeQuery,
    _candidate_tile_fits,
    _resolve_block_size_m,
    _resolve_default_tile_config,
    _resolve_pipeline_stages,
    _select_route_block_size_m,
)
from b12x.moe.fused_moe._impl import plan_b12x_fp4_moe_weights
from b12x.preparation import DeviceIdentity, FrozenMapping, autotune_effort

DEVICES = (
    DeviceIdentity("nvidia", (12, 1), 40, "SM121 40-SM"),
    DeviceIdentity("nvidia", (12, 1), 44, "SM121 44-SM"),
    DeviceIdentity("nvidia", (12, 1), 48, "SM121 48-SM"),
    DeviceIdentity("nvidia", (12, 0), 84, "SM120 84-SM"),
    DeviceIdentity("nvidia", (12, 0), 170, "SM120 170-SM"),
    DeviceIdentity("nvidia", (12, 0), 188, "SM120 188-SM"),
    DeviceIdentity("nvidia", (10, 3), 148, "SM103 148-SM"),
)


def _query(**overrides) -> EpMoeQuery:
    base = dict(
        max_tokens=32,
        num_tokens=16,
        top_k=4,
        num_experts=16,
        local_num_experts=8,
        hidden_size=1024,
        intermediate_size=512,
        activation="silu",
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        route_ids_dtype="int32",
        fast_math=True,
        reserve_sms=0,
        weight_layout="packed",
        scale_format="e4m3_k16",
        w13_layout="w13",
        autotune_effort="default",
    )
    base.update(overrides)
    return EpMoeQuery(**base)


def _assert_contract_invariants(query: EpMoeQuery, device: DeviceIdentity | None):
    TUNING.validate_query(query, device)
    cfg = TUNING.default_config(query, device)
    TUNING.validate_config(query, cfg, device)
    payload = TUNING.config_payload(cfg)
    assert EpMoeConfig.from_config(payload) == cfg
    TUNING.parameter_space(query, device).validate(payload)
    choices = [c for _, c in TUNING.choices(query, device)]
    assert cfg in choices
    off_query = replace(query, autotune_effort="off")
    off_cands = [c for _, c in TUNING.eligible_plan(off_query, device).candidates]
    assert off_cands == [cfg]
    for cand in choices:
        TUNING.validate_config(query, cand, device)
    return cfg, choices


@pytest.mark.parametrize("device", (*DEVICES, None))
@pytest.mark.parametrize(
    ("num_tokens", "weight_layout", "scale_format", "expected_route_mode"),
    [
        (1, "packed", "e4m3_k16", "direct"),
        (4, "packed", "e4m3_k16", "direct"),
        (8, "packed", "e4m3_k16", "direct"),
        (16, "packed", "e4m3_k16", "packed"),
        (64, "packed", "e4m3_k16", "packed"),
        (4, "packed", "e8m0_k32", "direct"),
        (24, "packed", "e8m0_k32", "packed"),
        (4, "modelopt", "e4m3_k16", "packed"),
        (16, "modelopt", "e8m0_k32", "packed"),
        (4, "trellis_t256", "e4m3_k32", "packed"),
        (4, "iq2_xs", "iq2_xs", "direct"),
        (16, "iq2_xs", "iq2_xs", "packed"),
        (4, "nrv2", "nrv2_g128", "packed"),
    ],
)
def test_default_config_unchanged_and_singleton_under_off(
    device: DeviceIdentity | None,
    num_tokens: int,
    weight_layout: str,
    scale_format: str,
    expected_route_mode: str,
) -> None:
    activation = "relu2" if weight_layout == "nrv2" else "silu"
    w13_layout = "packed" if weight_layout == "trellis_t256" else "w13"
    query = _query(
        max_tokens=max(num_tokens, 64),
        num_tokens=num_tokens,
        weight_layout=weight_layout,
        scale_format=scale_format,
        w13_layout=w13_layout,
        activation=activation,
        trellis_bits=3 if weight_layout == "trellis_t256" else None,
    )
    cfg, _ = _assert_contract_invariants(query, device)
    assert cfg == EpMoeConfig(
        backend="w4a16",
        route_mode=expected_route_mode,
        block_size_m=None,
        tile_config=None,
        pipeline_stages=None,
        small_m_occupancy=1,
        packed_schedule="fused",
    )


def test_default_vs_audit_choice_spaces_and_deduplication() -> None:
    dev = DEVICES[2]  # 48-SM SM121
    for num_tokens, weight_layout, scale_format in (
        (4, "packed", "e4m3_k16"),
        (24, "packed", "e4m3_k16"),
        (24, "packed", "e8m0_k32"),
        (16, "modelopt", "e4m3_k16"),
        (16, "trellis_t256", "e4m3_k32"),
    ):
        q_default = _query(
            max_tokens=max(num_tokens, 64),
            num_tokens=num_tokens,
            weight_layout=weight_layout,
            scale_format=scale_format,
            w13_layout="packed" if weight_layout == "trellis_t256" else "w13",
            trellis_bits=3 if weight_layout == "trellis_t256" else None,
            autotune_effort="default",
        )
        q_audit = replace(q_default, autotune_effort="audit")
        cfg_def, cands_def = _assert_contract_invariants(q_default, dev)
        cfg_aud, cands_aud = _assert_contract_invariants(q_audit, dev)
        assert cfg_def == cfg_aud

        keys_def = [TUNING.equivalence_key(q_default, dev, c) for c in cands_def]
        keys_aud = [TUNING.equivalence_key(q_audit, dev, c) for c in cands_aud]
        # Zero duplicate cubins in either effort tier.
        assert len(keys_def) == len(set(keys_def))
        assert len(keys_aud) == len(set(keys_aud))
        # Default is strictly contained in audit and strictly more compact.
        assert set(keys_def).issubset(set(keys_aud))
        assert len(cands_def) < len(cands_aud)
        assert len(cands_def) <= 24

        # Small-M packed NVFP4 races direct vs packed and small_m_occupancy 1 vs 2.
        if num_tokens == 4 and weight_layout == "packed" and scale_format == "e4m3_k16":
            assert {c.route_mode for c in cands_def} == {"direct", "packed"}
            assert {c.small_m_occupancy for c in cands_def} == {1, 2}

        # Packed MXFP4 e8m0_k32 races fused vs split in default effort.
        if (
            num_tokens == 24
            and weight_layout == "packed"
            and scale_format == "e8m0_k32"
        ):
            assert {c.packed_schedule for c in cands_def} == {"fused", "split"}

        # Audit explores full legal block_size_m and asymmetric tile pairs.
        audit_blocks = {
            _resolve_block_size_m(q_audit, c.block_size_m) for c in cands_aud
        }
        assert {8, 16, 32, 48, 64}.issubset(audit_blocks)
        audit_tiles = {c.tile_config for c in cands_aud if c.tile_config is not None}
        assert (64, 128, 128, 64) in audit_tiles
        assert (128, 64, 64, 128) in audit_tiles


def test_equivalence_key_deduplicates_none_and_concrete_default() -> None:
    dev = DEVICES[5]  # 188-SM SM120
    q = _query(num_tokens=24, max_tokens=64, top_k=4, num_experts=16)
    default = TUNING.default_config(q, dev)
    bsm = _select_route_block_size_m(q.num_tokens, q.top_k, q.num_experts)
    tile = _resolve_default_tile_config(q, dev, block_size_m=bsm, small_m_occupancy=1)
    assert tile is not None
    stages = _resolve_pipeline_stages(
        weight_layout=q.weight_layout,
        tile_n=tile[1],
        tile_k=tile[0],
        uses_m_block_8=bsm == 8,
        pipeline_stages=None,
        scale_format=q.scale_format,
        small_m_occupancy=1,
    )
    concrete = EpMoeConfig(
        backend="w4a16",
        route_mode="packed",
        block_size_m=bsm,
        tile_config=tile,
        pipeline_stages=stages,
        small_m_occupancy=1,
        packed_schedule="fused",
    )
    assert TUNING.equivalence_key(q, dev, default) == TUNING.equivalence_key(
        q, dev, concrete
    )
    different_stages = replace(concrete, pipeline_stages=3 if stages != 3 else 4)
    assert TUNING.equivalence_key(q, dev, default) != TUNING.equivalence_key(
        q, dev, different_stages
    )


def test_validate_config_rejects_illegal_configurations() -> None:
    dev = DEVICES[2]
    q_large = _query(num_tokens=24, max_tokens=64)
    q_small = _query(num_tokens=4, max_tokens=16)
    q_modelopt = _query(num_tokens=4, max_tokens=16, weight_layout="modelopt")
    q_trellis_pinned = _query(
        num_tokens=16,
        max_tokens=32,
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=3,
        trellis_tile_config=(128, 128, 128, 128),
        intermediate_hadamard=True,
    )

    with pytest.raises(ValueError, match="backend"):
        TUNING.validate_config(q_large, EpMoeConfig(backend="dynamic"), dev)
    with pytest.raises(ValueError, match="direct route_mode"):
        TUNING.validate_config(q_large, EpMoeConfig(route_mode="direct"), dev)
    with pytest.raises(ValueError, match="direct route_mode"):
        TUNING.validate_config(q_modelopt, EpMoeConfig(route_mode="direct"), dev)
    with pytest.raises(ValueError, match="block_size_m"):
        TUNING.validate_config(
            q_small, EpMoeConfig(route_mode="direct", block_size_m=32), dev
        )
    with pytest.raises(ValueError, match="packed_schedule"):
        TUNING.validate_config(
            q_small, EpMoeConfig(route_mode="direct", packed_schedule="split"), dev
        )
    with pytest.raises(ValueError, match="packed_schedule"):
        TUNING.validate_config(
            q_large, EpMoeConfig(route_mode="packed", packed_schedule="split"), dev
        )
    with pytest.raises(ValueError, match="small_m_occupancy=2"):
        TUNING.validate_config(
            q_large,
            EpMoeConfig(route_mode="packed", block_size_m=16, small_m_occupancy=2),
            dev,
        )
    with pytest.raises(ValueError, match="at most 3 pipeline stages"):
        TUNING.validate_config(
            q_small,
            EpMoeConfig(
                route_mode="packed",
                block_size_m=8,
                pipeline_stages=4,
                small_m_occupancy=2,
            ),
            dev,
        )
    with pytest.raises(ValueError, match="thread counts"):
        TUNING.validate_config(
            q_large,
            EpMoeConfig(route_mode="packed", tile_config=(128, 64, 128, 128)),
            dev,
        )
    with pytest.raises(ValueError, match="SMEM|geometry"):
        TUNING.validate_config(
            q_large,
            EpMoeConfig(
                route_mode="packed",
                block_size_m=64,
                tile_config=(128, 128, 128, 128),
                pipeline_stages=5,
            ),
            dev,
        )
    with pytest.raises(ValueError, match="trellis_tile_config"):
        TUNING.validate_config(
            q_trellis_pinned,
            EpMoeConfig(route_mode="packed", tile_config=(64, 128, 64, 128)),
            dev,
        )


def test_small_m_occupancy_env_pin_not_shadowed() -> None:
    dev = DEVICES[2]
    q_m8_pin2 = _query(
        num_tokens=4,
        max_tokens=16,
        top_k=4,
        num_experts=16,
        small_m_occupancy_env=2,
    )
    cfg2, cands2 = _assert_contract_invariants(q_m8_pin2, dev)
    assert cfg2.small_m_occupancy == 2
    assert all(
        c.small_m_occupancy == 2
        for c in cands2
        if _resolve_block_size_m(q_m8_pin2, c.block_size_m) == 8
    )

    # Large-M query (num_tokens=32 -> default_bsm=16, band={8,16,32}) with env=2
    # keeps occ=1 on default_bsm=16 and pins occ=2 on every bsm=8 candidate.
    q_m16_pin2 = _query(
        num_tokens=32,
        max_tokens=64,
        top_k=4,
        num_experts=16,
        small_m_occupancy_env=2,
    )
    cfg_l, cands_l = _assert_contract_invariants(q_m16_pin2, dev)
    assert cfg_l.small_m_occupancy == 1
    m8_cands = [
        c for c in cands_l if _resolve_block_size_m(q_m16_pin2, c.block_size_m) == 8
    ]
    assert m8_cands, "default band around bsm=16 must include bsm=8 candidates"
    assert all(c.small_m_occupancy == 2 for c in m8_cands)

    # Explicit env=1 locks small_m_occupancy to 1.
    q_m8_pin1 = replace(q_m8_pin2, small_m_occupancy_env=1)
    cfg1, cands1 = _assert_contract_invariants(q_m8_pin1, dev)
    assert cfg1.small_m_occupancy == 1
    assert {c.small_m_occupancy for c in cands1} == {1}


def test_pure_python_tile_fit_and_selection_matches_w4a16_kernel_config() -> None:
    from b12x.moe._shared.kernels.w4a16.kernel import config as kcfg

    for weight_layout, scale_format, weight_bits in (
        ("packed", "e4m3_k16", 4),
        ("packed", "e8m0_k32", 4),
        ("modelopt", "e4m3_k16", 4),
        ("modelopt", "e8m0_k32", 4),
        ("trellis_t256", "e4m3_k32", 4),
        ("iq2_xs", "iq2_xs", 4),
        ("nrv2", "nrv2_g128", 4),
    ):
        for block_size in (8, 16, 32, 48, 64):
            cta_m_blocks = (block_size + 15) // 16
            for tile_k, tile_n in ep_tuning._W4A16_MOE_TILES:
                cta_threads = (tile_k * tile_n) // 64
                for stages in (None, 2, 3, 4, 5):
                    for occ in (1, 2):
                        if occ == 2 and (
                            block_size != 8
                            or weight_layout not in ("packed", "trellis_t256")
                            or (
                                weight_layout == "packed" and scale_format != "e4m3_k16"
                            )
                            or (
                                weight_layout == "trellis_t256"
                                and scale_format != "e4m3_k32"
                            )
                        ):
                            continue
                        ours = _candidate_tile_fits(
                            problem_n=1024,
                            problem_k=1024,
                            cta_m_blocks=cta_m_blocks,
                            tile_n=tile_n,
                            tile_k=tile_k,
                            cta_threads=cta_threads,
                            max_shared_mem=kcfg._DEFAULT_MAX_SHARED_MEM - 512,
                            scale_format=scale_format,
                            weight_layout=weight_layout,
                            weight_bits=weight_bits,
                            uses_m_block_8=block_size == 8,
                            pipeline_stages=stages,
                            small_m_occupancy=occ,
                        )
                        ref = kcfg._candidate_tile_fits(
                            problem_n=1024,
                            problem_k=1024,
                            cta_m_blocks=cta_m_blocks,
                            tile_n=tile_n,
                            tile_k=tile_k,
                            cta_threads=cta_threads,
                            max_shared_mem=kcfg._DEFAULT_MAX_SHARED_MEM - 512,
                            scale_format=scale_format,
                            weight_layout=weight_layout,
                            weight_bits=weight_bits,
                            uses_m_block_8=block_size == 8,
                            pipeline_stages=stages,
                            small_m_occupancy=occ,
                        )
                        assert ours == ref, (
                            f"mismatch for {weight_layout}/{scale_format} "
                            f"bsm={block_size} tile=({tile_k},{tile_n}) "
                            f"stages={stages} occ={occ}"
                        )
        # Verify heuristic tile selection matches across all SM counts.
        for sms in (40, 44, 48, 84, 170, 188):
            for block_size in (8, 16, 32):
                ours_sel = ep_tuning._select_tile_config(
                    problem_m=16,
                    problem_n=1024,
                    problem_k=1024,
                    top_k=4,
                    moe_block_size=block_size,
                    sms=sms,
                    max_shared_mem=kcfg._DEFAULT_MAX_SHARED_MEM,
                    scale_format=scale_format,
                    weight_layout=weight_layout,
                    weight_bits=weight_bits,
                    allow_logical_tail=False,
                    small_m_occupancy=1,
                )
                ref_sel = kcfg._select_tile_config(
                    problem_m=16,
                    problem_n=1024,
                    problem_k=1024,
                    top_k=4,
                    moe_block_size=block_size,
                    sms=sms,
                    max_shared_mem=kcfg._DEFAULT_MAX_SHARED_MEM,
                    scale_format=scale_format,
                    weight_layout=weight_layout,
                    weight_bits=weight_bits,
                    allow_logical_tail=False,
                    small_m_occupancy=1,
                )
                assert ours_sel == ref_sel


def test_tuning_module_imports_without_cutlass_and_without_cuda_init() -> None:
    code = """
import sys
sys.modules["cutlass"] = None
import torch
from b12x.moe.ep_moe._tuning import TUNING, EpMoeConfig, EpMoeQuery
from b12x.preparation import DeviceIdentity

assert not torch.cuda.is_initialized(), "CUDA must not be lazily initialized"
fp = TUNING.source_fingerprint
assert isinstance(fp, str) and len(fp) == 64
int(fp, 16)

q = EpMoeQuery(
    max_tokens=32,
    num_tokens=4,
    top_k=4,
    num_experts=16,
    local_num_experts=8,
    hidden_size=1024,
    intermediate_size=512,
    activation="silu",
    apply_router_weight_on_input=False,
    swiglu_limit=None,
    swiglu_alpha=1.0,
    swiglu_beta=0.0,
    route_ids_dtype="int32",
    fast_math=True,
)
dev = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
cfg = TUNING.default_config(q, dev)
cands = [c for _, c in TUNING.choices(q, dev)]
assert cfg in cands and len(cands) > 1
assert not torch.cuda.is_initialized(), "CUDA must stay uninitialized after choices()"
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_plan_compile_jobs_memory_and_compile_arguments_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ep_impl, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(ep_prep, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(ep_prep, "effective_cooperative_sms", lambda *_a, **_kw: 48)

    weight_plan = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=1024,
        intermediate_size=512,
        w13_layout="w13",
    )
    expert_map = ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
        device="cpu",
    )
    caps = ep_moe.Caps(
        max_tokens=4,
        num_topk=2,
        global_num_experts=8,
        device="cpu",
        weight_plan=weight_plan,
    )
    inv = FrozenMapping({"route_ids_dtype": "int64"})
    with autotune_effort("default"):
        p = ep_moe.plan(caps, expert_map=expert_map, invocation=inv)

    dev = DEVICES[2]
    cfg_direct = EpMoeConfig(route_mode="direct")
    cfg_packed = EpMoeConfig(route_mode="packed", block_size_m=32, pipeline_stages=3)

    # Distinct configs produce distinct compile-job payloads.
    jobs_direct = p._compile_jobs(cfg_direct, dev)
    jobs_packed = p._compile_jobs(cfg_packed, dev)
    assert jobs_direct != jobs_packed

    # Memory requirements allocate route_ids_i32 only for int64 + direct,
    # and grow packed scratch when tuned block_size_m exceeds the heuristic.
    mem_direct = p._memory_requirements(cfg_direct, dev)
    mem_packed_8 = p._memory_requirements(
        EpMoeConfig(route_mode="packed", block_size_m=8), dev
    )
    mem_packed_32 = p._memory_requirements(cfg_packed, dev)
    assert mem_packed_32.scratch[0].nbytes > mem_packed_8.scratch[0].nbytes
    layout_direct = ep_impl._materialize_layout(caps, route_ids_workspace=True)
    layout_packed = ep_impl._materialize_layout(
        caps, route_ids_workspace=False, block_size_m=32
    )
    assert "route_ids_i32" in {s.name for s in layout_direct._layout}
    assert "route_ids_i32" not in {s.name for s in layout_packed._layout}
    assert mem_direct.scratch[0].nbytes == layout_direct.scratch_specs()[0].nbytes
    assert mem_packed_32.scratch[0].nbytes == layout_packed.scratch_specs()[0].nbytes

    # _compile_arguments forwards every tuned knob into compile_w4a16_fused_moe.
    captured_fused: list[dict[str, object]] = []
    captured_route_pack: list[dict[str, object]] = []
    captured_sanitize: list[int] = []

    class _NoopDevice:
        def __init__(self, _dev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch.cuda, "device", _NoopDevice)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    monkeypatch.setattr(
        ep_prep,
        "compile_w4a16_fused_moe",
        lambda **kw: captured_fused.append(kw) or SimpleNamespace(tag="fused"),
    )
    monkeypatch.setattr(
        ep_prep,
        "compile_w4a16_topk_sum",
        lambda **kw: SimpleNamespace(tag="topk_sum", kw=kw),
    )
    monkeypatch.setattr(
        ep_prep,
        "compile_w4a16_route_pack_launches",
        lambda **kw: captured_route_pack.append(kw) or SimpleNamespace(tag="pack"),
    )
    monkeypatch.setattr(
        ep_prep,
        "compile_w4a16_route_id_sanitize_launch",
        lambda *, ordinal: captured_sanitize.append(ordinal)
        or SimpleNamespace(tag="sanitize"),
    )

    weights = ep_prep._weight_payload_placeholder(caps)
    out_direct = ep_prep._compile_arguments(p.query, cfg_direct, inv, weights, 0)
    assert out_direct["route_pack"] is None
    assert out_direct["route_id_sanitize"] is not None
    assert captured_fused[-1]["direct_topk_routes"] is True
    assert captured_fused[-1]["use_expert_map"] is True
    assert captured_fused[-1]["zero_fc2_output"] is False
    assert captured_fused[-1]["pipeline_stages"] is None
    assert captured_fused[-1]["small_m_occupancy"] == 1
    assert captured_fused[-1]["split_projections"] is False

    cfg_tuned = EpMoeConfig(
        route_mode="packed",
        block_size_m=32,
        tile_config=(64, 128, 64, 128),
        pipeline_stages=3,
        small_m_occupancy=1,
        packed_schedule="fused",
    )
    out_packed = ep_prep._compile_arguments(p.query, cfg_tuned, inv, weights, 0)
    assert out_packed["route_pack"] is not None
    assert out_packed["route_id_sanitize"] is None
    assert captured_fused[-1]["direct_topk_routes"] is False
    assert captured_fused[-1]["use_expert_map"] is False
    assert captured_fused[-1]["zero_fc2_output"] is True
    assert captured_fused[-1]["moe_block_size"] == 32
    assert captured_fused[-1]["force_tile_config"] == (64, 128, 64, 128)
    assert captured_fused[-1]["pipeline_stages"] == 3
    assert captured_route_pack[-1]["block_size"] == 32


def test_edge_geometries_k32_logical_tail_and_coupled_trellis() -> None:
    dev = DEVICES[2]
    # Packed NVFP4 K % 64 == 32 (e.g., 2048/TP6 = 352) keeps heuristic K32 FC2 fallback valid.
    q_k32 = _query(
        num_tokens=4,
        max_tokens=16,
        hidden_size=1024,
        intermediate_size=352,
        weight_layout="packed",
        scale_format="e4m3_k16",
    )
    cfg_k32, cands_k32 = _assert_contract_invariants(q_k32, dev)
    assert cfg_k32.tile_config is None
    assert len(cands_k32) >= 2

    # ModelOpt MXFP4 e8m0_k32 with logical tail (not divisible by 128).
    q_tail = _query(
        num_tokens=16,
        max_tokens=32,
        hidden_size=192,
        intermediate_size=192,
        weight_layout="modelopt",
        scale_format="e8m0_k32",
    )
    cfg_tail, cands_tail = _assert_contract_invariants(q_tail, dev)
    assert cfg_tail.route_mode == "packed"
    assert len(cands_tail) >= 2

    # Coupled trellis_t256 (pair_kinds or intermediate_hadamard) locks tile_config=None and occ=1.
    for extra in (
        {"trellis_pair_kinds": ("P33",)},
        {"intermediate_hadamard": True},
        {"trellis_decode_table": "full"},
    ):
        q_coupled = _query(
            num_tokens=4,
            max_tokens=16,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="packed",
            trellis_bits=3,
            **extra,
        )
        _, cands_coupled = _assert_contract_invariants(q_coupled, dev)
        assert {c.small_m_occupancy for c in cands_coupled} == {1}
        if "trellis_decode_table" not in extra:
            assert {c.tile_config for c in cands_coupled} == {None}


def test_config_json_list_roundtrip_and_plan_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = FrozenMapping(
        {
            "backend": "w4a16",
            "route_mode": "packed",
            "block_size_m": 16,
            "tile_config": [64, 128, 64, 128],
            "pipeline_stages": 3,
            "small_m_occupancy": 1,
            "packed_schedule": "fused",
        }
    )
    cfg = EpMoeConfig.from_config(payload)
    assert cfg.tile_config == (64, 128, 64, 128)
    assert EpMoeConfig.from_config(FrozenMapping(TUNING.encode_config(cfg))) == cfg

    # Verify top-level ep_moe.plan captures B12X_W4A16_SMALL_M_OCCUPANCY=2 and multi-token counts.
    monkeypatch.setenv("B12X_W4A16_SMALL_M_OCCUPANCY", "2")
    weight_plan = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=1024,
        intermediate_size=512,
        w13_layout="w13",
    )
    expert_map = ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
        device="cpu",
    )
    caps = ep_moe.Caps(
        max_tokens=16,
        num_topk=2,
        global_num_experts=8,
        device="cpu",
        weight_plan=weight_plan,
    )
    with autotune_effort("off"):
        composite = ep_moe.plan(
            caps,
            expert_map=expert_map,
            invocation=FrozenMapping({"token_counts": (1, 4, 16)}),
        )
    for tok, child_plan in composite.variants.items():
        assert child_plan.query.autotune_effort == "off"
        assert child_plan.query.small_m_occupancy_env == 2
        off_cands = [
            c for _, c in TUNING.eligible_plan(child_plan.query, DEVICES[2]).candidates
        ]
        assert len(off_cands) == 1
        assert off_cands[0].small_m_occupancy == 2
        assert off_cands[0].route_mode == ("direct" if tok <= 8 else "packed")


def test_validate_query_rejects_non_canonical_strings_and_enums() -> None:
    dev = DEVICES[2]
    with pytest.raises(ValueError, match="canonical"):
        TUNING.validate_query(_query(scale_format="E4M3_K16"), dev)
    with pytest.raises(ValueError, match="activation"):
        TUNING.validate_query(_query(activation="SiLU"), dev)
    with pytest.raises(ValueError, match="w13_layout"):
        TUNING.validate_query(_query(w13_layout="W13"), dev)
    with pytest.raises(ValueError, match="autotune_effort"):
        TUNING.validate_query(_query(autotune_effort="DEFAULT"), dev)
    with pytest.raises(ValueError, match="top_k"):
        TUNING.validate_query(_query(top_k=32, num_experts=16), dev)


def test_m1_keeps_direct_in_default_while_audit_reaches_packed() -> None:
    dev = DEVICES[2]
    q_m1_def = _query(num_tokens=1, max_tokens=8, autotune_effort="default")
    q_m1_aud = replace(q_m1_def, autotune_effort="audit")
    _, cands_def = _assert_contract_invariants(q_m1_def, dev)
    _, cands_aud = _assert_contract_invariants(q_m1_aud, dev)
    assert {c.route_mode for c in cands_def} == {"direct"}
    assert {c.route_mode for c in cands_aud} == {"direct", "packed"}


def _require_cuda_ep_moe() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from b12x.testing.reference.helpers import require_b12x

    require_b12x()


def _make_scaled_ep_weights(
    *,
    global_e: int,
    h: int,
    inter: int,
    source_format: str,
    device: torch.device,
):
    from b12x._lib.intrinsics.reference import swizzle_block_scale

    gen = torch.Generator(device="cpu").manual_seed(20261222 + global_e * 13 + h)
    palette = torch.tensor([0x00, 0x11, 0x22, 0x88, 0x99, 0xAA], dtype=torch.uint8)
    w13 = palette[
        torch.randint(0, len(palette), (global_e, 2 * inter, h // 2), generator=gen)
    ].to(device=device)
    w2 = palette[
        torch.randint(0, len(palette), (global_e, h, inter // 2), generator=gen)
    ].to(device=device)
    if source_format == "modelopt_nvfp4":
        w13_s = torch.full(
            (global_e, 2 * inter, h // 16), 0x38, dtype=torch.uint8, device=device
        ).view(torch.float8_e4m3fn)
        w2_s = torch.full(
            (global_e, h, inter // 16), 0x38, dtype=torch.uint8, device=device
        ).view(torch.float8_e4m3fn)
        g13 = torch.full((global_e,), 0.05, dtype=torch.float32, device=device)
        g2 = torch.full((global_e,), 0.05, dtype=torch.float32, device=device)
    else:
        w13_s = torch.full(
            (global_e, 2 * inter, h // 32), 123, dtype=torch.uint8, device=device
        )
        w2_s = torch.full(
            (global_e, h, inter // 32), 123, dtype=torch.uint8, device=device
        )
        g13 = torch.ones((global_e,), dtype=torch.float32, device=device)
        g2 = torch.ones((global_e,), dtype=torch.float32, device=device)

    from b12x.moe import fused_moe

    def slice_experts(ids: torch.Tensor):
        idx = ids.to(device=device)
        s13 = (
            swizzle_block_scale(w13_s.index_select(0, idx))
            if source_format == "modelopt_nvfp4"
            else w13_s.index_select(0, idx)
        )
        s2 = (
            swizzle_block_scale(w2_s.index_select(0, idx))
            if source_format == "modelopt_nvfp4"
            else w2_s.index_select(0, idx)
        )
        wplan = fused_moe.plan_weights(
            source=fused_moe.PackedSource(format=source_format, w13_layout="w13"),
            activation=fused_moe.ActivationSpec(
                mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=fused_moe.MoEGeometry(
                num_experts=int(idx.numel()), hidden_size=h, intermediate_size=inter
            ),
        )
        return fused_moe.prepare_weights(
            plan=wplan,
            weights=fused_moe.PackedWeights(
                w13=w13.index_select(0, idx),
                w2=w2.index_select(0, idx),
                w13_block_scales=s13,
                w2_block_scales=s2,
                w13_global_scales=g13.index_select(0, idx),
                w2_global_scales=g2.index_select(0, idx),
            ),
        )

    return slice_experts


def _run_prepared_ep_rank_gpu(
    *,
    a: torch.Tensor,
    experts,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    cache_dir: str,
    effort: str = "default",
    autotune: bool = True,
    override: EpMoeConfig | None = None,
):
    import gc
    import weakref

    from b12x.preparation import PreparedCall, PreparationSession

    prepared_map = ep_moe.prepare_expert_map(
        expert_map,
        local_num_experts=experts._impl.plan.num_experts,
        global_num_experts=int(expert_map.numel()),
        device=a.device,
    )
    output = torch.full_like(a, float("nan"))
    caps = ep_moe.Caps(
        max_tokens=int(a.shape[0]),
        num_topk=int(topk_ids.shape[1]),
        global_num_experts=int(expert_map.numel()),
        device=a.device,
        weight_plan=experts._impl.plan,
    )
    with autotune_effort(effort):
        plan = ep_moe.plan(
            caps,
            expert_map=prepared_map,
            invocation=ep_moe.invocation_from_tensors(
                a=a,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=output,
                expert_map=prepared_map,
            ),
            override=override,
        )

    scratch_holder: dict[str, torch.Tensor] = {}
    bench_refs: list[weakref.ref] = []

    def prepare_call(state):
        spec = state.layout.scratch_specs()[0]
        buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        scratch_holder["value"] = buf
        bound = state.bind(
            scratch=buf,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
        )
        return PreparedCall(run=lambda: state.run(bound), owners=())

    def benchmark_call(state):
        spec = state.layout.scratch_specs()[0]
        buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        out_tmp = torch.empty_like(output)
        bench_refs.append(weakref.ref(out_tmp))
        bound = state.bind(
            scratch=buf,
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=out_tmp,
        )
        return PreparedCall(
            run=lambda: state.run(bound),
            output=out_tmp,
            produce=lambda: out_tmp.zero_(),
            owners=(buf, out_tmp),
        )

    session = PreparationSession(
        device=a.device,
        autotune=autotune,
        compile_workers=2,
        cache_dir=cache_dir,
    )
    session.prepare(
        (
            plan.request(
                name="ep",
                prepare_call=prepare_call,
                benchmark_call=benchmark_call if autotune else None,
            ),
        )
    )
    assert plan._prepared.owners == ()
    gc.collect()
    assert all(ref() is None for ref in bench_refs)

    binding = ep_moe.bind(
        plan,
        scratch=scratch_holder["value"],
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=output,
    )
    output.fill_(float("nan"))
    ep_moe.run(binding=binding)
    torch.cuda.synchronize(a.device)
    assert torch.isfinite(output).all()
    return output.clone(), binding, plan, session


@pytest.mark.parametrize(
    ("source_format", "m", "route_dtype", "override"),
    [
        ("modelopt_nvfp4", 4, torch.int32, None),
        ("modelopt_nvfp4", 4, torch.int64, EpMoeConfig(route_mode="packed")),
        (
            "modelopt_nvfp4",
            4,
            torch.int64,
            EpMoeConfig(route_mode="direct", small_m_occupancy=2),
        ),
        ("modelopt_nvfp4", 24, torch.int32, None),
        (
            "fp4_e8m0_k32",
            16,
            torch.int32,
            EpMoeConfig(route_mode="packed", packed_schedule="split"),
        ),
        ("fp4_e8m0_k32", 8, torch.int32, None),
    ],
)
def test_gpu_ep_moe_autotune_and_override_two_rank_parity(
    tmp_path,
    source_format: str,
    m: int,
    route_dtype: torch.dtype,
    override: EpMoeConfig | None,
) -> None:
    _require_cuda_ep_moe()
    from b12x.testing.reference.helpers import run_tp_moe_fp4

    dev = torch.device("cuda", 0)
    torch.manual_seed(20261222 + m)
    global_e, h, inter, topk = 8, 256, 256, 2
    slice_experts = _make_scaled_ep_weights(
        global_e=global_e, h=h, inter=inter, source_format=source_format, device=dev
    )
    a = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    topk_ids = torch.randint(0, global_e, (m, topk), dtype=route_dtype, device=dev)
    topk_weights = torch.softmax(torch.randn((m, topk), device=dev), dim=-1)

    global_experts = slice_experts(torch.arange(global_e))
    expected = run_tp_moe_fp4(
        a=a,
        experts=global_experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        output=torch.full_like(a, float("nan")),
        quant_mode="w4a16",
    )

    partials = []
    for rank in range(2):
        local_gids = torch.arange(rank, global_e, 2)
        local_experts = slice_experts(local_gids)
        emap = torch.full((global_e,), -1, dtype=torch.int32, device=dev)
        emap[local_gids.to(device=dev)] = torch.arange(
            local_gids.numel(), dtype=torch.int32, device=dev
        )
        partial, _, plan, _ = _run_prepared_ep_rank_gpu(
            a=a,
            experts=local_experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=emap,
            cache_dir=str(tmp_path / f"rank{rank}"),
            effort="default",
            autotune=override is None,
            override=override,
        )
        if override is not None:
            assert plan.selection.config == override
        partials.append(partial)

    actual = partials[0] + partials[1]
    torch.cuda.synchronize(dev)
    assert int(torch.count_nonzero(expected).item()) > 0
    assert int(torch.count_nonzero(actual).item()) > 0
    cos = float(
        torch.nn.functional.cosine_similarity(
            actual.float().flatten(), expected.float().flatten(), dim=0
        ).item()
    )
    assert cos > 0.999
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)


def test_gpu_ep_moe_autotune_freeze_cuda_graph_and_sm40(tmp_path) -> None:
    _require_cuda_ep_moe()
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        clear_w4a16_kernel_cache,
    )

    dev = torch.device("cuda", 0)
    torch.manual_seed(20261223)
    global_e, h, inter, m, topk = 8, 256, 256, 8, 2
    slice_experts = _make_scaled_ep_weights(
        global_e=global_e, h=h, inter=inter, source_format="modelopt_nvfp4", device=dev
    )
    local_gids = torch.tensor([0, 2, 4, 6])
    experts = slice_experts(local_gids)
    emap = torch.full((global_e,), -1, dtype=torch.int32, device=dev)
    emap[local_gids.to(device=dev)] = torch.arange(4, dtype=torch.int32, device=dev)
    a = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
    topk_ids = torch.tensor([[1, 3]] * m, dtype=torch.int64, device=dev)
    topk_weights = torch.full((m, topk), 0.5, dtype=torch.float32, device=dev)

    ep_prep.compile_ep_moe.cache_clear()
    clear_w4a16_kernel_cache()
    with limit_active_sm_count(40):
        nonlocal_out, binding, plan, session = _run_prepared_ep_rank_gpu(
            a=a,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            expert_map=emap,
            cache_dir=str(tmp_path / "sm40"),
            effort="default",
            autotune=True,
        )
        assert int(torch.count_nonzero(nonlocal_out).item()) == 0
        assert plan.selection.config is not None

        topk_ids.copy_(torch.tensor([[0, 1]] * m, dtype=torch.int64, device=dev))
        session.freeze()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(dev)
        with torch.cuda.graph(graph):
            ep_moe.run(binding=binding)
        # Mutate routes after capture and verify frozen replay matches eager execution.
        topk_ids.copy_(torch.tensor([[2, 4]] * m, dtype=torch.int64, device=dev))
        binding.output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize(dev)
        replayed = binding.output.clone()
        assert torch.isfinite(replayed).all()
        assert int(torch.count_nonzero(replayed).item()) > 0

        binding.output.fill_(float("nan"))
        ep_moe.run(binding=binding)
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(replayed, binding.output, rtol=0, atol=0)


def test_small_m_fc2_wide_n_override_matches_fused_launch_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.w4a16.kernel import fused_launch

    dev = DEVICES[2]  # 48-SM SM121

    class _StopAfterInit(Exception):
        def __init__(self, tile):
            self.tile = tile

    def _capture_kernel(**kwargs):
        raise _StopAfterInit(
            (
                kwargs["fc1_tile_k"],
                kwargs["fc1_tile_n"],
                kwargs["fc2_tile_k"],
                kwargs["fc2_tile_n"],
            )
        )

    monkeypatch.setattr(fused_launch, "W4A16FusedMoeKernel", _capture_kernel)
    monkeypatch.setattr(
        fused_launch, "effective_cooperative_sms", lambda *_a, **_kw: 48
    )

    for m, h, inter in ((4, 2048, 1024), (8, 2048, 1024), (4, 256, 256)):
        q = _query(
            max_tokens=max(m, 8),
            num_tokens=m,
            top_k=2,
            num_experts=16,
            local_num_experts=8,
            hidden_size=h,
            intermediate_size=inter,
            weight_layout="packed",
            scale_format="e4m3_k16",
        )
        ours = _resolve_default_tile_config(q, dev, block_size_m=8, small_m_occupancy=1)
        with pytest.raises(_StopAfterInit) as exc_info:
            fused_launch.compile_w4a16_fused_moe(
                size_m=m,
                hidden_size=h,
                intermediate_size=inter,
                num_experts=8,
                top_k=2,
                activation="silu",
                apply_router_weight_on_input=False,
                zero_fc2_output=False,
                moe_block_size=8,
                max_m_blocks=m * 2,
                element_dtype="bf16",
                fast_math=True,
                sms=48,
                max_shared_mem=101_376,
                weight_layout="packed",
                scale_format="e4m3_k16",
                w13_layout="w13",
                direct_topk_routes=True,
                use_expert_map=True,
                small_m_occupancy=1,
            )
        assert ours == exc_info.value.tile == (128, 128, 64, 256)

        # (128, 128, 128, 128) must NOT be pruned, while None deduplicates against (128, 128, 64, 256).
        default_cfg = TUNING.default_config(q, dev)
        wide_cfg = replace(default_cfg, tile_config=(128, 128, 64, 256))
        square_cfg = replace(default_cfg, tile_config=(128, 128, 128, 128))
        assert TUNING.equivalence_key(q, dev, default_cfg) == TUNING.equivalence_key(
            q, dev, wide_cfg
        )
        assert TUNING.equivalence_key(q, dev, default_cfg) != TUNING.equivalence_key(
            q, dev, square_cfg
        )
        cands = [c for _, c in TUNING.choices(q, dev)]
        assert default_cfg in cands
        assert square_cfg in cands
        assert wide_cfg not in cands


def test_trellis_decode_table_full_env_does_not_break_non_trellis_or_ineligible_trellis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from b12x.moe._shared.kernels.w4a16.kernel.fused import W4A16FusedMoeKernel

    monkeypatch.setenv("B12X_TRELLIS_DECODE_TABLE", "full")
    monkeypatch.setattr(ep_impl, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(ep_prep, "get_active_sm_count", lambda _dev: 48)
    monkeypatch.setattr(ep_prep, "effective_cooperative_sms", lambda *_a, **_kw: 48)

    # Non-Trellis packed NVFP4 plan must ignore B12X_TRELLIS_DECODE_TABLE=full.
    wp_packed = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="modelopt_nvfp4",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        w13_layout="w13",
    )
    emap = ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
        device="cpu",
    )
    caps = ep_moe.Caps(
        max_tokens=4,
        num_topk=2,
        global_num_experts=8,
        device="cpu",
        weight_plan=wp_packed,
    )
    p = ep_moe.plan(caps, expert_map=emap)
    assert p.query.trellis_decode_table == "auto"

    captured: list[dict[str, object]] = []

    class _NoopDevice:
        def __init__(self, _dev):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(torch.cuda, "device", _NoopDevice)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _ord: SimpleNamespace(shared_memory_per_block_optin=101_376),
    )
    monkeypatch.setattr(
        ep_prep,
        "compile_w4a16_fused_moe",
        lambda **kw: captured.append(kw) or SimpleNamespace(tag="fused"),
    )
    monkeypatch.setattr(
        ep_prep, "compile_w4a16_topk_sum", lambda **kw: SimpleNamespace(tag="sum")
    )
    monkeypatch.setattr(
        ep_prep,
        "compile_w4a16_route_pack_launches",
        lambda **kw: SimpleNamespace(tag="pack"),
    )

    weights = ep_prep._weight_payload_placeholder(caps)
    # Even a hand-built query with trellis_decode_table="full" is clamped to "auto" for packed.
    ep_prep._compile_arguments(
        replace(p.query, trellis_decode_table="full"),
        TUNING.default_config(p.query, DEVICES[2]),
        FrozenMapping(),
        weights,
        0,
    )
    assert captured[-1]["trellis_decode_table"] == "auto"

    # Real W4A16FusedMoeKernel construction succeeds with the forwarded trellis_decode_table="auto".
    kernel = W4A16FusedMoeKernel(
        size_m=4,
        hidden_size=256,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=128,
        fc2_tile_n=256,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=8,
        element_dtype="bf16",
        fast_math=True,
        weight_layout="packed",
        scale_format="e4m3_k16",
        w13_layout="w13",
        direct_topk_routes=True,
        use_expert_map=True,
        trellis_decode_table=captured[-1]["trellis_decode_table"],
    )
    assert kernel.trellis_direct_lut is False

    # All trellis_t256 plans clamp B12X_TRELLIS_DECODE_TABLE=full to "auto" in EP MoE
    # because EP MoE never forwards intermediate_hadamard / full_rotation to W4A16FusedMoeKernel.
    assert (
        ep_prep._effective_trellis_decode_table(weight_layout="trellis_t256") == "auto"
    )
    assert (
        ep_prep._effective_trellis_decode_table(
            weight_layout="trellis_t256", requested="full"
        )
        == "auto"
    )
    assert (
        ep_prep._effective_trellis_decode_table(
            weight_layout="trellis_t256", requested="compact"
        )
        == "compact"
    )

    # Verify a real 2-bpw lut_e4m3 + intermediate_hadamard trellis_t256 EP MoE plan clamps "full"
    # to "auto" through plan() and _compile_arguments(), and constructs W4A16FusedMoeKernel cleanly.
    wp_trellis = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="b12x_trellis",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        w13_layout="gate_up",
        trellis_bits=2,
        trellis_codebook="lut_e4m3",
        intermediate_hadamard=True,
    )
    caps_trellis = ep_moe.Caps(
        max_tokens=4,
        num_topk=2,
        global_num_experts=8,
        device="cpu",
        weight_plan=wp_trellis,
    )
    p_trellis = ep_moe.plan(caps_trellis, expert_map=emap)
    assert p_trellis.query.trellis_decode_table == "auto"
    weights_trellis = ep_prep._weight_payload_placeholder(caps_trellis)
    ep_prep._compile_arguments(
        replace(p_trellis.query, trellis_decode_table="full"),
        TUNING.default_config(p_trellis.query, DEVICES[2]),
        FrozenMapping(),
        weights_trellis,
        0,
    )
    trellis_kw = captured[-1]
    assert trellis_kw["trellis_decode_table"] == "auto"
    trellis_kernel = W4A16FusedMoeKernel(
        size_m=4,
        hidden_size=256,
        intermediate_size=256,
        num_experts=4,
        top_k=2,
        activation="silu",
        apply_router_weight_on_input=False,
        zero_fc2_output=False,
        fc1_tile_n=128,
        fc1_tile_k=64,
        fc2_tile_n=128,
        fc2_tile_k=64,
        moe_block_size=8,
        max_m_blocks=8,
        element_dtype="bf16",
        fast_math=True,
        weight_layout="trellis_t256",
        scale_format=str(trellis_kw["scale_format"]),
        w13_layout="packed",
        trellis_bits=int(trellis_kw["trellis_bits"]),
        trellis_codebook=str(trellis_kw["trellis_codebook"]),
        direct_topk_routes=bool(trellis_kw["direct_topk_routes"]),
        use_expert_map=bool(trellis_kw["use_expert_map"]),
        trellis_decode_table=str(trellis_kw["trellis_decode_table"]),
    )
    assert trellis_kernel.trellis_direct_lut is False
    with pytest.raises(ValueError, match="full trellis decode table"):
        W4A16FusedMoeKernel(
            size_m=4,
            hidden_size=256,
            intermediate_size=256,
            num_experts=4,
            top_k=2,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            fc1_tile_n=128,
            fc1_tile_k=64,
            fc2_tile_n=128,
            fc2_tile_k=64,
            moe_block_size=8,
            max_m_blocks=8,
            element_dtype="bf16",
            fast_math=True,
            weight_layout="trellis_t256",
            scale_format=str(trellis_kw["scale_format"]),
            w13_layout="packed",
            trellis_bits=int(trellis_kw["trellis_bits"]),
            trellis_codebook=str(trellis_kw["trellis_codebook"]),
            direct_topk_routes=bool(trellis_kw["direct_topk_routes"]),
            use_expert_map=bool(trellis_kw["use_expert_map"]),
            trellis_decode_table="full",
        )


def test_trellis_proj_fc1_problem_n_and_uniform_trellis_tile_tuning() -> None:
    dev = DEVICES[2]
    # trellis_t256_proj uses problem_n=intermediate_size for FC1, not 2*intermediate_size.
    for inter, num_tokens in ((320, 4), (640, 256)):
        q_proj = _query(
            max_tokens=max(num_tokens, 64),
            num_tokens=num_tokens,
            top_k=4,
            num_experts=16,
            local_num_experts=8,
            hidden_size=1024,
            intermediate_size=inter,
            weight_layout="trellis_t256",
            scale_format="e4m3_k32",
            w13_layout="trellis_t256_proj",
            trellis_bits=3,
        )
        cfg = TUNING.default_config(q_proj, dev)
        TUNING.validate_config(q_proj, cfg, dev)

    # Uniform trellis_t256 through real ep_moe.plan() retains trellis_tile_config=(64,256,64,256)
    # as its default anchor while still exposing tile_config tuning choices.
    wp_trellis = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="b12x_trellis",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=1024,
        intermediate_size=512,
        w13_layout="w13",
        trellis_bits=3,
        trellis_codebook="lut_e4m3",
    )
    assert wp_trellis.trellis_tile_config == (64, 256, 64, 256)
    emap = ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
        device="cpu",
    )
    caps = ep_moe.Caps(
        max_tokens=16,
        num_topk=2,
        global_num_experts=8,
        device="cpu",
        weight_plan=wp_trellis,
    )
    p = ep_moe.plan(caps, expert_map=emap)
    cands = [c for _, c in TUNING.choices(p.query, dev)]
    explicit_tiles = {c.tile_config for c in cands if c.tile_config is not None}
    assert (64, 128, 64, 128) in explicit_tiles
    assert (128, 128, 128, 128) in explicit_tiles
    assert (64, 256, 64, 256) not in explicit_tiles  # deduplicated against None default


def test_trellis_pair_kinds_deterministic_ordering() -> None:
    wp_a = plan_b12x_fp4_moe_weights(
        quant_modes="w4a16",
        source_format="b12x_trellis",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=4,
        hidden_size=256,
        intermediate_size=256,
        w13_layout="w13",
        trellis_bits=3,
        trellis_codebook="lut_e4m3",
        trellis_rate_granularity="per_expert_pair",
        trellis_pair_kinds=("P43", "P33"),
    )
    wp_b = replace(wp_a, trellis_pair_kinds=("P33", "P43"))
    emap = ep_moe.prepare_expert_map(
        torch.tensor([0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32),
        local_num_experts=4,
        global_num_experts=8,
        device="cpu",
    )
    caps_a = ep_moe.Caps(
        max_tokens=8, num_topk=2, global_num_experts=8, device="cpu", weight_plan=wp_a
    )
    caps_b = ep_moe.Caps(
        max_tokens=8, num_topk=2, global_num_experts=8, device="cpu", weight_plan=wp_b
    )
    qa = ep_moe.plan(caps_a, expert_map=emap).query
    qb = ep_moe.plan(caps_b, expert_map=emap).query
    assert qa.trellis_pair_kinds == ("P33", "P43")
    assert TUNING.encode_query(qa) == TUNING.encode_query(qb)
    assert (
        ep_prep._weight_payload_placeholder(caps_a)["trellis_pair_kinds"]
        == ep_prep._weight_payload_placeholder(caps_b)["trellis_pair_kinds"]
        == (
            "P33",
            "P43",
        )
    )


def test_smem_capacity_architecture_aware_bsm64() -> None:
    from b12x.moe._shared.kernels.w4a16.kernel import config as kcfg

    dev_sm121 = DEVICES[2]  # (12, 1), 48 SMs, 101_376 B opt-in SMEM
    dev_wide = DEVICES[6]  # (10, 3), 148 SMs, 232_448 B opt-in SMEM
    q = _query(
        max_tokens=256,
        num_tokens=128,
        top_k=4,
        num_experts=8,
        local_num_experts=4,
        hidden_size=1024,
        intermediate_size=512,
        weight_layout="packed",
        scale_format="e4m3_k16",
    )
    tile_sm121 = _resolve_default_tile_config(
        q, dev_sm121, block_size_m=64, small_m_occupancy=1
    )
    tile_wide = _resolve_default_tile_config(
        q, dev_wide, block_size_m=64, small_m_occupancy=1
    )
    ref_fc1_wide = kcfg._select_tile_config(
        problem_m=128,
        problem_n=1024,
        problem_k=1024,
        top_k=4,
        moe_block_size=64,
        sms=148,
        max_shared_mem=232_448,
        scale_format="e4m3_k16",
        weight_layout="packed",
        weight_bits=4,
    )
    ref_fc2_wide = kcfg._select_tile_config(
        problem_m=512,
        problem_n=1024,
        problem_k=512,
        top_k=1,
        moe_block_size=64,
        sms=148,
        max_shared_mem=232_448,
        scale_format="e4m3_k16",
        weight_layout="packed",
        weight_bits=4,
    )
    assert (
        tile_wide
        == (
            ref_fc1_wide[0],
            ref_fc1_wide[1],
            ref_fc2_wide[0],
            ref_fc2_wide[1],
        )
        == (64, 128, 64, 128)
    )
    assert tile_sm121 == (64, 256, 64, 256)
