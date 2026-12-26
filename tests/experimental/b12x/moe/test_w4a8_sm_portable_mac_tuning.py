"""SM-portable W4A8 MoE tuning contract, launch-MAC, and GPU parity tests."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from b12x.moe import fused_moe
from b12x.moe._shared.kernels.w4a8_compact_micro import compact_micro_fc1_min_blocks
from b12x.moe.fused_moe import _impl
from b12x.moe.fused_moe._tuning import (
    TUNING,
    MoeDecodeConfig,
    validate_moe_decode_config,
)
from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from tests.experimental.b12x.conftest import require_b12x
from tests.experimental.b12x.moe.test_compact_w4a8_backend_race import (
    _query as _compact_query,
)
from tests.experimental.b12x.moe.test_sm121_w4a8_mx_m128_defaults import (
    _fp32_w4a8_reference,
    _prepare_w4a8_experts,
)
from tests.experimental.b12x.preparation.test_fused_moe_effort import (
    query as _effort_query,
)

_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "GB10-48")
_SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "SM121-44")
_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "SM121-40")
_SM121_32 = DeviceIdentity("nvidia", (12, 1), 32, "SM121-32-GC")
_SM121_16 = DeviceIdentity("nvidia", (12, 1), 16, "SM121-16-GC")
_SM121_46 = DeviceIdentity("nvidia", (12, 1), 46, "SM121-46-GC")
_SM121_45 = DeviceIdentity("nvidia", (12, 1), 45, "SM121-45-GC")
_SM121_42 = DeviceIdentity("nvidia", (12, 1), 42, "SM121-42-GC")
_SM121_39 = DeviceIdentity("nvidia", (12, 1), 39, "SM121-39-GC")
_SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX-PRO-6000")
_SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX-5090")
_SM120_48_GC = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48-GC")
_SM120_34 = DeviceIdentity("nvidia", (12, 0), 34, "RTX-PRO-2000")
_SM103_160 = DeviceIdentity("nvidia", (10, 3), 160, "B300")


def _dsv4f_tp2_query(
    *,
    num_tokens: int,
    top_k: int = 8,
    prequantized_input: bool = False,
    csf_inline_scales: bool = False,
    autotune_effort: str = "default",
    controls: dict[str, object] | None = None,
):
    q = replace(
        _effort_query(
            tokens=num_tokens,
            experts=256,
            top_k=top_k,
            recipe="w4a8_mx",
            csf_inline_scales=csf_inline_scales,
            autotune_effort=autotune_effort,
        ),
        hidden_size=6144,
        intermediate_size=1024,
        source_format="fp4_e8m0_k32",
        weight_layouts=("qmma_repacked",),
        prequantized_input=prequantized_input,
    )
    if controls is not None:
        q = replace(q, controls=controls)
    return q


def test_candidate_contract_version_bumped() -> None:
    assert TUNING.candidate_contract_version >= 93


@pytest.mark.parametrize(
    "device",
    [
        _SM121_48,
        _SM121_44,
        _SM121_40,
        _SM121_32,
        _SM121_16,
        _SM121_46,
        _SM121_45,
        _SM121_42,
        _SM121_39,
        _SM120_188,
        _SM120_170,
        _SM120_48_GC,
        _SM120_34,
        _SM103_160,
        None,
    ],
)
def test_compact_defaults_valid_and_in_choices_across_sm_counts(
    device: DeviceIdentity | None,
) -> None:
    """Compact W4A8 defaults stay on each device's MAC ladder across SM counts and efforts."""
    sm121_wide_micro_macs: list[int] = []
    for tokens in (1, 2, 4, 8, 9, 10, 12, 16, 32, 48, 64, 65):
        for effort in ("off", "default", "audit"):
            q = _compact_query(tokens, effort=effort)
            cfg = TUNING.default_config(q, device)
            validate_moe_decode_config(q, cfg, device)
            if (
                effort == "off"
                and device is not None
                and device.compute_capability == (12, 1)
                and 9 <= tokens <= 64
                and cfg.backend == "micro"
                and cfg.max_active_clusters is not None
            ):
                sm121_wide_micro_macs.append(cfg.max_active_clusters)
            if device is None:
                continue
            configuration = TUNING.configure(q, device=device)
            assert configuration.default == cfg
            configuration.space.validate(TUNING.config_payload(cfg))
            choices = tuple(c for _, c in TUNING.choices(q, device))
            assert cfg in choices
            if effort == "off":
                assert choices == (cfg,)
    if sm121_wide_micro_macs:
        assert sm121_wide_micro_macs == sorted(sm121_wide_micro_macs)


@pytest.mark.parametrize(
    ("device", "expected_n64", "expected_n128_s2"),
    [
        (_SM121_48, {12, 24, 36, 48}, {24, 48}),
        (_SM121_44, {11, 22, 33, 44}, {22, 44}),
        (_SM121_40, {10, 20, 30, 40}, {20, 40}),
        (_SM121_32, {8, 16, 24, 32}, {16, 32}),
        (_SM121_16, {4, 8, 12, 16}, {8, 16}),
        (_SM121_45, {22, 33, 45}, {22, 45}),
        (_SM121_42, {21, 31, 42}, {21, 42}),
        (_SM121_39, {19, 29, 39}, {19, 39}),
        (_SM120_34, {17, 25, 34}, {17, 34}),
    ],
)
def test_compact_small_sm_grid_exact_retains_wave_aligned_rungs(
    device: DeviceIdentity,
    expected_n64: set[int],
    expected_n128_s2: set[int],
) -> None:
    """Small-SM M<=8 compact micro retains multi-rung wave-aligned ladders across SM counts."""
    for tokens in (1, 4, 8):
        q = _compact_query(tokens, effort="default")
        plan = TUNING.eligible_plan(q, device)
        micro_cfgs = [c for _, c in plan.candidates if c.backend == "micro"]
        assert micro_cfgs
        n64_macs = {
            c.max_active_clusters
            for c in micro_cfgs
            if c.micro_fc1_tile_n == 64 and c.max_active_clusters is not None
        }
        n128_s2_macs = {
            c.max_active_clusters
            for c in micro_cfgs
            if c.micro_fc1_tile_n == 128
            and c.micro_fc1_pipeline_stages == 2
            and c.max_active_clusters is not None
        }
        assert n64_macs == expected_n64
        assert n128_s2_macs == expected_n128_s2
        for c in micro_cfgs:
            if c.max_active_clusters is None:
                continue
            min_blocks = compact_micro_fc1_min_blocks(
                tokens,
                q.top_k,
                c.micro_fc1_tile_n,
                c.micro_fc1_pipeline_stages,
                k=q.hidden_size,
                fc1_split_k=True,
                sm_count=device.sm_count,
            )
            assert min_blocks in {2, 4}
            assert 1 <= c.max_active_clusters <= device.sm_count


def test_dsv4f_tp2_decode_default_mac_and_reachability() -> None:
    """SM121 repacked M16/M32 decode defaults to half-SM MAC while keeping larger MACs tunable."""
    for prequant in (False, True):
        for csf in (False, True):
            for tokens in (3, 4, 5, 6):
                for dev in (
                    _SM121_48,
                    _SM121_45,
                    _SM121_44,
                    _SM121_40,
                    _SM121_39,
                    _SM121_32,
                    _SM121_16,
                ):
                    for effort in ("off", "default", "audit"):
                        q = _dsv4f_tp2_query(
                            num_tokens=tokens,
                            prequantized_input=prequant,
                            csf_inline_scales=csf,
                            autotune_effort=effort,
                        )
                        cfg = TUNING.default_config(q, dev)
                        validate_moe_decode_config(q, cfg, dev)
                        choices = tuple(c for _, c in TUNING.choices(q, dev))
                        assert cfg in choices
                        if (
                            cfg.backend == "dynamic"
                            and cfg.dynamic_tile_m in {16, 32}
                            and not cfg.packed_m32
                        ):
                            assert cfg.max_active_clusters == (dev.sm_count + 1) // 2
                            if effort != "off":
                                full_sm = replace(cfg, max_active_clusters=dev.sm_count)
                                uncapped = replace(cfg, max_active_clusters=None)
                                validate_moe_decode_config(q, full_sm, dev)
                                validate_moe_decode_config(q, uncapped, dev)
                                assert full_sm in choices
                                assert uncapped in choices
                        else:
                            assert cfg.max_active_clusters is None

    for dev in (_SM120_170, _SM120_48_GC, _SM103_160, None):
        q = _dsv4f_tp2_query(num_tokens=5, csf_inline_scales=True)
        cfg = TUNING.default_config(q, dev)
        assert cfg.max_active_clusters is None
        validate_moe_decode_config(q, cfg, dev)
        if dev is not None:
            assert cfg in {c for _, c in TUNING.choices(q, dev)}


def test_dsv4f_tp2_decode_runtime_respects_explicit_mac(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_launch_dynamic_flat honors policy_max_active_clusters without a post-tuning clamp."""

    class _CapturedLaunch(RuntimeError):
        def __init__(self, mac_override: int) -> None:
            super().__init__(f"captured mac_override={mac_override}")
            self.mac_override = mac_override

    def _capture_dynamic_kernel(*_args, mac_override: int | None = None, **_kwargs):
        raise _CapturedLaunch(-1 if mac_override is None else int(mac_override))

    monkeypatch.setattr(_impl, "_current_compute_capability", lambda: (12, 1))
    monkeypatch.setattr(_impl, "get_active_sm_count", lambda _dev, **_kw: 48)
    monkeypatch.setattr(_impl, "_get_impl_mac", lambda *_a, **_kw: 48)
    monkeypatch.setattr(_impl, "_get_dynamic_kernel", _capture_dynamic_kernel)
    monkeypatch.setattr(_impl, "_dynamic_multicta_enabled", lambda: True)
    monkeypatch.setattr(_impl, "_dynamic_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.delenv("B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS", raising=False)
    monkeypatch.delenv("B12X_DYNAMIC_W4A8_DECODE_MAX_ACTIVE_CLUSTERS", raising=False)
    monkeypatch.delenv("B12X_LEVEL10_MAX_ACTIVE_CLUSTERS", raising=False)

    dummy_u8 = torch.zeros(1, dtype=torch.uint8)
    dummy_i32 = torch.zeros(1, dtype=torch.int32)
    dummy_f32 = torch.zeros(1, dtype=torch.float32)
    dummy_bf16 = torch.zeros((5, 6144), dtype=torch.bfloat16)
    dummy_ids = torch.zeros(40, dtype=torch.int32)
    dummy_w = torch.ones(40, dtype=torch.float32)
    dummy_inter = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8)

    def _probe_launch_mac(policy_mac: int) -> int:
        with pytest.raises(_CapturedLaunch) as exc_info:
            _impl._launch_dynamic_flat(
                packed_a_view=dummy_u8,
                packed_a_flat=dummy_u8,
                scale_flat=dummy_u8,
                materialized_intermediate=dummy_inter,
                barrier_count=dummy_i32,
                barrier_epoch=dummy_i32,
                pair_head=dummy_i32,
                producers_done_count=dummy_i32,
                all_work_published=dummy_i32,
                task_head=dummy_i32,
                task_tail=dummy_i32,
                task_ready=dummy_i32,
                task_expert=dummy_i32,
                task_m_tile=dummy_i32,
                task_slice_begin=dummy_i32,
                task_slice_count=dummy_i32,
                task_valid_rows=dummy_i32,
                tile_write_count=dummy_i32,
                row_counts=dummy_i32,
                expert_write_rows=dummy_i32,
                expert_tile_base=dummy_i32,
                input_gs=dummy_f32,
                down_input_scale=dummy_f32,
                token_map=dummy_i32,
                token_weights=dummy_f32,
                w13_fp4=dummy_u8,
                w13_sf=dummy_u8,
                down_fp4=dummy_u8,
                down_sf=dummy_u8,
                sfb_w13_mx=dummy_u8,
                sfb_down_mx=dummy_u8,
                w13_residual=dummy_u8,
                down_residual=dummy_u8,
                w13_rp=dummy_u8,
                w13_sfb_rp=dummy_i32,
                down_rp=dummy_u8,
                down_sfb_rp=dummy_i32,
                w1_alpha=dummy_f32,
                w2_alpha=dummy_f32,
                a=dummy_bf16,
                flat_ids=dummy_ids,
                flat_weights=dummy_w,
                scatter_output=dummy_bf16,
                E=256,
                m=5,
                k=6144,
                n=1024,
                num_topk=8,
                routed_rows=40,
                max_rows=40,
                physical_tiles_capacity=64,
                task_capacity=64,
                topk_ids_are_i32=True,
                fast_math=True,
                activation="silu",
                quant_mode="w4a8_mx",
                w4a8_repacked=True,
                w4a8_n64_repacked=False,
                nvfp4_materialize_intermediate=False,
                csf_inline_scales=False,
                share_input_across_experts=False,
                prequantized_input=False,
                deterministic_output=False,
                swiglu_limit=None,
                swiglu_clamp_after_silu=False,
                swiglu_alpha=1.0,
                swiglu_beta=0.0,
                external_route_plan_requested=False,
                policy_max_active_clusters=policy_mac,
                volatile_launch_state=False,
                planned_tile_m=16,
                planned_direct_routing=False,
                planned_num_tokens=5,
            )
        return exc_info.value.mac_override

    assert _probe_launch_mac(24) == 24
    assert _probe_launch_mac(48) == 48
    assert _probe_launch_mac(-1) == 96


def test_sm120_wide_prefill_lockouts_efficiency_only_and_sm_gated() -> None:
    """SM120 M>=3072 lockouts stay compact on >=128-SM default, lift in audit, and skip <128-SM GCs."""
    for prequant in (False, True):
        for tokens in (3072, 4096):
            q_off = _dsv4f_tp2_query(
                num_tokens=tokens,
                prequantized_input=prequant,
                csf_inline_scales=True,
                autotune_effort="off",
            )
            def_170 = TUNING.default_config(q_off, _SM120_170)
            def_48 = TUNING.default_config(q_off, _SM120_48_GC)
            assert def_170 == def_48
            assert tuple(c for _, c in TUNING.choices(q_off, _SM120_170)) == (def_170,)
            assert tuple(c for _, c in TUNING.choices(q_off, _SM120_48_GC)) == (def_48,)

            q_def = replace(q_off, autotune_effort="default")
            cands_170_def = tuple(c for _, c in TUNING.choices(q_def, _SM120_170))
            assert def_170 in cands_170_def
            assert all(not c.csf_inline_scales for c in cands_170_def)
            if def_170.dynamic_tile_m == 128:
                assert all(
                    c.dynamic_tile_m == 128
                    for c in cands_170_def
                    if c.backend == "dynamic"
                )
            if tokens >= 4096 and def_170.csf_inline_phase2:
                assert all(c.csf_inline_phase2 for c in cands_170_def)
            if prequant:
                assert all(c.route_planner == "triton" for c in cands_170_def)
                assert all(c.max_active_clusters is None for c in cands_170_def)

            q_audit = replace(q_off, autotune_effort="audit")
            cands_170_audit = tuple(c for _, c in TUNING.choices(q_audit, _SM120_170))
            assert def_170 in cands_170_audit
            assert any(c.csf_inline_scales for c in cands_170_audit)
            assert any(not c.csf_inline_phase2 for c in cands_170_audit)
            assert any(
                c.backend == "dynamic" and c.dynamic_tile_m != 128
                for c in cands_170_audit
            )
            if prequant:
                assert any(c.route_planner == "internal" for c in cands_170_audit)
                assert any(c.max_active_clusters is not None for c in cands_170_audit)

            cands_48_def = tuple(c for _, c in TUNING.choices(q_def, _SM120_48_GC))
            assert def_48 in cands_48_def
            assert any(c.csf_inline_scales for c in cands_48_def)
            if tokens >= 4096 and def_48.csf_inline_phase2:
                assert any(not c.csf_inline_phase2 for c in cands_48_def)
            if prequant:
                assert any(c.max_active_clusters is not None for c in cands_48_def)


def test_gpu_dsv4f_tp2_decode_explicit_mac_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SM121 GPU parity for default half-SM MAC and unclamped full-SM MAC override."""
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only DSV4F TP2 decode MAC parity test")

    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    expected_default_mac = (sm_count + 1) // 2
    explicit_mac = sm_count

    num_experts, hidden_size, intermediate_size = 256, 6144, 1024
    num_tokens, top_k = 5, 8
    gen = torch.Generator(device="cpu").manual_seed(12142)

    w13, s13, w2, s2, experts = _prepare_w4a8_experts(
        num_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        activation="silu",
        gen=gen,
        device=device,
    )
    x_bf16 = (torch.randn((num_tokens, hidden_size), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.stack(
        [torch.randperm(num_experts, generator=gen)[:top_k] for _ in range(num_tokens)]
    ).to(device=device, dtype=torch.int32)
    topk_weights = torch.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(device=device, dtype=torch.float32)

    # Pin M16 so repacked non-packed_m32 decode exercises the SM121 half-SM MAC default.
    monkeypatch.setenv("B12X_DYNAMIC_TILE_MN", "16x128")
    capacity = fused_moe.ExecutionCapacity(
        max_tokens=num_tokens, top_k=top_k, input_format="bf16"
    )
    routing = fused_moe.RoutingSpec(deterministic_output=False)
    dev_id = DeviceIdentity("nvidia", (12, 1), sm_count, "SM121")

    decl_def = fused_moe.plan_execution(
        experts=experts, capacity=capacity, routing=routing
    )
    def_cfg = TUNING.default_config(decl_def.query, dev_id)
    assert isinstance(def_cfg, MoeDecodeConfig)
    assert def_cfg.backend == "dynamic"
    assert def_cfg.dynamic_tile_m in {16, 32}
    assert def_cfg.max_active_clusters == expected_default_mac

    decl_full = fused_moe.plan_execution(
        experts=experts,
        capacity=capacity,
        routing=routing,
        override=replace(def_cfg, max_active_clusters=explicit_mac),
    )

    observed_macs: list[int | None] = []
    real_get_dynamic = _impl._get_dynamic_kernel

    def _spy_dynamic_kernel(*args, mac_override=None, **kwargs):
        observed_macs.append(mac_override)
        return real_get_dynamic(*args, mac_override=mac_override, **kwargs)

    monkeypatch.setattr(_impl, "_get_dynamic_kernel", _spy_dynamic_kernel)

    out_def = torch.full(
        (num_tokens, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_full = torch.full(
        (num_tokens, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    box: dict[str, tuple] = {}

    def _bind(tag: str, out: torch.Tensor):
        def _prep(st):
            sc = tuple(
                torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
                for spec in st.scratch.scratch_specs()
            )
            b = st.bind(
                a=x_bf16,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            box[tag] = (st, b, sc)
            return PreparedCall(run=lambda st=st, b=b: st.run(b), owners=sc)

        return _prep

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        sess.prepare(
            (
                decl_def.request(
                    name="default_half_sm", prepare_call=_bind("def", out_def)
                ),
                decl_full.request(
                    name="explicit_full_sm", prepare_call=_bind("full", out_full)
                ),
            )
        )
        sess.freeze()
        assert box["def"][0].config.max_active_clusters == expected_default_mac
        assert box["full"][0].config.max_active_clusters == explicit_mac
        observed_macs.clear()
        box["def"][0].run(box["def"][1])
        box["full"][0].run(box["full"][1])
        torch.cuda.synchronize()

    assert observed_macs == [expected_default_mac, explicit_mac]
    assert torch.isfinite(out_def).all()
    assert torch.isfinite(out_full).all()

    ref = _fp32_w4a8_reference(
        x_bf16, w13, s13, w2, s2, topk_ids, topk_weights, activation="silu"
    )
    cos_def_ref = F.cosine_similarity(
        out_def.float().flatten(), ref.flatten(), dim=0
    ).item()
    cos_full_ref = F.cosine_similarity(
        out_full.float().flatten(), ref.flatten(), dim=0
    ).item()
    cos_def_full = F.cosine_similarity(
        out_def.float().flatten(), out_full.float().flatten(), dim=0
    ).item()
    assert cos_def_ref > 0.995
    assert cos_full_ref > 0.995
    assert cos_def_full > 0.999
