"""Compact W4A8 backend and inline-scale choices are raced, not pruned."""

from dataclasses import replace

import pytest

from b12x.moe.fused_moe._tuning import TUNING
from b12x.preparation import DeviceIdentity, FrozenMapping
from tests.experimental.b12x.preparation.test_precision_choices import _nvfp4_query

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
RTX = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")


def _query(tokens, effort="default", **changes):
    arguments = dict(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=384,
        route_num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        top_k=6,
        num_tokens=tokens,
        routed_rows=tokens * 6,
        csf_inline_scales=True,
        shared_input_scales=False,
        swiglu_limit=10.0,
        autotune_effort=effort,
        controls=FrozenMapping(),
    )
    arguments.update(changes)
    return replace(_nvfp4_query(), **arguments)


def _choices(device, tokens, effort="default"):
    """The production candidate set: every entry has been materialized."""
    plan = TUNING.eligible_plan(_query(tokens, effort), device)
    return {(config.backend, config.csf_inline_scales) for _, config in plan.candidates}


@pytest.mark.parametrize("device", [GB10, RTX])
@pytest.mark.parametrize("effort", ["default", "audit"])
@pytest.mark.parametrize("tokens", [4, 8, 16, 64, 1024, 2048, 4096])
def test_inline_and_expansion_are_both_candidates(device, effort, tokens):
    plan = TUNING.eligible_plan(_query(tokens, effort), device)
    configs = [config for _, config in plan.candidates]
    if device == RTX and tokens >= 3072 and effort != "audit":
        # Wide-M SM120 (>=128-SM) default search prunes full inline CSF in favor
        # of asymmetric Phase-2 inline CSF; audit effort lifts that efficiency
        # predicate so full inline CSF remains explorable.
        assert any(cfg.csf_inline_phase2 for cfg in configs)
        assert all(not cfg.csf_inline_scales for cfg in configs)
    else:
        assert any(cfg.csf_inline_scales for cfg in configs)
        assert any(not cfg.csf_inline_scales for cfg in configs)


@pytest.mark.parametrize("tokens", [4, 8, 16, 64, 256])
def test_micro_and_dynamic_race_below_512_tokens(tokens):
    assert {"micro", "dynamic"} <= {backend for backend, _ in _choices(GB10, tokens)}


@pytest.mark.parametrize("device", [GB10, RTX])
@pytest.mark.parametrize("tokens", [512, 1024, 2048, 4096])
def test_large_prefill_w4a8_guard_prunes_default_and_preserves_audit(device, tokens):
    # W4A8-MX large prefill (num_tokens >= 512) excludes the micro backend and
    # sub-quarter max_active_clusters caps under default effort, while audit
    # effort retains capability-legal micro and full cluster-cap coverage.
    default_configs = [
        config
        for _, config in TUNING.eligible_plan(
            _query(tokens, "default"), device
        ).candidates
    ]
    assert default_configs
    assert all(config.backend != "micro" for config in default_configs)
    top_cap = device.sm_count
    assert all(
        config.max_active_clusters is None or 4 * config.max_active_clusters >= top_cap
        for config in default_configs
    )

    audit_plan = TUNING.eligible_plan(_query(tokens, "audit"), device)
    audit_configs = [config for _, config in audit_plan.candidates]
    audit_micro = [config for config in audit_configs if config.backend == "micro"]
    assert audit_micro
    assert any(
        config.max_active_clusters is not None
        and 4 * config.max_active_clusters < top_cap
        for config in audit_configs
    )
    # Direct compact FC2 uses grid.z = tokens * ceil(hidden / 128). Past the
    # uncapped 65535 grid limit, capped micro survives in audit search and
    # TUNING.lower() accepts it cleanly.
    if tokens >= 2048:
        assert all(config.max_active_clusters is not None for config in audit_micro)
    micro_payload = FrozenMapping(audit_micro[0].to_dict())
    assert (
        TUNING.lower(_query(tokens, "audit"), device, micro_payload) == audit_micro[0]
    )


def test_off_effort_selects_m128_inline_or_phase2_by_density():
    # On SM121, M >= 1024 compact-N64 silu promotes to M128 and keeps full
    # inline CSF while routed_rows <= 128 * num_experts (E=384, k=6, M=3072 ->
    # r/e=48). Above 128 rows/expert at M >= 3072 (E=128, k=8, M=3072 ->
    # r/e=192), it enables phase-2 inline CSF. SM120 keeps M >= 3072 full-inline
    # suppression with phase-2 inline CSF.
    gb10_inline = TUNING.configure(
        _query(3072, "off"), device=GB10, search=False
    ).default
    assert gb10_inline.dynamic_tile_m == 128
    assert gb10_inline.csf_inline_scales is True
    assert gb10_inline.csf_inline_phase2 is False

    gb10_high_re = TUNING.configure(
        _query(
            3072,
            "off",
            num_experts=128,
            route_num_experts=128,
            top_k=8,
            routed_rows=3072 * 8,
        ),
        device=GB10,
        search=False,
    ).default
    assert gb10_high_re.dynamic_tile_m == 128
    assert gb10_high_re.csf_inline_scales is False
    assert gb10_high_re.csf_inline_phase2 is True

    rtx_suppressed = TUNING.configure(
        _query(3072, "off"), device=RTX, search=False
    ).default
    assert rtx_suppressed.csf_inline_scales is False
    assert rtx_suppressed.csf_inline_phase2 is True


def test_gb10_launch_ladder_includes_quarter_sm_clusters():
    configs = [
        config
        for _, config in TUNING.eligible_plan(_query(16), GB10).candidates
        if config.backend == "micro"
    ]
    assert 12 in {config.max_active_clusters for config in configs}


@pytest.mark.parametrize("tokens", [3072, 4096, 6144])
@pytest.mark.parametrize("prequant", [False, True])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm120_prefill_lockouts_preserve_default_and_candidates(
    tokens, prequant, effort
):
    """SM120 wide-M prefill lockouts never exclude default_config or empty the space."""
    q = _query(
        tokens,
        effort=effort,
        prequantized_input=prequant,
        weight_layouts=("qmma_repacked",),
    )
    for dev in (RTX, GB10):
        default_cfg = TUNING.default_config(q, dev)
        plan = TUNING.eligible_plan(q, dev)
        assert plan.candidates, (
            f"empty candidate space for tokens={tokens}, prequant={prequant}, dev={dev}"
        )
        configured = TUNING.configure(q, device=dev, search=False)
        assert configured.default == default_cfg
    if prequant and tokens >= 4096:
        rtx_default = TUNING.default_config(q, RTX)
        assert rtx_default.route_planner == "triton"
        assert rtx_default.csf_inline_phase2 is True
        assert rtx_default.dynamic_tile_m == 128


@pytest.mark.parametrize(
    "tokens,changes",
    [
        (
            3072,
            {"prequantized_input": True, "num_experts": 512, "route_num_experts": 512},
        ),
        (
            4096,
            {"prequantized_input": True, "num_experts": 640, "route_num_experts": 640},
        ),
        (4096, {"prequantized_input": True, "deterministic_output": True}),
        (22000, {"prequantized_input": True}),  # routed_rows=132000 > 131072
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_work_source": "ready_queue"}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_tile_mn": (128, 64)}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_w4a8_materialized": False}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "controls": FrozenMapping({"dynamic_w4a8_repacked": False}),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "intermediate_size": 768,
                "weight_layouts": ("fused",),
            },
        ),
        (
            4096,
            {
                "prequantized_input": True,
                "intermediate_size": 768,
                "source_format": "trellismx",
            },
        ),
    ],
)
@pytest.mark.parametrize("effort", ["off", "audit"])
def test_sm120_prefill_lockouts_ineligible_controls_stay_valid(tokens, changes, effort):
    """Ineligible controls/geometries at M>=3072 never raise or produce empty spaces."""
    base_changes = dict(
        weight_layouts=("qmma_repacked",),
        routed_rows=tokens * 6,
    )
    base_changes.update(changes)
    q = _query(tokens, effort=effort, **base_changes)
    default_cfg = TUNING.default_config(q, RTX)
    plan = TUNING.eligible_plan(q, RTX)
    assert plan.candidates
    configured = TUNING.configure(q, device=RTX, search=False)
    assert configured.default == default_cfg


def test_w4a8_control_enabled_respects_recorded_none(monkeypatch):
    """Recorded None in query.controls must return default instead of re-reading ambient env."""
    from b12x.moe.fused_moe._tuning import _w4a8_control_enabled

    q = _query(
        4096,
        controls=FrozenMapping(
            {
                "dynamic_w4a8_repacked": None,
                "dynamic_w4a8_share_input": None,
                "dynamic_w4a8_materialized": None,
            }
        ),
    )
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_REPACKED", "0")
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_SHARE_INPUT", "0")
    monkeypatch.setenv("B12X_DYNAMIC_W4A8_MATERIALIZED", "0")
    assert (
        _w4a8_control_enabled(
            q, "dynamic_w4a8_repacked", "B12X_DYNAMIC_W4A8_REPACKED", default=True
        )
        is True
    )
    assert (
        _w4a8_control_enabled(
            q, "dynamic_w4a8_share_input", "B12X_DYNAMIC_W4A8_SHARE_INPUT", default=True
        )
        is True
    )
    assert (
        _w4a8_control_enabled(
            q,
            "dynamic_w4a8_materialized",
            "B12X_DYNAMIC_W4A8_MATERIALIZED",
            default=True,
        )
        is True
    )


def test_pre_phase2_event_registry_and_token_outer_proxy_guards(monkeypatch):
    """Verify _PRE_PHASE2_EVENTS cleanup APIs and TokenOuterBinding/compile guards in api.run."""
    from types import SimpleNamespace
    import torch
    from b12x.moe import fused_moe
    from b12x.moe.fused_moe import _binding_ops, api
    from b12x.moe.fused_moe._token_outer import TokenOuterBinding

    _binding_ops.clear_pre_phase2_events()
    ev = object()
    with pytest.raises(ValueError, match="non-zero"):
        fused_moe.register_pre_phase2_event(0, ev)
    assert fused_moe.pop_pre_phase2_event(0) is None
    assert fused_moe.unregister_pre_phase2_event(0) is None

    fused_moe.register_pre_phase2_event(7, ev)
    assert fused_moe.unregister_pre_phase2_event(7) is ev
    assert fused_moe.pop_pre_phase2_event(7) is None

    with fused_moe.pre_phase2_event_scope(9, ev) as slot:
        assert slot == 9
        assert 9 in _binding_ops._PRE_PHASE2_EVENTS
    assert 9 not in _binding_ops._PRE_PHASE2_EVENTS

    fused_moe.register_pre_phase2_event(11, ev)
    fused_moe.clear_pre_phase2_events()
    assert not _binding_ops._PRE_PHASE2_EVENTS

    # Under torch.compile/proxy mode, TokenOuterBinding must not raise AttributeError
    # on missing skip_zero_scatter/pre_phase2_stream/skip_w1_csf_decode, and
    # pre_phase2_event must raise ValueError instead of being dropped silently.
    captured = {}

    def _fake_prepared_moe_out(*args):
        captured["args"] = args

    fake_plan = SimpleNamespace(_handle=123)
    tok_binding = TokenOuterBinding(
        state=SimpleNamespace(),
        a=torch.zeros((2, 16)),
        topk_weights=torch.zeros((2, 2)),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        output=torch.zeros((2, 16)),
        views={},
        plan=fake_plan,
        compiler_scratch=torch.zeros((16,), dtype=torch.uint8),
    )
    monkeypatch.setattr(api, "require_prepared", lambda *a, **k: None)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(_binding_ops, "scale_buffers", lambda _b: ([], []))
    monkeypatch.setattr(_binding_ops, "prepared_moe_out", _fake_prepared_moe_out)

    with pytest.raises(ValueError, match="pre_phase2_event"):
        api.run(binding=tok_binding, pre_phase2_event=ev)

    out = api.run(binding=tok_binding)
    assert out is tok_binding.output
    assert captured["args"][-4:] == (False, 0, 0, False)


def test_round2_contract_parity_and_guards():
    """Verify Round-2 contract parity across P8, token-outer, dynamic activations, and FusedRouterTopK."""
    import inspect
    from types import MappingProxyType
    import torch

    from b12x.moe import _fused_router_topk
    from b12x.moe._shared.kernels.geglu import MoEDynamicKernelGeglu
    from b12x.moe._shared.kernels.relu2 import MoEDynamicKernelRelu2
    from b12x.moe._shared.kernels.silu import MoEDynamicKernelSwiGLUOAI
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE
    from b12x.moe.fused_moe._token_outer import (
        State as _TokenOuterState,
        TokenOuterBinding,
    )
    from b12x.moe.fused_moe.trellismx_p8 import (
        _TrellisMxP8CapacityState,
        _TrellisMxP8State,
    )

    # 1. Dead write_logits parameter removed from FusedRouterTopK.
    assert (
        "write_logits"
        not in inspect.signature(
            _fused_router_topk.FusedRouterTopKKernel.__init__
        ).parameters
    )
    assert (
        "write_logits"
        not in inspect.signature(
            _fused_router_topk.compile_fused_router_topk
        ).parameters
    )

    # 2. All non-SiLU/SiTU dynamic activation subclasses accept skip_zero_scatter & split_phase_launch.
    for cls in (
        MoEDynamicKernelGeglu,
        MoEDynamicKernelRelu2,
        MoEDynamicKernelSwiGLUOAI,
    ):
        params = inspect.signature(cls.__init__).parameters
        assert "skip_zero_scatter" in params, cls.__name__
        assert "split_phase_launch" in params, cls.__name__

    # 3. P8 & token-outer states forward pre_phase2_event and expose uses_asym_csf_phase2 -> False.
    seen = []

    class _FakeBinding:
        def run(self, *, pre_phase2_event=None):
            seen.append(pre_phase2_event)
            return "ok"

    ev = object()
    p8_state = object.__new__(_TrellisMxP8State)
    object.__setattr__(p8_state, "max_tokens", 16)
    assert p8_state.uses_asym_csf_phase2(num_tokens=4) is False
    with pytest.raises(ValueError, match="capacity"):
        p8_state.uses_asym_csf_phase2(num_tokens=32)
    assert p8_state.run(_FakeBinding(), pre_phase2_event=ev) == "ok"

    p8_cap = _TrellisMxP8CapacityState(variants=MappingProxyType({16: p8_state}))
    assert p8_cap.run(_FakeBinding(), pre_phase2_event=ev) == "ok"

    tok_state = object.__new__(_TokenOuterState)
    assert tok_state.uses_asym_csf_phase2(num_tokens=4) is False
    assert tok_state.run(_FakeBinding(), pre_phase2_event=ev) == "ok"
    assert "pre_phase2_event" in inspect.signature(TokenOuterBinding.run).parameters
    assert seen == [ev, ev, ev]

    # 4. P8 rejects skip_zero_scatter=True when deterministic_output=True and full_coupled=False.
    fake_p8 = object.__new__(P8NativeTPMoE)
    fake_p8.device = torch.device("cpu")
    fake_p8.topk = 2
    fake_p8.hidden = 16
    fake_p8.full_coupled = False
    fake_p8.deterministic_output = True
    x = torch.zeros((1, 16), dtype=torch.bfloat16)
    w = torch.zeros((1, 2), dtype=torch.float32)
    ids = torch.zeros((1, 2), dtype=torch.int32)
    out_t = torch.zeros((1, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="skip_zero_scatter"):
        P8NativeTPMoE.__call__(
            fake_p8,
            x,
            w,
            ids,
            out=out_t,
            scratch=torch.zeros((64,), dtype=torch.uint8),
            skip_zero_scatter=True,
        )


def test_round3_fused_router_fences_split_csf_and_token_outer_event(monkeypatch):
    """Verify Round-3 fixes: FusedRouterTopK GPU fences/exact scores, split-plane CSF guards, and TokenOuter pre_phase2_event."""
    import inspect
    from types import MappingProxyType, SimpleNamespace
    import torch

    from b12x._lib.quant import csf_routing, nvfp4_csf
    from b12x.moe import _fused_router_topk
    from b12x.moe.fused_moe import _binding_ops, _impl, api
    from b12x.moe.fused_moe._token_outer import TokenOuterBinding

    # 1. FusedRouterTopK emits GPU-scope acquire/release fences at all arrival barriers
    #    plus winning-CTA consumer entry points, uses exact routing.py score math,
    #    bumps compile spec to v10 (a32/a16), and aligns bias_align with vec4_e (logits_align == 16).
    k_src = inspect.getsource(_fused_router_topk.FusedRouterTopKKernel)
    assert k_src.count("_fence_acq_rel_gpu()") >= 5
    assert "fastmath=True" not in k_src
    assert "cute.math.log1p(" in k_src
    assert "div_rn_f32(" in k_src
    comp_src = inspect.getsource(_fused_router_topk._compile_fused_router_topk_cached)
    assert '"moe.fused_router_topk", 10, (key, "a32")' in comp_src
    assert '"moe.fused_router_topk", 10, (key, "a16")' in comp_src
    assert "logits_align == 16" in comp_src
    assert "optionally writes" not in (_fused_router_topk.__doc__ or "")

    # 2. Nvfp4CsfDecoder.prepare populates plane1_programs; decode/decode_all fail closed
    #    when split-plane programs are missing; expand_w1_scales accepts optional plan.
    monkeypatch.setattr(csf_routing, "compile_csf_active_experts", lambda *a, **k: "r")
    monkeypatch.setattr(
        nvfp4_csf,
        "compile_nvfp4_csf_pair",
        lambda *a, **k: ("prog", k.get("plane_select", 0), k.get("mapped", False)),
    )
    monkeypatch.setattr(nvfp4_csf, "_matches_scale_output", lambda plane, out: True)
    dev = torch.device("cpu")
    plane = SimpleNamespace(
        num_experts=8,
        fixed=torch.empty(1, dtype=torch.uint8, device=dev),
        geometry=(8, 64, 64, 4, 1, 1, 16),
        validate=lambda: None,
    )
    out13 = torch.empty(8 * 64 * 64, dtype=torch.uint8, device=dev)
    out2 = torch.empty(8 * 64 * 64, dtype=torch.uint8, device=dev)
    prepared_dec = nvfp4_csf.Nvfp4CsfDecoder.prepare(plane, plane, out13, out2)
    assert prepared_dec.plane1_programs == (("prog", 1, False), ("prog", 1, False))

    unprepared_dec = nvfp4_csf.Nvfp4CsfDecoder(
        plane,
        plane,
        ("p0", "p0_64"),
        ("r0", "r0_64"),
        torch.zeros(8, dtype=torch.int32),
    )
    ids = torch.zeros(4, dtype=torch.int32)
    emap = torch.arange(8, dtype=torch.int32)
    with pytest.raises(ValueError, match="plane1_programs"):
        unprepared_dec.decode_all(out13, out2, plane_select=1)
    with pytest.raises(ValueError, match="plane2_programs"):
        unprepared_dec.decode_all(out13, out2, plane_select=2)
    with pytest.raises(ValueError, match="plane1_programs"):
        unprepared_dec.decode(ids, out13, out2, plane_select=1)
    with pytest.raises(ValueError, match="plane2_programs"):
        unprepared_dec.decode(ids, out13, out2, plane_select=2)
    with pytest.raises(ValueError, match="mapped_plane1_programs"):
        unprepared_dec.decode(ids, out13, out2, expert_map=emap, plane_select=1)
    with pytest.raises(ValueError, match="mapped_plane2_programs"):
        unprepared_dec.decode(ids, out13, out2, expert_map=emap, plane_select=2)

    # expand_w1_scales(experts, plan=plan) prefers the plan's execution_experts decoder.
    used_decoders = []

    class _MockDecoder:
        def __init__(self, tag, plane1_programs):
            self.tag = tag
            self.plane1_programs = plane1_programs

        def decode_all(self, w1, w2, *, plane_select=0):
            used_decoders.append((self.tag, plane_select))

    default_dec = _MockDecoder("default", None)
    plan_dec = _MockDecoder("plan", ("p1", "p1_64"))
    fake_experts = SimpleNamespace(
        device=dev,
        _impl=SimpleNamespace(
            nvfp4_csf=default_dec, w1_blockscale=out13, w2_blockscale=out2
        ),
    )
    fake_state = SimpleNamespace(
        variants=MappingProxyType(
            {16: SimpleNamespace(execution_experts=SimpleNamespace(nvfp4_csf=plan_dec))}
        )
    )
    from contextlib import nullcontext

    monkeypatch.setattr(api, "require_prepared", lambda *a, **k: fake_state)
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())
    assert api.expand_w1_scales(fake_experts, plan=object()) is True
    assert used_decoders == [("plan", 1)]

    # TPMoEScratchPlan.bind must NOT bypass plane2_programs check when share_csf_sfb /
    # _binding_supports_split_csf_sfb is True.
    bind_src = inspect.getsource(_impl.TPMoEScratchPlan.bind)
    assert (
        "_binding_supports_split_csf_sfb(bound, ignore_scales_expanded=True)"
        not in bind_src
    )
    assert "mapped_plane2_programs" in bind_src

    # 3. Eager api.run(TokenOuterBinding, pre_phase2_event=ev) forwards event to binding.run
    #    instead of waiting before Phase 1; custom-op path forwards event to state.run.
    ev = object()
    run_events = []

    class _TrackedTokenOuterBinding(TokenOuterBinding):
        def run(self, *, pre_phase2_event=None):
            run_events.append(pre_phase2_event)
            return self.output

    tok_binding = _TrackedTokenOuterBinding(
        state=SimpleNamespace(),
        a=torch.zeros((2, 16)),
        topk_weights=torch.zeros((2, 2)),
        topk_ids=torch.zeros((2, 2), dtype=torch.int32),
        output=torch.zeros((2, 16)),
        views={},
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    out = api.run(binding=tok_binding, pre_phase2_event=ev)
    assert out is tok_binding.output
    assert run_events == [ev]

    op_events = {"bind": [], "run": []}

    class _FakeOpState:
        def bind(self, **kwargs):
            op_events["bind"].append(kwargs.get("pre_phase2_event"))
            return SimpleNamespace(tag="bound")

        def run(self, binding, *, pre_phase2_event=None):
            op_events["run"].append(pre_phase2_event)

    _binding_ops.clear_pre_phase2_events()
    _binding_ops.register_pre_phase2_event(13, ev)
    monkeypatch.setattr(_binding_ops, "plan_from_handle", lambda _h: object())
    monkeypatch.setattr(
        _binding_ops, "require_prepared", lambda *a, **k: _FakeOpState()
    )
    monkeypatch.setattr(_binding_ops, "_weight_views_cache", lambda *a, **k: None)
    monkeypatch.setattr(_binding_ops, "_bind_scale_buffers", lambda b, _s: b)
    _binding_ops.prepared_moe_out(
        torch.zeros((2, 16)),
        torch.zeros((2, 2)),
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros((2, 16)),
        torch.zeros((16,), dtype=torch.uint8),
        [],
        [],
        1,
        False,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        False,
        0,
        13,
        False,
    )
    assert op_events == {"bind": [ev], "run": [ev]}
    assert _binding_ops._NO_PRE_PHASE2_EVENT_SLOT == 0
    assert not hasattr(_binding_ops, "_scale_templates")


@pytest.mark.parametrize("tokens", [3072, 4096, 8192, 16384])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm120_compact_n64_bf16_csf_prefill_defaults_to_m128(tokens, effort):
    """SM120 BF16 compact-N64 CSF prefill promotes default_config to M128."""
    q = _query(
        tokens,
        effort=effort,
        prequantized_input=False,
        weight_layouts=("qmma_repacked",),
    )
    cfg = TUNING.default_config(q, RTX)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    assert cfg.csf_inline_scales is False
    assert cfg.csf_inline_phase2 is True
    configured = TUNING.configure(q, device=RTX, search=False)
    assert configured.default == cfg
    plan = TUNING.eligible_plan(q, RTX)
    assert plan.candidates
    candidate_tiles = {c.dynamic_tile_m for _, c in plan.candidates}
    assert 128 in candidate_tiles
    if effort == "default":
        assert candidate_tiles == {128}
    elif effort == "audit":
        assert {16, 64, 128}.issubset(candidate_tiles)


@pytest.mark.parametrize("tokens", [2048, 4096])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_sm120_compact_n64_bf16_non_csf_prefill_defaults_to_m128(tokens, effort):
    """SM120 BF16 non-CSF compact-N64 prefill promotes to M128 at >= 2048 tokens and >= 32 r/e."""
    q = _query(
        tokens,
        effort=effort,
        prequantized_input=False,
        csf_inline_scales=False,
        weight_layouts=("qmma_repacked",),
    )
    cfg = TUNING.default_config(q, RTX)
    assert cfg.backend == "dynamic"
    assert cfg.dynamic_tile_m == 128
    assert cfg.dynamic_route_mode == "grouped"
    configured = TUNING.configure(q, device=RTX, search=False)
    assert configured.default == cfg
    plan = TUNING.eligible_plan(q, RTX)
    assert plan.candidates
    candidate_tiles = {c.dynamic_tile_m for _, c in plan.candidates}
    assert 128 in candidate_tiles
    if effort in ("default", "audit"):
        assert {16, 64, 128}.issubset(candidate_tiles)


def test_sm120_compact_n64_bf16_preserves_m16_below_threshold_and_for_exclusions():
    """SM120 BF16 compact-N64 keeps M16 below token/occupancy gates and on active exclusions."""
    # Below token floor (M=1024, r/e=16) and below CSF inline suppression floor (M=2048 CSF).
    assert TUNING.default_config(_query(1024, effort="off"), RTX).dynamic_tile_m == 16
    assert (
        TUNING.default_config(
            _query(2048, effort="off", csf_inline_scales=True), RTX
        ).dynamic_tile_m
        == 16
    )
    # Below 32 rows/expert occupancy (E=640, top_k=6, M=3072 -> r/e=28.8 < 32).
    q_sparse = _query(
        3072,
        effort="off",
        num_experts=640,
        route_num_experts=640,
    )
    assert TUNING.default_config(q_sparse, RTX).dynamic_tile_m == 16
    # Compact-N64 forces materialization and shared input, so those inert knobs stay on M128.
    q_nomat = _query(
        4096,
        effort="off",
        controls=FrozenMapping({"dynamic_w4a8_materialized": False}),
    )
    assert TUNING.default_config(q_nomat, RTX).dynamic_tile_m == 128
    q_noshare = _query(
        4096,
        effort="off",
        controls=FrozenMapping({"dynamic_w4a8_share_input": False}),
    )
    assert TUNING.default_config(q_noshare, RTX).dynamic_tile_m == 128
    # Active exclusions (repacked=False, ready_queue work source, input-weighted routing) keep M16.
    q_norepack = _query(
        4096,
        effort="off",
        controls=FrozenMapping({"dynamic_w4a8_repacked": False}),
    )
    assert TUNING.default_config(q_norepack, RTX).dynamic_tile_m == 16
    q_rq = _query(
        4096,
        effort="off",
        controls=FrozenMapping({"dynamic_work_source": "ready_queue"}),
    )
    assert TUNING.default_config(q_rq, RTX).dynamic_tile_m == 16
    q_arw = _query(4096, effort="off", apply_router_weight_on_input=True)
    assert TUNING.default_config(q_arw, RTX).dynamic_tile_m == 16
