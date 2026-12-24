"""Opt-in A4 prefill over W4A16 packed weights.

Gates the NVFP4-activation prefill pipeline (route pack 128 -> quantize ->
A4 FC1 -> A4 FC2 -> FP32-weighted top-k sum) against a float64 torch emulation
of the same quantization contract, for one activation plane (NVFP4) and two
planes (NVFP4 value + NVFP4 residual). Checks explicit per-call precision
selection, calibrated-scale requirements, and graph replay across live token
counts with the same compiled callables.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from ..conftest import require_b12x

E, H, I, TOPK = 8, 512, 256, 2

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e2m1_table(device):
    mags = torch.tensor(_E2M1, device=device)
    return torch.cat((mags, -mags))


def _dequant_weight(codes_u8, scale_e4m3, gscale):
    table = _e2m1_table(codes_u8.device)
    lo = table[(codes_u8 & 0xF).long()]
    hi = table[(codes_u8 >> 4).long()]
    w = torch.stack((lo, hi), dim=-1).reshape(codes_u8.shape[0], -1).double()
    return w * scale_e4m3.double().repeat_interleave(16, dim=1) * float(gscale)


def _e2m1_round(v):
    grid = torch.tensor(_E2M1, device=v.device, dtype=v.dtype)
    mids = torch.tensor(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), device=v.device, dtype=v.dtype
    )
    mag = v.abs()
    idx = torch.bucketize(mag, mids)
    tie = (idx < 7) & (mag == mids[idx.clamp(max=6)])
    idx = torch.where(tie & (idx % 2 == 1), idx + 1, idx)
    return torch.sign(v) * grid[idx]


def _nvfp4_qdq(x, gs):
    """quantize_block_fp4 semantics per 16 values along the last dim."""
    xb = x.float().reshape(-1, 16)
    gsb = gs.float().reshape(-1, 1)
    if gsb.shape[0] != 1:
        gsb = gsb.repeat_interleave(xb.shape[0] // gsb.shape[0], dim=0)
    amax = xb.abs().amax(dim=1, keepdim=True)
    sf = (amax * gsb / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    vs = sf / gsb
    q = torch.where(
        vs > 0,
        _e2m1_round(xb / torch.where(vs > 0, vs, torch.ones_like(vs))),
        torch.zeros_like(xb),
    )
    return (q * vs).reshape(x.shape)


def _qdq(x, gs, terms):
    q1 = _nvfp4_qdq(x, gs)
    if terms == 1:
        return q1
    return q1 + _nvfp4_qdq(x.float() - q1, gs)


def _make_case(seed, intermediate_size=I, hidden_size=H, num_experts=E, top_k=TOPK):
    import numpy as np

    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.kernels.w4a16.host import unswizzle_expert_scales

    E, H, I = num_experts, hidden_size, intermediate_size
    dev = torch.device("cuda")
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    w13 = torch.randint(
        0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev, generator=gen
    )
    w2 = torch.randint(
        0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev, generator=gen
    )

    def scales(rows, cols):
        base = rng.integers(0x28, 0x48, size=(E, rows, 1))
        raw = (base + rng.integers(0, 14, size=(E, rows, cols))).astype(np.uint8)
        return torch.from_numpy(raw).to(dev).view(torch.float8_e4m3fn)

    s13, s2 = scales(2 * I, H // 16), scales(H, I // 16)
    g13 = (torch.rand(E, device=dev, generator=gen) * 0.5 + 0.75) * 0.02
    g2 = (torch.rand(E, device=dev, generator=gen) * 0.5 + 0.75) * 0.02
    return dict(
        top_k=top_k,
        w13=w13,
        w2=w2,
        s13=s13,
        s2=s2,
        g13=g13,
        g2=g2,
        s13_log=unswizzle_expert_scales(s13, rows=2 * I, cols=H),
        s2_log=unswizzle_expert_scales(s2, rows=H, cols=I),
        plan=moe.plan_weights(
            source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
            activation=moe.ActivationSpec(
                mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
        ),
    )


def _env(monkeypatch, enabled, terms):
    # Plan-time options: preparation may run lazily at the first bind, so they
    # stay set for the whole test.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", str(int(enabled)))
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_TERMS", str(terms))


def _prepare(case, a1g, a2g, *, csf=False):
    from b12x.moe import fused_moe as moe

    H = case["plan"].geometry.hidden_size
    I = case["plan"].geometry.intermediate_size

    weights = moe.PackedWeights(
        w13=case["w13"].clone(),
        w2=case["w2"].clone(),
        w13_block_scales=case["s13"].clone(),
        w2_block_scales=case["s2"].clone(),
        w13_global_scales=case["g13"],
        w2_global_scales=case["g2"],
        input_scale=a1g,
        intermediate_scale=a2g,
        immutable_input_scales=True,
    )
    if csf:
        from .test_nvfp4_csf import compress_fixture

        weights = moe.Nvfp4CsfWeights(
            packed=replace(
                weights,
                w13_block_scales=torch.empty_like(case["s13"]),
                w2_block_scales=torch.empty_like(case["s2"]),
            ),
            w13_scales=compress_fixture(case["s13"], 2 * I, H // 16),
            w2_scales=compress_fixture(case["s2"], H, I // 16),
        )
    return moe.prepare_weights(plan=case["plan"], weights=weights)


def _plan(experts, tokens, top_k=TOPK):
    from b12x.moe import fused_moe as moe

    return moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": True},
    )


def _bind(xp, x, ids, wts, out, scratch, **kwargs):
    from b12x.moe import fused_moe as moe

    return moe.bind(
        xp,
        a=x,
        topk_ids=ids,
        topk_weights=wts,
        output=out,
        scratch=scratch,
        input_scales_static=True,
        **kwargs,
    )


@pytest.mark.parametrize("tokens", (128, 4096))
@pytest.mark.parametrize("explicit", (False, True))
@pytest.mark.parametrize("ids_dtype", (torch.int32, torch.int64))
def test_declared_csf_precision_replays_after_scale_scratch_poisoning(
    tokens, explicit, ids_dtype, monkeypatch, tmp_path
):
    device = require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall

    _env(monkeypatch, True, 1)
    case = _make_case(16)
    if explicit:
        case["plan"] = moe.plan_weights(
            source=case["plan"].source,
            activation=replace(case["plan"].activation, a4_prefill=True),
            geometry=case["plan"].geometry,
        )
        for name in (
            "B12X_W4A16_A4_PREFILL",
            "B12X_W4A16_A4_PREFILL_TERMS",
            "B12X_W4A16_A4_PREFILL_WARPS",
        ):
            monkeypatch.setenv(name, "invalid")
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=True)
    x, ids, wts = _inputs(tokens, 24)
    ids = ids.to(ids_dtype)
    graphs, outputs, plans, bindings = {}, {}, {}, {}

    def prepare(state):
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in state.scratch.scratch_specs()
        )
        output = torch.empty_like(x)
        binding = state.bind(
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=output,
            scratch=scratch,
            input_scales_static=True,
        )
        return PreparedCall(
            run=lambda: state.run(binding),
            output=output,
            owners=(scratch, binding),
        )

    for name, a4, inline in (
        ("a16_inline", False, True),
        ("a16_expansion", False, False),
        ("a4", True, False),
    ):
        plan = moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=TOPK),
            invocation={"a4_prefill": a4, "fast_math": False},
            routing=moe.RoutingSpec(deterministic_output=True),
            override=MoeDecodeConfig(
                backend="w4a16",
                route_planner="internal",
                max_active_clusters=None,
                w4a16_route_mode="packed",
                csf_inline_scales=inline,
            ),
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=1, cache_dir=tmp_path
        ) as session:
            session.prepare((plan.request(name=name, prepare_call=prepare),))
            call = prepare(plan.prepared.state)
            binding = call.owners[1]
            assert (binding.a4_prefill_launches is not None) == a4
            assert moe.uses_expanded_nvfp4_scales(
                plan, num_tokens=tokens, a4_prefill=a4
            ) == (not inline)
            with pytest.raises(ValueError, match="prepared numerical contract"):
                plan.prepared.state.bind(a4_prefill=not a4)
        call.run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call.run()
        graphs[name], outputs[name] = graph, call.output
        plans[name], bindings[name] = plan, call

    expected_a4 = _emulate(case, x, ids, wts, a1g, a2g, 1)
    for _ in range(3):
        for name in ("a4", "a16_inline", "a16_expansion", "a16_inline"):
            experts._impl.w1_blockscale.zero_()
            experts._impl.w2_blockscale.zero_()
            graphs[name].replay()
        torch.cuda.synchronize()
        if tokens == 128:
            torch.testing.assert_close(
                outputs["a16_inline"], outputs["a16_expansion"], rtol=0, atol=0
            )
        else:
            # At 4096 rows, repeated runs of either W4A16 graph on this
            # fixture vary by up to 0.0625 max-abs and 5.5e-5 RMSE. Bound
            # cross-mode error at the same BF16 step and twice that RMSE.
            delta = outputs["a16_inline"].float() - outputs["a16_expansion"].float()
            assert delta.abs().max().item() <= 0.0625
            assert delta.square().mean().sqrt().item() <= 1.1e-4
        relative = (
            (outputs["a4"].double() - expected_a4).norm() / expected_a4.norm()
        ).item()
        assert relative < 4e-3, relative
    for graph in graphs.values():
        graph.reset()


def _emulate(case, x, ids, wts, a1g, a2g, terms):
    H = x.shape[-1]
    TOPK = ids.shape[-1]
    I = case["plan"].geometry.intermediate_size
    tokens = x.shape[0]
    flat = ids.flatten().long()
    xq = _qdq(x.float(), a1g.amin().reshape(1), terms).double()
    y = torch.zeros(tokens * TOPK, H, device=x.device, dtype=torch.float64)
    for e in torch.unique(flat).tolist():
        r = (flat == e).nonzero().flatten()
        w13 = _dequant_weight(case["w13"][e], case["s13_log"][e], case["g13"][e])
        gate = (xq[r // TOPK] @ w13[I:].T).float().to(torch.bfloat16).float()
        up = (xq[r // TOPK] @ w13[:I].T).float().to(torch.bfloat16).float()
        limit = case["plan"].activation.swiglu_limit
        after_silu = case["plan"].activation.swiglu_clamp_after_silu
        if limit is not None:
            if not after_silu:
                gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        silu = gate * torch.sigmoid(gate)
        if limit is not None and after_silu:
            silu = silu.clamp(max=limit)
        silu = silu.to(torch.bfloat16).float()
        act = (silu * up.to(torch.bfloat16).float()).to(torch.bfloat16).float()
        act = _qdq(act, a2g[e].reshape(1), terms).double()
        w2 = _dequant_weight(case["w2"][e], case["s2_log"][e], case["g2"][e])
        y[r] = (act @ w2.T).float().to(torch.bfloat16).double()
    return (y.view(tokens, TOPK, H) * wts.double().view(tokens, TOPK, 1)).sum(dim=1)


def _inputs(tokens, seed, hidden_size=H, num_experts=E, top_k=TOPK):
    E, H, TOPK = num_experts, hidden_size, top_k
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(tokens, H, device=dev, generator=gen) * 0.5).to(torch.bfloat16)
    ids = torch.argsort(torch.rand(tokens, E, device=dev, generator=gen), dim=1)[
        :, :TOPK
    ]
    ids = ids.to(torch.int32).contiguous()
    wts = torch.softmax(
        torch.randn(tokens, TOPK, device=dev, generator=gen), dim=-1
    ).float()
    return x, ids, wts.contiguous()


def _scales(case):
    """Calibration-like global scales: 448 * 6 / amax with headroom. Odd factors
    keep the synthetic data off exact E2M1 midpoints."""
    H = case["plan"].geometry.hidden_size
    E = case["plan"].geometry.num_experts
    TOPK = case["top_k"]
    I = case["plan"].geometry.intermediate_size
    dev = torch.device("cuda")
    x, ids, _ = _inputs(64, 999, H, E, TOPK)
    flat = ids.flatten().long()
    amax = 0.0
    for e in torch.unique(flat).tolist():
        r = (flat == e).nonzero().flatten()
        w13 = _dequant_weight(case["w13"][e], case["s13_log"][e], case["g13"][e])
        gate = x[r // TOPK].double() @ w13[I:].T
        up = x[r // TOPK].double() @ w13[:I].T
        amax = max(amax, float((gate * torch.sigmoid(gate) * up).abs().max()))
    a1g = torch.full((E,), 448.0 * 6.0 / 2.75 * 1.0123457, device=dev)
    a2g = torch.full((E,), 448.0 * 6.0 / (1.5 * amax) * 0.9876543, device=dev)
    return a1g, a2g


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("terms,explicit", [(1, False), (2, False), (1, True)])
@pytest.mark.parametrize(
    "hidden_size,intermediate_size,num_experts,top_k,swiglu_limit,after_silu",
    [
        (512, 256, 8, 2, None, False),
        (512, 256, 8, 2, 2.03, False),
        (512, 256, 8, 2, 10.0, False),
        (512, 320, 8, 2, None, False),
        (2560, 320, 16, 10, None, False),
        (2560, 640, 512, 10, None, False),
        (512, 256, 8, 2, 0.5, True),
    ],
)
def test_a4_prefill_matches_float64_emulation(
    terms,
    explicit,
    hidden_size,
    intermediate_size,
    num_experts,
    top_k,
    swiglu_limit,
    after_silu,
    monkeypatch,
):
    require_b12x()
    _env(monkeypatch, True, terms)
    case = _make_case(11, intermediate_size, hidden_size, num_experts, top_k)
    from b12x.moe import fused_moe as moe

    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(
            case["plan"].activation,
            swiglu_limit=swiglu_limit,
            swiglu_clamp_after_silu=after_silu,
            a4_prefill=True if explicit else None,
        ),
        geometry=case["plan"].geometry,
    )
    if explicit:
        for name in (
            "B12X_W4A16_A4_PREFILL",
            "B12X_W4A16_A4_PREFILL_TERMS",
            "B12X_W4A16_A4_PREFILL_WARPS",
        ):
            monkeypatch.setenv(name, "invalid")
    a1g, a2g = _scales(case)
    a1g = a1g * torch.linspace(0.9, 1.1, num_experts, device=a1g.device)
    a2g = a2g * torch.linspace(1.1, 0.9, num_experts, device=a2g.device)
    experts = _prepare(case, a1g, a2g)
    assert experts._impl.a4_prefill_scales
    tokens = 16 if top_k == 10 else 192
    xp = _plan(experts, 192, top_k)
    x, ids, wts = _inputs(tokens, 5, hidden_size, num_experts, top_k)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device) for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
    launches = getattr(binding, "_impl", binding).a4_prefill_launches
    assert launches is not None and launches.terms == terms
    assert not launches.fused_topk_sum
    from b12x.moe import fused_moe as moe

    moe.run(binding=binding)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, terms)
    if swiglu_limit is not None:
        unclamped = dict(case)
        unclamped["plan"] = replace(
            case["plan"], activation=replace(case["plan"].activation, swiglu_limit=None)
        )
        assert not torch.equal(ref, _emulate(unclamped, x, ids, wts, a1g, a2g, terms))
    assert torch.isfinite(out.float()).all() and out.float().abs().max() > 0
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    # BF16 output rounding plus the FP32 top-k sum bound the difference.
    assert rel < 4e-3, rel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_deterministic_uses_fp32_topk_sum(monkeypatch):
    require_b12x()
    _env(monkeypatch, True, 1)
    monkeypatch.delenv("B12X_W4A16_PREFILL_FUSED_SUM", raising=False)
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "1")
    case = _make_case(11, 320, 2560, 16, 10)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config

    xp_det = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=192, top_k=10),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True},
    )
    # Default RoutingSpec() resolves deterministic_output=None -> False for pure W4A16.
    xp_fused = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=192, top_k=10),
        routing=moe.RoutingSpec(),
        invocation={"fast_math": True},
    )
    # Dedicated A4 control must not allocate non-A4 FP32 prefill_sum_accum scratch.
    assert "prefill_sum_accum" not in {s.name for s in xp_fused.scratch_specs()}
    x, ids, wts = _inputs(16, 5, 2560, 16, 10)
    scratch_det = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device)
        for s in xp_det.scratch_specs()
    )
    scratch_fused = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device)
        for s in xp_fused.scratch_specs()
    )
    out_det = torch.empty_like(x)
    out_det_repeat = torch.empty_like(x)
    out_fused = torch.empty_like(x)

    binding_det = _bind(xp_det, x, ids, wts, out_det, scratch_det, a4_prefill=True)
    launches_det = getattr(binding_det, "_impl", binding_det).a4_prefill_launches
    assert launches_det is not None and not launches_det.fused_topk_sum

    binding_fused = _bind(
        xp_fused, x, ids, wts, out_fused, scratch_fused, a4_prefill=True
    )
    launches_fused = getattr(binding_fused, "_impl", binding_fused).a4_prefill_launches
    assert launches_fused is not None and launches_fused.fused_topk_sum

    # B12X_W4A16_FP32_TOPK_WEIGHTS=1 must disable fused BF16x2 scatter-add.
    with monkeypatch.context() as mp:
        mp.setattr(w4a16_config, "_FP32_TOPK_WEIGHTS", True)
        xp_fp32 = moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=192, top_k=10),
            routing=moe.RoutingSpec(deterministic_output=False),
            invocation={"fast_math": True},
        )
        scratch_fp32 = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=x.device)
            for s in xp_fp32.scratch_specs()
        )
        out_fp32 = torch.empty_like(x)
        binding_fp32 = _bind(
            xp_fp32, x, ids, wts, out_fp32, scratch_fp32, a4_prefill=True
        )
        launches_fp32 = getattr(binding_fp32, "_impl", binding_fp32).a4_prefill_launches
        assert launches_fp32 is not None and not launches_fp32.fused_topk_sum

    out_det.fill_(float("nan"))
    moe.run(binding=binding_det)
    torch.cuda.synchronize()
    first_det = out_det.clone()

    out_det.fill_(float("nan"))
    moe.run(binding=binding_det)
    torch.cuda.synchronize()
    out_det_repeat.copy_(out_det)
    assert torch.equal(first_det, out_det_repeat)

    out_fused.fill_(float("nan"))
    moe.run(binding=binding_fused)
    torch.cuda.synchronize()

    ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
    rel_det = ((first_det.double() - ref).norm() / ref.norm()).item()
    assert rel_det < 4e-3, rel_det

    assert torch.isfinite(out_fused.float()).all() and out_fused.float().abs().max() > 0
    rel_fused_ref = ((out_fused.double() - ref).norm() / ref.norm()).item()
    assert rel_fused_ref < 6e-3, rel_fused_ref

    rel_fused_det = (
        (out_fused.double() - first_det.double()).norm() / first_det.double().norm()
    ).item()
    max_abs = (out_fused.float() - first_det.float()).abs().max().item()
    scale = first_det.float().abs().max().item()
    assert rel_fused_det < 6e-3, rel_fused_det
    assert max_abs < 0.03 * scale, (max_abs, scale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_fused_topk_sum_misaligned_and_narrow_zero():
    """Fused FC2 scatter-add supports 4-byte-aligned output slices via 4x bf16x2
    fallback, zeroes only tokens * hidden_size elements, and rejects 2-byte alignment.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        a4_prefill_scratch_bytes,
        compile_w4a16_a4_prefill,
        run_w4a16_a4_prefill,
    )

    tokens, hidden_size, intermediate_size, num_experts, top_k = 64, 512, 320, 16, 8
    case = _make_case(73, intermediate_size, hidden_size, num_experts, top_k)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=False)
    prepared = experts._impl.representation.value
    x, ids, wts = _inputs(tokens, 74, hidden_size, num_experts, top_k)
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    max_smem = int(getattr(props, "shared_memory_per_block_optin", 101376))

    common = dict(
        tokens=tokens,
        topk=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        sms=sms,
        ordinal=ordinal,
        fast_math=True,
        terms=1,
        block_m=64,
        csf_inline_scales=False,
        max_shared_mem=max_smem,
    )
    launches_det = compile_w4a16_a4_prefill(**common, fused_topk_sum=False)
    launches_fused = compile_w4a16_a4_prefill(**common, fused_topk_sum=True)

    scratch_bytes = a4_prefill_scratch_bytes(
        tokens=tokens,
        topk=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        terms=1,
        block_m=64,
    )
    cache13 = torch.empty(
        tokens * top_k * hidden_size, dtype=torch.bfloat16, device=device
    )
    cache2 = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)

    out_det = torch.empty_like(x)
    out_16b = torch.empty_like(x)
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=out_det,
        launches=launches_det,
    )
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=torch.empty((0,), dtype=torch.bfloat16, device=device),
        intermediate_cache2=cache2,
        output=out_16b,
        launches=launches_fused,
    )

    sentinel = torch.tensor(3.5, dtype=torch.bfloat16, device=device)
    buf = torch.full(
        ((tokens + 1) * hidden_size + 16,),
        3.5,
        dtype=torch.bfloat16,
        device=device,
    )
    out_4b_oversized = buf[2 : 2 + (tokens + 1) * hidden_size].view(
        tokens + 1, hidden_size
    )
    assert out_4b_oversized.data_ptr() % 16 == 4
    assert out_4b_oversized.data_ptr() % 4 == 0
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=torch.empty((0,), dtype=torch.bfloat16, device=device),
        intermediate_cache2=cache2,
        output=out_4b_oversized,
        launches=launches_fused,
    )
    torch.cuda.synchronize(device)

    # Leading, oversized trailing row, and post-slice sentinels must stay intact.
    assert torch.equal(buf[:2], sentinel.expand(2))
    assert torch.equal(out_4b_oversized[tokens:], sentinel.expand(1, hidden_size))
    assert torch.equal(
        buf[2 + (tokens + 1) * hidden_size :],
        sentinel.expand(14),
    )

    out_4b = out_4b_oversized[:tokens]
    assert torch.isfinite(out_4b.float()).all() and out_4b.float().abs().max() > 0
    scale = out_det.float().abs().max().item()
    rel_4b_det = (
        (out_4b.double() - out_det.double()).norm() / out_det.double().norm()
    ).item()
    max_abs_4b = (out_4b.float() - out_det.float()).abs().max().item()
    rel_4b_16b = (
        (out_4b.double() - out_16b.double()).norm() / out_16b.double().norm()
    ).item()
    assert rel_4b_det < 6e-3, rel_4b_det
    assert max_abs_4b < 0.03 * scale, (max_abs_4b, scale)
    assert rel_4b_16b < 6e-3, rel_4b_16b

    out_2b = buf[1 : 1 + tokens * hidden_size].view(tokens, hidden_size)
    assert out_2b.data_ptr() % 4 == 2
    with pytest.raises(ValueError, match="4-byte-aligned"):
        run_w4a16_a4_prefill(
            x,
            prepared,
            wts,
            ids,
            a1_gscale=a1g,
            a2_gscale=a2g,
            intermediate_cache13=torch.empty((0,), dtype=torch.bfloat16, device=device),
            intermediate_cache2=cache2,
            output=out_2b,
            launches=launches_fused,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_fused_topk_sum_block_m64_inline_csf_and_graph_replay(
    monkeypatch, tmp_path
):
    """Fused FC2 scatter-add works end-to-end with block_m=64, csf_inline_scales=True,
    half-slab I=320, top_k=8, and CUDA graph capture/replay.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    from b12x.preparation import PreparationSession, PreparedCall

    monkeypatch.delenv("B12X_W4A16_PREFILL_FUSED_SUM", raising=False)
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "1")
    num_experts, hidden_size, intermediate_size, top_k = 16, 512, 320, 8
    capacity, tokens = 128, 96
    case = _make_case(81, intermediate_size, hidden_size, num_experts, top_k)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=True),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    csf_experts = _prepare(case, a1g, a2g, csf=True)
    x, ids, wts = _inputs(tokens, 82, hidden_size, num_experts, top_k)

    inline_override = MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        csf_inline_scales=True,
    )
    plan_fused = moe.plan_execution(
        experts=csf_experts,
        capacity=moe.ExecutionCapacity(max_tokens=capacity, top_k=top_k),
        routing=moe.RoutingSpec(deterministic_output=False),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
        override=inline_override,
    )
    plan_det = moe.plan_execution(
        experts=csf_experts,
        capacity=moe.ExecutionCapacity(max_tokens=capacity, top_k=top_k),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
        override=inline_override,
    )

    def make_prepare():
        def _prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            b = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=wts,
                output=out,
                scratch=sc,
                input_scales_static=True,
                a4_prefill=True,
            )
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

        return _prep

    with PreparationSession(
        device=device, autotune=False, compile_workers=1, cache_dir=tmp_path
    ) as session:
        session.prepare(
            (
                plan_fused.request(name="fused_csf_m64", prepare_call=make_prepare()),
                plan_det.request(name="det_csf_m64", prepare_call=make_prepare()),
            )
        )
        fused_launches = plan_fused._prepared.state.w4a16_launches.a4_prefill
        det_launches = plan_det._prepared.state.w4a16_launches.a4_prefill
        assert fused_launches is not None
        assert fused_launches.block_m == 64
        assert fused_launches.csf_inline_scales is True
        assert fused_launches.fused_topk_sum is True
        assert det_launches is not None
        assert det_launches.block_m == 64
        assert det_launches.csf_inline_scales is True
        assert det_launches.fused_topk_sum is False

        sc_fused = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan_fused.scratch_specs()
        )
        sc_det = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan_det.scratch_specs()
        )
        out_fused = torch.empty_like(x)
        out_det = torch.empty_like(x)
        b_fused = _bind(plan_fused, x, ids, wts, out_fused, sc_fused, a4_prefill=True)
        b_det = _bind(plan_det, x, ids, wts, out_det, sc_det, a4_prefill=True)

        moe.run(binding=b_det)
        moe.run(binding=b_fused)
        torch.cuda.synchronize(device)

        scale = out_det.float().abs().max().item()
        rel = (
            (out_fused.double() - out_det.double()).norm() / out_det.double().norm()
        ).item()
        max_abs = (out_fused.float() - out_det.float()).abs().max().item()
        assert rel < 6e-3, rel
        assert max_abs < 0.03 * scale, (max_abs, scale)

        graph = torch.cuda.CUDAGraph()
        pointers = tuple(t.data_ptr() for t in (*sc_fused, out_fused))
        try:
            with kernel_resolution_guard("A4 fused CSF graph replay"):
                with torch.cuda.graph(graph):
                    moe.run(binding=b_fused)
                out_fused.fill_(float("nan"))
                torch.cuda.synchronize(device)
                allocated = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert torch.cuda.max_memory_allocated(device) == allocated
                assert pointers == tuple(t.data_ptr() for t in (*sc_fused, out_fused))
        finally:
            graph.reset()

        rel_graph = (
            (out_fused.double() - out_det.double()).norm() / out_det.double().norm()
        ).item()
        max_abs_graph = (out_fused.float() - out_det.float()).abs().max().item()
        assert rel_graph < 6e-3, rel_graph
        assert max_abs_graph < 0.03 * scale, (max_abs_graph, scale)


def test_a4_prefill_fused_topk_sum_policy_gating(monkeypatch):
    """A4 fused scatter-add is opt-in via dedicated B12X_W4A16_A4_PREFILL_FUSED_SUM,
    depends purely on frozen caps, and never triggers non-A4 prefill_sum_accum.
    """
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.w4a16.host import prefill_fused_sum_eligible
    from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import (
        a4_prefill_fused_sum_enabled,
    )
    from b12x.moe.fused_moe import _impl, _preparation

    monkeypatch.delenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", raising=False)
    monkeypatch.delenv("B12X_W4A16_PREFILL_FUSED_SUM", raising=False)
    assert a4_prefill_fused_sum_enabled() is False
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "1")
    assert a4_prefill_fused_sum_enabled() is True
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "2")
    with pytest.raises(ValueError, match="B12X_W4A16_A4_PREFILL_FUSED_SUM"):
        a4_prefill_fused_sum_enabled()

    # Purely frozen-caps gating: mutating module global must not affect already-frozen caps.
    monkeypatch.setattr(w4a16_config, "_FP32_TOPK_WEIGHTS", True)
    assert (
        _preparation._w4a16_a4_prefill_fused_topk_sum(
            SimpleNamespace(
                w4a16_a4_prefill_fused_sum=True,
                deterministic_output=False,
                w4a16_fp32_topk_weights=False,
            )
        )
        is True
    )
    monkeypatch.setattr(w4a16_config, "_FP32_TOPK_WEIGHTS", False)
    assert (
        _preparation._w4a16_a4_prefill_fused_topk_sum(
            SimpleNamespace(
                w4a16_a4_prefill_fused_sum=False,
                deterministic_output=False,
                w4a16_fp32_topk_weights=False,
            )
        )
        is False
    )
    assert (
        _preparation._w4a16_a4_prefill_fused_topk_sum(
            SimpleNamespace(
                w4a16_a4_prefill_fused_sum=True,
                deterministic_output=True,
                w4a16_fp32_topk_weights=False,
            )
        )
        is False
    )
    assert (
        _preparation._w4a16_a4_prefill_fused_topk_sum(
            SimpleNamespace(
                w4a16_a4_prefill_fused_sum=True,
                deterministic_output=None,
                w4a16_fp32_topk_weights=False,
            )
        )
        is False
    )
    assert (
        _preparation._w4a16_a4_prefill_fused_topk_sum(
            SimpleNamespace(
                w4a16_a4_prefill_fused_sum=True,
                deterministic_output=False,
                w4a16_fp32_topk_weights=True,
            )
        )
        is False
    )

    # Setting only B12X_W4A16_A4_PREFILL_FUSED_SUM=1 snapshots A4 fused sum while
    # leaving w4a16_prefill_fused_sum False (zero prefill_sum_accum allocation and
    # zero cross-talk with non-A4 W4A16 plans).
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "1")
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "1")
    monkeypatch.delenv("B12X_W4A16_PREFILL_FUSED_SUM", raising=False)
    controls_a4 = _preparation._control_snapshot()
    assert controls_a4["w4a16_a4_prefill_fused_sum"] is True
    assert controls_a4["w4a16_prefill_fused_sum"] is False
    assert (
        prefill_fused_sum_eligible(
            dtype=torch.bfloat16,
            m=1024,
            full_rotation=False,
            weight_layout="packed",
            collect_activation_amax=False,
            enabled=controls_a4["w4a16_prefill_fused_sum"],
        )
        is False
    )
    # Core workspace plan must NOT allocate prefill_sum_accum.
    ws_plan = _impl._plan_core_workspace(
        "w4a16",
        "w4a16",
        256,
        256,
        2048,
        512,
        8,
        torch.device("cpu"),
        torch.bfloat16,
        routed_rows=1024 * 8,
        max_rows=1024,
        w4a16_weight_layout="packed",
        w4a16_scale_format="e4m3_k16",
        w4a16_prefill_fused_sum=controls_a4["w4a16_prefill_fused_sum"],
        w4a16_a4_prefill_terms=1,
    )
    assert ws_plan.prefill_fused_sum_fp32 is False
    assert "prefill_sum_accum" not in {s.name for s in ws_plan.tensor_specs}

    # Setting only B12X_W4A16_PREFILL_FUSED_SUM=1 must NOT enable A4 fused scatter-add.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "0")
    monkeypatch.setenv("B12X_W4A16_PREFILL_FUSED_SUM", "1")
    controls_non_a4 = _preparation._control_snapshot()
    assert controls_non_a4["w4a16_prefill_fused_sum"] is True
    assert controls_non_a4["w4a16_a4_prefill_fused_sum"] is False

    # TPMoEScratchCaps.__post_init__ resolves None from current env/module defaults
    # while explicit booleans remain frozen against later env/global mutations.
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig

    wp = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=32, hidden_size=512, intermediate_size=512
        ),
    )._impl
    decode_cfg = MoeDecodeConfig(
        backend="w4a16", route_planner="internal", max_active_clusters=None
    )
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "1")
    monkeypatch.setattr(w4a16_config, "_FP32_TOPK_WEIGHTS", True)
    caps_resolved = _impl.TPMoEScratchCaps(
        max_tokens=64,
        num_topk=8,
        device=torch.device("cpu"),
        weight_plan=wp,
        quant_mode="w4a16",
        decode_config=decode_cfg,
        deterministic_output=False,
    )
    assert caps_resolved.w4a16_a4_prefill_fused_sum is True
    assert caps_resolved.w4a16_fp32_topk_weights is True
    assert _preparation._w4a16_a4_prefill_fused_topk_sum(caps_resolved) is False

    caps_explicit = _impl.TPMoEScratchCaps(
        max_tokens=64,
        num_topk=8,
        device=torch.device("cpu"),
        weight_plan=wp,
        quant_mode="w4a16",
        decode_config=decode_cfg,
        deterministic_output=False,
        w4a16_a4_prefill_fused_sum=True,
        w4a16_fp32_topk_weights=False,
    )
    assert _preparation._w4a16_a4_prefill_fused_topk_sum(caps_explicit) is True

    # Disabled A4 ignores B12X_W4A16_A4_PREFILL_FUSED_SUM completely.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "0")
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_FUSED_SUM", "invalid")
    assert _preparation._control_snapshot()["w4a16_a4_prefill_fused_sum"] is False
    assert _preparation._control_snapshot(False)["w4a16_a4_prefill_fused_sum"] is False


@pytest.mark.parametrize("block_m", [64, 128])
@pytest.mark.parametrize("csf_inline_scales", [False, True])
def test_a4_prefill_fused_topk_sum_smem_layout_and_guards(block_m, csf_inline_scales):
    prefill_a4 = pytest.importorskip("b12x.moe._shared.kernels.w4a16.prefill_a4")
    gemm_cls = prefill_a4.A4PackedPrefillGemm

    with pytest.raises(ValueError, match="FC2"):
        gemm_cls(
            phase="fc1",
            hidden_size=2560,
            intermediate_size=640,
            top_k=10,
            block_m=block_m,
            csf_inline_scales=csf_inline_scales,
            num_experts=512 if csf_inline_scales else 0,
            fused_topk_sum=True,
        )

    unfused = gemm_cls(
        phase="fc2",
        hidden_size=2560,
        intermediate_size=640,
        top_k=10,
        block_m=block_m,
        csf_inline_scales=csf_inline_scales,
        num_experts=512 if csf_inline_scales else 0,
        fused_topk_sum=False,
    )
    fused = gemm_cls(
        phase="fc2",
        hidden_size=2560,
        intermediate_size=640,
        top_k=10,
        block_m=block_m,
        csf_inline_scales=csf_inline_scales,
        num_experts=512 if csf_inline_scales else 0,
        fused_topk_sum=True,
    )
    assert fused.weight_off == unfused.route_off
    assert fused.route_off == fused.weight_off + block_m * 4
    assert fused.csf_bounds_off == fused.route_off + block_m * 4
    assert fused.shared_bytes == unfused.shared_bytes + block_m * 4
    assert fused.__cache_key__ != unfused.__cache_key__
    if block_m == 64:
        unfused_aligned = ((unfused.shared_bytes + 1023) // 1024) * 1024 + 1024
        fused_aligned = ((fused.shared_bytes + 1023) // 1024) * 1024 + 1024
        assert fused_aligned == unfused_aligned == 48128
        assert fused_aligned * 2 <= 101376

    from types import SimpleNamespace

    max_packed_routes = 128 * 10 + 512 * block_m
    route_pack = SimpleNamespace(
        max_packed_routes=max_packed_routes,
        max_route_blocks=max_packed_routes // block_m,
    )
    launches_unfused = prefill_a4.W4A16A4PrefillLaunches(
        tokens=128,
        hidden_size=2560,
        intermediate_size=640,
        num_experts=512,
        topk=10,
        grid=48,
        terms=1,
        quant=None,
        fc1=None,
        fc2=None,
        topk_sum={},
        route_pack=route_pack,
        block_m=block_m,
        csf_inline_scales=csf_inline_scales,
        fused_topk_sum=False,
    )
    launches_fused = prefill_a4.W4A16A4PrefillLaunches(
        tokens=128,
        hidden_size=2560,
        intermediate_size=640,
        num_experts=512,
        topk=10,
        grid=48,
        terms=1,
        quant=None,
        fc1=None,
        fc2=None,
        topk_sum={},
        route_pack=route_pack,
        block_m=block_m,
        csf_inline_scales=csf_inline_scales,
        fused_topk_sum=True,
    )
    need_c2 = launches_fused.scratch_bytes(64)
    assert not launches_unfused.fits_buffers(64, 0, need_c2)
    assert launches_fused.fits_buffers(64, 0, need_c2)
    assert not launches_fused.fits_buffers(64, 0, need_c2 - 1)

    dummy_x = torch.empty((4, 2560), dtype=torch.bfloat16)
    dummy_ids = torch.zeros((4, 10), dtype=torch.int32)
    good_wts = torch.ones((4, 10), dtype=torch.float32)
    bad_wts = torch.ones((4, 10), dtype=torch.bfloat16)
    dummy_c13 = torch.empty((0,), dtype=torch.bfloat16)
    dummy_c2 = torch.empty((4 * 2560 * 2,), dtype=torch.uint8)
    dummy_out = torch.empty((4, 2560), dtype=torch.bfloat16)
    ones_f32 = torch.ones((1,), dtype=torch.float32)

    with pytest.raises(ValueError, match="FP32 topk_weights"):
        prefill_a4.run_w4a16_a4_prefill(
            dummy_x,
            None,
            bad_wts,
            dummy_ids,
            a1_gscale=ones_f32,
            a2_gscale=ones_f32,
            intermediate_cache13=dummy_c13,
            intermediate_cache2=dummy_c2,
            output=dummy_out,
            launches=launches_fused,
        )

    noncontig_wts = torch.ones((10, 4), dtype=torch.float32).t()
    assert not noncontig_wts.is_contiguous()
    with pytest.raises(ValueError, match="contiguous topk_weights"):
        prefill_a4.run_w4a16_a4_prefill(
            dummy_x,
            None,
            noncontig_wts,
            dummy_ids,
            a1_gscale=ones_f32,
            a2_gscale=ones_f32,
            intermediate_cache13=dummy_c13,
            intermediate_cache2=dummy_c2,
            output=dummy_out,
            launches=launches_fused,
        )

    # 2-byte-aligned output must fail closed.
    out_buf = torch.empty((4 * 2560 + 8,), dtype=torch.bfloat16)
    out_2b = out_buf[1 : 1 + 4 * 2560].view(4, 2560)
    assert out_2b.data_ptr() % 4 == 2
    with pytest.raises(ValueError, match="4-byte-aligned"):
        prefill_a4.run_w4a16_a4_prefill(
            dummy_x,
            None,
            good_wts,
            dummy_ids,
            a1_gscale=ones_f32,
            a2_gscale=ones_f32,
            intermediate_cache13=dummy_c13,
            intermediate_cache2=dummy_c2,
            output=out_2b,
            launches=launches_fused,
        )

    # Aliasing output with intermediate_cache2 or topk_weights must fail closed.
    alias_c2_out = dummy_c2.view(torch.bfloat16).view(4, 2560)
    with pytest.raises(ValueError, match="intermediate_cache2"):
        prefill_a4.run_w4a16_a4_prefill(
            dummy_x,
            None,
            good_wts,
            dummy_ids,
            a1_gscale=ones_f32,
            a2_gscale=ones_f32,
            intermediate_cache13=dummy_c13,
            intermediate_cache2=dummy_c2,
            output=alias_c2_out,
            launches=launches_fused,
        )

    alias_wts = dummy_out.view(-1)[: 4 * 10 * 2].view(torch.float32).view(4, 10)
    with pytest.raises(ValueError, match="topk_weights"):
        prefill_a4.run_w4a16_a4_prefill(
            dummy_x,
            None,
            alias_wts,
            dummy_ids,
            a1_gscale=ones_f32,
            a2_gscale=ones_f32,
            intermediate_cache13=dummy_c13,
            intermediate_cache2=dummy_c2,
            output=dummy_out,
            launches=launches_fused,
        )

    # tokens == 0 returns output early cleanly.
    empty_x = torch.empty((0, 2560), dtype=torch.bfloat16)
    empty_ids = torch.empty((0, 10), dtype=torch.int32)
    empty_wts = torch.empty((0, 10), dtype=torch.float32)
    empty_out = torch.empty((0, 2560), dtype=torch.bfloat16)
    res = prefill_a4.run_w4a16_a4_prefill(
        empty_x,
        None,
        empty_wts,
        empty_ids,
        a1_gscale=ones_f32,
        a2_gscale=ones_f32,
        intermediate_cache13=dummy_c13,
        intermediate_cache2=dummy_c2,
        output=empty_out,
        launches=launches_fused,
    )
    assert res is empty_out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_requires_explicit_choice_and_calibrated_scales(monkeypatch):
    require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(12)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = _plan(experts, 256)
    dev = torch.device("cuda")
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev) for s in xp.scratch_specs()
    )
    for tokens in (4, 64, 128, 256):
        x, ids, wts = _inputs(tokens, tokens)
        binding = _bind(xp, x, ids, wts, torch.empty_like(x), scratch)
        assert getattr(binding, "_impl", binding).a4_prefill_launches is None, tokens
    # Without calibrated scales (or with invalid ones) the weights stay W4A16 only.
    bad = a1g.clone()
    bad[3] = float("nan")
    ones = torch.ones_like(a1g)
    for scales in ((None, None), (bad, a2g), (ones, ones)):
        plain = _prepare(case, scales[0], scales[1])
        assert not plain._impl.a4_prefill_scales
        xp_plain = _plan(plain, 256)
        x, ids, wts = _inputs(256, 3)
        scratch_plain = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=dev)
            for s in xp_plain.scratch_specs()
        )
        binding = _bind(
            xp_plain, x, ids, wts, torch.empty_like(x), scratch_plain, a4_prefill=True
        )
        assert getattr(binding, "_impl", binding).a4_prefill_launches is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_explicit_a4_preparation_disable_rejects_a4_binding(monkeypatch):
    require_b12x()
    from b12x.moe import fused_moe as moe

    _env(monkeypatch, True, 1)
    case = _make_case(19)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=False),
        geometry=case["plan"].geometry,
    )
    experts = _prepare(case, *_scales(case))
    assert not experts._impl.a4_prefill_scales
    xp = _plan(experts, 128)
    x, ids, wts = _inputs(128, 20)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=False)
    assert getattr(binding, "_impl", binding).a4_prefill_launches is None
    with pytest.raises(ValueError, match="no compatible prepared launch"):
        _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("enabled", [False, True])
def test_a4_prefill_per_call_choice_is_independent_of_token_count(enabled, monkeypatch):
    """A caller that knows which rows are prefill picks the path per call."""
    require_b12x()
    _env(monkeypatch, enabled, 1)
    case = _make_case(13)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = _plan(experts, 256)
    dev = torch.device("cuda")
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev) for s in xp.scratch_specs()
    )
    for tokens in (4, 256):
        for choice in (None, False, True):
            x, ids, wts = _inputs(tokens, tokens)
            binding = _bind(
                xp, x, ids, wts, torch.empty_like(x), scratch, a4_prefill=choice
            )
            launches = getattr(binding, "_impl", binding).a4_prefill_launches
            assert (launches is not None) == (enabled and choice is True)
    if not enabled:
        return
    # An explicitly selected small prefill computes the same A4 math.
    from b12x.moe import fused_moe as moe

    x, ids, wts = _inputs(48, 21)
    out = torch.empty_like(x)
    moe.run(binding=_bind(xp, x, ids, wts, out, scratch, a4_prefill=True))
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel
    # Weights without calibrated scales stay W4A16 even when A4 is asked for.
    plain = _prepare(case, None, None)
    xp_plain = _plan(plain, 256)
    scratch_plain = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev)
        for s in xp_plain.scratch_specs()
    )
    x, ids, wts = _inputs(256, 4)
    binding = _bind(
        xp_plain, x, ids, wts, torch.empty_like(x), scratch_plain, a4_prefill=True
    )
    assert getattr(binding, "_impl", binding).a4_prefill_launches is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_option_leaves_fp4_activation_plans_alone(monkeypatch):
    """The option keeps calibrated scales for W4A16 weights only: an FP4-activation
    plan prepares the same per-expert input scales with or without it."""
    require_b12x()
    from b12x.moe import fused_moe as moe

    case = _make_case(13)
    a1g, a2g = _scales(case)
    a1g = a1g * torch.linspace(0.9, 1.1, E, device=a1g.device)
    case["plan"] = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(num_experts=E, hidden_size=H, intermediate_size=I),
    )
    _env(monkeypatch, False, 1)
    without = _prepare(case, a1g, a2g)._impl
    _env(monkeypatch, True, 1)
    with_option = _prepare(case, a1g, a2g)._impl
    assert not with_option.a4_prefill_scales
    assert torch.equal(without.a1_gscale, with_option.a1_gscale)
    assert torch.equal(without.a2_gscale, with_option.a2_gscale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("csf", [False, True])
def test_a4_prefill_explicit_choice_ignores_auto_a16_cutoff(csf, monkeypatch):
    require_b12x()
    from b12x.moe import fused_moe as moe

    _env(monkeypatch, True, 1)
    case = _make_case(16)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(
            case["plan"].activation, a16_max_tokens=128, swiglu_limit=10.0
        ),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=csf)
    assert experts._impl.a4_prefill_scales
    xp = _plan(experts, 192)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device="cuda") for s in xp.scratch_specs()
    )
    for tokens in (96, 128, 192):
        x, ids, wts = _inputs(tokens, 24)
        out = torch.empty_like(x)
        binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
        launches = getattr(binding, "_impl", binding).a4_prefill_launches
        assert launches is not None
        moe.run(binding=binding)
        ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
        rel = ((out.double() - ref).norm() / ref.norm()).item()
        assert rel < 4e-3, (csf, rel)
        for choice in (None, False):
            a16 = _bind(xp, x, ids, wts, out, scratch, a4_prefill=choice)
            assert getattr(a16, "_impl", a16).a4_prefill_launches is None


@pytest.mark.parametrize("calibrated", [False, True])
def test_csf_prefetch_query_matches_exact_variant_and_precision(
    calibrated, monkeypatch
):
    """Prefetch follows the selected reader, including uncalibrated A16 fallback."""
    from types import MappingProxyType

    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(18)
    a1g, a2g = _scales(case) if calibrated else (None, None)
    owner = _prepare(case, a1g, a2g, csf=True)
    plan = moe.plan_execution(
        experts=owner,
        capacity=moe.ExecutionCapacity(
            max_tokens=3072, top_k=TOPK, warmup_token_counts=(4,)
        ),
        invocation={"fast_math": True},
    )
    with pytest.raises(RuntimeError, match="require a prepared MoE plan"):
        moe.uses_expanded_nvfp4_scales(plan, num_tokens=4)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    )
    x, ids, wts = _inputs(128, 52)
    output = torch.empty_like(x)
    _bind(plan, x, ids, wts, output, scratch)
    decoded = []
    decode = Nvfp4CsfDecoder.decode

    def record_decode(self, *args, **kwargs):
        decoded.append(self)
        return decode(self, *args, **kwargs)

    monkeypatch.setattr(Nvfp4CsfDecoder, "decode", record_decode)
    for tokens in (4, 6, 128):
        for choice in (None, True):
            expected = True
            with kernel_resolution_guard("prepared scale-consumer metadata"):
                before = torch.cuda.memory_allocated()
                assert (
                    moe.uses_expanded_nvfp4_scales(
                        plan, num_tokens=tokens, a4_prefill=choice
                    )
                    is expected
                )
                assert torch.cuda.memory_allocated() == before
            assert not decoded
            binding = _bind(
                plan,
                x[:tokens],
                ids[:tokens],
                wts[:tokens],
                output[:tokens],
                scratch,
                a4_prefill=choice,
            )
            assert (binding.a4_prefill_launches is not None) == (
                calibrated and choice is True
            ), (tokens, choice)
            if calibrated and choice is True and tokens == 4:
                assert binding.a4_prefill_launches is (
                    plan._prepared.state.variants[3072].w4a16_launches.a4_prefill
                )
            moe.run(binding=binding)
            torch.cuda.synchronize()
            assert bool(decoded) is expected
            decoded.clear()
    for tokens in (0, 3073):
        with pytest.raises(ValueError, match="capacity"):
            moe.uses_expanded_nvfp4_scales(plan, num_tokens=tokens)
    if calibrated:
        # Without a larger prepared variant, the exact four-row plan retains
        # A16 when its intermediate buffers cannot hold padded A4 routes.
        small = _plan(owner, 4)
        small_scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in small.scratch_specs()
        )
        binding = _bind(
            small,
            x[:4],
            ids[:4],
            wts[:4],
            output[:4],
            small_scratch,
            a4_prefill=True,
        )
        assert binding.a4_prefill_launches is None
        assert moe.uses_expanded_nvfp4_scales(small, num_tokens=4, a4_prefill=True)
        # A4 cannot use a plan whose intermediate buffers do not fit its planes.
        root = plan._prepared.state
        state = root.variants[3072]
        core = state.scratch._core_workspace_plan
        undersized = replace(
            core,
            tensor_specs=tuple(
                replace(spec, shape=(1,))
                if spec.name == "intermediate_cache13"
                else spec
                for spec in core.tensor_specs
            ),
        )
        variants = dict(root.variants)
        variants[3072] = replace(
            state, scratch=replace(state.scratch, _core_workspace_plan=undersized)
        )
        monkeypatch.setattr(
            plan._prepared, "state", replace(root, variants=MappingProxyType(variants))
        )
        assert moe.uses_expanded_nvfp4_scales(plan, num_tokens=128, a4_prefill=True)


def test_a4_prefetch_reader_requires_live_size_and_ready_scales(monkeypatch):
    """Prospective prefetch and binding agree without changing A4 precision."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe

    device = require_b12x()
    _env(monkeypatch, True, 1)
    case = _make_case(19)
    owner = _prepare(case, *_scales(case), csf=True)
    plan = moe.plan_execution(
        experts=owner,
        capacity=moe.ExecutionCapacity(
            max_tokens=3072, top_k=TOPK, warmup_token_counts=(4,)
        ),
        invocation={"fast_math": True},
    )
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    )
    x, ids, wts = _inputs(1537, 53)
    output = torch.empty_like(x)
    _bind(plan, x, ids, wts, output, scratch, a4_prefill=True)
    with kernel_resolution_guard("prepared A4 scale-readiness selection"):
        before = torch.cuda.memory_allocated()
        for tokens in (4, 128, 1536, 1537):
            for ready in (False, True):
                for choice in (None, False, True):
                    binding = _bind(
                        plan,
                        x[:tokens],
                        ids[:tokens],
                        wts[:tokens],
                        output[:tokens],
                        scratch,
                        a4_prefill=choice,
                        scales_expanded=ready,
                    )
                    uses_expanded = moe.uses_expanded_nvfp4_scales(
                        plan,
                        num_tokens=tokens,
                        a4_prefill=choice,
                        scales_expanded=ready,
                    )
                    launch = binding.a4_prefill_launches
                    if choice is True:
                        assert launch is not None
                        expected = True
                    else:
                        assert launch is None
                        expected = True
                    assert uses_expanded is expected, (tokens, ready, choice)
        assert torch.cuda.memory_allocated() == before


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_a4_prefill_launchers_are_owned_by_each_device(monkeypatch):
    from b12x.moe import fused_moe as moe

    _env(monkeypatch, True, 1)
    owners = []
    for ordinal in (0, 1):
        with torch.cuda.device(ordinal):
            require_b12x()
            case = _make_case(15)
            a1g, a2g = _scales(case)
            experts = _prepare(case, a1g, a2g)
            xp = _plan(experts, 192)
            x, ids, wts = _inputs(192, 23)
            out = torch.empty_like(x)
            scratch = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=x.device)
                for s in xp.scratch_specs()
            )
            binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
            launches = getattr(binding, "_impl", binding).a4_prefill_launches
            assert launches is not None
            owners.append((launches.quant, launches.fc1, launches.fc2))
            moe.run(binding=binding)
            ref = _emulate(case, x, ids, wts, a1g, a2g, 1)
            rel = ((out.double() - ref).norm() / ref.norm()).item()
            assert rel < 4e-3, (ordinal, rel)
    assert all(first is not second for first, second in zip(*owners, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("terms", [1, 2])
def test_a4_prefill_graph_replay_reuses_launches(terms, monkeypatch):
    require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x._lib.runtime_control import kernel_resolution_guard

    _env(monkeypatch, True, terms)
    case = _make_case(13)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = _plan(experts, 320)
    dev = torch.device("cuda")
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=dev) for s in xp.scratch_specs()
    )
    seen = set()
    for tokens in (96, 320, 200):
        x, ids, wts = _inputs(tokens, 100 + tokens)
        eager_out = torch.empty_like(x)
        binding = _bind(xp, x, ids, wts, eager_out, scratch, a4_prefill=True)
        launches = getattr(binding, "_impl", binding).a4_prefill_launches
        assert launches is not None
        seen.add((id(launches.quant), id(launches.fc1), id(launches.fc2)))
        moe.run(binding=binding)
        torch.cuda.synchronize()
        expected = eager_out.clone()
        eager_out.zero_()
        changed_x, changed_ids, changed_wts = _inputs(tokens, 500 + tokens)
        graph = torch.cuda.CUDAGraph()
        pointers = tuple(t.data_ptr() for t in (*scratch, eager_out))
        try:
            with kernel_resolution_guard("A4 prepared launches"):
                with torch.cuda.graph(graph):
                    moe.run(binding=binding)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(eager_out, expected), tokens
                x.copy_(changed_x)
                ids.copy_(changed_ids)
                wts.copy_(changed_wts)
                moe.run(binding=binding)
                changed_expected = eager_out.clone()
                assert not torch.equal(expected, changed_expected)
                for buffer in scratch:
                    buffer.fill_(77)
                eager_out.fill_(float("nan"))
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert torch.cuda.max_memory_allocated() == allocated
                assert pointers == tuple(t.data_ptr() for t in (*scratch, eager_out))
                assert torch.equal(eager_out, changed_expected), tokens
        finally:
            graph.reset()
    # One compiled pipeline serves every live token count of the capacity.
    assert len(seen) == 1


@pytest.mark.parametrize(
    "intermediate_size,terms,capacity,warps,tokens,ready",
    [
        (256, 1, 320, 8, 131, False),
        (256, 1, 3072, 8, 131, False),
        (256, 2, 3072, 8, 131, False),
        (256, 1, 3072, 16, 131, False),
        (256, 1, 3072, 8, 131, True),
        (256, 1, 3072, 8, 1537, False),
        (256, 1, 3072, 8, 1537, True),
        (320, 1, 320, 8, 131, False),
        (320, 2, 3072, 16, 131, False),
        (320, 1, 3072, 8, 1537, False),
        (320, 2, 3072, 8, 1537, True),
    ],
)
def test_a4_csf_scale_readers_preserve_dense_graph_output(
    intermediate_size, terms, capacity, warps, tokens, ready, monkeypatch
):
    """Scale expansion preserves native arithmetic and caller stream ordering."""
    import numpy as np

    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.moe import fused_moe as moe
    from .test_w4a16_csf_tp6 import _swizzled

    device = require_b12x()
    _env(monkeypatch, True, terms)
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL_WARPS", str(warps))
    I = intermediate_size
    case = _make_case(17, I)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, swiglu_limit=10.0),
        geometry=case["plan"].geometry,
    )
    for name, rows, columns in (("s13", 2 * I, H // 16), ("s2", H, I // 16)):
        expert = np.arange(E)[:, None, None]
        row = np.arange(rows)[None, :, None]
        group = np.arange(columns)[None, None, :]
        logical = 0x28 + (row // 64 + expert * 3) % 16 + (group + row) % 14
        # Two groups per atom force global replacement-word reads; other groups
        # retain base/code words.
        logical[:, :, 1::2] = 0x68 + (row + expert) % 8
        logical[:, 5, ::8] = 0
        logical = logical.astype(np.uint8)
        case[name] = _swizzled(logical, device)
        case[name + "_log"] = (
            torch.from_numpy(logical).to(device).view(torch.float8_e4m3fn)
        )
    a1g = torch.linspace(800, 1100, E, device=device)
    a2g = torch.linspace(24, 56, E, device=device)
    owners = [_prepare(case, a1g, a2g, csf=csf) for csf in (False, True)]
    x, ids, wts = _inputs(tokens, 51)
    bindings, outputs, scratches = [], [], []
    for owner in owners:
        plan = _plan(owner, capacity)
        scratch = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan.scratch_specs()
        )
        output = torch.empty_like(x)
        binding = _bind(
            plan,
            x,
            ids,
            wts,
            output,
            scratch,
            a4_prefill=True,
            scales_expanded=ready,
        )
        bindings.append(binding)
        outputs.append(output)
        scratches.append(scratch)
    launches = [binding.a4_prefill_launches for binding in bindings]
    inline = bool(launches[1].csf_inline_scales)
    assert inline == (capacity == 320 and not ready)
    if inline:
        assert launches[0].fc1 is not launches[1].fc1
        assert launches[0].fc2 is not launches[1].fc2
    else:
        assert launches[0].fc1 is launches[1].fc1
        assert launches[0].fc2 is launches[1].fc2
    packed = owners[1]._impl.representation.value
    scale_scratch = (packed.w13_scale, packed.w2_scale)
    consumes_expanded = ready

    def reject_expansion(*args, **kwargs):
        raise AssertionError(
            "Inline CSF or caller-expanded scales must skip per-call expansion"
        )

    if ready or inline:
        monkeypatch.setattr(Nvfp4CsfDecoder, "decode", reject_expansion)
    for buffer in scale_scratch:
        buffer.view(torch.uint8).fill_(0x7F)
    if consumes_expanded:
        assert moe.expand_scales(owners[1])
    for binding in bindings:
        moe.run(binding=binding)
    torch.cuda.synchronize()
    torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    assert torch.isfinite(outputs[1]).all() and torch.count_nonzero(outputs[1])
    if inline:
        assert all(
            torch.all(buffer.view(torch.uint8) == 0x7F) for buffer in scale_scratch
        )
    graph = torch.cuda.CUDAGraph()
    stable = (*scratches[1], *scale_scratch, outputs[1])
    pointers = tuple(t.data_ptr() for t in stable)
    try:
        with kernel_resolution_guard("A4 CSF prepared readers"):
            with torch.cuda.graph(graph):
                moe.run(binding=bindings[1])
            for seed in (61, 62):
                changed = _inputs(x.shape[0], seed)
                for target, source in zip((x, ids, wts), changed, strict=True):
                    target.copy_(source)
                moe.run(binding=bindings[0])
                for buffer in (*scratches[1], *scale_scratch):
                    buffer.view(torch.uint8).fill_(0x7F)
                if consumes_expanded:
                    assert moe.expand_scales(owners[1])
                outputs[1].fill_(float("nan"))
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == allocated
                assert torch.cuda.max_memory_allocated() == allocated
                assert pointers == tuple(t.data_ptr() for t in stable)
                torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
                if inline:
                    assert all(
                        torch.all(buffer.view(torch.uint8) == 0x7F)
                        for buffer in scale_scratch
                    )
                elif not consumes_expanded:
                    assert all(
                        not torch.all(buffer.view(torch.uint8) == 0x7F)
                        for buffer in scale_scratch
                    )
    finally:
        graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("explicit", [False, True])
def test_a4_prefill_terms2_sizes_cache2_for_high_hidden_to_intermediate_ratio(
    explicit, monkeypatch
):
    """terms=2 sizes intermediate_cache2 for 2x activation planes when H / (top_k * I) >= 1.

    Previously, intermediate_cache2 was sized only as routed_rows * I * 2 bytes,
    which is smaller than terms=2 scratch bytes at H / (top_k * I) = 1.0 (e.g.
    GLM-5.3 TP4: H=4096, I=512, top_k=8), causing fits_buffers() to silently
    fall back to W4A16.
    """
    require_b12x()
    from b12x.moe import fused_moe as moe

    hidden_size, intermediate_size, num_experts, top_k, tokens = 2048, 256, 16, 8, 128
    _env(monkeypatch, True, 2)
    case = _make_case(31, intermediate_size, hidden_size, num_experts, top_k)
    invocation = {"fast_math": True}
    if explicit:
        case["plan"] = moe.plan_weights(
            source=case["plan"].source,
            activation=replace(case["plan"].activation, a4_prefill=True),
            geometry=case["plan"].geometry,
        )
        for name in (
            "B12X_W4A16_A4_PREFILL",
            "B12X_W4A16_A4_PREFILL_TERMS",
            "B12X_W4A16_A4_PREFILL_WARPS",
        ):
            monkeypatch.setenv(name, "invalid")
        invocation["a4_prefill"] = True
        invocation["a4_prefill_terms"] = 2

    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    xp = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation=invocation,
    )
    x, ids, wts = _inputs(tokens, 32, hidden_size, num_experts, top_k)
    scratch = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device) for s in xp.scratch_specs()
    )
    out = torch.empty_like(x)
    binding = _bind(xp, x, ids, wts, out, scratch, a4_prefill=True)
    launches = getattr(binding, "_impl", binding).a4_prefill_launches
    assert launches is not None and launches.terms == 2
    moe.run(binding=binding)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 2)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel

    for bad in (True, "2"):
        with pytest.raises(TypeError, match="a4_prefill_terms"):
            moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
                invocation={"a4_prefill": True, "a4_prefill_terms": bad},
            )
    for bad in (0, 3):
        with pytest.raises(ValueError, match="a4_prefill_terms"):
            moe.plan_execution(
                experts=experts,
                capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
                invocation={"a4_prefill": True, "a4_prefill_terms": bad},
            )
    with pytest.raises(ValueError, match="a4_prefill_terms"):
        moe.plan_execution(
            experts=experts,
            capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
            invocation={"a4_prefill": False, "a4_prefill_terms": 2},
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a4_prefill_shared_workspace_pool_rebuilds_for_terms2(monkeypatch):
    """A shared workspace pool materialized for terms=1 must rebuild for terms=2,
    and reuse the larger terms=2 storage when subsequently materialized for terms=1.
    """
    require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe import _impl as moe_impl

    hidden_size, intermediate_size, num_experts, top_k, tokens = 2048, 256, 16, 8, 128
    for name in (
        "B12X_W4A16_A4_PREFILL",
        "B12X_W4A16_A4_PREFILL_TERMS",
        "B12X_W4A16_A4_PREFILL_WARPS",
    ):
        monkeypatch.setenv(name, "invalid")
    case = _make_case(37, intermediate_size, hidden_size, num_experts, top_k)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=True),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)

    plan_t1 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
    )
    # Also verify a4_prefill_terms=2 works when a4_prefill is omitted (inherited from ActivationSpec).
    plan_t2 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
        invocation={"fast_math": True, "a4_prefill_terms": 2},
    )

    x, ids, wts = _inputs(tokens, 32, hidden_size, num_experts, top_k)
    out = torch.empty_like(x)
    scratch_t1 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device)
        for s in plan_t1.scratch_specs()
    )
    scratch_t2 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=x.device)
        for s in plan_t2.scratch_specs()
    )
    _bind(plan_t1, x, ids, wts, out, scratch_t1, a4_prefill=True)
    binding_t2 = _bind(plan_t2, x, ids, wts, out, scratch_t2, a4_prefill=True)
    launches = getattr(binding_t2, "_impl", binding_t2).a4_prefill_launches
    assert launches is not None and launches.terms == 2
    moe.run(binding=binding_t2)
    torch.cuda.synchronize()
    ref = _emulate(case, x, ids, wts, a1g, a2g, 2)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel

    caps_t1 = plan_t1._prepared.state.scratch.caps
    caps_t2 = plan_t2._prepared.state.scratch.caps
    pool = moe_impl.allocate_tp_moe_workspace_pool()
    moe_impl.materialize_tp_moe_arena_workspaces(pool, caps=caps_t1)
    ws_t1 = next(iter(pool.workspaces.values()))
    cache2_t1_bytes = (
        ws_t1.intermediate_cache2.numel() * ws_t1.intermediate_cache2.element_size()
    )

    moe_impl.materialize_tp_moe_arena_workspaces(pool, caps=caps_t2)
    ws_t2 = next(iter(pool.workspaces.values()))
    cache2_t2_bytes = (
        ws_t2.intermediate_cache2.numel() * ws_t2.intermediate_cache2.element_size()
    )
    assert ws_t2 is not ws_t1
    assert cache2_t2_bytes > cache2_t1_bytes

    # Subsequent terms=1 materialization reuses the larger terms=2 workspace in place.
    moe_impl.materialize_tp_moe_arena_workspaces(pool, caps=caps_t1)
    assert next(iter(pool.workspaces.values())) is ws_t2


@pytest.mark.parametrize("tokens,split", [(130, 65), (2048, 1024)])
def test_prequant_a4_shard_quant_and_moe_parity(tokens, split, tmp_path):
    """Standalone A4 quantization matches full-tensor quant bit-exact across shards,
    and prequantized A4 prefill matches prepared_moe_out under eager, fullgraph
    torch.compile, and CUDA graph replay.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    pytest.importorskip("triton")
    device = require_b12x()
    from b12x.moe import fused_moe as moe
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        run_w4a16_a4_prefill,
        run_w4a16_a4_quant,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    case = _make_case(41)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=True),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g)
    x, ids, wts = _inputs(tokens, 42)

    plan_t1 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=TOPK),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
    )
    plan_t2 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=TOPK),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 2},
    )
    plan_a16 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=TOPK),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True, "a4_prefill": False},
    )
    plan_small = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=4, top_k=TOPK),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True},
    )
    plan_multi = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(
            max_tokens=tokens, top_k=TOPK, warmup_token_counts=(4,)
        ),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True},
    )

    def make_prepare(a4_flag, rows=tokens):
        def _prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x[:rows])
            b = state.bind(
                a=x[:rows],
                topk_ids=ids[:rows],
                topk_weights=wts[:rows],
                output=out,
                scratch=sc,
                input_scales_static=True,
                a4_prefill=a4_flag,
            )
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

        return _prep

    # Before preparation, supports_prequant_a4 returns False unless experts is supplied.
    assert not moe.supports_prequant_a4(plan_t1, tokens)
    assert moe.supports_prequant_a4(plan_t1, tokens, experts=experts)
    assert moe.supports_prequant_a4(plan_t1, split, experts=experts)
    assert not moe.supports_prequant_a4(plan_t1, 0, experts=experts)
    assert not moe.supports_prequant_a4(plan_t1, tokens + 1, experts=experts)
    assert not moe.supports_prequant_a4(plan_t2, tokens, experts=experts)
    assert not moe.supports_prequant_a4(plan_a16, tokens, experts=experts)
    assert not moe.supports_prequant_a4(plan_small, 4, experts=experts)
    assert moe.supports_prequant_a4(plan_multi, tokens, experts=experts)
    assert moe.supports_prequant_a4(plan_multi, 4, experts=experts)
    assert not moe.supports_prequant_a4(plan_multi, tokens + 1, experts=experts)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1, cache_dir=tmp_path
    ) as session:
        session.prepare(
            (
                plan_t1.request(name="t1", prepare_call=make_prepare(True)),
                plan_t2.request(name="t2", prepare_call=make_prepare(True)),
                plan_a16.request(name="a16", prepare_call=make_prepare(False)),
                plan_small.request(name="small", prepare_call=make_prepare(False, 4)),
                plan_multi.request(
                    name="multi",
                    prepare_calls={
                        m: make_prepare(m == tokens, m) for m in plan_multi.token_counts
                    },
                ),
            )
        )

        assert moe.supports_prequant_a4(plan_t1, tokens)
        assert moe.supports_prequant_a4(plan_t1, split)
        assert not moe.supports_prequant_a4(plan_t1, 0)
        assert not moe.supports_prequant_a4(plan_t1, tokens + 1)
        assert not moe.supports_prequant_a4(plan_t2, tokens)
        assert not moe.supports_prequant_a4(plan_a16, tokens)
        assert not moe.supports_prequant_a4(plan_small, 4)
        assert moe.supports_prequant_a4(plan_multi, tokens)
        assert moe.supports_prequant_a4(plan_multi, 4)
        assert not moe.supports_prequant_a4(plan_multi, tokens + 1)

        # Shard quantization + concat must be 100% bit-exact vs full quantization.
        xq_full = torch.empty((tokens, H // 8), dtype=torch.int32, device=device)
        xsf_full = torch.empty((tokens, H // 64), dtype=torch.int32, device=device)
        moe.prepared_moe_a4_quant_out(x, xq_full, xsf_full, plan_t1.handle)

        xq_s0 = torch.empty((split, H // 8), dtype=torch.int32, device=device)
        xsf_s0 = torch.empty((split, H // 64), dtype=torch.int32, device=device)
        xq_s1 = torch.empty((tokens - split, H // 8), dtype=torch.int32, device=device)
        xsf_s1 = torch.empty(
            (tokens - split, H // 64), dtype=torch.int32, device=device
        )
        moe.prepared_moe_a4_quant_out(
            x[:split].contiguous(), xq_s0, xsf_s0, plan_t1.handle
        )
        moe.prepared_moe_a4_quant_out(
            x[split:].contiguous(), xq_s1, xsf_s1, plan_t1.handle
        )
        torch.cuda.synchronize(device)
        assert torch.equal(torch.cat((xq_s0, xq_s1), dim=0), xq_full)
        assert torch.equal(torch.cat((xsf_s0, xsf_s1), dim=0), xsf_full)

        # Multi-capacity _FusedMoeCapacityState quantization on rows=4 must match prefix bit-exact.
        xq_m4 = torch.empty((4, H // 8), dtype=torch.int32, device=device)
        xsf_m4 = torch.empty((4, H // 64), dtype=torch.int32, device=device)
        moe.prepared_moe_a4_quant_out(
            x[:4].contiguous(), xq_m4, xsf_m4, plan_multi.handle
        )
        torch.cuda.synchronize(device)
        assert torch.equal(xq_m4, xq_full[:4])
        assert torch.equal(xsf_m4, xsf_full[:4])

        # Zero-row quantization is a safe no-op.
        moe.prepared_moe_a4_quant_out(
            torch.empty((0, H), dtype=torch.bfloat16, device=device),
            torch.empty((0, H // 8), dtype=torch.int32, device=device),
            torch.empty((0, H // 64), dtype=torch.int32, device=device),
            plan_t1.handle,
        )

        scratch_nbytes = plan_t1.scratch_specs()[0].nbytes
        sc_ref = torch.empty(scratch_nbytes, dtype=torch.uint8, device=device)
        sc_pre = torch.empty(scratch_nbytes, dtype=torch.uint8, device=device)
        out_ref = torch.empty_like(x)
        out_pre = torch.empty_like(x)

        moe.prepared_moe_out(
            x,
            wts,
            ids,
            out_ref,
            sc_ref,
            [],
            [],
            plan_t1.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            True,
        )
        moe.prepared_moe_a4_prequant_out(
            xq_full,
            xsf_full,
            wts,
            ids,
            out_pre,
            sc_pre,
            [],
            [],
            plan_t1.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_pre).all() and torch.count_nonzero(out_pre)
        assert torch.equal(out_pre, out_ref)

        # torch.compile(fullgraph=True) parity for both custom ops.
        a4_quant_op = moe.prepared_moe_a4_quant_out
        a4_prequant_op = moe.prepared_moe_a4_prequant_out
        t1_handle = int(plan_t1.handle)

        def _compiled_pipeline(inp, w_t, id_t):
            q = torch.empty(
                (inp.shape[0], H // 8), dtype=torch.int32, device=inp.device
            )
            sf = torch.empty(
                (inp.shape[0], H // 64), dtype=torch.int32, device=inp.device
            )
            a4_quant_op(inp, q, sf, t1_handle)
            out = torch.empty_like(inp)
            sc = torch.empty(scratch_nbytes, dtype=torch.uint8, device=inp.device)
            a4_prequant_op(
                q,
                sf,
                w_t,
                id_t,
                out,
                sc,
                [],
                [],
                t1_handle,
                True,
                None,
                None,
                None,
                None,
                None,
                False,
            )
            return out

        compiled = torch.compile(_compiled_pipeline, fullgraph=True)
        out_compiled = compiled(x, wts, ids)
        torch.cuda.synchronize(device)
        assert torch.equal(out_compiled, out_ref)

        # CUDA graph capture and 2x replay with mutated inputs and poisoned output/scratch.
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                moe.prepared_moe_a4_quant_out(x, xq_full, xsf_full, plan_t1.handle)
                moe.prepared_moe_a4_prequant_out(
                    xq_full,
                    xsf_full,
                    wts,
                    ids,
                    out_pre,
                    sc_pre,
                    [],
                    [],
                    plan_t1.handle,
                    True,
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                )
            for seed in (43, 44):
                nx, nids, nwts = _inputs(tokens, seed)
                x.copy_(nx)
                ids.copy_(nids)
                wts.copy_(nwts)
                moe.prepared_moe_out(
                    x,
                    wts,
                    ids,
                    out_ref,
                    sc_ref,
                    [],
                    [],
                    plan_t1.handle,
                    True,
                    None,
                    None,
                    None,
                    None,
                    None,
                    False,
                    True,
                )
                xq_full.fill_(0x5A5A5A5A)
                xsf_full.fill_(0x5A5A5A5A)
                out_pre.fill_(float("nan"))
                sc_pre.fill_(0x7F)
                torch.cuda.synchronize(device)
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert torch.equal(out_pre, out_ref)
        finally:
            graph.reset()

        # Fail-closed validation checks (standardized on ValueError).
        sc_a16 = torch.empty(
            plan_a16.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        sc_t2 = torch.empty(
            plan_t2.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        with pytest.raises(ValueError, match="terms==1"):
            moe.prepared_moe_a4_quant_out(x, xq_full, xsf_full, plan_t2.handle)
        with pytest.raises(ValueError, match="terms==1"):
            moe.prepared_moe_a4_quant_out(x, xq_full, xsf_full, plan_a16.handle)
        with pytest.raises(ValueError):
            moe.prepared_moe_a4_prequant_out(
                xq_full,
                xsf_full,
                wts,
                ids,
                out_pre,
                sc_a16,
                [],
                [],
                plan_a16.handle,
                True,
                None,
                None,
                None,
                None,
                None,
                False,
            )
        with pytest.raises(ValueError, match="terms == 1"):
            moe.prepared_moe_a4_prequant_out(
                xq_full,
                xsf_full,
                wts,
                ids,
                out_pre,
                sc_t2,
                [],
                [],
                plan_t2.handle,
                True,
                None,
                None,
                None,
                None,
                None,
                False,
            )
        state_t1 = plan_t1._prepared.state
        variant_t1 = (
            state_t1.for_tokens(tokens) if hasattr(state_t1, "for_tokens") else state_t1
        )
        state_t2 = plan_t2._prepared.state
        variant_t2 = (
            state_t2.for_tokens(tokens) if hasattr(state_t2, "for_tokens") else state_t2
        )
        state_a16 = plan_a16._prepared.state
        variant_a16 = (
            state_a16.for_tokens(tokens)
            if hasattr(state_a16, "for_tokens")
            else state_a16
        )
        a4_launches_t1 = variant_t1.w4a16_launches.a4_prefill

        # _FusedMoeState.bind fail-closed checks (must fail at bind() time, not run()).
        with pytest.raises(ValueError, match="must both be provided"):
            variant_t1.bind(
                a=out_pre,
                prequant_a4_x_q=xq_full,
                topk_weights=wts,
                topk_ids=ids,
                output=out_pre,
                scratch=(sc_pre,),
                input_scales_static=True,
                a4_prefill=True,
            )
        with pytest.raises(ValueError, match="must both be provided"):
            variant_t1.bind(
                a=out_pre,
                prequant_a4_x_sf=xsf_full,
                topk_weights=wts,
                topk_ids=ids,
                output=out_pre,
                scratch=(sc_pre,),
                input_scales_static=True,
                a4_prefill=True,
            )
        with pytest.raises(ValueError, match="MXFP8 prequant"):
            variant_t1.bind(
                a=out_pre,
                prequant_a_values=xq_full,
                prequant_a_scales=xsf_full,
                prequant_a4_x_q=xq_full,
                prequant_a4_x_sf=xsf_full,
                topk_weights=wts,
                topk_ids=ids,
                output=out_pre,
                scratch=(sc_pre,),
                input_scales_static=True,
                a4_prefill=True,
            )
        with pytest.raises(ValueError, match="active A4 prefill launch"):
            variant_a16.bind(
                a=out_pre,
                prequant_a4_x_q=xq_full,
                prequant_a4_x_sf=xsf_full,
                topk_weights=wts,
                topk_ids=ids,
                output=out_pre,
                scratch=(sc_a16,),
                input_scales_static=True,
                a4_prefill=False,
            )
        with pytest.raises(ValueError, match="terms == 1"):
            variant_t2.bind(
                a=out_pre,
                prequant_a4_x_q=xq_full,
                prequant_a4_x_sf=xsf_full,
                topk_weights=wts,
                topk_ids=ids,
                output=out_pre,
                scratch=(sc_t2,),
                input_scales_static=True,
                a4_prefill=True,
            )

        # Standalone run_w4a16_a4_quant negative checks (shape, dtype, alignment, overlap).
        with pytest.raises(ValueError, match="hidden mismatch"):
            run_w4a16_a4_quant(
                torch.empty((tokens, H // 2), dtype=torch.bfloat16, device=device),
                a1_gscale=a1g,
                x_q=xq_full,
                x_sf=xsf_full,
                launches=a4_launches_t1,
            )
        with pytest.raises(ValueError, match="a1_gscale"):
            run_w4a16_a4_quant(
                x,
                a1_gscale=torch.empty((0,), dtype=torch.float32, device=device),
                x_q=xq_full,
                x_sf=xsf_full,
                launches=a4_launches_t1,
            )
        with pytest.raises(ValueError, match="x_q must be contiguous"):
            run_w4a16_a4_quant(
                x,
                a1_gscale=a1g,
                x_q=xq_full[:, :-1].contiguous(),
                x_sf=xsf_full,
                launches=a4_launches_t1,
            )
        with pytest.raises(ValueError, match="x_sf must be contiguous"):
            run_w4a16_a4_quant(
                x,
                a1_gscale=a1g,
                x_q=xq_full,
                x_sf=xsf_full[:, :-1].contiguous(),
                launches=a4_launches_t1,
            )
        with pytest.raises(ValueError, match="CUDA BF16 input"):
            moe.prepared_moe_a4_quant_out(
                torch.tensor(1.0, dtype=torch.bfloat16, device=device),
                xq_full,
                xsf_full,
                plan_t1.handle,
            )
        with pytest.raises(ValueError, match="CUDA BF16 input"):
            run_w4a16_a4_quant(
                x.cpu(),
                a1_gscale=a1g.cpu(),
                x_q=xq_full.cpu(),
                x_sf=xsf_full.cpu(),
                launches=a4_launches_t1,
            )
        unaligned_xq_raw = torch.empty(
            tokens * (H // 8) + 1, dtype=torch.int32, device=device
        )
        unaligned_xq = unaligned_xq_raw[1:].view(tokens, H // 8)
        with pytest.raises(ValueError, match="16-byte aligned"):
            run_w4a16_a4_quant(
                x,
                a1_gscale=a1g,
                x_q=unaligned_xq,
                x_sf=xsf_full,
                launches=a4_launches_t1,
            )
        overlap_raw = torch.empty(tokens * (H // 8), dtype=torch.int32, device=device)
        with pytest.raises(ValueError, match="must not overlap"):
            run_w4a16_a4_quant(
                x,
                a1_gscale=a1g,
                x_q=overlap_raw.view(tokens, H // 8),
                x_sf=overlap_raw[: tokens * (H // 64)].view(tokens, H // 64),
                launches=a4_launches_t1,
            )

        # Direct run_w4a16_a4_prefill negative checks (alignment, overlap, tokens == 0).
        prepared_w = experts._impl.representation.value
        cache13_dir = torch.empty(
            tokens * TOPK * H, dtype=torch.bfloat16, device=device
        )
        cache2_dir = torch.empty(
            a4_launches_t1.scratch_bytes(tokens), dtype=torch.uint8, device=device
        )
        with pytest.raises(ValueError, match="16-byte aligned"):
            run_w4a16_a4_prefill(
                x,
                prepared_w,
                wts,
                ids,
                a1_gscale=a1g,
                a2_gscale=a2g,
                intermediate_cache13=cache13_dir,
                intermediate_cache2=cache2_dir,
                output=out_pre,
                launches=a4_launches_t1,
                prequant_x_q=unaligned_xq,
                prequant_x_sf=xsf_full,
            )
        aliased_xq = (
            cache2_dir[: tokens * (H // 8) * 4].view(torch.int32).view(tokens, H // 8)
        )
        with pytest.raises(ValueError, match="must not overlap"):
            run_w4a16_a4_prefill(
                x,
                prepared_w,
                wts,
                ids,
                a1_gscale=a1g,
                a2_gscale=a2g,
                intermediate_cache13=cache13_dir,
                intermediate_cache2=cache2_dir,
                output=out_pre,
                launches=a4_launches_t1,
                prequant_x_q=aliased_xq,
                prequant_x_sf=xsf_full,
            )
        zero_x = torch.empty((0, H), dtype=torch.bfloat16, device=device)
        zero_out = torch.empty((0, H), dtype=torch.bfloat16, device=device)
        zero_wts = torch.empty((0, TOPK), dtype=torch.float32, device=device)
        zero_ids = torch.empty((0, TOPK), dtype=torch.int32, device=device)
        assert (
            run_w4a16_a4_prefill(
                zero_x,
                prepared_w,
                zero_wts,
                zero_ids,
                a1_gscale=a1g,
                a2_gscale=a2g,
                intermediate_cache13=cache13_dir,
                intermediate_cache2=cache2_dir,
                output=zero_out,
                launches=a4_launches_t1,
            )
            is zero_out
        )
        assert (
            run_w4a16_a4_prefill(
                zero_x,
                prepared_w,
                zero_wts,
                zero_ids,
                a1_gscale=a1g,
                a2_gscale=a2g,
                intermediate_cache13=cache13_dir,
                intermediate_cache2=cache2_dir,
                output=zero_out,
                launches=a4_launches_t1,
                prequant_x_q=torch.empty((0, H // 8), dtype=torch.int32, device=device),
                prequant_x_sf=torch.empty(
                    (0, H // 64), dtype=torch.int32, device=device
                ),
            )
            is zero_out
        )

    # Released plans must report False after session exit.
    assert not moe.supports_prequant_a4(plan_t1, tokens)


@pytest.mark.parametrize("intermediate_size", [256, 320])
@pytest.mark.parametrize("terms", [1, 2])
@pytest.mark.parametrize("fast_math", [False, True])
def test_a4_prefill_block_m64_matches_block_m128_bit_exact(
    intermediate_size, terms, fast_math
):
    """block_m=64 (2 CTAs/SM, 8-warp FC1 store, dead odd-slot MMA skip on I=320)
    matches block_m=128 bit-exact across I in {256, 320}, terms in {1, 2}, and fast_math.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        a4_prefill_scratch_bytes,
        compile_w4a16_a4_prefill,
        run_w4a16_a4_prefill,
    )

    tokens = 131
    case = _make_case(57, intermediate_size=intermediate_size)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=False)
    prepared = experts._impl.representation.value
    x, ids, wts = _inputs(tokens, 58)
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    max_smem = int(getattr(props, "shared_memory_per_block_optin", 101376))

    launches_64 = compile_w4a16_a4_prefill(
        tokens=tokens,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=intermediate_size,
        num_experts=E,
        sms=sms,
        ordinal=ordinal,
        fast_math=fast_math,
        terms=terms,
        block_m=64,
        csf_inline_scales=False,
        max_shared_mem=max_smem,
    )
    launches_128 = compile_w4a16_a4_prefill(
        tokens=tokens,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=intermediate_size,
        num_experts=E,
        sms=sms,
        ordinal=ordinal,
        fast_math=fast_math,
        terms=terms,
        block_m=128,
        csf_inline_scales=False,
        max_shared_mem=max_smem,
    )
    assert launches_64.block_m == 64
    assert launches_128.block_m == 128
    if terms == 1:
        assert launches_64.grid == sms * 2
    assert launches_128.grid == sms

    cache13 = torch.empty(tokens * TOPK * H, dtype=torch.bfloat16, device=device)
    scratch_bytes = max(
        a4_prefill_scratch_bytes(
            tokens=tokens,
            topk=TOPK,
            hidden_size=H,
            intermediate_size=intermediate_size,
            num_experts=E,
            terms=terms,
            block_m=64,
        ),
        a4_prefill_scratch_bytes(
            tokens=tokens,
            topk=TOPK,
            hidden_size=H,
            intermediate_size=intermediate_size,
            num_experts=E,
            terms=terms,
            block_m=128,
        ),
    )
    cache2 = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
    out_64 = torch.empty_like(x)
    out_128 = torch.empty_like(x)

    cache13.view(torch.uint8).fill_(0x7F)
    cache2.fill_(0x7F)
    out_64.fill_(float("nan"))
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=out_64,
        launches=launches_64,
    )
    cache13.view(torch.uint8).fill_(0x7F)
    cache2.fill_(0x7F)
    out_128.fill_(float("nan"))
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=out_128,
        launches=launches_128,
    )
    torch.cuda.synchronize(device)
    assert torch.isfinite(out_64).all() and torch.count_nonzero(out_64)
    assert torch.equal(out_64, out_128)


@pytest.mark.parametrize("capacity,expected_block_m", [(256, 64), (320, 128)])
def test_a4_prefill_inline_csf_i320_prequant_and_fail_closed(
    capacity, expected_block_m, monkeypatch, tmp_path
):
    """Inline CSF + I=320 half-slab + block_m in {64, 128} matches dense bit-exact
    on both standard and prequantized A4 prefill, preserves the inline contract
    regardless of scales_expanded, and fails closed on scale-mode mismatches.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x.moe import fused_moe as moe
    from b12x.moe.fused_moe._impl import b12x_moe_fp4
    from b12x.preparation import PreparationSession, PreparedCall

    intermediate_size = 320
    tokens = 131
    case = _make_case(67, intermediate_size=intermediate_size)
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=replace(case["plan"].activation, a4_prefill=True),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    dense_experts = _prepare(case, a1g, a2g, csf=False)
    csf_experts = _prepare(case, a1g, a2g, csf=True)
    x, ids, wts = _inputs(tokens, 68)

    plan_dense = moe.plan_execution(
        experts=dense_experts,
        capacity=moe.ExecutionCapacity(max_tokens=capacity, top_k=TOPK),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
    )
    plan_csf = moe.plan_execution(
        experts=csf_experts,
        capacity=moe.ExecutionCapacity(max_tokens=capacity, top_k=TOPK),
        routing=moe.RoutingSpec(deterministic_output=True),
        invocation={"fast_math": True, "a4_prefill": True, "a4_prefill_terms": 1},
    )

    def make_prepare():
        def _prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=device)
                for s in state.scratch.scratch_specs()
            )
            out = torch.empty_like(x)
            b = state.bind(
                a=x,
                topk_ids=ids,
                topk_weights=wts,
                output=out,
                scratch=sc,
                input_scales_static=True,
                a4_prefill=True,
            )
            return PreparedCall(run=lambda: state.run(b), output=out, owners=(sc, b))

        return _prep

    def reject_expansion(*args, **kwargs):
        raise AssertionError(
            "Inline CSF A4 prefill must not invoke CSF scale expansion"
        )

    monkeypatch.setattr(Nvfp4CsfDecoder, "decode", reject_expansion)

    with PreparationSession(
        device=device, autotune=False, compile_workers=1, cache_dir=tmp_path
    ) as session:
        session.prepare(
            (
                plan_dense.request(name="dense", prepare_call=make_prepare()),
                plan_csf.request(name="csf", prepare_call=make_prepare()),
            )
        )
        csf_state = plan_csf._prepared.state
        csf_launches = csf_state.w4a16_launches.a4_prefill
        assert csf_launches is not None
        assert csf_launches.block_m == expected_block_m
        assert csf_launches.csf_inline_scales is True
        assert moe.supports_prequant_a4(plan_csf, tokens)
        assert not moe.uses_expanded_nvfp4_scales(
            plan_csf, num_tokens=tokens, a4_prefill=True, scales_expanded=False
        )
        assert not moe.uses_expanded_nvfp4_scales(
            plan_csf, num_tokens=tokens, a4_prefill=True, scales_expanded=True
        )

        # Inline plans remain inline regardless of scales_expanded (api.py contract).
        sc_check = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan_csf.scratch_specs()
        )
        out_expanded_flag = torch.empty_like(x)
        expanded_flag_binding = csf_state.bind(
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=out_expanded_flag,
            scratch=sc_check,
            input_scales_static=True,
            a4_prefill=True,
            scales_expanded=True,
        )
        assert expanded_flag_binding.a4_prefill_launches is csf_launches

        packed_csf = csf_experts._impl.representation.value
        for buf in (packed_csf.w13_scale, packed_csf.w2_scale):
            buf.view(torch.uint8).fill_(0x7F)

        sc_dense = torch.empty(
            plan_dense.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        sc_csf = torch.empty(
            plan_csf.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        out_dense = torch.empty_like(x)
        out_csf = torch.empty_like(x)
        out_pre = torch.empty_like(x)
        out_pre_expanded = torch.empty_like(x)
        xq = torch.empty((tokens, H // 8), dtype=torch.int32, device=device)
        xsf = torch.empty((tokens, H // 64), dtype=torch.int32, device=device)

        moe.prepared_moe_out(
            x,
            wts,
            ids,
            out_dense,
            sc_dense,
            [],
            [],
            plan_dense.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            True,
        )
        moe.prepared_moe_out(
            x,
            wts,
            ids,
            out_csf,
            sc_csf,
            [],
            [],
            plan_csf.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            True,
        )
        csf_state.run(expanded_flag_binding)
        moe.prepared_moe_a4_quant_out(x, xq, xsf, plan_csf.handle)
        moe.prepared_moe_a4_prequant_out(
            xq,
            xsf,
            wts,
            ids,
            out_pre,
            sc_csf,
            [],
            [],
            plan_csf.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
        )
        moe.prepared_moe_a4_prequant_out(
            xq,
            xsf,
            wts,
            ids,
            out_pre_expanded,
            sc_csf,
            [],
            [],
            plan_csf.handle,
            True,
            None,
            None,
            None,
            None,
            None,
            True,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(out_csf).all() and torch.count_nonzero(out_csf)
        assert torch.equal(out_csf, out_dense)
        assert torch.equal(out_expanded_flag, out_dense)
        assert torch.equal(out_pre, out_dense)
        assert torch.equal(out_pre_expanded, out_dense)
        for buf in (packed_csf.w13_scale, packed_csf.w2_scale):
            assert torch.all(buf.view(torch.uint8) == 0x7F)

        # Fail-closed inline-vs-expanded CSF guards in b12x_moe_fp4.
        bad_inline_binding = replace(
            expanded_flag_binding,
            a4_prefill_launches=replace(csf_launches, csf_inline_scales=False),
        )
        with pytest.raises(RuntimeError, match="expanded-scale launch received"):
            b12x_moe_fp4(binding=bad_inline_binding)

        dense_state = plan_dense._prepared.state
        dense_launches = dense_state.w4a16_launches.a4_prefill
        dense_binding = dense_state.bind(
            a=x,
            topk_ids=ids,
            topk_weights=wts,
            output=out_dense,
            scratch=(sc_dense,),
            input_scales_static=True,
            a4_prefill=True,
        )
        bad_dense_binding = replace(
            dense_binding,
            a4_prefill_launches=replace(dense_launches, csf_inline_scales=True),
        )
        with pytest.raises(RuntimeError, match="without compressed scale storage"):
            b12x_moe_fp4(binding=bad_dense_binding)

        # Invalid prequant A4 inputs on an expanded-CSF binding must raise ValueError
        # before experts.nvfp4_csf.decode is invoked.
        expanded_plan = replace(
            expanded_flag_binding.execution_plan,
            decode_config=replace(
                expanded_flag_binding.execution_plan.decode_config,
                csf_inline_scales=False,
            ),
        )
        bad_prequant_before_decode = replace(
            expanded_flag_binding,
            execution_plan=expanded_plan,
            scales_expanded=False,
            a4_prefill_launches=replace(csf_launches, csf_inline_scales=False),
            prequant_a4_x_q=xq[:, :-1].contiguous(),
            prequant_a4_x_sf=xsf,
        )
        with pytest.raises(ValueError, match="prequant_x_q must be contiguous"):
            b12x_moe_fp4(binding=bad_prequant_before_decode)
        for buf in (packed_csf.w13_scale, packed_csf.w2_scale):
            assert torch.all(buf.view(torch.uint8) == 0x7F)


def test_a4_prefill_ctor_and_low_smem_validation():
    """A4PackedPrefillGemm constructor rejects invalid tile/occupancy settings and
    compile_w4a16_a4_prefill falls back to min_blocks_per_mp=1 under tight SMEM.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        A4PackedPrefillGemm,
        compile_w4a16_a4_prefill,
    )

    with pytest.raises(ValueError, match="block_m must be 64 or 128"):
        A4PackedPrefillGemm(
            phase="fc1", hidden_size=H, intermediate_size=I, top_k=TOPK, block_m=32
        )
    with pytest.raises(ValueError, match="positive num_experts"):
        A4PackedPrefillGemm(
            phase="fc1",
            hidden_size=H,
            intermediate_size=I,
            top_k=TOPK,
            csf_inline_scales=True,
            num_experts=0,
        )
    with pytest.raises(ValueError, match="warps must be 8 or 16"):
        A4PackedPrefillGemm(
            phase="fc1", hidden_size=H, intermediate_size=I, top_k=TOPK, warps=4
        )
    with pytest.raises(ValueError, match="min_blocks_per_mp must be >= 1"):
        A4PackedPrefillGemm(
            phase="fc1",
            hidden_size=H,
            intermediate_size=I,
            top_k=TOPK,
            min_blocks_per_mp=0,
        )

    device = require_b12x()
    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    with pytest.raises(ValueError, match="min_blocks_per_mp must be >= 1"):
        compile_w4a16_a4_prefill(
            tokens=128,
            topk=TOPK,
            hidden_size=H,
            intermediate_size=I,
            num_experts=E,
            sms=sms,
            ordinal=ordinal,
            fast_math=True,
            block_m=64,
            min_blocks_per_mp=0,
        )
    low_smem_launches = compile_w4a16_a4_prefill(
        tokens=128,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=I,
        num_experts=E,
        sms=sms,
        ordinal=ordinal,
        fast_math=True,
        terms=1,
        block_m=64,
        max_shared_mem=65536,
    )
    assert low_smem_launches.block_m == 64
    assert low_smem_launches.grid == sms


def test_declared_query_supports_prequant_a4_allows_zero_route_num_experts():
    """Separate-router models populate ExecutionCapacity.route_num_experts == 0
    when no expert-map remapping is active; _declared_query_supports_prequant_a4
    must accept 0 and None identically while rejecting nonzero mismatches.
    """
    from types import SimpleNamespace

    from b12x.moe.fused_moe._binding_ops import _declared_query_supports_prequant_a4

    def _make_query(route_num_experts):
        return SimpleNamespace(
            num_tokens=128,
            quant_mode="w4a16",
            a4_prefill=True,
            output_layout="token",
            apply_router_weight_on_input=False,
            collect_activation_amax=False,
            route_num_experts=route_num_experts,
            num_experts=512,
            controls={"w4a16_a4_prefill_enabled": True, "w4a16_a4_prefill_terms": 1},
            w4a16_weight_layout="packed",
            w4a16_scale_format="e4m3_k16",
            activation="silu",
            swiglu_limit=None,
            io_dtype="bfloat16",
            hidden_size=2560,
            intermediate_size=640,
            top_k=8,
            routed_rows=128 * 8,
        )

    assert _declared_query_supports_prequant_a4(_make_query(0), 128) is True
    assert _declared_query_supports_prequant_a4(_make_query(None), 128) is True
    assert _declared_query_supports_prequant_a4(_make_query(512), 128) is True
    assert _declared_query_supports_prequant_a4(_make_query(513), 128) is False


def test_a4_prefill_disjoint_aux_copy_predicate_and_b_offset():
    """disjoint_aux_copy activates solely on (block_m=64, terms=1, warps=8, expanded)
    for both fused_topk_sum=False and True, and the single-entry b_desc constant
    offsets match the second copy for all tids.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import A4PackedPrefillGemm

    matrix = [
        (64, 1, 8, False, True),
        (128, 1, 8, False, False),
        (64, 2, 8, False, False),
        (64, 1, 16, False, False),
        (64, 1, 8, True, False),
    ]
    for phase, fused_sum in (("fc1", False), ("fc2", False), ("fc2", True)):
        for block_m, terms, warps, csf_inline, expected in matrix:
            gemm = A4PackedPrefillGemm(
                phase=phase,
                hidden_size=H,
                intermediate_size=320,
                top_k=TOPK,
                terms=terms,
                warps=warps,
                block_m=block_m,
                csf_inline_scales=csf_inline,
                num_experts=E if csf_inline else 0,
                fused_topk_sum=fused_sum,
            )
            assert gemm.disjoint_aux_copy is expected

        for inter in (64, 256, 320):
            gemm = A4PackedPrefillGemm(
                phase=phase,
                hidden_size=2560,
                intermediate_size=inter,
                top_k=10,
                terms=1,
                warps=8,
                block_m=64,
                csf_inline_scales=False,
                fused_topk_sum=fused_sum,
            )
            assert gemm.disjoint_aux_copy is True
            assert gemm.threads == 256
            assert gemm.route_bytes == 256
            if fused_sum:
                assert gemm.weight_off == 46080
                assert gemm.route_off == 46336
                assert gemm.shared_bytes == 46592
            else:
                assert gemm.route_off == 46080
                assert gemm.shared_bytes == 46336

    # Verify collapsed single-entry b_desc second-copy offsets (tid + 256) for 8 warps.
    for size_n in (128, 512, 640, 2560):
        n64_chunks = size_n // 64
        for tid in range(256):
            idx0, idx1 = tid, tid + 256
            k0, k1 = idx0 >> 7, idx1 >> 7
            c0, c1 = (idx0 >> 5) & 3, (idx1 >> 5) & 3
            v0, v1 = idx0 & 31, idx1 & 31
            assert k1 - k0 == 2
            assert c1 == c0
            assert v1 == v0
            assert (k1 & 1) == (k0 & 1)
            smem0 = ((k0 * 4 + c0) << 9) + ((v0 ^ (k0 & 1)) << 4)
            smem1 = ((k1 * 4 + c1) << 9) + ((v1 ^ (k1 & 1)) << 4)
            assert smem1 - smem0 == 4096
            gmem0 = k0 * n64_chunks * 512 + v0 * 16
            gmem1 = k1 * n64_chunks * 512 + v1 * 16
            assert gmem1 - gmem0 == 2 * n64_chunks * 512


@pytest.mark.parametrize(
    "intermediate_size,warps,terms",
    [
        (320, 8, 1),
        (64, 8, 1),
        (320, 16, 1),
        (256, 8, 2),
    ],
)
def test_a4_prefill_disjoint_aux_copy_and_route_reuse_parity(
    intermediate_size, warps, terms, monkeypatch, tmp_path
):
    """disjoint_aux_copy, minimal k_tiles=1 (I=64), warps=16, and terms=2 match
    block_m=128 bit-exact and float64 emulation under odd M, ragged skewed routing,
    and forced multi-tile persistent route_base reuse (sms=1).
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        a4_prefill_scratch_bytes,
        compile_w4a16_a4_prefill,
        run_w4a16_a4_prefill,
    )

    tokens = 131
    routes = tokens * TOPK
    # Ragged routing: multi-block expert (145 routes = 2 full + 17 partial),
    # exact full block (64), partial blocks (17, 1, 35), and empty experts (5..7).
    counts = (145, 64, 17, 1, routes - (145 + 64 + 17 + 1))
    flat_ids = torch.cat(
        [
            torch.full((c,), e, dtype=torch.int32, device=device)
            for e, c in enumerate(counts)
        ]
    )
    perm_gen = torch.Generator(device=device).manual_seed(701 + intermediate_size)
    ids = flat_ids[torch.randperm(routes, device=device, generator=perm_gen)].view(
        tokens, TOPK
    )
    ids = ids.contiguous()

    case = _make_case(
        703 + intermediate_size + warps + terms, intermediate_size=intermediate_size
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=False)
    prepared = experts._impl.representation.value
    x, _, wts = _inputs(tokens, 709 + intermediate_size)
    props = torch.cuda.get_device_properties(device)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    max_smem = int(getattr(props, "shared_memory_per_block_optin", 101376))

    # sms=1 forces each persistent CTA across multiple blocks and n_tiles.
    launches_cand = compile_w4a16_a4_prefill(
        tokens=tokens,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=intermediate_size,
        num_experts=E,
        sms=1,
        ordinal=ordinal,
        fast_math=False,
        terms=terms,
        warps=warps,
        block_m=64,
        csf_inline_scales=False,
        max_shared_mem=max_smem,
    )
    launches_ref = compile_w4a16_a4_prefill(
        tokens=tokens,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=intermediate_size,
        num_experts=E,
        sms=1,
        ordinal=ordinal,
        fast_math=False,
        terms=terms,
        warps=8,
        block_m=128,
        csf_inline_scales=False,
        max_shared_mem=max_smem,
    )
    if terms == 1 and warps == 8 and max_smem >= 96256:
        assert launches_cand.grid == 2
    else:
        assert launches_cand.grid == 1

    cache13 = torch.empty(routes * H, dtype=torch.bfloat16, device=device)
    scratch_bytes = max(
        a4_prefill_scratch_bytes(
            tokens=tokens,
            topk=TOPK,
            hidden_size=H,
            intermediate_size=intermediate_size,
            num_experts=E,
            terms=terms,
            block_m=bm,
        )
        for bm in (64, 128)
    )
    cache2 = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)

    def _run(launches):
        out = torch.full_like(x, float("nan"))
        cache13.view(torch.uint8).fill_(0x7F)
        cache2.fill_(0x7F)
        run_w4a16_a4_prefill(
            x,
            prepared,
            wts,
            ids,
            a1_gscale=a1g,
            a2_gscale=a2g,
            intermediate_cache13=cache13,
            intermediate_cache2=cache2,
            output=out,
            launches=launches,
        )
        return out

    out_cand_1 = _run(launches_cand)
    out_cand_2 = _run(launches_cand)
    out_ref = _run(launches_ref)
    torch.cuda.synchronize(device)

    assert torch.isfinite(out_cand_1).all() and torch.count_nonzero(out_cand_1)
    assert torch.equal(out_cand_1, out_cand_2)
    assert torch.equal(out_cand_1, out_ref)

    expected = _emulate(case, x, ids, wts, a1g, a2g, terms)
    rel = ((out_cand_1.double() - expected).norm() / expected.norm()).item()
    assert rel < 4e-3, rel


@pytest.mark.parametrize("min_blocks_per_mp", [1, 2])
def test_a4_prefill_fused_topk_sum_disjoint_aux_copy_and_persistent_reuse(
    min_blocks_per_mp, monkeypatch, tmp_path
):
    """fused_topk_sum=True with disjoint_aux_copy=True (block_m=64, expanded),
    pre-staged weight_base, and in-place route_base conversion matches both
    deterministic A4 prefill and float64 emulation under odd M, ragged skewed
    routing, and forced persistent multi-tile reuse (sms=1).
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        a4_prefill_scratch_bytes,
        compile_w4a16_a4_prefill,
        run_w4a16_a4_prefill,
    )

    tokens, intermediate_size = 131, 320
    routes = tokens * TOPK
    counts = (145, 64, 17, 1, routes - (145 + 64 + 17 + 1))
    flat_ids = torch.cat(
        [
            torch.full((c,), e, dtype=torch.int32, device=device)
            for e, c in enumerate(counts)
        ]
    )
    perm_gen = torch.Generator(device=device).manual_seed(751 + min_blocks_per_mp)
    ids = flat_ids[torch.randperm(routes, device=device, generator=perm_gen)].view(
        tokens, TOPK
    )
    ids = ids.contiguous()

    case = _make_case(757 + min_blocks_per_mp, intermediate_size=intermediate_size)
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=False)
    prepared = experts._impl.representation.value
    x, _, wts = _inputs(tokens, 761 + min_blocks_per_mp)
    props = torch.cuda.get_device_properties(device)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    max_smem = int(getattr(props, "shared_memory_per_block_optin", 101376))

    common = dict(
        tokens=tokens,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=intermediate_size,
        num_experts=E,
        sms=1,
        ordinal=ordinal,
        fast_math=False,
        terms=1,
        warps=8,
        block_m=64,
        csf_inline_scales=False,
        min_blocks_per_mp=min_blocks_per_mp,
        max_shared_mem=max_smem,
    )
    launches_det = compile_w4a16_a4_prefill(**common, fused_topk_sum=False)
    launches_fused = compile_w4a16_a4_prefill(**common, fused_topk_sum=True)
    assert launches_fused.grid == min_blocks_per_mp
    assert launches_fused.topk_sum == {}
    assert launches_det.topk_sum and all(
        item.discard_input for item in launches_det.topk_sum.values()
    )

    scratch_bytes = a4_prefill_scratch_bytes(
        tokens=tokens,
        topk=TOPK,
        hidden_size=H,
        intermediate_size=intermediate_size,
        num_experts=E,
        terms=1,
        block_m=64,
    )
    cache13 = torch.empty(routes * H, dtype=torch.bfloat16, device=device)
    cache2 = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
    out_det = torch.full_like(x, float("nan"))
    out_fused = torch.full_like(x, float("nan"))

    cache13.view(torch.uint8).fill_(0x7F)
    cache2.fill_(0x7F)
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=cache13,
        intermediate_cache2=cache2,
        output=out_det,
        launches=launches_det,
    )
    cache2.fill_(0x7F)
    run_w4a16_a4_prefill(
        x,
        prepared,
        wts,
        ids,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=torch.empty((0,), dtype=torch.bfloat16, device=device),
        intermediate_cache2=cache2,
        output=out_fused,
        launches=launches_fused,
    )
    torch.cuda.synchronize(device)

    assert torch.isfinite(out_fused.float()).all() and out_fused.float().abs().max() > 0
    expected = _emulate(case, x, ids, wts, a1g, a2g, 1)
    rel_ref = ((out_fused.double() - expected).norm() / expected.norm()).item()
    rel_det = (
        (out_fused.double() - out_det.double()).norm() / out_det.double().norm()
    ).item()
    max_abs = (out_fused.float() - out_det.float()).abs().max().item()
    scale = out_det.float().abs().max().item()
    assert rel_ref < 6e-3, rel_ref
    assert rel_det < 6e-3, rel_det
    assert max_abs < 0.03 * scale, (max_abs, scale)


def test_w4a16_topk_sum_discard_input_tiling_and_cache_key(monkeypatch):
    """W4A16TopKSumKernel(discard_input=True) enforces 128B/warp-aligned convergent
    tiling across every while-loop iteration for hidden_size % 256 == 0 (preserving
    vec8_tiles_h=2 prefill tiling), falls back cleanly otherwise, and isolates
    compile_w4a16_topk_sum cache keys across (m, discard_input, vec8_tiles_h).
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.moe._shared.kernels.w4a16.kernel import sum_launch
    from b12x.moe._shared.kernels.w4a16.kernel.sum import W4A16TopKSumKernel

    for hidden in (256, 512, 768, 1792, 2048, 2304, 2560, 2816, 4096, 5120, 5376):
        packs = hidden // 8
        for req_tiles_h in (None, 2, 14):
            if req_tiles_h is not None and req_tiles_h > packs:
                continue
            k = W4A16TopKSumKernel(
                topk=10,
                hidden_size=hidden,
                vec8_tiles_h=req_tiles_h,
                discard_input=True,
            )
            assert k.discard_input_l2 is True
            assert k.vec8_packs_per_tile % 32 == 0
            assert k.vec8_threads == min(k.vec8_packs_per_tile, 256)
            assert k.vec8_threads % 32 == 0
            assert (
                k.vec8_tiles_h
                == (packs + k.vec8_packs_per_tile - 1) // k.vec8_packs_per_tile
            )
            if req_tiles_h is None:
                want_ppt = 64 if packs >= 256 else 32
                assert k.vec8_packs_per_tile == want_ppt
            elif req_tiles_h == 2 and hidden >= 2048:
                assert k.vec8_tiles_h == 2
            assert (hidden * 2) % 128 == 0

            seen_lines: set[int] = set()
            for bidy in range(k.vec8_tiles_h):
                tile_start = bidy * k.vec8_packs_per_tile
                tile_end = min(tile_start + k.vec8_packs_per_tile, packs)
                iters = (
                    (k.vec8_packs_per_tile + k.vec8_threads - 1) // k.vec8_threads
                ) + 1
                for it in range(iters):
                    for warp in range(k.vec8_threads // 32):
                        base_pack = tile_start + it * k.vec8_threads + warp * 32
                        active = [base_pack + lane < tile_end for lane in range(32)]
                        assert all(active) or not any(active)
                        if all(active):
                            for lane in range(0, 32, 8):
                                pack = base_pack + lane
                                assert (pack * 16) % 128 == 0
                                assert pack + 8 <= tile_end <= packs
                                line = (pack * 16) // 128
                                assert line not in seen_lines
                                seen_lines.add(line)
            assert seen_lines == set(range((hidden * 2) // 128))

    # Spot-check key prefill vec8_tiles_h=2 and over-fine override geometries.
    k2304_v2 = W4A16TopKSumKernel(
        topk=10, hidden_size=2304, vec8_tiles_h=2, discard_input=True
    )
    assert (
        k2304_v2.vec8_tiles_h,
        k2304_v2.vec8_packs_per_tile,
        k2304_v2.vec8_threads,
    ) == (
        2,
        160,
        160,
    )
    k2560_v2 = W4A16TopKSumKernel(
        topk=10, hidden_size=2560, vec8_tiles_h=2, discard_input=True
    )
    assert (
        k2560_v2.vec8_tiles_h,
        k2560_v2.vec8_packs_per_tile,
        k2560_v2.vec8_threads,
    ) == (
        2,
        160,
        160,
    )
    k5376_v2 = W4A16TopKSumKernel(
        topk=10, hidden_size=5376, vec8_tiles_h=2, discard_input=True
    )
    assert (
        k5376_v2.vec8_tiles_h,
        k5376_v2.vec8_packs_per_tile,
        k5376_v2.vec8_threads,
    ) == (
        2,
        352,
        256,
    )
    k2560_v14 = W4A16TopKSumKernel(
        topk=10, hidden_size=2560, vec8_tiles_h=14, discard_input=True
    )
    assert (
        k2560_v14.vec8_tiles_h,
        k2560_v14.vec8_packs_per_tile,
        k2560_v14.vec8_threads,
    ) == (10, 32, 32)

    # vec8_tiles_h validation runs before discard_input_l2 tiling.
    for bad in (0, -1, False, True, 321):
        with pytest.raises(ValueError, match="vec8_tiles_h"):
            W4A16TopKSumKernel(
                topk=10, hidden_size=2560, vec8_tiles_h=bad, discard_input=True
            )

    for hidden, req in (
        (8, None),
        (64, None),
        (128, None),
        (192, None),
        (384, None),
        (640, None),
        (2056, 2),
        (2432, 2),
    ):
        k_keep = W4A16TopKSumKernel(
            topk=10, hidden_size=hidden, vec8_tiles_h=req, discard_input=False
        )
        k_disc = W4A16TopKSumKernel(
            topk=10, hidden_size=hidden, vec8_tiles_h=req, discard_input=True
        )
        assert k_disc.discard_input_l2 is False
        assert (
            k_disc.vec8_tiles_h,
            k_disc.vec8_packs_per_tile,
            k_disc.vec8_threads,
        ) == (
            k_keep.vec8_tiles_h,
            k_keep.vec8_packs_per_tile,
            k_keep.vec8_threads,
        )

    k_default = W4A16TopKSumKernel(topk=10, hidden_size=2560, discard_input=False)
    assert k_default.discard_input_l2 is False
    assert (
        k_default.vec8_tiles_h,
        k_default.vec8_packs_per_tile,
        k_default.vec8_threads,
    ) == (14, 23, 64)

    assert (
        W4A16TopKSumKernel(
            topk=10, hidden_size=2560, float32_output=True, discard_input=True
        ).discard_input_l2
        is False
    )
    assert (
        W4A16TopKSumKernel(
            topk=10,
            hidden_size=2560,
            element_dtype="fp16",
            full_rotation=True,
            num_experts=8,
            discard_input=True,
        ).discard_input_l2
        is False
    )
    assert (
        W4A16TopKSumKernel(
            topk=33, hidden_size=2560, discard_input=True
        ).discard_input_l2
        is False
    )

    recorded = []

    def _fake_compile(kernel, *_args, compile_spec, **_kwargs):
        sentinel = object()
        recorded.append((kernel, compile_spec, sentinel))
        return sentinel

    monkeypatch.setattr(sum_launch, "_SUM_CACHE", {})
    monkeypatch.setattr(sum_launch, "b12x_compile", _fake_compile)
    monkeypatch.setattr(sum_launch, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(
        sum_launch, "attach_programs", lambda target, *_a, **_kw: target
    )

    res_64_keep = sum_launch.compile_w4a16_topk_sum(
        m=64, topk=10, hidden_size=2560, apply_topk_weights=True, discard_input=False
    )
    res_64_disc = sum_launch.compile_w4a16_topk_sum(
        m=64, topk=10, hidden_size=2560, apply_topk_weights=True, discard_input=True
    )
    res_128_keep = sum_launch.compile_w4a16_topk_sum(
        m=128, topk=10, hidden_size=2560, apply_topk_weights=True, discard_input=False
    )
    res_128_disc = sum_launch.compile_w4a16_topk_sum(
        m=128, topk=10, hidden_size=2560, apply_topk_weights=True, discard_input=True
    )
    res_128_disc_hit = sum_launch.compile_w4a16_topk_sum(
        m=256, topk=10, hidden_size=2560, apply_topk_weights=True, discard_input=True
    )
    assert len(recorded) == 4
    assert [entry[0].discard_input_l2 for entry in recorded] == [
        False,
        True,
        False,
        True,
    ]
    assert [entry[0].vec8_tiles_h for entry in recorded] == [14, 5, 2, 2]
    assert all(
        entry[1].kernel_id == "moe.w4a16.topk_sum" and entry[1].version == 13
        for entry in recorded
    )
    assert len({entry[1].hash_key for entry in recorded}) == 4
    assert len({entry[1].json_key for entry in recorded}) == 4
    assert (res_64_keep.vec8_tiles_h, res_64_keep.discard_input) == (None, False)
    assert (res_64_disc.vec8_tiles_h, res_64_disc.discard_input) == (None, True)
    assert (res_128_keep.vec8_tiles_h, res_128_keep.discard_input) == (2, False)
    assert (res_128_disc.vec8_tiles_h, res_128_disc.discard_input) == (2, True)
    assert (res_128_disc_hit.vec8_tiles_h, res_128_disc_hit.discard_input) == (2, True)
    assert (
        len(
            {
                res_64_keep.compiled,
                res_64_disc.compiled,
                res_128_keep.compiled,
                res_128_disc.compiled,
            }
        )
        == 4
    )
    assert res_128_disc_hit.compiled is res_128_disc.compiled

    cpu_fc2 = torch.empty((1, 10, 2560), dtype=torch.bfloat16)
    cpu_out = torch.empty((1, 2560), dtype=torch.bfloat16)
    cpu_wts = torch.ones((1, 10), dtype=torch.float32)
    cpu_ids = torch.zeros((1, 10), dtype=torch.int32)
    for launch_kwargs in ({}, {"allow_discard_input": False}):
        with pytest.raises(ValueError, match="allow_discard_input=True"):
            sum_launch._w4a16_topk_sum_launch_flat(
                cpu_fc2,
                cpu_out,
                1,
                10,
                2560,
                "bf16",
                0,
                num_experts=8,
                topk_weights=cpu_wts,
                route_expert_ids=cpu_ids,
                launcher=res_128_disc,
                **launch_kwargs,
            )


@pytest.mark.parametrize("hidden_size", [2560, 2304])
@pytest.mark.parametrize("rows", [17, 128])
def test_w4a16_topk_sum_discard_input_edges(hidden_size, rows, monkeypatch, tmp_path):
    """W4A16TopKSumKernel(discard_input=True) matches discard_input=False bit-exact
    across H=2560 and odd-512 H=2304 for both decode (m=17) and prefill vec8_tiles_h=2
    (m=128) paths, covering duplicate expert IDs, n_act==0 (all -1/OOB), 4B-aligned
    output, and 32B-unaligned (% 128 != 0) discard_ok==0 fallback, while
    discard_input=False remains non-destructive.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
        _w4a16_topk_sum_launch_flat,
        compile_w4a16_topk_sum,
    )

    topk, experts = 10, 8
    gen = torch.Generator(device=device).manual_seed(809 + hidden_size + rows)
    ids = torch.randint(
        -2, experts + 2, (rows, topk), dtype=torch.int32, device=device, generator=gen
    )
    ids[0, :] = 3  # All routes select the same duplicate expert ID.
    ids[1, :] = torch.tensor(
        [-1, -7, experts, experts + 5, -1, -2, experts, -1, experts + 1, -9],
        dtype=torch.int32,
        device=device,
    )  # n_act == 0 with mix of negative and OOB IDs.
    valid = (ids >= 0) & (ids < experts)
    values = (
        torch.randn((rows, topk, hidden_size), device=device, generator=gen) * 0.5
    ).to(torch.bfloat16)
    values[~valid] = float("nan")
    weights = torch.softmax(
        torch.randn((rows, topk), device=device, generator=gen), dim=-1
    ).float()

    keep_launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden_size,
        num_experts=experts,
        route_ids_dtype=torch.int32,
        apply_topk_weights=True,
        discard_input=False,
    )
    disc_launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden_size,
        num_experts=experts,
        route_ids_dtype=torch.int32,
        apply_topk_weights=True,
        discard_input=True,
    )
    expected_v8t = 2 if rows >= 128 else None
    assert (keep_launcher.vec8_tiles_h, keep_launcher.discard_input) == (
        expected_v8t,
        False,
    )
    assert (disc_launcher.vec8_tiles_h, disc_launcher.discard_input) == (
        expected_v8t,
        True,
    )
    stream = torch.cuda.current_stream(device).cuda_stream

    def _launch(launcher, fc2_buf, out_buf, route_ids, *, allow_discard_input=False):
        _w4a16_topk_sum_launch_flat(
            fc2_buf,
            out_buf,
            rows,
            topk,
            hidden_size,
            "bf16",
            stream,
            num_experts=experts,
            topk_weights=weights,
            route_expert_ids=route_ids,
            launcher=launcher,
            allow_discard_input=allow_discard_input,
        )

    # Non-destructive discard_input=False reference.
    values_keep = values.clone()
    values_bits = values.view(torch.uint16).clone()
    out_keep = torch.full(
        (rows, hidden_size), float("nan"), dtype=torch.bfloat16, device=device
    )
    _launch(keep_launcher, values_keep, out_keep, ids)

    # Launching a destructive launcher without allow_discard_input=True fails closed.
    with pytest.raises(ValueError, match="allow_discard_input=True"):
        _launch(disc_launcher, values_keep, out_keep, ids)

    # 128B-aligned discard_input=True path.
    values_disc = values.clone()
    assert values_disc.data_ptr() % 128 == 0
    out_disc = torch.full_like(out_keep, float("nan"))
    _launch(disc_launcher, values_disc, out_disc, ids, allow_discard_input=True)

    # All-invalid batch (n_act == 0 for every token -> exact zeros).
    all_invalid_ids = torch.full_like(ids, -1)
    out_zero = torch.full_like(out_keep, float("nan"))
    _launch(
        disc_launcher,
        values.clone(),
        out_zero,
        all_invalid_ids,
        allow_discard_input=True,
    )

    # 4B-aligned (non-16B) output view with discard_input=True.
    out_backing = torch.full(
        (rows * hidden_size + 16,), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_shift = next(
        s
        for s in range(16)
        if (out_backing.data_ptr() + s * 2) % 4 == 0
        and (out_backing.data_ptr() + s * 2) % 16 != 0
    )
    out_4b = out_backing[out_shift : out_shift + rows * hidden_size].view(
        rows, hidden_size
    )
    _launch(disc_launcher, values.clone(), out_4b, ids, allow_discard_input=True)

    # 32B-unaligned (% 128 == 32, % 16 == 0) input slice -> discard_ok == 0 fallback.
    fc2_backing = torch.empty(
        rows * topk * hidden_size + 64, dtype=torch.bfloat16, device=device
    )
    shift_32 = next(
        s for s in range(64) if (fc2_backing.data_ptr() + s * 2) % 128 == 32
    )
    fc2_unaligned = fc2_backing[shift_32 : shift_32 + rows * topk * hidden_size].view(
        rows, topk, hidden_size
    )
    assert fc2_unaligned.data_ptr() % 16 == 0 and fc2_unaligned.data_ptr() % 128 == 32
    fc2_unaligned.copy_(values)
    out_unaligned = torch.full_like(out_keep, float("nan"))
    _launch(disc_launcher, fc2_unaligned, out_unaligned, ids, allow_discard_input=True)

    torch.cuda.synchronize(device)

    assert torch.equal(values_keep.view(torch.uint16), values_bits)
    assert torch.equal(out_disc, out_keep)
    assert torch.all(out_disc[1] == 0)
    assert torch.all(out_zero == 0)
    assert torch.equal(out_4b, out_keep)
    assert torch.equal(out_unaligned, out_keep)
    assert torch.equal(fc2_unaligned.view(torch.uint16), values_bits)

    ref_f64 = (
        values.double().masked_fill(~valid[..., None], 0.0)
        * weights.double()[..., None]
    ).sum(dim=1)
    torch.testing.assert_close(out_disc.double(), ref_f64, rtol=2e-2, atol=2e-2)


def test_w4a16_topk_sum_discard_input_overlap_guard(monkeypatch, tmp_path):
    """Runtime non-overlap guard suppresses discard.global.L2 across all three
    overlapping pointer geometries (out == fc2, fc2 < out < fc2_end, out < fc2 < out_end).
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    from b12x.moe._shared.kernels.w4a16.kernel.sum_launch import (
        _w4a16_topk_sum_launch_flat,
        compile_w4a16_topk_sum,
    )

    rows, topk, hidden, experts = 1, 4, 256, 8
    gen = torch.Generator(device=device).manual_seed(823)
    base_vals = (
        torch.randn((rows, topk, hidden), device=device, generator=gen) * 0.5
    ).to(torch.bfloat16)
    weights = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32, device=device)

    keep_launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        num_experts=experts,
        route_ids_dtype=torch.int32,
        apply_topk_weights=True,
        discard_input=False,
    )
    disc_launcher = compile_w4a16_topk_sum(
        m=rows,
        topk=topk,
        hidden_size=hidden,
        num_experts=experts,
        route_ids_dtype=torch.int32,
        apply_topk_weights=True,
        discard_input=True,
    )
    stream = torch.cuda.current_stream(device).cuda_stream

    def _ref(route_ids):
        out = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        _w4a16_topk_sum_launch_flat(
            base_vals,
            out,
            rows,
            topk,
            hidden,
            "bf16",
            stream,
            num_experts=experts,
            topk_weights=weights,
            route_expert_ids=route_ids,
            launcher=keep_launcher,
        )
        return out

    buf = torch.empty((topk + 1) * hidden + 64, dtype=torch.bfloat16, device=device)
    off = next(s for s in range(64) if (buf.data_ptr() + s * 2) % 128 == 0)

    # Case 1: out_base == fc2_base (single CTA/warp; each lane reads all routes before storing).
    ids_eq = torch.tensor([[0, 2, 5, 7]], dtype=torch.int32, device=device)
    fc2_eq = buf[off : off + topk * hidden].view(rows, topk, hidden)
    out_eq = buf[off : off + hidden].view(rows, hidden)
    assert fc2_eq.data_ptr() % 128 == 0 and out_eq.data_ptr() == fc2_eq.data_ptr()
    fc2_eq.copy_(base_vals)
    ref_eq = _ref(ids_eq)
    _w4a16_topk_sum_launch_flat(
        fc2_eq,
        out_eq,
        rows,
        topk,
        hidden,
        "bf16",
        stream,
        num_experts=experts,
        topk_weights=weights,
        route_expert_ids=ids_eq,
        launcher=disc_launcher,
        allow_discard_input=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_eq, ref_eq)

    # Case 2: fc2_base < out_base < fc2_base + fc2_bytes (aliases invalid/unread route 1).
    ids_hi = torch.tensor([[2, -1, 5, -1]], dtype=torch.int32, device=device)
    fc2_hi = buf[off : off + topk * hidden].view(rows, topk, hidden)
    out_hi = buf[off + hidden : off + 2 * hidden].view(rows, hidden)
    assert fc2_hi.data_ptr() % 128 == 0
    assert (
        fc2_hi.data_ptr() < out_hi.data_ptr() < fc2_hi.data_ptr() + fc2_hi.numel() * 2
    )
    fc2_hi.copy_(base_vals)
    snap_hi = fc2_hi.view(torch.uint16).clone()
    ref_hi = _ref(ids_hi)
    _w4a16_topk_sum_launch_flat(
        fc2_hi,
        out_hi,
        rows,
        topk,
        hidden,
        "bf16",
        stream,
        num_experts=experts,
        topk_weights=weights,
        route_expert_ids=ids_hi,
        launcher=disc_launcher,
        allow_discard_input=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_hi, ref_hi)
    assert torch.equal(fc2_hi[0, 0].view(torch.uint16), snap_hi[0, 0])
    assert torch.equal(fc2_hi[0, 2].view(torch.uint16), snap_hi[0, 2])

    # Case 3: out_base < fc2_base < out_base + out_bytes (overlaps invalid/unread route 0).
    ids_lo = torch.tensor([[-1, 2, 5, -1]], dtype=torch.int32, device=device)
    out_lo = buf[off : off + hidden].view(rows, hidden)
    fc2_lo = buf[off + 128 : off + 128 + topk * hidden].view(rows, topk, hidden)
    assert fc2_lo.data_ptr() % 128 == 0
    assert (
        out_lo.data_ptr() < fc2_lo.data_ptr() < out_lo.data_ptr() + out_lo.numel() * 2
    )
    fc2_lo.copy_(base_vals)
    snap_lo = fc2_lo.view(torch.uint16).clone()
    ref_lo = _ref(ids_lo)
    _w4a16_topk_sum_launch_flat(
        fc2_lo,
        out_lo,
        rows,
        topk,
        hidden,
        "bf16",
        stream,
        num_experts=experts,
        topk_weights=weights,
        route_expert_ids=ids_lo,
        launcher=disc_launcher,
        allow_discard_input=True,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_lo, ref_lo)
    assert torch.equal(fc2_lo[0, 1].view(torch.uint16), snap_lo[0, 1])
    assert torch.equal(fc2_lo[0, 2].view(torch.uint16), snap_lo[0, 2])


@pytest.mark.parametrize("hidden_size,tokens", [(2560, 129), (2304, 129), (2304, 67)])
def test_a4_prefill_discard_input_multi_replay_cuda_graph(
    hidden_size, tokens, monkeypatch, tmp_path
):
    """5x CUDA-graph replay with fresh inputs without re-initializing intermediate_cache13
    between replays verifies FC2 cleanly overwrites L2-discarded scratch rows at H=2560
    and odd-512 H=2304 across both prefill vec8_tiles_h=2 (M=129) and decode (M=67) paths.
    """
    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    device = require_b12x()
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path))
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import (
        compile_w4a16_a4_prefill,
        run_w4a16_a4_prefill,
    )

    topk, inter = 4, 256
    case = _make_case(
        901 + hidden_size + tokens,
        intermediate_size=inter,
        hidden_size=hidden_size,
        num_experts=E,
        top_k=topk,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=False)
    prepared = experts._impl.representation.value

    props = torch.cuda.get_device_properties(device)
    sms = int(props.multi_processor_count)
    ordinal = device.index if device.index is not None else torch.cuda.current_device()
    max_smem = int(getattr(props, "shared_memory_per_block_optin", 101376))

    launches = compile_w4a16_a4_prefill(
        tokens=tokens,
        topk=topk,
        hidden_size=hidden_size,
        intermediate_size=inter,
        num_experts=E,
        sms=sms,
        ordinal=ordinal,
        fast_math=False,
        terms=1,
        block_m=64,
        csf_inline_scales=False,
        max_shared_mem=max_smem,
    )
    expected_v8t = 2 if tokens >= 128 else None
    assert launches.topk_sum[torch.int32].vec8_tiles_h == expected_v8t
    assert launches.topk_sum[torch.int32].discard_input is True

    x_buf, ids_buf, wts_buf = _inputs(tokens, 907, hidden_size, E, topk)
    cache13_g = torch.empty(
        tokens * topk * hidden_size, dtype=torch.bfloat16, device=device
    )
    assert cache13_g.data_ptr() % 128 == 0
    cache2_g = torch.empty(
        launches.scratch_bytes(tokens), dtype=torch.uint8, device=device
    )
    out_g = torch.empty_like(x_buf)
    cache13_g.view(torch.uint8).fill_(0x7F)
    cache2_g.fill_(0x7F)

    run_w4a16_a4_prefill(
        x_buf,
        prepared,
        wts_buf,
        ids_buf,
        a1_gscale=a1g,
        a2_gscale=a2g,
        intermediate_cache13=cache13_g,
        intermediate_cache2=cache2_g,
        output=out_g,
        launches=launches,
    )
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_w4a16_a4_prefill(
            x_buf,
            prepared,
            wts_buf,
            ids_buf,
            a1_gscale=a1g,
            a2_gscale=a2g,
            intermediate_cache13=cache13_g,
            intermediate_cache2=cache2_g,
            output=out_g,
            launches=launches,
        )

    cache13_e = torch.empty_like(cache13_g)
    cache2_e = torch.empty_like(cache2_g)
    out_e = torch.empty_like(x_buf)
    try:
        for step in range(5):
            nx, nids, nwts = _inputs(tokens, 920 + step, hidden_size, E, topk)
            x_buf.copy_(nx)
            ids_buf.copy_(nids)
            wts_buf.copy_(nwts)
            out_g.fill_(float("nan"))
            graph.replay()

            cache13_e.view(torch.uint8).fill_(0x7F)
            cache2_e.fill_(0x7F)
            out_e.fill_(float("nan"))
            run_w4a16_a4_prefill(
                nx,
                prepared,
                nwts,
                nids,
                a1_gscale=a1g,
                a2_gscale=a2g,
                intermediate_cache13=cache13_e,
                intermediate_cache2=cache2_e,
                output=out_e,
                launches=launches,
            )
            torch.cuda.synchronize(device)
            assert torch.isfinite(out_g).all() and torch.count_nonzero(out_g)
            assert torch.equal(out_g, out_e)

        expected = _emulate(case, nx, nids, nwts, a1g, a2g, 1)
        rel = ((out_g.double() - expected).norm() / expected.norm()).item()
        assert rel < 4e-3, rel
    finally:
        graph.reset()


def test_a4_prefill_situ_validation_guards():
    """CPU-only validation checks for SiTU support, rejection guards, and FC2 cache sharing."""
    from b12x.moe._shared.kernels.activations import (
        SITU_DEFAULT_BETA,
        SITU_DEFAULT_LINEAR_BETA,
    )
    from b12x.moe._shared.kernels.w4a16.prefill_a4_config import a4_prefill_supported

    assert SITU_DEFAULT_BETA == 4.0
    assert SITU_DEFAULT_LINEAR_BETA == 25.0

    common = dict(
        prepared_layout="packed",
        scale_format="e4m3_k16",
        dtype=torch.bfloat16,
        hidden_size=4608,
        intermediate_size=576,
    )
    assert a4_prefill_supported(activation="silu", swiglu_limit=None, **common) is True
    assert a4_prefill_supported(activation="silu", swiglu_limit=7.0, **common) is True
    assert a4_prefill_supported(activation="situ", swiglu_limit=None, **common) is True
    assert a4_prefill_supported(activation="situ", swiglu_limit=7.0, **common) is False
    assert (
        a4_prefill_supported(activation="geglu", swiglu_limit=None, **common) is False
    )
    assert (
        a4_prefill_supported(activation="relu2", swiglu_limit=None, **common) is False
    )

    pytest.importorskip("cutlass")
    pytest.importorskip("cuda.bindings.driver")
    from b12x.moe._shared.kernels.w4a16.prefill_a4 import A4PackedPrefillGemm

    gemm_kw = dict(hidden_size=512, intermediate_size=256, top_k=2)
    fc1_silu = A4PackedPrefillGemm(phase="fc1", activation="silu", **gemm_kw)
    fc1_situ = A4PackedPrefillGemm(phase="fc1", activation="situ", **gemm_kw)
    fc2_silu = A4PackedPrefillGemm(phase="fc2", activation="silu", **gemm_kw)
    fc2_situ = A4PackedPrefillGemm(phase="fc2", activation="situ", **gemm_kw)
    assert fc1_silu.__cache_key__ != fc1_situ.__cache_key__
    assert fc2_silu.__cache_key__ == fc2_situ.__cache_key__

    with pytest.raises(ValueError, match="supports 'silu' or 'situ'"):
        A4PackedPrefillGemm(phase="fc1", activation="geglu", **gemm_kw)
    with pytest.raises(ValueError, match="supports 'silu' or 'situ'"):
        A4PackedPrefillGemm(phase="fc2", activation="geglu", **gemm_kw)
    with pytest.raises(ValueError, match="invalid for situ"):
        A4PackedPrefillGemm(phase="fc1", activation="situ", swiglu_limit=7.0, **gemm_kw)
    with pytest.raises(ValueError, match="invalid for situ"):
        A4PackedPrefillGemm(
            phase="fc1",
            activation="situ",
            swiglu_clamp_after_silu=True,
            **gemm_kw,
        )


def _emulate_situ(case, x, ids, wts, a1g, a2g, terms=1):
    beta = 4.0
    linear_beta = 25.0
    H_dim = x.shape[-1]
    TOPK_dim = ids.shape[-1]
    I_dim = case["plan"].geometry.intermediate_size
    tokens = x.shape[0]
    flat = ids.flatten().long()
    xq = _qdq(x.float(), a1g.amin().reshape(1), terms).double()
    y = torch.zeros(tokens * TOPK_dim, H_dim, device=x.device, dtype=torch.float64)
    for e in torch.unique(flat).tolist():
        r = (flat == e).nonzero().flatten()
        w13 = _dequant_weight(case["w13"][e], case["s13_log"][e], case["g13"][e])
        gate = (xq[r // TOPK_dim] @ w13[I_dim:].T).float().to(torch.bfloat16).float()
        up = (xq[r // TOPK_dim] @ w13[:I_dim].T).float().to(torch.bfloat16).float()
        situ_gate = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
        situ_up = linear_beta * torch.tanh(up / linear_beta)
        act = (situ_gate * situ_up).to(torch.bfloat16).float()
        act = _qdq(act, a2g[e].reshape(1), terms).double()
        w2 = _dequant_weight(case["w2"][e], case["s2_log"][e], case["g2"][e])
        y[r] = (act @ w2.T).float().to(torch.bfloat16).double()
    return (
        y.view(tokens, TOPK_dim, H_dim) * wts.double().view(tokens, TOPK_dim, 1)
    ).sum(dim=1)


@pytest.mark.parametrize("intermediate_size", (256, 576))
@pytest.mark.parametrize("csf", (False, True))
@pytest.mark.parametrize("fast_math", (False, True))
def test_situ_a4_prefill_matches_emulation_and_replays(
    intermediate_size, csf, fast_math, monkeypatch
):
    device = require_b12x()
    from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
    from b12x.moe import fused_moe as moe

    case = _make_case(
        73 + intermediate_size,
        hidden_size=512,
        intermediate_size=intermediate_size,
        num_experts=8,
        top_k=2,
    )
    case["plan"] = moe.plan_weights(
        source=case["plan"].source,
        activation=moe.ActivationSpec(
            mode="a16",
            nonlinearity="situ",
            io_dtype=torch.bfloat16,
            a4_prefill=True,
        ),
        geometry=case["plan"].geometry,
    )
    a1g, a2g = _scales(case)
    experts = _prepare(case, a1g, a2g, csf=csf)
    tokens = 256
    x, ids, wts = _inputs(tokens, 81, hidden_size=512, num_experts=8, top_k=2)

    plan_a4 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=2),
        invocation={"a4_prefill": True, "fast_math": fast_math},
    )
    plan_a16 = moe.plan_execution(
        experts=experts,
        capacity=moe.ExecutionCapacity(max_tokens=tokens, top_k=2),
        invocation={"a4_prefill": False, "fast_math": fast_math},
    )
    sc_a4 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_a4.scratch_specs()
    )
    sc_a16 = tuple(
        torch.empty(s.shape, dtype=s.dtype, device=device)
        for s in plan_a16.scratch_specs()
    )
    out_a4 = torch.empty_like(x)
    out_a16 = torch.empty_like(x)
    b_a4 = _bind(plan_a4, x, ids, wts, out_a4, sc_a4, a4_prefill=True)
    b_a16 = _bind(plan_a16, x, ids, wts, out_a16, sc_a16, a4_prefill=False)
    assert b_a4.a4_prefill_launches is not None
    assert b_a4.a4_prefill_launches.csf_inline_scales is csf
    assert b_a16.a4_prefill_launches is None

    if csf:

        def _reject_decode(*args, **kwargs):
            raise AssertionError(
                "Inline CSF SiTU A4 prefill must not invoke CSF scale expansion"
            )

        monkeypatch.setattr(Nvfp4CsfDecoder, "decode", _reject_decode)

    moe.run(binding=b_a4)
    torch.cuda.synchronize()
    expected = _emulate_situ(case, x, ids, wts, a1g, a2g, 1)
    rel_l2 = ((out_a4.double() - expected).norm() / expected.norm()).item()
    assert rel_l2 < 6e-3, f"situ A4 prefill rel_l2={rel_l2}"

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            moe.run(binding=b_a4)
        out_a4.zero_()
        graph.replay()
        torch.cuda.synchronize()
        rel_l2_g = ((out_a4.double() - expected).norm() / expected.norm()).item()
        assert rel_l2_g < 6e-3, f"situ A4 graph replay rel_l2={rel_l2_g}"
    finally:
        graph.reset()

    if csf:
        monkeypatch.undo()
    moe.run(binding=b_a16)
    torch.cuda.synchronize()
    assert torch.isfinite(out_a16).all() and torch.count_nonzero(out_a16)
