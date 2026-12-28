"""CPU resource contracts for the packed FP4 MoE split-K workspace."""

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.w4a16.host import (
    packed_gemm_scratch_elements,
    route_pack_capacity,
    select_route_block_size_m,
)
from b12x.moe._shared.kernels.w4a16.kernel.config import _determine_blocks_per_sm
from b12x.moe._shared.kernels.w4a16.prefill_a4 import a4_prefill_scratch_bytes
from b12x.moe.fused_moe import _impl


@pytest.mark.parametrize("intermediate,budget_mib", [(512, 138), (320, 120)])
def test_two_plane_prefill_arena(monkeypatch, intermediate, budget_mib):
    # 64 MiB of route outputs, two activation planes, and at most 32 MiB
    # per projection for split-K. N=640 halves the FC1 column budget again.
    monkeypatch.setattr(_impl, "get_active_sm_count", lambda device, **_kw: 188)
    weights = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16, a4_prefill=True
        ),
        geometry=moe.MoEGeometry(
            num_experts=128, hidden_size=4096, intermediate_size=intermediate
        ),
    )
    caps = _impl.TPMoEScratchCaps(
        device="cpu",
        weight_plan=weights._impl,
        quant_mode="w4a16",
        decode_config=moe.MoeDecodeConfig(
            "w4a16", "internal", None, w4a16_route_mode="packed"
        ),
        max_tokens=1024,
        core_token_counts=(1024,),
        num_topk=8,
        route_num_experts=0,
        w4a16_a4_prefill_enabled=True,
        w4a16_a4_prefill_terms=2,
        w4a16_prefill_fused_sum=False,
    )
    plan = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)
    (arena,) = plan.scratch_specs()
    buffers = {s.name: s for s in plan._core_workspace_plan.tensor_specs}
    required = a4_prefill_scratch_bytes(
        tokens=1024,
        topk=8,
        hidden_size=4096,
        intermediate_size=intermediate,
        num_experts=128,
        terms=2,
    )
    assert buffers["intermediate_cache2"].shape[0] * 2 >= required
    assert buffers["intermediate_cache13"].shape[0] >= 1024 * 8 * 4096
    assert arena.nbytes <= budget_mib * 1024**2


@pytest.mark.parametrize(
    "block_m,tile_n,tile_k",
    [
        (8, 512, 32),
        (8, 128, 64),
        (16, 256, 32),
        (32, 256, 32),
        (48, 128, 64),
        (64, 64, 128),
    ],
)
def test_packed_scratch_covers_full_grid(block_m, tile_n, tile_k):
    # Include the wide M8 FC2 tile, the high-residency M16 schedule and
    # K32 fallback. Odd tile counts exercise the exact N divisibility bound.
    sms = 188
    n = 5 * tile_n
    blocks = _determine_blocks_per_sm(
        problem_m=4096,
        problem_n=n,
        top_k=8,
        cta_threads=tile_n * tile_k // 64,
        cta_m_blocks=max(1, block_m // 16),
        tile_n=tile_n,
        tile_k=tile_k,
        uses_m_block_8=block_m == 8,
        sms=sms,
        max_shared_mem=101376,
        pipeline_stages=2,
        small_m_occupancy=2,
    )
    elements = packed_gemm_scratch_elements(
        size_n=n, route_slots=4096 * 8, moe_block_size=block_m, sms=sms
    )
    assert elements >= sms * blocks * max(16, block_m) * tile_n


def test_ep_reservation_keeps_fitting_packed_launch(monkeypatch):
    from b12x.moe.ep_moe import _impl as ep

    # EP sizes with 180 SMs, but run_w4a16_moe checks scratch against the
    # active 188 before the persistent grid subtracts the reservation.
    monkeypatch.setattr(ep, "get_active_sm_count", lambda device: 188)
    caps = ep.EPMoEScratchCaps(
        max_tokens=1024,
        num_topk=8,
        global_num_experts=128,
        device="cpu",
        reserve_sms=8,
        weight_plan=_impl.plan_b12x_fp4_moe_weights(
            quant_modes="w4a16",
            source_format="modelopt_nvfp4",
            params_dtype=torch.bfloat16,
            activation="silu",
            num_experts=32,
            hidden_size=512,
            intermediate_size=320,
        ),
    )
    layout = {s.name: s.elements for s in ep._materialize_layout(caps)._layout}
    m = select_route_block_size_m(1024, 8, 128)
    _, slots, _ = route_pack_capacity(1024 * 8, m, 128, topk=8)
    for name, n in (("fc1_c_tmp", 640), ("fc2_c_tmp", 512)):
        assert layout[name] >= packed_gemm_scratch_elements(
            size_n=n, route_slots=slots, moe_block_size=m, sms=188
        )


@pytest.mark.parametrize("precomputed_cta_counts", [False, True])
def test_w4a16_scratch_plan_bind_preserves_precomputed_cta_counts(
    precomputed_cta_counts: bool,
) -> None:
    from types import SimpleNamespace

    from b12x.moe.fused_moe import _preparation

    experts_count, hidden_size, intermediate_size = 8, 128, 64
    tokens, top_k = 3, 2
    weights_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=experts_count,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    weight_plan = weights_plan._impl
    decode_config = moe.MoeDecodeConfig(
        "w4a16", "internal", None, w4a16_route_mode="packed"
    )
    caps = _impl.TPMoEScratchCaps(
        device="cpu",
        weight_plan=weight_plan,
        quant_mode="w4a16",
        decode_config=decode_config,
        max_tokens=4,
        core_token_counts=(4,),
        num_topk=top_k,
        route_num_experts=0,
    )
    plan = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)
    scratch = tuple(
        torch.empty(shape, dtype=dtype, device=spec.device)
        for spec, (shape, dtype) in zip(
            plan.scratch_specs(), plan.shapes_and_dtypes(), strict=True
        )
    )
    w1_fp4 = torch.empty(
        (experts_count, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8
    )
    w1_scale = torch.empty((experts_count, 1, 1), dtype=torch.uint8)
    w1_alpha = torch.ones((experts_count,), dtype=torch.float32)
    w2_fp4 = torch.empty(
        (experts_count, hidden_size, intermediate_size // 2), dtype=torch.uint8
    )
    w2_scale = torch.empty((experts_count, 1, 1), dtype=torch.uint8)
    w2_alpha = torch.ones((experts_count,), dtype=torch.float32)
    payload = SimpleNamespace(
        w13=w1_fp4,
        w13_scale=w1_scale,
        w13_global_scale=w1_alpha,
        w2=w2_fp4,
        w2_scale=w2_scale,
        w2_global_scale=w2_alpha,
        weight_layout="packed",
        scale_format="e4m3_k16",
        num_experts=experts_count,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        params_dtype=torch.bfloat16,
        is_gated=True,
    )
    layout = weight_plan.required_weight_layout("w4a16")
    experts = _impl.B12XFP4ExpertWeights(
        plan=weight_plan,
        a1_gscale=torch.ones((experts_count,), dtype=torch.float32),
        w1_fp4=w1_fp4,
        w1_blockscale=w1_scale,
        w1_alphas=w1_alpha,
        a2_gscale=torch.ones((experts_count,), dtype=torch.float32),
        w2_fp4=w2_fp4,
        w2_blockscale=w2_scale,
        w2_alphas=w2_alpha,
        representation=_impl._PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=layout,
            value=payload,
        ),
    )
    a = torch.empty((tokens, hidden_size), dtype=torch.bfloat16)
    topk_weights = torch.empty((tokens, top_k), dtype=torch.float32)
    topk_ids = torch.empty((tokens, top_k), dtype=torch.int32)

    direct_binding = plan.bind(
        scratch=scratch,
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        precomputed_cta_counts=precomputed_cta_counts,
    )
    assert isinstance(direct_binding, _impl.TPMoEFP4Binding)
    assert direct_binding.implementation == "w4a16"
    assert direct_binding.precomputed_cta_counts is precomputed_cta_counts

    state = _preparation._FusedMoeState(
        experts=moe.PreparedExperts(plan=weights_plan, _impl=experts),
        scratch=plan,
        config=decode_config,
        route_query=None,
        launchers=None,
        route_launcher=None,
    )
    state_binding = state.bind(
        scratch=scratch,
        a=a,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        precomputed_cta_counts=precomputed_cta_counts,
    )
    assert isinstance(state_binding, _impl.TPMoEFP4Binding)
    assert state_binding.implementation == "w4a16"
    assert state_binding.precomputed_cta_counts is precomputed_cta_counts


def test_full_rotation_fc2_aliases_rotation_a_gate_and_shrinks_cache13(monkeypatch):
    from types import SimpleNamespace

    from b12x.moe._shared.kernels.trellismx_smallm import smallm_scratch_layout
    from b12x.moe._shared.kernels.w4a16.host import plan_w4a16_buffers
    from b12x.moe.fused_moe.api import (
        ActivationMode,
        ActivationSpec,
        MoEGeometry,
        TrellisSource,
    )
    from b12x.moe.fused_moe.trellis import TrellisConfig

    monkeypatch.setattr(_impl, "get_active_sm_count", lambda device, **_kw: 48)
    hidden, intermediate, experts, topk, tokens = 6144, 1152, 384, 6, 4096
    routed_rows = tokens * topk
    fc1_cols = 2 * intermediate
    stub = SimpleNamespace(
        num_experts=experts,
        intermediate_size=intermediate,
        hidden_size=hidden,
        is_gated=True,
        weight_layout="trellis_t256",
    )

    aliased = plan_w4a16_buffers(
        stub,
        m=tokens,
        topk=topk,
        route_num_experts=experts,
        sms=48,
        dtype=torch.float16,
        full_rotation=True,
    )
    assert aliased.intermediate_cache13_elements == routed_rows * fc1_cols
    assert aliased.rotation_a_elements == routed_rows * hidden

    ext = plan_w4a16_buffers(
        stub,
        m=tokens,
        topk=topk,
        route_num_experts=experts,
        sms=48,
        dtype=torch.float16,
        full_rotation=True,
        external_input_boundary=True,
    )
    assert ext.intermediate_cache13_elements == routed_rows * hidden
    assert ext.rotation_a_elements == 0

    with pytest.raises(
        ValueError, match="external_input_boundary requires full_rotation"
    ):
        plan_w4a16_buffers(
            stub,
            m=tokens,
            topk=topk,
            route_num_experts=experts,
            sms=48,
            dtype=torch.float16,
            full_rotation=False,
            external_input_boundary=True,
        )

    # trellismx_smallm uses external_input_boundary=True and must keep cache13 >= routed * H.
    smallm = smallm_scratch_layout(
        hidden_size=hidden,
        intermediate_size=intermediate,
        num_experts=experts,
        top_k=topk,
        max_tokens=8,
        sms=48,
    )
    smallm_c13 = next(
        spec for spec in smallm.specs if spec.name == "intermediate_cache13"
    )
    assert smallm_c13.shape == (8 * topk * hidden,)

    # Full TP MoE scratch planner shrinks intermediate_cache13 to FC1 width for both
    # standard full_rotation (mul1) and intermediate_hadamard (lut_e4m3).
    for codebook, inter_had in (("mul1", False), ("lut_e4m3", True)):
        cfg = TrellisConfig.from_dict(
            {
                "version": 2,
                "codebook": codebook,
                "rate": {"granularity": "uniform"},
                "scale": {
                    "input_scales": {
                        "vectors": "per_layer" if inter_had else "per_expert",
                        "gains": "none",
                    },
                    "intermediate_scales": {"vectors": "per_expert", "gains": "none"},
                    "output_scales": {"vectors": "per_expert", "gains": "none"},
                },
                "transform": {
                    "projection": {"kind": "scaled_hadamard", "block_size": 128},
                    "expert": (
                        {
                            "kind": "intermediate_hadamard",
                            "pre_block_size": 512,
                            "post_block_size": 128,
                            "sign_pattern_granularity": "per_expert",
                        }
                        if inter_had
                        else {"kind": "none"}
                    ),
                },
            }
        )
        w_plan = moe.plan_weights(
            source=TrellisSource(config=cfg, uniform_bits=3),
            activation=ActivationSpec(
                mode=ActivationMode.A16, nonlinearity="silu", io_dtype=torch.bfloat16
            ),
            geometry=MoEGeometry(
                num_experts=experts, hidden_size=hidden, intermediate_size=intermediate
            ),
        )
        caps = _impl.TPMoEScratchCaps(
            device="cpu",
            weight_plan=w_plan._impl,
            quant_mode="w4a16",
            decode_config=moe.MoeDecodeConfig(
                "w4a16", "internal", None, w4a16_route_mode="packed"
            ),
            max_tokens=tokens,
            core_token_counts=(tokens,),
            num_topk=topk,
            route_num_experts=0,
        )
        plan = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)
        buffers = {s.name: s for s in plan._core_workspace_plan.tensor_specs}
        assert buffers["intermediate_cache13"].shape == (routed_rows * fc1_cols,)
        assert buffers["rotation_a_gate"].shape == (routed_rows, hidden)
