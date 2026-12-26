"""CPU & GPU verification for Wave 30.1-31.5 W4A8 MoE prefill, CSF, quant, and routing."""

from __future__ import annotations

from dataclasses import replace
import inspect
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x._lib.quant import csf_blocks_tuning, csf_inline, mxfp8_rows, nvfp4_csf
from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe
from b12x.moe._shared import routing
from b12x.moe._shared.kernels import w4a8_phase1 as p1_mod
from b12x.moe._shared.kernels import w4a8_phase2 as p2_mod
from b12x.moe._shared.kernels.dynamic import kernel as dyn_mod
from b12x.moe._shared.kernels.dynamic.kernel import MoEDynamicKernelBackend
from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel
from b12x.moe.fused_moe import _binding_ops as bops
from b12x.moe.fused_moe import _impl as impl
from b12x.moe.fused_moe import _preparation as prep
from b12x.moe.fused_moe import _tuning as tuning
from b12x.moe.fused_moe.execution import ExecutionCapacity
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.quantization import mxfp8
from tests.experimental.b12x.conftest import require_b12x


def _make_w4a8_query(
    routed_rows: int,
    *,
    num_experts: int = 384,
    intermediate_size: int = 768,
    top_k: int = 6,
    prequantized_input: bool = True,
    csf_inline_scales: bool = False,
    weight_layouts: tuple[str, ...] = ("qmma_repacked",),
    controls: FrozenMapping | None = None,
) -> tuning.MoeDecodeQuery:
    return tuning.MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=num_experts,
        route_num_experts=num_experts,
        hidden_size=5120,
        intermediate_size=intermediate_size,
        num_tokens=routed_rows // top_k,
        top_k=top_k,
        routed_rows=routed_rows,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        swiglu_limit=None,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w13",
        weight_layouts=weight_layouts,
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping() if controls is None else controls,
        csf_inline_scales=csf_inline_scales,
        prequantized_input=prequantized_input,
    )


def _make_csf_planes(
    num_experts: int, rows: int, cols: int, seed: int
) -> tuple[fused_moe.CsfBlockPlanes, torch.Tensor]:
    rng = np.random.default_rng(seed)
    planes = []
    grids = []
    for _ in range(num_experts):
        bases = rng.integers(121, 126, rows, dtype=np.uint8)
        bits = rng.integers(0, 2, (rows, cols), dtype=np.uint8)
        logical = bases[:, None] + bits
        positions = np.arange(0, rows * cols, 97, dtype=np.uint32)
        values = rng.integers(119, 127, len(positions), dtype=np.uint32)
        logical.ravel()[positions] = values
        selectors = np.packbits(bits, axis=1, bitorder="little")
        fixed = torch.from_numpy(
            np.concatenate(
                (bases.reshape(-1, 16), selectors.reshape(rows // 16, -1)), 1
            )
        )
        exc = torch.from_numpy(positions | (values << 24))
        planes.append(
            export_csf_blocks(
                fixed,
                exc,
                rows=rows,
                columns=cols,
                quantization="mxfp4",
            )
        )
        grids.append(logical)
    return fused_moe.CsfBlockPlanes(tuple(planes)), torch.from_numpy(np.stack(grids))


# ---------------------------------------------------------------------------
# CPU structural & contract tests
# ---------------------------------------------------------------------------


def test_w4a8_tile_m128_heuristic_48x_crossover() -> None:
    cfg_47 = impl._heuristic_moe_decode_config(_make_w4a8_query(47 * 384), device=None)
    cfg_48 = impl._heuristic_moe_decode_config(_make_w4a8_query(48 * 384), device=None)
    cfg_72 = impl._heuristic_moe_decode_config(_make_w4a8_query(72 * 384), device=None)
    assert cfg_47.dynamic_tile_m == 64
    assert cfg_48.dynamic_tile_m == 128
    assert cfg_72.dynamic_tile_m == 128


def test_large_m_triton_route_planner_and_asym_csf_tuning_defaults() -> None:
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=188,
        product_name="rtx_pro_6000",
    )
    for num_tokens in (3072, 6144, 9216):
        q = _make_w4a8_query(
            num_tokens * 6,
            csf_inline_scales=True,
        )
        default_cfg = tuning._default_config(q, device=sm120)
        assert default_cfg.csf_inline_phase2 is True
        assert default_cfg.csf_inline_scales is False

        # Large-M search space must allow racing route_planner="triton", keep
        # default search on asymmetric Phase-2 inline CSF for M >= 4096 on
        # >=128-SM SM120, and lift that efficiency predicate under audit effort.
        space = tuning._tuning_parameters(q, sm120)
        knobs_by_name = {k.name: k.values for k in space.knobs}
        assert "triton" in knobs_by_name["route_planner"]
        assert True in knobs_by_name["csf_inline_phase2"]
        default_p2 = {
            cfg.csf_inline_phase2 for _, cfg in tuning.TUNING.choices(q, sm120)
        }
        if num_tokens >= 4096:
            assert default_p2 == {True}
        else:
            assert True in default_p2
        audit_p2 = {
            cfg.csf_inline_phase2
            for _, cfg in tuning.TUNING.choices(
                replace(q, autotune_effort="audit"), sm120
            )
        }
        assert {False, True} <= audit_p2


def test_w4a8_pdl_gating_and_source_invariants() -> None:
    dyn = MoEDynamicKernelBackend(
        sf_vec_size=32,
        mma_tiler_mn=(128, 128),
        quant_recipe="w4a8_mx",
        w4a8_repacked=True,
        materialize_intermediate=True,
        share_input_across_experts=True,
        prequantized_input=True,
        external_route_plan=True,
        w4a8_pdl=True,
        skip_zero_scatter=False,
        num_topk=6,
    )
    assert dyn.w4a8_pdl is True
    assert dyn.skip_zero_scatter is False
    assert dyn.materialized_phase1_kernel.tile_n == 64
    assert dyn.materialized_phase1_kernel.use_pdl is True
    assert dyn.materialized_phase2_kernel.use_pdl is True

    # PDL must be disabled under cooperative frontend, split_phase_launch, or skip_zero_scatter.
    for extra in (
        {"external_route_plan": False},
        {"external_route_plan": False, "prequantized_input": False},
        {"split_phase_launch": 1},
        {"split_phase_launch": 2},
        {"skip_zero_scatter": True},
    ):
        kwargs = dict(
            sf_vec_size=32,
            mma_tiler_mn=(128, 128),
            quant_recipe="w4a8_mx",
            w4a8_repacked=True,
            materialize_intermediate=True,
            share_input_across_experts=True,
            prequantized_input=True,
            external_route_plan=True,
            w4a8_pdl=True,
            skip_zero_scatter=False,
            split_phase_launch=0,
            num_topk=6,
        )
        kwargs.update(extra)
        gated = MoEDynamicKernelBackend(**kwargs)
        assert gated.w4a8_pdl is False, f"w4a8_pdl should be False for {extra}"
        assert gated.materialized_phase1_kernel.use_pdl is False
        assert gated.materialized_phase2_kernel.use_pdl is False

    # Phase 2 waits on Phase 1 but never emits launch_dependents; cooperative frontend never launches dependents.
    p2_src = inspect.getsource(p2_mod)
    assert "griddepcontrol_wait()" in p2_src
    assert "griddepcontrol_launch_dependents" not in p2_src

    dyn_src = inspect.getsource(dyn_mod)
    assert "griddepcontrol_launch_dependents" not in dyn_src

    p1_src = inspect.getsource(p1_mod)
    assert "griddepcontrol_wait()" in p1_src
    assert "griddepcontrol_launch_dependents()" in p1_src

    route_plan_src = inspect.getsource(impl._dynamic_route_plan_kernel.fn)
    assert "tl.store(task_head, 0)" in route_plan_src
    assert "tl.store(p2_task_head, 0)" in route_plan_src


def test_execution_capacity_policy_bitpacking_and_event_hooks() -> None:
    assert fused_moe.MOE_SUPPORTS_ASYM_CSF_PHASE2 is True
    assert fused_moe.MOE_SUPPORTS_SPLIT_SKIP_W1_CSF is True

    cap = ExecutionCapacity(
        max_tokens=4608,
        top_k=6,
        input_format="mxfp8",
        skip_zero_scatter=True,
        reserve_sms=8,
    )
    assert cap.skip_zero_scatter is True
    assert cap.reserve_sms == 8
    with pytest.raises(TypeError, match="skip_zero_scatter"):
        ExecutionCapacity(max_tokens=4608, top_k=6, skip_zero_scatter=1)  # type: ignore[arg-type]

    for skip_z in (False, True):
        for split_p in (0, 1, 2):
            for reserve in (0, 8, 24):
                for csf_p2 in (False, True):
                    for trellis in (False, True):
                        for raw in (False, True):
                            pol = impl._encode_dynamic_launch_policy(
                                volatile_launch_state=True,
                                external_route_plan_requested=False,
                                policy_max_active_clusters=188,
                                planned_tile_m=128,
                                planned_direct_routing=False,
                                w4a8_n64_repacked=False,
                                trellis_exact_hadamard=trellis,
                                trellis_fp32_boundary=trellis,
                                trellis_procedural_npk=trellis,
                                trellis_pre_quantized_a=trellis,
                                prequantized_input=True,
                                reserve_sms=reserve,
                                csf_inline_phase2=csf_p2,
                                split_phase_launch=split_p,
                                skip_zero_scatter=skip_z,
                            )
                            if raw:
                                pol -= impl._DYNAMIC_RAW_ROUTES_BIT
                            decoded = impl._decode_dynamic_launch_policy(pol)
                            assert decoded[2] == 128
                            assert decoded[7] == 188
                            assert impl._decode_dynamic_trellis_policy(pol) == (
                                trellis,
                                trellis,
                                trellis,
                                trellis,
                            )
                            assert impl._decode_dynamic_csf_inline_phase2(pol) == csf_p2
                            assert impl._decode_dynamic_skip_zero_scatter(pol) == skip_z
                            assert (
                                impl._decode_dynamic_split_phase_launch(pol) == split_p
                            )
                            got_reserve = (
                                pol & impl._DYNAMIC_RESERVE_SMS_MASK
                            ) >> impl._DYNAMIC_RESERVE_SMS_SHIFT
                            assert got_reserve == reserve

    sentinel = object()
    bops.register_pre_phase2_event(7, sentinel)  # type: ignore[arg-type]
    assert bops.pop_pre_phase2_event(7) is sentinel
    assert bops.pop_pre_phase2_event(7) is None
    with pytest.raises(ValueError, match="non-zero"):
        bops.register_pre_phase2_event(0, sentinel)  # type: ignore[arg-type]


def test_custom_op_fake_tensor_tracing_with_strided_a_and_hyperflare_probes() -> None:
    # Verify hyperflare-recipes probe contracts.
    assert (
        "cta_cap" in inspect.signature(nvfp4_csf.Nvfp4CsfDecoder.decode_all).parameters
    )
    assert (
        "plane_select"
        in inspect.signature(nvfp4_csf.Nvfp4CsfDecoder.decode_all).parameters
    )
    assert (
        "a_row_stride_bytes"
        in inspect.signature(impl._DynamicMoELaunch.__call__).parameters
    )
    for op in (
        bops.prepared_moe_mxfp8_out,
        bops.prepared_moe_out,
        bops.prepared_moe_prequant_out,
    ):
        params = inspect.signature(op._init_fn).parameters
        for name in (
            "skip_zero_scatter",
            "pre_phase2_stream",
            "pre_phase2_event_slot",
            "skip_w1_csf_decode",
        ):
            assert name in params

    fake_dev = "cuda" if torch.version.cuda is not None else "cpu"
    with FakeTensorMode():
        gather_buf = torch.empty((4608, 5328), dtype=torch.uint8, device=fake_dev)
        a_strided = gather_buf[:, :5120].view(torch.float8_e4m3fn)
        a_scales_strided = gather_buf[:, 5120:5280]
        weights = torch.empty((4608, 6), dtype=torch.float32, device=fake_dev)
        ids = torch.empty((4608, 6), dtype=torch.int32, device=fake_dev)
        output = torch.empty((4608, 5120), dtype=torch.bfloat16, device=fake_dev)
        scratch = torch.empty((1024,), dtype=torch.uint8, device=fake_dev)

        assert a_strided.stride() == (5328, 1)
        assert a_scales_strided.stride() == (5328, 1)

        bops.prepared_moe_mxfp8_out(
            a_strided,
            a_scales_strided,
            weights,
            ids,
            output,
            scratch,
            [],
            [],
            1,
            True,
            None,
            None,
            None,
            None,
            None,
            False,
            None,
            True,
            999,
            0,
            True,
        )


def test_csf_blocks_tuning_prefill_min_groups_and_mxfp8_defaults() -> None:
    assert csf_blocks_tuning._PREFILL_MIN_GROUPS_PER_TASK == 8
    if hasattr(mxfp8_rows, "swiglu_mxfp8_rows_quant_launch_options"):
        _, threads = mxfp8_rows.swiglu_mxfp8_rows_quant_launch_options(3072)
        assert threads == 128


# ---------------------------------------------------------------------------
# GPU 11 numerical parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [256, 1024, 3072])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("score_func", ["softmax", "sigmoid", "sqrtsoftplus"])
def test_warp_route_topk_384_k6_parity(
    monkeypatch: pytest.MonkeyPatch,
    num_tokens: int,
    dtype: torch.dtype,
    score_func: str,
) -> None:
    require_b12x()
    device = torch.device("cuda")
    E, top_k = 384, 6
    gen = torch.Generator(device="cpu").manual_seed(1000 + num_tokens)
    logits = (
        torch.randn((num_tokens, E), generator=gen, dtype=torch.float32) * 1.5
    ).to(device=device, dtype=dtype)
    corr_bias = (torch.randn((E,), generator=gen, dtype=torch.float32) * 0.2).to(device)
    img_bias = (torch.randn((E,), generator=gen, dtype=torch.float32) * 0.25).to(device)
    img_mask = (torch.rand((num_tokens,), generator=gen) < 0.35).to(device)
    valid_tokens = torch.tensor([num_tokens - 17], dtype=torch.int32, device=device)

    for has_bias, has_img, has_valid, renorm in (
        (False, False, False, True),
        (True, False, False, True),
        (True, True, True, False),
    ):
        cute_logits = torch.empty(
            (num_tokens, top_k), dtype=torch.float32, device=device
        )
        cute_ids = torch.empty((num_tokens, top_k), dtype=torch.int32, device=device)
        cute_weights = torch.empty(
            (num_tokens, top_k), dtype=torch.float32, device=device
        )

        assert routing._can_use_cute_route_topk(
            logits,
            num_tokens=num_tokens,
            num_experts=E,
            top_k=top_k,
            correction_bias=corr_bias if has_bias else None,
            image_correction_bias=img_bias if has_img else None,
            image_mask=img_mask if has_img else None,
        )
        routing.route_topk(
            logits,
            cute_logits,
            cute_ids,
            cute_weights,
            renormalize=renorm,
            score_func=score_func,
            correction_bias=corr_bias if has_bias else None,
            image_correction_bias=img_bias if has_img else None,
            image_mask=img_mask if has_img else None,
            num_valid_tokens=valid_tokens if has_valid else None,
            routed_scaling_factor=2.5,
        )

        ref_logits = torch.empty_like(cute_logits)
        ref_ids = torch.empty_like(cute_ids)
        ref_weights = torch.empty_like(cute_weights)
        with monkeypatch.context() as mp:
            mp.setattr(routing, "_can_use_cute_route_topk", lambda *a, **k: False)
            routing.route_topk(
                logits,
                ref_logits,
                ref_ids,
                ref_weights,
                renormalize=renorm,
                score_func=score_func,
                correction_bias=corr_bias if has_bias else None,
                image_correction_bias=img_bias if has_img else None,
                image_mask=img_mask if has_img else None,
                num_valid_tokens=valid_tokens if has_valid else None,
                routed_scaling_factor=2.5,
            )

        torch.cuda.synchronize()
        assert torch.equal(cute_ids, ref_ids), (
            f"ID mismatch for M={num_tokens} {dtype} {score_func} "
            f"bias={has_bias} img={has_img} valid={has_valid} renorm={renorm}"
        )
        torch.testing.assert_close(cute_logits, ref_logits, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cute_weights, ref_weights, atol=1e-5, rtol=1e-5)


def test_csf_inline_branchless_vs_branched_parity() -> None:
    require_b12x()
    device = torch.device("cuda")
    E, K, N = 16, 1024, 512
    gen = torch.Generator(device="cpu").manual_seed(315)
    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    w13_csf, s13_cpu = _make_csf_planes(E, 2 * N, K // 32, 316)
    w2_csf, s2_cpu = _make_csf_planes(E, K, N // 32, 317)

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=N
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.Mxfp4CsfWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_scales=w13_csf,
            w2_scales=w2_csf,
            w13_scale_scratch=torch.empty_like(s13_cpu, device=device),
            w2_scale_scratch=torch.empty_like(s2_cpu, device=device),
        ),
    )

    M, top_k = 128, 4
    x = (torch.randn((M, K), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.randint(0, E, (M, top_k), generator=gen, dtype=torch.int32).to(
        device
    )
    topk_weights = F.softmax(torch.randn((M, top_k), generator=gen), dim=-1).to(device)

    cap = ExecutionCapacity(max_tokens=M, top_k=top_k)
    override_inline = tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=64,
        dynamic_route_mode="grouped",
        csf_inline_scales=True,
    )
    override_mat = tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=64,
        dynamic_route_mode="grouped",
        csf_inline_scales=False,
    )

    out_branchless = torch.empty((M, K), dtype=torch.bfloat16, device=device)
    out_materialized = torch.empty((M, K), dtype=torch.bfloat16, device=device)

    for cfg, out in (
        (override_inline, out_branchless),
        (override_mat, out_materialized),
    ):
        ep = fused_moe.plan_execution(
            experts=experts,
            capacity=cap,
            routing=fused_moe.RoutingSpec(deterministic_output=True),
            override=cfg,
        )
        sess = PreparationSession(compile_workers=0, autotune=False)
        box: dict[str, object] = {}

        def _prep(st, o=out):
            sc = [
                torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
                for spec in st.scratch.scratch_specs()
            ]
            b = st.bind(
                a=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=o,
                scratch=sc,
                input_scales_static=True,
            )
            box["st"] = st
            box["b"] = b
            return PreparedCall(run=lambda: st.run(b))

        sess.prepare((ep.request(name="run", prepare_call=_prep),))
        box["st"].run(box["b"])
        torch.cuda.synchronize()

    # Branchless CSF inline scales must match materialized CSF decode identically.
    assert torch.equal(out_branchless, out_materialized)

    # Also verify branched vs branchless CsfInlineReader default contract directly.
    assert (
        inspect.signature(csf_inline.CsfInlineReader.__init__)
        .parameters["branchless"]
        .default
        is True
    )


@pytest.mark.parametrize("intermediate_size", [768, 576])
@pytest.mark.parametrize("num_tokens", [128, 1024, 3072, 6144])
def test_w4a8_prefill_strided_a_preinit_scatter_and_asym_csf(
    intermediate_size: int,
    num_tokens: int,
) -> None:
    """Verify W4A8 Phase 1 & Phase 2 prefill across TP=3 (N=768) & TP=4 (N=576) shapes."""
    require_b12x()
    device = torch.device("cuda")
    E = 32 if num_tokens < 3072 else 384
    K, top_k = 5120, 6
    # Use E=384 on M=3072 (TP=3 & TP=4) to exercise real Kimi-K2 / DS41 geometry,
    # and E=64 on M=6144 to keep test memory + compile time fast while still hitting M128 & large-M planner.
    if num_tokens == 6144:
        E = 64

    gen = torch.Generator(device="cpu").manual_seed(
        4100 + intermediate_size + num_tokens
    )
    w13 = torch.randint(
        0, 256, (E, 2 * intermediate_size, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(
        0, 256, (E, K, intermediate_size // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w13_csf, s13_cpu = _make_csf_planes(
        E, 2 * intermediate_size, K // 32, 4200 + intermediate_size
    )
    w2_csf, s2_cpu = _make_csf_planes(
        E, K, intermediate_size // 32, 4300 + intermediate_size
    )

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=intermediate_size
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.Mxfp4CsfWeights(
            w13=w13.clone(),
            w2=w2.clone(),
            w13_scales=w13_csf,
            w2_scales=w2_csf,
            w13_scale_scratch=torch.empty_like(s13_cpu, device=device),
            w2_scale_scratch=torch.empty_like(s2_cpu, device=device),
        ),
    )

    x_bf16 = (torch.randn((num_tokens, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    topk_weights = F.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(device)

    # Pack into strided FFN shard buffer (stride = 5328 B/row) via MXFP8 row quantizer.
    shapes = mxfp8.dense_rows_storage_shapes(num_tokens, K)
    a_contig = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
    a_scales_contig = torch.empty(shapes[1], dtype=torch.uint8, device=device)
    a_smma_tmp = torch.empty(shapes[2], dtype=torch.uint8, device=device)
    mxfp8_rows.quantize_mxfp8_rows_cute(x_bf16, a_contig, a_scales_contig, a_smma_tmp)
    row_bytes = K + K // 32 + 8 * top_k  # 5328
    packed = torch.empty((num_tokens, row_bytes), dtype=torch.uint8, device=device)
    packed[:, :K].copy_(a_contig.view(torch.uint8))
    packed[:, K : K + K // 32].copy_(a_scales_contig.view(num_tokens, K // 32))
    a_strided = packed[:, :K].view(torch.float8_e4m3fn)
    a_scales_strided = packed[:, K : K + K // 32]

    tile_m = 128 if num_tokens >= 1024 else 64
    cfg_base = tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped",
        csf_inline_scales=False,
        csf_inline_phase2=False,
    )
    cfg_asym = tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=tile_m,
        dynamic_route_mode="grouped",
        csf_inline_scales=False,
        csf_inline_phase2=True,
    )

    # 1. Baseline contiguous MXFP8 with materialized scales & zeroed scatter.
    cap_base = ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8",
        skip_zero_scatter=False,
    )
    ep_base = fused_moe.plan_execution(
        experts=experts, capacity=cap_base, override=cfg_base
    )
    out_base = torch.empty((num_tokens, K), dtype=torch.bfloat16, device=device)
    sess_base = PreparationSession(compile_workers=0, autotune=False)
    box_base: dict[str, object] = {}

    def _prep_base(st):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in st.scratch.scratch_specs()
        ]
        b = st.bind(
            a=a_contig,
            a_scales=a_scales_contig,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_base,
            scratch=sc,
            input_scales_static=True,
        )
        box_base["st"] = st
        box_base["b"] = b
        return PreparedCall(run=lambda: st.run(b))

    sess_base.prepare((ep_base.request(name="base", prepare_call=_prep_base),))
    out_base.zero_()
    box_base["st"].run(box_base["b"])
    torch.cuda.synchronize()
    assert torch.isfinite(out_base).all()

    # 2. Strided A-read + pre-initialized scatter (skip_zero_scatter=True) + asymmetric CSF Phase 2
    #    + pre_phase2_event async stream handoff!
    residual = (torch.randn((num_tokens, K), generator=gen) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    out_wave315 = residual.clone()
    cap_preinit = ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8",
        skip_zero_scatter=True,
        reserve_sms=4 if num_tokens >= 3072 else 0,
    )
    ep_asym = fused_moe.plan_execution(
        experts=experts, capacity=cap_preinit, override=cfg_asym
    )

    side_stream = torch.cuda.Stream(device=device)
    ev = torch.cuda.Event()
    sess_asym = PreparationSession(compile_workers=0, autotune=False)
    box_asym: dict[str, object] = {}

    def _prep_asym(st):
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in st.scratch.scratch_specs()
        ]
        b = st.bind(
            a=a_strided,
            a_scales=a_scales_strided,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_wave315,
            scratch=sc,
            input_scales_static=True,
        )
        box_asym["st"] = st
        box_asym["b"] = b
        return PreparedCall(run=lambda: st.run(b, pre_phase2_event=ev))

    sess_asym.prepare((ep_asym.request(name="asym", prepare_call=_prep_asym),))
    assert box_asym["st"].uses_asym_csf_phase2(num_tokens=num_tokens) is True
    assert fused_moe.uses_asym_csf_phase2(ep_asym, num_tokens=num_tokens) is True
    assert (
        fused_moe.plan_uses_split_materialized_dynamic(ep_asym, num_tokens=num_tokens)
        is True
    )
    with torch.cuda.stream(side_stream):
        # Simulate shared expert writing residual into out_wave315 before Phase 2.
        out_wave315.copy_(residual)
        ev.record(side_stream)
    box_asym["st"].run(box_asym["b"], pre_phase2_event=ev)
    torch.cuda.synchronize()

    expected = (out_base.to(torch.float32) + residual.to(torch.float32)).to(
        torch.bfloat16
    )
    max_diff = (
        (out_wave315.to(torch.float32) - expected.to(torch.float32)).abs().max().item()
    )
    cos = F.cosine_similarity(
        out_wave315.to(torch.float32).flatten(),
        expected.to(torch.float32).flatten(),
        dim=0,
    ).item()
    # Atomic scatter order across CTAs can differ slightly in BF16/FP32 rounding when residual is pre-loaded.
    assert cos > 0.9999, f"cosine similarity too low: {cos} (max_diff={max_diff})"
    assert max_diff <= 0.125 * expected.to(torch.float32).abs().max().item() + 1e-2


def test_w4a8_prefill_asym_csf_scale_expansion_export_freeze_graph_replay(tmp_path):
    """Exporting csf_inline_phase2=True with scale_expansion under prime=False, compile_workers=1 passes resident checks and frozen graph replay."""
    require_b12x()
    device = torch.device("cuda")
    E, K, N, top_k = 32, 5120, 576, 6
    num_tokens = 1024
    gen = torch.Generator(device="cpu").manual_seed(4200)
    w13 = torch.randint(
        0, 256, (E, 2 * N, K // 2), generator=gen, dtype=torch.uint8
    ).to(device)
    w2 = torch.randint(0, 256, (E, K, N // 2), generator=gen, dtype=torch.uint8).to(
        device
    )
    w13_csf, s13_cpu = _make_csf_planes(E, 2 * N, K // 32, 4201)
    w2_csf, s2_cpu = _make_csf_planes(E, K, N // 32, 4202)

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=None
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=E, hidden_size=K, intermediate_size=N
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.Mxfp4CsfWeights(
            w13=w13,
            w2=w2,
            w13_scales=w13_csf,
            w2_scales=w2_csf,
            w13_scale_scratch=torch.empty_like(s13_cpu, device=device),
            w2_scale_scratch=torch.empty_like(s2_cpu, device=device),
        ),
    )
    assert experts._impl.nvfp4_csf is not None
    assert experts._impl.nvfp4_csf.bitmap_routes is True

    expansion = fused_moe.plan_scale_expansion(
        experts, routes=num_tokens * top_k, ids_dtype=torch.int32
    )
    cfg_asym = tuning.MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        csf_inline_scales=False,
        csf_inline_phase2=True,
    )
    cap = ExecutionCapacity(
        max_tokens=num_tokens,
        top_k=top_k,
        input_format="mxfp8",
        skip_zero_scatter=True,
    )
    ep = fused_moe.plan_execution(
        experts=experts,
        capacity=cap,
        override=cfg_asym,
        scale_expansion=expansion,
    )

    x_bf16 = (torch.randn((num_tokens, K), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    shapes = mxfp8.dense_rows_storage_shapes(num_tokens, K)
    a_q = torch.empty(shapes[0], dtype=torch.float8_e4m3fn, device=device)
    a_sf = torch.empty(shapes[1], dtype=torch.uint8, device=device)
    a_tmp = torch.empty(shapes[2], dtype=torch.uint8, device=device)
    mxfp8_rows.quantize_mxfp8_rows_cute(x_bf16, a_q, a_sf, a_tmp)
    topk_ids = torch.randint(
        0, E, (num_tokens, top_k), generator=gen, dtype=torch.int32
    ).to(device)
    topk_weights = F.softmax(
        torch.randn((num_tokens, top_k), generator=gen), dim=-1
    ).to(device)
    out = torch.zeros((num_tokens, K), device=device, dtype=torch.bfloat16)

    with PreparationSession(
        device=device,
        autotune=False,
        prime=False,
        compile_workers=1,
        cache_dir=str(tmp_path / "asym-export"),
    ) as sess:

        def prep_scales(st):
            act = torch.empty(E, dtype=torch.int32, device=device)
            b = st.bind(
                ids=topk_ids,
                out13=experts._impl.w1_blockscale,
                out2=experts._impl.w2_blockscale,
                scratch=act,
            )
            return PreparedCall(run=b.run, owners=(act, b))

        def prep_moe(st):
            sc = [
                torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
                for spec in st.scratch.scratch_specs()
            ]
            b = st.bind(
                a=a_q,
                a_scales=a_sf,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                output=out,
                scratch=sc,
                input_scales_static=True,
            )
            return PreparedCall(run=lambda: st.run(b), owners=(*sc, b))

        sess.prepare(
            (
                expansion.request(name="scales", prepare_call=prep_scales),
                ep.request(name="moe", dependencies=("scales",), prepare_call=prep_moe),
            )
        )
        assert fused_moe.uses_asym_csf_phase2(ep, num_tokens=num_tokens) is True
        assert (
            fused_moe.plan_uses_split_materialized_dynamic(ep, num_tokens=num_tokens)
            is True
        )
        assert fused_moe.plan_uses_split_materialized_dynamic(ep) is True
        assert (
            fused_moe.plan_uses_split_materialized_dynamic(ep.prepared.state.scratch)
            is True
        )

        sess.freeze()
        sc = [
            torch.zeros(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in ep.scratch_specs()
        ]
        binding = fused_moe.bind(
            ep,
            a=a_q,
            a_scales=a_sf,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out,
            scratch=sc,
            input_scales_static=True,
        )
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                assert fused_moe.expand_w1_scales(experts, ep) is True
                fused_moe.run(binding=binding)
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()
        assert torch.isfinite(out).all()
        assert out.abs().max().item() > 0.0
