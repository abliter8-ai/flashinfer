"""CUDA tests for SM120 split-lagged mHC, prequantized compact W4A8 MoE, and BF16 TC-GEMV split_k=5,10."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import pytest
import torch
from cutlass import Float32, Int32, Int64, Uint32

from b12x._lib.compile_plan import load_programs
from b12x._lib.intrinsics.sync import spin_wait_global_eq_i32, st_release_gpu_u32
from b12x._lib.quant.mxfp8_rows import quantize_mxfp8_rows_cute
from b12x.gemm import bf16_gemv
from b12x.gemm.bf16_gemv._tuning import (
    GemvConfig,
    GemvQuery,
    _tc_split_k_candidates,
)
from b12x.moe import fused_moe
from b12x.moe.fused_moe._binding_ops import (
    prepared_moe_out,
    prepared_moe_prequant_out,
    supports_prequant_mxfp8,
)
from b12x.norm import mhc
from b12x.norm.mhc import _impl as mhc_impl
from b12x.norm.mhc import _split_lagged as _split_lagged_mod
from b12x.norm.mhc._split_lagged import (
    SPLIT_LAGGED_MAX_TOKENS,
    compile_cluster_post_y_norm,
    compile_readonly_fn_sinkhorn,
    readonly_fn_wide_grid_ctas,
    split_lagged_cluster_size,
    split_lagged_partials_shape,
    supports_split_lagged,
)
from b12x.preparation import PreparationSession, PreparedCall


def _sm120_required():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip("SM120+ required for cluster split-lagged mHC")


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize(
    "tokens", [1, 4, 7, 8, 13, 16, 32, 64, 65, 127, 128, 512, 4096]
)
@pytest.mark.parametrize("pre_only", [False, True])
@pytest.mark.parametrize("norm_dtype", [torch.bfloat16, torch.float32])
def test_split_lagged_mhc_matches_reference_and_emits_bit_exact_mxfp8(
    hidden: int, tokens: int, pre_only: bool, norm_dtype: torch.dtype
):
    _sm120_required()
    if tokens > 128 and (hidden != 5120 or norm_dtype != torch.bfloat16):
        pytest.skip("high-token parity covered on H=5120 BF16")
    if hidden != 5120 and (
        tokens not in (1, 8, 64, 128) or norm_dtype == torch.float32
    ):
        pytest.skip("reduced matrix for non-5120 hidden sizes")
    if (
        hidden == 5120
        and norm_dtype == torch.float32
        and tokens not in (1, 8, 16, 64, 128)
    ):
        pytest.skip("reduced matrix for FP32 norm weights")

    device = torch.device("cuda", torch.cuda.current_device())
    assert SPLIT_LAGGED_MAX_TOKENS == 4096
    assert supports_split_lagged(device, tokens, hidden, norm_dtype)
    assert not supports_split_lagged(device, 0, hidden, norm_dtype)
    assert not supports_split_lagged(
        device, SPLIT_LAGGED_MAX_TOKENS + 1, hidden, norm_dtype
    )

    torch.manual_seed(1234 + hidden + tokens)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device)
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    pre_mix = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    )
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1
    norm_weight = (
        torch.randn(hidden, dtype=norm_dtype, device=device) * 0.2 + 1.0
    ).contiguous()

    op = "pre" if pre_only else "post_pre"
    inv = {
        "operation": op,
        "output_mode": "provided",
        "has_norm_weight": True,
        "norm_weight_dtype": "bfloat16" if norm_dtype == torch.bfloat16 else "float32",
        "expanded_residual": pre_only,
        "rms_eps": 1e-20,
        "hc_eps": 1e-6,
        "sinkhorn_iters": 20,
        "norm_eps": 1e-20,
        "lagged_mix": True,
    }
    plan = mhc.plan(
        mhc.Caps(device=device, max_tokens=tokens, hidden_size=hidden), invocation=inv
    )
    session = PreparationSession(compile_workers=0, autotune=False)
    out_ref = torch.empty((tokens, 4, hidden), dtype=torch.bfloat16, device=device)
    post_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_ref = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    y_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    pre_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    entry = getattr(mhc_impl, f"_b12x_mhc_{op}_impl")
    inputs = (residual,) if pre_only else (x, residual, prev_post, prev_comb)

    def prepare(state):
        scratch = [
            torch.empty(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch_specs()
        ]
        binding = state.bind(
            scratch=scratch,
            tokens=tokens,
            pre_out=pre_ref,
            out=out_ref,
            post=post_ref,
            comb=comb_ref,
            y=y_ref,
        )
        return PreparedCall(
            run=lambda: entry(
                *inputs,
                fn,
                scale,
                bias,
                rms_eps=1e-20,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_weight=norm_weight,
                norm_eps=1e-20,
                pre_mix=pre_mix,
                binding=binding,
                _state=state,
            )
        )

    session.prepare((plan.request(name="ref", prepare_call=prepare),))
    state = plan._prepared.state
    scratch = [
        torch.empty(spec.nbytes, dtype=spec.dtype, device=device)
        for spec in state.scratch_specs()
    ]
    binding = state.bind(
        scratch=scratch,
        tokens=tokens,
        pre_out=pre_ref,
        out=out_ref,
        post=post_ref,
        comb=comb_ref,
        y=y_ref,
    )
    entry(
        *inputs,
        fn,
        scale,
        bias,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        norm_weight=norm_weight,
        norm_eps=1e-20,
        pre_mix=pre_mix,
        binding=binding,
        _state=state,
    )

    ordinal = int(device.index or 0)
    post_y_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        pre_only,
        1e-20,
        norm_dtype,
        cluster_size=split_lagged_cluster_size(tokens),
        emit_mxfp8=True,
    )
    fn_sink_runner = compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        1e-20,
        1e-6,
        20,
        max_tokens=8 if tokens <= 8 else SPLIT_LAGGED_MAX_TOKENS,
    )
    load_programs(post_y_runner)
    load_programs(fn_sink_runner)

    out_new = torch.empty_like(out_ref)
    y_new = torch.empty_like(y_ref)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    pre_new = torch.empty_like(pre_ref)
    post_new = torch.empty_like(post_ref)
    comb_new = torch.empty_like(comb_ref)

    post_y_runner(
        None if pre_only else x,
        residual,
        None if pre_only else prev_post,
        None if pre_only else prev_comb,
        pre_mix,
        norm_weight,
        out_new,
        y_new,
        a_values=a_values,
        a_scales=a_scales,
    )
    fn_sink_runner(out_new, fn, scale, bias, partials, pre_new, post_new, comb_new)

    av_ref = torch.empty_like(a_values)
    as_ref = torch.empty_like(a_scales)
    am_ref = torch.empty(
        ((tokens + 127) // 128 * ((hidden + 127) // 128) * 512,),
        dtype=torch.uint8,
        device=device,
    )
    quantize_mxfp8_rows_cute(y_new, av_ref, as_ref, am_ref, expected_m=tokens)
    torch.cuda.synchronize()

    torch.testing.assert_close(out_new.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y_new.float(), y_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pre_new, pre_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(post_new, post_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(comb_new, comb_ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(a_values, av_ref)
    assert torch.equal(a_scales, as_ref)

    # Feeding the exact reference residual_out proves ReadOnlyFnPartial + _SplitFinalize
    # matches _FusedPartial + _FusedFinalize to 0 ULP when both launch one CTA per K-tile
    # (M > 8, wide_grid_ctas == hidden // 32, and reference projection_k_splits == hidden // 32),
    # and within <= 1e-5 when either side folds multiple K-tiles per CTA.
    sm_count = _split_lagged_mod._available_sm_count(ordinal)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    full_k_tiles = hidden // 32
    uses_full_wide_grid = readonly_fn_wide_grid_ctas(hidden, sm_count) == full_k_tiles
    ref_full_k_tiles = (
        plan._prepared.selection.config.projection_k_splits == full_k_tiles
    )
    fn_sink_runner(out_ref, fn, scale, bias, partials, pre_new, post_new, comb_new)
    torch.cuda.synchronize()
    if tokens > 8 and uses_full_wide_grid and ref_full_k_tiles:
        assert torch.equal(pre_new, pre_ref)
        assert torch.equal(post_new, post_ref)
        assert torch.equal(comb_new, comb_ref)
    else:
        torch.testing.assert_close(pre_new, pre_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(post_new, post_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(comb_new, comb_ref, atol=1e-5, rtol=1e-5)
        if tokens > 8 and ref_full_k_tiles:
            partials_full = torch.empty(
                split_lagged_partials_shape(tokens, hidden, k_steps=1),
                dtype=torch.float32,
                device=device,
            )
            full_grid_runner = compile_readonly_fn_sinkhorn(
                ordinal,
                hidden,
                1e-20,
                1e-6,
                20,
                max_tokens=SPLIT_LAGGED_MAX_TOKENS,
                wide_grid_ctas=full_k_tiles,
            )
            load_programs(full_grid_runner)
            full_grid_runner(
                out_ref, fn, scale, bias, partials_full, pre_new, post_new, comb_new
            )
            torch.cuda.synchronize()
            assert torch.equal(pre_new, pre_ref)
            assert torch.equal(post_new, post_ref)
            assert torch.equal(comb_new, comb_ref)


@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 64, 128])
def test_split_lagged_mhc_cuda_graph_replay_and_live_mutation(tokens: int):
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    hidden = 5120
    ordinal = int(device.index or 0)

    # Exercise default auto-dispatched runners (cluster_size=None, max_tokens=None).
    post_y_runner = compile_cluster_post_y_norm(
        ordinal, hidden, False, 1e-20, torch.bfloat16, emit_mxfp8=True
    )
    fn_sink_runner = compile_readonly_fn_sinkhorn(ordinal, hidden, 1e-20, 1e-6, 20)
    load_programs(post_y_runner)
    load_programs(fn_sink_runner)

    def make_inputs(seed: int):
        torch.manual_seed(seed)
        return (
            torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5,
            torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5,
            torch.rand(tokens, 4, dtype=torch.float32, device=device),
            torch.softmax(
                torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
            ),
            torch.softmax(
                torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
            ),
        )

    torch.manual_seed(9001 + tokens)
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1
    norm_weight = (
        torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ).contiguous()

    x, residual, prev_post, prev_comb, pre_mix = make_inputs(500 + tokens)
    out = torch.empty_like(residual)
    y = torch.empty_like(x)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    pre_out = torch.empty_like(pre_mix)
    post_out = torch.empty_like(prev_post)
    comb_out = torch.empty_like(prev_comb)

    main_stream = torch.cuda.Stream(device=device)
    aux_stream = torch.cuda.Stream(device=device)

    def run_step():
        post_y_runner(
            x,
            residual,
            prev_post,
            prev_comb,
            pre_mix,
            norm_weight,
            out,
            y,
            a_values=a_values,
            a_scales=a_scales,
            stream=main_stream,
        )
        aux_stream.wait_stream(main_stream)
        with torch.cuda.stream(aux_stream):
            fn_sink_runner(
                out,
                fn,
                scale,
                bias,
                partials,
                pre_out,
                post_out,
                comb_out,
                stream=aux_stream,
            )
        main_stream.wait_stream(aux_stream)

    torch.cuda.synchronize()
    with torch.cuda.stream(main_stream):
        run_step()
    torch.cuda.synchronize()
    eager1 = tuple(
        t.clone() for t in (out, y, a_values, a_scales, pre_out, post_out, comb_out)
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=main_stream):
        run_step()
    with torch.cuda.stream(main_stream):
        graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(
        (out, y, a_values, a_scales, pre_out, post_out, comb_out), eager1, strict=True
    ):
        assert torch.equal(actual, expected)

    # Mutate live inputs in-place on main_stream and verify graph replay matches fresh eager outputs.
    x2, r2, pp2, pc2, pm2 = make_inputs(700 + tokens)
    torch.cuda.synchronize()
    with torch.cuda.stream(main_stream):
        x.copy_(x2)
        residual.copy_(r2)
        prev_post.copy_(pp2)
        prev_comb.copy_(pc2)
        pre_mix.copy_(pm2)
        graph.replay()
    torch.cuda.synchronize()
    replayed2 = tuple(
        t.clone() for t in (out, y, a_values, a_scales, pre_out, post_out, comb_out)
    )
    assert not torch.equal(replayed2[0], eager1[0])
    assert not torch.equal(replayed2[4], eager1[4])

    with torch.cuda.stream(main_stream):
        run_step()
    torch.cuda.synchronize()
    for actual, expected in zip(
        replayed2,
        (out, y, a_values, a_scales, pre_out, post_out, comb_out),
        strict=True,
    ):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
def test_compact_micro_moe_prequant_mxfp8_is_bit_exact(tokens: int):
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(404 + tokens)
    num_experts, hidden, inter, top_k = 64, 5120, 192, 6
    w1_fp4 = torch.randint(
        0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8, device=device
    )
    w2_fp4 = torch.randint(
        0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8, device=device
    )
    w1_sc = torch.randint(
        124,
        130,
        (num_experts, 2 * inter, hidden // 32),
        dtype=torch.uint8,
        device=device,
    )
    w2_sc = torch.randint(
        124, 130, (num_experts, hidden, inter // 32), dtype=torch.uint8, device=device
    )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)

    wplan = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden, intermediate_size=inter
        ),
    )
    experts = fused_moe.prepare_weights(
        plan=wplan,
        weights=fused_moe.PackedWeights(
            w13=w1_fp4,
            w2=w2_fp4,
            w13_block_scales=w1_sc,
            w2_block_scales=w2_sc,
            w13_global_scales=ones,
            w2_global_scales=ones,
        ),
    )

    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    residual = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device)
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    )
    pre_mix = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    )
    norm_w = (
        torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ).contiguous()
    res_out = torch.empty_like(residual)
    y_norm = torch.empty_like(x)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)
    a_scales = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)

    runner = compile_cluster_post_y_norm(
        int(device.index or 0), hidden, False, 1e-20, torch.bfloat16, emit_mxfp8=True
    )
    load_programs(runner)
    runner(
        x,
        residual,
        prev_post,
        prev_comb,
        pre_mix,
        norm_w,
        res_out,
        y_norm,
        a_values,
        a_scales,
    )

    ids = torch.randint(
        0, num_experts, (tokens, top_k), dtype=torch.int32, device=device
    )
    weights = torch.softmax(
        torch.randn(tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )
    out_ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
    out_prequant = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

    plan = fused_moe.plan_execution(
        experts=experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=tokens, top_k=top_k),
    )
    session = PreparationSession(compile_workers=0, autotune=False)

    def prepare(state):
        sc = [
            torch.empty(spec.nbytes, dtype=spec.dtype, device=device)
            for spec in state.scratch.scratch_specs()
        ]
        binding = state.bind(
            a=y_norm,
            topk_ids=ids,
            topk_weights=weights,
            output=out_ref,
            scratch=sc,
            input_scales_static=True,
        )
        return PreparedCall(run=lambda: state.run(binding))

    session.prepare((plan.request(name=f"moe_{tokens}", prepare_call=prepare),))
    assert supports_prequant_mxfp8(plan, tokens)
    scratch = torch.empty(
        plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
    )
    prepared_moe_out(
        y_norm,
        weights,
        ids,
        out_ref,
        scratch,
        [],
        [],
        plan.handle,
        True,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
    )
    prepared_moe_prequant_out(
        y_norm,
        a_values,
        a_scales,
        weights,
        ids,
        out_prequant,
        scratch,
        [],
        [],
        plan.handle,
        True,
        None,
        None,
        None,
        None,
        None,
        False,
        None,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_prequant, out_ref)


@pytest.mark.parametrize("split_k", [5, 10])
def test_bf16_tc_gemv_router_split_k_5_and_10(split_k: int):
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    query = GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        output_dtype="float32",
        max_rows=8,
        in_features=5120,
        out_features=384,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
    )
    assert split_k in _tc_split_k_candidates(query)
    torch.manual_seed(77 + split_k)
    x = torch.randn(8, 5120, dtype=torch.bfloat16, device=device) * 0.5
    w = torch.randn(384, 5120, dtype=torch.bfloat16, device=device) * 0.05
    out = torch.empty(8, 384, dtype=torch.float32, device=device)
    plan = bf16_gemv.plan(query, override=GemvConfig(backend="tc", split_k=split_k))
    session = PreparationSession(compile_workers=0)
    session.prepare(
        (
            plan.request(
                name=f"router_sk{split_k}",
                prepare_call=lambda st: PreparedCall(run=lambda: st.run(x, w, out=out)),
            ),
        )
    )
    plan._prepared.state.run(x, w, out=out)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, x.float() @ w.float().T, atol=5e-2, rtol=1e-2)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 6, 8])
def test_readonly_fn_m8_capped_grid_matches_reference_and_replays_graph(
    hidden: int, tokens: int
):
    from b12x.norm.mhc._split_lagged import readonly_fn_m8_grid_ctas

    assert readonly_fn_m8_grid_ctas(hidden, 48) == 40
    assert readonly_fn_m8_grid_ctas(hidden, 188) == (hidden // 32) // 2

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(1400 + hidden + tokens)
    residual_out = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden, k_steps=1),
        dtype=torch.float32,
        device=device,
    )
    pre_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_full = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_cap = torch.empty_like(pre_full)
    post_cap = torch.empty_like(post_full)
    comb_cap = torch.empty_like(comb_full)

    runner_full = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=8, m8_grid_ctas=hidden // 32
    )
    runner_cap = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=8, m8_grid_ctas=40
    )
    load_programs(runner_full)
    load_programs(runner_cap)

    runner_full(residual_out, fn, scale, bias, partials, pre_full, post_full, comb_full)
    runner_cap(residual_out, fn, scale, bias, partials, pre_cap, post_cap, comb_cap)
    torch.cuda.synchronize()
    torch.testing.assert_close(pre_cap, pre_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_cap, post_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_cap, comb_full, atol=2e-5, rtol=2e-5)

    eager = (pre_cap.clone(), post_cap.clone(), comb_cap.clone())
    pre_cap.zero_()
    post_cap.zero_()
    comb_cap.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner_cap(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_cap,
            post_cap,
            comb_cap,
            stream=stream,
        )
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip((pre_cap, post_cap, comb_cap), eager, strict=True):
        assert torch.equal(actual, expected)


def test_readonly_fn_wide_grid_cap_and_lagged_tma_threshold():
    from b12x.norm.mhc import _split_lagged as split_lagged
    from b12x.norm.mhc import _tuning as mhc_tuning

    assert mhc_tuning._LAGGED_TMA_MIN_TOKENS == 256
    assert mhc_tuning.TUNING.candidate_contract_version == 48

    for hidden in (4096, 5120, 7168):
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 48) == 40
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 52) == 48
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 64) == 56
        assert split_lagged.readonly_fn_wide_grid_ctas(hidden, 40) == 32
        assert (
            split_lagged.readonly_fn_wide_grid_ctas(hidden, 128) == (hidden // 32) // 2
        )
        assert (
            split_lagged.readonly_fn_wide_grid_ctas(hidden, 188) == (hidden // 32) // 2
        )
        for sm_count in (40, 48, 52, 64):
            ctas = split_lagged.readonly_fn_wide_grid_ctas(hidden, sm_count)
            assert sm_count - ctas >= 4
            assert ctas % 8 == 0

    partial = split_lagged.ReadOnlyFnPartial(5120, num_partials=40)
    assert partial.num_partials == 40
    assert partial.splits == 40
    assert partial.max_iters == 4
    finalize = split_lagged._SplitFinalize(5120, 1e-6, 1e-6, 20, num_partials=40)
    assert finalize.splits == 40
    assert finalize.num_warps == 8
    assert finalize.splits_per_warp == 5

    with pytest.raises(ValueError, match="num_partials"):
        split_lagged.ReadOnlyFnPartial(5120, num_partials=161)
    with pytest.raises(ValueError, match="positive num_partials"):
        split_lagged._SplitFinalize(5120, 1e-6, 1e-6, 20, num_partials=0)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [9, 24, 64])
def test_readonly_fn_wide_capped_grid_matches_reference_and_replays_graph(
    hidden: int, tokens: int
):
    from b12x.norm.mhc._split_lagged import readonly_fn_wide_grid_ctas

    assert readonly_fn_wide_grid_ctas(hidden, 48) == 40
    assert readonly_fn_wide_grid_ctas(hidden, 188) == (hidden // 32) // 2

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(1500 + hidden + tokens)
    residual_out = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden, k_steps=1),
        dtype=torch.float32,
        device=device,
    )
    pre_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_full = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_full = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_cap = torch.empty_like(pre_full)
    post_cap = torch.empty_like(post_full)
    comb_cap = torch.empty_like(comb_full)

    runner_full = compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        1e-20,
        1e-6,
        20,
        max_tokens=tokens,
        wide_grid_ctas=hidden // 32,
    )
    runner_cap = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=tokens, wide_grid_ctas=40
    )
    load_programs(runner_full)
    load_programs(runner_cap)

    runner_full(residual_out, fn, scale, bias, partials, pre_full, post_full, comb_full)
    runner_cap(residual_out, fn, scale, bias, partials, pre_cap, post_cap, comb_cap)
    torch.cuda.synchronize()
    torch.testing.assert_close(pre_cap, pre_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_cap, post_full, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_cap, comb_full, atol=2e-5, rtol=2e-5)

    eager = (pre_cap.clone(), post_cap.clone(), comb_cap.clone())
    pre_cap.zero_()
    post_cap.zero_()
    comb_cap.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner_cap(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_cap,
            post_cap,
            comb_cap,
            stream=stream,
        )
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip((pre_cap, post_cap, comb_cap), eager, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 2, 4, 7, 8, 9, 16])
def test_readonly_fn_fused_m18_matches_reference_and_replays_graph(
    hidden: int, tokens: int
):
    from b12x.norm.mhc._split_lagged import (
        SPLIT_LAGGED_FUSED_MAX_TOKENS,
        readonly_fn_fused_m18_grid_ctas,
    )

    assert SPLIT_LAGGED_FUSED_MAX_TOKENS == 8
    assert readonly_fn_fused_m18_grid_ctas(5120, 188) == 80
    assert readonly_fn_fused_m18_grid_ctas(4096, 188) == 64
    assert readonly_fn_fused_m18_grid_ctas(7168, 188) == 56
    assert (hidden // 32) % readonly_fn_fused_m18_grid_ctas(hidden, 48) == 0

    if hidden != 5120 and tokens not in (1, 8):
        pytest.skip("reduced matrix for non-5120 hidden sizes")

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(2400 + hidden + tokens)
    residual_out = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    arrive_counter = torch.zeros((1,), dtype=torch.int32, device=device)
    pre_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_ref = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_fused = torch.empty_like(pre_ref)
    post_fused = torch.empty_like(post_ref)
    comb_fused = torch.empty_like(comb_ref)

    runner = compile_readonly_fn_sinkhorn(ordinal, hidden, 1e-20, 1e-6, 20)
    load_programs(runner)

    # 2-kernel baseline (arrive_counter=None) vs single-launch ReadOnlyFnFusedM18
    runner(residual_out, fn, scale, bias, partials, pre_ref, post_ref, comb_ref)
    runner(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_fused,
        post_fused,
        comb_fused,
        arrive_counter=arrive_counter,
    )
    torch.cuda.synchronize()
    assert int(arrive_counter.item()) == 0
    torch.testing.assert_close(pre_fused, pre_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_fused, post_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_fused, comb_ref, atol=2e-5, rtol=2e-5)

    # 100 consecutive CUDA-graph replays verify counter reset and deterministic output
    eager = (pre_fused.clone(), post_fused.clone(), comb_fused.clone())
    pre_fused.zero_()
    post_fused.zero_()
    comb_fused.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_fused,
            post_fused,
            comb_fused,
            stream=stream,
            arrive_counter=arrive_counter,
        )
    with torch.cuda.stream(stream):
        for _ in range(100):
            graph.replay()
    torch.cuda.synchronize()
    assert int(arrive_counter.item()) == 0
    for actual, expected in zip(
        (pre_fused, post_fused, comb_fused), eager, strict=True
    ):
        assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 65])
def test_readonly_fn_wait_pdl_false_parity_and_cuda_graph_gpu(tokens: int) -> None:
    """Verify wait_pdl=False numerical parity and CUDA-graph determinism across all 4 ReadOnlyFn kernels."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    hidden = 5120
    torch.manual_seed(9500 + tokens)
    residual_out = (
        torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn((24,), dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    pre_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_ref = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_nowait = torch.empty_like(pre_ref)
    post_nowait = torch.empty_like(post_ref)
    comb_nowait = torch.empty_like(comb_ref)

    runner_wait = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, wait_pdl=True
    )
    runner_nowait = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, wait_pdl=False
    )
    load_programs(runner_wait)
    load_programs(runner_nowait)

    # 2-kernel path: ReadOnlyFnPartialM8 + _SplitFinalize (M<=8) or ReadOnlyFnPartial 16-lane CG + _SplitFinalize (M>8).
    runner_wait(residual_out, fn, scale, bias, partials, pre_ref, post_ref, comb_ref)
    runner_nowait(
        residual_out, fn, scale, bias, partials, pre_nowait, post_nowait, comb_nowait
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(pre_nowait, pre_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(post_nowait, post_ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(comb_nowait, comb_ref, atol=2e-5, rtol=2e-5)

    # Single-launch ReadOnlyFnFusedM18 path for M <= 8 with wait_pdl=False.
    arrive_counter = torch.zeros((1,), dtype=torch.int32, device=device)
    if tokens <= 8:
        pre_fused = torch.empty_like(pre_ref)
        post_fused = torch.empty_like(post_ref)
        comb_fused = torch.empty_like(comb_ref)
        runner_nowait(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_fused,
            post_fused,
            comb_fused,
            arrive_counter=arrive_counter,
        )
        torch.cuda.synchronize()
        assert int(arrive_counter.item()) == 0
        torch.testing.assert_close(pre_fused, pre_ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(post_fused, post_ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(comb_fused, comb_ref, atol=2e-5, rtol=2e-5)

    # 50x CUDA-graph replay determinism for wait_pdl=False (fused for M<=8, 2-kernel CG for M>8).
    expected = (pre_nowait.clone(), post_nowait.clone(), comb_nowait.clone())
    pre_nowait.zero_()
    post_nowait.zero_()
    comb_nowait.zero_()
    stream = torch.cuda.Stream(device=device)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        runner_nowait(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_nowait,
            post_nowait,
            comb_nowait,
            stream=stream,
            arrive_counter=arrive_counter if tokens <= 8 else None,
        )
    with torch.cuda.stream(stream):
        for _ in range(50):
            graph.replay()
    torch.cuda.synchronize()
    if tokens <= 8:
        assert int(arrive_counter.item()) == 0
    for actual, ref in zip(
        (pre_nowait, post_nowait, comb_nowait), expected, strict=True
    ):
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)


def test_readonly_fn_wait_pdl_contract_cpu() -> None:
    """Host-only contract check for wait_pdl plumbing on ReadOnlyFn kernels and cache key."""
    import inspect

    from b12x.norm.mhc import _split_lagged as sl

    fused_default = sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20)
    assert fused_default.use_pdl is True
    assert fused_default.wait_pdl is True

    fused_nowait = sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20, wait_pdl=False)
    assert fused_nowait.use_pdl is True
    assert fused_nowait.wait_pdl is False

    partial_m8 = sl.ReadOnlyFnPartialM8(5120, wait_pdl=False)
    assert partial_m8.use_pdl is True
    assert partial_m8.wait_pdl is False

    partial_wide = sl.ReadOnlyFnPartial(5120, wait_pdl=False)
    assert partial_wide.use_pdl is True
    assert partial_wide.wait_pdl is False

    sig = inspect.signature(sl.compile_readonly_fn_sinkhorn)
    assert "wait_pdl" in sig.parameters
    assert sig.parameters["wait_pdl"].default is True

    ctx_sig = inspect.signature(sl._readonly_fn_cache_context_key)
    assert "wait_pdl" in ctx_sig.parameters
    assert ctx_sig.parameters["wait_pdl"].default is True

    import ast

    compile_tree = ast.parse(
        inspect.getsource(sl.compile_readonly_fn_sinkhorn.__wrapped__)
    )
    finalize_wait_pdl_calls = [
        node
        for node in ast.walk(compile_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_SplitFinalize"
        and any(
            kw.arg == "use_pdl"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "wait_pdl"
            for kw in node.keywords
        )
    ]
    assert len(finalize_wait_pdl_calls) == 2

    for cls in (sl.ReadOnlyFnFusedM18, sl.ReadOnlyFnPartialM8, sl.ReadOnlyFnPartial):
        src = inspect.getsource(cls.kernel)
        # Both entry wait and exit launch_dependents must be gated on self.use_pdl and self.wait_pdl.
        assert src.count("self.use_pdl and self.wait_pdl") == 2
        assert "griddepcontrol_launch_dependents()" in src
        # Non-wait_pdl path must bypass L1 via ld_global_cg_v4_u32 for res_ptr loads.
        assert "ld_global_cg_v4_u32(" in src
        assert "if cutlass.const_expr(self.wait_pdl):" in src
        assert src.index("if cutlass.const_expr(self.wait_pdl):") < src.index(
            "ld_global_cg_v4_u32("
        )
        # _load_b_stage hoists fn_base 16B alignment check outside the 3-iteration loop.
        load_src = inspect.getsource(cls._load_b_stage)
        assert load_src.index(
            "fn_aligned = (fn_base & Int64(15)) == Int64(0)"
        ) < load_src.index("for i in cutlass.range_constexpr(3):")

    # ReadOnlyFnFusedM18 should only invoke sync_threads() + griddepcontrol_launch_dependents()
    # inside the last-arriving CTA branch (after Sinkhorn finalizes pre/post/comb), avoiding a
    # redundant barrier and dependent-launch instruction on the non-last CTAs that exit immediately.
    import textwrap

    fused_tree = ast.parse(
        textwrap.dedent(inspect.getsource(sl.ReadOnlyFnFusedM18.kernel))
    )
    launch_nodes = [
        node
        for node in ast.walk(fused_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "griddepcontrol_launch_dependents"
    ]
    assert len(launch_nodes) == 1
    last_cta_ifs = [
        node
        for node in ast.walk(fused_tree)
        if isinstance(node, ast.If) and "is_last_smem" in ast.unparse(node.test)
    ]
    assert len(last_cta_ifs) == 1
    assert any(n is launch_nodes[0] for n in ast.walk(last_cta_ifs[0])), (
        "ReadOnlyFnFusedM18 must only launch PDL dependents from the last-arriving CTA"
    )


def test_readonly_fn_done_flag_contract_cpu() -> None:
    """Host-only contract check for has_done_flag plumbing, validation, and alias guards."""
    import ast
    import inspect

    from b12x.norm.mhc import _alias as mhc_alias
    from b12x.norm.mhc import _split_lagged as sl

    fused_default = sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20)
    assert fused_default.has_done_flag is False
    fused_signal = sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20, has_done_flag=True)
    assert fused_signal.has_done_flag is True

    fin_default = sl._SplitFinalize(5120, 1e-20, 1e-6, 20, num_partials=40)
    assert fin_default.has_done_flag is False
    fin_signal = sl._SplitFinalize(
        5120, 1e-20, 1e-6, 20, num_partials=40, has_done_flag=True
    )
    assert fin_signal.has_done_flag is True

    sig = inspect.signature(sl.compile_readonly_fn_sinkhorn)
    assert "has_done_flag" in sig.parameters
    assert sig.parameters["has_done_flag"].default is False

    ctx_sig = inspect.signature(sl._readonly_fn_cache_context_key)
    assert "has_done_flag" in ctx_sig.parameters
    assert ctx_sig.parameters["has_done_flag"].default is False

    grid_sig = inspect.signature(sl.readonly_fn_fused_m18_grid_ctas)
    assert "concurrent_consumer" in grid_sig.parameters
    assert grid_sig.parameters["concurrent_consumer"].default is False

    compile_tree = ast.parse(
        inspect.getsource(sl.compile_readonly_fn_sinkhorn.__wrapped__)
    )
    grid_helper_calls = [
        node
        for node in ast.walk(compile_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "readonly_fn_fused_m18_grid_ctas"
        and any(
            kw.arg == "concurrent_consumer"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "has_done_flag"
            for kw in node.keywords
        )
    ]
    assert len(grid_helper_calls) == 1
    finalize_done_flag_calls = [
        node
        for node in ast.walk(compile_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_SplitFinalize"
        and any(
            kw.arg == "has_done_flag"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "has_done_flag"
            for kw in node.keywords
        )
    ]
    assert len(finalize_done_flag_calls) == 2

    fused_done_flag_calls = [
        node
        for node in ast.walk(compile_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ReadOnlyFnFusedM18"
        and any(
            kw.arg == "has_done_flag"
            and isinstance(kw.value, ast.Name)
            and kw.value.id == "has_done_flag"
            for kw in node.keywords
        )
    ]
    assert len(fused_done_flag_calls) == 1

    spec_calls = [
        node
        for node in ast.walk(compile_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_key"
        and len(node.args) >= 3
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value
        in ("norm.mhc.split_finalize", "norm.mhc.readonly_fn_fused_m18")
    ]
    assert len(spec_calls) == 3
    for spec_call in spec_calls:
        key_tuple = spec_call.args[2]
        assert isinstance(key_tuple, ast.Tuple)
        assert any(
            isinstance(elt, ast.Name) and elt.id == "has_done_flag"
            for elt in key_tuple.elts
        )

    for cls in (sl._SplitFinalize, sl.ReadOnlyFnFusedM18):
        src = inspect.getsource(cls.kernel)
        assert "if cutlass.const_expr(self.has_done_flag):" in src
        assert "st_release_gpu_u32(" in src
        assert src.index("if cutlass.const_expr(self.has_done_flag):") < src.index(
            "st_release_gpu_u32("
        )

    # Host-side unit coverage of _validate_flag_word and overlap detection.
    cpu = torch.device("cpu")
    sl._validate_flag_word("done_flag", torch.zeros((1,), dtype=torch.int32), cpu)
    sl._validate_flag_word("done_flag", torch.zeros((1,), dtype=torch.uint32), cpu)
    sl._validate_flag_word("done_flag", torch.zeros((4,), dtype=torch.int32), cpu)

    with pytest.raises(ValueError, match="must be on"):
        sl._validate_flag_word(
            "done_flag", torch.zeros((1,), dtype=torch.int32), torch.device("meta")
        )
    for bad_dtype in (torch.int64, torch.float32, torch.uint8):
        with pytest.raises(ValueError, match="dtype int32 or uint32"):
            sl._validate_flag_word("done_flag", torch.zeros((1,), dtype=bad_dtype), cpu)
    with pytest.raises(ValueError, match="non-empty contiguous"):
        sl._validate_flag_word("done_flag", torch.empty((0,), dtype=torch.int32), cpu)
    with pytest.raises(ValueError, match="non-empty contiguous"):
        sl._validate_flag_word(
            "done_flag", torch.zeros((4,), dtype=torch.int32)[::2], cpu
        )

    shared = torch.zeros((8,), dtype=torch.int32)
    assert mhc_alias.overlaps(shared[:1], shared.view(torch.uint32)[:1])
    assert mhc_alias.overlaps(shared[:1], shared.view(torch.float32)[:2])
    assert not mhc_alias.overlaps(shared[:1], shared[1:2])

    # Auxiliary SM reservation for ReadOnlyFnFusedM18:
    # - Default (concurrent_consumer=False) preserves the 8-SM reserve on <128-SM GPUs.
    # - Opt-in (concurrent_consumer=True, wired from has_done_flag=True) reserves 16 SMs
    #   on 40..127-SM GPUs (<= 32 CTAs on 48-SM SM121) for concurrent 8-CTA consumers.
    # - <40-SM GPUs reserve 8 SMs and >=128-SM GPUs use quarter/half K-tile divisors
    #   regardless of concurrent_consumer.
    assert sl.readonly_fn_fused_m18_grid_ctas(4096, 48) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(5120, 48) == 40
    assert sl.readonly_fn_fused_m18_grid_ctas(7168, 48) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(7168, 70) == 56
    assert sl.readonly_fn_fused_m18_grid_ctas(4096, 40) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(5120, 40) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(7168, 40) == 32
    for sm_count in (40, 48, 64, 70, 110, 127):
        for hidden in (4096, 5120, 7168):
            default_ctas = sl.readonly_fn_fused_m18_grid_ctas(hidden, sm_count)
            assert default_ctas <= sm_count - 8
            assert (hidden // 32) % default_ctas == 0
            concurrent_ctas = sl.readonly_fn_fused_m18_grid_ctas(
                hidden, sm_count, concurrent_consumer=True
            )
            assert concurrent_ctas <= sm_count - 16
            assert concurrent_ctas <= default_ctas
            assert (hidden // 32) % concurrent_ctas == 0
    assert sl.readonly_fn_fused_m18_grid_ctas(4096, 48, concurrent_consumer=True) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(5120, 48, concurrent_consumer=True) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(7168, 48, concurrent_consumer=True) == 32
    assert sl.readonly_fn_fused_m18_grid_ctas(5120, 40, concurrent_consumer=True) == 20
    for concurrent_consumer in (False, True):
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                4096, 34, concurrent_consumer=concurrent_consumer
            )
            == 16
        )
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                5120, 34, concurrent_consumer=concurrent_consumer
            )
            == 20
        )
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                7168, 34, concurrent_consumer=concurrent_consumer
            )
            == 16
        )
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                5120, 16, concurrent_consumer=concurrent_consumer
            )
            == 8
        )
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                4096, 188, concurrent_consumer=concurrent_consumer
            )
            == 64
        )
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                5120, 188, concurrent_consumer=concurrent_consumer
            )
            == 80
        )
        assert (
            sl.readonly_fn_fused_m18_grid_ctas(
                7168, 188, concurrent_consumer=concurrent_consumer
            )
            == 56
        )


_DONE_FLAG_CONSUMER_CACHE: dict[int, object] = {}


class _DoneFlagAcquireConsumer:
    """1-CTA test consumer that acquires done_flag, resets it on-device, and copies outputs."""

    @cute.jit
    def __call__(
        self,
        done_flag_addr: Int64,
        pre_src: cute.Pointer,
        post_src: cute.Pointer,
        comb_src: cute.Pointer,
        pre_dst: cute.Pointer,
        post_dst: cute.Pointer,
        comb_dst: cute.Pointer,
        tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            done_flag_addr,
            cute.make_tensor(pre_src, cute.make_layout((Int64(1) << Int64(20),))),
            cute.make_tensor(post_src, cute.make_layout((Int64(1) << Int64(20),))),
            cute.make_tensor(comb_src, cute.make_layout((Int64(1) << Int64(20),))),
            cute.make_tensor(pre_dst, cute.make_layout((Int64(1) << Int64(20),))),
            cute.make_tensor(post_dst, cute.make_layout((Int64(1) << Int64(20),))),
            cute.make_tensor(comb_dst, cute.make_layout((Int64(1) << Int64(20),))),
            tokens,
        ).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        done_flag_addr: Int64,
        pre_src: cute.Tensor,
        post_src: cute.Tensor,
        comb_src: cute.Tensor,
        pre_dst: cute.Tensor,
        post_dst: cute.Tensor,
        comb_dst: cute.Tensor,
        tokens: Int32,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == Int32(0):
            spin_wait_global_eq_i32(done_flag_addr, Int32(0))
            st_release_gpu_u32(done_flag_addr, Uint32(0))
        cute.arch.sync_threads()
        n_pre = tokens * Int32(4)
        i = tidx
        while i < n_pre:
            pre_dst[Int64(i)] = pre_src[Int64(i)]
            post_dst[Int64(i)] = post_src[Int64(i)]
            i += Int32(128)
        n_comb = tokens * Int32(16)
        j = tidx
        while j < n_comb:
            comb_dst[Int64(j)] = comb_src[Int64(j)]
            j += Int32(128)


def _get_done_flag_acquire_consumer(ordinal: int):
    """Compile and cache a 1-CTA consumer kernel that acquires done_flag, resets it, and copies outputs."""
    cached = _DONE_FLAG_CONSUMER_CACHE.get(ordinal)
    if cached is not None:
        return cached

    from b12x._lib.compiler import compile as b12x_compile, run_compiled
    from b12x._lib.utils.device import (
        cuda_stream_from_int_or_current,
        current_cuda_stream,
    )
    from b12x._lib.utils.pointers import make_ptr

    fake_f32 = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            _DoneFlagAcquireConsumer(),
            Int64(16),
            fake_f32,
            fake_f32,
            fake_f32,
            fake_f32,
            fake_f32,
            fake_f32,
            Int32(1),
            current_cuda_stream(),
        )
        load_programs(compiled)

    def launch(
        done_flag: torch.Tensor,
        pre_src: torch.Tensor,
        post_src: torch.Tensor,
        comb_src: torch.Tensor,
        pre_dst: torch.Tensor,
        post_dst: torch.Tensor,
        comb_dst: torch.Tensor,
        tokens: int,
        stream: torch.cuda.Stream,
    ) -> None:
        run_compiled(
            compiled,
            (
                Int64(done_flag.data_ptr()),
                make_ptr(
                    Float32, pre_src.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    post_src.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    comb_src.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32, pre_dst.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                ),
                make_ptr(
                    Float32,
                    post_dst.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                make_ptr(
                    Float32,
                    comb_dst.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                ),
                Int32(tokens),
                cuda_stream_from_int_or_current(stream.cuda_stream),
            ),
        )

    _DONE_FLAG_CONSUMER_CACHE[ordinal] = launch
    return launch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 4, 5, 7, 8, 9, 16, 25])
def test_readonly_fn_done_flag_parity_and_cuda_graph_gpu(
    hidden: int, tokens: int
) -> None:
    """Verify done_flag signaling on ReadOnlyFnFusedM18 (M<=8) and _SplitFinalize (M=1 split & M>8)."""
    if hidden != 5120 and tokens not in (1, 8, 16):
        pytest.skip("reduced matrix for non-5120 hidden sizes")

    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    torch.manual_seed(7700 + hidden + tokens)
    residual_out = (
        torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
    )
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn((24,), dtype=torch.float32, device=device) * 0.1

    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    arrive_counter = torch.zeros((1,), dtype=torch.int32, device=device)
    done_flag = torch.zeros((1,), dtype=torch.int32, device=device)

    pre_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    post_ref = torch.empty((tokens, 4), dtype=torch.float32, device=device)
    comb_ref = torch.empty((tokens, 4, 4), dtype=torch.float32, device=device)
    pre_sig = torch.empty_like(pre_ref)
    post_sig = torch.empty_like(post_ref)
    comb_sig = torch.empty_like(comb_ref)

    runner_no_flag = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, has_done_flag=False
    )
    runner_flag = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, has_done_flag=True
    )
    load_programs(runner_no_flag)
    load_programs(runner_flag)

    runner_no_flag(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_ref,
        post_ref,
        comb_ref,
        arrive_counter=arrive_counter,
    )
    runner_flag(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_sig,
        post_sig,
        comb_sig,
        arrive_counter=arrive_counter,
        done_flag=done_flag,
    )
    torch.cuda.synchronize()

    from b12x._lib.utils.device import get_active_sm_count

    sm_count = int(get_active_sm_count(ordinal))
    default_fused_ctas = _split_lagged_mod.readonly_fn_fused_m18_grid_ctas(
        hidden, sm_count, concurrent_consumer=False
    )
    flagged_fused_ctas = _split_lagged_mod.readonly_fn_fused_m18_grid_ctas(
        hidden, sm_count, concurrent_consumer=True
    )
    same_default_grid = (tokens > 8) or (default_fused_ctas == flagged_fused_ctas)

    assert int(arrive_counter.item()) == 0
    assert int(done_flag.item()) == 1
    if same_default_grid:
        assert torch.equal(pre_sig, pre_ref)
        assert torch.equal(post_sig, post_ref)
        assert torch.equal(comb_sig, comb_ref)
    else:
        torch.testing.assert_close(pre_sig, pre_ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(post_sig, post_ref, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(comb_sig, comb_ref, atol=2e-5, rtol=2e-5)
        runner_no_flag_matched = compile_readonly_fn_sinkhorn(
            ordinal,
            hidden,
            1e-20,
            1e-6,
            20,
            m8_grid_ctas=flagged_fused_ctas,
            has_done_flag=False,
        )
        load_programs(runner_no_flag_matched)
        pre_matched = torch.empty_like(pre_ref)
        post_matched = torch.empty_like(post_ref)
        comb_matched = torch.empty_like(comb_ref)
        runner_no_flag_matched(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_matched,
            post_matched,
            comb_matched,
            arrive_counter=arrive_counter,
        )
        torch.cuda.synchronize()
        assert int(arrive_counter.item()) == 0
        assert torch.equal(pre_sig, pre_matched)
        assert torch.equal(post_sig, post_matched)
        assert torch.equal(comb_sig, comb_matched)
    pre_sig_eager = pre_sig.clone()
    post_sig_eager = post_sig.clone()
    comb_sig_eager = comb_sig.clone()

    # Verify tokens == 1 split path (raw_finalize_m8 with arrive_counter=None).
    if tokens == 1:
        done_flag.zero_()
        pre_split_ref = torch.empty_like(pre_ref)
        post_split_ref = torch.empty_like(post_ref)
        comb_split_ref = torch.empty_like(comb_ref)
        pre_split_sig = torch.empty_like(pre_ref)
        post_split_sig = torch.empty_like(post_ref)
        comb_split_sig = torch.empty_like(comb_ref)
        runner_no_flag(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_split_ref,
            post_split_ref,
            comb_split_ref,
        )
        runner_flag(
            residual_out,
            fn,
            scale,
            bias,
            partials,
            pre_split_sig,
            post_split_sig,
            comb_split_sig,
            done_flag=done_flag,
        )
        torch.cuda.synchronize()
        assert int(done_flag.item()) == 1
        assert torch.equal(pre_split_sig, pre_split_ref)
        assert torch.equal(post_split_sig, post_split_ref)
        assert torch.equal(comb_split_sig, comb_split_ref)

    # Verify uint32 done_flag dtype is also accepted.
    done_flag_u32 = torch.zeros((1,), dtype=torch.uint32, device=device)
    runner_flag(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_sig,
        post_sig,
        comb_sig,
        arrive_counter=arrive_counter,
        done_flag=done_flag_u32,
    )
    torch.cuda.synchronize()
    assert int(done_flag_u32.item()) == 1
    assert int(arrive_counter.item()) == 0

    # Validation and alias rejections (representative cases).
    if hidden == 5120 and tokens in (4, 16):
        with pytest.raises(ValueError, match="requires done_flag"):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                arrive_counter=arrive_counter,
            )
        with pytest.raises(ValueError, match="does not accept done_flag"):
            runner_no_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_ref,
                post_ref,
                comb_ref,
                arrive_counter=arrive_counter,
                done_flag=done_flag,
            )
        with pytest.raises(ValueError, match="dtype int32 or uint32"):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                arrive_counter=arrive_counter,
                done_flag=torch.zeros((1,), dtype=torch.int64, device=device),
            )
        with pytest.raises(
            ValueError, match="done_flag and arrive_counter must not alias"
        ):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                arrive_counter=arrive_counter,
                done_flag=arrive_counter,
            )
        with pytest.raises(
            ValueError, match="done_flag and arrive_counter must not alias"
        ):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                arrive_counter=arrive_counter,
                done_flag=arrive_counter.view(torch.uint32),
            )
        with pytest.raises(ValueError, match="done_flag must not alias pre_out"):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                arrive_counter=arrive_counter,
                done_flag=pre_sig.view(torch.int32).reshape(-1)[:1],
            )
        with pytest.raises(ValueError, match="done_flag must not alias partials"):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                arrive_counter=arrive_counter,
                done_flag=partials.view(torch.int32).reshape(-1)[:1],
            )
        with pytest.raises(ValueError, match="arrive_counter must not alias comb_out"):
            runner_no_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_ref,
                post_ref,
                comb_ref,
                arrive_counter=comb_ref.view(torch.int32).reshape(-1)[:1],
            )
        if tokens > 8:
            with pytest.raises(ValueError, match="requires arrive_counter"):
                runner_flag(
                    residual_out,
                    fn,
                    scale,
                    bias,
                    partials,
                    pre_sig,
                    post_sig,
                    comb_sig,
                    done_flag=done_flag,
                )

    # 50x CUDA-graph replay: (a) single-stream flag transition 0 -> 1 without
    # cross-stream races, and (b) concurrent two-stream release-acquire consumer
    # with in-graph on-device reset of done_flag across alternating live inputs.
    if hidden == 5120 and tokens in (1, 4, 8, 16):
        stream = torch.cuda.Stream(device=device)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            done_flag.zero_()
            pre_sig.zero_()
            post_sig.zero_()
            comb_sig.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            runner_flag(
                residual_out,
                fn,
                scale,
                bias,
                partials,
                pre_sig,
                post_sig,
                comb_sig,
                stream=stream,
                arrive_counter=arrive_counter,
                done_flag=done_flag,
            )
        for _ in range(50):
            with torch.cuda.stream(stream):
                done_flag.zero_()
                graph.replay()
            torch.cuda.synchronize()
            assert int(done_flag.item()) == 1
            assert int(arrive_counter.item()) == 0
        assert torch.equal(pre_sig, pre_sig_eager)
        assert torch.equal(post_sig, post_sig_eager)
        assert torch.equal(comb_sig, comb_sig_eager)
        graph.reset()

        # Concurrent two-stream acquire-copy-reset consumer inside captured graph.
        consumer = _get_done_flag_acquire_consumer(ordinal)
        torch.manual_seed(9900 + hidden + tokens)
        residual_alt = (
            torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
        )
        pre_ref_alt = torch.empty_like(pre_ref)
        post_ref_alt = torch.empty_like(post_ref)
        comb_ref_alt = torch.empty_like(comb_ref)
        done_flag.zero_()
        runner_flag(
            residual_alt,
            fn,
            scale,
            bias,
            partials,
            pre_ref_alt,
            post_ref_alt,
            comb_ref_alt,
            arrive_counter=arrive_counter,
            done_flag=done_flag,
        )
        torch.cuda.synchronize()
        assert int(done_flag.item()) == 1
        assert int(arrive_counter.item()) == 0

        residual_live = residual_out.clone()
        pre_chk = torch.zeros_like(pre_ref)
        post_chk = torch.zeros_like(post_ref)
        comb_chk = torch.zeros_like(comb_ref)
        main_stream = torch.cuda.Stream(device=device)
        aux_stream = torch.cuda.Stream(device=device)
        # Materialize consumer CUDA module sequentially before concurrent spin-wait.
        done_flag.fill_(1)
        torch.cuda.synchronize()
        with torch.cuda.stream(main_stream):
            consumer(
                done_flag,
                pre_sig,
                post_sig,
                comb_sig,
                pre_chk,
                post_chk,
                comb_chk,
                tokens,
                main_stream,
            )
        torch.cuda.synchronize()
        assert int(done_flag.item()) == 0

        conc_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(conc_graph, stream=main_stream):
            aux_stream.wait_stream(main_stream)
            with torch.cuda.stream(aux_stream):
                runner_flag(
                    residual_live,
                    fn,
                    scale,
                    bias,
                    partials,
                    pre_sig,
                    post_sig,
                    comb_sig,
                    stream=aux_stream,
                    arrive_counter=arrive_counter,
                    done_flag=done_flag,
                )
            with torch.cuda.stream(main_stream):
                consumer(
                    done_flag,
                    pre_sig,
                    post_sig,
                    comb_sig,
                    pre_chk,
                    post_chk,
                    comb_chk,
                    tokens,
                    main_stream,
                )
                main_stream.wait_stream(aux_stream)
        torch.cuda.synchronize()

        for step in range(50):
            use_alt = (step & 1) == 1
            src = residual_alt if use_alt else residual_out
            exp_pre = pre_ref_alt if use_alt else pre_sig_eager
            exp_post = post_ref_alt if use_alt else post_sig_eager
            exp_comb = comb_ref_alt if use_alt else comb_sig_eager
            with torch.cuda.stream(main_stream):
                residual_live.copy_(src)
                pre_chk.zero_()
                post_chk.zero_()
                comb_chk.zero_()
                conc_graph.replay()
            torch.cuda.synchronize()
            assert int(done_flag.item()) == 0
            assert int(arrive_counter.item()) == 0
            assert torch.equal(pre_chk, exp_pre)
            assert torch.equal(post_chk, exp_post)
            assert torch.equal(comb_chk, exp_comb)
        conc_graph.reset()


def test_cluster_post_y_norm_pdl_launch_dependents_guard_cpu() -> None:
    """ClusterMhcPostYNorm must never emit griddepcontrol_launch_dependents when use_pdl=False."""
    import ast
    import inspect
    import textwrap
    from types import SimpleNamespace

    from b12x.norm.mhc import _split_lagged as sl

    tree = ast.parse(textwrap.dedent(inspect.getsource(sl.ClusterMhcPostYNorm.kernel)))
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)

    # Locate every `if const_expr(...):` statement enclosing a launch_dependents call.
    guarded_exprs: list[ast.expr] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.If) and any(
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "griddepcontrol_launch_dependents"
            for child in ast.walk(node)
        ):
            # Only collect the innermost `if` whose direct body contains the launch call.
            if any(
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "griddepcontrol_launch_dependents"
                for stmt in node.body
            ):
                assert (
                    isinstance(node.test, ast.Call)
                    and isinstance(node.test.func, ast.Name)
                    and node.test.func.id == "const_expr"
                    and len(node.test.args) == 1
                )
                guarded_exprs.append(node.test.args[0])

    total_launches = sum(
        1
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_launch_dependents"
    )
    assert total_launches == 2
    assert len(guarded_exprs) == 2

    # Evaluate each compiled guard across all (use_pdl, early_pdl, emit_mxfp8_dense) combinations.
    for use_pdl in (False, True):
        for early_pdl in (False, True):
            for emit_mxfp8_dense in (False, True):
                env = {
                    "self": SimpleNamespace(
                        use_pdl=use_pdl,
                        early_pdl=early_pdl,
                        emit_mxfp8_dense=emit_mxfp8_dense,
                    )
                }
                fired = [
                    bool(eval(compile(ast.Expression(expr), "<ast>", "eval"), {}, env))
                    for expr in guarded_exprs
                ]
                if not use_pdl:
                    assert fired == [False, False], (
                        f"use_pdl=False emitted launch_dependents for "
                        f"early_pdl={early_pdl}, emit_mxfp8_dense={emit_mxfp8_dense}"
                    )
                else:
                    assert sum(fired) == 1, (
                        f"use_pdl=True must fire launch_dependents once for "
                        f"early_pdl={early_pdl}, emit_mxfp8_dense={emit_mxfp8_dense}, got {fired}"
                    )

    # Compile spec version must be >= 8 to invalidate pre-fix cached cubins.
    import re

    compile_src = inspect.getsource(sl._compile_cluster_post_y_norm)
    match = re.search(r'"norm\.mhc\.cluster_post_y_norm",\s*(\d+),', compile_src)
    assert match is not None and int(match.group(1)) >= 8


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 2, 3, 5, 130])
def test_cluster_post_y_norm_dense_mxfp8_and_mtail_127_gpu(
    hidden: int, tokens: int
) -> None:
    """Verify ClusterMhcPostYNorm emit_mxfp8_dense=True produces 0-ULP a_values and
    a_scales_mma parity against quantize_mxfp8_rows_cute (including 4-byte-aligned
    scale slices) and overwrites poisoned 0xAA M-tail bytes with UE8M0 127."""
    _sm120_required()
    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    min_amax = 1e-4
    emit_scale_rows = tokens in (3, 130)
    use_4b_offset = tokens == 3

    torch.manual_seed(5100 + hidden + tokens * 13)
    x = (
        torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    residual = (
        torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ).contiguous()
    prev_post = torch.rand(tokens, 4, dtype=torch.float32, device=device).contiguous()
    prev_comb = torch.softmax(
        torch.randn(tokens, 4, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    incoming = torch.softmax(
        torch.randn(tokens, 4, dtype=torch.float32, device=device), dim=-1
    ).contiguous()
    norm_weight = (
        torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    ).contiguous()
    norm_weight[:32] = 0.0

    runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        1e-20,
        torch.bfloat16,
        cluster_size=split_lagged_cluster_size(tokens),
        emit_mxfp8_dense=True,
        min_amax=min_amax,
        emit_scale_rows=emit_scale_rows,
    )
    load_programs(runner)

    m_tiles = (tokens + 127) // 128
    k_tiles = (hidden // 32 + 3) // 4
    mma_bytes = m_tiles * k_tiles * 512

    out = torch.empty_like(residual)
    y = torch.empty_like(x)
    a_values = torch.empty((tokens, hidden), dtype=torch.uint8, device=device)

    def _alloc_scale_buf(nbytes: int, fill: int | None = None) -> torch.Tensor:
        if not use_4b_offset:
            if fill is None:
                return torch.empty((nbytes,), dtype=torch.uint8, device=device)
            return torch.full((nbytes,), fill, dtype=torch.uint8, device=device)
        if fill is None:
            raw = torch.empty((nbytes + 16,), dtype=torch.uint8, device=device)
        else:
            raw = torch.full((nbytes + 16,), fill, dtype=torch.uint8, device=device)
        off = (4 - (int(raw.data_ptr()) % 16)) % 16
        sliced = raw[off : off + nbytes]
        assert int(sliced.data_ptr()) % 16 == 4
        return sliced

    a_scales = (
        _alloc_scale_buf(tokens * (hidden // 32)).view(tokens, hidden // 32)
        if emit_scale_rows
        else None
    )
    a_scales_mma = _alloc_scale_buf(mma_bytes, fill=0xAA)

    runner(
        x,
        residual,
        prev_post,
        prev_comb,
        incoming,
        norm_weight,
        out,
        y,
        a_values=a_values,
        a_scales=a_scales,
        a_scales_mma=a_scales_mma,
    )

    av_ref = torch.empty_like(a_values)
    as_ref = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=device)
    am_ref = torch.full((mma_bytes,), 0xAA, dtype=torch.uint8, device=device)
    quantize_mxfp8_rows_cute(
        y,
        av_ref,
        as_ref,
        am_ref,
        expected_m=tokens,
        min_amax=min_amax,
    )
    torch.cuda.synchronize()

    assert torch.equal(a_values, av_ref)
    assert torch.equal(a_scales_mma, am_ref)
    if emit_scale_rows:
        assert a_scales is not None
        assert torch.equal(a_scales, as_ref)

    am_unswizzled = (
        a_scales_mma.view(m_tiles, k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(m_tiles * 128, k_tiles * 4)
    )
    assert tokens % 128 != 0
    assert bool((am_unswizzled[tokens:] == 127).all().item())
    assert bool((am_unswizzled[:tokens, 0] != 127).all().item())


def test_sinkhorn_4x4_lane0_shared_helper_and_compile_spec_cpu() -> None:
    """Both _SplitFinalize and ReadOnlyFnFusedM18 share _sinkhorn_4x4_lane0 and
    _sinkhorn_4x4_warp_parallel with convergent warp shuffles before lane-0 gating,
    compile-time Sinkhorn selection on _SplitFinalize (defaulting to num_warps >= 16),
    compile-time tokens=None pruning in _finalize_row_warp, and bumped compile specs."""
    import ast
    from pathlib import Path

    from b12x.norm.mhc import _split_lagged as sl

    # Parse source directly from disk so AST and decorator checks remain stable
    # even after CuTe-DSL wraps or mutates @cute.jit/@cute.kernel methods during
    # earlier GPU tests in the same pytest session.
    module_tree = ast.parse(Path(sl.__file__).read_text(encoding="utf-8"))

    def _find_top_fn(name: str) -> ast.FunctionDef:
        matches = [
            node
            for node in module_tree.body
            if isinstance(node, ast.FunctionDef) and node.name == name
        ]
        assert len(matches) == 1
        return matches[0]

    def _find_method(cls_name: str, method_name: str) -> ast.FunctionDef:
        cls_matches = [
            node
            for node in module_tree.body
            if isinstance(node, ast.ClassDef) and node.name == cls_name
        ]
        assert len(cls_matches) == 1
        method_matches = [
            node
            for node in cls_matches[0].body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        ]
        assert len(method_matches) == 1
        return method_matches[0]

    def _called_names(stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for stmt in stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    names.add(ast.unparse(node.func))
        return names

    helper_fn = _find_top_fn("_sinkhorn_4x4_lane0")
    assert any(ast.unparse(dec) == "cute.jit" for dec in helper_fn.decorator_list)
    shuffle_lines: list[int] = []
    lane0_if_lines: list[int] = []
    for node in ast.walk(helper_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "shuffle_sync"
        ):
            shuffle_lines.append(node.lineno)
        if isinstance(node, ast.If) and "lane == Int32(0)" in ast.unparse(node.test):
            lane0_if_lines.append(node.lineno)
    assert len(shuffle_lines) == 16
    assert len(lane0_if_lines) == 1
    assert max(shuffle_lines) < lane0_if_lines[0]

    warp_helper_fn = _find_top_fn("_sinkhorn_4x4_warp_parallel")
    assert any(ast.unparse(dec) == "cute.jit" for dec in warp_helper_fn.decorator_list)

    # _SplitFinalize defaults to lane-0 only when num_warps >= 16 (<= 3 CTAs/SM),
    # keeping num_warps < 16 wide-M kernels (e.g. 48-SM splits=40) warp-parallel
    # unless explicitly overridden for bounded M <= 8.
    fin_188 = sl._SplitFinalize(5120, 1e-20, 1e-6, 20, num_partials=80)
    assert fin_188.num_warps == 16
    assert fin_188.use_lane0_sinkhorn is True
    fin_48 = sl._SplitFinalize(5120, 1e-20, 1e-6, 20, num_partials=40)
    assert fin_48.num_warps == 8
    assert fin_48.use_lane0_sinkhorn is False
    fin_48_m8 = sl._SplitFinalize(
        5120, 1e-20, 1e-6, 20, num_partials=40, use_lane0_sinkhorn=True
    )
    assert fin_48_m8.num_warps == 8
    assert fin_48_m8.use_lane0_sinkhorn is True

    split_finalize_fn = _find_method("_SplitFinalize", "kernel")
    split_lane0_ifs = [
        node
        for node in ast.walk(split_finalize_fn)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "cutlass.const_expr(self.use_lane0_sinkhorn)"
    ]
    assert len(split_lane0_ifs) == 1
    assert "_sinkhorn_4x4_lane0" in _called_names(split_lane0_ifs[0].body)
    assert "_sinkhorn_4x4_warp_parallel" not in _called_names(split_lane0_ifs[0].body)
    assert "_sinkhorn_4x4_warp_parallel" in _called_names(split_lane0_ifs[0].orelse)
    assert "_sinkhorn_4x4_lane0" not in _called_names(split_lane0_ifs[0].orelse)

    expected_forward_args = [
        "row_fin",
        "lane",
        "value",
        "inv",
        "scale",
        "bias",
        "comb",
        "Float32(self.hc_eps)",
        "self.sinkhorn_iters",
    ]
    for method_name, target_helper in (
        ("_sinkhorn_lane0", "_sinkhorn_4x4_lane0"),
        ("_sinkhorn_warp_parallel", "_sinkhorn_4x4_warp_parallel"),
    ):
        wrapper_fn = _find_method("ReadOnlyFnFusedM18", method_name)
        assert any(ast.unparse(dec) == "cute.jit" for dec in wrapper_fn.decorator_list)
        helper_calls = [
            node
            for node in ast.walk(wrapper_fn)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == target_helper
        ]
        assert len(helper_calls) == 1
        assert [ast.unparse(arg) for arg in helper_calls[0].args] == (
            expected_forward_args
        )

    finalize_fn = _find_method("ReadOnlyFnFusedM18", "_finalize_row_warp")
    finalize_args = [arg.arg for arg in finalize_fn.args.args]
    assert "tokens" in finalize_args
    assert "lane0_only" not in finalize_args
    assert len(finalize_fn.args.defaults) == 1
    assert (
        isinstance(finalize_fn.args.defaults[0], ast.Constant)
        and finalize_fn.args.defaults[0].value is None
    )
    constexpr_ifs = [
        node
        for node in ast.walk(finalize_fn)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "const_expr(tokens is None)"
    ]
    assert len(constexpr_ifs) == 1
    const_if = constexpr_ifs[0]
    assert "self._sinkhorn_lane0" in _called_names(const_if.body)
    assert "self._sinkhorn_warp_parallel" not in _called_names(const_if.body)
    assert len(const_if.orelse) == 1 and isinstance(const_if.orelse[0], ast.If)
    runtime_if = const_if.orelse[0]
    assert ast.unparse(runtime_if.test) == "tokens <= Int32(4)"
    assert "self._sinkhorn_lane0" in _called_names(runtime_if.body)
    assert "self._sinkhorn_warp_parallel" in _called_names(runtime_if.orelse)

    compile_fn = _find_top_fn("compile_readonly_fn_sinkhorn")
    split_versions: list[int] = []
    split_key_lens: list[int] = []
    fused_versions: list[int] = []
    for node in ast.walk(compile_fn):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) == "KernelCompileSpec.from_key"
            and len(node.args) >= 3
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, int)
            and isinstance(node.args[2], ast.Tuple)
        ):
            if node.args[0].value == "norm.mhc.split_finalize":
                split_versions.append(node.args[1].value)
                split_key_lens.append(len(node.args[2].elts))
                assert ast.unparse(node.args[2].elts[-1]).endswith(
                    ".use_lane0_sinkhorn"
                )
            elif node.args[0].value == "norm.mhc.readonly_fn_fused_m18":
                fused_versions.append(node.args[1].value)
    assert split_versions == [7, 7]
    assert split_key_lens == [8, 8]
    assert fused_versions == [9]


def _assert_lane0_sinkhorn_parity(
    hidden: int, tokens: int, has_done_flag: bool
) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device="cpu").manual_seed(1337 + hidden + tokens)
    residual_pad8 = (torch.randn((8, 4, hidden), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    residual_out = residual_pad8[:tokens].contiguous()
    fn = (torch.randn((24, 4 * hidden), generator=gen) * 0.02).to(
        device=device, dtype=torch.float32
    )
    scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
    bias = (torch.randn((24,), generator=gen) * 0.1).to(
        device=device, dtype=torch.float32
    )

    ordinal = torch.cuda.current_device()
    runner = compile_readonly_fn_sinkhorn(
        ordinal,
        hidden,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        has_done_flag=has_done_flag,
    )
    load_programs(runner)
    if has_done_flag:
        runner_split = compile_readonly_fn_sinkhorn(
            ordinal,
            hidden,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            has_done_flag=False,
        )
        load_programs(runner_split)
    else:
        runner_split = runner

    partials_8 = torch.empty(
        split_lagged_partials_shape(8, hidden, k_steps=1),
        device=device,
        dtype=torch.float32,
    )
    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden, k_steps=1),
        device=device,
        dtype=torch.float32,
    )
    arrive_counter = torch.zeros((1,), device=device, dtype=torch.int32)
    done_flag = (
        torch.zeros((1,), device=device, dtype=torch.int32) if has_done_flag else None
    )

    # M=8 fused kernel compiled with the matching has_done_flag setting executes the
    # 16-lane warp-parallel Sinkhorn reference using identical CTA count and K-step
    # reduction tree across all SM counts.
    pre_ref8 = torch.empty((8, 4), device=device, dtype=torch.float32)
    post_ref8 = torch.empty((8, 4), device=device, dtype=torch.float32)
    comb_ref8 = torch.empty((8, 4, 4), device=device, dtype=torch.float32)
    if done_flag is not None:
        done_flag.zero_()
    runner(
        residual_pad8,
        fn,
        scale,
        bias,
        partials_8,
        pre_ref8,
        post_ref8,
        comb_ref8,
        arrive_counter=arrive_counter,
        done_flag=done_flag,
    )

    # Target M fused kernel uses lane-0 Sinkhorn for M <= 4 and warp-parallel for M >= 5.
    pre_fused = torch.empty((tokens, 4), device=device, dtype=torch.float32)
    post_fused = torch.empty((tokens, 4), device=device, dtype=torch.float32)
    comb_fused = torch.empty((tokens, 4, 4), device=device, dtype=torch.float32)
    if done_flag is not None:
        done_flag.zero_()
    runner(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_fused,
        post_fused,
        comb_fused,
        arrive_counter=arrive_counter,
        done_flag=done_flag,
    )

    # Two-stage ReadOnlyFnPartialM8 + _SplitFinalize always executes _sinkhorn_4x4_lane0.
    pre_split = torch.empty_like(pre_fused)
    post_split = torch.empty_like(post_fused)
    comb_split = torch.empty_like(comb_fused)
    runner_split(
        residual_out,
        fn,
        scale,
        bias,
        partials,
        pre_split,
        post_split,
        comb_split,
    )
    torch.cuda.synchronize(device)

    assert int(arrive_counter.item()) == 0
    if done_flag is not None:
        assert int(done_flag.item()) == 1
    if tokens >= 2:
        # Identical per-row partial reduction across M=2..8:
        # - M in {2, 3, 4}: 0-ULP lane-0 vs warp-parallel Sinkhorn parity.
        # - M in {5, 6, 7, 8}: 0-ULP warp-parallel row-invariance consistency.
        assert torch.equal(
            pre_fused.view(torch.uint32), pre_ref8[:tokens].view(torch.uint32)
        )
        assert torch.equal(
            post_fused.view(torch.uint32), post_ref8[:tokens].view(torch.uint32)
        )
        assert torch.equal(
            comb_fused.view(torch.uint32), comb_ref8[:tokens].view(torch.uint32)
        )
    else:
        # M == 1 uses 8-warp strided cooperative partial reduction rather than 1-warp 4-way.
        torch.testing.assert_close(pre_fused, pre_ref8[:1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(post_fused, post_ref8[:1], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(comb_fused, comb_ref8[:1], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(pre_split, pre_ref8[:tokens], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(post_split, post_ref8[:tokens], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(comb_split, comb_ref8[:tokens], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("hidden", [4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("has_done_flag", [False, True])
def test_lane0_sinkhorn_0ulp_parity_m1_to_m8(
    hidden: int, tokens: int, has_done_flag: bool
) -> None:
    """Verify lane-0 vs 16-lane warp-parallel Sinkhorn parity across M=1..8.

    - M in {2, 3, 4}: 0-ULP bit-exact (uint32) parity between _sinkhorn_4x4_lane0
      and the M=8 _sinkhorn_warp_parallel reference compiled with identical CTA count.
    - M in {5, 6, 7, 8}: 0-ULP bit-exact row-invariance consistency of _sinkhorn_warp_parallel.
    - M == 1 and two-stage _SplitFinalize: numerical parity (1e-5) against M=8 because
      their pre-Sinkhorn partial reduction trees differ from 1-warp 4-way pipelined reduction.
    """
    _sm120_required()
    _assert_lane0_sinkhorn_parity(hidden, tokens, has_done_flag)


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 6, 7, 8])
def test_lane0_sinkhorn_0ulp_parity_low_sm_done_flag_gpu(tokens: int) -> None:
    """Verify M=1..8 parity with has_done_flag=True under a 48-SM active budget.

    On 48-SM GPUs (such as SM121), concurrent_consumer=True shrinks hidden=5120
    ReadOnlyFnFusedM18 from 40 CTAs to 32 CTAs; clamping active SMs to 48 exercises
    that reduced-CTA grid even on >=128-SM GPUs.
    """
    _sm120_required()
    from b12x._lib.utils.device import limit_active_sm_count

    ordinal = torch.cuda.current_device()
    with limit_active_sm_count(48, device=ordinal):
        active_sms = _split_lagged_mod._available_sm_count(ordinal)
        assert active_sms is not None and active_sms <= 48
        if active_sms == 48:
            assert (
                _split_lagged_mod.readonly_fn_fused_m18_grid_ctas(
                    5120, active_sms, concurrent_consumer=False
                )
                == 40
            )
            assert (
                _split_lagged_mod.readonly_fn_fused_m18_grid_ctas(
                    5120, active_sms, concurrent_consumer=True
                )
                == 32
            )
        _assert_lane0_sinkhorn_parity(5120, tokens, has_done_flag=True)


def test_split_lagged_cluster_size_sm_scaling_and_overrides(monkeypatch) -> None:
    """Verify SM-scaled cluster thresholds, monotonicity, env overrides, and active SM resolution."""
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.norm.mhc import _split_lagged as sl

    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)

    # Explicit SM-count thresholds preserve 188-SM behavior for sm_count >= 188 and
    # scale proportionally to (sm_count - headroom) // cs on smaller GPUs/partitions.
    expected_thresholds = {
        40: (4, 8, 17),
        44: (4, 9, 19),
        48: (5, 10, 21),
        70: (7, 15, 31),
        84: (9, 18, 37),
        128: (14, 28, 56),
        170: (16, 37, 64),
        188: (16, 41, 64),
        256: (16, 41, 64),
    }
    for sm_count, (c8_max, c4_max, c2_max) in expected_thresholds.items():
        assert sl._split_lagged_cluster_thresholds(sm_count) == (
            c8_max,
            c4_max,
            c2_max,
        )
        assert sl.mhc_post_ynorm_cluster4_max_m(sm_count) == c4_max
        assert sl.mhc_post_ynorm_cluster2_max_m(sm_count) == c2_max
        assert sl.split_lagged_cluster_size(c8_max, sm_count=sm_count) == 8
        assert sl.split_lagged_cluster_size(c8_max + 1, sm_count=sm_count) == 4
        assert sl.split_lagged_cluster_size(c4_max, sm_count=sm_count) == 4
        assert sl.split_lagged_cluster_size(c4_max + 1, sm_count=sm_count) == 2
        assert sl.split_lagged_cluster_size(c2_max, sm_count=sm_count) == 2
        assert sl.split_lagged_cluster_size(c2_max + 1, sm_count=sm_count) == 1

    # On 48-SM GB10, M=16 and M=41 avoid multi-wave DSM cluster oversubscription.
    assert sl.split_lagged_cluster_size(16, sm_count=48) == 2
    assert sl.split_lagged_cluster_size(41, sm_count=48) == 1

    # Thresholds are monotonically non-decreasing across all SM counts 1..256, and
    # no multi-CTA cluster launch ever exceeds sm_count CTAs.
    prev = (-1, -1, -1)
    for sm_count in range(1, 257):
        thresholds = sl._split_lagged_cluster_thresholds(sm_count)
        assert thresholds[0] >= prev[0]
        assert thresholds[1] >= prev[1]
        assert thresholds[2] >= prev[2]
        prev = thresholds
        for tokens in (1, 2, 4, 5, 6, 8, 10, 11, 16, 17, 21, 22, 32, 41, 42, 64, 65):
            cs = sl.split_lagged_cluster_size(tokens, sm_count=sm_count)
            if cs > 1:
                assert tokens * cs <= sm_count

    # Invalid sm_count values fail fast.
    for bad in (0, -1, True):
        with pytest.raises(ValueError, match="sm_count"):
            sl.split_lagged_cluster_size(8, sm_count=bad)

    # Explicit environment overrides take precedence even on smaller SM counts.
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", "32")
    assert sl.mhc_post_ynorm_cluster4_max_m(48) == 32
    assert sl.split_lagged_cluster_size(5, sm_count=48) == 8
    assert sl.split_lagged_cluster_size(16, sm_count=48) == 4
    assert sl.split_lagged_cluster_size(32, sm_count=48) == 4
    assert sl.split_lagged_cluster_size(33, sm_count=48) == 1

    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", "0")
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", "40")
    assert sl.mhc_post_ynorm_cluster2_max_m(48) == 40
    assert sl.split_lagged_cluster_size(5, sm_count=48) == 8
    assert sl.split_lagged_cluster_size(6, sm_count=48) == 2
    assert sl.split_lagged_cluster_size(40, sm_count=48) == 2
    assert sl.split_lagged_cluster_size(41, sm_count=48) == 1
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)

    # Deviceless fallback preserves 188-SM defaults while limit_active_sm_count and
    # active CUDA device queries scale automatically without explicit sm_count.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert sl.split_lagged_cluster_size(16) == 8
    assert sl.split_lagged_cluster_size(41) == 4
    assert sl.split_lagged_cluster_size(64) == 2
    assert sl.split_lagged_cluster_size(65) == 1

    with limit_active_sm_count(40):
        assert sl.mhc_post_ynorm_cluster4_max_m() == 8
        assert sl.mhc_post_ynorm_cluster2_max_m() == 17
        assert sl.split_lagged_cluster_size(4) == 8
        assert sl.split_lagged_cluster_size(5) == 4
        assert sl.split_lagged_cluster_size(16) == 2
        assert sl.split_lagged_cluster_size(18) == 1

    # (a) Available-but-uninitialized CUDA must not trigger lazy init / device property queries.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def _forbid_cuda_init(*_args, **_kwargs):
        raise AssertionError("CUDA lazy initialization must not run when uninitialized")

    monkeypatch.setattr(torch.cuda, "current_device", _forbid_cuda_init)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _forbid_cuda_init)
    assert sl._resolve_active_sm_count() is None
    assert sl.split_lagged_cluster_size(16) == 8
    assert sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20).num_ctas == 80

    # (b) Offline compile workers targeting ordinal != 0 resolve that ordinal's SM count.
    import b12x._lib.compiler as _compiler_mod

    monkeypatch.setattr(
        _compiler_mod, "_OFFLINE_COMPILE_DEVICE_ORDINAL", 1, raising=False
    )
    seen_ordinals: list[int] = []

    def _fake_avail_offline(dev, **_kw):
        seen_ordinals.append(dev)
        return 48 if dev == 1 else None

    monkeypatch.setattr(sl, "_available_sm_count", _fake_avail_offline)
    assert sl._resolve_active_sm_count() == 48
    assert seen_ordinals == [1]
    assert sl.split_lagged_cluster_size(16) == 2
    assert sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20).num_ctas == 40
    monkeypatch.setattr(
        _compiler_mod, "_OFFLINE_COMPILE_DEVICE_ORDINAL", None, raising=False
    )

    # (c) Deviceless explicit device=0 respects per-device limit_active_sm_count(40, device=0).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sl, "_available_sm_count", lambda _dev, **_kw: None)
    with limit_active_sm_count(40, device=0):
        assert sl._resolve_active_sm_count(device=0) == 40
        assert sl.split_lagged_cluster_size(16, device=0) == 2
        assert sl.split_lagged_cluster_size(5, device=0) == 4

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(sl, "_available_sm_count", lambda _dev, **_kw: 48)
    assert sl.split_lagged_cluster_size(5) == 8
    assert sl.split_lagged_cluster_size(10) == 4
    assert sl.split_lagged_cluster_size(16) == 2
    assert sl.split_lagged_cluster_size(41) == 1
    assert sl.split_lagged_cluster_size(16, device=0) == 2


def test_readonly_fn_grid_ctas_aligned_and_bounded_across_sm_counts(
    monkeypatch,
) -> None:
    """Verify readonly_fn_wide_grid_ctas and readonly_fn_m8_grid_ctas align at <128 SMs and never exceed partials."""
    from b12x.norm.mhc import _split_lagged as sl

    monkeypatch.delenv("B12X_MHC_RO_M8_K_STEPS", raising=False)

    # 65..127 SM GPUs (e.g. 70-SM RTX 5070 Ti, 84-SM RTX 5080, 110-SM partition)
    # preserve headroom instead of jumping straight to k_tiles // 2.
    assert sl.readonly_fn_wide_grid_ctas(4096, 70) == 64
    assert sl.readonly_fn_wide_grid_ctas(5120, 70) == 64
    assert sl.readonly_fn_wide_grid_ctas(7168, 70) == 64
    assert sl.readonly_fn_wide_grid_ctas(4096, 84) == 64
    assert sl.readonly_fn_wide_grid_ctas(5120, 84) == 80
    assert sl.readonly_fn_wide_grid_ctas(7168, 84) == 80
    assert sl.readonly_fn_wide_grid_ctas(7168, 110) == 104
    assert sl.readonly_fn_wide_grid_ctas(7168, 127) == 112
    assert sl.readonly_fn_wide_grid_ctas(7168, 128) == 112

    # m8 grid CTAs never exceed split_lagged_partials_shape on 65..127 SM GPUs.
    assert sl.readonly_fn_m8_grid_ctas(4096, 84) == 64
    assert sl.readonly_fn_m8_grid_ctas(5120, 110) == 80
    assert sl.readonly_fn_m8_grid_ctas(7168, 110) == 96

    for hidden in (4096, 5120, 7168):
        max_wide_partials = sl.split_lagged_partials_shape(32, hidden)[1]
        max_m8_partials = sl.split_lagged_partials_shape(8, hidden)[1]
        prev_wide = 0
        prev_m8 = 0
        for sm_count in range(1, 257):
            wide_ctas = sl.readonly_fn_wide_grid_ctas(hidden, sm_count)
            m8_ctas = sl.readonly_fn_m8_grid_ctas(hidden, sm_count)
            assert wide_ctas >= prev_wide
            assert m8_ctas >= prev_m8
            assert wide_ctas % 8 == 0
            assert m8_ctas % 8 == 0
            assert wide_ctas <= max_wide_partials
            assert m8_ctas <= max_m8_partials
            if sm_count >= 12:
                assert sm_count - wide_ctas >= 4
            if sm_count >= 16:
                assert sm_count - m8_ctas >= 8
            prev_wide = wide_ctas
            prev_m8 = m8_ctas

        # Explicit k_steps override still bypasses the <128-SM cap.
        assert sl.readonly_fn_wide_grid_ctas(hidden, 70, k_steps=1) == hidden // 32
        assert sl.readonly_fn_m8_grid_ctas(hidden, 70, k_steps=1) == hidden // 32


def test_readonly_fn_fused_m18_active_sm_default_and_dynamic_post_y_norm(
    monkeypatch,
) -> None:
    """Verify ReadOnlyFnFusedM18 uses active SM count and dynamic ClusterMhcPostYNorm adapts without cache churn."""
    from contextlib import nullcontext

    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.norm.mhc import _split_lagged as sl

    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)

    # 1. ReadOnlyFnFusedM18 deviceless fallback preserves 188-SM grid defaults.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    assert sl.ReadOnlyFnFusedM18(4096, 1e-20, 1e-6, 20).num_ctas == 64
    assert sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20).num_ctas == 80
    assert sl.ReadOnlyFnFusedM18(7168, 1e-20, 1e-6, 20).num_ctas == 56

    # Process SM caps (limit_active_sm_count) and concurrent_consumer (has_done_flag)
    # govern default num_ctas without hardcoding 188.
    with limit_active_sm_count(48):
        assert sl.ReadOnlyFnFusedM18(4096, 1e-20, 1e-6, 20).num_ctas == 32
        assert sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20).num_ctas == 40
        assert (
            sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20, has_done_flag=True).num_ctas
            == 32
        )
        assert sl.ReadOnlyFnFusedM18(7168, 1e-20, 1e-6, 20).num_ctas == 32
    with limit_active_sm_count(40):
        assert sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20).num_ctas == 32
        assert (
            sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20, has_done_flag=True).num_ctas
            == 20
        )
        # Explicit num_ctas overrides active SM count.
        assert sl.ReadOnlyFnFusedM18(5120, 1e-20, 1e-6, 20, num_ctas=16).num_ctas == 16

    # Active CUDA device SM count is consulted when num_ctas is omitted.
    active_sms = {"value": 48}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        sl, "_available_sm_count", lambda _dev, **_kw: active_sms["value"]
    )
    for sm_count in (40, 44, 48, 70, 84, 170, 188):
        active_sms["value"] = sm_count
        for has_done_flag in (False, True):
            kernel = sl.ReadOnlyFnFusedM18(
                5120, 1e-20, 1e-6, 20, has_done_flag=has_done_flag
            )
            assert kernel.num_ctas == sl.readonly_fn_fused_m18_grid_ctas(
                5120, sm_count, concurrent_consumer=has_done_flag
            )

    # 2. _cluster_post_y_norm_context_key is SM-count-invariant (cubins for cluster
    #    sizes (8, 4, 2, 1) are already compiled), while the cached runner dynamically
    #    selects the SM-appropriate cluster size at launch without recompiling.
    active_sms["value"] = 188
    k188 = sl._cluster_post_y_norm_context_key(0, 5120, False, 1e-6, torch.bfloat16)
    active_sms["value"] = 48
    k48 = sl._cluster_post_y_norm_context_key(0, 5120, False, 1e-6, torch.bfloat16)
    assert k188 == k48 == (None, None)

    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", "32")
    assert sl._cluster_post_y_norm_context_key(
        0, 5120, False, 1e-6, torch.bfloat16
    ) == (32, None)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)

    compiled_clusters: list[int] = []
    launched_clusters: list[int] = []

    def fake_compile(kernel, *_args, **_kwargs):
        compiled_clusters.append(kernel.cluster_size)
        return ("compiled", kernel.cluster_size)

    def fake_run_compiled(raw, _args):
        launched_clusters.append(raw[1])

    monkeypatch.setattr(sl.torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(sl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(sl, "cuda_stream_from_int_or_current", lambda _s: 0)
    monkeypatch.setattr(sl, "b12x_compile", fake_compile)
    monkeypatch.setattr(sl, "run_compiled", fake_run_compiled)
    sl.compile_cluster_post_y_norm.cache_clear()
    try:
        runner = sl.compile_cluster_post_y_norm(
            0, 5120, False, 1e-6, torch.bfloat16, use_pdl=False, early_pdl=False
        )
        assert compiled_clusters == [8, 4, 2, 1]

        def call_runner(tokens: int) -> None:
            x = torch.zeros((tokens, 5120), dtype=torch.bfloat16)
            res = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
            prev_post = torch.zeros((tokens, 4), dtype=torch.float32)
            prev_comb = torch.zeros((tokens, 16), dtype=torch.float32)
            incoming = torch.zeros((tokens, 4), dtype=torch.float32)
            norm_w = torch.ones((5120,), dtype=torch.bfloat16)
            out = torch.zeros((tokens, 4, 5120), dtype=torch.bfloat16)
            y = torch.zeros((tokens, 5120), dtype=torch.bfloat16)
            runner(x, res, prev_post, prev_comb, incoming, norm_w, out, y)

        active_sms["value"] = 48
        for m in (5, 10, 16, 41):
            call_runner(m)
        active_sms["value"] = 188
        for m in (5, 10, 16, 41):
            call_runner(m)
        assert launched_clusters == [8, 4, 2, 1, 8, 8, 8, 4]
    finally:
        sl.compile_cluster_post_y_norm.cache_clear()


def test_split_lagged_sm_scaled_cluster_and_fused_m18_default_gpu() -> None:
    """Verify SM-scaled ClusterMhcPostYNorm parity + CUDA Graph replay and ReadOnlyFnFusedM18 default-init on GPU."""
    _sm120_required()
    from b12x._lib.compiler import (
        KernelCompileSpec,
        compile as b12x_compile,
        run_compiled,
    )
    from b12x._lib.utils.device import (
        cuda_stream_from_int_or_current,
        current_cuda_stream,
        limit_active_sm_count,
    )
    from b12x._lib.utils.pointers import make_ptr
    from b12x.norm.mhc import _split_lagged as sl
    from cutlass import BFloat16

    device = torch.device("cuda", torch.cuda.current_device())
    ordinal = int(device.index or 0)
    hidden = 5120
    norm_eps = 1e-6

    ref_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        norm_eps,
        torch.bfloat16,
        cluster_size=1,
        emit_mxfp8=True,
    )
    dyn_runner = compile_cluster_post_y_norm(
        ordinal,
        hidden,
        False,
        norm_eps,
        torch.bfloat16,
        cluster_size=None,
        emit_mxfp8=True,
    )
    load_programs(ref_runner)
    load_programs(dyn_runner)

    boundary_tokens = (5, 6, 8, 10, 11, 16, 21, 22, 32, 41, 64)
    for sm_cap in (None, 40):
        with limit_active_sm_count(sm_cap, device=ordinal):
            active_sms = sl._available_sm_count(ordinal)
            assert active_sms is not None and active_sms > 0
            for tokens in boundary_tokens:
                cs = split_lagged_cluster_size(tokens, device=ordinal)
                if cs > 1:
                    assert tokens * cs <= active_sms

                torch.manual_seed(3100 + tokens + (sm_cap or 0))
                x = (
                    torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
                    * 0.5
                )
                res = (
                    torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device)
                    * 0.5
                )
                pp = torch.rand(tokens, 4, dtype=torch.float32, device=device)
                pc = torch.softmax(
                    torch.randn(tokens, 4, 4, dtype=torch.float32, device=device),
                    dim=-1,
                ).reshape(tokens, 16)
                inc = torch.rand(tokens, 4, dtype=torch.float32, device=device)
                nw = (
                    torch.randn(hidden, dtype=torch.bfloat16, device=device) * 0.25
                    + 1.0
                )

                out_ref = torch.full_like(res, float("nan"))
                y_ref = torch.full_like(x, float("nan"))
                av_ref = torch.zeros((tokens, hidden), dtype=torch.uint8, device=device)
                as_ref = torch.zeros(
                    (tokens, hidden // 32), dtype=torch.uint8, device=device
                )
                ref_runner(
                    x,
                    res,
                    pp,
                    pc,
                    inc,
                    nw,
                    out_ref,
                    y_ref,
                    a_values=av_ref,
                    a_scales=as_ref,
                )

                out_dyn = torch.full_like(res, float("nan"))
                y_dyn = torch.full_like(x, float("nan"))
                av_dyn = torch.zeros_like(av_ref)
                as_dyn = torch.zeros_like(as_ref)
                dyn_runner(
                    x,
                    res,
                    pp,
                    pc,
                    inc,
                    nw,
                    out_dyn,
                    y_dyn,
                    a_values=av_dyn,
                    a_scales=as_dyn,
                )
                torch.cuda.synchronize()

                torch.testing.assert_close(out_dyn, out_ref, rtol=0.0, atol=0.0)
                torch.testing.assert_close(y_dyn, y_ref, rtol=1e-2, atol=2e-2)
                assert torch.equal(as_dyn, as_ref)

                # CUDA Graph capture + replay at representative SM-scaled crossover sizes.
                if tokens in (8, 16, 41):
                    out_g = torch.full_like(res, float("nan"))
                    y_g = torch.full_like(x, float("nan"))
                    av_g = torch.zeros_like(av_ref)
                    as_g = torch.zeros_like(as_ref)
                    capture_stream = torch.cuda.Stream(device=device)
                    capture_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(capture_stream):
                        dyn_runner(
                            x,
                            res,
                            pp,
                            pc,
                            inc,
                            nw,
                            out_g,
                            y_g,
                            a_values=av_g,
                            a_scales=as_g,
                        )
                    torch.cuda.current_stream().wait_stream(capture_stream)
                    torch.cuda.synchronize()
                    out_g.fill_(float("nan"))
                    y_g.fill_(float("nan"))
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=capture_stream):
                        dyn_runner(
                            x,
                            res,
                            pp,
                            pc,
                            inc,
                            nw,
                            out_g,
                            y_g,
                            a_values=av_g,
                            a_scales=as_g,
                        )
                    g.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(out_g, out_dyn, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(y_g, y_dyn, rtol=0.0, atol=0.0)
                    assert torch.equal(av_g, av_dyn)
                    assert torch.equal(as_g, as_dyn)

    # Verify ReadOnlyFnFusedM18 default-init uses active SM count and matches reference on GPU.
    active_sms = sl._available_sm_count(ordinal)
    assert active_sms is not None
    for has_done_flag in (False, True):
        kernel = sl.ReadOnlyFnFusedM18(
            hidden, 1e-20, 1e-6, 20, has_done_flag=has_done_flag
        )
        assert kernel.num_ctas == sl.readonly_fn_fused_m18_grid_ctas(
            hidden, active_sms, concurrent_consumer=has_done_flag
        )
    default_kernel = sl.ReadOnlyFnFusedM18(hidden, 1e-20, 1e-6, 20)
    fake_fused = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    raw = b12x_compile(
        default_kernel,
        *fake_fused,
        Int32(1),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "norm.mhc.readonly_fn_fused_m18",
            9,
            (hidden, default_kernel.num_ctas, 1e-20, 1e-6, 20, True, True, False),
        ),
    )
    tokens = 8
    torch.manual_seed(3200)
    res_out = torch.randn(tokens, 4, hidden, dtype=torch.bfloat16, device=device) * 0.5
    fn = torch.randn(24, 4 * hidden, dtype=torch.float32, device=device) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    bias = torch.randn(24, dtype=torch.float32, device=device) * 0.1
    partials = torch.empty(
        split_lagged_partials_shape(tokens, hidden), dtype=torch.float32, device=device
    )
    counter = torch.zeros((1,), dtype=torch.int32, device=device)
    done_dummy = torch.zeros((1,), dtype=torch.uint32, device=device)
    pre_f = torch.full((tokens, 4), float("nan"), dtype=torch.float32, device=device)
    post_f = torch.full((tokens, 4), float("nan"), dtype=torch.float32, device=device)
    comb_f = torch.full((tokens, 16), float("nan"), dtype=torch.float32, device=device)
    run_compiled(
        raw,
        (
            make_ptr(
                BFloat16, res_out.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(Float32, fn.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                Float32, partials.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Int32, counter.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32, scale.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(Float32, bias.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(
                Float32, pre_f.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32, post_f.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Float32, comb_f.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint32, done_dummy.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            ),
            Int32(tokens),
            cuda_stream_from_int_or_current(None),
        ),
    )

    ref_fn = compile_readonly_fn_sinkhorn(
        ordinal, hidden, 1e-20, 1e-6, 20, max_tokens=8
    )
    load_programs(ref_fn)
    pre_r = torch.full_like(pre_f, float("nan"))
    post_r = torch.full_like(post_f, float("nan"))
    comb_r = torch.full_like(comb_f, float("nan"))
    ref_fn(res_out, fn, scale, bias, partials, pre_r, post_r, comb_r)
    torch.cuda.synchronize()
    torch.testing.assert_close(pre_f, pre_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(post_f, post_r, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(comb_f, comb_r, rtol=1e-5, atol=1e-5)
