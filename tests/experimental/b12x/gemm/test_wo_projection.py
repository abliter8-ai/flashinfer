"""Prepared WO projection numerical behavior."""

from __future__ import annotations

from contextlib import ExitStack
from itertools import permutations

import pytest
import torch

from b12x.gemm import wo_projection as wo
from b12x.gemm._shared.wo_mxfp8 import (
    dequantize_mxfp8_rows_torch,
    quantize_wo_projection_weights_mxfp8_torch,
)
from b12x.preparation import PreparedCall, PreparationSession
from ..conftest import require_b12x


@pytest.mark.parametrize("tokens", [1, 6, 8, 129])
def test_caller_scratch_views_do_not_initialize_scale_padding(tokens):
    from b12x.gemm._shared.wo_mxfp8 import _materialize_wo_projection_scratch

    caps = wo.Caps(
        device="cpu", max_tokens=129, groups=4, group_width=512, rank=128, hidden=256
    )
    state = _materialize_wo_projection_scratch(caps, config=wo.WoProjectionConfig())
    scratch = tuple(
        torch.full(spec.shape, 255, dtype=spec.dtype, device=spec.device)
        for spec in state.scratch_specs()
    )
    before = tuple(tensor.clone() for tensor in scratch)
    views = state._views_from_scratch(scratch=scratch, tokens=tokens)
    assert views.x_q.values.shape[0] == tokens
    assert views.output.shape == (tokens, 256, 1)
    for actual, expected in zip(scratch, before, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [1, 6, 8])
def test_decode_lowering_retains_declared_packed_weight_contract(rows):
    from types import SimpleNamespace
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ),
    )
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=rows,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=4096,
    )
    plan = wo.plan(
        caps,
        invocation={"sfb_k_replicated": True, "wo_a_tiled": True, "wo_b_tiled": True},
    )
    config = plan.contract.default_config(plan.query, device.identity)
    plan.contract.validate_query(plan.query, device.identity)
    jobs = plan._compile_jobs(config, device)
    ordinary_a = jobs[0].args[0]
    assert ordinary_a["b_tile_major"] and ordinary_a["sfb_k_reuse"]
    assert tuple(ordinary_a["mma_tiler_mn"]) == (16, 64)
    (fused,) = (
        job.args[0]
        for job in jobs
        if job.factory.endswith(":_compile_dense_fused_quant_lowering")
    )
    assert fused["b_tile_major"] and fused["sfb_k_replicated"]
    assert tuple(fused["mma_tiler_mn"]) in ((16, 64), (16, 128))
    assert fused["m"] == rows and fused["source_shape"] == (rows, 1024, 4)


@pytest.mark.parametrize(
    "rows,width,expected",
    [
        (1, 4096, (16, 64)),
        (6, 4096, (16, 64)),
        (8, 4096, (16, 64)),
        (9, 4096, (64, 64)),
        (15, 4096, (64, 64)),
        (16, 4096, (32, 64)),
        (9, 512, (32, 64)),
        (15, 512, (32, 64)),
        (17, 512, (64, 64)),
    ],
)
def test_first_projection_preserves_declared_row_tile(rows, width, expected):
    from types import SimpleNamespace
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ),
    )
    caps = wo.Caps(
        device="cuda:0",
        max_tokens=rows,
        groups=4,
        group_width=width,
        rank=1024,
        hidden=4096,
    )
    plan = wo.plan(caps)
    config = plan.contract.default_config(plan.query, device.identity)
    a = plan._compile_jobs(config, device)[0].args[0]
    assert tuple(a["mma_tiler_mn"]) == expected
    assert not a["b_tile_major"]


def test_declared_weight_contract_rejects_incompatible_binding():
    from types import SimpleNamespace
    from b12x.gemm.wo_projection._preparation import _PreparedWO

    caps = wo.Caps(
        device="cpu", max_tokens=6, groups=4, group_width=512, rank=1024, hidden=4096
    )
    query = wo.plan(
        caps, invocation={"sfb_k_replicated": True, "wo_b_tiled": True}
    ).query
    state = _PreparedWO(None, query, None, None, None, None)
    with pytest.raises(ValueError, match="replicated block scales"):
        state._check_weights(SimpleNamespace(sfb_k_replicated=False))
    with pytest.raises(ValueError, match="tiled WO-B"):
        state._check_weights(
            SimpleNamespace(
                sfb_k_replicated=True, wo_b=SimpleNamespace(values_tiled=None)
            )
        )
    caps = wo.Caps(
        device="cpu", max_tokens=6, groups=4, group_width=4096, rank=1024, hidden=4096
    )
    state = _PreparedWO(
        None,
        wo.plan(caps, invocation={"wo_a_tiled": True}).query,
        None,
        None,
        None,
        None,
    )
    with pytest.raises(ValueError, match="tiled WO-A"):
        state._check_weights(SimpleNamespace(wo_a=SimpleNamespace(values_tiled=None)))


def _prepared(caps, source, weights, *, invocation=None, override=None):
    resources = ExitStack()
    specs = ()
    declaration = wo.plan(caps, invocation=invocation or {}, override=override)

    def prepare(state):
        nonlocal specs
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=caps.device)
            for spec in specs
        )
        binding = state.bind(scratch=scratch, source_tgd=source, weights=weights)
        return PreparedCall(run=lambda: state.run(binding))

    session = resources.enter_context(
        PreparationSession(device=caps.device, autotune=False, compile_workers=2)
    )
    resources.enter_context(
        session.prepare(
            (
                declaration.request(
                    name="wo",
                    prepare_call=prepare,
                ),
            )
        )
    )
    plan = declaration
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=caps.device) for spec in specs
    )
    return (
        resources,
        plan,
        wo.bind(plan, scratch=scratch, source_tgd=source, weights=weights),
    )


def test_plan_bind_run_singleton_group_matches_quantized_reference() -> None:
    require_b12x()
    torch.manual_seed(31005)
    tokens, groups, group_width, rank, hidden = 3, 1, 512, 128, 128
    source = (
        torch.randn((tokens, groups, group_width), device="cuda", dtype=torch.bfloat16)
        / 4
    )
    wo_a = (
        torch.randn((groups, rank, group_width), device="cuda", dtype=torch.bfloat16)
        / group_width**0.5
    )
    wo_b = (
        torch.randn((hidden, groups * rank), device="cuda", dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)
    caps = wo.Caps(
        device=source.device,
        max_tokens=tokens,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    resources, plan, binding = _prepared(caps, source, weights)
    with resources:
        actual = wo.run(binding=binding, plan=plan)
        x = wo.quantize_input(source, plan=plan)
        tmp = (
            (
                dequantize_mxfp8_rows_torch(x.values, x.scale_rows)
                @ dequantize_mxfp8_rows_torch(
                    weights.wo_a.values, weights.wo_a.scale_rows
                ).T
            )
            .to(torch.bfloat16)
            .unsqueeze(-1)
        )
        tmp_q = wo.quantize_input_b(tmp, plan=plan)
        expected = (
            dequantize_mxfp8_rows_torch(tmp_q.values, tmp_q.scale_rows)
            @ dequantize_mxfp8_rows_torch(
                weights.wo_b.values, weights.wo_b.scale_rows
            ).T
        )
        torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)


def test_inverse_rope_prepared_execution_rejects_mismatched_runtime_pointer_dtype() -> (
    None
):
    require_b12x()
    tokens, groups, heads_per_group, nope_dim, rope_dim, rank, hidden = (
        1,
        1,
        1,
        96,
        32,
        128,
        128,
    )
    o = torch.randn(
        (tokens, groups * heads_per_group, nope_dim + rope_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    positions = torch.zeros((tokens,), device="cuda", dtype=torch.int64)
    cos_sin_cache = torch.randn((4, rope_dim), device="cuda", dtype=torch.bfloat16)
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(
            (groups, rank, heads_per_group * (nope_dim + rope_dim)),
            device="cuda",
            dtype=torch.bfloat16,
        ),
        torch.randn((hidden, groups * rank), device="cuda", dtype=torch.bfloat16),
    )
    caps = wo.Caps(
        device=o.device,
        max_tokens=tokens,
        groups=groups,
        group_width=heads_per_group * (nope_dim + rope_dim),
        rank=rank,
        hidden=hidden,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": nope_dim,
            "rope_dim": rope_dim,
        },
    )
    resources = ExitStack()
    specs = ()

    def prepare(state):
        nonlocal specs
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=o.device) for spec in specs
        )
        binding = state.bind_inv_rope(
            scratch=scratch,
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    session = resources.enter_context(
        PreparationSession(device=o.device, autotune=False, compile_workers=2)
    )
    resources.enter_context(
        session.prepare(
            (
                declaration.request(
                    name="wo-inv",
                    prepare_call=prepare,
                ),
            )
        )
    )
    scratch = tuple(
        torch.empty(spec.shape, dtype=spec.dtype, device=o.device) for spec in specs
    )
    with resources:
        plan = declaration
        with pytest.raises(ValueError, match="dtypes differ"):
            wo.bind_inv_rope(
                plan,
                scratch=scratch,
                o=o,
                positions=positions.to(torch.int32),
                cos_sin_cache=cos_sin_cache,
                weights=weights,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )


@torch.no_grad()
def test_prefill_chunk_remainders_reuse_launchers_and_replay():
    require_b12x()
    from dataclasses import replace
    from b12x.preparation._measurement import no_compilation

    device = torch.device("cuda", torch.cuda.current_device())
    capacity, groups, width, rank, hidden = 4096, 2, 4096, 1024, 5120
    counts = (1, 129, 3575, 3582, capacity)
    source = torch.randn(capacity, 16, 512, dtype=torch.bfloat16, device=device) / 8
    positions = torch.arange(capacity, device=device).remainder_(64)
    angles = torch.randn(64, 32, device=device)
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(groups, rank, width, device=device, dtype=torch.bfloat16)
        / width**0.5,
        torch.randn(hidden, groups * rank, device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5,
    )
    caps = wo.Caps(
        device=device,
        max_tokens=capacity,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    invocation = dict(
        operation="inv_rope", heads_per_group=8, nope_dim=448, rope_dim=64
    )
    prefill = wo.plan(caps, invocation={**invocation, "dynamic_tokens": True})
    exact = {
        rows: wo.plan(replace(caps, max_tokens=rows), invocation=invocation)
        for rows in counts
    }

    def bind(state, scratch, rows):
        return state.bind_inv_rope(
            scratch=scratch,
            o=source[:rows],
            positions=positions[:rows],
            cos_sin_cache=table,
            weights=weights,
            heads_per_group=8,
            nope_dim=448,
            rope_dim=64,
        )

    def prepare(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state._scratch_state.scratch_specs()
        )
        binding = bind(state, scratch, state.query.max_tokens)
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            tuple(
                plan.request(name=f"wo.{index}", prepare_call=prepare)
                for index, plan in enumerate((prefill, *exact.values()))
            )
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in prefill.scratch_specs()
        )
        reference_scratch = tuple(torch.empty_like(tensor) for tensor in scratch)
        state = prefill.prepared.state
        launchers = (
            state.ordinary_a.gemm,
            state.ordinary_b.gemm,
            state.quantizers.inv_rope,
            state.quantizers.group_major,
        )
        session.freeze()
        for rows in counts:
            reference_state = exact[rows].prepared.state
            reference = bind(reference_state, reference_scratch, rows)
            binding = bind(state, scratch, rows)
            for tensor in scratch:
                tensor.fill_(255)
            with no_compilation():
                expected = reference_state.run_inv_rope(reference).clone()
                actual = state.run_inv_rope(binding)
            torch.cuda.synchronize(device)
            assert actual.shape == (rows, hidden)
            assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
            from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows

            torch.testing.assert_close(
                binding.x_q.values.view(torch.uint8),
                reference.x_q.values.view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                materialize_mxfp8_scale_rows(binding.x_q).view(torch.uint8),
                materialize_mxfp8_scale_rows(reference.x_q).view(torch.uint8),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
            assert (
                torch.nn.functional.cosine_similarity(
                    actual.float().flatten(), expected.float().flatten(), dim=0
                )
                > 0.99999
            )
            assert launchers == (
                state.ordinary_a.gemm,
                state.ordinary_b.gemm,
                state.quantizers.inv_rope,
                state.quantizers.group_major,
            )
            if rows != 3575:
                continue
            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    replayed = state.run_inv_rope(binding)
                source[:rows].neg_()
                positions[:rows].add_(1).remainder_(table.shape[0])
                for tensor in scratch:
                    tensor.fill_(255)
                replayed.fill_(float("nan"))
                pointers = tuple(tensor.data_ptr() for tensor in (*scratch, replayed))
                allocated = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert (
                    tuple(tensor.data_ptr() for tensor in (*scratch, replayed))
                    == pointers
                )
                with no_compilation():
                    expected = reference_state.run_inv_rope(reference)
                torch.testing.assert_close(replayed, expected, rtol=0.01, atol=0.002)
                assert (
                    torch.isfinite(replayed).all() and torch.count_nonzero(replayed) > 0
                )
            finally:
                graph.reset()
        with pytest.raises(ValueError, match="exact prepared token count"):
            bind(exact[capacity].prepared.state, reference_scratch, 3575)
        with pytest.raises(ValueError, match="planned token capacity"):
            state._check_tokens(capacity + 1)


@pytest.mark.parametrize(
    "groups,width,rank,hidden", [(4, 4096, 1024, 4096), (2, 4096, 1024, 5120)]
)
@torch.no_grad()
def test_decode_projection_replays_with_poisoned_caller_scratch(
    groups, width, rank, hidden
):
    """Prepared decode must not depend on padding from an earlier invocation."""
    require_b12x()
    from b12x.preparation._measurement import no_compilation

    device = torch.device("cuda", torch.cuda.current_device())
    counts = (1, 6, 8)
    source = torch.randn(8, groups, width, dtype=torch.bfloat16, device=device) / 8
    weights = quantize_wo_projection_weights_mxfp8_torch(
        torch.randn(groups, rank, width, device=device, dtype=torch.bfloat16)
        / width**0.5,
        torch.randn(hidden, groups * rank, device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5,
    )
    for rows in counts:
        caps = wo.Caps(
            device=device,
            max_tokens=rows,
            groups=groups,
            group_width=width,
            rank=rank,
            hidden=hidden,
        )
        resources, plan, binding = _prepared(caps, source[:rows], weights)
        with resources:
            expected = wo.run(binding=binding, plan=plan).clone()
            graph = torch.cuda.CUDAGraph()
            try:
                with no_compilation(), torch.cuda.graph(graph):
                    replayed = wo.run(binding=binding, plan=plan)
                for operand in (binding.x_q, binding.tmp_q):
                    if operand is not None and hasattr(operand, "scale_mma"):
                        operand.scale_mma.view(torch.uint8).fill_(255)
                        operand.values.view(torch.uint8).fill_(255)
                binding.tmp.fill_(float("nan"))
                replayed.fill_(float("nan"))
                tracked = tuple(
                    tensor
                    for tensor in (
                        replayed,
                        binding.tmp,
                        None if binding.x_q is None else binding.x_q.values,
                    )
                    if tensor is not None
                )
                pointers = tuple(tensor.data_ptr() for tensor in tracked)
                allocated = torch.cuda.memory_allocated(device)
                with no_compilation():
                    graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == allocated
                assert pointers == tuple(tensor.data_ptr() for tensor in tracked)
                assert (
                    torch.isfinite(replayed).all() and torch.count_nonzero(replayed) > 0
                )
                torch.testing.assert_close(replayed, expected, rtol=0.01, atol=0.002)
            finally:
                graph.reset()


def _assert_wo_b_quantized_reduction(actual, binding, state):
    """Accept only the declared split-K arithmetic, including BF16 atomics.

    Four atomic partials can arrive in any order. Comparing two native runs
    as if they promised a fixed order rejects valid results near cancellation.
    Enumerate all orders of the independently calculated quantized partials
    and retain the same pointwise tolerance for the nearest valid result.
    """
    from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows

    state.quantizers.quantize_b(
        binding.tmp,
        binding.tmp_q,
        write_scale_rows=binding.tmp_q.scale_rows is not None,
    )
    left = dequantize_mxfp8_rows_torch(
        binding.tmp_q.values, materialize_mxfp8_scale_rows(binding.tmp_q)
    )
    right = dequantize_mxfp8_rows_torch(
        binding.weights.wo_b.values, binding.weights.wo_b.scale_rows
    )
    policy = (state.fused_b or state.ordinary_b).lowering.policy
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if policy.split_k_slices == 1 or not policy.split_k_atomic_bf16:
            reference = (left @ right.T).to(actual.dtype)
        else:
            slices = policy.split_k_slices
            assert slices in (2, 4) and left.shape[1] % slices == 0
            width = left.shape[1] // slices
            partials = [
                (
                    left[:, index * width : (index + 1) * width]
                    @ right[:, index * width : (index + 1) * width].T
                ).bfloat16()
                for index in range(slices)
            ]
            reference = torch.zeros_like(actual)
            distance = torch.full_like(actual.float(), float("inf"))
            for order in permutations(range(slices)):
                candidate = torch.zeros_like(actual)
                for index in order:
                    candidate = (candidate.float() + partials[index].float()).bfloat16()
                error = (actual.float() - candidate.float()).abs()
                reference = torch.where(error < distance, candidate, reference)
                distance = torch.minimum(distance, error)
        torch.testing.assert_close(actual, reference, rtol=0.01, atol=0.002)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


@pytest.mark.parametrize("seed", [20260919, 31005, 0])
@pytest.mark.parametrize("rows", [1, 6, 8])
@torch.no_grad()
def test_packed_decode_layout_matches_generic_projection(rows, seed):
    """Packed checkpoint metadata must change storage access, not quantization."""
    require_b12x()
    from b12x.preparation._measurement import no_compilation

    torch.manual_seed(seed)
    device = torch.device("cuda", torch.cuda.current_device())
    groups, width, rank, hidden = 4, 4096, 1024, 4096
    source = torch.randn(rows, groups, width, device=device, dtype=torch.bfloat16) / 8
    # Block scales vary across N and K; uniform scales would hide a bad index.
    scales_a = torch.exp2(
        torch.randint(
            -2, 3, (groups * rank // 128, width // 128), device=device
        ).float()
    )
    scales_b = torch.exp2(
        torch.randint(
            -2, 3, (hidden // 128, groups * rank // 128), device=device
        ).float()
    )
    weights = wo.pack_weights(
        (torch.randn(groups * rank, width, device=device) / width**0.5).to(
            torch.float8_e4m3fn
        ),
        scales_a,
        (torch.randn(hidden, groups * rank, device=device) / (groups * rank) ** 0.5).to(
            torch.float8_e4m3fn
        ),
        scales_b,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    assert (
        weights.wo_a.values_tiled is not None and weights.wo_b.values_tiled is not None
    )
    assert weights.sfb_k_replicated
    caps = wo.Caps(
        device=device,
        max_tokens=rows,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
    )
    with ExitStack() as resources:
        plans, bindings = {}, {}
        for arm, invocation, override in (
            ("generic", {}, wo.WoProjectionConfig(backend="mxfp8")),
            (
                "packed",
                {"sfb_k_replicated": True, "wo_a_tiled": True, "wo_b_tiled": True},
                None,
            ),
        ):
            owned, plans[arm], bindings[arm] = _prepared(
                caps, source, weights, invocation=invocation, override=override
            )
            resources.enter_context(owned)
        generic = plans["generic"].prepared.state.fused_b.lowering
        packed = plans["packed"].prepared.state.fused_b.lowering
        assert packed.b_tile_major and packed.sfb_k_replicated
        first = plans["packed"].prepared.state.ordinary_a.lowering
        assert (
            first.mma_tiler_mn == (16, 64) and first.b_tile_major and first.sfb_k_reuse
        )
        graph = torch.cuda.CUDAGraph()
        try:
            with no_compilation(), torch.cuda.graph(graph):
                actual = wo.run(binding=bindings["packed"], plan=plans["packed"])
            for sign in (1, -1):
                source.mul_(sign)
                actual.fill_(float("nan"))
                bindings["packed"].x_q.scale_mma.view(torch.uint8).fill_(255)
                pointer, allocated = (
                    actual.data_ptr(),
                    torch.cuda.memory_allocated(device),
                )
                with no_compilation():
                    graph.replay()
                    expected = wo.run(
                        binding=bindings["generic"], plan=plans["generic"]
                    )
                torch.cuda.synchronize(device)
                assert (
                    torch.cuda.memory_allocated(device) == allocated
                    and actual.data_ptr() == pointer
                )
                assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
                from b12x.gemm._shared.wo_mxfp8 import materialize_mxfp8_scale_rows

                # Layout/provenance flags must preserve input quantization and
                # WO-A exactly, independently of WO-B atomic arrival order.
                torch.testing.assert_close(
                    bindings["packed"].x_q.values.view(torch.uint8),
                    bindings["generic"].x_q.values.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                packed_scale_rows = materialize_mxfp8_scale_rows(bindings["packed"].x_q)
                generic_scale_rows = materialize_mxfp8_scale_rows(
                    bindings["generic"].x_q
                )
                torch.testing.assert_close(
                    packed_scale_rows.view(torch.uint8),
                    generic_scale_rows.view(torch.uint8),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    bindings["packed"].tmp, bindings["generic"].tmp, rtol=0, atol=0
                )
                left = dequantize_mxfp8_rows_torch(
                    bindings["packed"].x_q.values,
                    packed_scale_rows,
                )
                right = dequantize_mxfp8_rows_torch(
                    weights.wo_a.values, weights.wo_a.scale_rows
                )
                previous_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    first_reference = torch.einsum(
                        "mkg,nkg->mng", left, right
                    ).bfloat16()
                    torch.testing.assert_close(
                        bindings["packed"].tmp, first_reference, rtol=0.01, atol=0.002
                    )
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
                if (
                    max(packed.policy.split_k_slices, generic.policy.split_k_slices)
                    <= 2
                ):
                    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
                for name, output in (("packed", actual), ("generic", expected)):
                    _assert_wo_b_quantized_reduction(
                        output, bindings[name], plans[name].prepared.state
                    )
                assert (
                    torch.nn.functional.cosine_similarity(
                        actual.float().flatten(), expected.float().flatten(), dim=0
                    )
                    > 0.99999
                )
        finally:
            graph.reset()


@torch.no_grad()
def test_pack_weights_include_tiled_false_skips_vram_and_matches_default():
    """include_tiled=False omits 16 MiB values_tiled duplicates while matching execution."""
    require_b12x()
    import gc

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261216)

    # 1. DeepSeek-V4.1 TP=2 geometry: (4, 1024, 4096) WO-A + (1, 5120, 4096) WO-B.
    groups, width, rank, hidden = 4, 4096, 1024, 5120
    wo_a_w = (torch.randn(groups * rank, width, device=device) / width**0.5).to(
        torch.float8_e4m3fn
    )
    wo_b_w = (
        torch.randn(hidden, groups * rank, device=device) / (groups * rank) ** 0.5
    ).to(torch.float8_e4m3fn)
    wo_a_s = torch.randint(
        125, 130, (groups * (rank // 32), width // 32), dtype=torch.uint8, device=device
    ).view(torch.float8_e8m0fnu)
    wo_b_s = torch.randint(
        125,
        130,
        (hidden // 32, (groups * rank) // 32),
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e8m0fnu)

    gc.collect()
    torch.cuda.synchronize(device)
    base_mem = torch.cuda.memory_allocated(device)
    weights_default = wo.pack_weights(
        wo_a_w,
        wo_a_s,
        wo_b_w,
        wo_b_s,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
        block_size=(32, 32),
    )
    torch.cuda.synchronize(device)
    default_delta = torch.cuda.memory_allocated(device) - base_mem

    assert weights_default.wo_a.values_tiled is not None
    assert tuple(weights_default.wo_a.values_tiled.shape) == (4, 16, 32, 64, 128)
    assert weights_default.wo_a.values_tiled.nbytes == 16 * 1024 * 1024
    assert weights_default.wo_b.values_tiled is None

    gc.collect()
    torch.cuda.synchronize(device)
    base_mem_no_tiled = torch.cuda.memory_allocated(device)
    weights_no_tiled = wo.pack_weights(
        wo_a_w,
        wo_a_s,
        wo_b_w,
        wo_b_s,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden,
        block_size=(32, 32),
        include_tiled=False,
    )
    torch.cuda.synchronize(device)
    no_tiled_delta = torch.cuda.memory_allocated(device) - base_mem_no_tiled

    assert weights_no_tiled.wo_a.values_tiled is None
    assert weights_no_tiled.wo_b.values_tiled is None
    assert default_delta - no_tiled_delta == 16 * 1024 * 1024
    assert torch.equal(
        weights_default.wo_a.values.view(torch.uint8),
        weights_no_tiled.wo_a.values.view(torch.uint8),
    )
    assert torch.equal(
        weights_default.wo_a.scale_mma.view(torch.uint8),
        weights_no_tiled.wo_a.scale_mma.view(torch.uint8),
    )

    for rows in (1, 8, 64):
        source = (
            torch.randn(rows, groups, width, device=device, dtype=torch.bfloat16) / 8
        )
        caps = wo.Caps(
            device=device,
            max_tokens=rows,
            groups=groups,
            group_width=width,
            rank=rank,
            hidden=hidden,
        )
        with ExitStack() as resources:
            owned_d, plan_d, bind_d = _prepared(caps, source, weights_default)
            resources.enter_context(owned_d)
            owned_n, plan_n, bind_n = _prepared(caps, source, weights_no_tiled)
            resources.enter_context(owned_n)
            out_d = wo.run(binding=bind_d, plan=plan_d).clone()
            out_n = wo.run(binding=bind_n, plan=plan_n).clone()
            torch.cuda.synchronize(device)
            assert torch.isfinite(out_n).all() and torch.count_nonzero(out_n) > 0
            b_state = plan_n.prepared.state.fused_b or plan_n.prepared.state.ordinary_b
            if b_state is None or b_state.lowering.policy.split_k_slices == 1:
                assert torch.equal(out_n, out_d)
            else:
                assert torch.equal(bind_n.tmp, bind_d.tmp)
                _assert_wo_b_quantized_reduction(out_n, bind_n, plan_n.prepared.state)
                assert (
                    torch.nn.functional.cosine_similarity(
                        out_n.float().flatten(), out_d.float().flatten(), dim=0
                    )
                    > 0.99999
                )

    # 2. Both WO-A (4, 1024, 4096) and WO-B (1, 4096, 4096) tiled shapes: 32 MiB saved,
    #    and explicit wo_a_tiled / wo_b_tiled plans still fail closed on values_tiled=None.
    del weights_default, weights_no_tiled, wo_b_w, wo_b_s
    hidden_4k = 4096
    wo_b_4k = (
        torch.randn(hidden_4k, groups * rank, device=device) / (groups * rank) ** 0.5
    ).to(torch.float8_e4m3fn)
    wo_a_s128 = torch.exp2(
        torch.randint(
            -2, 3, (groups * rank // 128, width // 128), device=device
        ).float()
    )
    wo_b_s128 = torch.exp2(
        torch.randint(
            -2, 3, (hidden_4k // 128, groups * rank // 128), device=device
        ).float()
    )
    gc.collect()
    torch.cuda.synchronize(device)
    m0 = torch.cuda.memory_allocated(device)
    w4k_default = wo.pack_weights(
        wo_a_w,
        wo_a_s128,
        wo_b_4k,
        wo_b_s128,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden_4k,
    )
    torch.cuda.synchronize(device)
    d_default = torch.cuda.memory_allocated(device) - m0
    assert w4k_default.wo_a.values_tiled is not None
    assert w4k_default.wo_b.values_tiled is not None

    gc.collect()
    torch.cuda.synchronize(device)
    m1 = torch.cuda.memory_allocated(device)
    w4k_no_tiled = wo.pack_weights(
        wo_a_w,
        wo_a_s128,
        wo_b_4k,
        wo_b_s128,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden_4k,
        include_tiled=False,
    )
    torch.cuda.synchronize(device)
    d_no_tiled = torch.cuda.memory_allocated(device) - m1
    assert w4k_no_tiled.wo_a.values_tiled is None
    assert w4k_no_tiled.wo_b.values_tiled is None
    assert d_default - d_no_tiled == 32 * 1024 * 1024

    source = torch.randn(4, groups, width, device=device, dtype=torch.bfloat16) / 8
    caps = wo.Caps(
        device=device,
        max_tokens=4,
        groups=groups,
        group_width=width,
        rank=rank,
        hidden=hidden_4k,
    )
    with ExitStack() as resources:
        owned_d, plan_d, bind_d = _prepared(caps, source, w4k_default)
        resources.enter_context(owned_d)
        owned_n, plan_n, bind_n = _prepared(caps, source, w4k_no_tiled)
        resources.enter_context(owned_n)
        out_d = wo.run(binding=bind_d, plan=plan_d).clone()
        out_n = wo.run(binding=bind_n, plan=plan_n).clone()
        torch.cuda.synchronize(device)
        b_state = plan_n.prepared.state.fused_b or plan_n.prepared.state.ordinary_b
        if b_state is None or b_state.lowering.policy.split_k_slices == 1:
            assert torch.equal(out_n, out_d)
        else:
            assert torch.equal(bind_n.tmp, bind_d.tmp)
            _assert_wo_b_quantized_reduction(out_n, bind_n, plan_n.prepared.state)
            assert (
                torch.nn.functional.cosine_similarity(
                    out_n.float().flatten(), out_d.float().flatten(), dim=0
                )
                > 0.99999
            )

        # Fail-closed: plan declaring wo_a_tiled / wo_b_tiled rejects values_tiled=None.
        owned_t, plan_t, _ = _prepared(
            caps,
            source,
            w4k_default,
            invocation={
                "sfb_k_replicated": True,
                "wo_a_tiled": True,
                "wo_b_tiled": True,
            },
        )
        resources.enter_context(owned_t)
        specs = plan_t.prepared.state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        with pytest.raises(ValueError, match="tiled WO-A"):
            wo.bind(plan_t, scratch=scratch, source_tgd=source, weights=w4k_no_tiled)


def test_wo_projection_run_prequantized_matches_inv_rope_and_cuda_graph() -> None:
    """Fused MLA -> MXFP8 -> wo.run_prequantized matches unfused inv-RoPE bit-for-bit."""
    require_b12x()
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = torch.device("cuda")
    m_rows = 128
    groups = 8
    heads_per_group = 8
    heads = groups * heads_per_group
    group_width = heads_per_group * 512
    rank = 128
    hidden = 512
    page_size = 64

    gen = torch.Generator(device=device).manual_seed(2026)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_kv = (torch.randn((128, 512), device=device, generator=gen) * 0.25).bfloat16()
    idx_kv = (torch.randn((128, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    idx_cache = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=page_size, cache_kind="indexed"
    )
    swa_indices = (
        torch.arange(64, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(m_rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(128, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(m_rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((m_rows,), 64, device=device, dtype=torch.int32)
    idx_lengths = torch.full((m_rows,), 128, device=device, dtype=torch.int32)
    q = (
        torch.randn((m_rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    sink = torch.zeros((heads,), device=device, dtype=torch.float32)
    positions = torch.arange(m_rows, device=device, dtype=torch.int64)
    cos_sin = torch.randn(
        (m_rows, 64), device=device, dtype=torch.float32, generator=gen
    )

    wo_a = (
        torch.randn((groups, rank, group_width), device=device, dtype=torch.bfloat16)
        / group_width**0.5
    )
    wo_b = (
        torch.randn((hidden, groups * rank), device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)
    mla_bf16 = torch.empty((m_rows, heads, 512), dtype=torch.bfloat16, device=device)
    lse_buf = torch.empty((m_rows, heads), dtype=torch.float32, device=device)
    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    declaration = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
    )
    resources = ExitStack()
    specs = ()

    def prepare(state):
        nonlocal specs
        specs = state._scratch_state.scratch_specs()
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        binding = state.bind_inv_rope(
            scratch=scratch,
            o=mla_bf16,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    session = resources.enter_context(
        PreparationSession(device=device, autotune=False, compile_workers=2)
    )
    resources.enter_context(
        session.prepare((declaration.request(name="wo", prepare_call=prepare),))
    )

    with resources:
        plan = declaration
        scratch_ref = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        scratch_preq = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device) for spec in specs
        )
        binding_ref = wo.bind_inv_rope(
            plan,
            o=mla_bf16,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
            scratch=scratch_ref,
        )
        binding_skip = wo.bind_inv_rope(
            plan,
            o=mla_bf16,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
            scratch=scratch_preq,
        )
        from b12x.gemm._shared.wo_mxfp8 import (
            MXFP8Rows,
            materialize_mxfp8_scale_rows,
        )

        out_preq = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        fused_scale_rows = torch.empty(
            (groups, m_rows, group_width // 32),
            dtype=torch.float8_e8m0fnu,
            device=device,
        )
        x_q_fused = MXFP8Rows(
            values=binding_skip.x_q.values,
            scale_rows=(
                binding_skip.x_q.scale_rows
                if binding_skip.x_q.scale_rows is not None
                else fused_scale_rows
            ),
            scale_mma=binding_skip.x_q.scale_mma,
        )

        def _run_unfused() -> torch.Tensor:
            run_unified_prefill(
                q=q,
                kv_cache=swa_cache,
                topk_indices=swa_indices,
                sm_scale=512**-0.5,
                page_block_size=page_size,
                topk_length=swa_lengths,
                attn_sink=sink,
                output=mla_bf16,
                lse_out=lse_buf,
                extra_kv_cache=idx_cache,
                extra_indices=idx_indices,
                extra_topk_length=idx_lengths,
                extra_page_block_size=page_size,
                traits_override=traits,
                mg_enabled=True,
            )
            return wo.run_inv_rope(binding=binding_ref, plan=plan)

        def _run_fused_prequantized() -> torch.Tensor:
            run_unified_prefill(
                q=q,
                kv_cache=swa_cache,
                topk_indices=swa_indices,
                sm_scale=512**-0.5,
                page_block_size=page_size,
                topk_length=swa_lengths,
                attn_sink=sink,
                lse_out=lse_buf,
                extra_kv_cache=idx_cache,
                extra_indices=idx_indices,
                extra_topk_length=idx_lengths,
                extra_page_block_size=page_size,
                traits_override=traits,
                mg_enabled=True,
                mxfp8_wo_out=x_q_fused,
                positions=positions,
                cos_sin_cache=cos_sin,
                mxfp8_heads_per_group=heads_per_group,
            )
            return wo.run_prequantized(
                x_q=binding_skip.x_q,
                weights=weights,
                scratch=scratch_preq,
                plan=plan,
                out=out_preq,
            )

        expected = _run_unfused().clone()
        actual_preq = _run_fused_prequantized().clone()
        actual_skip = wo.run_inv_rope(
            binding=binding_skip, plan=plan, skip_quantize_a=True
        ).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(actual_preq).all()
        assert torch.equal(
            binding_skip.x_q.values.view(torch.uint8),
            binding_ref.x_q.values.view(torch.uint8),
        )
        assert torch.equal(
            x_q_fused.scale_rows.view(torch.uint8),
            materialize_mxfp8_scale_rows(binding_ref.x_q).view(torch.uint8),
        )
        assert torch.equal(actual_preq, expected)
        assert torch.equal(actual_skip, expected)

        # Verify CUDA graph capture + replay with zero extra allocations.
        graph = torch.cuda.CUDAGraph()
        try:
            out_preq.zero_()
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.graph(graph):
                graphed_out = _run_fused_prequantized()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(graphed_out, expected)
        finally:
            graph.reset()

        # Verify upfront shape and weight-geometry validation on run_prequantized.
        from types import SimpleNamespace

        wrong_factor_xq = SimpleNamespace(
            values=binding_skip.x_q.values.reshape(
                m_rows, group_width // 2, groups * 2
            ),
            scale_rows=binding_skip.x_q.scale_rows,
            scale_mma=binding_skip.x_q.scale_mma,
        )
        with pytest.raises(ValueError, match="x_q.values shape"):
            wo.run_prequantized(
                x_q=wrong_factor_xq,
                weights=weights,
                scratch=scratch_preq,
                plan=plan,
                out=out_preq,
            )
        wrong_weights = quantize_wo_projection_weights_mxfp8_torch(
            wo_a[:, : rank // 2, :].contiguous(),
            wo_b[:, : groups * (rank // 2)].contiguous(),
        )
        with pytest.raises(ValueError, match="scratch caps"):
            wo.run_prequantized(
                x_q=binding_skip.x_q,
                weights=wrong_weights,
                scratch=scratch_preq,
                plan=plan,
                out=out_preq,
            )


def test_wo_projection_prequantized_operation_omits_x_q_and_skips_a16() -> None:
    """operation='prequantized' omits x_q scratch and stays on backend='mxfp8' even for M<=32."""
    from types import SimpleNamespace
    from b12x.preparation import DeviceIdentity

    device = SimpleNamespace(
        ordinal=0,
        identity=DeviceIdentity(
            "nvidia",
            (12, 0),
            188,
            "Synthetic SM120",
        ),
    )
    for tokens in (1, 16, 128, 4096):
        caps = wo.Caps(
            device="cuda:0",
            max_tokens=tokens,
            groups=8,
            group_width=4096,
            rank=1024,
            hidden=5120,
        )
        inv_rope_plan = wo.plan(
            caps,
            invocation={
                "operation": "inv_rope",
                "heads_per_group": 8,
                "nope_dim": 448,
                "rope_dim": 64,
                "positions_dtype": "int64",
                "cos_sin_dtype": "float32",
            },
        )
        preq_plan = wo.plan(caps, invocation={"operation": "prequantized"})
        config = preq_plan.contract.default_config(preq_plan.query, device.identity)
        assert config.backend == "mxfp8"
        preq_plan.contract.validate_query(preq_plan.query, device.identity)
        preq_plan.contract.validate_config(preq_plan.query, config, device.identity)
        space = preq_plan.contract.parameter_space(preq_plan.query, device.identity)
        assert all(choice["backend"] == "mxfp8" for choice in space.configurations())

        mxfp8_cfg = wo.WoProjectionConfig(backend="mxfp8")
        inv_bytes = inv_rope_plan._memory_requirements(mxfp8_cfg, device).scratch_nbytes
        preq_bytes = preq_plan._memory_requirements(mxfp8_cfg, device).scratch_nbytes
        assert inv_bytes - preq_bytes >= tokens * 8 * 4096
        if tokens == 1:
            factories = {
                job.factory for job in preq_plan._compile_jobs(mxfp8_cfg, device)
            }
            assert "b12x.gemm._shared.wo_mxfp8:compile_wo_quantizers" not in factories


@pytest.mark.parametrize("use_bases", [False, True])
@pytest.mark.parametrize("m_rows", [64, 128])
def test_wo_projection_run_prequantized_out_compiled_and_cuda_graph(
    m_rows: int, use_bases: bool
) -> None:
    """wo.run_prequantized_out traces through torch.compile and matches inv_rope bit-for-bit."""
    require_b12x()
    device = torch.device("cuda")
    groups, heads_per_group, rank, hidden = 2, 8, 128, 256
    heads = groups * heads_per_group
    group_width = heads_per_group * 512

    gen = torch.Generator(device=device).manual_seed(2027 + m_rows)
    o = (
        torch.randn((m_rows, heads, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    positions = torch.arange(m_rows, device=device, dtype=torch.int64)
    angles = torch.randn((m_rows, 32), device=device, generator=gen)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).float().contiguous()
    wo_a = (
        torch.randn((groups, rank, group_width), device=device, dtype=torch.bfloat16)
        / group_width**0.5
    )
    wo_b = (
        torch.randn((hidden, groups * rank), device=device, dtype=torch.bfloat16)
        / (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wo_a, wo_b)

    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    inv_plan = wo.plan(
        caps,
        invocation={
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": 448,
            "rope_dim": 64,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        },
    )
    preq_plan = wo.plan(caps, invocation={"operation": "prequantized"})

    val_shape, sr_shape, sm_shape = wo.input_storage_shapes(m_rows, groups, group_width)
    x_bases = (
        torch.empty(val_shape, dtype=torch.float8_e4m3fn, device=device),
        torch.empty(sr_shape, dtype=torch.uint8, device=device),
        torch.empty(sm_shape, dtype=torch.uint8, device=device),
    )
    x_rows = wo.input_rows_from_bases(*x_bases, groups=groups)

    def prepare_inv(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch_specs()
        )
        binding = state.bind_inv_rope(
            scratch=scratch,
            o=o,
            positions=positions,
            cos_sin_cache=cos_sin,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
        )
        return PreparedCall(run=lambda: state.run_inv_rope(binding))

    def prepare_preq(state):
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=device)
            for spec in state.scratch_specs()
        )
        out_buf = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        return PreparedCall(
            run=lambda: state.run_prequantized(
                x_q=x_rows, weights=weights, scratch=scratch, out=out_buf
            )
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        session.prepare(
            (
                inv_plan.request(name="wo_inv", prepare_call=prepare_inv),
                preq_plan.request(name="wo_preq", prepare_call=prepare_preq),
            )
        )
        (inv_spec,) = inv_plan.scratch_specs()
        (preq_spec,) = preq_plan.scratch_specs()
        assert preq_spec.nbytes < inv_spec.nbytes
        inv_scratch = torch.empty(inv_spec.shape, dtype=inv_spec.dtype, device=device)
        preq_scratch = torch.empty(
            preq_spec.shape, dtype=preq_spec.dtype, device=device
        )
        out_ref = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)
        out_actual = torch.empty((m_rows, hidden), dtype=torch.bfloat16, device=device)

        # Quantize reference into x_rows (populating x_bases) and run inv_rope_out.
        wo.quantize_input_inv_rope(
            o,
            positions,
            cos_sin,
            groups=groups,
            heads_per_group=heads_per_group,
            nope_dim=448,
            rope_dim=64,
            plan=inv_plan,
            out=x_rows,
        )
        wo.run_inv_rope_out(
            o,
            positions,
            cos_sin,
            weights,
            out=out_ref,
            scratch=inv_scratch,
            plan=inv_plan,
        )

        # Poison preq_scratch and verify compiled custom op + CUDA graph replay.
        preq_scratch.fill_(255)

        def forward(v, sr, sm):
            operand = (
                (v, sr, sm)
                if use_bases
                else wo.input_rows_from_bases(v, sr, sm, groups=groups)
            )
            return wo.run_prequantized_out(
                operand, weights, out=out_actual, scratch=preq_scratch, plan=preq_plan
            )

        compiled = torch.compile(forward, fullgraph=True, dynamic=use_bases)
        out_actual.fill_(float("nan"))
        compiled(*x_bases)
        torch.cuda.synchronize(device)
        assert torch.equal(out_actual, out_ref)

        graph = torch.cuda.CUDAGraph()
        try:
            out_actual.fill_(float("nan"))
            preq_scratch.fill_(255)
            allocated = torch.cuda.memory_allocated(device)
            with torch.cuda.graph(graph):
                compiled(*x_bases)
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == allocated
            assert torch.equal(out_actual, out_ref)
        finally:
            graph.reset()

        # Verify prequantized plan rejects raw bind / quantize_input.
        with pytest.raises(ValueError, match="run_prequantized"):
            wo.bind(
                preq_plan,
                scratch=preq_scratch,
                source_tgd=o.view(m_rows, groups, group_width),
                weights=weights,
            )
        with pytest.raises(ValueError, match="quantize_a"):
            wo.quantize_input(o.view(m_rows, groups, group_width), plan=preq_plan)


@pytest.mark.parametrize(
    "operation,m_rows",
    [
        ("prequantized", 64),
        ("prequantized", 1024),
        ("inv_rope", 128),
        ("plain", 64),
    ],
)
def test_default_dense_prefill_parity_and_cuda_graph(
    operation: str, m_rows: int
) -> None:
    """Unmocked dense prefill default_config matches baseline and replays in CUDAGraph."""
    device = require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261212 + m_rows)
    groups, group_width, rank, hidden = 2, 4096, 1024, 5120
    heads_per_group, nope_dim, rope_dim = 8, 448, 64

    wa = (
        torch.randn((groups, rank, group_width), dtype=torch.bfloat16, device=device)
        * 0.05
    )
    wb = (
        torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=device) * 0.05
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wa, wb)

    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    if operation == "prequantized":
        inv = {"operation": "prequantized"}
        val_shape, sr_shape, sm_shape = wo.input_storage_shapes(
            m_rows, groups, group_width
        )
        vals = (torch.randn(val_shape, device=device) * 4).to(torch.float8_e4m3fn)
        sr = torch.full(sr_shape, 127, dtype=torch.uint8, device=device)
        sm = torch.full(sm_shape, 127, dtype=torch.uint8, device=device)
        x_q = wo.input_rows_from_bases(vals, sr, sm, groups=groups)
    elif operation == "inv_rope":
        inv = {
            "operation": "inv_rope",
            "heads_per_group": heads_per_group,
            "nope_dim": nope_dim,
            "rope_dim": rope_dim,
            "positions_dtype": "int64",
            "cos_sin_dtype": "float32",
        }
        o_buf = (
            torch.randn(
                (m_rows, groups * heads_per_group, nope_dim + rope_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            * 0.25
        )
        pos = torch.arange(m_rows, dtype=torch.int64, device=device)
        cs = torch.randn((m_rows, rope_dim), dtype=torch.float32, device=device)
    else:
        inv = {}
        x_buf = (
            torch.randn(
                (m_rows, groups, group_width), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )

    plan_default = wo.plan(caps, invocation=inv)
    plan_ref = wo.plan(caps, invocation=inv)

    from b12x.preparation import detect_device, require_prepared

    dev_id = detect_device(device).identity
    default_cfg = plan_default.contract.default_config(plan_default.query, dev_id)
    if dev_id.compute_capability == (12, 1):
        if m_rows < 1024:
            assert default_cfg.wo_a_evict_first is True
            assert default_cfg.wo_b_evict_first is True
            assert default_cfg.programmatic_serialization is True
        else:
            assert default_cfg.wo_a_mma_tiler_mn == (128, 128)
            assert default_cfg.wo_b_mma_tiler_mn == (128, 128)
            assert default_cfg.wo_a_tile_k == 64
            assert default_cfg.wo_b_tile_k == 64

    ref_cfg = wo.WoProjectionConfig(
        wo_a_mma_tiler_mn=(64, 128),
        wo_b_mma_tiler_mn=(64, 128),
        wo_a_tile_k=128,
        wo_b_tile_k=128,
        wo_a_evict_first=False,
        wo_b_evict_first=False,
        wo_a_large_m_unroll=False,
        wo_b_large_m_unroll=False,
        wo_a_preserve_raster=False if m_rows >= 512 else None,
        wo_b_preserve_raster=False if m_rows >= 512 else None,
        programmatic_serialization=False,
    )

    out_def = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_ref = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

    def make_req(decl, out_t):
        def prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in state.scratch_specs()
            )
            if operation == "prequantized":
                return PreparedCall(
                    run=lambda: state.run_prequantized(
                        x_q=x_q, weights=weights, scratch=sc, out=out_t
                    ),
                    owners=sc,
                )
            if operation == "inv_rope":
                b = state.bind_inv_rope(
                    scratch=sc,
                    o=o_buf,
                    positions=pos,
                    cos_sin_cache=cs,
                    weights=weights,
                    heads_per_group=heads_per_group,
                    nope_dim=nope_dim,
                    rope_dim=rope_dim,
                )
                return PreparedCall(run=lambda: state.run_inv_rope(b), owners=sc)
            b = state.bind(scratch=sc, source_tgd=x_buf, weights=weights)
            return PreparedCall(run=lambda: state.run(b), owners=sc)

        return decl.request(name=f"wo-{operation}-{m_rows}", prepare_call=prep)

    with ExitStack() as stack:
        s_def = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=2)
        )
        stack.enter_context(s_def.prepare((make_req(plan_default, out_def),)))
        st_def = require_prepared(plan_default, "gemm.wo_projection", device)

        s_ref = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=2)
        )
        stack.enter_context(
            s_ref.prepare(
                (make_req(plan_ref, out_ref),), selected_configs={plan_ref: ref_cfg}
            )
        )
        st_ref = require_prepared(plan_ref, "gemm.wo_projection", device)

        sc_def = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_def.scratch_specs()
        )
        sc_ref = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_ref.scratch_specs()
        )

        if operation == "inv_rope":
            b_def = st_def.bind_inv_rope(
                scratch=sc_def,
                o=o_buf,
                positions=pos,
                cos_sin_cache=cs,
                weights=weights,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )
            b_ref = st_ref.bind_inv_rope(
                scratch=sc_ref,
                o=o_buf,
                positions=pos,
                cos_sin_cache=cs,
                weights=weights,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )
        elif operation == "plain":
            b_def = st_def.bind(scratch=sc_def, source_tgd=x_buf, weights=weights)
            b_ref = st_ref.bind(scratch=sc_ref, source_tgd=x_buf, weights=weights)

        def run_def() -> None:
            if operation == "prequantized":
                st_def.run_prequantized(
                    x_q=x_q, weights=weights, scratch=sc_def, out=out_def
                )
            elif operation == "inv_rope":
                out_def.copy_(st_def.run_inv_rope(b_def))
            else:
                out_def.copy_(st_def.run(b_def))

        def run_ref() -> None:
            if operation == "prequantized":
                st_ref.run_prequantized(
                    x_q=x_q, weights=weights, scratch=sc_ref, out=out_ref
                )
            elif operation == "inv_rope":
                out_ref.copy_(st_ref.run_inv_rope(b_ref))
            else:
                out_ref.copy_(st_ref.run(b_ref))

        run_def()
        run_ref()
        torch.cuda.synchronize(device)
        assert not torch.isnan(out_def).any()
        torch.testing.assert_close(out_def, out_ref, rtol=1e-2, atol=2e-2)

        graph = torch.cuda.CUDAGraph()
        try:
            out_def.fill_(float("nan"))
            with torch.cuda.graph(graph):
                run_def()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            torch.testing.assert_close(out_def, out_ref, rtol=1e-2, atol=2e-2)

            if operation == "prequantized":
                vals.copy_(
                    (torch.randn(val_shape, device=device) * 4).to(torch.float8_e4m3fn)
                )
            elif operation == "inv_rope":
                o_buf.mul_(-0.75)
            else:
                x_buf.mul_(-0.75)
            out_def.fill_(float("nan"))
            run_ref()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            torch.testing.assert_close(out_def, out_ref, rtol=1e-2, atol=2e-2)
        finally:
            graph.reset()


@pytest.mark.parametrize(
    ("groups", "group_width", "rank", "hidden", "m_rows"),
    [
        (4, 4096, 1024, 4096, 1),
        (2, 4096, 1024, 5120, 16),
        (1, 4096, 1024, 4096, 32),
    ],
)
def test_sm121_plain_decode_a16_default_parity_and_cuda_graph(
    groups: int,
    group_width: int,
    rank: int,
    hidden: int,
    m_rows: int,
) -> None:
    """Unmocked plain decode default_config matches FP32 dequantized reference and replays in CUDAGraph."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261213 + groups * 100 + m_rows)

    wa = torch.randn(
        (groups, rank, group_width), dtype=torch.bfloat16, device=device
    ) / (group_width**0.5)
    wb = torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=device) / (
        (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wa, wb)
    x_buf = (
        torch.randn((m_rows, groups, group_width), dtype=torch.bfloat16, device=device)
        * 0.5
    )

    wa_dq = dequantize_mxfp8_rows_torch(
        weights.wo_a.values, weights.wo_a.scale_rows
    ).float()
    if wa_dq.ndim == 2:
        wa_dq = wa_dq.unsqueeze(0)
    elif wa_dq.shape == (rank, group_width, groups):
        wa_dq = wa_dq.permute(2, 0, 1).contiguous()
    wb_dq = dequantize_mxfp8_rows_torch(
        weights.wo_b.values, weights.wo_b.scale_rows
    ).float()
    if wb_dq.ndim == 3:
        wb_dq = wb_dq[0] if wb_dq.shape[0] == 1 else wb_dq[:, :, 0]

    def fp32_ref(src: torch.Tensor) -> torch.Tensor:
        mid = torch.einsum("mgd,grd->mgr", src.float(), wa_dq).reshape(
            m_rows, groups * rank
        )
        return (mid @ wb_dq.T).to(torch.bfloat16)

    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    plan_default = wo.plan(caps)

    from b12x.preparation import detect_device, require_prepared

    dev_id = detect_device(device).identity
    default_cfg = plan_default.contract.default_config(plan_default.query, dev_id)
    if dev_id.compute_capability == (12, 1):
        assert default_cfg.backend == "a16_tc_gemv"
        assert default_cfg.decode_tile_n == 16
        assert default_cfg.wo_a_split_k == 1

    out_def = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

    def make_prep(state):
        sc = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in state.scratch_specs()
        )
        for buf in sc:
            buf.view(torch.uint8).fill_(0x5A)
        binding = state.bind(scratch=sc, source_tgd=x_buf, weights=weights)
        return PreparedCall(run=lambda: state.run(binding), owners=sc)

    with PreparationSession(device=device, autotune=False, compile_workers=4) as sess:
        sess.prepare(
            (
                plan_default.request(
                    name=f"wo-plain-dec-{groups}-{m_rows}", prepare_call=make_prep
                ),
            )
        )
        st_def = require_prepared(plan_default, "gemm.wo_projection", device)
        sc_def = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_def.scratch_specs()
        )
        for buf in sc_def:
            buf.view(torch.uint8).fill_(0x5A)
        b_def = st_def.bind(scratch=sc_def, source_tgd=x_buf, weights=weights)

        def run_def() -> None:
            out_def.copy_(st_def.run(b_def))

        expected = fp32_ref(x_buf)
        tol_atol = 2e-2 if dev_id.compute_capability == (12, 1) else 1.5e-1
        tol_rtol = 1e-2 if dev_id.compute_capability == (12, 1) else 1e-1

        run_def()
        torch.cuda.synchronize(device)
        assert not torch.isnan(out_def).any()
        torch.testing.assert_close(out_def, expected, rtol=tol_rtol, atol=tol_atol)

        graph = torch.cuda.CUDAGraph()
        try:
            out_def.fill_(float("nan"))
            with torch.cuda.graph(graph):
                run_def()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            torch.testing.assert_close(out_def, expected, rtol=tol_rtol, atol=tol_atol)

            x_buf.mul_(-0.75)
            expected_mut = fp32_ref(x_buf)
            out_def.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            torch.testing.assert_close(
                out_def, expected_mut, rtol=tol_rtol, atol=tol_atol
            )
        finally:
            graph.reset()


@pytest.mark.parametrize(
    ("operation", "groups", "hidden", "m_rows"),
    [
        ("prequantized", 4, 5120, 3072),
        ("plain", 4, 3712, 4096),
        ("plain", 4, 4096, 6016),
    ],
)
def test_sm121_prefill_128x256_default_parity_and_cuda_graph(
    operation: str,
    groups: int,
    hidden: int,
    m_rows: int,
) -> None:
    """Unmocked SM120/SM121 Prefill128x256 default_config matches (128, 128) baseline and replays in CUDAGraph."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(20261214 + m_rows + hidden)
    group_width, rank = 4096, 1024

    wa = (
        torch.randn((groups, rank, group_width), dtype=torch.bfloat16, device=device)
        * 0.05
    )
    wb = (
        torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=device) * 0.05
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wa, wb)

    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    if operation == "prequantized":
        inv = {"operation": "prequantized"}
        val_shape, sr_shape, sm_shape = wo.input_storage_shapes(
            m_rows, groups, group_width
        )
        vals = (torch.randn(val_shape, device=device) * 4).to(torch.float8_e4m3fn)
        sr = torch.full(sr_shape, 127, dtype=torch.uint8, device=device)
        sm = torch.full(sm_shape, 127, dtype=torch.uint8, device=device)
        x_q = wo.input_rows_from_bases(vals, sr, sm, groups=groups)
        x_buf = None
    else:
        inv = {}
        x_q = None
        x_buf = (
            torch.randn(
                (m_rows, groups, group_width), dtype=torch.bfloat16, device=device
            )
            * 0.25
        )

    plan_default = wo.plan(caps, invocation=inv)
    plan_ref = wo.plan(caps, invocation=inv)

    from b12x._lib.dense_gemm.config import _is_high_sm_sm120_device
    from b12x.preparation import detect_device, require_prepared

    dev_id = detect_device(device).identity
    default_cfg = plan_default.contract.default_config(plan_default.query, dev_id)
    if dev_id.compute_capability == (12, 1):
        assert default_cfg.wo_a_mma_tiler_mn == (128, 256)
        assert default_cfg.wo_b_mma_tiler_mn == (128, 256)
        assert default_cfg.wo_a_tile_k == 64
        assert default_cfg.wo_b_tile_k == 64
        if dev_id.sm_count == 48:
            assert default_cfg.wo_a_prefill_variant == "v15_241_dp"
            assert default_cfg.wo_b_prefill_variant == "v15_241_dp"
        else:
            assert default_cfg.wo_a_prefill_variant in ("v15_241_sk", "v15_241_dp")
            assert default_cfg.wo_b_prefill_variant in ("v15_241_sk", "v15_241_dp")
    elif _is_high_sm_sm120_device(dev_id) and hidden >= 4096:
        assert default_cfg.wo_a_mma_tiler_mn == (128, 256)
        assert default_cfg.wo_b_mma_tiler_mn == (128, 256)
        assert default_cfg.wo_a_tile_k == 64
        assert default_cfg.wo_b_tile_k == 64
        if m_rows == 6016 and dev_id.sm_count == 188:
            assert default_cfg.wo_a_prefill_variant == "v15_241_dp"
            assert default_cfg.wo_b_prefill_variant == "v15_241_dp"
        else:
            assert default_cfg.wo_a_prefill_variant in ("v15_241_sk", "v15_241_dp")
            assert default_cfg.wo_b_prefill_variant in ("v15_241_sk", "v15_241_dp")

    ref_cfg = wo.WoProjectionConfig(
        wo_a_mma_tiler_mn=(128, 128),
        wo_b_mma_tiler_mn=(128, 128),
        wo_a_tile_k=64,
        wo_b_tile_k=64,
        wo_a_large_m_unroll=True,
        wo_b_large_m_unroll=True,
        wo_a_preserve_raster=True,
        wo_b_preserve_raster=True,
    )

    out_def = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_ref = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

    def make_req(decl, out_buf):
        def prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in state.scratch_specs()
            )
            for buf in sc:
                buf.view(torch.uint8).fill_(0x5A)
            if operation == "prequantized":
                return PreparedCall(
                    run=lambda: state.run_prequantized(
                        x_q=x_q, weights=weights, scratch=sc, out=out_buf
                    ),
                    owners=sc,
                )
            b = state.bind(scratch=sc, source_tgd=x_buf, weights=weights)
            return PreparedCall(run=lambda: state.run(b), owners=sc)

        return decl.request(name=f"wo-256-{operation}-{m_rows}", prepare_call=prep)

    with ExitStack() as stack:
        s_def = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=4)
        )
        stack.enter_context(s_def.prepare((make_req(plan_default, out_def),)))
        st_def = require_prepared(plan_default, "gemm.wo_projection", device)

        s_ref = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=4)
        )
        stack.enter_context(
            s_ref.prepare(
                (make_req(plan_ref, out_ref),), selected_configs={plan_ref: ref_cfg}
            )
        )
        st_ref = require_prepared(plan_ref, "gemm.wo_projection", device)

        sc_def = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_def.scratch_specs()
        )
        sc_ref = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_ref.scratch_specs()
        )
        for buf in (*sc_def, *sc_ref):
            buf.view(torch.uint8).fill_(0x5A)

        b_def = (
            None
            if operation == "prequantized"
            else st_def.bind(scratch=sc_def, source_tgd=x_buf, weights=weights)
        )
        b_ref = (
            None
            if operation == "prequantized"
            else st_ref.bind(scratch=sc_ref, source_tgd=x_buf, weights=weights)
        )

        def run_def() -> None:
            if operation == "prequantized":
                st_def.run_prequantized(
                    x_q=x_q, weights=weights, scratch=sc_def, out=out_def
                )
            else:
                out_def.copy_(st_def.run(b_def))

        def run_ref() -> None:
            if operation == "prequantized":
                st_ref.run_prequantized(
                    x_q=x_q, weights=weights, scratch=sc_ref, out=out_ref
                )
            else:
                out_ref.copy_(st_ref.run(b_ref))

        uses_streamk = "v15_241_sk" in (
            default_cfg.wo_a_prefill_variant,
            default_cfg.wo_b_prefill_variant,
        )

        def check_parity(actual: torch.Tensor, expected: torch.Tensor) -> None:
            if not uses_streamk:
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=2e-2)
                return
            # Stream-K splits K across CTAs, shifting intermediate FP8 E4M3 tie-breaks
            # by 1 ULP on <0.1% of elements; verify tight global L2/cosine agreement.
            a_f = actual.float()
            e_f = expected.float()
            diff = (a_f - e_f).abs()
            rel_l2 = (diff.norm() / e_f.norm().clamp_min(1e-6)).item()
            cos = torch.nn.functional.cosine_similarity(
                a_f.flatten().unsqueeze(0), e_f.flatten().unsqueeze(0)
            ).item()
            assert cos > 0.99999, f"Stream-K cosine {cos} <= 0.99999"
            assert rel_l2 < 1e-3, f"Stream-K rel_l2 {rel_l2} >= 1e-3"
            tail_frac = (diff > 2e-2 + 1e-2 * e_f.abs()).float().mean().item()
            assert tail_frac <= 1e-3, f"Stream-K tail_frac {tail_frac} > 1e-3"
            assert float(diff.max().item()) <= max(
                0.1, 0.05 * float(e_f.abs().max().item())
            )

        run_def()
        run_ref()
        torch.cuda.synchronize(device)
        assert not torch.isnan(out_def).any()
        check_parity(out_def, out_ref)
        eager_first = out_def.clone()

        graph = torch.cuda.CUDAGraph()
        try:
            out_def.fill_(float("nan"))
            with torch.cuda.graph(graph):
                run_def()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            if uses_streamk:
                assert torch.equal(out_def, eager_first)
            check_parity(out_def, out_ref)

            if operation == "prequantized":
                vals.copy_(
                    (torch.randn(val_shape, device=device) * 4).to(torch.float8_e4m3fn)
                )
            else:
                x_buf.mul_(-0.75)
            out_def.fill_(float("nan"))
            run_ref()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            check_parity(out_def, out_ref)
        finally:
            graph.reset()


@pytest.mark.parametrize("m_rows", [24, 25, 32])
def test_sm120_inv_rope_decode_m24_m25_m32_default_parity_and_cuda_graph(
    m_rows: int,
) -> None:
    """SM120 inv_rope decode defaults at M=24 (sk=1, 8/4) and M=25, 32 (sk=2, 8/8) match baseline in eager and CUDAGraph."""
    require_b12x()
    device = torch.device("cuda", torch.cuda.current_device())
    groups, group_width, rank, hidden = 2, 4096, 1024, 5120
    heads_per_group, nope_dim, rope_dim = 8, 448, 64

    torch.manual_seed(2432 + m_rows)
    wa = torch.randn(
        (groups, rank, group_width), dtype=torch.bfloat16, device=device
    ) / (group_width**0.5)
    wb = torch.randn((hidden, groups * rank), dtype=torch.bfloat16, device=device) / (
        (groups * rank) ** 0.5
    )
    weights = quantize_wo_projection_weights_mxfp8_torch(wa, wb)
    o_buf = (
        torch.randn(
            (m_rows, groups * heads_per_group, nope_dim + rope_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.25
    )
    pos = torch.arange(m_rows, dtype=torch.int64, device=device)
    cs = torch.randn((m_rows, rope_dim), dtype=torch.float32, device=device)

    caps = wo.Caps(
        device=device,
        max_tokens=m_rows,
        groups=groups,
        group_width=group_width,
        rank=rank,
        hidden=hidden,
    )
    inv = {
        "operation": "inv_rope",
        "heads_per_group": heads_per_group,
        "nope_dim": nope_dim,
        "rope_dim": rope_dim,
        "positions_dtype": "int64",
        "cos_sin_dtype": "float32",
    }
    plan_default = wo.plan(caps, invocation=inv)
    plan_ref = wo.plan(caps, invocation=inv)

    from b12x._lib.dense_gemm.config import _is_high_sm_sm120_device
    from b12x.preparation import detect_device, require_prepared

    dev_id = detect_device(device).identity
    default_cfg = plan_default.contract.default_config(plan_default.query, dev_id)
    expected_tile_n = 32 if m_rows >= 25 else 16
    if _is_high_sm_sm120_device(dev_id):
        assert default_cfg == wo.WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=expected_tile_n,
            wo_a_split_k=2 if m_rows >= 25 else 1,
            wo_a_warps=8,
            wo_b_warps=8 if m_rows >= 25 else 4,
        )
    elif dev_id.compute_capability == (12, 0):
        assert default_cfg == wo.WoProjectionConfig(
            backend="a16_tc_gemv",
            decode_tile_n=expected_tile_n,
            wo_a_split_k=1,
            wo_a_warps=4,
            wo_b_warps=4,
        )
    ref_cfg = wo.WoProjectionConfig(
        backend="a16_tc_gemv",
        decode_tile_n=expected_tile_n if dev_id.compute_capability == (12, 0) else 16,
        wo_a_split_k=1,
        wo_a_warps=4,
        wo_b_warps=4,
    )

    out_def = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_ref = torch.full(
        (m_rows, hidden), float("nan"), dtype=torch.bfloat16, device=device
    )

    def make_req(decl):
        def prep(state):
            sc = tuple(
                torch.empty(s.shape, dtype=s.dtype, device=s.device)
                for s in state.scratch_specs()
            )
            for buf in sc:
                buf.view(torch.uint8).fill_(0x5A)
            b = state.bind_inv_rope(
                scratch=sc,
                o=o_buf,
                positions=pos,
                cos_sin_cache=cs,
                weights=weights,
                heads_per_group=heads_per_group,
                nope_dim=nope_dim,
                rope_dim=rope_dim,
            )
            return PreparedCall(run=lambda: state.run_inv_rope(b), owners=sc)

        return decl.request(name=f"wo-inv-rope-m{m_rows}", prepare_call=prep)

    with ExitStack() as stack:
        s_def = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=2)
        )
        stack.enter_context(s_def.prepare((make_req(plan_default),)))
        st_def = require_prepared(plan_default, "gemm.wo_projection", device)

        s_ref = stack.enter_context(
            PreparationSession(device=device, autotune=False, compile_workers=2)
        )
        stack.enter_context(
            s_ref.prepare((make_req(plan_ref),), selected_configs={plan_ref: ref_cfg})
        )
        st_ref = require_prepared(plan_ref, "gemm.wo_projection", device)

        sc_def = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_def.scratch_specs()
        )
        sc_ref = tuple(
            torch.empty(s.shape, dtype=s.dtype, device=s.device)
            for s in st_ref.scratch_specs()
        )
        for buf in (*sc_def, *sc_ref):
            buf.view(torch.uint8).fill_(0x5A)

        b_def = st_def.bind_inv_rope(
            scratch=sc_def,
            o=o_buf,
            positions=pos,
            cos_sin_cache=cs,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )
        b_ref = st_ref.bind_inv_rope(
            scratch=sc_ref,
            o=o_buf,
            positions=pos,
            cos_sin_cache=cs,
            weights=weights,
            heads_per_group=heads_per_group,
            nope_dim=nope_dim,
            rope_dim=rope_dim,
        )

        def run_def() -> None:
            out_def.copy_(st_def.run_inv_rope(b_def))

        def run_ref() -> None:
            out_ref.copy_(st_ref.run_inv_rope(b_ref))

        run_def()
        run_ref()
        torch.cuda.synchronize(device)
        assert not torch.isnan(out_def).any()
        torch.testing.assert_close(out_def, out_ref, rtol=1e-2, atol=2e-2)

        graph = torch.cuda.CUDAGraph()
        try:
            out_def.fill_(float("nan"))
            with torch.cuda.graph(graph):
                run_def()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            torch.testing.assert_close(out_def, out_ref, rtol=1e-2, atol=2e-2)

            o_buf.mul_(-0.75)
            out_def.fill_(float("nan"))
            run_ref()
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.isnan(out_def).any()
            torch.testing.assert_close(out_def, out_ref, rtol=1e-2, atol=2e-2)
        finally:
            graph.reset()
