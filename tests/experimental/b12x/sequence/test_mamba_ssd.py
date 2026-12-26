"""Mamba recurrence, packed state ownership, and frozen graph replay."""

from contextlib import contextmanager

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import mamba_ssd

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def inputs(
    lengths,
    *,
    heads=8,
    groups=2,
    dim=64,
    dstate=128,
    state_dtype=torch.bfloat16,
    parameter_dtype=torch.float32,
    padding=0,
):
    torch.manual_seed(13)
    tokens, seqs = sum(lengths), len(lengths)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device="cuda", dtype=dtype)

    def packed(width, stride):
        return rand(tokens, stride)[:, :width]

    x = packed(heads * dim, heads * dim + padding).view(tokens, heads, dim)
    B = packed(groups * dstate, groups * dstate + padding).view(tokens, groups, dstate)
    C = packed(groups * dstate, groups * dstate + padding).view(tokens, groups, dstate)
    dt = rand(tokens, heads, dtype=parameter_dtype)
    A = -torch.rand(heads, device="cuda") - 1
    D, bias = (
        rand(heads, dtype=parameter_dtype),
        (rand(heads, dtype=parameter_dtype) - 4),
    )
    state = rand(2 * seqs + 1, heads * dim * dstate + padding, dtype=state_dtype)
    state = state[:, : heads * dim * dstate].view(2 * seqs + 1, heads, dim, dstate)
    cu = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    src = torch.arange(1, 1 + seqs, device="cuda", dtype=torch.int64)
    dst = src + seqs
    fresh = torch.zeros(seqs, device="cuda", dtype=torch.bool)
    ns = torch.tensor([seqs], device="cuda", dtype=torch.int32)
    nt = torch.tensor([tokens], device="cuda", dtype=torch.int32)
    return (
        x,
        dt,
        A,
        B,
        C,
        D,
        bias,
        state,
        cu,
        src,
        dst,
        fresh,
        ns,
        nt,
    ), torch.full_like(x, -31)


def reference(args, out):
    x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
    result, states = out.clone(), state.clone()
    groups = torch.arange(x.shape[1], device=x.device) // (x.shape[1] // B.shape[1])
    for request in range(int(ns)):
        lo, hi = int(cu[request]), int(cu[request + 1])
        if int(src[request]) < 0 or int(dst[request]) < 0 or hi == lo:
            continue
        acc = (
            torch.zeros_like(state[0], dtype=torch.float32)
            if fresh[request]
            else state[src[request]].float()
        )
        for t in range(lo, hi):
            step = torch.nn.functional.softplus(dt[t].float() + bias.float())
            decay = torch.exp(A * step)
            acc = (
                acc * decay[:, None, None]
                + x[t].float()[:, :, None]
                * (step[:, None] * B[t, groups].float())[:, None, :]
            )
            result[t] = (acc * C[t, groups].float()[:, None, :]).sum(-1) + D.float()[
                :, None
            ] * x[t].float()
        states[dst[request]] = acc
    return result, states


@contextmanager
def prepared(args, out, override=None):
    plan = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args, out=out), device=out.device, override=override
    )
    workspace = torch.empty(
        plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device=out.device
    )
    with PreparationSession(
        device=out.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="mamba",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(*args, out=out, workspace=workspace)
                    ),
                ),
            )
        )
        session.freeze()
        yield plan, workspace


def assert_numerics(actual, expected):
    assert torch.isfinite(actual).all()
    error = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-8)
    assert error < 0.008, error.item()
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.025, atol=0.06)


@pytest.mark.parametrize(
    "lengths", [(1,), (15,), (16,), (17,), (128,), (129,), (0, 7, 33), (1, 127, 0, 257)]
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_recurrence_and_distinct_state_slots(lengths, state_dtype):
    args, out = inputs(lengths, state_dtype=state_dtype, padding=16)
    expected, states = reference(args, out)
    initial = args[7].clone()
    with prepared(args, out) as (plan, workspace):
        mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        torch.cuda.synchronize()
        assert_numerics(out, expected)
        assert_numerics(args[7], states)
        torch.testing.assert_close(
            args[7][: len(lengths) + 1], initial[: len(lengths) + 1], rtol=0, atol=0
        )


@pytest.mark.parametrize("dim,dstate", [(64, 64), (128, 128)])
@pytest.mark.parametrize("tokens", [35, 257])
def test_geometry_and_bf16_parameters(dim, dstate, tokens):
    args, out = inputs(
        (tokens,), dim=dim, dstate=dstate, parameter_dtype=torch.bfloat16
    )
    expected, states = reference(args, out)
    with prepared(args, out) as (plan, workspace):
        mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        assert_numerics(out, expected)
        assert_numerics(args[7], states)


@pytest.mark.parametrize(
    "warps,elements,rows,d,n",
    [
        (4, 4, 64, 64, 128),
        (8, 16, 64, 64, 128),
        (16, 8, 64, 64, 128),
        (16, 16, 128, 64, 64),
        (8, 8, 128, 64, 128),
        (16, 8, 128, 128, 128),
    ],
)
def test_launch_configurations(warps, elements, rows, d, n):
    args, out = inputs((7, 129, 0, 257), dim=d, dstate=n)
    expected, states = reference(args, out)
    with prepared(args, out, mamba_ssd.MambaConfig(warps, elements, rows)) as (
        plan,
        workspace,
    ):
        mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        assert_numerics(out, expected)
        assert_numerics(args[7], states)


@pytest.mark.parametrize("capacity", [33, 4096])
def test_graph_live_counts_fresh_slots_and_poisoned_padding(capacity):
    args, out = inputs((17, capacity - 17, 0))
    state, cu, src, dst, fresh, ns, nt = args[7:]
    initial = state.clone()
    with prepared(args, out) as (plan, workspace):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        address = out.data_ptr()
        for lengths in ((17, capacity - 17), (1,), (), (7, 3, 0)):
            n, t = len(lengths), sum(lengths)
            state.copy_(initial)
            fresh.fill_(True)
            state[src] = float("nan")
            cu.fill_(-123)
            cu[: n + 1].copy_(
                torch.tensor(
                    [0, *torch.tensor(lengths, dtype=torch.int32).cumsum(0).tolist()],
                    device="cuda",
                    dtype=torch.int32,
                )
            )
            ns.fill_(n)
            nt.fill_(t)
            out.fill_(-31)
            expected, states = reference(args, out)
            before = torch.cuda.memory_allocated()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == before and out.data_ptr() == address
            assert_numerics(out, expected)
            torch.testing.assert_close(out[t:], expected[t:], rtol=0, atol=0)
            for r in range(n):
                if lengths[r]:
                    assert_numerics(state[dst[r]], states[dst[r]])
        graph.reset()


@pytest.mark.parametrize("lengths", [(33,), (7, 130, 129)])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_unaligned_strides_and_4b_workspace(lengths, state_dtype):
    # Odd element padding forces non-16B-aligned row strides on x/B/C/state,
    # and workspace[4:] forces a 4-byte (non-8B, non-16B) aligned scratch pointer.
    args, out = inputs(lengths, state_dtype=state_dtype, padding=1)
    x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
    # Also pad state slot stride by 1 element to exercise scalar state fallback.
    slot_elems = state.shape[1] * state.shape[2] * state.shape[3]
    state_pad = torch.randn(
        (state.shape[0], slot_elems + 1), device=state.device, dtype=state.dtype
    )
    state_pad[:, :slot_elems].copy_(state.reshape(state.shape[0], slot_elems))
    strided_state = torch.as_strided(
        state_pad,
        size=state.shape,
        stride=(slot_elems + 1, state.shape[2] * state.shape[3], state.shape[3], 1),
    )
    args = (x, dt, A, B, C, D, bias, strided_state, cu, src, dst, fresh, ns, nt)
    expected, states = reference(args, out)
    plan = mamba_ssd.plan(mamba_ssd.query_from_call(*args, out=out), device=out.device)
    req_bytes = plan.memory_requirements().scratch_nbytes
    raw_ws = torch.empty(req_bytes + 16, dtype=torch.uint8, device=out.device)
    workspace = raw_ws[4 : 4 + req_bytes] if req_bytes else raw_ws[:0]
    assert req_bytes == 0 or workspace.data_ptr() % 16 == 4
    with PreparationSession(
        device=out.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="mamba_unaligned",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(*args, out=out, workspace=workspace)
                    ),
                ),
            )
        )
        session.freeze()
        mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        torch.cuda.synchronize()
        assert_numerics(out, expected)
        assert_numerics(strided_state, states)


@pytest.mark.parametrize("pdl_value", ["0", "1"])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_pdl_toggle_and_inplace_state_parity(monkeypatch, pdl_value, state_dtype):
    monkeypatch.setenv("B12X_MAMBA_SSD_PDL", pdl_value)
    mamba_ssd.clear_caches()
    try:
        args, out = inputs((128, 257, 0, 129), state_dtype=state_dtype)
        # Exercise in-place slot reuse (dst == src) on live sequences.
        x, dt, A, B, C, D, bias, state, cu, src, _, fresh, ns, nt = args
        args = (x, dt, A, B, C, D, bias, state, cu, src, src.clone(), fresh, ns, nt)
        initial_state = state.clone()
        expected, states = reference(args, out)
        with prepared(args, out) as (plan, workspace):
            state.copy_(initial_state)
            mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
            torch.cuda.synchronize()
            assert_numerics(out, expected)
            assert_numerics(state, states)
            # Zero live sequences under PDL=0/1 must exit cleanly without deadlock.
            ns.zero_()
            nt.zero_()
            out.fill_(-17)
            mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
            torch.cuda.synchronize()
            assert (out == -17).all()
    finally:
        mamba_ssd.clear_caches()


@pytest.mark.parametrize("lengths", [(1,), (16,), (128,), (256,), (513,)])
@pytest.mark.parametrize("carry_elements", [4, 8, 16])
def test_carry_pipeline_chunk_counts_and_softplus_false(lengths, carry_elements):
    args, out = inputs(lengths, state_dtype=torch.bfloat16)
    x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
    # Keep dt + bias positive when dt_softplus=False so decay = exp(A * step) stays bounded.
    dt.abs_().mul_(0.15)
    bias.zero_()
    groups = torch.arange(x.shape[1], device=x.device) // (x.shape[1] // B.shape[1])
    exp_out, exp_state = out.clone(), state.clone()
    for req in range(int(ns)):
        lo, hi = int(cu[req]), int(cu[req + 1])
        acc = state[src[req]].float()
        for t in range(lo, hi):
            step = dt[t].float() + bias.float()
            decay = torch.exp(A * step)
            acc = (
                acc * decay[:, None, None]
                + x[t].float()[:, :, None]
                * (step[:, None] * B[t, groups].float())[:, None, :]
            )
            exp_out[t] = (acc * C[t, groups].float()[:, None, :]).sum(-1) + D.float()[
                :, None
            ] * x[t].float()
        exp_state[dst[req]] = acc
    override = (
        mamba_ssd.MambaConfig(16, carry_elements, 128) if sum(lengths) >= 128 else None
    )
    plan = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args, out=out, dt_softplus=False),
        device=out.device,
        override=override,
    )
    workspace = torch.empty(
        plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device=out.device
    )
    with PreparationSession(
        device=out.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="mamba_softplus_false",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(*args, out=out, workspace=workspace)
                    ),
                ),
            )
        )
        session.freeze()
        mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        torch.cuda.synchronize()
        assert_numerics(out, exp_out)
        assert_numerics(state, exp_state)


def test_pdl_toggle_cache_isolation_without_clear(monkeypatch):
    from b12x._lib.intrinsics.arch import get_sm_version
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.sequence.mamba_ssd._preparation import compile_pipeline
    from b12x.sequence.mamba_ssd._tuning import TUNING

    mamba_ssd.clear_caches()
    try:
        args, out = inputs((128, 129), state_dtype=torch.bfloat16)
        initial_state = args[7].clone()
        expected, states = reference(args, out)
        query = mamba_ssd.query_from_call(*args, out=out)
        config = TUNING.default_config(query, out.device)
        q_payload = TUNING.encode_query(query)
        c_payload = TUNING.encode_config(config)
        ordinal = out.device.index

        with PreparationProgramCache().activate():
            monkeypatch.setenv("B12X_MAMBA_SSD_PDL", "0")
            st0 = compile_pipeline(q_payload, c_payload, ordinal)
            args[7].copy_(initial_state)
            ws = torch.empty(
                st0.required_workspace, dtype=torch.uint8, device=out.device
            )
            st0.run(*args, out=out, workspace=ws)
            torch.cuda.synchronize()
            assert_numerics(out, expected)
            assert_numerics(args[7], states)

            # Toggle 0 -> 1 WITHOUT clearing caches: must compile/return a distinct program on SM120+,
            # and reuse the PDL=False specialization on pre-SM120 devices.
            monkeypatch.setenv("B12X_MAMBA_SSD_PDL", "1")
            st1 = compile_pipeline(q_payload, c_payload, ordinal)
            if get_sm_version(out.device) >= 120:
                assert st1 is not st0
                assert st1.program.raw is not st0.program.raw
            else:
                assert st1 is st0
                assert st1.program.raw is st0.program.raw
            args[7].copy_(initial_state)
            st1.run(*args, out=out, workspace=ws)
            torch.cuda.synchronize()
            assert_numerics(out, expected)
            assert_numerics(args[7], states)

            # Toggle 1 -> 0 WITHOUT clearing caches: must hit the original cached PDL=0 entry.
            monkeypatch.setenv("B12X_MAMBA_SSD_PDL", "0")
            st0_again = compile_pipeline(q_payload, c_payload, ordinal)
            assert st0_again is st0
            assert st0_again.program.raw is st0.program.raw
    finally:
        mamba_ssd.clear_caches()


def test_extreme_decay_prefix_endpoint_and_overflow_order():
    # 1. Partial scan tile: steps [2^24, 1, 1] with only the last live token active.
    #    Using padded lane 15 instead of last live lane 2 would give exp(2) ~ 7.39 instead of 1.0.
    args, out = inputs((3,), state_dtype=torch.float32, parameter_dtype=torch.float32)
    x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
    x.zero_()
    B.zero_()
    C.zero_()
    D.zero_()
    bias.zero_()
    state.zero_()
    fresh.fill_(True)
    A.fill_(-1.0)
    dt[0].fill_(float(1 << 24))
    dt[1].fill_(1.0)
    dt[2].fill_(1.0)
    x[2].fill_(1.0)
    B[2].fill_(1.0)
    plan = mamba_ssd.plan(
        mamba_ssd.query_from_call(*args, out=out, dt_softplus=False),
        device=out.device,
    )
    with PreparationSession(
        device=out.device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="scan_partial_prefix",
                    prepare_call=lambda s: PreparedCall(
                        run=lambda: s.run(*args, out=out)
                    ),
                ),
            )
        )
        session.freeze()
        mamba_ssd.run(*args, out=out, plan=plan)
        torch.cuda.synchronize()
    assert torch.allclose(
        state[dst[0]], torch.ones_like(state[dst[0]]), atol=1e-3, rtol=1e-3
    )

    # 2. Chunked prepare (full 128 and partial 131): warp totals [-1, -1, 0, -2^24]
    #    plus partial tail [2^24, 1, 1]; final token only contributes x=B=1 -> final state 1.0.
    for length in (128, 131):
        args, out = inputs(
            (length,), state_dtype=torch.float32, parameter_dtype=torch.float32
        )
        x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
        x.zero_()
        B.zero_()
        C.zero_()
        D.zero_()
        bias.zero_()
        state.zero_()
        fresh.fill_(True)
        A.fill_(-1.0)
        dt.zero_()
        dt[0].fill_(1.0)
        dt[32].fill_(1.0)
        dt[127].fill_(float(1 << 24))
        if length == 131:
            dt[128].fill_(float(1 << 24))
            dt[129].fill_(1.0)
            dt[130].fill_(1.0)
        x[length - 1].fill_(1.0)
        B[length - 1].fill_(1.0)
        dt[length - 1].fill_(1.0)
        if length == 128:
            # Put -2^24 in lane 30 of warp 3 and step=1 at lane 31 so warp 3 total is -(2^24 + 1)
            # while last token step is 1.0.
            dt[126].fill_(float(1 << 24))
            dt[127].fill_(1.0)
        plan = mamba_ssd.plan(
            mamba_ssd.query_from_call(*args, out=out, dt_softplus=False),
            device=out.device,
        )
        ws = torch.empty(
            plan.memory_requirements().scratch_nbytes,
            dtype=torch.uint8,
            device=out.device,
        )
        with PreparationSession(
            device=out.device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"chunk_prefix_{length}",
                        prepare_call=lambda s: PreparedCall(
                            run=lambda: s.run(*args, out=out, workspace=ws)
                        ),
                    ),
                )
            )
            session.freeze()
            mamba_ssd.run(*args, out=out, plan=plan, workspace=ws)
            torch.cuda.synchronize()
        assert torch.allclose(
            state[dst[0]], torch.ones_like(state[dst[0]]), atol=1e-3, rtol=1e-3
        )

    # 3. Overflow-order preservation: steps [2^20, -80], B[0]=2^-20, x[0]=1 -> (B*step)*exp(80)
    #    is finite (~5.54e34), whereas B*(step*exp(80)) overflows FP32 before multiplying by B.
    for length in (2, 128):
        args, out = inputs(
            (length,), state_dtype=torch.bfloat16, parameter_dtype=torch.float32
        )
        x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
        x.zero_()
        B.zero_()
        C.zero_()
        D.zero_()
        bias.zero_()
        state.zero_()
        fresh.fill_(True)
        A.fill_(-1.0)
        dt.zero_()
        dt[0].fill_(float(1 << 20))
        dt[1].fill_(-80.0)
        B[0].fill_(float(2.0**-20))
        x[0].fill_(1.0)
        plan = mamba_ssd.plan(
            mamba_ssd.query_from_call(*args, out=out, dt_softplus=False),
            device=out.device,
        )
        ws = (
            torch.empty(
                plan.memory_requirements().scratch_nbytes,
                dtype=torch.uint8,
                device=out.device,
            )
            if plan.memory_requirements().scratch_nbytes
            else None
        )
        with PreparationSession(
            device=out.device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"overflow_order_{length}",
                        prepare_call=lambda s: PreparedCall(
                            run=lambda: s.run(*args, out=out, workspace=ws)
                        ),
                    ),
                )
            )
            session.freeze()
            mamba_ssd.run(*args, out=out, plan=plan, workspace=ws)
            torch.cuda.synchronize()
        expected_val = torch.tensor(80.0, device=out.device).exp().to(torch.bfloat16)
        assert torch.isfinite(state[dst[0]]).all()
        assert torch.allclose(
            state[dst[0]].float(),
            expected_val.float().expand_as(state[dst[0]]),
            rtol=2e-2,
            atol=0.0,
        )

    # 4. Monotone prefix scan with penultimate token active: steps [2^30, 64, 64, 0], A=-1.
    #    A parallel shuffle tree rounds lane 2 to -(2^30+128) and lane 3 to -2^30, turning
    #    exp(total - prefix[2]) into exp(128)=inf instead of 1.0 (expected final state = 64.0).
    for length in (4, 128, 132):
        args, out = inputs(
            (length,), state_dtype=torch.float32, parameter_dtype=torch.float32
        )
        x, dt, A, B, C, D, bias, state, cu, src, dst, fresh, ns, nt = args
        x.zero_()
        B.zero_()
        C.zero_()
        D.zero_()
        bias.zero_()
        state.zero_()
        fresh.fill_(True)
        A.fill_(-1.0)
        dt.zero_()
        base_t = 0 if length <= 128 else 128
        dt[base_t + 0].fill_(float(1 << 30))
        dt[base_t + 1].fill_(64.0)
        dt[base_t + 2].fill_(64.0)
        dt[base_t + 3].fill_(0.0)
        x[base_t + 2].fill_(1.0)
        B[base_t + 2].fill_(1.0)
        plan = mamba_ssd.plan(
            mamba_ssd.query_from_call(*args, out=out, dt_softplus=False),
            device=out.device,
        )
        ws = (
            torch.empty(
                plan.memory_requirements().scratch_nbytes,
                dtype=torch.uint8,
                device=out.device,
            )
            if plan.memory_requirements().scratch_nbytes
            else None
        )
        with PreparationSession(
            device=out.device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name=f"penultimate_monotone_{length}",
                        prepare_call=lambda s: PreparedCall(
                            run=lambda: s.run(*args, out=out, workspace=ws)
                        ),
                    ),
                )
            )
            session.freeze()
            mamba_ssd.run(*args, out=out, plan=plan, workspace=ws)
            torch.cuda.synchronize()
        assert torch.isfinite(state[dst[0]]).all()
        assert torch.allclose(
            state[dst[0]],
            torch.full_like(state[dst[0]], 64.0),
            atol=1e-2,
            rtol=1e-2,
        )


@pytest.mark.parametrize(
    "warps,elements,rows,d,n",
    [
        (32, 8, 128, 64, 128),
        (32, 32, 64, 64, 128),
        (16, 8, 32, 64, 128),
        (16, 8, 16, 64, 128),
        (16, 1, 64, 64, 128),
        (16, 2, 64, 64, 128),
        (32, 32, 32, 128, 128),
        (16, 64, 64, 128, 128),
    ],
)
def test_expanded_tuning_configs_fp32_parity_and_cudagraph(warps, elements, rows, d, n):
    from b12x._lib.utils.device import limit_active_sm_count

    args, out = inputs((7, 129, 0, 257), dim=d, dstate=n)
    init_state = args[7].clone()
    expected, states = reference(args, out)
    cfg = mamba_ssd.MambaConfig(warps, elements, rows)
    with prepared(args, out, cfg) as (plan, workspace):
        args[7].copy_(init_state)
        out.fill_(float("nan"))
        mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        args[7].copy_(init_state)
        out.fill_(float("nan"))
        with torch.cuda.graph(graph):
            mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
        torch.cuda.synchronize()

        args[7].copy_(init_state)
        args[7][args[10][[0, 1, 3]]] = float("nan")
        out.fill_(float("nan"))
        workspace.fill_(0xA5)
        with limit_active_sm_count(40, device=out.device):
            graph.replay()
        torch.cuda.synchronize()

        assert torch.isfinite(out).all()
        assert torch.isfinite(args[7]).all()
        assert_numerics(out, expected)
        assert_numerics(args[7], states)


def test_preparation_session_efforts_zero_owner_leak_and_frozen_graph():
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.preparation import autotune_effort

    args, out = inputs((128, 129), heads=16, groups=4, dim=64, dstate=128)
    init_state = args[7].clone()
    expected, states = reference(args, out)

    for effort, do_autotune, override in (
        ("off", True, None),
        ("default", True, None),
        ("audit", False, mamba_ssd.MambaConfig(16, 1, 16)),
    ):
        with autotune_effort(effort):
            query = mamba_ssd.query_from_call(*args, out=out)
            assert query.autotune_effort == effort
            plan = mamba_ssd.plan(query, device=out.device, override=override)
        workspace = torch.empty(
            plan.memory_requirements().scratch_nbytes,
            dtype=torch.uint8,
            device=out.device,
        )
        req_name = f"mamba_{effort}"

        def make_prepare_call():
            def prepare_call(state):
                return PreparedCall(
                    run=lambda: state.run(*args, out=out, workspace=workspace),
                    produce=lambda: args[7].copy_(init_state),
                    restore=lambda: args[7].copy_(init_state),
                )

            return prepare_call

        with (
            autotune_effort(effort),
            PreparationSession(
                device=out.device,
                autotune=do_autotune,
                compile_workers=1,
            ) as session,
        ):
            call_fn = make_prepare_call()
            session.prepare(
                (
                    plan.request(
                        name=req_name,
                        prepare_call=call_fn,
                        benchmark_call=call_fn,
                    ),
                )
            )
            assert plan._prepared is not None and plan._prepared.owners == ()
            session.freeze()

            args[7].copy_(init_state)
            out.fill_(float("nan"))
            mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            args[7].copy_(init_state)
            out.fill_(float("nan"))
            with torch.cuda.graph(graph):
                mamba_ssd.run(*args, out=out, plan=plan, workspace=workspace)
            torch.cuda.synchronize()

            args[7].copy_(init_state)
            args[7][args[10]] = float("nan")
            out.fill_(float("nan"))
            workspace.fill_(0x5A)
            with limit_active_sm_count(40, device=out.device):
                graph.replay()
            torch.cuda.synchronize()

            assert torch.isfinite(out).all()
            assert torch.isfinite(args[7]).all()
            assert_numerics(out, expected)
            assert_numerics(args[7], states)
