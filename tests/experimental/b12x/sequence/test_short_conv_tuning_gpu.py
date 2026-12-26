"""GPU parity, PreparationSession tuning, CUDAGraph replay, and SM-limit tests for short_conv."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
import torch.nn.functional as F

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils.device import limit_active_sm_count
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation._efficiency import autotune_effort
from b12x.sequence import short_conv
from b12x.sequence.short_conv._tuning import ShortConvConfig

from ..conftest import require_b12x


def _fp32_reference(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    prior_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_slot_ids: torch.Tensor,
    state_is_fresh: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    request_is_prefill: torch.Tensor | None,
    num_seqs: int,
    *,
    mode: str,
    dilation: int,
    max_speculative_tokens: int,
    round_before_silu: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    channels, kernel_size = conv_weight.shape
    state_length = dilation * (kernel_size - 1)
    expected_out = torch.zeros_like(x)
    expected_state = prior_state.clone()
    w_f32 = conv_weight.float()

    for seq in range(num_seqs):
        slot = int(state_slot_ids[seq].item())
        q_start = int(query_start_loc[seq].item())
        q_end = int(query_start_loc[seq + 1].item())
        q_len = q_end - q_start
        if slot < 0 or q_len <= 0:
            continue
        fresh = bool(state_is_fresh[seq].item())
        is_decode = (
            (not bool(request_is_prefill[seq].item()))
            if mode == "mixed" and request_is_prefill is not None
            else (mode == "decode")
        )
        rollback = (
            min(int(num_accepted_tokens[seq].item()) - 1, max_speculative_tokens)
            if is_decode
            else 0
        )
        hist = torch.zeros(
            (channels, state_length), dtype=torch.bfloat16, device=x.device
        )
        if not fresh:
            for pos in range(state_length):
                src_pos = pos + rollback
                if 0 <= src_pos < prior_state.shape[2]:
                    hist[:, pos] = prior_state[slot, :, src_pos]

        seq_x = x[q_start:q_end]
        for rel in range(q_len):
            acc = torch.zeros((channels,), dtype=torch.float32, device=x.device)
            for tap in range(kernel_size):
                dist = (kernel_size - 1 - tap) * dilation
                if rel >= dist:
                    val = seq_x[rel - dist].float()
                elif state_length + rel >= dist:
                    val = hist[:, state_length + rel - dist].float()
                else:
                    val = torch.zeros((channels,), dtype=torch.float32, device=x.device)
                acc = acc + val * w_f32[:, tap]
            conv_val = acc.to(torch.bfloat16).float() if round_before_silu else acc
            expected_out[q_start + rel] = F.silu(conv_val).to(torch.bfloat16)

        commit = 1 if is_decode else q_len
        for pos in range(state_length):
            src = pos + commit
            if src < state_length:
                expected_state[slot, :, pos] = hist[:, src]
            else:
                expected_state[slot, :, pos] = seq_x[src - state_length]
        for cand in range(max_speculative_tokens):
            if is_decode and cand + 1 < q_len:
                expected_state[slot, :, state_length + cand] = seq_x[cand + 1]
            else:
                expected_state[slot, :, state_length + cand] = 0

    return expected_out, expected_state


def _make_case(
    device: torch.device,
    *,
    mode: str,
    channels: int,
    max_tokens: int,
    max_seqs: int,
    max_speculative_tokens: int,
    dilation: int = 1,
    round_before_silu: bool = True,
    seed: int = 2026,
):
    torch.manual_seed(seed)
    kernel_size = 4
    state_length = dilation * (kernel_size - 1)
    cap = state_length + max_speculative_tokens
    slots = max(max_seqs + 1, 2)
    per_seq = max_tokens // max_seqs
    qsl = [0] + [
        max_tokens if i == max_seqs - 1 else (i + 1) * per_seq for i in range(max_seqs)
    ]
    args = dict(
        x=torch.randn((max_tokens, channels), dtype=torch.bfloat16, device=device)
        * 0.5,
        conv_weight=torch.randn(
            (channels, kernel_size), dtype=torch.bfloat16, device=device
        )
        * 0.25,
        conv_state=torch.randn(
            (slots, channels, cap), dtype=torch.bfloat16, device=device
        )
        * 0.5,
        out=torch.full(
            (max_tokens, channels), float("nan"), dtype=torch.bfloat16, device=device
        ),
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
        state_slot_ids=torch.arange(max_seqs, dtype=torch.int64, device=device),
        state_is_fresh=torch.zeros(max_seqs, dtype=torch.bool, device=device),
        num_accepted_tokens=torch.ones(max_seqs, dtype=torch.int32, device=device),
        num_seqs=torch.tensor([max_seqs], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([max_tokens], dtype=torch.int32, device=device),
    )
    if mode == "mixed":
        args["request_is_prefill"] = torch.tensor(
            [i == 0 for i in range(max_seqs)], dtype=torch.bool, device=device
        )
    caps = short_conv.Caps(
        device=device,
        mode=mode,
        channels=channels,
        kernel_size=kernel_size,
        dilation=dilation,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=slots,
        max_speculative_tokens=max_speculative_tokens,
        round_before_silu=round_before_silu,
    )
    return caps, args


def _run_override_and_verify(device, caps, args, config: ShortConvConfig, tmp_path):
    prior = args["conv_state"].clone()
    expected_out, expected_state = _fp32_reference(
        args["x"],
        args["conv_weight"],
        prior,
        args["query_start_loc"],
        args["state_slot_ids"],
        args["state_is_fresh"],
        args["num_accepted_tokens"],
        args.get("request_is_prefill"),
        int(args["num_seqs"].item()),
        mode=caps.mode,
        dilation=caps.dilation,
        max_speculative_tokens=caps.max_speculative_tokens,
        round_before_silu=caps.round_before_silu,
    )
    plan = short_conv.plan(
        caps,
        invocation=short_conv.invocation_from_tensors(**args),
        override=config,
    )
    scratch = {
        sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
        for sp in plan.scratch_specs()
    }
    bound = []

    def prep_call(state):
        b = state.bind(plan=plan, scratch=scratch, **args)
        bound.clear()
        bound.append(b)
        return PreparedCall(run=lambda: state.run(b), output=b.out)

    with PreparationSession(
        device=device,
        autotune=False,
        cache_dir=tmp_path,
        compile_workers=0,
    ) as session:
        session.prepare((plan.request(name="sc", prepare_call=prep_call),))
        assert plan.selection.config == config
        args["conv_state"].copy_(prior)
        args["out"].fill_(float("nan"))
        short_conv.run(bound[0])
        torch.cuda.synchronize()
        assert bool(torch.isfinite(args["out"]).all())
        torch.testing.assert_close(args["out"], expected_out, rtol=0.01, atol=0.02)
        torch.testing.assert_close(
            args["conv_state"], expected_state, rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize(
    "config",
    [
        ShortConvConfig(backend="cute", block_c=32, token_block=1, num_warps=0),
        ShortConvConfig(backend="cute", block_c=64, token_block=1, num_warps=0),
        ShortConvConfig(backend="cute", block_c=128, token_block=1, num_warps=0),
        ShortConvConfig(backend="cute", block_c=256, token_block=1, num_warps=0),
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
        ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=4),
        ShortConvConfig(backend="triton", block_c=256, token_block=1, num_warps=8),
    ],
)
def test_speculative_decode_configs_match_fp32_reference(config, tmp_path):
    device = require_b12x()
    caps, args = _make_case(
        device,
        mode="decode",
        channels=1024,
        max_tokens=8,
        max_seqs=2,
        max_speculative_tokens=3,
    )
    _run_override_and_verify(device, caps, args, config, tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        ShortConvConfig(backend="triton", block_c=32, token_block=1, num_warps=1),
        ShortConvConfig(backend="triton", block_c=64, token_block=1, num_warps=2),
        ShortConvConfig(backend="triton", block_c=128, token_block=1, num_warps=4),
        ShortConvConfig(backend="triton", block_c=256, token_block=1, num_warps=8),
    ],
)
def test_non_spec_decode_configs_match_fp32_reference(config, tmp_path):
    device = require_b12x()
    caps, args = _make_case(
        device,
        mode="decode",
        channels=2560,
        max_tokens=2,
        max_seqs=2,
        max_speculative_tokens=0,
        dilation=3,
    )
    _run_override_and_verify(device, caps, args, config, tmp_path)


@pytest.mark.parametrize(
    "mode,max_tokens,config",
    [
        (
            "prefill",
            4,
            ShortConvConfig(backend="triton", block_c=128, token_block=4, num_warps=4),
        ),
        (
            "mixed",
            16,
            ShortConvConfig(backend="triton", block_c=256, token_block=8, num_warps=4),
        ),
        (
            "mixed",
            64,
            ShortConvConfig(backend="triton", block_c=128, token_block=16, num_warps=4),
        ),
        (
            "prefill",
            128,
            ShortConvConfig(backend="triton", block_c=256, token_block=16, num_warps=8),
        ),
        (
            "prefill",
            256,
            ShortConvConfig(backend="triton", block_c=128, token_block=32, num_warps=4),
        ),
        (
            "prefill",
            1024,
            ShortConvConfig(backend="triton", block_c=128, token_block=64, num_warps=8),
        ),
    ],
)
def test_prefill_and_mixed_tiled_configs_match_fp32_reference(
    mode, max_tokens, config, tmp_path
):
    device = require_b12x()
    caps, args = _make_case(
        device,
        mode=mode,
        channels=1024,
        max_tokens=max_tokens,
        max_seqs=2 if mode == "mixed" else 1,
        max_speculative_tokens=3 if mode == "mixed" else 0,
    )
    _run_override_and_verify(device, caps, args, config, tmp_path)


@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_preparation_session_tune_freeze_cudagraph_and_owner_hygiene(effort, tmp_path):
    device = require_b12x()
    caps, args = _make_case(
        device,
        mode="prefill" if effort != "audit" else "decode",
        channels=2048,
        max_tokens=64 if effort != "audit" else 4,
        max_seqs=1,
        max_speculative_tokens=0 if effort != "audit" else 3,
    )
    prior = args["conv_state"].clone()
    expected_out, expected_state = _fp32_reference(
        args["x"],
        args["conv_weight"],
        prior,
        args["query_start_loc"],
        args["state_slot_ids"],
        args["state_is_fresh"],
        args["num_accepted_tokens"],
        args.get("request_is_prefill"),
        int(args["num_seqs"].item()),
        mode=caps.mode,
        dilation=caps.dilation,
        max_speculative_tokens=caps.max_speculative_tokens,
        round_before_silu=caps.round_before_silu,
    )
    with autotune_effort(effort):
        plan = short_conv.plan(
            caps, invocation=short_conv.invocation_from_tensors(**args)
        )
    scratch = {
        sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
        for sp in plan.scratch_specs()
    }
    bench_refs = []
    bound = []

    def prep_call(state):
        b = state.bind(plan=plan, scratch=scratch, **args)
        bound.clear()
        bound.append(b)
        return PreparedCall(run=lambda: state.run(b), output=b.out)

    def bench_call(state):
        tmp_scratch = {
            sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan.scratch_specs()
        }
        bench_refs.append(weakref.ref(tmp_scratch["short_conv"]))
        b = state.bind(plan=plan, scratch=tmp_scratch, **args)
        return PreparedCall(
            run=lambda: state.run(b),
            output=b.out,
            produce=lambda: args["conv_state"].copy_(prior),
        )

    with PreparationSession(
        device=device,
        autotune=(effort != "off"),
        cache_dir=tmp_path / effort,
        compile_workers=0,
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="sc", prepare_call=prep_call, benchmark_call=bench_call
                ),
            )
        )
        assert plan._prepared.owners == ()
        session.freeze()

        gc.collect()
        assert all(ref() is None for ref in bench_refs)

        args["conv_state"].copy_(prior)
        args["out"].fill_(float("nan"))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            short_conv.run(bound[0])

        args["conv_state"].copy_(prior)
        args["out"].fill_(float("nan"))
        before_alloc = torch.cuda.memory_allocated(device)
        with kernel_resolution_guard("frozen short_conv graph replay"):
            graph.replay()
            torch.cuda.synchronize()
        assert torch.cuda.memory_allocated(device) == before_alloc
        torch.testing.assert_close(args["out"], expected_out, rtol=0.01, atol=0.02)
        torch.testing.assert_close(
            args["conv_state"], expected_state, rtol=0.0, atol=0.0
        )
        graph.reset()


def test_limit_active_sm_count_40_tuning_and_frozen_graph_replay(tmp_path):
    device = require_b12x()
    caps, args = _make_case(
        device,
        mode="mixed",
        channels=4096,
        max_tokens=128,
        max_seqs=2,
        max_speculative_tokens=3,
    )
    prior = args["conv_state"].clone()
    expected_out, expected_state = _fp32_reference(
        args["x"],
        args["conv_weight"],
        prior,
        args["query_start_loc"],
        args["state_slot_ids"],
        args["state_is_fresh"],
        args["num_accepted_tokens"],
        args.get("request_is_prefill"),
        int(args["num_seqs"].item()),
        mode=caps.mode,
        dilation=caps.dilation,
        max_speculative_tokens=caps.max_speculative_tokens,
        round_before_silu=caps.round_before_silu,
    )
    with limit_active_sm_count(40):
        with autotune_effort("default"):
            plan = short_conv.plan(
                caps, invocation=short_conv.invocation_from_tensors(**args)
            )
        scratch = {
            sp.name: torch.empty(sp.shape, dtype=sp.dtype, device=sp.device)
            for sp in plan.scratch_specs()
        }
        bound = []

        def prep_call(state):
            b = state.bind(plan=plan, scratch=scratch, **args)
            bound.clear()
            bound.append(b)
            return PreparedCall(run=lambda: state.run(b), output=b.out)

        def bench_call(state):
            b = state.bind(plan=plan, scratch=scratch, **args)
            return PreparedCall(
                run=lambda: state.run(b),
                output=b.out,
                produce=lambda: args["conv_state"].copy_(prior),
            )

        with PreparationSession(
            device=device,
            autotune=True,
            cache_dir=tmp_path / "sm40",
            compile_workers=0,
        ) as session:
            session.prepare(
                (
                    plan.request(
                        name="sc", prepare_call=prep_call, benchmark_call=bench_call
                    ),
                )
            )
            session.freeze()
            args["conv_state"].copy_(prior)
            args["out"].fill_(float("nan"))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                short_conv.run(bound[0])
            args["conv_state"].copy_(prior)
            args["out"].fill_(float("nan"))
            with kernel_resolution_guard("frozen 40-SM short_conv replay"):
                graph.replay()
                torch.cuda.synchronize()
            torch.testing.assert_close(args["out"], expected_out, rtol=0.01, atol=0.02)
            torch.testing.assert_close(
                args["conv_state"], expected_state, rtol=0.0, atol=0.0
            )
            graph.reset()
