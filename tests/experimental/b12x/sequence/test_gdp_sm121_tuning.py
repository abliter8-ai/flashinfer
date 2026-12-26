"""SM121 default selection, contract reachability, and GPU CUDA-graph parity for GDP."""

from __future__ import annotations

import gc

import pytest
import torch

from b12x.preparation import DeviceIdentity, PreparationSession, PreparedCall
from b12x.sequence import gdp_decode, gdp_prefill
from b12x.sequence.gdp_decode._tuning import (
    BLOCK_V_CHOICES,
    GdpDecodeConfig,
    GdpDecodeQuery,
    TUNING as DECODE_TUNING,
)
from b12x.sequence.gdp_prefill._tuning import (
    SM120_WINDOW_BYTES_BUDGET,
    SM121_WINDOW_BYTES_BUDGET,
    GdpPrefillConfig,
    GdpPrefillQuery,
    RecordLayout,
    TUNING as PREFILL_TUNING,
    default_window_tiles,
)

from ..conftest import require_b12x

_SM121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
_SM120_PRO = DeviceIdentity("nvidia", (12, 0), 110, "NVIDIA RTX PRO 5000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _prefill_query(
    *,
    heads: int = 24,
    num_householder: int = 3,
    max_tokens: int = 2048,
    max_seqs: int = 4,
    checkpoint_export: bool = False,
) -> GdpPrefillQuery:
    return GdpPrefillQuery(
        heads=heads,
        num_householder=num_householder,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_seqs * 2 + 2,
        checkpoint_export=checkpoint_export,
    )


def _decode_query(
    *,
    heads: int = 24,
    num_householder: int = 3,
    max_seqs: int = 4,
    max_width: int = 6,
    recover_speculative_state: bool = True,
) -> GdpDecodeQuery:
    return GdpDecodeQuery(
        heads=heads,
        num_householder=num_householder,
        max_seqs=max_seqs,
        max_tokens=max_seqs * max_width,
        max_width=max_width,
        max_state_slots=max_seqs + 2,
        recover_speculative_state=recover_speculative_state,
        null_state_index=-1,
    )


def _fp64_gdp_reference_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    recurrent_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    num_seqs: int,
    *,
    null_state_index: int | None = None,
    checkpoint_state_indices: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    skip_null_init: bool = False,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 packed GDP reference for prefill and decode parity."""
    scale_val = 128**-0.5
    h_count = k.shape[2]
    heads = q.shape[1]
    device = q.device
    state = recurrent_state.double().clone()
    output = torch.zeros((q.shape[0], heads, 64), dtype=torch.float64, device=device)

    def _is_null(slot: int) -> bool:
        return slot < 0 or (null_state_index is not None and slot == null_state_index)

    rate = torch.exp(A_log.double())
    bias = dt_bias.double()

    for seq in range(num_seqs):
        start = int(cu_seqlens[seq].item())
        end = int(cu_seqlens[seq + 1].item())
        init_slot = int(initial_state_indices[seq].item())
        final_slot = int(final_state_indices[seq].item())
        if _is_null(init_slot):
            if skip_null_init:
                continue
            cur = torch.zeros((heads, 64, 128), dtype=torch.float64, device=device)
        else:
            cur = state[init_slot].clone()

        cp_slot = (
            int(checkpoint_state_indices[seq].item())
            if checkpoint_state_indices is not None
            else -1
        )
        cp_off = (
            int(checkpoint_offsets[seq].item()) if checkpoint_offsets is not None else 0
        )

        for rel in range(end - start):
            tok = start + rel
            x = a[tok].double() + bias
            sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
            g = -rate * sp
            cur = cur * torch.exp(g)[:, None, None]
            for h_idx in range(h_count):
                kt = k[tok, :, h_idx, :].double()
                kt = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + eps)
                vt = v[tok, :, h_idx, :].double()
                bt = torch.sigmoid(b[tok, :, h_idx].double())
                pred = torch.einsum("hvk,hk->hv", cur, kt)
                cur = cur + ((vt - pred) * bt[:, None])[:, :, None] * kt[:, None, :]
            qt = q[tok].double()
            qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + eps) * scale_val
            output[tok] = torch.einsum("hvk,hk->hv", cur, qt)

            if cp_off > 0 and (rel + 1) == cp_off and not _is_null(cp_slot):
                state[cp_slot].copy_(cur)

        if not _is_null(final_slot):
            state[final_slot].copy_(cur)

    return output.to(torch.bfloat16), state.float()


@pytest.mark.parametrize("heads", (6, 12, 24))
@pytest.mark.parametrize("num_householder", (1, 2, 3, 4))
@pytest.mark.parametrize("max_tokens", (256, 512, 1024, 2048, 4096))
@pytest.mark.parametrize("max_seqs", (1, 2, 4, 8))
def test_cpu_sm121_prefill_8mib_window_budget_contract(
    heads: int,
    num_householder: int,
    max_tokens: int,
    max_seqs: int,
) -> None:
    assert SM121_WINDOW_BYTES_BUDGET == 8 << 20
    assert PREFILL_TUNING.candidate_contract_version == 3

    query = _prefill_query(
        heads=heads,
        num_householder=num_householder,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
    )
    cfg = PREFILL_TUNING.default_config(query, _SM121)
    expected_wt = default_window_tiles(
        heads,
        num_householder,
        max_tokens,
        max_seqs,
        window_bytes_budget=8 << 20,
    )
    assert cfg == GdpPrefillConfig(
        backend="cutedsl", v_split=32, stages=2, window_tiles=expected_wt
    )
    rec_bytes = RecordLayout.for_householder(num_householder).record_bytes
    assert cfg.window_tiles >= 1
    assert cfg.window_tiles * heads * rec_bytes <= SM121_WINDOW_BYTES_BUDGET

    PREFILL_TUNING.validate_config(query, cfg, _SM121)
    params = PREFILL_TUNING.parameters(query, _SM121)
    windows = params["window_tiles"]
    assert expected_wt in windows
    assert 1 <= len(windows) <= 5
    assert windows == tuple(sorted(set(windows)))
    choices = {config for _, config in PREFILL_TUNING.choices(query, _SM121)}
    assert cfg in choices


def test_cpu_prefill_sm121_h3_power_of_two_windows_and_non_sm121_invariance() -> None:
    # H=3 (21.25 KiB/record) under the 8 MiB SM121 budget yields exact
    # power-of-two window_tiles for 24, 12, and 6 heads at 4096 tokens.
    assert (
        PREFILL_TUNING.default_config(
            _prefill_query(heads=24, max_tokens=4096, max_seqs=4), _SM121
        ).window_tiles
        == 16
    )
    assert (
        PREFILL_TUNING.default_config(
            _prefill_query(heads=12, max_tokens=4096, max_seqs=4), _SM121
        ).window_tiles
        == 32
    )
    assert (
        PREFILL_TUNING.default_config(
            _prefill_query(heads=6, max_tokens=4096, max_seqs=4), _SM121
        ).window_tiles
        == 64
    )

    # SM120, SM103, and deviceless queries keep the 72 MiB budget and existing v_split policy.
    q_b1 = _prefill_query(heads=24, max_tokens=2048, max_seqs=1)
    wt_72m = default_window_tiles(
        24, 3, 2048, 1, window_bytes_budget=SM120_WINDOW_BYTES_BUDGET
    )
    assert PREFILL_TUNING.default_config(q_b1, _SM120) == GdpPrefillConfig(
        backend="cutedsl", v_split=16, stages=2, window_tiles=wt_72m
    )
    assert PREFILL_TUNING.default_config(q_b1, _SM120_PRO) == GdpPrefillConfig(
        backend="cutedsl", v_split=16, stages=2, window_tiles=wt_72m
    )
    assert PREFILL_TUNING.default_config(q_b1, _SM103) == GdpPrefillConfig(
        backend="cutedsl", v_split=32, stages=2, window_tiles=wt_72m
    )
    assert PREFILL_TUNING.default_config(q_b1, None) == GdpPrefillConfig(
        backend="cutedsl", v_split=32, stages=2, window_tiles=wt_72m
    )

    # Explicit overrides remain preserved on SM121 plans.
    caps = gdp_prefill.Caps(
        device=torch.device("cuda", 0),
        heads=24,
        num_householder=3,
        max_tokens=2048,
        max_seqs=4,
        max_state_slots=16,
    )
    override = GdpPrefillConfig(
        backend="cutedsl", v_split=16, stages=2, window_tiles=32
    )
    plan = gdp_prefill.plan(caps, override=override)
    assert plan.override == override
    PREFILL_TUNING.validate_config(plan.query, override, _SM121)


@pytest.mark.parametrize("heads", (6, 12, 24))
@pytest.mark.parametrize("num_householder", (3, 4))
@pytest.mark.parametrize("max_seqs", (1, 2, 4, 8, 16, 32))
@pytest.mark.parametrize("max_width", (6, 7, 8))
@pytest.mark.parametrize("recover_speculative_state", (False, True))
def test_cpu_sm121_decode_promotes_wide_high_householder_to_block_v32(
    heads: int,
    num_householder: int,
    max_seqs: int,
    max_width: int,
    recover_speculative_state: bool,
) -> None:
    assert DECODE_TUNING.candidate_contract_version == 1
    query = _decode_query(
        heads=heads,
        num_householder=num_householder,
        max_seqs=max_seqs,
        max_width=max_width,
        recover_speculative_state=recover_speculative_state,
    )
    cfg = DECODE_TUNING.default_config(query, _SM121)
    assert cfg == GdpDecodeConfig(backend="cutedsl", block_v=32)
    DECODE_TUNING.validate_config(query, cfg, _SM121)
    assert DECODE_TUNING.parameters(query, _SM121)["block_v"] == BLOCK_V_CHOICES
    choices = {config for _, config in DECODE_TUNING.choices(query, _SM121)}
    assert cfg in choices
    assert GdpDecodeConfig(backend="cutedsl", block_v=16) in choices


@pytest.mark.parametrize("heads", (6, 12, 24))
@pytest.mark.parametrize(
    "num_householder, max_width",
    [
        (1, 1),
        (1, 4),
        (1, 6),
        (1, 8),
        (2, 1),
        (2, 4),
        (2, 6),
        (2, 8),
        (3, 1),
        (3, 2),
        (3, 3),
        (3, 4),
        (3, 5),
        (4, 1),
        (4, 4),
        (4, 5),
    ],
)
@pytest.mark.parametrize("recover_speculative_state", (False, True))
def test_cpu_sm121_decode_retains_block_v16_outside_promoted_bounds(
    heads: int,
    num_householder: int,
    max_width: int,
    recover_speculative_state: bool,
) -> None:
    query = _decode_query(
        heads=heads,
        num_householder=num_householder,
        max_seqs=4,
        max_width=max_width,
        recover_speculative_state=recover_speculative_state,
    )
    assert DECODE_TUNING.default_config(query, _SM121) == GdpDecodeConfig(
        backend="cutedsl", block_v=16
    )


@pytest.mark.parametrize("device", (_SM120, _SM120_PRO, _SM103, None))
@pytest.mark.parametrize("max_width", (4, 6, 7, 8))
@pytest.mark.parametrize("recover_speculative_state", (False, True))
def test_cpu_decode_non_sm121_and_override_invariance(
    device: DeviceIdentity | None,
    max_width: int,
    recover_speculative_state: bool,
) -> None:
    query = _decode_query(
        heads=24,
        num_householder=3,
        max_seqs=4,
        max_width=max_width,
        recover_speculative_state=recover_speculative_state,
    )
    assert DECODE_TUNING.default_config(query, device) == GdpDecodeConfig(
        backend="cutedsl", block_v=16
    )

    # High-SM single-request non-recovery w=1 retains block_v=8.
    q_single = _decode_query(
        heads=12,
        num_householder=3,
        max_seqs=1,
        max_width=1,
        recover_speculative_state=False,
    )
    assert DECODE_TUNING.default_config(q_single, _SM120) == GdpDecodeConfig(
        backend="cutedsl", block_v=8
    )
    assert DECODE_TUNING.default_config(q_single, _SM121) == GdpDecodeConfig(
        backend="cutedsl", block_v=16
    )

    # Explicit overrides remain preserved on SM121 promoted queries.
    caps = gdp_decode.Caps(
        device=torch.device("cuda", 0),
        heads=24,
        num_householder=3,
        max_seqs=4,
        max_tokens=32,
        max_width=8,
        max_state_slots=8,
        recover_speculative_state=True,
        null_state_index=-1,
    )
    override = GdpDecodeConfig(backend="cutedsl", block_v=16)
    plan = gdp_decode.plan(caps, override=override)
    assert plan.override == override
    DECODE_TUNING.validate_config(plan.query, override, _SM121)


@torch.no_grad()
def test_gpu_sm121_prefill_8mib_cuda_graph_parity_and_zero_alloc() -> None:
    """Verify SM121 8 MiB multi-window prefill parity under CUDA-graph replay with mutated metadata."""
    require_b12x()
    device = torch.device("cuda")
    heads = 24
    num_householder = 3
    max_tokens = 1024
    max_seqs = 4
    max_slots = 12

    caps = gdp_prefill.Caps(
        device=device,
        heads=heads,
        num_householder=num_householder,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=max_slots,
        qk_l2norm=True,
        fused_gate=True,
        checkpoint_export=True,
        null_state_index=-1,
    )
    # On SM121 resolve via the default contract (no override); on SM120 pin the
    # SM121 default config so the same multi-window geometry is verified there.
    is_sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    override = (
        None
        if is_sm121
        else PREFILL_TUNING.default_config(
            _prefill_query(
                heads=heads,
                num_householder=num_householder,
                max_tokens=max_tokens,
                max_seqs=max_seqs,
                checkpoint_export=True,
            ),
            _SM121,
        )
    )

    gen = torch.Generator(device=device).manual_seed(2026)
    q = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.35
    )
    k = (
        torch.randn(
            (max_tokens, heads, num_householder, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.35
    )
    v = (
        torch.randn(
            (max_tokens, heads, num_householder, 64),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.35
    )
    a = (
        torch.randn(
            (max_tokens, heads), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.4
    )
    b = (
        torch.randn(
            (max_tokens, heads, num_householder),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.4
    )
    A_log = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.5
        - 2.0
    ).contiguous()
    dt_bias = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.3
        - 1.0
    ).contiguous()
    state_init = (
        torch.randn(
            (max_slots, heads, 64, 128),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 0.15
    )
    state = state_init.clone()
    output = torch.full(
        (max_tokens, heads, 64), float("nan"), dtype=torch.bfloat16, device=device
    )

    cu_seqlens = torch.tensor(
        [0, 320, 592, 832, 1024], dtype=torch.int32, device=device
    )
    init_idx = torch.tensor([0, -1, 2, 3], dtype=torch.int32, device=device)
    final_idx = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device=device)
    cp_idx = torch.tensor([8, 9, -1, 11], dtype=torch.int32, device=device)
    cp_off = torch.tensor([128, 192, 0, 96], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([4], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([1024], dtype=torch.int32, device=device)

    tensors = {
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": state,
        "cu_seqlens": cu_seqlens,
        "initial_state_indices": init_idx,
        "final_state_indices": final_idx,
        "checkpoint_state_indices": cp_idx,
        "checkpoint_offsets": cp_off,
        "num_seqs": num_seqs,
        "num_tokens": num_tokens,
        "output": output,
    }
    inv = gdp_prefill.invocation_from_tensors(**tensors)
    decl = gdp_prefill.plan(caps, invocation=inv, override=override)

    def prepare_call(prepared_state):
        (spec,) = prepared_state.layout.scratch_specs()
        tensors["scratch"] = torch.empty(
            spec.shape, dtype=spec.dtype, device=spec.device
        )
        binding = prepared_state.bind(**tensors)
        return PreparedCall(
            run=lambda: prepared_state.run(binding),
            restore=lambda: state.copy_(state_init),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        req = decl.request(name="gdp_prefill_sm121", prepare_call=prepare_call)
        with session.prepare((req,)):
            binding = gdp_prefill.bind(decl, **tensors)
            assert binding._state.window_tiles == 16
            assert binding._state.v_split == 32
            assert binding._state.stages == 2
            assert binding._state.max_windows == 5

            # Warmup and capture CUDA graph.
            state.copy_(state_init)
            tensors["scratch"].fill_(0xA5)
            output.fill_(float("nan"))
            gdp_prefill.run(binding)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            state.copy_(state_init)
            tensors["scratch"].fill_(0xA5)
            output.fill_(float("nan"))
            with torch.cuda.graph(graph):
                gdp_prefill.run(binding)
            torch.cuda.synchronize()

            # Replay 1: full 4-sequence ragged batch across 5 windows with checkpoints.
            state.copy_(state_init)
            tensors["scratch"].fill_(0xA5)
            output.fill_(float("nan"))
            ref_out1, ref_state1 = _fp64_gdp_reference_packed(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                cu_seqlens,
                init_idx,
                final_idx,
                4,
                null_state_index=-1,
                checkpoint_state_indices=cp_idx,
                checkpoint_offsets=cp_off,
            )
            gc.collect()
            torch.cuda.synchronize()
            alloc_before = torch.cuda.memory_stats(device).get(
                "allocation.all.current", 0
            )
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats(device).get(
                "allocation.all.current", 0
            )
            assert alloc_after == alloc_before
            assert torch.isfinite(output).all()
            assert (output.float() - ref_out1.float()).abs().max().item() < 6e-3
            assert (state - ref_state1).abs().max().item() < 8e-3

            # Replay 2: live metadata mutation (fewer sequences, different lengths, null initial slot).
            q.copy_(
                (
                    torch.randn(
                        q.shape, dtype=torch.float32, device=device, generator=gen
                    )
                    * 0.3
                ).to(torch.bfloat16)
            )
            k.copy_(
                (
                    torch.randn(
                        k.shape, dtype=torch.float32, device=device, generator=gen
                    )
                    * 0.3
                ).to(torch.bfloat16)
            )
            v.copy_(
                (
                    torch.randn(
                        v.shape, dtype=torch.float32, device=device, generator=gen
                    )
                    * 0.3
                ).to(torch.bfloat16)
            )
            cu_seqlens.copy_(
                torch.tensor([0, 401, 777, 777, 777], dtype=torch.int32, device=device)
            )
            init_idx.copy_(
                torch.tensor([1, -1, -1, -1], dtype=torch.int32, device=device)
            )
            final_idx.copy_(
                torch.tensor([5, 6, -1, -1], dtype=torch.int32, device=device)
            )
            cp_idx.copy_(
                torch.tensor([10, 11, -1, -1], dtype=torch.int32, device=device)
            )
            cp_off.copy_(
                torch.tensor([256, 160, 0, 0], dtype=torch.int32, device=device)
            )
            num_seqs.fill_(2)
            num_tokens.fill_(777)
            state.copy_(state_init)
            tensors["scratch"].fill_(0x5A)
            output.fill_(float("nan"))

            ref_out2, ref_state2 = _fp64_gdp_reference_packed(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                cu_seqlens,
                init_idx,
                final_idx,
                2,
                null_state_index=-1,
                checkpoint_state_indices=cp_idx,
                checkpoint_offsets=cp_off,
            )
            graph.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(output[:777]).all()
            assert (
                output[:777].float() - ref_out2[:777].float()
            ).abs().max().item() < 6e-3
            assert (state - ref_state2).abs().max().item() < 8e-3


@pytest.mark.parametrize("max_width", (6, 8))
@pytest.mark.parametrize("recover_speculative_state", (False, True))
@torch.no_grad()
def test_gpu_sm121_decode_block_v32_cuda_graph_parity_and_commit(
    max_width: int,
    recover_speculative_state: bool,
) -> None:
    """Verify SM121 block_v=32 decode/verify and commit parity under CUDA-graph replay."""
    require_b12x()
    device = torch.device("cuda")
    heads = 12
    num_householder = 3
    max_seqs = 4
    max_tokens = max_seqs * max_width
    max_slots = max_seqs + 4

    caps = gdp_decode.Caps(
        device=device,
        heads=heads,
        num_householder=num_householder,
        max_seqs=max_seqs,
        max_tokens=max_tokens,
        max_width=max_width,
        max_state_slots=max_slots,
        qk_l2norm=True,
        fused_gate=True,
        recover_speculative_state=recover_speculative_state,
        null_state_index=-1,
    )
    is_sm121 = torch.cuda.get_device_capability(device) == (12, 1)
    override = (
        None
        if is_sm121
        else DECODE_TUNING.default_config(
            _decode_query(
                heads=heads,
                num_householder=num_householder,
                max_seqs=max_seqs,
                max_width=max_width,
                recover_speculative_state=recover_speculative_state,
            ),
            _SM121,
        )
    )

    gen = torch.Generator(device=device).manual_seed(3030 + max_width)
    q = (
        torch.randn(
            (max_tokens, heads, 128), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.3
    )
    k = (
        torch.randn(
            (max_tokens, heads, num_householder, 128),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.3
    )
    v = (
        torch.randn(
            (max_tokens, heads, num_householder, 64),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.3
    )
    a = (
        torch.randn(
            (max_tokens, heads), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.35
    )
    b = (
        torch.randn(
            (max_tokens, heads, num_householder),
            dtype=torch.bfloat16,
            device=device,
            generator=gen,
        )
        * 0.35
    )
    A_log = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.25
    )
    dt_bias = (
        torch.randn((heads,), dtype=torch.float32, device=device, generator=gen) * 0.25
    )
    state_init = (
        torch.randn(
            (max_slots, heads, 64, 128),
            dtype=torch.float32,
            device=device,
            generator=gen,
        )
        * 0.15
    )
    state = state_init.clone()
    output = torch.full(
        (max_tokens, heads, 64), float("nan"), dtype=torch.bfloat16, device=device
    )

    query_start_loc = torch.arange(
        0, max_tokens + 1, max_width, dtype=torch.int32, device=device
    )
    state_indices = torch.tensor([0, 1, -1, 3], dtype=torch.int32, device=device)
    num_seqs = torch.tensor([max_seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([max_tokens], dtype=torch.int32, device=device)

    tensors: dict[str, torch.Tensor] = {
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "recurrent_state": state,
        "output": output,
        "query_start_loc": query_start_loc,
        "state_indices": state_indices,
        "num_seqs": num_seqs,
        "num_tokens": num_tokens,
    }
    if recover_speculative_state:
        tensors["delta_cache"] = torch.full(
            (max_seqs, heads, max_width, num_householder, 64),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        tensors["k_cache"] = torch.full(
            (max_seqs, heads, max_width, num_householder, 128),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        tensors["decay_cache"] = torch.full(
            (max_seqs, heads, max_width),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )

    inv = gdp_decode.invocation_from_tensors(**tensors)
    decl = gdp_decode.plan(caps, invocation=inv, override=override)

    def prepare_call(prepared_state):
        (spec,) = prepared_state.layout.scratch_specs()
        tensors["scratch"] = torch.empty(
            spec.shape, dtype=spec.dtype, device=spec.device
        )
        binding = prepared_state.bind(**tensors)
        return PreparedCall(
            run=lambda: prepared_state.run(binding),
            restore=lambda: state.copy_(state_init),
        )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        req = decl.request(
            name=f"gdp_dec_sm121_w{max_width}", prepare_call=prepare_call
        )
        with session.prepare((req,)):
            binding = gdp_decode.bind(decl, **tensors)
            assert binding._state.config.block_v == 32

            # Capture decode/verify graph.
            state.copy_(state_init)
            output.fill_(float("nan"))
            gdp_decode.run(binding)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            state.copy_(state_init)
            output.fill_(float("nan"))
            with torch.cuda.graph(graph):
                gdp_decode.run(binding)
            torch.cuda.synchronize()

            # Mutate live metadata: ragged widths (including 0), active seqs=3, null slot at seq 1.
            widths = [max_width, 3, 0, max_width - 1]
            cu = [0]
            for width in widths:
                cu.append(cu[-1] + width)
            query_start_loc.copy_(torch.tensor(cu, dtype=torch.int32, device=device))
            state_indices.copy_(
                torch.tensor([2, -1, 4, 5], dtype=torch.int32, device=device)
            )
            num_seqs.fill_(4)
            num_tokens.fill_(cu[-1])
            state.copy_(state_init)
            output.fill_(float("nan"))
            if recover_speculative_state:
                tensors["delta_cache"].fill_(float("nan"))
                tensors["k_cache"].fill_(float("nan"))
                tensors["decay_cache"].fill_(float("nan"))

            ref_out, ref_state = _fp64_gdp_reference_packed(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                query_start_loc,
                state_indices,
                state_indices,
                4,
                null_state_index=-1,
                skip_null_init=True,
            )

            gc.collect()
            torch.cuda.synchronize()
            alloc_before = torch.cuda.memory_stats(device).get(
                "allocation.all.current", 0
            )
            graph.replay()
            torch.cuda.synchronize()
            alloc_after = torch.cuda.memory_stats(device).get(
                "allocation.all.current", 0
            )
            assert alloc_after == alloc_before

            # Real rows match FP64 reference; null slot output rows are zeroed.
            live_toks = cu[-1]
            assert torch.isfinite(output[:live_toks]).all()
            torch.testing.assert_close(
                output[:live_toks], ref_out[:live_toks], rtol=1e-2, atol=2e-3
            )
            null_start, null_end = cu[1], cu[2]
            assert torch.equal(
                output[null_start:null_end],
                torch.zeros_like(output[null_start:null_end]),
            )

            if not recover_speculative_state:
                torch.testing.assert_close(state, ref_state, rtol=1e-5, atol=1e-5)
            else:
                # Verification leaves committed states untouched.
                assert torch.equal(state, state_init)

                # Commit accepted prefix via CUDA graph and verify parity against FP64 reference.
                accepted = torch.tensor(
                    [max_width - 2, 2, 0, max_width - 1],
                    dtype=torch.int32,
                    device=device,
                )
                final_slots = torch.tensor(
                    [6, -1, 7, 5], dtype=torch.int32, device=device
                )
                c_binding = gdp_decode.bind_commit(
                    decl,
                    scratch=tensors["scratch"],
                    recurrent_state=state,
                    delta_cache=tensors["delta_cache"],
                    k_cache=tensors["k_cache"],
                    decay_cache=tensors["decay_cache"],
                    source_state_indices=state_indices,
                    final_state_indices=final_slots,
                    accepted_lens=accepted,
                    num_seqs=num_seqs,
                )
                commit_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(commit_graph):
                    gdp_decode.run_commit(c_binding)
                torch.cuda.synchronize()

                state.copy_(state_init)
                commit_graph.replay()
                torch.cuda.synchronize()

                # Build FP64 reference over accepted prefixes only.
                acc_state = state_init.double().clone()
                for seq_idx in range(4):
                    src_slot = int(state_indices[seq_idx].item())
                    dst_slot = int(final_slots[seq_idx].item())
                    acc_len = int(accepted[seq_idx].item())
                    if src_slot < 0 or dst_slot < 0:
                        continue
                    s0 = cu[seq_idx]
                    s1 = s0 + min(acc_len, cu[seq_idx + 1] - s0)
                    _, one_state = _fp64_gdp_reference_packed(
                        q,
                        k,
                        v,
                        a,
                        b,
                        A_log,
                        dt_bias,
                        state_init,
                        torch.tensor([s0, s1], dtype=torch.int32, device=device),
                        torch.tensor([src_slot], dtype=torch.int32, device=device),
                        torch.tensor([dst_slot], dtype=torch.int32, device=device),
                        1,
                        null_state_index=-1,
                    )
                    acc_state[dst_slot].copy_(one_state[dst_slot].double())
                torch.testing.assert_close(
                    state, acc_state.float(), rtol=1e-5, atol=1e-5
                )
