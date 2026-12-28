# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from b12x import PreparationSession
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention import dsa_indexer
from b12x.attention.dsa_indexer.fp8_prefill_fused import (
    MultiQueryFusedFP8Kernel,
    fp8_prefill_fused_q_tile,
    fp8_prefill_fused_scratch_shapes,
    resolve_fp8_prefill_fused_auto,
    run_fp8_prefill_fused,
)
from b12x.attention.dsa_indexer.paged import index_topk_fp8
from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference
from b12x.attention.dsa_indexer.scratch import (
    B12XIndexerPagedScratchCaps,
    plan_indexer_paged_scratch,
)
from b12x.preparation import PreparedCall
from b12x.testing.reference.helpers import require_b12x


def _make_fp8_case(
    *,
    m: int,
    h: int,
    ctx: int,
    page_size: int = 64,
    w_dtype: torch.dtype = torch.float32,
    extra_row_stride: int = 0,
    positive_offset: int = 0,
    exact_empty_strided: bool = False,
    signed_weights: bool = False,
    invalid_last_page: bool = False,
    all_equal: bool = False,
    causal_offset: int | None = None,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    d = 128
    num_pages_seq = (ctx + page_size - 1) // page_size
    num_cache_pages = num_pages_seq + 8
    q_f32 = torch.randn(m, h, d, device=device, dtype=torch.float32) * 0.5
    if all_equal:
        q_f32.fill_(0.5)
    q_fp8 = q_f32.to(torch.float8_e4m3fn)
    if signed_weights:
        weights = torch.randn(m, h, device=device, dtype=torch.float32).to(w_dtype)
    else:
        weights = (torch.rand(m, h, device=device, dtype=torch.float32) + 0.1).to(
            w_dtype
        )
    if all_equal:
        weights.fill_(1.0)
    row_bytes = page_size * (d + 4)
    if exact_empty_strided:
        k_cache = torch.empty_strided(
            (num_cache_pages, row_bytes),
            (row_bytes + extra_row_stride, 1),
            device=device,
            dtype=torch.uint8,
        )
    elif positive_offset > 0:
        slab = torch.zeros(
            num_cache_pages,
            positive_offset + row_bytes,
            device=device,
            dtype=torch.uint8,
        )
        k_cache = slab[:, positive_offset:]
    else:
        slab = torch.zeros(
            num_cache_pages,
            row_bytes + extra_row_stride,
            device=device,
            dtype=torch.uint8,
        )
        k_cache = slab[:, :row_bytes]
    k_f32 = (
        torch.randn(num_cache_pages, page_size, d, device=device, dtype=torch.float32)
        * 0.5
    )
    if all_equal:
        k_f32.fill_(0.5)
    k_fp8 = k_f32.to(torch.float8_e4m3fn)
    if signed_weights:
        k_scales = torch.randn(
            num_cache_pages, page_size, device=device, dtype=torch.float32
        )
    else:
        k_scales = (
            torch.rand(num_cache_pages, page_size, device=device, dtype=torch.float32)
            + 0.2
        )
    if all_equal:
        k_scales.fill_(1.0)
    k_cache[:, : page_size * d].copy_(
        k_fp8.view(torch.uint8).reshape(num_cache_pages, page_size * d)
    )
    k_cache[:, page_size * d :].copy_(
        k_scales.view(torch.uint8).reshape(num_cache_pages, page_size * 4)
    )
    perm = torch.randperm(num_cache_pages, device=device, dtype=torch.int32)[
        :num_pages_seq
    ]
    if invalid_last_page and num_pages_seq >= 2:
        perm[-1] = -1
    page_table = perm.unsqueeze(0).expand(m, num_pages_seq)
    if causal_offset is None:
        seqlens = torch.arange(
            ctx - m + 1, ctx + 1, device=device, dtype=torch.int32
        ).clamp(min=1, max=ctx)
    else:
        seqlens = torch.arange(
            causal_offset + 1, causal_offset + m + 1, device=device, dtype=torch.int32
        ).clamp(min=1, max=ctx)
    return q_fp8, weights, k_cache, page_table, seqlens


def test_auto_selection_gates_strictly_to_measured_sm121_shapes(monkeypatch) -> None:
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    base = dict(
        num_heads=4,
        head_dim=128,
        page_size=64,
        topk=2048,
        max_q_rows=4096,
        max_width_tokens=65536,
        shared_page_table=True,
        compute_capability=(12, 1),
    )
    # Default route="auto" retains packed_contiguous unless opted in.
    assert resolve_fp8_prefill_fused_auto(**base) is False
    monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "0")
    assert resolve_fp8_prefill_fused_auto(**base) is False

    # Opt-in via B12X_FUSED_FP8_PREFILL=1 enables qualifying SM121 shapes only.
    monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "1")
    assert resolve_fp8_prefill_fused_auto(**base) is True
    assert (
        resolve_fp8_prefill_fused_auto(
            **{**base, "max_q_rows": 512, "max_width_tokens": 32768}
        )
        is True
    )

    # Non-SM121 devices and device-agnostic plans retain packed_contiguous default.
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "compute_capability": (12, 0)})
        is False
    )
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "compute_capability": (10, 3)})
        is False
    )
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "compute_capability": None}) is False
    )

    # Short contexts and small query batches retain packed_contiguous default.
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "max_width_tokens": 24576}) is False
    )
    assert resolve_fp8_prefill_fused_auto(**{**base, "max_width_tokens": 8192}) is False
    assert resolve_fp8_prefill_fused_auto(**{**base, "max_q_rows": 256}) is False

    # Unmeasured head counts, score modes, non-shared page tables, and unaligned
    # operands fall back to packed_contiguous.
    assert resolve_fp8_prefill_fused_auto(**{**base, "num_heads": 8}) is False
    assert resolve_fp8_prefill_fused_auto(**{**base, "score_mode": "msa"}) is False
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "shared_page_table": False}) is False
    )
    assert (
        resolve_fp8_prefill_fused_auto(**{**base, "k_cache_row_stride": 8452}) is False
    )
    assert resolve_fp8_prefill_fused_auto(**{**base, "k_cache_alignment": 4}) is False
    assert resolve_fp8_prefill_fused_auto(**{**base, "q_fp8_alignment": 8}) is False


def test_scratch_plan_explicit_prefill_fused_reduces_workspace_and_validates() -> None:
    packed = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            max_q_rows=4096,
            max_page_table_width=2048,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="packed_contiguous",
        )
    )
    fused = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            max_q_rows=4096,
            max_page_table_width=2048,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="prefill_fused",
        )
    )
    assert packed.layout.route == "packed_contiguous"
    assert fused.layout.route == "prefill_fused"
    assert packed.layout.nbytes > 700_000_000
    assert fused.layout.nbytes < 30_000_000

    # Device-agnostic auto retains packed_contiguous.
    cpu_auto = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device="cpu",
            max_q_rows=4096,
            max_page_table_width=2048,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="auto",
        )
    )
    assert cpu_auto.layout.route == "packed_contiguous"

    # Reject decode, prefill with shared_page_table=False, and unaligned strides/pointers.
    for bad_caps in (
        dict(mode="decode", shared_page_table=False),
        dict(mode="prefill", shared_page_table=False),
        dict(mode="prefill", shared_page_table=True, score_mode="msa"),
        dict(mode="prefill", shared_page_table=True, index_k_cache_row_stride=8452),
        dict(mode="prefill", shared_page_table=True, index_k_cache_alignment=4),
        dict(mode="prefill", shared_page_table=True, q_fp8_alignment=8),
    ):
        with pytest.raises(ValueError, match="prefill_fused"):
            plan_indexer_paged_scratch(
                B12XIndexerPagedScratchCaps(
                    device="cpu",
                    max_q_rows=64,
                    max_page_table_width=64,
                    topk=512,
                    page_size=64,
                    num_q_heads=4,
                    route="prefill_fused",
                    **bad_caps,
                )
            )
    with pytest.raises(ValueError, match="q_tile must be in"):
        MultiQueryFusedFP8Kernel(
            num_heads=4,
            topk=512,
            q_tile=24,
            carry_cap=1536,
            output_physical_slots=False,
            write_scores=False,
            weights_bf16=False,
        )
    with pytest.raises(ValueError, match="exceeds shared memory budget"):
        MultiQueryFusedFP8Kernel(
            num_heads=8,
            topk=512,
            q_tile=32,
            carry_cap=1536,
            output_physical_slots=False,
            write_scores=False,
            weights_bf16=False,
        )
    with pytest.raises(ValueError, match="exceeds in-stage radix capacity"):
        MultiQueryFusedFP8Kernel(
            num_heads=4,
            topk=2048,
            q_tile=16,
            carry_cap=4608,
            output_physical_slots=False,
            write_scores=False,
            weights_bf16=False,
        )
    with pytest.raises(ValueError, match="MXFP4 route must be auto or paged_fused"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            mode="prefill",
            page_size=64,
            cache_format="mxfp4",
            route="prefill_fused",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "case",
    [
        dict(name="h4_small", m=33, h=4, ctx=300, topk=128),
        dict(name="h4_4k_topk2048", m=64, h=4, ctx=4096, topk=2048),
        dict(name="m1_single_query", m=1, h=4, ctx=5000, topk=2048),
        dict(name="h8_multihead", m=37, h=8, ctx=4096, topk=512),
        dict(
            name="bf16_weights", m=32, h=4, ctx=3000, topk=512, w_dtype=torch.bfloat16
        ),
        dict(name="strided_cache", m=32, h=4, ctx=3000, topk=512, extra_row_stride=512),
        dict(
            name="positive_offset_strided_cache",
            m=32,
            h=4,
            ctx=3000,
            topk=512,
            positive_offset=512,
        ),
        dict(
            name="exact_empty_strided_cache",
            m=32,
            h=4,
            ctx=3000,
            topk=512,
            extra_row_stride=512,
            exact_empty_strided=True,
        ),
        dict(
            name="signed_weights_and_scales",
            m=32,
            h=4,
            ctx=3000,
            topk=512,
            signed_weights=True,
        ),
        dict(
            name="invalid_page", m=32, h=4, ctx=3000, topk=512, invalid_last_page=True
        ),
        dict(name="all_equal_ties", m=32, h=4, ctx=3000, topk=512, all_equal=True),
        dict(name="physical_slots", m=32, h=4, ctx=3000, topk=512, physical=True),
        dict(name="no_out_scores", m=32, h=4, ctx=3000, topk=512, write_scores=False),
        dict(name="active_width", m=32, h=4, ctx=4096, topk=512, active_width=1280),
        dict(name="ctx_lt_topk", m=16, h=4, ctx=170, topk=2048, causal_offset=0),
        dict(name="multi_trim_16k", m=64, h=4, ctx=16384, topk=2048),
    ],
    ids=lambda c: c["name"],
)
def test_fp8_prefill_fused_exact_reference_parity(case) -> None:
    m = case["m"]
    h = case["h"]
    ctx = case["ctx"]
    topk = case["topk"]
    w_dtype = case.get("w_dtype", torch.float32)
    extra_row_stride = case.get("extra_row_stride", 0)
    positive_offset = case.get("positive_offset", 0)
    exact_empty_strided = case.get("exact_empty_strided", False)
    signed_weights = case.get("signed_weights", False)
    invalid_last_page = case.get("invalid_last_page", False)
    all_equal = case.get("all_equal", False)
    physical = case.get("physical", False)
    write_scores = case.get("write_scores", True)
    active_width = case.get("active_width", None)
    causal_offset = case.get("causal_offset", None)

    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m,
        h=h,
        ctx=ctx,
        w_dtype=w_dtype,
        extra_row_stride=extra_row_stride,
        positive_offset=positive_offset,
        exact_empty_strided=exact_empty_strided,
        signed_weights=signed_weights,
        invalid_last_page=invalid_last_page,
        all_equal=all_equal,
        causal_offset=causal_offset,
    )
    device = q_fp8.device
    out_idx = torch.full((m, topk), -999, device=device, dtype=torch.int32)
    out_scores = (
        torch.full((m, topk), float("nan"), device=device, dtype=torch.float32)
        if write_scores
        else None
    )
    carry_shape = fp8_prefill_fused_scratch_shapes(
        max_q_rows=m, num_heads=h, topk=topk, device=device
    )
    carry = torch.full(carry_shape, -1, device=device, dtype=torch.int64)
    aw_t = (
        torch.tensor([active_width], device=device, dtype=torch.int32)
        if active_width is not None
        else None
    )
    run_fp8_prefill_fused(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table,
        seqlens=seqlens,
        carry_pairs=carry,
        out_indices=out_idx,
        out_scores=out_scores,
        active_width=aw_t,
        output_physical_slots=physical,
    )
    torch.cuda.synchronize()

    eff_ctx = min(ctx, active_width) if active_width is not None else ctx
    eff_seqlens = seqlens.clamp(max=eff_ctx)
    ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=weights.to(torch.float32),
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(m, device=device, dtype=torch.int32),
        seqlens_per_query=eff_seqlens,
        page_size=64,
    )
    ref_k = min(topk, ref_logits.shape[1])
    ref_vals, _ = torch.topk(ref_logits, k=ref_k, dim=1, largest=True, sorted=True)

    phys_to_log: dict[int, int] = {}
    if physical:
        pt0 = page_table[0]
        for p_i in range(pt0.shape[0]):
            pid = int(pt0[p_i].item())
            if pid >= 0:
                for off in range(64):
                    phys_to_log[pid * 64 + off] = p_i * 64 + off

    for r in range(m):
        n_valid = int((ref_vals[r] > -1e30).sum().item())
        got_i = out_idx[r]
        assert (got_i[n_valid:] == -1).all()
        if write_scores:
            assert torch.isneginf(out_scores[r, n_valid:]).all()
        got_valid_i = got_i[:n_valid]
        assert (got_valid_i >= 0).all()
        assert got_valid_i.unique().numel() == n_valid
        if physical:
            got_log = torch.tensor(
                [phys_to_log[int(x.item())] for x in got_valid_i],
                device=device,
                dtype=torch.long,
            )
        else:
            got_log = got_valid_i.long()
        got_ref_scores = ref_logits[r, got_log]
        assert (got_ref_scores > -1e30).all()
        got_sorted, _ = torch.sort(got_ref_scores, descending=True)
        exp_sorted = ref_vals[r, :n_valid]
        if n_valid > 0:
            assert (got_sorted - exp_sorted).abs().max().item() <= 1e-3
            if write_scores:
                assert (
                    out_scores[r, :n_valid] - got_ref_scores
                ).abs().max().item() <= 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("ctx", [32768, 65536])
def test_fp8_prefill_fused_matches_packed_contiguous_long_context(ctx: int) -> None:
    device = torch.device("cuda")
    m, h, topk, page_size = 512, 4, 2048, 64
    num_pages = ctx // page_size
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=ctx, page_size=page_size, seed=123
    )
    out_packed = torch.empty(m, topk, device=device, dtype=torch.int32)
    out_fused = torch.empty(m, topk, device=device, dtype=torch.int32)

    packed_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            max_q_rows=m,
            max_page_table_width=num_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            num_q_heads=h,
            route="packed_contiguous",
            shared_page_table=True,
        )
    )
    fused_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            max_q_rows=m,
            max_page_table_width=num_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            num_q_heads=h,
            route="prefill_fused",
            shared_page_table=True,
        )
    )
    packed_buf = [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in packed_plan.scratch_specs()
    ]
    fused_buf = [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in fused_plan.scratch_specs()
    ]
    packed_binding = packed_plan.bind(
        scratch=packed_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
    )
    fused_binding = fused_plan.bind(
        scratch=fused_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
    )
    index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        binding=packed_binding,
        out_indices=out_packed,
    )
    index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        binding=fused_binding,
        out_indices=out_fused,
    )
    torch.cuda.synchronize()

    for r in range(0, m, 32):
        s_packed = set(out_packed[r].tolist())
        s_fused = set(out_fused[r].tolist())
        assert len(s_fused) == topk
        assert len(s_packed & s_fused) / topk >= 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_prefill_fused_preparation_session_and_cudagraph_replay() -> None:
    device = torch.device("cuda")
    m, h, d, topk, page_size = 512, 4, 128, 2048, 64
    max_pages = 512
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m,
        h=h,
        ctx=max_pages * page_size,
        page_size=page_size,
        positive_offset=512,
        seed=77,
    )
    perm_storage = page_table[0].clone()
    page_table = perm_storage.unsqueeze(0).expand(m, max_pages)
    seqlens.copy_(torch.arange(4096 - m + 1, 4097, device=device, dtype=torch.int32))
    active_width = torch.tensor([4096], device=device, dtype=torch.int32)
    out_idx = torch.empty(m, topk, device=device, dtype=torch.int32)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=h,
        max_q_rows=m,
        max_page_table_width=max_pages,
        topk=topk,
        mode="prefill",
        page_size=page_size,
        cache_format="fp8",
        route="prefill_fused",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    holder: dict[str, object] = {}

    def _prep(state):
        holder["state"] = state
        return PreparedCall(run=lambda: None, owners=(state,))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare([plan.request(name="fp8_prefill_fused", prepare_call=_prep)])

    state = holder["state"]
    assert state.layout.layout.route == "prefill_fused"
    assert "prefill_fused" in state.launchers
    (spec,) = plan.scratch_specs()
    scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    public_binding = dsa_indexer.bind(
        plan,
        scratch=scratch_buf,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )

    with kernel_resolution_guard("frozen"):
        dsa_indexer.run(public_binding)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("frozen"), torch.cuda.graph(graph):
        dsa_indexer.run(public_binding)
    torch.cuda.synchronize()

    def _verify_sample(sample_rows: list[int]) -> None:
        eff_sl = seqlens.clamp(max=int(active_width.item()))
        ref = paged_decode_logits_reference(
            q_fp8=q_fp8[sample_rows],
            weights=weights[sample_rows],
            index_k_cache=k_cache,
            real_page_table=page_table[:1].contiguous(),
            query_row_to_batch=torch.zeros(
                len(sample_rows), device=device, dtype=torch.int32
            ),
            seqlens_per_query=eff_sl[sample_rows],
            page_size=page_size,
        )
        ref_v, _ = torch.topk(ref, k=topk, dim=1, largest=True, sorted=True)
        for i, r in enumerate(sample_rows):
            got = out_idx[r]
            assert got.unique().numel() == topk
            got_s, _ = torch.sort(ref[i, got.long()], descending=True)
            assert (got_s - ref_v[i]).abs().max().item() <= 1e-3

    # Replay 1 with poisoned scratch.
    out_idx.fill_(-999)
    scratch_buf.fill_(0xFF)
    with kernel_resolution_guard("frozen"):
        graph.replay()
    torch.cuda.synchronize()
    _verify_sample([0, 17, 255, 511])

    # Replay 2 with live-mutated inputs and expanded active_width.
    q_fp8.copy_((torch.randn(m, h, d, device=device) * 0.7).to(torch.float8_e4m3fn))
    weights.copy_(torch.rand(m, h, device=device, dtype=torch.float32) + 0.5)
    perm_storage.copy_(
        torch.randperm(k_cache.shape[0], device=device, dtype=torch.int32)[:max_pages]
    )
    seqlens.copy_(torch.arange(9000 - m + 1, 9001, device=device, dtype=torch.int32))
    active_width.fill_(8192)
    out_idx.fill_(-999)
    with kernel_resolution_guard("frozen"):
        graph.replay()
    torch.cuda.synchronize()
    _verify_sample([0, 31, 300, 511])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_prefill_fused_empty_batch_and_alignment_guards() -> None:
    device = torch.device("cuda")
    row_bytes = 64 * (128 + 4)
    q_empty = torch.empty((0, 4, 128), device=device, dtype=torch.float8_e4m3fn)
    w_empty = torch.empty((0, 4), device=device, dtype=torch.float32)
    k_cache = torch.zeros((4, row_bytes), device=device, dtype=torch.uint8)
    pt_empty = torch.empty((0, 4), device=device, dtype=torch.int32)
    sl_empty = torch.empty((0,), device=device, dtype=torch.int32)
    carry = torch.zeros((1, 16, 1536), device=device, dtype=torch.int64)
    out_empty = torch.empty((0, 512), device=device, dtype=torch.int32)
    got_idx, got_scores = run_fp8_prefill_fused(
        q_fp8=q_empty,
        weights=w_empty,
        index_k_cache=k_cache,
        real_page_table=pt_empty,
        seqlens=sl_empty,
        carry_pairs=carry,
        out_indices=out_empty,
    )
    assert got_idx is out_empty
    assert got_scores is None

    # Validate 16-byte stride and pointer alignment checks.
    q = torch.zeros((16, 4, 128), device=device, dtype=torch.float8_e4m3fn)
    w = torch.ones((16, 4), device=device, dtype=torch.float32)
    pt = torch.zeros((16, 4), device=device, dtype=torch.int32)
    sl = torch.full((16,), 64, device=device, dtype=torch.int32)
    out = torch.empty((16, 512), device=device, dtype=torch.int32)

    bad_stride_k = torch.empty_strided(
        (4, row_bytes), (row_bytes + 4, 1), device=device, dtype=torch.uint8
    )
    with pytest.raises(ValueError, match="16-byte-aligned index_k_cache row stride"):
        run_fp8_prefill_fused(
            q_fp8=q,
            weights=w,
            index_k_cache=bad_stride_k,
            real_page_table=pt,
            seqlens=sl,
            carry_pairs=carry,
            out_indices=out,
        )

    unaligned_k_buf = torch.zeros(4 * row_bytes + 16, device=device, dtype=torch.uint8)
    unaligned_k = unaligned_k_buf[4 : 4 + 4 * row_bytes].view(4, row_bytes)
    with pytest.raises(ValueError, match="16-byte-aligned index_k_cache storage"):
        run_fp8_prefill_fused(
            q_fp8=q,
            weights=w,
            index_k_cache=unaligned_k,
            real_page_table=pt,
            seqlens=sl,
            carry_pairs=carry,
            out_indices=out,
        )

    unaligned_q_buf = torch.zeros(16 * 4 * 128 + 16, device=device, dtype=torch.uint8)
    unaligned_q = (
        unaligned_q_buf[4 : 4 + 16 * 4 * 128].view(torch.float8_e4m3fn).view(16, 4, 128)
    )
    with pytest.raises(ValueError, match="16-byte-aligned q_fp8 storage"):
        run_fp8_prefill_fused(
            q_fp8=unaligned_q,
            weights=w,
            index_k_cache=k_cache,
            real_page_table=pt,
            seqlens=sl,
            carry_pairs=carry,
            out_indices=out,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("prepared_scores", "prepared_w_dtype"),
    [
        (True, torch.float32),
        (False, torch.bfloat16),
    ],
)
def test_fp8_prefill_fused_prepared_abi_mismatch_and_contiguity_guards(
    prepared_scores: bool,
    prepared_w_dtype: torch.dtype,
) -> None:
    device = torch.device("cuda")
    m, h, page_size, topk = 32, 4, 64, 512
    max_pages = 32
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m,
        h=h,
        ctx=max_pages * page_size,
        w_dtype=prepared_w_dtype,
        extra_row_stride=256,
        exact_empty_strided=True,
        seed=7,
    )
    out_idx = torch.full((m, topk), -777, device=device, dtype=torch.int32)
    out_scores = torch.empty((m, topk), device=device, dtype=torch.float32)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=h,
        max_q_rows=m,
        max_page_table_width=max_pages,
        topk=topk,
        mode="prefill",
        page_size=page_size,
        cache_format="fp8",
        route="prefill_fused",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=None,
        output_indices=out_idx,
        output_scores=out_scores if prepared_scores else None,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    holder: dict[str, object] = {}

    def _prep(state):
        holder["state"] = state
        return PreparedCall(run=lambda: None, owners=(state,))

    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare([plan.request(name="fp8_abi_guard", prepare_call=_prep)])

    (spec,) = plan.scratch_specs()
    scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    wrong_scores = None if prepared_scores else out_scores
    wrong_w_dtype = (
        torch.bfloat16 if prepared_w_dtype == torch.float32 else torch.float32
    )
    wrong_weights = weights.to(wrong_w_dtype)

    # Public dsa_indexer.bind rejects output_scores presence and weight dtype mismatches.
    with pytest.raises(ValueError, match="output_scores presence"):
        dsa_indexer.bind(
            plan,
            scratch=scratch_buf,
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=seqlens,
            output_indices=out_idx,
            output_scores=wrong_scores,
        )
    with pytest.raises(ValueError, match="query_weights dtype"):
        dsa_indexer.bind(
            plan,
            scratch=scratch_buf,
            q_fp8=q_fp8,
            query_weights=wrong_weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=seqlens,
            output_indices=out_idx,
            output_scores=out_scores if prepared_scores else None,
        )

    # Direct state.run also rejects ABI mismatches before touching out_indices.
    state = holder["state"]
    raw_binding = state.bind(
        scratch=scratch_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
        _initialize=False,
    )
    out_idx.fill_(-777)
    with pytest.raises(ValueError, match="output_scores presence"):
        state.run(
            raw_binding,
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=k_cache,
            output_indices=out_idx,
            output_scores=wrong_scores,
        )
    assert bool((out_idx == -777).all())

    with pytest.raises(ValueError, match="query_weights dtype"):
        state.run(
            raw_binding,
            q_fp8=q_fp8,
            query_weights=wrong_weights,
            index_k_cache=k_cache,
            output_indices=out_idx,
            output_scores=out_scores if prepared_scores else None,
        )
    assert bool((out_idx == -777).all())

    # Prepared replay rejects non-contiguous weights and non-unit inner stride page tables.
    non_contig_w = torch.empty((m, h * 2), device=device, dtype=prepared_w_dtype)[
        :, ::2
    ]
    with pytest.raises(ValueError, match="contiguous weights"):
        state.run(
            raw_binding,
            q_fp8=q_fp8,
            query_weights=non_contig_w,
            index_k_cache=k_cache,
            output_indices=out_idx,
            output_scores=out_scores if prepared_scores else None,
        )
    strided_pt = torch.zeros((m, max_pages * 2), device=device, dtype=torch.int32)[
        :, ::2
    ]
    carry_pairs = raw_binding.scratch.get_prefill_fused_carry_scratch()
    with pytest.raises(ValueError, match="unit inner stride on real_page_table"):
        run_fp8_prefill_fused(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=k_cache,
            real_page_table=strided_pt,
            seqlens=seqlens,
            carry_pairs=carry_pairs,
            out_indices=out_idx,
            out_scores=out_scores if prepared_scores else None,
            topk=topk,
            launcher=state.launchers["prefill_fused"],
        )


def test_public_plan_validates_prefill_fused_alignment_and_auto_opt_in(
    monkeypatch,
) -> None:
    row_bytes = 64 * (128 + 4)
    caps_explicit = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=4,
        max_q_rows=64,
        max_page_table_width=64,
        topk=512,
        mode="prefill",
        page_size=64,
        cache_format="fp8",
        route="prefill_fused",
    )
    base_inputs = dict(
        q_fp8=torch.empty((64, 4, 128), dtype=torch.float8_e4m3fn),
        query_weights=torch.empty((64, 4), dtype=torch.float32),
        index_k_cache=torch.empty((8, row_bytes), dtype=torch.uint8),
        page_table=torch.zeros((64, 64), dtype=torch.int32),
        cache_lengths=torch.full((64,), 64, dtype=torch.int32),
        active_width=None,
        output_indices=torch.empty((64, 512), dtype=torch.int32),
        output_scores=None,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING

    # 4-byte-strided index_k_cache fails explicit prefill_fused validation.
    bad_stride_inputs = {
        **base_inputs,
        "index_k_cache": torch.empty_strided(
            (8, row_bytes), (row_bytes + 4, 1), dtype=torch.uint8
        ),
    }
    bad_plan = dsa_indexer.plan(
        caps_explicit,
        invocation=dsa_indexer.invocation_from_tensors(
            caps_explicit, **bad_stride_inputs
        ),
    )
    with pytest.raises(ValueError, match="prefill_fused"):
        TUNING.validate_query(bad_plan.query, None)

    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1):
        device = torch.device("cuda")
        auto_caps = dict(
            device=device,
            max_q_rows=512,
            max_page_table_width=512,
            topk=2048,
            mode="prefill",
            page_size=64,
            num_q_heads=4,
            shared_page_table=True,
            route="auto",
        )
        monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
        assert (
            plan_indexer_paged_scratch(
                B12XIndexerPagedScratchCaps(**auto_caps)
            ).layout.route
            == "packed_contiguous"
        )
        monkeypatch.setenv("B12X_FUSED_FP8_PREFILL", "1")
        assert (
            plan_indexer_paged_scratch(
                B12XIndexerPagedScratchCaps(**auto_caps)
            ).layout.route
            == "prefill_fused"
        )
        assert (
            plan_indexer_paged_scratch(
                B12XIndexerPagedScratchCaps(
                    **auto_caps, index_k_cache_row_stride=row_bytes + 4
                )
            ).layout.route
            == "packed_contiguous"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_prefill_fused_large_cache_over_2gib_parity() -> None:
    """Verify >2 GiB index_k_cache avoids Int32 memref shape overflow and addresses pages above 2^31 bytes."""
    device = torch.device("cuda")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 3 * (1 << 30):
        pytest.skip("requires at least 3 GiB free GPU memory")

    page_size = 64
    d = 128
    row_bytes = page_size * (d + 4)  # 8,448 bytes per page
    num_cache_pages = 260_000  # 2,196,480,000 bytes (> 2^31)
    assert num_cache_pages * row_bytes > (1 << 31)

    # Physical pages spanning below, across (page 254200), and strictly above 2^31 bytes.
    phys_pages = [
        0,
        7,
        128,
        4096,
        65535,
        131071,
        200000,
        254199,
        254200,
        254201,
        254205,
        255000,
        257777,
        259000,
        259998,
        259999,
    ]
    assert phys_pages[7] * row_bytes + row_bytes <= (1 << 31)
    assert phys_pages[8] * row_bytes < (1 << 31) < (phys_pages[8] + 1) * row_bytes
    assert phys_pages[9] * row_bytes >= (1 << 31)

    num_seq_pages = len(phys_pages)
    ctx = num_seq_pages * page_size
    m, h, topk = 64, 4, 256

    torch.manual_seed(2026)
    k_cache = torch.empty(
        (num_cache_pages, row_bytes), device=device, dtype=torch.uint8
    )
    try:
        q_fp8 = (torch.randn(m, h, d, device=device, dtype=torch.float32) * 0.5).to(
            torch.float8_e4m3fn
        )
        weights = torch.rand(m, h, device=device, dtype=torch.float32) + 0.1
        ref_k_cache = torch.empty(
            (num_seq_pages, row_bytes), device=device, dtype=torch.uint8
        )
        k_fp8 = (
            torch.randn(num_seq_pages, page_size, d, device=device, dtype=torch.float32)
            * 0.5
        ).to(torch.float8_e4m3fn)
        k_scales = (
            torch.rand(num_seq_pages, page_size, device=device, dtype=torch.float32)
            + 0.2
        )
        ref_k_cache[:, : page_size * d].copy_(
            k_fp8.view(torch.uint8).reshape(num_seq_pages, page_size * d)
        )
        ref_k_cache[:, page_size * d :].copy_(
            k_scales.view(torch.uint8).reshape(num_seq_pages, page_size * 4)
        )

        # Populate active physical pages in the >2 GiB cache slab.
        for log_p, phys_p in enumerate(phys_pages):
            k_cache[phys_p].copy_(ref_k_cache[log_p])

        phys_pt0 = torch.tensor(phys_pages, device=device, dtype=torch.int32)
        page_table = phys_pt0.unsqueeze(0).expand(m, num_seq_pages)
        ref_pt0 = torch.arange(
            num_seq_pages, device=device, dtype=torch.int32
        ).unsqueeze(0)
        seqlens = torch.arange(ctx - m + 1, ctx + 1, device=device, dtype=torch.int32)

        ref_logits = paged_decode_logits_reference(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=ref_k_cache,
            real_page_table=ref_pt0,
            query_row_to_batch=torch.zeros(m, device=device, dtype=torch.int32),
            seqlens_per_query=seqlens,
            page_size=page_size,
        )
        ref_vals, _ = torch.topk(ref_logits, k=topk, dim=1, largest=True, sorted=True)

        phys_to_log = {
            phys_p * page_size + off: log_p * page_size + off
            for log_p, phys_p in enumerate(phys_pages)
            for off in range(page_size)
        }

        carry_shape = fp8_prefill_fused_scratch_shapes(
            max_q_rows=m, num_heads=h, topk=topk, device=device
        )
        carry = torch.full(carry_shape, -1, device=device, dtype=torch.int64)

        def _assert_matches(
            got_idx: torch.Tensor,
            got_scores: torch.Tensor | None,
            *,
            physical: bool,
        ) -> None:
            for r in range(m):
                row_i = got_idx[r]
                assert (row_i >= 0).all()
                assert row_i.unique().numel() == topk
                if physical:
                    got_log = torch.tensor(
                        [phys_to_log[int(x.item())] for x in row_i],
                        device=device,
                        dtype=torch.long,
                    )
                else:
                    got_log = row_i.long()
                got_ref_scores = ref_logits[r, got_log]
                assert (got_ref_scores > -1e30).all()
                got_sorted, _ = torch.sort(got_ref_scores, descending=True)
                assert (got_sorted - ref_vals[r]).abs().max().item() <= 1e-3
                if got_scores is not None:
                    assert (got_scores[r] - got_ref_scores).abs().max().item() <= 1e-3
            if physical:
                assert bool((got_idx < (phys_pages[7] + 1) * page_size).any())
                assert bool((got_idx >= phys_pages[9] * page_size).any())
            else:
                assert bool((got_idx < 8 * page_size).any())
                assert bool((got_idx >= 9 * page_size).any())

        # 1. Direct launch: logical and physical output index spaces.
        for physical in (False, True):
            out_idx = torch.full((m, topk), -777, device=device, dtype=torch.int32)
            out_scores = torch.full(
                (m, topk), float("nan"), device=device, dtype=torch.float32
            )
            run_fp8_prefill_fused(
                q_fp8=q_fp8,
                weights=weights,
                index_k_cache=k_cache,
                real_page_table=page_table,
                seqlens=seqlens,
                carry_pairs=carry,
                out_indices=out_idx,
                out_scores=out_scores,
                output_physical_slots=physical,
            )
            torch.cuda.synchronize()
            _assert_matches(out_idx, out_scores, physical=physical)

        # 2. Prepared replay via PreparationSession + dsa_indexer (exercises run_compiled).
        caps = dsa_indexer.Caps(
            device=device,
            num_q_heads=h,
            max_q_rows=m,
            max_page_table_width=num_seq_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            cache_format="fp8",
            route="prefill_fused",
        )
        out_prep_idx = torch.full((m, topk), -777, device=device, dtype=torch.int32)
        out_prep_scores = torch.full(
            (m, topk), float("nan"), device=device, dtype=torch.float32
        )
        inv = dsa_indexer.invocation_from_tensors(
            caps,
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=seqlens,
            active_width=None,
            output_indices=out_prep_idx,
            output_scores=out_prep_scores,
        )
        plan = dsa_indexer.plan(caps, invocation=inv)
        holder: dict[str, object] = {}

        def _prep(state):
            holder["state"] = state
            return PreparedCall(run=lambda: None, owners=(state,))

        with PreparationSession(
            device=device, autotune=False, compile_workers=1
        ) as session:
            session.prepare(
                [plan.request(name="fp8_prefill_fused_over_2gib", prepare_call=_prep)]
            )

        state = holder["state"]
        assert state.layout.layout.route == "prefill_fused"
        assert "prefill_fused" in state.launchers
        (spec,) = plan.scratch_specs()
        scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        public_binding = dsa_indexer.bind(
            plan,
            scratch=scratch_buf,
            q_fp8=q_fp8,
            query_weights=weights,
            index_k_cache=k_cache,
            page_table=page_table,
            cache_lengths=seqlens,
            active_width=None,
            output_indices=out_prep_idx,
            output_scores=out_prep_scores,
        )
        with kernel_resolution_guard("frozen"):
            dsa_indexer.run(public_binding)
        torch.cuda.synchronize()
        _assert_matches(out_prep_idx, out_prep_scores, physical=False)
    finally:
        del k_cache
        torch.cuda.empty_cache()


def test_fp8_prefill_fused_q_tile_wave_and_l2_selection_cpu() -> None:
    # Default call without device/SM geometry keeps q_tile=16.
    assert fp8_prefill_fused_q_tile(4) == 16
    assert fp8_prefill_fused_q_tile(14) == 16

    l2_96mib = 96 * 1024 * 1024
    l2_192mib = 192 * 1024 * 1024
    l2_24mib = 24 * 1024 * 1024

    # 110-SM and 102-SM (Green Context) 96 MiB L2 (72 MiB carry budget):
    # q=256..1024 fit in 1 wave at q_tile=16; q=2048 promotes to q_tile=32 (1 wave, 64 MiB <= 72 MiB);
    # q=4096 stays at q_tile=16 for topk=2048 (55 MiB <= 72 MiB; q_tile=48 would be 132 MiB > 72 MiB),
    # while topk=1024 (carry_cap=2048) promotes q=4096 to q_tile=48 (64.5 MiB <= 72 MiB).
    for sms in (102, 110):
        for rows in (256, 512, 1024):
            assert (
                fp8_prefill_fused_q_tile(
                    4, max_q_rows=rows, num_sms=sms, topk=2048, l2_cache_bytes=l2_96mib
                )
                == 16
            )
        assert (
            fp8_prefill_fused_q_tile(
                4, max_q_rows=2048, num_sms=sms, topk=2048, l2_cache_bytes=l2_96mib
            )
            == 32
        )
        assert (
            fp8_prefill_fused_q_tile(
                4, max_q_rows=4096, num_sms=sms, topk=2048, l2_cache_bytes=l2_96mib
            )
            == 16
        )
        assert (
            fp8_prefill_fused_q_tile(
                4, max_q_rows=4096, num_sms=sms, topk=1024, l2_cache_bytes=l2_96mib
            )
            == 48
        )

    # 170-SM / 188-SM: q=2048 fits in 1 wave at q_tile=16; q=4096 stays at q_tile=16 on 96 MiB L2
    # (q_tile=32 would be 128 MiB > 72 MiB) and promotes to q_tile=32 when L2 fits (192 MiB -> 144 MiB).
    for sms in (170, 188):
        assert (
            fp8_prefill_fused_q_tile(
                4, max_q_rows=2048, num_sms=sms, topk=2048, l2_cache_bytes=l2_96mib
            )
            == 16
        )
        assert (
            fp8_prefill_fused_q_tile(
                4, max_q_rows=4096, num_sms=sms, topk=2048, l2_cache_bytes=l2_96mib
            )
            == 16
        )
        assert (
            fp8_prefill_fused_q_tile(
                4, max_q_rows=4096, num_sms=sms, topk=2048, l2_cache_bytes=l2_192mib
            )
            == 32
        )

    # 48-SM 24 MiB L2 (GB10): keeps q_tile=16 at q=2048/4096 for topk=2048 so carry stays L2-bounded.
    assert (
        fp8_prefill_fused_q_tile(
            4, max_q_rows=2048, num_sms=48, topk=2048, l2_cache_bytes=l2_24mib
        )
        == 16
    )
    assert (
        fp8_prefill_fused_q_tile(
            4, max_q_rows=4096, num_sms=48, topk=2048, l2_cache_bytes=l2_24mib
        )
        == 16
    )
    # 8-head SMEM budget caps q_tile at 16 (32 * 8 * 128 > 28672).
    assert (
        fp8_prefill_fused_q_tile(
            8, max_q_rows=4096, num_sms=110, topk=2048, l2_cache_bytes=l2_96mib
        )
        == 16
    )


def _probe_offline_worker_l2(
    queue,
    compute_capability: tuple[int, int],
    sm_count: int,
    l2_cache_size: int,
    max_q_rows: int,
) -> None:
    import multiprocessing

    from b12x._lib import compile_pool
    from b12x.attention.dsa_indexer.fp8_prefill_fused import (
        _device_l2_cache_bytes,
        fp8_prefill_fused_scratch_shapes,
    )

    activity = multiprocessing.get_context("spawn").Array("q", (0, 0))
    compile_pool._initialize_worker(
        0,
        compute_capability,
        "synthetic-uuid",
        f"synthetic-sm{compute_capability[0]}{compute_capability[1]}",
        sm_count,
        101376,
        102400,
        activity,
        (),
        sm_count,
        l2_cache_size,
    )
    queue.put(
        (
            _device_l2_cache_bytes("cuda:0"),
            fp8_prefill_fused_scratch_shapes(
                max_q_rows=max_q_rows,
                num_heads=4,
                topk=2048,
                device="cuda:0",
                available_sms=sm_count,
            ),
        )
    )


def test_fp8_prefill_fused_offline_compile_pool_l2_agreement_cpu(monkeypatch) -> None:
    """Verify real L2_cache_size plumbing across DetectedDevice, CompilePool, and all SM120 L2 tiers."""
    import multiprocessing
    from types import SimpleNamespace

    from b12x.attention.dsa_indexer.fp8_prefill_fused import (
        _device_l2_cache_bytes,
        fp8_prefill_fused_num_ctas,
    )
    from b12x.preparation import device as device_mod

    def _props(major: int, minor: int, sms: int, l2_bytes: int):
        return SimpleNamespace(
            major=major,
            minor=minor,
            multi_processor_count=sms,
            shared_memory_per_block=101376,
            shared_memory_per_block_optin=101376,
            shared_memory_per_multiprocessor=102400,
            L2_cache_size=l2_bytes,
            name=f"synthetic-sm{major}{minor}-{sms}sm-{l2_bytes >> 20}mib",
            uuid=f"uuid-{major}{minor}-{sms}-{l2_bytes}",
        )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # Verify every SM120 / SM121 L2 tier respects <= 75% L2 carry residency and
    # keeps fp8_prefill_fused_num_ctas in lockstep with fp8_prefill_fused_scratch_shapes.
    sku_cases = [
        # (cc, sms, l2_mib, max_q_rows, expected_ctas, expected_q_tile)
        ((12, 0), 34, 32, 1536, 34, 16),  # PRO 2000 (32 MiB -> 24 MiB budget)
        ((12, 0), 48, 48, 2048, 48, 16),  # RTX 5070 (48 MiB -> 36 MiB budget)
        ((12, 0), 70, 48, 2048, 70, 16),  # RTX 5070 Ti (48 MiB -> 36 MiB budget)
        ((12, 0), 84, 64, 2048, 84, 16),  # RTX 5080 / PRO 4000 (64 MiB -> 48 MiB)
        ((12, 0), 110, 96, 2048, 64, 32),  # PRO 5000 (96 MiB -> 72 MiB; 64 MiB fits!)
        ((12, 0), 110, 96, 4096, 110, 16),  # PRO 5000 q=4096 (55 MiB <= 72 MiB)
        ((12, 0), 170, 96, 2048, 128, 16),  # RTX 5090 (1 wave at qt=16)
        ((12, 0), 188, 128, 3072, 96, 32),  # PRO 6000 (128 MiB -> 96 MiB; 96 MiB fits!)
        (
            (12, 0),
            188,
            128,
            4096,
            188,
            16,
        ),  # PRO 6000 q=4096 (qt=32 is 128 MiB > 96 MiB)
        ((12, 1), 48, 24, 2048, 48, 16),  # GB10 (24 MiB -> 18 MiB budget)
    ]
    for cc, sms, l2_mib, rows, exp_ctas, exp_qt in sku_cases:
        l2_bytes = l2_mib << 20
        props = _props(cc[0], cc[1], sms, l2_bytes)
        monkeypatch.setattr(device_mod, "_DEVICE_CACHE", {})
        monkeypatch.setattr(device_mod, "_DEVICE_UUID_CACHE", {})
        monkeypatch.setattr(device_mod, "_DEVICE_SHARED_MEMORY_CACHE", {})
        monkeypatch.setattr(
            device_mod, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {}
        )
        monkeypatch.setattr(device_mod, "_DEVICE_L2_CACHE_SIZE_CACHE", {})
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _d=None, p=props: p
        )
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _d=None, c=cc: c
        )

        detected = device_mod.detect_device("cuda:0")
        assert detected.l2_cache_size == l2_bytes
        assert _device_l2_cache_bytes("cuda:0") == l2_bytes
        ctas, qt, ccap = fp8_prefill_fused_scratch_shapes(
            max_q_rows=rows, num_heads=4, topk=2048, device="cuda:0", available_sms=sms
        )
        assert (ctas, qt, ccap) == (exp_ctas, exp_qt, 4096)
        assert (
            fp8_prefill_fused_num_ctas(
                max_q_rows=rows,
                num_heads=4,
                topk=2048,
                device="cuda:0",
                available_sms=sms,
            )
            == exp_ctas
        )
        if qt > 16:
            assert ctas * qt * ccap * 8 <= (3 * l2_bytes) // 4

    # Missing L2_cache_size falls back via b12x._lib.utils.l2 capability defaults
    # identically on live detect_device/resolve_l2_cache_bytes and offline CompilePool
    # workers, while non-CUDA ("cpu") returns None (q_tile=16).
    no_l2_sm121_props = SimpleNamespace(
        major=12,
        minor=1,
        multi_processor_count=48,
        shared_memory_per_block=101376,
        shared_memory_per_block_optin=101376,
        shared_memory_per_multiprocessor=102400,
        name="synthetic-sm121-no-l2",
        uuid="uuid-mock-sm121-no-l2",
    )
    with monkeypatch.context() as mp:
        mp.setattr(device_mod, "_DEVICE_CACHE", {})
        mp.setattr(device_mod, "_DEVICE_UUID_CACHE", {})
        mp.setattr(device_mod, "_DEVICE_SHARED_MEMORY_CACHE", {})
        mp.setattr(device_mod, "_DEVICE_MULTIPROCESSOR_SHARED_MEMORY_CACHE", {})
        mp.setattr(
            torch.cuda, "get_device_properties", lambda _d=None: no_l2_sm121_props
        )
        assert device_mod.detect_device("cuda:0").l2_cache_size is None
        assert _device_l2_cache_bytes("cuda:0") == (24 << 20)
        assert fp8_prefill_fused_scratch_shapes(
            max_q_rows=2048, num_heads=4, topk=2048, device="cuda:0", available_sms=48
        ) == (48, 16, 4096)

    assert _device_l2_cache_bytes("cpu") is None
    assert _device_l2_cache_bytes(None) is None

    # End-to-end spawned CompilePool worker agreement on real L2_cache_size tiers.
    ctx = multiprocessing.get_context("spawn")
    for cc, sms, l2_mib, rows, exp_shape in (
        ((12, 0), 84, 64, 2048, (84, 16, 4096)),
        ((12, 0), 110, 96, 2048, (64, 32, 4096)),
        ((12, 1), 48, 24, 2048, (48, 16, 4096)),
    ):
        queue = ctx.Queue()
        proc = ctx.Process(
            target=_probe_offline_worker_l2,
            args=(queue, cc, sms, l2_mib << 20, rows),
        )
        proc.start()
        proc.join(timeout=30)
        assert proc.exitcode == 0
        got_l2, got_shape = queue.get(timeout=5)
        assert got_l2 == (l2_mib << 20)
        assert got_shape == exp_shape


@pytest.mark.parametrize("q_tile", [16, 32, 48])
@pytest.mark.parametrize(
    "case",
    [
        dict(name="ragged_multi_trim", m=101, h=4, ctx=8192, topk=512),
        dict(name="all_equal_ties", m=53, h=4, ctx=4096, topk=512, all_equal=True),
        dict(
            name="signed_bf16_physical",
            m=67,
            h=4,
            ctx=4096,
            topk=512,
            signed_weights=True,
            w_dtype=torch.bfloat16,
            physical=True,
        ),
        dict(
            name="active_width_ctx_lt_topk",
            m=50,
            h=4,
            ctx=2048,
            topk=2048,
            active_width=300,
            causal_offset=0,
        ),
    ],
    ids=lambda c: c["name"],
)
def test_fp8_prefill_fused_multi_q_tile_exact_reference_parity(
    q_tile: int, case
) -> None:
    require_b12x()
    m = case["m"]
    h = case["h"]
    ctx = case["ctx"]
    topk = case["topk"]
    w_dtype = case.get("w_dtype", torch.float32)
    signed_weights = case.get("signed_weights", False)
    all_equal = case.get("all_equal", False)
    physical = case.get("physical", False)
    active_width = case.get("active_width", None)
    causal_offset = case.get("causal_offset", None)

    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m,
        h=h,
        ctx=ctx,
        w_dtype=w_dtype,
        signed_weights=signed_weights,
        all_equal=all_equal,
        causal_offset=causal_offset,
        seed=100 + q_tile,
    )
    device = q_fp8.device
    out_idx = torch.full((m, topk), -999, device=device, dtype=torch.int32)
    out_scores = torch.full((m, topk), float("nan"), device=device, dtype=torch.float32)
    carry_shape = fp8_prefill_fused_scratch_shapes(
        max_q_rows=m, num_heads=h, topk=topk, device=device, q_tile=q_tile
    )
    assert carry_shape[1] == q_tile
    carry = torch.empty(carry_shape, device=device, dtype=torch.int64)
    carry.view(torch.uint8).fill_(0xFF)
    aw_t = (
        torch.tensor([active_width], device=device, dtype=torch.int32)
        if active_width is not None
        else None
    )
    run_fp8_prefill_fused(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table,
        seqlens=seqlens,
        carry_pairs=carry,
        out_indices=out_idx,
        out_scores=out_scores,
        active_width=aw_t,
        q_tile=q_tile,
        output_physical_slots=physical,
    )
    torch.cuda.synchronize()

    eff_ctx = min(ctx, active_width) if active_width is not None else ctx
    eff_seqlens = seqlens.clamp(max=eff_ctx)
    ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=weights.to(torch.float32),
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(m, device=device, dtype=torch.int32),
        seqlens_per_query=eff_seqlens,
        page_size=64,
    )
    ref_k = min(topk, ref_logits.shape[1])
    ref_vals, _ = torch.topk(ref_logits, k=ref_k, dim=1, largest=True, sorted=True)

    phys_to_log: dict[int, int] = {}
    if physical:
        pt0 = page_table[0]
        for p_i in range(pt0.shape[0]):
            pid = int(pt0[p_i].item())
            if pid >= 0:
                for off in range(64):
                    phys_to_log[pid * 64 + off] = p_i * 64 + off

    for r in range(m):
        n_valid = int((ref_vals[r] > -1e30).sum().item())
        got_i = out_idx[r]
        assert (got_i[n_valid:] == -1).all()
        assert torch.isneginf(out_scores[r, n_valid:]).all()
        got_valid_i = got_i[:n_valid]
        assert (got_valid_i >= 0).all()
        assert got_valid_i.unique().numel() == n_valid
        if physical:
            got_log = torch.tensor(
                [phys_to_log[int(x.item())] for x in got_valid_i],
                device=device,
                dtype=torch.long,
            )
        else:
            got_log = got_valid_i.long()
        got_ref_scores = ref_logits[r, got_log]
        assert (got_ref_scores > -1e30).all()
        got_sorted, _ = torch.sort(got_ref_scores, descending=True)
        exp_sorted = ref_vals[r, :n_valid]
        if n_valid > 0:
            assert (got_sorted - exp_sorted).abs().max().item() <= 1e-3
            assert (out_scores[r, :n_valid] - got_ref_scores).abs().max().item() <= 1e-3


@pytest.mark.parametrize("m", [2048, 4096])
def test_fp8_prefill_fused_large_q_wave_shapes_match_packed(m: int) -> None:
    device = require_b12x()
    h, topk, page_size, ctx = 4, 2048, 64, 16384
    num_pages = ctx // page_size
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=ctx, page_size=page_size, seed=321 + m
    )
    out_packed = torch.empty(m, topk, device=device, dtype=torch.int32)
    out_fused = torch.empty(m, topk, device=device, dtype=torch.int32)

    packed_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            max_q_rows=m,
            max_page_table_width=num_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            num_q_heads=h,
            route="packed_contiguous",
            shared_page_table=True,
        )
    )
    fused_plan = plan_indexer_paged_scratch(
        B12XIndexerPagedScratchCaps(
            device=device,
            max_q_rows=m,
            max_page_table_width=num_pages,
            topk=topk,
            mode="prefill",
            page_size=page_size,
            num_q_heads=h,
            route="prefill_fused",
            shared_page_table=True,
        )
    )
    packed_buf = [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in packed_plan.scratch_specs()
    ]
    fused_buf = [
        torch.empty(spec.shape, dtype=spec.dtype, device=device)
        for spec in fused_plan.scratch_specs()
    ]
    fused_buf[0].fill_(0xFF)
    packed_binding = packed_plan.bind(
        scratch=packed_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
    )
    fused_binding = fused_plan.bind(
        scratch=fused_buf,
        real_page_table=page_table,
        cache_seqlens_int32=seqlens,
        expected_num_q_heads=h,
        shared_page_table=True,
    )
    index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        binding=packed_binding,
        out_indices=out_packed,
    )
    index_topk_fp8(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        binding=fused_binding,
        out_indices=out_fused,
    )
    torch.cuda.synchronize()

    for r in (0, 15, 16, 31, 32, 47, 48, m // 2, m - 17, m - 1):
        s_packed = set(out_packed[r].tolist())
        s_fused = set(out_fused[r].tolist())
        assert len(s_fused) == topk
        assert -1 not in s_fused
        assert len(s_packed & s_fused) / topk >= 0.999


def test_fp8_prefill_fused_autotune_races_without_env_and_cudagraph_replays(
    monkeypatch, tmp_path
) -> None:
    device = require_b12x()
    monkeypatch.delenv("B12X_FUSED_FP8_PREFILL", raising=False)
    m, h, topk, page_size = 512, 4, 2048, 64
    max_pages = 512  # 32k context
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=max_pages * page_size, page_size=page_size, seed=888
    )
    active_width = torch.tensor(
        [max_pages * page_size], device=device, dtype=torch.int32
    )
    out_idx = torch.empty(m, topk, device=device, dtype=torch.int32)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=h,
        max_q_rows=m,
        max_page_table_width=max_pages,
        topk=topk,
        mode="prefill",
        page_size=page_size,
        cache_format="fp8",
        route="auto",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)

    def _call(state):
        (spec,) = state.layout.scratch_specs()
        scratch_t = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        runtime = state.bind(
            scratch=scratch_t,
            real_page_table=page_table,
            cache_seqlens_int32=seqlens,
            active_width=active_width,
            expected_num_q_heads=h,
            shared_page_table=True,
            output_physical_slots=False,
        )
        return PreparedCall(
            run=lambda: state.run(
                runtime,
                q_fp8=q_fp8,
                query_weights=weights,
                index_k_cache=k_cache,
                output_indices=out_idx,
                output_scores=None,
            ),
            produce=lambda: None,
            owners=(state, scratch_t, runtime),
        )

    with PreparationSession(
        device=device,
        autotune=True,
        cache_dir=tmp_path,
        compile_workers=1,
        rounds=3,
        samples=2,
    ) as session:
        result = session.prepare(
            [
                plan.request(
                    name="fp8_prefill_auto_race",
                    prepare_call=_call,
                    benchmark_call=_call,
                )
            ]
        )

    sel = result.selections["fp8_prefill_auto_race"]
    assert result.benchmarked_candidates == 2
    assert sel.config.fp8_route in ("auto", "packed_contiguous", "prefill_fused")

    (spec,) = plan.scratch_specs()
    scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    public_binding = dsa_indexer.bind(
        plan,
        scratch=scratch_buf,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )
    with kernel_resolution_guard("frozen"):
        dsa_indexer.run(public_binding)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("frozen"), torch.cuda.graph(graph):
        dsa_indexer.run(public_binding)
    torch.cuda.synchronize()

    out_idx.fill_(-999)
    scratch_buf.fill_(0xFF)
    with kernel_resolution_guard("frozen"):
        graph.replay()
    torch.cuda.synchronize()

    sample_rows = [0, 31, 255, 511]
    ref = paged_decode_logits_reference(
        q_fp8=q_fp8[sample_rows],
        weights=weights[sample_rows],
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(
            len(sample_rows), device=device, dtype=torch.int32
        ),
        seqlens_per_query=seqlens[sample_rows],
        page_size=page_size,
    )
    ref_v, _ = torch.topk(ref, k=topk, dim=1, largest=True, sorted=True)
    for i, r in enumerate(sample_rows):
        got = out_idx[r]
        assert got.unique().numel() == topk
        got_s, _ = torch.sort(ref[i, got.long()], descending=True)
        assert (got_s - ref_v[i]).abs().max().item() <= 1e-3


def test_fp8_prefill_fused_mixed_seqlens_in_single_q_tile48_cta() -> None:
    """Verify mixed seqlens (0, <topk, ==topk, ==topk+1, >trim_trigger) in one q_tile=48 CTA."""
    device = require_b12x()
    m, h, ctx, topk, q_tile = 48, 4, 8192, 512, 48
    q_fp8, weights, k_cache, page_table, _ = _make_fp8_case(m=m, h=h, ctx=ctx, seed=555)
    # 12 distinct boundary lengths repeated across all 48 queries in a single CTA:
    # covers 0, tiny, <topk, ==topk, ==topk+1, ==trim_trigger(1280), >trim_trigger, full ctx.
    pattern = [0, 1, 17, 511, 512, 513, 1024, 1280, 1281, 1536, 4096, 8192]
    seqlens = torch.tensor(pattern * 4, device=device, dtype=torch.int32)
    out_idx = torch.full((m, topk), -999, device=device, dtype=torch.int32)
    out_scores = torch.full((m, topk), float("nan"), device=device, dtype=torch.float32)
    carry_shape = fp8_prefill_fused_scratch_shapes(
        max_q_rows=m, num_heads=h, topk=topk, device=device, q_tile=q_tile
    )
    carry = torch.empty(carry_shape, device=device, dtype=torch.int64)
    carry.view(torch.uint8).fill_(0xFF)

    run_fp8_prefill_fused(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table,
        seqlens=seqlens,
        carry_pairs=carry,
        out_indices=out_idx,
        out_scores=out_scores,
        q_tile=q_tile,
    )
    torch.cuda.synchronize()

    ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(m, device=device, dtype=torch.int32),
        seqlens_per_query=seqlens,
        page_size=64,
    )
    ref_vals, _ = torch.topk(ref_logits, k=topk, dim=1, largest=True, sorted=True)

    for r in range(m):
        n_valid = min(int(seqlens[r].item()), topk)
        got_i = out_idx[r]
        assert (got_i[n_valid:] == -1).all()
        assert torch.isneginf(out_scores[r, n_valid:]).all()
        if n_valid > 0:
            got_valid_i = got_i[:n_valid]
            assert (got_valid_i >= 0).all()
            assert (got_valid_i < int(seqlens[r].item())).all()
            assert got_valid_i.unique().numel() == n_valid
            got_ref_scores = ref_logits[r, got_valid_i.long()]
            got_sorted, _ = torch.sort(got_ref_scores, descending=True)
            assert (got_sorted - ref_vals[r, :n_valid]).abs().max().item() <= 1e-3
            assert (out_scores[r, :n_valid] - got_ref_scores).abs().max().item() <= 1e-3


@pytest.mark.parametrize("q_tile", [16, 48])
def test_fp8_prefill_fused_exact_byte_boundary_early_exit(q_tile: int) -> None:
    """Exercise rem_k == cnt0 exact top-byte early exit (pivot = prefix - 1, ties_to_take = 0)."""
    device = require_b12x()
    m, h, d, page_size, topk = q_tile, 4, 128, 64, 512
    ctx = 4096
    num_pages = ctx // page_size
    row_bytes = page_size * (d + 4)

    # Construct deterministic scores where exactly topk tokens have score == 16.0
    # (single high top-byte bin b0) and all remaining ctx - topk tokens have
    # score == 0.25 (strictly lower top-byte bin), forcing Round 0 rem_k == cnt0.
    q_f32 = torch.zeros((m, h, d), device=device, dtype=torch.float32)
    q_f32[..., 0] = 1.0
    q_fp8 = q_f32.to(torch.float8_e4m3fn)
    weights = torch.full((m, h), 1.0 / h, device=device, dtype=torch.float32)

    k_cache = torch.zeros((num_pages, row_bytes), device=device, dtype=torch.uint8)
    k_fp8 = torch.zeros(
        (num_pages, page_size, d), device=device, dtype=torch.float8_e4m3fn
    )
    k_fp8[..., 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=device)
    k_scales = torch.full(
        (num_pages, page_size), 0.25, device=device, dtype=torch.float32
    )
    # Place exactly `topk` high-score tokens scattered across non-contiguous pages
    # (both before and after the first trim boundary at 1536 tokens).
    high_pages = [0, 3, 11, 19, 27, 35, 47, 63]
    assert len(high_pages) * page_size == topk
    for p in high_pages:
        k_scales[p].fill_(16.0)
    k_cache[:, : page_size * d].copy_(
        k_fp8.view(torch.uint8).reshape(num_pages, page_size * d)
    )
    k_cache[:, page_size * d :].copy_(
        k_scales.view(torch.uint8).reshape(num_pages, page_size * 4)
    )

    pt0 = torch.arange(num_pages, device=device, dtype=torch.int32)
    page_table = pt0.unsqueeze(0).expand(m, num_pages)
    seqlens = torch.full((m,), ctx, device=device, dtype=torch.int32)
    out_idx = torch.full((m, topk), -999, device=device, dtype=torch.int32)
    out_scores = torch.full((m, topk), float("nan"), device=device, dtype=torch.float32)
    carry_shape = fp8_prefill_fused_scratch_shapes(
        max_q_rows=m, num_heads=h, topk=topk, device=device, q_tile=q_tile
    )
    carry = torch.empty(carry_shape, device=device, dtype=torch.int64)
    carry.view(torch.uint8).fill_(0xFF)

    run_fp8_prefill_fused(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table,
        seqlens=seqlens,
        carry_pairs=carry,
        out_indices=out_idx,
        out_scores=out_scores,
        q_tile=q_tile,
    )
    torch.cuda.synchronize()

    expected_set = {p * page_size + off for p in high_pages for off in range(page_size)}
    for r in range(m):
        got_set = set(out_idx[r].tolist())
        assert got_set == expected_set
        assert (out_scores[r] - 16.0).abs().max().item() <= 1e-4


def test_fp8_prefill_fused_compile_pool_m2048_q_tile_parity_and_cudagraph(
    tmp_path,
) -> None:
    """Verify CompilePool worker and live parent agree on q_tile at m=2048 and replay cleanly."""
    from b12x._lib.utils.device import effective_cooperative_sms
    from b12x.attention.dsa_indexer.fp8_prefill_fused import _device_l2_cache_bytes

    device = require_b12x()
    m, h, topk, page_size = 2048, 4, 2048, 64
    max_pages = 128  # 8192 tokens -> exercises multi-trim + CompilePool q_tile=32 on 110-SM SM120
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m, h=h, ctx=max_pages * page_size, page_size=page_size, seed=2048
    )
    active_width = torch.tensor(
        [max_pages * page_size], device=device, dtype=torch.int32
    )
    out_idx = torch.empty(m, topk, device=device, dtype=torch.int32)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=h,
        max_q_rows=m,
        max_page_table_width=max_pages,
        topk=topk,
        mode="prefill",
        page_size=page_size,
        cache_format="fp8",
        route="prefill_fused",
    )
    inv = dsa_indexer.invocation_from_tensors(
        caps,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )
    plan = dsa_indexer.plan(caps, invocation=inv)
    observed_q_tiles: list[int] = []

    def _call(state):
        observed_q_tiles.append(int(state.layout.layout.prefill_fused_q_tile))
        (spec,) = state.layout.scratch_specs()
        scratch_t = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        runtime = state.bind(
            scratch=scratch_t,
            real_page_table=page_table,
            cache_seqlens_int32=seqlens,
            active_width=active_width,
            expected_num_q_heads=h,
            shared_page_table=True,
            output_physical_slots=False,
        )
        return PreparedCall(
            run=lambda: state.run(
                runtime,
                q_fp8=q_fp8,
                query_weights=weights,
                index_k_cache=k_cache,
                output_indices=out_idx,
                output_scores=None,
            ),
            produce=lambda: None,
            owners=(state, scratch_t, runtime),
        )

    with PreparationSession(
        device=device,
        autotune=False,
        cache_dir=tmp_path,
        compile_workers=1,
    ) as session:
        session.prepare(
            [
                plan.request(
                    name="fp8_prefill_m2048_pool",
                    prepare_call=_call,
                )
            ]
        )

    cc = tuple(int(v) for v in torch.cuda.get_device_capability(device))
    sms = effective_cooperative_sms(device, 0)
    l2_bytes = _device_l2_cache_bytes(device)
    expected_qt = (
        fp8_prefill_fused_q_tile(
            h, max_q_rows=m, num_sms=sms, topk=topk, l2_cache_bytes=l2_bytes
        )
        if l2_bytes is not None
        else 16
    )
    if (
        cc == (12, 0)
        and 64 <= sms < 128
        and l2_bytes is not None
        and (3 * l2_bytes) // 4 >= (64 << 20)
    ):
        assert expected_qt == 32
    assert observed_q_tiles and all(qt == expected_qt for qt in observed_q_tiles)

    (spec,) = plan.scratch_specs()
    scratch_buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
    public_binding = dsa_indexer.bind(
        plan,
        scratch=scratch_buf,
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=active_width,
        output_indices=out_idx,
        output_scores=None,
    )
    with kernel_resolution_guard("frozen"):
        dsa_indexer.run(public_binding)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard("frozen"), torch.cuda.graph(graph):
        dsa_indexer.run(public_binding)
    torch.cuda.synchronize()

    out_idx.fill_(-999)
    scratch_buf.fill_(0xFF)
    with kernel_resolution_guard("frozen"):
        graph.replay()
    torch.cuda.synchronize()

    sample_rows = [0, 31, 32, 1023, 2047]
    ref = paged_decode_logits_reference(
        q_fp8=q_fp8[sample_rows],
        weights=weights[sample_rows],
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(
            len(sample_rows), device=device, dtype=torch.int32
        ),
        seqlens_per_query=seqlens[sample_rows],
        page_size=page_size,
    )
    ref_v, _ = torch.topk(ref, k=topk, dim=1, largest=True, sorted=True)
    for i, r in enumerate(sample_rows):
        got = out_idx[r]
        assert got.unique().numel() == topk
        got_s, _ = torch.sort(ref[i, got.long()], descending=True)
        assert (got_s - ref_v[i]).abs().max().item() <= 1e-3


def _assert_exact_reference_parity(
    *,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    eff_seqlens: torch.Tensor,
    out_indices: torch.Tensor,
    out_scores: torch.Tensor | None,
    topk: int,
    physical: bool,
    sample_rows: list[int] | None = None,
) -> None:
    """Assert exact top-k index validity and reference score parity (<= 1e-3)."""
    device = q_fp8.device
    rows = (
        list(range(int(q_fp8.shape[0]))) if sample_rows is None else list(sample_rows)
    )
    if not rows:
        return
    row_idx = torch.tensor(rows, device=device, dtype=torch.long)
    ref_logits = paged_decode_logits_reference(
        q_fp8=q_fp8[row_idx],
        weights=weights[row_idx].to(torch.float32),
        index_k_cache=k_cache,
        real_page_table=page_table[:1].contiguous(),
        query_row_to_batch=torch.zeros(len(rows), device=device, dtype=torch.int32),
        seqlens_per_query=eff_seqlens[row_idx],
        page_size=64,
    )
    ref_k = min(topk, int(ref_logits.shape[1]))
    ref_vals, _ = torch.topk(ref_logits, k=ref_k, dim=1, largest=True, sorted=True)

    inv_page_table: torch.Tensor | None = None
    if physical:
        pt0 = page_table[0].to(torch.long)
        valid_pages = pt0 >= 0
        max_pid = (
            int(pt0[valid_pages].max().item()) if bool(valid_pages.any().item()) else -1
        )
        inv_page_table = torch.full((max_pid + 1,), -1, device=device, dtype=torch.long)
        if max_pid >= 0:
            logical_pages = torch.arange(pt0.shape[0], device=device, dtype=torch.long)
            inv_page_table[pt0[valid_pages]] = logical_pages[valid_pages]

    for i, r in enumerate(rows):
        n_valid = int((ref_vals[i] > -1e30).sum().item())
        got_i = out_indices[r]
        assert (got_i[n_valid:] == -1).all()
        if out_scores is not None:
            assert torch.isneginf(out_scores[r, n_valid:]).all()
        got_valid_i = got_i[:n_valid]
        assert (got_valid_i >= 0).all()
        assert got_valid_i.unique().numel() == n_valid
        if n_valid == 0:
            continue
        if physical:
            assert inv_page_table is not None
            phys_ids = got_valid_i.to(torch.long)
            phys_pages = torch.div(phys_ids, 64, rounding_mode="floor")
            phys_offs = torch.remainder(phys_ids, 64)
            assert (phys_pages < inv_page_table.shape[0]).all()
            log_pages = inv_page_table[phys_pages]
            assert (log_pages >= 0).all()
            got_log = log_pages * 64 + phys_offs
        else:
            got_log = got_valid_i.long()
        got_ref_scores = ref_logits[i, got_log]
        assert (got_ref_scores > -1e30).all()
        got_sorted, _ = torch.sort(got_ref_scores, descending=True)
        exp_sorted = ref_vals[i, :n_valid]
        assert (got_sorted - exp_sorted).abs().max().item() <= 1e-3
        if out_scores is not None:
            assert (out_scores[r, :n_valid] - got_ref_scores).abs().max().item() <= 1e-3


def test_fp8_prefill_fused_chunked_q_tile_invariants() -> None:
    for num_heads in (15, 16, 17, 24, 32):
        assert (
            fp8_prefill_fused_q_tile(
                num_heads,
                max_q_rows=4096,
                num_sms=188,
                topk=2048,
                l2_cache_bytes=96 << 20,
            )
            == 16
        )
    with pytest.raises(ValueError, match="requires q_tile=16"):
        MultiQueryFusedFP8Kernel(
            num_heads=32,
            topk=2048,
            q_tile=32,
            carry_cap=4096,
            output_physical_slots=True,
            write_scores=False,
            weights_bf16=False,
        )


@pytest.mark.parametrize("num_heads", [15, 16, 17, 24, 32])
@pytest.mark.parametrize("m_rows", [1, 17, 64])
def test_fp8_prefill_fused_head_chunked_parity(num_heads: int, m_rows: int) -> None:
    require_b12x()
    device = torch.device("cuda")
    page_size, topk, ctx = 64, 2048, 2500
    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m_rows,
        h=num_heads,
        ctx=ctx,
        page_size=page_size,
        seed=1000 + num_heads * 31 + m_rows,
    )
    aw = torch.tensor([ctx], dtype=torch.int32, device=device)
    out = torch.full((m_rows, topk), -999, dtype=torch.int32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=m_rows,
        max_page_table_width=int(page_table.shape[1]),
        topk=topk,
        page_size=page_size,
        output_index_space="physical",
        mode="prefill",
        route="prefill_fused",
    )
    kw = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=aw,
        output_indices=out,
    )
    inv = dsa_indexer.invocation_from_tensors(caps, **kw, output_scores=None)
    plan = dsa_indexer.plan(caps, invocation=inv)
    sc = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    dsa_indexer.run(dsa_indexer.bind(plan, scratch=sc, **kw))
    torch.cuda.synchronize()

    _assert_exact_reference_parity(
        q_fp8=q_fp8,
        weights=weights,
        k_cache=k_cache,
        page_table=page_table,
        eff_seqlens=seqlens.clamp(max=ctx),
        out_indices=out,
        out_scores=None,
        topk=topk,
        physical=True,
    )


@pytest.mark.parametrize("num_heads", [17, 32])
@pytest.mark.parametrize(
    "case",
    [
        dict(
            name="bf16_weights_logical_scores",
            w_dtype=torch.bfloat16,
            output_index_space="logical",
            write_scores=True,
        ),
        dict(
            name="bf16_signed_physical_scores",
            w_dtype=torch.bfloat16,
            output_index_space="physical",
            write_scores=True,
            signed_weights=True,
        ),
        dict(
            name="fp32_logical_scores_invalid_page",
            w_dtype=torch.float32,
            output_index_space="logical",
            write_scores=True,
            invalid_last_page=True,
        ),
        dict(
            name="fp32_physical_active_width",
            w_dtype=torch.float32,
            output_index_space="physical",
            write_scores=False,
            active_width=1280,
        ),
    ],
    ids=lambda c: c["name"],
)
def test_fp8_prefill_fused_chunked_production_paths(num_heads: int, case: dict) -> None:
    require_b12x()
    device = torch.device("cuda")
    m_rows, page_size, topk, ctx = 35, 64, 512, 3000
    w_dtype = case["w_dtype"]
    output_index_space = case["output_index_space"]
    write_scores = case["write_scores"]
    signed_weights = case.get("signed_weights", False)
    invalid_last_page = case.get("invalid_last_page", False)
    active_width = case.get("active_width")

    q_fp8, weights, k_cache, page_table, seqlens = _make_fp8_case(
        m=m_rows,
        h=num_heads,
        ctx=ctx,
        page_size=page_size,
        w_dtype=w_dtype,
        signed_weights=signed_weights,
        invalid_last_page=invalid_last_page,
        seed=4000 + num_heads * 17,
    )
    aw = (
        torch.tensor([active_width], dtype=torch.int32, device=device)
        if active_width is not None
        else None
    )
    out_idx = torch.full((m_rows, topk), -999, dtype=torch.int32, device=device)
    out_scores = (
        torch.full((m_rows, topk), float("nan"), dtype=torch.float32, device=device)
        if write_scores
        else None
    )

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=m_rows,
        max_page_table_width=int(page_table.shape[1]),
        topk=topk,
        page_size=page_size,
        output_index_space=output_index_space,
        mode="prefill",
        route="prefill_fused",
    )
    kw = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=seqlens,
        active_width=aw,
        output_indices=out_idx,
        output_scores=out_scores,
    )
    inv = dsa_indexer.invocation_from_tensors(caps, **kw)
    plan = dsa_indexer.plan(caps, invocation=inv)
    sc = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    dsa_indexer.run(dsa_indexer.bind(plan, scratch=sc, **kw))
    torch.cuda.synchronize()

    eff_ctx = min(ctx, active_width) if active_width is not None else ctx
    _assert_exact_reference_parity(
        q_fp8=q_fp8,
        weights=weights,
        k_cache=k_cache,
        page_table=page_table,
        eff_seqlens=seqlens.clamp(max=eff_ctx),
        out_indices=out_idx,
        out_scores=out_scores,
        topk=topk,
        physical=(output_index_space == "physical"),
    )


def test_fp8_prefill_fused_32h_zero_rows() -> None:
    require_b12x()
    device = torch.device("cuda")
    num_heads, page_size, topk, num_pages = 32, 64, 2048, 4
    q_fp8 = torch.empty((0, num_heads, 128), dtype=torch.float8_e4m3fn, device=device)
    weights = torch.empty((0, num_heads), dtype=torch.bfloat16, device=device)
    k_cache = torch.zeros(
        (num_pages, page_size * 132), dtype=torch.uint8, device=device
    )
    page_table = torch.empty((0, num_pages), dtype=torch.int32, device=device)
    seqlens = torch.empty((0,), dtype=torch.int32, device=device)
    out_idx = torch.empty((0, topk), dtype=torch.int32, device=device)
    out_scores = torch.empty((0, topk), dtype=torch.float32, device=device)
    carry = torch.empty(
        fp8_prefill_fused_scratch_shapes(
            max_q_rows=16, num_heads=num_heads, topk=topk, device=device
        ),
        dtype=torch.int64,
        device=device,
    )
    got_idx, got_scores = run_fp8_prefill_fused(
        q_fp8=q_fp8,
        weights=weights,
        index_k_cache=k_cache,
        real_page_table=page_table,
        seqlens=seqlens,
        carry_pairs=carry,
        out_indices=out_idx,
        out_scores=out_scores,
        output_physical_slots=True,
    )
    assert got_idx.shape == (0, topk)
    assert got_scores is not None and got_scores.shape == (0, topk)


def test_fp8_prefill_fused_32h_cuda_graph_dynamic_seq_and_sm_limit() -> None:
    from b12x._lib.utils.device import get_num_sm, limit_active_sm_count

    require_b12x()
    device = torch.device("cuda")
    m_rows, num_heads, page_size, topk, ctx = 4096, 32, 64, 2048, 8192
    q_fp8, weights, k_cache, page_table, _ = _make_fp8_case(
        m=m_rows, h=num_heads, ctx=ctx, page_size=page_size, seed=2026
    )
    num_pages = int(page_table.shape[1])
    lens = torch.full((m_rows,), 4096, dtype=torch.int32, device=device)
    aw = torch.tensor([4096], dtype=torch.int32, device=device)
    out_full = torch.full((m_rows, topk), -999, dtype=torch.int32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_heads,
        max_q_rows=m_rows,
        max_page_table_width=num_pages,
        topk=topk,
        page_size=page_size,
        output_index_space="physical",
        mode="prefill",
        route="prefill_fused",
    )
    kw = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=lens,
        active_width=aw,
        output_indices=out_full,
    )
    inv = dsa_indexer.invocation_from_tensors(caps, **kw, output_scores=None)
    plan = dsa_indexer.plan(caps, invocation=inv)
    sc = [
        torch.empty(s.shape, dtype=s.dtype, device=device) for s in plan.scratch_specs()
    ]
    binding = dsa_indexer.bind(plan, scratch=sc, **kw)

    dsa_indexer.run(binding)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dsa_indexer.run(binding)
    torch.cuda.synchronize()

    sample_rows = [0, 1, 15, 16, 127, 512, 2047, 2048, 4080, 4095]
    saved_8192 = None
    for dyn_len in (0, 1, 64, 2049, 8192):
        lens.fill_(dyn_len)
        aw.fill_(dyn_len)
        g.replay()
        torch.cuda.synchronize()
        if dyn_len == 0:
            assert bool((out_full == -1).all().item()), "seq_len=0 must emit all -1"
        else:
            _assert_exact_reference_parity(
                q_fp8=q_fp8,
                weights=weights,
                k_cache=k_cache,
                page_table=page_table,
                eff_seqlens=lens,
                out_indices=out_full,
                out_scores=None,
                topk=topk,
                physical=True,
                sample_rows=sample_rows,
            )
            if dyn_len == 8192:
                saved_8192_unsorted = out_full.clone()
                out_full.fill_(-999)
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(saved_8192_unsorted, out_full), (
                    "identical-input CUDA graph replays must emit identical unsorted slot order"
                )
                check_rows = torch.tensor(
                    [*range(64), 639, 640, m_rows - 1],
                    device=device,
                    dtype=torch.long,
                )
                saved_8192 = torch.sort(out_full[check_rows], dim=-1).values.clone()

    active_sms = get_num_sm(device)
    reduced_sms = min(40, max(16, active_sms - 8))
    out_sm = torch.full((m_rows, topk), -999, dtype=torch.int32, device=device)
    lens.fill_(8192)
    aw.fill_(8192)
    kw_sm = dict(
        q_fp8=q_fp8,
        query_weights=weights,
        index_k_cache=k_cache,
        page_table=page_table,
        cache_lengths=lens,
        active_width=aw,
        output_indices=out_sm,
    )
    with limit_active_sm_count(reduced_sms, device=device):
        plan_sm = dsa_indexer.plan(caps, invocation=inv)
        sc_sm = [
            torch.empty(s.shape, dtype=s.dtype, device=device)
            for s in plan_sm.scratch_specs()
        ]
        dsa_indexer.run(dsa_indexer.bind(plan_sm, scratch=sc_sm, **kw_sm))
        torch.cuda.synchronize()

    assert saved_8192 is not None
    check_rows = torch.tensor(
        [*range(64), 639, 640, m_rows - 1],
        device=device,
        dtype=torch.long,
    )
    got_sm = torch.sort(out_sm[check_rows], dim=-1).values
    assert torch.equal(saved_8192, got_sm), (
        f"{reduced_sms}-SM partition top-2048 mismatch vs full-SM ({active_sms} SMs)!"
    )
