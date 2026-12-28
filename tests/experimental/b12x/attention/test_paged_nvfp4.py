# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 reference, accuracy, contract, and CUDA-graph tests for b12x paged NVFP4 (nvfp4_4o6k).

Covers all three consolidated entry points:
  - ``b12x.attention.paged_kv_write`` (``kv_dtype="nvfp4_4o6k"``, ``b12x::paged_kv_write_scaled``)
  - ``b12x.attention.paged_decode`` (``kv_dtype="nvfp4_4o6k"`` decode/verify + ``write_kv``)
  - ``b12x.attention.paged_nvfp4`` (standalone FP8-MMA chunked prefill)
"""

from __future__ import annotations

from contextlib import nullcontext

from dataclasses import replace

import pytest
import torch

from b12x.attention import paged_decode, paged_kv_write, paged_nvfp4
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM120+ CUDA GPU",
)


def _dequant_nvfp4_block16(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch oracle matching SM120 E2M1 * E4M3 -> BF16 dequant."""
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    lo = lut[(packed & 0xF).long()]
    hi = lut[((packed >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )
    sf = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (vals * sf).to(torch.bfloat16)


def _reference_attention(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    *,
    window_left: int = -1,
    sinks: torch.Tensor | None = None,
    rel_bias: torch.Tensor | None = None,
    rel_factors: torch.Tensor | None = None,
    rel_proj: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 causal attention reference over dequantized paged K/V."""
    _, hq, d = q.shape
    page_size, hkv = k_bf16.shape[1], k_bf16.shape[2]
    gqa = hq // hkv
    scale = d**-0.5
    out = torch.zeros_like(q)
    batch = int(cache_seqlens.numel())
    for b in range(batch):
        qs = int(cu_seqlens_q[b].item())
        qe = int(cu_seqlens_q[b + 1].item())
        qlen = qe - qs
        seqlen = int(cache_seqlens[b].item())
        if qlen <= 0 or seqlen <= 0:
            continue
        ctx = seqlen - qlen
        num_pages = (seqlen + page_size - 1) // page_size
        pids = page_table[b, :num_pages].long()
        k_seq = k_bf16[pids].reshape(num_pages * page_size, hkv, d)[:seqlen]
        v_seq = v_bf16[pids].reshape(num_pages * page_size, hkv, d)[:seqlen]
        k_seq = k_seq.repeat_interleave(gqa, dim=1).float()  # [S, Hq, D]
        v_seq = v_seq.repeat_interleave(gqa, dim=1).float()
        qb = q[qs:qe].float()  # [Q, Hq, D]
        logits = torch.einsum("qhd,khd->hqk", qb, k_seq) * scale  # [Hq, Q, S]

        q_pos = torch.arange(ctx, ctx + qlen, device=q.device)[:, None]
        k_pos = torch.arange(0, seqlen, device=q.device)[None, :]
        dist = q_pos - k_pos

        if rel_bias is not None:
            ext = rel_bias.shape[2]
            valid = (dist >= 0) & (dist < ext)
            clamped = dist.clamp(0, ext - 1)
            rb = rel_bias[qs:qe].float().permute(1, 0, 2)  # [Hq, Q, ext]
            gathered = rb.gather(2, clamped[None, :, :].expand(hq, -1, -1))
            logits = logits + torch.where(valid[None, :, :], gathered, 0.0)
        elif rel_factors is not None and rel_proj is not None:
            ext = rel_proj.shape[0]
            valid = (dist >= 0) & (dist < ext)
            clamped = dist.clamp(0, ext - 1)
            rf = rel_factors[qs:qe].float()  # [Q, Hq, 16]
            dense_b = (
                torch.einsum("qhr,er->hqe", rf, rel_proj.float())
                .to(torch.bfloat16)
                .float()
            )
            gathered = dense_b.gather(2, clamped[None, :, :].expand(hq, -1, -1))
            logits = logits + torch.where(valid[None, :, :], gathered, 0.0)

        mask = k_pos <= q_pos
        if window_left >= 0:
            mask &= k_pos >= (q_pos - window_left)
        logits = logits.masked_fill(~mask[None, :, :], float("-inf"))

        if sinks is not None:
            if sinks.ndim == 1:
                s_col = sinks[:, None, None].expand(hq, qlen, 1)
            else:
                s_col = sinks[qs:qe].t().unsqueeze(-1)  # [Hq, Q, 1]
            ext_logits = torch.cat((logits, s_col.float()), dim=-1)
            probs = torch.softmax(ext_logits, dim=-1)[..., :-1]
            probs = torch.where(torch.isposinf(s_col), torch.zeros_like(probs), probs)
        else:
            probs = torch.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        ob = torch.einsum("hqk,khd->qhd", probs, v_seq)
        out[qs:qe] = ob.to(torch.bfloat16)
    return out


def _prepare(decl, device):
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                decl.request(
                    name="test",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
            )
        )
    return decl


def _prepare_kv_writer(hkv: int, d: int, page_size: int, device: torch.device):
    return _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )


def _alloc_caches(pages: int, page_size: int, hkv: int, d: int, device: torch.device):
    k_cache = torch.zeros(
        (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    k_scales = torch.zeros(
        (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
    )
    v_cache = torch.zeros(
        (pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    v_scales = torch.zeros(
        (pages, page_size, hkv, d // 16), dtype=torch.uint8, device=device
    )
    return k_cache, k_scales, v_cache, v_scales


def _alloc_scratch(decl, device: torch.device, *, oversize_bytes: int = 0):
    return [
        torch.empty(s.nbytes + oversize_bytes, dtype=torch.uint8, device=device)
        for s in decl.scratch_specs()
    ]


# ---------------------------------------------------------------------------
# CPU contract tests (run without GPU)
# ---------------------------------------------------------------------------


def test_paged_decode_nvfp4_materialize_recomputes_max_splits():
    """Autotune head_splits sweeps recompute max_splits to avoid CTA oversubscription."""
    from b12x.attention.paged_decode._kernel import default_max_splits
    from b12x.attention.paged_decode._tuning import (
        MAX_SPLITS,
        PagedDecodeQuery,
        TUNING,
        _consumer_warps,
        default_config,
    )

    query = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=32,
        num_kv_heads=4,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=2,
        max_q_per_req=1,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=170,
        autotune_effort="thorough",
    )
    assert _consumer_warps(query) == 4
    base = default_config(query, None)
    assert base.split_kv is True
    assert base.head_splits == 1
    assert base.num_stages == 12
    swept = TUNING.materialize(query, None, {"head_splits": 4})
    target_ctas = query.sm_count * 2
    expected_splits = default_max_splits(
        query.max_batch, query.num_kv_heads, target_ctas, MAX_SPLITS, head_splits=4
    )
    assert swept.head_splits == 4
    assert swept.max_splits == expected_splits
    assert swept.max_splits < base.max_splits


def test_paged_nvfp4_consolidated_contracts_cpu(monkeypatch):
    """Validate CPU contracts for paged_decode, paged_kv_write, and standalone paged_nvfp4."""
    # paged_decode accepts nvfp4_4o6k/nvfp4_4o6kv for (128,128)/(192,128)/(256,256),
    # page_size in (64, 128), causal=True, and private tail pages.
    assert paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
    )
    assert paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=64,
        kv_dtype="nvfp4_4o6k",
    )
    assert paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        kv_dtype="nvfp4_4o6kv",
        tail_pages_per_request=2,
    )
    assert not paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=64,
        head_dim_vo=64,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
    )
    assert not paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
        causal=False,
    )
    assert paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
        tail_pages_per_request=2,
    )

    # paged_nvfp4 is standalone prefill: no write_kv entry point.
    assert "write_kv" not in paged_nvfp4.META.entry_points
    assert not hasattr(paged_nvfp4, "write_kv")
    assert paged_nvfp4.supports(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
    )
    assert not paged_nvfp4.supports(
        kv_format="nvfp4",
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
    )
    assert not paged_nvfp4.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        causal=False,
    )

    # paged_kv_write accepts nvfp4_4o6k and registers companion 4-tensor mutating op.
    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=8,
            head_dim_k=128,
            head_dim_v=128,
            page_size=128,
            kv_dtype="nvfp4_4o6k",
        )
    )
    assert decl.query.kv_dtype == "nvfp4_4o6k"
    assert hasattr(torch.ops.b12x, "paged_kv_write_scaled")

    # CPU dispatch check on PreparedPagedKVWrite for nvfp4_4o6k.
    from b12x.attention.paged_kv_write import _preparation as kv_prep
    from b12x.attention.paged_kv_write._tuning import PagedKVWriteQuery

    q = PagedKVWriteQuery(
        num_kv_heads=2,
        head_dim_k=128,
        head_dim_v=128,
        page_size=128,
        kv_dtype="nvfp4_4o6k",
    )
    state = kv_prep.PreparedPagedKVWrite(q, torch.device("cpu"), object(), None)
    seen = []

    class Operand:
        def __init__(self, tensor):
            self.tensor = tensor

        def mark_layout_dynamic(self, **kwargs):
            return self

    monkeypatch.setattr(kv_prep, "from_dlpack", lambda t, **kw: Operand(t))
    monkeypatch.setattr(kv_prep, "run_compiled", lambda p, a: seen.append(a))
    monkeypatch.setattr(kv_prep, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    key = torch.zeros((2, 2, 128), dtype=torch.bfloat16)
    kc = torch.zeros((1, 128, 2, 64), dtype=torch.uint8)
    ks = torch.zeros((1, 128, 2, 8), dtype=torch.float8_e4m3fn)
    vc = torch.zeros((1, 128, 2, 64), dtype=torch.uint8)
    vs = torch.zeros((1, 128, 2, 8), dtype=torch.uint8)
    slots = torch.tensor([0, 1], dtype=torch.int64)
    state.run(
        key=key,
        value=key,
        k_cache=kc,
        v_cache=vc,
        slot_mapping=slots,
        k_scales=ks,
        v_scales=vs,
    )
    assert len(seen) == 1
    assert seen[-1][5].tensor.data_ptr() == ks.data_ptr()
    assert seen[-1][6].tensor.data_ptr() == vs.data_ptr()
    with pytest.raises(ValueError, match="k_scales"):
        state.run(key=key, value=key, k_cache=kc, v_cache=vc, slot_mapping=slots)


@pytest.mark.parametrize("head_dim", [16, 64, 192])
def test_paged_kv_write_nvfp4_accepts_non128_head_dims_cpu(head_dim, monkeypatch):
    """Standalone paged_kv_write supports any multiple-of-16 NVFP4 head_dim (8 B data, 1 B scales)."""
    from b12x.attention.paged_kv_write import _preparation as kv_prep
    from b12x.attention.paged_kv_write._tuning import PagedKVWriteQuery

    decl = paged_kv_write.plan(
        paged_kv_write.Caps(
            device="cuda:0",
            num_kv_heads=2,
            head_dim_k=head_dim,
            head_dim_v=head_dim,
            page_size=64,
            kv_dtype="nvfp4_4o6k",
        )
    )
    assert decl.query == PagedKVWriteQuery(
        num_kv_heads=2,
        head_dim_k=head_dim,
        head_dim_v=head_dim,
        page_size=64,
        kv_dtype="nvfp4_4o6k",
    )
    state = kv_prep.PreparedPagedKVWrite(
        decl.query, torch.device("cpu"), object(), None
    )
    seen = []

    class Operand:
        def __init__(self, tensor):
            self.tensor = tensor

        def mark_layout_dynamic(self, **kwargs):
            return self

    monkeypatch.setattr(kv_prep, "from_dlpack", lambda t, **kw: Operand(t))
    monkeypatch.setattr(kv_prep, "run_compiled", lambda p, a: seen.append(a))
    monkeypatch.setattr(kv_prep, "current_cuda_stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", lambda dev: nullcontext())
    key = torch.zeros((3, 2, head_dim), dtype=torch.bfloat16)
    kc = torch.zeros((1, 64, 2, head_dim // 2), dtype=torch.uint8)
    ks = torch.zeros((1, 64, 2, head_dim // 16), dtype=torch.uint8)
    vc = torch.zeros((1, 64, 2, head_dim // 2), dtype=torch.uint8)
    vs = torch.zeros((1, 64, 2, head_dim // 16), dtype=torch.uint8)
    slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    state.run(
        key=key,
        value=key,
        k_cache=kc,
        v_cache=vc,
        slot_mapping=slots,
        k_scales=ks,
        v_scales=vs,
    )
    assert len(seen) == 1
    # Unaligned cache stride (not 8-byte aligned) must still be rejected.
    kc_bad = torch.zeros((1, 64, 2, head_dim // 2 + 1), dtype=torch.uint8)[
        ..., : head_dim // 2
    ]
    with pytest.raises(ValueError, match="aligned"):
        state.run(
            key=key,
            value=key,
            k_cache=kc_bad,
            v_cache=vc,
            slot_mapping=slots,
            k_scales=ks,
            v_scales=vs,
        )


def test_paged_nvfp4_prefill_decoupled_from_paged_decode():
    """Prefill kernel must not import paged_decode._kernel (prevents compile-cache invalidation)."""
    import ast
    from pathlib import Path

    import b12x.attention.paged_nvfp4._prefill_kernel as prefill_mod

    tree = ast.parse(Path(prefill_mod.__file__).read_text())
    imported_modules = [
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    ]
    assert not any("paged_decode" in mod for mod in imported_modules), imported_modules


# ---------------------------------------------------------------------------
# SM120 CUDA accuracy, edge-case, torch.compile, and CUDA-graph tests
# ---------------------------------------------------------------------------


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("via_compile", [False, True])
def test_paged_kv_write_nvfp4_accuracy_skip_negative_and_torch_compile(via_compile):
    device = torch.device("cuda")
    torch.manual_seed(101)
    hkv, d, page_size, pages, tokens = 8, 128, 128, 4, 37
    writer = _prepare_kv_writer(hkv, d, page_size, device)
    key = (torch.randn(tokens, hkv, d, device=device) * 1.5).to(torch.bfloat16)
    val = (torch.randn(tokens, hkv, d, device=device) * 1.5).to(torch.bfloat16)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        pages, page_size, hkv, d, device
    )

    slots = torch.arange(tokens, dtype=torch.int64, device=device) * 3 + 5
    slots[-3:] = -1  # padded rows must be skipped

    def do_write():
        paged_kv_write.run(
            writer,
            key=key,
            value=val,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slots,
        )

    if via_compile:
        from torch.fx.experimental.proxy_tensor import make_fx

        traced = make_fx(do_write)()
        assert torch.ops.b12x.paged_kv_write_scaled.default in {
            node.target for node in traced.graph.nodes if node.op == "call_function"
        }
        compiled_write = torch.compile(traced, fullgraph=True, dynamic=False)
        compiled_write()
    else:
        do_write()

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    for t in range(tokens - 3):
        p, o = int(slots[t].item()) // page_size, int(slots[t].item()) % page_size
        k_cos = torch.nn.functional.cosine_similarity(
            k_deq[p, o].float().flatten(), key[t].float().flatten(), dim=0
        )
        v_cos = torch.nn.functional.cosine_similarity(
            v_deq[p, o].float().flatten(), val[t].float().flatten(), dim=0
        )
        assert k_cos.item() > 0.990
        assert v_cos.item() > 0.990
    # Unwritten slot 0 must stay zero.
    assert k_cache[0, 0].count_nonzero().item() == 0
    assert v_cache[0, 0].count_nonzero().item() == 0


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize(
    "batch,q_per_req,seq_lens",
    [
        (1, 1, [37]),
        (4, 1, [129, 513, 1500, 2048]),
        (2, 4, [260, 1040]),
    ],
)
def test_paged_decode_nvfp4_matches_dequant_reference_with_sinks_and_relbias(
    batch, q_per_req, seq_lens
):
    device = torch.device("cuda")
    torch.manual_seed(202 + batch * 7 + q_per_req)
    hq, hkv, d, page_size = 16, 8, 128, 128
    max_seq = max(seq_lens)
    pages_per_req = (max_seq + page_size - 1) // page_size
    total_pages = batch * pages_per_req + 2
    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=q_per_req,
        kv_dtype="nvfp4_4o6k",
        has_sinks=True,
        sink_layout="row",
        has_relative_bias=True,
    )
    decl = _prepare(paged_decode.plan(caps), device)
    # Use oversized pooled 1D uint8 scratch to exercise [:spec.nbytes] slicing.
    scratch = _alloc_scratch(decl, device, oversize_bytes=1024)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        total_pages, page_size, hkv, d, device
    )

    page_table = torch.zeros((batch, pages_per_req), dtype=torch.int32, device=device)
    next_p = 0
    for b, sl in enumerate(seq_lens):
        npages = (sl + page_size - 1) // page_size
        pids = torch.arange(next_p, next_p + npages, dtype=torch.int32, device=device)
        page_table[b, :npages] = pids
        next_p += npages
        k_raw = (torch.randn(sl, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        v_raw = (torch.randn(sl, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        pos = torch.arange(sl, dtype=torch.int64, device=device)
        slots = pids[pos // page_size].long() * page_size + (pos % page_size)
        paged_decode.write_kv(
            decl,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slots,
        )

    total_q = batch * q_per_req
    q = (torch.randn(total_q, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, dtype=torch.int32, device=device
    )
    sinks = torch.randn(total_q, hq, dtype=torch.float32, device=device) * 0.5
    rel_bias = (torch.randn(total_q, hq, 1024, device=device) * 0.1).to(torch.bfloat16)

    binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        relative_attention_bias=rel_bias,
    )
    paged_decode.run(binding)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q,
        k_deq,
        v_deq,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sinks=sinks,
        rel_bias=rel_bias,
    )
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    )
    assert torch.isfinite(out).all()
    assert cos.item() > 0.9999, f"cos={cos.item()}"
    assert rel_l2.item() < 5e-3, f"rel_l2={rel_l2.item()}"

    # CUDA graph capture & bit-exact replay check.
    out_graph = torch.empty_like(q)
    g_binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out_graph,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        relative_attention_bias=rel_bias,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paged_decode.run(g_binding)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, out, rtol=0, atol=0)
    graph.reset()


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize(
    "ctx_lens,q_lens",
    [
        ([0], [192]),
        ([1024], [512]),
        ([2048], [256]),
        ([0, 317, 1024], [128, 192, 64]),
    ],
)
def test_paged_nvfp4_prefill_matches_dequant_reference_with_factored_relbias(
    ctx_lens, q_lens
):
    device = torch.device("cuda")
    torch.manual_seed(303 + sum(ctx_lens) + sum(q_lens))
    hq, hkv, d, page_size = 16, 8, 128, 128
    batch = len(ctx_lens)
    total_seqs = [c + q for c, q in zip(ctx_lens, q_lens, strict=True)]
    pages_per_req = max((s + page_size - 1) // page_size for s in total_seqs)
    total_pages = batch * pages_per_req
    caps = paged_nvfp4.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max(q_lens) + 64,  # deliberately larger to test runtime max_q
        has_sinks=True,
        sink_layout="row",
        has_factored_relative_bias=True,
    )
    decl = _prepare(paged_nvfp4.plan(caps), device)
    prepared = require_prepared(decl, "attention.paged_nvfp4")
    expected_programs = (
        ["forward", "merge"] if prepared.config.split_kv else ["forward"]
    )
    assert list(prepared.programs.keys()) == expected_programs
    scratch = _alloc_scratch(decl, device)
    writer = _prepare_kv_writer(hkv, d, page_size, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        total_pages, page_size, hkv, d, device
    )

    page_table = torch.zeros((batch, pages_per_req), dtype=torch.int32, device=device)
    next_p = 0
    for b, sl in enumerate(total_seqs):
        npages = (sl + page_size - 1) // page_size
        pids = torch.arange(next_p, next_p + npages, dtype=torch.int32, device=device)
        page_table[b, :npages] = pids
        next_p += npages
        k_raw = (torch.randn(sl, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        v_raw = (torch.randn(sl, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        pos = torch.arange(sl, dtype=torch.int64, device=device)
        slots = pids[pos // page_size].long() * page_size + (pos % page_size)
        paged_kv_write.run(
            writer,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slots,
        )

    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)
    cache_seqlens = torch.tensor(total_seqs, dtype=torch.int32, device=device)
    cu = [0]
    for ql in q_lens:
        cu.append(cu[-1] + ql)
    cu_seqlens_q = torch.tensor(cu, dtype=torch.int32, device=device)
    sinks = torch.randn(total_q, hq, dtype=torch.float32, device=device) * 0.5
    rel_factors = (torch.randn(total_q, hq, 16, device=device) * 0.25).to(
        torch.bfloat16
    )
    rel_proj = (torch.randn(1024, 16, device=device) * 0.25).to(torch.bfloat16)

    binding = paged_nvfp4.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        relative_bias_factors=rel_factors,
        relative_bias_projection=rel_proj,
    )
    paged_nvfp4.run(binding)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q,
        k_deq,
        v_deq,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sinks=sinks,
        rel_factors=rel_factors,
        rel_proj=rel_proj,
    )
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    )
    assert torch.isfinite(out).all()
    # Prefill uses SM120 FP8 E4M3 MMA (matching b12x.attention.paged FP8 extend precision).
    assert cos.item() > 0.9990, f"cos={cos.item()}"
    assert rel_l2.item() < 4e-2, f"rel_l2={rel_l2.item()}"

    # Prefill CUDA graph capture & bit-exact replay check.
    out_graph = torch.empty_like(q)
    g_binding = paged_nvfp4.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out_graph,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        relative_bias_factors=rel_factors,
        relative_bias_projection=rel_proj,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paged_nvfp4.run(g_binding)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, out, rtol=0, atol=0)
    graph.reset()


@requires_sm120
@torch.no_grad()
def test_paged_decode_nvfp4_window_and_head_sinks():
    """Verify sliding-window masking and per-head FP32 sinks (including +inf sink)."""
    device = torch.device("cuda")
    torch.manual_seed(404)
    hq, hkv, d, page_size, batch, seq_len, window_left = 16, 8, 128, 128, 2, 700, 255
    pages_per_req = (seq_len + page_size - 1) // page_size
    total_pages = batch * pages_per_req
    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=1,
        kv_dtype="nvfp4_4o6k",
        window_left=window_left,
        has_sinks=True,
        sink_layout="head",
    )
    decl = _prepare(paged_decode.plan(caps), device)
    scratch = _alloc_scratch(decl, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        total_pages, page_size, hkv, d, device
    )

    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    for b in range(batch):
        k_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        v_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        slots = torch.arange(
            b * pages_per_req * page_size,
            b * pages_per_req * page_size + seq_len,
            dtype=torch.int64,
            device=device,
        )
        paged_decode.write_kv(
            decl,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slots,
        )

    q = (torch.randn(batch, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)
    cache_seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(0, batch + 1, dtype=torch.int32, device=device)
    sinks = torch.randn(hq, dtype=torch.float32, device=device) * 0.5
    sinks[0] = float("inf")  # +inf sink must produce exact zero output on head 0

    binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
    )
    paged_decode.run(binding)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q,
        k_deq,
        v_deq,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
        sinks=sinks,
    )
    assert out[:, 0].abs().max().item() == 0.0
    cos = torch.nn.functional.cosine_similarity(
        out[:, 1:].float().flatten(), ref[:, 1:].float().flatten(), dim=0
    )
    assert cos.item() > 0.9999, f"cos={cos.item()}"


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_paged_nvfp4_caller_owned_placeholders_zero_seqlen_and_nan_tail(mode):
    """Verify caller_owned_placeholders=True, NaN-poisoned page tails, and seq_len=0."""
    device = torch.device("cuda")
    torch.manual_seed(505)
    hq, hkv, d, page_size = 16, 8, 128, 128
    batch = 2
    q_per_req = 1 if mode == "decode" else 64
    active_seq = 135  # 1 full page + 7 tokens on partial page 1
    writer = paged_kv_write.plan(
        paged_kv_write.Caps(
            device=device,
            num_kv_heads=hkv,
            head_dim_k=d,
            head_dim_v=d,
            page_size=page_size,
            kv_dtype="nvfp4_4o6k",
        )
    )
    if mode == "decode":
        decl = paged_decode.plan(
            paged_decode.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=q_per_req,
                kv_dtype="nvfp4_4o6k",
                caller_owned_placeholders=True,
            )
        )
    else:
        decl = paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=batch,
                max_q_per_req=q_per_req,
                caller_owned_placeholders=True,
            )
        )
    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                writer.request(
                    name="writer",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
                decl.request(
                    name="attn",
                    prepare_call=lambda state: PreparedCall(run=lambda: None),
                ),
            )
        )
        scratch = _alloc_scratch(decl, device)
        if mode == "prefill":
            spec_names = {s.name for s in decl.scratch_specs()}
            assert "paged_nvfp4.o_part" not in spec_names
            assert "paged_nvfp4.lse_part" not in spec_names
            assert "paged_nvfp4.dummy_rel_proj" in spec_names

        k_cache, k_scales, v_cache, v_scales = _alloc_caches(
            4, page_size, hkv, d, device
        )
        # Poison every scale byte with E4M3 NaN (0x7F) and data with 0xFF before writing active tokens.
        k_cache.fill_(0xFF)
        v_cache.fill_(0xFF)
        k_scales.fill_(0x7F)
        v_scales.fill_(0x7F)

        k_raw = (torch.randn(active_seq, hkv, d, device=device) * 0.5).to(
            torch.bfloat16
        )
        v_raw = (torch.randn(active_seq, hkv, d, device=device) * 0.5).to(
            torch.bfloat16
        )
        slots = torch.arange(active_seq, dtype=torch.int64, device=device)

        total_q = batch * q_per_req
        q = (torch.randn(total_q, hq, d, device=device) * 0.5).to(torch.bfloat16)
        sentinel = 3.25
        out = torch.full_like(q, sentinel)
        page_table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
        # Batch 0 active with partial NaN-tailed page; batch 1 has seq_len == 0.
        cache_seqlens = torch.tensor([active_seq, 0], dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor(
            [0, q_per_req, total_q], dtype=torch.int32, device=device
        )

        op = paged_decode if mode == "decode" else paged_nvfp4
        binding = op.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            paged_kv_write.run(
                writer,
                key=k_raw,
                value=v_raw,
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                slot_mapping=slots,
            )
            op.run(binding)
        graph.replay()
        torch.cuda.synchronize()
        graph.reset()

    # Active request 0 must be finite and match reference despite NaN-poisoned page tail.
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q)
    assert torch.isfinite(out[:q_per_req]).all()
    rel_l2 = (out[:q_per_req].float() - ref[:q_per_req].float()).norm() / ref[
        :q_per_req
    ].float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out[:q_per_req].float().flatten(), ref[:q_per_req].float().flatten(), dim=0
    )
    assert cos.item() > (0.9999 if mode == "decode" else 0.9990), f"cos={cos.item()}"
    assert rel_l2.item() < (5e-3 if mode == "decode" else 4e-2), (
        f"rel_l2={rel_l2.item()}"
    )
    # Inactive request 1 (cache_seqlens == 0) must exit without overwriting output.
    assert torch.equal(out[q_per_req:], torch.full_like(out[q_per_req:], sentinel))


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("sink_mode", ["none", "neg_inf_head", "neg_inf_row"])
def test_paged_nvfp4_prefill_no_sink_and_neg_inf_sink_rel_l2(sink_mode):
    """Regression test: prefill must not add a phantom +1.0 to softmax d when sink is absent or -inf."""
    device = torch.device("cuda")
    torch.manual_seed(606)
    hq, hkv, d, page_size, q_len = 16, 8, 128, 128, 64
    has_sinks = sink_mode != "none"
    sink_layout = "row" if sink_mode == "neg_inf_row" else "head"
    decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=1,
                max_q_per_req=q_len,
                has_sinks=has_sinks,
                sink_layout=sink_layout,
            )
        ),
        device,
    )
    writer = _prepare_kv_writer(hkv, d, page_size, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(1, page_size, hkv, d, device)
    k_raw = (torch.randn(q_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    v_raw = (torch.randn(q_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    slots = torch.arange(q_len, dtype=torch.int64, device=device)
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    q = (torch.randn(q_len, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)
    page_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([q_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    sinks = None
    if sink_mode == "neg_inf_head":
        sinks = torch.full((hq,), float("-inf"), dtype=torch.float32, device=device)
    elif sink_mode == "neg_inf_row":
        sinks = torch.full(
            (q_len, hq), float("-inf"), dtype=torch.float32, device=device
        )

    binding = paged_nvfp4.bind(
        decl,
        scratch=_alloc_scratch(decl, device),
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
    )
    paged_nvfp4.run(binding)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q, sinks=sinks
    )
    assert torch.isfinite(out).all()
    tok0_rel_l2 = (out[0].float() - ref[0].float()).norm() / ref[
        0
    ].float().norm().clamp_min(1e-6)
    all_rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert tok0_rel_l2.item() < 4e-2, f"tok0_rel_l2={tok0_rel_l2.item()}"
    assert all_rel_l2.item() < 4e-2, f"all_rel_l2={all_rel_l2.item()}"


@requires_sm120
@torch.no_grad()
def test_paged_nvfp4_prefill_high_magnitude_no_fp16_overflow():
    """Regression test: |K|, |V| up to 448.0 must never overflow prefill FP16 accumulators."""
    device = torch.device("cuda")
    torch.manual_seed(707)
    hq, hkv, d, page_size = 16, 8, 128, 128
    q_len, seq_len = 128, 256
    decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=1,
                max_q_per_req=q_len,
            )
        ),
        device,
    )
    writer = _prepare_kv_writer(hkv, d, page_size, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(2, page_size, hkv, d, device)
    page_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    slots = torch.arange(seq_len, dtype=torch.int64, device=device)

    # Case 1: worst-case uniform |K| = |V| = 448.0 with uniform Q = 1.0.
    k_uni = torch.full((seq_len, hkv, d), 448.0, dtype=torch.bfloat16, device=device)
    v_uni = torch.full((seq_len, hkv, d), 448.0, dtype=torch.bfloat16, device=device)
    q_uni = torch.ones((q_len, hq, d), dtype=torch.bfloat16, device=device)
    out_uni = torch.empty_like(q_uni)
    paged_kv_write.run(
        writer,
        key=k_uni,
        value=v_uni,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    scratch = _alloc_scratch(decl, device)
    paged_nvfp4.run(
        paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_uni,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_uni,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
    )
    ref_uni = _reference_attention(
        q_uni,
        _dequant_nvfp4_block16(k_cache, k_scales).clamp(-448.0, 448.0),
        _dequant_nvfp4_block16(v_cache, v_scales).clamp(-448.0, 448.0),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    )
    assert torch.isfinite(out_uni).all()
    rel_uni = (
        out_uni.float() - ref_uni.float()
    ).norm() / ref_uni.float().norm().clamp_min(1e-6)
    assert rel_uni.item() < 6e-2, f"rel_uni={rel_uni.item()}"

    # Case 2: aligned 16-channel outliers at 448.0 mixed with Gaussian channels.
    k_out = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    v_out = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    k_out[:, :, :16] = 448.0
    v_out[:32, :, :16] = 448.0
    q_out = (torch.randn(q_len, hq, d, device=device) * 0.5).to(torch.bfloat16)
    q_out[:, :, :16] = 10.0
    out_out = torch.empty_like(q_out)
    paged_kv_write.run(
        writer,
        key=k_out,
        value=v_out,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    paged_nvfp4.run(
        paged_nvfp4.bind(
            decl,
            scratch=scratch,
            q=q_out,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
    )
    ref_out = _reference_attention(
        q_out,
        _dequant_nvfp4_block16(k_cache, k_scales).clamp(-448.0, 448.0),
        _dequant_nvfp4_block16(v_cache, v_scales).clamp(-448.0, 448.0),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
    )
    assert torch.isfinite(out_out).all()
    cos_out = torch.nn.functional.cosine_similarity(
        out_out.float().flatten(), ref_out.float().flatten(), dim=0
    )
    rel_out = (
        out_out.float() - ref_out.float()
    ).norm() / ref_out.float().norm().clamp_min(1e-6)
    assert cos_out.item() > 0.998, f"cos_out={cos_out.item()}"
    assert rel_out.item() < 8e-2, f"rel_out={rel_out.item()}"


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize(
    "mode,hq,hkv,window_left,expect_unsplit_head_splits",
    [
        ("decode", 24, 8, -1, False),
        ("prefill", 24, 8, -1, False),
        ("decode", 32, 4, 255, True),
    ],
)
def test_paged_nvfp4_gqa_geometries_and_unsplit_head_splits(
    mode, hq, hkv, window_left, expect_unsplit_head_splits
):
    """Exercise GQA ratio 3 (24Q/8KV) and GQA ratio 8 (32Q/4KV) with split_kv=False & head_splits>1."""
    device = torch.device("cuda")
    torch.manual_seed(808 + hq + hkv)
    d, page_size = 128, 128
    batch = 2
    q_per_req = 1 if mode == "decode" else 96
    seq_len = 320
    pages_per_req = (seq_len + page_size - 1) // page_size
    total_pages = batch * pages_per_req
    writer = _prepare_kv_writer(hkv, d, page_size, device)
    extra_unsplit_decl = None
    if mode == "decode":
        caps = paged_decode.Caps(
            device=device,
            num_q_heads=hq,
            num_kv_heads=hkv,
            head_dim_qk=d,
            head_dim_vo=d,
            page_size=page_size,
            max_batch=batch,
            max_q_per_req=q_per_req,
            kv_dtype="nvfp4_4o6k",
            window_left=window_left,
        )
        decl = _prepare(paged_decode.plan(caps), device)
        if expect_unsplit_head_splits:
            cfg = require_prepared(decl, "attention.paged_decode").config
            assert cfg.split_kv is False
            if torch.cuda.get_device_capability(device) == (12, 1):
                # SM121 intentionally defaults bounded sliding-window decode to head_splits=1
                # to avoid redundant DRAM KV reads; also verify explicit head_splits=4 parity.
                assert cfg.head_splits == 1
                extra_unsplit_decl = _prepare(
                    paged_decode.plan(caps, override=replace(cfg, head_splits=4)),
                    device,
                )
                extra_cfg = require_prepared(
                    extra_unsplit_decl, "attention.paged_decode"
                ).config
                assert extra_cfg.split_kv is False
                assert extra_cfg.head_splits == 4
            else:
                assert cfg.head_splits > 1
    else:
        decl = _prepare(
            paged_nvfp4.plan(
                paged_nvfp4.Caps(
                    device=device,
                    num_q_heads=hq,
                    num_kv_heads=hkv,
                    head_dim_qk=d,
                    head_dim_vo=d,
                    page_size=page_size,
                    max_batch=batch,
                    max_q_per_req=q_per_req,
                    window_left=window_left,
                )
            ),
            device,
        )
    scratch = _alloc_scratch(decl, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        total_pages, page_size, hkv, d, device
    )
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    for b in range(batch):
        k_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        v_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        slots = torch.arange(
            b * pages_per_req * page_size,
            b * pages_per_req * page_size + seq_len,
            dtype=torch.int64,
            device=device,
        )
        paged_kv_write.run(
            writer,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales.view(torch.float8_e4m3fn),
            v_cache=v_cache,
            v_scales=v_scales.view(torch.float8_e4m3fn),
            slot_mapping=slots,
        )
    total_q = batch * q_per_req
    q = (torch.randn(total_q, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)
    cache_seqlens = torch.full((batch,), seq_len, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(
        0, total_q + 1, q_per_req, dtype=torch.int32, device=device
    )
    op = paged_decode if mode == "decode" else paged_nvfp4
    op.run(
        op.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales.view(torch.float8_e4m3fn),
            v_cache=v_cache,
            v_scales=v_scales.view(torch.float8_e4m3fn),
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
    )
    ref = _reference_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
    )
    assert torch.isfinite(out).all()
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    )
    assert cos.item() > (0.9999 if mode == "decode" else 0.9990), f"cos={cos.item()}"
    assert rel_l2.item() < (5e-3 if mode == "decode" else 4e-2), (
        f"rel_l2={rel_l2.item()}"
    )
    if extra_unsplit_decl is not None:
        extra_scratch = _alloc_scratch(extra_unsplit_decl, device)
        extra_out = torch.full_like(q, float("nan"))
        paged_decode.run(
            paged_decode.bind(
                extra_unsplit_decl,
                scratch=extra_scratch,
                q=q,
                k_cache=k_cache,
                k_scales=k_scales.view(torch.float8_e4m3fn),
                v_cache=v_cache,
                v_scales=v_scales.view(torch.float8_e4m3fn),
                output=extra_out,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
            )
        )
        assert torch.isfinite(extra_out).all()
        extra_rel_l2 = (
            extra_out.float() - ref.float()
        ).norm() / ref.float().norm().clamp_min(1e-6)
        extra_cos = torch.nn.functional.cosine_similarity(
            extra_out.float().flatten(), ref.float().flatten(), dim=0
        )
        assert extra_cos.item() > 0.9999, f"extra_cos={extra_cos.item()}"
        assert extra_rel_l2.item() < 5e-3, f"extra_rel_l2={extra_rel_l2.item()}"


@requires_sm120
def test_paged_nvfp4_validation_rejects_unsupported_and_mismatched_operands():
    device = torch.device("cuda")
    decl = _prepare(
        paged_decode.plan(
            paged_decode.Caps(
                device=device,
                num_q_heads=16,
                num_kv_heads=8,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=2,
                max_q_per_req=1,
                kv_dtype="nvfp4_4o6k",
            )
        ),
        device,
    )
    prefill_decl = _prepare(
        paged_nvfp4.plan(
            paged_nvfp4.Caps(
                device=device,
                num_q_heads=16,
                num_kv_heads=8,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=2,
                max_q_per_req=64,
            )
        ),
        device,
    )
    scratch = _alloc_scratch(decl, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(2, 128, 8, 128, device)
    q = torch.zeros((2, 16, 128), dtype=torch.bfloat16, device=device)
    out = torch.zeros_like(q)
    page_table = torch.zeros((2, 1), dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([1, 1], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)

    # Mismatched page count between k_cache and v_cache.
    with pytest.raises(ValueError, match="page count"):
        paged_decode.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache[:1],
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )

    # Unexpected optional sinks when has_sinks=False.
    with pytest.raises(ValueError, match="sinks"):
        paged_decode.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=torch.zeros(16, dtype=torch.float32, device=device),
        )

    # Wrong write_kv dtype.
    with pytest.raises(ValueError, match="BF16"):
        paged_decode.write_kv(
            decl,
            key=torch.zeros((4, 8, 128), dtype=torch.float16, device=device),
            value=torch.zeros((4, 8, 128), dtype=torch.bfloat16, device=device),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=torch.arange(4, dtype=torch.int64, device=device),
        )

    # total_q == 0 must be rejected in prefill bind() (prevents grid_x == 0 launch failure).
    with pytest.raises(ValueError, match="total_q"):
        paged_nvfp4.bind(
            prefill_decl,
            q=torch.empty((0, 16, 128), dtype=torch.bfloat16, device=device),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=torch.empty((0, 16, 128), dtype=torch.bfloat16, device=device),
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )

    # Wrong cache/scale dtypes must raise ValueError before .view(torch.uint8).
    bad_k_cache = torch.zeros((2, 128, 8, 64), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match="k_cache"):
        paged_decode.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=bad_k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
    bad_k_scales = torch.zeros((2, 128, 8, 4), dtype=torch.float16, device=device)
    with pytest.raises(ValueError, match="k_scales"):
        paged_decode.write_kv(
            decl,
            key=torch.zeros((4, 8, 128), dtype=torch.bfloat16, device=device),
            value=torch.zeros((4, 8, 128), dtype=torch.bfloat16, device=device),
            k_cache=k_cache,
            k_scales=bad_k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=torch.arange(4, dtype=torch.int64, device=device),
        )

    # 0-D slot_mapping must raise ValueError instead of IndexError.
    with pytest.raises(ValueError, match="slot_mapping"):
        paged_decode.write_kv(
            decl,
            key=torch.zeros((4, 8, 128), dtype=torch.bfloat16, device=device),
            value=torch.zeros((4, 8, 128), dtype=torch.bfloat16, device=device),
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=torch.tensor(0, dtype=torch.int64, device=device),
        )

    # Out-of-contract per-request qo_len > max_q_per_req with num_row_groups > NCW
    # must exit cleanly on device rather than dividing by zero.
    wide_decl = _prepare(
        paged_decode.plan(
            paged_decode.Caps(
                device=device,
                num_q_heads=64,
                num_kv_heads=1,
                head_dim_qk=128,
                head_dim_vo=128,
                page_size=128,
                max_batch=5,
                max_q_per_req=1,
                kv_dtype="nvfp4_4o6k",
                window_left=255,
            )
        ),
        device,
    )
    wide_cfg = require_prepared(wide_decl, "attention.paged_decode").config
    assert wide_cfg.split_kv is False
    wide_scratch = _alloc_scratch(wide_decl, device)
    wkc, wks, wvc, wvs = _alloc_caches(2, 128, 1, 128, device)
    wq = torch.zeros((5, 64, 128), dtype=torch.bfloat16, device=device)
    wo = torch.full_like(wq, 2.5)
    # head_splits=4 -> sub_group=16, NCW=4. Request 0 claims qo_len=5
    # (packed_rows=80 -> num_row_groups=5 > NCW=4); remaining requests claim qo_len=0.
    paged_decode.run(
        paged_decode.bind(
            wide_decl,
            scratch=wide_scratch,
            q=wq,
            k_cache=wkc,
            k_scales=wks,
            v_cache=wvc,
            v_scales=wvs,
            output=wo,
            page_table=torch.zeros((5, 1), dtype=torch.int32, device=device),
            cache_seqlens=torch.full((5,), 4, dtype=torch.int32, device=device),
            cu_seqlens_q=torch.tensor(
                [0, 5, 5, 5, 5, 5], dtype=torch.int32, device=device
            ),
        )
    )
    torch.cuda.synchronize()
    assert torch.equal(wo, torch.full_like(wq, 2.5))


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("head_dim", [16, 64, 192])
def test_paged_kv_write_nvfp4_non128_head_dims(head_dim):
    """Verify standalone paged_kv_write handles non-128 multiple-of-16 NVFP4 head dims on GPU."""
    device = torch.device("cuda")
    torch.manual_seed(909 + head_dim)
    hkv, page_size, tokens = 4, 64, 90
    num_pages = 2
    writer = _prepare_kv_writer(hkv, head_dim, page_size, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        num_pages, page_size, hkv, head_dim, device
    )
    k_raw = (torch.randn(tokens, hkv, head_dim, device=device) * 0.5).to(torch.bfloat16)
    v_raw = (torch.randn(tokens, hkv, head_dim, device=device) * 0.5).to(torch.bfloat16)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales).reshape(-1, hkv, head_dim)[
        :tokens
    ]
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales).reshape(-1, hkv, head_dim)[
        :tokens
    ]
    assert torch.isfinite(k_deq).all()
    assert torch.isfinite(v_deq).all()
    k_cos = torch.nn.functional.cosine_similarity(
        k_deq.float().flatten(), k_raw.float().flatten(), dim=0
    )
    v_cos = torch.nn.functional.cosine_similarity(
        v_deq.float().flatten(), v_raw.float().flatten(), dim=0
    )
    assert k_cos.item() > 0.990, f"head_dim={head_dim} k_cos={k_cos.item()}"
    assert v_cos.item() > 0.990, f"head_dim={head_dim} v_cos={v_cos.item()}"


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize(
    "kv_dtype", [torch.bfloat16, torch.float8_e4m3fn, "nvfp4_4o6k"]
)
def test_paged_decode_split_kv_nan_propagation(kv_dtype):
    """Regression test: split-KV must propagate live NaN rather than converting it to 0.0."""
    device = torch.device("cuda")
    torch.manual_seed(1010)
    hq, hkv, d, page_size, seq_len = 16, 8, 128, 128, 1024
    num_pages = seq_len // page_size
    decl = _prepare(
        paged_decode.plan(
            paged_decode.Caps(
                device=device,
                num_q_heads=hq,
                num_kv_heads=hkv,
                head_dim_qk=d,
                head_dim_vo=d,
                page_size=page_size,
                max_batch=1,
                max_q_per_req=1,
                kv_dtype=kv_dtype,
            )
        ),
        device,
    )
    cfg = require_prepared(decl, "attention.paged_decode").config
    assert cfg.split_kv is True
    scratch = _alloc_scratch(decl, device)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        1, num_pages
    )
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    q = torch.full((1, hq, d), float("nan"), dtype=torch.bfloat16, device=device)
    out = torch.zeros_like(q)

    k_scales = v_scales = k_descale = v_descale = None
    if kv_dtype == "nvfp4_4o6k":
        k_cache, k_scales, v_cache, v_scales = _alloc_caches(
            num_pages, page_size, hkv, d, device
        )
        k_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        v_raw = (torch.randn(seq_len, hkv, d, device=device) * 0.5).to(torch.bfloat16)
        paged_decode.write_kv(
            decl,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=torch.arange(seq_len, dtype=torch.int64, device=device),
        )
    elif kv_dtype == torch.float8_e4m3fn:
        k_cache = (torch.randn(num_pages, page_size, hkv, d, device=device) * 0.5).to(
            torch.float8_e4m3fn
        )
        v_cache = (torch.randn(num_pages, page_size, hkv, d, device=device) * 0.5).to(
            torch.float8_e4m3fn
        )
        k_descale = torch.ones((1,), dtype=torch.float32, device=device)
        v_descale = torch.ones((1,), dtype=torch.float32, device=device)
    else:
        k_cache = (torch.randn(num_pages, page_size, hkv, d, device=device) * 0.5).to(
            torch.bfloat16
        )
        v_cache = (torch.randn(num_pages, page_size, hkv, d, device=device) * 0.5).to(
            torch.bfloat16
        )

    paged_decode.run(
        paged_decode.bind(
            decl,
            scratch=scratch,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            k_descale=k_descale,
            v_descale=v_descale,
            output=out,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
        )
    )
    torch.cuda.synchronize()
    assert torch.isnan(out).all(), f"kv_dtype={kv_dtype} swallowed NaN: {out[0, 0, :4]}"


def test_paged_nvfp4_split_kv_policy_cpu():
    """Verify SM120/SM121 split-KV activation and wave-fill cutoff for paged_nvfp4."""
    from b12x.attention.paged_nvfp4._tuning import (
        PagedNVFP4Query,
        resolve_split_kv_config,
    )

    # Under-filled cached prefill bucket on SM120 (188 SMs) and SM121 (48 SMs).
    short_query = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=512,
        window_left=-1,
        causal=True,
        has_sinks=False,
        sink_layout="head",
        has_factored_relative_bias=False,
    )
    for sm_count in (188, 48):
        split_kv, work_slots, partial_cap = resolve_split_kv_config(
            short_query, sm_count=sm_count
        )
        from b12x.attention.paged_nvfp4._prefill_kernel import prefill_grid_geometry

        _, q_tokens_per_cta, grid_y = prefill_grid_geometry(
            short_query.group_size, short_query.num_kv_heads
        )
        assert split_kv is True
        assert work_slots == (sm_count * 2) // grid_y
        assert partial_cap == max(512, work_slots * q_tokens_per_cta)

    # Wave-filled prefill bucket disables split-KV and requires zero partial scratch.
    full_query = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=4096,
        window_left=-1,
        causal=True,
        has_sinks=False,
        sink_layout="head",
        has_factored_relative_bias=False,
    )
    assert resolve_split_kv_config(full_query, sm_count=188) == (False, 0, 0)

    # Single-page sliding window cannot span multiple page-aligned splits.
    narrow_win_query = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=64,
        window_left=63,
        causal=True,
        has_sinks=False,
        sink_layout="head",
        has_factored_relative_bias=False,
    )
    assert resolve_split_kv_config(narrow_win_query, sm_count=188) == (False, 0, 0)


@requires_sm120
@torch.no_grad()
@pytest.mark.parametrize("window_left", [-1, 1023], ids=["full", "swa1023"])
def test_paged_nvfp4_split_kv_graph_replay_dynamic_q_sinks_and_relbias(window_left):
    """Split-KV paged_nvfp4 CUDA graph replays accurately across dynamic Q, sinks, and relbias."""
    device = torch.device("cuda")
    torch.manual_seed(2026 + (0 if window_left < 0 else window_left))
    hq, hkv, d, page_size = 16, 2, 128, 128
    batch = 2
    max_q_per_req = 256
    total_q_cap = batch * max_q_per_req
    prefix_len = 4096
    max_seq = prefix_len + max_q_per_req
    pages_per_req = (max_seq + page_size - 1) // page_size
    total_pages = batch * pages_per_req

    caps = paged_nvfp4.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max_q_per_req,
        window_left=window_left,
        has_sinks=True,
        sink_layout="row",
        has_factored_relative_bias=True,
    )
    decl = _prepare(paged_nvfp4.plan(caps), device)
    prepared = require_prepared(decl, "attention.paged_nvfp4")
    assert prepared.config.split_kv is True
    assert list(prepared.programs.keys()) == ["forward", "merge"]
    scratch = _alloc_scratch(decl, device)
    assert len(scratch) == 2

    writer = _prepare_kv_writer(hkv, d, page_size, device)
    k_cache, k_scales, v_cache, v_scales = _alloc_caches(
        total_pages, page_size, hkv, d, device
    )
    page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
        batch, pages_per_req
    )
    for b in range(batch):
        k_raw = (torch.randn(max_seq, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        v_raw = (torch.randn(max_seq, hkv, d, device=device) * 0.4).to(torch.bfloat16)
        slots = torch.arange(
            b * pages_per_req * page_size,
            b * pages_per_req * page_size + max_seq,
            dtype=torch.int64,
            device=device,
        )
        paged_kv_write.run(
            writer,
            key=k_raw,
            value=v_raw,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            slot_mapping=slots,
        )
    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)

    q = (torch.randn(total_q_cap, hq, d, device=device) * 0.4).to(torch.bfloat16)
    out = torch.empty_like(q)
    cache_seqlens = torch.tensor(
        [prefix_len + max_q_per_req, prefix_len + max_q_per_req],
        dtype=torch.int32,
        device=device,
    )
    cu_seqlens_q = torch.tensor(
        [0, max_q_per_req, total_q_cap], dtype=torch.int32, device=device
    )
    sinks = torch.randn(total_q_cap, hq, dtype=torch.float32, device=device) * 0.5
    sinks[:, 0] = float("inf")
    sinks[:, 1] = float("-inf")
    rel_factors = (torch.randn(total_q_cap, hq, 16, device=device) * 0.2).to(
        torch.bfloat16
    )
    rel_proj = (torch.randn(1024, 16, device=device) * 0.2).to(torch.bfloat16)

    binding = paged_nvfp4.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        attention_sink_bias=sinks,
        relative_bias_factors=rel_factors,
        relative_bias_projection=rel_proj,
    )
    paged_nvfp4.run(binding)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        paged_nvfp4.run(binding)

    turns = [
        ([29, 0], [prefix_len + 29, 0]),
        ([128, 64], [prefix_len + 128, prefix_len - 137 + 64]),
        ([0, 0], [0, 0]),
        ([256, 17], [prefix_len + 256, 700 + 17]),
    ]
    for q_lens, seq_lens in turns:
        cu_list = [0, q_lens[0], q_lens[0] + q_lens[1]]
        cu_seqlens_q.copy_(torch.tensor(cu_list, dtype=torch.int32, device=device))
        cache_seqlens.copy_(torch.tensor(seq_lens, dtype=torch.int32, device=device))
        for buf in scratch:
            buf.fill_(0x7F)
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        allocs_before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert (
            torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocs_before
        )

        active = cu_list[-1]
        if active == 0:
            assert torch.isnan(out).all()
            continue
        assert torch.isnan(out[active:]).all()
        ref = _reference_attention(
            q[:active],
            k_deq,
            v_deq,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            window_left=window_left,
            sinks=sinks[:active],
            rel_factors=rel_factors[:active],
            rel_proj=rel_proj,
        )
        obs = out[:active]
        assert torch.isfinite(obs).all()
        assert torch.equal(obs[:, 0], torch.zeros_like(obs[:, 0]))
        rel_l2 = (obs.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
        cos = torch.nn.functional.cosine_similarity(
            obs.float().flatten(), ref.float().flatten(), dim=0
        )
        assert cos.item() > 0.9990, f"turns={q_lens} win={window_left} cos={cos.item()}"
        assert rel_l2.item() < 4e-2, (
            f"turns={q_lens} win={window_left} rel_l2={rel_l2.item()}"
        )
    graph.reset()


def test_paged_nvfp4_sm121_default_stages_cpu():
    """SM121 defaults non-relative-bias prefill to 3 stages; SM120 and relbias stay at 4."""
    from dataclasses import replace as _replace

    from b12x.attention.paged_nvfp4._tuning import (
        TUNING,
        PagedNVFP4Query,
        default_config,
    )
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="nvidia gb10",
    )
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="nvidia geforce rtx 5090",
    )

    for has_sinks, sink_layout, window_left in (
        (False, "head", -1),
        (True, "head", -1),
        (True, "row", 1024),
    ):
        plain_query = PagedNVFP4Query(
            kv_format="nvfp4_4o6k",
            num_q_heads=32,
            num_kv_heads=4,
            head_dim_qk=128,
            head_dim_vo=128,
            page_size=128,
            max_batch=1,
            max_q_per_req=1024,
            window_left=window_left,
            causal=True,
            has_sinks=has_sinks,
            sink_layout=sink_layout,
            has_factored_relative_bias=False,
            autotune_effort="default",
        )
        assert default_config(plain_query, sm121).num_stages == 3
        assert default_config(plain_query, sm120).num_stages == 4
        assert default_config(plain_query, None).num_stages == 4

        off_query = _replace(plain_query, autotune_effort="off")
        off_eligible = TUNING.eligible_plan(off_query, sm121)
        assert [c.num_stages for _, c in off_eligible.candidates] == [3]

        default_eligible = TUNING.eligible_plan(plain_query, sm121)
        assert [c.num_stages for _, c in default_eligible.candidates] == [2, 3, 4]

        audit_query = _replace(plain_query, autotune_effort="audit")
        audit_eligible = TUNING.eligible_plan(audit_query, sm121)
        assert [c.num_stages for _, c in audit_eligible.candidates] == [2, 3, 4]

        rel_query = _replace(plain_query, has_factored_relative_bias=True)
        assert default_config(rel_query, sm121).num_stages == 4
        assert default_config(rel_query, sm120).num_stages == 4
        rel_off_eligible = TUNING.eligible_plan(
            _replace(rel_query, autotune_effort="off"), sm121
        )
        assert [c.num_stages for _, c in rel_off_eligible.candidates] == [4]
        rel_eligible = TUNING.eligible_plan(rel_query, sm121)
        assert [c.num_stages for _, c in rel_eligible.candidates] == [2, 3, 4]


@pytest.mark.parametrize("has_sinks", [False, True])
def test_paged_nvfp4_sm121_default_matches_4stage_and_reference_under_frozen_graph_replay(
    has_sinks,
):
    """Unoverridden default prefill matches explicit 4-stage and FP32 oracle under frozen replay."""
    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(20261209 + int(has_sinks))

    hq, hkv, d, page_size = 32, 4, 128, 128
    ctx, qlen = 512, 256
    tot = ctx + qlen
    num_pages = (tot + page_size - 1) // page_size

    writer = _prepare_kv_writer(hkv, d, page_size, device)
    k_cache = torch.empty(
        (num_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    v_cache = torch.empty(
        (num_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    k_scales = torch.empty(
        (num_pages, page_size, hkv, d // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_scales = torch.empty(
        (num_pages, page_size, hkv, d // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    k_raw = (torch.randn(tot, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    v_raw = (torch.randn(tot, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    slots = torch.arange(tot, dtype=torch.int64, device=device)
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )

    q = (torch.randn(qlen, hq, d, device=device) * 0.5).to(torch.bfloat16)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([tot], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    sinks = (
        torch.randn((qlen, hq), dtype=torch.float32, device=device) * 0.5
        if has_sinks
        else None
    )

    caps = paged_nvfp4.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=qlen,
        has_sinks=has_sinks,
        sink_layout="row" if has_sinks else "head",
        has_factored_relative_bias=False,
    )
    from dataclasses import replace as _replace

    default_plan = paged_nvfp4.plan(caps)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        default_cfg = default_plan.contract.default_config(
            default_plan.query, sess.device.identity
        )
        stage4_plan = paged_nvfp4.plan(
            caps, override=_replace(default_cfg, num_stages=4)
        )
        sess.prepare(
            (
                default_plan.request(
                    name="default",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                stage4_plan.request(
                    name="stage4",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        expected_stages = (
            3 if torch.cuda.get_device_capability(device) == (12, 1) else 4
        )
        assert default_plan.selection.config.num_stages == expected_stages
        assert stage4_plan.selection.config.num_stages == 4
        assert (
            default_plan.selection.config.split_kv
            == stage4_plan.selection.config.split_kv
        )

        sess.freeze()

        out_default = torch.full_like(q, float("nan"))
        out_stage4 = torch.full_like(q, float("nan"))
        scratch_default = _alloc_scratch(default_plan, device)
        scratch_stage4 = _alloc_scratch(stage4_plan, device)
        b_default = paged_nvfp4.bind(
            default_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_default,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=sinks,
            scratch=scratch_default,
        )
        b_stage4 = paged_nvfp4.bind(
            stage4_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_stage4,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=sinks,
            scratch=scratch_stage4,
        )

        g_default = torch.cuda.CUDAGraph()
        g_stage4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_default):
            paged_nvfp4.run(b_default)
        with torch.cuda.graph(g_stage4):
            paged_nvfp4.run(b_stage4)

        out_default.fill_(float("nan"))
        out_stage4.fill_(float("nan"))
        for buf in scratch_default + scratch_stage4:
            buf.fill_(0x7F)
        g_default.replay()
        g_stage4.replay()
        torch.cuda.synchronize()
        g_default.reset()
        g_stage4.reset()

    assert torch.isfinite(out_default).all()
    assert torch.isfinite(out_stage4).all()
    torch.testing.assert_close(out_default, out_stage4, rtol=0, atol=0)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q, k_deq, v_deq, page_table, cache_seqlens, cu_seqlens_q, sinks=sinks
    )
    rel_l2 = (
        (out_default.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    ).item()
    assert rel_l2 < 4e-2, f"unexpected rel_l2={rel_l2}"


def test_paged_nvfp4_sm121_d256_split_relbias_default_stages_cpu():
    """SM121 promotes D=256 split-KV factored relative bias to 3 stages except row-sinks+window."""
    from dataclasses import replace as _replace
    from types import SimpleNamespace

    from b12x.attention.paged_nvfp4._tuning import (
        TUNING,
        PagedNVFP4Query,
        default_config,
    )
    from b12x.preparation import DeviceIdentity

    sm121 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="nvidia gb10",
    )
    sm121_wrapped = SimpleNamespace(identity=sm121)
    sm121_no_sms = SimpleNamespace(compute_capability=(12, 1), sm_count=0)
    sm121_missing_sms = SimpleNamespace(compute_capability=(12, 1))
    sm120 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=170,
        product_name="nvidia geforce rtx 5090",
    )
    sm103 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(10, 3),
        sm_count=148,
        product_name="nvidia b300",
    )
    sm89 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(8, 9),
        sm_count=128,
        product_name="nvidia rtx 4090",
    )

    for kv_format, page_size, has_sinks, sink_layout, window_left in (
        ("nvfp4_4o6k", 128, False, "head", -1),
        ("nvfp4_4o6kv", 128, False, "head", -1),
        ("nvfp4_4o6k", 64, False, "head", -1),
        ("nvfp4_4o6k", 128, True, "head", -1),
        ("nvfp4_4o6k", 128, True, "head", 1024),
        ("nvfp4_4o6k", 128, True, "row", -1),
        ("nvfp4_4o6k", 128, False, "head", 1024),
    ):
        q = PagedNVFP4Query(
            kv_format=kv_format,
            num_q_heads=16,
            num_kv_heads=4,
            head_dim_qk=256,
            head_dim_vo=256,
            page_size=page_size,
            max_batch=1,
            max_q_per_req=64,
            window_left=window_left,
            causal=True,
            has_sinks=has_sinks,
            sink_layout=sink_layout,
            has_factored_relative_bias=True,
            autotune_effort="default",
        )
        cfg_sm121 = default_config(q, sm121)
        assert cfg_sm121.split_kv is True
        assert cfg_sm121.num_stages == 3
        assert default_config(q, sm121_wrapped) == cfg_sm121

        # Non-SM121 architectures, missing device, and sm_count=0 (no split_kv) stay at 4.
        for dev in (sm120, sm103, sm89, None, sm121_no_sms, sm121_missing_sms):
            cfg_other = default_config(q, dev)
            assert cfg_other.num_stages == 4
            TUNING.validate_config(q, cfg_other, dev)
            assert cfg_other in [cfg for _, cfg in TUNING.choices(q, dev)]

        # Contract invariants across all autotune efforts.
        all_pairs = [(stages, split) for stages in (2, 3, 4) for split in (False, True)]
        for effort, expected in (
            ("off", [(3, True)]),
            ("default", all_pairs),
            ("audit", all_pairs),
        ):
            eq = _replace(q, autotune_effort=effort)
            cfg_eq = default_config(eq, sm121)
            TUNING.validate_config(eq, cfg_eq, sm121)
            assert cfg_eq in [cfg for _, cfg in TUNING.choices(eq, sm121)]
            elig = TUNING.eligible_plan(eq, sm121)
            assert [(c.num_stages, c.split_kv) for _, c in elig.candidates] == expected

    # Guarded exclusions on SM121 that must remain at 4 stages:
    # 1. D=256 split-KV factored relative bias with row-layout sinks AND sliding window.
    q_row_win = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=128,
        max_batch=1,
        max_q_per_req=64,
        window_left=1024,
        causal=True,
        has_sinks=True,
        sink_layout="row",
        has_factored_relative_bias=True,
        autotune_effort="default",
    )
    cfg_row_win = default_config(q_row_win, sm121)
    assert cfg_row_win.split_kv is True
    assert cfg_row_win.num_stages == 4

    # 2. D=256 non-split (wave-filled) factored relative bias.
    q_nosplit = _replace(
        q_row_win,
        max_q_per_req=1024,
        has_sinks=False,
        sink_layout="head",
        window_left=-1,
    )
    cfg_nosplit = default_config(q_nosplit, sm121)
    assert cfg_nosplit.split_kv is False
    assert cfg_nosplit.num_stages == 4

    # 3. D=128 split-KV factored relative bias.
    q_d128_split = PagedNVFP4Query(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=1,
        max_q_per_req=64,
        window_left=-1,
        causal=True,
        has_sinks=False,
        sink_layout="head",
        has_factored_relative_bias=True,
        autotune_effort="default",
    )
    cfg_d128_split = default_config(q_d128_split, sm121)
    assert cfg_d128_split.split_kv is True
    assert cfg_d128_split.num_stages == 4


@pytest.mark.parametrize(
    ("kv_format", "has_sinks", "sink_layout", "window_left"),
    [
        ("nvfp4_4o6k", False, "head", -1),
        ("nvfp4_4o6kv", True, "head", 1024),
        ("nvfp4_4o6k", True, "row", -1),
        ("nvfp4_4o6k", True, "row", 1024),
    ],
)
def test_paged_nvfp4_sm121_d256_split_relbias_default_matches_4stage_and_reference(
    kv_format, has_sinks, sink_layout, window_left
):
    """Unoverridden D=256 split-KV factored relative bias matches explicit 4-stage and FP32 oracle."""
    from dataclasses import replace as _replace

    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(20261213 + int(has_sinks) * 7 + (window_left > 0) * 13)

    hq, hkv, d, page_size = 16, 4, 256, 128
    ctx, qlen = 1024, 64
    tot = ctx + qlen
    num_pages = (tot + page_size - 1) // page_size

    writer = _prepare(
        paged_kv_write.plan(
            paged_kv_write.Caps(
                device=device,
                num_kv_heads=hkv,
                head_dim_k=d,
                head_dim_v=d,
                page_size=page_size,
                kv_dtype=kv_format,
            )
        ),
        device,
    )
    k_cache = torch.empty(
        (num_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    v_cache = torch.empty(
        (num_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    k_scales = torch.empty(
        (num_pages, page_size, hkv, d // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_scales = torch.empty(
        (num_pages, page_size, hkv, d // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    k_raw = (torch.randn(tot, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    v_raw = (torch.randn(tot, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    slots = torch.arange(tot, dtype=torch.int64, device=device)
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )

    q = (torch.randn(qlen, hq, d, device=device) * 0.5).to(torch.bfloat16)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([tot], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    sinks = None
    if has_sinks:
        sink_shape = (qlen, hq) if sink_layout == "row" else (hq,)
        sinks = torch.randn(sink_shape, dtype=torch.float32, device=device) * 0.5
    rel_factors = (torch.randn((qlen, hq, 16), device=device) * 0.1).to(torch.bfloat16)
    rel_proj = (torch.randn((tot, 16), device=device) * 0.1).to(torch.bfloat16)

    caps = paged_nvfp4.Caps(
        device=device,
        kv_format=kv_format,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=qlen,
        window_left=window_left,
        has_sinks=has_sinks,
        sink_layout=sink_layout,
        has_factored_relative_bias=True,
    )
    default_plan = paged_nvfp4.plan(caps)

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        default_cfg = default_plan.contract.default_config(
            default_plan.query, sess.device.identity
        )
        stage4_plan = paged_nvfp4.plan(
            caps, override=_replace(default_cfg, num_stages=4)
        )
        sess.prepare(
            (
                default_plan.request(
                    name="default",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
                stage4_plan.request(
                    name="stage4",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                ),
            )
        )
        is_row_win = has_sinks and sink_layout == "row" and window_left >= 0
        expected_stages = (
            3
            if torch.cuda.get_device_capability(device) == (12, 1) and not is_row_win
            else 4
        )
        assert default_plan.selection.config.split_kv is True
        assert default_plan.selection.config.num_stages == expected_stages
        assert stage4_plan.selection.config.num_stages == 4
        assert (
            default_plan.selection.config.work_slots
            == stage4_plan.selection.config.work_slots
        )

        sess.freeze()

        out_default = torch.full_like(q, float("nan"))
        out_stage4 = torch.full_like(q, float("nan"))
        scratch_default = _alloc_scratch(default_plan, device)
        scratch_stage4 = _alloc_scratch(stage4_plan, device)
        b_default = paged_nvfp4.bind(
            default_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_default,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=sinks,
            relative_bias_factors=rel_factors,
            relative_bias_projection=rel_proj,
            scratch=scratch_default,
        )
        b_stage4 = paged_nvfp4.bind(
            stage4_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_stage4,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=sinks,
            relative_bias_factors=rel_factors,
            relative_bias_projection=rel_proj,
            scratch=scratch_stage4,
        )

        g_default = torch.cuda.CUDAGraph()
        g_stage4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_default):
            paged_nvfp4.run(b_default)
        with torch.cuda.graph(g_stage4):
            paged_nvfp4.run(b_stage4)

        out_default.fill_(float("nan"))
        out_stage4.fill_(float("nan"))
        for buf in scratch_default + scratch_stage4:
            buf.fill_(0x7F)
        g_default.replay()
        g_stage4.replay()
        torch.cuda.synchronize()
        g_default.reset()
        g_stage4.reset()

    assert torch.isfinite(out_default).all()
    assert torch.isfinite(out_stage4).all()
    torch.testing.assert_close(out_default, out_stage4, rtol=0, atol=0)

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q,
        k_deq,
        v_deq,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
        sinks=sinks,
        rel_factors=rel_factors,
        rel_proj=rel_proj,
    )
    rel_l2 = (
        (out_default.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    ).item()
    assert rel_l2 < 4e-2, f"unexpected rel_l2={rel_l2}"


def test_paged_nvfp4_tunable_stages_and_split_kv_parity_and_cuda_graph(tmp_path):
    """Materialized (num_stages in (3, 4), split_kv in (False, True)) pairs match FP32 reference under frozen replay and autotune."""
    from b12x.attention.paged_nvfp4._tuning import TUNING
    from b12x.preparation import FrozenMapping, autotune_effort

    from ..conftest import require_b12x

    device = require_b12x()
    torch.manual_seed(20261221)

    hq, hkv, d, page_size = 12, 2, 128, 128
    ctx, qlen = 1024, 256
    tot = ctx + qlen
    num_pages = (tot + page_size - 1) // page_size

    writer = _prepare_kv_writer(hkv, d, page_size, device)
    k_cache = torch.empty(
        (num_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    v_cache = torch.empty(
        (num_pages, page_size, hkv, d // 2), dtype=torch.uint8, device=device
    )
    k_scales = torch.empty(
        (num_pages, page_size, hkv, d // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    v_scales = torch.empty(
        (num_pages, page_size, hkv, d // 16),
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    k_raw = (torch.randn(tot, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    v_raw = (torch.randn(tot, hkv, d, device=device) * 0.5).to(torch.bfloat16)
    slots = torch.arange(tot, dtype=torch.int64, device=device)
    paged_kv_write.run(
        writer,
        key=k_raw,
        value=v_raw,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        slot_mapping=slots,
    )

    q = (torch.randn(qlen, hq, d, device=device) * 0.5).to(torch.bfloat16)
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cache_seqlens = torch.tensor([tot], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, qlen], dtype=torch.int32, device=device)
    sinks = torch.randn((qlen, hq), dtype=torch.float32, device=device) * 0.5
    rel_factors = (torch.randn((qlen, hq, 16), device=device) * 0.1).to(torch.bfloat16)
    rel_proj = (torch.randn((tot, 16), device=device) * 0.1).to(torch.bfloat16)

    caps = paged_nvfp4.Caps(
        device=device,
        kv_format="nvfp4_4o6k",
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=qlen,
        window_left=-1,
        has_sinks=True,
        sink_layout="row",
        has_factored_relative_bias=True,
    )

    pairs = [(3, False), (3, True), (4, False), (4, True)]
    outputs: dict[tuple[int, bool], torch.Tensor] = {}

    with PreparationSession(device=device, autotune=False, compile_workers=0) as sess:
        base_plan = paged_nvfp4.plan(caps)
        plans = {
            (stages, split): paged_nvfp4.plan(
                caps,
                override=TUNING.lower(
                    base_plan.query,
                    sess.device.identity,
                    FrozenMapping({"num_stages": stages, "split_kv": split}),
                ),
            )
            for stages, split in pairs
        }
        sess.prepare(
            tuple(
                plan.request(
                    name=f"s{stages}_split{int(split)}",
                    prepare_call=lambda _s: PreparedCall(run=lambda: None),
                )
                for (stages, split), plan in plans.items()
            )
        )
        sess.freeze()

        for (stages, split), plan in plans.items():
            assert plan.selection.config.num_stages == stages
            assert plan.selection.config.split_kv is split
            scratch = _alloc_scratch(plan, device)
            assert len(scratch) == (2 if split else 0)
            out = torch.full_like(q, float("nan"))
            binding = paged_nvfp4.bind(
                plan,
                q=q,
                k_cache=k_cache,
                k_scales=k_scales,
                v_cache=v_cache,
                v_scales=v_scales,
                output=out,
                page_table=page_table,
                cache_seqlens=cache_seqlens,
                cu_seqlens_q=cu_seqlens_q,
                attention_sink_bias=sinks,
                relative_bias_factors=rel_factors,
                relative_bias_projection=rel_proj,
                scratch=scratch,
            )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                paged_nvfp4.run(binding)
            out.fill_(float("nan"))
            for buf in scratch:
                buf.fill_(0x7F)
            graph.replay()
            torch.cuda.synchronize()
            graph.reset()
            assert torch.isfinite(out).all()
            outputs[(stages, split)] = out

    k_deq = _dequant_nvfp4_block16(k_cache, k_scales)
    v_deq = _dequant_nvfp4_block16(v_cache, v_scales)
    ref = _reference_attention(
        q,
        k_deq,
        v_deq,
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        sinks=sinks,
        rel_factors=rel_factors,
        rel_proj=rel_proj,
    )
    ref_norm = ref.float().norm().clamp_min(1e-6)
    for key, out in outputs.items():
        rel_l2 = ((out.float() - ref.float()).norm() / ref_norm).item()
        assert rel_l2 < 4e-2, f"{key} rel_l2={rel_l2}"

    torch.testing.assert_close(outputs[(3, False)], outputs[(4, False)], rtol=0, atol=0)
    torch.testing.assert_close(outputs[(3, True)], outputs[(4, True)], rtol=0, atol=0)
    split_delta = (
        (outputs[(3, True)].float() - outputs[(3, False)].float()).norm() / ref_norm
    ).item()
    split_cos = torch.nn.functional.cosine_similarity(
        outputs[(3, True)].float().flatten(),
        outputs[(3, False)].float().flatten(),
        dim=0,
    ).item()
    assert split_delta < 4e-2, f"split vs non-split rel_l2={split_delta}"
    assert split_cos > 0.9990, f"split vs non-split cos={split_cos}"

    # Verify live default-effort autotuning races > 1 candidate and matches reference.
    with autotune_effort("default"):
        tuned_plan = paged_nvfp4.plan(caps)

    def _bench_call(state):
        sc = [
            torch.empty(sp.nbytes, dtype=torch.uint8, device=sp.device)
            for sp in state.scratch_specs()
        ]
        out_tmp = torch.empty_like(q)
        binding = state.bind(
            plan=tuned_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_tmp,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=sinks,
            relative_bias_factors=rel_factors,
            relative_bias_projection=rel_proj,
            scratch=sc,
        )
        return PreparedCall(
            run=lambda b=binding: state.run(b),
            output=out_tmp,
            produce=lambda o=out_tmp: o.zero_(),
            owners=(out_tmp, *sc),
        )

    with PreparationSession(
        device=device, autotune=True, compile_workers=0, cache_dir=tmp_path
    ) as sess:
        eligible = TUNING.eligible_plan(tuned_plan.query, sess.device.identity)
        assert len(eligible.candidates) == 6
        sess.prepare(
            (
                tuned_plan.request(
                    name="paged_nvfp4_autotune",
                    prepare_call=_bench_call,
                    benchmark_call=_bench_call,
                ),
            )
        )
        assert tuned_plan.selection.config in [cfg for _, cfg in eligible.candidates]
        sess.freeze()
        out_tuned = torch.full_like(q, float("nan"))
        sc_tuned = _alloc_scratch(tuned_plan, device)
        b_tuned = paged_nvfp4.bind(
            tuned_plan,
            q=q,
            k_cache=k_cache,
            k_scales=k_scales,
            v_cache=v_cache,
            v_scales=v_scales,
            output=out_tuned,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            attention_sink_bias=sinks,
            relative_bias_factors=rel_factors,
            relative_bias_projection=rel_proj,
            scratch=sc_tuned,
        )
        paged_nvfp4.run(b_tuned)
        torch.cuda.synchronize()

    assert torch.isfinite(out_tuned).all()
    tuned_rel_l2 = ((out_tuned.float() - ref.float()).norm() / ref_norm).item()
    assert tuned_rel_l2 < 4e-2, f"autotuned rel_l2={tuned_rel_l2}"
