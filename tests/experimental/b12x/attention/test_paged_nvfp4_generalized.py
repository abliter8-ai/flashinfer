# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contract and SM120 GPU parity/graph tests for generalized paged NVFP4 KV.

Covers:
  - ``b12x.attention.paged_decode`` with ``tail_pages_per_request > 0``,
    ``page_size in (64, 128)``, ``head_dim in ((128, 128), (192, 128), (256, 256))``,
    and ``kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv")``.
  - Both readers with ``(512, 256)`` and ``(512, 512)`` and strided page planes.
  - ``b12x.attention.paged_nvfp4`` prefill with ``(128, 128)`` and ``(256, 256)``,
    ``PAGE_SIZES = (64, 128)``, ``KV_FORMATS = ("nvfp4_4o6k", "nvfp4_4o6kv")``,
    ``stage_rows=16`` & ``Q_FP8_MAX_D256=0.5`` for ``D=256``, and split-KV merge.
"""

from __future__ import annotations

import pytest
import torch

from b12x.attention import paged_decode, paged_nvfp4
from b12x.attention._shared.nvfp4 import is_nvfp4_kv_format, kv_stage_sizes
from b12x.preparation import PreparationSession, PreparedCall

requires_sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="requires SM120+ CUDA GPU",
)

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _quantize_nvfp4_block16(
    x: torch.Tensor, *, use_4o6: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., D]`` BF16/FP32 tensor into packed uint8 ``[..., D//2]`` + E4M3 scales ``[..., D//16]``."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % 16 == 0
    xf = x.float().reshape(-1, d // 16, 16)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    levels = torch.tensor(_E2M1_LEVELS, device=x.device, dtype=torch.float32)

    def _encode_with_denom(denom: float):
        sf = (amax / denom).clamp(min=1e-6, max=448.0).to(torch.float8_e4m3fn)
        sf_f = sf.float()
        scaled = (xf / sf_f).clamp(-6.0, 6.0)
        signs = (scaled < 0).to(torch.uint8)
        mag = scaled.abs()
        diffs = (mag.unsqueeze(-1) - levels).abs()
        idx = diffs.argmin(dim=-1).to(torch.uint8)
        code = (signs << 3) | idx
        deq = torch.where(signs.bool(), -levels[idx.long()], levels[idx.long()]) * sf_f
        err = (deq - xf).abs().mean(dim=-1, keepdim=True)
        return code, sf.view(torch.uint8).squeeze(-1), err

    code6, sf6, err6 = _encode_with_denom(6.0)
    if use_4o6:
        code4, sf4, err4 = _encode_with_denom(4.0)
        choose4 = err4 < err6
        code = torch.where(choose4, code4, code6)
        sf = torch.where(choose4.squeeze(-1), sf4, sf6)
    else:
        code, sf = code6, sf6

    code = code.reshape(*orig_shape[:-1], d // 2, 2)
    packed = (code[..., 0] & 0xF) | ((code[..., 1] & 0xF) << 4)
    scales = sf.reshape(*orig_shape[:-1], d // 16)
    return packed.contiguous(), scales.contiguous()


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
    tail_k_bf16: torch.Tensor | None = None,
    tail_v_bf16: torch.Tensor | None = None,
    tail_pages_per_request: int = 0,
    rel_bias_factors: torch.Tensor | None = None,
    rel_bias_projection: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 causal attention reference supporting asymmetric Dqk/Dvo, tails, and factored bias."""
    total_q, hq, dqk = q.shape
    page_size, hkv = k_bf16.shape[1], k_bf16.shape[2]
    dvo = v_bf16.shape[3]
    gqa = hq // hkv
    scale = dqk**-0.5
    out = torch.zeros((total_q, hq, dvo), dtype=q.dtype, device=q.device)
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
        k_pages = []
        v_pages = []
        tail_start_page = ctx // page_size
        for p in range(num_pages):
            if tail_pages_per_request > 0 and p >= tail_start_page:
                tp = b * tail_pages_per_request + (p - tail_start_page)
                k_pages.append(tail_k_bf16[tp])
                v_pages.append(tail_v_bf16[tp])
            else:
                pid = int(page_table[b, p].item())
                k_pages.append(k_bf16[pid])
                v_pages.append(v_bf16[pid])
        k_seq = torch.cat(k_pages, dim=0)[:seqlen].repeat_interleave(gqa, dim=1).float()
        v_seq = torch.cat(v_pages, dim=0)[:seqlen].repeat_interleave(gqa, dim=1).float()
        qb = q[qs:qe].float()
        logits = torch.einsum("qhd,khd->hqk", qb, k_seq) * scale

        q_pos = torch.arange(ctx, ctx + qlen, device=q.device)[:, None]
        k_pos = torch.arange(0, seqlen, device=q.device)[None, :]
        mask = k_pos <= q_pos
        if window_left >= 0:
            mask &= k_pos >= (q_pos - window_left)
        if rel_bias_factors is not None and rel_bias_projection is not None:
            extent = int(rel_bias_projection.shape[0])
            dist = q_pos - k_pos  # [qlen, seqlen]
            in_range = (dist >= 0) & (dist < extent)
            clamped = dist.clamp(0, extent - 1)
            # bias[q, h, k] = bf16(dot(factors[q, h], proj[dist]))
            fac = rel_bias_factors[qs:qe].float()  # [qlen, hq, R]
            proj = rel_bias_projection[clamped].float()  # [qlen, seqlen, R]
            bias = torch.einsum("qhr,qkr->hqk", fac, proj).to(torch.bfloat16).float()
            logits = logits + torch.where(
                in_range[None, :, :], bias, torch.zeros_like(bias)
            )

        logits = logits.masked_fill(~mask[None, :, :], float("-inf"))

        if sinks is not None:
            if sinks.ndim == 1:
                s_col = sinks[:, None, None].expand(hq, qlen, 1)
            else:
                s_col = sinks[qs:qe].t().unsqueeze(-1)
            ext_logits = torch.cat((logits, s_col.float()), dim=-1)
            probs = torch.softmax(ext_logits, dim=-1)[..., :-1]
            probs = torch.where(torch.isposinf(s_col), torch.zeros_like(probs), probs)
        else:
            probs = torch.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        ob = torch.einsum("hqk,khd->qhd", probs, v_seq)
        out[qs:qe] = ob.to(q.dtype)
    return out


def _prepare(decl, device: torch.device):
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


def _alloc_scratch(decl, device: torch.device):
    return [
        torch.empty(s.nbytes, dtype=torch.uint8, device=device)
        for s in decl.scratch_specs()
    ]


# ---------------------------------------------------------------------------
# CPU contract, SMEM, compile-key, and kernel-construction tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dvo", [256, 512])
@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("fmt", ["nvfp4_4o6k", "nvfp4_4o6kv"])
def test_nvfp4_qk512_eligibility(dvo, page_size, fmt):
    geometry = dict(
        num_q_heads=8,
        num_kv_heads=1,
        head_dim_qk=512,
        head_dim_vo=dvo,
        page_size=page_size,
    )
    assert paged_nvfp4.supports(**geometry, kv_format=fmt, max_q_per_req=4096)
    for width in (1, 8):
        assert paged_decode.supports(**geometry, kv_dtype=fmt, max_q_per_req=width)
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        assert not paged_decode.supports(**geometry, kv_dtype=dtype)
    for invalid in (
        dict(head_dim_vo=128),
        dict(head_dim_qk=384),
        dict(causal=False),
        dict(msa_block_sparse=True),
    ):
        assert not paged_decode.supports(**(geometry | invalid), kv_dtype=fmt)
        assert not paged_nvfp4.supports(**(geometry | invalid), kv_format=fmt)


@pytest.mark.parametrize("dvo", [256, 512])
def test_nvfp4_qk512_split_geometry_cpu(dvo):
    from dataclasses import replace
    from types import SimpleNamespace

    from b12x.attention.paged_decode import _tuning as dec
    from b12x.attention.paged_nvfp4 import _tuning as pre
    from b12x.attention.paged_nvfp4._prefill_kernel import (
        PagedNVFP4PrefillKernel,
        PagedNVFP4SplitMergeKernel,
    )

    geometry = dict(
        num_q_heads=2,
        num_kv_heads=2,
        head_dim_qk=512,
        head_dim_vo=dvo,
        page_size=128,
        max_batch=2,
        causal=True,
        window_left=-1,
        has_sinks=False,
    )
    fmt = "nvfp4_4o6k"
    tiles = dvo // 128
    query = dec.PagedDecodeQuery(
        **geometry,
        kv_dtype=fmt,
        max_q_per_req=8,
        descale_layout="tensor",
        sm_count=188,
    )
    decode = dec.default_config(query)
    assert decode.max_splits == 188 // (2 * 2 * tiles)

    # A single head per group exposes the different Q tile lengths at
    # (256, 256) and (512, 256). Forward and merge must partition identically.
    q = pre.PagedNVFP4Query(**geometry, kv_format=fmt, max_q_per_req=33)
    cfg = pre.default_config(q, SimpleNamespace(sm_count=188))
    assert cfg.split_kv and cfg.work_slots == 376 // (2 * tiles)
    with pytest.raises(ValueError, match="min_work_slots"):
        pre.validate_config(q, replace(cfg, work_slots=3))
    dims = dict(
        group_size=1,
        head_dim_qk=512,
        head_dim_vo=dvo,
        stage_rows=cfg.stage_rows,
    )
    forward = PagedNVFP4PrefillKernel(**dims, split_kv=True)
    merge = PagedNVFP4SplitMergeKernel(**dims)
    assert forward.q_tokens_per_cta == merge.q_tokens_per_cta == 32
    assert forward.vo_tiles * forward.head_dim_vo == merge.head_dim_vo == dvo
    assert 512 * forward.q_fp8_max * 448 < 65504
    assert forward.stage_bytes == (forward.k_warps + forward.v_warps) * 16 * 128
    assert cfg.partial_rows_capacity == cfg.work_slots * merge.q_tokens_per_cta
    with pytest.raises(ValueError, match="msa_block_sparse requires head_dim"):
        PagedNVFP4PrefillKernel(**dims, msa_block_sparse=True)


def _wide_inputs(width, dvo, page, device):
    # Noncontiguous planes, non-monotone physical pages and one inactive request.
    def plane(n):
        return torch.empty((3, page, 2, n + 16), device=device, dtype=torch.uint8)[
            ..., :n
        ]

    def rows(n):
        return torch.full(
            (width + 1, 16, n + 8), -32.0, device=device, dtype=torch.bfloat16
        )[..., :n]

    return dict(
        q=rows(512).normal_(std=0.5),
        output=rows(dvo),
        k_cache=plane(256).random_(256),
        v_cache=plane(dvo // 2).random_(256),
        k_scales=plane(32).random_(24, 40).view(torch.float8_e4m3fn),
        v_scales=plane(dvo // 16).random_(24, 40),
        page_table=torch.tensor([[2, 0], [-1, -1]], dtype=torch.int32, device=device),
        cache_seqlens=torch.tensor([page + 9, 0], dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor(
            [0, width, width + 1], dtype=torch.int32, device=device
        ),
    )


def _wide_reference(inputs, window):
    """Independent FP64 oracle: one causal softmax over complete 512-channel dots."""
    q = inputs["q"][:-1].double()
    length = int(inputs["cache_seqlens"][0])
    ids = inputs["page_table"][0].long()

    def unpack(side):
        x = _dequant_nvfp4_block16(inputs[f"{side}_cache"], inputs[f"{side}_scales"])
        return x[ids].flatten(0, 1)[:length].repeat_interleave(8, dim=1).double()

    scores = torch.einsum("thd,khd->htk", q, unpack("k")) * 512**-0.5
    pos = torch.arange(length, device=q.device)
    distance = pos[-len(q) :, None] - pos
    mask = distance < 0
    if window >= 0:
        mask |= distance > window
    p = scores.masked_fill(mask, -torch.inf).softmax(-1)
    return torch.einsum("htk,khd->thd", p, unpack("v"))


@pytest.mark.parametrize("dvo", [256, 512])
@pytest.mark.parametrize("width", [1, 8, 33])
def test_nvfp4_qk512_strided_binding_cpu(width, dvo):
    from b12x.attention.paged.reference import paged_attention_reference
    from b12x.attention.paged_decode import _preparation as dec
    from b12x.attention.paged_nvfp4 import _preparation as pre

    device = torch.device("cpu")
    args = dict(
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=512,
        head_dim_vo=dvo,
        page_size=128,
        max_batch=2,
        max_q_per_req=width,
        window_left=-1,
        causal=True,
        has_sinks=False,
        caller_owned_placeholders=True,
    )
    inputs = _wide_inputs(width, dvo, 128, device)
    if width <= 8:
        mod = dec
        query = dec.PagedDecodeQuery(
            **args, kv_dtype="nvfp4_4o6kv", descale_layout="tensor", sm_count=188
        )
        cfg = dec.TUNING.default_config(query, None)
        state = dec.PreparedPagedDecode(query, cfg, device, {}, None, None, None)
    else:
        mod = pre
        query = pre.PagedNVFP4Query(**args, kv_format="nvfp4_4o6kv")
        cfg = pre.PagedNVFP4Config(
            stage_rows=16, split_kv=True, work_slots=16, partial_rows_capacity=256
        )
        state = pre.PreparedPagedNVFP4(query, cfg, device, {}, None, None)
    mod.TUNING.validate_query(query, None)
    mod.TUNING.validate_config(query, cfg, None)
    specs = mod.scratch_specs(query, cfg, device)
    scratch = [torch.empty(s.nbytes, dtype=torch.uint8) for s in specs]
    binding = state.bind(plan=None, scratch=scratch, **inputs)
    partial = binding.o_part if width <= 8 else binding.split_o
    assert partial.shape[-1] == dvo and partial.data_ptr() == scratch[0].data_ptr()
    assert binding.softmax_scale == 512**-0.5
    for name in ("q", "k_cache", "v_cache", "output"):
        bound = getattr(binding, name)
        assert bound.stride() == inputs[name].stride()
        assert bound.data_ptr() == inputs[name].data_ptr()
    for name in ("v_scales", "k_scales"):
        bad = inputs[name][..., :-8]
        with pytest.raises(ValueError, match=name):
            state.bind(plan=None, scratch=scratch, **(inputs | {name: bad}))
    with pytest.raises(ValueError, match="scratch"):
        state.bind(plan=None, scratch=[scratch[0][:-1], *scratch[1:]], **inputs)

    # Exercise the FP64 oracle against the library's dense paged reference on CPU.
    out, _ = paged_attention_reference(
        inputs["q"][:-1].float(),
        _dequant_nvfp4_block16(inputs["k_cache"], inputs["k_scales"]),
        _dequant_nvfp4_block16(inputs["v_cache"], inputs["v_scales"]),
        inputs["page_table"][:1],
        inputs["cache_seqlens"][:1],
        inputs["cu_seqlens_q"][:2],
        softmax_scale=binding.softmax_scale,
    )
    torch.testing.assert_close(
        out.double(), _wide_reference(inputs, -1), atol=1e-6, rtol=1e-5
    )


@requires_sm120
@pytest.mark.parametrize("dvo", [256, 512])
@pytest.mark.parametrize("width", [1, 8, 33])
@pytest.mark.parametrize("page,window", [(64, 16), (128, -1)])
def test_nvfp4_qk512_graph_fp64(width, dvo, page, window):
    device = torch.device("cuda", torch.cuda.current_device())
    op = paged_decode if width <= 8 else paged_nvfp4
    fmt = "nvfp4_4o6kv" if page == 128 else "nvfp4_4o6k"
    caps = op.Caps(
        device=device,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim_qk=512,
        head_dim_vo=dvo,
        page_size=page,
        max_batch=2,
        max_q_per_req=width,
        window_left=window,
        **({"kv_dtype": fmt} if width <= 8 else {"kv_format": fmt}),
    )
    decl = _prepare(op.plan(caps), device)
    inputs = _wide_inputs(width, dvo, page, device)
    binding = op.bind(decl, scratch=_alloc_scratch(decl, device), **inputs)
    op.run(binding)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op.run(binding)
    for replay in (False, True):
        if replay:
            inputs["q"][..., 256:].neg_()
            inputs["page_table"][0, 0] = 1
            inputs["output"].fill_(-32.0)
            graph.replay()
        expected = _wide_reference(inputs, window)
        assert (inputs["output"][-1] == -32.0).all()
        actual = inputs["output"][:-1].double()
        for a, b in zip(actual.split(128, -1), expected.split(128, -1), strict=True):
            assert (a - b).norm() < (0.01 if width <= 8 else 0.08) * b.norm()


def test_paged_decode_nvfp4_generalized_contracts_and_smem_cpu():
    """Verify paged_decode supports D=(256,256)/(192,128)/(128,128), P=64/128, tail>0, 4o6k/4o6kv."""
    from b12x.attention.paged_decode._kernel import SMEM_LIMIT, PagedDecodeKernel
    from b12x.attention.paged_decode._preparation import (
        _FORWARD_OPERANDS,
        _compile_key,
        _nvfp4_scale_align,
        _operand_align,
    )
    from b12x.attention.paged_decode._tuning import (
        PagedDecodeQuery,
        _consumer_warps,
        _split_budget,
        _stage_bytes,
        default_config,
        validate_config,
        validate_query,
    )

    assert is_nvfp4_kv_format("nvfp4_4o6k")
    assert is_nvfp4_kv_format("nvfp4_4o6kv")
    assert not is_nvfp4_kv_format("float8_e4m3fn")
    assert kv_stage_sizes(16, 256, 256) == (2048, 256, 2048, 256, 4608)
    assert kv_stage_sizes(16, 192, 128) == (1536, 192, 1024, 128, 2880)
    assert kv_stage_sizes(16, 128, 128) == (1024, 128, 1024, 128, 2304)

    assert _nvfp4_scale_align(128) == 8
    assert _nvfp4_scale_align(192) == 4
    assert _nvfp4_scale_align(256) == 8

    for kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        for dqk, dvo in ((128, 128), (192, 128), (256, 256)):
            for page_size in (64, 128):
                for tail_pages in (0, 2):
                    assert paged_decode.supports(
                        num_q_heads=16,
                        num_kv_heads=4,
                        head_dim_qk=dqk,
                        head_dim_vo=dvo,
                        page_size=page_size,
                        kv_dtype=kv_dtype,
                        tail_pages_per_request=tail_pages,
                    )
                    q = PagedDecodeQuery(
                        kv_dtype=kv_dtype,
                        num_q_heads=16,
                        num_kv_heads=4,
                        head_dim_qk=dqk,
                        head_dim_vo=dvo,
                        page_size=page_size,
                        max_batch=8,
                        max_q_per_req=8,
                        window_left=128 if dqk == 256 else -1,
                        causal=True,
                        has_sinks=True,
                        descale_layout="tensor",
                        sm_count=188,
                        tail_pages_per_request=tail_pages,
                    )
                    validate_query(q)
                    if dvo == 256:
                        assert _consumer_warps(q) == 4
                    cfg = default_config(q, None)
                    validate_config(q, cfg, None)
                    assert (
                        _stage_bytes(q, cfg.stage_rows, cfg.num_stages) + 2048
                        <= SMEM_LIMIT
                    )

                    # Verify scale alignments match head dims (4B for 192, 8B for 128/256).
                    op_aligns = {
                        name: _operand_align(align, q)
                        for name, _, _, align in _FORWARD_OPERANDS
                    }
                    assert op_aligns["k_descale"] == _nvfp4_scale_align(dqk)
                    assert op_aligns["tail_k_scales"] == _nvfp4_scale_align(dqk)
                    assert op_aligns["v_descale"] == _nvfp4_scale_align(dvo)
                    assert op_aligns["tail_v_scales"] == _nvfp4_scale_align(dvo)

                    # Construct kernel on CPU to validate SMEM & invariants.
                    k = PagedDecodeKernel(
                        group_size=q.group_size,
                        max_q_per_req=q.max_q_per_req,
                        window_left=q.window_left,
                        has_sinks=q.has_sinks,
                        split_kv=cfg.split_kv,
                        stage_rows=cfg.stage_rows,
                        num_stages=cfg.num_stages,
                        min_tiles_per_split=cfg.min_tiles_per_split,
                        num_consumer_warps=_consumer_warps(q),
                        head_dim_qk=q.head_dim_qk,
                        head_dim_vo=q.head_dim_vo,
                        page_size=q.page_size,
                        head_splits=cfg.head_splits,
                        causal=q.causal,
                        kv_format=q.kv_dtype,
                        descale_layout=q.descale_layout,
                        has_relative_bias=q.has_relative_bias,
                        sink_layout=q.sink_layout,
                        tail_pages_per_request=q.tail_pages_per_request,
                    )
                    assert k.kv_nvfp4 is True
                    assert k.shared_storage_bytes + 2048 <= SMEM_LIMIT

    # _split_budget must respect SMEM occupancy limits: D=(256,256) NVFP4 CTAs
    # exceed half of SMEM_LIMIT (1 CTA/SM cap on SM12x), whereas D=(128,128) and
    # D=(192,128) fit 2 CTAs/SM with 4 consumer warps.
    for kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        for dqk, dvo, expected_splits in (
            (128, 128, 11),
            (192, 128, 11),
            (256, 256, 5),
        ):
            split_q = PagedDecodeQuery(
                kv_dtype=kv_dtype,
                num_q_heads=16,
                num_kv_heads=4,
                head_dim_qk=dqk,
                head_dim_vo=dvo,
                page_size=64,
                max_batch=8,
                max_q_per_req=1,
                window_left=-1,
                causal=True,
                has_sinks=False,
                descale_layout="tensor",
                sm_count=188,
                tail_pages_per_request=2,
            )
            split_cfg = default_config(split_q, None)
            assert _split_budget(split_q, split_cfg.head_splits) == expected_splits
            assert split_cfg.split_kv is True
            assert split_cfg.max_splits == expected_splits

    # Compile keys must distinguish tail_pages_per_request, page_size, and head dims.
    base_q = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        max_batch=4,
        max_q_per_req=8,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        tail_pages_per_request=0,
    )
    tail_q = PagedDecodeQuery(**{**base_q.__dict__, "tail_pages_per_request": 2})
    assert _compile_key(base_q, default_config(base_q)) != _compile_key(
        tail_q, default_config(tail_q)
    )

    # Unsupported contracts remain rejected.
    assert not paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=64,
        head_dim_vo=64,
        page_size=64,
        kv_dtype="nvfp4_4o6k",
    )
    assert not paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        kv_dtype="nvfp4_4o6kv",
        causal=False,
    )
    assert not paged_decode.supports(
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        kv_dtype="nvfp4_4o6k",
        descale_layout="head",
    )


def test_paged_decode_nvfp4_tail_scales_and_4o6kv_write_validation_cpu():
    """Verify CPU bind validation for NVFP4 tail_k_scales/tail_v_scales and write_kv guard."""
    from b12x.attention.paged_decode._preparation import PreparedPagedDecode
    from b12x.attention.paged_decode._tuning import PagedDecodeQuery, default_config

    q_tail = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6kv",
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=192,
        head_dim_vo=128,
        page_size=64,
        max_batch=2,
        max_q_per_req=4,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        tail_pages_per_request=2,
    )
    cfg = default_config(q_tail, None)
    dev = torch.device("cpu")
    state = PreparedPagedDecode(
        query=q_tail,
        config=cfg,
        device=dev,
        programs={},
        dummy_part=(
            torch.zeros((1, 8, 1, 128), dtype=torch.float32),
            torch.zeros((1, 8, 1), dtype=torch.float32),
        ),
        dummy_sinks=torch.zeros((8,), dtype=torch.float32),
        dummy_descale=torch.ones((1,), dtype=torch.float32),
    )

    # write_kv supports nvfp4_4o6kv: validates scales, handles empty writes, and dispatches.
    with pytest.raises(ValueError, match="k_scales and v_scales"):
        state.write_kv(
            key=torch.zeros((1, 2, 192), dtype=torch.bfloat16),
            value=torch.zeros((1, 2, 128), dtype=torch.bfloat16),
            k_cache=torch.zeros((2, 64, 2, 96), dtype=torch.uint8),
            v_cache=torch.zeros((2, 64, 2, 64), dtype=torch.uint8),
            slot_mapping=torch.zeros((1,), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="not FP8 k_scale/v_scale"):
        state.write_kv(
            key=torch.zeros((1, 2, 192), dtype=torch.bfloat16),
            value=torch.zeros((1, 2, 128), dtype=torch.bfloat16),
            k_cache=torch.zeros((2, 64, 2, 96), dtype=torch.uint8),
            v_cache=torch.zeros((2, 64, 2, 64), dtype=torch.uint8),
            slot_mapping=torch.zeros((1,), dtype=torch.int64),
            k_scale=torch.ones((1,), dtype=torch.float32),
            v_scale=torch.ones((1,), dtype=torch.float32),
            k_scales=torch.zeros((2, 64, 2, 12), dtype=torch.uint8),
            v_scales=torch.zeros((2, 64, 2, 8), dtype=torch.uint8),
        )
    # Empty slot_mapping is a capture-safe no-op for nvfp4_4o6kv.
    state.write_kv(
        key=torch.zeros((0, 2, 192), dtype=torch.bfloat16),
        value=torch.zeros((0, 2, 128), dtype=torch.bfloat16),
        k_cache=torch.zeros((2, 64, 2, 96), dtype=torch.uint8),
        v_cache=torch.zeros((2, 64, 2, 64), dtype=torch.uint8),
        slot_mapping=torch.zeros((0,), dtype=torch.int64),
        k_scales=torch.zeros((2, 64, 2, 12), dtype=torch.uint8),
        v_scales=torch.zeros((2, 64, 2, 8), dtype=torch.uint8),
    )

    # Create valid CPU tensors (aligned via torch.empty) and test bind validation.
    b, q_per_req, pages = 2, 4, 4
    q_t = torch.zeros((b * q_per_req, 8, 192), dtype=torch.bfloat16)
    out_t = torch.zeros((b * q_per_req, 8, 128), dtype=torch.bfloat16)
    kc = torch.zeros((pages, 64, 2, 96), dtype=torch.uint8)
    ks = torch.zeros((pages, 64, 2, 12), dtype=torch.uint8)
    vc = torch.zeros((pages, 64, 2, 64), dtype=torch.uint8)
    vs = torch.zeros((pages, 64, 2, 8), dtype=torch.uint8)
    tkc = torch.zeros((b * 2, 64, 2, 96), dtype=torch.uint8)
    tks = torch.zeros((b * 2, 64, 2, 12), dtype=torch.uint8)
    tvc = torch.zeros((b * 2, 64, 2, 64), dtype=torch.uint8)
    tvs = torch.zeros((b * 2, 64, 2, 8), dtype=torch.uint8)
    pt = torch.zeros((b, 4), dtype=torch.int32)
    lens = torch.tensor([70, 80], dtype=torch.int32)
    cu_q = torch.tensor([0, 4, 8], dtype=torch.int32)
    scratch = [
        torch.empty(s.nbytes, dtype=torch.uint8)
        for s in paged_decode.scratch_specs(q_tail, cfg, dev)
    ]

    # Missing tail scales rejected.
    with pytest.raises(ValueError, match="tail_k_scales"):
        state.bind(
            plan=None,
            scratch=scratch,
            q=q_t,
            k_cache=kc,
            v_cache=vc,
            output=out_t,
            page_table=pt,
            cache_seqlens=lens,
            cu_seqlens_q=cu_q,
            k_scales=ks,
            v_scales=vs,
            tail_k_cache=tkc,
            tail_v_cache=tvc,
        )

    # Full valid bind succeeds (including 12-byte 4B-aligned K scales!).
    binding = state.bind(
        plan=None,
        scratch=scratch,
        q=q_t,
        k_cache=kc,
        v_cache=vc,
        output=out_t,
        page_table=pt,
        cache_seqlens=lens,
        cu_seqlens_q=cu_q,
        k_scales=ks,
        v_scales=vs,
        tail_k_cache=tkc,
        tail_v_cache=tvc,
        tail_k_scales=tks,
        tail_v_scales=tvs,
    )
    assert binding.tail_k_scales.shape == (4, 64, 2, 12)
    assert binding.tail_v_scales.shape == (4, 64, 2, 8)

    # D=256 scale views with 8-byte (non-16-byte) base offset and padded head stride 24
    # must pass CPU bind validation (matching _nvfp4_scale_align(256) == 8 and ks_vec == 8).
    q_d256 = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6kv",
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=256,
        head_dim_vo=256,
        page_size=64,
        max_batch=2,
        max_q_per_req=4,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
        tail_pages_per_request=2,
    )
    cfg256 = default_config(q_d256, None)
    state256 = PreparedPagedDecode(
        query=q_d256,
        config=cfg256,
        device=dev,
        programs={},
        dummy_part=(
            torch.zeros((1, 8, 1, 256), dtype=torch.float32),
            torch.zeros((1, 8, 1), dtype=torch.float32),
        ),
        dummy_sinks=torch.zeros((8,), dtype=torch.float32),
        dummy_descale=torch.ones((1,), dtype=torch.float32),
    )
    raw_s = torch.zeros((4 * 64 * 2 * 24 + 16,), dtype=torch.uint8)
    # Offset by 8 bytes (NOT 16-byte aligned!) with head stride 24 (NOT 16-byte aligned!).
    ks_off8 = torch.as_strided(
        raw_s[8:], size=(4, 64, 2, 16), stride=(64 * 2 * 24, 2 * 24, 24, 1)
    )
    scratch256 = [
        torch.empty(s.nbytes, dtype=torch.uint8)
        for s in paged_decode.scratch_specs(q_d256, cfg256, dev)
    ]
    b256 = state256.bind(
        plan=None,
        scratch=scratch256,
        q=torch.zeros((b * q_per_req, 8, 256), dtype=torch.bfloat16),
        k_cache=torch.zeros((4, 64, 2, 128), dtype=torch.uint8),
        v_cache=torch.zeros((4, 64, 2, 128), dtype=torch.uint8),
        output=torch.zeros((b * q_per_req, 8, 256), dtype=torch.bfloat16),
        page_table=pt,
        cache_seqlens=lens,
        cu_seqlens_q=cu_q,
        k_scales=ks_off8,
        v_scales=ks_off8,
        tail_k_cache=torch.zeros((4, 64, 2, 128), dtype=torch.uint8),
        tail_v_cache=torch.zeros((4, 64, 2, 128), dtype=torch.uint8),
        tail_k_scales=ks_off8,
        tail_v_scales=ks_off8,
    )
    assert b256.tail_k_scales.stride(2) == 24


def test_paged_decode_nvfp4_4o6kv_write_kv_compile_and_dispatch_cpu(monkeypatch):
    """Verify compile_paged_decode compiles kv_write and write_kv dispatches for nvfp4_4o6kv."""
    from contextlib import nullcontext

    from b12x.attention.paged_decode import _preparation as pd_prep
    from b12x.attention.paged_decode._tuning import (
        TUNING,
        PagedDecodeQuery,
        default_config,
    )

    q_4o6kv = PagedDecodeQuery(
        kv_dtype="nvfp4_4o6kv",
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_qk=192,
        head_dim_vo=128,
        page_size=64,
        max_batch=2,
        max_q_per_req=4,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=188,
    )
    cfg = default_config(q_4o6kv, None)

    kv_write_calls = []
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(pd_prep, "current_cuda_stream", lambda: "fake-stream")
    monkeypatch.setattr(pd_prep, "b12x_compile", lambda *args, **kwargs: "fake-prog")

    def fake_compile_kv_write(**kwargs):
        kv_write_calls.append(kwargs)
        return "fake-kv-write-prog"

    monkeypatch.setattr(pd_prep, "compile_paged_kv_write", fake_compile_kv_write)

    from b12x.preparation.types import FrozenMapping

    compile_fn = getattr(
        pd_prep.compile_paged_decode, "__wrapped__", pd_prep.compile_paged_decode
    )
    programs = compile_fn(
        FrozenMapping(TUNING.encode_query(q_4o6kv)),
        FrozenMapping(cfg.to_dict()),
        0,
    )
    assert programs["kv_write"] == "fake-kv-write-prog"
    assert len(kv_write_calls) == 1
    assert kv_write_calls[0]["kv_dtype"] == "nvfp4_4o6kv"
    assert kv_write_calls[0]["head_dim_k"] == 192
    assert kv_write_calls[0]["head_dim_v"] == 128
    assert kv_write_calls[0]["page_size"] == 64

    dispatched = []
    monkeypatch.setattr(
        pd_prep, "_kernel_operand", lambda tensor, dt, align: (tensor.shape, dt, align)
    )
    monkeypatch.setattr(
        pd_prep, "run_compiled", lambda prog, args: dispatched.append((prog, args))
    )

    state = pd_prep.PreparedPagedDecode(
        query=q_4o6kv,
        config=cfg,
        device=torch.device("cpu"),
        programs=programs,
        dummy_part=(
            torch.zeros((1, 8, 1, 128), dtype=torch.float32),
            torch.zeros((1, 8, 1), dtype=torch.float32),
        ),
        dummy_sinks=torch.zeros((8,), dtype=torch.float32),
        dummy_descale=torch.ones((1,), dtype=torch.float32),
    )
    state.write_kv(
        key=torch.zeros((2, 2, 192), dtype=torch.bfloat16),
        value=torch.zeros((2, 2, 128), dtype=torch.bfloat16),
        k_cache=torch.zeros((2, 64, 2, 96), dtype=torch.uint8),
        v_cache=torch.zeros((2, 64, 2, 64), dtype=torch.uint8),
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        k_scales=torch.zeros((2, 64, 2, 12), dtype=torch.uint8),
        v_scales=torch.zeros((2, 64, 2, 8), dtype=torch.uint8),
    )
    assert len(dispatched) == 1
    prog, launch_args = dispatched[0]
    assert prog == "fake-kv-write-prog"
    assert len(launch_args) == 9
    assert int(launch_args[7]) == 2
    assert launch_args[8] == "fake-stream"


def test_paged_nvfp4_prefill_generalized_contracts_and_smem_cpu():
    """Verify paged_nvfp4 supports D=(128,128)/(256,256), P=64/128, 4o6k/4o6kv, stage_rows=16, Q_FP8_MAX=0.5."""
    from b12x.attention.paged_nvfp4._prefill_kernel import (
        Q_FP8_MAX,
        Q_FP8_MAX_D256,
        PagedNVFP4PrefillKernel,
        PagedNVFP4SplitMergeKernel,
        prefill_grid_geometry,
    )
    from b12x.attention.paged_nvfp4._tuning import (
        SMEM_HEADROOM_BYTES,
        SMEM_LIMIT,
        PagedNVFP4Query,
        _stage_bytes,
        default_config,
        default_stage_rows,
        validate_config,
        validate_query,
    )

    assert Q_FP8_MAX == 1.0
    assert Q_FP8_MAX_D256 == 0.5
    assert 256 * Q_FP8_MAX_D256 * 448.0 < 65504.0
    assert default_stage_rows(128, 128) == 32
    assert default_stage_rows(256, 256) == 16

    assert prefill_grid_geometry(8, 2, head_dim_vo=256) == (4, 16, 4)
    assert prefill_grid_geometry(2, 4, head_dim_vo=256) == (2, 32, 4)
    assert prefill_grid_geometry(1, 4, head_dim_vo=256) == (1, 64, 4)

    for kv_format in ("nvfp4_4o6k", "nvfp4_4o6kv"):
        for d in (128, 256):
            for page_size in (64, 128):
                assert paged_nvfp4.supports(
                    kv_format=kv_format,
                    num_q_heads=16,
                    num_kv_heads=4,
                    head_dim_qk=d,
                    head_dim_vo=d,
                    page_size=page_size,
                )
                q = PagedNVFP4Query(
                    kv_format=kv_format,
                    num_q_heads=16,
                    num_kv_heads=4,
                    head_dim_qk=d,
                    head_dim_vo=d,
                    page_size=page_size,
                    max_batch=2,
                    max_q_per_req=64,
                    window_left=-1,
                    causal=True,
                    has_sinks=True,
                )
                validate_query(q)
                cfg = default_config(q, type("Dev", (), {"sm_count": 188})())
                validate_config(q, cfg)
                assert cfg.stage_rows == (16 if d == 256 else 32)
                assert (
                    _stage_bytes(q, cfg.stage_rows, cfg.num_stages)
                    == cfg.num_stages * 8192
                )
                assert (
                    _stage_bytes(q, cfg.stage_rows, cfg.num_stages)
                    + SMEM_HEADROOM_BYTES
                    <= SMEM_LIMIT
                )
                k = PagedNVFP4PrefillKernel(
                    group_size=q.group_size,
                    window_left=q.window_left,
                    has_sinks=q.has_sinks,
                    sink_layout=q.sink_layout,
                    stage_rows=cfg.stage_rows,
                    num_stages=cfg.num_stages,
                    head_dim_qk=q.head_dim_qk,
                    head_dim_vo=q.head_dim_vo,
                    page_size=q.page_size,
                    split_kv=cfg.split_kv,
                )
                assert k.num_q_warps == (4 if d == 256 else 8)
                assert k.q_fp8_max == (0.5 if d == 256 else 1.0)
                assert k.stage_bytes == 8192
                m = PagedNVFP4SplitMergeKernel(
                    group_size=q.group_size,
                    window_left=q.window_left,
                    page_size=q.page_size,
                    stage_rows=cfg.stage_rows,
                    head_dim_vo=q.head_dim_vo,
                )
                assert m.d_chunks == d // 128

    # Asymmetric (192, 128) remains rejected for prefill.
    assert not paged_nvfp4.supports(
        kv_format="nvfp4_4o6k",
        num_q_heads=16,
        num_kv_heads=4,
        head_dim_qk=192,
        head_dim_vo=128,
        page_size=64,
    )


# ---------------------------------------------------------------------------
# SM120 GPU parity, private-tail poisoning, split-KV, and CUDA-graph tests
# ---------------------------------------------------------------------------


@requires_sm120
@pytest.mark.parametrize(
    "dqk,dvo,page_size,kv_dtype,window_left,has_sinks",
    [
        (512, 256, 64, "nvfp4_4o6k", 128, True),
        (512, 512, 128, "nvfp4_4o6kv", -1, True),
        (256, 256, 64, "nvfp4_4o6k", 128, True),
        (256, 256, 128, "nvfp4_4o6kv", -1, False),
        (192, 128, 64, "nvfp4_4o6k", -1, False),
        (128, 128, 64, "nvfp4_4o6kv", 64, True),
    ],
)
def test_paged_decode_nvfp4_generalized_gpu(
    dqk, dvo, page_size, kv_dtype, window_left, has_sinks
):
    """Compare both NVFP4 decode formats with dequantized causal attention."""
    torch.manual_seed(2026 + dqk + dvo + page_size)
    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv = 8, 2
    batch = 3
    q_lens = [1, 4, 2]
    seq_lens = [page_size * 2 + 19, page_size + 5, page_size * 3 + 7]
    max_q = max(q_lens)

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max_q,
        kv_dtype=kv_dtype,
        window_left=window_left,
        causal=True,
        has_sinks=has_sinks,
    )
    decl = _prepare(paged_decode.plan(caps), device)
    scratch = _alloc_scratch(decl, device)

    max_pages_per_req = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = batch * max_pages_per_req
    k_raw = (torch.randn(total_pages, page_size, hkv, dqk, device=device) * 0.4).to(
        torch.bfloat16
    )
    v_raw = (torch.randn(total_pages, page_size, hkv, dvo, device=device) * 0.4).to(
        torch.bfloat16
    )
    use_4o6_v = kv_dtype == "nvfp4_4o6kv"
    k_cache, k_scales = _quantize_nvfp4_block16(k_raw, use_4o6=True)
    v_cache, v_scales = _quantize_nvfp4_block16(v_raw, use_4o6=use_4o6_v)

    page_table = torch.zeros(
        (batch, max_pages_per_req), dtype=torch.int32, device=device
    )
    next_p = 0
    for b, sl in enumerate(seq_lens):
        npages = (sl + page_size - 1) // page_size
        page_table[b, :npages] = torch.arange(
            next_p, next_p + npages, dtype=torch.int32, device=device
        )
        next_p += npages

    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, dqk, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty((total_q, hq, dvo), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor(
        [0, q_lens[0], q_lens[0] + q_lens[1], total_q], dtype=torch.int32, device=device
    )
    sinks = (
        torch.randn(hq, dtype=torch.float32, device=device) * 0.5 if has_sinks else None
    )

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
    torch.cuda.synchronize()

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
    assert torch.isfinite(out).all()
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    max_err = (out.float() - ref.float()).abs().max().item()
    assert cos > 0.9995, f"cosine similarity {cos} too low"
    assert max_err < 0.03, f"max_err {max_err} too high"


@requires_sm120
@pytest.mark.parametrize(
    "dqk,dvo,page_size,kv_dtype",
    [
        (128, 128, 64, "nvfp4_4o6k"),
        (192, 128, 64, "nvfp4_4o6k"),
        (256, 256, 64, "nvfp4_4o6k"),
        (256, 256, 64, "nvfp4_4o6kv"),
        (256, 256, 128, "nvfp4_4o6k"),
        (512, 256, 64, "nvfp4_4o6k"),
        (512, 512, 128, "nvfp4_4o6kv"),
    ],
)
def test_paged_decode_nvfp4_private_tail_pages_gpu(dqk, dvo, page_size, kv_dtype):
    """Verify NVFP4 private tail pages read prefix from main cache and tail from private buffers."""
    torch.manual_seed(4096 + dqk + page_size + (1 if kv_dtype == "nvfp4_4o6kv" else 0))
    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv = 8, 2
    batch = 2
    tail_pages = 2
    q_lens = [4, 6]
    # Request 0 spans committed prefix + partial page + tail page boundary; Request 1 fits in tail.
    seq_lens = [page_size * 2 + 2, page_size - 2 + 6]
    max_q = 8

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max_q,
        kv_dtype=kv_dtype,
        causal=True,
        tail_pages_per_request=tail_pages,
    )
    decl = _prepare(paged_decode.plan(caps), device)
    scratch = _alloc_scratch(decl, device)

    prefix_pages = 4
    k_main_raw = (
        torch.randn(prefix_pages, page_size, hkv, dqk, device=device) * 0.4
    ).to(torch.bfloat16)
    v_main_raw = (
        torch.randn(prefix_pages, page_size, hkv, dvo, device=device) * 0.4
    ).to(torch.bfloat16)
    use_4o6_v = kv_dtype == "nvfp4_4o6kv"
    k_cache, k_scales = _quantize_nvfp4_block16(k_main_raw, use_4o6=True)
    v_cache, v_scales = _quantize_nvfp4_block16(v_main_raw, use_4o6=use_4o6_v)

    # Private tail buffers [batch * tail_pages, page_size, hkv, ...]
    k_tail_raw = (
        torch.randn(batch * tail_pages, page_size, hkv, dqk, device=device) * 0.4
    ).to(torch.bfloat16)
    v_tail_raw = (
        torch.randn(batch * tail_pages, page_size, hkv, dvo, device=device) * 0.4
    ).to(torch.bfloat16)
    tail_k_cache, tail_k_scales = _quantize_nvfp4_block16(k_tail_raw, use_4o6=True)
    tail_v_cache, tail_v_scales = _quantize_nvfp4_block16(v_tail_raw, use_4o6=use_4o6_v)

    # For D=256 nvfp4_4o6kv, also exercise 8-byte-aligned (non-16B-aligned) offset+padded scale views!
    if dqk == 256 and kv_dtype == "nvfp4_4o6kv":

        def _pad_scale_8b(s: torch.Tensor) -> torch.Tensor:
            p, ps, h, d = s.shape
            buf = torch.empty(
                (p * ps * h * 24 + 16,), dtype=torch.uint8, device=s.device
            )
            view = torch.as_strided(
                buf[8:], size=(p, ps, h, d), stride=(ps * h * 24, h * 24, 24, 1)
            )
            view.copy_(s)
            return view

        k_scales = _pad_scale_8b(k_scales)
        v_scales = _pad_scale_8b(v_scales)
        tail_k_scales = _pad_scale_8b(tail_k_scales)
        tail_v_scales = _pad_scale_8b(tail_v_scales)

    # Poison page_table at and beyond tail_start_page with out-of-bounds sentinel (-999)
    # to prove the kernel NEVER indexes mPageTable for page_idx >= tail_start_page!
    # Req 0: ctx = 2*P - 2 -> tail_start_page = 1 (only page 0 is in main cache).
    # Req 1: ctx = P - 2 -> tail_start_page = 0 (all pages live in private tail).
    page_table = torch.full((batch, 4), -999, dtype=torch.int32, device=device)
    page_table[0, 0] = 0

    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, dqk, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty((total_q, hq, dvo), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor(
        [0, q_lens[0], total_q], dtype=torch.int32, device=device
    )

    binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        tail_k_cache=tail_k_cache,
        tail_k_scales=tail_k_scales,
        tail_v_cache=tail_v_cache,
        tail_v_scales=tail_v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    paged_decode.run(binding)
    torch.cuda.synchronize()

    ref = _reference_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        tail_k_bf16=_dequant_nvfp4_block16(tail_k_cache, tail_k_scales),
        tail_v_bf16=_dequant_nvfp4_block16(tail_v_cache, tail_v_scales),
        tail_pages_per_request=tail_pages,
    )
    assert torch.isfinite(out).all()
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    max_err = (out.float() - ref.float()).abs().max().item()
    assert cos > 0.9995, f"tail cosine {cos} too low"
    assert max_err < 0.03, f"tail max_err {max_err} too high"


@requires_sm120
@pytest.mark.parametrize("force_split_kv", [False, True])
def test_paged_decode_nvfp4_long_split_window_tail_refresh_gpu(force_split_kv):
    """Exercise >32-page single-CTA pt_base refresh + ring wrap (split_kv=False) and split-KV + window + narrow prefix-only page_table (split_kv=True)."""
    from b12x.attention.paged_decode._tuning import PagedDecodeConfig

    torch.manual_seed(5555 + int(force_split_kv))
    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv, dqk, dvo, page_size = 8, 2, 256, 256, 64
    tail_pages = 2
    # 34 full prefix pages (2176 tokens) + 10 tail tokens across pages 34..35;
    # page_table width is strictly 34 (prefix-only!) so any OOB read for page >= 34 faults under memcheck.
    # Use window_left=2200 (> 32 * 64 = 2048) so single-CTA split_kv=False traverses all 35 pages
    # (guaranteeing the 32-page pt_base refresh AND stage ring-buffer wrap within one CTA).
    prefix_pages = 34
    q_len = 4
    seq_len = prefix_pages * page_size + 10
    ctx = seq_len - q_len  # 34*64 + 6 -> tail_start_page == 34
    assert ctx // page_size == prefix_pages
    window_left = 2200

    caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=dqk,
        head_dim_vo=dvo,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=q_len,
        kv_dtype="nvfp4_4o6kv",
        window_left=window_left,
        causal=True,
        tail_pages_per_request=tail_pages,
    )
    override = PagedDecodeConfig(
        split_kv=force_split_kv,
        max_splits=8 if force_split_kv else 1,
        head_splits=1,
        stage_rows=16,
        num_stages=4,
        min_tiles_per_split=4,
    )
    decl = _prepare(paged_decode.plan(caps, override=override), device)
    scratch = _alloc_scratch(decl, device)

    # Give each page distinct scale magnitudes to expose any ring-buffer scale reuse/CSE bug.
    page_gains = torch.linspace(0.15, 1.8, prefix_pages, device=device).view(
        -1, 1, 1, 1
    )
    k_main_raw = (
        torch.randn(prefix_pages, page_size, hkv, dqk, device=device) * page_gains
    ).to(torch.bfloat16)
    v_main_raw = (
        torch.randn(prefix_pages, page_size, hkv, dvo, device=device) * page_gains
    ).to(torch.bfloat16)
    k_cache, k_scales = _quantize_nvfp4_block16(k_main_raw, use_4o6=True)
    v_cache, v_scales = _quantize_nvfp4_block16(v_main_raw, use_4o6=True)

    k_tail_raw = (torch.randn(tail_pages, page_size, hkv, dqk, device=device) * 0.7).to(
        torch.bfloat16
    )
    v_tail_raw = (torch.randn(tail_pages, page_size, hkv, dvo, device=device) * 0.7).to(
        torch.bfloat16
    )
    tail_k_cache, tail_k_scales = _quantize_nvfp4_block16(k_tail_raw, use_4o6=True)
    tail_v_cache, tail_v_scales = _quantize_nvfp4_block16(v_tail_raw, use_4o6=True)

    # Narrow prefix-only page_table of width == prefix_pages (34 < 35 logical pages).
    page_table = torch.arange(prefix_pages, dtype=torch.int32, device=device).unsqueeze(
        0
    )
    q = (torch.randn(q_len, hq, dqk, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty((q_len, hq, dvo), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)

    binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=k_cache,
        k_scales=k_scales,
        v_cache=v_cache,
        v_scales=v_scales,
        tail_k_cache=tail_k_cache,
        tail_k_scales=tail_k_scales,
        tail_v_cache=tail_v_cache,
        tail_v_scales=tail_v_scales,
        output=out,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
    )
    paged_decode.run(binding)
    torch.cuda.synchronize()

    ref = _reference_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
        tail_k_bf16=_dequant_nvfp4_block16(tail_k_cache, tail_k_scales),
        tail_v_bf16=_dequant_nvfp4_block16(tail_v_cache, tail_v_scales),
        tail_pages_per_request=tail_pages,
    )
    assert torch.isfinite(out).all()
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    max_err = (out.float() - ref.float()).abs().max().item()
    assert cos > 0.9995, f"long tail cosine {cos} too low"
    assert max_err < 0.03, f"long tail max_err {max_err} too high"


@requires_sm120
@pytest.mark.parametrize(
    "d,page_size,kv_format,force_split_kv,window_left,has_sinks,has_rel_bias",
    [
        (512, 64, "nvfp4_4o6k", True, -1, True, True),
        (256, 64, "nvfp4_4o6k", False, -1, False, False),
        (256, 64, "nvfp4_4o6kv", True, -1, True, False),
        (256, 64, "nvfp4_4o6kv", False, -1, False, True),
        (256, 128, "nvfp4_4o6kv", False, 128, True, False),
        (128, 64, "nvfp4_4o6kv", True, -1, False, False),
    ],
)
def test_paged_nvfp4_prefill_generalized_gpu(
    d, page_size, kv_format, force_split_kv, window_left, has_sinks, has_rel_bias
):
    """Compare prefill with dequantized attention including split-KV and factored bias."""
    from b12x.attention.paged_nvfp4._tuning import PagedNVFP4Config

    torch.manual_seed(7000 + d + page_size + int(force_split_kv) + int(has_rel_bias))
    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv = 8, 2
    batch = 2
    q_lens = [37, 21]
    ctx_lens = [page_size * 2 + 11, page_size + 5]
    seq_lens = [c + ql for c, ql in zip(ctx_lens, q_lens, strict=True)]
    max_q = 64

    stage_rows = 16 if d >= 256 else 32
    override = PagedNVFP4Config(
        stage_rows=stage_rows,
        num_stages=4,
        split_kv=force_split_kv,
        work_slots=32 if force_split_kv else 0,
        partial_rows_capacity=512 if force_split_kv else 0,
    )
    caps = paged_nvfp4.Caps(
        device=device,
        kv_format=kv_format,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=batch,
        max_q_per_req=max_q,
        window_left=window_left,
        causal=True,
        has_sinks=has_sinks,
        has_factored_relative_bias=has_rel_bias,
    )
    decl = _prepare(paged_nvfp4.plan(caps, override=override), device)
    scratch = _alloc_scratch(decl, device)

    max_pages_per_req = max((sl + page_size - 1) // page_size for sl in seq_lens)
    total_pages = batch * max_pages_per_req
    k_raw = (torch.randn(total_pages, page_size, hkv, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    v_raw = (torch.randn(total_pages, page_size, hkv, d, device=device) * 0.4).to(
        torch.bfloat16
    )
    k_cache, k_scales = _quantize_nvfp4_block16(k_raw, use_4o6=True)
    v_cache, v_scales = _quantize_nvfp4_block16(
        v_raw, use_4o6=(kv_format == "nvfp4_4o6kv")
    )

    page_table = torch.zeros(
        (batch, max_pages_per_req), dtype=torch.int32, device=device
    )
    next_p = 0
    for b, sl in enumerate(seq_lens):
        npages = (sl + page_size - 1) // page_size
        page_table[b, :npages] = torch.arange(
            next_p, next_p + npages, dtype=torch.int32, device=device
        )
        next_p += npages

    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty((total_q, hq, d), dtype=torch.bfloat16, device=device)
    cache_seqlens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor(
        [0, q_lens[0], total_q], dtype=torch.int32, device=device
    )
    sinks = (
        torch.randn(hq, dtype=torch.float32, device=device) * 0.5 if has_sinks else None
    )
    rel_factors = (
        (torch.randn(total_q, hq, 16, device=device) * 0.25).to(torch.bfloat16)
        if has_rel_bias
        else None
    )
    rel_proj = (
        (torch.randn(96, 16, device=device) * 0.25).to(torch.bfloat16)
        if has_rel_bias
        else None
    )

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
    torch.cuda.synchronize()

    ref = _reference_attention(
        q,
        _dequant_nvfp4_block16(k_cache, k_scales),
        _dequant_nvfp4_block16(v_cache, v_scales),
        page_table,
        cache_seqlens,
        cu_seqlens_q,
        window_left=window_left,
        sinks=sinks,
        rel_bias_factors=rel_factors,
        rel_bias_projection=rel_proj,
    )
    assert torch.isfinite(out).all()
    # Magnitude-sensitive checks per 128-channel half (catches scale/normalization bugs cosine misses).
    for half in range(d // 128):
        o_h = out[..., half * 128 : (half + 1) * 128].float()
        r_h = ref[..., half * 128 : (half + 1) * 128].float()
        cos_h = torch.nn.functional.cosine_similarity(
            o_h.reshape(-1), r_h.reshape(-1), dim=0
        ).item()
        rel_l2 = (o_h - r_h).norm().item() / (r_h.norm().item() + 1e-6)
        max_err = (o_h - r_h).abs().max().item()
        assert cos_h > 0.997, f"half {half} prefill cosine {cos_h} too low"
        assert rel_l2 < 0.08, f"half {half} prefill rel_l2 {rel_l2} too high"
        assert max_err < 0.08, f"half {half} prefill max_err {max_err} too high"


@requires_sm120
@pytest.mark.parametrize("softmax_scale", [None, 1.0])
@pytest.mark.parametrize("d", [256, 512])
def test_paged_nvfp4_prefill_large_q_no_overflow_gpu(softmax_scale, d):
    """Verify factorized Q-scale restoration for large BF16 Q."""
    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv, page_size = 8, 2, 64
    caps = paged_nvfp4.Caps(
        device=device,
        kv_format="nvfp4_4o6k",
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=1,
        max_q_per_req=16,
        causal=True,
    )
    decl = _prepare(paged_nvfp4.plan(caps), device)
    scratch = _alloc_scratch(decl, device)

    # Zero K + constant exact V (= 1.5 across all channels) + finite BF16 Q with amax = 2**127.
    # Factorized restoration (dot * sm_scale_log2_q) * q_amax avoids materializing amax * sm_scale_log2_q = inf!
    k_raw = torch.zeros((1, page_size, hkv, d), dtype=torch.bfloat16, device=device)
    v_raw = torch.full((1, page_size, hkv, d), 1.5, dtype=torch.bfloat16, device=device)
    k_cache, k_scales = _quantize_nvfp4_block16(k_raw, use_4o6=True)
    v_cache, v_scales = _quantize_nvfp4_block16(v_raw, use_4o6=False)
    q = torch.full((4, hq, d), float(2.0**127), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(q)
    page_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    cache_seqlens = torch.tensor([4], dtype=torch.int32, device=device)
    cu_seqlens_q = torch.tensor([0, 4], dtype=torch.int32, device=device)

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
        softmax_scale=softmax_scale,
    )
    paged_nvfp4.run(binding)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), (
        f"large-Q D={d} prefill produced non-finite output"
    )
    assert (out.float() - 1.5).abs().max().item() < 0.05


@requires_sm120
def test_paged_nvfp4_generalized_cuda_graph_replay_gpu():
    """Verify CUDA-graph capture and mutated-input replay for D=256 P=64 decode(tail) + prefill(split)."""
    from b12x.attention.paged_nvfp4._tuning import PagedNVFP4Config

    torch.manual_seed(9090)
    device = torch.device("cuda", torch.cuda.current_device())
    hq, hkv, d, page_size = 8, 2, 256, 64

    # 1. Decode with private tail pages inside CUDA graph
    dec_caps = paged_decode.Caps(
        device=device,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=2,
        max_q_per_req=4,
        kv_dtype="nvfp4_4o6k",
        causal=True,
        tail_pages_per_request=2,
    )
    dec_decl = _prepare(paged_decode.plan(dec_caps), device)
    dec_scratch = _alloc_scratch(dec_decl, device)

    kc, ks = _quantize_nvfp4_block16(
        (torch.randn(4, page_size, hkv, d, device=device) * 0.4).to(torch.bfloat16),
        use_4o6=True,
    )
    vc, vs = _quantize_nvfp4_block16(
        (torch.randn(4, page_size, hkv, d, device=device) * 0.4).to(torch.bfloat16),
        use_4o6=False,
    )
    tkc, tks = _quantize_nvfp4_block16(
        (torch.randn(4, page_size, hkv, d, device=device) * 0.4).to(torch.bfloat16),
        use_4o6=True,
    )
    tvc, tvs = _quantize_nvfp4_block16(
        (torch.randn(4, page_size, hkv, d, device=device) * 0.4).to(torch.bfloat16),
        use_4o6=False,
    )
    pt = torch.tensor(
        [[0, 1, -1, -1], [2, -1, -1, -1]], dtype=torch.int32, device=device
    )
    seqlens = torch.tensor(
        [page_size * 2 + 3, page_size + 4], dtype=torch.int32, device=device
    )
    cu_q = torch.tensor([0, 2, 5], dtype=torch.int32, device=device)
    q = (torch.randn(5, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.empty_like(q)

    dec_binding = paged_decode.bind(
        dec_decl,
        scratch=dec_scratch,
        q=q,
        k_cache=kc,
        k_scales=ks,
        v_cache=vc,
        v_scales=vs,
        tail_k_cache=tkc,
        tail_k_scales=tks,
        tail_v_cache=tvc,
        tail_v_scales=tvs,
        output=out,
        page_table=pt,
        cache_seqlens=seqlens,
        cu_seqlens_q=cu_q,
    )
    paged_decode.run(dec_binding)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        paged_decode.run(dec_binding)
    q.mul_(0.7)
    seqlens.copy_(
        torch.tensor(
            [page_size * 2 + 5, page_size + 2], dtype=torch.int32, device=device
        )
    )
    g.replay()
    torch.cuda.synchronize()
    ref_dec = _reference_attention(
        q,
        _dequant_nvfp4_block16(kc, ks),
        _dequant_nvfp4_block16(vc, vs),
        pt,
        seqlens,
        cu_q,
        tail_k_bf16=_dequant_nvfp4_block16(tkc, tks),
        tail_v_bf16=_dequant_nvfp4_block16(tvc, tvs),
        tail_pages_per_request=2,
    )
    cos_dec = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref_dec.float().reshape(-1), dim=0
    ).item()
    assert cos_dec > 0.9995

    # 2. Prefill split-KV D=256 P=64 inside CUDA graph
    pre_caps = paged_nvfp4.Caps(
        device=device,
        kv_format="nvfp4_4o6kv",
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=2,
        max_q_per_req=64,
        causal=True,
    )
    pre_override = PagedNVFP4Config(
        stage_rows=16,
        num_stages=4,
        split_kv=True,
        work_slots=32,
        partial_rows_capacity=512,
    )
    pre_decl = _prepare(paged_nvfp4.plan(pre_caps, override=pre_override), device)
    pre_scratch = _alloc_scratch(pre_decl, device)

    pre_pt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    pre_seqlens = torch.tensor(
        [page_size + 20, page_size + 15], dtype=torch.int32, device=device
    )
    pre_cu_q = torch.tensor([0, 20, 35], dtype=torch.int32, device=device)
    pre_q = (torch.randn(35, hq, d, device=device) * 0.5).to(torch.bfloat16)
    pre_out = torch.empty_like(pre_q)

    pre_binding = paged_nvfp4.bind(
        pre_decl,
        scratch=pre_scratch,
        q=pre_q,
        k_cache=kc,
        k_scales=ks,
        v_cache=vc,
        v_scales=vs,
        output=pre_out,
        page_table=pre_pt,
        cache_seqlens=pre_seqlens,
        cu_seqlens_q=pre_cu_q,
    )
    paged_nvfp4.run(pre_binding)
    torch.cuda.synchronize()

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        paged_nvfp4.run(pre_binding)
    pre_q.mul_(0.8)
    g2.replay()
    torch.cuda.synchronize()
    ref_pre = _reference_attention(
        pre_q,
        _dequant_nvfp4_block16(kc, ks),
        _dequant_nvfp4_block16(vc, vs),
        pre_pt,
        pre_seqlens,
        pre_cu_q,
    )
    cos_pre = torch.nn.functional.cosine_similarity(
        pre_out.float().reshape(-1), ref_pre.float().reshape(-1), dim=0
    ).item()
    rel_l2_pre = (pre_out.float() - ref_pre.float()).norm().item() / (
        ref_pre.float().norm().item() + 1e-6
    )
    assert cos_pre > 0.997
    assert rel_l2_pre < 0.08


def _nvfp4_decode_query(**changes):
    from dataclasses import replace

    from b12x.attention.paged_decode import _tuning

    base = _tuning.PagedDecodeQuery(
        kv_dtype="nvfp4_4o6k",
        num_q_heads=32,
        num_kv_heads=2,
        head_dim_qk=128,
        head_dim_vo=128,
        page_size=128,
        max_batch=8,
        max_q_per_req=16,
        window_left=-1,
        causal=True,
        has_sinks=False,
        descale_layout="tensor",
        sm_count=170,
    )
    return replace(base, **changes)


@pytest.mark.parametrize("kv_dtype", ["nvfp4_4o6k", "nvfp4_4o6kv"])
@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "head_dim_qk", "max_q_per_req", "expected_hs"),
    [
        (32, 2, 128, 16, 4),
        (32, 2, 192, 16, 4),
        (24, 2, 128, 16, 4),
        (16, 2, 128, 16, 2),
        (32, 2, 128, 8, 2),
        (16, 2, 128, 8, 1),
        (32, 2, 128, 1, 1),
    ],
)
def test_nvfp4_wide_verify_prefers_four_consumer_warps(
    kv_dtype: str,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    max_q_per_req: int,
    expected_hs: int,
) -> None:
    from dataclasses import replace

    from b12x.attention.paged_decode import _tuning
    from b12x.preparation import DeviceIdentity

    sm120 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    for dev in (sm120, sm121, None):
        q = _nvfp4_decode_query(
            kv_dtype=kv_dtype,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            max_q_per_req=max_q_per_req,
            sm_count=dev.sm_count if dev is not None else 170,
        )
        assert _tuning._consumer_warps(q) == 4
        cfg = _tuning.TUNING.default_config(q, dev)
        from b12x.attention.paged_decode._preparation import _compile_key

        assert cfg.head_splits == expected_hs
        assert cfg.num_stages == 12
        assert ("num_consumer_warps", 4) in _compile_key(q, cfg)
        _tuning.validate_config(q, cfg, dev)
        if expected_hs > 1:
            bad = replace(cfg, head_splits=expected_hs // 2)
            with pytest.raises(ValueError, match="does not fit"):
                _tuning.validate_config(q, bad, dev)


@pytest.mark.parametrize(
    ("num_q_heads", "num_kv_heads", "expected_hs"),
    [
        (10, 2, 1),  # odd group_size=5, max_q=16 -> min_rows=80 > 64
        (20, 2, 2),  # even non-pow2 group_size=10, max_q=16 -> hs=2 gives 80 > 64
    ],
)
def test_nvfp4_consumer_warps_fallback_when_no_split_fits_four_warps(
    num_q_heads: int,
    num_kv_heads: int,
    expected_hs: int,
) -> None:
    from b12x.attention.paged_decode import _tuning

    q = _nvfp4_decode_query(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        max_batch=4,
        max_q_per_req=16,
    )
    assert _tuning._consumer_warps(q) == 8
    cfg = _tuning.TUNING.default_config(q)
    assert cfg.head_splits == expected_hs
    assert cfg.num_stages == 16
    _tuning.validate_config(q, cfg)


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn"])
def test_non_nvfp4_d128_retains_eight_consumer_warps(kv_dtype: str) -> None:
    from b12x.attention.paged_decode import _tuning

    q = _nvfp4_decode_query(kv_dtype=kv_dtype)
    assert _tuning._consumer_warps(q) == 8


@requires_sm120
@pytest.mark.parametrize("kv_dtype", ["nvfp4_4o6k", "nvfp4_4o6kv"])
def test_nvfp4_wide_verify_gqa16_q16_parity_and_graph(kv_dtype: str) -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(2026)

    hq, hkv, d, page_size = 32, 2, 128, 128
    max_batch, max_q = 4, 16
    caps = paged_decode.Caps(
        device=device,
        kv_dtype=kv_dtype,
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        max_batch=max_batch,
        max_q_per_req=max_q,
        window_left=-1,
        causal=True,
    )
    from b12x.preparation.types import require_prepared

    decl = _prepare(paged_decode.plan(caps), device)
    cfg = require_prepared(decl, "attention.paged_decode", device).config
    assert cfg.head_splits == 4
    assert cfg.num_stages == 12
    scratch = _alloc_scratch(decl, device)

    pages_per_req = 9
    num_pages = max_batch * pages_per_req
    k_bf16 = (torch.randn(num_pages, page_size, hkv, d, device=device) * 0.5).to(
        torch.bfloat16
    )
    v_bf16 = (torch.randn(num_pages, page_size, hkv, d, device=device) * 0.5).to(
        torch.bfloat16
    )
    kc, ks = _quantize_nvfp4_block16(k_bf16, use_4o6=True)
    vc, vs = _quantize_nvfp4_block16(v_bf16, use_4o6=(kv_dtype == "nvfp4_4o6kv"))

    # Ragged verify including full width=16, partial width=7, single token, and inactive row=0.
    q_lens = [16, 7, 1, 0]
    seqlens = torch.tensor([1025, 512, 130, 0], dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 16, 23, 24, 24], dtype=torch.int32, device=device)
    pt = torch.arange(num_pages, dtype=torch.int32, device=device).view(
        max_batch, pages_per_req
    )
    total_q = sum(q_lens)
    q = (torch.randn(total_q, hq, d, device=device) * 0.5).to(torch.bfloat16)
    out = torch.full(
        (total_q, hq, d), float("nan"), dtype=torch.bfloat16, device=device
    )

    binding = paged_decode.bind(
        decl,
        scratch=scratch,
        q=q,
        k_cache=kc,
        k_scales=ks,
        v_cache=vc,
        v_scales=vs,
        output=out,
        page_table=pt,
        cache_seqlens=seqlens,
        cu_seqlens_q=cu_q,
    )
    for buf in scratch:
        buf.view(torch.float32).fill_(float("nan"))
    paged_decode.run(binding)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        paged_decode.run(binding)
    q.mul_(0.85)
    out.fill_(float("nan"))
    for buf in scratch:
        buf.view(torch.float32).fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()

    assert torch.isfinite(out).all()
    ref = _reference_attention(
        q,
        _dequant_nvfp4_block16(kc, ks),
        _dequant_nvfp4_block16(vc, vs),
        pt,
        seqlens,
        cu_q,
    )
    cos = torch.nn.functional.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    max_err = (out.float() - ref.float()).abs().max().item()
    assert cos > 0.9995, f"{kv_dtype} cos={cos}"
    assert max_err < 0.03, f"{kv_dtype} max_err={max_err}"
