"""Regression tests for wave-balanced split-K planning above the 3-wave ceiling."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.attention import compressed_sparse_mla
from b12x.attention._shared.mla.compressed_reference import (
    compressed_sparse_mla_reference,
    pack_compressed_sparse_mla_kv_cache_reference,
    pack_deepseek_v41_cache_reference,
)
from b12x.attention._shared.mla.kernel import (
    _CEIL_WAVES_MAX,
    _dsv4_h16_auto,
    _wave_balanced_num_splits,
    plan_unified_decode_splits,
)
from b12x.attention.compressed_sparse_mla._tuning import TUNING, _split_config
from b12x.preparation import PreparationSession, PreparedCall, detect_device

from ..conftest import require_b12x

_SM_SCALE = 512**-0.5


def _reference_wave_balanced_within_ceiling(
    *, num_chunks: int, per_token_head: int, sm_count: int
) -> int:
    chunks_per_block = num_chunks
    best_gap = 2.0
    for cpb in range(1, num_chunks + 1):
        eff = (num_chunks + cpb - 1) // cpb
        active = per_token_head * eff
        ceil_w = (active + sm_count - 1) // sm_count
        if ceil_w > _CEIL_WAVES_MAX:
            continue
        gap = ceil_w - (active / sm_count)
        if gap < best_gap - 1e-6 or (gap < best_gap + 1e-6 and cpb > chunks_per_block):
            best_gap = gap
            chunks_per_block = cpb
    return (num_chunks + chunks_per_block - 1) // chunks_per_block


@pytest.mark.parametrize("sm_count", (48, 170, 188))
@pytest.mark.parametrize("num_chunks", (1, 2, 10, 32, 40, 128))
def test_wave_balanced_num_splits_preserves_in_ceiling_and_unsplit_above_ceiling(
    sm_count: int,
    num_chunks: int,
) -> None:
    max_in_ceiling = _CEIL_WAVES_MAX * sm_count
    for per_token_head in (
        1,
        2,
        4,
        sm_count // 2,
        sm_count,
        sm_count + 1,
        2 * sm_count,
        max_in_ceiling - 1,
        max_in_ceiling,
    ):
        expected = _reference_wave_balanced_within_ceiling(
            num_chunks=num_chunks,
            per_token_head=per_token_head,
            sm_count=sm_count,
        )
        assert (
            _wave_balanced_num_splits(
                num_chunks=num_chunks,
                per_token_head=per_token_head,
                sm_count=sm_count,
            )
            == expected
        )

    for per_token_head in (
        max_in_ceiling + 1,
        max_in_ceiling + 2,
        4 * sm_count,
        5 * sm_count + 16,
        8 * sm_count,
        11 * sm_count,
    ):
        assert (
            _wave_balanced_num_splits(
                num_chunks=num_chunks,
                per_token_head=per_token_head,
                sm_count=sm_count,
            )
            == 1
        )


@pytest.mark.parametrize(
    ("sm_count", "num_tokens", "h_blocks", "topk", "extra_topk", "want_chunks"),
    [
        (48, 73, 2, 0, 2048, 32),
        (48, 128, 2, 0, 2048, 32),
        (48, 37, 4, 512, 2048, 40),
        (48, 64, 4, 512, 2048, 40),
        (48, 19, 8, 512, 2048, 40),
        (170, 64, 8, 512, 2048, 40),
        (188, 71, 8, 512, 2048, 40),
        (188, 142, 4, 512, 2048, 40),
    ],
)
def test_plan_unified_decode_splits_unsplit_above_wave_ceiling(
    sm_count: int,
    num_tokens: int,
    h_blocks: int,
    topk: int,
    extra_topk: int,
    want_chunks: int,
) -> None:
    num_chunks, num_splits, chunks_per_split = plan_unified_decode_splits(
        topk=topk,
        extra_topk=extra_topk,
        max_chunks=256,
        num_tokens=num_tokens,
        h_blocks=h_blocks,
        sm_count=sm_count,
    )
    assert (num_chunks, num_splits, chunks_per_split) == (want_chunks, 1, want_chunks)

    # Explicit overrides still take precedence above the wave ceiling.
    nc_f, ns_f, cps_f = plan_unified_decode_splits(
        topk=topk,
        extra_topk=extra_topk,
        max_chunks=256,
        forced_num_splits=4,
        num_tokens=num_tokens,
        h_blocks=h_blocks,
        sm_count=sm_count,
    )
    assert (nc_f, ns_f, cps_f) == (want_chunks, 4, (want_chunks + 3) // 4)


def test_dsv4_h16_auto_preplan_above_wave_ceiling() -> None:
    # Above 3*sm_count on the H8 pre-plan, h8_splits is now 1 instead of num_chunks.
    # Preserving H16 for num_chunks >= 2 when h8_ctas > 3*sm_count prevents an
    # unintended H16 -> H8 downgrade on reachable 48-SM GB10 (num_chunks == 2)
    # and 65-85-SM SM120 (2 <= num_chunks <= 23) shapes, while leaving num_chunks == 1
    # and all in-ceiling shapes unchanged.
    _, h8_splits_gb10_long, _ = plan_unified_decode_splits(
        topk=512,
        extra_topk=2048,
        max_chunks=256,
        num_tokens=37,
        h_blocks=8,
        sm_count=48,
    )
    assert h8_splits_gb10_long == 1
    assert _dsv4_h16_auto(
        rows=37, heads=64, num_chunks=40, h8_num_splits=h8_splits_gb10_long, sm_count=48
    )

    # Reachable GB10 DSV4 num_chunks == 2 shape (H=64, M=24 -> 192 H8 CTAs > 144, <= 256).
    _, h8_splits_gb10_short, _ = plan_unified_decode_splits(
        topk=128, extra_topk=0, max_chunks=256, num_tokens=24, h_blocks=8, sm_count=48
    )
    assert h8_splits_gb10_short == 1
    assert _dsv4_h16_auto(
        rows=24, heads=64, num_chunks=2, h8_num_splits=h8_splits_gb10_short, sm_count=48
    )

    # 84-SM SM120 shape in (3*84=252, 256] with 2 <= num_chunks <= 23 stays H16.
    _, h8_splits_84sm, _ = plan_unified_decode_splits(
        topk=1024, extra_topk=0, max_chunks=256, num_tokens=32, h_blocks=8, sm_count=84
    )
    assert h8_splits_84sm == 1
    assert _dsv4_h16_auto(
        rows=32, heads=64, num_chunks=16, h8_num_splits=h8_splits_84sm, sm_count=84
    )

    # 188-SM SM120 shape with num_chunks == 2 exercises h8_ctas > 256 (not num_chunks >= 24).
    _, h8_splits_sm120, _ = plan_unified_decode_splits(
        topk=128, extra_topk=0, max_chunks=256, num_tokens=71, h_blocks=16, sm_count=188
    )
    assert h8_splits_sm120 == 1
    assert _dsv4_h16_auto(
        rows=71, heads=128, num_chunks=2, h8_num_splits=h8_splits_sm120, sm_count=188
    )

    # Single-chunk (num_chunks == 1) and in-ceiling shapes remain unchanged from main.
    assert not _dsv4_h16_auto(
        rows=24, heads=64, num_chunks=1, h8_num_splits=1, sm_count=48
    )
    assert not _dsv4_h16_auto(
        rows=16, heads=64, num_chunks=2, h8_num_splits=1, sm_count=48
    )


def _prepare_and_bind(session, plan, bind_args, run_args, output):
    def prepare_call(state):
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
        trial_out = torch.empty_like(output)
        binding = state.bind_for_preparation(scratch=scratch, **bind_args)
        return PreparedCall(
            run=lambda: state.run(binding, **run_args, out=trial_out),
            output=trial_out,
            owners=(scratch, binding),
        )

    session.prepare(
        (plan.request(name="compressed-mla-wave-fix", prepare_call=prepare_call),)
    )
    (spec,) = plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=output.device)
    return compressed_sparse_mla.bind(plan, scratch=scratch, **bind_args), scratch


@pytest.mark.parametrize(
    (
        "cache_format",
        "compute_mode",
        "heads",
        "rows",
        "swa_width",
        "indexed_width",
        "use_sink",
        "return_lse",
    ),
    [
        ("deepseek_v41", "bf16", 32, 80, 0, 2048, False, False),
        ("deepseek_v41", "bf16", 64, 40, 256, 512, True, True),
        ("deepseek_v41", "fp8", 64, 40, 256, 512, False, True),
        ("deepseek_v4", "fp8", 64, 40, 512, 0, False, True),
    ],
)
@torch.inference_mode()
def test_compressed_sparse_mla_above_wave_ceiling_direct_output_parity_and_cudagraph(
    cache_format: str,
    compute_mode: str,
    heads: int,
    rows: int,
    swa_width: int,
    indexed_width: int,
    use_sink: bool,
    return_lse: bool,
) -> None:
    device = require_b12x()
    identity = detect_device(device).identity
    min_rows = (_CEIL_WAVES_MAX * identity.sm_count) // (heads // 16) + 1
    rows = max(rows, min_rows)

    page_size = 64
    num_swa_pages = max(2, (max(swa_width, 64) + page_size - 1) // page_size + 2)
    num_idx_pages = max(2, (max(indexed_width, 64) + page_size - 1) // page_size + 2)
    gen = torch.Generator(device=device).manual_seed(20261212 + heads + rows)
    group_scales = torch.linspace(0.05, 0.5, 32, device=device).repeat_interleave(16)

    if cache_format == "deepseek_v41":
        swa_kv = (
            torch.randn((num_swa_pages * page_size, 512), device=device, generator=gen)
            * group_scales
        ).bfloat16()
        swa_packed = pack_deepseek_v41_cache_reference(
            swa_kv, page_size=page_size, cache_kind="swa"
        )
        swa_cache = torch.empty(
            (num_swa_pages + 1, swa_packed.shape[1]), device=device, dtype=torch.uint8
        )
        swa_cache[0].fill_(0)
        swa_cache[1 : 1 + num_swa_pages].copy_(swa_packed[:num_swa_pages])

        idx_kv = (
            torch.randn((num_idx_pages * page_size, 512), device=device, generator=gen)
            * group_scales.flip(0)
        ).bfloat16()
        idx_packed = pack_deepseek_v41_cache_reference(
            idx_kv, page_size=page_size, cache_kind="indexed"
        )
        idx_cache = torch.empty(
            (num_idx_pages + 1, idx_packed.shape[1]), device=device, dtype=torch.uint8
        )
        idx_cache[0].fill_(0)
        idx_cache[1 : 1 + num_idx_pages].copy_(idx_packed[:num_idx_pages])
    else:
        swa_kv = (
            torch.randn((num_swa_pages * page_size, 448), device=device, generator=gen)
            * 0.2
        ).bfloat16()
        k_rope = (
            torch.randn((num_swa_pages * page_size, 64), device=device, generator=gen)
            * 0.1
        ).bfloat16()
        swa_packed = pack_compressed_sparse_mla_kv_cache_reference(
            swa_kv, k_rope, page_size=page_size
        )
        swa_cache = torch.empty(
            (num_swa_pages + 1, swa_packed.shape[1]),
            device=device,
            dtype=swa_packed.dtype,
        )
        swa_cache[0].fill_(0)
        swa_cache[1 : 1 + num_swa_pages].copy_(swa_packed[:num_swa_pages])
        idx_cache = None

    q = (
        torch.randn(
            (rows, heads, 512), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.15
    ).contiguous()
    out_eager = torch.full_like(q, float("nan"))
    out_graph = torch.full_like(q, float("nan"))

    if swa_width > 0:
        swa_indices = (
            (torch.arange(swa_width, device=device, dtype=torch.int32) + page_size)
            .repeat(rows, 1)
            .contiguous()
        )
    else:
        swa_indices = torch.empty((rows, 0), device=device, dtype=torch.int32)
    swa_lengths = torch.full((rows,), swa_width, dtype=torch.int32, device=device)
    if swa_width > 0:
        swa_lengths[0] = 0
        swa_lengths[1] = min(65, swa_width)

    idx_pages_needed = max(1, (indexed_width + page_size - 1) // page_size)
    has_idx = indexed_width > 0
    indexed_indices = (
        torch.arange(indexed_width, device=device, dtype=torch.int32)
        .repeat(rows, 1)
        .contiguous()
        if has_idx
        else None
    )
    indexed_lengths = (
        torch.full((rows,), indexed_width, dtype=torch.int32, device=device)
        if has_idx
        else None
    )
    if has_idx:
        indexed_lengths[0] = 0
        indexed_lengths[1] = min(65, indexed_width)
    indexed_page_table = (
        torch.arange(1, idx_pages_needed + 1, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
        if (has_idx and cache_format == "deepseek_v41")
        else None
    )
    attn_sink = (
        torch.linspace(-1.0, 0.5, heads, device=device, dtype=torch.float32)
        if use_sink
        else None
    )

    caps = compressed_sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=swa_width + indexed_width,
        swa_width=swa_width,
        indexed_width=indexed_width,
        max_page_table_width=idx_pages_needed,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        cache_format=cache_format,
        mode="decode",
        use_cuda_graph=True,
    )
    inv = compressed_sparse_mla.invocation_from_tensors(
        q=q,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=attn_sink,
        out=out_eager,
        return_lse=return_lse,
        lse_scale="natural",
    )
    plan = compressed_sparse_mla.plan(caps, invocation=inv)
    default_cfg = TUNING.default_config(plan.query, identity)
    split = _split_config(plan.query, 256)
    override_cfg = replace(
        default_cfg,
        single_pass=False,
        max_chunks_per_row=split.num_chunks,
        split_chunk_size=split.chunk_size,
        v41_compute_mode=(
            compute_mode
            if cache_format == "deepseek_v41"
            else default_cfg.v41_compute_mode
        ),
        swa32_pipe=False,
    )
    if override_cfg != default_cfg:
        plan = compressed_sparse_mla.plan(caps, invocation=inv, override=override_cfg)

    bind_args = dict(
        q=q,
        swa_indices=swa_indices,
        swa_lengths=swa_lengths,
        indexed_indices=indexed_indices,
        indexed_lengths=indexed_lengths,
        indexed_page_table=indexed_page_table,
    )
    run_args = dict(
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=attn_sink,
        sm_scale=_SM_SCALE,
        return_lse=return_lse,
        lse_scale="natural",
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        binding, _scratch = _prepare_and_bind(
            session, plan, bind_args, run_args, out_eager
        )
        launch = plan.prepared.state.launch
        assert launch.num_splits == 1
        assert launch.direct_output is True

        res_eager = compressed_sparse_mla.run(
            plan=plan, binding=binding, **run_args, out=out_eager
        )
        torch.cuda.synchronize()
        lse_eager = res_eager[1].clone() if return_lse else None
        assert torch.isfinite(out_eager).all()

        mapped_idx = indexed_indices + page_size if has_idx else None
        ref_out, ref_lse = compressed_sparse_mla_reference(
            q,
            swa_cache,
            swa_indices,
            swa_lengths,
            sm_scale=_SM_SCALE,
            swa_page_size=page_size,
            extra_k_cache=idx_cache,
            extra_indices=mapped_idx,
            extra_topk_lengths=indexed_lengths,
            extra_page_size=page_size if has_idx else None,
            attn_sink=attn_sink,
            cache_format=cache_format,
            return_lse=True,
        )
        tol = 5e-2 if compute_mode == "fp8" else 2e-2
        torch.testing.assert_close(
            out_eager.float(), ref_out.float(), atol=tol, rtol=tol
        )
        if return_lse:
            valid = (swa_lengths > 0) | (
                indexed_lengths > 0
                if has_idx
                else torch.zeros_like(swa_lengths, dtype=torch.bool)
            )
            torch.testing.assert_close(
                lse_eager[valid], ref_lse[valid], atol=tol, rtol=tol
            )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res_graph = compressed_sparse_mla.run(
                plan=plan, binding=binding, **run_args, out=out_graph
            )
        q.copy_(
            torch.randn(q.shape, dtype=torch.bfloat16, device=device, generator=gen)
            * 0.15
        )
        if swa_width > 0:
            swa_lengths.fill_(swa_width // 2)
            swa_lengths[0] = 0
        if has_idx:
            indexed_lengths.fill_(indexed_width // 2)
            indexed_lengths[0] = 0
            indexed_lengths[2] = min(130, indexed_width)
        out_graph.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        graph_out_copy = out_graph.clone()
        graph_lse_copy = res_graph[1].clone() if return_lse else None

        out_eager.fill_(float("nan"))
        res_eager2 = compressed_sparse_mla.run(
            plan=plan, binding=binding, **run_args, out=out_eager
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(graph_out_copy, out_eager, atol=0.0, rtol=0.0)
        if return_lse:
            torch.testing.assert_close(
                graph_lse_copy, res_eager2[1], atol=0.0, rtol=0.0
            )
