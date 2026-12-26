"""CPU and SM120 GPU regression tests for sparse_mla lse_scale across decode and extend modes."""

from __future__ import annotations

import math

import pytest
import torch

from b12x._lib.compile_plan import compile_only_launches
from b12x.attention import sparse_mla
from b12x.attention._shared.mla.api import (
    sparse_mla_decode_forward,
    sparse_mla_extend_forward,
)
from b12x.attention._shared.mla.reference import (
    pack_mla_kv_cache_reference,
    sparse_mla_reference,
)
from b12x.attention._shared.mla.traits import ModelType, ScaleFormat
from b12x.attention.sparse_mla._preparation import (
    _SparseMlaState,
    _query_from_caps,
)
from b12x.attention.sparse_mla._scratch import plan_sparse_mla_scratch
from b12x.preparation import FrozenMapping, PreparationSession, PreparedCall

from ..conftest import require_b12x

_LN2 = math.log(2.0)
_NOPE_DIM = 512
_ROPE_DIM = 64
_HEAD_DIM = _NOPE_DIM + _ROPE_DIM
_V_HEAD_DIM = _NOPE_DIM
_SM_SCALE = _HEAD_DIM**-0.5
_GLM_FP8_RECORD_BYTES = 656

_ALLOCATOR_COUNTERS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
)


# ---------------------------------------------------------------------------
# CPU contract tests (no GPU required)
# ---------------------------------------------------------------------------


def test_sparse_mla_caps_rejects_invalid_lse_scale() -> None:
    with pytest.raises(ValueError, match="lse_scale must be 'base2' or 'natural'"):
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=16,
            max_q_rows=4,
            max_width=512,
            softmax_scale=_SM_SCALE,
            kv_dtype=torch.uint8,
            mode="extend",
            lse_scale="bogus",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("mode", ["decode", "extend"])
def test_shared_sparse_mla_forward_rejects_invalid_lse_scale(mode: str) -> None:
    q = torch.zeros((2, 8, _HEAD_DIM), dtype=torch.bfloat16)
    kv = torch.zeros((1, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
    idx = torch.zeros((2, 64), dtype=torch.int32)
    lens = torch.full((2,), 64, dtype=torch.int32)
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=2,
        max_width=64,
        softmax_scale=_SM_SCALE,
        kv_dtype=torch.uint8,
        mode=mode,
    )
    layout = plan_sparse_mla_scratch(caps)
    spec = layout.scratch_specs()[0]
    scratch = torch.zeros(spec.shape, dtype=spec.dtype)
    runtime = layout.bind(
        scratch=scratch,
        q=q,
        kv_cache=kv,
        selected_indices=idx,
        cache_seqlens_int32=lens,
        nsa_cache_seqlens_int32=lens,
    )
    fn = sparse_mla_decode_forward if mode == "decode" else sparse_mla_extend_forward
    with pytest.raises(ValueError, match="lse_scale must be 'base2' or 'natural'"):
        fn(
            binding=runtime,
            sm_scale=_SM_SCALE,
            return_lse=True,
            lse_scale="bogus",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("mode", ["extend", "verify", "draft_extend"])
@pytest.mark.parametrize("has_extra_cache", [False, True])
@pytest.mark.parametrize("lse_scale", ["base2", "natural"])
def test_prepared_non_decode_state_scales_lse_once_and_preserves_specials(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    has_extra_cache: bool,
    lse_scale: str,
) -> None:
    rows, heads = 4, 8
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=512,
        softmax_scale=_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=_GLM_FP8_RECORD_BYTES,
        has_extra_cache=has_extra_cache,
        max_extra_width=128 if has_extra_cache else 0,
        mode=mode,
        return_lse=True,
        lse_scale=lse_scale,
    )
    layout = plan_sparse_mla_scratch(caps)
    spec = layout.scratch_specs()[0]
    scratch = torch.zeros(spec.shape, dtype=spec.dtype)
    q = torch.zeros((rows, heads, _HEAD_DIM), dtype=torch.bfloat16)
    kv = torch.zeros((8, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
    idx = torch.zeros((rows, 512), dtype=torch.int32)
    lens = torch.full((rows,), 64, dtype=torch.int32)
    extra_kv = (
        torch.zeros((2, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
        if has_extra_cache
        else None
    )
    extra_idx = torch.zeros((rows, 128), dtype=torch.int32) if has_extra_cache else None
    extra_lens = torch.full((rows,), 32, dtype=torch.int32) if has_extra_cache else None
    runtime = layout.bind(
        scratch=scratch,
        q=q,
        kv_cache=kv,
        selected_indices=idx,
        cache_seqlens_int32=lens,
        nsa_cache_seqlens_int32=lens,
        extra_kv_cache=extra_kv,
        extra_selected_indices=extra_idx,
        extra_selected_lengths=extra_lens,
    )

    base2_pattern = torch.tensor(
        [
            [0.0, 1.0, -3.5, 11.25, float("-inf"), float("nan"), 7.5, -0.25],
            [float("-inf")] * heads,
            [2.5, -1.0, 8.0, 4.0, 0.5, 9.25, -2.0, 6.0],
            [10.0, float("nan"), -4.0, 3.0, 1.5, float("-inf"), 5.5, 0.0],
        ],
        dtype=torch.float32,
    )

    def fake_prefill(*, output=None, lse_out=None, **_kwargs):
        output.fill_(1.25)
        lse_out.copy_(base2_pattern)
        return output, lse_out

    def fake_dual(_caps, _query, binding, **_kwargs):
        out = binding.scratch.output_buffer[:rows]
        lse = binding.scratch.final_lse[:rows, :heads]
        out.fill_(1.25)
        lse.copy_(base2_pattern)
        return out, lse

    if has_extra_cache:
        monkeypatch.setattr(
            "b12x.attention.sparse_mla._preparation._run_dual_glm_prefill_mg",
            fake_dual,
        )
    else:
        monkeypatch.setattr(
            "b12x.attention._shared.mla.prefill.run_unified_prefill",
            fake_prefill,
        )

    state = _SparseMlaState(
        caps=caps,
        layout=layout,
        query=_query_from_caps(caps, FrozenMapping()),
        sm_count=1,
        prepared=object(),
    )

    expected_lse = base2_pattern * _LN2 if lse_scale == "natural" else base2_pattern
    # Run twice against the same scratch to catch accidental cumulative scaling.
    for _ in range(2):
        out, lse = state.run(runtime, kv_cache=kv, extra_kv_cache=extra_kv)
        assert lse.data_ptr() == runtime.scratch.final_lse.data_ptr()
        assert torch.equal(out, torch.full_like(out, 1.25))
        torch.testing.assert_close(
            lse, expected_lse, rtol=0.0, atol=0.0, equal_nan=True
        )
        assert torch.equal(torch.isneginf(lse), torch.isneginf(base2_pattern))


@pytest.mark.parametrize("has_extra_cache", [False, True])
def test_prepared_non_decode_compile_only_does_not_scale_launch_tuple(
    monkeypatch: pytest.MonkeyPatch,
    has_extra_cache: bool,
) -> None:
    rows, heads = 2, 8
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=heads,
        max_q_rows=rows,
        max_width=512,
        softmax_scale=_SM_SCALE,
        kv_dtype=torch.uint8,
        head_dim=_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=_GLM_FP8_RECORD_BYTES,
        has_extra_cache=has_extra_cache,
        max_extra_width=128 if has_extra_cache else 0,
        mode="extend",
        return_lse=True,
        lse_scale="natural",
    )
    layout = plan_sparse_mla_scratch(caps)
    spec = layout.scratch_specs()[0]
    scratch = torch.zeros(spec.shape, dtype=spec.dtype)
    q = torch.zeros((rows, heads, _HEAD_DIM), dtype=torch.bfloat16)
    kv = torch.zeros((8, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
    idx = torch.zeros((rows, 512), dtype=torch.int32)
    lens = torch.full((rows,), 64, dtype=torch.int32)
    extra_kv = (
        torch.zeros((2, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
        if has_extra_cache
        else None
    )
    extra_idx = torch.zeros((rows, 128), dtype=torch.int32) if has_extra_cache else None
    extra_lens = torch.full((rows,), 32, dtype=torch.int32) if has_extra_cache else None
    runtime = layout.bind(
        scratch=scratch,
        q=q,
        kv_cache=kv,
        selected_indices=idx,
        cache_seqlens_int32=lens,
        nsa_cache_seqlens_int32=lens,
        extra_kv_cache=extra_kv,
        extra_selected_indices=extra_idx,
        extra_selected_lengths=extra_lens,
    )

    # Length-2 tuple intentionally matches (output, lse) arity to catch missing
    # compile_only_launches_enabled() guards before unpacking.
    sentinel_launches = ("launch-part-0", "launch-part-1")
    if has_extra_cache:
        monkeypatch.setattr(
            "b12x.attention.sparse_mla._preparation._run_dual_glm_prefill_mg",
            lambda *_a, **_k: sentinel_launches,
        )
    else:
        monkeypatch.setattr(
            "b12x.attention._shared.mla.prefill.run_unified_prefill",
            lambda **_k: sentinel_launches,
        )

    state = _SparseMlaState(
        caps=caps,
        layout=layout,
        query=_query_from_caps(caps, FrozenMapping()),
        sm_count=1,
        prepared=sentinel_launches,
    )
    with compile_only_launches():
        got = state.run(runtime, kv_cache=kv, extra_kv_cache=extra_kv)
    assert got == sentinel_launches


# ---------------------------------------------------------------------------
# SM120 GPU regression tests (decode + extend/verify/draft_extend, base2 & natural)
# ---------------------------------------------------------------------------


def _make_glm_nsa_inputs(
    *,
    device: torch.device,
    rows: int,
    heads: int,
    width: int,
    seed: int,
    include_empty_row: bool = True,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    page_size = 64
    num_tokens = max(width, 512)
    k_nope = (torch.randn((num_tokens, _NOPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )
    k_rope = (torch.randn((num_tokens, _ROPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )
    kv_flat = pack_mla_kv_cache_reference(k_nope, k_rope)
    kv_cache = kv_flat.view(num_tokens // page_size, page_size, _GLM_FP8_RECORD_BYTES)
    q = (torch.randn((rows, heads, _HEAD_DIM), generator=gen) * 0.30).to(
        device=device, dtype=torch.bfloat16
    )
    selected = torch.full((rows, width), -1, dtype=torch.int32)
    lens_list: list[int] = []
    for r in range(rows):
        if include_empty_row and r == rows - 1:
            cnt = 0
        else:
            cnt = [1, 37, 193, width][r % 4]
            cnt = min(cnt, width)
            selected[r, :cnt] = torch.arange(cnt, dtype=torch.int32)
        lens_list.append(cnt)
    selected = selected.to(device)
    active = torch.tensor(lens_list, dtype=torch.int32, device=device)
    cache_lens = torch.full((rows,), num_tokens, dtype=torch.int32, device=device)
    return q, kv_cache, kv_flat, selected, cache_lens, active


def _run_prepared_sparse_mla(
    *,
    device: torch.device,
    mode: str,
    lse_scale: str,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    selected: torch.Tensor,
    cache_lens: torch.Tensor,
    active: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, heads, _ = q.shape
    width = int(selected.shape[1])
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=_SM_SCALE,
            max_batch=rows,
            kv_dtype=torch.uint8,
            head_dim=_HEAD_DIM,
            v_head_dim=_V_HEAD_DIM,
            page_size=64,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=_GLM_FP8_RECORD_BYTES,
            mode=mode,
            return_lse=True,
            lse_scale=lse_scale,
        )
    )
    (spec,) = attn_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare_attn(st):
            rt = st.bind(
                scratch=scratch,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=cache_lens,
                nsa_cache_seqlens_int32=active,
                kv_cache=kv_cache,
            )
            return PreparedCall(run=lambda: st.run(rt, kv_cache=kv_cache), owners=(rt,))

        session.prepare((attn_plan.request(name="attn", prepare_call=prepare_attn),))
        session.freeze()
        binding = sparse_mla.bind(
            attn_plan,
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_lengths=cache_lens,
            selected_lengths=active,
        )
        # Execute twice to verify repeated runs do not compound LSE scaling.
        sparse_mla.run(binding)
        out, lse = sparse_mla.run(binding)
        torch.cuda.synchronize(device)
        return out.clone(), lse.clone()


@pytest.mark.parametrize("mode", ["decode", "extend", "verify", "draft_extend"])
@pytest.mark.parametrize("heads", [8, 32])
@torch.inference_mode()
def test_sparse_mla_lse_scale_parity_and_reference_sm120(
    mode: str,
    heads: int,
) -> None:
    """Verify prepared sparse_mla honors base2 and natural lse_scale across all modes."""
    device = require_b12x()
    rows = 5 if mode == "decode" else 16
    width = 512
    q, kv_cache, kv_flat, selected, cache_lens, active = _make_glm_nsa_inputs(
        device=device,
        rows=rows,
        heads=heads,
        width=width,
        seed=4485 + heads + rows,
        include_empty_row=True,
    )

    out_b2, lse_b2 = _run_prepared_sparse_mla(
        device=device,
        mode=mode,
        lse_scale="base2",
        q=q,
        kv_cache=kv_cache,
        selected=selected,
        cache_lens=cache_lens,
        active=active,
    )
    out_ln, lse_ln = _run_prepared_sparse_mla(
        device=device,
        mode=mode,
        lse_scale="natural",
        q=q,
        kv_cache=kv_cache,
        selected=selected,
        cache_lens=cache_lens,
        active=active,
    )

    ref_out, ref_lse_b2 = sparse_mla_reference(
        q_all=q,
        kv_cache=kv_flat,
        page_table_1=selected,
        active_token_counts=active,
        sm_scale=_SM_SCALE,
        v_head_dim=_V_HEAD_DIM,
        return_lse=True,
    )
    ref_lse_ln = ref_lse_b2 * _LN2

    # Attention output must be unaffected by lse_scale.
    torch.testing.assert_close(out_ln, out_b2, rtol=0.0, atol=0.0)
    assert torch.equal(torch.isneginf(lse_b2), torch.isneginf(ref_lse_b2))
    assert torch.equal(torch.isneginf(lse_ln), torch.isneginf(ref_lse_ln))

    finite_mask = torch.isfinite(ref_lse_b2)
    assert bool(finite_mask.any().item())
    # Verify natural LSE is ln(2) * base2 LSE (not unscaled base2).
    torch.testing.assert_close(
        lse_ln[finite_mask],
        lse_b2[finite_mask] * _LN2,
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        lse_b2[finite_mask],
        ref_lse_b2[finite_mask],
        rtol=0.0,
        atol=5e-2,
    )
    torch.testing.assert_close(
        lse_ln[finite_mask],
        ref_lse_ln[finite_mask],
        rtol=0.0,
        atol=5e-2,
    )
    # Guard against accidental base2/natural confusion on high-magnitude LSE (~log2(512)=9).
    max_diff_between_scales = (
        (lse_b2[finite_mask] - lse_ln[finite_mask]).abs().max().item()
    )
    assert max_diff_between_scales > 1.0

    # Check output parity per row on non-empty rows and zeros on the empty row.
    for row in range(rows):
        if int(active[row].item()) == 0:
            assert torch.equal(out_ln[row], torch.zeros_like(out_ln[row]))
            continue
        cos = torch.nn.functional.cosine_similarity(
            out_ln[row].float().flatten(),
            ref_out[row].float().flatten(),
            dim=0,
        ).item()
        assert cos > 0.998, f"row={row} cosine={cos:.6f}"


@pytest.mark.parametrize("lse_scale", ["base2", "natural"])
@torch.inference_mode()
def test_sparse_mla_extend_lse_scale_compiled_cudagraph_zero_alloc_sm120(
    lse_scale: str,
) -> None:
    """Verify extend mode LSE scaling works under torch.compile + CUDAGraph with 0 allocs."""
    device = require_b12x()
    rows, heads, width = 16, 16, 512
    q_init, kv_cache, kv_flat, selected, cache_lens, active = _make_glm_nsa_inputs(
        device=device,
        rows=rows,
        heads=heads,
        width=width,
        seed=7711,
        include_empty_row=True,
    )
    q = q_init.clone()
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=_SM_SCALE,
            max_batch=rows,
            kv_dtype=torch.uint8,
            head_dim=_HEAD_DIM,
            v_head_dim=_V_HEAD_DIM,
            page_size=64,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=_GLM_FP8_RECORD_BYTES,
            mode="extend",
            return_lse=True,
            lse_scale=lse_scale,
        )
    )
    (spec,) = attn_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    out_buf = torch.empty(
        (rows, heads, _V_HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    lse_buf = torch.empty((rows, heads), dtype=torch.float32, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare_attn(st):
            rt = st.bind(
                scratch=scratch,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=cache_lens,
                nsa_cache_seqlens_int32=active,
                kv_cache=kv_cache,
            )
            return PreparedCall(run=lambda: st.run(rt, kv_cache=kv_cache), owners=(rt,))

        session.prepare((attn_plan.request(name="attn", prepare_call=prepare_attn),))
        binding = sparse_mla.bind(
            attn_plan,
            scratch=scratch,
            q=q,
            kv_cache=kv_cache,
            selected_indices=selected,
            cache_lengths=cache_lens,
            selected_lengths=active,
        )

        def forward():
            out, lse = sparse_mla.run(binding)
            out_buf.copy_(out)
            lse_buf.copy_(lse)

        compiled = torch.compile(forward, fullgraph=True, dynamic=False)
        compiled()
        torch.cuda.synchronize(device)
        before_warm = torch.cuda.memory_stats(device)
        compiled()
        torch.cuda.synchronize(device)
        after_warm = torch.cuda.memory_stats(device)
        for key in _ALLOCATOR_COUNTERS:
            assert before_warm[key] == after_warm[key], (
                f"compiled warm alloc drift in {key}"
            )
        graph = torch.cuda.CUDAGraph()
        prev_lse = None
        try:
            with session.capture(), torch.cuda.graph(graph):
                compiled()
            session.freeze()
            for step in range(2):
                if step == 1:
                    q.mul_(-2.5)
                out_buf.fill_(7.0)
                lse_buf.fill_(7.0)
                torch.cuda.synchronize(device)
                before = torch.cuda.memory_stats(device)
                graph.replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                for key in _ALLOCATOR_COUNTERS:
                    assert before[key] == after[key], f"allocation drift in {key}"

                ref_out, ref_lse_b2 = sparse_mla_reference(
                    q_all=q,
                    kv_cache=kv_flat,
                    page_table_1=selected,
                    active_token_counts=active,
                    sm_scale=_SM_SCALE,
                    v_head_dim=_V_HEAD_DIM,
                    return_lse=True,
                )
                ref_lse = ref_lse_b2 * _LN2 if lse_scale == "natural" else ref_lse_b2
                finite = torch.isfinite(ref_lse)
                assert torch.equal(torch.isneginf(lse_buf), torch.isneginf(ref_lse))
                torch.testing.assert_close(
                    lse_buf[finite], ref_lse[finite], rtol=0.0, atol=5e-2
                )
                if prev_lse is not None:
                    delta = (lse_buf[finite] - prev_lse[finite]).abs().max().item()
                    assert delta > 0.2, (
                        f"replay did not reflect updated Q (delta={delta})"
                    )
                prev_lse = lse_buf.clone()
                for row in range(rows):
                    if int(active[row].item()) == 0:
                        assert torch.equal(out_buf[row], torch.zeros_like(out_buf[row]))
                        continue
                    cos = torch.nn.functional.cosine_similarity(
                        out_buf[row].float().flatten(),
                        ref_out[row].float().flatten(),
                        dim=0,
                    ).item()
                    assert cos > 0.998, f"row={row} cosine={cos:.6f}"
        finally:
            graph.reset()
