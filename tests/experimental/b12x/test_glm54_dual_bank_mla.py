"""Public API, preparation, and SM120 CUDA parity tests for dual-bank GLM_NSA sparse MLA."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from b12x.attention import sparse_mla
from b12x.attention._shared.mla.reference import unpack_mla_kv_cache_reference
from b12x.attention._shared.mla.traits import ModelType, ScaleFormat
from b12x.attention.sparse_mla._preparation import (
    compile_glm_nsa_cache_writer,
    compile_sparse_mla,
    state as sparse_mla_state,
)
from b12x.attention.sparse_mla._scratch import (
    B12XSparseMLAScratchCaps,
    plan_sparse_mla_scratch,
)
from b12x.attention.sparse_mla._tuning import TUNING, SparseMlaConfig
from b12x.preparation import PreparationSession, PreparedCall

from .conftest import require_b12x as require_sm120


_GLM_NOPE_DIM = 512
_GLM_ROPE_DIM = 64
_GLM_Q_HEAD_DIM = _GLM_NOPE_DIM + _GLM_ROPE_DIM
_GLM_V_HEAD_DIM = _GLM_NOPE_DIM
_GLM_FP8_RECORD_BYTES = 656
_GLM_SM_SCALE = _GLM_Q_HEAD_DIM**-0.5
_LN2 = math.log(2.0)

_ALLOCATOR_COUNTERS = (
    "allocation.all.allocated",
    "allocation.all.freed",
    "segment.all.allocated",
    "segment.all.freed",
    "num_alloc_retries",
    "num_ooms",
)


def _allocator_counters(device: torch.device) -> dict[str, int]:
    stats = torch.cuda.memory_stats(device)
    return {name: int(stats.get(name, 0)) for name in _ALLOCATOR_COUNTERS}


def _dual_bank_reference(
    *,
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    main_lengths: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_lengths: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 single-softmax reference over concatenated main and extra 656-byte GLM_NSA banks.

    Overlapping token indices present in both banks both contribute to the
    single softmax with their respective bank values, matching GlmLoopAttention.
    """
    main_flat = main_cache.reshape(-1, 1, _GLM_FP8_RECORD_BYTES)
    extra_flat = extra_cache.reshape(-1, 1, _GLM_FP8_RECORD_BYTES)
    main_kv = unpack_mla_kv_cache_reference(main_flat).squeeze(1).to(torch.float32)
    extra_kv = unpack_mla_kv_cache_reference(extra_flat).squeeze(1).to(torch.float32)

    rows, heads, _ = q.shape
    q_f = q.to(torch.float32)
    out = torch.zeros(
        (rows, heads, _GLM_V_HEAD_DIM), dtype=torch.float32, device=q.device
    )
    lse_base2 = torch.full(
        (rows, heads), float("-inf"), dtype=torch.float32, device=q.device
    )
    tiny = torch.finfo(torch.float32).tiny

    for row in range(rows):
        m_len = int(main_lengths[row].item())
        e_len = int(extra_lengths[row].item())
        m_idx = main_indices[row, :m_len].to(torch.long)
        e_idx = extra_indices[row, :e_len].to(torch.long)
        m_idx = m_idx[(m_idx >= 0) & (m_idx < main_kv.shape[0])]
        e_idx = e_idx[(e_idx >= 0) & (e_idx < extra_kv.shape[0])]

        k_parts = []
        v_parts = []
        if m_idx.numel() > 0:
            selected_main = main_kv.index_select(0, m_idx)
            k_parts.append(selected_main)
            v_parts.append(selected_main[:, :_GLM_V_HEAD_DIM])
        if e_idx.numel() > 0:
            selected_extra = extra_kv.index_select(0, e_idx)
            k_parts.append(selected_extra)
            v_parts.append(selected_extra[:, :_GLM_V_HEAD_DIM])
        if not k_parts:
            continue

        k_cat = torch.cat(k_parts, dim=0)
        v_cat = torch.cat(v_parts, dim=0)
        scores = torch.matmul(q_f[row], k_cat.transpose(0, 1)) * float(sm_scale)
        row_max = scores.amax(dim=-1, keepdim=True)
        exp_scores = torch.exp(scores - row_max)
        denom = exp_scores.sum(dim=-1, keepdim=True)
        probs = exp_scores / denom.clamp_min(tiny)
        out[row] = torch.matmul(probs, v_cat)
        lse_base2[row] = (torch.log(denom) + row_max).squeeze(-1) / _LN2

    return out.to(torch.bfloat16), lse_base2


def _assert_matches_dual_reference(
    got_out: torch.Tensor,
    got_lse: torch.Tensor | None,
    ref_out: torch.Tensor,
    ref_lse: torch.Tensor,
    *,
    cos_min: float = 0.998,
    max_abs_tol: float = 3e-2,
    lse_tol: float = 5e-2,
) -> None:
    assert got_out.shape == ref_out.shape
    if got_lse is not None:
        assert got_lse.shape == ref_lse.shape
    for row in range(ref_out.shape[0]):
        if not torch.isfinite(ref_lse[row]).any():
            assert torch.equal(got_out[row], torch.zeros_like(got_out[row]))
            if got_lse is not None:
                assert torch.isneginf(got_lse[row]).all()
            continue
        assert torch.isfinite(got_out[row].float()).all(), f"row {row} non-finite out"
        cos = torch.nn.functional.cosine_similarity(
            got_out[row].float().flatten(),
            ref_out[row].float().flatten(),
            dim=0,
        ).item()
        max_abs = (got_out[row].float() - ref_out[row].float()).abs().max().item()
        assert cos > cos_min, f"row {row}: cos={cos:.6f} <= {cos_min}"
        assert max_abs < max_abs_tol, (
            f"row {row}: max_abs={max_abs:.6f} >= {max_abs_tol}"
        )
        if got_lse is not None:
            assert torch.isfinite(got_lse[row]).all(), f"row {row} non-finite lse"
            lse_err = (got_lse[row].float() - ref_lse[row].float()).abs().max().item()
            assert lse_err < lse_tol, f"row {row}: lse_err={lse_err:.6f} >= {lse_tol}"


# ---------------------------------------------------------------------------
# CPU contract, caps, query, and binding validation tests
# ---------------------------------------------------------------------------


def test_public_api_exports_and_signatures() -> None:
    for name in (
        "plan_glm_nsa_cache_writer",
        "concat_and_cache_glm_nsa_mla",
    ):
        assert name in sparse_mla.META.entry_points
        assert name in sparse_mla.__all__
        assert callable(getattr(sparse_mla, name))

    bind_params = inspect.signature(sparse_mla.bind).parameters
    for name in (
        "extra_kv_cache",
        "extra_selected_indices",
        "extra_selected_lengths",
    ):
        assert name in bind_params
        assert bind_params[name].default is None

    binding_fields = sparse_mla.Binding.__dataclass_fields__
    for name in (
        "extra_kv_cache",
        "extra_selected_indices",
        "extra_selected_lengths",
    ):
        assert name in binding_fields
        assert binding_fields[name].default is None

    for op_name in (
        "sparse_mla_bound",
        "sparse_mla_bound_dual",
        "glm_mla_cache_write",
        "glm_nsa_mla_cache_write",
    ):
        assert hasattr(torch.ops.b12x, op_name)


def test_caps_dual_bank_validation_and_scratch_sizing() -> None:
    single = B12XSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=4,
        max_width=2048,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        model_type=ModelType.GLM_NSA,
    )
    assert single.has_extra_cache is False
    assert single.max_extra_width == 0
    assert single.extra_page_size == 64
    assert single.max_chunks_per_row == 64
    assert single.max_page_table_width == 2048
    assert single.cache_record_bytes == _GLM_FP8_RECORD_BYTES
    assert single.cache_traits.has_extra_cache is False

    dual = B12XSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=4,
        max_width=2048,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        model_type=ModelType.GLM_NSA,
        has_extra_cache=True,
        max_extra_width=128,
        extra_page_size=64,
    )
    assert dual.has_extra_cache is True
    assert dual.max_extra_width == 128
    assert dual.extra_page_size == 64
    assert dual.max_chunks_per_row == 64
    assert dual.max_page_table_width == 2048 + 128
    assert dual.cache_record_bytes == _GLM_FP8_RECORD_BYTES
    assert dual.cache_traits.has_extra_cache is True

    # Combined width exceeding 64 chunks automatically sizes split scratch above 64.
    wide_single = B12XSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=2,
        max_width=4096,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        model_type=ModelType.GLM_NSA,
    )
    wide_dual = B12XSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=2,
        max_width=4096,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        model_type=ModelType.GLM_NSA,
        has_extra_cache=True,
        max_extra_width=128,
    )
    assert wide_single.max_chunks_per_row == 64
    assert wide_dual.max_chunks_per_row == 66
    assert (
        plan_sparse_mla_scratch(wide_dual).layout.nbytes
        > plan_sparse_mla_scratch(wide_single).layout.nbytes
    )

    with pytest.raises(ValueError, match="max_extra_width must be positive"):
        B12XSparseMLAScratchCaps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=1,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=True,
            max_extra_width=0,
        )

    with pytest.raises(ValueError, match="max_extra_width must be 0"):
        B12XSparseMLAScratchCaps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=1,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=False,
            max_extra_width=128,
        )

    with pytest.raises(ValueError, match="extra_page_size must be positive"):
        B12XSparseMLAScratchCaps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=1,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=True,
            max_extra_width=128,
            extra_page_size=0,
        )

    # Fail-closed on GLM_NEXT and DSV4.
    with pytest.raises(ValueError, match="ModelType.GLM_NSA"):
        B12XSparseMLAScratchCaps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=1,
            max_width=2048,
            softmax_scale=256**-0.5,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            model_type=ModelType.GLM_NEXT,
            has_extra_cache=True,
            max_extra_width=128,
        )

    with pytest.raises(ValueError, match="ModelType.GLM_NSA"):
        B12XSparseMLAScratchCaps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=1,
            max_width=2048,
            softmax_scale=512**-0.5,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            model_type=ModelType.DSV4,
            has_extra_cache=True,
            max_extra_width=128,
        )


def test_sparse_mla_query_distinguishes_dual_bank_and_extra_page_size() -> None:
    p_single = sparse_mla.plan(
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
        )
    )
    p_dual_64 = sparse_mla.plan(
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=True,
            max_extra_width=128,
            extra_page_size=64,
        )
    )
    p_dual_16 = sparse_mla.plan(
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=True,
            max_extra_width=128,
            extra_page_size=16,
        )
    )

    p_dual_256 = sparse_mla.plan(
        sparse_mla.Caps(
            device="cpu",
            num_q_heads=8,
            max_q_rows=4,
            max_width=2048,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=True,
            max_extra_width=256,
            extra_page_size=64,
        )
    )

    assert p_single.query.operation == "attention"
    assert p_single.query.cache_layout == "paged"
    assert p_single.query.max_extra_width == 0
    assert p_dual_64.query.operation == "dual_attention"
    assert p_dual_64.query.cache_layout == "paged_dual_p64"
    assert p_dual_64.query.max_extra_width == 128
    assert p_dual_16.query.operation == "dual_attention"
    assert p_dual_16.query.cache_layout == "paged_dual_p16"
    assert p_dual_256.query.max_extra_width == 256
    assert p_single.query != p_dual_64.query
    assert p_dual_64.query != p_dual_16.query
    assert p_dual_64.query != p_dual_256.query
    assert TUNING.encode_query(p_dual_64.query) != TUNING.encode_query(p_dual_256.query)


def test_scratch_binding_validates_dual_bank_contracts() -> None:
    rows = 2
    caps_dual = B12XSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=rows,
        max_width=256,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        model_type=ModelType.GLM_NSA,
        has_extra_cache=True,
        max_extra_width=128,
        extra_page_size=64,
    )
    caps_single = B12XSparseMLAScratchCaps(
        device="cpu",
        num_q_heads=8,
        max_q_rows=rows,
        max_width=256,
        softmax_scale=_GLM_SM_SCALE,
        kv_dtype=torch.uint8,
        model_type=ModelType.GLM_NSA,
    )
    plan_dual = plan_sparse_mla_scratch(caps_dual)
    plan_single = plan_sparse_mla_scratch(caps_single)

    scratch_dual = torch.empty(
        plan_dual.scratch_specs()[0].shape, dtype=plan_dual.scratch_specs()[0].dtype
    )
    scratch_single = torch.empty(
        plan_single.scratch_specs()[0].shape,
        dtype=plan_single.scratch_specs()[0].dtype,
    )
    q = torch.zeros((rows, 8, _GLM_Q_HEAD_DIM), dtype=torch.bfloat16)
    main_cache = torch.zeros((4, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
    extra_cache = torch.zeros((2, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8)
    selected = torch.zeros((rows, 256), dtype=torch.int32)
    extra_selected = torch.zeros((rows, 128), dtype=torch.int32)
    lengths = torch.full((rows,), 64, dtype=torch.int32)
    extra_lengths = torch.full((rows,), 32, dtype=torch.int32)

    valid = plan_dual.bind(
        scratch=scratch_dual,
        q=q,
        kv_cache=main_cache,
        selected_indices=selected,
        cache_seqlens_int32=lengths,
        nsa_cache_seqlens_int32=lengths,
        extra_kv_cache=extra_cache,
        extra_selected_indices=extra_selected,
        extra_selected_lengths=extra_lengths,
    )
    assert valid.extra_kv_cache is extra_cache
    assert valid.extra_selected_indices is extra_selected
    assert valid.extra_selected_lengths is extra_lengths

    with pytest.raises(ValueError, match="requires extra_kv_cache"):
        plan_dual.bind(
            scratch=scratch_dual,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
        )

    with pytest.raises(ValueError, match="has_extra_cache=True"):
        plan_single.bind(
            scratch=scratch_single,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected,
            extra_selected_lengths=extra_lengths,
        )

    with pytest.raises(TypeError, match="extra_kv_cache must have dtype"):
        plan_dual.bind(
            scratch=scratch_dual,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
            extra_kv_cache=extra_cache.to(torch.bfloat16),
            extra_selected_indices=extra_selected,
            extra_selected_lengths=extra_lengths,
        )

    with pytest.raises(ValueError, match="extra_kv_cache record width"):
        plan_dual.bind(
            scratch=scratch_dual,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
            extra_kv_cache=torch.zeros((2, 64, 528), dtype=torch.uint8),
            extra_selected_indices=extra_selected,
            extra_selected_lengths=extra_lengths,
        )

    with pytest.raises(ValueError, match="planned extra width 128"):
        plan_dual.bind(
            scratch=scratch_dual,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=torch.zeros((rows, 64), dtype=torch.int32),
            extra_selected_lengths=extra_lengths,
        )

    with pytest.raises(TypeError, match="extra_selected_indices must have dtype"):
        plan_dual.bind(
            scratch=scratch_dual,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected.to(torch.int64),
            extra_selected_lengths=extra_lengths,
        )

    with pytest.raises(ValueError, match="extra_selected_lengths rows"):
        plan_dual.bind(
            scratch=scratch_dual,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_seqlens_int32=lengths,
            nsa_cache_seqlens_int32=lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected,
            extra_selected_lengths=torch.zeros((rows + 1,), dtype=torch.int32),
        )


# ---------------------------------------------------------------------------
# SM120 CUDA FakeTensor compilation and cache-writer contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["decode", "extend"])
@pytest.mark.parametrize("heads", [8, 16])
def test_dual_bank_glm_nsa_fake_tensor_compile_without_pointers(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    heads: int,
) -> None:
    device = require_sm120()

    def reject_pointer(self):
        raise AssertionError("FakeTensor has no runtime data pointer")

    monkeypatch.setattr(FakeTensor, "data_ptr", reject_pointer)
    caps = sparse_mla.Caps(
        device=device,
        num_q_heads=heads,
        max_q_rows=4 if mode == "decode" else 64,
        max_width=2048,
        softmax_scale=_GLM_SM_SCALE,
        max_batch=4 if mode == "decode" else 64,
        kv_dtype=torch.uint8,
        head_dim=_GLM_Q_HEAD_DIM,
        v_head_dim=_GLM_V_HEAD_DIM,
        page_size=64,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=_GLM_FP8_RECORD_BYTES,
        has_extra_cache=True,
        max_extra_width=128,
        extra_page_size=64,
        mode=mode,
        return_lse=True,
    )
    compiled = compile_sparse_mla(caps, torch.cuda.current_device())
    if mode == "decode":
        assert compiled.has_extra is True
        assert compiled.extra_topk == 128
        assert compiled.indexed_page_size == 64
        assert compiled.traits.has_extra_cache is True
        assert compiled.grid_programs
        assert compiled.lse_program is not None or compiled.direct_output
    else:
        assert isinstance(compiled, tuple) and len(compiled) == 1
        assert compiled[0].has_extra is True


def test_glm_nsa_cache_writer_plan_and_fake_compile_ignore_pool_size() -> None:
    device = require_sm120()
    ordinal = torch.cuda.current_device()
    with FakeTensorMode():
        kv_c = torch.empty((16, _GLM_NOPE_DIM), dtype=torch.bfloat16, device=device)
        k_pe = torch.empty((16, _GLM_ROPE_DIM), dtype=torch.bfloat16, device=device)
        cache_small = torch.empty(
            (4, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8, device=device
        )
        cache_large = torch.empty(
            (19, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8, device=device
        )
        slots = torch.empty((16,), dtype=torch.int64, device=device)
        plan_a = sparse_mla.plan_glm_nsa_cache_writer(kv_c, k_pe, cache_small, slots)
        plan_b = sparse_mla.plan_cache_writer(kv_c, cache_small, slots, k_pe=k_pe)
        plan_large = sparse_mla.plan_glm_nsa_cache_writer(
            kv_c, k_pe, cache_large, slots
        )

    assert plan_a.query == plan_b.query
    assert plan_a.query.model_type == ModelType.GLM_NSA
    assert plan_a.query.cache_record_bytes == _GLM_FP8_RECORD_BYTES
    assert plan_a.query.operation == "glm_nsa_cache_writer"

    payload_small = {
        "kv_c_shape": (16, _GLM_NOPE_DIM),
        "kv_c_dtype": "bfloat16",
        "k_pe_shape": (16, _GLM_ROPE_DIM),
        "k_pe_dtype": "bfloat16",
        "cache_shape": (4, 64, _GLM_FP8_RECORD_BYTES),
        "cache_dtype": "uint8",
        "slots_shape": (16,),
        "slots_dtype": "int64",
        "nvfp4": False,
    }
    payload_large = {**payload_small, "cache_shape": (19, 64, _GLM_FP8_RECORD_BYTES)}
    compiled_small = compile_glm_nsa_cache_writer(payload_small, ordinal)
    compiled_large = compile_glm_nsa_cache_writer(payload_large, ordinal)
    assert compiled_small["writer"] is compiled_large["writer"]
    assert plan_large.query.num_cache_blocks == 19


def test_glm_nsa_and_glm_next_writer_plans_do_not_cross_dispatch() -> None:
    device = require_sm120()
    kv_c = torch.randn((4, _GLM_NOPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    k_pe = torch.randn((4, _GLM_ROPE_DIM), dtype=torch.bfloat16, device=device) * 0.25
    cache_nsa = torch.zeros(
        (1, 64, _GLM_FP8_RECORD_BYTES), dtype=torch.uint8, device=device
    )
    cache_next = torch.zeros((1, 64, 528), dtype=torch.uint8, device=device)
    slots = torch.arange(4, dtype=torch.int64, device=device)

    plan_nsa = sparse_mla.plan_glm_nsa_cache_writer(kv_c, k_pe, cache_nsa, slots)
    plan_next = sparse_mla.plan_cache_writer(kv_c, cache_next, slots)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:
        session.prepare(
            (
                plan_nsa.request(
                    name="writer-nsa",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv_c, k_pe, cache_nsa, slots)
                    ),
                ),
                plan_next.request(
                    name="writer-next",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv_c, cache_next, slots)
                    ),
                ),
            )
        )
        with pytest.raises(ValueError, match="plan_glm_nsa_cache_writer"):
            sparse_mla.concat_and_cache_glm_nsa_mla(
                kv_c, k_pe, cache_nsa, slots, plan=plan_next
            )
        with pytest.raises(ValueError, match="plan_cache_writer"):
            sparse_mla.concat_and_cache_glm_next_mla(
                kv_c, cache_next, slots, plan=plan_nsa
            )


# ---------------------------------------------------------------------------
# End-to-end SM120 CUDA parity tests through PreparationSession + public API
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_q_heads", [8, 16])
@pytest.mark.parametrize("rows", [1, 4, 16])
@pytest.mark.parametrize("return_lse", [False, True])
@torch.inference_mode()
def test_glm54_dual_bank_decode_e2e_public_api(
    num_q_heads: int,
    rows: int,
    return_lse: bool,
) -> None:
    """End-to-end dual-bank decode through PreparationSession + sparse_mla.{plan,bind,run}.

    Writes Bank 0 (first_cycle_kv) and Bank 1 (cycle_1_swa_kv) with
    concat_and_cache_glm_nsa_mla, tests overlapping tokens with distinct values
    across both banks, and covers extra_lengths in {0, 1, 17, 64, 65, 128}.
    """
    device = require_sm120()
    page_size = 64
    extra_page_size = 64
    main_width = 2048
    extra_width = 128
    main_tokens = 2304  # 36 pages
    extra_tokens = 256  # 4 pages

    gen = torch.Generator(device="cpu").manual_seed(1000 * num_q_heads + rows)
    main_kv_c = (torch.randn((main_tokens, _GLM_NOPE_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    main_k_pe = (torch.randn((main_tokens, _GLM_ROPE_DIM), generator=gen) * 0.30).to(
        device=device, dtype=torch.bfloat16
    )
    extra_kv_c = (torch.randn((extra_tokens, _GLM_NOPE_DIM), generator=gen) * 0.40).to(
        device=device, dtype=torch.bfloat16
    )
    extra_k_pe = (torch.randn((extra_tokens, _GLM_ROPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )

    main_cache = torch.zeros(
        (main_tokens // page_size, page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    extra_cache = torch.zeros(
        (extra_tokens // extra_page_size, extra_page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    main_slots = torch.arange(main_tokens, dtype=torch.int64, device=device)
    extra_slots = torch.arange(extra_tokens, dtype=torch.int64, device=device)

    q = (torch.randn((rows, num_q_heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )

    # Cover every boundary extra length (0, 1, 17, 64, 65, 128) and overlapping
    # token indices present in both banks with distinct KV payloads.
    main_len_pattern = [
        2048,
        512,
        130,
        64,
        17,
        0,
        2048,
        0,
        1024,
        300,
        90,
        128,
        1,
        77,
        1500,
        2048,
    ]
    extra_len_pattern = [128, 0, 1, 17, 64, 17, 65, 0, 128, 17, 1, 0, 128, 65, 64, 128]
    main_lens = [main_len_pattern[r % len(main_len_pattern)] for r in range(rows)]
    extra_lens = [extra_len_pattern[r % len(extra_len_pattern)] for r in range(rows)]

    selected = torch.full((rows, main_width), -1, dtype=torch.int32)
    extra_selected = torch.full((rows, extra_width), -1, dtype=torch.int32)
    for r, (ml, el) in enumerate(zip(main_lens, extra_lens, strict=True)):
        if ml > 0:
            selected[r, :ml] = torch.arange(ml, dtype=torch.int32) % main_tokens
        if el > 0:
            # Start at slot 0 so tokens [0..min(ml, el)) deliberately overlap
            # across Bank 0 and Bank 1 with distinct values.
            extra_selected[r, :el] = torch.arange(el, dtype=torch.int32) % extra_tokens
    if rows >= 4:
        # Inject -1 sentinel holes inside active ranges of both banks.
        selected[2, 5:9] = -1
        extra_selected[3, 2:5] = -1

    selected = selected.to(device)
    extra_selected = extra_selected.to(device)
    cache_lengths = torch.full((rows,), main_tokens, dtype=torch.int32, device=device)
    selected_lengths = torch.tensor(main_lens, dtype=torch.int32, device=device)
    extra_selected_lengths = torch.tensor(extra_lens, dtype=torch.int32, device=device)

    writer_main_plan = sparse_mla.plan_glm_nsa_cache_writer(
        main_kv_c, main_k_pe, main_cache, main_slots
    )
    writer_extra_plan = sparse_mla.plan_glm_nsa_cache_writer(
        extra_kv_c, extra_k_pe, extra_cache, extra_slots
    )
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=num_q_heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            max_batch=rows,
            max_kv_rows=main_tokens,
            kv_dtype=torch.uint8,
            head_dim=_GLM_Q_HEAD_DIM,
            v_head_dim=_GLM_V_HEAD_DIM,
            page_size=page_size,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=_GLM_FP8_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=extra_page_size,
            mode="decode",
            return_lse=return_lse,
        )
    )
    (spec,) = attn_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare_attn(st):
            runtime = st.bind(
                scratch=scratch,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=cache_lengths,
                nsa_cache_seqlens_int32=selected_lengths,
                kv_cache=main_cache,
                extra_kv_cache=extra_cache,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            return PreparedCall(
                run=lambda: st.run(
                    runtime, kv_cache=main_cache, extra_kv_cache=extra_cache
                ),
                owners=(runtime,),
            )

        session.prepare(
            (
                writer_main_plan.request(
                    name="bank0-writer",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(main_kv_c, main_k_pe, main_cache, main_slots)
                    ),
                ),
                writer_extra_plan.request(
                    name="bank1-writer",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            extra_kv_c, extra_k_pe, extra_cache, extra_slots
                        )
                    ),
                ),
                attn_plan.request(name="dual-decode", prepare_call=prepare_attn),
            )
        )
        session.freeze()

        main_cache.zero_()
        extra_cache.zero_()
        sparse_mla.concat_and_cache_glm_nsa_mla(
            main_kv_c, main_k_pe, main_cache, main_slots, plan=writer_main_plan
        )
        sparse_mla.concat_and_cache_glm_nsa_mla(
            extra_kv_c, extra_k_pe, extra_cache, extra_slots, plan=writer_extra_plan
        )

        binding = sparse_mla.bind(
            attn_plan,
            scratch=scratch,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_lengths=cache_lengths,
            selected_lengths=selected_lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected,
            extra_selected_lengths=extra_selected_lengths,
        )
        result = sparse_mla.run(binding)
        torch.cuda.synchronize(device)

    if return_lse:
        got_out, got_lse = result
    else:
        got_out, got_lse = result, None

    ref_out, ref_lse = _dual_bank_reference(
        q=q,
        main_cache=main_cache,
        main_indices=selected,
        main_lengths=selected_lengths,
        extra_cache=extra_cache,
        extra_indices=extra_selected,
        extra_lengths=extra_selected_lengths,
        sm_scale=_GLM_SM_SCALE,
    )
    _assert_matches_dual_reference(got_out, got_lse, ref_out, ref_lse)


@pytest.mark.parametrize("num_q_heads", [8, 16])
@pytest.mark.parametrize("rows", [64, 256])
@torch.inference_mode()
def test_glm54_dual_bank_extend_causal_swa_e2e_public_api(
    num_q_heads: int,
    rows: int,
) -> None:
    """End-to-end dual-bank extend/prefill with causal SWA=128 overlapping prefix."""
    device = require_sm120()
    page_size = 64
    extra_page_size = 64
    main_width = 2048
    extra_width = 128
    prefix_tokens = 256
    total_tokens = prefix_tokens + rows
    padded_tokens = ((total_tokens + page_size - 1) // page_size) * page_size

    gen = torch.Generator(device="cpu").manual_seed(2000 * num_q_heads + rows)
    main_kv_c = (torch.randn((total_tokens, _GLM_NOPE_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    main_k_pe = (torch.randn((total_tokens, _GLM_ROPE_DIM), generator=gen) * 0.30).to(
        device=device, dtype=torch.bfloat16
    )
    extra_kv_c = (torch.randn((total_tokens, _GLM_NOPE_DIM), generator=gen) * 0.40).to(
        device=device, dtype=torch.bfloat16
    )
    extra_k_pe = (torch.randn((total_tokens, _GLM_ROPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )

    main_cache = torch.zeros(
        (padded_tokens // page_size, page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    extra_cache = torch.zeros(
        (padded_tokens // extra_page_size, extra_page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)

    q = (torch.randn((rows, num_q_heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )

    # Query row r sits at logical position pos = prefix_tokens + r:
    # - Bank 0 holds causal prefix + chunk tokens selected from [0..pos]
    # - Bank 1 holds the causal sliding window [pos - 127 .. pos] (overlapping
    #   the trailing 128 tokens of Bank 0 with distinct cycle-1 KV values).
    selected = torch.full((rows, main_width), -1, dtype=torch.int32)
    extra_selected = torch.full((rows, extra_width), -1, dtype=torch.int32)
    main_lens = []
    extra_lens = []
    for r in range(rows):
        pos = prefix_tokens + r
        m_len = min(pos + 1, main_width)
        selected[r, :m_len] = torch.arange(m_len, dtype=torch.int32)
        main_lens.append(m_len)

        # Also exercise short/zero SWA windows on early rows alongside full 128.
        if r == 0:
            e_len = 0
        elif r == 1:
            e_len = 1
        elif r == 2:
            e_len = 17
        else:
            e_len = min(pos + 1, extra_width)
        if e_len > 0:
            start = pos + 1 - e_len
            extra_selected[r, :e_len] = torch.arange(start, pos + 1, dtype=torch.int32)
        extra_lens.append(e_len)

    selected = selected.to(device)
    extra_selected = extra_selected.to(device)
    cache_lengths = torch.full((rows,), total_tokens, dtype=torch.int32, device=device)
    selected_lengths = torch.tensor(main_lens, dtype=torch.int32, device=device)
    extra_selected_lengths = torch.tensor(extra_lens, dtype=torch.int32, device=device)

    writer_plan = sparse_mla.plan_glm_nsa_cache_writer(
        main_kv_c, main_k_pe, main_cache, slots
    )
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=num_q_heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            max_batch=rows,
            max_kv_rows=padded_tokens,
            kv_dtype=torch.uint8,
            head_dim=_GLM_Q_HEAD_DIM,
            v_head_dim=_GLM_V_HEAD_DIM,
            page_size=page_size,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=_GLM_FP8_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=extra_page_size,
            mode="extend",
            return_lse=True,
        )
    )
    (spec,) = attn_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare_attn(st):
            runtime = st.bind(
                scratch=scratch,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=cache_lengths,
                nsa_cache_seqlens_int32=selected_lengths,
                kv_cache=main_cache,
                extra_kv_cache=extra_cache,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            return PreparedCall(
                run=lambda: st.run(
                    runtime, kv_cache=main_cache, extra_kv_cache=extra_cache
                ),
                owners=(runtime,),
            )

        session.prepare(
            (
                writer_plan.request(
                    name="glm-nsa-writer",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(main_kv_c, main_k_pe, main_cache, slots)
                    ),
                ),
                attn_plan.request(name="dual-extend", prepare_call=prepare_attn),
            )
        )
        session.freeze()

        main_cache.zero_()
        extra_cache.zero_()
        sparse_mla.concat_and_cache_glm_nsa_mla(
            main_kv_c, main_k_pe, main_cache, slots, plan=writer_plan
        )
        sparse_mla.concat_and_cache_glm_nsa_mla(
            extra_kv_c, extra_k_pe, extra_cache, slots, plan=writer_plan
        )

        binding = sparse_mla.bind(
            attn_plan,
            scratch=scratch,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_lengths=cache_lengths,
            selected_lengths=selected_lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected,
            extra_selected_lengths=extra_selected_lengths,
        )
        got_out, got_lse = sparse_mla.run(binding)
        torch.cuda.synchronize(device)

    ref_out, ref_lse = _dual_bank_reference(
        q=q,
        main_cache=main_cache,
        main_indices=selected,
        main_lengths=selected_lengths,
        extra_cache=extra_cache,
        extra_indices=extra_selected,
        extra_lengths=extra_selected_lengths,
        sm_scale=_GLM_SM_SCALE,
    )
    _assert_matches_dual_reference(got_out, got_lse, ref_out, ref_lse)


@torch.inference_mode()
def test_glm54_single_and_dual_plans_coexist_in_one_session() -> None:
    """Cycle-0 single-bank and cycle-1 dual-bank plans prepare independently in one session."""
    device = require_sm120()
    rows, heads = 4, 8
    page_size = 64
    main_width = 256
    extra_width = 128
    tokens = 256

    gen = torch.Generator(device="cpu").manual_seed(5400)
    kv0_c = (torch.randn((tokens, _GLM_NOPE_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    kv0_pe = (torch.randn((tokens, _GLM_ROPE_DIM), generator=gen) * 0.30).to(
        device=device, dtype=torch.bfloat16
    )
    kv1_c = (torch.randn((tokens, _GLM_NOPE_DIM), generator=gen) * 0.45).to(
        device=device, dtype=torch.bfloat16
    )
    kv1_pe = (torch.randn((tokens, _GLM_ROPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )
    cache0 = torch.zeros(
        (tokens // page_size, page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    cache1 = torch.zeros_like(cache0)
    slots = torch.arange(tokens, dtype=torch.int64, device=device)

    q = (torch.randn((rows, heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    selected = (
        torch.arange(main_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    extra_selected = (
        torch.arange(extra_width, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    lengths = torch.tensor([256, 128, 64, 17], dtype=torch.int32, device=device)
    extra_lengths = torch.tensor([128, 17, 1, 0], dtype=torch.int32, device=device)

    writer_plan = sparse_mla.plan_glm_nsa_cache_writer(kv0_c, kv0_pe, cache0, slots)
    cycle0_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            mode="decode",
            return_lse=True,
        )
    )
    cycle1_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            kv_dtype=torch.uint8,
            model_type=ModelType.GLM_NSA,
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=page_size,
            mode="decode",
            return_lse=True,
        )
    )
    scratch0 = torch.empty(
        cycle0_plan.scratch_specs()[0].shape,
        dtype=cycle0_plan.scratch_specs()[0].dtype,
        device=device,
    )
    scratch1 = torch.empty(
        cycle1_plan.scratch_specs()[0].shape,
        dtype=cycle1_plan.scratch_specs()[0].dtype,
        device=device,
    )

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prep0(st):
            rt = st.bind(
                scratch=scratch0,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=lengths,
                nsa_cache_seqlens_int32=lengths,
                kv_cache=cache0,
            )
            return PreparedCall(run=lambda: st.run(rt, kv_cache=cache0), owners=(rt,))

        def prep1(st):
            rt = st.bind(
                scratch=scratch1,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=lengths,
                nsa_cache_seqlens_int32=lengths,
                kv_cache=cache0,
                extra_kv_cache=cache1,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_lengths,
            )
            return PreparedCall(
                run=lambda: st.run(rt, kv_cache=cache0, extra_kv_cache=cache1),
                owners=(rt,),
            )

        session.prepare(
            (
                writer_plan.request(
                    name="writer",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv0_c, kv0_pe, cache0, slots)
                    ),
                ),
                cycle0_plan.request(name="cycle0", prepare_call=prep0),
                cycle1_plan.request(name="cycle1", prepare_call=prep1),
            )
        )
        session.freeze()

        sparse_mla.concat_and_cache_glm_nsa_mla(
            kv0_c, kv0_pe, cache0, slots, plan=writer_plan
        )
        sparse_mla.concat_and_cache_glm_nsa_mla(
            kv1_c, kv1_pe, cache1, slots, plan=writer_plan
        )

        out0, lse0 = sparse_mla.run(
            sparse_mla.bind(
                cycle0_plan,
                scratch=scratch0,
                q=q,
                kv_cache=cache0,
                selected_indices=selected,
                cache_lengths=lengths,
                selected_lengths=lengths,
            )
        )
        out1, lse1 = sparse_mla.run(
            sparse_mla.bind(
                cycle1_plan,
                scratch=scratch1,
                q=q,
                kv_cache=cache0,
                selected_indices=selected,
                cache_lengths=lengths,
                selected_lengths=lengths,
                extra_kv_cache=cache1,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_lengths,
            )
        )
        torch.cuda.synchronize(device)

    # Row 3 has extra_len=0, so dual-bank matches single-bank on that row;
    # rows 0..2 attend to Bank 1 as well and must differ from single-bank.
    assert not torch.allclose(out0[:3], out1[:3], atol=1e-2)
    ref0_out, ref0_lse = _dual_bank_reference(
        q=q,
        main_cache=cache0,
        main_indices=selected,
        main_lengths=lengths,
        extra_cache=cache1,
        extra_indices=extra_selected,
        extra_lengths=torch.zeros_like(extra_lengths),
        sm_scale=_GLM_SM_SCALE,
    )
    ref1_out, ref1_lse = _dual_bank_reference(
        q=q,
        main_cache=cache0,
        main_indices=selected,
        main_lengths=lengths,
        extra_cache=cache1,
        extra_indices=extra_selected,
        extra_lengths=extra_lengths,
        sm_scale=_GLM_SM_SCALE,
    )
    _assert_matches_dual_reference(out0, lse0, ref0_out, ref0_lse)
    _assert_matches_dual_reference(out1, lse1, ref1_out, ref1_lse)


@pytest.mark.parametrize(
    "mode,heads,rows",
    [
        ("decode", 8, 4),
        ("decode", 16, 4),
        ("extend", 8, 64),
        ("extend", 16, 64),
    ],
)
@torch.no_grad()
def test_glm54_dual_bank_compiled_cuda_graph_zero_alloc(
    mode: str,
    heads: int,
    rows: int,
) -> None:
    """torch.compile + CUDA graph capture/replay over dual cache writes and dual attention.

    Verifies zero steady-state GPU allocations across replays with mutated
    live inputs, slot mappings, and dynamic extra_selected_lengths (0, 1, 17, 128).
    """
    device = require_sm120()
    page_size = 64
    extra_page_size = 64
    main_width = 2048
    extra_width = 128
    num_main_pages = 8
    num_extra_pages = 4
    main_cap = num_main_pages * page_size
    extra_cap = num_extra_pages * extra_page_size

    gen = torch.Generator(device="cpu").manual_seed(7700 + heads * 10 + rows)
    src_main_c = (torch.randn((rows, _GLM_NOPE_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    src_main_pe = (torch.randn((rows, _GLM_ROPE_DIM), generator=gen) * 0.30).to(
        device=device, dtype=torch.bfloat16
    )
    src_extra_c = (torch.randn((rows, _GLM_NOPE_DIM), generator=gen) * 0.40).to(
        device=device, dtype=torch.bfloat16
    )
    src_extra_pe = (torch.randn((rows, _GLM_ROPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )
    src_q = (torch.randn((rows, heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )

    # Fixed graph-owned buffers mutated in place between replays.
    kv0_c = torch.empty_like(src_main_c)
    kv0_pe = torch.empty_like(src_main_pe)
    kv1_c = torch.empty_like(src_extra_c)
    kv1_pe = torch.empty_like(src_extra_pe)
    q = torch.empty_like(src_q)

    main_cache = torch.zeros(
        (num_main_pages, page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    extra_cache = torch.zeros(
        (num_extra_pages, extra_page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    main_slots = torch.arange(rows, dtype=torch.int64, device=device)
    extra_slots = torch.arange(rows, dtype=torch.int64, device=device)

    selected = torch.full((rows, main_width), -1, dtype=torch.int32, device=device)
    extra_selected = torch.full(
        (rows, extra_width), -1, dtype=torch.int32, device=device
    )
    cache_lengths = torch.full((rows,), main_cap, dtype=torch.int32, device=device)
    selected_lengths = torch.full(
        (rows,), min(rows, main_width), dtype=torch.int32, device=device
    )
    extra_selected_lengths = torch.full(
        (rows,), min(rows, extra_width), dtype=torch.int32, device=device
    )

    kv0_c.copy_(src_main_c)
    kv0_pe.copy_(src_main_pe)
    kv1_c.copy_(src_extra_c)
    kv1_pe.copy_(src_extra_pe)
    q.copy_(src_q)
    selected[:, :rows] = main_slots.to(torch.int32)
    extra_selected[:, :rows] = extra_slots.to(torch.int32)

    writer_main_plan = sparse_mla.plan_glm_nsa_cache_writer(
        kv0_c, kv0_pe, main_cache, main_slots
    )
    writer_extra_plan = sparse_mla.plan_glm_nsa_cache_writer(
        kv1_c, kv1_pe, extra_cache, extra_slots
    )
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            max_batch=rows,
            max_kv_rows=main_cap,
            kv_dtype=torch.uint8,
            head_dim=_GLM_Q_HEAD_DIM,
            v_head_dim=_GLM_V_HEAD_DIM,
            page_size=page_size,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=_GLM_FP8_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=extra_page_size,
            mode=mode,
            return_lse=True,
        )
    )
    (spec,) = attn_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
    output = torch.empty(
        (rows, heads, _GLM_V_HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    lse = torch.empty((rows, heads), dtype=torch.float32, device=device)

    with PreparationSession(
        device=device, autotune=False, compile_workers=0
    ) as session:

        def prepare_attn(st):
            runtime = st.bind(
                scratch=scratch,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=cache_lengths,
                nsa_cache_seqlens_int32=selected_lengths,
                kv_cache=main_cache,
                extra_kv_cache=extra_cache,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            return PreparedCall(
                run=lambda: st.run(
                    runtime, kv_cache=main_cache, extra_kv_cache=extra_cache
                ),
                owners=(runtime,),
            )

        session.prepare(
            (
                writer_main_plan.request(
                    name="graph-writer-main",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv0_c, kv0_pe, main_cache, main_slots)
                    ),
                ),
                writer_extra_plan.request(
                    name="graph-writer-extra",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv1_c, kv1_pe, extra_cache, extra_slots)
                    ),
                ),
                attn_plan.request(name="graph-dual-attn", prepare_call=prepare_attn),
            )
        )
        binding = sparse_mla.bind(
            attn_plan,
            scratch=scratch,
            q=q,
            kv_cache=main_cache,
            selected_indices=selected,
            cache_lengths=cache_lengths,
            selected_lengths=selected_lengths,
            extra_kv_cache=extra_cache,
            extra_selected_indices=extra_selected,
            extra_selected_lengths=extra_selected_lengths,
        )

        def forward():
            kv0_c.copy_(src_main_c)
            kv0_pe.copy_(src_main_pe)
            kv1_c.copy_(src_extra_c)
            kv1_pe.copy_(src_extra_pe)
            q.copy_(src_q)
            sparse_mla.concat_and_cache_glm_nsa_mla(
                kv0_c, kv0_pe, main_cache, main_slots, plan=writer_main_plan
            )
            sparse_mla.concat_and_cache_glm_nsa_mla(
                kv1_c, kv1_pe, extra_cache, extra_slots, plan=writer_extra_plan
            )
            got_out, got_lse = sparse_mla.run(binding)
            output.copy_(got_out)
            lse.copy_(got_lse)
            scratch.fill_(255)
            q.zero_()

        compiled = torch.compile(forward, fullgraph=True, dynamic=False)
        compiled()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            compiled()
        session.freeze()

        try:
            # Pre-seed background tokens in both banks so replays can test
            # live lengths up to 128 even when rows == 4.
            seed_main = (
                torch.randn((main_cap, _GLM_NOPE_DIM), generator=gen) * 0.25
            ).to(device=device, dtype=torch.bfloat16)
            seed_main_pe = (
                torch.randn((main_cap, _GLM_ROPE_DIM), generator=gen) * 0.25
            ).to(device=device, dtype=torch.bfloat16)
            seed_extra = (
                torch.randn((extra_cap, _GLM_NOPE_DIM), generator=gen) * 0.35
            ).to(device=device, dtype=torch.bfloat16)
            seed_extra_pe = (
                torch.randn((extra_cap, _GLM_ROPE_DIM), generator=gen) * 0.35
            ).to(device=device, dtype=torch.bfloat16)

            # Mutate live inputs, slot offsets, and extra_selected_lengths across
            # replays covering extra_len in {0, 1, 17, 128}.
            replay_configs = [
                (0, [128, 17, 1, 0]),
                (64, [0, 128, 17, 1]),
                (128, [17, 65, 128, 128]),
            ]
            for offset, extra_pattern in replay_configs:
                src_main_c.normal_(std=0.25)
                src_main_pe.normal_(std=0.30)
                src_extra_c.normal_(std=0.40)
                src_extra_pe.normal_(std=0.35)
                src_q.normal_(std=0.25)

                main_slots.copy_(
                    (torch.arange(rows, dtype=torch.int64, device=device) + offset)
                    % main_cap
                )
                extra_slots.copy_(
                    (torch.arange(rows, dtype=torch.int64, device=device) + offset)
                    % extra_cap
                )

                # Fill caches with deterministic base records before each step.
                main_cache.zero_()
                extra_cache.zero_()
                for start in range(0, main_cap, rows):
                    sl = torch.arange(
                        start,
                        min(start + rows, main_cap),
                        dtype=torch.int64,
                        device=device,
                    )
                    if sl.numel() == rows:
                        sparse_mla.concat_and_cache_glm_nsa_mla(
                            seed_main[start : start + rows],
                            seed_main_pe[start : start + rows],
                            main_cache,
                            sl,
                            plan=writer_main_plan,
                        )
                for start in range(0, extra_cap, rows):
                    sl = torch.arange(
                        start,
                        min(start + rows, extra_cap),
                        dtype=torch.int64,
                        device=device,
                    )
                    if sl.numel() == rows:
                        sparse_mla.concat_and_cache_glm_nsa_mla(
                            seed_extra[start : start + rows],
                            seed_extra_pe[start : start + rows],
                            extra_cache,
                            sl,
                            plan=writer_extra_plan,
                        )

                selected.fill_(-1)
                extra_selected.fill_(-1)
                m_lens = []
                e_lens = []
                for r in range(rows):
                    ml = min(200 + (r % 64), main_cap)
                    el = extra_pattern[r % len(extra_pattern)]
                    selected[r, :ml] = torch.arange(
                        ml, dtype=torch.int32, device=device
                    )
                    if el > 0:
                        extra_selected[r, :el] = torch.arange(
                            el, dtype=torch.int32, device=device
                        )
                    m_lens.append(ml)
                    e_lens.append(el)
                selected_lengths.copy_(
                    torch.tensor(m_lens, dtype=torch.int32, device=device)
                )
                extra_selected_lengths.copy_(
                    torch.tensor(e_lens, dtype=torch.int32, device=device)
                )

                # Snapshot caches for eager vs graph exact comparison.
                base_main = main_cache.clone()
                base_extra = extra_cache.clone()

                kv0_c.copy_(src_main_c)
                kv0_pe.copy_(src_main_pe)
                kv1_c.copy_(src_extra_c)
                kv1_pe.copy_(src_extra_pe)
                q.copy_(src_q)
                sparse_mla.concat_and_cache_glm_nsa_mla(
                    kv0_c, kv0_pe, main_cache, main_slots, plan=writer_main_plan
                )
                sparse_mla.concat_and_cache_glm_nsa_mla(
                    kv1_c, kv1_pe, extra_cache, extra_slots, plan=writer_extra_plan
                )
                eager_out, eager_lse = sparse_mla_state(attn_plan, device=q.device).run(
                    binding.runtime, kv_cache=main_cache, extra_kv_cache=extra_cache
                )
                expected_out = eager_out.clone()
                expected_lse = eager_lse.clone()
                expected_main = main_cache.clone()
                expected_extra = extra_cache.clone()

                main_cache.copy_(base_main)
                extra_cache.copy_(base_extra)
                output.fill_(42.0)
                lse.fill_(42.0)
                torch.cuda.synchronize(device)

                before = _allocator_counters(device)
                graph.replay()
                torch.cuda.synchronize(device)
                after = _allocator_counters(device)

                assert before == after, (
                    f"unexpected CUDA allocations: {before} -> {after}"
                )
                torch.testing.assert_close(output, expected_out, rtol=0, atol=0)
                torch.testing.assert_close(lse, expected_lse, rtol=0, atol=0)
                torch.testing.assert_close(main_cache, expected_main, rtol=0, atol=0)
                torch.testing.assert_close(extra_cache, expected_extra, rtol=0, atol=0)

                ref_out, ref_lse = _dual_bank_reference(
                    q=src_q,
                    main_cache=main_cache,
                    main_indices=selected,
                    main_lengths=selected_lengths,
                    extra_cache=extra_cache,
                    extra_indices=extra_selected,
                    extra_lengths=extra_selected_lengths,
                    sm_scale=_GLM_SM_SCALE,
                )
                _assert_matches_dual_reference(output, lse, ref_out, ref_lse)
        finally:
            graph.reset()


@pytest.mark.parametrize("mode", ["decode", "extend"])
@pytest.mark.parametrize("num_q_heads", [8, 32])
@pytest.mark.parametrize("lse_scale", ["base2", "natural"])
@torch.inference_mode()
def test_glm54_dual_bank_distinct_extra_page_size_and_mg2(
    mode: str,
    num_q_heads: int,
    lse_scale: str,
) -> None:
    """Verify distinct extra_page_size=16 and 32-head mg_n_hg=2 dual-bank execution."""
    device = require_sm120()
    rows = 4 if mode == "decode" else 64
    page_size = 64
    extra_page_size = 16
    main_width = 512
    extra_width = 128
    main_tokens = 512
    extra_tokens = 256

    gen = torch.Generator(device="cpu").manual_seed(9100 + num_q_heads + rows)
    main_kv_c = (torch.randn((main_tokens, _GLM_NOPE_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    main_k_pe = (torch.randn((main_tokens, _GLM_ROPE_DIM), generator=gen) * 0.30).to(
        device=device, dtype=torch.bfloat16
    )
    extra_kv_c = (torch.randn((extra_tokens, _GLM_NOPE_DIM), generator=gen) * 0.40).to(
        device=device, dtype=torch.bfloat16
    )
    extra_k_pe = (torch.randn((extra_tokens, _GLM_ROPE_DIM), generator=gen) * 0.35).to(
        device=device, dtype=torch.bfloat16
    )

    main_cache = torch.zeros(
        (main_tokens // page_size, page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    extra_cache = torch.zeros(
        (extra_tokens // extra_page_size, extra_page_size, _GLM_FP8_RECORD_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    main_slots = torch.arange(main_tokens, dtype=torch.int64, device=device)
    extra_slots = torch.arange(extra_tokens, dtype=torch.int64, device=device)

    q = (torch.randn((rows, num_q_heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        device=device, dtype=torch.bfloat16
    )
    selected = torch.full((rows, main_width), -1, dtype=torch.int32)
    extra_selected = torch.full((rows, extra_width), -1, dtype=torch.int32)
    extra_pattern = [0, 1, 17, 128]
    main_lens = []
    extra_lens = []
    for r in range(rows):
        ml = 64 + (r * 13) % (main_width - 64)
        el = extra_pattern[r % len(extra_pattern)]
        selected[r, :ml] = torch.arange(ml, dtype=torch.int32)
        if el > 0:
            extra_selected[r, :el] = torch.arange(el, dtype=torch.int32)
        main_lens.append(ml)
        extra_lens.append(el)
    selected = selected.to(device)
    extra_selected = extra_selected.to(device)
    cache_lengths = torch.full((rows,), main_tokens, dtype=torch.int32, device=device)
    selected_lengths = torch.tensor(main_lens, dtype=torch.int32, device=device)
    extra_selected_lengths = torch.tensor(extra_lens, dtype=torch.int32, device=device)

    writer_main_plan = sparse_mla.plan_glm_nsa_cache_writer(
        main_kv_c, main_k_pe, main_cache, main_slots
    )
    writer_extra_plan = sparse_mla.plan_glm_nsa_cache_writer(
        extra_kv_c, extra_k_pe, extra_cache, extra_slots
    )
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=num_q_heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            max_batch=rows,
            kv_dtype=torch.uint8,
            head_dim=_GLM_Q_HEAD_DIM,
            v_head_dim=_GLM_V_HEAD_DIM,
            page_size=page_size,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=_GLM_FP8_RECORD_BYTES,
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=extra_page_size,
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
                cache_seqlens_int32=cache_lengths,
                nsa_cache_seqlens_int32=selected_lengths,
                kv_cache=main_cache,
                extra_kv_cache=extra_cache,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
            return PreparedCall(
                run=lambda: st.run(rt, kv_cache=main_cache, extra_kv_cache=extra_cache),
                owners=(rt,),
            )

        session.prepare(
            (
                writer_main_plan.request(
                    name="w-main",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(main_kv_c, main_k_pe, main_cache, main_slots)
                    ),
                ),
                writer_extra_plan.request(
                    name="w-extra",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            extra_kv_c, extra_k_pe, extra_cache, extra_slots
                        )
                    ),
                ),
                attn_plan.request(name="dual-attn", prepare_call=prepare_attn),
            )
        )
        session.freeze()

        sparse_mla.concat_and_cache_glm_nsa_mla(
            main_kv_c, main_k_pe, main_cache, main_slots, plan=writer_main_plan
        )
        sparse_mla.concat_and_cache_glm_nsa_mla(
            extra_kv_c, extra_k_pe, extra_cache, extra_slots, plan=writer_extra_plan
        )
        got_out, got_lse = sparse_mla.run(
            sparse_mla.bind(
                attn_plan,
                scratch=scratch,
                q=q,
                kv_cache=main_cache,
                selected_indices=selected,
                cache_lengths=cache_lengths,
                selected_lengths=selected_lengths,
                extra_kv_cache=extra_cache,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=extra_selected_lengths,
            )
        )
        torch.cuda.synchronize(device)

    ref_out, ref_lse_base2 = _dual_bank_reference(
        q=q,
        main_cache=main_cache,
        main_indices=selected,
        main_lengths=selected_lengths,
        extra_cache=extra_cache,
        extra_indices=extra_selected,
        extra_lengths=extra_selected_lengths,
        sm_scale=_GLM_SM_SCALE,
    )
    ref_lse = ref_lse_base2 * _LN2 if lse_scale == "natural" else ref_lse_base2
    _assert_matches_dual_reference(got_out, got_lse, ref_out, ref_lse)


def test_glm54_dual_bank_default_benchmark_call_cpu_contract():
    """Verify Plan._benchmark_call constructs and closes dual-bank GLM_NSA fixtures on CPU."""
    caps = sparse_mla.Caps(
        device="cpu",
        num_q_heads=16,
        max_q_rows=4,
        max_width=128,
        softmax_scale=_GLM_SM_SCALE,
        max_batch=4,
        max_kv_rows=128,
        kv_dtype=torch.uint8,
        head_dim=576,
        v_head_dim=512,
        page_size=64,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
        cache_record_bytes=656,
        mode="decode",
        has_extra_cache=True,
        max_extra_width=128,
        extra_page_size=64,
    )
    attn_plan = sparse_mla.plan(caps)
    assert attn_plan._benchmark_call is not None
    layout = plan_sparse_mla_scratch(caps)
    captured = {}

    class _FakeDualState:
        def __init__(self) -> None:
            self.caps = caps

        def scratch_specs(self):
            return layout.scratch_specs()

        def bind(self, **kwargs):
            captured["bind_kwargs"] = kwargs
            return layout.bind(**kwargs)

        def run(self, runtime, *, kv_cache, extra_kv_cache=None, attention_sink=None):
            captured["kv_cache"] = kv_cache
            captured["extra_kv_cache"] = extra_kv_cache
            captured["attention_sink"] = attention_sink
            return runtime.scratch.output_buffer[: caps.max_q_rows, : caps.num_q_heads]

    call = attn_plan._benchmark_call(_FakeDualState())
    try:
        assert call.owners == ()
        assert call.output is not None
        call.produce()
        call.invoke()
        assert captured["kv_cache"].shape == (2, 64, 656)
        assert captured["extra_kv_cache"].shape == (2, 64, 656)
        assert captured["bind_kwargs"]["extra_selected_indices"].shape == (4, 128)
        assert torch.equal(
            captured["bind_kwargs"]["extra_selected_lengths"],
            torch.full((4,), 128, dtype=torch.int32),
        )
    finally:
        call.close()
    assert call.output is None


@torch.no_grad()
def test_glm54_dual_bank_default_benchmark_call_autotune(tmp_path, monkeypatch):
    """Verify PreparationSession(autotune=True) races dual-bank splits via Plan._benchmark_call."""
    import weakref

    import b12x.attention.sparse_mla._preparation as sparse_mla_prep

    require_sm120()
    device = torch.device("cuda:0")
    monkeypatch.delenv("B12X_MLA_SM120_NUM_SPLITS", raising=False)
    monkeypatch.delenv("B12X_AUTOTUNE_EFFORT", raising=False)

    rows, heads, main_width, extra_width = 4, 16, 128, 128
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=device,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=main_width,
            softmax_scale=_GLM_SM_SCALE,
            max_batch=rows,
            max_kv_rows=main_width,
            kv_dtype=torch.uint8,
            head_dim=576,
            v_head_dim=512,
            page_size=64,
            model_type=ModelType.GLM_NSA,
            scale_format=ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=656,
            mode="decode",
            has_extra_cache=True,
            max_extra_width=extra_width,
            extra_page_size=64,
        )
    )
    assert attn_plan._benchmark_call is not None

    fixture_builds = 0
    orig_make_fixture = sparse_mla_prep._make_sparse_mla_benchmark_fixture

    def _counting_make_fixture(*args, **kwargs):
        nonlocal fixture_builds
        fixture_builds += 1
        return orig_make_fixture(*args, **kwargs)

    monkeypatch.setattr(
        sparse_mla_prep, "_make_sparse_mla_benchmark_fixture", _counting_make_fixture
    )

    (spec,) = attn_plan.scratch_specs()
    scratch = torch.zeros(spec.shape, dtype=spec.dtype, device=device)
    q = torch.zeros((rows, heads, 576), dtype=torch.bfloat16, device=device)
    main_cache = torch.zeros((2, 64, 656), dtype=torch.uint8, device=device)
    extra_cache = torch.zeros((2, 64, 656), dtype=torch.uint8, device=device)
    selected = torch.zeros((rows, main_width), dtype=torch.int32, device=device)
    extra_selected = torch.zeros((rows, extra_width), dtype=torch.int32, device=device)
    lengths = torch.zeros((rows,), dtype=torch.int32, device=device)

    with PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        cache_dir=tmp_path,
        rounds=2,
    ) as session:
        candidates = list(TUNING.choices(attn_plan.query, session.device.identity))
        assert len(candidates) > 1

        def prepare_attn(st):
            rt = st.bind(
                scratch=scratch,
                q=q,
                selected_indices=selected,
                cache_seqlens_int32=lengths,
                nsa_cache_seqlens_int32=lengths,
                kv_cache=main_cache,
                extra_kv_cache=extra_cache,
                extra_selected_indices=extra_selected,
                extra_selected_lengths=lengths,
            )
            return PreparedCall(
                run=lambda: st.run(rt, kv_cache=main_cache, extra_kv_cache=extra_cache),
                owners=(rt,),
            )

        result = session.prepare(
            (
                attn_plan.request(
                    name="dual-autotune",
                    prepare_call=prepare_attn,
                    retain_benchmark_call=True,
                ),
            )
        )
        assert fixture_builds >= 1
        assert attn_plan.selection.source == "tuned"
        assert isinstance(attn_plan.selection.config, SparseMlaConfig)
        assert type(attn_plan.selection.config.num_splits) is int
        assert 1 <= attn_plan.selection.config.num_splits <= 4
        assert attn_plan.selection.config.dsv4_heads_per_block is None
        assert not q.count_nonzero()
        assert not main_cache.count_nonzero()
        assert not extra_cache.count_nonzero()
        assert not lengths.count_nonzero()

        bench = result.benchmark_calls["dual-autotune"]
        try:
            bench.produce()
            bench_out = bench.invoke()
            if isinstance(bench_out, tuple):
                bench_out = bench_out[0]
            torch.cuda.synchronize(device)
            assert torch.isfinite(bench_out.float()).all()
            assert bench_out.abs().max().item() > 0
            out_ref = weakref.ref(bench_out)
            del bench_out
        finally:
            result.close()
        assert bench.output is None
        assert out_ref() is None
        with pytest.raises(RuntimeError, match="closed"):
            bench.run()
        session.freeze()
