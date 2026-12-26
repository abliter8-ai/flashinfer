"""CPU and SM120 CUDA tests for homogeneous dual-bank GLM_NSA MLA support."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.mla.kernel import (
    LAST_DECODE_PLAN,
    compile_unified_decode_launch,
    prepare_unified_decode_launch,
    run_prepared_unified_decode,
    run_unified_decode,
)
from b12x.attention._shared.mla.kv_cache import concat_and_cache_nvfp4_mla_fp8_rope
from b12x.attention._shared.mla.prefill_mg import run_unified_prefill_mg
from b12x.attention._shared.mla.reference import (
    pack_mla_kv_cache_reference,
    unpack_mla_kv_cache_reference,
)
from b12x.testing.reference.helpers import dequantize_nvfp4_mla_nope
from b12x.attention._shared.mla.smem import (
    SM120_SMEM_CARVEOUT_BYTES,
    get_unified_shared_storage_cls,
    make_smem_layout,
)
from b12x.attention._shared.mla.smem_mg import (
    get_prefill_mg_shared_storage_cls,
    make_smem_layout_mg,
)
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
    resolve_unplanned_traits,
)

_GLM_Q_HEAD_DIM = 576
_GLM_V_HEAD_DIM = 512
_GLM_NOPE_DIM = 512
_GLM_ROPE_DIM = 64
_GLM_FP8_RECORD_BYTES = 656
_SM_SCALE = 1.0 / math.sqrt(_GLM_Q_HEAD_DIM)
_LN2 = math.log(2.0)


def _require_sm120() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device is required for SM120 MLA dual-bank tests")
    major, _ = torch.cuda.get_device_capability()
    if major < 12:
        pytest.skip(f"SM120+ GPU required, found compute capability {major}.x")
    return torch.device("cuda")


def _make_decode_workspace(
    device: torch.device,
    *,
    rows: int,
    heads: int,
    max_chunks: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        max_chunks_per_row=max_chunks,
        output_buffer=torch.empty(
            (rows, heads, _GLM_V_HEAD_DIM), dtype=torch.bfloat16, device=device
        ),
        tmp_output=torch.empty(
            (rows, heads, max_chunks, _GLM_V_HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        ),
        tmp_lse=torch.empty(
            (rows, heads, max_chunks), dtype=torch.float32, device=device
        ),
        final_lse=torch.empty((rows, heads), dtype=torch.float32, device=device),
        num_chunks_ptr=torch.tensor([max_chunks], dtype=torch.int32, device=device),
    )


def _pack_glm_fp8_bank(
    device: torch.device,
    *,
    num_blocks: int,
    page_size: int,
    seed: int,
    nope_scale: float = 0.25,
    rope_scale: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a paged 656-byte FP8 GLM KV bank and return (paged_u8, flat_packed)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_tokens = num_blocks * page_size
    k_nope = (
        torch.randn((total_tokens, _GLM_NOPE_DIM), generator=gen) * nope_scale
    ).to(torch.bfloat16)
    k_rope = (
        torch.randn((total_tokens, _GLM_ROPE_DIM), generator=gen) * rope_scale
    ).to(torch.bfloat16)
    packed = pack_mla_kv_cache_reference(k_nope.to(device), k_rope.to(device))
    paged = packed.reshape(num_blocks, page_size, _GLM_FP8_RECORD_BYTES).contiguous()
    return paged, packed


def _dual_bank_glm_fp8_reference(
    *,
    q_all: torch.Tensor,
    main_packed: torch.Tensor,
    main_indices: torch.Tensor,
    main_lengths: torch.Tensor,
    extra_packed: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_lengths: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 single-softmax reference over main and extra packed GLM banks.

    Concatenates valid entries from both banks in order so overlapping token
    indices across the two banks both contribute to the softmax, matching
    cycle-1 attention in GLM-5.4.
    """
    main_kv = unpack_mla_kv_cache_reference(main_packed).squeeze(1).to(torch.float32)
    extra_kv = unpack_mla_kv_cache_reference(extra_packed).squeeze(1).to(torch.float32)

    rows, heads, _ = q_all.shape
    q_f = q_all.to(torch.float32)
    out = torch.zeros(
        (rows, heads, _GLM_V_HEAD_DIM), dtype=torch.float32, device=q_all.device
    )
    lse_base2 = torch.full(
        (rows, heads), float("-inf"), dtype=torch.float32, device=q_all.device
    )
    tiny = torch.finfo(torch.float32).tiny

    for r in range(rows):
        m_len = int(main_lengths[r].item())
        e_len = int(extra_lengths[r].item())
        m_idx = main_indices[r, :m_len].to(torch.long)
        e_idx = extra_indices[r, :e_len].to(torch.long)
        m_idx = m_idx[(m_idx >= 0) & (m_idx < main_kv.shape[0])]
        e_idx = e_idx[(e_idx >= 0) & (e_idx < extra_kv.shape[0])]

        k_parts = []
        v_parts = []
        if m_idx.numel() > 0:
            k_parts.append(main_kv.index_select(0, m_idx))
            v_parts.append(main_kv.index_select(0, m_idx)[:, :_GLM_V_HEAD_DIM])
        if e_idx.numel() > 0:
            k_parts.append(extra_kv.index_select(0, e_idx))
            v_parts.append(extra_kv.index_select(0, e_idx)[:, :_GLM_V_HEAD_DIM])
        if not k_parts:
            continue

        k_cat = torch.cat(k_parts, dim=0)
        v_cat = torch.cat(v_parts, dim=0)
        scores = torch.matmul(q_f[r], k_cat.transpose(0, 1)) * float(sm_scale)
        row_max = scores.amax(dim=-1, keepdim=True)
        exp_scores = torch.exp(scores - row_max)
        denom = exp_scores.sum(dim=-1, keepdim=True)
        probs = exp_scores / denom.clamp_min(tiny)
        out[r] = torch.matmul(probs, v_cat)
        lse_base2[r] = (torch.log(denom) + row_max).squeeze(-1) / _LN2

    return out.to(torch.bfloat16), lse_base2


def _assert_matches_dual_reference(
    got_out: torch.Tensor,
    got_lse: torch.Tensor,
    ref_out: torch.Tensor,
    ref_lse: torch.Tensor,
    *,
    cos_min: float = 0.998,
    max_abs_tol: float = 3e-2,
    lse_tol: float = 5e-2,
) -> None:
    assert got_out.shape == ref_out.shape
    assert got_lse.shape == ref_lse.shape
    for r in range(ref_out.shape[0]):
        ref_finite = torch.isfinite(ref_lse[r])
        if not ref_finite.any():
            assert torch.equal(got_out[r], torch.zeros_like(got_out[r]))
            assert torch.isneginf(got_lse[r]).all()
            continue
        assert torch.isfinite(got_out[r].float()).all(), f"row {r} non-finite output"
        assert torch.isfinite(got_lse[r]).all(), f"row {r} non-finite lse"
        cos = torch.nn.functional.cosine_similarity(
            got_out[r].float().flatten(),
            ref_out[r].float().flatten(),
            dim=0,
        ).item()
        max_abs = (got_out[r].float() - ref_out[r].float()).abs().max().item()
        lse_err = (got_lse[r].float() - ref_lse[r].float()).abs().max().item()
        assert cos > cos_min, f"row {r}: cos={cos:.6f} <= {cos_min}"
        assert max_abs < max_abs_tol, f"row {r}: max_abs={max_abs:.6f} >= {max_abs_tol}"
        assert lse_err < lse_tol, f"row {r}: lse_err={lse_err:.6f} >= {lse_tol}"


# ---------------------------------------------------------------------------
# CPU trait and shared-memory layout tests
# ---------------------------------------------------------------------------


def test_traits_has_extra_cache_and_layout_properties() -> None:
    dsv4 = make_unified_traits(ModelType.DSV4, ComputeMode.FP8, ScaleFormat.UE8M0_BYTE)
    assert dsv4.has_extra_cache is True
    assert dsv4.is_dsv4_layout is True
    assert dsv4.has_ue8m0_footer is True

    dsv41 = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
    )
    assert dsv41.has_extra_cache is True
    assert dsv41.is_dsv4_layout is True
    assert dsv41.has_ue8m0_footer is False

    for kw in (
        dict(compute_mode=ComputeMode.FP8, scale_format=ScaleFormat.ARBITRARY_FP32),
        dict(
            compute_mode=ComputeMode.BF16,
            scale_format=ScaleFormat.NVFP4_E4M3,
            fp8_rope=False,
        ),
        dict(
            compute_mode=ComputeMode.BF16,
            scale_format=ScaleFormat.NVFP4_E4M3,
            fp8_rope=True,
        ),
        dict(
            compute_mode=ComputeMode.BF16,
            scale_format=ScaleFormat.NVFP4_E4M3,
            fp8_rope=True,
            latent_scale_per_token=True,
        ),
    ):
        single = make_unified_traits(ModelType.GLM_NSA, **kw)
        dual = make_unified_traits(ModelType.GLM_NSA, **kw, has_extra_cache=True)
        assert single.has_extra_cache is False
        assert dual.has_extra_cache is True
        assert single.is_dsv4_layout is False
        assert dual.is_dsv4_layout is False
        assert single.has_ue8m0_footer is False
        assert dual.has_ue8m0_footer is False
        assert replace(single, has_extra_cache=True) == dual

    unplanned_fp8 = resolve_unplanned_traits(
        576, torch.uint8, 656, model_type=ModelType.GLM_NSA, has_extra_cache=True
    )
    assert unplanned_fp8.has_extra_cache is True
    assert unplanned_fp8.scale_format == ScaleFormat.ARBITRARY_FP32

    unplanned_nvfp4_432 = resolve_unplanned_traits(
        576,
        torch.uint8,
        432,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.NVFP4_E4M3,
        has_extra_cache=True,
    )
    assert unplanned_nvfp4_432.has_extra_cache is True
    assert unplanned_nvfp4_432.fp8_rope is False

    unplanned_nvfp4_368 = resolve_unplanned_traits(
        576,
        torch.uint8,
        368,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.NVFP4_E4M3,
        has_extra_cache=True,
    )
    assert unplanned_nvfp4_368.has_extra_cache is True
    assert unplanned_nvfp4_368.fp8_rope is True

    glm_next = make_unified_traits(
        ModelType.GLM_NEXT, ComputeMode.FP8, ScaleFormat.ARBITRARY_FP32
    )
    assert glm_next.has_extra_cache is False
    assert glm_next.is_dsv4_layout is False
    assert glm_next.has_ue8m0_footer is False

    with pytest.raises(ValueError, match="GLM_NEXT"):
        make_unified_traits(
            ModelType.GLM_NEXT,
            ComputeMode.FP8,
            ScaleFormat.ARBITRARY_FP32,
            has_extra_cache=True,
        )
    with pytest.raises(ValueError, match="GLM_NEXT"):
        make_unified_traits(
            ModelType.GLM_NEXT,
            ComputeMode.BF16,
            ScaleFormat.NVFP4_E4M3,
            fp8_rope=False,
            latent_scale_per_token=True,
            has_extra_cache=True,
        )
    with pytest.raises(ValueError, match="GLM_NEXT"):
        resolve_unplanned_traits(
            512,
            torch.uint8,
            528,
            model_type=ModelType.GLM_NEXT,
            has_extra_cache=True,
        )


def test_smem_layouts_preserve_baseline_offsets_and_match_glm_dual() -> None:
    expected_decode = {
        "DSV4_FP8": (
            95616,
            {
                "q_rope": 0,
                "q_fp8": 2304,
                "q_sc": 9728,
                "kv_fp8": 10240,
                "kv_sc": 69632,
                "kv_rope": 70656,
                "mbar": 87040,
                "reduce": 87072,
                "w_head_sc": 88096,
                "w_fp8": 88544,
                "token_idx": 91104,
                "sm_p_full": 91648,
                "w_head_sc2": 93952,
            },
        ),
        "DSV41_BF16": (
            97024,
            {
                "q_rope": 0,
                "q_fp8": 256,
                "q_sc": 16896,
                "kv_fp8": 17408,
                "kv_sc": 87040,
                "kv_rope": 88064,
                "mbar": 88320,
                "reduce": 88352,
                "w_head_sc": 89376,
                "w_fp8": 89888,
                "token_idx": 92448,
                "sm_p_full": 93056,
                "w_head_sc2": 95360,
            },
        ),
        "DSV41_FP8": (
            99072,
            {
                "q_rope": 0,
                "q_fp8": 256,
                "q_sc": 8704,
                "kv_fp8": 9216,
                "kv_sc": 89088,
                "kv_rope": 90112,
                "mbar": 90368,
                "reduce": 90400,
                "w_head_sc": 91424,
                "w_fp8": 91936,
                "token_idx": 94496,
                "sm_p_full": 95104,
                "w_head_sc2": 97408,
            },
        ),
        "GLM_NEXT_FP8": (
            85888,
            {
                "q_rope": 0,
                "q_fp8": 256,
                "q_sc": 8704,
                "kv_fp8": 8960,
                "kv_rope": 76544,
                "mbar": 76800,
                "reduce": 76832,
                "w_head_sc": 77856,
                "w_fp8": 78112,
                "token_idx": 83232,
                "sm_p_full": 83840,
            },
        ),
        "GLM_NSA_FP8": (
            101248,
            {
                "q_rope": 0,
                "q_fp8": 2048,
                "q_sc": 10496,
                "kv_fp8": 10752,
                "kv_rope": 78336,
                "mbar": 94720,
                "reduce": 94752,
                "w_head_sc": 95776,
                "w_fp8": 96032,
                "token_idx": 98592,
                "sm_p_full": 99200,
            },
        ),
        "GLM_NSA_NVFP4_432": (
            79232,
            {
                "q_rope": 0,
                "q_fp8": 2048,
                "q_sc": 18688,
                "kv_fp8": 19200,
                "kv_rope": 56064,
                "mbar": 72448,
                "reduce": 72480,
                "w_head_sc": 73504,
                "w_fp8": 74016,
                "token_idx": 76576,
                "sm_p_full": 77184,
            },
        ),
        "GLM_NSA_NVFP4_368_PT": (
            79744,
            {
                "q_rope": 0,
                "q_fp8": 2048,
                "q_sc": 18688,
                "kv_fp8": 19200,
                "kv_sc": 56064,
                "kv_rope": 56576,
                "mbar": 72960,
                "reduce": 72992,
                "w_head_sc": 74016,
                "w_fp8": 74528,
                "token_idx": 77088,
                "sm_p_full": 77696,
            },
        ),
    }

    expected_mg2 = {
        "DSV4_FP8": (
            88448,
            {
                "q_rope": 0,
                "q_fp8": 4096,
                "q_sc": 18944,
                "kv_fp8": 19840,
                "kv_sc": 79232,
                "mbar": 80256,
                "reduce": 80288,
                "w_head_sc": 82336,
                "w_fp8": 83232,
            },
        ),
        "DSV41_BF16": (
            99968,
            {
                "q_nope_bf16": 0,
                "kv_fp8": 33280,
                "mbar": 91648,
                "reduce": 91728,
                "w_head_sc": 93776,
                "w_fp8": 94800,
            },
        ),
        "GLM_NEXT_FP8": (
            99456,
            {
                "q_fp8": 0,
                "q_sc": 16896,
                "kv_fp8": 17408,
                "mbar": 84992,
                "reduce": 85024,
                "w_head_sc": 87072,
                "w_fp8": 89120,
            },
        ),
        "GLM_NSA_FP8": (
            97920,
            {
                "q_fp8": 0,
                "q_sc": 16896,
                "kv_fp8": 17408,
                "mbar": 84992,
                "reduce": 85024,
                "w_head_sc": 87072,
                "w_fp8": 87584,
            },
        ),
        "GLM_NSA_NVFP4_432": (
            78464,
            {
                "q_nope_bf16": 0,
                "kv_fp8": 33280,
                "mbar": 70144,
                "reduce": 70176,
                "w_head_sc": 72224,
                "w_fp8": 73248,
            },
        ),
        "GLM_NSA_NVFP4_368_PT": (
            78976,
            {
                "q_nope_bf16": 0,
                "kv_fp8": 33280,
                "kv_sc": 70144,
                "mbar": 70656,
                "reduce": 70688,
                "w_head_sc": 72736,
                "w_fp8": 73760,
            },
        ),
    }

    trait_map = {
        "DSV4_FP8": make_unified_traits(
            ModelType.DSV4, ComputeMode.FP8, ScaleFormat.UE8M0_BYTE
        ),
        "DSV41_BF16": make_unified_traits(
            ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
        ),
        "DSV41_FP8": replace(
            make_unified_traits(
                ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3
            ),
            compute_mode=ComputeMode.FP8,
            fp8_internal=True,
            q_nope_stride=528,
            kv_smem_stride=624,
        ),
        "GLM_NEXT_FP8": make_unified_traits(
            ModelType.GLM_NEXT, ComputeMode.FP8, ScaleFormat.ARBITRARY_FP32
        ),
        "GLM_NSA_FP8": make_unified_traits(
            ModelType.GLM_NSA, ComputeMode.FP8, ScaleFormat.ARBITRARY_FP32
        ),
        "GLM_NSA_NVFP4_432": make_unified_traits(
            ModelType.GLM_NSA,
            ComputeMode.BF16,
            ScaleFormat.NVFP4_E4M3,
            fp8_rope=False,
        ),
        "GLM_NSA_NVFP4_368_PT": make_unified_traits(
            ModelType.GLM_NSA,
            ComputeMode.BF16,
            ScaleFormat.NVFP4_E4M3,
            fp8_rope=True,
            latent_scale_per_token=True,
        ),
    }

    for name, (exp_total, exp_offsets) in expected_decode.items():
        t = trait_map[name]
        layout = make_smem_layout(t)
        storage = get_unified_shared_storage_cls(t)
        assert layout.total_bytes == exp_total, name
        assert layout.total_bytes < SM120_SMEM_CARVEOUT_BYTES, name
        assert dict(storage._offsets) == exp_offsets, name

    for name, (exp_total, exp_offsets) in expected_mg2.items():
        t = trait_map[name]
        layout_mg = make_smem_layout_mg(t, mg_n_hg=2)
        storage_mg = get_prefill_mg_shared_storage_cls(t, mg_n_hg=2)
        assert layout_mg.total_bytes == exp_total, name
        assert layout_mg.total_bytes < SM120_SMEM_CARVEOUT_BYTES, name
        assert dict(storage_mg._offsets) == exp_offsets, name

    for kw in (
        dict(compute_mode=ComputeMode.FP8, scale_format=ScaleFormat.ARBITRARY_FP32),
        dict(compute_mode=ComputeMode.BF16, scale_format=ScaleFormat.ARBITRARY_FP32),
        dict(
            compute_mode=ComputeMode.BF16,
            scale_format=ScaleFormat.NVFP4_E4M3,
            fp8_rope=False,
        ),
        dict(
            compute_mode=ComputeMode.BF16,
            scale_format=ScaleFormat.NVFP4_E4M3,
            fp8_rope=True,
        ),
        dict(
            compute_mode=ComputeMode.BF16,
            scale_format=ScaleFormat.NVFP4_E4M3,
            fp8_rope=True,
            latent_scale_per_token=True,
        ),
    ):
        t_single = make_unified_traits(ModelType.GLM_NSA, **kw, has_extra_cache=False)
        t_dual = make_unified_traits(ModelType.GLM_NSA, **kw, has_extra_cache=True)

        assert make_smem_layout(t_dual) == make_smem_layout(t_single)
        s_single = get_unified_shared_storage_cls(t_single)
        s_dual = get_unified_shared_storage_cls(t_dual)
        assert dict(s_dual._offsets) == dict(s_single._offsets)
        assert int(s_dual.size_in_bytes()) == int(s_single.size_in_bytes())
        if not kw.get("latent_scale_per_token", False):
            assert "kv_sc" not in s_dual._offsets
        assert "w_head_sc2" not in s_dual._offsets

        for nhg in (1, 2):
            assert make_smem_layout_mg(t_dual, mg_n_hg=nhg) == make_smem_layout_mg(
                t_single, mg_n_hg=nhg
            )
            sm_single = get_prefill_mg_shared_storage_cls(t_single, mg_n_hg=nhg)
            sm_dual = get_prefill_mg_shared_storage_cls(t_dual, mg_n_hg=nhg)
            assert dict(sm_dual._offsets) == dict(sm_single._offsets)
            assert int(sm_dual.size_in_bytes()) == int(sm_single.size_in_bytes())


def test_glm_next_dual_cache_rejected_by_decode_and_prefill() -> None:
    q = torch.empty((1, 16, 512), dtype=torch.bfloat16)
    kv = torch.empty((2, 64, 528), dtype=torch.uint8)
    idx = torch.zeros((1, 64), dtype=torch.int32)
    lens = torch.full((1,), 64, dtype=torch.int32)
    ws = SimpleNamespace(max_chunks_per_row=4)

    with pytest.raises(ValueError, match="GLM_NSA"):
        run_unified_decode(
            q_all=q,
            swa_k_cache=kv,
            swa_indices=idx,
            swa_topk_lengths=lens,
            indexed_k_cache=kv,
            indexed_indices=idx,
            indexed_topk_lengths=lens,
            indexed_page_size=64,
            workspace=ws,
            sm_scale=0.1,
            swa_page_size=64,
            model_type_override=ModelType.GLM_NEXT,
        )

    with pytest.raises(ValueError, match="GLM_NEXT"):
        prepare_unified_decode_launch(
            q_all=q,
            swa_k_cache=kv,
            swa_indices=idx,
            indexed_k_cache=kv,
            indexed_indices=idx,
            indexed_page_size=64,
            workspace=ws,
            swa_page_size=64,
            sm_count=188,
            model_type_override=ModelType.GLM_NEXT,
        )

    with pytest.raises(ValueError, match="GLM_NSA"):
        run_unified_prefill_mg(
            q=q,
            kv_cache=kv,
            topk_indices=idx,
            topk_length=lens,
            extra_kv_cache=kv,
            extra_indices=idx,
            extra_topk_length=lens,
            extra_page_block_size=64,
            sm_scale=0.1,
            page_block_size=64,
            model_type=ModelType.GLM_NEXT,
        )


# ---------------------------------------------------------------------------
# SM120 CUDA dual-bank GLM_NSA parity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_q_heads", [8, 16])
@pytest.mark.parametrize("forced_num_splits", [1, 4])
@pytest.mark.parametrize("extra_page_size", [16, 64])
@torch.inference_mode()
def test_glm54_decode_dual_bank_fp8_matches_reference(
    num_q_heads: int,
    forced_num_splits: int,
    extra_page_size: int,
) -> None:
    """Verify kernel.py dual-bank decode for GLM_NSA FP8 (656B records).

    Covers both native_glm_h8 (heads=8) and packed_glm_generic (heads=16),
    single-split direct output and multi-split merge with return_lse=True,
    extra_len in {0, 17, 64, 65, 128}, empty main bank, empty both banks,
    and overlapping physical indices across distinct main/extra banks.
    """
    device = _require_sm120()
    main_page_size = 64
    main_blocks = 8  # 512 slots
    extra_blocks = max(4, 256 // extra_page_size)
    main_topk = 256  # 4 chunks
    extra_topk = 128  # 2 chunks (GLM-5.4 SWA=128)

    main_paged, main_packed = _pack_glm_fp8_bank(
        device,
        num_blocks=main_blocks,
        page_size=main_page_size,
        seed=101,
        nope_scale=0.25,
        rope_scale=0.30,
    )
    extra_paged, extra_packed = _pack_glm_fp8_bank(
        device,
        num_blocks=extra_blocks,
        page_size=extra_page_size,
        seed=202,
        nope_scale=0.40,
        rope_scale=0.35,
    )

    # Row scenarios:
    # 0: extra_len = 0 (main only)
    # 1: extra_len = 17 (partial single extra chunk, overlapping slots 0..16)
    # 2: extra_len = 64 (exact 1 extra chunk, overlapping slots 0..63)
    # 3: extra_len = 65 (crosses chunk boundary into chunk 1)
    # 4: extra_len = 128 (full 2 extra chunks, overlapping slots 0..127)
    # 5: main_len = 0, extra_len = 17 (extra bank only)
    # 6: main_len = 0, extra_len = 0 (all empty -> zero output, -inf LSE)
    # 7: mixed valid + -1 sentinels inside both main and extra prefixes
    main_lens_list = [140, 200, 128, 73, 256, 0, 0, 90]
    extra_lens_list = [0, 17, 64, 65, 128, 17, 0, 80]
    rows = len(main_lens_list)

    gen = torch.Generator(device="cpu").manual_seed(303)
    q = (torch.randn((rows, num_q_heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        dtype=torch.bfloat16, device=device
    )
    main_indices = torch.full((rows, main_topk), -1, dtype=torch.int32)
    extra_indices = torch.full((rows, extra_topk), -1, dtype=torch.int32)

    main_cap = main_blocks * main_page_size
    extra_cap = extra_blocks * extra_page_size
    for r, (ml, el) in enumerate(zip(main_lens_list, extra_lens_list, strict=True)):
        if ml > 0:
            # Start at 0 so rows with el > 0 deliberately overlap slot IDs
            # [0..min(ml, el)) across the two distinct KV banks.
            main_indices[r, :ml] = torch.arange(ml, dtype=torch.int32) % main_cap
        if el > 0:
            extra_indices[r, :el] = torch.arange(el, dtype=torch.int32) % extra_cap
    # Row 7: inject explicit -1 holes inside active prefixes.
    main_indices[7, 5:12] = -1
    main_indices[7, 64:70] = -1
    extra_indices[7, 3:9] = -1
    extra_indices[7, 64:68] = -1

    main_indices = main_indices.to(device)
    extra_indices = extra_indices.to(device)
    main_lengths = torch.tensor(main_lens_list, dtype=torch.int32, device=device)
    extra_lengths = torch.tensor(extra_lens_list, dtype=torch.int32, device=device)

    max_chunks = (main_topk + 63) // 64 + (extra_topk + 63) // 64
    workspace = _make_decode_workspace(
        device, rows=rows, heads=num_q_heads, max_chunks=max_chunks
    )

    got_out, got_lse = run_unified_decode(
        q_all=q,
        swa_k_cache=main_paged,
        swa_indices=main_indices,
        swa_topk_lengths=main_lengths,
        indexed_k_cache=extra_paged,
        indexed_indices=extra_indices,
        indexed_topk_lengths=extra_lengths,
        indexed_page_size=extra_page_size,
        workspace=workspace,
        sm_scale=_SM_SCALE,
        swa_page_size=main_page_size,
        return_lse=True,
        lse_scale="base2",
        forced_num_splits=forced_num_splits,
        model_type_override=ModelType.GLM_NSA,
        scale_format_override=ScaleFormat.ARBITRARY_FP32,
    )
    torch.cuda.synchronize(device)

    assert LAST_DECODE_PLAN["has_extra"] is True
    assert LAST_DECODE_PLAN["native_glm_h8"] is (num_q_heads == 8)
    assert LAST_DECODE_PLAN["direct_output"] is (forced_num_splits == 1)

    ref_out, ref_lse = _dual_bank_glm_fp8_reference(
        q_all=q,
        main_packed=main_packed,
        main_indices=main_indices,
        main_lengths=main_lengths,
        extra_packed=extra_packed,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        sm_scale=_SM_SCALE,
    )
    _assert_matches_dual_reference(got_out, got_lse, ref_out, ref_lse)


@pytest.mark.parametrize(
    "num_q_heads,mg_n_hg",
    [
        (8, 1),
        (16, 1),
        (32, 2),
    ],
)
@pytest.mark.parametrize("extra_page_size", [16, 64])
@torch.inference_mode()
def test_glm54_prefill_mg_dual_bank_fp8_matches_reference(
    num_q_heads: int,
    mg_n_hg: int,
    extra_page_size: int,
) -> None:
    """Verify prefill_mg.py dual-bank prefill for GLM_NSA FP8 (656B records).

    Covers pack_hilo_rows (heads=8, mg_n_hg=1), fast_glm_arb single-group
    (heads=16, mg_n_hg=1), and fast_glm_arb two-group (heads=32, mg_n_hg=2),
    including extra_len in {0, 17, 64, 65, 128}, active_main_tiles=0 prologue,
    empty rows, and overlapping physical indices across distinct KV banks.
    """
    device = _require_sm120()
    main_page_size = 64
    main_blocks = 8
    extra_blocks = max(4, 256 // extra_page_size)
    main_topk = 256
    extra_topk = 128

    main_paged, main_packed = _pack_glm_fp8_bank(
        device,
        num_blocks=main_blocks,
        page_size=main_page_size,
        seed=401,
        nope_scale=0.25,
        rope_scale=0.30,
    )
    extra_paged, extra_packed = _pack_glm_fp8_bank(
        device,
        num_blocks=extra_blocks,
        page_size=extra_page_size,
        seed=502,
        nope_scale=0.40,
        rope_scale=0.35,
    )

    main_lens_list = [140, 200, 128, 73, 256, 0, 0, 90]
    extra_lens_list = [0, 17, 64, 65, 128, 17, 0, 80]
    rows = len(main_lens_list)

    gen = torch.Generator(device="cpu").manual_seed(603)
    q = (torch.randn((rows, num_q_heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        dtype=torch.bfloat16, device=device
    )
    main_indices = torch.full((rows, main_topk), -1, dtype=torch.int32)
    extra_indices = torch.full((rows, extra_topk), -1, dtype=torch.int32)

    main_cap = main_blocks * main_page_size
    extra_cap = extra_blocks * extra_page_size
    for r, (ml, el) in enumerate(zip(main_lens_list, extra_lens_list, strict=True)):
        if ml > 0:
            main_indices[r, :ml] = torch.arange(ml, dtype=torch.int32) % main_cap
        if el > 0:
            extra_indices[r, :el] = torch.arange(el, dtype=torch.int32) % extra_cap
    main_indices[7, 5:12] = -1
    main_indices[7, 64:70] = -1
    extra_indices[7, 3:9] = -1
    extra_indices[7, 64:68] = -1

    main_indices = main_indices.to(device)
    extra_indices = extra_indices.to(device)
    main_lengths = torch.tensor(main_lens_list, dtype=torch.int32, device=device)
    extra_lengths = torch.tensor(extra_lens_list, dtype=torch.int32, device=device)

    got_out, got_lse = run_unified_prefill_mg(
        q=q,
        kv_cache=main_paged,
        topk_indices=main_indices,
        topk_length=main_lengths,
        extra_kv_cache=extra_paged,
        extra_indices=extra_indices,
        extra_topk_length=extra_lengths,
        extra_page_block_size=extra_page_size,
        sm_scale=_SM_SCALE,
        page_block_size=main_page_size,
        compute_mode=ComputeMode.FP8,
        mg_n_hg=mg_n_hg,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
    )
    torch.cuda.synchronize(device)

    ref_out, ref_lse = _dual_bank_glm_fp8_reference(
        q_all=q,
        main_packed=main_packed,
        main_indices=main_indices,
        main_lengths=main_lengths,
        extra_packed=extra_packed,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        sm_scale=_SM_SCALE,
    )
    _assert_matches_dual_reference(got_out, got_lse, ref_out, ref_lse)


@torch.inference_mode()
def test_glm54_dual_bank_extra_rope_actually_reads_extra_bank() -> None:
    """Confirm RoPE K loads on extra chunks read extra_kv_cache, not main kv_cache.

    Uses zeroed NoPE in both banks and opposite-signed RoPE keys at identical
    slot indices across the two banks; reading main RoPE on extra chunks would
    invert the attention weights and fail parity cleanly.
    """
    device = _require_sm120()
    page_size = 64
    num_blocks = 2
    total_tokens = num_blocks * page_size
    gen = torch.Generator(device="cpu").manual_seed(777)

    zero_nope = torch.zeros(
        (total_tokens, _GLM_NOPE_DIM), dtype=torch.bfloat16, device=device
    )
    main_nope = torch.full(
        (total_tokens, _GLM_NOPE_DIM), 0.5, dtype=torch.bfloat16, device=device
    )
    extra_nope = torch.full(
        (total_tokens, _GLM_NOPE_DIM), -0.5, dtype=torch.bfloat16, device=device
    )
    base_rope = (torch.randn((total_tokens, _GLM_ROPE_DIM), generator=gen) * 1.5).to(
        dtype=torch.bfloat16, device=device
    )
    main_packed = pack_mla_kv_cache_reference(main_nope, base_rope)
    extra_packed = pack_mla_kv_cache_reference(extra_nope, -base_rope)
    main_paged = main_packed.reshape(
        num_blocks, page_size, _GLM_FP8_RECORD_BYTES
    ).contiguous()
    extra_paged = extra_packed.reshape(
        num_blocks, page_size, _GLM_FP8_RECORD_BYTES
    ).contiguous()

    # Query has zero NoPE so scores depend strictly on Q_rope @ K_rope^T, while
    # V is +0.5 on main and -0.5 on extra so output sign directly reveals which
    # bank's K_rope was loaded.
    q_rope = base_rope[:4].unsqueeze(1).expand(4, 16, _GLM_ROPE_DIM).contiguous()
    q = torch.cat(
        [
            torch.zeros((4, 16, _GLM_NOPE_DIM), dtype=torch.bfloat16, device=device),
            q_rope,
        ],
        dim=-1,
    ).contiguous()
    indices = (
        torch.arange(64, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(4, 64)
        .contiguous()
    )
    lengths = torch.tensor([64, 64, 17, 64], dtype=torch.int32, device=device)
    extra_lengths = torch.tensor([64, 17, 64, 0], dtype=torch.int32, device=device)

    ref_out, ref_lse = _dual_bank_glm_fp8_reference(
        q_all=q,
        main_packed=main_packed,
        main_indices=indices,
        main_lengths=lengths,
        extra_packed=extra_packed,
        extra_indices=indices,
        extra_lengths=extra_lengths,
        sm_scale=_SM_SCALE,
    )

    ws = _make_decode_workspace(device, rows=4, heads=16, max_chunks=4)
    dec_out, dec_lse = run_unified_decode(
        q_all=q,
        swa_k_cache=main_paged,
        swa_indices=indices,
        swa_topk_lengths=lengths,
        indexed_k_cache=extra_paged,
        indexed_indices=indices,
        indexed_topk_lengths=extra_lengths,
        indexed_page_size=page_size,
        workspace=ws,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        return_lse=True,
        forced_num_splits=2,
        model_type_override=ModelType.GLM_NSA,
        scale_format_override=ScaleFormat.ARBITRARY_FP32,
    )
    pre_out, pre_lse = run_unified_prefill_mg(
        q=q,
        kv_cache=main_paged,
        topk_indices=indices,
        topk_length=lengths,
        extra_kv_cache=extra_paged,
        extra_indices=indices,
        extra_topk_length=extra_lengths,
        extra_page_block_size=page_size,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        compute_mode=ComputeMode.FP8,
        mg_n_hg=1,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.ARBITRARY_FP32,
    )
    torch.cuda.synchronize(device)

    _assert_matches_dual_reference(dec_out, dec_lse, ref_out, ref_lse)
    _assert_matches_dual_reference(pre_out, pre_lse, ref_out, ref_lse)
    del zero_nope


def _unpack_nvfp4_bank(
    paged: torch.Tensor,
    *,
    fp8_rope: bool,
    latent_scale_per_token: bool,
) -> torch.Tensor:
    """Dequantize a 432B or 368B NVFP4 GLM_NSA cache bank to FP32 [N, 576]."""
    records = paged.reshape(-1, paged.shape[-1]).cpu()
    nope, _ = dequantize_nvfp4_mla_nope(
        records,
        nope_bytes=256,
        group_scales_offset=256,
        group_scales_end=288,
        latent_scale_offset=292 if latent_scale_per_token else None,
    )
    if fp8_rope:
        rope_scale = records[:, 288:292].contiguous().view(torch.float32)
        rope_q = records[:, 304:368].contiguous().view(torch.float8_e4m3fn).float()
        rope = rope_q * rope_scale
    else:
        rope = records[:, 304:432].contiguous().view(torch.bfloat16).float()
    return torch.cat([nope.float(), rope.float()], dim=-1).to(paged.device)


def _dual_bank_kv_reference(
    *,
    q_all: torch.Tensor,
    main_kv: torch.Tensor,
    main_indices: torch.Tensor,
    main_lengths: torch.Tensor,
    extra_kv: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_lengths: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, heads, _ = q_all.shape
    q_f = q_all.to(torch.float32)
    out = torch.zeros(
        (rows, heads, _GLM_V_HEAD_DIM), dtype=torch.float32, device=q_all.device
    )
    lse_base2 = torch.full(
        (rows, heads), float("-inf"), dtype=torch.float32, device=q_all.device
    )
    tiny = torch.finfo(torch.float32).tiny
    for r in range(rows):
        m_len = int(main_lengths[r].item())
        e_len = int(extra_lengths[r].item())
        m_idx = main_indices[r, :m_len].to(torch.long)
        e_idx = extra_indices[r, :e_len].to(torch.long)
        m_idx = m_idx[(m_idx >= 0) & (m_idx < main_kv.shape[0])]
        e_idx = e_idx[(e_idx >= 0) & (e_idx < extra_kv.shape[0])]
        k_parts = []
        v_parts = []
        if m_idx.numel() > 0:
            k_parts.append(main_kv.index_select(0, m_idx))
            v_parts.append(main_kv.index_select(0, m_idx)[:, :_GLM_V_HEAD_DIM])
        if e_idx.numel() > 0:
            k_parts.append(extra_kv.index_select(0, e_idx))
            v_parts.append(extra_kv.index_select(0, e_idx)[:, :_GLM_V_HEAD_DIM])
        if not k_parts:
            continue
        k_cat = torch.cat(k_parts, dim=0)
        v_cat = torch.cat(v_parts, dim=0)
        scores = torch.matmul(q_f[r], k_cat.transpose(0, 1)) * float(sm_scale)
        row_max = scores.amax(dim=-1, keepdim=True)
        exp_scores = torch.exp(scores - row_max)
        denom = exp_scores.sum(dim=-1, keepdim=True)
        probs = exp_scores / denom.clamp_min(tiny)
        out[r] = torch.matmul(probs, v_cat)
        lse_base2[r] = (torch.log(denom) + row_max).squeeze(-1) / _LN2
    return out.to(torch.bfloat16), lse_base2


def _pack_nvfp4_bank(
    device: torch.device,
    *,
    num_blocks: int,
    page_size: int,
    fp8_rope: bool,
    latent_scale_per_token: bool,
    seed: int,
    scale: float,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_tokens = num_blocks * page_size
    kv_c = (torch.randn((total_tokens, _GLM_NOPE_DIM), generator=gen) * scale).to(
        dtype=torch.bfloat16, device=device
    )
    k_pe = (torch.randn((total_tokens, _GLM_ROPE_DIM), generator=gen) * scale).to(
        dtype=torch.bfloat16, device=device
    )
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    cache_368 = torch.zeros(
        (num_blocks, page_size, 368), dtype=torch.uint8, device=device
    )
    concat_and_cache_nvfp4_mla_fp8_rope(
        kv_c,
        k_pe,
        cache_368,
        slots,
        per_token_scale=latent_scale_per_token,
    )
    if fp8_rope:
        return cache_368
    # 432B record shares the exact [0, 288) NVFP4 latent+scales prefix and
    # stores raw BF16 RoPE at [304, 432).
    cache_432 = torch.zeros(
        (num_blocks, page_size, 432), dtype=torch.uint8, device=device
    )
    cache_432[:, :, :288] = cache_368[:, :, :288]
    cache_432[:, :, 304:432] = k_pe.view(torch.uint8).reshape(
        num_blocks, page_size, 128
    )
    return cache_432


@pytest.mark.parametrize(
    "fp8_rope,latent_scale_per_token",
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
@torch.inference_mode()
def test_glm54_nvfp4_dual_bank_decode_and_prefill_matches_reference(
    fp8_rope: bool,
    latent_scale_per_token: bool,
) -> None:
    """Verify non-packed NVFP4 decode and MG prefill for dual-bank GLM_NSA."""
    device = _require_sm120()
    main_page_size = 64
    extra_page_size = 16
    main_blocks = 4
    extra_blocks = 12
    main_topk = 128
    extra_topk = 128
    heads = 16

    main_paged = _pack_nvfp4_bank(
        device,
        num_blocks=main_blocks,
        page_size=main_page_size,
        fp8_rope=fp8_rope,
        latent_scale_per_token=latent_scale_per_token,
        seed=811,
        scale=0.30,
    )
    extra_paged = _pack_nvfp4_bank(
        device,
        num_blocks=extra_blocks,
        page_size=extra_page_size,
        fp8_rope=fp8_rope,
        latent_scale_per_token=latent_scale_per_token,
        seed=922,
        scale=0.45,
    )

    main_lens_list = [100, 128, 0, 64]
    extra_lens_list = [0, 17, 17, 128]
    rows = len(main_lens_list)
    gen = torch.Generator(device="cpu").manual_seed(1033)
    q = (torch.randn((rows, heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        dtype=torch.bfloat16, device=device
    )
    main_indices = torch.full((rows, main_topk), -1, dtype=torch.int32)
    extra_indices = torch.full((rows, extra_topk), -1, dtype=torch.int32)
    for r, (ml, el) in enumerate(zip(main_lens_list, extra_lens_list, strict=True)):
        if ml > 0:
            main_indices[r, :ml] = torch.arange(ml, dtype=torch.int32)
        if el > 0:
            extra_indices[r, :el] = torch.arange(el, dtype=torch.int32)
    main_indices = main_indices.to(device)
    extra_indices = extra_indices.to(device)
    main_lengths = torch.tensor(main_lens_list, dtype=torch.int32, device=device)
    extra_lengths = torch.tensor(extra_lens_list, dtype=torch.int32, device=device)

    main_kv = _unpack_nvfp4_bank(
        main_paged, fp8_rope=fp8_rope, latent_scale_per_token=latent_scale_per_token
    )
    extra_kv = _unpack_nvfp4_bank(
        extra_paged, fp8_rope=fp8_rope, latent_scale_per_token=latent_scale_per_token
    )
    ref_out, ref_lse = _dual_bank_kv_reference(
        q_all=q,
        main_kv=main_kv,
        main_indices=main_indices,
        main_lengths=main_lengths,
        extra_kv=extra_kv,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        sm_scale=_SM_SCALE,
    )

    ws = _make_decode_workspace(device, rows=rows, heads=heads, max_chunks=4)
    dec_out, dec_lse = run_unified_decode(
        q_all=q,
        swa_k_cache=main_paged,
        swa_indices=main_indices,
        swa_topk_lengths=main_lengths,
        indexed_k_cache=extra_paged,
        indexed_indices=extra_indices,
        indexed_topk_lengths=extra_lengths,
        indexed_page_size=extra_page_size,
        workspace=ws,
        sm_scale=_SM_SCALE,
        swa_page_size=main_page_size,
        return_lse=True,
        forced_num_splits=2,
        model_type_override=ModelType.GLM_NSA,
        scale_format_override=ScaleFormat.NVFP4_E4M3,
        fp8_rope_override=fp8_rope,
        latent_scale_per_token=latent_scale_per_token,
    )
    pre_out, pre_lse = run_unified_prefill_mg(
        q=q,
        kv_cache=main_paged,
        topk_indices=main_indices,
        topk_length=main_lengths,
        extra_kv_cache=extra_paged,
        extra_indices=extra_indices,
        extra_topk_length=extra_lengths,
        extra_page_block_size=extra_page_size,
        sm_scale=_SM_SCALE,
        page_block_size=main_page_size,
        compute_mode=ComputeMode.BF16,
        mg_n_hg=1,
        model_type=ModelType.GLM_NSA,
        scale_format=ScaleFormat.NVFP4_E4M3,
        fp8_rope=fp8_rope,
        latent_scale_per_token=latent_scale_per_token,
    )
    torch.cuda.synchronize(device)

    _assert_matches_dual_reference(
        dec_out, dec_lse, ref_out, ref_lse, cos_min=0.995, max_abs_tol=4e-2
    )
    _assert_matches_dual_reference(
        pre_out, pre_lse, ref_out, ref_lse, cos_min=0.995, max_abs_tol=4e-2
    )


@torch.inference_mode()
def test_glm54_prepared_decode_full_cycle1_geometry_sm120() -> None:
    """Verify prepare/compile/replay on GLM-5.4 cycle-1 widths (2048 + 128)."""
    device = _require_sm120()
    rows = 4
    heads = 8
    page_size = 64
    main_topk = 2048
    extra_topk = 128
    main_blocks = 36
    extra_blocks = 4

    main_paged, main_packed = _pack_glm_fp8_bank(
        device, num_blocks=main_blocks, page_size=page_size, seed=1201
    )
    extra_paged, extra_packed = _pack_glm_fp8_bank(
        device, num_blocks=extra_blocks, page_size=page_size, seed=1302
    )
    gen = torch.Generator(device="cpu").manual_seed(1403)
    q = (torch.randn((rows, heads, _GLM_Q_HEAD_DIM), generator=gen) * 0.25).to(
        dtype=torch.bfloat16, device=device
    )
    main_indices = torch.full((rows, main_topk), -1, dtype=torch.int32)
    extra_indices = torch.full((rows, extra_topk), -1, dtype=torch.int32)
    main_lens = [2048, 300, 64, 0]
    extra_lens = [128, 17, 0, 128]
    for r, (ml, el) in enumerate(zip(main_lens, extra_lens, strict=True)):
        if ml > 0:
            main_indices[r, :ml] = torch.arange(ml, dtype=torch.int32)
        if el > 0:
            extra_indices[r, :el] = torch.arange(el, dtype=torch.int32)
    main_indices = main_indices.to(device)
    extra_indices = extra_indices.to(device)
    main_lengths = torch.tensor(main_lens, dtype=torch.int32, device=device)
    extra_lengths = torch.tensor(extra_lens, dtype=torch.int32, device=device)

    max_chunks = (main_topk + 63) // 64 + (extra_topk + 63) // 64
    ws = _make_decode_workspace(device, rows=rows, heads=heads, max_chunks=max_chunks)
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)

    prepared = prepare_unified_decode_launch(
        q_all=q,
        swa_k_cache=main_paged,
        swa_indices=main_indices,
        indexed_k_cache=extra_paged,
        indexed_indices=extra_indices,
        indexed_page_size=page_size,
        workspace=ws,
        swa_page_size=page_size,
        sm_count=sm_count,
        model_type_override=ModelType.GLM_NSA,
        scale_format_override=ScaleFormat.ARBITRARY_FP32,
        return_lse=True,
    )
    assert prepared.traits.has_extra_cache is True
    assert prepared.native_glm_h8 is True
    assert prepared.has_extra is True

    compiled = compile_unified_decode_launch(
        prepared=prepared,
        q_all=q,
        swa_k_cache=main_paged,
        swa_indices=main_indices,
        swa_topk_lengths=main_lengths,
        indexed_k_cache=extra_paged,
        indexed_indices=extra_indices,
        indexed_topk_lengths=extra_lengths,
        indexed_page_size=page_size,
        workspace=ws,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        return_lse=True,
    )
    got_out, got_lse = run_prepared_unified_decode(
        prepared=compiled,
        q_all=q,
        swa_k_cache=main_paged,
        swa_indices=main_indices,
        swa_topk_lengths=main_lengths,
        indexed_k_cache=extra_paged,
        indexed_indices=extra_indices,
        indexed_topk_lengths=extra_lengths,
        indexed_page_size=page_size,
        workspace=ws,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        return_lse=True,
    )
    torch.cuda.synchronize(device)

    ref_out, ref_lse = _dual_bank_glm_fp8_reference(
        q_all=q,
        main_packed=main_packed,
        main_indices=main_indices,
        main_lengths=main_lengths,
        extra_packed=extra_packed,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        sm_scale=_SM_SCALE,
    )
    _assert_matches_dual_reference(got_out, got_lse, ref_out, ref_lse)
