"""Host-only CPU verification for lossless SM120 prefill tuning defaults and predicates."""

from __future__ import annotations

import inspect
from dataclasses import replace

import pytest

from b12x.preparation import DeviceIdentity, FrozenMapping

SM120 = DeviceIdentity("nvidia", (12, 0), 188, "Synthetic SM120")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "Synthetic SM121")


def test_dsa_min_qtile8_and_deep_ctx_max_kv_len() -> None:
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._mxfp4_preparation import (
        _multiquery_dense_spec,
        _multiquery_hierarchical_spec,
    )
    from b12x.attention.dsa_indexer._mxfp4_tuning import (
        DEEP_CTX_QT11_C2_MIN_KV_LEN,
        multiquery_ctas,
        multiquery_q_tile,
        query_tuning_width,
    )
    from b12x.attention.dsa_indexer._tuning import TUNING
    from b12x.attention.dsa_indexer.mxfp4 import (
        MultiQueryFusedMXFP4,
        _FusedStateReset,
    )

    assert DEEP_CTX_QT11_C2_MIN_KV_LEN == 276480

    # min_qtile=8 prevents q_tile=7 selection on 2304 / 2560 row prefill chunks.
    assert multiquery_q_tile(2304, 32, width=8192, sms=188) == 8
    assert multiquery_q_tile(2560, 32, width=32768, sms=188) == 8

    # Bounded max_kv_len (< threshold) keeps q_tile=9, ctas=1 even on a 2.4M static pool.
    caps_128k = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=3072,
        max_page_table_width=37500,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
        max_kv_len=131072,
    )
    q_128k = dsa_indexer.plan(caps_128k).query
    assert q_128k.max_kv_len == 131072
    assert query_tuning_width(q_128k) == 131072
    cfg_128k = TUNING.default_config(q_128k, SM120)
    assert _multiquery_dense_spec(q_128k, cfg_128k, SM120) == (9, 1)

    caps_256k = replace(caps_128k, max_kv_len=262144)
    q_256k = dsa_indexer.plan(caps_256k).query
    assert query_tuning_width(q_256k) == 262144
    cfg_256k = TUNING.default_config(q_256k, SM120)
    assert _multiquery_dense_spec(q_256k, cfg_256k, SM120) == (9, 1)

    caps_below = replace(caps_128k, max_kv_len=DEEP_CTX_QT11_C2_MIN_KV_LEN - 1)
    q_below = dsa_indexer.plan(caps_below).query
    cfg_below = TUNING.default_config(q_below, SM120)
    assert _multiquery_dense_spec(q_below, cfg_below, SM120) == (9, 1)

    # Deep context (max_kv_len >= DEEP_CTX_QT11_C2_MIN_KV_LEN) unlocks (11, 2) for dense prefill.
    caps_512k = replace(caps_128k, max_kv_len=524288)
    q_512k = dsa_indexer.plan(caps_512k).query
    assert query_tuning_width(q_512k) == 524288
    cfg_512k = TUNING.default_config(q_512k, SM120)
    assert _multiquery_dense_spec(q_512k, cfg_512k, SM120) == (11, 2)
    assert multiquery_q_tile(3072, 32, width=DEEP_CTX_QT11_C2_MIN_KV_LEN, sms=188) == 11
    assert multiquery_ctas(3072, DEEP_CTX_QT11_C2_MIN_KV_LEN, 188, 11) == 2

    # Deep-context single-wave tail guard:
    # - R=1024 on 188 SMs: q_tile=11 packs 94*2=188 CTAs into 1 wave (vs 128*2=256 = 2 waves at q_tile=8).
    # - R=1408 on 188 SMs: q_tile=8 already fits in 1 wave (176 CTAs, ctas=1), whereas q_tile=11
    #   would spill into 2 waves (128*2=256 > 188); guard keeps (q_tile=8, ctas=1).
    # - R=1024 on 170 SMs: q_tile=11 would spill (94*2=188 > 170); guard keeps (q_tile=8, ctas=1).
    assert multiquery_q_tile(1024, 32, width=534528, sms=188) == 11
    assert multiquery_ctas(1024, 534528, 188, 11) == 2
    assert multiquery_q_tile(1408, 32, width=327680, sms=188) == 8
    assert multiquery_ctas(1408, 327680, 188, 8) == 1
    assert multiquery_q_tile(1408, 32, width=534528, sms=188) == 8
    assert multiquery_ctas(1408, 534528, 188, 8) == 1
    assert multiquery_q_tile(1024, 32, width=327680, sms=170) == 8
    assert multiquery_ctas(1024, 327680, 170, 8) == 1
    assert multiquery_q_tile(1408, 32, width=131072, sms=188) == 8
    assert multiquery_q_tile(1408, 32, width=534528, sms=188, hierarchical=True) == 8

    # Hierarchical prefill stays on q_tile=9 at deep context (no deep-ctx q_tile=11 unlock).
    assert multiquery_q_tile(3072, 32, width=524288, sms=188, hierarchical=True) == 9
    caps_hier = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=2048,
        max_page_table_width=4096,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
        candidate_topk_blocks=2048,
        max_kv_len=262144,
    )
    q_hier = dsa_indexer.plan(caps_hier).query
    cfg_hier = TUNING.default_config(q_hier, SM120)
    assert _multiquery_hierarchical_spec(q_hier, cfg_hier, SM120)[:2] == (11, 1)

    # Negative max_kv_len is rejected.
    with pytest.raises(ValueError, match="max_kv_len"):
        dsa_indexer.Caps(
            device="cpu",
            num_q_heads=32,
            max_q_rows=16,
            max_page_table_width=64,
            topk=512,
            page_size=64,
            cache_format="mxfp4",
            max_kv_len=-1,
        )

    # blk1024_kpref_batch activates cleanly when k_prefetch is gated off (q_tile 8/9 PDL or ctas>1).
    k_q9_pdl = MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=9, use_pdl=True)
    assert k_q9_pdl.k_prefetch is False
    assert k_q9_pdl.blk1024_kpref_batch is True
    assert "blk1024_kpref_batch" in k_q9_pdl.local_compile_key()

    k_q11_pdl = MultiQueryFusedMXFP4(32, 128, ctas=1, q_tile=11, use_pdl=True)
    assert k_q11_pdl.k_prefetch is True
    assert k_q11_pdl.blk1024_kpref_batch is False

    # _FusedStateReset accepts runtime groups (row-deduplicated).
    sig = inspect.signature(_FusedStateReset.__init__)
    assert "groups" not in sig.parameters
    call_sig = inspect.signature(_FusedStateReset.__call__)
    assert "groups" in call_sig.parameters


def test_dsa_compact_efficiency_predicate_prunes_default_and_lifts_in_audit() -> None:
    from b12x.attention import dsa_indexer
    from b12x.attention.dsa_indexer._tuning import TUNING

    caps = dsa_indexer.Caps(
        device="cpu",
        num_q_heads=32,
        max_q_rows=4,
        max_page_table_width=512,
        topk=512,
        page_size=64,
        cache_format="mxfp4",
    )
    q_default = replace(dsa_indexer.plan(caps).query, autotune_effort="default")
    q_audit = replace(q_default, autotune_effort="audit")
    default_cfg = TUNING.default_config(q_default, SM120)

    default_choices = {cfg for _, cfg in TUNING.choices(q_default, SM120)}
    audit_choices = {cfg for _, cfg in TUNING.choices(q_audit, SM120)}
    assert default_cfg in default_choices
    assert default_choices < audit_choices
    assert all(not c.mxfp4.mxfp4_warp_weights for c in default_choices)
    assert all(c.mxfp4.mxfp4_partition_count != 4 for c in default_choices)
    assert any(c.mxfp4.mxfp4_warp_weights for c in audit_choices)


def test_mhc_wave_ksplits_cs_threshold_and_t1024_knob() -> None:
    from b12x.norm.mhc import _fused_tf32, _tuning

    # Default .cs threshold matches main (residual_bytes > 96 MiB across SM120/SM121).
    t1024_bytes = 1024 * 4 * 5120 * 2  # 40 MiB <= 96 MiB
    t1536_bytes = 1536 * 4 * 5120 * 2  # 60 MiB <= 96 MiB
    t2048_bytes = 2048 * 4 * 5120 * 2  # 80 MiB <= 96 MiB
    t3072_bytes = 3072 * 4 * 5120 * 2  # 120 MiB > 96 MiB
    assert _fused_tf32.mhc_default_res_cs_store(t1024_bytes, is_decode=False) is False
    assert _fused_tf32.mhc_default_res_cs_store(t1536_bytes, is_decode=False) is False
    assert _fused_tf32.mhc_default_res_cs_store(t2048_bytes, is_decode=False) is False
    assert _fused_tf32.mhc_default_res_cs_store(t3072_bytes, is_decode=False) is True
    assert _fused_tf32.mhc_default_res_cs_store(t1024_bytes, is_decode=True) is True
    # Non-uniform k_splits (g_steps=4) legality is uniform across SM120 and SM121.
    assert _tuning._fused_k_splits_legal(160, 11, 64, device=SM120) is True
    assert _tuning._fused_k_splits_legal(160, 11, 64, device=SM121) is True
    assert _tuning._fused_k_splits_legal(160, 15, 64, device=SM121) is True
    # Unknown SM count does not synthesize 188-SM-specific wave splits.
    assert (
        _tuning._wave_aligned_k_splits(
            _tuning.MhcQuery(
                operation="post_pre",
                dtype="bfloat16",
                max_tokens=2048,
                hidden_size=5120,
                split_k=80,
                block_k=256,
                block_h=512,
                sinkhorn_iters=20,
                rms_eps=1e-6,
                hc_eps=1e-6,
                norm_eps=1e-6,
                has_norm_weight=True,
                norm_weight_dtype="bfloat16",
                has_fn_bf16=False,
                collapse_weighted=False,
                bf16x2_eligible=True,
                output_mode="provided",
                lagged_mix=True,
                smem_limit=101376,
                controls=FrozenMapping({}),
            ),
            sm_count=None,
        )
        == ()
    )

    def make_mhc_query(max_tokens: int, effort: str = "default"):
        return _tuning.MhcQuery(
            operation="post_pre",
            dtype="bfloat16",
            max_tokens=max_tokens,
            hidden_size=5120,
            split_k=80,
            block_k=256,
            block_h=512,
            sinkhorn_iters=20,
            rms_eps=1e-6,
            hc_eps=1e-6,
            norm_eps=1e-6,
            has_norm_weight=True,
            norm_weight_dtype="bfloat16",
            has_fn_bf16=False,
            collapse_weighted=False,
            bf16x2_eligible=True,
            output_mode="provided",
            lagged_mix=True,
            smem_limit=101376,
            controls=FrozenMapping({"B12X_AUTOTUNE_EFFORT": effort}),
        )

    # Wave-aligned non-uniform k_splits candidates at SM120 (188 SMs, H=5120).
    for tokens, expected_ks in (
        (1024, {11}),
        (2048, {11, 17}),
        (2560, {9, 14}),
        (3072, {11, 15}),
    ):
        q = make_mhc_query(tokens)
        cands = set(_tuning._fused_k_splits_candidates(q, SM120))
        assert expected_ks <= cands, f"M={tokens}: expected {expected_ks} in {cands}"

    # T>=1024 with residual_bytes <= 96 MiB races fused_res_cs_store in (0, 1) on SM120;
    # residual_bytes > 96 MiB (e.g. T=3072) uses auto (-1).
    q1024 = make_mhc_query(1024)
    q1536 = make_mhc_query(1536)
    q3072 = make_mhc_query(3072)
    assert _tuning._fused_res_cs_store_candidates(q1024, SM120) == (0, 1)
    assert _tuning._fused_res_cs_store_candidates(q1536, SM120) == (0, 1)
    assert _tuning._fused_res_cs_store_candidates(q3072, SM120) == (-1,)
    # SM121 races (-1, 0) inside the [12 MiB, 96 MiB] L2 crossover band
    # (T=1024 -> 40 MiB, T=1536 -> 60 MiB) and stays auto (-1) outside (T=3072 -> 120 MiB).
    assert _tuning._fused_res_cs_store_candidates(q1024, SM121) == (-1, 0)
    assert _tuning._fused_res_cs_store_candidates(q1536, SM121) == (-1, 0)
    assert _tuning._fused_res_cs_store_candidates(q3072, SM121) == (-1,)

    # Efficiency predicate locks fused_tile_m=64 in default effort and lifts in audit.
    default_cfgs = {c for _, c in _tuning.TUNING.choices(q1024, SM120)}
    audit_cfgs = {
        c for _, c in _tuning.TUNING.choices(make_mhc_query(1024, "audit"), SM120)
    }
    assert _tuning.TUNING.default_config(q1024, SM120) in default_cfgs
    assert default_cfgs < audit_cfgs
    assert {c.fused_res_cs_store for c in default_cfgs} == {0, 1}
    assert {c.projection_tile_m for c in default_cfgs} == {64}
    assert {c.projection_tile_m for c in audit_cfgs if c.backend == "tf32_fused"} == {
        16,
        32,
        64,
    }


def test_dense_gemm_streamk_auto_swiglu_direct_and_compact_predicates() -> None:
    from b12x._lib.dense_gemm._prefill_128x256 import (
        Prefill128x256SwiGLUQuantKernel,
        streamk_should_auto_enable,
    )
    from b12x._lib.dense_gemm.policy import _select_default_mma_tiler_mn
    from b12x.gemm._tuning import TUNING as DENSE_TUNING, DenseGemmQuery
    from b12x.gemm.blockscaled._tuning import (
        TUNING as BS_TUNING,
        BlockscaledQuery,
    )
    from b12x.gemm.wo_projection._tuning import (
        TUNING as WO_TUNING,
        WoProjectionQuery,
    )

    # Stream-K auto-policy retains 2-wave and 1-wave eligibility for short-K shapes
    # (e.g. 6144x5120x768 2-wave SK) while still gating tiny-tail multi-wave shapes.
    for m in (4224, 6144):
        assert streamk_should_auto_enable(m, 5120, 1, 768, 188) is True
    assert streamk_should_auto_enable(4224, 5120, 1, 1024, 188) is True

    # Direct BF16 SwiGLU helper is present on Prefill128x256SwiGLUQuantKernel.
    assert hasattr(Prefill128x256SwiGLUQuantKernel, "_swiglu_exact_prod_f32")

    # Engram M=25..48 (K=2048, N>=20480) selects (64, 64) on high-SM parts.
    for m in (25, 36, 48):
        assert _select_default_mma_tiler_mn(
            m=m,
            n=25600,
            sm_count=188,
            is_mxfp8=True,
            expected_m=m,
            k=2048,
        ) == (64, 64)

    # Compact efficiency predicates on dense, blockscaled, and wo_projection preserve
    # default membership and off <= default <= audit while pruning dominated configs.
    assert DENSE_TUNING.candidate_contract_version == 55
    assert BS_TUNING.candidate_contract_version == 89
    dq = DenseGemmQuery(
        recipe="mxfp8",
        entry_point="gemm.mm",
        weight_storage="native",
        max_rows=3072,
        out_features=5120,
        in_features=2048,
        batch=1,
        output_dtype="bfloat16",
        expected_m=3072,
        workspace_form="provided",
        autotune_effort="default",
    )
    d_def = DENSE_TUNING.default_config(dq, SM120)
    d_default = {c for _, c in DENSE_TUNING.choices(dq, SM120)}
    d_audit = {
        c for _, c in DENSE_TUNING.choices(replace(dq, autotune_effort="audit"), SM120)
    }
    assert d_def in d_default
    assert d_default < d_audit

    bq = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=3072,
        out_features=5120,
        in_features=2048,
        padded_in_features=2048,
        activation_mode="auto",
        expected_m=3072,
        workspace_form="provided",
        autotune_effort="default",
    )
    b_default = {c for _, c in BS_TUNING.choices(bq, SM120)}
    b_audit = {
        c for _, c in BS_TUNING.choices(replace(bq, autotune_effort="audit"), SM120)
    }
    assert BS_TUNING.default_config(bq, SM120) in b_default
    assert b_default < b_audit

    wq = WoProjectionQuery(
        dtype="bfloat16",
        max_tokens=3072,
        groups=4,
        group_width=4096,
        rank=1024,
        hidden=5120,
        autotune_effort="default",
    )
    w_default = {c for _, c in WO_TUNING.choices(wq, SM120)}
    w_audit = {
        c for _, c in WO_TUNING.choices(replace(wq, autotune_effort="audit"), SM120)
    }
    assert WO_TUNING.default_config(wq, SM120) in w_default
    assert w_default < w_audit


def test_sparse_mla_prefill_mg_idx_u64_blk320_htile1_first() -> None:
    from b12x.attention._shared.mla.prefill_mg import UnifiedPrefillMGKernel
    from b12x.attention._shared.mla.smem_mg import make_smem_layout_mg
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    traits = make_unified_traits(
        ModelType.DSV41,
        ComputeMode.BF16,
        ScaleFormat.NVFP4_E4M3,
    )
    layout = make_smem_layout_mg(traits, mg_n_hg=2)

    kernel = UnifiedPrefillMGKernel(
        traits,
        layout,
        page_block_size=64,
        num_tiles=8,
        replicate_h=2,
        num_heads=64,
        q_stride=(32768, 512, 1),
        indices_stride0=512,
        output_stride=(32768, 512, 1),
        out_lse_stride=(64, 1),
        has_sink=False,
        topk=512,
        idx_u64_mask=True,
        blk320=True,
        htile1_first=True,
    )
    assert kernel.idx_u64_mask is True
    assert kernel.blk320 is True
    assert kernel.htile1_first is True
    assert kernel.block_threads == 384
    assert kernel.io_threads == 64
    assert kernel.io_barrier_threads == 320

    # When replicate_h == 1, htile1_first automatically stays False.
    kernel_r1 = UnifiedPrefillMGKernel(
        traits,
        layout,
        page_block_size=64,
        num_tiles=8,
        replicate_h=1,
        num_heads=32,
        q_stride=(16384, 512, 1),
        indices_stride0=512,
        output_stride=(16384, 512, 1),
        out_lse_stride=(32, 1),
        has_sink=False,
        topk=512,
        idx_u64_mask=True,
        blk320=True,
        htile1_first=True,
    )
    assert kernel_r1.htile1_first is False
    assert kernel_r1.blk320 is True
    assert kernel_r1.idx_u64_mask is True


def test_blockscaled_3d_preencoded_qb_races_prefill_variants_and_auto_sk_guard() -> (
    None
):
    import cutlass
    import torch

    from b12x._lib.dense_gemm._prefill_128x256 import streamk_should_auto_enable
    from b12x._lib.dense_gemm.compile import _DenseGemmLaunch
    from b12x._lib.dense_gemm.config import _DenseGemmPolicy
    from b12x.gemm import blockscaled
    from b12x.gemm._tuning import TUNING as DENSE_TUNING, DenseGemmQuery
    from b12x.gemm.blockscaled._tuning import TUNING as BS_TUNING, BlockscaledQuery

    m, n, k, l = 3072, 32768, 1280, 1
    assert streamk_should_auto_enable(m, n, l, k, 188) is False

    # Construct 3D pre-encoded MXFP8 operands on meta matching q_b (3072x32768x1280).
    a = torch.empty((m, k, l), dtype=torch.float8_e4m3fn, device="meta")
    b = torch.empty((n, k, l), dtype=torch.float8_e4m3fn, device="meta")
    k_blocks = k // 128
    m_blocks = m // 128
    n_blocks = n // 128
    sfa = torch.empty_strided(
        (32, 4, m_blocks, 4, k_blocks, l),
        (16, 4, k_blocks * 512, 1, 512, m_blocks * k_blocks * 512),
        dtype=torch.float8_e8m0fnu,
        device="meta",
    )
    sfb = torch.empty_strided(
        (32, 4, n_blocks, 4, k_blocks, l),
        (16, 4, k_blocks * 512, 1, 512, n_blocks * k_blocks * 512),
        dtype=torch.float8_e8m0fnu,
        device="meta",
    )
    out = torch.empty((m, n, l), dtype=torch.bfloat16, device="meta")
    q = blockscaled.query_from_call(
        (a, sfa),
        (b, sfb),
        out=out,
        expected_m=m,
        ab_dtype="float8_e4m3fn",
        sf_dtype="float8_e8m0fnu",
        sf_vec_size=32,
    )
    assert isinstance(q, DenseGemmQuery)
    assert q.entry_point == "gemm.blockscaled.mm"

    choices = [cfg for _, cfg in DENSE_TUNING.choices(q, SM120)]
    variants_128x256 = {
        cfg.prefill_variant
        for cfg in choices
        if (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 256, 64)
        and not cfg.swap_ab
        and cfg.split_k_slices == 1
    }
    assert "v15_421_dp" in variants_128x256
    assert "v15_241_dp" in variants_128x256

    # _DenseGemmLaunch honors explicit prefill_streamk=False/True and keeps
    # prefill_streamk=None auto-gated at runtime in tensor_api (_prefill_streamk_explicit=False).
    from b12x._lib.dense_gemm.compile import _get_compiled_dense_gemm

    assert "prefill_m" not in inspect.signature(_DenseGemmLaunch.__init__).parameters
    assert "prefill_m" not in inspect.signature(_get_compiled_dense_gemm).parameters

    policy = _DenseGemmPolicy(False, False, False, 1, False, True, False)
    launch_dp = _DenseGemmLaunch(
        n=n,
        k=k,
        l=l,
        c_l=l,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=64,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        policy=policy,
        sm_count=188,
        sm_version="sm_120",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        prefill_streamk=False,
    )
    assert launch_dp._prefill_128x256_streamk is False
    assert launch_dp._prefill_128x256_atom241 is False
    assert launch_dp._prefill_streamk_explicit is True

    launch_auto = _DenseGemmLaunch(
        n=n,
        k=k,
        l=l,
        c_l=l,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=64,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        policy=policy,
        sm_count=188,
        sm_version="sm_120",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        prefill_streamk=None,
    )
    assert launch_auto._prefill_128x256_streamk is True
    assert launch_auto._prefill_streamk_explicit is False

    # Explicit prefill_streamk=True enables Stream-K and selects the (2,4,1) warp atom.
    assert streamk_should_auto_enable(1024, 5120, 1, 4096, 188) is True
    launch_sk = _DenseGemmLaunch(
        n=5120,
        k=4096,
        l=1,
        c_l=1,
        a_major="k",
        b_major="k",
        c_major="n",
        ab_dtype=cutlass.Float8E4M3FN,
        sf_dtype=cutlass.Float8E8M0FNU,
        c_dtype=cutlass.BFloat16,
        alpha_dtype=cutlass.Float32,
        sf_vec_size=32,
        mma_k=64,
        tile_k=64,
        mma_tiler_mn=(128, 256),
        cluster_shape_mn=(1, 1),
        policy=policy,
        sm_count=188,
        sm_version="sm_120",
        load_path="tma",
        swap_ab=False,
        sfb_k_reuse=False,
        prefill_streamk=True,
    )
    assert launch_sk._prefill_128x256_streamk is True
    assert launch_sk._prefill_128x256_atom241 is True
    assert launch_sk._prefill_streamk_explicit is True

    # BlockscaledConfig keeps prefill_variant at BlockscaledConfig level with no duplicates.
    bq = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=3072,
        out_features=5120,
        in_features=2048,
        padded_in_features=2048,
        activation_mode="auto",
        expected_m=3072,
        workspace_form="provided",
        autotune_effort="default",
    )
    bs_choices = [cfg for _, cfg in BS_TUNING.choices(bq, SM120)]
    for cfg in bs_choices:
        if cfg.dense_config is not None:
            assert cfg.dense_config.get("prefill_variant") is None


def test_dsa_env_key_tracks_global_pdl_and_high_sm_helper_consistency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    import torch

    from b12x._lib.dense_gemm.config import _is_high_sm_sm120_device
    from b12x.attention.dsa_indexer._mxfp4_preparation import _fused_mxfp4_env_key
    from b12x.preparation import DetectedDevice

    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_DSA_INDEXER_PDL", raising=False)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "0")
    key_off = _fused_mxfp4_env_key(None, None, 0)
    monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", "1")
    key_on = _fused_mxfp4_env_key(None, None, 0)
    assert key_off != key_on

    sm120_84 = DeviceIdentity("nvidia", (12, 0), 84, "Synthetic RTX 5080")
    sm121_188 = DeviceIdentity("nvidia", (12, 1), 188, "Synthetic SM121 188-SM")
    assert _is_high_sm_sm120_device(SM120) is True
    assert _is_high_sm_sm120_device(DetectedDevice(ordinal=0, identity=SM120)) is True
    assert (
        _is_high_sm_sm120_device(
            types.SimpleNamespace(compute_capability=(12, 0), sm_count=128)
        )
        is True
    )
    assert (
        _is_high_sm_sm120_device(
            types.SimpleNamespace(compute_capability=(12, 0), sm_count=127)
        )
        is False
    )
    assert _is_high_sm_sm120_device(sm120_84) is False
    assert _is_high_sm_sm120_device(SM121) is False
    assert _is_high_sm_sm120_device(sm121_188) is False
    assert _is_high_sm_sm120_device(DetectedDevice(ordinal=0, identity=SM121)) is False
    assert (
        _is_high_sm_sm120_device(DetectedDevice(ordinal=0, identity=sm121_188)) is False
    )

    for cap in ((10, 3), (10, 0), (9, 0)):
        non_sm120 = DeviceIdentity("nvidia", cap, 188, f"Synthetic SM{cap[0]}{cap[1]}")
        assert _is_high_sm_sm120_device(non_sm120) is False
        assert (
            _is_high_sm_sm120_device(DetectedDevice(ordinal=0, identity=non_sm120))
            is False
        )

    assert _is_high_sm_sm120_device(None) is False
    assert (
        _is_high_sm_sm120_device(DetectedDevice(ordinal=None, identity=None)) is False
    )
    assert _is_high_sm_sm120_device(DetectedDevice(ordinal=0, identity=None)) is False
    assert _is_high_sm_sm120_device(torch.device("cpu")) is False
    assert _is_high_sm_sm120_device(torch.device("cuda:0")) is False
    assert _is_high_sm_sm120_device(0) is False
    assert _is_high_sm_sm120_device("cuda:0") is False
    assert _is_high_sm_sm120_device(True) is False
    assert _is_high_sm_sm120_device(types.SimpleNamespace(sm_count=188)) is False


def test_mhc_tuning_import_is_host_only_without_cutlass() -> None:
    import ast
    import os
    import subprocess
    import sys
    from pathlib import Path

    import b12x.norm.mhc._tuning as mhc_tuning

    # Static AST guard: norm/mhc/_tuning.py must have zero top-level CuTe/CUDA imports.
    tree = ast.parse(Path(mhc_tuning.__file__).read_text(encoding="utf-8"))
    forbidden_roots = {"cutlass", "cuda", "torch", "_fused_tf32", "_kernels"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod.split(".")[0] not in forbidden_roots
            for alias in node.names:
                assert alias.name not in forbidden_roots

    # Fresh-subprocess guard: importing b12x.norm.mhc._tuning must not pull in
    # _fused_tf32, _kernels, cutlass, cuda, or torch.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys\n"
        "import b12x.preparation\n"
        "before = set(sys.modules)\n"
        "import b12x.norm.mhc._tuning as t\n"
        "added = sorted(set(sys.modules) - before)\n"
        "assert t._MHC_L2_SIZE_BYTES == (96 << 20)\n"
        "assert 'b12x.norm.mhc._fused_tf32' not in sys.modules\n"
        "assert 'b12x.norm.mhc._kernels' not in sys.modules\n"
        "bad = [m for m in added if m == 'cutlass' or m.startswith(('cutlass.', 'cuda.', 'torch'))]\n"
        "assert not bad, f'unexpected eager imports: {bad} (all added: {added})'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_blockscaled_sm120_decode_tuning_and_sm121_invariance() -> None:
    """Verify SM120 short-K Q-RoPE guard (N >= 3072), huge-N retention, and SM121 invariance."""
    from b12x.gemm.blockscaled._tuning import (
        TUNING as BS_TUNING,
        BlockscaledQuery,
    )

    # 1. Huge-N decode (M <= 8, K >= 2048, N >= 16384): both SM120 and SM121 keep tile_n=16
    #    (measured -5.7%..-28.8% regression with tile_n=32 on SM120).
    for m in (1, 4, 8):
        q_huge = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            out_features=25600,
            in_features=2048,
            padded_in_features=2048,
            activation_mode="auto",
            expected_m=m,
            workspace_form="provided",
            autotune_effort="default",
        )
        for dev in (SM120, SM121):
            cfg = BS_TUNING.default_config(q_huge, dev)
            assert cfg.mode == "a16"
            assert cfg.a16_backend == "tc_gemv"
            assert cfg.tile_n == 16
            choices = {c for _, c in BS_TUNING.choices(q_huge, dev)}
            assert cfg in choices
            assert all(
                not (c.mode == "a16" and c.a16_backend == "tc_gemv" and c.tile_n == 32)
                for c in choices
            )

    # 2. Short-K wide SM120 decode (M <= 16, 1024 <= K <= 1536, N >= 3072,
    #    identity input): exclude TMA A16 so tc_gemv wins autotune and fuses
    #    Q-RoPE; narrow N < 3072, K < 1024 (e.g. TP=4 shared.down K=576/640,
    #    N=5120), and SwiGLU-input projections retain TMA A16.
    for m, k, n in (
        (1, 1024, 4096),
        (1, 1536, 3072),
        (1, 1536, 4096),
        (8, 1280, 12288),
        (16, 1536, 24576),
    ):
        q_short = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            out_features=n,
            in_features=k,
            padded_in_features=k,
            activation_mode="auto",
            expected_m=m,
            workspace_form="provided",
            autotune_effort="default",
        )
        choices_sm120 = {c for _, c in BS_TUNING.choices(q_short, SM120)}
        assert BS_TUNING.default_config(q_short, SM120) in choices_sm120
        assert all(
            not (c.mode == "a16" and c.a16_backend == "auto") for c in choices_sm120
        )
        assert any(
            c.mode == "a16" and c.a16_backend == "tc_gemv" for c in choices_sm120
        )

        # On SM121, 1024 <= N < 16384 with K >= 1280 prunes TMA A16 at default
        # effort in favor of cold-L2 tc_gemv, while K < 1280, N >= 16384 (for
        # M > 8), and audit effort still admit TMA A16 K256 candidates.
        choices_sm121 = {c for _, c in BS_TUNING.choices(q_short, SM121)}
        assert BS_TUNING.default_config(q_short, SM121) in choices_sm121
        if n >= 16384 or k < 1280:
            assert any(
                c.mode == "a16" and c.a16_backend == "auto" for c in choices_sm121
            )
        else:
            assert all(
                not (c.mode == "a16" and c.a16_backend == "auto") for c in choices_sm121
            )
            audit_sm121 = {
                c
                for _, c in BS_TUNING.choices(
                    replace(q_short, autotune_effort="audit"), SM121
                )
            }
            assert any(c.mode == "a16" and c.a16_backend == "auto" for c in audit_sm121)

    # Narrow non-Q-RoPE short-K shape (N=2048 < 3072) retains TMA A16 on SM120 as well.
    q_narrow = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        out_features=2048,
        in_features=1536,
        padded_in_features=1536,
        activation_mode="auto",
        expected_m=4,
        workspace_form="provided",
        autotune_effort="default",
    )
    choices_narrow = {c for _, c in BS_TUNING.choices(q_narrow, SM120)}
    assert any(c.mode == "a16" and c.a16_backend == "auto" for c in choices_narrow)

    # Very-short-K non-Q-RoPE decode shape (TP=4 shared.down K=576/576 and
    # K=576/640, N=5120) and boundary K=896 (< 1024) retain TMA A16
    # DenseGemmKernel on SM120, with SM121 and SM103 invariant.
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "Synthetic SM103")
    for m in (1, 6, 8):
        for in_k, padded_k in ((576, 576), (576, 640), (896, 896)):
            q_shared_down = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=m,
                out_features=5120,
                in_features=in_k,
                padded_in_features=padded_k,
                activation_mode="auto",
                expected_m=m,
                workspace_form="provided",
                autotune_effort="default",
            )
            for dev in (SM120, SM121):
                choices_sd = {c for _, c in BS_TUNING.choices(q_shared_down, dev)}
                assert BS_TUNING.default_config(q_shared_down, dev) in choices_sd
                assert any(
                    c.mode == "a16"
                    and c.a16_backend == "auto"
                    and c.tile_m == 16
                    and c.tile_n == 32
                    and c.tile_k == 256
                    for c in choices_sd
                )
            if padded_k % 128 == 0:
                choices_sm103 = {c for _, c in BS_TUNING.choices(q_shared_down, sm103)}
                assert BS_TUNING.default_config(q_shared_down, sm103) in choices_sm103
                assert all(c.mode == "quantized" for c in choices_sm103)

    # SwiGLU-input down-projection (source_activation="swiglu_bf16") at
    # K=1152/1280 N=5120 retains TMA A16 on SM120, with SM121 and SM103 invariant.
    q_swiglu_down = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        out_features=5120,
        in_features=1152,
        padded_in_features=1280,
        source_activation="swiglu_bf16",
        activation_mode="auto",
        expected_m=8,
        workspace_form="provided",
        autotune_effort="default",
    )
    for dev in (SM120, SM121):
        choices_sw = {c for _, c in BS_TUNING.choices(q_swiglu_down, dev)}
        assert BS_TUNING.default_config(q_swiglu_down, dev) in choices_sw
        assert any(c.mode == "a16" and c.a16_backend == "auto" for c in choices_sw)
    choices_sw_sm103 = {c for _, c in BS_TUNING.choices(q_swiglu_down, sm103)}
    assert BS_TUNING.default_config(q_swiglu_down, sm103) in choices_sw_sm103
    assert all(c.mode == "quantized" for c in choices_sw_sm103)


def test_sm121_blockscaled_nvfp4_and_dsmem_compact_search_predicates() -> None:
    from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING

    # SM121 NVFP4 automatic-A16 (1024 <= N < 24576, K >= 1024) prunes non-TC-GEMV
    # modes and chunk_k-halving mma_warps=8 candidates at default effort while
    # keeping them reachable at audit effort.
    q_nv = BlockscaledQuery(
        recipe="nvfp4",
        num_tokens=8,
        out_features=4096,
        in_features=1024,
        padded_in_features=1024,
        activation_mode="auto",
        activation_scale_available=True,
        expected_m=8,
        workspace_form="provided",
        autotune_effort="default",
    )
    nv_def = {c for _, c in BS_TUNING.choices(q_nv, SM121)}
    nv_aud = {
        c for _, c in BS_TUNING.choices(replace(q_nv, autotune_effort="audit"), SM121)
    }
    assert BS_TUNING.default_config(q_nv, SM121) in nv_def
    assert nv_def <= nv_aud
    assert all(c.mode == "a16" and c.a16_backend == "tc_gemv" for c in nv_def)
    assert all(
        not (c.mma_warps == 8 and c.tile_n in (16, 32) and c.split_k == 1)
        for c in nv_def
    )
    assert any(c.mode == "quantized" for c in nv_aud)

    # SM121 MXFP8 M=32 shapes whose default selects TC-GEMV (including
    # N=3072, K=6144) prune non-TC-GEMV candidates at default effort while
    # keeping quantized candidates reachable at audit effort.
    q_m32 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=32,
        out_features=3072,
        in_features=6144,
        padded_in_features=6144,
        activation_mode="auto",
        expected_m=32,
        workspace_form="provided",
        autotune_effort="default",
    )
    m32_def = {c for _, c in BS_TUNING.choices(q_m32, SM121)}
    m32_aud = {
        c for _, c in BS_TUNING.choices(replace(q_m32, autotune_effort="audit"), SM121)
    }
    assert BS_TUNING.default_config(q_m32, SM121) in m32_def
    assert m32_def <= m32_aud
    assert all(c.mode == "a16" and c.a16_backend == "tc_gemv" for c in m32_def)
    assert any(c.mode == "quantized" for c in m32_aud)

    # SM121 MXFP8 M<=16, 4096<=N<8192, K=2048 keeps only automatic tc_gemv_dsmem=None
    # at default effort (avoiding duplicate explicit True and dropping non-DSMEM False),
    # while audit effort keeps both False and True reachable.
    q_sh2 = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=8,
        out_features=5120,
        in_features=2048,
        padded_in_features=2048,
        activation_mode="auto",
        expected_m=8,
        workspace_form="provided",
        autotune_effort="default",
    )
    sh2_def = {c for _, c in BS_TUNING.choices(q_sh2, SM121)}
    sh2_aud = {
        c for _, c in BS_TUNING.choices(replace(q_sh2, autotune_effort="audit"), SM121)
    }
    assert BS_TUNING.default_config(q_sh2, SM121) in sh2_def
    assert sh2_def <= sh2_aud
    assert all(c.tc_gemv_dsmem is None for c in sh2_def if c.a16_backend == "tc_gemv")
    assert any(
        c.a16_backend == "tc_gemv" and c.split_k == 2 and c.tc_gemv_dsmem is False
        for c in sh2_aud
    )
    assert any(
        c.a16_backend == "tc_gemv" and c.split_k == 2 and c.tc_gemv_dsmem is True
        for c in sh2_aud
    )
