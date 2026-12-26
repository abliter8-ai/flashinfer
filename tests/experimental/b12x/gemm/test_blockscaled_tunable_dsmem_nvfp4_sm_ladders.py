"""Tests for blockscaled SM-relative split-K ladders, unified DSMEM, and NVFP4 tile_n=128 / evict_ck128."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import plan_compilations
from b12x._lib.utils import dsmem as dsmem_mod
from b12x._lib.utils.device import limit_active_sm_count
from b12x.gemm import blockscaled
from b12x.gemm.blockscaled import (
    _mxfp8_tc_gemv as mxfp8_tc,
    _nvfp4_tc_gemv as nvfp4_tc,
    _preparation as bs_prep,
)
from b12x.gemm.blockscaled._tuning import (
    BlockscaledConfig,
    BlockscaledQuery,
    TUNING,
    _blockscaled_candidate_score_us,
    _nvfp4_tc_gemv_evict_ck128_applicable,
    _sm_relative_split_bounds,
    mxfp8_a16_tc_gemv_splits,
    nrv2_a16_tc_gemv_splits,
    nrv3_a16_tc_gemv_splits,
    nvfp4_a16_tc_gemv_splits,
    q8_0_a16_tc_gemv_splits,
)
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.types import CandidateResourceIneligibleError
from b12x.testing.reference.helpers import require_b12x

from .test_blockscaled_a16 import assert_close, make_weight, prepared_execution
from .test_nvfp4_tc_gemv import _make_mxfp4_weight

SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10 48SM")
SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10 44SM")
SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10 40SM")
SM121_24 = DeviceIdentity("nvidia", (12, 1), 24, "NVIDIA GB10 24SM GC")
SM121_16 = DeviceIdentity("nvidia", (12, 1), 16, "NVIDIA GB10 16SM GC")
SM121_2 = DeviceIdentity("nvidia", (12, 1), 2, "Synthetic SM121 2SM")
SM121_1 = DeviceIdentity("nvidia", (12, 1), 1, "Synthetic SM121 1SM")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _q(
    recipe: str = "nvfp4",
    *,
    m: int = 8,
    n: int = 4096,
    k: int = 2048,
    activation_mode: str = "a16",
    effort: str = "default",
    workspace_nbytes: int | None = None,
    workspace_form: str = "provided",
) -> BlockscaledQuery:
    return BlockscaledQuery(
        recipe=recipe,
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        activation_mode=activation_mode,
        global_scale_kind="multiplier" if recipe == "nvfp4" else "none",
        workspace_nbytes=workspace_nbytes,
        workspace_form=workspace_form,
        autotune_effort=effort,
    )


def _hashable(value):
    if hasattr(value, "items"):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    return value


def test_schema_and_contract_versions_and_backward_compat_decode() -> None:
    assert TUNING.config_schema_version == 30
    assert TUNING.candidate_contract_version == 89

    legacy_payload = {
        "mode": "a16",
        "tile_m": 16,
        "tile_n": 64,
        "tile_k": 64,
        "split_k": 1,
        "mma_warps": 4,
        "dense_config": None,
        "a16_backend": "tc_gemv",
        "fuse_swiglu": False,
    }
    cfg = BlockscaledConfig.from_config(legacy_payload)
    assert cfg.tc_gemv_dsmem is None
    assert cfg.tc_gemv_evict_ck128 is None
    assert cfg.prefill_variant is None
    assert TUNING.decode_config(legacy_payload) == cfg


def test_sm_relative_split_ladders_monotone_and_40_44_48_green_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Monotonicity across 1..188 SMs for every base cap.
    for base_min_ctas, base_max_ctas, min_max_ctas in (
        (64, 448, 64),
        (64, 512, 64),
        (48, 256, 32),
    ):
        prev = None
        for sms in range(1, 189):
            dev = DeviceIdentity("nvidia", (12, 1), sms, f"SM{sms}")
            cur = _sm_relative_split_bounds(
                dev,
                base_min_wave=48,
                base_min_ctas=base_min_ctas,
                base_max_ctas=base_max_ctas,
                min_max_ctas=min_max_ctas,
            )
            if prev is not None:
                assert all(a >= b for a, b in zip(cur, prev, strict=True)), (
                    sms,
                    prev,
                    cur,
                )
            prev = cur
        # >=48 SMs and None match exact baseline bounds.
        for dev in (SM121_48, SM120_170, SM120_188, SM103, None):
            assert _sm_relative_split_bounds(
                dev,
                base_min_wave=48,
                base_min_ctas=base_min_ctas,
                base_max_ctas=base_max_ctas,
                min_max_ctas=min_max_ctas,
            ) == (48, base_min_ctas, base_max_ctas)

    # 40-SM and 44-SM SM121 unlock split_k=1 at 40 and 44 blocks (locked out on 48-SM).
    for recipe, fn in (
        ("mxfp8", mxfp8_a16_tc_gemv_splits),
        ("nvfp4", nvfp4_a16_tc_gemv_splits),
    ):
        q40 = _q(recipe, m=8, n=640, k=2048)  # 40 blocks at tile_n=16
        assert 1 not in fn(q40, 16, device=SM121_48)
        assert 1 in fn(q40, 16, device=SM121_40)
        assert 1 in fn(q40, 16, device=SM121_24)

        q44 = _q(recipe, m=8, n=704, k=2048)  # 44 blocks at tile_n=16
        assert 1 not in fn(q44, 16, device=SM121_48)
        assert 1 in fn(q44, 16, device=SM121_44)
        assert 1 in fn(q44, 16, device=SM121_40)

        q16 = _q(recipe, m=8, n=256, k=2048)  # 16 blocks at tile_n=16
        assert 1 not in fn(q16, 16, device=SM121_48)
        assert 1 in fn(q16, 16, device=SM121_16)

    # NRV2 / NRV3 unlock split_k=1 at 40 blocks on 40-SM and cap oversubscribed splits on 16-SM.
    for recipe, fn in (
        ("nrv2", nrv2_a16_tc_gemv_splits),
        ("nrv3", nrv3_a16_tc_gemv_splits),
    ):
        q40 = _q(recipe, m=4, n=640, k=2048)
        assert 1 not in fn(q40, 16, device=SM121_48)
        assert 1 in fn(q40, 16, device=SM121_40)
        assert fn(q40, 16, device=SM121_48) == fn(q40, 16, device=None)
        q_wide = _q(recipe, m=4, n=1024, k=2048)  # 64 blocks
        assert 4 in fn(q_wide, 16, device=SM121_48)
        assert 4 not in fn(q_wide, 16, device=SM121_16)

    # Q8_0 scales split-K ceiling on small green contexts while staying identical for >=48 SMs.
    q_q8 = _q("q8_0", m=4, n=2048, k=2048)  # 128 blocks
    assert q8_0_a16_tc_gemv_splits(q_q8, device=SM121_48) == q8_0_a16_tc_gemv_splits(
        q_q8, device=None
    )
    assert 4 in q8_0_a16_tc_gemv_splits(q_q8, device=SM121_48)
    assert 4 not in q8_0_a16_tc_gemv_splits(q_q8, device=SM121_16)

    # Direct compile_nvfp4_tc_gemv(allow_n128_upgrade=True) uses SM-relative 1.5*SM threshold.
    seen_n: list[int] = []

    def _fake_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        max_rows,
        split_k,
        warps,
        n_per_cta,
        alpha_reciprocal,
        use_pdl,
        evict_ck128=False,
        pipeline_x=False,
        use_dsmem=False,
        recipe="nvfp4",
    ):
        seen_n.append(int(n_per_cta))
        fn = lambda *_a, **_kw: None
        fn.n_per_cta = int(n_per_cta)
        return fn

    monkeypatch.setattr(nvfp4_tc, "_compile_nvfp4_tc_gemv_cached", _fake_cached)
    for active_sms, n_low, n_high in (
        (40, 7552, 7680),  # 59 < 60, 60 >= 60
        (44, 8320, 8448),  # 65 < 66, 66 >= 66
        (48, 8192, 9216),  # 64 < 72, 72 >= 72
        (188, 9216, 16384),  # 72 < 128, 128 >= 128
    ):
        with monkeypatch.context() as mp:
            mp.setattr(
                dsmem_mod, "get_active_sm_count", lambda _d=None, s=active_sms: s
            )
            assert (
                nvfp4_tc.compile_nvfp4_tc_gemv(
                    0, n_low, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
                ).n_per_cta
                == 64
            )
            assert (
                nvfp4_tc.compile_nvfp4_tc_gemv(
                    0, n_high, 2048, 2048, 32, 1, 4, 64, use_pdl=False, use_dsmem=False
                ).n_per_cta
                == 128
            )


def test_unified_tc_gemv_dsmem_validation_choices_kill_switches_and_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("B12X_TC_GEMV_DSMEM_SPLIT", raising=False)
    monkeypatch.delenv("B12X_SM120_DSMEM_SPLIT", raising=False)

    for recipe in ("mxfp8", "nvfp4", "mxfp4"):
        q = _q(recipe, m=8, n=1152, k=5120)
        # Validate explicit tc_gemv_dsmem across split_k in (2, 4, 8).
        for sk in (2, 4, 8):
            for val in (None, False, True):
                cfg = BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=16,
                    tile_k=64,
                    split_k=sk,
                    mma_warps=4,
                    a16_backend="tc_gemv",
                    tc_gemv_dsmem=val,
                )
                TUNING.validate_config(q, cfg, SM121_48)

        # Reject invalid split_k=1, non-bool, and non-tc_gemv.
        for bad in (
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=1,
                mma_warps=4,
                a16_backend="tc_gemv",
                tc_gemv_dsmem=False,
            ),
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=2,
                mma_warps=4,
                a16_backend="tc_gemv",
                tc_gemv_dsmem=1,  # type: ignore[arg-type]
            ),
            BlockscaledConfig(mode="quantized", tc_gemv_dsmem=False),
        ):
            with pytest.raises(ValueError):
                TUNING.validate_config(q, bad, SM121_48)

        # SM121 default races (None, False) ONLY on tile_n=16 split_k in (2, 4),
        # never True and never duplicating non-DSMEM on tile_n in (32, 64, 128).
        def_121 = [
            c for _, c in TUNING.choices(q, SM121_48) if c.a16_backend == "tc_gemv"
        ]
        assert not any(c.tc_gemv_dsmem is True for c in def_121)
        assert all(c.tc_gemv_dsmem is None for c in def_121 if c.tile_n != 16)
        for sk in (2, 4):
            assert {
                c.tc_gemv_dsmem for c in def_121 if c.tile_n == 16 and c.split_k == sk
            } == {None, False}

        # SM120 default keeps tc_gemv_dsmem is None; both SM121 and SM120 audit reach True.
        def_120 = [
            c for _, c in TUNING.choices(q, SM120_188) if c.a16_backend == "tc_gemv"
        ]
        assert all(c.tc_gemv_dsmem is None for c in def_120)
        for dev in (SM121_48, SM120_188):
            aud = [
                c
                for _, c in TUNING.choices(replace(q, autotune_effort="audit"), dev)
                if c.a16_backend == "tc_gemv"
            ]
            assert {
                c.tc_gemv_dsmem for c in aud if c.tile_n == 16 and c.split_k == 2
            } == {None, False, True}
            assert any(c.split_k == 8 and c.tc_gemv_dsmem is True for c in aud)

        # 2-SM audit permits split_k=2 True, excludes split_k=4 True; 1-SM excludes all True.
        aud_2sm = [
            c
            for _, c in TUNING.choices(replace(q, autotune_effort="audit"), SM121_2)
            if c.a16_backend == "tc_gemv"
        ]
        assert any(c.split_k == 2 and c.tc_gemv_dsmem is True for c in aud_2sm)
        assert not any(c.split_k == 4 and c.tc_gemv_dsmem is True for c in aud_2sm)
        aud_1sm = [
            c
            for _, c in TUNING.choices(replace(q, autotune_effort="audit"), SM121_1)
            if c.a16_backend == "tc_gemv"
        ]
        assert not any(c.tc_gemv_dsmem is True for c in aud_1sm)

        # Env kill switches disable tc_gemv_dsmem=True across BOTH default and audit.
        for env_var in ("B12X_TC_GEMV_DSMEM_SPLIT", "B12X_SM120_DSMEM_SPLIT"):
            with monkeypatch.context() as mp:
                mp.setenv(env_var, "0")
                for dev in (SM121_48, SM120_188):
                    for effort in ("default", "audit"):
                        cands = [
                            c
                            for _, c in TUNING.choices(
                                replace(q, autotune_effort=effort), dev
                            )
                            if c.a16_backend == "tc_gemv"
                        ]
                        assert not any(c.tc_gemv_dsmem is True for c in cands)
                        if effort == "default":
                            assert all(c.tc_gemv_dsmem is None for c in cands)

        # Memory requirements obey explicit tc_gemv_dsmem=True/False regardless of auto-DSMEM.
        decl = blockscaled.plan(q)
        dev_det = DetectedDevice(0, SM121_48)
        cfg_base = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=2,
            mma_warps=4,
            a16_backend="tc_gemv",
        )
        auto_mod = mxfp8_tc if recipe == "mxfp8" else nvfp4_tc
        auto_attr = (
            "_mxfp8_tc_gemv_auto_dsmem"
            if recipe == "mxfp8"
            else "_nvfp4_tc_gemv_auto_dsmem"
        )
        with monkeypatch.context() as mp:
            mp.setattr(auto_mod, auto_attr, lambda *_a, **_kw: True)
            assert decl._memory_requirements(cfg_base, dev_det).scratch == ()
            mem_off = decl._memory_requirements(
                replace(cfg_base, tc_gemv_dsmem=False), dev_det
            )
            assert mem_off.scratch_nbytes > 0
        with monkeypatch.context() as mp:
            mp.setattr(auto_mod, auto_attr, lambda *_a, **_kw: False)
            assert (
                decl._memory_requirements(
                    replace(cfg_base, tc_gemv_dsmem=True), dev_det
                ).scratch
                == ()
            )
            mem_auto_off = decl._memory_requirements(cfg_base, dev_det)
            assert mem_auto_off.scratch_nbytes == mem_off.scratch_nbytes

        # candidate_score_us applies memset penalty iff tc_gemv_dsmem=False vs True.
        s_true = _blockscaled_candidate_score_us(
            q, SM121_48, replace(cfg_base, tc_gemv_dsmem=True), 10.0
        )
        s_false = _blockscaled_candidate_score_us(
            q, SM121_48, replace(cfg_base, tc_gemv_dsmem=False), 10.0
        )
        assert s_false > s_true

    # Non-DSMEM recipes reject tc_gemv_dsmem.
    for recipe, tk in (("q8_0", 32), ("nrv2", 256), ("nrv3", 256)):
        q_other = _q(recipe, m=4, n=1024, k=2048)
        with pytest.raises(ValueError):
            TUNING.validate_config(
                q_other,
                BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=16,
                    tile_k=tk,
                    split_k=2,
                    mma_warps=4,
                    a16_backend="tc_gemv",
                    tc_gemv_dsmem=False,
                ),
                SM121_48,
            )


def test_infeasible_tc_gemv_dsmem_raises_candidate_resource_ineligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = SimpleNamespace(use_dsmem=True, dynamic_smem_bytes=2048)
    monkeypatch.setattr(
        nvfp4_tc, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(
        mxfp8_tc, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(
        nvfp4_tc, "_compile_nvfp4_tc_gemv_cached", lambda *_a, **_kw: dummy
    )
    monkeypatch.setattr(
        mxfp8_tc, "_compile_mxfp8_tc_gemv_cached", lambda *_a, **_kw: dummy
    )
    monkeypatch.setattr(
        mxfp8_tc, "_compile_mxfp8_tc_gemv_rope_cached", lambda *_a, **_kw: dummy
    )

    # 1. Invalid static split_k raises ValueError.
    with pytest.raises(ValueError, match=r"split_k in \(2, 4, 8\)"):
        nvfp4_tc.compile_nvfp4_tc_gemv(0, 512, 2048, 2048, 8, 3, 4, 16, use_dsmem=True)
    with pytest.raises(ValueError, match=r"split_k in \(2, 4, 8\)"):
        mxfp8_tc.compile_mxfp8_tc_gemv(0, 512, 2048, 2048, 8, 3, 4, 16, use_dsmem=True)
    with pytest.raises(ValueError, match=r"split_k in \(2, 4, 8\)"):
        mxfp8_tc.compile_mxfp8_tc_gemv_rope(
            0, 512, 2048, 2048, 8, 3, 4, 16, use_dsmem=True
        )

    # 2. Cluster-infeasible context outside planning() raises CandidateResourceIneligibleError,
    #    while planning() discovery succeeds.
    monkeypatch.setattr(
        nvfp4_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(
        mxfp8_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: False
    )
    with pytest.raises(CandidateResourceIneligibleError, match="split_k=2"):
        nvfp4_tc.compile_nvfp4_tc_gemv(0, 512, 2048, 2048, 8, 2, 4, 16, use_dsmem=True)
    with pytest.raises(CandidateResourceIneligibleError, match="split_k=2"):
        mxfp8_tc.compile_mxfp8_tc_gemv(0, 512, 2048, 2048, 8, 2, 4, 16, use_dsmem=True)
    with pytest.raises(CandidateResourceIneligibleError, match="split_k=2"):
        mxfp8_tc.compile_mxfp8_tc_gemv_rope(
            0, 512, 2048, 2048, 8, 2, 4, 16, use_dsmem=True
        )
    with plan_compilations():
        assert (
            nvfp4_tc.compile_nvfp4_tc_gemv(
                0, 512, 2048, 2048, 8, 2, 4, 16, use_dsmem=True
            )
            is dummy
        )
        assert (
            mxfp8_tc.compile_mxfp8_tc_gemv(
                0, 512, 2048, 2048, 8, 2, 4, 16, use_dsmem=True
            )
            is dummy
        )
        assert (
            mxfp8_tc.compile_mxfp8_tc_gemv_rope(
                0, 512, 2048, 2048, 8, 2, 4, 16, use_dsmem=True
            )
            is dummy
        )

    # 3. Live occupancy validation failure raises CandidateResourceIneligibleError.
    monkeypatch.setattr(
        nvfp4_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: True
    )
    monkeypatch.setattr(
        nvfp4_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: False
    )
    with pytest.raises(CandidateResourceIneligibleError, match="cluster_size=4"):
        nvfp4_tc.compile_nvfp4_tc_gemv(0, 512, 2048, 2048, 8, 4, 4, 16, use_dsmem=True)


def test_packed_pdl_key_tracks_active_sms_and_no_compile_for_explicit_dsmem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bs_prep, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False)
    monkeypatch.setattr(bs_prep, "prefill_128x256_pdl_enabled", lambda *_a: False)
    monkeypatch.setattr(
        bs_prep, "sm120_dsmem_context_key", lambda *_a, **_kw: (False, 0)
    )
    active_sms = [48]
    no_compile = [False]
    monkeypatch.setattr(bs_prep, "get_active_sm_count", lambda _ord: active_sms[0])
    monkeypatch.setattr(bs_prep, "_is_no_compile_phase", lambda: no_compile[0])

    k_48 = bs_prep._packed_pdl_key(
        {}, {"tc_gemv_dsmem": True}, None, None, 0, 48, (12, 1)
    )
    active_sms[0] = 24
    k_24 = bs_prep._packed_pdl_key(
        {}, {"tc_gemv_dsmem": True}, None, None, 0, 48, (12, 1)
    )
    no_compile[0] = True
    k_24_nc = bs_prep._packed_pdl_key(
        {}, {"tc_gemv_dsmem": True}, None, None, 0, 48, (12, 1)
    )
    k_none = bs_prep._packed_pdl_key(
        {}, {"tc_gemv_dsmem": None}, None, None, 0, 48, (12, 1)
    )
    assert k_48 == (False, False, False, (True, 48), False)
    assert k_24 == (False, False, False, (True, 24), False)
    assert k_24_nc == (False, False, False, (True, 24), True)
    assert k_none == (False, False, False, (False, 0), False)
    assert len({k_48, k_24, k_24_nc, k_none}) == 4


def test_nvfp4_tile_n128_and_evict_ck128_validation_choices_and_distinct_compile_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Validation rules for tile_n=128 and tc_gemv_evict_ck128.
    q_ck128 = _q("nvfp4", m=64, n=16384, k=2048)  # 16 MiB weight, chunk_k=128 at M=64
    assert _nvfp4_tc_gemv_evict_ck128_applicable(q_ck128, 64, 1, 4) is True
    assert _nvfp4_tc_gemv_evict_ck128_applicable(q_ck128, 128, 1, 8) is True

    for tile_n, warps in ((64, 4), (64, 8), (128, 8)):
        for evict in (None, False, True):
            TUNING.validate_config(
                q_ck128,
                BlockscaledConfig(
                    mode="a16",
                    tile_m=16,
                    tile_n=tile_n,
                    tile_k=64,
                    split_k=1,
                    mma_warps=warps,
                    a16_backend="tc_gemv",
                    tc_gemv_evict_ck128=evict,
                ),
                SM121_48,
            )

    # Reject invalid tile_n=128 warps=4, tile_n=16 evict_ck128, and mxfp8 evict_ck128 / tile_n=128.
    for q_bad, cfg_bad in (
        (
            q_ck128,
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=128,
                tile_k=64,
                split_k=1,
                mma_warps=4,
                a16_backend="tc_gemv",
            ),
        ),
        (
            _q("nvfp4", m=8, n=16384, k=2048),
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=1,
                mma_warps=4,
                a16_backend="tc_gemv",
                tc_gemv_evict_ck128=False,
            ),
        ),
        (
            _q("mxfp8", m=64, n=16384, k=2048),
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=128,
                tile_k=64,
                split_k=1,
                mma_warps=8,
                a16_backend="tc_gemv",
            ),
        ),
        (
            _q("mxfp8", m=64, n=16384, k=2048),
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=16,
                tile_k=64,
                split_k=1,
                mma_warps=4,
                a16_backend="tc_gemv",
                tc_gemv_evict_ck128=False,
            ),
        ),
        (
            q_ck128,
            BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=64,
                tile_k=64,
                split_k=1,
                a16_backend="auto",
                tc_gemv_evict_ck128=False,
            ),
        ),
    ):
        with pytest.raises(ValueError):
            TUNING.validate_config(q_bad, cfg_bad, SM121_48)

    # 2. Default vs audit search-space reachability for tile_n=128 and tc_gemv_evict_ck128.
    #    - tc_gemv_evict_ck128 stays None at default effort (preserving eviction-on)
    #      and reaches {None, False, True} at audit effort on both SM121 and SM120.
    #    - SM120 default_config preserves legacy n_per_cta=128 lowering on M=17..80, N>=16384
    #      and keeps tile_n=128 audit-only on non-legacy SM120 shapes (e.g. M=32, N=8192).
    assert TUNING.default_config(q_ck128, SM120_188).tile_n == 128
    assert TUNING.default_config(q_ck128, SM120_188).mma_warps == 8
    assert TUNING.default_config(q_ck128, SM121_48).tile_n == 64
    q_sm120_non_legacy = _q("nvfp4", m=32, n=8192, k=2048)
    assert TUNING.default_config(q_sm120_non_legacy, SM120_188).tile_n == 64
    sm120_non_legacy_def = [
        c
        for _, c in TUNING.choices(q_sm120_non_legacy, SM120_188)
        if c.a16_backend == "tc_gemv"
    ]
    sm120_non_legacy_aud = [
        c
        for _, c in TUNING.choices(
            replace(q_sm120_non_legacy, autotune_effort="audit"), SM120_188
        )
        if c.a16_backend == "tc_gemv"
    ]
    assert 128 not in {c.tile_n for c in sm120_non_legacy_def}
    assert 128 in {c.tile_n for c in sm120_non_legacy_aud}
    for dev in (SM121_48, SM120_188):
        def_cands = [
            c for _, c in TUNING.choices(q_ck128, dev) if c.a16_backend == "tc_gemv"
        ]
        aud_cands = [
            c
            for _, c in TUNING.choices(replace(q_ck128, autotune_effort="audit"), dev)
            if c.a16_backend == "tc_gemv"
        ]
        assert {c.tile_n for c in def_cands} == {64, 128}
        assert {
            c.tc_gemv_evict_ck128
            for c in def_cands
            if c.tile_n == 128 and c.split_k == 1
        } == {None}
        assert {
            c.tc_gemv_evict_ck128
            for c in aud_cands
            if c.tile_n == 128 and c.split_k == 1
        } == {None, False, True}

    # Small M=8 prunes tile_n=128 at default effort but reaches it at audit effort.
    q_m8 = _q("nvfp4", m=8, n=4096, k=2048)
    def_m8 = [
        c for _, c in TUNING.choices(q_m8, SM121_48) if c.a16_backend == "tc_gemv"
    ]
    aud_m8 = [
        c
        for _, c in TUNING.choices(replace(q_m8, autotune_effort="audit"), SM121_48)
        if c.a16_backend == "tc_gemv"
    ]
    assert 128 not in {c.tile_n for c in def_m8}
    assert 128 in {c.tile_n for c in aud_m8}
    # Below 16 MiB weight or chunk_k=256, evict_ck128 stays None everywhere.
    assert all(c.tc_gemv_evict_ck128 is None for c in aud_m8)

    # 3. Verify compile_packed passes allow_n128_upgrade=False, evict_ck128, and use_dsmem,
    #    and _compile_nvfp4_tc_gemv_cached emits DISTINCT KernelCompileSpec keys!
    spec_keys: list[tuple[object, ...]] = []
    monkeypatch.setattr(nvfp4_tc.torch.cuda, "device", lambda _ord: _NullCtx())
    monkeypatch.setattr(nvfp4_tc, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        nvfp4_tc, "sm120_consumer_pdl_enabled", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(
        nvfp4_tc, "sm120_dsmem_cluster_feasible", lambda *_a, **_kw: True
    )
    monkeypatch.setattr(
        nvfp4_tc, "validate_launcher_dsmem_cluster", lambda *_a, **_kw: True
    )

    def _capture_compile(_kernel, *_args, compile_spec, **_kw):
        spec_keys.append(
            (
                compile_spec.kernel_id,
                compile_spec.version,
                compile_spec.json_key,
                compile_spec.hash_key,
            )
        )
        return lambda *_a, **_kw: None

    monkeypatch.setattr(nvfp4_tc, "b12x_compile", _capture_compile)
    nvfp4_tc.compile_nvfp4_tc_gemv.cache_clear()
    try:
        # Distinct keys for tile_n=64 vs tile_n=128 on wide M=32 N=16384 (where silent upgrade used to alias!).
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0,
            16384,
            2048,
            2048,
            32,
            1,
            4,
            64,
            allow_n128_upgrade=False,
            use_dsmem=False,
        )
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0,
            16384,
            2048,
            2048,
            32,
            1,
            8,
            128,
            allow_n128_upgrade=False,
            use_dsmem=False,
        )
        # Distinct keys for evict_ck128=False vs True on M=64 N=16384 K=2048 (tile_n=64 and tile_n=128).
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0,
            16384,
            2048,
            2048,
            64,
            1,
            4,
            64,
            evict_ck128=False,
            allow_n128_upgrade=False,
            use_dsmem=False,
        )
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0,
            16384,
            2048,
            2048,
            64,
            1,
            4,
            64,
            evict_ck128=True,
            allow_n128_upgrade=False,
            use_dsmem=False,
        )
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0,
            16384,
            2048,
            2048,
            64,
            1,
            8,
            128,
            evict_ck128=False,
            allow_n128_upgrade=False,
            use_dsmem=False,
        )
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0,
            16384,
            2048,
            2048,
            64,
            1,
            8,
            128,
            evict_ck128=True,
            allow_n128_upgrade=False,
            use_dsmem=False,
        )
        # Distinct keys for use_dsmem=False vs True on split_k=2.
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0, 4096, 2048, 2048, 8, 2, 4, 16, allow_n128_upgrade=False, use_dsmem=False
        )
        nvfp4_tc.compile_nvfp4_tc_gemv(
            0, 4096, 2048, 2048, 8, 2, 4, 16, allow_n128_upgrade=False, use_dsmem=True
        )
    finally:
        nvfp4_tc.compile_nvfp4_tc_gemv.cache_clear()

    assert len(spec_keys) == 8
    assert spec_keys[0] != spec_keys[1], "tile_n=64 and tile_n=128 must not alias"
    assert spec_keys[2] != spec_keys[3], (
        "evict_ck128=False/True on tile_n=64 must not alias"
    )
    assert spec_keys[4] != spec_keys[5], (
        "evict_ck128=False/True on tile_n=128 must not alias"
    )
    assert spec_keys[6] != spec_keys[7], "use_dsmem=False/True on NVFP4 must not alias"

    # Verify compile_packed forwards allow_n128_upgrade=False, evict_ck128, and use_dsmem.
    forwarded: list[dict[str, object]] = []

    def _spy_compile_nvfp4(*args, **kwargs):
        forwarded.append({"args": args, "kwargs": kwargs})
        return SimpleNamespace(use_dsmem=bool(kwargs.get("use_dsmem")))

    monkeypatch.setattr(nvfp4_tc, "compile_nvfp4_tc_gemv", _spy_compile_nvfp4)
    monkeypatch.setattr(bs_prep.torch.cuda, "device", lambda _ord: _NullCtx())
    bs_prep.compile_packed.cache_clear()
    try:
        cfg_fwd = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=128,
            tile_k=64,
            split_k=2,
            mma_warps=8,
            a16_backend="tc_gemv",
            tc_gemv_dsmem=False,
            tc_gemv_evict_ck128=False,
        )
        bs_prep.compile_packed(
            bs_prep._compile_query_payload(q_ck128),
            cfg_fwd.to_dict(),
            None,
            None,
            0,
            48,
            (12, 1),
        )
    finally:
        bs_prep.compile_packed.cache_clear()
    assert len(forwarded) == 1
    assert forwarded[0]["args"][7] == 128
    assert forwarded[0]["kwargs"]["allow_n128_upgrade"] is False
    assert forwarded[0]["kwargs"]["evict_ck128"] is False
    assert forwarded[0]["kwargs"]["use_dsmem"] is False


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.mark.parametrize(
    "device",
    (SM121_48, SM121_44, SM121_40, SM121_24, SM121_16, SM120_188, SM103, None),
)
@pytest.mark.parametrize("recipe", ("mxfp8", "nvfp4", "mxfp4", "q8_0", "nrv2", "nrv3"))
def test_default_config_and_nesting_across_sm_counts_and_architectures(
    device: DeviceIdentity | None, recipe: str
) -> None:
    sm12x = device is not None and device.compute_capability in ((12, 0), (12, 1))
    if not sm12x and recipe in ("q8_0", "nrv3"):
        return
    for m, n, k in ((4, 640, 2048), (8, 1152, 5120), (32, 9216, 2048)):
        act_mode = "a16" if sm12x else "quantized"
        q = replace(
            _q(recipe, m=m, n=n, k=k, activation_mode=act_mode),
            activation_scale_available=(not sm12x and recipe in ("nvfp4", "nrv2")),
        )
        try:
            TUNING.validate_query(q, device)
            dc = TUNING.default_config(q, device)
            TUNING.validate_config(q, dc, device)
        except ValueError:
            continue
        if device is None:
            continue
        if dc.a16_backend == "tc_gemv":
            off_set = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
            }
            assert off_set == {dc}
        def_set = {c for _, c in TUNING.choices(q, device)}
        aud_set = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), device)
        }
        assert _hashable(TUNING.equivalence_key(q, device, dc)) in {
            _hashable(TUNING.equivalence_key(q, device, c)) for c in def_set
        }
        assert def_set <= aud_set


def test_nvfp4_mxfp4_tile_n128_evict_ck128_and_dsmem_gpu_parity_and_cudagraph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real GPU parity, distinct program keys, and CUDAGraph replay for tile_n=128, evict_ck128, and DSMEM."""
    device = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")

    # 1. NVFP4 & MXFP4 tile_n=128 + evict_ck128=False/True parity + distinct program keys (M=64, 16 MiB weight).
    m, n, k = 64, 16384, 2048
    torch.manual_seed(6401)
    weight, decoded, _ = make_weight("nvfp4", n, k)
    src = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
    ref = src.float() @ decoded.T

    seen_program_keys: dict[str, tuple[object, ...]] = {}
    for label, tile_n, warps, evict in (
        ("n64_evict_off", 64, 4, False),
        ("n64_evict_on", 64, 4, True),
        ("n128_evict_off", 128, 8, False),
        ("n128_evict_on", 128, 8, True),
    ):
        out = torch.full((m, n), float("nan"), device=device, dtype=torch.bfloat16)
        cfg = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=tile_n,
            tile_k=64,
            split_k=1,
            mma_warps=warps,
            a16_backend="tc_gemv",
            tc_gemv_evict_ck128=evict,
        )
        with prepared_execution(
            src, weight, activation_mode="a16", out=out, config=cfg
        ) as (_, plan):
            gemm_fn = plan.prepared.state.programs["gemm"]
            deps = getattr(gemm_fn, "__b12x_dependencies__", ())
            assert deps
            seen_program_keys[label] = tuple(
                getattr(d, "__b12x_programs__", (id(d),)) for d in deps
            )
            blockscaled.mm(src, weight, out=out, plan=plan)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out).all()
            assert_close(out, ref)

    assert len(set(seen_program_keys.values())) == 4, seen_program_keys

    # 2. NVFP4 & MXFP4 explicit tc_gemv_dsmem=False vs True + tile_n=128 split_k=2 + CUDAGraph capture/replay.
    for recipe in ("nvfp4", "mxfp4"):
        m2, n2, k2 = 16, 4096, 2048
        torch.manual_seed(6410 if recipe == "nvfp4" else 6420)
        w2, dec2, _ = (
            _make_mxfp4_weight(n2, k2)
            if recipe == "mxfp4"
            else make_weight("nvfp4", n2, k2)
        )
        src2_orig = (torch.randn((m2, k2), device=device) * 0.25).to(torch.bfloat16)
        ref2 = src2_orig.float() @ dec2.T
        ws2 = torch.empty(
            nvfp4_tc.nvfp4_tc_gemv_workspace_bytes(m2, n2, 2, 128),
            device=device,
            dtype=torch.uint8,
        )
        dsmem_keys: dict[bool, tuple[object, ...]] = {}
        for use_dsmem in (False, True):
            src2 = src2_orig.clone()
            out2 = torch.full(
                (m2, n2), float("nan"), device=device, dtype=torch.bfloat16
            )
            cfg2 = BlockscaledConfig(
                mode="a16",
                tile_m=16,
                tile_n=128,
                tile_k=64,
                split_k=2,
                mma_warps=8,
                a16_backend="tc_gemv",
                tc_gemv_dsmem=use_dsmem,
            )
            with prepared_execution(
                src2,
                w2,
                activation_mode="a16",
                out=out2,
                workspace=None if use_dsmem else ws2,
                config=cfg2,
            ) as (_, plan2):
                gemm_fn = plan2.prepared.state.programs["gemm"]
                assert getattr(gemm_fn, "use_dsmem", None) is use_dsmem
                deps = getattr(gemm_fn, "__b12x_dependencies__", ())
                dsmem_keys[use_dsmem] = tuple(
                    getattr(d, "__b12x_programs__", (id(d),)) for d in deps
                )
                # Eager run
                blockscaled.mm(
                    src2, w2, out=out2, workspace=None if use_dsmem else ws2, plan=plan2
                )
                torch.cuda.synchronize(device)
                assert torch.isfinite(out2).all()
                assert_close(out2, ref2)

                # CUDAGraph capture + mutated input replay
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream(device=device)
                with torch.cuda.stream(stream):
                    blockscaled.mm(
                        src2,
                        w2,
                        out=out2,
                        workspace=None if use_dsmem else ws2,
                        plan=plan2,
                    )
                stream.synchronize()
                out2.fill_(float("nan"))
                with torch.cuda.graph(graph, stream=stream):
                    blockscaled.mm(
                        src2,
                        w2,
                        out=out2,
                        workspace=None if use_dsmem else ws2,
                        plan=plan2,
                    )
                src_mut = (torch.randn((m2, k2), device=device) * 0.25).to(
                    torch.bfloat16
                )
                src2.copy_(src_mut)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.isfinite(out2).all()
                assert_close(out2, src2.float() @ dec2.T)

        assert dsmem_keys[False] != dsmem_keys[True]

    # 3. NVFP4 & MXFP4 split_k=8 explicit tc_gemv_dsmem=True GPU parity (4 blocks * 8 = 32 CTAs <= 48 SMs).
    for recipe in ("nvfp4", "mxfp4"):
        m8, n8, k8 = 8, 64, 2048
        torch.manual_seed(6425 if recipe == "nvfp4" else 6426)
        w8, dec8, _ = (
            _make_mxfp4_weight(n8, k8)
            if recipe == "mxfp4"
            else make_weight("nvfp4", n8, k8)
        )
        src8 = (torch.randn((m8, k8), device=device) * 0.25).to(torch.bfloat16)
        out8 = torch.full((m8, n8), float("nan"), device=device, dtype=torch.bfloat16)
        cfg8 = BlockscaledConfig(
            mode="a16",
            tile_m=16,
            tile_n=16,
            tile_k=64,
            split_k=8,
            mma_warps=4,
            a16_backend="tc_gemv",
            tc_gemv_dsmem=True,
        )
        with prepared_execution(
            src8, w8, activation_mode="a16", out=out8, workspace=None, config=cfg8
        ) as (_, plan8):
            assert (
                getattr(plan8.prepared.state.programs["gemm"], "use_dsmem", None)
                is True
            )
            blockscaled.mm(src8, w8, out=out8, workspace=None, plan=plan8)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out8).all()
            assert_close(out8, src8.float() @ dec8.T)


def test_blockscaled_limit_active_sm_count_40_and_live_preparation_session_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live PreparationSession(autotune=True) under limit_active_sm_count(40) races cleanly with parity."""
    device = require_b12x()
    monkeypatch.setenv("B12X_TC_GEMV_DSMEM_SPLIT", "1")

    with limit_active_sm_count(40):
        # 1. MXFP8 N=640 (40 blocks -> split_k=1 unlocked on 40 SMs!)
        torch.manual_seed(6430)
        m1, n1, k1 = 8, 640, 2048
        w1, dec1, _ = make_weight("mxfp8", n1, k1)
        src1 = (torch.randn((m1, k1), device=device) * 0.25).to(torch.bfloat16)
        out1 = torch.full((m1, n1), float("nan"), device=device, dtype=torch.bfloat16)
        ws1 = torch.empty(16 << 20, device=device, dtype=torch.uint8)
        q1 = blockscaled.query_from_call(
            src1, w1, activation_mode="a16", out=out1, workspace=ws1
        )
        from b12x.gemm.blockscaled._a16 import _weight_parts

        def _make_call(src, w, out, ws):
            pv, sc, gn, _ = _weight_parts(w)
            src_seed = src.clone()
            return lambda state: PreparedCall(
                run=lambda: state.run(src, pv, sc, gn, out=out, workspace=ws),
                produce=lambda: src.copy_(src_seed),
            )

        p1 = blockscaled.plan(q1)
        with PreparationSession(device=device, autotune=True) as session:
            session.prepare(
                (
                    p1.request(
                        name="mxfp8_40sm",
                        prepare_call=_make_call(src1, w1, out1, ws1),
                        benchmark_call=_make_call(src1, w1, out1, ws1),
                    ),
                )
            )
            sel1 = p1.prepared.selection.config
            assert sel1.mode == "a16"
            out1.fill_(float("nan"))
            blockscaled.mm(src1, w1, out=out1, workspace=ws1, plan=p1)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out1).all()
            assert_close(out1, src1.float() @ dec1.T)

        # 2. NVFP4 M=32 N=4096 K=2048 (races tile_n=64 vs tile_n=128 and DSMEM)
        torch.manual_seed(6440)
        m2, n2, k2 = 32, 4096, 2048
        w2, dec2, _ = make_weight("nvfp4", n2, k2)
        src2 = (torch.randn((m2, k2), device=device) * 0.25).to(torch.bfloat16)
        out2 = torch.full((m2, n2), float("nan"), device=device, dtype=torch.bfloat16)
        ws2 = torch.empty(16 << 20, device=device, dtype=torch.uint8)
        q2 = blockscaled.query_from_call(
            src2, w2, activation_mode="a16", out=out2, workspace=ws2
        )
        p2 = blockscaled.plan(q2)
        with PreparationSession(device=device, autotune=True) as session:
            session.prepare(
                (
                    p2.request(
                        name="nvfp4_40sm",
                        prepare_call=_make_call(src2, w2, out2, ws2),
                        benchmark_call=_make_call(src2, w2, out2, ws2),
                    ),
                )
            )
            sel2 = p2.prepared.selection.config
            assert sel2.mode == "a16"
            out2.fill_(float("nan"))
            blockscaled.mm(src2, w2, out=out2, workspace=ws2, plan=p2)
            torch.cuda.synchronize(device)
            assert torch.isfinite(out2).all()
            assert_close(out2, src2.float() @ dec2.T)
