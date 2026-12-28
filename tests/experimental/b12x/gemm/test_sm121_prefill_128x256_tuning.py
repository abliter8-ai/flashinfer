"""CPU contract and GB10 CUDA-graph parity tests for SM121 Prefill128x256 tuning."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x import gemm
from b12x.gemm._tuning import DenseGemmConfig, DenseGemmQuery, TUNING as DENSE_TUNING
from b12x.gemm.blockscaled._linear import pack_mxfp8_linear_weight
from b12x.gemm.blockscaled._tuning import BlockscaledQuery, TUNING as BS_TUNING
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
    detect_device,
)

from ..conftest import require_b12x

GB10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
SM120_LOW = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48SM")
SM120_170 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
SM103 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


def _query(
    m: int,
    n: int,
    k: int,
    *,
    expected_m: int | None = None,
    entry_point: str = "gemm.mm",
    recipe: str = "mxfp8",
    output_dtype: str = "bfloat16",
    output_mode: str = "provided",
    alpha_mode: str = "unit",
    batch: int = 1,
    sfb_k_replicated: bool = False,
    strided_a: bool = False,
    workspace_form: str = "provided",
    workspace_nbytes: int | None = 32 * 1024 * 1024,
    overrides: dict | None = None,
    autotune_effort: str = "off",
) -> DenseGemmQuery:
    return DenseGemmQuery(
        recipe=recipe,
        entry_point=entry_point,
        weight_storage="native",
        output_dtype=output_dtype,
        batch=batch,
        max_rows=m,
        in_features=k,
        out_features=n,
        output_mode=output_mode,
        alpha_mode=alpha_mode,
        expected_m=expected_m,
        sfb_k_replicated=sfb_k_replicated,
        strided_a=strided_a,
        workspace_form=workspace_form,
        workspace_nbytes=workspace_nbytes,
        overrides=FrozenMapping(overrides or {}),
        autotune_effort=autotune_effort,
    )


def _prefill_256_cfg(
    *,
    preserve_raster: bool = True,
    large_m_unroll: bool = True,
    prefill_variant: str | None = "v15_241_dp",
) -> DenseGemmConfig:
    return DenseGemmConfig(
        backend="cutedsl",
        tile_m=128,
        tile_n=256,
        tile_k=64,
        load_path="tma",
        swap_ab=False,
        split_k_slices=1,
        large_m_unroll=large_m_unroll,
        target_occupancy=None,
        programmatic_serialization=False,
        evict_first=False,
        preserve_raster=preserve_raster,
        prefill_variant=prefill_variant,
    )


def test_dense_candidate_contract_version_bumped() -> None:
    assert DENSE_TUNING.candidate_contract_version == 57


@pytest.mark.parametrize(
    ("m", "n", "k", "want_raster"),
    [
        # 1024 <= expected_m < 3072: unswizzled M-fast raster (preserve_raster=False).
        (1024, 1024, 4096, False),
        (1024, 1280, 1536, False),
        (1024, 1536, 2048, False),
        (1024, 2560, 3072, False),
        (1024, 3072, 1536, False),
        (1024, 3072, 12288, False),
        (1024, 4096, 3072, False),
        (1024, 6144, 3072, False),
        (1024, 9216, 3072, False),
        (1024, 12288, 3072, False),
        (1024, 18432, 3072, False),
        (1536, 1024, 2048, False),
        (1536, 2048, 3072, False),
        (1536, 3072, 1536, False),
        (1536, 12288, 4096, False),
        (2048, 1280, 4096, False),
        (2048, 1536, 2048, False),
        (2048, 2048, 2048, False),
        (2048, 4096, 1536, False),
        (2048, 6208, 2048, False),
        (2048, 8192, 4096, False),
        (2048, 8256, 2560, False),
        (2048, 12288, 4096, False),
        (2048, 12352, 2048, False),
        (2048, 4096, 20480, False),
        (2560, 4096, 4096, False),
        (2560, 8256, 2560, False),
        (2049, 8256, 2560, False),
        # expected_m >= 3072: non-pow2 strip swizzle (preserve_raster=True).
        (3072, 1024, 4096, True),
        (3072, 2048, 2048, True),
        (3072, 4096, 4096, True),
        (3072, 8256, 2560, True),
        (3072, 12352, 2048, True),
        (3073, 4096, 4096, True),
        (4096, 1024, 4096, True),
        (4096, 1280, 4096, True),
        (4096, 1536, 4096, True),
        (4096, 1664, 4096, True),
        (4096, 2048, 6144, True),
        (4096, 2048, 8192, True),
        (4096, 3328, 4096, True),
        (4096, 3792, 8192, True),
        (4096, 4096, 1536, True),
        (4096, 4096, 4096, True),
        (4096, 4096, 16384, True),
        (4096, 4096, 24576, True),
        (4096, 5120, 17408, True),
        (4096, 6208, 2048, True),
        (4096, 8192, 4096, True),
        (4096, 8256, 2560, True),
        (4096, 24576, 4096, True),
        (8192, 2048, 4096, True),
        (8192, 8256, 2560, True),
        (16384, 8256, 2560, True),
    ],
)
@pytest.mark.parametrize("entry_point", ("gemm.mm", "gemm.blockscaled.mm"))
def test_sm121_default_selects_prefill_128x256_in_qualified_region(
    m: int,
    n: int,
    k: int,
    want_raster: bool,
    entry_point: str,
) -> None:
    q = _query(m, n, k, expected_m=m, entry_point=entry_point)
    cfg = DENSE_TUNING.default_config(q, GB10)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 256, 64)
    assert cfg.load_path == "tma"
    assert cfg.swap_ab is False
    assert cfg.split_k_slices == 1
    assert cfg.large_m_unroll is True
    assert cfg.preserve_raster is want_raster
    tiles_256 = ((m + 127) // 128) * ((n + 255) // 256)
    rem = tiles_256 % 48
    want_sk = m >= 1536 and n >= 1280 and k >= 3072 and tiles_256 > 48 and 0 < rem <= 24
    expected_pv = "v15_241_sk" if want_sk else "v15_241_dp"
    assert cfg.prefill_variant == expected_pv
    DENSE_TUNING.validate_config(q, cfg, GB10)
    DENSE_TUNING.parameter_space(q, GB10).validate(DENSE_TUNING.config_payload(cfg))


@pytest.mark.parametrize(
    ("m", "expected_m", "n", "k", "kwargs"),
    [
        # Below M/expected_m=1024 lower bound.
        (512, 512, 4096, 4096, {}),
        (768, 768, 4096, 4096, {}),
        (512, 4096, 4096, 4096, {}),
        (4096, 512, 4096, 4096, {}),
        # Sub-2048 and 48-SM wave-tail guards retain (128, 128).
        (1024, 1024, 1792, 4096, {}),
        (1024, 1024, 2048, 1536, {}),
        (1024, 1024, 2048, 3072, {}),
        (1024, 1024, 8192, 2048, {}),
        (1024, 1024, 8192, 4096, {}),
        (1536, 1536, 1536, 4096, {"workspace_form": "owned", "workspace_nbytes": None}),
        (2048, 2048, 1024, 4096, {"workspace_form": "owned", "workspace_nbytes": None}),
        (2048, 2048, 4096, 3072, {"workspace_form": "owned", "workspace_nbytes": None}),
        (2048, 2048, 4096, 4096, {"workspace_form": "owned", "workspace_nbytes": None}),
        (2048, 2048, 4096, 8192, {"workspace_form": "owned", "workspace_nbytes": None}),
        # expected_m=None preserves M-independent frozen-resolution reuse.
        (4096, None, 4096, 4096, {}),
        (8192, None, 8256, 2560, {}),
        # Below N=1024 lower bound.
        (2048, 2048, 768, 4096, {}),
        (4096, 4096, 768, 4096, {}),
        # Below K=1536 or non-128-aligned K.
        (2048, 2048, 4096, 1024, {}),
        (4096, 4096, 8192, 1024, {}),
        (4096, 4096, 4096, 1280, {}),
        (4096, 4096, 4096, 2112, {}),
        # 48-SM wave-tail guard: M=4096, N=2048 (5.33 vs 10.67 waves) with M*K <= 16 MiB.
        (4096, 4096, 2048, 2048, {}),
        (4096, 4096, 2048, 2560, {}),
        (4096, 4096, 2048, 3072, {"workspace_form": "owned", "workspace_nbytes": None}),
        (4096, 4096, 2048, 4096, {"workspace_form": "owned", "workspace_nbytes": None}),
        # Non-qualified query modes / flags.
        (4096, 4096, 4096, 4096, {"batch": 2}),
        (4096, 4096, 4096, 4096, {"output_dtype": "float16"}),
        (4096, 4096, 4096, 4096, {"recipe": "tensor_fp8", "alpha_mode": "tensor"}),
        (4096, 4096, 4096, 4096, {"recipe": "block_fp8"}),
        (4096, 4096, 4096, 4096, {"recipe": "nvfp4"}),
        (4096, 4096, 4096, 4096, {"sfb_k_replicated": True}),
        (4096, 4096, 4096, 4096, {"strided_a": True}),
        (4096, 4096, 4096, 4096, {"overrides": {"mma_tiler_mn": (128, 128)}}),
    ],
)
def test_sm121_default_excludes_boundaries_and_wave_tail_counterexamples(
    m: int,
    expected_m: int | None,
    n: int,
    k: int,
    kwargs: dict,
) -> None:
    q = _query(m, n, k, expected_m=expected_m, **kwargs)
    cfg = DENSE_TUNING.default_config(q, GB10)
    assert cfg.tile_n != 256
    DENSE_TUNING.validate_config(q, cfg, GB10)
    DENSE_TUNING.parameter_space(q, GB10).validate(DENSE_TUNING.config_payload(cfg))


def test_architecture_isolation_sm120_sm103_none_and_simplenamespace() -> None:
    q = _query(4096, 8256, 2560, expected_m=4096, autotune_effort="default")
    cfg_256 = _prefill_256_cfg()

    # SM121 allows tile_n=256 and selects it by default.
    DENSE_TUNING.validate_config(q, cfg_256, GB10)
    assert DENSE_TUNING.default_config(q, GB10).tile_n == 256

    # Low-SM non-SM121 (e.g. SM120 green-context or SimpleNamespace without cc)
    # retains the (128, 128, 64) default while admitting legal tile_n=256 candidates.
    for low_sm_other in (SM120_LOW, SimpleNamespace(sm_count=48)):
        DENSE_TUNING.validate_config(q, cfg_256, low_sm_other)
        other_def = DENSE_TUNING.default_config(q, low_sm_other)
        assert other_def.tile_n == 128
        other_choices = [c for _, c in DENSE_TUNING.choices(q, low_sm_other)]
        assert other_def in other_choices
        assert any(c.tile_n == 256 for c in other_choices)

    # High-SM SM120 and SM103 keep their existing non-256 defaults and valid choices.
    for dev in (SM120_170, SM120_188, SM103):
        dev_def = DENSE_TUNING.default_config(q, dev)
        assert dev_def.tile_n != 256
        DENSE_TUNING.validate_config(q, cfg_256, dev)

    # device=None keeps tile_n=256 parameter-space validation unchanged.
    DENSE_TUNING.parameter_space(q, None).validate(DENSE_TUNING.config_payload(cfg_256))


def test_sm121_candidate_reachability_zero_pruning_and_compile_efficiency() -> None:
    # Qualified prefill shape: (128, 256, 64) variants are reachable without pruning (128, 128) or (64, 128).
    q_sk = _query(4096, 8192, 4096, expected_m=4096, autotune_effort="default")
    choices_def = [c for _, c in DENSE_TUNING.choices(q_sk, GB10)]
    tiles = {(c.tile_m, c.tile_n, c.tile_k) for c in choices_def}
    assert (128, 256, 64) in tiles
    assert (128, 128, 64) in tiles
    assert (64, 128, 128) in tiles
    c256 = [c for c in choices_def if c.tile_n == 256]
    # Both raster modes, all 3 variants (including Stream-K), no duplicate None or large_m_unroll=False.
    assert {c.preserve_raster for c in c256} == {False, True}
    assert {c.prefill_variant for c in c256} == {
        "v15_421_dp",
        "v15_241_dp",
        "v15_241_sk",
    }
    assert all(c.large_m_unroll is True for c in c256)
    assert len(c256) == 6

    # Non-winning SM121 shapes (M<1024, N<1024, K<1536): zero extra candidates at default effort,
    # still reachable at audit effort.
    for m, n, k in (
        (512, 4096, 4096),
        (768, 8192, 4096),
        (4096, 768, 4096),
        (4096, 4096, 1024),
    ):
        q_def = _query(m, n, k, expected_m=m, autotune_effort="default")
        assert all(c.tile_n != 256 for _, c in DENSE_TUNING.choices(q_def, GB10))
        q_aud = replace(q_def, autotune_effort="audit")
        assert any(c.tile_n == 256 for _, c in DENSE_TUNING.choices(q_aud, GB10))

    # Wide K=1280 prefill (N >= 16384, M >= 2048) selects 128x128 TMA with
    # preserve_raster=True for M <= 3072 and preserve_raster=False for M >= 4096.
    for m, n, want_raster in (
        (2048, 16384, True),
        (3072, 16384, True),
        (4096, 24576, False),
    ):
        q_k1280 = _query(m, n, 1280, expected_m=m, autotune_effort="default")
        cfg_k1280 = DENSE_TUNING.default_config(q_k1280, GB10)
        assert (cfg_k1280.tile_m, cfg_k1280.tile_n, cfg_k1280.tile_k) == (128, 128, 64)
        assert cfg_k1280.load_path == "tma"
        assert cfg_k1280.large_m_unroll is True
        assert cfg_k1280.preserve_raster is want_raster
        assert cfg_k1280.prefill_variant is None
        DENSE_TUNING.validate_config(q_k1280, cfg_k1280, GB10)
        assert cfg_k1280 in {c for _, c in DENSE_TUNING.choices(q_k1280, GB10)}


def test_sm121_matrix_parameter_space_validation_and_off_singletons() -> None:
    # Fast full-matrix ParameterSpace.validate across (max_rows, expected_m, N, K, entry_point, ws).
    for max_rows, expected_m in (
        (1024, 1024),
        (1536, 1536),
        (2048, 2048),
        (2048, None),
        (3072, 3072),
        (4096, 2048),
        (4096, 4096),
        (8192, 8192),
    ):
        for n in (1024, 1280, 1536, 2048, 3792, 4096, 8256):
            for k in (1024, 1536, 2560, 4096, 12288):
                for entry_point in ("gemm.mm", "gemm.blockscaled.mm"):
                    for ws_form, ws_bytes in (
                        ("owned", None),
                        ("provided", 0),
                        ("provided", 32 * 1024 * 1024),
                    ):
                        q = _query(
                            max_rows,
                            n,
                            k,
                            expected_m=expected_m,
                            entry_point=entry_point,
                            workspace_form=ws_form,
                            workspace_nbytes=ws_bytes,
                            autotune_effort="default",
                        )
                        cfg = DENSE_TUNING.default_config(q, GB10)
                        DENSE_TUNING.validate_config(q, cfg, GB10)
                        DENSE_TUNING.parameter_space(q, GB10).validate(
                            DENSE_TUNING.config_payload(cfg)
                        )

    # Singleton TUNING.choices under autotune_effort='off' + BlockscaledQuery contract on boundaries.
    for m, n, k in (
        (1024, 4096, 4096),
        (2048, 2048, 2048),
        (2048, 8256, 2560),
        (4096, 2048, 2048),
        (4096, 2048, 6144),
        (4096, 8256, 2560),
        (4096, 4096, 16384),
    ):
        for entry_point in ("gemm.mm", "gemm.blockscaled.mm"):
            q = _query(
                m, n, k, expected_m=m, entry_point=entry_point, autotune_effort="off"
            )
            cfg = DENSE_TUNING.default_config(q, GB10)
            choices = [c for _, c in DENSE_TUNING.choices(q, GB10)]
            assert choices == [cfg]

        for effort in ("off", "default", "audit"):
            bq = BlockscaledQuery(
                recipe="mxfp8",
                num_tokens=m,
                in_features=k,
                padded_in_features=k,
                out_features=n,
                expected_m=m,
                workspace_form="provided",
                workspace_nbytes=128 * 1024 * 1024,
                autotune_effort=effort,
            )
            bcfg = BS_TUNING.default_config(bq, GB10)
            BS_TUNING.validate_config(bq, bcfg, GB10)
            bchoices = {c for _, c in BS_TUNING.choices(bq, GB10)}
            assert bcfg in bchoices
            if effort == "off":
                assert bchoices == {bcfg}


def test_sm121_unaligned_n_falls_back_to_swapped_default() -> None:
    for m, n, k in ((2048, 1284, 2048), (4096, 1284, 4096), (2048, 16388, 1280)):
        for entry_point in ("gemm.mm", "gemm.blockscaled.mm"):
            q = _query(
                m,
                n,
                k,
                expected_m=m,
                entry_point=entry_point,
                autotune_effort="default",
            )
            configured = DENSE_TUNING.configure(q, device=GB10)
            cfg = configured.default
            assert cfg.swap_ab is True
            assert cfg.tile_n != 256
            DENSE_TUNING.validate_config(q, cfg, GB10)
            for effort in ("off", "default", "audit"):
                active = replace(q, autotune_effort=effort)
                choices = [c for _, c in DENSE_TUNING.choices(active, GB10)]
                assert cfg in choices
                if effort == "off":
                    assert choices == [cfg]

        from b12x.gemm.blockscaled._preparation import _dense_lowering

        bq = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            expected_m=m,
            output_mode="functional",
            workspace_form="owned",
            workspace_nbytes=None,
            autotune_effort="default",
        )
        bcfg = BS_TUNING.configure(bq, device=GB10).default
        BS_TUNING.validate_config(bq, bcfg, GB10)
        lowering = _dense_lowering(bq, bcfg, SimpleNamespace(identity=GB10))
        assert lowering.swap_ab is True
        assert lowering.mma_tiler_mn != (128, 256)


def test_sm121_prefill_default_helper_handles_missing_or_nonpositive_sm_count() -> None:
    from b12x.gemm._tuning import _use_sm121_prefill_128x256_default

    q = _query(4096, 8256, 2560, expected_m=4096)
    assert (
        _use_sm121_prefill_128x256_default(
            q, SimpleNamespace(compute_capability=(12, 1))
        )
        is False
    )
    assert (
        _use_sm121_prefill_128x256_default(
            q, SimpleNamespace(compute_capability=(12, 1), sm_count=None)
        )
        is False
    )
    assert (
        _use_sm121_prefill_128x256_default(
            q, SimpleNamespace(compute_capability=(12, 1), sm_count=0)
        )
        is False
    )


def test_sm121_blockscaled_default_pins_v15_241_dp_and_preserves_streamk_choice() -> (
    None
):
    from b12x._lib.dense_gemm.preparation import resolve_prefill_128x256_flags
    from b12x.gemm.blockscaled._preparation import (
        _dense_lowering,
        _streamk_workspace_bytes,
    )
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        _equivalence,
        quantized_expected_m,
        quantized_query,
    )

    detected_gb10 = SimpleNamespace(identity=GB10)

    # SK-eligible shape (4096x4096x16384) and non-SK shape (4096x8256x2560).
    for m, n, k, sk_eligible in (
        (4096, 4096, 16384, True),
        (4096, 8256, 2560, False),
    ):
        bq = BlockscaledQuery(
            recipe="mxfp8",
            num_tokens=m,
            in_features=k,
            padded_in_features=k,
            out_features=n,
            expected_m=m,
            workspace_form="provided",
            workspace_nbytes=128 * 1024 * 1024,
            autotune_effort="default",
        )
        bcfg = BS_TUNING.default_config(bq, GB10)
        assert bcfg.mode == "quantized"
        assert bcfg.dense_config is None
        assert bcfg.prefill_variant is None

        lowering = _dense_lowering(bq, bcfg, detected_gb10)
        assert lowering.mma_tiler_mn == (128, 256)
        assert lowering.tile_k == 64
        assert resolve_prefill_128x256_flags(lowering) == (False, True)
        assert _streamk_workspace_bytes(bq, bcfg, detected_gb10) == 0

        inner = quantized_query(bq, expected_m=quantized_expected_m(bq))
        dense_default = DENSE_TUNING.config_payload(
            replace(DENSE_TUNING.default_config(inner, GB10), prefill_variant=None)
        )
        assert _equivalence(bq, GB10, bcfg)["prefill_variant"] == "v15_241_dp"

        for effort in ("default", "audit"):
            active = replace(bq, autotune_effort=effort)
            choices = [c for _, c in BS_TUNING.choices(active, GB10)]
            assert bcfg in choices
            explicit_default_pvs = {
                c.prefill_variant
                for c in choices
                if c.mode == "quantized" and c.dense_config == dense_default
            }
            # C_default deduplicates explicit (D_default, v15_241_dp) while
            # retaining v15_421_dp and (on SK-eligible shapes) v15_241_sk.
            assert "v15_241_dp" not in explicit_default_pvs
            assert "v15_421_dp" in explicit_default_pvs
            assert ("v15_241_sk" in explicit_default_pvs) is sk_eligible

    # SM120, SM103, and device=None keep pre-existing default lowering and
    # equivalence resolution unchanged.
    bq_sk = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4096,
        in_features=16384,
        padded_in_features=16384,
        out_features=4096,
        expected_m=4096,
        workspace_form="provided",
        workspace_nbytes=128 * 1024 * 1024,
        autotune_effort="default",
    )
    explicit_256_none = BlockscaledConfig(
        mode="quantized",
        dense_config=DENSE_TUNING.config_payload(
            _prefill_256_cfg(preserve_raster=True, prefill_variant=None)
        ),
        prefill_variant=None,
    )
    for dev in (SM120_170, SM120_188, SM103):
        bcfg_dev = BS_TUNING.default_config(bq_sk, dev)
        lowering_dev = _dense_lowering(bq_sk, bcfg_dev, SimpleNamespace(identity=dev))
        assert lowering_dev.mma_tiler_mn != (128, 256)
        eq_dev = _equivalence(bq_sk, dev, explicit_256_none)
        assert eq_dev["prefill_variant"] in ("v15_241_sk", "v15_421_dp")
        assert eq_dev["prefill_variant"] != "v15_241_dp"
    eq_none = _equivalence(bq_sk, None, explicit_256_none)
    assert eq_none["prefill_variant"] in ("v15_241_sk", "v15_421_dp")
    assert eq_none["prefill_variant"] != "v15_241_dp"


def test_sm121_block_fp8_linear_contract_weight_block_sizes_and_alignment() -> None:
    from b12x.gemm.block_fp8_linear._tuning import (
        BlockFp8LinearQuery,
        TUNING as BLOCK_FP8_TUNING,
    )

    q_w32_aligned = BlockFp8LinearQuery(
        max_tokens=4096,
        in_features=4096,
        out_features=4096,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="provided",
        weight_block_size=32,
        autotune_effort="default",
    )
    cfg_w32_aligned = BLOCK_FP8_TUNING.configure(q_w32_aligned, device=GB10).default
    assert (
        cfg_w32_aligned.tile_m,
        cfg_w32_aligned.tile_n,
        cfg_w32_aligned.tile_k,
    ) == (128, 256, 64)
    assert cfg_w32_aligned.swap_ab is False
    assert cfg_w32_aligned.preserve_raster is True
    assert cfg_w32_aligned.prefill_variant == "v15_241_dp"

    q_w32_unaligned = BlockFp8LinearQuery(
        max_tokens=2048,
        in_features=2048,
        out_features=1284,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="provided",
        weight_block_size=32,
        autotune_effort="default",
    )
    cfg_w32_unaligned = BLOCK_FP8_TUNING.configure(q_w32_unaligned, device=GB10).default
    assert cfg_w32_unaligned.swap_ab is True
    assert cfg_w32_unaligned.tile_n != 256

    q_w128 = BlockFp8LinearQuery(
        max_tokens=4096,
        in_features=4096,
        out_features=4096,
        source_dtype="bfloat16",
        output_dtype="bfloat16",
        output_mode="provided",
        weight_block_size=128,
        autotune_effort="default",
    )
    cfg_w128 = BLOCK_FP8_TUNING.configure(q_w128, device=GB10).default
    assert cfg_w128.tile_n != 256


def _mxfp8_fp32_ref(a_vals, a_scales, b_vals, b_scales, alpha=1.0):
    a_deq = a_vals.float() * torch.ldexp(
        torch.ones_like(a_scales, dtype=torch.float32), a_scales.int() - 127
    ).repeat_interleave(32, dim=-1)
    b_deq = b_vals.float() * torch.ldexp(
        torch.ones_like(b_scales, dtype=torch.float32), b_scales.int() - 127
    ).repeat_interleave(32, dim=-1)
    return (a_deq @ b_deq.T * alpha).to(torch.bfloat16)


@pytest.mark.parametrize(
    ("m", "n", "k", "want_raster", "alpha_mode", "output_mode"),
    [
        (2049, 8256, 2560, False, "unit", "provided"),
        (3073, 3792, 4096, True, "unit", "provided"),
        (4096, 6208, 2048, True, "tensor", "provided"),
        (4096, 4096, 12288, True, "unit", "functional"),
    ],
)
def test_sm121_prefill_128x256_default_cudagraph_nan_and_fp32_parity(
    m: int,
    n: int,
    k: int,
    want_raster: bool,
    alpha_mode: str,
    output_mode: str,
) -> None:
    device = require_b12x()
    ident = detect_device(device).identity
    if ident.compute_capability != (12, 1):
        pytest.skip("SM121 Prefill128x256 default GPU parity test requires SM121")

    q = _query(
        m,
        n,
        k,
        expected_m=m,
        entry_point="gemm.mm",
        alpha_mode=alpha_mode,
        output_mode=output_mode,
        workspace_form="provided",
        workspace_nbytes=0,
        autotune_effort="off",
    )
    cfg = DENSE_TUNING.default_config(q, ident)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 256, 64)
    assert cfg.preserve_raster is want_raster
    assert cfg.prefill_variant == "v15_241_dp"

    gen = torch.Generator(device=device).manual_seed(20261213 + m + n + k)
    a_vals = (torch.randn((m, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    b_vals = (torch.randn((n, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    a_scales = torch.randint(
        125, 130, (m, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    b_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    a = pack_mxfp8_linear_weight(a_vals, a_scales).weight
    b = pack_mxfp8_linear_weight(b_vals, b_scales).weight
    alpha_val = 0.75 if alpha_mode == "tensor" else 1.0
    alpha = (
        torch.tensor([alpha_val], dtype=torch.float32, device=device)
        if alpha_mode == "tensor"
        else None
    )
    ref = _mxfp8_fp32_ref(a_vals, a_scales, b_vals, b_scales, alpha=alpha_val)
    ws = torch.empty((0,), dtype=torch.float32, device=device)

    plan = gemm.plan(q)
    out_eager = (
        torch.full((m, n, 1), float("nan"), dtype=torch.bfloat16, device=device)
        if output_mode == "provided"
        else None
    )
    with PreparationSession(
        device=device, autotune=False, compile_workers=12
    ) as session:
        session.prepare(
            (
                plan.request(
                    name="sm121_default_p256",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(
                            a.values.view(m, k, 1),
                            a.scale_mma,
                            b.values.view(n, k, 1),
                            b.scale_mma,
                            alpha,
                            out_eager,
                            ws,
                            torch.bfloat16,
                            None,
                        ),
                        owners=(a.values, a.scale_mma, b.values, b.scale_mma, ws)
                        + (() if out_eager is None else (out_eager,))
                        + (() if alpha is None else (alpha,)),
                    ),
                ),
            )
        )
        res_eager = gemm.mm(
            (a.values.view(m, k, 1), a.scale_mma),
            (b.values.view(n, k, 1), b.scale_mma),
            out=out_eager,
            alpha=alpha,
            workspace=ws,
            plan=plan,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(res_eager).all()
        torch.testing.assert_close(res_eager[:, :, 0], ref, atol=0.25, rtol=2e-2)

        if output_mode == "provided":
            out_graph = torch.full(
                (m, n, 1), float("nan"), dtype=torch.bfloat16, device=device
            )
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gemm.mm(
                    (a.values.view(m, k, 1), a.scale_mma),
                    (b.values.view(n, k, 1), b.scale_mma),
                    out=out_graph,
                    alpha=alpha,
                    workspace=ws,
                    plan=plan,
                )
            out_graph.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(out_graph).all()
            torch.testing.assert_close(out_graph[:, :, 0], ref, atol=0.25, rtol=2e-2)
            assert torch.equal(out_graph, res_eager)


def test_sm121_prefill_128x256_blockscaled_default_and_partial_live_m_parity() -> None:
    from b12x._lib.dense_gemm.preparation import resolve_prefill_128x256_flags
    from b12x.gemm import blockscaled
    from b12x.gemm.blockscaled._preparation import (
        _dense_lowering,
        _streamk_workspace_bytes,
    )

    device = require_b12x()
    detected = detect_device(device)
    ident = detected.identity
    if ident.compute_capability != (12, 1):
        pytest.skip("SM121 blockscaled default GPU parity test requires SM121")

    max_m, live_m, n, k = 4096, 2048, 8256, 2560
    gen = torch.Generator(device=device).manual_seed(999)
    x_bf16 = (torch.randn((max_m, k), device=device, generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w_vals = (torch.randn((n, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    w_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    weight = blockscaled.pack_weight(w_vals, w_scales, recipe="mxfp8")
    w_deq = w_vals.float() * torch.ldexp(
        torch.ones_like(w_scales, dtype=torch.float32), w_scales.int() - 127
    ).repeat_interleave(32, dim=-1)

    out_full = torch.full((max_m, n), float("nan"), dtype=torch.bfloat16, device=device)
    out_part = torch.full(
        (live_m, n), float("nan"), dtype=torch.bfloat16, device=device
    )
    ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    bq = blockscaled.query_from_call(
        x_bf16,
        weight,
        out=out_full,
        workspace=ws,
    )
    bcfg = BS_TUNING.default_config(bq, ident)
    lowering = _dense_lowering(bq, bcfg, detected)
    assert lowering.mma_tiler_mn == (128, 256)
    assert lowering.tile_k == 64
    assert lowering.policy.preserve_raster is True
    assert resolve_prefill_128x256_flags(lowering) == (False, True)
    assert _streamk_workspace_bytes(bq, bcfg, detected) == 0

    pl = blockscaled.plan(bq)
    with PreparationSession(
        device=device, autotune=False, compile_workers=12
    ) as session:
        session.prepare(
            (
                pl.request(
                    name="sm121_bs_default_p256",
                    prepare_call=lambda _st: PreparedCall(
                        run=lambda: blockscaled.mm(
                            x_bf16, weight, out=out_full, workspace=ws, plan=pl
                        ),
                        owners=(x_bf16, out_full, ws),
                    ),
                ),
            )
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            blockscaled.mm(x_bf16, weight, out=out_full, workspace=ws, plan=pl)
        out_full.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_full).all()
        ref_full = (x_bf16.float() @ w_deq.T).to(torch.bfloat16)
        cos_full = torch.nn.functional.cosine_similarity(
            out_full.float().flatten(), ref_full.float().flatten(), dim=0
        ).item()
        assert cos_full > 0.999

        # Partial live M (2048 out of 4096 capacity) on the same prepared plan.
        blockscaled.mm(x_bf16[:live_m], weight, out=out_part, workspace=ws, plan=pl)
        torch.cuda.synchronize()
        assert torch.isfinite(out_part).all()
        cos_part = torch.nn.functional.cosine_similarity(
            out_part.float().flatten(), ref_full[:live_m].float().flatten(), dim=0
        ).item()
        assert cos_part > 0.999


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1024, 3072, 1536),
        (1024, 9216, 3072),
    ],
)
def test_sm121_prefill_128x256_m1024_default_cudagraph_parity(
    m: int, n: int, k: int
) -> None:
    from b12x.gemm import blockscaled

    device = require_b12x()
    detected = detect_device(device)
    ident = detected.identity
    if ident.compute_capability != (12, 1):
        pytest.skip("SM121 M=1024 Prefill128x256 parity test requires SM121")

    gen = torch.Generator(device=device).manual_seed(1024 + n + k)
    x_bf16 = (torch.randn((m, k), device=device, generator=gen) * 0.25).to(
        torch.bfloat16
    )
    w_vals = (torch.randn((n, k), device=device, generator=gen) * 0.25).to(
        torch.float8_e4m3fn
    )
    w_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    weight = blockscaled.pack_weight(w_vals, w_scales, recipe="mxfp8")
    w_deq = w_vals.float() * torch.ldexp(
        torch.ones_like(w_scales, dtype=torch.float32), w_scales.int() - 127
    ).repeat_interleave(32, dim=-1)

    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=device)
    ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
    bq = blockscaled.query_from_call(
        x_bf16, weight, out=out, workspace=ws, expected_m=m
    )
    dq = _query(m, n, k, expected_m=m, entry_point="gemm.blockscaled.mm")
    dcfg = DENSE_TUNING.default_config(dq, ident)
    assert (dcfg.tile_m, dcfg.tile_n, dcfg.tile_k) == (128, 256, 64)
    assert dcfg.preserve_raster is False

    pl = blockscaled.plan(bq)
    with PreparationSession(
        device=device, autotune=False, compile_workers=12
    ) as session:
        session.prepare(
            (
                pl.request(
                    name=f"sm121_m1024_{n}_{k}",
                    prepare_call=lambda _st: PreparedCall(
                        run=lambda: blockscaled.mm(
                            x_bf16, weight, out=out, workspace=ws, plan=pl
                        ),
                        owners=(x_bf16, out, ws),
                    ),
                ),
            )
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            blockscaled.mm(x_bf16, weight, out=out, workspace=ws, plan=pl)
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        ref = (x_bf16.float() @ w_deq.T).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.999, f"cosine {cos}"


@pytest.mark.parametrize(
    ("m", "n", "k", "want_tile", "want_pv", "want_raster"),
    [
        # Mid-batch (128, 64, 128) bands: M=256..384 narrow/medium-N and M=512..768 wide-N.
        (256, 512, 3072, (128, 64, 128), None, None),
        (256, 2048, 3072, (128, 64, 128), None, None),
        (256, 3072, 768, (128, 64, 128), None, None),
        (256, 3072, 2048, (128, 64, 128), None, None),
        (256, 4096, 3072, (128, 64, 128), None, None),
        (384, 3072, 1536, (128, 64, 128), None, None),
        (512, 4096, 3072, (128, 64, 128), None, False),
        (512, 4096, 4096, (128, 64, 128), None, False),
        (512, 6144, 3072, (128, 64, 128), None, False),
        (512, 8192, 4096, (128, 64, 128), None, False),
        (512, 9216, 3072, (128, 64, 128), None, False),
        (512, 12288, 3072, (128, 64, 128), None, False),
        (512, 18432, 3072, (128, 64, 128), None, False),
        (768, 18432, 3072, (128, 64, 128), None, False),
        # Short-K BK64 (128, 128, 64) band: M=2048..3072, K=768..1280, N=2048..4096.
        (2048, 2048, 768, (128, 128, 64), None, False),
        (2048, 3072, 768, (128, 128, 64), None, False),
        (2048, 3072, 1024, (128, 128, 64), None, False),
        (2048, 3072, 1280, (128, 128, 64), None, False),
        (3072, 2048, 768, (128, 128, 64), None, False),
        (3072, 3072, 768, (128, 128, 64), None, False),
        (3072, 4096, 768, (128, 128, 64), None, False),
        (3072, 4096, 1024, (128, 128, 64), None, False),
        (3072, 3072, 1280, (128, 128, 64), None, False),
        # Stream-K v15_241_sk half-wave tail (0 < rem <= 24, M >= 1536, K >= 3072).
        (1536, 1536, 4096, (128, 256, 64), "v15_241_sk", False),
        (1536, 2560, 3072, (128, 256, 64), "v15_241_sk", False),
        (2048, 2560, 3072, (128, 256, 64), "v15_241_sk", False),
        (2048, 4096, 3072, (128, 256, 64), "v15_241_sk", False),
        (2048, 4096, 4096, (128, 256, 64), "v15_241_sk", False),
        (2048, 4096, 8192, (128, 256, 64), "v15_241_sk", False),
        (2048, 4096, 14336, (128, 256, 64), "v15_241_sk", False),
        (3072, 1792, 3072, (128, 256, 64), "v15_241_sk", True),
        (3072, 2304, 3072, (128, 256, 64), "v15_241_sk", True),
        (4096, 1280, 4096, (128, 256, 64), "v15_241_sk", True),
        (4096, 2048, 3072, (128, 256, 64), "v15_241_sk", True),
        (4096, 2048, 4096, (128, 256, 64), "v15_241_sk", True),
        (4096, 2048, 6144, (128, 256, 64), "v15_241_sk", True),
        (4096, 8192, 4096, (128, 256, 64), "v15_241_sk", True),
    ],
)
def test_sm121_midbatch_shortk_and_streamk_defaults(
    m: int,
    n: int,
    k: int,
    want_tile: tuple[int, int, int],
    want_pv: str | None,
    want_raster: bool | None,
) -> None:
    q = _query(m, n, k, expected_m=m, entry_point="gemm.mm", autotune_effort="default")
    cfg = DENSE_TUNING.default_config(q, GB10)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == want_tile
    assert cfg.prefill_variant == want_pv
    assert cfg.preserve_raster is want_raster
    DENSE_TUNING.validate_config(q, cfg, GB10)
    DENSE_TUNING.parameter_space(q, GB10).validate(DENSE_TUNING.config_payload(cfg))
    choices = {c for _, c in DENSE_TUNING.choices(q, GB10)}
    assert cfg in choices

    # Non-SM121 low-SM (SM120-48SM, SimpleNamespace(sm_count=48)) and high-SM SM120/SM103
    # must stay completely unaffected by SM121-only overrides.
    if want_pv is None:
        # Both entry points select the same mid-batch / short-K tile on SM121.
        q_bs = _query(
            m,
            n,
            k,
            expected_m=m,
            entry_point="gemm.blockscaled.mm",
            autotune_effort="default",
        )
        cfg_bs = DENSE_TUNING.default_config(q_bs, GB10)
        assert (cfg_bs.tile_m, cfg_bs.tile_n, cfg_bs.tile_k) == want_tile
        assert cfg_bs.prefill_variant is None
        DENSE_TUNING.validate_config(q_bs, cfg_bs, GB10)
    else:
        # Both gemm.mm and pre-encoded gemm.blockscaled.mm select v15_241_sk with provided
        # workspace and never force Stream-K without adequate caller workspace.
        q_bs = _query(
            m,
            n,
            k,
            expected_m=m,
            entry_point="gemm.blockscaled.mm",
            autotune_effort="default",
        )
        cfg_bs = DENSE_TUNING.default_config(q_bs, GB10)
        assert (cfg_bs.tile_m, cfg_bs.tile_n, cfg_bs.tile_k) == want_tile
        assert cfg_bs.prefill_variant == "v15_241_sk"
        assert cfg_bs.preserve_raster is want_raster
        DENSE_TUNING.validate_config(q_bs, cfg_bs, GB10)
        bs_choices = {c for _, c in DENSE_TUNING.choices(q_bs, GB10)}
        assert cfg_bs in bs_choices
        assert all(
            c.prefill_variant is not None
            for c in bs_choices
            if (c.tile_m, c.tile_n, c.tile_k) == (128, 256, 64)
            and not c.swap_ab
            and c.split_k_slices == 1
        )
        for ep in ("gemm.mm", "gemm.blockscaled.mm"):
            q_owned = _query(
                m,
                n,
                k,
                expected_m=m,
                entry_point=ep,
                workspace_form="owned",
                workspace_nbytes=None,
            )
            assert (
                DENSE_TUNING.default_config(q_owned, GB10).prefill_variant
                != "v15_241_sk"
            )
            q_zero_ws = _query(
                m,
                n,
                k,
                expected_m=m,
                entry_point=ep,
                workspace_form="provided",
                workspace_nbytes=0,
            )
            assert (
                DENSE_TUNING.default_config(q_zero_ws, GB10).prefill_variant
                != "v15_241_sk"
            )

    for other_dev in (
        SM120_LOW,
        SimpleNamespace(sm_count=48),
        SM120_170,
        SM120_188,
        SM103,
    ):
        other_cfg = DENSE_TUNING.default_config(q, other_dev)
        assert other_cfg.prefill_variant != "v15_241_sk"
        DENSE_TUNING.validate_config(q, other_cfg, other_dev)


def test_sm121_midbatch_shortk_streamk_boundaries_and_non_sm121_invariance() -> None:
    # Stream-K counterexamples: rem > 24 (32, 36), K < 3072, M < 1536, rem == 0.
    for m, n, k in (
        (1024, 2048, 6144),  # M < 1536
        (1536, 1792, 3072),  # rem = 36 > 24
        (2048, 2048, 6144),  # rem = 32 > 24
        (2048, 8192, 4096),  # rem = 32 > 24
        (4096, 2048, 2048),  # K < 3072
        (4096, 4096, 14336),  # rem = 32 > 24
        (4096, 18432, 3072),  # rem = 0
    ):
        q = _query(m, n, k, expected_m=m, entry_point="gemm.mm")
        cfg = DENSE_TUNING.default_config(q, GB10)
        assert cfg.prefill_variant != "v15_241_sk", (m, n, k, cfg)

    # Short-K boundaries: M=4096 retains (64, 128, 128), M=1024 retains default.
    q_m4096_k768 = _query(4096, 3072, 768, expected_m=4096)
    assert DENSE_TUNING.default_config(q_m4096_k768, GB10).tile_k == 128
    # Mid-batch boundaries: M=512 deep-K (> 6144) and expected_m=None keep baseline defaults.
    q_m512_k14k = _query(512, 4096, 14336, expected_m=512)
    assert (
        DENSE_TUNING.default_config(q_m512_k14k, GB10).tile_m,
        DENSE_TUNING.default_config(q_m512_k14k, GB10).tile_n,
    ) == (64, 128)
    q_no_hint = _query(512, 18432, 3072, expected_m=None)
    assert (
        DENSE_TUNING.default_config(q_no_hint, GB10).tile_m,
        DENSE_TUNING.default_config(q_no_hint, GB10).tile_n,
    ) == (64, 128)

    # SM120-48SM retains baseline (64, 128, 128) on M=512 N=18432 and (128, 64, 128) on M=3072 K=768.
    q_512 = _query(512, 18432, 3072, expected_m=512)
    assert DENSE_TUNING.default_config(q_512, SM120_LOW).tile_m == 64
    assert DENSE_TUNING.default_config(q_512, GB10).tile_m == 128
    q_k768 = _query(3072, 3072, 768, expected_m=3072)
    assert DENSE_TUNING.default_config(q_k768, SM120_LOW).tile_k == 128
    assert DENSE_TUNING.default_config(q_k768, GB10).tile_k == 64


@pytest.mark.parametrize(
    ("m", "n", "k", "want_tile", "want_pv"),
    [
        (256, 3072, 768, (128, 64, 128), None),
        (512, 6144, 3072, (128, 64, 128), None),
        (3072, 3072, 768, (128, 128, 64), None),
        (2048, 2560, 3072, (128, 256, 64), "v15_241_sk"),
        (2048, 4096, 3072, (128, 256, 64), "v15_241_sk"),
        (4096, 2048, 3072, (128, 256, 64), "v15_241_sk"),
    ],
)
def test_sm121_midbatch_shortk_streamk_default_cudagraph_parity(
    m: int,
    n: int,
    k: int,
    want_tile: tuple[int, int, int],
    want_pv: str | None,
) -> None:
    device = require_b12x()
    detected = detect_device(device)
    ident = detected.identity
    if ident.compute_capability != (12, 1):
        pytest.skip("SM121 MXFP8 prefill default parity test requires SM121")

    gen = torch.Generator(device=device).manual_seed(2026 + m + n + k)
    a_vals = (torch.randn((m, k), generator=gen, device=device) * 0.25).to(
        torch.float8_e4m3fn
    )
    b_vals = (torch.randn((n, k), generator=gen, device=device) * 0.25).to(
        torch.float8_e4m3fn
    )
    a_scales = torch.randint(
        125, 130, (m, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    b_scales = torch.randint(
        125, 130, (n, k // 32), device=device, generator=gen, dtype=torch.uint8
    )
    a = pack_mxfp8_linear_weight(a_vals, a_scales).weight
    b = pack_mxfp8_linear_weight(b_vals, b_scales).weight
    lhs = (a.values.view(m, k, 1), a.scale_mma)
    rhs = (b.values.view(n, k, 1), b.scale_mma)
    out = torch.empty_strided(
        (m, n, 1), (n, 1, m * n), dtype=torch.bfloat16, device=device
    )
    out.fill_(float("nan"))
    ws = torch.empty((8 * 1024 * 1024,), dtype=torch.float32, device=device)
    if want_pv == "v15_241_sk":
        from b12x._lib.dense_gemm._prefill_128x256 import streamk_required_bytes

        assert ws.numel() * 4 >= streamk_required_bytes(m, n, 1, k, ident.sm_count)

    q = _query(
        m,
        n,
        k,
        expected_m=m,
        entry_point="gemm.mm",
        workspace_form="provided",
        workspace_nbytes=ws.numel() * 4,
        autotune_effort="off",
    )
    cfg = DENSE_TUNING.default_config(q, ident)
    assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == want_tile
    assert cfg.prefill_variant == want_pv

    pl = gemm.plan(q)
    with PreparationSession(
        device=device, autotune=False, compile_workers=8
    ) as session:
        session.prepare(
            (
                pl.request(
                    name=f"sm121_prefill_{m}_{n}_{k}",
                    prepare_call=lambda _st: PreparedCall(
                        run=lambda: gemm.mm(lhs, rhs, out=out, workspace=ws, plan=pl),
                        owners=(a.values, a.scale_mma, b.values, b.scale_mma, out, ws),
                    ),
                ),
            )
        )
        session.freeze()
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                gemm.mm(lhs, rhs, out=out, workspace=ws, plan=pl)
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
        finally:
            g.reset()
        assert torch.isfinite(out).all()
        ref = _mxfp8_fp32_ref(a_vals, a_scales, b_vals, b_scales).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            out[:, :, 0].float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, f"cosine {cos}"


def test_sm121_high_sm_profile_respects_bk64_force_unroll_and_choices() -> None:
    """Synthetic high-SM SM121 profiles (>64 SMs) stay inside ParameterSpace across all efforts."""
    high_sm_121 = DeviceIdentity("nvidia", (12, 1), 188, "Synthetic SM121 188-SM")
    for m, n, k in (
        (256, 3072, 768),
        (512, 9216, 3072),
        (2048, 3072, 768),
        (3072, 3072, 768),
        (3072, 4096, 1024),
    ):
        for effort in ("off", "default", "audit"):
            q = _query(
                m,
                n,
                k,
                expected_m=m,
                entry_point="gemm.mm",
                workspace_form="provided",
                workspace_nbytes=32 * 1024 * 1024,
                autotune_effort=effort,
            )
            cfg = DENSE_TUNING.default_config(q, high_sm_121)
            DENSE_TUNING.validate_config(q, cfg, high_sm_121)
            DENSE_TUNING.parameter_space(q, high_sm_121).validate(
                DENSE_TUNING.config_payload(cfg)
            )
            assert cfg in {c for _, c in DENSE_TUNING.choices(q, high_sm_121)}


def test_sm121_streamk_excludes_mismatched_max_rows_and_expected_m() -> None:
    """Stream-K auto-default requires max_rows == expected_m to avoid rem/workspace mismatches."""
    for max_rows, expected_m, n, k in (
        (4096, 2048, 4096, 3072),
        (2560, 1536, 1280, 3072),
    ):
        q = _query(
            max_rows,
            n,
            k,
            expected_m=expected_m,
            entry_point="gemm.mm",
            workspace_form="provided",
            workspace_nbytes=32 * 1024 * 1024,
            autotune_effort="off",
        )
        cfg = DENSE_TUNING.default_config(q, GB10)
        assert cfg.prefill_variant != "v15_241_sk"
        DENSE_TUNING.validate_config(q, cfg, GB10)


def test_sm121_blockscaled_mm_avoids_auto_streamk_scratch_and_prunes_none_variant() -> (
    None
):
    from b12x._lib.dense_gemm.preparation import resolve_prefill_128x256_flags
    from b12x.gemm._preparation import _configured_lowering, _split_k_elements

    detected_gb10 = SimpleNamespace(identity=GB10)

    # On rem > 24 or K < 3072 pre-encoded gemm.blockscaled.mm shapes where streamk_should_auto_enable
    # would otherwise fire, SM121 default_config pins v15_241_dp (0 B Stream-K scratch) instead of None.
    for m, n, k in (
        (2048, 8192, 2560),
        (2048, 4128, 2560),
        (2048, 5120, 6144),
        (8192, 8256, 2560),
    ):
        q = _query(
            m,
            n,
            k,
            expected_m=m,
            entry_point="gemm.blockscaled.mm",
            workspace_form="provided",
            workspace_nbytes=None,
            autotune_effort="default",
        )
        cfg = DENSE_TUNING.default_config(q, GB10)
        assert (cfg.tile_m, cfg.tile_n, cfg.tile_k) == (128, 256, 64)
        assert cfg.prefill_variant == "v15_241_dp"
        lowering = _configured_lowering(q, cfg, detected_gb10)
        assert resolve_prefill_128x256_flags(lowering) == (False, True)
        assert _split_k_elements(lowering, allow_streamk_scratch=True) == 0

        default_pvs = {
            c.prefill_variant
            for _, c in DENSE_TUNING.choices(q, GB10)
            if (c.tile_m, c.tile_n, c.tile_k) == (128, 256, 64)
            and not c.swap_ab
            and c.split_k_slices == 1
        }
        assert None not in default_pvs
        assert {"v15_241_dp", "v15_421_dp"} <= default_pvs

        audit_pvs = {
            c.prefill_variant
            for _, c in DENSE_TUNING.choices(replace(q, autotune_effort="audit"), GB10)
            if (c.tile_m, c.tile_n, c.tile_k) == (128, 256, 64)
            and not c.swap_ab
            and c.split_k_slices == 1
        }
        assert None in audit_pvs

    # On K >= 3072 half-wave tail (1 <= rem <= 24), gemm.blockscaled.mm selects v15_241_sk just like gemm.mm.
    q_sk = _query(
        4096,
        5120,
        6144,
        expected_m=4096,
        entry_point="gemm.blockscaled.mm",
        workspace_form="provided",
        workspace_nbytes=None,
        autotune_effort="default",
    )
    cfg_sk = DENSE_TUNING.default_config(q_sk, GB10)
    assert cfg_sk.prefill_variant == "v15_241_sk"
    lowering_sk = _configured_lowering(q_sk, cfg_sk, detected_gb10)
    assert resolve_prefill_128x256_flags(lowering_sk) == (True, True)
    assert _split_k_elements(lowering_sk, allow_streamk_scratch=True) > 0


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        # SM121 half-wave tail (rem=16, streamk_should_auto_enable=False)
        (4096, 5120, 6144),
        # Large-K shape where streamk_should_auto_enable=True
        (4096, 4096, 16384),
    ],
)
def test_blockscaled_equivalence_matches_dense_prefill_variant_lowering(
    m: int, n: int, k: int
) -> None:
    from b12x._lib.dense_gemm.preparation import resolve_prefill_128x256_flags
    from b12x.gemm.blockscaled._preparation import _dense_lowering
    from b12x.gemm.blockscaled._tuning import (
        BlockscaledConfig,
        _equivalence,
        quantized_expected_m,
        quantized_query,
    )

    detected_gb10 = SimpleNamespace(identity=GB10)
    bq = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        expected_m=m,
        workspace_form="provided",
        workspace_nbytes=128 * 1024 * 1024,
        autotune_effort="default",
    )
    inner = quantized_query(bq, expected_m=quantized_expected_m(bq))
    dcfg = DENSE_TUNING.default_config(inner, GB10)
    d_none = DENSE_TUNING.config_payload(replace(dcfg, prefill_variant=None))
    d_dp = DENSE_TUNING.config_payload(replace(dcfg, prefill_variant="v15_241_dp"))
    d_421 = DENSE_TUNING.config_payload(replace(dcfg, prefill_variant="v15_421_dp"))
    d_sk = DENSE_TUNING.config_payload(replace(dcfg, prefill_variant="v15_241_sk"))

    flag_to_variant = {
        (False, False): "v15_421_dp",
        (False, True): "v15_241_dp",
        (True, True): "v15_241_sk",
    }

    default_cfg = BS_TUNING.default_config(bq, GB10)
    eq_default = _equivalence(bq, GB10, default_cfg)
    eq_outer_dp = _equivalence(
        bq,
        GB10,
        BlockscaledConfig(
            mode="quantized", dense_config=d_none, prefill_variant="v15_241_dp"
        ),
    )
    eq_inner_dp = _equivalence(
        bq,
        GB10,
        BlockscaledConfig(mode="quantized", dense_config=d_dp, prefill_variant=None),
    )
    eq_outer_421 = _equivalence(
        bq,
        GB10,
        BlockscaledConfig(
            mode="quantized", dense_config=d_none, prefill_variant="v15_421_dp"
        ),
    )
    eq_inner_421 = _equivalence(
        bq,
        GB10,
        BlockscaledConfig(mode="quantized", dense_config=d_421, prefill_variant=None),
    )
    eq_outer_sk = _equivalence(
        bq,
        GB10,
        BlockscaledConfig(
            mode="quantized", dense_config=d_none, prefill_variant="v15_241_sk"
        ),
    )
    eq_inner_sk = _equivalence(
        bq,
        GB10,
        BlockscaledConfig(mode="quantized", dense_config=d_sk, prefill_variant=None),
    )

    # Every encoding that lowers to the same variant must collapse to one equivalence key,
    # and distinct lowered variants must stay distinct.
    assert eq_default == eq_outer_dp == eq_inner_dp
    assert eq_outer_421 == eq_inner_421
    assert eq_outer_sk == eq_inner_sk
    assert (
        len(
            {
                eq_inner_dp["prefill_variant"],
                eq_inner_421["prefill_variant"],
                eq_inner_sk["prefill_variant"],
            }
        )
        == 3
    )

    # Verify _equivalence agrees with actual _dense_lowering for every combination.
    for cfg in (
        default_cfg,
        BlockscaledConfig(mode="quantized", dense_config=d_none, prefill_variant=None),
        BlockscaledConfig(mode="quantized", dense_config=d_dp, prefill_variant=None),
        BlockscaledConfig(mode="quantized", dense_config=d_421, prefill_variant=None),
        BlockscaledConfig(mode="quantized", dense_config=d_sk, prefill_variant=None),
        BlockscaledConfig(
            mode="quantized", dense_config=d_none, prefill_variant="v15_241_dp"
        ),
        BlockscaledConfig(
            mode="quantized", dense_config=d_none, prefill_variant="v15_421_dp"
        ),
        BlockscaledConfig(
            mode="quantized", dense_config=d_none, prefill_variant="v15_241_sk"
        ),
        BlockscaledConfig(
            mode="quantized", dense_config=d_dp, prefill_variant="v15_241_sk"
        ),
    ):
        lowered_pv = flag_to_variant[
            resolve_prefill_128x256_flags(_dense_lowering(bq, cfg, detected_gb10))
        ]
        eq = _equivalence(bq, GB10, cfg)
        assert eq["prefill_variant"] == lowered_pv
        assert eq["dense_config"]["prefill_variant"] is None
