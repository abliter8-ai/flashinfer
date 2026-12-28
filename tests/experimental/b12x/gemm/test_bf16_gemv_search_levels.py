"""Host-only effort and backend legality contracts for BF16 projection search."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.bf16_gemv._tensor_core import TC_MAX_ROWS
from b12x.gemm.bf16_gemv._tuning import (
    _PREFILL_TK128_TILES,
    GemvConfig,
    GemvQuery,
    TUNING,
    _device_compute_capability,
    _sm121_medium_m_torch_preferred,
    _tc_split_k_candidates,
    _weight_bytes,
)
from b12x.preparation import DetectedDevice, DeviceIdentity


def query(**changes):
    return GemvQuery(
        source_dtype="bfloat16",
        weight_dtype="bfloat16",
        max_rows=256,
        in_features=5120,
        out_features=32,
        source_contiguous=True,
        source_aligned=True,
        weight_contiguous=True,
        weight_aligned=True,
        **changes,
    )


def choices(q):
    return {config for _, config in TUNING.choices(q, None)}


def test_effort_capture_and_selection_identity(monkeypatch):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "default")
    low = query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    high = query()
    assert low.autotune_effort == "default"
    assert high.autotune_effort == "audit"
    assert TUNING.encode_query(low) != TUNING.encode_query(high)
    assert TUNING.parameter_space(low, None).autotune_effort == "default"
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "invalid")
    with pytest.raises(ValueError):
        query()


@pytest.mark.parametrize("backend", ["simt", "mma", "prefill"])
def test_effort_does_not_change_compile_jobs(backend):
    from b12x.gemm.bf16_gemv._preparation import plan

    low = query(autotune_effort="off")
    maximum = replace(low, autotune_effort="audit")
    low_plan, maximum_plan = plan(low), plan(maximum)
    config = GemvConfig(backend=backend)
    device = SimpleNamespace(ordinal=0)
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    jobs = low_plan._compile_jobs(config, device)
    assert jobs == maximum_plan._compile_jobs(config, device)
    assert jobs[0].args[0]["autotune_effort"] == "default"


@pytest.mark.parametrize(
    "n,k", [(32, 5120), (384, 5120), (512, 5120), (1024, 5120), (17, 8)]
)
@pytest.mark.parametrize("rows", [1, 8, 256])
def test_nested_tiers_and_natural_heuristic_membership(n, k, rows):
    q = replace(query(), out_features=n, in_features=k, max_rows=rows)
    default = TUNING.default_config(q, None)
    previous = {default}
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        space = TUNING.parameter_space(active, None)
        assignment = TUNING.config_payload(default)
        space.validate(assignment)
        assert assignment in list(space.configurations())
        selected = choices(active)
        assert previous <= selected
        if effort == "off":
            assert selected == {default}
        previous = selected


def test_audit_restores_small_projection_backends_and_preserves_pins():
    q = query()
    for backend in ("mma", "prefill"):
        config = GemvConfig(backend=backend)
        TUNING.validate_config(q, config, None)
        assert config not in choices(q)
        pinned = TUNING.configure(q, device=None, override=config)
        assert pinned.default == pinned.pinned == config
        assert config in choices(replace(q, autotune_effort="audit"))


@pytest.mark.parametrize(
    "backend,changes",
    [
        ("mma", {"source_dtype": "float32"}),
        ("mma", {"weight_dtype": "float32"}),
        ("prefill", {"in_features": 513}),
        ("prefill", {"source_dtype": "float32"}),
        ("prefill", {"bias_dtype": "bfloat16"}),
        *[
            ("prefill", {name: False})
            for name in (
                "source_contiguous",
                "source_aligned",
                "weight_contiguous",
                "weight_aligned",
                "output_contiguous",
                "output_aligned",
            )
        ],
        ("tc", {"max_rows": TC_MAX_ROWS + 1}),
        ("tc", {"max_rows": 8, "in_features": 65}),
        ("tc", {"max_rows": 8, "in_features": 65, "bias_dtype": "bfloat16"}),
        ("tc", {"max_rows": 8, "in_features": 65, "bias_dtype": "float32"}),
        (
            "tc",
            {
                "max_rows": 8,
                "in_features": 16,
                "out_features": 1024,
                "bias_dtype": "bfloat16",
            },
        ),
        (
            "tc",
            {
                "max_rows": 8,
                "in_features": 16,
                "out_features": 1024,
                "bias_dtype": "float32",
            },
        ),
        ("tc", {"max_rows": 8, "source_dtype": "float32"}),
        ("tc", {"max_rows": 8, "weight_dtype": "float32"}),
        *[
            ("tc", {"max_rows": 8, name: False})
            for name in (
                "source_contiguous",
                "source_aligned",
                "weight_contiguous",
                "weight_aligned",
                "output_contiguous",
            )
        ],
    ],
)
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_audit_keeps_backend_support_mandatory(backend, changes, output_dtype):
    q = replace(query(), autotune_effort="audit", output_dtype=output_dtype, **changes)
    config = GemvConfig(backend=backend)
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(q, config, None)
    assert config not in choices(q)


@pytest.mark.parametrize("n", [240, 304, 368, 432, 496])
@pytest.mark.parametrize("rows", [1, 8])
def test_tensor_core_fp32_joins_existing_projection_candidates(n, rows):
    import torch

    q = replace(query(), max_rows=rows, in_features=4096, out_features=n)
    expected = {
        GemvConfig(backend="simt", rows_per_tile=tile, block_threads=threads)
        for tile in (1, 2, 4, 8)
        for threads in (128, 256)
    }
    for sk in _tc_split_k_candidates(q):
        expected.add(GemvConfig(backend="tc", split_k=sk))
    if n >= 256:
        expected.add(GemvConfig(backend="mma"))
    for output_dtype in ("bfloat16", "float32"):
        active = replace(q, output_dtype=output_dtype, autotune_effort="default")
        TUNING.validate_config(active, GemvConfig(backend="tc"), None)
        assert choices(active) == expected
        audit_expected = set(expected) | {
            GemvConfig(backend="mma"),
            GemvConfig(backend="prefill"),
        }
        if output_dtype == "bfloat16" or hasattr(torch.ops.aten.mm, "dtype_out"):
            audit_expected.add(GemvConfig(backend="torch"))
        assert choices(replace(active, autotune_effort="audit")) == audit_expected
        assert TUNING.default_config(active, None).backend == "simt"


def test_default_preserves_projection_defaults():
    q = query()
    assert TUNING.default_config(q, None).backend == "torch"
    # The prefill GEMM lost every race on the shapes it used to be chosen for.
    assert TUNING.default_config(replace(q, out_features=384), None).backend == "torch"
    assert TUNING.default_config(replace(q, max_rows=1), None) == GemvConfig(
        backend="simt", rows_per_tile=2
    )


@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_tensor_core_projection_needs_no_workspace(output_dtype):
    from b12x.gemm.bf16_gemv._preparation import plan

    q = replace(query(output_dtype=output_dtype), max_rows=8)
    requirements = plan(q)._memory_requirements(
        GemvConfig(backend="tc"), SimpleNamespace(ordinal=0)
    )
    assert requirements.scratch_nbytes == 0
    assert not requirements.persistent


def test_sm121_wide_n_decode_defaults_to_256_simt_threads():
    import torch

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm120_128 = DeviceIdentity("nvidia", (12, 0), 128, "Synthetic SM120 128SM")
    sm120_127 = DeviceIdentity("nvidia", (12, 0), 127, "Synthetic SM120 127SM")
    rtx5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
    has_fp32_torch = hasattr(torch.ops.aten.mm, "dtype_out")
    wide = replace(
        query(),
        max_rows=8,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
    )
    assert TUNING.default_config(wide, gb10) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=256
    )
    assert TUNING.default_config(wide, rtx5080) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    assert TUNING.default_config(wide, sm120_127) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    assert TUNING.default_config(wide, sm103) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    assert TUNING.default_config(wide, None) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    for high_sm in (rtx, sm120_128):
        for out_dtype in ("float32", "bfloat16"):
            q_wide = replace(wide, output_dtype=out_dtype)
            expected_m8 = (
                GemvConfig(backend="torch")
                if (out_dtype == "bfloat16" or has_fp32_torch)
                else GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
            )
            assert TUNING.default_config(q_wide, high_sm) == expected_m8
            for rows in (1, 2, 4):
                assert TUNING.default_config(
                    replace(q_wide, max_rows=rows), high_sm
                ) == GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
    for dev in (gb10, rtx5080, sm120_127, sm103, None):
        expected_m1 = (
            GemvConfig(backend="simt", rows_per_tile=8, block_threads=256)
            if dev == gb10
            else GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
        )
        for out_dtype in ("float32", "bfloat16"):
            assert (
                TUNING.default_config(
                    replace(wide, output_dtype=out_dtype, max_rows=1), dev
                )
                == expected_m1
            )
    narrow = replace(wide, out_features=384)
    assert TUNING.default_config(narrow, gb10) == GemvConfig(backend="tc", split_k=4)
    assert TUNING.default_config(replace(narrow, max_rows=4), gb10) == GemvConfig(
        backend="simt", rows_per_tile=4, block_threads=128
    )


def test_sm120_wide_weight_decode_defaults_and_boundaries():
    import torch

    rtx_pro = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    rtx5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
    sm120_128 = DeviceIdentity("nvidia", (12, 0), 128, "Synthetic SM120 128SM")
    sm120_127 = DeviceIdentity("nvidia", (12, 0), 127, "Synthetic SM120 127SM")
    rtx5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")
    sm120_low = DeviceIdentity("nvidia", (12, 0), 48, "SM120-48SM")
    sm120_no_sm = SimpleNamespace(compute_capability=(12, 0))
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    sm121_high = DeviceIdentity("nvidia", (12, 1), 188, "Synthetic SM121 188SM")
    sm103 = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")
    sm89 = DeviceIdentity("nvidia", (8, 9), 128, "SM89")
    has_fp32_torch = hasattr(torch.ops.aten.mm, "dtype_out")

    def assert_invariants(q: GemvQuery, device) -> GemvConfig:
        cfg = TUNING.default_config(q, device)
        TUNING.validate_config(q, cfg, device)
        TUNING.parameter_space(q, device).validate(TUNING.config_payload(cfg))
        selected = {c for _, c in TUNING.choices(q, device)}
        off_selected = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
        }
        audit_selected = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), device)
        }
        assert cfg in selected
        assert off_selected == {cfg}
        assert selected <= audit_selected
        return cfg

    simt_128 = GemvConfig(backend="simt", rows_per_tile=8, block_threads=128)
    simt_256 = GemvConfig(backend="simt", rows_per_tile=8, block_threads=256)
    torch_cfg = GemvConfig(backend="torch")
    tc_sk1 = GemvConfig(backend="tc", split_k=1)

    # High-SM SM120 (>=128 SMs) wide >128 MiB BF16 projections:
    # - 8192 <= N < 64640: keep M=1..7 on SIMT and route M=8 to torch.
    # - N >= 64640: keep M=1..3 on SIMT and route M=4..8 to tc(split_k=1).
    for dev in (rtx_pro, rtx5090, sm120_128):
        for n, k in (
            (32320, 5120),  # DeepSeek TP4 vocab shard (315.6 MiB)
            (16160, 5120),  # DeepSeek TP8 vocab shard (157.8 MiB)
            (18992, 4096),  # Qwen TP8 vocab shard (148.4 MiB)
            (16400, 4096),  # Just above 128 MiB (128.125 MiB)
            (8192, 8224),  # Minimum out_features=8192 just above 128 MiB (128.5 MiB)
            (64624, 5120),  # Just below N=64640 TC-GEMV threshold
        ):
            assert _weight_bytes(replace(query(), out_features=n, in_features=k)) > (
                128 << 20
            )
            for out_dtype in ("bfloat16", "float32"):
                expected_m8 = (
                    torch_cfg
                    if (out_dtype == "bfloat16" or has_fp32_torch)
                    else simt_128
                )
                q_base = replace(
                    query(),
                    max_rows=1,
                    in_features=k,
                    out_features=n,
                    output_dtype=out_dtype,
                )
                for rows in (1, 2, 4, 6, 7):
                    assert (
                        assert_invariants(replace(q_base, max_rows=rows), dev)
                        == simt_128
                    )
                q_m8 = replace(q_base, max_rows=8)
                assert assert_invariants(q_m8, dev) == expected_m8
                choices_dev = {c for _, c in TUNING.choices(q_m8, dev)}
                assert simt_128 in choices_dev

        for n, k in (
            (64640, 5120),  # DeepSeek TP2 vocab shard (631.3 MiB)
            (129280, 5120),  # DeepSeek TP1 vocab head (1.23 GiB)
            (151936, 4096),  # Qwen TP1 vocab head (1.16 GiB)
        ):
            assert _weight_bytes(replace(query(), out_features=n, in_features=k)) > (
                128 << 20
            )
            for out_dtype in ("bfloat16", "float32"):
                q_base = replace(
                    query(),
                    max_rows=1,
                    in_features=k,
                    out_features=n,
                    output_dtype=out_dtype,
                )
                for rows in (1, 2, 3):
                    assert (
                        assert_invariants(replace(q_base, max_rows=rows), dev)
                        == simt_128
                    )
                for rows in (4, 6, 8):
                    q_tc = replace(q_base, max_rows=rows)
                    assert assert_invariants(q_tc, dev) == tc_sk1
                    choices_dev = {c for _, c in TUNING.choices(q_tc, dev)}
                    assert simt_128 in choices_dev
                    if out_dtype == "bfloat16" or has_fp32_torch:
                        assert torch_cfg in choices_dev

    # Non-qualifying devices remain unchanged on >128 MiB wide decode shapes
    # across both N < 64640 (M=8) and N >= 64640 (M=4, 8).
    q_lm = replace(
        query(),
        max_rows=8,
        in_features=5120,
        out_features=32320,
        output_dtype="bfloat16",
    )
    for n, rows in ((32320, 8), (64640, 4), (64640, 8)):
        for dev, expected in (
            (sm120_127, simt_128),
            (rtx5080, simt_128),
            (sm120_low, simt_256),
            (sm120_no_sm, simt_128),
            (gb10, simt_256),
            (sm121_high, simt_128),
            (sm103, simt_128),
            (sm89, simt_128),
            (None, simt_128),
        ):
            for out_dtype in ("bfloat16", "float32"):
                assert (
                    assert_invariants(
                        replace(
                            q_lm,
                            max_rows=rows,
                            out_features=n,
                            output_dtype=out_dtype,
                        ),
                        dev,
                    )
                    == expected
                )

    # Exact/sub-128 MiB weight boundaries, skinny-N, short-K, and K=16 grid.y-overflow
    # shapes remain on SIMT and never route K=16 >128 MiB queries into SmallK16GemmKernel.
    for n, k in (
        (16384, 4096),  # Exact 128 MiB (not strictly > 128 MiB)
        (8192, 8192),  # Exact 128 MiB (not strictly > 128 MiB)
        (64640, 1024),  # N >= 64640, K >= 1024, but 126.25 MiB <= 128 MiB
        (4096, 32768),  # 256 MiB, but out_features < 8192
        (262144, 512),  # 256 MiB, but in_features < 1024
        (65537 * 64, 16),  # >128 MiB K=16 shape where SmallK16GemmKernel grid.y > 65535
    ):
        for rows in (1, 2, 4, 8):
            q_excl = replace(
                query(),
                max_rows=rows,
                in_features=k,
                out_features=n,
                output_dtype="bfloat16",
            )
            assert assert_invariants(q_excl, rtx_pro) == simt_128

    # TC-ineligible N >= 64640 (K % 32 != 0): M=4 falls back to SIMT; M=8 falls back to torch.
    q_non_k32 = replace(q_lm, out_features=64640, in_features=5128, max_rows=4)
    assert assert_invariants(q_non_k32, rtx_pro) == simt_128
    assert assert_invariants(replace(q_non_k32, max_rows=8), rtx_pro) == torch_cfg

    # Torch-ineligible queries fall back cleanly to SIMT (or tc(sk=1) when N >= 64640
    # and TC-eligible); biased BF16 stays torch at M=8.
    q_fp32_bias = replace(q_lm, output_dtype="float32", bias_dtype="float32")
    assert assert_invariants(q_fp32_bias, rtx_pro) == simt_128
    q_fp32_bias_wide = replace(q_fp32_bias, out_features=64640, max_rows=4)
    assert assert_invariants(q_fp32_bias_wide, rtx_pro) == tc_sk1
    q_fp32_w = replace(q_lm, weight_dtype="float32", output_dtype="float32")
    assert assert_invariants(q_fp32_w, rtx_pro) == simt_128
    q_bf16_bias = replace(q_lm, output_dtype="bfloat16", bias_dtype="bfloat16")
    assert assert_invariants(q_bf16_bias, rtx_pro) == torch_cfg

    # Prefill wide_lm_no_torch (out_features >= 32768, M=17..64, K%128==0 and K%128!=0),
    # M=9..16 torch, and grid.y-exceeding out_features (tc split_k=1 uses grid.x)
    # remain intact on 188-SM SM120.
    for n in (32768, 64640):
        for k in (5120, 5184):
            for out_dtype in ("bfloat16", "float32"):
                for m in (17, 32, 48, 64):
                    cfg_prefill = assert_invariants(
                        replace(
                            q_lm,
                            max_rows=m,
                            in_features=k,
                            out_features=n,
                            output_dtype=out_dtype,
                        ),
                        rtx_pro,
                    )
                    assert cfg_prefill.backend == "prefill"
                    if k % 128 == 0:
                        assert cfg_prefill.prefill_tile is not None
                    else:
                        assert cfg_prefill.prefill_tile is None
    assert assert_invariants(replace(q_lm, max_rows=12), rtx_pro) == torch_cfg
    q_huge_n = replace(q_lm, max_rows=4, in_features=1024, out_features=65536 * 64)
    assert assert_invariants(q_huge_n, rtx_pro) == tc_sk1


def test_large_n_prefill_exposes_tk128_tiles_and_validates_prefill_tile():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    q_prefill = replace(
        query(),
        max_rows=256,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
        autotune_effort="default",
    )
    prefill_choices = {
        cfg
        for cfg in {c for _, c in TUNING.choices(q_prefill, gb10)}
        if cfg.backend == "prefill"
    }
    assert prefill_choices == {
        GemvConfig(backend="prefill", prefill_tile=tile)
        for tile in _PREFILL_TK128_TILES
    }
    assert any(cfg.backend == "torch" for _, cfg in TUNING.choices(q_prefill, gb10))

    q_small_m = replace(q_prefill, max_rows=8)
    assert not any(
        cfg.backend == "prefill" for _, cfg in TUNING.choices(q_small_m, gb10)
    )
    q_med_m = replace(q_prefill, max_rows=16)
    med_prefill = {
        cfg.prefill_tile
        for _, cfg in TUNING.choices(q_med_m, gb10)
        if cfg.backend == "prefill"
    }
    assert med_prefill == {_PREFILL_TK128_TILES[0]}

    for bad_backend in ("simt", "tc", "mma", "torch"):
        with pytest.raises(ValueError, match="prefill_tile"):
            TUNING.validate_config(
                q_prefill,
                GemvConfig(backend=bad_backend, prefill_tile=_PREFILL_TK128_TILES[0]),
                gb10,
            )
    with pytest.raises(ValueError, match="prefill_tile"):
        TUNING.validate_config(
            replace(q_prefill, in_features=5120 - 64),
            GemvConfig(backend="prefill", prefill_tile=_PREFILL_TK128_TILES[0]),
            gb10,
        )


def test_device_sm_count_accepts_detected_device_and_partial_stubs():
    import torch
    from b12x.gemm.bf16_gemv._tuning import _device_sm_count

    pro6000_id = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    detected = DetectedDevice(0, pro6000_id)
    stub = SimpleNamespace(compute_capability=(12, 0))
    torch_dev = torch.device("cuda:0")
    q = replace(
        query(),
        max_rows=8,
        in_features=10240,
        out_features=336,
        autotune_effort="default",
    )
    assert _device_sm_count(pro6000_id) == 188
    assert _device_sm_count(detected) == 188
    assert TUNING.default_config(q, detected) == TUNING.default_config(q, pro6000_id)
    assert {c for _, c in TUNING.choices(q, detected)} == {
        c for _, c in TUNING.choices(q, pro6000_id)
    }

    q_wide = replace(
        query(),
        max_rows=8,
        in_features=5120,
        out_features=32320,
        output_dtype="float32",
        autotune_effort="default",
    )
    q_tc_mid = replace(
        query(),
        max_rows=12,
        in_features=5120,
        out_features=384,
        autotune_effort="default",
    )
    invalid_devices = (
        stub,
        torch_dev,
        SimpleNamespace(sm_count=0),
        SimpleNamespace(sm_count=-1),
        SimpleNamespace(sm_count=False),
        SimpleNamespace(sm_count=True),
        SimpleNamespace(sm_count="110"),
        SimpleNamespace(identity=SimpleNamespace(sm_count=0)),
        SimpleNamespace(identity=SimpleNamespace(sm_count="110")),
    )
    for bad_dev in invalid_devices:
        assert _device_sm_count(bad_dev) is None
        for probe in (q, q_wide, q_tc_mid):
            dev_default = TUNING.default_config(probe, bad_dev)
            dev_selected = {c for _, c in TUNING.choices(probe, bad_dev)}
            assert dev_default == TUNING.default_config(probe, None)
            assert dev_selected == {c for _, c in TUNING.choices(probe, None)}
            assert dev_default in dev_selected
        assert _tc_split_k_candidates(q_tc_mid, bad_dev) == _tc_split_k_candidates(
            q_tc_mid, None
        )


def test_high_sm_wide_n_default_stays_in_choices_and_effort_off():
    from b12x.gemm.bf16_gemv._tuning import _weight_bytes

    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    pro6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    for n in (1536, 2048, 4096):
        for rows in (9, 12, 16):
            q = replace(
                query(),
                max_rows=rows,
                in_features=2560,
                out_features=n,
                autotune_effort="default",
            )
            default = TUNING.default_config(q, pro6000)
            selected = {c for _, c in TUNING.choices(q, pro6000)}
            assert default == GemvConfig(backend="tc", split_k=1)
            assert default in selected
            off_selected = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="off"), pro6000)
            }
            assert off_selected == {default}

    # >=96-SM with n_blocks < 32 and K=32 (chunks=1 -> tc_splits == (1,)):
    # skips the split_k > 1 branch and falls through to tc_splits[0] == 1.
    for device in (pro5000, pro6000):
        for rows in (9, 12, 16):
            q_k32 = replace(
                query(),
                max_rows=rows,
                in_features=32,
                out_features=384,
                autotune_effort="default",
            )
            assert _tc_split_k_candidates(q_k32, device) == (1,)
            default = TUNING.default_config(q_k32, device)
            selected = {c for _, c in TUNING.choices(q_k32, device)}
            off_selected = {
                c
                for _, c in TUNING.choices(
                    replace(q_k32, autotune_effort="off"), device
                )
            }
            assert default == GemvConfig(backend="tc", split_k=1)
            assert default in selected
            assert off_selected == {default}

    q_fp32 = replace(query(), in_features=512, out_features=512, weight_dtype="float32")
    assert _weight_bytes(q_fp32) == 512 * 512 * 4
    q_bf16 = replace(q_fp32, weight_dtype="bfloat16")
    assert _weight_bytes(q_bf16) == 512 * 512 * 2


def test_sm_count_96_threshold_and_1mib_boundary():
    sm95 = DeviceIdentity("nvidia", (12, 0), 95, "SM95 Test")
    sm96 = DeviceIdentity("nvidia", (12, 0), 96, "SM96 Test")
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")

    q_dram = replace(
        query(),
        max_rows=8,
        in_features=10240,
        out_features=336,
        autotune_effort="default",
    )
    tc_splits_95 = {
        c.split_k for _, c in TUNING.choices(q_dram, sm95) if c.backend == "tc"
    }
    tc_splits_96 = {
        c.split_k for _, c in TUNING.choices(q_dram, sm96) if c.backend == "tc"
    }
    tc_splits_gb10 = {
        c.split_k for _, c in TUNING.choices(q_dram, gb10) if c.backend == "tc"
    }
    assert 2 in tc_splits_95
    assert 2 in tc_splits_gb10
    assert tc_splits_96 and all(21 * sk >= 96 for sk in tc_splits_96 if sk > 1)
    assert 1 in tc_splits_96
    assert TUNING.default_config(q_dram, sm96) == GemvConfig(backend="tc", split_k=5)

    # 1 MiB boundary: 512 * 896 * 2 = 917,504 B (< 1 MiB) vs 512 * 1024 * 2 = 1 MiB.
    q_below_1mib = replace(
        query(),
        max_rows=8,
        in_features=896,
        out_features=512,
        autotune_effort="default",
    )
    q_at_1mib = replace(q_below_1mib, in_features=1024)
    below_splits = {
        c.split_k for _, c in TUNING.choices(q_below_1mib, sm96) if c.backend == "tc"
    }
    at_splits = {
        c.split_k for _, c in TUNING.choices(q_at_1mib, sm96) if c.backend == "tc"
    }
    assert {1, 2} <= below_splits
    assert 1 in at_splits
    assert 2 not in at_splits
    assert any(32 * sk >= 96 for sk in at_splits if sk > 1)


def test_dram_split_k_floor_exempts_split_k_1_and_preserves_simt():
    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    pro6000 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")

    for device in (pro5000, pro6000):
        for n, k, expect_sk1, expect_pruned_sk2 in (
            (336, 10240, True, True),
            (512, 2560, True, True),
            (384, 5120, True, True),
            (384, 5760, False, True),
            (1024, 512, True, False),
            (752, 2560, True, True),
        ):
            n_blocks = (n + 15) // 16
            for rows in (6, 8, 12, 16):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=k,
                    out_features=n,
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, device)
                selected = {c for _, c in TUNING.choices(q, device)}
                off_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="off"), device
                    )
                }
                audit_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="audit"), device
                    )
                }
                assert default in selected
                assert off_selected == {default}
                assert selected <= audit_selected

                tc_splits = {c.split_k for c in selected if c.backend == "tc"}
                audit_tc_splits = {
                    c.split_k for c in audit_selected if c.backend == "tc"
                }
                assert (1 in tc_splits) is expect_sk1
                assert all(n_blocks * sk >= 96 for sk in tc_splits if sk > 1)
                if expect_pruned_sk2:
                    assert 2 not in tc_splits
                    assert 2 in audit_tc_splits

                # SIMT configs remain unpruned (beats TC on 384x5120 M=6,8).
                simt_rows = {c.rows_per_tile for c in selected if c.backend == "simt"}
                assert {1, 2, 4, 8} <= simt_rows


def test_low_sm_and_none_default_membership_across_tc_pruned_regime():
    from b12x.gemm.bf16_gemv._tuning import _tc_eligible, _torch_eligible

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")
    sm95 = DeviceIdentity("nvidia", (12, 0), 95, "SM95 Test")
    devices = (
        None,
        DetectedDevice(None, None),
        DetectedDevice(0, gb10),
        SimpleNamespace(),
        SimpleNamespace(compute_capability=(12, 0)),
        SimpleNamespace(sm_count=48),
        SimpleNamespace(identity=SimpleNamespace(sm_count=48)),
        gb10,
        rtx5080,
        sm95,
    )
    shapes = (
        # N <= 496 (n_blocks < 32) with 1 not in tc_splits (including real MoE routers)
        (32, 5120),
        (336, 10240),
        (384, 5120),
        (496, 4096),
        # N <= 496 with K=32 (chunks=1 -> fallback tc_splits == (1,))
        (384, 32),
        # 497 <= N <= 4096 (n_blocks >= 32, 1 in tc_splits -> tc_splits[0] == 1)
        (497, 4096),
        (512, 2048),
        (512, 2560),
        (1024, 512),
        (4096, 2560),
        # N > 4096 (outside torch-pruned band)
        (4097, 2560),
        (8192, 5120),
    )

    for device in devices:
        for n, k in shapes:
            for rows in (1, 8, 9, 12, 16, 17, 256):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=k,
                    out_features=n,
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, device)
                TUNING.validate_config(q, default, device)
                space = TUNING.parameter_space(q, device)
                space.validate(TUNING.config_payload(default))
                selected = {c for _, c in TUNING.choices(q, device)}
                off_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="off"), device
                    )
                }
                audit_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="audit"), device
                    )
                }
                assert default in selected
                assert off_selected == {default}
                assert selected <= audit_selected

                torch_pruned = (
                    _tc_eligible(q)
                    and rows <= 16
                    and n <= 4096
                    and not _sm121_medium_m_torch_preferred(
                        q,
                        _device_compute_capability(device) == (12, 1),
                        _weight_bytes(q),
                    )
                )
                if torch_pruned:
                    assert GemvConfig(backend="torch") not in selected
                    if _torch_eligible(q):
                        assert GemvConfig(backend="torch") in audit_selected
                    if rows > 8:
                        tc_splits = _tc_split_k_candidates(q, device)
                        assert default == GemvConfig(backend="tc", split_k=tc_splits[0])
                elif rows > 8 and _torch_eligible(q):
                    is_sm121 = _device_compute_capability(device) == (12, 1)
                    sm121_narrow_router = (
                        is_sm121
                        and _tc_eligible(q)
                        and 32 <= n <= 256
                        and k >= 2048
                        and (n >= 128 or k >= 4096)
                        and 17 <= rows <= 48
                    )
                    sm121_wide_m9_16_tc = (
                        is_sm121
                        and _tc_eligible(q)
                        and 9 <= rows <= 16
                        and 1024 <= n <= 8192
                        and 1024 <= k <= 5120
                        and (n < 2048 or k % 128 == 0)
                    )
                    sm121_dense_prefill = (
                        is_sm121
                        and k >= 1024
                        and k % 64 == 0
                        and (
                            (
                                _weight_bytes(q) >= (32 << 20)
                                and n >= 4096
                                and 17 <= rows <= 256
                                and k % 128 == 0
                            )
                            or (
                                (8 << 20) <= _weight_bytes(q) < (32 << 20)
                                and 1024 <= n <= 8192
                                and 17 <= rows <= 192
                            )
                        )
                    )
                    if sm121_narrow_router or sm121_wide_m9_16_tc:
                        assert default.backend == "tc"
                        assert GemvConfig(backend="torch") in selected
                    elif sm121_dense_prefill:
                        assert default.backend == "prefill"
                        assert GemvConfig(backend="torch") in selected
                    else:
                        assert default == GemvConfig(backend="torch")
                    assert default in selected

    # Spot-check exact splits on GB10 and device=None (including N <= 496 where 1 not in tc_splits).
    for device in (gb10, None):
        q_router = replace(
            query(),
            max_rows=12,
            in_features=5120,
            out_features=384,
            autotune_effort="default",
        )
        assert 1 in _tc_split_k_candidates(q_router, device)
        assert 1 not in _tc_split_k_candidates(
            replace(q_router, in_features=5248), device
        )
        assert TUNING.default_config(q_router, device) == GemvConfig(
            backend="tc", split_k=2
        )
        q_k32 = replace(q_router, in_features=32)
        assert _tc_split_k_candidates(q_k32, device) == (1,)
        assert TUNING.default_config(q_k32, device) == GemvConfig(
            backend="tc", split_k=1
        )
        q_wide = replace(q_router, in_features=2560, out_features=512)
        assert TUNING.default_config(q_wide, device) == GemvConfig(
            backend="tc", split_k=1
        )
        # K=5120 routers use TC at M=5..8 on SM121 and keep SIMT for M<=4 / device=None.
        assert TUNING.default_config(replace(q_router, max_rows=4), device) == (
            GemvConfig(backend="simt", rows_per_tile=4, block_threads=128)
        )
        expected_m8 = (
            GemvConfig(backend="tc", split_k=4)
            if device == gb10
            else GemvConfig(backend="simt", rows_per_tile=4, block_threads=128)
        )
        assert (
            TUNING.default_config(replace(q_router, max_rows=8), device) == expected_m8
        )


def test_low_sm_and_none_default_membership_fp32_output_and_unaligned_output():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    stub = SimpleNamespace(compute_capability=(12, 0))
    for device in (gb10, None, stub):
        for output_dtype in ("bfloat16", "float32"):
            for output_aligned in (True, False):
                for n, k in (
                    (336, 10240),
                    (384, 5120),
                    (384, 32),
                    (512, 2560),
                    (4096, 2560),
                ):
                    for rows in (9, 12, 16):
                        q = replace(
                            query(),
                            max_rows=rows,
                            in_features=k,
                            out_features=n,
                            output_dtype=output_dtype,
                            output_aligned=output_aligned,
                            autotune_effort="default",
                        )
                        default = TUNING.default_config(q, device)
                        selected = {c for _, c in TUNING.choices(q, device)}
                        off_selected = {
                            c
                            for _, c in TUNING.choices(
                                replace(q, autotune_effort="off"), device
                            )
                        }
                        sm121_torch = _sm121_medium_m_torch_preferred(
                            q,
                            _device_compute_capability(device) == (12, 1),
                            _weight_bytes(q),
                        )
                        is_sm121 = _device_compute_capability(device) == (12, 1)
                        sm121_wide_split2 = (
                            is_sm121
                            and 2048 <= n <= 8192
                            and 1024 <= k <= 5120
                            and k % 128 == 0
                        )
                        if sm121_torch:
                            assert GemvConfig(backend="torch") in selected
                            if sm121_wide_split2:
                                assert default == GemvConfig(backend="tc", split_k=2)
                            elif 1024 <= n < 2048 and 1024 <= k <= 5120:
                                assert default == GemvConfig(backend="tc", split_k=1)
                            else:
                                assert default == GemvConfig(backend="torch")
                        else:
                            assert default.backend == "tc"
                            expected_sk = (
                                2
                                if sm121_wide_split2
                                else _tc_split_k_candidates(q, device)[0]
                            )
                            assert default == GemvConfig(
                                backend="tc",
                                split_k=expected_sk,
                            )
                            assert GemvConfig(backend="torch") not in selected
                        assert default in selected
                        assert off_selected == {default}


@pytest.mark.parametrize(
    "changes",
    [
        {"in_features": 16, "out_features": 1024, "bias_dtype": "bfloat16"},
        {"in_features": 16, "out_features": 1024, "bias_dtype": "float32"},
        {"in_features": 65, "bias_dtype": "bfloat16"},
        {"in_features": 65, "bias_dtype": "float32"},
        {"output_contiguous": False},
        {"source_contiguous": False},
        {"weight_contiguous": False},
        {"weight_dtype": "float32"},
    ],
)
def test_non_tc_eligible_default_membership_at_mid_rows(changes):
    from b12x.gemm.bf16_gemv._tuning import _tc_eligible, _torch_eligible

    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    pro5000 = DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell")
    stub = SimpleNamespace(compute_capability=(12, 0))
    for device in (gb10, pro5000, None, stub):
        for n, k in ((384, 5120), (512, 2560), (4096, 2560)):
            q = replace(
                replace(
                    query(),
                    max_rows=12,
                    in_features=k,
                    out_features=n,
                    autotune_effort="default",
                ),
                **changes,
            )
            assert not _tc_eligible(q)
            default = TUNING.default_config(q, device)
            TUNING.validate_config(q, default, device)
            space = TUNING.parameter_space(q, device)
            space.validate(TUNING.config_payload(default))
            selected = {c for _, c in TUNING.choices(q, device)}
            off_selected = {
                c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
            }
            assert default.backend != "tc"
            assert default in selected
            assert off_selected == {default}
            if _torch_eligible(q):
                assert default == GemvConfig(backend="torch")
                assert GemvConfig(backend="torch") in selected


def test_hyperconnection_gate_non_sm12x_default_stays_in_space():
    from b12x.gemm.hyperconnection_gate._tuning import (
        TUNING as GATE_TUNING,
        Query as GateQuery,
    )
    from b12x.preparation._efficiency import autotune_effort

    with autotune_effort("default"):
        for device in (
            DeviceIdentity("nvidia", (8, 0), 80, "A100-80"),
            SimpleNamespace(compute_capability=(10, 3)),
        ):
            for rows in (9, 12, 16):
                for hidden, streams, rank in (
                    (64, 1, 32),
                    (384, 1, 320),
                    (512, 2, 320),
                ):
                    q = GateQuery(
                        max_rows=rows,
                        hidden_size=hidden,
                        streams=streams,
                        rank=rank,
                    )
                    default = GATE_TUNING.default_config(q, device)
                    GATE_TUNING.validate_config(q, default, device)
                    space = GATE_TUNING.parameter_space(q, device)
                    space.validate(GATE_TUNING.config_payload(default))
                    selected = {c for _, c in GATE_TUNING.choices(q, device)}
                    assert default.implementation == "tc"
                    assert default in selected
                    assert all(c.implementation != "torch" for c in selected)


def test_small_sm_tc_split_k_allows_3x_sm_min_128_ctas():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
    sm120_110 = DeviceIdentity("nvidia", (12, 0), 110, "RTX-PRO-5000")

    # Shared-expert gate_up shape (N=512 -> 32 n_blocks, K=2048 -> 32 chunks):
    # split_k=4 yields 128 CTAs (within max(128, 3 * 48) = 144), while split_k=8
    # yields 256 CTAs (still pruned on <=64-SM GPUs).
    base_q = replace(
        query(),
        max_rows=1,
        out_features=512,
        in_features=2048,
        autotune_effort="default",
    )
    gb10_splits = _tc_split_k_candidates(base_q, gb10)
    assert 4 in gb10_splits
    assert 8 not in gb10_splits
    # Large-SM devices (>64 SMs) remain unchanged (max_ctas=1024 -> sk=8 included).
    assert 8 in _tc_split_k_candidates(base_q, sm120_110)

    for max_rows in (1, 8, 12, 16):
        q = replace(base_q, max_rows=max_rows)
        default = TUNING.default_config(q, gb10)
        TUNING.validate_config(q, default, gb10)
        space = TUNING.parameter_space(q, gb10)
        space.validate(TUNING.config_payload(default))
        selected = {c for _, c in TUNING.choices(q, gb10)}
        assert default in selected
        assert GemvConfig(backend="tc", split_k=4) in selected


@pytest.mark.parametrize("bias_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_tensor_core_accepts_bias_on_cpu(bias_dtype, output_dtype):
    q = replace(
        query(),
        max_rows=8,
        in_features=1024,
        out_features=256,
        bias_dtype=bias_dtype,
        output_dtype=output_dtype,
    )
    for sk in _tc_split_k_candidates(q):
        cfg = GemvConfig(backend="tc", split_k=sk)
        TUNING.validate_config(q, cfg, None)
        assert cfg in choices(q)
    with pytest.raises(ValueError, match="split_k"):
        TUNING.validate_config(q, GemvConfig(backend="tc", split_k=True), None)


def test_tensor_core_accepts_small_k16_n64_on_cpu():
    q = replace(
        query(),
        max_rows=32,
        in_features=16,
        out_features=1024,
        output_dtype="bfloat16",
        bias_dtype=None,
    )
    cfg = GemvConfig(backend="tc", split_k=1)
    TUNING.validate_config(q, cfg, None)
    assert cfg in choices(q)

    with pytest.raises(ValueError, match="split_k"):
        TUNING.validate_config(q, GemvConfig(backend="tc", split_k=True), None)
    with pytest.raises(ValueError, match="split_k"):
        TUNING.validate_config(q, GemvConfig(backend="tc", split_k=2), None)

    bad_n = replace(q, out_features=32)
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(bad_n, cfg, None)
    assert cfg not in choices(bad_n)

    bad_bias = replace(q, bias_dtype="bfloat16")
    with pytest.raises(ValueError, match="ineligible"):
        TUNING.validate_config(bad_bias, cfg, None)
    assert cfg not in choices(bad_bias)


def test_biased_tc_default_membership_across_devices():
    devices = (
        None,
        DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
        SimpleNamespace(compute_capability=(10, 3)),
        DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300"),
        DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell"),
        DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell"),
    )
    for device in devices:
        for bias_dtype in ("bfloat16", "float32"):
            for output_dtype in ("bfloat16", "float32"):
                for n, k in ((384, 5120), (512, 2560), (4096, 2560)):
                    for rows in (1, 8, 9, 12, 16, 17):
                        q = replace(
                            query(),
                            max_rows=rows,
                            in_features=k,
                            out_features=n,
                            bias_dtype=bias_dtype,
                            output_dtype=output_dtype,
                            autotune_effort="default",
                        )
                        default = TUNING.default_config(q, device)
                        TUNING.validate_config(q, default, device)
                        space = TUNING.parameter_space(q, device)
                        space.validate(TUNING.config_payload(default))
                        selected = {c for _, c in TUNING.choices(q, device)}
                        off_selected = {
                            c
                            for _, c in TUNING.choices(
                                replace(q, autotune_effort="off"), device
                            )
                        }
                        audit_selected = {
                            c
                            for _, c in TUNING.choices(
                                replace(q, autotune_effort="audit"), device
                            )
                        }
                        assert default in selected
                        assert off_selected == {default}
                        assert selected <= audit_selected
                        sm121_torch = _sm121_medium_m_torch_preferred(
                            q,
                            _device_compute_capability(device) == (12, 1),
                            _weight_bytes(q),
                        )
                        if rows <= 16 and not sm121_torch:
                            assert GemvConfig(backend="torch") not in selected
                        if 9 <= rows <= 16:
                            if sm121_torch and k > 5120:
                                assert default.backend == "torch"
                            else:
                                assert default.backend == "tc"


def test_small_k16_default_membership_across_devices():
    devices = (
        None,
        DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
        SimpleNamespace(compute_capability=(10, 3)),
        DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300"),
        DeviceIdentity("nvidia", (12, 0), 110, "RTX PRO 5000 Blackwell"),
        DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell"),
    )
    for device in devices:
        for n in (64, 512, 1024, 4096, 8192):
            for rows in (1, 8, 9, 12, 16, 32):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=16,
                    out_features=n,
                    output_dtype="bfloat16",
                    bias_dtype=None,
                    autotune_effort="default",
                )
                assert _tc_split_k_candidates(q, device) == (1,)
                default = TUNING.default_config(q, device)
                TUNING.validate_config(q, default, device)
                space = TUNING.parameter_space(q, device)
                space.validate(TUNING.config_payload(default))
                selected = {c for _, c in TUNING.choices(q, device)}
                off_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="off"), device
                    )
                }
                audit_selected = {
                    c
                    for _, c in TUNING.choices(
                        replace(q, autotune_effort="audit"), device
                    )
                }
                assert default in selected
                assert off_selected == {default}
                assert selected <= audit_selected
                assert GemvConfig(backend="tc", split_k=1) in selected
                if rows <= 16 and n <= 4096:
                    assert GemvConfig(backend="torch") not in selected
                if 9 <= rows <= 16 and n <= 4096:
                    assert default == GemvConfig(backend="tc", split_k=1)


def test_wide_lm_head_and_small_n_exclude_cublaslt():
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    sm121 = DeviceIdentity("nvidia", (12, 1), 48, "DGX Spark GB10")
    for rows, expected_tile in (
        (17, (48, 64, 128, 3, 2)),
        (48, (48, 64, 128, 3, 2)),
        (49, (64, 64, 128, 4, 2)),
        (64, (64, 64, 128, 4, 2)),
    ):
        q = replace(
            query(),
            max_rows=rows,
            in_features=5120,
            out_features=43136,
            autotune_effort="default",
        )
        default = TUNING.default_config(q, sm120)
        assert default == GemvConfig(backend="prefill", prefill_tile=expected_tile)
        TUNING.validate_config(q, default, sm120)
        selected = {c for _, c in TUNING.choices(q, sm120)}
        audit_selected = {
            c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), sm120)
        }
        assert default in selected
        assert GemvConfig(backend="torch") not in selected
        assert GemvConfig(backend="torch") in audit_selected
        # Low-SM SM121 keeps torch unpruned.
        sm121_selected = {c for _, c in TUNING.choices(q, sm121)}
        assert GemvConfig(backend="torch") in sm121_selected

    # Small-N shapes with M > 16 prune cuBLASLt on SM120 >=128 SMs (where single-launch
    # TC-GEMV up to M=64 wins in cold DRAM) while keeping torch in audit and on SM121.
    for rows in (17, 24, 32):
        q_small = replace(
            query(),
            max_rows=rows,
            in_features=5120,
            out_features=384,
            autotune_effort="default",
        )
        assert GemvConfig(backend="torch") not in {
            c for _, c in TUNING.choices(q_small, sm120)
        }
        assert GemvConfig(backend="torch") in {
            c
            for _, c in TUNING.choices(replace(q_small, autotune_effort="audit"), sm120)
        }
        assert GemvConfig(backend="torch") in {
            c for _, c in TUNING.choices(q_small, sm121)
        }


def test_draft_lm_nvfp4_wide_n_policy_and_mhc_knobs(monkeypatch):
    import inspect

    from b12x._lib.dense_gemm.policy import _select_default_mma_tiler_mn
    from b12x.norm.mhc._split_lagged import (
        _compile_cluster_post_y_norm,
        compile_cluster_post_y_norm,
        mhc_post_ynorm_cluster2_max_m,
        mhc_post_ynorm_cluster4_max_m,
        mhc_ro_m8_k_steps,
        readonly_fn_m8_grid_ctas,
        split_lagged_cluster_size,
    )

    # N=43136 on 188-SM keeps (64, 128) across m=48..128 to avoid the M=64->80 cliff;
    # very wide N=65536 keeps (64, 64) for m <= 64.
    for m in (48, 60, 64, 80, 128):
        assert _select_default_mma_tiler_mn(m, 43136, 188, is_mxfp8=False) == (64, 128)
    for m in (48, 64):
        assert _select_default_mma_tiler_mn(m, 65536, 188, is_mxfp8=False) == (64, 64)

    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", raising=False)
    monkeypatch.delenv("B12X_MHC_RO_M8_K_STEPS", raising=False)
    assert split_lagged_cluster_size(41, sm_count=188) == 4
    assert split_lagged_cluster_size(42, sm_count=188) == 2
    assert split_lagged_cluster_size(64, sm_count=188) == 2
    assert split_lagged_cluster_size(65, sm_count=188) == 1
    assert split_lagged_cluster_size(5, sm_count=48) == 8
    assert split_lagged_cluster_size(6, sm_count=48) == 4
    assert split_lagged_cluster_size(10, sm_count=48) == 4
    assert split_lagged_cluster_size(16, sm_count=48) == 2
    assert split_lagged_cluster_size(22, sm_count=48) == 1
    assert mhc_ro_m8_k_steps(5120) == 2
    assert readonly_fn_m8_grid_ctas(5120, 188) == 80
    assert readonly_fn_m8_grid_ctas(5120, 48) == 40

    monkeypatch.setenv("B12X_MHC_RO_M8_K_STEPS", "1")
    assert readonly_fn_m8_grid_ctas(5120, 188) == 160
    monkeypatch.setenv("B12X_MHC_RO_M8_K_STEPS", "4")
    assert readonly_fn_m8_grid_ctas(5120, 188) == 40

    # Fail-fast env validation on malformed mHC knobs.
    for bad in ("3", "0", "-1", "abc"):
        monkeypatch.setenv("B12X_MHC_RO_M8_K_STEPS", bad)
        with pytest.raises(ValueError, match="B12X_MHC_RO_M8_K_STEPS"):
            mhc_ro_m8_k_steps(5120)
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER4_MAX_M", "-5")
    with pytest.raises(ValueError, match="B12X_MHC_POST_YNORM_CLUSTER4_MAX_M"):
        mhc_post_ynorm_cluster4_max_m()
    monkeypatch.setenv("B12X_MHC_POST_YNORM_CLUSTER2_MAX_M", "nope")
    with pytest.raises(ValueError, match="B12X_MHC_POST_YNORM_CLUSTER2_MAX_M"):
        mhc_post_ynorm_cluster2_max_m()

    # Hot-path run() inside _compile_cluster_post_y_norm must not read os.environ.
    src = inspect.getsource(_compile_cluster_post_y_norm)
    run_body = src.split("def run(", maxsplit=1)[1]
    assert "os.environ" not in run_body
    assert "mhc_post_ynorm_cluster" not in run_body
    assert "split_lagged_cluster_size(" not in run_body.replace(
        "_select_split_lagged_cluster_size(", ""
    )


def test_sm121_small_and_medium_n_decode_defaults():
    gb10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
    rtx_pro = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    rtx_5080 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")

    # Tiny-N shared-expert gate [1, 2048] uses rows_per_tile=1 on SM121 for M=1..8
    # to launch M parallel CTAs instead of serializing M rows on one SM.
    for rows in (1, 4, 6, 8):
        q_gate = replace(
            query(),
            max_rows=rows,
            in_features=2048,
            out_features=1,
            autotune_effort="default",
        )
        cfg_gb10 = TUNING.default_config(q_gate, gb10)
        assert cfg_gb10 == GemvConfig(
            backend="simt", rows_per_tile=1, block_threads=128
        )
        assert TUNING.default_config(q_gate, rtx_pro) == GemvConfig(
            backend="tc", split_k=1
        )
        assert TUNING.default_config(q_gate, rtx_5080) == GemvConfig(
            backend="simt", rows_per_tile=8, block_threads=128
        )
        assert TUNING.default_config(q_gate, None) == GemvConfig(
            backend="simt", rows_per_tile=8, block_threads=128
        )

    # Small-N projections (e.g. Qwen4 in_proj_ba [64, 2048]) use rows_per_tile=1 at M<=2
    # and TC split-K=4 at M=4..8 on SM121, while SM120 <96-SM and device=None stay unchanged.
    q_ba_m1 = replace(
        query(),
        max_rows=1,
        in_features=2048,
        out_features=64,
        autotune_effort="default",
    )
    assert TUNING.default_config(q_ba_m1, gb10) == GemvConfig(
        backend="simt", rows_per_tile=1, block_threads=128
    )
    assert TUNING.default_config(q_ba_m1, rtx_5080) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )
    assert TUNING.default_config(q_ba_m1, None) == GemvConfig(
        backend="simt", rows_per_tile=8, block_threads=128
    )

    for rows in (4, 6, 8):
        q_ba = replace(
            query(),
            max_rows=rows,
            in_features=2048,
            out_features=64,
            autotune_effort="default",
        )
        assert TUNING.default_config(q_ba, gb10) == GemvConfig(backend="tc", split_k=4)
        assert TUNING.default_config(q_ba, rtx_5080) == GemvConfig(
            backend="simt", rows_per_tile=8, block_threads=128
        )

    # Medium-N projections at M=6..8 use TC on SM121 (e.g. shared_expert.down [2048, 512]).
    for n, k, expected_sk in ((2048, 512, 1), (1024, 2048, 2), (256, 2048, 4)):
        q_med = replace(
            query(),
            max_rows=6,
            in_features=k,
            out_features=n,
            autotune_effort="default",
        )
        assert TUNING.default_config(q_med, gb10) == GemvConfig(
            backend="tc", split_k=expected_sk
        )
        assert TUNING.default_config(q_med, rtx_5080) == GemvConfig(
            backend="simt", rows_per_tile=8, block_threads=128
        )

    # K=5120 routers keep SIMT for M<=4 and use TC at M=5..8 on SM121 (SM120 keeps SIMT).
    for router_n in (32, 384, 512):
        q_router_small = replace(
            query(),
            max_rows=4,
            in_features=5120,
            out_features=router_n,
            autotune_effort="default",
        )
        assert TUNING.default_config(q_router_small, gb10).backend == "simt"
        q_router_mid = replace(q_router_small, max_rows=6)
        assert TUNING.default_config(q_router_mid, gb10).backend == "tc"
        assert TUNING.default_config(q_router_mid, rtx_5080).backend == "simt"

    # Full SM121 boundary sweep: default is valid, inside choices, and sole off-effort choice.
    for n in (1, 16, 17, 32, 48, 64, 128, 129, 256, 512, 1024, 2048, 4096):
        for k in (32, 512, 1024, 2048, 4096, 5120):
            for rows in range(1, 9):
                q = replace(
                    query(),
                    max_rows=rows,
                    in_features=k,
                    out_features=n,
                    autotune_effort="default",
                )
                default = TUNING.default_config(q, gb10)
                TUNING.validate_config(q, default, gb10)
                choices = {c for _, c in TUNING.choices(q, gb10)}
                off_choices = {
                    c
                    for _, c in TUNING.choices(replace(q, autotune_effort="off"), gb10)
                }
                assert default in choices
                assert off_choices == {default}


@pytest.mark.parametrize("k,n", [(1536, 8192), (4096, 12288), (4096, 12448)])
@pytest.mark.parametrize("rows", [4, 5, 8, 16])
def test_small_m_l2_resident_projections_exclude_hot_l2_torch(k, n, rows):
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    q = replace(query(), max_rows=rows, in_features=k, out_features=n)
    default_choices = {c for _, c in TUNING.choices(q, sm120)}
    assert GemvConfig(backend="torch") not in default_choices
    assert GemvConfig(backend="tc", split_k=1) in default_choices
    audit_choices = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), sm120)
    }
    assert GemvConfig(backend="torch") in audit_choices


def test_vocab_and_large_m_keep_torch_eligible():
    sm120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
    vocab_q = replace(query(), max_rows=8, in_features=4096, out_features=77440)
    assert GemvConfig(backend="torch") in {c for _, c in TUNING.choices(vocab_q, sm120)}
    large_m_q = replace(query(), max_rows=20, in_features=4096, out_features=12448)
    assert GemvConfig(backend="torch") in {
        c for _, c in TUNING.choices(large_m_q, sm120)
    }


@pytest.mark.parametrize(
    "device",
    [
        DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000"),
        DeviceIdentity("nvidia", (12, 0), 200, "Synthetic 200-SM"),
        DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
        DeviceIdentity("nvidia", (12, 1), 64, "Synthetic 64-SM SM121"),
        DeviceIdentity("nvidia", (12, 1), 110, "Synthetic 110-SM SM121"),
        SimpleNamespace(compute_capability=(12, 1)),
        None,
    ],
)
@pytest.mark.parametrize(
    "k,n",
    [
        (1024, 1536),
        (2048, 2048),
        (1536, 8192),
        (4096, 12288),
        (4096, 12448),
        (4096, 1536),
        (4096, 4096),
        (4096, 77440),
        (320, 640),
    ],
)
@pytest.mark.parametrize("rows", [4, 5, 6, 7, 8, 9, 12, 16])
def test_multi_device_default_membership_across_l2_and_n_blocks_guards(
    device, k, n, rows
):
    from b12x.gemm.bf16_gemv._tuning import (
        _device_compute_capability,
        _device_sm_count,
        _sm121_medium_m_torch_preferred,
        _tc_eligible,
        _torch_eligible,
        _weight_bytes,
    )

    q = replace(
        query(),
        max_rows=rows,
        in_features=k,
        out_features=n,
        autotune_effort="default",
    )
    default = TUNING.default_config(q, device)
    TUNING.validate_config(q, default, device)
    space = TUNING.parameter_space(q, device)
    space.validate(TUNING.config_payload(default))
    selected = {c for _, c in TUNING.choices(q, device)}
    off_selected = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="off"), device)
    }
    audit_selected = {
        c for _, c in TUNING.choices(replace(q, autotune_effort="audit"), device)
    }
    assert default in selected
    assert off_selected == {default}
    assert selected <= audit_selected

    n_blocks = (n + 15) // 16
    from b12x.gemm.bf16_gemv._tuning import (
        _sm121_medium_m_wide_tc_split2_searchable,
        _sm121_wide_lm_tc_split2,
    )

    sm121_dev = _device_compute_capability(device) == (12, 1)
    sm121_wide_split2 = _sm121_medium_m_wide_tc_split2_searchable(
        q, sm121_dev
    ) or _sm121_wide_lm_tc_split2(q, sm121_dev)
    if n_blocks >= 96:
        allowed_splits = {1, 2} if sm121_wide_split2 else {1}
        assert all(c.split_k in allowed_splits for c in selected if c.backend == "tc")
    sm_count = _device_sm_count(device)
    sm121 = _device_compute_capability(device) == (12, 1)
    weight_bytes = _weight_bytes(q)
    small_m_tc_bounds = (
        weight_bytes <= (128 << 20)
        if (sm_count is not None and sm_count >= 128)
        else n <= 4096
    )
    torch_excluded = (
        _tc_eligible(q)
        and small_m_tc_bounds
        and not _sm121_medium_m_torch_preferred(q, sm121, weight_bytes)
    )
    if torch_excluded:
        assert GemvConfig(backend="torch") not in selected
        if _torch_eligible(q):
            assert GemvConfig(backend="torch") in audit_selected
    elif _torch_eligible(q):
        assert GemvConfig(backend="torch") in selected
