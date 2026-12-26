"""CPU contract and SM121 GPU tests for tunable mHC .cs/.wb store policy and SM-relative k_splits."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.compile_plan import program_keys
from b12x._lib.utils import device as device_utils
from b12x._lib.utils.device import limit_active_sm_count
from b12x.norm import mhc
from b12x.norm.mhc import _impl, _preparation, _tuning
from b12x.norm.mhc._tuning import MhcConfig, MhcQuery, TUNING
from b12x.preparation import (
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation.types import require_prepared
from b12x.testing.mhc import make_inputs, post_reference, pre_reference

from ..conftest import require_b12x
from ._mhc import bind, declaration, prepare
from .test_mhc_lagged import _lagged_reference

_SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
_SM121_44 = DeviceIdentity("nvidia", (12, 1), 44, "NVIDIA GB10")
_SM121_40 = DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10")
_SM120 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000")
_SM103 = DeviceIdentity("nvidia", (10, 3), 148, "synthetic SM103")
_SM89 = DeviceIdentity("nvidia", (8, 9), 128, "RTX 4090")


def _query(
    *,
    tokens: int = 1024,
    hidden: int = 5120,
    operation: str = "post_pre",
    lagged_mix: bool = True,
    has_norm_weight: bool = True,
    effort: str = "default",
    pin: bool | None = None,
) -> MhcQuery:
    controls: dict[str, str] = {"B12X_AUTOTUNE_EFFORT": effort}
    if pin is not None:
        controls["B12X_MHC_PREFILL_TF32_MMA"] = str(int(pin))
    return MhcQuery(
        dtype="bfloat16",
        max_tokens=tokens,
        hidden_size=hidden,
        split_k=hidden // 64,
        operation=operation,
        has_norm_weight=has_norm_weight,
        expanded_residual=operation == "pre",
        lagged_mix=lagged_mix,
        rms_eps=1e-20,
        norm_eps=1e-20,
        smem_limit=100 << 10,
        controls=FrozenMapping(controls),
    )


def _assignment(config: MhcConfig) -> dict[str, object]:
    values = {k: v for k, v in config.to_dict().items() if k != "projection_tile_m"}
    values["fused_tile_m"] = (
        config.projection_tile_m if config.backend == "tf32_fused" else 16
    )
    values["fused_k_splits"] = (
        config.projection_k_splits if config.backend == "tf32_fused" else 16
    )
    values["gram_proj_tile_m"] = (
        config.projection_tile_m if config.backend == "tf32_gram_proj" else 16
    )
    values["gram_proj_k_splits"] = (
        config.projection_k_splits if config.backend == "tf32_gram_proj" else 1
    )
    for knob in TUNING.knobs:
        if not knob.active(values):
            values[knob.name] = knob.otherwise
    return values


def _require_sm121() -> torch.device:
    device = require_b12x()
    if torch.cuda.get_device_capability(device) != (12, 1):
        pytest.skip("SM121-only GPU test")
    return device


def test_default_config_and_effort_off_unchanged_across_architectures_cpu() -> None:
    """effort=off default_config stays identical across SM121 (48/44/40 SMs), SM120, SM103, SM89, and None."""
    for dev in (_SM121_48, _SM121_44, _SM121_40):
        fake_dev = SimpleNamespace(identity=dev)
        for hidden in (4096, 5120, 7168):
            for tokens in (
                1,
                7,
                8,
                64,
                128,
                256,
                384,
                512,
                640,
                768,
                1024,
                1536,
                2048,
                3072,
            ):
                for lagged in (False, True):
                    q = _query(
                        tokens=tokens, hidden=hidden, lagged_mix=lagged, effort="off"
                    )
                    cfg = TUNING.default_config(q, dev)
                    conf = TUNING.configure(q, device=dev)
                    [(choice, yielded)] = list(TUNING.iterate(conf))
                    assert yielded == cfg
                    assert TUNING.lower(q, dev, choice) == cfg
                    if cfg.backend == "tf32_fused":
                        # Auto sentinel (-1) keeps #645 24 MiB threshold unchanged on effort=off.
                        assert cfg.fused_res_cs_store == -1
                        native = _preparation._lower_native(q, cfg, fake_dev)
                        res_bytes = tokens * 4 * hidden * 2
                        is_decode = cfg.projection_k_splits == (hidden // 32)
                        assert native.fused_res_cs_store is (
                            True if is_decode else res_bytes > (24 << 20)
                        )

    # Non-SM121 devices preserve both default_config and default-effort choices verbatim.
    for dev in (_SM120, _SM103, _SM89, None):
        fake_dev = SimpleNamespace(identity=dev)
        for hidden in (4096, 5120, 7168):
            for tokens in (64, 256, 512, 1024, 2048, 3072):
                q = _query(
                    tokens=tokens, hidden=hidden, lagged_mix=True, effort="default"
                )
                cfg = TUNING.default_config(q, dev)
                res_bytes = tokens * 4 * hidden * 2
                if cfg.backend == "tf32_fused":
                    expected_cs = (
                        0 if (tokens >= 1024 and res_bytes <= (96 << 20)) else -1
                    )
                    assert cfg.fused_res_cs_store == expected_cs
                    native = _preparation._lower_native(q, cfg, fake_dev)
                    is_decode = cfg.projection_k_splits == (hidden // 32)
                    assert native.fused_res_cs_store is (
                        True if is_decode else res_bytes > (96 << 20)
                    )
                fused_choices = [
                    c for _, c in TUNING.choices(q, dev) if c.backend == "tf32_fused"
                ]
                assert fused_choices
                if tokens >= 1024 and res_bytes <= (96 << 20):
                    assert {c.fused_res_cs_store for c in fused_choices} == {0, 1}
                else:
                    assert {c.fused_res_cs_store for c in fused_choices} == {-1}


def test_parameter_space_full_legal_domain_and_audit_reachability_cpu() -> None:
    """ParameterSpace.values exposes the full legal domain; audit lifts default-effort pruning."""
    for dev in (_SM121_48, _SM121_40, _SM120, _SM103, None):
        for hidden in (4096, 5120, 7168):
            total_steps = hidden // 32
            legal_splits = set(_tuning._fused_k_splits_legal_values(total_steps))
            assert legal_splits == {
                ks
                for ks in range(1, total_steps + 1)
                if total_steps % ks == 0
                or (total_steps % 4 == 0 and ks <= total_steps // 4)
            }
            for tokens in (64, 512, 1024, 2048):
                q_def = _query(tokens=tokens, hidden=hidden, effort="default")
                q_aud = _query(tokens=tokens, hidden=hidden, effort="audit")
                space_def = TUNING.parameter_space(q_def, dev)
                space_aud = TUNING.parameter_space(q_aud, dev)
                knobs = {k.name: set(k.values) for k in space_aud.knobs}
                assert knobs["fused_tile_m"] == {16, 32, 64}
                assert knobs["fused_k_splits"] == legal_splits
                assert knobs["fused_res_cs_store"] == {-1, 0, 1}

                # Audit reaches non-uniform k_splits (e.g. 3, 6, 11), every tile_m, and (-1, 0, 1).
                for tm in (16, 32, 64):
                    for ks in (1, 3, 6, 11, 15, total_steps):
                        for cs in (-1, 0, 1):
                            cfg = _tuning._fused_config(
                                q_aud,
                                tile_m=tm,
                                k_splits=ks,
                                res_cs_store=cs,
                                device=dev,
                            )
                            TUNING.validate_config(q_aud, cfg, dev)
                            space_aud.validate(_assignment(cfg))

                # Default prunes tile_m=16 at M=1024 via efficiency predicates (audit lifts it).
                if tokens >= 1024 and (
                    dev is None
                    or dev.sm_count >= 128
                    or dev.compute_capability == (12, 1)
                ):
                    pruned = _tuning._fused_config(
                        q_def, tile_m=16, k_splits=8, res_cs_store=-1, device=dev
                    )
                    with pytest.raises(ValueError, match="efficiency predicates"):
                        space_def.validate(_assignment(pruned))
                    space_aud.validate(_assignment(pruned))


def test_sm121_cs_race_band_and_no_duplicate_default_trials_cpu() -> None:
    """SM121 default effort races exact (.wb, .cs) pairs in [12 MiB, 96 MiB] without duplicates."""
    for dev in (_SM121_48, _SM121_44, _SM121_40):
        fake_dev = SimpleNamespace(identity=dev)
        cases = (
            # (hidden, tokens, expect_race, auto_cs)
            (4096, 256, False, False),  # 8 MiB < 12 MiB
            (4096, 384, True, False),  # 12 MiB (lower bound)
            (
                4096,
                768,
                True,
                False,
            ),  # 24 MiB (exact L2 threshold, auto=.wb, race adds 1)
            (4096, 1024, True, True),  # 32 MiB (auto=.cs, race adds 0)
            (4096, 2048, True, True),  # 64 MiB
            (4096, 3072, True, True),  # 96 MiB (upper bound)
            (4096, 4096, False, True),  # 128 MiB > 96 MiB
            (5120, 256, False, False),  # 10 MiB < 12 MiB
            (5120, 512, True, False),  # 20 MiB (auto=.wb, race adds 1)
            (5120, 640, True, True),  # 25 MiB (auto=.cs, race adds 0)
            (5120, 1024, True, True),  # 40 MiB
            (5120, 2048, True, True),  # 80 MiB
            (5120, 3072, False, True),  # 120 MiB > 96 MiB
            (7168, 128, False, False),  # 7 MiB < 12 MiB
            (7168, 256, True, False),  # 14 MiB
            (7168, 384, True, False),  # 21 MiB
            (7168, 512, True, True),  # 28 MiB
            (7168, 1536, True, True),  # 84 MiB
            (7168, 2048, False, True),  # 112 MiB > 96 MiB
        )
        for hidden, tokens, expect_race, auto_cs in cases:
            total_steps = hidden // 32
            q = _query(tokens=tokens, hidden=hidden, lagged_mix=True, effort="default")
            choices = [c for _, c in TUNING.choices(q, dev)]
            default_cfg = TUNING.default_config(q, dev)
            assert default_cfg in choices

            fused = [c for c in choices if c.backend == "tf32_fused"]
            by_geom: dict[tuple[int, int], list[MhcConfig]] = {}
            for cfg in fused:
                by_geom.setdefault(
                    (cfg.projection_tile_m, cfg.projection_k_splits), []
                ).append(cfg)

            for (tm, ks), group in by_geom.items():
                resolved = [
                    _preparation._lower_native(q, c, fake_dev).fused_res_cs_store
                    for c in group
                ]
                # Never race two configs that lower to the same .cs/.wb specialization.
                assert len(resolved) == len(set(resolved))
                if expect_race and tm == 64 and ks < total_steps:
                    expected_knobs = {-1, 0 if auto_cs else 1}
                    assert {c.fused_res_cs_store for c in group} == expected_knobs
                    assert set(resolved) == {False, True}
                else:
                    assert {c.fused_res_cs_store for c in group} == {-1}

            # Non-lagged never doubles fused_res_cs_store at default effort.
            q_nonlag = _query(
                tokens=tokens, hidden=hidden, lagged_mix=False, effort="default"
            )
            fused_nonlag = [
                c for _, c in TUNING.choices(q_nonlag, dev) if c.backend == "tf32_fused"
            ]
            assert {c.fused_res_cs_store for c in fused_nonlag} == {-1}


def test_audit_equivalence_key_deduplicates_fused_res_cs_store_cpu() -> None:
    """TUNING.equivalence_key removes duplicate .cs/.wb trials under audit while preserving default_cfgs < audit_cfgs."""
    for dev in (_SM121_48, _SM121_40, _SM120, _SM103, None):
        fake_dev = SimpleNamespace(identity=dev)
        for hidden in (4096, 5120):
            total_steps = hidden // 32
            for tokens in (512, 1024, 3072):
                # 1. Lagged: audit keeps one .wb and one .cs per prefill geometry,
                #    one decode (k_splits == total_steps) per tile_m, and strictly
                #    contains default_cfgs.
                q_def = _query(
                    tokens=tokens, hidden=hidden, lagged_mix=True, effort="default"
                )
                q_aud = _query(
                    tokens=tokens, hidden=hidden, lagged_mix=True, effort="audit"
                )
                def_cfgs = {c for _, c in TUNING.choices(q_def, dev)}
                aud_cfgs = {c for _, c in TUNING.choices(q_aud, dev)}
                assert TUNING.default_config(q_def, dev) in def_cfgs
                assert def_cfgs < aud_cfgs

                fused_aud = [c for c in aud_cfgs if c.backend == "tf32_fused"]
                by_geom: dict[tuple[int, int], list[MhcConfig]] = {}
                for cfg in fused_aud:
                    by_geom.setdefault(
                        (cfg.projection_tile_m, cfg.projection_k_splits), []
                    ).append(cfg)
                for (tm, ks), group in by_geom.items():
                    if ks == total_steps:
                        assert len(group) == 1, (
                            f"duplicate decode trial for {dev} tm={tm}"
                        )
                    else:
                        resolved = [
                            _preparation._lower_native(
                                q_aud, c, fake_dev
                            ).fused_res_cs_store
                            for c in group
                        ]
                        assert len(resolved) == 2
                        assert set(resolved) == {False, True}

                # 2. Non-lagged: _FusedPartial ignores res_cs_store, so audit emits
                #    exactly 1 config per (tile_m, k_splits) geometry.
                q_nonlag_def = _query(
                    tokens=tokens, hidden=hidden, lagged_mix=False, effort="default"
                )
                q_nonlag_aud = _query(
                    tokens=tokens, hidden=hidden, lagged_mix=False, effort="audit"
                )
                nonlag_def = {c for _, c in TUNING.choices(q_nonlag_def, dev)}
                nonlag_aud = {c for _, c in TUNING.choices(q_nonlag_aud, dev)}
                assert TUNING.default_config(q_nonlag_def, dev) in nonlag_def
                assert nonlag_def <= nonlag_aud
                by_nonlag_geom: dict[tuple[int, int], list[MhcConfig]] = {}
                for cfg in nonlag_aud:
                    if cfg.backend == "tf32_fused":
                        by_nonlag_geom.setdefault(
                            (cfg.projection_tile_m, cfg.projection_k_splits), []
                        ).append(cfg)
                for group in by_nonlag_geom.values():
                    assert len(group) == 1


def test_sm121_wave_aligned_k_splits_portable_and_monotonic_cpu() -> None:
    """SM-relative wave-aligned k_splits scale cleanly across 40/44/48 SMs and Green Context partitions."""
    sm_counts = (8, 16, 24, 33, 37, 40, 44, 48, 64)
    for hidden in (4096, 5120, 7168):
        total_steps = hidden // 32
        for tokens in (64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072):
            q = _query(tokens=tokens, hidden=hidden, lagged_mix=True, effort="default")
            prev_by_wave: dict[int, int] = {}
            limit = 20 if tokens >= 1024 else total_steps // 4
            m_tiles = (tokens + 63) // 64
            for sms in sm_counts:
                dev = DeviceIdentity("nvidia", (12, 1), sms, f"synthetic SM121-{sms}")
                wave = _tuning._wave_aligned_k_splits(
                    q, sms, min_ks=1, max_ks=limit, min_tokens=1
                )
                for w in (1, 2, 3, 4):
                    ks_w = (w * sms) // m_tiles
                    if 1 <= ks_w <= limit:
                        assert ks_w in wave
                        assert ks_w >= prev_by_wave.get(w, 0)
                        prev_by_wave[w] = ks_w
                choices = [c for _, c in TUNING.choices(q, dev)]
                default_cfg = TUNING.default_config(q, dev)
                assert default_cfg in choices
                TUNING.validate_config(q, default_cfg, dev)
                if tokens >= 1024:
                    assert {c.backend for c in choices} == {"tf32_fused"}
                    assert {c.projection_tile_m for c in choices} == {64}
                    ks_set = {c.projection_k_splits for c in choices}
                    assert max(ks_set) <= 20
                    assert set(wave) <= ks_set

    # Concrete wave-alignment checks for 48, 44, and 40 SMs at H=5120.
    q1024 = _query(tokens=1024, hidden=5120, lagged_mix=True, effort="default")
    q1536 = _query(tokens=1536, hidden=5120, lagged_mix=True, effort="default")
    q2048 = _query(tokens=2048, hidden=5120, lagged_mix=True, effort="default")
    q768 = _query(tokens=768, hidden=5120, lagged_mix=True, effort="default")
    assert {3, 6, 8, 9, 12} <= {
        c.projection_k_splits for _, c in TUNING.choices(q1024, _SM121_48)
    }
    assert {2, 4, 6, 8} <= {
        c.projection_k_splits for _, c in TUNING.choices(q1536, _SM121_48)
    }
    assert {1, 3, 4, 6, 8} <= {
        c.projection_k_splits for _, c in TUNING.choices(q2048, _SM121_48)
    }
    assert {2, 5, 7, 8, 10} <= {
        c.projection_k_splits for _, c in TUNING.choices(q1024, _SM121_40)
    }
    assert {3, 6} <= {
        c.projection_k_splits
        for _, c in TUNING.choices(q768, _SM121_40)
        if c.backend == "tf32_fused"
    }
    assert {2, 5, 8, 11} <= {
        c.projection_k_splits for _, c in TUNING.choices(q1024, _SM121_44)
    }

    # Defensive sm_count handling (missing, zero, None, bool) stays valid at M >= 1024 too.
    for bad_dev in (
        SimpleNamespace(compute_capability=(12, 1)),
        SimpleNamespace(compute_capability=(12, 1), sm_count=0),
        SimpleNamespace(compute_capability=(12, 1), sm_count=None),
        SimpleNamespace(compute_capability=(12, 1), sm_count=True),
    ):
        cfg = TUNING.default_config(q1024, bad_dev)
        assert cfg in {c for _, c in TUNING.choices(q1024, bad_dev)}


def test_fused_partial_compile_spec_distinct_for_cs_and_non_uniform_k_splits_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_fused_tf32.partial produces distinct KernelCompileSpec keys for .wb vs .cs and distinct k_splits."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from b12x.norm.mhc import _fused_tf32

    captured: list[tuple[object, object]] = []

    def fake_compile_entry(kernel, *, compile_spec, compile_args, runtime_args):
        del compile_args, runtime_args
        captured.append((kernel, compile_spec))
        return compile_spec

    monkeypatch.setattr(_fused_tf32, "_compile_mhc_entry", fake_compile_entry)
    monkeypatch.setattr(_fused_tf32, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_fused_tf32, "compile_only_launches_enabled", lambda: True)

    m, h = 1024, 5120
    with FakeTensorMode():
        dev = torch.device("cuda:0")
        x = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
        residual = torch.empty((m, 4, h), dtype=torch.bfloat16, device=dev)
        out = torch.empty((m, 4, h), dtype=torch.bfloat16, device=dev)
        y = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
        prev_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        prev_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        pre_mix = torch.empty((m, 4), dtype=torch.float32, device=dev)
        fn = torch.empty((24, 4 * h), dtype=torch.float32, device=dev)

        def run(ks: int, cs: bool):
            partials = torch.empty((m, ks, 26), dtype=torch.float32, device=dev)
            return _fused_tf32.partial(
                x=x,
                residual=residual,
                prev_post=prev_post,
                prev_comb=prev_comb,
                fn=fn,
                partials=partials,
                out=out,
                pre_mix=pre_mix,
                y=y,
                pre_only=False,
                tile_m=64,
                k_splits=ks,
                fuse_norm=True,
                lagged=True,
                res_cs_store=cs,
                use_pdl=False,
            )

        spec_ks3_wb = run(3, False)
        spec_ks3_cs = run(3, True)
        spec_ks6_cs = run(6, True)
        spec_ks8_cs = run(8, True)

    assert spec_ks3_wb.hash_key != spec_ks3_cs.hash_key
    assert spec_ks3_cs.hash_key != spec_ks6_cs.hash_key
    assert spec_ks3_cs.hash_key != spec_ks8_cs.hash_key
    assert '["res_cs_store",1]' not in spec_ks3_wb.json_key
    assert '["res_cs_store",1]' in spec_ks3_cs.json_key
    assert '["g_steps",4]' in spec_ks3_cs.json_key
    assert captured[0][0].g_steps == 4
    assert captured[0][0].non_uniform_splits is True


def test_active_sm_limit_flows_into_mhc_wave_aligned_choices_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """limit_active_sm_count clamps active SM count and updates SM121 wave-aligned k_splits."""
    monkeypatch.setattr(device_utils, "get_num_sm", lambda _device=None: 48)
    monkeypatch.setattr(
        device_utils, "_active_green_ctx_sm_count", lambda _ordinal, stream=None: None
    )
    assert device_utils.get_active_sm_count(0) == 48
    with limit_active_sm_count(40, device=0):
        assert device_utils.get_active_sm_count(0) == 40
        clamped_sms = device_utils.clamp_sm_count(0, 48)
        assert clamped_sms == 40
        dev40 = DeviceIdentity("nvidia", (12, 1), clamped_sms, "NVIDIA GB10")
        q = _query(tokens=1024, hidden=5120, lagged_mix=True, effort="default")
        ks40 = {c.projection_k_splits for _, c in TUNING.choices(q, dev40)}
        assert {2, 5, 7, 10} <= ks40
        assert 9 not in ks40
    assert device_utils.get_active_sm_count(0) == 48


def _assert_lagged_post_pre_parity(
    *,
    args,
    options,
    next_res,
    next_post,
    next_comb,
    y,
    pred_out,
) -> None:
    x, residual, prev_post, prev_comb, fn, scale, bias = args
    ref_res = post_reference(x, residual, prev_post, prev_comb)
    ref_post, ref_comb, ref_y, ref_pre = _lagged_reference(
        next_res, fn, scale, bias, options["pre_mix"], options["norm_weight"]
    )
    for tensor in (next_res, y, next_post, next_comb, pred_out):
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(next_res, ref_res, rtol=1e-2, atol=8e-3)
    torch.testing.assert_close(y, ref_y, rtol=1e-2, atol=8e-3)
    torch.testing.assert_close(
        next_post.float(), ref_post.float(), rtol=2e-5, atol=4e-5
    )
    torch.testing.assert_close(
        next_comb.float(), ref_comb.float(), rtol=2e-5, atol=4e-5
    )
    torch.testing.assert_close(pred_out.float(), ref_pre.float(), rtol=2e-5, atol=4e-5)


def test_sm121_non_uniform_k_splits_cs_wb_parity_and_distinct_program_keys_gpu() -> (
    None
):
    """Verify NaN-prefilled CUDAGraph parity, zero-alloc replay, and distinct program_keys on GB10."""
    device = _require_sm121()

    # 1. Distinct program_keys for .wb vs .cs and non-uniform ks=3 vs uniform ks=8 on M=1024 H=5120.
    tokens, hidden = 1024, 5120
    residual, x, fn, scale, bias = make_inputs(
        tokens=tokens, hidden_size=hidden, seed=7103, device=device
    )
    _, prev_post, prev_comb = pre_reference(
        residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
    )
    prev_post, prev_comb = prev_post.contiguous(), prev_comb.contiguous()
    incoming = (
        torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
        .expand(tokens, -1)
        .contiguous()
    )
    norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
    options = dict(
        pre_mix=incoming,
        norm_weight=norm,
        norm_eps=1e-20,
        rms_eps=1e-20,
        hc_eps=1e-6,
        sinkhorn_iters=20,
    )
    args = (x, residual, prev_post, prev_comb, fn, scale, bias)
    base_decl = declaration("post_pre", args, options)

    configs = {
        "ks3_wb": _tuning._fused_config(
            base_decl.query, tile_m=64, k_splits=3, res_cs_store=0
        ),
        "ks3_cs": _tuning._fused_config(
            base_decl.query, tile_m=64, k_splits=3, res_cs_store=1
        ),
        "ks8_cs": _tuning._fused_config(
            base_decl.query, tile_m=64, k_splits=8, res_cs_store=1
        ),
    }

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        plans = {
            name: prepare(
                session,
                "post_pre",
                args,
                options,
                plan=replace(base_decl, override=cfg),
            )
            for name, cfg in configs.items()
        }
        states = {
            name: require_prepared(plan, TUNING.component_id)
            for name, plan in plans.items()
        }
        keys = {
            name: program_keys(state.launchers["partial"])
            for name, state in states.items()
        }
        assert keys["ks3_wb"] != keys["ks3_cs"]
        assert keys["ks3_cs"] != keys["ks8_cs"]
        session.freeze()

        for name in ("ks3_wb", "ks3_cs"):
            pred_out = torch.full_like(incoming, float("nan"))
            binding = bind(plans[name], pre_out=pred_out)
            for buf in (
                binding.out,
                binding.y,
                binding.post_buffer,
                binding.comb_buffer,
            ):
                buf.fill_(float("nan"))

            # Warmup, reset to NaN, then capture & zero-alloc replay in a CUDAGraph.
            mhc.run_post_pre(*args, binding=binding, **options)
            torch.cuda.synchronize(device)
            for buf in (
                binding.out,
                binding.y,
                binding.post_buffer,
                binding.comb_buffer,
                pred_out,
            ):
                buf.fill_(float("nan"))

            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    next_res, next_post, next_comb, y = mhc.run_post_pre(
                        *args, binding=binding, **options
                    )
                torch.cuda.synchronize(device)
                alloc_before = torch.cuda.memory_allocated(device)
                graph.replay()
                torch.cuda.synchronize(device)
                assert torch.cuda.memory_allocated(device) == alloc_before
            finally:
                graph.reset()

            _assert_lagged_post_pre_parity(
                args=args,
                options=options,
                next_res=next_res,
                next_post=next_post,
                next_comb=next_comb,
                y=y,
                pred_out=pred_out,
            )

    # 2. Audit-reachable non-uniform k_splits across tile_m in (16, 32, 64) + ks=1 on GB10.
    for hidden_c, tokens_c, tm_c, ks_c, cs_c in (
        (5120, 512, 16, 6, 1),
        (5120, 512, 32, 6, 0),
        (7168, 512, 64, 6, 1),
        (5120, 1536, 64, 2, 1),
        (4096, 2048, 64, 1, 1),
    ):
        residual, x, fn, scale, bias = make_inputs(
            tokens=tokens_c, hidden_size=hidden_c, seed=7109, device=device
        )
        _, prev_post, prev_comb = pre_reference(
            residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
        )
        prev_post, prev_comb = prev_post.contiguous(), prev_comb.contiguous()
        incoming = (
            torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
            .expand(tokens_c, -1)
            .contiguous()
        )
        norm = torch.linspace(0.5, 1.5, hidden_c, device=device).bfloat16()
        opts = dict(
            pre_mix=incoming,
            norm_weight=norm,
            norm_eps=1e-20,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
        )
        c_args = (x, residual, prev_post, prev_comb, fn, scale, bias)
        decl = declaration("post_pre", c_args, opts)
        cfg = _tuning._fused_config(
            decl.query, tile_m=tm_c, k_splits=ks_c, res_cs_store=cs_c
        )
        with PreparationSession(
            device=device, autotune=False, compile_workers=2
        ) as session:
            plan = prepare(
                session, "post_pre", c_args, opts, plan=replace(decl, override=cfg)
            )
            session.freeze()
            pred_out = torch.full_like(incoming, float("nan"))
            binding = bind(plan, pre_out=pred_out)
            for buf in (
                binding.out,
                binding.y,
                binding.post_buffer,
                binding.comb_buffer,
            ):
                buf.fill_(float("nan"))
            next_res, next_post, next_comb, y = mhc.run_post_pre(
                *c_args, binding=binding, **opts
            )
            torch.cuda.synchronize(device)
            _assert_lagged_post_pre_parity(
                args=c_args,
                options=opts,
                next_res=next_res,
                next_post=next_post,
                next_comb=next_comb,
                y=y,
                pred_out=pred_out,
            )


def test_sm121_live_autotune_and_limit_active_sm_count_40_gpu(tmp_path) -> None:
    """Live PreparationSession(autotune=True) races .cs/.wb and SM-relative k_splits under 48 and 40 SMs."""
    device = _require_sm121()

    for case_idx, (hidden, tokens, sm_limit) in enumerate(
        (
            (4096, 768, None),  # 24 MiB crossover: races .wb (-1) vs .cs (1)
            (5120, 1024, 40),  # 40-SM clamped wave-aligned k_splits + .cs/.wb race
        )
    ):
        residual, x, fn, scale, bias = make_inputs(
            tokens=tokens, hidden_size=hidden, seed=7201 + case_idx, device=device
        )
        _, prev_post, prev_comb = pre_reference(
            residual, fn, scale, bias, rms_eps=1e-20, hc_eps=1e-6, sinkhorn_iters=20
        )
        prev_post, prev_comb = prev_post.contiguous(), prev_comb.contiguous()
        incoming = (
            torch.tensor([0.75, -0.5, 0.25, 0.125], device=device)
            .expand(tokens, -1)
            .contiguous()
        )
        norm = torch.linspace(0.5, 1.5, hidden, device=device).bfloat16()
        options = dict(
            pre_mix=incoming,
            norm_weight=norm,
            norm_eps=1e-20,
            rms_eps=1e-20,
            hc_eps=1e-6,
            sinkhorn_iters=20,
        )
        args = (x, residual, prev_post, prev_comb, fn, scale, bias)
        work = tuple(t.clone() for t in args)

        def produce(work_bufs=work, src_bufs=args):
            work_bufs[0].copy_(src_bufs[0])
            work_bufs[1].copy_(src_bufs[1])

        plan = declaration("post_pre", args, options)

        def make_call(
            state, *, m=tokens, h=hidden, w=work, opts=options, p=produce, inc=incoming
        ):
            (spec,) = state.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            pred = torch.empty_like(inc)
            bound = state.bind(
                scratch=scratch,
                tokens=m,
                out=torch.empty((m, 4, h), dtype=torch.bfloat16, device=device),
                post=torch.empty((m, 4), dtype=torch.float32, device=device),
                comb=torch.empty((m, 4, 4), dtype=torch.float32, device=device),
                y=torch.empty((m, h), dtype=torch.bfloat16, device=device),
                pre_out=pred,
            )
            return PreparedCall(
                run=lambda: _impl._b12x_mhc_post_pre_impl(
                    *w, binding=bound, **opts, _state=state
                ),
                produce=p,
                owners=(scratch, bound, pred),
            )

        case_cache = tmp_path / f"case_{case_idx}"
        ctx = (
            limit_active_sm_count(sm_limit, device=device)
            if sm_limit is not None
            else None
        )
        if ctx is not None:
            ctx.__enter__()
        try:
            with PreparationSession(
                device=device, autotune=True, compile_workers=2, cache_dir=case_cache
            ) as session:
                session.prepare(
                    (
                        plan.request(
                            name="mhc-post_pre",
                            prepare_call=make_call,
                            benchmark_call=make_call,
                        ),
                    )
                )
                state = require_prepared(plan, TUNING.component_id)
                cfg = state.config
                detected = plan.prepared.device
                if sm_limit is not None:
                    assert detected.identity.sm_count == sm_limit
                    valid_ks = {
                        c.projection_k_splits
                        for _, c in TUNING.choices(plan.query, detected.identity)
                    }
                    assert cfg.projection_k_splits in valid_ks
                    assert cfg.backend == "tf32_fused"
                else:
                    assert cfg.backend == "tf32_fused"
                    assert cfg.fused_res_cs_store in (-1, 1)
                session.freeze()

                pred_out = torch.full_like(incoming, float("nan"))
                binding = bind(plan, pre_out=pred_out)
                for buf in (
                    binding.out,
                    binding.y,
                    binding.post_buffer,
                    binding.comb_buffer,
                ):
                    buf.fill_(float("nan"))
                next_res, next_post, next_comb, y = mhc.run_post_pre(
                    *args, binding=binding, **options
                )
                torch.cuda.synchronize(device)
                _assert_lagged_post_pre_parity(
                    args=args,
                    options=options,
                    next_res=next_res,
                    next_post=next_post,
                    next_comb=next_comb,
                    y=y,
                    pred_out=pred_out,
                )
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
